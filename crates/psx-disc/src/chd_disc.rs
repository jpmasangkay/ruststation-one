//! CHD v5 CD-ROM image reader (`chd-rs`) with a bounded 64-hunk LRU cache.

use crate::sbi::SbiTable;
use chd::Chd;
use chd::metadata::{KnownMetadata, Metadata};
use psx_core::disc::{
    DATA_SECTOR_BYTES, DiscRegion, DiscSource, LEADIN_PREGAP_SECTORS, Msf, RAW_SECTOR_BYTES,
    TrackInfo, TrackMode, detect_region_from_license_sector, synthesize_mode2_form1_sector,
};
use std::collections::VecDeque;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// Hard upper bound on decompressed CHD hunks retained in RAM (~1.2 MB max for CD CHDs).
pub const MAX_HUNK_CACHE: usize = 64;

/// CHD CD-ROM frame unit size (2352 bytes raw sector + 96 bytes subchannel).
const CHD_CD_FRAME_BYTES: usize = 2_448;

/// CHD CD-ROM track padding boundary (tracks are padded to multiples of 4 frames in CHD).
const CHD_TRACK_PADDING: u32 = 4;

#[derive(Clone, Debug)]
struct ChdTrackBacking {
    info: TrackInfo,
    /// First CHD logical frame index for `INDEX 01` of this track.
    chd_start_frame: u32,
    is_audio: bool,
    is_2048_only: bool,
}

struct CachedHunk {
    hunk_num: u32,
    data: Vec<u8>,
}

/// Compressed CHD v5 CD-ROM disc source with a bounded 64-hunk LRU cache.
pub struct ChdDisc {
    chd: Chd<BufReader<File>>,
    hunk_size: usize,
    frames_per_hunk: u32,
    tracks: Vec<ChdTrackBacking>,
    total_sectors: u32,
    region: DiscRegion,
    sbi: SbiTable,
    lru_cache: VecDeque<CachedHunk>,
    cmp_scratch: Vec<u8>,
}

fn parse_chd_track_meta(line: &str) -> Option<(u8, TrackMode, bool, u32, u32)> {
    let mut track_num: Option<u8> = None;
    let mut mode = TrackMode::Mode2;
    let mut is_2048 = false;
    let mut frames: Option<u32> = None;
    let mut pregap = 0u32;

    for token in line.trim_end_matches('\0').split_whitespace() {
        if let Some((k, v)) = token.split_once(':') {
            match k {
                "TRACK" => track_num = v.parse().ok(),
                "TYPE" => match v {
                    "AUDIO" => mode = TrackMode::Audio,
                    "MODE1" => {
                        mode = TrackMode::Mode1;
                        is_2048 = true;
                    }
                    "MODE1_RAW" => mode = TrackMode::Mode1,
                    "MODE2" | "MODE2_FORM1" => {
                        mode = TrackMode::Mode2;
                        is_2048 = true;
                    }
                    _ => mode = TrackMode::Mode2,
                },
                "FRAMES" => frames = v.parse().ok(),
                "PREGAP" => pregap = v.parse().unwrap_or(0),
                _ => {}
            }
        }
    }

    Some((track_num?, mode, is_2048, frames?, pregap))
}

impl ChdDisc {
    pub fn open(chd_path: &Path) -> Result<Self, String> {
        let file = File::open(chd_path)
            .map_err(|e| format!("Failed to open CHD '{}': {e}", chd_path.display()))?;
        let mut chd = Chd::open(BufReader::new(file), None)
            .map_err(|e| format!("Failed to parse CHD '{}': {e}", chd_path.display()))?;

        let hunk_size = chd.header().hunk_size() as usize;
        if hunk_size < CHD_CD_FRAME_BYTES || !hunk_size.is_multiple_of(CHD_CD_FRAME_BYTES) {
            return Err(format!(
                "CHD '{}' is not a CD-ROM image (hunk_size={hunk_size})",
                chd_path.display()
            ));
        }
        let frames_per_hunk = (hunk_size / CHD_CD_FRAME_BYTES) as u32;

        // Parse CHT2 / CHTR track metadata records
        let mut raw_meta_lines = Vec::new();
        let metadatas: Vec<Metadata> = chd.metadata_refs().try_into().unwrap_or_default();
        for meta in metadatas {
            if (meta.metatag == KnownMetadata::CdRomTrack2 as u32
                || meta.metatag == KnownMetadata::CdRomTrack as u32)
                && let Ok(text) = String::from_utf8(meta.value)
            {
                raw_meta_lines.push(text);
            }
        }

        let mut parsed = Vec::new();
        for line in &raw_meta_lines {
            if let Some(entry) = parse_chd_track_meta(line) {
                parsed.push(entry);
            }
        }
        parsed.sort_by_key(|t| t.0);

        let mut tracks = Vec::new();
        let mut chd_frame_cursor = 0u32;
        let mut lba_cursor = 0u32;

        if parsed.is_empty() {
            // Fallback single-track layout from logical byte length
            let total_frames = (chd.header().logical_bytes() / CHD_CD_FRAME_BYTES as u64) as u32;
            tracks.push(ChdTrackBacking {
                info: TrackInfo {
                    number: 1,
                    mode: TrackMode::Mode2,
                    start_lba: 0,
                    pregap_sectors: LEADIN_PREGAP_SECTORS,
                    length_sectors: total_frames,
                },
                chd_start_frame: 0,
                is_audio: false,
                is_2048_only: false,
            });
            lba_cursor = total_frames;
        } else {
            for (i, &(num, mode, is_2048, frames, pregap)) in parsed.iter().enumerate() {
                if i > 0 {
                    lba_cursor = lba_cursor.saturating_add(pregap);
                }
                tracks.push(ChdTrackBacking {
                    info: TrackInfo {
                        number: num,
                        mode,
                        start_lba: lba_cursor,
                        pregap_sectors: if i == 0 {
                            LEADIN_PREGAP_SECTORS
                        } else {
                            pregap
                        },
                        length_sectors: frames,
                    },
                    chd_start_frame: chd_frame_cursor,
                    is_audio: mode == TrackMode::Audio,
                    is_2048_only: is_2048,
                });
                lba_cursor = lba_cursor.saturating_add(frames);
                let padded = frames.div_ceil(CHD_TRACK_PADDING) * CHD_TRACK_PADDING;
                chd_frame_cursor = chd_frame_cursor.saturating_add(padded);
            }
        }

        let sbi = SbiTable::load_sidecar_for(chd_path);
        let mut disc = Self {
            chd,
            hunk_size,
            frames_per_hunk,
            tracks,
            total_sectors: lba_cursor,
            region: DiscRegion::NtscU,
            sbi,
            lru_cache: VecDeque::with_capacity(MAX_HUNK_CACHE),
            cmp_scratch: Vec::new(),
        };

        let mut lic = [0u8; RAW_SECTOR_BYTES];
        if disc.read_sector(4, &mut lic) {
            disc.region = detect_region_from_license_sector(&lic);
        }
        Ok(disc)
    }

    fn fetch_hunk(&mut self, hunk_num: u32) -> Option<&[u8]> {
        if let Some(pos) = self.lru_cache.iter().position(|h| h.hunk_num == hunk_num) {
            if let Some(entry) = self.lru_cache.remove(pos) {
                self.lru_cache.push_back(entry);
            }
            return self.lru_cache.back().map(|h| h.data.as_slice());
        }

        let mut hunk = self.chd.hunk(hunk_num).ok()?;
        let mut data = vec![0u8; self.hunk_size];
        hunk.read_hunk_in(&mut self.cmp_scratch, &mut data).ok()?;

        if self.lru_cache.len() >= MAX_HUNK_CACHE {
            self.lru_cache.pop_front();
        }
        self.lru_cache.push_back(CachedHunk { hunk_num, data });
        self.lru_cache.back().map(|h| h.data.as_slice())
    }
}

impl DiscSource for ChdDisc {
    fn total_sectors(&self) -> u32 {
        self.total_sectors
    }

    fn track_count(&self) -> u8 {
        self.tracks.len() as u8
    }

    fn track_info(&self, track_num: u8) -> Option<TrackInfo> {
        self.tracks
            .iter()
            .find(|t| t.info.number == track_num)
            .map(|t| t.info)
    }

    fn region(&self) -> DiscRegion {
        self.region
    }

    fn read_sector(&mut self, lba: u32, out: &mut [u8; RAW_SECTOR_BYTES]) -> bool {
        if lba >= self.total_sectors {
            return false;
        }
        let Some(track) = self
            .tracks
            .iter()
            .rev()
            .find(|t| lba >= t.info.start_lba)
            .cloned()
        else {
            out.fill(0);
            return true;
        };

        let rel = lba - track.info.start_lba;
        if rel >= track.info.length_sectors {
            out.fill(0);
            return true;
        }

        let chd_frame = track.chd_start_frame + rel;
        let hunk_num = chd_frame / self.frames_per_hunk;
        let frame_in_hunk = (chd_frame % self.frames_per_hunk) as usize;
        let byte_off = frame_in_hunk * CHD_CD_FRAME_BYTES;

        let Some(hunk_bytes) = self.fetch_hunk(hunk_num) else {
            return false;
        };
        if byte_off + RAW_SECTOR_BYTES > hunk_bytes.len() {
            return false;
        }

        let frame_slice = &hunk_bytes[byte_off..byte_off + RAW_SECTOR_BYTES];
        if track.is_2048_only {
            let mut user = [0u8; DATA_SECTOR_BYTES];
            user.copy_from_slice(&frame_slice[..DATA_SECTOR_BYTES]);
            synthesize_mode2_form1_sector(lba, &user, out);
        } else if track.is_audio {
            // MAME CHD stores CD-DA audio samples in big-endian; swap to PS1 little-endian PCM
            for (dst, src) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(frame_slice.as_chunks::<2>().0.iter())
            {
                dst[0] = src[1];
                dst[1] = src[0];
            }
        } else {
            out.copy_from_slice(frame_slice);
        }
        true
    }

    fn is_sbi_protected(&self, msf: Msf) -> bool {
        self.sbi.is_protected(msf)
    }
}
