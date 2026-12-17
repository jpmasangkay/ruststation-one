//! Multi-track `BIN/CUE` and raw `2048 B` `ISO` disc image readers.

use crate::sbi::SbiTable;
use psx_core::disc::{
    DATA_SECTOR_BYTES, DiscRegion, DiscSource, LEADIN_PREGAP_SECTORS, Msf, RAW_SECTOR_BYTES,
    TrackInfo, TrackMode, detect_region_from_license_sector, synthesize_mode2_form1_sector,
};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Hard upper bound on tracks in a single CD-ROM image (Redbook maximum = 99).
const MAX_TRACKS: usize = 99;

#[derive(Clone, Debug)]
struct CueTrackBacking {
    info: TrackInfo,
    file_index: usize,
    /// Byte offset inside the backing file where `info.start_lba` (`INDEX 01`) begins.
    file_byte_offset: u64,
    sector_size: usize,
}

/// Multi-track `BIN/CUE` (single-BIN or split-BIN) CD-ROM image reader.
pub struct CueDisc {
    files: Vec<File>,
    tracks: Vec<CueTrackBacking>,
    total_sectors: u32,
    region: DiscRegion,
    sbi: SbiTable,
}

fn parse_msf_str(token: &str) -> Result<u32, String> {
    let mut parts = token.split(':');
    let m: u32 = parts
        .next()
        .ok_or_else(|| format!("Invalid MSF token '{token}'"))?
        .parse()
        .map_err(|_| format!("Invalid minute in '{token}'"))?;
    let s: u32 = parts
        .next()
        .ok_or_else(|| format!("Invalid MSF token '{token}'"))?
        .parse()
        .map_err(|_| format!("Invalid second in '{token}'"))?;
    let f: u32 = parts
        .next()
        .ok_or_else(|| format!("Invalid MSF token '{token}'"))?
        .parse()
        .map_err(|_| format!("Invalid frame in '{token}'"))?;
    Ok(m * 60 * 75 + s * 75 + f)
}

fn parse_quoted_filename(line: &str) -> Option<String> {
    if let Some(start) = line.find('"') {
        let rest = &line[start + 1..];
        if let Some(end) = rest.find('"') {
            return Some(rest[..end].to_string());
        }
    }
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() >= 2 {
        Some(parts[1].to_string())
    } else {
        None
    }
}

#[derive(Clone, Debug)]
struct ParsedTrack {
    number: u8,
    mode: TrackMode,
    sector_size: usize,
    file_index: usize,
    pregap_sectors: u32,
    index00_file_sectors: Option<u32>,
    index01_file_sectors: u32,
}

impl CueDisc {
    pub fn open(cue_path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(cue_path)
            .map_err(|e| format!("Failed to read CUE '{}': {e}", cue_path.display()))?;
        let base_dir = cue_path.parent().unwrap_or_else(|| Path::new("."));

        let mut file_paths: Vec<PathBuf> = Vec::new();
        let mut parsed_tracks: Vec<ParsedTrack> = Vec::new();
        let mut cur_file_idx: Option<usize> = None;

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with("REM") {
                continue;
            }
            let upper = line.to_ascii_uppercase();
            if upper.starts_with("FILE ") {
                let rel = parse_quoted_filename(line)
                    .ok_or_else(|| format!("Malformed FILE directive: {line}"))?;
                let full = base_dir.join(rel);
                cur_file_idx = Some(file_paths.len());
                file_paths.push(full);
            } else if upper.starts_with("TRACK ") {
                if parsed_tracks.len() >= MAX_TRACKS {
                    return Err("CUE sheet exceeds 99-track CD-ROM limit".to_string());
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() < 3 {
                    return Err(format!("Malformed TRACK directive: {line}"));
                }
                let number: u8 = parts[1]
                    .parse()
                    .map_err(|_| format!("Invalid track number in '{line}'"))?;
                let mode_str = parts[2].to_ascii_uppercase();
                let (mode, sector_size) = match mode_str.as_str() {
                    "MODE1/2352" => (TrackMode::Mode1, RAW_SECTOR_BYTES),
                    "MODE1/2048" => (TrackMode::Mode1, DATA_SECTOR_BYTES),
                    "MODE2/2352" => (TrackMode::Mode2, RAW_SECTOR_BYTES),
                    "MODE2/2048" => (TrackMode::Mode2, DATA_SECTOR_BYTES),
                    "AUDIO" => (TrackMode::Audio, RAW_SECTOR_BYTES),
                    _ => return Err(format!("Unsupported CUE track mode '{mode_str}'")),
                };
                let file_index =
                    cur_file_idx.ok_or_else(|| "TRACK before FILE in CUE".to_string())?;
                parsed_tracks.push(ParsedTrack {
                    number,
                    mode,
                    sector_size,
                    file_index,
                    pregap_sectors: 0,
                    index00_file_sectors: None,
                    index01_file_sectors: 0,
                });
            } else if upper.starts_with("PREGAP ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2
                    && let Some(t) = parsed_tracks.last_mut()
                {
                    t.pregap_sectors = parse_msf_str(parts[1])?;
                }
            } else if upper.starts_with("INDEX ") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3
                    && let Some(t) = parsed_tracks.last_mut()
                {
                    let idx_num: u8 = parts[1]
                        .parse()
                        .map_err(|_| format!("Invalid INDEX number in '{line}'"))?;
                    let sectors = parse_msf_str(parts[2])?;
                    if idx_num == 0 {
                        t.index00_file_sectors = Some(sectors);
                    } else if idx_num == 1 {
                        t.index01_file_sectors = sectors;
                    }
                }
            }
        }

        if parsed_tracks.is_empty() {
            return Err(format!("No tracks found in CUE '{}'", cue_path.display()));
        }

        let mut files = Vec::with_capacity(file_paths.len());
        let mut file_sizes = Vec::with_capacity(file_paths.len());
        for p in &file_paths {
            let f =
                File::open(p).map_err(|e| format!("Failed to open BIN '{}': {e}", p.display()))?;
            let len = f
                .metadata()
                .map_err(|e| format!("Failed to stat BIN '{}': {e}", p.display()))?
                .len();
            files.push(f);
            file_sizes.push(len);
        }

        // Compute contiguous Data LBAs across single- or multi-BIN tracks
        let mut tracks = Vec::with_capacity(parsed_tracks.len());
        let mut cursor_lba = 0u32;

        for i in 0..parsed_tracks.len() {
            let cur = &parsed_tracks[i];
            let file_sectors_total = (file_sizes[cur.file_index] / cur.sector_size as u64) as u32;

            let next_same_file_start = parsed_tracks
                .get(i + 1)
                .filter(|n| n.file_index == cur.file_index)
                .map(|n| n.index00_file_sectors.unwrap_or(n.index01_file_sectors));

            let end_in_file = next_same_file_start.unwrap_or(file_sectors_total);
            let length_sectors = end_in_file.saturating_sub(cur.index01_file_sectors);

            let explicit_pregap = cur.pregap_sectors;
            let file_pregap = cur
                .index00_file_sectors
                .map_or(0, |i00| cur.index01_file_sectors.saturating_sub(i00));
            let pregap = explicit_pregap.saturating_add(file_pregap);

            if i > 0 {
                cursor_lba = cursor_lba.saturating_add(pregap);
            }

            let start_lba = cursor_lba;
            let file_byte_offset = u64::from(cur.index01_file_sectors) * (cur.sector_size as u64);

            tracks.push(CueTrackBacking {
                info: TrackInfo {
                    number: cur.number,
                    mode: cur.mode,
                    start_lba,
                    pregap_sectors: if i == 0 {
                        LEADIN_PREGAP_SECTORS
                    } else {
                        pregap
                    },
                    length_sectors,
                },
                file_index: cur.file_index,
                file_byte_offset,
                sector_size: cur.sector_size,
            });

            cursor_lba = cursor_lba.saturating_add(length_sectors);
        }

        let sbi = SbiTable::load_sidecar_for(cue_path);
        let mut disc = Self {
            files,
            tracks,
            total_sectors: cursor_lba,
            region: DiscRegion::NtscU,
            sbi,
        };
        let mut lic = [0u8; RAW_SECTOR_BYTES];
        if disc.read_sector(4, &mut lic) {
            disc.region = detect_region_from_license_sector(&lic);
        }
        Ok(disc)
    }

    /// Opens a single raw 2352-byte `.bin` image directly without a `.cue` sheet (Mode 2 single track).
    pub fn open_raw_bin(bin_path: &Path) -> Result<Self, String> {
        let f = File::open(bin_path)
            .map_err(|e| format!("Failed to open BIN '{}': {e}", bin_path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("Failed to stat BIN '{}': {e}", bin_path.display()))?
            .len();
        let total_sectors = (len / RAW_SECTOR_BYTES as u64) as u32;
        if total_sectors == 0 {
            return Err(format!(
                "BIN '{}' is smaller than 1 sector",
                bin_path.display()
            ));
        }
        let sbi = SbiTable::load_sidecar_for(bin_path);
        let mut disc = Self {
            files: vec![f],
            tracks: vec![CueTrackBacking {
                info: TrackInfo {
                    number: 1,
                    mode: TrackMode::Mode2,
                    start_lba: 0,
                    pregap_sectors: LEADIN_PREGAP_SECTORS,
                    length_sectors: total_sectors,
                },
                file_index: 0,
                file_byte_offset: 0,
                sector_size: RAW_SECTOR_BYTES,
            }],
            total_sectors,
            region: DiscRegion::NtscU,
            sbi,
        };
        let mut lic = [0u8; RAW_SECTOR_BYTES];
        if disc.read_sector(4, &mut lic) {
            disc.region = detect_region_from_license_sector(&lic);
        }
        Ok(disc)
    }
}

impl DiscSource for CueDisc {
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
        // Locate owning track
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
            // Sector falls inside inter-track pregap silence
            out.fill(0);
            return true;
        }

        let offset = track.file_byte_offset + u64::from(rel) * (track.sector_size as u64);
        let file = &mut self.files[track.file_index];
        if file.seek(SeekFrom::Start(offset)).is_err() {
            return false;
        }

        if track.sector_size == RAW_SECTOR_BYTES {
            file.read_exact(out).is_ok()
        } else {
            let mut user = [0u8; DATA_SECTOR_BYTES];
            if file.read_exact(&mut user).is_err() {
                return false;
            }
            synthesize_mode2_form1_sector(lba, &user, out);
            true
        }
    }

    fn is_sbi_protected(&self, msf: Msf) -> bool {
        self.sbi.is_protected(msf)
    }
}

/// Raw `2048 B/sector` `.iso` disc reader that synthesizes valid `2352 B` Mode 2 Form 1 sectors.
pub struct IsoDisc {
    file: File,
    total_sectors: u32,
    region: DiscRegion,
    sbi: SbiTable,
}

impl IsoDisc {
    pub fn open(iso_path: &Path) -> Result<Self, String> {
        let file = File::open(iso_path)
            .map_err(|e| format!("Failed to open ISO '{}': {e}", iso_path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("Failed to stat ISO '{}': {e}", iso_path.display()))?
            .len();
        let total_sectors = (len / DATA_SECTOR_BYTES as u64) as u32;
        if total_sectors == 0 {
            return Err(format!(
                "ISO '{}' is smaller than 2048 bytes",
                iso_path.display()
            ));
        }
        let sbi = SbiTable::load_sidecar_for(iso_path);
        let mut disc = Self {
            file,
            total_sectors,
            region: DiscRegion::NtscU,
            sbi,
        };
        let mut lic = [0u8; RAW_SECTOR_BYTES];
        if disc.read_sector(4, &mut lic) {
            disc.region = detect_region_from_license_sector(&lic);
        }
        Ok(disc)
    }
}

impl DiscSource for IsoDisc {
    fn total_sectors(&self) -> u32 {
        self.total_sectors
    }

    fn track_count(&self) -> u8 {
        1
    }

    fn track_info(&self, track_num: u8) -> Option<TrackInfo> {
        if track_num == 1 {
            Some(TrackInfo {
                number: 1,
                mode: TrackMode::Mode2,
                start_lba: 0,
                pregap_sectors: LEADIN_PREGAP_SECTORS,
                length_sectors: self.total_sectors,
            })
        } else {
            None
        }
    }

    fn region(&self) -> DiscRegion {
        self.region
    }

    fn read_sector(&mut self, lba: u32, out: &mut [u8; RAW_SECTOR_BYTES]) -> bool {
        if lba >= self.total_sectors {
            return false;
        }
        let offset = u64::from(lba) * (DATA_SECTOR_BYTES as u64);
        if self.file.seek(SeekFrom::Start(offset)).is_err() {
            return false;
        }
        let mut user = [0u8; DATA_SECTOR_BYTES];
        if self.file.read_exact(&mut user).is_err() {
            return false;
        }
        synthesize_mode2_form1_sector(lba, &user, out);
        true
    }

    fn is_sbi_protected(&self, msf: Msf) -> bool {
        self.sbi.is_protected(msf)
    }
}
