//! `no_std` PlayStation 1 CD-ROM disc abstraction, MSF/LBA math, Subchannel Q / LibCrypt
//! override types, and synthetic ISO-9660 disc helpers for unit and integration testing.

use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// Raw CD-ROM sector size in bytes (Mode 1, Mode 2, or CD-DA audio).
pub const RAW_SECTOR_BYTES: usize = 2_352;

/// User data payload in a Mode 1 or Mode 2 Form 1 sector.
pub const DATA_SECTOR_BYTES: usize = 2_048;

/// Whole-sector read size (`Setmode.5 = 1`: header + subheader + data + EDC/ECC, skipping 12B sync).
pub const WHOLE_SECTOR_BYTES: usize = 2_340;

/// CD-ROM sectors per second at 1x speed.
pub const SECTORS_PER_SECOND: u32 = 75;

/// Standard 2-second (`00:02:00` = 150 sectors) lead-in pregap before Data LBA 0.
pub const LEADIN_PREGAP_SECTORS: u32 = 150;

/// Minute:Second:Frame CD-ROM address (binary decoded values: `second < 60`, `frame < 75`).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Msf {
    pub minute: u8,
    pub second: u8,
    pub frame: u8,
}

#[inline(always)]
#[must_use]
pub const fn to_bcd(v: u8) -> u8 {
    let clamped = if v > 99 { 99 } else { v };
    ((clamped / 10) << 4) | (clamped % 10)
}

#[inline(always)]
#[must_use]
pub const fn from_bcd(bcd: u8) -> Option<u8> {
    let hi = bcd >> 4;
    let lo = bcd & 0x0F;
    if hi <= 9 && lo <= 9 {
        Some(hi * 10 + lo)
    } else {
        None
    }
}

impl Msf {
    #[must_use]
    pub const fn new(minute: u8, second: u8, frame: u8) -> Self {
        Self {
            minute,
            second,
            frame,
        }
    }

    /// Converts a zero-based Data LBA (`0` = `00:02:00`) into absolute disc MSF.
    #[must_use]
    pub const fn from_data_lba(lba: u32) -> Self {
        Self::from_abs_sector(lba.saturating_add(LEADIN_PREGAP_SECTORS))
    }

    /// Converts an absolute sector count (`0` = `00:00:00`, `150` = `00:02:00`) into MSF.
    #[must_use]
    pub const fn from_abs_sector(abs: u32) -> Self {
        let total_secs = abs / SECTORS_PER_SECOND;
        let frame = (abs % SECTORS_PER_SECOND) as u8;
        let minute = (total_secs / 60) as u8;
        let second = (total_secs % 60) as u8;
        Self {
            minute,
            second,
            frame,
        }
    }

    /// Converts MSF to absolute sector count (`00:02:00` -> `150`).
    #[must_use]
    pub const fn to_abs_sector(self) -> u32 {
        (self.minute as u32) * 60 * SECTORS_PER_SECOND
            + (self.second as u32) * SECTORS_PER_SECOND
            + (self.frame as u32)
    }

    /// Converts absolute disc MSF to zero-based Data LBA (`00:02:00` -> `0`).
    #[must_use]
    pub const fn to_data_lba(self) -> u32 {
        self.to_abs_sector().saturating_sub(LEADIN_PREGAP_SECTORS)
    }

    /// Decodes a BCD `(mm, ss, ff)` triple as passed to `Setloc` or stored in `.sbi` files.
    #[must_use]
    pub const fn from_bcd(mm: u8, ss: u8, ff: u8) -> Option<Self> {
        let (Some(m), Some(s), Some(f)) = (from_bcd(mm), from_bcd(ss), from_bcd(ff)) else {
            return None;
        };
        if s >= 60 || f >= 75 {
            return None;
        }
        Some(Self {
            minute: m,
            second: s,
            frame: f,
        })
    }

    /// Encodes MSF into BCD `(mm, ss, ff)` bytes.
    #[must_use]
    pub const fn to_bcd(self) -> (u8, u8, u8) {
        (to_bcd(self.minute), to_bcd(self.second), to_bcd(self.frame))
    }
}

/// PlayStation 1 disc territory / license string reported by `GetID (0x1A)`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum DiscRegion {
    #[default]
    NtscU = 0,
    Pal = 1,
    NtscJ = 2,
}

impl DiscRegion {
    #[must_use]
    pub const fn id_bytes(self) -> [u8; 4] {
        match self {
            Self::NtscU => *b"SCEA",
            Self::Pal => *b"SCEE",
            Self::NtscJ => *b"SCEI",
        }
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TrackMode {
    Audio = 0,
    Mode1 = 1,
    #[default]
    Mode2 = 2,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackInfo {
    /// 1-based track number (`1..=99`).
    pub number: u8,
    pub mode: TrackMode,
    /// Zero-based Data LBA of `INDEX 01` (Track 1 normally starts at `0`, i.e. `00:02:00`).
    pub start_lba: u32,
    /// Length of `INDEX 00` pregap preceding `start_lba`, in sectors.
    pub pregap_sectors: u32,
    /// Number of sectors in this track (from `start_lba`).
    pub length_sectors: u32,
}

/// Platform-independent CD-ROM image interface (`no_std` compatible; implemented by `psx-disc`).
pub trait DiscSource: Send {
    /// Total addressable Data LBAs across all tracks on the disc.
    fn total_sectors(&self) -> u32;

    /// Total number of tracks (`1..=99`).
    fn track_count(&self) -> u8;

    /// Metadata for 1-based `track_num`.
    fn track_info(&self, track_num: u8) -> Option<TrackInfo>;

    /// Disc region (`SCEA` / `SCEE` / `SCEI`) reported to `GetID`.
    fn region(&self) -> DiscRegion {
        DiscRegion::NtscU
    }

    /// Reads one raw 2352-byte sector at zero-based Data `lba` (`0` = `00:02:00`).
    fn read_sector(&mut self, lba: u32, out: &mut [u8; RAW_SECTOR_BYTES]) -> bool;

    /// Returns `true` if the absolute `msf` sector carries a corrupted LibCrypt Subchannel Q
    /// entry from an `.sbi` sidecar file (causing `GetlocP` to retain the previous valid Q).
    fn is_sbi_protected(&self, _msf: Msf) -> bool {
        false
    }

    /// Resolves which track owns zero-based Data `lba`.
    fn track_for_lba(&self, lba: u32) -> TrackInfo {
        let count = self.track_count();
        let mut matched = self.track_info(1).unwrap_or(TrackInfo {
            number: 1,
            mode: TrackMode::Mode2,
            start_lba: 0,
            pregap_sectors: LEADIN_PREGAP_SECTORS,
            length_sectors: self.total_sectors(),
        });
        for t in 1..=count {
            if let Some(info) = self.track_info(t) {
                if lba >= info.start_lba {
                    matched = info;
                } else {
                    break;
                }
            }
        }
        matched
    }
}

/// Synthesizes a valid 2352-byte CD-ROM XA Mode 2 Form 1 raw sector from 2048-byte user data.
pub fn synthesize_mode2_form1_sector(
    lba: u32,
    user_data: &[u8; DATA_SECTOR_BYTES],
    out: &mut [u8; RAW_SECTOR_BYTES],
) {
    out.fill(0);
    // 12-byte CD-ROM sync pattern: 00 FF*10 00
    out[0] = 0x00;
    out[1..11].fill(0xFF);
    out[11] = 0x00;
    // 4-byte Header: BCD MSF + Mode 2
    let (mm, ss, ff) = Msf::from_data_lba(lba).to_bcd();
    out[12] = mm;
    out[13] = ss;
    out[14] = ff;
    out[15] = 0x02;
    // 8-byte XA Subheader (duplicated 4 bytes): File=0, Channel=0, Submode=Data(0x08), Coding=0
    out[16..20].copy_from_slice(&[0x00, 0x00, 0x08, 0x00]);
    out[20..24].copy_from_slice(&[0x00, 0x00, 0x08, 0x00]);
    // 2048-byte User Data payload
    out[24..24 + DATA_SECTOR_BYTES].copy_from_slice(user_data);
}

/// Detects PS1 region (`NtscJ` / `NtscU` / `Pal`) from license sector 4 raw bytes.
#[must_use]
pub fn detect_region_from_license_sector(sector: &[u8]) -> DiscRegion {
    if sector.windows(7).any(|w| w == b"America") || sector.windows(9).any(|w| w == b"Amer  ica") {
        DiscRegion::NtscU
    } else if sector.windows(6).any(|w| w == b"Europe")
        || sector.windows(7).any(|w| w == b"Euro pe")
    {
        DiscRegion::Pal
    } else if sector.windows(4).any(|w| w == b"Inc.") {
        DiscRegion::NtscJ
    } else {
        DiscRegion::NtscU
    }
}

/// In-memory single- or multi-track `DiscSource` usable in `no_std` unit & integration tests.
#[derive(Clone, Debug)]
pub struct MemoryDisc {
    sectors: Vec<[u8; RAW_SECTOR_BYTES]>,
    tracks: Vec<TrackInfo>,
    region: DiscRegion,
    sbi_sectors: Vec<Msf>,
}

impl MemoryDisc {
    #[must_use]
    pub fn from_raw_sectors(
        sectors: Vec<[u8; RAW_SECTOR_BYTES]>,
        tracks: Vec<TrackInfo>,
        region: DiscRegion,
    ) -> Self {
        Self {
            sectors,
            tracks,
            region,
            sbi_sectors: Vec::new(),
        }
    }

    pub fn add_sbi_msf(&mut self, msf: Msf) {
        self.sbi_sectors.push(msf);
    }

    /// Builds a valid minimal PS1 Mode 2 ISO-9660 disc containing `SYSTEM.CNF` and `MAIN.EXE`
    /// that `OpenBIOS` can boot natively through the real CD-ROM controller + `DMA3`.
    #[must_use]
    pub fn build_bootable_psx_iso(exe_bytes: &[u8], region: DiscRegion) -> Self {
        let exe_sectors = exe_bytes.len().div_ceil(DATA_SECTOR_BYTES).max(1);
        let l_path_lba = 18u32;
        let m_path_lba = 19u32;
        let root_dir_lba = 20u32;
        let sys_cnf_lba = 21u32;
        let exe_lba = 22u32;
        let total_sectors = (exe_lba as usize + exe_sectors + 16) as u32;

        let mut raw_sectors = vec![[0u8; RAW_SECTOR_BYTES]; total_sectors as usize];
        let mut user = [0u8; DATA_SECTOR_BYTES];

        // License sector (LBA 4): Sony license banner for BIOS region validation
        user.fill(0);
        let license: &[u8] = match region {
            DiscRegion::NtscU => {
                b"          Licensed  by          Sony Computer Entertainment Amer  ica "
            }
            DiscRegion::Pal => {
                b"          Licensed  by          Sony Computer Entertainment Euro pe   "
            }
            DiscRegion::NtscJ => {
                b"          Licensed  by          Sony Computer Entertainment Inc.      "
            }
        };
        user[..license.len()].copy_from_slice(license);
        synthesize_mode2_form1_sector(4, &user, &mut raw_sectors[4]);

        // Helper for ISO-9660 both-endian u32/u16 fields
        let put_both32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&v.to_be_bytes());
        };
        let put_both16 = |buf: &mut [u8], off: usize, v: u16| {
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
            buf[off + 2..off + 4].copy_from_slice(&v.to_be_bytes());
        };

        let make_dir_entry = |name: &[u8], lba: u32, size: u32, is_dir: bool| -> Vec<u8> {
            let mut rec_len = 33 + name.len();
            if (rec_len & 1) != 0 {
                rec_len += 1;
            }
            let mut e = vec![0u8; rec_len];
            e[0] = rec_len as u8;
            put_both32(&mut e, 2, lba);
            put_both32(&mut e, 10, size);
            e[25] = if is_dir { 0x02 } else { 0x00 };
            put_both16(&mut e, 28, 1); // Volume sequence number
            e[32] = name.len() as u8;
            e[33..33 + name.len()].copy_from_slice(name);
            e
        };

        // Primary Volume Descriptor at LBA 16
        user.fill(0);
        user[0] = 0x01; // PVD type
        user[1..6].copy_from_slice(b"CD001");
        user[6] = 0x01; // Version
        user[8..19].copy_from_slice(b"PLAYSTATION");
        user[19..40].fill(b' ');
        user[40..49].copy_from_slice(b"PSX_TEST ");
        user[49..72].fill(b' ');
        put_both32(&mut user, 80, total_sectors);
        put_both16(&mut user, 120, 1); // Volume set size
        put_both16(&mut user, 124, 1); // Volume sequence
        put_both16(&mut user, 128, DATA_SECTOR_BYTES as u16); // Logical block size
        put_both32(&mut user, 132, 10); // Path table size (10 bytes: single root entry)
        user[140..144].copy_from_slice(&l_path_lba.to_le_bytes()); // Type-L Path Table LBA
        user[148..152].copy_from_slice(&m_path_lba.to_be_bytes()); // Type-M Path Table LBA
        // Root Directory Record at offset 156 (34 bytes)
        let root_rec = make_dir_entry(&[0x00], root_dir_lba, DATA_SECTOR_BYTES as u32, true);
        user[156..156 + root_rec.len()].copy_from_slice(&root_rec);
        synthesize_mode2_form1_sector(16, &user, &mut raw_sectors[16]);

        // Volume Descriptor Set Terminator at LBA 17
        user.fill(0);
        user[0] = 0xFF;
        user[1..6].copy_from_slice(b"CD001");
        user[6] = 0x01;
        synthesize_mode2_form1_sector(17, &user, &mut raw_sectors[17]);

        // Type-L Path Table (little-endian) at LBA 18
        user.fill(0);
        user[0] = 0x01; // Name length = 1 (root "\0")
        user[1] = 0x00;
        user[2..6].copy_from_slice(&root_dir_lba.to_le_bytes());
        user[6..8].copy_from_slice(&1u16.to_le_bytes()); // Parent directory = 1 (self)
        synthesize_mode2_form1_sector(l_path_lba, &user, &mut raw_sectors[l_path_lba as usize]);

        // Type-M Path Table (big-endian) at LBA 19
        user.fill(0);
        user[0] = 0x01;
        user[1] = 0x00;
        user[2..6].copy_from_slice(&root_dir_lba.to_be_bytes());
        user[6..8].copy_from_slice(&1u16.to_be_bytes());
        synthesize_mode2_form1_sector(m_path_lba, &user, &mut raw_sectors[m_path_lba as usize]);

        // SYSTEM.CNF payload at LBA 21
        let sys_cnf = b"BOOT = cdrom:\\MAIN.EXE;1\r\nTCB = 4\r\nEVENT = 10\r\nSTACK = 801FFFF0\r\n";
        user.fill(0);
        user[..sys_cnf.len()].copy_from_slice(sys_cnf);
        synthesize_mode2_form1_sector(sys_cnf_lba, &user, &mut raw_sectors[sys_cnf_lba as usize]);

        // Root Directory at LBA 20 (".", "..", "SYSTEM.CNF;1", "MAIN.EXE;1")
        user.fill(0);
        let mut cursor = 0usize;
        for entry in [
            make_dir_entry(&[0x00], root_dir_lba, DATA_SECTOR_BYTES as u32, true),
            make_dir_entry(&[0x01], root_dir_lba, DATA_SECTOR_BYTES as u32, true),
            make_dir_entry(b"SYSTEM.CNF;1", sys_cnf_lba, sys_cnf.len() as u32, false),
            make_dir_entry(b"MAIN.EXE;1", exe_lba, exe_bytes.len() as u32, false),
        ] {
            user[cursor..cursor + entry.len()].copy_from_slice(&entry);
            cursor += entry.len();
        }
        synthesize_mode2_form1_sector(root_dir_lba, &user, &mut raw_sectors[root_dir_lba as usize]);

        // MAIN.EXE sectors starting at LBA 22
        for s in 0..exe_sectors {
            user.fill(0);
            let start = s * DATA_SECTOR_BYTES;
            let end = (start + DATA_SECTOR_BYTES).min(exe_bytes.len());
            if start < end {
                user[..end - start].copy_from_slice(&exe_bytes[start..end]);
            }
            let lba = exe_lba + s as u32;
            synthesize_mode2_form1_sector(lba, &user, &mut raw_sectors[lba as usize]);
        }

        // Fill remaining lead-in / padding sectors with valid Mode 2 Form 1 headers
        for lba in 0..total_sectors {
            if raw_sectors[lba as usize][1] == 0 {
                user.fill(0);
                synthesize_mode2_form1_sector(lba, &user, &mut raw_sectors[lba as usize]);
            }
        }

        let tracks = vec![TrackInfo {
            number: 1,
            mode: TrackMode::Mode2,
            start_lba: 0,
            pregap_sectors: LEADIN_PREGAP_SECTORS,
            length_sectors: total_sectors,
        }];

        Self {
            sectors: raw_sectors,
            tracks,
            region,
            sbi_sectors: Vec::new(),
        }
    }
}

impl DiscSource for MemoryDisc {
    fn total_sectors(&self) -> u32 {
        self.sectors.len() as u32
    }

    fn track_count(&self) -> u8 {
        self.tracks.len() as u8
    }

    fn track_info(&self, track_num: u8) -> Option<TrackInfo> {
        if track_num == 0 || (track_num as usize) > self.tracks.len() {
            return None;
        }
        Some(self.tracks[track_num as usize - 1])
    }

    fn region(&self) -> DiscRegion {
        self.region
    }

    fn read_sector(&mut self, lba: u32, out: &mut [u8; RAW_SECTOR_BYTES]) -> bool {
        let Some(sec) = self.sectors.get(lba as usize) else {
            return false;
        };
        out.copy_from_slice(sec);
        true
    }

    fn is_sbi_protected(&self, msf: Msf) -> bool {
        self.sbi_sectors.contains(&msf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msf_bcd_and_data_lba_conversions_roundtrip() {
        let m0 = Msf::from_data_lba(0);
        assert_eq!(m0, Msf::new(0, 2, 0));
        assert_eq!(m0.to_bcd(), (0x00, 0x02, 0x00));
        assert_eq!(m0.to_data_lba(), 0);

        let m16 = Msf::from_data_lba(16);
        assert_eq!(m16, Msf::new(0, 2, 16));
        assert_eq!(Msf::from_bcd(0x00, 0x02, 0x16), Some(m16));
        assert_eq!(m16.to_data_lba(), 16);

        let m_late = Msf::new(12, 34, 56);
        let (bm, bs, bf) = m_late.to_bcd();
        assert_eq!((bm, bs, bf), (0x12, 0x34, 0x56));
        assert_eq!(Msf::from_bcd(bm, bs, bf), Some(m_late));
        assert_eq!(Msf::from_data_lba(m_late.to_data_lba()), m_late);
    }

    #[test]
    fn memory_disc_builds_valid_iso9660_pvd_and_system_cnf() {
        let fake_exe = vec![0xAAu8; 2048];
        let mut disc = MemoryDisc::build_bootable_psx_iso(&fake_exe, DiscRegion::NtscU);
        let mut sec = [0u8; RAW_SECTOR_BYTES];

        assert!(disc.read_sector(16, &mut sec));
        assert_eq!(&sec[24..30], b"\x01CD001");
        assert_eq!(&sec[32..43], b"PLAYSTATION");

        assert!(disc.read_sector(21, &mut sec));
        assert!(sec[24..64].starts_with(b"BOOT = cdrom:\\MAIN.EXE;1"));
    }
}
