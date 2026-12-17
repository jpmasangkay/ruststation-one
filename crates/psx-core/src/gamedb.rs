//! Static, zero-allocation PlayStation 1 GameDB lookup and ISO-9660 `SYSTEM.CNF` serial parser.

use crate::disc::{DATA_SECTOR_BYTES, DiscSource, RAW_SECTOR_BYTES};
use crate::sio0::ControllerKind;
use alloc::string::String;
use alloc::vec::Vec;

/// Upper bound on ISO-9660 root directory sectors inspected when searching for `SYSTEM.CNF`.
const MAX_ROOT_DIR_SECTORS: usize = 8;
/// Upper bound on `SYSTEM.CNF` bytes read from disc.
const MAX_SYSTEM_CNF_BYTES: usize = DATA_SECTOR_BYTES * 2;
/// Upper bound on directory records scanned per sector (prevents malformed loops).
const MAX_DIR_RECORDS_PER_SECTOR: usize = DATA_SECTOR_BYTES / 34;

/// GPU-to-CPU VRAM readback synchronization policy for hardware renderers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VramReadbackMode {
    #[default]
    Default,
    Fast,
    AccurateCompute,
    Disabled,
}

/// Curated per-game compatibility and timing overrides compiled from `data/gamedb.toml`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GameDbEntry {
    pub serial: &'static str,
    pub title: &'static str,
    pub disable_cd_speedup_on_xa_str: bool,
    pub vram_readback_mode: VramReadbackMode,
    pub force_mask_bit: bool,
    pub disable_widescreen_hack: bool,
    pub disable_pgxp_2d: bool,
    pub default_controller: Option<ControllerKind>,
    pub libcrypt_pal: bool,
    pub cpu_overclock_pct: Option<u16>,
}

include!(concat!(env!("OUT_DIR"), "/gamedb_generated.rs"));

/// Performs a strictly zero-allocation binary search in the compiled GameDB table.
#[inline]
#[must_use]
pub fn lookup_gamedb(serial: &str) -> Option<&'static GameDbEntry> {
    let idx = GAMEDB.binary_search_by_key(&serial, |e| e.serial).ok()?;
    Some(&GAMEDB[idx])
}

/// Normalizes a raw `BOOT` executable token (e.g. `cdrom:\SLUS_010.41;1`) into `XXXX-00000`.
#[must_use]
pub fn normalize_boot_serial(boot_path: &str) -> Option<String> {
    let trimmed = boot_path.trim().trim_matches('"');
    let without_version = trimmed.split(';').next().unwrap_or(trimmed);
    let filename = without_version
        .rsplit(['\\', '/', ':'])
        .next()
        .unwrap_or(without_version)
        .trim();

    let mut normalized = String::with_capacity(10);
    for b in filename.bytes() {
        match b {
            b'a'..=b'z' => normalized.push((b - 32) as char),
            b'A'..=b'Z' | b'0'..=b'9' => normalized.push(b as char),
            b'_' | b'-' => normalized.push('-'),
            b'.' => {}
            _ => {}
        }
        if normalized.len() > 16 {
            break;
        }
    }

    let bytes = normalized.as_bytes();
    if bytes.len() == 10
        && bytes[0..4].iter().all(u8::is_ascii_uppercase)
        && bytes[4] == b'-'
        && bytes[5..10].iter().all(u8::is_ascii_digit)
    {
        Some(normalized)
    } else {
        None
    }
}

/// Extracts and normalizes the PlayStation boot serial from raw `SYSTEM.CNF` bytes.
#[must_use]
pub fn parse_system_cnf_serial(cnf_bytes: &[u8]) -> Option<String> {
    let text = core::str::from_utf8(cnf_bytes).ok().unwrap_or_else(|| {
        let valid_len = cnf_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(cnf_bytes.len());
        core::str::from_utf8(&cnf_bytes[..valid_len]).unwrap_or("")
    });

    for raw_line in text.lines() {
        let line = raw_line.trim();
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("BOOT") {
            return normalize_boot_serial(value);
        }
    }
    None
}

#[inline]
fn sector_user_data(raw: &[u8; RAW_SECTOR_BYTES]) -> &[u8] {
    let off = if raw[15] == 0x01 { 16 } else { 24 };
    &raw[off..off + DATA_SECTOR_BYTES]
}

/// Inspects an ISO-9660 PlayStation disc's `SYSTEM.CNF` to detect its normalized boot serial.
pub fn detect_disc_serial(disc: &mut dyn DiscSource) -> Option<String> {
    if disc.total_sectors() <= 16 {
        return None;
    }
    let mut raw = [0u8; RAW_SECTOR_BYTES];
    if !disc.read_sector(16, &mut raw) {
        return None;
    }
    let pvd = sector_user_data(&raw);
    if pvd[0] != 0x01 || &pvd[1..6] != b"CD001" {
        return None;
    }
    // Root Directory Record begins at byte 156 of the Primary Volume Descriptor
    let root_rec = &pvd[156..190];
    if root_rec[0] < 34 {
        return None;
    }
    let root_lba = u32::from_le_bytes([root_rec[2], root_rec[3], root_rec[4], root_rec[5]]);
    let root_size = u32::from_le_bytes([root_rec[10], root_rec[11], root_rec[12], root_rec[13]]);
    let root_sectors = (root_size as usize)
        .div_ceil(DATA_SECTOR_BYTES)
        .clamp(1, MAX_ROOT_DIR_SECTORS);

    let mut cnf_loc: Option<(u32, usize)> = None;
    for s in 0..root_sectors {
        let Some(lba) = root_lba.checked_add(s as u32) else {
            break;
        };
        if !disc.read_sector(lba, &mut raw) {
            break;
        }
        let dir = sector_user_data(&raw);
        let mut off = 0usize;
        for _ in 0..MAX_DIR_RECORDS_PER_SECTOR {
            if off >= DATA_SECTOR_BYTES {
                break;
            }
            let rec_len = dir[off] as usize;
            if rec_len == 0 || rec_len < 33 || off + rec_len > DATA_SECTOR_BYTES {
                break;
            }
            let name_len = dir[off + 32] as usize;
            if 33 + name_len <= rec_len {
                let name = &dir[off + 33..off + 33 + name_len];
                let base = name.split(|&b| b == b';').next().unwrap_or(name);
                if base.eq_ignore_ascii_case(b"SYSTEM.CNF") {
                    let extent = u32::from_le_bytes([
                        dir[off + 2],
                        dir[off + 3],
                        dir[off + 4],
                        dir[off + 5],
                    ]);
                    let size = u32::from_le_bytes([
                        dir[off + 10],
                        dir[off + 11],
                        dir[off + 12],
                        dir[off + 13],
                    ]) as usize;
                    cnf_loc = Some((extent, size.min(MAX_SYSTEM_CNF_BYTES)));
                    break;
                }
            }
            off += rec_len;
        }
        if cnf_loc.is_some() {
            break;
        }
    }

    let (cnf_lba, cnf_size) = cnf_loc?;
    if cnf_size == 0 {
        return None;
    }
    let mut cnf_buf = Vec::with_capacity(cnf_size);
    let cnf_sectors = cnf_size.div_ceil(DATA_SECTOR_BYTES);
    for s in 0..cnf_sectors {
        let lba = cnf_lba.checked_add(s as u32)?;
        if !disc.read_sector(lba, &mut raw) {
            break;
        }
        let data = sector_user_data(&raw);
        let take = (cnf_size - cnf_buf.len()).min(DATA_SECTOR_BYTES);
        cnf_buf.extend_from_slice(&data[..take]);
    }

    parse_system_cnf_serial(&cnf_buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::{DiscRegion, MemoryDisc, synthesize_mode2_form1_sector};
    use alloc::vec;

    #[test]
    fn gamedb_is_strictly_sorted_and_contains_key_titles() {
        assert!(!GAMEDB.is_empty());
        for pair in GAMEDB.windows(2) {
            assert!(
                pair[0].serial < pair[1].serial,
                "GameDB not strictly sorted: {} >= {}",
                pair[0].serial,
                pair[1].serial
            );
        }

        let cc = lookup_gamedb("SLUS-01041").expect("Chrono Cross");
        assert!(cc.disable_cd_speedup_on_xa_str);
        assert_eq!(cc.vram_readback_mode, VramReadbackMode::AccurateCompute);

        let ape = lookup_gamedb("SCUS-94423").expect("Ape Escape");
        assert_eq!(ape.default_controller, Some(ControllerKind::DualShock));
        assert!(ape.libcrypt_pal);

        let re2 = lookup_gamedb("SLUS-00421").expect("Resident Evil 2");
        assert!(re2.force_mask_bit);
        assert!(re2.disable_pgxp_2d);
        assert!(re2.disable_widescreen_hack);

        assert!(lookup_gamedb("SLUS-99999").is_none());
    }

    #[test]
    fn parses_system_cnf_and_detects_serial_from_iso() {
        assert_eq!(
            parse_system_cnf_serial(b"BOOT = cdrom:\\SLUS_010.41;1\r\nTCB = 4\r\n").as_deref(),
            Some("SLUS-01041")
        );
        assert_eq!(
            parse_system_cnf_serial(b"boot=cdrom:SUB\\scus_944.23;1\n").as_deref(),
            Some("SCUS-94423")
        );
        assert_eq!(
            parse_system_cnf_serial(b"BOOT = cdrom:\\MAIN.EXE;1\r\n"),
            None
        );

        let mut disc = MemoryDisc::build_bootable_psx_iso(&vec![0u8; 2048], DiscRegion::NtscU);
        assert_eq!(detect_disc_serial(&mut disc), None);

        // Overwrite LBA 21 (SYSTEM.CNF) with a valid serial entry
        let mut sectors = Vec::new();
        for lba in 0..disc.total_sectors() {
            let mut s = [0u8; RAW_SECTOR_BYTES];
            disc.read_sector(lba, &mut s);
            sectors.push(s);
        }
        let mut user = [0u8; DATA_SECTOR_BYTES];
        let cnf = b"BOOT = cdrom:\\SLUS_010.41;1\r\nTCB = 4\r\n";
        user[..cnf.len()].copy_from_slice(cnf);
        synthesize_mode2_form1_sector(21, &user, &mut sectors[21]);
        let tracks = vec![disc.track_info(1).unwrap()];
        let mut retail_disc = MemoryDisc::from_raw_sectors(sectors, tracks, DiscRegion::NtscU);
        assert_eq!(
            detect_disc_serial(&mut retail_disc).as_deref(),
            Some("SLUS-01041")
        );
    }
}
