//! Host CD-ROM image loaders (`BIN/CUE`, `ISO`, `CHD v5`, `M3U`, and `.sbi` LibCrypt sidecars)
//! implementing `psx_core::disc::DiscSource`.

pub mod async_reader;
pub mod chd_disc;
pub mod cue;
pub mod m3u;
pub mod sbi;

pub use async_reader::AsyncDiscReader;
pub use chd_disc::ChdDisc;
pub use cue::{CueDisc, IsoDisc};
pub use m3u::DiscSet;
pub use sbi::SbiTable;

use psx_core::disc::DiscSource;
use std::path::Path;

/// Opens a single `.cue`, `.iso`, `.chd`, or raw `.bin` disc image.
pub fn open_single_disc(path: &Path) -> Result<Box<dyn DiscSource>, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "cue" => Ok(Box::new(CueDisc::open(path)?)),
        "iso" => Ok(Box::new(IsoDisc::open(path)?)),
        "chd" => Ok(Box::new(ChdDisc::open(path)?)),
        "bin" | "img" => Ok(Box::new(CueDisc::open_raw_bin(path)?)),
        _ => Err(format!(
            "Unsupported disc format '.{ext}' for '{}' (expected .cue, .iso, .chd, .bin, or .m3u)",
            path.display()
        )),
    }
}

/// Opens a `.cue`, `.iso`, `.chd`, `.bin`, or `.m3u` multi-disc playlist.
pub fn open_disc_set(path: &Path) -> Result<(DiscSet, Box<dyn DiscSource>), String> {
    let set = DiscSet::from_path(path)?;
    let disc = set.open_current()?;
    Ok((set, disc))
}

/// Opens a `.cue`, `.iso`, `.chd`, `.bin`, or `.m3u` disc set wrapped in `AsyncDiscReader`.
pub fn open_disc_set_async(path: &Path) -> Result<(DiscSet, Box<dyn DiscSource>), String> {
    let (set, disc) = open_disc_set(path)?;
    Ok((set, Box::new(AsyncDiscReader::new(disc))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use psx_core::disc::{DATA_SECTOR_BYTES, DiscRegion, MemoryDisc, RAW_SECTOR_BYTES};
    use std::fs;

    #[test]
    fn cue_and_iso_loaders_roundtrip_sectors_and_m3u_playlists() {
        let dir = std::env::temp_dir().join("psx_disc_slice2_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Build a synthetic 2-sector raw Mode 2 BIN + CUE + 2-sector ISO + M3U playlist
        let mut mem = MemoryDisc::build_bootable_psx_iso(&[0x5Au8; 2048], DiscRegion::Pal);
        let mut bin_bytes = Vec::new();
        let mut iso_bytes = Vec::new();
        let mut sec = [0u8; RAW_SECTOR_BYTES];
        for lba in 0..24u32 {
            assert!(mem.read_sector(lba, &mut sec));
            bin_bytes.extend_from_slice(&sec);
            iso_bytes.extend_from_slice(&sec[24..24 + DATA_SECTOR_BYTES]);
        }

        let bin_path = dir.join("disc1.bin");
        let cue_path = dir.join("disc1.cue");
        let iso_path = dir.join("disc2.iso");
        let m3u_path = dir.join("game.m3u");

        fs::write(&bin_path, &bin_bytes).unwrap();
        fs::write(
            &cue_path,
            "FILE \"disc1.bin\" BINARY\n  TRACK 01 MODE2/2352\n    INDEX 01 00:00:00\n",
        )
        .unwrap();
        fs::write(&iso_path, &iso_bytes).unwrap();
        fs::write(&m3u_path, "# Multi-disc test\ndisc1.cue\ndisc2.iso\n").unwrap();

        let (mut set, mut d1) = open_disc_set(&m3u_path).unwrap();
        assert_eq!(set.disc_count(), 2);
        assert_eq!(d1.region(), DiscRegion::Pal);
        let mut read_sec = [0u8; RAW_SECTOR_BYTES];
        assert!(d1.read_sector(16, &mut read_sec));
        assert_eq!(&read_sec[24..30], b"\x01CD001");

        let (idx, mut d2) = set.cycle_next().unwrap();
        assert_eq!(idx, 1);
        assert!(d2.read_sector(21, &mut read_sec));
        assert!(read_sec[24..64].starts_with(b"BOOT = cdrom:\\MAIN.EXE;1"));

        let _ = fs::remove_dir_all(&dir);
    }
}
