//! `.sbi` sidecar Subchannel Q parser for LibCrypt-protected PAL PlayStation 1 discs.
//!
//! Format: 4-byte `"SBI\0"` header followed by repeating entries:
//! - 3 bytes BCD MSF (`mm`, `ss`, `ff`)
//! - 1 byte patch type (`1` = 10-byte full Q, `2` = 3-byte rel MSF, `3` = 3-byte abs MSF)
//! - N payload bytes corresponding to the patch type.

use psx_core::disc::Msf;
use std::collections::HashSet;
use std::fs;
use std::path::Path;

/// Hard upper bound on `.sbi` entries parsed from a single sidecar file.
const MAX_SBI_ENTRIES: usize = 4_096;

/// Lookup set of LibCrypt-protected absolute MSF addresses loaded from an `.sbi` file.
#[derive(Clone, Debug, Default)]
pub struct SbiTable {
    protected: HashSet<Msf>,
}

impl SbiTable {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            protected: HashSet::new(),
        }
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < 4 || &bytes[0..4] != b"SBI\0" {
            return Err("Invalid SBI header (expected magic \"SBI\\0\")");
        }
        let mut protected = HashSet::new();
        let mut pos = 4usize;
        let mut entries = 0usize;

        while pos + 4 <= bytes.len() && entries < MAX_SBI_ENTRIES {
            let mm = bytes[pos];
            let ss = bytes[pos + 1];
            let ff = bytes[pos + 2];
            let patch_type = bytes[pos + 3];
            pos += 4;

            let payload_len = match patch_type {
                1 => 10usize,
                2 | 3 => 3usize,
                _ => return Err("Unsupported SBI subchannel patch type"),
            };
            if pos + payload_len > bytes.len() {
                return Err("Truncated SBI entry payload");
            }
            pos += payload_len;
            entries += 1;

            if let Some(msf) = Msf::from_bcd(mm, ss, ff) {
                protected.insert(msf);
            }
        }

        Ok(Self { protected })
    }

    /// Attempts to load a sidecar `<stem>.sbi` file adjacent to `disc_path`, returning an empty
    /// table if no sidecar exists.
    #[must_use]
    pub fn load_sidecar_for(disc_path: &Path) -> Self {
        let sbi_path = disc_path.with_extension("sbi");
        if let Ok(bytes) = fs::read(&sbi_path)
            && let Ok(table) = Self::parse(&bytes)
        {
            return table;
        }
        Self::empty()
    }

    #[inline]
    #[must_use]
    pub fn is_protected(&self, msf: Msf) -> bool {
        self.protected.contains(&msf)
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.protected.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.protected.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sbi_header_and_type1_type2_entries() {
        let mut data = Vec::new();
        data.extend_from_slice(b"SBI\0");
        // Type 1 entry at 03:12:45 (BCD) + 10 Q bytes
        data.extend_from_slice(&[0x03, 0x12, 0x45, 0x01]);
        data.extend_from_slice(&[0u8; 10]);
        // Type 2 entry at 03:15:00 (BCD) + 3 bytes
        data.extend_from_slice(&[0x03, 0x15, 0x00, 0x02, 0x01, 0x02, 0x03]);

        let table = SbiTable::parse(&data).unwrap();
        assert_eq!(table.len(), 2);
        assert!(table.is_protected(Msf::new(3, 12, 45)));
        assert!(table.is_protected(Msf::new(3, 15, 0)));
        assert!(!table.is_protected(Msf::new(3, 12, 46)));
    }
}
