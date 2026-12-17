//! Deterministic, versioned PlayStation 1 save states (`postcard` + 16-byte header + CRC-32).
//!
//! Binary layout:
//! - Bytes `0..8`:   Magic `b"PSXSTATE"`
//! - Bytes `8..12`:  Format version (`u32`, little-endian)
//! - Bytes `12..16`: IEEE CRC-32 checksum over bytes `16..` (`u32`, little-endian)
//! - Bytes `16..`:   `postcard`-encoded `SaveStatePayload` (CPU, GTE, Scheduler, Bus, RAM,
//!   Scratchpad, GPU/VRAM, SPU/SPU RAM, CD-ROM, MDEC, DMA, Timers, SIO0 + Memory Cards;
//!   excludes BIOS ROM and host CD-ROM disc bytes).

use crate::bus::{BusSnapshot, GpuBackend};
use crate::cpu::Cpu;
use crate::gpu::crc32_bytes;
use crate::scheduler::EventScheduler;
use crate::system::System;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

pub const SAVESTATE_MAGIC: &[u8; 8] = b"PSXSTATE";
pub const SAVESTATE_VERSION: u32 = 1;
pub const SAVESTATE_HEADER_BYTES: usize = 16;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SaveStateError {
    TooShort,
    InvalidMagic,
    UnsupportedVersion(u32),
    ChecksumMismatch { expected: u32, actual: u32 },
    SerializationFailed,
    DeserializationFailed,
    RestoreFailed(&'static str),
}

impl core::fmt::Display for SaveStateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooShort => write!(f, "Save state is shorter than 16-byte header"),
            Self::InvalidMagic => write!(f, "Invalid save state magic (expected \"PSXSTATE\")"),
            Self::UnsupportedVersion(v) => write!(
                f,
                "Unsupported save state version {v} (expected {SAVESTATE_VERSION})"
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "Save state CRC-32 mismatch (expected {expected:#010X}, got {actual:#010X})"
            ),
            Self::SerializationFailed => write!(f, "Failed to serialize save state payload"),
            Self::DeserializationFailed => write!(f, "Failed to deserialize save state payload"),
            Self::RestoreFailed(msg) => write!(f, "Failed to restore save state: {msg}"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SaveStatePayload {
    pub cpu: Cpu,
    pub scheduler: EventScheduler,
    pub frame_count: u64,
    pub exe_sideloaded: bool,
    pub bus: BusSnapshot,
}

/// Serializes the full deterministic console state into a versioned, CRC-32 protected byte blob.
pub fn encode_savestate<G: GpuBackend>(sys: &System<G>) -> Result<Vec<u8>, SaveStateError> {
    let bus = sys.bus.snapshot().map_err(SaveStateError::RestoreFailed)?;
    let payload = SaveStatePayload {
        cpu: sys.cpu.clone(),
        scheduler: sys.scheduler.clone(),
        frame_count: sys.frame_count(),
        exe_sideloaded: sys.exe_sideloaded(),
        bus,
    };
    let encoded_payload =
        postcard::to_allocvec(&payload).map_err(|_| SaveStateError::SerializationFailed)?;
    let crc = crc32_bytes(&encoded_payload);

    let mut out = Vec::with_capacity(SAVESTATE_HEADER_BYTES + encoded_payload.len());
    out.extend_from_slice(SAVESTATE_MAGIC);
    out.extend_from_slice(&SAVESTATE_VERSION.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&encoded_payload);
    Ok(out)
}

/// Validates header magic, format version, and IEEE CRC-32, then restores the full console state.
pub fn decode_savestate<G: GpuBackend>(
    sys: &mut System<G>,
    bytes: &[u8],
) -> Result<(), SaveStateError> {
    if bytes.len() < SAVESTATE_HEADER_BYTES {
        return Err(SaveStateError::TooShort);
    }
    if &bytes[0..8] != SAVESTATE_MAGIC {
        return Err(SaveStateError::InvalidMagic);
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != SAVESTATE_VERSION {
        return Err(SaveStateError::UnsupportedVersion(version));
    }
    let expected_crc = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let payload_bytes = &bytes[SAVESTATE_HEADER_BYTES..];
    let actual_crc = crc32_bytes(payload_bytes);
    if actual_crc != expected_crc {
        return Err(SaveStateError::ChecksumMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let payload: SaveStatePayload =
        postcard::from_bytes(payload_bytes).map_err(|_| SaveStateError::DeserializationFailed)?;
    sys.bus
        .restore_snapshot(payload.bus)
        .map_err(SaveStateError::RestoreFailed)?;
    sys.cpu = payload.cpu;
    sys.scheduler = payload.scheduler;
    sys.restore_runtime_counters(payload.frame_count, payload.exe_sideloaded);
    Ok(())
}

/// Computes a deterministic IEEE CRC-32 digest across CPU, Main RAM, Scratchpad, GPU VRAM, and SPU RAM.
#[must_use]
pub fn compute_state_hash_crc32<G: GpuBackend>(sys: &System<G>) -> u32 {
    let mut digest = Vec::with_capacity(64);
    digest.extend_from_slice(&sys.cpu.pc.to_le_bytes());
    digest.extend_from_slice(&sys.cpu.next_pc.to_le_bytes());
    digest.extend_from_slice(&sys.scheduler.now().to_le_bytes());
    digest.extend_from_slice(&sys.frame_count().to_le_bytes());
    digest.extend_from_slice(&crc32_bytes(sys.bus.ram()).to_le_bytes());
    digest.extend_from_slice(&crc32_bytes(sys.bus.scratchpad()).to_le_bytes());
    digest.extend_from_slice(&sys.bus.gpu.vram_crc32().to_le_bytes());
    digest.extend_from_slice(&crc32_bytes(sys.bus.spu.ram()).to_le_bytes());
    for &r in &sys.cpu.regs {
        digest.extend_from_slice(&r.to_le_bytes());
    }
    crc32_bytes(&digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exe::PsxExe;
    use alloc::vec;

    #[test]
    fn savestate_roundtrip_is_bit_identical_and_detects_corruption() {
        let mut sys = System::new_headless();
        sys.install_biosless_kernel_stub();

        // Small PS-X EXE exercising CPU ALU, RAM writes, GP0 rectangle drawing, and SPU RAM writes
        let code_words: [u32; 10] = [
            0x3C08_8002, // lui   $t0, 0x8002
            0x2409_0001, // addiu $t1, $zero, 1
            0x3C0A_1F80, // lui   $t2, 0x1F80
            0x3C0B_02FF, // lui   $t3, 0x02FF (GP0 Quick Fill color)
            0xAD09_0000, // sw    $t1, 0($t0)
            0x2529_0007, // addiu $t1, $t1, 7
            0xAD4B_1810, // sw    $t3, 0x1810($t2)
            0x0000_0000, // nop
            0x1000_FFFB, // b     loop (-5)
            0x0000_0000, // nop
        ];
        let mut raw_exe = vec![0u8; 0x800 + code_words.len() * 4];
        raw_exe[0..8].copy_from_slice(b"PS-X EXE");
        raw_exe[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        raw_exe[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        raw_exe[0x1C..0x20].copy_from_slice(&((code_words.len() * 4) as u32).to_le_bytes());
        for (i, w) in code_words.iter().enumerate() {
            raw_exe[0x800 + i * 4..0x800 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let exe = PsxExe::parse(&raw_exe).unwrap();
        sys.apply_exe_now(&exe);

        // Run 3 frames -> save state
        for _ in 0..3 {
            sys.step_frame();
        }
        let blob = sys.save_state().expect("save_state must succeed");
        assert_eq!(&blob[0..8], SAVESTATE_MAGIC);

        // Run 4 more frames and record full RAM + VRAM + SPU + CPU hash
        for _ in 0..4 {
            sys.step_frame();
        }
        let expected_hash = sys.state_hash_crc32();

        // Corrupt a payload byte -> must fail with ChecksumMismatch!
        let mut bad_blob = blob.clone();
        let last = bad_blob.len() - 1;
        bad_blob[last] ^= 0xFF;
        assert!(matches!(
            sys.load_state(&bad_blob),
            Err(SaveStateError::ChecksumMismatch { .. })
        ));

        // Load clean save state, run 4 frames again -> hash MUST be bit-identical!
        sys.load_state(&blob).expect("load_state must succeed");
        for _ in 0..4 {
            sys.step_frame();
        }
        assert_eq!(sys.state_hash_crc32(), expected_hash);
    }
}
