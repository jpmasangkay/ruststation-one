//! Parallel/Precision Geometry Transform Pipeline (PGXP) shadow state (`no_std + alloc`).
//!
//! Captures pre-truncation subpixel screen coordinates `(x, y)` and camera-space depth `z`
//! produced by GTE `RTPS`/`RTPT`, propagating them through `SWC2`/`LWC2`/`MFC2`/`MTC2`/`LW`/`SW`
//! and validating each entry against the raw packed PS1 `SXY` word (`raw_sxy`) before feeding
//! `psx-gpu-wgpu`.

use crate::bus::{RAM_BYTES, SCRATCHPAD_BYTES};
use alloc::vec;
use alloc::vec::Vec;

const RAM_WORDS: usize = RAM_BYTES / 4;
const SCRATCHPAD_WORDS: usize = SCRATCHPAD_BYTES / 4;

/// Floating-point shadow vertex paired with the exact packed PS1 `SXY` (`(sy << 16) | sx`) word.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PgxpVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub valid: bool,
    pub raw_sxy: u32,
}

impl PgxpVertex {
    pub const INVALID: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        valid: false,
        raw_sxy: 0,
    };

    /// Returns `true` if this entry is valid and matches the raw GP0 vertex word `word`.
    #[inline(always)]
    #[must_use]
    pub fn matches_word(self, word: u32) -> bool {
        self.valid && self.raw_sxy == word && self.z.is_finite() && self.z > 0.0
    }
}

/// Shadow tracking tables for PGXP Memory/Geometry propagation (lazily allocated when enabled).
#[derive(Clone, Debug)]
pub struct PgxpMemory {
    enabled: bool,
    disable_2d: bool,
    gpr: [PgxpVertex; 32],
    scratchpad: [PgxpVertex; SCRATCHPAD_WORDS],
    /// Lazily allocated 524,288-entry RAM shadow table (empty when disabled).
    ram: Vec<PgxpVertex>,
}

impl Default for PgxpMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl PgxpMemory {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: false,
            disable_2d: false,
            gpr: [PgxpVertex::INVALID; 32],
            scratchpad: [PgxpVertex::INVALID; SCRATCHPAD_WORDS],
            ram: Vec::new(),
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline(always)]
    #[must_use]
    pub const fn disable_2d(&self) -> bool {
        self.disable_2d
    }

    pub fn set_disable_2d(&mut self, disable: bool) {
        self.disable_2d = disable;
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        if self.enabled == enabled {
            return;
        }
        self.enabled = enabled;
        if enabled {
            if self.ram.len() != RAM_WORDS {
                self.ram = vec![PgxpVertex::INVALID; RAM_WORDS];
            } else {
                self.ram.fill(PgxpVertex::INVALID);
            }
        } else {
            self.ram.clear();
            self.ram.shrink_to_fit();
        }
        self.gpr.fill(PgxpVertex::INVALID);
        self.scratchpad.fill(PgxpVertex::INVALID);
    }

    pub fn clear(&mut self) {
        if !self.enabled {
            return;
        }
        self.gpr.fill(PgxpVertex::INVALID);
        self.scratchpad.fill(PgxpVertex::INVALID);
        self.ram.fill(PgxpVertex::INVALID);
    }

    #[inline(always)]
    #[must_use]
    pub fn read_gpr(&self, reg: u8, word: u32) -> PgxpVertex {
        if !self.enabled || reg == 0 {
            return PgxpVertex::INVALID;
        }
        let v = self.gpr[(reg & 31) as usize];
        if v.matches_word(word) {
            v
        } else {
            PgxpVertex::INVALID
        }
    }

    #[inline(always)]
    pub fn write_gpr(&mut self, reg: u8, v: PgxpVertex) {
        if !self.enabled || reg == 0 {
            return;
        }
        self.gpr[(reg & 31) as usize] = v;
    }

    #[inline(always)]
    pub fn invalidate_gpr(&mut self, reg: u8) {
        if self.enabled && reg != 0 {
            self.gpr[(reg & 31) as usize].valid = false;
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn read_ram_word(&self, phys: u32, word: u32) -> PgxpVertex {
        if !self.enabled || self.ram.len() != RAM_WORDS {
            return PgxpVertex::INVALID;
        }
        let idx = ((phys as usize) & (RAM_BYTES - 4)) >> 2;
        let v = self.ram[idx];
        if v.matches_word(word) {
            v
        } else {
            PgxpVertex::INVALID
        }
    }

    #[inline(always)]
    pub fn write_ram_word(&mut self, phys: u32, v: PgxpVertex) {
        if !self.enabled || self.ram.len() != RAM_WORDS {
            return;
        }
        let idx = ((phys as usize) & (RAM_BYTES - 4)) >> 2;
        self.ram[idx] = v;
    }

    #[inline(always)]
    pub fn invalidate_ram_word(&mut self, phys: u32) {
        if !self.enabled || self.ram.len() != RAM_WORDS {
            return;
        }
        let idx = ((phys as usize) & (RAM_BYTES - 4)) >> 2;
        self.ram[idx].valid = false;
    }

    pub fn invalidate_ram_page(&mut self, page: usize) {
        if !self.enabled || self.ram.len() != RAM_WORDS {
            return;
        }
        let start = (page & 511) * 1024;
        for slot in &mut self.ram[start..start + 1024] {
            slot.valid = false;
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn read_scratchpad_word(&self, phys: u32, word: u32) -> PgxpVertex {
        if !self.enabled {
            return PgxpVertex::INVALID;
        }
        let idx = ((phys as usize) & (SCRATCHPAD_BYTES - 4)) >> 2;
        let v = self.scratchpad[idx];
        if v.matches_word(word) {
            v
        } else {
            PgxpVertex::INVALID
        }
    }

    #[inline(always)]
    pub fn write_scratchpad_word(&mut self, phys: u32, v: PgxpVertex) {
        if !self.enabled {
            return;
        }
        let idx = ((phys as usize) & (SCRATCHPAD_BYTES - 4)) >> 2;
        self.scratchpad[idx] = v;
    }

    #[inline(always)]
    pub fn invalidate_scratchpad_word(&mut self, phys: u32) {
        if !self.enabled {
            return;
        }
        let idx = ((phys as usize) & (SCRATCHPAD_BYTES - 4)) >> 2;
        self.scratchpad[idx].valid = false;
    }
}
