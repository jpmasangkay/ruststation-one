//! PS1 SPU 22.05 kHz hardware reverb unit (`0x1F80_1DC0..=0x1F80_1DFE`).
//!
//! Operates inside the SPU RAM ring `[mBASE * 8 .. 0x80000)` using 4 comb filters
//! and 2 Schroeder all-pass filters per stereo channel, clocked at half the 44.1 kHz
//! SPU rate (22,050 Hz). Every SPU RAM read/write performed by the reverb engine
//! checks the SPU `IRQ9` address comparator.

use serde::{Deserialize, Serialize};

pub const SPU_RAM_BYTES: usize = 512 * 1024;
pub const REVERB_REG_COUNT: usize = 32;

/// Indices into the 32 hardware reverb MMIO registers (`0x1F80_1DC0..=0x1F80_1DFE`).
pub mod reg {
    pub const DAPF1: usize = 0;
    pub const DAPF2: usize = 1;
    pub const VIIR: usize = 2;
    pub const VCOMB1: usize = 3;
    pub const VCOMB2: usize = 4;
    pub const VCOMB3: usize = 5;
    pub const VCOMB4: usize = 6;
    pub const VWALL: usize = 7;
    pub const VAPF1: usize = 8;
    pub const VAPF2: usize = 9;
    pub const MLSAME: usize = 10;
    pub const MRSAME: usize = 11;
    pub const MLCOMB1: usize = 12;
    pub const MRCOMB1: usize = 13;
    pub const MLCOMB2: usize = 14;
    pub const MRCOMB2: usize = 15;
    pub const DLSAME: usize = 16;
    pub const DRSAME: usize = 17;
    pub const MLDIFF: usize = 18;
    pub const MRDIFF: usize = 19;
    pub const MLCOMB3: usize = 20;
    pub const MRCOMB3: usize = 21;
    pub const MLCOMB4: usize = 22;
    pub const MRCOMB4: usize = 23;
    pub const DLDIFF: usize = 24;
    pub const DRDIFF: usize = 25;
    pub const MLAPF1: usize = 26;
    pub const MRAPF1: usize = 27;
    pub const MLAPF2: usize = 28;
    pub const MRAPF2: usize = 29;
    pub const VLIN: usize = 30;
    pub const VRIN: usize = 31;
}

/// Hardware SPU reverb state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReverbUnit {
    /// Reverb Output Volume Left (`0x1F80_1D84`) & Right (`0x1F80_1D86`).
    pub v_lout: i16,
    pub v_rout: i16,
    /// `0x1F80_1DA2` `mBASE` (in 8-byte units).
    pub m_base: u16,
    /// Current byte pointer inside `[m_base * 8 .. 0x80000)`.
    pub buffer_addr: u32,
    /// Raw 32 halfword reverb MMIO registers (`0x1F80_1DC0..=0x1F80_1DFE`).
    pub regs: [u16; REVERB_REG_COUNT],
    /// Toggles every 44.1 kHz sample so reverb ticks at 22,050 Hz.
    pub phase_odd: bool,
    /// Last 22.05 kHz reverb output held across the pair of 44.1 kHz ticks.
    pub last_out_l: i16,
    pub last_out_r: i16,
}

impl Default for ReverbUnit {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn sat16(v: i32) -> i32 {
    v.clamp(-32_768, 32_767)
}

#[inline(always)]
fn mul15(a: i32, b: i16) -> i32 {
    (a * i32::from(b)) >> 15
}

impl ReverbUnit {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            v_lout: 0,
            v_rout: 0,
            m_base: 0,
            buffer_addr: 0,
            regs: [0; REVERB_REG_COUNT],
            phase_odd: false,
            last_out_l: 0,
            last_out_r: 0,
        }
    }

    #[inline(always)]
    pub fn write_mbase(&mut self, val: u16) {
        self.m_base = val;
        self.buffer_addr = (u32::from(val) * 8) & (SPU_RAM_BYTES as u32 - 2);
    }

    #[inline(always)]
    fn base_bytes(&self) -> u32 {
        (u32::from(self.m_base) * 8) & (SPU_RAM_BYTES as u32 - 2)
    }

    /// Computes a byte address inside `[mBASE * 8 .. 0x80000)` relative to `self.buffer_addr`.
    #[inline(always)]
    fn wrap_addr(&self, offset_bytes: i32) -> u32 {
        let base = self.base_bytes();
        let len = (SPU_RAM_BYTES as u32).saturating_sub(base).max(2);
        let rel = self.buffer_addr.saturating_sub(base) as i64 + i64::from(offset_bytes);
        let wrapped = rel.rem_euclid(i64::from(len)) as u32;
        (base + wrapped) & (SPU_RAM_BYTES as u32 - 2)
    }

    #[inline(always)]
    fn reg_addr(&self, idx: usize) -> i32 {
        i32::from(self.regs[idx]) * 8
    }

    #[inline(always)]
    fn reg_i16(&self, idx: usize) -> i16 {
        self.regs[idx] as i16
    }

    /// Steps one 44.1 kHz SPU tick. On even ticks executes the 22.05 kHz hardware reverb
    /// filter network directly against `ram`, returning `((out_l, out_r), irq_hit)`.
    pub fn tick(
        &mut self,
        in_l: i16,
        in_r: i16,
        writes_enabled: bool,
        ram: &mut [u8; SPU_RAM_BYTES],
        irq_en: bool,
        irq_addr: u32,
    ) -> ((i16, i16), bool) {
        self.phase_odd = !self.phase_odd;
        if !self.phase_odd {
            return ((self.last_out_l, self.last_out_r), false);
        }

        let mut irq_hit = false;
        let read_ram = |ram: &[u8; SPU_RAM_BYTES], addr: u32, hit: &mut bool| -> i16 {
            let a = (addr as usize) & (SPU_RAM_BYTES - 2);
            if irq_en && ((a as u32) & (SPU_RAM_BYTES as u32 - 8)) == irq_addr {
                *hit = true;
            }
            i16::from_le_bytes([ram[a], ram[a + 1]])
        };
        let write_ram = |ram: &mut [u8; SPU_RAM_BYTES], addr: u32, val: i16, hit: &mut bool| {
            let a = (addr as usize) & (SPU_RAM_BYTES - 2);
            if irq_en && ((a as u32) & (SPU_RAM_BYTES as u32 - 8)) == irq_addr {
                *hit = true;
            }
            ram[a..a + 2].copy_from_slice(&val.to_le_bytes());
        };

        let v_iir = self.reg_i16(reg::VIIR);
        let v_wall = self.reg_i16(reg::VWALL);
        let v_comb1 = self.reg_i16(reg::VCOMB1);
        let v_comb2 = self.reg_i16(reg::VCOMB2);
        let v_comb3 = self.reg_i16(reg::VCOMB3);
        let v_comb4 = self.reg_i16(reg::VCOMB4);
        let v_apf1 = self.reg_i16(reg::VAPF1);
        let v_apf2 = self.reg_i16(reg::VAPF2);
        let v_lin = self.reg_i16(reg::VLIN);
        let v_rin = self.reg_i16(reg::VRIN);

        let lin = mul15(i32::from(in_l), v_lin);
        let rin = mul15(i32::from(in_r), v_rin);

        let m_lsame = self.reg_addr(reg::MLSAME);
        let m_rsame = self.reg_addr(reg::MRSAME);
        let d_lsame = self.reg_addr(reg::DLSAME);
        let d_rsame = self.reg_addr(reg::DRSAME);
        let m_ldiff = self.reg_addr(reg::MLDIFF);
        let m_rdiff = self.reg_addr(reg::MRDIFF);
        let d_ldiff = self.reg_addr(reg::DLDIFF);
        let d_rdiff = self.reg_addr(reg::DRDIFF);

        // Same-side reflection
        let lsame_prev = i32::from(read_ram(ram, self.wrap_addr(m_lsame - 2), &mut irq_hit));
        let lsame_src = i32::from(read_ram(ram, self.wrap_addr(d_lsame), &mut irq_hit));
        let lsame_new =
            sat16(mul15(sat16(lin + mul15(lsame_src, v_wall) - lsame_prev), v_iir) + lsame_prev);
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_lsame), lsame_new as i16, &mut irq_hit);
        }

        let rsame_prev = i32::from(read_ram(ram, self.wrap_addr(m_rsame - 2), &mut irq_hit));
        let rsame_src = i32::from(read_ram(ram, self.wrap_addr(d_rsame), &mut irq_hit));
        let rsame_new =
            sat16(mul15(sat16(rin + mul15(rsame_src, v_wall) - rsame_prev), v_iir) + rsame_prev);
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_rsame), rsame_new as i16, &mut irq_hit);
        }

        // Different-side reflection
        let ldiff_prev = i32::from(read_ram(ram, self.wrap_addr(m_ldiff - 2), &mut irq_hit));
        let ldiff_src = i32::from(read_ram(ram, self.wrap_addr(d_rdiff), &mut irq_hit));
        let ldiff_new =
            sat16(mul15(sat16(lin + mul15(ldiff_src, v_wall) - ldiff_prev), v_iir) + ldiff_prev);
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_ldiff), ldiff_new as i16, &mut irq_hit);
        }

        let rdiff_prev = i32::from(read_ram(ram, self.wrap_addr(m_rdiff - 2), &mut irq_hit));
        let rdiff_src = i32::from(read_ram(ram, self.wrap_addr(d_ldiff), &mut irq_hit));
        let rdiff_new =
            sat16(mul15(sat16(rin + mul15(rdiff_src, v_wall) - rdiff_prev), v_iir) + rdiff_prev);
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_rdiff), rdiff_new as i16, &mut irq_hit);
        }

        // Early echo: 4-tap comb filter per channel
        let mut l_out = sat16(
            mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MLCOMB1)),
                    &mut irq_hit,
                )),
                v_comb1,
            ) + mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MLCOMB2)),
                    &mut irq_hit,
                )),
                v_comb2,
            ) + mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MLCOMB3)),
                    &mut irq_hit,
                )),
                v_comb3,
            ) + mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MLCOMB4)),
                    &mut irq_hit,
                )),
                v_comb4,
            ),
        );
        let mut r_out = sat16(
            mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MRCOMB1)),
                    &mut irq_hit,
                )),
                v_comb1,
            ) + mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MRCOMB2)),
                    &mut irq_hit,
                )),
                v_comb2,
            ) + mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MRCOMB3)),
                    &mut irq_hit,
                )),
                v_comb3,
            ) + mul15(
                i32::from(read_ram(
                    ram,
                    self.wrap_addr(self.reg_addr(reg::MRCOMB4)),
                    &mut irq_hit,
                )),
                v_comb4,
            ),
        );

        // Late reverb: Schroeder All-Pass Filter 1
        let d_apf1 = self.reg_addr(reg::DAPF1);
        let m_lapf1 = self.reg_addr(reg::MLAPF1);
        let m_rapf1 = self.reg_addr(reg::MRAPF1);

        let lapf1_delayed = i32::from(read_ram(
            ram,
            self.wrap_addr(m_lapf1 - d_apf1),
            &mut irq_hit,
        ));
        l_out = sat16(l_out - mul15(lapf1_delayed, v_apf1));
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_lapf1), l_out as i16, &mut irq_hit);
        }
        l_out = sat16(mul15(l_out, v_apf1) + lapf1_delayed);

        let rapf1_delayed = i32::from(read_ram(
            ram,
            self.wrap_addr(m_rapf1 - d_apf1),
            &mut irq_hit,
        ));
        r_out = sat16(r_out - mul15(rapf1_delayed, v_apf1));
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_rapf1), r_out as i16, &mut irq_hit);
        }
        r_out = sat16(mul15(r_out, v_apf1) + rapf1_delayed);

        // Late reverb: Schroeder All-Pass Filter 2
        let d_apf2 = self.reg_addr(reg::DAPF2);
        let m_lapf2 = self.reg_addr(reg::MLAPF2);
        let m_rapf2 = self.reg_addr(reg::MRAPF2);

        let lapf2_delayed = i32::from(read_ram(
            ram,
            self.wrap_addr(m_lapf2 - d_apf2),
            &mut irq_hit,
        ));
        l_out = sat16(l_out - mul15(lapf2_delayed, v_apf2));
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_lapf2), l_out as i16, &mut irq_hit);
        }
        l_out = sat16(mul15(l_out, v_apf2) + lapf2_delayed);

        let rapf2_delayed = i32::from(read_ram(
            ram,
            self.wrap_addr(m_rapf2 - d_apf2),
            &mut irq_hit,
        ));
        r_out = sat16(r_out - mul15(rapf2_delayed, v_apf2));
        if writes_enabled {
            write_ram(ram, self.wrap_addr(m_rapf2), r_out as i16, &mut irq_hit);
        }
        r_out = sat16(mul15(r_out, v_apf2) + rapf2_delayed);

        // Advance reverb ring buffer pointer by 1 halfword (2 bytes), wrapping at 0x80000 -> mBASE*8
        let next = self.buffer_addr + 2;
        self.buffer_addr = if next >= SPU_RAM_BYTES as u32 {
            self.base_bytes()
        } else {
            next
        };

        self.last_out_l = sat16(mul15(l_out, self.v_lout)) as i16;
        self.last_out_r = sat16(mul15(r_out, self.v_rout)) as i16;
        ((self.last_out_l, self.last_out_r), irq_hit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn reverb_wraps_inside_mbase_window_and_respects_write_enable() {
        let mut rev = ReverbUnit::new();
        rev.write_mbase(0xFFFC); // Base = 0x7FFE0 (32-byte work area)
        rev.v_lout = 0x7FFF;
        rev.v_rout = 0x7FFF;
        rev.regs[reg::VLIN] = 0x7FFF;
        rev.regs[reg::VIIR] = 0x7FFF;
        rev.regs[reg::VCOMB1] = 0x7FFF;
        rev.regs[reg::MLSAME] = 0;
        rev.regs[reg::MLCOMB1] = 0;
        rev.regs[reg::MRSAME] = 1;
        rev.regs[reg::MLDIFF] = 2;
        rev.regs[reg::MRDIFF] = 3;
        rev.regs[reg::MLAPF1] = 2;
        rev.regs[reg::MRAPF1] = 3;
        rev.regs[reg::MLAPF2] = 2;
        rev.regs[reg::MRAPF2] = 3;

        let mut ram: alloc::boxed::Box<[u8; SPU_RAM_BYTES]> = vec![0u8; SPU_RAM_BYTES]
            .into_boxed_slice()
            .try_into()
            .unwrap();

        // First call with writes disabled must NOT modify SPU RAM
        let (_, hit0) = rev.tick(12_000, 0, false, &mut ram, true, 0x7FFE0);
        assert!(hit0, "Reverb read at 0x7FFE0 must still trigger IRQ9");
        assert!(ram[0x7FFE0..0x80000].iter().all(|&b| b == 0));

        // Advance past odd phase, then tick with writes enabled
        let _ = rev.tick(12_000, 0, true, &mut ram, false, 0);
        let ((out_l, _), _) = rev.tick(12_000, 0, true, &mut ram, false, 0);
        assert!(ram[..0x7FFE0].iter().all(|&b| b == 0));
        assert!(ram[0x7FFE0..0x80000].iter().any(|&b| b != 0));
        assert!(out_l > 0);
    }
}
