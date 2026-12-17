//! Sony PlayStation 1 Sound Processing Unit (`SPU`, `0x1F80_1C00..=0x1F80_1FFF`).
//!
//! - 512 KB SPU RAM (`0x00000..=0x7FFFF`) accessible via Manual FIFO (`0x1F80_1DA8`) and `DMA4`.
//! - 24 hardware voices clocked at exact `44,100 Hz` (`1` sample = `768` CPU master cycles).
//! - Sony 4-bit ADPCM decoding, 512-entry 4-tap Gaussian interpolation, pitch modulation (`PMON`),
//!   15-bit LFSR noise (`NON`), 4-phase ADSR envelopes, and fixed/sweep stereo volumes.
//! - 22,050 Hz hardware reverb (`reverb.rs`) and `0x0000..0x0FFF` capture buffers.
//! - Hardware-accurate `IRQ9` comparator triggered on **every** SPU RAM access matching
//!   `SPUIRQADDR * 8` (DMA4, manual transfer, capture writes, reverb, and active ADPCM voices
//!   even when volume is `0x0000`).

pub mod adpcm;
pub mod reverb;

use adpcm::{AdpcmBlockFlags, decode_adpcm_block, gaussian_interpolate};
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use reverb::{REVERB_REG_COUNT, ReverbUnit, SPU_RAM_BYTES};
use serde::{Deserialize, Serialize};

/// Exact CPU master clock cycles per 44,100 Hz SPU sample (`33_868_800 / 44_100 = 768`).
pub const SPU_CYCLES_PER_SAMPLE: u64 = 768;

/// Number of samples batched per `EventKind::SpuCatchUp` tick (`64 * 768 = 49,152` cycles ≈ 1.45 ms).
pub const SPU_CATCHUP_BATCH_SAMPLES: u64 = 64;

/// Tighter catch-up batch when `IRQ9` is armed (`16 * 768 = 12,288` cycles ≈ 0.36 ms).
pub const SPU_IRQ_CATCHUP_BATCH_SAMPLES: u64 = 16;

/// Hard upper bound on samples stepped in a single `catch_up` call.
const MAX_CATCHUP_SAMPLES: u64 = 4_096;

/// Number of hardware SPU voices (`0..24`).
pub const SPU_VOICE_COUNT: usize = 24;

/// Hardware transfer FIFO depth (32 halfwords = 64 bytes).
pub const SPU_TRANSFER_FIFO_CAPACITY: usize = 32;

/// Bounded stereo ring buffer capacity (~92 ms at 44,100 Hz; zero allocations during stepping).
pub const AUDIO_RING_CAPACITY: usize = 4_096;

fn alloc_boxed_ram() -> Box<[u8; SPU_RAM_BYTES]> {
    match vec![0u8; SPU_RAM_BYTES].into_boxed_slice().try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("SPU RAM allocation matches SPU_RAM_BYTES"),
    }
}

fn alloc_boxed_audio_ring() -> Box<[(i16, i16); AUDIO_RING_CAPACITY]> {
    match vec![(0i16, 0i16); AUDIO_RING_CAPACITY]
        .into_boxed_slice()
        .try_into()
    {
        Ok(arr) => arr,
        Err(_) => unreachable!("Audio ring allocation matches AUDIO_RING_CAPACITY"),
    }
}

#[inline(always)]
fn sat16(v: i32) -> i16 {
    v.clamp(-32_768, 32_767) as i16
}

#[inline(always)]
fn mul15(a: i32, b: i16) -> i32 {
    (a * i32::from(b)) >> 15
}

/// Evaluates one step of a PS1 SPU ADSR or Volume Sweep envelope generator.
#[inline]
fn envelope_params(
    mode_exp: bool,
    decreasing: bool,
    shift: u8,
    step_idx: u8,
    current: i32,
) -> (u32, i32) {
    let base_step: i32 = if decreasing {
        [-8, -7, -6, -5][(step_idx & 3) as usize]
    } else {
        [7, 6, 5, 4][(step_idx & 3) as usize]
    };

    let mut cycles = 1u32 << shift.saturating_sub(11).min(20);
    let mut step = base_step << 11u8.saturating_sub(shift);

    if mode_exp {
        if !decreasing && current > 0x6000 {
            cycles = cycles.saturating_mul(4);
        } else if decreasing {
            step = (step * current) >> 15;
        }
    }

    (cycles.max(1), step)
}

/// Fixed or hardware-swept stereo volume channel (`VOL_L`, `VOL_R`, `MVOL_L`, `MVOL_R`).
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct SweepVolume {
    pub raw: u16,
    pub current: i16,
    pub counter: u32,
}

impl SweepVolume {
    #[inline]
    pub fn write(&mut self, val: u16) {
        self.raw = val;
        if (val & 0x8000) == 0 {
            // Fixed signed 15-bit volume shifted left by 1 (-0x8000..+0x7FFE)
            self.current = ((val & 0x7FFF) << 1) as i16;
            self.counter = 0;
        } else {
            self.counter = 0;
        }
    }

    #[inline]
    pub fn tick(&mut self) {
        if (self.raw & 0x8000) == 0 {
            return;
        }
        if self.counter > 0 {
            self.counter -= 1;
            return;
        }
        let mode_exp = (self.raw & 0x4000) != 0;
        let decreasing = (self.raw & 0x2000) != 0;
        let shift = ((self.raw >> 2) & 0x1F) as u8;
        let step_idx = (self.raw & 0x03) as u8;
        let cur = i32::from(self.current);
        let (cycles, step) = envelope_params(mode_exp, decreasing, shift, step_idx, cur);
        let next = if decreasing {
            (cur + step).max(0)
        } else {
            (cur + step).min(0x7FFF)
        };
        self.current = next as i16;
        self.counter = cycles.saturating_sub(1);
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum AdsrPhase {
    #[default]
    Release = 0,
    Attack = 1,
    Decay = 2,
    Sustain = 3,
}

/// Single hardware SPU voice (`0..24`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Voice {
    pub vol_l: SweepVolume,
    pub vol_r: SweepVolume,
    pub pitch: u16,
    pub start_addr: u16,
    pub repeat_addr: u16,
    pub adsr_lo: u16,
    pub adsr_hi: u16,
    pub adsr_level: i16,
    pub adsr_phase: AdsrPhase,
    pub adsr_counter: u32,

    pub cur_addr: u32,
    pub pitch_counter: u32,
    pub old: i32,
    pub older: i32,
    /// Last 3 samples from previous block (`0..3`) + 28 decoded samples (`3..31`).
    pub samples: [i16; 31],
    pub block_flags: AdpcmBlockFlags,
    pub active: bool,
    pub repeat_written_since_kon: bool,
    /// Most recent post-ADSR (pre-volume) voice output for `PMON` and capture buffers.
    pub last_out: i16,
}

impl Default for Voice {
    fn default() -> Self {
        Self::new()
    }
}

impl Voice {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            vol_l: SweepVolume {
                raw: 0,
                current: 0,
                counter: 0,
            },
            vol_r: SweepVolume {
                raw: 0,
                current: 0,
                counter: 0,
            },
            pitch: 0,
            start_addr: 0,
            repeat_addr: 0,
            adsr_lo: 0,
            adsr_hi: 0,
            adsr_level: 0,
            adsr_phase: AdsrPhase::Release,
            adsr_counter: 0,
            cur_addr: 0,
            pitch_counter: 0,
            old: 0,
            older: 0,
            samples: [0; 31],
            block_flags: AdpcmBlockFlags {
                loop_end: false,
                loop_repeat: false,
                loop_start: false,
            },
            active: false,
            repeat_written_since_kon: false,
            last_out: 0,
        }
    }

    fn key_on(&mut self) {
        self.active = true;
        self.cur_addr = (u32::from(self.start_addr) * 8) & (SPU_RAM_BYTES as u32 - 16);
        self.pitch_counter = 0;
        self.old = 0;
        self.older = 0;
        self.samples = [0; 31];
        self.block_flags = AdpcmBlockFlags::default();
        self.adsr_level = 0;
        self.adsr_phase = AdsrPhase::Attack;
        self.adsr_counter = 0;
        self.repeat_written_since_kon = false;
    }

    fn key_off(&mut self) {
        self.adsr_phase = AdsrPhase::Release;
        self.adsr_counter = 0;
    }

    fn tick_adsr(&mut self) {
        if self.adsr_counter > 0 {
            self.adsr_counter -= 1;
            return;
        }

        let cur = i32::from(self.adsr_level);
        match self.adsr_phase {
            AdsrPhase::Attack => {
                let mode_exp = (self.adsr_lo & 0x8000) != 0;
                let shift = ((self.adsr_lo >> 10) & 0x1F) as u8;
                let step_idx = ((self.adsr_lo >> 8) & 0x03) as u8;
                let (cycles, step) = envelope_params(mode_exp, false, shift, step_idx, cur);
                let next = cur + step;
                if next >= 0x7FFF {
                    self.adsr_level = 0x7FFF;
                    self.adsr_phase = AdsrPhase::Decay;
                    self.adsr_counter = 0;
                } else {
                    self.adsr_level = next.max(0) as i16;
                    self.adsr_counter = cycles.saturating_sub(1);
                }
            }
            AdsrPhase::Decay => {
                let shift = ((self.adsr_lo >> 4) & 0x0F) as u8;
                let sustain_lvl = (i32::from((self.adsr_lo & 0x0F) + 1) * 0x800).min(0x7FFF);
                let (cycles, step) = envelope_params(true, true, shift, 0, cur);
                let next = (cur + step).max(0);
                self.adsr_level = next as i16;
                if next <= sustain_lvl {
                    self.adsr_phase = AdsrPhase::Sustain;
                    self.adsr_counter = 0;
                } else {
                    self.adsr_counter = cycles.saturating_sub(1);
                }
            }
            AdsrPhase::Sustain => {
                let mode_exp = (self.adsr_hi & 0x8000) != 0;
                let decreasing = (self.adsr_hi & 0x4000) != 0;
                let shift = ((self.adsr_hi >> 8) & 0x1F) as u8;
                let step_idx = ((self.adsr_hi >> 6) & 0x03) as u8;
                let (cycles, step) = envelope_params(mode_exp, decreasing, shift, step_idx, cur);
                let next = (cur + step).clamp(0, 0x7FFF);
                self.adsr_level = next as i16;
                self.adsr_counter = cycles.saturating_sub(1);
            }
            AdsrPhase::Release => {
                if cur <= 0 {
                    self.adsr_level = 0;
                    return;
                }
                let mode_exp = (self.adsr_hi & 0x0020) != 0;
                let shift = (self.adsr_hi & 0x001F) as u8;
                let (cycles, step) = envelope_params(mode_exp, true, shift, 0, cur);
                let next = (cur + step).max(0);
                self.adsr_level = next as i16;
                self.adsr_counter = cycles.saturating_sub(1);
            }
        }
    }
}

/// Complete PlayStation 1 SPU state.
pub struct Spu {
    ram: Box<[u8; SPU_RAM_BYTES]>,
    voices: [Voice; SPU_VOICE_COUNT],

    pub main_vol_l: SweepVolume,
    pub main_vol_r: SweepVolume,
    pub cd_vol_l: i16,
    pub cd_vol_r: i16,
    pub ext_vol_l: i16,
    pub ext_vol_r: i16,

    kon_reg: u32,
    koff_reg: u32,
    pending_kon: u32,
    pending_koff: u32,
    pmon: u32,
    non: u32,
    eon: u32,
    endx: u32,

    spucnt: u16,
    spudtc: u16,
    spu_irq_addr: u16,
    transfer_addr_reg: u16,
    transfer_addr: u32,
    transfer_fifo: [u16; SPU_TRANSFER_FIFO_CAPACITY],
    transfer_fifo_len: usize,

    irq_flag: bool,
    irq9_raised: bool,
    irq_schedule_dirty: bool,
    dma_busy: bool,

    noise_timer: i32,
    noise_level: u16,
    capture_pos: u16,
    reverb: ReverbUnit,

    unk_1da0: u16,
    unk_1dbc: u16,
    unk_1dbe: u16,

    /// Master clock cycle of the most recently synthesized 44.1 kHz sample.
    last_sync_cycle: u64,

    /// Bounded stereo output ring buffer (`44,100 Hz` signed `i16` pairs).
    out_ring: Box<[(i16, i16); AUDIO_RING_CAPACITY]>,
    out_read: usize,
    out_len: usize,

    /// Bounded CD-DA / XA-ADPCM stereo input ring buffer fed by `CdRom`.
    cd_ring: Box<[(i16, i16); AUDIO_RING_CAPACITY]>,
    cd_read: usize,
    cd_len: usize,
}

/// Serializable snapshot of `Spu` for deterministic save states (`postcard` friendly).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpuSnapshot {
    pub ram: Vec<u8>,
    pub voices: Vec<Voice>,
    pub main_vol_l: SweepVolume,
    pub main_vol_r: SweepVolume,
    pub cd_vol_l: i16,
    pub cd_vol_r: i16,
    pub ext_vol_l: i16,
    pub ext_vol_r: i16,
    pub kon_reg: u32,
    pub koff_reg: u32,
    pub pending_kon: u32,
    pub pending_koff: u32,
    pub pmon: u32,
    pub non: u32,
    pub eon: u32,
    pub endx: u32,
    pub spucnt: u16,
    pub spudtc: u16,
    pub spu_irq_addr: u16,
    pub transfer_addr_reg: u16,
    pub transfer_addr: u32,
    pub transfer_fifo: [u16; SPU_TRANSFER_FIFO_CAPACITY],
    pub transfer_fifo_len: usize,
    pub irq_flag: bool,
    pub irq9_raised: bool,
    pub noise_timer: i32,
    pub noise_level: u16,
    pub capture_pos: u16,
    pub reverb: ReverbUnit,
    pub unk_1da0: u16,
    pub unk_1dbc: u16,
    pub unk_1dbe: u16,
    pub last_sync_cycle: u64,
    pub cd_samples: Vec<(i16, i16)>,
}

impl Default for Spu {
    fn default() -> Self {
        Self::new()
    }
}

impl Spu {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ram: alloc_boxed_ram(),
            voices: core::array::from_fn(|_| Voice::new()),
            main_vol_l: SweepVolume::default(),
            main_vol_r: SweepVolume::default(),
            cd_vol_l: 0,
            cd_vol_r: 0,
            ext_vol_l: 0,
            ext_vol_r: 0,
            kon_reg: 0,
            koff_reg: 0,
            pending_kon: 0,
            pending_koff: 0,
            pmon: 0,
            non: 0,
            eon: 0,
            endx: 0,
            spucnt: 0,
            spudtc: 0x0004,
            spu_irq_addr: 0,
            transfer_addr_reg: 0,
            transfer_addr: 0,
            transfer_fifo: [0; SPU_TRANSFER_FIFO_CAPACITY],
            transfer_fifo_len: 0,
            irq_flag: false,
            irq9_raised: false,
            irq_schedule_dirty: false,
            dma_busy: false,
            noise_timer: 0,
            noise_level: 1,
            capture_pos: 0,
            reverb: ReverbUnit::new(),
            unk_1da0: 0,
            unk_1dbc: 0,
            unk_1dbe: 0,
            last_sync_cycle: 0,
            out_ring: alloc_boxed_audio_ring(),
            out_read: 0,
            out_len: 0,
            cd_ring: alloc_boxed_audio_ring(),
            cd_read: 0,
            cd_len: 0,
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn ram(&self) -> &[u8; SPU_RAM_BYTES] {
        &self.ram
    }

    #[inline(always)]
    #[must_use]
    pub const fn irq_enabled(&self) -> bool {
        (self.spucnt & (1 << 6)) != 0
    }

    #[inline(always)]
    #[must_use]
    pub const fn catchup_period_cycles(&self) -> u64 {
        if self.irq_enabled() {
            SPU_IRQ_CATCHUP_BATCH_SAMPLES * SPU_CYCLES_PER_SAMPLE
        } else {
            SPU_CATCHUP_BATCH_SAMPLES * SPU_CYCLES_PER_SAMPLE
        }
    }

    #[inline(always)]
    pub fn take_irq9(&mut self) -> bool {
        let raised = self.irq9_raised;
        self.irq9_raised = false;
        raised
    }

    #[inline(always)]
    pub fn set_dma_busy(&mut self, busy: bool) {
        self.dma_busy = busy;
    }

    #[inline(always)]
    pub fn take_schedule_dirty(&mut self) -> bool {
        let dirty = self.irq_schedule_dirty;
        self.irq_schedule_dirty = false;
        dirty
    }

    /// Pushes one stereo 44.1 kHz sample from the CD-ROM (CD-DA or XA-ADPCM) into the SPU mixer.
    #[inline]
    pub fn push_cd_audio_sample(&mut self, left: i16, right: i16) {
        if self.cd_len < AUDIO_RING_CAPACITY {
            let write_idx = (self.cd_read + self.cd_len) % AUDIO_RING_CAPACITY;
            self.cd_ring[write_idx] = (left, right);
            self.cd_len += 1;
        } else {
            // Bounded ring: overwrite oldest sample cleanly rather than unbounded growth
            self.cd_ring[self.cd_read] = (left, right);
            self.cd_read = (self.cd_read + 1) % AUDIO_RING_CAPACITY;
        }
    }

    #[inline]
    fn pop_cd_audio_sample(&mut self) -> (i16, i16) {
        if self.cd_len == 0 {
            return (0, 0);
        }
        let sample = self.cd_ring[self.cd_read];
        self.cd_read = (self.cd_read + 1) % AUDIO_RING_CAPACITY;
        self.cd_len -= 1;
        sample
    }

    #[inline]
    fn push_output_sample(&mut self, left: i16, right: i16) {
        if self.out_len < AUDIO_RING_CAPACITY {
            let write_idx = (self.out_read + self.out_len) % AUDIO_RING_CAPACITY;
            self.out_ring[write_idx] = (left, right);
            self.out_len += 1;
        } else {
            self.out_ring[self.out_read] = (left, right);
            self.out_read = (self.out_read + 1) % AUDIO_RING_CAPACITY;
        }
    }

    /// Drains all synthesized 44.1 kHz stereo samples into `out` and returns the count drained.
    pub fn drain_audio_samples(&mut self, out: &mut Vec<(i16, i16)>) -> usize {
        let count = self.out_len;
        if count == 0 {
            return 0;
        }
        out.reserve(count);
        let first_chunk = count.min(AUDIO_RING_CAPACITY - self.out_read);
        out.extend_from_slice(&self.out_ring[self.out_read..self.out_read + first_chunk]);
        let rem = count - first_chunk;
        if rem > 0 {
            out.extend_from_slice(&self.out_ring[..rem]);
        }
        self.out_read = (self.out_read + count) % AUDIO_RING_CAPACITY;
        self.out_len = 0;
        count
    }

    /// Discards buffered output samples (useful in headless benchmarks when audio isn't drained).
    pub fn clear_output_buffer(&mut self) {
        self.out_read = 0;
        self.out_len = 0;
    }

    /// Returns number of buffered stereo output samples awaiting host drain.
    #[inline(always)]
    #[must_use]
    pub const fn buffered_output_samples(&self) -> usize {
        self.out_len
    }

    // ========================================================================
    // SPU RAM Access & Exact `IRQ9` Address Comparator
    // ========================================================================

    #[inline(always)]
    fn irq_byte_addr(&self) -> u32 {
        (u32::from(self.spu_irq_addr) * 8) & (SPU_RAM_BYTES as u32 - 8)
    }

    #[inline(always)]
    fn check_irq_addr(&mut self, byte_addr: u32) {
        if (self.spucnt & (1 << 6)) != 0
            && (byte_addr & (SPU_RAM_BYTES as u32 - 8)) == self.irq_byte_addr()
            && !self.irq_flag
        {
            self.irq_flag = true;
            self.irq9_raised = true;
        }
    }

    #[inline(always)]
    fn read_ram_u16(&mut self, byte_addr: u32) -> u16 {
        let aligned = (byte_addr as usize) & (SPU_RAM_BYTES - 2);
        self.check_irq_addr(aligned as u32);
        u16::from_le_bytes([self.ram[aligned], self.ram[aligned + 1]])
    }

    #[inline(always)]
    fn write_ram_u16(&mut self, byte_addr: u32, val: u16) {
        let aligned = (byte_addr as usize) & (SPU_RAM_BYTES - 2);
        self.check_irq_addr(aligned as u32);
        self.ram[aligned..aligned + 2].copy_from_slice(&val.to_le_bytes());
    }

    fn flush_transfer_fifo(&mut self) {
        let len = self.transfer_fifo_len.min(SPU_TRANSFER_FIFO_CAPACITY);
        for i in 0..len {
            let val = self.transfer_fifo[i];
            let addr = self.transfer_addr;
            self.write_ram_u16(addr, val);
            self.transfer_addr = (addr.wrapping_add(2)) & (SPU_RAM_BYTES as u32 - 2);
        }
        self.transfer_fifo_len = 0;
    }

    /// `DMA4` RAM -> SPU RAM transfer of one 32-bit word (two 16-bit halfwords).
    #[inline]
    pub fn dma_write_word(&mut self, word: u32) {
        let lo = word as u16;
        let hi = (word >> 16) as u16;
        let a0 = self.transfer_addr;
        self.write_ram_u16(a0, lo);
        let a1 = a0.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
        self.write_ram_u16(a1, hi);
        self.transfer_addr = a1.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
    }

    /// `DMA4` SPU RAM -> RAM transfer of one 32-bit word (two 16-bit halfwords).
    #[inline]
    pub fn dma_read_word(&mut self) -> u32 {
        let a0 = self.transfer_addr;
        let lo = self.read_ram_u16(a0);
        let a1 = a0.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
        let hi = self.read_ram_u16(a1);
        self.transfer_addr = a1.wrapping_add(2) & (SPU_RAM_BYTES as u32 - 2);
        u32::from(lo) | (u32::from(hi) << 16)
    }

    // ========================================================================
    // 44.1 kHz Sample Synthesis (`catch_up`)
    // ========================================================================

    /// Advances the SPU by all elapsed 44.1 kHz ticks up to `now_cycle`.
    pub fn catch_up(&mut self, now_cycle: u64) {
        if now_cycle <= self.last_sync_cycle {
            return;
        }
        let elapsed = now_cycle - self.last_sync_cycle;
        let samples = (elapsed / SPU_CYCLES_PER_SAMPLE).min(MAX_CATCHUP_SAMPLES);
        if samples == 0 {
            return;
        }
        self.last_sync_cycle = self
            .last_sync_cycle
            .saturating_add(samples * SPU_CYCLES_PER_SAMPLE);
        // If clock jumped farther than MAX_CATCHUP_SAMPLES, realign cleanly without unbounded catch-up
        if now_cycle.saturating_sub(self.last_sync_cycle)
            >= MAX_CATCHUP_SAMPLES * SPU_CYCLES_PER_SAMPLE
        {
            self.last_sync_cycle = now_cycle - (now_cycle % SPU_CYCLES_PER_SAMPLE);
        }

        for _ in 0..samples {
            self.step_one_sample();
        }
    }

    fn decode_voice_block(&mut self, v_idx: usize) {
        let cur_addr = self.voices[v_idx].cur_addr & (SPU_RAM_BYTES as u32 - 16);
        // Hardware ADPCM block is 16 bytes; check both 8-byte halves against SPUIRQADDR * 8
        self.check_irq_addr(cur_addr);
        self.check_irq_addr((cur_addr + 8) & (SPU_RAM_BYTES as u32 - 8));

        let off = cur_addr as usize;
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&self.ram[off..off + 16]);

        let voice = &mut self.voices[v_idx];
        let mut decoded = [0i16; 28];
        let flags = decode_adpcm_block(&raw, &mut voice.old, &mut voice.older, &mut decoded);
        voice.samples[3..31].copy_from_slice(&decoded);
        voice.block_flags = flags;
        if flags.loop_start && !voice.repeat_written_since_kon {
            voice.repeat_addr = (cur_addr >> 3) as u16;
        }
    }

    fn step_one_sample(&mut self) {
        // 1. Update 15-bit LFSR noise generator
        let noise_step = i32::from((self.spucnt >> 8) & 0x03);
        let noise_shift = u32::from((self.spucnt >> 10) & 0x0F);
        self.noise_timer -= 4 + noise_step;
        if self.noise_timer < 0 {
            self.noise_timer += 0x2_0000i32 >> noise_shift;
            if self.noise_timer < 0 {
                self.noise_timer = 0;
            }
            let parity = ((self.noise_level >> 15)
                ^ (self.noise_level >> 12)
                ^ (self.noise_level >> 11)
                ^ (self.noise_level >> 10)
                ^ 1)
                & 1;
            self.noise_level = (self.noise_level << 1) | parity;
        }
        let noise_sample = self.noise_level as i16;

        // 2. Apply latched KON / KOFF bits for this 44.1 kHz tick
        let kon = self.pending_kon;
        let koff = self.pending_koff;
        self.pending_kon = 0;
        self.pending_koff = 0;
        if kon != 0 {
            self.endx &= !kon;
            for v in 0..SPU_VOICE_COUNT {
                if (kon & (1 << v)) != 0 {
                    self.voices[v].key_on();
                    self.decode_voice_block(v);
                }
            }
        }
        if koff != 0 {
            for (v, voice) in self.voices.iter_mut().enumerate() {
                if (koff & (1 << v)) != 0 {
                    voice.key_off();
                }
            }
        }

        // 3. Step all 24 voices (mixing dry + reverb send buses)
        let mut dry_l: i32 = 0;
        let mut dry_r: i32 = 0;
        let mut rev_in_l: i32 = 0;
        let mut rev_in_r: i32 = 0;
        let mut prev_voice_out: i16 = 0;
        let mut voice1_out: i16 = 0;
        let mut voice3_out: i16 = 0;

        for v in 0..SPU_VOICE_COUNT {
            let bit = 1u32 << v;
            let use_noise = (self.non & bit) != 0;
            let use_pmon = v > 0 && (self.pmon & bit) != 0;
            let use_reverb = (self.eon & bit) != 0;

            let raw_sample = if use_noise {
                noise_sample
            } else {
                let voice = &self.voices[v];
                let idx = ((voice.pitch_counter >> 12) as usize).min(27);
                let frac = ((voice.pitch_counter >> 4) & 0xFF) as usize;
                gaussian_interpolate(
                    frac,
                    voice.samples[idx],
                    voice.samples[idx + 1],
                    voice.samples[idx + 2],
                    voice.samples[idx + 3],
                )
            };

            let pmon_source = prev_voice_out;
            let voice = &mut self.voices[v];
            let post_adsr = mul15(i32::from(raw_sample), voice.adsr_level) as i16;
            voice.last_out = post_adsr;
            prev_voice_out = post_adsr;
            if v == 1 {
                voice1_out = post_adsr;
            } else if v == 3 {
                voice3_out = post_adsr;
            }

            let out_l = mul15(i32::from(post_adsr), voice.vol_l.current);
            let out_r = mul15(i32::from(post_adsr), voice.vol_r.current);
            dry_l += out_l;
            dry_r += out_r;
            if use_reverb {
                rev_in_l += out_l;
                rev_in_r += out_r;
            }

            // Advance ADSR & voice stereo sweep volumes
            voice.tick_adsr();
            voice.vol_l.tick();
            voice.vol_r.tick();

            // Advance ADPCM pitch counter even when voice is muted/silent so IRQ9 triggers accurately!
            if voice.active {
                let mut step = i32::from(voice.pitch);
                if use_pmon {
                    let factor = i32::from(pmon_source) + 0x8000;
                    step = ((step * factor) >> 15) & 0xFFFF;
                }
                let step = (step as u32).min(0x4000);
                voice.pitch_counter = voice.pitch_counter.wrapping_add(step);

                if voice.pitch_counter >= 0x1_C000 {
                    voice.pitch_counter -= 0x1_C000;
                    // Preserve last 3 decoded samples for Gaussian filter across block boundary
                    voice.samples[0] = voice.samples[28];
                    voice.samples[1] = voice.samples[29];
                    voice.samples[2] = voice.samples[30];

                    let flags = voice.block_flags;
                    if flags.loop_end {
                        self.endx |= bit;
                        voice.cur_addr =
                            (u32::from(voice.repeat_addr) * 8) & (SPU_RAM_BYTES as u32 - 16);
                        if !flags.loop_repeat {
                            voice.adsr_phase = AdsrPhase::Release;
                            voice.adsr_level = 0;
                        }
                    } else {
                        voice.cur_addr =
                            voice.cur_addr.wrapping_add(16) & (SPU_RAM_BYTES as u32 - 16);
                    }
                    self.decode_voice_block(v);
                }
            }
        }

        // 4. Mix CD-DA / XA-ADPCM stereo input
        let (cd_raw_l, cd_raw_r) = self.pop_cd_audio_sample();
        let cd_scaled_l = mul15(i32::from(cd_raw_l), self.cd_vol_l);
        let cd_scaled_r = mul15(i32::from(cd_raw_r), self.cd_vol_r);
        if (self.spucnt & 0x0001) != 0 {
            dry_l += cd_scaled_l;
            dry_r += cd_scaled_r;
            if (self.spucnt & 0x0004) != 0 {
                rev_in_l += cd_scaled_l;
                rev_in_r += cd_scaled_r;
            }
        }

        // 5. Write SPU Capture Buffers (`0x0000..0x0FFF`, checking IRQ9 on all 4 writes!)
        let cap_off = u32::from(self.capture_pos) * 2;
        self.write_ram_u16(cap_off, cd_raw_l as u16);
        self.write_ram_u16(0x0400 + cap_off, cd_raw_r as u16);
        self.write_ram_u16(0x0800 + cap_off, voice1_out as u16);
        self.write_ram_u16(0x0C00 + cap_off, voice3_out as u16);
        self.capture_pos = (self.capture_pos + 1) & 0x01FF;

        // 6. Step 22.05 kHz hardware Reverb inside SPU RAM (checking IRQ9 on every access)
        let rev_in_l_sat = sat16(rev_in_l);
        let rev_in_r_sat = sat16(rev_in_r);
        let reverb_write_en = (self.spucnt & 0x0080) != 0;
        let irq_en = (self.spucnt & 0x0040) != 0;
        let irq_addr = self.irq_byte_addr();

        let ((rev_out_l, rev_out_r), irq_hit) = self.reverb.tick(
            rev_in_l_sat,
            rev_in_r_sat,
            reverb_write_en,
            &mut self.ram,
            irq_en,
            irq_addr,
        );
        if irq_hit && !self.irq_flag {
            self.irq_flag = true;
            self.irq9_raised = true;
        }

        // 7. Apply Main Volume & Mute (`SPUCNT.15` = Enable, `SPUCNT.14` = Unmute)
        self.main_vol_l.tick();
        self.main_vol_r.tick();

        let (final_l, final_r) = if (self.spucnt & 0x8000) == 0 {
            (0i16, 0i16)
        } else if (self.spucnt & 0x4000) == 0 {
            // Muted main SPU output (note: CD audio still passes if enabled on PS1 hardware!)
            if (self.spucnt & 0x0001) != 0 {
                (sat16(cd_scaled_l), sat16(cd_scaled_r))
            } else {
                (0i16, 0i16)
            }
        } else {
            let mixed_l = sat16(dry_l + i32::from(rev_out_l));
            let mixed_r = sat16(dry_r + i32::from(rev_out_r));
            (
                sat16(mul15(i32::from(mixed_l), self.main_vol_l.current)),
                sat16(mul15(i32::from(mixed_r), self.main_vol_r.current)),
            )
        };

        self.push_output_sample(final_l, final_r);
    }

    // ========================================================================
    // MMIO Registers (`0x1F80_1C00..=0x1F80_1FFF`)
    // ========================================================================

    #[must_use]
    pub fn read16(&self, phys: u32) -> u16 {
        debug_assert!((0x1F80_1C00..=0x1F80_1FFF).contains(&phys));
        match phys {
            // Voices 0..23 (`0x1F80_1C00..=0x1F80_1D7E`)
            0x1F80_1C00..=0x1F80_1D7E => {
                let v = ((phys - 0x1F80_1C00) >> 4) as usize;
                let reg = (phys & 0x0E) >> 1;
                let voice = &self.voices[v];
                match reg {
                    0 => voice.vol_l.raw,
                    1 => voice.vol_r.raw,
                    2 => voice.pitch,
                    3 => voice.start_addr,
                    4 => voice.adsr_lo,
                    5 => voice.adsr_hi,
                    6 => voice.adsr_level as u16,
                    7 => voice.repeat_addr,
                    _ => unreachable!(),
                }
            }
            0x1F80_1D80 => self.main_vol_l.raw,
            0x1F80_1D82 => self.main_vol_r.raw,
            0x1F80_1D84 => self.reverb.v_lout as u16,
            0x1F80_1D86 => self.reverb.v_rout as u16,
            0x1F80_1D88 => self.kon_reg as u16,
            0x1F80_1D8A => (self.kon_reg >> 16) as u16,
            0x1F80_1D8C => self.koff_reg as u16,
            0x1F80_1D8E => (self.koff_reg >> 16) as u16,
            0x1F80_1D90 => self.pmon as u16,
            0x1F80_1D92 => (self.pmon >> 16) as u16,
            0x1F80_1D94 => self.non as u16,
            0x1F80_1D96 => (self.non >> 16) as u16,
            0x1F80_1D98 => self.eon as u16,
            0x1F80_1D9A => (self.eon >> 16) as u16,
            0x1F80_1D9C => self.endx as u16,
            0x1F80_1D9E => (self.endx >> 16) as u16,
            0x1F80_1DA0 => self.unk_1da0,
            0x1F80_1DA2 => self.reverb.m_base,
            0x1F80_1DA4 => self.spu_irq_addr,
            0x1F80_1DA6 => self.transfer_addr_reg,
            0x1F80_1DA8 => 0, // Write-only transfer FIFO
            0x1F80_1DAA => self.spucnt,
            0x1F80_1DAC => self.spudtc,
            0x1F80_1DAE => self.spustat(),
            0x1F80_1DB0 => self.cd_vol_l as u16,
            0x1F80_1DB2 => self.cd_vol_r as u16,
            0x1F80_1DB4 => self.ext_vol_l as u16,
            0x1F80_1DB6 => self.ext_vol_r as u16,
            0x1F80_1DB8 => self.main_vol_l.current as u16,
            0x1F80_1DBA => self.main_vol_r.current as u16,
            0x1F80_1DBC => self.unk_1dbc,
            0x1F80_1DBE => self.unk_1dbe,
            // Reverb configuration (`0x1F80_1DC0..=0x1F80_1DFE`)
            0x1F80_1DC0..=0x1F80_1DFE => {
                let idx = ((phys - 0x1F80_1DC0) >> 1) as usize;
                self.reverb.regs[idx]
            }
            // Voice internal current stereo volumes (`0x1F80_1E00..=0x1F80_1E5E`)
            0x1F80_1E00..=0x1F80_1E5E => {
                let v = ((phys - 0x1F80_1E00) >> 2) as usize;
                if (phys & 2) == 0 {
                    self.voices[v].vol_l.current as u16
                } else {
                    self.voices[v].vol_r.current as u16
                }
            }
            _ => 0,
        }
    }

    pub fn write16(&mut self, phys: u32, val: u16) {
        debug_assert!((0x1F80_1C00..=0x1F80_1FFF).contains(&phys));
        match phys {
            0x1F80_1C00..=0x1F80_1D7E => {
                let v = ((phys - 0x1F80_1C00) >> 4) as usize;
                let reg = (phys & 0x0E) >> 1;
                let voice = &mut self.voices[v];
                match reg {
                    0 => voice.vol_l.write(val),
                    1 => voice.vol_r.write(val),
                    2 => voice.pitch = val,
                    3 => voice.start_addr = val,
                    4 => voice.adsr_lo = val,
                    5 => voice.adsr_hi = val,
                    6 => voice.adsr_level = val as i16,
                    7 => {
                        voice.repeat_addr = val;
                        voice.repeat_written_since_kon = true;
                    }
                    _ => unreachable!(),
                }
            }
            0x1F80_1D80 => self.main_vol_l.write(val),
            0x1F80_1D82 => self.main_vol_r.write(val),
            0x1F80_1D84 => self.reverb.v_lout = val as i16,
            0x1F80_1D86 => self.reverb.v_rout = val as i16,
            0x1F80_1D88 => {
                self.kon_reg = (self.kon_reg & 0x00FF_0000) | u32::from(val);
                self.pending_kon |= u32::from(val);
            }
            0x1F80_1D8A => {
                let hi = u32::from(val & 0x00FF) << 16;
                self.kon_reg = (self.kon_reg & 0x0000_FFFF) | hi;
                self.pending_kon |= hi;
            }
            0x1F80_1D8C => {
                self.koff_reg = (self.koff_reg & 0x00FF_0000) | u32::from(val);
                self.pending_koff |= u32::from(val);
            }
            0x1F80_1D8E => {
                let hi = u32::from(val & 0x00FF) << 16;
                self.koff_reg = (self.koff_reg & 0x0000_FFFF) | hi;
                self.pending_koff |= hi;
            }
            0x1F80_1D90 => self.pmon = ((self.pmon & 0x00FF_0000) | u32::from(val)) & !1,
            0x1F80_1D92 => {
                self.pmon = (self.pmon & 0x0000_FFFF) | (u32::from(val & 0x00FF) << 16);
            }
            0x1F80_1D94 => self.non = (self.non & 0x00FF_0000) | u32::from(val),
            0x1F80_1D96 => {
                self.non = (self.non & 0x0000_FFFF) | (u32::from(val & 0x00FF) << 16);
            }
            0x1F80_1D98 => self.eon = (self.eon & 0x00FF_0000) | u32::from(val),
            0x1F80_1D9A => {
                self.eon = (self.eon & 0x0000_FFFF) | (u32::from(val & 0x00FF) << 16);
            }
            0x1F80_1D9C | 0x1F80_1D9E => {
                // ENDX is read-only status (writes ignored)
            }
            0x1F80_1DA0 => self.unk_1da0 = val,
            0x1F80_1DA2 => self.reverb.write_mbase(val),
            0x1F80_1DA4 => self.spu_irq_addr = val,
            0x1F80_1DA6 => {
                self.transfer_addr_reg = val;
                self.transfer_addr = (u32::from(val) * 8) & (SPU_RAM_BYTES as u32 - 2);
            }
            0x1F80_1DA8 => {
                if self.transfer_fifo_len < SPU_TRANSFER_FIFO_CAPACITY {
                    self.transfer_fifo[self.transfer_fifo_len] = val;
                    self.transfer_fifo_len += 1;
                }
                if ((self.spucnt >> 4) & 3) == 1 {
                    self.flush_transfer_fifo();
                }
            }
            0x1F80_1DAA => {
                let prev_irq_en = (self.spucnt & (1 << 6)) != 0;
                self.spucnt = val;
                let next_irq_en = (val & (1 << 6)) != 0;
                if !next_irq_en {
                    // Clearing SPUCNT.6 acknowledges and clears SPUSTAT.6 (IRQ9 flag)
                    self.irq_flag = false;
                }
                if prev_irq_en != next_irq_en {
                    self.irq_schedule_dirty = true;
                }
                if ((val >> 4) & 3) == 1 && self.transfer_fifo_len > 0 {
                    self.flush_transfer_fifo();
                }
            }
            0x1F80_1DAC => self.spudtc = val,
            0x1F80_1DAE => {} // SPUSTAT is read-only
            0x1F80_1DB0 => self.cd_vol_l = val as i16,
            0x1F80_1DB2 => self.cd_vol_r = val as i16,
            0x1F80_1DB4 => self.ext_vol_l = val as i16,
            0x1F80_1DB6 => self.ext_vol_r = val as i16,
            0x1F80_1DBC => self.unk_1dbc = val,
            0x1F80_1DBE => self.unk_1dbe = val,
            0x1F80_1DC0..=0x1F80_1DFE => {
                let idx = ((phys - 0x1F80_1DC0) >> 1) as usize;
                if idx < REVERB_REG_COUNT {
                    self.reverb.regs[idx] = val;
                }
            }
            _ => {}
        }
    }

    #[inline]
    #[must_use]
    pub fn spustat(&self) -> u16 {
        let mode = (self.spucnt >> 4) & 3;
        let mut st = self.spucnt & 0x003F;
        if self.irq_flag {
            st |= 1 << 6;
        }
        if mode == 2 {
            st |= (1 << 7) | (1 << 8);
        } else if mode == 3 {
            st |= (1 << 7) | (1 << 9);
        }
        if self.dma_busy {
            st |= 1 << 10;
        }
        if self.capture_pos >= 256 {
            st |= 1 << 11;
        }
        st
    }

    // ========================================================================
    // Save-State Snapshot Helpers
    // ========================================================================

    #[must_use]
    pub fn snapshot(&self) -> SpuSnapshot {
        let mut cd_samples = Vec::with_capacity(self.cd_len);
        for i in 0..self.cd_len {
            cd_samples.push(self.cd_ring[(self.cd_read + i) % AUDIO_RING_CAPACITY]);
        }
        SpuSnapshot {
            ram: self.ram.as_slice().to_vec(),
            voices: self.voices.to_vec(),
            main_vol_l: self.main_vol_l,
            main_vol_r: self.main_vol_r,
            cd_vol_l: self.cd_vol_l,
            cd_vol_r: self.cd_vol_r,
            ext_vol_l: self.ext_vol_l,
            ext_vol_r: self.ext_vol_r,
            kon_reg: self.kon_reg,
            koff_reg: self.koff_reg,
            pending_kon: self.pending_kon,
            pending_koff: self.pending_koff,
            pmon: self.pmon,
            non: self.non,
            eon: self.eon,
            endx: self.endx,
            spucnt: self.spucnt,
            spudtc: self.spudtc,
            spu_irq_addr: self.spu_irq_addr,
            transfer_addr_reg: self.transfer_addr_reg,
            transfer_addr: self.transfer_addr,
            transfer_fifo: self.transfer_fifo,
            transfer_fifo_len: self.transfer_fifo_len,
            irq_flag: self.irq_flag,
            irq9_raised: self.irq9_raised,
            noise_timer: self.noise_timer,
            noise_level: self.noise_level,
            capture_pos: self.capture_pos,
            reverb: self.reverb.clone(),
            unk_1da0: self.unk_1da0,
            unk_1dbc: self.unk_1dbc,
            unk_1dbe: self.unk_1dbe,
            last_sync_cycle: self.last_sync_cycle,
            cd_samples,
        }
    }

    pub fn restore_snapshot(&mut self, snap: SpuSnapshot) -> Result<(), &'static str> {
        if snap.ram.len() != SPU_RAM_BYTES || snap.voices.len() != SPU_VOICE_COUNT {
            return Err("Invalid SPU snapshot buffer lengths");
        }
        self.ram.copy_from_slice(&snap.ram);
        for (dst, src) in self.voices.iter_mut().zip(snap.voices) {
            *dst = src;
        }
        self.main_vol_l = snap.main_vol_l;
        self.main_vol_r = snap.main_vol_r;
        self.cd_vol_l = snap.cd_vol_l;
        self.cd_vol_r = snap.cd_vol_r;
        self.ext_vol_l = snap.ext_vol_l;
        self.ext_vol_r = snap.ext_vol_r;
        self.kon_reg = snap.kon_reg;
        self.koff_reg = snap.koff_reg;
        self.pending_kon = snap.pending_kon;
        self.pending_koff = snap.pending_koff;
        self.pmon = snap.pmon;
        self.non = snap.non;
        self.eon = snap.eon;
        self.endx = snap.endx;
        self.spucnt = snap.spucnt;
        self.spudtc = snap.spudtc;
        self.spu_irq_addr = snap.spu_irq_addr;
        self.transfer_addr_reg = snap.transfer_addr_reg;
        self.transfer_addr = snap.transfer_addr;
        self.transfer_fifo = snap.transfer_fifo;
        self.transfer_fifo_len = snap.transfer_fifo_len.min(SPU_TRANSFER_FIFO_CAPACITY);
        self.irq_flag = snap.irq_flag;
        self.irq9_raised = snap.irq9_raised;
        self.irq_schedule_dirty = true;
        self.noise_timer = snap.noise_timer;
        self.noise_level = snap.noise_level;
        self.capture_pos = snap.capture_pos & 0x01FF;
        self.reverb = snap.reverb;
        self.unk_1da0 = snap.unk_1da0;
        self.unk_1dbc = snap.unk_1dbc;
        self.unk_1dbe = snap.unk_1dbe;
        self.last_sync_cycle = snap.last_sync_cycle;
        self.out_read = 0;
        self.out_len = 0;
        self.cd_read = 0;
        self.cd_len = 0;
        for (l, r) in snap.cd_samples {
            self.push_cd_audio_sample(l, r);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_fifo_flushes_when_spucnt_enters_manual_write_mode() {
        let mut spu = Spu::new();
        spu.write16(0x1F80_1DA6, 0x0200); // Transfer addr = 0x1000
        // Write 2 halfwords BEFORE setting ManualWrite mode (matches PS1 BIOS / PsyQ behavior!)
        spu.write16(0x1F80_1DA8, 0xCAFE);
        spu.write16(0x1F80_1DA8, 0xBABE);
        assert_eq!(&spu.ram()[0x1000..0x1004], &[0, 0, 0, 0]);

        // Enable ManualWrite (bits 5..4 = 01 -> 0x0010)
        spu.write16(0x1F80_1DAA, 0xC010);
        assert_eq!(&spu.ram()[0x1000..0x1004], &[0xFE, 0xCA, 0xBE, 0xBA]);
        assert_eq!(spu.read16(0x1F80_1DA6), 0x0200); // SPUADDR reads back last written register
    }

    #[test]
    fn muted_active_adpcm_voice_still_triggers_irq9_at_spuirqaddr() {
        let mut spu = Spu::new();
        // Place two silent ADPCM blocks at 0x1000 and 0x1010 (first non-looping, second triggers IRQ9)
        spu.write16(0x1F80_1DA6, 0x0200); // 0x1000
        spu.write16(0x1F80_1DAA, 0xC010); // Enable + Unmute + ManualWrite
        for _ in 0..16 {
            spu.write16(0x1F80_1DA8, 0x0000); // 32 bytes (2 blocks)
        }

        // Arm IRQ9 at 0x1010 (0x0202 * 8) with voice 0 completely MUTED (vol = 0, adsr = slow)
        spu.write16(0x1F80_1DA4, 0x0202);
        spu.write16(0x1F80_1C00, 0x0000); // Voice 0 Vol L = 0
        spu.write16(0x1F80_1C02, 0x0000); // Voice 0 Vol R = 0
        spu.write16(0x1F80_1C04, 0x1000); // Pitch = 44.1 kHz (1 sample/tick)
        spu.write16(0x1F80_1C06, 0x0200); // Start = 0x1000
        spu.write16(0x1F80_1DAA, 0xC040); // Enable + Unmute + IRQ9 Enable (bit 6)
        spu.write16(0x1F80_1D88, 0x0001); // KON voice 0

        // Step 27 samples: still in block 0 (0x1000), IRQ9 must NOT have fired
        spu.catch_up(27 * SPU_CYCLES_PER_SAMPLE);
        assert!(!spu.take_irq9());
        assert_eq!(spu.spustat() & (1 << 6), 0);

        // Step 2 more samples: crosses 28-sample boundary into block 1 (0x1010) -> IRQ9 fires!
        spu.catch_up(29 * SPU_CYCLES_PER_SAMPLE);
        assert!(spu.take_irq9());
        assert_ne!(spu.spustat() & (1 << 6), 0);

        // Clearing SPUCNT.6 clears SPUSTAT.6
        spu.write16(0x1F80_1DAA, 0xC000);
        assert_eq!(spu.spustat() & (1 << 6), 0);
    }

    #[test]
    fn voice_adpcm_playback_produces_nonzero_stereo_audio() {
        let mut spu = Spu::new();
        // Write a loud filter-0 ADPCM block at 0x1000 (shift = 0, nibbles = +7)
        spu.write16(0x1F80_1DA6, 0x0200);
        spu.write16(0x1F80_1DAA, 0xC010);
        spu.write16(0x1F80_1DA8, 0x0200); // header=0x00 (filter 0, shift 0), flags=0x02 (loop)
        for _ in 0..7 {
            spu.write16(0x1F80_1DA8, 0x7777); // 4 nibbles of +7
        }

        spu.write16(0x1F80_1D80, 0x3FFF); // Main Vol L = max
        spu.write16(0x1F80_1D82, 0x3FFF); // Main Vol R = max
        spu.write16(0x1F80_1C00, 0x3FFF); // Voice 0 Vol L = max
        spu.write16(0x1F80_1C02, 0x3FFF); // Voice 0 Vol R = max
        spu.write16(0x1F80_1C04, 0x1000); // Pitch = 1.0x
        spu.write16(0x1F80_1C06, 0x0200); // Start = 0x1000
        spu.write16(0x1F80_1C08, 0x000F); // Fastest attack (shift=0, step=+7), max sustain
        spu.write16(0x1F80_1C0A, 0x0000);
        spu.write16(0x1F80_1DAA, 0xC000); // Enable + Unmute
        spu.write16(0x1F80_1D88, 0x0001); // KON voice 0

        spu.catch_up(32 * SPU_CYCLES_PER_SAMPLE);
        let mut out = Vec::new();
        let n = spu.drain_audio_samples(&mut out);
        assert_eq!(n, 32);
        assert!(
            out.iter().any(|&(l, r)| l > 1_000 && r > 1_000),
            "Expected loud positive ADPCM output, got {out:?}"
        );
    }
}
