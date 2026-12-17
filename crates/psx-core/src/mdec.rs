//! Sony PlayStation 1 Macroblock Decoder (`MDEC`, `0x1F80_1820` `MDEC0`, `0x1F80_1824` `MDEC1`).
//!
//! Supports all 3 hardware commands:
//! - Cmd 1: Decode Macroblock (`4-bit`, `8-bit`, `24-bit`, `15-bit` + signed + set-bit-15)
//! - Cmd 2: Set Quantization Table (64-byte luma + optional 64-byte chroma)
//! - Cmd 3: Set 64-entry `i16` IDCT Scale Table
//!
//! Includes bounded `VecDeque` input/output FIFOs, exact zig-zag dequantization, two-pass
//! separable 8×8 integer IDCT, YCbCr→RGB conversion, and realistic scheduled busy timing.

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// Hard upper bound on words buffered inside MDEC input/output FIFOs (64K words = 256 KB).
pub const MAX_MDEC_FIFO_WORDS: usize = 65_536;

/// Hard upper bound on macroblocks decoded per single command invocation.
const MAX_MACROBLOCKS_PER_CMD: usize = 2_048;

/// Approximate CPU cycles per decoded color macroblock (~448–5,376 cycles on real PS1 hardware).
const CYCLES_PER_COLOR_MB: u64 = 2_048;
const CYCLES_PER_MONO_MB: u64 = 448;

/// Standard JPEG / PS1 zig-zag scan order (maps zig-zag index `0..64` -> natural 8×8 index).
#[rustfmt::skip]
const ZAGZIG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
enum MdecCommand {
    #[default]
    Idle = 0,
    DecodeMacroblock = 1,
    SetQuantTable = 2,
    SetScaleTable = 3,
}

mod serde_u8_64 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(arr: &[u8; 64], s: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 64], D::Error> {
        let v = alloc::vec::Vec::<u8>::deserialize(d)?;
        v.try_into()
            .map_err(|_| serde::de::Error::custom("expected 64 bytes"))
    }
}

mod serde_i16_64 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(arr: &[i16; 64], s: S) -> Result<S::Ok, S::Error> {
        arr.as_slice().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[i16; 64], D::Error> {
        let v = alloc::vec::Vec::<i16>::deserialize(d)?;
        v.try_into()
            .map_err(|_| serde::de::Error::custom("expected 64 i16 values"))
    }
}

/// Complete PlayStation 1 MDEC state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Mdec {
    command: MdecCommand,
    params_remaining: u16,
    /// True right after reset (bits 15..0 report `0x0000` instead of `0xFFFF`).
    fresh_reset: bool,

    data_out_depth: u8,
    data_out_signed: bool,
    data_out_bit15: bool,
    current_block: u8,

    enable_dma_in: bool,
    enable_dma_out: bool,
    cmd_busy: bool,

    /// Luma (`iq_y`) and Chroma (`iq_uv`) 64-byte quantization tables in zig-zag order.
    #[serde(with = "serde_u8_64")]
    iq_y: [u8; 64],
    #[serde(with = "serde_u8_64")]
    iq_uv: [u8; 64],
    set_quant_color: bool,

    /// 64-entry signed 16-bit IDCT scale table (loaded by Cmd 3).
    #[serde(with = "serde_i16_64")]
    scale_table: [i16; 64],

    /// Buffered parameter words for the active command.
    in_words: Vec<u32>,
    /// Decoded output words waiting for CPU reads (`0x1F80_1820`) or `DMA1` (`MDECout`).
    out_fifo: VecDeque<u32>,

    /// Pending scheduler delay for `EventKind::MdecComplete`.
    pending_complete_delay: Option<u64>,
}

impl Default for Mdec {
    fn default() -> Self {
        Self::new()
    }
}

impl Mdec {
    #[must_use]
    pub fn new() -> Self {
        let mut mdec = Self {
            command: MdecCommand::Idle,
            params_remaining: 0,
            fresh_reset: true,
            data_out_depth: 0,
            data_out_signed: false,
            data_out_bit15: false,
            current_block: 4, // Cr (gives reset status 0x8004_0000)
            enable_dma_in: false,
            enable_dma_out: false,
            cmd_busy: false,
            iq_y: [1; 64],
            iq_uv: [1; 64],
            set_quant_color: false,
            scale_table: [0; 64],
            in_words: Vec::new(),
            out_fifo: VecDeque::new(),
            pending_complete_delay: None,
        };
        mdec.reset();
        mdec
    }

    pub fn reset(&mut self) {
        self.command = MdecCommand::Idle;
        self.params_remaining = 0;
        self.fresh_reset = true;
        self.data_out_depth = 0;
        self.data_out_signed = false;
        self.data_out_bit15 = false;
        self.current_block = 4;
        self.enable_dma_in = false;
        self.enable_dma_out = false;
        self.cmd_busy = false;
        self.in_words.clear();
        self.out_fifo.clear();
        self.pending_complete_delay = None;
    }

    #[inline(always)]
    pub fn take_complete_delay(&mut self) -> Option<u64> {
        self.pending_complete_delay.take()
    }

    #[inline(always)]
    #[must_use]
    pub fn out_fifo_len(&self) -> usize {
        self.out_fifo.len()
    }

    #[inline(always)]
    #[must_use]
    pub const fn dma_in_enabled(&self) -> bool {
        self.enable_dma_in
    }

    #[inline(always)]
    #[must_use]
    pub const fn dma_out_enabled(&self) -> bool {
        self.enable_dma_out
    }

    /// Called when `EventKind::MdecComplete` fires to clear `MDEC_STATUS.29` (Command Busy).
    pub fn on_complete_event(&mut self) {
        if self.command == MdecCommand::Idle {
            self.cmd_busy = false;
        }
    }

    /// Reads `MDEC1` Status register (`0x1F80_1824`).
    #[must_use]
    pub fn read_status(&self) -> u32 {
        let mut st = 0u32;
        if self.out_fifo.is_empty() {
            st |= 1 << 31; // Data-Out FIFO Empty
        }
        if self.in_words.len() >= MAX_MDEC_FIFO_WORDS {
            st |= 1 << 30; // Data-In FIFO Full
        }
        if self.cmd_busy || self.command != MdecCommand::Idle {
            st |= 1 << 29; // Command Busy
        }
        if self.enable_dma_in && self.command != MdecCommand::Idle && self.params_remaining > 0 {
            st |= 1 << 28; // Data-In Request (DMA0)
        }
        if self.enable_dma_out && !self.out_fifo.is_empty() {
            st |= 1 << 27; // Data-Out Request (DMA1)
        }
        st |= u32::from(self.data_out_depth & 3) << 25;
        st |= u32::from(self.data_out_signed) << 24;
        st |= u32::from(self.data_out_bit15) << 23;
        st |= u32::from(self.current_block & 7) << 16;

        let rem_bits = if self.fresh_reset {
            0x0000
        } else if self.params_remaining == 0 {
            0xFFFF
        } else {
            self.params_remaining.wrapping_sub(1)
        };
        st | u32::from(rem_bits)
    }

    /// Writes `MDEC1` Control register (`0x1F80_1824`).
    pub fn write_control(&mut self, val: u32) {
        if (val & 0x8000_0000) != 0 {
            self.reset();
        }
        self.enable_dma_in = (val & 0x4000_0000) != 0;
        self.enable_dma_out = (val & 0x2000_0000) != 0;
    }

    /// Reads one 32-bit word from `MDEC0` Data-Out FIFO (`0x1F80_1820` or `DMA1`).
    #[inline]
    pub fn read_data(&mut self) -> u32 {
        self.out_fifo.pop_front().unwrap_or(0)
    }

    /// Writes one 32-bit command or parameter word to `MDEC0` (`0x1F80_1820` or `DMA0`).
    pub fn write_command_or_param(&mut self, word: u32) {
        if self.command == MdecCommand::Idle {
            self.start_command(word);
            return;
        }

        if self.in_words.len() < MAX_MDEC_FIFO_WORDS {
            self.in_words.push(word);
        }
        self.params_remaining = self.params_remaining.saturating_sub(1);
        if self.params_remaining == 0 {
            self.finish_active_command();
        }
    }

    fn start_command(&mut self, word: u32) {
        self.fresh_reset = false;
        self.data_out_depth = ((word >> 27) & 3) as u8;
        self.data_out_signed = ((word >> 26) & 1) != 0;
        self.data_out_bit15 = ((word >> 25) & 1) != 0;
        self.in_words.clear();

        match word >> 29 {
            1 => {
                // Cmd 1: Decode Macroblock(s)
                let param_words = (word & 0xFFFF) as u16;
                if param_words == 0 {
                    self.command = MdecCommand::Idle;
                    self.params_remaining = 0;
                    self.cmd_busy = false;
                } else {
                    self.command = MdecCommand::DecodeMacroblock;
                    self.params_remaining = param_words;
                    self.cmd_busy = true;
                    self.out_fifo.clear();
                }
            }
            2 => {
                // Cmd 2: Set Quant Table(s)
                self.set_quant_color = (word & 1) != 0;
                self.command = MdecCommand::SetQuantTable;
                self.params_remaining = if self.set_quant_color { 32 } else { 16 };
                self.cmd_busy = true;
            }
            3 => {
                // Cmd 3: Set Scale Table (64 x i16 = 32 words)
                self.command = MdecCommand::SetScaleTable;
                self.params_remaining = 32;
                self.cmd_busy = true;
            }
            _ => {
                // Invalid / NOP command
                self.command = MdecCommand::Idle;
                self.params_remaining = 0;
                self.cmd_busy = false;
            }
        }
    }

    fn finish_active_command(&mut self) {
        let cmd = self.command;
        self.command = MdecCommand::Idle;

        match cmd {
            MdecCommand::SetQuantTable => {
                for (i, &w) in self.in_words.iter().take(16).enumerate() {
                    let b = w.to_le_bytes();
                    self.iq_y[i * 4..i * 4 + 4].copy_from_slice(&b);
                }
                if self.set_quant_color {
                    for (i, &w) in self.in_words.iter().skip(16).take(16).enumerate() {
                        let b = w.to_le_bytes();
                        self.iq_uv[i * 4..i * 4 + 4].copy_from_slice(&b);
                    }
                }
                self.in_words.clear();
                self.cmd_busy = false;
            }
            MdecCommand::SetScaleTable => {
                for (i, &w) in self.in_words.iter().take(32).enumerate() {
                    self.scale_table[i * 2] = (w & 0xFFFF) as i16;
                    self.scale_table[i * 2 + 1] = ((w >> 16) & 0xFFFF) as i16;
                }
                self.in_words.clear();
                self.cmd_busy = false;
            }
            MdecCommand::DecodeMacroblock => {
                let decoded_mbs = self.decode_macroblock_stream();
                self.in_words.clear();
                let per_mb = if self.data_out_depth <= 1 {
                    CYCLES_PER_MONO_MB
                } else {
                    CYCLES_PER_COLOR_MB
                };
                let delay = (decoded_mbs as u64 * per_mb).clamp(448, 65_536);
                self.cmd_busy = true;
                self.pending_complete_delay = Some(delay);
            }
            MdecCommand::Idle => {}
        }
    }

    // ========================================================================
    // RLE Unpack, Zig-Zag Dequantization, 8x8 Integer IDCT & YCbCr->RGB
    // ========================================================================

    fn decode_macroblock_stream(&mut self) -> usize {
        // Flatten 32-bit input words into 16-bit RLE halfwords
        let mut halfwords = Vec::with_capacity(self.in_words.len() * 2);
        for &w in &self.in_words {
            halfwords.push((w & 0xFFFF) as u16);
            halfwords.push(((w >> 16) & 0xFFFF) as u16);
        }

        let mut pos = 0usize;
        let mut macroblocks = 0usize;

        match self.data_out_depth {
            // 4-bit or 8-bit monochrome: 1 Y block (8x8) per macroblock
            0 | 1 => {
                let mut y_blk = [0i16; 64];
                while macroblocks < MAX_MACROBLOCKS_PER_CMD {
                    self.current_block = 0; // Y1
                    if !self.rl_decode_block(&halfwords, &mut pos, true, &mut y_blk) {
                        break;
                    }
                    self.emit_mono_block(&y_blk);
                    macroblocks += 1;
                }
            }
            // 24-bit or 15-bit color: Cr, Cb, Y1, Y2, Y3, Y4 -> 16x16 color macroblock
            _ => {
                let mut cr = [0i16; 64];
                let mut cb = [0i16; 64];
                let mut y1 = [0i16; 64];
                let mut y2 = [0i16; 64];
                let mut y3 = [0i16; 64];
                let mut y4 = [0i16; 64];

                while macroblocks < MAX_MACROBLOCKS_PER_CMD {
                    self.current_block = 4;
                    if !self.rl_decode_block(&halfwords, &mut pos, false, &mut cr) {
                        break;
                    }
                    self.current_block = 5;
                    if !self.rl_decode_block(&halfwords, &mut pos, false, &mut cb) {
                        break;
                    }
                    self.current_block = 0;
                    if !self.rl_decode_block(&halfwords, &mut pos, true, &mut y1) {
                        break;
                    }
                    self.current_block = 1;
                    if !self.rl_decode_block(&halfwords, &mut pos, true, &mut y2) {
                        break;
                    }
                    self.current_block = 2;
                    if !self.rl_decode_block(&halfwords, &mut pos, true, &mut y3) {
                        break;
                    }
                    self.current_block = 3;
                    if !self.rl_decode_block(&halfwords, &mut pos, true, &mut y4) {
                        break;
                    }
                    self.emit_color_macroblock(&cr, &cb, &y1, &y2, &y3, &y4);
                    macroblocks += 1;
                }
            }
        }

        self.current_block = 4; // Returns to Cr (4) when idle
        macroblocks
    }

    #[inline(always)]
    const fn sign_ext10(raw: u16) -> i32 {
        (((raw & 0x03FF) << 6) as i16 >> 6) as i32
    }

    fn rl_decode_block(
        &self,
        src: &[u16],
        pos: &mut usize,
        is_luma: bool,
        out_block: &mut [i16; 64],
    ) -> bool {
        let mut blk = [0i32; 64];
        let qt = if is_luma { &self.iq_y } else { &self.iq_uv };

        // Skip leading 0xFE00 padding halfwords
        while *pos < src.len() && src[*pos] == 0xFE00 {
            *pos += 1;
        }
        if *pos >= src.len() {
            return false;
        }

        let first = src[*pos];
        *pos += 1;

        let q_scale = ((first >> 10) & 0x3F) as i32;
        let dc_raw = Self::sign_ext10(first);
        let dc_val = if q_scale == 0 {
            (dc_raw * 2).clamp(-1024, 1023)
        } else {
            (dc_raw * i32::from(qt[0])).clamp(-1024, 1023)
        };

        let mut k = 0usize;
        if q_scale == 0 {
            blk[0] = dc_val;
        } else {
            blk[ZAGZIG[0]] = dc_val;
        }

        // Hardware MDEC stops immediately once k reaches 63 (the final 64th coefficient);
        // blocks ending at k == 63 (e.g. run=62 halfword 0xF800) have NO trailing 0xFE00!
        while k < 63 && *pos < src.len() {
            let n = src[*pos];
            *pos += 1;
            if n == 0xFE00 {
                break;
            }
            let run = ((n >> 10) & 0x3F) as usize;
            k += run + 1;
            if k >= 64 {
                break;
            }
            let ac_raw = Self::sign_ext10(n);
            if q_scale == 0 {
                blk[k] = (ac_raw * 2).clamp(-1024, 1023);
            } else {
                // PSX-SPX exact: arithmetic right shift by 3 after +4 rounding (NOT truncating `/`!)
                let mut val = (ac_raw * i32::from(qt[k]) * q_scale + 4) >> 3;
                val = val.clamp(-1024, 1023);
                blk[ZAGZIG[k]] = val;
            }
        }

        self.idct_core(&blk, out_block);
        true
    }

    /// Two-pass separable 8×8 integer IDCT using the hardware `scale_table` loaded via Cmd 3.
    fn idct_core(&self, src: &[i32; 64], dst: &mut [i16; 64]) {
        let mut tmp = [0i32; 64];

        // Pass 1: Columns (transposes into tmp[x * 8 + y])
        for x in 0..8usize {
            for y in 0..8usize {
                let mut sum = 0i32;
                for z in 0..8usize {
                    sum += src[x + z * 8] * i32::from(self.scale_table[y + z * 8]);
                }
                tmp[x * 8 + y] = (sum + 0x8000) >> 16;
            }
        }

        // Pass 2: Rows (transposes back into dst[x * 8 + y], clamped to signed 8-bit [-128, +127])
        for x in 0..8usize {
            for y in 0..8usize {
                let mut sum = 0i32;
                for z in 0..8usize {
                    sum += tmp[x + z * 8] * i32::from(self.scale_table[y + z * 8]);
                }
                let val = ((sum + 0x8000) >> 16).clamp(-128, 127);
                dst[x * 8 + y] = val as i16;
            }
        }
    }

    #[inline]
    fn push_out_word(&mut self, word: u32) {
        if self.out_fifo.len() < MAX_MDEC_FIFO_WORDS {
            self.out_fifo.push_back(word);
        }
    }

    fn emit_mono_block(&mut self, y_blk: &[i16; 64]) {
        let bias = if self.data_out_signed { 0 } else { 128 };
        if self.data_out_depth == 0 {
            // 4-bit monochrome: 64 pixels -> 32 bytes -> 8 u32 words (2 nibbles/byte)
            let mut bytes = [0u8; 32];
            for i in 0..32 {
                let p0 = ((i32::from(y_blk[i * 2]) + bias).clamp(0, 255) as u8) >> 4;
                let p1 = ((i32::from(y_blk[i * 2 + 1]) + bias).clamp(0, 255) as u8) >> 4;
                bytes[i] = (p0 & 0x0F) | ((p1 & 0x0F) << 4);
            }
            for chunk in bytes.as_chunks::<4>().0 {
                self.push_out_word(u32::from_le_bytes(*chunk));
            }
        } else {
            // 8-bit monochrome: 64 pixels -> 64 bytes -> 16 u32 words
            let mut bytes = [0u8; 64];
            for (dst, &y) in bytes.iter_mut().zip(y_blk.iter()) {
                let v = i32::from(y) + bias;
                *dst = if self.data_out_signed {
                    v.clamp(-128, 127) as i8 as u8
                } else {
                    v.clamp(0, 255) as u8
                };
            }
            for chunk in bytes.as_chunks::<4>().0 {
                self.push_out_word(u32::from_le_bytes(*chunk));
            }
        }
    }

    fn emit_color_macroblock(
        &mut self,
        cr_blk: &[i16; 64],
        cb_blk: &[i16; 64],
        y1: &[i16; 64],
        y2: &[i16; 64],
        y3: &[i16; 64],
        y4: &[i16; 64],
    ) {
        // Compute 16x16 RGB888 macroblock pixels
        let mut rgb = [(0u8, 0u8, 0u8); 256];
        let y_quads = [
            (y1, 0usize, 0usize),
            (y2, 8usize, 0usize),
            (y3, 0usize, 8usize),
            (y4, 8usize, 8usize),
        ];

        for (y_blk, x_off, y_off) in y_quads {
            for ly in 0..8usize {
                for lx in 0..8usize {
                    let px = x_off + lx;
                    let py = y_off + ly;
                    let c_idx = (py >> 1) * 8 + (px >> 1);
                    let cr = i32::from(cr_blk[c_idx]);
                    let cb = i32::from(cb_blk[c_idx]);
                    let y = i32::from(y_blk[ly * 8 + lx]);

                    let r_delta = (1436 * cr + 512) >> 10;
                    let g_delta = (-352 * cb - 731 * cr + 512) >> 10;
                    let b_delta = (1815 * cb + 512) >> 10;

                    let r = (y + r_delta).clamp(-128, 127);
                    let g = (y + g_delta).clamp(-128, 127);
                    let b = (y + b_delta).clamp(-128, 127);

                    let to_u8 = |v: i32| -> u8 {
                        if self.data_out_signed {
                            v as i8 as u8
                        } else {
                            (v + 128) as u8
                        }
                    };
                    rgb[py * 16 + px] = (to_u8(r), to_u8(g), to_u8(b));
                }
            }
        }

        if self.data_out_depth == 2 {
            // 24-bit RGB: 16*16*3 = 768 bytes = 192 packed 32-bit little-endian words
            let mut bytes = [0u8; 768];
            for (i, &(r, g, b)) in rgb.iter().enumerate() {
                bytes[i * 3] = r;
                bytes[i * 3 + 1] = g;
                bytes[i * 3 + 2] = b;
            }
            for chunk in bytes.as_chunks::<4>().0 {
                self.push_out_word(u32::from_le_bytes(*chunk));
            }
        } else {
            // 15-bit RGB555: 16*16 = 256 pixels = 128 packed 32-bit words (2 pixels/word)
            let bit15 = u16::from(self.data_out_bit15) << 15;
            for pair in rgb.as_chunks::<2>().0 {
                let p0 = ((u16::from(pair[0].0) >> 3)
                    | ((u16::from(pair[0].1) >> 3) << 5)
                    | ((u16::from(pair[0].2) >> 3) << 10)
                    | bit15) as u32;
                let p1 = ((u16::from(pair[1].0) >> 3)
                    | ((u16::from(pair[1].1) >> 3) << 5)
                    | ((u16::from(pair[1].2) >> 3) << 10)
                    | bit15) as u32;
                self.push_out_word(p0 | (p1 << 16));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_psx_scale_table() -> [i16; 64] {
        // Standard PsyQ MDEC IDCT scale table (row 0 = 0x5A82)
        [
            0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, 0x5A82, //
            0x7D8A, 0x6A6D, 0x471C, 0x18F8, -0x18F8, -0x471C, -0x6A6D, -0x7D8A, //
            0x7641, 0x30FB, -0x30FB, -0x7641, -0x7641, -0x30FB, 0x30FB, 0x7641, //
            0x6A6D, -0x18F8, -0x7D8A, -0x471C, 0x471C, 0x7D8A, 0x18F8, -0x6A6D, //
            0x5A82, -0x5A82, -0x5A82, 0x5A82, 0x5A82, -0x5A82, -0x5A82, 0x5A82, //
            0x471C, -0x7D8A, 0x18F8, 0x6A6D, -0x6A6D, -0x18F8, 0x7D8A, -0x471C, //
            0x30FB, -0x7641, 0x7641, -0x30FB, -0x30FB, 0x7641, -0x7641, 0x30FB, //
            0x18F8, -0x471C, 0x6A6D, -0x7D8A, 0x7D8A, -0x6A6D, 0x471C, -0x18F8,
        ]
    }

    #[test]
    fn mdec_decodes_15bit_and_24bit_flat_white_macroblock_accurately() {
        let mut mdec = Mdec::new();
        assert_eq!(mdec.read_status(), 0x8004_0000);

        // Load Quant tables (Cmd 2 color = 1, all entries = 2)
        mdec.write_command_or_param((2 << 29) | 1);
        for _ in 0..32 {
            mdec.write_command_or_param(0x0202_0202);
        }

        // Load standard PsyQ Scale Table (Cmd 3)
        let scale = standard_psx_scale_table();
        mdec.write_command_or_param(3 << 29);
        for pair in scale.as_chunks::<2>().0 {
            let w = u32::from(pair[0] as u16) | (u32::from(pair[1] as u16) << 16);
            mdec.write_command_or_param(w);
        }

        // Decode 1 flat bright white color macroblock in 15-bit mode with bit15 = 1:
        // Cr DC=0, Cb DC=0, Y1..Y4 DC=+508 (508 * qt[0]=2 = 1016 -> IDCT = +127 -> +128 = 255)
        let dc_zero: u16 = 1 << 10; // q_scale = 1, dc = 0
        let dc_white: u16 = (1 << 10) | 508; // q_scale = 1, dc = +508
        let eob: u16 = 0xFE00;
        let stream_hw: [u16; 12] = [
            dc_zero, eob, // Cr
            dc_zero, eob, // Cb
            dc_white, eob, // Y1
            dc_white, eob, // Y2
            dc_white, eob, // Y3
            dc_white, eob, // Y4
        ];
        // Cmd 1: depth = 3 (15-bit), signed = 0, bit15 = 1, 6 u32 words
        mdec.write_command_or_param((1 << 29) | (3 << 27) | (1 << 25) | 6);
        for pair in stream_hw.as_chunks::<2>().0 {
            mdec.write_command_or_param(u32::from(pair[0]) | (u32::from(pair[1]) << 16));
        }

        assert_eq!(mdec.out_fifo_len(), 128);
        assert!(mdec.take_complete_delay().is_some());
        // Every pixel must be RGB555 white with bit15 set (0xFFFF)!
        for _ in 0..128 {
            assert_eq!(mdec.read_data(), 0xFFFF_FFFF);
        }
        mdec.on_complete_event();
        assert_eq!(mdec.read_status() & (1 << 29), 0);
    }

    #[test]
    fn mdec_decodes_8bit_monochrome_block() {
        let mut mdec = Mdec::new();
        mdec.write_command_or_param(2 << 29); // Luma quant only, qt = 1
        for _ in 0..16 {
            mdec.write_command_or_param(0x0101_0101);
        }
        let scale = standard_psx_scale_table();
        mdec.write_command_or_param(3 << 29);
        for pair in scale.as_chunks::<2>().0 {
            mdec.write_command_or_param(
                u32::from(pair[0] as u16) | (u32::from(pair[1] as u16) << 16),
            );
        }

        // Cmd 1: depth = 1 (8-bit mono), 1 word = [DC=0 (q=1), EOB=0xFE00] -> mid-gray 0x80
        mdec.write_command_or_param((1 << 29) | (1 << 27) | 1);
        mdec.write_command_or_param(0xFE00_0400);
        assert_eq!(mdec.out_fifo_len(), 16);
        for _ in 0..16 {
            assert_eq!(mdec.read_data(), 0x8080_8080);
        }

        // Regression test: back-to-back blocks ending at k == 63 via 0xF800 (run=62, no 0xFE00!)
        // must NOT consume the next block's DC halfword!
        mdec.write_command_or_param((1 << 29) | (1 << 27) | 2);
        mdec.write_command_or_param(0xF800_0400); // Block 0: DC=0, run=62 -> k=63 done
        mdec.write_command_or_param(0xF800_0400); // Block 1: DC=0, run=62 -> k=63 done
        assert_eq!(mdec.out_fifo_len(), 32);
    }
}
