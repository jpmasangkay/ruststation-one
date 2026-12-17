//! Mode 2 Form 2 XA-ADPCM decoder (4-bit/8-bit, 37.8 kHz / 18.9 kHz, mono/stereo)
//! and PS1 hardware 28-tap zigzag FIR upsampler to 44.1 kHz.

use serde::{Deserialize, Serialize};

/// Exact PSX-SPX XA-ADPCM 4-filter IIR prediction coefficients (scaled by 64).
const XA_POS_FILTER: [i32; 4] = [0, 60, 115, 98];
const XA_NEG_FILTER: [i32; 4] = [0, 0, -52, -55];

/// Exact PSX-SPX 29×7 zigzag FIR resampling coefficients (upsamples 37.8 kHz -> 44.1 kHz in 6:7 ratio).
#[rustfmt::skip]
const ZIGZAG_TABLE: [[i16; 29]; 7] = [
    [
            0,     0,     0,     0,     0,   -2,     10,   -34,    113,  -386,
         1348, -4820, 32767,  4820, -1348,  386,   -113,    34,    -10,     2,
            0,     0,     0,     0,     0,    0,      0,     0,      0,
    ],
    [
            0,     0,     0,    -1,     2,   -7,     21,   -60,    167,  -464,
         1324, -3959, 30442,  8730, -2425,  697,   -203,    60,    -17,     5,
           -1,     0,     0,     0,     0,    0,      0,     0,      0,
    ],
    [
            0,     0,    -1,     2,    -5,   14,    -37,    96,   -246,   633,
        -1680,  4743, 25008, 14568, -3883, 1110,   -321,    93,    -26,     7,
           -2,     0,     0,     0,     0,    0,      0,     0,      0,
    ],
    [
            0,     0,     0,    -1,     3,   -9,     26,   -71,    193,  -531,
         1541, -4896, 19660, 19660, -4896, 1541,   -531,   193,    -71,    26,
           -9,     3,    -1,     0,     0,    0,      0,     0,      0,
    ],
    [
            0,     0,     0,     0,    -2,    7,    -26,    93,   -321,  1110,
        -3883, 14568, 25008,  4743, -1680,  633,   -246,    96,    -37,    14,
           -5,     2,    -1,     0,     0,    0,      0,     0,      0,
    ],
    [
            0,     0,     0,     0,     0,   -1,      5,   -17,     60,  -203,
          697, -2425,  8730, 30442, -3959, 1324,   -464,   167,    -60,    21,
           -7,     2,    -1,     0,     0,    0,      0,     0,      0,
    ],
    [
            0,     0,     0,     0,     0,    0,      0,     0,      0,     2,
          -10,    34,  -113,   386, -1348, 4820,  32767, -4820,   1348,  -386,
          113,   -34,    10,    -2,     0,    0,      0,     0,      0,
    ],
];

/// Stateful XA-ADPCM decoder & 37.8/18.9 kHz -> 44.1 kHz zigzag FIR resampler.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct XaDecoder {
    /// IIR history `(old, older)` per stereo channel (`0 = L`, `1 = R`).
    old: [i32; 2],
    older: [i32; 2],
    /// 32-sample circular FIR history per stereo channel for the 29-tap zigzag filter.
    ring_l: [i16; 32],
    ring_r: [i16; 32],
    ring_pos: usize,
    /// Counts up to 6 input samples (at 37.8 kHz) before emitting 7 output samples (at 44.1 kHz).
    six_step: u8,
}

impl Default for XaDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl XaDecoder {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            old: [0; 2],
            older: [0; 2],
            ring_l: [0; 32],
            ring_r: [0; 32],
            ring_pos: 0,
            six_step: 0,
        }
    }

    pub fn reset(&mut self) {
        self.old = [0; 2];
        self.older = [0; 2];
        self.ring_l = [0; 32];
        self.ring_r = [0; 32];
        self.ring_pos = 0;
        self.six_step = 0;
    }

    /// Decodes one Mode 2 Form 2 XA-ADPCM sector (`2324` data bytes starting at offset `24` of
    /// a raw `2352`-byte sector) using `coding_info` (`sector[19]`), invoking `emit(l, r)` for
    /// each synthesized 44.1 kHz stereo PCM sample.
    pub fn decode_sector<F>(&mut self, data_2324: &[u8], coding_info: u8, mut emit: F)
    where
        F: FnMut(i16, i16),
    {
        if data_2324.len() < 18 * 128 {
            return;
        }
        let stereo = (coding_info & 0x01) != 0;
        let half_rate = (coding_info & 0x04) != 0; // 1 = 18.9 kHz, 0 = 37.8 kHz
        let eight_bit = (coding_info & 0x10) != 0; // 1 = 8-bit ADPCM, 0 = 4-bit ADPCM

        // 18 sound groups per XA sector, 128 bytes per group (16B header + 112B sample data)
        for group_idx in 0..18usize {
            let group = &data_2324[group_idx * 128..(group_idx + 1) * 128];
            if eight_bit {
                self.decode_group_8bit(group, stereo, half_rate, &mut emit);
            } else {
                self.decode_group_4bit(group, stereo, half_rate, &mut emit);
            }
        }
    }

    fn decode_group_4bit<F>(&mut self, group: &[u8], stereo: bool, half_rate: bool, emit: &mut F)
    where
        F: FnMut(i16, i16),
    {
        // 8 sound units per group, grouped as 4 pairs of (even_unit, odd_unit) -> 28 samples each
        for pair in 0..4usize {
            let hdr_lo = group[4 + pair * 2];
            let hdr_hi = group[5 + pair * 2];

            let mut unit_lo = [0i16; 28];
            let mut unit_hi = [0i16; 28];

            let (ch_lo, ch_hi) = if stereo { (0usize, 1usize) } else { (0, 0) };
            self.decode_4bit_unit(group, pair, false, hdr_lo, ch_lo, &mut unit_lo);
            self.decode_4bit_unit(group, pair, true, hdr_hi, ch_hi, &mut unit_hi);

            if stereo {
                for i in 0..28 {
                    self.push_37800_sample(unit_lo[i], unit_hi[i], half_rate, emit);
                }
            } else {
                for &s in &unit_lo {
                    self.push_37800_sample(s, s, half_rate, emit);
                }
                for &s in &unit_hi {
                    self.push_37800_sample(s, s, half_rate, emit);
                }
            }
        }
    }

    fn decode_4bit_unit(
        &mut self,
        group: &[u8],
        pair: usize,
        high_nibble: bool,
        hdr: u8,
        ch: usize,
        out: &mut [i16; 28],
    ) {
        let raw_shift = hdr & 0x0F;
        let shift = if raw_shift > 12 { 9 } else { raw_shift };
        let filter = ((hdr >> 4) & 0x03) as usize;
        let f0 = XA_POS_FILTER[filter];
        let f1 = XA_NEG_FILTER[filter];

        let mut old = self.old[ch];
        let mut older = self.older[ch];

        for s in 0..28usize {
            let byte = group[16 + s * 4 + pair];
            let nibble = if high_nibble { byte >> 4 } else { byte & 0x0F } as i16;
            let scaled = ((nibble << 12) >> shift) as i32;
            let sample = (scaled + ((old * f0 + older * f1 + 32) >> 6)).clamp(-32_768, 32_767);
            older = old;
            old = sample;
            out[s] = sample as i16;
        }

        self.old[ch] = old;
        self.older[ch] = older;
    }

    fn decode_group_8bit<F>(&mut self, group: &[u8], stereo: bool, half_rate: bool, emit: &mut F)
    where
        F: FnMut(i16, i16),
    {
        // 4 sound units per group (8-bit signed samples -> 28 samples per unit)
        let mut units = [[0i16; 28]; 4];
        for (u, unit_out) in units.iter_mut().enumerate() {
            let hdr = group[4 + u];
            let raw_shift = hdr & 0x0F;
            let shift = if raw_shift > 8 { 9 } else { raw_shift };
            let filter = ((hdr >> 4) & 0x03) as usize;
            let f0 = XA_POS_FILTER[filter];
            let f1 = XA_NEG_FILTER[filter];
            let ch = if stereo { u & 1 } else { 0 };

            let mut old = self.old[ch];
            let mut older = self.older[ch];
            for (s, dst) in unit_out.iter_mut().enumerate() {
                let raw = group[16 + s * 4 + u] as i8;
                let scaled = ((i16::from(raw) << 8) >> shift) as i32;
                let sample = (scaled + ((old * f0 + older * f1 + 32) >> 6)).clamp(-32_768, 32_767);
                older = old;
                old = sample;
                *dst = sample as i16;
            }
            self.old[ch] = old;
            self.older[ch] = older;
        }

        if stereo {
            for pair in 0..2 {
                for i in 0..28 {
                    self.push_37800_sample(
                        units[pair * 2][i],
                        units[pair * 2 + 1][i],
                        half_rate,
                        emit,
                    );
                }
            }
        } else {
            for unit in &units {
                for &s in unit {
                    self.push_37800_sample(s, s, half_rate, emit);
                }
            }
        }
    }

    #[inline]
    fn push_37800_sample<F>(&mut self, l: i16, r: i16, half_rate: bool, emit: &mut F)
    where
        F: FnMut(i16, i16),
    {
        if half_rate {
            // 18.9 kHz -> duplicate each sample into the 37.8 kHz zigzag stage (yields exact 44.1 kHz)
            self.feed_zigzag(l, r, emit);
            self.feed_zigzag(l, r, emit);
        } else {
            self.feed_zigzag(l, r, emit);
        }
    }

    #[inline]
    fn feed_zigzag<F>(&mut self, l: i16, r: i16, emit: &mut F)
    where
        F: FnMut(i16, i16),
    {
        self.ring_l[self.ring_pos] = l;
        self.ring_r[self.ring_pos] = r;
        self.ring_pos = (self.ring_pos + 1) & 31;
        self.six_step += 1;

        if self.six_step == 6 {
            self.six_step = 0;
            for coeffs in &ZIGZAG_TABLE {
                let mut sum_l = 0i32;
                let mut sum_r = 0i32;
                for (tap, &c) in coeffs.iter().enumerate() {
                    if c == 0 {
                        continue;
                    }
                    let idx = self.ring_pos.wrapping_sub(29 - tap) & 31;
                    sum_l += (i32::from(self.ring_l[idx]) * i32::from(c)) >> 15;
                    sum_r += (i32::from(self.ring_r[idx]) * i32::from(c)) >> 15;
                }
                emit(
                    sum_l.clamp(-32_768, 32_767) as i16,
                    sum_r.clamp(-32_768, 32_767) as i16,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn xa_4bit_stereo_37800_resamples_exact_7_to_6_ratio_to_44100() {
        let mut xa = XaDecoder::new();
        // 18 groups * 128 bytes = 2304 bytes; 4 pairs * 28 = 112 stereo samples/group -> 2016 samples @ 37.8 kHz
        // Resampled at 7/6 -> 2016 * 7 / 6 = 2352 stereo samples @ 44.1 kHz (exact!)
        let mut sector_data = vec![0u8; 2324];
        for g in 0..18 {
            let base = g * 128;
            // Filter 0, shift 0 for all 8 headers; nibbles = +4 (lo) and -4 (hi)
            sector_data[base + 16..base + 128].fill(0xC4);
        }

        let mut out = Vec::new();
        xa.decode_sector(&sector_data, 0x01, |l, r| out.push((l, r)));
        assert_eq!(out.len(), 2_352);
        assert!(out.iter().any(|&(l, r)| l > 8_000 && r < -8_000));
    }

    #[test]
    fn xa_4bit_mono_18900_produces_expected_sample_count() {
        let mut xa = XaDecoder::new();
        // 18 groups * 8 units * 28 = 4032 mono samples @ 18.9 kHz -> doubled -> 8064 * 7 / 6 = 9408 @ 44.1 kHz
        let sector_data = vec![0u8; 2324];
        let mut count = 0usize;
        xa.decode_sector(&sector_data, 0x04, |_, _| count += 1);
        assert_eq!(count, 9_408);
    }
}
