use serde::{Deserialize, Serialize};

/// Horizontal VRAM dimension in 16-bit halfwords (`1024` pixels).
pub const VRAM_WIDTH: usize = 1024;
/// Vertical VRAM dimension in scanlines (`512` lines).
pub const VRAM_HEIGHT: usize = 512;
/// Total 16-bit VRAM pixels (`1,048,576` bytes = 1 MB).
pub const VRAM_PIXELS: usize = VRAM_WIDTH * VRAM_HEIGHT;

/// Video timing standard selected by `GP1(08h)` bit 3.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisplayStandard {
    #[default]
    Ntsc,
    Pal,
}

/// Active display scanout color depth selected by `GP1(08h)` bit 4.
///
/// Note: The PS1 rasterizer always renders into 15-bit VRAM; 24-bit mode only affects
/// display scanout (3 packed bytes per pixel, used for MDEC FMVs and title screens).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisplayDepth {
    #[default]
    Bits15,
    Bits24,
}

/// Active PS1 display scanout geometry, dotclock, and PAR metadata.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayInfo {
    /// Active cropped display width in pixels (`1..=640`).
    pub width: u32,
    /// Active cropped display height in pixels (`1..=480`).
    pub height: u32,
    /// Nominal horizontal mode width (`256`, `320`, `368`, `512`, or `640`).
    pub nominal_width: u32,
    /// Nominal vertical mode height (`240` or `480`).
    pub nominal_height: u32,
    /// Top-left VRAM X coordinate (`0..1023`) from `GP1(05h)`.
    pub vram_x: u16,
    /// Top-left VRAM Y coordinate (`0..511`) from `GP1(05h)`.
    pub vram_y: u16,
    /// GPU dotclock divider (`4`, `5`, `7`, `8`, or `10`).
    pub dotclock_divider: u32,
    /// 15-bit RGB555 or 24-bit packed RGB888 scanout.
    pub depth: DisplayDepth,
    /// NTSC (`59.94 Hz`) or PAL (`50.00 Hz`).
    pub standard: DisplayStandard,
    /// Vertical interlace enabled (`GP1(08h).5`).
    pub interlaced: bool,
    /// True when display output is blanked via `GP1(03h)`.
    pub display_disabled: bool,
    /// Target Display Aspect Ratio numerator (`4`).
    pub dar_num: u32,
    /// Target Display Aspect Ratio denominator (`3`).
    pub dar_den: u32,
}

impl Default for DisplayInfo {
    fn default() -> Self {
        Self {
            width: 320,
            height: 240,
            nominal_width: 320,
            nominal_height: 240,
            vram_x: 0,
            vram_y: 0,
            dotclock_divider: 8,
            depth: DisplayDepth::Bits15,
            standard: DisplayStandard::Ntsc,
            interlaced: false,
            display_disabled: true,
            dar_num: 4,
            dar_den: 3,
        }
    }
}

impl DisplayInfo {
    /// Target refresh rate in Hz for desktop frame pacing (`59.94` NTSC / `50.00` PAL).
    #[must_use]
    pub const fn target_fps(&self) -> f64 {
        match self.standard {
            DisplayStandard::Ntsc => 59.94,
            DisplayStandard::Pal => 50.0,
        }
    }

    /// Required byte length for an `RGBA8` buffer holding `width * height * 4` bytes.
    #[must_use]
    pub const fn rgba8_byte_len(&self) -> usize {
        (self.width as usize) * (self.height as usize) * 4
    }
}

/// Expands a 5-bit color component (`0..=31`) cleanly to 8-bit (`0..=255`).
#[inline(always)]
#[must_use]
pub const fn expand_5_to_8(c5: u16) -> u8 {
    let c = (c5 & 0x1F) as u8;
    (c << 3) | (c >> 2)
}

/// Converts a PS1 `RGB555` (`[M:1 | B:5 | G:5 | R:5]`) VRAM halfword into `RGBA8`.
#[inline(always)]
#[must_use]
pub const fn rgb555_to_rgba8(px: u16) -> [u8; 4] {
    [
        expand_5_to_8(px),
        expand_5_to_8(px >> 5),
        expand_5_to_8(px >> 10),
        0xFF,
    ]
}

/// Scans out the active display rectangle from 1 MB VRAM into `out` (`RGBA8`).
///
/// Writes `info.width * info.height * 4` bytes into `out` (asserting `out.len()` is large enough).
pub fn scanout_display_rgba8(vram: &[u16; VRAM_PIXELS], info: &DisplayInfo, out: &mut [u8]) {
    let width = info.width as usize;
    let height = info.height as usize;
    let required = width * height * 4;
    assert!(
        out.len() >= required,
        "scanout output buffer too small: got {}, need {required}",
        out.len()
    );

    if info.display_disabled {
        for px in out[..required].as_chunks_mut::<4>().0 {
            *px = [0, 0, 0, 0xFF];
        }
        return;
    }

    let vx = (info.vram_x as usize) & (VRAM_WIDTH - 1);
    let vy = (info.vram_y as usize) & (VRAM_HEIGHT - 1);

    match info.depth {
        DisplayDepth::Bits15 => {
            for y in 0..height {
                let row_off = ((vy + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 4;
                for x in 0..width {
                    let px = vram[row_off + ((vx + x) & (VRAM_WIDTH - 1))];
                    let rgba = rgb555_to_rgba8(px);
                    let dst = dst_row + x * 4;
                    out[dst..dst + 4].copy_from_slice(&rgba);
                }
            }
        }
        DisplayDepth::Bits24 => {
            // 24-bit scanout reads 3 consecutive bytes (R, G, B) per pixel along each 2048-byte VRAM row
            let start_byte_x = vx * 2;
            for y in 0..height {
                let row_off = ((vy + y) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                let dst_row = y * width * 4;
                for x in 0..width {
                    let b0 = (start_byte_x + x * 3) & 2047;
                    let b1 = (b0 + 1) & 2047;
                    let b2 = (b0 + 2) & 2047;
                    let r = ((vram[row_off + (b0 >> 1)] >> ((b0 & 1) * 8)) & 0xFF) as u8;
                    let g = ((vram[row_off + (b1 >> 1)] >> ((b1 & 1) * 8)) & 0xFF) as u8;
                    let b = ((vram[row_off + (b2 >> 1)] >> ((b2 & 1) * 8)) & 0xFF) as u8;
                    let dst = dst_row + x * 4;
                    out[dst] = r;
                    out[dst + 1] = g;
                    out[dst + 2] = b;
                    out[dst + 3] = 0xFF;
                }
            }
        }
    }
}

/// Scans out the entire `1024x512` 15-bit VRAM buffer into `out` (`RGBA8`, `2,097,152` bytes).
pub fn scanout_vram_rgba8(vram: &[u16; VRAM_PIXELS], out: &mut [u8]) {
    let required = VRAM_PIXELS * 4;
    assert!(
        out.len() >= required,
        "VRAM dump buffer too small: got {}, need {required}",
        out.len()
    );
    for (i, &px) in vram.iter().enumerate() {
        let rgba = rgb555_to_rgba8(px);
        let dst = i * 4;
        out[dst..dst + 4].copy_from_slice(&rgba);
    }
}

/// Computes an IEEE 802.3 CRC-32 checksum (`no_std`-compatible) for deterministic framebuffer hashes.
#[must_use]
pub fn crc32_bytes(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}
