use crate::gpu::display::{VRAM_HEIGHT, VRAM_PIXELS, VRAM_WIDTH};
use serde::{Deserialize, Serialize};

/// Exact PS1 4x4 ordered Bayer dithering matrix indexed by `[y & 3][x & 3]`.
pub const DITHER_MATRIX: [[i32; 4]; 4] = [
    [-4, 0, -3, 1],
    [2, -2, 3, -1],
    [-3, 1, -4, 0],
    [3, -1, 2, -2],
];

/// Texture color depth selected by `GP0(E1h)` bits `7..=8` or polygon `texpage`.
///
/// Value `3` (`Reserved15`) behaves as 15-bit direct color when sampling, while reading back
/// raw `0b11` in `GPUSTAT[8:7]` exactly like PlayStation 1 GPU silicon.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum TextureDepth {
    #[default]
    Bit4 = 0,
    Bit8 = 1,
    Bit15 = 2,
    Reserved15 = 3,
}

impl TextureDepth {
    #[inline(always)]
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        match bits & 3 {
            0 => Self::Bit4,
            1 => Self::Bit8,
            2 => Self::Bit15,
            _ => Self::Reserved15,
        }
    }
}

/// Active GPU rasterization environment (drawing area, offset, texpage, texture window, mask).
#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct DrawEnv {
    pub draw_x1: i32,
    pub draw_y1: i32,
    pub draw_x2: i32,
    pub draw_y2: i32,
    pub offset_x: i32,
    pub offset_y: i32,

    pub texpage_x: usize,
    pub texpage_y: usize,
    pub tex_depth: TextureDepth,
    pub semi_mode: u8,
    pub dither: bool,
    pub tex_disable: bool,
    pub texrect_x_flip: bool,
    pub texrect_y_flip: bool,

    pub tex_win_mask_x: u8,
    pub tex_win_mask_y: u8,
    pub tex_win_off_x: u8,
    pub tex_win_off_y: u8,

    pub force_mask_bit: bool,
    pub check_mask_bit: bool,
}

/// Unpacked vertex attributes for triangle, quad, and line rasterization.
#[derive(Copy, Clone, Debug, Default)]
pub struct Vertex {
    pub x: i32,
    pub y: i32,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub u: u8,
    pub v: u8,
}

/// Per-primitive rendering mode bits decoded from the GP0 command opcode.
#[derive(Copy, Clone, Debug, Default)]
pub struct DrawFlags {
    pub gouraud: bool,
    pub textured: bool,
    pub semi_transparent: bool,
    pub raw_texture: bool,
}

/// Sign-extends an 11-bit PS1 GPU coordinate (`-1024..=+1023`).
#[inline(always)]
#[must_use]
pub const fn sign_extend_11(raw: u32) -> i32 {
    (((raw & 0x7FF) as i32) << 21) >> 21
}

/// Unpacks `(x, y)` 11-bit signed screen coordinates from a GP0 vertex word and adds Drawing Offset.
#[inline(always)]
#[must_use]
pub const fn decode_vertex_xy(word: u32, env: &DrawEnv) -> (i32, i32) {
    let x = sign_extend_11(word) + env.offset_x;
    let y = sign_extend_11(word >> 16) + env.offset_y;
    (x, y)
}

/// Unpacks `(r, g, b)` 8-bit channels from a GP0 color word (`0x00BBGGRR`).
#[inline(always)]
#[must_use]
pub const fn decode_rgb8(word: u32) -> (u8, u8, u8) {
    (
        (word & 0xFF) as u8,
        ((word >> 8) & 0xFF) as u8,
        ((word >> 16) & 0xFF) as u8,
    )
}

/// Unpacks `(clut_x, clut_y)` VRAM coordinates from a 16-bit CLUT attribute.
#[inline(always)]
#[must_use]
pub const fn decode_clut(clut_u16: u16) -> (usize, usize) {
    let clut_x = ((clut_u16 as usize) & 0x3F) * 16;
    let clut_y = ((clut_u16 as usize) >> 6) & 0x1FF;
    (clut_x, clut_y)
}

/// Samples a `16-bit` texel from VRAM using the active Texture Window (`GP0(E2h)`),
/// Texture Page (`4bpp` / `8bpp` / `15bpp`), and CLUT palette.
#[inline(always)]
#[must_use]
pub fn sample_texel(
    vram: &[u16; VRAM_PIXELS],
    env: &DrawEnv,
    clut_x: usize,
    clut_y: usize,
    u: u8,
    v: u8,
) -> u16 {
    let u_eff = (u & !(env.tex_win_mask_x << 3)) | ((env.tex_win_off_x & env.tex_win_mask_x) << 3);
    let v_eff = (v & !(env.tex_win_mask_y << 3)) | ((env.tex_win_off_y & env.tex_win_mask_y) << 3);

    let ty = (env.texpage_y + (v_eff as usize)) & (VRAM_HEIGHT - 1);
    let row_off = ty * VRAM_WIDTH;

    match env.tex_depth {
        TextureDepth::Bit4 => {
            let tx = (env.texpage_x + ((u_eff as usize) >> 2)) & (VRAM_WIDTH - 1);
            let hw = vram[row_off + tx];
            let idx = ((hw >> ((u_eff & 3) * 4)) & 0x0F) as usize;
            let clut_row = (clut_y & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
            vram[clut_row + ((clut_x + idx) & (VRAM_WIDTH - 1))]
        }
        TextureDepth::Bit8 => {
            let tx = (env.texpage_x + ((u_eff as usize) >> 1)) & (VRAM_WIDTH - 1);
            let hw = vram[row_off + tx];
            let idx = ((hw >> ((u_eff & 1) * 8)) & 0xFF) as usize;
            let clut_row = (clut_y & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
            vram[clut_row + ((clut_x + idx) & (VRAM_WIDTH - 1))]
        }
        TextureDepth::Bit15 | TextureDepth::Reserved15 => {
            let tx = (env.texpage_x + (u_eff as usize)) & (VRAM_WIDTH - 1);
            vram[row_off + tx]
        }
    }
}

/// Blends a single 5-bit channel according to PS1 semi-transparency mode `0..=3`.
#[inline(always)]
#[must_use]
const fn blend_channel_5bit(bg: u16, fg: u16, mode: u8) -> u16 {
    match mode & 3 {
        0 => (bg + fg) >> 1,
        1 => {
            let sum = bg + fg;
            if sum > 31 { 31 } else { sum }
        }
        2 => bg.saturating_sub(fg),
        _ => {
            let sum = bg + (fg >> 2);
            if sum > 31 { 31 } else { sum }
        }
    }
}

/// Shades, optionally dithers & blends, checks Mask Bit, and writes one pixel into VRAM.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn plot_shaded_pixel(
    vram: &mut [u16; VRAM_PIXELS],
    env: &DrawEnv,
    x: i32,
    y: i32,
    r8: i32,
    g8: i32,
    b8: i32,
    apply_dither: bool,
    semi_transparent: bool,
    texel_mask_bit: bool,
) {
    debug_assert!((0..VRAM_WIDTH as i32).contains(&x));
    debug_assert!((0..VRAM_HEIGHT as i32).contains(&y));

    let idx = (y as usize) * VRAM_WIDTH + (x as usize);
    let dst = vram[idx];
    if env.check_mask_bit && (dst & 0x8000) != 0 {
        return;
    }

    let (mut r5, mut g5, mut b5) = if apply_dither {
        let d = DITHER_MATRIX[(y as usize) & 3][(x as usize) & 3];
        (
            ((r8 + d).clamp(0, 255) >> 3) as u16,
            ((g8 + d).clamp(0, 255) >> 3) as u16,
            ((b8 + d).clamp(0, 255) >> 3) as u16,
        )
    } else {
        (
            (r8.clamp(0, 255) >> 3) as u16,
            (g8.clamp(0, 255) >> 3) as u16,
            (b8.clamp(0, 255) >> 3) as u16,
        )
    };

    if semi_transparent {
        let br = dst & 0x1F;
        let bg = (dst >> 5) & 0x1F;
        let bb = (dst >> 10) & 0x1F;
        r5 = blend_channel_5bit(br, r5, env.semi_mode);
        g5 = blend_channel_5bit(bg, g5, env.semi_mode);
        b5 = blend_channel_5bit(bb, b5, env.semi_mode);
    }

    let mask_bit = if env.force_mask_bit || texel_mask_bit {
        0x8000
    } else {
        0
    };
    vram[idx] = r5 | (g5 << 5) | (b5 << 10) | mask_bit;
}

/// Writes one raw 15-bit texel directly (bypassing modulation and dithering).
#[inline(always)]
fn plot_raw_texel(
    vram: &mut [u16; VRAM_PIXELS],
    env: &DrawEnv,
    x: i32,
    y: i32,
    texel: u16,
    semi_transparent: bool,
) {
    debug_assert!((0..VRAM_WIDTH as i32).contains(&x));
    debug_assert!((0..VRAM_HEIGHT as i32).contains(&y));

    let idx = (y as usize) * VRAM_WIDTH + (x as usize);
    let dst = vram[idx];
    if env.check_mask_bit && (dst & 0x8000) != 0 {
        return;
    }

    let texel_mask = (texel & 0x8000) != 0;
    let mut r5 = texel & 0x1F;
    let mut g5 = (texel >> 5) & 0x1F;
    let mut b5 = (texel >> 10) & 0x1F;

    if semi_transparent && texel_mask {
        let br = dst & 0x1F;
        let bg = (dst >> 5) & 0x1F;
        let bb = (dst >> 10) & 0x1F;
        r5 = blend_channel_5bit(br, r5, env.semi_mode);
        g5 = blend_channel_5bit(bg, g5, env.semi_mode);
        b5 = blend_channel_5bit(bb, b5, env.semi_mode);
    }

    let mask_bit = if env.force_mask_bit || texel_mask {
        0x8000
    } else {
        0
    };
    vram[idx] = r5 | (g5 << 5) | (b5 << 10) | mask_bit;
}

#[inline(always)]
const fn edge_fn(a: Vertex, b: Vertex, x: i32, y: i32) -> i64 {
    (b.x - a.x) as i64 * (y - a.y) as i64 - (b.y - a.y) as i64 * (x - a.x) as i64
}

/// Top-left edge rule for Y-down screen space with positive area `(v1-v0) x (v2-v0) > 0`.
#[inline(always)]
const fn is_top_left(a: Vertex, b: Vertex) -> bool {
    (a.y == b.y && b.x > a.x) || b.y < a.y
}

/// Rasterizes a single PS1 triangle with top-left fill convention, hardware `1024x512` culling,
/// Drawing Area clipping, CLUT texturing, texture modulation (`0x80 == 1.0x`), ordered Bayer
/// dithering, semi-transparency, and Mask Bit handling.
pub fn draw_triangle(
    vram: &mut [u16; VRAM_PIXELS],
    env: &DrawEnv,
    v0: Vertex,
    mut v1: Vertex,
    mut v2: Vertex,
    flags: DrawFlags,
    clut: (usize, usize),
) {
    let (clut_x, clut_y) = clut;
    if env.draw_x1 > env.draw_x2 || env.draw_y1 > env.draw_y2 {
        return;
    }

    let min_x = v0.x.min(v1.x).min(v2.x);
    let max_x = v0.x.max(v1.x).max(v2.x);
    let min_y = v0.y.min(v1.y).min(v2.y);
    let max_y = v0.y.max(v1.y).max(v2.y);

    // Hardware culling rule: discard primitives spanning >= 1024 horizontally or >= 512 vertically
    if (max_x - min_x) >= 1024 || (max_y - min_y) >= 512 {
        return;
    }

    let mut area = edge_fn(v0, v1, v2.x, v2.y);
    if area == 0 {
        return;
    }
    if area < 0 {
        core::mem::swap(&mut v1, &mut v2);
        area = -area;
    }

    let clip_x0 = min_x.max(env.draw_x1).max(0);
    let clip_x1 = max_x.min(env.draw_x2).min(VRAM_WIDTH as i32 - 1);
    let clip_y0 = min_y.max(env.draw_y1).max(0);
    let clip_y1 = max_y.min(env.draw_y2).min(VRAM_HEIGHT as i32 - 1);
    if clip_x0 > clip_x1 || clip_y0 > clip_y1 {
        return;
    }

    // Edge biases implement exact top-left fill convention: 0 on top-left edges, -1 otherwise
    let bias0 = if is_top_left(v1, v2) { 0i64 } else { -1i64 };
    let bias1 = if is_top_left(v2, v0) { 0i64 } else { -1i64 };
    let bias2 = if is_top_left(v0, v1) { 0i64 } else { -1i64 };

    // Incremental edge steps:
    // edge(a, b, x, y) = (b.x - a.x)*(y - a.y) - (b.y - a.y)*(x - a.x)
    // dE/dx = -(b.y - a.y) = a.y - b.y
    // dE/dy = +(b.x - a.x) = b.x - a.x
    let dw0_dx = (v1.y - v2.y) as i64;
    let dw0_dy = (v2.x - v1.x) as i64;
    let dw1_dx = (v2.y - v0.y) as i64;
    let dw1_dy = (v0.x - v2.x) as i64;
    let dw2_dx = (v0.y - v1.y) as i64;
    let dw2_dy = (v1.x - v0.x) as i64;

    let mut row_w0 = edge_fn(v1, v2, clip_x0, clip_y0);
    let mut row_w1 = edge_fn(v2, v0, clip_x0, clip_y0);
    let mut row_w2 = edge_fn(v0, v1, clip_x0, clip_y0);

    let effective_textured = flags.textured && !env.tex_disable;
    let apply_dither = env.dither && (flags.gouraud || (effective_textured && !flags.raw_texture));
    let half_area = area >> 1;

    for y in clip_y0..=clip_y1 {
        let mut w0 = row_w0;
        let mut w1 = row_w1;
        let mut w2 = row_w2;

        for x in clip_x0..=clip_x1 {
            if (w0 + bias0) >= 0 && (w1 + bias1) >= 0 && (w2 + bias2) >= 0 {
                if effective_textured {
                    let u = ((w0 * i64::from(v0.u)
                        + w1 * i64::from(v1.u)
                        + w2 * i64::from(v2.u)
                        + half_area)
                        / area) as u8;
                    let v = ((w0 * i64::from(v0.v)
                        + w1 * i64::from(v1.v)
                        + w2 * i64::from(v2.v)
                        + half_area)
                        / area) as u8;

                    let texel = sample_texel(vram, env, clut_x, clut_y, u, v);
                    if texel != 0x0000 {
                        if flags.raw_texture {
                            plot_raw_texel(vram, env, x, y, texel, flags.semi_transparent);
                        } else {
                            let (cr, cg, cb) = if flags.gouraud {
                                (
                                    ((w0 * i64::from(v0.r)
                                        + w1 * i64::from(v1.r)
                                        + w2 * i64::from(v2.r)
                                        + half_area)
                                        / area)
                                        .clamp(0, 255) as i32,
                                    ((w0 * i64::from(v0.g)
                                        + w1 * i64::from(v1.g)
                                        + w2 * i64::from(v2.g)
                                        + half_area)
                                        / area)
                                        .clamp(0, 255) as i32,
                                    ((w0 * i64::from(v0.b)
                                        + w1 * i64::from(v1.b)
                                        + w2 * i64::from(v2.b)
                                        + half_area)
                                        / area)
                                        .clamp(0, 255) as i32,
                                )
                            } else {
                                (i32::from(v0.r), i32::from(v0.g), i32::from(v0.b))
                            };

                            let tr5 = (texel & 0x1F) as i32;
                            let tg5 = ((texel >> 5) & 0x1F) as i32;
                            let tb5 = ((texel >> 10) & 0x1F) as i32;
                            // Texture modulation: `0x80` = 1.0x neutral, `0xFF` = ~2.0x overbright
                            let mr8 = (tr5 * cr) >> 4;
                            let mg8 = (tg5 * cg) >> 4;
                            let mb8 = (tb5 * cb) >> 4;
                            let texel_mask = (texel & 0x8000) != 0;
                            plot_shaded_pixel(
                                vram,
                                env,
                                x,
                                y,
                                mr8,
                                mg8,
                                mb8,
                                apply_dither,
                                flags.semi_transparent && texel_mask,
                                texel_mask,
                            );
                        }
                    }
                } else {
                    let (r8, g8, b8) = if flags.gouraud {
                        (
                            ((w0 * i64::from(v0.r)
                                + w1 * i64::from(v1.r)
                                + w2 * i64::from(v2.r)
                                + half_area)
                                / area)
                                .clamp(0, 255) as i32,
                            ((w0 * i64::from(v0.g)
                                + w1 * i64::from(v1.g)
                                + w2 * i64::from(v2.g)
                                + half_area)
                                / area)
                                .clamp(0, 255) as i32,
                            ((w0 * i64::from(v0.b)
                                + w1 * i64::from(v1.b)
                                + w2 * i64::from(v2.b)
                                + half_area)
                                / area)
                                .clamp(0, 255) as i32,
                        )
                    } else {
                        (i32::from(v0.r), i32::from(v0.g), i32::from(v0.b))
                    };
                    plot_shaded_pixel(
                        vram,
                        env,
                        x,
                        y,
                        r8,
                        g8,
                        b8,
                        apply_dither,
                        flags.semi_transparent,
                        false,
                    );
                }
            }

            w0 += dw0_dx;
            w1 += dw1_dx;
            w2 += dw2_dx;
        }

        row_w0 += dw0_dy;
        row_w1 += dw1_dy;
        row_w2 += dw2_dy;
    }
}

/// Rasterizes a PS1 quad split into hardware triangles `(v0, v1, v2)` and `(v1, v2, v3)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_quad(
    vram: &mut [u16; VRAM_PIXELS],
    env: &DrawEnv,
    v0: Vertex,
    v1: Vertex,
    v2: Vertex,
    v3: Vertex,
    flags: DrawFlags,
    clut: (usize, usize),
) {
    draw_triangle(vram, env, v0, v1, v2, flags, clut);
    draw_triangle(vram, env, v1, v2, v3, flags, clut);
}

/// Rasterizes a flat or Gouraud-shaded PS1 line with `1024x512` span culling and Drawing Area clip.
pub fn draw_line(
    vram: &mut [u16; VRAM_PIXELS],
    env: &DrawEnv,
    v0: Vertex,
    v1: Vertex,
    gouraud: bool,
    semi_transparent: bool,
) {
    if env.draw_x1 > env.draw_x2 || env.draw_y1 > env.draw_y2 {
        return;
    }

    let dx = v1.x - v0.x;
    let dy = v1.y - v0.y;
    if dx.abs() >= 1024 || dy.abs() >= 512 {
        return;
    }

    let steps = dx.abs().max(dy.abs());
    let apply_dither = env.dither; // Hardware applies dither to lines when GP0(E1h).9 == 1

    if steps == 0 {
        if v0.x >= env.draw_x1
            && v0.x <= env.draw_x2
            && v0.y >= env.draw_y1
            && v0.y <= env.draw_y2
            && (0..VRAM_WIDTH as i32).contains(&v0.x)
            && (0..VRAM_HEIGHT as i32).contains(&v0.y)
        {
            plot_shaded_pixel(
                vram,
                env,
                v0.x,
                v0.y,
                i32::from(v0.r),
                i32::from(v0.g),
                i32::from(v0.b),
                apply_dither,
                semi_transparent,
                false,
            );
        }
        return;
    }

    // 32.32 fixed-point DDA stepping (matches PS1 hardware rounding bias)
    let steps64 = i64::from(steps);
    let sx = (i64::from(dx) << 32) / steps64;
    let sy = (i64::from(dy) << 32) / steps64;
    let mut x_fp = (i64::from(v0.x) << 32) + (1i64 << 31) - i64::from(dx < 0);
    let mut y_fp = (i64::from(v0.y) << 32) + (1i64 << 31) - i64::from(dy < 0);

    let sr = if gouraud {
        ((i64::from(v1.r) - i64::from(v0.r)) << 32) / steps64
    } else {
        0
    };
    let sg = if gouraud {
        ((i64::from(v1.g) - i64::from(v0.g)) << 32) / steps64
    } else {
        0
    };
    let sb = if gouraud {
        ((i64::from(v1.b) - i64::from(v0.b)) << 32) / steps64
    } else {
        0
    };
    let mut r_fp = (i64::from(v0.r) << 32) + (1i64 << 31);
    let mut g_fp = (i64::from(v0.g) << 32) + (1i64 << 31);
    let mut b_fp = (i64::from(v0.b) << 32) + (1i64 << 31);

    let clip_x0 = env.draw_x1.max(0);
    let clip_x1 = env.draw_x2.min(VRAM_WIDTH as i32 - 1);
    let clip_y0 = env.draw_y1.max(0);
    let clip_y1 = env.draw_y2.min(VRAM_HEIGHT as i32 - 1);

    for _ in 0..=steps {
        let px = (x_fp >> 32) as i32;
        let py = (y_fp >> 32) as i32;
        if px >= clip_x0 && px <= clip_x1 && py >= clip_y0 && py <= clip_y1 {
            let (r8, g8, b8) = if gouraud {
                (
                    (r_fp >> 32) as i32,
                    (g_fp >> 32) as i32,
                    (b_fp >> 32) as i32,
                )
            } else {
                (i32::from(v0.r), i32::from(v0.g), i32::from(v0.b))
            };
            plot_shaded_pixel(
                vram,
                env,
                px,
                py,
                r8,
                g8,
                b8,
                apply_dither,
                semi_transparent,
                false,
            );
        }
        x_fp += sx;
        y_fp += sy;
        r_fp += sr;
        g_fp += sg;
        b_fp += sb;
    }
}

/// Rasterizes an axis-aligned PS1 rectangle (`60h..7Fh`) — NEVER dithered!
#[allow(clippy::too_many_arguments)]
pub fn draw_rect(
    vram: &mut [u16; VRAM_PIXELS],
    env: &DrawEnv,
    x0: i32,
    y0: i32,
    width: i32,
    height: i32,
    r: u8,
    g: u8,
    b: u8,
    u0: u8,
    v0: u8,
    flags: DrawFlags,
    clut_x: usize,
    clut_y: usize,
) {
    if width <= 0 || height <= 0 || env.draw_x1 > env.draw_x2 || env.draw_y1 > env.draw_y2 {
        return;
    }

    let clip_x0 = x0.max(env.draw_x1).max(0);
    let clip_x1 = (x0 + width - 1).min(env.draw_x2).min(VRAM_WIDTH as i32 - 1);
    let clip_y0 = y0.max(env.draw_y1).max(0);
    let clip_y1 = (y0 + height - 1)
        .min(env.draw_y2)
        .min(VRAM_HEIGHT as i32 - 1);
    if clip_x0 > clip_x1 || clip_y0 > clip_y1 {
        return;
    }

    let effective_textured = flags.textured && !env.tex_disable;
    let cr = i32::from(r);
    let cg = i32::from(g);
    let cb = i32::from(b);

    for y in clip_y0..=clip_y1 {
        let dy = (y - y0) as u8;
        let tv = if env.texrect_y_flip {
            v0.wrapping_sub(dy)
        } else {
            v0.wrapping_add(dy)
        };
        for x in clip_x0..=clip_x1 {
            let dx = (x - x0) as u8;
            if effective_textured {
                let tu = if env.texrect_x_flip {
                    u0.wrapping_sub(dx)
                } else {
                    u0.wrapping_add(dx)
                };
                let texel = sample_texel(vram, env, clut_x, clut_y, tu, tv);
                if texel == 0x0000 {
                    continue;
                }
                if flags.raw_texture {
                    plot_raw_texel(vram, env, x, y, texel, flags.semi_transparent);
                } else {
                    let tr5 = (texel & 0x1F) as i32;
                    let tg5 = ((texel >> 5) & 0x1F) as i32;
                    let tb5 = ((texel >> 10) & 0x1F) as i32;
                    let mr8 = (tr5 * cr) >> 4;
                    let mg8 = (tg5 * cg) >> 4;
                    let mb8 = (tb5 * cb) >> 4;
                    let texel_mask = (texel & 0x8000) != 0;
                    plot_shaded_pixel(
                        vram,
                        env,
                        x,
                        y,
                        mr8,
                        mg8,
                        mb8,
                        false, // Rectangles are NEVER dithered on PS1 hardware!
                        flags.semi_transparent && texel_mask,
                        texel_mask,
                    );
                }
            } else {
                plot_shaded_pixel(
                    vram,
                    env,
                    x,
                    y,
                    cr,
                    cg,
                    cb,
                    false, // Rectangles are NEVER dithered on PS1 hardware!
                    flags.semi_transparent,
                    false,
                );
            }
        }
    }
}
