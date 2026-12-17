// PS1 CXD8561 Hardware Uber-Shader (`psx_uber.wgsl`).
// Supports Flat/Gouraud shading, 4/8/15bpp CLUT texturing, GP0(E2h) Texture Window,
// 0x0000 discard vs 0x8000 opaque black, 0x80 = 1.0x modulation, 4x4 Bayer dithering,
// optional True Color (24-bit), sprite-edge-safe bilinear filtering, PGXP perspective-correct
// interpolation, and GP0(E6h) mask bit + two-pass semi-transparency filtering.

struct DrawUniforms {
    pass_filter: u32, // 0 = all, 1 = opaque texels only (bit15==0), 2 = semi texels only (bit15==1)
    scale: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> vram_raw: array<u32>;
@group(0) @binding(1) var<uniform> u: DrawUniforms;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) clip_w: f32,
    @location(2) tex_win: u32,
    @location(3) color: vec3<f32>,
    @location(4) flags: u32,
    @location(5) uv: vec2<f32>,
    @location(6) tex_info: u32,
    @location(7) _pad: u32,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) @interpolate(flat) flags: u32,
    @location(3) @interpolate(flat) tex_info: u32,
    @location(4) @interpolate(flat) tex_win: u32,
};

const FLAG_TEXTURED: u32 = 1u << 0u;
const FLAG_RAW_TEX: u32 = 1u << 1u;
const FLAG_SEMI_TRANS: u32 = 1u << 2u;
const FLAG_DITHER: u32 = 1u << 3u;
const FLAG_FORCE_MASK: u32 = 1u << 4u;
const FLAG_TRUE_COLOR: u32 = 1u << 10u;
const FLAG_BILINEAR: u32 = 1u << 11u;

const DITHER_4X4: array<i32, 16> = array<i32, 16>(
    -4,  0, -3,  1,
     2, -2,  3, -1,
    -3,  1, -4,  0,
     3, -1,  2, -2,
);

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let ndc_x = (in.pos.x / 1024.0) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / 512.0) * 2.0;
    let w = max(in.clip_w, 1.0);
    var out: VsOut;
    out.pos = vec4<f32>(ndc_x * w, ndc_y * w, 0.0, w);
    out.color = in.color;
    out.uv = in.uv;
    out.flags = in.flags;
    out.tex_info = in.tex_info;
    out.tex_win = in.tex_win;
    return out;
}

fn read_vram16(x: u32, y: u32) -> u32 {
    return vram_raw[(y & 511u) * 1024u + (x & 1023u)] & 0xFFFFu;
}

fn sample_texel(u_in: u32, v_in: u32, tex_info: u32, tex_win: u32, depth: u32) -> u32 {
    let mx = (tex_win & 31u) << 3u;
    let my = ((tex_win >> 5u) & 31u) << 3u;
    let ox = ((tex_win >> 10u) & 31u) << 3u;
    let oy = ((tex_win >> 15u) & 31u) << 3u;
    let u_eff = (u_in & (~mx & 0xFFu)) | (ox & mx);
    let v_eff = (v_in & (~my & 0xFFu)) | (oy & my);

    let tp_x = (tex_info & 0xFu) * 64u;
    let tp_y = ((tex_info >> 4u) & 1u) * 256u;
    let clut_x = ((tex_info >> 5u) & 0x3Fu) * 16u;
    let clut_y = (tex_info >> 11u) & 0x1FFu;
    let ty = (tp_y + v_eff) & 511u;

    if (depth == 0u) {
        let hw = read_vram16(tp_x + (u_eff >> 2u), ty);
        let idx = (hw >> ((u_eff & 3u) * 4u)) & 0xFu;
        return read_vram16(clut_x + idx, clut_y);
    } else if (depth == 1u) {
        let hw = read_vram16(tp_x + (u_eff >> 1u), ty);
        let idx = (hw >> ((u_eff & 1u) * 8u)) & 0xFFu;
        return read_vram16(clut_x + idx, clut_y);
    } else {
        return read_vram16(tp_x + u_eff, ty);
    }
}

fn texel_rgb5(texel: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(texel & 0x1Fu),
        f32((texel >> 5u) & 0x1Fu),
        f32((texel >> 10u) & 0x1Fu),
    );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let textured = (in.flags & FLAG_TEXTURED) != 0u;
    let raw_tex = (in.flags & FLAG_RAW_TEX) != 0u;
    let dither = (in.flags & FLAG_DITHER) != 0u;
    let force_mask = (in.flags & FLAG_FORCE_MASK) != 0u;
    let true_color = (in.flags & FLAG_TRUE_COLOR) != 0u;
    let bilinear = (in.flags & FLAG_BILINEAR) != 0u;
    let depth = (in.flags >> 5u) & 3u;

    let px_x = u32(floor(in.pos.x / f32(max(u.scale, 1u))));
    let px_y = u32(floor(in.pos.y / f32(max(u.scale, 1u))));
    let d_off = select(0, DITHER_4X4[(px_y & 3u) * 4u + (px_x & 3u)], dither && !true_color);

    if (textured) {
        let iu = u32(i32(floor(in.uv.x))) & 0xFFu;
        let iv = u32(i32(floor(in.uv.y))) & 0xFFu;
        let t_near = sample_texel(iu, iv, in.tex_info, in.tex_win, depth);
        if (t_near == 0u) {
            discard;
        }
        let texel_mask = (t_near & 0x8000u) != 0u;
        if (u.pass_filter == 1u && texel_mask) {
            discard;
        }
        if (u.pass_filter == 2u && !texel_mask) {
            discard;
        }
        let out_mask = select(0.0, 1.0, force_mask || texel_mask);

        var t_rgb5 = texel_rgb5(t_near);
        if (bilinear && u.scale > 1u) {
            // Sprite-edge-safe bilinear: exclude 0x0000 transparent neighbors so black borders never bleed.
            let fx = in.uv.x - 0.5;
            let fy = in.uv.y - 0.5;
            let x0 = i32(floor(fx));
            let y0 = i32(floor(fy));
            let tx = fx - f32(x0);
            let ty = fy - f32(y0);
            let t00 = sample_texel(u32(x0) & 0xFFu, u32(y0) & 0xFFu, in.tex_info, in.tex_win, depth);
            let t10 = sample_texel(u32(x0 + 1) & 0xFFu, u32(y0) & 0xFFu, in.tex_info, in.tex_win, depth);
            let t01 = sample_texel(u32(x0) & 0xFFu, u32(y0 + 1) & 0xFFu, in.tex_info, in.tex_win, depth);
            let t11 = sample_texel(u32(x0 + 1) & 0xFFu, u32(y0 + 1) & 0xFFu, in.tex_info, in.tex_win, depth);
            var accum = vec3<f32>(0.0);
            var wsum = 0.0;
            if (t00 != 0u) { let w = (1.0 - tx) * (1.0 - ty); accum += texel_rgb5(t00) * w; wsum += w; }
            if (t10 != 0u) { let w = tx * (1.0 - ty);         accum += texel_rgb5(t10) * w; wsum += w; }
            if (t01 != 0u) { let w = (1.0 - tx) * ty;         accum += texel_rgb5(t01) * w; wsum += w; }
            if (t11 != 0u) { let w = tx * ty;                 accum += texel_rgb5(t11) * w; wsum += w; }
            if (wsum > 0.0) {
                t_rgb5 = accum / wsum;
            }
        }

        if (raw_tex) {
            return vec4<f32>(clamp(t_rgb5 / 31.0, vec3<f32>(0.0), vec3<f32>(1.0)), out_mask);
        }

        if (true_color || (bilinear && u.scale > 1u)) {
            let base = t_rgb5 / 31.0;
            let modu = clamp(in.color / 128.0, vec3<f32>(0.0), vec3<f32>(2.0));
            return vec4<f32>(clamp(base * modu, vec3<f32>(0.0), vec3<f32>(1.0)), out_mask);
        }

        // Exact integer PS1 modulation: (tex5 * col8) >> 4, optional Bayer dither, >> 3 -> 5-bit
        let cr = i32(clamp(in.color.r + 0.5, 0.0, 255.0));
        let cg = i32(clamp(in.color.g + 0.5, 0.0, 255.0));
        let cb = i32(clamp(in.color.b + 0.5, 0.0, 255.0));
        let tr = i32(t_near & 0x1Fu);
        let tg = i32((t_near >> 5u) & 0x1Fu);
        let tb = i32((t_near >> 10u) & 0x1Fu);
        let r5 = clamp(((tr * cr) >> 4) + d_off, 0, 255) >> 3;
        let g5 = clamp(((tg * cg) >> 4) + d_off, 0, 255) >> 3;
        let b5 = clamp(((tb * cb) >> 4) + d_off, 0, 255) >> 3;
        return vec4<f32>(f32(r5) / 31.0, f32(g5) / 31.0, f32(b5) / 31.0, out_mask);
    }

    // Untextured flat / Gouraud / line / rect
    let out_mask = select(0.0, 1.0, force_mask);
    if (true_color) {
        return vec4<f32>(clamp(in.color / 255.0, vec3<f32>(0.0), vec3<f32>(1.0)), out_mask);
    }
    let cr = i32(clamp(in.color.r + 0.5, 0.0, 255.0));
    let cg = i32(clamp(in.color.g + 0.5, 0.0, 255.0));
    let cb = i32(clamp(in.color.b + 0.5, 0.0, 255.0));
    let r5 = clamp(cr + d_off, 0, 255) >> 3;
    let g5 = clamp(cg + d_off, 0, 255) >> 3;
    let b5 = clamp(cb + d_off, 0, 255) >> 3;
    return vec4<f32>(f32(r5) / 31.0, f32(g5) / 31.0, f32(b5) / 31.0, out_mask);
}

// ============================================================================
// Stencil Mask-Bit Synchronization (rebuilds stencil bit 0 from vram_color.a)
// ============================================================================

@group(0) @binding(0) var mask_src_tex: texture_2d<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32((idx >> 1u) & 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_sync_mask_clear() {}

@fragment
fn fs_sync_mask_set(@builtin(position) pos: vec4<f32>) {
    let px = textureLoad(mask_src_tex, vec2<i32>(i32(pos.x), i32(pos.y)), 0);
    if (px.a < 0.5) {
        discard;
    }
}
