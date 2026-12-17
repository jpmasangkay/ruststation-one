// Compute kernels for PS1 VRAM operations, scaled-to-1x readback downsampling, and display scanout.

struct OpParams {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32, // scale
    p7: u32, // flags: bit 0 = force_mask, bit 1 = check_mask
};

fn rgb555_to_vec4(px: u32) -> vec4<f32> {
    let r = f32(px & 0x1Fu) / 31.0;
    let g = f32((px >> 5u) & 0x1Fu) / 31.0;
    let b = f32((px >> 10u) & 0x1Fu) / 31.0;
    let m = select(0.0, 1.0, (px & 0x8000u) != 0u);
    return vec4<f32>(r, g, b, m);
}

// --- Fill & Upload (writes both vram_raw and vram_color) ---
@group(0) @binding(0) var<uniform> op_u: OpParams;
@group(0) @binding(1) var<storage, read_write> vram_raw_rw: array<u32>;
@group(0) @binding(2) var vram_color_w: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<storage, read> upload_buf: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_fill_rect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = op_u.p2;
    let h = op_u.p3;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let vx = (op_u.p0 + gid.x) & 1023u;
    let vy = (op_u.p1 + gid.y) & 511u;
    let color15 = op_u.p4 & 0x7FFFu; // GP0(02h) always clears bit 15!
    vram_raw_rw[vy * 1024u + vx] = color15;
    let rgba = rgb555_to_vec4(color15);
    let scale = max(op_u.p6, 1u);
    let bx = i32(vx * scale);
    let by = i32(vy * scale);
    for (var sy: u32 = 0u; sy < scale; sy = sy + 1u) {
        for (var sx: u32 = 0u; sx < scale; sx = sx + 1u) {
            textureStore(vram_color_w, vec2<i32>(bx + i32(sx), by + i32(sy)), rgba);
        }
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_upload_rect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = op_u.p2;
    let h = op_u.p3;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let vx = (op_u.p0 + gid.x) & 1023u;
    let vy = (op_u.p1 + gid.y) & 511u;
    let idx = vy * 1024u + vx;
    let check_mask = (op_u.p7 & 2u) != 0u;
    if (check_mask && (vram_raw_rw[idx] & 0x8000u) != 0u) {
        return;
    }
    let force_mask = (op_u.p7 & 1u) != 0u;
    let raw_px = upload_buf[op_u.p5 + gid.y * w + gid.x] & 0xFFFFu;
    let final_px = raw_px | select(0u, 0x8000u, force_mask);
    vram_raw_rw[idx] = final_px;
    let rgba = rgb555_to_vec4(final_px);
    let scale = max(op_u.p6, 1u);
    let bx = i32(vx * scale);
    let by = i32(vy * scale);
    for (var sy: u32 = 0u; sy < scale; sy = sy + 1u) {
        for (var sx: u32 = 0u; sx < scale; sx = sx + 1u) {
            textureStore(vram_color_w, vec2<i32>(bx + i32(sx), by + i32(sy)), rgba);
        }
    }
}

// --- VRAM-to-VRAM Snapshot & Apply (scaled, supports wrap + overlap + mask bit) ---
@group(0) @binding(0) var<uniform> blit_u: OpParams;
@group(0) @binding(1) var blit_src: texture_2d<f32>;
@group(0) @binding(2) var blit_dst: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_blit_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let scale = max(blit_u.p6, 1u);
    let sw = blit_u.p4 * scale;
    let sh = blit_u.p5 * scale;
    if (gid.x >= sw || gid.y >= sh) {
        return;
    }
    let vw = 1024u * scale;
    let vh = 512u * scale;
    let sx = (blit_u.p0 * scale + gid.x) % vw;
    let sy = (blit_u.p1 * scale + gid.y) % vh;
    let px = textureLoad(blit_src, vec2<i32>(i32(sx), i32(sy)), 0);
    textureStore(blit_dst, vec2<i32>(i32(sx), i32(sy)), px);
}

@compute @workgroup_size(8, 8, 1)
fn cs_blit_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let scale = max(blit_u.p6, 1u);
    let sw = blit_u.p4 * scale;
    let sh = blit_u.p5 * scale;
    if (gid.x >= sw || gid.y >= sh) {
        return;
    }
    let vw = 1024u * scale;
    let vh = 512u * scale;
    let sx = (blit_u.p0 * scale + gid.x) % vw;
    let sy = (blit_u.p1 * scale + gid.y) % vh;
    let dx = (blit_u.p2 * scale + gid.x) % vw;
    let dy = (blit_u.p3 * scale + gid.y) % vh;

    let check_mask = (blit_u.p7 & 2u) != 0u;
    if (check_mask) {
        let existing = textureLoad(blit_src, vec2<i32>(i32(dx), i32(dy)), 0);
        if (existing.a >= 0.5) {
            return;
        }
    }
    let force_mask = (blit_u.p7 & 1u) != 0u;
    var px = textureLoad(blit_src, vec2<i32>(i32(sx), i32(sy)), 0);
    if (force_mask) {
        px.a = 1.0;
    }
    textureStore(blit_dst, vec2<i32>(i32(dx), i32(dy)), px);
}

// --- Scaled-to-1x Downsample & Readback Packing ---
@group(0) @binding(0) var<uniform> ds_u: OpParams;
@group(0) @binding(1) var ds_color: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> ds_raw: array<u32>;
@group(0) @binding(3) var<storage, read_write> ds_out: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_downsample_rect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = ds_u.p2;
    let h = ds_u.p3;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let vx = (ds_u.p0 + gid.x) & 1023u;
    let vy = (ds_u.p1 + gid.y) & 511u;
    let scale = max(ds_u.p6, 1u);
    let bx = i32(vx * scale);
    let by = i32(vy * scale);
    var rgb = vec3<f32>(0.0);
    var mask_hits: u32 = 0u;
    for (var sy: u32 = 0u; sy < scale; sy = sy + 1u) {
        for (var sx: u32 = 0u; sx < scale; sx = sx + 1u) {
            let c = textureLoad(ds_color, vec2<i32>(bx + i32(sx), by + i32(sy)), 0);
            rgb += c.rgb;
            if (c.a >= 0.5) {
                mask_hits += 1u;
            }
        }
    }
    let cnt = scale * scale;
    let avg = rgb / f32(cnt);
    let r5 = u32(clamp(round(avg.r * 31.0), 0.0, 31.0));
    let g5 = u32(clamp(round(avg.g * 31.0), 0.0, 31.0));
    let b5 = u32(clamp(round(avg.b * 31.0), 0.0, 31.0));
    let m = select(0u, 0x8000u, mask_hits * 2u >= cnt);
    ds_raw[vy * 1024u + vx] = r5 | (g5 << 5u) | (b5 << 10u) | m;
}

@compute @workgroup_size(8, 8, 1)
fn cs_pack_readback(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = ds_u.p2;
    let h = ds_u.p3;
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let vx = (ds_u.p0 + gid.x) & 1023u;
    let vy = (ds_u.p1 + gid.y) & 511u;
    ds_out[gid.y * w + gid.x] = ds_raw[vy * 1024u + vx] & 0xFFFFu;
}

// --- Display Scanout (15bpp scaled from vram_color, 24bpp exact from vram_raw) ---
@group(0) @binding(0) var<uniform> sc_u: OpParams;
@group(0) @binding(1) var sc_color: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> sc_raw: array<u32>;
@group(0) @binding(3) var sc_out: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_scanout(@builtin(global_invocation_id) gid: vec3<u32>) {
    let scale = max(sc_u.p6, 1u);
    let is_24bit = sc_u.p4 != 0u;
    let disabled = sc_u.p5 != 0u;
    let disp_w = sc_u.p2;
    let disp_h = sc_u.p3;
    let out_w = select(disp_w * scale, disp_w, is_24bit);
    let out_h = select(disp_h * scale, disp_h, is_24bit);
    if (gid.x >= out_w || gid.y >= out_h) {
        return;
    }
    if (disabled) {
        textureStore(sc_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let vram_x = sc_u.p0 & 1023u;
    let vram_y = sc_u.p1 & 511u;
    if (is_24bit) {
        let row = ((vram_y + gid.y) & 511u) * 1024u;
        let b0 = (vram_x * 2u + gid.x * 3u) & 2047u;
        let b1 = (b0 + 1u) & 2047u;
        let b2 = (b0 + 2u) & 2047u;
        let r = (sc_raw[row + (b0 >> 1u)] >> ((b0 & 1u) * 8u)) & 0xFFu;
        let g = (sc_raw[row + (b1 >> 1u)] >> ((b1 & 1u) * 8u)) & 0xFFu;
        let b = (sc_raw[row + (b2 >> 1u)] >> ((b2 & 1u) * 8u)) & 0xFFu;
        textureStore(
            sc_out,
            vec2<i32>(i32(gid.x), i32(gid.y)),
            vec4<f32>(f32(r) / 255.0, f32(g) / 255.0, f32(b) / 255.0, 1.0),
        );
    } else {
        let vw = 1024u * scale;
        let vh = 512u * scale;
        let sx = (vram_x * scale + gid.x) % vw;
        let sy = (vram_y * scale + gid.y) % vh;
        let px = textureLoad(sc_color, vec2<i32>(i32(sx), i32(sy)), 0);
        textureStore(sc_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(px.rgb, 1.0));
    }
}
