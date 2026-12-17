//! Hardware-accelerated PlayStation 1 `wgpu` (`25.x`) renderer (`1x–16x` upscaling, PGXP
//! subpixel vertices + perspective-correct texturing, pre-compiled uber-shader, and compute
//! dirty-rect VRAM readback). 100% safe Rust (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

pub mod pipeline;
pub mod vram;

use pipeline::{
    BlendMode, FLAG_BILINEAR, FLAG_DITHER, FLAG_FORCE_MASK, FLAG_RAW_TEX, FLAG_SEMI_TRANS,
    FLAG_TEXTURED, FLAG_TRUE_COLOR, GpuVertex, OpParams, Pipelines, StencilMode, UNIFORM_STRIDE,
};
use psx_core::gpu::MAX_CMD_LOG_LEN;
use psx_core::gpu::display::scanout_vram_rgba8;
use psx_core::gpu::raster::{DrawEnv, DrawFlags};
use psx_core::{
    DisplayDepth, DisplayInfo, Gp0Command, GpuBackend, HwVertex, PgxpVertex, SoftwareGpu,
    VRAM_HEIGHT, VRAM_PIXELS, VRAM_WIDTH, VramReadbackMode, VramRect,
};
use std::sync::{Arc, mpsc};
use vram::{
    GpuVram, MAX_OP_SLOTS, clut_tile_mask, fully_covered_tile_mask, rect_tile_mask,
    texpage_tile_mask, tile_rect,
};

/// Runtime configuration for `WgpuGpu`.
#[derive(Copy, Clone, Debug)]
pub struct WgpuConfig {
    /// Internal resolution scale (`1..=16`, clamped to `max_texture_dimension_2d / 1024`).
    pub scale: u32,
    /// Enable 24-bit true-color shading (disables 5-bit truncation & 4x4 Bayer dithering).
    pub true_color: bool,
    /// Enable sprite-edge-safe bilinear texture filtering (at `scale > 1`).
    pub bilinear: bool,
    /// Start in hardware (`true`) or software (`false`) mode; toggleable live via `F2`.
    pub hardware_enabled: bool,
}

impl Default for WgpuConfig {
    fn default() -> Self {
        Self {
            scale: 4,
            true_color: false,
            bilinear: false,
            hardware_enabled: true,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
struct BatchKey {
    scissor: [u32; 4],
    blend: BlendMode,
    stencil: StencilMode,
    pass_filter: u32,
}

struct DrawBatch {
    key: BatchKey,
    first_vert: u32,
    vert_count: u32,
}

enum RecordedOp {
    Draws { first_batch: usize, count: usize },
    Fill { offset: u32, w: u32, h: u32 },
    Upload { offset: u32, w: u32, h: u32 },
    BlitCopy { offset: u32, w: u32, h: u32 },
    BlitApply { offset: u32, w: u32, h: u32 },
    DownsampleTile { offset: u32, w: u32, h: u32 },
    SyncStencilTiles(u128),
}

struct GpuState {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipes: Pipelines,
    vram: GpuVram,
    need_full_upload: bool,
    vertices: Vec<GpuVertex>,
    batches: Vec<DrawBatch>,
    recorded: Vec<RecordedOp>,
    upload_u32: Vec<u32>,
}

/// Hardware-accelerated `GpuBackend` backed by `SoftwareGpu` for exact register/timing state and
/// `wgpu` for upscaled PGXP rendering, supporting seamless live `F2` SW/HW switching.
pub struct WgpuGpu {
    pub sw: SoftwareGpu,
    config: WgpuConfig,
    readback_mode: VramReadbackMode,
    gpu: Option<GpuState>,
}

impl WgpuGpu {
    /// Creates a `WgpuGpu` initially running in `SoftwareGpu` mode until `attach_device` is called
    /// (ideal for `winit 0.30` where the `wgpu::Device` is created inside `ApplicationHandler::resumed`).
    #[must_use]
    pub fn new_deferred(config: WgpuConfig) -> Self {
        Self {
            sw: SoftwareGpu::new(),
            config,
            readback_mode: VramReadbackMode::Default,
            gpu: None,
        }
    }

    /// Creates a standalone headless `WgpuGpu` (for `psx-cli` and integration tests).
    pub fn new_headless(config: WgpuConfig) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
            }))
        })
        .map_err(|e| format!("no compatible headless wgpu adapter found: {e}"))?;

        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(16_384),
            ..wgpu::Limits::default()
        }
        .using_resolution(adapter_limits);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("psx-headless-gpu-device"),
            required_limits,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to create headless wgpu device: {e}"))?;

        let mut g = Self::new_deferred(config);
        g.attach_device(Arc::new(device), Arc::new(queue));
        Ok(g)
    }

    /// Attaches an existing `wgpu::Device` + `wgpu::Queue` (shared with the desktop presenter).
    pub fn attach_device(&mut self, device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) {
        let pipes = Pipelines::new(&device);
        let vram = GpuVram::new(&device, &queue, &pipes, self.config.scale);
        self.config.scale = vram.scale;
        self.gpu = Some(GpuState {
            device,
            queue,
            pipes,
            vram,
            need_full_upload: true,
            vertices: Vec::with_capacity(8_192),
            batches: Vec::with_capacity(256),
            recorded: Vec::with_capacity(256),
            upload_u32: Vec::with_capacity(65_536),
        });
        let hw = self.config.hardware_enabled;
        self.sw.set_cmd_log_enabled(hw);
        self.sw.set_skip_raster(hw);
    }

    #[inline(always)]
    #[must_use]
    pub const fn scale(&self) -> u32 {
        self.config.scale
    }

    #[inline(always)]
    #[must_use]
    pub fn is_hardware_active(&self) -> bool {
        self.config.hardware_enabled && self.gpu.is_some()
    }

    #[inline(always)]
    #[must_use]
    pub const fn config(&self) -> WgpuConfig {
        self.config
    }

    /// Toggles between hardware `wgpu` rendering and 1x `SoftwareGpu` live without losing VRAM.
    pub fn set_hardware_enabled(&mut self, enabled: bool) {
        if self.config.hardware_enabled == enabled {
            return;
        }
        if !enabled {
            self.sync_all_vram_to_cpu();
            self.sw.set_cmd_log_enabled(false);
            self.sw.set_skip_raster(false);
            self.config.hardware_enabled = false;
        } else if let Some(gs) = &mut self.gpu {
            gs.need_full_upload = true;
            gs.vram.raw_dirty_tiles = 0;
            gs.vram.gpu_dirty_for_cpu = 0;
            gs.vram.stencil_dirty_tiles = u128::MAX;
            self.sw.cmd_log_mut().clear();
            self.sw.set_cmd_log_enabled(true);
            self.sw.set_skip_raster(true);
            self.config.hardware_enabled = true;
        }
    }

    /// Flushes all pending GP0 commands to the GPU and runs the display scanout compute shader.
    pub fn flush_and_scanout(&mut self) -> Option<(&wgpu::Texture, &wgpu::TextureView, u32, u32)> {
        if !self.is_hardware_active() {
            return None;
        }
        self.flush_commands();
        let info = self.sw.current_display_info();
        let gs = self.gpu.as_mut()?;
        let is_24bit = matches!(info.depth, DisplayDepth::Bits24);
        let out_w = if is_24bit {
            info.width.max(1)
        } else {
            (info.width * gs.vram.scale).max(1)
        };
        let out_h = if is_24bit {
            info.height.max(1)
        } else {
            (info.height * gs.vram.scale).max(1)
        };
        gs.vram
            .ensure_scanout_size(&gs.device, &gs.pipes, out_w, out_h);

        let mut encoder = gs
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("psx-scanout-encoder"),
            });
        gs.vram.op_count = 0;

        // 24-bit scanout reads packed bytes from `vram_raw`; sync overlapping GPU-dirty tiles first
        if is_24bit && !info.display_disabled {
            let disp_rect = VramRect {
                x: info.vram_x,
                y: info.vram_y,
                w: ((info.width * 3).div_ceil(2)).min(1024) as u16,
                h: info.height.min(512) as u16,
            };
            let need = gs.vram.raw_dirty_tiles & rect_tile_mask(disp_rect);
            if need != 0 {
                let mut dispatches = [(0u32, 0u32, 0u32); 128];
                let mut dispatch_count = 0usize;
                let mut rem = need;
                while rem != 0 {
                    let t = rem.trailing_zeros();
                    let tr = tile_rect(t);
                    if let Some(off) = gs.vram.push_op(OpParams {
                        p0: u32::from(tr.x),
                        p1: u32::from(tr.y),
                        p2: u32::from(tr.w),
                        p3: u32::from(tr.h),
                        p4: 0,
                        p5: 0,
                        p6: gs.vram.scale,
                        p7: 0,
                    }) {
                        dispatches[dispatch_count] = (off, u32::from(tr.w), u32::from(tr.h));
                        dispatch_count += 1;
                        gs.vram.raw_dirty_tiles &= !(1u128 << t);
                    }
                    rem &= rem - 1;
                }
                if dispatch_count > 0 {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("psx-scanout-ds"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&gs.pipes.cs_downsample_rect);
                    for &(off, w, h) in &dispatches[..dispatch_count] {
                        pass.set_bind_group(0, &gs.vram.downsample_bg, &[off]);
                        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
                    }
                }
            }
        }

        if let Some(sc_off) = gs.vram.push_op(OpParams {
            p0: u32::from(info.vram_x),
            p1: u32::from(info.vram_y),
            p2: info.width,
            p3: info.height,
            p4: u32::from(is_24bit),
            p5: u32::from(info.display_disabled),
            p6: gs.vram.scale,
            p7: 0,
        }) {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("psx-scanout-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gs.pipes.cs_scanout);
            pass.set_bind_group(0, &gs.vram.scanout_bg, &[sc_off]);
            pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
        }
        gs.vram.upload_op_uniforms(&gs.queue);
        gs.queue.submit(std::iter::once(encoder.finish()));

        Some((&gs.vram.scanout_tex, &gs.vram.scanout_view, out_w, out_h))
    }

    /// Waits for submitted GPU work to finish (used by headless benchmarks for accurate GPU timing).
    pub fn poll_wait(&self) {
        if let Some(gs) = &self.gpu {
            let _ = gs.device.poll(wgpu::PollType::Wait);
        }
    }

    /// Reads back the upscaled (or native 24-bit) hardware scanout as `RGBA8` `(width, height, bytes)`.
    pub fn read_scaled_display_rgba8(&mut self) -> (DisplayInfo, u32, u32, Vec<u8>) {
        let info = self.sw.current_display_info();
        if !self.is_hardware_active() {
            let mut rgba = vec![0u8; info.rgba8_byte_len()];
            self.sw.render_display_rgba8(&mut rgba);
            return (info, info.width, info.height, rgba);
        }
        let Some((_, _, out_w, out_h)) = self.flush_and_scanout() else {
            let mut rgba = vec![0u8; info.rgba8_byte_len()];
            self.sw.render_display_rgba8(&mut rgba);
            return (info, info.width, info.height, rgba);
        };
        let gs = self.gpu.as_mut().unwrap();
        let unpadded_bpr = out_w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let total_bytes = u64::from(padded_bpr) * u64::from(out_h);
        gs.vram.ensure_img_readback(&gs.device, total_bytes);
        let staging = gs.vram.img_readback_buf.as_ref().unwrap();

        let mut encoder = gs
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("psx-img-readback-enc"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &gs.vram.scanout_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(out_h),
                },
            },
            wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
        );
        gs.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(0..total_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = gs.device.poll(wgpu::PollType::Wait);
        let mut out = vec![0u8; (out_w * out_h * 4) as usize];
        if rx.recv().ok().and_then(Result::ok).is_some() {
            let mapped = slice.get_mapped_range();
            for y in 0..out_h as usize {
                let src_off = y * (padded_bpr as usize);
                let dst_off = y * (unpadded_bpr as usize);
                out[dst_off..dst_off + unpadded_bpr as usize]
                    .copy_from_slice(&mapped[src_off..src_off + unpadded_bpr as usize]);
            }
            drop(mapped);
            staging.unmap();
        }
        (info, out_w, out_h, out)
    }

    /// Reads back the 1x synced `1024x512` VRAM into `out` (`RGBA8`).
    pub fn read_vram_1x_rgba8(&mut self, out: &mut [u8]) {
        if self.is_hardware_active() {
            self.sync_all_vram_to_cpu();
        }
        scanout_vram_rgba8(self.sw.vram(), out);
    }

    /// Flushes all pending `SoftwareGpu` commands into `wgpu`!
    pub fn flush_commands(&mut self) {
        if !self.config.hardware_enabled {
            return;
        }
        let Some(gs) = &mut self.gpu else {
            return;
        };
        if !gs.need_full_upload && self.sw.cmd_log().is_empty() {
            return;
        }

        gs.vertices.clear();
        gs.batches.clear();
        gs.recorded.clear();
        gs.upload_u32.clear();
        gs.vram.op_count = 0;

        let scale = gs.vram.scale;
        let true_color = self.config.true_color;
        let bilinear = self.config.bilinear;

        if gs.need_full_upload {
            gs.upload_u32
                .extend(self.sw.vram().iter().map(|&px| u32::from(px)));
            if let Some(off) = gs.vram.push_op(OpParams {
                p0: 0,
                p1: 0,
                p2: VRAM_WIDTH as u32,
                p3: VRAM_HEIGHT as u32,
                p4: 0,
                p5: 0,
                p6: scale,
                p7: 0,
            }) {
                gs.recorded.push(RecordedOp::Upload {
                    offset: off,
                    w: VRAM_WIDTH as u32,
                    h: VRAM_HEIGHT as u32,
                });
                gs.recorded.push(RecordedOp::SyncStencilTiles(u128::MAX));
            }
            gs.vram.raw_dirty_tiles = 0;
            gs.vram.gpu_dirty_for_cpu = 0;
            gs.vram.stencil_dirty_tiles = 0;
            gs.need_full_upload = false;
        }

        let log_upload_base = gs.upload_u32.len() as u32;
        gs.upload_u32.extend(
            self.sw
                .cmd_log()
                .upload_pixels
                .iter()
                .map(|&px| u32::from(px)),
        );

        // Upload staged CPU->VRAM pixels once before draining commands so mid-loop
        // `submit_recorded` splits keep all `log_upload_base + data_offset` slices valid.
        let total_uploaded_words = if !gs.upload_u32.is_empty() {
            gs.vram
                .ensure_upload_capacity(&gs.device, &gs.pipes, gs.upload_u32.len());
            let cap = gs.vram.upload_cap.min(gs.upload_u32.len());
            gs.queue.write_buffer(
                &gs.vram.upload_buf,
                0,
                bytemuck::cast_slice(&gs.upload_u32[..cap]),
            );
            gs.upload_u32.clear();
            cap as u32
        } else {
            0
        };

        let cmds = std::mem::take(&mut self.sw.cmd_log_mut().commands);
        self.sw.cmd_log_mut().upload_pixels.clear();

        let mut open_batch_idx: Option<usize> = None;

        for cmd in cmds {
            // Leave headroom for multi-tile downsample/stencil sync inside one submission
            if gs.vram.op_count + 140 >= MAX_OP_SLOTS {
                submit_recorded(gs);
                open_batch_idx = None;
            }

            match cmd {
                Gp0Command::FillRect {
                    x,
                    y,
                    w,
                    h,
                    r5,
                    g5,
                    b5,
                } => {
                    open_batch_idx = None;
                    let color15 = u32::from(r5) | (u32::from(g5) << 5) | (u32::from(b5) << 10);
                    if let Some(off) = gs.vram.push_op(OpParams {
                        p0: u32::from(x),
                        p1: u32::from(y),
                        p2: u32::from(w),
                        p3: u32::from(h),
                        p4: color15,
                        p5: 0,
                        p6: scale,
                        p7: 0,
                    }) {
                        gs.recorded.push(RecordedOp::Fill {
                            offset: off,
                            w: u32::from(w),
                            h: u32::from(h),
                        });
                        let mask = rect_tile_mask(VramRect { x, y, w, h });
                        gs.vram.raw_dirty_tiles &=
                            !fully_covered_tile_mask(VramRect { x, y, w, h });
                        gs.vram.gpu_dirty_for_cpu |= mask;
                        gs.vram.stencil_dirty_tiles |= mask;
                    }
                }
                Gp0Command::CpuToVramUpload {
                    rect,
                    data_offset,
                    data_len,
                    force_mask_bit,
                    check_mask_bit,
                } => {
                    open_batch_idx = None;
                    let src_offset = log_upload_base.saturating_add(data_offset);
                    if src_offset.saturating_add(data_len) > total_uploaded_words {
                        continue;
                    }
                    let mask = rect_tile_mask(rect);
                    if check_mask_bit {
                        // Ensure `vram_raw` holds up-to-date mask bits for any overlapping GPU draws
                        encode_downsample_tiles(gs, mask);
                    }
                    let flags = u32::from(force_mask_bit) | (u32::from(check_mask_bit) << 1);
                    if let Some(off) = gs.vram.push_op(OpParams {
                        p0: u32::from(rect.x),
                        p1: u32::from(rect.y),
                        p2: u32::from(rect.w),
                        p3: u32::from(rect.h),
                        p4: 0,
                        p5: src_offset,
                        p6: scale,
                        p7: flags,
                    }) {
                        gs.recorded.push(RecordedOp::Upload {
                            offset: off,
                            w: u32::from(rect.w),
                            h: u32::from(rect.h),
                        });
                        gs.vram.raw_dirty_tiles &= !fully_covered_tile_mask(rect);
                        if check_mask_bit {
                            // Unwritten pixels kept existing `vram_raw`; already synced above
                            gs.vram.raw_dirty_tiles &= !mask;
                        }
                        gs.vram.gpu_dirty_for_cpu |= mask;
                        gs.vram.stencil_dirty_tiles |= mask;
                    }
                }
                Gp0Command::VramBlit {
                    src_x,
                    src_y,
                    dst_x,
                    dst_y,
                    w,
                    h,
                    force_mask_bit,
                    check_mask_bit,
                } => {
                    open_batch_idx = None;
                    let sw = u32::from(w) * scale;
                    let sh = u32::from(h) * scale;
                    // Snapshot source rect (and destination rect if check_mask_bit is enabled)
                    if let Some(c_off) = gs.vram.push_op(OpParams {
                        p0: u32::from(src_x),
                        p1: u32::from(src_y),
                        p2: 0,
                        p3: 0,
                        p4: u32::from(w),
                        p5: u32::from(h),
                        p6: scale,
                        p7: 0,
                    }) {
                        gs.recorded.push(RecordedOp::BlitCopy {
                            offset: c_off,
                            w: sw,
                            h: sh,
                        });
                    }
                    if check_mask_bit
                        && let Some(d_off) = gs.vram.push_op(OpParams {
                            p0: u32::from(dst_x),
                            p1: u32::from(dst_y),
                            p2: 0,
                            p3: 0,
                            p4: u32::from(w),
                            p5: u32::from(h),
                            p6: scale,
                            p7: 0,
                        })
                    {
                        gs.recorded.push(RecordedOp::BlitCopy {
                            offset: d_off,
                            w: sw,
                            h: sh,
                        });
                    }
                    let flags = u32::from(force_mask_bit) | (u32::from(check_mask_bit) << 1);
                    if let Some(a_off) = gs.vram.push_op(OpParams {
                        p0: u32::from(src_x),
                        p1: u32::from(src_y),
                        p2: u32::from(dst_x),
                        p3: u32::from(dst_y),
                        p4: u32::from(w),
                        p5: u32::from(h),
                        p6: scale,
                        p7: flags,
                    }) {
                        gs.recorded.push(RecordedOp::BlitApply {
                            offset: a_off,
                            w: sw,
                            h: sh,
                        });
                    }
                    let drect = VramRect {
                        x: dst_x,
                        y: dst_y,
                        w,
                        h,
                    };
                    let dmask = rect_tile_mask(drect);
                    gs.vram.raw_dirty_tiles |= dmask;
                    gs.vram.gpu_dirty_for_cpu |= dmask;
                    gs.vram.stencil_dirty_tiles |= dmask;
                }
                Gp0Command::Triangle {
                    verts,
                    env,
                    flags,
                    clut_x,
                    clut_y,
                } => {
                    let Some((scissor, clip_rect)) = env_scissor(&env, scale) else {
                        continue;
                    };
                    let eff_tex = flags.textured && !env.tex_disable;
                    let apply_dither =
                        env.dither && (flags.gouraud || (eff_tex && !flags.raw_texture));
                    let vflags = pack_flags(
                        eff_tex,
                        flags.raw_texture,
                        flags.semi_transparent,
                        apply_dither,
                        env.force_mask_bit,
                        env.tex_depth as u8,
                        env.semi_mode,
                        true_color,
                        bilinear,
                    );
                    let tex_info = pack_tex_info(&env, clut_x, clut_y);
                    let tex_win = pack_tex_win(&env);

                    let tri = [
                        hw_to_gpu(verts[0], vflags, tex_info, tex_win),
                        hw_to_gpu(verts[1], vflags, tex_info, tex_win),
                        hw_to_gpu(verts[2], vflags, tex_info, tex_win),
                    ];
                    let min_x = verts[0].x.min(verts[1].x).min(verts[2].x).floor() as i32;
                    let max_x = verts[0].x.max(verts[1].x).max(verts[2].x).ceil() as i32;
                    let min_y = verts[0].y.min(verts[1].y).min(verts[2].y).floor() as i32;
                    let max_y = verts[0].y.max(verts[1].y).max(verts[2].y).ceil() as i32;
                    let bbox = intersect_rect(min_x, min_y, max_x, max_y, clip_rect);
                    if bbox.is_empty() {
                        continue;
                    }
                    emit_primitive(
                        gs,
                        &mut open_batch_idx,
                        &tri,
                        scissor,
                        bbox,
                        &env,
                        flags,
                        eff_tex,
                        clut_x,
                        clut_y,
                    );
                }
                Gp0Command::Line {
                    verts,
                    env,
                    gouraud: _,
                    semi_transparent,
                } => {
                    let Some((scissor, clip_rect)) = env_scissor(&env, scale) else {
                        continue;
                    };
                    let vflags = pack_flags(
                        false,
                        false,
                        semi_transparent,
                        env.dither,
                        env.force_mask_bit,
                        0,
                        env.semi_mode,
                        true_color,
                        false,
                    );
                    let x0 = verts[0].x + 0.5;
                    let y0 = verts[0].y + 0.5;
                    let x1 = verts[1].x + 0.5;
                    let y1 = verts[1].y + 0.5;
                    let dx = x1 - x0;
                    let dy = y1 - y0;
                    let len = (dx * dx + dy * dy).sqrt();
                    let (ux, uy) = if len > 1e-4 {
                        (dx / len, dy / len)
                    } else {
                        (1.0, 0.0)
                    };
                    let (px, py) = (-uy * 0.5, ux * 0.5);
                    let (sx0, sy0) = (x0 - ux * 0.5, y0 - uy * 0.5);
                    let (sx1, sy1) = (x1 + ux * 0.5, y1 + uy * 0.5);
                    let mk = |x, y, v: HwVertex| GpuVertex {
                        pos: [x, y],
                        clip_w: 1.0,
                        tex_win: 0,
                        color: [f32::from(v.r), f32::from(v.g), f32::from(v.b)],
                        flags: vflags,
                        uv: [0.0, 0.0],
                        tex_info: 0,
                        _pad: 0,
                    };
                    let a = mk(sx0 + px, sy0 + py, verts[0]);
                    let b = mk(sx0 - px, sy0 - py, verts[0]);
                    let c = mk(sx1 + px, sy1 + py, verts[1]);
                    let d = mk(sx1 - px, sy1 - py, verts[1]);
                    let quad_verts = [a, b, c, b, c, d];
                    let min_x = verts[0].x.min(verts[1].x).floor() as i32 - 1;
                    let max_x = verts[0].x.max(verts[1].x).ceil() as i32 + 2;
                    let min_y = verts[0].y.min(verts[1].y).floor() as i32 - 1;
                    let max_y = verts[0].y.max(verts[1].y).ceil() as i32 + 2;
                    let bbox = intersect_rect(min_x, min_y, max_x, max_y, clip_rect);
                    if bbox.is_empty() {
                        continue;
                    }
                    let flags = DrawFlags {
                        gouraud: true,
                        textured: false,
                        semi_transparent,
                        raw_texture: false,
                    };
                    emit_primitive(
                        gs,
                        &mut open_batch_idx,
                        &quad_verts,
                        scissor,
                        bbox,
                        &env,
                        flags,
                        false,
                        0,
                        0,
                    );
                }
                Gp0Command::Rect {
                    x,
                    y,
                    w,
                    h,
                    r,
                    g,
                    b,
                    u,
                    v,
                    env,
                    flags,
                    clut_x,
                    clut_y,
                } => {
                    let Some((scissor, clip_rect)) = env_scissor(&env, scale) else {
                        continue;
                    };
                    let eff_tex = flags.textured && !env.tex_disable;
                    // Rectangles are NEVER dithered on PS1 hardware!
                    let vflags = pack_flags(
                        eff_tex,
                        flags.raw_texture,
                        flags.semi_transparent,
                        false,
                        env.force_mask_bit,
                        env.tex_depth as u8,
                        env.semi_mode,
                        true_color,
                        bilinear,
                    );
                    let tex_info = pack_tex_info(&env, clut_x, clut_y);
                    let tex_win = pack_tex_win(&env);
                    let x0 = f32::from(x);
                    let y0 = f32::from(y);
                    let x1 = f32::from(x) + f32::from(w);
                    let y1 = f32::from(y) + f32::from(h);
                    let (u0, u1) = if env.texrect_x_flip {
                        (f32::from(u) + 1.0, f32::from(u) + 1.0 - f32::from(w))
                    } else {
                        (f32::from(u), f32::from(u) + f32::from(w))
                    };
                    let (v0, v1) = if env.texrect_y_flip {
                        (f32::from(v) + 1.0, f32::from(v) + 1.0 - f32::from(h))
                    } else {
                        (f32::from(v), f32::from(v) + f32::from(h))
                    };
                    let col = [f32::from(r), f32::from(g), f32::from(b)];
                    let mk = |px, py, pu, pv| GpuVertex {
                        pos: [px, py],
                        clip_w: 1.0,
                        tex_win,
                        color: col,
                        flags: vflags,
                        uv: [pu, pv],
                        tex_info,
                        _pad: 0,
                    };
                    let q = [
                        mk(x0, y0, u0, v0),
                        mk(x1, y0, u1, v0),
                        mk(x0, y1, u0, v1),
                        mk(x1, y0, u1, v0),
                        mk(x0, y1, u0, v1),
                        mk(x1, y1, u1, v1),
                    ];
                    let bbox = intersect_rect(
                        i32::from(x),
                        i32::from(y),
                        i32::from(x) + i32::from(w),
                        i32::from(y) + i32::from(h),
                        clip_rect,
                    );
                    if bbox.is_empty() {
                        continue;
                    }
                    emit_primitive(
                        gs,
                        &mut open_batch_idx,
                        &q,
                        scissor,
                        bbox,
                        &env,
                        flags,
                        eff_tex,
                        clut_x,
                        clut_y,
                    );
                }
            }
        }

        if !gs.recorded.is_empty() {
            submit_recorded(gs);
        }
    }

    fn sync_readback_rect_to_cpu(&mut self, rect: VramRect) {
        if !self.config.hardware_enabled || self.readback_mode == VramReadbackMode::Disabled {
            return;
        }
        if self.gpu.is_none() || rect.is_empty() {
            return;
        }
        self.flush_commands();
        let gs = self.gpu.as_mut().unwrap();
        let rmask = rect_tile_mask(rect);
        if (gs.vram.gpu_dirty_for_cpu & rmask) == 0 {
            return;
        }

        gs.vertices.clear();
        gs.batches.clear();
        gs.recorded.clear();
        gs.upload_u32.clear();
        gs.vram.op_count = 0;

        encode_downsample_tiles(gs, rmask);
        if !gs.recorded.is_empty() {
            submit_recorded(gs);
        }

        // Pack the requested rectangle (with 1024x512 wrap) into readback_gpu_buf -> staging
        let count = u32::from(rect.w) * u32::from(rect.h);
        let bytes = u64::from(count) * 4;
        gs.vram.op_count = 0;
        let Some(off) = gs.vram.push_op(OpParams {
            p0: u32::from(rect.x),
            p1: u32::from(rect.y),
            p2: u32::from(rect.w),
            p3: u32::from(rect.h),
            p4: 0,
            p5: 0,
            p6: gs.vram.scale,
            p7: 0,
        }) else {
            return;
        };
        let mut encoder = gs
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("psx-vram-readback-enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("psx-pack-readback"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&gs.pipes.cs_pack_readback);
            pass.set_bind_group(0, &gs.vram.downsample_bg, &[off]);
            pass.dispatch_workgroups(
                u32::from(rect.w).div_ceil(8),
                u32::from(rect.h).div_ceil(8),
                1,
            );
        }
        encoder.copy_buffer_to_buffer(
            &gs.vram.readback_gpu_buf,
            0,
            &gs.vram.readback_staging_buf,
            0,
            bytes,
        );
        gs.vram.upload_op_uniforms(&gs.queue);
        gs.queue.submit(std::iter::once(encoder.finish()));

        let slice = gs.vram.readback_staging_buf.slice(0..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = gs.device.poll(wgpu::PollType::Wait);
        if rx.recv().ok().and_then(Result::ok).is_some() {
            let mapped = slice.get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&mapped);
            let cpu_vram = self.sw.vram_mut();
            let rw = usize::from(rect.w);
            let rh = usize::from(rect.h);
            for dy in 0..rh {
                let vy = (usize::from(rect.y) + dy) & (VRAM_HEIGHT - 1);
                let row = vy * VRAM_WIDTH;
                let src_row = dy * rw;
                for dx in 0..rw {
                    let vx = (usize::from(rect.x) + dx) & (VRAM_WIDTH - 1);
                    cpu_vram[row + vx] = words[src_row + dx] as u16;
                }
            }
            drop(mapped);
            gs.vram.readback_staging_buf.unmap();
            gs.vram.gpu_dirty_for_cpu &= !fully_covered_tile_mask(rect);
        }
    }

    /// Synchronizes any GPU-dirty 1x VRAM tiles back into `self.sw.vram()`.
    /// Call this before `System::save_state()` or `System::state_hash_crc32()` while in HW mode.
    pub fn sync_all_vram_to_cpu(&mut self) {
        let prev = self.readback_mode;
        if prev == VramReadbackMode::Disabled {
            self.readback_mode = VramReadbackMode::AccurateCompute;
        }
        self.sync_readback_rect_to_cpu(VramRect::FULL);
        self.readback_mode = prev;
    }

    fn maybe_handle_cmd_log_side_effects(&mut self) {
        if !self.is_hardware_active() {
            return;
        }
        if let Some(rect) = self.sw.take_pending_readback() {
            self.sync_readback_rect_to_cpu(rect);
        } else if self.sw.cmd_log().len() >= MAX_CMD_LOG_LEN
            || self.sw.cmd_log().upload_pixels.len() >= VRAM_PIXELS * 2
        {
            self.flush_commands();
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn pack_flags(
    textured: bool,
    raw_tex: bool,
    semi_trans: bool,
    dither: bool,
    force_mask: bool,
    depth: u8,
    semi_mode: u8,
    true_color: bool,
    bilinear: bool,
) -> u32 {
    let mut f = 0u32;
    if textured {
        f |= FLAG_TEXTURED;
    }
    if raw_tex {
        f |= FLAG_RAW_TEX;
    }
    if semi_trans {
        f |= FLAG_SEMI_TRANS;
    }
    if dither {
        f |= FLAG_DITHER;
    }
    if force_mask {
        f |= FLAG_FORCE_MASK;
    }
    f |= u32::from(depth & 3) << 5;
    f |= u32::from(semi_mode & 3) << 7;
    if true_color {
        f |= FLAG_TRUE_COLOR;
    }
    if bilinear {
        f |= FLAG_BILINEAR;
    }
    f
}

#[inline]
fn pack_tex_info(env: &DrawEnv, clut_x: u16, clut_y: u16) -> u32 {
    let tx = ((env.texpage_x / 64) as u32) & 0xF;
    let ty = ((env.texpage_y / 256) as u32) & 1;
    let cx = u32::from((clut_x / 16) & 0x3F);
    let cy = u32::from(clut_y & 0x1FF);
    tx | (ty << 4) | (cx << 5) | (cy << 11)
}

#[inline]
fn pack_tex_win(env: &DrawEnv) -> u32 {
    u32::from(env.tex_win_mask_x & 31)
        | (u32::from(env.tex_win_mask_y & 31) << 5)
        | (u32::from(env.tex_win_off_x & 31) << 10)
        | (u32::from(env.tex_win_off_y & 31) << 15)
}

#[inline]
fn hw_to_gpu(v: HwVertex, flags: u32, tex_info: u32, tex_win: u32) -> GpuVertex {
    GpuVertex {
        pos: [v.x, v.y],
        clip_w: if v.pgxp_valid { v.w.max(1.0) } else { 1.0 },
        tex_win,
        color: [f32::from(v.r), f32::from(v.g), f32::from(v.b)],
        flags,
        uv: [f32::from(v.u), f32::from(v.v)],
        tex_info,
        _pad: 0,
    }
}

fn env_scissor(env: &DrawEnv, scale: u32) -> Option<([u32; 4], VramRect)> {
    if env.draw_x1 > env.draw_x2 || env.draw_y1 > env.draw_y2 {
        return None;
    }
    let x0 = env.draw_x1.clamp(0, VRAM_WIDTH as i32 - 1) as u32;
    let y0 = env.draw_y1.clamp(0, VRAM_HEIGHT as i32 - 1) as u32;
    let x1 = env.draw_x2.clamp(0, VRAM_WIDTH as i32 - 1) as u32;
    let y1 = env.draw_y2.clamp(0, VRAM_HEIGHT as i32 - 1) as u32;
    if x0 > x1 || y0 > y1 {
        return None;
    }
    let w = x1 - x0 + 1;
    let h = y1 - y0 + 1;
    Some((
        [x0 * scale, y0 * scale, w * scale, h * scale],
        VramRect {
            x: x0 as u16,
            y: y0 as u16,
            w: w as u16,
            h: h as u16,
        },
    ))
}

fn intersect_rect(min_x: i32, min_y: i32, max_x: i32, max_y: i32, clip: VramRect) -> VramRect {
    let x0 = min_x.max(i32::from(clip.x));
    let y0 = min_y.max(i32::from(clip.y));
    let x1 = max_x.min(i32::from(clip.x) + i32::from(clip.w));
    let y1 = max_y.min(i32::from(clip.y) + i32::from(clip.h));
    if x0 >= x1 || y0 >= y1 {
        VramRect::default()
    } else {
        VramRect {
            x: x0 as u16,
            y: y0 as u16,
            w: (x1 - x0) as u16,
            h: (y1 - y0) as u16,
        }
    }
}

fn encode_downsample_tiles(gs: &mut GpuState, tile_mask: u128) {
    let need = gs.vram.raw_dirty_tiles & tile_mask;
    if need == 0 {
        return;
    }
    let mut rem = need;
    while rem != 0 {
        let t = rem.trailing_zeros();
        let tr = tile_rect(t);
        if let Some(off) = gs.vram.push_op(OpParams {
            p0: u32::from(tr.x),
            p1: u32::from(tr.y),
            p2: u32::from(tr.w),
            p3: u32::from(tr.h),
            p4: 0,
            p5: 0,
            p6: gs.vram.scale,
            p7: 0,
        }) {
            gs.recorded.push(RecordedOp::DownsampleTile {
                offset: off,
                w: u32::from(tr.w),
                h: u32::from(tr.h),
            });
            gs.vram.raw_dirty_tiles &= !(1u128 << t);
        }
        rem &= rem - 1;
    }
}

fn push_draw(
    gs: &mut GpuState,
    open_batch_idx: &mut Option<usize>,
    key: BatchKey,
    verts: &[GpuVertex],
) {
    let first_vert = gs.vertices.len() as u32;
    let vert_count = verts.len() as u32;
    gs.vertices.extend_from_slice(verts);

    if let Some(bi) = *open_batch_idx
        && gs.batches[bi].key == key
        && gs.batches[bi].first_vert + gs.batches[bi].vert_count == first_vert
    {
        gs.batches[bi].vert_count += vert_count;
        return;
    }

    let new_bi = gs.batches.len();
    gs.batches.push(DrawBatch {
        key,
        first_vert,
        vert_count,
    });
    if let Some(RecordedOp::Draws { count, .. }) = gs.recorded.last_mut()
        && open_batch_idx.is_some()
    {
        *count += 1;
    } else {
        gs.recorded.push(RecordedOp::Draws {
            first_batch: new_bi,
            count: 1,
        });
    }
    *open_batch_idx = Some(new_bi);
}

#[allow(clippy::too_many_arguments)]
fn emit_primitive(
    gs: &mut GpuState,
    open_batch_idx: &mut Option<usize>,
    verts: &[GpuVertex],
    scissor: [u32; 4],
    bbox: VramRect,
    env: &DrawEnv,
    flags: DrawFlags,
    eff_tex: bool,
    clut_x: u16,
    clut_y: u16,
) {
    if eff_tex {
        let depth = env.tex_depth as u8;
        let sample_mask = texpage_tile_mask(env.texpage_x, env.texpage_y, depth)
            | clut_tile_mask(clut_x, clut_y, depth);
        if (gs.vram.raw_dirty_tiles & sample_mask) != 0 {
            *open_batch_idx = None;
            encode_downsample_tiles(gs, sample_mask);
        }
    }

    let dst_mask = rect_tile_mask(bbox);
    if env.check_mask_bit && (gs.vram.stencil_dirty_tiles & dst_mask) != 0 {
        let need = gs.vram.stencil_dirty_tiles & dst_mask;
        *open_batch_idx = None;
        gs.recorded.push(RecordedOp::SyncStencilTiles(need));
        gs.vram.stencil_dirty_tiles &= !need;
    }

    if !eff_tex {
        let blend = if flags.semi_transparent {
            BlendMode::from_semi(env.semi_mode)
        } else {
            BlendMode::Opaque
        };
        let stencil = StencilMode::new(env.check_mask_bit, env.force_mask_bit);
        push_draw(
            gs,
            open_batch_idx,
            BatchKey {
                scissor,
                blend,
                stencil,
                pass_filter: 0,
            },
            verts,
        );
    } else if flags.semi_transparent {
        // Textured semi-transparent: bit15==0 is opaque, bit15==1 blends!
        let sm_opaque = StencilMode::new(env.check_mask_bit, env.force_mask_bit);
        push_draw(
            gs,
            open_batch_idx,
            BatchKey {
                scissor,
                blend: BlendMode::Opaque,
                stencil: sm_opaque,
                pass_filter: 1,
            },
            verts,
        );
        let sm_semi = StencilMode::new(env.check_mask_bit, true);
        push_draw(
            gs,
            open_batch_idx,
            BatchKey {
                scissor,
                blend: BlendMode::from_semi(env.semi_mode),
                stencil: sm_semi,
                pass_filter: 2,
            },
            verts,
        );
    } else if env.force_mask_bit {
        push_draw(
            gs,
            open_batch_idx,
            BatchKey {
                scissor,
                blend: BlendMode::Opaque,
                stencil: StencilMode::new(env.check_mask_bit, true),
                pass_filter: 0,
            },
            verts,
        );
    } else if env.check_mask_bit {
        // Two-pass keeps stencil bit 0 exact for mixed bit15 texels during check_mask_bit draws
        push_draw(
            gs,
            open_batch_idx,
            BatchKey {
                scissor,
                blend: BlendMode::Opaque,
                stencil: StencilMode::CheckKeepZero,
                pass_filter: 1,
            },
            verts,
        );
        push_draw(
            gs,
            open_batch_idx,
            BatchKey {
                scissor,
                blend: BlendMode::Opaque,
                stencil: StencilMode::CheckAndSet,
                pass_filter: 2,
            },
            verts,
        );
    } else {
        // Fast single-pass opaque textured draw: writes exact alpha, lazily syncs stencil if later needed
        push_draw(
            gs,
            open_batch_idx,
            BatchKey {
                scissor,
                blend: BlendMode::Opaque,
                stencil: StencilMode::AlwaysZero,
                pass_filter: 0,
            },
            verts,
        );
        gs.vram.stencil_dirty_tiles |= dst_mask;
    }

    gs.vram.raw_dirty_tiles |= dst_mask;
    gs.vram.gpu_dirty_for_cpu |= dst_mask;
}

fn submit_recorded(gs: &mut GpuState) {
    if !gs.vertices.is_empty() {
        gs.vram
            .ensure_vertex_capacity(&gs.device, gs.vertices.len());
        let cap = gs.vram.vertex_cap.min(gs.vertices.len());
        gs.queue.write_buffer(
            &gs.vram.vertex_buf,
            0,
            bytemuck::cast_slice(&gs.vertices[..cap]),
        );
    }
    gs.vram.upload_op_uniforms(&gs.queue);

    let mut encoder = gs
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("psx-frame-encoder"),
        });
    let scale = gs.vram.scale;

    for op in &gs.recorded {
        match *op {
            RecordedOp::Fill { offset, w, h } => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("psx-fill"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gs.pipes.cs_fill_rect);
                pass.set_bind_group(0, &gs.vram.fill_upload_bg, &[offset]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            RecordedOp::Upload { offset, w, h } => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("psx-upload"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gs.pipes.cs_upload_rect);
                pass.set_bind_group(0, &gs.vram.fill_upload_bg, &[offset]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            RecordedOp::BlitCopy { offset, w, h } => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("psx-blit-copy"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gs.pipes.cs_blit_copy);
                pass.set_bind_group(0, &gs.vram.blit_to_copy_bg, &[offset]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            RecordedOp::BlitApply { offset, w, h } => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("psx-blit-apply"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gs.pipes.cs_blit_apply);
                pass.set_bind_group(0, &gs.vram.blit_from_copy_bg, &[offset]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            RecordedOp::DownsampleTile { offset, w, h } => {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("psx-downsample"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&gs.pipes.cs_downsample_rect);
                pass.set_bind_group(0, &gs.vram.downsample_bg, &[offset]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            RecordedOp::SyncStencilTiles(mask) => {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("psx-sync-stencil"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &gs.vram.vram_ds_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                let mut rem = mask;
                while rem != 0 {
                    let t = rem.trailing_zeros();
                    let tr = tile_rect(t);
                    pass.set_scissor_rect(
                        u32::from(tr.x) * scale,
                        u32::from(tr.y) * scale,
                        u32::from(tr.w) * scale,
                        u32::from(tr.h) * scale,
                    );
                    pass.set_pipeline(&gs.pipes.sync_mask_clear);
                    pass.set_stencil_reference(0);
                    pass.draw(0..3, 0..1);
                    pass.set_pipeline(&gs.pipes.sync_mask_set);
                    pass.set_bind_group(0, &gs.vram.mask_sync_bg, &[]);
                    pass.set_stencil_reference(1);
                    pass.draw(0..3, 0..1);
                    rem &= rem - 1;
                }
            }
            RecordedOp::Draws { first_batch, count } => {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("psx-draw-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &gs.vram.vram_color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &gs.vram.vram_ds_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    occlusion_query_set: None,
                    timestamp_writes: None,
                });
                pass.set_vertex_buffer(0, gs.vram.vertex_buf.slice(..));
                let mut last_key: Option<BatchKey> = None;
                for batch in &gs.batches[first_batch..first_batch + count] {
                    let k = batch.key;
                    if last_key.is_none_or(|p| p.blend != k.blend || p.stencil != k.stencil) {
                        pass.set_pipeline(&gs.pipes.draw[k.blend as usize][k.stencil as usize]);
                        pass.set_stencil_reference(k.stencil.reference());
                        if let Some(c) = k.blend.constant_color() {
                            pass.set_blend_constant(c);
                        }
                    }
                    if last_key.is_none_or(|p| p.pass_filter != k.pass_filter) {
                        pass.set_bind_group(0, &gs.vram.draw_bg, &[k.pass_filter * UNIFORM_STRIDE]);
                    }
                    if last_key.is_none_or(|p| p.scissor != k.scissor) {
                        pass.set_scissor_rect(
                            k.scissor[0],
                            k.scissor[1],
                            k.scissor[2],
                            k.scissor[3],
                        );
                    }
                    let end = (batch.first_vert + batch.vert_count).min(gs.vram.vertex_cap as u32);
                    if batch.first_vert < end {
                        pass.draw(batch.first_vert..end, 0..1);
                    }
                    last_key = Some(k);
                }
            }
        }
    }

    gs.queue.submit(std::iter::once(encoder.finish()));
    gs.vertices.clear();
    gs.batches.clear();
    gs.recorded.clear();
    gs.vram.op_count = 0;
}

impl GpuBackend for WgpuGpu {
    fn read_gpuread(&mut self) -> u32 {
        self.sw.read_gpuread()
    }

    fn read_gpustat(&self) -> u32 {
        self.sw.read_gpustat()
    }

    fn write_gp0(&mut self, word: u32) {
        self.sw.write_gp0(word);
        self.maybe_handle_cmd_log_side_effects();
    }

    fn write_gp0_with_pgxp(&mut self, word: u32, pgxp: PgxpVertex) {
        self.sw.write_gp0_with_pgxp(word, pgxp);
        self.maybe_handle_cmd_log_side_effects();
    }

    fn write_gp1(&mut self, word: u32) {
        self.sw.write_gp1(word);
    }

    fn toggle_interlace_field(&mut self) {
        self.sw.toggle_interlace_field();
    }

    fn take_irq_request(&mut self) -> bool {
        self.sw.take_irq_request()
    }

    fn dotclock_divider(&self) -> u32 {
        self.sw.dotclock_divider()
    }

    fn is_pal(&self) -> bool {
        self.sw.is_pal()
    }

    fn enter_hblank(&mut self) -> psx_core::gpu::GpuTimingEdges {
        self.sw.enter_hblank()
    }

    fn finish_scanline(&mut self) -> psx_core::gpu::GpuTimingEdges {
        self.sw.finish_scanline()
    }

    fn next_hblank_start_cycles(&mut self) -> u64 {
        self.sw.next_hblank_start_cycles()
    }

    fn next_hblank_end_cycles(&mut self) -> u64 {
        self.sw.next_hblank_end_cycles()
    }

    fn display_info(&self) -> DisplayInfo {
        self.sw.display_info()
    }

    fn render_display_rgba8(&self, out: &mut [u8]) -> DisplayInfo {
        self.sw.render_display_rgba8(out)
    }

    fn render_vram_rgba8(&self, out: &mut [u8]) {
        self.sw.render_vram_rgba8(out);
    }

    fn save_state_bytes(&self) -> Result<Vec<u8>, &'static str> {
        self.sw.save_state_bytes()
    }

    fn load_state_bytes(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        self.sw.load_state_bytes(bytes)?;
        if let Some(gs) = &mut self.gpu {
            gs.need_full_upload = true;
            gs.vram.raw_dirty_tiles = 0;
            gs.vram.gpu_dirty_for_cpu = 0;
            gs.vram.stencil_dirty_tiles = u128::MAX;
        }
        Ok(())
    }

    fn vram_crc32(&self) -> u32 {
        self.sw.vram_crc32()
    }

    fn sync_clock(&mut self, now_cycle: u64) {
        self.sw.sync_clock(now_cycle);
    }

    fn set_pgxp_disable_2d(&mut self, disable: bool) {
        self.sw.set_pgxp_disable_2d(disable);
    }

    fn set_vram_readback_mode(&mut self, mode: VramReadbackMode) {
        self.readback_mode = mode;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psx_core::System;

    #[test]
    fn gp0_c0_readback_returns_expected_rgb555_triangle_pixels() {
        let Ok(gpu) = WgpuGpu::new_headless(WgpuConfig {
            scale: 4,
            true_color: false,
            bilinear: false,
            hardware_enabled: true,
        }) else {
            // Headless CI runner without GPU/software Vulkan adapter skips cleanly
            return;
        };

        let mut sys = System::new(gpu);
        // Set full draw area (0,0)..(1023,511), offset (0,0), mask off
        sys.bus.write32(0x1F80_1810, 0xE300_0000).unwrap();
        sys.bus.write32(0x1F80_1810, 0xE407_FFFF).unwrap();
        sys.bus.write32(0x1F80_1810, 0xE500_0000).unwrap();
        sys.bus.write32(0x1F80_1810, 0xE600_0000).unwrap();

        // Draw flat opaque pure-red triangle covering (0,0)-(32,0)-(0,32): R=0xF8 -> RGB555 0x001F
        sys.bus.write32(0x1F80_1810, 0x2000_00F8).unwrap();
        sys.bus.write32(0x1F80_1810, 0x0000_0000).unwrap();
        sys.bus.write32(0x1F80_1810, 0x0000_0020).unwrap();
        sys.bus.write32(0x1F80_1810, 0x0020_0000).unwrap();

        // Read back 2x1 at (4, 4) via GP0(C0h) + GPUREAD
        sys.bus.write32(0x1F80_1810, 0xC000_0000).unwrap();
        sys.bus.write32(0x1F80_1810, (4 << 16) | 4).unwrap();
        sys.bus.write32(0x1F80_1810, (1 << 16) | 2).unwrap();
        let word = sys.bus.read32(0x1F80_1810).unwrap().0;
        assert_eq!(word, 0x001F_001F, "GP0(C0h) readback must match RGB555 red");

        // Verify DMA2 VRAM->CPU into Main RAM also reads back the same pixel
        sys.bus.write32(0x1F80_1810, 0xC000_0000).unwrap();
        sys.bus.write32(0x1F80_1810, (4 << 16) | 4).unwrap();
        sys.bus.write32(0x1F80_1810, (1 << 16) | 2).unwrap();
        sys.bus.write32(0x1F80_10F0, 1 << 11).unwrap();
        sys.bus.write32(0x1F80_10A0, 0x0001_0000).unwrap();
        sys.bus.write32(0x1F80_10A4, 1).unwrap();
        sys.bus.write32(0x1F80_10A8, 0x1100_0000).unwrap();
        let ram_word = sys.bus.read32(0x8001_0000).unwrap().0;
        assert_eq!(ram_word, 0x001F_001F);

        // Verify live F2 toggle (wgpu -> sw) preserves triangle in SoftwareGpu VRAM!
        sys.bus.gpu.set_hardware_enabled(false);
        assert_eq!(sys.bus.gpu.sw.vram()[4 * VRAM_WIDTH + 4], 0x001F);
    }

    #[test]
    fn gpu_mask_bit_and_semi_transparency_parity() {
        let Ok(mut gpu) = WgpuGpu::new_headless(WgpuConfig {
            scale: 1,
            true_color: false,
            bilinear: false,
            hardware_enabled: true,
        }) else {
            return;
        };
        let mut sw = SoftwareGpu::new();

        let cmds: &[u32] = &[
            0xE300_0000,
            0xE407_FFFF,
            0xE500_0000,
            // Force mask bit = 1, draw 8x8 rect at (0,0) with R=0x40 (R5=8)
            0xE600_0001,
            0x6000_0040,
            0x0000_0000,
            (8 << 16) | 8,
            // Check mask bit = 1, draw 16x8 green rect overlapping (0..8, 0..8) -> only (8..16) changes!
            0xE600_0002,
            0x6000_F800,
            0x0000_0000,
            (8 << 16) | 16,
            // Clear check mask, semi_mode = 1 (additive B+F), draw semi-trans blue rect at (8..16, 0..8)
            0xE600_0000,
            0xE100_0020,
            0x6280_0000,
            8,
            (8 << 16) | 8,
        ];
        for &w in cmds {
            gpu.write_gp0(w);
            sw.write_gp0(w);
        }
        gpu.sync_all_vram_to_cpu();
        assert_eq!(
            gpu.sw.vram()[2 * VRAM_WIDTH + 2],
            sw.vram()[2 * VRAM_WIDTH + 2]
        );
        assert_eq!(
            gpu.sw.vram()[2 * VRAM_WIDTH + 10],
            sw.vram()[2 * VRAM_WIDTH + 10]
        );
    }
}
