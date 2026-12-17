//! Pre-allocated scaled VRAM resources (`1024*scale x 512*scale`), 16x8 (`64x64`) tile dirty-rect
//! tracking, dynamic uniform/vertex staging pools, and compute-assisted VRAM readback.

use crate::pipeline::{DrawUniforms, GpuVertex, OpParams, Pipelines, UNIFORM_STRIDE};
use psx_core::{VRAM_HEIGHT, VRAM_PIXELS, VRAM_WIDTH, VramRect};
use std::num::NonZeroU64;

/// Maximum compute `OpParams` dispatches packed into a single submitted command encoder.
pub const MAX_OP_SLOTS: usize = 4_096;
/// Initial vertex buffer capacity (`65,536` vertices = `3 MB`).
const INITIAL_VERTEX_CAP: usize = 65_536;
/// Initial CPU->VRAM upload buffer capacity (`524,288` halfwords = full 1 MB VRAM = `2 MB` u32s).
const INITIAL_UPLOAD_CAP: usize = VRAM_PIXELS;

/// `1024x512` VRAM partitioned into `16 x 8 = 128` tiles of `64x64` native pixels.
pub const TILE_SIZE: u16 = 64;
pub const TILES_X: u16 = 16;
pub const TILES_Y: u16 = 8;

/// Computes the 128-bit wrapped `64x64` tile mask covering `rect` on the `1024x512` VRAM torus.
#[inline]
#[must_use]
pub fn rect_tile_mask(rect: VramRect) -> u128 {
    if rect.is_empty() {
        return 0;
    }
    let tx0 = (rect.x & 1023) / TILE_SIZE;
    let ty0 = (rect.y & 511) / TILE_SIZE;
    let tx_end = ((rect.x & 1023) + rect.w.min(1024) - 1) / TILE_SIZE;
    let ty_end = ((rect.y & 511) + rect.h.min(512) - 1) / TILE_SIZE;
    let mut x_bits = 0u128;
    for tx in tx0..=tx_end {
        x_bits |= 1u128 << (tx & (TILES_X - 1));
    }
    let mut mask = 0u128;
    for ty in ty0..=ty_end {
        mask |= x_bits << ((ty & (TILES_Y - 1)) * TILES_X);
    }
    mask
}

/// Returns the native `1024x512` rectangle for tile index `0..128`.
#[inline]
#[must_use]
pub const fn tile_rect(tile_idx: u32) -> VramRect {
    VramRect {
        x: ((tile_idx & 15) as u16) * TILE_SIZE,
        y: ((tile_idx >> 4) as u16) * TILE_SIZE,
        w: TILE_SIZE,
        h: TILE_SIZE,
    }
}

/// Computes the 128-bit tile mask of a PS1 texture page (`4bpp`/`8bpp`/`15bpp`).
#[inline]
#[must_use]
pub fn texpage_tile_mask(tp_x: usize, tp_y: usize, depth_bits: u8) -> u128 {
    let w = match depth_bits & 3 {
        0 => 64,
        1 => 128,
        _ => 256,
    };
    rect_tile_mask(VramRect {
        x: tp_x as u16,
        y: tp_y as u16,
        w,
        h: 256,
    })
}

/// Computes the 128-bit tile mask of a PS1 CLUT (`16` entries for 4bpp, `256` for 8bpp).
#[inline]
#[must_use]
pub fn clut_tile_mask(clut_x: u16, clut_y: u16, depth_bits: u8) -> u128 {
    let w = match depth_bits & 3 {
        0 => 16,
        1 => 256,
        _ => return 0,
    };
    rect_tile_mask(VramRect {
        x: clut_x,
        y: clut_y,
        w,
        h: 1,
    })
}

/// Computes the 128-bit tile mask strictly **inside** `rect` (tiles fully covered by `rect`).
#[must_use]
pub fn fully_covered_tile_mask(rect: VramRect) -> u128 {
    if rect.w < TILE_SIZE || rect.h < TILE_SIZE {
        return 0;
    }
    if rect.w >= 1024 && rect.h >= 512 {
        return u128::MAX;
    }
    let rx0 = rect.x & 1023;
    let ry0 = rect.y & 511;
    let mut mask = 0u128;
    for ty in 0..u32::from(TILES_Y) {
        for tx in 0..u32::from(TILES_X) {
            let x = (tx as u16) * TILE_SIZE;
            let y = (ty as u16) * TILE_SIZE;
            let dx = x.wrapping_sub(rx0) & 1023;
            let dy = y.wrapping_sub(ry0) & 511;
            if dx + TILE_SIZE <= rect.w && dy + TILE_SIZE <= rect.h {
                mask |= 1u128 << (ty * u32::from(TILES_X) + tx);
            }
        }
    }
    mask
}

/// GPU-resident scaled VRAM, 1x shadow buffer, reusable staging buffers, and dirty tile masks.
pub struct GpuVram {
    pub scale: u32,
    pub vram_color: wgpu::Texture,
    pub vram_color_view: wgpu::TextureView,
    pub vram_copy: wgpu::Texture,
    pub vram_copy_view: wgpu::TextureView,
    pub vram_ds: wgpu::Texture,
    pub vram_ds_view: wgpu::TextureView,

    /// Exact 1x `1024x512` PS1 VRAM (`524,288` `u32`s, 1 halfword per `u32`, `2 MB`).
    pub vram_raw: wgpu::Buffer,
    /// Dynamic uniform buffer (`3 * 256` bytes) holding `DrawUniforms` for `pass_filter = 0, 1, 2`.
    pub draw_uniform_buf: wgpu::Buffer,
    /// Dynamic uniform buffer (`MAX_OP_SLOTS * 256` bytes) holding compute `OpParams`.
    pub op_uniform_buf: wgpu::Buffer,
    pub op_cpu_staging: Vec<u8>,
    pub op_count: usize,

    pub vertex_buf: wgpu::Buffer,
    pub vertex_cap: usize,

    pub upload_buf: wgpu::Buffer,
    pub upload_cap: usize,

    /// GPU destination buffer for `cs_pack_readback` (`2 MB` max).
    pub readback_gpu_buf: wgpu::Buffer,
    /// Reusable `MAP_READ` staging buffer for `GP0(C0h)` readbacks (`2 MB` max).
    pub readback_staging_buf: wgpu::Buffer,

    pub scanout_tex: wgpu::Texture,
    pub scanout_view: wgpu::TextureView,
    pub scanout_w: u32,
    pub scanout_h: u32,
    pub scanout_bg: wgpu::BindGroup,

    /// Reusable `MAP_READ` staging buffer for headless PNG/RGBA8 dumps (allocated on demand).
    pub img_readback_buf: Option<wgpu::Buffer>,
    pub img_readback_cap: u64,

    pub draw_bg: wgpu::BindGroup,
    pub mask_sync_bg: wgpu::BindGroup,
    pub fill_upload_bg: wgpu::BindGroup,
    pub blit_to_copy_bg: wgpu::BindGroup,
    pub blit_from_copy_bg: wgpu::BindGroup,
    pub downsample_bg: wgpu::BindGroup,

    /// Tiles written on `vram_color` by GPU draws/blits and not yet downsampled to `vram_raw`.
    pub raw_dirty_tiles: u128,
    /// Tiles modified on GPU (either `vram_color` or `vram_raw`) relative to CPU `sw.vram`.
    pub gpu_dirty_for_cpu: u128,
    /// Tiles whose `vram_color.a` differs from `vram_ds` stencil bit 0.
    pub stencil_dirty_tiles: u128,
}

impl GpuVram {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, pipes: &Pipelines, scale: u32) -> Self {
        let max_dim = device.limits().max_texture_dimension_2d;
        let max_scale = (max_dim / (VRAM_WIDTH as u32)).clamp(1, 16);
        let scale = scale.clamp(1, max_scale);
        let scaled_w = (VRAM_WIDTH as u32) * scale;
        let scaled_h = (VRAM_HEIGHT as u32) * scale;

        let make_vram_tex = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: scaled_w,
                    height: scaled_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let vram_color = make_vram_tex("psx-vram-color");
        let vram_color_view = vram_color.create_view(&wgpu::TextureViewDescriptor::default());
        let vram_copy = make_vram_tex("psx-vram-copy");
        let vram_copy_view = vram_copy.create_view(&wgpu::TextureViewDescriptor::default());

        let vram_ds = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("psx-vram-depth-stencil"),
            size: wgpu::Extent3d {
                width: scaled_w,
                height: scaled_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24PlusStencil8,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let vram_ds_view = vram_ds.create_view(&wgpu::TextureViewDescriptor::default());

        let raw_bytes = (VRAM_PIXELS * 4) as u64;
        let vram_raw = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-vram-raw-u32"),
            size: raw_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let draw_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-draw-uniforms"),
            size: u64::from(UNIFORM_STRIDE) * 3,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for pf in 0..3u32 {
            let u = DrawUniforms {
                pass_filter: pf,
                scale,
                _pad0: 0,
                _pad1: 0,
            };
            queue.write_buffer(
                &draw_uniform_buf,
                u64::from(pf * UNIFORM_STRIDE),
                bytemuck::bytes_of(&u),
            );
        }

        let op_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-op-uniforms"),
            size: (MAX_OP_SLOTS as u64) * u64::from(UNIFORM_STRIDE),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-vertex-buf"),
            size: (INITIAL_VERTEX_CAP * core::mem::size_of::<GpuVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let upload_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-upload-buf"),
            size: (INITIAL_UPLOAD_CAP * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let readback_gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-readback-gpu"),
            size: raw_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-readback-staging"),
            size: raw_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-draw-bg"),
            layout: &pipes.draw_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: vram_raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &draw_uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<DrawUniforms>() as u64),
                    }),
                },
            ],
        });

        let mask_sync_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-mask-sync-bg"),
            layout: &pipes.mask_sync_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&vram_color_view),
            }],
        });

        fn op_binding(buf: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buf,
                offset: 0,
                size: NonZeroU64::new(core::mem::size_of::<OpParams>() as u64),
            })
        }

        let fill_upload_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-fill-upload-bg"),
            layout: &pipes.fill_upload_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: op_binding(&op_uniform_buf),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: vram_raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&vram_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: upload_buf.as_entire_binding(),
                },
            ],
        });

        let blit_to_copy_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-blit-to-copy-bg"),
            layout: &pipes.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: op_binding(&op_uniform_buf),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&vram_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&vram_copy_view),
                },
            ],
        });

        let blit_from_copy_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-blit-from-copy-bg"),
            layout: &pipes.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: op_binding(&op_uniform_buf),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&vram_copy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&vram_color_view),
                },
            ],
        });

        let downsample_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-downsample-bg"),
            layout: &pipes.downsample_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: op_binding(&op_uniform_buf),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&vram_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vram_raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: readback_gpu_buf.as_entire_binding(),
                },
            ],
        });

        let init_sw = 320 * scale;
        let init_sh = 240 * scale;
        let (scanout_tex, scanout_view, scanout_bg) = Self::create_scanout(
            device,
            pipes,
            &op_uniform_buf,
            &vram_color_view,
            &vram_raw,
            init_sw,
            init_sh,
        );

        Self {
            scale,
            vram_color,
            vram_color_view,
            vram_copy,
            vram_copy_view,
            vram_ds,
            vram_ds_view,
            vram_raw,
            draw_uniform_buf,
            op_uniform_buf,
            op_cpu_staging: vec![0u8; MAX_OP_SLOTS * (UNIFORM_STRIDE as usize)],
            op_count: 0,
            vertex_buf,
            vertex_cap: INITIAL_VERTEX_CAP,
            upload_buf,
            upload_cap: INITIAL_UPLOAD_CAP,
            readback_gpu_buf,
            readback_staging_buf,
            scanout_tex,
            scanout_view,
            scanout_w: init_sw,
            scanout_h: init_sh,
            scanout_bg,
            img_readback_buf: None,
            img_readback_cap: 0,
            draw_bg,
            mask_sync_bg,
            fill_upload_bg,
            blit_to_copy_bg,
            blit_from_copy_bg,
            downsample_bg,
            raw_dirty_tiles: 0,
            gpu_dirty_for_cpu: 0,
            stencil_dirty_tiles: 0,
        }
    }

    fn create_scanout(
        device: &wgpu::Device,
        pipes: &Pipelines,
        op_uniform_buf: &wgpu::Buffer,
        vram_color_view: &wgpu::TextureView,
        vram_raw: &wgpu::Buffer,
        w: u32,
        h: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("psx-hw-scanout"),
            size: wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-scanout-bg"),
            layout: &pipes.scanout_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: op_uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<OpParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(vram_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vram_raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        (tex, view, bg)
    }

    pub fn ensure_scanout_size(
        &mut self,
        device: &wgpu::Device,
        pipes: &Pipelines,
        w: u32,
        h: u32,
    ) {
        let w = w.max(1);
        let h = h.max(1);
        if self.scanout_w == w && self.scanout_h == h {
            return;
        }
        let (tex, view, bg) = Self::create_scanout(
            device,
            pipes,
            &self.op_uniform_buf,
            &self.vram_color_view,
            &self.vram_raw,
            w,
            h,
        );
        self.scanout_tex = tex;
        self.scanout_view = view;
        self.scanout_bg = bg;
        self.scanout_w = w;
        self.scanout_h = h;
    }

    pub fn push_op(&mut self, params: OpParams) -> Option<u32> {
        if self.op_count >= MAX_OP_SLOTS {
            return None;
        }
        let slot = self.op_count;
        let off = slot * (UNIFORM_STRIDE as usize);
        let bytes = bytemuck::bytes_of(&params);
        self.op_cpu_staging[off..off + bytes.len()].copy_from_slice(bytes);
        self.op_count += 1;
        Some((slot as u32) * UNIFORM_STRIDE)
    }

    pub fn upload_op_uniforms(&self, queue: &wgpu::Queue) {
        if self.op_count == 0 {
            return;
        }
        let bytes = self.op_count * (UNIFORM_STRIDE as usize);
        queue.write_buffer(&self.op_uniform_buf, 0, &self.op_cpu_staging[..bytes]);
    }

    pub fn ensure_vertex_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.vertex_cap {
            return;
        }
        let new_cap = needed.next_power_of_two().min(1_048_576);
        self.vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-vertex-buf"),
            size: (new_cap * core::mem::size_of::<GpuVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.vertex_cap = new_cap;
    }

    pub fn ensure_upload_capacity(
        &mut self,
        device: &wgpu::Device,
        pipes: &Pipelines,
        needed: usize,
    ) {
        if needed <= self.upload_cap {
            return;
        }
        let new_cap = needed.next_power_of_two().min(8 * 1024 * 1024);
        self.upload_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-upload-buf"),
            size: (new_cap * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.upload_cap = new_cap;
        self.fill_upload_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-fill-upload-bg"),
            layout: &pipes.fill_upload_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.op_uniform_buf,
                        offset: 0,
                        size: NonZeroU64::new(core::mem::size_of::<OpParams>() as u64),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.vram_raw.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.vram_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.upload_buf.as_entire_binding(),
                },
            ],
        });
    }

    pub fn ensure_img_readback(&mut self, device: &wgpu::Device, bytes: u64) -> &wgpu::Buffer {
        if self.img_readback_cap < bytes || self.img_readback_buf.is_none() {
            let cap = bytes.next_power_of_two().max(4096);
            self.img_readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("psx-img-readback-staging"),
                size: cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.img_readback_cap = cap;
        }
        self.img_readback_buf.as_ref().unwrap()
    }
}
