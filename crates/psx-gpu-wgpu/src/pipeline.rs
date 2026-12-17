//! Pre-compiled `wgpu` render and compute pipelines for `psx-gpu-wgpu` (0 ms in-game stutter).

use bytemuck::{Pod, Zeroable};

pub const FLAG_TEXTURED: u32 = 1 << 0;
pub const FLAG_RAW_TEX: u32 = 1 << 1;
pub const FLAG_SEMI_TRANS: u32 = 1 << 2;
pub const FLAG_DITHER: u32 = 1 << 3;
pub const FLAG_FORCE_MASK: u32 = 1 << 4;
pub const FLAG_TRUE_COLOR: u32 = 1 << 10;
pub const FLAG_BILINEAR: u32 = 1 << 11;

/// 48-byte interleaved vertex consumed by `psx_uber.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuVertex {
    pub pos: [f32; 2],
    pub clip_w: f32,
    pub tex_win: u32,
    pub color: [f32; 3],
    pub flags: u32,
    pub uv: [f32; 2],
    pub tex_info: u32,
    pub _pad: u32,
}

const _: () = assert!(core::mem::size_of::<GpuVertex>() == 48);

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DrawUniforms {
    pub pass_filter: u32,
    pub scale: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// 32-byte compute parameter block stored at 256-byte aligned dynamic uniform offsets.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct OpParams {
    pub p0: u32,
    pub p1: u32,
    pub p2: u32,
    pub p3: u32,
    pub p4: u32,
    pub p5: u32,
    pub p6: u32,
    pub p7: u32,
}

/// Required dynamic uniform alignment (`256` bytes satisfies core WebGPU `minUniformBufferOffsetAlignment`).
pub const UNIFORM_STRIDE: u32 = 256;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum BlendMode {
    Opaque = 0,
    Semi0 = 1, // 0.5*B + 0.5*F
    Semi1 = 2, // 1.0*B + 1.0*F
    Semi2 = 3, // 1.0*B - 1.0*F
    Semi3 = 4, // 1.0*B + 0.25*F
}

impl BlendMode {
    pub const COUNT: usize = 5;

    #[inline(always)]
    pub const fn from_semi(semi_mode: u8) -> Self {
        match semi_mode & 3 {
            0 => Self::Semi0,
            1 => Self::Semi1,
            2 => Self::Semi2,
            _ => Self::Semi3,
        }
    }

    #[inline(always)]
    pub const fn blend_state(self) -> wgpu::BlendState {
        let color = match self {
            Self::Opaque => wgpu::BlendComponent::REPLACE,
            Self::Semi0 => wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Constant,
                dst_factor: wgpu::BlendFactor::Constant,
                operation: wgpu::BlendOperation::Add,
            },
            Self::Semi1 => wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            Self::Semi2 => wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::ReverseSubtract,
            },
            Self::Semi3 => wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Constant,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        // PS1 mask bit (stored in alpha) is never blended — always written as `force_mask || texel_mask`.
        wgpu::BlendState {
            color,
            alpha: wgpu::BlendComponent::REPLACE,
        }
    }

    #[inline(always)]
    pub const fn constant_color(self) -> Option<wgpu::Color> {
        match self {
            Self::Semi0 => Some(wgpu::Color {
                r: 0.5,
                g: 0.5,
                b: 0.5,
                a: 1.0,
            }),
            Self::Semi3 => Some(wgpu::Color {
                r: 0.25,
                g: 0.25,
                b: 0.25,
                a: 1.0,
            }),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum StencilMode {
    /// Ignore existing mask bit, write stencil `0`.
    AlwaysZero = 0,
    /// Ignore existing mask bit, write stencil `1` (ref = 1).
    AlwaysSet = 1,
    /// Pass only when existing mask bit == 0, keep `0` (ref = 0).
    CheckKeepZero = 2,
    /// Pass only when existing mask bit == 0 (`ref(1) > stencil(0)`), replace with `1` (ref = 1).
    CheckAndSet = 3,
}

impl StencilMode {
    pub const COUNT: usize = 4;

    #[inline(always)]
    pub const fn new(check_mask: bool, write_one: bool) -> Self {
        match (check_mask, write_one) {
            (false, false) => Self::AlwaysZero,
            (false, true) => Self::AlwaysSet,
            (true, false) => Self::CheckKeepZero,
            (true, true) => Self::CheckAndSet,
        }
    }

    #[inline(always)]
    pub const fn reference(self) -> u32 {
        match self {
            Self::AlwaysZero | Self::CheckKeepZero => 0,
            Self::AlwaysSet | Self::CheckAndSet => 1,
        }
    }

    #[inline(always)]
    const fn face_state(self) -> wgpu::StencilFaceState {
        let (compare, pass_op) = match self {
            Self::AlwaysZero => (wgpu::CompareFunction::Always, wgpu::StencilOperation::Zero),
            Self::AlwaysSet => (
                wgpu::CompareFunction::Always,
                wgpu::StencilOperation::Replace,
            ),
            Self::CheckKeepZero => (wgpu::CompareFunction::Equal, wgpu::StencilOperation::Zero),
            Self::CheckAndSet => (
                wgpu::CompareFunction::Greater,
                wgpu::StencilOperation::Replace,
            ),
        };
        wgpu::StencilFaceState {
            compare,
            fail_op: wgpu::StencilOperation::Keep,
            depth_fail_op: wgpu::StencilOperation::Keep,
            pass_op,
        }
    }
}

/// Complete set of startup-compiled pipelines and bind group layouts.
pub struct Pipelines {
    pub draw_bgl: wgpu::BindGroupLayout,
    pub mask_sync_bgl: wgpu::BindGroupLayout,
    pub fill_upload_bgl: wgpu::BindGroupLayout,
    pub blit_bgl: wgpu::BindGroupLayout,
    pub downsample_bgl: wgpu::BindGroupLayout,
    pub scanout_bgl: wgpu::BindGroupLayout,

    /// `[blend_mode][stencil_mode]` pre-compiled uber-shader render pipelines.
    pub draw: [[wgpu::RenderPipeline; StencilMode::COUNT]; BlendMode::COUNT],
    pub sync_mask_clear: wgpu::RenderPipeline,
    pub sync_mask_set: wgpu::RenderPipeline,

    pub cs_fill_rect: wgpu::ComputePipeline,
    pub cs_upload_rect: wgpu::ComputePipeline,
    pub cs_blit_copy: wgpu::ComputePipeline,
    pub cs_blit_apply: wgpu::ComputePipeline,
    pub cs_downsample_rect: wgpu::ComputePipeline,
    pub cs_pack_readback: wgpu::ComputePipeline,
    pub cs_scanout: wgpu::ComputePipeline,
}

fn dyn_uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_buf_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    read_only: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_2d_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex_w_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba8Unorm,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

impl Pipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let uber_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("psx-uber-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/psx_uber.wgsl").into()),
        });
        let ops_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("psx-vram-ops-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/vram_ops.wgsl").into()),
        });

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("psx-draw-bgl"),
            entries: &[
                storage_buf_entry(0, wgpu::ShaderStages::FRAGMENT, true),
                dyn_uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-draw-pl"),
            bind_group_layouts: &[&draw_bgl],
            push_constant_ranges: &[],
        });

        const VERT_ATTRS: [wgpu::VertexAttribute; 8] = wgpu::vertex_attr_array![
            0 => Float32x2,
            1 => Float32,
            2 => Uint32,
            3 => Float32x3,
            4 => Uint32,
            5 => Float32x2,
            6 => Uint32,
            7 => Uint32,
        ];
        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERT_ATTRS,
        };

        let blends = [
            BlendMode::Opaque,
            BlendMode::Semi0,
            BlendMode::Semi1,
            BlendMode::Semi2,
            BlendMode::Semi3,
        ];
        let stencils = [
            StencilMode::AlwaysZero,
            StencilMode::AlwaysSet,
            StencilMode::CheckKeepZero,
            StencilMode::CheckAndSet,
        ];

        let draw = blends.map(|bm| {
            stencils.map(|sm| {
                let face = sm.face_state();
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("psx-uber-pipeline"),
                    layout: Some(&draw_layout),
                    vertex: wgpu::VertexState {
                        module: &uber_shader,
                        entry_point: Some("vs_main"),
                        buffers: std::slice::from_ref(&vbuf_layout),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &uber_shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: Some(bm.blend_state()),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: wgpu::TextureFormat::Depth24PlusStencil8,
                        depth_write_enabled: false,
                        depth_compare: wgpu::CompareFunction::Always,
                        stencil: wgpu::StencilState {
                            front: face,
                            back: face,
                            read_mask: 1,
                            write_mask: 1,
                        },
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            })
        });

        let mask_sync_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("psx-mask-sync-bgl"),
            entries: &[tex_2d_entry(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let mask_clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-mask-clear-pl"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let mask_set_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-mask-set-pl"),
            bind_group_layouts: &[&mask_sync_bgl],
            push_constant_ranges: &[],
        });

        let make_mask_pipe = |label, layout, fs_entry, sm: StencilMode| {
            let face = sm.face_state();
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: &uber_shader,
                    entry_point: Some("vs_fullscreen"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &uber_shader,
                    entry_point: Some(fs_entry),
                    targets: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth24PlusStencil8,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState {
                        front: face,
                        back: face,
                        read_mask: 1,
                        write_mask: 1,
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let sync_mask_clear = make_mask_pipe(
            "psx-mask-clear",
            &mask_clear_layout,
            "fs_sync_mask_clear",
            StencilMode::AlwaysZero,
        );
        let sync_mask_set = make_mask_pipe(
            "psx-mask-set",
            &mask_set_layout,
            "fs_sync_mask_set",
            StencilMode::AlwaysSet,
        );

        let fill_upload_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("psx-fill-upload-bgl"),
            entries: &[
                dyn_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_buf_entry(1, wgpu::ShaderStages::COMPUTE, false),
                storage_tex_w_entry(2),
                storage_buf_entry(3, wgpu::ShaderStages::COMPUTE, true),
            ],
        });
        let fill_upload_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-fill-upload-pl"),
            bind_group_layouts: &[&fill_upload_bgl],
            push_constant_ranges: &[],
        });

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("psx-blit-bgl"),
            entries: &[
                dyn_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_2d_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_tex_w_entry(2),
            ],
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-blit-pl"),
            bind_group_layouts: &[&blit_bgl],
            push_constant_ranges: &[],
        });

        let downsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("psx-downsample-bgl"),
            entries: &[
                dyn_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_2d_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_buf_entry(2, wgpu::ShaderStages::COMPUTE, false),
                storage_buf_entry(3, wgpu::ShaderStages::COMPUTE, false),
            ],
        });
        let downsample_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-downsample-pl"),
            bind_group_layouts: &[&downsample_bgl],
            push_constant_ranges: &[],
        });

        let scanout_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("psx-scanout-bgl"),
            entries: &[
                dyn_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                tex_2d_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_buf_entry(2, wgpu::ShaderStages::COMPUTE, true),
                storage_tex_w_entry(3),
            ],
        });
        let scanout_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-scanout-pl"),
            bind_group_layouts: &[&scanout_bgl],
            push_constant_ranges: &[],
        });

        let make_cs = |label, layout, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: &ops_shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Self {
            draw_bgl,
            mask_sync_bgl,
            fill_upload_bgl,
            blit_bgl,
            downsample_bgl,
            scanout_bgl,
            draw,
            sync_mask_clear,
            sync_mask_set,
            cs_fill_rect: make_cs("cs-fill-rect", &fill_upload_pl, "cs_fill_rect"),
            cs_upload_rect: make_cs("cs-upload-rect", &fill_upload_pl, "cs_upload_rect"),
            cs_blit_copy: make_cs("cs-blit-copy", &blit_pl, "cs_blit_copy"),
            cs_blit_apply: make_cs("cs-blit-apply", &blit_pl, "cs_blit_apply"),
            cs_downsample_rect: make_cs("cs-downsample-rect", &downsample_pl, "cs_downsample_rect"),
            cs_pack_readback: make_cs("cs-pack-readback", &downsample_pl, "cs_pack_readback"),
            cs_scanout: make_cs("cs-scanout", &scanout_pl, "cs_scanout"),
        }
    }
}
