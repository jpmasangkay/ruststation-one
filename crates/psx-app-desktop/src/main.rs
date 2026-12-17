#![forbid(unsafe_code)]

mod audio;

use audio::AudioOutput;
use bytemuck::{Pod, Zeroable};
use psx_core::{
    CpuMode, DisplayDepth, DisplayInfo, DisplayStandard, MEMCARD_BYTES, PadState, PsxExe, System,
    TtySink, pad_buttons,
};
use psx_disc::{DiscSet, open_disc_set_async};
use psx_gpu_wgpu::{WgpuConfig, WgpuGpu};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::iter::Peekable;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Bounded ring buffer length for live title-bar `mean ms` and `P99 ms` metrics.
const FRAME_TIME_RING_LEN: usize = 120;

/// WGSL shader displaying the PS1 framebuffer centered at accurate 4:3 DAR with black bars.
const PRESENT_WGSL: &str = r#"
struct Uniforms {
    scale_x: f32,
    scale_y: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var psx_tex: texture_2d<f32>;
@group(0) @binding(1) var psx_sampler: sampler;
@group(0) @binding(2) var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    let x = f32(i32(idx & 1u) * 4 - 1);
    let y = f32(i32((idx >> 1u) & 1u) * 4 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    let nx = x * u.scale_x;
    let ny = -y * u.scale_y;
    out.uv = vec2<f32>(nx * 0.5 + 0.5, ny * 0.5 + 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.uv.x < 0.0 || in.uv.x > 1.0 || in.uv.y < 0.0 || in.uv.y > 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return textureSample(psx_tex, psx_sampler, in.uv);
}
"#;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct AspectUniforms {
    scale_x: f32,
    scale_y: f32,
    _pad0: f32,
    _pad1: f32,
}

impl AspectUniforms {
    fn for_window_4_3(win_w: u32, win_h: u32) -> Self {
        let w = win_w.max(1) as f32;
        let h = win_h.max(1) as f32;
        let win_aspect = w / h;
        let target_aspect = 4.0f32 / 3.0f32;
        if win_aspect > target_aspect {
            Self {
                scale_x: win_aspect / target_aspect,
                scale_y: 1.0,
                _pad0: 0.0,
                _pad1: 0.0,
            }
        } else {
            Self {
                scale_x: 1.0,
                scale_y: target_aspect / win_aspect,
                _pad0: 0.0,
                _pad1: 0.0,
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RendererKind {
    Sw,
    Wgpu,
}

fn parse_optional_bool<I: Iterator<Item = String>>(args: &mut Peekable<I>) -> bool {
    if let Some(next) = args.peek() {
        if next.eq_ignore_ascii_case("on") || next.eq_ignore_ascii_case("true") || next == "1" {
            let _ = args.next();
            return true;
        }
        if next.eq_ignore_ascii_case("off") || next.eq_ignore_ascii_case("false") || next == "0" {
            let _ = args.next();
            return false;
        }
    }
    true
}

struct AppConfig {
    bios_path: PathBuf,
    exe_path: Option<PathBuf>,
    disc_path: Option<PathBuf>,
    memcard_path: Option<PathBuf>,
    exe_args: Vec<String>,
    cpu_mode: CpuMode,
    renderer: RendererKind,
    scale: u32,
    pgxp: bool,
    true_color: bool,
    bilinear: bool,
    overclock_pct: Option<u16>,
    cd_speedup: u8,
    show_tty: bool,
}

impl AppConfig {
    fn parse_args() -> Result<Self, String> {
        let mut bios_path = None;
        let mut exe_path = None;
        let mut disc_path = None;
        let mut memcard_path = None;
        let mut exe_args = Vec::new();
        let mut cpu_mode = CpuMode::default_native();
        let mut renderer = RendererKind::Wgpu;
        let mut scale = 4u32;
        let mut pgxp = false;
        let mut true_color = false;
        let mut bilinear = false;
        let mut overclock_pct = None;
        let mut cd_speedup = 1u8;
        let mut show_tty = false;

        let mut args = env::args().skip(1).peekable();
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--bios" => {
                    let val = args.next().ok_or("--bios requires a file path")?;
                    bios_path = Some(PathBuf::from(val));
                }
                "--exe" => {
                    let val = args.next().ok_or("--exe requires a file path")?;
                    exe_path = Some(PathBuf::from(val));
                }
                "--disc" => {
                    let val = args.next().ok_or("--disc requires a disc image path")?;
                    disc_path = Some(PathBuf::from(val));
                }
                "--memcard" => {
                    let val = args.next().ok_or("--memcard requires a .mcd/.mcr path")?;
                    memcard_path = Some(PathBuf::from(val));
                }
                "--exe-arg" => {
                    let val = args.next().ok_or("--exe-arg requires an argument string")?;
                    exe_args.push(val);
                }
                "--cpu-mode" => {
                    let val = args
                        .next()
                        .ok_or("--cpu-mode requires `interp`, `cached`, or `jit`")?;
                    cpu_mode = match val.to_ascii_lowercase().as_str() {
                        "interp" | "interpreter" => CpuMode::Interpreter,
                        "cached" | "block" => CpuMode::Cached,
                        "jit" => CpuMode::Jit,
                        other => {
                            return Err(format!(
                                "invalid --cpu-mode `{other}` (expected interp, cached, or jit)"
                            ));
                        }
                    };
                }
                "--renderer" => {
                    let val = args.next().ok_or("--renderer requires `sw` or `wgpu`")?;
                    renderer = match val.to_ascii_lowercase().as_str() {
                        "sw" | "software" => RendererKind::Sw,
                        "wgpu" | "hw" | "hardware" => RendererKind::Wgpu,
                        other => {
                            return Err(format!(
                                "invalid --renderer `{other}` (expected sw or wgpu)"
                            ));
                        }
                    };
                }
                "--scale" => {
                    let val = args.next().ok_or("--scale requires an integer (1..=8)")?;
                    let n = val
                        .parse::<u32>()
                        .map_err(|_| format!("invalid --scale value: {val}"))?;
                    if !(1..=8).contains(&n) {
                        return Err("--scale must be in 1..=8".to_string());
                    }
                    scale = n;
                }
                "--pgxp" => pgxp = parse_optional_bool(&mut args),
                "--no-pgxp" => pgxp = false,
                "--pgxp=on" | "--pgxp=true" => pgxp = true,
                "--pgxp=off" | "--pgxp=false" => pgxp = false,
                "--true-color" => true_color = parse_optional_bool(&mut args),
                "--no-true-color" => true_color = false,
                "--true-color=on" | "--true-color=true" => true_color = true,
                "--true-color=off" | "--true-color=false" => true_color = false,
                "--bilinear" => bilinear = parse_optional_bool(&mut args),
                "--no-bilinear" => bilinear = false,
                "--overclock" => {
                    let val = args
                        .next()
                        .ok_or("--overclock requires a percentage (100..=500)")?;
                    let n = val
                        .parse::<u16>()
                        .map_err(|_| format!("invalid --overclock value: {val}"))?;
                    if !(100..=500).contains(&n) {
                        return Err("--overclock must be in 100..=500".to_string());
                    }
                    overclock_pct = Some(n);
                }
                "--cd-speedup" => {
                    let val = args
                        .next()
                        .ok_or("--cd-speedup requires a multiplier (1..=10)")?;
                    let n = val
                        .parse::<u8>()
                        .map_err(|_| format!("invalid --cd-speedup value: {val}"))?;
                    if !(1..=10).contains(&n) {
                        return Err("--cd-speedup must be in 1..=10".to_string());
                    }
                    cd_speedup = n;
                }
                "--tty" => show_tty = true,
                "--help" | "-h" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown flag: {other}")),
            }
        }

        let bios_path = bios_path.ok_or_else(|| {
            "missing required `--bios <path>` (e.g. `--bios local/bios/openbios.bin`)".to_string()
        })?;
        Ok(Self {
            bios_path,
            exe_path,
            disc_path,
            memcard_path,
            exe_args,
            cpu_mode,
            renderer,
            scale,
            pgxp,
            true_color,
            bilinear,
            overclock_pct,
            cd_speedup,
            show_tty,
        })
    }
}

fn print_usage() {
    println!(
        "psx-app-desktop — Thin winit + wgpu + cpal PlayStation 1 Desktop Shell\n\n\
         USAGE:\n  \
           psx-app-desktop --bios <path> [--disc <path>] [--exe <path>] [--memcard <path.mcd>] [OPTIONS]\n\n\
         OPTIONS:\n  \
           --cpu-mode <interp|cached|jit>  CPU tier (default: {})\n  \
           --renderer <sw|wgpu>            GPU renderer (default: wgpu)\n  \
           --scale <1..8>                  Internal wgpu resolution scale (default: 4)\n  \
           --pgxp [on|off]                 Enable PGXP subpixel & perspective-correct texturing\n  \
           --true-color [on|off]           Enable 24-bit true-color shading\n  \
           --bilinear [on|off]             Enable sprite-edge-safe bilinear texture filtering\n  \
           --overclock <100..500>          CPU clock scale in percent (SPU @ 44.1 kHz, VBlank fixed)\n  \
           --cd-speedup <1..10>            Data-only CD-ROM read speedup multiplier\n  \
           --tty                           Stream guest BIOS/DUART TTY output to stdout\n\n\
         CONTROLS:\n  \
           Arrow Keys : D-Pad\n  \
           Z / X      : Cross / Circle\n  \
           A / S      : Square / Triangle\n  \
           Q / W      : L1 / R1\n  \
           1 / 2      : L2 / R2\n  \
           Enter      : Start\n  \
           RightShift : Select\n  \
           F2         : Toggle Software vs. Hardware (wgpu) Renderer live\n  \
           F3         : Toggle PGXP live\n  \
           F5         : Quick Save State\n  \
           F7         : Quick Load State\n  \
           F8         : Undo Last Load State\n  \
           F9         : Cycle / Swap Disc (.m3u playlist, async prefetch)\n  \
           Escape     : Quit",
        CpuMode::default_native().label().to_ascii_lowercase()
    );
}

struct StdoutTtySink {
    enabled: bool,
}

impl TtySink for StdoutTtySink {
    fn on_tty_byte(&mut self, byte: u8) {
        if !self.enabled {
            return;
        }
        let mut out = io::stdout().lock();
        let _ = out.write_all(&[byte]);
        let _ = out.flush();
    }
}

struct WgpuPresenter {
    surface: wgpu::Surface<'static>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    surface_config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    nearest_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    fb_texture: wgpu::Texture,
    sw_bind_group: wgpu::BindGroup,
    hw_bind_group: Option<(wgpu::BindGroup, u32, u32, bool)>,
    tex_w: u32,
    tex_h: u32,
}

impl WgpuPresenter {
    fn new(window: Arc<Window>) -> Result<Self, String> {
        let size = window.inner_size();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window)
            .map_err(|e| format!("failed to create wgpu surface: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .map_err(|e| format!("failed to acquire wgpu adapter: {e}"))?;

        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d.min(16_384),
            ..wgpu::Limits::default()
        }
        .using_resolution(adapter_limits);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("psx-desktop-device"),
            required_limits,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to create wgpu device: {e}"))?;
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("psx-present-wgsl"),
            source: wgpu::ShaderSource::Wgsl(PRESENT_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("psx-present-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("psx-present-pipeline-layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("psx-present-pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("psx-nearest-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("psx-linear-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let init_uniforms =
            AspectUniforms::for_window_4_3(surface_config.width, surface_config.height);
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("psx-aspect-uniforms"),
            size: std::mem::size_of::<AspectUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&init_uniforms));

        let (fb_texture, sw_bind_group) = Self::create_fb_resources(
            &device,
            &bind_group_layout,
            &nearest_sampler,
            &uniform_buf,
            320,
            240,
        );

        Ok(Self {
            surface,
            device,
            queue,
            surface_config,
            pipeline,
            bind_group_layout,
            nearest_sampler,
            linear_sampler,
            uniform_buf,
            fb_texture,
            sw_bind_group,
            hw_bind_group: None,
            tex_w: 320,
            tex_h: 240,
        })
    }

    fn make_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        uniform_buf: &wgpu::Buffer,
        label: &str,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn create_fb_resources(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        uniform_buf: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("psx-vram-scanout"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group =
            Self::make_bind_group(device, layout, &view, sampler, uniform_buf, "psx-sw-bg");
        (texture, bind_group)
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        let u = AspectUniforms::for_window_4_3(width, height);
        self.queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
    }

    fn invalidate_hw_cache(&mut self) {
        self.hw_bind_group = None;
    }

    fn present_external_view(&mut self, view: &wgpu::TextureView, w: u32, h: u32, linear: bool) {
        let needs_rebuild = match &self.hw_bind_group {
            Some((_, cw, ch, cl)) => *cw != w || *ch != h || *cl != linear,
            None => true,
        };
        if needs_rebuild {
            let sampler = if linear {
                &self.linear_sampler
            } else {
                &self.nearest_sampler
            };
            let bg = Self::make_bind_group(
                &self.device,
                &self.bind_group_layout,
                view,
                sampler,
                &self.uniform_buf,
                "psx-hw-bg",
            );
            self.hw_bind_group = Some((bg, w, h, linear));
        }
        self.present_bound(true);
    }

    fn upload_and_present(&mut self, info: &DisplayInfo, rgba: &[u8]) {
        let w = info.width.max(1);
        let h = info.height.max(1);
        if w != self.tex_w || h != self.tex_h {
            let (tex, bg) = Self::create_fb_resources(
                &self.device,
                &self.bind_group_layout,
                &self.nearest_sampler,
                &self.uniform_buf,
                w,
                h,
            );
            self.fb_texture = tex;
            self.sw_bind_group = bg;
            self.tex_w = w;
            self.tex_h = h;
        }

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.fb_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba[..info.rgba8_byte_len()],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.present_bound(false);
    }

    fn present_bound(&mut self, use_hw: bool) {
        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            Err(_) => return,
        };
        let bg = if use_hw {
            let Some((bg, _, _, _)) = &self.hw_bind_group else {
                return;
            };
            bg
        } else {
            &self.sw_bind_group
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("psx-present-encoder"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("psx-present-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
    }
}

fn map_keycode_to_pad(code: KeyCode) -> Option<u16> {
    match code {
        KeyCode::ArrowUp => Some(pad_buttons::UP),
        KeyCode::ArrowDown => Some(pad_buttons::DOWN),
        KeyCode::ArrowLeft => Some(pad_buttons::LEFT),
        KeyCode::ArrowRight => Some(pad_buttons::RIGHT),
        KeyCode::KeyZ => Some(pad_buttons::CROSS),
        KeyCode::KeyX => Some(pad_buttons::CIRCLE),
        KeyCode::KeyA => Some(pad_buttons::SQUARE),
        KeyCode::KeyS => Some(pad_buttons::TRIANGLE),
        KeyCode::KeyQ => Some(pad_buttons::L1),
        KeyCode::KeyW => Some(pad_buttons::R1),
        KeyCode::Digit1 => Some(pad_buttons::L2),
        KeyCode::Digit2 => Some(pad_buttons::R2),
        KeyCode::Enter => Some(pad_buttons::START),
        KeyCode::ShiftRight => Some(pad_buttons::SELECT),
        _ => None,
    }
}

struct DesktopApp {
    sys: System<WgpuGpu>,
    tty: StdoutTtySink,
    pad: PadState,
    window: Option<Arc<Window>>,
    presenter: Option<WgpuPresenter>,
    audio: Option<AudioOutput>,
    audio_scratch: Vec<(i16, i16)>,
    disc_set: Option<DiscSet>,
    memcard_path: Option<PathBuf>,
    savestate_path: PathBuf,
    quick_state: Option<Vec<u8>>,
    undo_load_state: Option<Vec<u8>>,
    status_note: Option<(String, Instant)>,
    rgba_buf: Vec<u8>,
    last_info: DisplayInfo,
    next_frame_at: Instant,
    fps_window_start: Instant,
    fps_frames: u32,
    frame_times_ms: [f64; FRAME_TIME_RING_LEN],
    frame_time_idx: usize,
    frame_time_len: usize,
}

impl DesktopApp {
    fn new(
        sys: System<WgpuGpu>,
        show_tty: bool,
        audio: Option<AudioOutput>,
        disc_set: Option<DiscSet>,
        memcard_path: Option<PathBuf>,
        savestate_path: PathBuf,
    ) -> Self {
        let now = Instant::now();
        Self {
            sys,
            tty: StdoutTtySink { enabled: show_tty },
            pad: PadState::EMPTY,
            window: None,
            presenter: None,
            audio,
            audio_scratch: Vec::with_capacity(2_048),
            disc_set,
            memcard_path,
            savestate_path,
            quick_state: None,
            undo_load_state: None,
            status_note: None,
            rgba_buf: vec![0u8; 640 * 480 * 4],
            last_info: DisplayInfo::default(),
            next_frame_at: now,
            fps_window_start: now,
            fps_frames: 0,
            frame_times_ms: [0.0; FRAME_TIME_RING_LEN],
            frame_time_idx: 0,
            frame_time_len: 0,
        }
    }

    fn record_frame_time(&mut self, ms: f64) {
        self.frame_times_ms[self.frame_time_idx] = ms;
        self.frame_time_idx = (self.frame_time_idx + 1) % FRAME_TIME_RING_LEN;
        if self.frame_time_len < FRAME_TIME_RING_LEN {
            self.frame_time_len += 1;
        }
    }

    fn frame_time_stats(&self) -> (f64, f64) {
        let n = self.frame_time_len;
        if n == 0 {
            return (0.0, 0.0);
        }
        let mut sorted = [0.0f64; FRAME_TIME_RING_LEN];
        sorted[..n].copy_from_slice(&self.frame_times_ms[..n]);
        sorted[..n].sort_by(|a, b| a.total_cmp(b));
        let sum: f64 = sorted[..n].iter().sum();
        let mean = sum / (n as f64);
        let p99_idx = ((n as f64 * 0.99).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1);
        (mean, sorted[p99_idx])
    }

    fn set_note(&mut self, msg: String) {
        eprintln!("[psx-app-desktop] {msg}");
        self.status_note = Some((msg, Instant::now() + Duration::from_secs(3)));
    }

    fn flush_memcard(&mut self, force: bool) {
        let Some(mc_path) = self.memcard_path.clone() else {
            return;
        };
        if !force && !self.sys.memcard(0).is_dirty() {
            return;
        }
        if let Some(parent) = mc_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        match fs::write(&mc_path, self.sys.memcard(0).data()) {
            Ok(()) => {
                self.sys.memcard_mut(0).clear_dirty();
                eprintln!(
                    "[psx-app-desktop] Flushed Memory Card -> {}",
                    mc_path.display()
                );
            }
            Err(e) => eprintln!("[psx-app-desktop] Failed to flush Memory Card: {e}"),
        }
    }

    fn toggle_renderer(&mut self) {
        let next = !self.sys.bus.gpu.is_hardware_active();
        self.sys.bus.gpu.set_hardware_enabled(next);
        if let Some(p) = &mut self.presenter {
            p.invalidate_hw_cache();
        }
        if self.sys.bus.gpu.is_hardware_active() {
            self.set_note(format!(
                "Switched renderer -> WGPU {}x",
                self.sys.bus.gpu.scale()
            ));
        } else {
            self.set_note("Switched renderer -> SW 1x".to_string());
        }
    }

    fn toggle_pgxp(&mut self) {
        let next = !self.sys.pgxp_enabled();
        self.sys.set_pgxp_enabled(next);
        self.set_note(format!("PGXP {}", if next { "ON" } else { "OFF" }));
    }

    fn quick_save(&mut self) {
        self.sys.bus.gpu.sync_all_vram_to_cpu();
        match self.sys.save_state() {
            Ok(blob) => {
                let len = blob.len();
                let _ = fs::write(&self.savestate_path, &blob);
                self.quick_state = Some(blob);
                self.flush_memcard(false);
                self.set_note(format!(
                    "Saved state ({len} B) -> {}",
                    self.savestate_path.display()
                ));
            }
            Err(e) => self.set_note(format!("Save state failed: {e}")),
        }
    }

    fn quick_load(&mut self) {
        let blob = if let Some(cached) = &self.quick_state {
            cached.clone()
        } else if let Ok(from_disk) = fs::read(&self.savestate_path) {
            from_disk
        } else {
            self.set_note("No quick save state found (press F5 first)".to_string());
            return;
        };

        self.sys.bus.gpu.sync_all_vram_to_cpu();
        if let Ok(prev) = self.sys.save_state() {
            self.undo_load_state = Some(prev);
        }

        match self.sys.load_state(&blob) {
            Ok(()) => self.set_note("Loaded quick state (F8 to undo)".to_string()),
            Err(e) => self.set_note(format!("Load state failed: {e}")),
        }
    }

    fn undo_load(&mut self) {
        let Some(prev) = self.undo_load_state.take() else {
            self.set_note("Nothing to undo (F8 restores state prior to F7)".to_string());
            return;
        };
        match self.sys.load_state(&prev) {
            Ok(()) => self.set_note("Undid last load state".to_string()),
            Err(e) => self.set_note(format!("Undo load failed: {e}")),
        }
    }

    fn cycle_disc(&mut self) {
        let Some(set) = &mut self.disc_set else {
            self.set_note("No disc mounted".to_string());
            return;
        };
        if set.disc_count() < 2 {
            self.set_note("Single-disc image (load an .m3u playlist to swap discs)".to_string());
            return;
        }
        match set.cycle_next_async() {
            Ok((idx, disc)) => {
                let total = set.disc_count();
                let name = set
                    .current_path()
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("disc")
                    .to_string();
                self.sys.swap_disc(disc);
                self.set_note(format!("Swapped to Disc {}/{}: {name}", idx + 1, total));
            }
            Err(e) => self.set_note(format!("Disc swap failed: {e}")),
        }
    }

    fn update_title(&mut self, fps: f64) {
        let (mean_ms, p99_ms) = self.frame_time_stats();
        let cpu_label = self.sys.cpu_mode().label();
        let oc = self.sys.cpu_overclock_pct();
        let cpu_str = if oc == 100 {
            cpu_label.to_string()
        } else {
            format!("{cpu_label} {oc}%")
        };
        let ren_str = if self.sys.bus.gpu.is_hardware_active() {
            format!("WGPU {}x", self.sys.bus.gpu.scale())
        } else {
            "SW 1x".to_string()
        };
        let pgxp_str = if self.sys.pgxp_enabled() {
            "PGXP"
        } else {
            "no-PGXP"
        };
        let depth = match self.last_info.depth {
            DisplayDepth::Bits15 => "15bpp",
            DisplayDepth::Bits24 => "24bpp",
        };
        let std_name = match self.last_info.standard {
            DisplayStandard::Ntsc => "NTSC",
            DisplayStandard::Pal => "PAL",
        };
        let note_suffix = if let Some((msg, until)) = &self.status_note {
            if Instant::now() < *until {
                format!(" | {msg}")
            } else {
                self.status_note = None;
                String::new()
            }
        } else {
            String::new()
        };
        if let Some(window) = &self.window {
            window.set_title(&format!(
                "RustStation One — {cpu_str} | {ren_str} | {pgxp_str} | {}x{} {depth} {std_name} | {fps:.1} FPS / {mean_ms:.2} ms / P99 {p99_ms:.2} ms{note_suffix}",
                self.last_info.width, self.last_info.height
            ));
        }
    }
}

impl Drop for DesktopApp {
    fn drop(&mut self) {
        self.flush_memcard(false);
    }
}

impl ApplicationHandler for DesktopApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("RustStation One — PlayStation 1")
            .with_inner_size(LogicalSize::new(960.0, 720.0));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("error: failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };
        match WgpuPresenter::new(Arc::clone(&window)) {
            Ok(presenter) => {
                self.sys
                    .bus
                    .gpu
                    .attach_device(Arc::clone(&presenter.device), Arc::clone(&presenter.queue));
                eprintln!(
                    "[psx-app-desktop] Renderer initialized: {} | CPU: {} ({}%) | PGXP: {}",
                    if self.sys.bus.gpu.is_hardware_active() {
                        format!("WGPU {}x", self.sys.bus.gpu.scale())
                    } else {
                        "SW 1x".to_string()
                    },
                    self.sys.cpu_mode().label(),
                    self.sys.cpu_overclock_pct(),
                    if self.sys.pgxp_enabled() { "ON" } else { "OFF" },
                );
                self.window = Some(window);
                self.presenter = Some(presenter);
                self.next_frame_at = Instant::now();
                self.fps_window_start = Instant::now();
            }
            Err(e) => {
                eprintln!("error: {e}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                self.flush_memcard(false);
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(p) = &mut self.presenter {
                    p.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat,
                        ..
                    },
                ..
            } => {
                if state == ElementState::Pressed && !repeat {
                    match code {
                        KeyCode::Escape => {
                            self.flush_memcard(false);
                            event_loop.exit();
                            return;
                        }
                        KeyCode::F2 => {
                            self.toggle_renderer();
                            return;
                        }
                        KeyCode::F3 => {
                            self.toggle_pgxp();
                            return;
                        }
                        KeyCode::F5 => {
                            self.quick_save();
                            return;
                        }
                        KeyCode::F7 => {
                            self.quick_load();
                            return;
                        }
                        KeyCode::F8 => {
                            self.undo_load();
                            return;
                        }
                        KeyCode::F9 => {
                            self.cycle_disc();
                            return;
                        }
                        _ => {}
                    }
                }
                if let Some(btn) = map_keycode_to_pad(code) {
                    self.pad.set(btn, state == ElementState::Pressed);
                    self.sys.set_pad_state(self.pad);
                }
            }
            WindowEvent::RedrawRequested => {
                let frame_start = Instant::now();
                self.sys.step_frame_with_tty(&mut self.tty);

                self.audio_scratch.clear();
                self.sys.drain_audio_samples(&mut self.audio_scratch);
                if let Some(audio) = &mut self.audio {
                    audio.push_samples(&self.audio_scratch);
                }

                self.last_info = self.sys.display_info();
                if self.sys.bus.gpu.is_hardware_active() {
                    let linear = self.sys.bus.gpu.scale() > 1;
                    if let (Some((_, view, out_w, out_h)), Some(p)) =
                        (self.sys.bus.gpu.flush_and_scanout(), &mut self.presenter)
                    {
                        p.present_external_view(view, out_w, out_h, linear);
                    }
                } else {
                    let need = self.last_info.rgba8_byte_len();
                    if self.rgba_buf.len() < need {
                        self.rgba_buf.resize(need, 0);
                    }
                    self.last_info = self.sys.render_display_rgba8(&mut self.rgba_buf);
                    if let Some(p) = &mut self.presenter {
                        p.upload_and_present(&self.last_info, &self.rgba_buf);
                    }
                }

                self.record_frame_time(frame_start.elapsed().as_secs_f64() * 1_000.0);
                self.fps_frames += 1;
                let elapsed = self.fps_window_start.elapsed();
                if elapsed >= Duration::from_millis(500) {
                    let fps = f64::from(self.fps_frames) / elapsed.as_secs_f64();
                    self.update_title(fps);
                    self.fps_frames = 0;
                    self.fps_window_start = Instant::now();
                    self.flush_memcard(false);
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let frame_dur = Duration::from_secs_f64(1.0 / self.last_info.target_fps());
        let now = Instant::now();
        if now >= self.next_frame_at {
            if let Some(w) = &self.window {
                w.request_redraw();
            }
            let next = self.next_frame_at + frame_dur;
            self.next_frame_at = if now > next + frame_dur {
                now + frame_dur
            } else {
                next
            };
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.next_frame_at));
    }
}

fn run(cfg: AppConfig) -> Result<(), String> {
    let gpu = WgpuGpu::new_deferred(WgpuConfig {
        scale: cfg.scale,
        true_color: cfg.true_color,
        bilinear: cfg.bilinear,
        hardware_enabled: cfg.renderer == RendererKind::Wgpu,
    });
    let mut sys = System::new(gpu);
    sys.set_cpu_mode(cfg.cpu_mode);
    if cfg.pgxp {
        sys.set_pgxp_enabled(true);
    }
    if cfg.cd_speedup > 1 {
        sys.set_cd_read_speedup(cfg.cd_speedup);
    }
    if let Some(pct) = cfg.overclock_pct {
        sys.set_cpu_overclock_pct(pct);
    }

    let bios_bytes = fs::read(&cfg.bios_path)
        .map_err(|e| format!("failed to read BIOS `{}`: {e}", cfg.bios_path.display()))?;
    sys.load_bios(&bios_bytes)
        .map_err(|e| format!("invalid BIOS `{}`: {e}", cfg.bios_path.display()))?;

    let mut disc_set = None;
    if let Some(disc_path) = &cfg.disc_path {
        let (set, disc) = open_disc_set_async(disc_path)?;
        let tracks = disc.track_count();
        let sectors = disc.total_sectors();
        let region = disc.region();
        sys.insert_disc(disc);
        let gamedb_note = match (sys.detected_serial(), sys.active_gamedb()) {
            (Some(ser), Some(entry)) => format!(" | serial={ser} GameDB=`{}`", entry.title),
            (Some(ser), None) => format!(" | serial={ser}"),
            _ => String::new(),
        };
        eprintln!(
            "[psx-app-desktop] Mounted disc `{}` ({tracks} tracks, {sectors} sectors, {region:?}, async prefetch{gamedb_note})",
            disc_path.display()
        );
        disc_set = Some(set);
    }

    if let Some(mc_path) = &cfg.memcard_path {
        if mc_path.exists() {
            let bytes = fs::read(mc_path)
                .map_err(|e| format!("failed to read memcard `{}`: {e}", mc_path.display()))?;
            if bytes.len() != MEMCARD_BYTES {
                return Err(format!(
                    "memcard `{}` must be {MEMCARD_BYTES} bytes (got {})",
                    mc_path.display(),
                    bytes.len()
                ));
            }
            sys.load_memcard_image(0, &bytes)
                .map_err(|e| format!("invalid memcard `{}`: {e}", mc_path.display()))?;
        } else {
            sys.insert_blank_memcard(0);
            if let Some(parent) = mc_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("failed to create directory `{}`: {e}", parent.display())
                })?;
            }
            fs::write(mc_path, sys.memcard(0).data())
                .map_err(|e| format!("failed to create memcard `{}`: {e}", mc_path.display()))?;
            eprintln!(
                "[psx-app-desktop] Created blank formatted 128 KB Memory Card -> {}",
                mc_path.display()
            );
        }
    }

    if !cfg.exe_args.is_empty() {
        sys.set_exe_args(cfg.exe_args);
    }
    if let Some(exe_path) = &cfg.exe_path {
        let exe_bytes = fs::read(exe_path)
            .map_err(|e| format!("failed to read PS-X EXE `{}`: {e}", exe_path.display()))?;
        let parsed = PsxExe::parse(&exe_bytes)
            .map_err(|e| format!("invalid PS-X EXE `{}`: {e:?}", exe_path.display()))?;
        sys.set_sideload_exe(parsed);
    }

    let savestate_path = cfg
        .disc_path
        .as_ref()
        .or(cfg.exe_path.as_ref())
        .map(|p| p.with_extension("psxstate"))
        .unwrap_or_else(|| PathBuf::from("quick.psxstate"));

    let audio = match AudioOutput::try_start() {
        Ok(out) => {
            eprintln!(
                "[psx-app-desktop] Audio output started ({} Hz, lock-free rtrb + ±0.3% DRC Hermite)",
                out.host_sample_rate
            );
            Some(out)
        }
        Err(e) => {
            eprintln!("[psx-app-desktop] Audio unavailable (running silent): {e}");
            None
        }
    };

    let event_loop = EventLoop::new().map_err(|e| format!("failed to create event loop: {e}"))?;
    let mut app = DesktopApp::new(
        sys,
        cfg.show_tty,
        audio,
        disc_set,
        cfg.memcard_path,
        savestate_path,
    );
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("event loop error: {e}"))
}

fn main() -> ExitCode {
    match AppConfig::parse_args().and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
