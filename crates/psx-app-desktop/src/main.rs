mod audio;

use audio::AudioOutput;
use bytemuck::{Pod, Zeroable};
use psx_core::{
    DisplayDepth, DisplayInfo, DisplayStandard, MEMCARD_BYTES, PadState, PsxExe, System, TtySink,
    pad_buttons,
};
use psx_disc::{DiscSet, open_disc_set};
use std::env;
use std::fs;
use std::io::{self, Write};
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

/// WGSL shader displaying the 1x PS1 framebuffer centered at accurate 4:3 DAR with black bars.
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

struct AppConfig {
    bios_path: PathBuf,
    exe_path: Option<PathBuf>,
    disc_path: Option<PathBuf>,
    memcard_path: Option<PathBuf>,
    exe_args: Vec<String>,
    show_tty: bool,
}

impl AppConfig {
    fn parse_args() -> Result<Self, String> {
        let mut bios_path = None;
        let mut exe_path = None;
        let mut disc_path = None;
        let mut memcard_path = None;
        let mut exe_args = Vec::new();
        let mut show_tty = false;

        let mut args = env::args().skip(1);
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
            show_tty,
        })
    }
}

fn print_usage() {
    println!(
        "psx-app-desktop — Thin winit + wgpu + cpal PlayStation 1 Desktop Shell\n\n\
         USAGE:\n  \
           psx-app-desktop --bios <path> [--disc <path>] [--exe <path>] [--memcard <path.mcd>] [--tty]\n\n\
         CONTROLS:\n  \
           Arrow Keys : D-Pad\n  \
           Z / X      : Cross / Circle\n  \
           A / S      : Square / Triangle\n  \
           Q / W      : L1 / R1\n  \
           1 / 2      : L2 / R2\n  \
           Enter      : Start\n  \
           RightShift : Select\n  \
           F5         : Quick Save State\n  \
           F7         : Quick Load State\n  \
           F8         : Undo Last Load State\n  \
           F9         : Cycle / Swap Disc (.m3u playlist)\n  \
           Escape     : Quit"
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
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface_config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform_buf: wgpu::Buffer,
    fb_texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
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

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("psx-desktop-device"),
            ..Default::default()
        }))
        .map_err(|e| format!("failed to create wgpu device: {e}"))?;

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

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("psx-nearest-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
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

        let (fb_texture, bind_group) = Self::create_fb_resources(
            &device,
            &bind_group_layout,
            &sampler,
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
            sampler,
            uniform_buf,
            fb_texture,
            bind_group,
            tex_w: 320,
            tex_h: 240,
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
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("psx-present-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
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
        });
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

    fn upload_and_present(&mut self, info: &DisplayInfo, rgba: &[u8]) {
        let w = info.width.max(1);
        let h = info.height.max(1);
        if w != self.tex_w || h != self.tex_h {
            let (tex, bg) = Self::create_fb_resources(
                &self.device,
                &self.bind_group_layout,
                &self.sampler,
                &self.uniform_buf,
                w,
                h,
            );
            self.fb_texture = tex;
            self.bind_group = bg;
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

        let output = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
                return;
            }
            Err(_) => return,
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
            pass.set_bind_group(0, &self.bind_group, &[]);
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
    sys: System,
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
}

impl DesktopApp {
    fn new(
        sys: System,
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
        }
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

    fn quick_save(&mut self) {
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

        // Capture live state before loading so F8 can undo an accidental F7!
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
        match set.cycle_next() {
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
        let Some(window) = &self.window else { return };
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
        window.set_title(&format!(
            "RustStation One — {}x{} {depth} {std_name} | {fps:.1} FPS{note_suffix}",
            self.last_info.width, self.last_info.height
        ));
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
                self.sys.step_frame_with_tty(&mut self.tty);

                self.audio_scratch.clear();
                self.sys.drain_audio_samples(&mut self.audio_scratch);
                if let Some(audio) = &mut self.audio {
                    audio.push_samples(&self.audio_scratch);
                }

                let info = self.sys.display_info();
                let need = info.rgba8_byte_len();
                if self.rgba_buf.len() < need {
                    self.rgba_buf.resize(need, 0);
                }
                self.last_info = self.sys.render_display_rgba8(&mut self.rgba_buf);
                if let Some(p) = &mut self.presenter {
                    p.upload_and_present(&self.last_info, &self.rgba_buf);
                }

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
    let mut sys = System::new_headless();
    let bios_bytes = fs::read(&cfg.bios_path)
        .map_err(|e| format!("failed to read BIOS `{}`: {e}", cfg.bios_path.display()))?;
    sys.load_bios(&bios_bytes)
        .map_err(|e| format!("invalid BIOS `{}`: {e}", cfg.bios_path.display()))?;

    let mut disc_set = None;
    if let Some(disc_path) = &cfg.disc_path {
        let (set, disc) = open_disc_set(disc_path)?;
        eprintln!(
            "[psx-app-desktop] Mounted disc `{}` ({} tracks, {} sectors, {:?})",
            disc_path.display(),
            disc.track_count(),
            disc.total_sectors(),
            disc.region()
        );
        sys.insert_disc(disc);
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
