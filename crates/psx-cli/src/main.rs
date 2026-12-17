#![forbid(unsafe_code)]

use psx_core::exe::BIOS_SHELL_ENTRY_PC;
use psx_core::{
    CpuDiffState, CpuMode, DisplayDepth, DisplayInfo, DisplayStandard, GpuBackend, MEMCARD_BYTES,
    PadState, PsxExe, SoftwareGpu, StepStopReason, System, TtySink, VRAM_HEIGHT, VRAM_PIXELS,
    VRAM_WIDTH, crc32_bytes, pad_buttons,
};
use psx_disc::{open_disc_set, open_disc_set_async};
use psx_gpu_wgpu::{WgpuConfig, WgpuGpu};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::iter::Peekable;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const DEFAULT_MAX_CYCLES: u64 = 250_000_000;
const DEFAULT_BENCH_FRAMES: u64 = 600;
const DEFAULT_BENCH_WARMUP: u64 = 30;
const DEFAULT_FUZZ_STREAMS: u32 = 200;
const FUZZ_INSNS_PER_STREAM: usize = 64;
const PAD_CHUNK_CYCLES: u64 = 1_000_000;
const AUDIO_DRAIN_CHUNK_CYCLES: u64 = 500_000;
const MAX_FUZZ_STREAMS: u32 = 100_000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RendererKind {
    Sw,
    Wgpu,
}

#[derive(Copy, Clone, Debug)]
struct PadEvent {
    mask: u16,
    start_cycle: u64,
    end_cycle: u64,
}

fn parse_button_name(name: &str) -> Result<u16, String> {
    match name.to_ascii_lowercase().as_str() {
        "select" => Ok(pad_buttons::SELECT),
        "l3" => Ok(pad_buttons::L3),
        "r3" => Ok(pad_buttons::R3),
        "start" => Ok(pad_buttons::START),
        "up" => Ok(pad_buttons::UP),
        "right" => Ok(pad_buttons::RIGHT),
        "down" => Ok(pad_buttons::DOWN),
        "left" => Ok(pad_buttons::LEFT),
        "l2" => Ok(pad_buttons::L2),
        "r2" => Ok(pad_buttons::R2),
        "l1" => Ok(pad_buttons::L1),
        "r1" => Ok(pad_buttons::R1),
        "triangle" => Ok(pad_buttons::TRIANGLE),
        "circle" => Ok(pad_buttons::CIRCLE),
        "cross" | "x" => Ok(pad_buttons::CROSS),
        "square" => Ok(pad_buttons::SQUARE),
        other => Err(format!("unknown pad button `{other}`")),
    }
}

fn parse_pad_spec(spec: &str) -> Result<PadEvent, String> {
    let (btn_part, range_part) = spec
        .split_once('@')
        .ok_or_else(|| format!("invalid --pad spec `{spec}` (expected <btn>@<start>:<end>)"))?;
    let (start_str, end_str) = range_part
        .split_once(':')
        .ok_or_else(|| format!("invalid --pad range `{spec}` (expected <btn>@<start>:<end>)"))?;

    let mut mask = 0u16;
    for b in btn_part.split('+') {
        mask |= parse_button_name(b)?;
    }
    let start_cycle = start_str
        .parse::<u64>()
        .map_err(|_| format!("invalid --pad start cycle `{start_str}`"))?;
    let end_cycle = end_str
        .parse::<u64>()
        .map_err(|_| format!("invalid --pad end cycle `{end_str}`"))?;
    if end_cycle <= start_cycle {
        return Err(format!("--pad end_cycle must be > start_cycle in `{spec}`"));
    }
    Ok(PadEvent {
        mask,
        start_cycle,
        end_cycle,
    })
}

fn parse_cpu_mode(val: &str) -> Result<CpuMode, String> {
    match val.to_ascii_lowercase().as_str() {
        "interp" | "interpreter" => Ok(CpuMode::Interpreter),
        "cached" | "block" => Ok(CpuMode::Cached),
        "jit" => Ok(CpuMode::Jit),
        other => Err(format!(
            "invalid --cpu-mode `{other}` (expected interp, cached, or jit)"
        )),
    }
}

fn parse_renderer(val: &str) -> Result<RendererKind, String> {
    match val.to_ascii_lowercase().as_str() {
        "sw" | "software" => Ok(RendererKind::Sw),
        "wgpu" | "hw" | "hardware" => Ok(RendererKind::Wgpu),
        other => Err(format!(
            "invalid --renderer `{other}` (expected sw or wgpu)"
        )),
    }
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

struct CliConfig {
    is_bench: bool,
    bios_path: Option<PathBuf>,
    exe_path: Option<PathBuf>,
    disc_path: Option<PathBuf>,
    memcard_path: Option<PathBuf>,
    exe_args: Vec<String>,
    cpu_mode: CpuMode,
    diff_trace: bool,
    fuzz_streams: Option<u32>,
    renderer: RendererKind,
    scale: u32,
    pgxp: bool,
    true_color: bool,
    bilinear: bool,
    overclock_pct: Option<u16>,
    cd_speedup: u8,
    show_tty: bool,
    trace_len: usize,
    max_cycles: u64,
    frames: Option<u64>,
    warmup_frames: u64,
    dump_frame: Option<PathBuf>,
    dump_vram: Option<PathBuf>,
    dump_wav: Option<PathBuf>,
    verify_savestate: bool,
    stop_at_shell: bool,
    pad_events: Vec<PadEvent>,
}

impl CliConfig {
    fn parse_args() -> Result<Self, String> {
        let mut is_bench = false;
        let mut bios_path = None;
        let mut exe_path = None;
        let mut disc_path = None;
        let mut memcard_path = None;
        let mut exe_args = Vec::new();
        let mut cpu_mode_opt = None;
        let mut diff_trace = false;
        let mut fuzz_streams = None;
        let mut renderer = RendererKind::Sw;
        let mut scale = 1u32;
        let mut pgxp = false;
        let mut true_color = false;
        let mut bilinear = false;
        let mut overclock_pct = None;
        let mut cd_speedup = 1u8;
        let mut show_tty = false;
        let mut trace_len = 0usize;
        let mut max_cycles = DEFAULT_MAX_CYCLES;
        let mut frames = None;
        let mut warmup_frames = DEFAULT_BENCH_WARMUP;
        let mut dump_frame = None;
        let mut dump_vram = None;
        let mut dump_wav = None;
        let mut verify_savestate = false;
        let mut stop_at_shell = false;
        let mut pad_events = Vec::new();

        let mut args = env::args().skip(1).peekable();
        if args.peek().is_some_and(|a| a == "bench") {
            let _ = args.next();
            is_bench = true;
        }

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
                    cpu_mode_opt = Some(parse_cpu_mode(&val)?);
                }
                "--diff-trace" => diff_trace = true,
                "--fuzz" => {
                    let val = args.next().ok_or("--fuzz requires a stream count")?;
                    let n = val
                        .parse::<u32>()
                        .map_err(|_| format!("invalid --fuzz count: {val}"))?;
                    if n == 0 || n > MAX_FUZZ_STREAMS {
                        return Err(format!("--fuzz must be in 1..={MAX_FUZZ_STREAMS}"));
                    }
                    fuzz_streams = Some(n);
                    diff_trace = true;
                }
                "--renderer" => {
                    let val = args.next().ok_or("--renderer requires `sw` or `wgpu`")?;
                    renderer = parse_renderer(&val)?;
                }
                "--scale" => {
                    let val = args.next().ok_or("--scale requires an integer (1..=16)")?;
                    let n = val
                        .parse::<u32>()
                        .map_err(|_| format!("invalid --scale value: {val}"))?;
                    if !(1..=16).contains(&n) {
                        return Err("--scale must be in 1..=16".to_string());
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
                "--trace" => {
                    let val = args.next().ok_or("--trace requires an entry count")?;
                    trace_len = val
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --trace count: {val}"))?;
                }
                "--max-cycles" => {
                    let val = args.next().ok_or("--max-cycles requires a cycle count")?;
                    max_cycles = val
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --max-cycles value: {val}"))?;
                }
                "--frames" => {
                    let val = args.next().ok_or("--frames requires a frame count")?;
                    let n = val
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --frames value: {val}"))?;
                    frames = Some(n);
                }
                "--warmup" => {
                    let val = args.next().ok_or("--warmup requires a frame count")?;
                    warmup_frames = val
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --warmup value: {val}"))?;
                }
                "--dump-frame" => {
                    let val = args.next().ok_or("--dump-frame requires a PNG file path")?;
                    dump_frame = Some(PathBuf::from(val));
                }
                "--dump-vram" => {
                    let val = args.next().ok_or("--dump-vram requires a PNG file path")?;
                    dump_vram = Some(PathBuf::from(val));
                }
                "--dump-wav" => {
                    let val = args.next().ok_or("--dump-wav requires a WAV file path")?;
                    dump_wav = Some(PathBuf::from(val));
                }
                "--verify-savestate" => verify_savestate = true,
                "--stop-at-shell" => stop_at_shell = true,
                "--pad" => {
                    let val = args
                        .next()
                        .ok_or("--pad requires `<btn>@<start_cycle>:<end_cycle>`")?;
                    pad_events.push(parse_pad_spec(&val)?);
                }
                "--help" | "-h" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown flag: {other}")),
            }
        }

        if is_bench && diff_trace {
            return Err("cannot combine `bench` subcommand with `--diff-trace`".to_string());
        }

        let has_binary = bios_path.is_some() || exe_path.is_some();
        if !has_binary && !diff_trace {
            return Err(
                "must provide at least `--bios <path>` or `--exe <path>` (pass `--help` for usage)"
                    .to_string(),
            );
        }
        if !has_binary && diff_trace && fuzz_streams.is_none() {
            fuzz_streams = Some(DEFAULT_FUZZ_STREAMS);
        }

        let cpu_mode = cpu_mode_opt.unwrap_or_else(|| {
            if is_bench || diff_trace {
                CpuMode::default_native()
            } else {
                CpuMode::Interpreter
            }
        });

        Ok(Self {
            is_bench,
            bios_path,
            exe_path,
            disc_path,
            memcard_path,
            exe_args,
            cpu_mode,
            diff_trace,
            fuzz_streams,
            renderer,
            scale,
            pgxp,
            true_color,
            bilinear,
            overclock_pct,
            cd_speedup,
            show_tty,
            trace_len,
            max_cycles,
            frames,
            warmup_frames,
            dump_frame,
            dump_vram,
            dump_wav,
            verify_savestate,
            stop_at_shell,
            pad_events,
        })
    }
}

fn print_usage() {
    println!(
        "psx-cli — Headless PlayStation 1 Runner, Diff-Fuzzer, Benchmark & Hardware Test Harness\n\n\
         USAGE:\n  \
           psx-cli [OPTIONS]\n  \
           psx-cli bench [OPTIONS]\n\n\
         OPTIONS:\n  \
           --bios <path>               Load a 512 KB PS1 BIOS ROM (OpenBIOS or retail scph*.bin)\n  \
           --exe <path>                Sideload a PS-X EXE (at 0x80030000 shell hook, or directly if no --bios)\n  \
           --disc <path>               Boot a CD-ROM image (.cue, .iso, .chd, .bin, or .m3u) via async prefetch\n  \
           --memcard <path.mcd>        Mount/create a 128 KB Memory Card in Slot 1 and flush writes on exit\n  \
           --exe-arg <str>             Pass a PS-X loader argv string via Scratchpad 0x1F800000 (repeatable)\n  \
           --cpu-mode <m>              CPU engine: interp | cached | jit (default: interp; native default for bench/--diff-trace)\n  \
           --diff-trace                Run --cpu-mode in lockstep against Tier-1 Interpreter (asserts 0 divergences)\n  \
           --fuzz <n>                  Also run <n> random 64-insn MIPS+GTE diff streams (implies --diff-trace)\n  \
           --renderer <r>              GPU renderer: sw | wgpu (default: sw)\n  \
           --scale <1..16>             Internal resolution scale for wgpu renderer (default: 1)\n  \
           --pgxp [on|off]             Enable PGXP subpixel + perspective-correct texturing metadata\n  \
           --true-color [on|off]       Enable 24-bit true-color shading in wgpu renderer\n  \
           --bilinear [on|off]         Enable sprite-edge-safe bilinear filtering in wgpu renderer\n  \
           --overclock <100..500>      CPU clock scale in percent (SPU locked @ 44.1 kHz, GPU VBlank fixed)\n  \
           --cd-speedup <1..10>        Data-only CD-ROM read speedup multiplier (never speeds XA/CD-DA)\n  \
           --tty                       Stream guest BIOS/DUART TTY output live to stdout\n  \
           --trace <n>                 Record and dump the last <n> instructions on exit\n  \
           --frames <n>                Run for exactly <n> GPU frames (bench default: {DEFAULT_BENCH_FRAMES})\n  \
           --warmup <n>                Warmup frames before timing in `bench` mode (default: {DEFAULT_BENCH_WARMUP})\n  \
           --max-cycles <n>            Maximum 33.8688 MHz cycles (0 = unbounded, default: {DEFAULT_MAX_CYCLES})\n  \
           --dump-frame <path.png>     Save active display framebuffer scanout as a PNG image\n  \
           --dump-vram <path.png>      Save full 1024x512 15-bit VRAM contents as a PNG image\n  \
           --dump-wav <path.wav>       Capture 44.1 kHz stereo SPU PCM output to a WAV file\n  \
           --verify-savestate          Run save-state round-trip determinism check across frames\n  \
           --stop-at-shell             Halt cleanly when BIOS reaches shell entry (0x80030000)\n  \
           --pad <btn>@<start>:<end>   Hold Digital Pad button(s) across cycle window (repeatable)\n  \
           -h, --help                  Show this help message"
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

trait CliGpu: GpuBackend {
    fn sync_before_save(&mut self);
    fn finish_bench_frame(&mut self);
    fn read_display_rgba8_cli(&mut self) -> (DisplayInfo, u32, u32, Vec<u8>);
    fn read_vram_rgba8_cli(&mut self, out: &mut [u8]);
    fn renderer_label(&self) -> String;
}

impl CliGpu for SoftwareGpu {
    fn sync_before_save(&mut self) {}
    fn finish_bench_frame(&mut self) {}

    fn read_display_rgba8_cli(&mut self) -> (DisplayInfo, u32, u32, Vec<u8>) {
        let info = self.display_info();
        let mut rgba = vec![0u8; info.rgba8_byte_len()];
        let info = self.render_display_rgba8(&mut rgba);
        (info, info.width, info.height, rgba)
    }

    fn read_vram_rgba8_cli(&mut self, out: &mut [u8]) {
        self.render_vram_rgba8(out);
    }

    fn renderer_label(&self) -> String {
        "SW 1x".to_string()
    }
}

impl CliGpu for WgpuGpu {
    fn sync_before_save(&mut self) {
        self.sync_all_vram_to_cpu();
    }

    fn finish_bench_frame(&mut self) {
        if self.is_hardware_active() {
            let _ = self.flush_and_scanout();
            self.poll_wait();
        }
    }

    fn read_display_rgba8_cli(&mut self) -> (DisplayInfo, u32, u32, Vec<u8>) {
        self.read_scaled_display_rgba8()
    }

    fn read_vram_rgba8_cli(&mut self, out: &mut [u8]) {
        self.read_vram_1x_rgba8(out);
    }

    fn renderer_label(&self) -> String {
        if self.is_hardware_active() {
            format!("WGPU {}x", self.scale())
        } else {
            "SW 1x".to_string()
        }
    }
}

fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory `{}`: {e}", parent.display()))?;
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create PNG `{}`: {e}", path.display()))?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("failed to write PNG header `{}`: {e}", path.display()))?;
    writer
        .write_image_data(rgba)
        .map_err(|e| format!("failed to encode PNG data `{}`: {e}", path.display()))?;
    Ok(())
}

fn write_stereo_wav_44100(path: &Path, samples: &[(i16, i16)]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory `{}`: {e}", parent.display()))?;
    }
    let file = File::create(path)
        .map_err(|e| format!("failed to create WAV `{}`: {e}", path.display()))?;
    let mut w = BufWriter::new(file);

    let data_bytes = (samples.len() * 4) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);

    w.write_all(b"RIFF").map_err(|e| e.to_string())?;
    w.write_all(&riff_size.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(b"WAVEfmt ").map_err(|e| e.to_string())?;
    w.write_all(&16u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&1u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&2u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&44_100u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(44_100u32 * 4).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&4u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&16u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(b"data").map_err(|e| e.to_string())?;
    w.write_all(&data_bytes.to_le_bytes())
        .map_err(|e| e.to_string())?;

    for &(l, r) in samples {
        w.write_all(&l.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&r.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn active_pad_mask(events: &[PadEvent], now: u64, limit: u64) -> (u16, u64) {
    let mut mask = 0u16;
    let mut next_edge = limit.min(now.saturating_add(PAD_CHUNK_CYCLES));
    for ev in events {
        if now >= ev.start_cycle && now < ev.end_cycle {
            mask |= ev.mask;
            next_edge = next_edge.min(ev.end_cycle);
        } else if now < ev.start_cycle {
            next_edge = next_edge.min(ev.start_cycle);
        }
    }
    (mask, next_edge)
}

fn dump_trace<G: GpuBackend>(sys: &System<G>) {
    let entries = sys.trace_entries();
    if entries.is_empty() {
        return;
    }
    eprintln!(
        "\n=== Instruction Trace (last {} instructions) ===",
        entries.len()
    );
    for e in entries {
        eprintln!(
            "[cyc {:>10}] PC=0x{:08X} OP=0x{:08X} | v0=0x{:08X} a0=0x{:08X} sp=0x{:08X} ra=0x{:08X}",
            e.cycle, e.pc, e.opcode, e.v0, e.a0, e.sp, e.ra
        );
    }
}

fn load_system<G: GpuBackend>(
    sys: &mut System<G>,
    cfg: &CliConfig,
    cpu_mode: CpuMode,
    use_async_disc: bool,
    log_mount: bool,
) -> Result<bool, String> {
    sys.set_cpu_mode(cpu_mode);
    if cfg.trace_len > 0 {
        sys.enable_trace(cfg.trace_len);
    }
    if !cfg.exe_args.is_empty() {
        sys.set_exe_args(cfg.exe_args.clone());
    }
    if cfg.pgxp {
        sys.set_pgxp_enabled(true);
    }
    if cfg.cd_speedup > 1 {
        sys.set_cd_read_speedup(cfg.cd_speedup);
    }
    if let Some(pct) = cfg.overclock_pct {
        sys.set_cpu_overclock_pct(pct);
    }

    if let Some(bios_file) = &cfg.bios_path {
        let bios_bytes = fs::read(bios_file)
            .map_err(|e| format!("failed to read BIOS `{}`: {e}", bios_file.display()))?;
        sys.load_bios(&bios_bytes)
            .map_err(|e| format!("invalid BIOS `{}`: {e}", bios_file.display()))?;
    } else {
        sys.install_biosless_kernel_stub();
    }

    if let Some(disc_file) = &cfg.disc_path {
        let (_set, disc) = if use_async_disc {
            open_disc_set_async(disc_file)?
        } else {
            open_disc_set(disc_file)?
        };
        let tracks = disc.track_count();
        let sectors = disc.total_sectors();
        let region = disc.region();
        sys.insert_disc(disc);
        if log_mount {
            let gamedb_note = match (sys.detected_serial(), sys.active_gamedb()) {
                (Some(ser), Some(entry)) => format!(" | serial={ser} GameDB=`{}`", entry.title),
                (Some(ser), None) => format!(" | serial={ser}"),
                _ => String::new(),
            };
            eprintln!(
                "[psx-cli] Mounted disc `{}` ({tracks} tracks, {sectors} sectors, {region:?}{gamedb_note})",
                disc_file.display()
            );
        }
    }

    let mut memcard_created = false;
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
            memcard_created = true;
        }
    }

    if let Some(exe_file) = &cfg.exe_path {
        let exe_bytes = fs::read(exe_file)
            .map_err(|e| format!("failed to read PS-X EXE `{}`: {e}", exe_file.display()))?;
        let parsed = PsxExe::parse(&exe_bytes)
            .map_err(|e| format!("invalid PS-X EXE `{}`: {e:?}", exe_file.display()))?;

        if cfg.bios_path.is_some() {
            sys.set_sideload_exe(parsed);
        } else {
            sys.apply_exe_now(&parsed);
        }
    }

    Ok(memcard_created)
}

fn format_diff_mismatch(
    label: &str,
    step: u64,
    start_pc: u32,
    retired: u64,
    (ref_cyc, ref_s): (u64, &CpuDiffState),
    (tst_cyc, tst_s): (u64, &CpuDiffState),
) -> String {
    let mut msg = format!(
        "DIFF-TRACE MISMATCH ({label}) at block {step} (start_pc=0x{start_pc:08X}, retired={retired}):\n  \
         cycle: ref={ref_cyc} tst={tst_cyc}\n"
    );
    if ref_s.pc != tst_s.pc {
        msg.push_str(&format!(
            "  PC: ref=0x{:08X} tst=0x{:08X}\n",
            ref_s.pc, tst_s.pc
        ));
    }
    for r in 0..32 {
        if ref_s.regs[r] != tst_s.regs[r] {
            msg.push_str(&format!(
                "  r{r}: ref=0x{:08X} tst=0x{:08X}\n",
                ref_s.regs[r], tst_s.regs[r]
            ));
        }
    }
    if ref_s.hi != tst_s.hi {
        msg.push_str(&format!(
            "  HI: ref=0x{:08X} tst=0x{:08X}\n",
            ref_s.hi, tst_s.hi
        ));
    }
    if ref_s.lo != tst_s.lo {
        msg.push_str(&format!(
            "  LO: ref=0x{:08X} tst=0x{:08X}\n",
            ref_s.lo, tst_s.lo
        ));
    }
    if ref_s.sr != tst_s.sr {
        msg.push_str(&format!(
            "  SR: ref=0x{:08X} tst=0x{:08X}\n",
            ref_s.sr, tst_s.sr
        ));
    }
    if ref_s.cause != tst_s.cause {
        msg.push_str(&format!(
            "  CAUSE: ref=0x{:08X} tst=0x{:08X}\n",
            ref_s.cause, tst_s.cause
        ));
    }
    if ref_s.gte_flag != tst_s.gte_flag {
        msg.push_str(&format!(
            "  GTE_FLAG: ref=0x{:08X} tst=0x{:08X}\n",
            ref_s.gte_flag, tst_s.gte_flag
        ));
    }
    msg
}

struct Rng64(u64);

impl Rng64 {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }

    fn pick(&mut self, slice: &[u32]) -> u32 {
        slice[(self.next_u32() as usize) % slice.len()]
    }
}

fn gen_fuzz_insn(rng: &mut Rng64, idx: usize, len: usize, in_delay_slot: bool) -> (u32, bool) {
    // Keep r28 anchored at data scratch base 0x8002_0000 for valid loads/stores
    let regs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 29, 31];
    let wr_regs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 29];
    let rs = rng.pick(&regs);
    let rt = rng.pick(&regs);
    let rd = rng.pick(&wr_regs);
    let wrt = rng.pick(&wr_regs);
    let sa = rng.next_u32() & 31;
    let imm = rng.next_u32() & 0xFFFF;
    let kind = rng.next_u32() % 28;

    if !in_delay_slot && idx + 2 < len && kind >= 24 {
        let max_fwd = (len - idx - 2).min(4) as i32;
        let off = ((rng.next_u32() % (max_fwd.max(1) as u32)) as i32) & 0xFFFF;
        let uoff = off as u32;
        let word = match kind {
            24 => (0x04 << 26) | (rs << 21) | (rt << 16) | uoff, // BEQ
            25 => (0x05 << 26) | (rs << 21) | (rt << 16) | uoff, // BNE
            26 => (0x06 << 26) | (rs << 21) | uoff,              // BLEZ
            _ => (0x01 << 26) | (rs << 21) | ((rng.next_u32() & 1) << 16) | uoff, // BLTZ/BGEZ
        };
        return (word, true);
    }

    let word = match kind {
        0 => (rs << 21) | (rt << 16) | (rd << 11) | 0x21, // ADDU
        1 => (rs << 21) | (rt << 16) | (rd << 11) | 0x23, // SUBU
        2 => (rs << 21) | (rt << 16) | (rd << 11) | 0x24, // AND
        3 => (rs << 21) | (rt << 16) | (rd << 11) | 0x25, // OR
        4 => (rs << 21) | (rt << 16) | (rd << 11) | 0x26, // XOR
        5 => (rs << 21) | (rt << 16) | (rd << 11) | 0x27, // NOR
        6 => (rs << 21) | (rt << 16) | (rd << 11) | 0x2A, // SLT
        7 => (rs << 21) | (rt << 16) | (rd << 11) | 0x2B, // SLTU
        8 => (rt << 16) | (rd << 11) | (sa << 6),         // SLL
        9 => (rt << 16) | (rd << 11) | (sa << 6) | 0x02,  // SRL
        10 => (rt << 16) | (rd << 11) | (sa << 6) | 0x03, // SRA
        11 => (rs << 21) | (rt << 16) | (rd << 11) | 0x04, // SLLV
        12 => (0x09 << 26) | (rs << 21) | (wrt << 16) | imm, // ADDIU
        13 => (0x0C << 26) | (rs << 21) | (wrt << 16) | imm, // ANDI
        14 => (0x0D << 26) | (rs << 21) | (wrt << 16) | imm, // ORI
        15 => (0x0E << 26) | (rs << 21) | (wrt << 16) | imm, // XORI
        16 => (0x0F << 26) | (wrt << 16) | imm,           // LUI
        17 => (0x0A << 26) | (rs << 21) | (wrt << 16) | imm, // SLTI
        18 => (rs << 21) | (rt << 16) | 0x18 | (rng.next_u32() & 3), // MULT/MULTU/DIV/DIVU
        19 => (rd << 11) | if rng.next_u32() & 1 == 0 { 0x10 } else { 0x12 }, // MFHI/MFLO
        20 => (rs << 21) | if rng.next_u32() & 1 == 0 { 0x11 } else { 0x13 }, // MTHI/MTLO
        21 => {
            let off = rng.next_u32() & 0xFC;
            let op = match rng.next_u32() % 5 {
                0 => 0x20, // LB
                1 => 0x24, // LBU
                2 => 0x21, // LH
                3 => 0x25, // LHU
                _ => 0x23, // LW
            };
            (op << 26) | (28 << 21) | (wrt << 16) | off
        }
        22 => {
            let off = rng.next_u32() & 0xFC;
            let op = match rng.next_u32() % 3 {
                0 => 0x28, // SB
                1 => 0x29, // SH
                _ => 0x2B, // SW
            };
            (op << 26) | (28 << 21) | (rt << 16) | off
        }
        _ => {
            // GTE data/ctrl/command exercise
            let gte_reg = rng.next_u32() & 31;
            match rng.next_u32() % 4 {
                0 => (0x12 << 26) | (0x04 << 21) | (rt << 16) | (gte_reg << 11), // MTC2
                1 => (0x12 << 26) | (wrt << 16) | (gte_reg << 11),               // MFC2
                2 => (0x12 << 26) | (0x06 << 21) | (rt << 16) | (gte_reg << 11), // CTC2
                _ => {
                    let cmds = [
                        0x4A01_8001, // RTPS
                        0x4A28_0030, // RTPT
                        0x4A49_E012, // MVMVA
                        0x4AE0_0428, // SQR
                        0x4AF6_802E, // AVSZ4
                        0x4AC8_041E, // NCS
                    ];
                    rng.pick(&cmds)
                }
            }
        }
    };
    (word, false)
}

fn run_fuzz_diff(mode: CpuMode, streams: u32) -> Result<(), String> {
    let mut rng = Rng64(0x51A7_C0DE_9E37_79B9);
    let mut total_blocks = 0u64;
    let mut total_insns = 0u64;

    for s in 0..streams {
        let mut sys_ref = System::new_null();
        let mut sys_tst = System::new_null();
        sys_ref.set_cpu_mode(CpuMode::Interpreter);
        sys_tst.set_cpu_mode(mode);

        let base = if s & 1 == 0 {
            0x8001_0000u32
        } else {
            0xA001_0000u32
        };
        let mut in_ds = false;
        for i in 0..FUZZ_INSNS_PER_STREAM {
            let (w, next_ds) = if i + 1 >= FUZZ_INSNS_PER_STREAM {
                (0x0000_0000, false)
            } else {
                gen_fuzz_insn(&mut rng, i, FUZZ_INSNS_PER_STREAM, in_ds)
            };
            in_ds = next_ds;
            let addr = 0x8001_0000 + (i as u32) * 4;
            sys_ref.bus.write32(addr, w).map_err(|e| format!("{e:?}"))?;
            sys_tst.bus.write32(addr, w).map_err(|e| format!("{e:?}"))?;
        }
        // Enable COP2 in SR and anchor $gp (r28) at 0x8002_0000
        for sys in [&mut sys_ref, &mut sys_tst] {
            sys.cpu.cop0.sr = 1 << 30;
            sys.cpu.pc = base;
            sys.cpu.next_pc = base + 4;
            sys.cpu.regs[28] = 0x8002_0000;
        }
        for r in 1..28 {
            let v = rng.next_u32();
            sys_ref.cpu.regs[r] = v;
            sys_tst.cpu.regs[r] = v;
        }
        for i in 0..64u32 {
            let v = rng.next_u32();
            let addr = 0x8002_0000 + i * 4;
            let _ = sys_ref.bus.write32(addr, v);
            let _ = sys_tst.bus.write32(addr, v);
        }

        for step in 0..FUZZ_INSNS_PER_STREAM as u64 {
            if sys_tst.cpu.pc < base || sys_tst.cpu.pc >= base + (FUZZ_INSNS_PER_STREAM as u32) * 4
            {
                break;
            }
            let start_pc = sys_tst.cpu.pc;
            let retired = sys_tst.step_block_for_diff(&mut ());
            assert!(retired >= 1, "step_block_for_diff must retire >= 1 insn");
            for _ in 0..retired {
                sys_ref.step_single_instruction(&mut ());
            }
            let ref_s = CpuDiffState::capture(&sys_ref.cpu);
            let tst_s = CpuDiffState::capture(&sys_tst.cpu);
            let ref_c = sys_ref.scheduler.now();
            let tst_c = sys_tst.scheduler.now();
            if ref_s != tst_s || ref_c != tst_c {
                return Err(format_diff_mismatch(
                    &format!("fuzz stream {s} {}", mode.label()),
                    step,
                    start_pc,
                    retired,
                    (ref_c, &ref_s),
                    (tst_c, &tst_s),
                ));
            }
            total_blocks += 1;
            total_insns += retired;
        }
    }

    eprintln!(
        "[psx-cli] PASS --diff-trace fuzz ({} vs INTERP): {streams} streams, {total_blocks} blocks, {total_insns} insns, 0 divergences",
        mode.label()
    );
    Ok(())
}

fn run_diff_trace(cfg: &CliConfig) -> Result<(), String> {
    if cfg.cpu_mode == CpuMode::Interpreter {
        return Err(
            "--diff-trace requires `--cpu-mode cached` or `--cpu-mode jit` (cannot diff INTERP against itself)"
                .to_string(),
        );
    }

    if let Some(streams) = cfg.fuzz_streams {
        run_fuzz_diff(cfg.cpu_mode, streams)?;
    }

    if cfg.bios_path.is_none() && cfg.exe_path.is_none() {
        return Ok(());
    }

    let mut sys_ref = System::new_headless();
    let mut sys_tst = System::new_headless();
    // Use synchronous disc readers during lockstep diffing to avoid spawning duplicate worker threads
    let _ = load_system(&mut sys_ref, cfg, CpuMode::Interpreter, false, true)?;
    let _ = load_system(&mut sys_tst, cfg, cfg.cpu_mode, false, false)?;

    let mut tty_ref = StdoutTtySink {
        enabled: cfg.show_tty,
    };
    let cycle_limit = if cfg.max_cycles == 0 {
        u64::MAX
    } else {
        cfg.max_cycles
    };
    let mut blocks = 0u64;
    let mut total_insns = 0u64;
    let mut audio_discard = Vec::new();
    let mut last_frame = 0u64;

    loop {
        if let Some(target_frames) = cfg.frames {
            if sys_ref.frame_count() >= target_frames {
                break;
            }
        } else if sys_ref.scheduler.now() >= cycle_limit {
            break;
        }
        if cfg.stop_at_shell
            && sys_ref.cpu.pc == BIOS_SHELL_ENTRY_PC
            && !sys_ref.exe_sideloaded()
            && cfg.exe_path.is_none()
        {
            break;
        }
        if !cfg.pad_events.is_empty() {
            let (mask, _) = active_pad_mask(&cfg.pad_events, sys_ref.scheduler.now(), u64::MAX);
            sys_ref.set_pad_state(PadState::from_bits(mask));
            sys_tst.set_pad_state(PadState::from_bits(mask));
        }

        let start_pc = sys_tst.cpu.pc;
        let retired = sys_tst.step_block_for_diff(&mut ());
        assert!(retired >= 1, "step_block_for_diff must retire >= 1 insn");
        for _ in 0..retired {
            sys_ref.step_single_instruction(&mut tty_ref);
        }

        let ref_s = CpuDiffState::capture(&sys_ref.cpu);
        let tst_s = CpuDiffState::capture(&sys_tst.cpu);
        let ref_c = sys_ref.scheduler.now();
        let tst_c = sys_tst.scheduler.now();
        if ref_s != tst_s || ref_c != tst_c {
            return Err(format_diff_mismatch(
                cfg.cpu_mode.label(),
                blocks,
                start_pc,
                retired,
                (ref_c, &ref_s),
                (tst_c, &tst_s),
            ));
        }

        blocks += 1;
        total_insns += retired;
        let f = sys_ref.frame_count();
        if f != last_frame {
            last_frame = f;
            audio_discard.clear();
            sys_ref.drain_audio_samples(&mut audio_discard);
            audio_discard.clear();
            sys_tst.drain_audio_samples(&mut audio_discard);
        }
    }

    let _ = io::stdout().flush();
    eprintln!(
        "\n[psx-cli] PASS --diff-trace ({} vs INTERP): {blocks} blocks, {total_insns} insns, {} cycles, {} frames, 0 divergences",
        cfg.cpu_mode.label(),
        sys_ref.scheduler.now(),
        sys_ref.frame_count()
    );
    Ok(())
}

fn bench_with_system<G: CliGpu>(mut sys: System<G>, cfg: &CliConfig) -> Result<(), String> {
    let _ = load_system(&mut sys, cfg, cfg.cpu_mode, true, true)?;
    let frames = cfg.frames.unwrap_or(DEFAULT_BENCH_FRAMES).max(1);
    let warmup = cfg.warmup_frames;
    let mut tty = StdoutTtySink {
        enabled: cfg.show_tty,
    };
    let mut audio_scratch = Vec::with_capacity(2_048);

    for _ in 0..warmup {
        sys.step_frame_with_tty(&mut tty);
        audio_scratch.clear();
        sys.drain_audio_samples(&mut audio_scratch);
        sys.bus.gpu.finish_bench_frame();
    }

    let mut frame_ms = Vec::with_capacity(frames as usize);
    let start_cpu_cycles = sys.total_cpu_cycles();
    let start_wall = Instant::now();
    for _ in 0..frames {
        let t0 = Instant::now();
        sys.step_frame_with_tty(&mut tty);
        audio_scratch.clear();
        sys.drain_audio_samples(&mut audio_scratch);
        sys.bus.gpu.finish_bench_frame();
        frame_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    let total_secs = start_wall.elapsed().as_secs_f64().max(1e-9);
    let elapsed_cpu_cycles = sys.total_cpu_cycles().saturating_sub(start_cpu_cycles);

    let sum_ms: f64 = frame_ms.iter().sum();
    let mean_ms = sum_ms / (frames as f64);
    frame_ms.sort_by(|a, b| a.total_cmp(b));
    let p99_idx = ((frames as f64 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(frame_ms.len() - 1);
    let p99_ms = frame_ms[p99_idx];
    let max_ms = *frame_ms.last().unwrap_or(&0.0);
    let fps = (frames as f64) / total_secs;
    let mcyc_s = (elapsed_cpu_cycles as f64) / (total_secs * 1_000_000.0);
    let target = cfg
        .exe_path
        .as_ref()
        .or(cfg.disc_path.as_ref())
        .or(cfg.bios_path.as_ref())
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("bios");

    let _ = io::stdout().flush();
    println!(
        "[bench] target={target} cpu={} renderer={} pgxp={} oc={}% warmup={warmup} frames={frames} | \
         mean={mean_ms:.3} ms | p99={p99_ms:.3} ms | max={max_ms:.3} ms | fps={fps:.1} | mcyc/s={mcyc_s:.2}",
        sys.cpu_mode().label(),
        sys.bus.gpu.renderer_label(),
        if sys.pgxp_enabled() { "on" } else { "off" },
        sys.cpu_overclock_pct(),
    );
    Ok(())
}

fn run_with_system<G: CliGpu>(mut sys: System<G>, cfg: &CliConfig) -> Result<(), String> {
    let memcard_created = load_system(&mut sys, cfg, cfg.cpu_mode, true, true)?;

    let mut tty_sink = StdoutTtySink {
        enabled: cfg.show_tty,
    };
    let capture_wav = cfg.dump_wav.is_some();
    let mut wav_samples: Vec<(i16, i16)> = Vec::new();
    let mut audio_discard: Vec<(i16, i16)> = Vec::new();

    if cfg.verify_savestate {
        let total_frames = cfg.frames.unwrap_or(60).max(4);
        let split_frame = total_frames / 2;
        let after_frames = total_frames - split_frame;

        while sys.frame_count() < split_frame {
            sys.step_frame_with_tty(&mut tty_sink);
            if capture_wav {
                sys.drain_audio_samples(&mut wav_samples);
            } else {
                audio_discard.clear();
                sys.drain_audio_samples(&mut audio_discard);
            }
        }
        sys.bus.gpu.sync_before_save();
        let saved_blob = sys
            .save_state()
            .map_err(|e| format!("save_state failed: {e}"))?;
        let save_frame = sys.frame_count();
        let save_cycle = sys.scheduler.now();

        for _ in 0..after_frames {
            sys.step_frame_with_tty(&mut tty_sink);
            if capture_wav {
                sys.drain_audio_samples(&mut wav_samples);
            } else {
                audio_discard.clear();
                sys.drain_audio_samples(&mut audio_discard);
            }
        }
        sys.bus.gpu.sync_before_save();
        let expected_hash = sys.state_hash_crc32();
        let expected_cycle = sys.scheduler.now();

        sys.load_state(&saved_blob)
            .map_err(|e| format!("load_state failed: {e}"))?;
        for _ in 0..after_frames {
            sys.step_frame();
            audio_discard.clear();
            sys.drain_audio_samples(&mut audio_discard);
        }
        sys.bus.gpu.sync_before_save();
        let actual_hash = sys.state_hash_crc32();
        let actual_cycle = sys.scheduler.now();

        if actual_hash != expected_hash || actual_cycle != expected_cycle {
            return Err(format!(
                "SAVE-STATE DETERMINISM MISMATCH after reloading frame {save_frame}: expected hash=0x{expected_hash:08X} (cyc {expected_cycle}), got hash=0x{actual_hash:08X} (cyc {actual_cycle})"
            ));
        }
        eprintln!(
            "[psx-cli] PASS --verify-savestate ({} {}): saved {} bytes at frame {save_frame} (cyc {save_cycle}), +{after_frames} frames matched bit-identically (state CRC32=0x{actual_hash:08X})",
            sys.cpu_mode().label(),
            sys.bus.gpu.renderer_label(),
            saved_blob.len()
        );
    }

    let stop_reason = if cfg.verify_savestate {
        StepStopReason::CompletedSlice
    } else if let Some(target_frames) = cfg.frames {
        let mut reason = StepStopReason::CompletedSlice;
        while sys.frame_count() < target_frames {
            if !cfg.pad_events.is_empty() {
                let now = sys.scheduler.now();
                let (mask, _) = active_pad_mask(&cfg.pad_events, now, u64::MAX);
                sys.set_pad_state(PadState::from_bits(mask));
            }
            if cfg.stop_at_shell {
                let next_cycle = sys
                    .scheduler
                    .next_event_cycle()
                    .max(sys.scheduler.now().saturating_add(1));
                reason = sys.run_until_cycle(next_cycle, true, &mut tty_sink);
                if reason == StepStopReason::ReachedShell {
                    break;
                }
            } else {
                sys.step_frame_with_tty(&mut tty_sink);
            }
            if capture_wav {
                sys.drain_audio_samples(&mut wav_samples);
            } else {
                audio_discard.clear();
                sys.drain_audio_samples(&mut audio_discard);
            }
        }
        reason
    } else {
        let cycle_limit = if cfg.max_cycles == 0 {
            u64::MAX
        } else {
            cfg.max_cycles
        };
        if cfg.pad_events.is_empty() && !capture_wav {
            sys.run_until_cycle(cycle_limit, cfg.stop_at_shell, &mut tty_sink)
        } else {
            let mut reason = StepStopReason::MaxCyclesReached;
            while sys.scheduler.now() < cycle_limit {
                let now = sys.scheduler.now();
                let (active_mask, mut next_edge) =
                    active_pad_mask(&cfg.pad_events, now, cycle_limit);
                if capture_wav {
                    next_edge = next_edge.min(now.saturating_add(AUDIO_DRAIN_CHUNK_CYCLES));
                }
                if !cfg.pad_events.is_empty() {
                    sys.set_pad_state(PadState::from_bits(active_mask));
                }
                reason = sys.run_until_cycle(next_edge, cfg.stop_at_shell, &mut tty_sink);
                if capture_wav {
                    sys.drain_audio_samples(&mut wav_samples);
                }
                if reason == StepStopReason::ReachedShell {
                    break;
                }
            }
            reason
        }
    };

    let _ = io::stdout().flush();

    if let Some(mc_path) = &cfg.memcard_path
        && (memcard_created || sys.memcard(0).is_dirty())
    {
        if let Some(parent) = mc_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory `{}`: {e}", parent.display()))?;
        }
        fs::write(mc_path, sys.memcard(0).data())
            .map_err(|e| format!("failed to save memcard `{}`: {e}", mc_path.display()))?;
        sys.memcard_mut(0).clear_dirty();
        eprintln!(
            "[psx-cli] Saved 128 KB Memory Card -> {}",
            mc_path.display()
        );
    }

    if cfg.trace_len > 0 {
        dump_trace(&sys);
    }

    if let Some(wav_path) = &cfg.dump_wav {
        sys.drain_audio_samples(&mut wav_samples);
        write_stereo_wav_44100(wav_path, &wav_samples)?;
        let peak = wav_samples.iter().fold(0i32, |acc, &(l, r)| {
            acc.max(i32::from(l).abs()).max(i32::from(r).abs())
        });
        let nonzero = wav_samples
            .iter()
            .filter(|&&(l, r)| l != 0 || r != 0)
            .count();
        eprintln!(
            "[psx-cli] Saved WAV ({} stereo samples @ 44.1 kHz, {nonzero} non-silent, peak={peak}) -> {}",
            wav_samples.len(),
            wav_path.display()
        );
    }

    let (info, out_w, out_h, frame_rgba) = sys.bus.gpu.read_display_rgba8_cli();
    let frame_crc = crc32_bytes(&frame_rgba);

    if let Some(frame_path) = &cfg.dump_frame {
        write_rgba_png(frame_path, out_w, out_h, &frame_rgba)?;
        eprintln!(
            "[psx-cli] Saved display frame {out_w}x{out_h} -> {} (CRC32=0x{frame_crc:08X})",
            frame_path.display()
        );
    }

    if let Some(vram_path) = &cfg.dump_vram {
        let mut vram_rgba = vec![0u8; VRAM_PIXELS * 4];
        sys.bus.gpu.read_vram_rgba8_cli(&mut vram_rgba);
        let vram_crc = crc32_bytes(&vram_rgba);
        write_rgba_png(vram_path, VRAM_WIDTH as u32, VRAM_HEIGHT as u32, &vram_rgba)?;
        eprintln!(
            "[psx-cli] Saved full VRAM 1024x512 -> {} (CRC32=0x{vram_crc:08X})",
            vram_path.display()
        );
    }

    let depth_label = match info.depth {
        DisplayDepth::Bits15 => "15bpp",
        DisplayDepth::Bits24 => "24bpp",
    };
    let std_label = match info.standard {
        DisplayStandard::Ntsc => "NTSC",
        DisplayStandard::Pal => "PAL",
    };
    eprintln!(
        "\n[psx-cli] Stopped ({stop_reason:?}) [{} | {} | PGXP {}] at cycle={} frames={} PC=0x{:08X} POST=0x{:X} | Display {}x{} ({depth_label} {std_label}) out={out_w}x{out_h} CRC32=0x{frame_crc:08X}",
        sys.cpu_mode().label(),
        sys.bus.gpu.renderer_label(),
        if sys.pgxp_enabled() { "ON" } else { "OFF" },
        sys.scheduler.now(),
        sys.frame_count(),
        sys.cpu.pc,
        sys.bus.post_code(),
        info.width,
        info.height,
    );
    Ok(())
}

fn dispatch(cfg: CliConfig) -> Result<(), String> {
    if cfg.diff_trace {
        return run_diff_trace(&cfg);
    }

    match cfg.renderer {
        RendererKind::Sw => {
            let sys = System::new_headless();
            if cfg.is_bench {
                bench_with_system(sys, &cfg)
            } else {
                run_with_system(sys, &cfg)
            }
        }
        RendererKind::Wgpu => {
            let gpu = WgpuGpu::new_headless(WgpuConfig {
                scale: cfg.scale,
                true_color: cfg.true_color,
                bilinear: cfg.bilinear,
                hardware_enabled: true,
            })?;
            let sys = System::new(gpu);
            if cfg.is_bench {
                bench_with_system(sys, &cfg)
            } else {
                run_with_system(sys, &cfg)
            }
        }
    }
}

fn main() -> ExitCode {
    match CliConfig::parse_args().and_then(dispatch) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
