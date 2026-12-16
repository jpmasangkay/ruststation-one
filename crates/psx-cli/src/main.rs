use psx_core::{
    DisplayDepth, DisplayStandard, PadState, PsxExe, StepStopReason, System, TtySink, VRAM_HEIGHT,
    VRAM_PIXELS, VRAM_WIDTH, crc32_bytes, pad_buttons,
};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const DEFAULT_MAX_CYCLES: u64 = 250_000_000;
const PAD_CHUNK_CYCLES: u64 = 1_000_000;

#[derive(Copy, Clone, Debug)]
struct PadEvent {
    mask: u16,
    start_cycle: u64,
    end_cycle: u64,
}

fn parse_button_name(name: &str) -> Result<u16, String> {
    match name.to_ascii_lowercase().as_str() {
        "select" => Ok(pad_buttons::SELECT),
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

struct CliConfig {
    bios_path: Option<PathBuf>,
    exe_path: Option<PathBuf>,
    exe_args: Vec<String>,
    show_tty: bool,
    trace_len: usize,
    max_cycles: u64,
    frames: Option<u64>,
    dump_frame: Option<PathBuf>,
    dump_vram: Option<PathBuf>,
    stop_at_shell: bool,
    pad_events: Vec<PadEvent>,
}

impl CliConfig {
    fn parse_args() -> Result<Self, String> {
        let mut bios_path = None;
        let mut exe_path = None;
        let mut exe_args = Vec::new();
        let mut show_tty = false;
        let mut trace_len = 0usize;
        let mut max_cycles = DEFAULT_MAX_CYCLES;
        let mut frames = None;
        let mut dump_frame = None;
        let mut dump_vram = None;
        let mut stop_at_shell = false;
        let mut pad_events = Vec::new();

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
                "--exe-arg" => {
                    let val = args.next().ok_or("--exe-arg requires an argument string")?;
                    exe_args.push(val);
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
                "--dump-frame" => {
                    let val = args.next().ok_or("--dump-frame requires a PNG file path")?;
                    dump_frame = Some(PathBuf::from(val));
                }
                "--dump-vram" => {
                    let val = args.next().ok_or("--dump-vram requires a PNG file path")?;
                    dump_vram = Some(PathBuf::from(val));
                }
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

        if bios_path.is_none() && exe_path.is_none() {
            return Err(
                "must provide at least `--bios <path>` or `--exe <path>` (pass `--help` for usage)"
                    .to_string(),
            );
        }

        Ok(Self {
            bios_path,
            exe_path,
            exe_args,
            show_tty,
            trace_len,
            max_cycles,
            frames,
            dump_frame,
            dump_vram,
            stop_at_shell,
            pad_events,
        })
    }
}

fn print_usage() {
    println!(
        "psx-cli — Headless PlayStation 1 Runner, Frame Dumper & Hardware Test Harness\n\n\
         USAGE:\n  \
           psx-cli [OPTIONS]\n\n\
         OPTIONS:\n  \
           --bios <path>               Load a 512 KB PS1 BIOS ROM (OpenBIOS or retail scph*.bin)\n  \
           --exe <path>                Sideload a PS-X EXE (at 0x80030000 shell hook, or directly if no --bios)\n  \
           --exe-arg <str>             Pass a PS-X loader argv string via Scratchpad 0x1F800000 (repeatable)\n  \
           --tty                       Stream guest BIOS/DUART TTY output live to stdout\n  \
           --trace <n>                 Record and dump the last <n> instructions on exit\n  \
           --frames <n>                Run for exactly <n> GPU frames before halting/dumping\n  \
           --max-cycles <n>            Maximum 33.8688 MHz cycles (0 = unbounded, default: {DEFAULT_MAX_CYCLES})\n  \
           --dump-frame <path.png>     Save active display framebuffer scanout as a PNG image\n  \
           --dump-vram <path.png>      Save full 1024x512 15-bit VRAM contents as a PNG image\n  \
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

fn dump_trace(sys: &System) {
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

fn run(cfg: CliConfig) -> Result<(), String> {
    let mut sys = System::new_headless();
    if cfg.trace_len > 0 {
        sys.enable_trace(cfg.trace_len);
    }
    if !cfg.exe_args.is_empty() {
        sys.set_exe_args(cfg.exe_args);
    }

    if let Some(bios_file) = &cfg.bios_path {
        let bios_bytes = fs::read(bios_file)
            .map_err(|e| format!("failed to read BIOS `{}`: {e}", bios_file.display()))?;
        sys.load_bios(&bios_bytes)
            .map_err(|e| format!("invalid BIOS `{}`: {e}", bios_file.display()))?;
    } else {
        sys.install_biosless_kernel_stub();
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

    let mut tty_sink = StdoutTtySink {
        enabled: cfg.show_tty,
    };

    let stop_reason = if let Some(target_frames) = cfg.frames {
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
        }
        reason
    } else {
        let cycle_limit = if cfg.max_cycles == 0 {
            u64::MAX
        } else {
            cfg.max_cycles
        };
        if cfg.pad_events.is_empty() {
            sys.run_until_cycle(cycle_limit, cfg.stop_at_shell, &mut tty_sink)
        } else {
            let mut reason = StepStopReason::MaxCyclesReached;
            while sys.scheduler.now() < cycle_limit {
                let now = sys.scheduler.now();
                let (active_mask, next_edge) = active_pad_mask(&cfg.pad_events, now, cycle_limit);
                sys.set_pad_state(PadState::from_bits(active_mask));
                reason = sys.run_until_cycle(next_edge, cfg.stop_at_shell, &mut tty_sink);
                if reason == StepStopReason::ReachedShell {
                    break;
                }
            }
            reason
        }
    };

    let _ = io::stdout().flush();

    if cfg.trace_len > 0 {
        dump_trace(&sys);
    }

    // Always scan out active display for deterministic CRC32 reporting (and optional PNG dump)
    let info = sys.display_info();
    let mut frame_rgba = vec![0u8; info.rgba8_byte_len()];
    let info = sys.render_display_rgba8(&mut frame_rgba);
    let frame_crc = crc32_bytes(&frame_rgba);

    if let Some(frame_path) = &cfg.dump_frame {
        write_rgba_png(frame_path, info.width, info.height, &frame_rgba)?;
        eprintln!(
            "[psx-cli] Saved display frame {}x{} -> {} (CRC32=0x{frame_crc:08X})",
            info.width,
            info.height,
            frame_path.display()
        );
    }

    if let Some(vram_path) = &cfg.dump_vram {
        let mut vram_rgba = vec![0u8; VRAM_PIXELS * 4];
        sys.render_vram_rgba8(&mut vram_rgba);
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
        "\n[psx-cli] Stopped ({stop_reason:?}) at cycle={} frames={} PC=0x{:08X} POST=0x{:X} | Display {}x{} ({depth_label} {std_label}) CRC32=0x{frame_crc:08X}",
        sys.scheduler.now(),
        sys.frame_count(),
        sys.cpu.pc,
        sys.bus.post_code(),
        info.width,
        info.height,
    );
    Ok(())
}

fn main() -> ExitCode {
    match CliConfig::parse_args().and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
