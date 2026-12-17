use psx_core::{
    DisplayDepth, DisplayStandard, MEMCARD_BYTES, PadState, PsxExe, StepStopReason, System,
    TtySink, VRAM_HEIGHT, VRAM_PIXELS, VRAM_WIDTH, crc32_bytes, pad_buttons,
};
use psx_disc::open_disc_set;
use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const DEFAULT_MAX_CYCLES: u64 = 250_000_000;
const PAD_CHUNK_CYCLES: u64 = 1_000_000;
const AUDIO_DRAIN_CHUNK_CYCLES: u64 = 500_000;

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

struct CliConfig {
    bios_path: Option<PathBuf>,
    exe_path: Option<PathBuf>,
    disc_path: Option<PathBuf>,
    memcard_path: Option<PathBuf>,
    exe_args: Vec<String>,
    show_tty: bool,
    trace_len: usize,
    max_cycles: u64,
    frames: Option<u64>,
    dump_frame: Option<PathBuf>,
    dump_vram: Option<PathBuf>,
    dump_wav: Option<PathBuf>,
    verify_savestate: bool,
    stop_at_shell: bool,
    pad_events: Vec<PadEvent>,
}

impl CliConfig {
    fn parse_args() -> Result<Self, String> {
        let mut bios_path = None;
        let mut exe_path = None;
        let mut disc_path = None;
        let mut memcard_path = None;
        let mut exe_args = Vec::new();
        let mut show_tty = false;
        let mut trace_len = 0usize;
        let mut max_cycles = DEFAULT_MAX_CYCLES;
        let mut frames = None;
        let mut dump_frame = None;
        let mut dump_vram = None;
        let mut dump_wav = None;
        let mut verify_savestate = false;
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

        if bios_path.is_none() && exe_path.is_none() {
            return Err(
                "must provide at least `--bios <path>` or `--exe <path>` (pass `--help` for usage)"
                    .to_string(),
            );
        }

        Ok(Self {
            bios_path,
            exe_path,
            disc_path,
            memcard_path,
            exe_args,
            show_tty,
            trace_len,
            max_cycles,
            frames,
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
        "psx-cli — Headless PlayStation 1 Runner, Frame/WAV Dumper & Hardware Test Harness\n\n\
         USAGE:\n  \
           psx-cli [OPTIONS]\n\n\
         OPTIONS:\n  \
           --bios <path>               Load a 512 KB PS1 BIOS ROM (OpenBIOS or retail scph*.bin)\n  \
           --exe <path>                Sideload a PS-X EXE (at 0x80030000 shell hook, or directly if no --bios)\n  \
           --disc <path>               Boot a CD-ROM image (.cue, .iso, .chd, .bin, or .m3u)\n  \
           --memcard <path.mcd>        Mount/create a 128 KB Memory Card in Slot 1 and flush writes on exit\n  \
           --exe-arg <str>             Pass a PS-X loader argv string via Scratchpad 0x1F800000 (repeatable)\n  \
           --tty                       Stream guest BIOS/DUART TTY output live to stdout\n  \
           --trace <n>                 Record and dump the last <n> instructions on exit\n  \
           --frames <n>                Run for exactly <n> GPU frames before halting/dumping\n  \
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
        .map_err(|e| e.to_string())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())
        .map_err(|e| e.to_string())?; // PCM format = 1
    w.write_all(&2u16.to_le_bytes())
        .map_err(|e| e.to_string())?; // Stereo = 2 channels
    w.write_all(&44_100u32.to_le_bytes())
        .map_err(|e| e.to_string())?; // Sample rate = 44,100 Hz
    w.write_all(&(44_100u32 * 4).to_le_bytes())
        .map_err(|e| e.to_string())?; // Byte rate
    w.write_all(&4u16.to_le_bytes())
        .map_err(|e| e.to_string())?; // Block align
    w.write_all(&16u16.to_le_bytes())
        .map_err(|e| e.to_string())?; // Bits per sample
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

    if let Some(disc_file) = &cfg.disc_path {
        let (_set, disc) = open_disc_set(disc_file)?;
        eprintln!(
            "[psx-cli] Mounted disc `{}` ({} tracks, {} sectors, {:?})",
            disc_file.display(),
            disc.track_count(),
            disc.total_sectors(),
            disc.region()
        );
        sys.insert_disc(disc);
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

    let mut tty_sink = StdoutTtySink {
        enabled: cfg.show_tty,
    };
    let capture_wav = cfg.dump_wav.is_some();
    let mut wav_samples: Vec<(i16, i16)> = Vec::new();

    if cfg.verify_savestate {
        let total_frames = cfg.frames.unwrap_or(60).max(4);
        let split_frame = total_frames / 2;
        let after_frames = total_frames - split_frame;

        while sys.frame_count() < split_frame {
            sys.step_frame_with_tty(&mut tty_sink);
            if capture_wav {
                sys.drain_audio_samples(&mut wav_samples);
            }
        }
        let saved_blob = sys
            .save_state()
            .map_err(|e| format!("save_state failed: {e}"))?;
        let save_frame = sys.frame_count();
        let save_cycle = sys.scheduler.now();

        for _ in 0..after_frames {
            sys.step_frame_with_tty(&mut tty_sink);
            if capture_wav {
                sys.drain_audio_samples(&mut wav_samples);
            }
        }
        let expected_hash = sys.state_hash_crc32();
        let expected_cycle = sys.scheduler.now();

        sys.load_state(&saved_blob)
            .map_err(|e| format!("load_state failed: {e}"))?;
        for _ in 0..after_frames {
            sys.step_frame();
        }
        let actual_hash = sys.state_hash_crc32();
        let actual_cycle = sys.scheduler.now();

        if actual_hash != expected_hash || actual_cycle != expected_cycle {
            return Err(format!(
                "SAVE-STATE DETERMINISM MISMATCH after reloading frame {save_frame}: expected hash=0x{expected_hash:08X} (cyc {expected_cycle}), got hash=0x{actual_hash:08X} (cyc {actual_cycle})"
            ));
        }
        eprintln!(
            "[psx-cli] PASS --verify-savestate: saved {} bytes at frame {save_frame} (cyc {save_cycle}), +{after_frames} frames matched bit-identically (state CRC32=0x{actual_hash:08X})",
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
