# Engineering Guardrails & Architecture Guide (`AGENTS.md`)

Primary specification: [`docs/ps1_emulator_blueprint.md`](docs/ps1_emulator_blueprint.md).

All contributors and AI agents working in this repository MUST enforce the following invariants without exception:

## 1. Hard Architectural & Safety Invariants

- **Strict `no_std` Core Isolation:** `crates/psx-core` must always compile with `#![cfg_attr(not(feature = "std"), no_std)]` and `extern crate alloc;`. Never add OS, filesystem, wall-clock, thread, audio driver, or windowing dependencies to `psx-core`. Verify with `cargo check -p psx-core --no-default-features`.
- **Zero `unsafe` in Phases 1–3:** `crates/psx-core/src/lib.rs` enforces `#![forbid(unsafe_code)]`. Any future JIT or SIMD `unsafe` blocks (Phase 4+) must live in dedicated, feature-gated crates/modules with explicit `// SAFETY:` proofs.
- **Single Master Clock & Bounded Scheduler:** All hardware subsystems step from the single monotonic 33.8688 MHz `EventScheduler` (`MASTER_CLOCK_HZ = 33_868_800`, `MAX_EVENTS = 32`, `MAX_CPU_SLICE_CYCLES = 128`). Never use unbounded queues, unbounded loops, or unbounded recursion.
- **Zero-Allocation, Zero-`dyn` Hot Paths:** Forbid heap allocations (`Vec::push`, `Box::new`, `format!`) and dynamic dispatch (`dyn Trait`) inside `Cpu::step_instruction`, `Bus` read/write paths, `Gte::execute`, `SoftwareGpu` rasterization, and `System::step_frame`. Use monomorphized generics (`System<G: GpuBackend>`).
- **Assert Hardware Invariants:** Maintain side-effect-free `debug_assert!` / `assert!` preconditions and postconditions on state transitions (e.g., `regs[0] == 0` before and after every instruction, aligned bus word accesses, monotonic scheduler timestamps).

## 2. Clean-Room & Legal Hygiene

- **Workspace License:** `MPL-2.0` (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
- **Zero Proprietary Assets:** Never commit Sony BIOS ROMs (`scph*.bin`) or commercial game binaries/ISOs. Local test files belong exclusively in gitignored `local/bios/` and `local/test_roms/`.
- **Clean-Room Reference Rule:** Never copy or adapt code from post-September-2024 DuckStation (`CC BY-NC-ND 4.0`). Base hardware implementations on [PSX-SPX](https://psx-spx.consoledev.net/), PCSX-Redux `OpenBIOS` (MIT), and bare-metal hardware test suites.

## 3. Mandatory Verification Gate Before Committing

Every change must pass all four checks cleanly:
1. `cargo fmt --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace`
4. `cargo check -p psx-core --no-default-features`

## 4. Phase Milestone & Gate Status

- **Phase 1 — Complete (100% Pass):** R3000A CPU, COP0 (`BPC`/`BDA`/`DCIC`/exceptions/`RFE`), asynchronous GTE (`COP2`) + Sony UNR table, `EventScheduler`, Physical Bus, `PS-X EXE` sideloader, `psx-cli`. Verified 100% pass on `OpenBIOS` (`0x8003_0000` shell boot) and Amidog `psxtest_cpu.exe` (`Result: 00000101`), `psxtest_cpx.exe` (`Result: 00000101`), and `psxtest_gte.exe` (`Result: 00001111`, 0 errors across all 22 official opcodes + 256 `MVMVA` variants and cycle-exact timing).
- **Phase 2 — Complete (All Gates Green):** 1 MB VRAM `SoftwareGpu` (`GP0`/`GP1`, 16-word FIFO, NTSC/PAL scanline + HBlank/VBlank timing, bit-exact 1× software rasterizer with CLUT/blend/Bayer dither/mask/15+24bpp scanout), complete 7-channel `DmaController` (`DPCR`/`DICR` edge-triggered `IRQ3`, `DMA6` OTC, `DMA2` Burst/Block/bounded Linked-List), complete Root Counters `Timers 0–2` (Dotclock/HBlank/`SysClock÷8`, sync/gate modes `0..3`, `IRQ4..6`), extracted baud-accurate `Sio0Pad` (`0x5A41` + `PadState`), `psx-cli` PNG frame/VRAM dumper + CRC32 hashing, and `psx-app-desktop` (`winit` + `wgpu` 4:3 desktop shell). Verified against `JaCzekanski/ps1-tests` (`gpu/`, `dma/`, `timers/`, `input/pad`), `PeterLemon/PSX` visual GPU/3D demos, `OpenBIOS` 480i boot screen, and Amidog `psxtest_cpu`/`psxtest_cpx` regression suites.
- **Phase 3 — Complete (All Gates Green):** Full `Spu` (512 KB SPU RAM, 24 voices @ 44.1 kHz, Sony 4-bit ADPCM, 512-entry 4-tap Gaussian interpolation, ADSR + sweep volumes, 15-bit LFSR noise, pitch modulation, 22.05 kHz hardware reverb, capture buffers, scheduled `DMA4`, exact `IRQ9` comparator including muted active voices), `CdRom` controller (68HC05 FSM, 4-bank MMIO, strict two-stage interrupt queuing, `DMA3`, Mode 2 Form 2 XA-ADPCM + 28-tap zigzag FIR upsampler, CD-DA playback, LibCrypt `.sbi` Subchannel Q retention, runtime disc swap) + `psx-disc` crate (multi-track `BIN/CUE`, `ISO`, `CHD` v5 with 64-hunk LRU cache, `.m3u`, `.sbi`), `Mdec` (Cmd 1–3, exact RLE `k < 63` termination, two-pass integer IDCT, YCbCr→RGB15/24 + 4/8-bit mono, `DMA0`/`DMA1`, scheduled busy timing), `Sio0` Port 1/2 + DualShock (`0x5A73`, Config Mode `0x43`, rumble mapping `0x4D`) + 128 KB Memory Cards (`0x81`, XOR checksum, dirty tracking, exact `FLAG.3` fresh-card semantics), versioned CRC-32 `postcard` `savestate`, `psx-cli` (`--disc`, `--memcard`, `--dump-wav`, `--verify-savestate`), and `psx-app-desktop` (`cpal` + `rtrb` ±0.3% DRC Cubic Hermite audio, `--disc`, `--memcard`, `F5`/`F7`/`F8`/`F9` quick-save/load/undo/disc-swap). Verified against `JaCzekanski/ps1-tests` (`spu/memory-transfer` 9/9, `spu/test`, `spu/stereo`, `dma/dpcr` full SPU RAM readback, `cdrom/timing`, `cdrom/getloc`, `mdec/frame-15bit-dma` 20/20, `mdec/frame-24bit-dma` 20/20, `mdec/4bit`, `mdec/8bit`), `PeterLemon/PSX` SPU (`PlayADPCMSample`, `PlaySong`) & MDEC (`DCTBlockDecodeCLUT8BPP`) demos, native `OpenBIOS` ISO-9660 `SYSTEM.CNF` → `MAIN.EXE` CD boot via `CdRom` + `DMA3`, bit-identical `--verify-savestate` round-trip, and full Phase 1–2 regressions (`psxtest_cpu`, `psxtest_cpx`, `timers`, `gpu/gp0-e1`, `gpu/mask-bit`, `input/pad`).
