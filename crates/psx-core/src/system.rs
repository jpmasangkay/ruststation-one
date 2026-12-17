use crate::bus::{Bus, GpuBackend, NullGpu, RAM_BYTES};
#[cfg(feature = "jit")]
use crate::cpu::jit::JitEngine;
use crate::cpu::{CachedInterpreter, Cpu, CpuMode};
use crate::disc::DiscSource;
use crate::exe::{BIOS_SHELL_ENTRY_PC, PsxExe};
use crate::gamedb::{GameDbEntry, VramReadbackMode, detect_disc_serial, lookup_gamedb};
use crate::gpu::{DisplayInfo, SoftwareGpu};
use crate::savestate::{
    SaveStateError, compute_state_hash_crc32, decode_savestate, encode_savestate,
};
use crate::scheduler::{
    EventKind, EventScheduler, MAX_CPU_SLICE_CYCLES, NTSC_CYCLES_PER_FRAME, ScheduledEvent,
};
use crate::sio0::{ControllerKind, MemoryCard, PadState, RumbleState};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

pub const MAX_TRACE_CAPACITY: usize = 1_048_576;

/// Sink trait for capturing BIOS TTY stdout and Expansion 2 debug characters without `std`.
pub trait TtySink {
    fn on_tty_byte(&mut self, byte: u8);
}

impl TtySink for () {
    #[inline(always)]
    fn on_tty_byte(&mut self, _byte: u8) {}
}

impl TtySink for Vec<u8> {
    #[inline]
    fn on_tty_byte(&mut self, byte: u8) {
        self.push(byte);
    }
}

/// Snapshot of a single executed instruction stored inside the bounded trace ring buffer.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TraceEntry {
    pub cycle: u64,
    pub pc: u32,
    pub opcode: u32,
    pub v0: u32,
    pub a0: u32,
    pub sp: u32,
    pub ra: u32,
}

/// Pre-allocated circular trace buffer (zero heap allocations during stepping).
#[derive(Clone, Debug)]
pub struct TraceRingBuffer {
    entries: Vec<TraceEntry>,
    capacity: usize,
    head: usize,
    count: usize,
}

impl TraceRingBuffer {
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.min(MAX_TRACE_CAPACITY);
        Self {
            entries: vec![TraceEntry::default(); cap],
            capacity: cap,
            head: 0,
            count: 0,
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.capacity > 0
    }

    #[inline]
    pub fn push(&mut self, entry: TraceEntry) {
        if self.capacity == 0 {
            return;
        }
        self.entries[self.head] = entry;
        self.head = (self.head + 1) % self.capacity;
        if self.count < self.capacity {
            self.count += 1;
        }
    }

    /// Returns recorded trace entries in chronological order (oldest to newest).
    #[must_use]
    pub fn snapshot_chronological(&self) -> Vec<TraceEntry> {
        let mut out = Vec::with_capacity(self.count);
        if self.count == 0 {
            return out;
        }
        let start = if self.count < self.capacity {
            0
        } else {
            self.head
        };
        for i in 0..self.count {
            let idx = (start + i) % self.capacity;
            out.push(self.entries[idx]);
        }
        out
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StepStopReason {
    CompletedSlice,
    ReachedShell,
    MaxCyclesReached,
}

pub struct System<G: GpuBackend = SoftwareGpu> {
    pub cpu: Cpu,
    pub bus: Bus<G>,
    pub scheduler: EventScheduler,
    cpu_mode: CpuMode,
    cached: CachedInterpreter,
    #[cfg(feature = "jit")]
    jit: JitEngine,
    cpu_overclock_pct: u16,
    user_overclock_override: bool,
    overclock_cycle_rem: u64,
    total_cpu_cycles: u64,
    detected_serial: Option<String>,
    active_gamedb: Option<&'static GameDbEntry>,
    frame_count: u64,
    pending_exe: Option<PsxExe>,
    exe_args: Vec<String>,
    exe_sideloaded: bool,
    trace: TraceRingBuffer,
}

impl System<SoftwareGpu> {
    /// Creates a Phase 2 PlayStation 1 system backed by the bit-exact 1x `SoftwareGpu`.
    #[must_use]
    pub fn new_headless() -> Self {
        Self::new(SoftwareGpu::new())
    }
}

impl System<NullGpu> {
    /// Creates a lightweight CPU/GTE-only system using `NullGpu` (no 1 MB VRAM allocation).
    #[must_use]
    pub fn new_null() -> Self {
        Self::new(NullGpu::new())
    }
}

impl<G: GpuBackend> System<G> {
    #[must_use]
    pub fn new(gpu: G) -> Self {
        let mut bus = Bus::new(gpu);
        let mut scheduler = EventScheduler::new();
        let first_hblank = bus.gpu.next_hblank_start_cycles();
        scheduler.schedule(first_hblank, EventKind::GpuHblankStart);
        let first_spu = bus.spu.catchup_period_cycles();
        scheduler.schedule(first_spu, EventKind::SpuCatchUp);
        Self {
            cpu: Cpu::new_reset(),
            bus,
            scheduler,
            cpu_mode: CpuMode::Interpreter,
            cached: CachedInterpreter::new(),
            #[cfg(feature = "jit")]
            jit: JitEngine::new(),
            cpu_overclock_pct: 100,
            user_overclock_override: false,
            overclock_cycle_rem: 0,
            total_cpu_cycles: 0,
            detected_serial: None,
            active_gamedb: None,
            frame_count: 0,
            pending_exe: None,
            exe_args: Vec::new(),
            exe_sideloaded: false,
            trace: TraceRingBuffer::with_capacity(0),
        }
    }

    /// Selects the active CPU execution tier (`Interpreter`, `Cached`, or `Jit`).
    pub fn set_cpu_mode(&mut self, mode: CpuMode) {
        if self.cpu_mode != mode {
            self.cpu_mode = mode;
            self.clear_cpu_caches();
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn cpu_mode(&self) -> CpuMode {
        self.cpu_mode
    }

    /// Configures CPU clock scaling (`100..=500` %) while keeping SPU @ 44.1 kHz and GPU VBlank fixed.
    pub fn set_cpu_overclock_pct(&mut self, pct: u16) {
        self.cpu_overclock_pct = pct.clamp(100, 500);
        self.user_overclock_override = true;
    }

    #[inline(always)]
    #[must_use]
    pub const fn cpu_overclock_pct(&self) -> u16 {
        self.cpu_overclock_pct
    }

    /// Total raw CPU cycles executed (including overclock multiplier, for `Mcyc/s` benchmarks).
    #[inline(always)]
    #[must_use]
    pub const fn total_cpu_cycles(&self) -> u64 {
        self.total_cpu_cycles
    }

    /// Configures data-only CD-ROM read speedup (`1..=10`; never speeds up XA-ADPCM or CD-DA).
    pub fn set_cd_read_speedup(&mut self, speedup: u8) {
        self.bus.cdrom.set_read_speedup(speedup);
    }

    fn clear_cpu_caches(&mut self) {
        self.cached.clear();
        #[cfg(feature = "jit")]
        self.jit.clear();
    }

    /// Enables or disables PGXP floating-point vertex shadow tracking.
    pub fn set_pgxp_enabled(&mut self, enabled: bool) {
        self.bus.pgxp.set_enabled(enabled);
        self.clear_cpu_caches();
    }

    #[inline(always)]
    #[must_use]
    pub const fn pgxp_enabled(&self) -> bool {
        self.bus.pgxp.is_enabled()
    }

    /// Returns the normalized serial (`XXXX-00000`) detected from the mounted disc's `SYSTEM.CNF`.
    #[inline(always)]
    #[must_use]
    pub fn detected_serial(&self) -> Option<&str> {
        self.detected_serial.as_deref()
    }

    /// Returns the active compiled `GameDbEntry` for the currently mounted disc, if matched.
    #[inline(always)]
    #[must_use]
    pub const fn active_gamedb(&self) -> Option<&'static GameDbEntry> {
        self.active_gamedb
    }

    fn apply_gamedb_for_disc(&mut self, disc: &mut dyn DiscSource) {
        let serial = detect_disc_serial(disc);
        let entry = serial.as_deref().and_then(lookup_gamedb);
        self.detected_serial = serial;
        self.active_gamedb = entry;

        if let Some(e) = entry {
            self.bus
                .cdrom
                .set_disable_speedup_on_xa_str(e.disable_cd_speedup_on_xa_str);
            self.bus.pgxp.set_disable_2d(e.disable_pgxp_2d);
            self.bus.gpu.set_pgxp_disable_2d(e.disable_pgxp_2d);
            self.bus.gpu.set_vram_readback_mode(e.vram_readback_mode);
            if let Some(kind) = e.default_controller {
                self.bus.set_controller_kind(0, kind);
            }
            if !self.user_overclock_override {
                self.cpu_overclock_pct = e.cpu_overclock_pct.unwrap_or(100).clamp(100, 500);
            }
        } else {
            self.bus.cdrom.set_disable_speedup_on_xa_str(false);
            self.bus.pgxp.set_disable_2d(false);
            self.bus.gpu.set_pgxp_disable_2d(false);
            self.bus
                .gpu
                .set_vram_readback_mode(VramReadbackMode::Default);
            if !self.user_overclock_override {
                self.cpu_overclock_pct = 100;
            }
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// Updates Controller Port 1 (`SIO0`) button state from the host frontend.
    #[inline(always)]
    pub fn set_pad_state(&mut self, pad: PadState) {
        self.bus.set_pad_state(pad);
    }

    /// Updates Controller Port 1 or 2 (`port = 0 | 1`) button & analog stick state.
    #[inline(always)]
    pub fn set_port_pad_state(&mut self, port: usize, pad: PadState) {
        self.bus.set_port_pad_state(port, pad);
    }

    /// Configures controller hardware type on Port 1 or 2.
    #[inline(always)]
    pub fn set_controller_kind(&mut self, port: usize, kind: ControllerKind) {
        self.bus.set_controller_kind(port, kind);
    }

    /// Reads DualShock rumble motor intensities for Port 1 or 2.
    #[inline(always)]
    #[must_use]
    pub const fn rumble_state(&self, port: usize) -> RumbleState {
        self.bus.rumble_state(port)
    }

    /// Accesses Memory Card Slot 1 (`slot = 0`) or Slot 2 (`slot = 1`).
    #[inline(always)]
    #[must_use]
    pub fn memcard(&self, slot: usize) -> &MemoryCard {
        self.bus.memcard(slot)
    }

    /// Mutably accesses Memory Card Slot 1 (`slot = 0`) or Slot 2 (`slot = 1`).
    #[inline(always)]
    #[must_use]
    pub fn memcard_mut(&mut self, slot: usize) -> &mut MemoryCard {
        self.bus.memcard_mut(slot)
    }

    /// Inserts a formatted blank or raw 128 KB Memory Card into Slot 1 (`0`) or Slot 2 (`1`).
    pub fn load_memcard_image(&mut self, slot: usize, image: &[u8]) -> Result<(), &'static str> {
        self.bus.memcard_mut(slot).load_image(image)
    }

    /// Inserts a freshly formatted blank 128 KB Memory Card into Slot 1 (`0`) or Slot 2 (`1`).
    pub fn insert_blank_memcard(&mut self, slot: usize) {
        *self.bus.memcard_mut(slot) = MemoryCard::new_formatted();
    }

    /// Returns current active display metadata (resolution, PAR, NTSC/PAL, 15/24-bit).
    #[inline]
    #[must_use]
    pub fn display_info(&self) -> DisplayInfo {
        self.bus.gpu.display_info()
    }

    /// Renders the active display scanout into `out` (`RGBA8`) and returns its `DisplayInfo`.
    #[inline]
    pub fn render_display_rgba8(&self, out: &mut [u8]) -> DisplayInfo {
        self.bus.gpu.render_display_rgba8(out)
    }

    /// Renders full `1024x512` 15-bit VRAM into `out` (`RGBA8`).
    #[inline]
    pub fn render_vram_rgba8(&self, out: &mut [u8]) {
        self.bus.gpu.render_vram_rgba8(out);
    }

    /// Catches SPU up to the current master clock and drains 44.1 kHz stereo PCM samples into `out`.
    pub fn drain_audio_samples(&mut self, out: &mut Vec<(i16, i16)>) -> usize {
        self.bus.on_spu_catchup(self.scheduler.now());
        self.bus.spu.drain_audio_samples(out)
    }

    /// Inserts a CD-ROM image prior to boot and applies any matching `GameDbEntry` overrides.
    pub fn insert_disc(&mut self, mut disc: Box<dyn DiscSource>) {
        self.apply_gamedb_for_disc(disc.as_mut());
        self.bus.insert_disc_initial(disc);
    }

    /// Swaps the current CD-ROM image at runtime (lid open -> insert new disc).
    pub fn swap_disc(&mut self, mut disc: Box<dyn DiscSource>) {
        self.bus.eject_disc();
        self.apply_gamedb_for_disc(disc.as_mut());
        self.bus.insert_disc_swap(disc);
        self.scheduler.cancel(EventKind::CdRomSector);
    }

    /// Ejects the current disc and opens the CD-ROM lid at runtime.
    pub fn eject_disc(&mut self) {
        self.bus.eject_disc();
        self.detected_serial = None;
        self.active_gamedb = None;
        self.bus.cdrom.set_disable_speedup_on_xa_str(false);
        self.scheduler.cancel(EventKind::CdRomSector);
    }

    /// Enables or resizes the fixed-capacity instruction trace ring buffer.
    pub fn enable_trace(&mut self, capacity: usize) {
        self.trace = TraceRingBuffer::with_capacity(capacity);
    }

    #[must_use]
    pub fn trace_entries(&self) -> Vec<TraceEntry> {
        self.trace.snapshot_chronological()
    }

    /// Loads a 512 KB BIOS ROM and resets CPU/Scheduler state.
    pub fn load_bios(&mut self, bios_bytes: &[u8]) -> Result<(), &'static str> {
        self.bus.load_bios(bios_bytes)?;
        self.cpu = Cpu::new_reset();
        self.scheduler = EventScheduler::new();
        let first_hblank = self.bus.gpu.next_hblank_start_cycles();
        self.scheduler
            .schedule(first_hblank, EventKind::GpuHblankStart);
        let first_spu = self.bus.spu.catchup_period_cycles();
        self.scheduler.schedule(first_spu, EventKind::SpuCatchUp);
        self.frame_count = 0;
        self.exe_sideloaded = false;
        self.overclock_cycle_rem = 0;
        self.total_cpu_cycles = 0;
        self.clear_cpu_caches();
        self.bus.invalidate_all_ram_pages();
        self.bus.pgxp.clear();
        Ok(())
    }

    /// Queues a `PS-X EXE` to be sideloaded automatically when BIOS hits shell entry (`0x8003_0000`).
    pub fn set_sideload_exe(&mut self, exe: PsxExe) {
        self.pending_exe = Some(exe);
        self.exe_sideloaded = false;
    }

    /// Configures optional PS-X loader command-line arguments written into Scratchpad (`0x1F80_0000`)
    /// when a `PS-X EXE` is loaded (up to 15 arguments, 256 bytes total string pool).
    pub fn set_exe_args(&mut self, args: Vec<String>) {
        self.exe_args = args;
    }

    /// Writes `exe_args` into Scratchpad (`0x1F80_0000`: `u32 argc`, `0x1F80_0004`: `u32 argv[15]`,
    /// `0x1F80_0044..0x1F80_0144`: NUL-terminated ASCII strings).
    fn write_scratchpad_args(&mut self) {
        if self.exe_args.is_empty() {
            return;
        }
        let sp = self.bus.scratchpad_mut();
        sp[0..0x144].fill(0);
        let mut argc = 0u32;
        let mut str_off = 0x44usize;
        for arg in self.exe_args.iter().take(15) {
            let bytes = arg.as_bytes();
            if str_off + bytes.len() + 1 > 0x144 {
                break;
            }
            let ptr = 0x1F80_0000u32 | (str_off as u32);
            let slot = 4 + (argc as usize) * 4;
            sp[slot..slot + 4].copy_from_slice(&ptr.to_le_bytes());
            sp[str_off..str_off + bytes.len()].copy_from_slice(bytes);
            sp[str_off + bytes.len()] = 0;
            str_off += bytes.len() + 1;
            argc += 1;
        }
        sp[0..4].copy_from_slice(&argc.to_le_bytes());
    }

    /// Applies a `PS-X EXE` immediately into Main RAM and CPU registers (used both by the
    /// `0x8003_0000` BIOS shell hook and by direct BIOS-less test execution).
    pub fn apply_exe_now(&mut self, exe: &PsxExe) {
        let ram = self.bus.ram_mut();

        // Optional BSS zero-fill region from header
        if exe.memfill_size > 0 {
            let start = (exe.memfill_addr as usize) & (RAM_BYTES - 1);
            let end = start
                .saturating_add(exe.memfill_size as usize)
                .min(RAM_BYTES);
            ram[start..end].fill(0);
        }

        let dst_start = (exe.load_addr as usize) & (RAM_BYTES - 1);
        let dst_end = (dst_start + exe.payload.len()).min(RAM_BYTES);
        let copy_len = dst_end - dst_start;
        ram[dst_start..dst_end].copy_from_slice(&exe.payload[..copy_len]);

        // Flush CPU I-Cache lines and 4 KB code-page generations across the loaded executable range
        if exe.memfill_size > 0 {
            self.bus
                .invalidate_ram_range(exe.memfill_addr, exe.memfill_size as usize);
        }
        self.bus.invalidate_ram_range(exe.load_addr, copy_len);
        for off in (0..copy_len).step_by(16) {
            self.cpu
                .invalidate_icache_line(exe.load_addr.wrapping_add(off as u32));
        }

        self.cpu.pc = exe.initial_pc;
        self.cpu.next_pc = exe.initial_pc.wrapping_add(4);
        self.cpu.regs[28] = exe.initial_gp; // $gp
        if let Some(sp) = exe.initial_sp() {
            self.cpu.regs[29] = sp; // $sp
            self.cpu.regs[30] = sp; // $fp
        }
        self.cpu.regs[0] = 0;
        self.write_scratchpad_args();
        self.exe_sideloaded = true;
    }

    /// Installs a minimal synthetic BIOS kernel stub at `0xA0`/`0xB0` and `0x8000_0080` so standalone
    /// CPU/GTE `.exe` test binaries can run and emit TTY output even without a 512 KB BIOS file.
    pub fn install_biosless_kernel_stub(&mut self) {
        // Return immediately (`jr $ra; nop`) at A0 (0xA0), B0 (0xB0), and C0 (0xC0) vectors
        for &vec_addr in &[0x8000_00A0u32, 0x8000_00B0, 0x8000_00C0] {
            let _ = self.bus.write32(vec_addr, 0x03E0_0008); // jr $ra
            let _ = self.bus.write32(vec_addr + 4, 0x0000_0000); // nop
        }
        // Clear BEV so exceptions go to RAM 0x8000_0080, and enable COP2 (GTE)
        self.cpu.cop0.sr = 1 << 30;
    }

    #[inline(always)]
    #[must_use]
    pub const fn exe_sideloaded(&self) -> bool {
        self.exe_sideloaded
    }

    /// Steps one video frame (`frame_count += 1`) without TTY capture.
    pub fn step_frame(&mut self) {
        self.step_frame_with_tty(&mut ());
    }

    /// Steps exactly one GPU video frame (capped at `2 * NTSC_CYCLES_PER_FRAME` safety bound).
    pub fn step_frame_with_tty<T: TtySink>(&mut self, tty: &mut T) {
        let target_frame = self.frame_count.saturating_add(1);
        let safety_limit = self
            .scheduler
            .now()
            .saturating_add(NTSC_CYCLES_PER_FRAME.saturating_mul(2));
        while self.frame_count < target_frame && self.scheduler.now() < safety_limit {
            let next_ev = self.scheduler.next_event_cycle().min(safety_limit);
            let slice_end = next_ev.max(self.scheduler.now().saturating_add(1));
            let _ = self.run_until_cycle(slice_end, false, tty);
        }
    }

    /// Syncs any newly requested hardware scheduler events (SIO0 IRQ7, DMA2 slices, Timer targets).
    #[cold]
    fn sync_bus_scheduler_requests(&mut self) {
        self.bus.clear_sched_sync_pending();
        if let Some(delay) = self.bus.take_sio0_irq_delay() {
            self.scheduler.schedule(delay, EventKind::Sio0AckIrq);
        }
        if let Some(delay) = self.bus.take_dma_resume_delay() {
            self.scheduler.schedule(delay, EventKind::DmaSliceResume);
        }
        if let Some(delay) = self.bus.take_spu_dma_delay() {
            self.scheduler.schedule(delay, EventKind::SpuDmaComplete);
        }
        if let Some(delay) = self.bus.cdrom.take_cmd_delay() {
            self.scheduler.schedule(delay, EventKind::CdRomIrq);
        }
        if self.bus.cdrom.take_cancel_sector_event() {
            self.scheduler.cancel(EventKind::CdRomSector);
        }
        if let Some(delay) = self.bus.cdrom.take_sector_delay() {
            self.scheduler.schedule(delay, EventKind::CdRomSector);
        }
        if let Some(delay) = self.bus.mdec.take_complete_delay() {
            self.scheduler.schedule(delay, EventKind::MdecComplete);
        }
        if self.bus.spu.take_schedule_dirty() {
            let period = self.bus.spu.catchup_period_cycles();
            self.scheduler.schedule(period, EventKind::SpuCatchUp);
        }
        if self.bus.timers.any_schedule_dirty() {
            let dot_div = self.bus.gpu.dotclock_divider();
            let is_pal = self.bus.gpu.is_pal();
            const KINDS: [EventKind; 3] = [
                EventKind::Timer0Target,
                EventKind::Timer1Target,
                EventKind::Timer2Target,
            ];
            for (idx, &kind) in KINDS.iter().enumerate() {
                if self.bus.timers.take_schedule_dirty(idx) {
                    if let Some(delta) = self.bus.timers.next_irq_delta(idx, dot_div, is_pal) {
                        self.scheduler.schedule(delta, kind);
                    } else {
                        self.scheduler.cancel(kind);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn advance_cpu_cycles(&mut self, elapsed_cpu: u64) {
        self.total_cpu_cycles = self.total_cpu_cycles.saturating_add(elapsed_cpu);
        let pct = self.cpu_overclock_pct;
        if pct == 100 {
            self.scheduler.advance(elapsed_cpu);
        } else {
            let numer = elapsed_cpu
                .saturating_mul(100)
                .saturating_add(self.overclock_cycle_rem);
            let master_delta = numer / u64::from(pct);
            self.overclock_cycle_rem = numer % u64::from(pct);
            if master_delta > 0 {
                self.scheduler.advance(master_delta);
            }
        }
    }

    #[inline(always)]
    fn cpu_cycles_for_master_span(&self, master_span: u64) -> u64 {
        let pct = self.cpu_overclock_pct;
        if pct == 100 {
            master_span
        } else {
            master_span
                .saturating_mul(u64::from(pct))
                .saturating_sub(self.overclock_cycle_rem)
                / 100
        }
    }

    #[inline]
    fn check_pc_hooks<T: TtySink>(
        &mut self,
        check_shell: bool,
        stop_at_shell: bool,
        tty: &mut T,
    ) -> bool {
        if check_shell && self.cpu.pc == BIOS_SHELL_ENTRY_PC {
            if let Some(exe) = self.pending_exe.take() {
                self.apply_exe_now(&exe);
            } else if stop_at_shell {
                return true;
            }
        }
        if (self.cpu.pc & 0x1FFF_FFEF) == 0x0000_00A0 {
            let phys_pc = self.cpu.pc & 0x1FFF_FFFF;
            if (phys_pc == 0x0000_00B0 && self.cpu.regs[9] == 0x3D)
                || (phys_pc == 0x0000_00A0 && self.cpu.regs[9] == 0x3C)
            {
                tty.on_tty_byte(self.cpu.regs[4] as u8);
            }
        }
        false
    }

    #[inline]
    fn flush_post_step_io<T: TtySink>(&mut self, tty: &mut T) {
        if self.bus.has_sched_sync_pending() {
            self.sync_bus_scheduler_requests();
        }
        if self.bus.has_exp2_tty() {
            let (exp2_bytes, exp2_len) = self.bus.drain_exp2_tty();
            for &b in &exp2_bytes[..exp2_len] {
                tty.on_tty_byte(b);
            }
        }
    }

    /// Executes exactly one Tier-1 instruction and dispatches any due scheduler events.
    /// Used by `--diff-trace` lockstep verification against `Cached` and `Jit` engines.
    pub fn step_single_instruction<T: TtySink>(&mut self, tty: &mut T) {
        let _ = self.check_pc_hooks(self.pending_exe.is_some(), false, tty);
        let now = self.scheduler.now();
        self.bus.sync_clock(now);
        let elapsed = self.cpu.step_instruction(&mut self.bus);
        self.advance_cpu_cycles(elapsed);
        self.flush_post_step_io(tty);
        while let Some(ev) = self.scheduler.pop_due() {
            self.dispatch_event(ev);
        }
    }

    /// Executes one basic block (under `Cached`/`Jit`) or one instruction (fallback/`Interpreter`),
    /// returning the number of retired MIPS instructions.
    pub fn step_block_for_diff<T: TtySink>(&mut self, tty: &mut T) -> u64 {
        let before = self.cpu.retired_insns();
        let _ = self.check_pc_hooks(self.pending_exe.is_some(), false, tty);
        let now = self.scheduler.now();
        self.bus.sync_clock(now);
        let next_ev = self.scheduler.next_event_cycle();
        let safe_cpu = self.cpu_cycles_for_master_span(next_ev.saturating_sub(now));

        let elapsed = match self.cpu_mode {
            CpuMode::Interpreter => self.cpu.step_instruction(&mut self.bus),
            CpuMode::Cached => self
                .cached
                .try_step_block(&mut self.cpu, &mut self.bus, safe_cpu)
                .unwrap_or_else(|| self.cpu.step_instruction(&mut self.bus)),
            CpuMode::Jit => {
                #[cfg(feature = "jit")]
                let ran = self
                    .jit
                    .try_run(&mut self.cpu, &mut self.bus, 1, safe_cpu, false);
                #[cfg(not(feature = "jit"))]
                let ran = self
                    .cached
                    .try_step_block(&mut self.cpu, &mut self.bus, safe_cpu);
                ran.unwrap_or_else(|| self.cpu.step_instruction(&mut self.bus))
            }
        };
        self.advance_cpu_cycles(elapsed);
        self.flush_post_step_io(tty);
        while let Some(ev) = self.scheduler.pop_due() {
            self.dispatch_event(ev);
        }
        self.cpu.retired_insns().wrapping_sub(before)
    }

    /// Runs deterministically until `max_cycle` (or `0x8003_0000` shell entry if `stop_at_shell` is set).
    pub fn run_until_cycle<T: TtySink>(
        &mut self,
        max_cycle: u64,
        stop_at_shell: bool,
        tty: &mut T,
    ) -> StepStopReason {
        let trace_enabled = self.trace.is_enabled();
        let mode = if trace_enabled {
            CpuMode::Interpreter
        } else {
            self.cpu_mode
        };

        while self.scheduler.now() < max_cycle {
            let check_shell = self.pending_exe.is_some() || stop_at_shell;

            if mode == CpuMode::Interpreter {
                let slice_limit = self
                    .scheduler
                    .next_event_cycle()
                    .min(max_cycle)
                    .min(self.scheduler.now().saturating_add(MAX_CPU_SLICE_CYCLES));
                while self.scheduler.now() < slice_limit {
                    if self.check_pc_hooks(check_shell, stop_at_shell, tty) {
                        return StepStopReason::ReachedShell;
                    }
                    let step_cycle = self.scheduler.now();
                    let step_pc = self.cpu.pc;
                    self.bus.sync_clock(step_cycle);

                    let elapsed = self.cpu.step_instruction(&mut self.bus);
                    self.advance_cpu_cycles(elapsed);

                    if trace_enabled {
                        self.trace.push(TraceEntry {
                            cycle: step_cycle,
                            pc: step_pc,
                            opcode: self.cpu.last_opcode,
                            v0: self.cpu.regs[2],
                            a0: self.cpu.regs[4],
                            sp: self.cpu.regs[29],
                            ra: self.cpu.regs[31],
                        });
                    }
                    self.flush_post_step_io(tty);
                }
            } else {
                let event_limit = self.scheduler.next_event_cycle().min(max_cycle);
                let mut slice_budget = self
                    .cpu_cycles_for_master_span(event_limit.saturating_sub(self.scheduler.now()))
                    .clamp(1, MAX_CPU_SLICE_CYCLES);

                while slice_budget > 0 && self.scheduler.now() < event_limit {
                    if self.check_pc_hooks(check_shell, stop_at_shell, tty) {
                        return StepStopReason::ReachedShell;
                    }
                    let now = self.scheduler.now();
                    let safe_cpu = self.cpu_cycles_for_master_span(event_limit.saturating_sub(now));
                    self.bus.sync_clock(now);

                    let elapsed = if mode == CpuMode::Jit {
                        #[cfg(feature = "jit")]
                        let ran = self.jit.try_run(
                            &mut self.cpu,
                            &mut self.bus,
                            slice_budget,
                            safe_cpu,
                            true,
                        );
                        #[cfg(not(feature = "jit"))]
                        let ran =
                            self.cached
                                .try_step_block(&mut self.cpu, &mut self.bus, safe_cpu);
                        ran.unwrap_or_else(|| self.cpu.step_instruction(&mut self.bus))
                    } else if let Some(c) =
                        self.cached
                            .try_step_block(&mut self.cpu, &mut self.bus, safe_cpu)
                    {
                        c
                    } else {
                        self.cpu.step_instruction(&mut self.bus)
                    };
                    self.advance_cpu_cycles(elapsed);
                    slice_budget = slice_budget.saturating_sub(elapsed);
                    if self.bus.has_sched_sync_pending() || self.bus.has_exp2_tty() {
                        self.flush_post_step_io(tty);
                        break;
                    }
                }
            }

            while let Some(ev) = self.scheduler.pop_due() {
                self.dispatch_event(ev);
            }
        }

        StepStopReason::MaxCyclesReached
    }

    fn dispatch_event(&mut self, ev: ScheduledEvent) {
        let now = self.scheduler.now();
        match ev.kind {
            EventKind::GpuHblankStart => {
                let _ = self.bus.on_hblank_start(now);
                let hblank_len = self.bus.gpu.next_hblank_end_cycles();
                self.scheduler.schedule(hblank_len, EventKind::GpuScanline);
                if self.bus.has_sched_sync_pending() {
                    self.sync_bus_scheduler_requests();
                }
            }
            EventKind::GpuScanline => {
                let edges = self.bus.on_scanline_end(now);
                if edges.frame_complete {
                    self.frame_count = self.frame_count.saturating_add(1);
                }
                let next_visible = self.bus.gpu.next_hblank_start_cycles();
                self.scheduler
                    .schedule(next_visible, EventKind::GpuHblankStart);
                if self.bus.has_sched_sync_pending() {
                    self.sync_bus_scheduler_requests();
                }
            }
            EventKind::VblankEdge => {
                self.bus.latch_irq(0);
                self.bus.gpu.toggle_interlace_field();
                self.scheduler
                    .schedule(NTSC_CYCLES_PER_FRAME, EventKind::VblankEdge);
            }
            EventKind::Sio0AckIrq => {
                self.bus.on_sio0_ack_irq(now);
            }
            EventKind::Timer0Target => {
                if let Some(delta) = self.bus.on_timer_event(0, now) {
                    self.scheduler.schedule(delta, EventKind::Timer0Target);
                }
            }
            EventKind::Timer1Target => {
                if let Some(delta) = self.bus.on_timer_event(1, now) {
                    self.scheduler.schedule(delta, EventKind::Timer1Target);
                }
            }
            EventKind::Timer2Target => {
                if let Some(delta) = self.bus.on_timer_event(2, now) {
                    self.scheduler.schedule(delta, EventKind::Timer2Target);
                }
            }
            EventKind::DmaSliceResume => {
                if let Some(delay) = self.bus.step_dma_slice() {
                    self.scheduler.schedule(delay, EventKind::DmaSliceResume);
                }
            }
            EventKind::SpuDmaComplete => {
                self.bus.on_spu_dma_complete(now);
            }
            EventKind::SpuCatchUp => {
                self.bus.on_spu_catchup(now);
                let period = self.bus.spu.catchup_period_cycles();
                self.scheduler.schedule(period, EventKind::SpuCatchUp);
            }
            EventKind::CdRomIrq => {
                self.bus.on_cdrom_cmd_event(now);
                if self.bus.has_sched_sync_pending() {
                    self.sync_bus_scheduler_requests();
                }
            }
            EventKind::CdRomSector => {
                if let Some(next_delay) = self.bus.on_cdrom_sector_event(now) {
                    self.scheduler.schedule(next_delay, EventKind::CdRomSector);
                }
            }
            EventKind::MdecComplete => {
                self.bus.mdec.on_complete_event();
            }
        }
    }

    pub(crate) fn restore_runtime_counters(&mut self, frame_count: u64, exe_sideloaded: bool) {
        self.frame_count = frame_count;
        self.exe_sideloaded = exe_sideloaded;
    }

    /// Captures a complete, versioned, CRC-32 verified `postcard` save state (excluding BIOS/Disc).
    pub fn save_state(&self) -> Result<Vec<u8>, SaveStateError> {
        encode_savestate(self)
    }

    /// Validates and restores a complete, versioned save state (preserving loaded BIOS & Disc).
    pub fn load_state(&mut self, bytes: &[u8]) -> Result<(), SaveStateError> {
        decode_savestate(self, bytes)?;
        self.clear_cpu_caches();
        Ok(())
    }

    /// Computes a deterministic IEEE CRC-32 digest across CPU, RAM, Scratchpad, VRAM, and SPU RAM.
    #[must_use]
    pub fn state_hash_crc32(&self) -> u32 {
        compute_state_hash_crc32(self)
    }

    /// Serializes deterministic CPU + Scheduler state via `postcard` (`no_std + alloc` friendly).
    pub fn serialize_cpu_state(&self) -> Result<Vec<u8>, postcard::Error> {
        postcard::to_allocvec(&(&self.cpu, &self.scheduler))
    }

    /// Restores deterministic CPU + Scheduler state via `postcard`.
    pub fn deserialize_cpu_state(&mut self, bytes: &[u8]) -> Result<(), postcard::Error> {
        let (cpu, sched): (Cpu, EventScheduler) = postcard::from_bytes(bytes)?;
        self.cpu = cpu;
        self.scheduler = sched;
        self.clear_cpu_caches();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captures_bios_b0_3d_and_a0_3c_tty_putchar_and_sideloads_at_shell() {
        let mut sys = System::new_headless();
        sys.install_biosless_kernel_stub();

        // Build a synthetic PS-X EXE that prints 'H' via B0(0x3D) and 'i' via A0(0x3C), then loops
        let code_words: [u32; 9] = [
            0x2409_003D, // addiu $t1, $zero, 0x3D
            0x2404_0048, // addiu $a0, $zero, 'H'
            0x0800_002C, // j     0x0000_00B0 (wait: use jal 0x0000_00B0 -> 0x0C00_002C)
            0x0000_0000, // nop
            0x2409_003C, // addiu $t1, $zero, 0x3C
            0x2404_0069, // addiu $a0, $zero, 'i'
            0x0C00_0028, // jal   0x0000_00A0
            0x0000_0000, // nop
            0x1000_FFFF, // b     . (infinite loop)
        ];
        let mut raw_exe = vec![0u8; 0x800 + code_words.len() * 4];
        raw_exe[0..8].copy_from_slice(b"PS-X EXE");
        raw_exe[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        raw_exe[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        raw_exe[0x1C..0x20].copy_from_slice(&((code_words.len() * 4) as u32).to_le_bytes());
        let mut fixed_words = code_words;
        fixed_words[2] = 0x0C00_002C; // jal 0x0000_00B0
        for (i, w) in fixed_words.iter().enumerate() {
            raw_exe[0x800 + i * 4..0x800 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }

        let exe = PsxExe::parse(&raw_exe).unwrap();
        sys.set_sideload_exe(exe);
        sys.enable_trace(16);

        // Simulate BIOS jumping to shell entry 0x8003_0000
        sys.cpu.pc = BIOS_SHELL_ENTRY_PC;
        sys.cpu.next_pc = BIOS_SHELL_ENTRY_PC + 4;

        let mut tty_out = Vec::new();
        let reason = sys.run_until_cycle(500, false, &mut tty_out);
        assert_eq!(reason, StepStopReason::MaxCyclesReached);
        assert!(sys.exe_sideloaded());
        assert_eq!(tty_out, b"Hi");
        assert_eq!(sys.trace_entries().len(), 16);
    }

    #[test]
    fn exe_args_populate_scratchpad_argc_and_argv_on_load() {
        let mut sys = System::new_headless();
        sys.set_exe_args(vec![String::from("console"), String::from("auto")]);

        let mut raw_exe = vec![0u8; 0x804];
        raw_exe[0..8].copy_from_slice(b"PS-X EXE");
        raw_exe[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        raw_exe[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes());
        raw_exe[0x1C..0x20].copy_from_slice(&4u32.to_le_bytes());

        let exe = PsxExe::parse(&raw_exe).unwrap();
        sys.apply_exe_now(&exe);

        let sp = sys.bus.scratchpad();
        assert_eq!(u32::from_le_bytes([sp[0], sp[1], sp[2], sp[3]]), 2);
        let argv0 = u32::from_le_bytes([sp[4], sp[5], sp[6], sp[7]]);
        let argv1 = u32::from_le_bytes([sp[8], sp[9], sp[10], sp[11]]);
        assert_eq!(argv0, 0x1F80_0044);
        assert_eq!(argv1, 0x1F80_004C);
        assert_eq!(&sp[0x44..0x4C], b"console\0");
        assert_eq!(&sp[0x4C..0x51], b"auto\0");
    }
}
