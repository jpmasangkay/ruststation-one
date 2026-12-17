use crate::cdrom::{CdRom, CdRomSnapshot};
use crate::disc::DiscSource;
use crate::dma::{DmaController, DmaDevices};
use crate::gamedb::VramReadbackMode;
use crate::gpu::{DisplayInfo, GpuTimingEdges, VRAM_PIXELS};
use crate::mdec::Mdec;
use crate::pgxp::{PgxpMemory, PgxpVertex};
use crate::scheduler::NTSC_CYCLES_PER_SCANLINE;
use crate::sio0::{ControllerKind, MemoryCard, PadState, RumbleState, Sio0Pad, Sio0Snapshot};
use crate::spu::{Spu, SpuSnapshot};
use crate::timers::Timers;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

pub const RAM_BYTES: usize = 2 * 1024 * 1024;
pub const SCRATCHPAD_BYTES: usize = 1024;
pub const BIOS_BYTES: usize = 512 * 1024;

/// 4 KB code-page granularity for Tier-2 cached interpreter & Tier-3 JIT invalidation.
pub const CODE_PAGE_SHIFT: u32 = 12;
pub const CODE_PAGE_SIZE: usize = 1 << CODE_PAGE_SHIFT;
pub const CODE_PAGE_COUNT: usize = RAM_BYTES >> CODE_PAGE_SHIFT;

/// MIPS virtual memory segment classification.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Segment {
    /// `0x0000_0000..=0x7FFF_FFFF` (User/Kernel, Cached, Scratchpad valid in low 512 MB).
    Kuseg,
    /// `0x8000_0000..=0x9FFF_FFFF` (Kernel, Cached, mirrors physical `0x0000_0000..=0x1FFF_FFFF`).
    Kseg0,
    /// `0xA000_0000..=0xBFFF_FFFF` (Kernel, Uncached, Scratchpad FORBIDDEN).
    Kseg1,
    /// `0xC000_0000..=0xFFFF_FFFF` (Kernel, Unmapped except `0xFFFE_0130` `BIU_CONFIG`).
    Kseg2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedAddr {
    pub vaddr: u32,
    pub phys: u32,
    pub segment: Segment,
}

/// Segment mask indexed by `vaddr >> 29`.
const REGION_MASK: [u32; 8] = [
    0xFFFF_FFFF,
    0xFFFF_FFFF,
    0xFFFF_FFFF,
    0xFFFF_FFFF,
    0x7FFF_FFFF,
    0x1FFF_FFFF,
    0xFFFF_FFFF,
    0xFFFF_FFFF,
];

#[inline(always)]
#[must_use]
pub const fn decode_virtual_addr(vaddr: u32) -> DecodedAddr {
    let top3 = (vaddr >> 29) as usize;
    let segment = match top3 {
        0..=3 => Segment::Kuseg,
        4 => Segment::Kseg0,
        5 => Segment::Kseg1,
        _ => Segment::Kseg2,
    };
    DecodedAddr {
        vaddr,
        phys: vaddr & REGION_MASK[top3],
        segment,
    }
}

/// Hardware bus error (`IBE` on instruction fetch, `DBE` on data load/store).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BusError {
    /// Attempted to access Scratchpad (`0x1F80_0000..=0x1F80_03FF`) through uncached `KSEG1` (`0xBF80_0000`).
    Kseg1ScratchpadAccess(u32),
    /// Access fell into an unmapped physical or `KSEG2` region.
    UnmappedAddress(u32),
}

/// Trait implemented by GPU rasterizers (Phase 1 `NullGpu`, Phase 2 `SoftwareGpu`, Phase 4 `wgpu`).
pub trait GpuBackend {
    fn read_gpuread(&mut self) -> u32;
    fn read_gpustat(&self) -> u32;
    fn write_gp0(&mut self, word: u32);
    fn write_gp1(&mut self, word: u32);
    fn toggle_interlace_field(&mut self);

    #[inline(always)]
    fn write_gp0_with_pgxp(&mut self, word: u32, _pgxp: PgxpVertex) {
        self.write_gp0(word);
    }

    #[inline(always)]
    fn sync_clock(&mut self, _now_cycle: u64) {}

    #[inline(always)]
    fn set_pgxp_disable_2d(&mut self, _disable: bool) {}

    #[inline(always)]
    fn set_vram_readback_mode(&mut self, _mode: VramReadbackMode) {}

    fn take_irq_request(&mut self) -> bool {
        false
    }

    fn dotclock_divider(&self) -> u32 {
        8
    }

    fn is_pal(&self) -> bool {
        false
    }

    fn enter_hblank(&mut self) -> GpuTimingEdges {
        GpuTimingEdges {
            entered_hblank: true,
            ..GpuTimingEdges::default()
        }
    }

    fn finish_scanline(&mut self) -> GpuTimingEdges {
        GpuTimingEdges {
            exited_hblank: true,
            ..GpuTimingEdges::default()
        }
    }

    fn next_hblank_start_cycles(&mut self) -> u64 {
        (NTSC_CYCLES_PER_SCANLINE * 3) / 4
    }

    fn next_hblank_end_cycles(&mut self) -> u64 {
        NTSC_CYCLES_PER_SCANLINE - (NTSC_CYCLES_PER_SCANLINE * 3) / 4
    }

    fn display_info(&self) -> DisplayInfo {
        DisplayInfo::default()
    }

    fn render_display_rgba8(&self, out: &mut [u8]) -> DisplayInfo {
        let info = self.display_info();
        let bytes = info.rgba8_byte_len().min(out.len());
        for px in out[..bytes].as_chunks_mut::<4>().0 {
            *px = [0, 0, 0, 0xFF];
        }
        info
    }

    fn render_vram_rgba8(&self, out: &mut [u8]) {
        let bytes = (VRAM_PIXELS * 4).min(out.len());
        for px in out[..bytes].as_chunks_mut::<4>().0 {
            *px = [0, 0, 0, 0xFF];
        }
    }

    fn save_state_bytes(&self) -> Result<Vec<u8>, &'static str> {
        Ok(Vec::new())
    }

    fn load_state_bytes(&mut self, _bytes: &[u8]) -> Result<(), &'static str> {
        Ok(())
    }

    fn vram_crc32(&self) -> u32 {
        0
    }
}

/// Minimal Phase 1 GPU stub reporting ready flags in `GPUSTAT` for lightweight CPU-only tests.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NullGpu {
    gpustat: u32,
    gpuread_latch: u32,
    scanline: u16,
}

impl Default for NullGpu {
    fn default() -> Self {
        Self::new()
    }
}

impl NullGpu {
    /// Bits 26 (Ready for Cmd), 27 (Ready VRAM->CPU), 28 (Ready DMA block) set; Bit 13 interlace field 1.
    pub const INITIAL_GPUSTAT: u32 = (1 << 26) | (1 << 27) | (1 << 28) | (1 << 13) | (1 << 10);

    #[must_use]
    pub const fn new() -> Self {
        Self {
            gpustat: Self::INITIAL_GPUSTAT,
            gpuread_latch: 0,
            scanline: 0,
        }
    }
}

impl GpuBackend for NullGpu {
    #[inline]
    fn read_gpuread(&mut self) -> u32 {
        self.gpuread_latch
    }

    #[inline]
    fn read_gpustat(&self) -> u32 {
        self.gpustat
    }

    #[inline]
    fn write_gp0(&mut self, word: u32) {
        let cmd = word >> 24;
        if cmd == 0xE1 {
            // Draw Mode setting updates low bits of GPUSTAT
            self.gpustat = (self.gpustat & !0x07FF) | (word & 0x07FF);
        }
    }

    #[inline]
    fn write_gp1(&mut self, word: u32) {
        let cmd = (word >> 24) & 0x3F;
        match cmd {
            0x00 => {
                self.gpustat = Self::INITIAL_GPUSTAT;
                self.gpuread_latch = 0;
            }
            0x04 => {
                let dma_dir = word & 3;
                self.gpustat = (self.gpustat & !(3 << 29)) | (dma_dir << 29);
            }
            0x10 => {
                // GPU Info query (type 2 = standard 1MB/2MB CXD8561 GPU version)
                if (word & 0xF) == 0x07 {
                    self.gpuread_latch = 2;
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn toggle_interlace_field(&mut self) {
        self.gpustat ^= 1 << 31;
    }

    fn finish_scanline(&mut self) -> GpuTimingEdges {
        let mut edges = GpuTimingEdges {
            exited_hblank: true,
            ..GpuTimingEdges::default()
        };
        self.scanline += 1;
        if self.scanline == 240 {
            edges.entered_vblank = true;
            self.toggle_interlace_field();
        } else if self.scanline >= 263 {
            self.scanline = 0;
            edges.exited_vblank = true;
            edges.frame_complete = true;
        }
        edges
    }

    fn save_state_bytes(&self) -> Result<Vec<u8>, &'static str> {
        postcard::to_allocvec(self).map_err(|_| "Failed to serialize NullGpu state")
    }

    fn load_state_bytes(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        *self = postcard::from_bytes(bytes).map_err(|_| "Failed to deserialize NullGpu state")?;
        Ok(())
    }
}

/// Allocates a zeroed fixed-size byte array directly on the heap without touching the stack.
fn alloc_boxed_bytes<const N: usize>() -> Box<[u8; N]> {
    match vec![0u8; N].into_boxed_slice().try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("allocated slice length always matches N"),
    }
}

/// Serializable snapshot of mutable Bus and peripheral hardware state (excluding BIOS & Disc).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BusSnapshot {
    pub ram: Vec<u8>,
    pub scratchpad: Vec<u8>,
    pub memctrl: [u32; 9],
    pub ram_size_reg: u32,
    pub biu_config: u32,
    pub i_stat: u16,
    pub i_mask: u16,
    pub dma: DmaController,
    pub timers: Timers,
    pub sio0: Sio0Snapshot,
    pub sio1_regs: [u16; 8],
    pub spu: SpuSnapshot,
    pub cdrom: CdRomSnapshot,
    pub mdec: Mdec,
    pub post_code: u8,
    pub last_open_bus: u32,
    pub clock_cycle: u64,
    pub sched_sync_pending: bool,
    pub gpu_bytes: Vec<u8>,
}

/// Physical PS1 Memory & MMIO Bus.
pub struct Bus<G: GpuBackend = NullGpu> {
    ram: Box<[u8; RAM_BYTES]>,
    scratchpad: [u8; SCRATCHPAD_BYTES],
    bios: Box<[u8; BIOS_BYTES]>,
    pub spu: Spu,

    /// `0x1F80_1000..=0x1F80_1020` Memory Control 1 & 2.
    memctrl: [u32; 9],
    /// `0x1F80_1060` `RAM_SIZE` (default `0x0000_0B88` = 2MB mirrored 4x across 8MB).
    ram_size_reg: u32,
    /// `0xFFFE_0130` `BIU_CONFIG` Cache Control (`KSEG2` only).
    biu_config: u32,

    /// `0x1F80_1070` edge-latched Interrupt Status (write-0-to-acknowledge).
    i_stat: u16,
    /// `0x1F80_1074` Interrupt Mask.
    i_mask: u16,

    /// 7-channel DMA Controller (`0x1F80_1080..=0x1F80_10FF`).
    pub dma: DmaController,

    /// 3 Root Counters (`0x1F80_1100..=0x1F80_112F`).
    pub timers: Timers,

    /// `SIO0` Digital Pad controller + `SIO1` stub registers (`0x1F80_1040..=0x1F80_105F`).
    sio0: Sio0Pad,
    sio1_regs: [u16; 8],

    /// 68HC05 CD-ROM controller (`0x1F80_1800..=0x1F80_1803`).
    pub cdrom: CdRom,

    /// Macroblock Decoder (`0x1F80_1820` `MDEC0`, `0x1F80_1824` `MDEC1`).
    pub mdec: Mdec,

    /// Expansion 2 boot POST code (`0x1F80_2041`) & DUART debug byte capture.
    post_code: u8,
    exp2_tty_buf: [u8; 64],
    exp2_tty_len: usize,

    /// Last value read on the bus (Open-Bus behavior).
    last_open_bus: u32,
    /// Current master clock cycle synced from `System` for lazy timer reads.
    clock_cycle: u64,
    /// Fast summary flag indicating `System` must sync newly requested scheduler events
    /// (SIO0 ACK IRQ, DMA slice resume, or Timer 0/1/2 target reschedules).
    sched_sync_pending: bool,

    /// 512 x 4 KB Main RAM page generation counters (incremented on CPU/DMA/load-state writes).
    ram_page_gen: Box<[u32; CODE_PAGE_COUNT]>,
    /// 512-bit bitmap of 4 KB Main RAM pages currently holding compiled cached/JIT blocks.
    code_page_bitmap: [u64; CODE_PAGE_COUNT / 64],
    /// Global epoch bumped on `u32` page-generation wraparound or full invalidation.
    ram_gen_epoch: u64,
    /// Bumped whenever `RAM_SIZE` (`0x1F80_1060`) changes the active RAM mirror window.
    ram_window_gen: u32,

    /// Optional PGXP floating-point shadow memory (lazily allocated when enabled).
    pub pgxp: PgxpMemory,

    pub gpu: G,
}

impl<G: GpuBackend> Bus<G> {
    #[must_use]
    pub fn new(gpu: G) -> Self {
        let mut bios = alloc_boxed_bytes::<BIOS_BYTES>();
        // Default reset stub (`j 0xBFC0_0000; nop`) so an empty bus loops safely unless BIOS loaded
        bios[0..4].copy_from_slice(&0x0BF0_0000u32.to_le_bytes());

        Self {
            ram: alloc_boxed_bytes::<RAM_BYTES>(),
            scratchpad: [0u8; SCRATCHPAD_BYTES],
            bios,
            spu: Spu::new(),
            memctrl: [
                0x1F00_0000,
                0x1F80_2000,
                0x0013_243F,
                0x0000_3022,
                0x0013_243F,
                0x2009_31E1,
                0x0002_0843,
                0x0002_0943,
                0x0003_1125,
            ],
            ram_size_reg: 0x0000_0B88,
            biu_config: 0,
            i_stat: 0,
            i_mask: 0,
            dma: DmaController::new(),
            timers: Timers::new(),
            sio0: Sio0Pad::new(),
            sio1_regs: [0; 8],
            cdrom: CdRom::new(),
            mdec: Mdec::new(),
            post_code: 0,
            exp2_tty_buf: [0; 64],
            exp2_tty_len: 0,
            last_open_bus: 0xFFFF_FFFF,
            clock_cycle: 0,
            sched_sync_pending: false,
            ram_page_gen: match vec![1u32; CODE_PAGE_COUNT].into_boxed_slice().try_into() {
                Ok(arr) => arr,
                Err(_) => unreachable!("page_gen allocation always equals CODE_PAGE_COUNT"),
            },
            code_page_bitmap: [0u64; CODE_PAGE_COUNT / 64],
            ram_gen_epoch: 1,
            ram_window_gen: 1,
            pgxp: PgxpMemory::new(),
            gpu,
        }
    }

    /// Loads a 512 KB PS1 BIOS image (`OpenBIOS` or retail `scph*.bin`).
    pub fn load_bios(&mut self, image: &[u8]) -> Result<(), &'static str> {
        if image.len() != BIOS_BYTES {
            return Err("PS1 BIOS image must be exactly 524,288 bytes (512 KB)");
        }
        self.bios.copy_from_slice(image);
        Ok(())
    }

    #[inline(always)]
    pub fn sync_clock(&mut self, now_cycle: u64) {
        self.clock_cycle = now_cycle;
    }

    #[inline(always)]
    #[must_use]
    pub const fn irq_pending(&self) -> bool {
        (self.i_stat & self.i_mask) != 0
    }

    /// Edge-latches an interrupt line (`0..=10`) into `I_STAT`.
    #[inline(always)]
    pub fn latch_irq(&mut self, irq_bit: u8) {
        debug_assert!(irq_bit <= 10);
        self.i_stat |= 1u16 << irq_bit;
    }

    #[inline(always)]
    #[must_use]
    pub const fn i_stat(&self) -> u16 {
        self.i_stat
    }

    #[inline(always)]
    #[must_use]
    pub const fn i_mask(&self) -> u16 {
        self.i_mask
    }

    #[inline(always)]
    #[must_use]
    pub const fn biu_config(&self) -> u32 {
        self.biu_config
    }

    #[inline(always)]
    #[must_use]
    pub const fn post_code(&self) -> u8 {
        self.post_code
    }

    /// Sets the active-high button mask (`pad_buttons::*`) for Controller Port 1 (`SIO0`).
    #[inline(always)]
    pub fn set_pad_buttons(&mut self, pressed_mask: u16) {
        self.sio0.set_pressed_mask(pressed_mask);
    }

    /// Sets typed Controller Port 1 (`SIO0`) button state.
    #[inline(always)]
    pub fn set_pad_state(&mut self, pad: PadState) {
        self.sio0.set_pad_state(pad);
    }

    /// Sets typed Controller Port 1 or 2 (`port = 0 | 1`) button & analog stick state.
    #[inline(always)]
    pub fn set_port_pad_state(&mut self, port: usize, pad: PadState) {
        self.sio0.set_port_pad_state(port, pad);
    }

    /// Sets controller type (`Disconnected` / `Digital` / `DualShock`) on Port 1 or 2.
    #[inline(always)]
    pub fn set_controller_kind(&mut self, port: usize, kind: ControllerKind) {
        self.sio0.set_controller_kind(port, kind);
    }

    /// Reads current DualShock rumble motor intensities for Port 1 or 2.
    #[inline(always)]
    #[must_use]
    pub const fn rumble_state(&self, port: usize) -> RumbleState {
        self.sio0.rumble_state(port)
    }

    #[inline(always)]
    #[must_use]
    pub fn memcard(&self, slot: usize) -> &MemoryCard {
        self.sio0.memcard(slot)
    }

    #[inline(always)]
    #[must_use]
    pub fn memcard_mut(&mut self, slot: usize) -> &mut MemoryCard {
        self.sio0.memcard_mut(slot)
    }

    /// Captures a deterministic snapshot of all mutable Bus & peripheral state (excluding BIOS/Disc).
    pub fn snapshot(&self) -> Result<BusSnapshot, &'static str> {
        Ok(BusSnapshot {
            ram: self.ram.as_slice().to_vec(),
            scratchpad: self.scratchpad.to_vec(),
            memctrl: self.memctrl,
            ram_size_reg: self.ram_size_reg,
            biu_config: self.biu_config,
            i_stat: self.i_stat,
            i_mask: self.i_mask,
            dma: self.dma.clone(),
            timers: self.timers.clone(),
            sio0: self.sio0.snapshot(),
            sio1_regs: self.sio1_regs,
            spu: self.spu.snapshot(),
            cdrom: self.cdrom.snapshot(),
            mdec: self.mdec.clone(),
            post_code: self.post_code,
            last_open_bus: self.last_open_bus,
            clock_cycle: self.clock_cycle,
            sched_sync_pending: self.sched_sync_pending,
            gpu_bytes: self.gpu.save_state_bytes()?,
        })
    }

    /// Restores all mutable Bus & peripheral state from a snapshot (leaving loaded BIOS & Disc intact).
    pub fn restore_snapshot(&mut self, snap: BusSnapshot) -> Result<(), &'static str> {
        if snap.ram.len() != RAM_BYTES || snap.scratchpad.len() != SCRATCHPAD_BYTES {
            return Err("Invalid Bus snapshot RAM or Scratchpad size");
        }
        self.gpu.load_state_bytes(&snap.gpu_bytes)?;
        self.spu.restore_snapshot(snap.spu)?;
        self.cdrom.restore_snapshot(snap.cdrom)?;
        self.sio0.restore_snapshot(snap.sio0)?;
        self.ram.copy_from_slice(&snap.ram);
        self.scratchpad.copy_from_slice(&snap.scratchpad);
        self.memctrl = snap.memctrl;
        self.ram_size_reg = snap.ram_size_reg;
        self.biu_config = snap.biu_config;
        self.i_stat = snap.i_stat;
        self.i_mask = snap.i_mask;
        self.dma = snap.dma;
        self.timers = snap.timers;
        self.sio1_regs = snap.sio1_regs;
        self.mdec = snap.mdec;
        self.post_code = snap.post_code;
        self.last_open_bus = snap.last_open_bus;
        self.clock_cycle = snap.clock_cycle;
        self.sched_sync_pending = snap.sched_sync_pending;
        self.exp2_tty_len = 0;
        self.invalidate_all_ram_pages();
        self.ram_window_gen = self.ram_window_gen.wrapping_add(1).max(1);
        self.pgxp.clear();
        Ok(())
    }

    #[inline(always)]
    #[must_use]
    pub const fn has_sched_sync_pending(&self) -> bool {
        self.sched_sync_pending
    }

    #[inline(always)]
    pub fn clear_sched_sync_pending(&mut self) {
        self.sched_sync_pending = false;
    }

    /// Consumes a pending delay from `SIO0` to schedule `EventKind::Sio0AckIrq` (`IRQ7`).
    #[inline(always)]
    pub fn take_sio0_irq_delay(&mut self) -> Option<u64> {
        self.sio0.take_irq_delay()
    }

    /// Consumes a pending request from `SIO0` to schedule `EventKind::Sio0AckIrq` (`IRQ7`).
    #[inline(always)]
    pub fn take_sio0_irq_request(&mut self) -> bool {
        self.sio0.take_irq_request()
    }

    /// Fires the delayed `SIO0` `/ACK` IRQ event, latching `JOY_STAT.9` and `IRQ7` into `I_STAT`.
    #[inline]
    pub fn on_sio0_ack_irq(&mut self, now_cycle: u64) {
        self.clock_cycle = now_cycle;
        if self.sio0.on_ack_irq(now_cycle) {
            self.latch_irq(7);
        }
    }

    /// Consumes a pending `DMA2` linked-list slice resume delay (if active).
    #[inline(always)]
    pub fn take_dma_resume_delay(&mut self) -> Option<u64> {
        self.dma.take_resume_delay()
    }

    /// Consumes a pending `DMA4` (`SPU`) completion delay (if active).
    #[inline(always)]
    pub fn take_spu_dma_delay(&mut self) -> Option<u64> {
        self.dma.take_spu_dma_delay()
    }

    /// Completes a delayed `DMA4` (`SPU`) SyncMode 1 transfer and latches `IRQ3`/`IRQ9` if raised.
    pub fn on_spu_dma_complete(&mut self, now_cycle: u64) {
        self.clock_cycle = now_cycle;
        self.spu.catch_up(now_cycle);
        if self.dma.finish_spu_dma(&mut self.ram, &mut self.spu) {
            self.latch_irq(3);
        }
        self.flush_dma_dirty_ram();
        if self.spu.take_irq9() {
            self.latch_irq(9);
        }
    }

    /// Resumes one bounded slice of an active `DMA2` (`GPU`) linked-list transfer.
    pub fn step_dma_slice(&mut self) -> Option<u64> {
        let res =
            self.dma
                .step_gpu_linked_list_with_pgxp(&self.ram, &mut self.gpu, Some(&self.pgxp));
        if res.irq3_pulse {
            self.latch_irq(3);
        }
        if self.gpu.take_irq_request() {
            self.latch_irq(1);
        }
        res.resume_delay_cycles
    }

    /// Handles GPU HBlank start edge, updating Timers 0/1 and latching any triggered timer IRQs.
    pub fn on_hblank_start(&mut self, now_cycle: u64) -> GpuTimingEdges {
        self.clock_cycle = now_cycle;
        self.gpu.sync_clock(now_cycle);
        let edges = self.gpu.enter_hblank();
        let dot_div = self.gpu.dotclock_divider();
        let is_pal = self.gpu.is_pal();
        if edges.entered_hblank {
            let irq_mask = self.timers.on_hblank_start(now_cycle, dot_div, is_pal);
            self.i_stat |= irq_mask & 0x07FF;
            if self.timers.any_schedule_dirty() {
                self.sched_sync_pending = true;
            }
        }
        edges
    }

    /// Handles GPU scanline completion (HBlank end + VBlank transitions), latching `IRQ0` / Timer IRQs.
    pub fn on_scanline_end(&mut self, now_cycle: u64) -> GpuTimingEdges {
        self.clock_cycle = now_cycle;
        self.gpu.sync_clock(now_cycle);
        let edges = self.gpu.finish_scanline();
        let dot_div = self.gpu.dotclock_divider();
        let is_pal = self.gpu.is_pal();
        if edges.exited_hblank {
            let irq_mask = self.timers.on_hblank_end(now_cycle, dot_div, is_pal);
            self.i_stat |= irq_mask & 0x07FF;
        }
        if edges.entered_vblank {
            self.latch_irq(0);
            let irq_mask = self.timers.on_vblank_start(now_cycle, dot_div, is_pal);
            self.i_stat |= irq_mask & 0x07FF;
        } else if edges.exited_vblank {
            let irq_mask = self.timers.on_vblank_end(now_cycle, dot_div, is_pal);
            self.i_stat |= irq_mask & 0x07FF;
        }
        if self.timers.any_schedule_dirty() {
            self.sched_sync_pending = true;
        }
        edges
    }

    /// Syncs a scheduled Root Counter (`0..=2`) event at `now_cycle` and returns the next IRQ delay.
    pub fn on_timer_event(&mut self, idx: usize, now_cycle: u64) -> Option<u64> {
        self.clock_cycle = now_cycle;
        let dot_div = self.gpu.dotclock_divider();
        let is_pal = self.gpu.is_pal();
        if self.timers.sync_timer(idx, now_cycle, dot_div, is_pal) {
            self.latch_irq(4 + idx as u8);
        }
        self.timers.next_irq_delta(idx, dot_div, is_pal)
    }

    /// Catches the 44.1 kHz SPU up to `now_cycle` and latches `IRQ9` if triggered.
    pub fn on_spu_catchup(&mut self, now_cycle: u64) {
        self.clock_cycle = now_cycle;
        self.spu.catch_up(now_cycle);
        if self.spu.take_irq9() {
            self.latch_irq(9);
        }
    }

    /// Inserts a CD-ROM image prior to boot (closed lid, motor ready).
    pub fn insert_disc_initial(&mut self, disc: Box<dyn DiscSource>) {
        self.cdrom.insert_disc_initial(disc);
    }

    /// Opens the CD-ROM lid and ejects the current disc at runtime.
    pub fn eject_disc(&mut self) {
        self.cdrom.eject_disc();
        self.sched_sync_pending = true;
    }

    /// Inserts a replacement disc at runtime (sets shell-open latch for game disc-swap detection).
    pub fn insert_disc_swap(&mut self, disc: Box<dyn DiscSource>) {
        self.cdrom.insert_disc_swap(disc);
    }

    /// Handles `EventKind::CdRomIrq` (68HC05 command Ack/Complete) and latches `IRQ2` if raised.
    pub fn on_cdrom_cmd_event(&mut self, now_cycle: u64) {
        self.clock_cycle = now_cycle;
        self.cdrom.on_cmd_event();
        if self.cdrom.take_irq2() {
            self.latch_irq(2);
        }
        if self.cdrom.has_schedule_update() {
            self.sched_sync_pending = true;
        }
    }

    /// Handles `EventKind::CdRomSector` (sector read / XA-ADPCM / CD-DA tick), returning the
    /// cycle delay until the next sector event (if still reading/playing).
    pub fn on_cdrom_sector_event(&mut self, now_cycle: u64) -> Option<u64> {
        self.clock_cycle = now_cycle;
        self.spu.catch_up(now_cycle);
        let next = self.cdrom.on_sector_event(&mut self.spu);
        if self.cdrom.take_irq2() {
            self.latch_irq(2);
        }
        if self.spu.take_irq9() {
            self.latch_irq(9);
        }
        next
    }

    #[inline(always)]
    #[must_use]
    pub fn ram(&self) -> &[u8] {
        self.ram.as_slice()
    }

    #[inline(always)]
    #[must_use]
    pub fn ram_mut(&mut self) -> &mut [u8] {
        self.ram.as_mut_slice()
    }

    #[inline(always)]
    #[must_use]
    pub fn bios(&self) -> &[u8; BIOS_BYTES] {
        &self.bios
    }

    #[inline(always)]
    #[must_use]
    pub fn ram_page_gen(&self, page: usize) -> u32 {
        self.ram_page_gen[page]
    }

    #[inline(always)]
    #[must_use]
    pub const fn ram_gen_epoch(&self) -> u64 {
        self.ram_gen_epoch
    }

    #[inline(always)]
    #[must_use]
    pub const fn ram_window_gen(&self) -> u32 {
        self.ram_window_gen
    }

    #[inline(always)]
    #[must_use]
    pub const fn active_ram_window(&self) -> u32 {
        self.active_ram_window_bytes()
    }

    #[inline(always)]
    pub fn register_code_page(&mut self, page: usize) {
        debug_assert!(page < CODE_PAGE_COUNT);
        self.code_page_bitmap[page >> 6] |= 1u64 << (page & 63);
    }

    #[inline(always)]
    pub fn mark_ram_addr_dirty(&mut self, phys: u32) {
        let page = ((phys as usize) & (RAM_BYTES - 1)) >> CODE_PAGE_SHIFT;
        let next = self.ram_page_gen[page].wrapping_add(1);
        if next == 0 {
            self.ram_page_gen[page] = 1;
            self.ram_gen_epoch = self.ram_gen_epoch.wrapping_add(1).max(1);
        } else {
            self.ram_page_gen[page] = next;
        }
    }

    pub fn invalidate_ram_range(&mut self, phys_start: u32, len: usize) {
        if len == 0 {
            return;
        }
        let first = ((phys_start as usize) & (RAM_BYTES - 1)) >> CODE_PAGE_SHIFT;
        let count = len.div_ceil(CODE_PAGE_SIZE).min(CODE_PAGE_COUNT);
        for i in 0..=count.min(CODE_PAGE_COUNT - 1) {
            let page = (first + i) & (CODE_PAGE_COUNT - 1);
            let next = self.ram_page_gen[page].wrapping_add(1);
            if next == 0 {
                self.ram_page_gen[page] = 1;
                self.ram_gen_epoch = self.ram_gen_epoch.wrapping_add(1).max(1);
            } else {
                self.ram_page_gen[page] = next;
            }
            self.pgxp.invalidate_ram_page(page);
        }
    }

    pub fn invalidate_all_ram_pages(&mut self) {
        for g in self.ram_page_gen.iter_mut() {
            *g = 1;
        }
        self.code_page_bitmap = [0; CODE_PAGE_COUNT / 64];
        self.ram_gen_epoch = self.ram_gen_epoch.wrapping_add(1).max(1);
    }

    #[inline]
    fn flush_dma_dirty_ram(&mut self) {
        if !self.dma.has_dirty_ram() {
            return;
        }
        let bits = self.dma.take_dirty_ram_pages();
        for (word_idx, &w) in bits.iter().enumerate() {
            let mut rem = w;
            while rem != 0 {
                let bit = rem.trailing_zeros() as usize;
                let page = word_idx * 64 + bit;
                let next = self.ram_page_gen[page].wrapping_add(1);
                if next == 0 {
                    self.ram_page_gen[page] = 1;
                    self.ram_gen_epoch = self.ram_gen_epoch.wrapping_add(1).max(1);
                } else {
                    self.ram_page_gen[page] = next;
                }
                self.pgxp.invalidate_ram_page(page);
                rem &= rem - 1;
            }
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn ram_mut_ptr(&mut self) -> *mut u8 {
        self.ram.as_mut_ptr()
    }

    #[inline(always)]
    #[must_use]
    pub fn bios_ptr(&self) -> *const u8 {
        self.bios.as_ptr()
    }

    #[inline(always)]
    #[must_use]
    pub fn ram_page_gen_mut_ptr(&mut self) -> *mut u32 {
        self.ram_page_gen.as_mut_ptr()
    }

    #[inline(always)]
    #[must_use]
    pub fn code_page_bitmap_ptr(&self) -> *const u64 {
        self.code_page_bitmap.as_ptr()
    }

    #[inline(always)]
    #[must_use]
    pub fn last_open_bus_mut_ptr(&mut self) -> *mut u32 {
        &raw mut self.last_open_bus
    }

    #[inline(always)]
    #[must_use]
    pub const fn last_open_bus(&self) -> u32 {
        self.last_open_bus
    }

    #[inline(always)]
    pub fn set_last_open_bus(&mut self, val: u32) {
        self.last_open_bus = val;
    }

    #[inline(always)]
    pub fn update_open_bus_lane(&mut self, vaddr: u32, size: u32, val: u32) {
        match size {
            1 => {
                let shift = (vaddr & 3) * 8;
                self.last_open_bus =
                    (self.last_open_bus & !(0xFF << shift)) | ((val & 0xFF) << shift);
            }
            2 => {
                let shift = (vaddr & 2) * 8;
                self.last_open_bus =
                    (self.last_open_bus & !(0xFFFF << shift)) | ((val & 0xFFFF) << shift);
            }
            _ => self.last_open_bus = val,
        }
    }

    /// Reads a 32-bit word without mutating `last_open_bus` (for Tier-2/Tier-3 block decoding).
    #[inline]
    #[must_use]
    pub fn peek_code_word(&self, vaddr: u32) -> Option<u32> {
        if (vaddr & 3) != 0 {
            return None;
        }
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            return None;
        }
        if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
            return None;
        }
        if addr.phys < self.active_ram_window_bytes() {
            let off = (addr.phys as usize) & (RAM_BYTES - 4);
            Some(u32::from_le_bytes([
                self.ram[off],
                self.ram[off + 1],
                self.ram[off + 2],
                self.ram[off + 3],
            ]))
        } else if (0x1FC0_0000..=0x1FC7_FFFF).contains(&addr.phys) {
            let off = (addr.phys & 0x0007_FFFC) as usize;
            Some(u32::from_le_bytes([
                self.bios[off],
                self.bios[off + 1],
                self.bios[off + 2],
                self.bios[off + 3],
            ]))
        } else {
            None
        }
    }

    /// Writes a 32-bit word while propagating a PGXP shadow vertex to RAM, Scratchpad, or `GP0`.
    pub fn write32_with_pgxp(
        &mut self,
        vaddr: u32,
        val: u32,
        pgxp: PgxpVertex,
    ) -> Result<u64, BusError> {
        if !self.pgxp.is_enabled() {
            return self.write32(vaddr, val);
        }
        let addr = decode_virtual_addr(vaddr);
        if addr.segment != Segment::Kseg2
            && !(addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000)
            && addr.phys == 0x1F80_1810
        {
            self.gpu.sync_clock(self.clock_cycle);
            self.gpu.write_gp0_with_pgxp(val, pgxp);
            if self.gpu.take_irq_request() {
                self.latch_irq(1);
            }
            return Ok(1);
        }
        let cycles = self.write32(vaddr, val)?;
        if addr.segment != Segment::Kseg2 {
            if addr.phys < self.active_ram_window_bytes() {
                self.pgxp.write_ram_word(addr.phys, pgxp);
            } else if (0x1F80_0000..=0x1F80_03FF).contains(&addr.phys) {
                self.pgxp.write_scratchpad_word(addr.phys, pgxp);
            }
        }
        Ok(cycles)
    }

    /// Reads the PGXP shadow vertex associated with a 32-bit word at `vaddr` (after `read32`).
    #[inline(always)]
    #[must_use]
    pub fn read_pgxp_word(&self, vaddr: u32, word: u32) -> PgxpVertex {
        if !self.pgxp.is_enabled() {
            return PgxpVertex::INVALID;
        }
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            return PgxpVertex::INVALID;
        }
        if addr.phys < self.active_ram_window_bytes() {
            self.pgxp.read_ram_word(addr.phys, word)
        } else if (0x1F80_0000..=0x1F80_03FF).contains(&addr.phys) {
            self.pgxp.read_scratchpad_word(addr.phys, word)
        } else {
            PgxpVertex::INVALID
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn scratchpad(&self) -> &[u8; SCRATCHPAD_BYTES] {
        &self.scratchpad
    }

    #[inline(always)]
    #[must_use]
    pub fn scratchpad_mut(&mut self) -> &mut [u8; SCRATCHPAD_BYTES] {
        &mut self.scratchpad
    }

    #[inline(always)]
    #[must_use]
    pub const fn has_exp2_tty(&self) -> bool {
        self.exp2_tty_len != 0
    }

    pub fn drain_exp2_tty(&mut self) -> ([u8; 64], usize) {
        let out = self.exp2_tty_buf;
        let len = self.exp2_tty_len;
        self.exp2_tty_len = 0;
        (out, len)
    }

    /// Returns active RAM window limit based on `RAM_SIZE` (`0x1F80_1060` bits `9..11`).
    #[inline(always)]
    const fn active_ram_window_bytes(&self) -> u32 {
        match (self.ram_size_reg >> 9) & 0x07 {
            0 | 1 => 0x0010_0000, // 1 MB
            2 | 3 => 0x0040_0000, // 4 MB
            4 | 5 => 0x0080_0000, // 8 MB (2 MB mirrored 4x — standard PS1 default)
            _ => 0x0080_0000,
        }
    }

    // ========================================================================
    // 8-bit, 16-bit, and 32-bit Bus Reads
    // ========================================================================

    pub fn read8(&mut self, vaddr: u32) -> Result<(u8, u64), BusError> {
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            if (vaddr & !3) == 0xFFFE_0130 {
                let shift = (vaddr & 3) * 8;
                let byte = ((self.biu_config >> shift) & 0xFF) as u8;
                return Ok((byte, 1));
            }
            return Err(BusError::UnmappedAddress(vaddr));
        }
        if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
            return Err(BusError::UnmappedAddress(vaddr));
        }

        let (byte, cycles) = match addr.phys {
            p if p < self.active_ram_window_bytes() => {
                (self.ram[(p as usize) & (RAM_BYTES - 1)], 5)
            }
            0x0000_0000..=0x1EFF_FFFF => return Err(BusError::UnmappedAddress(vaddr)),
            // Expansion Region 1 (PIO / GameShark): returns 0xFF when unattached
            0x1F00_0000..=0x1F7F_FFFF => (0xFF, 6),
            // 1 KB Scratchpad: FORBIDDEN in KSEG1!
            0x1F80_0000..=0x1F80_03FF => {
                if addr.segment == Segment::Kseg1 {
                    return Err(BusError::Kseg1ScratchpadAccess(vaddr));
                }
                (self.scratchpad[(addr.phys & 0x3FF) as usize], 1)
            }
            0x1F80_0400..=0x1F80_0FFF => return Err(BusError::UnmappedAddress(vaddr)),
            0x1F80_1000..=0x1F80_1FFF => (self.read_mmio8(addr.phys), 2),
            // Expansion Region 2 (DUART / Debug)
            0x1F80_2000..=0x1F80_2FFF => {
                let val = match addr.phys {
                    0x1F80_2021 | 0x1F80_2023 => 0x04, // DUART TX ready flag for debug TTY ROMs!
                    _ => 0xFF,
                };
                (val, 6)
            }
            // Expansion Region 3
            0x1FA0_0000..=0x1FBF_FFFF => (0xFF, 6),
            // 512 KB BIOS ROM (8-bit bus = 6 cycles for 1 byte)
            0x1FC0_0000..=0x1FC7_FFFF => (self.bios[(addr.phys & 0x0007_FFFF) as usize], 6),
            _ => return Err(BusError::UnmappedAddress(vaddr)),
        };

        let shift = (vaddr & 3) * 8;
        self.last_open_bus = (self.last_open_bus & !(0xFF << shift)) | ((byte as u32) << shift);
        Ok((byte, cycles))
    }

    pub fn read16(&mut self, vaddr: u32) -> Result<(u16, u64), BusError> {
        debug_assert_eq!(vaddr & 1, 0, "Unaligned read16 must trap AdEL in CPU");
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            if (vaddr & !3) == 0xFFFE_0130 {
                let shift = (vaddr & 2) * 8;
                return Ok((((self.biu_config >> shift) & 0xFFFF) as u16, 1));
            }
            return Err(BusError::UnmappedAddress(vaddr));
        }
        if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
            return Err(BusError::UnmappedAddress(vaddr));
        }

        let (half, cycles) = match addr.phys {
            p if p < self.active_ram_window_bytes() => {
                let off = (p as usize) & (RAM_BYTES - 2);
                (u16::from_le_bytes([self.ram[off], self.ram[off + 1]]), 5)
            }
            0x0000_0000..=0x1EFF_FFFF => return Err(BusError::UnmappedAddress(vaddr)),
            0x1F00_0000..=0x1F7F_FFFF => (0xFFFF, 12),
            0x1F80_0000..=0x1F80_03FF => {
                if addr.segment == Segment::Kseg1 {
                    return Err(BusError::Kseg1ScratchpadAccess(vaddr));
                }
                let off = (addr.phys & 0x3FE) as usize;
                (
                    u16::from_le_bytes([self.scratchpad[off], self.scratchpad[off + 1]]),
                    1,
                )
            }
            0x1F80_0400..=0x1F80_0FFF => return Err(BusError::UnmappedAddress(vaddr)),
            0x1F80_1000..=0x1F80_1FFF => {
                let cycles = if addr.phys >= 0x1F80_1C00 { 16 } else { 2 };
                (self.read_mmio16(addr.phys), cycles)
            }
            0x1F80_2000..=0x1F80_2FFF => (0xFFFF, 12),
            0x1FA0_0000..=0x1FBF_FFFF => (0xFFFF, 6),
            0x1FC0_0000..=0x1FC7_FFFF => {
                let off = (addr.phys & 0x0007_FFFE) as usize;
                (u16::from_le_bytes([self.bios[off], self.bios[off + 1]]), 12)
            }
            _ => return Err(BusError::UnmappedAddress(vaddr)),
        };

        let shift = (vaddr & 2) * 8;
        self.last_open_bus = (self.last_open_bus & !(0xFFFF << shift)) | ((half as u32) << shift);
        Ok((half, cycles))
    }

    pub fn read32(&mut self, vaddr: u32) -> Result<(u32, u64), BusError> {
        debug_assert_eq!(vaddr & 3, 0, "Unaligned read32 must trap AdEL in CPU");
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            if vaddr == 0xFFFE_0130 {
                self.last_open_bus = self.biu_config;
                return Ok((self.biu_config, 1));
            }
            return Err(BusError::UnmappedAddress(vaddr));
        }
        if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
            return Err(BusError::UnmappedAddress(vaddr));
        }

        let (word, cycles) = match addr.phys {
            p if p < self.active_ram_window_bytes() => {
                let off = (p as usize) & (RAM_BYTES - 4);
                let w = u32::from_le_bytes([
                    self.ram[off],
                    self.ram[off + 1],
                    self.ram[off + 2],
                    self.ram[off + 3],
                ]);
                (w, 5)
            }
            0x0000_0000..=0x1EFF_FFFF => return Err(BusError::UnmappedAddress(vaddr)),
            0x1F00_0000..=0x1F7F_FFFF => (0xFFFF_FFFF, 24),
            0x1F80_0000..=0x1F80_03FF => {
                if addr.segment == Segment::Kseg1 {
                    return Err(BusError::Kseg1ScratchpadAccess(vaddr));
                }
                let off = (addr.phys & 0x3FC) as usize;
                let w = u32::from_le_bytes([
                    self.scratchpad[off],
                    self.scratchpad[off + 1],
                    self.scratchpad[off + 2],
                    self.scratchpad[off + 3],
                ]);
                (w, 1)
            }
            0x1F80_0400..=0x1F80_0FFF => return Err(BusError::UnmappedAddress(vaddr)),
            0x1F80_1000..=0x1F80_1FFF => {
                let cycles = if addr.phys >= 0x1F80_1C00 { 32 } else { 2 };
                (self.read_mmio32(addr.phys), cycles)
            }
            0x1F80_2000..=0x1F80_2FFF => (0xFFFF_FFFF, 24),
            0x1FA0_0000..=0x1FBF_FFFF => (0xFFFF_FFFF, 12),
            0x1FC0_0000..=0x1FC7_FFFF => {
                let off = (addr.phys & 0x0007_FFFC) as usize;
                let w = u32::from_le_bytes([
                    self.bios[off],
                    self.bios[off + 1],
                    self.bios[off + 2],
                    self.bios[off + 3],
                ]);
                (w, 24)
            }
            _ => return Err(BusError::UnmappedAddress(vaddr)),
        };

        self.last_open_bus = word;
        Ok((word, cycles))
    }

    // ========================================================================
    // 8-bit, 16-bit, and 32-bit Bus Writes
    // ========================================================================

    pub fn write8(&mut self, vaddr: u32, val: u8) -> Result<u64, BusError> {
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            if (vaddr & !3) == 0xFFFE_0130 {
                let shift = (vaddr & 3) * 8;
                self.biu_config = (self.biu_config & !(0xFF << shift)) | ((val as u32) << shift);
                return Ok(1);
            }
            return Err(BusError::UnmappedAddress(vaddr));
        }
        if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
            return Err(BusError::UnmappedAddress(vaddr));
        }

        match addr.phys {
            p if p < self.active_ram_window_bytes() => {
                self.ram[(p as usize) & (RAM_BYTES - 1)] = val;
                self.mark_ram_addr_dirty(p);
                self.pgxp.invalidate_ram_word(p);
                Ok(1)
            }
            0x0000_0000..=0x1EFF_FFFF => Err(BusError::UnmappedAddress(vaddr)),
            0x1F00_0000..=0x1F7F_FFFF => Ok(1),
            0x1F80_0000..=0x1F80_03FF => {
                if addr.segment == Segment::Kseg1 {
                    return Err(BusError::Kseg1ScratchpadAccess(vaddr));
                }
                self.scratchpad[(addr.phys & 0x3FF) as usize] = val;
                self.pgxp.invalidate_scratchpad_word(addr.phys);
                Ok(1)
            }
            0x1F80_0400..=0x1F80_0FFF => Err(BusError::UnmappedAddress(vaddr)),
            0x1F80_1000..=0x1F80_1FFF => {
                self.write_mmio8(addr.phys, val);
                Ok(1)
            }
            0x1F80_2000..=0x1F80_2FFF => {
                match addr.phys {
                    0x1F80_2041 => self.post_code = val,
                    // DUART Channel A/B TX holding register & PCSX-Redux / OpenBIOS debug console ports
                    0x1F80_2023 | 0x1F80_202B | 0x1F80_2080
                        if self.exp2_tty_len < self.exp2_tty_buf.len() =>
                    {
                        self.exp2_tty_buf[self.exp2_tty_len] = val;
                        self.exp2_tty_len += 1;
                    }
                    _ => {}
                }
                Ok(1)
            }
            0x1FA0_0000..=0x1FBF_FFFF => Ok(1),
            0x1FC0_0000..=0x1FC7_FFFF => Ok(1), // Writes to read-only BIOS ROM are ignored
            _ => Err(BusError::UnmappedAddress(vaddr)),
        }
    }

    pub fn write16(&mut self, vaddr: u32, val: u16) -> Result<u64, BusError> {
        debug_assert_eq!(vaddr & 1, 0, "Unaligned write16 must trap AdES in CPU");
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            if (vaddr & !3) == 0xFFFE_0130 {
                let shift = (vaddr & 2) * 8;
                self.biu_config = (self.biu_config & !(0xFFFF << shift)) | ((val as u32) << shift);
                return Ok(1);
            }
            return Err(BusError::UnmappedAddress(vaddr));
        }
        if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
            return Err(BusError::UnmappedAddress(vaddr));
        }

        match addr.phys {
            p if p < self.active_ram_window_bytes() => {
                let off = (p as usize) & (RAM_BYTES - 2);
                self.ram[off..off + 2].copy_from_slice(&val.to_le_bytes());
                self.mark_ram_addr_dirty(p);
                self.pgxp.invalidate_ram_word(p);
                Ok(1)
            }
            0x0000_0000..=0x1EFF_FFFF => Err(BusError::UnmappedAddress(vaddr)),
            0x1F00_0000..=0x1F7F_FFFF => Ok(1),
            0x1F80_0000..=0x1F80_03FF => {
                if addr.segment == Segment::Kseg1 {
                    return Err(BusError::Kseg1ScratchpadAccess(vaddr));
                }
                let off = (addr.phys & 0x3FE) as usize;
                self.scratchpad[off..off + 2].copy_from_slice(&val.to_le_bytes());
                self.pgxp.invalidate_scratchpad_word(addr.phys);
                Ok(1)
            }
            0x1F80_0400..=0x1F80_0FFF => Err(BusError::UnmappedAddress(vaddr)),
            0x1F80_1000..=0x1F80_1FFF => {
                self.write_mmio16(addr.phys, val);
                Ok(1)
            }
            0x1F80_2000..=0x1F80_2FFF | 0x1FA0_0000..=0x1FBF_FFFF | 0x1FC0_0000..=0x1FC7_FFFF => {
                Ok(1)
            }
            _ => Err(BusError::UnmappedAddress(vaddr)),
        }
    }

    pub fn write32(&mut self, vaddr: u32, val: u32) -> Result<u64, BusError> {
        debug_assert_eq!(vaddr & 3, 0, "Unaligned write32 must trap AdES in CPU");
        let addr = decode_virtual_addr(vaddr);
        if addr.segment == Segment::Kseg2 {
            if vaddr == 0xFFFE_0130 {
                self.biu_config = val;
                return Ok(1);
            }
            return Err(BusError::UnmappedAddress(vaddr));
        }
        if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
            return Err(BusError::UnmappedAddress(vaddr));
        }

        match addr.phys {
            p if p < self.active_ram_window_bytes() => {
                let off = (p as usize) & (RAM_BYTES - 4);
                self.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.mark_ram_addr_dirty(p);
                self.pgxp.invalidate_ram_word(p);
                Ok(1)
            }
            0x0000_0000..=0x1EFF_FFFF => Err(BusError::UnmappedAddress(vaddr)),
            0x1F00_0000..=0x1F7F_FFFF => Ok(1),
            0x1F80_0000..=0x1F80_03FF => {
                if addr.segment == Segment::Kseg1 {
                    return Err(BusError::Kseg1ScratchpadAccess(vaddr));
                }
                let off = (addr.phys & 0x3FC) as usize;
                self.scratchpad[off..off + 4].copy_from_slice(&val.to_le_bytes());
                self.pgxp.invalidate_scratchpad_word(addr.phys);
                Ok(1)
            }
            0x1F80_0400..=0x1F80_0FFF => Err(BusError::UnmappedAddress(vaddr)),
            0x1F80_1000..=0x1F80_1FFF => {
                self.write_mmio32(addr.phys, val);
                Ok(1)
            }
            0x1F80_2000..=0x1F80_2FFF | 0x1FA0_0000..=0x1FBF_FFFF | 0x1FC0_0000..=0x1FC7_FFFF => {
                Ok(1)
            }
            _ => Err(BusError::UnmappedAddress(vaddr)),
        }
    }

    // ========================================================================
    // Internal MMIO Dispatch (`0x1F80_1000..=0x1F80_1FFF`)
    // ========================================================================

    fn read_mmio8(&mut self, phys: u32) -> u8 {
        match phys {
            // SIO0 Controller Port (`0x1F80_1040..=0x1F80_104F`)
            0x1F80_1040 => self.sio0.read_rx(),
            0x1F80_1041..=0x1F80_1043 => 0xFF,
            // SIO1 Serial Port stub
            0x1F80_1050 => 0xFF,
            0x1F80_1044..=0x1F80_105F => {
                let half = self.read_mmio16(phys & !1);
                ((half >> ((phys & 1) * 8)) & 0xFF) as u8
            }
            // CD-ROM banked ports (`0x1F80_1800..=0x1F80_1803`)
            0x1F80_1800..=0x1F80_1803 => self.cdrom.read8(phys),
            _ => {
                let word = self.read_mmio32(phys & !3);
                ((word >> ((phys & 3) * 8)) & 0xFF) as u8
            }
        }
    }

    fn read_mmio16(&mut self, phys: u32) -> u16 {
        match phys {
            // SIO0 Controller Port (`0x1F80_1040..=0x1F80_104E`)
            0x1F80_1040 => (self.sio0.read_rx() as u16) | 0xFF00,
            0x1F80_1044 => self.sio0.status(self.clock_cycle),
            0x1F80_1048 => self.sio0.mode,
            0x1F80_104A => self.sio0.ctrl,
            0x1F80_104E => self.sio0.baud,
            0x1F80_1042 | 0x1F80_1046 | 0x1F80_104C => 0,
            // SIO1 stub
            0x1F80_1050 => 0xFFFF,
            0x1F80_1054 => 0x0005, // TX_RDY1 | TX_RDY2
            0x1F80_1052 | 0x1F80_1056..=0x1F80_105E => {
                let idx = ((phys - 0x1F80_1050) >> 1) as usize;
                self.sio1_regs[idx]
            }
            0x1F80_1070 => self.i_stat,
            0x1F80_1074 => self.i_mask,
            // Root Counters (lazily advanced from master clock)
            0x1F80_1100..=0x1F80_112F => self.read_timer16(phys),
            // CD-ROM DataFIFO 16-bit read (`0x1F80_1802`)
            0x1F80_1802 => {
                let lo = self.cdrom.read_data_byte();
                let hi = self.cdrom.read_data_byte();
                u16::from_le_bytes([lo, hi])
            }
            // SPU registers (`0x1F80_1C00..=0x1F80_1FFF`)
            0x1F80_1C00..=0x1F80_1FFF => {
                self.spu.catch_up(self.clock_cycle);
                if self.spu.take_irq9() {
                    self.latch_irq(9);
                }
                self.spu.read16(phys)
            }
            _ => {
                let word = self.read_mmio32(phys & !3);
                ((word >> ((phys & 2) * 8)) & 0xFFFF) as u16
            }
        }
    }

    fn read_mmio32(&mut self, phys: u32) -> u32 {
        match phys {
            0x1F80_1000..=0x1F80_1020 => self.memctrl[((phys - 0x1F80_1000) >> 2) as usize],
            0x1F80_1040 => (self.sio0.read_rx() as u32) | 0xFFFF_FF00,
            0x1F80_1044 => self.sio0.status(self.clock_cycle) as u32,
            0x1F80_1060 => self.ram_size_reg,
            0x1F80_1070 => self.i_stat as u32,
            0x1F80_1074 => self.i_mask as u32,
            // DMA channels 0..6
            0x1F80_1080..=0x1F80_10EF => {
                let ch = ((phys - 0x1F80_1080) >> 4) as usize;
                self.dma
                    .read_channel(ch, (phys >> 2) & 3, self.last_open_bus)
            }
            0x1F80_10F0 => self.dma.dpcr(),
            0x1F80_10F4 => self.dma.dicr(),
            0x1F80_1100..=0x1F80_112F => self.read_timer16(phys) as u32,
            0x1F80_1810 => self.gpu.read_gpuread(),
            0x1F80_1814 => {
                self.gpu.sync_clock(self.clock_cycle);
                self.gpu.read_gpustat()
            }
            0x1F80_1820 => self.mdec.read_data(),
            0x1F80_1824 => self.mdec.read_status(),
            0x1F80_1C00..=0x1F80_1FFF => {
                let lo = self.read_mmio16(phys) as u32;
                let hi = self.read_mmio16(phys + 2) as u32;
                lo | (hi << 16)
            }
            _ => self.last_open_bus,
        }
    }

    fn write_mmio8(&mut self, phys: u32, val: u8) {
        match phys {
            0x1F80_1040 => {
                self.sio0.write_tx(val, self.clock_cycle);
                self.sched_sync_pending = true;
            }
            0x1F80_1041..=0x1F80_105F => {
                if (phys & 1) == 0 {
                    self.write_mmio16(phys, val as u16);
                }
            }
            0x1F80_1800..=0x1F80_1803 => {
                self.cdrom.write8(phys, val);
                if self.cdrom.take_irq2() {
                    self.latch_irq(2);
                }
                if self.cdrom.has_schedule_update() {
                    self.sched_sync_pending = true;
                }
            }
            _ => {
                let aligned = phys & !3;
                let shift = (phys & 3) * 8;
                let prev = self.read_mmio32(aligned);
                let merged = (prev & !(0xFF << shift)) | ((val as u32) << shift);
                self.write_mmio32(aligned, merged);
            }
        }
    }

    fn write_mmio16(&mut self, phys: u32, val: u16) {
        match phys {
            0x1F80_1040 => {
                self.sio0.write_tx(val as u8, self.clock_cycle);
                self.sched_sync_pending = true;
            }
            0x1F80_1048 => self.sio0.mode = val,
            0x1F80_104A => self.sio0.write_ctrl(val),
            0x1F80_104E => self.sio0.baud = val,
            0x1F80_1042 | 0x1F80_1044 | 0x1F80_1046 | 0x1F80_104C => {}
            0x1F80_1050..=0x1F80_105E => {
                let idx = ((phys - 0x1F80_1050) >> 1) as usize;
                self.sio1_regs[idx] = val;
            }
            // I_STAT: write-0-to-acknowledge!
            0x1F80_1070 => self.i_stat &= val,
            0x1F80_1074 => self.i_mask = val & 0x07FF,
            0x1F80_1100..=0x1F80_112F => self.write_timer16(phys, val),
            // SPU registers (`0x1F80_1C00..=0x1F80_1FFF`)
            0x1F80_1C00..=0x1F80_1FFF => {
                self.spu.catch_up(self.clock_cycle);
                self.spu.write16(phys, val);
                if self.spu.take_irq9() {
                    self.latch_irq(9);
                }
                if self.spu.take_schedule_dirty() {
                    self.sched_sync_pending = true;
                }
            }
            _ => {
                let aligned = phys & !3;
                let shift = (phys & 2) * 8;
                let prev = self.read_mmio32(aligned);
                let merged = (prev & !(0xFFFF << shift)) | ((val as u32) << shift);
                self.write_mmio32(aligned, merged);
            }
        }
    }

    fn write_mmio32(&mut self, phys: u32, val: u32) {
        match phys {
            0x1F80_1000..=0x1F80_1020 => {
                self.memctrl[((phys - 0x1F80_1000) >> 2) as usize] = val;
            }
            0x1F80_1040 => {
                self.sio0.write_tx(val as u8, self.clock_cycle);
                self.sched_sync_pending = true;
            }
            0x1F80_1060 => {
                let old_win = self.active_ram_window_bytes();
                self.ram_size_reg = val;
                if self.active_ram_window_bytes() != old_win {
                    self.ram_window_gen = self.ram_window_gen.wrapping_add(1).max(1);
                }
            }
            0x1F80_1070 => self.i_stat &= val as u16,
            0x1F80_1074 => self.i_mask = (val as u16) & 0x07FF,
            0x1F80_1080..=0x1F80_10EF => {
                let ch = ((phys - 0x1F80_1080) >> 4) as usize;
                if ch == 4 {
                    self.spu.catch_up(self.clock_cycle);
                } else if ch == 2 {
                    self.gpu.sync_clock(self.clock_cycle);
                }
                let mut dev = DmaDevices {
                    ram: &mut self.ram,
                    gpu: &mut self.gpu,
                    spu: &mut self.spu,
                    cdrom: &mut self.cdrom,
                    mdec: &mut self.mdec,
                };
                let res = self.dma.write_channel_with_pgxp(
                    ch,
                    (phys >> 2) & 3,
                    val,
                    &mut dev,
                    Some(&self.pgxp),
                );
                self.flush_dma_dirty_ram();
                if res.irq3_pulse {
                    self.latch_irq(3);
                }
                if res.resume_delay_cycles.is_some()
                    || res.spu_dma_delay_cycles.is_some()
                    || (ch == 0 && self.mdec.read_status() & (1 << 29) != 0)
                {
                    self.sched_sync_pending = true;
                }
                if self.gpu.take_irq_request() {
                    self.latch_irq(1);
                }
                if self.spu.take_irq9() {
                    self.latch_irq(9);
                }
            }
            0x1F80_10F0 => {
                self.spu.catch_up(self.clock_cycle);
                self.gpu.sync_clock(self.clock_cycle);
                let mut dev = DmaDevices {
                    ram: &mut self.ram,
                    gpu: &mut self.gpu,
                    spu: &mut self.spu,
                    cdrom: &mut self.cdrom,
                    mdec: &mut self.mdec,
                };
                let res = self
                    .dma
                    .write_dpcr_with_pgxp(val, &mut dev, Some(&self.pgxp));
                self.flush_dma_dirty_ram();
                if res.irq3_pulse {
                    self.latch_irq(3);
                }
                if res.resume_delay_cycles.is_some()
                    || res.spu_dma_delay_cycles.is_some()
                    || (self.mdec.read_status() & (1 << 29)) != 0
                {
                    self.sched_sync_pending = true;
                }
                if self.gpu.take_irq_request() {
                    self.latch_irq(1);
                }
                if self.spu.take_irq9() {
                    self.latch_irq(9);
                }
            }
            0x1F80_10F4 => {
                if self.dma.write_dicr(val) {
                    self.latch_irq(3);
                }
            }
            0x1F80_1100..=0x1F80_112F => self.write_timer16(phys, val as u16),
            0x1F80_1810 => {
                self.gpu.sync_clock(self.clock_cycle);
                self.gpu.write_gp0(val);
                if self.gpu.take_irq_request() {
                    self.latch_irq(1);
                }
            }
            0x1F80_1814 => self.gpu.write_gp1(val),
            0x1F80_1820 => {
                self.mdec.write_command_or_param(val);
                if self.dma.pump_mdec_out(&mut self.ram, &mut self.mdec) {
                    self.latch_irq(3);
                }
                self.flush_dma_dirty_ram();
                if (self.mdec.read_status() & (1 << 29)) != 0 {
                    self.sched_sync_pending = true;
                }
            }
            0x1F80_1824 => {
                if (val & 0x8000_0000) != 0 {
                    self.dma.cancel_mdec_out();
                }
                self.mdec.write_control(val);
            }
            0x1F80_1C00..=0x1F80_1FFF => {
                self.write_mmio16(phys, val as u16);
                self.write_mmio16(phys + 2, (val >> 16) as u16);
            }
            _ => {}
        }
    }

    // ========================================================================
    // Root Counter MMIO Helpers (`0x1F80_1100..=0x1F80_112F`)
    // ========================================================================

    fn read_timer16(&mut self, phys: u32) -> u16 {
        let dot_div = self.gpu.dotclock_divider();
        let is_pal = self.gpu.is_pal();
        let (val, irq) = self.timers.read16(phys, self.clock_cycle, dot_div, is_pal);
        if let Some(bit) = irq {
            self.latch_irq(bit);
        }
        val
    }

    fn write_timer16(&mut self, phys: u32, val: u16) {
        let dot_div = self.gpu.dotclock_divider();
        let is_pal = self.gpu.is_pal();
        if let Some(bit) = self
            .timers
            .write16(phys, val, self.clock_cycle, dot_div, is_pal)
        {
            self.latch_irq(bit);
        }
        if self.timers.any_schedule_dirty() {
            self.sched_sync_pending = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sio0::pad_buttons;

    #[test]
    fn ram_mirrors_four_times_across_8mb_and_across_segments() {
        let mut bus = Bus::new(NullGpu::new());
        bus.write32(0x0000_1234, 0xDEAD_BEEF).unwrap();

        // Physical 2MB mirrors (+2MB, +4MB, +6MB) across KUSEG, KSEG0, and KSEG1
        assert_eq!(bus.read32(0x0020_1234).unwrap().0, 0xDEAD_BEEF);
        assert_eq!(bus.read32(0x8040_1234).unwrap().0, 0xDEAD_BEEF);
        assert_eq!(bus.read32(0xA060_1234).unwrap().0, 0xDEAD_BEEF);

        // Above 8MB window triggers UnmappedAddress bus error
        assert_eq!(
            bus.read32(0x0080_0000),
            Err(BusError::UnmappedAddress(0x0080_0000))
        );
    }

    #[test]
    fn scratchpad_works_in_kuseg_kseg0_and_rejects_kseg1() {
        let mut bus = Bus::new(NullGpu::new());
        assert_eq!(bus.write32(0x1F80_0010, 0xCAFE_BABE), Ok(1));
        assert_eq!(bus.read32(0x9F80_0010), Ok((0xCAFE_BABE, 1)));

        // KSEG1 (0xBF80_0010) MUST reject Scratchpad reads and writes!
        assert_eq!(
            bus.read32(0xBF80_0010),
            Err(BusError::Kseg1ScratchpadAccess(0xBF80_0010))
        );
        assert_eq!(
            bus.write32(0xBF80_0010, 0x1111_2222),
            Err(BusError::Kseg1ScratchpadAccess(0xBF80_0010))
        );
        assert_eq!(bus.read32(0x1F80_0010), Ok((0xCAFE_BABE, 1)));
    }

    #[test]
    fn biu_config_only_valid_in_kseg2_and_irq_uses_write_zero_to_ack() {
        let mut bus = Bus::new(NullGpu::new());
        bus.write32(0xFFFE_0130, 0x0001_E988).unwrap();
        assert_eq!(bus.read32(0xFFFE_0130), Ok((0x0001_E988, 1)));
        assert_eq!(
            bus.read32(0xFFFE_0134),
            Err(BusError::UnmappedAddress(0xFFFE_0134))
        );

        bus.latch_irq(0); // VBlank
        bus.latch_irq(3); // DMA
        bus.write16(0x1F80_1074, 0x0009).unwrap();
        assert!(bus.irq_pending());
        assert_eq!(bus.i_stat(), 0x0009);

        // Writing 0 to bit 0 clears IRQ0 while leaving bit 3 set!
        bus.write16(0x1F80_1070, !0x0001).unwrap();
        assert_eq!(bus.i_stat(), 0x0008);
        assert!(bus.irq_pending());

        bus.write16(0x1F80_1070, !0x0008).unwrap();
        assert_eq!(bus.i_stat(), 0x0000);
        assert!(!bus.irq_pending());
    }

    #[test]
    fn dma6_otc_clears_ordering_table_backwards() {
        let mut bus = Bus::new(NullGpu::new());
        // With reset DPCR (0x0765_4321), DMA6 master enable (bit 27) is off; trigger should be ignored
        bus.write32(0x1F80_10E0, 0x0000_100C).unwrap();
        bus.write32(0x1F80_10E4, 4).unwrap();
        bus.write32(0x1F80_10E8, 0x1100_0002).unwrap();
        assert_eq!(bus.read32(0x0000_100C).unwrap().0, 0);

        // Enable DMA6 in DPCR (bit 27) and trigger OTC
        bus.write32(0x1F80_10F0, 0x0800_0000).unwrap();
        bus.write32(0x1F80_10E8, 0x1100_0002).unwrap();

        assert_eq!(bus.read32(0x0000_100C).unwrap().0, 0x0000_1008);
        assert_eq!(bus.read32(0x0000_1008).unwrap().0, 0x0000_1004);
        assert_eq!(bus.read32(0x0000_1004).unwrap().0, 0x0000_1000);
        assert_eq!(bus.read32(0x0000_1000).unwrap().0, 0x00FF_FFFF);
    }

    #[test]
    fn sio0_digital_pad_spi_handshake_active_low_and_cs_reset() {
        let mut bus = Bus::new(NullGpu::new());
        let pressed = pad_buttons::DOWN | pad_buttons::CROSS;
        bus.set_pad_buttons(pressed);

        // Select Port 1 (/CS bit 1), TX/RX enable (bits 0,2), ACK IRQ enable (bit 12)
        bus.write16(0x1F80_104A, 0x1007).unwrap();

        // Byte 0: 0x01 (Controller address) -> 0xFF + /ACK + delayed IRQ7 request
        bus.write8(0x1F80_1040, 0x01).unwrap();
        assert!(bus.take_sio0_irq_request());
        assert_eq!(bus.read16(0x1F80_1044).unwrap().0 & 0x0082, 0x0082);
        bus.on_sio0_ack_irq(300);
        assert_ne!(bus.read16(0x1F80_1044).unwrap().0 & 0x0200, 0);
        assert_eq!(bus.read8(0x1F80_1040).unwrap().0, 0xFF);

        // Byte 1: 0x42 (Read Pad) -> 0x41 (Digital Pad ID)
        bus.write16(0x1F80_104A, 0x1017).unwrap(); // Ack IRQ flag
        bus.write8(0x1F80_1040, 0x42).unwrap();
        assert!(bus.take_sio0_irq_request());
        assert_eq!(bus.read8(0x1F80_1040).unwrap().0, 0x41);

        // Byte 2: 0x00 -> 0x5A (Ready)
        bus.write8(0x1F80_1040, 0x00).unwrap();
        assert!(bus.take_sio0_irq_request());
        assert_eq!(bus.read8(0x1F80_1040).unwrap().0, 0x5A);

        // Bytes 3..4: Active-low button mask (no ACK after final byte!)
        bus.write8(0x1F80_1040, 0x00).unwrap();
        assert!(bus.take_sio0_irq_request());
        let lo = bus.read8(0x1F80_1040).unwrap().0;

        bus.write8(0x1F80_1040, 0x00).unwrap();
        assert!(!bus.take_sio0_irq_request());
        let hi = bus.read8(0x1F80_1040).unwrap().0;

        let active_low = u16::from_le_bytes([lo, hi]);
        assert_eq!(!active_low, pressed);

        // Deasserting /CS mid-transaction resets stage back to idle (0)
        bus.write8(0x1F80_1040, 0x01).unwrap();
        let _ = bus.take_sio0_irq_request();
        bus.write16(0x1F80_104A, 0x0000).unwrap(); // /CS high
        bus.write16(0x1F80_104A, 0x1007).unwrap(); // /CS low again
        bus.write8(0x1F80_1040, 0x42).unwrap(); // Must NOT reply 0x41 without fresh 0x01!
        assert!(!bus.take_sio0_irq_request());
        assert_eq!(bus.read8(0x1F80_1040).unwrap().0, 0xFF);
    }
}
