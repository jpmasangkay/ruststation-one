use crate::bus::{CODE_PAGE_COUNT, CODE_PAGE_SHIFT, GpuBackend, RAM_BYTES};
use crate::cdrom::CdRom;
use crate::mdec::Mdec;
use crate::pgxp::PgxpMemory;
use crate::spu::Spu;
use serde::{Deserialize, Serialize};

/// Total number of PlayStation 1 DMA channels (`0: MDECin .. 6: OTC`).
pub const DMA_CHANNEL_COUNT: usize = 7;

/// Hard upper bound on words cleared by a single `DMA6` (`OTC`) transfer.
pub const MAX_DMA_OTC_WORDS: u32 = 0x0010_0000;

/// Hard upper bound on words transferred by a single `SyncMode 1` block DMA transfer.
pub const MAX_DMA_BLOCK_WORDS: u32 = 0x0010_0000;

/// Hard upper bound on linked-list nodes traversed by `DMA2` (`GPU`) to break cyclic lists safely.
pub const MAX_DMA_CHAIN_NODES: usize = 16_384;

/// Maximum `DMA2` linked-list nodes processed in one bounded scheduler slice.
pub const DMA_SLICE_MAX_NODES: usize = 128;

/// Maximum `DMA2` GP0 words pushed in one bounded scheduler slice.
pub const DMA_SLICE_MAX_WORDS: usize = 1_024;

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
pub struct DmaChannelRegs {
    pub madr: u32,
    pub bcr: u32,
    pub chcr: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ActiveGpuChain {
    next_addr: u32,
    total_nodes: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ActiveSpuDma {
    addr: u32,
    words: u32,
    step_bytes: u32,
    from_ram: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ActiveMdecOutDma {
    addr: u32,
    words_remaining: u32,
    step_bytes: u32,
    sync_mode: u32,
}

/// Side effects produced by a DMA register write or resumed DMA slice.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DmaStepResult {
    /// True if `DICR.31` transitioned `0 -> 1` and `IRQ3` must be edge-latched into `I_STAT`.
    pub irq3_pulse: bool,
    /// Optional cycle delay to schedule `EventKind::DmaSliceResume` for a multi-slice `DMA2` chain.
    pub resume_delay_cycles: Option<u64>,
    /// Optional cycle delay to schedule `EventKind::SpuDmaComplete` for delayed `DMA4` completion.
    pub spu_dma_delay_cycles: Option<u64>,
}

/// Borrowed device endpoints serviced by the 7-channel DMA controller (zero dynamic dispatch).
pub struct DmaDevices<'a, G: GpuBackend> {
    pub ram: &'a mut [u8; RAM_BYTES],
    pub gpu: &'a mut G,
    pub spu: &'a mut Spu,
    pub cdrom: &'a mut CdRom,
    pub mdec: &'a mut Mdec,
}

/// Complete 7-channel PlayStation 1 DMA controller (`0x1F80_1080..=0x1F80_10FF`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DmaController {
    channels: [DmaChannelRegs; DMA_CHANNEL_COUNT],
    dpcr: u32,
    dicr: u32,
    active_gpu_chain: Option<ActiveGpuChain>,
    pending_resume_delay: Option<u64>,
    active_spu_dma: Option<ActiveSpuDma>,
    pending_spu_dma_delay: Option<u64>,
    active_mdec_out: Option<ActiveMdecOutDma>,
    /// Transient 512-bit bitmap of 4 KB Main RAM pages written by DMA (consumed by `Bus`).
    #[serde(skip)]
    dirty_ram_pages: [u64; CODE_PAGE_COUNT / 64],
    #[serde(skip)]
    has_dirty_ram: bool,
}

impl Default for DmaController {
    fn default() -> Self {
        Self::new()
    }
}

impl DmaController {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            channels: [DmaChannelRegs {
                madr: 0,
                bcr: 0,
                chcr: 0,
            }; DMA_CHANNEL_COUNT],
            dpcr: 0x0765_4321,
            dicr: 0,
            active_gpu_chain: None,
            pending_resume_delay: None,
            active_spu_dma: None,
            pending_spu_dma_delay: None,
            active_mdec_out: None,
            dirty_ram_pages: [0; CODE_PAGE_COUNT / 64],
            has_dirty_ram: false,
        }
    }

    #[inline(always)]
    fn mark_ram_dirty(&mut self, addr: u32) {
        let page = ((addr as usize) & (RAM_BYTES - 1)) >> CODE_PAGE_SHIFT;
        self.dirty_ram_pages[page >> 6] |= 1u64 << (page & 63);
        self.has_dirty_ram = true;
    }

    #[inline(always)]
    #[must_use]
    pub const fn has_dirty_ram(&self) -> bool {
        self.has_dirty_ram
    }

    #[inline]
    pub fn take_dirty_ram_pages(&mut self) -> [u64; CODE_PAGE_COUNT / 64] {
        let bits = self.dirty_ram_pages;
        self.dirty_ram_pages = [0; CODE_PAGE_COUNT / 64];
        self.has_dirty_ram = false;
        bits
    }

    #[inline(always)]
    #[must_use]
    pub const fn dpcr(&self) -> u32 {
        self.dpcr
    }

    #[inline(always)]
    #[must_use]
    pub const fn dicr(&self) -> u32 {
        self.dicr
    }

    #[inline(always)]
    #[must_use]
    pub const fn channel(&self, ch: usize) -> DmaChannelRegs {
        self.channels[ch]
    }

    #[inline(always)]
    pub fn take_resume_delay(&mut self) -> Option<u64> {
        self.pending_resume_delay.take()
    }

    #[inline(always)]
    pub fn take_spu_dma_delay(&mut self) -> Option<u64> {
        self.pending_spu_dma_delay.take()
    }

    #[inline]
    #[must_use]
    pub fn read_channel(&self, ch: usize, reg_idx: u32, open_bus: u32) -> u32 {
        debug_assert!(ch < DMA_CHANNEL_COUNT);
        match reg_idx & 3 {
            0 => self.channels[ch].madr,
            1 => self.channels[ch].bcr,
            2 => self.channels[ch].chcr,
            _ => open_bus,
        }
    }

    /// Writes `DPCR` (`0x1F80_10F0`) and immediately starts any channel whose `CHCR.24` was
    /// already armed before its master enable bit in `DPCR` was raised (exact PS1 silicon behavior).
    pub fn write_dpcr<G: GpuBackend>(
        &mut self,
        val: u32,
        dev: &mut DmaDevices<'_, G>,
    ) -> DmaStepResult {
        self.write_dpcr_with_pgxp(val, dev, None)
    }

    pub fn write_dpcr_with_pgxp<G: GpuBackend>(
        &mut self,
        val: u32,
        dev: &mut DmaDevices<'_, G>,
        pgxp: Option<&PgxpMemory>,
    ) -> DmaStepResult {
        self.dpcr = val;
        let mut combined = DmaStepResult::default();
        for ch in 0..DMA_CHANNEL_COUNT {
            if self.channel_can_start(ch, dev) {
                let res = self.start_channel_transfer(ch, dev, pgxp);
                combined.irq3_pulse |= res.irq3_pulse;
                if res.resume_delay_cycles.is_some() {
                    combined.resume_delay_cycles = res.resume_delay_cycles;
                }
                if res.spu_dma_delay_cycles.is_some() {
                    combined.spu_dma_delay_cycles = res.spu_dma_delay_cycles;
                }
            }
        }
        combined
    }

    /// Sets `DPCR` without triggering pending channels (convenience helper for unit tests).
    #[inline]
    pub fn set_dpcr_raw(&mut self, val: u32) {
        self.dpcr = val;
    }

    fn channel_can_start<G: GpuBackend>(&self, ch: usize, dev: &DmaDevices<'_, G>) -> bool {
        let already_running = (ch == 2 && self.active_gpu_chain.is_some())
            || (ch == 4 && self.active_spu_dma.is_some())
            || (ch == 1 && self.active_mdec_out.is_some());
        if already_running {
            return false;
        }
        let chcr = self.channels[ch].chcr;
        let channel_enabled = ((self.dpcr >> (ch * 4 + 3)) & 1) != 0;
        let start_busy = (chcr & (1 << 24)) != 0;
        if !channel_enabled || !start_busy {
            return false;
        }
        let sync_mode = (chcr >> 9) & 3;
        let manual_trigger = (chcr & (1 << 28)) != 0;
        let hw_dreq = match ch {
            2 => (dev.gpu.read_gpustat() & (1 << 25)) != 0,
            4 => (dev.spu.spustat() & (1 << 7)) != 0,
            _ => false,
        };
        if sync_mode == 0 {
            manual_trigger || hw_dreq
        } else {
            true
        }
    }

    /// Writes `DICR` (`0x1F80_10F4`) and returns `true` iff bit 31 transitioned `0 -> 1` (`IRQ3`).
    pub fn write_dicr(&mut self, val: u32) -> bool {
        let prev_master = (self.dicr >> 31) & 1;
        // Bits 24..=30 are write-1-to-acknowledge!
        let ack_mask = val & 0x7F00_0000;
        let flags = (self.dicr & 0x7F00_0000) & !ack_mask;
        let cfg = val & 0x00FF_803F;
        self.dicr = cfg | flags;
        self.refresh_master_irq(prev_master)
    }

    /// Recomputes `DICR.31 = bit15 || (bit23 && ((flags & enables) != 0))`.
    /// Returns `true` strictly on a `0 -> 1` rising edge!
    #[inline]
    fn refresh_master_irq(&mut self, prev_master: u32) -> bool {
        let force = (self.dicr & (1 << 15)) != 0;
        let master_en = (self.dicr & (1 << 23)) != 0;
        let enabled_flags = ((self.dicr >> 24) & (self.dicr >> 16)) & 0x7F;
        let next_master = u32::from(force || (master_en && enabled_flags != 0));
        self.dicr = (self.dicr & !(1 << 31)) | (next_master << 31);
        prev_master == 0 && next_master == 1
    }

    #[inline]
    fn complete_channel(&mut self, ch: usize) -> bool {
        self.channels[ch].chcr &= !((1 << 24) | (1 << 28));
        let prev_master = (self.dicr >> 31) & 1;
        if (self.dicr & (1 << (16 + ch))) != 0 {
            self.dicr |= 1 << (24 + ch);
        }
        self.refresh_master_irq(prev_master)
    }

    /// Writes a DMA channel register (`MADR`, `BCR`, or `CHCR`), executing transfers when triggered.
    pub fn write_channel<G: GpuBackend>(
        &mut self,
        ch: usize,
        reg_idx: u32,
        val: u32,
        dev: &mut DmaDevices<'_, G>,
    ) -> DmaStepResult {
        self.write_channel_with_pgxp(ch, reg_idx, val, dev, None)
    }

    pub fn write_channel_with_pgxp<G: GpuBackend>(
        &mut self,
        ch: usize,
        reg_idx: u32,
        val: u32,
        dev: &mut DmaDevices<'_, G>,
        pgxp: Option<&PgxpMemory>,
    ) -> DmaStepResult {
        debug_assert!(ch < DMA_CHANNEL_COUNT);
        match reg_idx & 3 {
            0 => {
                self.channels[ch].madr = val & 0x00FF_FFFF;
                DmaStepResult::default()
            }
            1 => {
                self.channels[ch].bcr = val;
                DmaStepResult::default()
            }
            2 => {
                // Hardware DMA6 (OTC) hardwires direction=0, step=backward (bit 1 = 1), SyncMode=0
                let masked = if ch == 6 {
                    (val & 0x5100_0000) | 0x0000_0002
                } else {
                    val & 0x7177_0703
                };
                self.channels[ch].chcr = masked;

                if self.channel_can_start(ch, dev) {
                    self.start_channel_transfer(ch, dev, pgxp)
                } else {
                    DmaStepResult::default()
                }
            }
            _ => DmaStepResult::default(),
        }
    }

    fn start_channel_transfer<G: GpuBackend>(
        &mut self,
        ch: usize,
        dev: &mut DmaDevices<'_, G>,
        pgxp: Option<&PgxpMemory>,
    ) -> DmaStepResult {
        let chcr = self.channels[ch].chcr;
        let sync_mode = (chcr >> 9) & 3;
        let from_ram = (chcr & 1) != 0;
        let step_bytes: u32 = if (chcr & 2) != 0 { (-4i32) as u32 } else { 4 };

        match ch {
            // DMA0: MDECin (RAM -> MDEC0 command/parameter FIFO)
            0 => {
                let words = if sync_mode == 1 {
                    let bs = match self.channels[0].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let ba = match (self.channels[0].bcr >> 16) & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    bs.saturating_mul(ba).min(MAX_DMA_BLOCK_WORDS)
                } else {
                    match self.channels[0].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    }
                    .min(MAX_DMA_BLOCK_WORDS)
                };

                let mut addr = self.channels[0].madr & 0x001F_FFFC;
                if from_ram {
                    for _ in 0..words {
                        let off = (addr & 0x001F_FFFC) as usize;
                        let word = u32::from_le_bytes([
                            dev.ram[off],
                            dev.ram[off + 1],
                            dev.ram[off + 2],
                            dev.ram[off + 3],
                        ]);
                        dev.mdec.write_command_or_param(word);
                        addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                    }
                }
                if sync_mode == 1 {
                    self.channels[0].madr = addr;
                    self.channels[0].bcr &= 0x0000_FFFF;
                }
                let mut irq3 = self.complete_channel(0);
                // If DMA1 (MDECout) was armed before DMA0 fed data, drain newly decoded words now!
                irq3 |= self.pump_mdec_out(dev.ram, dev.mdec);
                DmaStepResult {
                    irq3_pulse: irq3,
                    resume_delay_cycles: None,
                    spu_dma_delay_cycles: None,
                }
            }

            // DMA1: MDECout (MDEC0 decoded output FIFO -> RAM; supports arming before DMA0!)
            1 => {
                let words = if sync_mode == 1 {
                    let bs = match self.channels[1].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let ba = match (self.channels[1].bcr >> 16) & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    bs.saturating_mul(ba).min(MAX_DMA_BLOCK_WORDS)
                } else {
                    match self.channels[1].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    }
                    .min(MAX_DMA_BLOCK_WORDS)
                };

                if !from_ram {
                    self.active_mdec_out = Some(ActiveMdecOutDma {
                        addr: self.channels[1].madr & 0x001F_FFFC,
                        words_remaining: words,
                        step_bytes,
                        sync_mode,
                    });
                    let irq3 = self.pump_mdec_out(dev.ram, dev.mdec);
                    DmaStepResult {
                        irq3_pulse: irq3,
                        resume_delay_cycles: None,
                        spu_dma_delay_cycles: None,
                    }
                } else {
                    DmaStepResult {
                        irq3_pulse: self.complete_channel(1),
                        resume_delay_cycles: None,
                        spu_dma_delay_cycles: None,
                    }
                }
            }

            // DMA2: GPU (Burst SyncMode=0, Request/Block SyncMode=1, or Linked-List SyncMode=2)
            2 => match sync_mode {
                0 => {
                    let words = match self.channels[2].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    }
                    .min(MAX_DMA_BLOCK_WORDS);
                    let mut addr = self.channels[2].madr & 0x001F_FFFC;

                    if from_ram {
                        for _ in 0..words {
                            let off = (addr & 0x001F_FFFC) as usize;
                            let word = u32::from_le_bytes([
                                dev.ram[off],
                                dev.ram[off + 1],
                                dev.ram[off + 2],
                                dev.ram[off + 3],
                            ]);
                            dev.gpu.write_gp0(word);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    } else {
                        for _ in 0..words {
                            let word = dev.gpu.read_gpuread();
                            let off = (addr & 0x001F_FFFC) as usize;
                            dev.ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
                            self.mark_ram_dirty(addr);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    }

                    DmaStepResult {
                        irq3_pulse: self.complete_channel(2),
                        resume_delay_cycles: None,
                        spu_dma_delay_cycles: None,
                    }
                }
                1 => {
                    let bs = match self.channels[2].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let ba = match (self.channels[2].bcr >> 16) & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let words = bs.saturating_mul(ba).min(MAX_DMA_BLOCK_WORDS);
                    let mut addr = self.channels[2].madr & 0x001F_FFFC;

                    if from_ram {
                        for _ in 0..words {
                            let off = (addr & 0x001F_FFFC) as usize;
                            let word = u32::from_le_bytes([
                                dev.ram[off],
                                dev.ram[off + 1],
                                dev.ram[off + 2],
                                dev.ram[off + 3],
                            ]);
                            dev.gpu.write_gp0(word);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    } else {
                        for _ in 0..words {
                            let word = dev.gpu.read_gpuread();
                            let off = (addr & 0x001F_FFFC) as usize;
                            dev.ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
                            self.mark_ram_dirty(addr);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    }

                    self.channels[2].madr = addr;
                    self.channels[2].bcr &= 0x0000_FFFF; // Block count (BA) reaches 0
                    DmaStepResult {
                        irq3_pulse: self.complete_channel(2),
                        resume_delay_cycles: None,
                        spu_dma_delay_cycles: None,
                    }
                }
                2 if from_ram => {
                    self.active_gpu_chain = Some(ActiveGpuChain {
                        next_addr: self.channels[2].madr & 0x00FF_FFFF,
                        total_nodes: 0,
                    });
                    self.step_gpu_linked_list_with_pgxp(dev.ram, dev.gpu, pgxp)
                }
                _ => DmaStepResult {
                    irq3_pulse: self.complete_channel(2),
                    resume_delay_cycles: None,
                    spu_dma_delay_cycles: None,
                },
            },

            // DMA3: CD-ROM (CD-ROM DataFIFO -> Main RAM; SyncMode 0 Burst or SyncMode 1 Block)
            3 => {
                let words = if sync_mode == 1 {
                    let bs = match self.channels[3].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let ba = match (self.channels[3].bcr >> 16) & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    bs.saturating_mul(ba).min(MAX_DMA_BLOCK_WORDS)
                } else {
                    match self.channels[3].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    }
                    .min(MAX_DMA_BLOCK_WORDS)
                };

                let mut addr = self.channels[3].madr & 0x001F_FFFC;
                if !from_ram {
                    for _ in 0..words {
                        let word = dev.cdrom.read_dma_word();
                        let off = (addr & 0x001F_FFFC) as usize;
                        dev.ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
                        self.mark_ram_dirty(addr);
                        addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                    }
                }
                if sync_mode == 1 {
                    self.channels[3].madr = addr;
                    self.channels[3].bcr &= 0x0000_FFFF;
                }
                DmaStepResult {
                    irq3_pulse: self.complete_channel(3),
                    resume_delay_cycles: None,
                    spu_dma_delay_cycles: None,
                }
            }

            // DMA4: SPU (Bidirectional RAM <-> 512 KB SPU RAM via SyncMode 0 Burst or SyncMode 1 Block)
            4 => {
                if sync_mode == 1 {
                    let bs = match self.channels[4].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let ba = match (self.channels[4].bcr >> 16) & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let words = bs.saturating_mul(ba).min(MAX_DMA_BLOCK_WORDS);
                    let addr = self.channels[4].madr & 0x001F_FFFC;
                    // On PS1 hardware, SyncMode 1 SPU DMA interleaves with CPU execution across the
                    // 16-bit SPU bus (~16 CPU cycles per 32-bit word), keeping CHCR.24 busy until done.
                    let delay = (u64::from(words) * 16).max(64);
                    dev.spu.set_dma_busy(true);
                    self.active_spu_dma = Some(ActiveSpuDma {
                        addr,
                        words,
                        step_bytes,
                        from_ram,
                    });
                    self.pending_spu_dma_delay = Some(delay);
                    DmaStepResult {
                        irq3_pulse: false,
                        resume_delay_cycles: None,
                        spu_dma_delay_cycles: Some(delay),
                    }
                } else {
                    let words = match self.channels[4].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    }
                    .min(MAX_DMA_BLOCK_WORDS);
                    let mut addr = self.channels[4].madr & 0x001F_FFFC;
                    if from_ram {
                        for _ in 0..words {
                            let off = (addr & 0x001F_FFFC) as usize;
                            let word = u32::from_le_bytes([
                                dev.ram[off],
                                dev.ram[off + 1],
                                dev.ram[off + 2],
                                dev.ram[off + 3],
                            ]);
                            dev.spu.dma_write_word(word);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    } else {
                        for _ in 0..words {
                            let word = dev.spu.dma_read_word();
                            let off = (addr & 0x001F_FFFC) as usize;
                            dev.ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
                            self.mark_ram_dirty(addr);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    }
                    DmaStepResult {
                        irq3_pulse: self.complete_channel(4),
                        resume_delay_cycles: None,
                        spu_dma_delay_cycles: None,
                    }
                }
            }

            // DMA6: OTC (Reverse Ordering Table Clear in RAM)
            6 => {
                let mut count = self.channels[6].bcr & 0xFFFF;
                if count == 0 {
                    count = 0x1_0000;
                }
                count = count.min(MAX_DMA_OTC_WORDS);
                let mut addr = self.channels[6].madr & 0x001F_FFFC;
                for rem in (1..=count).rev() {
                    let val = if rem == 1 {
                        0x00FF_FFFF
                    } else {
                        addr.wrapping_sub(4) & 0x001F_FFFF
                    };
                    let off = addr as usize;
                    dev.ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    self.mark_ram_dirty(addr);
                    addr = addr.wrapping_sub(4) & 0x001F_FFFC;
                }
                DmaStepResult {
                    irq3_pulse: self.complete_channel(6),
                    resume_delay_cycles: None,
                    spu_dma_delay_cycles: None,
                }
            }

            // DMA5 (PIO expansion)
            5 => {
                if sync_mode == 1 {
                    let bs = match self.channels[ch].bcr & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let ba = match (self.channels[ch].bcr >> 16) & 0xFFFF {
                        0 => 0x1_0000u32,
                        n => n,
                    };
                    let words = bs.saturating_mul(ba).min(MAX_DMA_BLOCK_WORDS);
                    if !from_ram {
                        let mut addr = self.channels[ch].madr & 0x001F_FFFC;
                        for _ in 0..words {
                            let off = (addr & 0x001F_FFFC) as usize;
                            dev.ram[off..off + 4].copy_from_slice(&0u32.to_le_bytes());
                            self.mark_ram_dirty(addr);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                        self.channels[ch].madr = addr;
                    } else {
                        let delta = words.wrapping_mul(step_bytes);
                        self.channels[ch].madr =
                            self.channels[ch].madr.wrapping_add(delta) & 0x001F_FFFC;
                    }
                    self.channels[ch].bcr &= 0x0000_FFFF;
                }
                DmaStepResult {
                    irq3_pulse: self.complete_channel(ch),
                    resume_delay_cycles: None,
                    spu_dma_delay_cycles: None,
                }
            }
            _ => unreachable!("DMA channel index always < 7"),
        }
    }

    /// Processes a bounded slice of an active `DMA2` (`GPU`) linked-list transfer.
    ///
    /// Returns either channel completion (`irq3_pulse`) or a scheduler delay (`resume_delay_cycles`)
    /// so CPU/timers/IRQs interleave on long ordering tables and cyclic lists terminate cleanly at
    /// `MAX_DMA_CHAIN_NODES`.
    pub fn step_gpu_linked_list<G: GpuBackend>(
        &mut self,
        ram: &[u8; RAM_BYTES],
        gpu: &mut G,
    ) -> DmaStepResult {
        self.step_gpu_linked_list_with_pgxp(ram, gpu, None)
    }

    /// Processes a bounded slice of an active `DMA2` (`GPU`) linked-list transfer with optional PGXP.
    pub fn step_gpu_linked_list_with_pgxp<G: GpuBackend>(
        &mut self,
        ram: &[u8; RAM_BYTES],
        gpu: &mut G,
        pgxp: Option<&PgxpMemory>,
    ) -> DmaStepResult {
        let Some(mut chain) = self.active_gpu_chain else {
            return DmaStepResult::default();
        };

        let pgxp_on = pgxp.is_some_and(PgxpMemory::is_enabled);
        let chcr = self.channels[2].chcr;
        let chopping = (chcr & (1 << 8)) != 0;
        let max_words = if chopping {
            let dma_win = 1usize << ((chcr >> 16) & 7);
            dma_win.clamp(8, DMA_SLICE_MAX_WORDS)
        } else {
            DMA_SLICE_MAX_WORDS
        };
        let mut slice_nodes = 0usize;
        let mut slice_words = 0usize;

        while slice_nodes < DMA_SLICE_MAX_NODES
            && slice_words < max_words
            && chain.total_nodes < MAX_DMA_CHAIN_NODES
        {
            let cur_addr = chain.next_addr;
            self.channels[2].madr = cur_addr;

            // End-of-list marker (bit 23 set, typically 0x00FF_FFFF)
            if (cur_addr & 0x0080_0000) != 0 {
                self.active_gpu_chain = None;
                return DmaStepResult {
                    irq3_pulse: self.complete_channel(2),
                    resume_delay_cycles: None,
                    spu_dma_delay_cycles: None,
                };
            }

            let aligned = cur_addr & 0x001F_FFFC;
            let off = aligned as usize;
            let header = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
            let count = (header >> 24) as usize;

            for i in 1..=count {
                let w_addr = aligned.wrapping_add((i as u32) * 4) & 0x001F_FFFC;
                let w_off = w_addr as usize;
                let word = u32::from_le_bytes([
                    ram[w_off],
                    ram[w_off + 1],
                    ram[w_off + 2],
                    ram[w_off + 3],
                ]);
                if pgxp_on && let Some(pm) = pgxp {
                    let pv = pm.read_ram_word(w_addr, word);
                    gpu.write_gp0_with_pgxp(word, pv);
                } else {
                    gpu.write_gp0(word);
                }
            }

            slice_nodes += 1;
            slice_words += count + 1;
            chain.total_nodes += 1;
            chain.next_addr = header & 0x00FF_FFFF;

            if (chain.next_addr & 0x0080_0000) != 0 {
                self.channels[2].madr = chain.next_addr;
                self.active_gpu_chain = None;
                return DmaStepResult {
                    irq3_pulse: self.complete_channel(2),
                    resume_delay_cycles: None,
                    spu_dma_delay_cycles: None,
                };
            }
        }

        // Hit hard cyclic safety bound -> finish cleanly without hanging
        if chain.total_nodes >= MAX_DMA_CHAIN_NODES {
            self.channels[2].madr = chain.next_addr;
            self.active_gpu_chain = None;
            return DmaStepResult {
                irq3_pulse: self.complete_channel(2),
                resume_delay_cycles: None,
                spu_dma_delay_cycles: None,
            };
        }

        // More packets remain: yield slice back to CPU/scheduler and resume shortly
        self.active_gpu_chain = Some(chain);
        let cpu_win = if chopping {
            1u64 << ((chcr >> 20) & 7)
        } else {
            64
        };
        let delay = (slice_words as u64).max(cpu_win).clamp(16, 4_096);
        self.pending_resume_delay = Some(delay);
        DmaStepResult {
            irq3_pulse: false,
            resume_delay_cycles: Some(delay),
            spu_dma_delay_cycles: None,
        }
    }

    /// Completes a scheduled `DMA4` (`SPU`) SyncMode 1 block transfer once its bus delay expires.
    pub fn finish_spu_dma(&mut self, ram: &mut [u8; RAM_BYTES], spu: &mut Spu) -> bool {
        let Some(job) = self.active_spu_dma.take() else {
            return false;
        };
        let mut addr = job.addr;
        if job.from_ram {
            for _ in 0..job.words {
                let off = (addr & 0x001F_FFFC) as usize;
                let word = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
                spu.dma_write_word(word);
                addr = addr.wrapping_add(job.step_bytes) & 0x001F_FFFC;
            }
        } else {
            for _ in 0..job.words {
                let word = spu.dma_read_word();
                let off = (addr & 0x001F_FFFC) as usize;
                ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
                self.mark_ram_dirty(addr);
                addr = addr.wrapping_add(job.step_bytes) & 0x001F_FFFC;
            }
        }
        self.channels[4].madr = addr;
        self.channels[4].bcr &= 0x0000_FFFF;
        spu.set_dma_busy(false);
        self.complete_channel(4)
    }

    /// Cancels any armed `DMA1` (`MDECout`) wait when software issues a hard MDEC reset.
    #[inline]
    pub fn cancel_mdec_out(&mut self) {
        self.active_mdec_out = None;
    }

    /// Drains decoded words from `mdec` into an armed `DMA1` (`MDECout`) transfer, completing
    /// channel 1 and returning `true` if `IRQ3` pulsed once all requested words are written.
    pub fn pump_mdec_out(&mut self, ram: &mut [u8; RAM_BYTES], mdec: &mut Mdec) -> bool {
        let Some(mut job) = self.active_mdec_out else {
            return false;
        };
        while job.words_remaining > 0 && mdec.out_fifo_len() > 0 {
            let word = mdec.read_data();
            let off = (job.addr & 0x001F_FFFC) as usize;
            ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
            self.mark_ram_dirty(job.addr);
            job.addr = job.addr.wrapping_add(job.step_bytes) & 0x001F_FFFC;
            job.words_remaining -= 1;
        }
        if job.words_remaining == 0 {
            self.active_mdec_out = None;
            if job.sync_mode == 1 {
                self.channels[1].madr = job.addr;
                self.channels[1].bcr &= 0x0000_FFFF;
            }
            self.complete_channel(1)
        } else {
            self.active_mdec_out = Some(job);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::SoftwareGpu;
    use alloc::vec;

    fn alloc_ram() -> alloc::boxed::Box<[u8; RAM_BYTES]> {
        vec![0u8; RAM_BYTES].into_boxed_slice().try_into().unwrap()
    }

    #[test]
    fn dicr_bit31_edge_triggers_irq3_only_on_zero_to_one_transition() {
        let mut dma = DmaController::new();
        let mut ram = alloc_ram();
        let mut gpu = SoftwareGpu::new();
        let mut spu = Spu::new();
        let mut cdrom = CdRom::new();
        let mut mdec = Mdec::new();
        let mut dev = DmaDevices {
            ram: &mut ram,
            gpu: &mut gpu,
            spu: &mut spu,
            cdrom: &mut cdrom,
            mdec: &mut mdec,
        };

        // Enable DMA6 master in DPCR (bit 27) and DMA6 IRQ + Master IRQ in DICR
        dma.set_dpcr_raw(0x0800_0000);
        assert!(!dma.write_dicr((1 << 23) | (1 << 22))); // No flags yet -> bit 31 = 0
        assert_eq!(dma.dicr() & (1 << 31), 0);

        // Trigger DMA6 OTC -> sets flag bit 30 -> DICR.31 rises 0->1 -> irq3_pulse = true!
        dma.write_channel(6, 0, 0x1004, &mut dev);
        dma.write_channel(6, 1, 2, &mut dev);
        let res1 = dma.write_channel(6, 2, 0x1100_0002, &mut dev);
        assert!(res1.irq3_pulse);
        assert_ne!(dma.dicr() & (1 << 31), 0);

        // Trigger DMA6 again WITHOUT acknowledging bit 30 -> DICR.31 stays 1 -> NO second pulse!
        let res2 = dma.write_channel(6, 2, 0x1100_0002, &mut dev);
        assert!(!res2.irq3_pulse);

        // Write-1-to-acknowledge bit 30 clears DICR.31 back to 0; Force IRQ bit 15 rises 0->1!
        assert!(!dma.write_dicr((1 << 30) | (1 << 23) | (1 << 22)));
        assert_eq!(dma.dicr() & (1 << 31), 0);
        assert!(dma.write_dicr((1 << 15) | (1 << 23) | (1 << 22)));
        assert_ne!(dma.dicr() & (1 << 31), 0);
    }

    #[test]
    fn dma2_block_mode_transfers_cpu_to_vram_and_vram_to_cpu() {
        let mut dma = DmaController::new();
        let mut ram = alloc_ram();
        let mut gpu = SoftwareGpu::new();
        let mut spu = Spu::new();
        let mut cdrom = CdRom::new();
        let mut mdec = Mdec::new();

        // Issue GP0(A0h) 4x1 CPU->VRAM at (0, 0)
        gpu.write_gp0(0xA000_0000);
        gpu.write_gp0(0x0000_0000);
        gpu.write_gp0((1 << 16) | 4);

        // Put 2 words (4 pixels) into RAM at 0x2000
        ram[0x2000..0x2004].copy_from_slice(&0x2222_1111u32.to_le_bytes());
        ram[0x2004..0x2008].copy_from_slice(&0x4444_3333u32.to_le_bytes());

        // Enable DMA2 (bit 11 in DPCR) and send 1 block of 2 words (SyncMode=1, from_ram=1)
        dma.set_dpcr_raw(1 << 11);
        let mut dev = DmaDevices {
            ram: &mut ram,
            gpu: &mut gpu,
            spu: &mut spu,
            cdrom: &mut cdrom,
            mdec: &mut mdec,
        };
        dma.write_channel(2, 0, 0x2000, &mut dev);
        dma.write_channel(2, 1, (1 << 16) | 2, &mut dev);
        dma.write_channel(2, 2, 0x0100_0201, &mut dev);

        assert_eq!(&dev.gpu.vram()[0..4], &[0x1111, 0x2222, 0x3333, 0x4444]);
        assert_eq!(dma.channel(2).madr, 0x2008);
        assert_eq!(dma.channel(2).bcr >> 16, 0);

        // Now read back via GP0(C0h) + DMA2 SyncMode=1 to_ram=0 into RAM 0x3000
        dev.gpu.write_gp0(0xC000_0000);
        dev.gpu.write_gp0(0x0000_0000);
        dev.gpu.write_gp0((1 << 16) | 4);

        dma.write_channel(2, 0, 0x3000, &mut dev);
        dma.write_channel(2, 1, (1 << 16) | 2, &mut dev);
        dma.write_channel(2, 2, 0x0100_0200, &mut dev);

        assert_eq!(&dev.ram[0x3000..0x3008], &dev.ram[0x2000..0x2008]);
    }

    #[test]
    fn dma2_linked_list_slices_and_terminates_cyclic_chains_safely() {
        let mut dma = DmaController::new();
        let mut ram = alloc_ram();
        let mut gpu = SoftwareGpu::new();
        let mut spu = Spu::new();
        let mut cdrom = CdRom::new();
        let mut mdec = Mdec::new();

        // Build a 1-node cyclic linked list at 0x1000 pointing back to itself (0 words payload)
        ram[0x1000..0x1004].copy_from_slice(&0x0000_1000u32.to_le_bytes());

        dma.set_dpcr_raw(1 << 11);
        let mut dev = DmaDevices {
            ram: &mut ram,
            gpu: &mut gpu,
            spu: &mut spu,
            cdrom: &mut cdrom,
            mdec: &mut mdec,
        };
        dma.write_channel(2, 0, 0x1000, &mut dev);
        let mut res = dma.write_channel(2, 2, 0x0100_0401, &mut dev);
        assert!(
            res.resume_delay_cycles.is_some(),
            "long/cyclic chain must yield slice"
        );

        // Resume slices until hard MAX_DMA_CHAIN_NODES safety bound finishes it
        let mut slices = 0usize;
        while res.resume_delay_cycles.is_some() {
            res = dma.step_gpu_linked_list(dev.ram, dev.gpu);
            slices += 1;
            assert!(slices <= (MAX_DMA_CHAIN_NODES / DMA_SLICE_MAX_NODES) + 2);
        }
        assert_eq!(dma.channel(2).chcr & (1 << 24), 0, "DMA2 must clear busy");
    }

    #[test]
    fn dma2_sync_mode_0_burst_transfers_words_without_modifying_madr_or_bcr() {
        let mut dma = DmaController::new();
        let mut ram = alloc_ram();
        let mut gpu = SoftwareGpu::new();
        let mut spu = Spu::new();
        let mut cdrom = CdRom::new();
        let mut mdec = Mdec::new();

        // Issue GP0(A0h) 4x1 CPU->VRAM at (16, 0)
        gpu.write_gp0(0xA000_0000);
        gpu.write_gp0(16);
        gpu.write_gp0((1 << 16) | 4);

        ram[0x4000..0x4004].copy_from_slice(&0x5555_AAAAu32.to_le_bytes());
        ram[0x4004..0x4008].copy_from_slice(&0x1234_5678u32.to_le_bytes());

        // Enable DMA2 and fire SyncMode=0 (burst) + manual trigger (bit 28) + start (bit 24) + from_ram (bit 0)
        dma.set_dpcr_raw(1 << 11);
        let mut dev = DmaDevices {
            ram: &mut ram,
            gpu: &mut gpu,
            spu: &mut spu,
            cdrom: &mut cdrom,
            mdec: &mut mdec,
        };
        dma.write_channel(2, 0, 0x4000, &mut dev);
        dma.write_channel(2, 1, 2, &mut dev);
        dma.write_channel(2, 2, 0x1100_0001, &mut dev);

        assert_eq!(&dev.gpu.vram()[16..20], &[0xAAAA, 0x5555, 0x5678, 0x1234]);
        assert_eq!(
            dma.channel(2).madr,
            0x4000,
            "SyncMode 0 preserves MADR on hardware"
        );
        assert_eq!(
            dma.channel(2).bcr,
            2,
            "SyncMode 0 preserves BCR on hardware"
        );
        assert_ne!(
            dev.gpu.read_gpustat() & (1 << 26),
            0,
            "GPU must return to Ready-for-Cmd after burst CPU->VRAM transfer"
        );
    }

    #[test]
    fn dma4_spu_roundtrips_payload_between_main_ram_and_spu_ram() {
        let mut dma = DmaController::new();
        let mut ram = alloc_ram();
        let mut gpu = SoftwareGpu::new();
        let mut spu = Spu::new();
        let mut cdrom = CdRom::new();
        let mut mdec = Mdec::new();

        let msg = b"Hello there   :)";
        ram[0x5000..0x5010].copy_from_slice(msg);

        // Enable DMA4 (bit 19 in DPCR)
        dma.set_dpcr_raw(1 << 19);

        // Write 4 words (16 bytes) from Main RAM 0x5000 -> SPU RAM 0x1010 (0x0202 * 8)
        spu.write16(0x1F80_1DA6, 0x0202);
        spu.write16(0x1F80_1DAA, 0xC020); // DMA write mode
        let mut dev = DmaDevices {
            ram: &mut ram,
            gpu: &mut gpu,
            spu: &mut spu,
            cdrom: &mut cdrom,
            mdec: &mut mdec,
        };
        dma.write_channel(4, 0, 0x5000, &mut dev);
        dma.write_channel(4, 1, (1 << 16) | 4, &mut dev);
        let w_res = dma.write_channel(4, 2, 0x0100_0201, &mut dev);
        assert!(w_res.spu_dma_delay_cycles.is_some());
        assert_ne!(dma.channel(4).chcr & (1 << 24), 0); // Busy during transfer
        dma.finish_spu_dma(dev.ram, dev.spu);
        assert_eq!(dma.channel(4).chcr & (1 << 24), 0);
        assert_eq!(&dev.spu.ram()[0x1010..0x1020], msg);

        // Read back 4 words from SPU RAM 0x1010 -> Main RAM 0x6000
        dev.spu.write16(0x1F80_1DA6, 0x0202);
        dev.spu.write16(0x1F80_1DAA, 0xC030); // DMA read mode
        dma.write_channel(4, 0, 0x6000, &mut dev);
        dma.write_channel(4, 1, (1 << 16) | 4, &mut dev);
        let r_res = dma.write_channel(4, 2, 0x0100_0200, &mut dev);
        assert!(r_res.spu_dma_delay_cycles.is_some());
        dma.finish_spu_dma(dev.ram, dev.spu);
        assert_eq!(&dev.ram[0x6000..0x6010], msg);
    }

    #[test]
    fn dpcr_enable_starts_channel_already_armed_in_chcr() {
        let mut dma = DmaController::new();
        let mut ram = alloc_ram();
        let mut gpu = SoftwareGpu::new();
        let mut spu = Spu::new();
        let mut cdrom = CdRom::new();
        let mut mdec = Mdec::new();

        ram[0x1000..0x1004].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
        spu.write16(0x1F80_1DA6, 0x0400); // 0x2000
        spu.write16(0x1F80_1DAA, 0x8020); // DMA write mode

        let mut dev = DmaDevices {
            ram: &mut ram,
            gpu: &mut gpu,
            spu: &mut spu,
            cdrom: &mut cdrom,
            mdec: &mut mdec,
        };
        // Arm DMA4 CHCR BEFORE enabling bit 19 in DPCR (exact PlayADPCMSample.asm sequence!)
        dma.write_channel(4, 0, 0x1000, &mut dev);
        dma.write_channel(4, 1, (1 << 16) | 1, &mut dev);
        let pre = dma.write_channel(4, 2, 0x0100_0201, &mut dev);
        assert!(pre.spu_dma_delay_cycles.is_none());

        // Enabling DMA4 in DPCR must immediately start the armed transfer and raise SPUSTAT.10!
        let post = dma.write_dpcr(1 << 19, &mut dev);
        assert!(post.spu_dma_delay_cycles.is_some());
        assert_ne!(dev.spu.spustat() & (1 << 10), 0);

        dma.finish_spu_dma(dev.ram, dev.spu);
        assert_eq!(dev.spu.spustat() & (1 << 10), 0);
        assert_eq!(
            &dev.spu.ram()[0x2000..0x2004],
            &0xCAFE_BABEu32.to_le_bytes()
        );
    }
}
