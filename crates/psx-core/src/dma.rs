use crate::bus::{GpuBackend, RAM_BYTES};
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

/// Side effects produced by a DMA register write or resumed DMA slice.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DmaStepResult {
    /// True if `DICR.31` transitioned `0 -> 1` and `IRQ3` must be edge-latched into `I_STAT`.
    pub irq3_pulse: bool,
    /// Optional cycle delay to schedule `EventKind::DmaSliceResume` for a multi-slice `DMA2` chain.
    pub resume_delay_cycles: Option<u64>,
}

/// Complete 7-channel PlayStation 1 DMA controller (`0x1F80_1080..=0x1F80_10FF`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DmaController {
    channels: [DmaChannelRegs; DMA_CHANNEL_COUNT],
    dpcr: u32,
    dicr: u32,
    active_gpu_chain: Option<ActiveGpuChain>,
    pending_resume_delay: Option<u64>,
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
        }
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

    #[inline]
    pub fn write_dpcr(&mut self, val: u32) {
        self.dpcr = val;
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
        ram: &mut [u8; RAM_BYTES],
        gpu: &mut G,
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

                let channel_enabled = ((self.dpcr >> (ch * 4 + 3)) & 1) != 0;
                let start_busy = (masked & (1 << 24)) != 0;
                let sync_mode = (masked >> 9) & 3;
                let manual_trigger = (masked & (1 << 28)) != 0;
                // SyncMode 0 starts on manual trigger (bit 28) OR an active hardware DREQ line
                // (DMA2 GPU asserts DREQ in GPUSTAT.25; DMA6 OTC has no hardware DREQ line!).
                let hw_dreq = ch == 2 && (gpu.read_gpustat() & (1 << 25)) != 0;
                let trigger_ok = if sync_mode == 0 {
                    manual_trigger || hw_dreq
                } else {
                    true
                };

                if channel_enabled && start_busy && trigger_ok {
                    self.start_channel_transfer(ch, ram, gpu)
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
        ram: &mut [u8; RAM_BYTES],
        gpu: &mut G,
    ) -> DmaStepResult {
        let chcr = self.channels[ch].chcr;
        let sync_mode = (chcr >> 9) & 3;
        let from_ram = (chcr & 1) != 0;
        let step_bytes: u32 = if (chcr & 2) != 0 { (-4i32) as u32 } else { 4 };

        match ch {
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
                                ram[off],
                                ram[off + 1],
                                ram[off + 2],
                                ram[off + 3],
                            ]);
                            gpu.write_gp0(word);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    } else {
                        for _ in 0..words {
                            let word = gpu.read_gpuread();
                            let off = (addr & 0x001F_FFFC) as usize;
                            ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    }

                    DmaStepResult {
                        irq3_pulse: self.complete_channel(2),
                        resume_delay_cycles: None,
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
                                ram[off],
                                ram[off + 1],
                                ram[off + 2],
                                ram[off + 3],
                            ]);
                            gpu.write_gp0(word);
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    } else {
                        for _ in 0..words {
                            let word = gpu.read_gpuread();
                            let off = (addr & 0x001F_FFFC) as usize;
                            ram[off..off + 4].copy_from_slice(&word.to_le_bytes());
                            addr = addr.wrapping_add(step_bytes) & 0x001F_FFFC;
                        }
                    }

                    self.channels[2].madr = addr;
                    self.channels[2].bcr &= 0x0000_FFFF; // Block count (BA) reaches 0
                    DmaStepResult {
                        irq3_pulse: self.complete_channel(2),
                        resume_delay_cycles: None,
                    }
                }
                2 if from_ram => {
                    self.active_gpu_chain = Some(ActiveGpuChain {
                        next_addr: self.channels[2].madr & 0x00FF_FFFF,
                        total_nodes: 0,
                    });
                    self.step_gpu_linked_list(ram, gpu)
                }
                _ => DmaStepResult {
                    irq3_pulse: self.complete_channel(2),
                    resume_delay_cycles: None,
                },
            },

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
                    ram[off..off + 4].copy_from_slice(&val.to_le_bytes());
                    addr = addr.wrapping_sub(4) & 0x001F_FFFC;
                }
                DmaStepResult {
                    irq3_pulse: self.complete_channel(6),
                    resume_delay_cycles: None,
                }
            }

            // DMA0 (MDECin), DMA1 (MDECout), DMA3 (CDROM), DMA4 (SPU), DMA5 (PIO)
            // Phase 2 completes channel register semantics cleanly (Phase 3 wires real payloads).
            0 | 1 | 3 | 4 | 5 => {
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
                            ram[off..off + 4].copy_from_slice(&0u32.to_le_bytes());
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
        let Some(mut chain) = self.active_gpu_chain else {
            return DmaStepResult::default();
        };

        let mut slice_nodes = 0usize;
        let mut slice_words = 0usize;

        while slice_nodes < DMA_SLICE_MAX_NODES
            && slice_words < DMA_SLICE_MAX_WORDS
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
                };
            }

            let aligned = cur_addr & 0x001F_FFFC;
            let off = aligned as usize;
            let header = u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]);
            let count = (header >> 24) as usize;

            for i in 1..=count {
                let w_off = (aligned.wrapping_add((i as u32) * 4) & 0x001F_FFFC) as usize;
                let word = u32::from_le_bytes([
                    ram[w_off],
                    ram[w_off + 1],
                    ram[w_off + 2],
                    ram[w_off + 3],
                ]);
                gpu.write_gp0(word);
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
            };
        }

        // More packets remain: yield slice back to CPU/scheduler and resume shortly
        self.active_gpu_chain = Some(chain);
        let delay = (slice_words as u64).max(64);
        self.pending_resume_delay = Some(delay);
        DmaStepResult {
            irq3_pulse: false,
            resume_delay_cycles: Some(delay),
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

        // Enable DMA6 master in DPCR (bit 27) and DMA6 IRQ + Master IRQ in DICR
        dma.write_dpcr(0x0800_0000);
        assert!(!dma.write_dicr((1 << 23) | (1 << 22))); // No flags yet -> bit 31 = 0
        assert_eq!(dma.dicr() & (1 << 31), 0);

        // Trigger DMA6 OTC -> sets flag bit 30 -> DICR.31 rises 0->1 -> irq3_pulse = true!
        dma.write_channel(6, 0, 0x1004, &mut ram, &mut gpu);
        dma.write_channel(6, 1, 2, &mut ram, &mut gpu);
        let res1 = dma.write_channel(6, 2, 0x1100_0002, &mut ram, &mut gpu);
        assert!(res1.irq3_pulse);
        assert_ne!(dma.dicr() & (1 << 31), 0);

        // Trigger DMA6 again WITHOUT acknowledging bit 30 -> DICR.31 stays 1 -> NO second pulse!
        let res2 = dma.write_channel(6, 2, 0x1100_0002, &mut ram, &mut gpu);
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

        // Issue GP0(A0h) 4x1 CPU->VRAM at (0, 0)
        gpu.write_gp0(0xA000_0000);
        gpu.write_gp0(0x0000_0000);
        gpu.write_gp0((1 << 16) | 4);

        // Put 2 words (4 pixels) into RAM at 0x2000
        ram[0x2000..0x2004].copy_from_slice(&0x2222_1111u32.to_le_bytes());
        ram[0x2004..0x2008].copy_from_slice(&0x4444_3333u32.to_le_bytes());

        // Enable DMA2 (bit 11 in DPCR) and send 1 block of 2 words (SyncMode=1, from_ram=1)
        dma.write_dpcr(1 << 11);
        dma.write_channel(2, 0, 0x2000, &mut ram, &mut gpu);
        dma.write_channel(2, 1, (1 << 16) | 2, &mut ram, &mut gpu);
        dma.write_channel(2, 2, 0x0100_0201, &mut ram, &mut gpu);

        assert_eq!(&gpu.vram()[0..4], &[0x1111, 0x2222, 0x3333, 0x4444]);
        assert_eq!(dma.channel(2).madr, 0x2008);
        assert_eq!(dma.channel(2).bcr >> 16, 0);

        // Now read back via GP0(C0h) + DMA2 SyncMode=1 to_ram=0 into RAM 0x3000
        gpu.write_gp0(0xC000_0000);
        gpu.write_gp0(0x0000_0000);
        gpu.write_gp0((1 << 16) | 4);

        dma.write_channel(2, 0, 0x3000, &mut ram, &mut gpu);
        dma.write_channel(2, 1, (1 << 16) | 2, &mut ram, &mut gpu);
        dma.write_channel(2, 2, 0x0100_0200, &mut ram, &mut gpu);

        assert_eq!(&ram[0x3000..0x3008], &ram[0x2000..0x2008]);
    }

    #[test]
    fn dma2_linked_list_slices_and_terminates_cyclic_chains_safely() {
        let mut dma = DmaController::new();
        let mut ram = alloc_ram();
        let mut gpu = SoftwareGpu::new();

        // Build a 1-node cyclic linked list at 0x1000 pointing back to itself (0 words payload)
        ram[0x1000..0x1004].copy_from_slice(&0x0000_1000u32.to_le_bytes());

        dma.write_dpcr(1 << 11);
        dma.write_channel(2, 0, 0x1000, &mut ram, &mut gpu);
        let mut res = dma.write_channel(2, 2, 0x0100_0401, &mut ram, &mut gpu);
        assert!(
            res.resume_delay_cycles.is_some(),
            "long/cyclic chain must yield slice"
        );

        // Resume slices until hard MAX_DMA_CHAIN_NODES safety bound finishes it
        let mut slices = 0usize;
        while res.resume_delay_cycles.is_some() {
            res = dma.step_gpu_linked_list(&ram, &mut gpu);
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

        // Issue GP0(A0h) 4x1 CPU->VRAM at (16, 0)
        gpu.write_gp0(0xA000_0000);
        gpu.write_gp0(16);
        gpu.write_gp0((1 << 16) | 4);

        ram[0x4000..0x4004].copy_from_slice(&0x5555_AAAAu32.to_le_bytes());
        ram[0x4004..0x4008].copy_from_slice(&0x1234_5678u32.to_le_bytes());

        // Enable DMA2 and fire SyncMode=0 (burst) + manual trigger (bit 28) + start (bit 24) + from_ram (bit 0)
        dma.write_dpcr(1 << 11);
        dma.write_channel(2, 0, 0x4000, &mut ram, &mut gpu);
        dma.write_channel(2, 1, 2, &mut ram, &mut gpu);
        dma.write_channel(2, 2, 0x1100_0001, &mut ram, &mut gpu);

        assert_eq!(&gpu.vram()[16..20], &[0xAAAA, 0x5555, 0x5678, 0x1234]);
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
            gpu.read_gpustat() & (1 << 26),
            0,
            "GPU must return to Ready-for-Cmd after burst CPU->VRAM transfer"
        );
    }
}
