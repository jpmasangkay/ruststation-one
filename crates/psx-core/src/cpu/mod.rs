pub mod cached;
pub mod cop0;
pub mod decode;
#[cfg(feature = "jit")]
pub mod jit;

pub use cached::CachedInterpreter;
pub use cop0::{Cop0, ExceptionCode};

/// Selectable CPU execution engine tier.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CpuMode {
    /// Tier-1: 100% safe reference single-instruction interpreter.
    #[default]
    Interpreter,
    /// Tier-2: 100% safe pre-decoded basic-block cached interpreter (4 KB page invalidation).
    Cached,
    /// Tier-3: Feature-gated `dynasmrt` JIT + 64 KB software fastmem LUT (falls back to `Cached` if unavailable).
    Jit,
}

impl CpuMode {
    /// Returns the fastest supported CPU engine on the current build target.
    #[must_use]
    pub const fn default_native() -> Self {
        #[cfg(all(
            feature = "jit",
            any(target_arch = "x86_64", target_arch = "aarch64"),
            not(target_os = "ios"),
            not(target_arch = "wasm32")
        ))]
        {
            Self::Jit
        }
        #[cfg(not(all(
            feature = "jit",
            any(target_arch = "x86_64", target_arch = "aarch64"),
            not(target_os = "ios"),
            not(target_arch = "wasm32")
        )))]
        {
            Self::Cached
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Interpreter => "INTERP",
            Self::Cached => "CACHED",
            Self::Jit => "JIT",
        }
    }
}

/// Architectural snapshot used for lockstep differential verification (`--diff-trace`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuDiffState {
    pub pc: u32,
    pub regs: [u32; 32],
    pub hi: u32,
    pub lo: u32,
    pub sr: u32,
    pub cause: u32,
    pub gte_flag: u32,
}

impl CpuDiffState {
    #[inline]
    #[must_use]
    pub const fn capture(cpu: &Cpu) -> Self {
        Self {
            pc: cpu.pc,
            regs: cpu.regs,
            hi: cpu.hi,
            lo: cpu.lo,
            sr: cpu.cop0.sr,
            cause: cpu.cop0.cause,
            gte_flag: cpu.gte.ctrl_regs[31],
        }
    }
}

use crate::bus::{Bus, BusError, GpuBackend, Segment, decode_virtual_addr};
use crate::gte::Gte;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

const ICACHE_LINES: usize = 256;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PendingLoad {
    pub reg: u8,
    pub val: u32,
}

fn alloc_boxed_u32<const N: usize>() -> Box<[u32; N]> {
    match vec![0u32; N].into_boxed_slice().try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("allocated slice length always matches N"),
    }
}

#[derive(Clone, Debug)]
struct ICache {
    /// Upper tag `[31:12]` | valid bitmask in bits `[3:0]` (1 bit per word in the 4-word line).
    tags: Box<[u32; ICACHE_LINES]>,
    /// `256 * 4 = 1024` cached 32-bit instruction words (`4 KB` total).
    words: Box<[u32; ICACHE_LINES * 4]>,
}

impl Serialize for ICache {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.tags.as_slice(), self.words.as_slice()).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ICache {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (tags_vec, words_vec): (Vec<u32>, Vec<u32>) = Deserialize::deserialize(deserializer)?;
        let mut cache = Self::new();
        if tags_vec.len() == ICACHE_LINES {
            cache.tags.copy_from_slice(&tags_vec);
        }
        if words_vec.len() == ICACHE_LINES * 4 {
            cache.words.copy_from_slice(&words_vec);
        }
        Ok(cache)
    }
}

impl Default for ICache {
    fn default() -> Self {
        Self::new()
    }
}

impl ICache {
    fn new() -> Self {
        Self {
            tags: alloc_boxed_u32::<ICACHE_LINES>(),
            words: alloc_boxed_u32::<{ ICACHE_LINES * 4 }>(),
        }
    }

    #[inline(always)]
    fn invalidate_addr(&mut self, vaddr: u32) {
        let line = ((vaddr >> 4) & 0xFF) as usize;
        self.tags[line] = 0;
    }
}

/// Sony PlayStation MIPS R3000A CPU (`CW33300` @ 33.8688 MHz).
#[repr(C, align(64))]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cpu {
    pub regs: [u32; 32],
    pub pc: u32,
    pub next_pc: u32,
    pub current_pc: u32,
    pub last_opcode: u32,
    pub hi: u32,
    pub lo: u32,

    pub cop0: Cop0,
    pub gte: Gte,

    /// Two-slot load-delay pipeline (`in_flight_load` commits at end of current step;
    /// `queued_load` promotes at start of next step).
    pub(crate) in_flight_load: PendingLoad,
    pub(crate) queued_load: PendingLoad,

    /// Branch delay slot tracking.
    pub(crate) in_branch_delay: bool,
    pub(crate) next_is_branch: bool,
    pub(crate) branch_taken: bool,
    pub(crate) next_branch_taken: bool,

    /// Previous `SR` held for 1 instruction after `MTC0 SR` (R3000A IRQ enable/mask hazard).
    pub(crate) sr_irq_delay: Option<u32>,

    /// Monotonic CPU cycle counter and GTE (`COP2`) completion timestamp for hardware busy-stalls.
    pub(crate) cycle_count: u64,
    pub(crate) gte_busy_until: u64,
    /// Total retired instructions (used for lockstep `--diff-trace` verification).
    #[serde(skip)]
    pub(crate) retired_insns: u64,

    /// Transient PGXP shadow vertices accompanying `in_flight_load` / `queued_load`.
    #[serde(skip)]
    pub(crate) in_flight_pgxp: crate::pgxp::PgxpVertex,
    #[serde(skip)]
    pub(crate) queued_pgxp: crate::pgxp::PgxpVertex,

    icache: ICache,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new_reset()
    }
}

impl Cpu {
    #[must_use]
    pub fn new_reset() -> Self {
        Self {
            regs: [0; 32],
            pc: 0xBFC0_0000,
            next_pc: 0xBFC0_0004,
            current_pc: 0xBFC0_0000,
            last_opcode: 0,
            hi: 0,
            lo: 0,
            cop0: Cop0::new_reset(),
            gte: Gte::new(),
            in_flight_load: PendingLoad::default(),
            queued_load: PendingLoad::default(),
            in_branch_delay: false,
            next_is_branch: false,
            branch_taken: false,
            next_branch_taken: false,
            sr_irq_delay: None,
            cycle_count: 0,
            gte_busy_until: 0,
            retired_insns: 0,
            in_flight_pgxp: crate::pgxp::PgxpVertex::INVALID,
            queued_pgxp: crate::pgxp::PgxpVertex::INVALID,
            icache: ICache::new(),
        }
    }

    /// Writes an immediate ALU result to `reg`, canceling any in-flight delayed load to `reg`.
    #[inline(always)]
    pub(crate) fn set_reg(&mut self, reg: u8, val: u32) {
        debug_assert!(reg < 32);
        if self.in_flight_load.reg == reg {
            self.in_flight_load.reg = 0;
        }
        if reg != 0 {
            self.regs[reg as usize] = val;
        }
    }

    /// Queues a 1-instruction delayed load (`LW`/`LH`/`LB`/`LWL`/`LWR`/`MFC0`/`MFC2`/`CFC2`).
    #[inline(always)]
    pub(crate) fn queue_load(&mut self, reg: u8, val: u32) {
        debug_assert!(reg < 32);
        if self.in_flight_load.reg == reg {
            self.in_flight_load.reg = 0;
        }
        if reg != 0 {
            self.queued_load = PendingLoad { reg, val };
        }
    }

    /// Queues a delayed load accompanied by a PGXP shadow vertex (for `LW` / `MFC2`).
    #[inline(always)]
    pub(crate) fn queue_load_pgxp(&mut self, reg: u8, val: u32, pgxp: crate::pgxp::PgxpVertex) {
        self.queue_load(reg, val);
        if reg != 0 {
            self.queued_pgxp = pgxp;
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn retired_insns(&self) -> u64 {
        self.retired_insns
    }

    #[cfg(feature = "jit")]
    #[inline(always)]
    #[must_use]
    pub(crate) fn icache_tags_mut_ptr(&mut self) -> *mut u32 {
        self.icache.tags.as_mut_ptr()
    }

    /// Returns `true` if every 32-bit instruction in `[phys, phys + insn_count * 4)` (within one
    /// 4 KB page) is currently resident and valid in the 4 KB instruction cache.
    #[inline]
    #[must_use]
    pub(crate) fn icache_range_valid(&self, phys: u32, insn_count: usize) -> bool {
        debug_assert!(insn_count > 0 && insn_count <= 64);
        let first_word = ((phys >> 2) & 0x3) as usize;
        let last_phys = phys + ((insn_count as u32 - 1) << 2);
        let first_line = ((phys >> 4) & 0xFF) as usize;
        let last_line = ((last_phys >> 4) & 0xFF) as usize;
        let last_word = ((last_phys >> 2) & 0x3) as usize;
        let tag = phys & 0xFFFF_F000;
        let tags = &self.icache.tags;

        let mut line = first_line;
        while line <= last_line {
            let mut want_mask = 0x0Fu32;
            if line == first_line {
                want_mask &= (0x0Fu32 << first_word) & 0x0F;
            }
            if line == last_line {
                want_mask &= (1u32 << (last_word + 1)) - 1;
            }
            let entry = tags[line];
            if (entry & 0xFFFF_F000) != tag || (entry & want_mask) != want_mask {
                return false;
            }
            line += 1;
        }
        true
    }

    /// Reads an instruction word from I-Cache if `cacheable` and resident, otherwise from `bus`.
    #[inline]
    #[must_use]
    pub(crate) fn peek_code_word<G: GpuBackend>(
        &self,
        bus: &Bus<G>,
        vaddr: u32,
        cacheable: bool,
    ) -> Option<u32> {
        if cacheable {
            let addr = decode_virtual_addr(vaddr);
            let line = ((addr.phys >> 4) & 0xFF) as usize;
            let word_idx = ((addr.phys >> 2) & 0x03) as usize;
            let tag = addr.phys & 0xFFFF_F000;
            let entry = self.icache.tags[line];
            if (entry & 0xFFFF_F000) == tag && (entry & (1u32 << word_idx)) != 0 {
                return Some(self.icache.words[(line << 2) | word_idx]);
            }
        }
        bus.peek_code_word(vaddr)
    }

    /// Returns `true` when `vaddr` is eligible for I-Cache lookup under the current `BIU_CONFIG`.
    #[inline(always)]
    #[must_use]
    pub(crate) fn is_addr_cacheable<G: GpuBackend>(bus: &Bus<G>, vaddr: u32) -> bool {
        if (bus.biu_config() & (1 << 11)) == 0 {
            return false;
        }
        let addr = decode_virtual_addr(vaddr);
        addr.segment == Segment::Kseg0
            || (addr.segment == Segment::Kuseg && addr.phys < 0x2000_0000)
    }

    /// Reads `reg` with hardware `LWL`/`LWR` forwarding (merges against an in-flight load to `reg`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn read_reg_for_lwl_lwr(&self, reg: u8) -> u32 {
        if self.in_flight_load.reg == reg && reg != 0 {
            self.in_flight_load.val
        } else {
            self.regs[reg as usize]
        }
    }

    /// Enters a MIPS exception (`general` vector `0x8000_0080`/`0xBFC0_0180`, or `debug` vector `0x8000_0040`/`0xBFC0_0140`).
    #[cold]
    pub(crate) fn raise_exception(
        &mut self,
        code: ExceptionCode,
        cop_ce: u8,
        is_debug_vector: bool,
    ) {
        // Any load from instruction N-1 completes before entering the exception handler
        if self.in_flight_load.reg != 0 {
            self.regs[self.in_flight_load.reg as usize] = self.in_flight_load.val;
            self.in_flight_load.reg = 0;
        }
        // Any load initiated by the faulting instruction itself is aborted
        self.queued_load = PendingLoad::default();

        // Push 3-level [KU, IE] mode stack left by 2 bits; clear KUc & IEc
        let pushed_modes = (self.cop0.sr & 0x3F) << 2;
        self.cop0.sr = (self.cop0.sr & !0x3F) | (pushed_modes & 0x3F);

        // Update CAUSE: preserve IP bits (8..15), set ExcCode (2..6), CE (28..29), BD (31), BT (30)
        let mut cause = self.cop0.cause & 0x0000_FF00;
        cause |= (code as u32) << 2;
        cause |= ((cop_ce & 0x03) as u32) << 28;

        if self.in_branch_delay {
            cause |= 1 << 31; // BD
            if self.branch_taken {
                cause |= 1 << 30; // BT
            }
            self.cop0.epc = self.current_pc.wrapping_sub(4);
            self.cop0.jumpdest = self.pc;
        } else {
            self.cop0.epc = self.current_pc;
        }
        self.cop0.cause = cause;

        let vector = match (self.cop0.is_bev(), is_debug_vector) {
            (false, false) => 0x8000_0080,
            (true, false) => 0xBFC0_0180,
            (false, true) => 0x8000_0040,
            (true, true) => 0xBFC0_0140,
        };
        self.pc = vector;
        self.next_pc = vector.wrapping_add(4);
        self.in_branch_delay = false;
        self.next_is_branch = false;
        self.branch_taken = false;
        self.next_branch_taken = false;
        self.sr_irq_delay = None;
        self.regs[0] = 0;
    }

    /// Fetches a 32-bit instruction word, checking I-Cache in `KSEG0` / `KUSEG` when enabled.
    #[inline]
    fn fetch_instruction<G: GpuBackend>(
        &mut self,
        bus: &mut Bus<G>,
        vaddr: u32,
    ) -> Result<(u32, u64), BusError> {
        let addr = decode_virtual_addr(vaddr);
        let icache_enabled = (bus.biu_config() & (1 << 11)) != 0;
        let cacheable = icache_enabled
            && (addr.segment == Segment::Kseg0
                || (addr.segment == Segment::Kuseg && addr.phys < 0x2000_0000));

        if cacheable {
            let line = ((addr.phys >> 4) & 0xFF) as usize;
            let word_idx = ((addr.phys >> 2) & 0x03) as usize;
            let valid_bit = 1u32 << word_idx;
            let tag = addr.phys & 0xFFFF_F000;
            let entry_tag = self.icache.tags[line];

            if (entry_tag & 0xFFFF_F000) == tag && (entry_tag & valid_bit) != 0 {
                return Ok((self.icache.words[(line << 2) | word_idx], 1));
            }

            // I-Cache miss: refill from `word_idx..4` to end of 16-byte cache line
            let mut valid_mask = if (entry_tag & 0xFFFF_F000) == tag {
                entry_tag & 0x0F
            } else {
                0
            };
            let base_vaddr = vaddr & !0x0F;
            let mut total_cycles = 2u64;
            for w in word_idx..4 {
                let (word, c) = bus.read32(base_vaddr + (w as u32) * 4)?;
                self.icache.words[(line << 2) | w] = word;
                valid_mask |= 1u32 << w;
                total_cycles += if w == word_idx { c } else { 1 };
            }
            self.icache.tags[line] = tag | valid_mask;
            return Ok((self.icache.words[(line << 2) | word_idx], total_cycles));
        }

        bus.read32(vaddr)
    }

    #[inline(always)]
    pub(crate) fn invalidate_icache_line(&mut self, vaddr: u32) {
        self.icache.invalidate_addr(vaddr);
    }

    /// Invalidates any cached instruction line matching physical RAM write at `vaddr`.
    #[inline(always)]
    pub(crate) fn notify_ram_write(&mut self, vaddr: u32) {
        let addr = decode_virtual_addr(vaddr);
        if addr.phys < 0x0080_0000 {
            let line = ((addr.phys >> 4) & 0xFF) as usize;
            let entry_tag = self.icache.tags[line];
            if ((entry_tag ^ addr.phys) & 0x001F_F000) == 0 {
                self.icache.tags[line] = 0;
            }
        }
    }

    /// Computes hardware R3000A COP2 stall cycles if GTE is still busy when a `COP2`
    /// instruction reaches EX stage (`t_ex`). Hardware incurs `(busy_until - t_ex) + 1`
    /// stall cycles when busy, and `0` stall cycles when `t_ex >= busy_until`.
    #[inline(always)]
    pub(crate) fn stall_for_gte(&self, fetch_cycles: u64) -> u64 {
        let t_ex = self
            .cycle_count
            .saturating_add(fetch_cycles.saturating_sub(1));
        if t_ex < self.gte_busy_until {
            (self.gte_busy_until - t_ex) + 1
        } else {
            0
        }
    }

    /// Executes a single R3000A instruction and returns elapsed master clock cycles.
    #[inline]
    pub fn step_instruction<G: GpuBackend>(&mut self, bus: &mut Bus<G>) -> u64 {
        debug_assert_eq!(self.regs[0], 0, "$zero invariant violated before step");

        // 1. Promote previous instruction's queued delayed load into `in_flight_load`
        self.in_flight_load = self.queued_load;
        self.queued_load = PendingLoad::default();
        self.in_flight_pgxp = self.queued_pgxp;
        self.queued_pgxp = crate::pgxp::PgxpVertex::INVALID;

        self.current_pc = self.pc;
        self.in_branch_delay = self.next_is_branch;
        self.branch_taken = self.next_branch_taken;
        self.next_is_branch = false;
        self.next_branch_taken = false;

        // 2. Sample hardware & software interrupts synchronously (respecting 1-insn MTC0 SR hazard)
        let hw_irq = bus.irq_pending();
        if hw_irq || self.sr_irq_delay.is_some() || (self.cop0.cause & 0x0700) != 0 {
            let effective_sr = self.sr_irq_delay.take().unwrap_or(self.cop0.sr);
            if self.cop0.sync_irq_and_check(hw_irq, effective_sr) {
                if bus.pgxp.is_enabled() && self.in_flight_load.reg != 0 {
                    bus.pgxp
                        .write_gpr(self.in_flight_load.reg, self.in_flight_pgxp);
                }
                self.raise_exception(ExceptionCode::Interrupt, 0, false);
                self.cycle_count = self.cycle_count.saturating_add(1);
                self.retired_insns = self.retired_insns.wrapping_add(1);
                debug_assert_eq!(self.regs[0], 0);
                return 1;
            }
        }

        // 3. Check PC alignment / User-Mode protection and hardware COP0 `BPC` breakpoint.
        // `BPC` comparator latches `DCIC` status bits in parallel even if `AdEL` wins trap priority.
        let pc_addr_err = (self.current_pc & 3) != 0
            || (self.cop0.is_user_mode() && self.current_pc >= 0x8000_0000);
        let bpc_trap = self.cop0.check_exec_breakpoint(self.current_pc);

        if pc_addr_err {
            self.cop0.bad_vaddr = self.current_pc;
            self.raise_exception(ExceptionCode::AddressErrorLoad, 0, false);
            self.cycle_count = self.cycle_count.saturating_add(1);
            self.retired_insns = self.retired_insns.wrapping_add(1);
            debug_assert_eq!(self.regs[0], 0);
            return 1;
        }

        if bpc_trap {
            self.raise_exception(ExceptionCode::Breakpoint, 0, true);
            self.cycle_count = self.cycle_count.saturating_add(1);
            self.retired_insns = self.retired_insns.wrapping_add(1);
            debug_assert_eq!(self.regs[0], 0);
            return 1;
        }

        // 5. Fetch instruction word
        let (instr, fetch_cycles) = match self.fetch_instruction(bus, self.current_pc) {
            Ok(res) => res,
            Err(_) => {
                self.raise_exception(ExceptionCode::InstructionBusError, 0, false);
                self.cycle_count = self.cycle_count.saturating_add(4);
                self.retired_insns = self.retired_insns.wrapping_add(1);
                debug_assert_eq!(self.regs[0], 0);
                return 4;
            }
        };
        let mut cycles = fetch_cycles;
        self.last_opcode = instr;

        // Advance PC pipeline before decoding
        self.pc = self.next_pc;
        self.next_pc = self.next_pc.wrapping_add(4);

        // 6. Decode and execute instruction
        cycles += self.decode_and_execute(instr, fetch_cycles, bus);

        // 7. Commit `in_flight_load` unless canceled by delay-slot overwrite or exception
        if self.in_flight_load.reg != 0 {
            let r = self.in_flight_load.reg;
            self.regs[r as usize] = self.in_flight_load.val;
            if bus.pgxp.is_enabled() {
                bus.pgxp.write_gpr(r, self.in_flight_pgxp);
            }
            self.in_flight_load.reg = 0;
        }

        self.regs[0] = 0;
        self.cycle_count = self.cycle_count.saturating_add(cycles);
        self.retired_insns = self.retired_insns.wrapping_add(1);
        debug_assert_eq!(self.regs[0], 0, "$zero invariant violated after step");
        cycles
    }
}
