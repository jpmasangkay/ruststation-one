//! Tier-3: Feature-gated (`feature = "jit"`) single-pass `dynasm-rs` JIT with 64 KB software
//! page-table fastmem, 4 KB per-page invalidation, static load-delay folding, and direct block
//! chaining. All `unsafe` code in the entire workspace is isolated inside `cpu/jit/`.

#![allow(unsafe_code)]

pub mod aa64;
pub mod fastmem;
#[cfg(target_arch = "x86_64")]
pub mod x64;

use super::Cpu;
use super::cached::{
    BIOS_PAGE_IDX, BlockMeta, DecodedOp, MAX_BLOCK_INSNS, can_enter_block, classify_code_pc,
    decode_basic_block,
};
use crate::bus::{Bus, CODE_PAGE_COUNT, GpuBackend, RAM_BYTES};
use core::ffi::c_void;
use fastmem::FastmemLut;
use std::collections::HashMap;

/// Direct-mapped JIT block dispatch table size (power of two).
pub(crate) const DISPATCH_SIZE: usize = 65_536;
pub(crate) const DISPATCH_MASK: u32 = (DISPATCH_SIZE as u32) - 1;
/// Sentinel offset meaning no compiled block occupies a slot.
pub(crate) const EMPTY_OFFSET: u32 = u32::MAX;
/// Sentinel offset meaning `pc` starts with an unsupported or MMIO-first instruction (skip JIT).
pub(crate) const SKIP_OFFSET: u32 = u32::MAX - 1;
/// Initial executable buffer size (`64 KB`, growing dynamically so `commit()` W^X toggles stay tiny).
pub(crate) const CODE_CACHE_INITIAL_BYTES: usize = 64 * 1024;
/// Executable code size threshold (`12 MB`) before resetting the arena.
pub(crate) const CODE_CACHE_RESET_BYTES: usize = 12 * 1024 * 1024;
/// Maximum direct block-link entries.
pub(crate) const MAX_LINKS: usize = 131_072;
/// Maximum cached raw MIPS instruction words kept for zero-recompile page-gen revalidation (`4 MB`).
const MAX_SLOT_WORDS: usize = 1_048_576;
/// Consecutive zero-instruction exits (with valid I-Cache) before tagging a block `SKIP_OFFSET`.
const ZERO_EXEC_SKIP_THRESHOLD: u8 = 4;
/// 64-byte sub-page line shift for the 4 KB `code_line_bitmap` (avoids false SMC on code+data pages).
const CODE_LINE_SHIFT: usize = 6;

/// Context flag bits shared between `JitCtx::flags` and `JitDispatchSlot`.
pub(crate) const FLAG_CACHEABLE: u32 = 1 << 0;
pub(crate) const FLAG_CU2_ENABLED: u32 = 1 << 1;
pub(crate) const FLAG_PGXP_ENABLED: u32 = 1 << 2;

/// Power-of-two (32-byte) direct-mapped dispatch entry read directly by emitted JIT code.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct JitDispatchSlot {
    pub start_vaddr: u32,
    pub flags_mask: u32,
    pub flags_val: u32,
    pub code_offset: u32,
    pub page_idx: u16,
    pub _pad: u16,
    pub page_gen: u32,
    pub worst_fast_cycles: u32,
    pub _pad2: u32,
}

const _: () = assert!(core::mem::size_of::<JitDispatchSlot>() == 32);

impl Default for JitDispatchSlot {
    fn default() -> Self {
        Self {
            start_vaddr: 0,
            flags_mask: 0,
            flags_val: 0,
            code_offset: EMPTY_OFFSET,
            page_idx: BIOS_PAGE_IDX,
            _pad: 0,
            page_gen: 0,
            worst_fast_cycles: 0,
            _pad2: 0,
        }
    }
}

/// Shared execution context passed as the sole argument to the native JIT trampoline.
#[repr(C)]
pub(crate) struct JitCtx {
    pub cpu: *mut Cpu,
    pub bus: *mut c_void,
    pub read_lut: *const *const u8,
    pub write_lut: *const *mut u8,
    pub page_gen: *mut u32,
    pub code_bitmap: *const u64,
    pub open_bus: *mut u32,
    pub icache_tags: *mut u32,
    pub code_base: *const u8,
    pub dispatch_table: *const JitDispatchSlot,
    pub link_offsets: *const u32,

    pub downcount: i64,
    pub safe_remaining: i64,
    pub executed_cycles: u64,
    pub executed_insns: u64,
    pub entry_offset: u64,

    pub flags: u32,
    pub allow_chain: u32,
    pub scratch_branch_target: u32,
    pub scratch_branch_taken: u32,
    pub scratch_delay_val: u32,
    pub scratch_tmp: u32,
    pub scratch_ptr: u64,

    pub gte_read_data: extern "C" fn(*mut Cpu, u32) -> u32,
    pub gte_read_ctrl: extern "C" fn(*mut Cpu, u32) -> u32,
    pub gte_write_data: extern "C" fn(*mut Cpu, u32, u32),
    pub gte_write_ctrl: extern "C" fn(*mut Cpu, u32, u32),
    pub gte_execute: extern "C" fn(*mut Cpu, u32) -> u64,
    pub mark_page_dirty: extern "C" fn(*mut c_void, u32),
}

extern "C" fn helper_gte_read_data(cpu: *mut Cpu, rd: u32) -> u32 {
    // SAFETY: `cpu` is a valid, exclusively borrowed `Cpu` pointer for the duration of `run`.
    unsafe { (*cpu).gte.read_data(rd as u8) }
}

extern "C" fn helper_gte_read_ctrl(cpu: *mut Cpu, rd: u32) -> u32 {
    // SAFETY: `cpu` is a valid, exclusively borrowed `Cpu` pointer for the duration of `run`.
    unsafe { (*cpu).gte.read_ctrl(rd as u8) }
}

extern "C" fn helper_gte_write_data(cpu: *mut Cpu, rd: u32, val: u32) {
    // SAFETY: `cpu` is a valid, exclusively borrowed `Cpu` pointer for the duration of `run`.
    unsafe { (*cpu).gte.write_data(rd as u8, val) }
}

extern "C" fn helper_gte_write_ctrl(cpu: *mut Cpu, rd: u32, val: u32) {
    // SAFETY: `cpu` is a valid, exclusively borrowed `Cpu` pointer for the duration of `run`.
    unsafe { (*cpu).gte.write_ctrl(rd as u8, val) }
}

extern "C" fn helper_gte_execute(cpu: *mut Cpu, instr: u32) -> u64 {
    // SAFETY: `cpu` is a valid, exclusively borrowed `Cpu` pointer for the duration of `run`.
    unsafe { (*cpu).gte.execute(instr) }
}

extern "C" fn helper_mark_page_dirty<G: GpuBackend>(bus: *mut c_void, phys_addr: u32) {
    // SAFETY: `bus` was created from `&mut Bus<G>` in `JitEngine::try_run`, and JIT code is
    // suspended on the stack for the duration of this helper call (no concurrent aliasing).
    unsafe {
        let bus_ref = &mut *bus.cast::<Bus<G>>();
        bus_ref.mark_ram_addr_dirty(phys_addr);
    }
}

/// Outgoing constant-target block link emitted during compilation.
#[derive(Copy, Clone, Debug)]
pub(crate) struct EmittedLink {
    pub link_id: u32,
    pub target_pc: u32,
}

/// Result returned by a native backend after compiling one basic block.
#[derive(Clone, Debug)]
pub(crate) struct CompiledBlock {
    pub chain_offset: u32,
    pub links: Vec<EmittedLink>,
}

/// Direct-mapped dispatch hash matching the inline JIT dispatch stub.
#[inline(always)]
pub(crate) const fn dispatch_slot(vaddr: u32) -> usize {
    (((vaddr >> 2) ^ (vaddr >> 18)) & DISPATCH_MASK) as usize
}

/// Precomputed `(flags_mask, flags_val)` for `BlockMeta`.
#[inline(always)]
pub(crate) const fn block_flags(meta: &BlockMeta) -> (u32, u32) {
    let mut mask = FLAG_CACHEABLE | FLAG_PGXP_ENABLED;
    let mut val = 0u32;
    if meta.cacheable {
        val |= FLAG_CACHEABLE;
    }
    if meta.pgxp_enabled {
        val |= FLAG_PGXP_ENABLED;
    }
    if meta.has_cop2 {
        mask |= FLAG_CU2_ENABLED;
        val |= FLAG_CU2_ENABLED;
    }
    (mask, val)
}

#[derive(Copy, Clone, Debug, Default)]
struct SlotCodeSpan {
    words_start: u32,
    start_phys: u32,
    op_count: u8,
    zero_exec_streak: u8,
}

/// Position-independent Tier-3 JIT engine owning the executable code cache and fastmem LUT.
pub struct JitEngine {
    fastmem: FastmemLut,
    dispatch: Box<[JitDispatchSlot; DISPATCH_SIZE]>,
    slot_spans: Box<[SlotCodeSpan; DISPATCH_SIZE]>,
    slot_words: Vec<u32>,
    /// 32,768-bit (`4 KB`) bitmap covering 2 MB Main RAM in 64-byte lines holding compiled JIT code.
    code_line_bitmap: Box<[u64; CODE_PAGE_COUNT]>,
    link_offsets: Vec<u32>,
    links_by_target: HashMap<u32, Vec<u32>>,
    cached_epoch: u64,
    cached_window_gen: u32,
    #[cfg(target_arch = "x86_64")]
    backend: Option<x64::X64Backend>,
    #[cfg(target_arch = "aarch64")]
    backend: Option<aa64::Aa64Backend>,
}

impl Default for JitEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl JitEngine {
    #[must_use]
    pub fn new() -> Self {
        let dispatch = match vec![JitDispatchSlot::default(); DISPATCH_SIZE]
            .into_boxed_slice()
            .try_into()
        {
            Ok(a) => a,
            Err(_) => unreachable!("dispatch length matches DISPATCH_SIZE"),
        };
        let slot_spans = match vec![SlotCodeSpan::default(); DISPATCH_SIZE]
            .into_boxed_slice()
            .try_into()
        {
            Ok(a) => a,
            Err(_) => unreachable!("slot_spans length matches DISPATCH_SIZE"),
        };
        let code_line_bitmap = match vec![0u64; CODE_PAGE_COUNT].into_boxed_slice().try_into() {
            Ok(a) => a,
            Err(_) => unreachable!("code_line_bitmap length matches CODE_PAGE_COUNT"),
        };
        Self {
            fastmem: FastmemLut::new(),
            dispatch,
            slot_spans,
            slot_words: Vec::new(),
            code_line_bitmap,
            link_offsets: Vec::new(),
            links_by_target: HashMap::new(),
            cached_epoch: 0,
            cached_window_gen: 0,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            backend: None,
        }
    }

    pub fn clear(&mut self) {
        self.dispatch.fill(JitDispatchSlot::default());
        self.slot_spans.fill(SlotCodeSpan::default());
        self.slot_words.clear();
        self.code_line_bitmap.fill(0);
        self.link_offsets.clear();
        self.links_by_target.clear();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            self.backend = None;
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn mark_code_lines(&mut self, start_phys: u32, op_count: usize) {
        if op_count == 0 {
            return;
        }
        let first = ((start_phys as usize) & (RAM_BYTES - 1)) >> CODE_LINE_SHIFT;
        let last_phys = start_phys.wrapping_add(((op_count - 1) as u32) * 4);
        let last = ((last_phys as usize) & (RAM_BYTES - 1)) >> CODE_LINE_SHIFT;
        let mask = (CODE_PAGE_COUNT * 64) - 1;
        let mut line = first;
        loop {
            let idx = line & mask;
            self.code_line_bitmap[idx >> 6] |= 1u64 << (idx & 63);
            if idx == (last & mask) {
                break;
            }
            line = line.wrapping_add(1);
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn unlink_target(&mut self, target_pc: u32, dispatch_stub_off: u32) {
        if let Some(waiting) = self.links_by_target.get(&target_pc) {
            for &lid in waiting {
                if let Some(cell) = self.link_offsets.get_mut(lid as usize) {
                    *cell = dispatch_stub_off;
                }
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn ensure_backend(&mut self) -> bool {
        if self.backend.is_some() {
            return true;
        }
        #[cfg(target_arch = "x86_64")]
        let created = x64::X64Backend::new().ok();
        #[cfg(target_arch = "aarch64")]
        let created = aa64::Aa64Backend::new().ok();
        if let Some(b) = created {
            self.backend = Some(b);
            true
        } else {
            false
        }
    }

    /// Runs one or more compiled JIT blocks (chaining while `allow_chain && downcount > 0`),
    /// returning `Some(executed_cycles)` or `None` when the caller should run Tier-1 once.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn try_run<G: GpuBackend>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus<G>,
        downcount: u64,
        safe_remaining: u64,
        allow_chain: bool,
    ) -> Option<u64> {
        if !can_enter_block(cpu, bus) || downcount == 0 {
            return None;
        }
        let epoch = bus.ram_gen_epoch();
        let win_gen = bus.ram_window_gen();
        if epoch != self.cached_epoch || win_gen != self.cached_window_gen {
            self.clear();
            self.cached_epoch = epoch;
            self.cached_window_gen = win_gen;
        }
        if !self.ensure_backend() {
            return None;
        }
        self.fastmem.sync(bus);

        let pc = cpu.pc;
        let cacheable = Cpu::is_addr_cacheable(bus, pc);
        let cu2 = cpu.cop0.is_cop_usable(2);
        let pgxp = bus.pgxp.is_enabled();
        let cur_flags = (if cacheable { FLAG_CACHEABLE } else { 0 })
            | (if cu2 { FLAG_CU2_ENABLED } else { 0 })
            | (if pgxp { FLAG_PGXP_ENABLED } else { 0 });

        let slot_idx = dispatch_slot(pc);
        let mut slot = self.dispatch[slot_idx];
        let tag_match = slot.code_offset != EMPTY_OFFSET
            && slot.start_vaddr == pc
            && (cur_flags & slot.flags_mask) == slot.flags_val;
        let cur_page_gen = if tag_match && slot.page_idx != BIOS_PAGE_IDX {
            bus.ram_page_gen(slot.page_idx as usize)
        } else {
            slot.page_gen
        };
        let mut hit = tag_match && cur_page_gen == slot.page_gen;

        // If a 4 KB page generation bumped (e.g. Tier-1 or DMA wrote `.data` sharing the page),
        // verify the exact raw instruction words before triggering an expensive `VirtualProtect` recompile.
        if tag_match && !hit && slot.code_offset < SKIP_OFFSET {
            let span = self.slot_spans[slot_idx];
            let count = usize::from(span.op_count);
            let ws = span.words_start as usize;
            if count > 0 && ws + count <= self.slot_words.len() {
                let mut unchanged = true;
                for i in 0..count {
                    let v = pc.wrapping_add((i as u32) * 4);
                    let expected = self.slot_words[ws + i];
                    if bus.peek_code_word(v) != Some(expected)
                        || (cacheable && cpu.peek_code_word(bus, v, true) != Some(expected))
                    {
                        unchanged = false;
                        break;
                    }
                }
                if unchanged {
                    slot.page_gen = cur_page_gen;
                    self.dispatch[slot_idx].page_gen = cur_page_gen;
                    hit = true;
                }
            }
        }

        let entry_offset = if hit {
            if slot.code_offset == SKIP_OFFSET {
                return None;
            }
            if u64::from(slot.worst_fast_cycles) > safe_remaining {
                return None;
            }
            slot.code_offset
        } else {
            let mut ops = [DecodedOp::default(); MAX_BLOCK_INSNS];
            let Some((meta, last_opcode)) = decode_basic_block(cpu, bus, pc, cu2, &mut ops) else {
                if let Some((_, page_idx, _, _)) = classify_code_pc(bus, pc) {
                    let pgen = if page_idx == BIOS_PAGE_IDX {
                        0
                    } else {
                        bus.ram_page_gen(page_idx as usize)
                    };
                    if let Some(b) = &self.backend {
                        let stub = b.dispatch_stub_offset();
                        self.unlink_target(pc, stub);
                    }
                    self.dispatch[slot_idx] = JitDispatchSlot {
                        start_vaddr: pc,
                        flags_mask: FLAG_CACHEABLE | FLAG_CU2_ENABLED | FLAG_PGXP_ENABLED,
                        flags_val: cur_flags,
                        code_offset: SKIP_OFFSET,
                        page_idx,
                        _pad: 0,
                        page_gen: pgen,
                        worst_fast_cycles: 0,
                        _pad2: 0,
                    };
                    self.slot_spans[slot_idx] = SlotCodeSpan::default();
                }
                return None;
            };
            if u64::from(meta.worst_fast_cycles) > safe_remaining {
                return None;
            }
            if meta.cacheable && !cpu.icache_range_valid(meta.start_phys, meta.op_count as usize) {
                return None;
            }

            let op_count = usize::from(meta.op_count);
            let need_reset = self
                .backend
                .as_ref()
                .is_some_and(|b| b.used_bytes() >= CODE_CACHE_RESET_BYTES)
                || self.link_offsets.len() + 4 >= MAX_LINKS
                || self.slot_words.len() + op_count >= MAX_SLOT_WORDS;
            if need_reset {
                self.clear();
                self.cached_epoch = epoch;
                self.cached_window_gen = win_gen;
                if !self.ensure_backend() {
                    return None;
                }
            }

            let words_start = self.slot_words.len() as u32;
            if meta.page_idx != BIOS_PAGE_IDX {
                for i in 0..op_count {
                    let v = pc.wrapping_add((i as u32) * 4);
                    let w = cpu.peek_code_word(bus, v, meta.cacheable).unwrap_or(0);
                    self.slot_words.push(w);
                }
                self.mark_code_lines(meta.start_phys, op_count);
            }

            let backend = self.backend.as_mut()?;
            let next_link_base = self.link_offsets.len() as u32;
            let compiled =
                backend.compile_block(&meta, &ops[..op_count], last_opcode, next_link_base)?;
            let dispatch_stub_off = backend.dispatch_stub_offset();

            for link in &compiled.links {
                let target_slot = self.dispatch[dispatch_slot(link.target_pc)];
                let initial = if target_slot.code_offset < SKIP_OFFSET
                    && target_slot.start_vaddr == link.target_pc
                {
                    target_slot.code_offset
                } else {
                    dispatch_stub_off
                };
                self.link_offsets.push(initial);
                self.links_by_target
                    .entry(link.target_pc)
                    .or_default()
                    .push(link.link_id);
            }

            let (flags_mask, flags_val) = block_flags(&meta);
            slot = JitDispatchSlot {
                start_vaddr: meta.start_vaddr,
                flags_mask,
                flags_val,
                code_offset: compiled.chain_offset,
                page_idx: meta.page_idx,
                _pad: 0,
                page_gen: meta.page_gen,
                worst_fast_cycles: meta.worst_fast_cycles,
                _pad2: 0,
            };
            self.dispatch[slot_idx] = slot;
            self.slot_spans[slot_idx] = SlotCodeSpan {
                words_start,
                start_phys: meta.start_phys,
                op_count: meta.op_count,
                zero_exec_streak: 0,
            };
            // Patch any previously compiled blocks linking directly to `pc`
            if let Some(waiting) = self.links_by_target.get(&pc) {
                for &lid in waiting {
                    if let Some(cell) = self.link_offsets.get_mut(lid as usize) {
                        *cell = compiled.chain_offset;
                    }
                }
            }
            compiled.chain_offset
        };

        let backend = self.backend.as_ref()?;
        let guard = backend.lock_code();
        let code_base = guard.ptr(dynasmrt::AssemblyOffset(0));
        let trampoline_ptr = guard.ptr(dynasmrt::AssemblyOffset(
            backend.trampoline_offset() as usize
        ));

        let dispatch_stub_off = backend.dispatch_stub_offset();
        // Capture raw pointers before erasing `bus` so no overlapping Rust refs exist during JIT
        let page_gen_ptr = bus.ram_page_gen_mut_ptr();
        let code_bitmap_ptr = self.code_line_bitmap.as_ptr();
        let open_bus_ptr = bus.last_open_bus_mut_ptr();
        let icache_tags_ptr = cpu.icache_tags_mut_ptr();
        let link_ptr = if self.link_offsets.is_empty() {
            core::ptr::null()
        } else {
            self.link_offsets.as_ptr()
        };

        let mut ctx = JitCtx {
            cpu: core::ptr::from_mut(cpu),
            bus: core::ptr::from_mut(bus).cast::<c_void>(),
            read_lut: self.fastmem.read_lut_ptr(),
            write_lut: self.fastmem.write_lut_ptr(),
            page_gen: page_gen_ptr,
            code_bitmap: code_bitmap_ptr,
            open_bus: open_bus_ptr,
            icache_tags: icache_tags_ptr,
            code_base,
            dispatch_table: self.dispatch.as_ptr(),
            link_offsets: link_ptr,
            downcount: downcount.min(i64::MAX as u64) as i64,
            safe_remaining: safe_remaining.min(i64::MAX as u64) as i64,
            executed_cycles: 0,
            executed_insns: 0,
            entry_offset: u64::from(entry_offset),
            flags: cur_flags,
            allow_chain: u32::from(allow_chain),
            scratch_branch_target: 0,
            scratch_branch_taken: 0,
            scratch_delay_val: 0,
            scratch_tmp: 0,
            scratch_ptr: 0,
            gte_read_data: helper_gte_read_data,
            gte_read_ctrl: helper_gte_read_ctrl,
            gte_write_data: helper_gte_write_data,
            gte_write_ctrl: helper_gte_write_ctrl,
            gte_execute: helper_gte_execute,
            mark_page_dirty: helper_mark_page_dirty::<G>,
        };

        // SAFETY:
        // 1. `trampoline_ptr` points to committed, executable machine code guarded by `guard` for
        //    the entire call, matching the platform `extern "C" fn(*mut JitCtx)` ABI and preserving
        //    all callee-saved registers and 16-byte stack alignment.
        // 2. All raw pointers inside `ctx` reference live, exclusively owned allocations of `cpu`,
        //    `bus`, and `self` that do not move or drop while `guard` and this call are active.
        // 3. `entry_offset` points to a validated `chain_entry` emitted inside the same buffer.
        unsafe {
            let entry: extern "C" fn(*mut JitCtx) = core::mem::transmute(trampoline_ptr);
            entry(&raw mut ctx);
        }

        drop(guard);
        cpu.retired_insns = cpu.retired_insns.wrapping_add(ctx.executed_insns);
        cpu.regs[0] = 0;
        if ctx.executed_insns == 0 {
            let span = &mut self.slot_spans[slot_idx];
            let icache_ok =
                !cacheable || cpu.icache_range_valid(span.start_phys, usize::from(span.op_count));
            if icache_ok {
                span.zero_exec_streak = span.zero_exec_streak.saturating_add(1);
                if span.zero_exec_streak >= ZERO_EXEC_SKIP_THRESHOLD {
                    self.dispatch[slot_idx].code_offset = SKIP_OFFSET;
                    self.unlink_target(pc, dispatch_stub_off);
                }
            }
            None
        } else {
            self.slot_spans[slot_idx].zero_exec_streak = 0;
            Some(ctx.executed_cycles)
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub fn try_run<G: GpuBackend>(
        &mut self,
        _cpu: &mut Cpu,
        _bus: &mut Bus<G>,
        _downcount: u64,
        _safe_remaining: u64,
        _allow_chain: bool,
    ) -> Option<u64> {
        None
    }
}
