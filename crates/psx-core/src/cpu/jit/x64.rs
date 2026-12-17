//! Single-pass `x86_64` `dynasm-rs` JIT backend (supports both Win64 and SysV AMD64 ABIs).
//!
//! Register contract inside JIT code:
//! - `r12` : `*mut Cpu` (`regs[0..32]` at offset 0)
//! - `r13` : `*mut JitCtx`
//! - `r14` : `read_lut: *const *const u8` (64 KB page fastmem)
//! - `r15` : `write_lut: *const *mut u8` (64 KB page fastmem)
//! - `rbx` : `downcount: i64`
//! - `r11d`: pending 1-instruction delayed load value (when `pending_load_reg != 0`)
//! - `rax`, `rcx`, `rdx`: volatile scratch registers
//! - `rbp`, `rsi`, `rdi`, `r8`, `r9`, `r10`: 6-slot intra-block MIPS GPR cache prioritizing hot
//!   registers (`$sp`, `$ra`, `$v0..$v1`, `$a0..$a3`, `$s0..$s1`).

// `dynasm!` 5.1 expands dynamic `Rd(u8)` operands through `Into::<u8>::into`.
#![allow(clippy::useless_conversion)]

use super::{
    CODE_CACHE_INITIAL_BYTES, CompiledBlock, DISPATCH_MASK, EmittedLink, JitCtx, JitDispatchSlot,
    SKIP_OFFSET, block_flags, dispatch_slot,
};
use crate::cpu::cached::{BIOS_PAGE_IDX, BlockMeta, DecodedOp, OpKind, is_hook_pc};
use crate::cpu::{Cpu, PendingLoad};
use core::mem::offset_of;
use dynasmrt::{
    DynamicLabel, DynasmApi, DynasmLabelApi, ExecutableBuffer, Executor, dynasm, x64::Assembler,
};
use std::io;
use std::sync::RwLockReadGuard;

const OFF_CPU_REGS: i32 = offset_of!(Cpu, regs) as i32;
const OFF_CPU_PC: i32 = offset_of!(Cpu, pc) as i32;
const OFF_CPU_NEXT_PC: i32 = offset_of!(Cpu, next_pc) as i32;
const OFF_CPU_CURRENT_PC: i32 = offset_of!(Cpu, current_pc) as i32;
const OFF_CPU_LAST_OP: i32 = offset_of!(Cpu, last_opcode) as i32;
const OFF_CPU_HI: i32 = offset_of!(Cpu, hi) as i32;
const OFF_CPU_LO: i32 = offset_of!(Cpu, lo) as i32;
const OFF_CPU_QLOAD_REG: i32 = (offset_of!(Cpu, queued_load) + offset_of!(PendingLoad, reg)) as i32;
const OFF_CPU_QLOAD_VAL: i32 = (offset_of!(Cpu, queued_load) + offset_of!(PendingLoad, val)) as i32;
const OFF_CPU_INFLIGHT_REG: i32 =
    (offset_of!(Cpu, in_flight_load) + offset_of!(PendingLoad, reg)) as i32;
const OFF_CPU_NEXT_IS_BR: i32 = offset_of!(Cpu, next_is_branch) as i32;
const OFF_CPU_NEXT_BR_TAKEN: i32 = offset_of!(Cpu, next_branch_taken) as i32;
const OFF_CPU_CYCLE_COUNT: i32 = offset_of!(Cpu, cycle_count) as i32;
const OFF_CPU_GTE_BUSY: i32 = offset_of!(Cpu, gte_busy_until) as i32;

const OFF_CTX_CPU: i32 = offset_of!(JitCtx, cpu) as i32;
const OFF_CTX_BUS: i32 = offset_of!(JitCtx, bus) as i32;
const OFF_CTX_READ_LUT: i32 = offset_of!(JitCtx, read_lut) as i32;
const OFF_CTX_WRITE_LUT: i32 = offset_of!(JitCtx, write_lut) as i32;
const OFF_CTX_PAGE_GEN: i32 = offset_of!(JitCtx, page_gen) as i32;
const OFF_CTX_CODE_BITMAP: i32 = offset_of!(JitCtx, code_bitmap) as i32;
const OFF_CTX_OPEN_BUS: i32 = offset_of!(JitCtx, open_bus) as i32;
const OFF_CTX_ICACHE_TAGS: i32 = offset_of!(JitCtx, icache_tags) as i32;
const OFF_CTX_CODE_BASE: i32 = offset_of!(JitCtx, code_base) as i32;
const OFF_CTX_DISPATCH: i32 = offset_of!(JitCtx, dispatch_table) as i32;
const OFF_CTX_LINKS: i32 = offset_of!(JitCtx, link_offsets) as i32;
const OFF_CTX_DOWNCOUNT: i32 = offset_of!(JitCtx, downcount) as i32;
const OFF_CTX_SAFE_REM: i32 = offset_of!(JitCtx, safe_remaining) as i32;
const OFF_CTX_EXEC_CYCLES: i32 = offset_of!(JitCtx, executed_cycles) as i32;
const OFF_CTX_EXEC_INSNS: i32 = offset_of!(JitCtx, executed_insns) as i32;
const OFF_CTX_ENTRY_OFFSET: i32 = offset_of!(JitCtx, entry_offset) as i32;
const OFF_CTX_FLAGS: i32 = offset_of!(JitCtx, flags) as i32;
const OFF_CTX_ALLOW_CHAIN: i32 = offset_of!(JitCtx, allow_chain) as i32;
const OFF_CTX_BR_TARGET: i32 = offset_of!(JitCtx, scratch_branch_target) as i32;
const OFF_CTX_BR_TAKEN: i32 = offset_of!(JitCtx, scratch_branch_taken) as i32;
const OFF_CTX_TMP: i32 = offset_of!(JitCtx, scratch_tmp) as i32;
const OFF_CTX_PTR: i32 = offset_of!(JitCtx, scratch_ptr) as i32;
const OFF_CTX_GTE_RD: i32 = offset_of!(JitCtx, gte_read_data) as i32;
const OFF_CTX_GTE_RC: i32 = offset_of!(JitCtx, gte_read_ctrl) as i32;
const OFF_CTX_GTE_WD: i32 = offset_of!(JitCtx, gte_write_data) as i32;
const OFF_CTX_GTE_WC: i32 = offset_of!(JitCtx, gte_write_ctrl) as i32;
const OFF_CTX_GTE_EXEC: i32 = offset_of!(JitCtx, gte_execute) as i32;
const OFF_CTX_MARK_DIRTY: i32 = offset_of!(JitCtx, mark_page_dirty) as i32;

const OFF_SLOT_VADDR: i32 = offset_of!(JitDispatchSlot, start_vaddr) as i32;
const OFF_SLOT_FMASK: i32 = offset_of!(JitDispatchSlot, flags_mask) as i32;
const OFF_SLOT_FVAL: i32 = offset_of!(JitDispatchSlot, flags_val) as i32;
const OFF_SLOT_OFFSET: i32 = offset_of!(JitDispatchSlot, code_offset) as i32;
const OFF_SLOT_PAGE_GEN: i32 = offset_of!(JitDispatchSlot, page_gen) as i32;

const CACHE_SLOTS: usize = 6;
/// Host register pool (`rbp=5, rsi=6, rdi=7, r8=8, r9=9, r10=10`).
const HOST_POOL: [u8; CACHE_SLOTS] = [5, 6, 7, 8, 9, 10];
/// Scratch `r11d` holds the in-flight/pending delayed load value.
const REG_DELAY: u8 = 11;

#[inline(always)]
const fn reg_off(mips: u8) -> i32 {
    OFF_CPU_REGS + (mips as i32) * 4
}

#[inline(always)]
const fn is_hot_mips(mips: u8) -> bool {
    matches!(mips, 29 | 31 | 2 | 3 | 4 | 5 | 6 | 7 | 16 | 17)
}

#[derive(Copy, Clone, Default)]
struct RegSnapshot {
    mips: [u8; CACHE_SLOTS],
    dirty: [bool; CACHE_SLOTS],
}

impl RegSnapshot {
    fn emit_flush(&self, ops: &mut Assembler) {
        for s in 0..CACHE_SLOTS {
            if self.dirty[s] && self.mips[s] != 0 {
                let hr = HOST_POOL[s];
                let off = reg_off(self.mips[s]);
                dynasm!(ops; .arch x64; mov DWORD [r12 + off], Rd(hr));
            }
        }
    }
}

/// 6-slot intra-block MIPS GPR register cache with hot-register eviction priority.
#[derive(Copy, Clone, Default)]
struct RegCache {
    mips: [u8; CACHE_SLOTS],
    dirty: [bool; CACHE_SLOTS],
    last_use: [u32; CACHE_SLOTS],
    tick: u32,
}

impl RegCache {
    fn snapshot(&self) -> RegSnapshot {
        RegSnapshot {
            mips: self.mips,
            dirty: self.dirty,
        }
    }

    fn find(&self, mips: u8) -> Option<usize> {
        if mips == 0 {
            return None;
        }
        (0..CACHE_SLOTS).find(|&s| self.mips[s] == mips)
    }

    fn alloc_slot(&mut self, ops: &mut Assembler, mips: u8, avoid_host: u8) -> usize {
        self.tick = self.tick.wrapping_add(1);
        if let Some(s) = self.find(mips) {
            self.last_use[s] = self.tick;
            return s;
        }
        for s in 0..CACHE_SLOTS {
            if self.mips[s] == 0 && HOST_POOL[s] != avoid_host {
                self.mips[s] = mips;
                self.dirty[s] = false;
                self.last_use[s] = self.tick;
                return s;
            }
        }
        let mut victim = 0usize;
        let mut best_score = u64::MAX;
        for s in 0..CACHE_SLOTS {
            if HOST_POOL[s] == avoid_host {
                continue;
            }
            let hot_bonus = if is_hot_mips(self.mips[s]) { 16 } else { 0 };
            let dirty_bonus = if self.dirty[s] { 2 } else { 0 };
            let score = u64::from(self.last_use[s]) + hot_bonus + dirty_bonus;
            if score <= best_score {
                best_score = score;
                victim = s;
            }
        }
        if self.dirty[victim] && self.mips[victim] != 0 {
            let hr = HOST_POOL[victim];
            let off = reg_off(self.mips[victim]);
            dynasm!(ops; .arch x64; mov DWORD [r12 + off], Rd(hr));
        }
        self.mips[victim] = mips;
        self.dirty[victim] = false;
        self.last_use[victim] = self.tick;
        victim
    }

    fn read_to(&mut self, ops: &mut Assembler, mips: u8, dst_scratch: u8) {
        if mips == 0 {
            dynasm!(ops; .arch x64; xor Rd(dst_scratch), Rd(dst_scratch));
            return;
        }
        if let Some(s) = self.find(mips) {
            self.tick = self.tick.wrapping_add(1);
            self.last_use[s] = self.tick;
            let hr = HOST_POOL[s];
            dynasm!(ops; .arch x64; mov Rd(dst_scratch), Rd(hr));
            return;
        }
        if is_hot_mips(mips) {
            let s = self.alloc_slot(ops, mips, 255);
            let hr = HOST_POOL[s];
            let off = reg_off(mips);
            dynasm!(ops
                ; .arch x64
                ; mov Rd(hr), DWORD [r12 + off]
                ; mov Rd(dst_scratch), Rd(hr)
            );
        } else {
            let off = reg_off(mips);
            dynasm!(ops; .arch x64; mov Rd(dst_scratch), DWORD [r12 + off]);
        }
    }

    fn read_host_or_load(&mut self, ops: &mut Assembler, mips: u8, fallback_scratch: u8) -> u8 {
        self.read_host_or_load_avoid(ops, mips, fallback_scratch, 255)
    }

    fn read_host_or_load_avoid(
        &mut self,
        ops: &mut Assembler,
        mips: u8,
        fallback_scratch: u8,
        avoid_host: u8,
    ) -> u8 {
        if mips == 0 {
            dynasm!(ops; .arch x64; xor Rd(fallback_scratch), Rd(fallback_scratch));
            return fallback_scratch;
        }
        if let Some(s) = self.find(mips) {
            self.tick = self.tick.wrapping_add(1);
            self.last_use[s] = self.tick;
            return HOST_POOL[s];
        }
        let s = self.alloc_slot(ops, mips, avoid_host);
        let hr = HOST_POOL[s];
        let off = reg_off(mips);
        dynasm!(ops; .arch x64; mov Rd(hr), DWORD [r12 + off]);
        hr
    }

    fn write_from(&mut self, ops: &mut Assembler, mips: u8, src_reg: u8) {
        if mips == 0 {
            return;
        }
        let s = self.alloc_slot(ops, mips, src_reg);
        let hr = HOST_POOL[s];
        if hr != src_reg {
            dynasm!(ops; .arch x64; mov Rd(hr), Rd(src_reg));
        }
        self.dirty[s] = true;
    }

    fn write_imm(&mut self, ops: &mut Assembler, mips: u8, imm: u32) {
        if mips == 0 {
            return;
        }
        let s = self.alloc_slot(ops, mips, 255);
        let hr = HOST_POOL[s];
        let val = imm as i32;
        if imm == 0 {
            dynasm!(ops; .arch x64; xor Rd(hr), Rd(hr));
        } else {
            dynasm!(ops; .arch x64; mov Rd(hr), val);
        }
        self.dirty[s] = true;
    }

    fn flush_and_clear(&mut self, ops: &mut Assembler) {
        for s in 0..CACHE_SLOTS {
            if self.dirty[s] && self.mips[s] != 0 {
                let hr = HOST_POOL[s];
                let off = reg_off(self.mips[s]);
                dynasm!(ops; .arch x64; mov DWORD [r12 + off], Rd(hr));
            }
            self.mips[s] = 0;
            self.dirty[s] = false;
            self.last_use[s] = 0;
        }
    }
}

struct ColdBailout {
    label: DynamicLabel,
    pc: u32,
    insn_idx: u64,
    static_cycles: u64,
    in_reg: u8,
    is_ds: bool,
    snapshot: RegSnapshot,
}

struct ColdAfterStore {
    label: DynamicLabel,
    next_pc: u32,
    insn_count: u64,
    static_cycles: u64,
    is_end_of_block: bool,
    ends_with_branch: bool,
    snapshot: RegSnapshot,
}

struct ColdBiosLoad {
    label: DynamicLabel,
    ret_label: DynamicLabel,
    bail_label: DynamicLabel,
    extra_cycles: i32,
    worst_fast: i32,
}

/// Manages the `x86_64` `dynasmrt` executable buffer, trampoline, and dispatch stub.
pub(crate) struct X64Backend {
    asm: Assembler,
    reader: Executor,
    trampoline_off: u32,
    dispatch_off: u32,
    exit_label: DynamicLabel,
    dispatch_label: DynamicLabel,
}

impl X64Backend {
    pub(crate) fn new() -> io::Result<Self> {
        let mut asm = Assembler::new_with_capacity(CODE_CACHE_INITIAL_BYTES)?;
        let exit_label = asm.new_dynamic_label();
        let dispatch_label = asm.new_dynamic_label();

        let trampoline_off = asm.offset().0 as u32;
        Self::emit_trampoline(&mut asm, exit_label);
        let dispatch_off = asm.offset().0 as u32;
        Self::emit_dispatch_stub(&mut asm, dispatch_label, exit_label);
        asm.commit()
            .map_err(|e| io::Error::other(format!("{e:?}")))?;
        let reader = asm.reader();

        Ok(Self {
            asm,
            reader,
            trampoline_off,
            dispatch_off,
            exit_label,
            dispatch_label,
        })
    }

    #[inline(always)]
    pub(crate) fn used_bytes(&self) -> usize {
        self.asm.offset().0
    }

    #[inline(always)]
    pub(crate) const fn trampoline_offset(&self) -> u32 {
        self.trampoline_off
    }

    #[inline(always)]
    pub(crate) const fn dispatch_stub_offset(&self) -> u32 {
        self.dispatch_off
    }

    #[inline(always)]
    pub(crate) fn lock_code(&self) -> RwLockReadGuard<'_, ExecutableBuffer> {
        self.reader.lock()
    }

    fn emit_trampoline(ops: &mut Assembler, exit_label: DynamicLabel) {
        // Entry: `extern "C" fn(ctx: *mut JitCtx)` (`rcx` on Win64, `rdi` on SysV)
        dynasm!(ops
            ; .arch x64
            ; push rbx
            ; push rbp
            ; push r12
            ; push r13
            ; push r14
            ; push r15
        );
        #[cfg(windows)]
        dynasm!(ops
            ; .arch x64
            ; push rdi
            ; push rsi
            ; sub rsp, 40
            ; mov r13, rcx
        );
        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; sub rsp, 8
            ; mov r13, rdi
        );

        dynasm!(ops
            ; .arch x64
            ; mov r12, QWORD [r13 + OFF_CTX_CPU]
            ; mov r14, QWORD [r13 + OFF_CTX_READ_LUT]
            ; mov r15, QWORD [r13 + OFF_CTX_WRITE_LUT]
            ; mov rbx, QWORD [r13 + OFF_CTX_DOWNCOUNT]
            ; mov rax, QWORD [r13 + OFF_CTX_CODE_BASE]
            ; add rax, QWORD [r13 + OFF_CTX_ENTRY_OFFSET]
            ; jmp rax

            ; =>exit_label
            ; mov QWORD [r13 + OFF_CTX_DOWNCOUNT], rbx
        );

        #[cfg(windows)]
        dynasm!(ops
            ; .arch x64
            ; add rsp, 40
            ; pop rsi
            ; pop rdi
        );
        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; add rsp, 8
        );

        dynasm!(ops
            ; .arch x64
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; pop rbp
            ; pop rbx
            ; ret
        );
    }

    fn emit_dispatch_stub(
        ops: &mut Assembler,
        dispatch_label: DynamicLabel,
        exit_label: DynamicLabel,
    ) {
        let mask = DISPATCH_MASK as i32;
        let skip = SKIP_OFFSET as i32;
        dynasm!(ops
            ; .arch x64
            ; =>dispatch_label
            ; cmp DWORD [r13 + OFF_CTX_ALLOW_CHAIN], 0
            ; je =>exit_label
            ; test rbx, rbx
            ; jle =>exit_label
            ; mov ecx, DWORD [r12 + OFF_CPU_PC]
            ; mov eax, ecx
            ; mov edx, ecx
            ; shr eax, 2
            ; shr edx, 18
            ; xor eax, edx
            ; and eax, mask
            ; shl rax, 5
            ; add rax, QWORD [r13 + OFF_CTX_DISPATCH]
            ; mov edx, DWORD [rax + OFF_SLOT_OFFSET]
            ; cmp edx, skip
            ; jae =>exit_label
            ; cmp DWORD [rax + OFF_SLOT_VADDR], ecx
            ; jne =>exit_label
            ; mov ecx, DWORD [r13 + OFF_CTX_FLAGS]
            ; and ecx, DWORD [rax + OFF_SLOT_FMASK]
            ; cmp ecx, DWORD [rax + OFF_SLOT_FVAL]
            ; jne =>exit_label
            ; add rdx, QWORD [r13 + OFF_CTX_CODE_BASE]
            ; jmp rdx
        );
    }

    fn emit_call_helper_2(ops: &mut Assembler, fn_off: i32, arg0_off: i32, arg1: i32) {
        #[cfg(windows)]
        dynasm!(ops
            ; .arch x64
            ; mov rcx, QWORD [r13 + arg0_off]
            ; mov edx, arg1
            ; call QWORD [r13 + fn_off]
        );
        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; mov rdi, QWORD [r13 + arg0_off]
            ; mov esi, arg1
            ; call QWORD [r13 + fn_off]
        );
    }

    fn emit_call_helper_3_eax(ops: &mut Assembler, fn_off: i32, arg0_off: i32, arg1: i32) {
        #[cfg(windows)]
        dynasm!(ops
            ; .arch x64
            ; mov r8d, eax
            ; mov rcx, QWORD [r13 + arg0_off]
            ; mov edx, arg1
            ; call QWORD [r13 + fn_off]
        );
        #[cfg(not(windows))]
        dynasm!(ops
            ; .arch x64
            ; mov edx, eax
            ; mov rdi, QWORD [r13 + arg0_off]
            ; mov esi, arg1
            ; call QWORD [r13 + fn_off]
        );
    }

    fn emit_gte_stall(ops: &mut Assembler, static_cycles: u64, fetch_c: u64) {
        let delta = (static_cycles + fetch_c - 1) as i32;
        dynasm!(ops
            ; .arch x64
            ; mov rax, QWORD [r12 + OFF_CPU_CYCLE_COUNT]
            ; add rax, delta
            ; mov rcx, QWORD [r12 + OFF_CPU_GTE_BUSY]
            ; cmp rax, rcx
            ; jae >no_stall
            ; sub rcx, rax
            ; add rcx, 1
            ; sub rbx, rcx
            ; sub QWORD [r13 + OFF_CTX_SAFE_REM], rcx
            ; add QWORD [r12 + OFF_CPU_CYCLE_COUNT], rcx
            ; add QWORD [r13 + OFF_CTX_EXEC_CYCLES], rcx
            ; no_stall:
        );
    }

    fn emit_commit_delay(ops: &mut Assembler, cache: &mut RegCache, in_reg: u8, written_dst: u8) {
        if in_reg != 0 && in_reg != written_dst {
            cache.write_from(ops, in_reg, REG_DELAY);
        }
    }

    pub(crate) fn compile_block(
        &mut self,
        meta: &BlockMeta,
        block_ops: &[DecodedOp],
        last_opcode: u32,
        next_link_base: u32,
    ) -> Option<CompiledBlock> {
        let ops = &mut self.asm;
        let exit_label = self.exit_label;
        let dispatch_label = self.dispatch_label;
        let body_label = ops.new_dynamic_label();

        // Align entry to 16 bytes for optimal front-end decode
        let cur = ops.offset().0;
        let pad = (16 - (cur & 15)) & 15;
        for _ in 0..pad {
            dynasm!(ops; .arch x64; nop);
        }
        let chain_offset = ops.offset().0 as u32;

        // 1. Chain-entry guards: flags, 4 KB page_gen (if RAM), safe_remaining, and I-Cache tags
        let (fmask, fval) = block_flags(meta);
        let fmask_i = fmask as i32;
        let fval_i = fval as i32;
        let worst_i = meta.worst_fast_cycles as i32;
        dynasm!(ops
            ; .arch x64
            ; mov eax, DWORD [r13 + OFF_CTX_FLAGS]
            ; and eax, fmask_i
            ; cmp eax, fval_i
            ; jne =>exit_label
            ; cmp QWORD [r13 + OFF_CTX_SAFE_REM], worst_i
            ; jl =>exit_label
        );
        let slot_off = (dispatch_slot(meta.start_vaddr) as i32) * 32;
        let chain_i = chain_offset as i32;
        let slot_code_off = slot_off + OFF_SLOT_OFFSET;
        dynasm!(ops
            ; .arch x64
            ; mov rcx, QWORD [r13 + OFF_CTX_DISPATCH]
            ; cmp DWORD [rcx + slot_code_off], chain_i
            ; jne =>exit_label
        );
        if meta.page_idx != BIOS_PAGE_IDX {
            let pg_off = (i32::from(meta.page_idx)) * 4;
            let slot_pg_off = slot_off + OFF_SLOT_PAGE_GEN;
            dynasm!(ops
                ; .arch x64
                ; mov rax, QWORD [r13 + OFF_CTX_PAGE_GEN]
                ; mov edx, DWORD [rcx + slot_pg_off]
                ; cmp DWORD [rax + pg_off], edx
                ; jne =>exit_label
            );
        }
        if meta.cacheable {
            let first_word = ((meta.start_phys >> 2) & 3) as usize;
            let last_phys = meta.start_phys + ((u32::from(meta.op_count) - 1) << 2);
            let first_line = ((meta.start_phys >> 4) & 0xFF) as usize;
            let last_line = ((last_phys >> 4) & 0xFF) as usize;
            let last_word = ((last_phys >> 2) & 3) as usize;
            let tag = meta.start_phys & 0xFFFF_F000;
            dynasm!(ops; .arch x64; mov rdx, QWORD [r13 + OFF_CTX_ICACHE_TAGS]);
            for line in first_line..=last_line {
                let mut want = 0x0Fu32;
                if line == first_line {
                    want &= (0x0Fu32 << first_word) & 0x0F;
                }
                if line == last_line {
                    want &= (1u32 << (last_word + 1)) - 1;
                }
                let loff = (line as i32) * 4;
                let mask_i = (0xFFFF_F000u32 | want) as i32;
                let exp_i = (tag | want) as i32;
                dynasm!(ops
                    ; .arch x64
                    ; mov eax, DWORD [rdx + loff]
                    ; and eax, mask_i
                    ; cmp eax, exp_i
                    ; jne =>exit_label
                );
            }
        }

        // 2. Body start (direct self-loops jump straight here, bypassing all entry guards!)
        dynasm!(ops; .arch x64; =>body_label);

        let len = block_ops.len();
        let fetch_c = u64::from(meta.fetch_cycles);
        let mut cache = RegCache::default();
        let mut pending_load_reg = 0u8;
        let mut static_cycles = 0u64;
        let mut bailouts: Vec<ColdBailout> = Vec::new();
        let mut after_stores: Vec<ColdAfterStore> = Vec::new();
        let mut bios_loads: Vec<ColdBiosLoad> = Vec::new();
        let mut branch_kind_info: Option<(OpKind, u32)> = None;

        for (i, &op) in block_ops.iter().enumerate() {
            let cur_pc = meta.start_vaddr.wrapping_add((i as u32) * 4);
            let is_ds = meta.ends_with_branch && i + 1 == len;
            let in_reg = pending_load_reg;
            pending_load_reg = 0;
            let kind = OpKind::from_u8(op.kind);

            let make_bail = |ops: &mut Assembler,
                             bailouts: &mut Vec<ColdBailout>,
                             cache: &RegCache|
             -> DynamicLabel {
                let label = ops.new_dynamic_label();
                bailouts.push(ColdBailout {
                    label,
                    pc: cur_pc,
                    insn_idx: i as u64,
                    static_cycles,
                    in_reg,
                    is_ds,
                    snapshot: cache.snapshot(),
                });
                label
            };

            let mut extra_static = 0u64;
            match kind {
                OpKind::Nop => Self::emit_commit_delay(ops, &mut cache, in_reg, 0),
                OpKind::Sll => {
                    let s = op.imm as i8;
                    if op.rd != 0 {
                        cache.read_to(ops, op.rt, 0);
                        if s != 0 {
                            dynasm!(ops; .arch x64; shl eax, s);
                        }
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Srl => {
                    let s = op.imm as i8;
                    if op.rd != 0 {
                        cache.read_to(ops, op.rt, 0);
                        if s != 0 {
                            dynasm!(ops; .arch x64; shr eax, s);
                        }
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Sra => {
                    let s = op.imm as i8;
                    if op.rd != 0 {
                        cache.read_to(ops, op.rt, 0);
                        if s != 0 {
                            dynasm!(ops; .arch x64; sar eax, s);
                        }
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Sllv => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rt, 0);
                        cache.read_to(ops, op.rs, 1);
                        dynasm!(ops; .arch x64; shl eax, cl);
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Srlv => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rt, 0);
                        cache.read_to(ops, op.rs, 1);
                        dynasm!(ops; .arch x64; shr eax, cl);
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Srav => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rt, 0);
                        cache.read_to(ops, op.rs, 1);
                        dynasm!(ops; .arch x64; sar eax, cl);
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Mfhi => {
                    if op.rd != 0 {
                        dynasm!(ops; .arch x64; mov eax, DWORD [r12 + OFF_CPU_HI]);
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Mthi => {
                    cache.read_to(ops, op.rs, 0);
                    dynasm!(ops; .arch x64; mov DWORD [r12 + OFF_CPU_HI], eax);
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Mflo => {
                    if op.rd != 0 {
                        dynasm!(ops; .arch x64; mov eax, DWORD [r12 + OFF_CPU_LO]);
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Mtlo => {
                    cache.read_to(ops, op.rs, 0);
                    dynasm!(ops; .arch x64; mov DWORD [r12 + OFF_CPU_LO], eax);
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Mult => {
                    cache.read_to(ops, op.rs, 0);
                    cache.read_to(ops, op.rt, 1);
                    dynasm!(ops
                        ; .arch x64
                        ; imul ecx
                        ; mov DWORD [r12 + OFF_CPU_LO], eax
                        ; mov DWORD [r12 + OFF_CPU_HI], edx
                    );
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Multu => {
                    cache.read_to(ops, op.rs, 0);
                    cache.read_to(ops, op.rt, 1);
                    dynasm!(ops
                        ; .arch x64
                        ; mul ecx
                        ; mov DWORD [r12 + OFF_CPU_LO], eax
                        ; mov DWORD [r12 + OFF_CPU_HI], edx
                    );
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Div => {
                    cache.read_to(ops, op.rs, 0);
                    cache.read_to(ops, op.rt, 1);
                    let int_min = i32::MIN;
                    dynasm!(ops
                        ; .arch x64
                        ; test ecx, ecx
                        ; jnz >nonzero
                        ; mov DWORD [r12 + OFF_CPU_HI], eax
                        ; test eax, eax
                        ; js >neg_num
                        ; mov DWORD [r12 + OFF_CPU_LO], -1
                        ; jmp >div_done
                        ; neg_num:
                        ; mov DWORD [r12 + OFF_CPU_LO], 1
                        ; jmp >div_done
                        ; nonzero:
                        ; cmp eax, int_min
                        ; jne >normal
                        ; cmp ecx, -1
                        ; jne >normal
                        ; mov DWORD [r12 + OFF_CPU_LO], int_min
                        ; mov DWORD [r12 + OFF_CPU_HI], 0
                        ; jmp >div_done
                        ; normal:
                        ; cdq
                        ; idiv ecx
                        ; mov DWORD [r12 + OFF_CPU_LO], eax
                        ; mov DWORD [r12 + OFF_CPU_HI], edx
                        ; div_done:
                    );
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Divu => {
                    cache.read_to(ops, op.rs, 0);
                    cache.read_to(ops, op.rt, 1);
                    dynasm!(ops
                        ; .arch x64
                        ; test ecx, ecx
                        ; jnz >nonzero
                        ; mov DWORD [r12 + OFF_CPU_HI], eax
                        ; mov DWORD [r12 + OFF_CPU_LO], -1
                        ; jmp >divu_done
                        ; nonzero:
                        ; xor edx, edx
                        ; div ecx
                        ; mov DWORD [r12 + OFF_CPU_LO], eax
                        ; mov DWORD [r12 + OFF_CPU_HI], edx
                        ; divu_done:
                    );
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Add => {
                    cache.read_to(ops, op.rs, 0);
                    let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                    let bail = make_bail(ops, &mut bailouts, &cache);
                    dynasm!(ops
                        ; .arch x64
                        ; add eax, Rd(rt_r)
                        ; jo =>bail
                    );
                    cache.write_from(ops, op.rd, 0);
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Addu => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rs, 0);
                        if op.rt != 0 {
                            let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                            dynasm!(ops; .arch x64; add eax, Rd(rt_r));
                        }
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Sub => {
                    cache.read_to(ops, op.rs, 0);
                    let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                    let bail = make_bail(ops, &mut bailouts, &cache);
                    dynasm!(ops
                        ; .arch x64
                        ; sub eax, Rd(rt_r)
                        ; jo =>bail
                    );
                    cache.write_from(ops, op.rd, 0);
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Subu => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rs, 0);
                        if op.rt != 0 {
                            let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                            dynasm!(ops; .arch x64; sub eax, Rd(rt_r));
                        }
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::And => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rs, 0);
                        let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                        dynasm!(ops; .arch x64; and eax, Rd(rt_r));
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Or => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rs, 0);
                        if op.rt != 0 {
                            let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                            dynasm!(ops; .arch x64; or eax, Rd(rt_r));
                        }
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Xor => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rs, 0);
                        let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                        dynasm!(ops; .arch x64; xor eax, Rd(rt_r));
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Nor => {
                    if op.rd != 0 {
                        cache.read_to(ops, op.rs, 0);
                        let rt_r = cache.read_host_or_load(ops, op.rt, 1);
                        dynasm!(ops; .arch x64; or eax, Rd(rt_r); not eax);
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Slt => {
                    if op.rd != 0 {
                        let rs_r = cache.read_host_or_load(ops, op.rs, 0);
                        let rt_r = cache.read_host_or_load_avoid(ops, op.rt, 1, rs_r);
                        dynasm!(ops
                            ; .arch x64
                            ; cmp Rd(rs_r), Rd(rt_r)
                            ; setl al
                            ; movzx eax, al
                        );
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Sltu => {
                    if op.rd != 0 {
                        let rs_r = cache.read_host_or_load(ops, op.rs, 0);
                        let rt_r = cache.read_host_or_load_avoid(ops, op.rt, 1, rs_r);
                        dynasm!(ops
                            ; .arch x64
                            ; cmp Rd(rs_r), Rd(rt_r)
                            ; setb al
                            ; movzx eax, al
                        );
                        cache.write_from(ops, op.rd, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Addi => {
                    let imm = op.imm as i32;
                    cache.read_to(ops, op.rs, 0);
                    let bail = make_bail(ops, &mut bailouts, &cache);
                    dynasm!(ops
                        ; .arch x64
                        ; add eax, imm
                        ; jo =>bail
                    );
                    cache.write_from(ops, op.rt, 0);
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }
                OpKind::Addiu => {
                    if op.rt != 0 {
                        let imm = op.imm as i32;
                        if op.rs == 0 {
                            cache.write_imm(ops, op.rt, op.imm);
                        } else {
                            cache.read_to(ops, op.rs, 0);
                            if imm != 0 {
                                dynasm!(ops; .arch x64; add eax, imm);
                            }
                            cache.write_from(ops, op.rt, 0);
                        }
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }
                OpKind::Slti => {
                    if op.rt != 0 {
                        let imm = op.imm as i32;
                        let rs_r = cache.read_host_or_load(ops, op.rs, 0);
                        dynasm!(ops
                            ; .arch x64
                            ; cmp Rd(rs_r), imm
                            ; setl al
                            ; movzx eax, al
                        );
                        cache.write_from(ops, op.rt, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }
                OpKind::Sltiu => {
                    if op.rt != 0 {
                        let imm = op.imm as i32;
                        let rs_r = cache.read_host_or_load(ops, op.rs, 0);
                        dynasm!(ops
                            ; .arch x64
                            ; cmp Rd(rs_r), imm
                            ; setb al
                            ; movzx eax, al
                        );
                        cache.write_from(ops, op.rt, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }
                OpKind::Andi => {
                    if op.rt != 0 {
                        let imm = op.imm as i32;
                        cache.read_to(ops, op.rs, 0);
                        dynasm!(ops; .arch x64; and eax, imm);
                        cache.write_from(ops, op.rt, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }
                OpKind::Ori => {
                    if op.rt != 0 {
                        let imm = op.imm as i32;
                        if op.rs == 0 {
                            cache.write_imm(ops, op.rt, op.imm);
                        } else {
                            cache.read_to(ops, op.rs, 0);
                            if imm != 0 {
                                dynasm!(ops; .arch x64; or eax, imm);
                            }
                            cache.write_from(ops, op.rt, 0);
                        }
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }
                OpKind::Xori => {
                    if op.rt != 0 {
                        let imm = op.imm as i32;
                        cache.read_to(ops, op.rs, 0);
                        dynasm!(ops; .arch x64; xor eax, imm);
                        cache.write_from(ops, op.rt, 0);
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }
                OpKind::Lui => {
                    cache.write_imm(ops, op.rt, op.imm);
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                }

                OpKind::Lb | OpKind::Lbu | OpKind::Lh | OpKind::Lhu | OpKind::Lw => {
                    let (size, signed, bios_extra) = match kind {
                        OpKind::Lb => (1u8, true, 1i32),
                        OpKind::Lbu => (1, false, 1),
                        OpKind::Lh => (2, true, 7),
                        OpKind::Lhu => (2, false, 7),
                        _ => (4, false, 19),
                    };
                    let imm = op.imm as i32;
                    cache.read_to(ops, op.rs, 1);
                    let bail = make_bail(ops, &mut bailouts, &cache);
                    let bios_lbl = ops.new_dynamic_label();
                    let ret_lbl = ops.new_dynamic_label();
                    bios_loads.push(ColdBiosLoad {
                        label: bios_lbl,
                        ret_label: ret_lbl,
                        bail_label: bail,
                        extra_cycles: bios_extra,
                        worst_fast: worst_i,
                    });
                    if imm != 0 {
                        dynasm!(ops; .arch x64; add ecx, imm);
                    }
                    if size == 2 {
                        dynasm!(ops; .arch x64; test cl, 1; jnz =>bail);
                    } else if size == 4 {
                        dynasm!(ops; .arch x64; test cl, 3; jnz =>bail);
                    }
                    dynasm!(ops
                        ; .arch x64
                        ; mov eax, ecx
                        ; shr eax, 16
                        ; mov rax, QWORD [r14 + rax * 8]
                        ; test rax, rax
                        ; jz =>bail
                        ; test ecx, 0x1000_0000
                        ; jnz =>bios_lbl
                        ; =>ret_lbl
                        ; movzx edx, cx
                    );
                    match (size, signed) {
                        (1, true) => dynasm!(ops; .arch x64; movsx eax, BYTE [rax + rdx]),
                        (1, false) => dynasm!(ops; .arch x64; movzx eax, BYTE [rax + rdx]),
                        (2, true) => dynasm!(ops; .arch x64; movsx eax, WORD [rax + rdx]),
                        (2, false) => dynasm!(ops; .arch x64; movzx eax, WORD [rax + rdx]),
                        _ => dynasm!(ops; .arch x64; mov eax, DWORD [rax + rdx]),
                    }
                    match size {
                        1 => dynasm!(ops
                            ; .arch x64
                            ; mov edx, ecx
                            ; and edx, 3
                            ; add rdx, QWORD [r13 + OFF_CTX_OPEN_BUS]
                            ; mov BYTE [rdx], al
                        ),
                        2 => dynasm!(ops
                            ; .arch x64
                            ; mov edx, ecx
                            ; and edx, 2
                            ; add rdx, QWORD [r13 + OFF_CTX_OPEN_BUS]
                            ; mov WORD [rdx], ax
                        ),
                        _ => dynasm!(ops
                            ; .arch x64
                            ; mov rdx, QWORD [r13 + OFF_CTX_OPEN_BUS]
                            ; mov DWORD [rdx], eax
                        ),
                    }
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rt);
                    if op.rt != 0 {
                        dynasm!(ops; .arch x64; mov r11d, eax);
                        pending_load_reg = op.rt;
                    }
                    extra_static = 5;
                }

                OpKind::Sb | OpKind::Sh | OpKind::Sw => {
                    let size = match kind {
                        OpKind::Sb => 1u8,
                        OpKind::Sh => 2,
                        _ => 4,
                    };
                    let imm = op.imm as i32;
                    cache.read_to(ops, op.rs, 1);
                    let bail = make_bail(ops, &mut bailouts, &cache);
                    if imm != 0 {
                        dynasm!(ops; .arch x64; add ecx, imm);
                    }
                    if size == 2 {
                        dynasm!(ops; .arch x64; test cl, 1; jnz =>bail);
                    } else if size == 4 {
                        dynasm!(ops; .arch x64; test cl, 3; jnz =>bail);
                    }
                    dynasm!(ops
                        ; .arch x64
                        ; mov eax, ecx
                        ; shr eax, 16
                        ; mov rax, QWORD [r15 + rax * 8]
                        ; test rax, rax
                        ; jz =>bail
                        ; movzx edx, cx
                        ; add rax, rdx
                    );
                    cache.read_to(ops, op.rt, 2);
                    match size {
                        1 => dynasm!(ops; .arch x64; mov BYTE [rax], dl),
                        2 => dynasm!(ops; .arch x64; mov WORD [rax], dx),
                        _ => dynasm!(ops; .arch x64; mov DWORD [rax], edx),
                    }
                    // Coherent I-Cache tag invalidation matching `Cpu::notify_ram_write`
                    dynasm!(ops
                        ; .arch x64
                        ; mov eax, ecx
                        ; shr eax, 4
                        ; and eax, 0xFF
                        ; mov rdx, QWORD [r13 + OFF_CTX_ICACHE_TAGS]
                        ; mov edx, DWORD [rdx + rax * 4]
                        ; xor edx, ecx
                        ; test edx, 0x001F_F000
                        ; jnz >skip_ic
                        ; mov rdx, QWORD [r13 + OFF_CTX_ICACHE_TAGS]
                        ; mov DWORD [rdx + rax * 4], 0
                        ; skip_ic:
                    );
                    // Commit prior delayed load before potential SMC exit
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                    let after_lbl = ops.new_dynamic_label();
                    after_stores.push(ColdAfterStore {
                        label: after_lbl,
                        next_pc: cur_pc.wrapping_add(4),
                        insn_count: (i + 1) as u64,
                        static_cycles: static_cycles + fetch_c + 1,
                        is_end_of_block: i + 1 == len,
                        ends_with_branch: meta.ends_with_branch,
                        snapshot: cache.snapshot(),
                    });
                    dynasm!(ops
                        ; .arch x64
                        ; mov eax, ecx
                        ; shr eax, 6
                        ; and eax, 0x7FFF
                        ; mov rdx, QWORD [r13 + OFF_CTX_CODE_BITMAP]
                        ; bt QWORD [rdx], rax
                        ; jnc >no_smc
                        ; shr eax, 6
                        ; jmp =>after_lbl
                        ; no_smc:
                    );
                    extra_static = 1;
                }

                OpKind::J => {
                    let tgt = op.imm as i32;
                    dynasm!(ops
                        ; .arch x64
                        ; mov DWORD [r13 + OFF_CTX_BR_TARGET], tgt
                        ; mov DWORD [r13 + OFF_CTX_BR_TAKEN], 1
                    );
                    branch_kind_info = Some((kind, op.imm));
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Jal => {
                    let tgt = op.imm as i32;
                    cache.write_imm(ops, 31, cur_pc.wrapping_add(8));
                    dynasm!(ops
                        ; .arch x64
                        ; mov DWORD [r13 + OFF_CTX_BR_TARGET], tgt
                        ; mov DWORD [r13 + OFF_CTX_BR_TAKEN], 1
                    );
                    branch_kind_info = Some((kind, op.imm));
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 31);
                }
                OpKind::Jr => {
                    cache.read_to(ops, op.rs, 0);
                    dynasm!(ops
                        ; .arch x64
                        ; mov DWORD [r13 + OFF_CTX_BR_TARGET], eax
                        ; mov DWORD [r13 + OFF_CTX_BR_TAKEN], 1
                    );
                    branch_kind_info = Some((kind, 0));
                    Self::emit_commit_delay(ops, &mut cache, in_reg, 0);
                }
                OpKind::Jalr => {
                    cache.read_to(ops, op.rs, 0);
                    cache.write_imm(ops, op.rd, cur_pc.wrapping_add(8));
                    dynasm!(ops
                        ; .arch x64
                        ; mov DWORD [r13 + OFF_CTX_BR_TARGET], eax
                        ; mov DWORD [r13 + OFF_CTX_BR_TAKEN], 1
                    );
                    branch_kind_info = Some((kind, 0));
                    Self::emit_commit_delay(ops, &mut cache, in_reg, op.rd);
                }
                OpKind::Beq | OpKind::Bne | OpKind::Blez | OpKind::Bgtz | OpKind::Bcondz => {
                    let tgt = op.imm as i32;
                    let fall = meta.fallthrough_pc as i32;
                    let rs_r = cache.read_host_or_load(ops, op.rs, 0);
                    let mut linked_dst = 0u8;
                    match kind {
                        OpKind::Beq => {
                            let rt_r = cache.read_host_or_load_avoid(ops, op.rt, 1, rs_r);
                            dynasm!(ops
                                ; .arch x64
                                ; cmp Rd(rs_r), Rd(rt_r)
                                ; mov eax, fall
                                ; mov ecx, tgt
                                ; cmove eax, ecx
                                ; sete dl
                                ; movzx edx, dl
                            );
                        }
                        OpKind::Bne => {
                            let rt_r = cache.read_host_or_load_avoid(ops, op.rt, 1, rs_r);
                            dynasm!(ops
                                ; .arch x64
                                ; cmp Rd(rs_r), Rd(rt_r)
                                ; mov eax, fall
                                ; mov ecx, tgt
                                ; cmovne eax, ecx
                                ; setne dl
                                ; movzx edx, dl
                            );
                        }
                        OpKind::Blez => dynasm!(ops
                            ; .arch x64
                            ; mov ecx, Rd(rs_r)
                            ; mov eax, fall
                            ; mov edx, tgt
                            ; cmp ecx, 0
                            ; cmovle eax, edx
                            ; setle dl
                            ; movzx edx, dl
                        ),
                        OpKind::Bgtz => dynasm!(ops
                            ; .arch x64
                            ; mov ecx, Rd(rs_r)
                            ; mov eax, fall
                            ; mov edx, tgt
                            ; cmp ecx, 0
                            ; cmovg eax, edx
                            ; setg dl
                            ; movzx edx, dl
                        ),
                        OpKind::Bcondz => {
                            let is_bgez = (op.rt & 1) != 0;
                            let do_link = (op.rt & 0x1E) == 0x10;
                            dynasm!(ops
                                ; .arch x64
                                ; mov ecx, Rd(rs_r)
                            );
                            if do_link {
                                cache.write_imm(ops, 31, cur_pc.wrapping_add(8));
                                linked_dst = 31;
                            }
                            dynasm!(ops
                                ; .arch x64
                                ; mov eax, fall
                                ; mov edx, tgt
                                ; cmp ecx, 0
                            );
                            if is_bgez {
                                dynasm!(ops; .arch x64; cmovge eax, edx; setge dl; movzx edx, dl);
                            } else {
                                dynasm!(ops; .arch x64; cmovl eax, edx; setl dl; movzx edx, dl);
                            }
                        }
                        _ => unreachable!(),
                    }
                    dynasm!(ops
                        ; .arch x64
                        ; mov DWORD [r13 + OFF_CTX_BR_TARGET], eax
                        ; mov DWORD [r13 + OFF_CTX_BR_TAKEN], edx
                    );
                    branch_kind_info = Some((kind, op.imm));
                    Self::emit_commit_delay(ops, &mut cache, in_reg, linked_dst);
                }

                OpKind::Mfc2 | OpKind::Cfc2 => {
                    let fn_off = if kind == OpKind::Mfc2 {
                        OFF_CTX_GTE_RD
                    } else {
                        OFF_CTX_GTE_RC
                    };
                    cache.flush_and_clear(ops);
                    if in_reg != 0 && in_reg != op.rt {
                        let off = reg_off(in_reg);
                        dynasm!(ops; .arch x64; mov DWORD [r12 + off], r11d);
                    }
                    Self::emit_gte_stall(ops, static_cycles, fetch_c);
                    Self::emit_call_helper_2(ops, fn_off, OFF_CTX_CPU, i32::from(op.rd));
                    if op.rt != 0 {
                        dynasm!(ops; .arch x64; mov r11d, eax);
                        pending_load_reg = op.rt;
                    }
                }
                OpKind::Mtc2 | OpKind::Ctc2 => {
                    let fn_off = if kind == OpKind::Mtc2 {
                        OFF_CTX_GTE_WD
                    } else {
                        OFF_CTX_GTE_WC
                    };
                    cache.read_to(ops, op.rt, 0);
                    dynasm!(ops; .arch x64; mov DWORD [r13 + OFF_CTX_TMP], eax);
                    cache.flush_and_clear(ops);
                    if in_reg != 0 {
                        let off = reg_off(in_reg);
                        dynasm!(ops; .arch x64; mov DWORD [r12 + off], r11d);
                    }
                    Self::emit_gte_stall(ops, static_cycles, fetch_c);
                    dynasm!(ops; .arch x64; mov eax, DWORD [r13 + OFF_CTX_TMP]);
                    Self::emit_call_helper_3_eax(ops, fn_off, OFF_CTX_CPU, i32::from(op.rd));
                }
                OpKind::GteCmd => {
                    cache.flush_and_clear(ops);
                    if in_reg != 0 {
                        let off = reg_off(in_reg);
                        dynasm!(ops; .arch x64; mov DWORD [r12 + off], r11d);
                    }
                    Self::emit_gte_stall(ops, static_cycles, fetch_c);
                    Self::emit_call_helper_2(ops, OFF_CTX_GTE_EXEC, OFF_CTX_CPU, op.imm as i32);
                    let delta = (static_cycles + fetch_c - 1) as i32;
                    dynasm!(ops
                        ; .arch x64
                        ; mov rcx, QWORD [r12 + OFF_CPU_CYCLE_COUNT]
                        ; add rcx, delta
                        ; add rcx, rax
                        ; mov QWORD [r12 + OFF_CPU_GTE_BUSY], rcx
                    );
                }
                OpKind::Lwc2 => {
                    let imm = op.imm as i32;
                    cache.read_to(ops, op.rs, 1);
                    let bail = make_bail(ops, &mut bailouts, &cache);
                    if imm != 0 {
                        dynasm!(ops; .arch x64; add ecx, imm);
                    }
                    dynasm!(ops
                        ; .arch x64
                        ; test cl, 3
                        ; jnz =>bail
                        ; mov eax, ecx
                        ; shr eax, 16
                        ; mov rax, QWORD [r14 + rax * 8]
                        ; test rax, rax
                        ; jz =>bail
                        ; mov DWORD [r13 + OFF_CTX_TMP], ecx
                    );
                    // Check BIOS budget BEFORE modifying open_bus or computing GTE stall
                    dynasm!(ops
                        ; .arch x64
                        ; test ecx, 0x1000_0000
                        ; jz >lwc2_ram
                        ; mov rdx, QWORD [r13 + OFF_CTX_SAFE_REM]
                        ; sub rdx, 19
                        ; cmp rdx, worst_i
                        ; jl =>bail
                        ; lwc2_ram:
                        ; movzx edx, cx
                        ; mov eax, DWORD [rax + rdx]
                        ; mov rdx, QWORD [r13 + OFF_CTX_OPEN_BUS]
                        ; mov DWORD [rdx], eax
                        ; mov QWORD [r13 + OFF_CTX_PTR], rax
                    );
                    cache.flush_and_clear(ops);
                    if in_reg != 0 {
                        let off = reg_off(in_reg);
                        dynasm!(ops; .arch x64; mov DWORD [r12 + off], r11d);
                    }
                    Self::emit_gte_stall(ops, static_cycles, fetch_c);
                    dynasm!(ops
                        ; .arch x64
                        ; test DWORD [r13 + OFF_CTX_TMP], 0x1000_0000
                        ; jz >lwc2_done_cyc
                        ; sub rbx, 19
                        ; sub QWORD [r13 + OFF_CTX_SAFE_REM], 19
                        ; add QWORD [r12 + OFF_CPU_CYCLE_COUNT], 19
                        ; add QWORD [r13 + OFF_CTX_EXEC_CYCLES], 19
                        ; lwc2_done_cyc:
                        ; mov eax, DWORD [r13 + OFF_CTX_PTR]
                    );
                    Self::emit_call_helper_3_eax(
                        ops,
                        OFF_CTX_GTE_WD,
                        OFF_CTX_CPU,
                        i32::from(op.rt),
                    );
                    extra_static = 5;
                }
                OpKind::Swc2 => {
                    let imm = op.imm as i32;
                    cache.flush_and_clear(ops);
                    let bail = make_bail(ops, &mut bailouts, &cache);
                    if op.rs == 0 {
                        dynasm!(ops; .arch x64; mov ecx, imm);
                    } else {
                        let off = reg_off(op.rs);
                        dynasm!(ops; .arch x64; mov ecx, DWORD [r12 + off]);
                        if imm != 0 {
                            dynasm!(ops; .arch x64; add ecx, imm);
                        }
                    }
                    dynasm!(ops
                        ; .arch x64
                        ; test cl, 3
                        ; jnz =>bail
                        ; mov eax, ecx
                        ; shr eax, 16
                        ; mov rax, QWORD [r15 + rax * 8]
                        ; test rax, rax
                        ; jz =>bail
                        ; movzx edx, cx
                        ; add rax, rdx
                        ; mov DWORD [r13 + OFF_CTX_TMP], ecx
                        ; mov QWORD [r13 + OFF_CTX_PTR], rax
                    );
                    if in_reg != 0 {
                        let off = reg_off(in_reg);
                        dynasm!(ops; .arch x64; mov DWORD [r12 + off], r11d);
                    }
                    Self::emit_gte_stall(ops, static_cycles, fetch_c);
                    Self::emit_call_helper_2(ops, OFF_CTX_GTE_RD, OFF_CTX_CPU, i32::from(op.rt));
                    dynasm!(ops
                        ; .arch x64
                        ; mov rdx, QWORD [r13 + OFF_CTX_PTR]
                        ; mov DWORD [rdx], eax
                        ; mov ecx, DWORD [r13 + OFF_CTX_TMP]
                        ; mov eax, ecx
                        ; shr eax, 4
                        ; and eax, 0xFF
                        ; mov rdx, QWORD [r13 + OFF_CTX_ICACHE_TAGS]
                        ; mov edx, DWORD [rdx + rax * 4]
                        ; xor edx, ecx
                        ; test edx, 0x001F_F000
                        ; jnz >skip_ic_swc2
                        ; mov rdx, QWORD [r13 + OFF_CTX_ICACHE_TAGS]
                        ; mov DWORD [rdx + rax * 4], 0
                        ; skip_ic_swc2:
                    );
                    let after_lbl = ops.new_dynamic_label();
                    after_stores.push(ColdAfterStore {
                        label: after_lbl,
                        next_pc: cur_pc.wrapping_add(4),
                        insn_count: (i + 1) as u64,
                        static_cycles: static_cycles + fetch_c + 1,
                        is_end_of_block: i + 1 == len,
                        ends_with_branch: meta.ends_with_branch,
                        snapshot: cache.snapshot(),
                    });
                    dynasm!(ops
                        ; .arch x64
                        ; mov eax, ecx
                        ; shr eax, 6
                        ; and eax, 0x7FFF
                        ; mov rdx, QWORD [r13 + OFF_CTX_CODE_BITMAP]
                        ; bt QWORD [rdx], rax
                        ; jnc >no_smc
                        ; shr eax, 6
                        ; jmp =>after_lbl
                        ; no_smc:
                    );
                    extra_static = 1;
                }
                OpKind::Unsupported => unreachable!("decode_basic_block filters Unsupported"),
            }

            static_cycles += fetch_c + extra_static;
        }

        // 3. Normal block epilogue: flush GPR cache, update PC/cycles/insns, chain or exit
        cache.flush_and_clear(ops);
        let sc_i = static_cycles as i32;
        let len_i = len as i32;
        let cur_pc_end = meta.fallthrough_pc.wrapping_sub(4) as i32;
        let last_op_i = last_opcode as i32;
        dynasm!(ops
            ; .arch x64
            ; mov DWORD [r12 + OFF_CPU_CURRENT_PC], cur_pc_end
            ; mov DWORD [r12 + OFF_CPU_LAST_OP], last_op_i
            ; mov BYTE [r12 + OFF_CPU_NEXT_IS_BR], 0
            ; mov BYTE [r12 + OFF_CPU_NEXT_BR_TAKEN], 0
            ; mov BYTE [r12 + OFF_CPU_INFLIGHT_REG], 0
            ; sub rbx, sc_i
            ; sub QWORD [r13 + OFF_CTX_SAFE_REM], sc_i
            ; add QWORD [r12 + OFF_CPU_CYCLE_COUNT], sc_i
            ; add QWORD [r13 + OFF_CTX_EXEC_CYCLES], sc_i
            ; add QWORD [r13 + OFF_CTX_EXEC_INSNS], len_i
        );
        if pending_load_reg != 0 {
            let pr = pending_load_reg as i8;
            dynasm!(ops
                ; .arch x64
                ; mov BYTE [r12 + OFF_CPU_QLOAD_REG], pr
                ; mov DWORD [r12 + OFF_CPU_QLOAD_VAL], r11d
            );
        } else {
            dynasm!(ops; .arch x64; mov BYTE [r12 + OFF_CPU_QLOAD_REG], 0);
        }

        let mut links: Vec<EmittedLink> = Vec::new();
        let mut alloc_link = |target_pc: u32| -> u32 {
            let id = next_link_base + (links.len() as u32);
            links.push(EmittedLink {
                link_id: id,
                target_pc,
            });
            id
        };

        let emit_const_chain =
            |ops: &mut Assembler, target_pc: u32, alloc_link: &mut dyn FnMut(u32) -> u32| {
                let t_i = target_pc as i32;
                let t4_i = target_pc.wrapping_add(4) as i32;
                dynasm!(ops
                    ; .arch x64
                    ; mov DWORD [r12 + OFF_CPU_PC], t_i
                    ; mov DWORD [r12 + OFF_CPU_NEXT_PC], t4_i
                );
                if pending_load_reg != 0 || is_hook_pc(target_pc) {
                    dynasm!(ops; .arch x64; jmp =>exit_label);
                } else if target_pc == meta.start_vaddr {
                    // Tight self-loop: skip all entry guards and jump straight to `body_label`!
                    dynasm!(ops
                        ; .arch x64
                        ; cmp DWORD [r13 + OFF_CTX_ALLOW_CHAIN], 0
                        ; je =>exit_label
                        ; test rbx, rbx
                        ; jle =>exit_label
                        ; cmp QWORD [r13 + OFF_CTX_SAFE_REM], worst_i
                        ; jl =>exit_label
                        ; jmp =>body_label
                    );
                } else {
                    let lid = alloc_link(target_pc);
                    let loff = (lid as i32) * 4;
                    dynasm!(ops
                        ; .arch x64
                        ; cmp DWORD [r13 + OFF_CTX_ALLOW_CHAIN], 0
                        ; je =>exit_label
                        ; test rbx, rbx
                        ; jle =>exit_label
                        ; mov rax, QWORD [r13 + OFF_CTX_LINKS]
                        ; mov eax, DWORD [rax + loff]
                        ; add rax, QWORD [r13 + OFF_CTX_CODE_BASE]
                        ; jmp rax
                    );
                }
            };

        match branch_kind_info {
            None => emit_const_chain(ops, meta.fallthrough_pc, &mut alloc_link),
            Some((OpKind::J | OpKind::Jal, tgt)) => emit_const_chain(ops, tgt, &mut alloc_link),
            Some((OpKind::Jr | OpKind::Jalr, _)) => {
                dynasm!(ops
                    ; .arch x64
                    ; mov eax, DWORD [r13 + OFF_CTX_BR_TARGET]
                    ; mov DWORD [r12 + OFF_CPU_PC], eax
                    ; add eax, 4
                    ; mov DWORD [r12 + OFF_CPU_NEXT_PC], eax
                );
                if pending_load_reg != 0 {
                    dynasm!(ops; .arch x64; jmp =>exit_label);
                } else {
                    dynasm!(ops; .arch x64; jmp =>dispatch_label);
                }
            }
            Some((_, tgt)) => {
                dynasm!(ops
                    ; .arch x64
                    ; cmp DWORD [r13 + OFF_CTX_BR_TAKEN], 0
                    ; je >not_taken
                );
                emit_const_chain(ops, tgt, &mut alloc_link);
                dynasm!(ops; .arch x64; not_taken:);
                emit_const_chain(ops, meta.fallthrough_pc, &mut alloc_link);
            }
        }

        // 4. Cold out-of-line stubs (BIOS loads, SMC invalidations, bailouts)
        for bl in bios_loads {
            let extra = bl.extra_cycles;
            let wf = bl.worst_fast;
            dynasm!(ops
                ; .arch x64
                ; =>bl.label
                ; mov rdx, QWORD [r13 + OFF_CTX_SAFE_REM]
                ; sub rdx, extra
                ; cmp rdx, wf
                ; jl =>bl.bail_label
                ; mov QWORD [r13 + OFF_CTX_SAFE_REM], rdx
                ; sub rbx, extra
                ; add QWORD [r12 + OFF_CPU_CYCLE_COUNT], extra
                ; add QWORD [r13 + OFF_CTX_EXEC_CYCLES], extra
                ; jmp =>bl.ret_label
            );
        }

        for st in after_stores {
            let sc = st.static_cycles as i32;
            let ic = st.insn_count as i32;
            let npc = st.next_pc as i32;
            let npc4 = st.next_pc.wrapping_add(4) as i32;
            // On SMC hit: `eax` holds `page` (`0..511`), `ecx` holds `vaddr`.
            dynasm!(ops
                ; .arch x64
                ; =>st.label
                ; mov rdx, QWORD [r13 + OFF_CTX_PAGE_GEN]
                ; add DWORD [rdx + rax * 4], 1
                ; jnz >no_wrap
                ; mov DWORD [rdx + rax * 4], -1
                ; mov DWORD [r13 + OFF_CTX_TMP], ecx
            );
            st.snapshot.emit_flush(ops);
            dynasm!(ops; .arch x64; mov eax, DWORD [r13 + OFF_CTX_TMP]);
            #[cfg(windows)]
            dynasm!(ops
                ; .arch x64
                ; mov rcx, QWORD [r13 + OFF_CTX_BUS]
                ; mov edx, eax
                ; call QWORD [r13 + OFF_CTX_MARK_DIRTY]
            );
            #[cfg(not(windows))]
            dynasm!(ops
                ; .arch x64
                ; mov rdi, QWORD [r13 + OFF_CTX_BUS]
                ; mov esi, eax
                ; call QWORD [r13 + OFF_CTX_MARK_DIRTY]
            );
            dynasm!(ops; .arch x64; jmp >smc_exit);
            dynasm!(ops; .arch x64; no_wrap:);
            st.snapshot.emit_flush(ops);
            dynasm!(ops
                ; .arch x64
                ; smc_exit:
                ; mov BYTE [r12 + OFF_CPU_INFLIGHT_REG], 0
                ; mov BYTE [r12 + OFF_CPU_QLOAD_REG], 0
                ; mov BYTE [r12 + OFF_CPU_NEXT_IS_BR], 0
                ; mov BYTE [r12 + OFF_CPU_NEXT_BR_TAKEN], 0
                ; sub rbx, sc
                ; sub QWORD [r13 + OFF_CTX_SAFE_REM], sc
                ; add QWORD [r12 + OFF_CPU_CYCLE_COUNT], sc
                ; add QWORD [r13 + OFF_CTX_EXEC_CYCLES], sc
                ; add QWORD [r13 + OFF_CTX_EXEC_INSNS], ic
            );
            if st.is_end_of_block && st.ends_with_branch {
                dynasm!(ops
                    ; .arch x64
                    ; mov eax, DWORD [r13 + OFF_CTX_BR_TARGET]
                    ; mov DWORD [r12 + OFF_CPU_PC], eax
                    ; add eax, 4
                    ; mov DWORD [r12 + OFF_CPU_NEXT_PC], eax
                    ; jmp =>exit_label
                );
            } else {
                dynasm!(ops
                    ; .arch x64
                    ; mov DWORD [r12 + OFF_CPU_PC], npc
                    ; mov DWORD [r12 + OFF_CPU_NEXT_PC], npc4
                    ; jmp =>exit_label
                );
            }
        }

        for b in bailouts {
            let pc_i = b.pc as i32;
            let pc4_i = b.pc.wrapping_add(4) as i32;
            let sc = b.static_cycles as i32;
            let ic = b.insn_idx as i32;
            dynasm!(ops; .arch x64; =>b.label);
            b.snapshot.emit_flush(ops);
            if b.in_reg != 0 {
                let ir = b.in_reg as i8;
                dynasm!(ops
                    ; .arch x64
                    ; mov BYTE [r12 + OFF_CPU_QLOAD_REG], ir
                    ; mov DWORD [r12 + OFF_CPU_QLOAD_VAL], r11d
                );
            } else {
                dynasm!(ops; .arch x64; mov BYTE [r12 + OFF_CPU_QLOAD_REG], 0);
            }
            dynasm!(ops
                ; .arch x64
                ; mov BYTE [r12 + OFF_CPU_INFLIGHT_REG], 0
                ; mov DWORD [r12 + OFF_CPU_PC], pc_i
            );
            if b.is_ds {
                dynasm!(ops
                    ; .arch x64
                    ; mov eax, DWORD [r13 + OFF_CTX_BR_TARGET]
                    ; mov DWORD [r12 + OFF_CPU_NEXT_PC], eax
                    ; mov BYTE [r12 + OFF_CPU_NEXT_IS_BR], 1
                    ; mov al, BYTE [r13 + OFF_CTX_BR_TAKEN]
                    ; mov BYTE [r12 + OFF_CPU_NEXT_BR_TAKEN], al
                );
            } else {
                dynasm!(ops
                    ; .arch x64
                    ; mov DWORD [r12 + OFF_CPU_NEXT_PC], pc4_i
                    ; mov BYTE [r12 + OFF_CPU_NEXT_IS_BR], 0
                    ; mov BYTE [r12 + OFF_CPU_NEXT_BR_TAKEN], 0
                );
            }
            if sc != 0 {
                dynasm!(ops
                    ; .arch x64
                    ; sub rbx, sc
                    ; sub QWORD [r13 + OFF_CTX_SAFE_REM], sc
                    ; add QWORD [r12 + OFF_CPU_CYCLE_COUNT], sc
                    ; add QWORD [r13 + OFF_CTX_EXEC_CYCLES], sc
                );
            }
            if ic != 0 {
                dynasm!(ops; .arch x64; add QWORD [r13 + OFF_CTX_EXEC_INSNS], ic);
            }
            dynasm!(ops; .arch x64; jmp =>exit_label);
        }

        ops.commit().ok()?;
        Some(CompiledBlock {
            chain_offset,
            links,
        })
    }
}
