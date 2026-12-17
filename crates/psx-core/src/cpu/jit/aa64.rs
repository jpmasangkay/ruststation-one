//! Single-pass `aarch64` (AAPCS64) `dynasm-rs` JIT backend.
//!
//! Uses a generic `DynasmLabelApi<Relocation = Aarch64Relocation>` emitter so the complete
//! AArch64 code generator is compiled and unit-tested via `VecAssembler` on `x86_64` hosts as
//! well as assembled into executable memory via `dynasmrt::aarch64::Assembler` on `aarch64`.
//!
//! Register contract inside JIT code (AAPCS64):
//! - `x19`: `*mut Cpu` (`regs[0..32]` at offset 0)
//! - `x20`: `*mut JitCtx`
//! - `x21`: `read_lut: *const *const u8`
//! - `x22`: `write_lut: *const *mut u8`
//! - `x23`: `downcount: i64`
//! - `w24`: pending 1-instruction delayed load value
//! - `w0..w3` / `x0..x3`, `x9..x12`: volatile scratch registers

#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
// `dynasm!` 5.1 expands dynamic `W(u8)` / `X(u8)` operands through `Into::<u8>::into`.
#![allow(clippy::useless_conversion)]

use super::{
    CompiledBlock, DISPATCH_MASK, EmittedLink, JitCtx, JitDispatchSlot, SKIP_OFFSET, block_flags,
    dispatch_slot,
};
use crate::cpu::cached::{BIOS_PAGE_IDX, BlockMeta, DecodedOp, OpKind, is_hook_pc};
use crate::cpu::{Cpu, PendingLoad};
use core::mem::offset_of;
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, aarch64::Aarch64Relocation, dynasm};

#[cfg(target_arch = "aarch64")]
use dynasmrt::{ExecutableBuffer, Executor, aarch64::Assembler};
#[cfg(target_arch = "aarch64")]
use std::io;
#[cfg(target_arch = "aarch64")]
use std::sync::RwLockReadGuard;

const OFF_CPU_REGS: u32 = offset_of!(Cpu, regs) as u32;
const OFF_CPU_PC: u32 = offset_of!(Cpu, pc) as u32;
const OFF_CPU_NEXT_PC: u32 = offset_of!(Cpu, next_pc) as u32;
const OFF_CPU_CURRENT_PC: u32 = offset_of!(Cpu, current_pc) as u32;
const OFF_CPU_LAST_OP: u32 = offset_of!(Cpu, last_opcode) as u32;
const OFF_CPU_HI: u32 = offset_of!(Cpu, hi) as u32;
const OFF_CPU_LO: u32 = offset_of!(Cpu, lo) as u32;
const OFF_CPU_QLOAD_REG: u32 = (offset_of!(Cpu, queued_load) + offset_of!(PendingLoad, reg)) as u32;
const OFF_CPU_QLOAD_VAL: u32 = (offset_of!(Cpu, queued_load) + offset_of!(PendingLoad, val)) as u32;
const OFF_CPU_INFLIGHT_REG: u32 =
    (offset_of!(Cpu, in_flight_load) + offset_of!(PendingLoad, reg)) as u32;
const OFF_CPU_NEXT_IS_BR: u32 = offset_of!(Cpu, next_is_branch) as u32;
const OFF_CPU_NEXT_BR_TAKEN: u32 = offset_of!(Cpu, next_branch_taken) as u32;
const OFF_CPU_CYCLE_COUNT: u32 = offset_of!(Cpu, cycle_count) as u32;
const OFF_CPU_GTE_BUSY: u32 = offset_of!(Cpu, gte_busy_until) as u32;

const OFF_CTX_CPU: u32 = offset_of!(JitCtx, cpu) as u32;
const OFF_CTX_BUS: u32 = offset_of!(JitCtx, bus) as u32;
const OFF_CTX_READ_LUT: u32 = offset_of!(JitCtx, read_lut) as u32;
const OFF_CTX_WRITE_LUT: u32 = offset_of!(JitCtx, write_lut) as u32;
const OFF_CTX_PAGE_GEN: u32 = offset_of!(JitCtx, page_gen) as u32;
const OFF_CTX_CODE_BITMAP: u32 = offset_of!(JitCtx, code_bitmap) as u32;
const OFF_CTX_OPEN_BUS: u32 = offset_of!(JitCtx, open_bus) as u32;
const OFF_CTX_ICACHE_TAGS: u32 = offset_of!(JitCtx, icache_tags) as u32;
const OFF_CTX_CODE_BASE: u32 = offset_of!(JitCtx, code_base) as u32;
const OFF_CTX_DISPATCH: u32 = offset_of!(JitCtx, dispatch_table) as u32;
const OFF_CTX_LINKS: u32 = offset_of!(JitCtx, link_offsets) as u32;
const OFF_CTX_DOWNCOUNT: u32 = offset_of!(JitCtx, downcount) as u32;
const OFF_CTX_SAFE_REM: u32 = offset_of!(JitCtx, safe_remaining) as u32;
const OFF_CTX_EXEC_CYCLES: u32 = offset_of!(JitCtx, executed_cycles) as u32;
const OFF_CTX_EXEC_INSNS: u32 = offset_of!(JitCtx, executed_insns) as u32;
const OFF_CTX_ENTRY_OFFSET: u32 = offset_of!(JitCtx, entry_offset) as u32;
const OFF_CTX_FLAGS: u32 = offset_of!(JitCtx, flags) as u32;
const OFF_CTX_ALLOW_CHAIN: u32 = offset_of!(JitCtx, allow_chain) as u32;
const OFF_CTX_BR_TARGET: u32 = offset_of!(JitCtx, scratch_branch_target) as u32;
const OFF_CTX_BR_TAKEN: u32 = offset_of!(JitCtx, scratch_branch_taken) as u32;
const OFF_CTX_TMP: u32 = offset_of!(JitCtx, scratch_tmp) as u32;
const OFF_CTX_PTR: u32 = offset_of!(JitCtx, scratch_ptr) as u32;
const OFF_CTX_GTE_RD: u32 = offset_of!(JitCtx, gte_read_data) as u32;
const OFF_CTX_GTE_RC: u32 = offset_of!(JitCtx, gte_read_ctrl) as u32;
const OFF_CTX_GTE_WD: u32 = offset_of!(JitCtx, gte_write_data) as u32;
const OFF_CTX_GTE_WC: u32 = offset_of!(JitCtx, gte_write_ctrl) as u32;
const OFF_CTX_GTE_EXEC: u32 = offset_of!(JitCtx, gte_execute) as u32;
const OFF_CTX_MARK_DIRTY: u32 = offset_of!(JitCtx, mark_page_dirty) as u32;

const OFF_SLOT_VADDR: u32 = offset_of!(JitDispatchSlot, start_vaddr) as u32;
const OFF_SLOT_FMASK: u32 = offset_of!(JitDispatchSlot, flags_mask) as u32;
const OFF_SLOT_FVAL: u32 = offset_of!(JitDispatchSlot, flags_val) as u32;
const OFF_SLOT_OFFSET: u32 = offset_of!(JitDispatchSlot, code_offset) as u32;
const OFF_SLOT_PAGE_GEN: u32 = offset_of!(JitDispatchSlot, page_gen) as u32;

#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
trait Aa64Asm: DynasmApi + DynasmLabelApi<Relocation = Aarch64Relocation> {
    fn new_lbl(&mut self) -> DynamicLabel;
}

impl Aa64Asm for dynasmrt::VecAssembler<Aarch64Relocation> {
    fn new_lbl(&mut self) -> DynamicLabel {
        self.new_dynamic_label()
    }
}

#[cfg(target_arch = "aarch64")]
impl Aa64Asm for Assembler {
    fn new_lbl(&mut self) -> DynamicLabel {
        self.new_dynamic_label()
    }
}

#[inline(always)]
const fn reg_off(mips: u8) -> u32 {
    OFF_CPU_REGS + (mips as u32) * 4
}

fn emit_mov_w<A: Aa64Asm>(ops: &mut A, reg: u8, val: u32) {
    let lo = val & 0xFFFF;
    let hi = (val >> 16) & 0xFFFF;
    dynasm!(ops; .arch aarch64; movz W(reg), lo);
    if hi != 0 {
        dynasm!(ops; .arch aarch64; movk W(reg), hi, lsl 16);
    }
}

fn emit_load_reg<A: Aa64Asm>(ops: &mut A, dst_w: u8, mips: u8) {
    if mips == 0 {
        dynasm!(ops; .arch aarch64; mov W(dst_w), wzr);
    } else {
        let off = reg_off(mips);
        dynasm!(ops; .arch aarch64; ldr W(dst_w), [x19, off]);
    }
}

fn emit_store_reg<A: Aa64Asm>(ops: &mut A, mips: u8, src_w: u8) {
    if mips != 0 {
        let off = reg_off(mips);
        dynasm!(ops; .arch aarch64; str W(src_w), [x19, off]);
    }
}

fn emit_commit_delay<A: Aa64Asm>(ops: &mut A, in_reg: u8, written_dst: u8) {
    if in_reg != 0 && in_reg != written_dst {
        let off = reg_off(in_reg);
        dynasm!(ops; .arch aarch64; str w24, [x19, off]);
    }
}

fn emit_add_cycles_reg<A: Aa64Asm>(ops: &mut A, delta_x: u8) {
    dynasm!(ops
        ; .arch aarch64
        ; sub x23, x23, X(delta_x)
        ; ldr x10, [x20, OFF_CTX_SAFE_REM]
        ; sub x10, x10, X(delta_x)
        ; str x10, [x20, OFF_CTX_SAFE_REM]
        ; ldr x10, [x19, OFF_CPU_CYCLE_COUNT]
        ; add x10, x10, X(delta_x)
        ; str x10, [x19, OFF_CPU_CYCLE_COUNT]
        ; ldr x10, [x20, OFF_CTX_EXEC_CYCLES]
        ; add x10, x10, X(delta_x)
        ; str x10, [x20, OFF_CTX_EXEC_CYCLES]
    );
}

fn emit_gte_stall<A: Aa64Asm>(ops: &mut A, static_cycles: u64, fetch_c: u64) {
    let delta = (static_cycles + fetch_c - 1) as u32;
    emit_mov_w(ops, 9, delta);
    dynasm!(ops
        ; .arch aarch64
        ; ldr x10, [x19, OFF_CPU_CYCLE_COUNT]
        ; add x10, x10, x9
        ; ldr x11, [x19, OFF_CPU_GTE_BUSY]
        ; cmp x10, x11
        ; b.hs >no_stall
        ; sub x9, x11, x10
        ; add x9, x9, #1
    );
    emit_add_cycles_reg(ops, 9);
    dynasm!(ops; .arch aarch64; no_stall:);
}

fn emit_trampoline<A: Aa64Asm>(ops: &mut A, exit_label: DynamicLabel) {
    dynasm!(ops
        ; .arch aarch64
        ; stp x29, x30, [sp, #-64]!
        ; stp x19, x20, [sp, #16]
        ; stp x21, x22, [sp, #32]
        ; stp x23, x24, [sp, #48]
        ; mov x20, x0
        ; ldr x19, [x20, OFF_CTX_CPU]
        ; ldr x21, [x20, OFF_CTX_READ_LUT]
        ; ldr x22, [x20, OFF_CTX_WRITE_LUT]
        ; ldr x23, [x20, OFF_CTX_DOWNCOUNT]
        ; ldr x9, [x20, OFF_CTX_CODE_BASE]
        ; ldr x10, [x20, OFF_CTX_ENTRY_OFFSET]
        ; add x9, x9, x10
        ; br x9

        ; =>exit_label
        ; str x23, [x20, OFF_CTX_DOWNCOUNT]
        ; ldp x23, x24, [sp, #48]
        ; ldp x21, x22, [sp, #32]
        ; ldp x19, x20, [sp, #16]
        ; ldp x29, x30, [sp], #64
        ; ret
    );
}

fn emit_dispatch_stub<A: Aa64Asm>(
    ops: &mut A,
    dispatch_label: DynamicLabel,
    exit_label: DynamicLabel,
) {
    dynasm!(ops
        ; .arch aarch64
        ; =>dispatch_label
        ; ldr w9, [x20, OFF_CTX_ALLOW_CHAIN]
        ; cbz w9, =>exit_label
        ; cmp x23, #0
        ; b.le =>exit_label
        ; ldr w0, [x19, OFF_CPU_PC]
        ; lsr w1, w0, #2
        ; lsr w2, w0, #18
        ; eor w1, w1, w2
    );
    emit_mov_w(ops, 2, DISPATCH_MASK);
    dynasm!(ops
        ; .arch aarch64
        ; and w1, w1, w2
        ; lsl x1, x1, #5
        ; ldr x9, [x20, OFF_CTX_DISPATCH]
        ; add x9, x9, x1
        ; ldr w2, [x9, OFF_SLOT_OFFSET]
    );
    emit_mov_w(ops, 3, SKIP_OFFSET);
    dynasm!(ops
        ; .arch aarch64
        ; cmp w2, w3
        ; b.hs =>exit_label
        ; ldr w1, [x9, OFF_SLOT_VADDR]
        ; cmp w1, w0
        ; b.ne =>exit_label
        ; ldr w0, [x20, OFF_CTX_FLAGS]
        ; ldr w1, [x9, OFF_SLOT_FMASK]
        ; ldr w3, [x9, OFF_SLOT_FVAL]
        ; and w0, w0, w1
        ; cmp w0, w3
        ; b.ne =>exit_label
        ; ldr x10, [x20, OFF_CTX_CODE_BASE]
        ; add x10, x10, x2
        ; br x10
    );
}

struct ColdBailout {
    label: DynamicLabel,
    pc: u32,
    insn_idx: u32,
    static_cycles: u32,
    in_reg: u8,
    is_ds: bool,
}

struct ColdAfterStore {
    label: DynamicLabel,
    next_pc: u32,
    insn_count: u32,
    static_cycles: u32,
    is_end_of_block: bool,
    ends_with_branch: bool,
}

#[allow(dead_code)]
fn emit_block_generic<A: Aa64Asm>(
    ops: &mut A,
    exit_label: DynamicLabel,
    dispatch_label: DynamicLabel,
    meta: &BlockMeta,
    block_ops: &[DecodedOp],
    last_opcode: u32,
    next_link_base: u32,
) -> CompiledBlock {
    let chain_offset = ops.offset().0 as u32;
    let body_label = ops.new_lbl();

    let (fmask, fval) = block_flags(meta);
    emit_mov_w(ops, 1, fmask);
    emit_mov_w(ops, 2, fval);
    dynasm!(ops
        ; .arch aarch64
        ; ldr w0, [x20, OFF_CTX_FLAGS]
        ; and w0, w0, w1
        ; cmp w0, w2
        ; b.ne =>exit_label
    );
    emit_mov_w(ops, 1, meta.worst_fast_cycles);
    dynasm!(ops
        ; .arch aarch64
        ; ldr x0, [x20, OFF_CTX_SAFE_REM]
        ; cmp x0, x1
        ; b.lt =>exit_label
    );
    let slot_byte_off = (dispatch_slot(meta.start_vaddr) as u32) * 32;
    emit_mov_w(ops, 1, slot_byte_off);
    emit_mov_w(ops, 2, chain_offset);
    dynasm!(ops
        ; .arch aarch64
        ; ldr x9, [x20, OFF_CTX_DISPATCH]
        ; add x9, x9, x1
        ; ldr w0, [x9, OFF_SLOT_OFFSET]
        ; cmp w0, w2
        ; b.ne =>exit_label
    );
    if meta.page_idx != BIOS_PAGE_IDX {
        let pg_off = u32::from(meta.page_idx) * 4;
        emit_mov_w(ops, 1, pg_off);
        dynasm!(ops
            ; .arch aarch64
            ; ldr w2, [x9, OFF_SLOT_PAGE_GEN]
            ; ldr x10, [x20, OFF_CTX_PAGE_GEN]
            ; ldr w0, [x10, x1]
            ; cmp w0, w2
            ; b.ne =>exit_label
        );
    }
    if meta.cacheable {
        let first_word = ((meta.start_phys >> 2) & 3) as usize;
        let last_phys = meta.start_phys + ((u32::from(meta.op_count) - 1) << 2);
        let first_line = ((meta.start_phys >> 4) & 0xFF) as usize;
        let last_line = ((last_phys >> 4) & 0xFF) as usize;
        let last_word = ((last_phys >> 2) & 3) as usize;
        let tag = meta.start_phys & 0xFFFF_F000;
        dynasm!(ops; .arch aarch64; ldr x9, [x20, OFF_CTX_ICACHE_TAGS]);
        for line in first_line..=last_line {
            let mut want = 0x0Fu32;
            if line == first_line {
                want &= (0x0Fu32 << first_word) & 0x0F;
            }
            if line == last_line {
                want &= (1u32 << (last_word + 1)) - 1;
            }
            let loff = (line as u32) * 4;
            emit_mov_w(ops, 1, 0xFFFF_F000 | want);
            emit_mov_w(ops, 2, tag | want);
            dynasm!(ops
                ; .arch aarch64
                ; ldr w0, [x9, loff]
                ; and w0, w0, w1
                ; cmp w0, w2
                ; b.ne =>exit_label
            );
        }
    }

    dynasm!(ops; .arch aarch64; =>body_label);

    let len = block_ops.len();
    let fetch_c = u64::from(meta.fetch_cycles);
    let mut pending_load_reg = 0u8;
    let mut static_cycles = 0u64;
    let mut bailouts = Vec::new();
    let mut after_stores = Vec::new();
    let mut branch_info: Option<(OpKind, u32)> = None;

    for (i, &op) in block_ops.iter().enumerate() {
        let cur_pc = meta.start_vaddr.wrapping_add((i as u32) * 4);
        let is_ds = meta.ends_with_branch && i + 1 == len;
        let in_reg = pending_load_reg;
        pending_load_reg = 0;
        let kind = OpKind::from_u8(op.kind);

        let make_bail = |ops: &mut A, bailouts: &mut Vec<ColdBailout>| -> DynamicLabel {
            let label = ops.new_lbl();
            bailouts.push(ColdBailout {
                label,
                pc: cur_pc,
                insn_idx: i as u32,
                static_cycles: static_cycles as u32,
                in_reg,
                is_ds,
            });
            label
        };

        let mut extra_static = 0u64;
        match kind {
            OpKind::Nop => emit_commit_delay(ops, in_reg, 0),
            OpKind::Sll => {
                if op.rd != 0 {
                    emit_load_reg(ops, 0, op.rt);
                    if op.imm != 0 {
                        emit_mov_w(ops, 1, op.imm);
                        dynasm!(ops; .arch aarch64; lsl w0, w0, w1);
                    }
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Srl => {
                if op.rd != 0 {
                    emit_load_reg(ops, 0, op.rt);
                    if op.imm != 0 {
                        emit_mov_w(ops, 1, op.imm);
                        dynasm!(ops; .arch aarch64; lsr w0, w0, w1);
                    }
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Sra => {
                if op.rd != 0 {
                    emit_load_reg(ops, 0, op.rt);
                    if op.imm != 0 {
                        emit_mov_w(ops, 1, op.imm);
                        dynasm!(ops; .arch aarch64; asr w0, w0, w1);
                    }
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Sllv | OpKind::Srlv | OpKind::Srav => {
                if op.rd != 0 {
                    emit_load_reg(ops, 0, op.rt);
                    emit_load_reg(ops, 1, op.rs);
                    match kind {
                        OpKind::Sllv => dynasm!(ops; .arch aarch64; lsl w0, w0, w1),
                        OpKind::Srlv => dynasm!(ops; .arch aarch64; lsr w0, w0, w1),
                        _ => dynasm!(ops; .arch aarch64; asr w0, w0, w1),
                    }
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Mfhi => {
                if op.rd != 0 {
                    dynasm!(ops; .arch aarch64; ldr w0, [x19, OFF_CPU_HI]);
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Mthi => {
                emit_load_reg(ops, 0, op.rs);
                dynasm!(ops; .arch aarch64; str w0, [x19, OFF_CPU_HI]);
                emit_commit_delay(ops, in_reg, 0);
            }
            OpKind::Mflo => {
                if op.rd != 0 {
                    dynasm!(ops; .arch aarch64; ldr w0, [x19, OFF_CPU_LO]);
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Mtlo => {
                emit_load_reg(ops, 0, op.rs);
                dynasm!(ops; .arch aarch64; str w0, [x19, OFF_CPU_LO]);
                emit_commit_delay(ops, in_reg, 0);
            }
            OpKind::Mult => {
                emit_load_reg(ops, 0, op.rs);
                emit_load_reg(ops, 1, op.rt);
                dynasm!(ops
                    ; .arch aarch64
                    ; smull x0, w0, w1
                    ; str w0, [x19, OFF_CPU_LO]
                    ; lsr x0, x0, #32
                    ; str w0, [x19, OFF_CPU_HI]
                );
                emit_commit_delay(ops, in_reg, 0);
            }
            OpKind::Multu => {
                emit_load_reg(ops, 0, op.rs);
                emit_load_reg(ops, 1, op.rt);
                dynasm!(ops
                    ; .arch aarch64
                    ; umull x0, w0, w1
                    ; str w0, [x19, OFF_CPU_LO]
                    ; lsr x0, x0, #32
                    ; str w0, [x19, OFF_CPU_HI]
                );
                emit_commit_delay(ops, in_reg, 0);
            }
            OpKind::Div | OpKind::Divu => {
                emit_load_reg(ops, 0, op.rs);
                emit_load_reg(ops, 1, op.rt);
                if kind == OpKind::Div {
                    emit_mov_w(ops, 9, 0x8000_0000);
                    emit_mov_w(ops, 10, 0xFFFF_FFFF);
                    dynasm!(ops
                        ; .arch aarch64
                        ; cbnz w1, >nz
                        ; str w0, [x19, OFF_CPU_HI]
                        ; movz w2, #1
                        ; cmp w0, #0
                        ; csel w2, w10, w2, ge
                        ; str w2, [x19, OFF_CPU_LO]
                        ; b >done
                        ; nz:
                        ; cmp w0, w9
                        ; b.ne >norm
                        ; cmp w1, w10
                        ; b.ne >norm
                        ; str w9, [x19, OFF_CPU_LO]
                        ; str wzr, [x19, OFF_CPU_HI]
                        ; b >done
                        ; norm:
                        ; sdiv w2, w0, w1
                        ; msub w3, w2, w1, w0
                        ; str w2, [x19, OFF_CPU_LO]
                        ; str w3, [x19, OFF_CPU_HI]
                        ; done:
                    );
                } else {
                    emit_mov_w(ops, 10, 0xFFFF_FFFF);
                    dynasm!(ops
                        ; .arch aarch64
                        ; cbnz w1, >nz
                        ; str w0, [x19, OFF_CPU_HI]
                        ; str w10, [x19, OFF_CPU_LO]
                        ; b >done
                        ; nz:
                        ; udiv w2, w0, w1
                        ; msub w3, w2, w1, w0
                        ; str w2, [x19, OFF_CPU_LO]
                        ; str w3, [x19, OFF_CPU_HI]
                        ; done:
                    );
                }
                emit_commit_delay(ops, in_reg, 0);
            }
            OpKind::Add | OpKind::Sub => {
                let bail = make_bail(ops, &mut bailouts);
                emit_load_reg(ops, 0, op.rs);
                emit_load_reg(ops, 1, op.rt);
                if kind == OpKind::Add {
                    dynasm!(ops; .arch aarch64; adds w0, w0, w1; b.vs =>bail);
                } else {
                    dynasm!(ops; .arch aarch64; subs w0, w0, w1; b.vs =>bail);
                }
                emit_store_reg(ops, op.rd, 0);
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Addu | OpKind::Subu | OpKind::And | OpKind::Or | OpKind::Xor | OpKind::Nor => {
                if op.rd != 0 {
                    emit_load_reg(ops, 0, op.rs);
                    emit_load_reg(ops, 1, op.rt);
                    match kind {
                        OpKind::Addu => dynasm!(ops; .arch aarch64; add w0, w0, w1),
                        OpKind::Subu => dynasm!(ops; .arch aarch64; sub w0, w0, w1),
                        OpKind::And => dynasm!(ops; .arch aarch64; and w0, w0, w1),
                        OpKind::Or => dynasm!(ops; .arch aarch64; orr w0, w0, w1),
                        OpKind::Xor => dynasm!(ops; .arch aarch64; eor w0, w0, w1),
                        _ => dynasm!(ops; .arch aarch64; orr w0, w0, w1; mvn w0, w0),
                    }
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Slt | OpKind::Sltu => {
                if op.rd != 0 {
                    emit_load_reg(ops, 0, op.rs);
                    emit_load_reg(ops, 1, op.rt);
                    dynasm!(ops; .arch aarch64; cmp w0, w1);
                    if kind == OpKind::Slt {
                        dynasm!(ops; .arch aarch64; cset w0, lt);
                    } else {
                        dynasm!(ops; .arch aarch64; cset w0, lo);
                    }
                    emit_store_reg(ops, op.rd, 0);
                }
                emit_commit_delay(ops, in_reg, op.rd);
            }
            OpKind::Addi => {
                let bail = make_bail(ops, &mut bailouts);
                emit_load_reg(ops, 0, op.rs);
                emit_mov_w(ops, 1, op.imm);
                dynasm!(ops; .arch aarch64; adds w0, w0, w1; b.vs =>bail);
                emit_store_reg(ops, op.rt, 0);
                emit_commit_delay(ops, in_reg, op.rt);
            }
            OpKind::Addiu | OpKind::Andi | OpKind::Ori | OpKind::Xori => {
                if op.rt != 0 {
                    emit_load_reg(ops, 0, op.rs);
                    emit_mov_w(ops, 1, op.imm);
                    match kind {
                        OpKind::Addiu => dynasm!(ops; .arch aarch64; add w0, w0, w1),
                        OpKind::Andi => dynasm!(ops; .arch aarch64; and w0, w0, w1),
                        OpKind::Ori => dynasm!(ops; .arch aarch64; orr w0, w0, w1),
                        _ => dynasm!(ops; .arch aarch64; eor w0, w0, w1),
                    }
                    emit_store_reg(ops, op.rt, 0);
                }
                emit_commit_delay(ops, in_reg, op.rt);
            }
            OpKind::Slti | OpKind::Sltiu => {
                if op.rt != 0 {
                    emit_load_reg(ops, 0, op.rs);
                    emit_mov_w(ops, 1, op.imm);
                    dynasm!(ops; .arch aarch64; cmp w0, w1);
                    if kind == OpKind::Slti {
                        dynasm!(ops; .arch aarch64; cset w0, lt);
                    } else {
                        dynasm!(ops; .arch aarch64; cset w0, lo);
                    }
                    emit_store_reg(ops, op.rt, 0);
                }
                emit_commit_delay(ops, in_reg, op.rt);
            }
            OpKind::Lui => {
                if op.rt != 0 {
                    emit_mov_w(ops, 0, op.imm);
                    emit_store_reg(ops, op.rt, 0);
                }
                emit_commit_delay(ops, in_reg, op.rt);
            }

            OpKind::Lb | OpKind::Lbu | OpKind::Lh | OpKind::Lhu | OpKind::Lw => {
                let (size, signed, bios_extra) = match kind {
                    OpKind::Lb => (1u8, true, 1u32),
                    OpKind::Lbu => (1, false, 1),
                    OpKind::Lh => (2, true, 7),
                    OpKind::Lhu => (2, false, 7),
                    _ => (4, false, 19),
                };
                let bail = make_bail(ops, &mut bailouts);
                emit_load_reg(ops, 0, op.rs);
                emit_mov_w(ops, 1, op.imm);
                dynasm!(ops; .arch aarch64; add w0, w0, w1);
                if size >= 2 {
                    emit_mov_w(ops, 1, u32::from(size - 1));
                    dynasm!(ops; .arch aarch64; tst w0, w1; b.ne =>bail);
                }
                dynasm!(ops
                    ; .arch aarch64
                    ; lsr w1, w0, #16
                    ; ldr x2, [x21, x1, lsl #3]
                    ; cbz x2, =>bail
                );
                emit_mov_w(ops, 1, 0x1000_0000);
                dynasm!(ops; .arch aarch64; tst w0, w1; b.eq >ram_ld);
                emit_mov_w(ops, 9, bios_extra);
                emit_mov_w(ops, 10, meta.worst_fast_cycles);
                dynasm!(ops
                    ; .arch aarch64
                    ; ldr x11, [x20, OFF_CTX_SAFE_REM]
                    ; sub x11, x11, x9
                    ; cmp x11, x10
                    ; b.lt =>bail
                );
                emit_add_cycles_reg(ops, 9);
                dynasm!(ops; .arch aarch64; ram_ld:);
                emit_mov_w(ops, 1, 0xFFFF);
                dynasm!(ops; .arch aarch64; and w1, w0, w1);
                match (size, signed) {
                    (1, true) => dynasm!(ops; .arch aarch64; ldrsb w3, [x2, x1]),
                    (1, false) => dynasm!(ops; .arch aarch64; ldrb w3, [x2, x1]),
                    (2, true) => dynasm!(ops; .arch aarch64; ldrsh w3, [x2, x1]),
                    (2, false) => dynasm!(ops; .arch aarch64; ldrh w3, [x2, x1]),
                    _ => dynasm!(ops; .arch aarch64; ldr w3, [x2, x1]),
                }
                dynasm!(ops; .arch aarch64; ldr x9, [x20, OFF_CTX_OPEN_BUS]);
                match size {
                    1 => {
                        emit_mov_w(ops, 1, 3);
                        dynasm!(ops; .arch aarch64; and w1, w0, w1; strb w3, [x9, x1]);
                    }
                    2 => {
                        emit_mov_w(ops, 1, 2);
                        dynasm!(ops; .arch aarch64; and w1, w0, w1; strh w3, [x9, x1]);
                    }
                    _ => dynasm!(ops; .arch aarch64; str w3, [x9]),
                }
                emit_commit_delay(ops, in_reg, op.rt);
                if op.rt != 0 {
                    dynasm!(ops; .arch aarch64; mov w24, w3);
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
                let bail = make_bail(ops, &mut bailouts);
                emit_load_reg(ops, 0, op.rs);
                emit_mov_w(ops, 1, op.imm);
                dynasm!(ops; .arch aarch64; add w0, w0, w1);
                if size >= 2 {
                    emit_mov_w(ops, 1, u32::from(size - 1));
                    dynasm!(ops; .arch aarch64; tst w0, w1; b.ne =>bail);
                }
                dynasm!(ops
                    ; .arch aarch64
                    ; lsr w1, w0, #16
                    ; ldr x2, [x22, x1, lsl #3]
                    ; cbz x2, =>bail
                );
                emit_mov_w(ops, 1, 0xFFFF);
                dynasm!(ops; .arch aarch64; and w1, w0, w1);
                emit_load_reg(ops, 3, op.rt);
                match size {
                    1 => dynasm!(ops; .arch aarch64; strb w3, [x2, x1]),
                    2 => dynasm!(ops; .arch aarch64; strh w3, [x2, x1]),
                    _ => dynasm!(ops; .arch aarch64; str w3, [x2, x1]),
                }
                // Invalidate matching I-Cache tag line
                dynasm!(ops; .arch aarch64; lsr w1, w0, #4);
                emit_mov_w(ops, 2, 0xFF);
                dynasm!(ops
                    ; .arch aarch64
                    ; and w1, w1, w2
                    ; ldr x9, [x20, OFF_CTX_ICACHE_TAGS]
                    ; ldr w2, [x9, x1, lsl #2]
                    ; eor w2, w2, w0
                );
                emit_mov_w(ops, 3, 0x001F_F000);
                dynasm!(ops
                    ; .arch aarch64
                    ; tst w2, w3
                    ; b.ne >skip_ic
                    ; str wzr, [x9, x1, lsl #2]
                    ; skip_ic:
                );
                emit_commit_delay(ops, in_reg, 0);
                let after_lbl = ops.new_lbl();
                after_stores.push(ColdAfterStore {
                    label: after_lbl,
                    next_pc: cur_pc.wrapping_add(4),
                    insn_count: (i + 1) as u32,
                    static_cycles: (static_cycles + fetch_c + 1) as u32,
                    is_end_of_block: i + 1 == len,
                    ends_with_branch: meta.ends_with_branch,
                });
                dynasm!(ops; .arch aarch64; lsr w1, w0, #6);
                emit_mov_w(ops, 2, 0x7FFF);
                dynasm!(ops
                    ; .arch aarch64
                    ; and w1, w1, w2
                    ; lsr w2, w1, #6
                    ; ldr x9, [x20, OFF_CTX_CODE_BITMAP]
                    ; ldr x10, [x9, x2, lsl #3]
                    ; movz x11, #1
                    ; and w3, w1, #63
                    ; lsl x11, x11, x3
                    ; tst x10, x11
                    ; b.ne =>after_lbl
                );
                extra_static = 1;
            }

            OpKind::J | OpKind::Jal => {
                if kind == OpKind::Jal {
                    emit_mov_w(ops, 0, cur_pc.wrapping_add(8));
                    emit_store_reg(ops, 31, 0);
                }
                emit_mov_w(ops, 0, op.imm);
                emit_mov_w(ops, 1, 1);
                dynasm!(ops
                    ; .arch aarch64
                    ; str w0, [x20, OFF_CTX_BR_TARGET]
                    ; str w1, [x20, OFF_CTX_BR_TAKEN]
                );
                branch_info = Some((kind, op.imm));
                emit_commit_delay(ops, in_reg, if kind == OpKind::Jal { 31 } else { 0 });
            }
            OpKind::Jr | OpKind::Jalr => {
                emit_load_reg(ops, 0, op.rs);
                if kind == OpKind::Jalr {
                    emit_mov_w(ops, 1, cur_pc.wrapping_add(8));
                    emit_store_reg(ops, op.rd, 1);
                }
                emit_mov_w(ops, 1, 1);
                dynasm!(ops
                    ; .arch aarch64
                    ; str w0, [x20, OFF_CTX_BR_TARGET]
                    ; str w1, [x20, OFF_CTX_BR_TAKEN]
                );
                branch_info = Some((kind, 0));
                emit_commit_delay(ops, in_reg, if kind == OpKind::Jalr { op.rd } else { 0 });
            }
            OpKind::Beq | OpKind::Bne | OpKind::Blez | OpKind::Bgtz | OpKind::Bcondz => {
                emit_load_reg(ops, 0, op.rs);
                let mut linked = 0u8;
                match kind {
                    OpKind::Beq | OpKind::Bne => {
                        emit_load_reg(ops, 1, op.rt);
                        dynasm!(ops; .arch aarch64; cmp w0, w1);
                        if kind == OpKind::Beq {
                            dynasm!(ops; .arch aarch64; cset w2, eq);
                        } else {
                            dynasm!(ops; .arch aarch64; cset w2, ne);
                        }
                    }
                    OpKind::Blez => dynasm!(ops; .arch aarch64; cmp w0, #0; cset w2, le),
                    OpKind::Bgtz => dynasm!(ops; .arch aarch64; cmp w0, #0; cset w2, gt),
                    OpKind::Bcondz => {
                        if (op.rt & 0x1E) == 0x10 {
                            emit_mov_w(ops, 1, cur_pc.wrapping_add(8));
                            emit_store_reg(ops, 31, 1);
                            linked = 31;
                        }
                        dynasm!(ops; .arch aarch64; cmp w0, #0);
                        if (op.rt & 1) != 0 {
                            dynasm!(ops; .arch aarch64; cset w2, ge);
                        } else {
                            dynasm!(ops; .arch aarch64; cset w2, lt);
                        }
                    }
                    _ => unreachable!(),
                }
                emit_mov_w(ops, 0, meta.fallthrough_pc);
                emit_mov_w(ops, 1, op.imm);
                dynasm!(ops
                    ; .arch aarch64
                    ; cmp w2, #0
                    ; csel w0, w1, w0, ne
                    ; str w0, [x20, OFF_CTX_BR_TARGET]
                    ; str w2, [x20, OFF_CTX_BR_TAKEN]
                );
                branch_info = Some((kind, op.imm));
                emit_commit_delay(ops, in_reg, linked);
            }

            OpKind::Mfc2 | OpKind::Cfc2 => {
                let fn_off = if kind == OpKind::Mfc2 {
                    OFF_CTX_GTE_RD
                } else {
                    OFF_CTX_GTE_RC
                };
                emit_commit_delay(ops, in_reg, op.rt);
                emit_gte_stall(ops, static_cycles, fetch_c);
                emit_mov_w(ops, 1, u32::from(op.rd));
                dynasm!(ops
                    ; .arch aarch64
                    ; mov x0, x19
                    ; ldr x9, [x20, fn_off]
                    ; blr x9
                );
                if op.rt != 0 {
                    dynasm!(ops; .arch aarch64; mov w24, w0);
                    pending_load_reg = op.rt;
                }
            }
            OpKind::Mtc2 | OpKind::Ctc2 => {
                let fn_off = if kind == OpKind::Mtc2 {
                    OFF_CTX_GTE_WD
                } else {
                    OFF_CTX_GTE_WC
                };
                emit_load_reg(ops, 2, op.rt);
                dynasm!(ops; .arch aarch64; str w2, [x20, OFF_CTX_TMP]);
                emit_commit_delay(ops, in_reg, 0);
                emit_gte_stall(ops, static_cycles, fetch_c);
                emit_mov_w(ops, 1, u32::from(op.rd));
                dynasm!(ops
                    ; .arch aarch64
                    ; mov x0, x19
                    ; ldr w2, [x20, OFF_CTX_TMP]
                    ; ldr x9, [x20, fn_off]
                    ; blr x9
                );
            }
            OpKind::GteCmd => {
                emit_commit_delay(ops, in_reg, 0);
                emit_gte_stall(ops, static_cycles, fetch_c);
                emit_mov_w(ops, 1, op.imm);
                dynasm!(ops
                    ; .arch aarch64
                    ; mov x0, x19
                    ; ldr x9, [x20, OFF_CTX_GTE_EXEC]
                    ; blr x9
                );
                emit_mov_w(ops, 1, (static_cycles + fetch_c - 1) as u32);
                dynasm!(ops
                    ; .arch aarch64
                    ; ldr x9, [x19, OFF_CPU_CYCLE_COUNT]
                    ; add x9, x9, x1
                    ; add x9, x9, x0
                    ; str x9, [x19, OFF_CPU_GTE_BUSY]
                );
            }
            OpKind::Lwc2 => {
                let bail = make_bail(ops, &mut bailouts);
                emit_load_reg(ops, 0, op.rs);
                emit_mov_w(ops, 1, op.imm);
                dynasm!(ops
                    ; .arch aarch64
                    ; add w0, w0, w1
                    ; tst w0, #3
                    ; b.ne =>bail
                    ; lsr w1, w0, #16
                    ; ldr x2, [x21, x1, lsl #3]
                    ; cbz x2, =>bail
                );
                emit_mov_w(ops, 1, 0x1000_0000);
                dynasm!(ops; .arch aarch64; tst w0, w1; b.eq >lwc2_ok);
                emit_mov_w(ops, 9, 19);
                emit_mov_w(ops, 10, meta.worst_fast_cycles);
                dynasm!(ops
                    ; .arch aarch64
                    ; ldr x11, [x20, OFF_CTX_SAFE_REM]
                    ; sub x11, x11, x9
                    ; cmp x11, x10
                    ; b.lt =>bail
                    ; lwc2_ok:
                );
                emit_mov_w(ops, 1, 0xFFFF);
                dynasm!(ops
                    ; .arch aarch64
                    ; and w1, w0, w1
                    ; ldr w3, [x2, x1]
                    ; ldr x9, [x20, OFF_CTX_OPEN_BUS]
                    ; str w3, [x9]
                    ; str w0, [x20, OFF_CTX_TMP]
                    ; str x3, [x20, OFF_CTX_PTR]
                );
                emit_commit_delay(ops, in_reg, 0);
                emit_gte_stall(ops, static_cycles, fetch_c);
                emit_mov_w(ops, 1, 0x1000_0000);
                dynasm!(ops
                    ; .arch aarch64
                    ; ldr w0, [x20, OFF_CTX_TMP]
                    ; tst w0, w1
                    ; b.eq >lwc2_nc
                );
                emit_mov_w(ops, 9, 19);
                emit_add_cycles_reg(ops, 9);
                dynasm!(ops; .arch aarch64; lwc2_nc:);
                emit_mov_w(ops, 1, u32::from(op.rt));
                dynasm!(ops
                    ; .arch aarch64
                    ; mov x0, x19
                    ; ldr w2, [x20, OFF_CTX_PTR]
                    ; ldr x9, [x20, OFF_CTX_GTE_WD]
                    ; blr x9
                );
                extra_static = 5;
            }
            OpKind::Swc2 => {
                let bail = make_bail(ops, &mut bailouts);
                emit_load_reg(ops, 0, op.rs);
                emit_mov_w(ops, 1, op.imm);
                dynasm!(ops
                    ; .arch aarch64
                    ; add w0, w0, w1
                    ; tst w0, #3
                    ; b.ne =>bail
                    ; lsr w1, w0, #16
                    ; ldr x2, [x22, x1, lsl #3]
                    ; cbz x2, =>bail
                );
                emit_mov_w(ops, 1, 0xFFFF);
                dynasm!(ops
                    ; .arch aarch64
                    ; and w1, w0, w1
                    ; add x2, x2, x1
                    ; str w0, [x20, OFF_CTX_TMP]
                    ; str x2, [x20, OFF_CTX_PTR]
                );
                emit_commit_delay(ops, in_reg, 0);
                emit_gte_stall(ops, static_cycles, fetch_c);
                emit_mov_w(ops, 1, u32::from(op.rt));
                dynasm!(ops
                    ; .arch aarch64
                    ; mov x0, x19
                    ; ldr x9, [x20, OFF_CTX_GTE_RD]
                    ; blr x9
                    ; ldr x2, [x20, OFF_CTX_PTR]
                    ; str w0, [x2]
                    ; ldr w0, [x20, OFF_CTX_TMP]
                    ; lsr w1, w0, #4
                );
                emit_mov_w(ops, 2, 0xFF);
                dynasm!(ops
                    ; .arch aarch64
                    ; and w1, w1, w2
                    ; ldr x9, [x20, OFF_CTX_ICACHE_TAGS]
                    ; ldr w2, [x9, x1, lsl #2]
                    ; eor w2, w2, w0
                );
                emit_mov_w(ops, 3, 0x001F_F000);
                dynasm!(ops
                    ; .arch aarch64
                    ; tst w2, w3
                    ; b.ne >skip_ic2
                    ; str wzr, [x9, x1, lsl #2]
                    ; skip_ic2:
                );
                let after_lbl = ops.new_lbl();
                after_stores.push(ColdAfterStore {
                    label: after_lbl,
                    next_pc: cur_pc.wrapping_add(4),
                    insn_count: (i + 1) as u32,
                    static_cycles: (static_cycles + fetch_c + 1) as u32,
                    is_end_of_block: i + 1 == len,
                    ends_with_branch: meta.ends_with_branch,
                });
                dynasm!(ops; .arch aarch64; lsr w1, w0, #6);
                emit_mov_w(ops, 2, 0x7FFF);
                dynasm!(ops
                    ; .arch aarch64
                    ; and w1, w1, w2
                    ; lsr w2, w1, #6
                    ; ldr x9, [x20, OFF_CTX_CODE_BITMAP]
                    ; ldr x10, [x9, x2, lsl #3]
                    ; movz x11, #1
                    ; and w3, w1, #63
                    ; lsl x11, x11, x3
                    ; tst x10, x11
                    ; b.ne =>after_lbl
                );
                extra_static = 1;
            }
            OpKind::Unsupported => unreachable!("decode_basic_block filters Unsupported"),
        }

        static_cycles += fetch_c + extra_static;
    }

    // Normal epilogue
    emit_mov_w(ops, 0, meta.fallthrough_pc.wrapping_sub(4));
    emit_mov_w(ops, 1, last_opcode);
    dynasm!(ops
        ; .arch aarch64
        ; str w0, [x19, OFF_CPU_CURRENT_PC]
        ; str w1, [x19, OFF_CPU_LAST_OP]
        ; strb wzr, [x19, OFF_CPU_NEXT_IS_BR]
        ; strb wzr, [x19, OFF_CPU_NEXT_BR_TAKEN]
        ; strb wzr, [x19, OFF_CPU_INFLIGHT_REG]
    );
    emit_mov_w(ops, 9, static_cycles as u32);
    emit_add_cycles_reg(ops, 9);
    emit_mov_w(ops, 9, len as u32);
    dynasm!(ops
        ; .arch aarch64
        ; ldr x10, [x20, OFF_CTX_EXEC_INSNS]
        ; add x10, x10, x9
        ; str x10, [x20, OFF_CTX_EXEC_INSNS]
    );
    if pending_load_reg != 0 {
        emit_mov_w(ops, 0, u32::from(pending_load_reg));
        dynasm!(ops
            ; .arch aarch64
            ; strb w0, [x19, OFF_CPU_QLOAD_REG]
            ; str w24, [x19, OFF_CPU_QLOAD_VAL]
        );
    } else {
        dynasm!(ops; .arch aarch64; strb wzr, [x19, OFF_CPU_QLOAD_REG]);
    }

    let mut links = Vec::new();
    let mut emit_const_chain = |ops: &mut A, target_pc: u32| {
        emit_mov_w(ops, 0, target_pc);
        emit_mov_w(ops, 1, target_pc.wrapping_add(4));
        dynasm!(ops
            ; .arch aarch64
            ; str w0, [x19, OFF_CPU_PC]
            ; str w1, [x19, OFF_CPU_NEXT_PC]
        );
        if pending_load_reg != 0 || is_hook_pc(target_pc) {
            dynasm!(ops; .arch aarch64; b =>exit_label);
        } else if target_pc == meta.start_vaddr {
            emit_mov_w(ops, 1, meta.worst_fast_cycles);
            dynasm!(ops
                ; .arch aarch64
                ; ldr w0, [x20, OFF_CTX_ALLOW_CHAIN]
                ; cbz w0, =>exit_label
                ; cmp x23, #0
                ; b.le =>exit_label
                ; ldr x0, [x20, OFF_CTX_SAFE_REM]
                ; cmp x0, x1
                ; b.lt =>exit_label
                ; b =>body_label
            );
        } else {
            let lid = next_link_base + (links.len() as u32);
            links.push(EmittedLink {
                link_id: lid,
                target_pc,
            });
            emit_mov_w(ops, 1, lid * 4);
            dynasm!(ops
                ; .arch aarch64
                ; ldr w0, [x20, OFF_CTX_ALLOW_CHAIN]
                ; cbz w0, =>exit_label
                ; cmp x23, #0
                ; b.le =>exit_label
                ; ldr x9, [x20, OFF_CTX_LINKS]
                ; ldr w0, [x9, x1]
                ; ldr x10, [x20, OFF_CTX_CODE_BASE]
                ; add x10, x10, x0
                ; br x10
            );
        }
    };

    match branch_info {
        None => emit_const_chain(ops, meta.fallthrough_pc),
        Some((OpKind::J | OpKind::Jal, tgt)) => emit_const_chain(ops, tgt),
        Some((OpKind::Jr | OpKind::Jalr, _)) => {
            dynasm!(ops
                ; .arch aarch64
                ; ldr w0, [x20, OFF_CTX_BR_TARGET]
                ; str w0, [x19, OFF_CPU_PC]
                ; add w0, w0, #4
                ; str w0, [x19, OFF_CPU_NEXT_PC]
            );
            if pending_load_reg != 0 {
                dynasm!(ops; .arch aarch64; b =>exit_label);
            } else {
                dynasm!(ops; .arch aarch64; b =>dispatch_label);
            }
        }
        Some((_, tgt)) => {
            dynasm!(ops
                ; .arch aarch64
                ; ldr w0, [x20, OFF_CTX_BR_TAKEN]
                ; cbz w0, >nt
            );
            emit_const_chain(ops, tgt);
            dynasm!(ops; .arch aarch64; nt:);
            emit_const_chain(ops, meta.fallthrough_pc);
        }
    }

    for st in after_stores {
        dynasm!(ops
            ; .arch aarch64
            ; =>st.label
            ; mov w1, w0
            ; ldr x0, [x20, OFF_CTX_BUS]
            ; ldr x9, [x20, OFF_CTX_MARK_DIRTY]
            ; blr x9
            ; strb wzr, [x19, OFF_CPU_INFLIGHT_REG]
            ; strb wzr, [x19, OFF_CPU_QLOAD_REG]
            ; strb wzr, [x19, OFF_CPU_NEXT_IS_BR]
            ; strb wzr, [x19, OFF_CPU_NEXT_BR_TAKEN]
        );
        emit_mov_w(ops, 9, st.static_cycles);
        emit_add_cycles_reg(ops, 9);
        emit_mov_w(ops, 9, st.insn_count);
        dynasm!(ops
            ; .arch aarch64
            ; ldr x10, [x20, OFF_CTX_EXEC_INSNS]
            ; add x10, x10, x9
            ; str x10, [x20, OFF_CTX_EXEC_INSNS]
        );
        if st.is_end_of_block && st.ends_with_branch {
            dynasm!(ops
                ; .arch aarch64
                ; ldr w0, [x20, OFF_CTX_BR_TARGET]
                ; str w0, [x19, OFF_CPU_PC]
                ; add w0, w0, #4
                ; str w0, [x19, OFF_CPU_NEXT_PC]
                ; b =>exit_label
            );
        } else {
            emit_mov_w(ops, 0, st.next_pc);
            emit_mov_w(ops, 1, st.next_pc.wrapping_add(4));
            dynasm!(ops
                ; .arch aarch64
                ; str w0, [x19, OFF_CPU_PC]
                ; str w1, [x19, OFF_CPU_NEXT_PC]
                ; b =>exit_label
            );
        }
    }

    for b in bailouts {
        dynasm!(ops; .arch aarch64; =>b.label);
        if b.in_reg != 0 {
            emit_mov_w(ops, 0, u32::from(b.in_reg));
            dynasm!(ops
                ; .arch aarch64
                ; strb w0, [x19, OFF_CPU_QLOAD_REG]
                ; str w24, [x19, OFF_CPU_QLOAD_VAL]
            );
        } else {
            dynasm!(ops; .arch aarch64; strb wzr, [x19, OFF_CPU_QLOAD_REG]);
        }
        emit_mov_w(ops, 0, b.pc);
        dynasm!(ops
            ; .arch aarch64
            ; strb wzr, [x19, OFF_CPU_INFLIGHT_REG]
            ; str w0, [x19, OFF_CPU_PC]
        );
        if b.is_ds {
            dynasm!(ops
                ; .arch aarch64
                ; ldr w0, [x20, OFF_CTX_BR_TARGET]
                ; str w0, [x19, OFF_CPU_NEXT_PC]
                ; movz w1, #1
                ; strb w1, [x19, OFF_CPU_NEXT_IS_BR]
                ; ldrb w1, [x20, OFF_CTX_BR_TAKEN]
                ; strb w1, [x19, OFF_CPU_NEXT_BR_TAKEN]
            );
        } else {
            emit_mov_w(ops, 0, b.pc.wrapping_add(4));
            dynasm!(ops
                ; .arch aarch64
                ; str w0, [x19, OFF_CPU_NEXT_PC]
                ; strb wzr, [x19, OFF_CPU_NEXT_IS_BR]
                ; strb wzr, [x19, OFF_CPU_NEXT_BR_TAKEN]
            );
        }
        if b.static_cycles != 0 {
            emit_mov_w(ops, 9, b.static_cycles);
            emit_add_cycles_reg(ops, 9);
        }
        if b.insn_idx != 0 {
            emit_mov_w(ops, 9, b.insn_idx);
            dynasm!(ops
                ; .arch aarch64
                ; ldr x10, [x20, OFF_CTX_EXEC_INSNS]
                ; add x10, x10, x9
                ; str x10, [x20, OFF_CTX_EXEC_INSNS]
            );
        }
        dynasm!(ops; .arch aarch64; b =>exit_label);
    }

    CompiledBlock {
        chain_offset,
        links,
    }
}

/// Cross-architecture AArch64 assembly helper used by unit tests on non-AArch64 hosts.
#[cfg(test)]
pub(crate) fn assemble_block_bytes(
    meta: &BlockMeta,
    block_ops: &[DecodedOp],
    last_opcode: u32,
) -> Vec<u8> {
    let mut asm = dynasmrt::VecAssembler::<Aarch64Relocation>::new(0);
    let exit_label = asm.new_dynamic_label();
    let dispatch_label = asm.new_dynamic_label();
    emit_trampoline(&mut asm, exit_label);
    emit_dispatch_stub(&mut asm, dispatch_label, exit_label);
    let _ = emit_block_generic(
        &mut asm,
        exit_label,
        dispatch_label,
        meta,
        block_ops,
        last_opcode,
        0,
    );
    asm.finalize().expect("valid AArch64 assembly")
}

/// Executable AArch64 JIT backend used natively on `aarch64` targets.
#[cfg(target_arch = "aarch64")]
pub(crate) struct Aa64Backend {
    asm: Assembler,
    reader: Executor,
    trampoline_off: u32,
    dispatch_off: u32,
    exit_label: DynamicLabel,
    dispatch_label: DynamicLabel,
}

#[cfg(target_arch = "aarch64")]
impl Aa64Backend {
    pub(crate) fn new() -> io::Result<Self> {
        let mut asm = Assembler::new_with_capacity(super::CODE_CACHE_INITIAL_BYTES)?;
        let exit_label = asm.new_dynamic_label();
        let dispatch_label = asm.new_dynamic_label();
        let trampoline_off = asm.offset().0 as u32;
        emit_trampoline(&mut asm, exit_label);
        let dispatch_off = asm.offset().0 as u32;
        emit_dispatch_stub(&mut asm, dispatch_label, exit_label);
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

    pub(crate) fn compile_block(
        &mut self,
        meta: &BlockMeta,
        block_ops: &[DecodedOp],
        last_opcode: u32,
        next_link_base: u32,
    ) -> Option<CompiledBlock> {
        let compiled = emit_block_generic(
            &mut self.asm,
            self.exit_label,
            self.dispatch_label,
            meta,
            block_ops,
            last_opcode,
            next_link_base,
        );
        self.asm.commit().ok()?;
        Some(compiled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{Bus, NullGpu};
    use crate::cpu::cached::{MAX_BLOCK_INSNS, decode_basic_block};

    #[test]
    fn aa64_emits_valid_aligned_code_for_alu_mem_and_branch_block() {
        let mut bus = Bus::new(NullGpu::new());
        let words: [u32; 8] = [
            0x3C08_8002, // lui $t0, 0x8002
            0x2409_0010, // addiu $t1, $zero, 16
            0xAD09_0000, // sw $t1, 0($t0)
            0x8D0A_0000, // lw $t2, 0($t0)
            0x2529_FFFF, // addiu $t1, $t1, -1 (delay slot)
            0x0149_4821, // addu $t1, $t2, $t1
            0x1520_FFFD, // bne $t1, $zero, loop
            0x0000_0000, // nop
        ];
        for (i, &w) in words.iter().enumerate() {
            bus.write32(0x8001_0000 + (i as u32) * 4, w).unwrap();
        }
        let mut cpu = Cpu::new_reset();
        cpu.cop0.sr = 1 << 30;
        let mut ops = [DecodedOp::default(); MAX_BLOCK_INSNS];
        let (meta, last) = decode_basic_block(&cpu, &bus, 0x8001_0000, true, &mut ops).unwrap();
        let bytes = assemble_block_bytes(&meta, &ops[..meta.op_count as usize], last);
        assert!(bytes.len() > 200);
        assert_eq!(
            bytes.len() % 4,
            0,
            "AArch64 instructions are 32-bit aligned"
        );
    }
}
