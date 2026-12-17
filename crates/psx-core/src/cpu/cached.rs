//! Tier-2: 100% Safe Pre-Decoded Block-Cached MIPS R3000A Interpreter (`no_std + alloc`).
//!
//! Decodes basic blocks (up to `MAX_BLOCK_INSNS = 64`, ending cleanly one instruction past the
//! first branch/jump to include its delay slot, strictly within a single 4 KB page) into a
//! bounded 4 MB flat arena of 8-byte `DecodedOp` entries. Uses per-page 4 KB generation counters
//! (`512` RAM pages) so stores and DMA writes invalidate only the touched page.

use super::{Cpu, PendingLoad};
use crate::bus::{Bus, CODE_PAGE_SHIFT, GpuBackend, RAM_BYTES, Segment, decode_virtual_addr};
use crate::exe::BIOS_SHELL_ENTRY_PC;
use alloc::vec;
use alloc::vec::Vec;

/// Maximum instructions compiled into a single basic block (including branch delay slot).
pub const MAX_BLOCK_INSNS: usize = 64;
/// Maximum flat arena size in bytes (`4 MB`).
pub const MAX_ARENA_BYTES: usize = 4 * 1024 * 1024;
/// Maximum 8-byte `DecodedOp` slots in the flat arena (`524,288` ops = `4 MB`).
pub const MAX_ARENA_OPS: usize = MAX_ARENA_BYTES / core::mem::size_of::<DecodedOp>();
/// Maximum cached block headers before resetting the arena.
pub const MAX_BLOCKS: usize = 65_536;
/// Direct-mapped lookup table entries (power of two).
const LOOKUP_SIZE: usize = 65_536;
const LOOKUP_MASK: usize = LOOKUP_SIZE - 1;
/// Sentinel `page_idx` identifying a read-only BIOS ROM block (never invalidated by RAM writes).
pub(crate) const BIOS_PAGE_IDX: u16 = u16::MAX;
/// Sentinel `lookup` index for an empty slot.
const EMPTY_SLOT: u32 = u32::MAX;

/// Compact pre-decoded opcode discriminant shared by Tier-2 and Tier-3 block decoding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum OpKind {
    Nop = 0,
    Sll = 1,
    Srl = 2,
    Sra = 3,
    Sllv = 4,
    Srlv = 5,
    Srav = 6,
    Mfhi = 7,
    Mthi = 8,
    Mflo = 9,
    Mtlo = 10,
    Mult = 11,
    Multu = 12,
    Div = 13,
    Divu = 14,
    Add = 15,
    Addu = 16,
    Sub = 17,
    Subu = 18,
    And = 19,
    Or = 20,
    Xor = 21,
    Nor = 22,
    Slt = 23,
    Sltu = 24,
    Addi = 25,
    Addiu = 26,
    Slti = 27,
    Sltiu = 28,
    Andi = 29,
    Ori = 30,
    Xori = 31,
    Lui = 32,
    // Memory loads
    Lb = 33,
    Lh = 34,
    Lw = 35,
    Lbu = 36,
    Lhu = 37,
    // Memory stores
    Sb = 38,
    Sh = 39,
    Sw = 40,
    // Branches & jumps (always second-to-last op in a block, followed by delay slot)
    J = 41,
    Jal = 42,
    Jr = 43,
    Jalr = 44,
    Beq = 45,
    Bne = 46,
    Blez = 47,
    Bgtz = 48,
    Bcondz = 49,
    // COP2 / GTE inline helpers (only executed when CU2 is verified enabled on block entry)
    Mfc2 = 50,
    Cfc2 = 51,
    Mtc2 = 52,
    Ctc2 = 53,
    GteCmd = 54,
    Lwc2 = 55,
    Swc2 = 56,
    // Sentinel for instructions handled exclusively by Tier-1 (COP0, SYSCALL, LWL/LWR, PGXP mem, etc.)
    Unsupported = 255,
}

impl OpKind {
    #[inline(always)]
    pub(crate) const fn is_branch(self) -> bool {
        matches!(
            self,
            Self::J
                | Self::Jal
                | Self::Jr
                | Self::Jalr
                | Self::Beq
                | Self::Bne
                | Self::Blez
                | Self::Bgtz
                | Self::Bcondz
        )
    }

    #[inline(always)]
    pub(crate) const fn is_cop2(self) -> bool {
        matches!(
            self,
            Self::Mfc2
                | Self::Cfc2
                | Self::Mtc2
                | Self::Ctc2
                | Self::GteCmd
                | Self::Lwc2
                | Self::Swc2
        )
    }

    #[inline(always)]
    pub(crate) const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Nop,
            1 => Self::Sll,
            2 => Self::Srl,
            3 => Self::Sra,
            4 => Self::Sllv,
            5 => Self::Srlv,
            6 => Self::Srav,
            7 => Self::Mfhi,
            8 => Self::Mthi,
            9 => Self::Mflo,
            10 => Self::Mtlo,
            11 => Self::Mult,
            12 => Self::Multu,
            13 => Self::Div,
            14 => Self::Divu,
            15 => Self::Add,
            16 => Self::Addu,
            17 => Self::Sub,
            18 => Self::Subu,
            19 => Self::And,
            20 => Self::Or,
            21 => Self::Xor,
            22 => Self::Nor,
            23 => Self::Slt,
            24 => Self::Sltu,
            25 => Self::Addi,
            26 => Self::Addiu,
            27 => Self::Slti,
            28 => Self::Sltiu,
            29 => Self::Andi,
            30 => Self::Ori,
            31 => Self::Xori,
            32 => Self::Lui,
            33 => Self::Lb,
            34 => Self::Lh,
            35 => Self::Lw,
            36 => Self::Lbu,
            37 => Self::Lhu,
            38 => Self::Sb,
            39 => Self::Sh,
            40 => Self::Sw,
            41 => Self::J,
            42 => Self::Jal,
            43 => Self::Jr,
            44 => Self::Jalr,
            45 => Self::Beq,
            46 => Self::Bne,
            47 => Self::Blez,
            48 => Self::Bgtz,
            49 => Self::Bcondz,
            50 => Self::Mfc2,
            51 => Self::Cfc2,
            52 => Self::Mtc2,
            53 => Self::Ctc2,
            54 => Self::GteCmd,
            55 => Self::Lwc2,
            56 => Self::Swc2,
            _ => Self::Unsupported,
        }
    }
}

/// Compact 8-byte pre-decoded R3000A instruction.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecodedOp {
    pub kind: u8,
    pub rs: u8,
    pub rt: u8,
    pub rd: u8,
    pub imm: u32,
}

const _: () = assert!(core::mem::size_of::<DecodedOp>() == 8);

/// Returns `true` for raw MIPS R3000A branch/jump encodings (regardless of `pgxp_enabled`).
#[inline(always)]
pub(crate) const fn raw_is_branch(instr: u32) -> bool {
    let op = instr >> 26;
    match op {
        0x00 => matches!(instr & 0x3F, 0x08 | 0x09),
        0x01..=0x07 => true,
        _ => false,
    }
}

/// Returns `true` for PCs where `System` intercepts BIOS TTY (`0xA0`/`0xB0`) or shell entry.
#[inline(always)]
pub(crate) const fn is_hook_pc(pc: u32) -> bool {
    let phys_masked = pc & 0x1FFF_FFEF;
    phys_masked == 0x0000_00A0 || pc == BIOS_SHELL_ENTRY_PC
}

/// Decodes one MIPS R3000A instruction at `pc` into a `DecodedOp`.
#[inline]
pub(crate) const fn decode_op(instr: u32, pc: u32, pgxp_enabled: bool) -> DecodedOp {
    if instr == 0 {
        return DecodedOp {
            kind: OpKind::Nop as u8,
            rs: 0,
            rt: 0,
            rd: 0,
            imm: 0,
        };
    }
    let op = instr >> 26;
    let rs = ((instr >> 21) & 0x1F) as u8;
    let rt = ((instr >> 16) & 0x1F) as u8;
    let rd = ((instr >> 11) & 0x1F) as u8;
    let shamt = (instr >> 6) & 0x1F;
    let imm_u = instr & 0xFFFF;
    let imm_s = (imm_u as i16) as i32 as u32;
    let delay_pc = pc.wrapping_add(4);

    let (kind, imm) = match op {
        0x00 => match instr & 0x3F {
            0x00 => (OpKind::Sll, shamt),
            0x02 => (OpKind::Srl, shamt),
            0x03 => (OpKind::Sra, shamt),
            0x04 => (OpKind::Sllv, 0),
            0x06 => (OpKind::Srlv, 0),
            0x07 => (OpKind::Srav, 0),
            0x08 => (OpKind::Jr, 0),
            0x09 => (OpKind::Jalr, 0),
            0x10 => (OpKind::Mfhi, 0),
            0x11 => (OpKind::Mthi, 0),
            0x12 => (OpKind::Mflo, 0),
            0x13 => (OpKind::Mtlo, 0),
            0x18 => (OpKind::Mult, 0),
            0x19 => (OpKind::Multu, 0),
            0x1A => (OpKind::Div, 0),
            0x1B => (OpKind::Divu, 0),
            0x20 => (OpKind::Add, 0),
            0x21 => {
                if pgxp_enabled && (rs == 0 || rt == 0) {
                    (OpKind::Unsupported, instr)
                } else {
                    (OpKind::Addu, 0)
                }
            }
            0x22 => (OpKind::Sub, 0),
            0x23 => (OpKind::Subu, 0),
            0x24 => (OpKind::And, 0),
            0x25 => {
                if pgxp_enabled && (rs == 0 || rt == 0) {
                    (OpKind::Unsupported, instr)
                } else {
                    (OpKind::Or, 0)
                }
            }
            0x26 => (OpKind::Xor, 0),
            0x27 => (OpKind::Nor, 0),
            0x2A => (OpKind::Slt, 0),
            0x2B => (OpKind::Sltu, 0),
            _ => (OpKind::Unsupported, instr),
        },
        0x01 => (OpKind::Bcondz, delay_pc.wrapping_add(imm_s << 2)),
        0x02 => (
            OpKind::J,
            (delay_pc & 0xF000_0000) | ((instr & 0x03FF_FFFF) << 2),
        ),
        0x03 => (
            OpKind::Jal,
            (delay_pc & 0xF000_0000) | ((instr & 0x03FF_FFFF) << 2),
        ),
        0x04 => (OpKind::Beq, delay_pc.wrapping_add(imm_s << 2)),
        0x05 => (OpKind::Bne, delay_pc.wrapping_add(imm_s << 2)),
        0x06 => (OpKind::Blez, delay_pc.wrapping_add(imm_s << 2)),
        0x07 => (OpKind::Bgtz, delay_pc.wrapping_add(imm_s << 2)),
        0x08 => (OpKind::Addi, imm_s),
        0x09 => (OpKind::Addiu, imm_s),
        0x0A => (OpKind::Slti, imm_s),
        0x0B => (OpKind::Sltiu, imm_s),
        0x0C => (OpKind::Andi, imm_u),
        0x0D => (OpKind::Ori, imm_u),
        0x0E => (OpKind::Xori, imm_u),
        0x0F => (OpKind::Lui, imm_u << 16),
        0x12 if !pgxp_enabled => match rs {
            0x00 => (OpKind::Mfc2, 0),
            0x02 => (OpKind::Cfc2, 0),
            0x04 => (OpKind::Mtc2, 0),
            0x06 => (OpKind::Ctc2, 0),
            0x10..=0x1F => (OpKind::GteCmd, instr),
            _ => (OpKind::Unsupported, instr),
        },
        0x20 => (OpKind::Lb, imm_s),
        0x21 => (OpKind::Lh, imm_s),
        0x23 if !pgxp_enabled => (OpKind::Lw, imm_s),
        0x24 => (OpKind::Lbu, imm_s),
        0x25 => (OpKind::Lhu, imm_s),
        0x28 => (OpKind::Sb, imm_s),
        0x29 => (OpKind::Sh, imm_s),
        0x2B if !pgxp_enabled => (OpKind::Sw, imm_s),
        0x32 if !pgxp_enabled => (OpKind::Lwc2, imm_s),
        0x3A if !pgxp_enabled => (OpKind::Swc2, imm_s),
        _ => (OpKind::Unsupported, instr),
    };

    DecodedOp {
        kind: kind as u8,
        rs,
        rt,
        rd,
        imm,
    }
}

/// Metadata describing the code region & invariants of a decoded basic block.
#[derive(Copy, Clone, Debug)]
pub(crate) struct BlockMeta {
    pub start_vaddr: u32,
    pub start_phys: u32,
    pub page_idx: u16,
    pub page_gen: u32,
    pub op_count: u8,
    pub fetch_cycles: u8,
    pub cacheable: bool,
    pub ends_with_branch: bool,
    pub has_cop2: bool,
    pub pgxp_enabled: bool,
    pub worst_fast_cycles: u32,
    pub fallthrough_pc: u32,
}

#[derive(Copy, Clone, Debug)]
struct CachedBlock {
    meta: BlockMeta,
    ops_start: u32,
    last_opcode: u32,
}

/// Checks whether `cpu`/`bus` state allows entering a cached/JIT basic block.
#[inline(always)]
pub(crate) fn can_enter_block<G: GpuBackend>(cpu: &Cpu, bus: &Bus<G>) -> bool {
    (cpu.pc & 3) == 0
        && cpu.queued_load.reg == 0
        && !cpu.next_is_branch
        && cpu.sr_irq_delay.is_none()
        && !cpu.cop0.is_user_mode()
        && !cpu.cop0.is_cache_isolated()
        && !cpu.cop0.has_breakpoints_enabled()
        && !bus.irq_pending()
        && (cpu.cop0.cause & 0x0700) == 0
        && !is_hook_pc(cpu.pc)
}

/// Classifies `start_vaddr` into `(phys, page_idx, fetch_cycles, cacheable)` if in RAM or BIOS.
#[inline]
pub(crate) fn classify_code_pc<G: GpuBackend>(
    bus: &Bus<G>,
    start_vaddr: u32,
) -> Option<(u32, u16, u8, bool)> {
    let addr = decode_virtual_addr(start_vaddr);
    if addr.segment == Segment::Kseg2 {
        return None;
    }
    if addr.segment == Segment::Kuseg && addr.phys >= 0x2000_0000 {
        return None;
    }
    let cacheable = Cpu::is_addr_cacheable(bus, start_vaddr);
    if addr.phys < bus.active_ram_window() {
        let page = (((addr.phys as usize) & (RAM_BYTES - 1)) >> CODE_PAGE_SHIFT) as u16;
        let fetch = if cacheable { 1 } else { 5 };
        Some((addr.phys, page, fetch, cacheable))
    } else if (0x1FC0_0000..=0x1FC7_FFFF).contains(&addr.phys) {
        let fetch = if cacheable { 1 } else { 24 };
        Some((addr.phys, BIOS_PAGE_IDX, fetch, cacheable))
    } else {
        None
    }
}

/// Decodes a basic block starting at `start_vaddr` into `out_ops[..count]`.
/// Returns `None` if the very first instruction cannot be compiled into a block.
pub(crate) fn decode_basic_block<G: GpuBackend>(
    cpu: &Cpu,
    bus: &Bus<G>,
    start_vaddr: u32,
    allow_cop2: bool,
    out_ops: &mut [DecodedOp; MAX_BLOCK_INSNS],
) -> Option<(BlockMeta, u32)> {
    let (start_phys, page_idx, fetch_cycles, cacheable) = classify_code_pc(bus, start_vaddr)?;
    let pgxp_enabled = bus.pgxp.is_enabled();
    let start_page = start_vaddr >> CODE_PAGE_SHIFT;

    let mut count = 0usize;
    let mut ends_with_branch = false;
    let mut has_cop2 = false;
    let mut worst_fast = 0u32;
    let mut last_opcode = 0u32;

    while count < MAX_BLOCK_INSNS {
        let cur_pc = start_vaddr.wrapping_add((count as u32) * 4);
        if (cur_pc >> CODE_PAGE_SHIFT) != start_page || is_hook_pc(cur_pc) {
            break;
        }
        let Some(word) = cpu.peek_code_word(bus, cur_pc, cacheable) else {
            break;
        };
        let op = decode_op(word, cur_pc, pgxp_enabled);
        let kind = OpKind::from_u8(op.kind);
        if kind == OpKind::Unsupported || (kind.is_cop2() && !allow_cop2) {
            break;
        }

        if kind.is_branch() {
            // A branch must include its delay slot inside the same block & same 4 KB page
            if count + 2 > MAX_BLOCK_INSNS {
                break;
            }
            let ds_pc = cur_pc.wrapping_add(4);
            if (ds_pc >> CODE_PAGE_SHIFT) != start_page || is_hook_pc(ds_pc) {
                break;
            }
            let Some(ds_word) = cpu.peek_code_word(bus, ds_pc, cacheable) else {
                break;
            };
            // Never compile a branch-in-delay-slot or unsupported delay slot
            if raw_is_branch(ds_word) {
                break;
            }
            let ds_op = decode_op(ds_word, ds_pc, pgxp_enabled);
            let ds_kind = OpKind::from_u8(ds_op.kind);
            if ds_kind == OpKind::Unsupported || (ds_kind.is_cop2() && !allow_cop2) {
                break;
            }

            out_ops[count] = op;
            out_ops[count + 1] = ds_op;
            worst_fast +=
                u32::from(fetch_cycles) + u32::from(fetch_cycles) + op_extra_cycles(ds_kind);
            if ds_kind.is_cop2() {
                has_cop2 = true;
            }
            last_opcode = ds_word;
            count += 2;
            ends_with_branch = true;
            break;
        }

        out_ops[count] = op;
        worst_fast += u32::from(fetch_cycles) + op_extra_cycles(kind);
        if kind.is_cop2() {
            has_cop2 = true;
        }
        last_opcode = word;
        count += 1;
    }

    if count == 0 {
        return None;
    }

    let page_gen = if page_idx == BIOS_PAGE_IDX {
        0
    } else {
        bus.ram_page_gen(page_idx as usize)
    };
    let meta = BlockMeta {
        start_vaddr,
        start_phys,
        page_idx,
        page_gen,
        op_count: count as u8,
        fetch_cycles,
        cacheable,
        ends_with_branch,
        has_cop2,
        pgxp_enabled,
        worst_fast_cycles: worst_fast,
        fallthrough_pc: start_vaddr.wrapping_add((count as u32) * 4),
    };
    Some((meta, last_opcode))
}

#[inline(always)]
const fn op_extra_cycles(kind: OpKind) -> u32 {
    match kind {
        OpKind::Lb | OpKind::Lh | OpKind::Lw | OpKind::Lbu | OpKind::Lhu => 5,
        OpKind::Sb | OpKind::Sh | OpKind::Sw => 1,
        OpKind::Mfc2 | OpKind::Cfc2 | OpKind::Mtc2 | OpKind::Ctc2 | OpKind::GteCmd => 45,
        OpKind::Lwc2 => 50,
        OpKind::Swc2 => 46,
        _ => 0,
    }
}

/// Fast-path safe RAM/BIOS/Scratchpad read result for Tier-2.
enum FastRead {
    Hit(u32, u64),
    Slow,
}

#[inline(always)]
fn fast_read<G: GpuBackend>(bus: &mut Bus<G>, vaddr: u32, size: u32) -> FastRead {
    let top3 = vaddr >> 29;
    if top3 >= 6 || (vaddr & (size - 1)) != 0 {
        return FastRead::Slow;
    }
    let phys = if top3 == 5 {
        vaddr & 0x1FFF_FFFF
    } else if top3 == 4 {
        vaddr & 0x7FFF_FFFF
    } else {
        vaddr
    };
    if phys < bus.active_ram_window() {
        let off = (phys as usize) & (RAM_BYTES - 1);
        let ram = bus.ram();
        let val = match size {
            1 => u32::from(ram[off]),
            2 => u32::from(u16::from_le_bytes([ram[off], ram[off + 1]])),
            _ => u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]]),
        };
        update_open_bus(bus, vaddr, size, val);
        FastRead::Hit(val, 5)
    } else if (0x1F80_0000..=0x1F80_03FF).contains(&phys) && top3 != 5 {
        let off = (phys & 0x3FF) as usize;
        let sp = bus.scratchpad();
        let val = match size {
            1 => u32::from(sp[off]),
            2 => u32::from(u16::from_le_bytes([sp[off], sp[off + 1]])),
            _ => u32::from_le_bytes([sp[off], sp[off + 1], sp[off + 2], sp[off + 3]]),
        };
        update_open_bus(bus, vaddr, size, val);
        FastRead::Hit(val, 1)
    } else if (0x1FC0_0000..=0x1FC7_FFFF).contains(&phys) {
        let off = (phys & 0x0007_FFFF) as usize;
        let bios = bus.bios();
        let (val, cyc) = match size {
            1 => (u32::from(bios[off]), 6),
            2 => (
                u32::from(u16::from_le_bytes([bios[off], bios[off + 1]])),
                12,
            ),
            _ => (
                u32::from_le_bytes([bios[off], bios[off + 1], bios[off + 2], bios[off + 3]]),
                24,
            ),
        };
        update_open_bus(bus, vaddr, size, val);
        FastRead::Hit(val, cyc)
    } else {
        FastRead::Slow
    }
}

#[inline(always)]
fn update_open_bus<G: GpuBackend>(bus: &mut Bus<G>, vaddr: u32, size: u32, val: u32) {
    // Wait: `Bus::set_open_bus_lane` keeps 100% safe Rust without raw pointer dereference
    bus.update_open_bus_lane(vaddr, size, val);
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum FastWrite {
    Ram(u16),
    Scratchpad,
    Slow,
}

#[inline(always)]
fn fast_write<G: GpuBackend>(
    cpu: &mut Cpu,
    bus: &mut Bus<G>,
    vaddr: u32,
    size: u32,
    val: u32,
) -> FastWrite {
    let top3 = vaddr >> 29;
    if top3 >= 6 || (vaddr & (size - 1)) != 0 {
        return FastWrite::Slow;
    }
    let phys = if top3 == 5 {
        vaddr & 0x1FFF_FFFF
    } else if top3 == 4 {
        vaddr & 0x7FFF_FFFF
    } else {
        vaddr
    };
    if phys < bus.active_ram_window() {
        let off = (phys as usize) & (RAM_BYTES - 1);
        let ram = bus.ram_mut();
        match size {
            1 => ram[off] = val as u8,
            2 => ram[off..off + 2].copy_from_slice(&(val as u16).to_le_bytes()),
            _ => ram[off..off + 4].copy_from_slice(&val.to_le_bytes()),
        }
        bus.mark_ram_addr_dirty(phys);
        if bus.pgxp.is_enabled() {
            bus.pgxp.invalidate_ram_word(phys);
        }
        cpu.notify_ram_write(vaddr);
        FastWrite::Ram((off >> CODE_PAGE_SHIFT) as u16)
    } else if (0x1F80_0000..=0x1F80_03FF).contains(&phys) && top3 != 5 {
        let off = (phys & 0x3FF) as usize;
        let sp = bus.scratchpad_mut();
        match size {
            1 => sp[off] = val as u8,
            2 => sp[off..off + 2].copy_from_slice(&(val as u16).to_le_bytes()),
            _ => sp[off..off + 4].copy_from_slice(&val.to_le_bytes()),
        }
        if bus.pgxp.is_enabled() {
            bus.pgxp.invalidate_scratchpad_word(phys);
        }
        FastWrite::Scratchpad
    } else {
        FastWrite::Slow
    }
}

/// 100% Safe Tier-2 pre-decoded basic-block cache with 4 KB page invalidation.
pub struct CachedInterpreter {
    ops: Vec<DecodedOp>,
    blocks: Vec<CachedBlock>,
    lookup: Vec<u32>,
    cached_epoch: u64,
    cached_window_gen: u32,
}

impl Default for CachedInterpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl CachedInterpreter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ops: Vec::new(),
            blocks: Vec::new(),
            lookup: Vec::new(),
            cached_epoch: 0,
            cached_window_gen: 0,
        }
    }

    fn ensure_initialized(&mut self) {
        if self.lookup.is_empty() {
            self.lookup = vec![EMPTY_SLOT; LOOKUP_SIZE];
            self.ops = Vec::with_capacity(65_536);
            self.blocks = Vec::with_capacity(8_192);
        }
    }

    pub fn clear(&mut self) {
        self.ops.clear();
        self.blocks.clear();
        if !self.lookup.is_empty() {
            self.lookup.fill(EMPTY_SLOT);
        }
    }

    #[inline(always)]
    fn slot_index(vaddr: u32) -> usize {
        (((vaddr >> 2) ^ (vaddr >> 18)) as usize) & LOOKUP_MASK
    }

    fn get_or_compile<G: GpuBackend>(&mut self, cpu: &Cpu, bus: &mut Bus<G>) -> Option<usize> {
        self.ensure_initialized();
        let epoch = bus.ram_gen_epoch();
        let win_gen = bus.ram_window_gen();
        if epoch != self.cached_epoch || win_gen != self.cached_window_gen {
            self.clear();
            self.cached_epoch = epoch;
            self.cached_window_gen = win_gen;
        }

        let pc = cpu.pc;
        let cacheable = Cpu::is_addr_cacheable(bus, pc);
        let pgxp_enabled = bus.pgxp.is_enabled();
        let slot = Self::slot_index(pc);
        let existing = self.lookup[slot];
        if existing != EMPTY_SLOT {
            let blk = &self.blocks[existing as usize];
            let m = &blk.meta;
            let page_ok =
                m.page_idx == BIOS_PAGE_IDX || bus.ram_page_gen(m.page_idx as usize) == m.page_gen;
            if m.start_vaddr == pc
                && m.cacheable == cacheable
                && m.pgxp_enabled == pgxp_enabled
                && page_ok
            {
                return Some(existing as usize);
            }
        }

        let mut scratch = [DecodedOp::default(); MAX_BLOCK_INSNS];
        let (meta, last_opcode) = decode_basic_block(cpu, bus, pc, true, &mut scratch)?;
        let count = meta.op_count as usize;
        if self.ops.len() + count > MAX_ARENA_OPS || self.blocks.len() >= MAX_BLOCKS {
            self.clear();
        }
        let ops_start = self.ops.len() as u32;
        self.ops.extend_from_slice(&scratch[..count]);
        let blk_idx = self.blocks.len();
        self.blocks.push(CachedBlock {
            meta,
            ops_start,
            last_opcode,
        });
        if meta.page_idx != BIOS_PAGE_IDX {
            bus.register_code_page(meta.page_idx as usize);
        }
        self.lookup[slot] = blk_idx as u32;
        Some(blk_idx)
    }

    /// Executes a single basic block (if eligible and within `safe_remaining` cycles), returning
    /// `Some(elapsed_cycles)` or `None` when the caller should execute one Tier-1 instruction.
    #[inline]
    pub fn try_step_block<G: GpuBackend>(
        &mut self,
        cpu: &mut Cpu,
        bus: &mut Bus<G>,
        safe_remaining: u64,
    ) -> Option<u64> {
        if !can_enter_block(cpu, bus) {
            return None;
        }
        let blk_idx = self.get_or_compile(cpu, bus)?;
        let blk = self.blocks[blk_idx];
        let m = blk.meta;

        if u64::from(m.worst_fast_cycles) > safe_remaining {
            return None;
        }
        if m.has_cop2 && !cpu.cop0.is_cop_usable(2) {
            return None;
        }
        if m.cacheable && !cpu.icache_range_valid(m.start_phys, m.op_count as usize) {
            return None;
        }

        let start = blk.ops_start as usize;
        let len = m.op_count as usize;
        let fetch_c = u64::from(m.fetch_cycles);
        let ops = &self.ops[start..start + len];
        let mut budget_slack = safe_remaining - u64::from(m.worst_fast_cycles);

        let mut total_cycles = 0u64;
        let mut delay_reg = 0u8;
        let mut delay_val = 0u32;
        let mut branch_taken = false;
        let mut branch_target = m.fallthrough_pc;
        let mut executed_insns = 0u64;

        for (i, &op) in ops.iter().enumerate() {
            let cur_pc = m.start_vaddr.wrapping_add((i as u32) * 4);
            let is_ds = m.ends_with_branch && i + 1 == len;
            let mut in_reg = delay_reg;
            let in_val = delay_val;
            delay_reg = 0;

            let kind = OpKind::from_u8(op.kind);
            let mut extra_cycles = 0u64;

            macro_rules! bail_before {
                () => {{
                    cpu.pc = cur_pc;
                    cpu.next_pc = if is_ds {
                        branch_target
                    } else {
                        cur_pc.wrapping_add(4)
                    };
                    cpu.next_is_branch = is_ds;
                    cpu.next_branch_taken = is_ds && branch_taken;
                    cpu.queued_load = PendingLoad {
                        reg: in_reg,
                        val: in_val,
                    };
                    cpu.in_flight_load = PendingLoad::default();
                    cpu.cycle_count = cpu.cycle_count.saturating_add(total_cycles);
                    cpu.retired_insns = cpu.retired_insns.wrapping_add(executed_insns);
                    cpu.regs[0] = 0;
                    return if executed_insns == 0 {
                        None
                    } else {
                        Some(total_cycles)
                    };
                }};
            }

            macro_rules! set_r {
                ($r:expr, $v:expr) => {{
                    let r = $r;
                    if in_reg == r {
                        in_reg = 0;
                    }
                    if r != 0 {
                        cpu.regs[r as usize] = $v;
                    }
                }};
            }

            macro_rules! q_load {
                ($r:expr, $v:expr) => {{
                    let r = $r;
                    if in_reg == r {
                        in_reg = 0;
                    }
                    if r != 0 {
                        delay_reg = r;
                        delay_val = $v;
                    }
                }};
            }

            let mut self_modified = false;
            match kind {
                OpKind::Nop => {}
                OpKind::Sll => set_r!(op.rd, cpu.regs[op.rt as usize] << op.imm),
                OpKind::Srl => set_r!(op.rd, cpu.regs[op.rt as usize] >> op.imm),
                OpKind::Sra => set_r!(op.rd, ((cpu.regs[op.rt as usize] as i32) >> op.imm) as u32),
                OpKind::Sllv => {
                    let s = cpu.regs[op.rs as usize] & 0x1F;
                    set_r!(op.rd, cpu.regs[op.rt as usize] << s);
                }
                OpKind::Srlv => {
                    let s = cpu.regs[op.rs as usize] & 0x1F;
                    set_r!(op.rd, cpu.regs[op.rt as usize] >> s);
                }
                OpKind::Srav => {
                    let s = cpu.regs[op.rs as usize] & 0x1F;
                    set_r!(op.rd, ((cpu.regs[op.rt as usize] as i32) >> s) as u32);
                }
                OpKind::Mfhi => set_r!(op.rd, cpu.hi),
                OpKind::Mthi => cpu.hi = cpu.regs[op.rs as usize],
                OpKind::Mflo => set_r!(op.rd, cpu.lo),
                OpKind::Mtlo => cpu.lo = cpu.regs[op.rs as usize],
                OpKind::Mult => {
                    let p = ((cpu.regs[op.rs as usize] as i32 as i64)
                        * (cpu.regs[op.rt as usize] as i32 as i64))
                        as u64;
                    cpu.lo = p as u32;
                    cpu.hi = (p >> 32) as u32;
                }
                OpKind::Multu => {
                    let p =
                        u64::from(cpu.regs[op.rs as usize]) * u64::from(cpu.regs[op.rt as usize]);
                    cpu.lo = p as u32;
                    cpu.hi = (p >> 32) as u32;
                }
                OpKind::Div => {
                    let num = cpu.regs[op.rs as usize] as i32;
                    let den = cpu.regs[op.rt as usize] as i32;
                    if den == 0 {
                        cpu.lo = if num >= 0 { 0xFFFF_FFFF } else { 1 };
                        cpu.hi = num as u32;
                    } else if num == i32::MIN && den == -1 {
                        cpu.lo = 0x8000_0000;
                        cpu.hi = 0;
                    } else {
                        cpu.lo = (num / den) as u32;
                        cpu.hi = (num % den) as u32;
                    }
                }
                OpKind::Divu => {
                    let num = cpu.regs[op.rs as usize];
                    let den = cpu.regs[op.rt as usize];
                    if let Some(q) = num.checked_div(den) {
                        cpu.lo = q;
                        cpu.hi = num % den;
                    } else {
                        cpu.lo = 0xFFFF_FFFF;
                        cpu.hi = num;
                    }
                }
                OpKind::Add => {
                    let a = cpu.regs[op.rs as usize] as i32;
                    let b = cpu.regs[op.rt as usize] as i32;
                    let Some(sum) = a.checked_add(b) else {
                        bail_before!();
                    };
                    set_r!(op.rd, sum as u32);
                }
                OpKind::Addu => {
                    set_r!(
                        op.rd,
                        cpu.regs[op.rs as usize].wrapping_add(cpu.regs[op.rt as usize])
                    );
                }
                OpKind::Sub => {
                    let a = cpu.regs[op.rs as usize] as i32;
                    let b = cpu.regs[op.rt as usize] as i32;
                    let Some(diff) = a.checked_sub(b) else {
                        bail_before!();
                    };
                    set_r!(op.rd, diff as u32);
                }
                OpKind::Subu => {
                    set_r!(
                        op.rd,
                        cpu.regs[op.rs as usize].wrapping_sub(cpu.regs[op.rt as usize])
                    );
                }
                OpKind::And => set_r!(op.rd, cpu.regs[op.rs as usize] & cpu.regs[op.rt as usize]),
                OpKind::Or => set_r!(op.rd, cpu.regs[op.rs as usize] | cpu.regs[op.rt as usize]),
                OpKind::Xor => set_r!(op.rd, cpu.regs[op.rs as usize] ^ cpu.regs[op.rt as usize]),
                OpKind::Nor => set_r!(
                    op.rd,
                    !(cpu.regs[op.rs as usize] | cpu.regs[op.rt as usize])
                ),
                OpKind::Slt => {
                    set_r!(
                        op.rd,
                        u32::from(
                            (cpu.regs[op.rs as usize] as i32) < (cpu.regs[op.rt as usize] as i32)
                        )
                    );
                }
                OpKind::Sltu => {
                    set_r!(
                        op.rd,
                        u32::from(cpu.regs[op.rs as usize] < cpu.regs[op.rt as usize])
                    );
                }
                OpKind::Addi => {
                    let a = cpu.regs[op.rs as usize] as i32;
                    let b = op.imm as i32;
                    let Some(sum) = a.checked_add(b) else {
                        bail_before!();
                    };
                    set_r!(op.rt, sum as u32);
                }
                OpKind::Addiu => set_r!(op.rt, cpu.regs[op.rs as usize].wrapping_add(op.imm)),
                OpKind::Slti => {
                    set_r!(
                        op.rt,
                        u32::from((cpu.regs[op.rs as usize] as i32) < (op.imm as i32))
                    );
                }
                OpKind::Sltiu => set_r!(op.rt, u32::from(cpu.regs[op.rs as usize] < op.imm)),
                OpKind::Andi => set_r!(op.rt, cpu.regs[op.rs as usize] & op.imm),
                OpKind::Ori => set_r!(op.rt, cpu.regs[op.rs as usize] | op.imm),
                OpKind::Xori => set_r!(op.rt, cpu.regs[op.rs as usize] ^ op.imm),
                OpKind::Lui => set_r!(op.rt, op.imm),

                OpKind::Lb | OpKind::Lbu => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let saved_ob = bus.last_open_bus();
                    match fast_read(bus, vaddr, 1) {
                        FastRead::Hit(v, c) => {
                            if let Some(extra) = c.checked_sub(5)
                                && extra > 0
                            {
                                if extra > budget_slack {
                                    bus.set_last_open_bus(saved_ob);
                                    bail_before!();
                                }
                                budget_slack -= extra;
                            }
                            let val = if kind == OpKind::Lb {
                                (v as u8 as i8) as i32 as u32
                            } else {
                                v
                            };
                            q_load!(op.rt, val);
                            extra_cycles = c;
                        }
                        FastRead::Slow => bail_before!(),
                    }
                }
                OpKind::Lh | OpKind::Lhu => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let saved_ob = bus.last_open_bus();
                    match fast_read(bus, vaddr, 2) {
                        FastRead::Hit(v, c) => {
                            if let Some(extra) = c.checked_sub(5)
                                && extra > 0
                            {
                                if extra > budget_slack {
                                    bus.set_last_open_bus(saved_ob);
                                    bail_before!();
                                }
                                budget_slack -= extra;
                            }
                            let val = if kind == OpKind::Lh {
                                (v as u16 as i16) as i32 as u32
                            } else {
                                v
                            };
                            q_load!(op.rt, val);
                            extra_cycles = c;
                        }
                        FastRead::Slow => bail_before!(),
                    }
                }
                OpKind::Lw => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let saved_ob = bus.last_open_bus();
                    match fast_read(bus, vaddr, 4) {
                        FastRead::Hit(v, c) => {
                            if let Some(extra) = c.checked_sub(5)
                                && extra > 0
                            {
                                if extra > budget_slack {
                                    bus.set_last_open_bus(saved_ob);
                                    bail_before!();
                                }
                                budget_slack -= extra;
                            }
                            q_load!(op.rt, v);
                            extra_cycles = c;
                        }
                        FastRead::Slow => bail_before!(),
                    }
                }

                OpKind::Sb => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let val = cpu.regs[op.rt as usize];
                    match fast_write(cpu, bus, vaddr, 1, val) {
                        FastWrite::Ram(pg) => {
                            self_modified = pg == m.page_idx;
                            extra_cycles = 1;
                        }
                        FastWrite::Scratchpad => extra_cycles = 1,
                        FastWrite::Slow => bail_before!(),
                    }
                }
                OpKind::Sh => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let val = cpu.regs[op.rt as usize];
                    match fast_write(cpu, bus, vaddr, 2, val) {
                        FastWrite::Ram(pg) => {
                            self_modified = pg == m.page_idx;
                            extra_cycles = 1;
                        }
                        FastWrite::Scratchpad => extra_cycles = 1,
                        FastWrite::Slow => bail_before!(),
                    }
                }
                OpKind::Sw => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let val = cpu.regs[op.rt as usize];
                    match fast_write(cpu, bus, vaddr, 4, val) {
                        FastWrite::Ram(pg) => {
                            self_modified = pg == m.page_idx;
                            extra_cycles = 1;
                        }
                        FastWrite::Scratchpad => extra_cycles = 1,
                        FastWrite::Slow => bail_before!(),
                    }
                }

                OpKind::J => {
                    branch_taken = true;
                    branch_target = op.imm;
                }
                OpKind::Jal => {
                    set_r!(31, cur_pc.wrapping_add(8));
                    branch_taken = true;
                    branch_target = op.imm;
                }
                OpKind::Jr => {
                    branch_taken = true;
                    branch_target = cpu.regs[op.rs as usize];
                }
                OpKind::Jalr => {
                    let target = cpu.regs[op.rs as usize];
                    set_r!(op.rd, cur_pc.wrapping_add(8));
                    branch_taken = true;
                    branch_target = target;
                }
                OpKind::Beq => {
                    if cpu.regs[op.rs as usize] == cpu.regs[op.rt as usize] {
                        branch_taken = true;
                        branch_target = op.imm;
                    }
                }
                OpKind::Bne => {
                    if cpu.regs[op.rs as usize] != cpu.regs[op.rt as usize] {
                        branch_taken = true;
                        branch_target = op.imm;
                    }
                }
                OpKind::Blez => {
                    if (cpu.regs[op.rs as usize] as i32) <= 0 {
                        branch_taken = true;
                        branch_target = op.imm;
                    }
                }
                OpKind::Bgtz => {
                    if (cpu.regs[op.rs as usize] as i32) > 0 {
                        branch_taken = true;
                        branch_target = op.imm;
                    }
                }
                OpKind::Bcondz => {
                    let src = cpu.regs[op.rs as usize] as i32;
                    let is_bgez = (op.rt & 1) != 0;
                    let do_link = (op.rt & 0x1E) == 0x10;
                    if do_link {
                        set_r!(31, cur_pc.wrapping_add(8));
                    }
                    if if is_bgez { src >= 0 } else { src < 0 } {
                        branch_taken = true;
                        branch_target = op.imm;
                    }
                }

                OpKind::Mfc2 => {
                    let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                    let stall = if t_ex < cpu.gte_busy_until {
                        (cpu.gte_busy_until - t_ex) + 1
                    } else {
                        0
                    };
                    let val = cpu.gte.read_data(op.rd);
                    q_load!(op.rt, val);
                    extra_cycles = stall;
                }
                OpKind::Cfc2 => {
                    let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                    let stall = if t_ex < cpu.gte_busy_until {
                        (cpu.gte_busy_until - t_ex) + 1
                    } else {
                        0
                    };
                    let val = cpu.gte.read_ctrl(op.rd);
                    q_load!(op.rt, val);
                    extra_cycles = stall;
                }
                OpKind::Mtc2 => {
                    let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                    let stall = if t_ex < cpu.gte_busy_until {
                        (cpu.gte_busy_until - t_ex) + 1
                    } else {
                        0
                    };
                    let val = cpu.regs[op.rt as usize];
                    cpu.gte.write_data(op.rd, val);
                    extra_cycles = stall;
                }
                OpKind::Ctc2 => {
                    let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                    let stall = if t_ex < cpu.gte_busy_until {
                        (cpu.gte_busy_until - t_ex) + 1
                    } else {
                        0
                    };
                    let val = cpu.regs[op.rt as usize];
                    cpu.gte.write_ctrl(op.rd, val);
                    extra_cycles = stall;
                }
                OpKind::GteCmd => {
                    let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                    let stall = if t_ex < cpu.gte_busy_until {
                        (cpu.gte_busy_until - t_ex) + 1
                    } else {
                        0
                    };
                    let lat = cpu.gte.execute(op.imm);
                    cpu.gte_busy_until = (t_ex + stall).saturating_add(lat);
                    extra_cycles = stall;
                }
                OpKind::Lwc2 => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let saved_ob = bus.last_open_bus();
                    match fast_read(bus, vaddr, 4) {
                        FastRead::Hit(w, c) => {
                            let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                            let stall = if t_ex < cpu.gte_busy_until {
                                (cpu.gte_busy_until - t_ex) + 1
                            } else {
                                0
                            };
                            if let Some(extra) = c.checked_sub(5)
                                && extra > 0
                            {
                                if extra > budget_slack {
                                    bus.set_last_open_bus(saved_ob);
                                    bail_before!();
                                }
                                budget_slack -= extra;
                            }
                            cpu.gte.write_data(op.rt, w);
                            extra_cycles = stall + c;
                        }
                        FastRead::Slow => bail_before!(),
                    }
                }
                OpKind::Swc2 => {
                    let vaddr = cpu.regs[op.rs as usize].wrapping_add(op.imm);
                    let val = cpu.gte.read_data(op.rt);
                    match fast_write(cpu, bus, vaddr, 4, val) {
                        FastWrite::Ram(pg) => {
                            let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                            let stall = if t_ex < cpu.gte_busy_until {
                                (cpu.gte_busy_until - t_ex) + 1
                            } else {
                                0
                            };
                            self_modified = pg == m.page_idx;
                            extra_cycles = stall + 1;
                        }
                        FastWrite::Scratchpad => {
                            let t_ex = cpu.cycle_count + total_cycles + fetch_c - 1;
                            let stall = if t_ex < cpu.gte_busy_until {
                                (cpu.gte_busy_until - t_ex) + 1
                            } else {
                                0
                            };
                            extra_cycles = stall + 1;
                        }
                        FastWrite::Slow => bail_before!(),
                    }
                }
                OpKind::Unsupported => bail_before!(),
            }

            if in_reg != 0 {
                cpu.regs[in_reg as usize] = in_val;
            }
            total_cycles += fetch_c + extra_cycles;
            executed_insns += 1;

            // Self-modifying store into this block's own 4 KB page: exit immediately to re-decode
            if self_modified && i + 1 < len {
                cpu.pc = cur_pc.wrapping_add(4);
                cpu.next_pc = cur_pc.wrapping_add(8);
                cpu.next_is_branch = false;
                cpu.next_branch_taken = false;
                cpu.queued_load = PendingLoad {
                    reg: delay_reg,
                    val: delay_val,
                };
                cpu.in_flight_load = PendingLoad::default();
                cpu.cycle_count = cpu.cycle_count.saturating_add(total_cycles);
                cpu.retired_insns = cpu.retired_insns.wrapping_add(executed_insns);
                cpu.regs[0] = 0;
                return Some(total_cycles);
            }
        }

        cpu.pc = branch_target;
        cpu.next_pc = branch_target.wrapping_add(4);
        cpu.current_pc = m.fallthrough_pc.wrapping_sub(4);
        cpu.last_opcode = blk.last_opcode;
        cpu.next_is_branch = false;
        cpu.next_branch_taken = false;
        cpu.queued_load = PendingLoad {
            reg: delay_reg,
            val: delay_val,
        };
        cpu.in_flight_load = PendingLoad::default();
        cpu.cycle_count = cpu.cycle_count.saturating_add(total_cycles);
        cpu.retired_insns = cpu.retired_insns.wrapping_add(executed_insns);
        cpu.regs[0] = 0;
        debug_assert_eq!(cpu.regs[0], 0);
        Some(total_cycles)
    }
}
