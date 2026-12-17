use psx_core::disc::{
    DATA_SECTOR_BYTES, DiscRegion, MemoryDisc, RAW_SECTOR_BYTES, synthesize_mode2_form1_sector,
};
use psx_core::{
    ControllerKind, CpuDiffState, CpuMode, DiscSource, PsxExe, System, VramReadbackMode,
};

fn build_exe(load_addr: u32, words: &[u32]) -> PsxExe {
    let mut raw = vec![0u8; 0x800 + words.len() * 4];
    raw[0..8].copy_from_slice(b"PS-X EXE");
    raw[0x10..0x14].copy_from_slice(&load_addr.to_le_bytes());
    raw[0x18..0x1C].copy_from_slice(&load_addr.to_le_bytes());
    raw[0x1C..0x20].copy_from_slice(&((words.len() * 4) as u32).to_le_bytes());
    for (i, w) in words.iter().enumerate() {
        raw[0x800 + i * 4..0x800 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    PsxExe::parse(&raw).unwrap()
}

fn make_sys(mode: CpuMode, words: &[u32], icache_on: bool) -> System {
    let mut sys = System::new_headless();
    sys.install_biosless_kernel_stub();
    // Write an exception handler that records EPC/CAUSE and halts at `j .`
    let handler: [u32; 8] = [
        0x4008_6800, // mfc0 $t0, CAUSE
        0x4009_7000, // mfc0 $t1, EPC
        0x400A_4000, // mfc0 $t2, BadVAddr
        0x400B_3000, // mfc0 $t3, TAR/JUMPDEST
        0x0000_0000, // nop
        0x3C1A_8003, // lui $k0, 0x8003
        0x1000_FFFF, // b .
        0x0000_0000, // nop
    ];
    for (i, &w) in handler.iter().enumerate() {
        sys.bus.write32(0x8000_0080 + (i as u32) * 4, w).unwrap();
    }
    if icache_on {
        sys.bus.write32(0xFFFE_0130, 0x0001_E988).unwrap();
    }
    let exe = build_exe(0x8001_0000, words);
    sys.apply_exe_now(&exe);
    sys.set_cpu_mode(mode);
    sys
}

fn run_lockstep_compare(label: &str, words: &[u32], icache_on: bool, max_blocks: usize) {
    let mut modes = vec![CpuMode::Cached];
    #[cfg(feature = "jit")]
    modes.push(CpuMode::Jit);

    for mode in modes {
        let mut s_ref = make_sys(CpuMode::Interpreter, words, icache_on);
        let mut s_tst = make_sys(mode, words, icache_on);
        let mut tty_ref = Vec::new();
        let mut tty_tst = Vec::new();

        for blk in 0..max_blocks {
            let retired = s_tst.step_block_for_diff(&mut tty_tst);
            for _ in 0..retired {
                s_ref.step_single_instruction(&mut tty_ref);
            }
            let d_ref = CpuDiffState::capture(&s_ref.cpu);
            let d_tst = CpuDiffState::capture(&s_tst.cpu);
            if d_ref != d_tst || s_ref.scheduler.now() != s_tst.scheduler.now() {
                panic!(
                    "[{label}] DIVERGENCE vs {mode:?} (icache={icache_on}) at block {blk} (retired={retired}, total_insns={}):\n  REF: cyc={} {d_ref:#X?}\n  TST: cyc={} {d_tst:#X?}\n  REF extra={:#X?} open_bus=({:#X},{:#X})\n  TST extra={:#X?} tty_eq={}",
                    s_tst.cpu.retired_insns(),
                    s_ref.scheduler.now(),
                    s_tst.scheduler.now(),
                    (
                        s_ref.cpu.next_pc,
                        s_ref.cpu.cop0.epc,
                        s_ref.cpu.cop0.jumpdest,
                        s_ref.cpu.cop0.bad_vaddr
                    ),
                    s_ref.bus.last_open_bus(),
                    s_tst.bus.last_open_bus(),
                    (
                        s_tst.cpu.next_pc,
                        s_tst.cpu.cop0.epc,
                        s_tst.cpu.cop0.jumpdest,
                        s_tst.cpu.cop0.bad_vaddr
                    ),
                    tty_ref == tty_tst,
                );
            }
        }
        assert_eq!(tty_ref, tty_tst, "[{label}] TTY mismatch vs {mode:?}");
        assert_eq!(
            s_ref.bus.ram()[0x20000..0x20400],
            s_tst.bus.ram()[0x20000..0x20400],
            "[{label}] RAM scratch mismatch vs {mode:?}"
        );

        // Also check chained `run_until_cycle`
        let mut c_ref = make_sys(CpuMode::Interpreter, words, icache_on);
        let mut c_tst = make_sys(mode, words, icache_on);
        let target_cyc = s_ref.scheduler.now().max(200);
        c_ref.run_until_cycle(target_cyc, false, &mut Vec::new());
        c_tst.run_until_cycle(target_cyc, false, &mut Vec::new());
        assert_eq!(
            CpuDiffState::capture(&c_ref.cpu),
            CpuDiffState::capture(&c_tst.cpu),
            "[{label}] chained run mismatch vs {mode:?} at cyc {target_cyc} (ref={} tst={})",
            c_ref.scheduler.now(),
            c_tst.scheduler.now()
        );
        assert_eq!(c_ref.scheduler.now(), c_tst.scheduler.now());
    }
}

#[test]
fn cached_and_jit_match_interpreter_on_smc_load_delay_and_edge_cases() {
    // 1. Self-modifying code inside same 4 KB page + load delay cancellation + LWL/LWR + DIV edges
    let smc_and_delays: Vec<u32> = vec![
        0x3C08_8002, // lui   $t0, 0x8002
        0x3C09_1234, // lui   $t1, 0x1234
        0x3529_5678, // ori   $t1, $t1, 0x5678
        0xAD09_0000, // sw    $t1, 0($t0)
        0x240A_0099, // addiu $t2, $zero, 0x99
        0x8D0A_0000, // lw    $t2, 0($t0)      (delayed load!)
        0x0140_5821, // addu  $t3, $t2, $zero  (MUST see OLD 0x99!)
        0x0140_6021, // addu  $t4, $t2, $zero  (MUST see NEW 0x12345678!)
        // Load-delay cancellation by ALU write to same reg:
        0x8D0B_0000, // lw    $t3, 0($t0)
        0x240B_0042, // addiu $t3, $zero, 0x42 (CANCELS load of 0x12345678!)
        0x0000_0000, // nop
        // DIV edge cases (div by 0 pos/neg, INT_MIN / -1)
        0x240C_0005, // addiu $t4, $zero, 5
        0x0180_001A, // div   $t4, $zero
        0x0000_6812, // mflo  $t5
        0x0000_7010, // mfhi  $t6
        0x240C_FFFB, // addiu $t4, $zero, -5
        0x0180_001A, // div   $t4, $zero
        0x0000_7812, // mflo  $t7
        0x3C0C_8000, // lui   $t4, 0x8000 (INT_MIN)
        0x240D_FFFF, // addiu $t5, $zero, -1
        0x018D_001A, // div   $t4, $t5
        0x0000_8012, // mflo  $s0
        0x0000_8810, // mfhi  $s1
        // Tight loop + self-modifying patch of instruction at +8
        0x2412_0004, // addiu $s2, $zero, 4
        0x2413_0000, // addiu $s3, $zero, 0
        // loop: (0x8001_0064)
        0x2673_0003, // addiu $s3, $s3, 3
        0x2652_FFFF, // addiu $s2, $s2, -1
        0x1640_FFFD, // bne   $s2, $zero, loop
        0x0000_0000, // nop
        // Patch the instruction at `target` (0x8001_0088) from `addiu $s4, $zero, 1` to `0x77`
        0x3C14_8001, // lui   $s4, 0x8001
        0x3C15_2416, // lui   $s5, 0x2416
        0x36B5_0077, // ori   $s5, $s5, 0x0077
        0xAE95_0088, // sw    $s5, 0x0088($s4) (SMC!)
        0x0000_0000, // nop
        0x2416_0001, // target (0x8001_0088): patched to 0x77!
        0x0000_0000, // nop
        0x1000_FFFF, // b .
        0x0000_0000, // nop
    ];
    run_lockstep_compare("smc_and_delays_uncached", &smc_and_delays, false, 80);
    run_lockstep_compare("smc_and_delays_cached", &smc_and_delays, true, 80);

    // 2. Overflow exception inside a taken branch delay slot!
    let br_ds_ovf: Vec<u32> = vec![
        0x3C08_7FFF, // lui   $t0, 0x7FFF
        0x3508_FFFF, // ori   $t0, $t0, 0xFFFF (i32::MAX)
        0x1000_0002, // beq   $zero, $zero, +2 (target = 0x8001_0014)
        0x2109_0001, // addi  $t1, $t0, 1      (overflow in delay slot!)
        0x0000_0000,
        0x240A_00FF,
        0x1000_FFFF,
        0x0000_0000,
    ];
    run_lockstep_compare("br_ds_ovf", &br_ds_ovf, true, 40);

    // 3. BGEZAL / BLTZAL / JALR with same register as link!
    let link_same: Vec<u32> = vec![
        0x3C1F_8001, // lui $ra, 0x8001
        0x37FF_0014, // ori $ra, $ra, 0x0014 (negative as i32!)
        0x07F1_0002, // bgezal $ra, +2 (must NOT take, MUST overwrite $ra with 0x8001_0010!)
        0x0000_0000,
        0x3C08_8001, // lui $t0, 0x8001
        0x3508_0020, // ori $t0, $t0, 0x0020
        0x0100_4009, // jalr $t0, $t0 (MUST jump to 0x8001_0020, set $t0 = 0x8001_0020!)
        0x0000_0000,
        0x2409_1234, // 0x8001_0020
        0x1000_FFFF,
        0x0000_0000,
    ];
    run_lockstep_compare("link_same", &link_same, false, 40);
    run_lockstep_compare("link_same_ic", &link_same, true, 40);
}

#[test]
fn cached_and_jit_match_interpreter_on_random_fuzz_streams() {
    let mut seed = 0xC0FF_EE12_3456_789Au64;
    let mut next_u32 = || -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as u32
    };

    // 400 random programs x 32 insns = 12,800 random MIPS + GTE instructions across ALU/mem/branch
    for trial in 0..400usize {
        let mut prog = Vec::with_capacity(48);
        // Seed base pointer $s0 = 0x8002_0100, $s1 = 0x1F80_0080 (scratchpad), $s2 = 0xBFC0_0000 (BIOS)
        prog.push(0x3C10_8002);
        prog.push(0x3610_0100);
        prog.push(0x3C11_1F80);
        prog.push(0x3631_0080);
        prog.push(0x3C12_BFC0);

        let body_start = prog.len();
        let body_len = 28usize;
        for j in 0..body_len {
            let rs = 1 + (next_u32() % 15);
            let rt = 1 + (next_u32() % 15);
            let rd = next_u32() % 16; // includes $zero!
            let sh = next_u32() & 31;
            let imm = next_u32() & 0xFFFF;
            let kind = next_u32() % 38;
            let word = match kind {
                0 => (rt << 16) | (rd << 11) | (sh << 6),           // SLL
                1 => (rt << 16) | (rd << 11) | (sh << 6) | 0x02,    // SRL
                2 => (rt << 16) | (rd << 11) | (sh << 6) | 0x03,    // SRA
                3 => (rs << 21) | (rt << 16) | (rd << 11) | 0x04,   // SLLV
                4 => (rs << 21) | (rt << 16) | (rd << 11) | 0x06,   // SRLV
                5 => (rs << 21) | (rt << 16) | (rd << 11) | 0x07,   // SRAV
                6 => (rd << 11) | 0x10,                             // MFHI
                7 => (rs << 21) | 0x11,                             // MTHI
                8 => (rd << 11) | 0x12,                             // MFLO
                9 => (rs << 21) | 0x13,                             // MTLO
                10 => (rs << 21) | (rt << 16) | 0x18,               // MULT
                11 => (rs << 21) | (rt << 16) | 0x19,               // MULTU
                12 => (rs << 21) | (rt << 16) | 0x1A,               // DIV
                13 => (rs << 21) | (rt << 16) | 0x1B,               // DIVU
                14 => (rs << 21) | (rt << 16) | (rd << 11) | 0x20,  // ADD
                15 => (rs << 21) | (rt << 16) | (rd << 11) | 0x21,  // ADDU
                16 => (rs << 21) | (rt << 16) | (rd << 11) | 0x22,  // SUB
                17 => (rs << 21) | (rt << 16) | (rd << 11) | 0x23,  // SUBU
                18 => (rs << 21) | (rt << 16) | (rd << 11) | 0x24,  // AND
                19 => (rs << 21) | (rt << 16) | (rd << 11) | 0x25,  // OR
                20 => (rs << 21) | (rt << 16) | (rd << 11) | 0x26,  // XOR
                21 => (rs << 21) | (rt << 16) | (rd << 11) | 0x27,  // NOR
                22 => (rs << 21) | (rt << 16) | (rd << 11) | 0x2A,  // SLT
                23 => (rs << 21) | (rt << 16) | (rd << 11) | 0x2B,  // SLTU
                24 => (0x08 << 26) | (rs << 21) | (rt << 16) | imm, // ADDI
                25 => (0x09 << 26) | (rs << 21) | (rt << 16) | imm, // ADDIU
                26 => (0x0A << 26) | (rs << 21) | (rt << 16) | imm, // SLTI
                27 => (0x0B << 26) | (rs << 21) | (rt << 16) | imm, // SLTIU
                28 => (0x0C << 26) | (rs << 21) | (rt << 16) | imm, // ANDI
                29 => (0x0D << 26) | (rs << 21) | (rt << 16) | imm, // ORI
                30 => (0x0E << 26) | (rs << 21) | (rt << 16) | imm, // XORI
                31 => (0x0F << 26) | (rt << 16) | imm,              // LUI
                32..=34 => {
                    // Load/store via $s0 (RAM), $s1 (scratchpad), or $s2 (BIOS, read only)
                    let base = match next_u32() % 5 {
                        0 => 17u32, // $s1 scratchpad
                        1 => 18u32, // $s2 BIOS
                        _ => 16u32, // $s0 RAM
                    };
                    let off = next_u32() & 0x3C;
                    let mem_op = if base == 18 {
                        [0x20, 0x21, 0x23, 0x24, 0x25][(next_u32() % 5) as usize]
                    } else {
                        [0x20, 0x21, 0x23, 0x24, 0x25, 0x28, 0x29, 0x2B, 0x22, 0x26]
                            [(next_u32() % 10) as usize]
                    };
                    (mem_op << 26) | (base << 21) | (rt << 16) | off
                }
                35 => {
                    // Forward-only short branch so fuzz streams terminate without infinite loops
                    let rem = (body_len - j).saturating_sub(2).min(4) as u32;
                    if rem == 0 {
                        0
                    } else {
                        let off = 1 + (next_u32() % rem);
                        let bop = [0x04, 0x05, 0x06, 0x07][(next_u32() & 3) as usize];
                        (bop << 26) | (rs << 21) | (rt << 16) | off
                    }
                }
                _ => {
                    // GTE register move or command
                    match next_u32() % 4 {
                        0 => (0x12 << 26) | (0x04 << 21) | (rt << 16) | ((next_u32() & 31) << 11),
                        1 => (0x12 << 26) | (rt << 16) | ((next_u32() & 31) << 11),
                        2 => 0x4A00_0006, // NCLIP
                        _ => 0x4A18_0001, // RTPS
                    }
                }
            };
            prog.push(word);
        }
        let _ = body_start;
        prog.push(0x1000_FFFF); // halt
        prog.push(0x0000_0000);

        let ic = (trial & 1) == 1;
        run_lockstep_compare(&format!("fuzz_{trial}"), &prog, ic, 60);
    }
}

#[test]
fn overclock_scales_cpu_while_locking_spu_and_gamedb_cd_speedup() {
    let loop_exe = build_exe(0x8001_0000, &[0x2508_0001, 0x1000_FFFE, 0x0000_0000]);

    let mut sys_100 = System::new_headless();
    sys_100.install_biosless_kernel_stub();
    sys_100.apply_exe_now(&loop_exe);
    sys_100.set_cpu_mode(CpuMode::Cached);
    let mut audio_100 = Vec::new();
    for _ in 0..4 {
        sys_100.step_frame();
        sys_100.drain_audio_samples(&mut audio_100);
    }

    let mut sys_200 = System::new_headless();
    sys_200.install_biosless_kernel_stub();
    sys_200.apply_exe_now(&loop_exe);
    sys_200.set_cpu_mode(CpuMode::Cached);
    sys_200.set_cpu_overclock_pct(200);
    let mut audio_200 = Vec::new();
    for _ in 0..4 {
        sys_200.step_frame();
        sys_200.drain_audio_samples(&mut audio_200);
    }

    // ~2x CPU cycles and ~2x counter increments, yet identical SPU sample count (~44.1 kHz)!
    assert!(sys_200.total_cpu_cycles() > (sys_100.total_cpu_cycles() * 19) / 10);
    assert!(sys_200.cpu.regs[8] > (sys_100.cpu.regs[8] * 19) / 10);
    assert!(audio_100.len().abs_diff(audio_200.len()) <= 4);

    // GameDB auto-detection on disc insert + Ape Escape DualShock + Chrono Cross XA suppression
    let base = MemoryDisc::build_bootable_psx_iso(&vec![0u8; 2048], DiscRegion::NtscU);
    let make_serial_disc = |serial_line: &[u8]| -> MemoryDisc {
        let mut sectors = Vec::new();
        let mut d = base.clone();
        for lba in 0..d.total_sectors() {
            let mut s = [0u8; RAW_SECTOR_BYTES];
            psx_core::DiscSource::read_sector(&mut d, lba, &mut s);
            sectors.push(s);
        }
        let mut user = [0u8; DATA_SECTOR_BYTES];
        user[..serial_line.len()].copy_from_slice(serial_line);
        synthesize_mode2_form1_sector(21, &user, &mut sectors[21]);
        let t = psx_core::DiscSource::track_info(&d, 1).unwrap();
        MemoryDisc::from_raw_sectors(sectors, vec![t], DiscRegion::NtscU)
    };

    let mut sys = System::new_headless();
    sys.insert_disc(Box::new(make_serial_disc(
        b"BOOT = cdrom:\\SLUS_010.41;1\r\n",
    )));
    assert_eq!(sys.detected_serial(), Some("SLUS-01041"));
    let cc = sys.active_gamedb().unwrap();
    assert_eq!(cc.title, "Chrono Cross");
    assert_eq!(cc.vram_readback_mode, VramReadbackMode::AccurateCompute);
    assert!(cc.disable_cd_speedup_on_xa_str);

    // Enable 4x CD speedup: pure data read speeds up 4x, XA mode (0x40) is suppressed by GameDB!
    sys.set_cd_read_speedup(4);
    sys.bus.cdrom.write8(0x1F80_1800, 0);
    sys.bus.cdrom.write8(0x1F80_1802, 0x00); // 1x, XA off
    sys.bus.cdrom.write8(0x1F80_1801, 0x0E); // Setmode
    sys.bus.cdrom.on_cmd_event();
    sys.bus.cdrom.write8(0x1F80_1801, 0x06); // ReadN
    sys.bus.cdrom.on_cmd_event();
    let fast_delay = sys.bus.cdrom.take_sector_delay().unwrap();
    assert_eq!(fast_delay, 451_584 / 4);

    sys.bus.cdrom.write8(0x1F80_1802, 0x40); // 1x, XA ON -> suppressed!
    sys.bus.cdrom.write8(0x1F80_1801, 0x0E); // Setmode
    sys.bus.cdrom.on_cmd_event();
    sys.bus.cdrom.write8(0x1F80_1801, 0x06); // ReadN
    sys.bus.cdrom.on_cmd_event();
    let xa_delay = sys.bus.cdrom.take_sector_delay().unwrap();
    assert_eq!(xa_delay, 451_584);

    // Swap to Ape Escape -> DualShock controller default
    sys.swap_disc(Box::new(make_serial_disc(
        b"BOOT = cdrom:\\SCUS_944.23;1\r\n",
    )));
    assert_eq!(
        sys.active_gamedb().unwrap().default_controller,
        Some(ControllerKind::DualShock)
    );
}
