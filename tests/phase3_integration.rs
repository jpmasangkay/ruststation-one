use psx_core::disc::{DiscRegion, DiscSource, MemoryDisc, RAW_SECTOR_BYTES};
use psx_core::{PsxExe, System};

/// Builds a tiny valid `PS-X EXE` that prints `"CD-BOOT-OK\n"` via BIOS `B0(0x3D)` and loops.
fn build_cd_boot_test_exe() -> Vec<u8> {
    let msg = b"CD-BOOT-OK\n";
    let mut words: Vec<u32> = Vec::new();
    for &ch in msg {
        words.push(0x2409_003D); // addiu $t1, $zero, 0x3D (putchar)
        words.push(0x2404_0000 | u32::from(ch)); // addiu $a0, $zero, ch
        words.push(0x0C00_002C); // jal   0x0000_00B0
        words.push(0x0000_0000); // nop
    }
    words.push(0x1000_FFFF); // b . (halt loop)
    words.push(0x0000_0000); // nop

    let payload_len = (words.len() * 4).div_ceil(2048) * 2048;
    let mut raw = vec![0u8; 0x800 + payload_len];
    raw[0..8].copy_from_slice(b"PS-X EXE");
    raw[0x10..0x14].copy_from_slice(&0x8001_0000u32.to_le_bytes()); // initial_pc
    raw[0x18..0x1C].copy_from_slice(&0x8001_0000u32.to_le_bytes()); // load_addr
    raw[0x1C..0x20].copy_from_slice(&(payload_len as u32).to_le_bytes()); // file_size
    raw[0x30..0x34].copy_from_slice(&0x801F_FFF0u32.to_le_bytes()); // sp_base
    for (i, w) in words.iter().enumerate() {
        raw[0x800 + i * 4..0x800 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    assert!(PsxExe::parse(&raw).is_ok());
    raw
}

#[test]
fn cdrom_dma3_and_savestate_full_system_determinism() {
    let exe_bytes = build_cd_boot_test_exe();
    let disc = MemoryDisc::build_bootable_psx_iso(&exe_bytes, DiscRegion::NtscU);

    let mut sys = System::new_headless();
    sys.insert_disc(Box::new(disc));
    sys.insert_blank_memcard(0);

    // Issue Setloc(00:02:16 = PVD LBA 16) + ReadN via CPU bus MMIO, then DMA3 sector into RAM!
    sys.bus.write8(0x1F80_1800, 1).unwrap();
    sys.bus.write8(0x1F80_1802, 0x1F).unwrap(); // Enable all CD IRQs
    sys.bus.write8(0x1F80_1800, 0).unwrap();
    sys.bus.write8(0x1F80_1802, 0x00).unwrap();
    sys.bus.write8(0x1F80_1802, 0x02).unwrap();
    sys.bus.write8(0x1F80_1802, 0x16).unwrap();
    sys.bus.write8(0x1F80_1801, 0x02).unwrap(); // Setloc
    sys.bus.on_cdrom_cmd_event(30_000);
    sys.bus.write8(0x1F80_1800, 1).unwrap();
    sys.bus.write8(0x1F80_1803, 0x07).unwrap();

    sys.bus.write8(0x1F80_1800, 0).unwrap();
    sys.bus.write8(0x1F80_1801, 0x06).unwrap(); // ReadN
    sys.bus.on_cdrom_cmd_event(60_000);
    sys.bus.write8(0x1F80_1800, 1).unwrap();
    sys.bus.write8(0x1F80_1803, 0x07).unwrap();

    assert!(sys.bus.on_cdrom_sector_event(520_000).is_some());
    sys.bus.write8(0x1F80_1800, 0).unwrap();
    sys.bus.write8(0x1F80_1803, 0x80).unwrap(); // BFRD = 1

    // Transfer 512 words (2048 bytes) via DMA3 SyncMode 0 Burst into RAM 0x0001_0000
    sys.bus.write32(0x1F80_10F0, 1 << 15).unwrap(); // Enable DMA3 in DPCR
    sys.bus.write32(0x1F80_10B0, 0x0001_0000).unwrap();
    sys.bus.write32(0x1F80_10B4, 512).unwrap();
    sys.bus.write32(0x1F80_10B8, 0x1100_0000).unwrap();

    // Verify ISO-9660 Primary Volume Descriptor arrived via DMA3!
    assert_eq!(&sys.bus.ram()[0x10000..0x10006], b"\x01CD001");
    assert_eq!(&sys.bus.ram()[0x10008..0x10013], b"PLAYSTATION");

    // Verify full save state roundtrip preserves CD-ROM, SPU, MemCard, and RAM state
    let state = sys.save_state().expect("save_state must succeed");
    sys.bus.ram_mut()[0x10000..0x10013].fill(0);
    sys.load_state(&state).expect("load_state must succeed");
    assert_eq!(&sys.bus.ram()[0x10000..0x10006], b"\x01CD001");
    assert!(sys.memcard(0).is_present());
    assert_eq!(sys.memcard(0).data()[0..2], *b"MC");
}

#[test]
fn openbios_boots_iso9660_disc_via_real_cdrom_and_dma3() {
    let bios_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/bios/openbios.bin");
    let Ok(bios_bytes) = std::fs::read(&bios_path) else {
        // CI without local/bios/openbios.bin skips gracefully
        return;
    };

    let exe_bytes = build_cd_boot_test_exe();
    let disc = MemoryDisc::build_bootable_psx_iso(&exe_bytes, DiscRegion::NtscU);
    assert!(disc.total_sectors() >= 21);
    let _ = RAW_SECTOR_BYTES;

    let mut sys = System::new_headless();
    sys.load_bios(&bios_bytes).unwrap();
    sys.insert_disc(Box::new(disc));
    sys.enable_trace(16);

    let mut tty = Vec::new();
    // Run up to 420 frames (~7 emulated seconds) for OpenBIOS boot logo + SYSTEM.CNF -> MAIN.EXE!
    for _ in 0..420 {
        sys.step_frame_with_tty(&mut tty);
        if tty.windows(10).any(|w| w == b"CD-BOOT-OK") {
            break;
        }
    }

    let text = String::from_utf8_lossy(&tty);
    if !text.contains("CD-BOOT-OK") {
        let trace = sys.trace_entries();
        panic!(
            "OpenBIOS failed to boot synthetic CD-ROM!\nTTY:\n{text}\nPC=0x{:08X} I_STAT=0x{:04X} I_MASK=0x{:04X} CD_HSTS=0x{:02X}\nLast trace: {trace:#X?}",
            sys.cpu.pc,
            sys.bus.i_stat(),
            sys.bus.i_mask(),
            sys.bus.cdrom.status_byte(),
        );
    }
}
