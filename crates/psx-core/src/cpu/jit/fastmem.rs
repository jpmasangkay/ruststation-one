//! Portable 64 KB software page-table fastmem for Tier-3 JIT (zero OS signal handlers).
//!
//! Maps `KUSEG`, `KSEG0`, and `KSEG1` 2 MB Main RAM mirrors (respecting `RAM_SIZE` active window)
//! to host RAM pointers in both `read_lut` and `write_lut`, and 512 KB BIOS ROM mirrors into
//! `read_lut` only. Scratchpad, MMIO, Expansion regions, and `KSEG2` remain `null` and fall back
//! cleanly to Rust bus helpers.

use crate::bus::{BIOS_BYTES, Bus, GpuBackend, RAM_BYTES};

/// Number of 64 KB virtual pages covering the 32-bit MIPS R3000A address space (`4 GB / 64 KB`).
pub const FASTMEM_PAGES: usize = 65_536;
const PAGE_SHIFT: usize = 16;
const RAM_PAGE_COUNT: usize = RAM_BYTES >> PAGE_SHIFT; // 32 (2 MB)
const BIOS_PAGE_COUNT: usize = BIOS_BYTES >> PAGE_SHIFT; // 8 (512 KB)

/// 64 KB page-table fastmem lookup arrays indexed by `vaddr >> 16`.
pub struct FastmemLut {
    read_lut: Box<[*const u8; FASTMEM_PAGES]>,
    write_lut: Box<[*mut u8; FASTMEM_PAGES]>,
    cached_ram_ptr: *mut u8,
    cached_bios_ptr: *const u8,
    cached_window_gen: u32,
}

impl Default for FastmemLut {
    fn default() -> Self {
        Self::new()
    }
}

impl FastmemLut {
    #[must_use]
    pub fn new() -> Self {
        let read_lut = match vec![core::ptr::null(); FASTMEM_PAGES]
            .into_boxed_slice()
            .try_into()
        {
            Ok(a) => a,
            Err(_) => unreachable!("read_lut length matches FASTMEM_PAGES"),
        };
        let write_lut = match vec![core::ptr::null_mut(); FASTMEM_PAGES]
            .into_boxed_slice()
            .try_into()
        {
            Ok(a) => a,
            Err(_) => unreachable!("write_lut length matches FASTMEM_PAGES"),
        };
        Self {
            read_lut,
            write_lut,
            cached_ram_ptr: core::ptr::null_mut(),
            cached_bios_ptr: core::ptr::null(),
            cached_window_gen: 0,
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn read_lut_ptr(&self) -> *const *const u8 {
        self.read_lut.as_ptr()
    }

    #[inline(always)]
    #[must_use]
    pub fn write_lut_ptr(&self) -> *const *mut u8 {
        self.write_lut.as_ptr()
    }

    /// Rebuilds the LUTs if `Bus`'s RAM/BIOS base pointers or `RAM_SIZE` window changed.
    #[inline]
    pub fn sync<G: GpuBackend>(&mut self, bus: &mut Bus<G>) {
        let ram_ptr = bus.ram_mut_ptr();
        let bios_ptr = bus.bios_ptr();
        let win_gen = bus.ram_window_gen();
        if ram_ptr == self.cached_ram_ptr
            && bios_ptr == self.cached_bios_ptr
            && win_gen == self.cached_window_gen
        {
            return;
        }
        self.rebuild(ram_ptr, bios_ptr, bus.active_ram_window(), win_gen);
    }

    #[cold]
    fn rebuild(&mut self, ram_ptr: *mut u8, bios_ptr: *const u8, window_bytes: u32, win_gen: u32) {
        self.read_lut.fill(core::ptr::null());
        self.write_lut.fill(core::ptr::null_mut());

        let ram_pages = ((window_bytes as usize) >> PAGE_SHIFT).min(128);
        const SEG_BASES: [usize; 3] = [0x0000, 0x8000, 0xA000];

        for &seg in &SEG_BASES {
            for p in 0..ram_pages {
                let offset = (p & (RAM_PAGE_COUNT - 1)) << PAGE_SHIFT;
                debug_assert!(offset + (1 << PAGE_SHIFT) <= RAM_BYTES);
                // SAFETY: `ram_ptr` points to `Box<[u8; RAM_BYTES]>` and `offset < RAM_BYTES`
                // with a full 64 KB page remaining inside the allocation.
                let ptr = unsafe { ram_ptr.add(offset) };
                self.read_lut[seg + p] = ptr.cast_const();
                self.write_lut[seg + p] = ptr;
            }
            for p in 0..BIOS_PAGE_COUNT {
                let offset = p << PAGE_SHIFT;
                debug_assert!(offset + (1 << PAGE_SHIFT) <= BIOS_BYTES);
                // SAFETY: `bios_ptr` points to `Box<[u8; BIOS_BYTES]>` and `offset < BIOS_BYTES`
                // with a full 64 KB page remaining inside the allocation.
                let ptr = unsafe { bios_ptr.add(offset) };
                self.read_lut[seg + 0x1FC0 + p] = ptr;
                // BIOS is strictly read-only; leave `write_lut` as null.
            }
        }

        self.cached_ram_ptr = ram_ptr;
        self.cached_bios_ptr = bios_ptr;
        self.cached_window_gen = win_gen;
    }

    #[cfg(test)]
    pub(crate) fn lookup_read(&self, vaddr: u32) -> *const u8 {
        self.read_lut[(vaddr >> 16) as usize]
    }

    #[cfg(test)]
    pub(crate) fn lookup_write(&self, vaddr: u32) -> *mut u8 {
        self.write_lut[(vaddr >> 16) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::NullGpu;

    #[test]
    fn fastmem_maps_ram_mirrors_and_readonly_bios_leaving_mmio_null() {
        let mut bus = Bus::new(NullGpu::new());
        let mut lut = FastmemLut::new();
        lut.sync(&mut bus);

        assert!(!lut.lookup_read(0x0001_0000).is_null());
        assert!(!lut.lookup_write(0x8021_0000).is_null());
        assert_eq!(lut.lookup_read(0x0001_0000), lut.lookup_read(0x8021_0000));
        assert_eq!(lut.lookup_read(0x0001_0000), lut.lookup_read(0xA041_0000));

        assert!(!lut.lookup_read(0xBFC0_0000).is_null());
        assert!(lut.lookup_write(0xBFC0_0000).is_null());
        assert!(lut.lookup_read(0x1F80_0000).is_null()); // Scratchpad
        assert!(lut.lookup_read(0x1F80_1810).is_null()); // MMIO
        assert!(lut.lookup_read(0x0080_0000).is_null()); // Above 8 MB window
    }
}
