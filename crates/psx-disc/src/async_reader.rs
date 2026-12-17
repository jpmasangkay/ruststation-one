//! Thread-4 background asynchronous CD-ROM/CHD prefetch worker.
//!
//! Performs bounded 32-sector sequential read-ahead into a fixed-capacity 64-sector LRU cache
//! so compressed CHD LZMA/FLAC decompression or slow host storage never stalls the emulation thread.

use psx_core::disc::{DiscRegion, DiscSource, Msf, RAW_SECTOR_BYTES, TrackInfo};
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

/// Number of sectors prefetched sequentially ahead of the last demanded LBA.
pub const PREFETCH_SECTORS: u32 = 32;
/// Bounded LRU cache capacity (64 sectors = 150,528 bytes; holds full read-ahead + recent history).
pub const SECTOR_CACHE_CAPACITY: usize = 64;

struct CacheSlot {
    lba: u32,
    valid: bool,
    last_used: u64,
    data: [u8; RAW_SECTOR_BYTES],
}

impl CacheSlot {
    fn empty() -> Self {
        Self {
            lba: 0,
            valid: false,
            last_used: 0,
            data: [0u8; RAW_SECTOR_BYTES],
        }
    }
}

struct SharedState {
    slots: Box<[CacheSlot]>,
    index: HashMap<u32, usize>,
    lru_clock: u64,

    /// High-priority demand read requested by the emulation thread.
    demand_lba: Option<u32>,
    demand_result: Option<(u32, bool, [u8; RAW_SECTOR_BYTES])>,
    /// High-priority LibCrypt `.sbi` query forwarded to the worker thread.
    sbi_query: Option<Msf>,
    sbi_result: Option<bool>,

    /// Background sequential prefetch window `[prefetch_cursor, prefetch_end)`.
    prefetch_cursor: u32,
    prefetch_end: u32,

    shutdown: bool,
}

impl SharedState {
    fn new() -> Self {
        let mut slots = Vec::with_capacity(SECTOR_CACHE_CAPACITY);
        for _ in 0..SECTOR_CACHE_CAPACITY {
            slots.push(CacheSlot::empty());
        }
        Self {
            slots: slots.into_boxed_slice(),
            index: HashMap::with_capacity(SECTOR_CACHE_CAPACITY),
            lru_clock: 0,
            demand_lba: None,
            demand_result: None,
            sbi_query: None,
            sbi_result: None,
            prefetch_cursor: 0,
            prefetch_end: 0,
            shutdown: false,
        }
    }

    fn get(&mut self, lba: u32, out: &mut [u8; RAW_SECTOR_BYTES]) -> bool {
        let Some(&slot_idx) = self.index.get(&lba) else {
            return false;
        };
        self.lru_clock = self.lru_clock.wrapping_add(1);
        let slot = &mut self.slots[slot_idx];
        debug_assert!(slot.valid && slot.lba == lba);
        slot.last_used = self.lru_clock;
        out.copy_from_slice(&slot.data);
        true
    }

    fn insert(&mut self, lba: u32, data: &[u8; RAW_SECTOR_BYTES]) {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        if let Some(&existing) = self.index.get(&lba) {
            let slot = &mut self.slots[existing];
            slot.data.copy_from_slice(data);
            slot.last_used = self.lru_clock;
            return;
        }

        // Find an invalid slot or the least-recently-used slot (bounded scan of 64 entries)
        let mut victim = 0usize;
        let mut oldest = u64::MAX;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.valid {
                victim = i;
                break;
            }
            if slot.last_used <= oldest {
                oldest = slot.last_used;
                victim = i;
            }
        }
        if self.slots[victim].valid {
            self.index.remove(&self.slots[victim].lba);
        }
        let slot = &mut self.slots[victim];
        slot.lba = lba;
        slot.valid = true;
        slot.last_used = self.lru_clock;
        slot.data.copy_from_slice(data);
        self.index.insert(lba, victim);
    }

    fn schedule_prefetch(&mut self, next_lba: u32, total_sectors: u32) {
        let target_end = next_lba.saturating_add(PREFETCH_SECTORS).min(total_sectors);
        if next_lba < self.prefetch_cursor || next_lba > self.prefetch_end {
            self.prefetch_cursor = next_lba.min(total_sectors);
            self.prefetch_end = target_end;
        } else if target_end > self.prefetch_end {
            self.prefetch_end = target_end;
        }
    }
}

/// Asynchronous prefetching wrapper around any `DiscSource`.
pub struct AsyncDiscReader {
    total_sectors: u32,
    tracks: Vec<TrackInfo>,
    region: DiscRegion,
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncDiscReader {
    /// Spawns the background prefetch worker thread owning `inner`.
    #[must_use]
    pub fn new(inner: Box<dyn DiscSource>) -> Self {
        let total_sectors = inner.total_sectors();
        let track_count = inner.track_count();
        let mut tracks = Vec::with_capacity(track_count as usize);
        for t in 1..=track_count {
            if let Some(info) = inner.track_info(t) {
                tracks.push(info);
            }
        }
        let region = inner.region();

        let shared = Arc::new((Mutex::new(SharedState::new()), Condvar::new()));
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("psx-disc-prefetch".to_string())
            .spawn(move || worker_loop(inner, &worker_shared))
            .expect("failed to spawn psx-disc prefetch thread");

        Self {
            total_sectors,
            tracks,
            region,
            shared,
            worker: Some(worker),
        }
    }
}

fn worker_loop(mut inner: Box<dyn DiscSource>, shared: &(Mutex<SharedState>, Condvar)) {
    let (lock, cvar) = shared;
    let mut buf = [0u8; RAW_SECTOR_BYTES];

    loop {
        enum Job {
            Sbi(Msf),
            Demand(u32),
            Prefetch(u32),
            Exit,
        }

        let job = {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if st.shutdown {
                    break Job::Exit;
                }
                if let Some(msf) = st.sbi_query.take() {
                    break Job::Sbi(msf);
                }
                if let Some(lba) = st.demand_lba.take() {
                    break Job::Demand(lba);
                }
                while st.prefetch_cursor < st.prefetch_end
                    && st.index.contains_key(&st.prefetch_cursor)
                {
                    st.prefetch_cursor = st.prefetch_cursor.saturating_add(1);
                }
                if st.prefetch_cursor < st.prefetch_end {
                    let lba = st.prefetch_cursor;
                    st.prefetch_cursor = st.prefetch_cursor.saturating_add(1);
                    break Job::Prefetch(lba);
                }
                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        };

        match job {
            Job::Exit => break,
            Job::Sbi(msf) => {
                let protected = inner.is_sbi_protected(msf);
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                st.sbi_result = Some(protected);
                cvar.notify_all();
            }
            Job::Demand(lba) => {
                let ok = inner.read_sector(lba, &mut buf);
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                if ok {
                    st.insert(lba, &buf);
                }
                st.demand_result = Some((lba, ok, buf));
                cvar.notify_all();
            }
            Job::Prefetch(lba) => {
                if inner.read_sector(lba, &mut buf) {
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.insert(lba, &buf);
                }
            }
        }
    }
}

impl Drop for AsyncDiscReader {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl DiscSource for AsyncDiscReader {
    fn total_sectors(&self) -> u32 {
        self.total_sectors
    }

    fn track_count(&self) -> u8 {
        self.tracks.len() as u8
    }

    fn track_info(&self, track_num: u8) -> Option<TrackInfo> {
        if track_num == 0 {
            return None;
        }
        self.tracks.get(track_num as usize - 1).copied()
    }

    fn region(&self) -> DiscRegion {
        self.region
    }

    fn read_sector(&mut self, lba: u32, out: &mut [u8; RAW_SECTOR_BYTES]) -> bool {
        if lba >= self.total_sectors {
            return false;
        }
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());

        if st.get(lba, out) {
            st.schedule_prefetch(lba.saturating_add(1), self.total_sectors);
            if st.prefetch_cursor < st.prefetch_end {
                cvar.notify_one();
            }
            return true;
        }

        // Demand miss: enqueue ahead of any prefetch work and wait for worker completion
        st.demand_result = None;
        st.demand_lba = Some(lba);
        st.schedule_prefetch(lba.saturating_add(1), self.total_sectors);
        cvar.notify_all();

        loop {
            if let Some((done_lba, ok, data)) = st.demand_result.take()
                && done_lba == lba
            {
                if ok {
                    out.copy_from_slice(&data);
                }
                return ok;
            }
            st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn is_sbi_protected(&self, msf: Msf) -> bool {
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.sbi_result = None;
        st.sbi_query = Some(msf);
        cvar.notify_all();
        loop {
            if let Some(res) = st.sbi_result.take() {
                return res;
            }
            st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use psx_core::disc::MemoryDisc;
    use std::time::Duration;

    #[test]
    fn async_reader_prefetches_sequentially_and_forwards_sbi() {
        let mut mem = MemoryDisc::build_bootable_psx_iso(&vec![0x3Cu8; 16 * 2048], DiscRegion::Pal);
        let protected_msf = Msf::from_data_lba(16);
        mem.add_sbi_msf(protected_msf);
        let total = mem.total_sectors();

        let mut expected = [0u8; RAW_SECTOR_BYTES];
        assert!(mem.read_sector(20, &mut expected));

        let mut reader = AsyncDiscReader::new(Box::new(mem));
        assert_eq!(reader.total_sectors(), total);
        assert_eq!(reader.region(), DiscRegion::Pal);
        assert!(reader.is_sbi_protected(protected_msf));
        assert!(!reader.is_sbi_protected(Msf::from_data_lba(17)));

        let mut got = [0u8; RAW_SECTOR_BYTES];
        assert!(reader.read_sector(16, &mut got));
        assert_eq!(&got[24..30], b"\x01CD001");

        // Wait briefly for prefetch worker to populate sequential sectors
        thread::sleep(Duration::from_millis(20));
        assert!(reader.read_sector(20, &mut got));
        assert_eq!(got, expected);
        assert!(!reader.read_sector(total + 5, &mut got));
    }
}
