//! Sony PlayStation 1 CD-ROM Controller (`68HC05` sub-CPU, `0x1F80_1800..=0x1F80_1803`).
//!
//! Features:
//! - 4-bank MMIO interface (`HSTS`, `ParamFIFO`, `ResponseFIFO`, `DataFIFO`, `HINTSTS`, `HINTMSK`,
//!   `HCHPCTL`, `HCLRCTL`, and 4-coefficient CD audio volume matrix).
//! - Strict two-stage interrupt queuing (second interrupt & response bytes wait until software
//!   clears the first interrupt in `HINTSTS`).
//! - Accurate 1x (`451,584` cyc/sector) and 2x (`225,792` cyc/sector) sector timing.
//! - Mode 2 Form 2 XA-ADPCM streaming directly into the SPU CD audio mixer without firing `INT1`,
//!   allowing interleaved `.STR` video sectors to stream via `INT1` + `DMA3`.
//! - CD-DA 44.1 kHz playback with auto-pause & report interrupts.
//! - LibCrypt `.sbi` Subchannel Q retention in `GetlocP` and runtime lid open/close disc swap.

pub mod xa;

use crate::disc::{
    DATA_SECTOR_BYTES, DiscSource, Msf, RAW_SECTOR_BYTES, TrackMode, WHOLE_SECTOR_BYTES, to_bcd,
};
use crate::spu::Spu;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use xa::XaDecoder;

/// Master CPU cycles per CD-ROM sector at 1x speed (`33_868_800 / 75 = 451,584`).
pub const CDROM_CYCLES_PER_SECTOR_1X: u64 = 451_584;

/// Master CPU cycles per CD-ROM sector at 2x speed (`33_868_800 / 150 = 225,792`).
pub const CDROM_CYCLES_PER_SECTOR_2X: u64 = 225_792;

/// Typical 68HC05 command acknowledge (`INT3`) latency in CPU cycles (~0.75 ms).
const CMD_ACK_DELAY_CYCLES: u64 = 25_000;

/// Typical second-stage (`INT2`) completion latency for Seek / Init / GetID / Pause / Stop (~1.5 ms).
const CMD_SECOND_STAGE_DELAY_CYCLES: u64 = 50_000;

const FIFO_CAP: usize = 16;
const MAX_PENDING_INTS: usize = 4;

fn alloc_sector_buf() -> Box<[u8; RAW_SECTOR_BYTES]> {
    match vec![0u8; RAW_SECTOR_BYTES].into_boxed_slice().try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("sector buffer allocation matches RAW_SECTOR_BYTES"),
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct PendingInterrupt {
    irq_code: u8,
    resp: [u8; FIFO_CAP],
    resp_len: u8,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
enum DriveState {
    #[default]
    Idle = 0,
    Seeking = 1,
    Reading = 2,
    Playing = 3,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
enum CmdStage {
    #[default]
    None = 0,
    Ack = 1,
    Complete = 2,
}

/// Complete PlayStation 1 CD-ROM controller state.
pub struct CdRom {
    disc: Option<Box<dyn DiscSource>>,

    index: u8,
    irq_enable: u8,
    irq_flags: u8,
    irq2_raised: bool,

    param_fifo: [u8; FIFO_CAP],
    param_len: u8,

    resp_fifo: [u8; FIFO_CAP],
    resp_len: u8,
    resp_pos: u8,

    /// Two-stage interrupt FIFO: holds `INT2`/`INT1`/`INT4`/`INT5` until previous INT is cleared.
    pending_ints: [PendingInterrupt; MAX_PENDING_INTS],
    pending_int_len: u8,

    /// Active command currently executing on the 68HC05 sub-CPU.
    active_cmd: u8,
    active_params: [u8; FIFO_CAP],
    active_param_len: u8,
    cmd_stage: CmdStage,

    /// Drive status & positioning.
    drive_state: DriveState,
    motor_on: bool,
    shell_open: bool,
    shell_open_latch: bool,
    mode: u8,
    filter_file: u8,
    filter_channel: u8,
    muted: bool,
    adpcm_muted: bool,
    xa_playing: bool,

    cur_lba: u32,
    seek_target_lba: u32,
    seek_pending: bool,
    play_step: i32,

    /// Last valid header+subheader (`GetlocL`) and Subchannel Q (`GetlocP`).
    last_loc_l: [u8; 8],
    last_loc_l_valid: bool,
    last_loc_p: [u8; 8],

    /// Active staged raw sector & `DataFIFO` exposed on `0x1F80_1802` / `DMA3`.
    staged_sector: Box<[u8; RAW_SECTOR_BYTES]>,
    data_fifo: Box<[u8; RAW_SECTOR_BYTES]>,
    data_fifo_pos: usize,
    data_fifo_len: usize,
    bfrd_active: bool,

    /// 4-coefficient CD audio stereo volume matrix (pending + active latched values).
    vol_next: [u8; 4], // [LL, LR, RL, RR]
    vol_active: [u8; 4], // [LL, LR, RL, RR]

    /// XA-ADPCM decoder and 28-tap zigzag resampler.
    xa: XaDecoder,

    /// Pending scheduler delays consumed by `System::sync_bus_scheduler_requests`.
    pending_cmd_delay: Option<u64>,
    pending_sector_delay: Option<u64>,
    cancel_sector_event: bool,

    /// Configurable data-only CD-ROM read speedup multiplier (`1..=10`; never applied to XA/CD-DA).
    read_speedup: u8,
    /// GameDB flag suppressing data speedup while streaming interleaved XA/STR real-time sectors.
    disable_speedup_on_xa_str: bool,
    /// Latched while the current read stream is delivering XA/STR real-time sectors.
    xa_str_stream_active: bool,
}

/// Serializable snapshot of `CdRom` state (excludes host `DiscSource` file handles).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CdRomSnapshot {
    pub index: u8,
    pub irq_enable: u8,
    pub irq_flags: u8,
    pub irq2_raised: bool,
    pub param_fifo: [u8; FIFO_CAP],
    pub param_len: u8,
    pub resp_fifo: [u8; FIFO_CAP],
    pub resp_len: u8,
    pub resp_pos: u8,
    pending_ints: [PendingInterrupt; MAX_PENDING_INTS],
    pending_int_len: u8,
    active_cmd: u8,
    active_params: [u8; FIFO_CAP],
    active_param_len: u8,
    cmd_stage: CmdStage,
    drive_state: DriveState,
    motor_on: bool,
    shell_open: bool,
    shell_open_latch: bool,
    mode: u8,
    filter_file: u8,
    filter_channel: u8,
    muted: bool,
    adpcm_muted: bool,
    xa_playing: bool,
    cur_lba: u32,
    seek_target_lba: u32,
    seek_pending: bool,
    play_step: i32,
    last_loc_l: [u8; 8],
    last_loc_l_valid: bool,
    last_loc_p: [u8; 8],
    staged_sector: Vec<u8>,
    data_fifo: Vec<u8>,
    data_fifo_pos: usize,
    data_fifo_len: usize,
    bfrd_active: bool,
    vol_next: [u8; 4],
    vol_active: [u8; 4],
    xa: XaDecoder,
}

impl Default for CdRom {
    fn default() -> Self {
        Self::new()
    }
}

impl CdRom {
    #[must_use]
    pub fn new() -> Self {
        Self {
            disc: None,
            index: 0,
            irq_enable: 0,
            irq_flags: 0,
            irq2_raised: false,
            param_fifo: [0; FIFO_CAP],
            param_len: 0,
            resp_fifo: [0; FIFO_CAP],
            resp_len: 0,
            resp_pos: 0,
            pending_ints: [PendingInterrupt::default(); MAX_PENDING_INTS],
            pending_int_len: 0,
            active_cmd: 0,
            active_params: [0; FIFO_CAP],
            active_param_len: 0,
            cmd_stage: CmdStage::None,
            drive_state: DriveState::Idle,
            motor_on: false,
            shell_open: true,
            shell_open_latch: true,
            mode: 0,
            filter_file: 0,
            filter_channel: 0,
            muted: false,
            adpcm_muted: false,
            xa_playing: false,
            cur_lba: 0,
            seek_target_lba: 0,
            seek_pending: false,
            play_step: 1,
            last_loc_l: [0; 8],
            last_loc_l_valid: false,
            last_loc_p: [0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00],
            staged_sector: alloc_sector_buf(),
            data_fifo: alloc_sector_buf(),
            data_fifo_pos: 0,
            data_fifo_len: 0,
            bfrd_active: false,
            vol_next: [0x80, 0x00, 0x00, 0x80],
            vol_active: [0x80, 0x00, 0x00, 0x80],
            xa: XaDecoder::new(),
            pending_cmd_delay: None,
            pending_sector_delay: None,
            cancel_sector_event: false,
            read_speedup: 1,
            disable_speedup_on_xa_str: false,
            xa_str_stream_active: false,
        }
    }

    /// Configures data-only CD-ROM read speedup (`1..=10`). Never accelerates XA-ADPCM or CD-DA.
    #[inline]
    pub fn set_read_speedup(&mut self, speedup: u8) {
        self.read_speedup = speedup.clamp(1, 10);
    }

    #[inline(always)]
    #[must_use]
    pub const fn read_speedup(&self) -> u8 {
        self.read_speedup
    }

    /// Suppresses data read speedup during interleaved XA/STR streams (from GameDB).
    #[inline]
    pub fn set_disable_speedup_on_xa_str(&mut self, disable: bool) {
        self.disable_speedup_on_xa_str = disable;
    }

    /// Inserts a disc before boot (lid closed cleanly, no shell-open latch).
    pub fn insert_disc_initial(&mut self, disc: Box<dyn DiscSource>) {
        self.disc = Some(disc);
        self.shell_open = false;
        self.shell_open_latch = false;
        self.motor_on = true;
        self.cur_lba = 0;
        self.seek_target_lba = 0;
        self.seek_pending = false;
        self.update_subq_for_lba(0);
    }

    /// Opens the CD lid and ejects the current disc at runtime (sets `STAT.4` Shell Open).
    pub fn eject_disc(&mut self) {
        self.disc = None;
        self.shell_open = true;
        self.shell_open_latch = true;
        self.motor_on = false;
        self.xa_playing = false;
        self.xa_str_stream_active = false;
        self.drive_state = DriveState::Idle;
        self.cancel_sector_event = true;
        self.pending_sector_delay = None;
    }

    /// Inserts a new disc at runtime after an eject (closes lid while keeping `shell_open_latch`
    /// set until software polls `Getstat`/`Init`, matching real PS1 disc-swap detection).
    pub fn insert_disc_swap(&mut self, disc: Box<dyn DiscSource>) {
        self.disc = Some(disc);
        self.shell_open = false;
        self.shell_open_latch = true;
        self.motor_on = true;
        self.cur_lba = 0;
        self.seek_target_lba = 0;
        self.seek_pending = false;
        self.xa.reset();
        self.update_subq_for_lba(0);
    }

    #[must_use]
    pub fn has_disc(&self) -> bool {
        self.disc.is_some()
    }

    #[inline(always)]
    pub fn take_irq2(&mut self) -> bool {
        let raised = self.irq2_raised;
        self.irq2_raised = false;
        raised
    }

    #[inline(always)]
    pub fn take_cmd_delay(&mut self) -> Option<u64> {
        self.pending_cmd_delay.take()
    }

    #[inline(always)]
    pub fn take_sector_delay(&mut self) -> Option<u64> {
        self.pending_sector_delay.take()
    }

    #[inline(always)]
    pub fn take_cancel_sector_event(&mut self) -> bool {
        let c = self.cancel_sector_event;
        self.cancel_sector_event = false;
        c
    }

    #[inline(always)]
    #[must_use]
    pub fn has_schedule_update(&self) -> bool {
        self.pending_cmd_delay.is_some()
            || self.pending_sector_delay.is_some()
            || self.cancel_sector_event
    }

    #[inline]
    fn stat_byte(&self) -> u8 {
        let mut st = 0u8;
        if self.motor_on && !self.shell_open && self.disc.is_some() {
            st |= 0x02;
        }
        if self.shell_open || self.shell_open_latch {
            st |= 0x10;
        }
        match self.drive_state {
            DriveState::Idle => {}
            DriveState::Seeking => st |= 0x40,
            DriveState::Reading => st |= 0x20,
            DriveState::Playing => st |= 0x80,
        }
        st
    }

    #[inline]
    fn base_sector_period_cycles(&self) -> u64 {
        if (self.mode & 0x80) != 0 {
            CDROM_CYCLES_PER_SECTOR_2X
        } else {
            CDROM_CYCLES_PER_SECTOR_1X
        }
    }

    #[inline]
    fn sector_period_cycles(&self, allow_speedup: bool) -> u64 {
        let base = self.base_sector_period_cycles();
        let xa_mode_on = (self.mode & 0x40) != 0;
        let suppressed = !allow_speedup
            || self.read_speedup <= 1
            || self.drive_state != DriveState::Reading
            || self.xa_playing
            || (self.disable_speedup_on_xa_str && (self.xa_str_stream_active || xa_mode_on));
        if suppressed {
            base
        } else {
            (base / u64::from(self.read_speedup)).max(1_024)
        }
    }

    /// Strict two-stage interrupt queue: delivers immediately if `HINTSTS[2:0] == 0`,
    /// otherwise holds the interrupt and its response bytes until software clears `HINTSTS`.
    fn queue_interrupt(&mut self, irq_code: u8, resp: &[u8]) {
        if (self.irq_flags & 0x07) == 0 && self.pending_int_len == 0 {
            self.deliver_interrupt_now(irq_code, resp);
        } else {
            let mut entry = PendingInterrupt {
                irq_code: irq_code & 0x07,
                resp: [0; FIFO_CAP],
                resp_len: resp.len().min(FIFO_CAP) as u8,
            };
            let n = entry.resp_len as usize;
            entry.resp[..n].copy_from_slice(&resp[..n]);

            if (self.pending_int_len as usize) < MAX_PENDING_INTS {
                self.pending_ints[self.pending_int_len as usize] = entry;
                self.pending_int_len += 1;
            } else {
                // Bounded FIFO: replace newest slot rather than growing unboundedly
                self.pending_ints[MAX_PENDING_INTS - 1] = entry;
            }
        }
    }

    fn deliver_interrupt_now(&mut self, irq_code: u8, resp: &[u8]) {
        self.resp_len = resp.len().min(FIFO_CAP) as u8;
        self.resp_pos = 0;
        let n = self.resp_len as usize;
        self.resp_fifo[..n].copy_from_slice(&resp[..n]);
        self.irq_flags = (self.irq_flags & !0x07) | (irq_code & 0x07);
        if (self.irq_flags & self.irq_enable & 0x1F) != 0 {
            self.irq2_raised = true;
        }
    }

    fn promote_next_pending_interrupt(&mut self) {
        if (self.irq_flags & 0x07) != 0 || self.pending_int_len == 0 {
            return;
        }
        let next = self.pending_ints[0];
        let count = self.pending_int_len as usize;
        for i in 1..count {
            self.pending_ints[i - 1] = self.pending_ints[i];
        }
        self.pending_int_len -= 1;
        let len = next.resp_len as usize;
        self.deliver_interrupt_now(next.irq_code, &next.resp[..len]);
    }

    /// Updates `last_loc_p` (Subchannel Q) for `lba`, retaining the previous valid Q on
    /// `.sbi` LibCrypt-protected sectors (exact hardware CRC-failure behavior).
    fn update_subq_for_lba(&mut self, lba: u32) {
        let Some(disc) = self.disc.as_ref() else {
            return;
        };
        let abs_msf = Msf::from_data_lba(lba);
        if disc.is_sbi_protected(abs_msf) {
            return;
        }
        let track = disc.track_for_lba(lba);
        let rel_lba = lba.saturating_sub(track.start_lba);
        let rel_msf = Msf::from_abs_sector(rel_lba);
        let (rm, rs, rf) = rel_msf.to_bcd();
        let (am, as_, af) = abs_msf.to_bcd();
        self.last_loc_p = [
            to_bcd(track.number),
            0x01, // INDEX 01
            rm,
            rs,
            rf,
            am,
            as_,
            af,
        ];
    }

    // ========================================================================
    // 4-Bank MMIO Interface (`0x1F80_1800..=0x1F80_1803`)
    // ========================================================================

    #[must_use]
    pub fn status_byte(&self) -> u8 {
        let mut st = self.index & 0x03;
        if self.xa_playing {
            st |= 1 << 2; // ADPBUSY
        }
        if self.param_len == 0 {
            st |= 1 << 3; // PRMEMPT
        }
        if (self.param_len as usize) < FIFO_CAP {
            st |= 1 << 4; // PRMWRDY
        }
        if self.resp_pos < self.resp_len {
            st |= 1 << 5; // RSLRRDY
        }
        if self.data_fifo_pos < self.data_fifo_len {
            st |= 1 << 6; // DRQSTS
        }
        if self.cmd_stage == CmdStage::Ack {
            st |= 1 << 7; // BUSYSTS
        }
        st
    }

    pub fn read8(&mut self, phys: u32) -> u8 {
        match phys & 3 {
            0 => self.status_byte(),
            1 => {
                // ResponseFIFO is readable across all 4 index banks
                if self.resp_pos < self.resp_len {
                    let b = self.resp_fifo[self.resp_pos as usize];
                    self.resp_pos += 1;
                    b
                } else {
                    0
                }
            }
            2 => self.read_data_byte(),
            3 => match self.index & 1 {
                0 => self.irq_enable | 0xE0,
                _ => self.irq_flags | 0xE0,
            },
            _ => unreachable!(),
        }
    }

    /// Reads 1 byte from the active sector `DataFIFO` (`0x1F80_1802`).
    #[inline]
    pub fn read_data_byte(&mut self) -> u8 {
        if self.data_fifo_pos < self.data_fifo_len {
            let b = self.data_fifo[self.data_fifo_pos];
            self.data_fifo_pos += 1;
            b
        } else if self.data_fifo_len > 0 {
            // Hardware repeats last buffer byte (offset -8/-4) if over-read
            self.data_fifo[self.data_fifo_len.saturating_sub(4)]
        } else {
            0
        }
    }

    /// Reads 1 little-endian 32-bit word from `DataFIFO` for `DMA3` (`CDROM -> RAM`).
    #[inline]
    pub fn read_dma_word(&mut self) -> u32 {
        let b0 = self.read_data_byte();
        let b1 = self.read_data_byte();
        let b2 = self.read_data_byte();
        let b3 = self.read_data_byte();
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    pub fn write8(&mut self, phys: u32, val: u8) {
        match phys & 3 {
            0 => self.index = val & 0x03,
            1 => match self.index & 3 {
                0 => self.start_command(val),
                3 => self.vol_next[3] = val, // Right-CD -> Right-SPU
                _ => {}
            },
            2 => match self.index & 3 {
                0 => {
                    if (self.param_len as usize) < FIFO_CAP {
                        self.param_fifo[self.param_len as usize] = val;
                        self.param_len += 1;
                    }
                }
                1 => {
                    self.irq_enable = val & 0x1F;
                    if (self.irq_flags & self.irq_enable & 0x1F) != 0 {
                        self.irq2_raised = true;
                    }
                }
                2 => self.vol_next[0] = val, // Left-CD -> Left-SPU
                3 => self.vol_next[2] = val, // Right-CD -> Left-SPU
                _ => unreachable!(),
            },
            3 => match self.index & 3 {
                0 => {
                    // HCHPCTL: bit 7 = BFRD (Want Data)
                    let want_data = (val & 0x80) != 0;
                    if want_data {
                        if !self.bfrd_active || self.data_fifo_pos >= self.data_fifo_len {
                            self.load_data_fifo_from_staged();
                        }
                        self.bfrd_active = true;
                    } else {
                        self.bfrd_active = false;
                        self.data_fifo_pos = 0;
                        self.data_fifo_len = 0;
                    }
                }
                1 => {
                    // HCLRCTL: write-1-to-ack HINTSTS bits 0..4; bit 6 clears ParamFIFO
                    self.irq_flags &= !(val & 0x1F);
                    if (val & 0x40) != 0 {
                        self.param_len = 0;
                    }
                    self.promote_next_pending_interrupt();
                }
                2 => self.vol_next[1] = val, // Left-CD -> Right-SPU
                3 => {
                    // ADPCTL: bit 0 = Mute ADPCM, bit 5 = Apply latched audio volume matrix
                    self.adpcm_muted = (val & 0x01) != 0;
                    if (val & 0x20) != 0 {
                        self.vol_active = self.vol_next;
                    }
                }
                _ => unreachable!(),
            },
            _ => unreachable!(),
        }
    }

    fn load_data_fifo_from_staged(&mut self) {
        if (self.mode & 0x20) != 0 {
            // Whole sector (2340 bytes starting at offset 12, skipping 12-byte sync)
            self.data_fifo[..WHOLE_SECTOR_BYTES]
                .copy_from_slice(&self.staged_sector[12..12 + WHOLE_SECTOR_BYTES]);
            self.data_fifo_pos = 0;
            self.data_fifo_len = WHOLE_SECTOR_BYTES;
        } else {
            // User data only (2048 bytes starting at offset 24 for Mode 2 Form 1, or offset 16 for Mode 1)
            let data_off = if self.staged_sector[15] == 0x01 {
                16
            } else {
                24
            };
            self.data_fifo[..DATA_SECTOR_BYTES]
                .copy_from_slice(&self.staged_sector[data_off..data_off + DATA_SECTOR_BYTES]);
            self.data_fifo_pos = 0;
            self.data_fifo_len = DATA_SECTOR_BYTES;
        }
    }

    fn start_command(&mut self, cmd: u8) {
        self.active_cmd = cmd;
        self.active_params = self.param_fifo;
        self.active_param_len = self.param_len;
        self.param_len = 0;
        self.cmd_stage = CmdStage::Ack;
        self.pending_cmd_delay = Some(CMD_ACK_DELAY_CYCLES);
    }

    // ========================================================================
    // Scheduler Event Handlers (`EventKind::CdRomIrq` & `EventKind::CdRomSector`)
    // ========================================================================

    /// Advances the 68HC05 command state machine (`Ack` -> `INT3`, `Complete` -> `INT2`/`INT5`).
    pub fn on_cmd_event(&mut self) {
        match self.cmd_stage {
            CmdStage::None => {}
            CmdStage::Ack => self.execute_cmd_ack(),
            CmdStage::Complete => self.execute_cmd_complete(),
        }
    }

    fn schedule_second_stage(&mut self, delay: u64) {
        self.cmd_stage = CmdStage::Complete;
        self.pending_cmd_delay = Some(delay);
    }

    fn execute_cmd_ack(&mut self) {
        let cmd = self.active_cmd;
        let params = self.active_params;
        let plen = self.active_param_len;
        self.cmd_stage = CmdStage::None;

        match cmd {
            // 0x01 Getstat: returns STAT and clears Shell-Open latch if lid is closed
            0x01 => {
                let st = self.stat_byte();
                if !self.shell_open {
                    self.shell_open_latch = false;
                }
                self.queue_interrupt(3, &[st]);
            }
            // 0x02 Setloc(amm, ass, asect)
            0x02 => {
                if plen >= 3
                    && let Some(msf) = Msf::from_bcd(params[0], params[1], params[2])
                {
                    self.seek_target_lba = msf.to_data_lba();
                    self.seek_pending = true;
                    self.queue_interrupt(3, &[self.stat_byte()]);
                } else {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x10]);
                }
            }
            // 0x03 Play([track_bcd])
            0x03 => {
                if self.disc.is_none() || self.shell_open {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                    return;
                }
                if plen >= 1 && params[0] != 0 {
                    if let Some(track_num) = crate::disc::from_bcd(params[0])
                        && let Some(info) = self.disc.as_ref().and_then(|d| d.track_info(track_num))
                    {
                        self.cur_lba = info.start_lba;
                        self.seek_pending = false;
                    }
                } else if self.seek_pending {
                    self.cur_lba = self.seek_target_lba;
                    self.seek_pending = false;
                }
                self.motor_on = true;
                self.drive_state = DriveState::Playing;
                self.play_step = 1;
                self.xa_playing = false;
                self.queue_interrupt(3, &[self.stat_byte()]);
                self.pending_sector_delay = Some(CDROM_CYCLES_PER_SECTOR_1X);
            }
            // 0x04 Forward / 0x05 Backward (CD-DA fast scan)
            0x04 => {
                self.play_step = 8;
                self.queue_interrupt(3, &[self.stat_byte()]);
            }
            0x05 => {
                self.play_step = -8;
                self.queue_interrupt(3, &[self.stat_byte()]);
            }
            // 0x06 ReadN / 0x1B ReadS
            0x06 | 0x1B => {
                if self.disc.is_none() || self.shell_open {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                    return;
                }
                if self.seek_pending {
                    self.cur_lba = self.seek_target_lba;
                    self.seek_pending = false;
                }
                self.motor_on = true;
                self.drive_state = DriveState::Reading;
                self.xa_playing = false;
                self.xa_str_stream_active = false;
                self.queue_interrupt(3, &[self.stat_byte()]);
                self.pending_sector_delay = Some(self.sector_period_cycles(true));
            }
            // 0x07 MotorOn
            0x07 => {
                let st = self.stat_byte();
                self.motor_on = !self.shell_open && self.disc.is_some();
                self.queue_interrupt(3, &[st]);
                self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
            }
            // 0x08 Stop
            0x08 => {
                let st = self.stat_byte();
                self.drive_state = DriveState::Idle;
                self.motor_on = false;
                self.xa_playing = false;
                self.cur_lba = 0;
                self.cancel_sector_event = true;
                self.pending_sector_delay = None;
                self.queue_interrupt(3, &[st]);
                self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
            }
            // 0x09 Pause
            0x09 => {
                let st = self.stat_byte();
                self.drive_state = DriveState::Idle;
                self.xa_playing = false;
                self.cancel_sector_event = true;
                self.pending_sector_delay = None;
                self.queue_interrupt(3, &[st]);
                self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
            }
            // 0x0A Init
            0x0A => {
                let st = self.stat_byte();
                self.drive_state = DriveState::Idle;
                self.mode = 0;
                self.filter_file = 0;
                self.filter_channel = 0;
                self.xa_playing = false;
                self.xa.reset();
                self.motor_on = !self.shell_open && self.disc.is_some();
                if !self.shell_open {
                    self.shell_open_latch = false;
                }
                self.cancel_sector_event = true;
                self.pending_sector_delay = None;
                self.queue_interrupt(3, &[st]);
                self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
            }
            // 0x0B Mute / 0x0C Demute
            0x0B => {
                self.muted = true;
                self.queue_interrupt(3, &[self.stat_byte()]);
            }
            0x0C => {
                self.muted = false;
                self.queue_interrupt(3, &[self.stat_byte()]);
            }
            // 0x0D Setfilter(file, channel)
            0x0D => {
                if plen >= 2 {
                    self.filter_file = params[0];
                    self.filter_channel = params[1];
                }
                self.queue_interrupt(3, &[self.stat_byte()]);
            }
            // 0x0E Setmode(mode)
            0x0E => {
                if plen >= 1 {
                    self.mode = params[0];
                }
                self.queue_interrupt(3, &[self.stat_byte()]);
            }
            // 0x0F Getparam
            0x0F => {
                self.queue_interrupt(
                    3,
                    &[
                        self.stat_byte(),
                        self.mode,
                        0x00,
                        self.filter_file,
                        self.filter_channel,
                    ],
                );
            }
            // 0x10 GetlocL
            0x10 => {
                if self.last_loc_l_valid {
                    let resp = self.last_loc_l;
                    self.queue_interrupt(3, &resp);
                } else {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                }
            }
            // 0x11 GetlocP
            0x11 => {
                if self.disc.is_none() || self.shell_open {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                } else {
                    let resp = self.last_loc_p;
                    self.queue_interrupt(3, &resp);
                }
            }
            // 0x12 SetSession(session)
            0x12 => {
                self.queue_interrupt(3, &[self.stat_byte()]);
                self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
            }
            // 0x13 GetTN
            0x13 => {
                if let Some(disc) = self.disc.as_ref()
                    && !self.shell_open
                {
                    let last = to_bcd(disc.track_count().max(1));
                    self.queue_interrupt(3, &[self.stat_byte(), 0x01, last]);
                } else {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                }
            }
            // 0x14 GetTD(track_bcd)
            0x14 => {
                if let Some(disc) = self.disc.as_ref()
                    && !self.shell_open
                {
                    let track_bcd = if plen >= 1 { params[0] } else { 0 };
                    if track_bcd == 0 {
                        let end_msf = Msf::from_data_lba(disc.total_sectors());
                        let (m, s, _) = end_msf.to_bcd();
                        self.queue_interrupt(3, &[self.stat_byte(), m, s]);
                    } else if let Some(tnum) = crate::disc::from_bcd(track_bcd)
                        && let Some(info) = disc.track_info(tnum)
                    {
                        let start_msf = Msf::from_data_lba(info.start_lba);
                        let (m, s, _) = start_msf.to_bcd();
                        self.queue_interrupt(3, &[self.stat_byte(), m, s]);
                    } else {
                        self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x10]);
                    }
                } else {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                }
            }
            // 0x15 SeekL (Data Seek) / 0x16 SeekP (Audio Seek)
            0x15 | 0x16 => {
                if self.disc.is_none() || self.shell_open {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                    return;
                }
                self.drive_state = DriveState::Seeking;
                self.xa_playing = false;
                self.cancel_sector_event = true;
                self.pending_sector_delay = None;
                self.queue_interrupt(3, &[self.stat_byte()]);
                self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
            }
            // 0x19 Test(subfunction)
            0x19 => {
                let sub = if plen >= 1 { params[0] } else { 0 };
                match sub {
                    // 0x20: CD-ROM BIOS version date (1997-01-10, vC2)
                    0x20 => self.queue_interrupt(3, &[0x97, 0x01, 0x10, 0xC2]),
                    // 0x04 / 0x05: SCEx counters
                    0x04 => self.queue_interrupt(3, &[self.stat_byte()]),
                    0x05 => self.queue_interrupt(3, &[0x00, 0x00]),
                    _ => self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x10]),
                }
            }
            // 0x1A GetID
            0x1A => {
                self.queue_interrupt(3, &[self.stat_byte()]);
                self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
            }
            // 0x1C Reset
            0x1C => {
                self.drive_state = DriveState::Idle;
                self.mode = 0;
                self.xa_playing = false;
                self.cancel_sector_event = true;
                self.pending_sector_delay = None;
                self.queue_interrupt(3, &[self.stat_byte()]);
            }
            // 0x1E ReadTOC
            0x1E => {
                if self.disc.is_none() || self.shell_open {
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                } else {
                    self.queue_interrupt(3, &[self.stat_byte()]);
                    self.schedule_second_stage(CMD_SECOND_STAGE_DELAY_CYCLES);
                }
            }
            // Unsupported/invalid command -> INT5 Invalid Command (0x40)
            _ => {
                self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x40]);
            }
        }
    }

    fn execute_cmd_complete(&mut self) {
        let cmd = self.active_cmd;
        self.cmd_stage = CmdStage::None;

        match cmd {
            0x07 | 0x08 | 0x09 | 0x0A | 0x12 | 0x1E => {
                self.queue_interrupt(2, &[self.stat_byte()]);
            }
            0x15 | 0x16 => {
                self.cur_lba = self.seek_target_lba;
                self.seek_pending = false;
                self.drive_state = DriveState::Idle;
                self.update_subq_for_lba(self.cur_lba);
                if cmd == 0x15 {
                    let mut tmp = [0u8; RAW_SECTOR_BYTES];
                    if let Some(disc) = self.disc.as_mut()
                        && disc.read_sector(self.cur_lba, &mut tmp)
                    {
                        self.last_loc_l.copy_from_slice(&tmp[12..20]);
                        self.last_loc_l_valid = true;
                    }
                }
                self.queue_interrupt(2, &[self.stat_byte()]);
            }
            0x1A => {
                if self.shell_open || self.disc.is_none() {
                    self.queue_interrupt(5, &[0x11, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                } else if let Some(disc) = self.disc.as_ref() {
                    let is_audio = disc
                        .track_info(1)
                        .is_some_and(|t| t.mode == TrackMode::Audio);
                    if is_audio {
                        self.queue_interrupt(5, &[0x0A, 0x90, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
                    } else {
                        let r = disc.region().id_bytes();
                        self.queue_interrupt(2, &[0x02, 0x00, 0x20, 0x00, r[0], r[1], r[2], r[3]]);
                    }
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn apply_volume_matrix(&self, l: i16, r: i16) -> (i16, i16) {
        if self.muted {
            return (0, 0);
        }
        let ll = i32::from(self.vol_active[0]);
        let lr = i32::from(self.vol_active[1]);
        let rl = i32::from(self.vol_active[2]);
        let rr = i32::from(self.vol_active[3]);
        let out_l = ((i32::from(l) * ll + i32::from(r) * rl) >> 7).clamp(-32_768, 32_767) as i16;
        let out_r = ((i32::from(l) * lr + i32::from(r) * rr) >> 7).clamp(-32_768, 32_767) as i16;
        (out_l, out_r)
    }

    /// Processes one sector tick (`EventKind::CdRomSector`) for active `ReadN`/`ReadS` or `Play`,
    /// returning the delay until the next sector event (or `None` if stopped/paused).
    pub fn on_sector_event(&mut self, spu: &mut Spu) -> Option<u64> {
        if self.shell_open || self.disc.is_none() {
            self.drive_state = DriveState::Idle;
            self.xa_playing = false;
            return None;
        }

        match self.drive_state {
            DriveState::Reading => {
                let lba = self.cur_lba;
                let mut raw = [0u8; RAW_SECTOR_BYTES];
                let ok = self
                    .disc
                    .as_mut()
                    .is_some_and(|d| d.read_sector(lba, &mut raw));
                if !ok {
                    self.drive_state = DriveState::Idle;
                    self.xa_playing = false;
                    self.queue_interrupt(5, &[self.stat_byte() | 0x01, 0x80]);
                    return None;
                }

                self.update_subq_for_lba(lba);
                self.last_loc_l.copy_from_slice(&raw[12..20]);
                self.last_loc_l_valid = true;
                self.cur_lba = lba.saturating_add(1);

                // Check Mode 2 Form 2 XA-ADPCM audio routing (`Setmode.6` enabled)
                let xa_enabled = (self.mode & 0x40) != 0;
                let xa_filter_enabled = (self.mode & 0x08) != 0;
                let is_mode2 = raw[15] == 0x02;
                let submode = raw[18];
                let is_realtime = is_mode2 && (submode & 0x40) != 0;
                let is_xa_audio = is_mode2
                    && (submode & 0x20) != 0
                    && (submode & 0x40) != 0
                    && (submode & 0x04) != 0;
                let is_str_video = is_mode2 && is_realtime && (submode & 0x02) != 0;
                if is_xa_audio || is_str_video {
                    self.xa_str_stream_active = true;
                } else if !is_realtime {
                    self.xa_str_stream_active = false;
                }

                if xa_enabled && is_xa_audio {
                    let filter_match = !xa_filter_enabled
                        || (raw[16] == self.filter_file && raw[17] == self.filter_channel);
                    if filter_match {
                        self.xa_playing = true;
                        let coding_info = raw[19];
                        let vol = self.vol_active;
                        let muted = self.muted || self.adpcm_muted;
                        self.xa.decode_sector(&raw[24..2348], coding_info, |l, r| {
                            if muted {
                                spu.push_cd_audio_sample(0, 0);
                            } else {
                                let out_l = ((i32::from(l) * i32::from(vol[0])
                                    + i32::from(r) * i32::from(vol[2]))
                                    >> 7)
                                    .clamp(-32_768, 32_767)
                                    as i16;
                                let out_r = ((i32::from(l) * i32::from(vol[1])
                                    + i32::from(r) * i32::from(vol[3]))
                                    >> 7)
                                    .clamp(-32_768, 32_767)
                                    as i16;
                                spu.push_cd_audio_sample(out_l, out_r);
                            }
                        });
                    }
                    // XA audio sectors do NOT fire INT1 and NEVER receive data speedup!
                    return Some(self.sector_period_cycles(false));
                }

                // Data / STR Video sector -> stage sector and emit INT1!
                self.xa_playing = false;
                self.staged_sector.copy_from_slice(&raw);
                self.queue_interrupt(1, &[self.stat_byte()]);
                Some(self.sector_period_cycles(!is_str_video && !is_realtime))
            }
            DriveState::Playing => {
                let lba = self.cur_lba;
                let (total_sectors, cur_track) = {
                    let Some(disc) = self.disc.as_ref() else {
                        self.drive_state = DriveState::Idle;
                        return None;
                    };
                    (disc.total_sectors(), disc.track_for_lba(lba))
                };

                if lba >= total_sectors {
                    self.drive_state = DriveState::Idle;
                    self.queue_interrupt(4, &[self.stat_byte()]); // INT4 DataEnd
                    return None;
                }

                let mut raw = [0u8; RAW_SECTOR_BYTES];
                let ok = self
                    .disc
                    .as_mut()
                    .is_some_and(|d| d.read_sector(lba, &mut raw));
                if !ok {
                    self.drive_state = DriveState::Idle;
                    self.queue_interrupt(4, &[self.stat_byte()]);
                    return None;
                }

                self.update_subq_for_lba(lba);

                // Stream 588 stereo 16-bit PCM samples (2352 bytes) into SPU CD audio FIFO
                let mut peak_l = 0i16;
                let mut peak_r = 0i16;
                for frame in raw.as_chunks::<4>().0 {
                    let l = i16::from_le_bytes([frame[0], frame[1]]);
                    let r = i16::from_le_bytes([frame[2], frame[3]]);
                    peak_l = peak_l.max(l.saturating_abs());
                    peak_r = peak_r.max(r.saturating_abs());
                    let (ml, mr) = self.apply_volume_matrix(l, r);
                    spu.push_cd_audio_sample(ml, mr);
                }

                // Emit CD-DA Report interrupt (`Setmode.2`) once every ~16 sectors
                if (self.mode & 0x04) != 0 && (lba & 0x0F) == 0 {
                    let use_rel = (lba & 0x10) != 0;
                    let q = self.last_loc_p;
                    let (mm, ss, ff) = if use_rel {
                        (q[2], q[3] | 0x80, q[4])
                    } else {
                        (q[5], q[6], q[7])
                    };
                    let peak = if use_rel {
                        (peak_r as u16) | 0x8000
                    } else {
                        peak_l as u16 & 0x7FFF
                    };
                    let [plo, phi] = peak.to_le_bytes();
                    self.queue_interrupt(1, &[self.stat_byte(), q[0], q[1], mm, ss, ff, plo, phi]);
                }

                let next_lba = (lba as i64 + i64::from(self.play_step)).max(0) as u32;
                let autopause = (self.mode & 0x02) != 0;
                if autopause {
                    let track_end = cur_track.start_lba.saturating_add(cur_track.length_sectors);
                    if next_lba >= track_end {
                        self.cur_lba = track_end;
                        self.drive_state = DriveState::Idle;
                        self.queue_interrupt(4, &[self.stat_byte()]);
                        return None;
                    }
                }

                self.cur_lba = next_lba;
                Some(CDROM_CYCLES_PER_SECTOR_1X)
            }
            DriveState::Idle | DriveState::Seeking => None,
        }
    }

    // ========================================================================
    // Save-State Snapshot Helpers
    // ========================================================================

    #[must_use]
    pub fn snapshot(&self) -> CdRomSnapshot {
        CdRomSnapshot {
            index: self.index,
            irq_enable: self.irq_enable,
            irq_flags: self.irq_flags,
            irq2_raised: self.irq2_raised,
            param_fifo: self.param_fifo,
            param_len: self.param_len,
            resp_fifo: self.resp_fifo,
            resp_len: self.resp_len,
            resp_pos: self.resp_pos,
            pending_ints: self.pending_ints,
            pending_int_len: self.pending_int_len,
            active_cmd: self.active_cmd,
            active_params: self.active_params,
            active_param_len: self.active_param_len,
            cmd_stage: self.cmd_stage,
            drive_state: self.drive_state,
            motor_on: self.motor_on,
            shell_open: self.shell_open,
            shell_open_latch: self.shell_open_latch,
            mode: self.mode,
            filter_file: self.filter_file,
            filter_channel: self.filter_channel,
            muted: self.muted,
            adpcm_muted: self.adpcm_muted,
            xa_playing: self.xa_playing,
            cur_lba: self.cur_lba,
            seek_target_lba: self.seek_target_lba,
            seek_pending: self.seek_pending,
            play_step: self.play_step,
            last_loc_l: self.last_loc_l,
            last_loc_l_valid: self.last_loc_l_valid,
            last_loc_p: self.last_loc_p,
            staged_sector: self.staged_sector.as_slice().to_vec(),
            data_fifo: self.data_fifo.as_slice().to_vec(),
            data_fifo_pos: self.data_fifo_pos,
            data_fifo_len: self.data_fifo_len,
            bfrd_active: self.bfrd_active,
            vol_next: self.vol_next,
            vol_active: self.vol_active,
            xa: self.xa.clone(),
        }
    }

    pub fn restore_snapshot(&mut self, snap: CdRomSnapshot) -> Result<(), &'static str> {
        if snap.staged_sector.len() != RAW_SECTOR_BYTES || snap.data_fifo.len() != RAW_SECTOR_BYTES
        {
            return Err("Invalid CD-ROM snapshot sector buffer lengths");
        }
        self.index = snap.index & 3;
        self.irq_enable = snap.irq_enable & 0x1F;
        self.irq_flags = snap.irq_flags & 0x1F;
        self.irq2_raised = snap.irq2_raised;
        self.param_fifo = snap.param_fifo;
        self.param_len = snap.param_len.min(FIFO_CAP as u8);
        self.resp_fifo = snap.resp_fifo;
        self.resp_len = snap.resp_len.min(FIFO_CAP as u8);
        self.resp_pos = snap.resp_pos.min(self.resp_len);
        self.pending_ints = snap.pending_ints;
        self.pending_int_len = snap.pending_int_len.min(MAX_PENDING_INTS as u8);
        self.active_cmd = snap.active_cmd;
        self.active_params = snap.active_params;
        self.active_param_len = snap.active_param_len.min(FIFO_CAP as u8);
        self.cmd_stage = snap.cmd_stage;
        self.drive_state = snap.drive_state;
        self.motor_on = snap.motor_on;
        self.shell_open = snap.shell_open;
        self.shell_open_latch = snap.shell_open_latch;
        self.mode = snap.mode;
        self.filter_file = snap.filter_file;
        self.filter_channel = snap.filter_channel;
        self.muted = snap.muted;
        self.adpcm_muted = snap.adpcm_muted;
        self.xa_playing = snap.xa_playing;
        self.cur_lba = snap.cur_lba;
        self.seek_target_lba = snap.seek_target_lba;
        self.seek_pending = snap.seek_pending;
        self.play_step = snap.play_step;
        self.last_loc_l = snap.last_loc_l;
        self.last_loc_l_valid = snap.last_loc_l_valid;
        self.last_loc_p = snap.last_loc_p;
        self.staged_sector.copy_from_slice(&snap.staged_sector);
        self.data_fifo.copy_from_slice(&snap.data_fifo);
        self.data_fifo_pos = snap.data_fifo_pos.min(RAW_SECTOR_BYTES);
        self.data_fifo_len = snap.data_fifo_len.min(RAW_SECTOR_BYTES);
        self.bfrd_active = snap.bfrd_active;
        self.vol_next = snap.vol_next;
        self.vol_active = snap.vol_active;
        self.xa = snap.xa;
        self.pending_cmd_delay = None;
        self.pending_sector_delay = None;
        self.cancel_sector_event = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc::{DiscRegion, MemoryDisc};

    #[test]
    fn two_stage_interrupt_holds_int2_until_software_clears_int3() {
        let mut cd = CdRom::new();
        let disc = MemoryDisc::build_bootable_psx_iso(&[0u8; 2048], DiscRegion::NtscU);
        cd.insert_disc_initial(Box::new(disc));

        // Enable CD-ROM interrupts (HINTMSK = 0x1F)
        cd.write8(0x1F80_1800, 1);
        cd.write8(0x1F80_1802, 0x1F);

        // Issue GetID (0x1A) -> INT3 Ack, followed by INT2 Complete with SCEA
        cd.write8(0x1F80_1800, 0);
        cd.write8(0x1F80_1801, 0x1A);
        assert!(cd.take_cmd_delay().is_some());

        // Stage 1: INT3 fires
        cd.on_cmd_event();
        assert!(cd.take_irq2());
        cd.write8(0x1F80_1800, 1);
        assert_eq!(cd.read8(0x1F80_1803) & 0x07, 3);

        // Stage 2 fires BEFORE software clears INT3! Must be HELD without clobbering INT3!
        assert!(cd.take_cmd_delay().is_some());
        cd.on_cmd_event();
        assert_eq!(cd.read8(0x1F80_1803) & 0x07, 3);
        let stat_ack = cd.read8(0x1F80_1801);
        assert_eq!(stat_ack, 0x02);

        // Now software clears INT3 -> queued INT2 with 8-byte SCEA response promotes immediately!
        cd.write8(0x1F80_1800, 1);
        cd.write8(0x1F80_1803, 0x07);
        assert!(cd.take_irq2());
        assert_eq!(cd.read8(0x1F80_1803) & 0x07, 2);

        let mut id = [0u8; 8];
        for b in &mut id {
            *b = cd.read8(0x1F80_1801);
        }
        assert_eq!(&id[4..8], b"SCEA");
    }

    #[test]
    fn getlocp_retains_previous_subq_on_sbi_libcrypt_sector() {
        let mut cd = CdRom::new();
        let mut disc = MemoryDisc::build_bootable_psx_iso(&[0u8; 2048], DiscRegion::Pal);
        // Mark LBA 17 (00:02:17) as a LibCrypt-corrupted Subchannel Q sector
        disc.add_sbi_msf(Msf::from_data_lba(17));
        cd.insert_disc_initial(Box::new(disc));

        let mut spu = Spu::new();
        // Seek to LBA 16 (00:02:16) and ReadN
        cd.write8(0x1F80_1800, 0);
        cd.write8(0x1F80_1802, 0x00);
        cd.write8(0x1F80_1802, 0x02);
        cd.write8(0x1F80_1802, 0x16);
        cd.write8(0x1F80_1801, 0x02); // Setloc
        cd.on_cmd_event();
        cd.write8(0x1F80_1800, 1);
        cd.write8(0x1F80_1803, 0x07);

        cd.write8(0x1F80_1800, 0);
        cd.write8(0x1F80_1801, 0x06); // ReadN
        cd.on_cmd_event();
        cd.write8(0x1F80_1800, 1);
        cd.write8(0x1F80_1803, 0x07);

        // Sector 16 read -> SubQ updates to 00:02:16
        assert!(cd.on_sector_event(&mut spu).is_some());
        assert_eq!(cd.last_loc_p[5..8], [0x00, 0x02, 0x16]);

        // Sector 17 read (SBI protected!) -> SubQ MUST retain 00:02:16!
        assert!(cd.on_sector_event(&mut spu).is_some());
        assert_eq!(cd.last_loc_p[5..8], [0x00, 0x02, 0x16]);

        // Sector 18 read (unprotected) -> SubQ resumes updating to 00:02:18!
        assert!(cd.on_sector_event(&mut spu).is_some());
        assert_eq!(cd.last_loc_p[5..8], [0x00, 0x02, 0x18]);
    }

    #[test]
    fn interleaved_xa_audio_streams_to_spu_without_firing_int1() {
        let mut cd = CdRom::new();
        let mut sectors = vec![[0u8; RAW_SECTOR_BYTES]; 4];
        // Sector 0: Mode 2 Form 2 XA-ADPCM audio (file=1, channel=2, submode=0x64, coding=0x01 stereo 37.8kHz)
        sectors[0][15] = 0x02;
        sectors[0][16] = 1;
        sectors[0][17] = 2;
        sectors[0][18] = 0x64; // Realtime | Form2 | Audio
        sectors[0][19] = 0x01; // 4-bit stereo 37.8 kHz
        sectors[0][24 + 16..24 + 128].fill(0x55);
        // Sector 1: Interleaved Mode 2 Form 1 STR video (file=1, channel=2, submode=0x48 Realtime|Data)
        sectors[1][15] = 0x02;
        sectors[1][16] = 1;
        sectors[1][17] = 2;
        sectors[1][18] = 0x48;
        sectors[1][24..28].copy_from_slice(&0x1234_5678u32.to_le_bytes());

        let tracks = vec![crate::disc::TrackInfo {
            number: 1,
            mode: TrackMode::Mode2,
            start_lba: 0,
            pregap_sectors: 150,
            length_sectors: 4,
        }];
        cd.insert_disc_initial(Box::new(MemoryDisc::from_raw_sectors(
            sectors,
            tracks,
            DiscRegion::NtscU,
        )));

        // Setmode = 0xC8 (2x | XA-ADPCM | XA-Filter), Setfilter(1, 2)
        cd.write8(0x1F80_1800, 0);
        cd.write8(0x1F80_1802, 0xC8);
        cd.write8(0x1F80_1801, 0x0E);
        cd.on_cmd_event();
        cd.write8(0x1F80_1800, 1);
        cd.write8(0x1F80_1803, 0x07);

        cd.write8(0x1F80_1800, 0);
        cd.write8(0x1F80_1802, 1);
        cd.write8(0x1F80_1802, 2);
        cd.write8(0x1F80_1801, 0x0D);
        cd.on_cmd_event();
        cd.write8(0x1F80_1800, 1);
        cd.write8(0x1F80_1803, 0x07);

        // Start ReadN at LBA 0
        cd.write8(0x1F80_1800, 0);
        cd.write8(0x1F80_1801, 0x06);
        cd.on_cmd_event();
        cd.write8(0x1F80_1800, 1);
        cd.write8(0x1F80_1803, 0x07);

        // Sector 0 (XA audio): MUST NOT raise INT1, MUST push stereo samples into SPU!
        let mut spu = Spu::new();
        assert_eq!(
            cd.on_sector_event(&mut spu),
            Some(CDROM_CYCLES_PER_SECTOR_2X)
        );
        cd.write8(0x1F80_1800, 1);
        assert_eq!(cd.read8(0x1F80_1803) & 0x07, 0);

        // Sector 1 (STR video): MUST raise INT1 and deliver payload through DataFIFO/DMA3!
        assert_eq!(
            cd.on_sector_event(&mut spu),
            Some(CDROM_CYCLES_PER_SECTOR_2X)
        );
        cd.write8(0x1F80_1800, 1);
        assert_eq!(cd.read8(0x1F80_1803) & 0x07, 1);
        cd.write8(0x1F80_1800, 0);
        cd.write8(0x1F80_1803, 0x80); // BFRD = 1
        assert_eq!(cd.read_dma_word(), 0x1234_5678);
    }
}
