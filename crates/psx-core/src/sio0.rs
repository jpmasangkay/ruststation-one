//! PlayStation 1 `SIO0` (`0x1F80_1040..=0x1F80_104F`) Serial Peripheral Interface.
//!
//! Supports both Controller Ports (Slot 1 & Slot 2 via `JOY_CTRL.13`):
//! - Sony Digital Pad (`0x5A41`) and DualShock (`0x5A73`) with Config Mode (`0x43`),
//!   analog toggle (`0x44`), config queries (`0x45`/`0x46`/`0x47`/`0x4C`), and rumble
//!   motor mapping (`0x4D` exposing small 1-bit & large 8-bit motor intensities).
//! - Standard 128 KB PlayStation Memory Cards (`0x81`) with Read (`0x52`), Write (`0x57`),
//!   Get ID (`0x53`), XOR checksum verification, dirty tracking for `.mcd`/`.mcr` persistence,
//!   and exact `FLAG` bit 3 (`0x08`) fresh-card behavior.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// Exact raw size of a standard PlayStation 1 Memory Card (`.mcd`/`.mcr` = 128 KB).
pub const MEMCARD_BYTES: usize = 128 * 1024;
pub const MEMCARD_SECTOR_BYTES: usize = 128;
pub const MEMCARD_SECTORS: usize = MEMCARD_BYTES / MEMCARD_SECTOR_BYTES;

/// Standard PS1 Digital / DualShock Pad button bitmasks (active-high helper constants;
/// `Sio0Pad` inverts them to PS1 active-low wire format).
pub mod pad_buttons {
    pub const SELECT: u16 = 1 << 0;
    pub const L3: u16 = 1 << 1;
    pub const R3: u16 = 1 << 2;
    pub const START: u16 = 1 << 3;
    pub const UP: u16 = 1 << 4;
    pub const RIGHT: u16 = 1 << 5;
    pub const DOWN: u16 = 1 << 6;
    pub const LEFT: u16 = 1 << 7;
    pub const L2: u16 = 1 << 8;
    pub const R2: u16 = 1 << 9;
    pub const L1: u16 = 1 << 10;
    pub const R1: u16 = 1 << 11;
    pub const TRIANGLE: u16 = 1 << 12;
    pub const CIRCLE: u16 = 1 << 13;
    pub const CROSS: u16 = 1 << 14;
    pub const SQUARE: u16 = 1 << 15;
}

/// Active-high host controller button & analog stick state (`Digital 0x5A41` / `DualShock 0x5A73`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadState {
    pub buttons: u16,
    pub lx: u8,
    pub ly: u8,
    pub rx: u8,
    pub ry: u8,
}

impl Default for PadState {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl PadState {
    pub const EMPTY: Self = Self {
        buttons: 0,
        lx: 0x80,
        ly: 0x80,
        rx: 0x80,
        ry: 0x80,
    };

    #[inline(always)]
    #[must_use]
    pub const fn from_bits(mask: u16) -> Self {
        Self {
            buttons: mask,
            lx: 0x80,
            ly: 0x80,
            rx: 0x80,
            ry: 0x80,
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.buttons
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_pressed(self, button: u16) -> bool {
        (self.buttons & button) != 0
    }

    #[inline(always)]
    pub fn set(&mut self, button: u16, pressed: bool) {
        if pressed {
            self.buttons |= button;
        } else {
            self.buttons &= !button;
        }
    }
}

/// Host-observable DualShock rumble motor intensities.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RumbleState {
    /// Small right motor (binary on/off).
    pub small_motor: bool,
    /// Large left motor (`0..=255` variable intensity).
    pub large_motor: u8,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ControllerKind {
    Disconnected = 0,
    Digital = 1,
    DualShock = 2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ControllerPort {
    kind: ControllerKind,
    pad: PadState,
    analog_mode: bool,
    analog_locked: bool,
    config_mode: bool,
    rumble_map: [u8; 6],
    rumble: RumbleState,

    active_cmd: u8,
    cmd_param: u8,
    cmd_byte_idx: u8,
    cmd_len: u8,
    pending_rumble_map: [u8; 6],
}

impl ControllerPort {
    const fn new(kind: ControllerKind) -> Self {
        Self {
            kind,
            pad: PadState::EMPTY,
            analog_mode: false,
            analog_locked: false,
            config_mode: false,
            rumble_map: [0xFF; 6],
            rumble: RumbleState {
                small_motor: false,
                large_motor: 0,
            },
            active_cmd: 0,
            cmd_param: 0,
            cmd_byte_idx: 0,
            cmd_len: 0,
            pending_rumble_map: [0xFF; 6],
        }
    }

    fn reset_tx(&mut self) {
        self.active_cmd = 0;
        self.cmd_param = 0;
        self.cmd_byte_idx = 0;
        self.cmd_len = 0;
    }

    fn id_byte(&self) -> u8 {
        if self.config_mode {
            0xF3
        } else if self.kind == ControllerKind::DualShock && self.analog_mode {
            0x73
        } else {
            0x41
        }
    }

    /// Processes byte `>= 1` of an active controller SPI transaction (`tx` = outgoing byte),
    /// returning `(reply_byte, assert_ack)`.
    fn transfer_byte(&mut self, tx: u8) -> (u8, bool) {
        if self.kind == ControllerKind::Disconnected {
            return (0xFF, false);
        }

        if self.cmd_byte_idx == 0 {
            self.active_cmd = tx;
            let is_ds = self.kind == ControllerKind::DualShock;
            let valid = match tx {
                0x42 => true,
                0x43 if is_ds => true,
                0x44 | 0x45 | 0x46 | 0x47 | 0x4C | 0x4D if is_ds && self.config_mode => true,
                _ => false,
            };
            if !valid {
                self.reset_tx();
                return (0xFF, false);
            }
            let id = self.id_byte();
            // Total bytes after 0x01 address byte:
            // Digital 0x41 -> 4 bytes (ID, 0x5A, btn_lo, btn_hi)
            // Analog 0x73 / Config 0xF3 -> 8 bytes (ID, 0x5A, 6 payload bytes)
            self.cmd_len = if id == 0x41 { 4 } else { 8 };
            self.cmd_byte_idx = 1;
            self.pending_rumble_map = self.rumble_map;
            return (id, true);
        }

        let idx = self.cmd_byte_idx;
        self.cmd_byte_idx += 1;
        let has_more = self.cmd_byte_idx < self.cmd_len;
        if !has_more {
            // Will finalize after returning this final byte
        }

        if idx == 1 {
            return (0x5A, has_more);
        }

        let p_idx = (idx - 2) as usize; // 0..6 payload byte index
        let active_low = !self.pad.buttons;

        let reply = match self.active_cmd {
            0x42 => {
                // Apply mapped DualShock rumble motor bytes on TX
                if self.kind == ControllerKind::DualShock && p_idx < 6 {
                    match self.rumble_map[p_idx] {
                        0x00 => self.rumble.small_motor = (tx & 0x01) != 0,
                        0x01 => self.rumble.large_motor = tx,
                        _ => {}
                    }
                }
                match p_idx {
                    0 => (active_low & 0xFF) as u8,
                    1 => ((active_low >> 8) & 0xFF) as u8,
                    2 => self.pad.rx,
                    3 => self.pad.ry,
                    4 => self.pad.lx,
                    5 => self.pad.ly,
                    _ => 0xFF,
                }
            }
            0x43 => {
                if p_idx == 0 {
                    self.cmd_param = tx;
                }
                let out = if self.config_mode {
                    0x00
                } else {
                    match p_idx {
                        0 => (active_low & 0xFF) as u8,
                        1 => ((active_low >> 8) & 0xFF) as u8,
                        2 => self.pad.rx,
                        3 => self.pad.ry,
                        4 => self.pad.lx,
                        5 => self.pad.ly,
                        _ => 0x00,
                    }
                };
                if !has_more {
                    self.config_mode = self.cmd_param != 0;
                }
                out
            }
            0x44 => {
                if p_idx == 0 {
                    self.analog_mode = tx == 0x01;
                } else if p_idx == 1 {
                    self.analog_locked = tx == 0x03;
                }
                0x00
            }
            0x45 => {
                let led = u8::from(self.analog_mode);
                [0x01, 0x02, led, 0x02, 0x01, 0x00]
                    .get(p_idx)
                    .copied()
                    .unwrap_or(0x00)
            }
            0x46 => {
                if p_idx == 0 {
                    self.cmd_param = tx;
                }
                let table = if self.cmd_param == 0x00 {
                    [0x00, 0x00, 0x01, 0x02, 0x00, 0x0A]
                } else {
                    [0x00, 0x00, 0x01, 0x01, 0x01, 0x14]
                };
                table.get(p_idx).copied().unwrap_or(0x00)
            }
            0x47 => [0x00, 0x00, 0x02, 0x00, 0x01, 0x00]
                .get(p_idx)
                .copied()
                .unwrap_or(0x00),
            0x4C => {
                if p_idx == 0 {
                    self.cmd_param = tx;
                }
                let v = if self.cmd_param == 0x00 { 0x04 } else { 0x07 };
                [0x00, 0x00, 0x00, v, 0x00, 0x00]
                    .get(p_idx)
                    .copied()
                    .unwrap_or(0x00)
            }
            0x4D => {
                let prev = self.rumble_map.get(p_idx).copied().unwrap_or(0xFF);
                if p_idx < 6 {
                    self.pending_rumble_map[p_idx] = tx;
                }
                if !has_more {
                    self.rumble_map = self.pending_rumble_map;
                }
                prev
            }
            _ => 0xFF,
        };

        if !has_more {
            self.reset_tx();
        }
        (reply, has_more)
    }
}

fn alloc_memcard_data() -> Box<[u8; MEMCARD_BYTES]> {
    match vec![0u8; MEMCARD_BYTES].into_boxed_slice().try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("Memory card allocation matches MEMCARD_BYTES"),
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
enum MemCardCmd {
    #[default]
    None = 0,
    Read = 0x52,
    Write = 0x57,
    GetId = 0x53,
}

/// 128 KB PlayStation 1 Memory Card (`0x81` SPI device).
#[derive(Clone, Debug)]
pub struct MemoryCard {
    data: Box<[u8; MEMCARD_BYTES]>,
    present: bool,
    /// `FLAG` byte returned on command byte 1: bit 3 (`0x08`) = Fresh / Unwritten Card!
    flag: u8,
    dirty: bool,

    cmd: MemCardCmd,
    step: u16,
    addr_msb: u8,
    addr_lsb: u8,
    xor: u8,
    checksum_ok: bool,
    write_buf: [u8; MEMCARD_SECTOR_BYTES],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryCardSnapshot {
    pub data: Vec<u8>,
    pub present: bool,
    pub flag: u8,
    pub dirty: bool,
    cmd: MemCardCmd,
    step: u16,
    addr_msb: u8,
    addr_lsb: u8,
    xor: u8,
    checksum_ok: bool,
    write_buf: Vec<u8>,
}

impl Default for MemoryCard {
    fn default() -> Self {
        Self::empty_slot()
    }
}

impl MemoryCard {
    #[must_use]
    pub fn empty_slot() -> Self {
        Self {
            data: alloc_memcard_data(),
            present: false,
            flag: 0x08,
            dirty: false,
            cmd: MemCardCmd::None,
            step: 0,
            addr_msb: 0,
            addr_lsb: 0,
            xor: 0,
            checksum_ok: false,
            write_buf: [0; MEMCARD_SECTOR_BYTES],
        }
    }

    /// Creates a validly formatted blank 128 KB PlayStation 1 memory card image.
    #[must_use]
    pub fn new_formatted() -> Self {
        let mut card = Self::empty_slot();
        card.format_blank();
        card.present = true;
        card.flag = 0x08; // Fresh card until first 0x57 write!
        card.dirty = false;
        card
    }

    /// Loads an existing 128 KB `.mcd`/`.mcr` raw image (setting `FLAG.3 = 1` on insertion).
    pub fn load_image(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        if bytes.len() != MEMCARD_BYTES {
            return Err("PS1 Memory Card image must be exactly 131,072 bytes (128 KB)");
        }
        self.data.copy_from_slice(bytes);
        self.present = true;
        self.flag = 0x08;
        self.dirty = false;
        self.reset_tx();
        Ok(())
    }

    pub fn remove(&mut self) {
        self.present = false;
        self.flag = 0x08;
        self.reset_tx();
    }

    /// Writes standard PS1 filesystem header, 15 free directory frames, 20 broken-sector frames,
    /// and sector 63 backup header into `self.data`.
    pub fn format_blank(&mut self) {
        self.data.fill(0);
        // Sector 0: Header frame "MC" + XOR checksum 0x0E
        self.data[0] = b'M';
        self.data[1] = b'C';
        self.data[127] = b'M' ^ b'C';
        // Sectors 1..=15: 15 free directory entries
        for s in 1..=15usize {
            let off = s * MEMCARD_SECTOR_BYTES;
            self.data[off] = 0xA0; // Free block
            self.data[off + 8] = 0xFF;
            self.data[off + 9] = 0xFF;
            self.data[off + 127] = 0xA0;
        }
        // Sectors 16..=35: 20 broken sector list entries (0xFFFF_FFFF = unused)
        for s in 16..=35usize {
            let off = s * MEMCARD_SECTOR_BYTES;
            self.data[off..off + 4].fill(0xFF);
            self.data[off + 8] = 0xFF;
            self.data[off + 9] = 0xFF;
            self.data[off + 127] = 0x00;
        }
        // Sector 63: Write test backup copy of Sector 0
        let s0: [u8; MEMCARD_SECTOR_BYTES] = self.data[0..MEMCARD_SECTOR_BYTES]
            .try_into()
            .expect("sector 0 slice len is 128");
        self.data[63 * MEMCARD_SECTOR_BYTES..64 * MEMCARD_SECTOR_BYTES].copy_from_slice(&s0);
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.present
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline(always)]
    pub fn clear_dirty(&mut self) {
        self.dirty = false;
    }

    #[inline(always)]
    #[must_use]
    pub fn data(&self) -> &[u8; MEMCARD_BYTES] {
        &self.data
    }

    #[inline(always)]
    #[must_use]
    pub const fn flag(&self) -> u8 {
        self.flag
    }

    fn reset_tx(&mut self) {
        self.cmd = MemCardCmd::None;
        self.step = 0;
    }

    fn transfer_byte(&mut self, tx: u8) -> (u8, bool) {
        if !self.present {
            return (0xFF, false);
        }

        if self.step == 0 {
            let reply = self.flag;
            match tx {
                0x52 => {
                    self.cmd = MemCardCmd::Read;
                    self.step = 1;
                    return (reply, true);
                }
                0x57 => {
                    self.cmd = MemCardCmd::Write;
                    self.step = 1;
                    return (reply, true);
                }
                0x53 => {
                    self.cmd = MemCardCmd::GetId;
                    self.step = 1;
                    return (reply, true);
                }
                _ => {
                    self.reset_tx();
                    return (reply, false);
                }
            }
        }

        let step = self.step;
        self.step += 1;

        match self.cmd {
            MemCardCmd::Read => match step {
                1 => (0x5A, true),
                2 => (0x5D, true),
                3 => {
                    self.addr_msb = tx;
                    (0x00, true)
                }
                4 => {
                    self.addr_lsb = tx;
                    (0x00, true)
                }
                5 => (0x5C, true),
                6 => (0x5D, true),
                7 => {
                    let sector = (usize::from(self.addr_msb) << 8) | usize::from(self.addr_lsb);
                    if sector >= MEMCARD_SECTORS {
                        self.reset_tx();
                        (0xFF, false)
                    } else {
                        self.xor = self.addr_msb;
                        (self.addr_msb, true)
                    }
                }
                8 => {
                    self.xor ^= self.addr_lsb;
                    (self.addr_lsb, true)
                }
                9..=136 => {
                    let sector = (usize::from(self.addr_msb) << 8) | usize::from(self.addr_lsb);
                    let byte_idx = (step - 9) as usize;
                    let b = self.data[sector * MEMCARD_SECTOR_BYTES + byte_idx];
                    self.xor ^= b;
                    (b, true)
                }
                137 => (self.xor, true),
                138 => {
                    self.reset_tx();
                    (0x47, false) // 'G' Good, end of transfer (no ACK)
                }
                _ => {
                    self.reset_tx();
                    (0xFF, false)
                }
            },
            MemCardCmd::Write => match step {
                1 => (0x5A, true),
                2 => (0x5D, true),
                3 => {
                    self.addr_msb = tx;
                    self.xor = tx;
                    (0x00, true)
                }
                4 => {
                    self.addr_lsb = tx;
                    self.xor ^= tx;
                    (0x00, true)
                }
                5..=132 => {
                    let idx = (step - 5) as usize;
                    self.write_buf[idx] = tx;
                    self.xor ^= tx;
                    (0x00, true)
                }
                133 => {
                    self.checksum_ok = tx == self.xor;
                    (0x00, true)
                }
                134 => (0x5C, true),
                135 => (0x5D, true),
                136 => {
                    let sector = (usize::from(self.addr_msb) << 8) | usize::from(self.addr_lsb);
                    self.reset_tx();
                    if sector >= MEMCARD_SECTORS {
                        (0xFF, false)
                    } else if !self.checksum_ok {
                        (0x4E, false) // 'N' Bad checksum
                    } else {
                        let off = sector * MEMCARD_SECTOR_BYTES;
                        self.data[off..off + MEMCARD_SECTOR_BYTES].copy_from_slice(&self.write_buf);
                        self.dirty = true;
                        // PSX-SPX critical rule: clear FLAG bit 3 (fresh card) on first write!
                        self.flag &= !0x08;
                        (0x47, false) // 'G' Good
                    }
                }
                _ => {
                    self.reset_tx();
                    (0xFF, false)
                }
            },
            MemCardCmd::GetId => match step {
                1 => (0x5A, true),
                2 => (0x5D, true),
                3 => (0x5C, true),
                4 => (0x5D, true),
                5 => (0x04, true),
                6 => (0x00, true),
                7 => (0x00, true),
                8 => {
                    self.reset_tx();
                    (0x80, false)
                }
                _ => {
                    self.reset_tx();
                    (0xFF, false)
                }
            },
            MemCardCmd::None => {
                self.reset_tx();
                (0xFF, false)
            }
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> MemoryCardSnapshot {
        MemoryCardSnapshot {
            data: self.data.as_slice().to_vec(),
            present: self.present,
            flag: self.flag,
            dirty: self.dirty,
            cmd: self.cmd,
            step: self.step,
            addr_msb: self.addr_msb,
            addr_lsb: self.addr_lsb,
            xor: self.xor,
            checksum_ok: self.checksum_ok,
            write_buf: self.write_buf.to_vec(),
        }
    }

    pub fn restore_snapshot(&mut self, snap: MemoryCardSnapshot) -> Result<(), &'static str> {
        if snap.data.len() != MEMCARD_BYTES || snap.write_buf.len() != MEMCARD_SECTOR_BYTES {
            return Err("Invalid MemoryCard snapshot buffer length");
        }
        self.data.copy_from_slice(&snap.data);
        self.present = snap.present;
        self.flag = snap.flag;
        self.dirty = snap.dirty;
        self.cmd = snap.cmd;
        self.step = snap.step;
        self.addr_msb = snap.addr_msb;
        self.addr_lsb = snap.addr_lsb;
        self.xor = snap.xor;
        self.checksum_ok = snap.checksum_ok;
        self.write_buf.copy_from_slice(&snap.write_buf);
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
enum ActiveDevice {
    #[default]
    None = 0,
    Controller = 1,
    MemoryCard = 2,
}

/// Complete `SIO0` (`0x1F80_1040..=0x1F80_104F`) state machine for Ports 1 & 2
/// (Digital/DualShock controllers + 128 KB Memory Cards).
#[derive(Clone, Debug)]
pub struct Sio0Pad {
    controllers: [ControllerPort; 2],
    memcards: [MemoryCard; 2],

    pub mode: u16,
    pub ctrl: u16,
    pub baud: u16,

    active_device: ActiveDevice,
    active_port: usize,
    rx_byte: u8,
    rx_ready: bool,
    rx_ready_at: u64,
    irq_flag: bool,
    ack_active_start: u64,
    ack_active_until: u64,
    pending_ack_delay: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sio0Snapshot {
    controllers: [ControllerPort; 2],
    memcards: [MemoryCardSnapshot; 2],
    pub mode: u16,
    pub ctrl: u16,
    pub baud: u16,
    active_device: ActiveDevice,
    active_port: usize,
    rx_byte: u8,
    rx_ready: bool,
    rx_ready_at: u64,
    irq_flag: bool,
    ack_active_start: u64,
    ack_active_until: u64,
    pending_ack_delay: Option<u64>,
}

impl Default for Sio0Pad {
    fn default() -> Self {
        Self::new()
    }
}

impl Sio0Pad {
    #[must_use]
    pub fn new() -> Self {
        Self {
            // Port 1 defaults to DualShock (powers on in 0x5A41 Digital mode until configured!)
            // Port 2 defaults to Disconnected until enabled by frontend.
            controllers: [
                ControllerPort::new(ControllerKind::DualShock),
                ControllerPort::new(ControllerKind::Disconnected),
            ],
            memcards: [MemoryCard::empty_slot(), MemoryCard::empty_slot()],
            mode: 0,
            ctrl: 0,
            baud: 0,
            active_device: ActiveDevice::None,
            active_port: 0,
            rx_byte: 0xFF,
            rx_ready: false,
            rx_ready_at: 0,
            irq_flag: false,
            ack_active_start: 0,
            ack_active_until: 0,
            pending_ack_delay: None,
        }
    }

    #[inline(always)]
    pub fn set_pad_state(&mut self, pad: PadState) {
        self.controllers[0].pad = pad;
    }

    #[inline(always)]
    pub fn set_port_pad_state(&mut self, port: usize, pad: PadState) {
        if port < 2 {
            self.controllers[port].pad = pad;
        }
    }

    #[inline(always)]
    pub fn set_controller_kind(&mut self, port: usize, kind: ControllerKind) {
        if port < 2 {
            self.controllers[port].kind = kind;
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn pad_state(&self) -> PadState {
        self.controllers[0].pad
    }

    #[inline(always)]
    #[must_use]
    pub const fn rumble_state(&self, port: usize) -> RumbleState {
        if port < 2 {
            self.controllers[port].rumble
        } else {
            RumbleState {
                small_motor: false,
                large_motor: 0,
            }
        }
    }

    #[inline(always)]
    pub fn set_pressed_mask(&mut self, pressed_mask: u16) {
        self.controllers[0].pad.buttons = pressed_mask;
    }

    #[inline(always)]
    #[must_use]
    pub fn memcard(&self, slot: usize) -> &MemoryCard {
        &self.memcards[slot.min(1)]
    }

    #[inline(always)]
    #[must_use]
    pub fn memcard_mut(&mut self, slot: usize) -> &mut MemoryCard {
        &mut self.memcards[slot.min(1)]
    }

    #[inline(always)]
    pub fn take_irq_delay(&mut self) -> Option<u64> {
        self.pending_ack_delay.take()
    }

    #[inline(always)]
    pub fn take_irq_request(&mut self) -> bool {
        self.pending_ack_delay.take().is_some()
    }

    #[inline]
    pub fn on_ack_irq(&mut self, now_cycle: u64) -> bool {
        self.ack_active_start = now_cycle;
        self.ack_active_until = now_cycle.saturating_add(150);
        if (self.ctrl & 0x1000) != 0 {
            self.irq_flag = true;
            true
        } else {
            false
        }
    }

    #[inline]
    #[must_use]
    pub fn status(&self, now_cycle: u64) -> u16 {
        let mut st = 0x0005u16; // TX_RDY1 | TX_RDY2
        if self.rx_ready && now_cycle >= self.rx_ready_at {
            st |= 1 << 1; // RX FIFO Not Empty
        }
        if now_cycle >= self.ack_active_start && now_cycle < self.ack_active_until {
            st |= 1 << 7; // /ACK Input Level
        }
        if self.irq_flag {
            st |= 1 << 9; // Interrupt Request
        }
        st
    }

    #[inline]
    pub fn read_rx(&mut self) -> u8 {
        self.rx_ready = false;
        self.rx_byte
    }

    #[inline]
    pub fn write_ctrl(&mut self, val: u16) {
        if (val & 0x0010) != 0 {
            self.irq_flag = false; // Acknowledge
        }
        if (val & 0x0040) != 0 || (val & 0x0002) == 0 {
            // Reset or /CS deasserted -> return active SPI device transaction to idle
            self.active_device = ActiveDevice::None;
            self.controllers[0].reset_tx();
            self.controllers[1].reset_tx();
            self.memcards[0].reset_tx();
            self.memcards[1].reset_tx();
            self.rx_ready = false;
            self.ack_active_start = 0;
            self.ack_active_until = 0;
            self.pending_ack_delay = None;
        }
        self.ctrl = val & !0x0050;
    }

    pub fn write_tx(&mut self, val: u8, now_cycle: u64) {
        let cs_asserted = (self.ctrl & 0x0002) != 0;
        let port = usize::from((self.ctrl & 0x2000) != 0);

        let (reply, do_ack) = if !cs_asserted {
            self.active_device = ActiveDevice::None;
            (0xFF, false)
        } else {
            match self.active_device {
                ActiveDevice::None => {
                    self.active_port = port;
                    match val {
                        0x01 if self.controllers[port].kind != ControllerKind::Disconnected => {
                            self.active_device = ActiveDevice::Controller;
                            self.controllers[port].reset_tx();
                            (0xFF, true)
                        }
                        0x81 if self.memcards[port].is_present() => {
                            self.active_device = ActiveDevice::MemoryCard;
                            self.memcards[port].reset_tx();
                            (0xFF, true)
                        }
                        _ => (0xFF, false),
                    }
                }
                ActiveDevice::Controller => {
                    let (r, ack) = self.controllers[self.active_port].transfer_byte(val);
                    if !ack {
                        self.active_device = ActiveDevice::None;
                    }
                    (r, ack)
                }
                ActiveDevice::MemoryCard => {
                    let (r, ack) = self.memcards[self.active_port].transfer_byte(val);
                    if !ack {
                        self.active_device = ActiveDevice::None;
                    }
                    (r, ack)
                }
            }
        };

        let shift_cycles = if self.baud > 0 {
            (u64::from(self.baud) * 8).clamp(512, 2048)
        } else {
            0
        };
        self.rx_byte = reply;
        self.rx_ready = true;
        self.rx_ready_at = now_cycle.saturating_add(shift_cycles);

        if do_ack {
            let ack_delay = if shift_cycles > 0 {
                shift_cycles + 200
            } else {
                300
            };
            self.ack_active_start = if shift_cycles > 0 {
                now_cycle.saturating_add(ack_delay)
            } else {
                now_cycle
            };
            self.ack_active_until = self.ack_active_start.saturating_add(200);
            if (self.ctrl & 0x1000) != 0 {
                self.pending_ack_delay = Some(ack_delay);
            }
        } else {
            self.ack_active_start = 0;
            self.ack_active_until = 0;
            self.pending_ack_delay = None;
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> Sio0Snapshot {
        Sio0Snapshot {
            controllers: self.controllers.clone(),
            memcards: [self.memcards[0].snapshot(), self.memcards[1].snapshot()],
            mode: self.mode,
            ctrl: self.ctrl,
            baud: self.baud,
            active_device: self.active_device,
            active_port: self.active_port,
            rx_byte: self.rx_byte,
            rx_ready: self.rx_ready,
            rx_ready_at: self.rx_ready_at,
            irq_flag: self.irq_flag,
            ack_active_start: self.ack_active_start,
            ack_active_until: self.ack_active_until,
            pending_ack_delay: self.pending_ack_delay,
        }
    }

    pub fn restore_snapshot(&mut self, snap: Sio0Snapshot) -> Result<(), &'static str> {
        self.controllers = snap.controllers;
        let [mc0, mc1] = snap.memcards;
        self.memcards[0].restore_snapshot(mc0)?;
        self.memcards[1].restore_snapshot(mc1)?;
        self.mode = snap.mode;
        self.ctrl = snap.ctrl;
        self.baud = snap.baud;
        self.active_device = snap.active_device;
        self.active_port = snap.active_port.min(1);
        self.rx_byte = snap.rx_byte;
        self.rx_ready = snap.rx_ready;
        self.rx_ready_at = snap.rx_ready_at;
        self.irq_flag = snap.irq_flag;
        self.ack_active_start = snap.ack_active_start;
        self.ack_active_until = snap.ack_active_until;
        self.pending_ack_delay = snap.pending_ack_delay;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tx_seq(sio: &mut Sio0Pad, ctrl: u16, bytes: &[u8]) -> Vec<(u8, bool)> {
        sio.write_ctrl(0x0000);
        sio.write_ctrl(ctrl);
        let mut out = Vec::with_capacity(bytes.len());
        for &b in bytes {
            sio.write_tx(b, 0);
            let ack = sio.take_irq_request();
            let rx = sio.read_rx();
            out.push((rx, ack));
        }
        out
    }

    #[test]
    fn pad_state_bit_helpers_roundtrip() {
        let mut pad = PadState::EMPTY;
        pad.set(pad_buttons::START, true);
        pad.set(pad_buttons::CROSS, true);
        assert!(pad.is_pressed(pad_buttons::START));
        assert!(pad.is_pressed(pad_buttons::CROSS));
        assert!(!pad.is_pressed(pad_buttons::CIRCLE));
        pad.set(pad_buttons::START, false);
        assert_eq!(pad.bits(), pad_buttons::CROSS);
    }

    #[test]
    fn sio0_baud_accurate_rx_shift_precedes_delayed_ack_irq() {
        let mut sio = Sio0Pad::new();
        sio.baud = 0x88; // Standard 250 kHz PS1 BIOS JOY_BAUD -> 136 * 8 = 1088 cycles/byte
        sio.write_ctrl(0x1003); // Port 1 /CS | TX_EN | ACK_IRQ_EN

        sio.write_tx(0x01, 1000);
        let delay = sio.take_irq_delay().expect("byte 0 must schedule ACK IRQ");
        assert_eq!(delay, 1088 + 200);

        assert_eq!(sio.status(1400) & 0x0282, 0);
        assert_eq!(sio.status(2088) & 0x0002, 0x0002);
        assert_eq!(sio.status(2088) & 0x0200, 0);

        assert!(sio.on_ack_irq(2288));
        assert_eq!(sio.status(2288) & 0x0280, 0x0280);
        assert_eq!(sio.read_rx(), 0xFF);
    }

    #[test]
    fn dualshock_config_mode_enables_0x5a73_analog_and_rumble_motors() {
        let mut sio = Sio0Pad::new();
        let ctrl = 0x1007;
        sio.set_pad_state(PadState {
            buttons: pad_buttons::CROSS,
            lx: 0x10,
            ly: 0x20,
            rx: 0xE0,
            ry: 0xF0,
        });

        // Enter Config Mode (0x43, 0x00, 0x01)
        let r = tx_seq(&mut sio, ctrl, &[0x01, 0x43, 0x00, 0x01, 0x00]);
        assert_eq!(r[1].0, 0x41);
        assert_eq!(r[2].0, 0x5A);

        // Switch to Analog Mode (0x44, 0x00, 0x01, 0x03)
        let r = tx_seq(
            &mut sio,
            ctrl,
            &[0x01, 0x44, 0x00, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00],
        );
        assert_eq!(r[1].0, 0xF3);

        // Map rumble motors (0x4D: byte 0 -> small 0x00, byte 1 -> large 0x01)
        let r = tx_seq(
            &mut sio,
            ctrl,
            &[0x01, 0x4D, 0x00, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF],
        );
        assert_eq!(r[1].0, 0xF3);
        assert_eq!(r[3].0, 0xFF); // Previous unmapped value

        // Exit Config Mode (0x43, 0x00, 0x00)
        let _ = tx_seq(
            &mut sio,
            ctrl,
            &[0x01, 0x43, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        );

        // Poll 0x42 -> 0x5A73 + buttons + RX/RY/LX/LY + rumble outputs!
        let r = tx_seq(
            &mut sio,
            ctrl,
            &[0x01, 0x42, 0x00, 0x01, 0xC8, 0x00, 0x00, 0x00, 0x00],
        );
        assert_eq!(r[1].0, 0x73);
        assert_eq!(r[2].0, 0x5A);
        let btn = !u16::from_le_bytes([r[3].0, r[4].0]);
        assert_eq!(btn, pad_buttons::CROSS);
        assert_eq!((r[5].0, r[6].0, r[7].0, r[8].0), (0xE0, 0xF0, 0x10, 0x20));
        assert_eq!(
            sio.rumble_state(0),
            RumbleState {
                small_motor: true,
                large_motor: 0xC8,
            }
        );
    }

    #[test]
    fn memory_card_read_write_xor_and_flag_bit3_fresh_card_behavior() {
        let mut sio = Sio0Pad::new();
        *sio.memcard_mut(0) = MemoryCard::new_formatted();
        let ctrl = 0x1007;

        // Read Sector 0 -> FLAG must start with bit 3 (0x08) set!
        let mut read_tx = vec![0x81, 0x52, 0x00, 0x00, 0x00, 0x00];
        read_tx.resize(140, 0x00);
        let rx = tx_seq(&mut sio, ctrl, &read_tx);
        assert_eq!(
            rx[1].0, 0x08,
            "Fresh card MUST report FLAG.3 = 1 before first write"
        );
        assert_eq!(rx[2].0, 0x5A);
        assert_eq!(rx[3].0, 0x5D);
        assert_eq!(rx[10].0, b'M');
        assert_eq!(rx[11].0, b'C');
        assert_eq!(rx[139].0, 0x47); // 'G' Good

        // Write Sector 5 with valid XOR checksum -> clears FLAG.3 and marks dirty!
        let mut payload = [0u8; 128];
        payload[0..4].copy_from_slice(b"TEST");
        let msb = 0x00u8;
        let lsb = 0x05u8;
        let mut xor = msb ^ lsb;
        for &b in &payload {
            xor ^= b;
        }
        let mut write_tx = vec![0x81, 0x57, 0x00, 0x00, msb, lsb];
        write_tx.extend_from_slice(&payload);
        write_tx.extend_from_slice(&[xor, 0x00, 0x00, 0x00]);
        let wrx = tx_seq(&mut sio, ctrl, &write_tx);
        assert_eq!(wrx[1].0, 0x08);
        assert_eq!(wrx[137].0, 0x47); // 'G' Good
        assert!(sio.memcard(0).is_dirty());

        // Subsequent Read of Sector 5 -> FLAG.3 MUST now be 0, and returns written payload!
        let mut read5_tx = vec![0x81, 0x52, 0x00, 0x00, msb, lsb];
        read5_tx.resize(140, 0x00);
        let r5 = tx_seq(&mut sio, ctrl, &read5_tx);
        assert_eq!(
            r5[1].0, 0x00,
            "FLAG.3 MUST clear after first successful 0x57 write"
        );
        assert_eq!(&[r5[10].0, r5[11].0, r5[12].0, r5[13].0], b"TEST");
        assert_eq!(r5[139].0, 0x47);
    }
}
