use serde::{Deserialize, Serialize};

/// Standard PS1 Digital Pad (`0x5A41`) button bitmasks (active-high helper constants;
/// `Sio0Pad` inverts them to PS1 active-low wire format).
pub mod pad_buttons {
    pub const SELECT: u16 = 1 << 0;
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

/// Active-high host controller button state for Controller Port 1 (`0x5A41` Digital Pad).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PadState(pub u16);

impl PadState {
    pub const EMPTY: Self = Self(0);

    #[inline(always)]
    #[must_use]
    pub const fn from_bits(mask: u16) -> Self {
        Self(mask)
    }

    #[inline(always)]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_pressed(self, button: u16) -> bool {
        (self.0 & button) != 0
    }

    #[inline(always)]
    pub fn set(&mut self, button: u16, pressed: bool) {
        if pressed {
            self.0 |= button;
        } else {
            self.0 &= !button;
        }
    }
}

/// `SIO0` (`0x1F80_1040..=0x1F80_104F`) Controller Port 1 Digital Pad (`0x5A41`) SPI state machine.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Sio0Pad {
    pad: PadState,
    pub mode: u16,
    pub ctrl: u16,
    pub baud: u16,
    stage: u8,
    rx_byte: u8,
    rx_ready: bool,
    rx_ready_at: u64,
    irq_flag: bool,
    ack_active_start: u64,
    ack_active_until: u64,
    pending_ack_delay: Option<u64>,
}

impl Sio0Pad {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pad: PadState::EMPTY,
            mode: 0,
            ctrl: 0,
            baud: 0,
            stage: 0,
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
        self.pad = pad;
    }

    #[inline(always)]
    #[must_use]
    pub const fn pad_state(&self) -> PadState {
        self.pad
    }

    #[inline(always)]
    pub fn set_pressed_mask(&mut self, pressed_mask: u16) {
        self.pad = PadState(pressed_mask);
    }

    /// Consumes a pending delay (in CPU cycles) to schedule `EventKind::Sio0AckIrq` (`IRQ7`).
    #[inline(always)]
    pub fn take_irq_delay(&mut self) -> Option<u64> {
        self.pending_ack_delay.take()
    }

    /// Returns whether an `EventKind::Sio0AckIrq` scheduling request was queued (legacy bool helper).
    #[inline(always)]
    pub fn take_irq_request(&mut self) -> bool {
        self.pending_ack_delay.take().is_some()
    }

    /// Called when the delayed `EventKind::Sio0AckIrq` fires: asserts `JOY_STAT.9` (`IRQ`)
    /// and returns `true` if `IRQ7` should be edge-latched into `I_STAT`.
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
            st |= 1 << 1; // RX FIFO Not Empty (visible once 8-bit serial shift completes)
        }
        if now_cycle >= self.ack_active_start && now_cycle < self.ack_active_until {
            st |= 1 << 7; // /ACK Input Level (active low on wire -> reads 1 when asserted)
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
            // Reset or /CS deasserted -> return pad transaction to idle
            self.stage = 0;
            self.rx_ready = false;
            self.ack_active_start = 0;
            self.ack_active_until = 0;
            self.pending_ack_delay = None;
        }
        self.ctrl = val & !0x0050;
    }

    pub fn write_tx(&mut self, val: u8, now_cycle: u64) {
        let active_low = !self.pad.bits();
        let port1_selected = (self.ctrl & 0x2002) == 0x0002;

        let (reply, do_ack) = if !port1_selected {
            self.stage = 0;
            (0xFF, false)
        } else {
            match self.stage {
                0 if val == 0x01 => {
                    self.stage = 1;
                    (0xFF, true)
                }
                1 if val == 0x42 => {
                    self.stage = 2;
                    (0x41, true) // Digital Pad ID low byte
                }
                2 => {
                    self.stage = 3;
                    (0x5A, true) // Ready byte
                }
                3 => {
                    self.stage = 4;
                    ((active_low & 0xFF) as u8, true)
                }
                4 => {
                    self.stage = 0;
                    (((active_low >> 8) & 0xFF) as u8, false)
                }
                _ => {
                    self.stage = 0;
                    (0xFF, false)
                }
            }
        };

        // Real PS1 SIO0 shifts 8 bits at `JOY_BAUD` cycles/bit (e.g. `0x88 * 8 = 1,088` cycles @ 250 kHz),
        // then controller asserts `/ACK` ~200 cycles later (strictly AFTER `RX_RDY` and BIOS `busyloop`).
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
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // During BIOS busyloop (~400 cycles after TX): RX_RDY must still be 0 and IRQ not fired yet!
        assert_eq!(sio.status(1400) & 0x0282, 0);

        // Once 8-bit serial shift completes (+1088 cycles): RX_RDY = 1, /ACK not yet asserted
        assert_eq!(sio.status(2088) & 0x0002, 0x0002);
        assert_eq!(sio.status(2088) & 0x0200, 0);

        // At +1288 cycles, EventKind::Sio0AckIrq fires -> sets JOY_STAT.9 (IRQ) & latches IRQ7!
        assert!(sio.on_ack_irq(2288));
        assert_eq!(sio.status(2288) & 0x0280, 0x0280);
        assert_eq!(sio.read_rx(), 0xFF);
    }
}
