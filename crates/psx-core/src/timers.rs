use crate::gpu::{GPU_CLOCK_NTSC_HZ, GPU_CLOCK_PAL_HZ};
use crate::scheduler::MASTER_CLOCK_HZ;
use serde::{Deserialize, Serialize};

/// Number of hardware PS1 Root Counters (`Timer 0`, `Timer 1`, `Timer 2`).
pub const TIMER_COUNT: usize = 3;

#[derive(Copy, Clone, Debug, Default, Serialize, Deserialize)]
struct RootCounter {
    counter: u16,
    mode: u16,
    target: u16,
    last_sync_cycle: u64,
    /// Exact fractional remainder for Dotclock (Timer 0) and `SysClock/8` (Timer 2).
    frac_accum: u64,
    paused: bool,
    waiting_first_blank: bool,
    oneshot_fired: bool,
}

impl RootCounter {
    const fn new() -> Self {
        Self {
            counter: 0,
            mode: 1 << 10, // Bit 10 = 1 (IRQ not requested)
            target: 0,
            last_sync_cycle: 0,
            frac_accum: 0,
            paused: false,
            waiting_first_blank: false,
            oneshot_fired: false,
        }
    }

    #[inline(always)]
    const fn sync_enabled(&self) -> bool {
        (self.mode & 1) != 0
    }

    #[inline(always)]
    const fn sync_mode(&self) -> u16 {
        (self.mode >> 1) & 3
    }

    #[inline(always)]
    const fn reset_on_target(&self) -> bool {
        (self.mode & (1 << 3)) != 0
    }

    #[inline(always)]
    const fn irq_on_target(&self) -> bool {
        (self.mode & (1 << 4)) != 0
    }

    #[inline(always)]
    const fn irq_on_overflow(&self) -> bool {
        (self.mode & (1 << 5)) != 0
    }

    #[inline(always)]
    const fn irq_repeat(&self) -> bool {
        (self.mode & (1 << 6)) != 0
    }

    #[inline(always)]
    const fn irq_toggle(&self) -> bool {
        (self.mode & (1 << 7)) != 0
    }

    #[inline(always)]
    const fn clock_source(&self) -> u16 {
        (self.mode >> 8) & 3
    }

    /// Returns `(num, den)` ticks per CPU cycle for continuous clock sources, or `None` for HBlank clock.
    #[inline]
    const fn tick_ratio(&self, idx: usize, dot_div: u32, is_pal: bool) -> Option<(u64, u64)> {
        let src = self.clock_source();
        match idx {
            0 => {
                if (src & 1) != 0 {
                    // GPU Dotclock = GPU_CLK / dot_div
                    let gpu_hz = if is_pal {
                        GPU_CLOCK_PAL_HZ
                    } else {
                        GPU_CLOCK_NTSC_HZ
                    };
                    Some((gpu_hz, MASTER_CLOCK_HZ * (dot_div as u64)))
                } else {
                    Some((1, 1))
                }
            }
            1 => {
                if (src & 1) != 0 {
                    // HBlank edge-clocked (ticks via `on_hblank_start`)
                    None
                } else {
                    Some((1, 1))
                }
            }
            _ => {
                if (src & 2) != 0 {
                    Some((1, 8)) // SysClock / 8
                } else {
                    Some((1, 1))
                }
            }
        }
    }

    /// Triggers a timer IRQ under one-shot/repeat and pulse/toggle rules; returns `true` if `I_STAT` should latch.
    fn trigger_irq(&mut self) -> bool {
        if !self.irq_repeat() && self.oneshot_fired {
            return false;
        }
        self.oneshot_fired = true;

        if self.irq_toggle() {
            let was_inactive = (self.mode & (1 << 10)) != 0;
            self.mode ^= 1 << 10;
            // Edge-trigger I_STAT only when active-low bit 10 drops 1 -> 0
            was_inactive
        } else {
            // Pulse mode: brief active-low pulse returning to 1; latches I_STAT edge
            self.mode |= 1 << 10;
            true
        }
    }

    /// Advances the counter by `ticks`, updating target/overflow flags and returning whether an IRQ fired.
    fn advance_ticks(&mut self, ticks: u64) -> bool {
        if ticks == 0 || self.paused {
            return false;
        }

        let mut irq = false;
        let old = u64::from(self.counter);
        let target = u64::from(self.target);
        let reset_target = self.reset_on_target();

        // Check Target hit across `old -> old + ticks`
        let hit_target = if old < target {
            old + ticks >= target
        } else if reset_target && target == 0 {
            true
        } else if reset_target {
            // If counter started strictly above target, it wraps 0xFFFF -> 0 before hitting target
            let to_wrap = 0x1_0000 - old;
            ticks >= to_wrap + target
        } else {
            let to_wrap = 0x1_0000 - old;
            ticks >= to_wrap + target
        };

        // Check 0xFFFF hit (reached when not reset before 0xFFFF, or target == 0xFFFF)
        let hit_overflow = if reset_target && old <= target && target < 0xFFFF {
            false
        } else {
            let dist_ffff = if old == 0xFFFF {
                0x1_0000
            } else {
                0xFFFF - old
            };
            ticks >= dist_ffff
        };

        if hit_target {
            self.mode |= 1 << 11;
            if self.irq_on_target() {
                irq |= self.trigger_irq();
            }
        }
        if hit_overflow {
            self.mode |= 1 << 12;
            if self.irq_on_overflow() {
                irq |= self.trigger_irq();
            }
        }

        // Compute new 16-bit counter value after wraps
        let new_val = if reset_target {
            let period = target + 1;
            if old <= target {
                (old + ticks) % period
            } else {
                let to_zero = 0x1_0000 - old;
                if ticks < to_zero {
                    old + ticks
                } else {
                    (ticks - to_zero) % period
                }
            }
        } else {
            (old + ticks) & 0xFFFF
        };

        self.counter = new_val as u16;
        irq
    }

    /// Computes exact CPU cycles until this timer's next enabled IRQ event (`None` if disabled/paused/HBlank).
    fn next_irq_delta(&self, idx: usize, dot_div: u32, is_pal: bool) -> Option<u64> {
        if self.paused {
            return None;
        }
        if !self.irq_on_target() && !self.irq_on_overflow() {
            return None;
        }
        if !self.irq_repeat() && self.oneshot_fired {
            return None;
        }
        let (num, den) = self.tick_ratio(idx, dot_div, is_pal)?;

        let old = u64::from(self.counter);
        let target = u64::from(self.target);
        let reset_target = self.reset_on_target();

        let mut min_ticks = u64::MAX;
        if self.irq_on_target() {
            let dt = if old < target {
                target - old
            } else if reset_target {
                if old == target {
                    target + 1
                } else {
                    (0x1_0000 - old) + target
                }
            } else {
                (0x1_0000 - old) + target
            };
            min_ticks = min_ticks.min(dt.max(1));
        }

        if self.irq_on_overflow() && !(reset_target && old <= target && target < 0xFFFF) {
            let do_ovf = if old < 0xFFFF { 0xFFFF - old } else { 0x1_0000 };
            min_ticks = min_ticks.min(do_ovf.max(1));
        }

        if min_ticks == u64::MAX {
            return None;
        }

        // Convert `min_ticks` back into ceiling CPU cycles accounting for `frac_accum`
        let needed_num = min_ticks
            .saturating_mul(den)
            .saturating_sub(self.frac_accum);
        let cpu_cycles = needed_num.div_ceil(num).max(1);
        Some(cpu_cycles)
    }
}

/// Complete PlayStation 1 Root Counters (`Timers 0, 1, 2` at `0x1F80_1100..=0x1F80_112F`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Timers {
    counters: [RootCounter; TIMER_COUNT],
    in_hblank: bool,
    in_vblank: bool,
    schedule_dirty: [bool; TIMER_COUNT],
}

impl Default for Timers {
    fn default() -> Self {
        Self::new()
    }
}

impl Timers {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            counters: [RootCounter::new(), RootCounter::new(), RootCounter::new()],
            in_hblank: false,
            in_vblank: false,
            schedule_dirty: [false; TIMER_COUNT],
        }
    }

    /// Consumes whether Timer `idx` (`0..=2`) needs its scheduler target event refreshed.
    #[inline(always)]
    pub fn take_schedule_dirty(&mut self, idx: usize) -> bool {
        let d = self.schedule_dirty[idx];
        self.schedule_dirty[idx] = false;
        d
    }

    #[inline(always)]
    #[must_use]
    pub const fn any_schedule_dirty(&self) -> bool {
        self.schedule_dirty[0] || self.schedule_dirty[1] || self.schedule_dirty[2]
    }

    /// Advances Timer `idx` lazily up to `now_cycle`; returns `true` if `IRQ(4 + idx)` should fire.
    pub fn sync_timer(&mut self, idx: usize, now_cycle: u64, dot_div: u32, is_pal: bool) -> bool {
        debug_assert!(idx < TIMER_COUNT);
        let c = &mut self.counters[idx];
        let elapsed = now_cycle.saturating_sub(c.last_sync_cycle);
        c.last_sync_cycle = now_cycle;
        if elapsed == 0 || c.paused {
            return false;
        }
        let Some((num, den)) = c.tick_ratio(idx, dot_div, is_pal) else {
            return false;
        };
        let total_num = u128::from(elapsed) * u128::from(num) + u128::from(c.frac_accum);
        let ticks = (total_num / u128::from(den)) as u64;
        c.frac_accum = (total_num % u128::from(den)) as u64;
        c.advance_ticks(ticks)
    }

    /// Computes CPU cycles until the next IRQ event for Timer `idx` (`None` if none needed).
    #[must_use]
    pub fn next_irq_delta(&self, idx: usize, dot_div: u32, is_pal: bool) -> Option<u64> {
        debug_assert!(idx < TIMER_COUNT);
        self.counters[idx].next_irq_delta(idx, dot_div, is_pal)
    }

    /// Reads a 16-bit timer register (`0x1F80_1100..=0x1F80_112F`).
    /// Returns `(value, irq_bit_to_latch)`.
    pub fn read16(
        &mut self,
        phys: u32,
        now_cycle: u64,
        dot_div: u32,
        is_pal: bool,
    ) -> (u16, Option<u8>) {
        let idx = ((phys - 0x1F80_1100) >> 4) as usize;
        if idx >= TIMER_COUNT {
            return (0, None);
        }
        let irq = self.sync_timer(idx, now_cycle, dot_div, is_pal);
        let val = match (phys >> 2) & 3 {
            0 => self.counters[idx].counter,
            1 => {
                let m = self.counters[idx].mode;
                // Hardware clears Reached Target (bit 11) and Reached 0xFFFF (bit 12) on read!
                self.counters[idx].mode &= !0x1800;
                m
            }
            2 => self.counters[idx].target,
            _ => 0,
        };
        (val, irq.then_some(4 + idx as u8))
    }

    /// Writes a 16-bit timer register (`0x1F80_1100..=0x1F80_112F`).
    /// Returns optional `irq_bit_to_latch` if pre-write sync triggered an IRQ.
    pub fn write16(
        &mut self,
        phys: u32,
        val: u16,
        now_cycle: u64,
        dot_div: u32,
        is_pal: bool,
    ) -> Option<u8> {
        let idx = ((phys - 0x1F80_1100) >> 4) as usize;
        if idx >= TIMER_COUNT {
            return None;
        }
        let irq = self.sync_timer(idx, now_cycle, dot_div, is_pal);
        match (phys >> 2) & 3 {
            0 => {
                self.counters[idx].counter = val;
                self.counters[idx].frac_accum = 0;
                self.schedule_dirty[idx] = true;
            }
            1 => {
                let c = &mut self.counters[idx];
                c.mode = (val & 0x03FF) | (1 << 10);
                c.counter = 0;
                c.frac_accum = 0;
                c.oneshot_fired = false;
                c.waiting_first_blank = false;

                if c.sync_enabled() {
                    let sm = c.sync_mode();
                    match idx {
                        0 => match sm {
                            0 => c.paused = self.in_hblank,
                            1 => c.paused = false,
                            2 => c.paused = !self.in_hblank,
                            _ => {
                                c.paused = true;
                                c.waiting_first_blank = true;
                            }
                        },
                        1 => match sm {
                            0 => c.paused = self.in_vblank,
                            1 => c.paused = false,
                            2 => c.paused = !self.in_vblank,
                            _ => {
                                c.paused = true;
                                c.waiting_first_blank = true;
                            }
                        },
                        _ => {
                            // Timer 2: sync modes 0 & 3 stop counter; 1 & 2 free run
                            c.paused = sm == 0 || sm == 3;
                        }
                    }
                } else {
                    c.paused = false;
                }
                self.schedule_dirty[idx] = true;
            }
            2 => {
                self.counters[idx].target = val;
                self.schedule_dirty[idx] = true;
            }
            _ => {}
        }
        irq.then_some(4 + idx as u8)
    }

    /// Notifies Timers 0 and 1 that GPU HBlank has started.
    /// Returns bitmask of triggered IRQ lines (`bit 4` = Timer 0, `bit 5` = Timer 1).
    pub fn on_hblank_start(&mut self, now_cycle: u64, dot_div: u32, is_pal: bool) -> u16 {
        let mut irq_mask = 0u16;
        self.in_hblank = true;

        // Timer 0: sync first, then apply HBlank gate/reset mode
        if self.sync_timer(0, now_cycle, dot_div, is_pal) {
            irq_mask |= 1 << 4;
        }
        let t0 = &mut self.counters[0];
        if t0.sync_enabled() {
            match t0.sync_mode() {
                0 => t0.paused = true,
                1 => {
                    t0.counter = 0;
                    t0.frac_accum = 0;
                }
                2 => {
                    t0.counter = 0;
                    t0.frac_accum = 0;
                    t0.paused = false;
                }
                _ => {
                    if t0.waiting_first_blank {
                        t0.waiting_first_blank = false;
                        t0.paused = false;
                        t0.mode &= !1; // Switches to free-run mode after first HBlank!
                    }
                }
            }
            self.schedule_dirty[0] = true;
        }

        // Timer 1: if clocked by HBlank (`clock_source & 1 != 0`), advance +1 tick!
        if (self.counters[1].clock_source() & 1) != 0 {
            self.counters[1].last_sync_cycle = now_cycle;
            if self.counters[1].advance_ticks(1) {
                irq_mask |= 1 << 5;
            }
        }

        irq_mask
    }

    /// Notifies Timer 0 that GPU HBlank has ended.
    pub fn on_hblank_end(&mut self, now_cycle: u64, dot_div: u32, is_pal: bool) -> u16 {
        let mut irq_mask = 0u16;
        self.in_hblank = false;

        if self.sync_timer(0, now_cycle, dot_div, is_pal) {
            irq_mask |= 1 << 4;
        }
        let t0 = &mut self.counters[0];
        if t0.sync_enabled() {
            match t0.sync_mode() {
                0 => {
                    t0.paused = false;
                    self.schedule_dirty[0] = true;
                }
                2 => {
                    t0.paused = true;
                    self.schedule_dirty[0] = true;
                }
                _ => {}
            }
        }
        irq_mask
    }

    /// Notifies Timer 1 that GPU VBlank has started.
    pub fn on_vblank_start(&mut self, now_cycle: u64, dot_div: u32, is_pal: bool) -> u16 {
        let mut irq_mask = 0u16;
        self.in_vblank = true;

        if self.sync_timer(1, now_cycle, dot_div, is_pal) {
            irq_mask |= 1 << 5;
        }
        let t1 = &mut self.counters[1];
        if t1.sync_enabled() {
            match t1.sync_mode() {
                0 => t1.paused = true,
                1 => {
                    t1.counter = 0;
                    t1.frac_accum = 0;
                }
                2 => {
                    t1.counter = 0;
                    t1.frac_accum = 0;
                    t1.paused = false;
                }
                _ => {
                    if t1.waiting_first_blank {
                        t1.waiting_first_blank = false;
                        t1.paused = false;
                        t1.mode &= !1; // Switches to free-run after first VBlank!
                    }
                }
            }
            self.schedule_dirty[1] = true;
        }
        irq_mask
    }

    /// Notifies Timer 1 that GPU VBlank has ended.
    pub fn on_vblank_end(&mut self, now_cycle: u64, dot_div: u32, is_pal: bool) -> u16 {
        let mut irq_mask = 0u16;
        self.in_vblank = false;

        if self.sync_timer(1, now_cycle, dot_div, is_pal) {
            irq_mask |= 1 << 5;
        }
        let t1 = &mut self.counters[1];
        if t1.sync_enabled() {
            match t1.sync_mode() {
                0 => {
                    t1.paused = false;
                    self.schedule_dirty[1] = true;
                }
                2 => {
                    t1.paused = true;
                    self.schedule_dirty[1] = true;
                }
                _ => {}
            }
        }
        irq_mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timer2_sysclock_div8_target_reset_and_oneshot_vs_repeat_irq() {
        let mut timers = Timers::new();
        // Target = 10
        timers.write16(0x1F80_1128, 10, 0, 8, false);
        // Mode: SysClock/8 (bit 9), reset on target (bit 3), IRQ on target (bit 4), One-shot (bit 6 = 0)
        timers.write16(0x1F80_1124, (1 << 9) | (1 << 4) | (1 << 3), 0, 8, false);

        // Next IRQ delta should be exactly 10 * 8 = 80 CPU cycles
        assert_eq!(timers.next_irq_delta(2, 8, false), Some(80));

        // At cycle 79: counter = 9, no IRQ
        let (val, irq) = timers.read16(0x1F80_1120, 79, 8, false);
        assert_eq!(val, 9);
        assert_eq!(irq, None);

        // At cycle 80: hits target 10 -> fires IRQ6, sets mode bit 11, counter wraps? (10 % 11 = 10)
        let (val, irq) = timers.read16(0x1F80_1120, 80, 8, false);
        assert_eq!(val, 10);
        assert_eq!(irq, Some(6));

        // Reading Mode returns bit 11 set, then clears bit 11 on read!
        let (mode1, _) = timers.read16(0x1F80_1124, 80, 8, false);
        assert_ne!(mode1 & (1 << 11), 0);
        let (mode2, _) = timers.read16(0x1F80_1124, 80, 8, false);
        assert_eq!(mode2 & (1 << 11), 0);

        // One-shot must NOT fire again at next wrap (80 + 88 = 168)
        let (_, irq_again) = timers.read16(0x1F80_1120, 168, 8, false);
        assert_eq!(irq_again, None);

        // Timer 2 Sync Mode 0 stops counter completely!
        timers.write16(0x1F80_1124, 0x0001, 200, 8, false);
        let (stopped, _) = timers.read16(0x1F80_1120, 1000, 8, false);
        assert_eq!(stopped, 0);
    }

    #[test]
    fn timer1_hblank_clock_and_vblank_gate_modes() {
        let mut timers = Timers::new();
        // Timer 1: HBlank clock (bit 8), reset on target (bit 3), IRQ on target (bit 4), repeat (bit 6)
        timers.write16(0x1F80_1118, 3, 0, 8, false);
        timers.write16(
            0x1F80_1114,
            (1 << 8) | (1 << 6) | (1 << 4) | (1 << 3),
            0,
            8,
            false,
        );

        assert_eq!(timers.on_hblank_start(1000, 8, false), 0);
        assert_eq!(timers.on_hblank_start(2000, 8, false), 0);
        // 3rd HBlank reaches target=3 -> fires IRQ5 (bit 5)!
        assert_eq!(timers.on_hblank_start(3000, 8, false), 1 << 5);

        // Test Sync Mode 0 (pause during VBlank):
        timers.write16(0x1F80_1114, (1 << 8) | 0x0001, 4000, 8, false);
        timers.on_vblank_start(4500, 8, false);
        timers.on_hblank_start(5000, 8, false); // Paused during VBlank!
        let (v_paused, _) = timers.read16(0x1F80_1110, 5000, 8, false);
        assert_eq!(v_paused, 0);
        timers.on_vblank_end(6000, 8, false);
        timers.on_hblank_start(7000, 8, false); // Resumes after VBlank!
        let (v_resumed, _) = timers.read16(0x1F80_1110, 7000, 8, false);
        assert_eq!(v_resumed, 1);
    }

    #[test]
    fn timer0_dotclock_ticks_at_gpu_dot_rate_and_pauses_on_hblank() {
        let mut timers = Timers::new();
        // Timer 0: Dotclock (bit 8), sync mode 0 (pause during HBlank)
        timers.write16(0x1F80_1104, (1 << 8) | 0x0001, 0, 8, false);

        // At dot_div=8 (320px NTSC), ~6.7116 MHz -> ~0.19816 dots/CPU cycle -> 1000 CPU cycles ≈ 198 dots
        let (dots, _) = timers.read16(0x1F80_1100, 1000, 8, false);
        assert!(
            (196..=200).contains(&dots),
            "expected ~198 dots, got {dots}"
        );

        // Enter HBlank -> Timer 0 freezes until HBlank ends!
        timers.on_hblank_start(1000, 8, false);
        let (frozen, _) = timers.read16(0x1F80_1100, 2000, 8, false);
        assert_eq!(frozen, dots);
    }
}
