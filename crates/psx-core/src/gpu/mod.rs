pub mod cmd_log;
pub mod display;
pub mod raster;

pub use cmd_log::{Gp0Command, Gp0CommandLog, HwVertex, MAX_CMD_LOG_LEN, VramRect};
pub use display::{
    DisplayDepth, DisplayInfo, DisplayStandard, VRAM_HEIGHT, VRAM_PIXELS, VRAM_WIDTH, crc32_bytes,
    rgb555_to_rgba8, scanout_display_rgba8, scanout_vram_rgba8,
};
pub use raster::{DITHER_MATRIX, DrawEnv, DrawFlags, TextureDepth, Vertex};

use crate::bus::GpuBackend;
use crate::pgxp::PgxpVertex;
use crate::scheduler::MASTER_CLOCK_HZ;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// NTSC GPU clock frequency (`53.693175 MHz`).
pub const GPU_CLOCK_NTSC_HZ: u64 = 53_693_175;
/// PAL GPU clock frequency (`53.203425 MHz`).
pub const GPU_CLOCK_PAL_HZ: u64 = 53_203_425;
/// Total GPU clocks per NTSC scanline.
pub const NTSC_GPU_CLOCKS_PER_SCANLINE: u64 = 3_413;
/// Total GPU clocks per PAL scanline.
pub const PAL_GPU_CLOCKS_PER_SCANLINE: u64 = 3_406;

/// Hardware GP0 command FIFO capacity (`16` 32-bit words).
pub const GP0_FIFO_CAPACITY: usize = 16;

/// Scanline/Blanking edge notifications emitted by `SoftwareGpu` to drive `IRQ0` and Root Counters.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuTimingEdges {
    pub entered_hblank: bool,
    pub exited_hblank: bool,
    pub entered_vblank: bool,
    pub exited_vblank: bool,
    pub frame_complete: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct VramTransfer {
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    cur_x: u16,
    cur_y: u16,
    remaining_pixels: u32,
}

impl VramTransfer {
    #[inline]
    fn new(coord_word: u32, size_word: u32) -> Self {
        let x = (coord_word & 0x3FF) as u16;
        let y = ((coord_word >> 16) & 0x1FF) as u16;
        let w = ((((size_word & 0x3FF).wrapping_sub(1)) & 0x3FF) + 1) as u16;
        let h = (((((size_word >> 16) & 0x1FF).wrapping_sub(1)) & 0x1FF) + 1) as u16;
        let remaining_pixels = u32::from(w) * u32::from(h);
        Self {
            x,
            y,
            w,
            h,
            cur_x: 0,
            cur_y: 0,
            remaining_pixels,
        }
    }

    #[inline(always)]
    fn next_vram_index(&mut self) -> Option<usize> {
        if self.remaining_pixels == 0 {
            return None;
        }
        let vx = (usize::from(self.x) + usize::from(self.cur_x)) & (VRAM_WIDTH - 1);
        let vy = (usize::from(self.y) + usize::from(self.cur_y)) & (VRAM_HEIGHT - 1);
        self.cur_x += 1;
        if self.cur_x >= self.w {
            self.cur_x = 0;
            self.cur_y += 1;
        }
        self.remaining_pixels -= 1;
        Some(vy * VRAM_WIDTH + vx)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Gp0State {
    Idle,
    Collecting {
        expected: usize,
    },
    Polyline {
        gouraud: bool,
        semi_transparent: bool,
        color0: u32,
        prev_color: u32,
        prev_vertex: u32,
        next_color: u32,
        expecting_color: bool,
        has_prev_vertex: bool,
    },
    CpuToVram(VramTransfer),
}

fn alloc_boxed_vram() -> Box<[u16; VRAM_PIXELS]> {
    match vec![0u16; VRAM_PIXELS].into_boxed_slice().try_into() {
        Ok(arr) => arr,
        Err(_) => unreachable!("VRAM allocation always equals VRAM_PIXELS"),
    }
}

/// Full Phase 2 Sony PlayStation GPU (`CXD8561`) with 1 MB VRAM, GP0/GP1 state machine,
/// 16-word FIFO, bit-exact 1x software rasterizer, and NTSC/PAL scanline timing.
#[derive(Clone, Debug)]
pub struct SoftwareGpu {
    vram: Box<[u16; VRAM_PIXELS]>,
    fifo: [u32; GP0_FIFO_CAPACITY],
    fifo_pgxp: [PgxpVertex; GP0_FIFO_CAPACITY],
    fifo_len: usize,
    gp0_state: Gp0State,
    polyline_prev_pgxp: PgxpVertex,
    vram_to_cpu: Option<VramTransfer>,
    gpuread_latch: u32,

    // Rasterization environment & raw readback latches for GP1(10h)
    env: DrawEnv,
    tex_window_raw: u32,
    draw_area_tl_raw: u32,
    draw_area_br_raw: u32,
    draw_offset_raw: u32,
    draw_to_display: bool,
    tex_disable_allowed: bool,

    // Display & GP1 control state
    display_disabled: bool,
    dma_direction: u8,
    display_vram_x: u16,
    display_vram_y: u16,
    h_range_x1: u16,
    h_range_x2: u16,
    v_range_y1: u16,
    v_range_y2: u16,
    h_res1: u8,
    h_res2: bool,
    v_res_480: bool,
    is_pal: bool,
    is_24bit: bool,
    interlaced: bool,
    reverse_flag: bool,

    // IRQ1 latch & edge notification flag
    irq_active: bool,
    irq_edge_pending: bool,

    // Scanline / HBlank / VBlank state
    scanline: u16,
    odd_field: bool,
    in_hblank: bool,
    in_vblank: bool,
    /// Fractional remainder (`0..GPU_CLOCK_HZ`) for drift-free GPU-to-CPU cycle conversion.
    cpu_cycle_frac: u64,

    // Phase 4: Hardware renderer command log, PGXP 2D bypass, and bounded draw-busy timing
    cmd_log: Gp0CommandLog,
    cmd_log_enabled: bool,
    skip_raster: bool,
    pgxp_disable_2d: bool,
    active_upload_start: Option<u32>,
    clock_cycle: u64,
    draw_busy_until: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SoftwareGpuSnapshot {
    vram_bytes: Vec<u8>,
    fifo: [u32; GP0_FIFO_CAPACITY],
    fifo_len: usize,
    gp0_state: Gp0State,
    vram_to_cpu: Option<VramTransfer>,
    gpuread_latch: u32,
    env: DrawEnv,
    tex_window_raw: u32,
    draw_area_tl_raw: u32,
    draw_area_br_raw: u32,
    draw_offset_raw: u32,
    draw_to_display: bool,
    tex_disable_allowed: bool,
    display_disabled: bool,
    dma_direction: u8,
    display_vram_x: u16,
    display_vram_y: u16,
    h_range_x1: u16,
    h_range_x2: u16,
    v_range_y1: u16,
    v_range_y2: u16,
    h_res1: u8,
    h_res2: bool,
    v_res_480: bool,
    is_pal: bool,
    is_24bit: bool,
    interlaced: bool,
    reverse_flag: bool,
    irq_active: bool,
    irq_edge_pending: bool,
    scanline: u16,
    odd_field: bool,
    in_hblank: bool,
    in_vblank: bool,
    cpu_cycle_frac: u64,
}

impl Default for SoftwareGpu {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftwareGpu {
    #[must_use]
    pub fn new() -> Self {
        let mut gpu = Self {
            vram: alloc_boxed_vram(),
            fifo: [0; GP0_FIFO_CAPACITY],
            fifo_pgxp: [PgxpVertex::INVALID; GP0_FIFO_CAPACITY],
            fifo_len: 0,
            gp0_state: Gp0State::Idle,
            polyline_prev_pgxp: PgxpVertex::INVALID,
            vram_to_cpu: None,
            gpuread_latch: 0,
            env: DrawEnv::default(),
            tex_window_raw: 0,
            draw_area_tl_raw: 0,
            draw_area_br_raw: 0,
            draw_offset_raw: 0,
            draw_to_display: false,
            tex_disable_allowed: false,
            display_disabled: true,
            dma_direction: 0,
            display_vram_x: 0,
            display_vram_y: 0,
            h_range_x1: 0x200,
            h_range_x2: 0xC00,
            v_range_y1: 0x10,
            v_range_y2: 0x100,
            h_res1: 0,
            h_res2: false,
            v_res_480: false,
            is_pal: false,
            is_24bit: false,
            interlaced: false,
            reverse_flag: false,
            irq_active: false,
            irq_edge_pending: false,
            scanline: 0,
            odd_field: false,
            in_hblank: false,
            in_vblank: true,
            cpu_cycle_frac: 0,
            cmd_log: Gp0CommandLog::new(),
            cmd_log_enabled: false,
            skip_raster: false,
            pgxp_disable_2d: false,
            active_upload_start: None,
            clock_cycle: 0,
            draw_busy_until: 0,
        };
        gpu.soft_reset();
        gpu
    }

    /// Executes `GP1(00h)` Soft Reset (preserves VRAM contents, resets control/drawing state).
    pub fn soft_reset(&mut self) {
        self.fifo_len = 0;
        self.fifo_pgxp.fill(PgxpVertex::INVALID);
        self.gp0_state = Gp0State::Idle;
        self.polyline_prev_pgxp = PgxpVertex::INVALID;
        self.active_upload_start = None;
        self.draw_busy_until = 0;
        self.vram_to_cpu = None;
        self.irq_active = false;
        self.irq_edge_pending = false;

        self.env = DrawEnv::default();
        self.tex_window_raw = 0;
        self.draw_area_tl_raw = 0;
        self.draw_area_br_raw = 0;
        self.draw_offset_raw = 0;
        self.draw_to_display = false;
        self.tex_disable_allowed = false;

        self.display_disabled = true;
        self.dma_direction = 0;
        self.display_vram_x = 0;
        self.display_vram_y = 0;
        self.h_range_x1 = 0x200;
        self.h_range_x2 = 0xC00;
        self.v_range_y1 = 0x10;
        self.v_range_y2 = 0x100;
        self.h_res1 = 0;
        self.h_res2 = false;
        self.v_res_480 = false;
        self.is_pal = false;
        self.is_24bit = false;
        self.interlaced = false;
        self.reverse_flag = false;
    }

    /// Direct immutable access to 1 MB (`1024x512` `u16`) VRAM.
    #[inline(always)]
    #[must_use]
    pub fn vram(&self) -> &[u16; VRAM_PIXELS] {
        &self.vram
    }

    /// Direct mutable access to 1 MB (`1024x512` `u16`) VRAM (for tests/debugging).
    #[inline(always)]
    #[must_use]
    pub fn vram_mut(&mut self) -> &mut [u16; VRAM_PIXELS] {
        &mut self.vram
    }

    #[inline(always)]
    pub fn set_cmd_log_enabled(&mut self, enabled: bool) {
        self.cmd_log_enabled = enabled;
        if !enabled {
            self.cmd_log.clear();
            self.cmd_log.pending_readback = None;
            self.active_upload_start = None;
        }
    }

    #[inline(always)]
    pub fn set_skip_raster(&mut self, skip: bool) {
        self.skip_raster = skip;
    }

    #[inline(always)]
    pub fn set_pgxp_disable_2d(&mut self, disable: bool) {
        self.pgxp_disable_2d = disable;
    }

    #[inline(always)]
    #[must_use]
    pub fn cmd_log(&self) -> &Gp0CommandLog {
        &self.cmd_log
    }

    #[inline(always)]
    #[must_use]
    pub fn cmd_log_mut(&mut self) -> &mut Gp0CommandLog {
        &mut self.cmd_log
    }

    #[inline(always)]
    pub fn take_pending_readback(&mut self) -> Option<VramRect> {
        self.cmd_log.pending_readback.take()
    }

    #[inline(always)]
    fn record_draw_busy(&mut self, work_units: u64) {
        if self.clock_cycle > 0 && work_units > 0 {
            let ticks = (work_units / 16).clamp(2, 2_048);
            self.draw_busy_until = self
                .draw_busy_until
                .max(self.clock_cycle)
                .saturating_add(ticks);
        }
    }

    #[inline(always)]
    #[must_use]
    pub const fn in_hblank(&self) -> bool {
        self.in_hblank
    }

    #[inline(always)]
    #[must_use]
    pub const fn in_vblank(&self) -> bool {
        self.in_vblank
    }

    #[inline(always)]
    #[must_use]
    pub const fn current_scanline(&self) -> u16 {
        self.scanline
    }

    /// Active horizontal dotclock divider (`4`, `5`, `7`, `8`, or `10` GPU clocks per pixel).
    #[inline(always)]
    #[must_use]
    pub const fn horizontal_dotclock_divider(&self) -> u32 {
        if self.h_res2 {
            7 // 368px
        } else {
            match self.h_res1 & 3 {
                0 => 10, // 256px
                1 => 8,  // 320px
                2 => 5,  // 512px
                _ => 4,  // 640px
            }
        }
    }

    /// Nominal horizontal mode resolution (`256`, `320`, `368`, `512`, or `640`).
    #[inline(always)]
    #[must_use]
    pub const fn nominal_width(&self) -> u32 {
        if self.h_res2 {
            368
        } else {
            match self.h_res1 & 3 {
                0 => 256,
                1 => 320,
                2 => 512,
                _ => 640,
            }
        }
    }

    /// Active display metadata derived from `GP1(03h, 05h, 06h, 07h, 08h)`.
    #[must_use]
    pub fn current_display_info(&self) -> DisplayInfo {
        let dot_div = self.horizontal_dotclock_divider();
        let nom_w = self.nominal_width();
        let nom_h = if self.v_res_480 && self.interlaced {
            480
        } else {
            240
        };

        // Compute cropped width from GP1(06h) horizontal display range (PSX-SPX formula)
        let width = if self.h_range_x2 > self.h_range_x1 {
            let raw_dots = u32::from(self.h_range_x2 - self.h_range_x1) / dot_div;
            let aligned = (raw_dots + 2) & !3;
            if aligned == 0 {
                nom_w
            } else {
                aligned.min(640)
            }
        } else {
            nom_w
        };

        // Compute cropped height from GP1(07h) vertical display range
        let height = if self.v_range_y2 > self.v_range_y1 {
            let mut lines = u32::from(self.v_range_y2 - self.v_range_y1);
            if self.v_res_480 && self.interlaced {
                lines *= 2;
            }
            lines.clamp(1, 480)
        } else {
            nom_h
        };

        DisplayInfo {
            width,
            height,
            nominal_width: nom_w,
            nominal_height: nom_h,
            vram_x: self.display_vram_x,
            vram_y: self.display_vram_y,
            dotclock_divider: dot_div,
            depth: if self.is_24bit {
                DisplayDepth::Bits24
            } else {
                DisplayDepth::Bits15
            },
            standard: if self.is_pal {
                DisplayStandard::Pal
            } else {
                DisplayStandard::Ntsc
            },
            interlaced: self.interlaced,
            display_disabled: self.display_disabled,
            dar_num: 4,
            dar_den: 3,
        }
    }

    /// Converts a GPU-clock span into CPU cycles while preserving the fractional remainder.
    fn gpu_clocks_to_cpu_cycles(&mut self, gpu_clocks: u64) -> u64 {
        let gpu_hz = if self.is_pal {
            GPU_CLOCK_PAL_HZ
        } else {
            GPU_CLOCK_NTSC_HZ
        };
        let numer = gpu_clocks * MASTER_CLOCK_HZ + self.cpu_cycle_frac;
        let cpu_cycles = numer / gpu_hz;
        self.cpu_cycle_frac = numer % gpu_hz;
        cpu_cycles.max(1)
    }

    /// Total GPU clocks per scanline (`3413` NTSC / `3406` PAL) and active visible GPU clocks.
    #[inline]
    fn scanline_clock_split(&self) -> (u64, u64) {
        let total = if self.is_pal {
            PAL_GPU_CLOCKS_PER_SCANLINE
        } else {
            NTSC_GPU_CLOCKS_PER_SCANLINE
        };
        let visible = if self.h_range_x2 > self.h_range_x1 {
            u64::from(self.h_range_x2 - self.h_range_x1).clamp(256, total - 256)
        } else {
            2560
        };
        (visible, total - visible)
    }

    /// Total scanlines in the current field (`263` NTSC progressive, `262`/`263` NTSC interlaced,
    /// `314` PAL progressive, `312`/`313` PAL interlaced).
    #[inline]
    fn total_scanlines_in_field(&self) -> u16 {
        if self.is_pal {
            if self.interlaced {
                if self.odd_field { 313 } else { 312 }
            } else {
                314
            }
        } else if self.interlaced {
            if self.odd_field { 263 } else { 262 }
        } else {
            263
        }
    }

    /// Returns CPU cycles until the next HBlank start edge (from start of scanline).
    pub fn next_hblank_start_cycles(&mut self) -> u64 {
        let (visible, _) = self.scanline_clock_split();
        self.gpu_clocks_to_cpu_cycles(visible)
    }

    /// Returns CPU cycles from HBlank start until the end of the current scanline.
    pub fn next_hblank_end_cycles(&mut self) -> u64 {
        let (_, hblank) = self.scanline_clock_split();
        self.gpu_clocks_to_cpu_cycles(hblank)
    }

    /// Called at horizontal blanking start on the current scanline.
    pub fn enter_hblank(&mut self) -> GpuTimingEdges {
        let was_hblank = self.in_hblank;
        self.in_hblank = true;
        GpuTimingEdges {
            entered_hblank: !was_hblank,
            ..GpuTimingEdges::default()
        }
    }

    /// Called at the end of HBlank (start of the next scanline), advancing scanline & VBlank state.
    pub fn finish_scanline(&mut self) -> GpuTimingEdges {
        let mut edges = GpuTimingEdges {
            exited_hblank: self.in_hblank,
            ..GpuTimingEdges::default()
        };
        self.in_hblank = false;

        self.scanline += 1;
        let total = self.total_scanlines_in_field();
        if self.scanline >= total {
            self.scanline = 0;
            self.odd_field = !self.odd_field;
            self.draw_busy_until = 0;
            edges.frame_complete = true;
        }

        let in_active_vertical =
            self.scanline >= self.v_range_y1 && self.scanline < self.v_range_y2;
        let next_vblank = !in_active_vertical;
        if next_vblank && !self.in_vblank {
            edges.entered_vblank = true;
        } else if !next_vblank && self.in_vblank {
            edges.exited_vblank = true;
        }
        self.in_vblank = next_vblank;
        edges
    }

    // ========================================================================
    // GP0 Command Decoding & Execution
    // ========================================================================

    #[inline]
    fn apply_texpage_bits(&mut self, texpage: u32, update_env_extra: bool) {
        self.env.texpage_x = ((texpage & 0x0F) as usize) * 64;
        self.env.texpage_y = (((texpage >> 4) & 1) as usize) * 256;
        self.env.semi_mode = ((texpage >> 5) & 3) as u8;
        self.env.tex_depth = TextureDepth::from_bits(texpage >> 7);
        // Hardware clears GPUSTAT.15 (tex_disable) on E1h / textured-poly writes when GP1(09h) == 0,
        // while GP1(09h, 0) alone preserves the previously latched bit until the next write!
        self.env.tex_disable = self.tex_disable_allowed && ((texpage & (1 << 11)) != 0);
        if update_env_extra {
            self.env.dither = (texpage & (1 << 9)) != 0;
            self.draw_to_display = (texpage & (1 << 10)) != 0;
            self.env.texrect_x_flip = (texpage & (1 << 12)) != 0;
            self.env.texrect_y_flip = (texpage & (1 << 13)) != 0;
        }
    }

    fn gp0_word_count(cmd: u8) -> usize {
        match cmd {
            // Environment / Misc
            0x00 | 0x01 | 0x1F | 0xE1..=0xE6 => 1,
            // Quick Fill Rectangle in VRAM
            0x02 => 3,
            // Polygons (0x20..=0x3F)
            0x20..=0x3F => {
                let gouraud = (cmd & 0x10) != 0;
                let quad = (cmd & 0x08) != 0;
                let textured = (cmd & 0x04) != 0;
                let verts = if quad { 4 } else { 3 };
                let per_vert = 1 + usize::from(textured) + usize::from(gouraud);
                // First vertex color is packed inside command word 0
                if gouraud {
                    verts * per_vert
                } else {
                    1 + verts * per_vert
                }
            }
            // Single Lines (0x40..=0x5F with bit 3 == 0)
            0x40..=0x5F if (cmd & 0x08) == 0 => {
                if (cmd & 0x10) != 0 {
                    4 // Gouraud single line: c0, v0, c1, v1
                } else {
                    3 // Flat single line: c0, v0, v1
                }
            }
            // Rectangles (0x60..=0x7F)
            0x60..=0x7F => {
                let textured = (cmd & 0x04) != 0;
                let variable_size = (cmd & 0x18) == 0;
                2 + usize::from(textured) + usize::from(variable_size)
            }
            // VRAM-to-VRAM Blit
            0x80..=0x9F => 4,
            // CPU-to-VRAM (0xA0..=0xBF) & VRAM-to-CPU (0xC0..=0xDF) headers
            0xA0..=0xDF => 3,
            _ => 1,
        }
    }

    fn push_gp0_word(&mut self, word: u32, pgxp: PgxpVertex) {
        match self.gp0_state {
            Gp0State::CpuToVram(mut xfer) => {
                self.write_cpu_to_vram_word(&mut xfer, word);
                self.gp0_state = if xfer.remaining_pixels == 0 {
                    if let Some(start) = self.active_upload_start.take()
                        && self.cmd_log_enabled
                    {
                        let len = (self.cmd_log.upload_pixels.len() as u32).saturating_sub(start);
                        self.cmd_log.push(Gp0Command::CpuToVramUpload {
                            rect: VramRect {
                                x: xfer.x,
                                y: xfer.y,
                                w: xfer.w,
                                h: xfer.h,
                            },
                            data_offset: start,
                            data_len: len,
                            force_mask_bit: self.env.force_mask_bit,
                            check_mask_bit: self.env.check_mask_bit,
                        });
                    }
                    Gp0State::Idle
                } else {
                    Gp0State::CpuToVram(xfer)
                };
            }
            Gp0State::Polyline {
                gouraud,
                semi_transparent,
                color0,
                mut prev_color,
                mut prev_vertex,
                mut next_color,
                mut expecting_color,
                mut has_prev_vertex,
            } => {
                // Hardware polyline terminator: `(word & 0xF000_F000) == 0x5000_5000`
                // Checked on vertex word (flat) or color word after >= 2 vertices (Gouraud)
                if has_prev_vertex
                    && (!gouraud || expecting_color)
                    && (word & 0xF000_F000) == 0x5000_5000
                {
                    self.gp0_state = Gp0State::Idle;
                    return;
                }

                if gouraud && expecting_color {
                    next_color = word;
                    expecting_color = false;
                } else if !has_prev_vertex {
                    prev_vertex = word;
                    self.polyline_prev_pgxp = pgxp;
                    prev_color = color0;
                    has_prev_vertex = true;
                    expecting_color = gouraud;
                } else {
                    let (x0, y0) = raster::decode_vertex_xy(prev_vertex, &self.env);
                    let (x1, y1) = raster::decode_vertex_xy(word, &self.env);
                    let (r0, g0, b0) = raster::decode_rgb8(prev_color);
                    let (r1, g1, b1) = if gouraud {
                        raster::decode_rgb8(next_color)
                    } else {
                        (r0, g0, b0)
                    };
                    if self.cmd_log_enabled {
                        self.emit_log_line(
                            x0,
                            y0,
                            r0,
                            g0,
                            b0,
                            prev_vertex,
                            self.polyline_prev_pgxp,
                            x1,
                            y1,
                            r1,
                            g1,
                            b1,
                            word,
                            pgxp,
                            gouraud,
                            semi_transparent,
                        );
                    }
                    if !self.skip_raster {
                        raster::draw_line(
                            &mut self.vram,
                            &self.env,
                            Vertex {
                                x: x0,
                                y: y0,
                                r: r0,
                                g: g0,
                                b: b0,
                                u: 0,
                                v: 0,
                            },
                            Vertex {
                                x: x1,
                                y: y1,
                                r: r1,
                                g: g1,
                                b: b1,
                                u: 0,
                                v: 0,
                            },
                            gouraud,
                            semi_transparent,
                        );
                    }
                    self.record_draw_busy(u64::from(x1.abs_diff(x0).max(y1.abs_diff(y0))));
                    prev_vertex = word;
                    self.polyline_prev_pgxp = pgxp;
                    if gouraud {
                        prev_color = next_color;
                        expecting_color = true;
                    }
                }

                self.gp0_state = Gp0State::Polyline {
                    gouraud,
                    semi_transparent,
                    color0,
                    prev_color,
                    prev_vertex,
                    next_color,
                    expecting_color,
                    has_prev_vertex,
                };
            }
            Gp0State::Idle => {
                let cmd = (word >> 24) as u8;
                // Polyline commands (0x48..=0x5F with bit 3 set) stream arbitrarily many vertices
                if (0x40..=0x5F).contains(&cmd) && (cmd & 0x08) != 0 {
                    let gouraud = (cmd & 0x10) != 0;
                    let semi_transparent = (cmd & 0x02) != 0;
                    self.gp0_state = Gp0State::Polyline {
                        gouraud,
                        semi_transparent,
                        color0: word,
                        prev_color: word,
                        prev_vertex: 0,
                        next_color: word,
                        expecting_color: false,
                        has_prev_vertex: false,
                    };
                    return;
                }

                let expected = Self::gp0_word_count(cmd);
                self.fifo[0] = word;
                self.fifo_pgxp[0] = pgxp;
                self.fifo_len = 1;
                if expected <= 1 {
                    self.execute_gp0_fifo();
                } else {
                    self.gp0_state = Gp0State::Collecting { expected };
                }
            }
            Gp0State::Collecting { expected } => {
                debug_assert!(self.fifo_len < GP0_FIFO_CAPACITY);
                self.fifo[self.fifo_len] = word;
                self.fifo_pgxp[self.fifo_len] = pgxp;
                self.fifo_len += 1;
                if self.fifo_len >= expected {
                    self.gp0_state = Gp0State::Idle;
                    self.execute_gp0_fifo();
                }
            }
        }
    }

    fn write_cpu_to_vram_word(&mut self, xfer: &mut VramTransfer, word: u32) {
        let log_pixels = self.cmd_log_enabled && self.active_upload_start.is_some();
        for half in [word as u16, (word >> 16) as u16] {
            let Some(idx) = xfer.next_vram_index() else {
                break;
            };
            if log_pixels {
                self.cmd_log.upload_pixels.push(half);
            }
            if self.env.check_mask_bit && (self.vram[idx] & 0x8000) != 0 {
                continue;
            }
            let mask = if self.env.force_mask_bit { 0x8000 } else { 0 };
            self.vram[idx] = half | mask;
        }
    }

    fn execute_gp0_fifo(&mut self) {
        let w0 = self.fifo[0];
        let cmd = (w0 >> 24) as u8;
        self.fifo_len = 0;

        match cmd {
            // NOP & Clear Texture Cache
            0x00 | 0x01 => {}
            // Quick Fill Rectangle in VRAM (ignores Drawing Area, Offset, and Mask Bit!)
            0x02 => {
                let r5 = ((w0 >> 3) & 0x1F) as u16;
                let g5 = ((w0 >> 11) & 0x1F) as u16;
                let b5 = ((w0 >> 19) & 0x1F) as u16;
                let color15 = r5 | (g5 << 5) | (b5 << 10); // Bit 15 always 0!

                let w1 = self.fifo[1];
                let w2 = self.fifo[2];
                let x0 = (w1 & 0x3F0) as usize;
                let y0 = ((w1 >> 16) & 0x1FF) as usize;
                let w = (((w2 & 0x3FF) + 0x0F) & !0x0F) as usize;
                let h = ((w2 >> 16) & 0x1FF) as usize;

                if self.cmd_log_enabled && w > 0 && h > 0 {
                    self.cmd_log.push(Gp0Command::FillRect {
                        x: x0 as u16,
                        y: y0 as u16,
                        w: w as u16,
                        h: h as u16,
                        r5: r5 as u8,
                        g5: g5 as u8,
                        b5: b5 as u8,
                    });
                }
                if !self.skip_raster {
                    for dy in 0..h {
                        let row = ((y0 + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                        for dx in 0..w {
                            let col = (x0 + dx) & (VRAM_WIDTH - 1);
                            self.vram[row + col] = color15;
                        }
                    }
                }
                self.record_draw_busy((w as u64).saturating_mul(h as u64) / 2);
            }
            // Interrupt Request (IRQ1)
            0x1F => {
                if !self.irq_active {
                    self.irq_active = true;
                    self.irq_edge_pending = true;
                }
            }
            // Polygons (Triangles & Quads)
            0x20..=0x3F => self.exec_gp0_polygon(cmd),
            // Single Lines
            0x40..=0x5F => self.exec_gp0_single_line(cmd),
            // Rectangles
            0x60..=0x7F => self.exec_gp0_rect(cmd),
            // VRAM-to-VRAM Blit (respects GP0(E6h) Mask Bit check/set and 1024x512 wrap)
            0x80..=0x9F => {
                let src_x = (self.fifo[1] & 0x3FF) as usize;
                let src_y = ((self.fifo[1] >> 16) & 0x1FF) as usize;
                let dst_x = (self.fifo[2] & 0x3FF) as usize;
                let dst_y = ((self.fifo[2] >> 16) & 0x1FF) as usize;
                let w = ((((self.fifo[3] & 0x3FF).wrapping_sub(1)) & 0x3FF) + 1) as usize;
                let h = (((((self.fifo[3] >> 16) & 0x1FF).wrapping_sub(1)) & 0x1FF) + 1) as usize;
                let force_mask = if self.env.force_mask_bit { 0x8000 } else { 0 };

                if self.cmd_log_enabled {
                    self.cmd_log.push(Gp0Command::VramBlit {
                        src_x: src_x as u16,
                        src_y: src_y as u16,
                        dst_x: dst_x as u16,
                        dst_y: dst_y as u16,
                        w: w as u16,
                        h: h as u16,
                        force_mask_bit: self.env.force_mask_bit,
                        check_mask_bit: self.env.check_mask_bit,
                    });
                }
                if !self.skip_raster {
                    for dy in 0..h {
                        let sy = ((src_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                        let ty = ((dst_y + dy) & (VRAM_HEIGHT - 1)) * VRAM_WIDTH;
                        for dx in 0..w {
                            let px = self.vram[sy + ((src_x + dx) & (VRAM_WIDTH - 1))];
                            let dst_idx = ty + ((dst_x + dx) & (VRAM_WIDTH - 1));
                            if self.env.check_mask_bit && (self.vram[dst_idx] & 0x8000) != 0 {
                                continue;
                            }
                            self.vram[dst_idx] = px | force_mask;
                        }
                    }
                }
                self.record_draw_busy((w as u64).saturating_mul(h as u64));
            }
            // CPU-to-VRAM Image Transfer
            0xA0..=0xBF => {
                let xfer = VramTransfer::new(self.fifo[1], self.fifo[2]);
                if self.cmd_log_enabled {
                    self.active_upload_start = Some(self.cmd_log.upload_pixels.len() as u32);
                }
                self.gp0_state = Gp0State::CpuToVram(xfer);
            }
            // VRAM-to-CPU Image Transfer
            0xC0..=0xDF => {
                let xfer = VramTransfer::new(self.fifo[1], self.fifo[2]);
                if self.cmd_log_enabled {
                    self.cmd_log.pending_readback = Some(VramRect {
                        x: xfer.x,
                        y: xfer.y,
                        w: xfer.w,
                        h: xfer.h,
                    });
                }
                self.vram_to_cpu = Some(xfer);
            }
            // Draw Mode Setting (`GP0(E1h)`)
            0xE1 => self.apply_texpage_bits(w0, true),
            // Texture Window Setting (`GP0(E2h)`)
            0xE2 => {
                self.tex_window_raw = w0 & 0x000F_FFFF;
                self.env.tex_win_mask_x = (w0 & 0x1F) as u8;
                self.env.tex_win_mask_y = ((w0 >> 5) & 0x1F) as u8;
                self.env.tex_win_off_x = ((w0 >> 10) & 0x1F) as u8;
                self.env.tex_win_off_y = ((w0 >> 15) & 0x1F) as u8;
            }
            // Set Drawing Area Top-Left (`GP0(E3h)`)
            0xE3 => {
                self.draw_area_tl_raw = w0 & 0x000F_FFFF;
                self.env.draw_x1 = (w0 & 0x3FF) as i32;
                self.env.draw_y1 = ((w0 >> 10) & 0x1FF) as i32;
            }
            // Set Drawing Area Bottom-Right (`GP0(E4h)`)
            0xE4 => {
                self.draw_area_br_raw = w0 & 0x000F_FFFF;
                self.env.draw_x2 = (w0 & 0x3FF) as i32;
                self.env.draw_y2 = ((w0 >> 10) & 0x1FF) as i32;
            }
            // Set Drawing Offset (`GP0(E5h)`)
            0xE5 => {
                self.draw_offset_raw = w0 & 0x003F_FFFF;
                self.env.offset_x = raster::sign_extend_11(w0);
                self.env.offset_y = raster::sign_extend_11(w0 >> 11);
            }
            // Mask Bit Setting (`GP0(E6h)`)
            0xE6 => {
                self.env.force_mask_bit = (w0 & 1) != 0;
                self.env.check_mask_bit = (w0 & 2) != 0;
            }
            _ => {}
        }
    }

    fn build_hw_triangle(
        &self,
        verts: [Vertex; 3],
        words: [u32; 3],
        pgxps: [PgxpVertex; 3],
    ) -> [HwVertex; 3] {
        let all_valid = (0..3).all(|i| pgxps[i].matches_word(words[i]));
        let use_pgxp = if all_valid {
            if self.pgxp_disable_2d {
                let z_min = pgxps[0].z.min(pgxps[1].z).min(pgxps[2].z);
                let z_max = pgxps[0].z.max(pgxps[1].z).max(pgxps[2].z);
                (z_max - z_min) >= 1e-3
            } else {
                true
            }
        } else {
            false
        };
        let ox = self.env.offset_x as f32;
        let oy = self.env.offset_y as f32;
        let mut out = [HwVertex::default(); 3];
        for i in 0..3 {
            let (x, y, w, pv) = if use_pgxp {
                (pgxps[i].x + ox, pgxps[i].y + oy, pgxps[i].z.max(1.0), true)
            } else {
                (verts[i].x as f32, verts[i].y as f32, 1.0, false)
            };
            out[i] = HwVertex {
                x,
                y,
                w,
                r: verts[i].r,
                g: verts[i].g,
                b: verts[i].b,
                u: verts[i].u,
                v: verts[i].v,
                pgxp_valid: pv,
            };
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_log_line(
        &mut self,
        x0: i32,
        y0: i32,
        r0: u8,
        g0: u8,
        b0: u8,
        w0: u32,
        p0: PgxpVertex,
        x1: i32,
        y1: i32,
        r1: u8,
        g1: u8,
        b1: u8,
        w1: u32,
        p1: PgxpVertex,
        gouraud: bool,
        semi_transparent: bool,
    ) {
        if (x1 - x0).abs() >= 1024 || (y1 - y0).abs() >= 512 {
            return;
        }
        let use_pgxp = p0.matches_word(w0) && p1.matches_word(w1);
        let ox = self.env.offset_x as f32;
        let oy = self.env.offset_y as f32;
        let v0 = HwVertex {
            x: if use_pgxp { p0.x + ox } else { x0 as f32 },
            y: if use_pgxp { p0.y + oy } else { y0 as f32 },
            w: 1.0,
            r: r0,
            g: g0,
            b: b0,
            u: 0,
            v: 0,
            pgxp_valid: use_pgxp,
        };
        let v1 = HwVertex {
            x: if use_pgxp { p1.x + ox } else { x1 as f32 },
            y: if use_pgxp { p1.y + oy } else { y1 as f32 },
            w: 1.0,
            r: r1,
            g: g1,
            b: b1,
            u: 0,
            v: 0,
            pgxp_valid: use_pgxp,
        };
        self.cmd_log.push(Gp0Command::Line {
            verts: [v0, v1],
            env: self.env,
            gouraud,
            semi_transparent,
        });
    }

    fn exec_gp0_polygon(&mut self, cmd: u8) {
        let gouraud = (cmd & 0x10) != 0;
        let quad = (cmd & 0x08) != 0;
        let textured = (cmd & 0x04) != 0;
        let semi_transparent = (cmd & 0x02) != 0;
        let raw_texture = (cmd & 0x01) != 0;

        let count = if quad { 4 } else { 3 };
        let mut verts = [Vertex::default(); 4];
        let mut vert_words = [0u32; 4];
        let mut vert_pgxp = [PgxpVertex::INVALID; 4];
        let mut clut_u16 = 0u16;
        let mut texpage_u16 = 0u16;

        let (flat_r, flat_g, flat_b) = raster::decode_rgb8(self.fifo[0]);
        let mut idx = 0usize;

        for i in 0..count {
            let (r, g, b) = if gouraud {
                let c = raster::decode_rgb8(self.fifo[idx]);
                idx += 1;
                c
            } else {
                if i == 0 {
                    idx = 1;
                }
                (flat_r, flat_g, flat_b)
            };

            let vw = self.fifo[idx];
            vert_words[i] = vw;
            vert_pgxp[i] = self.fifo_pgxp[idx];
            let (x, y) = raster::decode_vertex_xy(vw, &self.env);
            idx += 1;

            let (u, v) = if textured {
                let uv_word = self.fifo[idx];
                idx += 1;
                if i == 0 {
                    clut_u16 = (uv_word >> 16) as u16;
                } else if i == 1 {
                    texpage_u16 = (uv_word >> 16) as u16;
                }
                ((uv_word & 0xFF) as u8, ((uv_word >> 8) & 0xFF) as u8)
            } else {
                (0, 0)
            };

            verts[i] = Vertex {
                x,
                y,
                r,
                g,
                b,
                u,
                v,
            };
        }

        // Textured polygons update GPUSTAT texpage bits 0..8 (+ tex_disable if allowed)
        if textured {
            self.apply_texpage_bits(u32::from(texpage_u16), false);
        }

        let clut = raster::decode_clut(clut_u16);
        let flags = DrawFlags {
            gouraud,
            textured,
            semi_transparent,
            raw_texture,
        };

        if self.cmd_log_enabled {
            let mut emit_tri = |a: usize, b: usize, c: usize| {
                let min_x = verts[a].x.min(verts[b].x).min(verts[c].x);
                let max_x = verts[a].x.max(verts[b].x).max(verts[c].x);
                let min_y = verts[a].y.min(verts[b].y).min(verts[c].y);
                let max_y = verts[a].y.max(verts[b].y).max(verts[c].y);
                if (max_x - min_x) >= 1024 || (max_y - min_y) >= 512 {
                    return;
                }
                let hw = self.build_hw_triangle(
                    [verts[a], verts[b], verts[c]],
                    [vert_words[a], vert_words[b], vert_words[c]],
                    [vert_pgxp[a], vert_pgxp[b], vert_pgxp[c]],
                );
                self.cmd_log.push(Gp0Command::Triangle {
                    verts: hw,
                    env: self.env,
                    flags,
                    clut_x: clut.0 as u16,
                    clut_y: clut.1 as u16,
                });
            };
            emit_tri(0, 1, 2);
            if quad {
                emit_tri(1, 2, 3);
            }
        }

        if !self.skip_raster {
            if quad {
                raster::draw_quad(
                    &mut self.vram,
                    &self.env,
                    verts[0],
                    verts[1],
                    verts[2],
                    verts[3],
                    flags,
                    clut,
                );
            } else {
                raster::draw_triangle(
                    &mut self.vram,
                    &self.env,
                    verts[0],
                    verts[1],
                    verts[2],
                    flags,
                    clut,
                );
            }
        }
        let span_x = verts[..count]
            .iter()
            .map(|v| v.x)
            .max()
            .unwrap_or(0)
            .saturating_sub(verts[..count].iter().map(|v| v.x).min().unwrap_or(0))
            .clamp(0, 1024) as u64;
        let span_y = verts[..count]
            .iter()
            .map(|v| v.y)
            .max()
            .unwrap_or(0)
            .saturating_sub(verts[..count].iter().map(|v| v.y).min().unwrap_or(0))
            .clamp(0, 512) as u64;
        self.record_draw_busy(span_x.saturating_mul(span_y) / 2);
    }

    fn exec_gp0_single_line(&mut self, cmd: u8) {
        let gouraud = (cmd & 0x10) != 0;
        let semi_transparent = (cmd & 0x02) != 0;
        let (r0, g0, b0) = raster::decode_rgb8(self.fifo[0]);
        let w0 = self.fifo[1];
        let p0 = self.fifo_pgxp[1];
        let (x0, y0) = raster::decode_vertex_xy(w0, &self.env);
        let (r1, g1, b1, x1, y1, w1, p1) = if gouraud {
            let (r, g, b) = raster::decode_rgb8(self.fifo[2]);
            let w = self.fifo[3];
            let p = self.fifo_pgxp[3];
            let (x, y) = raster::decode_vertex_xy(w, &self.env);
            (r, g, b, x, y, w, p)
        } else {
            let w = self.fifo[2];
            let p = self.fifo_pgxp[2];
            let (x, y) = raster::decode_vertex_xy(w, &self.env);
            (r0, g0, b0, x, y, w, p)
        };
        if self.cmd_log_enabled {
            self.emit_log_line(
                x0,
                y0,
                r0,
                g0,
                b0,
                w0,
                p0,
                x1,
                y1,
                r1,
                g1,
                b1,
                w1,
                p1,
                gouraud,
                semi_transparent,
            );
        }
        if !self.skip_raster {
            raster::draw_line(
                &mut self.vram,
                &self.env,
                Vertex {
                    x: x0,
                    y: y0,
                    r: r0,
                    g: g0,
                    b: b0,
                    u: 0,
                    v: 0,
                },
                Vertex {
                    x: x1,
                    y: y1,
                    r: r1,
                    g: g1,
                    b: b1,
                    u: 0,
                    v: 0,
                },
                gouraud,
                semi_transparent,
            );
        }
        self.record_draw_busy(u64::from(x1.abs_diff(x0).max(y1.abs_diff(y0))));
    }

    fn exec_gp0_rect(&mut self, cmd: u8) {
        let textured = (cmd & 0x04) != 0;
        let semi_transparent = (cmd & 0x02) != 0;
        let raw_texture = (cmd & 0x01) != 0;
        let size_mode = (cmd >> 3) & 3;

        let (r, g, b) = raster::decode_rgb8(self.fifo[0]);
        let (x0, y0) = raster::decode_vertex_xy(self.fifo[1], &self.env);

        let mut idx = 2usize;
        let (u0, v0, clut_u16) = if textured {
            let uv_word = self.fifo[idx];
            idx += 1;
            (
                (uv_word & 0xFF) as u8,
                ((uv_word >> 8) & 0xFF) as u8,
                (uv_word >> 16) as u16,
            )
        } else {
            (0, 0, 0)
        };

        let (width, height) = match size_mode {
            0 => {
                let sz = self.fifo[idx];
                ((sz & 0x3FF) as i32, ((sz >> 16) & 0x1FF) as i32)
            }
            1 => (1, 1),
            2 => (8, 8),
            _ => (16, 16),
        };

        let (clut_x, clut_y) = raster::decode_clut(clut_u16);
        let flags = DrawFlags {
            gouraud: false,
            textured,
            semi_transparent,
            raw_texture,
        };
        if self.cmd_log_enabled && width > 0 && height > 0 {
            self.cmd_log.push(Gp0Command::Rect {
                x: x0 as i16,
                y: y0 as i16,
                w: width as i16,
                h: height as i16,
                r,
                g,
                b,
                u: u0,
                v: v0,
                env: self.env,
                flags,
                clut_x: clut_x as u16,
                clut_y: clut_y as u16,
            });
        }
        if !self.skip_raster {
            raster::draw_rect(
                &mut self.vram,
                &self.env,
                x0,
                y0,
                width,
                height,
                r,
                g,
                b,
                u0,
                v0,
                flags,
                clut_x,
                clut_y,
            );
        }
        self.record_draw_busy((width.max(0) as u64).saturating_mul(height.max(0) as u64));
    }
}

impl GpuBackend for SoftwareGpu {
    fn read_gpuread(&mut self) -> u32 {
        if let Some(mut xfer) = self.vram_to_cpu {
            let lo = xfer.next_vram_index().map_or(0u16, |idx| self.vram[idx]);
            let hi = xfer.next_vram_index().map_or(0u16, |idx| self.vram[idx]);
            let word = u32::from(lo) | (u32::from(hi) << 16);
            self.gpuread_latch = word;
            self.vram_to_cpu = if xfer.remaining_pixels == 0 {
                None
            } else {
                Some(xfer)
            };
            return word;
        }
        self.gpuread_latch
    }

    fn read_gpustat(&self) -> u32 {
        let mut st = 0u32;
        st |= ((self.env.texpage_x / 64) as u32) & 0x0F;
        st |= (((self.env.texpage_y / 256) as u32) & 1) << 4;
        st |= u32::from(self.env.semi_mode & 3) << 5;
        st |= u32::from(self.env.tex_depth as u8 & 3) << 7;
        st |= u32::from(self.env.dither) << 9;
        st |= u32::from(self.draw_to_display) << 10;
        st |= u32::from(self.env.force_mask_bit) << 11;
        st |= u32::from(self.env.check_mask_bit) << 12;

        // Bit 13: Interlace Field (1 in non-interlaced mode; current field in interlaced)
        let field_bit = if self.interlaced {
            u32::from(!self.odd_field)
        } else {
            1
        };
        st |= field_bit << 13;
        st |= u32::from(self.reverse_flag) << 14;
        st |= u32::from(self.env.tex_disable) << 15;
        st |= u32::from(self.h_res2) << 16;
        st |= u32::from(self.h_res1 & 3) << 17;
        // Bit 19: Vertical Resolution (hardware masks to 0 when interlace is disabled!)
        let v_res_bit = u32::from(self.v_res_480 && self.interlaced);
        st |= v_res_bit << 19;
        st |= u32::from(self.is_pal) << 20;
        st |= u32::from(self.is_24bit) << 21;
        st |= u32::from(self.interlaced) << 22;
        st |= u32::from(self.display_disabled) << 23;
        st |= u32::from(self.irq_active) << 24;

        let ready_cmd =
            matches!(self.gp0_state, Gp0State::Idle) && self.clock_cycle >= self.draw_busy_until;
        let ready_vram_to_cpu = self.vram_to_cpu.is_some();
        let ready_dma_block = true;

        let dma_req = match self.dma_direction & 3 {
            0 => false,
            1 => self.fifo_len < GP0_FIFO_CAPACITY,
            2 => ready_dma_block,
            _ => ready_vram_to_cpu,
        };

        st |= u32::from(dma_req) << 25;
        st |= u32::from(ready_cmd) << 26;
        st |= u32::from(ready_vram_to_cpu) << 27;
        st |= u32::from(ready_dma_block) << 28;
        st |= u32::from(self.dma_direction & 3) << 29;

        // Bit 31: Drawing even/odd lines (0 during VBlank; odd_field in 480i; scanline&1 in 240p)
        let lcf = if self.in_vblank {
            0
        } else if self.v_res_480 && self.interlaced {
            u32::from(self.odd_field)
        } else {
            u32::from(self.scanline & 1)
        };
        st |= lcf << 31;
        st
    }

    fn write_gp0(&mut self, word: u32) {
        self.push_gp0_word(word, PgxpVertex::INVALID);
    }

    fn write_gp0_with_pgxp(&mut self, word: u32, pgxp: PgxpVertex) {
        self.push_gp0_word(word, pgxp);
    }

    fn sync_clock(&mut self, now_cycle: u64) {
        self.clock_cycle = now_cycle;
    }

    fn set_pgxp_disable_2d(&mut self, disable: bool) {
        self.pgxp_disable_2d = disable;
    }

    fn write_gp1(&mut self, word: u32) {
        let cmd = (word >> 24) & 0x3F;
        match cmd {
            // Soft Reset
            0x00 => self.soft_reset(),
            // Reset Command Buffer
            0x01 => {
                self.fifo_len = 0;
                self.fifo_pgxp.fill(PgxpVertex::INVALID);
                self.gp0_state = Gp0State::Idle;
                self.active_upload_start = None;
                self.draw_busy_until = 0;
                self.vram_to_cpu = None;
            }
            // Acknowledge GPU Interrupt (`IRQ1`)
            0x02 => {
                self.irq_active = false;
            }
            // Display Enable (`0=On`, `1=Disabled`)
            0x03 => {
                self.display_disabled = (word & 1) != 0;
            }
            // DMA Direction (`0..3`)
            0x04 => {
                self.dma_direction = (word & 3) as u8;
            }
            // Start of Display Area in VRAM `(X, Y)`
            0x05 => {
                self.display_vram_x = (word & 0x3FF) as u16;
                self.display_vram_y = ((word >> 10) & 0x1FF) as u16;
            }
            // Horizontal Display Range `(X1, X2)`
            0x06 => {
                self.h_range_x1 = (word & 0xFFF) as u16;
                self.h_range_x2 = ((word >> 12) & 0xFFF) as u16;
            }
            // Vertical Display Range `(Y1, Y2)`
            0x07 => {
                self.v_range_y1 = (word & 0x3FF) as u16;
                self.v_range_y2 = ((word >> 10) & 0x3FF) as u16;
            }
            // Display Mode
            0x08 => {
                self.h_res1 = (word & 3) as u8;
                self.v_res_480 = (word & (1 << 2)) != 0;
                self.is_pal = (word & (1 << 3)) != 0;
                self.is_24bit = (word & (1 << 4)) != 0;
                self.interlaced = (word & (1 << 5)) != 0;
                self.h_res2 = (word & (1 << 6)) != 0;
                self.reverse_flag = (word & (1 << 7)) != 0;
            }
            // Texture Disable Allow (`GP1(09h)` on New GPU)
            0x09 => {
                self.tex_disable_allowed = (word & 1) != 0;
            }
            // Get GPU Info (`GP1(10h..=1Fh)`)
            0x10..=0x1F => match word & 0x0F {
                0x02 => self.gpuread_latch = self.tex_window_raw,
                0x03 => self.gpuread_latch = self.draw_area_tl_raw,
                0x04 => self.gpuread_latch = self.draw_area_br_raw,
                0x05 => self.gpuread_latch = self.draw_offset_raw,
                0x07 => self.gpuread_latch = 2,
                0x08 => self.gpuread_latch = 0,
                _ => {}
            },
            _ => {}
        }
    }

    fn toggle_interlace_field(&mut self) {
        self.odd_field = !self.odd_field;
    }

    fn take_irq_request(&mut self) -> bool {
        if self.irq_edge_pending {
            self.irq_edge_pending = false;
            true
        } else {
            false
        }
    }

    fn dotclock_divider(&self) -> u32 {
        self.horizontal_dotclock_divider()
    }

    fn is_pal(&self) -> bool {
        self.is_pal
    }

    fn enter_hblank(&mut self) -> GpuTimingEdges {
        SoftwareGpu::enter_hblank(self)
    }

    fn finish_scanline(&mut self) -> GpuTimingEdges {
        SoftwareGpu::finish_scanline(self)
    }

    fn next_hblank_start_cycles(&mut self) -> u64 {
        SoftwareGpu::next_hblank_start_cycles(self)
    }

    fn next_hblank_end_cycles(&mut self) -> u64 {
        SoftwareGpu::next_hblank_end_cycles(self)
    }

    fn display_info(&self) -> DisplayInfo {
        self.current_display_info()
    }

    fn render_display_rgba8(&self, out: &mut [u8]) -> DisplayInfo {
        let info = self.current_display_info();
        scanout_display_rgba8(&self.vram, &info, out);
        info
    }

    fn render_vram_rgba8(&self, out: &mut [u8]) {
        scanout_vram_rgba8(&self.vram, out);
    }

    fn save_state_bytes(&self) -> Result<Vec<u8>, &'static str> {
        let mut vram_bytes = Vec::with_capacity(VRAM_PIXELS * 2);
        for &px in self.vram.as_slice() {
            vram_bytes.extend_from_slice(&px.to_le_bytes());
        }
        let snap = SoftwareGpuSnapshot {
            vram_bytes,
            fifo: self.fifo,
            fifo_len: self.fifo_len,
            gp0_state: self.gp0_state,
            vram_to_cpu: self.vram_to_cpu,
            gpuread_latch: self.gpuread_latch,
            env: self.env,
            tex_window_raw: self.tex_window_raw,
            draw_area_tl_raw: self.draw_area_tl_raw,
            draw_area_br_raw: self.draw_area_br_raw,
            draw_offset_raw: self.draw_offset_raw,
            draw_to_display: self.draw_to_display,
            tex_disable_allowed: self.tex_disable_allowed,
            display_disabled: self.display_disabled,
            dma_direction: self.dma_direction,
            display_vram_x: self.display_vram_x,
            display_vram_y: self.display_vram_y,
            h_range_x1: self.h_range_x1,
            h_range_x2: self.h_range_x2,
            v_range_y1: self.v_range_y1,
            v_range_y2: self.v_range_y2,
            h_res1: self.h_res1,
            h_res2: self.h_res2,
            v_res_480: self.v_res_480,
            is_pal: self.is_pal,
            is_24bit: self.is_24bit,
            interlaced: self.interlaced,
            reverse_flag: self.reverse_flag,
            irq_active: self.irq_active,
            irq_edge_pending: self.irq_edge_pending,
            scanline: self.scanline,
            odd_field: self.odd_field,
            in_hblank: self.in_hblank,
            in_vblank: self.in_vblank,
            cpu_cycle_frac: self.cpu_cycle_frac,
        };
        postcard::to_allocvec(&snap).map_err(|_| "Failed to serialize SoftwareGpu state")
    }

    fn load_state_bytes(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let snap: SoftwareGpuSnapshot =
            postcard::from_bytes(bytes).map_err(|_| "Failed to deserialize SoftwareGpu state")?;
        if snap.vram_bytes.len() != VRAM_PIXELS * 2 {
            return Err("Invalid SoftwareGpu VRAM snapshot length");
        }
        for (dst, chunk) in self
            .vram
            .iter_mut()
            .zip(snap.vram_bytes.as_chunks::<2>().0.iter())
        {
            *dst = u16::from_le_bytes(*chunk);
        }
        self.fifo = snap.fifo;
        self.fifo_len = snap.fifo_len.min(GP0_FIFO_CAPACITY);
        self.gp0_state = snap.gp0_state;
        self.vram_to_cpu = snap.vram_to_cpu;
        self.gpuread_latch = snap.gpuread_latch;
        self.env = snap.env;
        self.tex_window_raw = snap.tex_window_raw;
        self.draw_area_tl_raw = snap.draw_area_tl_raw;
        self.draw_area_br_raw = snap.draw_area_br_raw;
        self.draw_offset_raw = snap.draw_offset_raw;
        self.draw_to_display = snap.draw_to_display;
        self.tex_disable_allowed = snap.tex_disable_allowed;
        self.display_disabled = snap.display_disabled;
        self.dma_direction = snap.dma_direction;
        self.display_vram_x = snap.display_vram_x;
        self.display_vram_y = snap.display_vram_y;
        self.h_range_x1 = snap.h_range_x1;
        self.h_range_x2 = snap.h_range_x2;
        self.v_range_y1 = snap.v_range_y1;
        self.v_range_y2 = snap.v_range_y2;
        self.h_res1 = snap.h_res1;
        self.h_res2 = snap.h_res2;
        self.v_res_480 = snap.v_res_480;
        self.is_pal = snap.is_pal;
        self.is_24bit = snap.is_24bit;
        self.interlaced = snap.interlaced;
        self.reverse_flag = snap.reverse_flag;
        self.irq_active = snap.irq_active;
        self.irq_edge_pending = snap.irq_edge_pending;
        self.scanline = snap.scanline;
        self.odd_field = snap.odd_field;
        self.in_hblank = snap.in_hblank;
        self.in_vblank = snap.in_vblank;
        self.cpu_cycle_frac = snap.cpu_cycle_frac;
        self.fifo_pgxp.fill(PgxpVertex::INVALID);
        self.polyline_prev_pgxp = PgxpVertex::INVALID;
        self.active_upload_start = None;
        self.draw_busy_until = 0;
        self.cmd_log.clear();
        self.cmd_log.pending_readback = None;
        Ok(())
    }

    fn vram_crc32(&self) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &px in self.vram.as_slice() {
            for b in px.to_le_bytes() {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
        }
        !crc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_full_draw_area(gpu: &mut SoftwareGpu) {
        gpu.write_gp0(0xE300_0000); // Top-left (0, 0)
        gpu.write_gp0(0xE407_FFFF); // Bottom-right (1023, 511)
        gpu.write_gp0(0xE500_0000); // Offset (0, 0)
        gpu.write_gp0(0xE600_0000); // Mask off
    }

    #[test]
    fn gp0_quick_fill_aligns_16_wraps_vram_and_ignores_draw_area_and_mask() {
        let mut gpu = SoftwareGpu::new();
        // Tiny draw area (0..0) + check_mask = 1 + pre-masked VRAM pixel
        gpu.write_gp0(0xE300_0000);
        gpu.write_gp0(0xE400_0000);
        gpu.write_gp0(0xE600_0003); // force + check mask
        gpu.vram_mut()[1023] = 0xFFFF; // masked pixel at (1023, 0)

        // Fill at x=1013 (masks to 1008!), y=0, w=20 (rounds up to 32 -> wraps 1008..1023 & 0..15!), h=2
        gpu.write_gp0(0x02F8_00F8); // R=31, G=0, B=31 -> 0x7C1F (bit 15 MUST be 0!)
        gpu.write_gp0(1013);
        gpu.write_gp0((2 << 16) | 20);

        assert_eq!(gpu.vram()[1008], 0x7C1F);
        assert_eq!(gpu.vram()[1023], 0x7C1F, "GP0(02h) must ignore mask bit");
        assert_eq!(gpu.vram()[0], 0x7C1F, "GP0(02h) must wrap across X=1024");
        assert_eq!(gpu.vram()[15], 0x7C1F);
        assert_eq!(gpu.vram()[16], 0x0000);
        assert_eq!(gpu.vram()[VRAM_WIDTH + 1008], 0x7C1F);
    }

    #[test]
    fn cpu_to_vram_vram_to_vram_and_vram_to_cpu_respect_mask_bit() {
        let mut gpu = SoftwareGpu::new();
        setup_full_draw_area(&mut gpu);

        // Pre-seed (10, 10) with mask bit set (0x8001), (11, 10) unmasked (0x0002)
        gpu.vram_mut()[10 * VRAM_WIDTH + 10] = 0x8001;
        gpu.vram_mut()[10 * VRAM_WIDTH + 11] = 0x0002;

        // Enable check_mask (bit 1) + force_mask (bit 0)
        gpu.write_gp0(0xE600_0003);

        // CPU->VRAM 2x1 at (10, 10) with pixels 0x1111, 0x2222
        gpu.write_gp0(0xA000_0000);
        gpu.write_gp0((10 << 16) | 10);
        gpu.write_gp0((1 << 16) | 2);
        gpu.write_gp0(0x2222_1111);

        // (10, 10) was masked -> preserved; (11, 10) updated with bit 15 forced!
        assert_eq!(gpu.vram()[10 * VRAM_WIDTH + 10], 0x8001);
        assert_eq!(gpu.vram()[10 * VRAM_WIDTH + 11], 0xA222);

        // VRAM->VRAM 2x1 from (10, 10) to (20, 10) with mask disabled
        gpu.write_gp0(0xE600_0000);
        gpu.write_gp0(0x8000_0000);
        gpu.write_gp0((10 << 16) | 10);
        gpu.write_gp0((10 << 16) | 20);
        gpu.write_gp0((1 << 16) | 2);

        // VRAM->CPU readback of (20, 10) 2x1
        gpu.write_gp0(0xC000_0000);
        gpu.write_gp0((10 << 16) | 20);
        gpu.write_gp0((1 << 16) | 2);
        assert_ne!(gpu.read_gpustat() & (1 << 27), 0, "GPUSTAT.27 must be set");
        assert_eq!(gpu.read_gpuread(), 0xA222_8001);
        assert_eq!(gpu.read_gpustat() & (1 << 27), 0, "GPUSTAT.27 must clear");
    }

    #[test]
    fn textured_4bpp_clut_transparency_modulation_semi_transparency_and_window() {
        let mut gpu = SoftwareGpu::new();
        setup_full_draw_area(&mut gpu);

        // Place 4bpp texture page at (64, 0) -> texpage_x = 1, texpage_y = 0, depth = 0 (4bpp)
        // Put CLUT at (0, 256) -> clut_u16 = (256 << 6) | 0 = 0x4000
        let clut_row = 256 * VRAM_WIDTH;
        gpu.vram_mut()[clut_row] = 0x0000; // Index 0: transparent!
        gpu.vram_mut()[clut_row + 1] = 0x8000; // Index 1: opaque black (STP=1)!
        gpu.vram_mut()[clut_row + 2] = 0x0010; // Index 2: R=16, STP=0 (draws opaque even on semi-trans!)
        gpu.vram_mut()[clut_row + 3] = 0x8010; // Index 3: R=16, STP=1 (blends on semi-trans!)

        // Pack 4 texels (indices 0, 1, 2, 3) into VRAM (64, 0)
        gpu.vram_mut()[64] = 0x3210;

        // Seed background at (0..4, 0) with R=10 (0x000A)
        for x in 0..4 {
            gpu.vram_mut()[x] = 0x000A;
        }

        // Draw Mode: texpage_x=1 (64), semi_mode=1 (B+F additive), 4bpp, dither=0
        gpu.write_gp0(0xE100_0021);

        // Textured semi-transparent modulated 4x1 rect at (0, 0) with neutral brightness 0x80!
        // Command 0x66 = Rect | Variable | Textured | SemiTransparent | Modulated (raw=0)
        gpu.write_gp0(0x6680_8080);
        gpu.write_gp0(0x0000_0000); // (0, 0)
        gpu.write_gp0(0x4000_0000); // CLUT (0, 256), U=0, V=0
        gpu.write_gp0((1 << 16) | 4); // W=4, H=1

        // x=0 (idx 0 = 0x0000): transparent -> bg preserved (0x000A)
        assert_eq!(gpu.vram()[0], 0x000A);
        // x=1 (idx 1 = 0x8000): STP=1, black F=0 -> B+F = 10+0 = 10, mask bit = 1 (0x800A)
        assert_eq!(gpu.vram()[1], 0x800A);
        // x=2 (idx 2 = 0x0010): STP=0 -> OPAQUE despite semi-transparent flag -> R=16 (0x0010)!
        assert_eq!(gpu.vram()[2], 0x0010);
        // x=3 (idx 3 = 0x8010): STP=1, modulated neutral 0x80 -> F=16 -> B+F = 10+16 = 26, bit15=1!
        assert_eq!(gpu.vram()[3], 0x801A);

        // Verify overbright modulation: vertex color 0xFF with R=16 -> (16*255)>>4 = 255 -> R=31!
        gpu.write_gp0(0x64FF_FFFF); // Opaque modulated textured rect
        gpu.write_gp0(0x0001_0000); // (0, 1)
        gpu.write_gp0(0x4000_0000);
        gpu.write_gp0((1 << 16) | 4);
        assert_eq!(gpu.vram()[VRAM_WIDTH + 2], 0x001F);

        // Verify Texture Window (`GP0(E2h)`): mask_x=31 (0x1F -> mask 0xF8), off_x=1 -> U forced to 8..15
        gpu.vram_mut()[64 + 2] = 0x2222; // U=8..11 -> index 2 (R=16)
        gpu.write_gp0(0xE200_041F); // mask_x=31, off_x=1
        gpu.write_gp0(0x6580_8080); // Raw textured rect at (0, 2) with U=0
        gpu.write_gp0(0x0002_0000);
        gpu.write_gp0(0x4000_0000);
        gpu.write_gp0((1 << 16) | 2);
        assert_eq!(gpu.vram()[2 * VRAM_WIDTH], 0x0010);
    }

    #[test]
    fn ordered_dithering_applies_to_gouraud_poly_and_never_to_flat_poly_or_rect() {
        let mut gpu = SoftwareGpu::new();
        setup_full_draw_area(&mut gpu);
        gpu.write_gp0(0xE100_0200); // Enable dithering (bit 9)

        // Flat untextured quad at (0..4, 0..4) with R=12 (0x0C): MUST NOT dither -> uniform R=1
        gpu.write_gp0(0x2800_000C);
        gpu.write_gp0(0x0000_0000);
        gpu.write_gp0(0x0000_0004);
        gpu.write_gp0(0x0004_0000);
        gpu.write_gp0(0x0004_0004);
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(gpu.vram()[y * VRAM_WIDTH + x], 1);
            }
        }

        // Gouraud quad at (10..14, 0..4) with constant R=12: MUST apply 4x4 Bayer dither!
        // At (10, 0): x&3=2, y&3=0 -> dither = -3 -> (12-3)>>3 = 1
        // At (12, 1): x&3=0, y&3=1 -> dither = +2 -> (12+2)>>3 = 1
        // At (10, 1): x&3=2, y&3=1 -> dither = +3 -> (12+3)>>3 = 1; try R=14: +3 -> 17>>3=2, -4 -> 10>>3=1!
        gpu.write_gp0(0x3800_000E);
        gpu.write_gp0(0x0000_000A);
        gpu.write_gp0(0x0000_000E);
        gpu.write_gp0(0x0000_000E);
        gpu.write_gp0(0x0000_000E);
        gpu.write_gp0(0x0004_000A);
        gpu.write_gp0(0x0000_000E);
        gpu.write_gp0(0x0004_000E);

        // (12, 0): x&3=0, y&3=0 -> dither=-4 -> (14-4)>>3 = 1
        assert_eq!(gpu.vram()[12], 1);
        // (10, 1): x&3=2, y&3=1 -> dither=+3 -> (14+3)>>3 = 2
        assert_eq!(gpu.vram()[VRAM_WIDTH + 10], 2);

        // Flat rect at (20..24, 0..4) with R=14: MUST NOT dither -> uniform R=1
        gpu.write_gp0(0x6000_000E);
        gpu.write_gp0(20);
        gpu.write_gp0((4 << 16) | 4);
        for y in 0..4 {
            for x in 20..24 {
                assert_eq!(gpu.vram()[y * VRAM_WIDTH + x], 1);
            }
        }
    }

    #[test]
    fn triangle_culling_top_left_seam_and_24bit_display_scanout() {
        let mut gpu = SoftwareGpu::new();
        setup_full_draw_area(&mut gpu);

        // Oversized triangle (dx = 1024) MUST be culled!
        gpu.write_gp0(0x20FF_FFFF);
        gpu.write_gp0(0x0000_0000); // (0, 0)
        gpu.write_gp0(0x0000_03FF); // (+1023, 0) -> wait: use (-1, 0) and (+1023, 0) -> span = 1024!
        gpu.write_gp0(0x000A_0000);
        // Re-test explicit span = 1024 via -1 (0x7FF) to +1023 (0x3FF):
        gpu.vram_mut().fill(0);
        gpu.write_gp0(0x20FF_FFFF);
        gpu.write_gp0(0x0000_07FF); // x = -1, y = 0
        gpu.write_gp0(0x0000_03FF); // x = +1023, y = 0 (span = 1024 -> culled!)
        gpu.write_gp0(0x0010_0000); // x = 0, y = 16
        assert_eq!(gpu.vram()[5 * VRAM_WIDTH + 5], 0);

        // Two semi-transparent additive triangles sharing diagonal in a quad must NOT double-blend seam!
        gpu.write_gp0(0xE100_0020); // semi_mode = 1 (B + F)
        gpu.write_gp0(0x2A00_0040); // Semi-trans flat quad, R=0x40 (R5=8)
        gpu.write_gp0(0x0000_0000);
        gpu.write_gp0(0x0000_0008);
        gpu.write_gp0(0x0008_0000);
        gpu.write_gp0(0x0008_0008);
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(
                    gpu.vram()[y * VRAM_WIDTH + x],
                    8,
                    "pixel ({x},{y}) double-blended or missed on quad seam"
                );
            }
        }

        // 24-bit display scanout: 2 pixels packed into 3 halfwords: (R0=0x11, G0=0x22, B0=0x33), (R1=0x44, G1=0x55, B1=0x66)
        gpu.vram_mut()[0] = 0x2211;
        gpu.vram_mut()[1] = 0x4433;
        gpu.vram_mut()[2] = 0x6655;
        gpu.write_gp1(0x0300_0000); // Display enable
        gpu.write_gp1(0x0500_0000); // VRAM (0, 0)
        gpu.write_gp1(0x0600_0000 | (0x200 + 32) << 12 | 0x200); // 4 pixels wide at div=8
        gpu.write_gp1(0x0700_0000 | (16 + 1) << 10 | 16); // 1 line tall
        gpu.write_gp1(0x0800_0011); // 320px (div=8), 24-bit mode!

        let info = gpu.display_info();
        assert_eq!(info.depth, DisplayDepth::Bits24);
        assert_eq!(info.width, 4);
        assert_eq!(info.height, 1);
        let mut rgba = [0u8; 16];
        gpu.render_display_rgba8(&mut rgba);
        assert_eq!(
            &rgba[0..8],
            &[0x11, 0x22, 0x33, 0xFF, 0x44, 0x55, 0x66, 0xFF]
        );
    }

    #[test]
    fn gp1_info_queries_and_polyline_rendering() {
        let mut gpu = SoftwareGpu::new();
        setup_full_draw_area(&mut gpu);

        gpu.write_gp0(0xE201_2345);
        gpu.write_gp1(0x1000_0002);
        assert_eq!(gpu.read_gpuread(), 0x0001_2345);

        gpu.write_gp1(0x1000_0007);
        assert_eq!(gpu.read_gpuread(), 2);

        // Flat opaque polyline: (2, 2) -> (6, 2) -> (6, 5), terminated by 0x5555_5555
        gpu.write_gp0(0x4800_00F8); // R5 = 31
        gpu.write_gp0((2 << 16) | 2);
        gpu.write_gp0((2 << 16) | 6);
        gpu.write_gp0((5 << 16) | 6);
        gpu.write_gp0(0x5555_5555);

        for x in 2..=6 {
            assert_eq!(gpu.vram()[2 * VRAM_WIDTH + x], 0x001F);
        }
        for y in 2..=5 {
            assert_eq!(gpu.vram()[y * VRAM_WIDTH + 6], 0x001F);
        }
    }

    #[test]
    fn gp0_e1_preserves_reserved_depth3_and_tex_disable_allow_semantics() {
        let mut gpu = SoftwareGpu::new();
        const E1_MASK: u32 = 0x87FF;

        // Writing all 1s to GP0(E1h) without GP1(09h, 1): bits 7..8 must read back 3 (0x7FF), bit 15 = 0
        gpu.write_gp0(0xE1FF_FFFF);
        assert_eq!(gpu.read_gpustat() & E1_MASK, 0x07FF);

        // Enable Texture Disable via GP1(09h, 1) and write E1h with bit 11 = 1 -> GPUSTAT.15 = 1 (0x87FF)
        gpu.write_gp1(0x0900_0001);
        gpu.write_gp0(0xE1FF_FFFF);
        assert_eq!(gpu.read_gpustat() & E1_MASK, 0x87FF);

        // Disabling allow via GP1(09h, 0) alone MUST preserve bit 15 until next E1h or textured poly!
        gpu.write_gp1(0x0900_0000);
        assert_eq!(gpu.read_gpustat() & 0x8000, 0x8000);

        // Next E1h write with bit 11 = 1 MUST now clear GPUSTAT.15 to 0!
        gpu.write_gp0(0xE1FF_FFFF);
        assert_eq!(gpu.read_gpustat() & 0x8000, 0);
        assert_eq!(gpu.read_gpustat() & E1_MASK, 0x07FF);
    }
}
