//! Lightweight, `no_std` GP0 command and VRAM dirty-rect stream consumed by hardware renderers.

use crate::gpu::raster::{DrawEnv, DrawFlags};
use alloc::vec::Vec;

/// Hard upper bound on queued commands before a hardware renderer must flush.
pub const MAX_CMD_LOG_LEN: usize = 65_536;

/// Axis-aligned rectangle in native `1024x512` PS1 VRAM pixel coordinates.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct VramRect {
    pub x: u16,
    pub y: u16,
    pub w: u16,
    pub h: u16,
}

impl VramRect {
    pub const FULL: Self = Self {
        x: 0,
        y: 0,
        w: 1024,
        h: 512,
    };

    #[inline(always)]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.w == 0 || self.h == 0
    }

    /// Returns `true` if `self` and `other` overlap on the `1024x512` VRAM torus.
    #[inline]
    #[must_use]
    pub const fn overlaps_wrapped(self, other: Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        spans_overlap(self.x, self.w, other.x, other.w, 1024)
            && spans_overlap(self.y, self.h, other.y, other.h, 512)
    }
}

#[inline]
const fn spans_overlap(a0: u16, aw: u16, b0: u16, bw: u16, period: u16) -> bool {
    if aw >= period || bw >= period {
        return true;
    }
    let a0 = a0 % period;
    let b0 = b0 % period;
    let a1 = a0 + aw;
    let b1 = b0 + bw;
    // Check both base intervals and wrapped segments when crossing `period`
    (a0 < b1 && b0 < a1)
        || (a1 > period && (b0 < a1 - period))
        || (b1 > period && (a0 < b1 - period))
}

/// Hardware renderer vertex with optional PGXP subpixel precision and camera-space depth `w`.
#[derive(Copy, Clone, Debug, Default)]
pub struct HwVertex {
    /// VRAM-space X (including `GP0(E5h)` drawing offset).
    pub x: f32,
    /// VRAM-space Y (including `GP0(E5h)` drawing offset).
    pub y: f32,
    /// Clip-space `W` (`1.0` for affine integer PS1 mode, camera-space `Z` for PGXP perspective).
    pub w: f32,
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub u: u8,
    pub v: u8,
    pub pgxp_valid: bool,
}

/// Decoded GP0 hardware command emitted strictly in execution order.
#[derive(Copy, Clone, Debug)]
pub enum Gp0Command {
    /// `GP0(02h)` quick fill (already 16-px aligned; ignores draw area and mask bit; bit 15 = 0).
    FillRect {
        x: u16,
        y: u16,
        w: u16,
        h: u16,
        r5: u8,
        g5: u8,
        b5: u8,
    },
    /// `GP0(20h..=3Fh)` single triangle (quads are split into `(v0,v1,v2)` and `(v1,v2,v3)`).
    Triangle {
        verts: [HwVertex; 3],
        env: DrawEnv,
        flags: DrawFlags,
        clut_x: u16,
        clut_y: u16,
    },
    /// `GP0(40h..=5Fh)` single line segment (polylines emit one segment per consecutive pair).
    Line {
        verts: [HwVertex; 2],
        env: DrawEnv,
        gouraud: bool,
        semi_transparent: bool,
    },
    /// `GP0(60h..=7Fh)` axis-aligned sprite/rectangle (never dithered).
    Rect {
        x: i16,
        y: i16,
        w: i16,
        h: i16,
        r: u8,
        g: u8,
        b: u8,
        u: u8,
        v: u8,
        env: DrawEnv,
        flags: DrawFlags,
        clut_x: u16,
        clut_y: u16,
    },
    /// `GP0(80h..=9Fh)` VRAM-to-VRAM copy (respects `GP0(E6h)` mask bit and `1024x512` wrap).
    VramBlit {
        src_x: u16,
        src_y: u16,
        dst_x: u16,
        dst_y: u16,
        w: u16,
        h: u16,
        force_mask_bit: bool,
        check_mask_bit: bool,
    },
    /// Completed `GP0(A0h..=BFh)` CPU-to-VRAM upload whose raw 16-bit pixels live in `upload_pixels`.
    CpuToVramUpload {
        rect: VramRect,
        data_offset: u32,
        data_len: u32,
        force_mask_bit: bool,
        check_mask_bit: bool,
    },
}

/// Reusable command buffer shared between `SoftwareGpu` and a hardware `GpuBackend`.
#[derive(Clone, Debug, Default)]
pub struct Gp0CommandLog {
    pub commands: Vec<Gp0Command>,
    pub upload_pixels: Vec<u16>,
    pub pending_readback: Option<VramRect>,
}

impl Gp0CommandLog {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            commands: Vec::new(),
            upload_pixels: Vec::new(),
            pending_readback: None,
        }
    }

    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    #[inline]
    pub fn push(&mut self, cmd: Gp0Command) {
        self.commands.push(cmd);
    }

    pub fn clear(&mut self) {
        self.commands.clear();
        self.upload_pixels.clear();
    }
}
