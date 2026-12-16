#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod bus;
pub mod cpu;
pub mod dma;
pub mod exe;
pub mod gpu;
pub mod gte;
pub mod scheduler;
pub mod sio0;
pub mod system;
pub mod timers;

pub use bus::{Bus, BusError, GpuBackend, NullGpu};
pub use cpu::Cpu;
pub use dma::DmaController;
pub use exe::PsxExe;
pub use gpu::{
    DisplayDepth, DisplayInfo, DisplayStandard, SoftwareGpu, VRAM_HEIGHT, VRAM_PIXELS, VRAM_WIDTH,
    crc32_bytes,
};
pub use gte::Gte;
pub use scheduler::{
    EventKind, EventScheduler, MASTER_CLOCK_HZ, MAX_CPU_SLICE_CYCLES, MAX_EVENTS,
    NTSC_CYCLES_PER_FRAME, ScheduledEvent,
};
pub use sio0::{PadState, Sio0Pad, pad_buttons};
pub use system::{StepStopReason, System, TraceEntry, TtySink};
pub use timers::Timers;
