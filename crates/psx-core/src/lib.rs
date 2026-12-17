#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod bus;
pub mod cdrom;
pub mod cpu;
pub mod disc;
pub mod dma;
pub mod exe;
pub mod gpu;
pub mod gte;
pub mod mdec;
pub mod savestate;
pub mod scheduler;
pub mod sio0;
pub mod spu;
pub mod system;
pub mod timers;

pub use bus::{Bus, BusError, GpuBackend, NullGpu};
pub use cdrom::CdRom;
pub use cpu::Cpu;
pub use disc::{
    DATA_SECTOR_BYTES, DiscRegion, DiscSource, MemoryDisc, Msf, RAW_SECTOR_BYTES, TrackInfo,
    TrackMode,
};
pub use dma::DmaController;
pub use exe::PsxExe;
pub use gpu::{
    DisplayDepth, DisplayInfo, DisplayStandard, SoftwareGpu, VRAM_HEIGHT, VRAM_PIXELS, VRAM_WIDTH,
    crc32_bytes,
};
pub use gte::Gte;
pub use mdec::Mdec;
pub use savestate::{SAVESTATE_MAGIC, SAVESTATE_VERSION, SaveStateError};
pub use scheduler::{
    EventKind, EventScheduler, MASTER_CLOCK_HZ, MAX_CPU_SLICE_CYCLES, MAX_EVENTS,
    NTSC_CYCLES_PER_FRAME, ScheduledEvent,
};
pub use sio0::{
    ControllerKind, MEMCARD_BYTES, MemoryCard, PadState, RumbleState, Sio0Pad, pad_buttons,
};
pub use spu::Spu;
pub use system::{StepStopReason, System, TraceEntry, TtySink};
pub use timers::Timers;
