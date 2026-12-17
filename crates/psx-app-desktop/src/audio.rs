//! Lock-free `cpal` + `rtrb` stereo audio output with ±0.3% Dynamic Rate Control (DRC)
//! and 4-point Cubic Hermite resampling targeting ~24 ms steady-state latency.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use rtrb::{Consumer, Producer, RingBuffer};

/// PS1 native SPU output sample rate.
const PSX_SAMPLE_RATE: f64 = 44_100.0;

/// Lock-free ring capacity (~93 ms headroom at 44.1 kHz).
const AUDIO_RING_SLOTS: usize = 4_096;

/// Target ring fill level (~24 ms latency at 44.1 kHz).
const TARGET_FILL_SAMPLES: f64 = 1_058.0;

/// Maximum pitch-transparent Dynamic Rate Control adjustment (±0.3%).
const DRC_MAX_DELTA: f64 = 0.003;

struct HermiteResampler {
    consumer: Consumer<(i16, i16)>,
    base_step: f64,
    frac: f64,
    /// 4-sample sliding window `(y0, y1, y2, y3)` per channel for cubic Hermite interpolation.
    hist_l: [f32; 4],
    hist_r: [f32; 4],
}

impl HermiteResampler {
    fn new(consumer: Consumer<(i16, i16)>, host_rate_hz: u32) -> Self {
        Self {
            consumer,
            base_step: PSX_SAMPLE_RATE / f64::from(host_rate_hz.max(8_000)),
            frac: 0.0,
            hist_l: [0.0; 4],
            hist_r: [0.0; 4],
        }
    }

    #[inline]
    fn hermite(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
        let c0 = y1;
        let c1 = 0.5 * (y2 - y0);
        let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
        let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
        ((c3 * t + c2) * t + c1) * t + c0
    }

    #[inline]
    fn pull_input_sample(&mut self) {
        self.hist_l.rotate_left(1);
        self.hist_r.rotate_left(1);
        if let Ok((l, r)) = self.consumer.pop() {
            self.hist_l[3] = f32::from(l) / 32_768.0;
            self.hist_r[3] = f32::from(r) / 32_768.0;
        } else {
            // Soft exponential decay toward zero on underrun to avoid audible pops
            self.hist_l[3] = self.hist_l[2] * 0.96;
            self.hist_r[3] = self.hist_r[2] * 0.96;
        }
    }

    /// Generates one resampled stereo `[-1.0, 1.0]` frame with proportional DRC feedback.
    #[inline]
    fn next_stereo_f32(&mut self) -> (f32, f32) {
        let avail = self.consumer.slots() as f64;
        let err = ((avail - TARGET_FILL_SAMPLES) / TARGET_FILL_SAMPLES).clamp(-1.0, 1.0);
        let step = self.base_step * (1.0 + DRC_MAX_DELTA * err);

        let t = self.frac as f32;
        let out_l = Self::hermite(
            self.hist_l[0],
            self.hist_l[1],
            self.hist_l[2],
            self.hist_l[3],
            t,
        )
        .clamp(-1.0, 1.0);
        let out_r = Self::hermite(
            self.hist_r[0],
            self.hist_r[1],
            self.hist_r[2],
            self.hist_r[3],
            t,
        )
        .clamp(-1.0, 1.0);

        self.frac += step;
        // Bounded step advancement (at most 8 input samples per host output sample)
        let mut steps = 0usize;
        while self.frac >= 1.0 && steps < 8 {
            self.frac -= 1.0;
            self.pull_input_sample();
            steps += 1;
        }

        (out_l, out_r)
    }
}

pub struct AudioOutput {
    producer: Producer<(i16, i16)>,
    _stream: Stream,
    pub host_sample_rate: u32,
}

impl AudioOutput {
    pub fn try_start() -> Result<Self, String> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| "no default audio output device available".to_string())?;
        let supported = device
            .default_output_config()
            .map_err(|e| format!("failed to query default audio config: {e}"))?;

        let sample_format = supported.sample_format();
        let config: cpal::StreamConfig = supported.into();
        let host_sample_rate = config.sample_rate.0;
        let channels = usize::from(config.channels.max(1));

        let (producer, consumer) = RingBuffer::<(i16, i16)>::new(AUDIO_RING_SLOTS);
        let mut resampler = HermiteResampler::new(consumer, host_sample_rate);
        let err_fn = |err| eprintln!("[audio] stream error: {err}");

        let stream = match sample_format {
            SampleFormat::F32 => device
                .build_output_stream(
                    &config,
                    move |data: &mut [f32], _| {
                        for frame in data.chunks_mut(channels) {
                            let (l, r) = resampler.next_stereo_f32();
                            if channels == 1 {
                                frame[0] = 0.5 * (l + r);
                            } else {
                                frame[0] = l;
                                frame[1] = r;
                                for extra in &mut frame[2..] {
                                    *extra = 0.0;
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("failed to build f32 audio stream: {e}"))?,
            SampleFormat::I16 => device
                .build_output_stream(
                    &config,
                    move |data: &mut [i16], _| {
                        for frame in data.chunks_mut(channels) {
                            let (l, r) = resampler.next_stereo_f32();
                            let li = (l * 32_767.0) as i16;
                            let ri = (r * 32_767.0) as i16;
                            if channels == 1 {
                                frame[0] = ((i32::from(li) + i32::from(ri)) / 2) as i16;
                            } else {
                                frame[0] = li;
                                frame[1] = ri;
                                for extra in &mut frame[2..] {
                                    *extra = 0;
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("failed to build i16 audio stream: {e}"))?,
            SampleFormat::U16 => device
                .build_output_stream(
                    &config,
                    move |data: &mut [u16], _| {
                        for frame in data.chunks_mut(channels) {
                            let (l, r) = resampler.next_stereo_f32();
                            let lu = ((l * 0.5 + 0.5) * 65_535.0) as u16;
                            let ru = ((r * 0.5 + 0.5) * 65_535.0) as u16;
                            if channels == 1 {
                                frame[0] = ((u32::from(lu) + u32::from(ru)) / 2) as u16;
                            } else {
                                frame[0] = lu;
                                frame[1] = ru;
                                for extra in &mut frame[2..] {
                                    *extra = 0x8000;
                                }
                            }
                        }
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("failed to build u16 audio stream: {e}"))?,
            other => return Err(format!("unsupported host audio sample format: {other:?}")),
        };

        stream
            .play()
            .map_err(|e| format!("failed to start audio playback: {e}"))?;

        Ok(Self {
            producer,
            _stream: stream,
            host_sample_rate,
        })
    }

    /// Pushes synthesized 44.1 kHz stereo samples into the lock-free ring (never blocks the frame loop).
    pub fn push_samples(&mut self, samples: &[(i16, i16)]) {
        for &pair in samples {
            if self.producer.push(pair).is_err() {
                break;
            }
        }
    }
}
