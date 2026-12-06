use std::sync::atomic::{AtomicU32, Ordering};

use crate::dsp::{linear_to_db, MIN_DB};

/// Snapshot of peak and RMS levels in dBFS (`[-96.0, 0.0]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelSnapshot {
    pub peak_db: f32,
    pub rms_db: f32,
}

impl Default for LevelSnapshot {
    fn default() -> Self {
        Self {
            peak_db: MIN_DB,
            rms_db: MIN_DB,
        }
    }
}

/// Lock-free atomic audio level meter shared between audio processing thread and UI.
#[derive(Debug)]
pub struct AtomicLevelMeter {
    peak_db_bits: AtomicU32,
    rms_db_bits: AtomicU32,
}

impl AtomicLevelMeter {
    pub fn new() -> Self {
        Self {
            peak_db_bits: AtomicU32::new(MIN_DB.to_bits()),
            rms_db_bits: AtomicU32::new(MIN_DB.to_bits()),
        }
    }

    #[inline]
    pub fn store(&self, peak_db: f32, rms_db: f32) {
        self.peak_db_bits
            .store(peak_db.clamp(MIN_DB, 0.0).to_bits(), Ordering::Relaxed);
        self.rms_db_bits
            .store(rms_db.clamp(MIN_DB, 0.0).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn load(&self) -> LevelSnapshot {
        LevelSnapshot {
            peak_db: f32::from_bits(self.peak_db_bits.load(Ordering::Relaxed)),
            rms_db: f32::from_bits(self.rms_db_bits.load(Ordering::Relaxed)),
        }
    }

    #[inline]
    pub fn reset(&self) {
        self.store(MIN_DB, MIN_DB);
    }
}

impl Default for AtomicLevelMeter {
    fn default() -> Self {
        Self::new()
    }
}

/// Ballistic peak + RMS level meter processor (runs on processing thread, zero allocations).
#[derive(Debug, Clone)]
pub struct LevelMeterProcessor {
    sample_rate: f32,
    peak_db: f32,
    rms_sq: f32,
    peak_hold_samples: usize,
    peak_hold_counter: usize,
    peak_decay_db_per_sec: f32,
}

impl LevelMeterProcessor {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate.max(8000) as f32;
        Self {
            sample_rate: sr,
            peak_db: MIN_DB,
            rms_sq: 0.0,
            peak_hold_samples: (0.180 * sr).round() as usize, // 180 ms peak hold
            peak_hold_counter: 0,
            peak_decay_db_per_sec: 28.0, // smooth 28 dB/s ballistic falloff
        }
    }

    pub fn reset(&mut self) {
        self.peak_db = MIN_DB;
        self.rms_sq = 0.0;
        self.peak_hold_counter = 0;
    }

    /// Analyzes `samples` and updates smoothed ballistic peak & RMS levels.
    pub fn process(&mut self, samples: &[f32]) -> LevelSnapshot {
        if samples.is_empty() {
            return LevelSnapshot {
                peak_db: self.peak_db,
                rms_db: linear_to_db(self.rms_sq.sqrt()),
            };
        }

        let mut block_peak = 0.0_f32;
        let mut sum_sq = 0.0_f32;
        for &s in samples {
            if s.is_finite() {
                let a = s.abs();
                if a > block_peak {
                    block_peak = a;
                }
                sum_sq += s * s;
            }
        }
        let block_rms_sq = sum_sq / (samples.len() as f32);
        let block_peak_db = linear_to_db(block_peak);

        // Ballistic peak hold + decay
        if block_peak_db >= self.peak_db {
            self.peak_db = block_peak_db;
            self.peak_hold_counter = self.peak_hold_samples;
        } else if self.peak_hold_counter >= samples.len() {
            self.peak_hold_counter -= samples.len();
        } else {
            let decay_samples = samples.len() - self.peak_hold_counter;
            self.peak_hold_counter = 0;
            let dt = decay_samples as f32 / self.sample_rate;
            self.peak_db = (self.peak_db - self.peak_decay_db_per_sec * dt).max(block_peak_db).max(MIN_DB);
        }

        // Exponentially smoothed RMS (~45 ms time constant)
        let dt = samples.len() as f32 / self.sample_rate;
        let alpha = 1.0 - (-dt / 0.045).exp();
        self.rms_sq += alpha * (block_rms_sq - self.rms_sq);
        if self.rms_sq < 1e-12 {
            self.rms_sq = 0.0;
        }

        LevelSnapshot {
            peak_db: self.peak_db,
            rms_db: linear_to_db(self.rms_sq.sqrt()),
        }
    }
}
