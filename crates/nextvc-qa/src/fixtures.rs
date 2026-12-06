//! Synthetic edge-case test fixture generator (silence, whisper, plosives, sine sweep, harmonic vowel).

use crate::wav::WavAudio;
use std::f32::consts::PI;
use std::path::Path;

/// Simple deterministic xorshift32 PRNG for reproducible noise fixtures.
struct Rng(u32);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

pub fn generate_edge_case_fixtures(dir: impl AsRef<Path>) -> Result<Vec<String>, String> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    let mut created = Vec::new();
    let sr = 16_000u32;

    // 1. Silence + -70 dBFS room floor (4s)
    {
        let n = (sr * 4) as usize;
        let mut rng = Rng(0x1234_5678);
        let mut samples = vec![0.0f32; n];
        for i in (sr as usize * 2)..n {
            samples[i] = rng.next_f32() * 0.0003; // ~ -70 dBFS
        }
        let path = dir.join("edge_silence_16k.wav");
        WavAudio { sample_rate: sr, channels: 1, samples }.write_pcm16(&path)?;
        created.push(path.display().to_string());
    }

    // 2. Whisper / low-level speech-like signal (-36 dBFS, 4s)
    {
        let n = (sr * 4) as usize;
        let mut rng = Rng(0xCAFE_BABE);
        let mut samples = Vec::with_capacity(n);
        let mut lp = 0.0f32;
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let env = (0.5 + 0.5 * (2.0 * PI * 1.5 * t).sin()).powf(2.0);
            let white = rng.next_f32();
            lp = 0.7 * lp + 0.3 * white;
            let soft_voice = 0.015 * env * (lp + 0.25 * (2.0 * PI * 180.0 * t).sin());
            samples.push(soft_voice);
        }
        let path = dir.join("edge_whisper_16k.wav");
        WavAudio { sample_rate: sr, channels: 1, samples }.write_pcm16(&path)?;
        created.push(path.display().to_string());
    }

    // 3. Plosive bursts (/P/, /T/, /K/ transients at -3 dBFS, 4s)
    {
        let n = (sr * 4) as usize;
        let mut rng = Rng(0xDEAD_BEEF);
        let mut samples = vec![0.0f32; n];
        for burst_idx in 0..6 {
            let start = (sr as usize / 2) + burst_idx * (sr as usize / 2);
            let burst_len = (sr as usize) / 25; // 40ms
            for j in 0..burst_len {
                if start + j >= n {
                    break;
                }
                let env = (-(j as f32) / (burst_len as f32 * 0.2)).exp();
                let t = j as f32 / sr as f32;
                let low_thump = (2.0 * PI * 110.0 * t).sin();
                samples[start + j] = 0.7 * env * (0.6 * low_thump + 0.4 * rng.next_f32());
            }
        }
        let path = dir.join("edge_plosives_16k.wav");
        WavAudio { sample_rate: sr, channels: 1, samples }.write_pcm16(&path)?;
        created.push(path.display().to_string());
    }

    // 4. Logarithmic sine sweep 80 Hz -> 4000 Hz (-6 dBFS, 4s)
    {
        let dur = 4.0f32;
        let n = (sr as f32 * dur) as usize;
        let f0 = 80.0f32;
        let f1 = 4000.0f32;
        let k = (f1 / f0).ln() / dur;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let phase = 2.0 * PI * f0 * ((k * t).exp() - 1.0) / k;
            samples.push(0.5 * phase.sin());
        }
        let path = dir.join("edge_sine_sweep_16k.wav");
        WavAudio { sample_rate: sr, channels: 1, samples }.write_pcm16(&path)?;
        created.push(path.display().to_string());
    }

    // 5. Harmonic-rich steady voiced vowel at 130 Hz (for deterministic F0 shift checks, 3s)
    {
        let n = (sr * 3) as usize;
        let f0 = 130.0f32;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            // Fade in/out 50ms
            let fade = (t / 0.05).min(1.0).min(((3.0 - t) / 0.05).min(1.0));
            let mut v = 0.0f32;
            for h in 1..=12 {
                let amp = 1.0 / (h as f32).powf(0.8);
                v += amp * (2.0 * PI * f0 * h as f32 * t).sin();
            }
            samples.push(fade * 0.25 * v);
        }
        let path = dir.join("edge_voiced_130hz_16k.wav");
        WavAudio { sample_rate: sr, channels: 1, samples }.write_pcm16(&path)?;
        created.push(path.display().to_string());
    }

    Ok(created)
}
