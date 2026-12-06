use nextvc_core::{NextVCError, Result};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

/// Decoded mono `f32` PCM audio with its sample rate.
#[derive(Debug, Clone)]
pub struct WavAudio {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

/// Reads a RIFF WAV file (PCM 16-bit or IEEE float 32-bit, mono or multi-channel downmixed to mono).
pub fn read_wav_mono(path: &Path) -> Result<WavAudio> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(NextVCError::InvalidInput(format!(
            "Not a valid RIFF/WAVE file: {}",
            path.display()
        )));
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 1;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(sz).min(bytes.len());

        if id == b"fmt " && payload_end - payload_start >= 16 {
            let fmt = &bytes[payload_start..payload_end];
            audio_format = Some(u16::from_le_bytes([fmt[0], fmt[1]]));
            channels = u16::from_le_bytes([fmt[2], fmt[3]]).max(1);
            sample_rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
            bits_per_sample = u16::from_le_bytes([fmt[14], fmt[15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[payload_start..payload_end]);
        }

        pos = payload_start.saturating_add(sz).saturating_add(sz & 1);
    }

    let fmt = audio_format.ok_or_else(|| {
        NextVCError::InvalidInput(format!("Missing fmt chunk in WAV: {}", path.display()))
    })?;
    let data = data_slice.ok_or_else(|| {
        NextVCError::InvalidInput(format!("Missing data chunk in WAV: {}", path.display()))
    })?;
    if sample_rate == 0 {
        return Err(NextVCError::InvalidInput("Invalid 0 Hz sample rate".into()));
    }

    let ch = channels as usize;
    let samples = match (fmt, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            let mut out = Vec::with_capacity(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]) as f32 / 32768.0;
                    sum += s;
                }
                out.push(sum / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            let mut out = Vec::with_capacity(data.len() / frame_bytes);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let b = &frame[c * 4..c * 4 + 4];
                    sum += f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
                out.push(sum / ch as f32);
            }
            out
        }
        _ => {
            return Err(NextVCError::InvalidInput(format!(
                "Unsupported WAV format (format={fmt}, bits={bits_per_sample}); expected PCM16 or Float32"
            )));
        }
    };

    Ok(WavAudio {
        sample_rate,
        samples,
    })
}

/// Writes mono `f32` PCM samples as a 16-bit PCM RIFF/WAVE file.
pub fn write_wav_pcm16(path: &Path, sample_rate: u32, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);
    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // PCM fmt chunk size
    w.write_all(&1u16.to_le_bytes())?; // PCM format = 1
    w.write_all(&1u16.to_le_bytes())?; // mono
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&(sample_rate * 2).to_le_bytes())?; // byte rate
    w.write_all(&2u16.to_le_bytes())?; // block align
    w.write_all(&16u16.to_le_bytes())?; // bits per sample
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let pcm = (clamped * 32767.0).round() as i16;
        w.write_all(&pcm.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static WAV_SEQ: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn wav_roundtrip_pcm16() {
        let seq = WAV_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("nextvc_wav_rt_{}_{}.wav", std::process::id(), seq));
        let input = vec![0.0, 0.25, -0.5, 0.75, -0.25];
        write_wav_pcm16(&path, 24_000, &input).unwrap();
        let decoded = read_wav_mono(&path).unwrap();
        assert_eq!(decoded.sample_rate, 24_000);
        assert_eq!(decoded.samples.len(), input.len());
        for (a, b) in input.iter().zip(decoded.samples.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        let _ = std::fs::remove_file(&path);
    }
}
