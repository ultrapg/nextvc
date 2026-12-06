//! Minimal pure-Rust WAV reader/writer supporting 16-bit PCM and 32-bit IEEE float.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct WavAudio {
    pub sample_rate: u32,
    pub channels: u16,
    /// Mono-mixed normalized samples in [-1.0, 1.0].
    pub samples: Vec<f32>,
}

impl WavAudio {
    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.samples.len() as f64 / self.sample_rate as f64
        }
    }

    pub fn read_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let mut f = BufReader::new(
            File::open(path.as_ref()).map_err(|e| format!("open {}: {e}", path.as_ref().display()))?,
        );
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.as_ref().display()))?;

        if buf.len() < 44 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
            return Err("not a valid RIFF/WAVE file".into());
        }

        let mut audio_format: u16 = 0;
        let mut channels: u16 = 0;
        let mut sample_rate: u32 = 0;
        let mut bits_per_sample: u16 = 0;
        let mut data_slice: Option<&[u8]> = None;

        let mut pos = 12usize;
        while pos + 8 <= buf.len() {
            let chunk_id = &buf[pos..pos + 4];
            let chunk_size =
                u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if pos + chunk_size > buf.len() {
                // Tolerate truncated last chunk size if it's data
                if chunk_id == b"data" {
                    data_slice = Some(&buf[pos..]);
                }
                break;
            }
            let chunk = &buf[pos..pos + chunk_size];
            if chunk_id == b"fmt " && chunk.len() >= 16 {
                audio_format = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
                channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
                sample_rate = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
                bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
            } else if chunk_id == b"data" {
                data_slice = Some(chunk);
            }
            pos += chunk_size + (chunk_size % 2);
        }

        let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
        if channels == 0 || sample_rate == 0 {
            return Err("WAV missing valid fmt chunk".into());
        }

        let ch = channels as usize;
        let mut mono = Vec::new();

        match (audio_format, bits_per_sample) {
            (1, 16) => {
                let frame_bytes = 2 * ch;
                mono.reserve(data.len() / frame_bytes);
                for frame in data.chunks_exact(frame_bytes) {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
                        sum += s as f32 / 32768.0;
                    }
                    mono.push(sum / ch as f32);
                }
            }
            (1, 24) => {
                let frame_bytes = 3 * ch;
                mono.reserve(data.len() / frame_bytes);
                for frame in data.chunks_exact(frame_bytes) {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let b0 = frame[3 * c] as i32;
                        let b1 = (frame[3 * c + 1] as i32) << 8;
                        let b2 = ((frame[3 * c + 2] as i8) as i32) << 16;
                        let s = b0 | b1 | b2;
                        sum += s as f32 / 8_388_608.0;
                    }
                    mono.push(sum / ch as f32);
                }
            }
            (3, 32) => {
                let frame_bytes = 4 * ch;
                mono.reserve(data.len() / frame_bytes);
                for frame in data.chunks_exact(frame_bytes) {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let s = f32::from_le_bytes(
                            frame[4 * c..4 * c + 4].try_into().unwrap(),
                        );
                        sum += s;
                    }
                    mono.push(sum / ch as f32);
                }
            }
            _ => {
                return Err(format!(
                    "unsupported WAV format={audio_format}, bits={bits_per_sample}"
                ));
            }
        }

        Ok(Self {
            sample_rate,
            channels,
            samples: mono,
        })
    }

    pub fn write_pcm16(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let mut f = BufWriter::new(
            File::create(path.as_ref())
                .map_err(|e| format!("create {}: {e}", path.as_ref().display()))?,
        );
        let num_samples = self.samples.len() as u32;
        let data_bytes = num_samples * 2;
        let riff_size = 36 + data_bytes;

        let mut header = Vec::with_capacity(44);
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&riff_size.to_le_bytes());
        header.extend_from_slice(b"WAVE");
        header.extend_from_slice(b"fmt ");
        header.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
        header.extend_from_slice(&1u16.to_le_bytes()); // PCM
        header.extend_from_slice(&1u16.to_le_bytes()); // mono
        header.extend_from_slice(&self.sample_rate.to_le_bytes());
        header.extend_from_slice(&(self.sample_rate * 2).to_le_bytes()); // byte rate
        header.extend_from_slice(&2u16.to_le_bytes()); // block align
        header.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
        header.extend_from_slice(b"data");
        header.extend_from_slice(&data_bytes.to_le_bytes());

        f.write_all(&header).map_err(|e| format!("write header: {e}"))?;
        for &s in &self.samples {
            let clamped = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let v = (clamped * 32767.0).round() as i16;
            f.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write sample: {e}"))?;
        }
        f.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(())
    }
}
