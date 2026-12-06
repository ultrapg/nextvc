use nextvc_core::{BackendKind, NextVCError, Result};
use std::ffi::OsString;
use std::path::PathBuf;

/// Parsed command-line action for the `nextvc` binary.
#[derive(Debug, Clone, PartialEq)]
pub enum CliAction {
    LaunchGui,
    ShowVersion,
    ShowHelp,
    ListVoices,
    ListDevices,
    SelfTest,
    ConvertWav {
        input: PathBuf,
        output: PathBuf,
        voice: String,
        auto_pitch: bool,
        pitch_semitones: f32,
        formant_shift: f32,
        backend: BackendKind,
    },
}

impl CliAction {
    /// Parses CLI arguments using pure `std` without external dependencies.
    pub fn parse<I, S>(args: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        let mut iter = args.into_iter().map(Into::into);
        let _program = iter.next();

        let mut list_voices = false;
        let mut list_devices = false;
        let mut self_test = false;
        let mut convert_in: Option<PathBuf> = None;
        let mut convert_out: Option<PathBuf> = None;
        let mut voice: Option<String> = None;
        let mut auto_pitch = true;
        let mut pitch_semitones: f32 = 0.0;
        let mut formant_shift: f32 = 0.0;
        let mut backend = BackendKind::Auto;

        while let Some(arg_os) = iter.next() {
            let arg = arg_os.to_string_lossy();
            match arg.as_ref() {
                "-V" | "--version" => return Ok(Self::ShowVersion),
                "-h" | "--help" => return Ok(Self::ShowHelp),
                "--list-voices" => list_voices = true,
                "--list-devices" => list_devices = true,
                "--self-test" => self_test = true,
                "--convert-wav" => {
                    let inp = iter.next().ok_or_else(|| {
                        NextVCError::InvalidInput(
                            "--convert-wav requires <in.wav> <out.wav>".into(),
                        )
                    })?;
                    let outp = iter.next().ok_or_else(|| {
                        NextVCError::InvalidInput(
                            "--convert-wav requires <in.wav> <out.wav>".into(),
                        )
                    })?;
                    convert_in = Some(PathBuf::from(inp));
                    convert_out = Some(PathBuf::from(outp));
                }
                "--voice" => {
                    let v = iter.next().ok_or_else(|| {
                        NextVCError::InvalidInput("--voice requires <id>".into())
                    })?;
                    voice = Some(v.to_string_lossy().into_owned());
                }
                "--no-auto-pitch" => auto_pitch = false,
                "--pitch" => {
                    let p = iter.next().ok_or_else(|| {
                        NextVCError::InvalidInput("--pitch requires <semitones>".into())
                    })?;
                    let p_str = p.to_string_lossy();
                    pitch_semitones = p_str.parse::<f32>().map_err(|_| {
                        NextVCError::InvalidInput(format!("Invalid --pitch value: {p_str}"))
                    })?;
                    if !pitch_semitones.is_finite() {
                        return Err(NextVCError::InvalidInput(
                            "--pitch must be finite".into(),
                        ));
                    }
                }
                "--formant" => {
                    let f = iter.next().ok_or_else(|| {
                        NextVCError::InvalidInput("--formant requires <semitones>".into())
                    })?;
                    let f_str = f.to_string_lossy();
                    formant_shift = f_str.parse::<f32>().map_err(|_| {
                        NextVCError::InvalidInput(format!("Invalid --formant value: {f_str}"))
                    })?;
                    if !formant_shift.is_finite() {
                        return Err(NextVCError::InvalidInput(
                            "--formant must be finite".into(),
                        ));
                    }
                }
                "--backend" => {
                    let b = iter.next().ok_or_else(|| {
                        NextVCError::InvalidInput("--backend requires <auto|cpu|gpu>".into())
                    })?;
                    let b_str = b.to_string_lossy();
                    backend = parse_backend(&b_str)?;
                }
                other => {
                    return Err(NextVCError::InvalidInput(format!(
                        "Unknown argument: {other}. Run with --help for usage."
                    )));
                }
            }
        }

        if let (Some(input), Some(output)) = (convert_in, convert_out) {
            let voice = voice.ok_or_else(|| {
                NextVCError::InvalidInput("--convert-wav requires --voice <id>".into())
            })?;
            return Ok(Self::ConvertWav {
                input,
                output,
                voice,
                auto_pitch,
                pitch_semitones,
                formant_shift,
                backend,
            });
        }

        if list_voices {
            return Ok(Self::ListVoices);
        }
        if list_devices {
            return Ok(Self::ListDevices);
        }
        if self_test {
            return Ok(Self::SelfTest);
        }

        Ok(Self::LaunchGui)
    }
}

fn parse_backend(s: &str) -> Result<BackendKind> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(BackendKind::Auto),
        "cpu" => Ok(BackendKind::Cpu),
        "gpu" => Ok(BackendKind::Gpu { device_index: 0 }),
        other => {
            if let Some(idx_str) = other.strip_prefix("gpu:") {
                let device_index = idx_str.parse::<usize>().map_err(|_| {
                    NextVCError::InvalidInput(format!("Invalid GPU index: {other}"))
                })?;
                Ok(BackendKind::Gpu { device_index })
            } else {
                Err(NextVCError::InvalidInput(format!(
                    "Invalid --backend '{s}'. Expected auto, cpu, gpu, or gpu:<index>"
                )))
            }
        }
    }
}

/// Returns formatted `--help` usage text.
pub fn help_text() -> &'static str {
    "\
NextVC v0.2.0 - Real-Time AI Voice Changer

USAGE:
    nextvc [OPTIONS]

OPTIONS:
    -h, --help
            Print this help message
    -V, --version
            Print version information
    --list-voices
            List bundled and imported Beatrice v2 voice models
    --list-devices
            List available audio capture, monitor, and GPU devices
    --self-test
            Run offline self-diagnostics on bundled voices and inference backends
    --convert-wav <in.wav> <out.wav> --voice <id> [--pitch <st>] [--formant <st>] [--no-auto-pitch] [--backend <auto|cpu|gpu>]
            Convert an offline WAV file using the specified voice model

Without options, NextVC launches the desktop GUI."
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_default_gui() {
        let action = CliAction::parse(["nextvc"]).unwrap();
        assert_eq!(action, CliAction::LaunchGui);
    }

    #[test]
    fn parses_convert_wav_with_options() {
        let action = CliAction::parse([
            "nextvc",
            "--convert-wav",
            "in.wav",
            "out.wav",
            "--voice",
            "female-1",
            "--pitch",
            "-2.5",
            "--backend",
            "gpu:1",
        ])
        .unwrap();

        assert_eq!(
            action,
            CliAction::ConvertWav {
                input: PathBuf::from("in.wav"),
                output: PathBuf::from("out.wav"),
                voice: "female-1".into(),
                auto_pitch: true,
                pitch_semitones: -2.5,
                formant_shift: 0.0,
                backend: BackendKind::Gpu { device_index: 1 },
            }
        );
    }

    #[test]
    fn convert_wav_requires_voice() {
        let err = CliAction::parse(["nextvc", "--convert-wav", "in.wav", "out.wav"]).unwrap_err();
        assert!(err.to_string().contains("--voice"));
    }

    #[test]
    fn rejects_unknown_flag() {
        let err = CliAction::parse(["nextvc", "--bogus"]).unwrap_err();
        assert!(err.to_string().contains("Unknown argument"));
    }
}
