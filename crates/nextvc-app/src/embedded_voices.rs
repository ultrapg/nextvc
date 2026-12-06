use nextvc_core::{ModelMetadata, VoiceGender, VoiceId};

/// Expected exact byte sizes of the 4 shared Beatrice `2.0.0-rc.0` base weight files.
pub const PHONE_EXTRACTOR_BYTES: usize = 7_244_608;
pub const PITCH_ESTIMATOR_BYTES: usize = 3_499_136;
pub const WAVEFORM_GENERATOR_BYTES: usize = 7_921_664;
pub const EMBEDDING_SETTER_BYTES: usize = 264_192;

/// Minimum `speaker_embeddings.bin` size (headerless `embed_formant_shift` 4608 B + 1 speaker 229,888 B).
pub const SPEAKER_EMBEDDINGS_BASE_BYTES: usize = 4_608;
pub const SPEAKER_EMBEDDINGS_PER_SPEAKER_BYTES: usize = 229_888;

/// Descriptor for each of the 4 constant base `.bin` files in Beatrice `2.0.0-rc.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseWeightSpec {
    pub filename: &'static str,
    pub expected_bytes: usize,
}

pub const BASE_WEIGHT_SPECS: [BaseWeightSpec; 4] = [
    BaseWeightSpec {
        filename: "phone_extractor.bin",
        expected_bytes: PHONE_EXTRACTOR_BYTES,
    },
    BaseWeightSpec {
        filename: "pitch_estimator.bin",
        expected_bytes: PITCH_ESTIMATOR_BYTES,
    },
    BaseWeightSpec {
        filename: "waveform_generator.bin",
        expected_bytes: WAVEFORM_GENERATOR_BYTES,
    },
    BaseWeightSpec {
        filename: "embedding_setter.bin",
        expected_bytes: EMBEDDING_SETTER_BYTES,
    },
];

/// Shared Beatrice `2.0.0-rc.0` base weights embedded ONCE in the binary (~18.93 MB total)
/// rather than duplicated per bundled voice.
#[derive(Debug, Clone, Copy)]
pub struct SharedBaseWeights {
    pub phone_extractor: &'static [u8],
    pub pitch_estimator: &'static [u8],
    pub waveform_generator: &'static [u8],
    pub embedding_setter: &'static [u8],
}

/// Per-voice embedded payload (~234 KB `speaker_embeddings.bin` + TOML manifest).
#[derive(Debug, Clone, Copy)]
pub struct EmbeddedVoicePack {
    pub id: &'static str,
    pub name: &'static str,
    pub gender: VoiceGender,
    pub description: &'static str,
    pub author: &'static str,
    pub license: &'static str,
    pub toml_manifest: &'static [u8],
    pub speaker_embeddings: &'static [u8],
}

impl EmbeddedVoicePack {
    /// Converts this embedded pack descriptor into `nextvc_core::ModelMetadata`.
    pub fn to_metadata(&self, speaker_count: u32) -> ModelMetadata {
        ModelMetadata {
            id: VoiceId::new(self.id),
            name: self.name.to_owned(),
            gender: self.gender,
            description: self.description.to_owned(),
            author: self.author.to_owned(),
            license: self.license.to_owned(),
            sample_rate_in: 16_000,
            sample_rate_out: 24_000,
            hop_size: 160,
            speaker_count,
            built_in: true,
        }
    }
}

static SHARED_BASE_WEIGHTS: SharedBaseWeights = SharedBaseWeights {
    phone_extractor: include_bytes!("../../../assets/voices/shared/phone_extractor.bin"),
    pitch_estimator: include_bytes!("../../../assets/voices/shared/pitch_estimator.bin"),
    waveform_generator: include_bytes!("../../../assets/voices/shared/waveform_generator.bin"),
    embedding_setter: include_bytes!("../../../assets/voices/shared/embedding_setter.bin"),
};

static EMBEDDED_VOICES: [EmbeddedVoicePack; 4] = [
    EmbeddedVoicePack {
        id: "claire",
        name: "Claire",
        gender: VoiceGender::Female,
        description: "Clear, natural English female voice with crisp articulation (LibriTTS-R #58).",
        author: "Project Beatrice (trained on LibriTTS-R)",
        license: "MIT AND CC-BY-4.0",
        toml_manifest: include_bytes!("../../../assets/voices/claire/beatrice_paraphernalia_claire.toml"),
        speaker_embeddings: include_bytes!("../../../assets/voices/claire/speaker_embeddings.bin"),
    },
    EmbeddedVoicePack {
        id: "elena",
        name: "Elena",
        gender: VoiceGender::Female,
        description: "Warm, studio-close English female mezzo voice (LibriTTS-R #186).",
        author: "Project Beatrice (trained on LibriTTS-R)",
        license: "MIT AND CC-BY-4.0",
        toml_manifest: include_bytes!("../../../assets/voices/elena/beatrice_paraphernalia_elena.toml"),
        speaker_embeddings: include_bytes!("../../../assets/voices/elena/speaker_embeddings.bin"),
    },
    EmbeddedVoicePack {
        id: "marcus",
        name: "Marcus",
        gender: VoiceGender::Male,
        description: "Deep, resonant English male baritone voice (LibriTTS-R #30).",
        author: "Project Beatrice (trained on LibriTTS-R)",
        license: "MIT AND CC-BY-4.0",
        toml_manifest: include_bytes!("../../../assets/voices/marcus/beatrice_paraphernalia_marcus.toml"),
        speaker_embeddings: include_bytes!("../../../assets/voices/marcus/speaker_embeddings.bin"),
    },
    EmbeddedVoicePack {
        id: "liam",
        name: "Liam",
        gender: VoiceGender::Male,
        description: "Crisp, clear English male tenor voice (LibriTTS-R #160).",
        author: "Project Beatrice (trained on LibriTTS-R)",
        license: "MIT AND CC-BY-4.0",
        toml_manifest: include_bytes!("../../../assets/voices/liam/beatrice_paraphernalia_liam.toml"),
        speaker_embeddings: include_bytes!("../../../assets/voices/liam/speaker_embeddings.bin"),
    },
];

/// Returns the shared Beatrice `2.0.0-rc.0` base weights embedded once in the executable.
pub fn shared_base_weights() -> Option<SharedBaseWeights> {
    Some(SHARED_BASE_WEIGHTS)
}

/// Returns the 4 built-in Beatrice v2 voices embedded in the executable.
pub fn embedded_voices() -> &'static [EmbeddedVoicePack] {
    &EMBEDDED_VOICES
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_store::{parse_paraphernalia_toml, validate_speaker_embeddings_len};

    #[test]
    fn embedded_base_weights_match_exact_sizes() {
        let base = shared_base_weights().expect("base weights embedded");
        assert_eq!(base.phone_extractor.len(), PHONE_EXTRACTOR_BYTES);
        assert_eq!(base.pitch_estimator.len(), PITCH_ESTIMATOR_BYTES);
        assert_eq!(base.waveform_generator.len(), WAVEFORM_GENERATOR_BYTES);
        assert_eq!(base.embedding_setter.len(), EMBEDDING_SETTER_BYTES);
    }

    #[test]
    fn embedded_four_voices_are_valid() {
        let voices = embedded_voices();
        assert_eq!(voices.len(), 4);
        for v in voices {
            let n = validate_speaker_embeddings_len(v.speaker_embeddings.len()).unwrap();
            assert_eq!(n, 1);
            let toml_str = std::str::from_utf8(v.toml_manifest).unwrap();
            let parsed = parse_paraphernalia_toml(toml_str).unwrap();
            assert_eq!(parsed.version, "2.0.0-rc.0");
        }
    }
}
