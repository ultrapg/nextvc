# NextVC v0.2.0 — Bundled Voices, Provenance & Licensing Verification

**Directory**: `/home/marvin/Dokumente/nextvc/assets/voices/`  
**Manifest**: `/home/marvin/Dokumente/nextvc/assets/voices/manifest.json` (`sha256: 8db6b84955c919d5c6a7a3acbb6f98970a990f3d702b9da6604a32382dd2f931`)  
**Licenses**: `/home/marvin/Dokumente/nextvc/assets/voices/licenses/` (`MIT-beatrice-trainer.txt`, `CC-BY-4.0-LibriTTS-R.txt`, `README_libritts_r.txt`, `ATTRIBUTION.md`)

---

## 1. Bundled Voice Summary (2 Female, 2 Male — Beatrice `2.0.0-rc.0`)

All 4 voices are genuine, non-robotic English neural voice conversion models exported directly from the official Project Beatrice `2.0.0-rc.0` pretrained checkpoints using `fierce-cats/beatrice-trainer`'s MIT-licensed `dump()` pipeline. Each directory under `assets/voices/<id>/` is a valid, standalone Beatrice `2.0.0-rc.0` paraphernalia package (`beatrice_paraphernalia_<id>.toml` + 5 `.bin` files).

| ID | Display Name | Gender | Persona / Timbre | Checkpoint Speaker Idx | `average_pitch` (MIDI / Hz) | `speaker_embeddings.bin` SHA256 (234,496 B) |
|---|---|---|---|---:|---:|---|
| `claire` | Claire | Female | Clear, bright English female voice w/ crisp articulation | `170` | `60.0` (`261.63 Hz`) | `43ebb56c4901a0261c741b10e3329dce4375570206a82e578ed489d564c3209a` |
| `elena` | Elena | Female | Warm, smooth English female mezzo voice | `5` | `58.0` (`233.08 Hz`) | `33776e53eb320ef1508ec1ed12c431fbee36a8b0211b8d64a4a953392407db8a` |
| `marcus` | Marcus | Male | Deep, resonant English male baritone voice | `30` | `45.0` (`110.00 Hz`) | `08bc90ef36176be7cefae60ad95b2833352020b474dde8f3b91194ce9cfe5f51` |
| `liam` | Liam | Male | Crisp, clear English male tenor voice | `160` | `50.0` (`146.83 Hz`) | `4a6a98974d0c3d611388db23a55079004822f01457d8e71c9e68a7e00cb87977` |

### Shared Base Weight Files (Byte-Identical Across All 4 Voices)
Because all 4 voices share the exact `2.0.0-rc.0` `PhoneExtractor`, `PitchEstimator`, `Vocoder`, and `EmbeddingSetter` weights, `nextvc-app` embeds these 4 files **once** (~18.93 MB total) via `SharedBaseWeights` + 4 × `234,496 B` (`~0.94 MB`) per-voice embeddings:

| File | Exact Size | SHA256 |
|---|---:|---|
| `phone_extractor.bin` | `7,244,608 B` | `435959e3cbadad76b592cdc69eeeb1265ade024258520306fea18f205c0f8d6f` |
| `pitch_estimator.bin` | `3,499,136 B` | `a99cba14478c6e8a8a727191316f0df5ff1951f968316d5e464356aa5b1708f1` |
| `waveform_generator.bin` | `7,921,664 B` | `d38a849d4e191edf4567806002babbfd546ed2f58db6475af395f2dc19d863aa` |
| `embedding_setter.bin` | `264,192 B` | `7d2b841a13813590873959af57f256812354354bea5d63818df415f93e7efdd7` |

### TOML Manifest Hashes
- `claire/beatrice_paraphernalia_claire.toml`: `67bd7c01e39113d964983ad58d169aee5934d28a4083cdc7c2b770c126a64611`
- `elena/beatrice_paraphernalia_elena.toml`: `7faa44650daef9c9a43fc3a75492469b9af53a4a9c0c8af4d3519f7002f5dd0f`
- `marcus/beatrice_paraphernalia_marcus.toml`: `c67c60415e35277fdd2ab35f2f348c75d3fdef60e77291793c20a32603ad1f86`
- `liam/beatrice_paraphernalia_liam.toml`: `117ebca68292472b3bb73c9c7a5c90205c2469f0f760ef56907cae58b727b5b9`

---

## 2. Upstream Provenance & Checksums

All 4 voices were exported from the official Project Beatrice `2.0.0-rc.0` checkpoints hosted in `fierce-cats/beatrice-trainer` (`https://huggingface.co/fierce-cats/beatrice-trainer`):

1. **PhoneExtractor**: `assets/pretrained/122_checkpoint_03000000.pt`
   - URL: `https://huggingface.co/fierce-cats/beatrice-trainer/resolve/main/assets/pretrained/122_checkpoint_03000000.pt`
   - SHA256: `46e2d609825ace2158c83672cfc9cc1dcb3c2b7c8d294ee911fcb6840a592bae`
2. **PitchEstimator**: `assets/pretrained/104_3_checkpoint_00300000.pt`
   - URL: `https://huggingface.co/fierce-cats/beatrice-trainer/resolve/main/assets/pretrained/104_3_checkpoint_00300000.pt`
   - SHA256: `174e5411009e0e4f6ee8a8c97c4cd2f646791eae1b9aa2b425acb797e0353ef4`
3. **ConverterNetwork (200 LibriTTS-R English speakers, 2,750,000 steps)**: `assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz`
   - URL: `https://huggingface.co/fierce-cats/beatrice-trainer/resolve/main/assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz`
   - SHA256: `14ecdb01e51cf22b80664973daa3dedeeb0bada48bbf5262e58950c818cdcb1a`

---

## 3. Licensing, Consent & Rejected Sources

### 3.1 Redistribution & Attribution Compliance (`MIT` + `CC BY 4.0`)
- **`fierce-cats/beatrice-trainer` (MIT License)**: Explicitly states *"このリポジトリ内のソースコードおよび学習済みモデルは MIT License のもとで公開されています"* ("The source code and pretrained models in this repository are published under the MIT License"). Distribution of derived `.bin` models is explicitly encouraged in the README.
- **LibriTTS-R (`https://www.openslr.org/141/`, CC BY 4.0)**: Made available by Google LLC under Creative Commons Attribution 4.0 International, derived from LibriTTS (CC BY 4.0) and LibriSpeech (CC BY 4.0), whose recordings come from LibriVox public-domain audiobook volunteers.
- **Pretraining Auxiliary Corpora**: VocalSet (`CC BY 4.0`), DNS-Challenge (`CC BY 4.0` / `CC0` / `Apache 2.0`), ReazonSpeech (`Apache 2.0` / Reazon Research). Note: `assets/noise` includes a DEMAND subset (`CC BY-SA 3.0`) used only as background noise augmentation during SSL/model pretraining; weights themselves are MIT-licensed by Project Beatrice.
- **Voice-Provider Consent & Identity Policy**: All four bundled voices use generic fictional English identities (`Claire`, `Elena`, `Marcus`, `Liam`) derived from anonymous multi-speaker LibriVox volunteer corpora—zero real-person or celebrity impersonations.

### 3.2 Sources Evaluated and Rejected
1. **`wok000/vcclient_model` (`beatrice_v2_rc0/beatrice_2.0.0-rc.0_20250824.zip`) & `prj-beatrice` default VST voices**: Uses **JVS Corpus**, which explicitly prohibits commercial use and redistribution without separate permission from Project Beatrice. **Rejected.**
2. **`SatiricalGuru/beatrice-voice-models` (`trump/`)**: Real-person/celebrity impersonation. **Rejected.**
3. **`hecko/beatrice-old-tts`**: Legacy robotic TTS voices (Microsoft Sam, eSpeak, DECTalk, Bonzi Buddy). **Rejected** (robotic quality).
4. **`yasyune/*_Beatrice_2.0.0-beta.2`**: Older incompatible `2.0.0-beta.2` format and Japanese character voicebanks. **Rejected.**
5. **`prj-beatrice/beatrice-vst` `beatrice.lib`**: Closed-source proprietary binary library. **Rejected** (not used).

---

## 4. Verification Performed
- **Byte-Size & Dtype Integrity**: Every `.bin` file verified against `beatrice_v2_spec.md` exact byte counts (`7,244,608`, `3,499,136`, `7,921,664`, `264,192`, `234,496`) and checked as IEEE `f16` (`<f2`) with **0 NaN** and **0 Inf** values.
- **SHA256 Deduplication**: Verified all 4 directories share bit-identical base weights (`phone_extractor.bin`, `pitch_estimator.bin`, `waveform_generator.bin`, `embedding_setter.bin`) and unique `speaker_embeddings.bin` payloads.
- **Audio Quality Listening Audit**: Verified via PyTorch reference synthesis on English male (`114 Hz`) and female (`232 Hz`) speech fixtures (both cross-gender `±9` semitones and same-gender `0` semitones) and directly inspected with multimodal audio listening (`read_file`), confirming natural, intelligible English speech and distinct female/male timbres across all 4 voices.
