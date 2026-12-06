# Model & Voice Licenses — NextVC v0.2.0

NextVC bundles four built-in Beatrice v2 (`2.0.0-rc.0`) voice models (`claire`, `elena`, `marcus`, `liam`) exported from the official MIT-licensed pretrained checkpoints published by **Project Beatrice** (`fierce-cats/beatrice-trainer`).

## Bundled Voices

| ID | Name | Gender | Source Checkpoint & Speaker | License |
|---|---|---|---|---|
| `claire` | Claire | Female | `151_checkpoint_libritts_r_200_02750000.pt.gz` (LibriTTS-R #58) | MIT AND CC BY 4.0 |
| `elena` | Elena | Female | `151_checkpoint_libritts_r_200_02750000.pt.gz` (LibriTTS-R #186) | MIT AND CC BY 4.0 |
| `marcus` | Marcus | Male | `151_checkpoint_libritts_r_200_02750000.pt.gz` (LibriTTS-R #30) | MIT AND CC BY 4.0 |
| `liam` | Liam | Male | `151_checkpoint_libritts_r_200_02750000.pt.gz` (LibriTTS-R #160) | MIT AND CC BY 4.0 |

## Upstream Project Attribution

- **Project**: Project Beatrice (`fierce-cats/beatrice-trainer`)
- **URL**: https://huggingface.co/fierce-cats/beatrice-trainer
- **License**: MIT License (Copyright (c) 2024 Project Beatrice)
- **Checkpoints Used**:
  - `assets/pretrained/122_checkpoint_03000000.pt` (PhoneExtractor)
  - `assets/pretrained/104_3_checkpoint_00300000.pt` (PitchEstimator)
  - `assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz` (WaveformGenerator, EmbeddingSetter, SpeakerEmbeddings)

## Training Corpus Attribution

- **LibriTTS-R** (https://www.openslr.org/141/): Creative Commons Attribution 4.0 International (CC BY 4.0) — Google LLC. Derived from LibriTTS / LibriSpeech public-domain audiobooks read by LibriVox volunteers.
  - Citation: Yuma Koizumi et al., *"Speech Restoration using Self-Supervised Speech Representation and Text-Informed Parametric Re-synthesis"*, arXiv, 2023.
- **VocalSet** (https://zenodo.org/records/1193957): CC BY 4.0.
- **DNS-Challenge** (https://github.com/microsoft/DNS-Challenge): AudioSet (CC BY 4.0), Freesound CC0, DEMAND (CC BY-SA 3.0), OpenSLR 26/28 (Apache 2.0).
- **ReazonSpeech** (https://huggingface.co/datasets/reazon-research/reazonspeech): Apache 2.0 / Reazon Research terms.

## Clean-Room & Non-Impersonation Policy

- All four bundled voices use generic fictional English personas (`Claire`, `Elena`, `Marcus`, `Liam`) and do not impersonate any real individual or celebrity.
- Neither the proprietary `beatrice.lib` binary from `prj-beatrice/beatrice-vst` nor non-commercial JVS Corpus voices are included in NextVC.
- Full license texts and SHA-256 provenance manifests are stored in `assets/voices/licenses/` and `assets/voices/manifest.json`.
