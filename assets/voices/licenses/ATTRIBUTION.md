# Attribution & License Notices — NextVC Bundled Voices

The four bundled Beatrice v2 (`2.0.0-rc.0`) voice models (`claire`, `elena`, `marcus`, `liam`) in `assets/voices/` are exported from the official MIT-licensed pretrained checkpoints published in `fierce-cats/beatrice-trainer`, which were trained on permissively licensed open speech/audio datasets.

## 1. Model Architecture & Pretrained Checkpoints
- **Project**: Project Beatrice (`fierce-cats/beatrice-trainer`)
- **URL**: https://huggingface.co/fierce-cats/beatrice-trainer
- **License**: MIT License (see `MIT-beatrice-trainer.txt`)
- **Copyright**: Copyright (c) 2024 Project Beatrice
- **Source Checkpoints**:
  - `assets/pretrained/122_checkpoint_03000000.pt` (PhoneExtractor)
  - `assets/pretrained/104_3_checkpoint_00300000.pt` (PitchEstimator)
  - `assets/pretrained/151_checkpoint_libritts_r_200_02750000.pt.gz` (ConverterNetwork + 200 LibriTTS-R speakers)

## 2. Training Corpus Attribution (LibriTTS-R & Pretraining Datasets)
Per `fierce-cats/beatrice-trainer/assets/README.md`:
- **LibriTTS-R** (https://www.openslr.org/141/):
  - **License**: Creative Commons Attribution 4.0 International (CC BY 4.0) — Google LLC (see `CC-BY-4.0-LibriTTS-R.txt` and `README_libritts_r.txt`)
  - **Origin**: Derived from LibriTTS (OpenSLR 60, CC BY 4.0) and LibriSpeech (OpenSLR 12, CC BY 4.0), based on public-domain audiobooks read by LibriVox volunteers.
  - **Citation**: Yuma Koizumi, Heiga Zen, Shigeki Karita, Yifan Ding, Kohei Yatabe, Nobuyuki Morioka, Michiel Bacchiani, Yu Zhang, Wei Han, and Ankur Bapna, *"Speech Restoration using Self-Supervised Speech Representation and Text-Informed Parametric Re-synthesis"*, arXiv, 2023.
- **VocalSet** (https://zenodo.org/records/1193957): CC BY 4.0 (used in PitchEstimator pretraining).
- **DNS-Challenge** (https://github.com/microsoft/DNS-Challenge): AudioSet (CC BY 4.0), Freesound CC0 subset, DEMAND (CC BY-SA 3.0), OpenSLR 26/28 (Apache 2.0).
- **ReazonSpeech** (https://huggingface.co/datasets/reazon-research/reazonspeech): Apache 2.0 / Reazon Research terms (used in base SSL/pretraining).

## 3. Non-Impersonation & Clean-Room Statement
- All four bundled voices use generic fictional English personas (`Claire`, `Elena`, `Marcus`, `Liam`) representing distinct vocal timbres/registers without impersonating any real individual or celebrity.
- Neither the proprietary `beatrice.lib` binary from `prj-beatrice/beatrice-vst` nor the non-commercial JVS Corpus voices are included or used anywhere in NextVC.
