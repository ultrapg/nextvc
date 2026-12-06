# Beatrice v2 (`2.0.0-rc.0`) Architecture & Binary Format Specification

**Project**: NextVC v0.2.0  
**Target Architecture**: Project Beatrice `2.0.0-rc.0` (`PARAPHERNALIA_VERSION = "2.0.0-rc.0"`)  
**Primary Sources Analyzed (MIT-licensed)**:
- `fierce-cats/beatrice-trainer` (`beatrice_trainer/__main__.py`, `assets/default_config.json`, `LICENSE` — MIT License, Copyright (c) 2024 Project Beatrice)
- `prj-beatrice/beatrice-vst` (`lib/beatricelib/beatrice.h`, `src/common/processor_core_2.{h,cc}`, `src/common/model_config.h`, `src/common/resample.h`, `src/common/spherical_average.h`, `LICENSE.txt` — MIT License, Copyright (c) 2024-2026 Project Beatrice and Contributors)

> **Clean-Room & Licensing Boundary**: `prj-beatrice/beatrice-vst`'s precompiled binary `beatrice.lib` is proprietary (non-redistributable without separate permission per `LICENSES_BUNDLED.txt`), whereas `beatrice-trainer` (full PyTorch model, DSP, and `.bin` exporter) and `beatrice-vst`'s C++ wrapper/config/resampling headers are **MIT-licensed**. NextVC MUST implement its own clean-room native Rust inference engine directly from this MIT-licensed specification and MUST NOT link `beatrice.lib`.

---

## 1. High-Level Pipeline & Audio Parameters

| Parameter | Value | Notes |
|---|---|---|
| Model Version String | `"2.0.0-rc.0"` | Required in `beatrice_paraphernalia_*.toml` `[model].version` |
| Native Input Sample Rate | `16000 Hz` (`BEATRICE_IN_SAMPLE_RATE`) | Mono `f32` PCM |
| Native Output Sample Rate | `24000 Hz` (`BEATRICE_OUT_SAMPLE_RATE`) | Mono `f32` PCM |
| Input Hop Length | `160` samples (`10.0 ms` at 16 kHz) | `BEATRICE_IN_HOP_LENGTH` |
| Output Hop Length | `240` samples (`10.0 ms` at 24 kHz) | `BEATRICE_OUT_HOP_LENGTH` |
| Pitch Bins | `448` (`BEATRICE_20RC0_PITCH_BINS`) | Bin `0` = unvoiced; bins `1..447` = voiced |
| Pitch Resolution | `96` bins/octave (`8` bins/semitone) | `f0_hz = 55.0 * 2.0^(q_pitch / 96.0)` (`~55.4 Hz` to `~1387 Hz`) |
| Phone Channels | `128` (`BEATRICE_20RC0_PHONE_CHANNELS`) | Output of `PhoneExtractor` |
| Vocoder Hidden Channels | `256` (`BEATRICE_WAVEFORM_GENERATOR_HIDDEN_CHANNELS`) | Conditioning & `Vocoder` width |
| VQ Codebook Size | `512` vectors × `128` dims per speaker | `BEATRICE_20RC0_CODEBOOK_SIZE = 512` |
| Cross-Attn Speaker KV | `384` tokens × `128` dims per speaker | `BEATRICE_20RC0_KV_LENGTH = 384`, `KV_CHANNELS = 128` |
| Prenet Blocks | `4` (`BEATRICE_20RC0_N_BLOCKS`) | Each has `CrossAttention` + `ConvNeXtBlock` |
| Core Algorithmic Latency | `37.5 ms` (`0.0375 * sr`) + resampler FIR delay | `2.5 ms` (FeatureExtractor) + `20 ms` (Prenet delay=2) + `15 ms` (Post-filter / OLA) |

---

## 2. Paraphernalia Directory & Binary Weight Format

A Beatrice `2.0.0-rc.0` model directory (`paraphernalia_<name>/`) contains **6 mandatory files** (plus optional portrait image):

1. `beatrice_paraphernalia_<name>.toml` (or any `*.toml` in the directory) — UTF-8 TOML manifest
2. `phone_extractor.bin` — **7,244,608 bytes** (constant across all `2.0.0-rc.0` models)
3. `pitch_estimator.bin` — **3,499,136 bytes** (constant across all `2.0.0-rc.0` models)
4. `waveform_generator.bin` — **7,921,664 bytes** (constant across all `2.0.0-rc.0` models)
5. `embedding_setter.bin` — **264,192 bytes** (constant across all `2.0.0-rc.0` models)
6. `speaker_embeddings.bin` — **`4,608 + n_speakers * 229,888` bytes** (`234,496` bytes for 1 speaker)

### 2.1 Binary Encoding Rules
- **No headers, no magic bytes, no padding** — raw sequential tensor payloads validated by exact file size!
- **Scalar type**: **IEEE 754 `float16` (`half`)**, **little-endian**, row-major C-contiguous (`params.detach().numpy().ravel().tobytes()` after `.half()`).
- **Pre-merged weights**: All training-time `weight_norm`, `WSConv1d`/`WSLinear` weight standardization (`gain`, mean/var), `LayerNorm`s preceding `Linear`/`Conv1d`/`MultiheadAttention`/`CrossAttention`, `layer_scale` (`gamma`), `enable_scaling` (`pre_scale`, `post_scale`, `post_scale_weight`), and `Vocoder` output scales (`ir_scale`, `aperiodicity_scale`, `post_filter_scale`) are **already folded** into the dumped `weight` and `bias` tensors! Inference code MUST NOT re-apply them.
- **Pre-scaled Attention Q/K**: Attention scaling `(head_dim)^(-1/2)` is split symmetrically as `(head_dim)^(-1/4)` pre-multiplied into both Q and K weights and biases in the `.bin` files! Inference computes `softmax(Q @ K^T)` **without** dividing by `sqrt(head_dim)` again.

### 2.2 TOML Manifest Schema (`beatrice_paraphernalia_*.toml`)
```toml
[model]
version = "2.0.0-rc.0"
name = "Model Name"
description = "..."

[voice.0]              # contiguous integer IDs 0 .. n_speakers-1 (max 256)
name = "Speaker Name"
description = "..."
average_pitch = 60.0   # MIDI note (finite, 0.0 <= average_pitch <= 128.0)

[voice.0.portrait]
path = "noimage.png"
description = ""
```

---

## 3. Exact Binary Tensor Layouts (Verified Byte-for-Byte)

### 3.1 Primitive Layer Serialization Order
- `Conv1d(in_c, out_c, k, groups=g, bias=b)`: `weight [out_c, in_c/g, k]` (`f16`), then `bias [out_c]` (`f16`) if `b == true`.
- `Linear(in_f, out_f, bias=true)`: `weight [out_f, in_f]` (`f16`), then `bias [out_f]` (`f16`).
- `LayerNorm(c)`: `weight [c]` (`f16`), then `bias [c]` (`f16`).
- `MultiheadAttention(c, num_heads=4)` (`head_dim = c/4`):
  1. `in_proj_weight [4, 3, c/4, c]` (`f16`) — Q (index 0) and K (index 1) pre-scaled by `(c/4)^(-1/4)`, with `attn_norm` merged into it!
  2. `in_proj_bias [4, 3, c/4]` (`f16`) — Q and K pre-scaled by `(c/4)^(-1/4)`, with `attn_norm` merged!
  3. `out_proj.weight [c, c]` (`f16`)
  4. `out_proj.bias [c]` (`f16`)
- `CrossAttention` (Q/out only, in `waveform_generator.bin`):
  1. `q_projection.weight [qk_c, in_q_c]` (`f16`, pre-scaled by `(head_qk)^(-1/4)`, `attn_norm` merged)
  2. `q_projection.bias [qk_c]` (`f16`, pre-scaled by `(head_qk)^(-1/4)`, `attn_norm` merged)
  3. `out_projection.weight [out_c, vo_c]` (`f16`)
  4. `out_projection.bias [out_c]` (`f16`)
- `CrossAttention` KV (in `embedding_setter.bin`):
  1. For `h` in `0..num_heads-1`: `k_weight[h] [head_qk, in_kv_c]`, `v_weight[h] [head_vo, in_kv_c]`
  2. For `h` in `0..num_heads-1`: `k_bias[h] [head_qk]`, `v_bias[h] [head_vo]`
- `ConvNeXtBlock` (`use_ws=false` merges `norm` & `gamma` into `pwconv1`/`pwconv2`; `use_ws=true` has no `norm`/`gamma` at all):
  1. (if `use_mha`) `MHA` or `CrossAttention` Q/out
  2. `dwconv` (`Conv1d(c, c, k, groups=c, bias=true)`)
  3. `pwconv1` (`Linear(c, inter, bias=true)`)
  4. `pwconv2` (`Linear(inter, c, bias=true)`)
- `ConvNeXtStack`:
  1. `embed` (`Conv1d(in_c, c, embed_k, bias=true)`)
  2. (if `!use_ws`) `norm` (`LayerNorm(c)`)
  3. `n_blocks` × `ConvNeXtBlock`
  4. (if `!use_ws`) `final_layer_norm` (`LayerNorm(c)`)

### 3.2 File 1: `phone_extractor.bin` (7,244,608 bytes)
1. `feature_extractor` (`bias=false` on all 6 convs):
   - `conv0`: `Conv1d(1, 16, k=10, s=5)` — `160` f16
   - `conv1`: `Conv1d(16, 32, k=3, s=2)` — `1,536` f16
   - `conv2`: `Conv1d(32, 64, k=3, s=2)` — `6,144` f16
   - `conv3`: `Conv1d(64, 128, k=3, s=2)` — `24,576` f16
   - `conv4`: `Conv1d(128, 128, k=3, s=2)` — `49,152` f16
   - `conv5`: `Conv1d(128, 128, k=2, s=2)` — `32,768` f16
   *(Note: `FeatureProjection.norm` is merged into `backbone.embed`!)*
2. `backbone`: `ConvNeXtStack(in_c=128, c=128, inter=384, n_blocks=20, delay=0, embed_k=9, k=17, use_ws=false, use_mha=true, num_heads=4, cross_attn=false)`
3. `head`: `Conv1d(128, 128, k=1, bias=true)`

### 3.3 File 2: `pitch_estimator.bin` (3,499,136 bytes)
1. `instfreq_embed_0`: `Conv1d(192, 192, k=1, bias=true)`
2. `instfreq_embed_1`: `Conv1d(192, 192, k=1, bias=true)`
3. `corr_embed_0`: `Conv1d(256, 192, k=1, bias=true)`
4. `corr_embed_1`: `Conv1d(192, 192, k=1, bias=true)`
5. `backbone`: `ConvNeXtStack(in_c=192, c=192, inter=384, n_blocks=9, delay=1, embed_k=3, k=33, use_ws=false, use_mha=false)`
6. `head`: `Conv1d(192, 448, k=1, bias=true)`

### 3.4 File 3: `waveform_generator.bin` (7,921,664 bytes)
1. `embed_phone`: `Conv1d(128, 256, k=1, bias=true)`
2. `embed_quantized_pitch.weight`: `[448, 256]` (`114,688` f16)
3. `embed_pitch_features`: `Conv1d(4, 256, k=1, bias=true)`
4. `vocoder.prenet`: `ConvNeXtStack(in_c=256, c=256, inter=512, n_blocks=4, delay=2, embed_k=7, k=33, use_ws=false, use_mha=true, cross_attn=true, num_heads=4, kv_c=128)`
5. `vocoder.ir_generator`: `ConvNeXtStack(in_c=256, c=256, inter=512, n_blocks=2, delay=0, embed_k=3, k=33, use_ws=true, use_mha=false)`
6. `vocoder.ir_generator_post`: `Conv1d(256, 512, k=1, bias=true)`
7. `vocoder.ir_window`: `[512]` (`512` f16)
8. `vocoder.aperiodicity_generator`: `ConvNeXtStack(in_c=256, c=256, inter=512, n_blocks=1, delay=0, embed_k=3, k=33, use_ws=true, use_mha=false)`
9. `vocoder.aperiodicity_generator_post`: `Conv1d(256, 240, k=1, bias=false)`
10. `vocoder.post_filter_generator`: `ConvNeXtStack(in_c=256, c=256, inter=512, n_blocks=1, delay=0, embed_k=3, k=33, use_ws=true, use_mha=false)`
11. `vocoder.post_filter_generator_post`: `Conv1d(256, 512, k=1, bias=false)`

### 3.5 File 4: `embedding_setter.bin` (264,192 bytes)
- 4 × `CrossAttention.dump_kv` (`num_heads=4, head_qk=32, head_vo=32, in_kv_c=128`):
  Per block (`66,048` bytes = `33,024` f16):
  - `for h in 0..3`: `k_weight[h] [32, 128]`, `v_weight[h] [32, 128]`
  - `for h in 0..3`: `k_bias[h] [32]`, `v_bias[h] [32]`

### 3.6 File 5: `speaker_embeddings.bin` (`4,608 + n_speakers * 229,888` bytes)
Determine `n_speakers = (file_bytes - 4608) / 229888` (validate exact divisibility and `n_speakers >= 1`):
1. `vq.codebooks`: `[n_speakers, 512, 128]` (`f16`)
2. `embed_speaker.weight`: `[n_speakers, 256]` (`f16`)
3. `embed_formant_shift.weight`: `[9, 256]` (`f16`) — indices `0..8` map to `-2.0, -1.5, ..., +2.0` semitones (`idx = clamp(round((semitones + 2.0) * 2.0), 0, 8)`)
4. `key_value_speaker_embedding.weight`: `[n_speakers, 384, 128]` (`f16`)

---

## 4. Operator Graph & DSP Execution Details

### 4.1 Activation & Layer Equations
- **GELU**: `F.gelu(x, approximate="tanh")`: `0.5 * x * (1.0 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
- **SiLU**: `x * sigmoid(x)`.
- **LayerNorm**: standard `eps = 1e-5` across channel dim.
- **CausalConv1d**: `padding = (k - 1) * d - delay`, `trim = (k - 1) * d - 2 * delay`. In streaming 1-frame-per-step inference, a `CausalConv1d` with `k` taps and `delay` keeps a ring buffer of `k - 1` past inputs and advances with lookahead `delay` frames!
- **PhoneExtractor Interleaved Self-Attention**:
  - In `ConvNeXtBlock` (`use_mha=true, cross_attention=false`), frames are grouped into **4 interleaved streams** (`t % 4 == 0, 1, 2, 3`, i.e., `40 ms` spacing within each stream), with causal self-attention over past frames in the same phase (`length // 4` tokens; bounded streaming KV cache window of `~100` tokens = 4 seconds per phase).
  - Remember: Q and K are already pre-scaled by `(32)^(-1/4)`, so compute `softmax((Q @ K^T)) @ V` with causal mask!
- **VectorQuantizer (kNN-VC)**:
  - Input: `phone [128]` (from `phone_extractor.head`).
  - If `vq_num_neighbors == 0` (disabled): pass `phone` directly.
  - If `vq_num_neighbors in 1..8`:
    1. `q = phone / max(||phone||_2, 1e-6)`
    2. Compute dot products `sim[k] = dot(q, codebook[spk][k])` for `k = 0..511` (`[512, 128] @ [128]`).
    3. Select top-`k` indices (`vq_num_neighbors`), output `mean(codebook[spk][top_k])`.
  - **RMSNorm** (always applied after VQ): `phone *= 1.0 / sqrt(mean(phone^2) + 1.1920929e-7)`.

### 4.2 Pitch Feature Extraction (`extract_pitch_features` at 16 kHz)
For each `160`-sample (`10 ms`) hop, with `win_length = 560` (`35 ms`), centered by `(560 - 160)/2 = 200` samples (`12.5 ms` lookahead):
1. **Instantaneous Frequency Features (`192` ch)**:
   - `spec = rfft(frame_560, n=560)[0..64]` (`64` complex bins, `0..1828 Hz`).
   - `log_mag = log10(|spec| + 1e-5)` (`64` ch).
   - `delta = spec[t] * conj(spec[t-1])`; `delta_norm = delta / (|delta| + 1e-5)` (`0` on frame 0) -> `real` (`64` ch), `imag` (`64` ch).
2. **Squared-Difference / Autocorrelation Features (`256` ch)**:
   - `corr_diff[tau - 1] = sum_{j=0}^{303} (frame[256 + j] - frame[256 + j - tau])^2` for `tau = 1..256`. (Computed via FFT cross-correlation + cumsum energy in reference, or direct SIMD dot products / FFT).
   - Output `sqrt(max(corr_diff, 0.0) * (2.0 / 304.0))`.
3. **Energy (`1` ch)**:
   - `sine_win[n] = sin(pi * (n + 0.5) / 560)` (`0 <= n < 560`).
   - `e = 0.5 * log10(max(sum((frame_560 * sine_win)^2), 1e-3))`.
4. **PitchEstimator Network**:
   - `h_if = instfreq_embed_1(gelu(instfreq_embed_0(instfreq)))`
   - `h_cd = corr_embed_1(gelu(corr_embed_0(corr_diff)))`
   - `logits = head(backbone(gelu(h_if + h_cd)))` (`448` bins, `delay=1` -> `10 ms` extra lookahead = `22.5 ms` total).
5. **Pitch Sampling & Controls**:
   - `p = softmax(logits)`. `unvoiced_proba = p[0]`.
   - Zero out bin `0` (`p[0] = 0` or `-100`), sum 4-wide sliding window `band[b] = sum_{i=0}^3 p[b+i]` (`b = 0..444`, respecting `[min_q_pitch, max_q_pitch]`), pick `b_max = argmax(band)`.
   - `half_pitch_proba = band[max(b_max - 96, 1)] / (band[b_max] + 1e-6)` (`0` if `b_max <= 96`).
   - `double_pitch_proba = band[min(b_max + 96, 444)] / (band[b_max] + 1e-6)` (`0` if `b_max > 348`).
   - `q_pitch = argmax_{i in b_max..b_max+3} p[i]`.
   - **Pitch Shift / Intonation / Correction** (from `ProcessorCore2`):
     - `tmp = avg_src_pitch + (q_pitch - avg_src_pitch) * intonation_intensity + 8.0 * pitch_shift_semitones`
     - Optional pitch correction (`0.0..1.0` toward nearest semitone)
     - `q_pitch_final = clamp(round(tmp), 1, 447)`
     - `f0_hz = 55.0 * 2.0^(q_pitch_final / 96.0)`
   - **Temporal Alignment** (matching `phone`'s `2.5 ms` lookahead):
     - Delay `energy` by `1` frame (`12.5 ms -> 2.5 ms`).
     - Delay `q_pitch_final` and `[unvoiced, half, double]` by `2` frames (`22.5 ms -> 2.5 ms`).
     - `pitch_features = [energy_d1, unvoiced_d2, half_d2, double_d2]` (`4` floats).

### 4.3 Vocoder & Signal Synthesis (`24 kHz`, `hop = 240`)
1. **Conditioning**:
   - `x = embed_phone(phone) + embed_quantized_pitch[q_pitch_final] + embed_pitch_features(pitch_features) + embed_speaker[spk] + embed_formant_shift[formant_idx]`
   - `x = SiLU(x)`
2. **Prenet**: `4` ConvNeXt+CrossAttn blocks (`delay=2` frames = `20 ms`). Precomputed `K_blk, V_blk` (`[4 heads, 384, 32]`) for target speaker are attended by `Q` (`[4 heads, T, 32]`).
3. **Periodic Signal (Pitch-Synchronous Impulse-Train OLA)**:
   - `ir = ir_generator_post(SiLU(ir_generator(x)))` -> `[512]` per frame.
   - `ir_amp = exp(ir[0..257])` (`257` bins).
   - `ir_phase = [0.0, ir[257..512], 0.0]` (`257` bins), with `ir_phase[1::2] += pi`.
   - Phase accumulator at `24 kHz`: per sample `s` in `0..239`, `phase_next = (phase + f0_hz / 24000.0) % 1.0`. When `phase_next < phase` (wrap), compute fractional delay `frac = (1.0 - phase) / (1.0 - phase + phase_next)`, build `spec[k] = polar(ir_amp[k], ir_phase[k] - (2*pi*k/512.0)*frac)`, `irfft(spec, n=512) * ir_window`, and overlap-add into output starting at sample `s`!
4. **Aperiodic Signal (Spectral-Shaped Noise OLA)**:
   - `ap = aperiodicity_generator_post(SiLU(aperiodicity_generator(x)))` -> `[240]` per frame.
   - Generate `480` uniform noise samples `U[-0.5, 0.5]` (advancing by `240` per frame, `50%` overlap), `rfft(..., n=480)` -> `241` bins.
   - Multiply bin `0` by `0.0` and bins `1..240` by `ap[0..239]`, `irfft(..., n=480)`, multiply by `hann_window(480)`, overlap-add (`hop=240`).
5. **Post-Filter (Dynamic FIR via 768-pt FFT OLA)**:
   - `pf = post_filter_generator_post(SiLU(post_filter_generator(x)))` -> `[512]` per frame.
   - `pf[0] += 1.0`.
   - `pf_fft = rfft(pf, n=768)`.
   - Take the `240`-sample frame of `(periodic_signal + aperiodic_signal)`, zero-pad to `768`, `irfft(rfft(frame, 768) * pf_fft, 768)`, overlap-add with `hop=240` (emitting with `120`-sample = `5 ms` offset).

---

## 5. Streaming Audio Integration & Licensing Summary

- **External Sample Rate Bridging**: Host PipeWire streams typically run at `48000 Hz` (or `44100 Hz`). Resample host input `-> 16000 Hz` (`160`-sample hops) and model output `24000 Hz` (`240`-sample hops) `-> host_sr`. Note that `beatrice-vst` uses a windowed-sinc polyphase resampler (`filter_size = 32`, cutoff `0.99 * 16k/48k` in, `0.99 * 24k/48k` out) around a `480`-sample (`10 ms` at 48 kHz) block adapter.
- **Speaker Morphing** (optional): `beatrice-vst` supports blending up to `8` speakers via `SphericalAverage` on `additive_speaker_embedding` and `key_value_speaker_embedding` + weighted random/nearest selection on `vq.codebooks`.
- **License Summary**:
  - `beatrice-trainer` architecture, DSP, and pretrained base checkpoints: **MIT License** (`fierce-cats/beatrice-trainer`).
  - `beatrice-vst` C++ host/config/resampling code: **MIT License** (`prj-beatrice/beatrice-vst`).
  - `beatrice.lib` (precompiled binary in `beatrice-vst` releases): **Proprietary / Non-redistributable** — NOT used by NextVC.

---

## 6. Causal Streaming Frame Alignment & Silence Guard Notes

1. **Zero-Lookahead Temporal Alignment (Self-Aligned by Training)**:
   - In offline `ConverterNetwork.forward` (`beatrice_trainer/__main__.py` lines 2453–2497):
     - Line 2453 computes `pitch[u] = f0(qpitch_raw[u])` **before** shifting `quantized_pitch`.
     - Lines 2459–2461 shift `energy` right by `1` (`energy_raw[u-1]`) and `quantized_pitch`/`pitch_features` right by `2` (`qpitch_raw[u-2]`, `pfeat_raw[u-2]`) to match `phone[u]`.
     - `vocoder.prenet` (`k=7, delay=2`) produces `prenet_out[u]` centered on `cond_x[u]`, paired with `pitch[u] = f0(qpitch_raw[u])`.
   - In causal streaming at hop `t` (latest sample `160*t + 159`, shifted `-2.5 ms` = `-40` samples):
     - `PhoneBranchState` produces `phone[t]`.
     - `PitchFeatureExtractor` (`win=560`, center `-120.5`) naturally lags `phone[t]` by `1` frame -> `energy_raw[t-1]`.
     - `PitchEstimator` (`backbone` `k=3, delay=1` run causally) adds `1` frame lag -> `qpitch_raw[t-2]`, `pfeat_raw[t-2]`.
     - Causal `vocoder.prenet` (`k=7, delay=2` run causally) shifts `prenet_out` by `2` frames (`prenet_out[t-2]`), which naturally matches `f0(qpitch_raw[t-2])`!
   - **Therefore, NO extra frame delay buffers are needed** between `phone`, `energy`, `sampled`, or `f0_hz` — the causal streaming pipeline is already 0-frame aligned with training!
2. **Gated-Silence `RMSNorm` Guard**:
   - When `silence_gate_active == true` (zeroed input), running `RMSNorm(phone_raw)` amplifies `PhoneExtractor`'s tiny bias vector to unit RMS and feeds it into `Vocoder`. Ramp out and enter `drain_silence_hop` within `<= 2` hops (`20 ms`) instead of waiting `12` hops (`120 ms`), and raise `SILENCE_RMS_THRESHOLD` to `1.0e-4` (`-80 dBFS`).
3. **Causal 1-Frame Pitch Octave-Jump Guard**:
   - When `|raw_q - prev_voiced| > 64` bins (`8` semitones) and `half_pitch_proba > 0.20 || double_pitch_proba > 0.20`, suppress single-frame octave flickers for 1 frame (accepting genuine octave leaps if sustained `2+` frames).

