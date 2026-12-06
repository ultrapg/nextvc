# NextVC v0.2.0 — Rust Inference Optimization & Real-Time DSP Strategy

**Project**: NextVC v0.2.0  
**Reference Hardware Baseline (Verified)**:
- **CPU**: `Intel(R) Core(TM) i5-6360U @ 2.00GHz` (Skylake-U, 2 cores / 4 threads, ISA flags: `avx`, `avx2`, `fma`, `f16c`, `sse4_1`, `sse4_2`, `bmi1`, `bmi2`)
- **GPU**: `Intel(R) Iris(R) Graphics 540 (SKL GT3)` (`vendorID=0x8086`, `deviceID=0x1926`, Mesa `26.3.1` ANV, Vulkan `1.4.363`) + `llvmpipe` software adapter (`DeviceType::Cpu`)
- **System Audio / Vulkan**: `libvulkan.so.1.4.341`, PipeWire / ALSA native Linux audio stack

---

## 1. Computational Profile of Beatrice v2 (`2.0.0-rc.0`)

At `10 ms` hop intervals (`100 Hz` frame rate), every hop processes `160` input samples (`16 kHz`) and produces `240` output samples (`24 kHz`):
- **`PhoneExtractor`**: 6 strided convs (`160×` downsample) + 20 `ConvNeXtBlock`s (`C=128`, `inter=384`, `k=17` depthwise) with **4-way interleaved causal self-attention** (`head_dim=32`, 4 heads) + optional kNN-VC VQ (`512×128` cosine/dot top-k) + RMSNorm. (~3.62M `f16` params).
- **`PitchEstimator`**: `extract_pitch_features` (560-pt FFT + 256-lag squared difference + sine-window energy) + 4 `1×1` embed convs + 9 `ConvNeXtBlock`s (`C=192`, `inter=384`, `k=33`) + `192→448` head. (~1.75M `f16` params).
- **`Vocoder`**: `embed_*` + 4 `ConvNeXtBlock`s w/ `CrossAttention` (`C=256`, `inter=512`, `k=33`, `KV=384×128` precomputed) + 3 synthesis branches (`ir`: 2 blocks `k=33`; `ap`: 1 block `k=33`; `pf`: 1 block `k=33`) + pitch-synchronous 512-pt IR OLA + 480-pt noise OLA + 768-pt FFT post-filter. (~3.96M `f16` params).
- **Total active parameters**: ~9.33M weights (~18.7 MB in `f16`) per hop, dominated by **memory-bandwidth-bound GEMV (`T=1`)** and **1D depthwise convolutions (`k=17` / `k=33`)**.
- **Real-Time Target**: End-to-end latency `50–100 ms` (core algorithmic latency `37.5 ms` + resampler + buffer). At `10 ms/hop`, inference time MUST stay well below `10 ms` (target **RTF < 0.2**, i.e., **< 2.0 ms/hop** on AVX2 CPU and iGPU).

---

## 2. CPU Execution Strategy (`nextvc-cpu-infer`)

### 2.1 Zero-Copy `f16` Storage + F16C/AVX2/FMA Inner Kernels
Because Skylake (`i5-6360U`) and all modern x86_64 CPUs with AVX2 also expose **`f16c`** and **`fma`**:
1. **Keep weights packed in `f16` (`u16`)**: All 5 `.bin` files fit in `~19 MB` total. Packing weights as `f16` cuts L3/DRAM traffic by **2×** compared to expanding to `f32` (`~38 MB`).
2. **Runtime ISA Dispatch**:
   - **Fast Path (`avx2 + fma + f16c`)**: Use `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")` to dispatch to `#[target_feature(enable = "avx2,fma,f16c")]` kernels.
   - **AVX2-only / Portable Scalar Fallback**: Provide a clean `f32` scalar fallback (also selectable explicitly for QA verification of bit/SNR parity).
3. **GEMV (`Linear` / `Conv1d(k=1)`) Micro-Kernel**:
   - In streaming `T=1` inference, `pwconv1` (`128→384`, `192→384`, `256→512`) and `pwconv2` (`384→128`, `384→192`, `512→256`) are matrix-vector multiplications `[out, in] @ [in]`.
   - Store weight rows aligned to 32 bytes (`[out_blocks_of_4, in_k, 4]` or row-major padded to multiples of 8 `f16`s).
   - Inner loop loads 8× `f16` via `_mm_loadu_si128`, converts to `ymm` (`8×f32`) in 1 instruction (`_mm256_cvtph_ps`), broadcasts/loads 8× `f32` activation, and accumulates via `_mm256_fmadd_ps`. Unroll 4 output rows simultaneously to hide FMA latency (Skylake has 2× 256-bit FMA units with 4-cycle latency → 8 independent accumulators saturate throughput!).
4. **Depthwise Causal Conv1d (`k=17`, `k=33`)**:
   - Maintain a **double-buffered / circular ring buffer** of length `2 * k` per layer (`[k, C]` channel-last layout!).
   - Why `[T, C]` (channel-last) for ring buffers? Because `C = 128 / 192 / 256` is a multiple of `8`! Computing all `C` channels for tap `t` becomes contiguous `8`-wide AVX2 vector loads and FMAs across `C` without any horizontal gathers or shuffles!
5. **Fast Activations & Transcendentals**:
   - Implement vectorized `tanh` (rational Padé `[9/9]` or `clamp(x, -4.97, 4.97)` polynomial) for `gelu(approximate="tanh")` and `exp` (range-reduced degree-5 polynomial) for `silu` and `ir_amp = exp(...)`.
6. **Memory, Threading, & Real-Time Safety**:
   - **Pre-allocate all scratch arenas and ring buffers** at model load; **zero allocations** in `process_hop()`.
   - Run streaming inference on a **single dedicated real-time thread** (pinned/high-priority if permitted) rather than spawning a thread pool per layer—at `~1–2 ms` per hop, thread-pool barrier overhead would exceed compute time on a 2-core i5-6360U.
   - Use lock-free SPSC ring buffers (`rtrb` / `ringbuf`) between the PipeWire audio callback and the inference worker thread so the audio callback is 100% wait-free.

---

## 3. GPU Execution Strategy (`nextvc-gpu-infer` via `wgpu` / Vulkan)

### 3.1 Critical Intel Skylake (Iris Graphics 540) Compatibility Rules
1. **NEVER require `wgpu::Features::SHADER_F16` at device creation**:
   - Mesa `ANV` on Intel Gen9 (Skylake / Iris Graphics 540) does **not** expose `VK_KHR_shader_float16_int8` (`shaderFloat16`). Requiring `SHADER_F16` causes `request_device` to fail on Skylake!
   - **Solution**: Upload the `f16` weights directly into `array<u32>` storage buffers (2× `f16` packed per `u32`, 16-byte `vec4<u32>` vectorized loads) and decode in WGSL using core **`unpack2x16float(u32)`** (`vec2<f32>`), performing all arithmetic in `f32`! This preserves the 2× VRAM/system-RAM bandwidth advantage across **Intel Iris 540 (Skylake), AMD RDNA, and NVIDIA** using pure core WGSL.
2. **Adapter Selection & Graceful Fallback**:
   - Enumerate adapters with `wgpu::Backends::VULKAN`.
   - **Explicitly skip `DeviceType::Cpu`** (`llvmpipe`) so software Vulkan rasterizers are never mistaken for a hardware GPU.
   - Prefer `DiscreteGpu` > `IntegratedGpu`. If no hardware Vulkan GPU is present or initialization fails, fall back cleanly to the AVX2 CPU backend without error.

### 3.2 Minimizing Vulkan Dispatch Overhead in Streaming Mode
- **Single Command Encoder Per Hop**: Encode all compute passes (`PhoneExtractor` → `PitchEstimator` → `Vocoder`) into **one `wgpu::CommandEncoder` submission** per hop, keeping intermediate activations and ConvNeXt ring buffers resident in GPU storage buffers. Perform only **one** small staging buffer readback (`240` floats or `ir/ap/pf` outputs) at the end of the hop.
- **Hybrid DSP Split**: Keep tiny sequential/FFT operations (`extract_pitch_features`, `sample_pitch`, pitch-synchronous `overlap_add`, uniform noise `generate_noise`, 768-pt `post_filter`) on CPU (takes `< 0.1 ms` on AVX2) while dispatching the heavy ConvNeXt + Attention matmuls to `wgpu`, OR run all ConvNeXt/Attention layers on GPU and read back `(ir [512], ap [240], pf [512], pitch [448])` (~6.8 KB per hop!).
- **Workgroup Sizing**: Use `workgroup_size(64)` or `(128)` (matches Intel Gen9 SIMD16/32, AMD Wave32/64, NVIDIA Warp32) with subgroup-free shared-memory (`var<workgroup>`) reductions so shaders are 100% portable without requiring `SUBGROUP` extensions.

---

## 4. Real-Time Audio & Voice Conversion DSP Pipeline (`nextvc-audio`)

1. **Sample Rate Bridging (`Host SR ↔ 16 kHz / 24 kHz`)**:
   - Most Linux PipeWire sinks/sources run at `48000 Hz` (or `44100 Hz`).
   - Use a polyphase windowed-sinc FIR resampler (`filter_size = 32`, Hann/Kaiser window, cutoff `0.99 * min(16k, host_sr) / host_sr` on input, `0.99 * 24k / host_sr` on output — matching `beatrice-vst`'s `resample.h` or `rubato` pre-allocated fixed-size resampler).
   - At `48 kHz`, `480` input samples (`10 ms`) map cleanly to `160` samples (`16 kHz`) and `240` output samples (`24 kHz`) map `1:2` to `480` samples (`48 kHz`).
2. **Input Conditioning & Noise Gate**:
   - **DC Blocker**: 1st-order IIR high-pass (`y[n] = x[n] - x[n-1] + 0.995 * y[n-1]`, `~38 Hz` at 48 kHz) removes mic DC offset and sub-audible rumble before `PitchEstimator`.
   - **Adaptive Noise Gate (w/ Hysteresis & Envelope)**: Configurable threshold (e.g., `-55 dBFS` open / `-60 dBFS` close), fast attack (`2 ms`), smooth release (`80 ms`) so background fan noise does not trigger vocoder breath/pitch artifacts during silence.
3. **Pitch Stability & Octave-Jump Suppression**:
   - Respect `min_source_pitch` / `max_source_pitch` bounds inside `PitchEstimator::sample_pitch`.
   - Apply optional 3-frame median / exponential smoothing when `unvoiced_proba < 0.5` and frame-to-frame jump exceeds `> 6` semitones (eliminates single-frame octave glitches while keeping natural vibrato intact).
4. **Glitch-Free Model Switching & Bypass Crossfades**:
   - On model switch or bypass toggle, **never pass raw microphone audio through** during teardown/init:
     1. Fade output gain smoothly to `0.0` over `15 ms` (`cos^2` / Hann half-window).
     2. Swap pre-loaded model context atomically off the audio thread (or mute output with `0.0` while resetting ring buffers & KV caches).
     3. Fade output back in over `15 ms` once the new model's first valid frame is ready.
5. **Output Protection & Loudness Control**:
   - **Soft Limiter**: Smooth `tanh`-knee limiter engaging above `-1.5 dBFS` (`0.84` linear) with hard ceiling at `-0.3 dBFS` (`0.966`) to guarantee zero hard-clipping samples (`|sample| <= 1.0`).
   - **Post-OLA DC Removal**: Subtle DC blocker on the 24 kHz vocoder output (since `ir_phase[0] = 0.0` forces positive DC in periodic impulse responses).
