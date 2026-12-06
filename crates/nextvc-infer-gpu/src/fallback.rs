use std::sync::Arc;

use nextvc_core::{
    detect_avx2, BackendKind, ConversionParams, CpuConfig, GpuDeviceInfo, NextVCError, Result,
    StreamingVoiceConverter,
};
use nextvc_infer_cpu::{BeatriceModel, CpuConverter};

use crate::beatrice_gpu::GpuBeatriceConverter;
use crate::device::enumerate_gpus;

/// Result of automatic backend selection explaining why CPU or GPU was chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSelectionDecision {
    pub chosen: BackendKind,
    pub reason: String,
    pub available_gpus: Vec<GpuDeviceInfo>,
}

/// Selects the optimal inference backend for `BackendKind::Auto` (or resolves explicit requests).
///
/// Policy for `BackendKind::Auto`:
/// 1. If a supported **discrete** GPU is available (NVIDIA/AMD/Intel Arc dGPU), select it.
/// 2. If only an **integrated** GPU is present (e.g. Intel Iris Graphics 540):
///    - When AVX2 is available on the host CPU and not forced scalar, select CPU because
///      ultra-low-latency 10ms streaming audio hops achieve lower latency on AVX2 CPU than
///      on Skylake-era integrated GPUs (while still allowing explicit Manual GPU selection).
///    - Otherwise select the integrated GPU.
/// 3. If no supported GPU is available, select `BackendKind::Cpu`.
pub fn resolve_backend_choice(
    requested: BackendKind,
    cpu_cfg: &CpuConfig,
) -> BackendSelectionDecision {
    let available_gpus = enumerate_gpus();

    match requested {
        BackendKind::Cpu => BackendSelectionDecision {
            chosen: BackendKind::Cpu,
            reason: "CPU manually selected".to_string(),
            available_gpus,
        },
        BackendKind::Gpu { device_index } => {
            if let Some(gpu) = available_gpus.iter().find(|g| g.index == device_index) {
                if gpu.supported {
                    BackendSelectionDecision {
                        chosen: BackendKind::Gpu { device_index },
                        reason: format!("GPU manually selected: {}", gpu.name),
                        available_gpus,
                    }
                } else {
                    BackendSelectionDecision {
                        chosen: BackendKind::Cpu,
                        reason: format!(
                            "Requested GPU '{}' is unsupported ({}); falling back to CPU",
                            gpu.name,
                            gpu.reason_if_unsupported
                                .as_deref()
                                .unwrap_or("insufficient limits")
                        ),
                        available_gpus,
                    }
                }
            } else {
                BackendSelectionDecision {
                    chosen: BackendKind::Cpu,
                    reason: format!(
                        "Requested GPU index {device_index} unavailable ({} GPU(s) detected); falling back to CPU",
                        available_gpus.len()
                    ),
                    available_gpus,
                }
            }
        }
        BackendKind::Auto => {
            if let Some(dgpu) = available_gpus
                .iter()
                .find(|g| g.supported && g.is_discrete)
            {
                return BackendSelectionDecision {
                    chosen: BackendKind::Gpu {
                        device_index: dgpu.index,
                    },
                    reason: format!("Auto-selected discrete GPU: {}", dgpu.name),
                    available_gpus,
                };
            }

            let cpu_has_fast_simd =
                (cpu_cfg.avx2_available || detect_avx2()) && !cpu_cfg.force_scalar;
            if let Some(igpu) = available_gpus.iter().find(|g| g.supported) {
                if cpu_has_fast_simd {
                    return BackendSelectionDecision {
                        chosen: BackendKind::Cpu,
                        reason: format!(
                            "Auto-selected CPU (AVX2) over integrated GPU '{}' for minimal 10ms hop latency (GPU available for manual selection)",
                            igpu.name
                        ),
                        available_gpus,
                    };
                } else {
                    return BackendSelectionDecision {
                        chosen: BackendKind::Gpu {
                            device_index: igpu.index,
                        },
                        reason: format!(
                            "Auto-selected integrated GPU '{}' (CPU AVX2 unavailable/disabled)",
                            igpu.name
                        ),
                        available_gpus,
                    };
                }
            }

            BackendSelectionDecision {
                chosen: BackendKind::Cpu,
                reason: "Auto-selected CPU (no supported Vulkan GPU detected)".to_string(),
                available_gpus,
            }
        }
    }
}

/// Factory closure used to construct a CPU fallback converter on demand if a GPU
/// fails during initialization or is lost at runtime.
pub type CpuFallbackFactory = Box<dyn FnMut() -> Result<Box<dyn StreamingVoiceConverter>> + Send>;

/// Streaming voice converter wrapper that transparently falls back to CPU if the GPU
/// backend fails at initialization or loses its Vulkan device at runtime.
pub struct ResilientGpuConverter {
    active: Box<dyn StreamingVoiceConverter>,
    using_gpu: bool,
    cpu_factory: Option<CpuFallbackFactory>,
    fallback_reason: Option<String>,
    backend_label: String,
}

impl ResilientGpuConverter {
    /// Creates a converter running on GPU with an on-demand CPU fallback factory.
    pub fn from_gpu_with_fallback(
        gpu_converter: Box<dyn StreamingVoiceConverter>,
        cpu_factory: CpuFallbackFactory,
    ) -> Self {
        let backend_label = gpu_converter.active_backend_name().to_string();
        Self {
            active: gpu_converter,
            using_gpu: true,
            cpu_factory: Some(cpu_factory),
            fallback_reason: None,
            backend_label,
        }
    }

    /// Creates a converter that already fell back to CPU during initialization.
    pub fn from_cpu_fallback(
        cpu_converter: Box<dyn StreamingVoiceConverter>,
        reason: impl Into<String>,
    ) -> Self {
        let reason = reason.into();
        let backend_label = format!("{} (GPU fallback)", cpu_converter.active_backend_name());
        Self {
            active: cpu_converter,
            using_gpu: false,
            cpu_factory: None,
            fallback_reason: Some(reason),
            backend_label,
        }
    }

    /// Creates a converter running directly on CPU (no fallback event occurred).
    pub fn from_cpu(cpu_converter: Box<dyn StreamingVoiceConverter>) -> Self {
        let backend_label = cpu_converter.active_backend_name().to_string();
        Self {
            active: cpu_converter,
            using_gpu: false,
            cpu_factory: None,
            fallback_reason: None,
            backend_label,
        }
    }

    /// Returns true if currently executing on the GPU backend.
    pub fn is_using_gpu(&self) -> bool {
        self.using_gpu
    }

    /// Returns the human-readable reason if a GPU -> CPU fallback occurred.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    fn trigger_runtime_fallback(&mut self, error: NextVCError) -> Result<()> {
        let mut factory = self.cpu_factory.take().ok_or_else(|| {
            NextVCError::Inference(format!(
                "GPU inference failed ({error}) and no CPU fallback factory is available"
            ))
        })?;
        let cpu = factory()?;
        let reason = format!("Runtime GPU failure: {error}");
        self.backend_label = format!("{} (GPU fallback)", cpu.active_backend_name());
        self.active = cpu;
        self.using_gpu = false;
        self.fallback_reason = Some(reason);
        Ok(())
    }
}

impl StreamingVoiceConverter for ResilientGpuConverter {
    fn process_hop(
        &mut self,
        input: &[f32],
        params: &ConversionParams,
        output: &mut [f32],
    ) -> Result<()> {
        match self.active.process_hop(input, params, output) {
            Ok(()) => Ok(()),
            Err(err) if self.using_gpu => {
                self.trigger_runtime_fallback(err)?;
                self.active.process_hop(input, params, output)
            }
            Err(err) => Err(err),
        }
    }

    fn reset(&mut self) {
        self.active.reset();
    }

    fn input_sample_rate(&self) -> u32 {
        self.active.input_sample_rate()
    }

    fn output_sample_rate(&self) -> u32 {
        self.active.output_sample_rate()
    }

    fn input_hop_samples(&self) -> usize {
        self.active.input_hop_samples()
    }

    fn output_hop_samples(&self) -> usize {
        self.active.output_hop_samples()
    }

    fn active_backend_name(&self) -> &str {
        &self.backend_label
    }
}

/// Unified NextVC inference factory supporting `Auto`, `Cpu`, and `Gpu { device_index }`
/// with automatic initialization and runtime device-loss fallback to `nextvc-infer-cpu`.
pub fn create_resilient_converter(
    model: Arc<BeatriceModel>,
    requested: BackendKind,
    cpu_config: CpuConfig,
) -> Result<ResilientGpuConverter> {
    let decision = resolve_backend_choice(requested, &cpu_config);

    match decision.chosen {
        BackendKind::Cpu => {
            let cpu = CpuConverter::new(model, cpu_config)?;
            if matches!(requested, BackendKind::Gpu { .. }) {
                Ok(ResilientGpuConverter::from_cpu_fallback(
                    Box::new(cpu),
                    decision.reason,
                ))
            } else {
                Ok(ResilientGpuConverter::from_cpu(Box::new(cpu)))
            }
        }
        BackendKind::Gpu { device_index } => {
            match GpuBeatriceConverter::from_model(device_index, Arc::clone(&model)) {
                Ok(gpu) => {
                    let fb_model = Arc::clone(&model);
                    let fb_cfg = cpu_config;
                    Ok(ResilientGpuConverter::from_gpu_with_fallback(
                        Box::new(gpu),
                        Box::new(move || {
                            let cpu = CpuConverter::new(Arc::clone(&fb_model), fb_cfg.clone())?;
                            Ok(Box::new(cpu))
                        }),
                    ))
                }
                Err(gpu_err) => {
                    let cpu = CpuConverter::new(model, cpu_config)?;
                    Ok(ResilientGpuConverter::from_cpu_fallback(
                        Box::new(cpu),
                        format!("GPU init failed: {gpu_err}"),
                    ))
                }
            }
        }
        BackendKind::Auto => unreachable!("resolve_backend_choice always resolves Auto"),
    }
}

/// Convenience boxed converter factory for `nextvc-app` and `nextvc-audio`.
pub fn create_converter(
    model: Arc<BeatriceModel>,
    requested: BackendKind,
    cpu_config: CpuConfig,
) -> Result<Box<dyn StreamingVoiceConverter>> {
    Ok(Box::new(create_resilient_converter(
        model, requested, cpu_config,
    )?))
}
