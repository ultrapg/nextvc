use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use nextvc_core::{GpuDeviceInfo, NextVCError, Result};

/// Minimum storage buffer binding size required for Beatrice v2 model weights (64 MiB).
const MIN_STORAGE_BUFFER_SIZE: u32 = 64 * 1024 * 1024;
/// Minimum compute workgroup X size required by our WGSL shaders.
const MIN_WORKGROUP_SIZE_X: u32 = 64;
/// Minimum storage buffers per shader stage required by our fused compute shaders.
const MIN_STORAGE_BUFFERS_PER_STAGE: u32 = 6;

/// Maps PCI vendor IDs to human-readable vendor names.
pub fn vendor_name(vendor_id: u32) -> String {
    match vendor_id {
        0x8086 => "Intel".to_string(),
        0x10DE => "NVIDIA".to_string(),
        0x1002 | 0x1022 => "AMD".to_string(),
        0x13B5 => "ARM".to_string(),
        0x5143 => "Qualcomm".to_string(),
        0x106B => "Apple".to_string(),
        0x14E4 => "Broadcom".to_string(),
        0x1AF4 => "VirtIO".to_string(),
        0x10005 => "Mesa Software".to_string(),
        other => format!("0x{other:04X}"),
    }
}

/// Checks if GPU usage has been explicitly disabled for testing or troubleshooting.
pub fn gpu_disabled_by_env() -> bool {
    matches!(
        std::env::var("NEXTVC_FORCE_NO_GPU").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
    )
}

fn create_vulkan_instance() -> wgpu::Instance {
    wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        flags: wgpu::InstanceFlags::empty(),
        ..Default::default()
    })
}

fn evaluate_adapter(adapter: &wgpu::Adapter, index: usize) -> Option<GpuDeviceInfo> {
    let info = adapter.get_info();

    // Exclude software/CPU Vulkan rasterizers (e.g. llvmpipe / lavapipe) so they are
    // never mistaken for real hardware GPUs.
    if info.device_type == wgpu::DeviceType::Cpu {
        return None;
    }

    let limits = adapter.limits();
    let is_discrete = info.device_type == wgpu::DeviceType::DiscreteGpu;
    let backend_api = format!("{:?}", info.backend);

    let mut unsupported_reasons = Vec::new();
    if limits.max_storage_buffer_binding_size < MIN_STORAGE_BUFFER_SIZE {
        unsupported_reasons.push(format!(
            "max storage buffer {} MiB < {} MiB",
            limits.max_storage_buffer_binding_size / (1024 * 1024),
            MIN_STORAGE_BUFFER_SIZE / (1024 * 1024)
        ));
    }
    if limits.max_compute_workgroup_size_x < MIN_WORKGROUP_SIZE_X {
        unsupported_reasons.push(format!(
            "max compute workgroup X {} < {}",
            limits.max_compute_workgroup_size_x, MIN_WORKGROUP_SIZE_X
        ));
    }
    if limits.max_storage_buffers_per_shader_stage < MIN_STORAGE_BUFFERS_PER_STAGE {
        unsupported_reasons.push(format!(
            "max storage buffers/stage {} < {}",
            limits.max_storage_buffers_per_shader_stage, MIN_STORAGE_BUFFERS_PER_STAGE
        ));
    }

    let (supported, reason_if_unsupported) = if unsupported_reasons.is_empty() {
        (true, None)
    } else {
        (false, Some(unsupported_reasons.join("; ")))
    };

    let name = if info.driver_info.is_empty() {
        info.name
    } else {
        format!("{} ({})", info.name, info.driver_info)
    };

    Some(GpuDeviceInfo {
        index,
        name,
        vendor: vendor_name(info.vendor),
        backend_api,
        is_discrete,
        supported,
        reason_if_unsupported,
    })
}

/// Enumerates all hardware GPUs accessible via Vulkan compute on this host.
///
/// Software rasterizers (e.g. `llvmpipe`) are excluded so users only see genuine GPUs.
/// Returns an empty list cleanly if Vulkan is unavailable or disabled via `NEXTVC_FORCE_NO_GPU=1`.
pub fn enumerate_gpus() -> Vec<GpuDeviceInfo> {
    if gpu_disabled_by_env() {
        return Vec::new();
    }

    let instance = create_vulkan_instance();
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);

    let mut devices = Vec::new();
    for adapter in adapters {
        let next_idx = devices.len();
        if let Some(info) = evaluate_adapter(&adapter, next_idx) {
            devices.push(info);
        }
    }
    devices
}

/// Active Vulkan/wgpu compute device and queue with runtime error/device-loss tracking.
pub struct GpuContext {
    pub info: GpuDeviceInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub limits: wgpu::Limits,
    device_lost: Arc<AtomicBool>,
    last_error: Arc<Mutex<Option<String>>>,
}

impl GpuContext {
    /// Opens a specific hardware GPU by index (matching `enumerate_gpus()`).
    pub fn open(device_index: usize) -> Result<Self> {
        if gpu_disabled_by_env() {
            return Err(NextVCError::Inference(
                "GPU backend disabled via NEXTVC_FORCE_NO_GPU".to_string(),
            ));
        }

        let instance = create_vulkan_instance();
        let adapters: Vec<wgpu::Adapter> = instance
            .enumerate_adapters(wgpu::Backends::VULKAN)
            .into_iter()
            .filter(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
            .collect();

        let adapter = adapters.get(device_index).ok_or_else(|| {
            NextVCError::Inference(format!(
                "Requested GPU device index {device_index} not found ({} hardware GPU(s) detected)",
                adapters.len()
            ))
        })?;

        let info = evaluate_adapter(adapter, device_index).ok_or_else(|| {
            NextVCError::Inference(format!("GPU device index {device_index} is a CPU rasterizer"))
        })?;

        if !info.supported {
            return Err(NextVCError::Inference(format!(
                "GPU '{}' is unsupported: {}",
                info.name,
                info.reason_if_unsupported
                    .as_deref()
                    .unwrap_or("insufficient compute limits")
            )));
        }

        let adapter_limits = adapter.limits();
        let mut required_limits = wgpu::Limits::downlevel_defaults();
        required_limits.max_storage_buffer_binding_size = adapter_limits
            .max_storage_buffer_binding_size
            .min(512 * 1024 * 1024);
        required_limits.max_buffer_size = adapter_limits.max_buffer_size.min(512 * 1024 * 1024);
        required_limits.max_storage_buffers_per_shader_stage = adapter_limits
            .max_storage_buffers_per_shader_stage
            .min(8);
        required_limits.max_compute_workgroup_size_x = adapter_limits
            .max_compute_workgroup_size_x
            .min(256);
        required_limits.max_compute_invocations_per_workgroup = adapter_limits
            .max_compute_invocations_per_workgroup
            .min(256);
        required_limits.max_compute_workgroups_per_dimension = adapter_limits
            .max_compute_workgroups_per_dimension
            .min(65535);
        required_limits.max_compute_workgroup_storage_size = adapter_limits
            .max_compute_workgroup_storage_size
            .min(16384);

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("nextvc-beatrice-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| NextVCError::Inference(format!("Failed to initialize GPU '{}': {e}", info.name)))?;

        let device_lost = Arc::new(AtomicBool::new(false));
        let last_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let lost_flag = Arc::clone(&device_lost);
        let lost_err = Arc::clone(&last_error);
        device.set_device_lost_callback(move |reason, message| {
            lost_flag.store(true, Ordering::SeqCst);
            if let Ok(mut guard) = lost_err.lock() {
                *guard = Some(format!("GPU device lost ({reason:?}): {message}"));
            }
        });

        let err_flag = Arc::clone(&device_lost);
        let err_store = Arc::clone(&last_error);
        device.on_uncaptured_error(Box::new(move |err| {
            // Treat validation/OOM/internal device errors as fatal to GPU path so caller
            // can gracefully fall back to CPU without crashing.
            err_flag.store(true, Ordering::SeqCst);
            if let Ok(mut guard) = err_store.lock() {
                *guard = Some(format!("GPU uncaptured error: {err}"));
            }
        }));

        let limits = device.limits();
        Ok(Self {
            info,
            device,
            queue,
            limits,
            device_lost,
            last_error,
        })
    }

    /// Returns true if the GPU device encountered a fatal error or was lost at runtime.
    pub fn is_device_lost(&self) -> bool {
        self.device_lost.load(Ordering::Acquire)
    }

    /// Returns the most recent device-lost or uncaptured GPU error message, if any.
    pub fn last_error_message(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    /// Simulates a device loss condition (useful for deterministic fallback tests).
    pub fn force_device_lost_for_test(&self, reason: impl Into<String>) {
        self.device_lost.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.last_error.lock() {
            *guard = Some(reason.into());
        }
    }
}
