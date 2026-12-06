//! Verifies that `CpuConverter::process_hop` performs ZERO heap allocations
//! after initialization (hard real-time safety guarantee).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use nextvc_core::{ConversionParams, CpuConfig, StreamingVoiceConverter};
use nextvc_infer_cpu::{BeatriceModel, CpuConverter, IN_HOP_LENGTH, OUT_HOP_LENGTH};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn process_hop_performs_zero_heap_allocations() {
    let model = Arc::new(BeatriceModel::synthetic_for_testing(2));
    let mut conv = CpuConverter::new(
        model,
        CpuConfig {
            threads: 2,
            core_affinity: None,
            avx2_available: true,
            force_scalar: false,
        },
    )
    .unwrap();

    let mut hop_in = [0.0f32; IN_HOP_LENGTH];
    for (i, s) in hop_in.iter_mut().enumerate() {
        *s = 0.2 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 16000.0).sin();
    }
    let mut hop_out = [0.0f32; OUT_HOP_LENGTH];
    let params_spk0 = ConversionParams {
        pitch_semitones: 2.0,
        auto_pitch: true,
        formant_shift: 0.5,
        conversion_strength: 1.0,
        speaker_id: 0,
        silence_gate_active: false,
    };
    let params_spk1 = ConversionParams {
        speaker_id: 1,
        ..params_spk0.clone()
    };

    // Warm up 1 hop so any one-time lazy statics (like F16_LUT) are initialized
    conv.process_hop(&hop_in, &params_spk0, &mut hop_out)
        .unwrap();

    // Measure allocations across normal hops, speaker switch, and silence sleep/wake
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);

    for _ in 0..5 {
        conv.process_hop(&hop_in, &params_spk0, &mut hop_out)
            .unwrap();
    }
    // Even switching speaker_id inside process_hop must allocate ZERO bytes!
    conv.process_hop(&hop_in, &params_spk1, &mut hop_out)
        .unwrap();

    // Silence sleep (>150 hops = 1.5s) + wake transition must allocate ZERO bytes!
    let silent = [0.0f32; IN_HOP_LENGTH];
    let silent_params = ConversionParams {
        silence_gate_active: true,
        ..params_spk1.clone()
    };
    for _ in 0..160 {
        conv.process_hop(&silent, &silent_params, &mut hop_out)
            .unwrap();
    }
    assert!(conv.is_in_silence_sleep());
    conv.process_hop(&hop_in, &params_spk1, &mut hop_out)
        .unwrap();

    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "process_hop performed {allocs} heap allocations (must be 0)"
    );
}
