use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use libpulse_binding::callbacks::ListResult;
use libpulse_binding::context::{Context, FlagSet as ContextFlagSet, State as ContextState};
use libpulse_binding::def::BufferAttr;
use libpulse_binding::mainloop::standard::{IterateResult, Mainloop};
use libpulse_binding::mainloop::threaded::Mainloop as ThreadedMainloop;
use libpulse_binding::proplist::{properties, Proplist};
use libpulse_binding::sample::{Format, Spec};
use libpulse_binding::stream::{FlagSet as StreamFlagSet, PeekResult, SeekMode, State as StreamState, Stream};

use nextvc_core::{NextVCError, Result};

use crate::backend::{AudioDeviceInfo, AudioDeviceKind, StreamHealthFlags, UnderrunSmoother};
use crate::pipeline::INTERNAL_SAMPLE_RATE;

/// Checks if a PulseAudio/PipeWire node belongs to NextVC's own virtual microphone
/// so we never list it as a physical input microphone or monitor output.
pub(crate) fn is_nextvc_virtual_node(name: &str, description: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let d = description.to_ascii_lowercase();
    n.contains("nextvcvirtual")
        || n == "nextvc_virtual_mic"
        || n == "nextvc_virtual_sink"
        || d.contains("nextvc virtual")
}

/// Resolves the target capture device so `"Default"` (`None`) or an accidentally selected
/// NextVC virtual node NEVER connects back to `NextVCVirtualMic` (preventing self-loops!).
///
/// Explicitly requested non-NextVC device IDs (e.g., a hardware mic or QA test source)
/// are preserved verbatim.
pub fn resolve_physical_input_device(requested: Option<&str>) -> Option<String> {
    if let Some(id) = requested {
        if !id.is_empty() && !is_nextvc_virtual_node(id, id) {
            return Some(id.to_string());
        }
    }
    let (inputs, _) = list_pulse_devices().ok()?;
    inputs
        .iter()
        .find(|d| d.is_default)
        .or_else(|| inputs.first())
        .map(|d| d.id.clone())
}

/// Resolves the target monitor output sink so `"Default"` (`None`) or an accidentally selected
/// NextVC virtual sink NEVER routes monitoring into `NextVCVirtualSink`.
pub fn resolve_physical_output_device(requested: Option<&str>) -> Option<String> {
    if let Some(id) = requested {
        if !id.is_empty() && !is_nextvc_virtual_node(id, id) {
            return Some(id.to_string());
        }
    }
    let (_, outputs) = list_pulse_devices().ok()?;
    outputs
        .iter()
        .find(|d| d.is_default)
        .or_else(|| outputs.first())
        .map(|d| d.id.clone())
}

/// Enumerates real PipeWire/PulseAudio input microphones and output sinks.
///
/// Filters out monitor sources (`.monitor`) and NextVC's own virtual microphone nodes
/// to prevent accidental feedback loops.
pub fn list_pulse_devices() -> Result<(Vec<AudioDeviceInfo>, Vec<AudioDeviceInfo>)> {
    let mut mainloop = Mainloop::new()
        .ok_or_else(|| NextVCError::Audio("Failed to create PulseAudio mainloop".into()))?;

    let mut proplist = Proplist::new()
        .ok_or_else(|| NextVCError::Audio("Failed to create PulseAudio proplist".into()))?;
    let _ = proplist.set_str(properties::APPLICATION_NAME, "NextVC");

    let mut context = Context::new_with_proplist(&mainloop, "NextVC-Probe", &proplist)
        .ok_or_else(|| NextVCError::Audio("Failed to create PulseAudio context".into()))?;

    context
        .connect(None, ContextFlagSet::NOAUTOSPAWN, None)
        .map_err(|e| NextVCError::Audio(format!("PulseAudio connect failed: {e}")))?;

    let deadline = Instant::now() + Duration::from_millis(1500);
    loop {
        if Instant::now() > deadline {
            return Err(NextVCError::Audio("Timed out connecting to PulseAudio".into()));
        }
        match mainloop.iterate(false) {
            IterateResult::Quit(_) | IterateResult::Err(_) => {
                return Err(NextVCError::Audio("PulseAudio mainloop error".into()));
            }
            IterateResult::Success(_) => {}
        }
        match context.get_state() {
            ContextState::Ready => break,
            ContextState::Failed | ContextState::Terminated => {
                return Err(NextVCError::Audio("PulseAudio context failed".into()));
            }
            _ => std::thread::sleep(Duration::from_millis(2)),
        }
    }

    let introspector = context.introspect();

    // 1. Fetch server defaults
    let default_source = Rc::new(RefCell::new(None::<String>));
    let default_sink = Rc::new(RefCell::new(None::<String>));
    let server_done = Rc::new(RefCell::new(false));
    {
        let ds_src = Rc::clone(&default_source);
        let ds_snk = Rc::clone(&default_sink);
        let done = Rc::clone(&server_done);
        let _op = introspector.get_server_info(move |info| {
            *ds_src.borrow_mut() = info.default_source_name.as_ref().map(|s| s.to_string());
            *ds_snk.borrow_mut() = info.default_sink_name.as_ref().map(|s| s.to_string());
            *done.borrow_mut() = true;
        });
        wait_flag(&mut mainloop, &server_done, deadline)?;
    }
    let def_src_name = default_source.borrow().clone();
    let def_snk_name = default_sink.borrow().clone();

    // 2. Enumerate input sources (excluding monitor sources & NextVC virtual mic)
    let inputs = Rc::new(RefCell::new(Vec::<AudioDeviceInfo>::new()));
    let sources_done = Rc::new(RefCell::new(false));
    {
        let list_ref = Rc::clone(&inputs);
        let done = Rc::clone(&sources_done);
        let def_src = def_src_name.clone();
        let _op = introspector.get_source_info_list(move |res| match res {
            ListResult::Item(src) => {
                if src.monitor_of_sink.is_some() {
                    return;
                }
                let id = src
                    .name
                    .as_ref()
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                let desc = src
                    .description
                    .as_ref()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| id.clone());
                if id.is_empty() || is_nextvc_virtual_node(&id, &desc) {
                    return;
                }
                let is_default = def_src.as_deref() == Some(id.as_str());
                list_ref.borrow_mut().push(AudioDeviceInfo {
                    id,
                    description: desc,
                    kind: AudioDeviceKind::Input,
                    is_default,
                    sample_rate: src.sample_spec.rate,
                    channels: src.sample_spec.channels as u16,
                });
            }
            ListResult::End | ListResult::Error => {
                *done.borrow_mut() = true;
            }
        });
        wait_flag(&mut mainloop, &sources_done, deadline)?;
    }

    // 3. Enumerate output sinks (excluding NextVC's own virtual mic sink)
    let outputs = Rc::new(RefCell::new(Vec::<AudioDeviceInfo>::new()));
    let sinks_done = Rc::new(RefCell::new(false));
    {
        let list_ref = Rc::clone(&outputs);
        let done = Rc::clone(&sinks_done);
        let def_snk = def_snk_name.clone();
        let _op = introspector.get_sink_info_list(move |res| match res {
            ListResult::Item(snk) => {
                let id = snk
                    .name
                    .as_ref()
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                let desc = snk
                    .description
                    .as_ref()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| id.clone());
                if id.is_empty() || is_nextvc_virtual_node(&id, &desc) {
                    return;
                }
                let is_default = def_snk.as_deref() == Some(id.as_str());
                list_ref.borrow_mut().push(AudioDeviceInfo {
                    id,
                    description: desc,
                    kind: AudioDeviceKind::Output,
                    is_default,
                    sample_rate: snk.sample_spec.rate,
                    channels: snk.sample_spec.channels as u16,
                });
            }
            ListResult::End | ListResult::Error => {
                *done.borrow_mut() = true;
            }
        });
        wait_flag(&mut mainloop, &sinks_done, deadline)?;
    }

    context.disconnect();
    let in_list = inputs.borrow().clone();
    let out_list = outputs.borrow().clone();
    Ok((in_list, out_list))
}

fn wait_flag(mainloop: &mut Mainloop, flag: &Rc<RefCell<bool>>, deadline: Instant) -> Result<()> {
    while !*flag.borrow() {
        if Instant::now() > deadline {
            return Err(NextVCError::Audio("PulseAudio introspection timed out".into()));
        }
        match mainloop.iterate(false) {
            IterateResult::Quit(_) | IterateResult::Err(_) => {
                return Err(NextVCError::Audio("PulseAudio mainloop error".into()));
            }
            IterateResult::Success(_) => {}
        }
        if !*flag.borrow() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(())
}

/// Active callback-driven PipeWire/PulseAudio streams (capture + virtual mic + optional monitor).
///
/// All audio callbacks execute directly on the PulseAudio threaded mainloop with ZERO heap
/// allocations, ZERO mutex locks, and ZERO syscalls/logging — communicating purely through
/// lock-free `rtrb` SPSC ring buffers and atomic health/xrun flags.
pub struct PulseAudioStreams {
    mainloop: Rc<RefCell<ThreadedMainloop>>,
    context: Rc<RefCell<Context>>,
    capture_stream: Option<Rc<RefCell<Stream>>>,
    virtual_mic_stream: Option<Rc<RefCell<Stream>>>,
    monitor_stream: Option<Rc<RefCell<Stream>>>,
    sample_rate: u32,
}

// SAFETY: `PulseAudioStreams` is owned exclusively by the audio backend controller thread
// (never accessed concurrently from multiple threads; all live audio I/O runs inside
// `ThreadedMainloop` via lock-free `rtrb` ring buffers).
unsafe impl Send for PulseAudioStreams {}

impl PulseAudioStreams {
    /// Opens PipeWire/PulseAudio capture, virtual-mic playback, and optional monitor playback streams.
    pub fn start(
        input_device: Option<&str>,
        virtual_mic_sink: Option<&str>,
        monitor_device: Option<&str>,
        monitor_enabled: bool,
        capture_period_ms: u32,
        playback_target_ms: u32,
        capture_prod: rtrb::Producer<f32>,
        virtual_mic_cons: rtrb::Consumer<f32>,
        monitor_cons: Option<rtrb::Consumer<f32>>,
        health: Arc<StreamHealthFlags>,
    ) -> Result<Self> {
        // Resolve `None` (or accidental NextVC virtual node) to real physical non-NextVC
        // devices BEFORE opening streams, preventing feedback/silence self-loops even if the
        // user made "NextVC Virtual Microphone" their system default input!
        let resolved_input = resolve_physical_input_device(input_device);
        let resolved_monitor = if monitor_enabled {
            resolve_physical_output_device(monitor_device)
        } else {
            None
        };

        let mut proplist = Proplist::new()
            .ok_or_else(|| NextVCError::Audio("Failed to create PulseAudio proplist".into()))?;
        let _ = proplist.set_str(properties::APPLICATION_NAME, "NextVC");
        let _ = proplist.set_str(properties::APPLICATION_ID, "org.nextvc.app");

        let mainloop = Rc::new(RefCell::new(
            ThreadedMainloop::new().ok_or_else(|| {
                NextVCError::Audio("Failed to create PulseAudio threaded mainloop".into())
            })?,
        ));

        let context = Rc::new(RefCell::new(
            Context::new_with_proplist(&*mainloop.borrow(), "NextVC-Audio", &proplist)
                .ok_or_else(|| {
                    NextVCError::Audio("Failed to create PulseAudio context".into())
                })?,
        ));

        // Context state callback wakes threaded mainloop and flags disconnects atomically
        {
            let ml_ref = Rc::clone(&mainloop);
            let ctx_ref = Rc::clone(&context);
            let health_ref = Arc::clone(&health);
            context.borrow_mut().set_state_callback(Some(Box::new(move || {
                let state = unsafe { (*ctx_ref.as_ptr()).get_state() };
                match state {
                    ContextState::Ready => unsafe { (*ml_ref.as_ptr()).signal(false) },
                    ContextState::Failed | ContextState::Terminated => {
                        health_ref.capture_alive.store(false, Ordering::Release);
                        health_ref.virtual_mic_alive.store(false, Ordering::Release);
                        health_ref.monitor_alive.store(false, Ordering::Release);
                        unsafe { (*ml_ref.as_ptr()).signal(false) };
                    }
                    _ => {}
                }
            })));
        }

        context
            .borrow_mut()
            .connect(None, ContextFlagSet::NOAUTOSPAWN, None)
            .map_err(|e| NextVCError::Audio(format!("PulseAudio context connect failed: {e}")))?;

        mainloop.borrow_mut().lock();
        mainloop
            .borrow_mut()
            .start()
            .map_err(|e| NextVCError::Audio(format!("PulseAudio mainloop start failed: {e}")))?;

        // Wait until context is ready (bounded)
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match context.borrow().get_state() {
                ContextState::Ready => break,
                ContextState::Failed | ContextState::Terminated => {
                    mainloop.borrow_mut().unlock();
                    mainloop.borrow_mut().stop();
                    return Err(NextVCError::Audio("PulseAudio server unavailable".into()));
                }
                _ => {
                    if Instant::now() > deadline {
                        mainloop.borrow_mut().unlock();
                        mainloop.borrow_mut().stop();
                        return Err(NextVCError::Audio(
                            "Timed out waiting for PulseAudio server".into(),
                        ));
                    }
                    mainloop.borrow_mut().wait();
                }
            }
        }

        let capture_spec = Spec {
            format: Format::F32le,
            channels: 1,
            rate: INTERNAL_SAMPLE_RATE,
        };
        let playback_spec = Spec {
            format: Format::F32le,
            channels: 2,
            rate: INTERNAL_SAMPLE_RATE,
        };
        if !capture_spec.is_valid() || !playback_spec.is_valid() {
            mainloop.borrow_mut().unlock();
            mainloop.borrow_mut().stop();
            return Err(NextVCError::Audio("Invalid PulseAudio sample spec".into()));
        }

        // 1. Capture stream (Hardware Microphone -> capture_prod)
        let capture_stream = match open_capture_stream(
            &mainloop,
            &context,
            capture_spec,
            resolved_input.as_deref(),
            capture_period_ms,
            capture_prod,
            Arc::clone(&health),
        ) {
            Ok(s) => Some(s),
            Err(e) => {
                mainloop.borrow_mut().unlock();
                mainloop.borrow_mut().stop();
                return Err(e);
            }
        };

        // 2. Virtual Microphone Output Stream (virtual_mic_cons -> NextVC Virtual Mic sink)
        let virtual_mic_stream = if let Some(sink_name) = virtual_mic_sink {
            match open_playback_stream(
                &mainloop,
                &context,
                playback_spec,
                "NextVC Virtual Mic Feed",
                Some(sink_name),
                capture_period_ms,
                playback_target_ms,
                virtual_mic_cons,
                Arc::clone(&health),
                true,
            ) {
                Ok(s) => Some(s),
                Err(_) => {
                    // Virtual mic sink may not exist yet; mark inactive so watchdog retries
                    health.virtual_mic_alive.store(false, Ordering::Release);
                    None
                }
            }
        } else {
            health.virtual_mic_alive.store(false, Ordering::Release);
            None
        };

        // 3. Optional Monitoring Playback Stream (monitor_cons -> headphones/speakers)
        let monitor_stream = if monitor_enabled {
            if let Some(cons) = monitor_cons {
                match open_playback_stream(
                    &mainloop,
                    &context,
                    playback_spec,
                    "NextVC Monitor",
                    resolved_monitor.as_deref(),
                    capture_period_ms,
                    playback_target_ms,
                    cons,
                    Arc::clone(&health),
                    false,
                ) {
                    Ok(s) => Some(s),
                    Err(_) => {
                        health.monitor_alive.store(false, Ordering::Release);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            health.monitor_alive.store(false, Ordering::Release);
            None
        };

        mainloop.borrow_mut().unlock();

        Ok(Self {
            mainloop,
            context,
            capture_stream,
            virtual_mic_stream,
            monitor_stream,
            sample_rate: INTERNAL_SAMPLE_RATE,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

impl Drop for PulseAudioStreams {
    fn drop(&mut self) {
        self.mainloop.borrow_mut().lock();
        if let Some(s) = self.capture_stream.take() {
            let mut st = s.borrow_mut();
            st.set_read_callback(None);
            st.set_state_callback(None);
            let _ = st.disconnect();
        }
        if let Some(s) = self.virtual_mic_stream.take() {
            let mut st = s.borrow_mut();
            st.set_write_callback(None);
            st.set_state_callback(None);
            let _ = st.disconnect();
        }
        if let Some(s) = self.monitor_stream.take() {
            let mut st = s.borrow_mut();
            st.set_write_callback(None);
            st.set_state_callback(None);
            let _ = st.disconnect();
        }
        {
            let mut ctx = self.context.borrow_mut();
            ctx.set_state_callback(None);
            ctx.disconnect();
        }
        self.mainloop.borrow_mut().unlock();
        self.mainloop.borrow_mut().stop();
    }
}

/// Opens a low-latency callback-driven capture stream (caller MUST hold `mainloop.lock()`).
fn open_capture_stream(
    mainloop: &Rc<RefCell<ThreadedMainloop>>,
    context: &Rc<RefCell<Context>>,
    spec: Spec,
    device: Option<&str>,
    period_ms: u32,
    mut producer: rtrb::Producer<f32>,
    health: Arc<StreamHealthFlags>,
) -> Result<Rc<RefCell<Stream>>> {
    let mut props = Proplist::new()
        .ok_or_else(|| NextVCError::Audio("Failed to create stream proplist".into()))?;
    let _ = props.set_str(properties::MEDIA_NAME, "NextVC Microphone Input");
    let _ = props.set_str(properties::MEDIA_ROLE, "communication");

    let stream = Rc::new(RefCell::new(
        Stream::new_with_proplist(
            &mut *context.borrow_mut(),
            "NextVC Microphone Input",
            &spec,
            None,
            &mut props,
        )
        .ok_or_else(|| NextVCError::Audio("Failed to create capture stream".into()))?,
    ));

    // State callback
    {
        let ml_ref = Rc::clone(mainloop);
        let st_ref = Rc::clone(&stream);
        let h_ref = Arc::clone(&health);
        stream.borrow_mut().set_state_callback(Some(Box::new(move || {
            let state = unsafe { (*st_ref.as_ptr()).get_state() };
            match state {
                StreamState::Ready => {
                    h_ref.capture_alive.store(true, Ordering::Release);
                    unsafe { (*ml_ref.as_ptr()).signal(false) };
                }
                StreamState::Failed | StreamState::Terminated => {
                    h_ref.capture_alive.store(false, Ordering::Release);
                    unsafe { (*ml_ref.as_ptr()).signal(false) };
                }
                _ => {}
            }
        })));
    }

    // HARD REAL-TIME CAPTURE CALLBACK: zero heap allocations, zero locks, zero syscalls/logging!
    {
        let st_ref = Rc::clone(&stream);
        let h_ref = Arc::clone(&health);
        stream
            .borrow_mut()
            .set_read_callback(Some(Box::new(move |_nbytes| {
                let st = unsafe { &mut *st_ref.as_ptr() };
                loop {
                    match st.peek() {
                        Ok(PeekResult::Empty) => break,
                        Ok(PeekResult::Hole(_)) => {
                            let _ = st.discard();
                            h_ref.capture_xruns.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(PeekResult::Data(bytes)) => {
                            let mut overrun = false;
                            let count = (bytes.len() / 4) as u64;
                            h_ref.capture_samples.fetch_add(count, Ordering::Relaxed);
                            h_ref.capture_max_burst.fetch_max(count, Ordering::Relaxed);
                            for chunk in bytes.chunks_exact(4) {
                                let sample =
                                    f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                                if producer.push(sample).is_err() {
                                    overrun = true;
                                }
                            }
                            if overrun {
                                h_ref.capture_xruns.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = st.discard();
                        }
                        Err(_) => break,
                    }
                }
            })));
    }

    let frag_samples = ((spec.rate as u64 * period_ms.max(4) as u64) / 1000) as u32;
    let frag_bytes = frag_samples * 4;
    let attr = BufferAttr {
        maxlength: u32::MAX,
        tlength: u32::MAX,
        prebuf: u32::MAX,
        minreq: u32::MAX,
        fragsize: frag_bytes,
    };

    stream
        .borrow_mut()
        .connect_record(device, Some(&attr), StreamFlagSet::ADJUST_LATENCY)
        .map_err(|e| NextVCError::Audio(format!("Failed to connect capture stream: {e}")))?;

    wait_stream_ready(mainloop, &stream, "capture")?;
    Ok(stream)
}

/// Opens a low-latency callback-driven playback stream (caller MUST hold `mainloop.lock()`).
#[allow(clippy::too_many_arguments)]
fn open_playback_stream(
    mainloop: &Rc<RefCell<ThreadedMainloop>>,
    context: &Rc<RefCell<Context>>,
    spec: Spec,
    media_name: &str,
    sink_device: Option<&str>,
    period_ms: u32,
    target_ms: u32,
    mut consumer: rtrb::Consumer<f32>,
    health: Arc<StreamHealthFlags>,
    is_virtual_mic: bool,
) -> Result<Rc<RefCell<Stream>>> {
    let mut props = Proplist::new()
        .ok_or_else(|| NextVCError::Audio("Failed to create playback proplist".into()))?;
    let _ = props.set_str(properties::MEDIA_NAME, media_name);
    let _ = props.set_str(properties::MEDIA_ROLE, "communication");

    let stream = Rc::new(RefCell::new(
        Stream::new_with_proplist(
            &mut *context.borrow_mut(),
            media_name,
            &spec,
            None,
            &mut props,
        )
        .ok_or_else(|| NextVCError::Audio(format!("Failed to create stream {media_name}")))?,
    ));

    // State callback
    {
        let ml_ref = Rc::clone(mainloop);
        let st_ref = Rc::clone(&stream);
        let h_ref = Arc::clone(&health);
        stream.borrow_mut().set_state_callback(Some(Box::new(move || {
            let state = unsafe { (*st_ref.as_ptr()).get_state() };
            let flag = if is_virtual_mic {
                &h_ref.virtual_mic_alive
            } else {
                &h_ref.monitor_alive
            };
            match state {
                StreamState::Ready => {
                    flag.store(true, Ordering::Release);
                    unsafe { (*ml_ref.as_ptr()).signal(false) };
                }
                StreamState::Failed | StreamState::Terminated => {
                    flag.store(false, Ordering::Release);
                    unsafe { (*ml_ref.as_ptr()).signal(false) };
                }
                _ => {}
            }
        })));
    }

    // HARD REAL-TIME PLAYBACK CALLBACK: zero heap allocations, zero locks, zero syscalls/logging!
    {
        let st_ref = Rc::clone(&stream);
        let h_ref = Arc::clone(&health);
        let channels = (spec.channels as usize).max(1);
        let frame_bytes = channels * 4;
        let mut smoother = UnderrunSmoother::new();
        stream
            .borrow_mut()
            .set_write_callback(Some(Box::new(move |nbytes| {
                let st = unsafe { &mut *st_ref.as_ptr() };
                let aligned = (nbytes / frame_bytes) * frame_bytes;
                if aligned == 0 {
                    return;
                }
                if let Ok(Some(buf)) = st.begin_write(Some(aligned)) {
                    let frames = (buf.len() / frame_bytes) as u64;
                    let fill_before = consumer.slots() as u64;
                    if is_virtual_mic {
                        h_ref.virtual_mic_samples.fetch_add(frames, Ordering::Relaxed);
                        h_ref.virtual_mic_max_burst.fetch_max(frames, Ordering::Relaxed);
                        h_ref.vm_rb_min_fill.fetch_min(fill_before, Ordering::Relaxed);
                        h_ref.vm_rb_max_fill.fetch_max(fill_before, Ordering::Relaxed);
                    } else {
                        h_ref.monitor_samples.fetch_add(frames, Ordering::Relaxed);
                        h_ref.monitor_max_burst.fetch_max(frames, Ordering::Relaxed);
                        h_ref.mon_rb_min_fill.fetch_min(fill_before, Ordering::Relaxed);
                        h_ref.mon_rb_max_fill.fetch_max(fill_before, Ordering::Relaxed);
                    }
                    let mut had_new_underrun = false;
                    for frame in buf.chunks_exact_mut(frame_bytes) {
                        let (sample, started) = smoother.next_sample(&mut consumer);
                        if started {
                            had_new_underrun = true;
                        }
                        let bytes = sample.to_le_bytes();
                        for ch_slot in frame.chunks_exact_mut(4) {
                            ch_slot.copy_from_slice(&bytes);
                        }
                    }
                    if had_new_underrun {
                        let counter = if is_virtual_mic {
                            &h_ref.virtual_mic_xruns
                        } else {
                            &h_ref.monitor_xruns
                        };
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = st.write(buf, None, 0, SeekMode::Relative);
                }
            })));
    }

    let frame_bytes = (spec.channels as u32).max(1) * 4;
    let tlength_samples = ((spec.rate as u64 * target_ms.max(8) as u64) / 1000) as u32;
    let minreq_samples = ((spec.rate as u64 * (period_ms / 2).max(4) as u64) / 1000) as u32;
    let attr = BufferAttr {
        maxlength: tlength_samples * frame_bytes * 2,
        tlength: tlength_samples * frame_bytes,
        prebuf: 0, // Never stall on underrun; UnderrunSmoother outputs smooth silence
        minreq: minreq_samples * frame_bytes,
        fragsize: u32::MAX,
    };

    // Pin virtual mic playback strictly to `NextVCVirtualSink` (`DONT_MOVE`) so PipeWire/
    // WirePlumber never reroutes virtual mic audio to speakers if the virtual sink restarts.
    let flags = if is_virtual_mic {
        StreamFlagSet::ADJUST_LATENCY | StreamFlagSet::DONT_MOVE
    } else {
        StreamFlagSet::ADJUST_LATENCY
    };

    stream
        .borrow_mut()
        .connect_playback(sink_device, Some(&attr), flags, None, None)
        .map_err(|e| {
            NextVCError::Audio(format!("Failed to connect playback stream ({media_name}): {e}"))
        })?;

    wait_stream_ready(mainloop, &stream, media_name)?;
    Ok(stream)
}

fn wait_stream_ready(
    mainloop: &Rc<RefCell<ThreadedMainloop>>,
    stream: &Rc<RefCell<Stream>>,
    label: &str,
) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match stream.borrow().get_state() {
            StreamState::Ready => return Ok(()),
            StreamState::Failed | StreamState::Terminated => {
                return Err(NextVCError::Audio(format!(
                    "PulseAudio stream '{label}' failed to start"
                )));
            }
            _ => {
                if Instant::now() > deadline {
                    return Err(NextVCError::Audio(format!(
                        "Timed out waiting for PulseAudio stream '{label}'"
                    )));
                }
                mainloop.borrow_mut().wait();
            }
        }
    }
}
