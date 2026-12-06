use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::thread::{self, JoinHandle};

use nextvc_core::{NextVCError, Result};
use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGTERM};
use signal_hook::iterator::{Handle as SignalIteratorHandle, Signals};

use crate::virtual_mic::VirtualMicBridge;

static PANIC_HOOK_ONCE: Once = Once::new();

/// Handle returned by [`install_lifecycle_handlers`] for observing termination signals
/// (`SIGINT`, `SIGTERM`, `SIGHUP`) and cleanly stopping the signal listener thread.
pub struct ShutdownHandle {
    shutdown_flag: Arc<AtomicBool>,
    signal_handle: SignalIteratorHandle,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl ShutdownHandle {
    /// Returns `true` once `SIGINT`, `SIGTERM`, or `SIGHUP` has been received.
    pub fn is_shutdown_requested(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    /// Returns a clone of the shared atomic shutdown flag.
    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown_flag)
    }

    /// Close the background signal listener thread cleanly.
    pub fn close(&self) {
        self.signal_handle.close();
        if let Ok(mut slot) = self.thread.lock() {
            if let Some(handle) = slot.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for ShutdownHandle {
    fn drop(&mut self) {
        self.close();
    }
}

/// Install a global panic hook (preserving any previously installed hook) that cleans up
/// the NextVC virtual microphone nodes on unwind before the process exits.
///
/// Safe to call multiple times; the hook is installed once per process.
pub fn install_panic_cleanup_hook(sink_name: impl Into<String>, mic_name: impl Into<String>) {
    let sink_name = sink_name.into();
    let mic_name = mic_name.into();

    PANIC_HOOK_ONCE.call_once(move || {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |panic_info| {
            VirtualMicBridge::cleanup_existing(&sink_name, &mic_name);
            prev(panic_info);
        }));
    });
}

/// Install both:
/// 1. A POSIX signal handler thread for `SIGINT`, `SIGTERM`, and `SIGHUP` that sets the
///    returned shutdown flag, invokes `on_signal`, and cleans up virtual mic nodes.
/// 2. A panic cleanup hook that tears down any NextVC virtual mic nodes if a panic occurs.
pub fn install_lifecycle_handlers<F>(
    sink_name: impl Into<String>,
    mic_name: impl Into<String>,
    on_signal: F,
) -> Result<ShutdownHandle>
where
    F: Fn(i32) + Send + 'static,
{
    let sink_name = sink_name.into();
    let mic_name = mic_name.into();

    install_panic_cleanup_hook(sink_name.clone(), mic_name.clone());

    let mut signals = Signals::new([SIGINT, SIGTERM, SIGHUP]).map_err(|e| {
        NextVCError::VirtualMic(format!("Failed to register POSIX signal handlers: {e}"))
    })?;
    let signal_handle = signals.handle();
    let shutdown_flag = Arc::new(AtomicBool::new(false));
    let flag_bg = Arc::clone(&shutdown_flag);

    let thread = thread::Builder::new()
        .name("nextvc-signals".to_string())
        .spawn(move || {
            for sig in signals.forever() {
                flag_bg.store(true, Ordering::Release);
                on_signal(sig);
                VirtualMicBridge::cleanup_existing(&sink_name, &mic_name);
                break;
            }
        })
        .map_err(|e| {
            NextVCError::VirtualMic(format!("Failed to spawn signal handler thread: {e}"))
        })?;

    Ok(ShutdownHandle {
        shutdown_flag,
        signal_handle,
        thread: Mutex::new(Some(thread)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_handler_starts_and_closes_cleanly() {
        let handle = install_lifecycle_handlers("NextVCTestSink", "NextVCTestMic", |_sig| {})
            .expect("should register signal handlers");
        assert!(!handle.is_shutdown_requested());
        handle.close();
        assert!(!handle.is_shutdown_requested());
    }
}
