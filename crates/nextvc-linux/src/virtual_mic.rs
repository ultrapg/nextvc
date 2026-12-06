use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::CommandExt;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use nextvc_core::{NextVCError, Result};

/// Internal PipeWire/PulseAudio node name for the virtual sink that NextVC writes converted audio into.
pub const DEFAULT_SINK_NAME: &str = "NextVCVirtualSink";
/// Human-readable description for the internal virtual sink.
pub const DEFAULT_SINK_DESC: &str = "NextVC Virtual Output";
/// Internal PipeWire/PulseAudio node name for the system-wide virtual microphone source.
pub const DEFAULT_MIC_NAME: &str = "NextVCVirtualMic";
/// Human-readable microphone name shown in Discord, OBS, browsers, and games.
pub const DEFAULT_MIC_DESC: &str = "NextVC Virtual Microphone";
/// Default sample rate matching standard Linux PipeWire/PulseAudio sessions.
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Default channel count (stereo for broad compatibility with PipeWire/WebRTC/Discord).
pub const DEFAULT_CHANNELS: u32 = 2;

const STARTUP_TIMEOUT: Duration = Duration::from_secs(5);
const LINK_TIMEOUT: Duration = Duration::from_millis(2500);
const POLL_INTERVAL: Duration = Duration::from_millis(50);
const SHUTDOWN_GRACE: Duration = Duration::from_millis(1000);
const REMOVAL_TIMEOUT: Duration = Duration::from_millis(1500);

/// Configuration for the NextVC system-wide virtual microphone.
#[derive(Debug, Clone)]
pub struct VirtualMicConfig {
    pub sink_name: String,
    pub sink_desc: String,
    pub mic_name: String,
    pub mic_desc: String,
    pub channels: u32,
    pub sample_rate: u32,
    pub latency_ms: Option<u32>,
    pub watchdog_interval: Duration,
}

impl Default for VirtualMicConfig {
    fn default() -> Self {
        Self {
            sink_name: DEFAULT_SINK_NAME.to_string(),
            sink_desc: DEFAULT_SINK_DESC.to_string(),
            mic_name: DEFAULT_MIC_NAME.to_string(),
            mic_desc: DEFAULT_MIC_DESC.to_string(),
            channels: DEFAULT_CHANNELS,
            sample_rate: DEFAULT_SAMPLE_RATE,
            latency_ms: None,
            watchdog_interval: Duration::from_secs(2),
        }
    }
}

impl VirtualMicConfig {
    /// Validate a PipeWire/PulseAudio node identifier (ASCII alphanumeric, `_`, `-`, `.`).
    pub fn is_valid_name(name: &str) -> bool {
        !name.is_empty()
            && name.len() <= 128
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    }

    pub fn validate(&self) -> Result<()> {
        if !Self::is_valid_name(&self.sink_name) {
            return Err(NextVCError::VirtualMic(format!(
                "Invalid virtual sink name: '{}'",
                self.sink_name
            )));
        }
        if !Self::is_valid_name(&self.mic_name) {
            return Err(NextVCError::VirtualMic(format!(
                "Invalid virtual mic name: '{}'",
                self.mic_name
            )));
        }
        if self.channels == 0 || self.channels > 2 {
            return Err(NextVCError::VirtualMic(format!(
                "Unsupported channel count {} (expected 1 or 2)",
                self.channels
            )));
        }
        if self.sample_rate < 8_000 || self.sample_rate > 192_000 {
            return Err(NextVCError::VirtualMic(format!(
                "Unsupported sample rate {} Hz",
                self.sample_rate
            )));
        }
        Ok(())
    }
}

/// Active audio server backend powering the virtual microphone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualMicBackend {
    PipeWire,
    PulseAudio,
}

impl VirtualMicBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            VirtualMicBackend::PipeWire => "PipeWire",
            VirtualMicBackend::PulseAudio => "PulseAudio",
        }
    }
}

enum BackendHandle {
    PipeWire {
        child: Child,
        _stdin: ChildStdin,
        last_stderr: Arc<Mutex<Vec<String>>>,
    },
    PulseAudio {
        null_sink_id: u32,
        remap_source_id: u32,
    },
}

/// Low-level PipeWire / PulseAudio virtual microphone bridge.
///
/// Creates:
/// 1. An internal virtual sink (`NextVCVirtualSink`) where `nextvc-audio` plays converted audio.
/// 2. A real system-wide virtual microphone source (`NextVCVirtualMic`, described as
///    `"NextVC Virtual Microphone"`) with `media.class = "Audio/Source/Virtual"` so Discord,
///    OBS, Chromium/Firefox WebRTC, and games list it as a genuine microphone (not a monitor).
pub struct VirtualMicBridge {
    config: VirtualMicConfig,
    backend_handle: Option<BackendHandle>,
    active_backend: Option<VirtualMicBackend>,
    active_flag: Arc<AtomicBool>,
    sink_id: Option<u32>,
    source_id: Option<u32>,
}

impl VirtualMicBridge {
    pub fn new(config: VirtualMicConfig) -> Self {
        Self {
            config,
            backend_handle: None,
            active_backend: None,
            active_flag: Arc::new(AtomicBool::new(false)),
            sink_id: None,
            source_id: None,
        }
    }

    /// Returns true if `pw-cli` and `pw-link` are available and PipeWire is reachable.
    pub fn is_pipewire_available() -> bool {
        let pw_cli_ok = cmd_c("pw-cli")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        let pw_link_ok = cmd_c("pw-link")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        pw_cli_ok && pw_link_ok
    }

    /// Returns true if `pactl` is available and a PulseAudio / pipewire-pulse daemon responds.
    pub fn is_pulse_available() -> bool {
        cmd_c("pactl")
            .arg("info")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    /// Clean up any orphaned NextVC virtual microphone nodes or PulseAudio modules
    /// left behind by a prior killed or crashed process.
    pub fn cleanup_existing(sink_name: &str, mic_name: &str) {
        cleanup_pipewire_nodes(sink_name, mic_name);

        if let Ok(modules) = list_pulse_modules() {
            for (id, name, args) in modules {
                let matches = match name.as_str() {
                    "module-null-sink" => has_module_arg(&args, "sink_name", sink_name),
                    "module-remap-source" => {
                        has_module_arg(&args, "source_name", mic_name)
                            || has_module_arg(&args, "source_name", sink_name)
                    }
                    _ => false,
                };
                if matches {
                    let _ = unload_pulse_module(id);
                }
            }
        }
    }

    /// Start the virtual microphone bridge, preferring native PipeWire and falling back to PulseAudio.
    pub fn start(&mut self) -> Result<()> {
        self.config.validate()?;
        self.stop();
        Self::cleanup_existing(&self.config.sink_name, &self.config.mic_name);

        let try_pipewire = Self::is_pipewire_available();
        let try_pulse = Self::is_pulse_available();

        if !try_pipewire && !try_pulse {
            return Err(NextVCError::VirtualMic(
                "Neither PipeWire (pw-cli/pw-link) nor PulseAudio (pactl) is available".to_string(),
            ));
        }

        // Snapshot user's current default sink/source so we can restore them if WirePlumber
        // or PulseAudio ever auto-switches defaults to our newly created virtual nodes.
        let prev_default_sink = get_default_sink()
            .ok()
            .flatten()
            .filter(|s| s != &self.config.sink_name);
        let prev_default_source = get_default_source()
            .ok()
            .flatten()
            .filter(|s| {
                s != &self.config.mic_name && s != &format!("{}.monitor", self.config.sink_name)
            });

        let mut last_err = String::new();

        if try_pipewire {
            match self.setup_pipewire() {
                Ok(()) => {
                    self.restore_defaults_if_hijacked(
                        prev_default_sink.as_deref(),
                        prev_default_source.as_deref(),
                    );
                    self.active_backend = Some(VirtualMicBackend::PipeWire);
                    self.active_flag.store(true, Ordering::Release);
                    self.resolve_device_ids();
                    return Ok(());
                }
                Err(e) => {
                    self.stop();
                    last_err = e.to_string();
                }
            }
        }

        if try_pulse {
            match self.setup_pulse() {
                Ok(()) => {
                    self.restore_defaults_if_hijacked(
                        prev_default_sink.as_deref(),
                        prev_default_source.as_deref(),
                    );
                    self.active_backend = Some(VirtualMicBackend::PulseAudio);
                    self.active_flag.store(true, Ordering::Release);
                    self.resolve_device_ids();
                    return Ok(());
                }
                Err(e) => {
                    self.stop();
                    last_err = e.to_string();
                }
            }
        }

        Err(NextVCError::VirtualMic(format!(
            "Failed to initialize virtual microphone: {last_err}"
        )))
    }

    fn restore_defaults_if_hijacked(&self, prev_sink: Option<&str>, prev_source: Option<&str>) {
        if let Some(prev) = prev_sink {
            if let Ok(Some(curr)) = get_default_sink() {
                if curr == self.config.sink_name {
                    let _ = set_default_sink(prev);
                }
            }
        }
        if let Some(prev) = prev_source {
            let monitor = format!("{}.monitor", self.config.sink_name);
            if let Ok(Some(curr)) = get_default_source() {
                if curr == self.config.mic_name || curr == monitor {
                    let _ = set_default_source(prev);
                }
            }
        }
    }

    fn resolve_device_ids(&mut self) {
        self.sink_id = find_sink(&self.config.sink_name).ok().flatten().map(|d| d.id);
        self.source_id = find_source(&self.config.mic_name)
            .ok()
            .flatten()
            .map(|d| d.id);
    }

    fn setup_pipewire(&mut self) -> Result<()> {
        let pos = match self.config.channels {
            1 => "[ MONO ]",
            _ => "[ FL FR ]",
        };

        let latency = match self.config.latency_ms {
            Some(ms) if ms > 0 => format!(
                " node.latency = \"{}/{}\"",
                (ms as u64 * self.config.sample_rate as u64) / 1000,
                self.config.sample_rate
            ),
            _ => String::new(),
        };

        let mut cmd = cmd_c("pw-cli");
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::piped());

        // Kernel fail-safe: send SIGTERM to pw-cli if the NextVC parent process dies (even on SIGKILL).
        let parent_pid = std::process::id() as libc::pid_t;
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    libc::_exit(1);
                }
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| NextVCError::VirtualMic(format!("Failed to spawn pw-cli: {e}")))?;

        let mut stdin = match child.stdin.take() {
            Some(stdin) => stdin,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(NextVCError::VirtualMic(
                    "Failed to acquire pw-cli stdin".to_string(),
                ));
            }
        };

        let last_stderr = Arc::new(Mutex::new(Vec::new()));
        if let Some(stderr) = child.stderr.take() {
            let storage = Arc::clone(&last_stderr);
            thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(std::result::Result::ok) {
                    if let Ok(mut lines) = storage.lock() {
                        if lines.len() >= 20 {
                            lines.remove(0);
                        }
                        lines.push(line);
                    }
                }
            });
        }

        let sink_desc = escape_pw_string(&self.config.sink_desc);
        let mic_desc = escape_pw_string(&self.config.mic_desc);
        let rate = self.config.sample_rate;

        let create_sink = format!(
            "create-node adapter {{ factory.name = support.null-audio-sink node.name = \"{}\" node.description = \"{}\" device.description = \"{}\" node.nick = \"{}\" media.class = \"Audio/Sink\" priority.driver = 1 priority.session = 1 node.pause-on-idle = false audio.position = {} audio.rate = {}{} }}\n",
            self.config.sink_name, sink_desc, sink_desc, sink_desc, pos, rate, latency
        );
        let create_mic = format!(
            "create-node adapter {{ factory.name = support.null-audio-sink node.name = \"{}\" node.description = \"{}\" device.description = \"{}\" node.nick = \"{}\" media.class = \"Audio/Source/Virtual\" priority.driver = 1 priority.session = 1 node.pause-on-idle = false audio.position = {} audio.rate = {}{} }}\n",
            self.config.mic_name, mic_desc, mic_desc, mic_desc, pos, rate, latency
        );

        let write_res = stdin
            .write_all(create_sink.as_bytes())
            .and_then(|()| stdin.write_all(create_mic.as_bytes()))
            .and_then(|()| stdin.flush());

        if let Err(e) = write_res {
            let _ = child.kill();
            let _ = child.wait();
            return Err(NextVCError::VirtualMic(format!(
                "Failed to write create-node commands to pw-cli: {e}"
            )));
        }

        self.backend_handle = Some(BackendHandle::PipeWire {
            child,
            _stdin: stdin,
            last_stderr,
        });

        self.wait_for_devices(true)?;
        self.link_pipewire_bridge()?;

        Ok(())
    }

    fn setup_pulse(&mut self) -> Result<()> {
        let sink_desc = escape_pulse_prop(&self.config.sink_desc);
        let mic_desc = escape_pulse_prop(&self.config.mic_desc);

        let null_sink_out = cmd_c("pactl")
            .args([
                "load-module",
                "module-null-sink",
                &format!("sink_name={}", self.config.sink_name),
                &format!("sink_properties=device.description=\"{sink_desc}\""),
                &format!("channels={}", self.config.channels),
                &format!("rate={}", self.config.sample_rate),
            ])
            .output()
            .map_err(|e| NextVCError::VirtualMic(format!("Failed to run pactl: {e}")))?;

        if !null_sink_out.status.success() {
            return Err(NextVCError::VirtualMic(format!(
                "Failed to load module-null-sink: {}",
                String::from_utf8_lossy(&null_sink_out.stderr).trim()
            )));
        }

        let null_sink_id = String::from_utf8_lossy(&null_sink_out.stdout)
            .trim()
            .parse::<u32>()
            .map_err(|e| {
                NextVCError::VirtualMic(format!("Failed to parse null-sink module ID: {e}"))
            })?;

        let remap_out = cmd_c("pactl")
            .args([
                "load-module",
                "module-remap-source",
                &format!("source_name={}", self.config.mic_name),
                &format!("master={}.monitor", self.config.sink_name),
                &format!("source_properties=device.description=\"{mic_desc}\""),
                &format!("channels={}", self.config.channels),
                &format!("rate={}", self.config.sample_rate),
            ])
            .output()
            .map_err(|e| NextVCError::VirtualMic(format!("Failed to run pactl: {e}")))?;

        if !remap_out.status.success() {
            let _ = unload_pulse_module(null_sink_id);
            return Err(NextVCError::VirtualMic(format!(
                "Failed to load module-remap-source: {}",
                String::from_utf8_lossy(&remap_out.stderr).trim()
            )));
        }

        let remap_source_id = String::from_utf8_lossy(&remap_out.stdout)
            .trim()
            .parse::<u32>()
            .map_err(|e| {
                let _ = unload_pulse_module(null_sink_id);
                NextVCError::VirtualMic(format!("Failed to parse remap-source module ID: {e}"))
            })?;

        self.backend_handle = Some(BackendHandle::PulseAudio {
            null_sink_id,
            remap_source_id,
        });

        self.wait_for_devices(false)?;
        Ok(())
    }

    fn wait_for_devices(&self, use_pipewire: bool) -> Result<()> {
        let start = Instant::now();
        loop {
            let sink_ok = if use_pipewire {
                pw_node_exists(&self.config.sink_name)
            } else {
                find_sink(&self.config.sink_name)
                    .map(|d| d.is_some())
                    .unwrap_or(false)
            };

            let mic_ok = if use_pipewire {
                pw_node_exists(&self.config.mic_name)
            } else {
                find_source(&self.config.mic_name)
                    .map(|d| d.is_some())
                    .unwrap_or(false)
            };

            if sink_ok && mic_ok {
                return Ok(());
            }

            if start.elapsed() >= STARTUP_TIMEOUT {
                let stderr_hint = self.recent_pipewire_stderr();
                return Err(NextVCError::VirtualMic(format!(
                    "Timed out waiting for virtual devices (sink: {}, mic: {}){}",
                    if sink_ok { "ready" } else { "missing" },
                    if mic_ok { "ready" } else { "missing" },
                    if stderr_hint.is_empty() {
                        String::new()
                    } else {
                        format!(" [pw-cli stderr: {stderr_hint}]")
                    }
                )));
            }

            thread::sleep(POLL_INTERVAL);
        }
    }

    fn recent_pipewire_stderr(&self) -> String {
        if let Some(BackendHandle::PipeWire { last_stderr, .. }) = &self.backend_handle {
            if let Ok(lines) = last_stderr.lock() {
                return lines.join(" | ");
            }
        }
        String::new()
    }

    fn expected_bridge_port_pairs(&self) -> Vec<(String, String)> {
        let sink = &self.config.sink_name;
        let mic = &self.config.mic_name;
        match self.config.channels {
            1 => vec![(format!("{sink}:monitor_MONO"), format!("{mic}:input_MONO"))],
            _ => vec![
                (format!("{sink}:monitor_FL"), format!("{mic}:input_FL")),
                (format!("{sink}:monitor_FR"), format!("{mic}:input_FR")),
            ],
        }
    }

    fn link_pipewire_bridge(&self) -> Result<()> {
        let pairs = self.expected_bridge_port_pairs();
        let deadline = Instant::now() + LINK_TIMEOUT;

        loop {
            let failures: Vec<String> = pairs
                .iter()
                .filter_map(|(out_p, in_p)| link_ports(out_p, in_p).err())
                .collect();

            if failures.is_empty() {
                return Ok(());
            }

            if Instant::now() >= deadline {
                return Err(NextVCError::VirtualMic(format!(
                    "Failed to link virtual sink to virtual mic: {}",
                    failures.join("; ")
                )));
            }

            thread::sleep(POLL_INTERVAL);
        }
    }

    /// Verify that the virtual sink, virtual mic, and internal PipeWire links are all alive.
    pub fn is_healthy(&mut self) -> bool {
        match &mut self.backend_handle {
            Some(BackendHandle::PipeWire { child, .. }) => {
                // Check if pw-cli process exited unexpectedly.
                match child.try_wait() {
                    Ok(None) => {}
                    _ => return false,
                }
                if !pw_node_exists(&self.config.sink_name) || !pw_node_exists(&self.config.mic_name)
                {
                    return false;
                }
                let pairs = self.expected_bridge_port_pairs();
                pairs.iter().all(|(a, b)| ports_are_linked(a, b))
            }
            Some(BackendHandle::PulseAudio { .. }) => {
                let sink_ok = find_sink(&self.config.sink_name)
                    .map(|d| d.is_some())
                    .unwrap_or(false);
                let mic_ok = find_source(&self.config.mic_name)
                    .map(|d| d.is_some())
                    .unwrap_or(false);
                sink_ok && mic_ok
            }
            None => false,
        }
    }

    /// Check virtual microphone health and automatically recover if PipeWire/PulseAudio
    /// restarted or dropped the nodes/links.
    ///
    /// Returns `Ok(true)` if recovery was performed, `Ok(false)` if already healthy.
    pub fn ensure_healthy(&mut self) -> Result<bool> {
        if self.is_healthy() {
            self.active_flag.store(true, Ordering::Release);
            return Ok(false);
        }

        // Fast path for PipeWire: if child and both nodes are still alive, only relink.
        let child_alive = match &mut self.backend_handle {
            Some(BackendHandle::PipeWire { child, .. }) => matches!(child.try_wait(), Ok(None)),
            _ => false,
        };
        let can_relink_only = child_alive
            && pw_node_exists(&self.config.sink_name)
            && pw_node_exists(&self.config.mic_name);

        if can_relink_only && self.link_pipewire_bridge().is_ok() {
            self.resolve_device_ids();
            self.active_flag.store(true, Ordering::Release);
            return Ok(true);
        }

        // Full recreation after PipeWire/PulseAudio restart or node removal.
        self.active_flag.store(false, Ordering::Release);
        self.start()?;
        Ok(true)
    }

    /// Force a clean teardown and recreation of the virtual microphone.
    pub fn reconnect(&mut self) -> Result<()> {
        self.stop();
        self.start()
    }

    /// Route an application playback stream (matched by any substring in `stream_patterns`)
    /// to `NextVCVirtualSink` and unlink it from default physical speakers.
    ///
    /// Returns `Ok(true)` if a matching stream was found and routed, `Ok(false)` otherwise.
    pub fn route_app_stream(&self, stream_patterns: &[&str]) -> Result<bool> {
        if stream_patterns.is_empty() {
            return Ok(false);
        }

        match &self.backend_handle {
            Some(BackendHandle::PipeWire { .. }) => {
                let app_out_ports = find_matching_output_ports(stream_patterns);
                if app_out_ports.is_empty() {
                    return Ok(false);
                }

                let existing_targets = get_connected_input_ports_for(&app_out_ports);
                let sink = &self.config.sink_name;

                for port in &app_out_ports {
                    if port.ends_with("_FL") || port.ends_with("_0") || port.ends_with("_MONO") {
                        let _ = link_ports(port, &format!("{sink}:playback_FL"));
                        let _ = link_ports(port, &format!("{sink}:playback_MONO"));
                    }
                    if port.ends_with("_FR") || port.ends_with("_1") {
                        let _ = link_ports(port, &format!("{sink}:playback_FR"));
                    }
                }

                for app_port in &app_out_ports {
                    for target in &existing_targets {
                        if !target.starts_with(sink) {
                            let _ = unlink_ports(app_port, target);
                        }
                    }
                }

                Ok(true)
            }
            Some(BackendHandle::PulseAudio { .. }) => {
                let inputs = list_sink_inputs_verbose()?;
                let mut routed = false;
                for (id, app_name) in inputs {
                    if stream_patterns.iter().any(|p| app_name.contains(p)) {
                        let _ = cmd_c("pactl")
                            .args(["move-sink-input", &id.to_string(), &self.config.sink_name])
                            .output();
                        routed = true;
                    }
                }
                Ok(routed)
            }
            None => Err(NextVCError::VirtualMic(
                "Virtual microphone is not running".to_string(),
            )),
        }
    }

    /// Cleanly stop the virtual microphone and verify that all virtual nodes are removed.
    pub fn stop(&mut self) {
        self.active_flag.store(false, Ordering::Release);
        self.active_backend = None;
        self.sink_id = None;
        self.source_id = None;

        if let Some(handle) = self.backend_handle.take() {
            match handle {
                BackendHandle::PipeWire {
                    mut child, _stdin, ..
                } => {
                    drop(_stdin);
                    unsafe {
                        libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
                    }
                    let start = Instant::now();
                    while start.elapsed() < SHUTDOWN_GRACE {
                        if let Ok(Some(_)) = child.try_wait() {
                            break;
                        }
                        thread::sleep(Duration::from_millis(20));
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                }
                BackendHandle::PulseAudio {
                    null_sink_id,
                    remap_source_id,
                } => {
                    let _ = unload_pulse_module(remap_source_id);
                    let _ = unload_pulse_module(null_sink_id);
                }
            }
        }

        // Secondary sweep for any lingering nodes/modules.
        Self::cleanup_existing(&self.config.sink_name, &self.config.mic_name);

        let start = Instant::now();
        while start.elapsed() < REMOVAL_TIMEOUT {
            let pw_sink_gone = !pw_node_exists(&self.config.sink_name);
            let pw_mic_gone = !pw_node_exists(&self.config.mic_name);
            let pa_sink_gone = find_sink(&self.config.sink_name)
                .map(|s| s.is_none())
                .unwrap_or(true);
            let pa_mic_gone = find_source(&self.config.mic_name)
                .map(|m| m.is_none())
                .unwrap_or(true);

            if pw_sink_gone && pw_mic_gone && pa_sink_gone && pa_mic_gone {
                break;
            }
            thread::sleep(Duration::from_millis(30));
        }
    }

    pub fn config(&self) -> &VirtualMicConfig {
        &self.config
    }

    pub fn sink_name(&self) -> &str {
        &self.config.sink_name
    }

    pub fn mic_name(&self) -> &str {
        &self.config.mic_name
    }

    pub fn mic_description(&self) -> &str {
        &self.config.mic_desc
    }

    pub fn backend(&self) -> Option<VirtualMicBackend> {
        self.active_backend
    }

    pub fn is_active(&self) -> bool {
        self.active_flag.load(Ordering::Acquire)
    }

    pub fn active_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.active_flag)
    }

    pub fn sink_id(&self) -> Option<u32> {
        self.sink_id
    }

    pub fn source_id(&self) -> Option<u32> {
        self.source_id
    }

    /// Count how many applications (e.g. Discord, OBS, browser tabs) are actively capturing
    /// from the NextVC virtual microphone.
    pub fn active_listener_count(&self) -> usize {
        self.source_id
            .map(count_listeners_for_source)
            .unwrap_or(0)
    }
}

impl Drop for VirtualMicBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Thread-safe high-level virtual microphone manager with an automatic health watchdog.
///
/// The watchdog monitors PipeWire/PulseAudio in the background and automatically recreates
/// the virtual microphone if the audio daemon restarts or removes the virtual nodes.
pub struct VirtualMicManager {
    bridge: Arc<Mutex<VirtualMicBridge>>,
    config: VirtualMicConfig,
    active_flag: Arc<AtomicBool>,
    watchdog_stop: Arc<(Mutex<bool>, Condvar)>,
    watchdog_thread: Mutex<Option<JoinHandle<()>>>,
}

impl VirtualMicManager {
    /// Start the virtual microphone and launch its background health watchdog.
    pub fn start(config: VirtualMicConfig) -> Result<Self> {
        let mut bridge = VirtualMicBridge::new(config.clone());
        bridge.start()?;
        let active_flag = bridge.active_flag();

        let bridge = Arc::new(Mutex::new(bridge));
        let watchdog_stop = Arc::new((Mutex::new(false), Condvar::new()));

        let handle = if !config.watchdog_interval.is_zero() {
            let bridge_bg = Arc::clone(&bridge);
            let stop_bg = Arc::clone(&watchdog_stop);
            let interval = config.watchdog_interval;
            let active_bg = Arc::clone(&active_flag);

            Some(
                thread::Builder::new()
                    .name("nextvc-vmic-watchdog".to_string())
                    .spawn(move || {
                        let (lock, cvar) = &*stop_bg;
                        let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while !*stopped {
                            let (guard, _) = cvar
                                .wait_timeout(stopped, interval)
                                .unwrap_or_else(|e| e.into_inner());
                            stopped = guard;
                            if *stopped {
                                break;
                            }
                            drop(stopped);

                            if let Ok(mut b) = bridge_bg.lock() {
                                if let Err(_) = b.ensure_healthy() {
                                    active_bg.store(false, Ordering::Release);
                                }
                            }

                            stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    })
                    .map_err(|e| {
                        NextVCError::VirtualMic(format!(
                            "Failed to spawn virtual mic watchdog thread: {e}"
                        ))
                    })?,
            )
        } else {
            None
        };

        Ok(Self {
            bridge,
            config,
            active_flag,
            watchdog_stop,
            watchdog_thread: Mutex::new(handle),
        })
    }

    pub fn sink_name(&self) -> &str {
        &self.config.sink_name
    }

    pub fn mic_name(&self) -> &str {
        &self.config.mic_name
    }

    pub fn mic_description(&self) -> &str {
        &self.config.mic_desc
    }

    pub fn is_active(&self) -> bool {
        self.active_flag.load(Ordering::Acquire)
    }

    pub fn active_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.active_flag)
    }

    pub fn backend(&self) -> Option<VirtualMicBackend> {
        self.bridge.lock().ok().and_then(|b| b.backend())
    }

    pub fn reconnect(&self) -> Result<()> {
        let mut bridge = self.bridge.lock().map_err(|_| {
            NextVCError::VirtualMic("Virtual microphone lock poisoned".to_string())
        })?;
        bridge.reconnect()
    }

    pub fn route_app_stream(&self, stream_patterns: &[&str]) -> Result<bool> {
        let bridge = self.bridge.lock().map_err(|_| {
            NextVCError::VirtualMic("Virtual microphone lock poisoned".to_string())
        })?;
        bridge.route_app_stream(stream_patterns)
    }

    pub fn active_listener_count(&self) -> usize {
        self.bridge
            .lock()
            .map(|b| b.active_listener_count())
            .unwrap_or(0)
    }

    /// Stop the watchdog thread and tear down all virtual microphone nodes cleanly.
    pub fn stop(&self) {
        {
            let (lock, cvar) = &*self.watchdog_stop;
            if let Ok(mut stopped) = lock.lock() {
                *stopped = true;
                cvar.notify_all();
            }
        }
        if let Ok(mut slot) = self.watchdog_thread.lock() {
            if let Some(handle) = slot.take() {
                let _ = handle.join();
            }
        }
        if let Ok(mut bridge) = self.bridge.lock() {
            bridge.stop();
        }
    }
}

impl Drop for VirtualMicManager {
    fn drop(&mut self) {
        self.stop();
    }
}

// ============================================================================
// Low-level PipeWire & PulseAudio CLI helpers (locale-safe with LC_ALL=C)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioDevice {
    pub id: u32,
    pub name: String,
    pub sample_spec: String,
    pub state: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamInfo {
    pub target_device_id: u32,
}

fn cmd_c(program: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.env("LC_ALL", "C").env("LANG", "C");
    cmd
}

fn escape_pw_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn escape_pulse_prop(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn pactl(args: &[&str]) -> Result<String> {
    let output = cmd_c("pactl")
        .args(args)
        .output()
        .map_err(|e| NextVCError::VirtualMic(format!("Failed to run `pactl {}`: {e}", args.join(" "))))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(NextVCError::VirtualMic(format!(
            "`pactl {}` failed: {}",
            args.join(" "),
            stderr.trim()
        )));
    }

    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub fn list_sinks() -> Result<Vec<AudioDevice>> {
    Ok(parse_device_short(&pactl(&["list", "sinks", "short"])?))
}

pub fn list_sources() -> Result<Vec<AudioDevice>> {
    Ok(parse_device_short(&pactl(&["list", "sources", "short"])?))
}

pub fn find_sink(name: &str) -> Result<Option<AudioDevice>> {
    Ok(list_sinks()?.into_iter().find(|s| s.name == name))
}

pub fn find_source(name: &str) -> Result<Option<AudioDevice>> {
    Ok(list_sources()?.into_iter().find(|s| s.name == name))
}

pub fn get_default_sink() -> Result<Option<String>> {
    let name = pactl(&["get-default-sink"])?.trim().to_string();
    Ok((!name.is_empty()).then_some(name))
}

pub fn get_default_source() -> Result<Option<String>> {
    let name = pactl(&["get-default-source"])?.trim().to_string();
    Ok((!name.is_empty()).then_some(name))
}

pub fn set_default_sink(sink_name: &str) -> Result<()> {
    pactl(&["set-default-sink", sink_name]).map(|_| ())
}

pub fn set_default_source(source_name: &str) -> Result<()> {
    pactl(&["set-default-source", source_name]).map(|_| ())
}

/// Query the `Description:` field of a PulseAudio/PipeWire source by exact `Name:`.
pub fn get_source_description(source_name: &str) -> Result<Option<String>> {
    let text = pactl(&["list", "sources"])?;
    Ok(parse_source_description(&text, source_name))
}

fn parse_source_description(text: &str, target_name: &str) -> Option<String> {
    let mut in_target = false;
    let mut current_name: Option<String> = None;
    let mut current_desc: Option<String> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Source #") {
            if in_target && current_desc.is_some() {
                return current_desc;
            }
            in_target = false;
            current_name = None;
            current_desc = None;
        } else if let Some(rest) = trimmed.strip_prefix("Name:") {
            let name = rest.trim().to_string();
            in_target = name == target_name;
            current_name = Some(name);
            if in_target && current_desc.is_some() {
                return current_desc;
            }
        } else if let Some(rest) = trimmed.strip_prefix("Description:") {
            let desc = rest.trim().to_string();
            if in_target {
                return Some(desc);
            }
            if current_name.is_none() {
                current_desc = Some(desc);
            }
        }
    }

    if in_target {
        current_desc
    } else {
        None
    }
}

fn parse_device_short(text: &str) -> Vec<AudioDevice> {
    text.lines()
        .filter_map(|line| {
            let mut parts = line.split('\t').map(str::trim);
            let id = parts.next()?.parse::<u32>().ok()?;
            let name = parts.next()?.to_string();
            let _driver = parts.next()?;
            let sample_spec = parts.next()?.to_string();
            let state = parts.next().unwrap_or_default().to_string();
            Some(AudioDevice {
                id,
                name,
                sample_spec,
                state,
            })
        })
        .collect()
}

pub fn list_source_outputs() -> Result<Vec<StreamInfo>> {
    let text = pactl(&["list", "source-outputs", "short"])?;
    Ok(text
        .lines()
        .filter_map(|line| {
            let mut parts = line.split_whitespace();
            let _stream_id = parts.next()?.parse::<u32>().ok()?;
            let target_device_id = parts.next()?.parse::<u32>().ok()?;
            Some(StreamInfo { target_device_id })
        })
        .collect())
}

pub fn count_listeners_for_source(source_id: u32) -> usize {
    list_source_outputs()
        .map(|outputs| {
            outputs
                .into_iter()
                .filter(|s| s.target_device_id == source_id)
                .count()
        })
        .unwrap_or(0)
}

fn list_sink_inputs_verbose() -> Result<Vec<(u32, String)>> {
    let text = pactl(&["list", "sink-inputs"])?;
    let mut inputs = Vec::new();
    let mut current_id = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Sink Input #") {
            current_id = rest.trim().parse::<u32>().ok();
        } else if let Some(rest) = trimmed.strip_prefix("application.name = ") {
            if let Some(id) = current_id {
                inputs.push((id, rest.trim_matches('"').to_string()));
            }
        }
    }
    Ok(inputs)
}

pub fn list_pulse_modules() -> Result<Vec<(u32, String, String)>> {
    let text = pactl(&["list", "modules", "short"])?;
    let mut modules = Vec::new();
    for line in text.lines() {
        let mut parts = line.splitn(3, '\t');
        let head = parts.next().unwrap_or_default().trim();
        if let (Ok(id), Some(name)) = (head.parse::<u32>(), parts.next()) {
            let args = parts.next().unwrap_or_default().trim().to_string();
            modules.push((id, name.trim().to_string(), args));
        }
    }
    Ok(modules)
}

pub fn unload_pulse_module(module_id: u32) -> Result<()> {
    pactl(&["unload-module", &module_id.to_string()]).map(|_| ())
}

fn has_module_arg(args: &str, key: &str, value: &str) -> bool {
    if value.is_empty() {
        return false;
    }
    let needle = format!("{key}={value}");
    args.split_whitespace().any(|token| token == needle)
}

fn pw_nodes() -> Vec<(u32, String)> {
    match cmd_c("pw-cli").args(["ls", "Node"]).output() {
        Ok(out) => parse_pw_nodes(&String::from_utf8_lossy(&out.stdout)),
        Err(_) => Vec::new(),
    }
}

fn parse_pw_nodes(text: &str) -> Vec<(u32, String)> {
    let mut nodes = Vec::new();
    let mut current_id: Option<u32> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("id ") {
            current_id = rest
                .split(',')
                .next()
                .and_then(|id| id.trim().parse::<u32>().ok());
        } else if let Some(rest) = trimmed.strip_prefix("node.name = ") {
            if let Some(id) = current_id {
                nodes.push((id, rest.trim().trim_matches('"').to_string()));
            }
        }
    }
    nodes
}

pub fn pw_node_exists(name: &str) -> bool {
    !name.is_empty() && pw_nodes().iter().any(|(_, node_name)| node_name == name)
}

pub fn cleanup_pipewire_nodes(sink_name: &str, mic_name: &str) -> usize {
    let mut destroyed = 0;
    for (id, name) in pw_nodes() {
        if name == sink_name || name == mic_name {
            let _ = cmd_c("pw-cli")
                .args(["destroy", &id.to_string()])
                .output();
            destroyed += 1;
        }
    }
    destroyed
}

fn link_ports(out_port: &str, in_port: &str) -> std::result::Result<(), String> {
    let output = cmd_c("pw-link")
        .args([out_port, in_port])
        .output()
        .map_err(|e| format!("Failed to run pw-link: {e}"))?;

    if output.status.success() || ports_are_linked(out_port, in_port) {
        return Ok(());
    }

    let detail = String::from_utf8_lossy(&output.stderr);
    Err(format!("{out_port} -> {in_port} failed: {}", detail.trim()))
}

fn unlink_ports(out_port: &str, in_port: &str) -> std::result::Result<(), String> {
    let _ = cmd_c("pw-link").args(["-d", out_port, in_port]).output();
    Ok(())
}

fn parse_links(text: &str) -> Vec<(String, String)> {
    let mut links = Vec::new();
    let mut current = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if line.starts_with(char::is_whitespace) {
            let target = trimmed.split_whitespace().last().unwrap_or_default();
            if !target.is_empty() && !current.is_empty() {
                links.push((current.clone(), target.to_string()));
            }
        } else {
            current = trimmed.to_string();
        }
    }
    links
}

pub fn ports_are_linked(out_port: &str, in_port: &str) -> bool {
    match cmd_c("pw-link").arg("-l").output() {
        Ok(out) => parse_links(&String::from_utf8_lossy(&out.stdout))
            .iter()
            .any(|(a, b)| (a == out_port && b == in_port) || (a == in_port && b == out_port)),
        Err(_) => false,
    }
}

fn find_matching_output_ports(patterns: &[&str]) -> Vec<String> {
    let Ok(out) = cmd_c("pw-link").arg("-o").output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .map(str::trim)
        .filter(|line| {
            line.contains("output_") && patterns.iter().any(|pat| line.contains(pat))
        })
        .map(String::from)
        .collect()
}

fn get_connected_input_ports_for(out_ports: &[String]) -> Vec<String> {
    let Ok(out) = cmd_c("pw-link").arg("-l").output() else {
        return Vec::new();
    };
    let links = parse_links(&String::from_utf8_lossy(&out.stdout));
    let mut targets = Vec::new();

    for out_p in out_ports {
        for (src, dst) in &links {
            if src == out_p && !targets.contains(dst) {
                targets.push(dst.clone());
            }
        }
    }
    targets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_defaults_are_valid() {
        let cfg = VirtualMicConfig::default();
        assert_eq!(cfg.sink_name, DEFAULT_SINK_NAME);
        assert_eq!(cfg.mic_name, DEFAULT_MIC_NAME);
        assert_eq!(cfg.mic_desc, DEFAULT_MIC_DESC);
        assert_eq!(cfg.channels, 2);
        assert_eq!(cfg.sample_rate, 48_000);
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn invalid_names_are_rejected() {
        assert!(!VirtualMicConfig::is_valid_name(""));
        assert!(!VirtualMicConfig::is_valid_name("NextVC Mic"));
        assert!(!VirtualMicConfig::is_valid_name("bad/name"));
        assert!(VirtualMicConfig::is_valid_name("NextVCVirtualMic"));
        assert!(VirtualMicConfig::is_valid_name("nextvc_mic-1.0"));
    }

    #[test]
    fn parse_pw_nodes_extracts_ids_and_names() {
        let sample = "\
id 42, type PipeWire:Interface:Node/3
    node.name = \"NextVCVirtualSink\"
    media.class = \"Audio/Sink\"
id 43, type PipeWire:Interface:Node/3
    node.name = \"NextVCVirtualMic\"
    media.class = \"Audio/Source/Virtual\"
";
        let nodes = parse_pw_nodes(sample);
        assert_eq!(
            nodes,
            vec![
                (42, "NextVCVirtualSink".to_string()),
                (43, "NextVCVirtualMic".to_string()),
            ]
        );
    }

    #[test]
    fn parse_source_description_finds_matching_source() {
        let sample = "\
Source #51
\tState: SUSPENDED
\tName: NextVCVirtualSink.monitor
\tDescription: Monitor of NextVC Virtual Output
Source #52
\tState: IDLE
\tName: NextVCVirtualMic
\tDescription: NextVC Virtual Microphone
";
        assert_eq!(
            parse_source_description(sample, "NextVCVirtualMic").as_deref(),
            Some("NextVC Virtual Microphone")
        );
        assert_eq!(parse_source_description(sample, "NonExistent"), None);
    }

    #[test]
    fn parse_links_parses_pw_link_output() {
        let sample = "\
NextVCVirtualSink:monitor_FL
  |-> NextVCVirtualMic:input_FL
NextVCVirtualSink:monitor_FR
  |-> NextVCVirtualMic:input_FR
";
        let links = parse_links(sample);
        assert_eq!(
            links,
            vec![
                (
                    "NextVCVirtualSink:monitor_FL".to_string(),
                    "NextVCVirtualMic:input_FL".to_string()
                ),
                (
                    "NextVCVirtualSink:monitor_FR".to_string(),
                    "NextVCVirtualMic:input_FR".to_string()
                ),
            ]
        );
    }
}
