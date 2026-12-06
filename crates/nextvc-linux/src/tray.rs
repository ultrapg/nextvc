use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Mutex;

use ksni::blocking::{Handle as KsniHandle, TrayMethods};
use nextvc_core::UiCommand;

const TRAY_ICON_SIZE: u32 = 32;

/// Detect at runtime whether the user's Linux desktop session has an active
/// StatusNotifierWatcher with at least one registered StatusNotifierHost (system tray).
///
/// Works natively across KDE Plasma, GNOME (with AppIndicator extension), Sway/Waybar,
/// Hyprland/Waybar, XFCE, Cinnamon, MATE, etc. on both Wayland and X11.
///
/// Returns `false` when:
/// - `NEXTVC_DISABLE_TRAY=1` (or `true`) is set in the environment,
/// - no DBus session bus is available,
/// - no `StatusNotifierWatcher` service exists, or
/// - `IsStatusNotifierHostRegistered` is `false` (e.g. vanilla GNOME without AppIndicator).
pub fn detect_tray_available() -> bool {
    if let Ok(val) = std::env::var("NEXTVC_DISABLE_TRAY") {
        let v = val.trim().to_ascii_lowercase();
        if v == "1" || v == "true" || v == "yes" {
            return false;
        }
    }

    let Ok(conn) = zbus::blocking::Connection::session() else {
        return false;
    };

    check_watcher_host_registered(
        &conn,
        "org.kde.StatusNotifierWatcher",
        "/StatusNotifierWatcher",
        "org.kde.StatusNotifierWatcher",
    ) || check_watcher_host_registered(
        &conn,
        "org.freedesktop.StatusNotifierWatcher",
        "/StatusNotifierWatcher",
        "org.freedesktop.StatusNotifierWatcher",
    )
}

fn check_watcher_host_registered(
    conn: &zbus::blocking::Connection,
    bus_name: &str,
    object_path: &str,
    interface: &str,
) -> bool {
    let Ok(proxy) = zbus::blocking::Proxy::new(conn, bus_name, object_path, interface) else {
        return false;
    };
    proxy
        .get_property::<bool>("IsStatusNotifierHostRegistered")
        .unwrap_or(false)
}

/// Render a crisp procedural NextVC wave-crest tray icon in RGBA8888 format.
///
/// - `active = true`: Deep slate circular badge with electric-cyan wave crest and emerald live dot.
/// - `active = false`: Muted slate circular badge with cool-gray wave crest (bypassed state).
pub fn render_tray_icon_rgba(active: bool, size: u32) -> Vec<u8> {
    let s = size as usize;
    let mut buf = vec![0u8; s * s * 4];
    let half = (size as f32) * 0.5;
    let radius = half - 1.0;

    let (bg_r, bg_g, bg_b) = if active {
        (15.0_f32, 23.0_f32, 42.0_f32) // #0F172A
    } else {
        (30.0_f32, 41.0_f32, 59.0_f32) // #1E293B
    };
    let (ring_r, ring_g, ring_b) = if active {
        (6.0_f32, 182.0_f32, 212.0_f32) // #06B6D4
    } else {
        (100.0_f32, 116.0_f32, 139.0_f32) // #64748B
    };
    let (wave_r, wave_g, wave_b) = if active {
        (56.0_f32, 224.0_f32, 255.0_f32) // #38E0FF
    } else {
        (148.0_f32, 163.0_f32, 184.0_f32) // #94A3B8
    };

    for y in 0..s {
        for x in 0..s {
            let fx = (x as f32) + 0.5;
            let fy = (y as f32) + 0.5;
            let dx = fx - half;
            let dy = fy - half;
            let dist = (dx * dx + dy * dy).sqrt();

            if dist > radius + 0.75 {
                continue;
            }

            // Anti-aliased circular disc alpha
            let disc_alpha = ((radius + 0.5 - dist).clamp(0.0, 1.0) * 255.0) as u8;

            // Subtle outer ring
            let ring_mix = (1.0 - (dist - (radius - 1.2)).abs() / 1.4).clamp(0.0, 1.0);
            let mut r = bg_r * (1.0 - ring_mix) + ring_r * ring_mix;
            let mut g = bg_g * (1.0 - ring_mix) + ring_g * ring_mix;
            let mut b = bg_b * (1.0 - ring_mix) + ring_b * ring_mix;

            // Stylized NextVC twin sine wave crest across the center of the badge
            let nx = dx / (radius * 0.82); // -1..1
            let ny = dy / (radius * 0.82); // -1..1
            if nx.abs() <= 1.05 {
                let env = (1.0 - (nx * 0.92).powi(2)).max(0.0);
                let phase = nx * std::f32::consts::PI * 1.65;
                let wave1_y = -0.42 * env * phase.sin();
                let wave2_y = 0.28 * env * (phase + 1.15).sin();

                let d1 = (ny - wave1_y).abs();
                let d2 = (ny - wave2_y).abs();

                let stroke1 = (1.0 - (d1 - 0.11).max(0.0) / 0.12).clamp(0.0, 1.0);
                let stroke2 = (1.0 - (d2 - 0.08).max(0.0) / 0.11).clamp(0.0, 1.0) * 0.55;
                let wave_mix = stroke1.max(stroke2);

                r = r * (1.0 - wave_mix) + wave_r * wave_mix;
                g = g * (1.0 - wave_mix) + wave_g * wave_mix;
                b = b * (1.0 - wave_mix) + wave_b * wave_mix;
            }

            // Live emerald status indicator dot in the upper-right quadrant when active
            if active {
                let dot_cx = half + radius * 0.52;
                let dot_cy = half - radius * 0.52;
                let dot_r = (size as f32) * 0.12;
                let d_dot = ((fx - dot_cx).powi(2) + (fy - dot_cy).powi(2)).sqrt();
                let dot_mix = (dot_r + 0.5 - d_dot).clamp(0.0, 1.0);
                if dot_mix > 0.0 {
                    r = r * (1.0 - dot_mix) + 16.0 * dot_mix;
                    g = g * (1.0 - dot_mix) + 185.0 * dot_mix;
                    b = b * (1.0 - dot_mix) + 129.0 * dot_mix;
                }
            }

            let idx = (y * s + x) * 4;
            buf[idx] = r.round().clamp(0.0, 255.0) as u8;
            buf[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
            buf[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
            buf[idx + 3] = disc_alpha;
        }
    }

    buf
}

/// Convert RGBA8888 pixels to network byte-order ARGB32 required by `StatusNotifierItem`.
pub fn rgba_to_argb32(rgba: &[u8]) -> Vec<u8> {
    let mut argb = Vec::with_capacity(rgba.len());
    for px in rgba.chunks_exact(4) {
        argb.push(px[3]); // A
        argb.push(px[0]); // R
        argb.push(px[1]); // G
        argb.push(px[2]); // B
    }
    argb
}

fn build_ksni_icon(active: bool) -> ksni::Icon {
    let rgba = render_tray_icon_rgba(active, TRAY_ICON_SIZE);
    ksni::Icon {
        width: TRAY_ICON_SIZE as i32,
        height: TRAY_ICON_SIZE as i32,
        data: rgba_to_argb32(&rgba),
    }
}

struct NextVCTray {
    cmd_tx: Sender<UiCommand>,
    conversion_enabled: bool,
    active_voice_name: Option<String>,
}

impl ksni::Tray for NextVCTray {
    fn id(&self) -> String {
        "nextvc".to_string()
    }

    fn category(&self) -> ksni::Category {
        ksni::Category::ApplicationStatus
    }

    fn status(&self) -> ksni::Status {
        if self.conversion_enabled {
            ksni::Status::Active
        } else {
            ksni::Status::Passive
        }
    }

    fn title(&self) -> String {
        "NextVC".to_string()
    }

    fn icon_pixmap(&self) -> Vec<ksni::Icon> {
        vec![build_ksni_icon(self.conversion_enabled)]
    }

    fn tool_tip(&self) -> ksni::ToolTip {
        let description = if self.conversion_enabled {
            match &self.active_voice_name {
                Some(voice) if !voice.is_empty() => format!("Voice Conversion Active — {voice}"),
                _ => "Voice Conversion Active".to_string(),
            }
        } else {
            "Voice Conversion Bypassed".to_string()
        };

        ksni::ToolTip {
            icon_name: String::new(),
            icon_pixmap: Vec::new(),
            title: "NextVC".to_string(),
            description,
        }
    }

    fn activate(&mut self, _x: i32, _y: i32) {
        let _ = self.cmd_tx.send(UiCommand::ShowWindow);
    }

    fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
        use ksni::menu::*;

        let toggle_label = if self.conversion_enabled {
            "Disable Voice Conversion"
        } else {
            "Enable Voice Conversion"
        };

        vec![
            StandardItem {
                label: "Open NextVC".to_string(),
                activate: Box::new(|this: &mut Self| {
                    let _ = this.cmd_tx.send(UiCommand::ShowWindow);
                }),
                ..Default::default()
            }
            .into(),
            StandardItem {
                label: toggle_label.to_string(),
                activate: Box::new(|this: &mut Self| {
                    let next = !this.conversion_enabled;
                    this.conversion_enabled = next;
                    let _ = this.cmd_tx.send(UiCommand::ToggleConversion(next));
                }),
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            StandardItem {
                label: "Exit NextVC".to_string(),
                activate: Box::new(|this: &mut Self| {
                    let _ = this.cmd_tx.send(UiCommand::QuitApp);
                }),
                ..Default::default()
            }
            .into(),
        ]
    }
}

/// High-level native Linux System Tray controller with graceful no-tray fallback
/// and runtime enable/disable toggling.
///
/// Always check [`SystemTray::is_tray_available`] before hiding the main window on close
/// so users on desktops without a system tray (or with system tray disabled) are never
/// stranded without a way to restore or exit NextVC.
pub struct SystemTray {
    cmd_tx: Sender<UiCommand>,
    handle: Option<KsniHandle<NextVCTray>>,
    tray_available: bool,
    conversion_enabled: AtomicBool,
    active_voice_name: Mutex<Option<String>>,
}

impl SystemTray {
    /// Create a [`SystemTray`] controller that either starts immediately (`enabled == true`)
    /// or remains dormant (`enabled == false`) until [`SystemTray::set_enabled`] is called.
    pub fn new(cmd_tx: Sender<UiCommand>, initial_conversion_enabled: bool, enabled: bool) -> Self {
        let mut tray = Self::disabled(cmd_tx, initial_conversion_enabled);
        if enabled {
            tray.set_enabled(true);
        }
        tray
    }

    /// Create a dormant [`SystemTray`] controller with no DBus icon registered.
    ///
    /// Use this when `AppPreferences::system_tray_enabled` is `false` (the default).
    pub fn disabled(cmd_tx: Sender<UiCommand>, initial_conversion_enabled: bool) -> Self {
        Self {
            cmd_tx,
            handle: None,
            tray_available: false,
            conversion_enabled: AtomicBool::new(initial_conversion_enabled),
            active_voice_name: Mutex::new(None),
        }
    }

    /// Initialize and register the native StatusNotifierItem tray immediately if a tray host
    /// is available on the session.
    ///
    /// Never fails or panics on headless or no-tray desktops; instead returns a handle with
    /// `is_tray_available() == false`.
    pub fn start(cmd_tx: Sender<UiCommand>, initial_conversion_enabled: bool) -> Self {
        Self::new(cmd_tx, initial_conversion_enabled, true)
    }

    /// Enable or disable the system tray icon at runtime.
    ///
    /// - When `enabled == true`: spawns the DBus StatusNotifierItem icon if a tray host is
    ///   available and not already running.
    /// - When `enabled == false`: unregisters and removes the tray icon immediately.
    ///
    /// Returns `true` if the tray icon is now active and registered.
    pub fn set_enabled(&mut self, enabled: bool) -> bool {
        if !enabled {
            self.shutdown();
            return false;
        }

        if self.is_tray_available() {
            return true;
        }

        if !detect_tray_available() {
            self.tray_available = false;
            return false;
        }

        let voice_name = self
            .active_voice_name
            .lock()
            .ok()
            .and_then(|g| g.clone());

        let tray = NextVCTray {
            cmd_tx: self.cmd_tx.clone(),
            conversion_enabled: self.conversion_enabled.load(Ordering::Acquire),
            active_voice_name: voice_name,
        };

        match tray.spawn() {
            Ok(handle) => {
                self.handle = Some(handle);
                self.tray_available = true;
                true
            }
            Err(_) => {
                self.handle = None;
                self.tray_available = false;
                false
            }
        }
    }

    /// Returns `true` if the system tray is currently enabled, registered, and backed by a
    /// functioning StatusNotifierHost.
    pub fn is_tray_available(&self) -> bool {
        self.tray_available && self.handle.is_some()
    }

    /// Returns `true` if the desktop session currently has a functioning StatusNotifierHost,
    /// regardless of whether the NextVC tray icon is currently enabled.
    pub fn is_host_available(&self) -> bool {
        detect_tray_available()
    }

    /// Update the live Voice Conversion state reflected by the tray icon, tooltip, and menu item.
    pub fn set_conversion_enabled(&self, enabled: bool) {
        self.conversion_enabled.store(enabled, Ordering::Release);
        if let Some(handle) = &self.handle {
            let _ = handle.update(|tray: &mut NextVCTray| {
                tray.conversion_enabled = enabled;
            });
        }
    }

    /// Update the active voice name shown in the tray tooltip.
    pub fn set_active_voice_name(&self, voice_name: Option<String>) {
        if let Ok(mut guard) = self.active_voice_name.lock() {
            *guard = voice_name.clone();
        }
        if let Some(handle) = &self.handle {
            let _ = handle.update(|tray: &mut NextVCTray| {
                tray.active_voice_name = voice_name;
            });
        }
    }

    /// Unregister the tray icon cleanly.
    pub fn shutdown(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.shutdown();
        }
        self.tray_available = false;
    }
}

impl Drop for SystemTray {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tray_icon_active_and_bypassed_are_valid_and_distinct() {
        let active_rgba = render_tray_icon_rgba(true, TRAY_ICON_SIZE);
        let bypassed_rgba = render_tray_icon_rgba(false, TRAY_ICON_SIZE);

        let expected_len = (TRAY_ICON_SIZE * TRAY_ICON_SIZE * 4) as usize;
        assert_eq!(active_rgba.len(), expected_len);
        assert_eq!(bypassed_rgba.len(), expected_len);
        assert_ne!(active_rgba, bypassed_rgba);

        // Center pixel should be opaque (inside circular badge)
        let center = ((TRAY_ICON_SIZE / 2) * TRAY_ICON_SIZE + (TRAY_ICON_SIZE / 2)) as usize * 4;
        assert_eq!(active_rgba[center + 3], 255);
        assert_eq!(bypassed_rgba[center + 3], 255);

        // Corner pixel (0,0) should be transparent
        assert_eq!(active_rgba[3], 0);
        assert_eq!(bypassed_rgba[3], 0);

        // ARGB32 conversion preserves length and reorders RGBA -> ARGB
        let argb = rgba_to_argb32(&[10, 20, 30, 255]);
        assert_eq!(argb, vec![255, 10, 20, 30]);
    }
}
