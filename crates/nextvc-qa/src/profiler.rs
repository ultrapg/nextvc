//! Linux /proc/<pid>/status & /proc/<pid>/stat resource profiler.
//! Measures VmRSS, VmHWM, CPU%, and memory growth (leak detection).

use serde::{Deserialize, Serialize};
use std::fs;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcSample {
    pub elapsed_secs: f32,
    pub rss_mb: f32,
    pub hwm_mb: f32,
    pub cpu_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceProfile {
    pub pid: u32,
    pub duration_secs: f32,
    pub initial_rss_mb: f32,
    pub final_rss_mb: f32,
    pub peak_rss_mb: f32,
    pub hwm_mb: f32,
    pub rss_growth_mb: f32,
    pub mean_cpu_pct: f32,
    pub max_cpu_pct: f32,
    pub samples: Vec<ProcSample>,
}

/// Read (VmRSS_MB, VmHWM_MB) from /proc/<pid>/status.
pub fn read_proc_memory_mb(pid: u32) -> Result<(f32, f32), String> {
    let text = fs::read_to_string(format!("/proc/{pid}/status"))
        .map_err(|e| format!("read /proc/{pid}/status: {e}"))?;
    let mut rss_kb = 0.0f32;
    let mut hwm_kb = 0.0f32;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                rss_kb = tok.parse().unwrap_or(0.0);
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(tok) = rest.split_whitespace().next() {
                hwm_kb = tok.parse().unwrap_or(0.0);
            }
        }
    }
    Ok((rss_kb / 1024.0, hwm_kb / 1024.0))
}

/// Read total process CPU ticks (utime + stime) from /proc/<pid>/stat.
pub fn read_proc_cpu_ticks(pid: u32) -> Result<u64, String> {
    let text = fs::read_to_string(format!("/proc/{pid}/stat"))
        .map_err(|e| format!("read /proc/{pid}/stat: {e}"))?;
    // Fields after the last ')' start at field 3 (state)
    let after_comm = text
        .rfind(')')
        .and_then(|idx| text.get(idx + 2..))
        .ok_or_else(|| "malformed /proc/pid/stat".to_string())?;
    let fields: Vec<&str> = after_comm.split_whitespace().collect();
    // utime is field 14 (index 11 after ')'), stime is field 15 (index 12 after ')')
    if fields.len() < 13 {
        return Err("too few fields in /proc/pid/stat".into());
    }
    let utime: u64 = fields[11].parse().unwrap_or(0);
    let stime: u64 = fields[12].parse().unwrap_or(0);
    Ok(utime + stime)
}

/// Sample a running Linux process for `duration_secs` at `interval_ms` intervals.
pub fn profile_process(pid: u32, duration_secs: f32, interval_ms: u64) -> Result<ResourceProfile, String> {
    let clk_tck = 100.0f64; // Linux standard USER_HZ = 100
    let start = Instant::now();
    let mut prev_ticks = read_proc_cpu_ticks(pid)?;
    let mut prev_time = start;

    let (init_rss, mut max_hwm) = read_proc_memory_mb(pid)?;
    let mut samples = Vec::new();
    let mut peak_rss = init_rss;
    let mut final_rss = init_rss;
    let mut cpu_sum = 0.0f32;
    let mut max_cpu = 0.0f32;

    while start.elapsed().as_secs_f32() < duration_secs {
        thread::sleep(Duration::from_millis(interval_ms));
        let now = Instant::now();
        let (rss, hwm) = match read_proc_memory_mb(pid) {
            Ok(v) => v,
            Err(_) => break, // Process exited
        };
        let ticks = match read_proc_cpu_ticks(pid) {
            Ok(t) => t,
            Err(_) => break,
        };
        let dt = now.duration_since(prev_time).as_secs_f64().max(1e-6);
        let d_ticks = ticks.saturating_sub(prev_ticks) as f64;
        let cpu_pct = ((d_ticks / clk_tck) / dt * 100.0) as f32;

        prev_ticks = ticks;
        prev_time = now;

        if rss > peak_rss {
            peak_rss = rss;
        }
        if hwm > max_hwm {
            max_hwm = hwm;
        }
        if cpu_pct > max_cpu {
            max_cpu = cpu_pct;
        }
        final_rss = rss;
        cpu_sum += cpu_pct;

        samples.push(ProcSample {
            elapsed_secs: start.elapsed().as_secs_f32(),
            rss_mb: rss,
            hwm_mb: hwm,
            cpu_pct,
        });
    }

    let mean_cpu_pct = if samples.is_empty() {
        0.0
    } else {
        cpu_sum / samples.len() as f32
    };

    Ok(ResourceProfile {
        pid,
        duration_secs: start.elapsed().as_secs_f32(),
        initial_rss_mb: init_rss,
        final_rss_mb: final_rss,
        peak_rss_mb: peak_rss,
        hwm_mb: max_hwm,
        rss_growth_mb: final_rss - init_rss,
        mean_cpu_pct,
        max_cpu_pct: max_cpu,
        samples,
    })
}
