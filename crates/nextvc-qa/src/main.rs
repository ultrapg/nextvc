//! CLI entrypoint for NextVC QA evaluation tool (`nextvc-qa`).

use nextvc_qa::{analyze_wav_file, compare_wav_files, fixtures, pitch, profiler};
use std::env;
use std::process;

fn print_usage() {
    eprintln!(
        "Usage:\n  nextvc-qa analyze <wav> [--hop <samples>]\n  nextvc-qa compare <ref.wav> <cand.wav>\n  nextvc-qa pitch-shift <in.wav> <out.wav>\n  nextvc-qa generate-fixtures <dir>\n  nextvc-qa profile <pid> <duration_secs> [--interval-ms <ms>]"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(2);
    }

    match args[1].as_str() {
        "analyze" => {
            if args.len() < 3 {
                print_usage();
                process::exit(2);
            }
            let path = &args[2];
            let mut hop = 160usize;
            if let Some(pos) = args.iter().position(|a| a == "--hop") {
                if let Some(v) = args.get(pos + 1) {
                    hop = v.parse().unwrap_or(160);
                }
            }
            match analyze_wav_file(path, hop) {
                Ok(rep) => println!("{}", serde_json::to_string_pretty(&rep).unwrap()),
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        "compare" => {
            if args.len() < 4 {
                print_usage();
                process::exit(2);
            }
            match compare_wav_files(&args[2], &args[3]) {
                Ok(rep) => println!("{}", serde_json::to_string_pretty(&rep).unwrap()),
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        "pitch-shift" => {
            if args.len() < 4 {
                print_usage();
                process::exit(2);
            }
            let a = analyze_wav_file(&args[2], 160).unwrap_or_else(|e| {
                eprintln!("Error reading {}: {e}", args[2]);
                process::exit(1);
            });
            let b = analyze_wav_file(&args[3], 160).unwrap_or_else(|e| {
                eprintln!("Error reading {}: {e}", args[3]);
                process::exit(1);
            });
            let shift = pitch::semitone_shift(a.pitch.median_f0_hz, b.pitch.median_f0_hz);
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "input_median_f0_hz": a.pitch.median_f0_hz,
                    "output_median_f0_hz": b.pitch.median_f0_hz,
                    "semitone_shift": shift,
                    "input_octave_jump_rate": a.pitch.octave_jump_rate,
                    "output_octave_jump_rate": b.pitch.octave_jump_rate,
                }))
                .unwrap()
            );
        }
        "generate-fixtures" => {
            if args.len() < 3 {
                print_usage();
                process::exit(2);
            }
            match fixtures::generate_edge_case_fixtures(&args[2]) {
                Ok(files) => {
                    for f in files {
                        println!("generated: {f}");
                    }
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        "profile" => {
            if args.len() < 4 {
                print_usage();
                process::exit(2);
            }
            let pid: u32 = args[2].parse().expect("valid pid");
            let dur: f32 = args[3].parse().expect("valid duration_secs");
            let mut interval_ms = 250u64;
            if let Some(pos) = args.iter().position(|a| a == "--interval-ms") {
                if let Some(v) = args.get(pos + 1) {
                    interval_ms = v.parse().unwrap_or(250);
                }
            }
            match profiler::profile_process(pid, dur, interval_ms) {
                Ok(prof) => println!("{}", serde_json::to_string_pretty(&prof).unwrap()),
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        _ => {
            print_usage();
            process::exit(2);
        }
    }
}
