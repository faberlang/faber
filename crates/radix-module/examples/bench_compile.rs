//! Benchmark: measure full `radix_module::driver::compile` time vs program size.
//!
//! Generates canonical Faber programs in-memory (no process startup) and times
//! the whole pipeline (lex -> parse -> collect -> resolve -> lower -> typecheck
//! -> analysis -> codegen). Reports per-rep median timing and a
//! source-bytes/sec throughput estimate.
//!
//! Structured JSON output is written when `--output <PATH>` is specified.
//!
//! Run:  cargo run --release -p radix --example bench_compile -- [--output <PATH>] [REPS]
//!
//! Examples:
//!   cargo run --release -p radix --example bench_compile -- 10
//!   cargo run --release -p radix --example bench_compile -- --output /tmp/bench.json 10
//!   cargo run --release -p radix --example bench_compile -- --help

use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use serde::Serialize;
use std::fmt::Write as _;
use std::time::Instant;

// ---------------------------------------------------------------------------
// CLI argument parsing
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Args {
    /// Number of benchmark repetitions (default: 5).
    reps: u32,
    /// Optional path for structured JSON output.
    output: Option<String>,
    /// Run a quick smoke test (single workload, few reps) and exit.
    smoke: bool,
}

fn parse_args() -> Args {
    let mut reps: Option<u32> = None;
    let mut output = None;
    let mut smoke = false;
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--output" | "-o" => {
                output = args.next();
                if output.is_none() {
                    eprintln!("error: --output requires a path argument");
                    std::process::exit(1);
                }
            }
            "--smoke" => {
                smoke = true;
            }
            "--help" | "-h" => {
                eprintln!("Usage: bench_compile [OPTIONS] [REPS]");
                eprintln!();
                eprintln!("Options:");
                eprintln!("  --output, -o <PATH>  Write structured JSON output to PATH");
                eprintln!("  --smoke              Quick smoke test (single workload, 2 reps)");
                eprintln!("  --help, -h           Print this help and exit");
                eprintln!();
                eprintln!("Arguments:");
                eprintln!("  REPS  Number of benchmark repetitions (default: 5)");
                std::process::exit(0);
            }
            other => {
                if reps.is_some() {
                    eprintln!("error: unexpected argument '{other}'");
                    std::process::exit(1);
                }
                reps = Some(other.parse().unwrap_or_else(|e| {
                    eprintln!("error: expected integer reps, got '{other}': {e}");
                    std::process::exit(1);
                }));
            }
        }
    }

    let reps = reps.unwrap_or(5);
    if reps == 0 {
        eprintln!("error: repetitions must be greater than zero");
        std::process::exit(1);
    }

    Args { reps, output, smoke }
}

// ---------------------------------------------------------------------------
// Metadata collection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct Metadata {
    timestamp: String,
    os: String,
    cpu: String,
    rust_version: String,
    build_profile: String,
    commit_hash: String,
    /// Full benchmark command (reconstructed).
    command: String,
    /// Number of repetitions used.
    reps: u32,
}

/// Run a shell command and return trimmed stdout, or "unknown" on failure.
fn cmd_output(program: &str, args: &[&str]) -> String {
    std::process::Command::new(program)
        .args(args)
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                String::from_utf8(o.stdout).ok()
            } else {
                None
            }
        })
        .map_or_else(|| "unknown".to_string(), |s| s.trim().to_string())
}

fn collect_metadata(reps: u32, output_path: Option<&str>) -> Metadata {
    let timestamp = cmd_output("date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"]);

    let cpu = if cfg!(target_os = "macos") {
        cmd_output("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else if cfg!(target_os = "linux") {
        // Parse /proc/cpuinfo for "model name"
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(|s| s.trim().to_string())
            })
            .unwrap_or_else(|| "unknown".to_string())
    } else {
        "unknown".to_string()
    };

    let rust_version = cmd_output("rustc", &["--version"]);
    let commit_hash = cmd_output("git", &["rev-parse", "HEAD"]);

    let build_profile = if cfg!(debug_assertions) { "debug" } else { "release" }.to_string();

    let command = {
        let mut c = String::from("cargo run --release -p radix --example bench_compile");
        if let Some(p) = output_path {
            write!(&mut c, " -- --output {p}").expect("writing command metadata to String cannot fail");
        }
        write!(&mut c, " {reps}").expect("writing command metadata to String cannot fail");
        c
    };

    Metadata {
        timestamp,
        os: std::env::consts::OS.to_string(),
        cpu,
        rust_version,
        build_profile,
        commit_hash,
        command,
        reps,
    }
}

// ---------------------------------------------------------------------------
// Structured output types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct BenchResult {
    label: String,
    phase: String,
    funcs: u32,
    stmts: u32,
    lines: usize,
    bytes: usize,
    median_ms: f64,
    p10_ms: f64,
    p90_ms: f64,
    throughput_mbs: f64,
    ok: bool,
}

#[derive(Debug, Clone, Serialize)]
struct BenchOutput {
    /// Schema version string for forward compatibility.
    format_version: String,
    metadata: Metadata,
    results: Vec<BenchResult>,
}

// ---------------------------------------------------------------------------
// Program generation
// ---------------------------------------------------------------------------

/// Build a canonical Faber program with `funcs` functions and `stmts`
/// statements per function body. Functions form a linear call chain so resolve
/// and typecheck have real cross-references to chase, not just dead leaves.
fn make_program(funcs: u32, stmts: u32) -> String {
    let mut s = String::new();
    s.push_str("# bench-generated canonical Faber\n\n");

    // One genus per ~8 functions to give collect/resolve non-trivial type work.
    let genera = (funcs / 8).max(1);
    for g in 0..genera {
        writeln!(&mut s, "genus Box{g} {{\n    varia signatus v = 0\n}}\n")
            .expect("writing generated source to String cannot fail");
    }

    // f0 is the leaf; each later fn calls the previous one -> call chain.
    for i in 0..funcs {
        writeln!(&mut s, "functio f{i}(signatus x) → signatus {{")
            .expect("writing generated source to String cannot fail");
        s.push_str("    varia _ acc ← x\n");
        for _ in 0..stmts {
            s.push_str("    acc ← acc + 1\n");
        }
        if i == 0 {
            s.push_str("    redde acc\n");
        } else {
            writeln!(&mut s, "    redde f{}(acc)", i - 1).expect("writing generated source to String cannot fail");
        }
        s.push_str("}\n\n");
    }

    s.push_str("incipit {\n");
    writeln!(&mut s, "    sit _ r ← f{}(1)", funcs.saturating_sub(1))
        .expect("writing generated source to String cannot fail");
    s.push_str("    nota r\n");
    s.push_str("}\n");
    s
}

// ---------------------------------------------------------------------------
// Benchmark helpers
// ---------------------------------------------------------------------------

/// Run a single full-compile benchmark workload, return measured timing data.
fn bench(label: &str, funcs: u32, stmts: u32, reps: u32) -> BenchResult {
    let source = make_program(funcs, stmts);
    let bytes = source.len();
    let lines = source.matches('\n').count();

    let session = Session::new(Config::default().with_latin_locale());

    // Warm + correctness: one untimed rep, assert it compiled cleanly.
    let probe = compile(&session, "bench.fab", &source, ModuleCompileRequest::default());
    let ok = probe.output.is_some() && probe.diagnostics.iter().all(|d| !d.is_error());
    if !ok {
        eprintln!(
            "[!] {:>28} funcs={:>5} stmts={} did NOT compile cleanly (output={}, diags={}); timings still reported but treat as suspect",
            label,
            funcs,
            stmts,
            probe.output.is_some(),
            probe.diagnostics.len()
        );
    }

    let mut times = Vec::with_capacity(reps as usize);
    for _ in 0..reps {
        let t0 = Instant::now();
        let _ = compile(&session, "bench.fab", &source, ModuleCompileRequest::default());
        times.push(t0.elapsed().as_secs_f64() * 1_000.0); // ms
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "benchmark percentile index math is approximate by design"
    )]
    let p10 = times[(times.len() as f64 * 0.10) as usize];
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "benchmark percentile index math is approximate by design"
    )]
    let p90 = times[(times.len() as f64 * 0.90) as usize];

    #[expect(
        clippy::cast_precision_loss,
        reason = "benchmark throughput math is approximate by design"
    )]
    let throughput = (bytes as f64) / (med / 1_000.0); // bytes/sec

    println!(
        "{:>28} | funcs={:>5} stmts={:>3} | {:>6} lines {:>7} bytes | median {:>9.3} ms  (p10 {:>7.3}, p90 {:>7.3}) | {:>8.1} MB/s",
        label,
        funcs,
        stmts,
        lines,
        bytes,
        med,
        p10,
        p90,
        throughput / 1_048_576.0
    );

    BenchResult {
        label: label.to_string(),
        phase: "full_compile".to_string(),
        funcs,
        stmts,
        lines,
        bytes,
        median_ms: med,
        p10_ms: p10,
        p90_ms: p90,
        throughput_mbs: throughput / 1_048_576.0,
        ok,
    }
}

// ---------------------------------------------------------------------------
// Headline sweeps
// ---------------------------------------------------------------------------

fn run_headline_sweep(label: &str, reps: u32, funcs_list: &[u32]) -> Vec<BenchResult> {
    let mut results = Vec::new();
    for &n in funcs_list {
        results.push(bench(&format!("{label} funcs={n}@1stmt"), n, 1, reps));
    }
    results
}

fn run_body_weight_sweep(label: &str, reps: u32, stmts_list: &[u32]) -> Vec<BenchResult> {
    let mut results = Vec::new();
    for &s in stmts_list {
        results.push(bench(&format!("{label} funcs=100@{s}stmt"), 100, s, reps));
    }
    results
}

fn run_smoke(reps: u32) -> Vec<BenchResult> {
    // Quick smoke test: just a couple of workloads with minimal reps.
    vec![
        bench("smoke funcs=1@1stmt", 1, 1, reps),
        bench("smoke funcs=100@1stmt", 100, 1, reps),
    ]
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    let args = parse_args();

    // Collect metadata early so it reflects the actual run environment.
    let metadata = collect_metadata(args.reps, args.output.as_deref());

    println!(
        "radix full-compile bench  (reps={}, target=rust, in-process, no startup)\n",
        args.reps
    );

    // Print environment metadata for provenance even without --output.
    eprintln!(
        "Host: {} | CPU: {} | rustc: {} | commit: {} @ {}",
        metadata.os, metadata.cpu, metadata.rust_version, metadata.commit_hash, metadata.timestamp
    );
    println!(
        "{:>28} | {:^22} | {:^28} | {:^30} | {:^9}",
        "label", "shape", "source size", "timing", "throughput"
    );
    println!("{}", "-".repeat(155));

    let results = if args.smoke {
        run_smoke(args.reps.min(2))
    } else {
        let mut all = Vec::new();

        // Headline sweep: scale function count (1 stmt each).
        all.extend(run_headline_sweep(
            "func",
            args.reps,
            &[1u32, 10, 50, 100, 250, 500, 1_000, 2_000, 5_000],
        ));

        println!("{}", "-".repeat(155));

        // Body weight: fix funcs, scale statements per body.
        all.extend(run_body_weight_sweep("func", args.reps, &[1u32, 10, 50, 100, 250]));

        all
    };

    // Write structured JSON output if requested.
    if let Some(ref path) = args.output {
        let output = BenchOutput { format_version: "1".to_string(), metadata, results };
        let json = serde_json::to_string_pretty(&output).expect("serialize benchmark output");
        std::fs::write(path, &json).unwrap_or_else(|e| {
            eprintln!("error: failed to write output to '{path}': {e}");
            std::process::exit(1);
        });
        eprintln!("Wrote structured benchmark output to {path}");
    }
}
