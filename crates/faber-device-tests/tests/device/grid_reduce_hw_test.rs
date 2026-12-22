#![cfg(feature = "private-tests")]
//! The whole-grid reduction on the real route (gpu-reset C4-8 U4): the
//! `corpus/device/c4-grid-reduce` package (`reduce via max` over a source with NaN
//! cells and a planted maximum, `reduce via sum` over whole numbers, and
//! `reduce via max` whose term calls a helper with an early return) runs on a
//! physical Metal device and prints exactly what the sequential oracle
//! (`faber run --device cpu`) prints, at four shapes. A second test pins the
//! sync count of one reduce call plus one host read. Both skip without a Metal
//! device. A third pair runs `corpus/device/c4-grid-reduce-fault`: a reduction
//! term helper that reads a captured table at an index taken from data prints
//! the sequential oracle's line when every read is in range, and ends the run
//! with `E_DEVICE_KERNEL_FAULT` naming the kernel and the lowest faulting
//! element when one is not.

use super::lane_copy_hw_test::{run_on_metal, try_run_on_metal_receipt};
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-grid-reduce")
}

/// `faber run --device cpu corpus/device/c4-grid-reduce -- <rows> <cols>`, the
/// sequential host fold, captured 2026-10-08 (the fifth line, the `mxh` helper
/// term, added with C4-8 U5).
#[test]
fn grid_reduce_package_matches_the_sequential_oracle_at_four_shapes() {
    for (args, want) in [
        (["1", "1"], ["1", "1", "9999.0", "0.0", "9.0"]),
        (["7", "5"], ["7", "5", "9999.0", "204.0", "9.0"]),
        (["130", "3"], ["130", "3", "9999.0", "2340.0", "9.0"]),
        (["600", "500"], ["600", "500", "9999.0", "1799995.0", "9.0"]),
    ] {
        let Some((stdout, _)) = run_on_metal(&acceptance_package(), &args) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        assert_eq!(stdout, want, "shape {args:?}");
    }
}

const ONE_REDUCE_ONE_READ: &str = r#"@ kernel
@ public
fn mx<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [4]> out) → void {
    out[0] ← reduce via max from src at [i, j] thread lane let v { return v } coalesce 0.0
}

@ cli "c4-grid-reduce-sync"
@ operand signed rows
@ operand signed cols
main args args {
    let signed rows ← args.rows
    let signed cols ← args.cols
    let size R ← rows
    let size C ← cols
    mut tensor<f32, [R, C]> src ← tf32[R, C] {}
    src[[rows - 1, cols - 1]] ← 5.0
    mut tensor<f32, [4]> out ← tf32[4] {}
    mx(src, mut out)
    print out[0]
}
"#;

/// One bounded reduce call is a single pass (`LastWorkgroup` combine) in ONE
/// command buffer, so one launch, one submit, and one wait with the host read.
/// The real Metal runtime is wrapped to record every launch.
#[test]
fn one_grid_reduce_and_one_host_read_are_one_launch_one_submit_one_wait() {
    let root = std::env::temp_dir().join(format!("faber-reduce-sync-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    let entry = root.join("src").join("main.fab");
    std::fs::write(&entry, ONE_REDUCE_ONE_READ).expect("write source");
    let Some((stdout, outcome)) = try_run_on_metal_receipt(&entry, &["7", "5"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let receipt = outcome.expect("a Metal session");
    assert_eq!(stdout, ["5.0"]);
    assert_eq!(receipt.command_submit_count, 1, "{receipt:?}");
    assert_eq!(receipt.blocking_wait_count, 1, "{receipt:?}");
    let launches = &receipt.launch_log_entries;
    // The entry is the compiler-owned neutral name `kir_k<function id>_reduce`,
    // with no separate `_combine` launch.
    assert_eq!(launches.len(), 1, "one launch: {launches:?}");
    let digits = launches[0]
        .strip_prefix("kir_k")
        .and_then(|rest| rest.strip_suffix("_reduce"))
        .unwrap_or("");
    assert!(
        !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()),
        "entry is kir_k<id>_reduce: {:?}",
        launches[0]
    );
    assert!(!launches[0].contains("_combine"), "{launches:?}");
}

fn fault_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-grid-reduce-fault")
}

/// `Ok(stdout)` or the rendered diagnostics of a failed run of the fault
/// package on the Metal route; `None` without a Metal device.
fn run_fault_package(shift: &str) -> Option<Result<Vec<String>, String>> {
    let run = run_package(request(&fault_package(), ClifTestTarget::Metal, &[shift]));
    if run.is_no_device() {
        return None;
    }
    Some(run.into_stdout_or_err())
}

/// Every table read is in range (`idx = 0, 1, 2` over a four-element table of
/// tens): the sum is the sequential oracle's `30.0`, the same line as
/// `faber run --device cpu`, captured 2026-10-28.
#[test]
fn a_term_helper_in_range_reads_match_the_sequential_oracle() {
    match run_fault_package("0") {
        None => eprintln!("no Metal device: skipped"),
        Some(outcome) => assert_eq!(outcome.expect("in-range run"), ["30.0"]),
    }
}

/// `idx = 2, 3, 4`: element 2 reads `table[4]`, which the term helper cannot
/// prove in range. The run ends with `E_DEVICE_KERNEL_FAULT` naming the
/// kernel and element 2, where the unguarded kernel completed silently.
#[test]
fn a_term_helper_out_of_range_read_ends_the_run_with_a_kernel_fault() {
    match run_fault_package("2") {
        None => eprintln!("no Metal device: skipped"),
        Some(outcome) => {
            let text = outcome.expect_err("the run must fault");
            assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
            assert!(text.contains("kernel `k"), "neutral kernel entry: {text}");
            assert!(text.contains("(lane 2)"), "lowest faulting element: {text}");
        }
    }
}

/// The extent matrix of the singleton-regression need: every extent below,
/// at and above one 256-lane workgroup and one 1024-partial grid, plus a
/// larger grid-stride case each side of the partials cap.
const MATRIX_EXTENTS: [u64; 10] = [1, 2, 31, 32, 33, 255, 256, 257, 1025, 4096];
/// `(label, extent, constant)` of the constant-filled grid-stride drives:
/// one element past the 1024-partial cap (262 144 elements fill exactly
/// 1024 workgroups of 256 lanes) and one well past it. Constant fills keep
/// max and sum exact in `f32` at any extent.
const MATRIX_STRIDE: [(&str, u64, f64); 3] = [
    ("stride1", 262_145, 1.0),
    ("stride25", 262_145, 2.5),
    ("stride400", 400_000, 1.0),
];

const MATRIX_KERNELS: &str = r#"@ kernel
@ public
fn thread_max<size N>(tensor<f32, [N]> t, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via max from t at [i] thread lane let v {
        return v
    } coalesce 0.0
}

@ kernel
@ public
fn thread_sum<size N>(tensor<f32, [N]> t, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via sum from t at [i] thread lane let v {
        return v
    }
}

@ kernel
@ public
fn scale2(tensor<f32, [1]> src, mut tensor<f32, [1]> out) → void {
    out[0] ← src[0] * 2.0
}
"#;

/// The ascending drive of one extent: max, sum, a repeated max over
/// unchanged inputs, a downstream device consumer of the result, then a
/// changed negative-only source whose maximum must stay negative.
const MATRIX_ASCENDING_DRIVE: &str = r#"fn drive<size N>(string label) → void {
    mut tensor<f32, [N]> t ← tf32[N] {}
    for range 0‥N let i {
        t[[i]] ← 1.0 + (i ↦ f32)
    }
    mut tensor<f32, [1]> out ← tf32[1] {}
    thread_max(t, mut out)
    print "max,§,§"(label, out[0])
    thread_sum(t, mut out)
    print "sum,§,§"(label, out[0])
    thread_max(t, mut out)
    print "max2,§,§"(label, out[0])
    mut tensor<f32, [1]> scaled ← tf32[1] {}
    scale2(out, mut scaled)
    print "down,§,§"(label, scaled[0])
    for range 0‥N let i {
        t[[i]] ← 0.0 - (2.0 + (i ↦ f32))
    }
    thread_max(t, mut out)
    print "negmax,§,§"(label, out[0])
    thread_sum(t, mut out)
    print "negsum,§,§"(label, out[0])
}
"#;

/// The static-generic program: every matrix extent is a compile-time size,
/// so the extent is a constant at kernel-definition time (the shape the
/// singleton defect lived in).
fn static_matrix_program() -> String {
    let mut drives = String::new();
    for extent in MATRIX_EXTENTS {
        drives.push_str(&format!("    drive<size {extent}>(\"n{extent}\")\n"));
    }
    drives.push_str("    drive_flat<size 262145>(\"stride1\", 1.0)\n");
    drives.push_str("    drive_flat<size 262145>(\"stride25\", 2.5)\n");
    drives.push_str("    drive_flat<size 400000>(\"stride400\", 1.0)\n");
    format!(
        "{MATRIX_KERNELS}{MATRIX_ASCENDING_DRIVE}\
         fn drive_flat<size N>(string label, f32 c) → void {{
    mut tensor<f32, [N]> t ← tf32[N] {{}}
    for range 0‥N let i {{
        t[[i]] ← c
    }}
    mut tensor<f32, [1]> out ← tf32[1] {{}}
    thread_max(t, mut out)
    print \"max,§,§\"(label, out[0])
    thread_sum(t, mut out)
    print \"sum,§,§\"(label, out[0])
    thread_max(t, mut out)
    print \"max2,§,§\"(label, out[0])
    mut tensor<f32, [1]> scaled ← tf32[1] {{}}
    scale2(out, mut scaled)
    print \"down,§,§\"(label, scaled[0])
}}

main {{
{drives}}}
"
    )
}

/// The runtime-extent program: one extent per run, from argv.
const RUNTIME_MATRIX_PROGRAM: &str = r#"@ kernel
@ public
fn thread_max<size N>(tensor<f32, [N]> t, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via max from t at [i] thread lane let v {
        return v
    } coalesce 0.0
}

@ kernel
@ public
fn thread_sum<size N>(tensor<f32, [N]> t, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via sum from t at [i] thread lane let v {
        return v
    }
}

@ kernel
@ public
fn scale2(tensor<f32, [1]> src, mut tensor<f32, [1]> out) → void {
    out[0] ← src[0] * 2.0
}

main args argv {
    let string arg ← argv.get(0) coalesce "1"
    let signed n ← arg ↦ signed ⊥ 1
    let size N ← n
    mut tensor<f32, [N]> t ← tf32[N] {}
    for range 0‥N let i {
        t[[i]] ← 1.0 + (i ↦ f32)
    }
    mut tensor<f32, [1]> out ← tf32[1] {}
    thread_max(t, mut out)
    print "max,§"(out[0])
    thread_sum(t, mut out)
    print "sum,§"(out[0])
    thread_max(t, mut out)
    print "max2,§"(out[0])
    mut tensor<f32, [1]> scaled ← tf32[1] {}
    scale2(out, mut scaled)
    print "down,§"(scaled[0])
    for range 0‥N let i {
        t[[i]] ← 0.0 - (2.0 + (i ↦ f32))
    }
    thread_max(t, mut out)
    print "negmax,§"(out[0])
    thread_sum(t, mut out)
    print "negsum,§"(out[0])
}
"#;

/// The singleton whole-source scan: `[1] -> [1]` is scalar-shaped too, so
/// the scan sits under the same ABI gate the fix closes.
const SINGLETON_SCAN: &str = r#"@ kernel
@ public
fn scan_one(tf32[1] xs) → tf32[1] {
    return scan via sum from xs at [i] order asc thread lane let v {
        return v
    }
}

main {
    mut tf32[1] xs ← tf32[1] {}
    xs[[0]] ← 7.0
    mut tf32[1] out ← scan_one(xs)
    print out[[0]]
}
"#;

/// Write `source` under a temp package and return its entry path.
fn package_source(name: &str, source: &str) -> PathBuf {
    let root =
        std::env::temp_dir().join(format!("faber-reduce-matrix-{name}-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    let entry = root.join("src").join("main.fab");
    std::fs::write(&entry, source).expect("write source");
    entry
}

/// Run `entry` on the named device route with `args`; `None` when the route
/// has no device to open.
fn run_on_route(name: &str, spelling: &str, entry: &Path, args: &[&str]) -> Option<Vec<String>> {
    let target = match spelling {
        "cpu" => ClifTestTarget::Cpu,
        "metal" => ClifTestTarget::Metal,
        other => panic!("unexpected route spelling {other}"),
    };
    let run = run_package(request(entry, target, args));
    if spelling == "metal" && run.is_no_device() {
        return None;
    }
    Some(
        run.into_stdout_or_err()
            .unwrap_or_else(|err| panic!("the {name} matrix failed on {spelling}: {err}")),
    )
}

/// The last comma-separated field of a line as `f32`; the values are exact
/// in `f32` by construction, so equality is exact.
fn line_value(line: &str) -> f32 {
    line.rsplit(',')
        .next()
        .unwrap_or_default()
        .parse()
        .expect("a float field")
}

/// Check the ascending drive's six lines against the independent oracle:
/// `max(i+1 for i in 0..n) = n`, `sum = n(n+1)/2`, the repeated max, twice
/// the max through the downstream kernel, the negative-only maximum `-2.0`
/// (the coalesce identity `0.0` must not win) and its sum.
fn check_ascending(lines: &[String], n: u64, context: &str) {
    let triangle = (n * (n + 1) / 2) as f64;
    let negsum = -((2 * n + n * (n - 1) / 2) as f64);
    let want = [
        ("max", n as f64),
        ("sum", triangle),
        ("max2", n as f64),
        ("down", 2.0 * n as f64),
        ("negmax", -2.0),
        ("negsum", negsum),
    ];
    assert_eq!(lines.len(), want.len(), "{context}: {lines:?}");
    for (line, (kind, value)) in lines.iter().zip(want) {
        assert!(
            line.starts_with(kind),
            "{context}: `{line}` should report `{kind}`"
        );
        assert_eq!(
            line_value(line),
            value as f32,
            "{context}: `{line}` against the oracle {value}"
        );
    }
}

/// Check the constant-filled drive's four lines: max, sum, repeated max and
/// the downstream consumer.
fn check_constant(lines: &[String], n: u64, c: f64, context: &str) {
    let want = [
        ("max", c),
        ("sum", c * n as f64),
        ("max2", c),
        ("down", 2.0 * c),
    ];
    assert_eq!(lines.len(), want.len(), "{context}: {lines:?}");
    for (line, (kind, value)) in lines.iter().zip(want) {
        assert!(
            line.starts_with(kind),
            "{context}: `{line}` should report `{kind}`"
        );
        assert_eq!(
            line_value(line),
            value as f32,
            "{context}: `{line}` against the oracle {value}"
        );
    }
}

fn check_static_matrix(lines: &[String], route: &str) {
    assert_eq!(
        lines.len(),
        MATRIX_EXTENTS.len() * 6 + MATRIX_STRIDE.len() * 4,
        "{route}: every drive prints"
    );
    for (index, extent) in MATRIX_EXTENTS.iter().enumerate() {
        let drive = &lines[index * 6..index * 6 + 6];
        check_ascending(drive, *extent, &format!("{route}: static n{extent}"));
    }
    for (offset, (label, extent, c)) in MATRIX_STRIDE.iter().enumerate() {
        let base = MATRIX_EXTENTS.len() * 6 + offset * 4;
        let drive = &lines[base..base + 4];
        assert!(drive[0].contains(label), "{route}: {drive:?}");
        check_constant(drive, *extent, *c, &format!("{route}: static {label}"));
    }
}

/// The static-generic extent matrix (the singleton defect's shape) on real
/// Metal: every extent answers the independent oracle, negative-only maxima
/// stay negative, a repeated call repeats, a changed source re-answers, and
/// a downstream kernel consumes the right result.
#[test]
fn static_generic_extent_matrix_matches_the_independent_oracle_on_metal() {
    let entry = package_source("static", &static_matrix_program());
    match run_on_route("static", "metal", &entry, &[]) {
        None => eprintln!("no Metal device: skipped"),
        Some(lines) => check_static_matrix(&lines, "metal"),
    }
}

/// The same admitted shapes through the runtime extent (argv) on real Metal.
#[test]
fn runtime_extent_matrix_matches_the_independent_oracle_on_metal() {
    let entry = package_source("runtime", RUNTIME_MATRIX_PROGRAM);
    for extent in MATRIX_EXTENTS {
        let Some(lines) = run_on_route("runtime", "metal", &entry, &[&extent.to_string()]) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        check_ascending(&lines, extent, &format!("metal: runtime n{extent}"));
    }
}

/// The same two matrices on the CPU device: the sequential lane route every
/// host carries.
#[test]
fn extent_matrix_matches_the_independent_oracle_on_cpu() {
    let static_entry = package_source("static", &static_matrix_program());
    let lines = run_on_route("static", "cpu", &static_entry, &[])
        .expect("the CPU device is always present");
    check_static_matrix(&lines, "cpu");
    let runtime_entry = package_source("runtime", RUNTIME_MATRIX_PROGRAM);
    for extent in MATRIX_EXTENTS {
        let lines = run_on_route("runtime", "cpu", &runtime_entry, &[&extent.to_string()])
            .expect("the CPU device is always present");
        check_ascending(&lines, extent, &format!("cpu: runtime n{extent}"));
    }
}

/// A `[1] -> [1]` whole-source scan is scalar-shaped under the same ABI gate;
/// its sole input comes back.
#[test]
fn singleton_scan_matches_its_sole_input_on_metal() {
    let entry = package_source("scan", SINGLETON_SCAN);
    match run_on_route("scan", "metal", &entry, &[]) {
        None => eprintln!("no Metal device: skipped"),
        Some(lines) => assert_eq!(lines, ["7.0"]),
    }
}

/// A reduction over a rank-2 run-time grid whose term or grouped key indexes a
/// second tensor of the same shape. The helper linearizes `codes[[i, j]]` with
/// the grid's trailing extent, so the kernel signature must bind the captured
/// tensor's run-time extents (found 2026-11-12: Metal refused this shape with
/// "lane kernel extent has no resource", while rank 1 and literal extents ran).
const CAPTURED_GRID_PROGRAM: &str = r#"kernel coded(f32 v, u8 c) → f32 {
    if c ≢ 2 then return 0.0
    return v
}

@ kernel
@ public
fn fill<size H, size W>(mut tensor<f32, [H, W]> x) → void {
    for from x at [i, j] thread lane let old {
        x[[i, j]] ← ((i * W + j) ↦ f32) + 0.5
    }
}

@ kernel
@ public
fn body_read<size H, size W>(tensor<f32, [H, W]> x, tensor<u8, [H, W]> codes, mut tensor<f32, [1]> out) → void {
    out[0] ← reduce via sum from x at [i, j] thread lane let v {
        return coded(v, codes[[i, j]])
    }
}

@ kernel
@ public
fn grouped<size H, size W>(tensor<f32, [H, W]> x, tensor<u8, [H, W]> codes, mut tensor<f32, [5]> out) → void {
    out ⇇ reduce via sum from x at [i, j] per [codes[[i, j]]]
}

main args argv {
    let signed h ← (argv.get(0) coalesce "1") ↦ signed ⊥ 1
    let signed w ← (argv.get(1) coalesce "1") ↦ signed ⊥ 1
    let size H ← h
    let size W ← w
    mut tensor<f32, [H, W]> x ← tf32[H, W] {}
    mut tensor<u8, [H, W]> codes ← tensor<u8, [H, W]> {}
    for range 0‥h let i {
        for range 0‥w let j {
            codes[[i, j]] ← ((i * 3 + j) % 5) ↦ u8
        }
    }
    mut tensor<f32, [1]> one ← tf32[1] {}
    mut tensor<f32, [5]> buckets ← tf32[5] {}
    fill(mut x)
    body_read(x, codes, mut one)
    grouped(x, codes, mut buckets)
    print "body,§"(one[0])
    for range 0‥5 let k {
        print "bucket§,§"(k, buckets[[k]])
    }
}
"#;

/// Shapes below, at and past one 256-lane workgroup, with rows and columns
/// unequal so a transposed linearization cannot pass.
const CAPTURED_GRID_SHAPES: [(u64, u64); 4] = [(1, 1), (3, 4), (7, 5), (40, 33)];

/// The independent oracle: cell `(i, j)` holds `i * w + j + 0.5` and carries
/// code `(3 i + j) mod 5`; the body sums code-2 cells, bucket `k` sums code
/// `k`. Every value is a multiple of one half below 2^23, so `f32` is exact.
fn check_captured_grid(lines: &[String], h: u64, w: u64, context: &str) {
    let mut buckets = [0.0_f64; 5];
    for i in 0..h {
        for j in 0..w {
            buckets[((3 * i + j) % 5) as usize] += (i * w + j) as f64 + 0.5;
        }
    }
    assert_eq!(lines.len(), 6, "{context}: {lines:?}");
    assert!(lines[0].starts_with("body,"), "{context}: {lines:?}");
    assert_eq!(
        line_value(&lines[0]),
        buckets[2] as f32,
        "{context}: body read"
    );
    for (k, want) in buckets.iter().enumerate() {
        let line = &lines[k + 1];
        assert!(
            line.starts_with(&format!("bucket{k},")),
            "{context}: {line}"
        );
        assert_eq!(
            line_value(line),
            *want as f32,
            "{context}: `{line}` bucket {k}"
        );
    }
}

#[test]
fn rank_two_runtime_reductions_read_captured_tensors_on_metal() {
    let entry = package_source("captured", CAPTURED_GRID_PROGRAM);
    for (h, w) in CAPTURED_GRID_SHAPES {
        let args = [h.to_string(), w.to_string()];
        let Some(lines) = run_on_route("captured", "metal", &entry, &[&args[0], &args[1]]) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        check_captured_grid(&lines, h, w, &format!("metal: {h} x {w}"));
    }
}

#[test]
fn rank_two_runtime_reductions_read_captured_tensors_on_cpu() {
    let entry = package_source("captured", CAPTURED_GRID_PROGRAM);
    for (h, w) in CAPTURED_GRID_SHAPES {
        let args = [h.to_string(), w.to_string()];
        let lines = run_on_route("captured", "cpu", &entry, &[&args[0], &args[1]])
            .expect("the CPU device is always present");
        check_captured_grid(&lines, h, w, &format!("cpu: {h} x {w}"));
    }
}

/// A `d64` grid sum over whole-grid data: 1,025 elements of 89,000,000.5
/// (91,225,000,512.5 in range), then `[MAX, 1, -MAX]` mantissas, which leave
/// the `i64` range part way through and cancel to one mantissa unit.
const D64_GRID_SUM_PROGRAM: &str = r#"@ kernel
@ public
fn dsum<size N>(tensor<d64, [N]> src, mut tensor<d64, [1]> out) → void {
    out[0] ← reduce via sum from src at [i] thread lane let v {
        return v
    }
}

main {
    mut tensor<d64, [1025]> big ← tensor<d64, [1025]> {}
    for range 0 ‥ 1025 let i {
        big[[i]] ← 89000000.5
    }
    mut tensor<d64, [1]> out ← tensor<d64, [1]> {}
    dsum(big, mut out)
    print out[0]
    mut tensor<d64, [3]> cancel ← tensor<d64, [3]> {}
    cancel[[0]] ← 92233720368.54775807
    cancel[[1]] ← 0.00000001
    cancel[[2]] ← -92233720368.54775807
    dsum(cancel, mut out)
    print out[0]
}
"#;

/// Two mantissas whose exact total, `i64::MAX + 1`, does not fit the `d64`
/// cell: the lane-0 epilogue faults instead of storing.
const D64_GRID_SUM_OVERFLOW: &str = r#"@ kernel
@ public
fn dsum<size N>(tensor<d64, [N]> src, mut tensor<d64, [1]> out) → void {
    out[0] ← reduce via sum from src at [i] thread lane let v {
        return v
    }
}

main {
    mut tensor<d64, [2]> over ← tensor<d64, [2]> {}
    over[[0]] ← 92233720368.54775807
    over[[1]] ← 0.00000001
    mut tensor<d64, [1]> out ← tensor<d64, [1]> {}
    dsum(over, mut out)
    print out[0]
}
"#;

/// The rendered diagnostics of a failed run of `entry` on the Metal route;
/// `None` without a Metal device.
fn run_d64_fault(name: &str, entry: &Path) -> Option<String> {
    let run = run_package(request(entry, ClifTestTarget::Metal, &[]));
    if run.is_no_device() {
        return None;
    }
    match run.into_stdout_or_err() {
        Ok(_) => Some(String::new()),
        Err(text) if text.contains("E_DEVICE_KERNEL_FAULT") => Some(text),
        Err(text) => panic!("{name} failed without a device fault: {text}"),
    }
}

/// The `d64` grid sum on real Metal is bit-identical to the host's
/// (`faber run`, captured 2026-11-22): the large in-range total, the exact
/// cancellation, and an overflow that ends the run with
/// `E_DEVICE_KERNEL_FAULT`. Skips the hardware half without a Metal device.
#[test]
fn d64_grid_sum_matches_the_host_bitwise_on_metal() {
    let entry = package_source("d64-grid-sum", D64_GRID_SUM_PROGRAM);
    let want = ["91225000512.5", "0.00000001"];
    let host =
        run_on_route("d64-grid-sum", "cpu", &entry, &[]).expect("the CPU device is always present");
    assert_eq!(host, want, "the host fold");
    if faber_device_runtime::radix_device_metal::system_devices().is_empty() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let Some(lines) = run_on_route("d64-grid-sum", "metal", &entry, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(lines, want, "metal");
    let overflow = package_source("d64-grid-sum-overflow", D64_GRID_SUM_OVERFLOW);
    let text = run_d64_fault("d64-grid-sum-overflow", &overflow).expect("a Metal session");
    assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
}
