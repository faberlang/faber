//! gpu-reset Q03: fields of a record-element tensor read in place on CUDA.
//!
//! The CUDA twin of `record_field_hw_test` (Metal). A neutral record (an `f16`
//! scale, four signed bytes, a `u8` tag and a `u8` triple, 10 bytes) is
//! imported from bytes as `tensor<Block, [n]>`; three lane kernels read it
//! field by field, one through an ordinary decoder function the compiler
//! inlines. The program runs on the reference runner and on the physical CUDA
//! device and must print the same lines, at an aligned shape, a tail shape and
//! shapes smaller than one warp. A run-time array index past its array faults
//! on the device at the lowest lane, as it errors on the reference.
//!
//! These fixtures need a CUDA device: a missing one fails them, it does not
//! skip them. Nothing here names a file format.

use super::super::record_field_msl_test::{ROW, half_to_f64, program, rows};
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

fn write_package(name: &str, source: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("faber-q03-{name}-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"q03\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    std::fs::write(root.join("src").join("main.fab"), source).expect("source");
    root
}

/// A CUDA device must open: a missing one fails the test (a skipped run is not
/// a run).
fn require_cuda() {
    let mut registry = system_device_registry();
    DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("cuda").expect("cuda selection"),
        MemoryBudget::new(1 << 30),
    )
    .unwrap_or_else(|error| panic!("no CUDA device opened (these fixtures never skip): {error:?}"));
}

/// `Ok(stdout)` or the rendered diagnostics/stderr. `cuda` runs on the physical
/// device and errors when there is none; `cpu` runs on the CLIF JIT CPU device
/// session as the oracle.
fn run_on(device: &str, root: &Path, shift: &str) -> Result<Vec<String>, Vec<String>> {
    let target = match device {
        "cpu" => ClifTestTarget::Cpu,
        "cuda" => ClifTestTarget::Cuda,
        other => panic!("unexpected device spelling: {other}"),
    };
    run_package(request(root, target, &[shift])).into_stdout_or_debug_lines()
}

fn run_cuda(root: &Path, shift: &str) -> Result<Vec<String>, Vec<String>> {
    run_on("cuda", root, shift)
}

/// The printed f32 as a number (`inf`, `-inf` and `NaN` included).
fn number(line: &str) -> f64 {
    match line {
        "inf" | "∞" => f64::INFINITY,
        "-inf" | "-∞" => f64::NEG_INFINITY,
        "NaN" | "nan" => f64::NAN,
        other => other
            .parse()
            .unwrap_or_else(|_| panic!("a printed number, got {other:?}")),
    }
}

/// Whether the printed value (shortest round-trip f32 text, parsed as f64) is
/// the expected value as an f32, signed zeros and NaN included.
fn same(printed: f64, expected: f64) -> bool {
    let (printed, expected) = (printed as f32, expected as f32);
    (printed.is_nan() && expected.is_nan())
        || (printed == expected && printed.is_sign_negative() == expected.is_sign_negative())
}

/// Five lines per row: scale, signed byte, mirrored byte, tag, decoded value.
fn expected_lines(count: usize) -> Vec<[f64; 5]> {
    rows(count)
        .iter()
        .enumerate()
        .map(|(i, bytes)| {
            let scale = half_to_f64(u16::from_le_bytes([bytes[0], bytes[1]]));
            let k = i % 4;
            let value = |j: usize| f64::from(bytes[2 + j] as i8);
            let extra = f64::from(bytes[7 + k % 3]);
            // f32 arithmetic, as the kernels do it (each product of a half
            // and a signed byte is exact in f32).
            let decoded = f64::from((scale as f32) * (value(k) as f32) + (extra as f32));
            [scale, value(k), value(3 - k), f64::from(bytes[6]), decoded]
        })
        .collect()
}

fn check_against_ground_truth(count: usize, lines: &[String]) {
    assert_eq!(lines.len(), count * 5, "five lines per row");
    for (i, expected) in expected_lines(count).iter().enumerate() {
        for (column, want) in expected.iter().enumerate() {
            let got = number(&lines[i * 5 + column]);
            assert!(
                same(got, *want),
                "row {i} column {column}: got {got:?}, want {want:?}"
            );
        }
    }
}

#[test]
fn aligned_tail_and_small_shapes_match_the_reference_device() {
    require_cuda();
    // 64: a whole number of workgroups; 70 and 263: a tail past one and past
    // four; 2 and 33: below and just past a warp.
    for count in [64, 70, 263, 2, 33] {
        let root = write_package(&format!("shape{count}"), &program(count));
        let reference =
            run_on("cpu", &root, "0").unwrap_or_else(|e| panic!("reference run: {e:?}"));
        let cuda = run_cuda(&root, "0").unwrap_or_else(|e| panic!("cuda run ({count}): {e:?}"));
        assert_eq!(
            cuda, reference,
            "{count} rows: CUDA prints what the reference prints"
        );
        check_against_ground_truth(count, &cuda);
    }
}

#[test]
fn f16_widens_and_signed_bytes_extend_natively_to_the_values_the_bits_name() {
    require_cuda();
    // The ground truth is the independent decoder, not either device: every
    // half class (zero signs, subnormal, max, infinities, NaN) widens to its
    // exact f32, a signed byte keeps its sign through `i32` and `f32`, and a
    // `u8` above 127 does not.
    let count = 40;
    let root = write_package("widen", &program(count));
    let cuda = run_cuda(&root, "0").unwrap_or_else(|e| panic!("cuda run: {e:?}"));
    check_against_ground_truth(count, &cuda);
    let tags: Vec<f64> = cuda.chunks(5).map(|row| number(&row[3])).collect();
    assert!(
        tags.iter().any(|tag| *tag > 127.0),
        "a tag above 127 stays unsigned"
    );
    let signed: Vec<f64> = cuda.chunks(5).map(|row| number(&row[1])).collect();
    assert!(
        signed.iter().any(|byte| *byte < 0.0),
        "a negative byte stays negative"
    );
    assert_eq!(ROW, 10, "the fixtures are the 10-byte record");
}

#[test]
fn a_fixed_array_index_past_the_array_faults_at_the_lowest_lane_and_errors_on_the_reference() {
    require_cuda();
    let root = write_package("fault", &program(20));
    // shift 1: position 4 in a 4-array on lanes 3, 7, ...: lane 3 is lowest.
    // shift 2: lanes 2, 6, ...; shift -1: position -1 on lane 0.
    for (shift, lane) in [("1", 3), ("2", 2), ("-1", 0)] {
        run_on("cpu", &root, shift).expect_err("the reference stops on the array index");
        let errors = run_cuda(&root, shift).expect_err("the device faults on the array index");
        let text = errors.join("\n");
        assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
        assert!(
            text.contains(&format!("(lane {lane})")),
            "lowest lane {lane}: {text}"
        );
    }
    // In range, both devices run it.
    assert_eq!(
        run_cuda(&root, "0").expect("in range"),
        run_on("cpu", &root, "0").expect("in range")
    );
}

/// A gather over the record tensor at positions taken from data: `direct`
/// reads the fields of `blocks[[row]]` in the expression, otherwise the
/// element is first bound (`let Block b ← blocks[[row]]`). `shift` moves every
/// position (the operand).
fn gather_program(count: usize, direct: bool) -> String {
    let bytes = rows(count)
        .iter()
        .flatten()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ");
    let read = if direct {
        "out[[i]] ← (blocks[[row]].scale ↦ f32) + (blocks[[row]].values[1] ↦ f32)"
    } else {
        "let Block b ← blocks[[row]]\n        out[[i]] ← (b.scale ↦ f32) + (b.values[1] ↦ f32)"
    };
    format!(
        r#"class Block {{
    let f16 scale
    let list<i8, size 4> values
    let u8 tag
    let list<u8, size 3> extras
}}

@ kernel
@ public
fn gather(tensor<Block, [{count}]> blocks, tensor<i32, [{count}]> pick, mut tensor<f32, [{count}]> out) → void {{
    for from pick at [i] thread lane let j {{
        let i32 row ← j
        {read}
    }}
}}

@ cli "q03-record-gather"
@ operand signed shift
main args args {{
    let signed shift ← args.shift
    let list<b8> raw ← |{bytes}|
    let tensor<Block, [{count}]> blocks ← raw ↦ tensor<Block, [{count}]> via le
    mut tensor<i32, [{count}]> pick ← tensor<i32, [{count}]> {{}}
    for range 0‥{count} let k {{
        pick[[k]] ← (({count} - 1 - k) + shift) ↦ i32
    }}
    mut tensor<f32, [{count}]> out ← tf32[{count}] {{}}
    gather(blocks, pick, mut out)
    for range 0‥{count} let i {{
        print out[[i]]
    }}
}}
"#
    )
}

// The reference runner does not run the indexed form: its MIR validation
// rejects `blocks[[row]]` on a record tensor, while the iteration binder
// `for from blocks at [i] let b` runs on both. So the record-tensor index
// fixtures run on the device only and are checked against the independent
// decoder, not against the reference.
#[test]
fn a_gather_by_a_run_time_record_index_reads_the_addressed_record() {
    require_cuda();
    let count = 37;
    for direct in [false, true] {
        let root = write_package(&format!("gather{direct}"), &gather_program(count, direct));
        let lines = run_cuda(&root, "0").unwrap_or_else(|e| panic!("cuda gather: {e:?}"));
        assert_eq!(lines.len(), count);
        for (i, line) in lines.iter().enumerate() {
            let bytes = &rows(count)[count - 1 - i];
            let scale = half_to_f64(u16::from_le_bytes([bytes[0], bytes[1]]));
            let want = f64::from((scale as f32) + f32::from(bytes[3] as i8));
            assert!(
                same(number(line), want),
                "direct={direct} lane {i}: {line} vs {want}"
            );
        }
    }
}

#[test]
fn a_record_index_past_the_tensor_faults_at_the_lowest_lane() {
    require_cuda();
    let count = 37;
    // shift 1: lane 0 picks `count`; shift -1: only the last lane picks -1.
    for direct in [false, true] {
        let root = write_package(
            &format!("gatherfault{direct}"),
            &gather_program(count, direct),
        );
        for (shift, lane) in [("1", 0), ("-1", count - 1)] {
            let errors = run_cuda(&root, shift).expect_err("the device faults on the record index");
            let text = errors.join("\n");
            assert!(text.contains("E_DEVICE_KERNEL_FAULT"), "{text}");
            assert!(
                text.contains(&format!("(lane {lane})")),
                "direct={direct} shift {shift}: lowest lane {lane}: {text}"
            );
        }
    }
}
