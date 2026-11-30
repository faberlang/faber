//! Black-box coverage for device buffer reuse across ordered kernel calls.

#![cfg(feature = "device-runtime")]

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

const INITIALIZE_AND_REUSE: &str = r#"
@ kernel
@ public
fn react(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

@ kernel
@ public
fn finish(tensor<f32, [4]> stage, mut tensor<f32, [4]> old) → void {
    for from stage at [i] thread lane let value {
        old[[i]] ← value * 2.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    react(old, mut stage)
    finish(stage, mut old)
    print old[[0]]
    print old[[1]]
    print old[[2]]
    print old[[3]]
}
"#;

const THREE_REUSED_STEPS: &str = r#"
@ kernel
@ public
fn react(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

@ kernel
@ public
fn finish(tensor<f32, [4]> stage, mut tensor<f32, [4]> old) → void {
    for from stage at [i] thread lane let value {
        old[[i]] ← value * 2.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    for range 0 ‥ 3 let step {
        react(old, mut stage)
        finish(stage, mut old)
    }
    print old[[0]]
    print old[[1]]
    print old[[2]]
    print old[[3]]
}
"#;

const INDEPENDENT_KERNEL_ROOTS: &str = r#"
@ kernel
@ public
fn writer(tensor<f32, [4]> domain, mut tensor<f32, [4]> old) → void {
    for from domain at [i] thread lane let ignored {
        old[[i]] ← 99.0
    }
}

@ kernel
@ public
fn reader(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) → void {
    for from old at [i] thread lane let value {
        stage[[i]] ← value + 1.0
    }
}

main {
    mut tensor<f32, [4]> old ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [4]> stage ← tf32[4] {}
    let tensor<f32, [4]> domain ← tf32[4] {}
    reader(old, mut stage)
    writer(domain, mut old)
    print stage[[0]]
    print stage[[1]]
    print stage[[2]]
    print stage[[3]]
    print old[[0]]
    print old[[1]]
    print old[[2]]
    print old[[3]]
}
"#;

const U64_UNSIGNED_FORMAT: &str = r#"@ public
kernel advance(mut tensor<u64, [1]> state) → u64 {
    mut wrapping<u64> z ← state[0] ↦ wrapping<u64>
    z ← z + 0x9e3779b97f4a7c15
    state[0] ← z ↦ u64
    mut wrapping<u64> x ← z
    x ← (x ⊻ (x ⇒ 30)) * 0xbf58476d1ce4e5b9
    x ← (x ⊻ (x ⇒ 27)) * 0x94d049bb133111eb
    x ← x ⊻ (x ⇒ 31)
    return x ↦ u64
}

@ public
kernel read_state(tensor<u64, [1]> state, mut tensor<u64, [1]> out) → void {
    out[0] ← state[0]
}

main {
    mut tensor<u64, [1]> rng ← tensor<u64, [1]> {}
    mut tensor<u64, [1]> snap ← tensor<u64, [1]> {}
    let u64 a ← advance(mut rng)
    read_state(rng, mut snap)
    let u64 s1 ← snap[0]
    let u64 b ← advance(mut rng)
    read_state(rng, mut snap)
    let u64 s2 ← snap[0]
    let u64 literal ← 11400714819323198485
    print "draw1,§"(a)
    print s1
    print "state1,§"(s1)
    print "draw2,§"(b)
    print "state2,§"(s2)
    let string text ← literal ↦ string
    print text
    print "literal,§"(literal)
    print literal
}
"#;

const ONE_STEP_EXPECTED: &str = "4.0\n6.0\n8.0\n10.0\n";
const THREE_STEP_EXPECTED: &str = "22.0\n30.0\n38.0\n46.0\n";
const INDEPENDENT_ROOTS_EXPECTED: &str = "2.0\n3.0\n4.0\n5.0\n99.0\n99.0\n99.0\n99.0\n";

fn source_file(label: &str, source: &str) -> (TempDir, std::path::PathBuf) {
    let directory = TempDir::new("faber-device-buffer-reuse", label);
    let source_path = directory.join("main.fab");
    fs::write(&source_path, source).expect("write regression source");
    (directory, source_path)
}

fn run_faber(source: &Path, device: &str, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", device])
        .args(options)
        .arg(source)
        .output()
        .expect("spawn faber run")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn assert_cpu_matches_expected(label: &str, source: &str, expected: &str) {
    let (_directory, source_path) = source_file(label, source);
    for (threads, partitions) in [("1", "1"), ("4", "3")] {
        let cpu = run_faber(
            &source_path,
            "cpu",
            &["--threads", threads, "--partitions", partitions],
        );
        assert!(
            cpu.status.success(),
            "{label}: CPU run with {threads} threads and {partitions} partitions failed:\n{}",
            String::from_utf8_lossy(&cpu.stderr)
        );
        let cpu_stdout = stdout(&cpu);
        assert_eq!(cpu_stdout, expected, "{label}: CPU result");
    }
}

#[test]
fn cpu_device_u64_tensor_readback_and_literal_format_as_unsigned() {
    assert_cpu_matches_expected(
        "u64-unsigned-format",
        U64_UNSIGNED_FORMAT,
        "draw1,16294208416658607535\n11400714819323198485\nstate1,11400714819323198485\ndraw2,7960286522194355700\nstate2,4354685564936845354\n11400714819323198485\nliteral,11400714819323198485\n11400714819323198485\n",
    );
}

#[test]
fn cpu_device_reuse_preserves_initialized_input_and_source_call_order() {
    assert_cpu_matches_expected(
        "ordered-two-kernel-cycle",
        INITIALIZE_AND_REUSE,
        ONE_STEP_EXPECTED,
    );
}

#[test]
fn cpu_device_reuse_survives_three_repeated_loop_steps() {
    assert_cpu_matches_expected("three-loop-steps", THREE_REUSED_STEPS, THREE_STEP_EXPECTED);
}

#[test]
fn cpu_device_reuse_preserves_call_order_between_independent_roots() {
    assert_cpu_matches_expected(
        "independent-roots-call-order",
        INDEPENDENT_KERNEL_ROOTS,
        INDEPENDENT_ROOTS_EXPECTED,
    );
}

#[cfg(all(target_os = "macos", feature = "device-runtime"))]
#[test]
fn metal_float_bit_round_trip_preserves_signed_zero_subnormals_infinities_and_nan_payloads() {
    const CASES: [(&str, u32); 10] = [
        ("+0", 0x0000_0000),
        ("-0", 0x8000_0000),
        ("smallest subnormal", 0x0000_0001),
        ("largest subnormal", 0x007f_ffff),
        ("+infinity", 0x7f80_0000),
        ("-infinity", 0xff80_0000),
        ("quiet NaN payload 1", 0x7fc0_0001),
        ("quiet NaN payload 2", 0x7fc1_2345),
        ("signalling NaN payload 1", 0x7f80_0001),
        ("signalling NaN payload 2", 0x7fa1_2345),
    ];

    let words = CASES
        .iter()
        .map(|(_, bits)| f32::from_bits(*bits).to_bits())
        .collect::<Vec<_>>();
    let input = words
        .iter()
        .map(|word| format!("{word} ∷ u32"))
        .collect::<Vec<_>>()
        .join(", ");
    let output_reads = (0..CASES.len())
        .map(|index| format!("    print output[[{index}]]"))
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!(
        r#"
@ public
kernel reinterpret_round_trip(tensor<u32, [{count}]> input, mut tensor<u32, [{count}]> output) → void {{
    for from input at [i] thread lane let word {{
        let b32 encoded ← word ↦ b32
        let f32 value ← encoded ↦ f32
        let b32 returned ← value ↦ b32
        output[[i]] ← returned ↦ u32
    }}
}}

main {{
    let list<u32> words ← [{input}]
    let tensor<u32, [{count}]> input ← words ↦ tensor<u32, [{count}]>
    mut tensor<u32, [{count}]> output ← tu32[{count}] {{}}
    reinterpret_round_trip(input, mut output)
{output_reads}
}}
"#,
        count = CASES.len(),
    );
    let (_directory, source_path) = source_file("float-bit-round-trip", &source);
    let metal = run_faber(&source_path, "metal", &[]);
    let stdout = stdout(&metal);
    let stderr = String::from_utf8_lossy(&metal.stderr);
    if !stderr
        .lines()
        .any(|line| line.starts_with("device: selected backend `metal` on "))
    {
        assert!(
            std::env::var_os("FABER_REQUIRE_METAL").is_none(),
            "FABER_REQUIRE_METAL is set but no Metal device ran the bit round-trip:\n{stdout}\n{stderr}"
        );
        eprintln!(
            "SKIP metal_float_bit_round_trip_preserves_signed_zero_subnormals_infinities_and_nan_payloads: no Metal device"
        );
        return;
    }
    assert!(
        metal.status.success(),
        "Metal bit round-trip failed:\n{stderr}"
    );

    let device_words = stdout
        .lines()
        .map(|line| {
            line.parse::<u32>().unwrap_or_else(|error| {
                panic!("device result is not a u32 ({error}): {line:?}\n{stdout}")
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        device_words.len(),
        CASES.len(),
        "device result count differs from the bit table:\n{stdout}"
    );
    eprintln!("Metal float/bit table (case, host bits, device bits):");
    for ((name, expected), actual) in CASES.iter().zip(device_words) {
        eprintln!("{name}: {expected:08x} {actual:08x}");
        assert_eq!(
            actual, *expected,
            "{name}: host bits {expected:08x}, Metal bits {actual:08x}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires an available local Metal device"]
fn metal_device_buffer_reuse_preserves_ordered_and_repeated_calls() {
    for (label, source, expected) in [
        (
            "metal-ordered-two-kernel-cycle",
            INITIALIZE_AND_REUSE,
            ONE_STEP_EXPECTED,
        ),
        (
            "metal-three-loop-steps",
            THREE_REUSED_STEPS,
            THREE_STEP_EXPECTED,
        ),
        (
            "metal-independent-roots-call-order",
            INDEPENDENT_KERNEL_ROOTS,
            INDEPENDENT_ROOTS_EXPECTED,
        ),
    ] {
        let (_directory, source_path) = source_file(label, source);
        let metal = run_faber(&source_path, "metal", &[]);
        assert!(
            metal.status.success(),
            "{label}: Metal run failed:\n{}",
            String::from_utf8_lossy(&metal.stderr)
        );
        assert_eq!(stdout(&metal), expected, "{label}: Metal result");
    }
}

#[cfg(all(target_os = "macos", feature = "mir-clif"))]
#[test]
fn metal_transposed_local_product_survives_a_later_launch() {
    if radix_device_metal::system_devices().is_empty() {
        assert!(
            std::env::var_os("FABER_REQUIRE_METAL").is_none(),
            "FABER_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("no Metal device: skipped transposed-local product regression");
        return;
    }
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/kernel/transpose/product-followed.fab");
    let case = fs::read_to_string(&source).expect("read corpus regression");
    let (_, expected) = case
        .split_once("+++ text stdout\n")
        .expect("corpus regression has a stdout oracle");
    let result = run_faber(&source, "metal", &[]);
    assert!(
        result.status.success(),
        "metal: transposed-local product failed:\n{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(stdout(&result), expected, "metal: corpus stdout oracle");
}

const GENERIC_HOST_MUT_TENSOR_REUSE: &str = r#"+++ toml
locale = "en"

+++ faber
enum RopeKind {
    None,
    Half
}

class LayerWeights<size D> {
    let tensor<f32, [D]> bias
    let bool use_bias
}

class SlotView<size C, size D> {
    mut tensor<f32, [C, D]> kin
    mut i32 pos
}

class LayerParams {
    let RopeKind prope
}

class Workspace<size D, size C> {
    mut tensor<f32, [D]> xn
    mut tensor<f32, [D]> h1
    mut tensor<f32, [C, D]> sc
}

@ public
@ kernel
fn add_bias<size D>(tensor<f32, [D]> b, mut tensor<f32, [D]> x) → void {
    for from x at [i] thread lane let v {
        x[[i]] ← v + b[[i]]
    }
}

@ public
@ kernel
fn write_slot<size C, size D>(tensor<f32, [D]> x, mut tensor<f32, [C, D]> k, i32 pos) → void {
    for from x at [i] thread lane let v {
        k[[pos, i]] ← v
    }
}

@ public
@ kernel
fn score_slot<size C, size D>(tensor<f32, [C, D]> k, mut tensor<f32, [C, D]> sc, i32 pos) → void {
    for from sc at [r, c] thread lane let ignored {
        if r ≼ pos {
            sc[[r, c]] ← k[[r, c]] + (pos ↦ f32)
        } else {
            sc[[r, c]] ← -1.0
        }
    }
}

@ public
@ kernel
fn residual_add<size D>(tensor<f32, [D]> rea, tensor<f32, [D]> reb, mut tensor<f32, [D]> reo) → void {
    for from rea at [i] thread lane let a {
        reo[[i]] ← a + reb[[i]]
    }
}

fn layer_step<size D, size C>(tensor<f32, [D]> hin, mut tensor<f32, [D]> hout, LayerWeights<D> lw, mut SlotView<C, D> sv, LayerParams lp, mut Workspace<D, C> ws) → void {
    let i32 tpos ← sv.pos
    residual_add(hin, hin, mut ws.xn)
    if lw.use_bias {
        add_bias(lw.bias, mut ws.xn)
    }
    match lp.prope {
        case RopeKind.None {
            write_slot(ws.xn, mut sv.kin, tpos)
        }
        case RopeKind.Half {
            write_slot(ws.xn, mut sv.kin, tpos)
        }
    }
    score_slot(sv.kin, mut ws.sc, tpos)
    residual_add(hin, ws.xn, mut ws.h1)
    residual_add(ws.h1, ws.xn, mut hout)
}

main {
    let tensor<f32, [4]> hin ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    let tensor<f32, [4]> b0 ← tf32[4] {}
    let tensor<f32, [4]> b1 ← [0.5, 0.5, 0.5, 0.5] ↦ tensor<f32, [4]>
    let LayerWeights<size 4> lw0 ← LayerWeights<size 4> { bias = b0, use_bias = false }
    let LayerWeights<size 4> lw1 ← LayerWeights<size 4> { bias = b1, use_bias = true }
    let LayerParams lp ← LayerParams { prope = variant RopeKind.Half }

    mut tensor<f32, [4, 4]> kin ← tf32[4, 4] {}
    mut SlotView<size 4, size 4> sv ← SlotView<size 4, size 4> { kin = kin, pos = 0 ∷ i32 }

    mut tensor<f32, [4]> xn ← tf32[4] {}
    mut tensor<f32, [4]> h1 ← tf32[4] {}
    mut tensor<f32, [4, 4]> sc ← tf32[4, 4] {}
    mut Workspace<size 4, size 4> ws ← Workspace<size 4, size 4> { xn = xn, h1 = h1, sc = sc }

    mut tensor<f32, [4]> outA ← tf32[4] {}
    mut tensor<f32, [4]> outB ← tf32[4] {}

    layer_step(hin, mut outA, lw0, mut sv, lp, mut ws)
    print "A=" + (outA[[0]] ↦ string) + " " + (outA[[1]] ↦ string) + " " + (outA[[2]] ↦ string) + " " + (outA[[3]] ↦ string)

    sv.pos ← 1 ∷ i32
    layer_step(hin, mut outB, lw1, mut sv, lp, mut ws)
    print "B=" + (outB[[0]] ↦ string) + " " + (outB[[1]] ↦ string) + " " + (outB[[2]] ↦ string) + " " + (outB[[3]] ↦ string)
    print "sc-after-B=" + (sc[[0, 0]] ↦ string) + " " + (sc[[1, 0]] ↦ string)

    sv.pos ← 2 ∷ i32
    layer_step(hin, mut outA, lw1, mut sv, lp, mut ws)
    print "A2=" + (outA[[0]] ↦ string) + " " + (outA[[1]] ↦ string) + " " + (outA[[2]] ↦ string) + " " + (outA[[3]] ↦ string)
}
"#;

#[test]
fn cpu_device_generic_host_function_mut_tensor_readback_stays_fresh() {
    assert_cpu_matches_expected(
        "generic-host-mut-tensor-reuse",
        GENERIC_HOST_MUT_TENSOR_REUSE,
        "A=5.0 10.0 15.0 20.0\nB=6.0 11.0 16.0 21.0\nsc-after-B=3.0 3.5\nA2=6.0 11.0 16.0 21.0\n",
    );
}
