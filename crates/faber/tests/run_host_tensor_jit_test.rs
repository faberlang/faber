//! Kernel-free dense tensor host execution on the Cranelift JIT.

use std::fs;
use std::process::{Command, Stdio};

fn faber() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
    command.stdin(Stdio::null());
    command
}

#[cfg(feature = "interpreter")]
#[test]
fn host_tensor_create_get_set_and_sum_matches_reference() {
    let dir = tempfile::tempdir().expect("scratch");
    let variants = [
        (
            "f64",
            "tf64",
            "(i % 7) ↦ f64",
            "x[i] * 2.0 + 1.0",
            "28666.0\n",
        ),
        (
            "f32",
            "tf32",
            "(i % 7) ↦ f32",
            "x[i] * 2.0 + 1.0",
            "28666.0\n",
        ),
        ("i64", "ti64", "i % 7", "x[i] * 2 + 1", "28666\n"),
    ];

    for (name, tensor_type, first_value, second_value, expected_stdout) in variants {
        let path = dir.path().join(format!("{name}.fab"));
        let source = format!(
            "main {{\n    mut {tensor_type}[4096] x ← {tensor_type}[4096] {{}}\n    for range 0 ‥ 4096 let i {{\n        x[i] ← {first_value}\n    }}\n    for range 0 ‥ 4096 let i {{\n        x[i] ← {second_value}\n    }}\n    print x.sum()\n}}\n"
        );
        fs::write(&path, source).expect("write tensor program");

        let jit = faber()
            .args(["run"])
            .arg(&path)
            .output()
            .expect("run strict JIT");
        let reference = faber()
            .args(["run", "--device", "interpreter"])
            .arg(&path)
            .output()
            .expect("run reference");
        let jit_stdout = String::from_utf8(jit.stdout).expect("JIT stdout is UTF-8");
        let reference_stdout =
            String::from_utf8(reference.stdout).expect("reference stdout is UTF-8");
        let jit_stderr = String::from_utf8_lossy(&jit.stderr);
        let reference_stderr = String::from_utf8_lossy(&reference.stderr);

        assert!(
            jit.status.success(),
            "{name} strict JIT failed: {jit_stderr}"
        );
        assert!(
            reference.status.success(),
            "{name} reference failed: {reference_stderr}"
        );
        // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
        assert!(
            !jit_stderr.contains("E0051"),
            "{name} fell back from strict JIT: {jit_stderr}"
        );
        assert_eq!(
            jit_stdout.as_bytes(),
            expected_stdout.as_bytes(),
            "{name} stdout value"
        );
        assert_eq!(
            jit_stdout.as_bytes(),
            reference_stdout.as_bytes(),
            "{name} stdout"
        );
    }
}

#[test]
fn vector_to_tensor_conversion_prints_its_values() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("vector-tensor.fab");
    fs::write(
        &path,
        r#"main {
    let vf32[3] values ← [1.0, 2.0, 3.0] ↦ vector<f32, size 3>
    let tf32[3] tensor ← values ↦ tensor<f32, [3]>
    print tensor.flatten()
}
"#,
    )
    .expect("write vector-to-tensor program");
    let jit = faber()
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(&path)
        .output()
        .expect("run CLIF JIT");
    assert!(
        jit.status.success(),
        "CLIF JIT: {}",
        String::from_utf8_lossy(&jit.stderr)
    );
    assert_eq!(jit.stdout, b"[1.0, 2.0, 3.0]\n");
}

/// BF16 cells must be rounded before the shared transport sees them. These values include
/// both tie directions, values needing rounding, a signed value and an arithmetic store;
/// exact dyadics alone (as in the GEMV proof) would hide an F32-only carrier bug.
#[test]
fn bf16_host_tensor_stores_and_flat_lists_round_at_the_store() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("bf16.fab");
    fs::write(
        &path,
        r#"main {
    mut tbf16[12] x ← tensor<bf16, [12]> {}
    x[0] ← 0.1 ↦ bf16
    x[1] ← 257.0 ↦ bf16
    x[2] ← 1.00390625 ↦ bf16
    x[3] ← 1.01171875 ↦ bf16
    x[4] ← -0.1 ↦ bf16
    x[5] ← (x[0] * 3.0) ↦ bf16
    let f64 positive ← ∞
    let f64 negative ← -∞
    let f64 quiet ← NaN
    x[8] ← positive ↦ bf16
    x[9] ← negative ↦ bf16
    x[10] ← quiet ↦ bf16
    x[11] ← -0.0 ↦ bf16
    print x.flatten()
    let list<bf16> values ← [0.1 ↦ bf16, 1.00390625 ↦ bf16, 1.01171875 ↦ bf16]
    let tbf16[3] y ← values ↦ tensor<bf16, [3]>
    print y.flatten()
    print y.sum()
    let tbf16[3] filled ← y.fill(0.1 ↦ bf16)
    print filled.flatten()
    print y.flatten()
    mut tbf16[3] inplace ← tensor<bf16, [3]> {}
    let tbf16[3] alias ← inplace
    inplace.fill(257.0 ↦ bf16)
    print alias.flatten()
}
"#,
    )
    .expect("write BF16 host program");
    let jit = faber()
        .args(["run"])
        .arg(&path)
        .output()
        .expect("run BF16 JIT");
    assert!(
        jit.status.success(),
        "JIT: {}",
        String::from_utf8_lossy(&jit.stderr)
    );
    assert_eq!(
        jit.stdout,
        b"[0.100097656, 256.0, 1.0, 1.015625, -0.100097656, 0.30078125, 0.0, 0.0, inf, -inf, NaN, -0.0]\n[0.100097656, 1.0, 1.015625]\n2.1157227\n[0.100097656, 0.100097656, 0.100097656]\n[0.100097656, 1.0, 1.015625]\n[256.0, 256.0, 256.0]\n"
    );
}

#[test]
fn sparse_tensor_aliases_copies_and_zero_extents_print_their_values() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("sparse.fab");
    fs::write(
        &path,
        r#"main {
    mut sf32[3] grid ← empty
    let tf32[3] dense ← grid ↦ tensor<f32, [3]>
    let tf32[3] densified ← grid.densify()
    grid.set([1], 4.0)
    mut sf32[3] independent ← copy grid
    independent.set([1], 7.0)
    print dense.flatten(), densified.flatten(), independent.get([1]), grid.get([1])
    grid.set([0], -0.0)
    grid.set([1], 0.0)
    print grid.count_nonzero(), independent.count_nonzero()
    mut ti32[3] original ← empty
    let si32[3] sparse ← original ↦ sparse<i32, [3]>
    original[2] ← -9
    print sparse.get([2]), sparse.count_nonzero()
    let sf32[2, 0, 3] zero ← empty
    let tf32[2, 0, 3] zero_dense ← zero.densify()
    print zero.shape(), zero.length(), zero_dense.rank(), zero.count_nonzero()
    let sf32[] scalar ← empty
    let tf32[] scalar_dense ← scalar.densify()
    print scalar.shape(), scalar.length(), scalar_dense.rank(), scalar.count_nonzero()
}
"#,
    )
    .expect("write sparse alias program");
    let jit = faber()
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(&path)
        .output()
        .expect("run sparse JIT");
    assert!(jit.status.success(), "JIT: {jit:?}");
    assert_eq!(
        jit.stdout,
        b"[0.0, 4.0, 0.0] [0.0, 4.0, 0.0] 7.0 4.0\n0 1\n-9 1\n[2, 0, 3] 0 3 0\n[] 1 0 0\n"
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn tensor_quotients_keep_integer_zero_faults_and_ieee_float_behavior() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for (case, status) in [
        ("a-zero-float-divisor-is-ieee", 0),
        ("true-division-by-an-integer-zero-divisor-traps", 70),
        (
            "a-zero-integer-divisor-traps-with-numerus-division-failed",
            70,
        ),
    ] {
        let path = root
            .join("corpus/behavior/tensor-lift")
            .join(case)
            .join("main.fab");
        let jit = faber()
            .args(["run", "--target", "clif-jit", "--device", "cpu"])
            .arg(&path)
            .output()
            .expect("run JIT quotient");
        let reference = faber()
            .args(["run", "--device", "interpreter"])
            .arg(&path)
            .output()
            .expect("run reference quotient");
        assert_eq!(jit.status.code(), Some(status), "{case}: {jit:?}");
        assert_eq!(
            reference.status.code(),
            Some(status),
            "{case}: {reference:?}"
        );
        assert_eq!(jit.stdout, reference.stdout, "{case}");
        if status == 70 {
            for output in [&jit, &reference] {
                assert!(
                    String::from_utf8_lossy(&output.stderr).contains("integer division failed"),
                    "{case}: {output:?}"
                );
            }
        }
    }
}

#[cfg(feature = "interpreter")]
/// The eager-lift regression set runs unchanged against both engines, including
/// cases whose specified result is a trap after preserving earlier output.
#[test]
fn eager_tensor_lifts_match_reference_corpus() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for case in [
        "corpus/reference/operator-group/circled-divide/arithmetic-int-division.fab",
        "corpus/reference/operator-group/tensor/equality-whole.fab",
        "corpus/behavior/tensor-lift/a-zero-float-divisor-is-ieee/main.fab",
        "corpus/behavior/tensor-lift/a-zero-integer-divisor-traps-with-numerus-division-failed/main.fab",
        "corpus/behavior/tensor-lift/an-empty-tensor-lifts-to-an-empty-tensor/main.fab",
        "corpus/behavior/tensor-lift/comparisons-produce-a-boolean-tensor/main.fab",
        "corpus/behavior/tensor-lift/equality-compares-whole-tensors-to-one-verdict/main.fab",
        "corpus/behavior/tensor-lift/logic-and-select-evaluate-both-sides/main.fab",
        "corpus/behavior/tensor-lift/nan-compares-false-everywhere-and-unequal-to-itself/main.fab",
        "corpus/behavior/tensor-lift/plus-minus-and-negation-lift-against-a-scalar/main.fab",
        "corpus/behavior/tensor-lift/ranks-one-to-three-lift/main.fab",
        "corpus/behavior/tensor-lift/select-takes-scalar-branches/main.fab",
        "corpus/behavior/tensor-lift/times-split-and-remainder-lift-against-a-scalar/main.fab",
        "corpus/behavior/tensor-lift/true-division-by-an-integer-zero-divisor-traps/main.fab",
        "corpus/behavior/tensor-lift/true-division-takes-ruling-23-widths/main.fab",
        "corpus/behavior/tensor-lift/unary-minus-on-u8-lanes-traps-at-the-store/main.fab",
        "corpus/behavior/tensor-lift/whole-equality-differs-across-run-time-shapes-without-an-error/main.fab",
        "corpus/reference/method/tensor/axis-builtins-la.fab",
        "corpus/reference/method/tensor/axis-builtins.fab",
        "corpus/reference/method/tensor/axis-int-mean.fab",
        "corpus/behavior/reduction/axis-reduction-on-rank-three-sums-and-means-each-axis/main.fab",
        "corpus/reference/exemplum/placement-execution-v1/placement-execution-v1.fab",
        "corpus/behavior/axis-residual/integer-axis-mean-over-columns-prints-float-means/main.fab",
        "corpus/behavior/axis-residual/integer-axis-mean-over-rows-prints-float-means/main.fab",
    ] {
        let path = root.join(case);
        let source = fs::read_to_string(&path).expect("corpus source");
        let expected = radix::module::driver::stream_section_text(
            &source,
            radix::module::driver::SectionStream::Stdout,
        )
        .unwrap_or_default();
        for target in ["interpreter", "clif-jit"] {
            let mut command = faber();
            if target == "interpreter" {
                command.args(["run", "--device", "interpreter"]);
            } else {
                command.args(["run", "--target", target, "--device", "cpu"]);
            }
            let output = command.arg(&path).output().expect("run tensor corpus");
            assert_eq!(
                output.stdout,
                expected.as_bytes(),
                "{case}: {target}: {output:?}"
            );
            if let Some(message) = source.lines().find_map(|line| {
                line.strip_prefix("stderr_contains = \"")
                    .and_then(|text| text.strip_suffix('"'))
            }) {
                assert!(!output.status.success(), "{case}: {target} must trap");
                assert!(
                    String::from_utf8_lossy(&output.stderr).contains(message),
                    "{case}: {target}: {output:?}"
                );
            } else {
                assert!(output.status.success(), "{case}: {target}: {output:?}");
            }
        }
    }
}

#[test]
fn explicit_numeric_tensor_conversions_widen_convert_float_int_and_trap_on_narrowing_overflow() {
    let dir = tempfile::tempdir().expect("scratch");
    let ok_path = dir.path().join("tensor-convert-ok.fab");
    fs::write(
        &ok_path,
        r#"main {
    let list<i32> raw ← [-3 ↦ i32, 0 ↦ i32, 42 ↦ i32]
    let tensor<i32, [3]> a ← raw ↦ tensor<i32, [3]>
    let tensor<i64, [3]> wide ← a ↦ tensor<i64, [3]>
    let tensor<float, [3]> floats ← a ↦ tensor<float, [3]>
    let tensor<i32, [3]> back ← floats ↦ tensor<i32, [3]>
    let tensor<i8, [3]> narrow ← wide ↦ tensor<i8, [3]>
    print wide.flatten()
    print floats.flatten()
    print back.flatten()
    print narrow.flatten()
}
"#,
    )
    .expect("write tensor-convert-ok");
    let ok = faber()
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(&ok_path)
        .output()
        .expect("run tensor-convert-ok");
    assert!(
        ok.status.success(),
        "clif-jit failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert_eq!(
        ok.stdout,
        b"[-3, 0, 42]\n[-3.0, 0.0, 42.0]\n[-3, 0, 42]\n[-3, 0, 42]\n"
    );

    let fail_path = dir.path().join("tensor-convert-narrow-fail.fab");
    fs::write(
        &fail_path,
        r#"main {
    let list<i64> raw ← [10, 300]
    let tensor<i64, [2]> wide ← raw ↦ tensor<i64, [2]>
    let tensor<i8, [2]> narrow ← wide ↦ tensor<i8, [2]>
    print narrow.flatten()
}
"#,
    )
    .expect("write tensor-convert-narrow-fail");
    let fail = faber()
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(&fail_path)
        .output()
        .expect("run tensor-convert-narrow-fail");
    assert!(
        !fail.status.success(),
        "narrowing 300 into tensor<i8, [2]> must fail"
    );
    assert!(
        String::from_utf8_lossy(&fail.stderr).contains("out of range"),
        "expected out-of-range trap: {}",
        String::from_utf8_lossy(&fail.stderr)
    );
}

#[test]
fn lockstep_equal_shape_independent_tensors_run_on_clif_jit() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = dir.path().join("lockstep-tensors.fab");
    fs::write(
        &path,
        r#"main {
    let tensor<int, [3]> xs ← [10, 20, 30] ↦ tensor<int, [3]>
    let tensor<int, [3]> ys ← [1, 2, 3] ↦ tensor<int, [3]>
    mut int total ← 0
    for from xs with ys at [i] let x with y {
        total ← total + i * 100 + x + y
    }
    print total
}
"#,
    )
    .expect("write lockstep-tensors");
    let output = faber()
        .args(["run", "--target", "clif-jit", "--device", "cpu"])
        .arg(&path)
        .output()
        .expect("run lockstep-tensors");
    assert!(
        output.status.success(),
        "clif-jit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // (0*100 + 10 + 1) + (1*100 + 20 + 2) + (2*100 + 30 + 3) = 11 + 122 + 233 = 366
    assert_eq!(output.stdout, b"366\n");
}
