//! Runtime regressions for faberlang/radix#12499: direct runtime `←` stores of
//! `∞`, `-∞`, and `NaN` literals into bare `trapping<W>` and `saturating<W>`
//! float cells must enforce runtime traps (exit 70) and finite clamping on both
//! CLIF JIT and the MIR interpreter across declarations, reassignments, fields,
//! arguments, returns, and conditionals.

struct TrapCase {
    name: &'static str,
    source: &'static str,
    expected_stderr: &'static str,
}

const TRAP_CASES: &[TrapCase] = &[
    TrapCase {
        name: "trapping-f32-init-pos-inf",
        source: "main {\n    let trapping<f32> x ← ∞\n    print x\n}\n",
        expected_stderr: "inf does not fit in `f32` (declaration of `x`)",
    },
    TrapCase {
        name: "trapping-f32-init-neg-inf",
        source: "main {\n    let trapping<f32> x ← -∞\n    print x\n}\n",
        expected_stderr: "-inf does not fit in `f32` (declaration of `x`)",
    },
    TrapCase {
        name: "trapping-f32-init-nan",
        source: "main {\n    let trapping<f32> x ← NaN\n    print x\n}\n",
        expected_stderr: "NaN does not fit in `f32` (declaration of `x`)",
    },
    TrapCase {
        name: "trapping-f64-init-pos-inf",
        source: "main {\n    let trapping<f64> x ← ∞\n    print x\n}\n",
        expected_stderr: "inf does not fit in `f64` (declaration of `x`)",
    },
    TrapCase {
        name: "trapping-f64-init-neg-inf",
        source: "main {\n    let trapping<f64> x ← -∞\n    print x\n}\n",
        expected_stderr: "-inf does not fit in `f64` (declaration of `x`)",
    },
    TrapCase {
        name: "trapping-f64-init-nan",
        source: "main {\n    let trapping<f64> x ← NaN\n    print x\n}\n",
        expected_stderr: "NaN does not fit in `f64` (declaration of `x`)",
    },
    TrapCase {
        name: "trapping-f32-reassign-pos-inf",
        source: "main {\n    mut trapping<f32> x ← 1.0\n    x ← ∞\n    print x\n}\n",
        expected_stderr: "inf does not fit in `f32` (assignment to `x`)",
    },
    TrapCase {
        name: "trapping-f64-reassign-neg-inf",
        source: "main {\n    mut trapping<f64> x ← 1.0\n    x ← -∞\n    print x\n}\n",
        expected_stderr: "-inf does not fit in `f64` (assignment to `x`)",
    },
    TrapCase {
        name: "trapping-f64-reassign-nan",
        source: "main {\n    mut trapping<f64> x ← 1.0\n    x ← NaN\n    print x\n}\n",
        expected_stderr: "NaN does not fit in `f64` (assignment to `x`)",
    },
    TrapCase {
        name: "saturating-f32-init-nan",
        source: "main {\n    let saturating<f32> y ← NaN\n    print y\n}\n",
        expected_stderr: "NaN does not fit in `saturating<f32>` (declaration of `y`)",
    },
    TrapCase {
        name: "saturating-f64-init-nan",
        source: "main {\n    let saturating<f64> y ← NaN\n    print y\n}\n",
        expected_stderr: "NaN does not fit in `saturating<f64>` (declaration of `y`)",
    },
    TrapCase {
        name: "saturating-f32-reassign-nan",
        source: "main {\n    mut saturating<f32> y ← 1.0\n    y ← NaN\n    print y\n}\n",
        expected_stderr: "NaN does not fit in `saturating<f32>` (assignment to `y`)",
    },
    TrapCase {
        name: "saturating-f64-reassign-nan",
        source: "main {\n    mut saturating<f64> y ← 1.0\n    y ← NaN\n    print y\n}\n",
        expected_stderr: "NaN does not fit in `saturating<f64>` (assignment to `y`)",
    },
    TrapCase {
        name: "trapping-f32-struct-field-inf",
        source: "class S {\n    let trapping<f32> x\n}\nmain {\n    let S s ← S { x ← ∞ }\n    print s.x\n}\n",
        expected_stderr: "inf does not fit in `f32`",
    },
    TrapCase {
        name: "trapping-f32-call-arg-inf",
        source: "fn consume(trapping<f32> a) {\n    print a\n}\nmain {\n    consume(∞)\n}\n",
        expected_stderr: "inf does not fit in `f32`",
    },
    TrapCase {
        name: "trapping-f64-return-nan",
        source: "fn produce() → trapping<f64> {\n    return NaN\n}\nmain {\n    print produce()\n}\n",
        expected_stderr: "NaN does not fit in `f64`",
    },
    TrapCase {
        name: "trapping-f32-conditional-inf",
        source: "main {\n    let bool flag ← true\n    let trapping<f32> x ← when flag then ∞ else 1.0\n    print x\n}\n",
        expected_stderr: "inf does not fit in `f32` (declaration of `x`)",
    },
    TrapCase {
        name: "trapping-f16-init-pos-inf",
        source: "main {\n    let trapping<f16> h ← ∞\n    print h\n}\n",
        expected_stderr: "inf does not fit in `f16` (declaration of `h`)",
    },
    TrapCase {
        name: "trapping-bf16-init-neg-inf",
        source: "main {\n    let trapping<bf16> b ← -∞\n    print b\n}\n",
        expected_stderr: "-inf does not fit in `bf16` (declaration of `b`)",
    },
    TrapCase {
        name: "trapping-e4m3-init-nan",
        source: "main {\n    let trapping<float[4, 3]> p ← NaN\n    print p\n}\n",
        expected_stderr: "(declaration of `p`)",
    },
    TrapCase {
        name: "saturating-f16-init-nan",
        source: "main {\n    let saturating<f16> h ← NaN\n    print h\n}\n",
        expected_stderr: "NaN does not fit in `saturating<f16>` (declaration of `h`)",
    },
    TrapCase {
        name: "trapping-ue8m0-init-zero",
        source: "main {\n    let trapping<float[0, 8, 0]> z ← 0.0\n    print z\n}\n",
        expected_stderr: "(declaration of `z`)",
    },
];

const CLAMPING_SOURCE: &str = "\
class Holder {
    let saturating<f32> hi
    let saturating<f64> lo
}

fn pass_sat(saturating<f32> v) → saturating<f32> {
    return v
}

fn return_sat_neg() → saturating<f64> {
    return -∞
}

main {
    let f32 f32_max ← 3.4028235e38
    let f64 f64_max ← 1.7976931348623157e308
    let f16 f16_max ← 65504.0
    let bf16 bf16_max ← 3.3895313892515355e38
    let float[4, 3] e4m3_max ← 240.0

    let saturating<f32> s32_pos ← ∞
    let saturating<f32> s32_neg ← -∞
    print f32_max ≡ (s32_pos ↦ f32)
    print -f32_max ≡ (s32_neg ↦ f32)

    mut saturating<f32> m32 ← 0.0
    m32 ← ∞
    print f32_max ≡ (m32 ↦ f32)
    m32 ← -∞
    print -f32_max ≡ (m32 ↦ f32)

    let saturating<f64> s64_pos ← ∞
    let saturating<f64> s64_neg ← -∞
    print f64_max ≡ (s64_pos ↦ f64)
    print -f64_max ≡ (s64_neg ↦ f64)

    mut saturating<f64> m64 ← 0.0
    m64 ← ∞
    print f64_max ≡ (m64 ↦ f64)
    m64 ← -∞
    print -f64_max ≡ (m64 ↦ f64)

    let Holder h ← Holder { hi ← ∞, lo ← -∞ }
    print f32_max ≡ (h.hi ↦ f32)
    print -f64_max ≡ (h.lo ↦ f64)

    let saturating<f32> via_arg ← pass_sat(∞)
    print f32_max ≡ (via_arg ↦ f32)
    let saturating<f64> via_ret ← return_sat_neg()
    print -f64_max ≡ (via_ret ↦ f64)

    let bool flag ← true
    let saturating<f32> via_cond ← when flag then ∞ else 0.0
    print f32_max ≡ (via_cond ↦ f32)

    let saturating<f16> s16_pos ← ∞
    let saturating<f16> s16_neg ← -∞
    print f16_max ≡ (s16_pos ↦ f16)
    print -f16_max ≡ (s16_neg ↦ f16)

    let saturating<bf16> sbf16_pos ← ∞
    let saturating<bf16> sbf16_neg ← -∞
    print bf16_max ≡ (sbf16_pos ↦ bf16)
    print -bf16_max ≡ (sbf16_neg ↦ bf16)

    let saturating<float[4, 3]> e4m3_pos ← ∞
    let saturating<float[4, 3]> e4m3_neg ← -∞
    print e4m3_max ≡ (e4m3_pos ↦ float[4, 3])
    print -e4m3_max ≡ (e4m3_neg ↦ float[4, 3])
}
";

#[cfg(feature = "mir-clif")]
#[test]
fn policy_float_literal_stores_enforce_traps_and_clamping_on_clif_jit() {
    const CHILD_CASE: &str = "FABER_POLICY_FLOAT_LITERAL_CASE";
    if let Ok(tag) = std::env::var(CHILD_CASE) {
        faber_cli::package::register_clif_runtime();
        let session = crate::driver::Session::new(
            crate::driver::Config::default()
                .with_target(crate::codegen::Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(
                    crate::installed_clif_runtime()
                        .expect("installed clif runtime")
                        .clone(),
                )),
        );
        let (name, source, expect_trap) = if tag == "clamp" {
            ("clamp", CLAMPING_SOURCE, false)
        } else {
            let idx: usize = tag.parse().expect("valid trap case index");
            let case = &TRAP_CASES[idx];
            (case.name, case.source, true)
        };
        let result = crate::driver::compile(
            &session,
            &format!("{name}.fab"),
            source,
            crate::driver::ModuleCompileRequest::default(),
        );
        assert!(result.success(), "{name} compile: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("{name} produced no JIT image");
        };
        let mut status = None;
        // SAFETY: the registered production host supplies the live root arena to this image.
        unsafe {
            (crate::installed_clif_host_ops()
                .expect("host ops")
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((output.program.incipit())(arena.cast_mut()));
            });
        }
        if !expect_trap {
            assert_eq!(status, Some(0), "{name} should complete cleanly");
            return;
        }
        panic!("{name} returned {status:?} instead of trapping");
    }

    for (idx, case) in TRAP_CASES.iter().enumerate() {
        let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "policy_float_literal_stores_enforce_traps_and_clamping_on_clif_jit",
                "--nocapture",
            ])
            .env(CHILD_CASE, idx.to_string())
            .output()
            .expect("spawn child");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(70),
            "{}: expected exit 70, got {:?}; stderr: {stderr}",
            case.name,
            output.status.code()
        );
        assert!(
            stderr.contains(case.expected_stderr),
            "{}: expected stderr containing {:?}, got: {stderr}",
            case.name,
            case.expected_stderr
        );
    }

    let clamp_output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "policy_float_literal_stores_enforce_traps_and_clamping_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD_CASE, "clamp")
        .output()
        .expect("spawn clamp child");
    let stderr = String::from_utf8_lossy(&clamp_output.stderr);
    assert!(
        clamp_output.status.success(),
        "clamp case failed: status={:?} stderr={stderr}",
        clamp_output.status
    );
    let stdout = String::from_utf8_lossy(&clamp_output.stdout);
    let expected = vec!["true"; 19].join("\n");
    assert!(stdout.contains(&expected), "clamp case stdout mismatch:\n{stdout}");
}

#[cfg(feature = "interpreter")]
#[test]
fn policy_float_literal_stores_enforce_traps_and_clamping_on_interpreter() {
    use crate::mir::lower_analyzed_unit;
    use crate::program::analyze_prepared_program_name;
    use radix_mir_values::BufferHost;

    let session = crate::driver::Session::new(crate::driver::Config::default().with_dev_locale_root());
    for case in TRAP_CASES {
        let analysis = analyze_prepared_program_name(&session, &format!("{}.fab", case.name), case.source)
            .unwrap_or_else(|diags| panic!("{} analyze failed: {diags:?}", case.name));
        let lowered = lower_analyzed_unit(analysis.application_view(), crate::mir::MirLoweringOptions::default())
            .unwrap_or_else(|err| panic!("{} lower failed: {err:?}", case.name));
        let mut host = BufferHost::default();
        let outcome = radix_mir_interpreter::run_entry_with_stats(&lowered.validated, &mut host)
            .unwrap_or_else(|err| panic!("{} start failed: {err:?}", case.name));
        let errors = outcome
            .result
            .expect_err(&format!("{}: interpreter must trap instead of succeeding", case.name));
        assert_eq!(
            errors[0].issue, "implicit_store_out_of_range",
            "{}: unexpected issue: {:?}",
            case.name, errors[0]
        );
        assert_eq!(
            errors[0].exit_status(),
            70,
            "{}: expected exit 70, got {}",
            case.name,
            errors[0].exit_status()
        );
    }

    let analysis = analyze_prepared_program_name(&session, "clamp.fab", CLAMPING_SOURCE)
        .unwrap_or_else(|diags| panic!("clamp analyze failed: {diags:?}"));
    let lowered = lower_analyzed_unit(analysis.application_view(), crate::mir::MirLoweringOptions::default())
        .unwrap_or_else(|err| panic!("clamp lower failed: {err:?}"));
    let mut host = BufferHost::default();
    let outcome =
        radix_mir_interpreter::run_entry_with_stats(&lowered.validated, &mut host).expect("clamp start failed");
    assert!(outcome.result.is_ok(), "clamp interpreter run failed: {:?}", outcome.result);
    assert_eq!(host.stdout_lines, vec!["true"; 19]);
}
