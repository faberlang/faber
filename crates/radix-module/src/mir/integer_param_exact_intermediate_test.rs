//! End-to-end MIR interpreter and CLIF-JIT execution proofs for exact intermediate
//! widening across `<signed I>` and `<unsigned U>` specializations (#12505).

#[cfg(feature = "mir-clif")]
use crate::driver::{Config, ModuleCompileRequest, Session, compile};
#[cfg(feature = "mir-clif")]
use crate::{ClifEngine, Output, Target};

const EXACT_PROGRAM: &str = r#"+++ toml
locale = "en"

+++ faber
fn midpoint<signed I>(I a, I b) → I {
    return (a + b) / 2
}

fn midpoint_u<unsigned U>(U a, U b) → U {
    return (a + b) / 2
}

fn neg_half<signed I>(I a) → I {
    return (-a) / 2
}

fn bitnot_rt<signed I>(I a) → I {
    return ∼ (∼ a)
}

fn bitnot_rt_u<unsigned U>(U a) → U {
    return ∼ (∼ a)
}

fn mul_div<signed I>(I a, I b, I c) → I {
    return (a * b * c) / (a * b)
}

fn cube_div<unsigned U>(U a) → U {
    return (a * a * a) / (a * a)
}

fn shift_rt<signed I>(I a) → I {
    return (a ⇐ 64) ⇒ 64
}

main {
    let i64 imin ← -9223372036854775808
    let i64 imax ← 9223372036854775807
    let i64 neg_one ← -1
    let u64 umax ← 18446744073709551615
    let u64 umax_m1 ← 18446744073709551614

    let i64 concrete_min ← ((imin + imin) / 2) ↦ i64
    let i64 concrete_max ← ((imax + imax) / 2) ↦ i64
    let i64 concrete_odd ← ((imin + neg_one) / 2) ↦ i64
    let u64 concrete_umax ← ((umax + umax) / 2) ↦ u64
    let u64 concrete_umax_m1 ← ((umax + umax_m1) / 2) ↦ u64

    assert midpoint(imin, imin) ≡ concrete_min
    assert midpoint(imax, imax) ≡ concrete_max
    assert midpoint(imin, neg_one) ≡ concrete_odd
    assert midpoint_u(umax, umax) ≡ concrete_umax
    assert midpoint_u(umax, umax_m1) ≡ concrete_umax_m1

    print midpoint(imin, imin)
    print midpoint(imax, imax)
    print midpoint(imin, neg_one)
    print neg_half(imin)
    print bitnot_rt(imin)
    print midpoint_u(umax, umax)
    print midpoint_u(umax, umax_m1)
    print bitnot_rt_u(umax)
    print midpoint(-128 ↦ i8, -128 ↦ i8)
    print midpoint(127 ↦ i8, 127 ↦ i8)
    print midpoint_u(255 ↦ u8, 255 ↦ u8)
    print midpoint(-2147483648 ↦ i32, -2147483648 ↦ i32)
    print midpoint(2147483647 ↦ i32, 2147483647 ↦ i32)
    print midpoint_u(4294967295 ↦ u32, 4294967295 ↦ u32)
    print mul_div(-2147483648 ↦ i32, -2147483648 ↦ i32, -2147483648 ↦ i32)
    print cube_div(4294967295 ↦ u32)
    print shift_rt(-128 ↦ i8)
}
"#;

const EXPECTED_LINES: &[&str] = &[
    "-9223372036854775808",
    "9223372036854775807",
    "-4611686018427387905",
    "4611686018427387904",
    "-9223372036854775808",
    "18446744073709551615",
    "18446744073709551614",
    "18446744073709551615",
    "-128",
    "127",
    "255",
    "-2147483648",
    "2147483647",
    "4294967295",
    "-2147483648",
    "4294967295",
    "-128",
];

const OVERFLOW_CASES: &[(&str, &str)] = &[
    (
        "signed_i64_max_plus_one",
        r#"+++ toml
locale = "en"

+++ faber
fn add<signed I>(I a, I b) → I {
    return a + b
}

main {
    let i64 imax ← 9223372036854775807
    let i64 one ← 1
    let i64 ? ← add(imax, one)
}
"#,
    ),
    (
        "signed_i64_min_minus_one",
        r#"+++ toml
locale = "en"

+++ faber
fn add<signed I>(I a, I b) → I {
    return a + b
}

main {
    let i64 imin ← -9223372036854775808
    let i64 neg_one ← -1
    let i64 ? ← add(imin, neg_one)
}
"#,
    ),
    (
        "unsigned_u64_max_plus_one",
        r#"+++ toml
locale = "en"

+++ faber
fn add_u<unsigned U>(U a, U b) → U {
    return a + b
}

main {
    let u64 umax ← 18446744073709551615
    let u64 one ← 1
    let u64 ? ← add_u(umax, one)
}
"#,
    ),
    (
        "unsigned_u64_zero_minus_one",
        r#"+++ toml
locale = "en"

+++ faber
fn sub_u<unsigned U>(U a, U b) → U {
    return a - b
}

main {
    let u64 zero ← 0
    let u64 one ← 1
    let u64 ? ← sub_u(zero, one)
}
"#,
    ),
    (
        "signed_i8_overflow",
        r#"+++ toml
locale = "en"

+++ faber
fn add<signed I>(I a, I b) → I {
    return a + b
}

main {
    let i8 ? ← add(127 ↦ i8, 1 ↦ i8)
}
"#,
    ),
];

#[cfg(feature = "interpreter")]
#[test]
fn integer_param_exact_intermediates_execute_on_interpreter() {
    let mut host = radix_mir_values::BufferHost::default();
    let session = crate::driver::Session::new(crate::driver::Config::default().with_dev_locale_root());
    crate::mir::run_source(&session, "integer_param_exact.fab", EXACT_PROGRAM, &mut host)
        .expect("MIR interpreter executes exact integer-param intermediates cleanly");
    let expected: Vec<String> = EXPECTED_LINES
        .iter()
        .map(|line| (*line).to_owned())
        .collect();
    assert_eq!(host.stdout_lines, expected);
}

#[cfg(feature = "interpreter")]
#[test]
fn integer_param_genuine_overflow_still_traps_on_interpreter() {
    let session = crate::driver::Session::new(crate::driver::Config::default().with_dev_locale_root());
    for (label, source) in OVERFLOW_CASES {
        let mut host = radix_mir_values::BufferHost::default();
        let err = crate::mir::run_source(&session, &format!("{label}.fab"), source, &mut host)
            .expect_err(&format!("{label}: genuine out-of-range result must still trap"));
        assert!(
            matches!(err, crate::mir::RunSourceError::Stepper(_)),
            "{label}: expected runtime stepper trap, got {err:?}"
        );
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn integer_param_exact_intermediates_execute_on_clif_jit() {
    const CHILD: &str = "RADIX_INTEGER_PARAM_EXACT_JIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(
            &session,
            "integer_param_exact.fab",
            EXACT_PROGRAM,
            ModuleCompileRequest::default(),
        );
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("CLIF JIT compilation failed: {:?}", result.diagnostics);
        };
        #[allow(unreachable_code)]
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::integer_param_exact_intermediate_test::integer_param_exact_intermediates_execute_on_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "rc={:?}\n{stderr}", child.status.code());
    let stdout = String::from_utf8_lossy(&child.stdout);
    let actual = stdout.split_once("running 1 test\n").unwrap().1;
    let expected = format!("{}\n", EXPECTED_LINES.join("\n"));
    assert_eq!(actual, expected, "CLIF JIT stdout mismatch");
}

#[cfg(feature = "mir-clif")]
#[test]
fn integer_param_genuine_overflow_still_traps_on_clif_jit() {
    const CHILD: &str = "RADIX_INTEGER_PARAM_OVERFLOW_JIT_CHILD";
    if let Some(selected) = std::env::var_os(CHILD) {
        let selected = selected.to_string_lossy();
        let (_, source) = OVERFLOW_CASES
            .iter()
            .find(|(label, _)| *label == selected.as_ref())
            .unwrap_or_else(|| panic!("unknown overflow case {selected}"));
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, &format!("{selected}.fab"), source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("{selected}: CLIF JIT compilation failed: {:?}", result.diagnostics);
        };
        #[allow(unreachable_code)]
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    for (label, _) in OVERFLOW_CASES {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::integer_param_exact_intermediate_test::integer_param_genuine_overflow_still_traps_on_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, label)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert_eq!(
            child.status.code(),
            Some(70),
            "{label}: expected exit 70 trap, stderr:\n{stderr}"
        );
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn i64_midpoint_extremes_corpus_case_matches_stdout_on_clif_jit() {
    const CORPUS_CASE: &str = include_str!("../../../../corpus/behavior/integer-param/i64-midpoint-extremes/main.fab");
    const CHILD: &str = "RADIX_I64_MIDPOINT_CORPUS_JIT_CHILD";

    let (_, after_faber) = CORPUS_CASE
        .split_once("+++ faber\n")
        .expect("corpus case declares a faber section");
    let (body, expected_stdout) = after_faber
        .split_once("\n+++ text stdout\n")
        .expect("corpus case declares a stdout section");

    if std::env::var_os(CHILD).is_some() {
        let dir = tempfile::tempdir().unwrap();
        let entry = dir.path().join("main.fab");
        std::fs::write(&entry, body).unwrap();
        let analysis =
            faber_cli::package::config_with_locale(crate::codegen::Target::MirClif, &entry, Some("en"), None).unwrap();
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            Some("en"),
            None,
            Default::default(),
            Some(analysis),
            radix_program::mir::DeviceSelection::Cpu,
            Default::default(),
            false,
            Default::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("JIT command returned");
    }

    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::integer_param_exact_intermediate_test::i64_midpoint_extremes_corpus_case_matches_stdout_on_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "rc={:?}\n{stderr}", child.status.code());
    let stdout = String::from_utf8_lossy(&child.stdout);
    let actual = stdout.split_once("running 1 test\n").unwrap().1;
    assert_eq!(actual, expected_stdout, "CLIF JIT corpus stdout mismatch");
}
