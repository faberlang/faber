//! Behavioural coverage for package MIR bind/check routes.

use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};
use super::*;
use radix_mir_values::BufferHost;
use radix_module::diagnostics::DiagnosticId;
use std::path::PathBuf;

fn package(label: &str, source: &str) -> (crate::test_support::TestDir, PathBuf) {
    let dir = crate::test_support::test_temp_dir(label);
    let entry = dir.join("main.fab");
    std::fs::write(&entry, source).expect("write package entry");
    (dir, entry)
}

#[test]
fn wide_space_queries_execute_exact_counts() {
    let axes = |n: usize| {
        (0..n)
            .map(|i| format!("    axis size a{i} ∈ 0 ‥ 4294967296\n"))
            .collect::<String>()
    };
    let source = format!(
        "space Four {{\n{four}}}\nspace ThirtyTwo {{\n{thirty_two}}}\n\
         space Restricted {{\n axis size x ∈ 0 ‥ 4\n with x ≺ 2\n }}\n\
         main {{\n let unsigned[129] a ← Four.capacity()\n let unsigned[129] b ← Four.length()\n\
         let unsigned[1025] c ← ThirtyTwo.capacity()\n let unsigned[1025] d ← ThirtyTwo.length()\n\
         print a\n print b\n print c\n print d\n print Four.rank()\n print Four.shape().length()\n print Restricted.length()\n }}\n",
        four = axes(4),
        thirty_two = axes(32),
    );
    let (_dir, entry) = package("wide-space-queries", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    let power = |n| {
        (0..n)
            .fold(handroll::Magnus::from_u128(1), |value, _| {
                value * handroll::Magnus::from_u128(2)
            })
            .to_string()
    };
    let a = power(128);
    let b = power(1024);
    assert_eq!(
        out.assert_ok(),
        &[
            a.as_str(),
            a.as_str(),
            b.as_str(),
            b.as_str(),
            "4",
            "4",
            "2"
        ]
    );
}

#[test]
fn mapping_space_queries_execute_exact_counts() {
    let source = r#"
space A { axis size x ∈ 0 ‥ 1024 }
space Small { axis size x ∈ 0 ‥ 3 }
space Bit { axis size x ∈ 0 ‥ 2 }
space Big = A → Bit
space Tiny = Small → Bit
main {
    let unsigned[1025] count ← Big.length()
    print count
    print Tiny.length()
    print Tiny.capacity()
}
"#;
    let (_dir, entry) = package("mapping-space-queries", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    let expected = (0..1024)
        .fold(handroll::Magnus::from_u128(1), |value, _| {
            value * handroll::Magnus::from_u128(2)
        })
        .to_string();
    assert_eq!(out.assert_ok(), &[expected.as_str(), "8", "8"]);
}

#[test]
fn unbounded_space_query_executes_beyond_static_width_limit() {
    let axes = (0..2048)
        .map(|i| format!("    axis size a{i} ∈ 0 ‥ 4294967296\n"))
        .collect::<String>();
    let source = format!(
        "space Huge {{\n{axes}}}\nmain {{\n let inf count ← Huge.capacity()\n print count\n print Huge.rank()\n}}\n"
    );
    let (_dir, entry) = package("unbounded-space-query", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    let expected = (0..2048)
        .fold(handroll::Magnus::from_u128(1), |value, _| {
            value * handroll::Magnus::from_u128(1_u128 << 32)
        })
        .to_string();
    assert_eq!(out.assert_ok(), &[expected.as_str(), "2048"]);
}

#[test]
fn deferred_wide_space_length_reports_traversal_limit() {
    let axes = (0..4)
        .map(|i| format!("    axis size a{i} ∈ 0 ‥ 4294967296\n"))
        .collect::<String>();
    let source = format!(
        "space Constrained {{\n{axes} with a0 ≡ 1\n}}\nmain {{\n print Constrained.length()\n}}\n"
    );
    let (_dir, entry) = package("deferred-wide-space-length", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        out.prepare_failed,
        "deferred length must not produce a guessed value: {out:?}"
    );
    assert!(
        out.stderr
            .contains("deferred space cardinality exceeds host traversal limits"),
        "{out:?}"
    );
}

#[test]
fn interpreted_bound_route_binds_host_arguments_before_calling_the_consumer() {
    let (_dir, entry) = package(
        "routes-interpreted-bound",
        "@ cli \"greet\"\n@ operand string name\nmain args args {\n    print args.name\n}\n",
    );
    let out =
        run_package_clif_jit(&ClifPackageRequest::entry(&entry).with_args(vec!["Ada".to_owned()]));
    assert_eq!(out.assert_ok(), &["Ada"]);
}

#[test]
fn interpreted_bound_route_keeps_immediate_cli_values_in_validated_mir() {
    let (_dir, entry) = package(
        "routes-interpreted-cli-validation",
        "@ cli \"greet\"\n@ operand string name\nmain args args { print args.name }\n",
    );
    let seams = crate::test_support::test_mir_seams();
    let mut host = BufferHost::with_argumenta(vec!["Ada".to_owned()]);
    with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &seams,
        |lowered, validated, _, _| {
            assert_eq!(validated.program(), lowered.validated.program());
            assert!(
                validated
                    .validation()
                    .interner
                    .as_interner()
                    .unwrap()
                    .strings()
                    .iter()
                    .any(|s| s == "Ada")
            );
            Ok(())
        },
    )
    .expect("prepare and validate concrete CLI input");
    let mut host = BufferHost::default();
    let result: Result<(), Vec<Diagnostic>> = with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &seams,
        |_, _, _, _| panic!("missing required argument must not reach callback"),
    );
    assert!(result.is_err());
}

#[test]
fn interpreted_bound_route_reports_analysis_and_mir_phase_timings() {
    let (_dir, entry) = package("routes-timed", "main { print \"timed\" }\n");
    let mut host = BufferHost::default();
    let timing = with_interpreted_bound_package_mir_with_timing(
        &Config::default(),
        &entry,
        &mut host,
        &crate::test_support::test_mir_seams(),
        |_lowered, _validated, _exit_code, _host, timing| Ok(timing),
    )
    .expect("source package preparation succeeds");
    assert!(timing.package_analysis_ns > 0);
    assert!(timing.mir_lowering_ns > 0);
}

#[test]
fn interpreted_lowered_route_exposes_analysis_and_mir_timings() {
    let (_dir, entry) = package("routes-lowered-timed", "main { print \"timed\" }\n");
    let timing = with_interpreted_lowered_package_mir_with_timing(
        &Config::default(),
        &entry,
        &[],
        &crate::test_support::test_mir_seams(),
        |_lowered, timing| timing,
    )
    .expect("source package preparation succeeds");
    assert!(timing.package_analysis_ns > 0);
    assert!(timing.mir_lowering_ns > 0);
}

#[test]
fn interpreted_bound_route_refuses_missing_required_cli_operands() {
    let (_dir, entry) = package(
        "routes-interpreted-missing-operand",
        "@ cli \"greet\"\n@ operand string name\nmain args args {\n    print args.name\n}\n",
    );
    let mut host = BufferHost::default();
    let mut callback_called = false;
    let result = with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &crate::test_support::test_mir_seams(),
        |_lowered, _validated, _exit_code, _host| {
            callback_called = true;
            Ok(())
        },
    );
    assert!(result.is_err());
    assert!(
        !callback_called,
        "invalid argv must fail before consumer execution"
    );
}

const EVM_CONTRACT: &str = r#"
@ contract { target = "evm" }
class Arithmetic {
    @ public
    fn add(signed a, signed b) → signed { return a + b }
}
main { print 7 }
"#;

fn assert_contract_target_mismatch(diagnostics: &[Diagnostic]) {
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::ContractTargetMismatch)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "required" && arg.value == "evm")
        }),
        "expected contract environment refusal: {diagnostics:?}"
    );
}

#[test]
fn contract_execution_requirement_is_enforced_at_package_bind_preparation() {
    let (_dir, entry) = package("routes-contract-environment", EVM_CONTRACT);
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default();
    let mut host = BufferHost::default();
    let diagnostics =
        with_interpreted_bound_package_mir(&config, &entry, &mut host, &seams, |_, _, _, _| Ok(()))
            .expect_err("an EVM contract cannot execute on a host route");
    assert_contract_target_mismatch(&diagnostics);
}

#[test]
fn contract_execution_requirement_is_enforced_in_native_process_mode() {
    let (_dir, entry) = package("routes-contract-native-process", EVM_CONTRACT);
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default();
    let diagnostics =
        with_native_lowered_package_mir_and_help(&config, &entry, &seams, |_, _, _| ())
            .expect_err("an EVM contract cannot execute in native-process mode");
    assert_contract_target_mismatch(&diagnostics);
}

#[test]
fn contract_metadata_survives_generic_package_check_and_mir_inspection() {
    for source in [
        EVM_CONTRACT.to_owned(),
        EVM_CONTRACT.replace("@ contract { target = \"evm\" }\n", ""),
    ] {
        let (_dir, entry) = package("routes-contract-inspection", &source);
        let seams = crate::test_support::test_mir_seams();
        let config = Config::default();
        crate::analyze::analyze_package(&config, &entry, &seams.analysis)
            .unwrap_or_else(|errors| panic!("generic checking retains class metadata: {errors:?}"));
        with_check_lowered_package_mir(&config, &entry, &seams, |_| ())
            .unwrap_or_else(|errors| panic!("check --lower is inspection: {errors:?}"));
        with_lowered_package_mir(&config, &entry, &seams, |_| ())
            .unwrap_or_else(|errors| panic!("a target probe is inspection: {errors:?}"));
    }
}

#[test]
fn contract_execution_requirement_is_enforced_before_test_linking() {
    let (_dir, entry) = package("routes-contract-test-link", EVM_CONTRACT);
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default();
    let package = crate::analyze::analyze_package(&config, &entry, &seams.analysis)
        .expect("generic package analysis");
    let scope = TestPackageScope::for_program(&package, Vec::new());
    let diagnostics = with_linked_test_package_mir(package, &scope, &config, &seams, |_, _| ())
        .expect_err("test execution cannot ignore an EVM environment");
    assert_contract_target_mismatch(&diagnostics);
}

#[test]
fn policy_float_extrema_and_math_methods_check_and_lower() {
    let source = concat!(
        "main {\n",
        "    let trapping<f32> y ← 1.5\n",
        "    let trapping<f32> z ← 2.5\n",
        "    print y.maximum(z)\n",
        "    print y.minimum(z)\n",
        "    print y ⊔ z\n",
        "    print y ⊓ z\n",
        "    print y.sqrt()\n",
        "    print y.abs()\n",
        "    let saturating<f32> a ← 1.5\n",
        "    let saturating<f32> b ← 2.5\n",
        "    print a.maximum(b)\n",
        "    print a ⊓ b\n",
        "    print a.sqrt()\n",
        "    let trapping<f64> w ← 2.25\n",
        "    print w.maximum(3.5)\n",
        "    print w.minimum(3.5)\n",
        "}\n",
    );
    let (_dir, entry) = package("routes-policy-float-math", source);
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default();
    with_check_lowered_package_mir(&config, &entry, &seams, |_| ())
        .unwrap_or_else(|errors| panic!("policy-float cell math checks and lowers: {errors:?}"));
}

#[test]
fn wide_space_runtime_lookup_round_trip() {
    let axes = (0..32)
        .map(|i| format!("    axis size a{i} ∈ 0 ‥ 4294967296\n"))
        .collect::<String>();
    let count = (0..32).fold(handroll::Magnus::from_u128(1), |value, _| {
        value * handroll::Magnus::from_u128(1_u128 << 32)
    });
    let last = (&count - &handroll::Magnus::from_u128(1)).to_string();
    let source = format!(
        "space Huge {{\n{axes}}}\n\
         space Small {{ axis size a ∈ 0 ‥ 8\n axis size b ∈ 0 ‥ 8\n axis size c ∈ 0 ‥ 8\n axis size d ∈ 0 ‥ 8\n }}\n\
         space Four {{ axis size a ∈ 0 ‥ 4294967296\n axis size b ∈ 0 ‥ 4294967296\n axis size c ∈ 0 ‥ 4294967296\n axis size d ∈ 0 ‥ 4294967296\n }}\n\
         fn compare(unsigned[129] n) {{\n let _ a ← Small[n]\n let _ b ← Four[n]\n\
         assert a.a ≡ b.a\n assert a.b ≡ b.b\n assert a.c ≡ b.c\n assert a.d ≡ b.d\n\
         print Small.ordinal(a)\n print Four.ordinal(b)\n }}\n\
         fn probe(unsigned[1025] n) {{\n\
         let _ p ← Huge[n]\n\
         let unsigned[1024] ord ← Huge.ordinal(p)\n\
         print p.a27\n print p.a31\n print ord\n print Huge.indices(p)[27]\n }}\n\
         main {{\n probe(0)\n let unsigned[1025] n ← 340282366920938463463374607431768211461\n probe(n)\n probe({last})\n print Huge.capacity()\n compare(5)\n let _ fixed ← Four[340282366920938463463374607431768211455]\n print Four.ordinal(fixed)\n }}\n"
    );
    let (_dir, entry) = package("wide-space-lookup", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "0",
            "0",
            "0",
            "0",
            "1",
            "5",
            "340282366920938463463374607431768211461",
            "1",
            "4294967295",
            "4294967295",
            last.as_str(),
            "4294967295",
            count.to_string().as_str(),
            "5",
            "5",
            "340282366920938463463374607431768211455"
        ]
    );
    let out_of_bounds = format!(
        "space Huge {{\n{axes}}}\nfn probe(unsigned[1025] n) {{\n let _ p ← Huge[n]\n print p.a0\n }}\nmain {{ probe(Huge.capacity()) }}\n"
    );
    let (_dir, entry) = package("wide-space-one-past", &out_of_bounds);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "one past the end must trap at execution: {out:?}"
    );
}

#[test]
fn empty_space_lookup_traps_at_runtime() {
    let source = "space Empty { axis size x ∈ 0 ‥ 0 }\n\
        fn probe(signed i) {\n let _ p ← Empty[i]\n print p.x\n }\n\
        main { probe(0) }\n";
    let (_dir, entry) = package("empty-space-lookup", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "empty lookup must trap during execution: {out:?}"
    );
}

#[test]
fn filtered_space_compact_ordinal_skips_hole() {
    let source = "space Grid {\n\
        axis size x ∈ [2, 4, 8]\n\
        axis size y ∈ [1, 3, 4]\n\
        without x ≡ 4 and y ≡ 3\n\
        }\n\
        fn probe(signed i) {\n\
        let _ p ← Grid[i]\n\
        print p.x\n print p.y\n print Grid.ordinal(p)\n\
        print Grid.indices(p)[0]\n print Grid.indices(p)[1]\n\
        }\n\
        main { probe(4) }\n";
    let (_dir, entry) = package("filtered-space-ordinal", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["4", "4", "4", "1", "2"]);
}

#[test]
fn wide_space_negative_ordinal_traps() {
    let axes = (0..4)
        .map(|i| format!("    axis size a{i} ∈ 0 ‥ 4294967296\n"))
        .collect::<String>();
    let source = format!(
        "space Wide {{\n{axes}}}\n\
         fn probe(inf n) {{\n let _ p ← Wide[n]\n print p.a0\n }}\n\
         main {{ probe(-1) }}\n"
    );
    let (_dir, entry) = package("wide-space-negative", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "a negative ordinal must trap at execution: {out:?}"
    );
}

#[test]
fn wide_filtered_space_ordinal_skips_hole() {
    let source = "space Grid {\n\
        axis size a ∈ 0 ‥ 4294967296\n\
        axis size b ∈ 0 ‥ 4294967296\n\
        axis size c ∈ 0 ‥ 4294967296\n\
        without a ≡ 0 and b ≡ 0 and c ≡ 1\n\
        }\n\
        fn probe(inf i) {\n\
        let _ p ← Grid[i]\n\
        print p.a\n print p.b\n print p.c\n\
        print Grid.ordinal(p)\n\
        print Grid.indices(p)[2]\n\
        }\n\
        main {\n probe(0)\n probe(1)\n probe(2)\n }\n";
    let (_dir, entry) = package("wide-filtered-space-ordinal", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "0", "0", "0", "0", "0", "0", "0", "2", "1", "2", "0", "0", "3", "2", "3",
        ]
    );
    let over_budget = "space Grid {\n\
        axis size a ∈ 0 ‥ 4294967296\n\
        axis size b ∈ 0 ‥ 4294967296\n\
        axis size c ∈ 0 ‥ 4294967296\n\
        without a ≡ 0 and b ≡ 0 and c ≡ 1\n\
        }\n\
        fn probe(inf i) {\n let _ p ← Grid[i]\n print p.c\n }\n\
        main { probe(100000) }\n";
    let (_dir, entry) = package("wide-filtered-space-budget", over_budget);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "wide filtered lookup over budget must trap at execution: {out:?}"
    );
    let one_past = "space Grid {\n\
        axis size a ∈ 0 ‥ 4294967296\n\
        axis size b ∈ 0 ‥ 4294967296\n\
        axis size c ∈ 0 ‥ 4294967296\n\
        without a ≡ 0 and b ≡ 0 and c ≡ 1\n\
        }\n\
        fn probe(inf i) {\n let _ p ← Grid[i]\n print p.c\n }\n\
        main { probe(Grid.capacity()) }\n";
    let (_dir, entry) = package("wide-filtered-space-one-past", one_past);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "wide filtered lookup past capacity must trap at execution: {out:?}"
    );
    let ordinal_over_budget = "space Grid {\n\
        axis size a ∈ 0 ‥ 4294967296\n\
        axis size b ∈ 0 ‥ 4294967296\n\
        axis size c ∈ 0 ‥ 4294967296\n\
        without a ≡ 0 and b ≡ 0 and c ≡ 1\n\
        }\n\
        main {\n let point<Grid> p ← point<Grid> { a ← 0, b ← 0, c ← 70000 }\n print Grid.ordinal(p)\n }\n";
    let (_dir, entry) = package("wide-filtered-ordinal-budget", ordinal_over_budget);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "wide filtered ordinal past budget must trap at execution: {out:?}"
    );
    let empty_wide = "space EmptyWide {\n\
        axis size a ∈ 0 ‥ 4294967296\n\
        axis size b ∈ 0 ‥ 4294967296\n\
        with false\n\
        }\n\
        fn probe(inf i) {\n let _ p ← EmptyWide[i]\n print p.a\n }\n\
        main { probe(0) }\n";
    let (_dir, entry) = package("wide-filtered-empty", empty_wide);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "constantly-empty wide filtered lookup must trap at execution: {out:?}"
    );
}

#[test]
fn wide_single_axis_extent_round_trip() {
    let source = "space U {\n\
        axis unsigned x ∈ 0 ‥ 18446744073709551615\n\
        }\n\
        space S {\n\
        axis signed x ∈ -9223372036854775808 ‥ 9223372036854775807\n\
        }\n\
        space Filtered {\n\
        axis unsigned x ∈ 0 ‥ 9223372036854775809\n\
        axis size y ∈ 0 ‥ 4\n\
        without x ≡ 0 and y ≡ 1\n\
        }\n\
        fn probe_u(unsigned[65] i) {\n\
        let _ p ← U[i]\n\
        print p.x\n\
        print U.ordinal(p)\n\
        }\n\
        fn probe_s(unsigned[65] i) {\n\
        let _ p ← S[i]\n\
        print p.x\n\
        print S.ordinal(p)\n\
        }\n\
        fn probe_f(inf i) {\n\
        let _ p ← Filtered[i]\n\
        print p.x\n print p.y\n\
        print Filtered.ordinal(p)\n\
        print Filtered.indices(p)[1]\n\
        }\n\
        main {\n\
        probe_u(0)\n\
        probe_u(9223372036854775808)\n\
        probe_u(18446744073709551614)\n\
        print U.indices(U[5])[0]\n\
        probe_s(0)\n\
        probe_s(9223372036854775808)\n\
        probe_s(18446744073709551614)\n\
        probe_f(1)\n\
        probe_f(3)\n\
        }\n";
    let (_dir, entry) = package("wide-single-axis-extent", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "0",
            "0",
            "9223372036854775808",
            "9223372036854775808",
            "18446744073709551614",
            "18446744073709551614",
            "5",
            "-9223372036854775808",
            "0",
            "0",
            "9223372036854775808",
            "9223372036854775806",
            "18446744073709551614",
            "0",
            "2",
            "1",
            "2",
            "1",
            "0",
            "3",
            "0",
        ]
    );
    let out_of_range = "space U { axis unsigned x ∈ 0 ‥ 18446744073709551615 }\n\
        fn probe(unsigned[65] i) { let _ p ← U[i]\n print p.x\n }\n\
        main { probe(18446744073709551615) }\n";
    let (_dir, entry) = package("wide-single-axis-one-past", out_of_range);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "single-axis extent one past must trap at execution: {out:?}"
    );
    let negative = "space U { axis unsigned x ∈ 0 ‥ 18446744073709551615 }\n\
        fn probe(inf i) { let _ p ← U[i]\n print p.x\n }\n\
        main { probe(-1) }\n";
    let (_dir, entry) = package("wide-single-axis-negative", negative);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70) && !out.stderr.is_empty(),
        "single-axis negative ordinal must trap at execution: {out:?}"
    );
    let indices_overflow = "space U { axis unsigned x ∈ 0 ‥ 18446744073709551615 }\n\
        fn probe(unsigned[65] i) { print U.indices(U[i])[0]\n }\n\
        main { probe(9223372036854775808) }\n";
    let (_dir, entry) = package("wide-single-axis-indices-overflow", indices_overflow);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(65) && out.stderr.contains("ERR017"),
        "indices beyond i64::MAX must trap instead of wrapping: {out:?}"
    );
}

#[test]
fn mapping_points_execute_selection_application_and_inverse() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
fn probe(point<Logic> f) {
    print Logic.ordinal(f)
    print f(Bit[0]).value
    print f(Bit[1]).value
}
main {
    probe(Logic[0])
    probe(Logic[1])
    probe(Logic[2])
    probe(Logic[3])
}
"#;
    let (_dir, entry) = package("mapping-point-application", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "0", "false", "false", "1", "false", "true", "2", "true", "false", "3", "true", "true"
        ]
    );
}

#[test]
fn mapping_points_wide_nested_refined_and_empty() {
    let high = (0..1023).fold(handroll::Magnus::from_u128(1), |n, _| {
        n * handroll::Magnus::from_u128(2)
    }) + handroll::Magnus::from_u128(1);
    let source = format!(
        r#"
space Bit {{ axis bool value ∈ [false, true] }}
space Logic = Bit → Bit
space Nested = Bit → Logic
space Inputs {{ axis size x ∈ [0, 1, 2] }}
space Valid = Inputs {{ without x ≡ 1 }}
space Mask = Valid → Bit
space Empty {{ axis size x ∈ 0 ‥ 0 }}
space EmptyMap = Empty → Bit
space HugeAddress {{ axis size i ∈ 0 ‥ 131072 }}
space Huge = HugeAddress → Bit
space EmptyHuge = Empty → Huge
space Address {{ axis size i ∈ 0 ‥ 1024 }}
space Register = Address → Bit
main {{
    let point<Nested> nested ← Nested[9]
    print nested(Bit[0])(Bit[1]).value
    print nested(Bit[1])(Bit[1]).value
    let point<Mask> mask ← Mask[2]
    print mask(Valid[0]).value
    print mask(Valid[1]).value
    let point<EmptyMap> empty ← EmptyMap[0]
    print EmptyMap.ordinal(empty)
    let point<EmptyHuge> empty_huge ← EmptyHuge[0]
    print EmptyHuge.ordinal(empty_huge)
    let point<Huge> huge_small ← Huge[1]
    print Huge.ordinal(huge_small)
    let point<Register> small ← Register[1]
    print small(Address[0]).value
    print small(Address[1023]).value
    let unsigned[1024] n ← {high}
    let point<Register> wide ← Register[n]
    print wide(Address[0]).value
    print wide(Address[1023]).value
    print Register.ordinal(wide)
}}
"#
    );
    let (_dir, entry) = package("mapping-points-wide-nested", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "false",
            "true",
            "true",
            "false",
            "0",
            "0",
            "1",
            "false",
            "true",
            "true",
            "true",
            high.to_string().as_str()
        ]
    );
}

#[test]
fn mapping_points_three_inputs_and_bounds() {
    let prefix = r#"
space Bit { axis bool value ∈ [false, true] }
space Pixel { axis size index ∈ 0 ‥ 3 }
space Picture = Pixel → Bit
fn probe(point<Picture> p) {
    print Picture.ordinal(p)
    print p(Pixel[0]).value
    print p(Pixel[1]).value
    print p(Pixel[2]).value
}
"#;
    let calls = (0..8)
        .map(|n| format!("probe(Picture[{n}])\n"))
        .collect::<String>();
    let source = format!("{prefix}\nmain {{\n{calls}}}\n");
    let (_dir, entry) = package("mapping-points-three-inputs", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    let expected = (0..8)
        .flat_map(|n| {
            [
                n.to_string(),
                (n & 4 != 0).to_string(),
                (n & 2 != 0).to_string(),
                (n & 1 != 0).to_string(),
            ]
        })
        .collect::<Vec<_>>();
    assert_eq!(out.assert_ok(), expected.as_slice());

    for bad in [-1, 8] {
        let source =
            format!("{prefix}\nfn bad(signed n) {{ probe(Picture[n]) }}\nmain {{ bad({bad}) }}\n");
        let (_dir, entry) = package("mapping-points-bounds", &source);
        let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
        assert!(
            !out.prepare_failed && out.exit_code != Some(0),
            "out-of-bounds must trap at execution: {out:?}"
        );
    }
}

#[test]
fn mapping_points_wide_domain_and_codomain() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Wide96 {
    axis unsigned a ∈ 0 ‥ 4294967296
    axis unsigned b ∈ 0 ‥ 4294967296
    axis unsigned c ∈ 0 ‥ 4294967296
}

space Wide128 {
    axis unsigned a ∈ 0 ‥ 4294967296
    axis unsigned b ∈ 0 ‥ 4294967296
    axis unsigned c ∈ 0 ‥ 4294967296
    axis unsigned d ∈ 0 ‥ 4294967296
}
space Map96 = Wide96 → Bit
space Map128 = Wide128 → Bit
space Reverse = Bit → Wide128
main {
    let unsigned[96] last96 ← 79228162514264337593543950335
    let unsigned[128] last128 ← 340282366920938463463374607431768211455
    let point<Map96> f96 ← Map96[1]
    let point<Map128> f128 ← Map128[1]
    print f96(Wide96[0]).value
    print f96(Wide96[last96]).value
    print f128(Wide128[0]).value
    print f128(Wide128[last128]).value
    let point<Reverse> reverse ← Reverse[last128]
    print reverse(Bit[0]).d
    print reverse(Bit[1]).a
    print reverse(Bit[1]).d
}
"#;
    let (_dir, entry) = package("mapping-points-wide-input-output", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "false",
            "true",
            "false",
            "true",
            "0",
            "4294967295",
            "4294967295"
        ]
    );
}

#[test]
fn mapping_iteration_visits_ordinals_in_order() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Pixel { axis size x ∈ 0 ‥ 3 }
space Image = Pixel → Bit
main {
    for from Image let image {
        print Image.ordinal(image)
        print image(Pixel[0]).value
        print image(Pixel[1]).value
        print image(Pixel[2]).value
    }
    let signed lit ← reduce via sum from Image let image {
        return (image(Pixel[0]).value ✓ 1 ✗ 0) + (image(Pixel[1]).value ✓ 1 ✗ 0) + (image(Pixel[2]).value ✓ 1 ✗ 0)
    }
    print lit
}

"#;
    let (_dir, entry) = package("mapping-iteration", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "0", "false", "false", "false", "1", "false", "false", "true", "2", "false", "true",
            "false", "3", "false", "true", "true", "4", "true", "false", "false", "5", "true",
            "false", "true", "6", "true", "true", "false", "7", "true", "true", "true", "12",
        ]
    );
}

#[test]
fn mapping_iteration_empty_filtered_product_and_nested() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Empty { axis size x ∈ 0 ‥ 1 with x ≻ 0 }
space Input { axis size x ∈ 0 ‥ 3 with x ≢ 1 }
space NoMaps = Bit → Empty
space EmptyMap = Empty → Bit
space Filtered = Input → Bit
space OtherBit { axis bool other ∈ [false, true] }
space Pair = Bit × OtherBit
space Product = Pair → Bit
space Logic = Bit → Bit
space Nested = Bit → Logic
main {
    mut signed count ← 0
    for from NoMaps let f { count ← count + 1 }
    print count
    let signed zero_count ← reduce via count from NoMaps let f { return true }
    print zero_count
    for from EmptyMap let f { count ← count + 1 }
    print count
    let signed one_count ← reduce via count from EmptyMap let f { return true }
    print one_count
    for from Filtered let f { count ← count + 1 }
    print count
    for from Product let f { count ← count + 1 }
    print count
    for from Nested let f { count ← count + 1 }
    print count
}
"#;
    let (_dir, entry) = package("mapping-iteration-boundaries", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["0", "0", "1", "1", "5", "21", "37"]);
}

#[test]
fn mapping_iteration_rejects_host_counter_overflow() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Input { axis size x ∈ 0 ‥ 64 }
space Huge = Input → Bit
main {
    for from Huge let f { print 1 }
}
"#;
    let (_dir, entry) = package("mapping-iteration-limit", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(
        out.prepare_failed,
        "oversized traversal must be refused: {out:?}"
    );
    assert!(
        out.stderr
            .contains("mapping traversal requires an exact count within the host index limit"),
        "{out:?}"
    );
}

#[test]
fn mapping_iteration_refuses_coordinate_and_destructuring_binders() {
    for (label, head) in [
        ("mapping-iteration-coordinate", "at [i] let f"),
        ("mapping-iteration-pattern", "let [f]"),
    ] {
        let source = format!(
            r#"
space Bit {{ axis bool value ∈ [false, true] }}
space Logic = Bit → Bit
main {{
    for from Logic {head} {{ print 1 }}
}}
"#
        );
        let (_dir, entry) = package(label, &source);
        let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
        assert!(
            out.prepare_failed,
            "unsupported mapping binder must be refused: {out:?}"
        );
        assert!(
            !out.stderr.is_empty(),
            "refusal must carry a diagnostic: {out:?}"
        );
    }
}

#[test]
fn mapping_closures_match_indexed_points_across_calls_and_returns() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
fn forward(point<Logic> f) → point<Logic> ∴ f
fn flip() → point<Logic> {
    return fn (point<Bit> x) ∴ when x.value then Bit[0] else Bit[1]
}
fn observe(point<Logic> f) {
    print f(Bit[0]).value
    print f(Bit[1]).value
}
fn ordinary((signed) capture → signed f, signed n) → signed ∴ f(n)
main {
    let point<Logic> indexed ← Logic[2]
    let point<Logic> closure ← fn (point<Bit> x) ∴ when x.value then Bit[0] else Bit[1]
    observe(forward(indexed))
    observe(forward(closure))
    observe(forward(flip()))
    let signed bias ← 5
    print ordinary(fn (signed n) capture → signed ∴ n + bias, 7)
}
"#;
    let (_dir, entry) = package("mapping-closure-calls-and-returns", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &["true", "false", "true", "false", "true", "false", "12"]
    );
}

#[test]
fn mapping_closures_apply_on_large_domain_without_materializing_mapping() {
    let source = r#"
space Line { axis size x ∈ 0 ‥ 4294967296 }
space Transform = Line → Line
fn forward(point<Transform> f) → point<Transform> ∴ f
fn identity() → point<Transform> {
    return fn (point<Line> x) ∴ x
}
fn zero() → point<Transform> {
    return fn (point<Line> x) ∴ Line[0]
}
fn read(point<Transform> f, point<Line> x) → unsigned ∴ f(x).x
main {
    let point<Transform> id ← forward(identity())
    let point<Transform> constant ← forward(zero())
    print read(id, Line[0])
    print read(id, Line[4294967295])
    print read(constant, Line[0])
    print read(constant, Line[4294967295])
}
"#;
    let (_dir, entry) = package("mapping-closure-large-domain", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["0", "4294967295", "0", "0"]);
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let types = lowered.validated.validation().types.as_table();
            let mut tags = Vec::new();
            for statement in lowered
                .validated
                .program()
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .flat_map(|block| &block.statements)
            {
                let radix_mir::MirStatementKind::Construct { aggregate, .. } = &statement.kind
                else {
                    continue;
                };
                let radix_types::Type::Point(space) = types.get(aggregate.ty.semantic_id()) else {
                    continue;
                };
                if radix_hir::mapping_closure::mapping_operands(space, types).is_none() {
                    continue;
                }
                let radix_mir::MirAggregateFields::Ordered(fields) = &aggregate.fields else {
                    panic!("mapping point has non-positional storage: {aggregate:?}");
                };
                assert_eq!(
                    fields.len(),
                    2,
                    "mapping point must remain compact: {aggregate:?}"
                );
                if let radix_mir::MirAggregateItem::Operand(radix_mir::MirOperand::Constant(
                    radix_mir::MirConstant::Int(tag),
                )) = &fields[0]
                {
                    tags.push(*tag);
                }
            }
            assert!(
                tags.contains(&1) && tags.contains(&2),
                "missing identity or constant mapping: {tags:?}"
            );
        },
    )
    .expect("inspect large mapping MIR");
}

#[test]
fn mapping_closure_rejects_captures_and_unproved_results() {
    for expression in [
        "fn (point<Bit> x) ∴ captured",
        "fn (point<Bit> x) ∴ Bit[2]",
        "fn (point<Bit> x) → point<Other> ∴ Bit[0]",
    ] {
        let source = format!(
            r#"
space Bit {{ axis bool value ∈ [false, true] }}
space Other {{ axis bool value ∈ [false, true] }}
space Logic = Bit → Bit
main {{
    let point<Bit> captured ← Bit[0]
    let point<Logic> f ← {expression}
    print f(Bit[0]).value
}}
"#
        );
        let (_dir, entry) = package("mapping-closure-refused", &source);
        let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
        assert!(
            out.prepare_failed,
            "accepted unproved mapping closure: {expression}: {out:?}"
        );
        assert!(
            out.stderr.contains("E2040"),
            "missing totality diagnostic: {out:?}"
        );
    }
}

#[test]
fn mapping_closure_identity_widens_refined_domain() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space TrueBit = Bit { without value ≡ false }
space Widen = TrueBit → Bit
main {
    let point<Widen> identity ← fn (point<TrueBit> x) ∴ x
    print identity(TrueBit[0]).value
}
"#;
    let (_dir, entry) = package("mapping-closure-refined-identity", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["true"]);
}

#[test]
fn mapping_closure_wide_domain_keys_execute_once() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Wide64 {
    axis unsigned a ∈ 0 ‥ 4294967296
    axis unsigned b ∈ 0 ‥ 4294967296
}
space Wide96 {
    axis unsigned a ∈ 0 ‥ 4294967296
    axis unsigned b ∈ 0 ‥ 4294967296
    axis unsigned c ∈ 0 ‥ 4294967296
}
space Wide128 {
    axis unsigned a ∈ 0 ‥ 4294967296
    axis unsigned b ∈ 0 ‥ 4294967296
    axis unsigned c ∈ 0 ‥ 4294967296
    axis unsigned d ∈ 0 ‥ 4294967296
}
space Map64 = Wide64 → Bit
space Map96 = Wide96 → Bit
space Map128 = Wide128 → Bit
space Unit {}
space UnitMap = Unit → Bit
fn key96() → point<Wide96> {
    print 96
    return Wide96[0]
}
main {
    let point<Map64> f64 ← fn (point<Wide64> x) ∴ Bit[1]
    let point<Map96> f96 ← fn (point<Wide96> x) ∴ Bit[1]
    let point<Map128> f128 ← fn (point<Wide128> x) ∴ Bit[1]
    let point<Map128> indexed ← Map128[0]
    let point<UnitMap> unit ← fn (point<Unit> x) ∴ Bit[1]
    print f64(Wide64[0]).value
    print f96(key96()).value
    print f128(Wide128[0]).value
    assert f128(Wide128[0]).value
    print indexed(Wide128[0]).value
    print unit(Unit[0]).value
}
"#;
    let (_dir, entry) = package("mapping-closure-wide-domain", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &["true", "96", "true", "true", "false", "true"]
    );
}

#[test]
fn mapping_closure_inverse_canonical_and_bounded() {
    let prefix = r#"
space Bit { axis bool value ∈ [false, true] }
space Logic = Bit → Bit
space Meta = Logic → Bit
space Holes { axis bool value ∈ [false, true] axis signed n ∈ [0, 1, 2] without n ≡ 1 }
space HoleMap = Holes → Bit
space Empty { axis bool value ∈ [false, true] without true }
space EmptyMap = Empty → Bit
space Large { axis signed value ∈ 0 … 299 }
space LargeMap = Large → Bit
space All { axis size value ∈ [0, 1, 2] }
space Valid = All { without value ≡ 1 }
space Widen = Valid → All
space Wide96 {
    axis unsigned a ∈ 0 ‥ 4294967296
    axis unsigned b ∈ 0 ‥ 4294967296
    axis unsigned c ∈ 0 ‥ 4294967296
}
space WideMap = Wide96 → Bit
space Unit {}
space UnitMap = Unit → Bit
fn key96() → point<Wide96> {
    print 96
    return Wide96[0]
}
"#;
    let source = format!(
        r#"{prefix}
main {{
    let point<Logic> f ← fn (point<Bit> x) ∴ Bit[0]
    let point<Logic> i ← fn (point<Bit> x) ∴ x
    let point<Logic> n ← fn (point<Bit> x) ∴ when x.value then Bit[0] else Bit[1]
    let point<Logic> m ← fn (point<Bit> x) ∴ when ¬x.value then Bit[1] else Bit[0]
    let point<Logic> t ← fn (point<Bit> x) ∴ Bit[1]
    print Logic.ordinal(f)
    print Logic.ordinal(i)
    print Logic.ordinal(n)
    print Logic.ordinal(m)
    print Logic.ordinal(t)
    let point<Meta> meta ← Meta[2]
    print meta(n).value
    print meta(Logic[2]).value
    let point<Logic> recovered ← Logic[Logic.ordinal(n)]
    print recovered(Bit[0]).value ≡ n(Bit[0]).value
    print recovered(Bit[1]).value ≡ n(Bit[1]).value
    let point<HoleMap> h ← fn (point<Holes> x) ∴ when x.value then Bit[1] else Bit[0]
    print HoleMap.ordinal(h)
    let point<EmptyMap> e ← fn (point<Empty> x) ∴ Bit[1]
    print EmptyMap.ordinal(e)
    let point<LargeMap> large ← fn (point<Large> x) ∴ Bit[1]
    print large(Large[299]).value
    let point<LargeMap> indexed ← LargeMap[0]
    print LargeMap.ordinal(indexed)
    let point<Widen> identity ← fn (point<Valid> x) ∴ x
    print Widen.ordinal(identity)
    let point<WideMap> wide ← fn (point<Wide96> x) ∴ Bit[1]
    let point<WideMap> wide_indexed ← WideMap[1]
    let unsigned[96] last ← 79228162514264337593543950335
    print wide(key96()).value
    print wide_indexed(Wide96[0]).value
    print wide_indexed(Wide96[last]).value
    let point<UnitMap> unit ← UnitMap[1]
    print unit(Unit[0]).value
}}
"#
    );
    let (_dir, entry) = package("mapping-closure-inverse", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "0", "1", "2", "2", "3", "true", "true", "true", "true", "3", "0", "true", "0", "2",
            "96", "true", "false", "true", "true"
        ]
    );
    let source = format!(
        r#"{prefix}
main {{
    let point<LargeMap> large ← fn (point<Large> x) ∴ Bit[1]
    print LargeMap.ordinal(large)
}}
"#
    );
    let (_dir, entry) = package("mapping-closure-inverse-budget", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(!out.prepare_failed && out.exit_code != Some(0), "{out:?}");
    assert!(
        out.stderr
            .contains("mapping ordinal: closure evaluation exceeds"),
        "{out:?}"
    );
    let source = format!(
        r#"{prefix}
space HugeMeta = LargeMap → Bit
main {{
    let point<HugeMeta> meta ← HugeMeta[0]
    print meta(LargeMap[0]).value
}}
"#
    );
    let (_dir, entry) = package("mapping-key-large-indexed", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["false"]);
    let source = format!(
        r#"{prefix}
space HugeMeta = LargeMap → Bit
main {{
    let point<LargeMap> large ← fn (point<Large> x) ∴ Bit[1]
    let point<HugeMeta> meta ← HugeMeta[0]
    print meta(large).value
}}
"#
    );
    let (_dir, entry) = package("mapping-key-inverse-budget", &source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(!out.prepare_failed && out.exit_code != Some(0), "{out:?}");
    assert!(
        out.stderr
            .contains("mapping ordinal: closure evaluation exceeds"),
        "{out:?}"
    );
}

#[test]
fn mapping_points_oversized_codomain_small_ordinals() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Address { axis size i ∈ 0 ‥ 131072 }
space Image = Address → Bit
space Outer = Bit → Image
space Logic = Bit → Bit
space ByLogic = Logic → Image
fn read(point<Outer> value) {
    print value(Bit[0])(Address[131071]).value
    print value(Bit[1])(Address[131071]).value
}
main {
    let point<Outer> zero ← Outer[0]
    let point<Outer> one ← Outer[1]
    read(zero)
    read(one)
    let unsigned[64] max ← 18446744073709551615
    let point<Outer> edge ← Outer[max]
    print edge(Bit[0])(Address[131071]).value
    print edge(Bit[1])(Address[131071]).value
    print edge(Bit[1])(Address[131008]).value
    print edge(Bit[1])(Address[131007]).value
    let point<ByLogic> keyed ← ByLogic[1]
    let point<Logic> index ← Logic[3]
    let point<Logic> closure ← fn (point<Bit> x) ∴ Bit[1]
    print keyed(index)(Address[131071]).value
    print keyed(closure)(Address[131071]).value
    print keyed(Logic[0])(Address[131071]).value
}
"#;
    let (_dir, entry) = package("mapping-oversized-codomain", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(
        out.assert_ok(),
        &[
            "false", "false", "false", "true", "false", "true", "true", "false", "true", "true",
            "false"
        ]
    );
}

#[test]
fn mapping_points_oversized_codomain_rejects_unproven_ordinal() {
    let source = r#"
space Bit { axis bool value ∈ [false, true] }
space Address { axis size i ∈ 0 ‥ 131072 }
space Image = Address → Bit
space Outer = Bit → Image
main {
    let unsigned[65] ordinal ← 18446744073709551616
    let point<Outer> value ← Outer[ordinal]
    print value(Bit[0])(Address[0]).value
}
"#;
    let (_dir, entry) = package("mapping-oversized-codomain-budget", source);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(!out.prepare_failed && out.exit_code != Some(0), "{out:?}");
    assert!(
        out.stderr
            .contains("mapping ordinal: exceeds the 64-bit shortcut budget"),
        "{out:?}"
    );
    let negative = source.replace(
        "let unsigned[65] ordinal ← 18446744073709551616",
        "let signed ordinal ← -1",
    );
    let (_dir, entry) = package("mapping-oversized-codomain-negative", &negative);
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(!out.prepare_failed && out.exit_code != Some(0), "{out:?}");
    assert!(
        out.stderr
            .contains("point coordinate fails space membership"),
        "{out:?}"
    );
}

#[test]
fn composite_mapping_corpus_fixtures_execute_and_enforce_limits() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    for rel in [
        "corpus/behavior/composite-mapping-config/main.fab",
        "corpus/behavior/composite-mapping-config-la/main.fab",
        "corpus/product/composite-mapping-import/main.fab",
    ] {
        let entry = root.join(rel);
        let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
        assert!(
            out.assert_ok().is_empty(),
            "unexpected stdout for {rel}: {out:?}"
        );
    }
    let inverse_entry = root.join("corpus/behavior/composite-mapping-inverse-budget/main.fab");
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&inverse_entry));
    assert!(
        !out.prepare_failed && out.exit_code == Some(70),
        "expected exit 70 for composite-mapping-inverse-budget: {out:?}"
    );
    assert!(
        out.stderr
            .contains("mapping ordinal: closure evaluation exceeds"),
        "expected inverse budget stderr for composite-mapping-inverse-budget: {out:?}"
    );
}
