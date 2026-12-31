use crate::codegen::Target;
use crate::diagnostics::{DiagnosticId, FixApplicability, Severity};
use radix_diagnostics::Edition;
use radix_module::driver::{
    AnalyzeRequest, Config, DiagnosticPolicy, ModuleCompileRequest, Session, analyze_source,
    cap_provider_diagnostics, compile,
};

fn en_config(edition: Edition, policy: DiagnosticPolicy) -> Config {
    Config::default()
        .with_target(Target::HirFaber)
        .with_explicit_edition(edition)
        .with_diagnostic_policy(policy)
}

fn la_config(edition: Edition, policy: DiagnosticPolicy) -> Config {
    Config::default()
        .with_target(Target::HirFaber)
        .with_latin_locale()
        .with_explicit_edition(edition)
        .with_diagnostic_policy(policy)
}

#[test]
fn faber_consolidates_compiler_directives_without_deprecation() {
    let source = r#"
@ public
@ faber contract "ordering"
interface MyOrderable<T> {
    fn compare(T other) → signed
}

@ public
@ faber type T in i32 f32
fn identity<T>(T x) → T {
    return x
}
"#;
    let session = Session::new(en_config(
        Edition::Balbus,
        DiagnosticPolicy::deny_deprecated(),
    ));
    let result = compile(
        &session,
        "faber_consolidate.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(
        result.success(),
        "expected clean compile: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id() != Some(DiagnosticId::RadixAnnotationDeprecated)),
        "expected no @ radix deprecation: {:?}",
        result.diagnostics
    );
}

#[test]
fn radix_annotation_is_info_with_fix_in_balbus_and_error_in_hyginus() {
    let source = r#"
@ public
@ radix contract "ordering"
interface LegacyOrderable<T> {
    fn compare(T other) → signed
}
"#;

    // Balbus default: soft Info with MachineApplicable TextEdit "faber".
    let balbus = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let res = compile(
        &balbus,
        "radix_alias.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(
        res.success(),
        "balbus soft deprecation must not fail build: {:?}",
        res.diagnostics
    );
    let dep = res
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id() == Some(DiagnosticId::RadixAnnotationDeprecated))
        .expect("expected I0010 RadixAnnotationDeprecated");
    assert_eq!(dep.severity, Severity::Info);
    assert_eq!(dep.fixes.len(), 1);
    assert_eq!(
        dep.fixes[0].applicability,
        FixApplicability::MachineApplicable
    );
    assert_eq!(dep.fixes[0].edits.len(), 1);
    assert_eq!(dep.fixes[0].edits[0].replacement, "faber");

    // Balbus --deny-warnings: Info is NOT promoted.
    let deny_warn = Session::new(en_config(
        Edition::Balbus,
        DiagnosticPolicy::deny_warnings(),
    ));
    let res_warn = compile(
        &deny_warn,
        "radix_alias.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(
        res_warn.success(),
        "--deny-warnings must not fail on soft deprecation"
    );

    // Balbus --deny-deprecated: promoted to Error.
    let deny_dep = Session::new(en_config(
        Edition::Balbus,
        DiagnosticPolicy::deny_deprecated(),
    ));
    let res_dep = compile(
        &deny_dep,
        "radix_alias.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(!res_dep.success(), "--deny-deprecated must fail on @ radix");
    assert!(res_dep.diagnostics.iter().any(|d| {
        d.diagnostic_id() == Some(DiagnosticId::RadixAnnotationDeprecated)
            && d.severity == Severity::Error
    }));

    // Hyginus: unsuppressible Error even under --allow deprecated.
    let hyginus = Session::new(en_config(
        Edition::Hyginus,
        DiagnosticPolicy::default().with_allow("deprecated"),
    ));
    let res_hyg = compile(
        &hyginus,
        "radix_alias.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(!res_hyg.success(), "hyginus must hard-error on @ radix");
    assert!(res_hyg.diagnostics.iter().any(|d| {
        d.diagnostic_id() == Some(DiagnosticId::RadixAnnotationDeprecated)
            && d.severity == Severity::Error
    }));
}

#[test]
fn user_annotation_contract_cannot_declare_reserved_faber_family() {
    let source = r#"
@ annotation { target = fn }
class faber {
    let string reason
}
"#;
    let session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let result = compile(
        &session,
        "reserved_faber.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(
        !result.success(),
        "user @ annotation struct faber must be rejected: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()),
        "expected hard error for reserved faber family: {:?}",
        result.diagnostics
    );
}

#[test]
fn unknown_faber_directive_and_policy_target_fail_closed() {
    let bad_directive = r#"
@ public
@ faber bogus
fn f() → signed {
    return 1
}
"#;
    let session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let res1 = compile(
        &session,
        "bad_dir.fab",
        bad_directive,
        ModuleCompileRequest::default(),
    );
    assert!(!res1.success());
    assert!(
        res1.diagnostics
            .iter()
            .any(|d| d.diagnostic_id() == Some(DiagnosticId::FaberDirectiveInvalid)),
        "expected FaberDirectiveInvalid, got: {:?}",
        res1.diagnostics
    );

    let bad_target = r#"
@ public
@ faber allow(not_a_real_lint_target)
fn g() → signed {
    return 1
}
"#;
    let res2 = compile(
        &session,
        "bad_target.fab",
        bad_target,
        ModuleCompileRequest::default(),
    );
    assert!(!res2.success());
    assert!(
        res2.diagnostics
            .iter()
            .any(|d| d.diagnostic_id() == Some(DiagnosticId::FaberPolicyTargetInvalid)),
        "expected FaberPolicyTargetInvalid, got: {:?}",
        res2.diagnostics
    );
}

#[test]
fn deprecated_declarations_emit_info_and_respect_retired_and_deprecated_wrappers() {
    let source = r#"
@ public
@ faber deprecated { since = "1.28", note = "use new_add", replace = "new_add", retired = "hyginus" }
fn old_add(signed a, signed b) → signed {
    return a + b
}

@ public
@ faber deprecated "old struct"
class LegacyPoint {
    @ public
    @ faber deprecated "1.28" "use x2"
    let signed x

    @ public
    @ faber deprecated
    fn bump() → signed {
        return self.x + 1
    }
}

@ public
enum LegacyMode {
    @ faber deprecated "use Safe"
    Fast,
    Safe
}

@ public
@ faber deprecated "deprecated wrapper stays silent for soft advisories"
fn legacy_wrapper(signed v) → signed {
    let LegacyPoint p ← LegacyPoint { x = v }
    return old_add(p.x, p.bump())
}

@ public
fn consumer(signed v) → signed {
    let LegacyPoint p ← LegacyPoint { x = v }
    let LegacyMode m ← LegacyMode.Fast
    mut signed bonus ← 0
    match m {
        case LegacyMode.Fast { bonus ← 1 }
        case LegacyMode.Safe { bonus ← 0 }
    }
    return old_add(p.x, p.bump()) + bonus
}
"#;

    let session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let res = compile(
        &session,
        "deprecations.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(
        res.success(),
        "soft deprecations in balbus must compile: {:?}",
        res.diagnostics
    );

    let api_deps: Vec<_> = res
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
        .collect();
    assert!(
        api_deps.len() >= 4,
        "expected DeprecatedApiUse for fn, struct, field, method, variant in consumer: {:?}",
        api_deps
    );
    assert!(api_deps.iter().all(|d| d.severity == Severity::Info));

    // Verify none of the soft advisories fired inside `legacy_wrapper`.
    let wrapper_start = source.find("fn legacy_wrapper").expect("wrapper");
    let consumer_start = source.find("fn consumer").expect("consumer");
    for d in &api_deps {
        if let Some(span) = d.span {
            assert!(
                !(span.start as usize >= wrapper_start && (span.end as usize) < consumer_start),
                "deprecated wrapper must not emit soft advisory at span {:?}: {:?}",
                span,
                d
            );
        }
    }

    // In Hyginus, `old_add` has `retired = "hyginus"` → unsuppressible Error even inside `legacy_wrapper`.
    let hyginus = Session::new(en_config(
        Edition::Hyginus,
        DiagnosticPolicy::default().with_allow("deprecated"),
    ));
    let res_hyg = compile(
        &hyginus,
        "deprecations.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(!res_hyg.success(), "retired API must fail build in hyginus");
    assert!(
        res_hyg.diagnostics.iter().any(|d| {
            d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse)
                && d.severity == Severity::Error
        }),
        "expected hard error for retired old_add: {:?}",
        res_hyg.diagnostics
    );
}

#[test]
fn scoped_faber_allow_warn_deny_in_en_and_la_respects_nesting_and_provider_capping() {
    let en_source = r#"
@ public
@ faber deprecated "use v2"
fn old_fn() → signed {
    return 1
}

@ public
@ faber allow(deprecated)
fn allowed_caller() → signed {
    return old_fn()
}

@ public
@ faber deny(deprecated)
fn denied_outer_allowed_inner() → signed {
    @ faber allow(deprecated)
    let signed x ← old_fn()
    return x
}
"#;
    // Even under `--deny-deprecated`, both callers suppress via `@ faber allow(deprecated)`.
    let session = Session::new(en_config(
        Edition::Balbus,
        DiagnosticPolicy::deny_deprecated(),
    ));
    let res = compile(
        &session,
        "scoped_en.fab",
        en_source,
        ModuleCompileRequest::default(),
    );
    assert!(
        res.success(),
        "scoped @ faber allow(deprecated) should suppress even under --deny-deprecated: {:?}",
        res.diagnostics
    );

    // Without inner allow, `@ faber deny(deprecated)` promotes to Error even under default policy.
    let denied_source = r#"
@ public
@ faber deprecated "use v2"
fn old_fn() → signed {
    return 1
}

@ public
@ faber deny(deprecated)
fn strict_caller() → signed {
    return old_fn()
}
"#;
    let default_session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let res_denied = compile(
        &default_session,
        "scoped_deny.fab",
        denied_source,
        ModuleCompileRequest::default(),
    );
    assert!(
        !res_denied.success(),
        "@ faber deny(deprecated) must fail build"
    );
    assert!(res_denied.diagnostics.iter().any(|d| {
        d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse) && d.severity == Severity::Error
    }));

    // Provider capping (`CapLevel::Allow`) suppresses non-hard-error diagnostics even when a
    // dependency uses `@ faber deny(...)`.
    let analyzed = analyze_source(
        &default_session,
        "provider.fab",
        denied_source,
        AnalyzeRequest::default(),
    )
    .expect("provider analysis succeeds before policy promotion");
    let mut provider_diags = analyzed.diagnostics;
    let summary = cap_provider_diagnostics(&mut provider_diags);
    assert!(
        provider_diags.is_empty(),
        "provider cap must suppress non-error diagnostics"
    );
    assert!(summary.suppressed_count >= 1);

    // Latin surface (`@ faber permitte(deprecated)` + `@ faber obsoletum { ex = ..., ratio = ..., pro = ..., finis = ... }`).
    let la_source = r#"
@ publica
@ faber obsoletum { ex = "1.28", ratio = "ute novum", pro = "novum", finis = "hyginus" }
functio vetus() → signatus {
    redde 7
}

@ publica
@ faber permitte(deprecated)
functio vocans() → signatus {
    redde vetus()
}
"#;
    let la_session = Session::new(la_config(
        Edition::Balbus,
        DiagnosticPolicy::deny_deprecated(),
    ));
    let res_la = compile(
        &la_session,
        "scoped_la.fab",
        la_source,
        ModuleCompileRequest::default(),
    );
    assert!(
        res_la.success(),
        "Latin @ faber permitte/obsoletum must compile clean: {:?}",
        res_la.diagnostics
    );
}

#[test]
fn cross_module_file_interface_carries_module_item_and_member_deprecations() {
    let dir = tempfile::tempdir().expect("tempdir");
    let provider_path = dir.path().join("oldlib.fab");
    let consumer_path = dir.path().join("consumer.fab");
    let provider_source = r#"@ faber deprecated "1.28" "use v2"
module oldlib

@ public
@ faber deprecated { since = "1.28", note = "use calc_v2", replace = "calc_v2" }
fn legacy_calc(signed x) → signed {
    return x + 1
}

@ public
class OldBox {
    @ public
    @ faber deprecated "use value"
    let signed val
}
"#;
    let consumer_source = r#"import from "./oldlib" let oldlib

@ public
fn run(oldlib.OldBox b) → signed {
    return oldlib.legacy_calc(b.val)
}

@ public
@ faber allow(deprecated)
fn quiet(oldlib.OldBox b) → signed {
    return oldlib.legacy_calc(b.val)
}
"#;
    std::fs::write(&provider_path, provider_source).expect("write provider");
    std::fs::write(&consumer_path, consumer_source).expect("write consumer");

    let config = en_config(Edition::Balbus, DiagnosticPolicy::default());
    let check_res = crate::check_diagnostics_for_source_with_config(
        &consumer_path.display().to_string(),
        consumer_source,
        false,
        None,
        None,
        &config,
    );
    assert!(
        check_res.success,
        "cross-module consumer should check cleanly in balbus: {:?}",
        check_res.diagnostics
    );

    let dep_diags: Vec<_> = check_res
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
        .collect();
    let dep_names: Vec<String> = dep_diags
        .iter()
        .filter_map(|d| {
            d.args
                .iter()
                .find(|a| a.name == "name")
                .map(|a| a.value.clone())
        })
        .collect();
    assert!(
        dep_names.iter().any(|n| n == "./oldlib"),
        "expected module deprecation on import, got: {:?}",
        dep_names
    );
    assert!(
        dep_names.iter().any(|n| n == "oldlib.legacy_calc"),
        "expected function deprecation across FileInterface, got: {:?}",
        dep_names
    );
    assert!(
        dep_names.iter().any(|n| n == "OldBox.val"),
        "expected field deprecation across FileInterface, got: {:?}",
        dep_names
    );

    // Ensure `@ faber allow(deprecated)` on `quiet` suppressed advisories inside `quiet`.
    let quiet_start = consumer_source.find("fn quiet").expect("quiet");
    for d in &dep_diags {
        if let Some(span) = d.span {
            assert!(
                (span.start as usize) < quiet_start,
                "expected no advisories inside @ faber allow(deprecated) function `quiet`: {:?}",
                d
            );
        }
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemit_roundtrips_faber_deprecated_and_scoped_policies() {
    let source = r#"@ faber allow(deprecated)
@ faber deprecated "1.28" "old module"
module old_mod

@ public
@ faber deprecated { since = "1.28", note = "use v2", replace = "v2", retired = "hyginus" }
fn old_fn() → signed {
    return 1
}

@ public
fn caller_under_module_allow() → signed {
    return old_fn()
}

@ public
@ faber allow(deprecated)
fn caller() → signed {
    return old_fn()
}

@ public
enum Kind {
    @ faber deprecated "use New"
    Old,
    New
}
"#;
    let session = Session::new(en_config(
        Edition::Balbus,
        DiagnosticPolicy::deny_deprecated(),
    ));
    let res = compile(
        &session,
        "roundtrip.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(res.success(), "first compile failed: {:?}", res.diagnostics);
    let emitted = match res.output {
        Some(crate::Output::Faber(out)) => out.code,
        _ => panic!("expected Faber output"),
    };
    assert!(
        emitted.contains(
            "@ faber permitte(deprecated)\n@ faber obsoletum \"1.28\" \"old module\"\nregio old_mod"
        ),
        "{emitted}"
    );
    assert!(emitted.contains("finis = \"hyginus\""), "{emitted}");
    assert!(
        emitted.contains("@ faber obsoletum \"use New\""),
        "{emitted}"
    );

    // Re-compile emitted canonical Latin source under `--deny-deprecated` to confirm
    // module-scoped `@ faber permitte(deprecated)` survived roundtrip and still suppresses
    // soft deprecation errors in `caller_under_module_allow`.
    let la_session = Session::new(la_config(
        Edition::Balbus,
        DiagnosticPolicy::deny_deprecated(),
    ));
    let res2 = compile(
        &la_session,
        "roundtrip2.fab",
        &emitted,
        ModuleCompileRequest::default(),
    );
    assert!(
        res2.success(),
        "re-emitted source must recompile cleanly with preserved module policy: {:?}\n{emitted}",
        res2.diagnostics
    );
}

#[test]
fn imported_member_deprecations_do_not_bleed_across_same_named_types() {
    let dir = tempfile::tempdir().expect("tempdir");
    let old_path = dir.path().join("lib_old.fab");
    let clean_path = dir.path().join("lib_clean.fab");
    let consumer_path = dir.path().join("consumer.fab");

    let old_source = r#"module lib_old

@ public
class Item {
    @ public
    @ faber deprecated { since = "1.0", note = "gone", retired = "hyginus" }
    let signed val
}
"#;
    let clean_source = r#"module lib_clean

@ public
class Item {
    @ public
    let signed val
}
"#;
    let consumer_source = r#"import from "./lib_old" let lib_old
import from "./lib_clean" let lib_clean

@ public
fn read_clean(lib_clean.Item x) → signed {
    return x.val
}

@ public
fn use_old_type(lib_old.Item y) → signed {
    return 1
}
"#;
    std::fs::write(&old_path, old_source).expect("write lib_old");
    std::fs::write(&clean_path, clean_source).expect("write lib_clean");
    std::fs::write(&consumer_path, consumer_source).expect("write consumer");

    // In `hyginus`, `lib_old.Item.val` is a retired hard error, but `lib_clean.Item.val`
    // must compile cleanly with zero DeprecatedApiUse diagnostics.
    let config = en_config(Edition::Hyginus, DiagnosticPolicy::default());
    let check_res = crate::check_diagnostics_for_source_with_config(
        &consumer_path.display().to_string(),
        consumer_source,
        false,
        None,
        None,
        &config,
    );
    assert!(
        check_res.success,
        "lib_clean.Item.val must not inherit lib_old.Item.val retirement: {:?}",
        check_res.diagnostics
    );
    assert!(
        !check_res
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse)),
        "expected zero DeprecatedApiUse diagnostics for lib_clean.Item.val: {:?}",
        check_res.diagnostics
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn fhir_artifact_roundtrips_hir_deprecation_table() {
    let source = r#"@ faber allow(deprecated)
@ faber deprecated "1.28" "legacy module"
module legacy_mod

@ public
@ faber deprecated { since = "1.28", note = "use v2", replace = "v2", retired = "hyginus" }
fn old_fn() → signed {
    return 1
}
"#;
    let session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let unit = analyze_source(&session, "fhir_dep.fab", source, AnalyzeRequest::default())
        .expect("analyze succeeds");
    assert!(unit.deprecations.module.is_some());
    assert_eq!(unit.deprecations.module_policies.len(), 1);
    assert!(!unit.deprecations.defs.is_empty());

    let artifact = crate::hir::serialize::from_analyzed(&unit, "hash", "fhir_dep.fab");
    assert_eq!(artifact.schema_version, radix_hir_fhir::SCHEMA_VERSION);
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("encode fhir");
    let loaded = crate::hir::artifact::load_hir_sexp(&bytes).expect("load FHIR text");
    assert_eq!(loaded.deprecations, unit.deprecations);
}

#[test]
fn faber_kernel_suffix_accepts_kernels_roundtrips_and_works_unlocalized_in_latin() {
    let en_source = r#"
@ public
@ faber kernel { suffix = "cutlass" }
kernel scale(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let v {
        dst[i] ← v * 2.0
    }
}
"#;
    let en_session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let en_result = compile(
        &en_session,
        "kernel_suffix_en.fab",
        en_source,
        ModuleCompileRequest::default(),
    );
    assert!(
        en_result.success(),
        "expected clean compile in en: {:?}",
        en_result.diagnostics
    );
    let Some(crate::Output::Faber(en_out)) = en_result.output else {
        panic!("expected emitted faber source");
    };
    let en_code = &en_out.code;
    assert!(
        en_code.contains("@ faber kernel { suffix = \"cutlass\" }"),
        "expected formatter roundtrip of @ faber kernel directive, got:\n{en_code}"
    );

    let la_source = r#"
@ publica
@ faber kernel { suffix = "cutlass" }
nucleum scala(tensor<f32, [4]> src, varia tensor<f32, [4]> dst) → vacuum {
    itera ex src apud [i] filum lane sit v {
        dst[i] ← v * 2.0
    }
}
"#;
    let la_session = Session::new(la_config(Edition::Balbus, DiagnosticPolicy::default()));
    let la_result = compile(
        &la_session,
        "kernel_suffix_la.fab",
        la_source,
        ModuleCompileRequest::default(),
    );
    assert!(
        la_result.success(),
        "expected clean compile in la: {:?}",
        la_result.diagnostics
    );
    let Some(crate::Output::Faber(la_out)) = la_result.output else {
        panic!("expected emitted latin faber source");
    };
    let la_code = &la_out.code;
    assert!(
        la_code.contains("@ faber kernel { suffix = \"cutlass\" }"),
        "expected unlocalized @ faber kernel roundtrip in la, got:\n{la_code}"
    );
}

#[test]
fn faber_kernel_suffix_rejects_non_kernels_duplicates_and_invalid_payloads() {
    let cases = [
        (
            "non_kernel_fn.fab",
            r#"
@ public
@ faber kernel { suffix = "cutlass" }
fn regular(signed x) → signed {
    return x + 1
}
"#,
        ),
        (
            "duplicate_directive.fab",
            r#"
@ public
@ faber kernel { suffix = "a" }
@ faber kernel { suffix = "b" }
kernel dup(f32 x) → f32 {
    return x + 1.0
}
"#,
        ),
        (
            "empty_suffix.fab",
            r#"
@ public
@ faber kernel { suffix = "" }
kernel empty(f32 x) → f32 {
    return x + 1.0
}
"#,
        ),
        (
            "non_ascii_suffix.fab",
            r#"
@ public
@ faber kernel { suffix = "café" }
kernel unicode(f32 x) → f32 {
    return x + 1.0
}
"#,
        ),
        (
            "punctuation_suffix.fab",
            r#"
@ public
@ faber kernel { suffix = "bad-name" }
kernel punct(f32 x) → f32 {
    return x + 1.0
}
"#,
        ),
        (
            "unknown_field.fab",
            r#"
@ public
@ faber kernel { prefix = "cutlass" }
kernel unknown_field(f32 x) → f32 {
    return x + 1.0
}
"#,
        ),
        (
            "empty_braces.fab",
            r#"
@ public
@ faber kernel {}
kernel empty_braces(f32 x) → f32 {
    return x + 1.0
}
"#,
        ),
    ];

    let session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    for (path, source) in cases {
        let result = compile(&session, path, source, ModuleCompileRequest::default());
        assert!(!result.success(), "expected {path} to fail");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id() == Some(DiagnosticId::FaberDirectiveInvalid)),
            "expected E1792 FaberDirectiveInvalid for {path}, got: {:?}",
            result.diagnostics
        );
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn fhir_artifact_roundtrips_faber_kernel_symbol_suffix() {
    let source = r#"
@ public
@ faber kernel { suffix = "cutlass" }
kernel scale(f32 x) → f32 {
    return x * 2.0
}
"#;
    let session = Session::new(en_config(Edition::Balbus, DiagnosticPolicy::default()));
    let unit = analyze_source(
        &session,
        "fhir_kernel_suffix.fab",
        source,
        AnalyzeRequest::default(),
    )
    .expect("analyze succeeds");
    let artifact = crate::hir::serialize::from_analyzed(&unit, "hash", "fhir_kernel_suffix.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("encode fhir");
    let loaded = crate::hir::artifact::load_hir_sexp(&bytes).expect("load FHIR text");
    let suffix = loaded
        .hir
        .items
        .iter()
        .find_map(|item| radix_hir::kernel_symbol_suffix_of(&item.annotations, &loaded.interner))
        .map(|sym| loaded.interner.resolve(sym).to_owned());
    assert_eq!(suffix.as_deref(), Some("cutlass"));
}
