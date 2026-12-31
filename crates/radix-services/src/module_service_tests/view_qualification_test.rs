//! Slice-view requirements match across standalone, artifact, compact S-exp, and BFAB routes.
#![cfg(feature = "hir-fhir")]

use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticId};
use crate::driver::{
    AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source, qualify_for_target,
};
use crate::hir::artifact::{load_canonical_snapshot, load_package_unit_artifact};
use crate::hir::serialize::from_analyzed;
use radix_lexer::Span;

fn config(target: Target) -> Config {
    Config::default()
        .with_dev_locale_root()
        .with_target(target)
        .with_locale_pack(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        )
}

fn analyze(target: Target, source: &str) -> Result<AnalyzedModule, Vec<Diagnostic>> {
    analyze_source(
        &Session::new(config(target)),
        "view.fab",
        source,
        AnalyzeRequest::default(),
    )
}

fn diagnostic_keys(diags: &[Diagnostic]) -> Vec<(Option<DiagnosticId>, Option<Span>)> {
    diags
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.diagnostic_id(), d.span))
        .collect()
}

fn reload_routes(neutral: &AnalyzedModule) -> Vec<(&'static str, AnalyzedModule)> {
    let mut artifact = from_analyzed(
        neutral,
        "0000000000000000000000000000000000000000000000000000000000000000",
        "view.fab",
    );
    artifact.analysis_stamp = 0;
    radix_hir_fhir::validate_hir_artifact(&artifact).expect("valid HIR artifact");
    let compact = radix_hir_fhir::encode_canonical_sexp_compact(&artifact).expect("encode compact");
    let bfab = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode bfab");
    let compact_doc = radix_hir_fhir::decode_canonical_sexp(&compact).expect("decode compact");
    let bfab_doc = radix_hir_fhir::decode_canonical_bfab(&bfab).expect("decode bfab");
    vec![
        ("live", neutral.clone()),
        (
            "artifact",
            load_package_unit_artifact(artifact).expect("reload artifact"),
        ),
        (
            "compact",
            load_canonical_snapshot(compact_doc).expect("reload compact"),
        ),
        (
            "bfab",
            load_canonical_snapshot(bfab_doc).expect("reload bfab"),
        ),
    ]
}

#[test]
fn standalone_shared_and_reloaded_routes_agree_on_view_refusals_and_spans() {
    let cases = [
        (
            "explicit_bytes",
            "main {\n    let list<b8> raw ← |ff 01 02 03 04 ee|\n    let tensor<u16, [2]> little ← raw.slice<size 4>(1) ↦ tensor<u16, [2]> via le\n    let signed total ← (little[[0]] + little[[1]]) ↦ signed\n    if total ≡ 0 {}\n}\n",
            DiagnosticId::SliceViewTargetUnsupported,
            true,
        ),
        (
            "forwarded_bytes",
            "fn first<size N>(list<b8, [N]> raw, signed off) → u8 ⇥ string {\n    let ref list<b8, [N]> view ← raw.slice<size N>(off)\n    return view[0] ↦ u8\n}\nmain {\n    let list<b8, [2]> raw ← |2a 30| ↦ list<b8, [2]>\n    let u8 v ← first<size 2>(raw, 0) ⊥ 0\n    if v ≡ 0 {}\n}\n",
            DiagnosticId::SliceViewTargetUnsupported,
            true,
        ),
        (
            "tensor_window",
            "fn fill_slice(mut tf32[4] out, tf32[2] src, signed i) → void {\n    out.slice<size 2>(i) ⇇ src\n}\nmain {\n    let tf32[2] pair ← [5.5, -6.5] ↦ tensor<f32, [2]>\n    mut tf32[4] sliced ← [0.0, 0.0, 0.0, 0.0] ↦ tensor<f32, [4]>\n    sliced.slice<size 2>(1) ⇇ pair\n    fill_slice(mut sliced, pair, 2)\n}\n",
            DiagnosticId::TensorSliceViewTargetUnsupported,
            false,
        ),
        (
            "tensor_symbolic_tail",
            "fn window<size D>(tf32[4, D] raw) → void {\n    let tf32[2, D] result ← raw.slice<size 2>(1)\n}\nmain {}\n",
            DiagnosticId::TensorSliceViewTargetUnsupported,
            false,
        ),
    ];

    for (label, source, expected_id, rust_allows) in cases {
        let neutral = analyze(Target::HirFhir, source)
            .unwrap_or_else(|e| panic!("{label}: neutral FHIR should preserve views: {e:?}"));
        let routes = reload_routes(&neutral);

        for target in [Target::HirC, Target::HirGo] {
            let standalone: Vec<_> = diagnostic_keys(
                &analyze(target, source)
                    .err()
                    .expect("standalone unsupported target must fail"),
            )
            .into_iter()
            .filter(|(id, _)| *id == Some(expected_id))
            .collect();
            assert!(
                !standalone.is_empty(),
                "{label} standalone {target:?} missing {expected_id:?}"
            );
            for (route, unit) in &routes {
                let mut candidate = unit.clone();
                let errors = qualify_for_target(&mut candidate, &config(target), "view.fab", "")
                    .expect_err("unsupported consumer must be refused");
                assert_eq!(
                    diagnostic_keys(&errors),
                    standalone,
                    "{label} {route} {target:?} must match standalone ID and span"
                );
                let prep_err = crate::prepare_portable_hir_package_artifact(
                    "view.fab",
                    unit,
                    &config(target),
                    false,
                )
                .expect_err("portable artifact prep must refuse unsupported target");
                assert_eq!(
                    diagnostic_keys(&prep_err),
                    standalone,
                    "{label} {route} {target:?} prep must match standalone ID and span"
                );
            }
        }

        for (route, unit) in &routes {
            let mut rust = unit.clone();
            let rust_res = qualify_for_target(&mut rust, &config(Target::HirRust), "view.fab", "");
            if rust_allows {
                assert!(
                    rust_res.is_ok(),
                    "{label} {route} Rust should allow byte view: {rust_res:?}"
                );
            } else {
                let errors = rust_res.expect_err("Rust must refuse tensor view");
                assert!(
                    diagnostic_keys(&errors)
                        .iter()
                        .all(|(id, _)| *id == Some(expected_id)),
                    "{label} {route} Rust: {errors:?}"
                );
            }

            let mut clif = unit.clone();
            qualify_for_target(&mut clif, &config(Target::MirClif), "view.fab", "")
                .unwrap_or_else(|e| panic!("{label} {route} CLIF should qualify: {e:?}"));
        }
    }
}

#[test]
fn dynamic_size_stays_eagerly_refused_on_neutral_fhir() {
    let source = "main {\n    let list<b8> raw ← |00 01 02 03|\n    let size n ← 2\n    let signed len ← raw.slice<size n>(1).length()\n    if len ≡ 0 {}\n}\n";
    let errors = analyze(Target::HirFhir, source)
        .err()
        .expect("dynamic size must stay eager");
    let keys = diagnostic_keys(&errors);
    assert!(
        keys.iter()
            .any(|(id, _)| *id == Some(DiagnosticId::SliceViewSizeNotStatic)),
        "{keys:?}"
    );
    assert!(
        !keys
            .iter()
            .any(|(id, _)| *id == Some(DiagnosticId::SliceViewTargetUnsupported)),
        "{keys:?}"
    );
}

#[test]
#[cfg(feature = "mir-clif")]
fn eligible_views_qualify_and_execute_on_clif_after_reload() {
    faber_cli::package::register_clif_runtime();
    let runtime = radix_module::installed_clif_runtime()
        .expect("runtime symbols")
        .clone();
    let clif_session = Session::new(
        config(Target::MirClif).with_clif_engine(radix_module::ClifEngine::Jit(runtime)),
    );
    let cases = [
        (
            "explicit_bytes",
            "fn check() → signed ⇥ string {\n    let list<b8> raw ← |00 00 00 2a|\n    let u32 value ← raw.slice<size 4>(0) ↦ u32 via be\n    return value ↦ signed\n}\nmain exit check() ⊥ 0 {}\n",
            42,
        ),
        (
            "forwarded_bytes",
            "fn first<size N>(list<b8, [N]> raw, signed off) → u8 ⇥ string {\n    let ref list<b8, [N]> view ← raw.slice<size N>(off)\n    return view[0] ↦ u8\n}\nfn check() → signed {\n    let list<b8, [2]> raw ← |2a 30| ↦ list<b8, [2]>\n    let u8 value ← first<size 2>(raw, 0) ⊥ 0\n    return value ↦ signed\n}\nmain exit check() {}\n",
            42,
        ),
        (
            "tensor_window",
            "fn check() → signed {\n    let tf32[2] pair ← [5.5, -6.5] ↦ tensor<f32, [2]>\n    mut tf32[4] sliced ← [0.0, 0.0, 0.0, 0.0] ↦ tensor<f32, [4]>\n    sliced.slice<size 2>(1) ⇇ pair\n    let f32 a ← 0.0\n    let f32 b ← 5.5\n    let f32 c ← -6.5\n    if sliced[[0]] ≡ a and sliced[[1]] ≡ b and sliced[[2]] ≡ c and sliced[[3]] ≡ a {\n        return 24\n    }\n    return 1\n}\nmain exit check() {}\n",
            24,
        ),
    ];
    for (label, source, expected_status) in cases {
        let neutral = analyze(Target::HirFhir, source)
            .unwrap_or_else(|e| panic!("{label}: neutral FHIR failed: {e:?}"));
        for (route, unit) in reload_routes(&neutral) {
            let compiled = crate::driver::compile_analyzed(&clif_session, "view.fab", "", unit);
            let Some(crate::Output::ClifJit(output)) = compiled.output else {
                panic!(
                    "{label} {route}: expected ClifJit output, got diagnostics: {:?}",
                    compiled.diagnostics
                );
            };
            let mut status = None;
            // SAFETY: the host installs a live arena for the lifetime of this JIT call.
            unsafe {
                (radix_module::installed_clif_host_ops()
                    .expect("clif host ops")
                    .run_with_arena)(Vec::new(), &mut |arena| {
                    status = Some((output.program.incipit())(arena.cast_mut()));
                });
            }
            assert_eq!(
                status,
                Some(expected_status),
                "{label} {route}: unexpected CLIF execution result"
            );
        }
    }
}
