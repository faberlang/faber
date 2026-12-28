//! Two-channel never-call FHIR round-trip and canonical snapshot replay tests (#2991).

use crate::codegen::Target;
use crate::driver::{Config, Session, compile_analyzed};
use std::path::Path;

const FIXTURE: &str = "corpus/behavior/never/two-channel-calls/main.fab";

fn analyze_fixture() -> crate::driver::AnalyzedModule {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join(FIXTURE);
    let source = std::fs::read_to_string(&path).expect("read two-channel-calls fixture");
    let session = Session::new(Config::default().with_dev_locale_root());
    let (unit, _) = crate::program::compile::analyze_prepared_program_with_contract(
        &session,
        path.to_str().expect("utf8 fixture path"),
        &source,
        true,
    )
    .expect("analyze fixture");
    unit
}

fn target_verdict(
    unit: &crate::driver::AnalyzedModule,
    target: Target,
    source: &str,
) -> (bool, bool, Vec<(Option<String>, Option<String>)>) {
    let session = Session::new(Config::default().with_dev_locale_root().with_target(target));
    let result = compile_analyzed(&session, FIXTURE, source, unit.clone());
    let diagnostics = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(|diag| (diag.code.as_deref().map(str::to_owned), diag.issue().map(str::to_owned)))
        .collect();
    (result.success(), result.output.is_some(), diagnostics)
}

#[test]
fn two_channel_never_calls_publish_and_reload_canonical_snapshots() {
    let original = analyze_fixture();
    let artifact = crate::hir::serialize::from_analyzed(&original, "two-channel-calls", FIXTURE);
    radix_hir_fhir::validate_hir_artifact(&artifact).expect("unmodified fixture must validate");

    let compact = radix_hir_fhir::encode_canonical_sexp_compact(&artifact).expect("encode compact");
    let bfab = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode bfab");

    let doc_compact = radix_hir_fhir::decode_canonical_sexp(&compact).expect("decode compact");
    let doc_bfab = radix_hir_fhir::decode_canonical_bfab(&bfab).expect("decode bfab");

    let loaded_compact = crate::hir::artifact::load_canonical_snapshot(doc_compact).expect("load compact");
    let loaded_bfab = crate::hir::artifact::load_canonical_snapshot(doc_bfab).expect("load bfab");

    // Verify replay parity across both accepting and declining targets without source text.
    let targets = [
        Target::HirFaber,
        Target::MirClif,
        Target::HirC,
        Target::HirGo,
        Target::HirRust,
        Target::HirPython,
        Target::HirSwift,
        Target::HirTypeScript,
    ];
    for target in targets {
        let live = target_verdict(&original, target, "");
        let compact_verdict = target_verdict(&loaded_compact, target, "");
        let bfab_verdict = target_verdict(&loaded_bfab, target, "");
        assert_eq!(compact_verdict, live, "compact replay verdict mismatch for {target:?}");
        assert_eq!(bfab_verdict, live, "bfab replay verdict mismatch for {target:?}");
    }

    // Confirm HirFaber re-emits identically across live, compact, and BFAB without `⇥ never`.
    let latin = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&latin);
    let (crate::Output::Faber(live_faber), crate::Output::Faber(compact_faber), crate::Output::Faber(bfab_faber)) = (
        crate::codegen::generate_from_analyzed(Target::HirFaber, &original, &surface).expect("live faber"),
        crate::codegen::generate_from_analyzed(Target::HirFaber, &loaded_compact, &surface).expect("compact faber"),
        crate::codegen::generate_from_analyzed(Target::HirFaber, &loaded_bfab, &surface).expect("bfab faber"),
    ) else {
        panic!("expected Faber output");
    };
    assert_eq!(compact_faber.code, live_faber.code);
    assert_eq!(bfab_faber.code, live_faber.code);
    assert!(
        !live_faber.code.contains("⇥ numquam"),
        "expected uninhabited never error channel to stay erased, got:\n{}",
        live_faber.code
    );
}

#[test]
fn two_channel_never_calls_invalid_error_slot_sibling_is_rejected() {
    let original = analyze_fixture();
    let valid = crate::hir::serialize::from_analyzed(&original, "two-channel-calls", FIXTURE);
    radix_hir_fhir::validate_hir_artifact(&valid).expect("baseline fixture validates");

    let never_ty = valid
        .types
        .types()
        .iter()
        .enumerate()
        .find_map(|(idx, ty)| {
            matches!(ty, radix_types::Type::Primitive(radix_types::Primitive::Never))
                .then_some(radix_types::TypeId(u32::try_from(idx).expect("type id fits u32")))
        })
        .expect("fixture interns Primitive::Never");

    // Re-injecting an orphan `HirTypeSlot::Error` record on any infallible function
    // (including `hard_stop() → never ⇥ never` and `value() → signed ⇥ never`) must
    // still fail closed with `unknown_type_slot`.
    let mut tested = 0usize;
    for item in &valid.hir.items {
        let radix_hir::HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        if func.err_ty.is_some() {
            continue;
        }
        let mut invalid = valid.clone();
        invalid
            .presentation
            .authored_types
            .push(radix_hir::HirAuthoredTypeUse {
                site: radix_hir::HirTypeSite {
                    owner: radix_hir::HirOwnerRef::Def(item.def_id),
                    slot: radix_hir::HirTypeSlot::Error,
                },
                form: radix_hir::HirTypeForm {
                    ty: never_ty,
                    head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
                    args: Vec::new(),
                    label: None,
                },
            });
        let err = radix_hir_fhir::validate_hir_artifact(&invalid)
            .expect_err("orphan Error slot on infallible function must be rejected");
        assert!(
            matches!(
                err,
                radix_hir_fhir::HirArtifactError::InvalidPresentation {
                    issue: "unknown_type_slot",
                    anchor,
                } if anchor == item.def_id.0
            ),
            "unexpected error for {:?}: {err:?}",
            item.def_id
        );
        tested += 1;
    }
    assert!(
        tested >= 2,
        "expected at least hard_stop and value to be tested as infallible functions, got {tested}"
    );
}

#[test]
fn never_alias_and_closure_error_channels_publish_and_reject_orphan_slots() {
    let source = r#"+++ toml
locale = "en"
+++ faber

type NoErr = never

fn via_alias() → signed ⇥ NoErr {
    return 1
}

fn inhabited() → signed ⇥ string {
    throw "boom"
}

fn closure_never() → signed {
    let (signed) → signed apply ← fn (signed x) → signed ⇥ never {
        return x
    }
    return apply(4)
}
"#;
    let session = Session::new(Config::default().with_dev_locale_root());
    let (unit, _) = crate::program::compile::analyze_prepared_program_with_contract(
        &session,
        "never-alias-closure.fab",
        source,
        true,
    )
    .expect("analyze never alias and closure source");
    let artifact = crate::hir::serialize::from_analyzed(&unit, "never-alias-closure", "never-alias-closure.fab");
    radix_hir_fhir::validate_hir_artifact(&artifact).expect("artifact must validate");

    // Inhabited error channel keeps its authored `Error` record.
    let inhabited_def = artifact
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) if func.err_ty.is_some() => Some(item.def_id),
            _ => None,
        })
        .expect("inhabited function present");
    assert!(
        artifact.presentation.authored_types.iter().any(|authored| {
            authored.site.owner == radix_hir::HirOwnerRef::Def(inhabited_def)
                && authored.site.slot == radix_hir::HirTypeSlot::Error
        }),
        "inhabited function must retain its authored Error slot"
    );

    // Compact S-exp and BFAB round-trip cleanly without source analysis.
    let compact = radix_hir_fhir::encode_canonical_sexp_compact(&artifact).expect("encode compact");
    let bfab = radix_hir_fhir::encode_canonical_bfab(&artifact).expect("encode bfab");
    let doc_compact = radix_hir_fhir::decode_canonical_sexp(&compact).expect("decode compact");
    let doc_bfab = radix_hir_fhir::decode_canonical_bfab(&bfab).expect("decode bfab");
    crate::hir::artifact::load_canonical_snapshot(doc_compact).expect("load compact");
    crate::hir::artifact::load_canonical_snapshot(doc_bfab).expect("load bfab");

    // Orphan `Error` slot on the closure must still fail closed.
    let closure_id = artifact
        .hir
        .items
        .iter()
        .find_map(|item| {
            let radix_hir::HirItemKind::Function(func) = &item.kind else {
                return None;
            };
            let body = func.body.as_ref()?;
            for stmt in &body.statements {
                if let radix_hir::HirStatementKind::Local(local) = &stmt.kind
                    && let Some(expr) = &local.init
                    && matches!(expr.kind, radix_hir::HirExpressionKind::Closure(_, _, None, _))
                {
                    return Some(expr.id);
                }
            }
            None
        })
        .expect("closure expression with erased err_ty present");
    let never_ty = artifact
        .types
        .types()
        .iter()
        .enumerate()
        .find_map(|(idx, ty)| {
            matches!(ty, radix_types::Type::Primitive(radix_types::Primitive::Never))
                .then_some(radix_types::TypeId(u32::try_from(idx).expect("type id fits u32")))
        })
        .expect("Primitive::Never interned");
    let mut invalid = artifact;
    invalid
        .presentation
        .authored_types
        .push(radix_hir::HirAuthoredTypeUse {
            site: radix_hir::HirTypeSite {
                owner: radix_hir::HirOwnerRef::Hir(closure_id),
                slot: radix_hir::HirTypeSlot::Error,
            },
            form: radix_hir::HirTypeForm {
                ty: never_ty,
                head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
                args: Vec::new(),
                label: None,
            },
        });
    let err = radix_hir_fhir::validate_hir_artifact(&invalid)
        .expect_err("orphan Error slot on infallible closure must be rejected");
    assert!(
        matches!(
            err,
            radix_hir_fhir::HirArtifactError::InvalidPresentation {
                issue: "unknown_type_slot",
                anchor,
            } if anchor == closure_id.0
        ),
        "unexpected error for closure {:?}: {err:?}",
        closure_id
    );
}
