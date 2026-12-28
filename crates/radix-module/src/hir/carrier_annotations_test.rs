//! Async carrier annotation FHIR round-trip and canonical snapshot replay tests (#2987).

use crate::codegen::Target;
use crate::driver::{Config, Session, compile_analyzed};
use std::path::Path;

const FIXTURE: &str = "corpus/behavior/async-await/carrier-annotations-runtime/main.fab";

fn analyze_fixture() -> crate::driver::AnalyzedModule {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join(FIXTURE);
    let source = std::fs::read_to_string(&path).expect("read carrier-annotations fixture");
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
fn async_carrier_annotations_publish_and_reload_canonical_snapshots() {
    let original = analyze_fixture();
    let artifact = crate::hir::serialize::from_analyzed(&original, "carrier-annotations", FIXTURE);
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

    // Confirm HirFaber re-emits identically and keeps `stream<signed>` without `⇥ never`.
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
        live_faber.code.contains("flumen<signatus>"),
        "expected unary surface spelling for infallible stream, got:\n{}",
        live_faber.code
    );
}

#[test]
fn async_carrier_invalid_binary_arity_sibling_is_rejected() {
    let original = analyze_fixture();
    let valid = crate::hir::serialize::from_analyzed(&original, "carrier-annotations", FIXTURE);
    radix_hir_fhir::validate_hir_artifact(&valid).expect("baseline fixture validates");

    // Truncating either the synthesized `never` child of `stream<signed>` or the explicit
    // error channel of `stream<signed ⇥ string>` / `async<signed ⇥ string>` must still fail
    // closed with `binary_argument_arity`.
    let mut tested = 0usize;
    for index in 0..valid.presentation.authored_types.len() {
        let ty = valid
            .types
            .types()
            .get(valid.presentation.authored_types[index].form.ty.0 as usize);
        if !matches!(
            ty,
            Some(radix_types::Type::AsyncCursor(_, _) | radix_types::Type::PromiseFailable(_, _))
        ) {
            continue;
        }
        let mut truncated = valid.clone();
        let site = truncated.presentation.authored_types[index].site.clone();
        let radix_hir::HirOwnerRef::Def(radix_types::DefId(anchor)) = site.owner else {
            continue;
        };
        assert_eq!(truncated.presentation.authored_types[index].form.args.len(), 2);
        truncated.presentation.authored_types[index].form.args.pop();
        let err = radix_hir_fhir::validate_hir_artifact(&truncated)
            .expect_err("truncated binary carrier form must be rejected");
        assert!(
            matches!(
                err,
                radix_hir_fhir::HirArtifactError::InvalidPresentation {
                    issue: "binary_argument_arity",
                    anchor: err_anchor,
                } if err_anchor == anchor
            ),
            "unexpected error for {site:?}: {err:?}"
        );

        let mut extra = valid.clone();
        let dup = extra.presentation.authored_types[index].form.args[1].clone();
        extra.presentation.authored_types[index].form.args.push(dup);
        let err =
            radix_hir_fhir::validate_hir_artifact(&extra).expect_err("over-arity binary carrier form must be rejected");
        assert!(
            matches!(
                err,
                radix_hir_fhir::HirArtifactError::InvalidPresentation {
                    issue: "binary_argument_arity",
                    anchor: err_anchor,
                } if err_anchor == anchor
            ),
            "unexpected error for {site:?}: {err:?}"
        );
        tested += 1;
    }
    assert_eq!(
        tested, 4,
        "expected all four binary async/stream carrier annotations in fixture"
    );
}
