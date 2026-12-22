//! Producer-policy provenance regressions for portable HIR.

use super::{AnalyzeRequest, Config, Session, analyze_source_forced};
use crate::diagnostics::DiagnosticId;

#[test]
fn portable_hir_dual_requires_producer_policy_for_module_and_prepared_path() {
    use crate::codegen::Target;
    use crate::program::compile::DISCOVERY_PARSE_COUNT;
    let config = Config::default().with_target(Target::HirFhir);
    let consumer = Session::new(config.clone());
    let producer = Session::new(config.clone().with_bodyless_functions());
    let body = "fn helper() → signed\nmain {}\n";
    let unit = analyze_source_forced(&producer, "unit.fab", body, AnalyzeRequest::default())
        .expect("signature-only source is accepted by the producer policy");
    let artifact = crate::hir::serialize::from_analyzed(&unit, "", "unit.fab");
    assert!(
        artifact.portable_policy.is_empty(),
        "permissive producer cannot certify neutral policy"
    );
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    crate::hir::artifact::load_hir_sexp(&payload)
        .expect("the codec and HIR validity accept this cache, so provenance is the deciding guard");
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    let errors = super::analyze_source(&consumer, "unit.fab", &doc, AnalyzeRequest::default())
        .err()
        .expect("consumer must parse and reject the signature-only declaration");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FunctionBodyAbsent)),
        "{errors:?}"
    );
    assert!(!super::can_select_import_free_dual(&consumer, "unit.fab", &doc));

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unit.fab");
    std::fs::write(&path, &doc).unwrap();
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let errors = crate::program::analyze_prepared_program_path(&consumer, &path, &doc)
        .err()
        .expect("discovery must not select an unproven producer");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FunctionBodyAbsent)),
        "{errors:?}"
    );
    DISCOVERY_PARSE_COUNT.with(|count| assert!(count.get() > 0));

    // An unproven policy must not stop source-less HIR from taking its separate
    // integrity/admission path. A valid source body with an unproven cache must
    // instead run source, even when the cache's stamp matches.
    let permissive = Session::new(config.with_defer_imported_praefixum());
    let original = analyze_source_forced(&permissive, "unit.fab", "main {}\n", AnalyzeRequest::default()).unwrap();
    let artifact = crate::hir::serialize::from_analyzed(&original, "", "unit.fab");
    assert!(artifact.portable_policy.is_empty());
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let ir_only = format!("+++ sexp hir\n{payload}");
    super::analyze_source(&consumer, "unit.fab", &ir_only, AnalyzeRequest::default())
        .expect("IR-only integrity is independent of source-cache provenance");
    let body = "main { print 9 }\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    let actual = super::analyze_source(&consumer, "unit.fab", &doc, AnalyzeRequest::default()).unwrap();
    let fresh = analyze_source_forced(&consumer, "unit.fab", body, AnalyzeRequest::default()).unwrap();
    assert_eq!(actual.hir, fresh.hir);
    assert_ne!(actual.hir, original.hir);
}

#[test]
fn portable_hir_dual_requires_the_same_resolved_reader_rows() {
    use crate::codegen::Target;
    let config = Config::default().with_target(Target::HirFhir);
    let producer = Session::new(config.clone());
    let body = "main {}\n";
    let unit = analyze_source_forced(&producer, "unit.fab", body, AnalyzeRequest::default()).unwrap();
    let artifact = crate::hir::serialize::from_analyzed(&unit, "", "unit.fab");
    assert!(!artifact.portable_policy.is_empty());
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let ir_only = format!("+++ sexp hir\n{payload}");
    let loaded = super::analyze_source(&producer, "unit.fab", &ir_only, AnalyzeRequest::default()).unwrap();
    assert!(
        crate::hir::serialize::from_analyzed(&loaded, "", "unit.fab")
            .portable_policy
            .is_empty(),
        "loading a policy assertion must not certify a later snapshot"
    );
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    assert!(super::can_select_import_free_dual(&producer, "unit.fab", &doc));

    // The loader replaces the effective default reader without a locale override
    // on the consumer. It must not reuse English HIR under different token rows.
    let mut other = config;
    other.locale_root = None;
    other.locale_pack_loader = Some(super::LocalePackLoader::new(|_| Ok(crate::locale::latin_locale_pack())));
    let consumer = Session::new(other);
    assert!(!super::can_select_import_free_dual(&consumer, "unit.fab", &doc));
    assert!(super::analyze_source(&consumer, "unit.fab", &doc, AnalyzeRequest::default()).is_err());
}

#[test]
fn portable_hir_dual_replays_source_diagnostics_when_producer_warned() {
    use crate::codegen::Target;
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let body = "main { print 1 }\n";
    let fresh = analyze_source_forced(&session, "unit.fab", body, AnalyzeRequest::default()).unwrap();
    assert!(
        fresh
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::IoFormDeprecated))
    );
    let artifact = crate::hir::serialize::from_analyzed(&fresh, "", "unit.fab");
    assert!(artifact.portable_policy.is_empty(), "warnings are not carried in HIR");
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    assert!(!super::can_select_import_free_dual(&session, "unit.fab", &doc));
    let actual = super::analyze_source(&session, "unit.fab", &doc, AnalyzeRequest::default()).unwrap();
    assert!(
        actual
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::IoFormDeprecated))
    );
}

#[test]
fn portable_hir_producer_certifies_the_reader_actually_used() {
    use crate::codegen::Target;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let mut config = Config::default().with_target(Target::HirFhir);
    let english = super::default_code_pack(&config).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    config.locale_root = None;
    config.locale_pack_loader = Some(super::LocalePackLoader::new(move |_| {
        let call = counter.fetch_add(1, Ordering::SeqCst);
        if call == 1 {
            Ok(crate::locale::latin_locale_pack())
        } else {
            Ok(english.clone())
        }
    }));
    let session = Session::new(config);
    let unit = analyze_source_forced(&session, "unit.fab", "", AnalyzeRequest::default()).unwrap();
    assert!(calls.load(Ordering::SeqCst) >= 3);
    let artifact = crate::hir::serialize::from_analyzed(&unit, "", "unit.fab");
    assert!(
        artifact.portable_policy.is_empty(),
        "changing reader during analysis cannot be certified"
    );
}

#[test]
fn portable_hir_dual_with_package_admissions_uses_source() {
    use crate::codegen::Target;
    use crate::semantic::passes::visibility_annotation::VisibilityTier;
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let unit = analyze_source_forced(&session, "unit.fab", "main {}\n", AnalyzeRequest::default()).unwrap();
    let artifact = crate::hir::serialize::from_analyzed(&unit, "", "unit.fab");
    assert!(!artifact.portable_policy.is_empty());
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let body = "not valid !\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    assert!(super::analyze_source(&session, "unit.fab", &doc, AnalyzeRequest::default()).is_ok());
    let exports = [("kernel".to_owned(), VisibilityTier::Public)]
        .into_iter()
        .collect();
    let admissions = super::PackageKernelTemplateAdmissions::from_export_surface(&exports);
    let errors = super::analyze_source_with_kernel_template_admissions(
        &session,
        "unit.fab",
        &doc,
        AnalyzeRequest::default(),
        &admissions,
    )
    .err()
    .expect("different package admission policy must parse source");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::AsciiOperatorRetired)),
        "{errors:?}"
    );
}

#[test]
fn portable_hir_dual_default_pack_uses_actual_reader_identity() {
    use crate::codegen::Target;
    let config = Config::default().with_target(Target::HirFhir);
    let producer = Session::new(config.clone());
    let unit = analyze_source_forced(&producer, "unit.fab", "main {}\n", AnalyzeRequest::default()).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "unit.fab")).unwrap();
    let body = "not valid !\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    let english = super::default_code_pack(&config).unwrap();
    let equal = Session::new(config.clone().with_locale_pack(english));
    assert!(super::analyze_source(&equal, "unit.fab", &doc, AnalyzeRequest::default()).is_ok());
    let different = Session::new(config.with_locale_pack(crate::locale::latin_locale_pack()));
    assert!(super::analyze_source(&different, "unit.fab", &doc, AnalyzeRequest::default()).is_err());
}
