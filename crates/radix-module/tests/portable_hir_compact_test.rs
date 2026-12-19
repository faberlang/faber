//! Compact package portable HIR encoding parity, termination, omission, and size tests.

#![cfg(feature = "hir-fhir")]

use radix_module::codegen::Target;
use radix_module::driver::{
    AnalyzedModule, CarriedProviderUnit, Config, Session, portable_hir_payload_digest, split_frontmatter,
};
use radix_module::program::compile::analyze_prepared_program_name;
use radix_module::services::{
    encode_portable_hir_document, encode_portable_hir_package_document, encode_portable_hir_package_document_compact,
    encode_portable_hir_package_document_with_omitted_providers,
    encode_portable_hir_package_document_with_omitted_providers_compact,
};
use std::collections::BTreeSet;

fn analyze_fixture_package() -> (tempfile::TempDir, String, Config, AnalyzedModule) {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("main.fab");
    let source = concat!(
        "import from \"./outer\" outer\n",
        "import from \"./helper\" helper\n",
        "fn local_math(f32 a, f32 b) → f32 {\n",
        "  let string msg ← \"line1\\nline2\\t\\\"quoted\\\"\\\\slash\"\n",
        "  let int neg ← -42\n",
        "  let int pos ← 42\n",
        "  print msg\n",
        "  print neg + pos\n",
        "  return (a + b) - a\n",
        "}\n",
        "main {\n",
        "  print local_math(1.0, 2.0)\n",
        "  print outer.value(3.0, 4.0)\n",
        "  print helper.label()\n",
        "}\n",
    );
    std::fs::write(&root, source).expect("write main");
    std::fs::write(
        dir.path().join("outer.fab"),
        concat!(
            "import from \"./inner\" inner\n",
            "@ public\n",
            "fn value(f32 a, f32 b) → f32 { return inner.value(a, b) }\n",
        ),
    )
    .expect("write outer");
    std::fs::write(
        dir.path().join("inner.fab"),
        "@ public\nfn value(f32 a, f32 b) → f32 { return (a + b) - a }\n",
    )
    .expect("write inner");
    std::fs::write(
        dir.path().join("helper.fab"),
        "@ public\nfn label() → string { return \"hello\\n+++not-a-marker\\t\\\"ok\\\"\" }\n",
    )
    .expect("write helper");

    let config = Config::default();
    let session = Session::new(config.clone().with_target(Target::HirFhir));
    let root_name = root.to_string_lossy().into_owned();
    let unit = analyze_prepared_program_name(&session, &root_name, source).expect("analyze package");
    (dir, root_name, config, unit)
}

fn assert_document_parity(pretty_doc: &str, compact_doc: &str, label: &str) {
    let pretty_split = split_frontmatter(pretty_doc).expect("pretty frontmatter parses");
    let compact_split = split_frontmatter(compact_doc).expect("compact frontmatter parses");
    let pretty_hir = pretty_split.hir_section().expect("pretty hir section");
    let compact_hir = compact_split.hir_section().expect("compact hir section");

    assert!(
        compact_hir.content.ends_with('\n'),
        "{label}: compact payload must end with trailing newline"
    );
    let compact_body = compact_hir
        .content
        .strip_suffix('\n')
        .expect("trailing newline checked above");
    assert!(
        !compact_body.contains('\n'),
        "{label}: compact payload body must be single-line"
    );
    assert_eq!(
        compact_hir.digest,
        Some(portable_hir_payload_digest(compact_hir.content).as_str()),
        "{label}: compact section digest must match terminated payload bytes"
    );
    assert_eq!(
        pretty_hir.digest,
        Some(portable_hir_payload_digest(pretty_hir.content).as_str()),
        "{label}: pretty section digest must match terminated payload bytes"
    );
    assert!(
        compact_doc.len() < pretty_doc.len(),
        "{label}: compact ({} bytes) must be smaller than pretty ({} bytes)",
        compact_doc.len(),
        pretty_doc.len()
    );
    eprintln!(
        "[portable_hir_compact] {label}: pretty={} bytes (payload={}), compact={} bytes (payload={}), ratio={:.1}%",
        pretty_doc.len(),
        pretty_hir.content.len(),
        compact_doc.len(),
        compact_hir.content.len(),
        (compact_doc.len() as f64 / pretty_doc.len() as f64) * 100.0
    );

    let decoded_pretty = radix_hir_fhir::decode_sexp(pretty_hir.content).expect("pretty decodes");
    let decoded_compact = radix_hir_fhir::decode_sexp(compact_hir.content).expect("compact decodes");
    assert_eq!(decoded_compact, decoded_pretty, "{label}: decoded artifacts differ");

    assert_eq!(
        radix_hir_fhir::encode_sexp(&decoded_compact).expect("reprint pretty from compact"),
        radix_hir_fhir::encode_sexp(&decoded_pretty).expect("reprint pretty from pretty"),
        "{label}: canonical pretty reprints differ"
    );
    assert_eq!(
        radix_hir_fhir::encode_sexp_compact(&decoded_compact).expect("reprint compact from compact"),
        radix_hir_fhir::encode_sexp_compact(&decoded_pretty).expect("reprint compact from pretty"),
        "{label}: canonical compact reprints differ"
    );
}

#[test]
fn compact_package_document_matches_pretty_and_keeps_default_unchanged() {
    let (_dir, root_name, config, unit) = analyze_fixture_package();

    let default_doc = encode_portable_hir_package_document(&root_name, &unit, &config, false)
        .expect("default pretty package encodes");
    let direct_doc = encode_portable_hir_document(&root_name, &unit, "", None).expect("direct pretty encodes");
    assert_eq!(
        default_doc, direct_doc,
        "default package emit must stay byte-for-byte identical to canonical pretty emit"
    );

    let compact_doc = encode_portable_hir_package_document_compact(&root_name, &unit, &config, false)
        .expect("compact package encodes");
    assert_document_parity(&default_doc, &compact_doc, "full-package");

    let pretty_widened =
        encode_portable_hir_package_document(&root_name, &unit, &config, true).expect("widened pretty encodes");
    let compact_widened = encode_portable_hir_package_document_compact(&root_name, &unit, &config, true)
        .expect("widened compact encodes");
    assert_document_parity(&pretty_widened, &compact_widened, "full-package-widened");
}

#[test]
fn compact_package_document_with_omitted_providers_matches_pretty() {
    let (_dir, root_name, config, unit) = analyze_fixture_package();
    let mut omitted = BTreeSet::new();
    omitted.insert("./helper".to_owned());

    let pretty_doc =
        encode_portable_hir_package_document_with_omitted_providers(&root_name, &unit, &config, false, &omitted)
            .expect("pretty omitted encodes");
    let compact_doc = encode_portable_hir_package_document_with_omitted_providers_compact(
        &root_name, &unit, &config, false, &omitted,
    )
    .expect("compact omitted encodes");
    assert_document_parity(&pretty_doc, &compact_doc, "omitted-helper");

    let pretty_split = split_frontmatter(&pretty_doc).expect("pretty frontmatter");
    let decoded = radix_hir_fhir::decode_sexp(pretty_split.hir_section().expect("hir").content).expect("decodes");
    assert!(
        !decoded.provider_units.contains_key("./helper"),
        "omitted provider must be absent"
    );
    assert!(
        decoded.provider_units.contains_key("./outer"),
        "non-omitted provider must remain"
    );

    let pretty_widened =
        encode_portable_hir_package_document_with_omitted_providers(&root_name, &unit, &config, true, &omitted)
            .expect("pretty omitted widened encodes");
    let compact_widened =
        encode_portable_hir_package_document_with_omitted_providers_compact(&root_name, &unit, &config, true, &omitted)
            .expect("compact omitted widened encodes");
    assert_document_parity(&pretty_widened, &compact_widened, "omitted-helper-widened");
}

#[test]
fn compact_package_document_preserves_admission_failures() {
    let (_dir, root_name, config, mut unit) = analyze_fixture_package();
    unit.provider_units.insert(
        "./failed_provider",
        CarriedProviderUnit::Failed { message: "synthetic provider failure".to_owned() },
    );
    let pretty_err = encode_portable_hir_package_document(&root_name, &unit, &config, false)
        .expect_err("pretty must reject failed provider");
    let compact_err = encode_portable_hir_package_document_compact(&root_name, &unit, &config, false)
        .expect_err("compact must reject failed provider");
    assert_eq!(compact_err.len(), pretty_err.len());
    assert_eq!(compact_err[0].message, pretty_err[0].message);

    let omitted = BTreeSet::from(["./failed_provider".to_owned()]);
    let pretty_omit_err =
        encode_portable_hir_package_document_with_omitted_providers(&root_name, &unit, &config, false, &omitted)
            .expect_err("pretty must never omit failed provider");
    let compact_omit_err = encode_portable_hir_package_document_with_omitted_providers_compact(
        &root_name, &unit, &config, false, &omitted,
    )
    .expect_err("compact must never omit failed provider");
    assert_eq!(compact_omit_err.len(), pretty_omit_err.len());
    assert_eq!(compact_omit_err[0].message, pretty_omit_err[0].message);
}
