//! Compact package portable HIR encoding parity, termination, omission, and size tests.

#![cfg(feature = "hir-fhir")]

use radix_module::codegen::Target;
use radix_module::driver::{
    AnalyzedModule, CarriedProviderUnit, Config, Session, portable_hir_payload_digest, split_frontmatter,
};
use radix_module::program::compile::analyze_prepared_program_name;
use radix_module::services::{
    adapt_decoded_hir_host_floats, encode_portable_hir_document, encode_portable_hir_package_document,
    encode_portable_hir_package_document_compact, encode_portable_hir_package_document_with_omitted_providers,
    encode_portable_hir_package_document_with_omitted_providers_compact, prepare_portable_hir_package_document,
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
        "  let signed neg ← -42\n",
        "  let signed pos ← 42\n",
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
    assert_eq!(compact_err[0].diagnostic_id, pretty_err[0].diagnostic_id);
    assert_eq!(compact_err[0].code, pretty_err[0].code);
    assert_eq!(compact_err[0].args, pretty_err[0].args);

    let omitted = BTreeSet::from(["./failed_provider".to_owned()]);
    let pretty_omit_err =
        encode_portable_hir_package_document_with_omitted_providers(&root_name, &unit, &config, false, &omitted)
            .expect_err("pretty must never omit failed provider");
    let compact_omit_err = encode_portable_hir_package_document_with_omitted_providers_compact(
        &root_name, &unit, &config, false, &omitted,
    )
    .expect_err("compact must never omit failed provider");
    assert_eq!(compact_omit_err.len(), pretty_omit_err.len());
    assert_eq!(compact_omit_err[0].diagnostic_id, pretty_omit_err[0].diagnostic_id);
    assert_eq!(compact_omit_err[0].code, pretty_omit_err[0].code);
    assert_eq!(compact_omit_err[0].args, pretty_omit_err[0].args);
}

#[test]
fn post_decode_host_float_widen_preserves_graphics_stage_roots_and_validates() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("main.fab");
    let source = "import from \"./helper\" let { device, host }\nfn stage(f32 a, f32 b) → f32 { return device(a, b) }\nfn host_only(f32 a, f32 b) → f32 { return (a + b) - a }\nmain {\n  let f32 ? ← host_only(1.0, 2.0)\n  let f32 ? ← host(1.0, 2.0)\n}\n";
    std::fs::write(&root, source).unwrap();
    std::fs::write(
        dir.path().join("helper.fab"),
        "@ public\nfn device(f32 a, f32 b) → f32 { return (a + b) - a }\n@ public\nfn host(f32 a, f32 b) → f32 { return (a + b) - a }\n",
    )
    .unwrap();
    let config = Config::default().with_target(Target::HirFhir);
    let session = Session::new(config.clone());
    let mut unit = analyze_prepared_program_name(&session, root.to_str().unwrap(), source).unwrap();
    let stage_id = unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_module::hir::HirItemKind::Function(func) if unit.interner.resolve(func.name) == "stage" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("stage function must exist");
    unit.graphics_stage_roots.insert(stage_id);

    let canonical = prepare_portable_hir_package_document(root.to_str().unwrap(), &unit, &config, false).unwrap();
    let widened = prepare_portable_hir_package_document(root.to_str().unwrap(), &unit, &config, true).unwrap();

    let fn_has_conversion =
        |hir: &radix_module::hir::HirModule, interner: &radix_module::lexer::Interner, name: &str| {
            hir.items
                .iter()
                .find_map(|item| match &item.kind {
                    radix_module::hir::HirItemKind::Function(func) if interner.resolve(func.name) == name => {
                        Some(format!("{func:?}").contains("Conversion"))
                    }
                    _ => None,
                })
                .unwrap_or_else(|| panic!("missing function `{name}`"))
        };
    let loaded_canonical = radix_module::hir::artifact::load_hir_sexp(
        split_frontmatter(&canonical.text)
            .unwrap()
            .hir_section()
            .unwrap()
            .content,
    )
    .unwrap();
    assert!(!fn_has_conversion(
        &loaded_canonical.hir,
        &loaded_canonical.interner,
        "host_only"
    ));

    let loaded_widened = radix_module::hir::artifact::load_hir_sexp(
        split_frontmatter(&widened.text)
            .unwrap()
            .hir_section()
            .unwrap()
            .content,
    )
    .unwrap();
    assert!(
        fn_has_conversion(&loaded_widened.hir, &loaded_widened.interner, "host_only"),
        "host-only function must widen post-decode"
    );
    assert!(
        !fn_has_conversion(&loaded_widened.hir, &loaded_widened.interner, "stage"),
        "graphics stage root must remain narrow post-decode"
    );
    let helper = loaded_widened
        .provider_units
        .get("./helper")
        .unwrap()
        .lock_unit()
        .unwrap();
    assert!(
        !fn_has_conversion(&helper.hir, &helper.interner, "device"),
        "provider helper demanded by graphics stage root must remain narrow"
    );
    assert!(
        fn_has_conversion(&helper.hir, &helper.interner, "host"),
        "unreached provider host helper must widen post-decode"
    );

    // Public entry point validates arbitrary caller-owned artifacts before reconstruction.
    let mut bad = canonical.artifact;
    bad.schema_version = bad.schema_version.wrapping_add(1);
    let err = adapt_decoded_hir_host_floats(bad, &config).expect_err("invalid artifact must be rejected");
    assert!(!err.is_empty());
}
