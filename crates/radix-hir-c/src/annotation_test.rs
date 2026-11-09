//! Visibility markers do not change C output; other annotation families stay refused.

use crate::test_support::{inline, program, rejected_construct};
use crate::{CCodegen, error::UNSUPPORTED_ISSUE};
use radix_codegen_shared::Codegen;
use radix_diagnostics::Span;
use radix_hir::{HirAnnotation, HirItemKind};
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

#[test]
fn public_metadata_preserves_item_and_member_output_in_both_locales() {
    for (name, source) in [
        (
            "export_annotation.fab",
            include_str!("../tests/fixtures/run/export_annotation.fab"),
        ),
        (
            "export_annotation_la.fab",
            include_str!("../tests/fixtures/run/export_annotation_la.fab"),
        ),
    ] {
        let without_markers = source
            .lines()
            .filter(|line| {
                !matches!(
                    line.trim(),
                    "@ public" | "@ public { }" | "@ publica" | "@ publica { }"
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(program(name, source), program(name, &without_markers));
    }
}

#[test]
fn authored_english_hir_visibility_families_are_also_ignored() {
    // Lowering normally canonicalizes visibility names. Older/authored HIR may retain
    // the English family, which must be accepted at every item and member guard too.
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(
        &session,
        "export_annotation.fab",
        include_str!("../tests/fixtures/run/export_annotation.fab"),
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let original = CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("canonical visibility metadata");
    let public = analyzed.interner.intern("public");
    for item in &mut analyzed.hir.items {
        for annotation in &mut item.annotations {
            annotation.family = public;
        }
        if let HirItemKind::Struct(genus) = &mut item.kind {
            for field in &mut genus.fields {
                for annotation in &mut field.annotations {
                    annotation.family = public;
                }
            }
            for method in &mut genus.methods {
                for annotation in &mut method.annotations {
                    annotation.family = public;
                }
            }
        }
    }
    let authored = CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("authored visibility metadata");
    assert_eq!(authored.code, original.code);
}

#[test]
fn futura_annotations_are_refused_by_name() {
    for annotation in ["@ future", "@ future { }"] {
        let source = format!("{annotation}\nfn f() → void {{\n    return\n}}\nmain {{\n}}");
        assert_eq!(
            rejected_construct("futura.fab", &inline(&source)),
            "futura annotation (async functions are not supported)"
        );
    }
}

#[test]
fn async_entries_are_refused_by_name() {
    assert_eq!(
        rejected_construct("async_entry.fab", &inline("async_main {\n}")),
        "async entry"
    );
}

#[test]
fn public_metadata_does_not_hide_meaningful_annotations() {
    assert_eq!(
        rejected_construct(
            "json_annotation.fab",
            include_str!("../tests/fixtures/reject/json_annotation.fab"),
        ),
        "annotation"
    );
}

#[test]
fn meaningful_and_unknown_annotations_keep_structured_refusals() {
    for package in [false, true] {
        for (site, expected) in [
            ("function", "annotation"),
            ("class", "annotation"),
            ("field", "field annotation"),
            ("method", "method annotation"),
            ("entry", "entry annotation"),
        ] {
            for family in ["json", "application_metadata"] {
                assert_annotation_refusal(site, family, package, expected);
            }
        }
        // The entry guard is deliberately stricter, even for visibility metadata.
        for family in ["public", "publica"] {
            assert_annotation_refusal("entry", family, package, "entry annotation");
        }
    }
}

fn assert_annotation_refusal(site: &str, family: &str, package: bool, expected: &str) {
    // Inject metadata after analysis to exercise the leaf's guards independently of
    // annotation-contract validation and shared target admission.
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(
        &session,
        "case.fab",
        &inline(
            "class Counter {\n    mut int total = 0\n    fn value() → int {\n        return self.total\n    }\n}\nfn top() → int {\n    return 1\n}\nmain {\n    print top()\n}",
        ),
        AnalyzeRequest::default(),
    )
    .expect("analysis");
    let annotation = HirAnnotation::with_fields(
        analyzed.interner.intern(family),
        Vec::new(),
        Span::new(0, 0),
    );
    match site {
        "entry" => analyzed.hir.entry_annotations.push(annotation),
        "function" => analyzed.hir.items[1].annotations.push(annotation),
        "class" => analyzed.hir.items[0].annotations.push(annotation),
        "field" | "method" => {
            let HirItemKind::Struct(genus) = &mut analyzed.hir.items[0].kind else {
                panic!("expected a class");
            };
            if site == "field" {
                genus.fields[0].annotations.push(annotation);
            } else {
                genus.methods[0].annotations.push(annotation);
            }
        }
        _ => panic!("unknown annotation site: {site}"),
    }
    let mut emitter = CCodegen::new(&analyzed.hir, &analyzed.interner);
    if package {
        emitter.set_package_emission();
    }
    let error = emitter
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect_err("non-ignorable annotation must refuse emission");
    for (name, value) in [
        ("issue", UNSUPPORTED_ISSUE),
        ("target", "c"),
        ("construct", expected),
    ] {
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == name && arg.value == value),
            "{site}, {family}, package={package}: {:?}",
            error.args
        );
    }
}
