//! Cross-module kernel field provenance through the source import pipeline.

use super::{english_config, temp_dir};
use crate::diagnostics::DiagnosticId;
use std::fs;

const CLASS: &str = r#"@ public
class Cache<size N> {
    mut tensor<f32, [N]> keys
    mut tensor<f32, [N]> values
}
"#;
const KERNEL: &str = r#"@ public
kernel write_pair(mut tensor<f32, [2]> a, mut tensor<f32, [2]> b) → void {
    for from a at [i] thread lane {
        a[[i]] ← 1.0
        b[[i]] ← 2.0
    }
}
"#;

#[test]
fn imported_tensor_fields_kernel_provenance() {
    let (_temp, root) = temp_dir("borrow-imported-fields");
    fs::write(
        root.join("cache.fab"),
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{CLASS}"),
    )
    .unwrap();
    let path = root.join("main.fab");
    let session = crate::driver::Session::new(english_config());
    for imported in [true, false] {
        let declaration = if imported {
            "import from \"./cache\" let c\n".to_owned()
        } else {
            CLASS.to_owned()
        };
        let ty = if imported { "c.Cache" } else { "Cache" };
        let source = format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n{declaration}\n{KERNEL}\nfn store(mut {ty}<size 2> cache) → void {{\n    write_pair(mut cache.keys, mut cache.values)\n}}\nmain {{}}\n"
        );
        fs::write(&path, &source).unwrap();
        let result = crate::program::analyze_prepared_program_path(&session, &path, &source);
        assert!(result.is_ok(), "imported={imported}: {:?}", result.err());
    }
    for arguments in ["mut p.keys, mut p.values", "mut t, mut t", "mut t, mut alias"] {
        let source = format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./cache\" let c\n{KERNEL}\nmain {{\n    mut tensor<f32, [2]> t ← tf32[2] {{}}\n    mut c.Cache<size 2> p ← c.Cache<size 2> {{ keys = t, values = t }}\n    mut tensor<f32, [2]> alias ← t\n    write_pair({arguments})\n}}\n"
        );
        fs::write(&path, &source).unwrap();
        let errors = crate::program::analyze_prepared_program_path(&session, &path, &source)
            .err()
            .expect("overlap must be refused");
        assert!(
            errors
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
            "{arguments}: {errors:?}"
        );
    }
}

#[test]
fn imported_tensor_fields_corpus_checks() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/borrow/imported-tensor-fields");
    let path = root.join("main.fab");
    let source = fs::read_to_string(&path).unwrap();
    let session = crate::driver::Session::new(english_config());
    let result = crate::program::analyze_prepared_program_path(&session, &path, &source);
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn imported_list_field_indices_with_unproven_overlap_are_rejected() {
    let (_temp, root) = temp_dir("borrow-imported-list-field-overlap");
    fs::write(root.join("cache.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nclass Cache {\n    mut list<tensor<f32, [2]>> keys\n    mut list<tensor<f32, [2]>> values\n}\n").unwrap();
    let path = root.join("main.fab");
    let session = crate::driver::Session::new(english_config());
    let source = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./cache\" let c\n{KERNEL}\nfn store(mut c.Cache cache, signed i, signed j) → void {{\n    write_pair(mut cache.keys[i], mut cache.keys[j])\n}}\nmain {{}}\n"
    );
    fs::write(&path, &source).unwrap();
    let errors = crate::program::analyze_prepared_program_path(&session, &path, &source)
        .err()
        .expect("unproven indices must be refused");
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
        "{errors:?}"
    );
}

#[test]
fn imported_indexed_fields_provenance() {
    let (_temp, root) = temp_dir("borrow-imported-indexed-fields");
    fs::write(root.join("cache.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nclass Cache {\n    mut list<tensor<f32, [2]>> keys\n    mut list<tensor<f32, [2]>> values\n}\n").unwrap();
    let path = root.join("main.fab");
    let session = crate::driver::Session::new(english_config());
    for (values, accepted) in [("v", true), ("t", false)] {
        let source = format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./cache\" let c\n{KERNEL}\nmain {{\n    mut tensor<f32, [2]> t ← tf32[2] {{}}\n    mut tensor<f32, [2]> v ← tf32[2] {{}}\n    mut c.Cache p ← c.Cache {{ keys = [t], values = [{values}] }}\n    write_pair(mut p.keys[0], mut p.values[0])\n}}\n"
        );
        fs::write(&path, &source).unwrap();
        let result = crate::program::analyze_prepared_program_path(&session, &path, &source);
        if accepted {
            assert!(result.is_ok(), "{values}: {:?}", result.err());
        } else {
            let errors = result.err().expect("shared elements must be refused");
            assert!(
                errors
                    .iter()
                    .any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)),
                "{errors:?}"
            );
        }
    }
    for body in [
        "fn store(mut c.Cache p) → void { write_pair(mut p.keys[0], mut p.values[0]) }\nmain {}".to_owned(),
        "main { mut tensor<f32, [2]> t ← tf32[2] {}\n mut tensor<f32, [2]> v ← tf32[2] {}\n mut c.Cache p ← c.Cache { keys = [t], values = [v] }\n p.values ← [t]\n write_pair(mut p.keys[0], mut p.values[0]) }".to_owned(),
    ] {
        let source = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./cache\" let c\n{KERNEL}\n{body}\n");
        fs::write(&path, &source).unwrap();
        let errors = crate::program::analyze_prepared_program_path(&session, &path, &source).err().expect("unknown elements must be refused");
        assert!(errors.iter().any(|d| d.diagnostic_id == Some(DiagnosticId::KernelArgumentOverlap)), "{errors:?}");
    }
}
