//! Exercise Norma CSV package linking and length-derived windows.

use super::clif_harness_test::{ClifPackageRequest, run_package_clif_jit};
use super::*;

#[test]
fn package_mir_norma_csv_links_and_executes() {
    let dir = crate::test_support::test_temp_dir("norma-csv-link");
    let src = dir.join("pkg/src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("pkg/faber.toml"),
        r#"
[package]
name = "csv-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++

import from "norma:csv"

main {
    let list<list<string>> grid ← csv.parse("a,b\n")
    print grid.length()
    print csv.stringify(grid)
    print csv.stringify(csv.parse("a,b\r\n"))
}
"#,
    )
    .unwrap();
    let library_home = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let out =
        run_package_clif_jit(&ClifPackageRequest::entry(&entry).with_library_home(library_home));
    assert_eq!(out.assert_ok(), &["1", "a,b", "a,b"]);
}

#[test]
fn package_mir_text_slice_length_bounds() {
    let dir = crate::test_support::test_temp_dir("text-slice-length-bounds");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "text-slice-bounds"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    for (slice, expected) in [
        ("row[row.length() - 1 ‥ row.length()]", "b"),
        ("row[0 ‥ row.length() - 1]", "a"),
        ("row[0 ‥ 1]", "a"),
    ] {
        fs::write(
            &entry,
            format!("+++\nlocale = \"en\"\n+++\nmain {{\n    let string row ← \"ab\"\n    print {slice}\n}}\n"),
        )
        .unwrap();
        let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
        assert_eq!(out.assert_ok(), &[expected], "{slice}");
    }
}

#[test]
fn package_mir_text_slice_direct_length_bounds() {
    let dir = crate::test_support::test_temp_dir("text-slice-direct-length");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "text-slice-direct-length"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++
main {
    let string row ← "ab"
    print row[0 ‥ row.length()]
    print row[row.length() ‥ row.length()]
    let list<signed> values ← [10, 20, 30]
    print values[0 ‥ values.length() - 1].length()
}
"#,
    )
    .unwrap();
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert_eq!(out.assert_ok(), &["ab", "", "2"]);
}

#[test]
fn package_mir_text_slice_wide_bound_out_of_range() {
    let dir = crate::test_support::test_temp_dir("text-slice-wide-bound");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "text-slice-wide-bound"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"+++
locale = "en"
+++
main {
    let string row ← "ab"
    print row[0 ‥ row.length() + 9223372036854775807]
}
"#,
    )
    .unwrap();
    let out = run_package_clif_jit(&ClifPackageRequest::entry(&entry));
    assert!(!out.prepare_failed, "compile failed: {}", out.stderr);
    assert!(
        matches!(out.exit_code, Some(65 | 70)),
        "a wide endpoint must trap with exit 65 or 70, got {:?}:\n{}",
        out.exit_code,
        out.stderr
    );
    assert!(out.stdout_lines.is_empty());
}

#[test]
fn package_mir_norma_kir_launch_links_and_executes() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = run_package_clif_jit(
        &ClifPackageRequest::entry(root.join("corpus/norma/kir/launch"))
            .with_library_home(root.join("native")),
    );
    out.assert_ok();
}

#[test]
fn package_mir_norma_kir_decode_links_and_executes() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = run_package_clif_jit(
        &ClifPackageRequest::entry(root.join("corpus/norma/kir/decode"))
            .with_library_home(root.join("native")),
    );
    out.assert_ok();
}

#[test]
fn package_mir_norma_kir_direct_decode_two_extractions() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = fs::read_to_string(root.join("corpus/norma/kir/decode/src/main.fab")).unwrap();
    let helpers = source
        .split("fn descriptor()")
        .nth(1)
        .unwrap()
        .split("fn outcome(")
        .next()
        .unwrap();
    let dir = crate::test_support::test_temp_dir("kir-direct-two-extractions");
    let src = dir.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "kir-direct-two-extractions"
version = "1.0.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
[locale]
locale = "en"
"#,
    )
    .unwrap();
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        format!(
            r#"+++
locale = "en"
+++
import from "norma:kir" let kir
import from "norma:sexp" let sexp
import from "norma:value" let value
fn descriptor(){helpers}
main {{
    do {{
        let string single ← envelope(descriptor(), "1")
        let list<kir.Envelope> decoded ← kir.decode(single ↦ list<b8>, limits())
        let value root ← decoded[0].descriptor ↦ value
        let value fragment_value ← value.get(root, "fragments")
        let list<value> fragments ← fragment_value ↦ list<value> ⊥ empty
        let value feature_value ← value.get(root, "features")
        let list<value> features ← feature_value ↦ list<value> ⊥ empty
        assert fragments.length() ≡ 2
        assert features.length() ≡ 2
        print value.get(fragments[0], "elem") ↦ string ⊥ ""
        print features[1] ↦ string ⊥ ""
    }} catch err {{ panic "KIR decode failed" }}
}}
"#
        ),
    )
    .unwrap();
    let out = run_package_clif_jit(
        &ClifPackageRequest::entry(&entry).with_library_home(root.join("native")),
    );
    assert_eq!(out.assert_ok(), &["i4", "dot"]);
}
