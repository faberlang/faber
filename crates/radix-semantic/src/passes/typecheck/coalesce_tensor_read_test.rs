//! `coalesce` defaults an absent operand, and a tensor element read is never
//! absent, so it must not carry a fallback.
//!
//! A tensor element read is plain: an index outside the shape is refused or
//! traps rather than yielding `none`. Three `corpus/product` cases nonetheless
//! defaulted such reads with `coalesce`, which was refused with
//! `expression_type_mismatch` (E0877). The shipped files analyze clean through
//! the production entry point, and restoring the fallback beside each read is
//! refused by that identity, which is what proves the read plain: the refusal
//! fires only on a left operand that cannot be none. A runtime index that the
//! bounds rules do not prove is plain in the same way.

use crate::PassConfig;
use crate::locale::LocalePack;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;
use std::fs;
use std::path::PathBuf;

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

fn error_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let fixture = crate::test_support::analyze_source_with_config(source, config);
    fixture
        .result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

/// The Faber source of a sectioned corpus case file (`+++ faber` section).
fn corpus_source(relative: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product")
        .join(relative);
    let text = fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {path:?}: {err}"));
    let mut source = String::new();
    let mut in_faber = false;
    for line in text.lines() {
        if let Some(tag) = line.strip_prefix("+++ ") {
            in_faber = tag.trim() == "faber";
            continue;
        }
        if in_faber {
            source.push_str(line);
            source.push('\n');
        }
    }
    source
}

fn assert_shipped_clean_with_plain_read(relative: &str, read: &str, fallback: &str) {
    let source = corpus_source(relative);
    assert!(source.contains(read), "{relative} must still read {read}");
    assert_eq!(error_ids(&source), [], "{relative} must analyze clean");
    let restored = source.replacen(read, &format!("{read} coalesce {fallback}"), 1);
    assert_ne!(restored, source, "{relative} must contain {read}");
    assert_eq!(
        error_ids(&restored),
        [Some(DiagnosticId::ExpressionTypeMismatch)],
        "{relative}: {read} is plain, so a fallback is refused"
    );
}

#[test]
fn loop_binder_read_bounded_by_the_axis_extent_is_plain() {
    assert_shipped_clean_with_plain_read(
        "kernel-copy-into-elementwise/src/main.fab",
        "t[[i, j]]",
        "0.0",
    );
}

#[test]
fn literal_reads_of_backward_gradients_are_plain() {
    assert_shipped_clean_with_plain_read(
        "kernel-generic-backward/src/main.fab",
        "gx[[0, 0]]",
        "0.0",
    );
    assert_shipped_clean_with_plain_read(
        "kernel-generic-backward/src/main.fab",
        "gb24[[1, 3]]",
        "0.0",
    );
}

#[test]
fn literal_get_read_after_a_generic_mut_write_through_is_plain() {
    // The standalone entry point resolves no imports, so the imported
    // size-generic writer of `imported-generic-mut-parameter-write-through`
    // is declared beside its caller.
    let source = "fn copy_into<size T, size D>(tensor<f32, [T, D]> input, mut tensor<f32, [T, D]> output) → void {\n    output ⇇ input\n}\nmain {\n    let tensor<f32, [2, 2]> input ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>\n    mut tensor<f32, [2, 2]> output ← [[0.0, 0.0], [0.0, 0.0]] ↦ tensor<f32, [2, 2]>\n    copy_into<size 2, size 2>(input, mut output)\n    print output.get([1, 0])\n}\n";
    assert_eq!(error_ids(source), []);
    let restored = source.replace(
        "print output.get([1, 0])\n",
        "print output.get([1, 0]) coalesce 0.0 ∷ f32\n",
    );
    assert_eq!(
        error_ids(&restored),
        [Some(DiagnosticId::ExpressionTypeMismatch)]
    );
}

#[test]
fn runtime_index_read_is_plain_in_the_same_way() {
    let source = "fn pick(tensor<f32, [4]> xs, signed i) → f32 {\n    return xs[[i]]\n}\n";
    assert_eq!(error_ids(source), []);
    let defaulted = source.replace("xs[[i]]\n", "xs[[i]] coalesce 0.0\n");
    assert_eq!(
        error_ids(&defaulted),
        [Some(DiagnosticId::ExpressionTypeMismatch)]
    );
}
