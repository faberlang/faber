//! Budget-0 ratchet for user-authored kernel fragment plumbing, retired by
//! the 2026-11-26 ruling. Internal `MirDeviceRole::Fragment`, the fragment
//! instantiation/composition passes, survivor checks, `TokenKind::Fragment`,
//! and suffixed `nucleum_fragment_*` diagnostic identities remain legitimate.
//! Test paths may mention retired names to test their rejection.

use std::fs;
use std::path::{Path, PathBuf};

const RETIRED: &[&str] = &[
    "NucleumRole",
    "is_fragment",
    "fragment_definition",
    "nucleum_fragment",
];

fn identifier_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn contains_identifier(source: &str, name: &str) -> bool {
    source.match_indices(name).any(|(start, _)| {
        let end = start + name.len();
        !source[..start]
            .chars()
            .next_back()
            .is_some_and(identifier_char)
            && !source[end..].chars().next().is_some_and(identifier_char)
    })
}

fn production_rs_files(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read source directory") {
        let path = entry.expect("read directory entry").path();
        if path.is_dir() {
            if matches!(
                path.file_name().and_then(|s| s.to_str()),
                Some("tests" | "test_support" | "target")
            ) {
                continue;
            }
            production_rs_files(&path, files);
        } else if path.extension().is_some_and(|s| s == "rs")
            && !path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("_test.rs")
        {
            files.push(path);
        }
    }
}

#[test]
fn retired_kernel_fragment_identities() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    production_rs_files(crates, &mut files);
    assert!(!files.is_empty(), "source scan found no files");
    files.sort();
    let mut hits = Vec::new();
    for path in files {
        let source = fs::read_to_string(&path).expect("read Rust source");
        for &name in RETIRED {
            if if name == "nucleum_fragment" {
                contains_identifier(&source, name)
            } else {
                source.contains(name)
            } {
                hits.push(format!("{}: {name}", path.display()));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "retired kernel fragment identities:\n{}",
        hits.join("\n")
    );
}

#[test]
fn retired_kernel_fragment_identities_boundaries() {
    for &name in RETIRED {
        assert!(contains_identifier(&format!("({name}: true)"), name));
        assert!(!contains_identifier(&format!("{name}_diagnostic"), name));
        assert!(!contains_identifier(&format!("x{name}"), name));
    }
    assert!(!contains_identifier(
        "surviving_nucleum_fragments",
        "nucleum_fragment"
    ));
    assert!(contains_identifier(
        "nucleum_fragment, nucleum_fragment_mode_retired",
        "nucleum_fragment"
    ));
}
