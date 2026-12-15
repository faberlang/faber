//! Retirement guard for the deleted AIR visitor (defect-audit design note).
//!
//! `radix-air::visit` was a public `AirVisitor` trait plus five `walk_*`
//! functions whose only implementor was its own `visit_test.rs`. Every
//! production AIR traversal hand-rolls a payload-aware `match AirExpr`
//! instead, so the visitor never earned a second implementor and is retired.
//! This guard keeps it retired: it reddens if the crate again declares a
//! standalone visitor module.

use std::fs;
use std::path::{Path, PathBuf};

fn rust_sources(dir: &Path, out: &mut Vec<(PathBuf, String)>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push((path.clone(), fs::read_to_string(&path).unwrap_or_default()));
        }
    }
}

#[test]
fn air_crate_declares_no_standalone_visitor() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut sources = Vec::new();
    rust_sources(&src, &mut sources);
    assert!(
        !sources.is_empty(),
        "no rust sources under {}",
        src.display()
    );

    let offenders: Vec<String> = sources
        .iter()
        .filter(|(path, text)| {
            path.file_name().is_some_and(|name| name == "visit.rs")
                || text.contains("trait AirVisitor")
                || text.contains("mod visit;")
        })
        .map(|(path, _)| path.display().to_string())
        .collect();

    assert!(
        offenders.is_empty(),
        "the retired AIR visitor is back (S04-2): {offenders:?}"
    );
}
