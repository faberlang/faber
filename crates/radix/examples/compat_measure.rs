//! Measure the public column of the grammar × target compatibility matrices.
//!
//! ```text
//! cargo run -q -p radix --example compat_measure --features mir-clif -- faber
//! ```
//!
//! Each argument names one column: `faber` (the HIR application lane, round-trip
//! health of the Faber source emitter). Every `.fab` file under
//! `corpus/reference/` is measured, and one tab-separated line per file and
//! column goes to stdout:
//!
//! ```text
//! <path relative to corpus/reference/>  <column>  <verdict>
//! ```
//!
//! The verdict is `capable`, `gap:<why>`, or not analyzable (`no-hir` for the
//! `faber` lane): the exemplum does not get as far as the lane's classifier, so
//! it counts toward neither side of the matrix. `scripta/emit-compat-json.py`
//! turns the lines into `corpus/reference/measurement/compat/<column>.json`.

use radix::module::codegen::coverage::{HirCoverageTarget, classify_hir_coverage};
use radix::module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix::module::mir::{CapabilityGap, Lowerability};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const COLUMNS: [&str; 1] = ["faber"];

fn main() -> ExitCode {
    // The exempla carry build-time `praefixum` sites; the matrix harness folds
    // them through the linked Cranelift JIT, so measure them the same way
    // instead of refusing them as `praefixum_unsupported`.
    faber_cli::package::register_clif_runtime();
    let columns: Vec<String> = std::env::args().skip(1).collect();
    if columns.is_empty()
        || columns
            .iter()
            .any(|column| !COLUMNS.contains(&column.as_str()))
    {
        eprintln!(
            "usage: compat_measure <column>...   (columns: {})",
            COLUMNS.join(", ")
        );
        return ExitCode::from(2);
    }

    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference");
    let corpus = corpus.canonicalize().unwrap_or(corpus);
    let mut files = Vec::new();
    if let Err(error) = collect_exempla(&corpus, &mut files) {
        eprintln!(
            "compat_measure: cannot read corpus {}: {error}",
            corpus.display()
        );
        return ExitCode::FAILURE;
    }
    files.sort();

    let session = Session::new(Config::default());
    for file in &files {
        let key = file
            .strip_prefix(&corpus)
            .unwrap_or(file)
            .display()
            .to_string()
            .replace('\\', "/");
        for column in &columns {
            let cell = faber_cell(&session, file);
            println!("{key}\t{column}\t{cell}");
        }
    }
    ExitCode::SUCCESS
}

fn collect_exempla(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let file_type = std::fs::metadata(&path)?.file_type();
        if file_type.is_dir() {
            collect_exempla(&path, out)?;
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("fab") {
            out.push(path);
        }
    }
    Ok(())
}

/// HIR lane: one frontend pass, then the Faber source emitter's classifier.
fn faber_cell(session: &Session, file: &Path) -> String {
    let Ok(source) = std::fs::read_to_string(file) else {
        return "no-hir".to_owned();
    };
    let name = file.display().to_string();
    match analyze_source(session, &name, &source, AnalyzeRequest::default()) {
        Ok(unit) if !unit.diagnostics.iter().any(radix::Diagnostic::is_error) => {
            match classify_hir_coverage(HirCoverageTarget::Faber, &unit.hir, &unit.types) {
                Lowerability::Capable => "capable".to_owned(),
                Lowerability::Rejected(gaps) => {
                    let slugs: Vec<_> = gaps.iter().map(CapabilityGap::slug).collect();
                    format!("gap:{}", slugs.join(","))
                }
            }
        }
        _ => "no-hir".to_owned(),
    }
}
