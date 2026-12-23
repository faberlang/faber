//! The two `⇇` reference cases analyze cleanly through the real pipeline with norma's
//! library: `sink-into.fab` parses, and a class implementing norma's `Sink<T>`
//! beside an authored `import from "norma:console"` is not a second sinking
//! contract (E1485).

use super::*;
use std::fs;
use std::path::PathBuf;

fn temp_root(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "radix-program-sinking-contract-{label}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

/// The `+++ faber` section of a tracked corpus case.
fn faber_section(case: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/operator/sink-into")
        .join(case);
    let text = fs::read_to_string(&path).unwrap_or_else(|error| panic!("read {path:?}: {error}"));
    let (_, faber) = text
        .split_once("\n+++ faber\n")
        .unwrap_or_else(|| panic!("{case} has no `+++ faber` section"));
    faber
        .split_once("\n+++ ")
        .map_or(faber, |(faber, _)| faber)
        .to_owned()
}

/// Analyze `source` as a package entry beside the real norma library.
fn error_diagnostics(label: &str, source: &str) -> Vec<Diagnostic> {
    let seams = crate::test_support::test_mir_seams();
    let dir = temp_root(label);
    fs::write(dir.join("main.fab"), source).expect("write entry");
    let config = Config::default()
        .with_target((seams.executed_lane_target)(&Config::default(), &dir).unwrap())
        .with_library_home(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native"));
    let diagnostics = match analyze_package(&config, &dir, &seams.analysis) {
        Ok(program) => program
            .diagnostics
            .into_iter()
            .filter(Diagnostic::is_error)
            .collect(),
        Err(diagnostics) => diagnostics,
    };
    let _ = fs::remove_dir_all(&dir);
    diagnostics
}

#[test]
fn sink_into_cases_analyze_clean_beside_the_console_import() {
    for case in ["sink-into.fab", "stateless-constant-sink.fab"] {
        let diagnostics = error_diagnostics(case.trim_end_matches(".fab"), &faber_section(case));
        assert!(
            diagnostics.is_empty(),
            "{case} must analyze without errors, got {diagnostics:?}"
        );
    }
}
