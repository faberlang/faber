//! Test-only parser-backed range-word corpus gate and fixture proofs.
//!
//! The shell-facing script runs these named tests instead of the `faber` product codemod command.
//! The actual gate uses the same per-file reader selection as the command adapter, which delegates
//! to radix-module's `rewrite_zero_start_range_heads` service.

use std::fs;
use std::path::{Path, PathBuf};

/// Resolve a file's reader locale and delegate its complete source to the span-based service.
fn codemod_range_word(
    path: &Path,
    source: &str,
) -> Result<radix::services::RangeWordCodemod, String> {
    let session = super::format::format_session(path, None, source).map_err(|diagnostic| {
        let code = diagnostic.code.as_deref().unwrap_or("DIAG");
        let issue = diagnostic
            .args
            .iter()
            .find(|arg| arg.name == "issue")
            .map_or("unknown", |arg| arg.value.as_str());
        format!("{code}:{issue}")
    })?;
    let pack = session
        .config
        .locale_pack
        .as_ref()
        .ok_or_else(|| "reader locale did not resolve".to_owned())?;
    radix::services::rewrite_zero_start_range_heads(pack, source)
}

const ROOTS: [&str; 2] = ["corpus", "lib/norma"];
const EXCLUDED_ROOTS: [&str; 1] = ["corpus/reference"];

/// A keep-list entry. A reason that starts with `deferred migration:` marks a source whose
/// written-zero head is kept deliberately until its clif-jit outcome equivalence is established;
/// the sweep accepts its remaining drift but still reports it once the head is gone.
#[derive(Debug, Clone)]
struct KeepEntry {
    path: String,
    deferred: bool,
}

#[derive(Debug, Default)]
struct SweepReport {
    drift: Vec<String>,
    refused: Vec<String>,
    stale: Vec<String>,
}

fn load_keep(root: &Path) -> Result<Vec<KeepEntry>, String> {
    let path = root.join("scripta/check-range-word-sweep.keep");
    let text = fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut entries = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let (name, reason) = line.split_once('\t').ok_or_else(|| {
            format!(
                "{}:{}: expected `path<TAB>reason`",
                path.display(),
                index + 1
            )
        })?;
        let name = name.trim();
        if name.is_empty() || reason.trim().is_empty() {
            return Err(format!(
                "{}:{}: expected `path<TAB>reason`",
                path.display(),
                index + 1
            ));
        }
        let entry = KeepEntry {
            path: name.to_owned(),
            deferred: reason.trim_start().starts_with("deferred migration:"),
        };
        if !entry_path(root, &entry).is_file() {
            return Err(format!("keep entry {} is not a file", entry.path));
        }
        if !entries
            .iter()
            .any(|existing: &KeepEntry| existing.path == entry.path)
        {
            entries.push(entry);
        }
    }
    Ok(entries)
}

fn entry_path(root: &Path, entry: &KeepEntry) -> PathBuf {
    let path = Path::new(&entry.path);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

fn collect_fab_files(directory: &Path, files: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(directory).map_err(|error| format!("{}: {error}", directory.display()))?;
    for entry in entries {
        let entry = entry.map_err(|error| format!("{}: {error}", directory.display()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_fab_files(&path, files)?;
        } else if path.extension().is_some_and(|extension| extension == "fab") {
            files.push(path);
        }
    }
    Ok(())
}

fn display_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .into_owned()
}

fn reader_path(root: &Path, path: &Path) -> PathBuf {
    let cwd = std::env::current_dir()
        .ok()
        .and_then(|cwd| cwd.canonicalize().ok());
    if cwd.as_deref() == Some(root) {
        path.strip_prefix(root).unwrap_or(path).to_path_buf()
    } else {
        path.to_path_buf()
    }
}

fn inspect(root: &Path, path: &Path, report: &mut SweepReport) {
    let label = display_path(root, path);
    let source = match fs::read_to_string(path) {
        Ok(source) => source,
        Err(error) => {
            report
                .refused
                .push(format!("error: {label}: failed to read: {error}"));
            return;
        }
    };
    match codemod_range_word(&reader_path(root, path), &source) {
        Ok(result) if result.source != source => report.drift.push(format!(
            "would codemod {label} ({} heads)",
            result.rewritten
        )),
        Ok(_) => {}
        Err(message) => report.refused.push(format!("error: {label}: {message}")),
    }
}

fn run_sweep(root: &Path, keep: &[KeepEntry]) -> Result<SweepReport, String> {
    let excluded = EXCLUDED_ROOTS
        .iter()
        .map(|path| root.join(path))
        .chain(keep.iter().map(|entry| entry_path(root, entry)))
        .collect::<Vec<_>>();
    let mut files = Vec::new();
    for relative in ROOTS {
        collect_fab_files(&root.join(relative), &mut files)?;
    }
    files.sort();
    files.retain(|path| {
        !excluded
            .iter()
            .any(|skip| path == skip || path.starts_with(skip))
    });

    if files.is_empty() {
        return Err("range-word sweep has no eligible .fab files after exclusions".to_owned());
    }

    let mut report = SweepReport::default();
    for path in files {
        inspect(root, &path, &mut report);
    }
    for entry in keep {
        let path = entry_path(root, entry);
        let source =
            fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let input = reader_path(root, &path);
        match codemod_range_word(&input, &source) {
            Err(_) => {
                if entry.deferred {
                    report.stale.push(entry.path.clone());
                }
            }
            Ok(result) => {
                if !entry.deferred || result.source == source {
                    report.stale.push(entry.path.clone());
                }
            }
        }
    }
    Ok(report)
}

fn assert_clean(report: &SweepReport) {
    assert!(
        report.drift.is_empty() && report.refused.is_empty() && report.stale.is_empty(),
        "range-word sweep failed; drift={:?}; unlisted refusal={:?}; stale keep={:?}",
        report.drift,
        report.refused,
        report.stale
    );
}

fn fixture_root() -> tempfile::TempDir {
    let directory = tempfile::tempdir().expect("create sweep fixture");
    fs::create_dir_all(directory.path().join("corpus/behavior")).expect("create corpus fixture");
    fs::create_dir_all(directory.path().join("lib/norma")).expect("create Norma fixture");
    directory
}

fn write_fixture(root: &Path, relative: &str, source: &str) {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().expect("fixture parent")).expect("create fixture directory");
    fs::write(path, source).expect("write fixture source");
}

fn clean_source() -> &'static str {
    "+++\nlocale = \"en\"\n+++\nmain {\n    for exclusive 3 let i {\n        print i\n    }\n}\n"
}

fn drifting_source() -> &'static str {
    "+++\nlocale = \"en\"\n+++\nmain {\n    for range 0 ‥ 3 let i {\n        print i\n    }\n}\n"
}

#[test]
fn range_word_sweep_clean_fixture_passes() {
    let fixture = fixture_root();
    write_fixture(
        fixture.path(),
        "corpus/behavior/clean/main.fab",
        clean_source(),
    );
    write_fixture(fixture.path(), "lib/norma/clean.fab", clean_source());
    write_fixture(
        fixture.path(),
        "corpus/reference/excluded/main.fab",
        drifting_source(),
    );
    let report = run_sweep(fixture.path(), &[]).expect("sweep fixture");
    assert_clean(&report);
}

#[test]
fn range_word_sweep_drift_fixture_is_reported() {
    let fixture = fixture_root();
    write_fixture(
        fixture.path(),
        "corpus/behavior/drift/main.fab",
        drifting_source(),
    );
    let report = run_sweep(fixture.path(), &[]).expect("sweep fixture");
    assert_eq!(report.drift.len(), 1, "{report:?}");
    assert!(report.drift[0].contains("corpus/behavior/drift/main.fab"));
    assert!(report.refused.is_empty(), "{report:?}");
}

#[test]
fn range_word_sweep_unlisted_refusal_is_reported() {
    let fixture = fixture_root();
    write_fixture(
        fixture.path(),
        "corpus/behavior/refused/main.fab",
        "+++\nlocale = \"la\"\n+++\nitera ab 0 ‥ {\n",
    );
    let report = run_sweep(fixture.path(), &[]).expect("sweep fixture");
    assert_eq!(report.refused.len(), 1, "{report:?}");
    assert!(report.refused[0].contains("corpus/behavior/refused/main.fab"));
    assert!(report.drift.is_empty(), "{report:?}");
}

#[test]
fn range_word_sweep_empty_roots_are_rejected() {
    let fixture = fixture_root();
    write_fixture(
        fixture.path(),
        "corpus/behavior/notes.txt",
        "not a source file",
    );
    let error = run_sweep(fixture.path(), &[]).unwrap_err();
    assert!(error.contains("no eligible .fab files"), "{error}");
}

#[test]
fn range_word_sweep_all_excluded_files_are_rejected() {
    let fixture = fixture_root();
    write_fixture(fixture.path(), "corpus/reference/main.fab", clean_source());
    let relative = "lib/norma/kept.fab";
    write_fixture(fixture.path(), relative, clean_source());
    let keep = vec![KeepEntry {
        path: relative.to_owned(),
        deferred: false,
    }];
    let error = run_sweep(fixture.path(), &keep).unwrap_err();
    assert!(error.contains("no eligible .fab files"), "{error}");
}

#[test]
fn range_word_sweep_stale_keep_is_reported() {
    let fixture = fixture_root();
    let relative = "corpus/behavior/kept/main.fab";
    write_fixture(fixture.path(), relative, clean_source());
    write_fixture(fixture.path(), "lib/norma/clean.fab", clean_source());
    let keep = vec![KeepEntry {
        path: relative.to_owned(),
        deferred: false,
    }];
    let report = run_sweep(fixture.path(), &keep).expect("sweep fixture");
    assert_eq!(report.stale, vec![relative]);
    assert!(
        report.drift.is_empty() && report.refused.is_empty(),
        "{report:?}"
    );
    assert!(std::panic::catch_unwind(|| assert_clean(&report)).is_err());
}

#[test]
fn range_word_sweep_deferred_keep_is_accepted() {
    let fixture = fixture_root();
    let relative = "corpus/behavior/deferred/main.fab";
    write_fixture(fixture.path(), relative, drifting_source());
    write_fixture(fixture.path(), "lib/norma/clean.fab", clean_source());
    let keep = vec![KeepEntry {
        path: relative.to_owned(),
        deferred: true,
    }];
    let report = run_sweep(fixture.path(), &keep).expect("sweep fixture");
    assert_clean(&report);
}

#[test]
fn range_word_sweep_migrated_deferred_keep_is_reported() {
    let fixture = fixture_root();
    let relative = "corpus/behavior/deferred/main.fab";
    write_fixture(fixture.path(), relative, clean_source());
    write_fixture(fixture.path(), "lib/norma/clean.fab", clean_source());
    let keep = vec![KeepEntry {
        path: relative.to_owned(),
        deferred: true,
    }];
    let report = run_sweep(fixture.path(), &keep).expect("sweep fixture");
    assert_eq!(report.stale, vec![relative]);
    assert!(
        report.drift.is_empty() && report.refused.is_empty(),
        "{report:?}"
    );
}

#[test]
fn range_word_sweep_actual_scoped_corpus_runs() {
    std::thread::Builder::new()
        .name("range-word-sweep".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(actual_scoped_sweep)
        .expect("spawn scoped sweep thread")
        .join()
        .expect("scoped sweep thread");
}

fn actual_scoped_sweep() {
    let root = std::env::var_os("FABER_RANGE_WORD_SWEEP_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."));
    let root = root
        .canonicalize()
        .unwrap_or_else(|error| panic!("range-word sweep root {}: {error}", root.display()));
    let keep = load_keep(&root).unwrap_or_else(|error| panic!("range-word keep file: {error}"));
    let report = run_sweep(&root, &keep).unwrap_or_else(|error| {
        eprintln!("RANGE_WORD_SWEEP_SETUP_ERROR: {error}");
        panic!("range-word sweep setup failed");
    });
    for finding in &report.drift {
        println!("--- drift: {finding}");
    }
    for finding in &report.refused {
        println!("--- unlisted refusal: {finding}");
    }
    for finding in &report.stale {
        println!("--- stale: {finding}");
    }
    println!(
        "RANGE_WORD_SWEEP_RESULT\t{}\t{}\t{}",
        report.drift.len(),
        report.refused.len(),
        report.stale.len()
    );
    println!(
        "check-range-word-sweep: {} minus {}, {} kept, {} drifting, {} unlisted refusal(s), {} stale",
        ROOTS.join(" "),
        EXCLUDED_ROOTS.join(" "),
        keep.len(),
        report.drift.len(),
        report.refused.len(),
        report.stale.len()
    );
    assert_clean(&report);
}
