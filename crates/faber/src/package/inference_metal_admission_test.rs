use super::cmd::metal_text_kir_library;
use super::config_with_locale;
use super::mir::with_check_lowered_package_mir;
use radix::module::codegen::Target;
use std::path::Path;

// These signed wide products remain outside Metal's carrier. Keep each entry present so a future
// lowering fix requires removing the corresponding exception instead of silently going unused.
const KNOWN_REFUSED: &[(&str, &str)] = &[
    ("attention-decode", "wide-integer-carrier (i64 mul)"),
    ("attention-decode-split", "wide-integer-carrier (i64 mul)"),
    ("decode-layer", "wide-integer-carrier (i64 mul)"),
    ("decode-token", "wide-integer-carrier (i64 mul)"),
];

#[test]
fn inference_metal_admission() {
    let suite = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/inference");
    let mut entries = std::fs::read_dir(&suite)
        .expect("read inference corpus")
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()
        .expect("read inference rung entries")
        .into_iter()
        .filter(|path| path.join("main.fab").is_file())
        .collect::<Vec<_>>();
    entries.sort();

    assert_eq!(entries.len(), 17, "unexpected inference rung count");

    let mut failures = Vec::new();
    for rung_dir in entries {
        let rung = rung_dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("<invalid rung name>");
        let entry = rung_dir.join("main.fab");
        let (config, _) = match config_with_locale(Target::MirMetal, &entry, None, None) {
            Ok(config) => config,
            Err(diagnostic) => {
                failures.push(format!("{rung}: config failed: {diagnostic:?}"));
                continue;
            }
        };
        let library = with_check_lowered_package_mir(&config, &entry, |lowered| {
            metal_text_kir_library(lowered, &entry)
        });
        match library {
            Err(diagnostics) => failures.push(format!("{rung}: lowering failed: {diagnostics:?}")),
            Ok(Err(diagnostics)) => {
                failures.push(format!(
                    "{rung}: Metal requirement/library check failed: {diagnostics:?}"
                ));
            }
            Ok(Ok(library)) => {
                failures.extend(library.refused.into_iter().map(|(function, reason)| {
                    format!("{rung}: kernel {} refused: {reason}", function.0)
                }));
            }
        }
    }

    for (rung, reason) in KNOWN_REFUSED {
        let matching = failures
            .iter()
            .filter(|failure| {
                failure.starts_with(&format!("{rung}: kernel "))
                    && failure.contains(" refused: ")
                    && failure.contains(reason)
            })
            .count();
        assert_eq!(
            matching,
            1,
            "remove stale KNOWN_REFUSED entry {rung}: {reason}; observed failures:\n{}",
            failures.join("\n")
        );
    }
    assert_eq!(
        failures.len(),
        KNOWN_REFUSED.len(),
        "inference rungs have unexpected Metal KIR failures:\n{}",
        failures.join("\n")
    );
    println!(
        "Known inference Metal KIR refusals:\n{}",
        failures.join("\n")
    );
}
