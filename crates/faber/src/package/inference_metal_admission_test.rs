use super::cmd::metal_text_kir_library;
use super::config_with_locale;
use super::mir::with_check_lowered_package_mir;
use radix::module::codegen::Target;
use std::path::Path;

// Every rung must lower to Metal KIR without a capability refusal.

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

    assert!(
        failures.is_empty(),
        "inference rungs have Metal KIR failures:\n{}",
        failures.join("\n")
    );
}
