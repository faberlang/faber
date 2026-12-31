#![cfg(feature = "private-tests")]
use super::*;
use crate::cli::FaberCliTarget;
use clap::ValueEnum;

/// The compiled feature set of a small single-target build.
fn small_compiled() -> BTreeSet<&'static str> {
    ["mir-clif"].into_iter().collect()
}

/// Features of default-off targets outside `full-targets`.
#[cfg(feature = "full-targets")]
const EXPERIMENTAL_DEFAULT_OFF: [&str; 0] = [];

fn row<'a>(rows: &'a [TargetRow], name: &str) -> &'a TargetRow {
    rows.iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("missing row {name}"))
}

/// The CLI-selectable target universe: every `FaberCliTarget` variant except
/// the deliberately hidden `scena`, `clif-jit` and `runner` spellings and the
/// emit-only MIR and KIR document spellings.
fn selectable_cli_targets() -> Vec<Target> {
    FaberCliTarget::value_variants()
        .iter()
        .filter(|variant| {
            !matches!(
                variant,
                FaberCliTarget::MirScena
                    | FaberCliTarget::ClifJit
                    | FaberCliTarget::Interpreter
                    | FaberCliTarget::HirDocument
                    | FaberCliTarget::AirDocument
                    | FaberCliTarget::LirDocument
                    | FaberCliTarget::Kir
                    | FaberCliTarget::PtxText
                    | FaberCliTarget::MirDocument
            )
        })
        .map(|variant| variant.to_radix())
        .collect()
}

/// The primary CLI spelling of each selectable variant, read from the clap
/// value metadata — independent of the row builder's `Target`-`Display`
/// source, so the set-equality test also catches `Display`↔CLI-name drift.
fn selectable_cli_names() -> BTreeSet<String> {
    FaberCliTarget::value_variants()
        .iter()
        .filter(|variant| {
            !matches!(
                variant,
                FaberCliTarget::MirScena
                    | FaberCliTarget::ClifJit
                    | FaberCliTarget::Interpreter
                    | FaberCliTarget::HirDocument
                    | FaberCliTarget::AirDocument
                    | FaberCliTarget::LirDocument
                    | FaberCliTarget::Kir
                    | FaberCliTarget::PtxText
                    | FaberCliTarget::MirDocument
            )
        })
        .map(|variant| {
            variant
                .to_possible_value()
                .expect("FaberCliTarget variants declare a clap value name")
                .get_name()
                .to_string()
        })
        .collect()
}

#[test]
fn row_set_equals_cli_selectable_variant_set() {
    // design note: the derived row set must equal the CLI grammar's own variant
    // set minus the hidden `scena` spelling — a target added to
    // `FaberCliTarget` joins `faber targets` by construction, and a row no
    // CLI spelling selects cannot appear.
    let specs = faber_target_row_specs().expect("every CLI target maps to a faber feature");
    let names: BTreeSet<String> = specs.iter().map(|s| s.name.clone()).collect();

    assert_eq!(
        names,
        selectable_cli_names(),
        "row set must equal the FaberCliTarget variant set minus hidden scena"
    );

    // Every row maps to a CLI-selectable target.
    let selectable = selectable_cli_targets();
    for spec in &specs {
        assert!(
            selectable.contains(&spec.target),
            "row {} reports {:?}, which no selectable FaberCliTarget variant selects",
            spec.name,
            spec.target
        );
    }
}

#[test]
fn external_wasm_rows_are_absent_from_builtin_specs() {
    // WebAssembly moved to the external `faber-emit-wasm` plugin, so neither
    // `wasm` nor `wasm-text` appears in the builtin target row specs.
    let specs = faber_target_row_specs().expect("every CLI target maps to a faber feature");
    for name in ["wasm", "wasm-text", "wat"] {
        assert!(
            !specs.iter().any(|spec| spec.name == name),
            "external wasm target `{name}` must not appear in builtin row specs"
        );
    }
}

#[test]
fn retired_fmir_rows_are_absent() {
    let specs = faber_target_row_specs().expect("target mappings");
    for name in ["fmir-text", "fmir"] {
        assert!(!specs.iter().any(|spec| spec.name == name));
    }
}

#[test]
fn small_build_reports_only_compiled_capabilities() {
    let rows = target_rows(&small_compiled()).expect("every CLI target maps to a faber feature");

    let clif = row(&rows, "clif");
    assert!(clif.available);

    // Every other derived row is unavailable and claims no capability —
    // derived from the row set itself, so a future CLI variant joins this
    // check by construction.
    for r in &rows {
        if r.name == "clif" {
            continue;
        }
        assert!(
            !r.available,
            "{} must not be available in a small build",
            r.name
        );
        assert!(
            !r.capabilities.build && !r.capabilities.run && !r.capabilities.package,
            "{} must claim no build/run/package capability in a small build:\n{}",
            r.name,
            r.render()
        );
    }

    // No device/host-leaf/device-runtime capability rows at all.
    {
        let name = "device-runtime";
        assert!(
            !rows.iter().any(|r| r.name == name),
            "{name} row must be absent in a small build (capability not compiled)"
        );
    }
}

#[cfg(feature = "full-targets")]
#[test]
fn default_build_reports_full_surface() {
    // The full-targets test build compiles every target leaf, so the
    // real cfg!-derived compiled set is the full emit surface — no
    // table-derived expectation (that circularity hid `swift`).
    let rows = target_rows(&compiled_features()).expect("every CLI target maps to a faber feature");
    let specs = faber_target_row_specs().expect("every CLI target maps to a faber feature");
    // All derived emit rows only; external device-runtime plugins are discovered by `faber doctor`.
    assert_eq!(rows.len(), specs.len());

    for spec in &specs {
        let available = row(&rows, &spec.name).available;
        if EXPERIMENTAL_DEFAULT_OFF.contains(&spec.feature) {
            assert_eq!(
                available,
                compiled_features().contains(spec.feature),
                "{} availability must follow its default-off feature",
                spec.name
            );
        } else {
            assert!(available, "{} must be available", spec.name);
        }
    }
    assert!(
        !rows.iter().any(|r| r.name == "device-runtime"),
        "device-runtime is an external plugin and must not appear as a compiled target row"
    );
}

#[cfg(feature = "full-targets")]
#[test]
fn rendered_table_contains_capability_rows_under_full_build() {
    let table = rendered_targets_table().expect("every CLI target maps to a faber feature");
    assert!(
        table.lines().any(|line| line.starts_with("clif ")
            && line.contains("leaves=fs,stdio,process,clock,entropy,tcp,http,websocket,machine")),
        "clif must declare every native effect leaf it lowers:\n{table}"
    );
    // External device-runtime plugins are reported by `faber doctor`, not `faber targets`.
    assert!(
        !table
            .lines()
            .any(|line| line.starts_with("device-runtime ")),
        "device-runtime must not appear as a compiled target row:\n{table}"
    );
}

#[cfg(feature = "full-targets")]
#[test]
fn every_row_feature_is_compiled_in_the_default_test_build() {
    // The full-targets test build compiles every target leaf: every
    // row's feature string must name a feature this build actually compiled.
    // Catches a stale `required_feature` mapping, a drifted feature mapping,
    // and a `cfg!` arm missing from compiled_features() — the omissions that
    // hid `swift` (P6-2).
    let compiled = compiled_features();
    for spec in faber_target_row_specs().expect("every CLI target maps to a faber feature") {
        if EXPERIMENTAL_DEFAULT_OFF.contains(&spec.feature) {
            continue;
        }
        assert!(
            compiled.contains(spec.feature),
            "row {} names feature {}, which the full-targets build did not \
             compile: stale feature mapping or missing cfg! arm in \
             compiled_features()",
            spec.name,
            spec.feature
        );
    }
}

/// The `run` column and `faber run`'s dispatch agree, both ways.
///
/// `faber run` routes through `--device` choices and explicit `--target`
/// spellings. A row is `run=yes` exactly when some `--device` spelling
/// launches that row's target or `faber run` accepts the row's primary
/// spelling as `--target`. Parser acceptance alone does not establish
/// compiled execution support: a spelling the run grammar accepts can name a
/// target this binary cannot build, so the report's availability column and
/// execution-time admission still gate actual runs. The invariant compares
/// spellings only and holds for every feature configuration, so it is not
/// feature-gated.
#[test]
fn run_column_matches_what_faber_run_dispatches() {
    use crate::cli::{Cli, Command};
    use clap::Parser;

    let rows = target_rows(&compiled_features()).expect("every CLI target maps to a faber feature");
    let specs = faber_target_row_specs().expect("every CLI target maps to a faber feature");

    // Forward: a row that claims `run` is reached by a device spelling that
    // `faber run` parses and that names that row's target.
    for (spec, r) in specs.iter().zip(&rows) {
        assert_eq!(spec.name, r.name, "rows follow the spec order");
        if !r.capabilities.run {
            continue;
        }
        let reaching: Vec<_> = DeviceChoice::value_variants()
            .iter()
            .filter(|choice| choice.run_target_spelling() == Some(spec.name.as_str()))
            .collect();
        if run_target_reaches(&spec.name) {
            let cli = Cli::try_parse_from(["faber", "run", "--target", &spec.name, "."])
                .unwrap_or_else(|e| panic!("faber run rejects --target {}: {e}", spec.name));
            assert!(matches!(cli.command, Some(Command::Run(_))));
            continue;
        }
        assert!(
            !reaching.is_empty(),
            "{} claims run but neither --device nor --target reaches it",
            r.name
        );
        for choice in reaching {
            let cli = Cli::try_parse_from(["faber", "run", "--device", choice.spelling(), "."])
                .unwrap_or_else(|e| {
                    panic!("faber run rejects --device {}: {e}", choice.spelling())
                });
            let Some(Command::Run(args)) = cli.command else {
                panic!(
                    "`faber run --device {}` did not parse as run",
                    choice.spelling()
                );
            };
            assert_eq!(args.device, Some(*choice));
        }
    }

    // Converse: a row that does not claim `run` is reached by no device
    // choice, and `faber run` accepts no row spelling as a target.
    for (spec, r) in specs.iter().zip(&rows) {
        if r.available && !r.capabilities.run {
            assert!(
                DeviceChoice::value_variants()
                    .iter()
                    .all(|choice| choice.run_target_spelling() != Some(spec.name.as_str())),
                "{} is reached by a --device choice but reports run=no",
                r.name
            );
        }
        assert_eq!(
            Cli::try_parse_from(["faber", "run", "--target", &spec.name, "."]).is_ok(),
            run_target_reaches(&spec.name),
            "`faber run --target {}` is accepted exactly when the run grammar names it",
            spec.name
        );
    }

    // Every device choice that names a target names an emit row.
    for choice in DeviceChoice::value_variants() {
        if let Some(name) = choice.run_target_spelling() {
            assert!(
                specs.iter().any(|spec| spec.name == name),
                "--device {} maps to {name}, which is not a faber targets row",
                choice.spelling()
            );
        }
    }
}

#[test]
fn stablehlo_has_no_compiled_target_row() {
    let specs = faber_target_row_specs().expect("target mappings");
    assert!(specs.iter().all(|row| row.name != "stablehlo"));
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_row_reports_package_build_without_direct_run_target() {
    let rows = target_rows(&compiled_features()).expect("every CLI target maps to a faber feature");
    let clif = rows
        .iter()
        .find(|r| r.name == "clif")
        .expect("missing clif row");
    assert!(clif.available, "clif must be available under mir-clif");
    assert!(
        clif.capabilities.check
            && clif.capabilities.build
            && !clif.capabilities.run
            && clif.capabilities.package,
        "clif must claim check/build/package and no direct run target:\n{}",
        clif.render()
    );
    assert!(
        clif.render()
            .starts_with("clif available=yes check=yes build=yes run=no package=yes "),
        "unexpected rendered clif row:\n{}",
        clif.render()
    );
    assert!(
        clif.capabilities.note.contains("faber build")
            && clif.capabilities.note.contains("clif-jit")
            && !clif.capabilities.note.contains("emit-only"),
        "clif note must explain default build + package linking and clif-jit run:\n{}",
        clif.render()
    );

    let masked = target_rows(&BTreeSet::new()).expect("target rows");
    let clif_masked = masked
        .iter()
        .find(|r| r.name == "clif")
        .expect("missing masked clif row");
    assert!(!clif_masked.available);
    assert!(
        clif_masked.capabilities.check
            && !clif_masked.capabilities.build
            && !clif_masked.capabilities.run
            && !clif_masked.capabilities.package,
        "clif must mask build/run/package when unavailable:\n{}",
        clif_masked.render()
    );
}

#[cfg(feature = "mir-metal")]
#[test]
fn metal_text_row_reports_build_run_package_without_emit_only_note() {
    let rows = target_rows(&compiled_features()).expect("every CLI target maps to a faber feature");
    let metal = rows
        .iter()
        .find(|r| r.name == "metal")
        .expect("missing metal row");
    assert!(metal.available, "metal must be available under mir-metal");
    assert!(
        metal.capabilities.check
            && metal.capabilities.build
            && metal.capabilities.run
            && metal.capabilities.package,
        "metal must claim check/build/run/package:\n{}",
        metal.render()
    );
    assert!(
        metal
            .render()
            .starts_with("metal available=yes check=yes build=yes run=yes package=yes "),
        "unexpected rendered metal row:\n{}",
        metal.render()
    );
    assert!(
        metal
            .capabilities
            .note
            .contains("faber build --target metal")
            && metal.capabilities.note.contains("faber run --device metal")
            && !metal.capabilities.note.contains("emit-only"),
        "metal note must describe build/emit and device run without claiming emit-only:\n{}",
        metal.render()
    );

    let masked = target_rows(&BTreeSet::new()).expect("target rows");
    let metal_masked = masked
        .iter()
        .find(|r| r.name == "metal")
        .expect("missing masked metal row");
    assert!(!metal_masked.available);
    assert!(
        metal_masked.capabilities.check
            && !metal_masked.capabilities.build
            && !metal_masked.capabilities.run
            && !metal_masked.capabilities.package,
        "metal must mask build/run/package when unavailable:\n{}",
        metal_masked.render()
    );
}

#[test]
fn built_in_rows_match_live_build_package_routes_and_non_contradictory_notes() {
    let specs = faber_target_row_specs().expect("every CLI target maps to a faber feature");
    let rows = target_rows(&compiled_features()).expect("every CLI target maps to a faber feature");

    for (spec, r) in specs.iter().zip(&rows) {
        assert_eq!(spec.name, r.name);
        let (expect_build, expect_package) = match spec.target {
            Target::MirWasm | Target::HirC => (false, false),
            Target::HirFaber => (true, false),
            Target::HirRust
            | Target::HirTypeScript
            | Target::HirGo
            | Target::HirPython
            | Target::MirMetal
            | Target::HirSwift
            | Target::HirFhir
            | Target::MirClif => (true, true),
            Target::MirStepper | Target::MirAmd | Target::MirScena => {
                unreachable!(
                    "hidden target {:?} must not appear in faber targets",
                    spec.target
                )
            }
        };

        assert!(r.capabilities.check, "{} must advertise check", r.name);
        if r.available {
            assert_eq!(
                r.capabilities.build,
                expect_build,
                "{} build flag must match live `faber build` route:\n{}",
                r.name,
                r.render()
            );
            assert_eq!(
                r.capabilities.package,
                expect_package,
                "{} package flag must match live package build route:\n{}",
                r.name,
                r.render()
            );
        }
        if expect_build {
            assert!(
                !r.capabilities.note.contains("emit-only"),
                "{} supports `faber build`, so its note must not claim emit-only:\n{}",
                r.name,
                r.render()
            );
        } else {
            assert!(
                r.capabilities.note.contains("emit-only"),
                "{} is emit-only, so its note should say so:\n{}",
                r.name,
                r.render()
            );
        }
        if expect_package {
            assert!(
                !r.capabilities.note.contains("package compilation not")
                    && !r.capabilities.note.contains("not a package runtime")
                    && !r
                        .capabilities
                        .note
                        .contains("default in faber, outside full-targets"),
                "{} supports package builds, so its note must not contradict package=yes:\n{}",
                r.name,
                r.render()
            );
        }
    }
}

#[test]
fn rendered_targets_json_reports_version_protocol_and_schema_versions() {
    let raw = rendered_targets_json().expect("targets json");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
    assert_eq!(parsed["schema_version"], TARGETS_JSON_SCHEMA_VERSION);
    assert_eq!(parsed["faber_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(
        parsed["protocol_version"],
        faber_cli::package::release_registry::PROTOCOL_VERSION
    );
    let expected: std::collections::BTreeSet<_> =
        faber_emitter_protocol::faber_emitter_api::registered_targets()
            .into_iter()
            .collect();
    assert_eq!(parsed["in_process_emitters"], serde_json::json!(expected));
    let schemas = &parsed["schema_versions"];
    if radix::services::air_validation::AVAILABLE {
        assert_eq!(schemas["air"], radix::services::air_validation::SCHEMA);
    } else {
        assert!(schemas["air"].is_null());
    }
    assert_eq!(
        schemas["air_available"],
        radix::services::air_validation::AVAILABLE
    );
    assert_eq!(schemas["hir"], radix_hir_fhir::SCHEMA_VERSION);
    assert_eq!(schemas["mir"], radix_mir::sexp::SCHEMA_VERSION);
    assert_eq!(
        schemas["package_mir"],
        radix_mir::sexp::serde_codec::ARENA_SCHEMA_VERSION
    );
    #[cfg(feature = "kir")]
    assert_eq!(schemas["kir"], radix_kir::program_codec::SCHEMA_VERSION);
    #[cfg(not(feature = "kir"))]
    assert!(schemas.get("kir").is_none());
    #[cfg(feature = "lir")]
    assert_eq!(schemas["lir"], radix_lir::sexp::SCHEMA_VERSION);
    #[cfg(not(feature = "lir"))]
    assert!(schemas.get("lir").is_none());
    assert!(
        parsed["targets"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty()),
        "targets array should be non-empty: {raw}"
    );
}
