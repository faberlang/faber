use super::{OutputMode, PackageMirArtifactRoute, Target};

#[test]
fn empty_implied_literal_lockstep_admission_is_pascal_only() {
    for target in Target::ALL {
        assert_eq!(
            target.admits_empty_implied_literal_lockstep(),
            *target == Target::HirPascal,
            "{target:?}"
        );
    }
}

#[test]
fn shortest_range_lockstep_admission_is_fortran_only() {
    for target in Target::ALL {
        assert_eq!(
            target.zips_range_lockstep(),
            *target == Target::HirFortran,
            "{target:?}"
        );
    }
}

/// One arm per variant, no wildcard: adding a `Target` variant fails
/// this function's compilation, forcing the variant into the walk;
/// removing one fails the same compilation. This match is the domain
/// anchor that keeps [`Target::ALL`] honest.
fn universe_spelling(target: Target) -> &'static str {
    match target {
        Target::MirStepper => "stepper",
        Target::HirRust => "rust",
        Target::HirTypeScript => "ts",
        Target::HirGo => "go",
        Target::HirSwift => "swift",
        Target::HirPython => "python",
        Target::HirHaskell => "haskell",
        Target::HirPascal => "pascal",
        Target::HirCobol => "cobol",
        Target::HirFortran => "fortran",
        Target::HirOdin => "odin",
        Target::HirC => "c",
        Target::HirFaber => "faber",
        Target::HirFhir => "fhir",
        Target::MirWasm => "wasm-text",
        Target::MirClif => "clif",
        Target::MirAmd => "amd",
        Target::MirMetal => "metal-text",
        Target::MirWgsl => "wgsl-text",
        Target::AirStableHlo => "stablehlo",
        Target::MirSexp => "sexp",
        Target::MirBasic => "basic",
        Target::MirEvm => "evm",
        Target::MirScena => "scena",
    }
}

/// `ALL` set-equals the variant domain named by the exhaustive match
/// (defect-audit P6-3/P6-4 guard shape). A variant missing from `ALL`
/// drops its spelling; a duplicate or stale entry changes the vector —
/// both fail here. Spellings are pinned to `Display` so the walk and
/// the CLI spelling cannot drift apart either.
#[test]
fn all_is_exactly_the_variant_set() {
    let expected: Vec<&'static str> = [
        "stepper",
        "rust",
        "ts",
        "go",
        "swift",
        "python",
        "haskell",
        "pascal",
        "cobol",
        "fortran",
        "odin",
        "c",
        "faber",
        "fhir",
        "wasm-text",
        "clif",
        "amd",
        "metal-text",
        "wgsl-text",
        "stablehlo",
        "sexp",
        "basic",
        "evm",
        "scena",
    ]
    .into();
    let all: Vec<&'static str> = Target::ALL
        .iter()
        .map(|target| {
            let spelling = universe_spelling(*target);
            assert_eq!(spelling, target.to_string(), "spelling must match Display");
            spelling
        })
        .collect();
    assert_eq!(
        all, expected,
        "Target::ALL must be exactly the variant domain the exhaustive match names"
    );
}

/// `from_spelling` is the exact inverse of `Display`: every canonical
/// spelling round-trips through the full universe, and no non-canonical
/// input is accepted.
#[test]
fn from_spelling_round_trips_every_display_spelling() {
    for target in Target::ALL {
        let spelling = universe_spelling(*target);
        assert_eq!(
            Target::from_spelling(spelling),
            Some(*target),
            "spelling '{spelling}' must round-trip"
        );
    }
}

#[test]
fn from_spelling_rejects_non_canonical_input() {
    for spelling in [
        "",
        "rust ",
        "Rust",
        "TS",
        "typescript",
        "wasm",
        "llvm",
        "not-a-target",
    ] {
        assert_eq!(
            Target::from_spelling(spelling),
            None,
            "spelling '{spelling}' must not parse"
        );
    }
}

/// Every target declares availability spellings, and no spelling is shared
/// across targets.
#[test]
fn availability_spellings_cover_every_target() {
    let mut seen: Vec<(&'static str, Target)> = Vec::new();
    for target in Target::ALL {
        let spellings = target.availability_spellings();
        assert!(
            !spellings.is_empty(),
            "target {target} must declare at least one availability spelling"
        );
        for &spelling in spellings {
            for (existing, owner) in &seen {
                assert!(
                    *existing != spelling,
                    "spelling '{spelling}' is shared by {owner} and {target}"
                );
            }
            seen.push((spelling, *target));
        }
    }
}

/// The device backend list is exactly AMD, Metal, WGSL in that order:
/// kernel requirement reports are indexed by it, so order is load-bearing.
#[test]
fn device_targets_are_the_three_device_backends() {
    assert_eq!(
        Target::DEVICE_TARGETS,
        [Target::MirAmd, Target::MirMetal, Target::MirWgsl]
    );
    for target in Target::ALL {
        let expected = Target::DEVICE_TARGETS.contains(target);
        assert_eq!(
            target.is_device_target(),
            expected,
            "is_device_target must agree with DEVICE_TARGETS for {target}"
        );
    }
}

/// Checked implicit integer-store guards are lowered by Metal; other device targets refuse them.
#[test]
fn checked_implicit_store_lowering_is_metal_only() {
    for target in Target::DEVICE_TARGETS {
        let expected = matches!(target, Target::MirMetal);
        assert_eq!(
            target.lowers_checked_implicit_store(),
            expected,
            "checked implicit-store lowering for {target}"
        );
    }
}

/// Wide (64-bit integer, `d64`) kernel values are a Metal capability; WGSL and
/// AMD refuse them by name until their emitters emulate 64-bit lanes.
#[test]
fn wide_kernel_values_are_metal_only() {
    for target in Target::ALL {
        let expected = matches!(target, Target::MirMetal);
        assert_eq!(
            target.supports_wide_kernel_values(),
            expected,
            "supports_wide_kernel_values for {target}"
        );
    }
}

/// Wrapping kernel integers are a Metal and WGSL capability; AMD is not a
/// wrapping backend even though it is a device target.
#[test]
fn wrapping_kernel_integers_are_metal_and_wgsl_only() {
    for target in Target::ALL {
        let expected = matches!(target, Target::MirMetal | Target::MirWgsl);
        assert_eq!(
            target.supports_wrapping_kernel_integers(),
            expected,
            "wrapping-kernel-integer support mismatch for {target}"
        );
    }
}

/// The merged-consumer package compile is the metal-text route only: the
/// package planner has an artifact plan for every other package target.
#[test]
fn merged_consumer_package_compile_is_metal_text_only() {
    for target in Target::ALL {
        let expected = matches!(target, Target::MirMetal);
        assert_eq!(
            target.compiles_package_through_merged_consumer(),
            expected,
            "merged-consumer package compile mismatch for {target}"
        );
    }
}

/// The package-MIR artifact route is exactly `scena`; no other target prepares
/// an artifact.
#[test]
fn package_mir_artifact_routes_are_the_runner_artifact_family() {
    for target in Target::ALL {
        let expected = match target {
            Target::MirScena => Some(PackageMirArtifactRoute::Scena),
            _ => None,
        };
        assert_eq!(
            target.package_mir_artifact_route(),
            expected,
            "package-MIR artifact route mismatch for {target}"
        );
    }
}

/// The Rust and Wasm gates keep their historical spellings after the table
/// moved out of the semantic checker.
#[test]
fn availability_spellings_pin_rust_and_wasm() {
    let rust = Target::HirRust.availability_spellings();
    assert!(rust.contains(&"rs"), "rust spellings: {rust:?}");
    assert!(rust.contains(&"rust"), "rust spellings: {rust:?}");
    assert!(
        Target::MirWasm.availability_spellings().contains(&"wat"),
        "wasm spellings must include wat"
    );
}

/// The two output modes are distinct values: generation paths compare them
/// directly (`OutputMode::Library` selects public declarations, no `@main`).
#[test]
fn output_mode_variants_are_distinct() {
    assert_ne!(OutputMode::Application, OutputMode::Library);
}

#[test]
fn list_window_support_matches_the_declared_target_routes() {
    let capable: Vec<Target> = Target::ALL
        .iter()
        .copied()
        .filter(|target| target.supports_list_windows())
        .collect();
    assert_eq!(
        capable,
        [
            Target::MirStepper,
            Target::HirRust,
            Target::HirTypeScript,
            Target::HirGo,
            Target::HirSwift,
            Target::HirPython,
            Target::HirC,
            Target::HirFaber,
            Target::MirWasm,
            Target::MirClif,
            Target::MirSexp,
        ]
    );
}

/// The CLI-entry capability is exactly Rust, TypeScript, Python, Go, Swift,
/// C, wasm text, the CLIF object emitter, and the s-expression text emitter:
/// the driver gate refuses every other target by name with
/// `cli_codegen_rust_only`.
#[test]
fn lowers_cli_entry_is_exactly_rust_ts_py_go_swift_c_wasm_clif_sexp() {
    let capable: Vec<Target> = Target::ALL
        .iter()
        .copied()
        .filter(|target| target.lowers_cli_entry())
        .collect();
    assert_eq!(
        capable,
        [
            Target::HirRust,
            Target::HirTypeScript,
            Target::HirGo,
            Target::HirSwift,
            Target::HirPython,
            Target::HirC,
            Target::MirWasm,
            Target::MirClif,
            Target::MirSexp
        ]
    );
}

#[test]
fn resource_identity_is_supported_only_on_owned_resource_execution_paths() {
    let capable: Vec<Target> = Target::ALL
        .iter()
        .copied()
        .filter(|target| target.supports_resource_identity())
        .collect();
    assert_eq!(
        capable,
        [
            Target::MirStepper,
            Target::HirRust,
            Target::HirFaber,
            Target::HirFhir,
        ]
    );
}

#[test]
fn clif_admits_ranged_integer_stores_and_list_carriers() {
    assert!(Target::MirClif.lowers_ranged_list());
    assert!(Target::MirClif.lowers_ranged_int());
}

#[test]
fn import_words_name_source_languages_only() {
    assert_eq!(Target::from_import_word("python"), Some(Target::HirPython));
    assert_eq!(Target::from_import_word("ts"), Some(Target::HirTypeScript));
    assert_eq!(
        Target::from_import_word("typescript"),
        Some(Target::HirTypeScript)
    );
    assert_eq!(Target::from_import_word("rs"), Some(Target::HirRust));
    assert_eq!(Target::from_import_word("go"), Some(Target::HirGo));
    // Not languages whose modules an import can name.
    for word in [
        "faber",
        "fhir",
        "stepper",
        "wasm-text",
        "metal-text",
        "sexp",
    ] {
        assert_eq!(Target::from_import_word(word), None, "{word}");
    }
    assert_eq!(Target::nearest_import_word("pyton"), Some("python"));
    assert_eq!(Target::nearest_import_word("goo"), Some("go"));
    assert_eq!(Target::nearest_import_word("🦀"), Some("c"));
    assert_eq!(Target::nearest_import_word("zzzzzzzz"), None);
    assert_eq!(Target::nearest_import_word(&"x".repeat(100_000)), None);
}

#[test]
fn ranged_integer_and_list_lowering_is_admitted_on_clif_execution() {
    assert!(Target::MirClif.lowers_ranged_int());
    assert!(Target::MirClif.lowers_ranged_list());
    assert!(!Target::MirMetal.lowers_ranged_int());
    assert!(!Target::MirMetal.lowers_ranged_list());
}

#[test]
fn witness_ranged_integer_store_checks_match_admitted_execution_targets() {
    for target in [
        Target::HirFaber,
        Target::HirRust,
        Target::MirClif,
        Target::MirStepper,
    ] {
        assert!(target.lowers_witness_ranged_int(), "{target:?}");
    }
    for target in [Target::MirMetal, Target::MirWasm] {
        assert!(!target.lowers_witness_ranged_int(), "{target:?}");
    }
}

#[test]
fn ranged_float_lowering_admits_faber_rust_and_clif_and_refuses_interpreter() {
    for target in [Target::HirFaber, Target::HirRust, Target::MirClif] {
        assert!(target.lowers_ranged_float(), "{target:?}");
    }
    for target in [
        Target::MirStepper,
        Target::MirMetal,
        Target::MirWasm,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirPython,
        Target::HirC,
    ] {
        assert!(!target.lowers_ranged_float(), "{target:?}");
    }
}

#[test]
fn evm_is_an_opt_in_emit_only_target() {
    assert_eq!(Target::from_spelling("evm"), Some(Target::MirEvm));
    assert_eq!(Target::MirEvm.required_feature(), Some("mir-evm"));
    assert_eq!(Target::MirEvm.is_available(), cfg!(feature = "mir-evm"));
    assert_eq!(Target::MirEvm.availability_spellings(), &["evm"]);
    assert!(!Target::MirEvm.is_source_language());
    assert!(!Target::MirEvm.lowers_cli_entry());
    assert!(!Target::MirEvm.is_device_target());
    assert_eq!(Target::MirEvm.supported_leaves(), &[]);
}

#[test]
fn mir_backed_classification_covers_target_domain() {
    for &target in Target::ALL {
        let expected = matches!(
            universe_spelling(target),
            "stepper"
                | "wasm-text"
                | "clif"
                | "amd"
                | "metal-text"
                | "wgsl-text"
                | "sexp"
                | "basic"
                | "evm"
                | "scena"
        );
        assert_eq!(target.is_mir_backed(), expected, "{target:?}");
    }
}

#[test]
fn stablehlo_identity_and_feature() {
    let target = Target::AirStableHlo;
    assert_eq!(target.as_str(), "stablehlo");
    assert_eq!(
        target.availability_spellings(),
        &["stablehlo", "tpu", "xla"]
    );
    assert_eq!(target.required_feature(), Some("air-stablehlo"));
    assert_eq!(target.is_available(), cfg!(feature = "air-stablehlo"));
    assert!(!target.lowers_cli_entry());
    assert!(target.supported_leaves().is_empty());
}

#[test]
fn optional_range_extremum_store_is_target_scoped() {
    for target in Target::ALL {
        assert_eq!(
            target.supports_optional_range_extremum_store(),
            matches!(
                target,
                Target::MirClif | Target::HirRust | Target::HirPascal
            ),
            "{target:?}"
        );
    }
}
