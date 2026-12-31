//! Tests for the tool subcommand system (compile, check, emit, inspect,
//! etc.).
//! Proves: tool dispatch; source compilation through the tool entry point;
//! reader-pack integration; target discovery and capability reporting.

use super::*;
use crate::diagnostics::DiagnosticId;
use crate::driver::AnalyzeRequest;
use crate::program::{compile_cli_path, compile_cli_source, compile_cli_source_with_locale_pack};
use crate::{
    TargetCommandSurface, check_diagnostics_for_source,
    check_diagnostics_for_source_with_locale_pack, discoverable_targets, target_capabilities,
    target_capabilities_for_surface, target_extension, target_leaves, target_name,
};

fn temp_fab(label: &str, content: &str) -> (tempfile::TempDir, String) {
    let dir = crate::test_support::test_temp_dir(&format!("main-{label}"));
    let path = dir.path().join(format!("{label}.fab"));
    std::fs::write(&path, content).expect("write temp fab");
    (dir, path.to_string_lossy().to_string())
}

/// Tag a Latin test source with its `la` reader locale.
fn la(source: &str) -> String {
    format!("+++\nlocale = \"la\"\n+++\n{source}")
}

fn temp_dir(label: &str) -> tempfile::TempDir {
    crate::test_support::test_temp_dir(&format!("main-dir-{label}"))
}

fn zh_locale_pack() -> crate::locale::LocalePack {
    crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate")
}

#[test]
fn cmd_targets_wasm_family_capabilities() {
    let target = crate::codegen::Target::MirWasm;
    let caps = target_capabilities(target);
    assert!(caps.check);
    assert!(!caps.build);
    assert!(!caps.package);
    assert!(!caps.run);
    assert!(
        caps.note.contains("faber-emit-wasm"),
        "unexpected {} note: {}",
        target_name(target),
        caps.note
    );
    assert!(
        !caps.note.contains("experimental") && !caps.note.contains("probe"),
        "{} note must not use experimental/probe wording: {}",
        target_name(target),
        caps.note
    );
    assert_eq!(target_name(crate::codegen::Target::MirWasm), "wasm-text");
    assert_eq!(target_extension(crate::codegen::Target::MirWasm), "wat");
}

#[test]
fn cmd_targets_mir_backed_targets_use_supported_wording() {
    let metal = target_capabilities(crate::codegen::Target::MirMetal);
    assert!(!metal.package);
    assert!(!metal.run);
    assert!(
        metal
            .note
            .contains("supported MIR-backed Metal compute shader source"),
        "unexpected metal note: {}",
        metal.note
    );
    assert!(
        !metal.note.contains("experimental") && !metal.note.contains("probe"),
        "metal note must not use experimental/probe wording: {}",
        metal.note
    );
}

#[test]
fn faber_surface_fhir_row_is_package_capable_and_not_run() {
    // The product still builds package envelopes, but it does not run them.
    let faber = target_capabilities_for_surface(
        TargetCommandSurface::Faber,
        crate::codegen::Target::HirFhir,
    );
    assert!(faber.check);
    assert!(faber.build);
    assert!(!faber.run);
    assert!(faber.package);
    assert!(
        faber.note.contains("faber build --target fhir"),
        "unexpected Faber fhir note: {}",
        faber.note
    );
}

#[test]
fn faber_surface_wasm_row_reports_external_plugin_and_not_in_tree_build() {
    // WebAssembly emission and package builds moved to the external
    // `faber-emit-wasm` plugin, so neither in-tree surface advertises
    // build/package/run workflows.
    let radix = target_capabilities_for_surface(
        TargetCommandSurface::Radix,
        crate::codegen::Target::MirWasm,
    );
    assert!(radix.check);
    assert!(!radix.build);
    assert!(!radix.run);
    assert!(!radix.package);
    assert!(
        radix.note.contains("faber-emit-wasm"),
        "unexpected Radix wasm note: {}",
        radix.note
    );

    let faber = target_capabilities_for_surface(
        TargetCommandSurface::Faber,
        crate::codegen::Target::MirWasm,
    );
    for caps in [&radix, &faber] {
        assert!(
            caps.note
                .contains("kernels/device launch out of scope for browser wasm")
        );
        assert!(caps.note.contains("WGSL is separate"));
    }
    assert!(faber.check);
    assert!(!faber.build);
    assert!(!faber.run);
    assert!(!faber.package);
    assert!(
        faber.note.contains("faber-emit-wasm"),
        "unexpected Faber wasm note: {}",
        faber.note
    );
}

#[test]
fn llvm_text_and_llvm_host_are_neither_discoverable_nor_parseable() {
    let names = discoverable_targets()
        .iter()
        .copied()
        .map(target_name)
        .collect::<Vec<_>>();
    for removed in [
        "llvm-text",
        "llvm-host",
        "llvm",
        "llvm-ir",
        "fmir",
        "fmir-text",
    ] {
        assert!(
            !names.contains(&removed),
            "{removed} is removed and must not be discoverable: {names:?}"
        );
        assert!(
            crate::codegen::Target::from_spelling(removed).is_none(),
            "{removed} is removed and must not parse as a Target"
        );
    }
}

#[test]
fn cmd_targets_discovery_hides_legacy_scena() {
    let names = discoverable_targets()
        .iter()
        .copied()
        .map(target_name)
        .collect::<Vec<_>>();

    assert!(
        !names.contains(&"scena"),
        "scena must stay hidden from target discovery"
    );
    assert!(names.contains(&"fhir"), "fhir must remain discoverable");
}

#[test]
fn discoverable_targets_equal_universe_minus_hidden() {
    // P6-3: the discoverable row list is a selection of the variant
    // universe, never an independent enumeration. The delta must be
    // exactly the deliberately hidden variants — MirAmd (internal; its
    // emit leaf is deleted and an AMD launch goes only through KIR),
    // MirScena (hidden legacy runtime), and MirStepper (no CLI spelling
    // exists; design note removed it
    // from discovery, its capability note keeps steering users at
    // `faber script`/`faber test`). A variant added to `Target::ALL` fails
    // this test until it joins the row list or is named hidden here: a new
    // backend can no longer silently vanish from `radix targets` /
    // `faber targets`.
    let discoverable = discoverable_targets();
    let universe_minus_hidden: Vec<crate::codegen::Target> = crate::codegen::Target::ALL
        .iter()
        .copied()
        .filter(|target| {
            !matches!(
                target,
                crate::codegen::Target::MirAmd
                    | crate::codegen::Target::MirScena
                    | crate::codegen::Target::MirStepper
            )
        })
        .collect();

    for target in &universe_minus_hidden {
        assert!(
            discoverable.contains(target),
            "{target:?} is in the target universe and not hidden, but has no discoverable row"
        );
    }
    for target in discoverable {
        assert!(
            universe_minus_hidden.contains(target),
            "{target:?} has a discoverable row but is hidden or absent from the target universe"
        );
    }
    assert_eq!(
        discoverable.len(),
        universe_minus_hidden.len(),
        "discoverable rows must not hold duplicates"
    );
}

#[test]
fn target_name_table_matches_display() {
    // Service names and Display must share the target-owned canonical spelling,
    // including hidden targets without a discovery row.
    for target in crate::codegen::Target::ALL {
        assert_eq!(
            target_name(*target),
            target.to_string(),
            "target_name must spell {target:?} exactly as Display does"
        );
    }
}

#[test]
fn rust_runner_and_go_declare_the_n2_leaves() {
    use crate::codegen::Leaf;
    for target in [
        crate::codegen::Target::HirRust,
        crate::codegen::Target::MirStepper,
    ] {
        assert_eq!(
            target_leaves(target),
            Leaf::ALL,
            "{target} must declare N2 leaves"
        );
    }
    // Go deliberately declares only implemented runtime families; FS joins stdio, process,
    // clock and entropy, while TCP/HTTP/WebSocket/machine remain fail-closed.
    assert_eq!(
        target_leaves(crate::codegen::Target::HirGo),
        &[
            Leaf::Fs,
            Leaf::Stdio,
            Leaf::Process,
            Leaf::Clock,
            Leaf::Entropy
        ],
        "Go must declare its implemented N2 leaf families"
    );
}

#[test]
fn swift_target_note_names_the_external_emitter_plugin() {
    let row = target_capabilities_for_surface(
        TargetCommandSurface::Faber,
        crate::codegen::Target::HirSwift,
    );
    assert!(
        row.note.contains("faber-emit-swift"),
        "retired Swift target must name its external emitter plugin: {}",
        row.note
    );
}

#[test]
fn cmd_targets_reports_known_capabilities() {
    // U5.1 done_when §6: fhir is among known/discoverable targets with correct F8 values.
    let names: Vec<&str> = discoverable_targets()
        .iter()
        .copied()
        .map(target_name)
        .collect();
    assert!(
        names.contains(&"fhir"),
        "fhir must be in discoverable targets; got: {names:?}"
    );

    let caps = target_capabilities(crate::codegen::Target::HirFhir);
    assert!(caps.check, "fhir check must be true");
    assert!(!caps.build, "standalone FHIR emission is retired");
    assert!(!caps.run, "fhir run must be false");
    assert!(!caps.package, "fhir package must be false");
}

#[test]
fn target_rows_gate_workflows_on_compiled_backend_availability() {
    for target in [
        crate::codegen::Target::HirRust,
        crate::codegen::Target::HirTypeScript,
        crate::codegen::Target::HirGo,
        crate::codegen::Target::HirSwift,
        crate::codegen::Target::HirPython,
        crate::codegen::Target::HirFaber,
        crate::codegen::Target::HirFhir,
        crate::codegen::Target::MirWasm,
        crate::codegen::Target::MirMetal,
    ] {
        for surface in [TargetCommandSurface::Radix, TargetCommandSurface::Faber] {
            let row = target_capabilities_for_surface(surface, target);
            if !target.is_available() {
                assert!(
                    !row.build,
                    "{surface:?} {target:?} cannot build when unavailable"
                );
                assert!(
                    !row.run,
                    "{surface:?} {target:?} cannot run when unavailable"
                );
                assert!(
                    !row.package,
                    "{surface:?} {target:?} cannot package when unavailable"
                );
            }
        }
    }
}

#[test]
fn amd_target_has_no_discoverable_row_and_gates_workflows() {
    // The amd target is the OQ2 INTERNAL variant — NO discoverable
    // `radix targets` row; the capability row exists for exhaustive routing
    // and is masked like every unavailable target's row. No feature backs it:
    // the MIR-to-AMDGPU emitter leaf is deleted (an AMD launch goes only
    // through KIR), so `is_available` is false in every build.
    assert!(
        !discoverable_targets().contains(&crate::codegen::Target::MirAmd),
        "the amd target must not appear in the discoverable target rows (OQ2)"
    );
    let row = target_capabilities(crate::codegen::Target::MirAmd);
    assert!(row.check, "amd check capability is target-neutral");
    if !crate::codegen::Target::MirAmd.is_available() {
        assert!(!row.build, "amd cannot build while unavailable");
        assert!(!row.run, "amd cannot run while unavailable");
        assert!(!row.package, "amd cannot package while unavailable");
    }
}

#[test]
fn stepper_target_has_no_discoverable_row_and_keeps_note() {
    // design note (goal Open question 2 ruling): no CLI surface spells
    // `MirStepper`, so it is not a discoverable `radix targets` row — the
    // report must not overstate the selectable set. The capability note is
    // the surviving steer: the real entry points are `faber script` /
    // `faber test`, and the `radix targets` printer surfaces this note as
    // a footnote under the row list.
    assert!(
        !discoverable_targets().contains(&crate::codegen::Target::MirStepper),
        "the stepper target has no CLI spelling and must not appear in the discoverable target rows (S10-12)"
    );
    let row = target_capabilities(crate::codegen::Target::MirStepper);
    assert!(
        row.note.contains("faber script") && row.note.contains("faber test"),
        "the hidden stepper row must keep steering users at faber script/faber test: {}",
        row.note
    );
}

#[test]
fn cmd_targets_reports_fhir() {
    // Target::HirFhir capability row is visible in the targets registry.
    let caps = target_capabilities(crate::codegen::Target::HirFhir);
    assert!(!caps.package);
    assert!(!caps.run);
    assert!(caps.check, "fhir check must be true");
    assert!(!caps.build, "standalone FHIR emission is retired");
    assert!(
        caps.note.contains("radix emit -t hir"),
        "unexpected fhir note: {}",
        caps.note
    );
}

#[test]
fn diagnostics_check_reports_parse_record() {
    let result = check_diagnostics_for_source("main.fab", &la("si verum tacet"), false);

    assert!(!result.success);
    assert_eq!(result.diagnostics.len(), 1);
    let output = crate::diagnostics::render_expanded(&result.diagnostics[0]);

    // ALLOW_DIAGNOSTIC_RENDER_TEXT: tool output rendered diagnostic contract

    assert!(output.contains(&format!(
        "error[{}] parse main.fab",
        DiagnosticId::BlockAbsent.code()
    )));
    assert!(output.contains("phase: parse"));
    assert!(output.contains("file: main.fab"));
    assert!(output.contains("span: "));
    assert!(output.contains("source: \u{2068}si verum tacet\u{2069}"));
    assert!(!output.contains("help: "));
}

#[test]
fn diagnostics_check_accepts_frontmatter_on_test_source() {
    // The corpus fixture is a real frontmatter-bearing source; the `.proba`
    // name exercises the adjacent test-manifest check surface.
    let source = include_str!("../../../corpus/reference/keyword/proba/proba.fab");
    let result = check_diagnostics_for_source("corpus/proba/proba.proba", source, false);

    assert!(
        result.success,
        "frontmatter must be peeled before checking .proba: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error())
    );
}

#[test]
fn diagnostics_check_reports_semantic_record() {
    let result = check_diagnostics_for_source("main.fab", "missing", false);

    assert!(!result.success);
    // em-u2 complete set: the resolve-phase SEM001 (unknown_identifier) and
    // the lowering-phase SEM008 (undefined_name) co-report for the same use.
    assert_eq!(result.diagnostics.len(), 2);
    let output = crate::diagnostics::render_expanded(&result.diagnostics[0]);

    // ALLOW_DIAGNOSTIC_RENDER_TEXT: tool output rendered diagnostic contract

    assert!(output.contains(&format!(
        "error[{}] analysis main.fab",
        DiagnosticId::UnknownIdentifier.code()
    )));
    assert!(output.contains("phase: analysis"));
    assert!(output.contains("file: main.fab"));
    assert!(output.contains("span: "));
    assert!(output.contains("source: \u{2068}missing\u{2069}"));
    assert!(!output.contains("help: "));

    let lowered = crate::diagnostics::render_expanded(&result.diagnostics[1]);

    // ALLOW_DIAGNOSTIC_RENDER_TEXT: tool output rendered diagnostic contract
    assert!(lowered.contains(&format!(
        "error[{}] analysis main.fab",
        DiagnosticId::UndefinedName.code()
    )));
    assert!(lowered.contains("source: \u{2068}missing\u{2069}"));
}

#[test]
fn diagnostics_check_uses_locale_pack_for_keyword_lexing() {
    let pack = crate::locale::LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");

    let result = check_diagnostics_for_source_with_locale_pack(
        "main.fab",
        "函数 salve() { }",
        false,
        Some(&pack),
        None,
    );

    assert!(
        result.success,
        "localized functio keyword should reach semantic check, diagnostics: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error())
    );
}

#[test]
fn diagnostics_check_rejects_undeclared_latin_keyword_in_grammar_position() {
    let pack = zh_locale_pack();
    let result = check_diagnostics_for_source_with_locale_pack(
        "main.fab",
        "functio salve() { }",
        false,
        Some(&pack),
        None,
    );

    // S2-U2 pack-authoritative gate: the zh-Hans pack does not declare the
    // Latin spelling `functio`, so it must NOT claim the function-declaration
    // slot. The word stays an ordinary identifier and the grammar-position use
    // fails normally (SEM001 undefined identifier) — no fallback event, no
    // LOCALE diagnostic.
    assert!(!result.success, "diagnostics: {:?}", result.diagnostics);
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.semantic_kind()
                    == Some(crate::semantic::SemanticErrorKind::VariableUndefined)
        }),
        "undeclared spelling must fail as an ordinary undefined identifier: {:?}",
        result.diagnostics
    );
    assert!(result.diagnostics.iter().all(|diagnostic| {
        !matches!(
            diagnostic.diagnostic_id,
            Some(
                DiagnosticId::LibraryLocalePackLoadFailed
                    | DiagnosticId::LocaleKeywordSuggestion
                    | DiagnosticId::SourceReadsAsOtherLocale
                    | DiagnosticId::InvalidId
                    | DiagnosticId::LoadFailed
                    | DiagnosticId::NoRoot
                    | DiagnosticId::NotAString
                    | DiagnosticId::OutsideRoot
                    | DiagnosticId::Unresolved
            )
        )
    }));
}

#[test]
fn gpu_builtin_named_parameters_are_rejected_as_raw_lane_ids() {
    // A trailing parameter named after a thread-id builtin is a raw lane id
    // under another spelling (gpu-reset rule 12.5). The compiler still binds
    // its own builtin inputs, but only for legal parameter names.
    let source = r#"+++
locale = "la"
+++
@ nucleum
@ publica
functio copy(tensor<u32, [4]> input, tensor<u32, [4]> output, u32 global_invocation_x, u32 workgroup_id_y) → vacuum {
    output[global_invocation_x] ← input[global_invocation_x]
}
"#;
    let result = compile_cli_source("main.fab", source, crate::codegen::Target::MirMetal);

    assert!(!result.success(), "{:?}", result.diagnostics);
    for parameter in ["global_invocation_x", "workgroup_id_y"] {
        assert!(
            result.diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id == Some(DiagnosticId::KernelRawLaneIdParam)
                    && diagnostic
                        .args
                        .contains(&crate::diagnostics::DiagnosticArg::new(
                            "parameter",
                            parameter,
                        ))
                    && diagnostic
                        .args
                        .contains(&crate::diagnostics::DiagnosticArg::new(
                            "builtin", parameter,
                        ))
            }),
            "{parameter}: {:?}",
            result.diagnostics
        );
    }
}

#[cfg(feature = "mir-metal")]
#[test]
fn emit_reflection_json_serializes_metal_target_contract() {
    let reflection = crate::mir::MirGpuReflection {
        kernels: Vec::new(),
        pipeline: None,
    };
    let output = crate::Output::MetalText(crate::MetalTextOutput {
        code: String::new(),
        reflection: Some(reflection),
    });

    let json = output_reflection_json(&output)
        .expect("serialize GPU reflection JSON")
        .expect("GPU reflection JSON");
    let reflection: serde_json::Value = serde_json::from_str(&json).expect("reflection JSON");

    assert_eq!(reflection["schema_version"], serde_json::json!(1));
    assert_eq!(reflection["target"], serde_json::json!("metal"));
    assert_eq!(
        reflection["kernels"]
            .as_array()
            .expect("kernel array")
            .len(),
        0
    );
}

#[test]
fn diagnostics_emit_can_render_semantic_record() {
    let result = compile_cli_source("main.fab", "missing", crate::codegen::Target::HirRust);

    assert!(!result.success());
    // em-u2 complete set: both the resolve-phase SEM001 (unknown_identifier)
    // and the lowering-phase SEM008 (undefined_name) records render.
    assert_eq!(result.diagnostics.len(), 2);
    let output = crate::diagnostics::render_expanded_diagnostics(&result.diagnostics);

    // ALLOW_DIAGNOSTIC_RENDER_TEXT: tool output rendered diagnostic contract
    assert!(output.contains(&format!(
        "error[{}] analysis main.fab",
        DiagnosticId::UnknownIdentifier.code()
    )));
    assert!(output.contains(&format!(
        "error[{}] analysis main.fab",
        DiagnosticId::UndefinedName.code()
    )));
    assert!(output.contains("phase: analysis"));
    assert!(output.contains("source: \u{2068}missing\u{2069}"));
    assert!(!output.contains("help: "));
}

#[test]
#[cfg(feature = "hir-faber")]
fn emit_faber_target_returns_canonical_faber_output() {
    let result = compile_cli_source(
        "main.fab",
        &la("incipit {\n  nota \"ok\"\n}\n"),
        crate::codegen::Target::HirFaber,
    );

    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::Faber(output)) = result.output else {
        panic!("expected Faber output");
    };
    assert!(output.code.contains("incipit {"));
    assert!(output.code.contains("nota \"ok\""));
    assert!(!output.code.contains("// Generated by radix"));
}

#[test]
#[cfg(feature = "hir-faber")]
fn emit_helper_uses_locale_pack_for_keyword_lexing() {
    let pack = zh_locale_pack();
    let result = compile_cli_source_with_locale_pack(
        "main.fab",
        "函数 salve() { }\n",
        crate::codegen::Target::HirFaber,
        Some(&pack),
        crate::codegen::OutputMode::Application,
        None,
    );

    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::Faber(output)) = result.output else {
        panic!("expected Faber output");
    };
    // Phase 1 threading: the emit consults the reader pack, so localized source
    // re-emits in the localized surface (round-trip preserves the spelling).
    assert!(output.code.contains("函数 salve()"));
    assert!(!output.code.contains("functio"));
}

#[test]
#[cfg(feature = "hir-faber")]
fn emit_helper_rejects_undeclared_latin_keyword_in_grammar_position() {
    let pack = zh_locale_pack();
    let result = compile_cli_source_with_locale_pack(
        "main.fab",
        "functio salve() { }\n",
        crate::codegen::Target::HirFaber,
        Some(&pack),
        crate::codegen::OutputMode::Application,
        None,
    );

    // S2-U2 pack-authoritative gate: the zh-Hans pack does not declare the
    // Latin spelling `functio`, so it must NOT claim the function-declaration
    // slot. The word stays an ordinary identifier and the grammar-position use
    // fails normally (SEM001 undefined identifier) — no fallback event, no
    // LOCALE diagnostic.
    assert!(!result.success(), "{:?}", result.diagnostics);
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.semantic_kind()
                    == Some(crate::semantic::SemanticErrorKind::VariableUndefined)
        }),
        "undeclared spelling must fail as an ordinary undefined identifier: {:?}",
        result.diagnostics
    );
    assert!(result.diagnostics.iter().all(|diagnostic| {
        !matches!(
            diagnostic.diagnostic_id,
            Some(
                DiagnosticId::LibraryLocalePackLoadFailed
                    | DiagnosticId::LocaleKeywordSuggestion
                    | DiagnosticId::SourceReadsAsOtherLocale
                    | DiagnosticId::InvalidId
                    | DiagnosticId::LoadFailed
                    | DiagnosticId::NoRoot
                    | DiagnosticId::NotAString
                    | DiagnosticId::OutsideRoot
                    | DiagnosticId::Unresolved
            )
        )
    }));
}

#[test]
#[cfg(feature = "hir-faber")]
fn emit_faber_file_preserves_namespace_qualified_type_references() {
    let dir_td = temp_dir("faber-namespace-emit");
    let dir = dir_td.path();
    let types = dir.join("types.fab");
    let main = dir.join("main.fab");
    std::fs::write(
        &types,
        la("@ publica\ngenus Box {\n    varia textus value\n}\n"),
    )
    .expect("write types");
    std::fs::write(
        &main,
        la("importa ex \"./types\" T\n\nincipit {\n    sit T.Box box ← T.Box { value = \"ok\" }\n    nota box.value\n}\n"),
    )
    .expect("write main");

    let result = compile_cli_path(&main, false, crate::codegen::Target::HirFaber);

    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::Faber(output)) = result.output else {
        panic!("expected Faber output");
    };
    assert!(output.code.contains("importa ex \"./types\" T"));
    assert!(output.code.contains("sit T.Box box"));
    assert!(!output.code.contains("genus Box"));
}

#[test]
fn mir_output_for_source_returns_deterministic_text() {
    let output = mir_output_for_source("main.fab", &la("functio saluta() {}")).expect("MIR output");

    let split = crate::driver::split_frontmatter(&output).expect("split MIR document");
    assert!(split.is_ir_only());
    let document = split.mir_section().expect("MIR section").content;
    let program = radix_mir::sexp::serde_codec::decode_document(document).expect("decode MIR");
    assert_eq!(program.functions.len(), 1);
    assert_eq!(
        crate::mir::dump_program(&program),
        "function f0 -> ty#5 {\n  bb0:\n    return\n}\n"
    );
    assert_eq!(
        radix_mir::sexp::serde_codec::encode_document(&program)
            .unwrap()
            .trim(),
        document.trim()
    );
    assert_eq!(
        output,
        mir_output_for_source("main.fab", &la("functio saluta() {}")).unwrap()
    );
}

#[test]
fn mir_output_self_contained_arena_roundtrip() {
    let source = la("functio saluta() {}");
    let output = mir_output_for_source_with_arena(
        "main.fab",
        &source,
        crate::driver::Config::default().with_dev_locale_root(),
        true,
    )
    .expect("MIR output");
    let split = crate::driver::split_frontmatter(&output).expect("split MIR document");
    let document = split.mir_section().expect("MIR section").content;
    let decoded =
        radix_mir::sexp::serde_codec::decode_self_contained(document).expect("validated MIR");
    assert_eq!(decoded.program().functions.len(), 1);
}

#[test]
fn mir_arena_preserves_method_receiver_identity() {
    let source = r#"+++ toml
locale = "en"

+++ faber
class C {
    mut signed n = 1
    fn set_five() → void { self.n ← 5 }
}
fn ordinary(own C c) → void { c.n ← 8 }
main { mut C c ← C {} c.set_five() ordinary(own C {}) }
"#;
    let output = mir_output_for_source_with_arena(
        "main.fab",
        source,
        crate::driver::Config::default().with_dev_locale_root(),
        true,
    )
    .expect("MIR output");
    let split = crate::driver::split_frontmatter(&output).unwrap();
    let mir =
        radix_mir::sexp::serde_codec::decode_self_contained(split.mir_section().unwrap().content)
            .unwrap();
    let symbols = mir.validation().interner.as_interner().unwrap();
    let find = |name| {
        mir.program()
            .functions
            .iter()
            .find(|f| f.name.is_some_and(|n| symbols.resolve(n) == name))
            .unwrap()
    };
    let method = find("set_five");
    let ordinary = find("ordinary");
    assert_eq!(method.params[0].mode, radix_mir::MirParamMode::Owned);
    assert_eq!(method.params[0].mode, ordinary.params[0].mode);
    assert!(
        mir.validation()
            .method_defs
            .contains(&method.source.unwrap())
    );
    assert!(
        !mir.validation()
            .method_defs
            .contains(&ordinary.source.unwrap())
    );
}

#[test]
fn mir_document_guards_default_integer_range_edges() {
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { mut signed s ← 0\nfor range 0 … 4 let i { s ← s + i } }\n";
    let output = mir_output_for_source("main.fab", source).expect("MIR output");
    let split = crate::driver::split_frontmatter(&output).unwrap();
    let program =
        radix_mir::sexp::serde_codec::decode_document(split.mir_section().unwrap().content)
            .unwrap();
    let dump = crate::mir::dump_program(&program);
    assert!(
        dump.contains("9223372036854775807"),
        "missing range edge guard: {dump}"
    );
    let arena = mir_output_for_source_with_arena(
        "main.fab",
        source,
        crate::driver::Config::default().with_dev_locale_root(),
        true,
    )
    .expect("arena MIR output");
    let split = crate::driver::split_frontmatter(&arena).unwrap();
    let arena_program =
        radix_mir::sexp::serde_codec::decode_self_contained(split.mir_section().unwrap().content)
            .unwrap();
    let arena_dump = crate::mir::dump_program(arena_program.program());
    assert!(
        arena_dump.contains("9223372036854775807"),
        "missing arena range edge guard: {arena_dump}"
    );
    assert_eq!(dump, arena_dump, "canonical MIR and arena MIR must agree");
}

#[test]
fn mir_document_target_catalog_keeps_racket_separate() {
    let rows = faber_cli::target_catalog::faber_target_row_specs().expect("target catalog");
    assert!(
        !rows
            .iter()
            .any(|row| matches!(row.name.as_str(), "sexp" | "mir"))
    );
}

#[test]
fn mir_document_emission_sinks_round_trip() {
    let source = la("functio saluta() {}");
    let config = || {
        faber_cli::package::default_config_with_locale(
            faber_cli::package::product_locale_base().target,
        )
        .unwrap()
    };
    let mut stdout = Vec::new();
    faber_cli::postprocess::emit_mir_document("main.fab", &source, config(), None, &mut stdout)
        .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("nested/output.fab");
    let mut unused_stdout = Vec::new();
    faber_cli::postprocess::emit_mir_document(
        "main.fab",
        &source,
        config(),
        Some(&path),
        &mut unused_stdout,
    )
    .unwrap();
    assert!(unused_stdout.is_empty());
    let file = std::fs::read(path).unwrap();
    assert_eq!(stdout, file);
    for bytes in [&stdout, &file] {
        let captured = std::str::from_utf8(bytes).unwrap();
        let split = crate::driver::split_frontmatter(captured).unwrap();
        assert!(split.is_ir_only());
        let document = split.mir_section().unwrap().content;
        let program = radix_mir::sexp::serde_codec::decode_document(document).unwrap();
        assert_eq!(program.functions.len(), 1);
        assert_eq!(
            radix_mir::sexp::serde_codec::encode_document(&program)
                .unwrap()
                .trim(),
            document.trim()
        );
    }
    let bad_output = directory.path().join("bad.fab");
    let mut error_stdout = Vec::new();
    let result = faber_cli::postprocess::emit_mir_document(
        "bad.fab",
        "si verum tacet",
        config(),
        Some(&bad_output),
        &mut error_stdout,
    );
    assert!(matches!(
        result,
        Err(faber_cli::postprocess::MirDocumentEmitError::Source(_))
    ));
    assert!(!bad_output.exists());
    assert!(error_stdout.is_empty());
    let result = faber_cli::postprocess::emit_mir_document(
        "main.fab",
        &source,
        config(),
        Some(directory.path()),
        &mut Vec::new(),
    );
    assert!(matches!(
        result,
        Err(faber_cli::postprocess::MirDocumentEmitError::Output(_))
    ));
}

#[test]
fn mir_output_for_source_returns_error_for_invalid_syntax() {
    let result = mir_output_for_source("bad.fab", "si verum tacet");
    assert!(result.is_err(), "invalid source should produce error");
    let errors = result.expect_err("error expected");
    assert!(!errors.is_empty(), "should report at least one error");
}

#[test]
fn mir_output_reports_unknown_library_module_for_unresolved_norma_import() {
    let (_td, path) = temp_fab(
        "mir-unknown-norma-module",
        &la(
            "importa ex \"norma:nonexistent\" nonexistent\n\nincipit {\n    nota \"unreachable\"\n}\n",
        ),
    );
    let source = std::fs::read_to_string(&path).expect("read temp fab");

    let errors = mir_output_for_source(&path, &source)
        .expect_err("unresolved norma import should be rejected");
    let identity = errors
        .iter()
        .find_map(|error| error.strip_prefix("error[")?.split_once("]: "))
        .map(|(identity, _)| identity)
        .expect("error output should have a diagnostic identity header");
    assert_eq!(identity, DiagnosticId::UnknownLibraryModule.code());
}

#[test]
fn mir_output_for_control_flow_source_returns_deterministic_text() {
    let output = mir_output_for_source(
        "main.fab",
        &la("functio signum(signatus n) → signatus { si n ≻ 0 ergo redde n redde 0 }"),
    )
    .expect("MIR output");

    let split = crate::driver::split_frontmatter(&output).expect("split MIR document");
    let document = split.mir_section().expect("MIR section").content;
    let program =
        radix_mir::sexp::serde_codec::decode_document(document).expect("decode control flow");
    assert_eq!(program.functions.len(), 1);
    assert_eq!(
        crate::mir::dump_program(&program),
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
  temps:
    %0: ty#3
    %1: ty#1
  bb0:
    %0 = _0 > const signed 0: ty#3
    branch %0 bb1 bb2
  bb1:
    return _0
  bb2:
    %1 = const signed 0: ty#1
    return %1
}
"
    );
    assert_eq!(
        radix_mir::sexp::serde_codec::encode_document(&program)
            .unwrap()
            .trim(),
        document.trim()
    );
}

// ── U3.2 FHIR emit tests ─────────────────────────────────────────────────

#[test]
#[cfg(feature = "hir-fhir")]
fn emit_fhir_serializes_valid_faber_to_fhir_bytes() {
    // Prove basic FHIR serialization: analyze a valid source, construct
    // HirArtifact via from_analyzed, serialize via postcard, and verify
    // the wire format starts with the schema version header.
    let source = "incipit {\n  nota \"hello from fhir\"\n}\n";
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_latin_locale()
            .with_target(crate::codegen::Target::HirFhir)
            .with_dev_locale_root(),
    );
    let unit =
        crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
            .expect("analysis should succeed");

    let artifact = crate::hir::serialize::from_analyzed(&unit, "test_hash", "test.fab");
    let bytes = postcard::to_allocvec(&artifact).expect("postcard serialization should succeed");

    // Schema version serializes as a postcard varint (single byte for <128).
    assert!(!bytes.is_empty(), "serialized artifact should be non-empty");
    assert_eq!(
        bytes[0],
        radix_hir_fhir::SCHEMA_VERSION as u8,
        "FHIR artifact must start with schema version; first byte: {:02x?}",
        bytes[0]
    );
}

#[test]
#[cfg(feature = "hir-fhir")]
fn emit_fhir_round_trip_hello_world() {
    // End-to-end FHIR round-trip: analyze → serialize → deserialize → verify.
    let source = include_str!("../../radix-module/tests/fixtures/hir_artifact/hello-world.fab");
    // Peel frontmatter: leading `//!` / `#` comment lines at the top of the fixture.
    let peeled = crate::driver::peel_raw_source("hello-world.fab", source)
        .expect("fixture frontmatter should peel");

    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_latin_locale()
            .with_target(crate::codegen::Target::HirFhir)
            .with_dev_locale_root(),
    );
    let unit = crate::driver::analyze_source(
        &session,
        "hello-world.fab",
        peeled.body,
        AnalyzeRequest::default(),
    )
    .expect("hello-world fixture should analyze");

    let artifact = crate::hir::serialize::from_analyzed(&unit, "hello-sha256", "hello-world.fab");
    let bytes =
        radix_hir_fhir::encode_sexp(&artifact).expect("FHIR text serialization should succeed");

    // Deserialize round-trip
    let loaded =
        crate::hir::artifact::load_hir_sexp(&bytes).expect("hello-world FHIR artifact should load");

    // Prove the loaded unit produces identical codegen output for Faber target.
    let pack = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&pack);
    let original_output =
        crate::codegen::generate_from_analyzed(crate::codegen::Target::HirFaber, &unit, &surface)
            .expect("original Faber codegen should succeed");
    let loaded_output =
        crate::codegen::generate_from_analyzed(crate::codegen::Target::HirFaber, &loaded, &surface)
            .expect("loaded Faber codegen should succeed");

    let original_code = match original_output {
        crate::Output::Faber(o) => o.code,
        _ => panic!("expected Faber output"),
    };
    let loaded_code = match loaded_output {
        crate::Output::Faber(o) => o.code,
        _ => panic!("expected Faber output"),
    };
    assert_eq!(
        original_code, loaded_code,
        "FHIR round-trip: Faber codegen output must be byte-identical"
    );
}

#[cfg(all(feature = "hir-fhir", feature = "hir-faber"))]
#[derive(Debug, Clone, PartialEq)]
struct FhirRangeFacts {
    kind: radix_hir::HirRangeKind,
    implied_start: bool,
    start: String,
    end: String,
    step: Option<String>,
}

#[cfg(all(feature = "hir-fhir", feature = "hir-faber"))]
fn fhir_range_endpoint(expr: &radix_hir::HirExpression) -> String {
    match &expr.kind {
        radix_hir::HirExpressionKind::Literal(literal) => format!("literal:{literal:?}"),
        radix_hir::HirExpressionKind::Unary(op, operand) => {
            format!("unary:{op:?}({})", fhir_range_endpoint(operand))
        }
        kind => format!("{kind:?}"),
    }
}

#[cfg(all(feature = "hir-fhir", feature = "hir-faber"))]
fn fhir_range_facts(unit: &crate::driver::AnalyzedModule) -> Vec<FhirRangeFacts> {
    use radix_hir::visit::HirVisitor;

    struct Ranges {
        facts: Vec<FhirRangeFacts>,
        locksteps: usize,
    }

    impl radix_hir::visit::HirVisitor for Ranges {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(&expr.kind, radix_hir::HirExpressionKind::ForLockstep { .. }) {
                self.locksteps += 1;
            }
            if let radix_hir::HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                implied_start,
                ..
            } = &expr.kind
            {
                self.facts.push(FhirRangeFacts {
                    kind: *kind,
                    implied_start: *implied_start,
                    start: fhir_range_endpoint(start),
                    end: fhir_range_endpoint(end),
                    step: step.as_deref().map(fhir_range_endpoint),
                });
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut ranges = Ranges {
        facts: Vec::new(),
        locksteps: 0,
    };
    ranges.visit_program(&unit.hir);
    assert_eq!(
        ranges.locksteps, 7,
        "list, range and range-lockstep heads survive alongside implied ranges"
    );
    ranges.facts
}

#[cfg(all(feature = "hir-fhir", feature = "hir-faber"))]
fn assert_fhir_range_provenance(unit: &crate::driver::AnalyzedModule) -> Vec<FhirRangeFacts> {
    use radix_hir::HirRangeKind::{Exclusive as Ex, Inclusive as In};

    let facts = fhir_range_facts(unit);
    // This independent source-order oracle also checks the original analysis:
    // comparing original and loaded HIR alone could preserve the same mistake.
    let ordered: Vec<_> = facts
        .iter()
        .map(|fact| {
            (
                fact.kind,
                fact.implied_start,
                fact.end.as_str(),
                fact.step.is_some(),
            )
        })
        .collect();
    assert_eq!(
        ordered,
        [
            (Ex, true, "literal:Int(4)", false),
            (In, true, "literal:Int(2)", false),
            (In, true, "literal:Int(2)", false),
            (Ex, true, "unary:Neg(literal:Int(3))", false),
            (Ex, true, "literal:Int(6)", true),
            (Ex, false, "literal:Int(3)", false),
            (Ex, true, "literal:Int(2)", false),
            (In, true, "literal:Int(1)", false),
            (In, true, "literal:Int(1)", false),
            (Ex, false, "literal:Int(3)", true),
            (Ex, true, "literal:Int(5)", true),
            (Ex, false, "literal:Int(5)", true),
            (Ex, false, "literal:Int(2)", false),
            (In, true, "literal:Int(1)", false),
            (In, true, "literal:Int(1)", false),
            (Ex, true, "literal:Int(2)", false),
            (In, true, "literal:Int(1)", false),
            (Ex, true, "literal:Int(2)", false),
            (Ex, true, "literal:Int(3)", false),
            (Ex, true, "literal:Int(3)", false),
            (In, true, "literal:Int(2)", false),
            (Ex, true, "literal:Int(3)", false),
            (In, true, "literal:Int(2)", false),
            (Ex, true, "literal:Int(4)", false),
            (In, true, "literal:Int(3)", false),
            (In, true, "unary:Neg(literal:Int(2))", false),
            (Ex, true, "literal:Int(4)", false),
            (In, true, "literal:Int(3)", true),
            (Ex, true, "literal:Int(3)", false),
            (In, true, "literal:Int(2)", false),
        ],
        "each source range retains its ordered semantics"
    );
    assert_eq!(
        facts.len(),
        30,
        "fixture covers simple, comma-nested, range-lockstep loops and reductions"
    );
    assert_eq!(facts.iter().filter(|fact| fact.implied_start).count(), 26);
    assert_eq!(
        facts
            .iter()
            .filter(|fact| fact.kind == radix_hir::HirRangeKind::Exclusive)
            .count(),
        17
    );
    assert_eq!(
        facts
            .iter()
            .filter(|fact| fact.kind == radix_hir::HirRangeKind::Inclusive)
            .count(),
        13
    );
    assert_eq!(facts.iter().filter(|fact| fact.step.is_some()).count(), 5);
    assert_eq!(
        facts
            .iter()
            .filter(|fact| fact.step.as_deref() == Some("literal:Int(2)"))
            .count(),
        5,
        "authored steps retain their value"
    );
    assert!(
        facts.windows(2).any(|pair| {
            pair[0].implied_start
                && !pair[1].implied_start
                && pair.iter().all(|fact| {
                    fact.end == "literal:Int(5)" && fact.step.as_deref() == Some("literal:Int(2)")
                })
        }),
        "lockstep preserves the order and provenance of stepped implied and explicit ranges"
    );
    assert!(
        facts.windows(2).any(|pair| {
            !pair[0].implied_start
                && pair[0].end == "literal:Int(2)"
                && pair[1].implied_start
                && pair[1].kind == radix_hir::HirRangeKind::Inclusive
                && pair[1].end == "literal:Int(1)"
        }),
        "explicit-first lockstep retains the following implied range"
    );
    assert!(facts.iter().all(|fact| fact.start == "literal:Int(0)"));
    assert!(
        facts.iter().any(|fact| {
            fact.implied_start
                && fact.kind == radix_hir::HirRangeKind::Exclusive
                && fact.end.starts_with("unary:")
                && fact.end.contains("Int(3)")
        }),
        "negative exclusive bound survives as a negative endpoint expression"
    );
    assert!(
        facts.iter().any(|fact| {
            fact.implied_start
                && fact.kind == radix_hir::HirRangeKind::Inclusive
                && fact.end.starts_with("unary:")
                && fact.end.contains("Int(2)")
        }),
        "negative inclusive bound survives as a negative endpoint expression"
    );
    assert!(
        facts.windows(2).any(|pair| {
            pair[0].implied_start
                && pair[0].kind == radix_hir::HirRangeKind::Exclusive
                && pair[0].end == "literal:Int(2)"
                && pair[1].implied_start
                && pair[1].kind == radix_hir::HirRangeKind::Inclusive
                && pair[1].end == "literal:Int(1)"
        }),
        "the comma-nested clause lowers to two implied ranges in source order"
    );
    assert!(
        facts.windows(2).any(|pair| {
            pair[0].implied_start
                && pair[0].kind == radix_hir::HirRangeKind::Inclusive
                && pair[0].end == "literal:Int(1)"
                && !pair[1].implied_start
                && pair[1].kind == radix_hir::HirRangeKind::Exclusive
                && pair[1].end == "literal:Int(3)"
                && pair[1].step.as_deref() == Some("literal:Int(2)")
        }),
        "nested implied and stepped explicit-zero ranges retain their distinct origins"
    );
    assert!(
        facts.iter().any(|fact| {
            !fact.implied_start
                && fact.kind == radix_hir::HirRangeKind::Exclusive
                && fact.end == "literal:Int(3)"
                && fact.step.is_none()
        }),
        "the authored explicit-zero range remains distinct from implied zero"
    );
    facts
}

#[cfg(all(feature = "hir-fhir", feature = "hir-faber"))]
#[test]
fn implied_range_source_survives_fhir_load_and_faber_reanalysis() {
    use crate::codegen::{Target, generate_from_analyzed};
    use crate::driver::{Config, Session, analyze_source};

    for (locale, fixture) in [
        (
            "en",
            include_str!("../../radix-module/tests/fixtures/hir_artifact/implied-ranges-en.fab"),
        ),
        (
            "la",
            include_str!("../../radix-module/tests/fixtures/hir_artifact/implied-ranges-la.fab"),
        ),
    ] {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .expect("locale pack loads");
        let peeled = crate::driver::peel_raw_source("implied-ranges.fab", fixture)
            .expect("fixture frontmatter peels");
        let session = Session::new(
            Config::default()
                .with_latin_locale()
                .with_locale_pack(pack.clone())
                .with_target(Target::HirFhir)
                .with_dev_locale_root(),
        );
        let original = analyze_source(
            &session,
            "implied-ranges.fab",
            peeled.body,
            AnalyzeRequest::default(),
        )
        .expect("implied-range fixture analyzes");
        let original_ranges = assert_fhir_range_provenance(&original);
        let artifact =
            crate::hir::serialize::from_analyzed(&original, "range-fixture", "implied-ranges.fab");
        let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("FHIR artifact serializes");
        let loaded = crate::hir::artifact::load_hir_sexp(&bytes).expect("FHIR artifact loads");
        let loaded_ranges = assert_fhir_range_provenance(&loaded);
        assert_eq!(
            original_ranges, loaded_ranges,
            "FHIR load retains ordered range semantics"
        );

        let surface = crate::locale::KeywordSurface::new(&pack);
        let emit = |unit: &crate::driver::AnalyzedModule| {
            let crate::Output::Faber(output) =
                generate_from_analyzed(Target::HirFaber, unit, &surface)
                    .expect("Faber re-emission succeeds")
            else {
                panic!("expected Faber output");
            };
            output.code
        };
        let original_code = emit(&original);
        let loaded_code = emit(&loaded);
        assert_eq!(
            original_code, loaded_code,
            "loaded HIR emits byte-identical Faber"
        );

        // The direct Faber emitter requires a presentation carrier, but the
        // implied-range source decision must not depend on presentation facts:
        // an empty sidecar (no trivia, no authored-form witnesses) restores
        // the range words from the HIR semantic flags alone.
        let emit_without_presentation = |unit: &crate::driver::AnalyzedModule| {
            crate::codegen::faber::FaberCodegen::new(&unit.types, &unit.interner)
                .generate(
                    &unit.hir,
                    &crate::codegen::faber::empty_presentation(),
                    &crate::codegen::faber::LocaleKeywordBridge(surface),
                )
                .expect("HIR semantic flags suffice without presentation facts")
                .code
        };
        let no_presentation_code = emit_without_presentation(&original);
        assert_eq!(
            no_presentation_code,
            emit_without_presentation(&loaded),
            "loaded HIR emits identical Faber without presentation facts"
        );
        let reanalyzed_without_presentation = analyze_source(
            &session,
            "no-presentation-implied-ranges.fab",
            &no_presentation_code,
            AnalyzeRequest::default(),
        )
        .expect("presentation-free emission reanalyzes");
        assert_eq!(
            original_ranges,
            assert_fhir_range_provenance(&reanalyzed_without_presentation),
            "range semantics survive emission without presentation facts"
        );

        let reanalyzed = analyze_source(
            &session,
            "reemitted-implied-ranges.fab",
            &original_code,
            AnalyzeRequest::default(),
        )
        .expect("emitted Faber source reanalyzes");
        let reanalyzed_ranges = assert_fhir_range_provenance(&reanalyzed);
        assert_eq!(
            original_ranges, reanalyzed_ranges,
            "Faber reanalysis retains ordered range semantics"
        );
        assert_eq!(
            original_code,
            emit(&reanalyzed),
            "reanalyzed Faber emits byte-identical source"
        );
    }
}

fn check_locale002_spellings(result: &crate::CheckDiagnosticsResult) -> Vec<String> {
    result
        .diagnostics
        .iter()
        .filter(|d| {
            matches!(
                d.diagnostic_id,
                Some(
                    DiagnosticId::LocaleKeywordSuggestion | DiagnosticId::SourceReadsAsOtherLocale
                )
            )
        })
        .filter_map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "spelling")
                .map(|arg| arg.value.clone())
        })
        .collect()
}

fn check_with_installed_pack(locale: &str, source: &str) -> crate::CheckDiagnosticsResult {
    let pack = crate::locale::LocalePack::from_toml_path(
        crate::locale::workspace_locale_pack_path(locale),
    )
    .expect("installed pack should load");
    check_diagnostics_for_source_with_locale_pack("main.fab", source, false, Some(&pack), None)
}

#[test]
fn check_valid_identifier_near_keyword_draws_no_locale002() {
    let result =
        check_with_installed_pack("en", "main {\n  let signed clamp ← 1\n  print clamp\n}\n");

    assert!(result.success, "diagnostics: {:?}", result.diagnostics);
    assert!(
        check_locale002_spellings(&result).is_empty(),
        "a valid identifier must not draw LOCALE002: {:?}",
        result.diagnostics
    );
}

#[test]
fn check_misspelled_name_at_resolve_error_draws_no_locale002() {
    // `clas` is one edit from the English `class` and rejected by the resolver
    // at its own span; the unknown-name error is the whole report.
    let result = check_with_installed_pack(
        "en",
        "main {\n  let signed clamp ← 1\n  let signed other ← clas\n}\n",
    );

    assert!(!result.success);
    assert!(
        check_locale002_spellings(&result).is_empty(),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn check_ordinary_english_names_draw_no_locale002() {
    // Each name is undeclared, so an unknown-identifier error sits at its span;
    // short names one edit from short keywords still draw no keyword guess.
    for name in [
        "status", "suite", "id", "sub", "out", "req", "res", "len", "db", "io",
    ] {
        let source = format!("main {{\n  let signed value ← {name}\n}}\n");
        let result = check_with_installed_pack("en", &source);

        assert!(!result.success);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
            "expected an unknown-identifier error for `{name}`: {:?}",
            result.diagnostics
        );
        assert!(
            check_locale002_spellings(&result).is_empty(),
            "ordinary name `{name}` must not draw LOCALE002: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn check_retired_declaration_word_draws_no_locale002() {
    // `statik` is one edit from the English `static`, whose declaration shape is
    // refused.
    let result = check_with_installed_pack("en", "main {\n  let signed value ← statik\n}\n");

    assert!(!result.success);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)),
        "expected an unknown-identifier error: {:?}",
        result.diagnostics
    );
    assert!(
        check_locale002_spellings(&result).is_empty(),
        "a retired declaration word must not draw LOCALE002: {:?}",
        result.diagnostics
    );
}

#[test]
fn check_misspelled_keyword_at_parse_error_draws_no_locale002() {
    // `retorn` is one edit from the English `return`; the parser rejects it.
    let result = check_with_installed_pack("en", "main {\n    return (1\n    retorn 1\n}\n");

    assert!(!result.success);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.phase == crate::diagnostics::DiagnosticPhase::Parse),
        "expected a parse error: {:?}",
        result.diagnostics
    );
    assert!(
        check_locale002_spellings(&result).is_empty(),
        "diagnostics: {:?}",
        result.diagnostics
    );
}

#[test]
fn check_unaccented_keyword_keeps_locale002() {
    // `funcao` folds to the pt-BR `função`, so the exact accent match is shown.
    let result = check_with_installed_pack("pt-BR", "funcao saudar() { }\n");

    assert!(!result.success);
    assert_eq!(
        check_locale002_spellings(&result),
        vec!["funcao".to_string()],
        "diagnostics: {:?}",
        result.diagnostics
    );
}

fn wrong_locale_diagnostic(result: &CheckDiagnosticsResult) -> Option<usize> {
    result.diagnostics.iter().position(|diagnostic| {
        diagnostic.diagnostic_id == Some(DiagnosticId::SourceReadsAsOtherLocale)
            && radix_semantic::arg_value(&diagnostic.args, "detected") == Some("la")
    })
}

fn assert_wrong_locale_reported_first(name: &str, source: &str) {
    let result = check_diagnostics_for_source(name, source, false);
    let reported = wrong_locale_diagnostic(&result).unwrap_or_else(|| {
        panic!(
            "no detected-locale diagnostic for {name}: {:?}",
            result.diagnostics
        )
    });
    let first_unknown = result
        .diagnostics
        .iter()
        .position(|diagnostic| {
            diagnostic.semantic_kind()
                == Some(crate::semantic::SemanticErrorKind::VariableUndefined)
        })
        .expect("unknown identifier error");
    assert!(
        reported < first_unknown,
        "diagnostics: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics[reported].is_error(),
        "detection must not be an error"
    );
}

#[test]
fn check_wrong_locale_source_reports_detected_locale_on_stdin_route() {
    assert_wrong_locale_reported_first("<stdin>", "incipit { nota 1 }");
}

#[test]
fn check_wrong_locale_source_reports_detected_locale_on_file_route() {
    let (_dir, path) = temp_fab("wrong-locale", "incipit { nota 1 }");
    let source = std::fs::read_to_string(&path).expect("read temp fab");
    assert_wrong_locale_reported_first(&path, &source);
}

#[test]
fn check_wrong_locale_source_reports_detected_locale_on_command_route() {
    assert_wrong_locale_reported_first("command-line", "incipit { nota 1 }");
}

#[test]
fn check_wrong_locale_source_reports_locales002_once_and_first() {
    // The reading note must not be doubled by a keyword-level LOCALE002 for
    // the same file, and it must precede the errors it explains.
    let result = check_diagnostics_for_source("once.fab", "incipit { nota 1 }", false);
    assert!(!result.success, "diagnostics: {:?}", result.diagnostics);
    let notes: Vec<usize> = result
        .diagnostics
        .iter()
        .enumerate()
        .filter_map(|(index, diagnostic)| {
            matches!(
                diagnostic.diagnostic_id,
                Some(
                    DiagnosticId::LocaleKeywordSuggestion | DiagnosticId::SourceReadsAsOtherLocale
                )
            )
            .then_some(index)
        })
        .collect();
    assert_eq!(notes.len(), 1, "diagnostics: {:?}", result.diagnostics);
    assert_eq!(
        result.diagnostics[notes[0]].diagnostic_id,
        Some(DiagnosticId::SourceReadsAsOtherLocale)
    );
    let first_error = result
        .diagnostics
        .iter()
        .position(crate::diagnostics::Diagnostic::is_error)
        .expect("the wrong-locale read must still fail");
    assert!(
        notes[0] < first_error,
        "diagnostics: {:?}",
        result.diagnostics
    );
}

/// A source whose `+++` frontmatter declares a locale draws no LOCALE002
/// wrong-locale advisory: the note must not claim the source has no declared
/// locale when it does. Asserts code and issue name — never message text.
#[test]
fn check_declared_locale_source_draws_no_locales002_note() {
    let source = "+++\nlocale = \"en\"\n+++\n\nincipit { nota 1 }";
    let result = check_diagnostics_for_source("declared.fab", source, false);
    assert!(!result.success, "diagnostics: {:?}", result.diagnostics);
    let notes: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::SourceReadsAsOtherLocale)
        })
        .collect();
    assert!(notes.is_empty(), "diagnostics: {:?}", result.diagnostics);
}

// ── single-file check/verify resolve frontmatter locales through the config ──
//
// `faber check` / `lex` / `parse` / `hir` / `cli-ir` / `verify` resolved a
// declared `+++ locale = "…" +++` through a default config's discovered
// workspace root only. The `_with_config` services take the
// caller's root/loader, and declaration detection no longer depends on the
// declared pack being loadable.

fn loader_only_config() -> crate::driver::Config {
    let en =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("en pack");
    let la =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .expect("la pack");
    let mut config = crate::driver::Config::default();
    config.locale_root = None;
    config.with_locale_pack_loader(crate::driver::LocalePackLoader::new(move |locale_id| {
        match locale_id {
            "en" => Ok(en.clone()),
            "la" => Ok(la.clone()),
            other => Err(format!("no pack for locale '{other}'")),
        }
    }))
}

#[test]
fn check_resolves_frontmatter_locale_through_config_loader() {
    let source = "+++\nlocale = \"la\"\n+++\n@ publica\nfunctio salve() { }\n";
    let result = crate::check_diagnostics_for_source_with_config(
        "la.fab",
        source,
        false,
        None,
        None,
        &loader_only_config(),
    );
    assert!(
        result.success,
        "a Latin frontmatter file must check with no workspace root: {:?}",
        result
            .diagnostics
            .iter()
            .map(|d| (d.diagnostic_id, d.args.clone()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn check_fails_closed_on_unresolvable_frontmatter_locale() {
    let source = "+++\nlocale = \"zh-Hant\"\n+++\n@ publica\nfunctio salve() { }\n";
    let result = crate::check_diagnostics_for_source_with_config(
        "la.fab",
        source,
        false,
        None,
        None,
        &loader_only_config(),
    );
    assert!(
        !result.success,
        "an unloadable declared locale must fail the check"
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::LoadFailed)),
        "expected LOCALE003 load_failed, got {:?}",
        result.diagnostics
    );
}

#[test]
fn source_declares_locale_is_independent_of_pack_loadability() {
    // Declaration is a frontmatter fact: an unloadable locale id still
    // declares, and only the absence of the key does not.
    assert!(crate::source_declares_locale(
        "a.fab",
        "+++\nlocale = \"no-such-locale\"\n+++\nmain { }\n"
    ));
    assert!(crate::source_declares_locale(
        "a.fab",
        "+++\nlocale = 7\n+++\nmain { }\n"
    ));
    assert!(!crate::source_declares_locale("a.fab", "main { }\n"));
    assert!(!crate::source_declares_locale(
        "a.fab",
        "+++\nother = \"la\"\n+++\nmain { }\n"
    ));
}

#[test]
fn stablehlo_is_external_on_both_surfaces() {
    assert!(
        discoverable_targets()
            .iter()
            .all(|target| target.as_str() != "stablehlo")
    );
}

#[test]
fn faber_surface_clif_and_metal_text_align_flags_and_notes() {
    let clif = target_capabilities_for_surface(
        TargetCommandSurface::Faber,
        crate::codegen::Target::MirClif,
    );
    assert!(clif.check);
    assert!(
        !clif.run,
        "shared Faber rows leave run to the faber adapter"
    );
    if crate::codegen::Target::MirClif.is_available() {
        assert!(clif.build, "clif must advertise build when available");
        assert!(
            clif.package,
            "clif must advertise package builds when available"
        );
    }
    assert!(
        clif.note.contains("faber build") && clif.note.contains("clif-jit"),
        "clif Faber note must describe build and clif-jit run distinction: {}",
        clif.note
    );
    assert!(
        !clif.note.contains("emit-only") && !clif.note.contains("package compilation not"),
        "clif Faber note must not contradict build/package support: {}",
        clif.note
    );

    let metal = target_capabilities_for_surface(
        TargetCommandSurface::Faber,
        crate::codegen::Target::MirMetal,
    );
    assert!(metal.check);
    assert!(
        !metal.run,
        "shared Faber rows leave run to the faber adapter"
    );
    if crate::codegen::Target::MirMetal.is_available() {
        assert!(metal.build, "metal must advertise build when available");
        assert!(
            metal.package,
            "metal must advertise package builds when available"
        );
    }
    assert!(
        metal.note.contains("faber build --target metal")
            && metal.note.contains("faber run --device metal"),
        "metal Faber note must describe both build/emit and device run routes: {}",
        metal.note
    );
    assert!(
        !metal.note.contains("emit-only"),
        "metal Faber note must not claim emit-only when build/package are supported: {}",
        metal.note
    );
}

#[test]
fn faber_surface_all_discoverable_targets_match_package_and_note_invariants() {
    for &target in discoverable_targets() {
        let caps = target_capabilities_for_surface(TargetCommandSurface::Faber, target);
        assert!(caps.check, "{target:?} must advertise check");
        assert!(
            !caps.run,
            "{target:?} shared Faber row must leave run to the faber adapter"
        );

        let (expect_build, expect_package) = match target {
            crate::codegen::Target::MirWasm => (false, false),
            crate::codegen::Target::HirFaber => (true, false),
            crate::codegen::Target::HirRust
            | crate::codegen::Target::HirFhir
            | crate::codegen::Target::HirGo
            | crate::codegen::Target::HirSwift
            | crate::codegen::Target::HirPython
            | crate::codegen::Target::HirC
            | crate::codegen::Target::MirClif
            | crate::codegen::Target::MirMetal
            | crate::codegen::Target::HirTypeScript => (true, true),
            crate::codegen::Target::MirStepper
            | crate::codegen::Target::MirAmd
            | crate::codegen::Target::MirScena => {
                unreachable!("hidden target {target:?} must not be discoverable")
            }
        };

        if target.is_available() {
            assert_eq!(
                caps.build, expect_build,
                "{target:?} Faber build capability"
            );
            assert_eq!(
                caps.package, expect_package,
                "{target:?} Faber package capability"
            );
        }
        if expect_build {
            assert!(
                !caps.note.contains("emit-only"),
                "{target:?} supports build so its note must not say emit-only: {}",
                caps.note
            );
        }
        if expect_package {
            assert!(
                !caps.note.contains("package compilation not")
                    && !caps.note.contains("not a package runtime")
                    && !caps.note.contains("default in faber, outside full-targets"),
                "{target:?} supports package builds so its note must not contradict it: {}",
                caps.note
            );
        }
    }
}

#[test]
fn check_surfaces_base64_section_warnings_and_respects_policy() {
    let long_bytes = vec![b'x'; 60];
    let long_b64 = handroll::base64::encode_wrapped(&long_bytes).replace('\n', "");
    assert!(long_b64.len() > handroll::base64::MIME_LINE_WIDTH);
    let w0005_source = format!(
        "main {{}}\n\n+++ base64 stdout sha256:{}\n{long_b64}\n",
        handroll::sha256_hex(&long_bytes),
    );

    let big_bytes = vec![0u8; crate::driver::BASE64_SECTION_CAP + 1];
    let w0006_source = format!(
        "main {{}}\n\n+++ base64 stdout sha256:{}\n{}\n",
        handroll::sha256_hex(&big_bytes),
        handroll::base64::encode_wrapped(&big_bytes),
    );

    for (name, source, expected_id, expected_line) in [
        (
            "w0005.fab",
            w0005_source,
            DiagnosticId::Base64LineTooLong,
            3,
        ),
        (
            "w0006.fab",
            w0006_source,
            DiagnosticId::Base64SectionOverCap,
            3,
        ),
    ] {
        let base_config = loader_only_config();

        let warned = crate::check_diagnostics_for_source_with_config(
            name,
            &source,
            false,
            None,
            None,
            &base_config,
        );
        assert!(
            warned.success,
            "{name} should succeed with default policy: {:?}",
            warned.diagnostics
        );
        let matching: Vec<_> = warned
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(expected_id))
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "{name} should emit {expected_id:?} once: {:?}",
            warned.diagnostics
        );
        assert!(!matching[0].is_error());
        assert_eq!(matching[0].line, Some(expected_line));

        let deny_config = base_config
            .clone()
            .with_diagnostic_policy(crate::driver::DiagnosticPolicy::deny_warnings());
        let denied = crate::check_diagnostics_for_source_with_config(
            name,
            &source,
            false,
            None,
            None,
            &deny_config,
        );
        assert!(
            !denied.success,
            "{name} must fail under --deny-warnings: {:?}",
            denied.diagnostics
        );
        let denied_matching: Vec<_> = denied
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id == Some(expected_id))
            .collect();
        assert_eq!(
            denied_matching.len(),
            1,
            "{name} should emit promoted {expected_id:?} once"
        );
        assert!(denied_matching[0].is_error());

        let allow_config = base_config.with_diagnostic_policy(
            crate::driver::DiagnosticPolicy::default().with_allow(expected_id.code()),
        );
        let allowed = crate::check_diagnostics_for_source_with_config(
            name,
            &source,
            false,
            None,
            None,
            &allow_config,
        );
        assert!(
            allowed.success,
            "{name} should succeed under --allow {}: {:?}",
            expected_id.code(),
            allowed.diagnostics
        );
        assert!(
            !allowed
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected_id)),
            "{name} should suppress {expected_id:?} under --allow"
        );
    }
}

#[test]
fn check_test_only_checks_bodies_without_running_them() {
    let good = "+++ faber test\ntest \"not run\" { assert false }\n";
    let result = super::check_diagnostics_for_source("test-only.fab", good, false);
    assert!(result.success, "{:?}", result.diagnostics);
    let bad = "+++ faber test\ntest \"bad\" { missing_name() }\n";
    let result = super::check_diagnostics_for_source("test-only.fab", bad, false);
    assert!(!result.success, "{:?}", result.diagnostics);
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.line == Some(2)
                && diagnostic
                    .source_line
                    .as_deref()
                    .is_some_and(|line| line.contains("missing_name"))
        }),
        "diagnostic must name the physical test-body line: {:?}",
        result.diagnostics
    );
    let with_header =
        "+++ toml\r\nlocale = \"en\"\r\n\r\n+++ faber test\r\ntest \"bad\" { missing_name() }\r\n";
    let result = super::check_diagnostics_for_source("test-only.fab", with_header, false);
    assert!(result.diagnostics.iter().any(|diagnostic| {
        diagnostic.line == Some(5)
            && diagnostic
                .source_line
                .as_deref()
                .is_some_and(|line| line.contains("missing_name"))
    }));
    for source in [good, bad] {
        let result = super::check_diagnostics_for_source_with_backend(
            "test-only.fab",
            source,
            false,
            None,
            None,
            &crate::driver::Config::default(),
            Some(crate::codegen::Target::HirSwift),
        );
        assert_eq!(result.success, source == good, "{:?}", result.diagnostics);
    }
}

#[test]
fn header_comment_warnings_skip_colocated_and_standalone_test_sections() {
    let long_header = (1..=12)
        .map(|i| format!("# line {i}"))
        .collect::<Vec<_>>()
        .join("\n");

    // Standalone test-only file: neither W0070 nor W0071 may fire.
    let standalone_large = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber test\n{long_header}\ntest \"ok\" {{ assert 1 ≡ 1 }}\n"
    );
    let result = super::check_diagnostics_for_source("only-large.fab", &standalone_large, false);
    assert!(
        result.diagnostics.iter().all(|d| !matches!(
            d.diagnostic_id,
            Some(
                crate::diagnostics::DiagnosticId::LargeHeaderComment
                    | crate::diagnostics::DiagnosticId::LicenseComment
            )
        )),
        "standalone test-only file must not emit W0070/W0071: {:?}",
        result.diagnostics
    );

    let standalone_license = "+++ toml\nlocale = \"en\"\n\n+++ faber test\n# SPDX-License-Identifier: MIT\ntest \"ok\" { assert 1 ≡ 1 }\n";
    let result = super::check_diagnostics_for_source("only-license.fab", standalone_license, false);
    assert!(
        result.diagnostics.iter().all(|d| !matches!(
            d.diagnostic_id,
            Some(
                crate::diagnostics::DiagnosticId::LargeHeaderComment
                    | crate::diagnostics::DiagnosticId::LicenseComment
            )
        )),
        "standalone test-only file must not emit W0070/W0071: {:?}",
        result.diagnostics
    );

    // Co-located dual-section document: main section warns, test section stays clean.
    let colocated = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{long_header}\n@ public\nfn f() → signed {{ return 1 }}\n\n+++ faber test\n# SPDX-License-Identifier: MIT\n{long_header}\ntest \"f\" {{ assert f() ≡ 1 }}\n"
    );
    let inspected = super::inspect_diagnostics_for_source_with_config(
        "dual.fab",
        &colocated,
        false,
        None,
        None,
        &crate::driver::Config::default(),
    );
    assert!(
        inspected
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(crate::diagnostics::DiagnosticId::LargeHeaderComment)),
        "main +++ faber section must emit W0070: {:?}",
        inspected.diagnostics
    );
    let test_section = inspected
        .test_section
        .expect("dual-section inspection must include test_section");
    assert!(
        test_section
            .inspection
            .diagnostics
            .iter()
            .all(|d| !matches!(
                d.diagnostic_id,
                Some(
                    crate::diagnostics::DiagnosticId::LargeHeaderComment
                        | crate::diagnostics::DiagnosticId::LicenseComment
                )
            )),
        "co-located +++ faber test section must not emit W0070/W0071: {:?}",
        test_section.inspection.diagnostics
    );
}

#[test]
fn header_comment_budget_config_controls_w0070_through_check_service() {
    let long_header = (1..=12)
        .map(|i| format!("# line {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{long_header}\nmain {{}}\n");

    let raised = crate::driver::Config::default().with_header_comment_budget(15);
    let result = super::check_diagnostics_for_source_with_backend(
        "raised.fab",
        &source,
        false,
        None,
        None,
        &raised,
        None,
    );
    assert!(
        result.diagnostics.iter().all(|d| {
            d.diagnostic_id != Some(crate::diagnostics::DiagnosticId::LargeHeaderComment)
        }),
        "{:?}",
        result.diagnostics
    );

    let disabled = crate::driver::Config::default().with_header_comment_budget(0);
    let result = super::check_diagnostics_for_source_with_backend(
        "disabled.fab",
        &source,
        false,
        None,
        None,
        &disabled,
        None,
    );
    assert!(
        result.diagnostics.iter().all(|d| {
            d.diagnostic_id != Some(crate::diagnostics::DiagnosticId::LargeHeaderComment)
        }),
        "{:?}",
        result.diagnostics
    );
}
