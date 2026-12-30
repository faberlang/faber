//! Companion tests for `EmitterVerb::BuildFiles` (`package_files_v1`) on `faber-emit-ts`.

use faber_emitter_api::{
    EmitterInput, EmitterOptions, EmitterRequest, EmitterVerb, InProcessEmitter,
};
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBlock, HirFunction, HirId, HirItem, HirItemKind, HirModule, HirPresentation,
    LibraryRegistry,
};
use radix_hir_fhir::artifact::{
    ContractRolesWire, DisplayTokensWire, EligibilityReasonWire, EligibilityStatusWire,
    FunctionEligibilityWire, FunctionFactTableWire, FunctionProvenanceTableWire,
    KernelEligibilityWire, KernelRequirementsWire, ResolverSnapshot, ShapeObligationTableWire,
    SourceIdentity, TensorEdgePolicyTableWire,
};
use radix_hir_fhir::emitter_package::EmitterPackage;
use radix_hir_fhir::loaded::{LoadedUnit, reconstruct};
use radix_hir_fhir::{HirArtifact, SCHEMA_VERSION, encode_sexp, wire_shape_hash};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeTable};
use std::collections::BTreeMap;

use crate::protocol::{EXIT_DATA_ERROR, EXIT_USAGE};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn base_artifact(relative_path: &str, with_helper_fn: bool) -> HirArtifact {
    let types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let mut interner = Vec::new();
    let mut items = Vec::new();
    let mut eligibility = Vec::new();
    if with_helper_fn {
        interner.push("helper_noop".to_owned());
        let fn_def = DefId(1);
        items.push(HirItem {
            id: HirId(1),
            def_id: fn_def,
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(HirFunction {
                name: radix_lexer::Symbol(0),
                type_params: Vec::new(),
                params: Vec::new(),
                cli_args: None,
                ret_ty: Some(void_ty),
                err_ty: None,
                body: Some(HirBlock::simple(Vec::new(), None, Span::default())),
                posture: CallablePosture::SyncFinite,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
                is_kernel: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
            })),
            span: Span::default(),
        });
        eligibility.push((
            fn_def,
            FunctionEligibilityWire {
                status: EligibilityStatusWire::Unproven,
                reasons: vec![EligibilityReasonWire::MissingBody],
                dependencies: Vec::new(),
            },
        ));
    }
    let entry = (!with_helper_fn).then(|| HirBlock::simple(Vec::new(), None, Span::default()));
    HirArtifact {
        schema_version: SCHEMA_VERSION,
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "test-hash".to_owned(),
            relative_path: relative_path.to_owned(),
        },
        portable_policy: String::new(),
        hir: HirModule {
            items,
            entry,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        presentation: HirPresentation::empty(),
        cli_program: None,
        types: types.snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner,
        resolver: ResolverSnapshot {
            namespace_exports: Vec::new(),
            file_interfaces: Vec::new(),
            used_namespaces: Vec::new(),
            imported_nominal_types: Vec::new(),
            ambiguous_imported_nominal_types: Vec::new(),
            conversion_rows: Vec::new(),
            module_bindings: Vec::new(),
            selective_shader_contract_roles: Vec::new(),
        },
        libraries: LibraryRegistry::default(),
        function_facts: FunctionFactTableWire {
            entries: Vec::new(),
            entry: None,
        },
        callable_discipline: Vec::new(),
        resolved_uses: Vec::new(),
        analysis_stamp: 1,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: ShapeObligationTableWire::default(),
        contract_roles: ContractRolesWire::default(),
        kernel_requirements: KernelRequirementsWire::default(),
        kernel_eligibility: KernelEligibilityWire {
            functions: eligibility,
        },
        tensor_edge_policies: TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
        conversation_constructor: None,
        discard_binding_exprs: Vec::new(),
        deprecations: radix_hir::HirDeprecationTable::default(),
    }
}

fn fixture_manifest() -> String {
    r#"{"version":1,"manifest":null,"entry":"src/main.fab","device":null,"modules":[{"source":"src/main.fab","segments":["main"],"document":"module-0.fab","imports":[{"binding":"helper","source":"src/helper.fab"}],"providers":[]},{"source":"src/helper.fab","segments":["helper"],"document":"module-1.fab","imports":[],"providers":[]}]}"#.to_owned()
}

fn build_fixture_dir() -> Result<
    (tempfile::TempDir, String, Vec<HirArtifact>, Vec<LoadedUnit>),
    Box<dyn std::error::Error>,
> {
    let manifest = fixture_manifest();
    let main_art = base_artifact("src/main.fab", false);
    let helper_art = base_artifact("src/helper.fab", true);
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("package.json"), &manifest)?;
    std::fs::write(
        dir.path().join("module-0.fab"),
        format!("+++ sexp hir\n{}\n", encode_sexp(&main_art)?),
    )?;
    std::fs::write(
        dir.path().join("module-1.fab"),
        format!("+++ sexp hir\n{}\n", encode_sexp(&helper_art)?),
    )?;
    let main_unit = reconstruct(main_art.clone())?;
    let helper_unit = reconstruct(helper_art.clone())?;
    Ok((
        dir,
        manifest,
        vec![main_art, helper_art],
        vec![main_unit, helper_unit],
    ))
}

fn validate_bundle_keys(value: &serde_json::Value) -> TestResult {
    let obj = value.as_object().ok_or("bundle must be a JSON object")?;
    assert_eq!(
        obj.len(),
        2,
        "bundle must contain only entry and files: {obj:?}"
    );
    let entry = obj
        .get("entry")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing entry string")?;
    let files = obj
        .get("files")
        .and_then(serde_json::Value::as_array)
        .ok_or("missing files array")?;
    let mut paths = Vec::with_capacity(files.len());
    for file in files {
        let file_obj = file.as_object().ok_or("file entry must be object")?;
        assert_eq!(
            file_obj.len(),
            2,
            "file entry must contain only path and text"
        );
        let path = file_obj
            .get("path")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing path string")?;
        let text = file_obj
            .get("text")
            .and_then(serde_json::Value::as_str)
            .ok_or("missing text string")?;
        assert!(!path.is_empty(), "empty path");
        assert!(path.ends_with(".ts"), "expected .ts file, got {path}");
        assert!(!text.is_empty(), "empty source text for {path}");
        paths.push(path);
    }
    assert!(
        paths.contains(&entry),
        "entry {entry} missing from {paths:?}"
    );
    let mut sorted = paths.clone();
    sorted.sort_unstable();
    assert_eq!(paths, sorted, "files must be sorted deterministically");
    Ok(())
}

#[test]
fn build_files_package_dir_and_sealed_ir_match() -> TestResult {
    let (dir, manifest, artifacts, units) = build_fixture_dir()?;
    let dir_out = super::Emitter
        .execute(EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::PackageDir(dir.path()),
            options: EmitterOptions::default(),
        })
        .map_err(|err| format!("{err:?}"))?;
    assert!(!dir_out.executable);

    let bundle: serde_json::Value = serde_json::from_slice(&dir_out.bytes)?;
    validate_bundle_keys(&bundle)?;
    assert_eq!(bundle["entry"], "main.ts");
    let paths: Vec<&str> = bundle["files"]
        .as_array()
        .ok_or("files array")?
        .iter()
        .filter_map(|f| f["path"].as_str())
        .collect();
    assert_eq!(paths, vec!["helper.ts", "main.ts"]);

    let pkg_for_artifacts: EmitterPackage = serde_json::from_str(&manifest)?;
    let sealed_artifacts = (pkg_for_artifacts, artifacts);
    let art_out = super::Emitter
        .execute(EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::SealedIr(&sealed_artifacts),
            options: EmitterOptions::default(),
        })
        .map_err(|err| format!("{err:?}"))?;
    assert_eq!(art_out.bytes, dir_out.bytes);

    let pkg_for_units: EmitterPackage = serde_json::from_str(&manifest)?;
    let sealed_units = (pkg_for_units, units);
    let unit_out = super::Emitter
        .execute(EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::SealedIr(&sealed_units),
            options: EmitterOptions::default(),
        })
        .map_err(|err| format!("{err:?}"))?;
    assert_eq!(unit_out.bytes, dir_out.bytes);
    Ok(())
}

#[test]
fn build_files_rejects_invalid_inputs_and_passes_through_refusals() -> TestResult {
    let doc_err = super::Emitter
        .execute(EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::Document("+++ sexp hir\n(bad)\n"),
            options: EmitterOptions::default(),
        })
        .err()
        .ok_or("expected document refusal")?;
    assert_eq!(doc_err.status(), EXIT_USAGE);

    let wrong_sealed = 42u32;
    let sealed_err = super::Emitter
        .execute(EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::SealedIr(&wrong_sealed),
            options: EmitterOptions::default(),
        })
        .err()
        .ok_or("expected sealed IR type refusal")?;
    assert_eq!(sealed_err.status(), EXIT_USAGE);

    let manifest = fixture_manifest();
    let mut missing_entry_pkg: EmitterPackage = serde_json::from_str(&manifest)?;
    missing_entry_pkg.entry = None;
    let artifacts = vec![
        base_artifact("src/main.fab", false),
        base_artifact("src/helper.fab", true),
    ];
    let missing_entry = (missing_entry_pkg, artifacts);
    let err = super::Emitter
        .execute(EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::SealedIr(&missing_entry),
            options: EmitterOptions::default(),
        })
        .err()
        .ok_or("expected missing entry refusal")?;
    assert_eq!(err.status(), EXIT_DATA_ERROR);
    let refusal: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes())?;
    assert_eq!(refusal["kind"], "refusal");
    assert_eq!(refusal["issue"], "ts_package_entry_missing");

    let mismatch_pkg: EmitterPackage = serde_json::from_str(&manifest)?;
    let mismatch = (mismatch_pkg, Vec::<HirArtifact>::new());
    let mismatch_err = super::Emitter
        .execute(EmitterRequest {
            verb: EmitterVerb::BuildFiles,
            input: EmitterInput::SealedIr(&mismatch),
            options: EmitterOptions::default(),
        })
        .err()
        .ok_or("expected length mismatch error")?;
    assert_eq!(mismatch_err.status(), EXIT_DATA_ERROR);
    let mismatch_refusal: serde_json::Value =
        serde_json::from_slice(&mismatch_err.to_stderr_bytes())?;
    assert_eq!(mismatch_refusal["issue"], "ts_package_length_mismatch");
    Ok(())
}

#[test]
fn build_files_leaves_capabilities_package_files_v1_unset() -> TestResult {
    // WHY: `crates/faber/src/commands/emitter_plugin.rs:1905` switches ordinary
    // `faber build -t ts` package builds from standalone Node `.mjs` bundling to
    // `build-files` when `package_files_v1` is true, and `emitter_files.rs:94`
    // rejects `.ts` files under `output_extension = "mjs"`.
    let json = super::Emitter
        .capabilities_json()
        .map_err(|err| format!("{err:?}"))?;
    let caps: serde_json::Value = serde_json::from_str(&json)?;
    assert_eq!(caps.get("package_files_v1"), None);
    Ok(())
}
