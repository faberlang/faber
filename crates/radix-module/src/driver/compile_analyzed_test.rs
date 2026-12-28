//! ST2-2.10a: [`compile_analyzed`] is a behavior-preserving extraction of
//! [`compile`]'s analysis-to-output tail. A trivial source compiled whole and
//! the same source analyzed separately, then handed to the seam, must agree
//! on output.

use super::{AnalyzeRequest, Config, ModuleCompileRequest, Session, analyze_source, compile, compile_analyzed};

#[cfg(feature = "mir-clif")]
const DEVICE_HELPER_SOURCE: &str = r#"+++
locale = "en"
+++

fn helper(f32 value) → f32 {
    return value * 2.0
}

@ kernel
@ public
fn transform(f32 value) → f32 {
    return helper(value)
}
"#;

/// A helper with a host effect stays host-usable but is refused at the device
/// call in every device mode.
const DEVICE_ILLEGAL_HELPER_SOURCE: &str = r#"+++
locale = "en"
+++

fn noisy(f32 value) → f32 {
    if value ≺ 0.0 then panic "negative"
    return value
}

@ kernel
@ public
fn transform(f32 value) → f32 {
    return noisy(value)
}
"#;

/// The MIR target whose native emission still runs the device-mode policy. The
/// Metal text lane is retired (a Metal launch goes only through KIR), so its
/// policy is proved through the Cranelift target's ordinary lowering.
#[cfg(feature = "mir-clif")]
fn device_mode_emit_targets() -> Vec<crate::codegen::Target> {
    vec![crate::codegen::Target::MirClif]
}

#[cfg(feature = "mir-clif")]
fn assert_device_mode_host_call_rejected(result: &super::CompileResult) {
    assert!(result.output.is_none(), "a required-device refusal must precede output");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id == Some(crate::diagnostics::DiagnosticId::KernelHostCall)),
        "{:?}",
        result.diagnostics
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn device_mode_compile_analyzed_threads_policy_into_direct_emit() {
    use super::DeviceMode;
    for target in device_mode_emit_targets() {
        // Verified local ordinary helpers are admitted in every device mode,
        // so the legal helper source compiles without an eligible-mode opt-in.
        for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
            let session = Session::new(Config::default().with_target(target).with_device_mode(mode));
            let analysis = analyze_source(&session, "device-mode.fab", DEVICE_HELPER_SOURCE, AnalyzeRequest::default())
                .unwrap_or_else(|diagnostics| panic!("{target:?} {mode:?}: {diagnostics:?}"));
            let output = compile_analyzed(&session, "device-mode.fab", DEVICE_HELPER_SOURCE, analysis);
            assert!(output.success(), "{target:?} {mode:?}: {:?}", output.diagnostics);
            assert!(output.output.is_some(), "{target:?} {mode:?}");
        }
        let explicit = Session::new(
            Config::default()
                .with_target(target)
                .with_device_mode(DeviceMode::Explicit),
        );
        let refused = compile(
            &explicit,
            "device-mode.fab",
            DEVICE_ILLEGAL_HELPER_SOURCE,
            ModuleCompileRequest::default(),
        );
        assert_device_mode_host_call_rejected(&refused);
    }
}

#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
#[test]
fn device_mode_loaded_hir_obeys_consumer_policy_at_direct_emit() {
    use super::DeviceMode;
    let producer = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::HirFhir)
            .with_device_mode(DeviceMode::Eligible),
    );
    let analysis = analyze_source(&producer, "device-mode.fab", DEVICE_HELPER_SOURCE, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("eligible producer: {diagnostics:?}"));
    let artifact = crate::hir::serialize::from_analyzed(&analysis, "device-mode-source", "device-mode.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("encode eligible HIR");
    for target in device_mode_emit_targets() {
        for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
            let loaded = crate::hir::artifact::load_hir_sexp(&bytes).expect("load eligible HIR");
            let consumer = Session::new(Config::default().with_target(target).with_device_mode(mode));
            let result = compile_analyzed(&consumer, "device-mode.fab", DEVICE_HELPER_SOURCE, loaded);
            assert!(result.success(), "{target:?} {mode:?}: {:?}", result.diagnostics);
            assert!(result.output.is_some(), "{target:?} {mode:?}");
        }
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn device_mode_compile_analyzed_inspection_honors_config_policy() {
    use super::DeviceMode;
    for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
        let config = Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_device_mode(mode);
        let output =
            crate::services::mir_output_for_source_with_config("device-mode.fab", DEVICE_HELPER_SOURCE, config);
        assert!(output.is_ok(), "{mode:?}: {output:?}");
    }
    let refused = crate::services::mir_output_for_source_with_config(
        "device-mode.fab",
        DEVICE_ILLEGAL_HELPER_SOURCE,
        Config::default().with_target(crate::codegen::Target::MirClif),
    );
    assert!(refused.is_err(), "illegal helper must stay refused in default mode");
}

#[test]
fn rational_arena_refuses_before_target_output() {
    let source = "+++\nlocale = \"en\"\n+++\n\nfn example(i32 x) → i32 { return x }\n";
    for shape in ["signature", "nested", "expression"] {
        for &target in radix_target::Target::ALL {
            if matches!(target, radix_target::Target::HirFhir | radix_target::Target::HirFaber) {
                continue;
            }
            let session = Session::new(Config::default().with_target(target).with_dev_locale_root());
            let mut analysis = analyze_source(&session, "rational.fab", source, AnalyzeRequest::default())
                .unwrap_or_else(|errors| panic!("{target}: {errors:?}"));
            let rational = analysis.types.rational();
            let ty = if shape == "nested" {
                let optional = analysis.types.option(rational);
                analysis.types.map(rational, optional)
            } else {
                rational
            };
            let function = analysis
                .hir
                .items
                .iter_mut()
                .find_map(|item| match &mut item.kind {
                    crate::hir::HirItemKind::Function(function) => Some(function),
                    _ => None,
                })
                .unwrap();
            if shape == "expression" {
                let expression = function
                    .body
                    .as_mut()
                    .unwrap()
                    .statements
                    .iter_mut()
                    .find_map(|stmt| match &mut stmt.kind {
                        crate::hir::HirStatementKind::Return(Some(expression)) => Some(expression),
                        _ => None,
                    })
                    .unwrap();
                expression.ty = Some(ty);
            } else {
                function.params[0].ty = ty;
            }
            #[cfg(feature = "hir-fhir")]
            {
                let mut interchange = analysis.clone();
                interchange.presentation.authored_types.clear();
                let document =
                    crate::services::encode_portable_hir_document("rational.fab", &interchange, "", None).unwrap();
                let split = super::split_frontmatter(&document).unwrap();
                let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
                let restored = radix_types::TypeTable::from_snapshot(artifact.types).unwrap();
                assert!(radix_codegen_shared::reject_rational_route(&restored, "test", false).is_err());
            }
            let result = compile_analyzed(&session, "rational.fab", source, analysis);
            assert!(result.output.is_none(), "{shape} {target}");
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.issue() == Some("rational_type_target_unsupported_not_yet")
                        && d.args
                            .iter()
                            .any(|a| a.name == "target" && a.value == target.as_str())
                        && d.args
                            .iter()
                            .any(|a| a.name == "type" && a.value == "rational")),
                "{shape} {target}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn rational_in_nested_carried_provider_refuses_before_output() {
    use super::{CarriedProviderUnit, ProviderUnit};
    use std::sync::{Arc, Mutex};

    let source = "+++\nlocale = \"en\"\n+++\n\nfn example(i32 x) → i32 { return x }\n";
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::HirRust)
            .with_dev_locale_root(),
    );
    let analyze = || analyze_source(&session, "provider.fab", source, AnalyzeRequest::default()).unwrap();
    let mut root = analyze();
    root.types = radix_types::TypeTable::new();
    let mut leaf = analyze();
    leaf.types = radix_types::TypeTable::new();
    let make_provider = |unit: super::AnalyzedModule| {
        CarriedProviderUnit::Unit(Arc::new(Mutex::new(ProviderUnit {
            hir: unit.hir,
            types: unit.types,
            interner: unit.interner,
            resolver: unit.resolver,
            tensor_edge_policies: unit.tensor_edge_policies,
            radix_lanes: unit.radix_lanes,
            kernel_eligibility: unit.kernel_eligibility,
            shape_obligations: unit.shape_obligations,
            diagnostics: unit.diagnostics,
            nested: unit.provider_units,
            local_constant_facts: unit.local_constant_facts,
        })))
    };
    let leaf = make_provider(leaf);
    {
        let guard = leaf.lock_unit().unwrap();
        let def_id = guard
            .hir
            .items
            .iter()
            .find(|item| matches!(item.kind, radix_hir::HirItemKind::Function(_)))
            .unwrap()
            .def_id;
        let promoted = super::AnalyzedModule::from_carried_provider(
            &guard,
            crate::runtime_contract::display_tokens::DisplayTokens::latin(),
        );
        assert!(promoted.function_facts.has_fact(def_id));
    }
    let mut middle = analyze();
    middle.types = radix_types::TypeTable::new();
    middle.provider_units.insert("leaf", leaf.clone());
    let middle = make_provider(middle);
    if let CarriedProviderUnit::Unit(ref unit) = leaf {
        unit.lock().unwrap().nested.insert("cycle", middle.clone());
    }
    root.provider_units.insert("middle", middle.clone());
    root.provider_units.insert("shared", middle.clone());
    use crate::codegen::input::{CodegenAnalysis, CodegenProvider};
    assert!(root.reject_rational_route("rust", false).is_ok());
    if let Some(CodegenProvider::Unit(provider)) = root.provider("middle") {
        if let Some(CodegenProvider::Unit(nested)) = provider.provider("leaf") {
            let def_id = nested
                .hir()
                .items
                .iter()
                .find(|item| matches!(item.kind, radix_hir::HirItemKind::Function(_)))
                .unwrap()
                .def_id;
            assert!(nested.function_facts().has_fact(def_id));
            assert!(nested.reject_rational_route("rust", false).is_ok());
        } else {
            panic!("missing nested provider");
        }
    } else {
        panic!("missing provider");
    }
    if let CarriedProviderUnit::Unit(ref unit) = middle {
        unit.lock().unwrap().types.rational();
    }
    if let CarriedProviderUnit::Unit(ref unit) = leaf {
        unit.lock().unwrap().nested = Default::default();
    }
    if let Some(CodegenProvider::Unit(provider)) = root.provider("middle") {
        if let Some(CodegenProvider::Unit(nested)) = provider.provider("leaf") {
            assert!(nested.reject_rational_route("rust", false).is_ok());
        } else {
            panic!("missing nested provider");
        }
    } else {
        panic!("missing provider");
    }
    if let CarriedProviderUnit::Unit(ref unit) = leaf {
        unit.lock().unwrap().nested.insert("cycle", middle.clone());
    }
    if let Some(CodegenProvider::Unit(provider)) = root.provider("middle") {
        if let Some(CodegenProvider::Unit(nested)) = provider.provider("leaf") {
            assert!(nested.reject_rational_route("rust", false).is_err());
            assert!(nested.reject_rational_route("fhir", true).is_ok());
        } else {
            panic!("missing nested provider");
        }
    } else {
        panic!("missing provider");
    }
    if let CarriedProviderUnit::Unit(ref unit) = middle {
        unit.lock().unwrap().types = radix_types::TypeTable::new();
    }
    if let CarriedProviderUnit::Unit(ref unit) = leaf {
        unit.lock().unwrap().types.rational();
    }
    let pack = crate::locale::latin_locale_pack();
    let surface = crate::locale::KeywordSurface::new(&pack);
    let error = match crate::codegen::generate_from_analyzed(crate::codegen::Target::HirRust, &root, &surface) {
        Err(error) => error,
        Ok(_) => panic!("provider rational reached emission"),
    };
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "rational_type_target_unsupported_not_yet")
    );
    if let Some(CodegenProvider::Unit(provider)) = root.provider("middle") {
        let error = match crate::codegen::generate_from_analyzed(crate::codegen::Target::HirRust, &*provider, &surface)
        {
            Err(error) => error,
            Ok(_) => panic!("nested provider rational reached emission"),
        };
        assert_eq!(
            error
                .args
                .iter()
                .find(|a| a.name == "target")
                .unwrap()
                .value,
            "rust"
        );
    } else {
        panic!("missing provider");
    }
    assert!(root.reject_rational_route("fhir", true).is_ok());
    let result = compile_analyzed(&session, "root.fab", source, root);
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.issue() == Some("rational_type_target_unsupported_not_yet")
                && d.args
                    .iter()
                    .any(|a| a.name == "target" && a.value == "rust")
                && d.args
                    .iter()
                    .any(|a| a.name == "type" && a.value == "rational")),
        "{:?}",
        result.diagnostics
    );
    if let CarriedProviderUnit::Unit(ref unit) = leaf {
        unit.lock().unwrap().nested = Default::default();
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn rational_preflight_accepts_clean_source() {
    let source = "+++\nlocale = \"en\"\n+++\n\nfn example(i32 x) → i32 { return x }\n";
    let session = Session::new(
        Config::default()
            .with_target(crate::codegen::Target::HirFaber)
            .with_dev_locale_root(),
    );
    let analysis = analyze_source(&session, "clean.fab", source, AnalyzeRequest::default()).unwrap();
    for &target in radix_target::Target::ALL {
        assert!(
            radix_codegen_shared::reject_rational_type(&analysis.types, target).is_ok(),
            "{target}"
        );
    }
    let result = compile_analyzed(&session, "clean.fab", source, analysis);
    assert!(result.output.is_some(), "{:?}", result.diagnostics);
    #[cfg(feature = "mir-core")]
    {
        let prepare = |arena| {
            crate::services::mir_output_for_source_with_arena(
                "clean.fab",
                source,
                Config::default().with_dev_locale_root(),
                arena,
            )
            .unwrap()
        };
        let legacy_text = prepare(false);
        let arena_text = prepare(true);
        let legacy = super::split_frontmatter(&legacy_text).unwrap();
        let arena = super::split_frontmatter(&arena_text).unwrap();
        let legacy = radix_mir::sexp::serde_codec::decode_document(legacy.mir_section().unwrap().content).unwrap();
        let arena = radix_mir::sexp::serde_codec::decode_self_contained(arena.mir_section().unwrap().content).unwrap();
        assert_eq!(&legacy, arena.program());
        assert!(radix_codegen_shared::reject_rational_route(&arena.validation().types, "plugin", false).is_ok());
    }
}
