//! ST2-2.10a: [`compile_analyzed`] is a behavior-preserving extraction of
//! [`compile`]'s analysis-to-output tail. A trivial source compiled whole and
//! the same source analyzed separately, then handed to the seam, must agree
//! on output.

use super::{AnalyzeRequest, Config, ModuleCompileRequest, Session, analyze_source, compile, compile_analyzed};

#[cfg(feature = "hir-rust")]
#[test]
fn compile_analyzed_matches_compile() {
    // One source without an entry block (backend generation) and one with
    // `incipit` (the CLI-program handoff). The session pins the Latin pack
    // explicitly so the sources' reading never depends on the process-wide
    // default-code-locale switch other tests in this suite flip.
    for source in ["functio septem() → numerus { redde 7 }", "incipit { nota 1 }"] {
        let session = Session::new(Config::default().with_latin_locale());
        let name = "seam.fab";

        let whole = compile(&session, name, source, ModuleCompileRequest::default());
        let Some(whole_output) = whole.output else {
            panic!("compile produced no output for trivial source: {:?}", whole.diagnostics);
        };

        let analyzed = analyze_source(&session, name, source, AnalyzeRequest::default())
            .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"));
        let via_seam = compile_analyzed(&session, name, source, analyzed);
        let Some(seam_output) = via_seam.output else {
            panic!("compile_analyzed produced no output: {:?}", via_seam.diagnostics);
        };

        assert_eq!(
            crate::services::output_code(seam_output),
            crate::services::output_code(whole_output)
        );
    }
}

#[cfg(all(feature = "mir-wgsl", feature = "hir-fhir"))]
#[test]
fn fhir_round_trip_rebuilds_wgsl_source_stage_facts() {
    use crate::codegen::Target;

    // Standalone shader-contract facts: FHIR intentionally omits the derived
    // facts table, so the loaded unit must recollect it from the reconstructed
    // HIR. The rebuilt table must equal the one collected from source analysis,
    // and the compile results must agree, so target-bound stage emission sees
    // the same facts whether the unit came from source or an artifact.
    const SOURCE: &str = r#"+++ toml
origin = "crates/radix-module/src/driver/compile_analyzed_test.rs::fhir_round_trip_rebuilds_wgsl_source_stage_facts"
locale = "la"

+++ faber
@ shader_contract "vertex_layout"
functio vertex_layout_matches(
numerus geo, numerus index, textus source_name,
numerus location, numerus format_code, numerus offset_bytes,
numerus stride_bytes, numerus step_mode_code, numerus role_code
) → bivalens {
redde verum
}

@ shader_contract "bound_resource_binding"
functio bound_resource_binding_matches(
numerus group, numerus binding, textus source_name
) → bivalens {
redde verum
}

incipit {
adfirma vertex_layout_matches(0, 0, "position", 0, 3, 0, 12, 1, 1) mori "position layout"
adfirma bound_resource_binding_matches(0, 1, "transform") mori "transform buffer"
}
"#;
    let session = Session::new(
        Config::default()
            .with_target(Target::MirWgsl)
            .with_dev_locale_root(),
    );
    let analysis = analyze_source(&session, "stage-annotation.fab", SOURCE, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("source analysis failed: {diagnostics:?}"));
    let artifact = crate::hir::serialize::from_analyzed(&analysis, "stage-annotation", "stage-annotation.fab");
    let bytes = postcard::to_allocvec(&artifact).expect("serialize FHIR artifact");
    let loaded = crate::hir::artifact::load_fhir(&bytes).expect("load FHIR artifact");

    let mut rebuild_diagnostics = Vec::new();
    let rebuilt = super::rebuild_graphics_source_facts(&loaded, "loaded FHIR artifact", &mut rebuild_diagnostics);
    assert!(
        rebuild_diagnostics.is_empty(),
        "unexpected rebuild diagnostics: {rebuild_diagnostics:?}"
    );
    assert_eq!(
        rebuilt.shader_vertex_attributes,
        analysis.graphics_source.shader_vertex_attributes
    );
    assert_eq!(rebuilt.shader_varyings, analysis.graphics_source.shader_varyings);
    assert_eq!(
        rebuilt.shader_fragment_outputs,
        analysis.graphics_source.shader_fragment_outputs
    );
    assert_eq!(rebuilt.shader_pipeline_states, analysis.graphics_source.shader_pipeline_states);
    assert_eq!(
        rebuilt.shader_resource_bindings,
        analysis.graphics_source.shader_resource_bindings
    );
    assert_eq!(
        rebuilt.bound_resource_bindings,
        analysis.graphics_source.bound_resource_bindings
    );
    assert_eq!(
        rebuilt.bound_resource_bindings.len(),
        1,
        "the source declares one bound binding"
    );
    assert_eq!(rebuilt.shader_vertex_attributes.len(), 1, "the source declares one layout row");

    let direct = compile_analyzed(&session, "stage-annotation.fab", SOURCE, analysis);
    let from_artifact = compile_analyzed(&session, "stage-annotation.fab", "", loaded);
    assert!(
        direct.output.is_none(),
        "a source with no stage entry compiles to no WGSL output"
    );
    let diagnostic_keys = |result: &super::CompileResult| {
        result
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.is_error())
            .map(|diagnostic| (diagnostic.code, diagnostic.issue().map(str::to_owned)))
            .collect::<Vec<_>>()
    };
    assert_eq!(diagnostic_keys(&from_artifact), diagnostic_keys(&direct));
}

#[cfg(feature = "mir-sexp")]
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
    print value
    return value
}

@ kernel
@ public
fn transform(f32 value) → f32 {
    return noisy(value)
}
"#;

/// The MIR target whose text emission still runs the device-mode policy. The
/// Metal text lane is retired (a Metal launch goes only through KIR), so its
/// policy is proved through the s-expression target's ordinary lowering.
#[cfg(feature = "mir-sexp")]
fn device_mode_emit_targets() -> Vec<crate::codegen::Target> {
    vec![crate::codegen::Target::MirSexp]
}

#[cfg(feature = "mir-sexp")]
fn assert_device_mode_host_call_rejected(result: &super::CompileResult) {
    assert!(result.output.is_none(), "a required-device refusal must precede output");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| { diagnostic.code == Some("SEM008") && diagnostic.issue() == Some("nucleum_host_call") }),
        "{:?}",
        result.diagnostics
    );
}

#[cfg(feature = "mir-sexp")]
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

#[cfg(all(feature = "hir-fhir", feature = "mir-sexp"))]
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
    let bytes = radix_hir_fhir::encode(&artifact).expect("encode eligible HIR");
    for target in device_mode_emit_targets() {
        for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
            let loaded = crate::hir::artifact::load_fhir(&bytes).expect("load eligible HIR");
            let consumer = Session::new(Config::default().with_target(target).with_device_mode(mode));
            let result = compile_analyzed(&consumer, "device-mode.fab", DEVICE_HELPER_SOURCE, loaded);
            assert!(result.success(), "{target:?} {mode:?}: {:?}", result.diagnostics);
            assert!(result.output.is_some(), "{target:?} {mode:?}");
        }
    }
}

#[cfg(feature = "mir-sexp")]
#[test]
fn device_mode_compile_analyzed_inspection_honors_config_policy() {
    use super::DeviceMode;
    for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
        let config = Config::default()
            .with_target(crate::codegen::Target::MirSexp)
            .with_device_mode(mode);
        let output =
            crate::services::mir_output_for_source_with_config("device-mode.fab", DEVICE_HELPER_SOURCE, config);
        assert!(output.is_ok(), "{mode:?}: {output:?}");
    }
    let refused = crate::services::mir_output_for_source_with_config(
        "device-mode.fab",
        DEVICE_ILLEGAL_HELPER_SOURCE,
        Config::default().with_target(crate::codegen::Target::MirSexp),
    );
    assert!(refused.is_err(), "illegal helper must stay refused in default mode");
}
