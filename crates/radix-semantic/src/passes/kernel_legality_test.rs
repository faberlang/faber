#![cfg(feature = "private-tests")]
//! Coverage for check-time kernel legality (gpu-reset rule 12).
//!
//! Every rejection asserts the structured `issue` and its named args, never
//! rendered prose. Acceptance cases assert that the whole analysis is clean,
//! so a legal kernel is proven legal rather than merely un-flagged.

use super::kernel_legality::check;
use crate::test_support::{
    analyze_source_la, analyze_source_with_config, analyze_source_with_config_la, assert_accepts_la,
};
use crate::{PassConfig, SemanticError, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;
use radix_target::Target;

const HOST_TYPE: DiagnosticId = DiagnosticId::KernelHostType;

fn is_kernel_diagnostic(id: Option<DiagnosticId>) -> bool {
    matches!(
        id,
        Some(
            DiagnosticId::KernelOrphanedAnnotation
                | DiagnosticId::KernelAnnotationFieldValueSeparator
                | DiagnosticId::KernelAnnotationFieldsEnd
                | DiagnosticId::KernelAnnotationFieldsStart
                | DiagnosticId::KernelDoubleHead
                | DiagnosticId::KernelFragmentModeRetired
                | DiagnosticId::KernelLaneRemoved
                | DiagnosticId::KernelTierNotKernel
                | DiagnosticId::KernelAsync
                | DiagnosticId::KernelBlockExitCrossesBoundary
                | DiagnosticId::KernelExtentUnproven
                | DiagnosticId::KernelF64
                | DiagnosticId::KernelHostCall
                | DiagnosticId::KernelHostEffect
                | DiagnosticId::KernelHostType
                | DiagnosticId::KernelIntNotAllowed
                | DiagnosticId::KernelNumericWidthRequired
                | DiagnosticId::KernelLoopControlNotBuilt
                | DiagnosticId::KernelPackedTensorWriteUnsupported
                | DiagnosticId::KernelPrivateHostCall
                | DiagnosticId::KernelRangedPolicyNotBuilt
                | DiagnosticId::KernelRawLaneId
                | DiagnosticId::KernelRawLaneIdParam
                | DiagnosticId::KernelRecovery
                | DiagnosticId::KernelRegionAllocNotBuilt
                | DiagnosticId::KernelRegionDeviceReadNotBuilt
                | DiagnosticId::KernelRegionLaneLoopNotBuilt
                | DiagnosticId::KernelSaturatingFloatNotBuilt
                | DiagnosticId::KernelTrappingStore
                | DiagnosticId::KernelTypedErrorChannel
                | DiagnosticId::KernelUnboundedListSize
                | DiagnosticId::KernelUnboundedLoop
                | DiagnosticId::KernelWideIntermediate
                | DiagnosticId::KernelWorkgroup
                | DiagnosticId::KernelFragmentContext
                | DiagnosticId::KernelFragmentCycle
                | DiagnosticId::KernelFragmentEffect
                | DiagnosticId::KernelFragmentExpansion
                | DiagnosticId::KernelFragmentThrowCaller
                | DiagnosticId::KernelFragmentType
                | DiagnosticId::KernelLaneFragmentClash
                | DiagnosticId::KernelPolicyCallbackMissing
                | DiagnosticId::KernelFragmentEffectLowering
                | DiagnosticId::KernelLaneCollision
                | DiagnosticId::KernelLaneConflicting
                | DiagnosticId::KernelLaneInvalidIdentifier
                | DiagnosticId::KernelUntypedIntLiteral
        )
    )
}

fn kernel_errors(source: &str) -> Vec<SemanticError> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|err| err.is_error() && is_kernel_diagnostic(err.diagnostic_id))
        .cloned()
        .collect()
}

fn arg<'a>(err: &'a SemanticError, name: &str) -> Option<&'a str> {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

/// Find the kernel diagnostic for `id` whose args include every pair.
fn expect_kernel_error(source: &str, id: DiagnosticId, args: &[(&str, &str)]) -> SemanticError {
    let errors = kernel_errors(source);
    errors
        .iter()
        .find(|err| {
            err.diagnostic_id == Some(id)
                && args
                    .iter()
                    .all(|(name, value)| arg(err, name) == Some(*value))
        })
        .cloned()
        .unwrap_or_else(|| panic!("missing {id:?} {args:?} in {errors:?}"))
}

// ---------------------------------------------------------------------------
// Legal kernels
// ---------------------------------------------------------------------------

#[test]
fn recursion_is_legal_and_reported_as_a_fact() {
    let fixture = analyze_source_la(
        r"
@ nucleum
functio down(i32 n) → i32 {
    si n ≼ 0 {
        redde 0
    }
    secus {
        redde down(n - 1)
    }
}

@ nucleum
functio flat(i32 n) → i32 {
    redde n
}
",
    );
    assert!(
        fixture.is_ok(),
        "recursion must not be a legality error: {:?}",
        fixture.diagnostics
    );
    let hir = fixture.hir.as_ref().expect("hir");
    let report = check(
        hir,
        &fixture.resolver,
        &fixture.types,
        &fixture.interner,
        &fixture.tensor_edge_policies,
    );
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let names: Vec<&str> = hir
        .items
        .iter()
        .filter(|item| report.recursive_kernels.contains(&item.def_id))
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(fixture.interner.resolve(function.name)),
            _ => None,
        })
        .collect();
    assert_eq!(names, ["down"]);
}

// ---------------------------------------------------------------------------
// Host effects
// ---------------------------------------------------------------------------

#[test]
fn console_output_in_a_kernel_is_rejected() {
    let err = expect_kernel_error(
        r"
@ nucleum
@ publica
functio noisy(f32 x) → vacuum {
    nota x
}
",
        DiagnosticId::KernelHostEffect,
        &[("operation", "scribe")],
    );
    assert_eq!(err.kind, SemanticErrorKind::LoweringError);
}

#[test]
fn rewritten_console_output_in_a_kernel_is_rejected_as_the_scribe_host_effect() {
    // With the hidden console provider present, `nota` lowers to the rewritten
    // console sink rather than the output node; the kernel sees the same host
    // operation under the same name.
    let fixture = crate::test_support::analyze_source_with_console_la(
        r"
@ nucleum
@ publica
functio noisy(f32 x) → vacuum {
    nota x
}
",
    );
    let errors: Vec<SemanticError> = fixture
        .diagnostics
        .iter()
        .filter(|err| err.is_error() && is_kernel_diagnostic(err.diagnostic_id))
        .cloned()
        .collect();
    let err = errors
        .iter()
        .find(|err| {
            err.diagnostic_id == Some(DiagnosticId::KernelHostEffect)
                && arg(err, "operation") == Some("scribe")
                && arg(err, "reason") == Some("console")
        })
        .cloned()
        .unwrap_or_else(|| panic!("missing KernelHostEffect scribe in {errors:?}"));
    assert_eq!(err.kind, SemanticErrorKind::LoweringError);
    assert_eq!(
        errors
            .iter()
            .filter(|err| err.diagnostic_id == Some(DiagnosticId::KernelHostEffect))
            .count(),
        1,
        "{errors:?}"
    );

    let two_arg = crate::test_support::analyze_source_with_console_la(
        r"
@ nucleum
@ publica
functio noisy2(f32 x) → vacuum {
    nota x, x
}
",
    );
    let two_arg_errors: Vec<SemanticError> = two_arg
        .diagnostics
        .iter()
        .filter(|err| err.is_error() && is_kernel_diagnostic(err.diagnostic_id))
        .cloned()
        .collect();
    assert_eq!(
        two_arg_errors
            .iter()
            .filter(|err| {
                err.diagnostic_id == Some(DiagnosticId::KernelHostEffect)
                    && arg(err, "operation") == Some("scribe")
                    && arg(err, "reason") == Some("console")
            })
            .count(),
        1,
        "{two_arg_errors:?}"
    );
    assert_eq!(
        two_arg_errors
            .iter()
            .filter(|err| err.diagnostic_id == Some(DiagnosticId::KernelHostEffect))
            .count(),
        1,
        "{two_arg_errors:?}"
    );
}

#[test]
fn a_conversation_call_in_a_kernel_is_rejected() {
    expect_kernel_error(
        r"
@ ad '@demo/numeri:bis'
functio bis(signatus n) → signatus {
    redde n * 2
}

@ nucleum
@ publica
functio talk(signatus n) → vacuum {
    sit sermo s ← ad '@demo/numeri:bis' (n)
}
",
        DiagnosticId::KernelHostEffect,
        &[("operation", "ad")],
    );
}

// ---------------------------------------------------------------------------
// Async and generator postures
// ---------------------------------------------------------------------------

#[test]
fn an_async_kernel_is_rejected() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio later(f32 x) fiet → f32 {
    redde x
}
",
        DiagnosticId::KernelAsync,
        &[("construct", "async_function")],
    );
}

#[test]
fn a_generator_kernel_is_rejected() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio stream(f32 x) fiunt → f32 {
    cede x
}
",
        DiagnosticId::KernelAsync,
        &[("construct", "generator_function")],
    );
}

// ---------------------------------------------------------------------------
// Host-only types
// ---------------------------------------------------------------------------

#[test]
fn unbounded_collections_and_text_are_rejected_as_parameters() {
    for (ty, family) in [
        ("lista<f32>", "lista"),
        ("textus", "textus"),
        ("tabula<textus, f32>", "tabula"),
        ("copia<signatus>", "copia"),
    ] {
        let source =
            format!("@ nucleum\n@ publica\nfunctio k({ty} v) → vacuum {{\n    tacet\n}}\n");
        expect_kernel_error(
            &source,
            HOST_TYPE,
            &[("family", family), ("site", "parameter")],
        );
    }
}

#[test]
fn an_index_vector_parameter_not_feeding_gather_is_still_rejected() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio pick(tf32[8, 4] table, lista<u32> ids) → tf32[8, 4] {
    redde table
}
",
        HOST_TYPE,
        &[("family", "lista"), ("site", "parameter")],
    );
}

#[test]
fn shift_offset_literal_is_not_a_device_list() {
    let source = r"
@ nucleum
@ publica
functio k(tensor<f32, [0, 3]> src, varia tensor<f32, [0, 3]> dst) → vacuum {
    dst ⇇ src.disloco([1, -2]).limes<via clampa>()
}
";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn shift_offset_literal_does_not_hide_host_calls() {
    let source = r"
functio host() → i32 {
    scribe 1
    redde 1
}
@ nucleum
@ publica
functio k(tensor<f32, [3]> src, varia tensor<f32, [3]> dst) → vacuum {
    dst ⇇ src.disloco([host()]).limes<via clampa>()
}
";
    expect_kernel_error(
        source,
        DiagnosticId::KernelHostCall,
        &[("reason", "not_a_kernel")],
    );
    expect_kernel_error(
        source,
        HOST_TYPE,
        &[("family", "lista"), ("site", "expression")],
    );
}

#[test]
fn the_shifted_corpus_cases_have_no_kernel_type_error() {
    for corpus in [
        include_str!(
            "../../../../corpus/behavior/kernel-call-default/rank-two-shifted-coordinates/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/kernel-call-default/rank-two-shifted-axes/main.fab"
        ),
    ] {
        let source = corpus.split_once("+++ faber\n").expect("faber section").1;
        let source = source
            .split_once("+++ text stdout")
            .expect("stdout section")
            .0;
        let mut config = PassConfig::for_target(Target::HirFaber);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        );
        let result = analyze_source_with_config(source, config);
        assert!(result.success(), "{:?}", result.diagnostics);
    }
}

#[test]
fn handled_read_coordinate_literal_is_not_a_device_list() {
    let source = r"
@ nucleum
@ publica
functio k(tensor<f32, [2, 3]> src, varia tensor<f32, [2, 3]> out) → vacuum {
    itera ex src apud [i, j] filum lane sit v {
        out[[i, j]] ← src.accipe([i + 1, j + 1]) ⊥ 99.0
    }
}
";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn handled_read_coordinate_literal_does_not_hide_host_calls() {
    let source = r"
functio host() → i32 {
    scribe 1
    redde 1
}
@ nucleum
@ publica
functio k(tensor<f32, [2, 3]> src) → f32 {
    sit f32 d ← src.accipe([host(), 1]) ⊥ 0.0
    redde d
}
";
    expect_kernel_error(
        source,
        DiagnosticId::KernelHostCall,
        &[("reason", "not_a_kernel")],
    );
}

#[test]
fn set_coordinate_literal_is_not_a_device_list() {
    let source = r"
@ nucleum
@ publica
functio k(varia tensor<f32, [2, 3]> grid) → vacuum {
    itera ex grid apud [i, j] filum lane sit v {
        grid.ponde([i, j], 1.0)
    }
}
";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn reshape_shape_literal_is_not_a_device_list() {
    let source = r"
@ nucleum
@ publica
functio k(tf32[4] src) → tf32[2, 2] {
    redde src.reshape([2, 2])
}
";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn reshape_shape_literal_does_not_hide_host_calls() {
    let source = r"
functio host() → i32 {
    scribe 1
    redde 2
}
@ nucleum
@ publica
functio k(tf32[4] src) → tf32[2, 2] {
    redde src.reshape([host(), 2])
}
";
    expect_kernel_error(
        source,
        DiagnosticId::KernelHostCall,
        &[("reason", "not_a_kernel")],
    );
}

#[test]
fn expand_shape_literal_still_checks_the_list_value() {
    let source = r"
@ nucleum
@ publica
functio k(tf32[4] src) → tf32[2, 4] {
    redde src.expande([2, 4])
}
";
    expect_kernel_error(
        source,
        HOST_TYPE,
        &[("family", "lista"), ("site", "expression")],
    );
}

#[test]
fn a_lista_coordinate_binding_is_still_refused() {
    let source = r"
@ nucleum
@ publica
functio k(tensor<f32, [2, 3]> src, lista<i32> coords) → f32 {
    sit f32 d ← src.accipe(coords) ⊥ 0.0
    redde d
}
";
    expect_kernel_error(
        source,
        HOST_TYPE,
        &[("family", "lista"), ("site", "parameter")],
    );
}

#[test]
fn a_host_typed_local_is_rejected() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio k(f32 x) → f32 {
    sit lista<f32> xs ← [x, x]
    redde x
}
",
        HOST_TYPE,
        &[("family", "lista"), ("site", "local")],
    );
}

#[test]
fn a_host_typed_return_is_rejected() {
    expect_kernel_error(
        r#"
@ nucleum
@ publica
functio k() → textus {
    redde "x"
}
"#,
        HOST_TYPE,
        &[("family", "textus"), ("site", "return")],
    );
}

#[test]
fn a_record_with_an_illegal_member_is_rejected() {
    expect_kernel_error(
        r"
genus Label {
    varia textus name
}

@ nucleum
@ publica
functio k(Label l) → vacuum {
    tacet
}
",
        HOST_TYPE,
        &[("family", "textus"), ("site", "parameter")],
    );
}

#[test]
fn dynamic_value_types_are_rejected() {
    for (ty, family) in [("valor", "valor"), ("json", "json")] {
        let source =
            format!("@ nucleum\n@ publica\nfunctio k({ty} v) → vacuum {{\n    tacet\n}}\n");
        expect_kernel_error(
            &source,
            HOST_TYPE,
            &[("family", family), ("site", "parameter")],
        );
    }
}

#[test]
fn user_visible_atomics_are_rejected() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio k(atomic<i32> cell) → vacuum {
    tacet
}
",
        DiagnosticId::KernelWorkgroup,
        &[("construct", "atomic")],
    );
}

// ---------------------------------------------------------------------------
// Calls
// ---------------------------------------------------------------------------

#[test]
fn an_ordinary_device_legal_helper_is_admitted_when_helper_inference_is_enabled() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.infer_kernel_helpers = true;
    let fixture = analyze_source_with_config_la(
        r"
functio twice(f32 x) → f32 { redde x * 2.0 }

@ nucleum
@ publica
functio k(f32 x) → f32 { redde twice(x) }
",
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    assert!(
        fixture
            .kernel_eligibility
            .eligible_helpers()
            .iter()
            .any(|id| fixture.hir.as_ref().unwrap().items.iter().any(|item| {
                item.def_id == *id
                    && matches!(&item.kind, HirItemKind::Function(function)
                        if fixture.interner.resolve(function.name) == "twice")
            })),
        "ordinary helper must be proven eligible for the kernel call"
    );
}

#[test]
fn an_unrelated_host_effect_does_not_poison_a_verified_helper_chain() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.infer_kernel_helpers = true;
    let fixture = analyze_source_with_config_la(
        r"
functio noisy(f32 x) → f32 { nota x redde x }
functio twice(f32 x) → f32 { redde x * 2.0 }
functio wrapper(f32 x) → f32 { redde twice(x) }
functio host(f32 x) → f32 { redde noisy(x) }
@ nucleum
@ publica
functio k(f32 x) → f32 { redde wrapper(x) }
",
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let eligible = fixture.kernel_eligibility.eligible_helpers();
    for (name, expected) in [
        ("twice", true),
        ("wrapper", true),
        ("noisy", false),
        ("host", false),
    ] {
        let item = fixture
            .hir
            .as_ref()
            .unwrap()
            .items
            .iter()
            .find(|item| {
                matches!(&item.kind, HirItemKind::Function(function)
                if fixture.interner.resolve(function.name) == name)
            })
            .expect("function in HIR");
        assert_eq!(eligible.contains(&item.def_id), expected, "{name}");
    }
}

#[test]
fn a_helper_with_a_host_effect_remains_usable_on_the_host() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.infer_kernel_helpers = true;
    let fixture = analyze_source_with_config_la(
        r"
functio noisy(f32 x) → f32 {
    nota x
    redde x
}
functio host(f32 x) → f32 { redde noisy(x) }
",
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
}

#[test]
fn an_ordinary_helper_with_a_host_effect_is_not_admitted_as_device_code() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.infer_kernel_helpers = true;
    let fixture = analyze_source_with_config_la(
        r"
functio noisy(f32 x) → f32 {
    nota x
    redde x
}

@ nucleum
@ publica
functio k(f32 x) → f32 { redde noisy(x) }
",
        config,
    );
    let errors = kernel_errors_from(&fixture.diagnostics);
    assert!(
        errors.iter().any(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelHostCall)
                && arg(error, "callee") == Some("noisy")
                && arg(error, "reason") == Some("not_a_kernel")
        }),
        "host-effect helper must remain outside the device-call set: {errors:?}"
    );
    assert!(
        !fixture
            .kernel_eligibility
            .eligible_helpers()
            .iter()
            .any(|id| {
                fixture.hir.as_ref().unwrap().items.iter().any(|item| {
                    item.def_id == *id
                        && matches!(&item.kind, HirItemKind::Function(function)
                        if fixture.interner.resolve(function.name) == "noisy")
                })
            }),
        "host-effect helper must not be inferred as device-legal"
    );
}

fn kernel_errors_from(diagnostics: &[SemanticError]) -> Vec<SemanticError> {
    diagnostics
        .iter()
        .filter(|error| error.is_error() && is_kernel_diagnostic(error.diagnostic_id))
        .cloned()
        .collect()
}

#[test]
fn a_transitive_host_effect_is_rejected_only_at_the_device_call() {
    let config = |infer_kernel_helpers| {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.infer_kernel_helpers = infer_kernel_helpers;
        config
    };
    let helpers = r"
functio noisy(f32 x) → f32 { nota x redde x }
functio wrapper(f32 x) → f32 { redde noisy(x) }
";
    for infer_kernel_helpers in [false, true] {
        let host = analyze_source_with_config_la(
            &format!("{helpers}\nfunctio host(f32 x) → f32 {{ redde wrapper(x) }}"),
            config(infer_kernel_helpers),
        );
        assert!(host.success(), "{:?}", host.diagnostics);
        let device = analyze_source_with_config_la(
            &format!(
                "{helpers}\n@ nucleum\n@ publica\nfunctio k(f32 x) → f32 {{ redde wrapper(x) }}"
            ),
            config(infer_kernel_helpers),
        );
        let errors = kernel_errors_from(&device.diagnostics);
        assert!(
            errors.iter().any(|error| {
                crate::semantic_spec(error.kind).code == "SEM008"
                    && error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelHostCall)
                    && arg(error, "callee") == Some("wrapper")
                    && arg(error, "reason") == Some("not_a_kernel")
            }),
            "transitive host effect must refuse the device call: {errors:?}"
        );
    }
}

#[test]
fn a_call_to_an_ordinary_function_is_rejected_without_helper_proof() {
    expect_kernel_error(
        r"
functio host(f32 x) → f32 {
    redde x * 2.0
}

@ nucleum
@ publica
functio k(f32 x) → f32 {
    redde host(x)
}
",
        DiagnosticId::KernelHostCall,
        &[("callee", "host"), ("reason", "not_a_kernel")],
    );
}

#[test]
fn a_call_through_an_interface_value_is_rejected() {
    expect_kernel_error(
        r"
implendum Numerabile {
    functio valor() → f32
}

genus Unus implet Numerabile {
    functio valor() → f32 {
        redde 1.0
    }
}

@ nucleum
@ publica
functio k(Numerabile n) → f32 {
    redde n.valor()
}
",
        DiagnosticId::KernelHostCall,
        &[("callee", "pactum"), ("reason", "dynamic")],
    );
}

#[test]
fn a_private_kernel_cannot_be_called_from_host_code() {
    expect_kernel_error(
        r"
@ nucleum
functio helper(f32 x) → f32 {
    redde x + 1.0
}

functio host() → f32 {
    redde helper(1.0)
}
",
        DiagnosticId::KernelPrivateHostCall,
        &[("callee", "helper")],
    );
}

// ---------------------------------------------------------------------------
// Local recovery
// ---------------------------------------------------------------------------

#[test]
fn a_local_handler_in_a_kernel_is_rejected() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio k(f32 x) → f32 {
    fac {
        redde x
    } cape err {
        redde 0.0
    }
    redde x
}
",
        DiagnosticId::KernelRecovery,
        &[("construct", "cape")],
    );
}

#[test]
fn a_local_do_catch_is_still_a_recovery_next_to_a_call_default() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio k(tensor<f32, [8]> x, signatus n) → f32 {
    sit f32 d ← x.accipe([n]) ⊥ 0.0
    fac {
        redde d
    } cape err {
        redde 0.0
    }
    redde d
}
",
        DiagnosticId::KernelRecovery,
        &[("construct", "cape")],
    );
}

// ---------------------------------------------------------------------------
// Error channel (operator ruling 2026-10-08: `⇥ text` and nothing else)
// ---------------------------------------------------------------------------

#[test]
fn a_typed_error_channel_on_a_kernel_is_a_named_check_error() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio k(f32 x) → f32 ⇥ signatus {
    si x ≺ 0.0 {
        iace 1
    }
    redde x
}
",
        DiagnosticId::KernelTypedErrorChannel,
        &[("kernel", "k")],
    );
}

// ---------------------------------------------------------------------------
// Raw lane ids (gpu-reset rule 12.5)
// ---------------------------------------------------------------------------

const RAW_LANE_ID: DiagnosticId = DiagnosticId::KernelRawLaneId;

/// The local declaration that binds one builtin call with its natural type.
fn lane_id_local(builtin: radix_types::MirKernelBuiltin) -> String {
    let ty = if builtin.returns_vector() {
        "vector<u32, magnitudo 3>"
    } else {
        "u32"
    };
    format!("sit {ty} lane ← {}()", builtin.spelling())
}

#[test]
fn every_thread_id_builtin_is_rejected_in_a_kernel_body() {
    for builtin in radix_types::MirKernelBuiltin::ALL {
        let source = format!(
            "@ nucleum\n@ publica\nfunctio k(f32 x) → f32 {{\n    {}\n    redde x\n}}\n",
            lane_id_local(builtin)
        );
        expect_kernel_error(&source, RAW_LANE_ID, &[("builtin", builtin.spelling())]);
    }
}

#[test]
fn a_thread_id_builtin_is_rejected_inside_a_kernel_loop() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio k(tensor<u32, [8]> x, tensor<u32, [8]> out) → vacuum {
    itera ex x apud [i] sit v {
        out[global_invocation_x()] ← v
    }
}
",
        RAW_LANE_ID,
        &[("builtin", "global_invocation_x")],
    );
}

#[test]
fn no_user_code_accepts_a_thread_id_builtin() {
    for builtin in radix_types::MirKernelBuiltin::ALL {
        let local = lane_id_local(builtin);
        // Host code: the typechecker's device-only rule rejects it.
        let host = analyze_source_la(&format!(
            "functio host() → f32 {{\n    {local}\n    redde 1.0\n}}\n"
        ));
        assert!(
            host.diagnostics.iter().any(|err| err.is_error()
                && err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::GpuBuiltinDeviceFunctionRequired)),
            "{}: {:?}",
            builtin.spelling(),
            host.diagnostics
        );
        // Kernel bodies: check the semantic diagnostic and builtin identity.
        let source = format!(
            "@ nucleum\n@ publica\nfunctio k(f32 x) → f32 {{\n    {local}\n    redde x\n}}\n"
        );
        expect_kernel_error(&source, RAW_LANE_ID, &[("builtin", builtin.spelling())]);
    }
}

const RAW_LANE_ID_PARAM: DiagnosticId = DiagnosticId::KernelRawLaneIdParam;

fn lane_warnings(source: &str) -> Vec<SemanticError> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|err| {
            !err.is_error()
                && err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::WarnPositionalLaneParam032)
        })
        .cloned()
        .collect()
}

#[test]
fn a_kernel_parameter_named_after_every_thread_id_builtin_is_rejected() {
    for builtin in radix_types::MirKernelBuiltin::ALL {
        let ty = if builtin.returns_vector() {
            "vector<u32, magnitudo 3>"
        } else {
            "u32"
        };
        let source = format!(
            "@ nucleum\n@ publica\nfunctio k(tensor<u32, [4]> input, tensor<u32, [4]> output, {ty} {}) → vacuum {{\n}}\n",
            builtin.spelling()
        );
        let err = expect_kernel_error(
            &source,
            RAW_LANE_ID_PARAM,
            &[
                ("builtin", builtin.spelling()),
                ("parameter", builtin.spelling()),
            ],
        );
        assert_eq!(err.kind, SemanticErrorKind::LoweringError);
    }
}

#[test]
fn a_builtin_named_parameter_anywhere_in_the_list_is_rejected() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio k(tensor<u32, [4]> input, u32 workgroup_id_y, tensor<u32, [4]> output) → vacuum {
}
",
        RAW_LANE_ID_PARAM,
        &[
            ("builtin", "workgroup_id_y"),
            ("parameter", "workgroup_id_y"),
        ],
    );
}

#[test]
fn a_builtin_named_parameter_is_not_also_warned_as_positional() {
    let source = r"
@ nucleum
@ publica
functio k(tensor<u32, [4]> input, tensor<u32, [4]> output, u32 global_invocation_x) → vacuum {
}
";
    assert!(lane_warnings(source).is_empty());
}

#[test]
fn a_positional_trailing_u32_lane_parameter_of_any_name_warns() {
    for name in ["id", "i", "lane", "anything_at_all"] {
        let source = format!(
            "@ nucleum\n@ publica\nfunctio copy(tensor<u32, [4]> input, varia tensor<u32, [4]> output, u32 {name}) → vacuum {{\n    output[{name}] ← input[{name}]\n}}\n"
        );
        let warnings = lane_warnings(&source);
        assert_eq!(warnings.len(), 1, "{name}: {warnings:?}");
        assert_eq!(arg(&warnings[0], "parameter"), Some(name));
        assert_eq!(arg(&warnings[0], "kernel"), Some("copy"));
        assert_eq!(
            warnings[0].kind,
            SemanticErrorKind::Warning(crate::WarningKind::PositionalLaneParam)
        );
        // A warning never fails the analysis.
        assert!(analyze_source_la(&source).is_ok(), "{name}");
    }
}

#[test]
fn a_trailing_u32_that_is_not_a_lane_does_not_warn() {
    // A value-returning kernel takes its trailing `u32` as an ordinary input.
    let returning = r"
@ nucleum
@ publica
functio scale(tensor<u32, [4]> input, tensor<u32, [4]> other, u32 n) → u32 {
    redde n
}
";
    assert!(lane_warnings(returning).is_empty());
    // Two parameters cannot be `inputs.., output, index`.
    let short = r"
@ nucleum
@ publica
functio bump(tensor<u32, [4]> output, u32 n) → vacuum {
}
";
    assert!(lane_warnings(short).is_empty());
    // A non-`u32` trailing parameter is not a lane.
    let wide = r"
@ nucleum
@ publica
functio k(tensor<u32, [4]> input, tensor<u32, [4]> output, i32 n) → vacuum {
}
";
    assert!(lane_warnings(wide).is_empty());
}

#[test]
fn a_compiler_bound_lane_parameter_is_unaffected() {
    // The lane parameter is how the compiler itself binds a builtin input: no
    // user call is written, so the raw-lane-id rule has nothing to reject.
    let source = r"
@ nucleum
@ publica
functio copy(tensor<u32, [4]> input, varia tensor<u32, [4]> output, u32 i) → vacuum {
    output[i] ← input[i]
}
";
    assert!(
        kernel_errors(source).is_empty(),
        "{:?}",
        kernel_errors(source)
    );
    assert_accepts_la(source);
}

// ---------------------------------------------------------------------------
// Diagnostic identity
// ---------------------------------------------------------------------------

#[test]
fn kernel_diagnostics_carry_the_offending_span() {
    let source = "@ nucleum\n@ publica\nfunctio noisy(f32 x) → vacuum {\n    nota x\n}\n";
    let err = expect_kernel_error(
        source,
        DiagnosticId::KernelHostEffect,
        &[("operation", "scribe")],
    );
    let line_start = source.find("    nota x").expect("offending line");
    assert!(
        (err.span.start as usize) >= line_start
            && (err.span.start as usize) < line_start + "    nota x".len(),
        "span {:?} must point at the offending line",
        err.span
    );
}

// N7e D6, retired for trapping floats: a `trapping<float>` cell is legal in
// a kernel at every width — its device store faults on a non-finite value, so
// the device delivers the policy (KIR's own format gates still decide what a
// target can hold). `saturating<float>` keeps its temporary named refusal.

#[test]
fn policy_float_trapping_cell_is_legal_in_a_kernel_at_every_width() {
    for width in ["f16", "bf16", "f32", "f64"] {
        let source = format!(
            r"
@ nucleum
@ publica
functio k(exactus<{width}> x) → vacuum {{
    tacet
}}
"
        );
        assert!(
            kernel_errors(&source).is_empty(),
            "{width}: {:?}",
            kernel_errors(&source)
        );
        assert_accepts_la(&source);
    }
}

#[test]
fn policy_float_saturating_cell_in_a_kernel_names_the_temporary_issue() {
    for site in ["parameter", "return", "local"] {
        let source = match site {
            "parameter" => {
                r"
@ nucleum
@ publica
functio k(saturatus<f32> x) → vacuum {
    tacet
}
"
            }
            "return" => {
                r"
@ nucleum
@ publica
functio k() → saturatus<f32> {
    redde 1.0
}
"
            }
            _ => {
                r"
@ nucleum
@ publica
functio k(f32 x) → f32 {
    sit saturatus<f32> y ← 1.0
    redde x
}
"
            }
        };
        expect_kernel_error(
            source,
            DiagnosticId::KernelSaturatingFloatNotBuilt,
            &[("site", site)],
        );
    }
}

#[test]
fn written_int_in_kernel_is_refused() {
    for (site, source) in [
        (
            "parameter",
            r"
@ nucleum
@ publica
functio k(signatus x) → vacuum {
    tacet
}
",
        ),
        (
            "return",
            r"
@ nucleum
@ publica
functio k() → signatus {
    redde 1
}
",
        ),
        (
            "local",
            r"
@ nucleum
@ publica
functio k() → vacuum {
    sit signatus x ← 1
}
",
        ),
        (
            "expression",
            r"
@ nucleum
@ publica
functio k(i32 x) → bivalens {
    redde (x ↦ signatus) ≻ 0
}
",
        ),
    ] {
        let err = expect_kernel_error(source, DiagnosticId::KernelIntNotAllowed, &[("site", site)]);
        assert_eq!(err.kind, SemanticErrorKind::LoweringError);
    }
}

/// Extract the `+++ faber` block of a committed corpus case so a crate test
/// drives the same authored `la` body the corpus lane runs.
fn committed_la_body(case: &str) -> String {
    let body = case
        .split_once("+++ faber\n")
        .expect("corpus case carries a faber block")
        .1;
    body.split_once("\n+++ ")
        .map_or(body, |(source, _)| source)
        .to_owned()
}

/// The committed ad-serve `la` body analyzes clean at `Target::MirClif`: the
/// launched kernel's `requirit n ≻ 0` and the call arguments take the
/// parameter's sized `i32`, so no value reaches the kernel as unsized `int`
/// and no SEM008 lowering refusal is reported.
#[test]
fn committed_ad_serve_la_kernel_body_is_clean_at_mir_clif() {
    let source = committed_la_body(include_str!(
        "../../../../corpus/behavior/ad-serve/a-prelaunch-throw-in-a-launched-kernel-is-the-handlers-error/main.fab"
    ));
    let fixture = crate::test_support::analyze_source_for_target_la(&source, Target::MirClif);
    assert!(
        fixture.result.success(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

/// A kernel value genuinely written as unsized `numerus` still reports the
/// SEM008 lowering refusal at `Target::MirClif`.
#[test]
fn genuinely_unsized_int_kernel_still_reports_sem008_at_mir_clif() {
    let source = r"
@ nucleum
@ publica
functio k(signatus x) → vacuum {
    tacet
}
";
    let fixture = crate::test_support::analyze_source_for_target_la(source, Target::MirClif);
    let err = fixture
        .result
        .diagnostics
        .iter()
        .find(|err| err.is_error() && err.diagnostic_id == Some(DiagnosticId::KernelIntNotAllowed))
        .unwrap_or_else(|| panic!("diagnostics: {:?}", fixture.result.diagnostics));
    assert_eq!(err.kind, SemanticErrorKind::LoweringError);
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM008");
    assert_eq!(arg(err, "site"), Some("parameter"));
}

/// A kernel may carry its rotary position as a sized integer parameter.
///
/// The rope intrinsic's position slot is a numeric index, so an `i32`
/// parameter widens into it; the written unsized `int` is the only refusal
/// (see `written_int_in_kernel_is_refused`).
#[test]
fn sized_integer_kernel_parameter_feeds_a_rope_position() {
    let english_pack = || {
        let mut config = PassConfig::for_target(Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        );
        config
    };
    let source = r"const size D = 4

@ public
kernel rope<size T, size N, size R, size P>(i32 pos, tensor<f32, [T, N]> x, tensor<f32, [R, P, 3]> table) → tensor<f32, [T, N]> {
    return x.rope<size D>(pos, table)
}

fn runtime(signed value) → signed {
    return value
}

fn runtime_i32(i32 value) → i32 {
    return value
}

main {
    let size T ← runtime(2)
    let size N ← runtime(4)
    let size R ← runtime(2)
    let size P ← runtime(2)
    let list<f32> x_flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    let tensor<f32, [T, N]> x ← x_flat ↦ tensor<f32, [T, N]>
    let list<f32> t_flat ← [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    let tensor<f32, [R, P, 3]> table ← t_flat ↦ tensor<f32, [R, P, 3]>
    let tensor<f32, [T, N]> y ← rope<size T, size N, size R, size P>(runtime_i32(1), x, table)
    print y
}
";
    let half = source.replace("x.rope<size D>", "x.rope<size D, via half>");
    for rope in [source, half.as_str()] {
        let result = crate::test_support::analyze_source_with_config(rope, english_pack());
        assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    }
}

#[test]
fn ranged_integer_policies_are_admitted_in_kernels() {
    assert_accepts_la(
        r"
@ nucleum
@ publica
functio clamp_lane(saturatus<u32, 0‥8> x) → saturatus<u32, 0‥8> {
    sit saturatus<u32, 0‥8> y ← x + 1
    redde y
}

@ nucleum
@ publica
functio wrap_and_trap(modulus<u8, 1…5> w, exactus<i32, -2‥4> t) → exactus<i32, -2‥4> {
    redde t
}

@ nucleum
@ publica
functio witness_lane<magnitudo A>(exactus<i32, 0‥A> row) → exactus<i32, 0‥A> {
    redde row
}
",
    );
}

#[test]
fn ranged_float_kernel_parameters_are_refused_until_the_policy_is_built() {
    let err = expect_kernel_error(
        r"
@ nucleum
@ publica
functio clamp_unit(exactus<f32, 0.0…1.0> x) → f32 {
    redde 0.0
}
",
        DiagnosticId::KernelRangedPolicyNotBuilt,
        &[("site", "parameter")],
    );
    assert_eq!(err.kind, SemanticErrorKind::LoweringError);
}

#[test]
fn module_const_bounded_list_and_tensor_admitted_and_unbounded_list_refused() {
    assert_accepts_la(
        r"
fixum lista<f32, magnitudo 4> LUT = [0.0, 0.5, 1.0, 1.5]
fixum tensor<f32, [4]> TLUT = [0.0, 0.5, 1.0, 1.5] ↦ tensor<f32, [4]>

@ nucleum
@ publica
functio lookup(u32 idx) → f32 {
    redde LUT[idx] + TLUT[idx]
}
",
    );

    expect_kernel_error(
        r"
fixum lista<f32> UNBOUNDED = [0.0, 1.0]

@ nucleum
@ publica
functio bad(u32 idx) → f32 {
    redde UNBOUNDED[idx]
}
",
        HOST_TYPE,
        &[("family", "lista")],
    );
}

#[test]
fn unbounded_loop_is_refused_in_kernels() {
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio bad(in tensor<f32, [4]> out) → vacuum {
    itera ∞ sit i {
        si i ≽ 4 ergo rumpe
    }
}
",
        DiagnosticId::KernelUnboundedLoop,
        &[],
    );
    expect_kernel_error(
        r"
@ nucleum
@ publica
functio bad_range(in tensor<f32, [4]> out) → vacuum {
    itera ab 0 ‥ ∞ sit i {
        si i ≽ 4 ergo rumpe
    }
}
",
        DiagnosticId::KernelUnboundedLoop,
        &[],
    );
}

#[test]
fn kernel_param_int_host_only_families() {
    // Bare and symbolic-width families have fixed-width host defaults and
    // never allocate: the refusal names the missing concrete width, not the
    // host heap (`inf` keeps `HOST_TYPE`, see `inf_type_test.rs`).
    for (ty, family, width) in [
        ("signatus", "signed", "i64"),
        ("insignatus", "unsigned", "u64"),
        ("decimalis", "decimal", "d64"),
    ] {
        let parameter = format!("@ nucleum\nfunctio k({ty} v) {{ tacet }}");
        let err = expect_kernel_error(
            &parameter,
            DiagnosticId::KernelNumericWidthRequired,
            &[("family", family), ("width", width), ("site", "parameter")],
        );
        assert_eq!(crate::semantic_spec(err.kind).code, "SEM008");
        assert!(
            !kernel_errors(&parameter)
                .iter()
                .any(|d| d.diagnostic_id == Some(HOST_TYPE)),
            "{ty} must not claim the host heap"
        );
        let local = format!("@ nucleum\nfunctio k({ty} x) {{ sit {ty} v ← x }}");
        expect_kernel_error(
            &local,
            DiagnosticId::KernelNumericWidthRequired,
            &[("family", family), ("width", width), ("site", "local")],
        );
    }
    for (ty, family, width) in [
        ("signatus[W]", "signed", "i64"),
        ("insignatus[W]", "unsigned", "u64"),
    ] {
        let source = format!("@ nucleum\nfunctio k<magnitudo W>({ty} v) {{ tacet }}");
        expect_kernel_error(
            &source,
            DiagnosticId::KernelNumericWidthRequired,
            &[("family", family), ("width", width), ("site", "parameter")],
        );
    }
    assert_accepts_la("@ nucleum\nfunctio k(signatus[32] v) → signatus[32] { redde v }");
    assert_accepts_la("@ nucleum\nfunctio k(insignatus[32] v) → insignatus[32] { redde v }");
}

#[test]
fn kernel_param_int_bare_generic_witnesses_are_refused() {
    for (head, id) in [
        ("signatus", DiagnosticId::SignedParamTypeArgNotSigned),
        ("insignatus", DiagnosticId::UnsignedParamTypeArgNotUnsigned),
    ] {
        let source = format!(
            "functio id<{head} I>(I v) → I {{ redde v }}\nincipit {{ sit {head} x ← 1\n nota id<{head}>(x) }}"
        );
        let result = analyze_source_la(&source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| crate::semantic_spec(d.kind).code == "SEM011"
                    && d.diagnostic_id == Some(id)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn checked_list_windows_in_kernels_follow_recovery_rule() {
    for call in ["prima(1)", "omissa(1)", "ultima(1)", "sectio(0, 1)"] {
        let body = format!("sit lista<f32, magnitudo 4> xs ← [x, x]\n    redde xs.{call}[0]");
        let source =
            format!("@ nucleum\n@ publica\nfunctio k(f32 x) → f32 ⇥ textus {{\n    {body}\n}}\n");
        let fixture = analyze_source_la(&source);
        assert!(fixture.is_ok(), "{call}: {:?}", fixture.diagnostics);

        let unhandled = source.replace(" ⇥ textus", "");
        let fixture = analyze_source_la(&unhandled);
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
            "{call}: {:?}",
            fixture.diagnostics
        );

        let recovered = format!(
            "@ nucleum\n@ publica\nfunctio k(f32 x) → f32 ⇥ textus {{\n    fac {{\n        {body}\n    }} cape err {{\n        redde x\n    }}\n    redde x\n}}\n"
        );
        expect_kernel_error(
            &recovered,
            DiagnosticId::KernelRecovery,
            &[("construct", "cape")],
        );
    }
}

#[test]
fn never_is_not_a_kernel_scalar_parameter() {
    expect_kernel_error(
        "@ nucleum\nfunctio k(numquam x) → u32 { redde 1 }\n",
        HOST_TYPE,
        &[("family", "numquam"), ("site", "parameter")],
    );
}

#[test]
fn never_alias_is_not_a_kernel_scalar_parameter() {
    expect_kernel_error(
        "typus Inane = numquam\n@ nucleum\nfunctio k(Inane x) → u32 { redde 1 }\n",
        HOST_TYPE,
        &[("family", "numquam"), ("site", "parameter")],
    );
}

#[test]
fn never_kernel_return_is_not_a_scalar_slot() {
    assert_accepts_la("@ nucleum\nfunctio k() → numquam { mori \"stop\" }\n");
}

#[test]
fn never_is_not_a_kernel_scalar_local() {
    expect_kernel_error(
        "@ nucleum\nfunctio k(u32 x) → u32 { sit numquam y\n redde x }\n",
        HOST_TYPE,
        &[("family", "numquam"), ("site", "local")],
    );
}
