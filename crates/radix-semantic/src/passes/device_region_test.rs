//! Coverage for the checked device region (`do device { … } catch e { … }`,
//! la `fac machina`): the legality rows, the host-control rulings, and the
//! imported `@ nucleum` contract reader.
//!
//! Region fixtures use the English surface so they read like the corpus.
//! Every rejection asserts the structured `issue`, never rendered prose.

use std::collections::BTreeMap;

use crate::PassConfig;
use crate::file_interface::{
    DeviceSourceBodies, FileExport, FileExportKind, FileInterface, InterfaceBodyChannel,
    InterfaceCallable, InterfaceDeviceContract, InterfaceDeviceRole, InterfaceDeviceVisibility,
    InterfaceEligibilityContract, InterfaceEligibilityProof, InterfaceParam, InterfaceTypeSnapshot,
};
use crate::locale::LocalePack;
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::{self, AnalyzedFixture, analyze_source_with_config};
use crate::{Primitive, SemanticError};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

/// Kernels a region may call, plus the host helper it may not.
const PREAMBLE: &str = r"
@ kernel
@ public
fn bump<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> t, i32 step) → void {
    for from dom at [i] thread lane let v {
        t[[i]] ← v + (step ↦ f32)
    }
}

fn host_helper(signed x) → signed {
    return x + 1
}
";

fn en_config() -> PassConfig {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    config
}

/// A `main` whose body is `body`, with `t` and `z` tensors in scope.
fn region_program(body: &str) -> String {
    format!(
        "{PREAMBLE}\nmain {{\n    let size N ← 4\n    mut tensor<f32, [N]> t ← tf32[N] {{}}\n    \
         let tensor<f32, [N]> z ← tf32[N] {{}}\n{body}\n}}\n"
    )
}

fn analyze(source: &str) -> AnalyzedFixture {
    analyze_source_with_config(source, en_config())
}

fn analyze_for_target(source: &str, target: Target) -> AnalyzedFixture {
    let mut config = en_config();
    config.target = target;
    analyze_source_with_config(source, config)
}

fn diagnostic_ids(unit: &AnalyzedFixture) -> Vec<DiagnosticId> {
    unit.diagnostics
        .iter()
        .filter(|err| err.is_error())
        .filter_map(|err| err.diagnostic_id)
        .collect()
}

fn arg<'a>(err: &'a SemanticError, name: &str) -> Option<&'a str> {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn assert_region_rejects(body: &str, expected: DiagnosticId) {
    let unit = analyze(&region_program(body));
    assert!(
        diagnostic_ids(&unit).contains(&expected),
        "expected {expected:?}, got: {:?}",
        unit.diagnostics
    );
}

// ---------------------------------------------------------------------------
// Accepted regions
// ---------------------------------------------------------------------------

#[test]
fn floor_then_float_conversion_is_legal_inside_kernel() {
    let source = r"
@ public
kernel floor_glyph<size N>(tensor<f32, [N]> qs, mut tensor<f32, [N]> out) → void {
    for from qs at [i] thread lane let q {
        let f32 w ← ⌊q⌋ ↦ f32
        out[[i]] ← w
    }
}

@ public
kernel round_glyphs<size N>(tensor<f32, [N]> qs, mut tensor<f32, [N]> out) → void {
    for from qs at [i] thread lane let q {
        let f32 w ← (⌈q⌉ ↦ f32) + (⌊q⌉ ↦ f32)
        out[[i]] ← w
    }
}
";
    let unit = analyze_for_target(source, Target::MirStepper);
    assert!(
        unit.is_ok(),
        "rounding glyphs ↦ f32 should not produce SEM008 or other errors: {:?}",
        unit.diagnostics
    );
}

#[test]
fn floor_method_is_admitted_inside_kernel() {
    // Per prior work, Fractus rounding methods (e.g. `.floor()`) are infallible
    // twins of the rounding glyphs (`⌊x⌋`), so `q.floor()` is legal inside `@ kernel`.
    let source = r"
@ public
kernel floor_method<size N>(tensor<f32, [N]> qs, mut tensor<f32, [N]> out) → void {
    for from qs at [i] thread lane let q {
        let f32 w ← q.floor() ↦ f32
        out[[i]] ← w
    }
}
";
    let unit = analyze_for_target(source, Target::MirStepper);
    let errors: Vec<_> = unit
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert!(
        errors.is_empty(),
        "expected q.floor() inside @ kernel to succeed, got: {errors:?}"
    );
}

#[test]
fn a_do_device_inside_guarded_iteration_keeps_host_control() {
    // The iteration guard is host control and sits outside the region, so a
    // device read in it is not a region refusal.
    let unit = analyze(&region_program(
        "    mut bool first ← true\n    for ∞ while first or t[[0]] ≺ 3.0 {\n        first ← false\n        do device {\n            bump(z, mut t, 1)\n        }\n    }",
    ));
    assert!(
        unit.is_ok(),
        "host-controlled iteration must analyze: {:?}",
        unit.diagnostics
    );
    assert!(
        !diagnostic_ids(&unit).contains(&DiagnosticId::KernelRegionDeviceReadNotBuilt),
        "the guard condition is host control, got: {:?}",
        unit.diagnostics
    );
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

#[test]
fn a_nested_region_is_refused() {
    assert_region_rejects(
        "    do device {\n        do device {\n            bump(z, mut t, 1)\n        }\n    }",
        DiagnosticId::DoDeviceNested,
    );
}

#[test]
fn a_handler_inside_a_region_is_refused() {
    assert_region_rejects(
        "    do device {\n        do {\n            bump(z, mut t, 1)\n        } catch e {\n            print \"x\"\n        }\n    }",
        DiagnosticId::KernelRecovery,
    );
}

#[test]
fn break_crossing_out_of_a_region_is_refused() {
    assert_region_rejects(
        "    for range 0‥3 let j {\n        do device {\n            bump(z, mut t, 1)\n            if j ≡ 1 then break\n        }\n    }",
        DiagnosticId::KernelBlockExitCrossesBoundary,
    );
}

#[test]
fn return_out_of_a_region_is_refused() {
    let unit = analyze(&format!(
        "{PREAMBLE}\nfn run() → signed {{\n    let size N ← 4\n    mut tensor<f32, [N]> t ← tf32[N] {{}}\n    \
         let tensor<f32, [N]> z ← tf32[N] {{}}\n    do device {{\n        bump(z, mut t, 1)\n        return 1\n    }}\n    return 0\n}}\n"
    ));
    assert!(
        diagnostic_ids(&unit).contains(&DiagnosticId::KernelBlockExitCrossesBoundary),
        "got: {:?}",
        unit.diagnostics
    );
}

#[test]
fn a_direct_lane_loop_is_refused() {
    assert_region_rejects(
        "    do device {\n        for from z at [i] thread lane let v {\n            t[[i]] ← v\n        }\n    }",
        DiagnosticId::KernelRegionLaneLoopNotBuilt,
    );
}

/// A carried reduction directly in a device region is refused because the V0
/// region model does not synthesize its kernel expansion; kernel-body folds lower.
#[test]
fn a_carried_reduction_is_refused_by_name_in_a_region() {
    let unit = analyze(&region_program(
        "    do device {\n        let signed total ← reduce from [1, 2, 3] carry 0 as acc let v {\n            return acc + v\n        }\n    }",
    ));
    let diagnostic = unit.diagnostics.iter().find(|err| {
        err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelRegionLaneLoopNotBuilt)
            && arg(err, "construct") == Some("reducta")
    });
    assert!(
        diagnostic.is_some(),
        "a carried reduction in a region must be refused as `reducta`: {:?}",
        unit.diagnostics
    );
}

#[test]
fn a_tensor_allocation_is_refused() {
    assert_region_rejects(
        "    do device {\n        let tensor<f32, [N]> w ← tf32[N] {}\n        bump(w, mut t, 1)\n    }",
        DiagnosticId::KernelRegionAllocNotBuilt,
    );
}

#[test]
fn a_condition_on_a_device_read_is_refused() {
    assert_region_rejects(
        "    do device {\n        bump(z, mut t, 1)\n        if t[[0]] ≻ 0.5 then bump(z, mut t, 2)\n    }",
        DiagnosticId::KernelRegionDeviceReadNotBuilt,
    );
}

#[test]
fn a_data_dependent_guarded_iteration_is_target_specific() {
    let source = region_program(
        "    do device {\n        bump(z, mut t, 1)\n        for exclusive 100 let step while t[[0]] ≺ 1.0 {\n            bump(z, mut t, 1)\n        }\n    }",
    );
    let cpu = analyze_for_target(&source, Target::MirStepper);
    assert!(cpu.is_ok(), "CPU-device diagnostics: {:?}", cpu.diagnostics);

    let gpu = analyze_for_target(&source, Target::MirMetal);
    assert!(
        diagnostic_ids(&gpu).contains(&DiagnosticId::KernelLoopControlNotBuilt),
        "expected target-specific loop-control refusal, got: {:?}",
        gpu.diagnostics
    );
    assert!(
        !diagnostic_ids(&gpu).contains(&DiagnosticId::KernelRegionDeviceReadNotBuilt),
        "loop control must not use the generic device-read refusal: {:?}",
        gpu.diagnostics
    );
}

#[test]
fn other_device_reads_remain_refused_by_name_on_cpu() {
    let preamble = r#"
@ kernel
@ public
fn write_scalar(mut signed value) → void {
    value ← 1
}
"#;
    let cases = [
        (
            "condition",
            "write_scalar(mut state)\n        if state ≺ 2 then state ← 2",
        ),
        (
            "bound",
            "write_scalar(mut state)\n        for range 0‥state let i { }",
        ),
        (
            "scalar_store",
            "write_scalar(mut state)\n        state ← state",
        ),
        (
            "kernel_argument",
            "write_scalar(mut state)\n        write_scalar(mut state)",
        ),
    ];

    for (construct, body) in cases {
        let source = format!(
            "{preamble}\nmain {{\n    mut signed state ← 0\n    do device {{\n        {body}\n    }}\n}}\n"
        );
        let unit = analyze_for_target(&source, Target::MirStepper);
        let diagnostic = unit.diagnostics.iter().find(|err| {
            err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::KernelRegionDeviceReadNotBuilt)
                && arg(err, "construct") == Some(construct)
        });
        assert!(
            diagnostic.is_some(),
            "CPU target should retain the {construct} refusal: {:?}",
            unit.diagnostics
        );
    }
}

#[test]
fn a_while_condition_tainted_through_loop_carried_stores_is_refused() {
    let unit = analyze(
        r#"
@ kernel
@ public
fn write_scalar(mut signed value) → void {
    value ← 1
}
main {
    mut signed state ← 0
    mut signed middle ← 0
    mut signed latest ← 0
    do device {
        for ∞ while state ≺ 1 {
            state ← middle
            middle ← latest
            write_scalar(mut latest)
        }
    }
}
"#,
    );
    let err = unit
        .diagnostics
        .iter()
        .find(|err| {
            err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelLoopControlNotBuilt)
                && arg(err, "construct") == Some("condition")
        })
        .unwrap_or_else(|| {
            panic!(
                "missing target-specific device-dependent while condition in {:?}",
                unit.diagnostics
            )
        });
    assert_eq!(arg(err, "construct"), Some("condition"));
}

#[test]
fn a_device_read_as_a_kernel_scalar_argument_is_refused() {
    assert_region_rejects(
        "    do device {\n        bump(z, mut t, (⌊t[[0]]⌋ ↦ i32))\n    }",
        DiagnosticId::KernelRegionDeviceReadNotBuilt,
    );
}

#[test]
fn a_host_effect_in_a_region_is_refused() {
    assert_region_rejects(
        "    do device {\n        print \"x\"\n        bump(z, mut t, 1)\n    }",
        DiagnosticId::KernelHostEffect,
    );
}

#[test]
fn a_host_function_call_in_a_region_is_refused() {
    assert_region_rejects(
        "    do device {\n        let signed q ← host_helper(3)\n        bump(z, mut t, 1)\n    }",
        DiagnosticId::KernelHostCall,
    );
}

// ---------------------------------------------------------------------------
// Ordinary `fac omnia` is unchanged
// ---------------------------------------------------------------------------

#[test]
fn an_all_block_is_not_a_region() {
    // `do all` is the host-resident deferral and carries no device legality.
    let unit = analyze(&region_program(
        "    do all {\n        let signed q ← host_helper(3)\n        bump(z, mut t, 1)\n    }\n    catch e {\n        print \"x\"\n    }",
    ));
    assert!(
        !diagnostic_ids(&unit).contains(&DiagnosticId::KernelHostCall),
        "`do all` must not be checked as a device region, got: {:?}",
        unit.diagnostics
    );
}

// ---------------------------------------------------------------------------
// Imported `@ nucleum` contract (the resolver reader)
// ---------------------------------------------------------------------------

fn scalar_param() -> InterfaceParam {
    InterfaceParam {
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        mode: crate::SemanticParamMode::Owned,
        optional: false,
        sponte: false,
        axis: false,
        has_default: false,
    }
}

fn callable(device: Option<InterfaceDeviceContract>) -> InterfaceCallable {
    InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params: vec![scalar_param()],
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

fn kernel_contract() -> InterfaceDeviceContract {
    InterfaceDeviceContract {
        role: InterfaceDeviceRole::Kernel,
        visibility: InterfaceDeviceVisibility::Public,
        body: InterfaceBodyChannel::Source,
    }
}

fn analyze_imported(body: &str) -> AnalyzedFixture {
    analyze_imported_with_clause("importa ex \"./lib\" lib", body)
}

fn analyze_imported_with_clause(clause: &str, body: &str) -> AnalyzedFixture {
    let source = format!("{clause}\n\nincipit {{\n{body}\n}}\n");
    analyze_imported_source(&source)
}

fn analyze_imported_source(source: &str) -> AnalyzedFixture {
    analyze_imported_source_with_channel(source, Some(InterfaceBodyChannel::Source))
}

fn analyze_imported_source_with_channel(
    source: &str,
    channel: Option<InterfaceBodyChannel>,
) -> AnalyzedFixture {
    let mut interface =
        FileInterface::new().with_identity(crate::file_interface::InterfaceLibraryIdentity {
            provider: "fixture".to_owned(),
            package: None,
            module_path: vec!["lib".to_owned()],
        });
    interface.insert(FileExport {
        name: "kern".to_owned(),
        kind: FileExportKind::Function({
            let mut sig = callable(Some(kernel_contract()));
            sig.params[0].ty =
                InterfaceTypeSnapshot::SizedNumeric(Primitive::Int, crate::NumericWidth::I32);
            if let Some(channel) = &channel {
                sig.device.as_mut().unwrap().body = channel.clone();
            }
            sig
        }),
    });
    interface.insert(FileExport {
        name: "plain".to_owned(),
        kind: FileExportKind::Function(callable(None)),
    });
    let mut proven = callable(None);
    proven.params[0].ty =
        InterfaceTypeSnapshot::SizedNumeric(Primitive::Int, crate::NumericWidth::I32);
    proven.is_pure = true;
    proven.is_static = true;
    proven.eligibility = Some(InterfaceEligibilityContract {
        proof: InterfaceEligibilityProof::PureStaticV1,
        body: InterfaceBodyChannel::Source,
    });
    interface.insert(FileExport {
        name: "proven".to_owned(),
        kind: FileExportKind::Function(proven),
    });
    interface.insert(FileExport {
        name: "hidden".to_owned(),
        kind: FileExportKind::Function(callable(Some(InterfaceDeviceContract {
            visibility: InterfaceDeviceVisibility::Private,
            ..kernel_contract()
        }))),
    });
    for (name, visibility) in [
        ("public_result", InterfaceDeviceVisibility::Public),
        ("private_result", InterfaceDeviceVisibility::Private),
    ] {
        let mut result = callable(Some(InterfaceDeviceContract {
            visibility,
            ..kernel_contract()
        }));
        result.params[0].ty =
            InterfaceTypeSnapshot::SizedNumeric(Primitive::Int, crate::NumericWidth::I32);
        result.ret = Box::new(InterfaceTypeSnapshot::SizedNumeric(
            Primitive::Int,
            crate::NumericWidth::I32,
        ));
        interface.insert(FileExport {
            name: name.to_owned(),
            kind: FileExportKind::Function(result),
        });
    }
    if channel.is_some() {
        let producer = test_support::analyze_ok_la(
            r"
@ publica
@ nucleum
functio kern(i32 x) → vacuum {}
@ publica
@ nucleum
functio public_result(i32 x) → i32 { redde x }
@ publica
functio proven(i32 x) purus generis → vacuum {}
",
        );
        interface.device_source_bodies = DeviceSourceBodies::from_producer(
            &interface,
            producer.hir.as_ref().unwrap(),
            &producer.types,
            &producer.resolver,
            &producer.interner,
            &producer.kernel_eligibility,
        );
    }
    let tiers = BTreeMap::from([
        ("public_result".to_owned(), VisibilityTier::Public),
        ("private_result".to_owned(), VisibilityTier::Public),
        ("hidden".to_owned(), VisibilityTier::Public),
        ("proven".to_owned(), VisibilityTier::Public),
        ("kern".to_owned(), VisibilityTier::Public),
        ("plain".to_owned(), VisibilityTier::Public),
    ]);
    test_support::analyze_source_with_import_contract_la(
        source,
        BTreeMap::from([
            ("lib".to_owned(), tiers.clone()),
            ("./lib".to_owned(), tiers),
        ]),
        BTreeMap::from([
            ("lib".to_owned(), interface.clone()),
            ("./lib".to_owned(), interface),
        ]),
    )
}

#[test]
fn an_imported_public_kernel_is_admitted_in_a_region() {
    let unit = analyze_imported("    fac machina {\n        lib.kern(1)\n    }");
    assert!(
        !diagnostic_ids(&unit).contains(&DiagnosticId::KernelHostCall),
        "an imported `@ nucleum` callee is a kernel, got: {:?}",
        unit.diagnostics
    );
}

#[test]
fn an_imported_host_function_is_refused_in_a_region() {
    let unit = analyze_imported("    fac machina {\n        lib.plain(1)\n    }");
    let err = unit
        .diagnostics
        .iter()
        .find(|err| err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelHostCall))
        .unwrap_or_else(|| panic!("missing nucleum_host_call in {:?}", unit.diagnostics));
    assert_eq!(arg(err, "callee"), Some("lib.plain"));
    assert_eq!(arg(err, "reason"), Some("not_a_kernel"));
}

#[test]
fn selective_alias_region_calls_distinguish_kernels_from_hosts() {
    let clause = "importa ex \"./lib\" sit { kern ut launch, plain ut helper }";
    let kernel =
        analyze_imported_with_clause(clause, "    fac machina {\n        launch(1)\n    }");
    assert!(kernel.success(), "{:?}", kernel.diagnostics);
    let host = analyze_imported_with_clause(clause, "    fac machina {\n        helper(1)\n    }");
    let err = host
        .diagnostics
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::KernelHostCall))
        .unwrap_or_else(|| panic!("missing host call: {:?}", host.diagnostics));
    assert_eq!(arg(err, "reason"), Some("not_a_kernel"));
}

#[test]
fn imported_private_kernels_cannot_be_launched_in_regions() {
    for (clause, call) in [
        ("importa ex \"./lib\" lib", "lib.hidden(1)"),
        ("importa ex \"./lib\" sit { hidden ut secret }", "secret(1)"),
    ] {
        let unit = analyze_imported_with_clause(
            clause,
            &format!("    fac machina {{\n        {call}\n    }}"),
        );
        assert!(
            diagnostic_ids(&unit).contains(&DiagnosticId::KernelPrivateHostCall),
            "{:?}",
            unit.diagnostics
        );
    }
}

#[test]
fn imported_ordinary_calls_in_kernel_bodies_fail_closed() {
    for (clause, call) in [
        ("importa ex \"./lib\" lib", "lib.plain(1)"),
        ("importa ex \"./lib\" sit { plain ut helper }", "helper(1)"),
    ] {
        let source = format!("{clause}\n@ nucleum\n@ publica\nfunctio k() → vacuum {{ {call} }}");
        let unit = analyze_imported_source(&source);
        let error = unit
            .diagnostics
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::KernelHostCall))
            .unwrap_or_else(|| panic!("missing host call: {:?}", unit.diagnostics));
        assert_eq!(arg(error, "reason"), Some("imported_helper_not_inlinable"));
    }
}

#[test]
fn inferred_local_helper_is_not_a_region_launch() {
    let mut config = en_config();
    config.infer_kernel_helpers = true;
    let unit = analyze_source_with_config(
        "fn helper(f32 x) → f32 { return x * x }\nmain { do device { helper(1.0) } }",
        config,
    );
    let error = unit
        .diagnostics
        .iter()
        .find(|e| e.diagnostic_id == Some(DiagnosticId::KernelHostCall))
        .unwrap_or_else(|| panic!("missing host call: {:?}", unit.diagnostics));
    assert_eq!(arg(error, "reason"), Some("not_a_kernel"));
}

#[test]
fn proven_ordinary_import_is_not_a_region_launch() {
    for (clause, call) in [
        ("importa ex \"./lib\" lib", "lib.proven(1)"),
        ("importa ex \"./lib\" sit { proven ut helper }", "helper(1)"),
    ] {
        let unit = analyze_imported_with_clause(clause, &format!("fac machina {{ {call} }}"));
        let error = unit
            .diagnostics
            .iter()
            .find(|e| e.diagnostic_id == Some(DiagnosticId::KernelHostCall))
            .unwrap_or_else(|| panic!("missing host call: {:?}", unit.diagnostics));
        assert_eq!(arg(error, "reason"), Some("not_a_kernel"));
    }
}

#[test]
fn region_launch_requires_a_usable_body_for_either_spelling() {
    for (clause, call) in [
        ("importa ex \"./lib\" lib", "lib.kern(1)"),
        ("importa ex \"./lib\" sit { kern ut launch }", "launch(1)"),
    ] {
        let source = format!("{clause}\nincipit {{ fac machina {{ {call} }} }}");
        for channel in [None, Some(InterfaceBodyChannel::Missing)] {
            let unit = analyze_imported_source_with_channel(&source, channel);
            let error = unit
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(DiagnosticId::KernelHostCall))
                .unwrap_or_else(|| {
                    panic!(
                        "a launch without a usable body was accepted: {:?}",
                        unit.diagnostics
                    )
                });
            assert_eq!(arg(error, "reason"), Some("not_a_kernel"));
        }
    }
}

#[test]
fn private_imports_are_not_classified_as_launch_results() {
    for (clause, call, public) in [
        ("importa ex \"./lib\" lib", "lib.public_result(1)", true),
        ("importa ex \"./lib\" lib", "lib.private_result(1)", false),
        (
            "importa ex \"./lib\" sit { public_result ut launch }",
            "launch(1)",
            true,
        ),
        (
            "importa ex \"./lib\" sit { private_result ut secret }",
            "secret(1)",
            false,
        ),
    ] {
        let unit =
            analyze_imported_with_clause(clause, &format!("fac machina {{ si {call} ≻ 0 {{ }} }}"));
        let ids = diagnostic_ids(&unit);
        assert_eq!(
            ids.contains(&DiagnosticId::KernelRegionDeviceReadNotBuilt),
            public,
            "{call}: {:?}",
            unit.diagnostics
        );
        if !public {
            assert!(
                ids.contains(&DiagnosticId::KernelPrivateHostCall),
                "{call}: {:?}",
                unit.diagnostics
            );
        }
    }
}

#[test]
fn tensor_class_handoff_and_host_read() {
    let preamble = r#"
class Plane<size N> {
    mut tf32[N] x
}
@ public
kernel write_plane<size N>(tf32[N] a, mut Plane<size N> dst) → void {
    for from a at [i] thread lane let value {
        dst.x[[i]] ← value
    }
}
@ public
kernel read_plane<size N>(Plane<size N> src, mut tf32[N] out) → void {
    for from out at [i] thread lane {
        out[[i]] ← src.x[[i]]
    }
}
"#;
    let program = |extra: &str| {
        format!(
            r#"{preamble}
main {{
    let tf32[3] a ↤ [1.0, 2.0, 3.0]
    let tf32[3] x ← tf32[3] {{}}
    mut tf32[3] out ← tf32[3] {{}}
    mut _ p ← Plane<size 3> {{x ← x}}
    do device {{
        write_plane(a, mut p)
        read_plane(p, mut out)
        {extra}
    }} catch err {{ panic err }}
}}
"#
        )
    };
    let accepted = analyze(&program(""));
    assert!(accepted.is_ok(), "handoff: {:?}", accepted.diagnostics);
    let rejected = analyze(&program("let f32 v ← p.x[[0]]"));
    assert!(
        diagnostic_ids(&rejected).contains(&DiagnosticId::KernelRegionDeviceReadNotBuilt),
        "host read: {:?}",
        rejected.diagnostics
    );
}

#[test]
fn tensor_class_corpus_sources_typecheck() {
    for source in [
        include_str!("../../../../corpus/behavior/device-region/tensor-class-handoff/main.fab"),
        include_str!(
            "../../../../corpus/behavior/device-region/multiple-tensor-fields-repeated/main.fab"
        ),
    ] {
        let source = source.split_once("+++ faber\n").unwrap().1;
        let unit = analyze(source);
        assert!(unit.is_ok(), "{:?}", unit.diagnostics);
    }
}
