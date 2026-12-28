//! Recoverable cooperative GPU work must not run without prefix publication.

use super::*;
use crate::lane::lower_group_lane_kernel;

#[test]
fn recoverable_prefix_refuses_writing_cooperative_gpu_stages() {
    let mut types = TypeTable::new();
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let mut nested = reduction(MirReduceOp::Sum);
    nested.term_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    let (mut function, mut signature, context) = nested_site(&mut types, nested, args);
    function.error_ty = Some(text_ty);
    function.blocks[0].terminator.kind = MirTerminatorKind::ReturnError(MirOperand::Constant(
        MirConstant::String(radix_lexer::Symbol(0)),
    ));
    let sites =
        radix_mir::throw_sites(&function, context.types.as_table()).expect("constant-text throw");
    assert_eq!(sites.len(), 1);
    let recoverable = [(0, "fault".to_owned())];
    let refusal = LowerError::NotYet {
        recipe: crate::lane::RECOVERABLE_COOPERATIVE_RECIPE,
    };
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let kernel = LaneKernel {
            name: "nested_fault",
            function: &function,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 1,
            nested_workgroup: Some(256),
            functions: &[],
            recoverable: &recoverable,
            checked_slots: &[],
        };
        assert_eq!(
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .unwrap_err(),
            refusal
        );
        let group = LaneKernel {
            nested_workgroup: None,
            ..kernel
        };
        assert_eq!(
            lower_group_lane_kernel(&group, &target, KernelTier::Default, Determinism::Bounded)
                .unwrap_err(),
            refusal
        );
        // Strict-prefix groups on AMD and groups with nested reductions must
        // report the publication boundary before their generic shape refusal.
        let strict = LaneKernel { rank: 2, ..group };
        assert_eq!(
            crate::lane::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
                &strict,
                None,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
                1,
                1
            )
            .unwrap_err(),
            refusal
        );
        let nested_group = LaneKernel {
            nested_workgroup: Some(256),
            ..strict
        };
        assert_eq!(
            crate::lane::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
                &nested_group,
                None,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
                1,
                2
            )
            .unwrap_err(),
            refusal
        );
        // A non-faultable cooperative sum remains supported.
        sum_program_for_target(None, &target);
    }
    // CPU-native lowering is not subject to the GPU publication refusal.
    let cpu_kernel = LaneKernel {
        name: "nested_fault",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &recoverable,
        checked_slots: &[],
    };
    assert_ne!(
        lower_lane_kernel(
            &cpu_kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .err(),
        Some(refusal.clone())
    );

    // Read-only storage must not get the writing-stage refusal.
    signature.output.access = MirKernelResourceAccess::Read;
    let kernel = LaneKernel {
        name: "nested_fault",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &recoverable,
        checked_slots: &[],
    };
    assert_ne!(
        lower_lane_kernel(
            &kernel,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .err(),
        Some(refusal)
    );
}

#[test]
fn recoverable_prefix_refuses_a_source_nested_reduction() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;

    let source = r#"+++
locale = "en"
+++
@ public
kernel nested_throw(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void ⇥ string {
    for from src at [i] thread lane let v {
        out[[i]] ← reduce via sum from src at [k] thread lane let s { return s }
        if i ≡ 1 { throw "fault" }
    }
}
main {
    let tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    do all { nested_throw(src, mut out) } catch err { }
}
"#;
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "nested.fab",
        source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("lowering");
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    let unit = &device.kernels[0];
    let crate::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("expected lane grid: {:?}", unit.plan);
    };
    assert!(nested_workgroup.is_some());
    let emission = &emissions[0];
    let context = lowered.validated.validation();
    let (recoverable, checked_slots) = crate::profile::fault_slots(unit, emission, context);
    assert_eq!(recoverable.len(), 1);
    let kernel = LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    assert_eq!(
        lower_lane_kernel(
            &kernel,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .unwrap_err(),
        LowerError::NotYet {
            recipe: crate::lane::RECOVERABLE_COOPERATIVE_RECIPE
        },
    );
}

#[test]
fn recoverable_prefix_refuses_tensor_plan_before_lowering() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;

    let source = r#"+++ toml
locale = "en"
+++ faber
@ public
kernel transform(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void ⇥ string {
    out ⇇ x + x
    if x[[0]] ≻ 1.0 { throw "fault" }
}
main {
    let tensor<f32, [4]> x ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    do all { transform(x, mut out) } catch err { }
}
"#;
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "tensor.fab",
        source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("lowering");
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    let unit = &device.kernels[0];
    assert!(
        matches!(unit.plan, crate::CollectionKernelPlan::Elementwise),
        "{:?}",
        unit.plan
    );
    let emission = &emissions[0];
    let context = lowered.validated.validation();
    let (recoverable, checked_slots) = crate::profile::fault_slots(unit, emission, context);
    assert!(!recoverable.is_empty());
    let kernel = LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: None,
        functions: &lowered.validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        for spanned in [false, true] {
            let lower = if spanned {
                crate::lane::lower_spanned_tensor_kernel_with_provenance
            } else {
                crate::lane::lower_tensor_kernel_with_provenance
            };
            assert!(matches!(
                lower(
                    &kernel,
                    None,
                    &unit.plan,
                    &target,
                    KernelTier::Default,
                    Determinism::Bounded
                ),
                Err(LowerError::NotYet {
                    recipe: crate::lane::RECOVERABLE_COOPERATIVE_RECIPE
                })
            ));
        }
    }
    let cpu = crate::lane::lower_tensor_kernel_with_provenance(
        &kernel,
        None,
        &unit.plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    );
    assert!(!matches!(
        cpu,
        Err(LowerError::NotYet {
            recipe: crate::lane::RECOVERABLE_COOPERATIVE_RECIPE
        })
    ));
}

#[test]
fn recoverable_prefix_keeps_nonthrowing_tensor_plan() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;
    let source = r#"+++ toml
locale = "en"
+++ faber
@ public
kernel transform(tensor<f32, [4]> x, mut tensor<f32, [4]> out) → void {
    out ⇇ x + x
}
main {
    let tensor<f32, [4]> x ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    transform(x, mut out)
}
"#;
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "tensor.fab",
        source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("lowering");
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    let unit = &device.kernels[0];
    assert!(matches!(
        unit.plan,
        crate::CollectionKernelPlan::Elementwise
    ));
    let emission = &emissions[0];
    let context = lowered.validated.validation();
    let (recoverable, checked_slots) = crate::profile::fault_slots(unit, emission, context);
    assert!(recoverable.is_empty());
    let kernel = LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: Some(0),
        rank: 0,
        nested_workgroup: None,
        functions: &lowered.validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::cranelift(),
    ] {
        assert!(
            crate::lane::lower_tensor_kernel(
                &kernel,
                &unit.plan,
                &target,
                KernelTier::Default,
                Determinism::Bounded
            )
            .is_ok()
        );
    }
}
