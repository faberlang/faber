use radix_module::codegen::Target;
use radix_module::driver::{Config, Session};
use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
use radix_module::program::analyze_prepared_program_name;

#[test]
fn empty_cached_attention_source_reaches_geometry_and_kir() {
    for (source, runtime) in [
        (
            include_str!("../../../corpus/behavior/device-programs/empty-attention/main.fab"),
            false,
        ),
        (
            include_str!(
                "../../../corpus/behavior/device-programs/empty-attention-runtime/main.fab"
            ),
            true,
        ),
    ] {
        check_empty_cached_attention(source, runtime);
    }
}

fn check_empty_cached_attention(source: &str, runtime: bool) {
    let body = source
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let body = body
        .lines()
        .filter(|line| !line.contains("import from") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "empty-attention.fab",
        &source,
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
    let (index, kernel) = device
        .kernels
        .iter()
        .enumerate()
        .find(|(_, k)| matches!(k.plan, crate::CollectionKernelPlan::BatchedAttention(_)))
        .expect("attention");
    let operands = crate::attention_operands::attention_operands(&emissions[index], &kernel.plan)
        .expect("operands");
    assert_eq!(operands.rows_runtime, runtime);
    // WHY: attention kernels only read Q/K/V and write `out`; keeping K/V `Read`
    // avoids registering cache-sized output domains that fail E1747 on decode.
    for binding in [operands.k, operands.v] {
        let resource = kernel
            .resources
            .iter()
            .find(|r| r.binding.binding == binding)
            .unwrap();
        assert_eq!(resource.access, radix_mir::MirKernelResourceAccess::Read);
    }
    let elems = kernel
        .resources
        .iter()
        .map(|r| {
            (
                r.binding.binding,
                if [operands.q, operands.k, operands.v, operands.out].contains(&r.binding.binding) {
                    radix_kir::ScalarType::F32
                } else {
                    radix_kir::ScalarType::I32
                },
            )
        })
        .collect();
    let target = radix_kir::Target::metal();
    let classes = crate::attention_operands::lower_attention_kernel(
        "attention",
        &kernel.plan,
        &operands,
        &elems,
        &target,
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("KIR");
    radix_kir::validate(&classes[0], &target).expect("valid KIR");
    use crate::device_program::launch_geometry::{
        GEOMETRY_SHAPE_NOT_COVERED, LaunchStages, launch_stages_for_call,
    };
    let shapes = [vec![1, 1, 0, 2], vec![1, 4, 2], vec![1, 4, 2], vec![0, 2]];
    assert_eq!(
        launch_stages_for_call(kernel, &shapes),
        Ok(LaunchStages::Empty)
    );
    for (slot, shape) in [(1, vec![1, 0, 2]), (2, vec![1, 3, 2]), (3, vec![0, 3])] {
        let mut bad = shapes.clone();
        bad[slot] = shape;
        assert_eq!(
            launch_stages_for_call(kernel, &bad).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
    }
    let mut invalid = kernel.clone();
    let crate::CollectionKernelPlan::BatchedAttention(plan) = &mut invalid.plan else {
        unreachable!();
    };
    plan.head_dim = 0;
    assert_eq!(
        launch_stages_for_call(&invalid, &shapes).unwrap_err().code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
    // An overflowing head product must not masquerade as a valid saturated width.
    let mut invalid = kernel.clone();
    let crate::CollectionKernelPlan::BatchedAttention(plan) = &mut invalid.plan else {
        unreachable!();
    };
    plan.kv_heads = u64::MAX;
    plan.q_per_kv = 2;
    plan.head_dim = 1;
    plan.hidden = u64::MAX;
    assert_eq!(
        invalid.plan.validate(),
        Err(crate::kernel_plan::PlanValidationError::BatchedAttentionInvalid)
    );
    let mut invalid = kernel.clone();
    invalid.launch.workgroup.x = 0;
    assert_eq!(
        launch_stages_for_call(&invalid, &shapes).unwrap_err().code,
        GEOMETRY_SHAPE_NOT_COVERED
    );
}

#[test]
fn cached_gqa_decode_7b_geometry_validates_device_program_and_kir() {
    for kv_qual in ["", "mut "] {
        let source = format!(
            "+++\nlocale = \"en\"\n+++\n\
            @ public\n\
            kernel builtin_gqa_decode(\n\
                tensor<f32, [4, 7, 1, 128]> q,\n\
                {kv_qual}tensor<f32, [4, 16384, 128]> k,\n\
                {kv_qual}tensor<f32, [4, 16384, 128]> v,\n\
                f32 scale,\n\
                i32 valid_len,\n\
                i32 query_pos\n\
            ) → tensor<f32, [1, 3584]> {{\n\
                return q.attention<via causal>(k, v, scale, valid_len, query_pos)\n\
            }}\n"
        );
        let unit = analyze_prepared_program_name(
            &Session::new(Config::default().with_target(Target::HirTypeScript)),
            "gqa-decode.fab",
            &source,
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
        .unwrap_or_else(|error| panic!("device program failed for `{kv_qual}`: {error}"));
        let (index, kernel) = device
            .kernels
            .iter()
            .enumerate()
            .find(|(_, k)| matches!(k.plan, crate::CollectionKernelPlan::BatchedAttention(_)))
            .expect("attention");
        let operands =
            crate::attention_operands::attention_operands(&emissions[index], &kernel.plan)
                .expect("operands");
        for binding in [operands.k, operands.v] {
            let resource = kernel
                .resources
                .iter()
                .find(|r| r.binding.binding == binding)
                .expect("KV resource");
            assert_eq!(resource.access, radix_mir::MirKernelResourceAccess::Read);
            assert_eq!(resource.version.element_count, 8_388_608);
        }
        let out_resource = kernel
            .resources
            .iter()
            .find(|r| r.binding.binding == operands.out)
            .expect("out resource");
        assert_eq!(
            out_resource.access,
            radix_mir::MirKernelResourceAccess::Write
        );
        assert_eq!(out_resource.version.element_count, 3584);

        let scale_binding = match operands.scale {
            crate::attention_operands::ScaleOperand::Binding(binding) => Some(binding),
            crate::attention_operands::ScaleOperand::Literal(_)
            | crate::attention_operands::ScaleOperand::Neg(_)
            | crate::attention_operands::ScaleOperand::Binary(_, _, _) => None,
        };
        let elems = kernel
            .resources
            .iter()
            .map(|r| {
                (
                    r.binding.binding,
                    if [operands.q, operands.k, operands.v, operands.out]
                        .contains(&r.binding.binding)
                        || scale_binding == Some(r.binding.binding)
                    {
                        radix_kir::ScalarType::F32
                    } else {
                        radix_kir::ScalarType::I32
                    },
                )
            })
            .collect();
        let target = radix_kir::Target::metal();
        let classes = crate::attention_operands::lower_attention_kernel(
            "builtin_gqa_decode",
            &kernel.plan,
            &operands,
            &elems,
            &target,
            radix_kir::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("KIR");
        radix_kir::validate(&classes[0], &target).expect("valid KIR");
    }
}
