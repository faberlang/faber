//! The source scalar conditional through MIR, Metal KIR, MSL and the KIR oracle.

use radix_hir::LibraryRegistry;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

#[test]
fn source_scalar_select_metal_pipeline() {
    pipeline(
        include_str!("../../../corpus/behavior/kernel-select/cheap-scalar/main.fab"),
        0,
    );
}

#[test]
fn source_scalar_select_guarded_load() {
    pipeline(
        include_str!("../../../corpus/behavior/kernel-select/guarded-load/main.fab"),
        1,
    );
}

#[test]
fn source_scalar_select_conditional_load() {
    pipeline(
        include_str!("../../../corpus/behavior/kernel-select/conditional-load/main.fab"),
        3,
    );
}

#[test]
fn source_scalar_select_cost_limit() {
    pipeline(
        include_str!("../../../corpus/behavior/kernel-select/cost-limit/main.fab"),
        2,
    );
}

#[test]
fn lane_vector_parameter_source_pipeline() {
    pipeline(
        include_str!("../../../corpus/behavior/kernel-launch/lane-vector-parameter/main.fab"),
        4,
    );
}

fn pipeline(text: &str, mode: u8) {
    let body = text.split_once("+++ faber\n").expect("faber section").1;
    let source = body.split("\n+++ ").next().unwrap();
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirMetal);
    config.erase_coordinate_ranges = true;
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (program, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(program.kernels.len(), 1);
    let unit = &program.kernels[0];
    let emission = &emissions[0];
    let radix_kir_lower::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("expected lane grid: {:?}", unit.plan)
    };
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context: lowered.validated.validation(),
        domain: Some(*source_resource),
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };
    let target = radix_kir::Target::metal();
    let kir = radix_kir_lower::lane::lower_spanned_lane_kernel(
        &kernel,
        &target,
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("lane lowering");
    radix_kir::validate(&kir, &target).expect("Metal KIR validates");
    if mode == 4 {
        for target in [radix_kir::Target::metal(), radix_kir::Target::cranelift()] {
            let program = radix_kir_lower::lane::lower_spanned_lane_kernel(
                &kernel,
                &target,
                radix_kir::KernelTier::Default,
                radix_kir::Determinism::Bounded,
            )
            .expect("lane vector lowering");
            radix_kir::validate(&program, &target).expect("lane vector KIR validates");
            let mut memory = radix_kir_oracle::Memory::new()
                .with_buffer("b0", radix_kir_oracle::Buffer::from_f32(&[0.0; 4]))
                .with_buffer("b1", radix_kir_oracle::Buffer::from_f32(&[0.0, 0.5, 1.0]));
            let result = radix_kir_oracle::run(&program, &mut memory).expect("oracle");
            assert!(result.fault.is_none(), "{result:?}");
            assert_eq!(memory.buffers["b0"].f32s(), [0.5; 4]);
        }
        return;
    }
    let kir_debug = format!("{:?}", kir.stages[0].kernel().unwrap().body);
    if mode == 1 || mode == 3 {
        assert!(!kir_debug.contains("Select {"), "{kir_debug}");
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer(
                "b0",
                radix_kir_oracle::Buffer::from_u32(&[0, 1, 2, 3, 4, 0]),
            )
            .with_buffer("b1", radix_kir_oracle::Buffer::from_u32(&[0; 6]));
        let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
        assert!(result.fault.is_none(), "{result:?}");
        let expected = if mode == 1 {
            [2, 3, 4, 5, 1, 2]
        } else {
            [2, 2, 3, 4, 5, 2]
        };
        assert_eq!(memory.buffers["b1"].u32s(), expected);
        return;
    }
    if mode == 2 {
        assert!(!kir_debug.contains("Select {"), "{kir_debug}");
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer(
                "b0",
                radix_kir_oracle::Buffer::from_u32(&[0, 1, 0, 2, 3, 0]),
            )
            .with_buffer("b1", radix_kir_oracle::Buffer::from_f32(&[0.0; 6]));
        let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
        assert!(result.fault.is_none(), "{result:?}");
        assert_eq!(
            memory.buffers["b1"].f32s(),
            [14.0, 4.0, 14.0, 6.0, 8.0, 14.0]
        );
        return;
    }
    assert!(kir_debug.contains("Select {"), "{kir_debug}");
    let ptx_target = radix_kir::Target::nvptx_sm80();
    let ptx_kir = radix_kir_lower::lane::lower_spanned_lane_kernel(
        &kernel,
        &ptx_target,
        radix_kir::KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("PTX lane lowering");
    radix_kir::validate(&ptx_kir, &ptx_target).expect("NVPTX KIR validates");
    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer(
            "b0",
            radix_kir_oracle::Buffer::from_u32(&[0, 1, 0, 2, 3, 0]),
        )
        .with_buffer("b1", radix_kir_oracle::Buffer::from_f32(&[0.0; 6]));
    let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
    assert!(result.fault.is_none(), "{result:?}");
    assert_eq!(memory.buffers["b1"].f32s(), [0.0, 4.0, 0.0, 6.0, 8.0, 0.0]);
}
