use radix_kir::ScalarType;
use radix_kir::ir::StorePolicy;
#[test]
fn conv_shift_inplace_channel_disjoint_lowers_and_runs_in_parallel_lanes() {
    use crate::CollectionKernelPlan;
    use crate::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_hir::LibraryRegistry;
    use radix_kir::Determinism;
    use radix_kir::param::Param;
    use radix_kir_oracle::{Buffer, Memory, Value};
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::capability::FunctionProvenanceTable;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

    let source = r"@ public
kernel conv_shift_inplace<size T, size C>(
    mut tensor<f32, [T, C]> buf,
    ref tensor<f32, [C]> new_row,
    i32 site_start,
    i32 site_end
) → void {
    for from new_row at [c] thread lane {
        let i32 max_rows ← T ↦ i32 ⊥ 0
        if site_start ≽ 0 and site_start ≺ site_end and site_end ≼ max_rows {
            for range site_start ‥ site_end - 1 let r {
                buf[[r, c]] ← buf[[r + 1, c]]
            }
            buf[[site_end - 1, c]] ← new_row[[c]]
        }
    }
}

@ public
fn host_call() → void {
    mut tensor<f32, [4, 3]> buf ← tf32[4, 3] {}
    let tensor<f32, [3]> new_row ← tf32[3] {}
    conv_shift_inplace<size 4, size 3>(mut buf, ref new_row, 1, 4)
}
";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);

    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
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
    assert_eq!(device.kernels.len(), 1, "expected one lowered lane kernel");
    assert!(
        matches!(
            &device.kernels[0].plan,
            CollectionKernelPlan::LaneGrid { .. }
        ),
        "expected LaneGrid plan, got {:?}",
        device.kernels[0].plan
    );

    let target = radix_kir::Target::metal();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Bounded,
    )
    .expect("KIR lowering for Metal");
    assert_eq!(programs.len(), 1, "expected one KIR launch stage");
    radix_kir::validate(&programs[0], &target).expect("KIR validates for Metal");

    let initial_buf: [f32; 12] = [
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let new_row_vals: [f32; 3] = [13.0, 14.0, 15.0];
    let make_buf = |values: &[f32]| {
        let mut buf = Buffer::zeroed(ScalarType::F32, values.len());
        for (idx, value) in values.iter().enumerate() {
            buf.write(idx as i128, &Value::F32(*value), StorePolicy::Trapping)
                .expect("write fixture cell");
        }
        buf
    };

    let mut buffer_names = Vec::new();
    let mut scalar_names = Vec::new();
    for param in programs[0].stages[0].params() {
        match param {
            Param::Buffer { name, .. } => buffer_names.push(name.clone()),
            Param::Scalar { name, .. } => scalar_names.push(name.clone()),
            _ => {}
        }
    }
    assert_eq!(buffer_names.len(), 2, "buf and new_row buffers");
    assert_eq!(scalar_names.len(), 2, "site_start and site_end scalars");

    let mut memory = Memory::new()
        .with_buffer(&buffer_names[0], make_buf(&initial_buf))
        .with_buffer(&buffer_names[1], make_buf(&new_row_vals))
        .with_extent(&buffer_names[0], 0, 4)
        .with_extent(&buffer_names[0], 1, 3)
        .with_extent(&buffer_names[1], 0, 3)
        .with_scalar(&scalar_names[0], Value::Int(1))
        .with_scalar(&scalar_names[1], Value::Int(4));

    let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory)
        .expect("KIR oracle executes parallel channel lanes");
    assert_eq!(run.fault, None, "oracle execution must not fault");

    let actual: Vec<f32> = (0..12)
        .map(|idx| {
            match memory
                .buffer(&buffer_names[0])
                .expect("buf")
                .read(idx as i128)
                .expect("cell")
            {
                Value::F32(v) => v,
                other => panic!("unexpected cell value: {other:?}"),
            }
        })
        .collect();
    assert_eq!(
        actual,
        vec![
            1.0, 2.0, 3.0, // row 0 preserved
            7.0, 8.0, 9.0, // row 1 <- row 2
            10.0, 11.0, 12.0, // row 2 <- row 3
            13.0, 14.0, 15.0, // row 3 <- new_row
        ]
    );
}

#[test]
fn multi_axis_leading_prefix_3d_lowers_and_runs_in_parallel_lanes() {
    use crate::CollectionKernelPlan;
    use crate::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_hir::LibraryRegistry;
    use radix_kir::Determinism;
    use radix_kir::param::Param;
    use radix_kir_oracle::{Buffer, Memory, Value};
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::capability::FunctionProvenanceTable;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

    let source = r"@ public
kernel scatter_3d<size P, size KH, size D, size G>(
    mut tensor<f32, [P, KH, D, G]> part,
    ref tensor<f32, [P, KH, D]> dom
) → void {
    for from dom at [p, kh, d] thread lane let val {
        let i32 g_count ← G ↦ i32 ⊥ 0
        for exclusive g_count let g {
            part[[p, kh, d, g]] ← val + (g ↦ f32 ⊥ 0.0)
        }
    }
}

@ public
fn host_call() → void {
    mut tensor<f32, [2, 2, 2, 3]> part ← tf32[2, 2, 2, 3] {}
    let tensor<f32, [2, 2, 2]> dom ← tf32[2, 2, 2] {}
    scatter_3d<size 2, size 2, size 2, size 3>(mut part, ref dom)
}
";
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);

    let libraries = LibraryRegistry::default();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("analyzed HIR"),
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &FunctionFactTable::default(),
        resolved_uses: &ResolvedUseIndex::default(),
        qualified_identities: &QualifiedIdentityTable::default(),
        package_import_identities: None,
        provenance: &FunctionProvenanceTable::default(),
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &DisplayTokens::latin(),
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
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
    assert_eq!(device.kernels.len(), 1, "expected one lowered lane kernel");
    assert!(
        matches!(
            &device.kernels[0].plan,
            CollectionKernelPlan::LaneGrid { rank: 3, .. }
        ),
        "expected 3D LaneGrid plan, got {:?}",
        device.kernels[0].plan
    );

    let target = radix_kir::Target::metal();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Bounded,
    )
    .expect("KIR lowering for Metal");
    assert_eq!(programs.len(), 1, "expected one KIR launch stage");
    radix_kir::validate(&programs[0], &target).expect("KIR validates for Metal");

    let dom_vals: [f32; 8] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
    let make_buf = |values: &[f32]| {
        let mut buf = Buffer::zeroed(ScalarType::F32, values.len());
        for (idx, value) in values.iter().enumerate() {
            buf.write(idx as i128, &Value::F32(*value), StorePolicy::Trapping)
                .expect("write fixture cell");
        }
        buf
    };

    let buffer_names: Vec<String> = programs[0].stages[0]
        .params()
        .iter()
        .filter_map(|param| match param {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(buffer_names.len(), 2, "part and dom buffers");

    let mut memory = Memory::new()
        .with_buffer(&buffer_names[0], make_buf(&[0.0; 24]))
        .with_buffer(&buffer_names[1], make_buf(&dom_vals))
        .with_extent(&buffer_names[0], 0, 2)
        .with_extent(&buffer_names[0], 1, 2)
        .with_extent(&buffer_names[0], 2, 2)
        .with_extent(&buffer_names[0], 3, 3)
        .with_extent(&buffer_names[1], 0, 2)
        .with_extent(&buffer_names[1], 1, 2)
        .with_extent(&buffer_names[1], 2, 2);

    let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory)
        .expect("KIR oracle executes 3D leading-prefix lanes");
    assert_eq!(run.fault, None, "oracle execution must not fault");

    let actual: Vec<f32> = (0..24)
        .map(|idx| {
            match memory
                .buffer(&buffer_names[0])
                .expect("part")
                .read(idx as i128)
                .expect("cell")
            {
                Value::F32(v) => v,
                other => panic!("unexpected cell value: {other:?}"),
            }
        })
        .collect();
    let expected: Vec<f32> = dom_vals
        .iter()
        .flat_map(|base| [base + 0.0, base + 1.0, base + 2.0])
        .collect();
    assert_eq!(actual, expected);
}
