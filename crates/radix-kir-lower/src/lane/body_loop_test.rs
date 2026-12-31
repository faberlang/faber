use radix_kir::ir::StorePolicy;
use radix_kir::{ScalarType, Target};
use radix_kir_oracle::{Buffer as OracleBuffer, Memory, Value};

#[test]
fn faber_nested_for_loops_with_continue_increment_counters_and_match_oracle() {
    use crate::device_program::{
        DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    };
    use radix_hir::LibraryRegistry;
    use radix_kir::Determinism;
    use radix_kir::param::Param;
    use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::capability::FunctionProvenanceTable;
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

    let source = r"@ public
kernel nested_continue_sum(
    ref tensor<i32, [2]> src,
    mut tensor<i32, [2]> out
) → void {
    for from src at [lane] thread lane let skip_j {
        mut i32 acc ← 0
        for exclusive 4 let i {
            if i ≡ 2 { continue }
            for exclusive 4 let j {
                if j ≡ skip_j { continue }
                acc ← acc + i * 10 + j
            }
        }
        out[[lane]] ← acc
    }
}

@ public
fn host_call() → void {
    let tensor<i32, [2]> src ← ti32[2] {}
    mut tensor<i32, [2]> out ← ti32[2] {}
    nested_continue_sum(ref src, mut out)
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
    assert_eq!(device.kernels.len(), 1);

    let target = Target::metal();
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &target,
        Determinism::Bounded,
    )
    .expect("KIR lowering for Metal");
    assert_eq!(programs.len(), 1);
    radix_kir::validate(&programs[0], &target).expect("KIR validates for Metal");

    let make_i32_buf = |vals: &[i32]| {
        let mut buf = OracleBuffer::zeroed(ScalarType::I32, vals.len());
        for (idx, v) in vals.iter().enumerate() {
            buf.write(idx as i128, &Value::Int(i128::from(*v)), StorePolicy::Plain)
                .expect("write");
        }
        buf
    };
    let buffers: Vec<String> = programs[0].stages[0]
        .params()
        .iter()
        .filter_map(|p| match p {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(buffers.len(), 2);

    let src = [1_i32, 3];
    let mut memory = Memory::new()
        .with_buffer(&buffers[0], make_i32_buf(&src))
        .with_buffer(&buffers[1], make_i32_buf(&[0, 0]))
        .with_extent(&buffers[0], 0, 2)
        .with_extent(&buffers[1], 0, 2);
    let run = radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory)
        .expect("oracle executes nested_continue_sum");
    assert_eq!(run.fault, None);

    let actual: Vec<i64> = (0..2)
        .map(|idx| {
            match memory
                .buffer(&buffers[1])
                .unwrap()
                .read(idx as i128)
                .unwrap()
            {
                Value::Int(v) => v as i64,
                other => panic!("unexpected {other:?}"),
            }
        })
        .collect();
    // lane 0 (skip_j=1): i in {0,1,3}, j in {0,2,3} => (0+10+30)*3 + (0+2+3)*3 = 120 + 15 = 135
    // lane 1 (skip_j=3): i in {0,1,3}, j in {0,1,2} => (0+10+30)*3 + (0+1+2)*3 = 120 + 9  = 129
    assert_eq!(actual, vec![135, 129]);
}
