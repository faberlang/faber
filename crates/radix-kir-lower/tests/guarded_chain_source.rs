//! Guarded bounded traversal through the source-to-device pipeline.
use radix_hir::LibraryRegistry;
use radix_kir::Target;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};

#[test]
fn guarded_chain_lowers_for_metal() {
    let text = include_str!("../../../corpus/behavior/kernel-launch/guarded-chain/main.fab");
    let source = text.split("+++ faber\n").nth(1).unwrap();
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(radix_target::Target::MirMetal);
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
    let (unit, emission) = program
        .kernels
        .iter()
        .zip(&emissions)
        .last()
        .expect("expected a kernel");
    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| f.id == unit.function)
        .unwrap();
    let context = radix_mir::device::MirDeviceContext::from_hir_roles(
        [(
            function.source.expect("kernel source"),
            radix_mir::device::MirDeviceRole::Kernel,
        )]
        .into_iter()
        .collect(),
    );
    let verdict =
        radix_mir::device::classify_device_safe_for_target_entry(&lowered.validated, &context);
    assert!(verdict.is_capable(), "device safety: {verdict:?}");
    let (recoverable, _) =
        radix_kir_lower::profile::fault_slots(unit, emission, lowered.validated.validation());
    let bad_slot = recoverable
        .iter()
        .find(|(_, text)| text == "bad link")
        .expect("reflected throw")
        .0;
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let programs = radix_kir_lower::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            unit,
            emission,
            &target,
            radix_kir::Determinism::Bounded,
        )
        .unwrap_or_else(|err| panic!("target {} refused KIR: {err:?}", target.id));
        for kir in &programs {
            radix_kir::validate(kir, &target).expect("GPU KIR validates");
        }
        use radix_kir::{ScalarType, ir::StorePolicy};
        use radix_kir_oracle::{Buffer, FaultKind, Memory, Value};
        for (links, bad) in [
            ([1, 2, 3, 4, 5, 6, 7, 8], false),
            ([1, 2, 3, 3, 5, 6, 7, 8], true),
        ] {
            let mut input = Buffer::zeroed(ScalarType::I32, 8);
            for (i, value) in links.iter().enumerate() {
                input
                    .write(i as i128, &Value::Int(*value), StorePolicy::Plain)
                    .unwrap();
            }
            let mut memory = Memory::new()
                .with_buffer("b0", input)
                .with_buffer("b1", Buffer::zeroed(ScalarType::I32, 4))
                .with_extent("b0", 0, 8)
                .with_extent("b1", 0, 4);
            let result =
                radix_kir_oracle::run_legalized(&programs[0], &target, &mut memory).unwrap();
            if bad {
                let fault = result.fault.expect("malformed link faults");
                assert_eq!(fault.lane, 0);
                assert!(matches!(fault.kind, FaultKind::Explicit { code, .. } if code == bad_slot));
            } else {
                assert_eq!(result.fault, None);
                for lane in 0..4 {
                    assert_eq!(
                        memory.buffer("b1").unwrap().read(lane).unwrap(),
                        Value::Int(8)
                    );
                }
            }
        }
    }
}
