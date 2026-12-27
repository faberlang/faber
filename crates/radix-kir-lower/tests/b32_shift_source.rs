//! The source b32 shift through MIR, Metal KIR and the KIR oracle.

#[path = "common/stub_printed.rs"]
mod stub_printed;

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
fn source_b32_shift_metal_pipeline() {
    let text =
        include_str!("../../../corpus/behavior/kernel-raw-bits/b32-right-shift-to-u32/main.fab");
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
    let body = format!("{:?}", kir.stages[0].kernel().unwrap().body);
    assert!(body.contains("Shr"), "{body}");
    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer(
            "b0",
            radix_kir_oracle::Buffer::from_u32(&[0, 1, 65535, 65536, 2147483648, u32::MAX]),
        )
        .with_buffer("b1", radix_kir_oracle::Buffer::from_u32(&[0; 6]));
    let result = radix_kir_oracle::run(&kir, &mut memory).expect("oracle");
    assert!(result.fault.is_none(), "{result:?}");
    assert_eq!(memory.buffers["b1"].u32s(), [0, 0, 0, 1, 32768, 65535]);
}

/// Check the read fact after the source-to-MIR and spanned KIR pipeline.
#[test]
fn source_lane_read_fact_distinguishes_write_only_and_reads() {
    let text =
        include_str!("../../../corpus/behavior/kernel-raw-bits/b32-right-shift-to-u32/main.fab");
    let original = text
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let body = "for from a at [i] thread lane let v {\n        let b32 bits ← v ↦ b32\n        let b32 shifted ← bits ⇒ 16\n        out[[i]] ← shifted ↦ u32\n    }";
    for (replacement, expected) in [
        (
            "for from out at [i] thread lane {\n        out[[i]] ← 0\n    }",
            true,
        ),
        (body, false),
    ] {
        assert!(original.contains(body));
        let mut source = original.replace(body, replacement);
        if expected {
            source = source
                .replace("tensor<u32, [6]> a, mut tensor", "mut tensor")
                .replace("shift_bits(a, mut out)", "shift_bits(mut out)");
        }
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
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
        let lowered =
            lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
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
        let printed = stub_printed::stub_printed(&kir);
        let record = radix_kir::DispatchRecord::new(&kir, &printed).expect("dispatch record");
        assert_eq!(record.stages[0].no_buffer_reads, expected);
        assert_eq!(
            radix_kir::lane_read_windows(&kir.stages[0]).is_empty(),
            expected
        );
    }
}
