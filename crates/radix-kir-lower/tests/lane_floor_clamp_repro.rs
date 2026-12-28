//! Regression test: recovered f32->i32 floor followed by `when` clamps must stay
//! within the i64 carrier on Metal and CUDA (nvptx-sm80).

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

const SOURCE: &str = r#"
type Real = f32

kernel helper(tensor<Real, [4225]> tab, Real qr, Real qz) → Real {
    let i32 ir_raw ← qr ↦ i32 via floor ⊥ 0
    let i32 ir0 ← when ir_raw ≺ 0 then 0 else ir_raw
    let i32 ir ← when ir0 ≻ 63 then 63 else ir0
    let i32 iz_raw ← qz ↦ i32 via floor ⊥ 0
    let i32 iz0 ← when iz_raw ≺ 0 then 0 else iz_raw
    let i32 iz ← when iz0 ≻ 63 then 63 else iz0
    let i32 c00 ← ir * 65 + iz
    if c00 ≽ 0 and c00 ≺ 4225 {
        return tab[[c00]]
    }
    return 0.0 ↦ Real
}

@ public
kernel run_it<size N>(tensor<Real, [4225]> tab, tensor<Real, [N]> xs, mut tensor<Real, [N]> out) unsafe → void {
    for exclusive N let i {
        out[[i]] ← helper(tab, xs[[i]], xs[[i]])
    }
}

main {
    let tensor<Real, [4225]> tab ← tensor<Real, [4225]> {}
    let tensor<Real, [1024]> xs ← tensor<Real, [1024]> {}
    mut tensor<Real, [1024]> out ← tensor<Real, [1024]> {}
    run_it(tab, xs, mut out)
}
"#;

#[test]
fn floor_i32_when_clamp_admits_on_metal_and_cuda() {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(SOURCE, &pack));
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
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context: lowered.validated.validation(),
        domain: match &unit.plan {
            radix_kir_lower::CollectionKernelPlan::LaneGrid {
                source_resource, ..
            } => *source_resource,
            _ => Some(0),
        },
        rank: 1,
        nested_workgroup: None,
        functions: &lowered.validated.program().functions,
        recoverable: &[],
        checked_slots: &[],
    };

    for target in [Target::metal(), Target::nvptx_sm80()] {
        let kir = radix_kir_lower::lane::lower_spanned_lane_kernel(
            &kernel,
            &target,
            radix_kir::KernelTier::Unsafe,
            radix_kir::Determinism::Bounded,
        )
        .unwrap_or_else(|err| panic!("target {} refused KIR: {err:?}", target.id));
        radix_kir::validate(&kir, &target).expect("GPU KIR validates");
    }
}
