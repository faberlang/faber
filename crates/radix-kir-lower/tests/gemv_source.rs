//! The `⋅` GEMV proof with BF16 weights lowers from its corpus source through
//! the GEMV recipe to a Cranelift program the CPU printer prints and
//! compiles: the slab-origin address of its weight row joins two unsigned
//! words, and the program's oracle run is the case's expected output.
use radix_hir::LibraryRegistry;
use radix_kir::KernelTier;
use radix_kir::printer::Printer;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_lower::gemv_recipe::{gemv_operands, lower_gemv_kernel};
use radix_kir_lower::profile_resources::resource_elems;
use radix_kir_lower::recipes::{Recipe, recipe_of};
use radix_mir_lower::lower::{MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

const CASE: &str =
    include_str!("../../../corpus/reference/kernel/middle-dot/glyph-gemv-bf16-proof.fab");

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver.
fn console_free_body(case: &str) -> String {
    case.split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .replace("console.out ⇇ ", "print ")
        .replace("\\n\"(", "\"(")
        .to_owned()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

#[test]
fn bf16_gemv_proof_lowers_to_a_compilable_cranelift_program_with_the_expected_output() {
    let source = console_free_body(CASE);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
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
    let gemv = program
        .kernels
        .iter()
        .zip(&emissions)
        .find(|(unit, _)| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| f.id == unit.function)
                .and_then(|f| f.name)
                .is_some_and(|n| lowered.interner.resolve(n) == "gemv")
        })
        .expect("the `gemv` kernel");
    let (unit, emission) = gemv;
    assert_eq!(recipe_of(unit), Ok(Recipe::Gemv));
    let CollectionKernelPlan::TiledMatMul(_) = unit.plan else {
        panic!("not a literal-shaped product: {:?}", unit.plan)
    };
    let operands = gemv_operands(emission, &unit.plan).expect("a direct GEMV");
    let elems = resource_elems(unit, &analysis.types);
    assert_eq!(
        elems.values().copied().collect::<Vec<_>>(),
        [
            radix_kir::ScalarType::Bf16,
            radix_kir::ScalarType::F32,
            radix_kir::ScalarType::F32
        ]
    );
    let target = radix_kir::Target::cranelift();
    let kir = lower_gemv_kernel(
        &unit.entry,
        &unit.plan,
        Some(operands),
        &elems,
        &target,
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("the GEMV recipe lowers");
    // The CPU device's path: print, record and compile each stage.
    let printed = radix_kir_clif::kir::ClifPrinter
        .print(&kir, &target)
        .expect("the Cranelift printer prints the GEMV");
    radix_kir::DispatchRecord::new(&kir, &printed).expect("a dispatch record");
    for index in 0..printed.stages.len() {
        radix_kir_clif::kir::compile_lane_stage(&kir, &target, index)
            .map_err(|error| format!("stage {index}: {error}"))
            .expect("the Cranelift printer compiles the GEMV");
    }
    // The program computes the case's expected output.
    let mut weights = Vec::new();
    for row in 0..16 {
        for col in 0..8 {
            weights.push((row as f32 - 8.0) * 0.5 + (col as f32) * 0.25);
        }
    }
    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer(
            "b0",
            radix_kir_oracle::Buffer::from_bytes(radix_kir::ScalarType::Bf16, bf16_bytes(&weights)),
        )
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::from_f32(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]),
        )
        .with_buffer(
            "b2",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 16),
        )
        .with_range("rows", 0, 1)
        .with_slab_origin("b0", 0, 0)
        .with_slab_origin("b2", 0, 0);
    let run = radix_kir_oracle::run(&kir, &mut memory).expect("the oracle runs the GEMV");
    assert_eq!(run.fault, None, "{:?}", run.fault);
    let expected = [
        8.0, 6.0, 4.0, 2.0, 0.0, -2.0, -4.0, -6.0, -8.0, -10.0, -12.0, -14.0, -16.0, -18.0, -20.0,
        -22.0,
    ];
    assert_eq!(memory.buffer("b2").unwrap().f32s(), expected);
}
