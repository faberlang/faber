#![cfg(feature = "private-tests")]
//! The kernel-side permute corpus case: a `@ kernel` that returns a
//! `.permute<T>()` view directly and a second kernel that negates a two-axis
//! `.transpose(axis i, axis j)` view must pass the real pipeline (parse,
//! analysis, HIR→MIR lowering), plan into device kernels, and lower each of
//! those kernels to CPU KIR.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

const CASE: &str = include_str!("../../../../corpus/behavior/tensor/tensor-permute-kernel-runner/main.fab");

/// The `+++ faber` body of the case, rewritten for the single-module lowering
/// harness, which has no Norma import resolver: the `norma:console` import and
/// the `console.out ⇇` lines go, since the harness lowers neither to MIR. The
/// kernel functions and their host call sites are untouched; the stdout half of
/// the case is the after-merge corpus run's to prove.
fn case_body(case: &str) -> String {
    case.split_once("+++ faber\n")
        .expect("behavior case has a Faber source section")
        .1
        .split("\n+++ ")
        .next()
        .expect("behavior case body")
        .lines()
        .filter(|line| !line.contains("norma:console") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Parse, analyze and lower the case body to validated MIR on the clif path.
fn lower_case(
    source: &str,
) -> (
    MirProgram,
    radix_types::TypeTable,
    radix_lexer::Interner,
    radix_mir::device::MirDeviceFunctionMetadataMap,
) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("permute kernel case failed to lower: {errors:?}"));
    (
        lowered.validated.program().clone(),
        lowered.validated.validation().types.as_table().clone(),
        lowered.interner.clone(),
        lowered.device_function_metadata.clone(),
    )
}

fn intrinsic_count(function: &MirFunction, intrinsic: MirIntrinsic) -> usize {
    function
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == intrinsic
            )
        })
        .count()
}

/// The kernel plan a unit carries, without the launch geometry.
fn planned_kernel(unit: &radix_kir_lower::device_program::KernelUnit) -> String {
    match &unit.plan {
        radix_kir_lower::CollectionKernelPlan::Transpose(plan) => {
            format!("transpose {}x{} batched={:?}", plan.m, plan.n, plan.batched)
        }
        other => format!("{other:?}"),
    }
}

#[test]
fn kernel_side_permute_and_two_axis_transpose_views_lower_to_cpu_kir() {
    let (program, types, interner, metadata) = lower_case(&case_body(CASE));
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types))
        .expect("lowered permute kernel case validates");
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("the permute and transpose kernels must plan");
    assert_eq!(device.kernels.len(), 2, "one kernel unit per kernel function");
    assert_eq!(device.launches.len(), 2, "the entry launches both kernels");
    assert_eq!(emissions.len(), 2);

    // Both kernels swap the two axes of a `[2, 3]` input into a `[3, 2]` output:
    // the rank-2 permute view and the two-axis transpose view both plan as the
    // shared-storage transpose, so neither needs a contiguous copy.
    let plans: Vec<String> = device.kernels.iter().map(planned_kernel).collect();
    assert_eq!(plans, ["transpose 2x3 batched=None", "transpose 2x3 batched=None"]);
    for unit in &device.kernels {
        let source = validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == unit.function)
            .expect("planned kernel is a lowered function");
        assert_eq!(
            intrinsic_count(source, MirIntrinsic::Collection(MirCollectionOp::TensorTranspose)),
            1,
            "each kernel carries one collection transpose"
        );
    }

    let context = radix_mir::MirValidationContext::new(&types);
    let target = radix_kir::Target::cranelift();
    let mut negations = Vec::new();
    for (unit, emission) in device.kernels.iter().zip(&emissions) {
        let lane = radix_kir_lower::lane::LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let kernel = radix_kir_lower::lane::lower_tensor_kernel(
            &lane,
            &unit.plan,
            &target,
            radix_mir::device::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{} lowers to CPU KIR: {error}", unit.entry));
        radix_kir::validate(&kernel, &target).expect("valid CPU KIR");
        negations.push(unary_negations(&kernel));
    }
    // The view kernel only moves elements; the negating kernel keeps its unary
    // negation on the transposed read.
    negations.sort_unstable();
    assert_eq!(negations, [0, 1], "one kernel negates, the other only transposes");
}

/// `let v = -x` statements in the kernel bodies of a lowered KIR program.
fn unary_negations(program: &radix_kir::Program) -> usize {
    program
        .stages
        .iter()
        .filter_map(|stage| match &stage.work {
            radix_kir::StageWork::Kernel(kernel) => Some(kernel),
            radix_kir::StageWork::Routine(_) => None,
        })
        .flat_map(|kernel| kernel.body.iter())
        .filter(|statement| {
            matches!(
                statement,
                radix_kir::Stmt::Let { value: radix_kir::Expr::Unary(radix_kir::ir::UnaryOp::Neg, _), .. }
            )
        })
        .count()
}
