//! Comparison float literals keep their exact carrier; stores keep their cell.
//!
//! `optional-first-f32-arithmetic.fab` narrows `i16 ÷ i16` to binary32 and
//! compares the rounded quotient against decimal thresholds that sit strictly
//! between binary32 neighbors. A comparison stores nothing, so the MIR must
//! read the literal exactly: the threshold operand stays a plain float
//! constant (a negated threshold folds to the negated constant), and the
//! quotient keeps its narrow result width. `optional-f32-payload.fab` is the
//! paired store control: a literal stored into an `f32` cell (directly or as
//! an optional payload) still materializes at the payload width, where every
//! consumer rounds it.

use super::*;
use radix_hir::LibraryRegistry;
use radix_mir::{MirBinOp, MirConstant, MirOperand, MirValueKind};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

const ARITHMETIC_CASE: &str =
    include_str!("../../../../corpus/reference/concept/range-head-sugar-en/optional-first-f32-arithmetic.fab");
const PAYLOAD_CASE: &str =
    include_str!("../../../../corpus/reference/concept/range-head-sugar-en/optional-f32-payload.fab");

/// One checked-in case lowered through the real pipeline: parse, analysis, MIR lowering.
fn with_lowered_case<R>(case: &str, inspect: impl FnOnce(&radix_mir::MirProgram, &TypeTable) -> R) -> R {
    let source = case
        .split_once("+++ faber\n")
        .expect("case carries a faber section")
        .1;
    let source = source.split_once("\n+++ ").map_or(source, |(body, _)| body);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "case parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "case analysis failed: {:?}", analysis.diagnostics);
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
        .unwrap_or_else(|errors| panic!("case MIR lowering failed: {errors:?}"));
    let program = lowered.validated.program().clone();
    inspect(&program, &analysis.types)
}

/// Every `(op, operand)` pair of every binary value in the program.
fn binary_operands<'a>(
    program: &'a radix_mir::MirProgram,
) -> impl Iterator<Item = (MirBinOp, &'a MirOperand, &'a MirOperand)> {
    program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::Assign { value, .. } => Some(value),
            _ => None,
        })
        .filter_map(|value| match &value.kind {
            MirValueKind::Binary { op, lhs, rhs } => Some((*op, lhs, rhs)),
            _ => None,
        })
}

/// Whether the value's declared type is a float width narrower than f64.
fn is_narrow_float(ty: radix_mir::MirType, types: &TypeTable) -> bool {
    let mut id = ty.semantic_id();
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    matches!(
        types.get(id),
        Type::SizedNumeric(Primitive::Float, width) | Type::PolicyFloat(_, width) if *width != NumericWidth::F64
    )
}

/// The comparison thresholds stay exact plain constants: no operand is a typed
/// temp, the negated threshold folds to one constant, and the quotient division
/// keeps its narrow f32 result width.
#[test]
fn comparison_threshold_literals_stay_exact_constants() {
    with_lowered_case(ARITHMETIC_CASE, |program, types| {
        let ordering = |op: MirBinOp| matches!(op, MirBinOp::Lt | MirBinOp::Gt | MirBinOp::LtEq | MirBinOp::GtEq);
        let float_constant = |operand: &MirOperand| match operand {
            MirOperand::Constant(MirConstant::Float(value)) => Some(*value),
            _ => None,
        };
        let mut thresholds = Vec::new();
        for (op, lhs, rhs) in binary_operands(program) {
            if !ordering(op) {
                continue;
            }
            // An integer loop guard has no float operand; the three range-head
            // predicates each carry exactly one float constant threshold.
            let operands = [float_constant(lhs), float_constant(rhs)];
            thresholds.extend(operands.iter().flatten().copied());
        }
        assert_eq!(thresholds.len(), 3, "the three predicates carry their thresholds");
        assert!(thresholds.contains(&0.33333334), "positive threshold: {thresholds:?}");
        assert!(thresholds.contains(&-0.33333334), "negated threshold: {thresholds:?}");
        assert!(thresholds.contains(&0.0), "zero threshold: {thresholds:?}");

        // The quotient keeps its narrow result width: `i16 ÷ i16` divides at f32.
        let narrow_quotient = program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                radix_mir::MirStatementKind::Assign { value, .. } => Some(value),
                _ => None,
            })
            .any(|value| {
                matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Div, .. }) && is_narrow_float(value.ty, types)
            });
        assert!(narrow_quotient, "the division result stays a narrow float value");

        // The premature-narrowing shape is gone: no narrow-float-typed value
        // materializes an unrounded threshold constant for the comparison to read.
        let unrounded_temps = program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                radix_mir::MirStatementKind::Assign { value, .. } => Some(value),
                _ => None,
            })
            .filter(|value| {
                matches!(
                    &value.kind,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(threshold)))
                        if *threshold == 0.33333334
                ) && is_narrow_float(value.ty, types)
            })
            .count();
        assert_eq!(unrounded_temps, 0, "no narrow cell stores the unrounded threshold");
    });
}

/// The paired store control: `optional-f32-payload.fab` stores `16777217.0`
/// into an `f32` cell and an `f32 ∪ none` payload, values binary32 cannot
/// hold exactly, so those literals round directly to `16777216.0` and still
/// materialize at the payload width.
#[test]
fn float_literal_stores_keep_the_rounding_cell() {
    with_lowered_case(PAYLOAD_CASE, |program, types| {
        let payload_temps = program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                radix_mir::MirStatementKind::Assign { value, .. } => Some(value),
                _ => None,
            })
            .filter(|value| {
                matches!(
                    &value.kind,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(stored)))
                        if *stored == 16777216.0
                ) && is_narrow_float(value.ty, types)
            })
            .count();
        assert!(
            payload_temps >= 2,
            "the direct and optional-payload stores keep their f32 cells"
        );
    });
}

/// Saturation bounds must be stored at f32 width before exact comparison.
#[test]
fn saturation_fixture_compares_width_rounded_bounds() {
    const CASE: &str = include_str!("../../../../corpus/reference/type/trapping/policy-float-saturation.fab");
    with_lowered_case(CASE, |program, _| {
        let unrounded_bound = 3.4028235e38_f64;
        assert_ne!(unrounded_bound, f64::from(f32::MAX));
        let mut comparisons = 0;
        for (op, lhs, rhs) in binary_operands(program) {
            if op == MirBinOp::Eq {
                comparisons += 1;
                for operand in [lhs, rhs] {
                    assert!(
                        !matches!(operand, MirOperand::Constant(MirConstant::Float(value)) if value.abs() == unrounded_bound),
                        "the decimal bound must be stored at f32 width, not compared as an exact literal"
                    );
                }
            }
        }
        assert_eq!(comparisons, 6, "all saturation checks reach MIR");
    });
}
