//! The comma-head nest ruling, proven from the ruled corpus cases.
//!
//! Operator ruling 2026-12-03 (option A): a comma-separated `for` head is a nest of
//! loops, so each clause's bounds and step are evaluated and validated at that
//! clause's loop entry, once per enclosing iteration, and never when an earlier
//! axis is empty. These tests drive the three ruled cases from
//! `corpus/reference/concept/range-head-sugar-en/` through parse, semantic
//! analysis, and MIR lowering, and pin the structural consequence: the
//! later-clause head evaluation lives inside the outer loop's cycle, not ahead
//! of it, and the later-axis step trap fires from that nested head.

use super::*;
use radix_hir::LibraryRegistry;
use radix_mir::MirFunction;
use radix_mir::MirProgram;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

const EMPTY_OUTER_CASE: &str =
    include_str!("../../../../corpus/reference/concept/range-head-sugar-en/empty-outer-skips-inner-step.fab");
const ENTERED_OUTER_CASE: &str =
    include_str!("../../../../corpus/reference/concept/range-head-sugar-en/nested-range-entry-per-iteration.fab");
const STEP_TRAP_CASE: &str =
    include_str!("../../../../corpus/reference/concept/range-head-sugar-en/invalid-product-step.fab");

fn faber_section(case: &str) -> &str {
    let source = case
        .split_once("+++ faber\n")
        .expect("case carries a faber section")
        .1;
    source.split_once("\n+++ ").map_or(source, |(body, _)| body)
}

/// One ruled case lowered through the real pipeline: parse, analysis, MIR lowering.
fn with_lowered_case<R>(case: &str, inspect: impl FnOnce(&radix_mir::MirProgram, &Interner) -> R) -> R {
    let source = faber_section(case);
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
    inspect(&program, &lowered.interner)
}

/// Whether `target` is reachable from `start` over terminator successors.
fn reaches(function: &MirFunction, start: usize, target: usize) -> bool {
    let mut seen = vec![false; function.blocks.len()];
    let mut work = vec![start];
    seen[start] = true;
    while let Some(index) = work.pop() {
        if index == target {
            return true;
        }
        for successor in radix_mir::visit::terminator_successors(&function.blocks[index].terminator.kind) {
            let next = usize::try_from(successor.0).expect("block id fits usize");
            if next < function.blocks.len() && !seen[next] {
                seen[next] = true;
                work.push(next);
            }
        }
    }
    false
}

/// Reachability with one block removed, for dominance checks.
fn reaches_without(function: &MirFunction, start: usize, target: usize, excluded: usize) -> bool {
    let mut seen = vec![false; function.blocks.len()];
    let mut work = vec![start];
    while let Some(index) = work.pop() {
        if index == excluded || seen[index] {
            continue;
        }
        if index == target {
            return true;
        }
        seen[index] = true;
        work.extend(
            radix_mir::visit::terminator_successors(&function.blocks[index].terminator.kind)
                .into_iter()
                .map(|id| id.0 as usize),
        );
    }
    false
}

/// The first loop guard is reached from entry; its true edge enters the outer
/// body, and its latch returns to that same guard after the inner loop.
fn assert_outer_nest(function: &MirFunction, heads: &[usize], bound: i64) {
    let MirTerminatorKind::Goto(guard) = function.blocks[0].terminator.kind else {
        panic!("entry must go to the outer range guard");
    };
    let guard = guard.0 as usize;
    let MirTerminatorKind::Branch { condition: MirOperand::Temp(test), then_block, else_block } =
        function.blocks[guard].terminator.kind
    else {
        panic!("outer guard must branch")
    };
    let (index_local, bound_local) = function.blocks[guard]
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            MirStatementKind::Assign {
                place: MirPlace { base: MirPlaceBase::Temp(temp), .. },
                value:
                    MirValue {
                        kind:
                            MirValueKind::Binary {
                                op: MirBinOp::Lt,
                                lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(index), .. }),
                                rhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(bound), .. }),
                            },
                        ..
                    },
            } if *temp == test => Some((*index, *bound)),
            _ => None,
        })
        .expect("outer exclusive range guard compares its index and bound");
    for (local, expected) in [(index_local, 0), (bound_local, bound)] {
        assert!(
            function.blocks[0]
                .statements
                .iter()
                .any(|stmt| matches!(&stmt.kind,
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Local(id), .. },
                value: MirValue { kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(value))), .. } }
                if *id == local && *value == expected)),
            "outer range index and bound initialized at entry"
        );
    }
    let entered = then_block.0 as usize;
    let exit = else_block.0 as usize;
    let latches: Vec<_> = function
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(index, block)| {
            matches!(block.terminator.kind, MirTerminatorKind::Goto(id) if id.0 as usize == guard && index != 0)
                .then_some(index)
        })
        .collect();
    assert_eq!(latches.len(), 1, "one outer back edge");
    let latch = latches[0];
    assert!(
        function.blocks[latch]
            .statements
            .iter()
            .any(|stmt| matches!(&stmt.kind,
        MirStatementKind::Assign { value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Add,
            lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), .. }), .. }, .. }, .. }
            if *local == index_local)),
        "outer latch advances the guarded index"
    );
    assert!(reaches(function, entered, latch));
    for &head in heads {
        assert!(reaches(function, entered, head), "entered branch reaches head");
        assert!(!reaches_without(function, 0, head, entered), "entered branch dominates head");
        assert!(
            !reaches_without(function, exit, head, guard),
            "exit cannot reach head without a new guard"
        );
        assert!(reaches(function, head, latch), "head reaches outer latch");
        assert!(reaches(function, latch, head), "outer back edge revisits head");
    }
}

/// The single lowered function that carries the head calls (these cases lower
/// to one function; picking by content keeps the test honest if that changes).
fn function_with_head_calls(program: &MirProgram) -> &MirFunction {
    program
        .functions
        .iter()
        .find(|function| {
            function.blocks.iter().any(|block| {
                block
                    .statements
                    .iter()
                    .any(|statement| matches!(statement.kind, MirStatementKind::Call { .. }))
            })
        })
        .or_else(|| program.functions.first())
        .expect("a lowered function carries the program")
}

/// Call blocks for the authored bound and stride functions, in statement order.
fn head_calls(function: &MirFunction) -> Vec<(usize, MirPlace)> {
    function
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(index, block)| {
            block
                .statements
                .iter()
                .filter_map(move |statement| match &statement.kind {
                    MirStatementKind::Call { destination: Some(place), .. } => Some((index, place.clone())),
                    _ => None,
                })
        })
        .collect()
}

fn assert_nested_calls(function: &MirFunction, bound: i64) -> Vec<(usize, MirPlace)> {
    let calls = head_calls(function);
    assert_eq!(calls.len(), 2, "bound and stride calls");
    assert_outer_nest(function, &calls.iter().map(|(index, _)| *index).collect::<Vec<_>>(), bound);
    calls
}

#[test]
fn empty_outer_case_keeps_the_inner_head_inside_the_outer_loop() {
    with_lowered_case(EMPTY_OUTER_CASE, |program, _| {
        assert_nested_calls(function_with_head_calls(program), 0);
    });
}

#[test]
fn entered_outer_case_evaluates_the_inner_head_per_enclosing_iteration() {
    with_lowered_case(ENTERED_OUTER_CASE, |program, _| {
        assert_nested_calls(function_with_head_calls(program), 2);
    });
}

#[test]
fn step_trap_case_traps_from_the_nested_inner_head() {
    with_lowered_case(STEP_TRAP_CASE, |program, interner| {
        let function = function_with_head_calls(program);
        let calls = assert_nested_calls(function, 2);
        let (head, stride_result) = &calls[1];
        let MirPlaceBase::Temp(stride_temp) = stride_result.base else {
            panic!("stride result is a temporary")
        };
        let block = &function.blocks[*head];
        let stride_local = block
            .statements
            .iter()
            .find_map(|statement| match &statement.kind {
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Local(local), .. },
                    value: MirValue { kind: MirValueKind::Operand(MirOperand::Temp(temp)), .. },
                } if *temp == stride_temp => Some(*local),
                _ => None,
            })
            .expect("stride result stored in step local");
        let MirTerminatorKind::Branch { condition: MirOperand::Temp(test), then_block, else_block } =
            block.terminator.kind
        else {
            panic!("step check must branch")
        };
        assert!(
            block
                .statements
                .iter()
                .any(|statement| matches!(&statement.kind,
            MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(temp), .. },
                value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Gt,
                    lhs: MirOperand::Place(MirPlace { base: MirPlaceBase::Local(local), .. }),
                    rhs: MirOperand::Constant(MirConstant::Int(0)) }, .. } }
                if *temp == test && *local == stride_local)),
            "stride must be checked > 0"
        );
        let trap = &function.blocks[else_block.0 as usize];
        assert!(trap.statements.iter().any(|statement| matches!(&statement.kind,
            MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, args, .. }, .. }
                if matches!(args.as_slice(), [MirOperand::Constant(MirConstant::String(symbol))]
                    if interner.resolve(*symbol) == radix_runtime_contract::trap::text::RANGE_STEP)
        )), "nonpositive stride must panic with the range-step diagnostic");
        assert!(matches!(trap.terminator.kind, MirTerminatorKind::Unreachable));
        assert_ne!(then_block, else_block);
    });
}
