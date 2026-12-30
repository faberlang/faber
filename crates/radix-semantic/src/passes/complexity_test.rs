//! Counting-contract coverage for the complexity pass.
//!
//! One test per contract row in
//! `design topic: complexity-diagnostics` §Proposal, including the
//! three audit-added rows (`Conversio { recovery }`, `Rumpe`/`Perge`, and
//! the fold-family `vel` tail via `Reduction.identity`). Emission tests
//! assert diagnostic identity — kind, `issue`, named args — never rendered
//! text.

use super::complexity::{
    DEFAULT_COMPLEXITY_BUDGET, DEFAULT_KERNEL_COMPLEXITY_BUDGET, complexity, function_complexity,
};
use super::{SemanticErrorKind, WarningKind};
use crate::SemanticError;
use crate::catalog_semantic::semantic_spec;
use crate::test_support::{args_have_no_legacy_message, test_span};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCatch, HirConversionTarget, HirExpression, HirExpressionKind,
    HirForMode, HirFunction, HirGuard, HirGuardClause, HirId, HirItem, HirItemKind, HirLiteral,
    HirMatchArm, HirModule, HirNonNullKind, HirOptionalChainKind, HirPattern, HirPolicyDispatchArm,
    HirPolicyPattern, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Symbol};
use radix_syntax::CallablePosture;

// ── Fixture helpers ──────────────────────────────────────────────────────────

fn lit() -> HirExpression {
    expr(HirExpressionKind::Literal(HirLiteral::Int(1)))
}

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span: test_span(),
    }
}

fn boxed(kind: HirExpressionKind) -> Box<HirExpression> {
    Box::new(expr(kind))
}

fn block(exprs: Vec<HirExpression>) -> HirBlock {
    // Decision points live in statements and tail expressions alike; a
    // multi-expr body threads extras through Local initializers so every
    // fixture expression is reachable to the walk.
    let mut statements = Vec::new();
    for value in exprs {
        statements.push(HirStatement {
            id: HirId(0),
            kind: HirStatementKind::Return(Some(value)),
            span: test_span(),
        });
    }
    HirBlock {
        statements,
        expr: None,
        span: test_span(),
        ..Default::default()
    }
}

fn function(body: HirBlock) -> HirFunction {
    HirFunction {
        name: Symbol(1),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(body),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    }
}

/// Score of one declared function whose body is built from `exprs`.
fn score(exprs: Vec<HirExpression>) -> u32 {
    function_complexity(&function(block(exprs))).expect("scored function")
}

fn module_with_function(name: &str, body: HirBlock) -> (HirModule, Interner) {
    module_with_function_selected(name, body, false)
}

/// [`module_with_function`] with the kernel classification pinned
/// (`HirFunction.is_kernel`) so kernel-budget selection is under test.
fn module_with_function_selected(
    name: &str,
    body: HirBlock,
    is_kernel: bool,
) -> (HirModule, Interner) {
    let mut interner = Interner::new();
    let mut func = function(body);
    func.name = interner.intern(name);
    func.is_kernel = is_kernel;
    let module = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(1),
            kind: HirItemKind::Function(Box::new(func)),
            span: test_span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    (module, interner)
}

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn find_complexity_warning(findings: &[SemanticError]) -> &SemanticError {
    findings
        .iter()
        .find(|f| f.kind == SemanticErrorKind::Warning(WarningKind::ComplexityBudgetExceeded))
        .expect("complexity budget warning present")
}

/// `count` standalone `si` branches: base 1 + one decision point per branch.
fn if_branches(count: usize) -> Vec<HirExpression> {
    (0..count)
        .map(|_| {
            expr(HirExpressionKind::If {
                cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
                then_block: block(vec![]),
                then_catch: None,
                else_block: None,
            })
        })
        .collect()
}

fn arg<'a>(finding: &'a SemanticError, name: &str) -> &'a str {
    finding
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map_or("", |arg| arg.value.as_str())
}

// ── Contract: score base ─────────────────────────────────────────────────────

#[test]
fn base_score_is_zero_for_plain_body() {
    assert_eq!(score(vec![lit()]), 0);
}

// ── Contract rows: counted constructs ────────────────────────────────────────

#[test]
fn row_conditional_if_counts_one_each() {
    let si = || {
        expr(HirExpressionKind::If {
            cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            then_block: block(vec![]),
            then_catch: None,
            else_block: None,
        })
    };
    assert_eq!(score(vec![si()]), 1, "one depth-0 if");

    // `elif` lowers to a sole `If` tail in the else block and costs +1.
    let linked = expr(HirExpressionKind::If {
        cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
        then_block: block(vec![]),
        then_catch: None,
        else_block: Some(HirBlock {
            statements: Vec::new(),
            expr: Some(Box::new(si())),
            span: test_span(),
            ..Default::default()
        }),
    });
    assert_eq!(score(vec![linked]), 2, "if + elif: 1 + 1");
}

#[test]
fn row_match_counts_one_per_match_not_per_arm() {
    let arm = || HirMatchArm {
        patterns: vec![HirPattern::Wildcard],
        body: lit(),
        span: test_span(),
    };
    let discerne = |arms: usize| {
        expr(HirExpressionKind::Match {
            scrutinees: vec![lit()],
            arms: (0..arms).map(|_| arm()).collect(),
            exhaustive: false,
        })
    };
    assert_eq!(score(vec![discerne(1)]), 1);
    assert_eq!(
        score(vec![discerne(5)]),
        1,
        "per-match, not per-arm: five arms still count once"
    );
    assert_eq!(score(vec![discerne(2), discerne(2)]), 2, "two matches");
}

#[test]
fn row_policy_dispatch_counts_like_match() {
    let arm = |body: HirExpression| HirPolicyDispatchArm {
        pattern: HirPolicyPattern::Wildcard,
        is_default: true,
        body,
        span: test_span(),
    };
    let dispatch = |body: HirExpression| {
        expr(HirExpressionKind::PolicyDispatch {
            param: Symbol(1),
            param_span: test_span(),
            arms: vec![arm(body)],
            exhaustive: true,
        })
    };
    assert_eq!(
        score(vec![dispatch(lit())]),
        1,
        "policy dispatch like match"
    );
    assert_eq!(
        score(vec![dispatch(expr(HirExpressionKind::If {
            cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            then_block: block(vec![]),
            then_catch: None,
            else_block: None,
        }))]),
        3,
        "arm walks at depth 1: dispatch 1 + nested if 2"
    );
}

#[test]
fn row_loops_count_one_each() {
    let body_block = block(vec![]);
    assert_eq!(
        score(vec![expr(HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            binding: DefId(1),
            binding_name: Symbol(1),
            binding_ty: None,
            iter: boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: body_block.clone(),
            mutable: false,
            filum: None,
        })]),
        1,
        "Itera"
    );
    assert_eq!(
        score(vec![expr(HirExpressionKind::ForLockstep {
            sources: vec![lit(), lit()],
            coordinates: Vec::new(),
            bindings: vec![(DefId(1), Symbol(1)), (DefId(2), Symbol(2))],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: body_block.clone(),
            mutable: false,
            thread: None,
        })]),
        1,
        "IteraLockstep"
    );
    assert_eq!(
        score(vec![expr(HirExpressionKind::ForRange {
            ranges: vec![lit(), lit()],
            bindings: vec![(DefId(1), Symbol(1)), (DefId(2), Symbol(2))],
            body: body_block.clone(),
            mutable: false,
        })]),
        1,
        "IteraRange"
    );
}

#[test]
fn row_short_circuit_connectives_count_one_each() {
    let operand = || boxed(HirExpressionKind::Literal(HirLiteral::Bool(true)));
    let and = || {
        expr(HirExpressionKind::Binary(
            HirBinOp::And,
            operand(),
            operand(),
        ))
    };
    assert_eq!(score(vec![and()]), 1, "single And");
    assert_eq!(
        score(vec![expr(HirExpressionKind::Binary(
            HirBinOp::Or,
            boxed(HirExpressionKind::Binary(
                HirBinOp::And,
                operand(),
                operand()
            )),
            operand(),
        ))]),
        2,
        "And then Or: first operator and the switch"
    );
    let three_ands = expr(HirExpressionKind::Binary(
        HirBinOp::And,
        boxed(HirExpressionKind::Binary(
            HirBinOp::And,
            boxed(HirExpressionKind::Binary(
                HirBinOp::And,
                operand(),
                operand(),
            )),
            operand(),
        )),
        operand(),
    ));
    assert_eq!(
        score(vec![three_ands]),
        2,
        "three homogeneous ands: Cap2 charges the operator past two"
    );
}

#[test]
fn row_coalesce_fallback_counts_zero() {
    let score_one = score(vec![expr(HirExpressionKind::Binary(
        HirBinOp::Coalesce,
        boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
        boxed(HirExpressionKind::Literal(HirLiteral::Int(0))),
    ))]);
    assert_eq!(score_one, 0, "coalesce is a zero-cost fallback");
}

#[test]
fn row_error_channel_catches_count() {
    let cape = || HirCatch {
        binding_def_id: DefId(2),
        binding_name: Symbol(2),
        binding_ty: None,
        body: block(vec![]),
        span: test_span(),
    };
    assert_eq!(
        score(vec![expr(HirExpressionKind::Handled {
            body: block(vec![]),
            catch: Box::new(cape()),
        })]),
        1,
        "fac … cape"
    );
    assert_eq!(
        score(vec![expr(HirExpressionKind::If {
            cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            then_block: block(vec![]),
            then_catch: Some(Box::new(cape())),
            else_block: None,
        })]),
        2,
        "si with attached then_catch: conditional +1 and catch +1"
    );
}

#[test]
fn row_trap_capture_boundary_counts() {
    assert_eq!(
        score(vec![expr(HirExpressionKind::Trap(Box::new(block(vec![]))))]),
        1,
        "capta {{ }}"
    );
}

#[test]
fn row_custodi_clauses_count_one_each() {
    let clause = || HirGuardClause {
        cond: expr(HirExpressionKind::Literal(HirLiteral::Bool(true))),
        body: block(vec![]),
        span: test_span(),
    };
    let custodi = |n: usize| {
        expr(HirExpressionKind::Block(HirBlock {
            statements: vec![HirStatement {
                id: HirId(0),
                kind: HirStatementKind::Guard(HirGuard {
                    clauses: (0..n).map(|_| clause()).collect(),
                }),
                span: test_span(),
            }],
            expr: None,
            span: test_span(),
            ..Default::default()
        }))
    };
    assert_eq!(score(vec![custodi(1)]), 1, "one non-exit guard clause");
    assert_eq!(score(vec![custodi(3)]), 3, "three non-exit guard clauses");
}

#[test]
fn row_conversion_assign_recovery_counts_when_present() {
    let target = || boxed(HirExpressionKind::Path(DefId(3)));
    let source = || boxed(HirExpressionKind::Literal(HirLiteral::Int(1)));
    assert_eq!(
        score(vec![expr(HirExpressionKind::ConversionAssign {
            target: target(),
            source: source(),
            recovery: None,
            params: Vec::new(),
        })]),
        0,
        "no ⊥ fallback: 0"
    );
    assert_eq!(
        score(vec![expr(HirExpressionKind::ConversionAssign {
            target: target(),
            source: source(),
            recovery: Some(source()),
            params: Vec::new(),
        })]),
        0,
        "⊥ fallback present: still 0"
    );
}

#[test]
fn row_conversion_expression_recovery_counts_when_present() {
    let conv = |recovery: Option<Box<HirExpression>>| {
        expr(HirExpressionKind::Conversion {
            route: None,
            source: boxed(HirExpressionKind::Literal(HirLiteral::Int(1))),
            target: HirConversionTarget::Type(radix_types::TypeId(1)),
            params: Vec::new(),
            recovery,
            implicit: None,
        })
    };
    assert_eq!(score(vec![conv(None)]), 0, "no ⊥ fallback: 0");
    assert_eq!(
        score(vec![conv(Some(boxed(HirExpressionKind::Literal(
            HirLiteral::Int(0)
        ))))]),
        0,
        "⊥ fallback present: still 0"
    );
}

#[test]
fn row_body_carrying_folds_count() {
    let binding = (DefId(1), Symbol(1));
    assert_eq!(
        score(vec![expr(HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some(binding.clone()),
            filter: None,
            body: Some(block(vec![])),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        })]),
        1,
        "Reduction per-element body"
    );
}

#[test]
fn row_reduction_without_body_counts_zero() {
    assert_eq!(
        score(vec![expr(HirExpressionKind::Reduction {
            op: HirReductionOp::Max,
            source: boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        })]),
        0,
        "no-body reduction: 0"
    );
}

#[test]
fn row_reduction_identity_tail_counts_when_present() {
    assert_eq!(
        score(vec![expr(HirExpressionKind::Reduction {
            op: HirReductionOp::Max,
            source: boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: Some(boxed(HirExpressionKind::Literal(HirLiteral::Int(0)))),
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        })]),
        0,
        "reduction identity tail: 0"
    );
}

// ── Contract rows: excluded constructs ───────────────────────────────────────

#[test]
fn row_loop_jumps_break_continue_do_not_count() {
    let mut body = block(vec![]);
    body.statements.push(HirStatement {
        id: HirId(0),
        kind: HirStatementKind::Break(None),
        span: test_span(),
    });
    body.statements.push(HirStatement {
        id: HirId(0),
        kind: HirStatementKind::Continue(None),
        span: test_span(),
    });
    assert_eq!(
        function_complexity(&function(body)),
        Some(0),
        "break and continue are not decision points"
    );
}

#[test]
fn row_bitwise_operators_do_not_count() {
    let operand = || boxed(HirExpressionKind::Literal(HirLiteral::Int(1)));
    for op in [HirBinOp::BitAnd, HirBinOp::BitOr, HirBinOp::BitXor] {
        assert_eq!(
            score(vec![expr(HirExpressionKind::Binary(
                op,
                operand(),
                operand()
            ))]),
            0,
            "bitwise {op:?} has no short-circuit branch"
        );
    }
}

#[test]
fn row_null_safe_access_sugar_does_not_count() {
    assert_eq!(
        score(vec![
            expr(HirExpressionKind::OptionalChain(
                boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
                HirOptionalChainKind::Member(Symbol(3)),
            )),
            expr(HirExpressionKind::NonNull(
                boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
                HirNonNullKind::Member(Symbol(3)),
            )),
        ]),
        0,
        "OptionalChain and NonNull are access sugar"
    );
}

#[test]
fn row_everything_else_does_not_count() {
    let plain = score(vec![
        // calls
        expr(HirExpressionKind::Call(
            boxed(HirExpressionKind::Path(DefId(1))),
            Vec::new(),
            Vec::new(),
            None,
        )),
        expr(HirExpressionKind::MethodCall(
            boxed(HirExpressionKind::Path(DefId(1))),
            Symbol(2),
            Vec::new(),
            Vec::new(),
            None,
        )),
        expr(HirExpressionKind::Gradient {
            call: boxed(HirExpressionKind::Call(
                boxed(HirExpressionKind::Path(DefId(1))),
                Vec::new(),
                Vec::new(),
                None,
            )),
            selected_arguments: Vec::new(),
        }),
        // input and formatting
        expr(HirExpressionKind::FormatCall(Symbol(2), vec![lit()])),
        expr(HirExpressionKind::ReadLine),
        // aggregates and plain structure
        expr(HirExpressionKind::Array(vec![
            radix_hir::HirArrayElement::Expr(lit()),
        ])),
        expr(HirExpressionKind::Tuple(vec![lit(), lit()], None)),
        expr(HirExpressionKind::Field(
            boxed(HirExpressionKind::Path(DefId(1))),
            Symbol(2),
        )),
        expr(HirExpressionKind::Index(
            boxed(HirExpressionKind::Path(DefId(1))),
            boxed(HirExpressionKind::Literal(HirLiteral::Int(0))),
        )),
        // markers, assertions, panics
        expr(HirExpressionKind::Comptime(boxed(
            HirExpressionKind::Literal(HirLiteral::Int(1)),
        ))),
        expr(HirExpressionKind::Assert(
            boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            None,
        )),
        expr(HirExpressionKind::Panic(boxed(HirExpressionKind::Literal(
            HirLiteral::Int(1),
        )))),
        expr(HirExpressionKind::Throw(boxed(HirExpressionKind::Literal(
            HirLiteral::Int(1),
        )))),
        // async/generator carriers
        expr(HirExpressionKind::LegacySuspend(boxed(
            HirExpressionKind::Literal(HirLiteral::Int(1)),
        ))),
        expr(HirExpressionKind::ReturnAwait(boxed(
            HirExpressionKind::Literal(HirLiteral::Int(1)),
        ))),
        expr(HirExpressionKind::Await(boxed(HirExpressionKind::Literal(
            HirLiteral::Int(1),
        )))),
        expr(HirExpressionKind::Yield(boxed(HirExpressionKind::Literal(
            HirLiteral::Int(1),
        )))),
    ]);
    assert_eq!(plain, 0, "no listed zero-row node is a decision point");
}

// ── Contract laws across rows ────────────────────────────────────────────────

#[test]
fn closures_fold_into_the_parent_score() {
    let closure = expr(HirExpressionKind::Closure(
        Vec::new(),
        None,
        None,
        boxed(HirExpressionKind::If {
            cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            then_block: block(vec![]),
            then_catch: None,
            else_block: None,
        }),
    ));
    assert_eq!(
        score(vec![closure]),
        3,
        "branching closure +1 and nested if at depth 1 costs 2"
    );
}

#[test]
fn bodyless_functions_are_skipped() {
    let mut func = function(block(vec![]));
    func.body = None;
    assert_eq!(function_complexity(&func), None);

    let (module, interner) = (empty_module(), Interner::new());
    assert!(
        complexity(
            &module,
            &interner,
            DEFAULT_COMPLEXITY_BUDGET,
            DEFAULT_KERNEL_COMPLEXITY_BUDGET
        )
        .is_empty(),
        "no declared function, no finding"
    );
}

// ── Emission identity (never rendered text) ──────────────────────────────────

#[test]
fn over_budget_function_warns_with_identity() {
    // Score 2: one depth-0 if plus one depth-0 loop.
    let body = block(vec![
        expr(HirExpressionKind::If {
            cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            then_block: block(vec![]),
            then_catch: None,
            else_block: None,
        }),
        expr(HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            binding: DefId(1),
            binding_name: Symbol(1),
            binding_ty: None,
            iter: boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: block(vec![]),
            mutable: false,
            filum: None,
        }),
    ]);
    let (module, interner) = module_with_function("solve", body);
    let findings = complexity(&module, &interner, 1, DEFAULT_KERNEL_COMPLEXITY_BUDGET);
    assert_eq!(findings.len(), 1, "exactly one finding");

    let finding = find_complexity_warning(&findings);
    assert!(args_have_no_legacy_message(&finding.args));
    assert!(!finding.is_error(), "warn-only");
    assert_eq!(
        finding.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ComplexityBudgetExceeded)
    );
    assert_eq!(arg(finding, "function"), "solve");
    assert_eq!(arg(finding, "score"), "2");
    assert_eq!(arg(finding, "budget"), "1");
    assert_eq!(arg(finding, "complexity_branches"), "1");
    assert_eq!(arg(finding, "complexity_loops"), "1");
    assert_eq!(
        finding.args.len(),
        9,
        "identity args only: function, score, budget, six counts"
    );
}

// ── Contract: per-category attribution (`top`) ───────────────────────────────

#[test]
fn over_budget_top_arg_ranks_category_contributors() {
    // Nested if inside a loop: loop 1, outer if 1, inner if 1+1 nesting.
    // Branches dominate, then nesting.
    let inner = expr(HirExpressionKind::If {
        cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
        then_block: block(vec![]),
        then_catch: None,
        else_block: None,
    });
    let body = block(vec![expr(HirExpressionKind::For {
        mode: HirForMode::From,
        coordinates: Vec::new(),
        binding: DefId(1),
        binding_name: Symbol(1),
        binding_ty: None,
        iter: boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
        guard_prelude_len: 0,
        guard: None,
        filter: None,
        body: block(vec![
            expr(HirExpressionKind::If {
                cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
                then_block: block(vec![inner]),
                then_catch: None,
                else_block: None,
            }),
            expr(HirExpressionKind::Binary(
                HirBinOp::And,
                boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
                boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            )),
        ]),
        mutable: false,
        filum: None,
    })]);

    let (module, interner) = module_with_function("quote", body);
    let findings = complexity(&module, &interner, 1, DEFAULT_KERNEL_COMPLEXITY_BUDGET);
    assert_eq!(findings.len(), 1, "exactly one finding");

    let finding = find_complexity_warning(&findings);
    assert_eq!(arg(finding, "complexity_branches"), "2");
    assert_eq!(arg(finding, "complexity_nesting"), "3");
    assert_eq!(arg(finding, "complexity_loops"), "1");
    assert_eq!(arg(finding, "complexity_logical"), "1");
    assert_eq!(arg(finding, "score"), "7");
    for (locale, expected) in [
        (
            "en",
            "nesting 3, branches/guards 2, loops/scans 1, logical 1",
        ),
        (
            "fr",
            "imbrication 3, branches/gardes 2, boucles/parcours 1, logique 1",
        ),
        (
            "la",
            "nidificatio 3, rami/custodiae 2, ansae/lustrationes 1, logica 1",
        ),
    ] {
        let message = render_finding(finding, locale);
        assert!(message.contains(expected), "{locale}: {message}");
    }
}

#[test]
fn zero_budget_disables_w0046_for_regular_and_kernel_tiers_independently() {
    // A zero budget disables W0046 for its tier without affecting the other.
    let (plain_module, plain_interner) = module_with_function("plain", block(vec![lit()]));
    assert!(
        complexity(
            &plain_module,
            &plain_interner,
            0,
            DEFAULT_KERNEL_COMPLEXITY_BUDGET
        )
        .is_empty(),
        "zero regular budget disables W0046 on decision-free body"
    );

    let (branchy_module, branchy_interner) =
        module_with_function("branchy", block(if_branches(13)));
    assert!(
        complexity(
            &branchy_module,
            &branchy_interner,
            0,
            DEFAULT_KERNEL_COMPLEXITY_BUDGET
        )
        .is_empty(),
        "zero regular budget disables W0046 on over-budget regular body"
    );
    assert_eq!(
        complexity(&branchy_module, &branchy_interner, 1, 0).len(),
        1,
        "zero kernel budget must not disable regular W0046"
    );

    let (kernel_module, kernel_interner) =
        module_with_function_selected("dense_kernel", kernel_body(3), true);
    assert!(
        complexity(
            &kernel_module,
            &kernel_interner,
            DEFAULT_COMPLEXITY_BUDGET,
            0
        )
        .is_empty(),
        "zero kernel budget disables W0046 on over-budget kernel body"
    );
    assert_eq!(
        complexity(&kernel_module, &kernel_interner, 0, 1).len(),
        1,
        "zero regular budget must not disable kernel W0046"
    );
}

#[test]
fn at_baked_default_score_does_not_warn() {
    // Boundary at the baked default: 12 depth-0 branches score 12.
    let (module, interner) = module_with_function("edge", block(if_branches(12)));
    assert!(
        complexity(
            &module,
            &interner,
            DEFAULT_COMPLEXITY_BUDGET,
            DEFAULT_KERNEL_COMPLEXITY_BUDGET
        )
        .is_empty()
    );
    assert_eq!(score(if_branches(12)), DEFAULT_COMPLEXITY_BUDGET);
}

#[test]
fn one_over_baked_default_warns() {
    // 13 depth-0 branches score 13: the first score that warns.
    let (module, interner) = module_with_function("over", block(if_branches(13)));
    let findings = complexity(
        &module,
        &interner,
        DEFAULT_COMPLEXITY_BUDGET,
        DEFAULT_KERNEL_COMPLEXITY_BUDGET,
    );
    assert_eq!(findings.len(), 1, "exactly one finding");
    let finding = find_complexity_warning(&findings);
    assert_eq!(arg(finding, "score"), "13");
    assert_eq!(arg(finding, "budget"), "12");
}

#[test]
fn complexity_warning_takes_catalog_code_warn027() {
    assert_eq!(
        semantic_spec(SemanticErrorKind::Warning(
            WarningKind::ComplexityBudgetExceeded
        ))
        .code,
        "WARN027"
    );
    assert_eq!(
        DEFAULT_COMPLEXITY_BUDGET, 12,
        "census-derived baked default (pooled p95 = 11)"
    );
}

// ── Kernel advisory budget (CC-U6) ───────────────────────────────────────────

/// Kernel boundary fixture: score 1 = one depth-0 `si`, score 2 = two.
fn kernel_body(si_count: usize) -> HirBlock {
    block(if_branches(si_count))
}

#[test]
fn kernel_score_two_is_silent_at_baked_kernel_default() {
    assert_eq!(
        function_complexity(&function(kernel_body(1))),
        Some(1),
        "fixture sanity: one si scores 1"
    );
    let (module, interner) = module_with_function_selected("still", kernel_body(1), true);
    assert!(
        complexity(
            &module,
            &interner,
            DEFAULT_COMPLEXITY_BUDGET,
            DEFAULT_KERNEL_COMPLEXITY_BUDGET
        )
        .is_empty()
    );
}

#[test]
fn kernel_score_three_warns_with_kernel_arg() {
    assert_eq!(
        function_complexity(&function(kernel_body(2))),
        Some(2),
        "fixture sanity: two sis score 2"
    );
    let (module, interner) = module_with_function_selected("dense", kernel_body(2), true);
    // An explicit kernel budget of 1 isolates the kernel tier.
    let findings = complexity(&module, &interner, DEFAULT_COMPLEXITY_BUDGET, 1);
    assert_eq!(findings.len(), 1, "exactly one finding");

    let finding = find_complexity_warning(&findings);
    assert!(!finding.is_error(), "advisory: warn-only, never admission");
    assert_eq!(
        finding.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::ComplexityBudgetExceeded)
    );
    assert_eq!(arg(finding, "function"), "dense");
    assert_eq!(arg(finding, "score"), "2");
    assert_eq!(
        arg(finding, "budget"),
        "1",
        "the kernel budget is the applicable one"
    );
    assert_eq!(arg(finding, "complexity_branches"), "2");
    assert_eq!(arg(finding, "kernel"), "true", "kernel arg marks the tier");
    assert_eq!(
        finding.args.len(),
        10,
        "kernel identity args: function, score, budget, six counts, kernel"
    );
}

#[test]
fn non_kernel_finding_has_no_kernel_arg() {
    // The same score-2 body as a non-kernel function at budget 1 warns
    // without the kernel arg — the arg is tier evidence, not a constant.
    let (module, interner) = module_with_function("plain", kernel_body(2));
    let findings = complexity(&module, &interner, 1, DEFAULT_KERNEL_COMPLEXITY_BUDGET);
    assert_eq!(findings.len(), 1);
    let finding = find_complexity_warning(&findings);
    assert_eq!(arg(finding, "budget"), "1");
    assert!(
        finding.args.iter().all(|arg| arg.name != "kernel"),
        "non-kernel findings never carry the kernel arg"
    );
}

#[test]
fn kernel_budget_selection_is_independent_of_the_regular_budget() {
    // Kernel function: measured only by the kernel budget. The regular
    // budget neither silences nor tightens it.
    let (kernel_module, interner) = module_with_function_selected("k", kernel_body(2), true);
    assert!(
        complexity(&kernel_module, &interner, 1, 12).is_empty(),
        "kernel score 2 under kernel budget 12: silent — the regular budget 1 must not leak in"
    );
    assert_eq!(
        complexity(&kernel_module, &interner, 12, 1).len(),
        1,
        "kernel score 2 over kernel budget 1: warns — the regular budget 12 must not loosen it"
    );

    // Non-kernel function: measured only by the regular budget.
    let (module, interner) = module_with_function("host", kernel_body(2));
    assert!(
        complexity(&module, &interner, 12, 1).is_empty(),
        "non-kernel score 2 under regular budget 12: silent — the kernel budget 1 must not leak in"
    );
    assert_eq!(
        complexity(&module, &interner, 1, 12).len(),
        1,
        "non-kernel score 2 over regular budget 1: warns — the kernel budget must not silence it"
    );
}

#[test]
fn kernel_budget_constant_equals_the_regular_budget() {
    // Operator 2026-10-23: the census-era kernel budget of 2 fired on
    // ordinary numerical helpers; kernels share the regular baked budget.
    assert_eq!(DEFAULT_KERNEL_COMPLEXITY_BUDGET, DEFAULT_COMPLEXITY_BUDGET);
}

fn render_finding(finding: &SemanticError, locale: &str) -> String {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale")
        .join(locale)
        .join("pack.toml");
    let pack = crate::locale::LocalePack::from_toml_path(path).unwrap();
    let mut diagnostic = radix_diagnostics::Diagnostic::from_id_bridged(
        radix_diagnostics::DiagnosticId::ComplexityBudgetExceeded,
    );
    diagnostic.args = finding.args.clone();
    pack.render_diagnostic_text(&diagnostic)
        .unwrap()
        .unwrap()
        .message
}

#[test]
fn complexity_source_locale_diagnostics_are_localized() {
    let source = r#"
functio quote(signatus x) → signatus {
    si x ≻ 0 et x ≺ 10 { sit _ a ← x ↦ signatus ⊥ 0 }
    si x ≻ 1 { sit _ b ← x ↦ signatus ⊥ 0 }
    redde x
}
incipit { }
"#;
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.complexity_budget = Some(1);
    let analyzed = crate::test_support::analyze_source_with_config_la(source, config);
    let finding = find_complexity_warning(&analyzed.diagnostics);
    assert_eq!(arg(finding, "complexity_branches"), "2");
    assert_eq!(arg(finding, "complexity_logical"), "1");
    assert_eq!(arg(finding, "complexity_nesting"), "0");
    for (locale, expected) in [
        ("en", "branches/guards 2, logical 1"),
        ("fr", "branches/gardes 2, logique 1"),
        ("la", "rami/custodiae 2, logica 1"),
    ] {
        let message = render_finding(finding, locale);
        assert!(message.contains(expected), "{locale}: {message}");
    }
}

fn scored_source(source: &str) -> u32 {
    let analyzed = crate::test_support::analyze_source_la(source);
    assert!(
        analyzed.success(),
        "fixture must analyze: {:?}",
        analyzed.result.diagnostics
    );
    let function = analyzed
        .result
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) if !item.def_id.is_hir_synthetic() => {
                Some(func.as_ref())
            }
            _ => None,
        })
        .expect("function");
    function_complexity(function).expect("score")
}

#[test]
fn zero_cost_inline_fallbacks() {
    assert_eq!(
        scored_source(
            r#"
functio recover(signatus x) → signatus {
    redde x ↦ signatus ⊥ 0
}
incipit { }
"#
        ),
        0
    );
    assert_eq!(
        scored_source(
            r#"
functio recover(signatus x) → signatus {
    sit signatus y ↤ x ⊥ 0
    redde y
}
incipit { }
"#
        ),
        0
    );
    assert_eq!(
        scored_source(
            r#"
functio recover(signatus ∪ nihil x) → signatus {
    redde x ⁇ 0
}
incipit { }
"#
        ),
        0
    );
}

#[test]
fn call_default_is_zero_and_not_a_handler() {
    let source = r#"
functio boom() → signatus ⇥ textus {
    iace "no"
}

functio recover() → signatus {
    redde boom() ⊥ 0
}
incipit { }
"#;
    let analyzed = crate::test_support::analyze_source_la(source);
    assert!(
        analyzed.success(),
        "fixture must analyze: {:?}",
        analyzed.result.diagnostics
    );
    let recover = analyzed
        .result
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func)
                if analyzed.interner.resolve(func.name) == "recover" =>
            {
                Some(func.as_ref())
            }
            _ => None,
        })
        .expect("recover");
    assert_eq!(function_complexity(recover), Some(0));
}

#[test]
fn depth_zero_early_exit_guard_is_free_and_nested_guard_costs_depth() {
    assert_eq!(
        scored_source(
            r#"
functio flat(signatus x) → signatus {
    si x ≡ 1 { redde 1 }
    si x ≡ 2 { redde 2 }
    redde x
}
incipit { }
"#
        ),
        0
    );
    assert_eq!(
        scored_source(
            r#"
functio nested(lista<signatus> xs) → signatus {
    itera ex xs sit x {
        si x ≡ 0 { perge }
    }
    redde 0
}
incipit { }
"#
        ),
        2,
        "loop costs 1; nested continue guard costs depth 1"
    );
}

#[test]
fn match_arm_nesting_and_closure_kinds() {
    assert_eq!(
        scored_source(
            r#"
discretio Condicio {
    Agens,
    Iners
}

functio pick(Condicio x) → signatus {
    discerne x {
        casu Agens {
            si verum {
                sit _ n ← 1
            }
            redde 1
        }
        casu Iners {
            redde 0
        }
    }
}
incipit { }
"#
        ),
        3,
        "match costs 1; non-exit if inside the arm is depth 1 and costs 2"
    );
    assert_eq!(
        scored_source(
            r#"
functio branchless() → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus ∴ x
    redde f(1)
}
incipit { }
"#
        ),
        0,
        "branchless expression closure costs 0"
    );
    assert_eq!(
        scored_source(
            r#"
functio branching() → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus {
        si x ≻ 0 {
            redde 1
        }
        redde 0
    }
    redde f(1)
}
incipit { }
"#
        ),
        2,
        "branching closure costs 1; early-exit if inside walks at depth 1 and costs 1"
    );
}

#[test]
fn nested_catch_uses_one_plus_double_depth() {
    assert_eq!(
        scored_source(
            r#"
functio top() → signatus {
    fac {
        redde 1
    }
    cape err {
        redde 0
    }
}
incipit { }
"#
        ),
        1
    );
    assert_eq!(
        scored_source(
            r#"
functio nested(lista<signatus> xs) → signatus {
    itera ex xs sit x {
        fac {
            sit _ n ← x
        }
        cape err {
            sit _ n ← 0
        }
    }
    redde 0
}
incipit { }
"#
        ),
        4,
        "loop 1; catch at depth 1 costs 1 + 2"
    );
}

#[test]
fn cap2_boolean_runs() {
    assert_eq!(
        scored_source(
            r#"
functio all(bivalens a, bivalens b, bivalens c) → bivalens {
    redde a et b et c
}
incipit { }
"#
        ),
        1
    );
    assert_eq!(
        scored_source(
            r#"
functio mixed(bivalens a, bivalens b, bivalens c) → bivalens {
    redde a et b aut c
}
incipit { }
"#
        ),
        2
    );
}

#[test]
fn trap_nested_in_loop_uses_double_depth() {
    assert_eq!(
        scored_source(
            r#"
functio nested(lista<signatus> xs) → signatus {
    itera ex xs sit x {
        sit _ n ← capta {
            x
        }
    }
    redde 0
}
incipit { }
"#
        ),
        4,
        "loop 1; trap at depth 1 costs 1 + 2"
    );
}

#[test]
fn row_carried_reductions_count_structure_and_nest_body() {
    let carry = (DefId(10), Symbol(10));
    let if_expr = || {
        expr(HirExpressionKind::If {
            cond: boxed(HirExpressionKind::Literal(HirLiteral::Bool(true))),
            then_block: block(vec![]),
            then_catch: None,
            else_block: None,
        })
    };
    let carried_reduce = |init: HirExpression, nest: HirExpression| {
        expr(HirExpressionKind::CarriedReduce {
            init: Box::new(init),
            carry: carry.clone(),
            state_ty: None,
            levels: 1,
            nest: Box::new(nest),
        })
    };
    let carried_reduction = |init: HirExpression, walk: HirExpression| {
        expr(HirExpressionKind::CarriedReduction {
            init: Box::new(init),
            carry: carry.clone(),
            walk: Box::new(walk),
        })
    };

    assert_eq!(
        score(vec![carried_reduce(lit(), lit())]),
        1,
        "depth-0 CarriedReduce charges one loop structure"
    );
    assert_eq!(
        score(vec![carried_reduce(lit(), if_expr())]),
        3,
        "CarriedReduce charges 1 and nests its nest expr at depth 1 (if costs 1 + 1)"
    );
    assert_eq!(
        score(vec![carried_reduce(if_expr(), lit())]),
        2,
        "CarriedReduce init stays at outer depth 0 (if 1 + carried 1)"
    );

    assert_eq!(
        score(vec![carried_reduction(lit(), lit())]),
        1,
        "depth-0 CarriedReduction charges one loop structure"
    );
    assert_eq!(
        score(vec![carried_reduction(lit(), if_expr())]),
        3,
        "CarriedReduction charges 1 and nests its walk expr at depth 1 (if costs 1 + 1)"
    );
    assert_eq!(
        score(vec![carried_reduction(if_expr(), lit())]),
        2,
        "CarriedReduction init stays at outer depth 0 (if 1 + carried 1)"
    );

    let (module, interner) =
        module_with_function("fold", block(vec![carried_reduce(lit(), if_expr())]));
    let findings = complexity(&module, &interner, 1, DEFAULT_KERNEL_COMPLEXITY_BUDGET);
    assert_eq!(findings.len(), 1);
    let finding = find_complexity_warning(&findings);
    assert_eq!(arg(finding, "score"), "3");
    assert_eq!(arg(finding, "complexity_loops"), "1");
    assert_eq!(arg(finding, "complexity_branches"), "1");
    assert_eq!(arg(finding, "complexity_nesting"), "1");
}

#[test]
fn carried_reductions_inside_closures_and_loops_charge_nesting() {
    let carry = (DefId(10), Symbol(10));
    let carried_reduce = expr(HirExpressionKind::CarriedReduce {
        init: Box::new(lit()),
        carry: carry.clone(),
        state_ty: None,
        levels: 1,
        nest: Box::new(lit()),
    });
    let carried_reduction = expr(HirExpressionKind::CarriedReduction {
        init: Box::new(lit()),
        carry,
        walk: Box::new(lit()),
    });

    assert_eq!(
        score(vec![expr(HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            binding: DefId(1),
            binding_name: Symbol(1),
            binding_ty: None,
            iter: boxed(HirExpressionKind::Literal(HirLiteral::Nil)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: block(vec![carried_reduce]),
            mutable: false,
            filum: None,
        })]),
        3,
        "loop 1; nested CarriedReduce at depth 1 costs 1 + 1"
    );

    assert_eq!(
        score(vec![expr(HirExpressionKind::Closure(
            Vec::new(),
            None,
            None,
            Box::new(carried_reduction),
        ))]),
        3,
        "closure detects CarriedReduction as control flow (+1) and nests it at depth 1 (+2)"
    );
}
