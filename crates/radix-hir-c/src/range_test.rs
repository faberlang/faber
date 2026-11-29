//! Range loops and the output kinds that share a statement position.

use crate::test_support::{emitted, run_c};
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind,
};

#[test]
fn an_inclusive_walk_to_the_cap_uses_the_checked_native_counter() {
    // The checked update holds at the endpoint instead of overflowing after it.
    let code = emitted("main {\n    for range 0…9223372036854775807 let i {\n    }\n}");
    assert!(code.contains("for (int64_t faber_r0"), "{code}");
    assert!(
        code.contains("faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)1, faber_u0, 1, &faber_done0)"),
        "{code}"
    );
}

/// An implied zero start never descends: negative ends hold no members and a
/// zero inclusive end runs once, while an explicit two-bound walk keeps the
/// bounds' direction (`0 ‥ -3` still descends).
#[test]
fn implied_ranges_ascend_but_explicit_ranges_keep_their_direction() {
    let code = emitted(
        "fn walk(int n) {\n    for exclusive n let i { print i }\n    for inclusive n let j { print j }\n    for range 0 ‥ -3 let k { print k }\n}\nmain { walk(-3) }",
    );
    assert_eq!(code.matches(" = true;").count(), 2, "{code}");
    assert!(code.contains("!faber_done0 && (faber_u0 ? faber_r0 < (int64_t)faber_e0 : faber_r0 > (int64_t)faber_e0)"), "{code}");
    assert!(code.contains("!faber_done1 && (faber_u1 ? faber_r1 <= (int64_t)faber_e1 : faber_r1 >= (int64_t)faber_e1)"), "{code}");
    // The explicit two-bound walk folds to a descending native loop.
    assert!(
        code.contains("faber_r2 > (int64_t)faber_e2; faber_r2 -= 1"),
        "{code}"
    );
}

/// Even an implied range that can hold no member still validates its written
/// stride: the positivity abort precedes the (empty) walk.
#[test]
fn empty_implied_range_still_checks_its_runtime_step() {
    let code = emitted(
        "main {\n    let int n ← -1\n    let int stride ← -2\n    for exclusive n step stride let i { print i }\n}",
    );
    let check = code
        .find("range step must be positive")
        .expect("step check");
    let walk = code.find("faber_r0 =").expect("counted range loop");
    assert!(check < walk, "{code}");
    assert!(code.contains("const bool faber_u0 = true;"), "{code}");
}

#[test]
fn empty_implied_range_evaluates_bounds_and_step_once_at_entry() {
    let source = "fn ending() → int {\n    print \"end\"\n    return -1\n}\nfn stride() → int {\n    print \"step\"\n    return 1\n}\nmain {\n    for exclusive ending() step stride() let i { print i }\n    print reduce via sum exclusive ending() let j { return j }\n}";
    assert_eq!(run_c(source), "end\nstep\nend\n0\n");
}

/// Zero and negative implied bounds execute as their member sets: empty for
/// negative ends, once for an inclusive zero end, and the explicit two-bound
/// reduction still sums its descending member sequence.
#[test]
fn implied_zero_bounds_execute_as_ascending_member_sets() {
    let source = "main {\n    let int bound ← -3\n    let int zero ← 0\n    for exclusive bound, inclusive zero let a, b { print a, b }\n    for exclusive bound let i { print i }\n    for inclusive bound let j { print j }\n    for exclusive zero let k { print k }\n    for inclusive zero let m { print m }\n    for range 0 ‥ -3 let p { print p }\n    print reduce via sum exclusive bound let q { return q * q }\n    print reduce via sum inclusive zero let r { return r + 1 }\n    print reduce via sum from 0 ‥ -3 let s { return s }\n}";
    assert_eq!(
        run_c(source),
        "0\n0\n-1\n-2\n0\n1\n-3\n",
        "negative implied bounds are empty, inclusive zero runs once, explicit walks descend"
    );
}

// Analyze only to obtain typed HIR; invoke the leaf directly without installing
// any presentation sidecar. Entry effects also show product axes are held once.
#[test]
fn presentation_free_range_callers() {
    use radix_codegen_shared::Codegen;
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "fn ending() → int { print 10\n    return -1 }\nfn stride() → int { print 20\n    return 1 }\nmain {\n    for exclusive ending() step stride() let i { print i }\n    for range 0 ‥ ending(), range 0 … stride() let a, b { print a, b }\n    print reduce via sum exclusive ending() let j { return j }\n    print reduce via sum inclusive ending() let k { return k }\n    for range 0 ‥ -3 let p { print p }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "ranges.fab", &source, AnalyzeRequest::default())
        .expect("analyze ranges");
    // Lowered comma clauses are nested loops. Construct the semantic product
    // node explicitly, preserving the analyzed bounds and binder identities.
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    let S::Expr(outer) = &mut analyzed.hir.entry.as_mut().unwrap().statements[1].kind else {
        panic!("outer loop")
    };
    let E::Itera {
        binding,
        binding_name,
        iter,
        body,
        ..
    } = &outer.kind
    else {
        panic!("outer range")
    };
    let S::Expr(inner) = &body.statements[0].kind else {
        panic!("inner loop")
    };
    let E::Itera {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner range")
    };
    let mut ranges = vec![(**iter).clone(), (**inner_iter).clone()];
    for range in &mut ranges {
        let E::Intervallum { implied_start, .. } = &mut range.kind else {
            panic!("range")
        };
        *implied_start = true;
    }
    outer.kind = E::IteraRange {
        ranges,
        bindings: vec![(*binding, *binding_name), (*b, *n)],
        body: inner_body.clone(),
        mutable: false,
    };
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit presentation-free HIR")
        .code;
    assert_eq!(
        crate::test_support::run_c_code(&code),
        "10\n20\n10\n20\n10\n0\n10\n0\n0\n-1\n-2\n"
    );
}

#[test]
fn implied_stepped_reduction_hir_traps_on_empty_walk() {
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(
        "fn bound() → int { return -1 }\nfn stride() → int { return -2 }\nmain {\n for exclusive bound() step stride() let i { print i }\n print reduce via sum inclusive bound() let k { return k }\n}",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(&session, "step.fab", &source, AnalyzeRequest::default())
        .expect("analyze ranges");
    let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
    let S::Expr(loop_expr) = &statements[0].kind else {
        panic!("loop")
    };
    let E::Itera { iter, .. } = &loop_expr.kind else {
        panic!("walk")
    };
    let E::Intervallum { step, .. } = &iter.kind else {
        panic!("range")
    };
    let step = step.clone();
    let S::Expr(print) = &mut statements[1].kind else {
        panic!("print")
    };
    let E::Scribe(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction { source, .. } = &mut args[0].kind else {
        panic!("reduction")
    };
    let E::Intervallum { step: target, .. } = &mut source.kind else {
        panic!("source")
    };
    *target = step;
    statements.remove(0);
    let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("emit stepped reduction")
        .code;
    let run = crate::test_support::run_c_output(&code);
    assert!(!run.status.success(), "invalid reduction step must trap");
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

#[test]
fn empty_implied_ranges_trap_on_nonpositive_steps() {
    for (bound, step) in [(0, 0), (-1, -2)] {
        let source = format!(
            "main {{\n    let int n ← {bound}\n    let int stride ← {step}\n    for exclusive n step stride let i {{ print i }}\n}}"
        );
        let stderr = crate::test_support::run_c_failure(&source);
        assert!(stderr.contains("range step must be positive"), "{stderr}");
    }
}

/// Bounds and strides are held once even when an implied range is empty.
#[test]
fn implied_empty_range_evaluates_bound_and_step_once() {
    let source = "fn bound() → int { print 11\n return -1 }\nfn stride() → int { print 22\n return 2 }\nmain {\n    for inclusive bound() step stride() let i { print i }\n    for range 3 … 0 step 2 let j { print j }\n}";
    assert_eq!(run_c(source), "11\n22\n3\n1\n");
}

#[test]
fn presentation_free_first_empty_range_evaluates_and_checks_step() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirReductionOp, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    for (head, bound, stride, succeeds) in [
        ("inclusive", -1, 2, true),
        ("inclusive", -1, 0, false),
        ("inclusive", -1, -2, false),
        ("exclusive", 0, 2, true),
        ("exclusive", 0, -2, false),
    ] {
        let source = crate::test_support::inline(&format!(
            "fn bound() → int {{ print 11\n return {bound} }}\nfn stride() → int {{ print 22\n return {stride} }}\nmain {{\n for exclusive bound() step stride() let i {{ print i }}\n print reduce via max inclusive -1\n print reduce via count {head} bound() let k {{ return true }}\n}}"
        ));
        let session = Session::new(Config::default().with_dev_locale_root());
        let mut analyzed = analyze_source(
            &session,
            "first_step.fab",
            &source,
            AnalyzeRequest::default(),
        )
        .unwrap();
        let statements = &mut analyzed.hir.entry.as_mut().unwrap().statements;
        let S::Expr(loop_expr) = &statements[0].kind else {
            panic!("loop")
        };
        let E::Itera { iter, .. } = &loop_expr.kind else {
            panic!("walk")
        };
        let E::Intervallum { step, .. } = &iter.kind else {
            panic!("range")
        };
        let step = step.clone();
        let S::Expr(print) = &statements[1].kind else {
            panic!("print")
        };
        let E::Scribe(_, args) = &print.kind else {
            panic!("scribe")
        };
        let optional = args[0].ty;
        let S::Expr(print) = &mut statements[2].kind else {
            panic!("print")
        };
        let E::Scribe(_, args) = &mut print.kind else {
            panic!("scribe")
        };
        args[0].ty = optional;
        let E::Reduction { op, source, .. } = &mut args[0].kind else {
            panic!("reduction")
        };
        *op = HirReductionOp::First;
        let E::Intervallum { step: target, .. } = &mut source.kind else {
            panic!("source")
        };
        *target = step;
        statements.drain(..2);
        let code = crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
            .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
            .unwrap()
            .code;
        let run = crate::test_support::run_c_output(&code);
        assert_eq!(run.status.success(), succeeds);
        if succeeds {
            assert_eq!(String::from_utf8_lossy(&run.stdout), "11\n22\nnihil\n");
        } else {
            assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
        }
    }
}

// Surface analysis refuses range lockstep, and guarded heads have no accepted
// spelling at all, so the heads below are built directly: range-bearing ones by
// rewriting an accepted nested walk (the binders keep their analyzed names),
// shape violations from bare HIR. Direct emitter tests check the output at
// the refusal boundary rather than relying on generation discarding it.
fn construct_of(error: &CodegenError) -> String {
    error
        .args
        .iter()
        .find(|arg| arg.name == "construct")
        .map(|arg| arg.value.clone())
        .expect("refusal carries a construct")
}

fn issue_of(error: &CodegenError) -> String {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .expect("refusal carries an issue")
}

fn lockstep_refusal_from_nested(source: &str) -> CodegenError {
    lockstep_from_nested(source).expect_err("a guarded lockstep head must be refused")
}

/// Build an `IteraLockstep` statement over the given sources with the asked
/// binder and coordinate counts and generate it, expecting the refusal. The
/// binders stay unresolved: every guarded shape is refused before emission.
fn direct_lockstep_error(
    sources: Vec<radix_hir::HirExpression>,
    binder_count: usize,
    coordinate_count: usize,
) -> CodegenError {
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, TypeTable};

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let _list = types.array(numerus);
    let span = Span::default();
    let mut bindings = Vec::new();
    for index in 0..binder_count {
        bindings.push((
            radix_hir::DefId(index as u32 + 1),
            interner.intern(&format!("b{index}")),
        ));
    }
    let mut coordinates = Vec::new();
    for index in 0..coordinate_count {
        coordinates.push((
            radix_hir::DefId(index as u32 + 91),
            interner.intern(&format!("c{index}")),
        ));
    }
    let statement = HirStatement {
        id: HirId(40),
        kind: S::Expr(HirExpression {
            id: HirId(41),
            kind: E::IteraLockstep {
                sources,
                coordinates,
                bindings,
                body: HirBlock::simple(Vec::new(), None, span),
                mutable: false,
            },
            ty: Some(numerus),
            span,
        }),
        span,
    };
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = crate::CCodegen::new(&hir, &interner);
    let instances = crate::instance::InstanceTable::collect(&hir, &types).unwrap();
    let function_instance_floor = 0;
    let captured_cells = crate::closure::closure_captured_defs(&hir);
    let arena = false;
    use crate::{FxHashMap, FxHashSet, Namer, Returns, Support};
    let mut emitter = crate::Emitter {
        names: &codegen.names,
        types: &types,
        instances: &instances,
        subst: None,
        scope: Namer::program_scope(),
        items_scope: Namer::program_scope(),
        locals: FxHashMap::default(),
        functions: FxHashMap::default(),
        scalar_helpers: FxHashMap::default(),
        generator_functions: hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                radix_hir::HirItemKind::Function(function) if function.is_generator => {
                    Some(item.def_id)
                }
                _ => None,
            })
            .collect(),
        called: FxHashSet::default(),
        current: None,
        entry_args: None,
        uses_args: false,
        fac_exits: Vec::new(),
        unbounded_literals: false,
        support: Support::default(),
        depth: 0,
        loops: 0,
        returns: Returns::Main,
        temps: 0,
        grid_reduction_seq: 0,
        lane_kernel_seq: 0,
        lane_store_log: None,
        lane_slice_views: FxHashMap::default(),
        lane_fault_class: None,
        lane_kernel_helpers: Vec::new(),
        arena,
        genera: FxHashMap::default(),
        genus_list_elements: FxHashSet::default(),
        vectors: std::collections::BTreeSet::new(),
        vector_shows: std::collections::BTreeSet::new(),
        matrices: std::collections::BTreeSet::new(),
        matrix_shows: std::collections::BTreeSet::new(),
        shows: Vec::new(),
        copies: Vec::new(),
        generics: FxHashSet::default(),
        generic_functions: FxHashMap::default(),
        size_param_axes: FxHashMap::default(),
        generic_instances: Vec::new(),
        generic_instance_names: FxHashMap::default(),
        function_substs: FxHashMap::default(),
        pending_function_instances: Vec::new(),
        function_instances: FxHashMap::default(),
        next_function_instance: instances.next_free().saturating_sub(1),
        function_instance_floor,
        variants: FxHashMap::default(),
        equals: Vec::new(),
        ref_params: FxHashSet::default(),
        closures: Vec::new(),
        grid_reduction_helpers: Vec::new(),
        thunks: Vec::new(),
        thunk_names: FxHashMap::default(),
        mutable_defs: FxHashSet::default(),
        captured_cells,
        text_literals: Vec::new(),
        text_literal_index: FxHashMap::default(),
        modular_mode: crate::expr::ModularMode::PreserveWide,
        closure_seq: 0,
        channels: Vec::new(),
        channel_types: FxHashMap::default(),
        channel_handlers: FxHashSet::default(),
        imported_functions: codegen.imported_functions.clone(),
        module_bindings: codegen.module_bindings.clone(),
        exported_functions: codegen.exported_functions.clone(),
        module_only: codegen.module_only,
        package_mode: codegen.package_mode,
        used_imports: Vec::new(),
        used_import_names: FxHashSet::default(),
        cli: codegen.cli.clone(),
        discard_binding_exprs: codegen.discard_binding_exprs.clone(),
        word_routes: codegen.word_routes.clone(),
        cli_bindings: FxHashMap::default(),
        cli_entry_var: None,
        awaiting_async_function: None,
        frame: None,
        generator_frames: Vec::new(),
    };
    let mut out = String::from("sentinel");
    let error = emitter
        .statement(&mut out, &hir.entry.as_ref().unwrap().statements[0])
        .expect_err("a guarded lockstep head must be refused");
    assert_eq!(out, "sentinel");
    error
}

fn direct_list_source(numerus: radix_types::TypeId, list: radix_types::TypeId) -> HirExpression {
    let span = radix_lexer::Span::default();
    HirExpression {
        id: HirId(50),
        kind: HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(HirExpression {
            id: HirId(51),
            kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
            ty: Some(numerus),
            span,
        })]),
        ty: Some(list),
        span,
    }
}

fn direct_range_source(numerus: radix_types::TypeId) -> HirExpression {
    let span = radix_lexer::Span::default();
    let literal = |value: i64, id: HirId| HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Int(value as u64)),
        ty: Some(numerus),
        span,
    };
    HirExpression {
        id: HirId(52),
        kind: HirExpressionKind::Intervallum {
            start: Box::new(literal(0, HirId(53))),
            end: Box::new(literal(2, HirId(54))),
            step: None,
            implied_start: true,
            kind: radix_hir::HirRangeKind::Exclusive,
        },
        ty: Some(numerus),
        span,
    }
}

/// Implied ranges refuse before any source is evaluated or any walk output is
/// opened: every bound and stride here prints when evaluated, and refusal
/// abandons partial output, so none of it can appear.
#[test]
fn lockstep_implied_ranges_refuse_before_any_source_emits() {
    let source = "fn bound() → int { print 10\n return 3 }\nfn stride() → int { print 20\n return 1 }\nfn other() → int { print 30\n return 2 }\nmain {\n for exclusive bound() step stride(), inclusive other() let i, j { print i, j }\n}";
    let error = lockstep_refusal_from_nested(source);
    assert_eq!(issue_of(&error), "c_target_unsupported_not_yet");
    assert_eq!(construct_of(&error), "range lockstep");
}

/// A range whose stride would trap at runtime is refused at generation, before
/// the stride expression is ever read or run.
#[test]
fn lockstep_refusal_precedes_the_range_stride_read() {
    let source = "fn bad() → int { print 42\n return -1 }\nmain {\n for exclusive 0, range 0 … 3 step bad() let i, j { print i, j }\n}";
    let error = lockstep_refusal_from_nested(source);
    assert_eq!(construct_of(&error), "range lockstep");
}

/// A range after a list and a list after a range both refuse: the scan walks
/// the whole head, so the position of the range never matters.
#[test]
fn lockstep_refuses_a_range_after_a_list_and_a_list_after_a_range() {
    let range_after_list = "main {\n for from [10, 20], exclusive 2 let i, j { print i, j }\n}";
    let error = lockstep_refusal_from_nested(range_after_list);
    assert_eq!(construct_of(&error), "range lockstep");
    let list_after_range = "main {\n for exclusive 2, from [10, 20] let i, j { print i, j }\n}";
    let error = lockstep_refusal_from_nested(list_after_range);
    assert_eq!(construct_of(&error), "range lockstep");
}

/// The whole head is scanned before any source is emitted: the later range is
/// named instead of the earlier source that would fail its own emission.
#[test]
fn lockstep_refusal_precedes_an_earlier_failing_source() {
    let mut types = radix_types::TypeTable::new();
    let numerus = types.primitive(radix_types::Primitive::Numerus);
    let span = radix_lexer::Span::default();
    let await_source = HirExpression {
        id: HirId(60),
        kind: HirExpressionKind::Await(Box::new(HirExpression {
            id: HirId(61),
            kind: HirExpressionKind::Literal(HirLiteral::Int(9)),
            ty: Some(numerus),
            span,
        })),
        ty: Some(numerus),
        span,
    };
    let error = direct_lockstep_error(vec![await_source, direct_range_source(numerus)], 2, 0);
    assert_eq!(issue_of(&error), "c_target_unsupported_not_yet");
    assert_eq!(construct_of(&error), "range lockstep");
}

/// An earlier list must not open the walk before a later range is refused.
#[test]
fn lockstep_refusal_leaves_output_unchanged_after_list_source() {
    let mut types = radix_types::TypeTable::new();
    let numerus = types.primitive(radix_types::Primitive::Numerus);
    let list = types.array(numerus);
    let error = direct_lockstep_error(
        vec![
            direct_list_source(numerus, list),
            direct_range_source(numerus),
        ],
        2,
        0,
    );
    assert_eq!(issue_of(&error), "c_target_unsupported_not_yet");
    assert_eq!(construct_of(&error), "range lockstep");
}

/// Heads below two sources, and one that does not hold one binder per source,
/// are refused as unsupported shapes before anything else runs.
#[test]
fn lockstep_refuses_heads_that_cannot_align() {
    let mut types = radix_types::TypeTable::new();
    let numerus = types.primitive(radix_types::Primitive::Numerus);
    let list = types.array(numerus);
    let shape = "lockstep iteration without at least two sources, one per binder";
    let empty = direct_lockstep_error(Vec::new(), 0, 0);
    assert_eq!(issue_of(&empty), "c_target_unsupported");
    assert_eq!(construct_of(&empty), shape);
    let single = direct_lockstep_error(vec![direct_list_source(numerus, list)], 1, 0);
    assert_eq!(issue_of(&single), "c_target_unsupported");
    assert_eq!(construct_of(&single), shape);
    let mismatch = direct_lockstep_error(
        vec![
            direct_list_source(numerus, list),
            direct_range_source(numerus),
        ],
        1,
        0,
    );
    assert_eq!(construct_of(&mismatch), shape);
}

/// Several shared coordinates are an unsupported shape, named before the walk.
#[test]
fn lockstep_refuses_several_coordinates() {
    let mut types = radix_types::TypeTable::new();
    let numerus = types.primitive(radix_types::Primitive::Numerus);
    let list = types.array(numerus);
    let error = direct_lockstep_error(
        vec![
            direct_list_source(numerus, list),
            direct_range_source(numerus),
        ],
        2,
        2,
    );
    assert_eq!(issue_of(&error), "c_target_unsupported");
    assert_eq!(
        construct_of(&error),
        "lockstep iteration with several coordinates"
    );
}

#[test]
fn lockstep_lists_still_walk_and_keep_coordinate() {
    let source =
        "main {\n for from [10, 20] with [30, 40] at [p] let i with j { print p, i, j }\n}";
    assert_eq!(run_c(source), "0 10 30\n1 20 40\n");
}

/// A stored range reaches the head as a path whose type classifies as a
/// range; the scan refuses it without evaluating the path.
#[test]
fn lockstep_typed_indirect_ranges_refuse() {
    let source =
        "main {\n let range<int> r ← 3 … 1\n for range r, from [1, 2] let i, j { print i, j }\n}";
    let error = lockstep_refusal_from_nested(source);
    assert_eq!(issue_of(&error), "c_target_unsupported_not_yet");
    assert_eq!(construct_of(&error), "range lockstep");
}

fn lockstep_from_nested(source: &str) -> Result<String, CodegenError> {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
    let source = crate::test_support::inline(source);
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed =
        analyze_source(&session, "lockstep.fab", &source, AnalyzeRequest::default()).unwrap();
    let statement = analyzed
        .hir
        .entry
        .as_mut()
        .unwrap()
        .statements
        .iter_mut()
        .find(|statement| matches!(statement.kind, S::Expr(_)))
        .unwrap();
    let S::Expr(outer) = &mut statement.kind else {
        panic!("outer statement")
    };
    let E::Itera {
        binding,
        binding_name,
        iter,
        body,
        ..
    } = &outer.kind
    else {
        panic!("outer loop")
    };
    let S::Expr(inner) = &body.statements[0].kind else {
        panic!("inner statement")
    };
    let E::Itera {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner loop")
    };
    outer.kind = E::IteraLockstep {
        sources: vec![(**iter).clone(), (**inner_iter).clone()],
        bindings: vec![(*binding, *binding_name), (*b, *n)],
        coordinates: vec![],
        body: inner_body.clone(),
        mutable: false,
    };
    crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .map(|output| output.code)
}

/// A well-formed list-only head still emits.
fn lockstep_code_from_nested(source: &str) -> String {
    lockstep_from_nested(source).expect("a well-formed list lockstep head must emit")
}

/// Dynamic list lengths defer to the walk guard, which aborts before the
/// first body visit. The head is built by rewriting an accepted nested walk:
/// joined literal lists of unequal element counts are refused at check time.
#[test]
fn lockstep_list_length_mismatch_traps_before_the_body() {
    let source = "main {\n for from [1] { for from [1, 2] { print 7 } }\n print 9\n}";
    let code = lockstep_code_from_nested(source);
    let run = crate::test_support::run_c_output(&code);
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
}

/// List sources evaluate left to right, once each, before the walk opens.
#[test]
fn lockstep_list_sources_evaluate_once_in_order() {
    let source = "fn first() → list<int> { print 10\n return [1, 2] }\nfn second() → list<int> { print 20\n return [3, 4] }\nmain {\n for from first() let i { for from second() let j { print i, j } }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_code_from_nested(source)),
        "10\n20\n1 3\n2 4\n"
    );
}

/// The second source appends to the first list while it is evaluated; every
/// length is read only after all sources are held, so the walk aligns on the
/// grown length instead of trapping on a stale one.
#[test]
fn lockstep_reads_lengths_after_a_later_source_grows_an_earlier_list() {
    let source = "fn grow(mut list<int> xs) → list<int> {\n xs.append(2)\n return [10, 20]\n}\nmain {\n mut list<int> left ← [1]\n for from left let i { for from grow(mut left) let j { print i, j } }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_code_from_nested(source)),
        "1 10\n2 20\n"
    );
}

/// `continue` and `break` inside a list lockstep walk target the walk.
#[test]
fn lockstep_list_continue_and_break_target_the_walk() {
    let source = "main {\n for from [10, 20, 30] with [1, 2, 3] let i with j {\n if i ≡ 10 { continue }\n if i ≡ 30 { break }\n print i, j\n }\n print 9\n}";
    assert_eq!(run_c(source), "20 2\n9\n");
}

#[test]
fn nested_implied_range_entries_follow_outer_iterations() {
    let source = "fn outer() → int { print 10\n return 2 }\nfn inner(int i) → int { print i\n return i }\nmain {\n for exclusive outer(), inclusive inner(i) let i, j { print j }\n}";
    assert_eq!(run_c(source), "10\n0\n0\n1\n0\n1\n");
}

// Products are constructed directly because surface comma clauses lower to nested loops.
fn product_from_nested(source: &str) -> String {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};

    let source = crate::test_support::inline(source);
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed =
        analyze_source(&session, "product.fab", &source, AnalyzeRequest::default()).unwrap();
    let S::Expr(outer) = &mut analyzed.hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!("outer statement")
    };
    let E::Itera {
        binding,
        binding_name,
        iter,
        body,
        ..
    } = &outer.kind
    else {
        panic!("outer loop")
    };
    let S::Expr(inner) = &body.statements[0].kind else {
        panic!("inner statement")
    };
    let E::Itera {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner loop")
    };
    outer.kind = E::IteraRange {
        ranges: vec![(**iter).clone(), (**inner_iter).clone()],
        bindings: vec![(*binding, *binding_name), (*b, *n)],
        body: inner_body.clone(),
        mutable: false,
    };
    crate::CCodegen::new(&analyzed.hir, &analyzed.interner)
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .unwrap()
        .code
}

#[test]
fn implied_product_prepares_empty_axes_and_checks_later_stride() {
    let source = "fn first() → int { print 10\n return -1 }\nfn second() → int { print 20\n return 2 }\nfn stride() → int { print 30\n return 1 }\nmain {\n for exclusive first(), inclusive second() step stride() let i, j { print i, j }\n print 40\n}";
    assert_eq!(
        crate::test_support::run_c_code(&product_from_nested(source)),
        "10\n20\n30\n40\n"
    );
    let invalid = "fn stride() → int { return 0 }\nmain {\n for exclusive -1, inclusive 2 step stride() let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&product_from_nested(invalid));
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

#[test]
fn nested_empty_implied_range_does_not_enter_inner_source() {
    let source = "fn inner() → int { print 10\n return 2 }\nfn invalid() → int { return 0 }\nmain {\n for inclusive -1, exclusive inner() step invalid() let i, j { print i, j }\n print 20\n}";
    assert_eq!(run_c(source), "20\n");
}
