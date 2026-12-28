//! Range loops and the output kinds that share a statement position.

use crate::test_support::{emitted, run_c};
use radix_codegen_shared::{Codegen, CodegenError};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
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
        "fn walk(int n) {\n    for exclusive n let i { let int x ← i }\n    for inclusive n let j { let int y ← j }\n    for range 0 ‥ -3 let k { let int z ← k }\n}\nmain { walk(-3) }",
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
        "main {\n    let int n ← -1\n    let int stride ← -2\n    for exclusive n step stride let i { let int x ← i }\n}",
    );
    let check = code
        .find("range step must be positive")
        .expect("step check");
    let walk = code.find("faber_r0 =").expect("counted range loop");
    assert!(check < walk, "{code}");
    assert!(code.contains("const bool faber_u0 = true;"), "{code}");
}

#[test]
fn bodyless_implied_reduction_entries_run_once_for_empty_and_zero_bounds() {
    let source = "fn bound(int n) → int { print n\n return n }\nfn stride() → int { print 42\n return 1 }\nmain {\n print reduce via sum exclusive bound(-1) step stride()\n print reduce via count inclusive bound(0) step stride()\n print reduce via sum from 0 ‥ bound(-3) step stride()\n}";
    assert_eq!(run_c(source), "-1\n42\n0\n0\n42\n1\n-3\n42\n-3\n");
}

#[test]
fn bodyless_empty_reductions_validate_written_steps() {
    for (head, bound, step) in [("exclusive", 0, 0), ("inclusive", -1, -2)] {
        let source = format!(
            "fn bound() → int {{ print 11\n return {bound} }}\nfn stride() → int {{ print 22\n return {step} }}\nmain {{\n print reduce via sum {head} bound() step stride()\n print 99\n}}"
        );
        let run = crate::test_support::run_c_output(&emitted(&source));
        assert_eq!(run.status.code(), Some(70));
        assert_eq!(String::from_utf8_lossy(&run.stdout), "11\n22\n");
        assert!(
            String::from_utf8_lossy(&run.stderr).contains("range step must be positive"),
            "stderr: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }
}

#[test]
fn empty_implied_range_evaluates_bounds_and_step_once_at_entry() {
    let source = "fn ending() → int {\n    print \"end\"\n    return -1\n}\nfn stride() → int {\n    print \"step\"\n    return 1\n}\nmain {\n    for exclusive ending() step stride() let i { print i }\n    print reduce via sum exclusive ending() let j { return j }\n}";
    assert_eq!(run_c(source), "end\nstep\nend\n0\n");
}

/// Zero and negative implied bounds execute as their member sets: empty for
/// negative ends, once for an inclusive zero end, and the explicit two-bound
/// reduction still sums its descending member sequence. The walk reports
/// through `assert` so it needs no console contract.
#[test]
fn implied_zero_bounds_execute_as_ascending_member_sets() {
    let source = "main {\n    let int bound ← -3\n    let int zero ← 0\n    mut list<int> seen ← []\n    for exclusive bound, inclusive zero let a, b { seen.append(a * 10 + b) }\n    for exclusive bound let i { seen.append(i) }\n    for inclusive bound let j { seen.append(j) }\n    for exclusive zero let k { seen.append(k) }\n    for inclusive zero let m { seen.append(m) }\n    for range 0 ‥ -3 let p { seen.append(p) }\n    assert seen.length() ≡ 4\n    assert seen[0] ≡ 0\n    assert seen[1] ≡ 0\n    assert seen[2] ≡ -1\n    assert seen[3] ≡ -2\n    assert reduce via sum exclusive bound let q { return q * q } ≡ 0\n    assert reduce via sum inclusive zero let r { return r + 1 } ≡ 1\n    assert reduce via sum from 0 ‥ -3 let s { return s } ≡ -3\n}";
    run_c(source);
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
    let E::For {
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
    let E::For {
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
        let E::Range { implied_start, .. } = &mut range.kind else {
            panic!("range")
        };
        *implied_start = true;
    }
    outer.kind = E::ForRange {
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
    let E::For { iter, .. } = &loop_expr.kind else {
        panic!("walk")
    };
    let E::Range { step, .. } = &iter.kind else {
        panic!("range")
    };
    let step = step.clone();
    let S::Expr(print) = &mut statements[1].kind else {
        panic!("print")
    };
    let E::Output(_, args) = &mut print.kind else {
        panic!("scribe")
    };
    let E::Reduction { source, .. } = &mut args[0].kind else {
        panic!("reduction")
    };
    let E::Range { step: target, .. } = &mut source.kind else {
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
            "main {{\n    let int n ← {bound}\n    let int stride ← {step}\n    for exclusive n step stride let i {{ let int x ← i }}\n}}"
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
        let E::For { iter, .. } = &loop_expr.kind else {
            panic!("walk")
        };
        let E::Range { step, .. } = &iter.kind else {
            panic!("range")
        };
        let step = step.clone();
        let S::Expr(print) = &statements[1].kind else {
            panic!("print")
        };
        let E::Output(_, args) = &print.kind else {
            panic!("scribe")
        };
        let optional = args[0].ty;
        let S::Expr(print) = &mut statements[2].kind else {
            panic!("print")
        };
        let E::Output(_, args) = &mut print.kind else {
            panic!("scribe")
        };
        args[0].ty = optional;
        let E::Reduction { op, source, .. } = &mut args[0].kind else {
            panic!("reduction")
        };
        *op = HirReductionOp::First;
        let E::Range { step: target, .. } = &mut source.kind else {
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

// Malformed heads have no accepted spelling, and unequal or dynamic lengths
// may be rejected by analysis. Build those heads directly or rewrite an accepted
// nested walk to exercise the emitter's checks independently. Direct emitter
// tests inspect output at the refusal boundary.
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

/// Build an `IteraLockstep` statement over the given sources with the asked
/// binder and coordinate counts and generate it, expecting the refusal. The
/// binders stay unresolved, so a walk that reaches binder installation is
/// refused by the name catalog. Returns the output written so far beside the
/// error, so a caller can assert which refusals precede any emission.
fn direct_lockstep_error(
    sources: Vec<radix_hir::HirExpression>,
    binder_count: usize,
    coordinate_count: usize,
) -> (String, CodegenError) {
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
    use radix_lexer::{Interner, Span};
    use radix_types::{Primitive, TypeTable};

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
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
            kind: E::ForLockstep {
                sources,
                coordinates,
                bindings,
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body: HirBlock::simple(Vec::new(), None, span),
                mutable: false,
                thread: None,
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
        range_bounds: FxHashMap::default(),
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
        carried: Vec::new(),
        unbounded_literals: false,
        support: Support::default(),
        depth: 0,
        loops: 0,
        returns: Returns::Main,
        temps: 0,
        grid_reduction_seq: 0,
        lane_kernel_seq: 0,
        lane_exit: None,
        lane_exit_seq: 0,
        lane_store_log: None,
        lane_slice_views: FxHashMap::default(),
        lane_fault_class: None,
        lane_kernel_helpers: Vec::new(),
        arena,
        static_functions: FxHashSet::default(),
        static_closures: FxHashSet::default(),
        in_static_closure: false,
        genera: FxHashMap::default(),
        genus_list_elements: FxHashSet::default(),
        vectors: std::collections::BTreeSet::new(),
        vector_shows: std::collections::BTreeSet::new(),
        matrices: std::collections::BTreeSet::new(),
        matrix_shows: std::collections::BTreeSet::new(),
        shows: Vec::new(),
        fprints: Vec::new(),
        copies: Vec::new(),
        allow_static_stack: false,
        current_sret: None,
        fn_stack_decls: Vec::new(),
        stmt_stack_decls: Vec::new(),
        sret_decls: Vec::new(),
        uses_sret_entry: false,
        uses_borrow_free: false,
        generics: FxHashSet::default(),
        generic_functions: FxHashMap::default(),
        size_param_axes: FxHashMap::default(),
        creator_sizes: Default::default(),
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
        captured_values: Default::default(),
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
    (out, error)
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
        kind: HirExpressionKind::Range {
            start: Box::new(literal(0, HirId(53))),
            end: Box::new(literal(2, HirId(54))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            implied_start: true,
            kind: radix_hir::HirRangeKind::Exclusive,
        },
        ty: Some(numerus),
        span,
    }
}

/// All source entries run once before an unequal range head traps.
#[test]
fn lockstep_range_lengths_trap_after_ordered_entries() {
    let source = "fn bound() → int { print 10\n return 3 }\nfn stride() → int { print 20\n return 1 }\nfn other() → int { print 30\n return 2 }\nmain {\n for exclusive bound() step stride() with exclusive other() let i with j { print i, j }\n}";
    let code =
        crate::test_support::program("range-mismatch.fab", &crate::test_support::inline(source));
    let run = crate::test_support::run_c_output(&code);
    assert!(!run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout), "10\n20\n30\n");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
}

/// Run the checked-in statement walks; the carried-reduction tail still
/// requires a static length proof on C.
#[test]
fn lockstep_dynamic_range_corpus_statements_walk_equal_lengths() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/lockstep/dynamic-range-equal-lengths/main.fab");
    // The single-unit C harness does not resolve Norma imports. Keep the
    // same output and range source by using print for the console writes.
    let corpus = std::fs::read_to_string(path)
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .replace("console.out ⇇ ", "print ")
        .replace("\\n\"(", "\"(");
    let (statements, tail) = corpus.split_once("    let int folded ← reduce").unwrap();
    assert!(tail.contains("print \"§\"(folded)\n}"));
    let (full_main, _) = corpus.split_once("\n+++ faber test\n").unwrap();
    let full = crate::test_support::compile_c("dynamic-range-equal-lengths.fab", full_main);
    assert!(full.output.is_none());
    assert!(
        full.diagnostics.iter().any(|d| { d.code == Some("E0925") }),
        "{:?}",
        full.diagnostics
    );
    let (_, oracle) = corpus.split_once("+++ text stdout\n").unwrap();
    let expected = oracle.strip_suffix("103\n").unwrap();
    let source = format!("{statements}}}\n");
    assert_eq!(
        crate::test_support::run_c_code(&crate::test_support::program(
            "dynamic-range-equal-lengths.fab",
            &source
        )),
        expected
    );
}

/// The target-neutral reduction case runs its equal-length walks on C: each
/// lockstep holds one shared length, so no mismatch trap fires and the empty
/// pair folds to the coalesced fallback.
#[test]
fn lockstep_reduction_equal_lengths_case_prints_its_oracle_on_c() {
    let corpus = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../corpus/behavior/implied-range/lockstep-reductions-walk-equal-lengths/main.fab",
    ))
    .unwrap();
    let (source, oracle) = corpus.split_once("+++ text stdout\n").unwrap();
    let run = crate::test_support::run_c_output(&crate::test_support::program(
        "lockstep-reductions-walk-equal-lengths.fab",
        source,
    ));
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim_end(),
        oracle.trim_end()
    );
}

/// Mismatches involving either a nonempty or empty implied axis trap before entry.
#[test]
fn lockstep_dynamic_direct_ranges_reject_mismatches() {
    for n in [2, -1] {
        let source = format!(
            "fn walk(int n) {{\n for exclusive n with 3 … 1 let a with b {{ print a, b }}\n}}\nmain {{ print 42\n walk({n}) }}"
        );
        let code = crate::test_support::program(
            "range-mismatch.fab",
            &crate::test_support::inline(&source),
        );
        let run = crate::test_support::run_c_output(&code);
        assert!(!run.status.success());
        assert_eq!(String::from_utf8_lossy(&run.stdout), "42\n");
        assert!(
            String::from_utf8_lossy(&run.stderr)
                .contains("iteration sources must have equal length")
        );
    }
}

/// A dynamic mixed range/list head holds both entries, then traps before the
/// first body visit because their lengths differ.
#[test]
fn lockstep_dynamic_mixed_range_list_length_traps_before_body() {
    let source = "fn three() → list<int> { return [10, 20, 30] }\nfn bound(int n) → int { print 10\n return n }\nmain {\n for from three() let i { for exclusive bound(2) let j { print i, j } }\n}";
    let run = crate::test_support::run_c_output(&lockstep_code_from_nested(source));
    assert_eq!(run.status.code(), Some(70));
    assert_eq!(String::from_utf8_lossy(&run.stdout), "10\n");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
}

#[test]
fn lockstep_dynamic_direct_ranges_evaluate_bounds_once_in_order() {
    let source = "fn first() → int { print 10\n return 2 }\nfn second() → int { print 20\n return 2 }\nmain {\n for exclusive first() with exclusive second() let a with b { print a, b }\n}";
    assert_eq!(run_c(source), "10\n20\n0 0\n1 1\n");
}

#[test]
fn lockstep_literal_empty_checks_later_dynamic_lengths_and_steps() {
    for (n, step, message) in [
        (1, 1, "iteration sources must have equal length"),
        (1, -1, "range step must be positive"),
    ] {
        let source = format!(
            "fn bound() → int {{ print 10\n return {n} }}\nfn stride() → int {{ print 20\n return {step} }}\nmain {{\n for exclusive 0 with exclusive bound() with exclusive 0 step stride() let a with b with c {{ print a, b, c }}\n}}"
        );
        let code = crate::test_support::program(
            "empty-mismatch.fab",
            &crate::test_support::inline(&source),
        );
        let run = crate::test_support::run_c_output(&code);
        assert_eq!(run.status.code(), Some(70));
        assert_eq!(String::from_utf8_lossy(&run.stdout), "10\n20\n");
        assert!(String::from_utf8_lossy(&run.stderr).contains(message));
    }
}

#[test]
fn lockstep_dynamic_explicit_full_width_lengths_do_not_wrap() {
    let source = "fn lo() → int { print 10\n return -9223372036854775807 - 1 }\nfn hi() → int { print 20\n return 9223372036854775807 }\nmain {\n for range lo() … hi() with lo() ‥ hi() let a with b { print a, b }\n}";
    let code =
        crate::test_support::program("wide-mismatch.fab", &crate::test_support::inline(source));
    let run = crate::test_support::run_c_output(&code);
    assert_eq!(run.status.code(), Some(70));
    assert_eq!(String::from_utf8_lossy(&run.stdout), "10\n20\n10\n20\n");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
}

#[test]
fn lockstep_dynamic_empty_range_validates_later_step_from_source() {
    let source = "fn walk(int n, int stride) {\n for exclusive n with exclusive 3 step stride let a with b { print a, b }\n}\nmain { walk(0, -1) }";
    let run = crate::test_support::run_c_output(&crate::test_support::program(
        "case.fab",
        &crate::test_support::inline(source),
    ));
    assert_eq!(run.status.code(), Some(70));
    assert!(run.stdout.is_empty());
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

/// Range sources evaluate left to right, once each, before the walk opens.
#[test]
fn lockstep_range_sources_evaluate_once_in_order() {
    let source = "fn first() → int { print 10\n return 2 }\nfn second() → int { print 20\n return 2 }\nmain {\n for exclusive first(), exclusive second() let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_code_from_nested(source)),
        "10\n20\n0 0\n1 1\n"
    );
}

/// A stride that would trap at runtime is read and checked while its axis is
/// prepared, before lengths are compared or the body runs.
#[test]
fn lockstep_range_stride_is_validated_at_walk_entry() {
    let source = "fn bad() → int { print 42\n return -1 }\nmain {\n for exclusive 0, range 0 … 3 step bad() let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&lockstep_code_from_nested(source));
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

/// An empty earlier axis does not skip a later axis's step validation.
#[test]
fn lockstep_empty_walk_still_validates_later_steps() {
    let source = "fn zero() → int { return 0 }\nmain {\n for exclusive -1, exclusive 2 step zero() let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&lockstep_code_from_nested(source));
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("range step must be positive"));
}

/// A range after a list and a list after a range both walk in source order,
/// binding each companion's members at the shared index.
#[test]
fn lockstep_walks_a_range_after_a_list_and_a_list_after_a_range() {
    let range_after_list = "main {\n for from [10, 20], exclusive 2 let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_code_from_nested(range_after_list)),
        "10 0\n20 1\n"
    );
    let list_after_range = "main {\n for exclusive 2, from [10, 20] let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_code_from_nested(list_after_range)),
        "0 10\n1 20\n"
    );
}

/// Unequal range and list lengths trap before the first body visit.
#[test]
fn lockstep_range_list_length_mismatch_traps_before_the_body() {
    let source = "main {\n for from [10, 20, 30] let i { for exclusive 2 let j { print i, j } }\n}";
    let run = crate::test_support::run_c_output(&lockstep_code_from_nested(source));
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
}

/// Sources emit in source order now, so an unsupported earlier source is
/// refused by its own emission instead of a head-level range refusal.
#[test]
fn lockstep_unsupported_source_keeps_its_own_refusal() {
    let types = radix_types::TypeTable::new();
    let numerus = types.primitive(radix_types::Primitive::Int);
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
    let (_out, error) =
        direct_lockstep_error(vec![await_source, direct_range_source(numerus)], 2, 0);
    assert_eq!(construct_of(&error), "await");
}

/// Heads below two sources, and one that does not hold one binder per source,
/// are refused as unsupported shapes before anything is emitted.
#[test]
fn lockstep_refuses_heads_that_cannot_align() {
    let mut types = radix_types::TypeTable::new();
    let numerus = types.primitive(radix_types::Primitive::Int);
    let list = types.array(numerus);
    let shape = "lockstep iteration without at least two sources, one per binder";
    let (out, empty) = direct_lockstep_error(Vec::new(), 0, 0);
    assert_eq!(out, "sentinel");
    assert_eq!(issue_of(&empty), "c_target_unsupported");
    assert_eq!(construct_of(&empty), shape);
    let (_out, single) = direct_lockstep_error(vec![direct_list_source(numerus, list)], 1, 0);
    assert_eq!(issue_of(&single), "c_target_unsupported");
    assert_eq!(construct_of(&single), shape);
    let (_out, mismatch) = direct_lockstep_error(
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
    let numerus = types.primitive(radix_types::Primitive::Int);
    let list = types.array(numerus);
    let (out, error) = direct_lockstep_error(
        vec![
            direct_list_source(numerus, list),
            direct_range_source(numerus),
        ],
        2,
        2,
    );
    assert_eq!(out, "sentinel");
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

/// Surface-joined implied ranges walk in lockstep: each binder takes its own
/// axis's member at the shared index, and the shared coordinate is installed.
#[test]
fn lockstep_joined_implied_ranges_walk_with_coordinate() {
    let source =
        "main {\n for exclusive 2 with inclusive 1 at [p] let i with j { print p, i, j }\n}";
    assert_eq!(run_c(source), "0 0 0\n1 1 1\n");
}

/// Negative and zero bounds: an exclusive zero range holds no members and an
/// inclusive one holds exactly zero, so the equal-length walk stays aligned.
#[test]
fn lockstep_covers_negative_zero_and_inclusive_zero_bounds() {
    let empty =
        "main {\n for exclusive 0 with exclusive 0 let i with j { print i, j }\n print 9\n}";
    assert_eq!(run_c(empty), "9\n");
    let zero = "main {\n for inclusive 0 with inclusive 0 let i with j { print i, j }\n}";
    assert_eq!(run_c(zero), "0 0\n");
    let negative = "main {\n for range -2 … -1 with inclusive 1 let i with j { print i, j }\n}";
    assert_eq!(run_c(negative), "-2 0\n-1 1\n");
    let empty_negative =
        "main {\n for exclusive -1 with exclusive -1 let i with j { print i, j }\n print 9\n}";
    assert_eq!(run_c(empty_negative), "9\n");
}

/// Even an empty implied range validates its written stride at entry.
#[test]
fn lockstep_empty_implied_range_rejects_nonpositive_step() {
    for head in [
        "exclusive 0 step -2 with exclusive 0",
        "inclusive -1 with inclusive -1 step -2",
    ] {
        let source = crate::test_support::inline(&format!(
            "main {{ for {head} let i with j {{ print i, j }} }}"
        ));
        let code = crate::test_support::program("empty-lockstep-step.fab", &source);
        let run = crate::test_support::run_c_output(&code);
        assert!(!run.status.success(), "{head}");
        assert!(
            String::from_utf8_lossy(&run.stderr).contains("range step must be positive"),
            "{head}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(run.stdout.is_empty(), "{head}");
    }
}

/// Unequal literal extents, including empty implied ranges, are rejected.
#[test]
fn lockstep_empty_implied_head_rejects_unequal_lengths() {
    for head in [
        "exclusive 0 with exclusive 2",
        "inclusive -1 with inclusive 6",
        "exclusive -3 with 0 ‥ -3",
        "exclusive 0 with inclusive 0",
    ] {
        let source = format!("main {{\n for {head} let i with j {{ print i, j }}\n print 9\n}}");
        let result = crate::test_support::compile_c("empty-lockstep-mismatch.fab", &source);
        assert!(result.output.is_none(), "{head}");
        assert!(
            result.diagnostics.iter().any(|d| d.code == Some("E0924")),
            "{head}: {:?}",
            result.diagnostics
        );
    }
    let dynamic_step = "fn stride() → int { print 7\n return 1 }\nmain {\n for exclusive -1 step stride() with exclusive 0 let i with j { print i, j }\n print 9\n}";
    assert_eq!(run_c(dynamic_step), "7\n9\n");
    let aligned = "main {\n for exclusive 2 with inclusive 1 let i with j { print i, j }\n}";
    assert_eq!(run_c(aligned), "0 0\n1 1\n");
    let mismatch = "main {\n for exclusive 2 { for inclusive 3 let j { print j } }\n}";
    let run = crate::test_support::run_c_output(&lockstep_code_from_nested(mismatch));
    assert!(!run.status.success());
    assert!(run.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
    let mixed = "main {\n for exclusive 0 { for from [10, 20] { print 7 } }\n print 9\n}";
    let run = crate::test_support::run_c_output(&lockstep_code_from_nested(mixed));
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
}

/// The corpus no-op head drives the whole C pipeline and prints exactly its
/// declared stdout: aligned empty axes walk nothing.
#[test]
fn lockstep_empty_implied_no_op_reference_case_prints_its_declared_stdout_on_c() {
    let (source, oracle) = reference_case_and_oracle(
        "../../corpus/reference/concept/range-head-sugar-en/lockstep-empty-implied-no-op.fab",
        "en",
    );
    assert_eq!(
        crate::test_support::run_c_code(&crate::test_support::program(
            "lockstep-empty-implied-no-op.fab",
            &source
        )),
        oracle
    );
}

/// Stepped ranges align by member index rather than by their numeric values.
#[test]
fn lockstep_stepped_implied_and_descending_ranges() {
    let source =
        "main {\n for exclusive 5 step 2 with 10 … 0 step 5 let i with j { print i, j }\n}";
    assert_eq!(run_c(source), "0 10\n2 5\n4 0\n");
}

/// Explicit two-bound companions keep their authored direction: descending
/// ranges walk downward while an implied range ascends.
#[test]
fn lockstep_explicit_descending_ranges_keep_direction() {
    let descending = "main {\n for range 3 … 1 with 5 … 3 let i with j { print i, j }\n}";
    assert_eq!(run_c(descending), "3 5\n2 4\n1 3\n");
    let mixed = "main {\n for range 3 … 1 with inclusive 2 let i with j { print i, j }\n}";
    assert_eq!(run_c(mixed), "3 0\n2 1\n1 2\n");
}

/// A text list companion binds at its own element class beside a range axis.
#[test]
fn lockstep_range_with_text_list_companion_binds_text() {
    let source = "main {\n for exclusive 2 with [\"a\", \"b\"] let i with j { print j }\n}";
    assert_eq!(run_c(source), "a\nb\n");
}

/// A mixed head executes in either authored order under the equal-length law.
#[test]
fn lockstep_range_and_list_companions_follow_authored_order() {
    let source = "main {\n for exclusive 2 with [10, 20] let i with j { print i, j }\n}";
    assert_eq!(run_c(source), "0 10\n1 20\n");
    let reverse_body = "main {\n for from [10, 20] with exclusive 2 let i with j { print i, j }\n}";
    let reverse = crate::test_support::inline(reverse_body);
    let result = crate::test_support::compile_c("mixed-lockstep.fab", &reverse);
    assert!(result.output.is_some(), "{:?}", result.diagnostics);
    assert_eq!(run_c(reverse_body), "10 0\n20 1\n");
}

/// `continue` and `break` inside a range lockstep walk target the walk.
#[test]
fn lockstep_range_continue_and_break_target_the_walk() {
    let source = "main {\n for exclusive 4 with exclusive 4 let i with j {\n if i ≡ 0 { continue }\n if i ≡ 3 { break }\n print i, j\n }\n print 9\n}";
    assert_eq!(run_c(source), "1 1\n2 2\n9\n");
}

/// A comma head whose inner clause joins ranges lowers to one lockstep walk
/// nested inside the outer loop.
#[test]
fn nested_comma_head_with_joined_ranges_walks_inner_lockstep() {
    let source = "main {\n for exclusive 2, exclusive 2 with exclusive 2 let i, j with k { print i, j, k }\n}";
    assert_eq!(run_c(source), "0 0 0\n0 1 1\n1 0 0\n1 1 1\n");
}

/// A stored range value drives the walk from its held bounds, keeping the
/// stored endpoint convention and descending direction.
#[test]
fn lockstep_typed_indirect_ranges_walk_from_stored_values() {
    let source = "main {\n let range<int> r ← 3 … 1\n for range r, from [10, 20, 30] let i, j { print i, j }\n}";
    assert_eq!(
        crate::test_support::run_c_code(&lockstep_code_from_nested(source)),
        "3 10\n2 20\n1 30\n"
    );
    let mismatch =
        "main {\n let range<int> r ← 3 … 1\n for range r, from [10, 20] let i, j { print i, j }\n}";
    let run = crate::test_support::run_c_output(&lockstep_code_from_nested(mismatch));
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length")
    );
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
    let E::For {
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
    let E::For {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner loop")
    };
    outer.kind = E::ForLockstep {
        sources: vec![(**iter).clone(), (**inner_iter).clone()],
        bindings: vec![(*binding, *binding_name), (*b, *n)],
        coordinates: vec![],
        guard_prelude_len: 0,
        guard: None,
        filter: None,
        body: inner_body.clone(),
        mutable: false,
        thread: None,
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
    let E::For {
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
    let E::For {
        binding: b,
        binding_name: n,
        iter: inner_iter,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner loop")
    };
    outer.kind = E::ForRange {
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

#[test]
fn unbounded_loops_execute_and_enforce_positive_step() {
    let source = r#"
fn start_once() → int {
    print "start"
    return 5
}
fn step_once() → int {
    print "step"
    return 2
}
main {
    mut int n ← 0
    for ∞ {
        n ← n + 1
        if n ≡ 3 {
            break
        }
    }
    print n
    for ∞ let i {
        if i ≡ 1 {
            continue
        }
        print i
        if i ≡ 3 {
            break
        }
    }
    for ∞ step step_once() let j {
        print j
        if j ≽ 4 {
            break
        }
    }
    for range start_once() ‥ ∞ let k {
        print k
        if k ≡ 7 {
            break
        }
    }
    for range 10 ‥ 0 step 3 let d {
        print d
        if d ≼ 4 {
            break
        }
    }
}
"#;
    assert_eq!(
        run_c(source),
        "3\n0\n2\n3\nstep\n0\n2\n4\nstart\n5\n6\n7\n10\n7\n4\n"
    );

    let invalid = "fn bad_step() → int { return 0 }\nmain {\n    for ∞ step bad_step() let i {\n        print i\n        break\n    }\n}";
    let run = crate::test_support::run_c_output(&emitted(invalid));
    assert!(!run.status.success());
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("range step must be positive"),
        "stderr: {}",
        String::from_utf8_lossy(&run.stderr)
    );

    // A binderless unbounded loop starting at i64::MAX must not allocate or
    // advance a counter (which would overflow on the second iteration).
    let max_start_binderless = r#"
fn start_max() → int {
    print "entered"
    return 9223372036854775807
}
main {
    mut int ticks ← 0
    for range start_max() ‥ ∞ {
        ticks ← ticks + 1
        if ticks ≡ 3 {
            break
        }
    }
    print ticks
}
"#;
    assert_eq!(run_c(max_start_binderless), "entered\n3\n");

    let binderless_bad_step = r#"
fn start_once() → int {
    print "entered"
    return 9223372036854775807
}
fn bad_step() → int {
    return 0
}
main {
    for range start_once() ‥ ∞ step bad_step() {
        break
    }
}
"#;
    let binderless_run = crate::test_support::run_c_output(&emitted(binderless_bad_step));
    assert!(!binderless_run.status.success());
    assert_eq!(String::from_utf8_lossy(&binderless_run.stdout), "entered\n");
    assert!(
        String::from_utf8_lossy(&binderless_run.stderr).contains("range step must be positive"),
        "stderr: {}",
        String::from_utf8_lossy(&binderless_run.stderr)
    );
}

/// One reference corpus case's `+++ faber` body, wrapped for its locale, and its
/// declared `+++ text stdout` oracle.
fn reference_case_and_oracle(relative: &str, locale: &str) -> (String, String) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    let source = std::fs::read_to_string(&path).expect("the corpus case is in the repository");
    let (_, body_and_oracle) = source
        .split_once("+++ faber\n")
        .expect("the corpus case has a Faber source section");
    let (body, oracle) = body_and_oracle
        .split_once("\n+++ text stdout\n")
        .expect("the corpus case declares its stdout");
    (
        format!("+++ toml\nlocale = \"{locale}\"\n+++ faber\n{body}\n"),
        oracle.to_owned(),
    )
}

/// The canonical range-head-sugar reference case drives the whole C pipeline and
/// prints exactly the stdout its corpus oracle declares: implied bounds ascend
/// (negative ends hold no members, an inclusive zero runs once), explicit
/// two-bound walks keep their direction, and empty reductions settle on their
/// identities (`none` for extrema and first).
#[test]
fn range_head_sugar_reference_case_prints_its_declared_stdout_on_c() {
    let (source, oracle) = reference_case_and_oracle(
        "../../corpus/reference/concept/range-head-sugar-en/range-head-sugar-en.fab",
        "en",
    );
    assert_eq!(
        crate::test_support::run_c_code(&crate::test_support::program(
            "range-head-sugar-en.fab",
            &source
        )),
        oracle,
        "the range-head-sugar reference case must print its declared stdout on C"
    );
}

#[test]
fn optional_reduction_walks_reference_case_prints_its_declared_stdout_on_c() {
    let (source, oracle) = reference_case_and_oracle(
        "../../corpus/reference/concept/range-head-sugar-en/optional-reduction-walks.fab",
        "en",
    );
    assert_eq!(
        crate::test_support::run_c_code(&crate::test_support::program(
            "optional-reduction-walks.fab",
            &source
        )),
        oracle
    );
}

/// The Latin sibling exercises the ruled `ante` / `usque` spellings (with `per`
/// steps, `cum` lockstep and explicit `ab` walks) through the same pipeline.
#[test]
fn range_head_sugar_latin_reference_case_prints_its_declared_stdout_on_c() {
    let (source, oracle) = reference_case_and_oracle(
        "../../corpus/reference/concept/range-head-sugar-la/range-head-sugar-la.fab",
        "la",
    );
    assert_eq!(
        crate::test_support::run_c_code(&crate::test_support::program(
            "range-head-sugar-la.fab",
            &source
        )),
        oracle,
        "the Latin range-head-sugar reference case must print its declared stdout on C"
    );
}

#[test]
fn lockstep_full_width_equal_executes() {
    let case = r#"+++ toml
locale = "en"

+++ faber
main {
    for range -9223372036854775807 … 9223372036854775807 with 9223372036854775807 … -9223372036854775807 let i with j {
        print i, j
        break
    }
}

+++ text stdout
-9223372036854775807 9223372036854775807
"#;
    let code = crate::test_support::program("full-width-equal.fab", case);
    let run = crate::test_support::run_c_output(&code);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        case.split_once("+++ text stdout\n").unwrap().1
    );
}

/// An inner range whose start is a constant offset of an enclosing bounded
/// binder narrows to a plain native walk, including its empty final iteration.
#[test]
fn triangular_range_with_bounded_dynamic_start_narrows_to_a_plain_native_loop() {
    let source = "main {\n    let int bodies ← 4\n    for exclusive bodies let i {\n        for range i + 1 ‥ bodies let j {\n            print j\n        }\n    }\n}";
    let code = emitted(source);
    assert!(
        code.contains("for (int64_t faber_r1 = (int64_t)faber_a1; faber_r1 < (int64_t)faber_e1; faber_r1 += 1)"),
        "{code}"
    );
    assert!(!code.contains("faber_range_advance(faber_r1"), "{code}");
    assert!(!code.contains("faber_range_advance_i64(faber_r1"), "{code}");
    assert_eq!(run_c(source), "1\n2\n3\n2\n3\n3\n");
}

/// A descending constant offset of an enclosing binder proves the other direction
/// and still lowers to a plain native walk.
#[test]
fn descending_offset_range_with_bounded_dynamic_start_narrows_and_runs() {
    let source = "main {\n    for exclusive 4 let i {\n        for range 4 - i ‥ 0 let j {\n            print j\n        }\n    }\n}";
    let code = emitted(source);
    assert!(
        code.contains("for (int64_t faber_r1 = (int64_t)faber_a1; faber_r1 > (int64_t)faber_e1; faber_r1 -= 1)"),
        "{code}"
    );
    assert_eq!(run_c(source), "4\n3\n2\n1\n3\n2\n1\n2\n1\n1\n");
}

/// An unprovable endpoint interval keeps the checked native advance, and an
/// inclusive endpoint at the cap keeps the exact fallback rather than overflow.
#[test]
fn bounded_dynamic_start_keeps_checked_walks_when_narrowing_is_unproven() {
    let dynamic_end = "fn walk(int n) {\n    for exclusive 4 let i {\n        for range i + 1 ‥ n let j {\n            print j\n        }\n    }\n}\nmain { walk(4) }";
    let code = emitted(dynamic_end);
    assert!(code.contains("faber_range_advance(faber_r1"), "{code}");

    let cap = "main {\n    for exclusive 4 let i {\n        for range i + 1 … 9223372036854775807 let j {\n            print j\n        }\n    }\n}";
    let code = emitted(cap);
    assert!(code.contains("faber_range_advance(faber_r1"), "{code}");
    assert!(
        !code.contains("for (int64_t faber_r1 = (int64_t)faber_a1; faber_r1 <= (int64_t)faber_e1"),
        "{code}"
    );

    let straddling = "main {\n    for exclusive 4 let i {\n        for range i + 2 ‥ 4 let j {\n            print j\n        }\n    }\n}";
    let code = emitted(straddling);
    assert!(!code.contains("faber_r1 < (int64_t)faber_e1"), "{code}");
    assert!(!code.contains("faber_r1 > (int64_t)faber_e1"), "{code}");
    assert!(
        code.contains("const bool faber_u1 = faber_a1 <= faber_e1;"),
        "{code}"
    );
    assert_eq!(run_c(straddling), "2\n3\n3\n5\n");
}

/// A binder-minus-constant start and a local constant far bound both narrow.
#[test]
fn bounded_offset_range_with_local_bound_narrows_a_subtracted_start() {
    let source = "main {\n    let int bodies ← 4\n    for range 1 ‥ bodies let i {\n        for range i - 1 ‥ bodies let j {\n            print j\n        }\n    }\n}";
    let code = emitted(source);
    assert!(
        code.contains("for (int64_t faber_r1 = (int64_t)faber_a1; faber_r1 < (int64_t)faber_e1; faber_r1 += 1)"),
        "{code}"
    );
    assert_eq!(run_c(source), "0\n1\n2\n3\n1\n2\n3\n2\n3\n");
}

/// A mutable enclosing binder no longer carries its entry interval, so the
/// nested walk keeps the checked runtime-direction form.
#[test]
fn mutable_enclosing_binder_does_not_narrow_a_nested_range() {
    let source = "main {\n    for exclusive 4 let mut i {\n        i ← 3\n        for range i + 1 ‥ 4 let j {\n            print j\n        }\n    }\n}";
    let code = emitted(source);
    assert!(code.contains("faber_range_advance(faber_r1"), "{code}");
    assert_eq!(run_c(source), "");
}

/// The float-nbody bench skeleton: two triangular `i + 1 ‥ bodies` sites (one
/// nested inside the outer step walk) over a main-level `bodies` constant all
/// narrow to plain native walks, beside the constant `1 ‥ bodies` head.
#[test]
fn float_nbody_bench_skeleton_narrows_both_triangular_sites_to_plain_native_walks() {
    let source = "main {\n    let int bodies ← 4\n    mut int pairs ← 0\n    for exclusive 3 let step {\n        for exclusive bodies let i {\n            for range i + 1 ‥ bodies let j {\n                pairs ← pairs + j\n            }\n        }\n    }\n    for range 1 ‥ bodies let b {\n        pairs ← pairs + b\n    }\n    for exclusive bodies let i {\n        for range i + 1 ‥ bodies let j {\n            pairs ← pairs + j\n        }\n    }\n    print pairs\n}";
    let code = emitted(source);
    assert_eq!(run_c(source), "62\n");
    assert!(
        code.contains("for (int64_t faber_r2 = (int64_t)faber_a2; faber_r2 < (int64_t)faber_e2; faber_r2 += 1)"),
        "{code}"
    );
    assert!(
        code.contains("for (int64_t faber_r5 = (int64_t)faber_a5; faber_r5 < (int64_t)faber_e5; faber_r5 += 1)"),
        "{code}"
    );
    assert!(!code.contains("faber_range_advance("), "{code}");
    assert!(!code.contains("faber_store_i64(faber_r"), "{code}");
}

#[test]
fn raw_threaded_lockstep_refuses_statement_value_and_handled_routes() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirExpression, HirExpressionKind, HirId, HirOutputKind, HirStatementKind};
    use radix_module::codegen::Target;
    let (unit, statement, handled) =
        radix_module::test_support::raw_threaded_lockstep(Target::HirC);
    let mut value = statement.clone();
    let HirStatementKind::Expr(walk) = value.kind else {
        unreachable!()
    };
    // Print consumes its argument as a value without a return-signature check
    // masking the refusal in the expression emitter.
    value.kind = HirStatementKind::Expr(HirExpression {
        id: HirId(1002),
        ty: None,
        span: walk.span,
        kind: HirExpressionKind::Output(HirOutputKind::Print, vec![walk]),
    });
    for (name, route) in [
        ("statement", statement),
        ("value", value),
        ("handled", handled),
    ] {
        let mut hir = unit.hir.clone();
        hir.entry.as_mut().unwrap().statements = vec![route];
        let error = crate::CCodegen::new(&hir, &unit.interner)
            .generate(&hir, &unit.types, &unit.interner)
            .expect_err("emitter must not drop the lane directive");
        assert!(error.args.iter().any(|arg| arg.name == "construct" && arg.value == "thread lane on a lockstep walk"), "{name}: {error:?}");
    }
}
