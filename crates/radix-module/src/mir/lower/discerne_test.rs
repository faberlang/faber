//! Discerne (`casu` / `elige`) and enum-variant MIR lowering tests,
//! moved from `lower_test.rs` section E; the shared analyze/dump
//! helpers stay in the parent `tests` module.

use super::*;

#[test]
// ===========================================================================
// Section E: Discerne & enum variant operations
// ===========================================================================

fn lowers_unit_variant_discerne_to_branch_chain() {
    let dump = dump_source(
        r#"discretio Status {
  Active,
  Inactive
}

functio describe(Status status) → vacuum {
  discerne status {
    casu Active { nota "active" }
    casu Inactive { nota "inactive" }
  }
}"#,
    );

    assert!(
        dump.contains("type_check positive=true type#"),
        "the probe must be a tag test: {dump}"
    );
    assert!(dump.contains("branch %"));
    assert!(
        !dump.contains("construct variant def#"),
        "the probe must not rebuild the scrutinee variant: {dump}"
    );
    assert!(dump.contains("runtime diagnostic nota("));
}

#[test]
fn lowers_payload_variant_discerne_to_branch_chain_and_field_bindings() {
    let dump = dump_source(
        r#"discretio Event {
  Click { numerus x numerus y },
  Quit
}

functio handle(Event event) → vacuum {
  discerne event {
    casu Click sit x, y {
      nota x
      nota y
    }
    casu Quit {
      nota "quit"
    }
  }
}"#,
    );

    assert!(
        dump.contains("type_check positive=true type#"),
        "the probe must be a tag test: {dump}"
    );
    assert!(
        !dump.contains("construct variant def#"),
        "the probe must not rebuild the scrutinee variant: {dump}"
    );
    assert!(dump.contains(".def#"));
    assert!(dump.contains("runtime diagnostic nota(_1)"));
    assert!(dump.contains("runtime diagnostic nota(_2)"));
    assert!(!dump.contains("non-literal discerne pattern"));
}

#[test]
fn runs_discerne_nan_payload_without_unreachable() {
    use crate::mir::{BufferHost, RunSourceError, run_source};

    // A quiet NaN compares unequal to every value, itself included. A probe
    // that rebuilt the candidate variant and tested whole-value equality
    // therefore failed its own arm: every arm missed, lowering sealed the
    // fallthrough `Unreachable`, and the runner refused the block. The tag
    // probe must select the payload arm on variant identity alone and hand
    // the NaN through.
    let source = r#"
discretio Messis {
  Gravitas { fractus pondus },
  Vacuum
}

functio metiris(Messis m) → fractus {
  discerne m {
    casu Gravitas sit pondus { redde pondus }
    casu Vacuum { redde 0.0 }
  }
}

incipit {
  sit Messis quiet ← finge Gravitas { pondus = nonnumerus } ∷ Messis
  nota metiris(quiet)
}
"#;
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let mut host = BufferHost::default();
    match run_source(&session, "discerne_nan.fab", source, &mut host) {
        Ok(()) => assert_eq!(host.stdout_lines, ["NaN"], "the payload arm must run and keep the NaN"),
        Err(RunSourceError::Stepper(errors)) => panic!("NaN payload discerne must run, got stepper errors: {errors:?}"),
        Err(other) => panic!("NaN payload discerne must run, got: {other:?}"),
    }
}

#[test]
fn lowers_dum_to_condition_body_and_after_blocks() {
    let dump = dump_source(
        "functio totalis(numerus n) → numerus { varia numerus i ← 0 varia numerus total ← 0 dum i ≺ n { total ← total + i i ← i + 1 } redde total }",
    );

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
    var _1: ty#1
    var _2: ty#1
  temps:
    %0: ty#3
    %1: ty#1
    %2: ty#1
    %3: ty#1
    %4: ty#1
  bb0:
    _1 = const int 0: ty#1
    _2 = const int 0: ty#1
    goto bb1
  bb1:
    %0 = _1 < _0: ty#3
    branch %0 bb2 bb3
  bb2:
    %1 = _2 + _1: ty#1
    %2 = runtime convert runtime ty#1 -> ty#1(%1) -> ty#1
    _2 = %2: ty#1
    %3 = _1 + const int 1: ty#1
    %4 = runtime convert runtime ty#1 -> ty#1(%3) -> ty#1
    _1 = %4: ty#1
    goto bb1
  bb3:
    return _2
}
"
    );
}

#[test]
fn verum_dum_tail_return_lowers_valid_mir() {
    // `while true { ... return i }` never exits through its condition, so the
    // loop's after-block is dead. The implicit function return must not land
    // there: a `return` in that block is rejected for a value-returning
    // function.
    let dump = dump_source(
        r#"+++
locale = "en"
+++
fn f() → int {
    mut int i ← 0
    while true {
        i ← i + 1
        if i ≡ 3 {
            return i
        }
    }
}
main {
    print f()
}
"#,
    );
    assert!(dump.contains("bb0:"), "valid lowered dump must be emitted:\n{dump}");
}

#[test]
fn verum_dum_loop_in_vacuum_main_stays_valid() {
    // An intentional infinite loop in a void function still lowers: the sealed
    // after-block must not be the only terminator path.
    let dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    while true {
        print "x"
    }
}
"#,
    );
    assert!(dump.contains("bb0:"), "valid lowered dump must be emitted:\n{dump}");
}

#[test]
fn verum_fac_dum_tail_return_lowers_valid_mir() {
    // `fac { ... } dum verum` is the do-while spelling of `while true`: the
    // loop never exits through its synthesized test, so the after-block is
    // dead. The implicit function return must not land there, or a
    // value-returning function fails MIR validation.
    let dump = dump_source(
        r"functio f() → numerus { varia numerus i ← 0 fac { i ← i + 1 si i ≡ 4 ergo redde i * 10 } dum verum } incipit { nota f() }",
    );
    assert!(dump.contains("bb0:"), "valid lowered dump must be emitted:\n{dump}");
}

#[test]
fn lowers_rumpe_inside_fac_to_breakable_exit() {
    let dump = dump_source("functio exemplo() → numerus { fac { rumpe } cape err { redde 0 } redde 1 }");
    // WHY: the entry block must reach the after-block via the rumpe goto edge,
    // not be sealed unreachable. A broken CFG leaves the entry block dead and
    // the after-block unreachable.
    let entry = first_block_body(&dump);
    assert!(entry.contains("goto bb"), "fac rumpe entry must emit a goto exit edge: {dump}");
    assert!(
        !entry.contains("unreachable"),
        "fac entry must not be sealed unreachable: {dump}"
    );
    assert!(dump.contains("const int 1"), "fac rumpe must reach redde 1: {dump}");
}

#[test]
fn rejects_statement_level_stream_ad_for_mir() {
    let result = crate::driver::compile(
        &crate::Session::new(crate::Config::default().with_latin_locale()),
        "stream-ad.fab",
        r"functio f() → vacuum { ad 'noop:ping' { tuus { rumpe } } }",
        ModuleCompileRequest::default(),
    );
    assert!(
        !result.success(),
        "statement-level ad should fail parse: {:?}",
        result.diagnostics
    );
}

#[test]
fn loop_rumpe_target_wins_over_enclosing_fac() {
    let dump = dump_source(
        "functio praecedentia() → numerus { fac { varia numerus x ← 0 dum x ≺ 3 { x ← x + 1 si x ≡ 2 ergo rumpe } redde x } cape err { redde 0 } }",
    );
    // The rumpe inside the dum loop must resolve to the dum loop's exit (the
    // `redde x` after the loop, which is bb6 in this dump), not to the enclosing
    // fac's cape/error path (bb1/bb2/bb3).  We verify by checking that the block
    // containing the rumpe targets the loop-exit block, not any fac-internal block.
    assert!(
        dump.contains("bb7:\n    goto bb6"),
        "rumpe must break to the dum loop exit, not the enclosing fac catch\n{dump}"
    );
}

#[test]
fn lowers_rumpe_and_perge_to_loop_targets() {
    let dump = dump_source(
        "functio primus(numerus n) → numerus { varia numerus i ← 0 dum i ≺ n { i ← i + 1 si i ≺ 3 ergo perge rumpe } redde i }",
    );

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
    var _1: ty#1
  temps:
    %0: ty#3
    %1: ty#1
    %2: ty#1
    %3: ty#3
  bb0:
    _1 = const int 0: ty#1
    goto bb1
  bb1:
    %0 = _1 < _0: ty#3
    branch %0 bb2 bb3
  bb2:
    %1 = _1 + const int 1: ty#1
    %2 = runtime convert runtime ty#1 -> ty#1(%1) -> ty#1
    _1 = %2: ty#1
    %3 = _1 < const int 3: ty#3
    branch %3 bb4 bb5
  bb3:
    return _1
  bb4:
    goto bb1
  bb5:
    goto bb3
}
"
    );
}

#[test]
fn lowers_perge_inside_fac_to_enclosing_loop_head() {
    // Ruling R3: `perge` passes through a plain `fac` block to the enclosing
    // loop. The perge edge must goto the dum head (bb1), never the cape block.
    let dump = dump_source(
        "functio f(numerus n) → numerus { varia numerus i ← 0 dum i ≺ n { i ← i + 1 fac { si i ≡ 2 ergo perge } cape err { redde 0 } } redde i }",
    );
    assert!(dump.contains("bb1:\n    %0 = _1 < _0"), "dum head must be bb1: {dump}");
    let perge_edges = dump.matches("goto bb1").count();
    assert!(
        perge_edges >= 2,
        "perge inside fac must jump to the loop head alongside the back edge: {dump}"
    );
}

#[test]
fn lowers_perge_inside_fac_dum_to_the_condition_test() {
    // Ruling R3 (where `perge` lands): in `fac { } dum c`, `perge` goes to the
    // end of the body, so `c` is tested. The perge edge must goto the block
    // that evaluates the condition, never back to the body head.
    let dump = dump_source(
        "functio f(numerus n) → numerus { varia numerus i ← 0 fac { i ← i + 1 si i ≡ 2 ergo perge } dum i ≺ n redde i }",
    );
    let cond_block = dump
        .split("\n  bb")
        .find(|block| block.contains("_1 < _0"))
        .and_then(|block| block.split(':').next())
        .unwrap_or_else(|| panic!("condition block: {dump}"));
    let cond_edge = format!("goto bb{cond_block}\n");
    assert_eq!(
        dump.matches(&cond_edge).count(),
        2,
        "fallthrough and perge both reach the condition test (bb{cond_block}): {dump}"
    );
}

#[test]
fn closed_si_arms_do_not_emit_spurious_join_edges() {
    let dump = dump_source(
        "functio opta(numerus n) → numerus { varia numerus x ← n si x ≻ 0 { redde x } secus { x ← x + 1 } redde x }",
    );

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
    var _1: ty#1
  temps:
    %0: ty#3
    %1: ty#1
    %2: ty#1
  bb0:
    _1 = _0: ty#1
    %0 = _1 > const int 0: ty#3
    branch %0 bb1 bb2
  bb1:
    return _1
  bb2:
    %1 = _1 + const int 1: ty#1
    %2 = runtime convert runtime ty#1 -> ty#1(%1) -> ty#1
    _1 = %2: ty#1
    goto bb3
  bb3:
    return _1
}
"
    );
}

#[test]
fn edge_si_no_secus_lowers_to_single_arm_branch_and_join() {
    let dump = dump_source("functio noop_if_zero(numerus n) → vacuum { si n ≻ 0 ergo nota \"positive\" }");

    assert!(
        dump.contains("branch %0 bb1 bb2"),
        "si without secus must branch to body and continue: {dump}"
    );
    assert!(
        dump.contains("runtime diagnostic nota(const string sym#"),
        "body must emit the nota: {dump}"
    );
    assert!(dump.contains("goto bb2"), "body must jump to the join block: {dump}");
    assert!(dump.contains("bb2:\n    return"), "join block after si arm must return: {dump}");
    assert!(!dump.contains("bb3"), "si without secus must not produce a third block: {dump}");
}

#[test]
fn lowers_numeric_range_itera_ab_to_loop_cfg() {
    let dump = dump_source(
        r"functio range_sum() → numerus {
  varia numerus total ← 0
  itera ab 0‥4 sit i {
    total ← total + i
  }
  redde total
}",
    );

    assert!(dump.contains("var _1: ty#1"));
    assert!(dump.contains("_1 = const int 0: ty#1"));
    assert!(dump.contains("_2 = const int 4: ty#1"));
    assert!(dump.contains("_3 = const int 1: ty#1"));
    assert!(dump.contains("_1 < _2: ty#3"));
    assert!(dump.contains("_0 + _1: ty#1"));
    assert!(dump.contains("_1 + _3: ty#1"));
    assert!(!dump.contains("itera before iterator MIR lowering"));
}

#[test]
fn range_itera_stops_when_bounds_fail_to_lower() {
    use crate::hir::{DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirRangeKind};
    use crate::lexer::Symbol;
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let vacuum = types.primitive(Primitive::Vacuum);
    let span = crate::lexer::Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let unsupported_start = unsupported_range_expr(numerus, span, 0);
    let end =
        HirExpression { id: HirId(3), kind: HirExpressionKind::Literal(HirLiteral::Int(4)), ty: Some(numerus), span };
    let iter = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Intervallum {
            start: Box::new(unsupported_start),
            end: Box::new(end),
            step: None,
            kind: HirRangeKind::Exclusive,
        },
        ty: Some(numerus),
        span,
    };
    let expr = HirExpression { id: HirId(5), kind: HirExpressionKind::Vacua, ty: Some(vacuum), span };
    let body = HirBlock { statements: Vec::new(), expr: None, span, ..Default::default() };

    assert!(
        builder
            .lower_itera_expr(
                crate::hir::HirIteraMode::Ab,
                &[],
                DefId(0),
                Symbol(0),
                false,
                &iter,
                &body,
                &expr
            )
            .is_none()
    );
    assert_eq!(builder.blocks.len(), 1);
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_interval_clamp_recovery_before_interval_mir_lowering"
    );
}

#[test]
fn edge_empty_range_itera_ab_skips_loop_body() {
    let dump = dump_source(
        r"functio noop() → numerus {
  varia numerus total ← 0
  itera ab 0‥0 sit i {
    total ← total + i
  }
  redde total
}",
    );

    assert!(dump.contains("_0 = const int 0: ty#1"), "total must be initialized: {dump}");
    assert!(dump.contains("return _0"), "must return the unchanged total: {dump}");
    // The range itera lowering generates a loop CFG even for 0‥0; the
    // condition check ensures the body never executes at runtime.
    assert!(dump.contains("branch %"), "range itera must produce branches: {dump}");
}

#[test]
fn lowers_shaped_tensor_and_matrix_collections() {
    // AC-6 admits one unified shaped arm. The matrix source uses the same
    // rank-2 coordinate spelling as a tensor; its register cells are selected
    // through static MatrixCell projections behind the coordinate loop.
    let tensor_dump = dump_source(
        r"functio iterate(tensor<f32, [2, 3]> m) → vacuum {
  itera ex m apud [i, j] sit cell {
    nota i
    nota j
    nota cell
  }
}",
    );
    assert!(
        !tensor_dump.contains("itera collection before iterator MIR lowering"),
        "{tensor_dump}"
    );
    assert!(
        tensor_dump.contains("runtime collection tensor_get"),
        "tensor element binding must use TensorGet: {tensor_dump}"
    );
    assert!(
        tensor_dump.matches("branch ").count() >= 2,
        "rank-2 tensor needs two loop branches: {tensor_dump}"
    );

    let matrix_dump = dump_source(
        r"functio iterate(matrix<f32, [2, 3]> m) → vacuum {
  itera ex m apud [i, j] sit cell {
    nota i
    nota j
    nota cell
  }
}",
    );
    assert!(
        !matrix_dump.contains("itera collection before iterator MIR lowering"),
        "{matrix_dump}"
    );
    assert!(
        matrix_dump.contains(".cell0_0"),
        "matrix first cell must be bound: {matrix_dump}"
    );
    assert!(
        matrix_dump.contains(".cell1_2"),
        "matrix last cell must be bound: {matrix_dump}"
    );
    assert!(
        matrix_dump.matches("branch ").count() >= 2,
        "rank-2 matrix needs two loop branches: {matrix_dump}"
    );
}

#[test]
fn lowers_array_itera_ex_and_de_to_index_loops() {
    let ex_dump = dump_source(
        r"functio sumArray(lista<numerus> nums) → numerus {
  varia numerus total ← 0
  itera ex nums sit n {
    total ← total + n
  }
  redde total
}",
    );

    assert!(ex_dump.contains("runtime collection length(_0)"));
    assert!(ex_dump.contains("_3 = _0[_2]: ty#1"));
    assert!(ex_dump.contains("_1 + _3: ty#1"));
    assert!(!ex_dump.contains("itera collection before iterator MIR lowering"));

    let de_dump = dump_source(
        r"functio firstIndex(lista<numerus> nums) → numerus {
  itera de nums sit index {
    redde index
  }
  redde 0
}",
    );

    assert!(de_dump.contains("runtime collection length(_0)"));
    assert!(de_dump.contains("_2 = _1: ty#1"));
    assert!(de_dump.contains("return _2"));
    assert!(!de_dump.contains("itera collection before iterator MIR lowering"));
}

#[test]
fn lowers_lockstep_itera_to_one_aligned_index_walk() {
    // Need: N sources lower to ONE aligned index walk — the shared
    // length comes from the first source, each further source is guarded
    // equal before the loop, and every binder reads its own projection.
    let dump = dump_source(
        r"functio summaVecta(lista<numerus> ks, lista<numerus> vs) → numerus {
  varia numerus total ← 0
  itera ex ks, vs sit k, v {
    total ← total + k + v
  }
  redde total
}",
    );

    let length_calls = dump.matches("runtime collection length").count();
    assert_eq!(length_calls, 2, "one length read per source: {dump}");
    assert!(
        dump.contains("_3 = _4[_2]: ty#1") || dump.matches("[_").count() >= 2,
        "each binder reads its own projection: {dump}"
    );
    assert!(
        dump.contains("panic"),
        "the equal-length admission panics fail-closed before the walk: {dump}"
    );
    assert!(!dump.contains("itera collection before iterator MIR lowering"));
    assert!(!dump.contains("lockstep"));
}

#[test]
fn lockstep_itera_unequal_lengths_abort_fail_closed() {
    // The walk never truncates to the shorter source: the runtime admission
    // aborts before the first body visit (no partial output).
    let mut host = crate::mir::BufferHost::default();
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::mir::run_source(
            &Session::new(la_config().with_target(Target::HirTypeScript)),
            "lockstep-mismatch.fab",
            r"incipit {
  varia lista<numerus> ks ← [1, 2, 3]
  varia lista<numerus> vs ← [10, 20]
  itera ex ks, vs sit k, v {
    nota k + v
  }
}",
            &mut host,
        )
    }));
    assert!(failed.is_err(), "unequal lockstep lengths must abort");
    assert_eq!(
        host.last_abort.as_deref(),
        Some("itera lockstep sources must have equal length")
    );
    assert!(host.stdout_lines.is_empty(), "no partial rows before the abort");
}

#[test]
fn lockstep_itera_runs_aligned_walks_with_shared_coordinate() {
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "lockstep-run.fab",
        r#"incipit {
  varia lista<numerus> ks ← [1, 2, 3]
  varia lista<numerus> vs ← [10, 20, 30]
  varia lista<textus> ts ← ["a", "b", "c"]
  itera ex ks, vs sit k, v {
    nota k + v
  }
  itera ex ks, vs, ts apud [i] sit k, v, t {
    nota t
  }
}"#,
        &mut host,
    )
    .unwrap_or_else(|error| panic!("lockstep walks must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["11", "22", "33", "a", "b", "c"]);
}

#[test]
fn range_product_two_axes_walk_row_major_leftmost_outermost() {
    // NR-3: the range product is one ordered Cartesian construct — the first
    // range is the outer axis, so (i, j) visits row-major leftmost-outermost.
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "range-product-n2.fab",
        r"incipit {
  itera ab 0‥2, 0‥3 sit i, j {
    nota i * 10 + j
  }
}",
        &mut host,
    )
    .unwrap_or_else(|error| panic!("range product must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["0", "1", "2", "10", "11", "12"]);
}

#[test]
fn range_product_three_axes_preserve_every_binder() {
    // NR-3: all N binders stay live in the single shared body — the encoded
    // row proves i, j, and p each contribute their axis digit.
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "range-product-n3.fab",
        r"incipit {
  itera ab 0‥2, 0‥2, 0‥2 sit i, j, p {
    nota i * 100 + j * 10 + p
  }
}",
        &mut host,
    )
    .unwrap_or_else(|error| panic!("three-axis range product must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["0", "1", "10", "11", "100", "101", "110", "111"]);
}

#[test]
fn range_product_keeps_per_axis_step_and_inclusive_bounds() {
    // NR-3: each axis retains the single-range semantics — axis 0 is an
    // exclusive stepped walk (0, 2), axis 1 is inclusive (0, 1, 2).
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "range-product-semantics.fab",
        r"incipit {
  itera ab 0‥4 per 2, 0…2 sit i, j {
    nota i * 10 + j
  }
}",
        &mut host,
    )
    .unwrap_or_else(|error| panic!("mixed-bounds range product must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["0", "1", "2", "20", "21", "22"]);
}

#[test]
fn range_product_lowers_as_ordered_nest_without_zip_guard() {
    // NR-3 keep-class: the product lowers through per-axis range CFG only —
    // no lockstep walk, no list length read, no equal-length admission.
    let dump = dump_source(
        r"functio grid(numerus m, numerus n) → vacuum {
  itera ab 0‥m, 0‥n sit i, j {
    nota i
    nota j
  }
}",
    );
    assert!(
        !dump.contains("range-product itera"),
        "the product must lower instead of declining: {dump}"
    );
    assert!(!dump.contains("lockstep"), "a range product is never a zip: {dump}");
    assert!(
        !dump.contains("runtime collection length"),
        "no list length read feeds a range product: {dump}"
    );
    assert!(!dump.contains("panic"), "no equal-length guard guards a range product: {dump}");
    assert!(
        dump.matches("branch ").count() >= 6,
        "two axes need their own sign-split condition CFG: {dump}"
    );
}

#[test]
fn range_product_rumpe_exits_innermost_axis_and_perge_continues_it() {
    // NR-4R decision test — design ruling (2026-08-26): for the
    // N-ary range PRODUCT, `rumpe`/`perge` bind the INNERMOST axis — the
    // hand-nested-loop reading matching the leftmost-outermost row-major
    // contract; outer axes continue after a break. `for from` (zip) keeps
    // whole-construct exit. NR-3's MIR routes `rumpe_target` at the innermost
    // level (control.rs pushes the breakable context only there); this pins
    // that routing as the contract.
    //
    // Discrimination: if `rumpe` bound the whole product, the first break
    // would end the walk and rows "10"/"11" could never print — the second
    // row's presence proves the outer axis advanced through its increment
    // after the break. If `perge` bound an outer axis, the inner axis would
    // restart from its start instead of skipping one inner value, so "0"
    // would print again where "2" appears.
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "range-product-rumpe.fab",
        r"incipit {
  itera ab 0‥2, 0‥3 sit i, j {
    si j ≡ 2 {
      rumpe
    }
    nota i * 10 + j
  }
}",
        &mut host,
    )
    .unwrap_or_else(|error| panic!("rumpe range product must run: {error:?}"));
    assert_eq!(
        host.stdout_lines,
        ["0", "1", "10", "11"],
        "rumpe exits only the innermost axis; the outer axis continues: {:?}",
        host.stdout_lines
    );

    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "range-product-perge.fab",
        r"incipit {
  itera ab 0‥2, 0‥3 sit i, j {
    si j ≡ 1 {
      perge
    }
    nota i * 10 + j
  }
}",
        &mut host,
    )
    .unwrap_or_else(|error| panic!("perge range product must run: {error:?}"));
    assert_eq!(
        host.stdout_lines,
        ["0", "2", "10", "12"],
        "perge continues the innermost axis only, skipping one inner value per row: {:?}",
        host.stdout_lines
    );
}

#[test]
fn borrowed_receiver_itera_ex_lowers_by_pointee_with_by_value_identical_dump() {
    // MRL-2 flip of MRL-1's decline pins: a borrowed receiver (`de` param,
    // or a field read through one) classifies by pointee and lowers through
    // the same lanes as its by-value twin — byte-identical dump.
    let twin_dump = |mode: &str, source: &str| dump_source(&source.replace("MODUS", mode));

    let list_borrowed = twin_dump(
        "de",
        r"functio summa(MODUS lista<numerus> xs) → numerus {
  varia numerus total ← 0
  itera ex xs sit n {
    total ← total + n
  }
  redde total
}",
    );
    let list_by_value = twin_dump(
        "",
        r"functio summa(MODUS lista<numerus> xs) → numerus {
  varia numerus total ← 0
  itera ex xs sit n {
    total ← total + n
  }
  redde total
}",
    );
    assert!(
        !list_borrowed.contains("itera collection before iterator MIR lowering"),
        "itera ex over a de lista param must lower: {list_borrowed}"
    );
    assert_eq!(list_borrowed, list_by_value, "de lista receiver must match by-value twin");

    let field_borrowed = twin_dump(
        "de",
        r"genus Crater {
  varia lista<numerus> mensurae
}

functio summaCrateris(MODUS Crater c) → numerus {
  varia numerus total ← 0
  itera ex c.mensurae sit n {
    total ← total + n
  }
  redde total
}",
    );
    let field_by_value = twin_dump(
        "",
        r"genus Crater {
  varia lista<numerus> mensurae
}

functio summaCrateris(MODUS Crater c) → numerus {
  varia numerus total ← 0
  itera ex c.mensurae sit n {
    total ← total + n
  }
  redde total
}",
    );
    assert!(
        !field_borrowed.contains("itera collection before iterator MIR lowering"),
        "itera ex over a de struct param field must lower: {field_borrowed}"
    );
    assert_eq!(
        field_borrowed, field_by_value,
        "de struct field receiver must match by-value twin"
    );

    let map_borrowed = twin_dump(
        "de",
        r"functio summaPondereum(MODUS tabula<textus, numerus> pondera) → numerus {
  varia numerus total ← 0
  itera ex pondera sit v {
    total ← total + v
  }
  redde total
}",
    );
    let map_by_value = twin_dump(
        "",
        r"functio summaPondereum(MODUS tabula<textus, numerus> pondera) → numerus {
  varia numerus total ← 0
  itera ex pondera sit v {
    total ← total + v
  }
  redde total
}",
    );
    assert!(
        !map_borrowed.contains("itera collection before iterator MIR lowering"),
        "itera ex over a de tabula param must lower: {map_borrowed}"
    );
    // The `de` marker interns one extra `Ref` type, shifting later opaque
    // type-table ids by one (ty#31 vs ty#30); the lowering itself is
    // identical, so the map twins compare with type ids erased.
    assert_eq!(
        erase_type_ids(&map_borrowed),
        erase_type_ids(&map_by_value),
        "de tabula receiver must match by-value twin"
    );

    // OQ4: `itera de` key iteration shares the classifier — its borrowed arm
    // lowers through the same MapKeys lane as the by-value twin.
    let keys_borrowed = twin_dump(
        "de",
        r"functio numerateClaves(MODUS tabula<textus, numerus> pondera) → numerus {
  varia numerus total ← 0
  itera de pondera sit k {
    total ← total + pondera[k]
  }
  redde total
}",
    );
    let keys_by_value = twin_dump(
        "",
        r"functio numerateClaves(MODUS tabula<textus, numerus> pondera) → numerus {
  varia numerus total ← 0
  itera de pondera sit k {
    total ← total + pondera[k]
  }
  redde total
}",
    );
    assert!(
        !keys_borrowed.contains("itera collection before iterator MIR lowering"),
        "itera de over a de tabula param must lower: {keys_borrowed}"
    );
    assert_eq!(
        erase_type_ids(&keys_borrowed),
        erase_type_ids(&keys_by_value),
        "de tabula key iteration must match by-value twin"
    );
}

/// Need: iterating a `copia` lowers through a `copia ↦ lista<T>`
/// snapshot instead of failing closed.
#[test]
fn itera_ex_over_copia_lowers_through_a_list_snapshot() {
    let dump = dump_source(
        r"functio summa(copia<numerus> elementa) → numerus {
  varia numerus total ← 0
  itera ex elementa sit x {
    total ← total + x
  }
  redde total
}",
    );
    assert!(
        !dump.contains("itera collection before iterator MIR lowering"),
        "itera ex over a copia must lower: {dump}"
    );
    assert!(dump.contains("convert"), "copia walk reads a list snapshot: {dump}");
}

/// Erase opaque `ty#N` ids from a dump so twin comparisons ignore the
/// type-table interning shift a `de` marker's `Ref` wrapper introduces.
fn erase_type_ids(dump: &str) -> String {
    let mut parts = dump.split("ty#");
    let mut erased = String::from(parts.next().unwrap_or_default());
    for part in parts {
        erased.push_str("ty#");
        erased.push_str(part.trim_start_matches(|c: char| c.is_ascii_digit()));
    }
    erased
}

#[test]
fn borrowed_receiver_itera_runs_runtime_correct_results() {
    let source = r#"genus Crater {
  varia lista<numerus> mensurae
}

functio summa(de lista<numerus> xs) → numerus {
  varia numerus total ← 0
  itera ex xs sit n {
    total ← total + n
  }
  redde total
}

functio summaCrateris(de Crater c) → numerus {
  varia numerus total ← 0
  itera ex c.mensurae sit n {
    total ← total + n
  }
  redde total
}

functio summaPondereum(de tabula<textus, numerus> pondera) → numerus {
  varia numerus total ← 0
  itera ex pondera sit v {
    total ← total + v
  }
  redde total
}

functio numerateClaves(de tabula<textus, numerus> pondera) → numerus {
  varia numerus total ← 0
  itera de pondera sit k {
    total ← total + pondera[k]
  }
  redde total
}

incipit {
  varia lista<numerus> numeri ← [1, 2, 3]
  nota summa(numeri)
  sit Crater crater ← Crater { mensurae = [4, 5] }
  nota summaCrateris(crater)
  varia tabula<textus, numerus> pondera ← vacua
  pondera.pone("a", 10)
  pondera.pone("b", 32)
  nota summaPondereum(pondera)
  nota numerateClaves(pondera)
}
"#;
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "borrowed-itera.fab",
        source,
        &mut host,
    )
    .unwrap_or_else(|error| panic!("borrowed-receiver itera must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["6", "9", "42", "42"]);
}

#[test]
fn borrowed_tensor_receiver_itera_ex_lowers_like_its_by_value_twin() {
    // A borrowed receiver is classified by its pointee through the one
    // classifier, so a borrowed tensor walks the same lane as a by-value one
    // (the earlier decline pinned tensor admission as pending; it is landed).
    let twin = |mode: &str| {
        dump_source(
            &r"functio summaTensoris(MODUS tensor<numerus, [8]> t) → numerus {
  varia numerus total ← 0
  itera ex t sit x {
    total ← total + x
  }
  redde total
}"
            .replace("MODUS", mode),
        )
    };
    let borrowed = twin("de");
    assert!(
        !borrowed.contains("itera collection before iterator MIR lowering"),
        "itera ex over a de tensor param must lower: {borrowed}"
    );
    assert_eq!(
        erase_type_ids(&borrowed),
        erase_type_ids(&twin("")),
        "de tensor receiver must match by-value twin"
    );
}

#[test]
fn textus_itera_ex_lowers_to_index_loop_with_runtime_length() {
    let dump = dump_source(
        r#"functio numerumSeptem(textus s) → numerus {
  varia numerus count ← 0
  itera ex s sit c {
    sit textus t ← c ↦ textus
    si t ≡ "7" {
      count ← count + 1
    }
  }
  redde count
}"#,
    );
    assert!(
        !dump.contains("itera collection before iterator MIR lowering"),
        "itera ex over textus must lower: {dump}"
    );
    assert!(
        dump.contains("runtime collection length"),
        "the textus loop bound is the runtime character length: {dump}"
    );
    assert!(dump.contains("branch "), "the textus loop must produce loop CFG: {dump}");
}

#[test]
fn textus_itera_ex_runs_char_inspection_through_runner() {
    // Run-row law for need: `itera ex` over textus executes through
    // the MIR runner, yielding one character per iteration (the gradus
    // `_numeric` shape — convert-assign the lane binding and inspect it).
    let source = r#"functio numerumSeptem(textus s) → numerus {
  varia numerus count ← 0
  itera ex s sit c {
    sit textus t ← c ↦ textus
    si t ≡ "7" {
      count ← count + 1
    }
  }
  redde count
}

incipit {
  nota numerumSeptem("707")
  nota numerumSeptem("000")
  nota numerumSeptem("")
}"#;
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "textus-itera.fab",
        source,
        &mut host,
    )
    .unwrap_or_else(|error| panic!("textus itera ex must run: {error:?}"));
    assert_eq!(host.stdout_lines, ["2", "0", "0"]);
}

#[test]
fn textus_itera_de_and_scalar_receivers_keep_fail_closed_decline() {
    // Only `ex` admits text value iteration (`de` would invent an index law);
    // non-iterable scalars keep the generic decline fail-closed.
    let de_case = r"functio indices(textus s) → numerus {
  itera de s sit i {
    nota i
  }
  redde 0
}";
    let unit = analyze(de_case);
    let errors = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect_err("itera de over textus stays outside the ex-only admission")
        .into_iter()
        .map(|error| error.message)
        .collect::<Vec<_>>();
    assert!(
        errors
            .iter()
            .any(|message| message.contains("itera collection before iterator MIR lowering")),
        "itera de over textus must keep the decline: {errors:?}"
    );

    let scalar_case = r"functio overScalar(numerus n) → vacuum {
  itera ex n sit x {
    nota x
  }
}";
    // D19.4: a non-iterable source is now rejected at typecheck, before MIR.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let Err(errors) = crate::driver::analyze_source(&session, "test.fab", scalar_case, AnalyzeRequest::default())
    else {
        panic!("scalar itera ex must fail closed at analysis")
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("itera_source_not_iterable")),
        "non-iterable scalar must be rejected: {:?}",
        errors
            .iter()
            .map(|e| (e.code, e.issue()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn tensor_itera_ex_rank1_lowers_to_literal_bound_index_loop() {
    let source = r"functio sumTensor(tensor<numerus, [8]> t) → numerus {
  varia numerus total ← 0
  itera ex t sit x {
    total ← total + x
  }
  redde total
}";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the tensor itera loop MIR must validate");
    let dump = dump_program(lowered.validated.program());
    assert!(
        !dump.contains("itera collection before iterator MIR lowering"),
        "rank-1 tensor itera ex must lower: {dump}"
    );
    assert!(
        !dump.contains("runtime collection length"),
        "the tensor loop bound is the literal 8, not a runtime length intrinsic: {dump}"
    );
    assert!(dump.contains("branch "), "the tensor loop must produce loop CFG: {dump}");
    assert!(dump.contains('8'), "the literal lane count 8 must appear as the bound: {dump}");
}

#[test]
fn tensor_itera_ex_rank2_lowers_to_nested_coordinate_loops() {
    let dump = dump_source(
        r"functio sumGrid(tensor<f32, [2, 2]> t) → f32 {
  itera ex t apud [i, j] sit x {
    nota i
    nota j
    nota x
  }
  redde 0.0
}",
    );
    assert!(!dump.contains("itera collection before iterator MIR lowering"), "{dump}");
    assert!(
        dump.contains("runtime collection tensor_get"),
        "rank-2 tensor element binding must use TensorGet: {dump}"
    );
    assert!(
        dump.matches("branch ").count() >= 2,
        "rank-2 tensor needs outer and inner loops: {dump}"
    );
}

#[test]
fn tensor_itera_ex_rank3_lowers_three_nested_coordinate_loops() {
    let dump = dump_source(
        r"functio visitCube(tensor<numerus, [2, 2, 2]> cube) → vacuum {
  itera ex cube apud [i, j, k] sit cell {
    nota i
    nota j
    nota k
    nota cell
  }
}",
    );
    assert!(!dump.contains("itera collection before iterator MIR lowering"), "{dump}");
    assert!(
        dump.contains("runtime collection tensor_get"),
        "rank-3 tensor element binding must use TensorGet: {dump}"
    );
    assert!(
        dump.matches("branch ").count() >= 3,
        "rank-3 tensor needs three loop branches: {dump}"
    );
    assert!(
        dump.matches("var _").count() >= 4,
        "rank-3 loop needs three coordinate locals plus the element local: {dump}"
    );
}

#[test]
fn rejects_deferred_control_flow_constructs_with_explicit_diagnostics() {
    let iter_de_unit = analyze(
        r"functio iterare(tabula<textus, numerus> nums) → vacuum {
            itera de nums sit key { nota key }
        }",
    );
    let iter_de_dump = dump_analyzed_unit(iter_de_unit.application_view()).expect("map itera de lowers");
    assert!(iter_de_dump.contains("runtime collection keys("));
    assert!(iter_de_dump.contains("runtime collection length("));

    let iter_ex_unit = analyze(
        r"functio sumValues(tabula<textus, numerus> nums) → numerus {
            varia numerus total ← 0
            itera ex nums sit value {
                total ← total + value
            }
            redde total
        }",
    );
    let iter_ex_dump = dump_analyzed_unit(iter_ex_unit.application_view()).expect("map itera ex lowers");
    assert!(iter_ex_dump.contains("runtime collection values("));
    assert!(iter_ex_dump.contains("runtime collection length("));
    assert!(!iter_ex_dump.contains("itera ex over tabula before map value iteration MIR lowering"));

    // A bare arm name that is not a member of the matched set never binds: the
    // resolver refuses it at analysis, so it no longer reaches MIR lowering.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let Err(discerne_errors) = crate::driver::analyze_source(
        &session,
        "test.fab",
        "functio handle(numerus n) → vacuum { discerne n { casu x { nota x } } }",
        AnalyzeRequest::default(),
    ) else {
        panic!("binding discerne arm must fail closed at analysis")
    };
    assert!(
        discerne_errors
            .iter()
            .any(|error| error.issue() == Some("discerne_arm_not_member")),
        "a non-member discerne arm must be rejected: {:?}",
        discerne_errors
            .iter()
            .map(|e| (e.code, e.issue()))
            .collect::<Vec<_>>()
    );
}

#[test]
fn rejects_fabricated_iace_without_alternate_exit_type() {
    use crate::hir::{HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement, HirStatementKind};

    let mut unit = analyze("functio fail() → numerus { redde 0 }");
    let textus = unit.types.primitive(crate::semantic::Primitive::Textus);
    let span = crate::lexer::Span::default();
    let crate::hir::HirItemKind::Function(function) = &mut unit.hir.items[0].kind else {
        panic!("expected function");
    };
    function.err_ty = None;
    function.body = Some(crate::hir::HirBlock {
        statements: vec![HirStatement {
            id: HirId(10),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Throw(Box::new(HirExpression {
                    id: HirId(12),
                    kind: HirExpressionKind::Literal(HirLiteral::String(crate::lexer::Symbol(99))),
                    ty: Some(textus),
                    span,
                })),
                ty: Some(unit.types.primitive(crate::semantic::Primitive::Vacuum)),
                span,
            }),
            span,
        }],
        expr: None,
        span,
        ..Default::default()
    });

    let errors = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect_err("fabricated iace without ⇥ should fail");
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].issue,
        "unsupported_mir_lowering_iace_without_a_declared_alternate_exit_type"
    );
}

#[test]
fn lowers_fac_cape_iace_to_local_handler_edge() {
    let dump = dump_source(r#"functio handled() → numerus { fac { iace "bad" } cape err { redde 0 } redde 1 }"#);

    assert!(dump.starts_with("function f0 -> ty#1 {\n"));
    assert!(dump.contains("locals:\n    let _0: ty#0\n"));
    assert!(dump.contains("%0 = const string sym#"));
    assert!(dump.contains("_0 = %0: ty#0\n    goto bb1"));
    assert!(dump.contains("bb1:\n    %1 = const int 0: ty#1\n    return %1"));
    assert!(!dump.contains("return_error"));
}

#[test]
fn mori_ending_a_cape_body_keeps_mir_valid() {
    // A body that ends in `mori` diverges before any error edge can enter
    // the handler. The catch is dead, but the handler must not leave the
    // join as an orphaned successor target of an unreachable block.
    let dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    do {
        print "in"
        panic "x"
    } catch e {
        print "caught"
    }
}
"#,
    );

    assert!(dump.contains("bb0:"), "{dump}");
}

#[test]
fn lowers_trap_failable_call_to_try_call_carrier_wrap_never_return_error() {
    // UT: `capta` lowers the failable call through the existing try_call
    // whose error block wraps the payload into the tagged `thrown` variant
    // and joins. The trapped error must never reach return_error inside the
    // trapping function (the callee's own return_error is its channel, not an escape).
    let dump = dump_source(
        r#"
functio fail() → numerus ⇥ textus { iace "bad" }
functio safe() → vacuum {
    sit _ r ← capta { fail() }
    discerne r {
        casu returned sit value { nota value }
        casu thrown sit error { nota error }
    }
}
"#,
    );

    assert!(
        dump.contains("function f0 -> ty#1 ⇥ ty#0"),
        "the failable callee keeps its channel: {dump}"
    );
    let (_, trapping_fn) = dump
        .split_once("function f1 -> ")
        .expect("the trapping function is emitted");
    let trapping_fn = trapping_fn
        .split_once("function f2 -> ")
        .map_or(trapping_fn, |(f1, _)| f1);
    assert!(
        trapping_fn.contains("try_call def#"),
        "the trapped call must ride the existing try_call: {trapping_fn}"
    );
    assert!(
        !trapping_fn.contains("return_error"),
        "a trapped error never reaches return_error: {trapping_fn}"
    );
}

#[test]
fn lowers_trap_iace_to_tagged_carrier_wrap() {
    // An explicit `iace` inside the trap body wraps into the `thrown` variant
    // instead of propagating; its no-normal-return path still lowers cleanly.
    let dump = dump_source(r#"functio safe() → vacuum { sit _ r ← capta { iace "bad" } nota r }"#);

    assert!(dump.contains("goto bb"), "trap lowering produced control flow: {dump}");
    assert!(
        dump.contains("construct variant def#"),
        "the captured iace must construct a tagged variant: {dump}"
    );
    assert!(
        !dump.contains("return_error"),
        "a trapped iace never reaches return_error: {dump}"
    );
}

#[test]
fn lowers_trap_thrown_variant_payload_projection() {
    // `thrown` binds the error slot of `trapped<R, T>` directly. A payload
    // projection inside that arm must use the applied error type.
    let dump = dump_source(
        r#"
        genus Errata { varia textus message }
        functio fail() → numerus ⇥ Errata { iace Errata { message = "bad" } }
        functio inspect() → vacuum {
            sit _ r ← capta { fail() }
            discerne r {
                casu thrown sit error { nota error.message }
                casu returned sit value { nota "success" }
            }
        }
        "#,
    );
    assert!(
        dump.contains("_1 = _0.def#") && dump.contains("runtime diagnostic nota(_1."),
        "the thrown payload field projection should lower: {dump}"
    );
}

#[test]
fn runs_trap_returned_variant_collection_payload_projection() {
    let source = r"
        functio make() → lista<numerus> { redde [1, 2] }
        incipit {
            sit _ r ← capta { make() }
            discerne r {
                casu returned sit values { nota values.longitudo() }
                casu thrown sit error { nota -1 }
            }
        }
        ";
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(
        &Session::new(la_config().with_target(Target::HirTypeScript)),
        "trap-returned-list.fab",
        source,
        &mut host,
    )
    .expect("tagged trap payload projection should run");
    assert_eq!(host.stdout_lines, ["2"]);
}

#[test]
fn lowers_trap_inside_fac_routes_to_innermost_boundary() {
    // `fac { capta { fail() } } cape err { … }`: the trap is the innermost
    // boundary, so the call wraps into the trap carrier — the outer cape
    // handler is not entered by the trapped call.
    let dump = dump_source(
        r#"
functio fail() → numerus ⇥ textus { iace "bad" }
functio safe() → vacuum {
    fac {
        sit _ r ← capta { fail() }
        discerne r {
            casu returned sit value { nota value }
            casu thrown sit error { nota error }
        }
    } cape err {
        nota err
    }
}
"#,
    );

    let (_, trapping_fn) = dump
        .split_once("function f1 -> ")
        .expect("the trapping function is emitted");
    let trapping_fn = trapping_fn
        .split_once("function f2 -> ")
        .map_or(trapping_fn, |(f1, _)| f1);
    assert!(
        !trapping_fn.contains("return_error"),
        "no alternate exit escapes the nested boundaries: {trapping_fn}"
    );
    assert!(
        trapping_fn.contains("try_call def#"),
        "the trapped call rides try_call: {trapping_fn}"
    );
}

#[test]
fn lowers_fac_cape_failable_call_to_try_call_edge() {
    let dump = dump_source(
        r#"
functio fail() → numerus ⇥ textus { iace "bad" }
functio safe() → numerus { fac { redde fail() } cape err { redde 0 } }
"#,
    );

    assert!(dump.contains("function f0 -> ty#1 ⇥ ty#0"));
    assert!(dump.contains("function f1 -> ty#1"));
    assert!(
        dump.contains("try_call def#4096()"),
        "fac body should still lower the failable call through try_call: {dump}"
    );
    assert!(
        dump.contains("error _0 -> bb"),
        "cape handler should receive the propagated error binding: {dump}"
    );
    assert!(
        dump.contains("const int 0: ty#1"),
        "cape handler should still return the recovery literal: {dump}"
    );
}

#[test]
fn lowers_dum_cape_iace_to_handler_and_loop_exit() {
    let dump = dump_source(
        r#"functio loop(bivalens ready) → numerus { varia numerus x ← 0 dum ready { iace "bad" } cape err { x ← 1 } redde x }"#,
    );

    assert!(dump.contains("branch _0 bb4 bb5"));
    assert!(dump.contains("_2 = %0: ty#0\n    goto bb1"));
    assert!(dump.contains("bb1:\n    _1 = const int 1: ty#1\n    goto bb2"));
    assert!(dump.contains("bb2:\n    return _1"));
}

#[test]
fn lowers_si_arm_cape_iace_to_arm_handler() {
    let dump = dump_source(
        r#"functio choose(bivalens ready) → numerus { si ready { iace "bad" } cape err { redde 0 } secus { redde 2 } redde 1 }"#,
    );

    assert!(dump.contains("branch _0 bb1 bb2"));
    assert!(dump.contains("_1 = %0: ty#0\n    goto bb4"));
    assert!(dump.contains("bb2:\n    %2 = const int 2: ty#1\n    return %2"));
    assert!(dump.contains("bb4:\n    %1 = const int 0: ty#1\n    return %1"));
    assert!(!dump.contains("return_error"));
}

#[test]
fn lowers_si_chain_inside_cape_handler_to_reachable_blocks() {
    let dump = dump_source(
        r#"
discretio FormaError {
    FormaInvalida { textus causa }
}
discretio NnError {
    DimensioNegativa { textus causa },
    DimensioSupraLimitem { textus causa },
    ProductumSupraLimitem { textus causa },
    GradusMismatch { textus causa },
    Incompatibilis { textus causa },
    FormaMismatch { textus causa },
    TypoMismatch { textus causa },
    ElementaMismatch { textus causa }
}
functio causa(FormaError e) → textus {
    discerne e {
        casu FormaInvalida sit causa { redde causa }
    }
}
functio mensura(lista<numerus> x, lista<numerus> w) → numerus ⇥ FormaError {
    si x.longitudo() ≢ 2 {
        iace finge FormaInvalida { causa = "matmul requires rank-2 operands" }
    }
    redde w.longitudo()
}
functio addendum(numerus a, numerus b) → numerus ⇥ FormaError {
    si a ≺ 0 {
        iace finge FormaInvalida { causa = "shapes not broadcastable" }
    }
    redde a + b
}
functio typo_par_tres(lista<numerus> a, lista<numerus> b, lista<numerus> c) → bivalens ⇥ NnError {
    sit textus ta ← "f32"
    sit textus tb ← "f32"
    sit textus tc ← "f32"
    si ta ≢ tb aut tb ≢ tc {
        iace finge TypoMismatch { causa = "dtype mismatch" }
    }
    si ta ≢ "f32" {
        iace finge TypoMismatch { causa = "unsupported dtype for nn primitive" }
    }
    redde verum
}
functio linear(lista<numerus> x, lista<numerus> w, lista<numerus> b) → numerus ⇥ NnError {
    sit lista<numerus> fx ← x
    sit lista<numerus> fw ← w
    si fx.longitudo() ≢ 2 {
        iace finge GradusMismatch { causa = "linear requires rank-2 input" }
    }
    si fw.longitudo() ≢ 2 {
        iace finge GradusMismatch { causa = "linear requires rank-2 weight" }
    }
    sit numerus m ← fx.accipe(0) vel 1
    sit numerus k ← fx.accipe(1) vel 1
    sit numerus n ← fw.accipe(1) vel 1
    si k ≢ (fw.accipe(0) vel 1) {
        iace finge Incompatibilis { causa = "inner dimensions mismatch" }
    }
    sit bivalens _ ← typo_par_tres(x, w, b)
    sit lista<numerus> fb ← b
    si fb.longitudo() ≡ 1 {
        si (fb.accipe(0) vel 1) ≢ n {
            iace finge FormaMismatch { causa = "bias does not match output width" }
        }
    }
    secus {
        si fb.longitudo() ≡ 2 {
            si (fb.accipe(0) vel 1) ≢ m aut (fb.accipe(1) vel 1) ≢ n {
                iace finge FormaMismatch { causa = "bias does not match output shape" }
            }
        }
        secus {
            iace finge FormaMismatch { causa = "bias must be per-channel or output-shaped" }
        }
    }
    fac {
        sit numerus prediction ← mensura(x, w)
        redde addendum(prediction, n)
    }
    cape err {
        sit textus c ← causa(err)
        si c ≡ "matmul requires rank-2 operands" {
            iace finge GradusMismatch { causa = c }
        }
        si c ≡ "inner dimensions mismatch" {
            iace finge Incompatibilis { causa = c }
        }
        si c ≡ "dtype mismatch" {
            iace finge TypoMismatch { causa = c }
        }
        si c ≡ "element count above ceiling" {
            iace finge ProductumSupraLimitem { causa = c }
        }
        si c ≡ "dimension above ceiling" {
            iace finge DimensioSupraLimitem { causa = c }
        }
        si c ≡ "negative dimension" {
            iace finge DimensioNegativa { causa = c }
        }
        si c ≡ "shapes not broadcastable" {
            iace finge FormaMismatch { causa = c }
        }
        iace finge FormaMismatch { causa = c }
    }
}
"#,
    );
    assert!(dump.contains("bb0:"), "{dump}");
    assert!(!dump.contains("not reachable from entry"), "{dump}");
}

#[test]
fn synthetic_path_callee_inside_cape_loses_failable_try_call() {
    // Bug shape: the callee's function type is dropped (`ty: None`), so the
    // direct-def path cannot recover failable-ness and emits a plain `Call`;
    // the cape handler is never referenced and its si-chain orphans.
    let errors = synthetic_path_cape_lowering(false).expect_err("expected the orphaned-handler reachability error");
    assert!(
        errors
            .iter()
            .any(|error| error.issue.contains("not_reachable_from_entry")),
        "expected an orphaned-handler reachability error, got {errors:?}"
    );
}

#[test]
fn synthetic_path_callee_with_type_inside_cape_lowers_failable() {
    // Fix shape: the rewritten callee keeps its function type, so the
    // direct-def path falls back to the callee type and emits the try-call —
    // the handler stays reachable and the MIR validates.
    let dump = synthetic_path_cape_lowering(true).expect("synthetic-path cape lowering should succeed");
    assert!(
        dump.contains("try_call"),
        "expected a try_call to the synthetic callee, got {dump}"
    );
}

/// Lower the gradus `_quantitas_valid` shape with the fac-body callee rewritten
/// to a synthetic `Path` — simulating faber's package-MIR namespace rewrite
/// with (`preserve_ty`) or without (`!preserve_ty`) the callee function type.
fn synthetic_path_cape_lowering(preserve_ty: bool) -> Result<String, Vec<crate::mir::MirError>> {
    let source = r#"
discretio FormaError {
    FormaInvalida { textus causa }
}
discretio NnError {
    DimensioNegativa { textus causa },
    DimensioSupraLimitem { textus causa },
    ProductumSupraLimitem { textus causa },
    FormaMismatch { textus causa }
}
functio causa(FormaError e) → textus {
    discerne e {
        casu FormaInvalida sit causa { redde causa }
    }
}
functio quantitas(lista<numerus> f) → numerus ⇥ NnError {
    fac {
        redde mensura(f)
    }
    cape err {
        sit textus c ← causa(err)
        si c ≡ "negative dimension" {
            iace finge DimensioNegativa { causa = c }
        }
        iace finge FormaMismatch { causa = c }
    }
}
functio mensura(lista<numerus> f) → numerus ⇥ FormaError {
    si f.longitudo() ≻ 100 {
        iace finge FormaInvalida { causa = "too many" }
    }
    redde f.longitudo()
}
"#;
    let mut unit = analyze(source);

    let mensura_def = unit
        .hir
        .items
        .iter()
        .find_map(|item| {
            if let HirItemKind::Function(function) = &item.kind {
                (unit.interner.resolve(function.name) == "mensura").then_some(item.def_id)
            } else {
                None
            }
        })
        .expect("mensura function def");

    use crate::hir::visit::{HirVisitorMut, walk_expr_mut};
    // The analyzer leaves direct-call callee paths untyped; the package
    // rewrite must COMPUTE the function type (here from the HIR signature,
    // in faber from the resolver's file-interface `FuncSig`).
    let mensura_item = unit
        .hir
        .items
        .iter()
        .find(|item| item.def_id == mensura_def)
        .expect("mensura item");
    let HirItemKind::Function(mensura_function) = &mensura_item.kind else {
        unreachable!("mensura is a function item");
    };
    let mensura_function_ty = unit.types.function(crate::semantic::FuncSig {
        type_params: Vec::new(),
        params: mensura_function
            .params
            .iter()
            .map(|param| crate::semantic::ParamType {
                ty: param.ty,
                mode: crate::semantic::SemanticParamMode::Owned,
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect(),
        ret: mensura_function.ret_ty.expect("mensura return type"),
        err: mensura_function.err_ty,
        is_async: false,
        is_generator: false,
    });
    struct SyntheticCalleeRewriter {
        mensura_def: DefId,
        function_ty: Option<TypeId>,
    }
    impl HirVisitorMut for SyntheticCalleeRewriter {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::Call(callee, ..) = &mut expr.kind
                && let HirExpressionKind::Path(def_id) = callee.kind
                && def_id == self.mensura_def
            {
                callee.kind = HirExpressionKind::Path(DefId(2_000_000_000));
                callee.ty = self.function_ty;
            }
            walk_expr_mut(self, expr);
        }
    }
    crate::hir::visit::walk_program_mut(
        &mut SyntheticCalleeRewriter { mensura_def, function_ty: preserve_ty.then_some(mensura_function_ty) },
        &mut unit.hir,
    );

    match lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()) {
        Ok(lowered) => Ok(crate::mir::dump_program(lowered.validated.program())),
        Err(errors) => Err(errors),
    }
}
