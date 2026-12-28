use super::*;

#[test]
fn lowers_empty_function_shell_to_mir_dump() {
    let dump = dump_source("functio saluta() {}");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

// ===========================================================================
// Section B: Constants, literals, return values
// ===========================================================================

#[test]
fn lowers_top_level_static_as_entry_prefix_local() {
    // The top-level constant is `generis` (a static, design note-design note) or, since
    // st1, a top-level `fixum T X = e`; both spellings carry the same HIR
    // constant. MIR entry lowering (`mir/lower.rs::lower_entry`) lowers every
    // top-level `HirItemKind::Constant` item as a local prefixed onto the
    // entry function; there is no separate MIR-level static/global
    // representation.
    let dump = dump_source(
        r"
fixum signatus age = 25

incipit {
    nota age
}
",
    );

    assert!(dump.contains("let _0: ty#1"));
    assert!(dump.contains("_0 = const signed 25: ty#1"));
    assert!(dump.contains("runtime diagnostic nota(_0)"));
    assert!(!dump.contains("top-level const"));
}

#[test]
fn top_level_const_constant_lowers_like_the_static_including_the_hole() {
    // st1 R1/R2: `fixum T X = e` and `fixum _ X = e` at top level are the
    // same constant the `generis` spelling names; `_` infers the type.
    let static_dump = dump_source("fixum signatus age = 25\n\nincipit {\n    nota age\n}\n");
    for spelling in ["fixum signatus age = 25", "fixum _ age = 25"] {
        let dump = dump_source(&format!("{spelling}\n\nincipit {{\n    nota age\n}}\n"));
        assert_eq!(dump, static_dump, "{spelling}");
    }
}

#[test]
fn lowers_top_level_static_paths_inside_functions() {
    // design note retired top-level `fixum`; the top-level equivalent is `generis`.
    let dump = dump_source(
        r"
fixum signatus answer = 42

functio readAnswer() → signatus {
    redde answer
}
",
    );

    assert!(dump.contains("let _0: ty#1"));
    assert!(dump.contains("_0 = const signed 42: ty#1"));
    assert!(dump.contains("return _0"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn top_level_conversion_init_rejects_as_top_level_binding() {
    // Used to prove: an item-scope `↤` conversion-directed initializer
    // lowers through the shared conversion owner exactly once. design note retired
    // top-level `fixum`/`varia` (SEM062); `generis` statics accept only a
    // compile-time-evaluable `=` initializer (design note), which `↤` (a runtime
    // conversion) can never be — `generis`'s own grammar only accepts `=`.
    // There is no static equivalent for this fixture; assert the rejection.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let source = r#"
sit signatus answer ↤ "42"

incipit {
    nota answer
}
"#;
    let Err(errors) = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) else {
        panic!("item-scope ↤ init must fail closed at analysis (SEM062)")
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::TopLevelBinding)),
        "expected TopLevelBinding rejection: {:?}",
        errors.iter().map(|e| e.diagnostic_id).collect::<Vec<_>>()
    );
}

#[test]
fn lowers_atomic_methods_to_dedicated_mir_intrinsics() {
    let dump = dump_source(
        r"
functio atomic_ops(varia atomic<i32> cell, i32 value) → bivalens {
    sit i32 loaded ← cell.load()
    cell.store(value)
    sit i32 old ← cell.exchange(loaded)
    redde cell.compare_exchange(old, value)
}
",
    );

    assert!(dump.contains("runtime atomic load(_0)"));
    assert!(dump.contains("runtime atomic store(_0, _1)"));
    assert!(dump.contains("runtime atomic exchange(_0, _2)"));
    assert!(dump.contains("runtime atomic compare_exchange(_0, _3, _1)"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_function_params_into_mir_params() {
    let dump = dump_source("functio saluta(textus nomen, signatus aetas) {}");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  params:
    _0: ty#0
    _1: ty#1
  locals:
    let _0: ty#0
    let _1: ty#1
  bb0:
    return
}
"
    );
}

#[test]
fn lowers_function_params_as_mir_locals() {
    let unit = analyze("functio saluta(textus nomen, signatus aetas) {}");
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];

    assert_eq!(function.params.len(), 2);
    assert_eq!(function.locals.len(), 2);
    assert_eq!(function.params[0].local, function.locals[0].id);
    assert_eq!(function.params[1].local, function.locals[1].id);
    assert!(!function.locals[0].mutable);
    assert!(!function.locals[1].mutable);
}

#[test]
fn scalar_mut_param_preserves_in_mode_through_mir_lowering() {
    let source = r#"
functio duplica(varia signatus value) → vacuum {
    value ← value * 2
}

incipit {
    nota "mutabile"
    varia signatus value ← 3
    duplica(varia value)
    nota value
    nota "salve"
}
"#;
    let unit = analyze(source);
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("MIR lowering succeeds");
    let function = &program.functions[0];

    assert_eq!(function.params[0].mode, MirParamMode::MutRef);
    assert!(function.locals[0].mutable, "in parameter must be writable in MIR");
    assert!(function.blocks[0].statements.iter().any(|statement| {
        matches!(
            &statement.kind,
            MirStatementKind::Assign { place, .. } if *place == MirPlace::local(function.params[0].local)
        )
    }));
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn scalar_mut_param_write_is_visible_to_the_caller() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

    let source = r#"
functio duplica(varia signatus value) → vacuum {
    value ← value * 2
}

incipit {
    nota "mutabile"
    varia signatus value ← 3
    duplica(varia value)
    nota value
    nota "salve"
}
"#;
    let out = run_source_clif_jit(&ClifRunRequest::latin("scalar-mut-param.fab", source));
    assert_eq!(out.assert_ok(), &["mutabile", "6", "salve"]);
}

// ===========================================================================
// Section C: Matrix / vector / tensor operations
// ===========================================================================

#[test]
fn lowers_matrix_elementwise_method_to_matrix_cells() {
    let dump = dump_source(
        r"
functio matrix_ops(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> {
    redde a.addita(b)
}
",
    );

    assert!(dump.contains("_0.cell0_0 + _1.cell0_0"), "{dump}");
    assert!(dump.contains("_0.cell0_1 + _1.cell0_1"), "{dump}");
    assert!(dump.contains("_0.cell1_0 + _1.cell1_0"), "{dump}");
    assert!(dump.contains("_0.cell1_1 + _1.cell1_1"), "{dump}");
    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_matmul_to_cell_mul_add() {
    let dump = dump_source(
        r"
functio product(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> {
    redde a.matmul(b)
}
",
    );

    assert!(dump.contains("_0.cell0_0 * _1.cell0_0"), "{dump}");
    assert!(dump.contains("_0.cell0_1 * _1.cell1_0"), "{dump}");
    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_apply_to_cell_lane_mul_add() {
    let dump = dump_source(
        r"
functio apply(matrix<f32, [2, 2]> m, vector<f32, magnitudo 2> v) → vector<f32, magnitudo 2> {
    redde m.applica(v)
}
",
    );

    assert!(dump.contains("_0.cell0_0 * _1.lane0"), "{dump}");
    assert!(dump.contains("_0.cell0_1 * _1.lane1"), "{dump}");
    assert!(dump.contains("construct vector"), "{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_transpose_to_cell_permutation() {
    let dump = dump_source(
        r"
functio swap(matrix<f32, [2, 2]> m) → matrix<f32, [2, 2]> {
    redde m.transpose()
}
",
    );

    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(dump.contains("_0.cell0_1"), "{dump}");
    assert!(dump.contains("_0.cell1_0"), "{dump}");
    assert!(!dump.contains('*'), "transpose is a pure permutation, no arithmetic\n{dump}");
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_matrix_transpose_non_square_swaps_shape() {
    let dump = dump_source(
        r"
functio swap(matrix<f32, [2, 3]> m) → matrix<f32, [3, 2]> {
    redde m.transpose()
}
",
    );

    // Result [3, 2]: row-major fields visit receiver cells column-major.
    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(
        dump.contains("[_0.cell0_0, _0.cell1_0, _0.cell0_1, _0.cell1_1, _0.cell0_2, _0.cell1_2]"),
        "transpose [2,3]→[3,2] must permute receiver cells column-major\n{dump}"
    );
    assert!(!dump.contains("matrix method before MIR lowering"), "{dump}");
}

#[test]
fn lowers_vector_norma_to_sqrt_of_dot() {
    // R-W3-lane (wave3 residual C-1): assert the full sum-of-squares structure.
    // The prior `contains(".lane0")` OR-fallback was near-vacuous for any vector dump.
    let dump = dump_source(
        r"
functio length(vector<f32, magnitudo 3> v) → f32 {
    redde v.norm()
}
",
    );
    assert!(dump.contains("sqrt"), "norm must lower through sqrt\n{dump}");
    assert!(
        dump.contains("_0.lane0 * _0.lane0"),
        "norm must square lane0 for dot(v,v)\n{dump}"
    );
    assert!(
        dump.contains("_0.lane1 * _0.lane1"),
        "norm must square lane1 for vector<f32,magnitudo 3>\n{dump}"
    );
    assert!(
        dump.contains("_0.lane2 * _0.lane2"),
        "norm must square lane2 for vector<f32,magnitudo 3>\n{dump}"
    );
}

#[test]
fn lowers_matrix_invert_2x2_to_det_and_option() {
    let dump = dump_source(
        r"
functio inv(matrix<f32, [2, 2]> m) → matrix<f32, [2, 2]> ∪ nihil {
    redde m.inversa()
}
",
    );
    assert!(
        dump.contains("construct matrix"),
        "inversa must build a matrix in the some arm\n{dump}"
    );
    assert!(dump.contains("some("), "inversa must wrap the matrix in option some\n{dump}");
    assert!(
        dump.contains("none"),
        "inversa must produce option none for singular input\n{dump}"
    );
}

#[test]
fn lowers_matrix_materialize_from_nested_list() {
    let dump = dump_source(
        r"
functio identitas() → matrix<f32, [2, 2]> {
    redde [[1.0, 0.0], [0.0, 1.0]] ↦ matrix<f32, [2, 2]>
}
",
    );

    assert!(dump.contains("construct matrix"), "{dump}");
    assert!(dump.contains("const float 1.0") || dump.contains("const float 1"), "{dump}");
}

#[test]
fn lowers_explicit_no_value_return_as_trivial_return() {
    let dump = dump_source("functio saluta() → vacuum { redde }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

#[test]
fn gpu_builtin_call_never_reaches_mir_lowering() {
    // A thread-id builtin is a raw lane id (gpu-reset rule 12.5): user source
    // that calls one is rejected at check time, so HIR-to-MIR lowering only
    // sees builtin reads the compiler binds itself (lane parameters).
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let errors = crate::driver::analyze_source(
        &session,
        "test.fab",
        r"
@ nucleum
functio index() → u32 {
    redde global_invocation_x()
}
",
        AnalyzeRequest::default(),
    )
    .err()
    .expect("a user-written thread-id call is rejected");

    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::KernelRawLaneId)),
        "{errors:?}"
    );
}

#[test]
fn lowers_primitive_constants_and_explicit_return() {
    let dump = dump_source(
        r#"functio constantes() → bivalens {
  varia textus t ← "salve"
  varia fractus f ← 1.5
  varia bivalens b ← verum
  redde b
}"#,
    );

    assert_eq!(
        dump,
        // `varia` (Batch E) and `verum` (Batch C) are tokenless, so they are
        // interned as identifiers and shift the string constant's symbol
        // index (sym#6 rather than sym#4).
        "\
function f0 -> ty#3 {
  locals:
    var _0: ty#0
    var _1: ty#2
    var _2: ty#3
  bb0:
    _0 = const string sym#6: ty#0
    _1 = const float 1.5: ty#2
    _2 = const bool true: ty#3
    return _2
}
"
    );
}

#[test]
fn lowers_empty_to_empty_collection_aggregates() {
    let dump = dump_source(
        r"functio inanes() → signatus {
  sit lista<signatus> numeri ← vacua
  sit tabula<textus, numerus> pondera ← vacua
  sit copia<textus> nomina ← vacua
  redde 0
}",
    );

    assert!(dump.contains("construct array:"));
    assert!(dump.contains("construct map:"));
    assert!(dump.contains("construct set:"));
    assert!(dump.contains("[]"));
    assert!(dump.contains("{}"));
}

#[test]
fn lowers_tensor_empty_to_rank_zero_aggregate() {
    let dump = dump_source(
        r"functio empty_tensor() → signatus {
  sit tensor<f32, []> grid ← vacua
  redde 0
}",
    );

    assert!(dump.contains("construct tensor:"));
}

#[test]
fn lowers_class_method_calls_with_explicit_receiver_param() {
    let dump = dump_source(
        r"genus Capsa {
  varia signatus n = 1
  functio value() → signatus { redde ego.n }
}

incipit {
  sit _ c ← Capsa { n = 4 }
  nota c.value()
}",
    );

    assert!(dump.contains("function f0 -> ty#1 {\n  params:\n    _0:"));
    assert!(dump.contains("return _0.sym#"));
    assert!(dump.contains("%1 = call def#"));
    assert!(dump.contains("runtime diagnostic nota(%1)"));
}

#[test]
fn lowers_non_nullable_coalesce_without_requiring_nullable_lhs() {
    let dump = dump_source(
        r"incipit {
  sit _ zero ← 0
  nota zero vel 999
}",
    );

    assert!(dump.contains("option coalesce("));
    assert!(dump.contains("runtime diagnostic nota("));
}

#[test]
fn lowers_coalesce_with_effectful_fallback_to_a_nil_branch() {
    // Operator ruling 2026-09-24: `vel` short-circuits like `et`/`aut` — the
    // fallback runs only when the left operand is `nihil`, so an effectful
    // fallback must lower into its own block behind a nil check.
    let dump = dump_source(
        r"
functio forte() → signatus ∪ nihil { redde nulla }
functio latus() → signatus {
    nota 1
    redde 9
}
incipit {
  sit signatus x ← forte() vel latus()
  nota x
}",
    );
    let entry = dump.split("function f2").nth(1).unwrap_or_default();
    assert!(!entry.contains("option coalesce("), "{entry}");
    assert!(entry.contains("= is_nil %"), "{entry}");
    assert!(entry.contains("option unwrap_assume("), "{entry}");
    let calls: Vec<usize> = entry
        .lines()
        .enumerate()
        .filter(|(_, l)| l.contains("= call def#"))
        .map(|(i, _)| i)
        .collect();
    let branch_line = entry
        .lines()
        .position(|l| l.trim_start().starts_with("branch "));
    assert_eq!(calls.len(), 2, "{entry}");
    assert!(
        branch_line.is_some_and(|b| calls[0] < b && b < calls[1]),
        "fallback call must sit behind the nil branch:\n{entry}"
    );
}

#[test]
fn lowers_coalesce_with_literal_fallback_as_single_option_op() {
    let dump = dump_source(r#"functio maybe(textus ∪ nihil name) → textus { redde name vel "ignotus" }"#);
    assert!(dump.contains("option coalesce(_0, const string sym#"), "{dump}");
    assert!(!dump.contains("branch "), "{dump}");
}

#[test]
fn lowers_optional_chain_on_known_present_base() {
    let dump = dump_source(
        r#"genus Address {
  varia textus city
}

genus User {
  varia textus name
  varia Address address sponte
}

incipit {
  sit _ alice ← User { name = "Alice", address = Address { city = "Roma" } }
  nota alice?address?city
}"#,
    );

    assert!(dump.contains("option chain("));
    assert!(dump.contains("runtime diagnostic nota("));
}

// WHY: lowers_field_projection_from_object_literal_map_shape was removed in
// literal-family validation step 6. It tested field projection (`.x`) from anonymous
// object literals, a retired feature now that bare `{ }` is JSON value.
#[test]
fn materializes_constant_int_return_with_type() {
    let dump = dump_source("functio unum() → signatus { redde 1 }");
    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  temps:
    %0: ty#1
  bb0:
    %0 = const signed 1: ty#1
    return %0
}
"
    );
}

#[test]
fn materializes_constant_nil_return_with_type() {
    let dump = dump_source("functio nullum() → nihil { redde nulla }");
    assert_eq!(
        dump,
        "\
function f0 -> ty#4 {
  temps:
    %0: ty#4
  bb0:
    %0 = const nil: ty#4
    return %0
}
"
    );
}

#[test]
fn allows_no_value_return_for_none_side_effect_function() {
    let dump = dump_source(
        r#"
functio log() → nihil {
    nota "ok"
}
"#,
    );

    assert!(dump.contains("runtime diagnostic nota"));
    // A fall-through optional return is none, not a missing value: the return edge carries
    // the declared type's nil (see radix-mir-lower fall-through return lowering).
    assert!(dump.contains("return const nil\n"), "{dump}");
    assert!(!dump.contains("return\n"));
}

#[test]
// ===========================================================================
// Section F: Failable functions — iace, return_error, mori, handlers
// ===========================================================================

fn failable_function_dump_renders_alternate_exit_type() {
    let dump = dump_source(r#"functio fail() → signatus ⇥ textus { iace "bad" }"#);

    assert!(dump.starts_with("function f0 -> ty#1 ⇥ ty#0 {\n"));
    assert!(dump.contains("  temps:\n    %0: ty#0\n"));
    assert!(dump.contains("    %0 = const string sym#"));
    assert!(dump.contains("    return_error %0\n"));
}

#[test]
fn lowers_throw_to_return_error() {
    let dump = dump_source(
        r#"functio divide(signatus a, signatus b) → signatus ⇥ textus {
  si b ≡ 0 ergo iace "division by zero"
  redde a / b
}"#,
    );

    assert!(dump.contains("function f0 -> ty#1 ⇥ ty#0 {\n"));
    assert!(dump.contains("branch %0 bb1 bb2"));
    assert!(dump.contains("return_error %1"));
    // The quotient is a checked return store: `i64::MIN / -1` does not fit.
    assert!(dump.contains("return %3"), "{dump}");
}

#[test]
fn lowers_failable_call_in_alternate_exit_function_to_return_error_edge() {
    let dump = dump_source(
        r#"
functio fail() → signatus ⇥ textus { iace "bad" }

functio caller() → signatus ⇥ textus {
    sit signatus x ← fail()
    redde x + 1
}
"#,
    );

    assert!(dump.contains("function f1 -> ty#1 ⇥ ty#0 {\n"));
    assert!(dump.contains("try_call def#4096()"));
    assert!(dump.contains("error %0 -> bb"));
    assert!(dump.contains("return_error %0"));
}

#[test]
fn lowers_declared_error_conversion_before_return_error() {
    let dump = dump_source(
        r"
discretio Sourceum { Failed }
discretio Destinatio { Converted }
@ conversio
functio ex_source(Sourceum err) → Destinatio { redde finge Converted {} ∷ Destinatio }
functio fail() → vacuum ⇥ Sourceum { iace finge Failed {} ∷ Sourceum }
functio caller() → vacuum ⇥ Destinatio { fail() }
",
    );
    // The enrolled row's ordinary function is the conversion call; it must
    // run before the propagated ReturnError.
    let call = dump
        .find("call def#")
        .expect("enrolled conversion function call");
    let return_error = dump[call..]
        .find("return_error %1")
        .map(|offset| call + offset)
        .expect("converted value is propagated");
    assert!(call < return_error, "conversion must precede ReturnError:\n{dump}");
}

#[test]
fn lowers_mori_to_abort_runtime_call_and_unreachable() {
    let dump = dump_source(r#"functio impossible() → vacuum { mori "impossible state" }"#);

    assert!(dump.contains("function f0 -> ty#5 {\n"));
    assert!(dump.contains("runtime abort(const string sym#"));
    assert!(dump.contains(") -> ty#6\n"));
    assert!(dump.contains("    unreachable\n"));
}

#[test]
fn lowers_params_and_local_reads_into_places() {
    let dump = dump_source("functio idem(signatus n) → signatus { redde n }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
  bb0:
    return _0
}
"
    );
}

#[test]
fn lowers_locals_assignment_and_binary_ops() {
    let dump = dump_source("functio computa() → signatus { varia signatus x ← 1 x ← x + 2 redde x }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  locals:
    var _0: ty#1
  temps:
    %0: ty#1
    %1: ty#1
  bb0:
    _0 = const signed 1: ty#1
    %0 = _0 + const signed 2: ty#1
    %1 = runtime convert runtime ty#1 -> ty#1(%0) -> ty#1
    _0 = %1: ty#1
    return _0
}
"
    );
}

#[test]
fn lowers_postfix_increment_and_decrement() {
    let dump = dump_source("functio computa() → signatus { varia signatus x ← 1 x ↑ x ↓ redde x }");

    // The successor lands through the slot's checked store (cap2, ruling 17).
    assert!(dump.contains("%0 = _0 + const signed 1: ty#1"));
    assert!(dump.contains("%1 = runtime convert runtime ty#1 -> ty#1(%0) -> ty#1"));
    assert!(dump.contains("_0 = %1: ty#1"));
    assert!(dump.contains("%2 = _0 - const signed 1: ty#1"));
    assert!(dump.contains("%3 = runtime convert runtime ty#1 -> ty#1(%2) -> ty#1"));
    assert!(dump.contains("_0 = %3: ty#1"));
}

#[test]
fn lowers_postfix_increment_evaluates_index_once() {
    let dump = dump_source(
        r"functio f() → signatus { redde 0 }
functio bump(varia lista<signatus> xs) {
  xs[f()] ↑
}",
    );

    let f1_body = dump
        .split("function f1")
        .nth(1)
        .expect("missing f1 lowering");
    let f_calls = f1_body.matches("call def#").count();
    assert_eq!(f_calls, 1, "index expression must be evaluated once: {dump}");
}

#[test]
fn lowers_unary_ops_to_typed_temps() {
    let dump = dump_source("functio logicum(bivalens a) → bivalens { redde ¬ a }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#3 {
  params:
    _0: ty#3
  locals:
    let _0: ty#3
  temps:
    %0: ty#3
  bb0:
    %0 = not _0: ty#3
    return %0
}
"
    );
}

#[test]
fn lowers_canonical_predicate_replacements_to_mir_primitives() {
    let dump = dump_source(
        r"
functio pred(signatus n, fractus f, bivalens flag, textus ∪ nihil maybe) → bivalens {
    sit _ positive ← n ≻ 0
    sit _ negative ← f ≺ 0
    sit _ enabled ← flag ≡ verum
    sit _ disabled ← flag ≡ falsum
    sit _ absent ← maybe ⊨ nihil
    redde positive et negative et enabled et disabled et absent
}
",
    );

    assert!(dump.contains("%0 = _0 > const signed 0: ty#3"));
    assert!(dump.contains("%1 = _1 < const signed 0: ty#3"));
    assert!(dump.contains("%2 = _2 == const bool true: ty#3"));
    assert!(dump.contains("%3 = _2 == const bool false: ty#3"));
    assert!(dump.contains("%4 = is_nil _3: ty#3"));
    assert!(!dump.contains("unary operator without a MIR primitive"));
    assert!(!dump.contains("binary operator without a MIR primitive"));
}

#[test]
fn lowers_is_type_check_to_runner_dispatched_variant_tag_intrinsic() {
    // F-023: `est numerus` must NOT lower to `<inner> == false`.
    // Since S5-U3, `est`/`non est` lower to the runner-dispatched
    // MirIntrinsic::TypeCheck carrying the target type instead of the older
    // IsNil/IsNotNil nullity approximation.
    let dump = dump_source(
        r"
functio check(valor v) → bivalens {
    sit _ positive ← v ⊨ signatus
    sit _ negative ← v ⊭ signatus
    redde positive et negative
}
",
    );

    // est number must NOT approximate as v == false
    assert!(!dump.contains("== const bool false"), "F-023: est must not lower to == false");
    // est number lowers to a positive variant-tag type check
    assert!(
        dump.contains("type_check positive=true"),
        "est signatus should lower to a positive type check"
    );
    // non est number lowers to a negated variant-tag type check
    assert!(
        dump.contains("type_check positive=false"),
        "non est signatus should lower to a negated type check"
    );
}

/// `match a with b { case X with Y ... default ... }` lowers to a chain of tag
/// probes over the subject tuple: one equality branch per variant column, a
/// miss falling to the next arm, and the default arm reached after the last.
#[test]
fn lowers_multi_subject_match_to_a_tag_probe_chain() {
    let dump = dump_source(
        r#"+++
locale = "en"
+++

union Forma {
    Circulus,
    Quadratum
}

fn pair(Forma a, Forma b) → string {
    match a with b {
        case Circulus with Quadratum {
            return "circle-square"
        }
        default {
            return "other"
        }
    }
}
"#,
    );
    let probes: Vec<&str> = dump
        .lines()
        .filter(|line| line.contains("type_check positive=true type#"))
        .collect();
    assert_eq!(probes.len(), 2, "one tag probe per column:\n{dump}");
    assert!(
        !dump.contains("construct variant"),
        "a tag probe compares definition IDs, it rebuilds no variant:\n{dump}"
    );
    assert_eq!(dump.matches("branch %").count(), 2, "one branch per column:\n{dump}");
    assert!(
        probes[0].contains("(_0)") && probes[1].contains("(_1)"),
        "columns probe a then b:\n{dump}"
    );
    assert_eq!(dump.matches("return %").count(), 2, "arm body and default both return:\n{dump}");
    assert!(!dump.contains("switch"), "no single-subject switch:\n{dump}");
}

// ===========================================================================
// Section G: Direct calls, intrinsics, methods
// ===========================================================================

/// `target ⇇ value`: the value is evaluated once and one `TensorCopyInto`
/// writes the target's existing storage. The statement is `vacuum`.
#[test]
fn lowers_copy_into_to_one_tensor_copy_into_with_the_value_evaluated_once() {
    let dump = dump_source(
        r"functio copy(tf32[3, 3] a, tf32[3, 3] b, varia tf32[3, 3] out) → vacuum {
    out ⇇ a + b
}",
    );

    assert_eq!(
        dump.matches("tensor_copy_into").count(),
        1,
        "exactly one copy-into call:\n{dump}"
    );
    assert_eq!(
        dump.matches("tensor_add").count(),
        1,
        "the value is evaluated exactly once:\n{dump}"
    );
    let add = dump.find("tensor_add").expect("add call");
    let copy = dump.find("tensor_copy_into").expect("copy-into call");
    assert!(add < copy, "the value is computed before the copy:\n{dump}");
}

/// A view source copies through the view: the transpose is evaluated once and
/// is the source operand of the single `TensorCopyInto`.
#[test]
fn lowers_copy_into_of_a_view_source_with_one_call() {
    let dump = dump_source(
        r"functio copy(tf32[2, 3] a, varia tf32[3, 2] out) → vacuum {
    out ⇇ a.transpose()
}",
    );

    assert_eq!(dump.matches("tensor_copy_into").count(), 1, "{dump}");
    assert_eq!(dump.matches("tensor_transpose").count(), 1, "{dump}");
}

#[test]
fn lowers_direct_calls_to_definition_callees() {
    let dump = dump_source(
        "functio duplex(signatus n) → signatus { redde n * 2 } functio usa() → signatus { redde duplex(4) }",
    );

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
  temps:
    %0: ty#1
    %1: ty#1
  bb0:
    %0 = _0 * const signed 2: ty#1
    %1 = runtime convert runtime ty#1 -> ty#1(%0) -> ty#1
    return %1
}

function f1 -> ty#1 {
  temps:
    %0: ty#1
  bb0:
    %0 = call def#4096(const signed 4)
    return %0
}
"
    );
}

#[test]
fn lowers_void_direct_calls_without_destinations() {
    let dump = dump_source("functio ping() → vacuum { redde } functio usa() → vacuum { ping() redde }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}

function f1 -> ty#5 {
  bb0:
    call def#4096()
    return
}
"
    );
}

#[test]
fn lowers_empty_entry_block_as_synthetic_function() {
    let dump = dump_source("incipit {}");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

#[test]
fn lowers_non_empty_entry_block_as_synthetic_function_body() {
    let dump = dump_source(r"incipit { sit signatus n ← 1 + 2 }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  locals:
    let _0: ty#1
  temps:
    %0: ty#1
  bb0:
    %0 = const signed 1 + const signed 2: ty#1
    _0 = %0: ty#1
    return
}
"
    );
}

#[test]
fn lowers_main_exit_tail_as_int_returning_entry() {
    let dump = dump_source(r"incipit exitus 3 { tacet }");

    assert!(
        !dump.starts_with("function f0 -> ty#5"),
        "an signed exitus tail makes the entry non-vacuum; the dump must not open with the vacuum entry header:\n{dump}"
    );
    assert!(
        dump.starts_with("function f0 -> ty#1 {"),
        "the int-returning entry header pins ty#1 (signatus):\n{dump}"
    );
    assert!(
        dump.contains("const signed 3"),
        "the exitus tail is evaluated inside the entry body:\n{dump}"
    );
    assert!(
        dump.contains("return %0"),
        "the entry terminates with Return(Some) carrying the tail temp: {dump}"
    );
}

#[test]
fn lowers_non_integer_exit_tail_keeps_void_entry() {
    // SEM010 now rejects a non-integer entry tail before MIR lowering. Keep
    // the void-entry lowering proof on the canonical no-exit form instead.
    let dump = dump_source("incipit { tacet }");

    assert!(
        dump.starts_with("function f0 -> ty#5 {"),
        "a non-signed exitus tail keeps the vacuum entry header:\n{dump}"
    );
    assert!(
        !dump.contains("return %"),
        "a non-signed tail is never returned; the entry ends with a bare return:\n{dump}"
    );
}

#[test]
fn lowers_pass_to_noop() {
    let dump = dump_source(r"incipit { tacet }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#5 {
  bb0:
    return
}
"
    );
}

#[test]
// ===========================================================================
// Section L: Builder-level unit tests (L4 — manual HIR construction)
// ===========================================================================

fn failed_local_initializer_does_not_bind_local() {
    use crate::hir::{DefId, HirLocal};
    use crate::lexer::{Span, Symbol};
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let local = HirLocal {
        def_id: DefId(9),
        name: Symbol(9),
        ty: Some(numerus),
        init: Some(unsupported_range_expr(numerus, span, 0)),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };

    assert!(builder.lower_local(&local, span).is_none());
    assert!(!builder.bindings.contains_key(&DefId(9)));
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_verte_cast_before_aggregate_mir_lowering_not_yet"
    );

    let deferred = HirLocal {
        def_id: DefId(10),
        name: Symbol(10),
        ty: Some(numerus),
        init: None,
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    };
    assert!(builder.lower_local(&deferred, span).is_some());
    assert!(builder.bindings.contains_key(&DefId(10)));
}

#[test]
fn failed_top_level_const_initializer_does_not_bind_const() {
    use crate::hir::{DefId, HirConst};
    use crate::lexer::{Span, Symbol};
    use crate::semantic::{Primitive, TypeTable};

    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let konst = HirConst {
        name: Symbol(7),
        ty: Some(numerus),
        value: unsupported_range_expr(numerus, span, 0),
        is_await: false,
        statica: None,
        mutable: false,
    };

    assert!(
        builder
            .lower_const_binding(DefId(7), &konst, span)
            .is_none()
    );
    assert!(!builder.bindings.contains_key(&DefId(7)));
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_verte_cast_before_aggregate_mir_lowering_not_yet"
    );
}

#[test]
fn ignores_top_level_type_metadata_items() {
    let unit = analyze(
        "genus Persona { varia textus nomen } discretio Eventus { Bonum { textus nuntius } } functio salve() {}",
    );
    let program = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .map(|lowered| lowered.validated.into_parts().0)
        .expect("type metadata should not block MIR lowering");

    assert_eq!(program.functions.len(), 1);
}

#[test]
// ===========================================================================
// Section D: Control flow — si, elige, dum, fac/cape, rumpe/perge, itera
// ===========================================================================

fn lowers_if_to_branch_and_join_blocks() {
    let dump = dump_source("functio signum(signatus n) → signatus { si n ≻ 0 ergo redde n redde 0 }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
  temps:
    %0: ty#3
    %1: ty#1
  bb0:
    %0 = _0 > const signed 0: ty#3
    branch %0 bb1 bb2
  bb1:
    return _0
  bb2:
    %1 = const signed 0: ty#1
    return %1
}
"
    );
}

#[test]
fn lowers_expression_valued_if_into_shared_destination() {
    let dump = dump_source("functio positum(signatus n) → signatus { sit signatus x ← n ≻ 0 ✓ 1 ✗ 0 redde x }");

    assert_eq!(
        dump,
        "\
function f0 -> ty#1 {
  params:
    _0: ty#1
  locals:
    let _0: ty#1
    let _1: ty#1
  temps:
    %0: ty#3
  bb0:
    %0 = _0 > const signed 0: ty#3
    branch %0 bb1 bb2
  bb1:
    _1 = const signed 1: ty#1
    goto bb3
  bb2:
    _1 = const signed 0: ty#1
    goto bb3
  bb3:
    return _1
}
"
    );
}

#[test]
fn lowers_literal_switch_to_switch_terminator() {
    let dump = dump_source(
        r#"
functio status(signatus code) → textus {
    elige code {
        casu 200 { redde "ok" }
        casu 404 { redde "missing" }
        ceterum { redde "other" }
    }
}
"#,
    );

    assert!(dump.contains("switch _0 [const signed 200: bb"));
    assert!(dump.contains("const signed 404: bb"));
    assert!(dump.contains("default bb"));
    assert!(!dump.contains("discerne before switch MIR lowering"));
}
