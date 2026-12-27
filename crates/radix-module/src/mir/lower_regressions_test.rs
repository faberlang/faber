use super::*;

#[test]
fn conversion_assign_lowers_through_shared_conversion_owner() {
    // `count ↤ "42"` must lower through the shared `↦` conversion owner
    // (`lower_conversio`) exactly once, then store into the destination place
    // exactly once — no codegen-only rewrite duplicating evaluation.
    let dump = dump_source("incipit {\n  varia signatus count ← 0\n  count ↤ \"42\"\n}\n");
    assert!(
        dump.contains("runtime convert runtime"),
        "↤ must lower through the shared conversion owner:\n{dump}"
    );
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        1,
        "conversion must happen exactly once:\n{dump}"
    );
    assert_eq!(
        count_occurrences(&dump, " = %"),
        1,
        "the converted value must be stored into the destination exactly once:\n{dump}"
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

#[test]
fn conversion_assign_typed_init_lowers_single_convert_then_store() {
    // `sit numerus n ↤ "42"`: the destination is the local being declared;
    // convert the source to the written type once, store once.
    let dump = dump_source("incipit {\n  sit signatus n ↤ \"42\"\n}\n");
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        1,
        "typed ↤ init must convert exactly once:\n{dump}"
    );
    assert_eq!(
        count_occurrences(&dump, " = %"),
        1,
        "typed ↤ init must store into the local exactly once:\n{dump}"
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

#[test]
fn conversion_assign_recovery_lowers_through_conversion_recovery_slot() {
    // `⊥` default travels through the same conversion intrinsic as `↦`.
    let dump = dump_source("incipit {\n  varia signatus count ← 0\n  count ↤ \"x\" ⊥ 0\n}\n");
    assert!(
        dump.contains("runtime convert runtime"),
        "↤ with recovery must lower through the conversion owner:\n{dump}"
    );
    assert!(
        dump.contains("recovery"),
        "⊥ recovery must be carried by the conversion:\n{dump}"
    );
}

#[test]
fn conversion_assign_call_recovery_is_deferred_out_of_the_main_flow() {
    // CTO-3: a side-effecting `⊥ fb()` recovery CALL is lowered into an
    // orphan block — NOT into the main (bb0) flow — so it cannot run when the
    // conversion succeeds (fallback-not-run-on-success; the runner invokes it
    // lazily at the failure point).
    let dump = dump_source(
        "functio fb() → signatus {\n  redde 0\n}\nincipit {\n  varia signatus count ← 0\n  count ↤ \"42\" ⊥ fb()\n}\n",
    );
    let body = first_block_body(&dump);
    assert!(
        !body.contains("call def#"),
        "the side-effecting recovery call must not be in the main flow (it would run on success):\n{dump}"
    );
    assert!(
        dump.contains("runtime convert runtime") && dump.contains("recovery"),
        "the conversion must still carry the deferred recovery:\n{dump}"
    );
}

#[test]
fn conversion_recovery_with_branching_fallback_validates_as_a_recovery_region() {
    // prior work: a `⊥` fallback with its own branches (`c ✓ fb() ✗ 0`)
    // lowers into a detached multi-block recovery region; validation must
    // accept the whole region, not only its tail block.
    let source = "functio fb() → signatus {\n  redde 7\n}\nincipit {\n  sit bivalens c ← verum\n  \
                  sit signatus n ← \"x\" ↦ signatus ⊥ (c ✓ fb() ✗ 0)\n  nota n\n}\n";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("branching conversion recovery validates");
}

#[test]
fn conversion_assign_chain_lowers_inner_then_outer_conversion() {
    // Right-associated chain `a ↤ b ↤ "42"`: the inner conversion feeds the
    // outer conversion; exactly two conversions, one store per link.
    let dump = dump_source("incipit {\n  varia signatus a ← 0\n  varia signatus b ← 0\n  a ↤ b ↤ \"42\"\n}\n");
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        2,
        "chain must convert inner-to-outer exactly once per link:\n{dump}"
    );
    assert_eq!(count_occurrences(&dump, " = %"), 2, "chain must store once per link:\n{dump}");
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

// ---------------------------------------------------------------------------
// SFR-4: sequential `reducta via summa ex` MIR fold over the apud tensor-iteration arm
// ---------------------------------------------------------------------------

#[test]
fn sequential_reduction_sum_without_at_lowers_rank1() {
    let dump = dump_source(
        r"functio total(tensor<f32, [8]> a) → f32 {
    redde reducta via summa ex a sit s { redde s }
}",
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
}

#[test]
fn sequential_reduction_sum_integer_term_folds_int_zero() {
    let dump = dump_source(
        r"functio total(tensor<i32, [4]> a) → i32 {
    redde reducta via summa ex a apud [i] sit s { redde s }
}",
    );
    assert!(!dump.contains("unsupported"), "no unsupported surface:\n{dump}");
    assert!(
        dump.contains("const signed 0"),
        "signatus accumulator zero-init must be present:\n{dump}"
    );
}

#[test]
fn grouped_arg_extremum_lowers_optional_winner_coordinates() {
    let source = r"functio winners(tensor<signatus, [3]> values, tensor<signatus, [3]> keys) → tensor<signatus ∪ nihil, [3]> {
    redde reducta via argmaxima ex values apud [i] pro [keys[i]]
}
functio axis_winners(tensor<signatus, [2, 3]> values) → tensor<signatus ∪ nihil, [2]> {
    redde values.argmaxima(axis 1)
}
functio filled(tensor<signatus, [3]> values, tensor<signatus, [3]> keys) → tensor<signatus, [3]> {
    redde reducta via argminima ex values apud [i] pro [keys[i]] vel singula -1
}";
    let unit = analyze(source);
    let dump = dump_analyzed_unit(unit.application_view()).expect("grouped arg-extremum lowers to MIR");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("grouped arg-extremum MIR validates");
    assert!(
        dump.contains("runtime collection tensor_get"),
        "host grouped arg-extrema traverse the source tensor:\n{dump}"
    );
    assert!(
        !dump.contains("filum_reduce"),
        "grouped arg-extrema stay on the host path:\n{dump}"
    );
    assert!(!lowered.validated.program().functions.is_empty());
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn grouped_arg_extrema_corpus_case_runs_on_clif_jit() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

    let source =
        include_str!("../../../../corpus/behavior/reduction/grouped-arg-extrema-return-coordinate-per-bucket/main.fab");
    let out = run_source_clif_jit(&ClifRunRequest::latin("grouped-arg-extrema.fab", source));
    assert_eq!(out.assert_ok(), &["[0, nihil, 2]", "[0, -1, 2]"]);
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn grouped_arg_extrema_keep_the_single_unkeyed_axis_at_rank_three() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

    let source = r#"+++ toml
locale = "la"

+++ faber
incipit {
    sit lista<signatus> flat ← [1, 5, 5, 4, 2, 9, 1, 3, 3, 6, 6, 6]
    sit tensor<signatus, [2, 2, 3]> xs ← flat ↦ tensor<signatus, [2, 2, 3]>
    sit tensor<signatus ∪ nihil, [2, 2]> winners ← reducta via argmaxima ex xs apud [i, j, k] pro [i, j]
    nota winners
}"#;
    let out = run_source_clif_jit(&ClifRunRequest::latin("grouped-arg-extrema-rank-three.fab", source));
    assert_eq!(out.assert_ok(), &["[1, 2, 1, 0]"]);
}

#[test]
fn ungrouped_float_host_sum_uses_the_portable_sequential_fold() {
    let dump = dump_source(
        r"functio total(tensor<f32, [4]> values) → f32 {
    redde reducta via summa ex values
}",
    );
    assert!(
        dump.contains("runtime collection tensor_get"),
        "flat host sums must traverse the source tensor in portable MIR:\n{dump}"
    );
    assert!(
        !dump.contains("filum_reduce"),
        "host-only sums must not require a device reduction ABI:\n{dump}"
    );
}

#[test]
fn ungrouped_integer_host_sum_keeps_the_sequential_fold() {
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(
        &session,
        "host-sum.fab",
        r"fn total(ti8[3] values) → i8 {
    return reduce via sum from values
}",
        AnalyzeRequest::default(),
    )
    .expect("integer tensor sum analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("integer tensor sum lowers");
    assert!(
        !dump.contains("filum_reduce"),
        "integer sums must retain the ordinary fold instead of the float-only reduction recipe:\n{dump}"
    );
    assert!(
        dump.contains("tensor_get"),
        "the sequential fold must read tensor elements:\n{dump}"
    );
}

#[test]
fn thread_reduction_sum_lowers_to_declared_plan_entry() {
    // SFR-5: the `filum` spelling lowers to the declared `FilumReduce` (the
    // kernel-plan entry), never inline base-lane MIR.
    let unit = analyze(
        r"@ nucleum
functio k(tensor<f32, [256]> a) → f32 {
    redde reducta via summa ex a apud [i] filum lane sit s { redde s }
}",
    );
    let dump = dump_analyzed_unit(unit.application_view()).expect("filum summa lowers to the SFR-5 declaration");
    assert!(
        dump.contains("filum_reduce op=sum form=declared"),
        "expected the FilumReduce declaration in the MIR dump:\n{dump}"
    );
}

#[test]
fn list_elementwise_dynamic_pair_lowers_to_array_mir_op() {
    let dump = dump_source(
        r"functio addita(lista<signatus> a, lista<signatus> b) → lista<signatus> {
    redde a + b
}",
    );
    assert!(
        dump.contains("runtime collection array_add"),
        "dynamic lista arithmetic must use the runner collection op:\n{dump}"
    );
    assert!(!dump.contains("invalid MIR"), "dynamic lista arithmetic must validate:\n{dump}");
}

// A literal capacity is a storage limit, never the live length: expanding the
// operation over `N` cells read past the live length of any list shorter than
// `N` (the audit defect), so a bounded pair takes the runtime op like any other
// pair and the runner pairs the live lengths.
#[test]
fn list_elementwise_literal_bounds_take_the_runtime_op() {
    let dump = dump_source(
        r"functio addita(lista<signatus, magnitudo 3> a, lista<signatus, magnitudo 3> b) → lista<signatus, magnitudo 3> {
    redde a + b
}",
    );
    assert!(
        dump.contains("runtime collection array_add"),
        "literal-bounded lista arithmetic must pair live lengths at run time:\n{dump}"
    );
    assert!(
        !dump.contains("construct array"),
        "a capacity must not be expanded into cells:\n{dump}"
    );
}

#[test]
fn minmax_infix_clamp_surfaces_route_through_method_twins() {
    let dump = dump_source(
        r"
functio scalar(signatus value, signatus bound) → signatus {
    redde value ⊔ bound
}

functio collection(lista<signatus> values, signatus bound) → lista<signatus> {
    redde values ⊔ bound
}

functio tensorium(tensor<f32, [3]> values, f32 bound) → tensor<f32, [3]> {
    redde values ⊔ bound
}

functio chained(lista<signatus> values, signatus lower, signatus upper) → lista<signatus> {
    redde values ⊔ lower ⊓ upper
}
",
    );
    assert_eq!(dump.matches("runtime collection maximum").count(), 4, "{dump}");
    assert_eq!(dump.matches("runtime collection minimum").count(), 1, "{dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
}

// ──────────────────────────────────────────────────────────────────────
// VEC-5a: a constant index on a vector is a lane projection, never an Index
// projection (a vector is a register value, not a storage buffer).
// ──────────────────────────────────────────────────────────────────────

const VECTOR_LANE_SOURCE: &str = r"
functio lane(vector<f32, magnitudo 3> v) → f32 {
    redde v[1]
}
functio asserted(vector<f32, magnitudo 3> ∪ nihil v) → f32 {
    redde v![2]
}
functio write(vector<f32, magnitudo 3> v) → vector<f32, magnitudo 3> {
    varia vector<f32, magnitudo 3> u ← v
    u[0] ← 4.0
    redde u
}
";

#[test]
fn vector_constant_index_lowers_to_a_lane_projection() {
    let dump = dump_source(VECTOR_LANE_SOURCE);
    for lane in ["lane1", "lane2", "lane0"] {
        assert!(dump.contains(&format!(".{lane}")), "missing .{lane} in:\n{dump}");
    }
    assert!(
        !dump.contains("[1]") && !dump.contains("[2]"),
        "vector lane lowered as Index:\n{dump}"
    );
}

// ──────────────────────────────────────────────────────────────────────
// VEC-5b: a run-time index on a vector is the checked lane select, an Index
// projection on the vector base (a constant lane stays VectorLane).
// ──────────────────────────────────────────────────────────────────────

const VECTOR_LANE_SELECT_SOURCE: &str = r"
functio pick(vector<f32, magnitudo 3> v, signatus i) → f32 {
    redde v[i]
}
functio store(signatus i) → vector<f32, magnitudo 3> {
    varia vector<f32, magnitudo 3> u ← [0.0, 0.0, 0.0] ↦ vector<f32, magnitudo 3>
    u[i] ← 4.0
    redde u
}
";

#[test]
fn vector_runtime_index_lowers_to_an_index_projection_on_the_vector() {
    let dump = dump_source(VECTOR_LANE_SELECT_SOURCE);
    for projection in ["return _0[_1]", "_1[_0] = "] {
        assert!(
            dump.contains(projection),
            "run-time vector index did not lower to an Index projection ({projection}):\n{dump}"
        );
    }
    assert!(!dump.contains(".lane"), "run-time index became a constant lane:\n{dump}");
}

/// A device function lowers `⇇` to the output-buffer store the recipes already
/// write (one forwarding assign, no copy-into call); a host function keeps the
/// storage-preserving `TensorCopyInto`.
#[test]
fn a_device_function_lowers_copy_into_to_a_forwarding_store() {
    let dump = dump_source(
        "+++\nlocale = \"en\"\n+++\n@ kernel\n@ public\nfn k(tf32[16, 8] a, tf32[8, 16] b, mut tf32[16, 16] out, u32 id) → void {\n    out ⇇ a ⋅ b\n}\n",
    );

    assert_eq!(dump.matches("tensor_matmul").count(), 1, "{dump}");
    assert_eq!(
        dump.matches("tensor_copy_into").count(),
        0,
        "a device function has no copy-into call:\n{dump}"
    );
    assert!(dump.contains("_2 = %0"), "the result is stored into the output param:\n{dump}");
}

#[test]
fn a_host_function_keeps_the_storage_preserving_copy_into() {
    let dump = dump_source(
        r"functio copy(tf32[3, 3] a, varia tf32[3, 3] out) → vacuum {
    out ⇇ a
}",
    );

    assert_eq!(dump.matches("tensor_copy_into").count(), 1, "{dump}");
}

#[test]
fn bounded_append_inside_do_catch_lowers_through_a_failable_helper() {
    // Fixed-capacity lists, queues, and stacks use a failable helper so the
    // capacity check precedes mutation and the error edge reaches the handler.
    let dump = dump_source(
        r"
functio exemplo() → vacuum {
    varia lista<signatus, magnitudo 2> xs ← [1, 2]
    fac { xs.appende(3) } cape err { nota err }
    varia queue<signatus, magnitudo 2> q ← vacua
    fac { q.appende(3) } cape err { nota err }
    varia stack<signatus, magnitudo 2> s ← vacua
    fac { s.appende(3) } cape err { nota err }
}
",
    );

    assert!(
        dump.matches("try_call").count() >= 3,
        "each bounded append reaches its handler through a try_call: {dump}"
    );
    assert!(
        dump.matches("return_error").count() >= 3,
        "each synthesized append helper returns capacity failure: {dump}"
    );
    assert!(
        dump.contains("function f1 -> ty#") && dump.contains("append"),
        "the synthesized helper performs the append: {dump}"
    );
}

#[test]
fn bounded_append_in_a_failable_function_propagates_on_the_declared_channel() {
    // Fixed-capacity lists, queues, and stacks use a failable helper so the
    // capacity check precedes mutation and the error edge leaves the `⇥`
    // function through its declared channel, where a caller's handler catches it.
    let source = r"
functio grow_list() → vacuum ⇥ textus {
    varia lista<signatus, magnitudo 2> xs ← vacua
    xs.appende(1)
    xs.appende(2)
    xs.appende(3)
}
functio grow_queue() → vacuum ⇥ textus {
    varia queue<signatus, magnitudo 2> q ← vacua
    q.appende(1)
    q.appende(2)
    q.appende(3)
}
functio grow_stack() → vacuum ⇥ textus {
    varia stack<signatus, magnitudo 2> s ← vacua
    s.appende(1)
    s.appende(2)
    s.appende(3)
}
incipit {
    fac { grow_list() } cape err { nota err }
    fac { grow_queue() } cape err { nota err }
    fac { grow_stack() } cape err { nota err }
}
";
    let dump = dump_source(source);

    // Every append routes through one synthesized helper per receiver kind, so
    // the only bare append statements are the three inside those helpers.
    assert_eq!(
        dump.matches("runtime collection append").count(),
        3,
        "each receiver kind appends only inside its helper: {dump}"
    );
    assert_eq!(
        dump.matches("runtime collection length").count(),
        3,
        "each helper checks the live length before mutating: {dump}"
    );
    assert!(
        dump.matches("try_call").count() >= 9,
        "each of the nine appends is a failable call: {dump}"
    );
    assert!(
        dump.matches("return_error").count() >= 12,
        "every capacity failure returns on the error channel (nine propagation sites plus three helper exits): {dump}"
    );

    // The CLIF backend must lower that helper-call MIR rather than declining it.
    let session = Session::new(la_config().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "bounded-append-propagates.fab", source, AnalyzeRequest::default())
            .expect("bounded append source analysis succeeds");
    let result = crate::driver::compile_analyzed(&session, "bounded-append-propagates.fab", source, unit);
    assert!(result.success(), "CLIF compilation failed: {:?}", result.diagnostics);
    assert!(
        matches!(result.output, Some(crate::Output::ClifObject(_))),
        "the compiled artifact is a CLIF object"
    );
}

#[test]
fn bounded_append_without_a_recovery_route_keeps_the_bare_operation() {
    // In an infallible body with no handler, the raw append stays: the
    // backend's capacity trap is the documented death for that shape.
    let dump = dump_source(
        r"
incipit {
    varia lista<signatus, magnitudo 2> xs ← [1, 2]
    xs.appende(3)
}
",
    );

    assert_eq!(dump.matches("runtime collection append").count(), 1, "{dump}");
    assert!(!dump.contains("try_call"), "no recovery route exists: {dump}");
    assert!(!dump.contains("return_error"), "no error edge is invented: {dump}");
}

#[test]
fn bounded_sink_on_a_mut_parameter_propagates_on_the_declared_channel() {
    // The sink method on a bounded list reached through a `mut` parameter (not
    // only through a local) must keep its failable routing: the append goes
    // through the checked helper, so the capacity failure leaves the callee on
    // its `⇥` channel and the caller's catch sees it with the list unchanged.
    // Without the routing, the bare append traps at capacity on the backend.
    let source = r#"+++
locale = "en"
+++
fn grow(mut list<signed, size 2> xs) → void ⇥ string {
    xs.sink(3)
}
main {
    mut list<signed, size 2> xs ← [1, 2]
    do {
        grow(mut xs)
        print "no overflow"
    }
    catch err {
        print "reported"
    }
    print xs.length()
}
"#;
    let dump = dump_source(source);

    let grow_body = dump
        .split("function f0")
        .nth(1)
        .expect("grow lowers")
        .split("function f1")
        .next()
        .expect("the append helper follows grow");
    assert!(
        grow_body.contains("try_call f1"),
        "the sink on a mut-parameter receiver calls the checked append helper: {dump}"
    );
    assert!(
        !grow_body.contains("runtime collection append"),
        "no bare append stays in the failable callee: {dump}"
    );
    assert_eq!(
        dump.matches("runtime collection append").count(),
        1,
        "the program appends only inside the helper: {dump}"
    );
    assert!(
        dump.matches("return_error").count() >= 2,
        "the helper reports capacity and the callee propagates it on `⇥`: {dump}"
    );
    assert!(
        dump.matches("try_call").count() >= 2,
        "the sink helper and the call into the failable function are both failable calls: {dump}"
    );

    // The CLIF backend must lower that helper-call MIR rather than declining it.
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "bounded-sink-mut-parameter.fab", source, AnalyzeRequest::default())
            .expect("bounded sink source analysis succeeds");
    let result = crate::driver::compile_analyzed(&session, "bounded-sink-mut-parameter.fab", source, unit);
    assert!(result.success(), "CLIF compilation failed: {:?}", result.diagnostics);
}

#[test]
fn ascribed_json_object_literal_constructs_the_typed_map() {
    let dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    let _ a ← {"a": 1} ∷ map<string, int>
    let _ b ← {"a": null} ∷ map<string, signed ∪ none>
    print a
    print b
}
"#,
    );
    assert_eq!(
        dump.matches("construct map:").count(),
        2,
        "each ascribed JSON object literal must build the ascribed map: {dump}"
    );
}

#[test]
fn json_struct_wire_key_with_a_backslash_escape_loweres_decoded() {
    // A `@ json` name is a text literal: `«a\\b»` names the three characters
    // `a\b`, the same key the JSON object literal `{ "a\\b": 4 }` decodes to.
    // Recording must store the decoded text, never the interned payload with
    // its escape pair intact (corpus: json-genus/backslash-wire-key-keeps-one-backslash).
    let source = r#"+++
locale = "en"
+++
@ json
class Record {
    @ json { name = «a\\b» }
    mut signed slashed
    mut signed plain
}
"#;
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let validation = lowered.validated.validation();
    let keys = validation
        .json_struct_field_keys
        .values()
        .next()
        .expect("the @ json class records one field-key map");
    let interner = validation
        .interner
        .as_interner()
        .expect("validation carries the interner");
    let wire_key = |field: &str| {
        keys.iter()
            .find(|(symbol, _)| interner.resolve(**symbol) == field)
            .map(|(_, key)| key.as_str())
    };
    assert_eq!(wire_key("slashed"), Some("a\\b"), "the wire key is the decoded literal text");
    assert_eq!(wire_key("plain"), Some("plain"), "a field without an override keeps its name");
}

#[test]
fn missing_array_row_is_a_named_lowering_error_not_a_dropped_statement() {
    // Loop and reduction lowering reach `lista<T>` rows through
    // `require_array`; a bare `find_array(..)?` returned `None` with no
    // diagnostic and the enclosing loop vanished from MIR. Lowering
    // pre-interns the rows source programs need, so the missing row is pinned
    // at the helper every loop site shares.
    let types = TypeTable::new();
    let fractus = types.primitive(Primitive::Float);
    assert!(types.find_array(fractus).is_none(), "the fixture row must start absent");
    let mut builder = FunctionBuilder::new(&types);
    assert_eq!(
        builder.require_array(fractus, Span::default(), "itera cursor element list"),
        None
    );
    assert_eq!(builder.errors.len(), 1, "the miss must push exactly one error");
    assert_eq!(
        builder.errors[0].issue,
        "missing_type_information_for_mir_lowering_itera_cursor_element_list"
    );

    let mut types = TypeTable::new();
    let fractus = types.primitive(Primitive::Float);
    let array = types.array(fractus);
    let mut builder = FunctionBuilder::new(&types);
    assert_eq!(
        builder.require_array(fractus, Span::default(), "itera cursor element list"),
        Some(array)
    );
    assert!(builder.errors.is_empty(), "the happy path pushes nothing");
}

#[test]
fn thread_return_is_refused_by_semantic_analysis_until_lane_lowering_lands() {
    let source = r"
@ nucleum
@ publica
functio k(in tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ex src apud [i] filum lane sit value {
        redde filum
    }
}
";
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let diagnostics = match crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()) {
        Err(diagnostics) => diagnostics,
        Ok(_) => panic!("`redde filum` must be refused before MIR lowering"),
    };
    assert!(
        diagnostics.iter().any(|diagnostic| diagnostic.diagnostic_id
            == Some(crate::diagnostics::DiagnosticId::ReturnThreadLoweringPending))
    );
}

#[test]
fn generic_size_carrier_uses_an_annotated_whole_shape() {
    let source = r#"
functio fac<T, magnitudo Figura>(T x) → tensor<T, Figura> {
    redde vacua
}

incipit {
    sit tensor<signatus, [2, 2]> u ← fac(5)
    nota u.longitudo()
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a size inferred from the store annotation lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the bound-from-annotation call validates");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let call_args = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { args, .. } if args.len() == 2 => Some(args.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        call_args,
        [vec![
            MirOperand::Constant(MirConstant::Int(5)),
            MirOperand::Constant(MirConstant::Int(4))
        ]],
        "the hidden size formal receives the annotated shape's element count"
    );
}

#[test]
fn generic_size_class_argument_binds_the_caller_size_index() {
    let source = r#"
class Session<size C> {
    mut list<tensor<f32, [C, 4]>> ka
    mut tensor<f32, [2, C]> sc
    mut signed length
}

fn feed<size C>(mut Session<size C> s, signed n) → signed {
    s.length ← s.length + n
    return s.length
}

fn run(signed capacity) → void {
    let size C ← capacity
    let tensor<f32, [2, C]> sc ← tf32[2, C] {}
    mut list<tensor<f32, [C, 4]>> ka ← empty
    for range 0 ‥ 3 let l {
        let tensor<f32, [C, 4]> k ← tf32[C, 4] {}
        ka.append(k)
    }
    mut Session<size C> s ← Session<size C> { ka = ka, sc = sc, length = 0 }
    print feed(mut s, 5)
}

main {
    run(16)
}
"#;
    let session = Session::new(Config::default());
    let unit =
        crate::driver::analyze_source(&session, "generic-size-class-argument.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a size-generic class argument lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the size-generic class call validates");

    // The call keys `feed` by the caller's runtime size index, so the instance's
    // class parameter and the passed argument carry the same applied size.
    assert_eq!(lowered.monomorphizations.len(), 1, "one feed instance");
    let instance = lowered.monomorphizations[0].function;
    let functions = &lowered.validated.program().functions;
    let formal = functions
        .iter()
        .find(|function| function.id == instance)
        .expect("instance body")
        .params[0]
        .ty;
    let types = lowered.validated.validation().types.as_table();
    let radix_types::Type::Applied(_, formal_args) = types.get(formal.semantic_id()) else {
        panic!("the instance formal is the size-generic class application");
    };
    let [radix_types::AppliedArg::Size(formal_size)] = formal_args.as_slice() else {
        panic!("the class application carries one size argument");
    };
    assert!(
        matches!(
            types.get_index(*formal_size),
            radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(_))
        ),
        "the instance formal carries the caller's own size witness, not the callee's field axis: {:?}",
        types.get_index(*formal_size)
    );

    let mut argument_sizes = Vec::new();
    for function in functions.iter().filter(|function| function.id != instance) {
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            let MirStatementKind::Call { callee: MirCallee::Function(target), args, .. } = &statement.kind else {
                continue;
            };
            if *target != instance {
                continue;
            }
            let [MirOperand::Place(place), ..] = args.as_slice() else {
                panic!("the class argument is a place");
            };
            let MirPlaceBase::Local(local) = place.base else {
                panic!("the class argument is a local place");
            };
            let argument_ty = function
                .locals
                .iter()
                .find(|decl| decl.id == local)
                .expect("local declaration")
                .ty;
            let radix_types::Type::Applied(_, argument_args) = types.get(argument_ty.semantic_id()) else {
                panic!("the argument is the same class application");
            };
            let [radix_types::AppliedArg::Size(size)] = argument_args.as_slice() else {
                panic!("the argument carries one size argument");
            };
            argument_sizes.push(*size);
        }
    }
    assert_eq!(argument_sizes.len(), 1, "one rewritten feed call");
    assert!(
        types.index_equals(argument_sizes[0], *formal_size),
        "the instance formal and the argument carry the same size index"
    );
}

#[test]
fn generic_size_class_argument_instance_body_uses_the_size() {
    let source = r#"
class Session<size C> {
    mut list<tensor<f32, [C, 4]>> ka
    mut tensor<f32, [2, C]> sc
    mut signed length
}

fn feed<size C>(mut Session<size C> s, signed n) → signed {
    s.sc ← tf32[2, C] {}
    s.length ← s.length + n
    return s.length
}

fn run(signed capacity) → void {
    let size C ← capacity
    let tensor<f32, [2, C]> sc ← tf32[2, C] {}
    mut list<tensor<f32, [C, 4]>> ka ← empty
    for range 0 ‥ 3 let l {
        let tensor<f32, [C, 4]> k ← tf32[C, 4] {}
        ka.append(k)
    }
    mut Session<size C> s ← Session<size C> { ka = ka, sc = sc, length = 0 }
    print feed(mut s, 5)
}

main {
    run(16)
}
"#;
    let session = Session::new(Config::default());
    let unit =
        crate::driver::analyze_source(&session, "generic-size-class-argument.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("a size-generic class argument whose body uses the size lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the instance body resolves its size from its own parameter");
}

#[test]
fn generic_size_carrier_multiplies_an_explicit_whole_shape() {
    let source = r#"
functio make<T, magnitudo Figura>(T x) → tensor<T, Figura> {
    redde vacua
}

incipit {
    sit tensor<signatus, [2, 2]> u ← make<signatus, magnitudo [2, 2]>(5)
    nota u.longitudo()
}
"#;
    let unit = analyze(source);
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("an explicit multi-axis size lowers");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the explicit multi-axis call validates");

    assert_eq!(lowered.monomorphizations.len(), 1);
    let call_args = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Call { args, .. } if args.len() == 2 => Some(args.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        call_args,
        [vec![
            MirOperand::Constant(MirConstant::Int(5)),
            MirOperand::Constant(MirConstant::Int(4))
        ]],
        "the hidden size formal receives the explicit shape's element count"
    );
}

// ---------------------------------------------------------------------------
// J — Closures capturing a value whose type carries a run-time size
// ---------------------------------------------------------------------------

/// What a closure body that reads a run-time-sized capture lowered to.
struct RuntimeSizeClosures {
    /// Per closure environment, the names of its captured bindings, sorted.
    captures: Vec<Vec<String>>,
    /// Calls left against a generic definition inside a closure body.
    generic_calls_in_closures: usize,
    /// Calls in closure bodies that reach a monomorphized instance directly.
    instance_calls_in_closures: Vec<Vec<MirOperand>>,
}

/// Lower for the clif target and validate; then report how the closure bodies call. A closure
/// that captures a run-time-sized value must bind the size in its own body, so every generic call
/// it makes resolves to a concrete instance: no backend dispatches a generic definition.
fn lower_runtime_size_closures(name: &str, source: &str) -> RuntimeSizeClosures {
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, name, source, AnalyzeRequest::default()).expect("analysis succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("closure capturing a run-time-sized value lowers: {errors:?}"));
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("closure capturing a run-time-sized value validates");

    let instances = lowered
        .monomorphizations
        .iter()
        .map(|instance| instance.function)
        .collect::<Vec<_>>();
    let closure_functions = lowered
        .closure_environments
        .iter()
        .map(|environment| environment.function)
        .collect::<Vec<_>>();
    let mut generic_calls_in_closures = 0;
    let mut instance_calls_in_closures = Vec::new();
    for function in lowered
        .validated
        .program()
        .functions
        .iter()
        .filter(|function| closure_functions.contains(&function.id))
    {
        for statement in function.blocks.iter().flat_map(|block| &block.statements) {
            match &statement.kind {
                MirStatementKind::Call { callee: MirCallee::Definition { .. }, .. } => generic_calls_in_closures += 1,
                MirStatementKind::Call { callee: MirCallee::Function(target), args, .. }
                    if instances.contains(target) =>
                {
                    instance_calls_in_closures.push(args.clone());
                }
                _ => {}
            }
        }
    }
    let captures = lowered
        .closure_environments
        .iter()
        .map(|environment| {
            let mut names = environment
                .captures
                .iter()
                .map(|capture| lowered.interner.resolve(capture.name).to_owned())
                .collect::<Vec<_>>();
            names.sort();
            names
        })
        .collect();
    RuntimeSizeClosures { captures, generic_calls_in_closures, instance_calls_in_closures }
}

#[test]
fn closure_capturing_a_runtime_size_class_value_binds_the_size() {
    let source = r#"
class Weights<size D> {
    let tensor<f32, [D]> out_norm
}

fn build(signed d) → (signed) → signed {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    let Weights<size D> w ← Weights<size D> { out_norm = n }
    return fn (signed ignored) → signed ∴ w.out_norm.length()
}

main {
    let (signed) → signed count ← build(3)
    print count(0)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-value.fab", source);
    assert_eq!(
        lowered.captures,
        [vec!["D".to_owned(), "w".to_owned()]],
        "the environment carries the size witness beside the value whose type names it"
    );
    assert_eq!(lowered.generic_calls_in_closures, 0);
}

#[test]
fn closure_calling_a_size_generic_function_reaches_a_concrete_instance() {
    let source = r#"
class Weights<size D> {
    let tensor<f32, [D]> out_norm
}

fn width<size D>(Weights<size D> w, signed k) → signed {
    let tensor<f32, [D]> scratch ← tf32[D] {}
    return scratch.length() + k
}

fn build(signed d) → (signed) → signed {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    let Weights<size D> w ← Weights<size D> { out_norm = n }
    return fn (signed k) → signed ∴ width(w, k)
}

main {
    let (signed) → signed run ← build(3)
    print run(5)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-call.fab", source);
    assert_eq!(
        lowered.generic_calls_in_closures, 0,
        "the closure body binds the captured size, so the call is monomorphized like any caller's"
    );
    assert_eq!(
        lowered.instance_calls_in_closures.len(),
        1,
        "the closure calls the size-generic function's concrete instance"
    );
}

#[test]
fn closure_passing_a_captured_size_as_a_hidden_size_argument() {
    let source = r#"
fn extent<size N>() → signed {
    let tensor<f32, [N]> scratch ← tf32[N] {}
    return scratch.length()
}

fn build(signed d) → (signed) → signed {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    return fn (signed k) → signed ∴ extent<size D>() + n.length() + k
}

main {
    let (signed) → signed run ← build(3)
    print run(5)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-hidden.fab", source);
    assert_eq!(lowered.generic_calls_in_closures, 0);
    let [args] = lowered.instance_calls_in_closures.as_slice() else {
        panic!("one instance call in the closure: {:?}", lowered.instance_calls_in_closures);
    };
    assert!(
        matches!(args.as_slice(), [MirOperand::Place(_)]),
        "the hidden size formal receives the captured size, not a constant: {args:?}"
    );
}

#[test]
fn closure_capturing_a_size_named_only_as_an_explicit_size_argument() {
    let source = r#"
fn extent<size N>() → signed {
    let tensor<f32, [N]> scratch ← tf32[N] {}
    return scratch.length()
}

fn build(signed d) → (signed) → signed {
    let size D ← d
    return fn (signed k) → signed ∴ extent<size D>() + k
}

main {
    let (signed) → signed run ← build(3)
    print run(5)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-explicit.fab", source);
    assert_eq!(
        lowered.captures,
        [vec!["D".to_owned()]],
        "a size named only as an explicit size argument is captured for the hidden carrier"
    );
    let [args] = lowered.instance_calls_in_closures.as_slice() else {
        panic!("one instance call in the closure: {:?}", lowered.instance_calls_in_closures);
    };
    assert!(matches!(args.as_slice(), [MirOperand::Place(_)]), "{args:?}");
}

#[test]
fn closures_sharing_a_captured_runtime_size_class_value_each_bind_the_size() {
    let source = r#"
class Weights<size D> {
    let tensor<f32, [D]> out_norm
}

class Model {
    let (signed) → string run
    let (signed) → signed count
}

fn use_weights<size D>(Weights<size D> w, signed k) → string {
    return "k=§"(k)
}

fn build(signed d) → Model {
    let size D ← d
    let tensor<f32, [D]> n ← tf32[D] {}
    let Weights<size D> w ← Weights<size D> { out_norm = n }
    return Model {
        run = fn (signed k) → string ∴ use_weights(w, k),
        count = fn (signed ignored) → signed ∴ w.out_norm.length()
    }
}

main {
    let Model model ← build(3)
    print model.run(5)
    print model.count(0)
}
"#;
    let lowered = lower_runtime_size_closures("captured-runtime-size-shared.fab", source);
    assert_eq!(
        lowered.captures,
        [
            vec!["D".to_owned(), "w".to_owned()],
            vec!["D".to_owned(), "w".to_owned()]
        ],
        "each closure environment carries its own copy of the size witness"
    );
    assert_eq!(lowered.generic_calls_in_closures, 0);
    assert_eq!(
        lowered.instance_calls_in_closures.len(),
        1,
        "run calls the use_weights instance"
    );
}

#[test]
fn text_slice_return_into_nullable_result_lowers_without_a_contract_diagnostic() {
    // A `sectio` slice returned straight into a `textus ∪ nihil` result, in
    // both recovery forms (`⊥` default and the `fac`/`cape` handler). The
    // checked call records its own textus type; the union widening belongs to
    // the `⊥` default / return boundary, so MIR validation sees the exact
    // intrinsic contract instead of `text slice result is not textus`.
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let source = r#"
fn element_tag(string text, signed a) → string ∪ none {
    return text.at(a) ⊥ null
}
fn tag_catch(string text, signed a, signed b) → string ∪ none {
    do { return text.slice(a, b) } catch err { return null }
}
fn main() → signed { return 0 }
"#;
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let lowered = match lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()) {
        Ok(lowered) => lowered,
        Err(errors) => {
            assert!(
                errors
                    .iter()
                    .all(|error| error.issue != "invalid_mir_text_slice_result_is_not_textus"),
                "MIR must not report invalid_mir_text_slice_result_is_not_textus: {errors:?}"
            );
            panic!("MIR lowering failed: {errors:?}");
        }
    };
    assert!(
        lowered
            .validated
            .program()
            .functions
            .iter()
            .filter(|function| function.name.is_some())
            .count()
            >= 3,
        "the lowered unit carries main and both slice-returning functions"
    );
}

#[test]
fn size_generic_axis_reduction_lowers_and_populates_group_dimensions() {
    let session = Session::new(Config::default());
    let source = r#"+++
locale = "en"
+++
@ public
kernel row_sums<size R, size C>(tensor<f32, [R, C]> xs) → tensor<f32, [R]> {
    return xs.sum(axis 1)
}

@ public
kernel col_sums<size R, size C>(tensor<f32, [R, C]> xs) → tensor<f32, [C]> {
    return xs.sum(axis 0)
}

main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tensor<f32, [2, 3]> grid_a ← flat ↦ tensor<f32, [2, 3]>
    print row_sums(grid_a)
    print col_sums(grid_a)
    let tensor<f32, [3, 2]> grid_b ← flat ↦ tensor<f32, [3, 2]>
    print row_sums(grid_b)
}
"#;
    let unit = crate::driver::analyze_source(&session, "axis_generic.fab", source, AnalyzeRequest::default())
        .expect("size-generic axis reduction checks");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("size-generic axis reduction lowers");
    let mut group_dims: Vec<Vec<u64>> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                MirIntrinsic::ThreadReduce(filum) => filum.group.as_ref().map(|g| g.dimensions.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    group_dims.sort();
    assert_eq!(group_dims, vec![vec![2], vec![3], vec![3]]);
}

#[test]
fn register_products_into_optional_and_union_returns_lower_cleanly() {
    let session = Session::new(Config::default());
    let source = r#"+++
locale = "en"
+++
type Mat2 = matrix<f32, [2, 2]>

fn compose(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> ∪ none {
    return a ⋅ b
}

fn compose_method(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> ∪ none {
    return a.matmul(b)
}

fn compose_union(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> ∪ int {
    return a ⋅ b
}

fn compose_alias(Mat2 a, Mat2 b) → Mat2 ∪ none {
    return a ⋅ b
}

fn transpose_opt(matrix<f32, [2, 3]> a) → matrix<f32, [3, 2]> ∪ none {
    return a.transpose()
}

fn matvec_opt(matrix<f32, [2, 2]> a, vector<f32, size 2> v) → vector<f32, size 2> ∪ none {
    return a ⋅ v
}

fn vecmat_opt(vector<f32, size 2> v, matrix<f32, [2, 2]> a) → vector<f32, size 2> ∪ none {
    return v ⋅ a
}

fn outer_opt(vector<f32, size 2> u, vector<f32, size 2> v) → matrix<f32, [2, 2]> ∪ none {
    return u ⊗ v
}

main {
    let matrix<f32, [2, 2]> a ← [[1.0, 0.0], [0.0, 1.0]] ↦ matrix<f32, [2, 2]>
    let matrix<f32, [2, 3]> r ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ matrix<f32, [2, 3]>
    let vector<f32, size 2> v ← [1.0, 2.0] ↦ vector<f32, size 2>
    let _ c1 ← compose(a, a)
    let _ c2 ← compose_method(a, a)
    let _ c3 ← compose_union(a, a)
    let _ c4 ← compose_alias(a, a)
    let _ c5 ← transpose_opt(r)
    let _ c6 ← matvec_opt(a, v)
    let _ c7 ← vecmat_opt(v, a)
    let _ c8 ← outer_opt(v, v)
    print c1 ⊨ none
    print c2 ⊨ none
    print c3 ⊨ signed
    print c4 ⊨ none
    print c5 ⊨ none
    print c6 ⊨ none
    print c7 ⊨ none
    print c8 ⊨ none
}
"#;
    let unit = crate::driver::analyze_source(&session, "matrix_optional_return.fab", source, AnalyzeRequest::default())
        .expect("register optional/union returns check");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("register optional/union returns lower and validate");
    let compose_fn = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| unit.interner.resolve(name) == "compose")
        })
        .expect("compose function present in lowered MIR");
    let builds_matrix = compose_fn.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::Construct { aggregate, .. }
                    if aggregate.kind == radix_mir::MirAggregateKind::Matrix
            )
        })
    });
    assert!(
        builds_matrix,
        "compose must construct a concrete Matrix aggregate before returning into the optional slot"
    );
}

#[test]
fn char_classification_unicode_corpus_compiles_for_clif() {
    let fixture = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/littera/char-classification-unicode/main.fab"
    ));
    let source = fixture
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("\n+++ text stdout")
        .next()
        .unwrap();
    // The fixture declares `locale = "en"`, so its method surfaces come from
    // that pack; the la default would not exercise the English reader rows.
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_locale_pack(pack),
    );
    let unit = crate::driver::analyze_source(&session, "char-classification.fab", source, AnalyzeRequest::default())
        .expect("classification source analyzes");
    let result = crate::driver::compile_analyzed(&session, "char-classification.fab", source, unit);
    assert!(result.success(), "CLIF compilation failed: {:?}", result.diagnostics);
}

#[test]
fn char_classification_multi_scalar_literal_receiver_is_rejected() {
    let source = "main { print '77'.letter() }";
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let Err(errors) = crate::driver::analyze_source(&session, "char-literal.fab", source, AnalyzeRequest::default())
    else {
        panic!("multi-scalar ASCII receiver must be rejected");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::UnknownMethod)),
        "{errors:?}"
    );
}

#[test]
fn alias_class_head_construction_lowers_struct() {
    let source = r#"
class C<T> { let T value }
type SV = C<signed>
fn build() → signed {
    let SV sv ← SV { value = 7 }
    return sv.value
}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(dump.contains("construct struct def#"), "{dump}");
    assert!(!dump.contains("verte cast before aggregate MIR lowering"));
}

#[test]
fn alias_record_identity_ascription_lowers() {
    let source = r#"
type R = record<value: int>
fn read() → signed {
    let record<value: int> original ← record<value: int> { value = 7 }
    let R copy ← original ∷ R
    return copy.value
}
"#;
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(dump.contains("construct record"), "{dump}");
}

#[test]
fn alias_collection_identity_ascription_lowers() {
    let source = r#"
type Numbers = list<signed>
type NumbersAgain = Numbers
type Vec2 = vector<f32, size 2>
type Unique = set<signed>
type Scores = map<string, int>
fn read() {
    let list<signed> xs ← [7, 8]
    let NumbersAgain ys ← xs ∷ NumbersAgain
    print ys
    let vector<f32, size 2> v ← [1.0, 2.0] ↦ vector<f32, size 2>
    let Vec2 w ← v ∷ Vec2
    print w[1]
    let set<signed> s ← [3, 4, 3]
    let Unique t ← s ∷ Unique
    print t.length(), t.has(4)
    let map<string, int> m ← { "a": 10 }
    let Scores n ← m ∷ Scores
    print n.length(), n["a"]
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(dump.contains("construct array"), "{dump}");
}

#[test]
fn aliased_b8_generic_word_and_page_endian_conversions_keep_matching_return_types() {
    for (case, source, expected_capacity) in [
        (
            "generic-page-aliased-b8-matching-accepts",
            include_str!(
                "../../../../corpus/behavior/conversio-matrix/generic-page-aliased-b8-matching-accepts/main.fab"
            ),
            8192_u64,
        ),
        (
            "generic-word-aliased-b8-matching-accepts",
            include_str!(
                "../../../../corpus/behavior/conversio-matrix/generic-word-aliased-b8-matching-accepts/main.fab"
            ),
            8_u64,
        ),
    ] {
        let session = Session::new(Config::default().with_target(Target::MirClif));
        let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
            .unwrap_or_else(|errors| panic!("{case}: analysis fails: {errors:?}"));
        let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
            .unwrap_or_else(|errors| panic!("{case}: MIR lowering fails: {errors:?}"));
        let types = &lowered.validated.validation().types;
        let mut checked = 0;
        for call in lowered
            .validated
            .program()
            .functions
            .iter()
            .chain(lowered.generic_templates.iter())
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => Some(call),
                _ => None,
            })
        {
            let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                continue;
            };
            let Type::BoundedBytes { capacity } = types.get(conversion.target_ty.semantic_id()) else {
                continue;
            };
            let IndexExpr::Literal(value) = types.get_index(*capacity) else {
                panic!("{case}: bounded byte-list capacity is not a literal");
            };
            assert_eq!(*value, expected_capacity, "{case}: unexpected conversion capacity");
            assert!(
                types.equals(conversion.target_ty.semantic_id(), call.return_ty.semantic_id()),
                "{case}: endian conversion target {:?} does not match its return type {:?}",
                conversion.target_ty,
                call.return_ty
            );
            checked += 1;
        }
        assert!(checked > 0, "{case}: no aliased b8 endian conversion reached MIR");
    }
}

#[test]
fn dynamic_ranged_gather_corpus_lowers_to_mir() {
    let case = include_str!("../../../../corpus/behavior/dynamic-ranged-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "gather.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("gather lowers to MIR");
}

#[test]
fn dynamic_ranged_gather_operand_without_cli_does_not_bind() {
    let case = include_str!("../../../../corpus/behavior/dynamic-ranged-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let annotation = "@ cli { name = \"dynamic-ranged-tensor-gather\" }\n";
    assert_eq!(source.matches(annotation).count(), 1);
    let source = source.replace(annotation, "");
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let Err(errors) = crate::driver::analyze_source(&session, "gather.fab", &source, AnalyzeRequest::default()) else {
        panic!("an operand without a CLI root must not create an argument record");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::TypeHasNoField)),
        "expected the missing args.n field, got {errors:?}"
    );
}

#[test]
fn dynamic_ranged_gather_cli_on_kernel_is_rejected() {
    let case = include_str!("../../../../corpus/behavior/dynamic-ranged-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let annotation = "@ cli { name = \"dynamic-ranged-tensor-gather\" }\n";
    assert_eq!(source.matches(annotation).count(), 1);
    let source = source
        .replacen(annotation, "", 1)
        .replacen("@ kernel\n", &format!("{annotation}@ kernel\n"), 1);
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let Err(errors) = crate::driver::analyze_source(&session, "gather.fab", &source, AnalyzeRequest::default()) else {
        panic!("a CLI annotation on a kernel must be rejected");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::CliOnNotMain)),
        "expected CliOnNotMain, got {errors:?}"
    );
}

#[test]
fn dynamic_trapping_gather_corpus_cli_analyzes() {
    let case = include_str!("../../../../corpus/behavior/dynamic-trapping-tensor-gather/main.fab");
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let session = Session::new(Config::default().with_target(Target::HirRust));
    crate::driver::analyze_source(&session, "gather.fab", source, AnalyzeRequest::default())
        .expect("trapping gather CLI analyzes");
}

#[test]
fn intersection_bound_reference_lowers_to_validated_mir() {
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let source = include_str!("../../../../corpus/reference/keyword/implet/multi-bound.fab");
    let unit = crate::driver::analyze_source(&session, "multi-bound.fab", source, AnalyzeRequest::default())
        .expect("intersection bound reference checks");
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("intersection bound reference lowers to validated MIR");
}

#[test]
fn lowers_formata_hole_inferred_from_expected_tensor() {
    let case =
        include_str!("../../../../corpus/behavior/tensor-type-directed/formata-hole-infers-from-expected/main.fab");
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let dump = dump_source(source);
    assert!(dump.contains("runtime collection tensor_reshape"), "{dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn generic_struct_with_direction_policy_monomorphizes_and_validates() {
    let source = r#"+++
locale = "en"
+++

class Box<K, via Dir ∈ [asc, desc] = asc> {
    mut list<K> index = []

    fn put(K key) → void {
        insert<K, via Dir>(mut self.index, key)
    }

    fn keys() → list<K> {
        return self.index
    }
}

fn empty<K, via Dir ∈ [asc, desc] = asc>() → Box<K, via Dir> {
    return Box {}
}

@ private
fn insert<K, via Dir ∈ [asc, desc]>(mut list<K> index, K key) → void {
    index.append(key)
    index.sort<via Dir>()
}

main {
    mut Box<string, via asc> a ← empty<string, via asc>()
    mut Box<string, via desc> d ← empty<string, via desc>()
    a.put("b")
    a.put("a")
    d.put("b")
    d.put("a")
    assert a.keys().length() ≡ 2
    assert d.keys().length() ≡ 2
}
"#;
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit =
        crate::driver::analyze_source(&session, "box.fab", source, AnalyzeRequest::default()).expect("Box analyzes");
    lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("generic struct with asc and desc direction policies lowers to validated MIR");
}

#[test]
fn lowers_range_inclusion_methods_and_glyphs_to_validated_mir() {
    let source = r"fn check(range<signed> a, range<signed> b) → bool {
    let bool g1 ← a ⊂ b
    let bool g2 ← a ⊆ b
    let bool g3 ← a ⊃ b
    let bool g4 ← a ⊇ b
    let bool m1 ← a.subset(b)
    let bool m2 ← a.subseteq(b)
    let bool m3 ← a.supset(b)
    let bool m4 ← a.supseteq(b)
    return g1 and g2 and g3 and g4 and m1 and m2 and m3 and m4
}";
    let session = Session::new(Config::default().with_target(Target::MirClif));
    let unit = crate::driver::analyze_source(&session, "range_inclusion.fab", source, AnalyzeRequest::default())
        .expect("range inclusion checks");
    let dump = dump_analyzed_unit(unit.application_view()).expect("range inclusion lowers to validated MIR");
    for op in [
        "runtime collection is_strict_subset",
        "runtime collection is_subset",
        "runtime collection is_strict_superset",
        "runtime collection is_superset",
    ] {
        assert_eq!(
            dump.matches(op).count(),
            2,
            "expected glyph + method lowering for `{op}` in:\n{dump}"
        );
    }
}

#[test]
fn lowers_specialized_conversion_policy_corpus_cases() {
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../../corpus/behavior/conversion-policy-param/en/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/behavior/conversion-policy-param/la/main.fab"),
        ),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout\n")
            .unwrap()
            .0;
        let pack =
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(pack);
        let session = Session::new(config.clone());
        let mut unit =
            crate::driver::analyze_source(&session, "conversion_policy.fab", source, AnalyzeRequest::default())
                .expect("analysis succeeds");
        crate::driver::qualify_for_target(&mut unit, &config, "conversion_policy.fab", source)
            .expect("qualification specializes policy bindings");
        let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
        assert!(dump.contains("runtime convert runtime"), "{locale}: {dump}");
    }
}

#[test]
fn rejects_specialized_conversion_policy_corpus_cases() {
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../../corpus/reference/reject/conversion-policy-param/en/main.fab"),
        ),
        (
            "la",
            include_str!("../../../../corpus/reference/reject/conversion-policy-param/la/main.fab"),
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").unwrap().1;
        let pack =
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale)).unwrap();
        let config = Config::default()
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(pack);
        let session = Session::new(config.clone());
        let errors =
            match crate::driver::analyze_source(&session, "conversion_policy.fab", source, AnalyzeRequest::default()) {
                Ok(_) => panic!("wrong-family policy must be rejected"),
                Err(errors) => errors,
            };
        assert!(
            errors
                .iter()
                .any(|error| error.diagnostic_id
                    == Some(crate::diagnostics::DiagnosticId::ConversionViaPolicyParamMismatch)),
            "{locale}: {errors:?}"
        );
    }
}

#[test]
fn lowers_forwarded_rope_layout_policy_parameter_for_both_layouts() {
    let source = r#"
fn apply_rope<size D, via Layout ∈ [interleaved, half]>(
    tensor<f32, [4]> x,
    signed pos,
    tensor<f32, [1, 2, 3]> table
) → tensor<f32, [4]> {
    return x.rope<size D, via Layout>(pos, table)
}

fn outer_rope<size D, via L ∈ [interleaved, half]>(
    tensor<f32, [4]> x,
    signed pos,
    tensor<f32, [1, 2, 3]> table
) → tensor<f32, [4]> {
    return apply_rope<size D, via L>(x, pos, table)
}

main {
    let list<f32> flat ← [1.0, 0.0, 0.0, 0.0]
    let tensor<f32, [4]> x ← flat ↦ tensor<f32, [4]>
    let list<f32> table_flat ← [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
    let tensor<f32, [1, 2, 3]> rope_table ← table_flat ↦ tensor<f32, [1, 2, 3]>
    print outer_rope<size 4, via interleaved>(x, 0, rope_table)
    print outer_rope<size 4, via half>(x, 0, rope_table)
}
"#;
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_resolved_locale_pack(pack);
    let session = Session::new(config.clone());
    let mut unit =
        crate::driver::analyze_source(&session, "rope_policy_forward.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    crate::driver::qualify_for_target(&mut unit, &config, "rope_policy_forward.fab", source)
        .expect("qualification succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("MIR lowering succeeds for forwarded rope layout policy");
    let ops: Vec<radix_mir::MirCollectionOp> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                radix_mir::MirIntrinsic::Collection(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorRope),
        "expected TensorRope in specialized MIR: {ops:?}"
    );
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorRopeHalf),
        "expected TensorRopeHalf in specialized MIR: {ops:?}"
    );
}

#[test]
fn lowers_forwarded_softmax_mask_policy_parameter_for_both_masks() {
    let source = r#"
fn apply_softmax<via Mask ∈ [full, causal]>(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    return x.softmax<via Mask>()
}

fn outer_softmax<via M ∈ [full, causal]>(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    return apply_softmax<via M>(x)
}

main {
    let list<f32> flat ← [0.0, 0.0, 0.0, 0.0]
    let tensor<f32, [2, 2]> x ← flat ↦ tensor<f32, [2, 2]>
    print outer_softmax<via full>(x)
    print outer_softmax<via causal>(x)
}
"#;
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_resolved_locale_pack(pack);
    let session = Session::new(config.clone());
    let mut unit =
        crate::driver::analyze_source(&session, "softmax_policy_forward.fab", source, AnalyzeRequest::default())
            .expect("analysis succeeds");
    crate::driver::qualify_for_target(&mut unit, &config, "softmax_policy_forward.fab", source)
        .expect("qualification succeeds");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("MIR lowering succeeds for forwarded softmax mask policy");
    let ops: Vec<radix_mir::MirCollectionOp> = lowered
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                radix_mir::MirIntrinsic::Collection(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorSoftmax),
        "expected TensorSoftmax in specialized MIR: {ops:?}"
    );
    assert!(
        ops.contains(&radix_mir::MirCollectionOp::TensorCausalMaskedSoftmax),
        "expected TensorCausalMaskedSoftmax in specialized MIR: {ops:?}"
    );
}
