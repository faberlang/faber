use super::*;

#[test]
// ===========================================================================
// Section H: Aggregate construction — struct, array, map, set, tensor
// ===========================================================================

fn lowers_struct_construction_and_field_read() {
    let dump = dump_source(
        r#"
genus Persona { varia textus nomen varia signatus aetas }
functio nomen() → textus {
    sit Persona p ← Persona { nomen = "Ada", aetas = 36 }
    redde p.nomen
}
"#,
    );

    assert!(dump.contains("construct struct def#"));
    assert!(dump.contains("sym#"));
    assert!(dump.contains("const string sym#"));
    assert!(dump.contains("const signed 36"));
    assert!(dump.contains("return _0.sym#"));
}

#[test]
fn lowers_struct_construction_field_defaults() {
    let dump = dump_source(
        r#"
genus Persona { varia textus nomen varia signatus aetas = 0 }
functio aetas() → signatus {
    sit Persona p ← Persona { nomen = "Ada" }
    redde p.aetas
}
"#,
    );

    assert!(dump.contains("construct struct def#"));
    assert!(dump.contains("const string sym#"));
    assert!(dump.contains("const signed 0"));
    assert!(dump.contains("return _0.sym#"));
}

#[test]
fn lowers_array_spread_and_index_read() {
    let dump = dump_source(
        r"
functio primus() → signatus {
    sit lista<signatus> xs ← [1, 2]
    sit lista<signatus> ys ← [0, sparge xs]
    redde ys[0]
}
",
    );

    assert!(dump.contains("construct array"));
    assert!(dump.contains("[const signed 0, ..._0]"));
    assert!(dump.contains("return _1[const signed 0]"));
}

#[test]
fn lowers_array_literal_with_spread_of_inferred_lists() {
    // WHY: the spread sources are inferred bounded-array literals; the outer
    // list construction routes through an inferred local because a
    // return-position spread of a bounded local is rejected by the frontend
    // expected-element check, not by MIR lowering.
    let dump = dump_source(
        r"
functio build() → lista<signatus> {
    sit _ a ← [1, 2]
    sit _ b ← [3, 4]
    sit _ c ← [0, sparge a, sparge b, 5]
    redde c
}
",
    );

    assert!(dump.contains("construct array"));
    assert!(dump.contains("[const signed 0, ..._"));
}

#[test]
fn lowers_nested_json_value_literal() {
    let dump = dump_source(
        r#"
incipit {
    sit valor nidum ← { "extra": { "medium": 1 }, "items": [1, { "x": 2 }] } ↦ valor
    nota nidum
}
"#,
    );

    assert!(dump.contains("construct map"));
    assert!(dump.contains("construct array"));
    assert!(dump.contains("=> const signed 1"));
    assert!(dump.contains("=> const signed 2"));
    assert!(!dump.contains("nested JSON valor before nested aggregate MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[ignore = "MIR JsonValor — map/set construction lowering not yet implemented"]
#[test]
fn lowers_map_and_set_construction() {
    let map_dump = dump_source(
        r#"
functio lectio() → signatus {
    sit tabula<textus, numerus> xs ← { "a": 1, "b": 2 }
    redde xs["a"]
}
"#,
    );
    assert!(map_dump.contains("construct map"));
    assert!(map_dump.contains("=> const signed 1"));
    assert!(map_dump.contains("return _0[const string sym#"));

    let set_dump = dump_source("functio setum() → copia<signatus> { redde [1, 2] ∷ copia<signatus> }");
    assert!(set_dump.contains("construct set"));
    assert!(set_dump.contains("[const signed 1, const signed 2]"));
}

#[test]
fn edge_empty_list_ascribed_to_map_rejects_semantically() {
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let errors = crate::driver::analyze_source(
        &session,
        "test.fab",
        r#"
incipit {
    varia tabula<textus, numerus> vides ← [] ∷ tabula<textus, numerus>
    vides["alpha"] ← 10
    nota vides["alpha"]
}
"#,
        AnalyzeRequest::default(),
    );
    let errors = match errors {
        Ok(_) => panic!("an array ascribed to tabula must be rejected semantically"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::ArrayAscriptionToMap)),
        "the rejection must identify the array-to-map ascription rule: {errors:?}"
    );
}

#[test]
fn mir_rejects_map_construction_without_object_entries() {
    let mut types = TypeTable::new();
    let textus = types.primitive(Primitive::String);
    let numerus = types.primitive(Primitive::Int);
    let array = types.intern(Type::Array(numerus));
    let map = types.intern(Type::Map(textus, numerus));
    let span = Span::default();
    let source = HirExpression { id: HirId(0), kind: HirExpressionKind::Array(Vec::new()), ty: Some(array), span };
    let expr = HirExpression { id: HirId(1), kind: HirExpressionKind::Empty, ty: Some(map), span };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    assert!(builder.lower_verte(&source, map, None, &expr).is_none());
    assert!(
        builder.blocks[0].statements.is_empty(),
        "rejected construction must emit no MIR"
    );
    assert_eq!(builder.errors.len(), 1, "the fail-closed guard must report one error");
    assert_eq!(
        builder.errors[0].issue,
        "unsupported_mir_lowering_map_construction_without_object_entries_before_aggregate_mir_lowering"
    );
}

#[test]
fn sanctioned_empty_map_constructions_still_lower() {
    let object_dump = dump_source(
        r#"
incipit {
    varia tabula<textus, numerus> vides ← { "alpha": 1 }
    nota vides["alpha"]
}
"#,
    );
    assert!(
        object_dump.contains("construct map:"),
        "the object/entry construction must still build the map: {object_dump}"
    );

    let braces_dump = dump_source(
        r"
incipit {
    varia tabula<textus, numerus> vides ← {}
    nota vides.longitudo()
}
",
    );
    assert!(
        braces_dump.contains("construct map:"),
        "the empty braced literal is the no-entry object spelling and must construct the empty map: {braces_dump}"
    );

    let vacua_dump = dump_source(
        r"
incipit {
    varia tabula<textus, numerus> vides ← vacua
    nota vides.longitudo()
}
",
    );
    assert!(
        vacua_dump.contains("construct map:"),
        "the vacua marker must still construct the empty map: {vacua_dump}"
    );

    let en_empty_dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    mut map<string, int> seen ← empty
    print seen.length()
}
"#,
    );
    assert!(
        en_empty_dump.contains("construct map:"),
        "the en-locale empty marker must still construct the empty map: {en_empty_dump}"
    );
}

#[test]
fn lowers_field_and_index_assignment_places() {
    let field_dump = dump_source(
        r#"
genus Persona { varia textus nomen varia signatus aetas }
functio muta() → signatus {
    varia Persona p ← Persona { nomen = "Ada", aetas = 36 }
    p.aetas ← 37
    redde p.aetas
}
"#,
    );
    assert!(field_dump.contains("_0.sym#"));
    assert!(field_dump.contains("= const signed 37"));

    let index_dump = dump_source(
        r"
functio muta() → signatus {
    varia lista<signatus> xs ← [1, 2]
    xs[0] ← 5
    redde xs[0]
}
",
    );
    assert!(index_dump.contains("_0[const signed 0] = const signed 5"));
    assert!(index_dump.contains("return _0[const signed 0]"));
}

#[test]
fn lowers_tensor_bracket_access_to_tensor_runtime_ops() {
    let dump = dump_source(
        r"
functio muta(tf32[4] input, varia tf32[4] output, u32 id) → f32 {
    sit f32 value ← input[id]
    output[id] ← value
    redde value
}
",
    );

    assert!(dump.contains("construct array"));
    assert!(dump.contains("runtime collection tensor_get"));
    assert!(dump.contains("runtime collection tensor_set"));
    assert!(!dump.contains("Tensor"));
}

#[test]
fn lowers_tensor_activation_relu_to_tensor_relu_runtime_call() {
    let dump = dump_source(
        r"
functio muta(tf32[2] input) → tf32[2] {
    redde input.relu()
}
",
    );

    assert!(dump.contains("runtime collection tensor_relu"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn host_tensor_silu_keeps_f32_composition_wide_until_result_conversion() {
    let dump = dump_source(
        r"
functio silu(tf32[4] input) → tf32[4] {
    redde input.silu()
}
",
    );
    assert_eq!(dump.matches("runtime convert runtime ty#").count(), 2, "{dump}");
    assert!(dump.contains("runtime collection tensor_neg"), "{dump}");
    assert!(dump.contains("runtime collection tensor_add"), "{dump}");
    assert!(dump.contains("runtime collection tensor_div"), "{dump}");
}

#[test]
fn host_scalar_activations_keep_f32_composition_wide_until_result_conversion() {
    for (method, math_call) in [("gelu", "scalar_math_tanh"), ("silu", "scalar_math_exp")] {
        let source = format!(
            r"
functio act(f32 x) → f32 {{
    redde x.{method}()
}}
"
        );
        let unit = analyze(&source);
        let lowered =
            lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
        validate_program(lowered.validated.program(), lowered.validated.validation())
            .expect("composed scalar activation MIR must validate");
        let dump = dump_program(lowered.validated.program());
        assert_eq!(dump.matches("runtime convert runtime ty#").count(), 2, "{method}:\n{dump}");
        assert!(dump.contains(math_call), "{method}:\n{dump}");
    }

    // Trapping f32 yields bare f32 and widens to binary64 on host, while saturating f32 stays per-step.
    let trapping_unit = analyze(
        r"
functio trap_act(exactus<f32> x) → exactus<f32> {
    redde x.gelu()
}
",
    );
    let trapping_lowered = lower_analyzed_unit(trapping_unit.application_view(), MirLoweringOptions::default())
        .expect("trapping scalar gelu MIR lowering succeeds");
    validate_program(trapping_lowered.validated.program(), trapping_lowered.validated.validation())
        .expect("trapping scalar gelu MIR must validate");
    let trapping_dump = dump_program(trapping_lowered.validated.program());
    assert!(
        trapping_dump.matches("runtime convert runtime ty#").count() >= 2,
        "{trapping_dump}"
    );

    let saturating_unit = analyze(
        r"
functio sat_act(saturatus<f32> x) → saturatus<f32> {
    redde x.silu()
}
",
    );
    let saturating_lowered = lower_analyzed_unit(saturating_unit.application_view(), MirLoweringOptions::default())
        .expect("saturating scalar silu MIR lowering succeeds");
    validate_program(
        saturating_lowered.validated.program(),
        saturating_lowered.validated.validation(),
    )
    .expect("saturating scalar silu MIR must validate");
    let saturating_dump = dump_program(saturating_lowered.validated.program());
    assert_eq!(
        saturating_dump
            .matches("runtime convert runtime ty#")
            .count(),
        0,
        "saturating f32 composes per-step without binary64 lift:\n{saturating_dump}"
    );
}

#[test]
fn lowers_tensor_silu_to_gi3_composed_elementwise_ops() {
    let source = r"
@ nucleum
functio silu(tf32[4] input) → tf32[4] {
    redde input.silu()
}
";
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    validate_program(lowered.validated.program(), lowered.validated.validation())
        .expect("the composed SiLU MIR must validate");
    let dump = dump_program(lowered.validated.program());
    assert!(dump.contains("runtime collection tensor_neg"), "missing negation: {dump}");
    assert!(dump.contains("exp "), "missing tensor Exp unary: {dump}");
    assert!(
        dump.contains("runtime collection tensor_add"),
        "missing denominator add: {dump}"
    );
    assert!(dump.contains("runtime collection tensor_div"), "missing SiLU division: {dump}");
    assert!(
        !dump.contains("runtime convert runtime ty#"),
        "kernel SiLU must retain per-operation f32 width: {dump}"
    );
    assert!(!dump.contains("method call before runtime/provider MIR lowering"), "{dump}");
    assert!(!dump.contains("tensor_silu"), "SiLU must not grow a dedicated MIR op: {dump}");
}

#[test]
fn indexed_tensor_view_kernel_lowers_device_brackets_to_projections() {
    let dump = dump_source(
        r"
@ nucleum
functio copy(tf32[4] input, varia tf32[4] output, u32 id) → vacuum {
    output[id] ← input[id]
}
",
    );

    assert!(dump.contains("_1[_2] = _0[_2]"));
    assert!(!dump.contains("runtime collection tensor_get"));
    assert!(!dump.contains("runtime collection tensor_set"));
}

#[test]
fn lowers_optional_chain_non_null_and_coalesce() {
    let chain_dump = dump_source(
        r"
genus Persona { varia textus nomen }
functio maybe(Persona ∪ nihil p) → textus ∪ nihil {
    redde p?nomen
}
",
    );
    // The receiver is captured into a temp before the guard.
    assert!(chain_dump.contains("option chain(%0, .sym#"), "{chain_dump}");

    let non_null_dump = dump_source(
        r"
genus Persona { varia textus nomen }
functio certum(Persona ∪ nihil p) → textus {
    redde p!nomen
}
",
    );
    assert!(non_null_dump.contains("option unwrap_assert(_0)"));
    assert!(non_null_dump.contains("return %0.sym#"));

    let coalesce_dump = dump_source(r#"functio maybe(textus ∪ nihil name) → textus { redde name vel "ignotus" }"#);
    assert!(coalesce_dump.contains("option coalesce(_0, const string sym#"));
}

#[test]
fn lowers_non_null_method_call_with_store_back_only_for_receiver_writes() {
    // audit1-a2: `xs!.appende(1)` writes the unwrapped payload temp, so the
    // storage is re-wrapped from it; the read `xs!.longitudo()` is not.
    let write_dump = dump_source(
        r"
functio f() → vacuum {
    varia lista<signatus> ∪ nihil xs ← [1]
    xs!appende(1)
}
",
    );
    assert!(write_dump.contains("option unwrap_assert("), "{write_dump}");
    assert!(write_dump.contains("option some("), "{write_dump}");
    assert!(!write_dump.contains("method call before runtime/provider MIR lowering"));

    let read_dump = dump_source(
        r"
functio f(lista<signatus> ∪ nihil xs) → signatus {
    redde xs!longitudo()
}
",
    );
    assert!(read_dump.contains("option unwrap_assert(_0)"), "{read_dump}");
    assert!(!read_dump.contains("option some("), "{read_dump}");
}

#[test]
fn lowers_enum_variant_construction() {
    let dump = dump_source(
        r#"
discretio Eventus { Bonum { textus nuntius } }
functio crea() → Eventus {
    redde finge Bonum { nuntius = "ok" } ∷ Eventus
}
"#,
    );

    assert!(dump.contains("construct variant def#"));
    assert!(dump.contains("{sym#"));
    assert!(dump.contains("const string sym#"));
}

#[test]
fn lowers_unit_enum_variant_path_values() {
    let source = r"
ordo Color { rubrum, viridis }
functio elige_color() → Color {
    redde Color.rubrum
}
";
    let dump = dump_source(source);

    assert!(dump.contains("construct variant def#"));
    assert!(dump.contains("return %"));
    assert!(!dump.contains("path that does not resolve to a local value"));

    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("MIR lowering succeeds");
    let (enum_def, variants) = lowered
        .validated
        .validation()
        .enum_variants
        .iter()
        .next()
        .expect("unit enum metadata");
    assert_eq!(variants.len(), 2);
    for variant in variants {
        assert_eq!(lowered.validated.validation().variant_parents.get(variant), Some(enum_def));
        assert!(
            lowered
                .validated
                .validation()
                .variant_fields
                .get(variant)
                .is_some_and(std::collections::HashMap::is_empty)
        );
    }
}

#[test]
fn mut_nominal_struct_with_tagged_union_field_gets_recursive_zero_init() {
    // M-007 no-initializer `varia` of a nominal struct whose fields include a
    // tagged union without a `nihil` member (mirrors `varia parametrum.Parametrum
    // p2` in gradus/src/optimize.fab:390). The decl-site zero must recurse:
    // struct → f32 zero temp + enum zero (first variant) instead of falling
    // through to the `_ =>` unsupported arm.
    let dump = dump_source(
        r"
discretio Statio { Trainabilis, Gelida }
genus Parametrum {
    varia signatus versio
    varia f32 lentus
    varia Statio statio
}
functio f() → signatus {
    varia Parametrum p2
    redde 1
}
",
    );

    assert!(
        dump.contains("construct struct def#"),
        "struct zero must construct a struct aggregate"
    );
    assert!(
        dump.contains("construct variant def#"),
        "statio field zero must construct the first variant"
    );
    assert!(dump.contains("const signed 0"), "signatus field zero");
    assert!(dump.contains("const float 0.0"), "f32 field zero through the sized typed temp");
    assert!(!dump.contains("type zero-init before MIR lowering completed"));
}

#[test]
fn lowers_sized_numeric_mut_zero_init_through_typed_temp() {
    // LIB-MIR fire-22 F2 regression: lock the SizedNumeric zero-init arms in
    // type_zero_operand (radix 43c0102ba). `varia` of a sized number/float
    // (e.g. f32, number<u8>) must wrap its zero in a typed temp carrying the
    // sized type via assign_temp — a bare constant carries the primitive
    // number/float type, which the validator rejects against a sized
    // destination. Without the arms the decl falls to the unsupported
    // "type zero-init before MIR lowering completed" diagnostic.
    let dump = dump_source(
        r"
functio f() → signatus {
    varia f32 x
    varia u8 y
    redde 1
}
",
    );

    assert!(
        dump.contains("%0 = const float 0.0"),
        "f32 zero must go through the sized typed temp: {dump}"
    );
    assert!(
        dump.contains("%1 = const signed 0"),
        "u8 zero must go through the sized typed temp: {dump}"
    );
    assert!(!dump.contains("type zero-init before MIR lowering completed"), "{dump}");
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
}

#[test]
fn lowers_policy_float_mut_zero_init_through_typed_temp() {
    // N7E-3 (D2): a policy-float cell zero-inits like the bare float of its
    // width: a typed temp carrying the cell type, never the unsupported
    // "type zero-init before MIR lowering completed" diagnostic.
    let dump = dump_source(
        r"
functio f() → signatus {
    varia exactus<f32> x
    varia saturatus<f64> y
    redde 1
}
",
    );

    assert!(
        dump.matches("const float 0.0").count() >= 2,
        "each cell zero must go through a typed temp: {dump}"
    );
    assert!(!dump.contains("type zero-init before MIR lowering completed"), "{dump}");
    assert!(dump.contains("return"), "lowering must reach return: {dump}");
}

#[test]
fn refuses_ranged_float_mut_zero_init() {
    let unit = analyze(
        r"
functio f() → signatus {
    varia exactus<f64, 1.0…2.0> x
    redde 1
}
",
    );
    let Err(errors) = dump_analyzed_unit(unit.application_view()) else {
        panic!("uninitialized ranged float must not silently zero-init 0.0");
    };
    assert!(
        errors.iter().any(|error| {
            error.issue == "unsupported_mir_lowering_type_zero_init_before_mir_lowering_completed_not_yet"
        }),
        "expected zero-init refusal for ranged float, got: {errors:?}"
    );
}

#[test]
fn lowers_enum_switch_statement_continues_after_match() {
    let dump = dump_source(
        r#"
ordo Color { rubrum, viridis }
incipit {
    sit _ color ← Color.rubrum
    elige color {
        casu Color.rubrum { nota "rubrum" }
        casu Color.viridis { nota "viridis" }
    }
    nota "finis"
}
"#,
    );

    assert_eq!(
        dump.matches("runtime diagnostic nota(const string sym#")
            .count(),
        3
    );
    assert!(dump.contains("unreachable"));
    assert!(
        dump.contains("return"),
        "statement after exhaustive unit-variant elige must remain reachable: {dump}"
    );
}

#[test]
fn lowers_all_returning_variant_match_without_fallthrough_return() {
    let dump = dump_source(
        r#"
discretio Condicio { Agens, Iners }
functio nomina(Condicio s) → textus {
    discerne s {
        casu Agens { redde "agens" }
        casu Iners { redde "iners" }
    }
}
"#,
    );

    assert!(dump.contains("return %"));
    assert!(
        !dump.contains("return\n"),
        "all-returning variant discerne must not synthesize a no-value return: {dump}"
    );
}

#[test]
fn lowers_all_returning_boolean_match_without_fallthrough_return() {
    let dump = dump_source(
        r#"
functio signum(bivalens b) → signatus {
    discerne b {
        casu verum { redde 1 }
        casu falsum { redde 0 }
    }
}
"#,
    );

    assert!(dump.contains("return %") || dump.contains("return 1"));
    assert!(
        !dump.contains("return\n"),
        "all-returning bivalens discerne must not synthesize a no-value return: {dump}"
    );
}

#[test]
fn lowers_all_returning_type_test_match_without_fallthrough_return() {
    let dump = dump_source(
        r#"
functio mensura(signatus ∪ textus u) → signatus {
    discerne u {
        casu signatus sit n { redde n }
        casu textus sit s { redde 0 }
    }
}
"#,
    );

    assert!(
        !dump.contains("return\n"),
        "all-returning type-test discerne must not synthesize a no-value return: {dump}"
    );
}

#[test]
fn lowers_scalar_rename_as_target_typed_passthrough() {
    let dump = dump_source(
        r"
functio absent() → textus ∪ nihil {
    redde nulla ∷ textus ∪ nihil
}
",
    );

    assert!(dump.contains("const nil: ty#"));
    assert!(dump.contains("return %"));
    assert!(!dump.contains("verte cast before aggregate MIR lowering"));
}

#[test]
fn lowers_membership_to_collection_contains() {
    let dump = dump_source(
        r#"
functio validum(textus status) → bivalens {
    redde status ∈ ["pending", "active"]
}
"#,
    );

    assert!(dump.contains("runtime collection contains"));
    assert!(!dump.contains("binary operator without a MIR primitive"));
}

// WHY: rejects_unsupported_map_spread_shape was removed in literal-family
// validation step 6. It tested MIR rejection of `sparge` on anonymous objects, a retired
// feature. JSON value literals reject `sparge` at parse time, so the MIR-level
// rejection no longer has a producer.

#[test]
fn lowers_diagnostic_verbs_to_runtime_intrinsics() {
    let dump = dump_source(
        r#"
functio log(textus name) → vacuum {
    nota "salve"
    vide name
    mone "cave"
}
"#,
    );

    assert!(dump.contains("runtime diagnostic nota(const string sym#"));
    assert!(dump.contains("runtime diagnostic vide(_0)"));
    assert!(dump.contains("runtime diagnostic mone(const string sym#"));
}

#[test]
fn lowers_multi_arg_diagnostics_to_unary_runtime_calls() {
    let dump = dump_source(
        r#"
functio log(textus name, signatus age) → vacuum {
    nota "Name:", name, "Age:", age
}
"#,
    );

    assert_eq!(dump.matches("runtime diagnostic nota(").count(), 1, "{dump}");
    assert!(dump.contains("runtime convert runtime ty#"), "{dump}");
    assert!(!dump.contains(", _0,"));
}

#[test]
fn lowers_assert_to_assert_runtime_intrinsics() {
    let dump = dump_source(
        r#"
functio check(textus name, signatus count) → vacuum {
    adfirma count ≻ 0
    adfirma name ≢ "" mori "name must not be empty"
}
"#,
    );

    assert!(dump.contains("runtime assert(%0) -> ty#"));
    assert!(dump.contains("runtime assert(%1, const string sym#"));
    assert!(!dump.contains("adfirma before assert intrinsic MIR lowering"));
}

#[test]
fn lowers_ascii_format_hole_with_materialized_conversion_target() {
    let dump = dump_source(
        r#"+++
locale = "en"
+++
main {
    let _ inferred_hex ← 255 ↦ ascii<size _> via hex
    let _ inferred_bin ← 255 ↦ ascii<size _> via bin
    let _ inferred_oct ← 255 ↦ ascii<size _> via oct
}
"#,
    );
    assert_eq!(
        count_occurrences(&dump, "runtime convert runtime"),
        3,
        "each inferred ascii format pack must lower to one conversion:\n{dump}"
    );
}

#[test]
fn lowers_format_conversion_collection_and_provider_runtime_intrinsics() {
    let format_dump = dump_source(r#"functio greet(textus name) → textus { redde "Salve, §!"(name) }"#);
    assert!(format_dump.contains("runtime format_string template sym#"));
    assert!(!format_dump.contains("format!"));

    let conversion_dump = dump_source(r"functio parse(textus raw) → i32 { redde raw ↦ i32 via hex ⊥ 0 ∷ i32 }");
    assert!(conversion_dump.contains("runtime convert runtime ty#"));
    assert!(conversion_dump.contains(" -> ty#"));
    assert!(conversion_dump.contains("hints [sym#"));
    assert!(conversion_dump.contains("recovery"));

    let collection_dump = dump_source(r"functio count(lista<signatus> xs) → signatus { redde xs.longitudo() }");
    assert!(collection_dump.contains("runtime collection length(_0)"));
    assert!(!collection_dump.contains(".len"));

    let provider_dump = dump_source(
        r#"
importa ex "norma:consolum" consolum
functio read() → ignotum {
    redde consolum.lege()
}
"#,
    );
    assert!(provider_dump.contains("runtime provider sym#"));
    assert!(provider_dump.contains("::sym#"));
}

#[test]
fn lowers_expression_call_to_channel_runtime_intrinsics() {
    let dump = dump_source(
        r#"
incipit {
    sit textus t ← ad 'runtime:echo' ("salve") ↦ textus
    adfirma t ≡ "salve"
}
"#,
    );

    assert!(dump.contains("runtime sermo_open(const string sym#"));
    assert!(dump.contains("runtime convert runtime ty#"));
    assert!(dump.contains(" -> ty#"));
    assert!(dump.contains("runtime sermo_set_opener(%0, %1)"));
    assert!(!dump.contains("ad expression before stream conversation MIR lowering"));
}

#[test]
fn lowers_numeric_operator_methods_to_binary_mir() {
    let dump = dump_source(
        r"
incipit {
    sit fractus x ← 2.0
    sit fractus chained ← x.addita(1.0).multiplicata(3.0)
    varia fractus acc ← 10.0
    acc.adde(5.0)
    sit signatus mask ← 12
    sit signatus bits ← mask.coniuncta(10)
    nota chained
    nota acc
    nota bits
}
",
    );

    assert!(dump.contains("%0 = _0 + const float 1.0"));
    assert!(dump.contains("%1 = %0 * const float 3.0"));
    assert!(dump.contains("%2 = _2 + const float 5.0"));
    assert!(dump.contains("_2 = %2"));
    assert!(dump.contains("%3 = _3 & const signed 10"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_logical_operators_to_short_circuit_branches() {
    let dump = dump_source(
        r#"
functio side() → bivalens {
    nota "bad"
    redde verum
}

incipit {
    sit _ left_false ← falsum et side()
    sit _ left_true ← verum aut side()
    nota left_false
    nota left_true
}
"#,
    );

    assert!(dump.contains("branch const bool false"));
    assert!(dump.contains("branch const bool true"));
    assert!(!dump.contains("const bool false and"));
    assert!(!dump.contains("const bool true or"));
}

#[test]
fn rejects_unsupported_runtime_method_shapes() {
    // prior work: a method absent from a builtin receiver's registry is
    // refused at the checker as `unknown_method`, so the call never reaches
    // MIR lowering. The fail-closed boundary moved from lowering to analysis.
    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let diagnostics = crate::driver::analyze_source(
        &session,
        "test.fab",
        r"functio malum(lista<signatus> xs) → signatus { redde xs.praepone(1) }",
        AnalyzeRequest::default(),
    )
    .map(|_| ())
    .expect_err("unsupported method remains fail-closed at analysis");

    assert!(
        diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(crate::diagnostics::DiagnosticId::UnknownMethod)),
        "expected the named UnknownMethod error: {diagnostics:?}"
    );
}

#[test]
fn lowers_imported_nominal_method_to_provider_runtime_call() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport, InterfaceStructExport,
        InterfaceTypeSnapshot,
    };
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Sample".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Sample".to_owned(),
            fields: Vec::new(),
            methods: vec![InterfaceMethodExport {
                name: "metire".to_owned(),
                callable: InterfaceCallable {
                    mutates_receiver: Some(false),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
                    err: None,
                    is_async: false,
                    is_generator: false,
                    tensor_edge_policy_requirements: Vec::new(),
                    eligibility: None,
                    device: None,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                },
                visibility: crate::syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }],
            annotation_contract: None,
        }),
    });

    let session = Session::new(la_config().with_target(Target::HirTypeScript));
    let unit = crate::driver::analyze_source(
        &session,
        "test.fab",
        r#"
importa ex "demo:lib" demo
functio legebatur(demo.Sample value) → signatus {
    redde value.metire()
}
"#,
        crate::driver::AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract {
                namespace_exports: std::collections::BTreeMap::new(),
                file_interfaces: std::collections::BTreeMap::from([("demo".to_owned(), interface)]),
                ..ModuleImportContract::default()
            },
        },
    )
    .expect("imported nominal method source analyzes");
    let dump = dump_analyzed_unit(unit.application_view()).expect("imported nominal method lowers");

    assert!(dump.contains("runtime provider"), "expected provider MIR, got:\n{dump}");
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_cross_family_scalar_conversion_to_a_runtime_convert() {
    // Cross-family scalar changes (float -> integer, narrowing) are `↦`
    // conversions; `∷` no longer admits them (SEM016). The MIR has to carry
    // the conversion (`1.9 ↦ numerus via trunc`, `300.0 ↦ i8 via trunc`); a pass-through
    // operand left the runner storing the raw float carrier in a number slot
    //. Same-family provable ascriptions stay pass-through and
    // keep no conversion.
    let dump = dump_source(
        r"
functio ascriptiones() → signatus ⇥ textus {
  sit signatus truncatum ← 1.9 ↦ signatus via trunc
  sit i8 saturatum ← 300.0 ↦ i8 via trunc
  sit i32 idem ← 7 ∷ i32
  redde truncatum
}",
    );

    assert_eq!(dump.matches("runtime convert runtime").count(), 2, "{dump}");
    assert!(!dump.contains("runtime convert cast"), "{dump}");
}

#[test]
// ===========================================================================
// Section I: Collection runtime methods — list, tabula, copia, text, intervallum
// ===========================================================================

fn lowers_collection_runtime_methods_to_intrinsics() {
    let dump = dump_source(
        r"
incipit {
    varia lista<signatus> items ← vacua
    items.appende(1)
    nota items.longitudo()
    nota items.primus()
}
",
    );

    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection first"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
}

#[test]
fn lowers_list_mutatio_methods() {
    let dump = dump_source(
        r"
incipit {
    varia _ res ← [3, 1, 2] ∷ lista<signatus>
    res.appende(4)
    sit _ primusremotus ← res.decapita()
    sit _ ultimusremotus ← res.detrahe()
    res.inverte()
    res.ordina()
    nota res, primusremotus, ultimusremotus
}
",
    );

    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("runtime collection remove_first"));
    assert!(dump.contains("runtime collection reverse_in_place"));
    assert!(dump.contains("runtime collection sort"));
    assert!(dump.contains("_0 = %"));
    assert!(!dump.contains("method call before runtime/provider MIR lowering"));
    assert!(!dump.contains("path that does not resolve to a local value"));
}

#[test]
fn lowers_list_sort_direction_policy_and_forwarded_clones() {
    let en_pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English locale pack");
    let source = r#"
class Item {
    mut signed key
}

fn order_copy<via Dir ∈ [asc, desc]>(list<signed> xs) → list<signed> {
    return xs.sorted<via Dir>()
}

fn order_in_place<via Dir ∈ [asc, desc]>(mut list<signed> xs) {
    xs.sort<via Dir>()
}

main {
    mut list<signed> xs ← [3, 1, 2]
    xs.sort<via desc>()
    let list<signed> ys ← xs.sorted<via desc>()
    mut list<Item> items ← [Item { key = 2 }, Item { key = 1 }]
    items.sort<via desc>(fn (Item item) ∴ item.key)
    let list<signed> fwd_asc ← order_copy<via asc>(xs)
    let list<signed> fwd_desc ← order_copy<via desc>(xs)
    order_in_place<via desc>(mut xs)
    print ys.length(), fwd_asc.length(), fwd_desc.length()
}
"#;
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_resolved_locale_pack(en_pack);
    let session = Session::new(config.clone());
    let mut unit = crate::driver::analyze_source(&session, "sort_policy.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    crate::driver::qualify_for_target(&mut unit, &config, "sort_policy.fab", source)
        .expect("qualification specializes forwarded policy clones");
    let specialized_names: Vec<String> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(func) => Some(unit.interner.resolve(func.name).to_owned()),
            _ => None,
        })
        .collect();
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "order_copy__asc"),
        "ascending specialized clone missing: {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "order_copy__desc"),
        "descending specialized clone missing: {specialized_names:?}"
    );
    assert!(
        specialized_names
            .iter()
            .any(|name| name == "order_in_place__desc"),
        "in-place descending specialized clone missing: {specialized_names:?}"
    );
    let dump = dump_analyzed_unit(unit.application_view()).expect("MIR lowering succeeds");
    assert!(
        dump.contains("runtime collection reverse"),
        "descending sort must bracket with reverse:\n{dump}"
    );
    assert!(
        dump.contains("runtime collection sort_by_keys"),
        "keyed descending sort must use sort_by_keys:\n{dump}"
    );
}
