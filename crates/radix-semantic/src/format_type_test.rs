//! Tests for Faber type formatting and rendering.
//!
//! These tests prove that `format_faber_type` produces correct surface syntax
//! for tensor, indexed, numeric, and collection types.

use super::{format_faber_type, format_faber_type_for_locale};
use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::{
    FuncSig, NumericWidth, ParamType, Primitive, SemanticMutability, Type, TypeTable,
    index::IndexExpr,
};
use radix_lexer::Interner;
use radix_parser::parse;

#[test]
fn format_integer_primitive_uses_current_locale_spelling() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let name = |_| "unused".to_owned();
    assert_eq!(
        format_faber_type(integer, &types, &interner, &name),
        "signatus"
    );
    for (locale, expected) in [("en", "signed"), ("la", "signatus")] {
        let pack = load_pack(locale);
        assert_eq!(
            format_faber_type_for_locale(integer, &types, &interner, Some(&pack), &name),
            expected
        );
    }
}

#[test]
fn format_faber_type_renders_indexed_tensor() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let rank0 = types.rank0_shape();
    let tensor = types.tensor_with_shape(elem, rank0);

    let name = |_| "unused".to_owned();
    let rendered = format_faber_type(tensor, &types, &interner, &name);
    assert_eq!(rendered, "tensor<f32, []>");
}

#[test]
fn format_faber_type_renders_literal_tuple_shape() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Int);
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let d3 = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
    let tensor = types.tensor_with_shape(elem, shape);

    let name = |_| "unused".to_owned();
    let rendered = format_faber_type(tensor, &types, &interner, &name);
    assert_eq!(rendered, "tensor<signatus, [2, 3]>");
}

#[test]
fn format_faber_type_renders_matrix_shape() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let d4 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![d4, d4]));
    let matrix = types.matrix_with_shape(elem, shape);

    let name = |_| "unused".to_owned();
    let rendered = format_faber_type(matrix, &types, &interner, &name);
    assert_eq!(rendered, "matrix<f32, [4, 4]>");
}

#[test]
fn format_faber_type_renders_atomic_element() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let atomic = types.atomic(elem);

    let name = |_| "unused".to_owned();
    let rendered = format_faber_type(atomic, &types, &interner, &name);
    assert_eq!(rendered, "atomic<i32>");
}

#[test]
fn format_faber_type_renders_failable_promise_channels() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let future = types.promissum_failable(number, text);

    let name = |_| "unused".to_owned();
    let rendered = format_faber_type(future, &types, &interner, &name);

    assert_eq!(rendered, "fiet<signatus ⇥ textus>");
}

#[test]
fn format_carrier_types_use_locale_posture_words() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let future = types.promissum(number);
    let failable = types.promissum_failable(number, text);
    let generator = types.cursor(number);
    let name = |_| "unused".to_owned();
    for (locale, expected) in [
        (
            "en",
            [
                "async<signed>",
                "async<signed ⇥ string>",
                "generator<signed>",
            ],
        ),
        (
            "la",
            [
                "fiet<signatus>",
                "fiet<signatus ⇥ textus>",
                "fiunt<signatus>",
            ],
        ),
        (
            "de",
            [
                "asynchron<vorzeichenbehaftet>",
                "asynchron<vorzeichenbehaftet ⇥ text>",
                "generator<vorzeichenbehaftet>",
            ],
        ),
    ] {
        let pack = load_pack(locale);
        for (ty, expected) in [future, failable, generator].into_iter().zip(expected) {
            let rendered = format_faber_type_for_locale(ty, &types, &interner, Some(&pack), &name);
            assert_eq!(rendered, expected);
            let (function, unit) = match locale {
                "en" => ("fn", "void"),
                "la" => ("functio", "vacuum"),
                "de" => ("funktion", "leere"),
                _ => unreachable!(),
            };
            let source = format!("{function} check({rendered} value) → {unit} {{}}");
            let parsed = parse(radix_lexer::lex_with_locale_pack(&source, &pack));
            assert!(parsed.success(), "{locale}: {source}: {:?}", parsed.errors);
        }
    }
}

#[test]
fn carrier_types_parse_format_parse_in_each_reader() {
    for (locale, function, ret, spellings) in [
        (
            "en",
            "fn",
            "return",
            [
                "async<signed>",
                "async<signed ⇥ string>",
                "generator<signed>",
            ],
        ),
        (
            "la",
            "functio",
            "redde",
            [
                "fiet<signatus>",
                "fiet<signatus ⇥ textus>",
                "fiunt<signatus>",
            ],
        ),
        (
            "de",
            "funktion",
            "rückgabe",
            [
                "asynchron<vorzeichenbehaftet>",
                "asynchron<vorzeichenbehaftet ⇥ text>",
                "generator<vorzeichenbehaftet>",
            ],
        ),
    ] {
        let pack = load_pack(locale);
        for spelling in spellings {
            let source =
                format!("{function} check({spelling} value) → {spelling} {{ {ret} value }}");
            let analyze = |source: &str| {
                crate::test_support::analyze_source_with_config(
                    source,
                    crate::PassConfig {
                        locale_pack: Some(pack.clone()),
                        ..crate::PassConfig::base()
                    },
                )
            };
            let first = analyze(&source);
            assert!(
                first.success(),
                "{locale}: {source}: {:?}",
                first.diagnostics
            );
            let param_type = |result: &crate::test_support::AnalyzedFixture| {
                result
                    .hir
                    .as_ref()
                    .unwrap()
                    .items
                    .iter()
                    .find_map(|item| {
                        if let radix_hir::HirItemKind::Function(func) = &item.kind {
                            (result.interner.resolve(func.name) == "check")
                                .then(|| func.params[0].ty)
                        } else {
                            None
                        }
                    })
                    .expect("function parameter")
            };
            let rendered = format_faber_type_for_locale(
                param_type(&first),
                &first.types,
                &first.interner,
                Some(&pack),
                &|_| "unused".to_owned(),
            );
            assert_eq!(rendered, spelling);
            let second = analyze(&format!(
                "{function} check({rendered} value) → {rendered} {{ {ret} value }}"
            ));
            assert!(
                second.success(),
                "{locale}: {rendered}: {:?}",
                second.diagnostics
            );
            let rendered_again = format_faber_type_for_locale(
                param_type(&second),
                &second.types,
                &second.interner,
                Some(&pack),
                &|_| "unused".to_owned(),
            );
            assert_eq!(rendered_again, spelling);
        }
    }
}

#[test]
fn format_faber_type_renders_latin_record_surface_with_sorted_fields() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let w = interner.intern("w");
    let g = interner.intern("g");
    let float_f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let number = types.primitive(Primitive::Int);
    // Insertion order is w then g; canonical render is sorted by label.
    let record = types.record([(w, number), (g, float_f32)]);

    let name = |_| "unused".to_owned();
    let rendered = format_faber_type(record, &types, &interner, &name);
    assert_eq!(rendered, "ratio<g: f32, w: signatus>");
}

#[test]
fn format_faber_type_latin_record_surface_round_trips_through_parser() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let w = interner.intern("w");
    let g = interner.intern("g");
    let float_f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let number = types.primitive(Primitive::Int);
    let record = types.record([(w, number), (g, float_f32)]);

    let name = |_| "unused".to_owned();
    let rendered = format_faber_type(record, &types, &interner, &name);
    assert_eq!(rendered, "ratio<g: f32, w: signatus>");
    let source = format!("functio f({rendered} value) → vacuum {{}}");
    let parsed = parse(crate::test_support::lex_latin(&source));
    assert!(
        parsed.success(),
        "ratio diagnostic form must re-parse, got {rendered:?}: {:?}",
        parsed.errors
    );
}

/// N7E-1: the policy-float cell prints with the Latin policy word and its
/// float width marker.
#[test]
fn policy_float_cells_format_with_policy_word_and_width() {
    use radix_types::{FloatPolicy, Type};

    let interner = Interner::new();
    let mut types = TypeTable::new();
    let trapping = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let saturating = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F16,
    ));

    let name = |_| "unused".to_owned();
    assert_eq!(
        format_faber_type(trapping, &types, &interner, &name),
        "exactus<f32>"
    );
    assert_eq!(
        format_faber_type(saturating, &types, &interner, &name),
        "saturatus<f16>"
    );
}

/// prior work-2.2: an interval's compile-time step prints after the bound.
#[test]
fn format_faber_type_renders_interval_step_suffix() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let stepped = types.intervallum_with_step(number, lit2);
    let plain = types.intervallum(number);

    let name = |_| "unused".to_owned();
    assert_eq!(
        format_faber_type(stepped, &types, &interner, &name),
        "intervallum<signatus, 2>"
    );
    assert_eq!(
        format_faber_type(plain, &types, &interner, &name),
        "intervallum<signatus>"
    );
}

/// prior work-2.2: only a literal step other than 1 prints; step 1 and
/// symbolic steps keep the bare `intervallum<T>` spelling byte for byte.
#[test]
fn format_faber_type_renders_interval_step_one_stays_bare() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let lit1 = types.intern_index(IndexExpr::Literal(1));
    let canonical = types.intervallum_with_step(number, lit1);
    let plain = types.intervallum(number);
    // `intervallum_with_step` canonicalizes `Literal(1)`, so intern the raw
    // step directly to prove the formatter itself keeps step 1 bare.
    let raw_lit1 = types.intern(Type::Range(number, lit1));
    let affine = types.intern_index(IndexExpr::Affine {
        base: lit1,
        offset: 0,
    });
    let symbolic = types.intern(Type::Range(number, affine));

    let name = |_| "unused".to_owned();
    let canonical = format_faber_type(canonical, &types, &interner, &name);
    assert_eq!(
        canonical,
        format_faber_type(plain, &types, &interner, &name)
    );
    assert_eq!(canonical, "intervallum<signatus>");
    assert_eq!(
        format_faber_type(raw_lit1, &types, &interner, &name),
        "intervallum<signatus>"
    );
    assert_eq!(
        format_faber_type(symbolic, &types, &interner, &name),
        "intervallum<signatus>"
    );
}

#[test]
fn format_faber_type_spells_a_bounded_capacity_after_size() {
    // Bounded capacities carry the `size` marker even when the capacity is an inference hole.
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let four = types.intern_index(IndexExpr::Literal(4));
    let one = types.intern_index(IndexExpr::Literal(1));
    let number = types.primitive(Primitive::Int);
    let name = |_| "unused".to_owned();

    let queue = types.bounded_queue(number, four);
    let stack = types.bounded_stack(number, four);
    let text = types.bounded_textus(four);
    let ascii = types.bounded_ascii(one);
    let hole_var = types.fresh_index_infer_var();
    let hole = types.intern_index(IndexExpr::Infer(hole_var));
    let inferred_list = types.bounded_array(number, hole);
    let inferred_vector = types.intern(Type::Vector(number, hole));
    assert_eq!(
        format_faber_type(queue, &types, &interner, &name),
        "queue<signatus, size 4>"
    );
    assert_eq!(
        format_faber_type(stack, &types, &interner, &name),
        "stack<signatus, size 4>"
    );
    assert_eq!(
        format_faber_type(text, &types, &interner, &name),
        "textus<size 4>"
    );
    assert_eq!(
        format_faber_type(ascii, &types, &interner, &name),
        "ascii<size 1>"
    );
    assert_eq!(
        format_faber_type(inferred_list, &types, &interner, &name),
        "lista<signatus, size _>"
    );
    assert_eq!(
        format_faber_type(inferred_vector, &types, &interner, &name),
        "vector<signatus, size _>"
    );
}

/// The spaced-glyph ruling: a list length range in a diagnostic prints the
/// glyph space-padded, and an open high end prints `∞`.
#[test]
fn format_faber_type_pads_the_list_length_range_glyph() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let ranged = types.ranged_array(number, 1, Some(8));
    let open = types.ranged_array(number, 2, None);

    let name = |_| "unused".to_owned();
    assert_eq!(
        format_faber_type(ranged, &types, &interner, &name),
        "lista<signatus, 1 … 8>"
    );
    assert_eq!(
        format_faber_type(open, &types, &interner, &name),
        "lista<signatus, 2 … ∞>"
    );
}

/// The spaced-glyph ruling: a ranged store policy cell in a diagnostic prints
/// the glyph space-padded around the inclusive ends it stores. The wrapping
/// cell spells the `modulus` word, the trapping cell the `exactus` word.
#[test]
fn format_faber_type_pads_the_ranged_policy_glyph() {
    use radix_types::IntPolicy;

    let interner = Interner::new();
    let mut types = TypeTable::new();
    let wrapping = types.ranged_int(IntPolicy::Wrapping, NumericWidth::U32, 0, 5);
    let trapping = types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, -2, 2);

    let name = |_| "unused".to_owned();
    assert_eq!(
        format_faber_type(wrapping, &types, &interner, &name),
        "modulus<u32, 0 … 5>"
    );
    assert_eq!(
        format_faber_type(trapping, &types, &interner, &name),
        "exactus<i32, -2 … 2>"
    );
}

fn load_pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path(locale))
        .unwrap_or_else(|err| panic!("failed to load {locale} pack: {err}"))
}

#[test]
fn format_faber_type_for_locale_projects_en_and_la_surfaces() {
    use radix_types::{FloatPolicy, InstansPrecision, IntPolicy};

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let n64 = types.intern_index(IndexExpr::Literal(64));
    let n_sym = interner.intern("N");
    let n_param = types.intern_index(IndexExpr::Param(n_sym));
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let float_ty = types.primitive(Primitive::Float);
    let list_int = types.array(int_ty);
    let bounded_str = types.bounded_textus(n64);
    let map_str_int = types.map(str_ty, int_ty);
    let set_str = types.set(str_ty);
    let opt_int = types.option(int_ty);
    let words_n_width = types.intern_index(IndexExpr::Scale {
        base: n_param,
        factor: 32,
    });
    let words_n = types.symbolic_bits(words_n_width);
    let pages_n = types.pages(n_param);
    let instant_ms = types.sized_instans(InstansPrecision::Millis);
    let trap_f32 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let wrap_range = types.ranged_int(IntPolicy::Wrapping, NumericWidth::U32, 0, 5);
    let tuple_ty = types.tuple(vec![int_ty, str_ty]);
    let field_a = interner.intern("a");
    let field_b = interner.intern("b");
    let record_ty = types.record([(field_a, int_ty), (field_b, bool_ty)]);
    let ref_int = types.reference(SemanticMutability::Immutable, int_ty);
    let mut_str = types.reference(SemanticMutability::Mutable, str_ty);
    let func_ty = types.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: int_ty,
            mode: crate::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: bool_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: true,
        is_pure: true,
        is_readonly: false,
        is_static: false,
    }));

    let en = load_pack("en");
    let la = load_pack("la");
    let name = |_| "unused".to_owned();
    let fmt = |ty, pack: &LocalePack| {
        format_faber_type_for_locale(ty, &types, &interner, Some(pack), &name)
    };

    assert_eq!(fmt(list_int, &en), "list<signed>");
    assert_eq!(fmt(bounded_str, &en), "string<size 64>");
    assert_eq!(fmt(map_str_int, &en), "map<string, signed>");
    assert_eq!(fmt(set_str, &en), "set<string>");
    assert_eq!(fmt(bool_ty, &en), "bool");
    assert_eq!(fmt(float_ty, &en), "float");
    assert_eq!(fmt(opt_int, &en), "signed ∪ none");
    assert_eq!(fmt(words_n, &en), "words[size N]");
    assert_eq!(fmt(pages_n, &en), "pages[size N]");
    assert_eq!(fmt(instant_ms, &en), "instant<ms>");
    assert_eq!(fmt(trap_f32, &en), "trapping<f32>");
    assert_eq!(fmt(wrap_range, &en), "wrapping<u32, 0 … 5>");
    assert_eq!(fmt(tuple_ty, &en), "tuple<signed, string>");
    assert_eq!(fmt(record_ty, &en), "record<a: signed, b: bool>");
    assert_eq!(fmt(ref_int, &en), "ref signed");
    assert_eq!(fmt(mut_str, &en), "mut string");
    assert_eq!(fmt(func_ty, &en), "(signed) capture pure → bool");

    assert_eq!(fmt(list_int, &la), "lista<signatus>");
    assert_eq!(fmt(bounded_str, &la), "textus<magnitudo 64>");
    assert_eq!(fmt(map_str_int, &la), "tabula<textus, signatus>");
    assert_eq!(fmt(set_str, &la), "copia<textus>");
    assert_eq!(fmt(bool_ty, &la), "bivalens");
    assert_eq!(fmt(float_ty, &la), "fractus");
    assert_eq!(fmt(opt_int, &la), "signatus ∪ nihil");
    assert_eq!(fmt(words_n, &la), "verba[magnitudo N]");
    assert_eq!(fmt(pages_n, &la), "paginae[magnitudo N]");
    assert_eq!(fmt(instant_ms, &la), "instans<ms>");
    assert_eq!(fmt(trap_f32, &la), "exactus<f32>");
    assert_eq!(fmt(wrap_range, &la), "modulus<u32, 0 … 5>");
    assert_eq!(fmt(tuple_ty, &la), "iuncta<signatus, textus>");
    assert_eq!(fmt(record_ty, &la), "ratio<a: signatus, b: bivalens>");
    assert_eq!(fmt(ref_int, &la), "de signatus");
    assert_eq!(fmt(mut_str, &la), "varia textus");
    assert_eq!(fmt(func_ty, &la), "(signatus) captura purus → bivalens");
}

#[test]
fn format_faber_type_for_locale_avoids_latin_leaks_in_non_latin_packs() {
    use radix_types::InstansPrecision;

    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let n64 = types.intern_index(IndexExpr::Literal(64));
    let n_sym = interner.intern("N");
    let n_param = types.intern_index(IndexExpr::Param(n_sym));
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let float_ty = types.primitive(Primitive::Float);
    let words_n_idx = types.intern_index(IndexExpr::Scale {
        base: n_param,
        factor: 32,
    });
    let samples = [
        types.array(int_ty),
        types.bounded_textus(n64),
        types.map(str_ty, int_ty),
        types.set(str_ty),
        bool_ty,
        float_ty,
        types.option(int_ty),
        types.symbolic_bits(words_n_idx),
        types.pages(n_param),
        types.sized_instans(InstansPrecision::Millis),
    ];
    let forbidden_latin = [
        "lista", "tabula", "copia", "textus", "signatus", "fractus", "bivalens", "instans",
        "verba", "paginae", "nihil",
    ];
    let name = |_| "unused".to_owned();

    for locale in ["en", "zh-Hans", "ar"] {
        let pack = load_pack(locale);
        for ty in samples {
            let rendered = format_faber_type_for_locale(ty, &types, &interner, Some(&pack), &name);
            for latin in forbidden_latin {
                assert!(
                    !rendered.contains(latin),
                    "locale {locale} leaked Latin '{latin}' in rendered type {rendered:?}"
                );
            }
        }
    }
}

#[test]
fn semantic_type_mismatch_diagnostic_formats_types_in_reader_locale() {
    let en_config = crate::PassConfig {
        locale_pack: Some(load_pack("en")),
        ..crate::PassConfig::base()
    };
    let en_result = crate::test_support::analyze_source_with_config(
        r#"main {
    let list<signed> ∪ none xs ← null
    let list<signed> plain ← xs
}"#,
        en_config,
    );
    let en_error = en_result
        .diagnostics
        .iter()
        .find(|diag| diag.is_error() && diag.args.iter().any(|arg| arg.name == "found"))
        .expect("expected English type mismatch diagnostic");
    let en_found = en_error
        .args
        .iter()
        .find(|arg| arg.name == "found")
        .map(|arg| arg.value.as_str());
    let en_expected = en_error
        .args
        .iter()
        .find(|arg| arg.name == "expected")
        .map(|arg| arg.value.as_str());
    assert_eq!(en_found, Some("list<signed> ∪ none"));
    assert_eq!(en_expected, Some("list<signed>"));

    let la_config = crate::PassConfig {
        locale_pack: Some(load_pack("la")),
        ..crate::PassConfig::base()
    };
    let la_result = crate::test_support::analyze_source_with_config(
        r#"incipit {
    sit lista<signatus> ∪ nihil xs ← nulla
    sit lista<signatus> plain ← xs
}"#,
        la_config,
    );
    let la_error = la_result
        .diagnostics
        .iter()
        .find(|diag| diag.is_error() && diag.args.iter().any(|arg| arg.name == "found"))
        .expect("expected Latin type mismatch diagnostic");
    let la_found = la_error
        .args
        .iter()
        .find(|arg| arg.name == "found")
        .map(|arg| arg.value.as_str());
    let la_expected = la_error
        .args
        .iter()
        .find(|arg| arg.name == "expected")
        .map(|arg| arg.value.as_str());
    assert_eq!(la_found, Some("lista<signatus> ∪ nihil"));
    assert_eq!(la_expected, Some("lista<signatus>"));
}

#[test]
fn format_faber_type_spells_static_callable_modifier_in_order() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let func_ty = types.function(radix_types::FuncSig {
        type_params: Vec::new(),
        params: vec![radix_types::ParamType {
            ty: number,
            mode: radix_types::SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: number,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: true,
        is_pure: true,
        is_readonly: true,
        is_static: true,
    });
    let name = |_| "unused".to_owned();
    let en_pack = load_pack("en");
    let la_pack = load_pack("la");
    assert_eq!(
        format_faber_type_for_locale(func_ty, &types, &interner, Some(&en_pack), &name),
        "(signed) readonly capture pure static → signed"
    );
    assert_eq!(
        format_faber_type_for_locale(func_ty, &types, &interner, Some(&la_pack), &name),
        "(signatus) immutata captura purus generis → signatus"
    );
}

#[test]
fn non_byte_policy_widths_follow_the_reader_locale() {
    use radix_types::IntPolicy;
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let direct = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(7));
    let wrapping = types.intern(Type::ModularWord(NumericWidth::UnsignedBits(4)));
    let ranged = types.ranged_int(IntPolicy::Trapping, NumericWidth::SignedBits(7), -4, 4);
    let name = |_| "unused".to_owned();
    for (locale, unsigned, signed) in [
        ("en", "unsigned[4]", "signed[7]"),
        ("la", "insignatus[4]", "signatus[7]"),
    ] {
        let pack = load_pack(locale);
        let render = |ty| format_faber_type_for_locale(ty, &types, &interner, Some(&pack), &name);
        assert_eq!(render(direct), signed);
        assert!(render(wrapping).contains(unsigned), "{}", render(wrapping));
        assert!(render(ranged).contains(signed), "{}", render(ranged));
    }
}

#[test]
fn rational_identity_type_name() {
    let mut types = TypeTable::new();
    let rational = types.rational();
    let array = types.array(rational);
    let interner = Interner::new();
    let name = |_| "unused".to_owned();
    assert_eq!(
        format_faber_type(rational, &types, &interner, &name),
        "rational"
    );
    assert_eq!(
        format_faber_type(array, &types, &interner, &name),
        "lista<rational>"
    );
}
