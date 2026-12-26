use super::*;
use crate::TsCodegen;
use radix_hir::{
    DefId, HirCallArg, HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirLiteral,
    HirModule, HirTypeAlias,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;
use radix_types::{AppliedArg, IndexExpr};

#[test]
fn inferred_widths_past_the_safe_integers_use_the_split_carrier() {
    for width in [
        NumericWidth::I64,
        NumericWidth::U64,
        NumericWidth::SignedBits(63),
        NumericWidth::UnsignedBits(128),
        NumericWidth::SignedBits(256),
    ] {
        assert!(is_bigint_word(width), "{width:?}");
        assert!(is_dynamic_integer_type(&Type::SizedNumeric(
            Primitive::Int,
            width
        )));
    }
    for width in [
        NumericWidth::I32,
        NumericWidth::U32,
        NumericWidth::UnsignedBits(53),
        NumericWidth::Inf,
        NumericWidth::D64,
    ] {
        assert!(!is_bigint_word(width), "{width:?}");
    }
}

#[test]
fn bounded_list_append_is_refused() {
    let mut interner = Interner::new();
    let appende = interner.intern("appende");
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let capacity = types.intern_index(IndexExpr::Literal(4));
    let bounded = types.bounded_array(number, capacity);
    let codegen = TsCodegen::new(&hir, &types, &interner);
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(bounded),
        span: Span::new(0, 1),
    };
    let call = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver),
            appende,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: HirExpression {
                    id: HirId(3),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                    ty: Some(number),
                    span: Span::new(0, 1),
                },
                span: Span::new(0, 1),
            }],
            None,
        ),
        ty: Some(bounded),
        span: Span::new(0, 1),
    };
    let mut writer = radix_codegen_shared::CodeWriter::new();

    let error = crate::expr::generate_expr(&codegen, &call, &mut writer)
        .expect_err("bounded list append must be refused");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "ts_bounded_buffer_unsupported_not_yet"),
        "bounded list append must reach the named TS decline: {error:?}"
    );
}

// Type::Error must render as a distinct non-language marker, never as
// "unknown" (the Primitive::Ignotum spelling in TS).
#[test]
fn error_never_renders_as_unknown() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let error_ty = types.intern(Type::Error);
    let ignotum_ty = types.primitive(Primitive::Unknown);

    let codegen = TsCodegen::new(&hir, &types, &interner);
    let error_str = type_to_ts(&codegen, error_ty).unwrap();
    let ignotum_str = type_to_ts(&codegen, ignotum_ty).unwrap();

    assert_ne!(
        error_str, ignotum_str,
        "Type::Error and Primitive::Ignotum must render differently in TS"
    );
    assert!(
        error_str.contains("error"),
        "Type::Error must contain 'error', got \"{error_str}\""
    );
}

#[test]
fn unresolved_nominal_type_falls_back_to_any_in_type_position() {
    let interner = Interner::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut types = TypeTable::new();
    let unresolved = types.intern(Type::Struct(DefId(42)));
    let codegen = TsCodegen::new(&hir, &types, &interner);

    assert_eq!(
        type_to_ts(&codegen, unresolved).unwrap(),
        "any",
        "unresolved_def must not leak into generated type positions"
    );
}

// ── S0-G5 applied-size carrier ────────────────────────────────────────────
//
// Applied size arguments in TS-bound identities render a checked carrier
// (the recorded S0-G5 decision): tuple identities for concrete sizes on a
// locally-declared nominal, the bare nominal reference for parametric
// positions and imported shapes (size stays a compile-time fact at the
// semantic boundary), and the structured fail-close for genuinely
// unsupported bases.

#[test]
fn applied_size_on_non_struct_base_still_fail_closes() {
    let mut interner = Interner::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let gmt = interner.intern("gmt");
    let cista = interner.intern("Cista");
    let mut types = TypeTable::new();
    let four = types.intern_index(IndexExpr::Literal(4));
    let cista_base = types.intern(Type::Enum(DefId(7)));
    let applied = types.intern(Type::Applied(cista_base, vec![AppliedArg::Size(four)]));
    let mut codegen = TsCodegen::new(&hir, &types, &interner);
    codegen.register_external_def(DefId(7), cista, gmt);
    let err = type_to_ts(&codegen, applied).unwrap_err();
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg
                .value
                .contains("size_generic_argument_unsupported_not_yet")),
        "a size argument on a non-nominal base must keep the structured fail-close"
    );
}

#[test]
fn symbolic_integer_types_are_refused_in_ts_codegen_and_type_speller() {
    use radix_codegen_shared::Codegen;

    for (is_signed, expected_type) in [(true, "signed[W]"), (false, "unsigned[W]")] {
        let mut interner = Interner::new();
        let w_sym = interner.intern("W");
        let mut types = TypeTable::new();
        let w = types.intern_index(IndexExpr::Param(w_sym));
        let sym_ty = if is_signed {
            types.symbolic_signed(w)
        } else {
            types.symbolic_unsigned(w)
        };
        let empty = HirModule {
            items: Vec::new(),
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let codegen = TsCodegen::new(&empty, &types, &interner);

        let speller_err = type_to_ts(&codegen, sym_ty)
            .expect_err("symbolic parameterized integer must be refused by type_to_ts");
        assert!(
            speller_err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "param_int_width_target_unsupported_not_yet"),
            "expected param_int_width_target_unsupported_not_yet, got: {speller_err:?}"
        );
        assert!(
            speller_err
                .args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == expected_type),
            "expected type arg {expected_type}, got: {speller_err:?}"
        );

        // An interned but unmentioned symbolic integer must not block generation.
        assert!(
            codegen.generate(&empty, &types, &interner).is_ok(),
            "an unused symbolic parameterized integer must generate cleanly"
        );

        // The pre-emission gate refuses when the module's own declaration uses it.
        let alias_name = interner.intern("Width");
        let used = HirModule {
            items: vec![HirItem {
                annotations: Vec::new(),
                id: HirId(9001),
                def_id: DefId(9001),
                kind: HirItemKind::TypeAlias(HirTypeAlias {
                    name: alias_name,
                    type_params: Vec::new(),
                    ty: sym_ty,
                }),
                span: Span::default(),
            }],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let Err(gate_err) =
            TsCodegen::new(&used, &types, &interner).generate(&used, &types, &interner)
        else {
            panic!("symbolic parameterized integer must be refused by TS pre-emission gate");
        };
        assert!(
            gate_err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "param_int_width_target_unsupported_not_yet"),
            "expected param_int_width_target_unsupported_not_yet, got: {gate_err:?}"
        );
        assert!(
            gate_err
                .args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == expected_type),
            "expected type arg {expected_type}, got: {gate_err:?}"
        );
    }
}

#[test]
fn non_byte_and_symbolic_bits_are_refused_in_ts_codegen_and_type_speller() {
    use radix_codegen_shared::Codegen;
    use radix_types::BitsWidth;

    let mut interner = Interner::new();
    let w_sym = interner.intern("W");
    let mut types = TypeTable::new();
    let w = types.intern_index(IndexExpr::Param(w_sym));
    let sym_bits = types.symbolic_bits(w);
    let b4 = types.bits(BitsWidth::Width(4));
    let empty = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&empty, &types, &interner);

    for (ty, expected_type) in [(sym_bits, "bits[W]"), (b4, "bits[4]")] {
        let speller_err = type_to_ts(&codegen, ty)
            .expect_err("non-byte/symbolic bits must be refused by type_to_ts");
        assert!(
            speller_err.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "non_byte_bits_target_unsupported_not_yet"),
            "expected non_byte_bits_target_unsupported_not_yet, got: {speller_err:?}"
        );
        assert!(
            speller_err
                .args
                .iter()
                .any(|arg| arg.name == "type" && arg.value == expected_type),
            "expected type arg {expected_type}, got: {speller_err:?}"
        );
    }

    let alias_name = interner.intern("BitsW");
    let used = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(9002),
            def_id: DefId(9002),
            kind: HirItemKind::TypeAlias(HirTypeAlias {
                name: alias_name,
                type_params: Vec::new(),
                ty: sym_bits,
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let Err(gate_err) = TsCodegen::new(&used, &types, &interner).generate(&used, &types, &interner)
    else {
        panic!("symbolic bits must be refused by TS pre-emission gate");
    };
    assert!(
        gate_err
            .args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "non_byte_bits_target_unsupported_not_yet"),
        "expected non_byte_bits_target_unsupported_not_yet, got: {gate_err:?}"
    );
}

#[test]
fn ranged_64bit_integer_types_are_dynamic_integer_types() {
    use radix_types::IntPolicy;

    let mut types = TypeTable::new();
    for policy in [
        IntPolicy::Trapping,
        IntPolicy::Wrapping,
        IntPolicy::Saturating,
    ] {
        for wide in [NumericWidth::I64, NumericWidth::U64] {
            let ty = types.ranged_int(policy, wide, 0, 10);
            assert!(
                is_dynamic_integer_type(types.get(ty)),
                "64-bit ranged {policy:?}<{wide:?}> rides the split number|bigint carrier"
            );
        }
        for narrow in [
            NumericWidth::I8,
            NumericWidth::U8,
            NumericWidth::I16,
            NumericWidth::U16,
            NumericWidth::I32,
            NumericWidth::U32,
        ] {
            let ty = types.ranged_int(policy, narrow, 0, 10);
            assert!(
                !is_dynamic_integer_type(types.get(ty)),
                "narrow ranged {policy:?}<{narrow:?}> rides the number carrier"
            );
        }
    }
}

#[test]
fn signed_and_unsigned_are_dynamic_integer_types() {
    assert!(is_dynamic_integer_type(&Type::Primitive(Primitive::Signed)));
    assert!(is_dynamic_integer_type(&Type::Primitive(
        Primitive::Unsigned
    )));
}
