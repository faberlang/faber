//! Coverage for top-level statics and their compile-time evaluation
//! (DECISIONS D5.7, D5.8, D5.9, D8.4).
//!
//! Contract:
//! - a `generis` static's initializer is folded to a literal: arithmetic,
//!   comparison, `textus` concatenation, and references to other statics in
//!   dependency order, so every backend sees the constant;
//! - collection literals of constants are accepted and left structural;
//! - a non-constant initializer is SEM060 with a named issue;
//! - a cycle between statics is SEM007 `constant_cycle`;
//! - arithmetic overflow and division by zero are compile errors;
//! - a legacy top-level `fixum`/`varia` is SEM062 `top_level_binding`
//!   (D5.7: the library sweep landed, so the migration warning is now an
//!   error).

use crate::test_support::{
    analyze_source_for_target_la, analyze_source_la, assert_rejects_with_id_la,
};
use radix_hir::{
    HirConst, HirExpression, HirExpressionKind, HirItemKind, HirLiteral, HirStatic, HirUnOp,
};
use radix_target::Target;

/// Analyze `source`, assert success, and return the named static's HIR const.
fn static_const(source: &str, name: &str) -> (HirConst, radix_lexer::Interner) {
    static_const_for_target(source, name, Target::HirRust)
}

/// The named static's HIR const as analyzed for `target`. Float-tree proofs
/// use the neutral target, where the whole-module float fold never runs, so
/// statica alone must produce the value.
fn static_const_for_target(
    source: &str,
    name: &str,
    target: Target,
) -> (HirConst, radix_lexer::Interner) {
    let fixture = analyze_source_for_target_la(source, target);
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("hir");
    let konst = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if fixture.interner.resolve(konst.name) == name => {
                Some(konst.clone())
            }
            _ => None,
        })
        .expect("static item");
    assert!(konst.statica.is_some(), "{name} should be a static");
    (konst, fixture.interner)
}

fn int_value(expr: &HirExpression) -> i128 {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(v)) => i128::from(*v),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(v)) => -i128::from(*v),
            other => panic!("expected negated int literal, got {other:?}"),
        },
        other => panic!("expected folded int literal, got {other:?}"),
    }
}

/// The `f64` a folded float initializer materializes as one literal.
fn float_value(expr: &HirExpression) -> f64 {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Float(v)) => *v,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Float(v)) => -*v,
            other => panic!("expected negated float literal, got {other:?}"),
        },
        other => panic!("expected folded float literal, got {other:?}"),
    }
}

#[test]
fn arithmetic_initializer_folds_to_literal() {
    let (konst, _) = static_const("fixum numerus LIMES = 4 * 1024\n", "LIMES");
    assert_eq!(int_value(&konst.value), 4096);
}

#[test]
fn folding_keeps_the_authored_initializer_for_reemission() {
    let (konst, _) = static_const("fixum numerus LIMES = 4 * 1024\n", "LIMES");
    let Some(HirStatic {
        authored: Some(authored),
        ..
    }) = &konst.statica
    else {
        panic!("folded static keeps its authored initializer");
    };
    assert!(matches!(authored.kind, HirExpressionKind::Binary(..)));
}

#[test]
fn literal_initializer_is_not_rewritten() {
    let (konst, _) = static_const("fixum numerus N = 7\n", "N");
    assert_eq!(int_value(&konst.value), 7);
    assert_eq!(
        konst.statica,
        Some(HirStatic {
            authored: None,
            size_decl: false
        })
    );
}

#[test]
fn negative_results_fold_to_negated_literals() {
    let (konst, _) = static_const("fixum numerus N = 3 - 10\n", "N");
    assert_eq!(int_value(&konst.value), -7);
}

// d11-6 ruling 14 supersedes the earlier truncation pin: `/` floors and `%`
// takes the divisor's sign.
#[test]
fn integer_division_and_remainder_floor() {
    let (div, _) = static_const("fixum numerus D = 7 / 2\n", "D");
    assert_eq!(int_value(&div.value), 3);
    let (neg, _) = static_const("fixum numerus D = (0 - 7) / 2\n", "D");
    assert_eq!(int_value(&neg.value), -4);
    let (rem, _) = static_const("fixum numerus R = (0 - 7) % 3\n", "R");
    assert_eq!(int_value(&rem.value), 2);
    let (rem, _) = static_const("fixum numerus R = 7 % (0 - 2)\n", "R");
    assert_eq!(int_value(&rem.value), -1);
}

#[test]
fn intermediates_are_exact_over_the_64_bit_range() {
    // Ruling 17a: `MAX * 2 + 1` passes through 2^64 - 2, which no `i64` holds.
    let source = "fixum u64 M = 9223372036854775807\nfixum u64 N = M * 2 + 1\n";
    let (konst, _) = static_const(source, "N");
    assert_eq!(int_value(&konst.value), i128::from(u64::MAX));
    let source = "fixum u64 M = 9223372036854775807\nfixum u64 N = M + 1\n";
    let (konst, _) = static_const(source, "N");
    assert_eq!(int_value(&konst.value), 1_i128 << 63);
}

#[test]
fn wide_intermediates_keep_cancellation_and_store_bounds() {
    let source = "fixum u64 M = 9223372036854775807\nfixum u64 N = M * 2 - M\n";
    let (konst, _) = static_const(source, "N");
    assert_eq!(int_value(&konst.value), i128::from(i64::MAX));
    assert_rejects_with_id_la(
        "fixum u64 M = 9223372036854775807\nfixum u64 N = M * 2 + 2\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn shifts_fold_as_pure_math() {
    let (shl, _) = static_const("fixum u64 S = 1 ⇐ 63\n", "S");
    assert_eq!(int_value(&shl.value), 1_i128 << 63);
    let (shr, _) = static_const("fixum numerus S = (0 - 5) ⇒ 1\n", "S");
    assert_eq!(int_value(&shr.value), -3);
    let (big, _) = static_const("fixum numerus S = 5 ⇒ 200\n", "S");
    assert_eq!(int_value(&big.value), 0);
    // 2^64 is a constant in an `=` position: refused at the store.
    assert_rejects_with_id_la(
        "fixum u64 S = 1 ⇐ 64\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn a_zero_operand_shifted_by_a_nonnegative_constant_folds_to_zero() {
    let (zero, _) = static_const("fixum numerus N = 3\nfixum numerus S = 0 ⇐ N\n", "S");
    assert_eq!(int_value(&zero.value), 0);
}

#[test]
fn references_fold_in_dependency_order() {
    // `B` is declared before the static it depends on.
    let source = "fixum numerus B = A * 2 + 1\nfixum numerus A = 4\n";
    let (konst, _) = static_const(source, "B");
    assert_eq!(int_value(&konst.value), 9);
}

#[test]
fn float_arithmetic_folds() {
    let (konst, _) = static_const("fixum fractus F = 1.5 * 2.0\n", "F");
    assert!(
        matches!(konst.value.kind, HirExpressionKind::Literal(HirLiteral::Float(v)) if (v - 3.0).abs() < f64::EPSILON),
        "got {:?}",
        konst.value.kind
    );
}

// F9 ruling 31: a literal-only float initializer is one exact rational,
// rounded once at the slot's width. These run on the neutral target so the
// whole-module float fold never runs first.
#[test]
fn literal_only_float_tree_rounds_once() {
    let (konst, _) = static_const_for_target("fixum fractus F = 0.1 + 0.2\n", "F", Target::HirFhir);
    let value = float_value(&konst.value);
    assert_eq!(value.to_bits(), 0.3_f64.to_bits());
    assert_ne!(value.to_bits(), (0.1_f64 + 0.2_f64).to_bits());
    // The authored tree survives for re-emission.
    assert!(
        matches!(
            konst.statica.as_ref().and_then(|s| s.authored.as_deref()),
            Some(HirExpression {
                kind: HirExpressionKind::Binary(..),
                ..
            })
        ),
        "authored initializer should stay a binary tree"
    );
}

#[test]
fn an_f32_slot_rounds_once_from_the_exact_value() {
    let (konst, _) = static_const_for_target("fixum f32 F = 0.1 + 0.2\n", "F", Target::HirFhir);
    assert_eq!(
        float_value(&konst.value).to_bits(),
        f64::from(0.3_f32).to_bits()
    );
    // Just above an f32 midpoint: rounding once from the exact spelling
    // reaches the upper neighbor; through f64 first it ties to even and
    // lands on 1.0.
    let (konst, _) = static_const_for_target(
        "fixum f32 F = 1.00000005960464477539062501 + 0.0\n",
        "F",
        Target::HirFhir,
    );
    assert_eq!(
        float_value(&konst.value).to_bits(),
        f64::from(1.0_f32 + f32::EPSILON).to_bits()
    );
}

#[test]
fn a_nested_literal_tree_rounds_once() {
    // IEEE rounds 0.1 + 0.2 up before adding 0.4; the exact 7/10 is `0.7`.
    let (konst, _) =
        static_const_for_target("fixum fractus F = 0.1 + 0.2 + 0.4\n", "F", Target::HirFhir);
    assert_eq!(float_value(&konst.value).to_bits(), 0.7_f64.to_bits());
    assert_ne!(
        float_value(&konst.value).to_bits(),
        (0.1_f64 + 0.2_f64 + 0.4_f64).to_bits()
    );
}

#[test]
fn float_constant_references_stay_ieee_per_operation() {
    // A typed operand is not a literal: the operation runs in IEEE, exactly
    // as it would at run time.
    let (konst, _) = static_const_for_target(
        "fixum fractus A = 0.1\nfixum fractus B = A + 0.2\n",
        "B",
        Target::HirFhir,
    );
    assert_eq!(
        float_value(&konst.value).to_bits(),
        (0.1_f64 + 0.2_f64).to_bits()
    );
}

#[test]
fn comparison_folds_to_boolean() {
    let (konst, _) = static_const(
        "fixum numerus A = 3\nfixum bivalens MAGNUS = A ≻ 2\n",
        "MAGNUS",
    );
    assert!(matches!(
        konst.value.kind,
        HirExpressionKind::Literal(HirLiteral::Bool(true))
    ));
}

#[test]
fn text_concatenation_folds() {
    let (konst, interner) = static_const(
        "fixum textus PRAE = \"ab\"\nfixum textus NOMEN = PRAE + \"cd\"\n",
        "NOMEN",
    );
    let HirExpressionKind::Literal(HirLiteral::String(sym)) = konst.value.kind else {
        panic!("expected folded textus literal, got {:?}", konst.value.kind);
    };
    assert_eq!(interner.resolve(sym), "abcd");
}

#[test]
fn collection_literal_of_constants_is_accepted() {
    let (konst, _) = static_const(
        "fixum numerus N = 2\nfixum lista<numerus> XS = [1, N * 3, 4]\n",
        "XS",
    );
    let HirExpressionKind::Array(elements) = &konst.value.kind else {
        panic!("collection stays structural, got {:?}", konst.value.kind);
    };
    let radix_hir::HirArrayElement::Expr(second) = &elements[1] else {
        panic!("expected expression element");
    };
    assert_eq!(int_value(second), 6);
}

#[test]
fn top_level_static_does_not_reject() {
    let fixture = analyze_source_la("fixum numerus N = 4\n");
    assert!(
        fixture.diagnostics.is_empty(),
        "diagnostics: {:?}",
        fixture.diagnostics
    );
}

// ST2-1: imported constants fold in `=` initializers.

fn consts_interface(
    value: Option<crate::file_interface::InterfaceConstValue>,
) -> crate::file_interface::FileInterface {
    use crate::file_interface::{
        FileExport, FileExportKind, InterfaceCallable, InterfaceTypeSnapshot,
    };
    let mut interface = crate::file_interface::FileInterface::new();
    interface.insert(FileExport {
        name: "BASE".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Primitive(crate::Primitive::Int),
            value,
        ),
    });
    interface.insert(FileExport {
        name: "septem".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Primitive(crate::Primitive::Int)),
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
        }),
    });
    interface
}

fn analyze_with_consts(
    source: &str,
    value: Option<crate::file_interface::InterfaceConstValue>,
) -> crate::test_support::AnalyzedFixture {
    use crate::passes::visibility_annotation::VisibilityTier::Public;
    use std::collections::BTreeMap;
    crate::test_support::analyze_source_with_import_contract_la(
        source,
        BTreeMap::from([(
            "consts".to_owned(),
            BTreeMap::from([("BASE".to_owned(), Public), ("septem".to_owned(), Public)]),
        )]),
        BTreeMap::from([("consts".to_owned(), consts_interface(value))]),
    )
}

#[test]
fn imported_constant_with_folded_value_folds_in_initializer() {
    let fixture = analyze_with_consts(
        "importa ex \"./consts\" consts\nfixum numerus D = consts.BASE * 2\n",
        Some(crate::file_interface::InterfaceConstValue::Int(5)),
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.result.hir.as_ref().expect("hir");
    let konst = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if fixture.interner.resolve(konst.name) == "D" => {
                Some(konst)
            }
            _ => None,
        })
        .expect("D");
    assert_eq!(int_value(&konst.value), 10);
    assert!(
        konst.statica.as_ref().is_some_and(|s| s.authored.is_some()),
        "the authored initializer stays for re-emission"
    );
}

#[test]
fn imported_constant_folded_in_initializer_uses_the_import() {
    let fixture = analyze_with_consts(
        "importa ex \"./consts\" consts\nfixum numerus D = consts.BASE * 2\n",
        Some(crate::file_interface::InterfaceConstValue::Int(5)),
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    assert!(
        !fixture
            .diagnostics
            .iter()
            .any(|err| (err).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnUnusedImport002)),
        "diagnostics: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn imported_constant_without_folded_value_stays_not_constant() {
    let fixture = analyze_with_consts(
        "importa ex \"./consts\" consts\nfixum numerus D = consts.BASE * 2\n",
        None,
    );
    assert!(!fixture.is_ok());
    assert!(
        fixture.diagnostics.iter().any(|err| err.is_error()
            && (err).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ConstantInitializerNotConstant)),
        "diagnostics: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn imported_function_call_stays_not_constant() {
    let fixture = analyze_with_consts(
        "importa ex \"./consts\" consts\nfixum numerus G = consts.septem()\n",
        Some(crate::file_interface::InterfaceConstValue::Int(5)),
    );
    assert!(!fixture.is_ok());
    assert!(
        fixture.diagnostics.iter().any(|err| err.is_error()
            && (err).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ConstantInitializerNotConstant)),
        "diagnostics: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn export_value_reads_folded_literals_by_declared_type() {
    use crate::file_interface::InterfaceConstValue;
    let (konst, interner) = static_const("fixum numerus LIMES = 4 * 1024\n", "LIMES");
    let fixture = analyze_source_la("fixum numerus LIMES = 4 * 1024\n");
    assert_eq!(
        super::statics::export_value(&konst.value, konst.ty, &fixture.types, &interner),
        Some(InterfaceConstValue::Int(4096))
    );
}

#[test]
fn const_tensor_conversion_from_constant_list_is_admitted() {
    let fixture = analyze_source_la(
        "fixum tensor<f32, [4]> E2M1 = [0.0, 0.5, 1.0, 1.5] ↦ tensor<f32, [4]>\n",
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
}

#[test]
fn const_set_conversion_from_constant_list_is_admitted() {
    let (konst, _) = static_const(
        "fixum copia<textus> NOMINA = [\"Anna\", \"Roma\"] ↦ copia<textus>\n",
        "NOMINA",
    );
    assert!(matches!(
        konst.value.kind,
        HirExpressionKind::Conversion { .. }
    ));
}

#[test]
fn const_set_direct_destination_typed_list_is_admitted() {
    let (konst, _) = static_const(
        "fixum copia<textus> NOMINA = [\"Anna\", \"Roma\"]\n",
        "NOMINA",
    );
    assert!(matches!(
        konst.value.kind,
        HirExpressionKind::Conversion { .. }
    ));
}

#[test]
fn const_set_folds_constant_elements_and_keeps_authored() {
    let (konst, interner) = static_const(
        "fixum textus PRAE = \"ab\"\nfixum copia<textus> NOMINA = [PRAE + \"cd\", \"ef\"] ↦ copia<textus>\n",
        "NOMINA",
    );
    let HirExpressionKind::Conversion { source, .. } = &konst.value.kind else {
        panic!("expected conversion, got {:?}", konst.value.kind);
    };
    let HirExpressionKind::Array(elements) = &source.kind else {
        panic!("expected array source, got {:?}", source.kind);
    };
    let radix_hir::HirArrayElement::Expr(first) = &elements[0] else {
        panic!("expected expression element");
    };
    let HirExpressionKind::Literal(HirLiteral::String(sym)) = first.kind else {
        panic!("expected folded string literal, got {:?}", first.kind);
    };
    assert_eq!(interner.resolve(sym), "abcd");
    assert!(
        konst.statica.as_ref().is_some_and(|s| s.authored.is_some()),
        "folding inside const set preserves authored initializer for re-emission"
    );
}

#[test]
fn const_set_from_const_list_ref_is_admitted() {
    let fixture = analyze_source_la(
        "fixum lista<textus> FONTES = [\"a\", \"b\"]\nfixum copia<textus> NOMINA = FONTES ↦ copia<textus>\n",
    );
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
}

#[test]
fn const_set_with_non_constant_element_is_rejected() {
    assert_rejects_with_id_la(
        "functio f() → textus { redde \"a\" }\nfixum copia<textus> NOMINA = [f()] ↦ copia<textus>\n",
        radix_diagnostics::DiagnosticId::ConstantInitializerNotConstant,
    );
    assert_rejects_with_id_la(
        "functio f() → textus { redde \"a\" }\nfixum copia<textus> NOMINA = [f()]\n",
        radix_diagnostics::DiagnosticId::ConstantInitializerNotConstant,
    );
}

#[test]
fn const_saturating_and_wrapping_integer_fold_at_compile_time() {
    use crate::file_interface::InterfaceConstValue;

    let (sat, _) = static_const("fixum saturatus<u8> K = 100 + 200\n", "K");
    assert_eq!(int_value(&sat.value), 255);
    assert!(
        sat.statica.as_ref().is_some_and(|s| s.authored.is_some()),
        "authored expression survives folding for re-emission"
    );

    let (wrap, _) = static_const("fixum modulus<u8> K = 100 + 200\n", "K");
    assert_eq!(int_value(&wrap.value), 44);
    assert!(wrap.statica.as_ref().is_some_and(|s| s.authored.is_some()));

    // Chained constant references fold under the destination store policy and export.
    let chain =
        "fixum numerus A = 100\nfixum saturatus<u8> S = A + 200\nfixum modulus<u8> W = A + 200\n";
    let (sat_chain, interner) = static_const(chain, "S");
    assert_eq!(int_value(&sat_chain.value), 255);
    let fixture = analyze_source_la(chain);
    assert_eq!(
        super::statics::export_value(&sat_chain.value, sat_chain.ty, &fixture.types, &interner),
        Some(InterfaceConstValue::Int(255))
    );
    let (wrap_chain, interner) = static_const(chain, "W");
    assert_eq!(int_value(&wrap_chain.value), 44);
    assert_eq!(
        super::statics::export_value(&wrap_chain.value, wrap_chain.ty, &fixture.types, &interner),
        Some(InterfaceConstValue::Int(44))
    );

    // Ranged integer policies: saturating clamps, wrapping reduces, trapping errors.
    let (ranged_sat, _) = static_const("fixum saturatus<u8, 10 … 200> K = 250\n", "K");
    assert_eq!(int_value(&ranged_sat.value), 200);
    let (ranged_wrap, _) = static_const("fixum modulus<u8, 10 ‥ 20> K = 25\n", "K");
    assert_eq!(int_value(&ranged_wrap.value), 15);
    assert_rejects_with_id_la(
        "fixum exactus<u8, 10 … 200> K = 250\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn const_float_store_policy_clamps_saturating_and_rejects_nan_and_trapping_overflow() {
    let (sat_inf, _) = static_const("fixum saturatus<f32> K = ∞\n", "K");
    assert_eq!(
        float_value(&sat_inf.value).to_bits(),
        f64::from(f32::MAX).to_bits()
    );
    assert!(
        sat_inf
            .statica
            .as_ref()
            .is_some_and(|s| s.authored.is_some())
    );

    let (sat_ranged, _) = static_const("fixum saturatus<f32, 0.0 … 1.0> K = 2.5\n", "K");
    assert_eq!(float_value(&sat_ranged.value).to_bits(), 1.0_f64.to_bits());

    let (sat_half_open, _) = static_const("fixum saturatus<f32, 0.0 ‥ 1.0> K = 2.5\n", "K");
    assert_eq!(
        float_value(&sat_half_open.value).to_bits(),
        f64::from(f32::from_bits(0x3f7f_ffff)).to_bits()
    );

    // NaN on saturating float and out-of-range/non-finite on trapping float error at compile time.
    assert_rejects_with_id_la(
        "fixum saturatus<f32> K = NaN\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    assert_rejects_with_id_la(
        "fixum saturatus<f32, 0.0 … 1.0> K = NaN\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    assert_rejects_with_id_la(
        "fixum exactus<f32> K = ∞\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    assert_rejects_with_id_la(
        "fixum exactus<f32, 0.0 … 1.0> K = 2.5\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
}

#[test]
fn class_field_defaults_fold_non_literal_constants_and_reject_constant_derived_nan() {
    let source = r"
fixum f32 X32 = 2.5
fixum fractus X64 = 2.5
fixum numerus N = 300

genus C {
    sit saturatus<f32, 0.0 … 1.0> v32 = X32
    sit saturatus<f64, 0.0 … 1.0> v64 = X64
    sit saturatus<u8> sat = N
    sit modulus<u8> wrap = N
    fixum saturatus<u8> CSAT = N
    fixum modulus<u8> CWRAP = N
}
";
    let result = analyze_source_for_target_la(source, Target::HirRust);
    assert!(
        result.is_ok(),
        "non-literal constant field defaults should fold cleanly: {:?}",
        result.diagnostics
    );
    let hir = result.hir.as_ref().expect("hir");
    let struct_item = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Struct(s) => Some(s),
            _ => None,
        })
        .expect("struct C");
    let field_init = |name: &str| {
        struct_item
            .fields
            .iter()
            .find(|f| result.interner.resolve(f.name) == name)
            .and_then(|f| f.init.as_ref())
            .expect("field init")
    };
    assert_eq!(float_value(field_init("v32")).to_bits(), 1.0_f64.to_bits());
    assert_eq!(float_value(field_init("v64")).to_bits(), 1.0_f64.to_bits());
    assert_eq!(int_value(field_init("sat")), 255);
    assert_eq!(int_value(field_init("wrap")), 44);
    assert_eq!(int_value(field_init("CSAT")), 255);
    assert_eq!(int_value(field_init("CWRAP")), 44);

    // Source-preserving target (HirFaber) keeps the authored expression while validating.
    let faber_result = analyze_source_for_target_la(source, Target::HirFaber);
    assert!(
        faber_result.is_ok(),
        "HirFaber should accept non-literal constant field defaults: {:?}",
        faber_result.diagnostics
    );
    let faber_hir = faber_result.hir.as_ref().expect("faber hir");
    let faber_struct = faber_hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Struct(s) => Some(s),
            _ => None,
        })
        .expect("faber struct C");
    let faber_v32 = faber_struct
        .fields
        .iter()
        .find(|f| faber_result.interner.resolve(f.name) == "v32")
        .and_then(|f| f.init.as_ref())
        .expect("faber v32 init");
    assert!(
        !matches!(faber_v32.kind, HirExpressionKind::Literal(_)),
        "HirFaber preserves authored field default expression instead of overwriting with literal"
    );

    // Constant-derived NaN on saturating float field defaults fails at compile time with E1069.
    assert_rejects_with_id_la(
        "fixum f32 Z = 0.0\ngenus Bad { sit saturatus<f32> v = Z / Z }\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    assert_rejects_with_id_la(
        "fixum fractus Z = 0.0\ngenus Bad { sit saturatus<f64, 0.0 … 1.0> v = Z / Z }\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    // Non-literal out-of-range trapping integer field default fails at compile time with E1069.
    assert_rejects_with_id_la(
        "fixum numerus X = 300\ngenus Bad { sit u8 v = X }\n",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    // HirFaber still diagnoses constant-derived NaN even while preserving authored HIR.
    let faber_nan = analyze_source_for_target_la(
        "fixum f32 Z = 0.0\ngenus Bad { sit saturatus<f32> v = Z / Z }\n",
        Target::HirFaber,
    );
    assert!(
        faber_nan
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
        "HirFaber must still reject constant-derived NaN field defaults: {:?}",
        faber_nan.diagnostics
    );
}

#[test]
fn policy_float_const_does_not_leak_nonfinite_allowance_to_plain_float_consts() {
    for expr in ["1.0 / 0.0", "0.0 / 0.0"] {
        let forward = format!("fixum saturatus<f32> A = B\nfixum f32 B = {expr}\n");
        let backward = format!("fixum f32 B = {expr}\nfixum saturatus<f32> A = B\n");
        for source in [forward, backward] {
            let result = analyze_source_la(&source);
            let overflow = result
                .diagnostics
                .iter()
                .find(|d| {
                    d.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ConstantArithmeticOverflow)
                })
                .unwrap_or_else(|| {
                    panic!(
                        "expected ConstantArithmeticOverflow for `{source}`, got: {:?}",
                        result.diagnostics
                    )
                });
            let name_arg = overflow
                .args
                .iter()
                .find(|a| a.name == "name")
                .map(|a| a.value.as_str());
            assert_eq!(
                name_arg,
                Some("B"),
                "overflow should be attributed to plain float const B in `{source}`: {:?}",
                result.diagnostics
            );
        }
    }

    // Direct policy-float constant evaluation still admits and clamps ±∞.
    let (sat, _) = static_const("fixum saturatus<f32> A = 1.0 / 0.0\n", "A");
    assert_eq!(
        float_value(&sat.value).to_bits(),
        f64::from(f32::MAX).to_bits()
    );
}

#[test]
fn const_saturating_narrow_float_overflow_literals_fold_to_bounds() {
    let (f32_hi, _) = static_const("fixum saturatus<f32> K = 1.0e39\n", "K");
    assert_eq!(
        float_value(&f32_hi.value).to_bits(),
        f64::from(f32::MAX).to_bits()
    );
    assert!(
        f32_hi
            .statica
            .as_ref()
            .is_some_and(|s| s.authored.is_some())
    );

    let (f32_lo, _) = static_const("fixum saturatus<f32> K = -1.0e39\n", "K");
    assert_eq!(
        float_value(&f32_lo.value).to_bits(),
        f64::from(-f32::MAX).to_bits()
    );

    let (f16_hi, _) = static_const("fixum saturatus<f16> K = 100000.0\n", "K");
    assert_eq!(float_value(&f16_hi.value).to_bits(), 65504.0_f64.to_bits());

    let (ranged, _) = static_const("fixum saturatus<f32, 0.0 … 1.0> K = 1.0e39\n", "K");
    assert_eq!(float_value(&ranged.value).to_bits(), 1.0_f64.to_bits());
}
