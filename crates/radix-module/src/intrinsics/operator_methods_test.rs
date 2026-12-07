//! Tests for intrinsic operator method registration and codegen.
//! Proves: numeric, float, bitwise, shift operators are registered;
//! imperativus methods reject fixum receivers and allow `in` parameters;
//! codegen emits Rust glyph operations (not method calls).

use super::{
    IntrinsicReceiver, is_numeric_bitwise_operator, is_numeric_imperativus_operator, lookup_method,
    lookup_method_for_type,
};
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::semantic::{Primitive, Type, TypeTable};

#[cfg(feature = "hir-rust")]
fn compile_rust(name: &str, source: &str) -> String {
    let compiler = crate::Compiler::new(crate::Config::default().with_latin_locale());
    let result = compiler.compile_str(name, source);
    let Some(crate::Output::Rust(rust)) = result.output else {
        panic!("expected Rust output, got diagnostics: {:?}", result.diagnostics);
    };
    rust.code
}

fn rejects_imperativus_on_const(source: &str) {
    let session = Session::new(Config::default().with_latin_locale());
    let result = analyze_source(&session, "operator_methods.fab", source, AnalyzeRequest::default());
    let Err(diagnostics) = result else {
        panic!("expected typecheck failure for fixum imperativus receiver");
    };
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(crate::diagnostics::DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver)),
        "diagnostics: {diagnostics:?}"
    );
}

#[test]
fn numeric_methods_added_add_etc_are_registered() {
    assert!(lookup_method(IntrinsicReceiver::Numeric, "addita", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "adde", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "minor", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "coniuncta", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "sinistrata", 1).is_some());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "dextra", 1).is_some());
}

#[test]
fn imperativus_operators_add_and_shift_left_are_registered() {
    assert!(is_numeric_imperativus_operator("adde"));
    assert!(is_numeric_imperativus_operator("sinistra"));
}

#[test]
fn bitwise_operators_bit_and_and_shifted_left_are_registered() {
    assert!(is_numeric_bitwise_operator("coniuncta"));
    assert!(is_numeric_bitwise_operator("sinistrata"));
}

#[test]
fn lookup_method_with_wrong_arity_returns_none() {
    assert!(lookup_method(IntrinsicReceiver::Numeric, "addita", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "addita", 2).is_none());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "adde", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::Numeric, "coniuncta", 0).is_none());
    assert!(lookup_method(IntrinsicReceiver::Float, "addita", 0).is_none());
}

#[test]
fn float_receiver_resolves_numeric_operator_rows() {
    let types = TypeTable::new();
    let receiver = types.get(types.primitive(Primitive::Float));
    assert!(lookup_method_for_type(receiver, "addita", 1).is_some());
    assert!(lookup_method_for_type(receiver, "minime", 1).is_some());
    assert!(lookup_method_for_type(receiver, "round", 0).is_some());
}

#[test]
fn modular_word_receiver_resolves_only_explicitly_lowered_numeric_rows() {
    let mut types = TypeTable::new();
    let receiver_id = types.intern(Type::ModularWord(crate::semantic::NumericWidth::U32));
    let receiver = types.get(receiver_id);
    assert!(lookup_method_for_type(receiver, "addita", 1).is_some());
    assert!(lookup_method_for_type(receiver, "sinistrata", 1).is_some());
    assert!(lookup_method_for_type(receiver, "dextra", 1).is_some());
    // `potentia` (row `power`) is allowlisted on purpose: modular potentia
    // wraps at every word width
    // (corpus/behavior/modular-word/potentia-wraps-at-every-word-width).
    assert!(lookup_method_for_type(receiver, "power", 1).is_some());
    assert!(lookup_method_for_type(receiver, "abs", 0).is_none());
}

#[cfg(feature = "hir-rust")]
#[test]
fn emits_numeric_operator_methods_as_rust_glyph_operations() {
    let source = r"
incipit {
    sit fractus a ← 1.5
    sit _ sum ← a.addita(2.0)
    sit _ gt ← a.maior(1.0)
    sit _ le ← a.minime(2.0)
    varia fractus acc ← 10.0
    acc.adde(5.0)
    nota sum, gt, le, acc
}
";

    let code = compile_rust("numeric-operator-methods.fab", source);
    assert!(code.contains("l_a + 2.0") || code.contains("l_a+2.0"));
    assert!(code.contains("l_a > 1.0") || code.contains("l_a>1.0"));
    assert!(code.contains("l_a <= 2.0") || code.contains("l_a<=2.0"));
    // ss1: `acc.adde(5.0)` is the assignment `acc ← acc + 5.0`.
    assert!(code.contains("l_acc = l_acc + 5.0"), "{code}");
    assert!(!code.contains(".addita("));
    assert!(!code.contains(".adde("));
}

#[test]
fn rejects_imperativus_added_on_const_receiver() {
    rejects_imperativus_on_const(
        r"incipit {
    sit fractus x ← 1.0
    x.adde(2.0)
}",
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn emits_bitwise_operator_methods_as_rust_glyph_operations() {
    let source = r"
incipit {
    sit numerus mask ← 12
    sit _ bits ← mask.coniuncta(10)
    sit _ inv ← mask.complementata()
    varia numerus acc ← 15
    acc.coniunge(8)
    nota bits, inv, acc
}
";

    let code = compile_rust("bitwise-operator-methods.fab", source);
    assert!(code.contains(" & ") || code.contains('&'));
    assert!(code.contains('!'));
    // ss1: `acc.coniunge(8)` is the assignment `acc ← acc ∧ 8`.
    assert!(
        code.contains("l_acc = faber::exact::fit::<i64>(faber::exact::int(Some((l_acc as i128) & 8_i128)))"),
        "{code}"
    );
    assert!(!code.contains(".coniuncta("));
    assert!(!code.contains(".coniunge("));
}

#[test]
fn rejects_imperativus_negate_on_const_receiver() {
    rejects_imperativus_on_const(
        r"incipit {
    sit fractus x ← 1.0
    x.nega()
}",
    );
}

#[test]
fn rejects_imperativus_bit_and_assign_on_const_receiver() {
    rejects_imperativus_on_const(
        r"incipit {
    sit numerus x ← 1
    x.coniunge(2)
}",
    );
}

#[test]
fn accepts_imperativus_on_in_parameter_receiver() {
    let session = Session::new(Config::default().with_latin_locale());
    let source = r"functio bump(varia fractus acc) → vacuum {
    acc.adde(1.0)
}

incipit {
    varia fractus x ← 2.0
    bump(varia x)
}";
    let result = analyze_source(&session, "in-imperativus.fab", source, AnalyzeRequest::default());
    assert!(result.is_ok(), "expected in-parameter imperativus to pass: {:?}", result.err());
}

#[cfg(feature = "hir-rust")]
#[test]
fn power_receiver_codegen_uses_ieee_powf() {
    let session = Session::new(Config::default().with_latin_locale());
    let source = r"incipit {
    sit fractus b ← -2.0
    sit fractus r ← b.power(2.0)
    nota r
}";
    assert!(
        analyze_source(&session, "potentia-guard.fab", source, AnalyzeRequest::default()).is_ok(),
        "potentia receiver should typecheck"
    );

    // IEEE 754 pow (operator ruling 2026-09-24): no silent `base ≼ 0 → 0` guard.
    let code = compile_rust("potentia-guard.fab", source);
    assert!(code.contains(".powf("), "fractus potentia must use Rust powf:\n{code}");
    assert!(!code.contains("<= 0.0") && !code.contains("<=0.0"), "no base guard:\n{code}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn integer_power_codegen_uses_integer_pow_without_float_guard() {
    let source = r"incipit {
    sit numerus base ← -2
    sit numerus result ← base.power(3)
    nota result
}";
    let code = compile_rust("potentia-numerus.fab", source);
    // An inferred power keeps its 256-bit range in the fixed-limb carrier
    // (#11598, #11742): the stored value is the checked narrowing of the
    // exact product, never a floating-point identity.
    assert!(
        code.contains(
            "faber::exact::pow_wide::<4>(l_base as i128, 3_i128, 256, true).into_product().widen::<4>().store::<i64>("
        ),
        "integer potentia must use the exact fixed-limb power helper:\n{code}"
    );
    assert!(
        !code.contains("<= 0.0"),
        "integer potentia must not carry the FLOAT guard:\n{code}"
    );
    assert!(
        !code.contains(".ln()"),
        "integer potentia must not use the float identity:\n{code}"
    );
    assert!(!code.contains(" as f64"), "integer potentia must not cast through f64:\n{code}");
}

#[cfg(feature = "hir-rust")]
#[test]
fn emits_shift_operator_methods_as_rust_glyph_operations() {
    let source = r"
incipit {
    sit numerus n ← 1
    sit _ left ← n.sinistrata(4)
    sit _ right ← n.dextrata(2)
    varia numerus acc ← 16
    acc.sinistra(1)
    acc.dextra(1)
    nota left, right, acc
}
";

    let code = compile_rust("shift-operator-methods.fab", source);
    // The 4 shift methods are failable (#2451 / #605), so they emit checked
    // shifts rather than desugaring to the trapping `faber::exact::shl`/`shr`
    // glyph operations.
    assert!(code.contains("= &mut l_acc;"), "{code}");
    assert!(code.matches("::MAX >> c").count() >= 2, "{code}");
    assert!(code.matches("<< c").count() >= 2, "{code}");
    assert!(code.matches("checked_shr(").count() >= 2, "{code}");
    assert!(!code.contains(".sinistrata("));
    assert!(!code.contains(".sinistra("));
}

#[test]
fn rejects_shift_operator_on_float_receiver() {
    let session = Session::new(Config::default().with_latin_locale());
    let result = analyze_source(
        &session,
        "shift-fractus.fab",
        r"incipit {
    sit fractus x ← 1.0
    sit _ y ← x.sinistrata(1.0)
}",
        AnalyzeRequest::default(),
    );
    let Err(diagnostics) = result else {
        panic!("expected shift fractus rejection");
    };
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(crate::diagnostics::DiagnosticId::BitwiseMethodRequiresIntReceiver)),
        "diagnostics: {diagnostics:?}"
    );
}

#[test]
fn rejects_bitwise_operator_on_float_receiver() {
    let session = Session::new(Config::default().with_latin_locale());
    let result = analyze_source(
        &session,
        "bitwise-fractus.fab",
        r"incipit {
    sit fractus x ← 1.0
    sit _ y ← x.coniuncta(1.0)
}",
        AnalyzeRequest::default(),
    );
    let Err(diagnostics) = result else {
        panic!("expected bitwise fractus rejection");
    };
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(crate::diagnostics::DiagnosticId::BitwiseMethodRequiresIntReceiver)),
        "diagnostics: {diagnostics:?}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn sized_integer_abs_and_power_emit_exact_i128_values() {
    let source = r"incipit {
    sit i8 n ← -128
    sit u8 m ← n.abs()
    sit i32 p ← 100000
    nota m, p.power(2)
}";
    let code = compile_rust("abs-power-sized.fab", source);
    assert!(
        code.contains("faber::exact::fit::<u8>(faber::exact::int(Some((l_n as i128).abs())))"),
        "sized absolutum must compute |x| exactly in i128:\n{code}"
    );
    assert!(
        code.contains("faber::exact::pow(l_p as i128, 2_i128)"),
        "sized potentia must use the exact i128 power helper:\n{code}"
    );
    assert!(
        !code.contains("n.abs()") && !code.contains(".pow("),
        "no native narrow ops:\n{code}"
    );
}
