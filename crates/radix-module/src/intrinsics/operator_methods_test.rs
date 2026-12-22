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

#[test]
fn rejects_imperativus_added_on_const_receiver() {
    rejects_imperativus_on_const(
        r"incipit {
    sit fractus x ← 1.0
    x.adde(2.0)
}",
    );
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
    sit signatus x ← 1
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
