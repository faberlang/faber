//! Typecheck probes for unified text/ascii indexing, `littera` element reads,
//! failable `.sectio()`, bare `ascii` methods, and bounded `textus` literals.
//!
//! `s[i]` / `ascii[i]` scalar index infers `littera` (`char`) across `textus`,
//! `textus<magnitudo N>`, `ascii`, and `ascii<magnitudo N>`; range index
//! `s[i‥j]` stays `textus`.
//! Comparisons `s[i] ≡ 'a'` and `s[i] ≡ '\n'` typecheck naturally; the
//! chars-as-ints comparison `s[i] ≡ 97` remains a strict SEM010 exact-types
//! error pointing at the `↦ numerus` conversion (see also
//! `equality_exact_types_test.rs` for the message-pointer proof). Bare ascii
//! literals of any length typecheck; `ascii_literal_too_long` and
//! `textus_literal_too_long` apply to bounded `ascii<N>` and `textus<N>` slots.

use super::TypeChecker;

use crate::{IndexExpr, Resolver, SemanticErrorKind, Type, TypeTable};

use radix_diagnostics::DiagnosticId;
use radix_lexer::{Interner, Span};

use radix_target::Target;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn accepts(source: &str) {
    let result = compile(source);
    assert!(
        result.is_ok(),
        "expected success, got: {:?}",
        result.diagnostics
    );
}

fn rejects_with_id(source: &str, id: DiagnosticId) {
    let result = compile(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?}, got: {:?}",
        result.diagnostics
    );
}

/// A scalar index on an `ascii` value is one scalar: `ascii[1]`.
#[test]
fn scalar_ascii_index_infers_character() {
    accepts(
        r"incipit {
    sit ascii s ← 'ab'
    sit ascii[1] c ← s[1]
    nota c
}",
    );
}

/// Direct type pin: `s[i]` on `textus` / `textus[N]` returns `textus[1]` and
/// on `ascii` / `ascii[N]` returns `ascii[1]`.
#[test]
fn scalar_index_type_is_character_across_text_and_ascii_forms() {
    let mut types = TypeTable::new();
    let resolver = Resolver::new();
    let interner = Interner::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let text = checker.text_type();
    let ascii = checker.ascii_type();
    let n8 = checker.types.intern_index(IndexExpr::Literal(8));
    let bounded_text = checker.types.bounded_textus(n8);
    let bounded_ascii = checker.types.bounded_ascii(n8);
    let number = checker.number_type();
    let span = Span::default();
    for (label, ty, expect_ascii) in [
        ("textus", text, false),
        ("textus<magnitudo 8>", bounded_text, false),
        ("ascii", ascii, true),
        ("ascii<magnitudo 8>", bounded_ascii, true),
    ] {
        let elem = checker.check_index_from_type(ty, number, span, span);
        if expect_ascii {
            assert!(
                matches!(
                    checker.types.get(elem),
                    Type::BoundedAscii { capacity }
                        if matches!(checker.types.get_index(*capacity), IndexExpr::Literal(1))
                ),
                "{label}[i] must be ascii[1], got {:?}",
                checker.types.get(elem)
            );
        } else {
            assert!(
                matches!(
                    checker.types.get(elem),
                    Type::BoundedString { capacity }
                        if matches!(checker.types.get_index(*capacity), IndexExpr::Literal(1))
                ),
                "{label}[i] must be textus[1], got {:?}",
                checker.types.get(elem)
            );
        }
    }
}

/// `s[i] ≡ 97` stays a strict SEM010 exact-types error (live naming
/// `SemanticErrorKind::TypeMismatch`).
#[test]
fn scalar_index_eq_integer_rejects_with_sem010() {
    let result = compile(
        r#"incipit {
    sit textus s ← "ab"
    si s[0] ≡ 97 { nota "bad" }
}"#,
    );
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    let diag = result
        .diagnostics
        .iter()
        .find(|diag| diag.kind == SemanticErrorKind::TypeMismatch)
        .expect("s[i] ≡ 97 must produce a SEM010 TypeMismatch diagnostic");
    assert_eq!(
        diag.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::EqualityExactTypesRequired)
    );
}

/// Bare ascii is unbounded: 64-byte and 65-byte literals both typecheck.
/// `ascii_literal_too_long` no longer fires on the bare form.
#[test]
fn ascii_literal_capacity_boundary() {
    accepts(&format!(
        "incipit {{ sit ascii ok ← '{}' nota ok }}",
        "a".repeat(64)
    ));
    accepts(&format!(
        "incipit {{ sit ascii big ← '{}' nota big }}",
        "a".repeat(65)
    ));
}

/// A bounded literal is checked against the declared carrier capacity, while
/// the same payload remains legal for bare unbounded `ascii`.
#[test]
fn bounded_ascii_literal_rejects_payload_over_capacity() {
    rejects_with_id(
        "incipit { sit ascii<magnitudo 8> too_long ← 'abcdefghi' nota too_long }",
        DiagnosticId::AsciiLiteralTooLong,
    );
    accepts(&format!(
        "incipit {{ sit ascii<magnitudo 8> fits ← '{}' nota fits }}",
        "a".repeat(8)
    ));
}

/// Part 1: bounded `textus<magnitudo N>` admits direct string literals
/// checked by Unicode scalar count (not UTF-8 byte length) across binding,
/// assignment, parameter, return, struct field, and optional slots.
#[test]
fn bounded_string_literal_checks_unicode_scalar_count() {
    accepts(
        r#"
genus Nomen {
    sit textus<magnitudo 4> titulus
}

functio capere(textus<magnitudo 4> s) → textus<magnitudo 4> {
    redde "héll"
}

incipit {
    sit textus<magnitudo 8> a ← "hello!!!"
    sit textus<magnitudo 4> u ← "héll"
    sit textus<magnitudo 2> e ← "🚀✨"
    varia textus<magnitudo 4> m ← "abcd"
    m ← "héll"
    sit textus<magnitudo 4> ∪ nihil opt ← "héll"
    sit Nomen n ← Nomen { titulus = "héll" }
    sit textus<magnitudo 4> r ← capere("héll")
    nota a, u, e, m, opt, n.titulus, r
}
"#,
    );
    rejects_with_id(
        r#"incipit { sit textus<magnitudo 4> s ← "héllo" nota s }"#,
        DiagnosticId::StringLiteralTooLong,
    );
    rejects_with_id(
        r#"incipit { sit textus<magnitudo 1> e ← "🚀✨" nota e }"#,
        DiagnosticId::StringLiteralTooLong,
    );
    rejects_with_id(
        r#"functio f() → textus<magnitudo 2> { redde "abc" }"#,
        DiagnosticId::StringLiteralTooLong,
    );
    accepts(r#"incipit { sit textus<magnitudo _> s ← "hello" nota s }"#);
    rejects_with_id(
        r#"incipit { sit textus<magnitudo 8> s ← "hello" nota s }"#,
        DiagnosticId::ExpressionTypeMismatch,
    );
}

/// Part 2: bare `ascii` exposes the full text method surface alongside `.cursor()`.
#[test]
fn bare_ascii_exposes_full_text_method_surface() {
    accepts(
        r#"
functio check_ascii(ascii a, signatus i) → vacuum {
    sit signatus n ← a.longitudo()
    sit bivalens vac ← a.vacua()
    sit textus t ← a.recide()
    sit textus u ← a.maiuscula()
    sit textus l ← a.minuscula()
    sit bivalens st ← a.initium("H")
    sit bivalens en ← a.finis("o")
    sit bivalens co ← a.continet("e")
    sit textus rp ← a.muta("l", "L")
    sit lista<textus> sp ← a.divide("l")
    sit textus esc ← a.munita()
    sit ascii<magnitudo 1> win ← a[0 ‥ 1]
    sit ascii sl ← a.sectio(0, 1) ⊥ ''
    sit ascii<magnitudo 1> sl_exact ← a.sectio(0, 1) ⊥ 'x'
    sit ascii[1] ∪ nihil opt ← a.accipe(i)
    sit ascii[1] at_c ← a.apud(i) ⊥ '?'
    sit ascii[1] idx_c ← a[0]
    nota n, vac, t, u, l, st, en, co, rp, sp, esc, win, sl, sl_exact, opt, at_c, idx_c
}
"#,
    );
}

/// Part 3: three-way `littera` element reads (`[i]`, `.accipe(i)`, `.apud(i)`)
/// and flow-range discharge work uniformly across all four text/ascii forms.
#[test]
fn three_way_char_reads_and_flow_discharge_across_text_and_ascii_forms() {
    accepts(
        r#"
functio read_all(
    textus t,
    textus<magnitudo 8> bt,
    ascii a,
    ascii<magnitudo 8> ba,
    signatus i
) → vacuum {
    sit textus[1] c0 ← t[0]
    sit textus[1] c1 ← bt[0]
    sit ascii[1] c2 ← a[0]
    sit ascii[1] c3 ← ba[0]
    sit textus[1] ∪ nihil g0 ← t.accipe(i)
    sit textus[1] ∪ nihil g1 ← bt.accipe(i)
    sit ascii[1] ∪ nihil g2 ← a.accipe(i)
    sit ascii[1] ∪ nihil g3 ← ba.accipe(i)
    sit textus[1] a0 ← t.apud(i) ⊥ "?"
    sit textus[1] a1 ← bt.apud(i) ⊥ "?"
    sit ascii[1] a2 ← a.apud(i) ⊥ '?'
    sit ascii[1] a3 ← ba.apud(i) ⊥ '?'
    si i ≽ 0 et i ≺ t.longitudo() {
        sit textus[1] p0 ← t.apud(i)
        nota p0.upper()
    }
    si i ≽ 0 et i ≺ bt.longitudo() {
        sit textus[1] p1 ← bt.apud(i)
        nota p1.upper()
    }
    si i ≽ 0 et i ≺ a.longitudo() {
        sit ascii[1] p2 ← a.apud(i)
        nota p2.upper()
    }
    si i ≽ 0 et i ≺ ba.longitudo() {
        sit ascii[1] p3 ← ba.apud(i)
        nota p3.upper()
    }
    nota c0, c1, c2, c3, g0, g1, g2, g3, a0, a1, a2, a3
}
"#,
    );
    rejects_with_id(
        "functio f(ascii a, signatus i) → ascii[1] { redde a.apud(i) }",
        DiagnosticId::FailableCallRequiresHandler,
    );
    rejects_with_id(
        "functio f(textus<magnitudo 8> s, signatus i) → textus[1] { redde s.apud(i) }",
        DiagnosticId::FailableCallRequiresHandler,
    );
}

/// Part 4: `.sectio(a, b)` is failable and discharges via flow-range,
/// while `x[a ‥ b]` stays infallible across all four text/ascii forms.
#[test]
fn text_slice_is_failable_with_flow_discharge_while_window_is_infallible() {
    accepts(
        r#"
functio slice_all(
    textus t,
    textus<magnitudo 8> bt,
    ascii a,
    ascii<magnitudo 8> ba,
    signatus lo,
    signatus hi
) → vacuum {
    sit textus w0 ← t[lo ‥ hi]
    sit textus w1 ← bt[lo ‥ hi]
    sit textus w2 ← a[lo ‥ hi]
    sit textus w3 ← ba[lo ‥ hi]
    sit textus s0 ← t.sectio(lo, hi) ⊥ ""
    sit textus s1 ← bt.sectio(lo, hi) ⊥ ""
    sit textus s2 ← a.sectio(lo, hi) ⊥ ""
    sit textus s3 ← ba.sectio(lo, hi) ⊥ ""
    si lo ≽ 0 et lo ≼ hi et hi ≼ t.longitudo() {
        sit textus p0 ← t.sectio(lo, hi)
        nota p0
    }
    si lo ≽ 0 et lo ≼ hi et hi ≼ bt.longitudo() {
        sit textus p1 ← bt.sectio(lo, hi)
        nota p1
    }
    si lo ≽ 0 et lo ≼ hi et hi ≼ a.longitudo() {
        sit textus p2 ← a.sectio(lo, hi)
        nota p2
    }
    si lo ≽ 0 et lo ≼ hi et hi ≼ ba.longitudo() {
        sit textus p3 ← ba.sectio(lo, hi)
        nota p3
    }
    nota w0, w1, w2, w3, s0, s1, s2, s3
}
"#,
    );
    rejects_with_id(
        "functio f(textus s, signatus a, signatus b) → textus { redde s.sectio(a, b) }",
        DiagnosticId::FailableCallRequiresHandler,
    );
    rejects_with_id(
        "functio f(ascii s, signatus a, signatus b) → textus { redde s.sectio(a, b) }",
        DiagnosticId::FailableCallRequiresHandler,
    );
    rejects_with_id(
        "functio f(textus<magnitudo 8> s, signatus a, signatus b) → textus { redde s.sectio(a, b) }",
        DiagnosticId::FailableCallRequiresHandler,
    );
    rejects_with_id(
        "functio f(ascii<magnitudo 8> s, signatus a, signatus b) → textus { redde s.sectio(a, b) }",
        DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn phase3_exact_length_widening_value_semantics_and_oob_windows() {
    accepts(
        r#"
functio widen_s(textus s) → textus { redde s }
functio widen_a(ascii a) → ascii { redde a }
functio retenta(textus s, textus lo, textus hi) → textus { redde s }

incipit {
    sit textus[_] s6 ← "abcdef"
    sit ascii[_] a6 ← 'abcdef'
    sit textus[6] s_reb ← s6
    sit ascii[6] a_reb ← a6
    sit ascii[1] c1 ← 'z'
    sit ascii[1] c2 ← c1
    sit () captura → signatus cap ← functio () captura → signatus ∴ s_reb.longitudo() + a_reb.longitudo()
    sit textus dyn ← "abcdefgh"
    sit textus[6] f6 ← dyn.sectio(0, 6) ⊥ "------"
    sit textus fw ← dyn.sectio(0, 6) ⊥ ""
    sit textus[0] empty_w ← s6[0 ‥ 0]
    sit ascii[0] empty_end ← a6[6 ‥ 6]
    sit textus[1] u1 ← dyn.sectio(0, 1) ⊥ " "
    sit textus filtered ← retenta(dyn, u1, dyn.sectio(1, 2) ⊥ "z")
    nota widen_s(s6), widen_a(a6), c2, cap(), f6, fw, empty_w, empty_end, filtered
}
"#,
    );

    rejects_with_id(
        r#"incipit { sit ascii[6] bad ← 'abc' nota bad }"#,
        DiagnosticId::ExpressionTypeMismatch,
    );
    rejects_with_id(
        r#"incipit { sit ascii[4] bad ← 'abcdef' nota bad }"#,
        DiagnosticId::AsciiLiteralTooLong,
    );
    rejects_with_id(
        r#"functio f(ascii s) → vacuum { sit ascii bad ← s.sectio(0, 6) ⊥ "" nota bad }"#,
        DiagnosticId::CallDefaultTypeMismatch,
    );
    rejects_with_id(
        r#"functio f(textus[4] s) → vacuum { sit textus w ← s[0 ‥ 6] nota w }"#,
        DiagnosticId::IndexProvablyOutOfBounds,
    );
    rejects_with_id(
        r#"functio f(ascii[4] a) → vacuum { sit ascii w ← a[0 ‥ 6] nota w }"#,
        DiagnosticId::IndexProvablyOutOfBounds,
    );
    rejects_with_id(
        r#"functio f(textus[4] s) → vacuum { sit textus w ← s[3 ‥ 1] nota w }"#,
        DiagnosticId::IndexProvablyOutOfBounds,
    );
}

#[test]
fn phase4a_single_scalar_literals_and_mutable_inference() {
    accepts(
        r#"
functio f(textus s, signatus i) → vacuum {
    sit bivalens d ← "7".digit()
    sit u32 cp ← "A" ↦ u32 via code
    sit bivalens eq ← (s.apud(i) ⊥ ":") ≡ ":"
    sit textus[1] same_one ← s.apud(i) ⊥ "?"
    sit textus widened ← s.apud(i) ⊥ ""
    sit textus explicit_w ← "a"
    varia _ m ← "a"
    m ← "hello"
    varia _ ma ← 'a'
    ma ← 'hello'
    nota d, cp, eq, same_one, widened, explicit_w, m, ma
}
"#,
    );
    rejects_with_id(
        r#"incipit { sit textus s ← "ab" nota s.digit() }"#,
        DiagnosticId::UnknownMethod,
    );
    rejects_with_id(
        r#"incipit { sit textus[2] s ← "ab" nota s.digit() }"#,
        DiagnosticId::UnknownMethod,
    );
    rejects_with_id(
        r#"incipit { sit ascii a ← 'ab' nota a.digit() }"#,
        DiagnosticId::UnknownMethod,
    );
    rejects_with_id(
        r#"incipit { sit ascii[2] a ← 'ab' nota a.digit() }"#,
        DiagnosticId::UnknownMethod,
    );
}
