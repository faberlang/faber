//! A `⊥` default whose whole failable body the interval facts prove in range is
//! unreachable, so the checker records its span as a dead call default. This is
//! data only, not a diagnostic; a follow-up Norma regression test can hold
//! the record at zero.
//!
//! Fixtures use Latin spellings (`itera ab`, `sit`, `varia`, `dum`).

use crate::test_support;
use radix_lexer::Span;

fn defaults(source: &str) -> Vec<Span> {
    let result = test_support::analyze_source_la(source);
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    result.dead_call_defaults.clone()
}

fn count(source: &str) -> usize {
    defaults(source).len()
}

/// A function over `params` whose body is `body`, returning the counter `n`.
fn int_fn(params: &str, body: &str) -> String {
    format!(
        "functio g(signatus a) → signatus {{ redde a }}\n\
         functio f({params}) → signatus {{\n    varia signatus n ← 0\n{body}\n    redde n\n}}"
    )
}

#[test]
fn a_loop_bounded_slice_default_is_recorded() {
    let source = int_fn(
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i {\n        n ← xs.apud(i) ⊥ 0\n    }",
    );
    assert_eq!(count(&source), 1);
}

#[test]
fn a_proven_default_inside_an_error_channel_is_recorded() {
    let source = "functio h(lista<signatus> xs) → signatus ⇥ textus {\n\
                  varia signatus n ← 0\n\
                  itera ab 0‥xs.longitudo() sit i {\n\
                      n ← xs.apud(i) ⊥ 0\n\
                  }\n\
                  redde n\n\
                  }";
    assert_eq!(count(source), 1);
}

#[test]
fn dead_default_survives_an_unrelated_typecheck_error() {
    let source = int_fn(
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i {\n        n ← xs.apud(i) ⊥ 0\n    }\n    n ← \"bad\"",
    );
    let result = test_support::analyze_source_la(&source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.kind == crate::SemanticErrorKind::TypeMismatch),
        "expected a type mismatch: {:?}",
        result.diagnostics
    );
    assert_eq!(
        result.dead_call_defaults.len(),
        1,
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn an_unproven_slice_default_is_not_recorded() {
    let source = int_fn(
        "lista<signatus> xs, signatus k",
        "    n ← (xs.sectio(k, k + 1) ⊥ []).longitudo()",
    );
    assert_eq!(count(&source), 0);
}

#[test]
fn a_proven_and_an_unproven_call_together_do_not_make_a_dead_default() {
    // The inner slice is proven against `xs`; the outer one reads a computed
    // window and keeps its handler, so the default is still reachable.
    let source = int_fn(
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i {\n        n ← (xs.sectio(i, i + 1).sectio(0, 1) ⊥ []).longitudo()\n    }",
    );
    assert_eq!(count(&source), 0);
}

#[test]
fn a_while_loop_with_a_mutable_index_records_no_default() {
    let source = "functio rev(lista<signatus> xs) → lista<signatus> {\n\
                  varia signatus i ← xs.longitudo()\n\
                  varia lista<signatus> out ← []\n\
                  itera ∞ dum i ≻ 0 {\n\
                      i ← i - 1\n\
                      out ← out + (xs.sectio(i, i + 1) ⊥ [])\n\
                  }\n\
                  redde out\n\
                  }";
    assert_eq!(count(source), 0);
}
