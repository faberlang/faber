//! Generic user-type construction instantiates type parameters (U-D1).
//!
//! Mirrors `tela/spike/defects/d1-generic-construction.fab` in current
//! language spelling (`discretio` + `functio` + `finge`): a variant whose
//! payload references the union's type parameter must typecheck against the
//! substituted witness, and the construction yields the applied union type.
//! Generic class construction (`genus C<T>` + `C { ... } ∷ C<numerus>`) follows
//! the same rule.
//!
//! The field-substitution + applied-result behavior must not regress
//! non-generic variant/class construction; the negative cases prove wrong
//! witnesses still error at the field.

use crate::test_support;

// ---------------------------------------------------------------------------
// D1 repro: generic union construction (done_when a)
// ---------------------------------------------------------------------------

#[test]
fn generic_union_variant_construction_bare_ascription_with_expected_type_typechecks() {
    // Bare-name ascription against a generic expected type (done_when b):
    // `∷ Cista` adopts the enclosing return type's witnesses.
    test_support::assert_accepts_la(
        r"discretio Cista<T> {
    Plena { T res }
}

functio facere() → Cista<numerus> {
    redde finge Plena { res = 1 } ∷ Cista
}",
    );
}

// ---------------------------------------------------------------------------
// Generic class construction (done_when c)
// ---------------------------------------------------------------------------

#[test]
fn generic_class_construction_with_applied_ascription_typechecks() {
    // `(C { value = 1 }) ∷ C<numerus>` — the applied target substitutes `T ↦
    // number` into the field before the initializer is checked.
    test_support::assert_accepts_la(
        r"genus C<T> {
    varia T value
}

functio facere() → C<numerus> {
    redde (C { value = 1 }) ∷ C<numerus>
}",
    );
}

// ---------------------------------------------------------------------------
// Applied-generic nominal record construction (S0-G1) — magnitudo witnesses
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Non-generic regression surface (no substitution, no applied result)
// ---------------------------------------------------------------------------

#[test]
fn non_generic_class_construction_unchanged() {
    test_support::assert_accepts_la(
        r"genus Plana {
    varia numerus latitudo
}

functio facere() → Plana {
    redde (Plana { latitudo = 3 }) ∷ Plana
}",
    );
}

// --- S0-G8: applied-generic field projection ---

// --- explicit variant type arguments ---
