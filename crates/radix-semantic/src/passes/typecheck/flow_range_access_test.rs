//! Failable list/text `at` (`apud`) and `slice` (`sectio`) discharge their
//! handler requirement (SEM011, `failable_call_requires_handler`) only when the
//! checker's interval facts prove the call stays inside its receiver (need
//! 5d3a8afd, slice 5). `at` needs `0 ≤ i < len`; `slice` needs the whole window
//! `0 ≤ start ≤ end ≤ len`, the empty window at the end included. Everything
//! unproven keeps the handler requirement with the same diagnostic.
//!
//! Most fixtures use Latin spellings (`itera ab`, `sit`, `varia`, `et`); the locale-specific
//! regression keeps its English surface to exercise pre-scan intrinsic effect classification.

use crate::locale::LocalePack;
use crate::test_support::{
    analyze_source_la, analyze_source_with_config, assert_rejects_with_issue_la,
};
use radix_target::Target;

const NEEDS_HANDLER: &str = "failable_call_requires_handler";

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_in_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn accepted_in_en(source: &str) {
    let result = analyze_in_en(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

/// Only the final read loses its proof; earlier reads must remain accepted.
fn final_at_needs_handler_in_en(source: &str) {
    let result = analyze_in_en(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert_eq!(errors.len(), 1, "diagnostics: {:?}", result.diagnostics);
    assert_eq!(
        errors[0].kind,
        crate::SemanticErrorKind::OperandTypesInvalid
    );
    assert_eq!(errors[0].issue(), Some(NEEDS_HANDLER));
    assert_eq!(
        usize::try_from(errors[0].span.start).expect("span offset fits"),
        source.rfind("xs.at(i)").expect("final read")
    );
}

fn accepted(source: &str) {
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejected(source: &str) {
    assert_rejects_with_issue_la(source, NEEDS_HANDLER);
}

/// A function over `params` whose body is `body`, returning the counter `n`.
fn int_fn(params: &str, body: &str) -> String {
    format!(
        "functio g(numerus a) → numerus {{ redde a }}\n\
         functio f({params}) → numerus {{\n    varia numerus n ← 0\n{body}\n    redde n\n}}"
    )
}

// ── at ────────────────────────────────────────────────────────────────────

#[test]
fn english_at_call_in_a_range_loop_preserves_the_parameter_length_proof() {
    accepted_in_en(
        "fn total(list<int> xs) → int {\n\
         mut int s ← 0\n\
         for range 0 ‥ xs.length() let i {\n\
             s ← s + xs.at(i)\n\
             s ← s + xs.at(i)\n\
         }\n\
         return s\n\
         }",
    );
}

#[test]
fn english_guarded_reads_survive_read_only_intrinsics() {
    accepted_in_en(
        "fn pick(list<int> xs, int i) → int {\n\
         if i ≺ 0 or i ≥ xs.length() { panic \"out of range\" }\n\
         let int first ← xs.at(i)\n\
         let int length ← xs.slice(i, xs.length()).length()\n\
         return first + xs.at(i) + length\n\
         }",
    );
}

#[test]
fn english_mutation_after_a_proven_read_requires_a_handler_again() {
    final_at_needs_handler_in_en(
        "fn pick(mut list<int> xs, int i) → int {\n\
         if i ≥ 0 and i ≺ xs.length() {\n\
             let int first ← xs.at(i)\n\
             xs.append(first)\n\
             return xs.at(i)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn english_user_call_after_a_proven_read_requires_a_handler_again() {
    final_at_needs_handler_in_en(
        "fn echo(int n) → int { return n }\n\
         fn pick(list<int> xs, int i) → int {\n\
         if i ≥ 0 and i ≺ xs.length() {\n\
             let int first ← xs.at(i)\n\
             let int echoed ← echo(first)\n\
             return xs.at(i)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn english_loop_prescan_does_not_exempt_a_mutating_intrinsic() {
    final_at_needs_handler_in_en(
        "fn total(mut list<int> xs) → int {\n\
         mut int s ← 0\n\
         for range 0 ‥ xs.length() let i {\n\
             s ← s + xs.at(i)\n\
             xs.append(1)\n\
         }\n\
         return s\n\
         }",
    );
}

#[test]
fn at_inside_a_range_loop_over_the_length_is_proven() {
    accepted(&int_fn(
        "lista<numerus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_inside_a_list_coordinate_loop_is_proven() {
    accepted(&int_fn(
        "lista<numerus> xs",
        "    itera ex xs apud [i] sit v { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_behind_a_two_sided_guard_is_proven() {
    accepted(&int_fn(
        "lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≺ xs.longitudo() { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_through_a_value_preserving_integer_conversion_is_proven() {
    accepted(&int_fn(
        "lista<numerus> xs, u8 i",
        "    si i ≺ xs.longitudo() {\n        sit u16 converted ← i ↦ u16\n        n ← xs.apud(converted)\n    }",
    ));
}

#[test]
fn a_defaulted_conversion_does_not_retain_the_source_length_bound() {
    rejected(&int_fn(
        "lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≺ xs.longitudo() {\n        sit u8 converted ← i ↦ u8 ⊥ 0\n        n ← xs.apud(converted)\n    }",
    ));
}

#[test]
fn wrapping_and_saturating_conversions_do_not_retain_source_bounds() {
    for target in ["modulus<u8>", "saturatus<u8>"] {
        rejected(&int_fn(
            "lista<numerus> xs, numerus i",
            &format!(
                "    si i ≥ 0 et i ≺ xs.longitudo() {{\n        n ← xs.apud(i ↦ {target})\n    }}"
            ),
        ));
    }
}

#[test]
fn at_without_a_fact_keeps_the_handler() {
    rejected(&int_fn(
        "lista<numerus> xs, numerus i",
        "    n ← xs.apud(i)",
    ));
    rejected(&int_fn("lista<numerus> xs", "    n ← xs.apud(0)"));
}

#[test]
fn at_with_half_a_proof_keeps_the_handler() {
    // No lower bound.
    rejected(&int_fn(
        "lista<numerus> xs, numerus i",
        "    si i ≺ xs.longitudo() { n ← xs.apud(i) }",
    ));
    // No upper bound.
    rejected(&int_fn(
        "lista<numerus> xs, numerus i",
        "    si i ≥ 0 { n ← xs.apud(i) }",
    ));
    // The index may equal the length.
    rejected(&int_fn(
        "lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≤ xs.longitudo() { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_one_past_the_length_keeps_the_handler() {
    rejected(&int_fn(
        "lista<numerus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.apud(i + 1) }",
    ));
}

#[test]
fn at_a_length_proven_for_another_list_keeps_the_handler() {
    rejected(&int_fn(
        "lista<numerus> xs, lista<numerus> ys",
        "    itera ab 0‥xs.longitudo() sit i { n ← ys.apud(i) }",
    ));
}

#[test]
fn a_provably_out_of_range_at_keeps_the_handler() {
    rejected(&int_fn(
        "lista<numerus> xs",
        "    itera ab 1…5 sit i { n ← xs.apud(i - 10) }",
    ));
}

#[test]
fn a_default_on_a_proven_at_is_still_accepted() {
    accepted(&int_fn(
        "lista<numerus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.apud(i) ⊥ 0 }",
    ));
}

#[test]
fn a_catch_handler_on_a_proven_at_is_still_accepted() {
    accepted(&int_fn(
        "lista<numerus> xs",
        "    itera ab 0‥xs.longitudo() sit i {\n        fac {\n            n ← xs.apud(i)\n        } cape err {\n            n ← 9\n        }\n    }",
    ));
}

// ── mutable lists ─────────────────────────────────────────────────────────

#[test]
fn at_on_a_mutable_list_with_a_live_fact_is_proven() {
    accepted(&int_fn(
        "varia lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≺ xs.longitudo() { n ← xs.apud(i) }",
    ));
}

#[test]
fn append_before_the_access_kills_the_length_fact() {
    rejected(&int_fn(
        "varia lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≺ xs.longitudo() {\n        xs.appende(1)\n        n ← xs.apud(i)\n    }",
    ));
}

#[test]
fn a_call_before_the_access_kills_the_length_fact() {
    rejected(&int_fn(
        "varia lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≺ xs.longitudo() {\n        n ← g(1)\n        n ← xs.apud(i)\n    }",
    ));
}

#[test]
fn a_mutating_call_inside_the_loop_body_keeps_the_handler() {
    rejected(&int_fn(
        "varia lista<numerus> xs",
        "    itera ab 0‥xs.longitudo() sit i {\n        n ← xs.apud(i)\n        xs.detrahe()\n    }",
    ));
}

// ── slice ─────────────────────────────────────────────────────────────────

#[test]
fn the_unit_slice_loop_over_a_list_is_proven() {
    accepted(&int_fn(
        "lista<numerus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.sectio(i, i + 1).longitudo() }",
    ));
}

#[test]
fn the_whole_and_the_tail_windows_are_proven() {
    accepted("functio f(textus s) → textus {\n    redde s.sectio(0, s.longitudo())\n}");
    accepted(&int_fn(
        "lista<numerus> xs",
        "    itera ab 0…xs.longitudo() sit i { n ← xs.sectio(i, xs.longitudo()).longitudo() }",
    ));
}

#[test]
fn a_variable_addend_proves_nothing() {
    rejected(&int_fn(
        "textus s, numerus b",
        "    itera ab 0‥s.longitudo() sit i { n ← s.sectio(i, i + b).longitudo() }",
    ));
}

#[test]
fn a_window_between_unrelated_bindings_keeps_the_handler() {
    rejected(&int_fn(
        "textus s, numerus a, numerus b",
        "    si a ≥ 0 et b ≥ 0 et a ≺ s.longitudo() et b ≺ s.longitudo() {\n        n ← s.sectio(a, b).longitudo()\n    }",
    ));
}

#[test]
fn unknown_endpoints_keep_the_handler() {
    rejected(&int_fn(
        "lista<numerus> xs, numerus a, numerus b",
        "    n ← xs.sectio(a, b).longitudo()",
    ));
}

#[test]
fn a_slice_on_a_mutable_list_after_append_keeps_the_handler() {
    accepted(&int_fn(
        "varia lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≺ xs.longitudo() { n ← xs.sectio(i, i + 1).longitudo() }",
    ));
    rejected(&int_fn(
        "varia lista<numerus> xs, numerus i",
        "    si i ≥ 0 et i ≺ xs.longitudo() {\n        xs.appende(1)\n        n ← xs.sectio(i, i + 1).longitudo()\n    }",
    ));
}

#[test]
fn a_provably_out_of_range_slice_keeps_the_handler() {
    rejected(&int_fn(
        "lista<numerus> xs",
        "    itera ab 5…9 sit i { n ← xs.sectio(i, i - 3).longitudo() }",
    ));
}

// ── the stem walk over a text ──────────────────────────────────────────────

#[test]
fn the_stem_walk_over_a_text_proves_the_unit_slice_before_a_store() {
    accepted(
        "functio f(textus s) → textus {\n\
         varia textus out ← \"\"\n\
         itera ab 0‥s.longitudo() sit i {\n\
             out ← out + s.sectio(i, i + 1)\n\
         }\n\
         redde out\n\
         }",
    );
}

#[test]
fn a_while_walk_with_only_the_upper_bound_keeps_the_handler() {
    rejected(&int_fn(
        "textus s",
        "    varia numerus i ← 0\n    dum i ≺ s.longitudo() {\n        n ← n + s.sectio(i, i + 1).longitudo()\n        i ← i + 1\n    }",
    ));
}

#[test]
fn a_loop_over_a_let_bound_text_proves_its_slice() {
    accepted(&int_fn(
        "textus c",
        "    sit textus table ← \"abcdef\"\n    itera ab 0‥table.longitudo() sit i {\n        n ← n + table.sectio(i, i + 1).longitudo()\n    }",
    ));
}

#[test]
fn a_loop_over_a_let_bound_length_proves_its_slice() {
    accepted(
        "functio f(textus s) → textus {\n\
         varia textus out ← \"\"\n\
         sit numerus size ← s.longitudo()\n\
         itera ab 0‥size sit i {\n\
             out ← out + s.sectio(i, i + 1)\n\
         }\n\
         redde out\n\
         }",
    );
}

// ── the map read is unchanged ─────────────────────────────────────────────
