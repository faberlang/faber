//! Failable list/text `at` (`apud`) and `slice` (`sectio`) discharge their
//! handler requirement (SEM011, `failable_call_requires_handler`) only when the
//! checker's interval facts prove the call stays inside its receiver (need
//! 5d3a8afd, slice 5). `at` needs `0 ≼ i < len`; `slice` needs the whole window
//! `0 ≼ start ≼ end ≼ len`, the empty window at the end included. Everything
//! unproven keeps the handler requirement with the same diagnostic.
//!
//! Most fixtures use Latin spellings (`itera ab`, `sit`, `varia`, `et`); the locale-specific
//! regression keeps its English surface to exercise pre-scan intrinsic effect classification.

use crate::locale::LocalePack;
use crate::test_support::{
    analyze_source_la, analyze_source_with_config, assert_rejects_with_id_la,
};
use radix_target::Target;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_in_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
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
    assert_eq!(
        errors[0].diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::FailableCallRequiresHandler)
    );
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
    assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
    );
}

/// A function over `params` whose body is `body`, returning the counter `n`.
fn int_fn(params: &str, body: &str) -> String {
    format!(
        "functio g(signatus a) → signatus {{ redde a }}\n\
         functio f({params}) → signatus {{\n    varia signatus n ← 0\n{body}\n    redde n\n}}"
    )
}

// ── at ────────────────────────────────────────────────────────────────────

#[test]
fn english_mutation_after_a_proven_read_requires_a_handler_again() {
    final_at_needs_handler_in_en(
        "fn pick(mut list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i ≺ xs.length() {\n\
             let signed first ← xs.at(i)\n\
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
        "fn echo(signed n) → signed { return n }\n\
         fn pick(list<signed> xs, signed i) → signed {\n\
         if i ≽ 0 and i ≺ xs.length() {\n\
             let signed first ← xs.at(i)\n\
             let signed echoed ← echo(first)\n\
             return xs.at(i)\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn english_loop_prescan_does_not_exempt_a_mutating_intrinsic() {
    final_at_needs_handler_in_en(
        "fn total(mut list<signed> xs) → signed {\n\
         mut signed s ← 0\n\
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
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_inside_a_list_coordinate_loop_is_proven() {
    accepted(&int_fn(
        "lista<signatus> xs",
        "    itera ex xs apud [i] sit v { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_behind_a_two_sided_guard_is_proven() {
    accepted(&int_fn(
        "lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_through_a_value_preserving_integer_conversion_is_proven() {
    accepted(&int_fn(
        "lista<signatus> xs, u8 i",
        "    si i ≺ xs.longitudo() {\n        sit u16 converted ← i ↦ u16\n        n ← xs.apud(converted)\n    }",
    ));
}

#[test]
fn a_defaulted_conversion_does_not_retain_the_source_length_bound() {
    rejected(&int_fn(
        "lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {\n        sit u8 converted ← i ↦ u8 ⊥ 0\n        n ← xs.apud(converted)\n    }",
    ));
}

#[test]
fn wrapping_and_saturating_conversions_do_not_retain_source_bounds() {
    for target in ["modulus<u8>", "saturatus<u8>"] {
        rejected(&int_fn(
            "lista<signatus> xs, signatus i",
            &format!(
                "    si i ≽ 0 et i ≺ xs.longitudo() {{\n        n ← xs.apud(i ↦ {target})\n    }}"
            ),
        ));
    }
}

#[test]
fn at_without_a_fact_keeps_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs, signatus i",
        "    n ← xs.apud(i)",
    ));
    rejected(&int_fn("lista<signatus> xs", "    n ← xs.apud(0)"));
}

#[test]
fn at_with_half_a_proof_keeps_the_handler() {
    // No lower bound.
    rejected(&int_fn(
        "lista<signatus> xs, signatus i",
        "    si i ≺ xs.longitudo() { n ← xs.apud(i) }",
    ));
    // No upper bound.
    rejected(&int_fn(
        "lista<signatus> xs, signatus i",
        "    si i ≽ 0 { n ← xs.apud(i) }",
    ));
    // The index may equal the length.
    rejected(&int_fn(
        "lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≼ xs.longitudo() { n ← xs.apud(i) }",
    ));
}

#[test]
fn at_one_past_the_length_keeps_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.apud(i + 1) }",
    ));
}

#[test]
fn at_a_length_proven_for_another_list_keeps_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs, lista<signatus> ys",
        "    itera ab 0‥xs.longitudo() sit i { n ← ys.apud(i) }",
    ));
}

#[test]
fn a_provably_out_of_range_at_keeps_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs",
        "    itera ab 1…5 sit i { n ← xs.apud(i - 10) }",
    ));
}

#[test]
fn a_default_on_a_proven_at_is_still_accepted() {
    accepted(&int_fn(
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.apud(i) ⊥ 0 }",
    ));
}

#[test]
fn a_catch_handler_on_a_proven_at_is_still_accepted() {
    accepted(&int_fn(
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i {\n        fac {\n            n ← xs.apud(i)\n        } cape err {\n            n ← 9\n        }\n    }",
    ));
}

// ── mutable lists ─────────────────────────────────────────────────────────

#[test]
fn at_on_a_mutable_list_with_a_live_fact_is_proven() {
    accepted(&int_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() { n ← xs.apud(i) }",
    ));
}

#[test]
fn append_before_the_access_kills_the_length_fact() {
    rejected(&int_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {\n        xs.appende(1)\n        n ← xs.apud(i)\n    }",
    ));
}

#[test]
fn a_call_before_the_access_kills_the_length_fact() {
    rejected(&int_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {\n        n ← g(1)\n        n ← xs.apud(i)\n    }",
    ));
}

#[test]
fn a_mutating_call_inside_the_loop_body_keeps_the_handler() {
    rejected(&int_fn(
        "varia lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i {\n        n ← xs.apud(i)\n        xs.detrahe()\n    }",
    ));
}

// ── slice ─────────────────────────────────────────────────────────────────

#[test]
fn the_unit_slice_loop_over_a_list_is_proven() {
    accepted(&int_fn(
        "lista<signatus> xs",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.sectio(i, i + 1).longitudo() }",
    ));
}

#[test]
fn the_whole_and_the_tail_windows_are_proven() {
    accepted("functio f(textus s) → textus {\n    redde s.sectio(0, s.longitudo())\n}");
    accepted(&int_fn(
        "lista<signatus> xs",
        "    itera ab 0…xs.longitudo() sit i { n ← xs.sectio(i, xs.longitudo()).longitudo() }",
    ));
}

#[test]
fn a_variable_addend_proves_nothing() {
    rejected(&int_fn(
        "lista<signatus> xs, signatus b",
        "    itera ab 0‥xs.longitudo() sit i { n ← xs.sectio(i, i + b).longitudo() }",
    ));
}

#[test]
fn a_window_between_unrelated_bindings_keeps_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs, signatus a, signatus b",
        "    si a ≽ 0 et b ≽ 0 et a ≺ xs.longitudo() et b ≺ xs.longitudo() {\n        n ← xs.sectio(a, b).longitudo()\n    }",
    ));
}

#[test]
fn unknown_endpoints_keep_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs, signatus a, signatus b",
        "    n ← xs.sectio(a, b).longitudo()",
    ));
}

#[test]
fn a_slice_on_a_mutable_list_after_append_keeps_the_handler() {
    accepted(&int_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() { n ← xs.sectio(i, i + 1).longitudo() }",
    ));
    rejected(&int_fn(
        "varia lista<signatus> xs, signatus i",
        "    si i ≽ 0 et i ≺ xs.longitudo() {\n        xs.appende(1)\n        n ← xs.sectio(i, i + 1).longitudo()\n    }",
    ));
}

#[test]
fn a_provably_out_of_range_slice_keeps_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs",
        "    itera ab 5…9 sit i { n ← xs.sectio(i, i - 3).longitudo() }",
    ));
}

// ── the stem walk over a text ──────────────────────────────────────────────

#[test]
fn a_while_walk_with_only_the_upper_bound_keeps_the_handler() {
    rejected(&int_fn(
        "lista<signatus> xs",
        "    varia signatus i ← 0\n    itera ∞ dum i ≺ xs.longitudo() {\n        n ← n + xs.sectio(i, i + 1).longitudo()\n        i ← i + 1\n    }",
    ));
}

#[test]
fn a_loop_over_a_let_bound_text_proves_its_slice() {
    accepted(&int_fn(
        "textus c",
        "    sit textus table ← \"abcdef\"\n    itera ab 0‥table.longitudo() sit i {\n        n ← n + table.sectio(i, i + 1).longitudo()\n    }",
    ));
}

// ── the map read is unchanged ─────────────────────────────────────────────

// ── pure user calls ───────────────────────────────────────────────────────

fn accepted_in_en(source: &str) {
    let result = analyze_in_en(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert!(errors.is_empty(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn pure_user_call_preserves_at_proof_in_english() {
    accepted_in_en(
        "fn bump(signed x) pure → signed { return x + 1 }\n\
         fn f(list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed ? ← bump(i)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn pure_user_call_preserves_mutable_index_and_list_length() {
    accepted_in_en(
        "fn bump(signed x) pure → signed { return x + 1 }\n\
         fn peek_len(list<signed> ys) pure → signed { return ys.length() }\n\
         fn f(mut list<signed> xs, mut signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed ? ← bump(i)\n\
                 let signed ? ← peek_len(xs)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn loop_calling_pure_helper_preserves_at_proof() {
    accepted_in_en(
        "fn bump(signed x) pure → signed { return x + 1 }\n\
         fn total(mut list<signed> xs) → signed {\n\
             mut signed s ← 0\n\
             for range 0 ‥ xs.length() let i {\n\
                 s ← s + bump(xs.at(i))\n\
             }\n\
             return s\n\
         }",
    );
}

#[test]
fn short_circuit_guard_with_pure_call_preserves_at_proof() {
    accepted_in_en(
        "fn positive(signed x) pure → bool { return x ≻ 0 }\n\
         fn f(list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() and positive(i) {\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn pure_readonly_method_preserves_at_proof_straight_line_and_loop() {
    accepted_in_en(
        "class Offset {\n\
             let signed delta\n\
             fn shift(signed x) pure readonly → signed { return x + self.delta }\n\
         }\n\
         fn pick(Offset o, mut list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed ? ← o.shift(i)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }\n\
         fn total(Offset o, mut list<signed> xs) → signed {\n\
             mut signed s ← 0\n\
             for range 0 ‥ xs.length() let i {\n\
                 s ← s + o.shift(xs.at(i))\n\
             }\n\
             return s\n\
         }",
    );
}

#[test]
fn pure_function_value_preserves_at_proof_and_impure_invalidates() {
    accepted_in_en(
        "fn pick(list<signed> xs, signed i, (signed) pure → signed step) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed ? ← step(i)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
    final_at_needs_handler_in_en(
        "fn pick(list<signed> xs, signed i, (signed) → signed step) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 let signed ? ← step(first)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn pure_non_readonly_method_invalidates_at_proof() {
    final_at_needs_handler_in_en(
        "class Holder {\n\
             mut list<signed> items\n\
             fn grow() pure → signed {\n\
                 self.items.append(1)\n\
                 return 0\n\
             }\n\
         }\n\
         fn pick(mut Holder h, signed i) → signed {\n\
             let list<signed> xs ← h.items\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 let signed ? ← h.grow()\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn pure_call_with_mut_list_param_invalidates_at_proof() {
    final_at_needs_handler_in_en(
        "fn push_pure(mut list<signed> ys) pure → void { ys.append(1) }\n\
         fn pick(mut list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 push_pure(mut xs)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
    final_at_needs_handler_in_en(
        "fn push_pure(mut list<signed> ys) pure → void { ys.append(1) }\n\
         fn total(mut list<signed> xs) → signed {\n\
             mut signed s ← 0\n\
             for range 0 ‥ xs.length() let i {\n\
                 s ← s + xs.at(i)\n\
                 push_pure(mut xs)\n\
             }\n\
             return s\n\
         }",
    );
}

#[test]
fn pure_call_with_mut_index_param_invalidates_at_proof() {
    final_at_needs_handler_in_en(
        "fn inc(mut signed x) pure → void { x ↑ }\n\
         fn pick(list<signed> xs, mut signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 inc(mut i)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn pure_call_with_own_list_param_invalidates_at_proof() {
    final_at_needs_handler_in_en(
        "fn consume(own list<signed> ys) pure → void { ys.append(1) }\n\
         fn pick(mut list<signed> xs, signed i) → signed {\n\
             mut list<signed> alias ← xs\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 consume(own alias)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn pure_call_with_impure_argument_invalidates_at_proof() {
    final_at_needs_handler_in_en(
        "fn bump(signed x) pure → signed { return x + 1 }\n\
         fn impure_push(mut list<signed> ys) → signed {\n\
             ys.append(1)\n\
             return 0\n\
         }\n\
         fn pick(mut list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 let signed ? ← bump(impure_push(mut xs))\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
    final_at_needs_handler_in_en(
        "fn bump(signed x) pure → signed { return x + 1 }\n\
         fn impure_push(mut list<signed> ys) → signed {\n\
             ys.append(1)\n\
             return 0\n\
         }\n\
         fn total(mut list<signed> xs) → signed {\n\
             mut signed s ← 0\n\
             for range 0 ‥ xs.length() let i {\n\
                 s ← s + xs.at(i)\n\
                 let signed ? ← bump(impure_push(mut xs))\n\
             }\n\
             return s\n\
         }",
    );
}

#[test]
fn loop_calling_impure_helper_invalidates_at_proof() {
    final_at_needs_handler_in_en(
        "fn echo(signed x) → signed { return x }\n\
         fn total(list<signed> xs) → signed {\n\
             mut signed s ← 0\n\
             for range 0 ‥ xs.length() let i {\n\
                 let signed ? ← echo(i)\n\
                 s ← s + xs.at(i)\n\
             }\n\
             return s\n\
         }",
    );
}

#[test]
fn pure_capturing_closure_and_callable_field_preserve_at_proof() {
    accepted_in_en(
        "class Hooks {\n\
             let (signed) pure → signed cb\n\
         }\n\
         fn pick(Hooks h, mut list<signed> xs, signed i, signed k) → signed {\n\
             let (signed) capture pure → signed step ← fn (signed x) capture pure → signed ∴ x + k\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed ? ← step(i)\n\
                 let signed ? ← h.cb(i)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
    final_at_needs_handler_in_en(
        "class Hooks {\n\
             let (signed) → signed cb\n\
         }\n\
         fn pick(Hooks h, list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 let signed ? ← h.cb(first)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn pure_readonly_interface_method_preserves_and_pure_non_readonly_invalidates() {
    accepted_in_en(
        "interface Reader {\n\
             fn map(signed x) pure readonly → signed\n\
         }\n\
         fn pick(Reader r, mut list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed ? ← r.map(i)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
    final_at_needs_handler_in_en(
        "interface Mutator {\n\
             fn step(signed x) pure → signed\n\
         }\n\
         fn pick(Mutator m, list<signed> xs, signed i) → signed {\n\
             if i ≽ 0 and i ≺ xs.length() {\n\
                 let signed first ← xs.at(i)\n\
                 let signed ? ← m.step(first)\n\
                 return xs.at(i)\n\
             }\n\
             return 0\n\
         }",
    );
}

#[test]
fn string_and_ascii_literals_and_consts_seed_exact_length() {
    accepted(
        "fixum textus K = \"hello\"\n\
         functio f() → textus {\n\
             sit textus s ← \"hello\"\n\
             sit ascii a ← 'hello'\n\
             sit textus[1] ch ← s.apud(4)\n\
             sit ascii[1] ach ← a.apud(4)\n\
             sit textus p1 ← s.sectio(2, 5)\n\
             sit textus p2 ← s.sectio(2, s.longitudo())\n\
             sit ascii<magnitudo 4> p3 ← a.sectio(1, 5)\n\
             sit ascii<magnitudo 4> p4 ← a.sectio(1, a.longitudo())\n\
             sit textus p5 ← K.sectio(0, 5)\n\
             sit textus p6 ← K.sectio(2, K.longitudo())\n\
             si ch ≡ \"o\" et ach ≡ 'o' et p3 ≡ p4 {\n\
                 redde p1 + p2 + p5 + p6\n\
             }\n\
             redde p1\n\
         }",
    );
    rejected(
        "functio bad() → textus {\n\
             sit textus s ← \"hi\"\n\
             redde s.sectio(0, 3)\n\
         }",
    );
    rejected(
        "functio bad_at() → ascii[1] {\n\
             sit ascii a ← 'hi'\n\
             redde a.apud(2)\n\
         }",
    );
}

#[test]
fn slice_output_length_seeding_proves_nested_slice_and_length_call() {
    accepted(
        "functio f(textus s, signatus i) → textus {\n\
             si s.longitudo() ≽ 5 {\n\
                 sit textus sub ← s.sectio(0, 3)\n\
                 sit textus inner ← sub.sectio(0, 3)\n\
                 sit textus[1] ch ← sub.apud(2)\n\
                 sit signatus n ← s.sectio(0, 3).longitudo()\n\
                 sit textus exact ← s.sectio(0, n)\n\
                 si i ≽ 0 et i + 2 ≼ s.longitudo() {\n\
                     sit textus win ← s.sectio(i, i + 2)\n\
                     si ch ≡ \"x\" {\n\
                         redde inner + exact + win.sectio(0, 2)\n\
                     }\n\
                     redde inner + exact + win.sectio(0, 2)\n\
                 }\n\
                 redde inner + exact\n\
             }\n\
             redde \"\"\n\
         }",
    );
    rejected(
        "functio bad(textus s) → textus {\n\
             si s.longitudo() ≽ 5 {\n\
                 sit textus sub ← s.sectio(0, 3)\n\
                 redde sub.sectio(0, 4)\n\
             }\n\
             redde \"\"\n\
         }",
    );
}

#[test]
fn string_predicate_guards_discharge_literal_and_binding_slices() {
    accepted_in_en(
        "fn strip_lit(string line) → string {\n\
             if line.starts_with(\"::\") {\n\
                 return line.slice(2, line.length())\n\
             }\n\
             return line\n\
         }\n\
         fn strip_negated(string line) → string {\n\
             if ¬line.starts_with(\"::\") {\n\
                 return line\n\
             }\n\
             return line.slice(2, line.length())\n\
         }\n\
         fn strip_suffix(string line) → string {\n\
             if line.ends_with(\".fab\") {\n\
                 return line.slice(0, line.length() - 4)\n\
             }\n\
             return line\n\
         }\n\
         fn take_prefix_after_contains(string line) → string {\n\
             if line.contains(\"abc\") {\n\
                 return line.slice(0, 3)\n\
             }\n\
             return \"\"\n\
         }\n\
         fn strip_binding_prefix(string line, string prefix) → string {\n\
             if line.starts_with(prefix) {\n\
                 return line.slice(prefix.length(), line.length())\n\
             }\n\
             return line\n\
         }",
    );
    rejected(
        "functio mutated_after_guard(varia textus line, textus prefix) → textus {\n\
             si line.initium(prefix) {\n\
                 line ← \"\"\n\
                 redde line.sectio(prefix.longitudo(), line.longitudo())\n\
             }\n\
             redde line\n\
         }",
    );
}

#[test]
fn find_non_null_guard_proves_before_and_after_slices() {
    accepted_in_en(
        "fn split_once(string s) → string {\n\
             let _ idx ← s.find(\"::\")\n\
             if idx ≢ null {\n\
                 let _ before ← s.slice(0, idx)\n\
                 let _ after ← s.slice(idx + 2, s.length())\n\
                 return before + after\n\
             }\n\
             return s\n\
         }\n\
         fn split_early_return(string s) → string {\n\
             let _ idx ← s.find(\"::\")\n\
             if idx ≡ null {\n\
                 return s\n\
             }\n\
             return s.slice(0, idx) + s.slice(idx + 2, s.length())\n\
         }\n\
         fn split_from(string s, signed off) → string {\n\
             let _ idx ← s.find(\"::\", off)\n\
             if idx ≢ null {\n\
                 return s.slice(0, idx) + s.slice(idx + 2, s.length())\n\
             }\n\
             return s\n\
         }",
    );
    rejected(
        "functio invalidated_haystack(varia textus s) → textus {\n\
             sit _ idx ← s.reperi(\"::\")\n\
             s ← \"\"\n\
             si idx ≢ nulla {\n\
                 redde s.sectio(0, idx)\n\
             }\n\
             redde s\n\
         }",
    );
    rejected(
        "functio invalidated_idx(textus s) → textus {\n\
             varia _ idx ← s.reperi(\"::\")\n\
             idx ← 0\n\
             si idx ≢ nulla {\n\
                 redde s.sectio(0, idx)\n\
             }\n\
             redde s\n\
         }",
    );
}

#[test]
fn shape_obligations_record_proven_slices_ats_and_suffix_slices() {
    let source = "functio f(textus s, signatus k) → textus {\n\
                      si s.initium(\"::\") {\n\
                          sit textus head ← s.sectio(0, 2)\n\
                          sit textus tail ← s.sectio(2, s.longitudo())\n\
                          sit textus[1] ch ← s.apud(0)\n\
                          sit textus fallback_tail ← s.sectio(k, s.longitudo()) ⊥ \"\"\n\
                          sit textus fallback_mid ← s.sectio(k, k + 2) ⊥ \"\"\n\
                          sit textus[1] fallback_ch ← s.apud(k) ⊥ \" \"\n\
                          si ch ≡ fallback_ch {\n\
                              redde head + tail + fallback_tail + fallback_mid\n\
                          }\n\
                          redde head + tail + fallback_tail + fallback_mid\n\
                      }\n\
                      redde \"\"\n\
                  }";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    assert_eq!(
        result.shape_obligations.proven_slices.len(),
        2,
        "proven_slices should record proven head and tail slices: {:?}",
        result.shape_obligations.proven_slices
    );
    assert_eq!(
        result.shape_obligations.proven_ats.len(),
        1,
        "proven_ats should record proven s.apud(0): {:?}",
        result.shape_obligations.proven_ats
    );
    assert_eq!(
        result.shape_obligations.suffix_slices.len(),
        2,
        "suffix_slices should record both proven and fallback s.sectio(_, s.longitudo()): {:?}",
        result.shape_obligations.suffix_slices
    );
}

#[test]
fn bounded_exact_length_string_and_ascii_discharge_slices_without_fallback() {
    let source = "functio tail_lit(textus[6] s) → textus[3] { redde s.sectio(3, 6) }\n\
                  functio tail_len(textus[6] s) → textus[3] { redde s.sectio(3, s.longitudo()) }\n\
                  functio ascii_lit(ascii[6] a) → ascii[4] { redde a.sectio(2, 6) }\n\
                  functio ascii_len(ascii[6] a) → ascii[4] { redde a.sectio(2, a.longitudo()) }\n\
                  incipit {\n\
                      sit textus[6] s ← \"abcdef\"\n\
                      sit ascii[6] a ← 'abcdef'\n\
                      nota tail_lit(s), tail_len(s), ascii_lit(a), ascii_len(a)\n\
                  }";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    assert_eq!(
        result.shape_obligations.proven_slices.len(),
        4,
        "all 4 bounded exact-length slices should prove in range: {:?}",
        result.shape_obligations.proven_slices
    );
    assert_eq!(
        result.shape_obligations.suffix_slices.len(),
        2,
        "length()-ended slices should record suffix_slices: {:?}",
        result.shape_obligations.suffix_slices
    );
}
