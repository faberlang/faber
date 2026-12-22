//! Static interval proof discharge for failable list count methods:
//! `take` (`prima`), `take_last` (`ultima`), and `drop` (`omissa`).
//!
//! Each count method requires `0 ≼ k ≼ xs.length()`. When dominating guards,
//! loop bounds, literal zero, constant length lower bounds, or `size` witnesses
//! prove that interval against the receiver's live length, the handler
//! requirement (`DiagnosticId::FailableCallRequiresHandler` / `E1137`) is
//! discharged. Unproven, off-by-one, negative, wrong-list, or post-mutation
//! calls retain `E1137`.

use crate::locale::LocalePack;
use crate::test_support::{
    analyze_source_la, analyze_source_with_config, assert_rejects_with_id_la,
};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

const EN_METHODS: [&str; 3] = ["take", "take_last", "drop"];
const LA_METHODS: [&str; 3] = ["prima", "ultima", "omissa"];

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("installed en pack should load")
}

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    analyze_source_with_config(source, config)
}

fn accepted_en(source: &str) {
    let result = analyze_en(source);
    assert!(
        result.is_ok(),
        "expected acceptance, got diagnostics: {:?}\nsource:\n{source}",
        result.diagnostics
    );
}

fn rejected_en(source: &str) {
    let result = analyze_en(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .collect();
    assert!(
        errors
            .iter()
            .any(|err| err.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "expected FailableCallRequiresHandler, got: {:?}\nsource:\n{source}",
        result.diagnostics
    );
}

fn accepted_la(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected acceptance, got diagnostics: {:?}\nsource:\n{source}",
        result.diagnostics
    );
}

fn rejected_la(source: &str) {
    assert_rejects_with_id_la(source, DiagnosticId::FailableCallRequiresHandler);
}

// ── positive discharge ────────────────────────────────────────────────────

#[test]
fn two_sided_inclusive_and_strict_guards_discharge_all_count_methods() {
    for method in EN_METHODS {
        accepted_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if 0 ≼ k and k ≼ xs.length() {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        accepted_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if 0 ≼ k and k ≺ xs.length() {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        accepted_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if k ≼ xs.length() and k ≽ 0 {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        accepted_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if xs.length() ≽ k and 0 ≼ k {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
    }
    for method in LA_METHODS {
        accepted_la(&format!(
            "functio f(lista<signatus> xs, signatus k) → lista<signatus> {{\n\
             si 0 ≼ k et k ≼ xs.longitudo() {{\n\
                 redde xs.{method}(k)\n\
             }}\n\
             redde []\n\
             }}"
        ));
    }
}

#[test]
fn literal_zero_and_exact_length_always_discharge_all_count_methods() {
    for method in EN_METHODS {
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             return xs.{method}(0)\n\
             }}"
        ));
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             return xs.{method}(xs.length())\n\
             }}"
        ));
    }
}

#[test]
fn constant_count_under_length_lower_bound_guard_discharges_all_count_methods() {
    for method in EN_METHODS {
        // Direct >= guard matching exact constant and smaller constant.
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≽ 3 {{\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≽ 5 {{\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Strict > guard normalizes to >= k.
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≻ 2 {{\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Flipped operand order.
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if 3 ≼ xs.length() {{\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Diverging guard carries the negated lower bound into fallthrough.
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≺ 3 {{\n\
                 return []\n\
             }}\n\
             return xs.{method}(3)\n\
             }}"
        ));
        // Non-zero length proves k = 1.
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≢ 0 {{\n\
                 return xs.{method}(1)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Const binding compared against xs.length().
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             const signed K = 3\n\
             if xs.length() ≽ K {{\n\
                 return xs.{method}(K)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Assert narrows remaining statements in the block.
        accepted_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             assert xs.length() ≽ 3\n\
             return xs.{method}(3)\n\
             }}"
        ));
        // Short-circuit `and` carries min_length into the right conjunct.
        accepted_en(&format!(
            "fn f(list<signed> xs) → bool {{\n\
             return xs.length() ≽ 3 and xs.{method}(3).length() ≽ 0\n\
             }}"
        ));
    }
}

#[test]
fn size_param_and_size_witness_with_upper_bound_discharge_all_count_methods() {
    for method in EN_METHODS {
        // Generic `size` parameter has inherent lower bound `0`.
        accepted_en(&format!(
            "fn f<size K>(list<signed> xs) → list<signed> {{\n\
             if K ≼ xs.length() {{\n\
                 return xs.{method}(K)\n\
             }}\n\
             return []\n\
             }}"
        ));
        accepted_en(&format!(
            "fn f<size K>(list<signed> xs) → list<signed> {{\n\
             if K ≺ xs.length() {{\n\
                 return xs.{method}(K)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Local `let size k ← n` witness has inherent lower bound `0`.
        accepted_en(&format!(
            "fn f(list<signed> xs, signed n) → list<signed> {{\n\
             let size k ← n\n\
             if k ≼ xs.length() {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Unsigned integer parameter has inherent lower bound `0`.
        accepted_en(&format!(
            "fn f(list<signed> xs, u8 k) → list<signed> {{\n\
             if k ≼ xs.length() {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
    }
}

#[test]
fn range_loops_and_chained_read_only_count_calls_discharge() {
    for method in EN_METHODS {
        accepted_en(&format!(
            "fn f(list<signed> xs) → signed {{\n\
             mut signed total ← 0\n\
             for range 0 … xs.length() let k {{\n\
                 total ← total + xs.{method}(k).length()\n\
             }}\n\
             return total\n\
             }}"
        ));
    }
    // Calling take/take_last/drop does not mutate `xs`, so all three discharge under one guard.
    accepted_en(
        "fn f(list<signed> xs, signed k) → signed {\n\
         if 0 ≼ k and k ≼ xs.length() {\n\
             let list<signed> a ← xs.take(k)\n\
             let list<signed> b ← xs.take_last(k)\n\
             let list<signed> c ← xs.drop(k)\n\
             return a.length() + b.length() + c.length()\n\
         }\n\
         return 0\n\
         }",
    );
}

#[test]
fn authored_default_and_catch_remain_accepted_and_record_dead_default() {
    for method in EN_METHODS {
        let with_default = format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if 0 ≼ k and k ≼ xs.length() {{\n\
                 return xs.{method}(k) ⊥ []\n\
             }}\n\
             return []\n\
             }}"
        );
        let result = analyze_en(&with_default);
        assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
        assert_eq!(
            result.dead_call_defaults.len(),
            1,
            "proven {method} default should record dead_call_defaults"
        );
        accepted_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if 0 ≼ k and k ≼ xs.length() {{\n\
                 do {{ return xs.{method}(k) }} catch err {{ return [] }}\n\
             }}\n\
             return []\n\
             }}"
        ));
    }
}

// ── negative cases (E1137 retained) ───────────────────────────────────────

#[test]
fn missing_lower_or_upper_bound_retains_e1137() {
    for method in EN_METHODS {
        // Unproven bare call without handler.
        rejected_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             return xs.{method}(k)\n\
             }}"
        ));
        // Missing lower bound: `k` could be negative.
        rejected_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if k ≼ xs.length() {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Negative lower bound does not discharge.
        rejected_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if -1 ≼ k and k ≼ xs.length() {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Missing upper bound.
        rejected_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if 0 ≼ k {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Non-zero constant with no length guard.
        rejected_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             return xs.{method}(1)\n\
             }}"
        ));
        // Negative constant.
        rejected_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             return xs.{method}(-1)\n\
             }}"
        ));
        // Size parameter and size witness without upper bound still fail.
        rejected_en(&format!(
            "fn f<size K>(list<signed> xs) → list<signed> {{\n\
             return xs.{method}(K)\n\
             }}"
        ));
        rejected_en(&format!(
            "fn f(list<signed> xs, signed n) → list<signed> {{\n\
             let size k ← n\n\
             return xs.{method}(k)\n\
             }}"
        ));
    }
}

#[test]
fn off_by_one_and_wrong_list_guards_retain_e1137() {
    for method in EN_METHODS {
        // Symbolic off-by-one: `k ≼ xs.length() + 1`.
        rejected_en(&format!(
            "fn f(list<signed> xs, signed k) → list<signed> {{\n\
             if 0 ≼ k and k ≼ xs.length() + 1 {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Constant off-by-one: `xs.length() ≽ 2` does not prove `3`.
        rejected_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≽ 2 {{\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
        rejected_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≻ 1 {{\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Proof against another list `ys` does not cover `xs`.
        rejected_en(&format!(
            "fn f(list<signed> xs, list<signed> ys, signed k) → list<signed> {{\n\
             if 0 ≼ k and k ≼ ys.length() {{\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Guard inside a non-diverging `if` does not leak after the block.
        rejected_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≽ 3 {{\n\
                 let list<signed> ok ← xs.{method}(3)\n\
                 let signed ? ← ok.length()\n\
             }}\n\
             return xs.{method}(3)\n\
             }}"
        ));
        // Fact from `and` LHS does not leak past the expression.
        rejected_en(&format!(
            "fn f(list<signed> xs) → list<signed> {{\n\
             let bool check ← xs.length() ≽ 3 and xs.{method}(3).length() ≽ 0\n\
             if check {{\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
    }
}

#[test]
fn mutation_invalidates_symbolic_and_constant_length_proofs() {
    for method in EN_METHODS {
        // Appending invalidates `k ≼ xs.length()`.
        rejected_en(&format!(
            "fn f(mut list<signed> xs, signed k) → list<signed> {{\n\
             if 0 ≼ k and k ≼ xs.length() {{\n\
                 xs.append(1)\n\
                 return xs.{method}(k)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // Appending invalidates `xs.length() ≽ 3`.
        rejected_en(&format!(
            "fn f(mut list<signed> xs) → list<signed> {{\n\
             if xs.length() ≽ 3 {{\n\
                 xs.append(1)\n\
                 return xs.{method}(3)\n\
             }}\n\
             return []\n\
             }}"
        ));
        // User function call conservatively invalidates aliased list lengths.
        rejected_en(&format!(
            "fn touch(signed n) → signed {{ return n }}\n\
             fn f(list<signed> xs) → list<signed> {{\n\
             if xs.length() ≽ 3 {{\n\
                 let signed n ← touch(1)\n\
                 if n ≽ 0 {{\n\
                     return xs.{method}(3)\n\
                 }}\n\
             }}\n\
             return []\n\
             }}"
        ));
    }
    for method in LA_METHODS {
        rejected_la(&format!(
            "functio f(varia lista<signatus> xs, signatus k) → lista<signatus> {{\n\
             si 0 ≼ k et k ≼ xs.longitudo() {{\n\
                 xs.appende(1)\n\
                 redde xs.{method}(k)\n\
             }}\n\
             redde []\n\
             }}"
        ));
    }
}
