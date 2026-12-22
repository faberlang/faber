//! Regression tests for prior work:
//! 1. Union type-test narrowing (`⊨`/`⊭`) on `mut` bindings and struct/record
//!    field paths, with invalidation on reassignment, field mutation, and
//!    potentially writing calls.
//! 2. `assert` (`adfirma`) narrowing propagation on struct/record field paths
//!    (null probes, union type tests, and compound conjunctions), properly
//!    scoped to the enclosing block and invalidated on mutation/reassignment.
//! 3. Preservation of immutable-field narrowings across read-only intrinsics
//!    (`length()`, etc.) while still invalidating on mutating intrinsics and
//!    impure calls.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn en_pack() -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&path).expect("installed en pack should load")
}

fn en_error_ids(source: &str) -> Vec<Option<DiagnosticId>> {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(en_pack());
    let fixture = test_support::analyze_source_with_config(source, config);
    fixture
        .result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

fn assert_accepts_en(source: &str) {
    let ids = en_error_ids(source);
    assert!(ids.is_empty(), "expected no errors, got: {ids:?}");
}

fn assert_rejects_with_id_en(source: &str, expected: DiagnosticId) {
    let ids = en_error_ids(source);
    assert!(
        ids.contains(&Some(expected)),
        "expected {expected:?}, got: {ids:?}"
    );
}

fn errata_bonum(body: &str) -> String {
    format!(
        concat!(
            "genus Errata {{\n    sit textus nuntius\n}}\n\n",
            "genus Bonum {{\n    sit textus fructus\n}}\n\n",
            "{body}",
        ),
        body = body,
    )
}

// ---------------------------------------------------------------------------
// 1. Mutable binding union type-test narrowing (`⊨`/`⊭`)
// ---------------------------------------------------------------------------

#[test]
fn mut_binding_union_type_test_narrows_then_and_else() {
    assert_accepts_en(
        r#"
fn pick(signed ∪ string seed) → signed {
    mut signed ∪ string x ← seed
    if x ⊨ signed {
        return x + 1
    } else {
        return x.length()
    }
}
"#,
    );
}

#[test]
fn mut_binding_union_diverging_guard_narrows_continuation() {
    assert_accepts_en(
        r#"
fn pick(signed ∪ string seed) → signed {
    mut signed ∪ string x ← seed
    if x ⊭ signed {
        return 0
    }
    return x + 1
}
"#,
    );
}

#[test]
fn mut_binding_reassignment_inside_branch_invalidates_narrowing() {
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            r#"
functio f(Errata ∪ Bonum seed) → textus {
    varia Errata ∪ Bonum x ← copy seed
    si x ⊨ Errata {
        x ← copy seed
        redde x.nuntius
    }
    redde ""
}
"#,
        ),
        DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn mut_binding_reassignment_after_diverging_guard_invalidates_narrowing() {
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            r#"
functio f(Errata ∪ Bonum seed) → textus {
    varia Errata ∪ Bonum x ← copy seed
    si x ⊭ Errata {
        redde ""
    }
    x ← copy seed
    redde x.nuntius
}
"#,
        ),
        DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn mut_binding_self_reassignment_uses_narrowed_rhs_then_invalidates() {
    assert_accepts_en(
        r#"
fn bump(signed ∪ string seed) → signed {
    mut signed ∪ string x ← seed
    if x ⊨ signed {
        x ← x + 1
    }
    return 0
}
"#,
    );
    assert_rejects_with_id_en(
        r#"
fn bump_then_read(signed ∪ string seed) → signed {
    mut signed ∪ string x ← seed
    if x ⊨ signed {
        x ← x + 1
        return x + 1
    }
    return 0
}
"#,
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn mut_binding_repeated_asserts_reassignment_restores_full_declared_union() {
    assert_accepts_en(
        r#"
fn f(signed ∪ string ∪ bool seed) → signed {
    mut signed ∪ string ∪ bool x ← seed
    assert x ⊭ bool
    assert x ⊨ signed
    let signed a ← x + 1
    x ← true
    return a
}
"#,
    );
    assert_rejects_with_id_en(
        r#"
fn f(signed ∪ string ∪ bool seed) → signed {
    mut signed ∪ string ∪ bool x ← seed
    assert x ⊭ bool
    assert x ⊨ signed
    x ← true
    return x + 1
}
"#,
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

// ---------------------------------------------------------------------------
// 2. Struct-field and record-field union type-test narrowing
// ---------------------------------------------------------------------------

#[test]
fn struct_field_union_type_test_narrows_then_and_else_complement() {
    assert_accepts_en(
        r#"
class Box {
    let signed ∪ string v
}

fn read(Box b) → signed {
    if b.v ⊨ signed {
        return b.v + 1
    } else {
        return b.v.length()
    }
}
"#,
    );
}

#[test]
fn struct_field_nominal_union_type_test_and_negated_mirror() {
    test_support::assert_accepts_la(&errata_bonum(
        r#"
genus Holder {
    sit Errata ∪ Bonum item
}

functio pos(Holder h) → textus {
    si h.item ⊨ Errata {
        redde h.item.nuntius
    } secus {
        redde h.item.fructus
    }
}

functio neg(Holder h) → textus {
    si h.item ⊭ Errata {
        redde h.item.fructus
    } secus {
        redde h.item.nuntius
    }
}
"#,
    ));
}

#[test]
fn nested_immutable_field_chain_union_type_test_narrows_and_persists_after_guard() {
    assert_accepts_en(
        r#"
class Inner {
    let signed ∪ string v
}

class Outer {
    let Inner inner
}

fn branch(Outer a) → signed {
    if a.inner.v ⊨ signed {
        return a.inner.v + 1
    } else {
        return a.inner.v.length()
    }
}

fn guard(Outer a) → signed {
    if a.inner.v ⊭ signed {
        return 0
    }
    return a.inner.v + 1
}
"#,
    );
}

#[test]
fn record_field_union_type_test_narrows_in_branch_and_after_diverging_guard() {
    assert_accepts_en(
        r#"
fn read_record(signed ∪ string seed) → signed {
    let _ r ← { v ← seed }
    if r.v ⊭ signed {
        return 0
    }
    return r.v + 1
}
"#,
    );
}

#[test]
fn struct_field_mutation_in_branch_invalidates_union_narrowing() {
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            r#"
genus Box {
    varia Errata ∪ Bonum v
}

functio f(varia Box b, Errata ∪ Bonum seed) → textus {
    si b.v ⊨ Errata {
        b.v ← copy seed
        redde b.v.nuntius
    }
    redde ""
}
"#,
        ),
        DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn struct_root_reassignment_in_branch_invalidates_field_union_narrowing() {
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            r#"
genus Box {
    sit Errata ∪ Bonum v
}

functio f(Box a, Box other) → textus {
    varia Box b ← copy a
    si b.v ⊨ Errata {
        b ← copy other
        redde b.v.nuntius
    }
    redde ""
}
"#,
        ),
        DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn impure_call_in_branch_invalidates_mutable_field_union_narrowing() {
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            r#"
genus Box {
    varia Errata ∪ Bonum v
}

functio clobber(varia Box b, Errata ∪ Bonum seed) {
    b.v ← copy seed
}

functio f(varia Box b, Errata ∪ Bonum seed) → textus {
    si b.v ⊨ Errata {
        clobber(b, seed)
        redde b.v.nuntius
    }
    redde ""
}
"#,
        ),
        DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn struct_field_union_narrowing_does_not_leak_past_normal_join() {
    test_support::assert_rejects_with_id_la(
        &errata_bonum(
            r#"
genus Box {
    sit Errata ∪ Bonum v
}

functio f(Box b) → textus {
    si b.v ⊨ Errata {
        nota b.v.nuntius
    }
    redde b.v.nuntius
}
"#,
        ),
        DiagnosticId::UnionMemberNotCommon,
    );
}

// ---------------------------------------------------------------------------
// 3. `assert` narrowing on struct-field and record-field paths
// ---------------------------------------------------------------------------

#[test]
fn assert_struct_field_not_null_and_union_type_test_narrow_scope() {
    assert_accepts_en(
        r#"
class Box {
    let string ∪ none s
    let signed ∪ string v
}

fn read_s(Box b) → signed {
    assert b.s ≢ null
    return b.s.length()
}

fn read_v_pos(Box b) → signed {
    assert b.v ⊨ signed
    return b.v + 1
}

fn read_v_neg(Box b) → signed {
    assert b.v ⊭ signed
    return b.v.length()
}
"#,
    );
}

#[test]
fn assert_compound_field_conjunction_narrows_all_fields() {
    assert_accepts_en(
        r#"
class Pair {
    let string ∪ none s
    let string ∪ none t
}

fn both(Pair p) → signed {
    assert p.s ≢ null and p.t ≢ null
    return p.s.length() + p.t.length()
}
"#,
    );
}

#[test]
fn assert_nested_field_chain_narrows_sequentially() {
    assert_accepts_en(
        r#"
class Inner {
    let string ∪ none s
}

class Outer {
    let Inner ∪ none inner
}

fn nested(Outer a) → signed {
    assert a.inner ≢ null
    assert a.inner.s ≢ null
    return a.inner.s.length()
}
"#,
    );
}

#[test]
fn assert_field_narrowing_inside_if_tightens_and_unwinds_at_inner_block_exit() {
    assert_accepts_en(
        r#"
class Box {
    let signed ∪ string ∪ none v
}

fn tightened(Box b) → signed {
    if b.v ≢ null {
        assert b.v ⊨ signed
        return b.v + 1
    }
    return 0
}
"#,
    );
    assert_rejects_with_id_en(
        r#"
class Box {
    let signed ∪ string ∪ none v
}

fn unwound(Box b) → signed {
    if b.v ≢ null {
        {
            assert b.v ⊨ signed
            let signed n ← b.v + 1
        }
        return b.v + 1
    }
    return 0
}
"#,
        DiagnosticId::SemanticNumericOperandsRequired011,
    );
}

#[test]
fn assert_field_narrowing_does_not_leak_past_block_exit() {
    assert_rejects_with_id_en(
        r#"
class Box {
    let string ∪ none s
}

fn f(Box b) → signed {
    {
        assert b.s ≢ null
        let signed n ← b.s.length()
    }
    return b.s.length()
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn assert_field_narrowing_invalidated_by_field_mutation() {
    assert_rejects_with_id_en(
        r#"
class Box {
    mut string ∪ none s
}

fn f(Box b) → signed {
    assert b.s ≢ null
    b.s ← null
    return b.s.length()
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn assert_field_narrowing_invalidated_by_root_reassignment() {
    assert_rejects_with_id_en(
        r#"
class Box {
    let string ∪ none s
}

fn f(Box a, Box other) → signed {
    mut Box b ← copy a
    assert b.s ≢ null
    b ← copy other
    return b.s.length()
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn assert_field_narrowing_not_armed_when_condition_has_impure_call() {
    assert_rejects_with_id_en(
        r#"
class Box {
    let string ∪ none s
}

fn side_effect() → bool {
    return true
}

fn f(Box b) → signed {
    assert b.s ≢ null and side_effect()
    return b.s.length()
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

// ---------------------------------------------------------------------------
// 4. Immutable-field narrowing preserved across read-only intrinsics vs
//    invalidated by mutating/impure operations
// ---------------------------------------------------------------------------

#[test]
fn immutable_field_assert_preserved_across_read_only_intrinsics() {
    assert_accepts_en(
        r#"
class Box {
    let string ∪ none s
    let string label
}

fn f(Box b, list<signed> xs) → signed {
    assert b.s ≢ null
    let signed a ← xs.length()
    let signed c ← b.s.length()
    let signed d ← b.label.length()
    return a + c + d + b.s.length()
}
"#,
    );
}

#[test]
fn immutable_field_assert_preserved_across_loop_with_read_only_intrinsics() {
    assert_accepts_en(
        r#"
class Box {
    let string ∪ none s
}

fn f(Box b, list<signed> xs) → signed {
    assert b.s ≢ null
    mut signed total ← 0
    for from xs let x {
        total ← total + b.s.length() + xs.length() + x
    }
    return total + b.s.length()
}
"#,
    );
}

#[test]
fn immutable_field_assert_invalidated_by_mutating_intrinsic() {
    assert_rejects_with_id_en(
        r#"
class Box {
    let string ∪ none s
}

fn f(Box b, mut list<signed> xs) → signed {
    assert b.s ≢ null
    xs.append(1)
    return b.s.length()
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn immutable_field_assert_invalidated_by_impure_call() {
    assert_rejects_with_id_en(
        r#"
class Box {
    let string ∪ none s
}

fn side_effect() → signed {
    return 1
}

fn f(Box b) → signed {
    assert b.s ≢ null
    let signed n ← side_effect()
    return b.s.length() + n
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn immutable_field_assert_invalidated_by_loop_with_mutating_intrinsic() {
    assert_rejects_with_id_en(
        r#"
class Box {
    let string ∪ none s
}

fn f(Box b, mut list<signed> xs, list<signed> ys) → signed {
    assert b.s ≢ null
    for from ys let y {
        let signed n ← b.s.length()
        xs.append(y + n)
    }
    return 0
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn closure_inside_if_does_not_inherit_branch_field_narrowing() {
    test_support::assert_rejects_with_id_la(
        r#"
genus Box {
    varia textus ∪ nihil s
}

functio f(Box b) → signatus {
    si b.s ⊭ nihil {
        sit () → signatus h ← functio () → signatus {
            redde b.s.longitudo()
        }
        redde h()
    }
    redde 0
}
"#,
        DiagnosticId::OptionalReceiverRequiresChain,
    );
}
