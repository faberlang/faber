//! Loop shape rule (`E1192` / `loop_collection_shape_change`): inside a loop
//! over a collection `X`, reject shape/order-changing methods (including
//! `insert` and `swap`), sink-into writes, potentially growing map/ledger
//! bracket stores (`m[k] ← v`), and mutations through tracked direct local
//! aliases. Preserve in-place list element writes (`xs[i] ← v`), proven
//! existing-key map updates (`for from m at [k]`, `for ref m let k`), and
//! independent `copy` bindings.

use crate::test_support;
use radix_diagnostics::DiagnosticId;

fn analyze_en(source: &str) -> test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    test_support::analyze_source_with_config(source, config)
}

fn rejects_en(source: &str) -> crate::error::SemanticError {
    let result = analyze_en(source);
    result
        .diagnostics
        .iter()
        .find(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::LoopCollectionShapeChange))
        .cloned()
        .unwrap_or_else(|| {
            panic!(
                "expected E1192 (LoopCollectionShapeChange) for:\n{source}\ngot: {:?}",
                result.diagnostics
            )
        })
}

fn rejects_en_with(source: &str, expected_binding: &str, expected_method: &str) {
    let err = rejects_en(source);
    let binding = err
        .args
        .iter()
        .find(|arg| arg.name == "binding")
        .map(|arg| arg.value.as_str());
    let method = err
        .args
        .iter()
        .find(|arg| arg.name == "method")
        .map(|arg| arg.value.as_str());
    assert_eq!(binding, Some(expected_binding), "args: {:?}", err.args);
    assert_eq!(method, Some(expected_method), "args: {:?}", err.args);
}

fn accepts_en(source: &str) {
    let result = analyze_en(source);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::error::SemanticError::is_error),
        "expected no error, got: {:?}",
        result.diagnostics
    );
}

// ---------------------------------------------------------------------------
// Existing sink methods
// ---------------------------------------------------------------------------

#[test]
fn sink_method_in_loop_over_same_list_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    for from xs let x {\n        xs.sink(x)\n    }\n}",
        "xs",
        "sink",
    );
}

#[test]
fn sink_method_in_loop_over_same_set_is_rejected() {
    rejects_en_with(
        "main {\n    mut set<signed> ys ← []\n    for from ys let x {\n        ys.sink(x)\n    }\n}",
        "ys",
        "sink",
    );
}

#[test]
fn sink_method_on_a_different_collection_in_loop_is_accepted() {
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← []\n    for from xs let x {\n        ys.sink(x)\n    }\n}",
    );
}

// ---------------------------------------------------------------------------
// List insert and swap
// ---------------------------------------------------------------------------

#[test]
fn list_insert_in_loop_over_same_list_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    for from xs let x {\n        xs.insert(0, x)\n    }\n}",
        "xs",
        "insert",
    );
}

#[test]
fn list_swap_in_loop_over_same_list_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    for from xs let x {\n        xs.swap(0, 1)\n    }\n}",
        "xs",
        "swap",
    );
}

#[test]
fn list_insert_and_swap_on_different_list_in_loop_are_accepted() {
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    for from xs let x {\n        ys.insert(0, x)\n        ys.swap(0, 1)\n    }\n}",
    );
}

#[test]
fn list_element_bracket_write_in_loop_is_accepted() {
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    for from xs at [i] let x {\n        xs[i] ← x + 1\n    }\n}",
    );
}

// ---------------------------------------------------------------------------
// Map and ledger bracket-store growth vs proven existing-key updates
// ---------------------------------------------------------------------------

#[test]
fn map_bracket_store_with_new_key_in_for_from_is_rejected() {
    rejects_en_with(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    for from m let v {\n        m[\"b\"] ← v\n    }\n}",
        "m",
        "[] ←",
    );
}

#[test]
fn map_bracket_store_with_non_loop_key_in_at_loop_is_rejected() {
    rejects_en_with(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    let string other ← \"b\"\n    for from m at [k] let v {\n        m[other] ← v\n    }\n}",
        "m",
        "[] ←",
    );
}

#[test]
fn map_bracket_store_with_new_key_in_for_ref_is_rejected() {
    rejects_en_with(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    for ref m let k {\n        m[\"b\"] ← 1\n    }\n}",
        "m",
        "[] ←",
    );
}

#[test]
fn map_bracket_store_with_reassigned_key_copy_is_rejected() {
    rejects_en_with(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    for from m at [k] let v {\n        mut string key ← k\n        key ← \"b\"\n        m[key] ← v\n    }\n}",
        "m",
        "[] ←",
    );
}

#[test]
fn map_conversion_bracket_store_with_new_key_is_rejected() {
    rejects_en_with(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    for from m let v {\n        m[\"b\"] ↤ \"2\" ⊥ 0\n    }\n}",
        "m",
        "[] ↤",
    );
}

#[test]
fn ledger_bracket_store_with_new_key_is_rejected() {
    rejects_en_with(
        "main {\n    mut ledger<string, signed> m ← empty\n    m[\"a\"] ← 1\n    for from m let v {\n        m[\"b\"] ← v\n    }\n}",
        "m",
        "[] ←",
    );
}

#[test]
fn map_bracket_store_using_loop_coordinate_key_is_accepted() {
    accepts_en(
        "main {\n    mut map<string, signed> m ← { \"a\": 1, \"b\": 2 }\n    for from m at [k] let v {\n        m[k] ← v * 10\n    }\n}",
    );
}

#[test]
fn map_bracket_store_using_immutable_for_ref_key_is_accepted() {
    accepts_en(
        "main {\n    mut map<string, signed> m ← { \"a\": 1, \"b\": 2 }\n    for ref m let k {\n        m[k] ← 99\n    }\n}",
    );
}

#[test]
fn composite_tuple_key_existing_update_is_accepted() {
    accepts_en(
        "main {\n    mut map<tuple<string, signed>, signed> sales ← empty\n    sales[[\"east\", 2024]] ← 5\n    for from sales at [region, year] let amount {\n        sales[[region, year]] ← amount + 1\n    }\n}",
    );
    accepts_en(
        "main {\n    mut map<tuple<string>, signed> single ← empty\n    single[[\"east\"]] ← 5\n    for from single at [region] let amount {\n        single[[region]] ← amount + 1\n    }\n}",
    );
}

#[test]
fn composite_tuple_key_mismatched_or_swapped_store_is_rejected() {
    rejects_en_with(
        "main {\n    mut map<tuple<string, signed>, signed> sales ← empty\n    sales[[\"east\", 2024]] ← 5\n    for from sales at [region, year] let amount {\n        sales[[\"other\", year]] ← amount + 1\n    }\n}",
        "sales",
        "[] ←",
    );
    rejects_en_with(
        "main {\n    mut map<tuple<string, string>, signed> pairs ← empty\n    pairs[[\"a\", \"b\"]] ← 1\n    for from pairs at [first, second] let value {\n        pairs[[second, first]] ← value + 1\n    }\n}",
        "pairs",
        "[] ←",
    );
}

#[test]
fn map_bracket_store_into_different_map_is_accepted() {
    accepts_en(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    mut map<string, signed> other ← empty\n    for from m let v {\n        other[\"b\"] ← v\n    }\n}",
    );
}

#[test]
fn nested_map_loops_reject_cross_map_key_and_accept_own_key() {
    rejects_en_with(
        "main {\n    mut map<string, signed> m1 ← { \"a\": 1 }\n    mut map<string, signed> m2 ← { \"b\": 2 }\n    for from m1 at [k] let v {\n        for from m2 let w {\n            m2[k] ← w\n        }\n    }\n}",
        "m2",
        "[] ←",
    );
    accepts_en(
        "main {\n    mut map<string, signed> m1 ← { \"a\": 1 }\n    mut map<string, signed> m2 ← { \"b\": 2 }\n    for from m1 at [k] let v {\n        for from m2 at [k2] let w {\n            m1[k] ← v + 1\n            m2[k2] ← w + 1\n        }\n    }\n}",
    );
}

// ---------------------------------------------------------------------------
// Tracked direct local aliases (both directions, chains, reassignments, copy)
// ---------------------------------------------------------------------------

#[test]
fn mutating_direct_mut_alias_in_loop_over_original_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← xs\n    for from xs let x {\n        ys.append(x)\n    }\n}",
        "xs",
        "append",
    );
}

#[test]
fn insert_and_swap_and_sink_into_through_alias_are_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← xs\n    for from xs let x {\n        ys.insert(0, x)\n    }\n}",
        "xs",
        "insert",
    );
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← xs\n    for from xs let x {\n        ys.swap(0, 1)\n    }\n}",
        "xs",
        "swap",
    );
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← xs\n    for from xs let x {\n        ys ⇇ x\n    }\n}",
        "xs",
        "sink",
    );
}

#[test]
fn mutating_original_in_loop_over_let_or_ref_alias_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    let list<signed> ys ← xs\n    for from ys let x {\n        xs.append(x)\n    }\n}",
        "ys",
        "append",
    );
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    ref list<signed> ys ← xs\n    for from ys let x {\n        xs.append(x)\n    }\n}",
        "ys",
        "append",
    );
}

#[test]
fn transitive_alias_chain_mutation_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> a ← [1, 2, 3]\n    mut list<signed> b ← a\n    mut list<signed> c ← b\n    for from a let x {\n        c.append(x)\n    }\n}",
        "a",
        "append",
    );
}

#[test]
fn alias_declared_inside_loop_body_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    for from xs let x {\n        mut list<signed> ys ← xs\n        ys.append(x)\n    }\n}",
        "xs",
        "append",
    );
}

#[test]
fn map_bracket_store_through_alias_is_rejected_and_proven_key_update_is_accepted() {
    rejects_en_with(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    mut map<string, signed> alias ← m\n    for from m let v {\n        alias[\"b\"] ← v\n    }\n}",
        "m",
        "[] ←",
    );
    rejects_en_with(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    mut map<string, signed> alias ← m\n    for from alias let v {\n        m[\"b\"] ← v\n    }\n}",
        "alias",
        "[] ←",
    );
    accepts_en(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    mut map<string, signed> alias ← m\n    for from m at [k] let v {\n        alias[k] ← v + 1\n    }\n}",
    );
}

#[test]
fn realiasing_after_copy_or_conditionally_or_on_backedge_is_rejected() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← copy xs\n    ys ← xs\n    for from xs let x {\n        ys.append(x)\n    }\n}",
        "xs",
        "append",
    );
    rejects_en_with(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    if flag {\n        ys ← xs\n    }\n    for from xs let x {\n        ys.append(x)\n    }\n}\nmain {}",
        "xs",
        "append",
    );
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    for from xs let x {\n        ys.append(x)\n        ys ← xs\n    }\n}",
        "xs",
        "append",
    );
}

#[test]
fn independent_copy_binding_is_not_treated_as_alias() {
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← copy xs\n    for from xs let x {\n        ys.append(x)\n    }\n}",
    );
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← copy xs\n    for from ys let x {\n        xs.append(x)\n    }\n}",
    );
    accepts_en(
        "main {\n    mut map<string, signed> m ← { \"a\": 1 }\n    mut map<string, signed> dup ← copy m\n    for from m let v {\n        dup[\"b\"] ← v\n    }\n}",
    );
}

#[test]
fn match_arm_alias_assignment_does_not_leak_into_sibling_arm() {
    // False-positive leakage: an alias assignment in the first arm must not
    // make a later arm's nested loop see `ys` as an alias of the walked
    // collection. Mirror of if/else incoming-restore before the fallthrough.
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    match flag {\n        case true {\n            ys ← xs\n        }\n        case false {\n            for from xs let x {\n                ys.append(x)\n            }\n        }\n    }\n}\nmain {}",
    );
    accepts_en(
        "fn probe(signed n) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    switch n {\n        case 1 {\n            ys ← xs\n        }\n        case 2 {\n            for from xs let x {\n                ys.append(x)\n            }\n        }\n        default {}\n    }\n}\nmain {}",
    );
}

#[test]
fn match_arm_clearing_reassignment_does_not_erase_sibling_alias() {
    // False-negative leakage: clearing the alias in one arm must not drop the
    // may-alias fact kept by another arm past the match/switch join.
    rejects_en_with(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    match flag {\n        case true {\n            ys ← other\n        }\n        case false {}\n    }\n    for from xs let x {\n        ys.append(x)\n    }\n}\nmain {}",
        "xs",
        "append",
    );
    rejects_en_with(
        "fn probe(signed n) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    switch n {\n        case 1 {\n            ys ← other\n        }\n        case 2 {}\n        default {}\n    }\n    for from xs let x {\n        ys.append(x)\n    }\n}\nmain {}",
        "xs",
        "append",
    );
    // Open switch without default: a value outside the listed cases runs no
    // arm, so the incoming may-alias must survive as an implicit fallthrough.
    rejects_en_with(
        "fn probe(signed n) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    switch n {\n        case 1 {\n            ys ← other\n        }\n    }\n    for from xs let x {\n        ys.append(x)\n    }\n}\nmain {}",
        "xs",
        "append",
    );
}

#[test]
fn total_enum_match_clearing_alias_in_every_arm_drops_may_alias() {
    // Exhaustive enum match (all variants, no catch-all) that clears the
    // incoming alias on every arm must not seed the join with that alias —
    // coverage needs the enum→variants map, not an empty default.
    accepts_en(
        "enum Color { red, green, blue }\nfn probe(Color c) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    match c {\n        case red {\n            ys ← other\n        }\n        case green {\n            ys ← other\n        }\n        case blue {\n            ys ← other\n        }\n    }\n    for from xs let x {\n        ys.append(x)\n    }\n}\nmain {}",
    );
    accepts_en(
        "enum Color { red, green, blue }\nfn probe(Color c) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    switch c {\n        case red {\n            ys ← other\n        }\n        case green {\n            ys ← other\n        }\n        case blue {\n            ys ← other\n        }\n    }\n    for from xs let x {\n        ys.append(x)\n    }\n}\nmain {}",
    );
}

#[test]
fn total_family_union_match_clearing_alias_in_every_arm_drops_may_alias() {
    // Exhaustive union match using a family pattern (`record`) must compute
    // coverage after pattern resolution so clearing `ys` on every arm drops
    // the incoming alias instead of seeding the no-match path.
    accepts_en(
        "fn probe(record<x: signed> ∪ signed value) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    match value {\n        case record as r { ys ← other }\n        case signed { ys ← other }\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
    );
    // Non-total match that clears `ys` only in the `record` arm still has an
    // uncovered `int` path, so the incoming may-alias must survive.
    rejects_en_with(
        "fn probe(record<x: signed> ∪ signed value) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    match value {\n        case record as r { ys ← other }\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
        "xs",
        "append",
    );
}

#[test]
fn reassigning_alias_or_original_away_before_loop_clears_aliasing() {
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    ys ← other\n    for from xs let x {\n        ys.append(x)\n    }\n}",
    );
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← xs\n    ys ← copy xs\n    for from xs let x {\n        ys.append(x)\n    }\n}",
    );
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← xs\n    xs ← [9, 10]\n    for from xs let x {\n        ys.append(x)\n    }\n}",
    );
    accepts_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← xs\n    ys ← other\n    for from ys let x {\n        xs.append(x)\n    }\n}",
    );
    // Even if borrow checking separately tracks `ref` lifetimes, `E1192` must not
    // fire once `r` has been re-pointed away from `xs`.
    let repointed_ref = analyze_en(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    ref list<signed> r ← xs\n    r ← other\n    for from r let x {\n        xs.append(x)\n    }\n}",
    );
    assert!(
        !repointed_ref
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::LoopCollectionShapeChange)),
        "expected no E1192 after re-pointing ref, got: {:?}",
        repointed_ref.diagnostics
    );
}

#[test]
fn match_loop_transfer_alias_reaches_exit() {
    for transfer in ["break", "continue"] {
        let source = format!(
            "fn probe(bool flag) → void {{\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {{\n        match flag {{\n            case true {{ ys ← xs\n                {transfer} }}\n            case false {{ ys ← other }}\n        }}\n    }}\n    for from xs let x {{ ys.append(x) }}\n}}\nmain {{}}"
        );
        rejects_en_with(&source, "xs", "append");
    }
}

#[test]
fn match_return_alias_does_not_reach_loop_exit() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {\n        match flag {\n            case true { ys ← xs\n                return }\n            case false { ys ← other }\n        }\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
    );
}

#[test]
fn match_break_alias_does_not_reach_loop_body_fallthrough() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    mut list<signed> zs ← [8]\n    for from zs let n {\n        match flag {\n            case true { ys ← xs\n                break }\n            case false { ys ← other }\n        }\n        for from xs let x { ys.append(x) }\n    }\n}\nmain {}",
    );
}

#[test]
fn inner_loop_break_is_not_an_outer_exit() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {\n        for from other let m {\n            match flag {\n                case true { ys ← xs\n                    break }\n                case false { ys ← other }\n            }\n        }\n        ys ← other\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
    );
}

#[test]
fn unreachable_transfer_does_not_reach_loop_exit() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {\n        match flag {\n            case true { ys ← xs\n                return\n                break }\n            case false { ys ← other }\n        }\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
    );
}

#[test]
fn unconditional_return_alias_does_not_reach_loop_exit() {
    accepts_en(
        "fn probe() → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {\n        ys ← xs\n        return\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
    );
}

#[test]
fn inner_loop_transfer_alias_reaches_outer_transfer() {
    for transfer in ["break", "continue"] {
        let source = format!(
            "fn probe(bool flag) → void {{\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {{\n        for from other let m {{\n            match flag {{\n                case true {{ ys ← xs\n                    {transfer} }}\n                case false {{ ys ← other }}\n            }}\n        }}\n        break\n    }}\n    for from xs let x {{ ys.append(x) }}\n}}\nmain {{}}"
        );
        rejects_en_with(&source, "xs", "append");
    }
}

#[test]
fn while_transfer_alias_reaches_loop_exit() {
    for transfer in ["break", "continue"] {
        let source = format!(
            "fn probe(bool flag) → void {{\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for ∞ while flag {{\n        match flag {{\n            case true {{ ys ← xs\n                {transfer} }}\n            case false {{ ys ← other }}\n        }}\n    }}\n    for from xs let x {{ ys.append(x) }}\n}}\nmain {{}}"
        );
        rejects_en_with(&source, "xs", "append");
    }
}

#[test]
fn breakable_scope_does_not_exit_the_enclosing_loop() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {\n        do {\n            match flag {\n                case true { ys ← xs\n                    break }\n                case false { ys ← other }\n            }\n        }\n        ys ← other\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
    );
}

#[test]
fn conditional_transfer_alias_reaches_loop_exit() {
    for transfer in ["break", "continue"] {
        let source = format!(
            "fn probe(bool flag) → void {{\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {{\n        if flag {{ ys ← xs\n            {transfer} }} else {{ ys ← other }}\n    }}\n    for from xs let x {{ ys.append(x) }}\n}}\nmain {{}}"
        );
        rejects_en_with(&source, "xs", "append");
    }
}

#[test]
fn returning_arm_does_not_seed_loop_backedge() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from other let n {\n        match flag {\n            case true { ys ← xs\n                return }\n            case false {}\n        }\n    }\n    for from xs let x { ys.append(x) }\n}\nmain {}",
    );
}

#[test]
fn break_arm_does_not_seed_loop_backedge_or_fallthrough() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    mut list<signed> zs ← [8]\n    for from zs let n {\n        match flag {\n            case true { ys ← xs\n                break }\n            case false {}\n        }\n        for from xs let x { ys.append(x) }\n    }\n}\nmain {}",
    );
}

#[test]
fn continue_alias_is_seeded_at_loop_backedge() {
    rejects_en_with(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    mut list<signed> zs ← [8]\n    for from zs let n {\n        for from xs let x { ys.append(x) }\n        match flag {\n            case true { ys ← xs\n                continue }\n            case false { ys ← other }\n        }\n    }\n}\nmain {}",
        "xs",
        "append",
    );
}

fn returning_match_arm_does_not_seed_loop_backedge() {
    accepts_en(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from xs let x {\n        match flag {\n            case true {\n                ys ← xs\n                return\n            }\n            case false { ys.append(x) }\n        }\n    }\n}\nmain {}",
    );
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> other ← [4, 5]\n    mut list<signed> ys ← other\n    for from xs let x {\n        let bool flag ← x ≻ 1\n        match flag {\n            case true {\n                ys ← xs\n                continue\n            }\n            case false { ys.append(x) }\n        }\n    }\n}",
        "xs",
        "append",
    );
}

#[test]
fn match_arm_backedges_and_returning_arm_mutations_are_checked() {
    rejects_en_with(
        "main {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    for from xs let x {\n        let bool flag ← x ≻ 1\n        match flag {\n            case true { ys ← xs }\n            case false { ys.append(x) }\n        }\n    }\n}",
        "xs",
        "append",
    );
    rejects_en_with(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    for from xs let x {\n        match flag {\n            case true {\n                ys ← xs\n                ys.append(x)\n                return\n            }\n            case false {}\n        }\n    }\n}\nmain {}",
        "xs",
        "append",
    );
    rejects_en_with(
        "fn probe(bool flag) → void {\n    mut list<signed> xs ← [1, 2, 3]\n    mut list<signed> ys ← [4, 5]\n    for from xs let x {\n        let bool choice ← x ≻ 1\n        match choice {\n            case true {\n                ys ← xs\n                if flag { return }\n                continue\n            }\n            case false { ys.append(x) }\n        }\n    }\n}\nmain {}",
        "xs",
        "append",
    );
}
