//! Companion unit tests for `borrow/alias.rs`: storage-name detachment and
//! rebind classification.

use super::BorrowChecker;
use super::state::{CheckPolicy, Rebind};
use crate::{Resolver, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Interner;

#[test]
fn detach_storage_name_promotes_lowest_holder_and_removes_detached_name() {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let a = DefId(1);
    let b = DefId(2);
    let c = DefId(3);
    let mut b_set = FxHashSet::default();
    b_set.insert((a, Vec::new()));
    let mut c_set = FxHashSet::default();
    c_set.insert((a, Vec::new()));
    checker.body.aliases.bind_alias_roots = FxHashMap::from_iter([(b, b_set), (c, c_set)]);

    checker.detach_storage_name(a);

    // `a` is no longer aliased with `b`/`c`, while `b` and `c` remain in one group.
    let names_a = checker.storage_names(a);
    let names_b = checker.storage_names(b);
    assert_eq!(names_a.len(), 1);
    assert!(names_a.contains(&a));
    assert!(names_b.contains(&b));
    assert!(names_b.contains(&c));
    assert!(!names_b.contains(&a));
    assert!(checker.is_must_rebind(a, Rebind::Must));
}

#[test]
fn normalize_arg_borrow_places_subsumes_descendants_on_every_root_deterministically() {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let interner = Interner::new();
    let checker = BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let msg = DefId(10);
    let c = DefId(2);
    let spec = DefId(5);
    let st = radix_lexer::Symbol(1);
    let config = radix_lexer::Symbol(2);
    let hk = radix_lexer::Symbol(3);

    let place = (msg, vec![st]);
    let storage = FxHashSet::from_iter([
        (msg, vec![st]),
        (msg, vec![st, config]),
        (c, vec![hk]),
        (c, Vec::new()),
        (spec, Vec::new()),
    ]);

    let normalized = checker.normalize_arg_borrow_places(&place, storage);
    assert_eq!(
        normalized,
        vec![(msg, vec![st]), (c, Vec::new()), (spec, Vec::new())]
    );
}

#[test]
fn storage_places_collapses_two_branch_single_root_cycle_without_blowup() {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let left = interner.intern("left");
    let right = interner.intern("right");
    let leaf = interner.intern("leaf");
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let cyclic = DefId(20);
    checker.body.aliases.bind_alias_roots.insert(
        cyclic,
        FxHashSet::from_iter([(cyclic, vec![left]), (cyclic, vec![right])]),
    );

    let places = checker.storage_places(&(cyclic, vec![leaf]));
    assert_eq!(places, FxHashSet::from_iter([(cyclic, Vec::new())]));
}

#[test]
fn storage_places_collapses_two_branch_cross_root_cycle_without_blowup() {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let f1 = interner.intern("f1");
    let f2 = interner.intern("f2");
    let g1 = interner.intern("g1");
    let g2 = interner.intern("g2");
    let leaf = interner.intern("leaf");
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let a = DefId(30);
    let b = DefId(31);
    checker
        .body
        .aliases
        .bind_alias_roots
        .insert(a, FxHashSet::from_iter([(b, vec![f1]), (b, vec![f2])]));
    checker
        .body
        .aliases
        .bind_alias_roots
        .insert(b, FxHashSet::from_iter([(a, vec![g1]), (a, vec![g2])]));

    let places = checker.storage_places(&(a, vec![leaf]));
    assert_eq!(
        places,
        FxHashSet::from_iter([(a, Vec::new()), (b, Vec::new())])
    );
}

#[test]
fn storage_places_collapses_field_storage_branching_cycle_without_blowup() {
    use super::state::FieldProvenance;

    let resolver = Resolver::new();
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let f1 = interner.intern("f1");
    let h1 = interner.intern("h1");
    let h2 = interner.intern("h2");
    let k1 = interner.intern("k1");
    let k2 = interner.intern("k2");
    let tail = interner.intern("tail");
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    let a = DefId(40);
    let b = DefId(41);
    checker.body.aliases.records.field_storage.insert(
        a,
        vec![(
            vec![f1],
            FieldProvenance::Known(vec![(b, vec![h1]), (b, vec![h2])]),
        )],
    );
    checker.body.aliases.records.field_storage.insert(
        b,
        vec![
            (
                vec![h1],
                FieldProvenance::Known(vec![(a, vec![f1, k1]), (a, vec![f1, k2])]),
            ),
            (
                vec![h2],
                FieldProvenance::Known(vec![(a, vec![f1, k1]), (a, vec![f1, k2])]),
            ),
        ],
    );

    let places = checker.storage_places(&(a, vec![f1, tail]));
    assert_eq!(
        places,
        FxHashSet::from_iter([(a, Vec::new()), (b, Vec::new())])
    );
}

#[test]
fn storage_places_global_cap_widens_without_dropping_reachable_roots() {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let start = interner.intern("start");
    let field_syms: Vec<Vec<_>> = (0..12_u32)
        .map(|idx| {
            (0..25_u32)
                .map(|branch| interner.intern(&format!("field_{idx}_{branch}")))
                .collect()
        })
        .collect();
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);

    // Build 12 distinct roots, each fanning out to 25 field paths (300 > 256)
    // and chaining forward to `tail_root` so the global cap fires mid-search.
    let tail_root = DefId(999);
    for (idx, syms) in field_syms.iter().enumerate() {
        let src = DefId(100 + idx as u32);
        let dst = DefId(101 + idx as u32);
        let mut edges: FxHashSet<_> = syms.iter().map(|sym| (dst, vec![*sym])).collect();
        if idx == 11 {
            edges.insert((tail_root, Vec::new()));
        }
        checker.body.aliases.bind_alias_roots.insert(src, edges);
    }

    let places = checker.storage_places(&(DefId(100), vec![start]));
    assert!(places.contains(&(tail_root, Vec::new())));
    assert!(places.len() <= 14);
}

#[test]
fn cyclic_branching_loop_aliases_preserve_sound_conflicts_and_disjoint_precision() {
    use crate::SemanticErrorKind;
    use crate::test_support::analyze_source_with_config;
    use radix_diagnostics::DiagnosticId;

    let en_config = || {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load English locale pack"),
        );
        config
    };

    let shared_prelude = r#"
class Node {
    mut list<signed> x
    mut list<signed> y
}

class Holder {
    mut Node a
    mut Node b
}

fn take_two_mut(mut list<signed> left, mut list<signed> right) → void {
    left.append(1)
    right.append(2)
}
"#;

    // 1. Disjoint non-cyclic field borrows continue to pass with full precision.
    let disjoint_source = format!(
        r#"{shared_prelude}
main {{
    mut Node p ← Node {{ x = [1], y = [2] }}
    take_two_mut(mut p.x, mut p.y)
}}
"#
    );
    let disjoint_result = analyze_source_with_config(&disjoint_source, en_config());
    let disjoint_errors: Vec<_> = disjoint_result
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .collect();
    assert!(
        disjoint_errors.is_empty(),
        "disjoint fields should remain accepted: {disjoint_errors:?}"
    );

    // 2. Branching 2-root cycle inside a loop finishes quickly and still catches
    //    genuine aliasing conflicts through the collapsed root.
    let cyclic_conflict_source = format!(
        r#"{shared_prelude}
main {{
    mut Node a ← Node {{ x = [1], y = [2] }}
    mut Node b ← Node {{ x = [3], y = [4] }}
    mut Holder h ← Holder {{ a = a, b = b }}
    mut signed step ← 0
    for ∞ while step ≺ 4 {{
        if step % 2 ≡ 0 {{
            h ← Holder {{ a = h.b, b = h.a }}
            a ← h.a
            b ← h.b
        }} else {{
            h ← Holder {{ a = Node {{ x = h.b.y, y = h.a.x }}, b = Node {{ x = h.a.y, y = h.b.x }} }}
            a ← h.b
            b ← h.a
        }}
        step ← step + 1
    }}
    take_two_mut(mut a.x, mut b.y)
}}
"#
    );
    let cyclic_result = analyze_source_with_config(&cyclic_conflict_source, en_config());
    let cyclic_errors: Vec<_> = cyclic_result
        .result
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind.clone(), d.diagnostic_id))
        .collect();
    assert!(
        cyclic_errors.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::MutableBorrowConflict)
        }),
        "expected MutableBorrowConflict across collapsed cyclic aliases, got: {cyclic_errors:?}"
    );
}
