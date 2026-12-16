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
