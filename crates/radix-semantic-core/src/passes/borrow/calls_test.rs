//! Companion unit tests for `borrow/calls.rs`: policy-sensitive moved-borrow
//! diagnostics, scope release, and live-borrow move blocking.

use super::BorrowChecker;
use super::state::{BorrowKind, CheckPolicy};
use crate::{Resolver, SemanticErrorKind, TypeTable};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};

#[test]
fn borrow_place_reports_policy_specific_moved_diagnostic_and_blocks_moves() {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let interner = Interner::new();
    let root = DefId(1);
    let span = Span::new(0, 1);

    let mut modes = BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);
    modes.push_scope();
    modes.borrow_field_with(root, vec![Symbol(1)], BorrowKind::Shared, span);
    assert!(modes.live_borrow_blocks_move(root));
    modes.pop_scope();
    assert!(!modes.live_borrow_blocks_move(root));

    modes.body.ledger.mark_moved(root);
    modes.borrow_shared(root, span);
    assert_eq!(modes.errors.len(), 1);
    assert_eq!(modes.errors[0].kind, SemanticErrorKind::UseAfterMove);

    let mut rust = BorrowChecker::new(
        &resolver,
        &types,
        &interner,
        CheckPolicy::RustLifetime,
        None,
    );
    rust.body.ledger.mark_moved(root);
    rust.borrow_shared(root, span);
    assert_eq!(rust.errors.len(), 1);
    assert_eq!(rust.errors[0].kind, SemanticErrorKind::BorrowOfMoved);
}
