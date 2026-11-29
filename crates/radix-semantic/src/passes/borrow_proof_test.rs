//! Proof tests for `BorrowChecker` body-reset isolation, module-index precedence,
//! and whole-body state transitions.

use super::borrow::state::{
    BindingFlags, BodyKind, BodyState, BorrowKind, ModuleIndex, WholeBorrow,
};
use crate::{ParamType, SemanticParamMode, TypeId};
use handroll::FxHashSet;
use radix_hir::DefId;
use radix_lexer::Symbol;

#[test]
fn body_state_default_resets_every_substate_cleanly() {
    let mut body = BodyState::default();
    let root = DefId(1);
    let sym = Symbol(3);

    body.ledger.push_scope();
    body.ledger
        .record_borrow(root, Vec::new(), None, BorrowKind::Mutable);
    body.ledger.mark_moved(root);
    body.lexical.bind_param(root, true, true);
    body.bindings.set_name(root, sym);
    body.bindings.set_flag(root, BindingFlags::MUT_ROOT);
    body.aliases.records.unknown_field_provenance.insert(root);
    body.control.enter_nested_flow();
    body.control.arm_return();
    body.control.body_kind = BodyKind::Kernel;
    body.control.page_params.insert(sym);

    // Whole-struct reset guarantees no stale per-body flag or table leaks.
    body = BodyState::default();
    assert!(!body.ledger.is_moved(root));
    assert_eq!(body.ledger.scope_depth(), 0);
    assert!(body.lexical.named_roots.is_empty());
    assert!(body.lexical.bounded_buffer_roots.is_empty());
    assert!(body.lexical.bounded_return_params.is_empty());
    assert!(!body.bindings.has_flag(root, BindingFlags::MUT_ROOT));
    assert!(body.aliases.records.unknown_field_provenance.is_empty());
    assert_eq!(body.control.flow_depth(), 0);
    assert!(!body.control.take_return());
    assert!(!body.control.body_kind.is_kernel());
    assert!(body.control.page_params.is_empty());
}

#[test]
fn module_index_prefers_local_method_contract_over_imported_seed() {
    let mut index = ModuleIndex::default();
    let class = DefId(42);
    let method = Symbol(9);
    let imported_param = ParamType {
        ty: TypeId(1),
        mode: SemanticParamMode::Ref,
        optional: false,
        sponte: false,
    };
    let local_param = ParamType {
        ty: TypeId(2),
        mode: SemanticParamMode::MutRef,
        optional: false,
        sponte: false,
    };

    index.seed_imported_method(class, method, vec![imported_param]);
    // Second imported seed does not clobber the first.
    index.seed_imported_method(class, method, vec![local_param.clone()]);
    assert_eq!(
        index.method_params(class, method).map(|p| p[0].mode),
        Some(SemanticParamMode::Ref)
    );

    // Local declaration takes precedence over imported seed.
    let mut returns = FxHashSet::default();
    returns.insert(0);
    index.insert_local_method(class, method, vec![local_param], Some(returns));
    assert_eq!(
        index.method_params(class, method).map(|p| p[0].mode),
        Some(SemanticParamMode::MutRef)
    );
    assert!(
        index
            .method_return_params(class, method)
            .is_some_and(|set| set.contains(&0))
    );
}

#[test]
fn whole_borrow_release_saturates_without_underflow_or_cross_kind_corruption() {
    let mut whole = WholeBorrow::None;
    whole.release_shared();
    whole.release_mutable();
    assert_eq!(whole, WholeBorrow::None);

    whole.acquire_shared();
    whole.acquire_shared();
    assert!(whole.is_shared());
    assert!(!whole.is_mutable());
    // Releasing mutable while shared leaves shared count intact.
    whole.release_mutable();
    assert!(whole.is_shared());
    whole.release_shared();
    assert!(whole.is_shared());
    whole.release_shared();
    assert_eq!(whole, WholeBorrow::None);

    whole.acquire_mutable();
    assert!(whole.is_mutable());
    assert!(!whole.is_shared());
    // Acquiring shared while mutable cannot represent an illegal dual state.
    whole.acquire_shared();
    assert!(whole.is_mutable());
    assert!(!whole.is_shared());
    whole.release_mutable();
    assert_eq!(whole, WholeBorrow::None);
}
