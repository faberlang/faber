use crate::{
    DefId, GenericBindingSource, GenericPolicyArg, GenericWitness, HirId, ResolvedGenericBinding,
    ResolvedGenericCall, TypeId, find_resolved_generic_call,
};
use radix_lexer::Span;

fn row(start: u32, end: u32, id: Option<HirId>, callee: Option<DefId>) -> ResolvedGenericCall {
    ResolvedGenericCall {
        call_span: Span::new(start, end),
        call_id: id,
        callee,
        bindings: Vec::new(),
    }
}

#[test]
fn resolved_generic_call_policy_argument_preserves_forwarding_and_other_sorts() {
    let mut interner = radix_lexer::Interner::new();
    let direction = interner.intern("direction");
    let layout = interner.intern("layout");
    let payload = interner.intern("payload");
    let descending = interner.intern("descendens");
    let forwarded = interner.intern("Dir");
    let mut call = row(0, 10, Some(HirId(1)), None);
    call.bindings = vec![
        ResolvedGenericBinding {
            name: direction,
            source: GenericBindingSource::Explicit,
            witness: GenericWitness::Policy(GenericPolicyArg::Param(forwarded)),
        },
        ResolvedGenericBinding {
            name: layout,
            source: GenericBindingSource::Defaulted,
            witness: GenericWitness::Policy(GenericPolicyArg::Policy(descending)),
        },
        ResolvedGenericBinding {
            name: payload,
            source: GenericBindingSource::Inferred,
            witness: GenericWitness::Type(TypeId(0)),
        },
    ];
    assert_eq!(
        call.policy_argument(&interner, "direction"),
        Some(GenericPolicyArg::Param(forwarded))
    );
    assert_eq!(
        call.policy_argument(&interner, "layout"),
        Some(GenericPolicyArg::Policy(descending))
    );
    assert_eq!(call.policy_argument(&interner, "payload"), None);
    assert_eq!(call.policy_argument(&interner, "missing"), None);
}

#[test]
fn resolved_generic_call_matches_the_call_id_and_filters_callee() {
    let rows = [
        row(0, 4, Some(HirId(1)), Some(DefId(1))),
        row(3, 5, Some(HirId(2)), None),
        row(0, 6, Some(HirId(3)), Some(DefId(2))),
    ];
    assert_eq!(
        find_resolved_generic_call(&rows, Some(DefId(1)), HirId(1)),
        Some(&rows[0])
    );
    assert_eq!(
        find_resolved_generic_call(&rows, Some(DefId(2)), HirId(3)),
        Some(&rows[2])
    );
    assert_eq!(
        find_resolved_generic_call(&rows, None, HirId(2)),
        Some(&rows[1])
    );
    assert_eq!(
        find_resolved_generic_call(&rows, Some(DefId(3)), HirId(1)),
        None
    );
    assert_eq!(find_resolved_generic_call(&rows, None, HirId(9)), None);
}

#[test]
fn resolved_generic_call_never_matches_a_row_without_a_call_id() {
    let rows = [row(0, 10, None, None), row(0, 10, None, Some(DefId(1)))];
    assert_eq!(find_resolved_generic_call(&rows, None, HirId(1)), None);
    assert_eq!(
        find_resolved_generic_call(&rows, Some(DefId(1)), HirId(1)),
        None
    );
}

#[test]
fn resolved_generic_call_ignores_span_equality_and_containment() {
    let rows = [
        row(0, 10, Some(HirId(1)), None),
        row(3, 5, Some(HirId(2)), None),
    ];
    // The caller's exact span does not identify a nested call's row.
    assert_eq!(
        find_resolved_generic_call(&rows, None, HirId(2)),
        Some(&rows[1])
    );
    // A row whose span merely contains the queried call is never a fallback.
    assert_eq!(find_resolved_generic_call(&rows, None, HirId(3)), None);
    assert_eq!(
        find_resolved_generic_call(&[row(0, 10, Some(HirId(4)), None)], None, HirId(5)),
        None
    );
}

#[test]
fn hir_id_serialization_preserves_unit_local_identity() {
    let ids = [crate::HirId(0), crate::HirId(42), crate::HirId(u32::MAX)];
    let encoded = serde_json::to_string(&ids).unwrap();
    assert_eq!(encoded, "[0,42,4294967295]");
    let decoded: Vec<crate::HirId> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, ids);
    assert_ne!(decoded[0], decoded[1]);
}
