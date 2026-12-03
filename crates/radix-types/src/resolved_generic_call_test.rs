use crate::{
    DefId, GenericBindingSource, GenericPolicyArg, GenericWitness, ResolvedGenericBinding,
    ResolvedGenericCall, TypeId, find_resolved_generic_call,
};
use radix_lexer::Span;

fn row(start: u32, end: u32, callee: Option<DefId>) -> ResolvedGenericCall {
    ResolvedGenericCall {
        call_span: Span::new(start, end),
        call_id: None,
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
    let mut call = row(0, 10, None);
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
fn resolved_generic_call_prefers_matching_start_and_filters_callee() {
    let rows = [
        row(0, 4, Some(DefId(1))),
        row(3, 5, None),
        row(0, 6, Some(DefId(2))),
    ];
    assert_eq!(
        find_resolved_generic_call(&rows, Some(DefId(1)), Span::new(0, 10)),
        Some(&rows[0])
    );
    assert_eq!(
        find_resolved_generic_call(&rows, Some(DefId(2)), Span::new(0, 10)),
        Some(&rows[2])
    );
    assert_eq!(
        find_resolved_generic_call(&rows, Some(DefId(3)), Span::new(0, 10)),
        Some(&rows[1])
    );
    assert_eq!(
        find_resolved_generic_call(&rows, None, Span::new(11, 12)),
        None
    );
}

#[test]
fn resolved_generic_call_fallback_prefers_earliest_recorded_contained_row() {
    let rows = [row(2, 8, None), row(3, 5, None)];
    assert_eq!(
        find_resolved_generic_call(&rows, None, Span::new(0, 10)),
        Some(&rows[0])
    );
    assert_eq!(
        find_resolved_generic_call(&rows, None, Span::new(3, 5)),
        Some(&rows[1])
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
