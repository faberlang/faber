use crate::{DefId, ResolvedGenericCall, find_resolved_generic_call};
use radix_lexer::Span;

fn row(start: u32, end: u32, callee: Option<DefId>) -> ResolvedGenericCall {
    ResolvedGenericCall {
        call_span: Span::new(start, end),
        callee,
        bindings: Vec::new(),
    }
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
