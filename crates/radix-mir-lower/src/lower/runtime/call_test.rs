//! Mutable arguments preserve caller storage even when a read has an exact interval.
use super::super::byte_slice_view_pipeline_test::with_lowered_case;
use radix_mir::{MirOperand, MirPlaceBase, MirStatementKind};

#[test]
fn refined_integer_mut_argument_keeps_the_callers_local() {
    let source = r"
fn bump(mut signed n) → void {
    n ← n + 1
}
main {
    mut signed n ← 4
    bump(mut n)
    assert n ≡ 5
}
";
    with_lowered_case(source, "en", false, |program, _| {
        let mut calls = program
            .functions
            .iter()
            .flat_map(|f| &f.blocks)
            .flat_map(|b| &b.statements)
            .filter_map(|s| match &s.kind {
                MirStatementKind::Call { args, .. } => Some(args.as_slice()),
                _ => None,
            });
        assert!(matches!(calls.next(), Some([MirOperand::Place(place)])
            if matches!(place.base, MirPlaceBase::Local(_)) && place.projections.is_empty()));
        assert!(calls.next().is_none());
    });
}
