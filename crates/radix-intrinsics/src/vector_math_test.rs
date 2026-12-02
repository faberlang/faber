//! Vector and matrix lane-lift catalog contract: every unary math function has
//! exactly one vector row and one matrix row under its Latin name whose MIR
//! kind is `RegisterMath` of that function, and no other row uses the
//! `RegisterMath` classification.

use super::*;
use radix_types::MirMathFunction;

#[test]
fn every_function_has_one_vector_row_under_its_latin_name() {
    for function in MirMathFunction::ALL {
        let entry = lookup_method(IntrinsicReceiver::Vector, function.latin_name(), 0)
            .unwrap_or_else(|| panic!("no vector row for {}", function.latin_name()));
        let expected_return_kind = match function {
            MirMathFunction::Floor
            | MirMathFunction::Ceiling
            | MirMathFunction::Round
            | MirMathFunction::Truncate => IntrinsicReturnKind::IntFromFloat,
            _ => IntrinsicReturnKind::SameAsReceiver,
        };
        assert_eq!(entry.return_kind, expected_return_kind);
        assert!(entry.params.is_empty() && entry.generic.is_empty());
        assert_eq!(
            entry.mir_kind,
            IntrinsicMirKind::RegisterMath(function),
            "{} vector row carries the wrong function",
            function.latin_name()
        );
    }
}

#[test]
fn every_function_has_one_matrix_row_under_its_latin_name() {
    for function in MirMathFunction::ALL {
        let entry = lookup_method(IntrinsicReceiver::Matrix, function.latin_name(), 0)
            .unwrap_or_else(|| panic!("no matrix row for {}", function.latin_name()));
        let expected_return_kind = match function {
            MirMathFunction::Floor
            | MirMathFunction::Ceiling
            | MirMathFunction::Round
            | MirMathFunction::Truncate => IntrinsicReturnKind::IntFromFloat,
            _ => IntrinsicReturnKind::SameAsReceiver,
        };
        assert_eq!(entry.return_kind, expected_return_kind);
        assert!(entry.params.is_empty() && entry.generic.is_empty());
        assert_eq!(
            entry.mir_kind,
            IntrinsicMirKind::RegisterMath(function),
            "{} matrix row carries the wrong function",
            function.latin_name()
        );
    }
}

#[test]
fn only_the_vector_and_matrix_rows_use_register_math() {
    let rows = INTRINSICS
        .iter()
        .filter(|entry| matches!(entry.mir_kind, IntrinsicMirKind::RegisterMath(_)))
        .count();
    assert_eq!(rows, MirMathFunction::ALL.len() * 2);
    assert!(
        INTRINSICS
            .iter()
            .filter(|entry| matches!(entry.mir_kind, IntrinsicMirKind::RegisterMath(_)))
            .all(|entry| matches!(
                entry.receiver,
                IntrinsicReceiver::Vector | IntrinsicReceiver::Matrix
            ))
    );
}
