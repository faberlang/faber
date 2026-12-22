//! Tests for instans precision parsing and assignability.
//!
//! These tests prove that named precision markers (ms, us, ns) parse to the
//! correct `InstansPrecision` variant and that precision assignability rules
//! between ranks behave as expected.

use super::instant_precision::{
    InstansPrecision, InstansPrecisionError, InstansPrecisionRank, is_instans_assignable,
};
use crate::{Primitive, TypeTable};

#[test]
fn instant_narrow_reads_infer_text_catch_and_preserve_in_range_default() {
    use radix_hir::visit::{HirVisitor, walk_cape, walk_program};

    struct Catches(Vec<Option<crate::TypeId>>);
    impl HirVisitor for Catches {
        fn visit_cape(&mut self, catch: &radix_hir::HirCatch) {
            self.0.push(catch.binding_ty);
            walk_cape(self, catch);
        }
    }
    let source = r#"
functio read(instans t) → signatus {
    fac {
        sit i8 x ← t ↦ i8
        redde x ↦ signatus
    } cape err {
        redde -1
    }
}
incipit {
    sit instans t ← "1970-01-01T00:02:07Z" ↦ instans ⊥ (0 ↦ instans)
    sit i8 n ← t ↦ i8 ⊥ 42
    nota n
}
"#;
    let mut unit = crate::test_support::analyze_source_la(source);
    assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
    let mut catches = Catches(Vec::new());
    walk_program(&mut catches, unit.hir.as_ref().expect("hir"));
    let text = unit.types.primitive(Primitive::String);
    assert_eq!(catches.0.len(), 1);
    assert!(unit.types.equals(catches.0[0].expect("catch type"), text));
}

#[test]
fn parses_named_precision_markers() {
    assert_eq!(
        InstansPrecision::from_marker("ms").ok(),
        Some(InstansPrecision::Millis)
    );
    assert_eq!(
        InstansPrecision::from_marker("us").ok(),
        Some(InstansPrecision::Micros)
    );
    assert_eq!(
        InstansPrecision::from_marker("ns").ok(),
        Some(InstansPrecision::Nanos)
    );
    assert_eq!(
        InstansPrecision::from_marker("s"),
        Err(InstansPrecisionError::UnknownMarker)
    );
}

#[test]
fn faber_marker_roundtrips_parsed_precisions() {
    for (marker, precision) in [
        ("ms", InstansPrecision::Millis),
        ("us", InstansPrecision::Micros),
        ("ns", InstansPrecision::Nanos),
    ] {
        assert_eq!(InstansPrecision::from_marker(marker).ok(), Some(precision));
        assert_eq!(precision.faber_marker(), marker);
    }
}

#[test]
fn decimal_precision_widening_lattice() {
    assert!(InstansPrecisionRank::is_widening_assignable(
        InstansPrecisionRank::Seconds,
        InstansPrecisionRank::Millis
    ));
    assert!(InstansPrecisionRank::is_widening_assignable(
        InstansPrecisionRank::Millis,
        InstansPrecisionRank::Nanos
    ));
    assert!(!InstansPrecisionRank::is_widening_assignable(
        InstansPrecisionRank::Nanos,
        InstansPrecisionRank::Millis
    ));
}

#[test]
fn decimal_assignable_in_type_table() {
    let mut types = TypeTable::new();
    let bare = types.primitive(Primitive::Instant);
    let millis = types.sized_instans(InstansPrecision::Millis);
    let nanos = types.sized_instans(InstansPrecision::Nanos);

    assert!(is_instans_assignable(&types, bare, millis));
    assert!(is_instans_assignable(&types, millis, nanos));
    assert!(!is_instans_assignable(&types, nanos, millis));
    assert!(!is_instans_assignable(&types, millis, bare));
}
