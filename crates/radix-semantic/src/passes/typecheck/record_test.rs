//! RR-2 pins: ratio `Type::Record` lowering, uniqueness, access, fence closure.

use crate::Type;
use crate::test_support;

#[test]
fn anonymous_record_lowers_to_record() {
    let result = test_support::analyze_ok_la(
        r"
incipit {
    sit ratio<g: f32> r ← ratio<g: f32> { g = 1.0 }
    nota r.g
}
",
    );
    let local_ty = test_support::entry_local_tys(&result)
        .into_iter()
        .next()
        .expect("r local");
    assert!(
        matches!(result.types.get(local_ty), Type::Record(_)),
        "expected Record, got {:?}",
        result.types.get(local_ty)
    );
}
