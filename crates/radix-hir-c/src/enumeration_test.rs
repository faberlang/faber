//! Enumerations and tagged unions: a tagged pointer, static unit variants,
//! variant patterns, and the `ordo` conversions.

use crate::test_support::rejected;

#[test]
fn a_union_over_a_generic_parameter_is_rejected_by_name() {
    assert_eq!(
        rejected("union Box<T> {\n    Full { T value },\n    Empty\n}\nmain {\n    print \"x\"\n}"),
        "generic union"
    );
}

#[test]
fn a_union_with_shared_fields_is_rejected_by_name() {
    assert_eq!(
        rejected(
            "union Event {\n    @ shared\n    string message\n\n    Click,\n    Key { int code }\n}\nmain {\n    print \"x\"\n}"
        ),
        "union with shared (commune) fields"
    );
}

