use super::*;
use radix_hir::HirModule;
use radix_lexer::Interner;
use radix_types::TypeTable;

/// [`Type::Error`] must reject before emission. Mapping it to `any` would
/// let a broken compilation pass silently.
#[test]
fn type_error_rejects_before_go_emission() {
    let interner = Interner::new();
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut table = TypeTable::new();
    let error_id = table.intern(Type::Error);

    let codegen = crate::GoCodegen::new(&hir, &table, &interner);
    let result = type_to_go(&codegen, error_id);
    assert!(
        result.is_err(),
        "Type::Error must be rejected, not emitted as 'any'"
    );
    let err = result.unwrap_err();
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "go_type_error_rejected"),
        "expected structured go_type_error_rejected issue, got: {err:?}"
    );
}

/// The zero-value path must also reject [`Type::Error`] rather than emit
/// `nil`.
#[test]
fn type_error_zero_value_rejects() {
    let interner = Interner::new();
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut table = TypeTable::new();
    let error_id = table.intern(Type::Error);

    let codegen = crate::GoCodegen::new(&hir, &table, &interner);
    let result = zero_value_to_go(&codegen, error_id);
    assert!(
        result.is_err(),
        "Type::Error zero value must be rejected, not emitted as 'nil'"
    );
}

fn empty_hir() -> HirModule {
    HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// Surfaces Go cannot carry as `error` fail closed with a named issue,
/// not a generic CODEGEN001.
#[test]
fn unsupported_alternate_exit_names_the_issue() {
    let interner = Interner::new();
    let hir = empty_hir();
    let table = TypeTable::new();
    let number = table.primitive(Primitive::Float);
    let codegen = crate::GoCodegen::new(&hir, &table, &interner);
    let err = failable_error_type_to_go(&codegen, Some(number))
        .expect_err("float ⇥ channel is not a Go error payload");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.value == "go_failable_error_type_unsupported_not_yet"),
        "expected named issue, got: {err:?}"
    );
    assert!(throw_payload_stringifies(&codegen, None));
    assert!(throw_payload_stringifies(
        &codegen,
        Some(table.primitive(Primitive::String))
    ));
}

#[test]
fn float_half_widths_have_distinct_exact_carriers() {
    use radix_types::{NumericWidth, Primitive, Type};
    let interner = Interner::new();
    let hir = empty_hir();
    let mut table = TypeTable::new();
    for (width, field) in [
        (NumericWidth::F16, "faberF16"),
        (NumericWidth::BF16, "faberBF16"),
    ] {
        let ty = table.intern(Type::SizedNumeric(Primitive::Float, width));
        let codegen = crate::GoCodegen::new(&hir, &table, &interner);
        assert_eq!(
            type_to_go(&codegen, ty).unwrap(),
            format!("struct {{ {field} uint16 }}")
        );
    }
}

/// A non-permutation `order` must return empty (documented contract), not a
/// partial position string that would make `rt.RecordDisplay` drop fields.
#[test]
fn record_field_order_rejects_non_permutation() {
    use handroll::FxHashMap;
    use radix_types::Primitive;

    let mut interner = Interner::new();
    let a = interner.intern("a");
    let b = interner.intern("b");
    let c = interner.intern("c");
    let unknown = interner.intern("z");
    let hir = empty_hir();
    let table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let fields = FxHashMap::from_iter([(a, int_ty), (b, int_ty), (c, int_ty)]);
    let codegen = crate::GoCodegen::new(&hir, &table, &interner);

    assert_eq!(
        record_field_order(&codegen, &fields, [a, b, c]),
        "",
        "label order is the zero value"
    );
    assert_eq!(
        record_field_order(&codegen, &fields, [c, a, b]),
        "2,0,1",
        "full permutation encodes sorted positions"
    );
    assert_eq!(
        record_field_order(&codegen, &fields, [c, a]),
        "",
        "partial order must not silently drop fields"
    );
    assert_eq!(
        record_field_order(&codegen, &fields, [a, a, b]),
        "",
        "duplicate names are not a permutation"
    );
    assert_eq!(
        record_field_order(&codegen, &fields, [a, b, unknown]),
        "",
        "unknown names filtered out leave a non-permutation"
    );
}
