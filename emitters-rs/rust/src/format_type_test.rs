use super::*;

// PRP-029: Type::Error must render as a distinct non-language marker,
// never as "ignotum" (which is the Primitive::Ignotum spelling).
#[test]
fn error_never_renders_as_ignotum() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let error_ty = types.intern(Type::Error);
    let ignotum_ty = types.primitive(Primitive::Unknown);

    let dummy = |_: DefId| String::new();
    let error_str = format_faber_type(error_ty, &types, &interner, &dummy);
    let ignotum_str = format_faber_type(ignotum_ty, &types, &interner, &dummy);

    assert_ne!(
        error_str, ignotum_str,
        "Type::Error and Primitive::Ignotum must render differently"
    );
    assert!(
        error_str.contains("error"),
        "Type::Error must render an error marker, got \"{error_str}\""
    );
}

/// The spaced-glyph ruling: ranged types reaching the emitted Rust annotation
/// comments print the glyph space-padded. The ranged policy keeps its
/// half-open spelling (the high end prints exclusive); the list length range
/// prints inclusive.
#[test]
fn ranged_types_pad_the_range_glyph() {
    use radix_types::{IntPolicy, NumericWidth};

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let number = types.primitive(Primitive::Int);
    let ranged_list = types.ranged_array(number, 1, Some(8));
    let policy_cell = types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, -2, 2);
    let trapping_float = types.ranged_float(
        radix_types::FloatPolicy::Trapping,
        NumericWidth::F32,
        0.0,
        1.0,
        true,
    );
    let saturating_float = types.ranged_float(
        radix_types::FloatPolicy::Saturating,
        NumericWidth::F64,
        0.0,
        f64::INFINITY,
        false,
    );

    let dummy = |_: DefId| String::new();
    assert_eq!(
        format_faber_type(ranged_list, &types, &interner, &dummy),
        "lista<numerus, 1 … 8>"
    );
    assert_eq!(
        format_faber_type(policy_cell, &types, &interner, &dummy),
        "exactus<i32, -2 ‥ 3>"
    );
    assert_eq!(
        format_faber_type(trapping_float, &types, &interner, &dummy),
        "exactus<f32, 0.0 … 1.0>"
    );
    assert_eq!(
        format_faber_type(saturating_float, &types, &interner, &dummy),
        "saturatus<f64, 0.0 ‥ ∞>"
    );
}

#[test]
fn capacity_holes_format_with_size_marker() {
    use radix_types::IndexExpr;

    let mut types = TypeTable::new();
    let interner = Interner::new();
    let number = types.primitive(Primitive::Int);
    let f32_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let hole = types.intern_index(IndexExpr::Unspecified);
    let four = types.intern_index(IndexExpr::Literal(4));
    let bracket_four = types.intern_index(IndexExpr::Tuple(vec![four]));

    let bounded_list = types.intern(Type::BoundedArray {
        element: number,
        capacity: hole,
    });
    let bounded_text = types.intern(Type::BoundedString { capacity: hole });
    let bounded_ascii = types.intern(Type::BoundedAscii { capacity: hole });
    let bounded_queue = types.intern(Type::BoundedQueue {
        element: number,
        capacity: hole,
    });
    let bounded_stack = types.intern(Type::BoundedStack {
        element: number,
        capacity: hole,
    });
    let vec_hole = types.intern(Type::Vector(f32_ty, hole));
    let vec_bracket = types.intern(Type::Vector(f32_ty, bracket_four));

    let dummy = |_: DefId| String::new();
    assert_eq!(
        format_faber_type(bounded_list, &types, &interner, &dummy),
        "lista<numerus, size _>"
    );
    assert_eq!(
        format_faber_type(bounded_text, &types, &interner, &dummy),
        "textus<size _>"
    );
    assert_eq!(
        format_faber_type(bounded_ascii, &types, &interner, &dummy),
        "ascii<size _>"
    );
    assert_eq!(
        format_faber_type(bounded_queue, &types, &interner, &dummy),
        "queue<numerus, size _>"
    );
    assert_eq!(
        format_faber_type(bounded_stack, &types, &interner, &dummy),
        "stack<numerus, size _>"
    );
    assert_eq!(
        format_faber_type(vec_hole, &types, &interner, &dummy),
        "vector<f32, size _>"
    );
    assert_eq!(
        format_faber_type(vec_bracket, &types, &interner, &dummy),
        "vector<f32, [4]>"
    );
}
