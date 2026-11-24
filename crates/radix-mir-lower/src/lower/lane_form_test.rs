//! Whole-grid reduction result-cell admission pins.

use super::*;
use radix_types::{NumericWidth, Primitive as TypesPrimitive};

#[test]
fn a_whole_grid_reduction_result_cell_takes_a_scalar_or_an_optional_scalar() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(TypesPrimitive::Numerus, NumericWidth::I32);
    let value = types.sized_numeric(TypesPrimitive::Fractus, NumericWidth::F32);
    let flag = types.primitive(TypesPrimitive::Bivalens);
    let none = types.primitive(TypesPrimitive::Nihil);
    let optional_index = types.option(index);
    let optional_value = types.intern(Type::Union(vec![value, none]));
    let optional_flag = types.intern(Type::Union(vec![flag, none]));
    let aliased_value = types.intern(Type::Alias(DefId(1), optional_value));
    let tuple = types.intern(Type::Tuple(vec![index, value]));
    assert!(grid_result_form(&types, index));
    assert!(grid_result_form(&types, value));
    assert!(grid_result_form(&types, optional_index));
    assert!(grid_result_form(&types, optional_value));
    assert!(grid_result_form(&types, optional_flag));
    assert!(grid_result_form(&types, aliased_value));
    assert!(!grid_result_form(&types, tuple));

    // A sized numeric spelling reaches this admission but the kernel ABI has no scalar cell
    // for it, so signature synthesis refuses the payload by name. This pins where the two
    // predicates disagree rather than leaving it to a launch.
    let sized = types.sized_numeric(TypesPrimitive::Numerus, NumericWidth::I16);
    let optional_sized = types.intern(Type::Union(vec![sized, none]));
    assert!(grid_result_form(&types, sized));
    assert!(grid_result_form(&types, optional_sized));
}
