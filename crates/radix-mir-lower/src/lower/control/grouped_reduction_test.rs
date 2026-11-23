//! Whole-grid reduction node result-cell admission pins.

use super::*;
use radix_types::NumericWidth;

#[test]
fn a_grid_result_form_accepts_the_optional_spellings_lane_selection_accepts() {
    let mut types = TypeTable::new();
    let index = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let value = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let flag = types.primitive(Primitive::Bivalens);
    let none = types.primitive(Primitive::Nihil);
    let optional_index = types.option(index);
    let optional_value = types.intern(Type::Union(vec![value, none]));
    let optional_flag = types.intern(Type::Union(vec![flag, none]));
    let aliased_value = types.intern(Type::Alias(DefId(1), optional_value));
    let tuple = types.intern(Type::Tuple(vec![index, value]));

    for result in [
        index,
        value,
        optional_index,
        optional_value,
        optional_flag,
        aliased_value,
    ] {
        assert!(
            filum_reduce_result_form(&types, result, MirFilumForm::Grid, false),
            "the grid node takes every result cell lane selection admits"
        );
    }
    assert!(!filum_reduce_result_form(&types, tuple, MirFilumForm::Grid, false));
    assert!(!filum_reduce_result_form(&types, optional_value, MirFilumForm::Nested, false));
    assert!(!filum_reduce_result_form(&types, optional_value, MirFilumForm::Declared, false));
}
