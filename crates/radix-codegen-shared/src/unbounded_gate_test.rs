use super::reject_unbounded_integer;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn exempt_targets_pass_and_non_exempt_refuse_shared_inf_gate() {
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Int, NumericWidth::Inf);

    assert!(reject_unbounded_integer(&types, Target::HirPython).is_ok());
    assert!(reject_unbounded_integer(&types, Target::HirC).is_err());
}
