use super::reject_unbounded_integer;
use radix_target::Target;
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn native_integer_haskell_is_exempt_from_the_shared_inf_gate() {
    let mut types = TypeTable::new();
    types.sized_numeric(Primitive::Numerus, NumericWidth::Inf);

    assert!(reject_unbounded_integer(&types, Target::HirHaskell).is_ok());
    assert!(reject_unbounded_integer(&types, Target::HirCobol).is_err());
}
