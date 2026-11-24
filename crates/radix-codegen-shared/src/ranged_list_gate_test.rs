use super::*;
use radix_types::{IndexExpr, IntPolicy, NumericWidth, Primitive, Type};

#[test]
fn clif_admits_the_range_carrier_for_ranged_lists() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Numerus);
    types.intern(Type::RangedArray {
        element,
        min: 1,
        max: None,
    });

    assert!(reject_ranged_list_type(&types, Target::MirClif).is_ok());
    assert!(reject_ranged_list_type(&types, Target::HirGo).is_err());
}

/// A witness-ended range is refused by name wherever the run-time store check is missing,
/// including the interpreter, which admits ordinary ranged stores.
#[test]
fn witness_ended_ranges_are_refused_by_name_without_a_run_time_store_check() {
    let mut types = TypeTable::new();
    let zero = types.intern_index(IndexExpr::Literal(0));
    let n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, n);

    for target in [Target::MirStepper, Target::MirLlvm] {
        let error = reject_ranged_int_type(&types, target)
            .expect_err("a witness-ended store needs a run-time check this target lacks");
        assert_eq!(
            radix_diagnostics::parse_arg_value(&error.args, "issue").as_deref(),
            Some("ranged_witness_store_not_built_not_yet"),
            "{target:?}"
        );
    }
    assert!(reject_ranged_int_type(&types, Target::MirClif).is_ok());
}
