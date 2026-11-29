//! Package-route class-field materialization refuses a recursive generic field graph.
use super::*;
use radix_types::AppliedArg;
use std::collections::HashMap;

/// A recursive generic genus field must refuse through the package route with the named
/// issue instead of looping the fixed-point rescan.
#[test]
fn package_field_materialization_refuses_a_recursive_generic_field_graph() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Numerus, radix_types::NumericWidth::I32);
    let mut interner = Interner::new();
    let t_param = interner.intern("T");
    let next = interner.intern("next");

    let rec_def = DefId(41);
    let rec_struct = types.intern(Type::Struct(rec_def));
    let element_param = types.intern(Type::Param(t_param));
    let pair_param = types.intern(Type::Tuple(vec![element_param, element_param]));
    let declared_next = MirType::semantic(types.intern(Type::Applied(rec_struct, vec![AppliedArg::Type(pair_param)])));
    let concrete_pair = types.intern(Type::Tuple(vec![i32_ty, i32_ty]));
    types.intern(Type::Applied(rec_struct, vec![AppliedArg::Type(concrete_pair)]));

    let mut struct_fields = HashMap::new();
    struct_fields.insert(rec_def, HashMap::from_iter([(next, declared_next)]));
    let mut struct_type_params = HashMap::new();
    struct_type_params.insert(rec_def, vec![t_param]);
    let metadata = PackageStructMetadata { struct_fields: &struct_fields, struct_type_params: &struct_type_params };

    let mut program = MirProgram { functions: Vec::new() };
    let errors = package_instantiate::instantiate_merged_generic_calls(
        &mut program,
        &[],
        &[],
        &mut types,
        &interner,
        Some(&metadata),
    )
    .expect_err("a recursive applied-class field graph must refuse, not loop");
    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].issue,
        "invalid_mir_applied_class_field_materialization_limit_exceeded"
    );
}
