use super::*;

#[test]
fn runtime_shape_conflicts_reach_tensors_inside_lists() {
    let mut types = TypeTable::new();
    let parameter = Symbol(10);
    let size_parameter = types.intern_index(IndexExpr::Param(parameter));
    let first_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(20))));
    let second_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(21))));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size_parameter, four]));
    let first_shape = types.intern_index(IndexExpr::Tuple(vec![first_origin, four]));
    let scalar = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let expected_tensor = types.tensor_with_shape(scalar, shape);
    let actual_tensor = types.tensor_with_shape(scalar, first_shape);
    let expected = types.array(expected_tensor);
    let actual = types.array(actual_tensor);
    let mut bindings = MirShapeBindings::default();
    bindings.insert(parameter, second_origin);
    let mut conflicts = Vec::new();

    collect_runtime_shape_conflicts(&types, expected, actual, &bindings, &mut conflicts);

    assert_eq!(conflicts, [RuntimeShapeConflict { parameter, axis: 0, applied_size: false }]);
}

#[test]
fn runtime_shape_conflicts_include_applied_class_sizes() {
    let mut types = TypeTable::new();
    let parameter = Symbol(11);
    let size_parameter = types.intern_index(IndexExpr::Param(parameter));
    let first_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(22))));
    let second_origin = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(23))));
    let structure = types.intern(Type::Struct(DefId(24)));
    let expected = types.intern(Type::Applied(structure, vec![radix_types::AppliedArg::Size(size_parameter)]));
    let actual = types.intern(Type::Applied(structure, vec![radix_types::AppliedArg::Size(first_origin)]));
    let mut bindings = MirShapeBindings::default();
    bindings.insert(parameter, second_origin);
    let mut conflicts = Vec::new();

    collect_runtime_shape_conflicts(&types, expected, actual, &bindings, &mut conflicts);

    assert_eq!(conflicts, [RuntimeShapeConflict { parameter, axis: 0, applied_size: true }]);
}

#[test]
fn runtime_shape_check_can_authorize_a_class_field_witness() {
    let mut types = TypeTable::new();
    let parameter = Symbol(12);
    let field = Symbol(13);
    let witness = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
        parameter: 0,
        fields: vec![field],
        axis: 1,
    }));
    let first = MirShapeExpr::TensorFieldAxis { argument: 0, fields: vec![field], axis: 1 };
    let current = MirShapeExpr::TensorFieldAxis { argument: 1, fields: vec![field], axis: 1 };
    let check = MirShapeCheck {
        relations: vec![MirShapeRelation { left: first.clone(), right: current }],
        size_bindings: vec![MirShapeBinding { parameter: 0, witness: first }],
    };
    let params = [OrderedParam { name: parameter, kind: ParamKind::Magnitudo, runtime_witness: Some(witness) }];
    let conflicts = [RuntimeShapeConflict { parameter, axis: 0, applied_size: true }];

    assert!(shape_check_authorizes_runtime_conflicts(
        &types,
        Some(&check),
        &params,
        &conflicts,
        1
    ));
}

#[test]
fn float_shape_extent_checks_exact_u64_range() {
    assert_eq!(float_shape_extent(0.0), Some(0));
    assert_eq!(float_shape_extent(42.0), Some(42));
    assert_eq!(float_shape_extent(f64::from_bits(0x43ef_ffff_ffff_ffff)), Some(u64::MAX - 2047));
    assert_eq!(float_shape_extent(18_446_744_073_709_551_616.0), None);
    assert_eq!(float_shape_extent(1.5), None);
    assert_eq!(float_shape_extent(-1.0), None);
    assert_eq!(float_shape_extent(f64::INFINITY), None);
}

#[test]
fn affine_formal_axis_terms_are_stable_formal_carrier_witnesses() {
    let mut types = TypeTable::new();
    let axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    let one_past = types.intern_index(IndexExpr::Affine { base: axis, offset: 1 });
    // `N` of `fn drop_one<size N>(tensor<f32, [N - 1]>)` is witnessed as `axis + 1`.
    assert!(formal_runtime_witness(&types, one_past));
    // A caller-local scalar binding is never a formal carrier, affine or not.
    let local = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(7))));
    let local_offset = types.intern_index(IndexExpr::Affine { base: local, offset: 1 });
    assert!(!formal_runtime_witness(&types, local));
    assert!(!formal_runtime_witness(&types, local_offset));
}

#[test]
fn field_axis_formal_witnesses_key_by_the_caller_origin() {
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let field = interner.intern("sc");
    // `C` of `fn feed<size C>(mut Session<size C> s)` is witnessed as the axis of
    // a tensor field inside the class argument, not a direct parameter axis.
    let field_axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
        parameter: 0,
        fields: vec![field],
        axis: 1,
    }));
    let direct_axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
        parameter: 0,
        axis: 0,
    }));
    // Both are stable formal carriers, but only the direct axis is bridged to a
    // caller's runtime argument by the formal-axis wildcard at validation.
    assert!(formal_runtime_witness(&types, field_axis));
    assert!(formal_witness_is_field_axis(&types, field_axis));
    assert!(formal_runtime_witness(&types, direct_axis));
    assert!(!formal_witness_is_field_axis(&types, direct_axis));
    // An aggregate-carried size has no such bridge, so a caller-local origin is
    // never mistaken for the field-axis formal it must be keyed against.
    let local = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(8))));
    assert!(!formal_witness_is_field_axis(&types, local));
}
