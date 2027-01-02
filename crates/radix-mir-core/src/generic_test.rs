use super::*;
use radix_types::{BitsWidth, DefId, IndexExpr, Primitive, RuntimeExtentId, SemanticParamMode};

/// Build a self-referential Alias: `Alias(_, TypeId(n))` interned at index `n`.
fn self_cyclic_alias(types: &mut TypeTable, def: u32) -> TypeId {
    let next = u32::try_from(types.type_count()).expect("type table fits u32");
    types.intern(Type::Alias(DefId(def), TypeId(next)))
}

/// Two-node Alias cycle: A → B → A.
fn mutual_cyclic_aliases(types: &mut TypeTable) -> (TypeId, TypeId) {
    let n = u32::try_from(types.type_count()).expect("type table fits u32");
    let a = types.intern(Type::Alias(DefId(1), TypeId(n + 1)));
    let b = types.intern(Type::Alias(DefId(2), TypeId(n)));
    assert_eq!(a, TypeId(n));
    assert_eq!(b, TypeId(n + 1));
    (a, b)
}

#[test]
fn alias_cycle_self_terminates() {
    let mut types = TypeTable::new();
    let cyclic = self_cyclic_alias(&mut types, 10);
    // Pure cyclic Alias has no Param, so bind_generic_type_witness would
    // early-return true via type_contains_param. Pair the cycle with a
    // Param so try_bind walks the Alias arm and hits the seen-set guard.
    let param = types.intern(Type::Param(Symbol(99)));
    let expected = types.map(cyclic, param);
    let number = types.primitive(Primitive::Int);
    let actual = types.map(number, number);
    let mut bindings = MirGenericBindings::default();

    // Must return false rather than overflow the stack.
    assert!(!bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert!(bindings.is_empty());
}

#[test]
fn alias_cycle_mutual_terminates() {
    let mut types = TypeTable::new();
    let (a, _b) = mutual_cyclic_aliases(&mut types);
    let param = types.intern(Type::Param(Symbol(98)));
    let expected = types.map(a, param);
    let number = types.primitive(Primitive::Int);
    let actual = types.map(number, number);
    let mut bindings = MirGenericBindings::default();

    assert!(!bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert!(bindings.is_empty());
}

#[test]
fn acyclic_alias_binds_param() {
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(42)));
    let alias = types.intern(Type::Alias(DefId(7), param));
    let number = types.primitive(Primitive::Int);
    let mut bindings = MirGenericBindings::default();

    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(alias),
        MirType::semantic(number),
        &mut bindings,
    ));
    assert_eq!(
        bindings.get(&Symbol(42)).copied().map(MirType::semantic_id),
        Some(number)
    );
}

#[test]
fn shared_param_in_map_still_binds() {
    // Regression: path-local Alias seen-set must not break DAG sharing of
    // the same Param TypeId in map key and value positions.
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(1)));
    let map_expected = types.map(param, param);
    let number = types.primitive(Primitive::Int);
    let map_actual = types.map(number, number);
    let mut bindings = MirGenericBindings::default();

    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(map_expected),
        MirType::semantic(map_actual),
        &mut bindings,
    ));
    assert_eq!(
        bindings.get(&Symbol(1)).copied().map(MirType::semantic_id),
        Some(number)
    );
}

#[test]
fn shared_alias_in_map_still_binds() {
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(3)));
    let alias = types.intern(Type::Alias(DefId(9), param));
    let map_expected = types.map(alias, alias);
    let text = types.primitive(Primitive::String);
    let map_actual = types.map(text, text);
    let mut bindings = MirGenericBindings::default();

    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(map_expected),
        MirType::semantic(map_actual),
        &mut bindings,
    ));
    assert_eq!(
        bindings.get(&Symbol(3)).copied().map(MirType::semantic_id),
        Some(text)
    );
}

#[test]
fn bounded_byte_list_witness_binds_generic_container() {
    let mut types = TypeTable::new();
    let type_param = Symbol(201);
    let size_param = Symbol(202);
    let element = types.intern(Type::Param(type_param));
    let formal_capacity = types.intern_index(IndexExpr::Param(size_param));
    let actual_capacity = types.intern_index(IndexExpr::Literal(3));
    let expected = types.bounded_array(element, formal_capacity);
    let actual = types.bounded_octeti(actual_capacity);
    let byte_element = types.bits(BitsWidth::B8);
    let mut type_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();

    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut type_bindings,
        &mut shape_bindings,
    ));
    assert_eq!(
        type_bindings
            .get(&type_param)
            .copied()
            .map(MirType::semantic_id),
        Some(byte_element)
    );
    assert_eq!(
        shape_bindings.get(&size_param).copied(),
        Some(actual_capacity)
    );
}

#[test]
fn bounded_bytes_witness_binds_forwarded_size() {
    let mut types = TypeTable::new();
    let size_param = Symbol(203);
    let formal_capacity = types.intern_index(IndexExpr::Param(size_param));
    let actual_capacity = types.intern_index(IndexExpr::Literal(2));
    let expected = types.bounded_octeti(formal_capacity);
    let actual = types.bounded_octeti(actual_capacity);
    let mut type_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();

    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut type_bindings,
        &mut shape_bindings,
    ));
    assert_eq!(
        shape_bindings.get(&size_param).copied(),
        Some(actual_capacity)
    );

    let other_capacity = types.intern_index(IndexExpr::Literal(3));
    let other = types.bounded_octeti(other_capacity);
    assert!(!bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(other),
        &mut type_bindings,
        &mut shape_bindings,
    ));
}

#[test]
fn generic_bounded_byte_list_instantiation_uses_byte_buffer_carrier() {
    let mut types = TypeTable::new();
    let type_param = Symbol(301);
    let size_param = Symbol(302);
    let element = types.intern(Type::Param(type_param));
    let formal_capacity = types.intern_index(IndexExpr::Param(size_param));
    let generic = types.bounded_array(element, formal_capacity);
    let byte_element = types.bits(BitsWidth::B8);
    let capacity = types.intern_index(IndexExpr::Literal(3));
    let mut type_bindings = MirGenericBindings::default();
    type_bindings.insert(type_param, MirType::semantic(byte_element));
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(size_param, capacity);

    let instantiated = instantiate_generic_type_with_shapes(
        &mut types,
        MirType::semantic(generic),
        &type_bindings,
        &shape_bindings,
        Span::default(),
    )
    .expect("bounded byte-list generic should instantiate");
    let Type::BoundedBytes {
        capacity: actual_capacity,
    } = types.get(instantiated.semantic_id())
    else {
        panic!(
            "b8 generic bounded list lost its octeti carrier: {:?}",
            types.get(instantiated.semantic_id())
        );
    };
    assert!(types.index_equals(*actual_capacity, capacity));
}

#[test]
fn aliased_bounded_list_instantiation_selects_byte_carrier_only_for_b8() {
    let mut types = TypeTable::new();
    let capacity = types.intern_index(IndexExpr::Literal(3));
    for width in [BitsWidth::B8, BitsWidth::B32] {
        let bits = types.bits(width);
        let alias = types.intern(Type::Alias(DefId(700), bits));
        let nested = types.intern(Type::Alias(DefId(701), alias));
        let list = types.bounded_array(nested, capacity);
        let result = instantiate_generic_type_with_shapes(
            &mut types,
            MirType::semantic(list),
            &MirGenericBindings::default(),
            &MirShapeBindings::default(),
            Span::default(),
        )
        .expect("aliased bounded list should instantiate");
        match (width, types.get(result.semantic_id())) {
            (BitsWidth::B8, Type::BoundedBytes { capacity: actual }) => {
                assert!(types.index_equals(*actual, capacity))
            }
            (
                BitsWidth::B32,
                Type::BoundedArray {
                    element,
                    capacity: actual,
                },
            ) => {
                assert_eq!(*element, nested);
                assert!(types.index_equals(*actual, capacity));
            }
            (_, other) => panic!("unexpected bounded list carrier: {other:?}"),
        }
    }
}

#[test]
fn union_backtracking_binds_without_clone() {
    let mut types = TypeTable::new();
    let t = types.intern(Type::Param(Symbol(10)));
    let u = types.intern(Type::Param(Symbol(11)));
    let v = types.intern(Type::Param(Symbol(12)));
    let expected = types.intern(Type::Union(vec![t, u, v]));

    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let bivalens = types.primitive(Primitive::Bool);
    // Permuted actual order forces backtracking past first candidates.
    let actual = types.intern(Type::Union(vec![bivalens, text, number]));

    let mut bindings = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert_eq!(bindings.len(), 3);
    assert_eq!(
        bindings.get(&Symbol(10)).copied().map(MirType::semantic_id),
        Some(text)
    );
    assert_eq!(
        bindings.get(&Symbol(11)).copied().map(MirType::semantic_id),
        Some(number)
    );
    assert_eq!(
        bindings.get(&Symbol(12)).copied().map(MirType::semantic_id),
        Some(bivalens)
    );
}

#[test]
fn union_mismatch_undoes_partial_bindings() {
    let mut types = TypeTable::new();
    let t = types.intern(Type::Param(Symbol(20)));
    let number = types.primitive(Primitive::Int);
    let expected = types.intern(Type::Union(vec![t, number]));

    let text = types.primitive(Primitive::String);
    let float = types.primitive(Primitive::Float);
    let actual = types.intern(Type::Union(vec![text, float]));

    let mut bindings = MirGenericBindings::default();
    assert!(!bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    // Failed candidate must not leak Param bindings into the caller's map.
    assert!(bindings.is_empty());
}

#[test]
fn union_mismatch_preserves_preexisting_bindings() {
    let mut types = TypeTable::new();
    let t = types.intern(Type::Param(Symbol(20)));
    let number = types.primitive(Primitive::Int);
    let expected = types.intern(Type::Union(vec![t, number]));
    let text = types.primitive(Primitive::String);
    let float = types.primitive(Primitive::Float);
    let actual = types.intern(Type::Union(vec![text, float]));
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(99), MirType::semantic(number));

    assert!(!bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[&Symbol(99)].semantic_id(), number);
}

#[test]
fn union_backtracking_preserves_existing_bindings_on_success() {
    let mut types = TypeTable::new();
    let t = types.intern(Type::Param(Symbol(20)));
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let expected = types.intern(Type::Union(vec![t, number]));
    let actual = types.intern(Type::Union(vec![number, text]));
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(99), MirType::semantic(number));

    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert_eq!(bindings.len(), 2);
    assert_eq!(bindings[&Symbol(20)].semantic_id(), text);
    assert_eq!(bindings[&Symbol(99)].semantic_id(), number);
}

#[test]
fn union_backtracking_bounded_n8() {
    // N=8 → up to 8! = 40320 permutation paths. Without per-candidate
    // clone this must terminate quickly with one shared bindings map.
    let mut types = TypeTable::new();
    let params: Vec<TypeId> = (0..8)
        .map(|i| types.intern(Type::Param(Symbol(100 + i))))
        .collect();
    let expected = types.intern(Type::Union(params.clone()));

    let primitives = [
        Primitive::Int,
        Primitive::String,
        Primitive::Bool,
        Primitive::Float,
        Primitive::Bytes,
        Primitive::Ascii,
        Primitive::Instant,
        Primitive::Json,
    ];
    // Reverse order so the first expected member matches last actual.
    let actual_members: Vec<TypeId> = primitives
        .iter()
        .rev()
        .map(|p| types.primitive(*p))
        .collect();
    let actual = types.intern(Type::Union(actual_members));

    let mut bindings = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert_eq!(bindings.len(), 8);
}

#[test]
fn promissum_failable_instantiation_finds_interned() {
    // Regression: generic instantiation of an already-interned
    // PromissumFailable must resolve through ExistingTypeIndex. Without the
    // type_matches_candidate arm (same latent gap AsyncCursor had), the
    // find falls through and reports "instantiated generic type is missing
    // semantic metadata" even though the concrete type is interned.
    let mut types = TypeTable::new();
    let success = types.primitive(Primitive::Int);
    let alternate = types.primitive(Primitive::String);

    // Concrete promissum-failable already interned in the module.
    let interned = types.intern(Type::PromiseFailable(success, alternate));

    // Generic shape `promissum-failable<T, U>`.
    let success_param = types.intern(Type::Param(Symbol(50)));
    let alternate_param = types.intern(Type::Param(Symbol(51)));
    let generic = types.intern(Type::PromiseFailable(success_param, alternate_param));

    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(50), MirType::semantic(success));
    bindings.insert(Symbol(51), MirType::semantic(alternate));

    let resolved = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .expect("generic PromissumFailable instantiation must resolve against the interned type");
    assert_eq!(resolved.semantic_id(), interned);
}

#[test]
fn generic_failable_function_type_instantiates_with_error_half() {
    // Regression: `fn<T>(string) → T ⇥ E` must keep its error half through
    // generic instantiation. Only the ret type is generic here; dropping
    // `err` would silently erase the call's failure channel.
    let mut types = TypeTable::new();
    let t = types.intern(Type::Param(Symbol(60)));
    let string = types.primitive(Primitive::String);
    let err = types.primitive(Primitive::Int);

    let generic = types.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: string,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: t,
        err: Some(err),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    // Read-only path: the concrete signature is already interned.
    let concrete = types.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: string,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: string,
        err: Some(err),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));

    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(60), MirType::semantic(string));

    let resolved = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .expect("generic failable function instantiation must resolve against the interned type");
    assert_eq!(resolved.semantic_id(), concrete);
    match types.get(resolved.semantic_id()) {
        Type::Func(sig) => assert_eq!(sig.err, Some(err)),
        other => panic!("expected Func, got {other:?}"),
    }

    // Interning path: the concrete signature is not pre-interned.
    let mut fresh = TypeTable::new();
    let fresh_t = fresh.intern(Type::Param(Symbol(60)));
    let fresh_string = fresh.primitive(Primitive::String);
    let fresh_err = fresh.primitive(Primitive::Int);
    let fresh_generic = fresh.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: fresh_string,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: fresh_t,
        err: Some(fresh_err),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let mut fresh_bindings = MirGenericBindings::default();
    fresh_bindings.insert(Symbol(60), MirType::semantic(fresh_string));

    let interned = instantiate_generic_type_with_shapes(
        &mut fresh,
        MirType::semantic(fresh_generic),
        &fresh_bindings,
        &MirShapeBindings::default(),
        Span::default(),
    )
    .expect("generic failable function interning instantiation must succeed");
    match fresh.get(interned.semantic_id()) {
        Type::Func(sig) => assert_eq!(sig.err, Some(fresh_err)),
        other => panic!("expected Func, got {other:?}"),
    }
}

#[test]
fn bounded_ascii_instantiation_finds_interned() {
    // Same latent gap as PromissumFailable: BoundedAscii was missing from
    // type_matches_candidate, so Convert-to-ascii<N> failed MIR instantiate
    // with "missing semantic metadata" even though ascii<N> was interned.
    let mut types = TypeTable::new();
    let n2 = types.intern_index(radix_types::IndexExpr::Literal(2));
    let interned = types.bounded_ascii(n2);

    let resolved = instantiate_existing_generic_type(
        &types,
        MirType::semantic(interned),
        &MirGenericBindings::default(),
        Span::default(),
    )
    .expect("BoundedAscii instantiation must find the interned type");
    assert_eq!(resolved.semantic_id(), interned);
}

#[test]
fn queue_stack_instantiation_finds_interned() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let param = types.intern(Type::Param(Symbol(62)));
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(62), MirType::semantic(number));

    for interned in [types.queue(number), types.stack(number)] {
        let generic = match types.get(interned) {
            Type::Queue(_) => types.queue(param),
            Type::Stack(_) => types.stack(param),
            other => panic!("expected queue or stack, got {other:?}"),
        };
        let resolved = instantiate_existing_generic_type(
            &types,
            MirType::semantic(generic),
            &bindings,
            Span::default(),
        )
        .expect("queue/stack instantiation must find the interned type");
        assert_eq!(resolved.semantic_id(), interned);
    }

    let capacity = types.intern_index(radix_types::IndexExpr::Literal(3));
    for interned in [
        types.bounded_queue(number, capacity),
        types.bounded_stack(number, capacity),
    ] {
        let generic = match types.get(interned) {
            Type::BoundedQueue { capacity, .. } => types.bounded_queue(param, *capacity),
            Type::BoundedStack { capacity, .. } => types.bounded_stack(param, *capacity),
            other => panic!("expected bounded queue or stack, got {other:?}"),
        };
        let resolved = instantiate_existing_generic_type(
            &types,
            MirType::semantic(generic),
            &bindings,
            Span::default(),
        )
        .expect("bounded queue/stack instantiation must find the interned type");
        assert_eq!(resolved.semantic_id(), interned);
    }
}

#[test]
fn matrix_instantiation_finds_interned() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let shape = types.rank0_shape();
    let interned = types.intern(Type::Matrix(number, shape));

    let param = types.intern(Type::Param(Symbol(60)));
    let generic = types.intern(Type::Matrix(param, shape));

    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(60), MirType::semantic(number));

    let resolved = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .expect("generic Matrix instantiation must resolve against the interned type");
    assert_eq!(resolved.semantic_id(), interned);
}

#[test]
fn atomic_instantiation_finds_interned() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let interned = types.intern(Type::Atomic(number));

    let param = types.intern(Type::Param(Symbol(61)));
    let generic = types.intern(Type::Atomic(param));

    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(61), MirType::semantic(number));

    let resolved = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .expect("generic Atomic instantiation must resolve against the interned type");
    assert_eq!(resolved.semantic_id(), interned);
}

// ---------------------------------------------------------------------------
// 4A — shape-param binding and substitution
// ---------------------------------------------------------------------------

fn shape_2x8(types: &mut TypeTable) -> IndexId {
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    types.intern_index(IndexExpr::Tuple(vec![lit2, lit8]))
}

fn shape_bd(types: &mut TypeTable) -> IndexId {
    let b = types.intern_index(IndexExpr::Param(Symbol(200)));
    let d = types.intern_index(IndexExpr::Param(Symbol(201)));
    types.intern_index(IndexExpr::Tuple(vec![b, d]))
}

fn f32_ty(types: &mut TypeTable) -> TypeId {
    types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32)
}

#[test]
fn witness_binds_shape_params_from_tensor_shapes() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let expected_shape = shape_bd(&mut types);
    let expected = types.intern(Type::Tensor(element, expected_shape));
    let actual_shape = shape_2x8(&mut types);
    let actual = types.intern(Type::Tensor(element, actual_shape));

    let mut bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shape_bindings,
    ));
    assert_eq!(shape_bindings.len(), 2);
    let b = shape_bindings.get(&Symbol(200)).copied().expect("B bound");
    let d = shape_bindings.get(&Symbol(201)).copied().expect("D bound");
    assert_eq!(types.get_index(b), &IndexExpr::Literal(2));
    assert_eq!(types.get_index(d), &IndexExpr::Literal(8));
}

#[test]
fn witness_binds_type_and_capacity_params_from_bounded_arrays() {
    let mut types = TypeTable::new();
    let element_param = types.intern(Type::Param(Symbol(300)));
    let capacity_param = types.intern_index(IndexExpr::Param(Symbol(301)));
    let expected = types.bounded_array(element_param, capacity_param);
    let element = f32_ty(&mut types);
    let literal_three = types.intern_index(IndexExpr::Literal(3));
    let actual = types.bounded_array(element, literal_three);

    let mut bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shape_bindings,
    ));
    let bound = bindings.get(&Symbol(300)).copied().expect("T bound");
    assert!(types.equals(bound.semantic_id(), element));
    let capacity = shape_bindings.get(&Symbol(301)).copied().expect("N bound");
    assert_eq!(types.get_index(capacity), &IndexExpr::Literal(3));
}

#[test]
fn witness_binds_the_element_param_from_a_ranged_list() {
    let mut types = TypeTable::new();
    let element_param = types.intern(Type::Param(Symbol(310)));
    let expected = types.ranged_array(element_param, 1, None);
    let element = f32_ty(&mut types);
    let actual = types.ranged_array(element, 1, None);

    let mut bindings = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    let bound = bindings.get(&Symbol(310)).copied().expect("T bound");
    assert!(types.equals(bound.semantic_id(), element));
}

#[test]
fn witness_refuses_a_ranged_list_of_another_range() {
    let mut types = TypeTable::new();
    let element_param = types.intern(Type::Param(Symbol(311)));
    let expected = types.ranged_array(element_param, 1, None);
    let element = f32_ty(&mut types);
    let actual = types.ranged_array(element, 2, None);

    let mut bindings = MirGenericBindings::default();
    assert!(!bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
}

#[test]
fn union_mismatch_undoes_partial_shape_bindings() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let parameter = Symbol(230);
    let param_dim = types.intern_index(IndexExpr::Param(parameter));
    let expected_tensor = types.intern(Type::Tensor(element, param_dim));
    let number = types.primitive(Primitive::Int);
    let expected_member = types.tuple(vec![expected_tensor, number]);
    let expected = types.intern(Type::Union(vec![expected_member]));

    let actual_shape = shape_2x8(&mut types);
    let actual_tensor = types.intern(Type::Tensor(element, actual_shape));
    let text = types.primitive(Primitive::String);
    let actual_member = types.tuple(vec![actual_tensor, text]);
    let actual = types.intern(Type::Union(vec![actual_member]));

    let mut generic_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    assert!(!bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut generic_bindings,
        &mut shape_bindings,
    ));
    // The failed candidate bound the shape param from the tensor before the
    // tuple's second element mismatched; rollback must remove it.
    assert!(shape_bindings.is_empty());
}

#[test]
fn witness_inverts_exact_affine_and_divide_shape_dimensions() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let rows = Symbol(220);
    let columns = Symbol(221);
    let row_param = types.intern_index(IndexExpr::Param(rows));
    let column_param = types.intern_index(IndexExpr::Param(columns));
    let row_minus_one = types.intern_index(IndexExpr::Affine {
        base: row_param,
        offset: -1,
    });
    let column_half = types.intern_index(IndexExpr::Divide {
        numerator: column_param,
        divisor: 2,
    });
    let expected_shape = types.intern_index(IndexExpr::Tuple(vec![row_minus_one, column_half]));
    let three = types.intern_index(IndexExpr::Literal(3));
    let four = types.intern_index(IndexExpr::Literal(4));
    let four_by_three_shape = types.intern_index(IndexExpr::Tuple(vec![three, four]));
    let expected = types.intern(Type::Tensor(element, expected_shape));
    let actual = types.intern(Type::Tensor(element, four_by_three_shape));
    // The MIR binder reuses semantic index identities; it never creates a
    // guessed size absent from the analyzed type table.
    let eight = types.intern_index(IndexExpr::Literal(8));

    let mut bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shape_bindings,
    ));
    assert_eq!(shape_bindings.get(&rows), Some(&four));
    assert_eq!(shape_bindings.get(&columns), Some(&eight));
}

#[test]
fn witness_inverts_matching_runtime_affine_shape_without_erasing_origin() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let parameter = Symbol(222);
    let generic_base = types.intern_index(IndexExpr::Param(parameter));
    let runtime_base = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
        DefId(50),
    )));
    let expected_shape = types.intern_index(IndexExpr::Affine {
        base: generic_base,
        offset: -1,
    });
    let actual_shape = types.intern_index(IndexExpr::Affine {
        base: runtime_base,
        offset: -1,
    });
    let expected = types.intern(Type::Tensor(element, expected_shape));
    let actual = types.intern(Type::Tensor(element, actual_shape));

    let mut bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shape_bindings,
    ));
    assert_eq!(shape_bindings.get(&parameter), Some(&runtime_base));
}

#[test]
fn witness_matching_shape_operators_preserve_repeated_runtime_binding() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let parameter = Symbol(224);
    let generic = types.intern_index(IndexExpr::Param(parameter));
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
        50,
    ))));
    let other = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
        51,
    ))));
    let shapes = |types: &mut TypeTable, base| {
        let affine = types.intern_index(IndexExpr::Affine { base, offset: 1 });
        let scale = types.intern_index(IndexExpr::Scale { base, factor: 2 });
        let divide = types.intern_index(IndexExpr::Divide {
            numerator: base,
            divisor: 2,
        });
        types.intern_index(IndexExpr::Tuple(vec![affine, scale, divide]))
    };
    let expected_shape = shapes(&mut types, generic);
    let actual_shape = shapes(&mut types, runtime);
    let different_shape = shapes(&mut types, other);
    let expected = types.intern(Type::Tensor(element, expected_shape));
    let actual = types.intern(Type::Tensor(element, actual_shape));
    let different = types.intern(Type::Tensor(element, different_shape));
    let mut bindings = MirGenericBindings::default();
    let mut shapes = MirShapeBindings::default();
    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shapes
    ));
    assert_eq!(shapes.get(&parameter), Some(&runtime));
    assert!(!bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(different),
        &mut bindings,
        &mut shapes
    ));
    assert_eq!(shapes.get(&parameter), Some(&runtime));
}

#[test]
fn witness_accepts_identical_nongeneric_affine_and_divide_shapes() {
    let mut types = TypeTable::new();
    let literal = types.intern_index(IndexExpr::Literal(8));
    let affine = types.intern_index(IndexExpr::Affine {
        base: literal,
        offset: -1,
    });
    let divide = types.intern_index(IndexExpr::Divide {
        numerator: literal,
        divisor: 2,
    });
    let mut shape_bindings = MirShapeBindings::default();

    assert!(try_bind_index_witness(
        &types,
        affine,
        affine,
        &mut shape_bindings
    ));
    assert!(try_bind_index_witness(
        &types,
        divide,
        divide,
        &mut shape_bindings
    ));
}

#[test]
fn witness_rejects_contradictory_affine_shape_binding() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let parameter = Symbol(223);
    let generic_base = types.intern_index(IndexExpr::Param(parameter));
    let expected_shape = types.intern_index(IndexExpr::Affine {
        base: generic_base,
        offset: -1,
    });
    let actual_shape = types.intern_index(IndexExpr::Literal(3));
    let four = types.intern_index(IndexExpr::Literal(4));
    let five = types.intern_index(IndexExpr::Literal(5));
    let expected = types.intern(Type::Tensor(element, expected_shape));
    let actual = types.intern(Type::Tensor(element, actual_shape));

    let mut bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(parameter, five);
    assert!(!bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shape_bindings,
    ));
    assert_eq!(shape_bindings.get(&parameter), Some(&five));
    assert_ne!(shape_bindings.get(&parameter), Some(&four));
}

#[test]
fn witness_rejects_rank_mismatched_tensor_shapes() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    // Expected [B] against actual [2, 8] — rank mismatch must fail closed.
    let b = types.intern_index(IndexExpr::Param(Symbol(210)));
    let expected_shape = types.intern_index(IndexExpr::Tuple(vec![b]));
    let expected = types.intern(Type::Tensor(element, expected_shape));
    let actual_shape = shape_2x8(&mut types);
    let actual = types.intern(Type::Tensor(element, actual_shape));

    let mut bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    assert!(!bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shape_bindings,
    ));
    assert!(shape_bindings.is_empty());
}

#[test]
fn type_contains_param_walks_tensor_shapes() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let shape = shape_bd(&mut types);
    let generic = types.intern(Type::Tensor(element, shape));
    assert!(type_contains_param(&types, generic));

    let shape = shape_2x8(&mut types);
    let concrete = types.intern(Type::Tensor(element, shape));
    assert!(!type_contains_param(&types, concrete));
}

#[test]
fn instantiate_generic_type_with_shapes_substitutes_tensor_shape() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let shape = shape_bd(&mut types);
    let generic = types.intern(Type::Tensor(element, shape));

    let mut shape_bindings = MirShapeBindings::default();
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    shape_bindings.insert(Symbol(200), lit2);
    shape_bindings.insert(Symbol(201), lit8);

    let resolved = instantiate_generic_type_with_shapes(
        &mut types,
        MirType::semantic(generic),
        &MirGenericBindings::default(),
        &shape_bindings,
        Span::default(),
    )
    .expect("shape-param instantiation must resolve");

    let Type::Tensor(resolved_element, resolved_shape) = types.get(resolved.semantic_id()) else {
        panic!("resolved type is not a Tensor");
    };
    assert_eq!(*resolved_element, element);
    let dims = match types.get_index(*resolved_shape) {
        IndexExpr::Tuple(dims) => dims,
        other => panic!("resolved shape is not a tuple: {other:?}"),
    };
    assert_eq!(dims.len(), 2);
    for dim in dims {
        assert!(matches!(types.get_index(*dim), IndexExpr::Literal(_)));
    }
}

#[test]
fn instantiate_field_preserves_layout_and_substitutes_domain_and_element() {
    let mut types = TypeTable::new();
    let element = types.intern(Type::Param(Symbol(91)));
    let extent = types.intern_index(IndexExpr::Param(Symbol(92)));
    let domain = radix_types::SpaceRef::Specialize {
        base: Box::new(radix_types::SpaceRef::Named(DefId(90))),
        args: vec![radix_types::AppliedArg::Size(extent)],
    };
    let field = types.intern(Type::Field {
        domain,
        element,
        layout: radix_types::FieldLayout::Masked,
    });
    assert!(type_contains_param(&types, field));
    let scalar = types.primitive(Primitive::Float);
    let size = types.intern_index(IndexExpr::Literal(8));
    let mut generic = MirGenericBindings::default();
    generic.insert(Symbol(91), MirType::semantic(scalar));
    let mut shapes = MirShapeBindings::default();
    shapes.insert(Symbol(92), size);
    let resolved = instantiate_generic_type_with_shapes(
        &mut types,
        MirType::semantic(field),
        &generic,
        &shapes,
        Span::default(),
    )
    .expect("field substitution must resolve");
    let Type::Field {
        domain,
        element,
        layout,
    } = types.get(resolved.semantic_id())
    else {
        panic!("resolved type is not a field");
    };
    assert_eq!(*element, scalar);
    assert_eq!(*layout, radix_types::FieldLayout::Masked);
    assert!(
        matches!(domain, radix_types::SpaceRef::Specialize { base, args }
        if **base == radix_types::SpaceRef::Named(DefId(90))
            && args == &[radix_types::AppliedArg::Size(size)])
    );
    assert!(!type_contains_param(&types, resolved.semantic_id()));
}

#[test]
fn instantiate_space_witness_and_point_param_yield_same_point_type() {
    let mut types = TypeTable::new();
    let team_def = DefId(200);
    let other_def = DefId(201);
    let t_witness = DefId(210);
    let p_sym = Symbol(220);
    let size_sym = Symbol(221);
    let eight = types.intern_index(IndexExpr::Literal(8));
    let size_param = types.intern_index(IndexExpr::Param(size_sym));

    let team_ref = radix_types::SpaceRef::Named(team_def);
    let team_point = types.point(team_ref.clone());
    let specialized_team = radix_types::SpaceRef::Specialize {
        base: Box::new(team_ref.clone()),
        args: vec![radix_types::AppliedArg::Size(eight)],
    };

    // Form A: `point<T>` with `space T` witness.
    let form_a = types.point(radix_types::SpaceRef::Named(t_witness));
    // Form B: `P` with `point P` type parameter.
    let form_b = types.intern(Type::Param(p_sym));

    let mut space_bindings = MirSpaceBindings::default();
    space_bindings.insert(t_witness, team_ref.clone());
    let mut generic_bindings = MirGenericBindings::default();
    generic_bindings.insert(p_sym, MirType::semantic(team_point));
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(size_sym, eight);
    let index = ExistingTypeIndex::build(&types);

    let instantiated_a = instantiate_existing_generic_type_with_space_witnesses(
        &types,
        MirType::semantic(form_a),
        &MirGenericBindings::default(),
        &shape_bindings,
        &space_bindings,
        Span::default(),
        &index,
    )
    .expect("read-only space witness substitution must succeed");
    let instantiated_b = instantiate_existing_generic_type_with_space_witnesses(
        &types,
        MirType::semantic(form_b),
        &generic_bindings,
        &shape_bindings,
        &MirSpaceBindings::default(),
        Span::default(),
        &index,
    )
    .expect("read-only point type substitution must succeed");
    assert!(types.equals(instantiated_a.semantic_id(), instantiated_b.semantic_id()));
    assert!(types.equals(instantiated_a.semantic_id(), team_point));

    // Space witness bindings never satisfy `point P`, and point bindings never satisfy `space T`.
    assert!(
        instantiate_existing_generic_type_with_space_witnesses(
            &types,
            MirType::semantic(form_b),
            &MirGenericBindings::default(),
            &shape_bindings,
            &space_bindings,
            Span::default(),
            &index,
        )
        .is_err()
    );
    let unchanged_a = instantiate_existing_generic_type_with_space_witnesses(
        &types,
        MirType::semantic(form_a),
        &generic_bindings,
        &shape_bindings,
        &MirSpaceBindings::default(),
        Span::default(),
        &index,
    )
    .expect("unmatched space witness stays untouched");
    assert!(types.equals(unchanged_a.semantic_id(), form_a));

    // Originating `SpaceRef::Specialize` and `size N` witness are retained together.
    let nested_field = types.intern(Type::Field {
        domain: radix_types::SpaceRef::Specialize {
            base: Box::new(radix_types::SpaceRef::Named(t_witness)),
            args: vec![radix_types::AppliedArg::Size(size_param)],
        },
        element: types.primitive(Primitive::Float),
        layout: radix_types::FieldLayout::Compact,
    });
    let field_index = ExistingTypeIndex::build(&types);
    let instantiated_field = instantiate_generic_type_with_space_witnesses(
        &mut types,
        MirType::semantic(nested_field),
        &MirGenericBindings::default(),
        &shape_bindings,
        &space_bindings,
        Span::default(),
        &field_index,
    )
    .expect("mutable space witness + size substitution must succeed");
    assert!(matches!(
        types.get(instantiated_field.semantic_id()),
        Type::Field { domain, .. } if domain == &specialized_team
    ));

    // Distinct `space` witnesses remain distinct.
    let mut other_space_bindings = MirSpaceBindings::default();
    other_space_bindings.insert(t_witness, radix_types::SpaceRef::Named(other_def));
    let other_index = ExistingTypeIndex::build(&types);
    let other_instantiated = instantiate_generic_type_with_space_witnesses(
        &mut types,
        MirType::semantic(form_a),
        &MirGenericBindings::default(),
        &shape_bindings,
        &other_space_bindings,
        Span::default(),
        &other_index,
    )
    .expect("other space witness substitution must succeed");
    assert!(!types.equals(
        instantiated_a.semantic_id(),
        other_instantiated.semantic_id()
    ));
}

#[test]
fn witness_binds_shape_params_through_tuple_elements() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let expected_shape = shape_bd(&mut types);
    let expected_tensor = types.intern(Type::Tensor(element, expected_shape));
    let expected = types.tuple(vec![expected_tensor]);
    let actual_shape = shape_2x8(&mut types);
    let actual_tensor = types.intern(Type::Tensor(element, actual_shape));
    let actual = types.tuple(vec![actual_tensor]);

    let mut bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    assert!(bind_generic_type_witness_with_shapes(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shape_bindings,
    ));

    let rows = shape_bindings
        .get(&Symbol(200))
        .copied()
        .expect("row shape parameter bound through tuple");
    let cols = shape_bindings
        .get(&Symbol(201))
        .copied()
        .expect("column shape parameter bound through tuple");
    assert_eq!(types.get_index(rows), &IndexExpr::Literal(2));
    assert_eq!(types.get_index(cols), &IndexExpr::Literal(8));
}

#[test]
fn instantiate_existing_generic_type_recurses_through_tuple_elements() {
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(220)));
    let generic = types.tuple(vec![param]);
    let number = types.primitive(Primitive::Int);
    let concrete = types.tuple(vec![number]);

    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(220), MirType::semantic(number));

    let resolved = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .expect("type-param instantiation must recurse through tuple elements");
    assert_eq!(resolved.semantic_id(), concrete);
}

#[test]
fn bind_witness_nullable_expected_accepts_non_nullable_payload_and_nihil() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let n = types.intern_index(IndexExpr::Param(Symbol(230)));
    let formal_shape = types.intern_index(IndexExpr::Tuple(vec![n]));
    let formal_tensor = types.intern(Type::Tensor(element, formal_shape));
    let expected_option = types.intern(Type::Option(formal_tensor));
    let nihil = types.primitive(Primitive::None);
    let expected_union = types.intern(Type::Union(vec![formal_tensor, nihil]));

    let lit_four = types.intern_index(IndexExpr::Literal(4));
    let concrete_shape = types.intern_index(IndexExpr::Tuple(vec![lit_four]));
    let concrete_tensor = types.intern(Type::Tensor(element, concrete_shape));

    for expected in [expected_option, expected_union] {
        let mut bindings = MirGenericBindings::default();
        let mut shape_bindings = MirShapeBindings::default();
        assert!(bind_generic_type_witness_with_shapes(
            &types,
            MirType::semantic(expected),
            MirType::semantic(concrete_tensor),
            &mut bindings,
            &mut shape_bindings,
        ));
        let bound = shape_bindings
            .get(&Symbol(230))
            .copied()
            .expect("size param N must bind through nullable expected tensor");
        assert_eq!(types.get_index(bound), &IndexExpr::Literal(4));

        let mut nil_bindings = MirGenericBindings::default();
        let mut nil_shapes = MirShapeBindings::default();
        assert!(bind_generic_type_witness_with_shapes(
            &types,
            MirType::semantic(expected),
            MirType::semantic(nihil),
            &mut nil_bindings,
            &mut nil_shapes,
        ));
    }
}

#[test]
fn instantiate_generic_type_with_shapes_substitutes_tuple_tensor_shape() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let shape = shape_bd(&mut types);
    let tensor = types.intern(Type::Tensor(element, shape));
    let generic = types.tuple(vec![tensor]);

    let mut shape_bindings = MirShapeBindings::default();
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    shape_bindings.insert(Symbol(200), lit2);
    shape_bindings.insert(Symbol(201), lit8);

    let resolved = instantiate_generic_type_with_shapes(
        &mut types,
        MirType::semantic(generic),
        &MirGenericBindings::default(),
        &shape_bindings,
        Span::default(),
    )
    .expect("shape-param instantiation must recurse through tuple elements");

    assert!(!type_contains_param(&types, resolved.semantic_id()));
    let Type::Tuple(elements) = types.get(resolved.semantic_id()) else {
        panic!("resolved type is not a Tuple");
    };
    let Type::Tensor(_, resolved_shape) = types.get(elements[0]) else {
        panic!("resolved tuple element is not a Tensor");
    };
    assert_eq!(
        i64s_from_literal_index(*resolved_shape, &types),
        Some(vec![2, 8])
    );
}

#[test]
fn unresolved_tuple_tensor_shape_remains_visible_to_survivor_check() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let shape = shape_bd(&mut types);
    let tensor = types.intern(Type::Tensor(element, shape));
    let generic = types.tuple(vec![tensor]);

    let mut shape_bindings = MirShapeBindings::default();
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    shape_bindings.insert(Symbol(200), lit2);

    let resolved = instantiate_generic_type_with_shapes(
        &mut types,
        MirType::semantic(generic),
        &MirGenericBindings::default(),
        &shape_bindings,
        Span::default(),
    )
    .expect("partial shape substitution preserves unresolved params for D6");

    assert!(
        type_contains_param(&types, resolved.semantic_id()),
        "an unresolved tuple child must not escape the survivor check"
    );
}

#[test]
fn type_contains_param_walks_tuple_elements() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let generic_shape = shape_bd(&mut types);
    let generic_tensor = types.intern(Type::Tensor(element, generic_shape));
    let generic = types.tuple(vec![generic_tensor]);
    assert!(type_contains_param(&types, generic));

    let concrete_shape = shape_2x8(&mut types);
    let concrete_tensor = types.intern(Type::Tensor(element, concrete_shape));
    let concrete = types.tuple(vec![concrete_tensor]);
    assert!(!type_contains_param(&types, concrete));
}

#[test]
fn canonical_index_collapses_structurally_equal_shapes() {
    let mut types = TypeTable::new();
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let first = types.intern_index(IndexExpr::Tuple(vec![lit2]));
    let lit2_dup = types.intern_index(IndexExpr::Literal(2));
    let second = types.intern_index(IndexExpr::Tuple(vec![lit2_dup]));
    assert_ne!(first, second);
    assert_eq!(canonical_index(&types, second), first);
}

// ── Phase-4 producer fact: shape-size scalar substitution ────────────────

use crate::{
    MirAggregateKind, MirBlock, MirBlockId, MirCallee, MirConversion, MirConversionFlavor,
    MirFunctionId, MirLocalId, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirSwitchCase, MirTempId, MirTerminator, MirTerminatorKind, MirValue,
    MirValueId, MirValueKind,
};

fn shape_test_function(blocks: Vec<MirBlock>) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks,
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// Symbolic rank-2 shape `[rows, cols]` with the two `magnitudo` params.
fn symbolic_shape(types: &mut TypeTable) -> (Symbol, Symbol, IndexId) {
    let rows = Symbol(100);
    let cols = Symbol(101);
    let row_dim = types.intern_index(IndexExpr::Param(rows));
    let col_dim = types.intern_index(IndexExpr::Param(cols));
    let shape = types.intern_index(IndexExpr::Tuple(vec![row_dim, col_dim]));
    (rows, cols, shape)
}

fn shape_size(shape: IndexId, axis: Option<i64>) -> MirOperand {
    MirOperand::Constant(MirConstant::ShapeSize { shape, axis })
}

fn float(value: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(value))
}

/// Collect every constant reachable in a function, in traversal order.
fn collect_constants(function: &mut MirFunction) -> Vec<MirConstant> {
    let mut constants = Vec::new();
    let _ = rewrite_function_constants(function, &mut |constant| {
        constants.push(constant.clone());
        true
    });
    constants
}

fn assert_all_floats(function: &mut MirFunction, expected: &[f64]) {
    let constants = collect_constants(function);
    let mut values = constants
        .iter()
        .map(|constant| match constant {
            MirConstant::Float(value) => *value,
            other => panic!("expected only Float constants after substitution, got {other:?}"),
        })
        .collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    let mut expected = expected.to_vec();
    expected.sort_by(f64::total_cmp);
    assert_eq!(
        values, expected,
        "rewritten constants must be the concrete floats"
    );
}

#[test]
fn substitute_shape_size_rewrites_every_operand_position() {
    let mut types = TypeTable::new();
    let (rows, cols, param_shape) = symbolic_shape(&mut types);
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(rows, lit8);
    shape_bindings.insert(cols, lit2);

    let mut block = MirBlock {
        id: MirBlockId(0),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Unreachable,
            span: Span::default(),
        },
        span: Span::default(),
    };

    // Assign value: a binary whose lhs is a whole-shape shape-size scalar.
    block.statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: Vec::new(),
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: crate::MirBinOp::Add,
                    lhs: shape_size(param_shape, None),
                    rhs: float(1.0),
                },
                ty: MirType::semantic(TypeId(0)),
                span: Span::default(),
            },
        },
        span: Span::default(),
    });

    // Ordinary call args carry per-axis extents.
    block.statements.push(MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![
                shape_size(param_shape, Some(0)),
                shape_size(param_shape, Some(1)),
            ],
        },
        span: Span::default(),
    });

    // Runtime-call args (the CTO-identified gap: runtime-call args were not
    // rewritten by the old type-only substitution).
    block.statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: crate::MirIntrinsic::Panic,
                args: vec![shape_size(param_shape, Some(-1))],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span: Span::default(),
    });

    // Aggregate field operands.
    block.statements.push(MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: Vec::new(),
            },
            aggregate: crate::MirAggregate {
                kind: MirAggregateKind::Tuple,
                ty: MirType::semantic(TypeId(0)),
                fields: crate::MirAggregateFields::Ordered(vec![crate::MirAggregateItem::Operand(
                    shape_size(param_shape, None),
                )]),
            },
        },
        span: Span::default(),
    });

    // Place index projection operand plus a switch-case dispatch value.
    block.terminator = MirTerminator {
        kind: MirTerminatorKind::Switch {
            value: MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(2)),
                projections: vec![MirProjection::Index(shape_size(param_shape, None))],
            }),
            cases: vec![MirSwitchCase {
                value: MirConstant::ShapeSize {
                    shape: param_shape,
                    axis: None,
                },
                target: MirBlockId(1),
            }],
            default: MirBlockId(2),
        },
        span: Span::default(),
    };

    let mut function = shape_test_function(vec![block]);
    assert!(
        substitute_shape_size_constants(&mut types, &mut function, &shape_bindings),
        "all bindings are concrete so substitution must fold every term"
    );
    assert!(
        !function_contains_shape_size(&mut function),
        "no shape-size scalar may survive a fully-concrete substitution"
    );
    // 1.0 (rhs) + 16.0 (product) + 8.0 + 2.0 (axes) + 2.0 (negative axis)
    // + 16.0 (aggregate) + 16.0 (index projection) + 16.0 (switch case).
    assert_all_floats(&mut function, &[1.0, 16.0, 8.0, 2.0, 2.0, 16.0, 16.0, 16.0]);
}

#[test]
fn tensor_from_flat_shape_size_uses_finalized_result_shape() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let number = types.primitive(Primitive::Int);
    let four = types.intern_index(IndexExpr::Literal(4));
    let eight = types.intern_index(IndexExpr::Literal(8));
    let target_shape = types.intern_index(IndexExpr::Tuple(vec![four, eight]));
    let stale_shape = types.intern_index(IndexExpr::Param(Symbol(999)));
    let tensor_ty = MirType::semantic(types.tensor_with_shape(element, target_shape));
    let number_ty = MirType::semantic(number);

    let mut function = shape_test_function(vec![MirBlock {
        id: MirBlockId(0),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace {
                        base: MirPlaceBase::Temp(MirTempId(0)),
                        projections: Vec::new(),
                    },
                    aggregate: crate::MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: number_ty,
                        fields: crate::MirAggregateFields::Ordered(vec![
                            crate::MirAggregateItem::Operand(MirOperand::Temp(MirTempId(1))),
                            crate::MirAggregateItem::Operand(MirOperand::Temp(MirTempId(2))),
                        ]),
                    },
                },
                span: Span::default(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Temp(MirTempId(1)),
                        projections: Vec::new(),
                    }),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: MirType::semantic(types.primitive(Primitive::Float)),
                            target_ty: number_ty,
                            params: Vec::new(),
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: Vec::new(),
                        }),
                        args: vec![shape_size(stale_shape, Some(0))],
                        return_ty: number_ty,
                    },
                },
                span: Span::default(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Temp(MirTempId(2)),
                        projections: Vec::new(),
                    }),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            store: None,
                            flavor: MirConversionFlavor::Runtime,
                            source_ty: MirType::semantic(types.primitive(Primitive::Float)),
                            target_ty: number_ty,
                            params: Vec::new(),
                            recovery: None,
                            recovery_block: None,
                            struct_defaults: Vec::new(),
                        }),
                        args: vec![shape_size(stale_shape, Some(1))],
                        return_ty: number_ty,
                    },
                },
                span: Span::default(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                        args: vec![
                            MirOperand::Constant(MirConstant::Unit),
                            MirOperand::Constant(MirConstant::Unit),
                            MirOperand::Temp(MirTempId(0)),
                        ],
                        return_ty: tensor_ty,
                    },
                },
                span: Span::default(),
            },
        ],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    }]);
    function.return_ty = tensor_ty;

    assert!(
        substitute_tensor_from_flat_shape_size_constants(
            &mut types,
            &mut function,
            &MirShapeBindings::default(),
        ),
        "a finalized TensorFromFlat result supplies the concrete shape"
    );
    assert!(!function_contains_shape_size(&mut function));
    let constants = collect_constants(&mut function);
    assert!(
        constants
            .iter()
            .filter_map(|constant| match constant {
                MirConstant::Float(value) => Some(*value),
                _ => None,
            })
            .eq([4.0, 8.0]),
        "both shape axes must fold from the result shape, got {constants:?}"
    );
}

#[test]
fn fold_shape_size_constant_matches_air_fold_semantics() {
    let mut types = TypeTable::new();
    let (rows, cols, param_shape) = symbolic_shape(&mut types);
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(rows, lit8);
    shape_bindings.insert(cols, lit2);

    let whole = fold_shape_size_constant(&mut types, param_shape, None, &shape_bindings);
    assert_eq!(whole, Some(MirConstant::Float(16.0)));
    let first = fold_shape_size_constant(&mut types, param_shape, Some(0), &shape_bindings);
    assert_eq!(first, Some(MirConstant::Float(8.0)));
    let second = fold_shape_size_constant(&mut types, param_shape, Some(1), &shape_bindings);
    assert_eq!(second, Some(MirConstant::Float(2.0)));
    let last = fold_shape_size_constant(&mut types, param_shape, Some(-1), &shape_bindings);
    assert_eq!(last, Some(MirConstant::Float(2.0)));
    // Out-of-range axes fail closed.
    assert_eq!(
        fold_shape_size_constant(&mut types, param_shape, Some(5), &shape_bindings),
        None
    );
    assert_eq!(
        fold_shape_size_constant(&mut types, param_shape, Some(-3), &shape_bindings),
        None
    );
}

/// sgr C3: a bare `Param` size scalar (the `magnitudo` reference a generic
/// body lowers with `axis: None`) folds to the bound integer — rope dims and
/// other `NumerusIndex` positions are integers. Tuple-shape folds keep the f64
/// AIR-mirror carrier (previous test).
#[test]
fn fold_shape_size_param_substitutes_to_int() {
    let mut types = TypeTable::new();
    let dim = Symbol(102);
    let param_dim = types.intern_index(IndexExpr::Param(dim));
    let bound = types.intern_index(IndexExpr::Literal(64));
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(dim, bound);

    assert_eq!(
        fold_shape_size_constant(&mut types, param_dim, None, &shape_bindings),
        Some(MirConstant::Int(64)),
        "the substituted size scalar must be the integer bound, not a float"
    );
}

#[test]
fn substitute_shape_size_fails_closed_on_missing_binding() {
    let mut types = TypeTable::new();
    let (_rows, cols, param_shape) = symbolic_shape(&mut types);
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    // `rows` is missing from the instance bindings.
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(cols, lit2);

    let block = MirBlock {
        id: MirBlockId(0),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(0)),
                    projections: Vec::new(),
                },
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(shape_size(param_shape, None)),
                    ty: MirType::semantic(TypeId(0)),
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    };

    let mut function = shape_test_function(vec![block]);
    assert!(
        !substitute_shape_size_constants(&mut types, &mut function, &shape_bindings),
        "a missing binding must fail closed instead of guessing"
    );
    assert!(
        function_contains_shape_size(&mut function),
        "the unresolved scalar must remain detectable by the survivor net"
    );
}

#[test]
fn substitute_shape_size_fails_closed_on_out_of_range_axis() {
    let mut types = TypeTable::new();
    let (rows, cols, param_shape) = symbolic_shape(&mut types);
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let mut shape_bindings = MirShapeBindings::default();
    shape_bindings.insert(rows, lit8);
    shape_bindings.insert(cols, lit2);

    let mut function = shape_test_function(vec![MirBlock {
        id: MirBlockId(0),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(0)),
                    projections: Vec::new(),
                },
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(shape_size(param_shape, Some(7))),
                    ty: MirType::semantic(TypeId(0)),
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    }]);
    assert!(
        !substitute_shape_size_constants(&mut types, &mut function, &shape_bindings),
        "an out-of-range axis must fail closed"
    );
    assert!(function_contains_shape_size(&mut function));
}

#[test]
fn substitute_shape_size_fails_closed_on_infer_and_unspecified_dims() {
    let mut types = TypeTable::new();
    let infer_dim = types.intern_index(IndexExpr::Infer(radix_types::IndexVar(0)));
    let unspecified_dim = types.intern_index(IndexExpr::Unspecified);
    let infer_shape = types.intern_index(IndexExpr::Tuple(vec![infer_dim]));
    let unspecified_shape = types.intern_index(IndexExpr::Tuple(vec![unspecified_dim]));

    let mut function = shape_test_function(vec![MirBlock {
        id: MirBlockId(0),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(0)),
                    projections: Vec::new(),
                },
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(shape_size(infer_shape, None)),
                    ty: MirType::semantic(TypeId(0)),
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }],
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    }]);
    assert!(
        !substitute_shape_size_constants(&mut types, &mut function, &MirShapeBindings::default()),
        "an Infer dim must fail closed"
    );
    assert!(function_contains_shape_size(&mut function));

    function.blocks[0].statements[0] = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: Vec::new(),
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(shape_size(unspecified_shape, None)),
                ty: MirType::semantic(TypeId(0)),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    assert!(
        !substitute_shape_size_constants(&mut types, &mut function, &MirShapeBindings::default()),
        "an Unspecified dim must fail closed"
    );
    assert!(function_contains_shape_size(&mut function));
}

#[test]
fn existing_and_mutable_instantiation_walks_are_equivalent() {
    let mut types = TypeTable::new();
    let element = f32_ty(&mut types);
    let generic_shape = shape_bd(&mut types);
    let param = types.intern(Type::Param(Symbol(240)));
    let generic_tensor = types.intern(Type::Tensor(param, generic_shape));
    let generic = types.tuple(vec![generic_tensor]);

    let concrete_shape = shape_2x8(&mut types);
    let concrete_tensor = types.intern(Type::Tensor(element, concrete_shape));
    let concrete = types.tuple(vec![concrete_tensor]);

    let mut generic_bindings = MirGenericBindings::default();
    generic_bindings.insert(Symbol(240), MirType::semantic(element));
    let mut shape_bindings = MirShapeBindings::default();
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    shape_bindings.insert(Symbol(200), lit2);
    shape_bindings.insert(Symbol(201), lit8);

    let existing = instantiate_existing_generic_type_with_shapes(
        &types,
        MirType::semantic(generic),
        &generic_bindings,
        &shape_bindings,
        Span::default(),
    )
    .expect("read-only instantiation must resolve the interned concrete type");
    let mutable = instantiate_generic_type_with_shapes(
        &mut types,
        MirType::semantic(generic),
        &generic_bindings,
        &shape_bindings,
        Span::default(),
    )
    .expect("mutable instantiation must resolve the same concrete type");

    assert_eq!(existing.semantic_id(), concrete);
    assert_eq!(mutable, existing);
}

/// One owned param plus ret, with explicit async/generator modifiers.
fn func_sig(param: TypeId, ret: TypeId, is_async: bool, is_generator: bool) -> FuncSig {
    FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: param,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret,
        err: None,
        is_async,
        is_generator,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

#[test]
fn function_sig_binder_rejects_async_mismatch() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let expected = func_sig(number, number, true, false);
    let actual = func_sig(number, number, false, false);
    let mut generic_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    let mut seen = FxHashSet::default();

    assert!(!try_bind_function_signature(
        &types,
        &expected,
        &actual,
        &mut WitnessEnv {
            generic: &mut generic_bindings,
            shape: &mut shape_bindings,
            policy: None,
            space: None,
            space_param_defs: None,
        },
        &mut seen,
    ));
}

#[test]
fn function_sig_binder_rejects_generator_mismatch() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let expected = func_sig(number, number, false, true);
    let actual = func_sig(number, number, false, false);
    let mut generic_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    let mut seen = FxHashSet::default();

    assert!(!try_bind_function_signature(
        &types,
        &expected,
        &actual,
        &mut WitnessEnv {
            generic: &mut generic_bindings,
            shape: &mut shape_bindings,
            policy: None,
            space: None,
            space_param_defs: None,
        },
        &mut seen,
    ));
}

#[test]
fn function_sig_binder_binds_matching_modifiers() {
    // With modifiers equal on both sides, generic binding still proceeds.
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(77)));
    let number = types.primitive(Primitive::Int);
    let expected = func_sig(number, param, true, true);
    let actual = func_sig(number, number, true, true);
    let mut generic_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    let mut seen = FxHashSet::default();

    assert!(try_bind_function_signature(
        &types,
        &expected,
        &actual,
        &mut WitnessEnv {
            generic: &mut generic_bindings,
            shape: &mut shape_bindings,
            policy: None,
            space: None,
            space_param_defs: None,
        },
        &mut seen,
    ));
    assert_eq!(
        generic_bindings
            .get(&Symbol(77))
            .copied()
            .map(MirType::semantic_id),
        Some(number)
    );
}

#[test]
fn ledger_instantiation_finds_interned() {
    // A-107: an already-interned Ledger must resolve through
    // ExistingTypeIndex; without a (Ledger, Ledger) arm in
    // type_matches_candidate the read-only walk reports the concrete type as
    // missing.
    let mut types = TypeTable::new();
    let key = types.primitive(Primitive::String);
    let value = types.primitive(Primitive::Int);
    let interned = types.intern(Type::Ledger(key, value));

    let value_param = types.intern(Type::Param(Symbol(60)));
    let generic = types.intern(Type::Ledger(key, value_param));
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(60), MirType::semantic(value));

    let resolved = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .expect("generic Ledger instantiation must resolve against the interned type");
    assert_eq!(resolved.semantic_id(), interned);
}

/// `(param) -> number` with an explicit `sponte` flag on the one parameter.
fn sponte_func_sig(param: TypeId, ret: TypeId, sponte: bool) -> FuncSig {
    let mut sig = func_sig(param, ret, false, false);
    sig.params[0].sponte = sponte;
    sig
}

#[test]
fn existing_type_index_does_not_match_sponte_twin() {
    // A-108: a candidate signature that differs from an interned one only in
    // `sponte` is a different type (TypeTable::equals compares it); the
    // full-scan fallback must not return the interned twin.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let sponte_twin = types.intern(Type::Func(sponte_func_sig(number, number, true)));
    let index = ExistingTypeIndex::build(&types);

    let plain = Type::Func(sponte_func_sig(number, number, false));
    assert_eq!(index.find(&types, &plain), None);
    let exact = Type::Func(sponte_func_sig(number, number, true));
    assert_eq!(index.find(&types, &exact), Some(sponte_twin));
}

#[test]
fn function_sig_binder_rejects_sponte_mismatch() {
    // A-108: the witness binder compares mode and optional but not sponte,
    // so a sponte slot would bind against a plain one.
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(61)));
    let number = types.primitive(Primitive::Int);
    let expected = sponte_func_sig(param, number, true);
    let actual = sponte_func_sig(number, number, false);
    let mut generic_bindings = MirGenericBindings::default();
    let mut shape_bindings = MirShapeBindings::default();
    let mut seen = FxHashSet::default();

    assert!(!try_bind_function_signature(
        &types,
        &expected,
        &actual,
        &mut WitnessEnv {
            generic: &mut generic_bindings,
            shape: &mut shape_bindings,
            policy: None,
            space: None,
            space_param_defs: None,
        },
        &mut seen,
    ));
}

#[test]
fn held_type_index_answers_like_a_fresh_one_after_the_table_grows() {
    // `Array(alias_of_numerus)` equals `Array(number)` but sits in another fingerprint bucket, so
    // a lookup finds it only by the arena scan. Once an exact `Array(number)` is appended outside
    // the indexed path, a fresh index answers with the exact entry (its bucket comes first). A held
    // index must catch up with the growth instead of replaying its earlier scan answer.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let alias = types.intern(Type::Alias(DefId(7), number));
    let aliased_array = types.intern(Type::Array(alias));
    let held = ExistingTypeIndex::build(&types);
    let candidate = Type::Array(number);

    assert_eq!(held.find(&types, &candidate), Some(aliased_array));

    let exact_array = types.intern(Type::Array(number));
    assert_ne!(exact_array, aliased_array);
    let fresh = ExistingTypeIndex::build(&types);
    assert_eq!(fresh.find(&types, &candidate), Some(exact_array));
    assert_eq!(held.find(&types, &candidate), Some(exact_array));

    // A miss is not sticky either: a candidate absent now is found once it is appended.
    let text = types.primitive(Primitive::String);
    let absent = Type::Option(text);
    assert_eq!(held.find(&types, &absent), None);
    let option = types.intern(absent.clone());
    assert_eq!(held.find(&types, &absent), Some(option));
}

#[test]
fn an_empty_type_index_indexes_the_table_on_first_use() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let array = types.intern(Type::Array(number));
    let lazy = ExistingTypeIndex::default();

    assert_eq!(lazy.find(&types, &Type::Array(number)), Some(array));
}

#[test]
fn one_held_index_serves_a_batch_exactly_like_an_index_per_call() {
    // Instantiate a mix of new and repeated shapes against one held index, with unrelated growth
    // between calls, and against an index rebuilt for every call on a copy of the same table. The
    // results and the resulting arenas must match: reuse changes cost, not the types produced.
    let mut held_types = TypeTable::new();
    let t = held_types.intern(Type::Param(Symbol(41)));
    let number = held_types.primitive(Primitive::Int);
    let text = held_types.primitive(Primitive::String);
    let float = held_types.primitive(Primitive::Float);
    let array_t = held_types.intern(Type::Array(t));
    let map_t = held_types.intern(Type::Map(t, number));
    let option_array_t = held_types.intern(Type::Option(array_t));
    let mut fresh_types = held_types.clone();
    let held = ExistingTypeIndex::build(&held_types);

    let generics = [
        array_t,
        map_t,
        option_array_t,
        array_t,
        option_array_t,
        map_t,
    ];
    let witnesses = [number, text, number, float, text, text];
    for (step, (generic, witness)) in generics.into_iter().zip(witnesses).enumerate() {
        let mut bindings = MirGenericBindings::default();
        bindings.insert(Symbol(41), MirType::semantic(witness));
        let shapes = MirShapeBindings::default();
        let span = Span::default();
        let with_held = instantiate_generic_type_with_shapes_with_index(
            &mut held_types,
            MirType::semantic(generic),
            &bindings,
            &shapes,
            span,
            &held,
        )
        .expect("held-index instantiation");
        let per_call = instantiate_generic_type_with_shapes(
            &mut fresh_types,
            MirType::semantic(generic),
            &bindings,
            &shapes,
            span,
        )
        .expect("per-call instantiation");
        assert_eq!(with_held, per_call, "step {step}");
        assert_eq!(
            held_types.type_count(),
            fresh_types.type_count(),
            "step {step}"
        );

        // Growth that bypasses the index, applied to both tables.
        if step % 2 == 0 {
            held_types.intern(Type::Set(witness));
            fresh_types.intern(Type::Set(witness));
        }
    }
    for index in 0..held_types.type_count() {
        let id = type_id_at(index);
        assert_eq!(
            held_types.get(id),
            fresh_types.get(id),
            "arena entry {index}"
        );
    }
}

#[test]
fn concrete_intersection_witness_uses_assignability_fallback() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let marker = types.primitive(Primitive::Bool);
    let expected_intersection = types.intern(Type::Intersection(vec![number, marker]));
    let actual_intersection = expected_intersection;
    let param = types.intern(Type::Param(Symbol(301)));
    let expected = types.intern(Type::Tuple(vec![expected_intersection, param]));
    let actual = types.intern(Type::Tuple(vec![actual_intersection, text]));
    let mut bindings = MirGenericBindings::default();

    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert_eq!(
        bindings
            .get(&Symbol(301))
            .copied()
            .map(MirType::semantic_id),
        Some(text)
    );
}

#[test]
fn concrete_intersection_fallback_rejects_an_unassignable_type() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let marker = types.primitive(Primitive::Bool);
    let expected_intersection = types.intern(Type::Intersection(vec![number, marker]));
    let actual_intersection = types.intern(Type::Intersection(vec![text, marker]));
    let param = types.intern(Type::Param(Symbol(302)));
    let expected = types.intern(Type::Tuple(vec![expected_intersection, param]));
    let actual = types.intern(Type::Tuple(vec![actual_intersection, text]));
    let mut bindings = MirGenericBindings::default();

    assert!(!bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
    ));
    assert!(bindings.is_empty());
}

/// Multiple inference holes follow the semantic checker's member pairing order.
#[test]
fn multi_parameter_intersection_witness_binds_members() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let first = Symbol(303);
    let second = Symbol(304);
    let first_param = types.intern(Type::Param(first));
    let second_param = types.intern(Type::Param(second));
    let expected = types.intern(Type::Intersection(vec![first_param, second_param]));
    let actual = types.intern(Type::Intersection(vec![text, number]));
    let mut identical = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(expected),
        &mut identical
    ));
    assert!(identical.is_empty());
    let mut bindings = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings
    ));
    assert_eq!(
        bindings.get(&first).copied().map(MirType::semantic_id),
        Some(text)
    );
    assert_eq!(
        bindings.get(&second).copied().map(MirType::semantic_id),
        Some(number)
    );

    let field = Symbol(305);
    let expected_record = types.record([(field, first_param)]);
    let actual_record = types.record([(field, text)]);
    let mut record_bindings = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected_record),
        MirType::semantic(actual_record),
        &mut record_bindings
    ));
    assert_eq!(
        record_bindings
            .get(&first)
            .copied()
            .map(MirType::semantic_id),
        Some(text)
    );

    let conflict = types.intern(Type::Intersection(vec![first_param, first_param]));
    let mut prior = MirGenericBindings::default();
    assert!(!bind_generic_type_witness(
        &types,
        MirType::semantic(conflict),
        MirType::semantic(actual),
        &mut prior
    ));
    assert!(prior.is_empty());
}

/// `T ∩ Nomen` against a reordered intersection operand binds the parameter to the
/// one leftover member, whichever side carries the parameter (the corpus cluster
/// `inferred-generic-intersection-*`). Concrete members consume by identity, so
/// member order never decides the binding.
#[test]
fn parameter_intersection_witness_binds_the_leftover_member_either_side() {
    let mut types = TypeTable::new();
    let nomen = types.primitive(Primitive::String);
    let salutans = types.primitive(Primitive::Bool);
    let param = Symbol(310);
    let param_ty = types.intern(Type::Param(param));
    let mut bindings = MirGenericBindings::default();

    let param_first = types.intern(Type::Intersection(vec![param_ty, nomen]));
    let swapped = types.intern(Type::Intersection(vec![salutans, nomen]));
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(param_first),
        MirType::semantic(swapped),
        &mut bindings,
    ));
    assert_eq!(
        bindings.get(&param).copied().map(MirType::semantic_id),
        Some(salutans)
    );

    let param_last = types.intern(Type::Intersection(vec![nomen, param_ty]));
    let ordered = types.intern(Type::Intersection(vec![nomen, salutans]));
    let mut later = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(param_last),
        MirType::semantic(ordered),
        &mut later,
    ));
    assert_eq!(
        later.get(&param).copied().map(MirType::semantic_id),
        Some(salutans)
    );
}

/// A nominal operand of a parameter intersection binds the parameter to itself:
/// its conformance was proved by the semantic check, so the witness carries the
/// operand's own identity (`inferred-generic-call-binds-through-intersection`).
#[test]
fn parameter_intersection_witness_binds_a_nominal_operand_to_itself() {
    let mut types = TypeTable::new();
    let nomen = types.primitive(Primitive::String);
    let civis = types.primitive(Primitive::Bool);
    let param = Symbol(311);
    let param_ty = types.intern(Type::Param(param));
    let expected = types.intern(Type::Intersection(vec![param_ty, nomen]));
    let mut bindings = MirGenericBindings::default();

    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(civis),
        &mut bindings,
    ));
    assert_eq!(
        bindings.get(&param).copied().map(MirType::semantic_id),
        Some(civis)
    );
}

/// A nominal source supplies each direct hole; parameter-free types need no witness.
#[test]
fn parameter_intersection_witness_binds_multiple_nominal_parameters() {
    let mut types = TypeTable::new();
    let nomen = types.primitive(Primitive::String);
    let civis = types.primitive(Primitive::Bool);
    let first = Symbol(312);
    let second = Symbol(313);
    let first_ty = types.intern(Type::Param(first));
    let second_ty = types.intern(Type::Param(second));
    let two_params = types.intern(Type::Intersection(vec![first_ty, second_ty, nomen]));
    let no_param = types.intern(Type::Intersection(vec![nomen, civis]));
    let mut bindings = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(two_params),
        MirType::semantic(civis),
        &mut bindings
    ));
    assert_eq!(
        bindings.get(&first).copied().map(MirType::semantic_id),
        Some(civis)
    );
    assert_eq!(
        bindings.get(&second).copied().map(MirType::semantic_id),
        Some(civis)
    );
    let mut empty = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(no_param),
        MirType::semantic(civis),
        &mut empty
    ));
    assert!(empty.is_empty());
}

#[test]
fn intersection_witness_refuses_invalid_member_sets() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let boolean = types.primitive(Primitive::Bool);
    let number = types.primitive(Primitive::Int);
    let param = types.intern(Type::Param(Symbol(314)));
    let actual = types.intern(Type::Intersection(vec![text, boolean, number]));
    let no_leftover = types.intern(Type::Intersection(vec![text]));
    let mut bindings = MirGenericBindings::default();

    for (expected, operand) in [
        (vec![text, boolean], actual),       // no parameter
        (vec![param, boolean], no_leftover), // concrete member not carried
        (vec![param, text], actual),         // multiple leftovers
        (vec![param, text], no_leftover),    // no leftover
    ] {
        let mut shapes = MirShapeBindings::default();
        let mut env = WitnessEnv {
            generic: &mut bindings,
            shape: &mut shapes,
            policy: None,
            space: None,
            space_param_defs: None,
        };
        assert!(!try_bind_intersection_witness(
            &types,
            &expected,
            operand,
            &mut env,
            &mut FxHashSet::default()
        ));
        assert!(bindings.is_empty());
    }
}

#[test]
fn instantiate_union_absorbs_bottom() {
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(81)));
    let int = types.primitive(Primitive::Int);
    let never = types.primitive(Primitive::Never);
    let alias = types.intern(Type::Alias(DefId(810), never));
    let union = types.intern(Type::Union(vec![param, int]));
    let optional = types.option(param);
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(81), MirType::semantic(alias));
    let resolve = |id| {
        instantiate_existing_generic_type(&types, MirType::semantic(id), &bindings, Span::default())
            .unwrap()
            .semantic_id()
    };
    assert_eq!(resolve(union), int);
    assert_eq!(resolve(optional), types.primitive(Primitive::None));
}

#[test]
fn instantiate_option_collapses_already_optional_payload() {
    let mut types = TypeTable::new();
    let param = types.intern(Type::Param(Symbol(82)));
    let signed = types.primitive(Primitive::Signed);
    let none = types.primitive(Primitive::None);
    let opt_signed = types.option(signed);
    let opt_alias = types.intern(Type::Alias(DefId(820), opt_signed));
    let union_nullable = types.intern(Type::Union(vec![signed, none]));
    let optional_param = types.option(param);

    for (bound, expected) in [
        (opt_signed, opt_signed),
        (opt_alias, opt_alias),
        (union_nullable, union_nullable),
        (signed, opt_signed),
    ] {
        let mut bindings = MirGenericBindings::default();
        bindings.insert(Symbol(82), MirType::semantic(bound));
        let resolved = instantiate_existing_generic_type(
            &types,
            MirType::semantic(optional_param),
            &bindings,
            Span::default(),
        )
        .expect("collapsed optional metadata exists")
        .semantic_id();
        assert_eq!(resolved, expected);
    }

    let mut fresh = TypeTable::new();
    let param = fresh.intern(Type::Param(Symbol(83)));
    let signed = fresh.primitive(Primitive::Signed);
    let opt_signed = fresh.option(signed);
    let optional_param = fresh.option(param);
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(83), MirType::semantic(opt_signed));
    let resolved = instantiate_generic_type_with_shapes(
        &mut fresh,
        MirType::semantic(optional_param),
        &bindings,
        &MirShapeBindings::default(),
        Span::default(),
    )
    .expect("mutable specialization collapses nested option")
    .semantic_id();
    assert_eq!(resolved, opt_signed);
}

#[test]
fn promise_with_empty_error_instantiates_to_infallible_promise() {
    let mut types = TypeTable::new();
    let success = types.primitive(Primitive::Int);
    let never = types.primitive(Primitive::Never);
    let alternate = types.intern(Type::Param(Symbol(51)));
    let generic = types.promissum_failable(success, alternate);
    let expected = types.promissum(success);
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(51), MirType::semantic(never));
    let actual = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .expect("infallible promise metadata exists");
    assert_eq!(actual.semantic_id(), expected);

    // The mutable specialization path must create the canonical shape even if
    // no infallible promise was interned before specialization.
    let mut fresh = TypeTable::new();
    let success = fresh.primitive(Primitive::Never);
    let never = fresh.primitive(Primitive::Never);
    let alternate = fresh.intern(Type::Param(Symbol(51)));
    let generic = fresh.promissum_failable(success, alternate);
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(51), MirType::semantic(never));
    let actual = instantiate_generic_type_with_shapes(
        &mut fresh,
        MirType::semantic(generic),
        &bindings,
        &MirShapeBindings::default(),
        Span::default(),
    )
    .expect("mutable specialization succeeds");
    assert!(matches!(fresh.get(actual.semantic_id()), Type::Promise(inner) if *inner == never));
}

#[test]
fn rational_identity_generic_substitution() {
    let mut types = TypeTable::new();
    let rational = types.rational();
    let param = types.intern(Type::Param(Symbol(98765)));
    let generic = types.tuple(vec![rational, param]);
    let expected = types.tuple(vec![rational, rational]);
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(98765), MirType::semantic(rational));
    let actual = instantiate_existing_generic_type(
        &types,
        MirType::semantic(generic),
        &bindings,
        Span::default(),
    )
    .unwrap();
    assert_eq!(actual.semantic_id(), expected);
}

#[test]
fn seeded_intersection_pairs_before_nested_record_and_rolls_back_all_sorts() {
    use radix_types::{AppliedArg, GenericPolicyArg};
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let fixed = types.intern(Type::Param(Symbol(401)));
    let hole = types.intern(Type::Param(Symbol(402)));
    let record = types.record([(Symbol(403), hole)]);
    let concrete = types.record([(Symbol(403), text)]);
    // Intersection interning sorts by TypeId. Intern the seed after the
    // concrete record so the source really is reversed relative to the formal.
    let seed = types.intern(Type::Struct(DefId(45)));
    let expected = types.intern(Type::Intersection(vec![fixed, record]));
    let actual = types.intern(Type::Intersection(vec![concrete, seed]));
    let mut bindings = MirGenericBindings::default();
    bindings.insert(Symbol(401), MirType::semantic(seed));
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings
    ));
    assert_eq!(bindings[&Symbol(402)].semantic_id(), text);

    // A non-intersection source binds both the whole record and its field.
    let mut nested = MirGenericBindings::default();
    assert!(bind_generic_type_witness(
        &types,
        MirType::semantic(expected),
        MirType::semantic(concrete),
        &mut nested
    ));
    assert_eq!(nested[&Symbol(401)].semantic_id(), concrete);
    assert_eq!(nested[&Symbol(402)].semantic_id(), text);

    let base = types.intern(Type::Struct(DefId(44)));
    let dim = types.intern_index(IndexExpr::Param(Symbol(404)));
    let three = types.intern_index(IndexExpr::Literal(3));
    let fresh = types.intern(Type::Param(Symbol(405)));
    let applied = |ty, size, policy| {
        Type::Applied(
            base,
            vec![
                AppliedArg::Type(ty),
                AppliedArg::Size(size),
                AppliedArg::Policy(policy),
            ],
        )
    };
    let formal = types.intern(applied(fresh, dim, GenericPolicyArg::Param(Symbol(406))));
    let supplied = types.intern(applied(text, three, GenericPolicyArg::Policy(Symbol(407))));
    // Allocate both conflicting members last, otherwise canonical ordering
    // would reject the type before visiting the size and policy arguments.
    let repeated = types.intern(Type::Tuple(vec![fresh, fresh]));
    let conflict = types.intern(Type::Tuple(vec![text, number]));
    let expected = types.intern(Type::Intersection(vec![formal, repeated]));
    let actual = types.intern(Type::Intersection(vec![supplied, conflict]));
    let mut shapes = MirShapeBindings::default();
    let mut policies = MirPolicyBindings::default();
    shapes.insert(Symbol(408), three);
    policies.insert(Symbol(409), Symbol(410));
    let before = (bindings.clone(), shapes.clone(), policies.clone());
    assert!(!bind_generic_type_witness_with_policies(
        &types,
        MirType::semantic(expected),
        MirType::semantic(actual),
        &mut bindings,
        &mut shapes,
        &mut policies
    ));
    assert_eq!(before, (bindings, shapes, policies));
}

#[test]
fn bind_space_witness_and_point_param_stay_distinct_and_round_trip() {
    let mut types = TypeTable::new();
    let team_def = DefId(500);
    let other_def = DefId(501);
    let bit_def = DefId(502);
    let s_witness = DefId(510);
    let p_sym = Symbol(520);
    let size_sym = Symbol(521);
    let eight = types.intern_index(IndexExpr::Literal(8));
    let size_param = types.intern_index(IndexExpr::Param(size_sym));

    let team_ref = radix_types::SpaceRef::Named(team_def);
    let other_ref = radix_types::SpaceRef::Named(other_def);
    let mapping_ref = radix_types::SpaceRef::Mapping {
        domain: Box::new(radix_types::SpaceRef::Named(bit_def)),
        codomain: Box::new(radix_types::SpaceRef::Named(bit_def)),
    };
    let specialized_team = radix_types::SpaceRef::Specialize {
        base: Box::new(team_ref.clone()),
        args: vec![radix_types::AppliedArg::Size(eight)],
    };

    let team_point = types.point(team_ref.clone());
    let mapping_point = types.point(mapping_ref.clone());
    let specialized_point = types.point(specialized_team.clone());

    let formal_space_point = types.point(radix_types::SpaceRef::Named(s_witness));
    let formal_spec_point = types.point(radix_types::SpaceRef::Specialize {
        base: Box::new(radix_types::SpaceRef::Named(s_witness)),
        args: vec![radix_types::AppliedArg::Size(size_param)],
    });
    let formal_point_param = types.intern(Type::Param(p_sym));

    let space_params: FxHashSet<DefId> = [s_witness].into_iter().collect();

    // 1. Bind `space S` witness from a mapping point without polluting `generic_bindings`.
    let mut generics = MirGenericBindings::default();
    let mut shapes = MirShapeBindings::default();
    let mut spaces = MirSpaceBindings::default();
    assert!(bind_generic_type_witness_with_space_witnesses(
        &types,
        MirType::semantic(formal_space_point),
        MirType::semantic(mapping_point),
        &space_params,
        &mut generics,
        &mut shapes,
        &mut spaces,
    ));
    assert!(generics.is_empty());
    assert!(shapes.is_empty());
    assert_eq!(spaces.get(&s_witness), Some(&mapping_ref));

    // Round-trip through read-only instantiation recovers the exact mapping point type.
    let index = ExistingTypeIndex::build(&types);
    let rebuilt = instantiate_existing_generic_type_with_space_witnesses(
        &types,
        MirType::semantic(formal_space_point),
        &generics,
        &shapes,
        &spaces,
        Span::default(),
        &index,
    )
    .expect("instantiate mapping point from bound space witness");
    assert!(types.equals(rebuilt.semantic_id(), mapping_point));

    // 2. Bind `space S` and `size N` jointly from a specialized point.
    let mut generics = MirGenericBindings::default();
    let mut shapes = MirShapeBindings::default();
    let mut spaces = MirSpaceBindings::default();
    assert!(bind_generic_type_witness_with_space_witnesses(
        &types,
        MirType::semantic(formal_spec_point),
        MirType::semantic(specialized_point),
        &space_params,
        &mut generics,
        &mut shapes,
        &mut spaces,
    ));
    assert!(generics.is_empty());
    assert_eq!(spaces.get(&s_witness), Some(&team_ref));
    assert_eq!(shapes.get(&size_sym), Some(&eight));

    // 3. Repeated `space S` mismatch fails and rolls back all maps.
    let formal_pair = types.intern(Type::Tuple(vec![formal_space_point, formal_space_point]));
    let other_point = types.point(other_ref);
    let actual_mismatch = types.intern(Type::Tuple(vec![team_point, other_point]));
    let mut generics = MirGenericBindings::default();
    let mut shapes = MirShapeBindings::default();
    let mut spaces = MirSpaceBindings::default();
    assert!(!bind_generic_type_witness_with_space_witnesses(
        &types,
        MirType::semantic(formal_pair),
        MirType::semantic(actual_mismatch),
        &space_params,
        &mut generics,
        &mut shapes,
        &mut spaces,
    ));
    assert!(generics.is_empty());
    assert!(shapes.is_empty());
    assert!(spaces.is_empty());

    // 4. `point P` binds into `generic_bindings`, never `space_bindings`.
    let mut generics = MirGenericBindings::default();
    let mut shapes = MirShapeBindings::default();
    let mut spaces = MirSpaceBindings::default();
    assert!(bind_generic_type_witness_with_space_witnesses(
        &types,
        MirType::semantic(formal_point_param),
        MirType::semantic(team_point),
        &space_params,
        &mut generics,
        &mut shapes,
        &mut spaces,
    ));
    assert_eq!(generics.get(&p_sym), Some(&MirType::semantic(team_point)));
    assert!(spaces.is_empty());

    // 5. Concrete `SpaceRef::Named` not in `space_params` is never treated as a witness:
    //    alone it takes the parameter-free fast path with empty bindings, and paired with a
    //    parameter it must match structurally or fail with rollback.
    let mut generics = MirGenericBindings::default();
    let mut shapes = MirShapeBindings::default();
    let mut spaces = MirSpaceBindings::default();
    let concrete_team_point = types.point(team_ref.clone());
    assert!(bind_generic_type_witness_with_space_witnesses(
        &types,
        MirType::semantic(concrete_team_point),
        MirType::semantic(other_point),
        &space_params,
        &mut generics,
        &mut shapes,
        &mut spaces,
    ));
    assert!(spaces.is_empty());

    let mixed_formal = types.intern(Type::Tuple(vec![concrete_team_point, formal_point_param]));
    let mixed_actual = types.intern(Type::Tuple(vec![other_point, team_point]));
    assert!(!bind_generic_type_witness_with_space_witnesses(
        &types,
        MirType::semantic(mixed_formal),
        MirType::semantic(mixed_actual),
        &space_params,
        &mut generics,
        &mut shapes,
        &mut spaces,
    ));
    assert!(generics.is_empty());
    assert!(spaces.is_empty());
}
