//! Targeted internal unit tests for side-effect-free named projection lookup (#4945).
//!
//! Tests construct `TypeTable`, `Resolver`, and `TypeChecker` state directly
//! without embedding Faber source strings, covering ruled #4943 semantics,
//! holes, nonzero starts, compact vs masked layouts, imported origins,
//! privacy, unrelated equal shapes, unnamed tensors, record members, alias/ref
//! transparency, and candidate ambiguity that cannot yet be authored directly.

use super::projection_lookup::{
    ProjectionDecl, ProjectionLookup, ProjectionSource, ResolvedProjection,
};
use super::*;
use radix_lexer::Interner;
use radix_syntax::{FieldLayout, FieldModifier, MemberVisibility, SpaceBinOp};
use radix_target::Target;
use radix_types::space::{
    DensePosition, FieldAddress, MemberOrdinal, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceDomainSpec, SpaceMemberOrigin, SpacePredicateBinOp, SpacePredicateExpr,
    masked_field_domain_layout,
};
use radix_types::{
    AppliedArg, CompactScalarFieldKind, IndexExpr, NumericWidth, Primitive, SemanticMutability,
    SpaceRef, Type,
};

fn make_int_values_domain(
    types: &mut TypeTable,
    space_def_id: DefId,
    axis_def_id: DefId,
    origin: Option<SpaceMemberOrigin>,
    name: Symbol,
    ty: TypeId,
    values: Vec<i128>,
    predicate: SpacePredicateExpr,
) -> SpaceDomainSpec {
    let extent = types.intern_index(IndexExpr::Literal(values.len() as u64));
    let axis = SpaceAxisSpec {
        def_id: axis_def_id,
        origin,
        name,
        order: 0,
        ty,
        domain: SpaceAxisDomain::Values(values.into_iter().map(SpaceAxisValue::Int).collect()),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    SpaceDomainSpec {
        space_def_id,
        type_param_names: Vec::new(),
        axes: vec![axis],
        methods: Vec::new(),
        predicate,
    }
}

fn make_int_range_domain(
    types: &mut TypeTable,
    space_def_id: DefId,
    axis_def_id: DefId,
    name: Symbol,
    ty: TypeId,
    start: i128,
    end: i128,
    inclusive: bool,
) -> SpaceDomainSpec {
    let domain = SpaceAxisDomain::IntRange {
        start: SpaceAxisValue::Int(start),
        end: SpaceAxisValue::Int(end),
        inclusive,
        step: 1,
    };
    let extent = domain
        .compute_extent(types)
        .unwrap_or_else(|_| types.unspecified_shape());
    SpaceDomainSpec {
        space_def_id,
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: axis_def_id,
            origin: None,
            name,
            order: 0,
            ty,
            domain,
            extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    }
}

fn assert_resolved(lookup: ProjectionLookup) -> ResolvedProjection {
    match lookup {
        ProjectionLookup::Resolved(proj) => proj,
        other => panic!("expected Resolved projection, got {other:?}"),
    }
}

fn make_struct_with_field(
    fields: &mut NominalDecls,
    owner: DefId,
    field_name: Symbol,
    ty: TypeId,
    visibility: MemberVisibility,
    modifier: Option<FieldModifier>,
) {
    let mut map = FxHashMap::default();
    map.insert(
        field_name,
        StructFieldInfo {
            ty,
            optional: false,
            required: true,
            span: Span::default(),
            modifier,
            visibility,
        },
    );
    fields.structs.insert(
        owner,
        StructInfo {
            fields: map,
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
}

#[test]
fn ruled_example_year_keeps_name_semantic_value_position_and_element_distinct() {
    let mut interner = Interner::new();
    let year = interner.intern("year");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let space_id = DefId(0x1001);
    let axis_id = DefId(0x1002);
    let spec = make_int_values_domain(
        &mut types,
        space_id,
        axis_id,
        None,
        year,
        i32_ty,
        vec![2010, 2012],
        SpacePredicateExpr::bool(true),
    );
    types.register_space_domain(space_id, spec);
    let field_compact = types.intern(Type::Field {
        domain: SpaceRef::Named(space_id),
        element: f32_ty,
        layout: FieldLayout::Compact,
    });
    let point_ty = types.point(SpaceRef::Named(space_id));
    let resolver = Resolver::new();
    let checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    let types_len_before = checker.types.type_count();
    let errors_before = checker.errors.len();
    let subs_before = checker.infer.substitutions.borrow().len();

    let proj = assert_resolved(checker.lookup_named_projection(field_compact, year));
    assert_eq!(proj.name, year);
    assert_eq!(proj.value_ty, i32_ty);
    assert_eq!(
        proj.source,
        ProjectionSource::Field {
            domain: SpaceRef::Named(space_id),
            owner_def_id: space_id,
            element_ty: f32_ty,
            layout: FieldLayout::Compact,
        }
    );
    assert_eq!(
        proj.decl,
        ProjectionDecl::SpaceAxis {
            def_id: axis_id,
            origin: None,
            order: 0,
        }
    );
    let mapping = match &proj.domain_mapping {
        Some(m) => m,
        None => panic!("expected static domain mapping for space axis"),
    };
    assert_eq!(mapping.axis_order, 0);
    assert_eq!(mapping.field_layout, Some(FieldLayout::Compact));
    assert_eq!(
        proj.value_at_position(1, checker.types),
        Some(Ok(SpaceAxisValue::Int(2012)))
    );
    assert_eq!(
        proj.position_of_value(&SpaceAxisValue::Int(2012), checker.types),
        Some(Ok(1))
    );

    let point_proj = assert_resolved(checker.lookup_named_projection(point_ty, year));
    assert!(point_proj.decl.same_declaration(&proj.decl));
    assert_eq!(
        point_proj.domain_mapping.as_ref().map(|m| m.field_layout),
        Some(None)
    );

    // Query must be strictly side-effect-free.
    assert_eq!(checker.types.type_count(), types_len_before);
    assert_eq!(checker.errors.len(), errors_before);
    assert_eq!(checker.infer.substitutions.borrow().len(), subs_before);
}

#[test]
fn nonzero_start_int_range_maps_semantic_values_to_zero_based_positions() {
    let mut interner = Interner::new();
    let year = interner.intern("year");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let space_id = DefId(0x1010);
    let axis_id = DefId(0x1011);
    let spec = make_int_range_domain(
        &mut types, space_id, axis_id, year, i32_ty, 2010, 2012, true,
    );
    types.register_space_domain(space_id, spec);
    let space_ty = types.intern(Type::Space(space_id));
    let resolver = Resolver::new();
    let checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    let proj = assert_resolved(checker.lookup_named_projection(space_ty, year));
    assert_eq!(
        proj.value_at_position(0, checker.types),
        Some(Ok(SpaceAxisValue::Int(2010)))
    );
    assert_eq!(
        proj.value_at_position(1, checker.types),
        Some(Ok(SpaceAxisValue::Int(2011)))
    );
    assert_eq!(
        proj.value_at_position(2, checker.types),
        Some(Ok(SpaceAxisValue::Int(2012)))
    );
    assert_eq!(
        proj.position_of_value(&SpaceAxisValue::Int(2012), checker.types),
        Some(Ok(2))
    );
    assert!(matches!(
        proj.position_of_value(&SpaceAxisValue::Int(2009), checker.types),
        Some(Err(_))
    ));
}

#[test]
fn hole_keeps_axis_position_distinct_from_compact_ordinal_and_masked_layout() {
    let mut interner = Interner::new();
    let year = interner.intern("year");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let space_id = DefId(0x1020);
    let axis_id = DefId(0x1021);
    let hole_pred = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::NotEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(2011))),
    };
    let spec = make_int_values_domain(
        &mut types,
        space_id,
        axis_id,
        None,
        year,
        i32_ty,
        vec![2010, 2011, 2012],
        hole_pred.clone(),
    );
    types.register_space_domain(space_id, spec);
    let domain_ref = SpaceRef::Named(space_id);
    let compact_ty = types.intern(Type::Field {
        domain: domain_ref.clone(),
        element: f32_ty,
        layout: FieldLayout::Compact,
    });
    let masked_ty = types.intern(Type::Field {
        domain: domain_ref.clone(),
        element: f32_ty,
        layout: FieldLayout::Masked,
    });

    // Validate physical address translation separately for Compact vs Masked.
    let compact_addr = types.translate_field_coords(
        &domain_ref,
        &[SpaceAxisValue::Int(2012)],
        &domain_ref,
        FieldLayout::Compact,
    );
    assert_eq!(
        compact_addr,
        Ok(FieldAddress::CompactOrdinal(MemberOrdinal(1)))
    );

    let masked_addr = types.translate_field_coords(
        &domain_ref,
        &[SpaceAxisValue::Int(2012)],
        &domain_ref,
        FieldLayout::Masked,
    );
    assert_eq!(
        masked_addr,
        Ok(FieldAddress::MaskedPosition {
            dense_position: DensePosition(2),
            axis_indices: vec![2],
        })
    );

    let masked_layout =
        masked_field_domain_layout(&types, &domain_ref, CompactScalarFieldKind::F32);
    assert_eq!(
        masked_layout
            .as_ref()
            .map(|l| (l.capacity, &l.mask_bits[..])),
        Ok((3, &[0b101][..]))
    );

    let resolver = Resolver::new();
    let checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    let compact_proj = assert_resolved(checker.lookup_named_projection(compact_ty, year));
    let masked_proj = assert_resolved(checker.lookup_named_projection(masked_ty, year));

    // Same axis declaration and axis-local position (2), but distinct layouts/sources.
    assert!(compact_proj.decl.same_declaration(&masked_proj.decl));
    assert!(
        !compact_proj
            .source
            .same_source_identity(&masked_proj.source)
    );
    assert_eq!(
        compact_proj.position_of_value(&SpaceAxisValue::Int(2012), checker.types),
        Some(Ok(2))
    );
    assert_eq!(
        masked_proj.position_of_value(&SpaceAxisValue::Int(2012), checker.types),
        Some(Ok(2))
    );
    assert_eq!(
        compact_proj
            .domain_mapping
            .as_ref()
            .map(|m| (&m.owner_predicate, m.field_layout)),
        Some((&Some(hole_pred.clone()), Some(FieldLayout::Compact)))
    );
    assert_eq!(
        masked_proj
            .domain_mapping
            .as_ref()
            .map(|m| (&m.owner_predicate, m.field_layout)),
        Some((&Some(hole_pred), Some(FieldLayout::Masked)))
    );
}

#[test]
fn imported_alias_matches_by_member_origin_while_unrelated_equal_shapes_stay_distinct() {
    let mut interner = Interner::new();
    let year = interner.intern("year");
    let step = interner.intern("step");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);

    let shared_origin = SpaceMemberOrigin {
        provider: "local".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["timeline".to_owned()],
        space: "Years".to_owned(),
        member: "year".to_owned(),
    };

    let orig_space = DefId(0x1030);
    let orig_axis = DefId(0x1031);
    let alias_space = DefId(0x1032);
    let alias_axis = DefId(0x1033);
    let other_same_name_space = DefId(0x1034);
    let other_same_name_axis = DefId(0x1035);
    let other_name_space = DefId(0x1036);
    let other_name_axis = DefId(0x1037);

    let s1 = make_int_values_domain(
        &mut types,
        orig_space,
        orig_axis,
        Some(shared_origin.clone()),
        year,
        i32_ty,
        vec![2010, 2012],
        SpacePredicateExpr::bool(true),
    );
    let s2 = make_int_values_domain(
        &mut types,
        alias_space,
        alias_axis,
        Some(shared_origin),
        year,
        i32_ty,
        vec![2010, 2012],
        SpacePredicateExpr::bool(true),
    );
    let s3 = make_int_values_domain(
        &mut types,
        other_same_name_space,
        other_same_name_axis,
        None,
        year,
        i32_ty,
        vec![2010, 2012],
        SpacePredicateExpr::bool(true),
    );
    let s4 = make_int_values_domain(
        &mut types,
        other_name_space,
        other_name_axis,
        None,
        step,
        i32_ty,
        vec![0, 1],
        SpacePredicateExpr::bool(true),
    );
    types.register_space_domain(orig_space, s1);
    types.register_space_domain(alias_space, s2);
    types.register_space_domain(other_same_name_space, s3);
    types.register_space_domain(other_name_space, s4);

    let orig_ty = types.point(SpaceRef::Named(orig_space));
    let alias_ty = types.point(SpaceRef::Named(alias_space));
    let same_shape_ty = types.point(SpaceRef::Named(other_same_name_space));
    let other_name_ty = types.point(SpaceRef::Named(other_name_space));

    let resolver = Resolver::new();
    let checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    let orig_proj = assert_resolved(checker.lookup_named_projection(orig_ty, year));
    let alias_proj = assert_resolved(checker.lookup_named_projection(alias_ty, year));
    let same_shape_proj = assert_resolved(checker.lookup_named_projection(same_shape_ty, year));

    // Matching portable SpaceMemberOrigin equates declarations across local DefIds.
    assert!(orig_proj.decl.same_declaration(&alias_proj.decl));
    // Equal shape and identical name on an unrelated space stay distinct.
    assert!(!orig_proj.decl.same_declaration(&same_shape_proj.decl));
    assert!(
        !orig_proj
            .source
            .same_source_identity(&same_shape_proj.source)
    );
    // Equal shape with a different axis name is absent.
    assert_eq!(
        checker.lookup_named_projection(other_name_ty, year),
        ProjectionLookup::Absent
    );
}

#[test]
fn privacy_excludes_unreachable_private_internal_and_const_struct_members() {
    let mut interner = Interner::new();
    let year = interner.intern("year");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);

    let local_private = DefId(0x1040);
    let remote_private = DefId(0x1041);
    let cross_pkg_internal = DefId(0x1042);
    let static_owner = DefId(0x1043);
    let public_owner = DefId(0x1044);

    let local_private_ty = types.intern(Type::Struct(local_private));
    let remote_private_ty = types.intern(Type::Struct(remote_private));
    let cross_pkg_internal_ty = types.intern(Type::Struct(cross_pkg_internal));
    let static_owner_ty = types.intern(Type::Struct(static_owner));
    let public_owner_ty = types.intern(Type::Struct(public_owner));
    let mixed_union_ty = types.intern(Type::Union(vec![remote_private_ty, public_owner_ty]));

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    make_struct_with_field(
        &mut checker.nominals,
        local_private,
        year,
        i32_ty,
        MemberVisibility::Private,
        Some(FieldModifier::Let),
    );
    make_struct_with_field(
        &mut checker.nominals,
        remote_private,
        year,
        i32_ty,
        MemberVisibility::Private,
        Some(FieldModifier::Let),
    );
    make_struct_with_field(
        &mut checker.nominals,
        cross_pkg_internal,
        year,
        i32_ty,
        MemberVisibility::Internal,
        Some(FieldModifier::Let),
    );
    make_struct_with_field(
        &mut checker.nominals,
        static_owner,
        year,
        i32_ty,
        MemberVisibility::Public,
        Some(FieldModifier::Const),
    );
    make_struct_with_field(
        &mut checker.nominals,
        public_owner,
        year,
        i32_ty,
        MemberVisibility::Public,
        Some(FieldModifier::Let),
    );
    checker.imports.other_module_structs.insert(remote_private);
    checker
        .imports
        .cross_package_structs
        .insert(cross_pkg_internal);

    assert!(matches!(
        checker.lookup_named_projection(local_private_ty, year),
        ProjectionLookup::Resolved(ResolvedProjection {
            source: ProjectionSource::Struct { owner_def_id },
            domain_mapping: None,
            ..
        }) if owner_def_id == local_private
    ));
    assert_eq!(
        checker.lookup_named_projection(remote_private_ty, year),
        ProjectionLookup::Absent
    );
    assert_eq!(
        checker.lookup_named_projection(cross_pkg_internal_ty, year),
        ProjectionLookup::Absent
    );
    assert_eq!(
        checker.lookup_named_projection(static_owner_ty, year),
        ProjectionLookup::Absent
    );
    // Private arm in a union hides the member instead of leaking or guessing.
    assert_eq!(
        checker.lookup_named_projection(mixed_union_ty, year),
        ProjectionLookup::Absent
    );
}

#[test]
fn unnamed_tensors_have_no_labels_and_record_members_never_create_axes() {
    let mut interner = Interner::new();
    let year = interner.intern("year");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape_2 = types.intern_index(IndexExpr::Tuple(vec![two]));
    let shape_2x2 = types.intern_index(IndexExpr::Tuple(vec![two, two]));

    let tensor_ty = types.tensor_with_shape(f32_ty, shape_2);
    let matrix_ty = types.matrix_with_shape(f32_ty, shape_2x2);
    let vector_ty = types.vector_with_width(f32_ty, two);
    let list_ty = types.array(i32_ty);
    let tuple_ty = types.intern(Type::Tuple(vec![i32_ty, f32_ty]));
    let record_ty = types.record(vec![(year, i32_ty)]);
    let alias_def = DefId(0x1050);
    let alias_record_ty = types.intern(Type::Alias(alias_def, record_ty));
    let ref_alias_record_ty = types.intern(Type::Ref(
        radix_types::SemanticMutability::Immutable,
        alias_record_ty,
    ));

    let resolver = Resolver::new();
    let checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    for unnamed in [tensor_ty, matrix_ty, vector_ty, list_ty, tuple_ty] {
        assert_eq!(
            checker.lookup_named_projection(unnamed, year),
            ProjectionLookup::Absent
        );
    }

    let rec_proj = assert_resolved(checker.lookup_named_projection(ref_alias_record_ty, year));
    assert_eq!(rec_proj.source, ProjectionSource::Record);
    assert_eq!(rec_proj.decl, ProjectionDecl::RecordMember { name: year });
    assert_eq!(rec_proj.value_ty, i32_ty);
    assert_eq!(rec_proj.domain_mapping, None);
}

#[test]
fn colliding_axes_and_distinct_union_declarations_report_ambiguous() {
    let mut interner = Interner::new();
    let year = interner.intern("year");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let extent = types.intern_index(IndexExpr::Literal(2));

    // 1. Malformed single SpaceDomainSpec with two axes named `year`.
    let dup_space = DefId(0x1060);
    types.register_space_domain(
        dup_space,
        SpaceDomainSpec {
            space_def_id: dup_space,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: DefId(0x1061),
                    origin: None,
                    name: year,
                    order: 0,
                    ty: i32_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(2010),
                        SpaceAxisValue::Int(2012),
                    ]),
                    extent,
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: DefId(0x1062),
                    origin: None,
                    name: year,
                    order: 1,
                    ty: i32_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(2020),
                        SpaceAxisValue::Int(2022),
                    ]),
                    extent,
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        },
    );
    let dup_point = types.point(SpaceRef::Named(dup_space));

    // 2. Colliding product `Left × Right` where both expose `year`.
    let left_id = DefId(0x1070);
    let right_id = DefId(0x1071);
    let left_spec = make_int_values_domain(
        &mut types,
        left_id,
        DefId(0x1072),
        None,
        year,
        i32_ty,
        vec![2010, 2012],
        SpacePredicateExpr::bool(true),
    );
    let right_spec = make_int_values_domain(
        &mut types,
        right_id,
        DefId(0x1073),
        None,
        year,
        i32_ty,
        vec![2020, 2022],
        SpacePredicateExpr::bool(true),
    );
    types.register_space_domain(left_id, left_spec);
    types.register_space_domain(right_id, right_spec);
    let product_point = types.point(SpaceRef::Binary {
        left: Box::new(SpaceRef::Named(left_id)),
        op: SpaceBinOp::Product,
        right: Box::new(SpaceRef::Named(right_id)),
    });

    // 3. Union of two distinct spaces exposing same-name `year` vs duplicate arm.
    let left_point = types.point(SpaceRef::Named(left_id));
    let right_point = types.point(SpaceRef::Named(right_id));
    let distinct_union = types.intern(Type::Union(vec![left_point, right_point]));
    let same_union = types.intern(Type::Union(vec![left_point, left_point]));

    let resolver = Resolver::new();
    let checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    match checker.lookup_named_projection(dup_point, year) {
        ProjectionLookup::Ambiguous(cands) => {
            assert_eq!(cands.len(), 2);
            assert!(!cands[0].decl.same_declaration(&cands[1].decl));
        }
        other => panic!("expected Ambiguous for duplicate axes, got {other:?}"),
    }
    match checker.lookup_named_projection(product_point, year) {
        ProjectionLookup::Ambiguous(cands) => {
            assert_eq!(cands.len(), 2);
            assert!(!cands[0].source.same_source_identity(&cands[1].source));
        }
        other => panic!("expected Ambiguous for colliding product axes, got {other:?}"),
    }
    match checker.lookup_named_projection(distinct_union, year) {
        ProjectionLookup::Ambiguous(cands) => {
            assert_eq!(cands.len(), 2);
            assert!(!cands[0].decl.same_declaration(&cands[1].decl));
        }
        other => panic!("expected Ambiguous for distinct union declarations, got {other:?}"),
    }
    let resolved_same = assert_resolved(checker.lookup_named_projection(same_union, year));
    assert_eq!(
        resolved_same.decl,
        ProjectionDecl::SpaceAxis {
            def_id: DefId(0x1072),
            origin: None,
            order: 0,
        }
    );
}

#[test]
fn applied_generic_struct_projection_substitutes_simple_compound_and_size_members() {
    let mut interner = Interner::new();
    let t_sym = interner.intern("T");
    let u_sym = interner.intern("U");
    let n_sym = interner.intern("N");
    let value_sym = interner.intern("value");
    let second_sym = interner.intern("second");
    let items_sym = interner.intern("items");
    let maybe_u_sym = interner.intern("maybe_u");
    let pair_sym = interner.intern("pair");
    let boxed_sym = interner.intern("boxed");
    let buf_sym = interner.intern("buf");
    let count_sym = interner.intern("count");

    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let str_ty = types.primitive(Primitive::String);
    let t_param = types.intern(Type::Param(t_sym));
    let u_param = types.intern(Type::Param(u_sym));
    let n_param = types.intern_index(IndexExpr::Param(n_sym));
    let four = types.intern_index(IndexExpr::Literal(4));

    let box_def = DefId(0x2001);
    let row_def = DefId(0x2002);
    let pair_def = DefId(0x2003);
    let sized_def = DefId(0x2004);
    let plain_def = DefId(0x2005);

    let box_base = types.intern(Type::Struct(box_def));
    let row_base = types.intern(Type::Struct(row_def));
    let pair_base = types.intern(Type::Struct(pair_def));
    let sized_base = types.intern(Type::Struct(sized_def));
    let plain_ty = types.intern(Type::Struct(plain_def));

    let list_t = types.array(t_param);
    let option_u = types.option(u_param);
    let tuple_tu = types.tuple(vec![t_param, u_param]);
    let box_t = types.intern(Type::Applied(box_base, vec![AppliedArg::Type(t_param)]));
    let bounded_t_n = types.bounded_array(t_param, n_param);

    // Pre-intern concrete compound types that side-effect-free lookup reuses.
    let list_i32 = types.array(i32_ty);
    let option_str = types.option(str_ty);
    let tuple_i32_str = types.tuple(vec![i32_ty, str_ty]);
    let box_i32 = types.intern(Type::Applied(box_base, vec![AppliedArg::Type(i32_ty)]));
    let bounded_f32_4 = types.bounded_array(f32_ty, four);

    let row_i32 = types.intern(Type::Applied(row_base, vec![AppliedArg::Type(i32_ty)]));
    let row_f32 = types.intern(Type::Applied(row_base, vec![AppliedArg::Type(f32_ty)]));
    let infer_var = InferVar(0);
    let infer_ty = types.intern(Type::Infer(infer_var));
    let row_inferred = types.intern(Type::Applied(row_base, vec![AppliedArg::Type(infer_ty)]));

    let row_alias = types.intern(Type::Alias(DefId(0x2006), row_i32));
    let ref_row_alias = types.intern(Type::Ref(SemanticMutability::Immutable, row_alias));

    let pair_i32_str = types.intern(Type::Applied(
        pair_base,
        vec![AppliedArg::Type(i32_ty), AppliedArg::Type(str_ty)],
    ));
    let sized_f32_4 = types.intern(Type::Applied(
        sized_base,
        vec![AppliedArg::Type(f32_ty), AppliedArg::Size(four)],
    ));
    let row_union_diff = types.intern(Type::Union(vec![row_i32, row_f32]));
    let row_union_same = types.intern(Type::Union(vec![row_i32, row_alias]));

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker
        .infer
        .substitutions
        .borrow_mut()
        .insert(infer_var, i32_ty);

    make_struct_with_field(
        &mut checker.nominals,
        box_def,
        value_sym,
        t_param,
        MemberVisibility::Public,
        Some(FieldModifier::Let),
    );
    make_struct_with_field(
        &mut checker.nominals,
        row_def,
        value_sym,
        t_param,
        MemberVisibility::Public,
        Some(FieldModifier::Let),
    );
    let mut pair_fields = FxHashMap::default();
    for (field_name, field_ty) in [
        (value_sym, t_param),
        (second_sym, u_param),
        (items_sym, list_t),
        (maybe_u_sym, option_u),
        (pair_sym, tuple_tu),
        (boxed_sym, box_t),
    ] {
        pair_fields.insert(
            field_name,
            StructFieldInfo {
                ty: field_ty,
                optional: false,
                required: true,
                span: Span::default(),
                modifier: Some(FieldModifier::Let),
                visibility: MemberVisibility::Public,
            },
        );
    }
    checker.nominals.structs.insert(
        pair_def,
        StructInfo {
            fields: pair_fields,
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
    make_struct_with_field(
        &mut checker.nominals,
        sized_def,
        buf_sym,
        bounded_t_n,
        MemberVisibility::Public,
        Some(FieldModifier::Let),
    );
    make_struct_with_field(
        &mut checker.nominals,
        plain_def,
        count_sym,
        i32_ty,
        MemberVisibility::Public,
        Some(FieldModifier::Let),
    );

    checker
        .nominals
        .type_params_by_def
        .insert(box_def, vec![t_sym]);
    checker
        .nominals
        .type_params_by_def
        .insert(row_def, vec![t_sym]);
    checker
        .nominals
        .type_params_by_def
        .insert(pair_def, vec![t_sym, u_sym]);
    checker
        .nominals
        .type_params_by_def
        .insert(sized_def, vec![t_sym, n_sym]);

    let types_len_before = checker.types.type_count();
    let errors_before = checker.errors.len();
    let subs_before = checker.infer.substitutions.borrow().len();

    // Direct single-param substitution (`Row<i32>.value` -> `i32`).
    let row_proj = assert_resolved(checker.lookup_named_projection(row_i32, value_sym));
    assert_eq!(row_proj.value_ty, i32_ty);
    assert_eq!(
        row_proj.source,
        ProjectionSource::Struct {
            owner_def_id: row_def,
        }
    );

    // Alias + ref access marker + solved inference arg transparency.
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(ref_row_alias, value_sym)).value_ty,
        i32_ty
    );
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(row_inferred, value_sym)).value_ty,
        i32_ty
    );

    // Multi-param and compound field substitutions (`Pair<i32, textus>`).
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(pair_i32_str, value_sym)).value_ty,
        i32_ty
    );
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(pair_i32_str, second_sym)).value_ty,
        str_ty
    );
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(pair_i32_str, items_sym)).value_ty,
        list_i32
    );
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(pair_i32_str, maybe_u_sym)).value_ty,
        option_str
    );
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(pair_i32_str, pair_sym)).value_ty,
        tuple_i32_str
    );
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(pair_i32_str, boxed_sym)).value_ty,
        box_i32
    );

    // Size parameter substitution (`SizedVec<f32, 4>.buf` -> `lista<f32, 4>`).
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(sized_f32_4, buf_sym)).value_ty,
        bounded_f32_4
    );

    // Non-generic struct and unapplied generic struct retain their declared field types.
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(plain_ty, count_sym)).value_ty,
        i32_ty
    );
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(row_base, value_sym)).value_ty,
        t_param
    );

    // Unions compare substituted member types rather than raw `Type::Param`.
    assert!(matches!(
        checker.lookup_named_projection(row_union_diff, value_sym),
        ProjectionLookup::Ambiguous(cands) if cands.len() == 2 && cands[0].value_ty != cands[1].value_ty
    ));
    assert_eq!(
        assert_resolved(checker.lookup_named_projection(row_union_same, value_sym)).value_ty,
        i32_ty
    );

    // Side-effect-free invariant must still hold.
    assert_eq!(checker.types.type_count(), types_len_before);
    assert_eq!(checker.errors.len(), errors_before);
    assert_eq!(checker.infer.substitutions.borrow().len(), subs_before);
}

#[test]
fn applied_generic_struct_still_enforces_privacy_and_const_exclusions() {
    let mut interner = Interner::new();
    let t_sym = interner.intern("T");
    let secret_sym = interner.intern("secret");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let t_param = types.intern(Type::Param(t_sym));

    let remote_private_def = DefId(0x2010);
    let cross_pkg_internal_def = DefId(0x2011);
    let static_const_def = DefId(0x2012);

    let remote_private_base = types.intern(Type::Struct(remote_private_def));
    let cross_pkg_base = types.intern(Type::Struct(cross_pkg_internal_def));
    let static_const_base = types.intern(Type::Struct(static_const_def));

    let remote_private_i32 = types.intern(Type::Applied(
        remote_private_base,
        vec![AppliedArg::Type(i32_ty)],
    ));
    let cross_pkg_i32 = types.intern(Type::Applied(
        cross_pkg_base,
        vec![AppliedArg::Type(i32_ty)],
    ));
    let static_const_i32 = types.intern(Type::Applied(
        static_const_base,
        vec![AppliedArg::Type(i32_ty)],
    ));

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    for (def, vis, modifier) in [
        (
            remote_private_def,
            MemberVisibility::Private,
            Some(FieldModifier::Let),
        ),
        (
            cross_pkg_internal_def,
            MemberVisibility::Internal,
            Some(FieldModifier::Let),
        ),
        (
            static_const_def,
            MemberVisibility::Public,
            Some(FieldModifier::Const),
        ),
    ] {
        make_struct_with_field(
            &mut checker.nominals,
            def,
            secret_sym,
            t_param,
            vis,
            modifier,
        );
        checker.nominals.type_params_by_def.insert(def, vec![t_sym]);
    }
    checker
        .imports
        .other_module_structs
        .insert(remote_private_def);
    checker
        .imports
        .cross_package_structs
        .insert(cross_pkg_internal_def);

    assert_eq!(
        checker.lookup_named_projection(remote_private_i32, secret_sym),
        ProjectionLookup::Absent
    );
    assert_eq!(
        checker.lookup_named_projection(cross_pkg_i32, secret_sym),
        ProjectionLookup::Absent
    );
    assert_eq!(
        checker.lookup_named_projection(static_const_i32, secret_sym),
        ProjectionLookup::Absent
    );
}

#[test]
fn effective_projection_read_type_wraps_optional_once_and_interns_compound_substitutions() {
    let mut interner = Interner::new();
    let t_sym = interner.intern("T");
    let year_sym = interner.intern("year");
    let maybe_sym = interner.intern("maybe");
    let items_sym = interner.intern("items");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let t_param = types.intern(Type::Param(t_sym));
    let opt_t = types.option(t_param);
    let list_t = types.array(t_param);

    let row_def = DefId(0x2020);
    let opt_row_def = DefId(0x2021);
    let row_base = types.intern(Type::Struct(row_def));
    let opt_row_base = types.intern(Type::Struct(opt_row_def));
    let row_i32 = types.intern(Type::Applied(row_base, vec![AppliedArg::Type(i32_ty)]));
    let ref_row_i32 = types.access_marker(radix_types::AccessMarker::Ref, row_i32);
    let opt_row_ty = opt_row_base;
    let union_row_i32 = types.intern(Type::Union(vec![row_i32, row_i32]));

    // Intentionally do NOT pre-intern Option<i32> or list<i32>.
    assert!(types.find_interned(&Type::Option(i32_ty)).is_none());
    assert!(types.find_interned(&Type::Array(i32_ty)).is_none());

    let resolver = Resolver::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);

    let mut row_fields = FxHashMap::default();
    row_fields.insert(
        year_sym,
        StructFieldInfo {
            ty: t_param,
            optional: true,
            modifier: Some(FieldModifier::Let),
            visibility: MemberVisibility::Public,
            required: false,
            span: Span::default(),
        },
    );
    row_fields.insert(
        maybe_sym,
        StructFieldInfo {
            ty: opt_t,
            optional: true,
            modifier: Some(FieldModifier::Let),
            visibility: MemberVisibility::Public,
            required: false,
            span: Span::default(),
        },
    );
    row_fields.insert(
        items_sym,
        StructFieldInfo {
            ty: list_t,
            optional: false,
            modifier: Some(FieldModifier::Let),
            visibility: MemberVisibility::Public,
            required: true,
            span: Span::default(),
        },
    );
    checker.nominals.structs.insert(
        row_def,
        StructInfo {
            fields: row_fields,
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );
    checker
        .nominals
        .type_params_by_def
        .insert(row_def, vec![t_sym]);

    let mut opt_row_fields = FxHashMap::default();
    opt_row_fields.insert(
        year_sym,
        StructFieldInfo {
            ty: i32_ty,
            optional: true,
            modifier: Some(FieldModifier::Let),
            visibility: MemberVisibility::Public,
            required: false,
            span: Span::default(),
        },
    );
    checker.nominals.structs.insert(
        opt_row_def,
        StructInfo {
            fields: opt_row_fields,
            methods: FxHashMap::default(),
            method_visibility: FxHashMap::default(),
        },
    );

    // `lookup_named_projection` itself remains side-effect-free.
    let before = checker.types.type_count();
    let plain_opt_proj = assert_resolved(checker.lookup_named_projection(opt_row_ty, year_sym));
    assert_eq!(plain_opt_proj.value_ty, i32_ty);
    assert_eq!(
        plain_opt_proj.decl,
        ProjectionDecl::StructMember {
            owner_def_id: opt_row_def,
            name: year_sym,
            optional: true,
        }
    );
    let generic_year_proj = assert_resolved(checker.lookup_named_projection(row_i32, year_sym));
    assert_eq!(generic_year_proj.value_ty, i32_ty);
    let generic_maybe_proj = assert_resolved(checker.lookup_named_projection(row_i32, maybe_sym));
    let generic_items_proj = assert_resolved(checker.lookup_named_projection(row_i32, items_sym));
    let union_items_proj =
        assert_resolved(checker.lookup_named_projection(union_row_i32, items_sym));
    let ref_year_proj = assert_resolved(checker.lookup_named_projection(ref_row_i32, year_sym));
    assert_eq!(checker.types.type_count(), before);

    // `effective_projection_read_type` interns compound substituted types and wraps optional once.
    let opt_i32 = checker.effective_projection_read_type(opt_row_ty, &plain_opt_proj);
    assert_eq!(checker.types.get(opt_i32), &Type::Option(i32_ty));
    assert_eq!(
        checker.effective_projection_read_type(row_i32, &generic_year_proj),
        opt_i32
    );
    assert_eq!(
        checker.effective_projection_read_type(row_i32, &generic_maybe_proj),
        opt_i32
    );
    let list_i32 = checker.effective_projection_read_type(row_i32, &generic_items_proj);
    assert_eq!(checker.types.get(list_i32), &Type::Array(i32_ty));
    assert_eq!(
        checker.effective_projection_read_type(union_row_i32, &union_items_proj),
        list_i32
    );

    let ref_year_ty = checker.effective_projection_read_type(ref_row_i32, &ref_year_proj);
    assert_eq!(
        checker.types.peel_access_marker(ref_year_ty),
        (Some(radix_types::AccessMarker::Ref), opt_i32)
    );
}
