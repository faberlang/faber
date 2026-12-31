//! [`TypeTable`] semantic contract coverage: assignability, equality, snapshots,
//! and type constructor behavior (bare, sized, instans, collection, atomic,
//! bytes, sparsa, matrix).
//!
//! Includes regression for Option→ignotum assignment (F2 regression) and
//! bidirectional bytes↔list<integer<u8>> unify.

use crate::BitsWidth;
use crate::DefId;
use crate::InstansPrecision;
use crate::NumericWidth;
use crate::TypeId;
use crate::index::{
    IndexArithmeticError, IndexExpr, IndexId, RuntimeExtentId, add_index_constant,
    compose_index_affine_constant, divide_index_exact, evaluate_index_dimension,
    i64s_from_literal_index,
};
use crate::{
    AccessMarker, AppliedArg, BuiltinTensorEdgePolicy, CollectionKind, FloatPolicy, FuncSig,
    GenericParamDescriptor, GenericParamSort, HeapDirection, InferVar, IntPolicy, ParamType,
    Primitive, SemanticGenericParamDefault, SemanticMutability, SemanticParamMode,
    TensorFamilyKind, Type, TypeParamConstraint, TypeTable, TypeTableSnapshot,
    collection_type_specs, is_atomic_element_type, is_intervallum_bound_type,
    lookup_collection_type_spec, lookup_primitive_type_spec, lookup_tensor_family_type_spec,
    primitive_type_specs, tensor_family_type_specs,
};

#[test]
fn family_witness_types_do_not_prove_equality_or_assignment() {
    let mut types = TypeTable::new();
    let space = crate::SpaceRef::Apply {
        base: Box::new(crate::SpaceRef::Named(DefId(100))),
        span: (10, 20),
    };
    let point = types.point(space.clone());
    let wrapped = types.array(point);
    let relation = crate::SpaceRef::Relation {
        left: Box::new(space.clone()),
        right: Box::new(crate::SpaceRef::Named(DefId(101))),
    };
    let element = types.primitive(Primitive::Int);
    let field = types.intern(Type::Field {
        domain: relation,
        element,
        layout: crate::FieldLayout::Compact,
    });
    assert!(!types.space_refs_equal(&space, &space));
    assert_eq!(types.space_ref_subset(&space, &space), None);
    assert!(!types.is_assignable(point, point));
    assert!(!types.equals(wrapped, wrapped));
    assert!(!types.is_assignable(wrapped, wrapped));
    assert!(!types.equals(field, field));
    assert!(!types.is_assignable(field, field));
    let plain = types.primitive(Primitive::Int);
    assert!(types.equals(plain, plain));
    assert!(types.is_assignable(plain, plain));
}

#[test]
fn family_application_witness_compatibility_is_explicit_and_sound() {
    use crate::{
        SpaceApplicationWitness, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
        SpaceFamilyCompatibility, SpacePredicateExpr, SpaceRef, SpaceWitnessArg,
    };

    let mut types = TypeTable::new();
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let team_ty = types.point(SpaceRef::Named(DefId(10)));
    let other_team_ty = types.point(SpaceRef::Named(DefId(11)));
    let size4 = types.intern_index(IndexExpr::Literal(4));
    let size8 = types.intern_index(IndexExpr::Literal(8));

    let same_a = SpaceRef::Apply {
        base: Box::new(SpaceRef::Named(DefId(100))),
        span: (10, 20),
    };
    let same_b = SpaceRef::Apply {
        base: Box::new(SpaceRef::Named(DefId(100))),
        span: (30, 40),
    };
    let diff_team = SpaceRef::Apply {
        base: Box::new(SpaceRef::Named(DefId(100))),
        span: (50, 60),
    };
    let diff_size = SpaceRef::Apply {
        base: Box::new(SpaceRef::Named(DefId(100))),
        span: (70, 80),
    };

    // Unregistered applications remain explicitly Unknown.
    assert_eq!(
        types.space_application_compatibility((10, 20), (30, 40)),
        SpaceFamilyCompatibility::Unknown
    );

    // Value-dependent family: same bound witness DefId is Equivalent; distinct DefId is Unknown.
    types.register_space_application(
        (10, 20),
        SpaceApplicationWitness {
            root_def_id: DefId(100),
            generic_args: vec![AppliedArg::Size(size4)],
            value_args: vec![SpaceWitnessArg {
                def_id: DefId(1),
                ty: team_ty,
            }],
            dependent_value_args: vec![0],
            constant_domain: None,
        },
    );
    types.register_space_application(
        (30, 40),
        SpaceApplicationWitness {
            root_def_id: DefId(100),
            generic_args: vec![AppliedArg::Size(size4)],
            value_args: vec![SpaceWitnessArg {
                def_id: DefId(1),
                ty: team_ty,
            }],
            dependent_value_args: vec![0],
            constant_domain: None,
        },
    );
    types.register_space_application(
        (50, 60),
        SpaceApplicationWitness {
            root_def_id: DefId(100),
            generic_args: vec![AppliedArg::Size(size4)],
            value_args: vec![SpaceWitnessArg {
                def_id: DefId(2),
                ty: team_ty,
            }],
            dependent_value_args: vec![0],
            constant_domain: None,
        },
    );
    types.register_space_application(
        (70, 80),
        SpaceApplicationWitness {
            root_def_id: DefId(100),
            generic_args: vec![AppliedArg::Size(size8)],
            value_args: vec![SpaceWitnessArg {
                def_id: DefId(1),
                ty: team_ty,
            }],
            dependent_value_args: vec![0],
            constant_domain: None,
        },
    );

    assert_eq!(
        types.space_application_compatibility((10, 20), (30, 40)),
        SpaceFamilyCompatibility::Equivalent
    );
    assert!(types.space_refs_equal(&same_a, &same_b));
    assert_eq!(types.space_ref_subset(&same_a, &same_b), Some(true));
    let pa = types.point(same_a.clone());
    let pb = types.point(same_b.clone());
    assert!(types.is_assignable(pa, pb));

    // Distinct witness DefIds on a value-dependent family are explicitly Unknown.
    assert_eq!(
        types.space_application_compatibility((10, 20), (50, 60)),
        SpaceFamilyCompatibility::Unknown
    );
    assert!(!types.space_refs_equal(&same_a, &diff_team));
    assert_eq!(types.space_ref_subset(&same_a, &diff_team), None);

    // Distinct concrete size arguments are Incompatible.
    assert_eq!(
        types.space_application_compatibility((10, 20), (70, 80)),
        SpaceFamilyCompatibility::Incompatible
    );
    assert_eq!(types.space_ref_subset(&same_a, &diff_size), Some(false));

    // Equal-cardinality unrelated constant domains are Incompatible (never alias by count).
    let even_dom = SpaceDomainSpec {
        space_def_id: DefId(200),
        type_param_names: vec![],
        axes: vec![SpaceAxisSpec {
            def_id: DefId(201),
            origin: None,
            name: radix_lexer::Symbol(1),
            order: 0,
            ty: u64_ty,
            domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
            extent: types.intern_index(IndexExpr::Literal(2)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: SpacePredicateExpr::bool(true),
    };
    let odd_dom = SpaceDomainSpec {
        space_def_id: DefId(300),
        type_param_names: vec![],
        axes: vec![SpaceAxisSpec {
            def_id: DefId(301),
            origin: None,
            name: radix_lexer::Symbol(1),
            order: 0,
            ty: u64_ty,
            domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(1), SpaceAxisValue::Int(3)]),
            extent: types.intern_index(IndexExpr::Literal(2)),
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_application(
        (90, 100),
        SpaceApplicationWitness {
            root_def_id: DefId(200),
            generic_args: vec![],
            value_args: vec![SpaceWitnessArg {
                def_id: DefId(1),
                ty: team_ty,
            }],
            dependent_value_args: vec![],
            constant_domain: Some(even_dom.clone()),
        },
    );
    types.register_space_application(
        (110, 120),
        SpaceApplicationWitness {
            root_def_id: DefId(200),
            generic_args: vec![],
            value_args: vec![SpaceWitnessArg {
                def_id: DefId(2),
                ty: other_team_ty,
            }],
            dependent_value_args: vec![],
            constant_domain: Some(even_dom),
        },
    );
    types.register_space_application(
        (130, 140),
        SpaceApplicationWitness {
            root_def_id: DefId(300),
            generic_args: vec![],
            value_args: vec![SpaceWitnessArg {
                def_id: DefId(1),
                ty: team_ty,
            }],
            dependent_value_args: vec![],
            constant_domain: Some(odd_dom),
        },
    );

    // Same constant family with distinct arguments is Equivalent (Revised Ruling 8).
    assert_eq!(
        types.space_application_compatibility((90, 100), (110, 120)),
        SpaceFamilyCompatibility::Equivalent
    );
    // Disjoint equal-cardinality constant families are Incompatible.
    assert_eq!(
        types.space_application_compatibility((90, 100), (130, 140)),
        SpaceFamilyCompatibility::Incompatible
    );
    // Unrelated point domains with identical ordinal payloads never alias.
    assert!(!types.is_assignable(team_ty, other_team_ty));
    assert!(!types.equals(team_ty, other_team_ty));
}

#[test]
fn space_witness_and_point_type_param_yield_same_arg_type_and_stay_distinct() {
    let mut types = TypeTable::new();
    let team_def = DefId(10);
    let other_def = DefId(11);
    let t_witness = DefId(20);
    let u_witness = DefId(21);
    let p_sym = radix_lexer::Symbol(30);
    let size_n = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(31)));
    let eight = types.intern_index(IndexExpr::Literal(8));

    let team_ref = crate::SpaceRef::Named(team_def);
    let other_ref = crate::SpaceRef::Named(other_def);
    let team_point = types.point(team_ref.clone());
    let specialized_team = crate::SpaceRef::Specialize {
        base: Box::new(team_ref.clone()),
        args: vec![AppliedArg::Size(eight)],
    };
    let specialized_point = types.point(specialized_team.clone());

    // Form A: `space T` with `point<T> team`.
    let form_a_arg = types.point(crate::SpaceRef::Named(t_witness));
    // Form B: `point P` with `P team`.
    let form_b_arg = types.intern(Type::Param(p_sym));

    // Independent parameters have no invented tie before substitution.
    assert!(!types.equals(form_a_arg, form_b_arg));
    assert!(!types.is_assignable(form_a_arg, form_b_arg));
    assert!(!types.is_assignable(form_b_arg, form_a_arg));
    assert_eq!(
        types.space_ref_subset(
            &crate::SpaceRef::Named(t_witness),
            &crate::SpaceRef::Named(u_witness)
        ),
        None
    );

    // Substituting `T -> Team` and `P -> point<Team>` independently yields the same type.
    let mut space_map = handroll::FxHashMap::default();
    space_map.insert(t_witness, team_ref.clone());
    let empty_points = handroll::FxHashMap::default();
    let empty_spaces = handroll::FxHashMap::default();
    let mut point_map = handroll::FxHashMap::default();
    point_map.insert(p_sym, team_point);

    let sub_a = types.substitute_space_family_type(form_a_arg, &space_map, &empty_points);
    let sub_b = types.substitute_space_family_type(form_b_arg, &empty_spaces, &point_map);
    assert!(types.equals(sub_a, sub_b));
    assert!(types.equals(sub_a, team_point));

    // Substituting `space T` never touches `point P`, and substituting `point P` never touches `T`.
    let b_with_space_map =
        types.substitute_space_family_type(form_b_arg, &space_map, &empty_points);
    assert!(types.equals(b_with_space_map, form_b_arg));
    let a_with_point_map =
        types.substitute_space_family_type(form_a_arg, &empty_spaces, &point_map);
    assert!(types.equals(a_with_point_map, form_a_arg));

    // Originating specialized `SpaceRef` is preserved verbatim through substitution.
    let mut spec_space_map = handroll::FxHashMap::default();
    spec_space_map.insert(t_witness, specialized_team.clone());
    let sub_spec_a = types.substitute_space_family_type(form_a_arg, &spec_space_map, &empty_points);
    let mut spec_point_map = handroll::FxHashMap::default();
    spec_point_map.insert(p_sym, specialized_point);
    let sub_spec_b = types.substitute_space_family_type(form_b_arg, &empty_spaces, &spec_point_map);
    assert!(types.equals(sub_spec_a, specialized_point));
    assert!(types.equals(sub_spec_b, specialized_point));

    // Nested `Specialize` rewrites domain witness `Type::Space(T)` without touching `Size`.
    let nested = crate::SpaceRef::Specialize {
        base: Box::new(crate::SpaceRef::Named(DefId(99))),
        args: vec![
            AppliedArg::Type(types.space(t_witness)),
            AppliedArg::Size(size_n),
        ],
    };
    let rewritten = types.substitute_space_ref_witnesses(&nested, &space_map);
    assert!(matches!(
        rewritten,
        crate::SpaceRef::Specialize { args, .. }
            if args.len() == 2
                && args[0] == AppliedArg::Type(types.space(team_def))
                && args[1] == AppliedArg::Size(size_n)
    ));
    // Distinct domain witnesses remain distinct after substitution.
    let mut other_map = handroll::FxHashMap::default();
    other_map.insert(u_witness, other_ref);
    let u_point = types.point(crate::SpaceRef::Named(u_witness));
    let sub_other = types.substitute_space_family_type(u_point, &other_map, &empty_points);
    assert!(!types.equals(sub_a, sub_other));
    // Bare `space` is never interchangeable with `point<space>`.
    let team_space = types.space(team_def);
    assert!(!types.equals(team_space, team_point));
    assert!(!types.is_assignable(team_space, team_point));
}

#[test]
fn concrete_parameterized_integer_interns_and_checks_extents() {
    use crate::WidthLowerIssue;

    let mut types = TypeTable::new();
    for (bits, signed, width) in [
        (2, true, NumericWidth::SignedBits(2)),
        (64, true, NumericWidth::I64),
        (1, false, NumericWidth::UnsignedBits(1)),
        (64, false, NumericWidth::U64),
    ] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        let expected = types.sized_numeric(Primitive::Int, width);
        assert_eq!(
            types.concrete_parameterized_integer(index, signed),
            Ok(Some(expected))
        );
    }
    let one = types.intern_index(IndexExpr::Literal(1));
    assert_eq!(
        types.concrete_parameterized_integer(one, true),
        Err(WidthLowerIssue::ParamIntInvalidWidth)
    );
    let over_max = types.intern_index(IndexExpr::Literal(65536));
    assert_eq!(
        types.concrete_parameterized_integer(over_max, false),
        Err(WidthLowerIssue::ParamIntInvalidWidth)
    );
    let base = types.intern_index(IndexExpr::Literal(8));
    let expression = types.intern_index(IndexExpr::Affine { base, offset: 56 });
    let expected = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    assert_eq!(
        types.concrete_parameterized_integer(expression, true),
        Ok(Some(expected))
    );
    let parameter = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(10)));
    assert_eq!(
        types.concrete_parameterized_integer(parameter, true),
        Ok(None)
    );
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
        parameter: 0,
    }));
    assert_eq!(
        types.concrete_parameterized_integer(runtime, false),
        Err(WidthLowerIssue::ParamIntExtentNotStatic)
    );
}

#[test]
fn concrete_parameterized_integer_checks_symbolic_and_overflowing_expressions() {
    use crate::WidthLowerIssue;

    let mut types = TypeTable::new();
    let parameter = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(11)));
    let symbolic = types.intern_index(IndexExpr::Affine {
        base: parameter,
        offset: 1,
    });
    let invalid_division = types.intern_index(IndexExpr::Divide {
        numerator: symbolic,
        divisor: 0,
    });
    let max = types.intern_index(IndexExpr::Literal(u64::MAX));
    let overflow = types.intern_index(IndexExpr::Affine {
        base: max,
        offset: 1,
    });
    for signed in [true, false] {
        assert_eq!(
            types.concrete_parameterized_integer(symbolic, signed),
            Ok(None)
        );
        for invalid in [invalid_division, overflow] {
            assert_eq!(
                types.concrete_parameterized_integer(invalid, signed),
                Err(WidthLowerIssue::ParamIntInvalidWidth)
            );
        }
    }
}

#[test]
fn concrete_parameterized_integer_expression_division_and_nonstatic_nesting() {
    use crate::WidthLowerIssue;

    let mut types = TypeTable::new();
    let sixteen = types.intern_index(IndexExpr::Literal(16));
    let eight = types.intern_index(IndexExpr::Divide {
        numerator: sixteen,
        divisor: 2,
    });
    let seventeen = types.intern_index(IndexExpr::Literal(17));
    let fractional = types.intern_index(IndexExpr::Divide {
        numerator: seventeen,
        divisor: 2,
    });
    let negative = types.intern_index(IndexExpr::Affine {
        base: sixteen,
        offset: -17,
    });
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
        parameter: 0,
    }));
    let nested_runtime = types.intern_index(IndexExpr::Divide {
        numerator: runtime,
        divisor: 2,
    });
    for (signed, width) in [(true, NumericWidth::I8), (false, NumericWidth::U8)] {
        let expected = types.sized_numeric(Primitive::Int, width);
        assert_eq!(
            types.concrete_parameterized_integer(eight, signed),
            Ok(Some(expected))
        );
        for invalid in [fractional, negative] {
            assert_eq!(
                types.concrete_parameterized_integer(invalid, signed),
                Err(WidthLowerIssue::ParamIntInvalidWidth)
            );
        }
        assert_eq!(
            types.concrete_parameterized_integer(nested_runtime, signed),
            Err(WidthLowerIssue::ParamIntExtentNotStatic)
        );
    }
}

#[test]
fn concrete_parameterized_integer_matches_all_shorthand_widths() {
    use crate::WidthLowerIssue;

    let mut types = TypeTable::new();
    for signed in [true, false] {
        for bits in [
            0_u64, 1, 2, 7, 8, 16, 32, 63, 64, 65, 128, 256, 512, 65535, 65536,
        ] {
            let index = types.intern_index(IndexExpr::Literal(bits));
            let expected_width = match (signed, bits) {
                (true, 2..=65535) => Some(match bits {
                    8 => NumericWidth::I8,
                    16 => NumericWidth::I16,
                    32 => NumericWidth::I32,
                    64 => NumericWidth::I64,
                    _ => NumericWidth::SignedBits(bits as u16),
                }),
                (false, 1..=65535) => Some(match bits {
                    8 => NumericWidth::U8,
                    16 => NumericWidth::U16,
                    32 => NumericWidth::U32,
                    64 => NumericWidth::U64,
                    _ => NumericWidth::UnsignedBits(bits as u16),
                }),
                _ => None,
            };
            let expected = expected_width
                .map(|width| Some(types.sized_numeric(Primitive::Int, width)))
                .ok_or(WidthLowerIssue::ParamIntInvalidWidth);
            assert_eq!(
                types.concrete_parameterized_integer(index, signed),
                expected,
                "bits={bits}, signed={signed}"
            );
        }
    }
}

#[test]
fn parameterized_integer_types_preserve_shorthand_equality_and_hash() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    fn hash_type(ty: &Type) -> u64 {
        let mut hasher = DefaultHasher::new();
        ty.hash(&mut hasher);
        hasher.finish()
    }

    let mut types = TypeTable::new();
    for (bits, signed, width) in [
        (3, true, NumericWidth::SignedBits(3)),
        (8, true, NumericWidth::I8),
        (1, false, NumericWidth::UnsignedBits(1)),
        (64, false, NumericWidth::U64),
    ] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        let parameterized = types
            .concrete_parameterized_integer(index, signed)
            .unwrap()
            .unwrap();
        let shorthand = types.sized_numeric(Primitive::Int, width);
        assert_eq!(parameterized, shorthand);
        assert!(types.equals(parameterized, shorthand));
        assert_eq!(
            hash_type(types.get(parameterized)),
            hash_type(&Type::SizedNumeric(Primitive::Int, width))
        );
        let value = types.primitive(Primitive::Value);
        assert!(types.is_assignable(parameterized, value));
    }
    let signed = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let unsigned = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let bare_int = types.primitive(Primitive::Int);
    assert!(types.equals(signed, bare_int));
    assert!(types.equals(bare_int, signed));
    assert!(!types.equals(unsigned, bare_int));
    assert!(!types.equals(bare_int, unsigned));
}

#[test]
fn symbolic_signed_unsigned_ctors_canonicalize_and_intern() {
    use std::hash::{DefaultHasher, Hash, Hasher};

    fn hash_type(ty: &Type) -> u64 {
        let mut hasher = DefaultHasher::new();
        ty.hash(&mut hasher);
        hasher.finish()
    }

    let mut types = TypeTable::new();

    // Concrete valid widths canonicalize identically to shorthand SizedNumeric.
    for (bits, signed, width) in [
        (2, true, NumericWidth::SignedBits(2)),
        (3, true, NumericWidth::SignedBits(3)),
        (8, true, NumericWidth::I8),
        (64, true, NumericWidth::I64),
        (1, false, NumericWidth::UnsignedBits(1)),
        (8, false, NumericWidth::U8),
        (64, false, NumericWidth::U64),
    ] {
        let index = types.intern_index(IndexExpr::Literal(bits));
        let constructed = if signed {
            types.symbolic_signed(index)
        } else {
            types.symbolic_unsigned(index)
        };
        let shorthand = types.sized_numeric(Primitive::Int, width);
        assert_eq!(constructed, shorthand, "bits={bits}, signed={signed}");
    }

    // Static affine/divide expressions that evaluate to valid widths also canonicalize.
    let sixteen = types.intern_index(IndexExpr::Literal(16));
    let eight = types.intern_index(IndexExpr::Divide {
        numerator: sixteen,
        divisor: 2,
    });
    assert_eq!(
        types.symbolic_signed(eight),
        types.sized_numeric(Primitive::Int, NumericWidth::I8)
    );
    assert_eq!(
        types.symbolic_unsigned(eight),
        types.sized_numeric(Primitive::Int, NumericWidth::U8)
    );

    // Symbolic extents intern as SymbolicSigned / SymbolicUnsigned.
    let w = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(41)));
    let w_dup = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(41)));
    let w_other = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(42)));
    assert_ne!(w, w_dup);
    let sym_signed = types.symbolic_signed(w);
    let sym_signed_equiv = types.symbolic_signed(w_dup);
    let sym_signed_other = types.symbolic_signed(w_other);
    let sym_unsigned = types.symbolic_unsigned(w);
    let sym_unsigned_equiv = types.symbolic_unsigned(w_dup);
    assert_ne!(sym_signed, sym_signed_equiv);
    assert_ne!(sym_unsigned, sym_unsigned_equiv);

    assert_eq!(types.get(sym_signed), &Type::SymbolicSigned { width: w });
    assert_eq!(
        types.get(sym_unsigned),
        &Type::SymbolicUnsigned { width: w }
    );
    assert!(types.equals(sym_signed, sym_signed));
    assert!(types.equals(sym_signed, sym_signed_equiv));
    assert!(!types.equals(sym_signed, sym_signed_other));
    assert!(types.equals(sym_unsigned, sym_unsigned_equiv));
    assert!(!types.equals(sym_signed, sym_unsigned));

    // Invalid concrete widths stay interned on the infallible constructor (matching symbolic_float).
    let one = types.intern_index(IndexExpr::Literal(1));
    let invalid_signed = types.symbolic_signed(one);
    assert_eq!(
        types.get(invalid_signed),
        &Type::SymbolicSigned { width: one }
    );
    let over_max = types.intern_index(IndexExpr::Literal(65536));
    let invalid_unsigned = types.symbolic_unsigned(over_max);
    assert_eq!(
        types.get(invalid_unsigned),
        &Type::SymbolicUnsigned { width: over_max }
    );

    // Hash distinguishes Signed vs Unsigned and preserves snapshot bounds.
    assert_ne!(
        hash_type(types.get(sym_signed)),
        hash_type(types.get(sym_unsigned))
    );
    let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot restores");
    assert_eq!(restored.get(sym_signed), &Type::SymbolicSigned { width: w });
    assert_eq!(
        restored.get(sym_unsigned),
        &Type::SymbolicUnsigned { width: w }
    );

    // Assignability to Value and self-assignability.
    let value = types.primitive(Primitive::Value);
    assert!(types.is_assignable(sym_signed, sym_signed_equiv));
    assert!(types.is_assignable(sym_unsigned, sym_unsigned_equiv));
    assert!(!types.is_assignable(sym_signed, sym_unsigned));
    assert!(types.is_assignable(sym_signed, value));
    assert!(types.is_assignable(sym_unsigned, value));
}

#[test]
fn primitive_signed_unsigned_transitional_equality_and_lattice() {
    let mut types = TypeTable::new();
    let bare_int = types.primitive(Primitive::Int);
    let bare_signed = types.primitive(Primitive::Signed);
    let bare_unsigned = types.primitive(Primitive::Unsigned);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let value = types.primitive(Primitive::Value);

    // Canonical names stay display-only; Primitive::from_name must NOT intercept signatus/insignatus.
    assert_eq!(Primitive::Signed.canonical_name(), "signatus");
    assert_eq!(Primitive::Unsigned.canonical_name(), "insignatus");
    assert_eq!(Primitive::from_name("signatus"), None);
    assert_eq!(Primitive::from_name("insignatus"), None);
    assert_eq!(
        crate::BuiltinTypeHead::from_canonical_name("signatus"),
        Some(crate::BuiltinTypeHead::Signed)
    );
    assert_eq!(
        crate::BuiltinTypeHead::from_canonical_name("insignatus"),
        Some(crate::BuiltinTypeHead::Unsigned)
    );

    // Equivalence classes: {Int, Signed, i64} and {Unsigned, u64}.
    assert!(types.equals(bare_int, bare_signed));
    assert!(types.equals(bare_signed, bare_int));
    assert!(types.equals(bare_signed, i64_ty));
    assert!(types.equals(i64_ty, bare_signed));
    assert!(types.equals(bare_unsigned, u64_ty));
    assert!(types.equals(u64_ty, bare_unsigned));
    assert!(!types.equals(bare_signed, bare_unsigned));
    assert!(!types.equals(bare_int, bare_unsigned));
    assert!(!types.equals(bare_unsigned, i64_ty));

    // Union sort keys agree across each equivalence class.
    assert_eq!(
        types.union_member_sort_key(bare_int),
        types.union_member_sort_key(bare_signed)
    );
    assert_eq!(
        types.union_member_sort_key(bare_signed),
        types.union_member_sort_key(i64_ty)
    );
    assert_eq!(
        types.union_member_sort_key(bare_unsigned),
        types.union_member_sort_key(u64_ty)
    );

    // Widening and dynamic value assignability.
    assert!(types.is_assignable(i32_ty, bare_signed));
    assert!(types.is_assignable(u32_ty, bare_unsigned));
    assert!(!types.is_assignable(bare_signed, bare_unsigned));
    assert!(!types.is_assignable(bare_unsigned, bare_signed));
    assert!(types.is_assignable(bare_signed, value));
    assert!(types.is_assignable(bare_unsigned, value));
}

#[test]
fn snapshot_remaps_type_and_index_parameter_symbols_in_place() {
    let mut types = TypeTable::new();
    let type_param = types.intern(Type::Param(radix_lexer::Symbol(10)));
    let index_param = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(10)));

    let mut snapshot = types.snapshot();
    snapshot.remap_param_symbols(|symbol| {
        if symbol == radix_lexer::Symbol(10) {
            radix_lexer::Symbol(12)
        } else {
            symbol
        }
    });
    let remapped = TypeTable::from_snapshot(snapshot).expect("remapped snapshot is valid");

    assert_eq!(
        remapped.get(type_param),
        &Type::Param(radix_lexer::Symbol(12))
    );
    assert_eq!(
        remapped.get_index(index_param),
        &IndexExpr::Param(radix_lexer::Symbol(12))
    );
}

#[test]
fn tensor_edge_policy_markers_keep_compiler_identity_and_are_non_value_types() {
    let mut types = TypeTable::new();
    let clamp = types.tensor_edge_policy(BuiltinTensorEdgePolicy::Clamp);
    let reflect = types.tensor_edge_policy(BuiltinTensorEdgePolicy::Reflect);
    let wrap = types.tensor_edge_policy(BuiltinTensorEdgePolicy::Wrap);
    assert_eq!(
        types.tensor_edge_policy_kind(clamp),
        Some(BuiltinTensorEdgePolicy::Clamp)
    );
    assert_eq!(
        types.tensor_edge_policy_kind(reflect),
        Some(BuiltinTensorEdgePolicy::Reflect)
    );
    assert_eq!(
        types.tensor_edge_policy_kind(wrap),
        Some(BuiltinTensorEdgePolicy::Wrap)
    );

    let user_type = types.intern(Type::Struct(crate::DefId(9001)));
    assert_eq!(types.tensor_edge_policy_kind(user_type), None);
    assert!(!types.contains_tensor_edge_policy(user_type));

    let stored_marker = types.array(clamp);
    assert!(types.contains_tensor_edge_policy(clamp));
    assert!(types.contains_tensor_edge_policy(stored_marker));
    assert!(!types.contains_tensor_edge_policy(types.primitive(Primitive::Int)));
}

/// One unconstrained, default-free `typus` descriptor for `FuncSig` tests.
fn type_param(symbol: radix_lexer::Symbol) -> GenericParamDescriptor {
    GenericParamDescriptor {
        domain: None,
        name: symbol,
        sort: GenericParamSort::Type,
        constraint: TypeParamConstraint::Any,
        default: None,
    }
}

#[test]
fn policy_domain_membership_and_subset_are_order_independent() {
    use crate::PolicyDomain;
    use radix_lexer::Symbol;

    let narrow = PolicyDomain::listed(vec![Symbol(1)]);
    let wide = PolicyDomain::listed(vec![Symbol(2), Symbol(1)]);
    let disjoint = PolicyDomain::listed(vec![Symbol(3)]);
    let empty = PolicyDomain::listed(vec![]);
    assert!(wide.contains(Symbol(1)));
    assert!(!wide.contains(Symbol(3)));
    assert!(narrow.is_subset_of(&wide));
    assert!(!wide.is_subset_of(&narrow));
    assert!(!disjoint.is_subset_of(&wide));
    assert!(empty.is_subset_of(&wide));
    assert!(!wide.is_subset_of(&empty));
}

#[test]
fn generic_policy_forwarding_substitutes_only_matching_parameters() {
    use crate::GenericPolicyArg::{Param, Policy};
    use radix_lexer::Symbol;

    let outer = Symbol(1);
    let inner = Symbol(2);
    let sum = Symbol(3);
    let forwarded = Param(inner).substitute(inner, Param(outer));
    assert_eq!(forwarded.substitute(outer, Policy(sum)), Policy(sum));
    assert_eq!(Param(inner).substitute(outer, Policy(sum)), Param(inner));
    assert_eq!(Policy(outer).substitute(outer, Policy(sum)), Policy(outer));
    let encoded = serde_json::to_string(&forwarded).unwrap();
    assert_eq!(
        serde_json::from_str::<crate::GenericPolicyArg>(&encoded).unwrap(),
        forwarded
    );
}

#[test]
fn generic_policy_bindings_substitute_simultaneously() {
    use crate::GenericPolicyArg::{Param, Policy};
    use radix_lexer::Symbol;

    let a = Symbol(1);
    let b = Symbol(2);
    let sum = Symbol(3);
    let bindings = [(a, Param(b)), (b, Policy(sum))];
    assert_eq!(Param(a).substitute_bindings(&bindings), Param(b));
    assert_eq!(Param(b).substitute_bindings(&bindings), Policy(sum));
    assert_eq!(Policy(a).substitute_bindings(&bindings), Policy(a));
    assert_eq!(Param(sum).substitute_bindings(&bindings), Param(sum));
    assert_eq!(Param(a).substitute_bindings(&[]), Param(a));
    assert_eq!(
        Param(a).substitute_bindings(&[(a, Param(b)), (a, Policy(sum))]),
        Param(b)
    );
    // A `via _` inference hole passes through substitution untouched: it has
    // no parameter identity to rewrite and never takes a bound witness.
    let hole = crate::GenericPolicyArg::Infer(crate::policy_inference::PolicyVar::from_index(0));
    assert_eq!(hole.substitute_bindings(&bindings), hole);
    assert_eq!(hole.substitute(a, Param(b)), hole);
    let encoded = serde_json::to_string(&hole).unwrap();
    assert_eq!(
        serde_json::from_str::<crate::GenericPolicyArg>(&encoded).unwrap(),
        hole
    );
}

#[test]
fn generic_applied_arg_preserves_index_kind() {
    let mut types = TypeTable::new();
    let base = types.intern(Type::Param(radix_lexer::Symbol(1)));
    let size = types.intern_index(IndexExpr::Literal(3));
    let applied = types.intern(Type::Applied(base, vec![AppliedArg::Size(size)]));
    assert!(matches!(
        types.get(applied),
        Type::Applied(_, args) if matches!(args.as_slice(), [AppliedArg::Size(found)] if *found == size)
    ));
}

#[test]
fn access_marker_facts_intern_as_ref_wrappers() {
    let mut types = TypeTable::new();
    let list = types.array(types.primitive(Primitive::Int));
    let own = types.access_marker(AccessMarker::Own, list);
    let copy = types.access_marker(AccessMarker::Copy, list);
    let shared = types.access_marker(AccessMarker::Ref, list);
    let exclusive = types.access_marker(AccessMarker::Mut, list);

    assert!(matches!(
        types.get(own),
        Type::Ref(SemanticMutability::Own, inner) if *inner == list
    ));
    assert!(matches!(
        types.get(copy),
        Type::Ref(SemanticMutability::Copy, inner) if *inner == list
    ));
    assert!(matches!(
        types.get(shared),
        Type::Ref(SemanticMutability::Immutable, inner) if *inner == list
    ));
    assert!(matches!(
        types.get(exclusive),
        Type::Ref(SemanticMutability::Mutable, inner) if *inner == list
    ));
    assert!(!types.equals(own, copy));
    assert!(!types.equals(own, shared));
    assert!(types.is_ref_view(shared));
    assert!(!types.is_ref_view(own));
    assert!(types.is_mut_view(exclusive));
    assert!(!types.is_mut_view(shared));
    assert!(!types.is_mut_view(own));
    assert!(types.is_mut_or_own_view(exclusive));
    assert!(types.is_mut_or_own_view(own));
    assert!(!types.is_mut_or_own_view(shared));
    assert!(types.is_own_view(own));
    assert!(!types.is_own_view(copy));
    assert!(!types.is_own_view(shared));
    assert!(types.is_copy_view(copy));
    assert!(!types.is_copy_view(own));
    assert!(!types.is_copy_view(shared));
    assert!(types.is_exclusive_value(own));
    assert!(types.is_exclusive_value(copy));
    assert!(!types.is_exclusive_value(shared));
    assert!(!types.is_exclusive_value(exclusive));
    let (marker, payload) = types.peel_access_marker(shared);
    assert_eq!(marker, Some(AccessMarker::Ref));
    assert_eq!(payload, list);
}

#[test]
fn scalar_carriers_reject_access_markers() {
    let mut types = TypeTable::new();
    let scalar_primitives = [
        Primitive::Int,
        Primitive::Float,
        Primitive::Bool,
        Primitive::None,
        Primitive::Void,
        Primitive::Never,
        Primitive::Instant,
    ];
    for primitive in scalar_primitives {
        assert!(
            types.is_scalar_for_access_marker(types.primitive(primitive)),
            "{primitive:?} is scalar"
        );
    }
    for primitive in [Primitive::String, Primitive::Ascii, Primitive::Bytes] {
        assert!(
            !types.is_scalar_for_access_marker(types.primitive(primitive)),
            "{primitive:?} is not scalar for marker checks"
        );
    }

    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let b8 = types.bits(BitsWidth::B8);
    let modular = types.intern(Type::ModularWord(NumericWidth::U32));
    let saturating = types.intern(Type::SaturatingWord(NumericWidth::U32));
    let ranged = types.ranged_int(IntPolicy::Trapping, NumericWidth::I8, -4, 4);
    let policy_float = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let sized_instans = types.sized_instans(InstansPrecision::Millis);
    let rational = types.rational();
    let alias_i32 = types.intern(Type::Alias(DefId(77), i32));
    for scalar in [
        i32,
        f32,
        b8,
        modular,
        saturating,
        ranged,
        policy_float,
        sized_instans,
        rational,
        alias_i32,
    ] {
        assert!(types.is_scalar_for_access_marker(scalar), "{scalar:?}");
    }
    let array = types.array(i32);
    let inference_hole = types.intern(Type::Infer(InferVar(0)));
    assert!(!types.is_scalar_for_access_marker(array));
    assert!(!types.is_scalar_for_access_marker(inference_hole));
}

#[test]
fn allows_assigning_concrete_type_to_unknown() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let ignotum = types.primitive(Primitive::Unknown);

    assert!(types.is_assignable(text, ignotum));
}

// F2 regression: Option<iuncta> must be assignable to ignotum.
// Before the fix the Option→Tuple rejection (line ~633) fired before the
// ignotum catch-all, so Option<iuncta<...>> → ignotum was rejected.
#[test]
fn option_tuple_assignable_to_unknown() {
    let mut types = TypeTable::new();
    let f32 = types.primitive(Primitive::Float);
    let pair = types.tuple(vec![f32, f32]);
    let option_pair = types.option(pair);
    let ignotum = types.primitive(Primitive::Unknown);

    assert!(types.is_assignable(option_pair, ignotum));
    // Sanity: Option→Tuple unwrap is still rejected for concrete destinations.
    assert!(!types.is_assignable(option_pair, f32));
}

#[test]
fn rejects_assigning_unknown_to_concrete_type() {
    let types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let text = types.primitive(Primitive::String);

    assert!(!types.is_assignable(ignotum, text));
}

#[test]
fn still_assigns_same_type_id() {
    let types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);

    assert!(types.is_assignable(ignotum, ignotum));
}

#[test]
fn find_array_returns_the_interned_structural_entry() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let array = types.array(number);
    let count = types.type_count();

    assert_eq!(types.find_array(number), Some(array));
    assert_eq!(types.ensure_array(number), array);
    assert_eq!(types.type_count(), count);
}

#[test]
fn union_equality_ignores_member_order() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);

    let first = types.intern(Type::Union(vec![text, number]));
    let second = types.intern(Type::Union(vec![number, text]));

    assert!(types.equals(first, second));
}

#[test]
fn union_equality_falls_back_when_nested_numeric_keys_differ() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let numerus_i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let text = types.primitive(Primitive::String);
    let lista_numerus = types.array(number);
    let lista_numerus_i64 = types.array(numerus_i64);

    let first = types.intern(Type::Union(vec![lista_numerus_i64, text]));
    let second = types.intern(Type::Union(vec![lista_numerus, text]));

    assert!(types.equals(first, second));
}

#[test]
fn union_equality_matches_semantic_duplicates_by_sort_key_run() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let numerus_i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let text = types.primitive(Primitive::String);
    let alias = types.intern(Type::Alias(DefId(0), number));

    let first = types.intern(Type::Union(vec![alias, text, numerus_i64, text]));
    let second = types.intern(Type::Union(vec![text, number, text, number]));
    assert!(types.equals(first, second));

    let different_multiplicity = types.intern(Type::Union(vec![number, text, text, text]));
    assert!(!types.equals(first, different_multiplicity));
}

#[test]
fn union_equality_still_matches_each_member_once() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);

    let duplicate_text = types.intern(Type::Union(vec![text, text]));
    let mixed = types.intern(Type::Union(vec![text, number]));

    assert!(!types.equals(duplicate_text, mixed));
}

#[test]
fn union_member_sort_key_peels_deep_acyclic_alias_chains() {
    // REV-3 (AUD-REV residual da1969ca): `union_member_sort_key` capped its
    // alias peel at 32 hops while `equals`/`type_equal` peel unboundedly, so
    // a >32-hop acyclic chain made `equals(a, b)` true but `key(a) != key(b)`.
    // The key now terminates by cycle detection (visited set) and peels
    // acyclic chains unboundedly — `equals(a, b) ⇒ key(a) == key(b)` is
    // structural for all acyclic inputs. Pin it with a 40-hop chain.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);

    // a0 -> integer, a1 -> a0, ..., a39 -> a38 (40 alias hops, no cycle).
    let mut chain = Vec::with_capacity(40);
    let mut inner = number;
    for i in 0..40 {
        inner = types.intern(Type::Alias(DefId(i), inner));
        chain.push(inner);
    }

    // equals peels the whole chain; the key must too, at every depth.
    for alias in &chain {
        assert!(types.equals(*alias, number));
        assert_eq!(
            types.union_member_sort_key(*alias),
            types.union_member_sort_key(number),
            "equals-true members must share a sort key at any alias depth"
        );
    }
    let deepest = *chain.last().expect("chain has 40 aliases");

    // Lowering sequence (resolve.rs / hir/lower: sort by key, then
    // dedup_by(equals)). A member sorting between the equals-true pair lets
    // the redundant alias survive a fixed-hop peel; a structural key cannot
    // leave it non-adjacent.
    let mut members = vec![deepest, text, number];
    members.sort_by_key(|id| (types.union_member_sort_key(*id).0, id.0));
    members.dedup_by(|a, b| types.equals(*a, *b));
    assert_eq!(
        members.len(),
        2,
        "redundant alias member must be deduplicated"
    );
    assert!(!members.contains(&deepest));

    // Union canonical equality: both spellings compare equal after dedup.
    let spelled_deep = types.intern(Type::Union(members.clone()));
    let spelled_plain = types.intern(Type::Union(vec![number, text]));
    assert!(types.equals(spelled_deep, spelled_plain));
}

#[test]
fn type_table_snapshot_round_trips_compound_types_and_indices() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let len = types.intern_index(IndexExpr::Literal(3));
    let tensor = types.tensor_with_shape(number, len);
    let record = types.record([
        (radix_lexer::Symbol(7), text),
        (radix_lexer::Symbol(8), tensor),
    ]);

    let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot should restore");

    assert_eq!(restored.type_count(), types.type_count());
    assert!(restored.equals(record, record));
    assert_eq!(restored.get_index(len), &IndexExpr::Literal(3));
}

#[test]
fn primitive_from_name_maps_builtin_aliases() {
    assert_eq!(Primitive::from_name("ascii"), Some(Primitive::Ascii));
    assert_eq!(Primitive::from_name("textus"), Some(Primitive::String));
    assert_eq!(Primitive::from_name("regex"), Some(Primitive::Regex));
    assert_eq!(Primitive::from_name("json"), Some(Primitive::Json));
    assert_eq!(Primitive::from_name("objectum"), Some(Primitive::Unknown));
    assert_eq!(Primitive::from_name("quidlibet"), Some(Primitive::Unknown));
    assert_eq!(Primitive::from_name("valor"), Some(Primitive::Value));
    assert_eq!(Primitive::from_name("instans"), Some(Primitive::Instant));
    assert_eq!(Primitive::from_name("incognitus"), None);
}

/// RD-3: `Primitive::Match` is internal only: no source spelling resolves to
/// it and no type-surface row names it, yet the table seeds the primitive.
#[test]
fn match_primitive_has_no_source_spelling() {
    assert_eq!(Primitive::from_name("match"), None);
    assert!(
        primitive_type_specs()
            .iter()
            .all(|spec| spec.primitive != Primitive::Match)
    );
    let types = TypeTable::new();
    let id = types.primitive(Primitive::Match);
    assert_eq!(types.get(id), &Type::Primitive(Primitive::Match));
}

#[test]
fn primitive_type_surface_tracks_canonical_rows_and_aliases() {
    let canonical = primitive_type_specs()
        .iter()
        .filter(|spec| spec.canonical)
        .map(|spec| spec.text)
        .collect::<Vec<_>>();

    assert!(canonical.contains(&"textus"));
    assert!(canonical.contains(&"numerus"));
    assert!(canonical.contains(&"json"));
    assert!(canonical.contains(&"instans"));

    let objectum = lookup_primitive_type_spec("objectum").expect("objectum alias row");
    let quidlibet = lookup_primitive_type_spec("quidlibet").expect("quidlibet alias row");

    assert!(!objectum.canonical);
    assert!(!quidlibet.canonical);
    assert_eq!(objectum.primitive, Primitive::Unknown);
    assert_eq!(quidlibet.primitive, Primitive::Unknown);
    assert_eq!(
        Primitive::from_name("objectum"),
        Primitive::from_name("ignotum")
    );
}

#[test]
fn instant_precision_types_are_distinct_from_bare_instant() {
    let mut types = TypeTable::new();
    let bare = types.primitive(Primitive::Instant);
    let millis = types.sized_instans(InstansPrecision::Millis);
    assert!(!types.equals(bare, millis));
}

#[test]
fn instant_coarse_to_fine_widening_assignable() {
    let mut types = TypeTable::new();
    let bare = types.primitive(Primitive::Instant);
    let millis = types.sized_instans(InstansPrecision::Millis);
    let micros = types.sized_instans(InstansPrecision::Micros);
    let nanos = types.sized_instans(InstansPrecision::Nanos);

    // Coarse → fine: assignable.
    assert!(types.is_assignable(bare, millis));
    assert!(types.is_assignable(bare, micros));
    assert!(types.is_assignable(bare, nanos));
    assert!(types.is_assignable(millis, micros));
    assert!(types.is_assignable(millis, nanos));
    assert!(types.is_assignable(micros, nanos));
}

#[test]
fn instant_fine_to_coarse_not_assignable() {
    let mut types = TypeTable::new();
    let bare = types.primitive(Primitive::Instant);
    let millis = types.sized_instans(InstansPrecision::Millis);
    let micros = types.sized_instans(InstansPrecision::Micros);
    let nanos = types.sized_instans(InstansPrecision::Nanos);

    // Fine → coarse: not assignable.
    assert!(!types.is_assignable(nanos, micros));
    assert!(!types.is_assignable(nanos, millis));
    assert!(!types.is_assignable(nanos, bare));
    assert!(!types.is_assignable(micros, millis));
    assert!(!types.is_assignable(micros, bare));
    assert!(!types.is_assignable(millis, bare));

    // Same precision is still assignable.
    assert!(types.is_assignable(millis, millis));
    assert!(types.is_assignable(bare, bare));
}

#[test]
fn collection_kind_lowers_collection_types() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);

    let list = CollectionKind::List.lower(&mut types, &[text]);
    let tabula = CollectionKind::Map.lower(&mut types, &[text, number]);
    let copia = CollectionKind::Set.lower(&mut types, &[text]);

    assert!(matches!(types.get(list), Type::Array(inner) if *inner == text));
    assert!(matches!(types.get(tabula), Type::Map(key, value) if *key == text && *value == number));
    assert!(matches!(types.get(copia), Type::Set(inner) if *inner == text));
}

#[test]
fn collection_kind_lowers_queue_and_stack_types() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let capacity = types.intern_index(IndexExpr::Literal(4));

    let queue = CollectionKind::Queue.lower(&mut types, &[number]);
    let stack = CollectionKind::Stack.lower(&mut types, &[text]);
    let bounded_queue = types.bounded_queue(number, capacity);
    let bounded_stack = types.bounded_stack(text, capacity);

    assert!(matches!(types.get(queue), Type::Queue(inner) if *inner == number));
    assert!(matches!(types.get(stack), Type::Stack(inner) if *inner == text));
    assert!(matches!(
        types.get(bounded_queue),
        Type::BoundedQueue { element, capacity: found }
            if *element == number && *found == capacity
    ));
    assert!(matches!(
        types.get(bounded_stack),
        Type::BoundedStack { element, capacity: found }
            if *element == text && *found == capacity
    ));
    assert!(!types.equals(queue, bounded_queue));
    assert!(!types.equals(stack, bounded_stack));
}

#[test]
fn collection_kind_lowers_promise_and_cursor() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);

    let promissum = CollectionKind::Promise.lower(&mut types, &[number]);
    let cursor = CollectionKind::Cursor.lower(&mut types, &[text]);

    assert!(matches!(types.get(promissum), Type::Promise(inner) if *inner == number));
    assert!(matches!(types.get(cursor), Type::Cursor(inner) if *inner == text));
}

#[test]
fn collection_kind_from_name_includes_host_route_collections() {
    assert_eq!(
        CollectionKind::from_name("fiet"),
        Some(CollectionKind::Promise)
    );
    assert_eq!(
        CollectionKind::from_name("fiunt"),
        Some(CollectionKind::Cursor)
    );
    assert_eq!(
        CollectionKind::from_name("queue"),
        Some(CollectionKind::Queue)
    );
    assert_eq!(
        CollectionKind::from_name("stack"),
        Some(CollectionKind::Stack)
    );
    assert_eq!(CollectionKind::from_name("tensor"), None);
    assert_eq!(CollectionKind::from_name("sparsa"), None);
}

#[test]
fn collection_type_surface_tracks_canonical_rows() {
    for (kind, name) in [
        (CollectionKind::Promise, "fiet"),
        (CollectionKind::Cursor, "fiunt"),
    ] {
        assert_eq!(kind.canonical_name(), name);
        assert_eq!(CollectionKind::from_name(name), Some(kind));
    }
    for retired in ["promissum", "cursor", "promise", "iterator", "cursor_t"] {
        assert_eq!(CollectionKind::from_name(retired), None);
        assert!(lookup_collection_type_spec(retired).is_none());
    }
    let rows = collection_type_specs()
        .iter()
        .map(|spec| (spec.text, spec.kind, spec.canonical))
        .collect::<Vec<_>>();

    assert!(rows.contains(&("lista", CollectionKind::List, true)));
    assert!(rows.contains(&("tabula", CollectionKind::Map, true)));
    assert!(rows.contains(&("fiet", CollectionKind::Promise, true)));
    assert!(rows.contains(&("queue", CollectionKind::Queue, true)));
    assert!(rows.contains(&("stack", CollectionKind::Stack, true)));
    assert_eq!(
        lookup_collection_type_spec("fiunt").map(|spec| spec.kind),
        Some(CollectionKind::Cursor)
    );
    assert_eq!(lookup_collection_type_spec("tensor"), None);
}

#[test]
fn tensor_family_registry_is_closed_and_disjoint_from_collections() {
    // The tensor family is a parallel kind (D3), not a CollectionKind growth:
    // its six canonical rows resolve through their own registry, while
    // CollectionKind::from_name stays None for the family spellings.
    let rows = tensor_family_type_specs()
        .iter()
        .map(|spec| (spec.text, spec.kind, spec.canonical))
        .collect::<Vec<_>>();
    let expected = [
        ("tensor", TensorFamilyKind::Tensor),
        ("vector", TensorFamilyKind::Vector),
        ("matrix", TensorFamilyKind::Matrix),
        ("sparsa", TensorFamilyKind::Sparse),
        ("atomic", TensorFamilyKind::Atomic),
        ("intervallum", TensorFamilyKind::Range),
    ];
    assert_eq!(
        rows.len(),
        expected.len(),
        "registry must stay a closed set"
    );
    for (text, kind) in expected {
        assert!(
            rows.contains(&(text, kind, true)),
            "missing canonical row {text}"
        );
        assert_eq!(
            lookup_tensor_family_type_spec(text).map(|spec| spec.kind),
            Some(kind)
        );
        assert_eq!(CollectionKind::from_name(text), None);
    }
}

#[test]
fn sparse_with_shape_and_format_roundtrip() {
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3]));
    let sparsa_id = types.sparsa_with_shape(elem, shape);
    assert!(matches!(types.get(sparsa_id), Type::Sparse(e, s) if *e == elem && *s == shape));
}

#[test]
fn matrix_with_shape_is_distinct_from_tensor() {
    let mut types = TypeTable::new();
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3]));
    let matrix_a = types.matrix_with_shape(elem, shape);
    let matrix_b = types.matrix_with_shape(elem, shape);
    let tensor = types.tensor_with_shape(elem, shape);

    assert!(matches!(types.get(matrix_a), Type::Matrix(e, s) if *e == elem && *s == shape));
    assert!(
        types.equals(matrix_a, matrix_b),
        "same element and shape must be equal"
    );
    assert!(
        !types.equals(matrix_a, tensor),
        "matrix must not equal tensor"
    );
    assert!(
        !types.is_assignable(matrix_a, tensor),
        "matrix must not assign to tensor implicitly"
    );
    assert!(
        !types.is_assignable(tensor, matrix_a),
        "tensor must not assign to matrix implicitly"
    );
}

#[test]
fn atomic_is_distinct_from_its_element_type() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u32 = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let atomic_i32_a = types.atomic(i32);
    let atomic_i32_b = types.atomic(i32);
    let atomic_u32 = types.atomic(u32);

    assert!(matches!(types.get(atomic_i32_a), Type::Atomic(elem) if *elem == i32));
    assert!(types.equals(atomic_i32_a, atomic_i32_b));
    assert!(!types.equals(atomic_i32_a, atomic_u32));
    assert!(!types.equals(atomic_i32_a, i32));
    assert!(!types.is_assignable(i32, atomic_i32_a));
    assert!(!types.is_assignable(atomic_i32_a, i32));
}

#[test]
fn sized_numeric_widening_assignable_in_type_table() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    assert!(types.is_assignable(i32, i64));
    assert!(!types.is_assignable(i64, i32));
}

#[test]
fn nullable_inner_option_returns_inner() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);

    let opt_numerus = types.option(number);
    assert_eq!(types.nullable_inner(opt_numerus), Some(number));
}

#[test]
fn nullable_inner_union_with_null_returns_inner() {
    let mut types = TypeTable::new();
    let nihil = types.primitive(Primitive::None);
    let text = types.primitive(Primitive::String);

    let union_nullable = types.intern(Type::Union(vec![text, nihil]));
    assert_eq!(types.nullable_inner(union_nullable), Some(text));
}

#[test]
fn nullable_inner_union_without_null_returns_none() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);

    let union_plain = types.intern(Type::Union(vec![text, number]));
    assert_eq!(types.nullable_inner(union_plain), None);
}

#[test]
fn nullable_inner_union_multi_arm_with_null_returns_none() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let nihil = types.primitive(Primitive::None);
    let text = types.primitive(Primitive::String);

    let union_multi = types.intern(Type::Union(vec![text, number, nihil]));
    assert_eq!(types.nullable_inner(union_multi), None);
}

#[test]
fn nullable_inner_alias_traverses_to_underlying() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);

    let opt_numerus = types.option(number);
    let alias = types.intern(Type::Alias(DefId(0), opt_numerus));
    assert_eq!(types.nullable_inner(alias), Some(number));
}

#[test]
fn nullable_inner_alias_chain_to_option() {
    // Multi-hop Alias peel still reaches Option payload (acyclic path).
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let opt = types.option(number);
    let mid = types.intern(Type::Alias(DefId(1), opt));
    let outer = types.intern(Type::Alias(DefId(2), mid));
    assert_eq!(types.nullable_inner(outer), Some(number));
}

#[test]
fn nullable_inner_self_cyclic_alias_returns_none() {
    // PRP-059 residual: self-referential Alias must fail closed (no stack overflow).
    let mut types = TypeTable::new();
    let next = u32::try_from(types.type_count()).expect("type table fits u32");
    let cyclic = types.intern(Type::Alias(DefId(0), TypeId(next)));
    assert_eq!(types.nullable_inner(cyclic), None);
}

#[test]
fn nullable_inner_mutual_cyclic_aliases_returns_none() {
    // Two-node Alias cycle A → B → A.
    let mut types = TypeTable::new();
    let n = u32::try_from(types.type_count()).expect("type table fits u32");
    let a = types.intern(Type::Alias(DefId(1), TypeId(n + 1)));
    let b = types.intern(Type::Alias(DefId(2), TypeId(n)));
    assert_eq!(a, TypeId(n));
    assert_eq!(b, TypeId(n + 1));
    assert_eq!(types.nullable_inner(a), None);
    assert_eq!(types.nullable_inner(b), None);
}

#[test]
fn nullable_inner_non_nullable_primitive_returns_none() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);

    assert_eq!(types.nullable_inner(number), None);
}

#[test]
fn nullable_inner_null_is_not_a_nullable_carrier() {
    // `nihil` is the null marker itself, not `Option<T>` / `T ∪ nihil`.
    // Payload extraction returns None (doc contract; not "unwrap to self").
    let types = TypeTable::new();
    let nihil = types.primitive(Primitive::None);

    assert_eq!(types.nullable_inner(nihil), None);
}

#[test]
fn bytes_carrier_does_not_unify_with_list_u8() {
    // The internal byte-buffer carrier has no source spelling. A byte list is
    // `lista<b8>`, and it crosses to a numeric list only through explicit `↦`.
    let mut types = TypeTable::new();
    let bytes = types.primitive(Primitive::Bytes);
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let lista_u8 = types.array(u8);

    assert!(!types.is_assignable(bytes, lista_u8));
    assert!(!types.is_assignable(lista_u8, bytes));
    assert!(!types.equals(bytes, lista_u8));
    assert!(!types.equals(lista_u8, bytes));
    assert_eq!(
        types.find_equal(&Type::Array(u8)),
        Some(lista_u8),
        "a lista probe resolves to the interned lista"
    );
}

/// Exact-length scalar-text widening: `ascii[1]` widens to `ascii` and `textus`;
/// `textus[1]` widens to `textus`; multi-char `ascii[N]` widens only to `ascii`.
#[test]
fn character_widening_chain() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let ascii = types.primitive(Primitive::Ascii);
    let one = types.intern_index(IndexExpr::Literal(1));
    let two = types.intern_index(IndexExpr::Literal(2));
    let ascii_one = types.bounded_ascii(one);
    let ascii_two = types.bounded_ascii(two);
    let text_one = types.bounded_textus(one);

    assert!(types.is_assignable(ascii_one, ascii));
    assert!(types.is_assignable(ascii_one, text));
    assert!(types.is_assignable(text_one, text));
    assert!(!types.is_assignable(text, text_one));
    assert!(!types.is_assignable(ascii_one, text_one));
    assert!(!types.is_assignable(text_one, ascii_one));
    assert!(!types.is_assignable(ascii, ascii_one));
    assert!(!types.is_assignable(ascii_two, ascii_one));
    assert!(!types.equals(text_one, ascii_one));
}

#[test]
fn bytes_does_not_unify_with_non_u8_list() {
    // WHY: bytes is specifically `lista<numerus<u8>>`, not any list. Other
    // element widths and other element types must not silently cross over.
    let mut types = TypeTable::new();
    let bytes = types.primitive(Primitive::Bytes);
    let u16 = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let lista_u16 = types.array(u16);
    let number = types.primitive(Primitive::Int);
    let lista_numerus = types.array(number);
    let text = types.primitive(Primitive::String);
    let lista_textus = types.array(text);

    assert!(!types.is_assignable(bytes, lista_u16));
    assert!(!types.is_assignable(lista_u16, bytes));
    assert!(!types.is_assignable(bytes, lista_numerus));
    assert!(!types.is_assignable(bytes, lista_textus));
}

#[test]
fn find_sized_numeric_returns_existing_intern() {
    // WHY: codegen holds `&TypeTable` (immutable) and must look up sized
    // numeric ids without interning. bytes method routing depends on this.
    let mut types = TypeTable::new();
    assert!(
        types
            .find_sized_numeric(Primitive::Int, NumericWidth::U8)
            .is_none()
    );
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    assert_eq!(
        types.find_sized_numeric(Primitive::Int, NumericWidth::U8),
        Some(u8)
    );
    assert!(
        types
            .find_sized_numeric(Primitive::Int, NumericWidth::U16)
            .is_none()
    );
}

#[test]
fn sparse_equals_compares_element_and_shape() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let lit2 = types.intern_index(IndexExpr::Literal(2));
    let lit3 = types.intern_index(IndexExpr::Literal(3));
    let shape_2x3 = types.intern_index(IndexExpr::Tuple(vec![lit2, lit3]));
    let shape_3x2 = types.intern_index(IndexExpr::Tuple(vec![lit3, lit2]));

    let s1 = types.sparsa_with_shape(f32, shape_2x3);
    let s2 = types.sparsa_with_shape(f32, shape_2x3);
    let s3 = types.sparsa_with_shape(f64, shape_2x3);
    let s4 = types.sparsa_with_shape(f32, shape_3x2);
    let rank0 = types.rank0_shape();
    let tensor_f32 = types.tensor_with_shape(f32, rank0);

    assert!(types.equals(s1, s2), "same element and shape must be equal");
    assert!(!types.equals(s1, s3), "different element must not be equal");
    assert!(!types.equals(s1, s4), "different shape must not be equal");
    assert!(!types.equals(s1, tensor_f32), "sparsa != tensor");
}

// --- PRP-017 / PRP-061 regression: intern hash-cons canonicalization ---

#[test]
fn intern_canonicalizes_compound_types() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);

    let first = types.intern(Type::Array(number));
    let second = types.intern(Type::Array(number));
    assert_eq!(
        first, second,
        "structurally equal compound types must canonicalize to one TypeId"
    );

    let opt1 = types.option(number);
    let opt2 = types.option(number);
    assert_eq!(opt1, opt2, "Option canonicalizes");

    let set1 = types.set(number);
    let set2 = types.set(number);
    assert_eq!(set1, set2, "Set canonicalizes");

    let map1 = types.map(number, number);
    let map2 = types.map(number, number);
    assert_eq!(map1, map2, "Map canonicalizes");
}

#[test]
fn intern_hash_cons_union_order_insensitive() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);

    let before = types.type_count();
    let first = types.intern(Type::Union(vec![text, number]));
    let second = types.intern(Type::Union(vec![number, text]));
    assert_eq!(
        first, second,
        "union member order must not allocate a second TypeId under hash-cons"
    );
    assert_eq!(
        types.type_count(),
        before + 1,
        "only one union entry is interned"
    );
    assert!(types.equals(first, second));
}

#[test]
fn equals_is_stable_under_repeated_comparison() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let a = types.array(text);
    let b = types.array(text);
    let c = types.array(number);

    assert!(types.equals(a, b));
    assert!(types.equals(a, b), "memoized equals must remain true");
    assert!(!types.equals(a, c));
    assert!(!types.equals(a, c), "memoized equals must remain false");
}

#[test]
fn assignable_memo_keeps_directional_answers_stable() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let nihil = types.primitive(Primitive::None);
    let ignotum = types.primitive(Primitive::Unknown);
    let option_numerus = types.option(number);

    // Repeated same-direction queries agree (memo hit must not flip answers).
    assert!(types.is_assignable(nihil, option_numerus));
    assert!(
        types.is_assignable(nihil, option_numerus),
        "memoized assignable must remain true"
    );

    // Directional: `option<T>` does NOT flow into `nihil` even though the
    // reverse (`nihil` → `option<T>`) is accepted. A min/max-ordered memo key
    // (the `equals` shape) would conflate the reversed pair and return the
    // cached wrong answer, so `is_assignable` keys the memo by (from, to) order.
    assert!(!types.is_assignable(option_numerus, nihil));
    assert!(
        !types.is_assignable(option_numerus, nihil),
        "memoized assignable must remain false"
    );

    // One-way `ignotum` sink: concrete flows in, unknown does not flow out.
    assert!(types.is_assignable(number, ignotum));
    assert!(!types.is_assignable(ignotum, number));
    assert!(
        !types.is_assignable(ignotum, number),
        "directional memo key must not conflate (ignotum, signatus) with (signatus, ignotum)"
    );
}

// --- REV-1: assignable memo must not survive a snapshot/restore boundary ---
//
// The memo is runtime-only state: `TypeTableSnapshot` serializes the type and
// index arenas but never the memos, so `from_snapshot` rebuilds
// `assignable_memo` empty (types.rs). A restored table must recompute every
// query against its own arena rather than serving an entry cached during the
// source table's lifetime.

#[test]
fn assignable_memo_is_rebuilt_fresh_by_snapshot_restore() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let nihil = types.primitive(Primitive::None);
    let ignotum = types.primitive(Primitive::Unknown);
    let option_numerus = types.option(number);

    // Populate the memo with directional answers.
    assert!(types.is_assignable(nihil, option_numerus));
    assert!(!types.is_assignable(option_numerus, nihil));
    assert!(
        !types.assignable_memo.borrow().is_empty(),
        "directional queries must populate the memo"
    );

    // Snapshot/restore rebuilds the table from the serialized arenas only.
    // The memo must come back empty so a re-query recomputes against the
    // restored arena (CTM E.2: "caches rebuilt").
    let mut restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot should restore");
    assert!(
        restored.assignable_memo.borrow().is_empty(),
        "restore must rebuild assignable_memo fresh"
    );

    // Re-query recomputes and agrees with the pre-restore answers.
    assert!(restored.is_assignable(nihil, option_numerus));
    assert!(!restored.is_assignable(option_numerus, nihil));

    // Append-only arena: interning more types after restore must not flip any
    // answer computed against the restored arena.
    let _extra = restored.array(ignotum);
    assert!(restored.is_assignable(nihil, option_numerus));
    assert!(!restored.is_assignable(option_numerus, nihil));
}

// --- PRP-017 F2 regression: find_equal uses equals, not raw TypeId == ---

#[test]
fn find_equal_uses_semantic_equality() {
    let mut types = TypeTable::new();
    // `Primitive::Numerus` and `SizedNumeric(Numerus, I64)` are semantically equal
    // (equals returns true) but representationally distinct (derived PartialEq false).
    let number = types.primitive(Primitive::Int);
    let numerus_i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    assert!(types.equals(number, numerus_i64));

    // Intern Array(`numerus`).
    let array_numerus = types.array(number);

    // find_equal for Array(numerus_i64) must find the existing Array(`numerus`)
    // because equals(`numerus`, numerus_i64) is true. A raw TypeId == comparison
    // would miss this because `numerus` != numerus_i64 as TypeId values.
    let found = types.find_equal(&Type::Array(numerus_i64));
    assert_eq!(
        found,
        Some(array_numerus),
        "find_equal must delegate to equals for child TypeId comparison"
    );
}

// --- BO-C-1 regression: find_equal memoization (positive-only cache) ---

#[test]
fn find_equal_memo_hit_returns_stable_id() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let array_textus = types.array(text);

    let first = types.find_equal(&Type::Array(text));
    let second = types.find_equal(&Type::Array(text));
    assert_eq!(first, Some(array_textus));
    assert_eq!(
        second, first,
        "repeated find_equal for the same candidate must return the same TypeId"
    );
}

#[test]
fn find_equal_memo_no_stale_negative() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);

    // Candidate absent from the table: two consecutive misses must both be
    // None — misses are not cached, so a later intern is always observable.
    let candidate = Type::Array(number);
    assert_eq!(types.find_equal(&candidate), None);
    assert_eq!(types.find_equal(&candidate), None);

    let array_numerus = types.intern(Type::Array(number));
    assert_eq!(
        types.find_equal(&candidate),
        Some(array_numerus),
        "interning a matching type must not be hidden by a stale negative"
    );
}

#[test]
fn find_equal_memo_semantic_result_preserved() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let numerus_i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    assert!(types.equals(number, numerus_i64));

    // Arena order matters: Array(numerus_i64) is interned first, so the linear
    // scan's first semantic match for candidate Array(`numerus`) is the earlier
    // coerced entry, not the later structurally-identical Array(`numerus`). The
    // memo must cache the scan's own result — an intern_map-style structural
    // fast path would return the later representative instead and change which
    // TypeId codegen renders.
    let array_i64 = types.array(numerus_i64);
    let array_plain = types.array(number);
    assert_ne!(
        array_i64, array_plain,
        "structural entries must stay distinct"
    );

    let candidate = Type::Array(number);
    let first = types.find_equal(&candidate);
    assert_eq!(first, Some(array_i64), "first semantic match wins the scan");

    let second = types.find_equal(&candidate);
    assert_eq!(second, first, "memo must return the cached scan result");
    assert_ne!(
        second,
        Some(array_plain),
        "must not be an intern_map structural representative"
    );
}

#[test]
fn find_interned_distinguishes_aliased_from_unaliased_nested_records() {
    let mut types = TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let enc = interner.intern("enc");
    let w = interner.intern("w");
    let step = interner.intern("step");
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(2));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let int_ty = types.primitive(Primitive::Int);

    // Source order: `type Weights = record<w: tf32[2]>`, then
    // `type Model = record<enc: Weights, step: int>`.
    let weights_body = types.record([(w, tensor_ty)]);
    let weights_alias = types.intern(Type::Alias(DefId(1), weights_body));
    let model_body = types.record([(enc, weights_alias), (step, int_ty)]);
    let _model_alias = types.intern(Type::Alias(DefId(2), model_body));

    let unaliased_candidate =
        Type::Record([(enc, weights_body), (step, int_ty)].into_iter().collect());
    // `find_equal` matches the earlier aliased `model_body` via alias peeling.
    assert_eq!(types.find_equal(&unaliased_candidate), Some(model_body));
    // `find_interned` requires exact structural identity, so it misses before interning.
    assert_eq!(types.find_interned(&unaliased_candidate), None);

    let unaliased = types.record([(enc, weights_body), (step, int_ty)]);
    assert_ne!(unaliased, model_body);
    assert_eq!(types.find_interned(&unaliased_candidate), Some(unaliased));
}

// --- PRP-026 regression: snapshot validation ---

#[test]
fn from_snapshot_rejects_dangling_type_ref() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let _array = types.array(number);
    let mut snap = types.snapshot();
    let last = snap.types.len() - 1;
    snap.types[last] = Type::Array(TypeId(u32::MAX));
    assert!(
        TypeTable::from_snapshot(snap).is_err(),
        "snapshot with out-of-bounds TypeId must be rejected"
    );
}

#[test]
fn from_snapshot_rejects_dangling_index_ref() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let shape = types.rank0_shape();
    let tensor = types.tensor_with_shape(number, shape);
    let mut snap = types.snapshot();
    if let Type::Tensor(_, ref mut idx) = snap.types[tensor.0 as usize] {
        *idx = IndexId(u32::MAX);
    }
    assert!(
        TypeTable::from_snapshot(snap).is_err(),
        "snapshot with out-of-bounds IndexId must be rejected"
    );
}

// --- PRP-027 regression: DefId sentinel ---

#[test]
fn def_id_invalid_is_sentinel() {
    assert_eq!(DefId::INVALID, DefId(u32::MAX));
    assert_ne!(DefId::INVALID, DefId(0));
    assert_ne!(DefId::INVALID, DefId(crate::USER_DEF_ID_BASE));
}

// --- Edge coverage: emptiness, cross-primitive rejection ---

#[test]
fn assignable_rejects_cross_primitives() {
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);

    assert!(!types.is_assignable(text, number));
    assert!(!types.is_assignable(number, text));
    assert!(!types.is_assignable(text, types.primitive(Primitive::Float)));
}

#[test]
fn assignable_accepts_same_primitive() {
    let types = TypeTable::new();
    let a = types.primitive(Primitive::String);
    let b = types.primitive(Primitive::String);

    assert!(types.is_assignable(a, b));
}

#[test]
fn equals_rejects_cross_primitives() {
    let types = TypeTable::new();
    assert!(!types.equals(
        types.primitive(Primitive::String),
        types.primitive(Primitive::Int),
    ));
}

#[test]
fn primitive_from_name_returns_none_for_empty() {
    assert_eq!(Primitive::from_name(""), None);
}

#[test]
fn collection_kind_from_name_returns_none_for_empty() {
    assert_eq!(CollectionKind::from_name(""), None);
}

#[test]
fn sized_numeric_mixed_sign_not_assignable() {
    let mut types = TypeTable::new();
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);

    assert!(!types.is_assignable(i8, u8));
    assert!(!types.is_assignable(u8, i8));
}

#[test]
fn type_table_new_seeds_primitives() {
    // `TypeTable::new` preloads every `Primitive` for stable well-known IDs.
    let types = TypeTable::new();
    assert!(types.type_count() > 0);
    let _ = types.primitive(Primitive::Int);
    let _ = types.primitive(Primitive::None);
}

#[test]
fn first_modular_word_width_tracks_intern() {
    let mut types = TypeTable::new();
    assert_eq!(types.first_modular_word_width(), None);
    let _ = types.intern(Type::ModularWord(NumericWidth::U32));
    assert_eq!(types.first_modular_word_width(), Some(NumericWidth::U32));
    // Later modular words do not replace the first.
    let _ = types.intern(Type::ModularWord(NumericWidth::U64));
    assert_eq!(types.first_modular_word_width(), Some(NumericWidth::U32));
}

#[test]
fn first_modular_word_width_restored_from_snapshot() {
    let mut types = TypeTable::new();
    let _ = types.intern(Type::ModularWord(NumericWidth::U16));
    let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot");
    assert_eq!(restored.first_modular_word_width(), Some(NumericWidth::U16));
}

#[test]
fn first_authored_bits_snapshot_round_trip() {
    for width in [
        BitsWidth::B8,
        BitsWidth::B16,
        BitsWidth::B32,
        BitsWidth::B64,
    ] {
        let mut types = TypeTable::new();
        let _ = types.intern(Type::Bits(width));
        let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot");
        assert_eq!(restored.first_authored_bits(), Some(width));
    }
}

#[test]
fn seeded_byte_list_is_not_an_authored_bits_after_restore() {
    let types = TypeTable::new();
    assert_eq!(types.first_authored_bits(), None);
    let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot");
    assert_eq!(restored.first_authored_bits(), None);
}

// --- F-003: Alias wrappers break assignability / numeric carriers ---

#[test]
fn f003_alias_wrapped_sized_numeric_widening_assignable() {
    // Intern `Alias(_, SizedNumeric(I32))` vs `Alias(_, SizedNumeric(I64))`;
    // expect assignable because the alias wrappers should not hide the
    // underlying numeric carrier widening rule.
    let mut types = TypeTable::new();
    let i32_id = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let alias_i32 = types.intern(Type::Alias(DefId(1), i32_id));
    let alias_i64 = types.intern(Type::Alias(DefId(2), i64_id));

    assert!(
        types.is_assignable(alias_i32, alias_i64),
        "F-003: alias-wrapped SizedNumeric I32 must be assignable to alias-wrapped I64"
    );
    // Reverse: narrowing is still rejected.
    assert!(
        !types.is_assignable(alias_i64, alias_i32),
        "F-003: alias-wrapped SizedNumeric I64 must NOT be assignable to I32"
    );
}

#[test]
fn f003_alias_wrapped_integer_to_float_not_assignable() {
    // Alias wrapping must not reopen the integer -> float family crossing.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let alias_numerus = types.intern(Type::Alias(DefId(3), number));
    let alias_fractus = types.intern(Type::Alias(DefId(4), float));

    assert!(
        !types.is_assignable(alias_numerus, alias_fractus),
        "F-003: alias-wrapped signatus must not be assignable to alias-wrapped fractus"
    );
}

#[test]
fn f003_alias_wrapped_bytes_carrier_does_not_unify_with_list_u8() {
    // Aliases do not resurrect the retired byte-buffer bridge.
    let mut types = TypeTable::new();
    let bytes = types.primitive(Primitive::Bytes);
    let u8_id = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let lista_u8 = types.array(u8_id);
    let alias_octeti = types.intern(Type::Alias(DefId(5), bytes));
    let alias_lista_u8 = types.intern(Type::Alias(DefId(6), lista_u8));

    assert!(!types.is_assignable(alias_octeti, alias_lista_u8));
    assert!(!types.is_assignable(alias_lista_u8, alias_octeti));
}

#[test]
fn f003_alias_wrapped_instant_carrier_assignable() {
    // Alias wrapping must not block instans coarse→fine widening.
    let mut types = TypeTable::new();
    let bare = types.primitive(Primitive::Instant);
    let millis = types.sized_instans(InstansPrecision::Millis);
    let alias_bare = types.intern(Type::Alias(DefId(7), bare));
    let alias_millis = types.intern(Type::Alias(DefId(8), millis));

    assert!(
        types.is_assignable(alias_bare, alias_millis),
        "F-003: alias-wrapped bare instans must be assignable to alias-wrapped instans<ms>"
    );
    // Fine→coarse through alias is still rejected.
    assert!(
        !types.is_assignable(alias_millis, alias_bare),
        "F-003: alias-wrapped instans<ms> must NOT be assignable to alias-wrapped bare instans"
    );
}

// --- F-004: FuncSig equals vs PartialEq/Hash disagree on type_params ---

#[test]
fn f004_func_sig_equals_includes_type_params() {
    // Two FuncSig values that differ only in type_param names must NOT be
    // semantically equal because PartialEq includes type_params → distinct
    // TypeIds. equals must agree: different type_params → not equal.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);

    let sig_t = FuncSig {
        type_params: vec![type_param(radix_lexer::Symbol(100))], // "T"
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let sig_u = FuncSig {
        type_params: vec![type_param(radix_lexer::Symbol(200))], // "U"
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let id_t = types.function(sig_t);
    let id_u = types.function(sig_u);

    assert_ne!(
        id_t, id_u,
        "F-004: f<T> and f<U> must have distinct TypeIds because PartialEq includes type_params"
    );
    assert!(
        !types.equals(id_t, id_u),
        "F-004: equals must NOT report true when PartialEq-based intern gives distinct TypeIds"
    );
}

#[test]
fn f004_func_sig_equal_when_type_params_match() {
    // Two FuncSig values with identical type_params must still be equal.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);

    let sig_a = FuncSig {
        type_params: vec![type_param(radix_lexer::Symbol(42))], // "T"
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let sig_b = FuncSig {
        type_params: vec![type_param(radix_lexer::Symbol(42))], // same "T"
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let id_a = types.function(sig_a);
    let id_b = types.function(sig_b);

    assert_eq!(
        id_a, id_b,
        "F-004: identical FuncSig must hash-cons to same TypeId"
    );
    assert!(types.equals(id_a, id_b));
}

// --- GPD-2: ordered generic descriptor ---

#[test]
fn gpd2_descriptor_equality_distinguishes_sort_and_default() {
    let name = radix_lexer::Symbol(7);
    let typus = type_param(name);
    let magnitudo = GenericParamDescriptor {
        domain: None,
        sort: GenericParamSort::Size,
        ..typus.clone()
    };
    let defaulted = GenericParamDescriptor {
        domain: None,
        default: Some(SemanticGenericParamDefault::Size(64)),
        ..magnitudo.clone()
    };
    let renamed = GenericParamDescriptor {
        domain: None,
        name: radix_lexer::Symbol(8),
        ..typus.clone()
    };

    assert_eq!(typus, typus.clone(), "descriptor equals itself");
    assert_ne!(typus, magnitudo, "same name, different sort");
    assert_ne!(magnitudo, defaulted, "same sort, default added");
    assert_ne!(typus, renamed, "different name");
    assert_ne!(
        typus,
        GenericParamDescriptor {
            domain: None,
            constraint: TypeParamConstraint::OneOf(vec![TypeId(1)]),
            ..typus.clone()
        },
        "different constraint"
    );
}

#[test]
fn gpd2_descriptor_hash_agrees_with_equality() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let hash_of = |descriptor: &GenericParamDescriptor| {
        let mut hasher = DefaultHasher::new();
        descriptor.hash(&mut hasher);
        hasher.finish()
    };
    let typus = type_param(radix_lexer::Symbol(7));
    let magnitudo = GenericParamDescriptor {
        domain: None,
        sort: GenericParamSort::Size,
        default: Some(SemanticGenericParamDefault::Size(64)),
        ..typus.clone()
    };

    assert_eq!(
        hash_of(&typus),
        hash_of(&typus.clone()),
        "equal descriptors hash equal"
    );
    assert_ne!(
        hash_of(&typus),
        hash_of(&magnitudo),
        "descriptor hash covers sort and default"
    );
}

#[test]
fn gpd2_descriptor_serde_round_trip_preserves_fields() {
    let typus_default = {
        let types = TypeTable::new();
        let number = types.primitive(Primitive::Int);
        SemanticGenericParamDefault::Type(number)
    };
    let descriptor = GenericParamDescriptor {
        domain: None,
        name: radix_lexer::Symbol(7),
        sort: GenericParamSort::Size,
        constraint: TypeParamConstraint::OneOf(vec![TypeId(3), TypeId(4)]),
        default: Some(SemanticGenericParamDefault::Size(64)),
    };
    let other = GenericParamDescriptor {
        domain: None,
        name: radix_lexer::Symbol(9),
        sort: GenericParamSort::Type,
        constraint: TypeParamConstraint::OneOf(vec![TypeId(3), TypeId(4)]),
        default: Some(typus_default),
    };

    for value in [descriptor, other] {
        let encoded = serde_json::to_string(&value).expect("descriptor serializes");
        let decoded: GenericParamDescriptor =
            serde_json::from_str(&encoded).expect("descriptor deserializes");
        assert_eq!(value, decoded, "serde round trip preserves descriptor");
    }
}

#[test]
fn gpd2_func_sig_equals_includes_sort_and_default() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let sig_of = |default: Option<SemanticGenericParamDefault>, sort: GenericParamSort| FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: radix_lexer::Symbol(42),
            sort,
            constraint: TypeParamConstraint::Any,
            default,
        }],
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let bare_id = types.function(sig_of(None, GenericParamSort::Type));
    let defaulted_id = types.function(sig_of(
        Some(SemanticGenericParamDefault::Size(64)),
        GenericParamSort::Size,
    ));
    let magnitudo_bare_id = types.function(sig_of(None, GenericParamSort::Size));

    assert_ne!(
        bare_id, magnitudo_bare_id,
        "typus and magnitudo rows are distinct sigs"
    );
    assert_ne!(
        magnitudo_bare_id, defaulted_id,
        "a defaulted size param is a different signature"
    );
    assert!(
        !types.equals(bare_id, defaulted_id),
        "equals must consult descriptor sort/default, not only names"
    );
}

/// A `Float` constraint admits only float arguments, so it is a different
/// declaration identity from both `Any` and an explicit `OneOf` list.
#[test]
fn float_type_param_constraint_equals_only_itself() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let sig_of = |constraint: TypeParamConstraint| FuncSig {
        type_params: vec![GenericParamDescriptor {
            domain: None,
            name: radix_lexer::Symbol(42),
            sort: GenericParamSort::Type,
            constraint,
            default: None,
        }],
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };

    let float_id = types.function(sig_of(TypeParamConstraint::Float));
    let other_float_id = types.function(sig_of(TypeParamConstraint::Float));
    let any_id = types.function(sig_of(TypeParamConstraint::Any));
    let one_of_id = types.function(sig_of(TypeParamConstraint::OneOf(vec![number])));

    assert!(
        types.equals(float_id, other_float_id),
        "two Float constraints are the same declaration identity"
    );
    assert!(
        !types.equals(float_id, any_id),
        "Float must not be equal to Any"
    );
    assert!(
        !types.equals(float_id, one_of_id),
        "Float must not be equal to a OneOf list"
    );
}

// --- F-005: Index u64::MAX clamp ---

#[test]
fn f005_i64s_from_literal_index_rejects_u64_max() {
    // u64::MAX must return None, not silently clamp to i64::MAX.
    let mut types = TypeTable::new();
    let max_id = types.intern_index(IndexExpr::Literal(u64::MAX));
    assert!(
        i64s_from_literal_index(max_id, &types).is_none(),
        "F-005: u64::MAX literal index must not silently clamp to i64::MAX"
    );
}

#[test]
fn f005_i64s_from_literal_index_still_accepts_i64_max_below() {
    // Values that DO fit in i64 must still be accepted.
    let mut types = TypeTable::new();
    let ok_id = types.intern_index(IndexExpr::Literal(42));
    assert_eq!(
        i64s_from_literal_index(ok_id, &types),
        Some(vec![42]),
        "F-005: literal index 42 must still resolve"
    );

    let max_i64_id = types.intern_index(IndexExpr::Literal(i64::MAX as u64));
    assert_eq!(
        i64s_from_literal_index(max_i64_id, &types),
        Some(vec![i64::MAX]),
        "F-005: literal index i64::MAX must still resolve"
    );

    // i64::MAX + 1 (first value that overflows i64)
    let overflow_id = types.intern_index(IndexExpr::Literal((i64::MAX as u64) + 1));
    assert!(
        i64s_from_literal_index(overflow_id, &types).is_none(),
        "F-005: literal index i64::MAX + 1 must return None"
    );
}

// --- F-064: nullable_inner counts arms by TypeId not equals ---

#[test]
fn f064_nullable_inner_union_with_alias_wrapped_null() {
    // Nihil wrapped behind an alias must still be recognized as the null
    // marker so the single non-null arm is extracted (F-064).
    let mut types = TypeTable::new();
    let nihil = types.primitive(Primitive::None);
    let text = types.primitive(Primitive::String);
    let alias_nihil = types.intern(Type::Alias(DefId(10), nihil));

    let union_with_alias_nihil = types.intern(Type::Union(vec![text, alias_nihil]));
    assert_eq!(
        types.nullable_inner(union_with_alias_nihil),
        Some(text),
        "F-064: alias-wrapped nihil must still be recognized as null marker"
    );
}

#[test]
fn f064_nullable_inner_alias_wrapped_union_with_aliased_null() {
    // Full chain: union wrapped in alias, with alias-wrapped nihil member.
    let mut types = TypeTable::new();
    let nihil = types.primitive(Primitive::None);
    let text = types.primitive(Primitive::String);
    let alias_nihil = types.intern(Type::Alias(DefId(11), nihil));
    let union = types.intern(Type::Union(vec![text, alias_nihil]));
    let alias_union = types.intern(Type::Alias(DefId(12), union));

    assert_eq!(
        types.nullable_inner(alias_union),
        Some(text),
        "F-064: alias-wrapped union with alias-wrapped nihil must still extract payload"
    );
}

#[test]
fn f064_nullable_inner_alias_wrapped_null_union_multi_arm_still_returns_none() {
    // More than one non-nihil member is still not a nullable carrier,
    // even when nihil is alias-wrapped (F-064).
    let mut types = TypeTable::new();
    let nihil = types.primitive(Primitive::None);
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let alias_nihil = types.intern(Type::Alias(DefId(13), nihil));

    let union_multi = types.intern(Type::Union(vec![text, number, alias_nihil]));
    assert_eq!(
        types.nullable_inner(union_multi),
        None,
        "F-064: multi-arm union with alias-wrapped nihil is still not nullable"
    );
}

// --- F-065: snapshot nested IndexId unvalidated ---

#[test]
fn f065_from_snapshot_rejects_dangling_nested_index_ref() {
    // A snapshot whose IndexExpr::Tuple contains an out-of-bounds IndexId
    // must be rejected. Pre-F-065 only top-level index refs in Type nodes
    // were validated; nested Tuple children went unchecked (F-065).
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let shape_2x3 = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3]));
    // Intern a tensor to anchor the shape in the snapshot.
    let _tensor = types.tensor_with_shape(number, shape_2x3);

    let mut snap = types.snapshot();
    // Corrupt the Tuple child: point dim2 to an out-of-bounds IndexId.
    if let IndexExpr::Tuple(ref mut dims) = snap.indices[shape_2x3.0 as usize] {
        dims[0] = IndexId(u32::MAX);
    }
    assert!(
        TypeTable::from_snapshot(snap).is_err(),
        "F-065: snapshot with dangling nested IndexId must be rejected"
    );

    // Confirm the non-corrupt snapshot still restores.
    let mut types2 = TypeTable::new();
    let dim_a = types2.intern_index(IndexExpr::Literal(5));
    let dim_b = types2.intern_index(IndexExpr::Literal(6));
    let shape = types2.intern_index(IndexExpr::Tuple(vec![dim_a, dim_b]));
    let _t2 = types2.tensor_with_shape(types2.primitive(Primitive::Int), shape);
    let snap2 = types2.snapshot();
    let _restored = TypeTable::from_snapshot(snap2).expect("valid snapshot must restore");
}

// --- F-066: structural assignability arms ---

#[test]
fn f066_tuple_members_invariant() {
    // Tuple members are type-argument positions: Tuple<i32, i64> is not a
    // Tuple<i64, i64> in either direction (ruling 21 row 25).
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let tuple_i32_i64 = types.tuple(vec![i32, i64]);
    let tuple_i64_i64 = types.tuple(vec![i64, i64]);

    assert!(!types.is_assignable(tuple_i32_i64, tuple_i64_i64));
    assert!(!types.is_assignable(tuple_i64_i64, tuple_i32_i64));
    assert!(types.is_assignable(tuple_i32_i64, tuple_i32_i64));
}

#[test]
fn f066_tuple_different_length_not_assignable() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let pair = types.tuple(vec![i32, i32]);
    let triple = types.tuple(vec![i32, i32, i32]);

    assert!(
        !types.is_assignable(pair, triple),
        "F-066: different-length tuples must not be assignable"
    );
}

#[test]
fn f066_applied_invariant_assignable() {
    // Applied<Vec, [`numerus`]> is assignable only to itself (invariant).
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let base = types.intern(Type::Struct(DefId(100)));
    let applied_numerus = types.intern(Type::Applied(base, vec![AppliedArg::Type(number)]));
    let applied_i64 = types.intern(Type::Applied(base, vec![AppliedArg::Type(i64)]));

    // `numerus` == i64 via equals, so Applied should still be equal.
    assert!(
        types.equals(applied_numerus, applied_i64),
        "Applied<signatus> equals Applied<i64> because numerus == i64"
    );
    assert!(
        types.is_assignable(applied_numerus, applied_i64),
        "F-066: Applied<signatus> assignable to Applied<i64> via invariant equals"
    );
    assert!(
        types.is_assignable(applied_numerus, applied_numerus),
        "F-066: same Applied must be self-assignable"
    );
}

#[test]
fn f066_interval_covariant_assignable() {
    // Intervallum<i32> must be assignable to Intervallum<i64> (covariant bound).
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let inter_i32 = types.intervallum(i32);
    let inter_i64 = types.intervallum(i64);

    assert!(
        types.is_assignable(inter_i32, inter_i64),
        "F-066: Intervallum<i32> must be assignable to Intervallum<i64> (covariant)"
    );
    assert!(
        !types.is_assignable(inter_i64, inter_i32),
        "F-066: Intervallum<i64> must NOT be assignable to Intervallum<i32> (narrowing bound)"
    );
}

#[test]
fn interval_step_is_part_of_type_identity() {
    // `intervallum<T>` is step `Literal(1)`; an explicit step is a distinct
    // type identity, and equality never converts across steps.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let step_one = types.intern_index(IndexExpr::Literal(1));
    let step_two = types.intern_index(IndexExpr::Literal(2));

    let implicit_one = types.intervallum(number);
    let explicit_one = types.intervallum_with_step(number, step_one);
    let explicit_two = types.intervallum_with_step(number, step_two);

    assert_eq!(
        implicit_one, explicit_one,
        "intervallum<T> interns as step Literal(1)"
    );
    assert_ne!(
        implicit_one, explicit_two,
        "different steps are different types"
    );
    assert!(types.equals(implicit_one, explicit_one));
    assert!(!types.equals(implicit_one, explicit_two));
    assert!(!types.is_assignable(implicit_one, explicit_two));
    assert!(!types.is_assignable(explicit_two, implicit_one));
}

#[test]
fn f066_collection_type_arguments_invariant() {
    // list<i32> is not a list<i64>, in either direction: both names would
    // share one storage and the store policy belongs to the destination cell
    // (ruling 21 row 25, ruling 51 A7).
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let lista_i32 = types.array(i32);
    let lista_i64 = types.array(i64);
    assert!(!types.is_assignable(lista_i32, lista_i64));
    assert!(!types.is_assignable(lista_i64, lista_i32));
    assert!(types.is_assignable(lista_i32, lista_i32));

    let set_i32 = types.set(i32);
    let set_i64 = types.set(i64);
    assert!(!types.is_assignable(set_i32, set_i64));
    assert!(!types.is_assignable(set_i64, set_i32));

    let prom_i32 = types.promissum(i32);
    let prom_i64 = types.promissum(i64);
    assert!(!types.is_assignable(prom_i32, prom_i64));
    assert!(!types.is_assignable(prom_i64, prom_i32));

    let cur_i32 = types.cursor(i32);
    let cur_i64 = types.cursor(i64);
    assert!(!types.is_assignable(cur_i32, cur_i64));
    assert!(!types.is_assignable(cur_i64, cur_i32));

    let queue_i32 = types.queue(i32);
    let queue_i64 = types.queue(i64);
    assert!(!types.is_assignable(queue_i32, queue_i64));
    let stack_i32 = types.stack(i32);
    let stack_i64 = types.stack(i64);
    assert!(!types.is_assignable(stack_i32, stack_i64));
}

#[test]
fn f066_map_type_arguments_invariant() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let map_i32_i32 = types.map(i32, i32);
    let map_i64_i64 = types.map(i64, i64);
    let map_i64_i32 = types.map(i64, i32);
    let map_i32_i64 = types.map(i32, i64);

    assert!(!types.is_assignable(map_i32_i32, map_i64_i64));
    assert!(!types.is_assignable(map_i64_i64, map_i32_i32));
    // Key and value are each invariant on their own.
    assert!(!types.is_assignable(map_i32_i32, map_i64_i32));
    assert!(!types.is_assignable(map_i32_i32, map_i32_i64));
    assert!(types.is_assignable(map_i32_i32, map_i32_i32));
}

#[test]
fn f066_tensor_vector_matrix_sparse_element_and_shape_invariant() {
    // tensor<F32, [2,3]> is not a tensor<F64, [2,3]> (element and shape both
    // invariant).
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f64 = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let shape_2x3 = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3]));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape_2x4 = types.intern_index(IndexExpr::Tuple(vec![dim2, dim4]));

    let t_f32_2x3 = types.tensor_with_shape(f32, shape_2x3);
    let t_f64_2x3 = types.tensor_with_shape(f64, shape_2x3);
    let t_f32_2x4 = types.tensor_with_shape(f32, shape_2x4);

    assert!(
        !types.is_assignable(t_f32_2x3, t_f64_2x3),
        "tensor<F32,[2,3]> must NOT be assignable to tensor<F64,[2,3]> (element invariant)"
    );
    assert!(types.is_assignable(t_f32_2x3, t_f32_2x3));
    assert!(
        !types.is_assignable(t_f32_2x3, t_f32_2x4),
        "F-066: tensor<F32,[2,3]> must NOT be assignable to tensor<F32,[2,4]> (shape invariant)"
    );

    // Vector: element and width invariant.
    let v_f32_w2 = types.vector_with_width(f32, dim2);
    let v_f64_w2 = types.vector_with_width(f64, dim2);
    let v_f32_w3 = types.vector_with_width(f32, dim3);
    assert!(!types.is_assignable(v_f32_w2, v_f64_w2));
    assert!(!types.is_assignable(v_f32_w2, v_f32_w3));

    // Matrix: element and shape invariant.
    let m_f32_2x3 = types.matrix_with_shape(f32, shape_2x3);
    let m_f64_2x3 = types.matrix_with_shape(f64, shape_2x3);
    let m_f32_2x4 = types.matrix_with_shape(f32, shape_2x4);
    assert!(!types.is_assignable(m_f32_2x3, m_f64_2x3));
    assert!(!types.is_assignable(m_f32_2x3, m_f32_2x4));

    // Sparsa: element and shape invariant.
    let s_f32_2x3 = types.sparsa_with_shape(f32, shape_2x3);
    let s_f64_2x3 = types.sparsa_with_shape(f64, shape_2x3);
    let s_f32_2x4 = types.sparsa_with_shape(f32, shape_2x4);
    assert!(!types.is_assignable(s_f32_2x3, s_f64_2x3));
    assert!(!types.is_assignable(s_f32_2x3, s_f32_2x4));
}

#[test]
fn f066_atomic_not_assignable_across_elements() {
    // Atomic wrappers are storage-sensitive: atomic<i32> must not be assignable
    // to atomic<i64> even though i32→i64 is widening for bare integer (F-066
    // intentional exclusion). Same-TypeId atomic is trivially assignable via
    // the top-level `equals` fast-path in `is_assignable`.
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let atomic_i32 = types.atomic(i32);
    let atomic_i64 = types.atomic(i64);

    assert!(
        !types.is_assignable(atomic_i32, atomic_i64),
        "F-066: atomic<i32> must NOT be assignable to atomic<i64> (storage-sensitive)"
    );
    // Same element → same TypeId is trivially assignable (top-level equals).
    assert!(types.is_assignable(atomic_i32, atomic_i32));

    // Element type not assignable to atomic wrapper.
    assert!(!types.is_assignable(i32, atomic_i32));
    assert!(!types.is_assignable(atomic_i32, i32));
}

#[test]
fn infallible_promise_widens_to_failable() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let error_ty = types.primitive(Primitive::String);
    let infallible = types.promissum(text);
    let failable = types.promissum_failable(text, error_ty);

    // promissum<T> widens to promissum<T ⇥ E> (numquam bottom channel).
    assert!(
        types.is_assignable(infallible, failable),
        "infallible promissum<T> must widen to promissum<T ⇥ E>"
    );
}

#[test]
fn failable_promise_does_not_narrow_to_infallible() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let error_ty = types.primitive(Primitive::String);
    let infallible = types.promissum(text);
    let failable = types.promissum_failable(text, error_ty);

    // Failable promises must NOT narrow to infallible (erases alternate channel).
    assert!(
        !types.is_assignable(failable, infallible),
        "failable promissum<T ⇥ E> must NOT narrow to promissum<T>"
    );
}

#[test]
fn failable_promise_assignable_checks_both_channels() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);

    let a = types.promissum_failable(text, text);
    let b = types.promissum_failable(text, number);

    // Alternate channel mismatch: text not assignable to integer.
    assert!(
        !types.is_assignable(a, b),
        "failable promissum assignability must check both channels"
    );

    // Same channels: assignable.
    assert!(types.is_assignable(a, a));
}

// --- BB-2: bounded buffer type identity ---

#[test]
fn bounded_forms_are_distinct_from_bare_primitives_and_each_other() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let ascii = types.primitive(Primitive::Ascii);
    let text = types.primitive(Primitive::String);
    let bytes = types.primitive(Primitive::Bytes);
    let n8 = types.intern_index(IndexExpr::Literal(8));
    let n9 = types.intern_index(IndexExpr::Literal(9));
    let n64 = types.intern_index(IndexExpr::Literal(64));
    let n4 = types.intern_index(IndexExpr::Literal(4));

    let ascii8 = types.bounded_ascii(n8);
    let ascii9 = types.bounded_ascii(n9);
    let ascii64 = types.bounded_ascii(n64);
    let textus4 = types.bounded_textus(n4);
    let lista8 = types.bounded_array(number, n8);
    let list = types.array(number);
    let octeti8 = types.bounded_octeti(n8);

    assert!(!types.equals(ascii8, ascii), "ascii<magnitudo 8> ≠ ascii");
    assert!(
        !types.equals(ascii8, ascii9),
        "ascii<magnitudo 8> ≠ ascii<magnitudo 9>"
    );
    assert!(!types.equals(ascii, ascii64), "ascii ≠ ascii<magnitudo 64>");
    assert!(!types.equals(textus4, text), "textus<magnitudo 4> ≠ textus");
    assert!(
        !types.equals(lista8, list),
        "lista<signatus, magnitudo 8> ≠ lista<signatus>"
    );
    assert!(!types.equals(octeti8, bytes), "octeti<8> ≠ octeti");

    assert!(types.is_assignable(ascii8, ascii));
    assert!(!types.is_assignable(ascii, ascii8));
    assert!(types.is_assignable(textus4, text));
    assert!(!types.is_assignable(text, textus4));
    assert!(!types.is_assignable(ascii8, ascii9));
    assert!(!types.is_assignable(ascii9, ascii8));
    assert!(!types.is_assignable(lista8, list));
    assert!(!types.is_assignable(list, lista8));
    assert!(types.is_assignable(ascii8, ascii8));
    assert!(types.is_assignable(lista8, lista8));

    assert!(matches!(types.get(list), Type::Array(_)));
    assert!(matches!(
        types.get(lista8),
        Type::BoundedArray { element, capacity }
            if *element == number && types.index_equals(*capacity, n8)
    ));
}

#[test]
fn bounded_array_of_b8_is_bounded_bytes() {
    // prior work: `lista<b8, magnitudo N>` is the bounded byte buffer. Its element
    // is raw bits, so the bounded list lowers to `Type::BoundedOcteti`
    // rather than an element-typed bounded array.
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let n8 = types.intern_index(IndexExpr::Literal(8));
    let n16 = types.intern_index(IndexExpr::Literal(16));

    let byte_list = types.bounded_array(b8, n8);
    let buffer = types.bounded_octeti(n8);
    assert_eq!(byte_list, buffer);

    let alias = types.intern(Type::Alias(DefId(700), b8));
    let nested = types.intern(Type::Alias(DefId(701), alias));
    assert_eq!(types.bounded_array(nested, n8), buffer);
    let b32 = types.bits(BitsWidth::B32);
    let other_alias = types.intern(Type::Alias(DefId(702), b32));
    let other_list = types.bounded_array(other_alias, n8);
    assert!(
        matches!(types.get(other_list), Type::BoundedArray { element, .. } if *element == other_alias)
    );

    let next = u32::try_from(types.type_count()).expect("type table fits u32");
    let cyclic = types.intern(Type::Alias(DefId(703), TypeId(next)));
    let cyclic_list = types.bounded_array(cyclic, n8);
    assert!(
        matches!(types.get(cyclic_list), Type::BoundedArray { element, .. } if *element == cyclic)
    );

    let u8_sized = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let numeric_list = types.bounded_array(u8_sized, n8);
    assert_ne!(numeric_list, buffer);
    assert!(matches!(types.get(numeric_list), Type::BoundedArray { .. }));

    let other_capacity = types.bounded_array(b8, n16);
    assert_ne!(other_capacity, byte_list);
}

#[test]
fn list_accepts_one_or_two_applied_arguments() {
    assert_eq!(CollectionKind::List.arity(), 1);
    assert!(CollectionKind::List.accepts_arity(1));
    assert!(CollectionKind::List.accepts_arity(2));
    assert!(!CollectionKind::List.accepts_arity(0));
    assert!(!CollectionKind::List.accepts_arity(3));
    assert_eq!(CollectionKind::List.arity_issue(), "lista_arity");
    assert_eq!(CollectionKind::Map.arity_issue(), "tabula_arity");
    assert_eq!(CollectionKind::Ledger.arity_issue(), "tabulae_arity");
    assert_eq!(CollectionKind::Set.arity_issue(), "copia_arity");
    assert_eq!(CollectionKind::Promise.arity_issue(), "promissum_arity");
    assert_eq!(CollectionKind::Cursor.arity_issue(), "cursor_arity");
    assert_eq!(CollectionKind::Queue.arity_issue(), "queue_arity");
    assert_eq!(CollectionKind::Stack.arity_issue(), "stack_arity");
    assert!(!CollectionKind::Map.accepts_arity(1));
}

#[test]
fn bounded_ascii_one_is_not_bare_ascii() {
    let mut types = TypeTable::new();
    let ascii = types.primitive(Primitive::Ascii);
    let n1 = types.intern_index(IndexExpr::Literal(1));
    let ascii1 = types.bounded_ascii(n1);
    assert!(matches!(
        types.get(ascii1),
        Type::BoundedAscii { capacity } if types.index_equals(*capacity, n1)
    ));
    assert!(!types.equals(ascii1, ascii));
}

#[test]
fn bounded_ascii_one_assigns_to_text_like_bare_ascii() {
    let mut types = TypeTable::new();
    let ascii = types.primitive(Primitive::Ascii);
    let text = types.primitive(Primitive::String);
    let n1 = types.intern_index(IndexExpr::Literal(1));
    let n8 = types.intern_index(IndexExpr::Literal(8));
    let ascii1 = types.bounded_ascii(n1);
    let ascii8 = types.bounded_ascii(n8);

    assert!(types.is_assignable(ascii, text), "bare ascii → textus");
    assert!(
        types.is_assignable(ascii1, text),
        "ascii<magnitudo 1> → textus (D17 payload widening)"
    );
    assert!(
        !types.is_assignable(ascii8, text),
        "ascii<magnitudo 8> reaches textus via ↦ conversio, not implicit widening"
    );
    assert!(
        !types.is_assignable(text, ascii1),
        "textus ↛ ascii<magnitudo 1>"
    );
    assert!(
        types.is_assignable(ascii8, ascii),
        "ascii<magnitudo 8> → ascii (lossless within-family widening)"
    );
    let n4 = types.intern_index(IndexExpr::Literal(4));
    let text4 = types.bounded_textus(n4);
    assert!(
        types.is_assignable(text4, text),
        "textus<magnitudo 4> → textus (lossless within-family widening)"
    );
    assert!(
        !types.is_assignable(text, text4),
        "textus ↛ textus<magnitudo 4>"
    );
    assert!(
        !types.is_assignable(ascii1, ascii8),
        "ascii<magnitudo 1> ↛ ascii<magnitudo 8> (exact length)"
    );
}

#[test]
fn parse_natural_capacity_accepts_decimal_digits_only() {
    assert_eq!(crate::parse_natural_capacity("8"), Some(8));
    assert_eq!(crate::parse_natural_capacity("0"), Some(0));
    assert_eq!(crate::parse_natural_capacity(""), None);
    assert_eq!(crate::parse_natural_capacity("N"), None);
    assert_eq!(crate::parse_natural_capacity("N+1"), None);
    assert_eq!(crate::parse_natural_capacity("8u"), None);
}

// ── U0: Type::Intersection canonicalization ──────────────────────────────────

#[test]
fn intersection_interning_is_order_insensitive() {
    let mut types = TypeTable::new();
    let a = types.intern(Type::Struct(DefId(1)));
    let b = types.intern(Type::Struct(DefId(2)));
    let first = types.intern(Type::Intersection(vec![a, b]));
    let second = types.intern(Type::Intersection(vec![b, a]));
    assert_eq!(first, second, "member order must not affect identity");
}

#[test]
fn intersection_equality_ignores_member_order() {
    let mut types = TypeTable::new();
    let a = types.intern(Type::Struct(DefId(1)));
    let b = types.intern(Type::Struct(DefId(2)));
    let first = types.intern(Type::Intersection(vec![a, b]));
    let second = types.intern(Type::Intersection(vec![b, a]));
    assert!(types.equals(first, second));
    assert!(!types.equals(first, a));
}

// --- N7E-1: policy-float cell type (plumbing; nothing constructs it yet) ---

#[test]
fn policy_float_interns_by_policy_and_width() {
    let mut types = TypeTable::new();
    let trapping_f32 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    assert_eq!(
        types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32)),
        trapping_f32
    );
    let saturating_f32 = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F32,
    ));
    let trapping_f64 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F64));
    assert_ne!(trapping_f32, saturating_f32);
    assert_ne!(trapping_f32, trapping_f64);
    assert!(types.equals(trapping_f32, trapping_f32));
    assert!(!types.equals(trapping_f32, saturating_f32));
    assert!(!types.equals(trapping_f32, trapping_f64));
    // A cell is its own type, never the bare float of its width.
    let bare_f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    assert_ne!(trapping_f32, bare_f32);
    assert!(!types.equals(trapping_f32, bare_f32));
}

#[test]
fn ranged_float_rounds_and_normalizes_bounds_and_exposes_its_base() {
    let mut types = TypeTable::new();
    let ranged = types.ranged_float(
        FloatPolicy::Trapping,
        NumericWidth::F32,
        -0.0,
        1.000_000_01,
        false,
    );
    let parts = types
        .ranged_float_parts(ranged)
        .expect("ranged float parts");
    assert_eq!(
        parts,
        (
            FloatPolicy::Trapping,
            NumericWidth::F32,
            0.0_f64.to_bits(),
            1.0_f64.to_bits(),
            false
        )
    );
    assert_eq!(
        ranged,
        types.ranged_float(FloatPolicy::Trapping, NumericWidth::F32, 0.0, 1.0, false,),
        "negative zero and values rounded to the same f32 bounds intern together"
    );
    let base = types.ranged_float_base(ranged);
    assert_eq!(
        types.get(base),
        &Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32)
    );
    assert_eq!(
        crate::ranged_float_display(
            FloatPolicy::Trapping,
            NumericWidth::F32,
            parts.2,
            parts.3,
            parts.4,
        ),
        "trapping<f32, 0.0 ‥ 1.0>"
    );
    assert_eq!(
        crate::ranged_float_display(
            FloatPolicy::Saturating,
            NumericWidth::F64,
            0.0_f64.to_bits(),
            1.0_f64.to_bits(),
            true,
        ),
        "saturating<f64, 0.0 … 1.0>"
    );
    // The store-trap oracles of the ranged-float reference cases pin these exact spellings.
    assert_eq!(
        crate::ranged_float_display(
            FloatPolicy::Trapping,
            NumericWidth::F32,
            0.0_f64.to_bits(),
            1.0_f64.to_bits(),
            true,
        ),
        "trapping<f32, 0.0 … 1.0>"
    );
    assert_eq!(
        crate::ranged_float_display(
            FloatPolicy::Trapping,
            NumericWidth::F64,
            0.0_f64.to_bits(),
            f64::INFINITY.to_bits(),
            false,
        ),
        "trapping<f64, 0.0 ‥ ∞>"
    );
    assert_eq!(
        crate::ranged_float_range_display(0.0_f64.to_bits(), f64::INFINITY.to_bits(), true,),
        "0.0 … ∞"
    );
    assert_eq!(
        crate::ranged_float_range_display(
            f64::NEG_INFINITY.to_bits(),
            f64::INFINITY.to_bits(),
            false,
        ),
        "-∞ ‥ ∞"
    );
}

#[test]
fn policy_float_is_a_scalar_for_access_markers() {
    let mut types = TypeTable::new();
    let cell = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F16,
    ));
    assert!(types.is_scalar_for_access_marker(cell));
}

#[test]
fn first_policy_float_tracks_the_table_and_survives_snapshot() {
    let mut types = TypeTable::new();
    assert_eq!(types.first_policy_float(), None);
    let _ = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::BF16,
    ));
    let _ = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F64));
    assert_eq!(
        types.first_policy_float(),
        Some((FloatPolicy::Saturating, NumericWidth::BF16))
    );
    let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot");
    assert_eq!(restored.first_policy_float(), types.first_policy_float());
}

#[test]
fn policy_float_policy_words_are_the_surface_words() {
    assert_eq!(FloatPolicy::Trapping.word(), "trapping");
    assert_eq!(FloatPolicy::Saturating.word(), "saturating");
}

#[test]
fn affine_index_arithmetic_is_structured_exact_and_natural() {
    let mut types = TypeTable::new();
    let parameter = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(31)));
    let minus_one = add_index_constant(&mut types, parameter, -1).expect("symbolic offset");
    assert!(matches!(
        types.get_index(minus_one),
        IndexExpr::Affine { base, offset: -1 } if *base == parameter
    ));
    assert_eq!(evaluate_index_dimension(minus_one, &types), Ok(None));

    let plus_two = add_index_constant(&mut types, minus_one, 3).expect("combine offsets");
    assert!(matches!(
        types.get_index(plus_two),
        IndexExpr::Affine { base, offset: 2 } if *base == parameter
    ));

    let canceled = compose_index_affine_constant(&mut types, minus_one, 1)
        .expect("compose affine cancellation");
    assert_eq!(canceled, parameter, "N - 1 + 1 normalizes to N");
    let zero = types.intern_index(IndexExpr::Literal(0));
    let negative_intermediate = compose_index_affine_constant(&mut types, zero, -1)
        .expect("an additive chain may carry an intermediate offset");
    let concrete_after_cancellation =
        compose_index_affine_constant(&mut types, negative_intermediate, 1)
            .expect("final natural extent remains representable");
    assert_eq!(
        evaluate_index_dimension(concrete_after_cancellation, &types),
        Ok(Some(0)),
        "natural validity applies after the complete additive chain"
    );

    let five = types.intern_index(IndexExpr::Literal(5));
    let six = types.intern_index(IndexExpr::Literal(6));
    assert_eq!(
        divide_index_exact(&mut types, five, 2),
        Err(IndexArithmeticError::NonIntegral)
    );
    assert_eq!(
        divide_index_exact(&mut types, six, 0),
        Err(IndexArithmeticError::DivideByZero)
    );
    let three = divide_index_exact(&mut types, six, 2).expect("exact division");
    assert!(matches!(types.get_index(three), IndexExpr::Literal(3)));

    let zero = types.intern_index(IndexExpr::Literal(0));
    assert_eq!(
        add_index_constant(&mut types, zero, -1),
        Err(IndexArithmeticError::Negative)
    );
    let shape = types.intern_index(IndexExpr::Tuple(vec![minus_one, three]));
    assert_eq!(i64s_from_literal_index(shape, &types), None);
    let concrete = types.intern_index(IndexExpr::Tuple(vec![three, six]));
    assert_eq!(i64s_from_literal_index(concrete, &types), Some(vec![3, 6]));
}

/// Raw-bits family (`b8`/`b16`/`b32`/`b64`): interned per width, equal only to
/// the same width, and joined to no numeric type or other width by any
/// assignability or lattice edge. Bits are not numbers.
#[test]
fn bits_types_intern_per_width_and_equal_only_to_same_width() {
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let b16 = types.bits(BitsWidth::B16);
    let b32 = types.bits(BitsWidth::B32);
    let b64 = types.bits(BitsWidth::B64);

    assert_eq!(types.bits(BitsWidth::B8), b8, "interning is stable");
    assert_eq!(types.bits(BitsWidth::B64), b64);
    let all = [b8, b16, b32, b64];
    for (i, a) in all.iter().enumerate() {
        for (j, b) in all.iter().enumerate() {
            assert_eq!(types.equals(*a, *b), i == j, "equals {i} vs {j}");
            assert_eq!(types.is_assignable(*a, *b), i == j, "assignable {i} vs {j}");
        }
    }
    assert_eq!(BitsWidth::from_marker("b16"), Some(BitsWidth::B16));
    assert_eq!(BitsWidth::B64.bits(), 64);
    assert_eq!(BitsWidth::B32.faber_marker(), "b32");
    assert_eq!(BitsWidth::from_marker("b7"), None);
    assert_eq!(BitsWidth::from_marker("u8"), None);
}

#[test]
fn bits_types_are_not_assignable_to_or_from_numeric_types() {
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let b64 = types.bits(BitsWidth::B64);
    let numerics = [
        types.sized_numeric(Primitive::Int, NumericWidth::U8),
        types.sized_numeric(Primitive::Int, NumericWidth::U64),
        types.sized_numeric(Primitive::Int, NumericWidth::I64),
        types.primitive(Primitive::Int),
        types.primitive(Primitive::Float),
        types.primitive(Primitive::Bytes),
    ];
    for numeric in numerics {
        for bits in [b8, b64] {
            assert!(!types.equals(bits, numeric));
            assert!(!types.is_assignable(bits, numeric), "bits -> numeric");
            assert!(!types.is_assignable(numeric, bits), "numeric -> bits");
        }
    }
    // The no-widening rule lives on the element: list<b8> is not list<u8>.
    let bits8_list = types.array(b8);
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let numeric_u8_list = types.array(u8);
    assert!(!types.is_assignable(bits8_list, numeric_u8_list));
    assert!(!types.is_assignable(numeric_u8_list, bits8_list));
    let b16 = types.bits(BitsWidth::B16);
    let bits16_list = types.array(b16);
    assert!(!types.is_assignable(bits8_list, bits16_list));
}

#[test]
fn bits_types_order_by_bit_pattern_as_unsigned_integer() {
    use crate::ordering::{OrderingKind, ordering_kind};
    let mut types = TypeTable::new();
    let b8 = types.bits(BitsWidth::B8);
    let kind = ordering_kind(&types, b8, &|_| false, &|_| false);
    assert_eq!(kind, Some(OrderingKind::Integer));
}

#[test]
fn ledger_is_a_distinct_two_argument_collection_from_map() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let map = CollectionKind::Map.lower(&mut types, &[text, number]);
    let ledger = CollectionKind::Ledger.lower(&mut types, &[text, number]);

    assert_eq!(
        CollectionKind::from_name("tabulae"),
        Some(CollectionKind::Ledger)
    );
    assert_eq!(CollectionKind::Ledger.arity(), 2);
    assert!(matches!(types.get(ledger), Type::Ledger(k, v) if *k == text && *v == number));
    assert_ne!(map, ledger);
    assert!(!types.equals(map, ledger));
    assert!(!types.is_assignable(map, ledger));
    assert!(!types.is_assignable(ledger, map));
}

#[test]
fn func_sig_params_differing_only_in_sponte_are_not_equal() {
    // prior work: a `sponte` slot and a merely defaulted slot are distinct
    // parameter contracts; their function types must not unify.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let sig_of = |sponte: bool| FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: number,
            mode: SemanticParamMode::Owned,
            optional: true,
            sponte,
        }],
        ret: vacuum,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let sponte_fn = types.function(sig_of(true));
    let defaulted_fn = types.function(sig_of(false));
    assert!(!types.equals(sponte_fn, defaulted_fn));
    let sponte_again = types.function(sig_of(true));
    assert!(types.equals(sponte_fn, sponte_again));
}

#[test]
fn func_sig_capture_and_pure_subtyping_lattice() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let mut sig_of = |is_capturing: bool, is_pure: bool, is_readonly: bool| {
        types.function(FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: number,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: number,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing,
            is_pure,
            is_readonly,
            is_static: false,
        })
    };

    let capturing = sig_of(true, false, false);
    let capture_free = sig_of(false, false, false);
    let capturing_pure = sig_of(true, true, false);
    let free_pure = sig_of(false, true, false);

    assert!(!types.equals(capture_free, capturing));
    assert!(!types.equals(capturing_pure, capturing));
    assert!(!types.equals(free_pure, capture_free));

    // capture-free <: capturing, pure <: impure
    assert!(types.is_assignable(capture_free, capturing));
    assert!(!types.is_assignable(capturing, capture_free));
    assert!(types.is_assignable(capturing_pure, capturing));
    assert!(!types.is_assignable(capturing, capturing_pure));

    // plain pure <: plain, capture pure, and capture
    assert!(types.is_assignable(free_pure, capture_free));
    assert!(types.is_assignable(free_pure, capturing_pure));
    assert!(types.is_assignable(free_pure, capturing));
    assert!(!types.is_assignable(capture_free, free_pure));
    assert!(!types.is_assignable(capturing_pure, free_pure));
    assert!(!types.is_assignable(capture_free, capturing_pure));
    assert!(!types.is_assignable(capturing_pure, capture_free));
}

#[test]
fn func_sig_readonly_subtyping_lattice() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let mut sig_of = |is_readonly: bool, is_capturing: bool, is_pure: bool| {
        types.function(FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: number,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: number,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing,
            is_pure,
            is_readonly,
            is_static: false,
        })
    };

    let capturing = sig_of(false, true, false);
    let readonly_capturing = sig_of(true, true, false);
    let readonly_free = sig_of(true, false, false);

    assert!(!types.equals(readonly_capturing, capturing));

    // readonly <: mutable-capable; readonly is orthogonal to capture and pure
    assert!(types.is_assignable(readonly_capturing, capturing));
    assert!(!types.is_assignable(capturing, readonly_capturing));
    assert!(types.is_assignable(readonly_free, readonly_capturing));
    assert!(types.is_assignable(readonly_free, capturing));
    assert!(!types.is_assignable(readonly_capturing, readonly_free));
}

#[test]
fn func_sig_static_defaults_when_missing_from_named_snapshot() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let sig = FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret: number,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: true,
    };
    let mut value = serde_json::to_value(&sig).unwrap();
    assert!(
        serde_json::from_value::<FuncSig>(value.clone())
            .unwrap()
            .is_static
    );
    value.as_object_mut().unwrap().remove("is_static");
    assert!(!serde_json::from_value::<FuncSig>(value).unwrap().is_static);
}

#[test]
fn func_sig_static_subtyping_lattice() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let mut sig_of = |is_capturing: bool, is_pure: bool, is_static: bool| {
        types.function(FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: number,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret: number,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing,
            is_pure,
            is_readonly: false,
            is_static,
        })
    };

    let plain = sig_of(false, false, false);
    let capturing = sig_of(true, false, false);
    let static_only = sig_of(false, false, true);
    let pure_only = sig_of(false, true, false);
    let pure_static = sig_of(false, true, true);

    assert!(!types.equals(static_only, plain));
    assert!(!types.equals(pure_static, pure_only));
    assert!(!types.equals(pure_static, static_only));

    // static <: allocating; orthogonal to pure and capture-free
    assert!(types.is_assignable(static_only, plain));
    assert!(types.is_assignable(static_only, capturing));
    assert!(!types.is_assignable(plain, static_only));
    assert!(!types.is_assignable(capturing, static_only));

    assert!(types.is_assignable(pure_static, pure_only));
    assert!(types.is_assignable(pure_static, static_only));
    assert!(types.is_assignable(pure_static, plain));
    assert!(!types.is_assignable(pure_only, pure_static));
    assert!(!types.is_assignable(static_only, pure_static));
    assert!(!types.is_assignable(pure_only, static_only));
    assert!(!types.is_assignable(static_only, pure_only));
}

#[test]
fn func_subtyping_qualifiers_do_not_hide_signature_mismatches() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let mut sig = |param, ret, is_capturing| {
        types.function(FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: param,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        })
    };
    let capture_free = sig(number, number, false);
    let capturing = sig(number, number, true);
    let different_param = sig(text, number, true);
    let different_return = sig(number, text, true);

    assert!(types.is_assignable(capture_free, capturing));
    assert!(!types.is_assignable(capturing, capture_free));
    assert!(!types.is_assignable(capture_free, different_param));
    assert!(!types.is_assignable(capture_free, different_return));
}

// --- Direct behavior coverage for type-table helpers with boundary paths ---

#[test]
fn record_holes_struct_lookup_and_unit_tuple_helpers() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let struct_id = types.intern(Type::Struct(DefId(900)));
    assert_eq!(types.find_struct(DefId(900)), Some(struct_id));
    assert_eq!(types.find_struct(DefId(901)), None);

    assert_eq!(types.find_tuple(&[]), None);
    let unit = types.unit();
    assert!(matches!(types.get(unit), Type::Tuple(elements) if elements.is_empty()));
    assert_eq!(types.find_tuple(&[]), Some(unit));
    assert_eq!(types.unit(), unit, "unit is reused once interned");

    let pair = types.tuple(vec![number, struct_id]);
    assert_eq!(types.find_tuple(&[number, struct_id]), Some(pair));
    assert_eq!(types.find_tuple(&[struct_id, number]), None);

    let hole = types.intern(Type::Infer(InferVar(44)));
    let other_hole = types.intern(Type::Infer(InferVar(45)));
    let union_hole = types.intern(Type::InferUnion(InferVar(44)));
    assert!(!types.is_default_record_hole(hole));
    types.mark_default_record_hole(InferVar(44));
    assert!(types.is_default_record_hole(hole));
    assert!(!types.is_default_record_hole(other_hole));
    assert!(
        !types.is_default_record_hole(union_hole),
        "the default-record marker applies only to an Infer hole"
    );

    assert_eq!(types.fresh_index_infer_var(), crate::index::IndexVar(0));
    assert_eq!(types.fresh_index_infer_var(), crate::index::IndexVar(1));
}

#[test]
fn ranged_array_constructor_normalizes_the_unbounded_and_capacity_edges() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let unbounded = types.ranged_array(text, 0, None);
    assert!(matches!(types.get(unbounded), Type::Array(element) if *element == text));

    let explicit_capacity = types.intern_index(IndexExpr::Literal(4));
    let zero_to_four = types.ranged_array(text, 0, Some(4));
    let bounded = types.bounded_array(text, explicit_capacity);
    assert!(matches!(types.get(zero_to_four), Type::BoundedArray { .. }));
    assert!(types.equals(zero_to_four, bounded));

    let positive_minimum = types.ranged_array(text, 2, None);
    let finite_range = types.ranged_array(text, 2, Some(9));
    assert!(matches!(
        types.get(positive_minimum),
        Type::RangedArray { element, min: 2, max: None } if *element == text
    ));
    assert!(matches!(
        types.get(finite_range),
        Type::RangedArray { element, min: 2, max: Some(9) } if *element == text
    ));
    assert!(!types.equals(positive_minimum, finite_range));
}

#[test]
fn ranged_integer_constructors_normalize_full_widths_and_find_the_base() {
    let mut types = TypeTable::new();
    let signed_trapping_base = types.ranged_int(IntPolicy::Trapping, NumericWidth::I8, -128, 127);
    let unsigned_wrapping_base = types.ranged_int(IntPolicy::Wrapping, NumericWidth::U8, 0, 255);
    let unsigned_saturating_base =
        types.ranged_int(IntPolicy::Saturating, NumericWidth::U8, 0, 255);
    assert!(matches!(
        types.get(signed_trapping_base),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8)
    ));
    assert!(matches!(
        types.get(unsigned_wrapping_base),
        Type::ModularWord(NumericWidth::U8)
    ));
    assert!(matches!(
        types.get(unsigned_saturating_base),
        Type::SaturatingWord(NumericWidth::U8)
    ));
    assert_eq!(types.ranged_int_parts(signed_trapping_base), None);

    let narrow = types.ranged_int(IntPolicy::Trapping, NumericWidth::I8, -5, 7);
    let alias = types.intern(Type::Alias(DefId(902), narrow));
    assert_eq!(
        types.ranged_int_parts(narrow),
        Some((IntPolicy::Trapping, NumericWidth::I8, -5, 7))
    );
    assert_eq!(
        types.ranged_int_parts(alias),
        types.ranged_int_parts(narrow)
    );
    assert_eq!(types.ranged_int_base_existing(narrow), signed_trapping_base);
    assert_eq!(types.ranged_int_base_existing(alias), signed_trapping_base);
    assert_eq!(types.ranged_int_base(narrow), signed_trapping_base);
    assert_eq!(types.ranged_int_base(alias), signed_trapping_base);
    assert_eq!(
        types.ranged_int_base_existing(signed_trapping_base),
        signed_trapping_base
    );

    let wrapped_narrow = types.ranged_int(IntPolicy::Wrapping, NumericWidth::U8, 2, 20);
    let saturated_narrow = types.ranged_int(IntPolicy::Saturating, NumericWidth::U8, 2, 20);
    assert!(matches!(
        types.get(types.ranged_int_base_existing(wrapped_narrow)),
        Type::ModularWord(NumericWidth::U8)
    ));
    assert!(matches!(
        types.get(types.ranged_int_base_existing(saturated_narrow)),
        Type::SaturatingWord(NumericWidth::U8)
    ));
}

#[test]
fn indexed_type_equality_compares_expression_structure_recursively() {
    let mut types = TypeTable::new();
    let literal_a = types.intern_index(IndexExpr::Literal(8));
    let literal_b = types.intern_index(IndexExpr::Literal(8));
    let literal_other = types.intern_index(IndexExpr::Literal(9));
    let parameter_a = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(70)));
    let parameter_b = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(70)));
    let parameter_other = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(71)));
    assert!(types.index_equals(literal_a, literal_b));
    assert!(!types.index_equals(literal_a, literal_other));
    assert!(types.index_equals(parameter_a, parameter_b));
    assert!(!types.index_equals(parameter_a, parameter_other));

    let runtime_a = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
        parameter: 2,
    }));
    let runtime_b = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
        parameter: 2,
    }));
    let runtime_other = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarParameter {
        parameter: 3,
    }));
    assert!(types.index_equals(runtime_a, runtime_b));
    assert!(!types.index_equals(runtime_a, runtime_other));

    let affine_a = types.intern_index(IndexExpr::Affine {
        base: parameter_a,
        offset: -1,
    });
    let affine_b = types.intern_index(IndexExpr::Affine {
        base: parameter_b,
        offset: -1,
    });
    let affine_other = types.intern_index(IndexExpr::Affine {
        base: parameter_b,
        offset: 1,
    });
    assert!(types.index_equals(affine_a, affine_b));
    assert!(!types.index_equals(affine_a, affine_other));
    let divide_a = types.intern_index(IndexExpr::Divide {
        numerator: literal_a,
        divisor: 2,
    });
    let divide_b = types.intern_index(IndexExpr::Divide {
        numerator: literal_b,
        divisor: 2,
    });
    let divide_other = types.intern_index(IndexExpr::Divide {
        numerator: literal_b,
        divisor: 4,
    });
    assert!(types.index_equals(divide_a, divide_b));
    assert!(!types.index_equals(divide_a, divide_other));

    let infer_a = types.intern_index(IndexExpr::Infer(crate::index::IndexVar(5)));
    let infer_b = types.intern_index(IndexExpr::Infer(crate::index::IndexVar(5)));
    let infer_other = types.intern_index(IndexExpr::Infer(crate::index::IndexVar(6)));
    let unspecified_a = types.intern_index(IndexExpr::Unspecified);
    let unspecified_b = types.intern_index(IndexExpr::Unspecified);
    assert!(types.index_equals(infer_a, infer_b));
    assert!(!types.index_equals(infer_a, infer_other));
    assert!(types.index_equals(unspecified_a, unspecified_b));
    assert!(!types.index_equals(unspecified_a, literal_a));

    let tuple_a = types.intern_index(IndexExpr::Tuple(vec![literal_a, affine_a]));
    let tuple_b = types.intern_index(IndexExpr::Tuple(vec![literal_b, affine_b]));
    let tuple_reordered = types.intern_index(IndexExpr::Tuple(vec![affine_b, literal_b]));
    let tuple_short = types.intern_index(IndexExpr::Tuple(vec![literal_b]));
    assert!(types.index_equals(tuple_a, tuple_b));
    assert!(!types.index_equals(tuple_a, tuple_reordered));
    assert!(!types.index_equals(tuple_a, tuple_short));
    assert!(!types.index_equals(tuple_a, parameter_a));
}

#[test]
fn type_family_predicates_accept_only_the_documented_shapes() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let decimal = types.primitive(Primitive::Decimal);
    let float = types.primitive(Primitive::Float);
    let instans = types.primitive(Primitive::Instant);
    let i32 = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u32 = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let sized_instans = types.sized_instans(InstansPrecision::Millis);

    for accepted in [number, decimal, instans, i32, u32, i64, sized_instans] {
        assert!(is_intervallum_bound_type(&types, accepted), "{accepted:?}");
    }
    for rejected in [float, types.primitive(Primitive::String)] {
        assert!(!is_intervallum_bound_type(&types, rejected), "{rejected:?}");
    }
    assert!(is_atomic_element_type(&types, i32));
    assert!(is_atomic_element_type(&types, u32));
    for rejected in [number, i64, float, sized_instans] {
        assert!(!is_atomic_element_type(&types, rejected), "{rejected:?}");
    }

    assert_eq!(types.first_saturating_word_width(), None);
    let _first = types.intern(Type::SaturatingWord(NumericWidth::U16));
    let _later = types.intern(Type::SaturatingWord(NumericWidth::I32));
    assert_eq!(types.first_saturating_word_width(), Some(NumericWidth::U16));
    let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot");
    assert_eq!(
        restored.first_saturating_word_width(),
        Some(NumericWidth::U16)
    );
}

#[test]
fn attention_policy_words_are_exact_and_locale_independent() {
    use crate::BuiltinAttentionPolicy;

    assert_eq!(
        BuiltinAttentionPolicy::from_name("full"),
        Some(BuiltinAttentionPolicy::Full)
    );
    assert_eq!(
        BuiltinAttentionPolicy::from_name("causal"),
        Some(BuiltinAttentionPolicy::Causal)
    );
    for unknown in ["", "Full", "CAUSAL", "causal ", "plena"] {
        assert_eq!(BuiltinAttentionPolicy::from_name(unknown), None);
    }
}

#[test]
fn policy_spellings_keep_english_words_and_latin_identities_distinct() {
    assert_eq!(IntPolicy::Trapping.word(), "trapping");
    assert_eq!(IntPolicy::Wrapping.word(), "wrapping");
    assert_eq!(IntPolicy::Saturating.word(), "saturating");
    assert_eq!(IntPolicy::Trapping.latin(), "exactus");
    assert_eq!(IntPolicy::Wrapping.latin(), "modulus");
    assert_eq!(IntPolicy::Saturating.latin(), "saturatus");

    for policy in BuiltinTensorEdgePolicy::ALL {
        assert_eq!(
            BuiltinTensorEdgePolicy::from_latin(policy.latin()),
            Some(policy)
        );
    }
    assert_eq!(BuiltinTensorEdgePolicy::from_latin("clamp"), None);
}

#[test]
fn bounded_length_index_is_unknown_but_structurally_distinct() {
    let mut types = TypeTable::new();
    let bounded = types.intern_index(IndexExpr::LengthRange {
        min: 1,
        max: None,
        inclusive: true,
    });
    assert_eq!(evaluate_index_dimension(bounded, &types), Ok(None));

    let wildcard_var_a = types.fresh_index_infer_var();
    let wildcard_a = types.intern_index(IndexExpr::Infer(wildcard_var_a));
    let wildcard_var_b = types.fresh_index_infer_var();
    let wildcard_b = types.intern_index(IndexExpr::Infer(wildcard_var_b));
    let bounded_shape = types.intern_index(IndexExpr::Tuple(vec![wildcard_a, bounded]));
    let unknown_shape = types.intern_index(IndexExpr::Tuple(vec![wildcard_b, wildcard_a]));
    assert_ne!(
        types.get_index(bounded_shape),
        types.get_index(unknown_shape)
    );
}

#[test]
fn bounded_buffer_variants_are_classified() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let cap = types.intern_index(IndexExpr::Literal(4));
    let bounded_array = types.bounded_array(int, cap);
    let ranged_array = types.ranged_array(int, 1, Some(9));
    let bounded_octeti = types.bounded_octeti(cap);
    let bounded_textus = types.bounded_textus(cap);
    let bounded_ascii = types.bounded_ascii(cap);
    let bounded_queue = types.bounded_queue(int, cap);
    let bounded_stack = types.bounded_stack(int, cap);
    assert!(types.is_bounded_buffer(bounded_array));
    assert!(types.is_bounded_buffer(ranged_array));
    assert!(types.is_bounded_buffer(bounded_octeti));
    assert!(!types.is_bounded_buffer(bounded_textus));
    assert!(!types.is_bounded_buffer(bounded_ascii));
    assert!(types.is_bounded_buffer(bounded_queue));
    assert!(types.is_bounded_buffer(bounded_stack));
    // The length-range arguments must really intern a `RangedArray`, not
    // sugar for one of the other heads.
    let ranged_min = types.ranged_array(int, 2, None);
    assert!(matches!(types.get(ranged_min), Type::RangedArray { .. }));
    assert!(!types.is_bounded_buffer(ranged_min));
}

#[test]
fn bounded_buffer_peels_an_alias_and_one_access_marker() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let cap = types.intern_index(IndexExpr::Literal(4));
    let bounded_queue = types.bounded_queue(int, cap);
    let alias = types.intern(Type::Alias(DefId(701), bounded_queue));
    assert!(types.is_bounded_buffer(alias));
    let ref_view = types.reference(SemanticMutability::Immutable, bounded_queue);
    assert!(types.is_bounded_buffer(ref_view));
    let marked = types.reference(SemanticMutability::Immutable, bounded_queue);
    let alias_through_marker = types.intern(Type::Alias(DefId(702), marked));
    assert!(types.is_bounded_buffer(alias_through_marker));
    let marked_alias = types.reference(SemanticMutability::Immutable, alias);
    assert!(types.is_bounded_buffer(marked_alias));

    let unbounded_queue = types.queue(int);
    let unbounded_alias = types.intern(Type::Alias(DefId(703), unbounded_queue));
    let marked_unbounded = types.reference(SemanticMutability::Immutable, unbounded_alias);
    assert!(!types.is_bounded_buffer(marked_unbounded));
}

#[test]
fn unbounded_and_scalar_types_are_not_bounded_buffers() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let array = types.array(int);
    let queue = types.queue(int);
    let stack = types.stack(int);
    let textus = types.primitive(Primitive::String);
    let vector = types.vector_with_width(f32_ty, dim4);
    let map = types.map(int, int);
    assert!(!types.is_bounded_buffer(array));
    assert!(!types.is_bounded_buffer(queue));
    assert!(!types.is_bounded_buffer(stack));
    assert!(!types.is_bounded_buffer(textus));
    assert!(!types.is_bounded_buffer(int));
    assert!(!types.is_bounded_buffer(vector));
    assert!(!types.is_bounded_buffer(map));
}

#[test]
fn numeric_constraint_width_constant_members() {
    use TypeParamConstraint as C;

    for constraint in [C::Signed, C::Unsigned, C::Float] {
        assert!(constraint.supports_width_constant("MIN"));
        assert!(constraint.supports_width_constant("MAX"));
        assert!(!constraint.supports_width_constant("FOO"));
        assert!(!constraint.supports_width_constant("max"));
    }
    assert!(!C::Signed.supports_width_constant("NAN"));
    assert!(!C::Unsigned.supports_width_constant("NAN"));
    assert!(C::Float.supports_width_constant("NAN"));
    for constraint in [C::Any, C::Bits, C::Word, C::Page, C::OneOf(vec![])] {
        assert!(!constraint.supports_width_constant("MAX"));
    }
}

#[test]
fn parameterized_bits_widths_masks_ordering_and_symbolic_linear_equality() {
    use crate::{BitsWidth, IndexExpr, Type, add_index_terms, index_terms_linear_equal};

    assert_eq!(BitsWidth::from_bits(0), None);
    assert_eq!(BitsWidth::from_bits(65), Some(BitsWidth::Width(65)));
    assert_eq!(BitsWidth::from_bits(128), Some(BitsWidth::Width(128)));
    assert_eq!(BitsWidth::from_bits(256), Some(BitsWidth::Width(256)));
    assert_eq!(BitsWidth::from_bits(512), Some(BitsWidth::Width(512)));
    assert_eq!(BitsWidth::from_bits(65535), Some(BitsWidth::Width(65535)));
    assert_eq!(BitsWidth::from_marker("b128"), Some(BitsWidth::Width(128)));
    assert_eq!(BitsWidth::from_marker("b256"), Some(BitsWidth::Width(256)));
    assert_eq!(BitsWidth::from_marker("b512"), Some(BitsWidth::Width(512)));
    assert_eq!(BitsWidth::Width(128).faber_marker(), "b128");
    assert_eq!(BitsWidth::Width(256).faber_marker(), "b256");
    assert_eq!(BitsWidth::Width(512).faber_marker(), "b512");
    assert_eq!(BitsWidth::Width(1024).faber_marker(), "bits[1024]");
    assert_eq!(BitsWidth::from_bits(1), Some(BitsWidth::Width(1)));
    assert_eq!(BitsWidth::from_bits(4), Some(BitsWidth::Width(4)));
    assert_eq!(BitsWidth::from_bits(8), Some(BitsWidth::B8));
    assert_eq!(BitsWidth::from_bits(16), Some(BitsWidth::B16));
    assert_eq!(BitsWidth::from_bits(32), Some(BitsWidth::B32));
    assert_eq!(BitsWidth::from_bits(63), Some(BitsWidth::Width(63)));
    assert_eq!(BitsWidth::from_bits(64), Some(BitsWidth::B64));

    assert_eq!(BitsWidth::Width(1).mask_u64(), 1);
    assert_eq!(BitsWidth::Width(4).mask_u64(), 0x0f);
    assert_eq!(BitsWidth::Width(6).mask_u64(), 0x3f);
    assert_eq!(BitsWidth::Width(63).mask_u64(), (1u64 << 63) - 1);
    assert_eq!(BitsWidth::Width(63).mask_i64(), i64::MAX);
    assert_eq!(BitsWidth::B64.mask_u64(), u64::MAX);
    assert_eq!(BitsWidth::B64.mask_i64(), -1);

    assert_eq!(BitsWidth::Width(4).faber_marker(), "bits[4]");
    assert_eq!(BitsWidth::B8.faber_marker(), "b8");
    assert_eq!(BitsWidth::B64.faber_marker(), "b64");

    assert!(BitsWidth::Width(1) < BitsWidth::Width(4));
    assert!(BitsWidth::Width(4) < BitsWidth::B8);
    assert!(BitsWidth::B8 < BitsWidth::Width(12));
    assert!(BitsWidth::Width(12) < BitsWidth::B16);
    assert!(BitsWidth::B16 < BitsWidth::B32);
    assert!(BitsWidth::B32 < BitsWidth::Width(63));
    assert!(BitsWidth::Width(63) < BitsWidth::B64);

    let mut types = TypeTable::new();
    let s = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(1)));
    let e = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(2)));
    let m = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(3)));
    let lit1 = types.intern_index(IndexExpr::Literal(1));
    let lit2 = types.intern_index(IndexExpr::Literal(2));

    // Concrete arithmetic folds to concrete `Type::Bits`.
    let sum_1_2 = add_index_terms(&mut types, lit1, lit2).expect("1 + 2");
    let sum_4 = add_index_terms(&mut types, sum_1_2, lit1).expect("3 + 1");
    let concrete_4 = types.symbolic_bits(sum_4);
    assert_eq!(types.get(concrete_4), &Type::Bits(BitsWidth::Width(4)));
    assert_eq!(types.first_non_byte_bits(), Some(BitsWidth::Width(4)));

    // Symbolic sums canonicalize by linear equality (`S + E + M == M + E + S`).
    let se = add_index_terms(&mut types, s, e).expect("S + E");
    let sem = add_index_terms(&mut types, se, m).expect("S + E + M");
    let me = add_index_terms(&mut types, m, e).expect("M + E");
    let mes = add_index_terms(&mut types, me, s).expect("M + E + S");
    let em = add_index_terms(&mut types, e, m).expect("E + M");
    assert!(index_terms_linear_equal(sem, mes, &types));
    assert!(!index_terms_linear_equal(sem, em, &types));

    let sym_sem = types.symbolic_bits(sem);
    let sym_mes = types.symbolic_bits(mes);
    assert!(types.equals(sym_sem, sym_mes));
    assert!(types.is_assignable(sym_sem, sym_mes));

    // Snapshot preserves authored non-byte bits and symbolic bits.
    let restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot restores");
    assert_eq!(restored.get(concrete_4), &Type::Bits(BitsWidth::Width(4)));
    assert_eq!(restored.first_non_byte_bits(), Some(BitsWidth::Width(4)));
    assert_eq!(restored.get(sym_sem), &Type::SymbolicBits { width: sem });
}

#[test]
fn page_block_carrier_authorship_survives_snapshot_and_deduplication() {
    for authored_first in [false, true] {
        let mut types = TypeTable::new();
        if authored_first {
            types.bits(BitsWidth::Width(1024));
        }
        let carrier = types.page_block_carrier();
        assert_eq!(types.authored_page_width(), authored_first);
        let mut restored = TypeTable::from_snapshot(types.snapshot()).expect("snapshot");
        assert_eq!(restored.authored_page_width(), authored_first);
        assert_eq!(restored.bits(BitsWidth::Width(1024)), carrier);
        assert!(restored.authored_page_width());
    }
}

#[test]
fn snapshot_parts_round_trip() {
    let mut table = TypeTable::new();
    table.bits(BitsWidth::B8);
    table.bits(BitsWidth::Width(1024));
    let shape = table.unspecified_shape();
    table.fresh_index_infer_var();
    let snapshot = table.snapshot();
    assert_eq!(snapshot.authored_bits(), 1 << 7);
    assert!(snapshot.authored_page_width());
    assert_eq!(snapshot.unspecified_shape(), Some(shape));
    assert_eq!(snapshot.next_index_var(), 1);
    let reconstructed = TypeTableSnapshot::from_parts(
        snapshot.types().to_vec(),
        snapshot.indices().to_vec(),
        snapshot.unspecified_shape(),
        snapshot.next_index_var(),
        snapshot.authored_bits(),
        snapshot.authored_page_width(),
    );
    assert_eq!(snapshot, reconstructed);
    assert_eq!(
        TypeTable::from_snapshot(reconstructed).unwrap().snapshot(),
        snapshot
    );
}

#[test]
fn authored_over_128_int_provenance_survives_deduplication_and_snapshots() {
    let mut types = TypeTable::new();
    let inferred = NumericWidth::UnsignedBits(256);
    types.inferred_int(inferred);
    types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
    assert_eq!(types.first_authored_over_128_int(), None);
    let json = serde_json::to_value(types.snapshot()).unwrap();
    let restored = TypeTable::from_snapshot(serde_json::from_value(json.clone()).unwrap()).unwrap();
    assert_eq!(restored.first_authored_over_128_int(), None);
    let mut old = json;
    old.as_object_mut().unwrap().remove("authored_over_128_int");
    let restored = TypeTable::from_snapshot(serde_json::from_value(old).unwrap()).unwrap();
    assert_eq!(restored.first_authored_over_128_int(), Some(inferred));
    types.sized_numeric(Primitive::Int, inferred);
    assert_eq!(types.first_authored_over_128_int(), Some(inferred));
    let json = serde_json::to_string(&types.snapshot()).unwrap();
    let restored = TypeTable::from_snapshot(serde_json::from_str(&json).unwrap()).unwrap();
    assert_eq!(restored.first_authored_over_128_int(), Some(inferred));
    let mut corrupt: serde_json::Value = serde_json::from_str(&json).unwrap();
    corrupt["authored_over_128_int"]["first"] =
        serde_json::to_value(NumericWidth::SignedBits(128)).unwrap();
    assert!(TypeTable::from_snapshot(serde_json::from_value(corrupt).unwrap()).is_err());
}

#[test]
fn promise_empty_error_is_canonical_but_empty_success_is_not() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let never = types.primitive(Primitive::Never);
    let text = types.primitive(Primitive::String);
    let alias = types.intern(Type::Alias(DefId(12345), never));
    let infallible = types.promissum(number);
    assert_eq!(types.promissum_failable(number, never), infallible);
    assert_eq!(types.promissum_failable(number, alias), infallible);
    let empty_success = types.promissum(never);
    assert!(matches!(types.get(empty_success), Type::Promise(inner) if *inner == never));
    let failable = types.promissum_failable(never, text);
    assert!(
        matches!(types.get(failable), Type::PromiseFailable(ok, err) if *ok == never && *err == text)
    );
}

#[test]
fn heap_type_identity_is_invariant_in_all_three_components() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let one = types.intern_index(IndexExpr::Literal(1));
    let asc = HeapDirection::Ascending;
    let desc = HeapDirection::Descending;
    let default = CollectionKind::Heap.lower(&mut types, &[int]);
    assert_eq!(default, types.heap(int, None, asc));
    let bound = types.heap(int, Some(zero), asc);
    for other in [
        types.heap(int, Some(zero), desc),
        types.heap(int, Some(one), asc),
        types.heap(text, Some(zero), asc),
        default,
    ] {
        assert!(!types.equals(bound, other));
        assert!(!types.is_assignable(bound, other));
        assert!(!types.is_assignable(other, bound));
    }
    let descending = types.heap(int, None, desc);
    assert!(!types.equals(default, descending));
}
