//! Internal unit tests for observed-group key/result classification (`#5052`).
//!
//! Verifies that the new observed-key carrier integrates cleanly with
//! `projection_lookup::ResolvedProjection` and rejects unsupported key types
//! without altering legacy `grouped_result_cell` fixed-bucket semantics.

use super::projection_lookup::{ProjectionLookup, ResolvedProjection};
use super::reduction::{
    GroupedResultCarrier, classify_observed_group_key, observed_grouped_result_cell,
};
use super::*;
use radix_lexer::Interner;
use radix_target::Target;
use radix_types::{
    IndexExpr, IntPolicy, NumericWidth, ObservedGroupKeyError, Primitive, SpaceAxisDomain,
    SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateExpr, Type,
};

fn build_checker<'a>(
    types: &'a mut TypeTable,
    resolver: &'a Resolver,
    interner: &'a Interner,
) -> TypeChecker<'a> {
    TypeChecker::new(resolver, types, Some(interner), Target::HirRust)
}

#[test]
fn observed_grouped_result_cell_accepts_non_null_integers_and_preserves_presence_flag() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let resolver = Resolver::new();
    let i64_ty = types.primitive(Primitive::Int);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let checker = build_checker(&mut types, &resolver, &interner);

    let carrier = observed_grouped_result_cell(&checker, i64_ty, u32_ty).expect("observed carrier");
    assert_eq!(
        carrier,
        GroupedResultCarrier::ObservedKeyField {
            key_ty: u32_ty,
            key_width: NumericWidth::U32,
            value_ty: i64_ty,
            presence_tracked: true,
        }
    );
    assert_eq!(
        classify_observed_group_key(&checker, f32_ty),
        Err(ObservedGroupKeyError::NotSupportedInteger)
    );
}

#[test]
fn observed_grouped_result_cell_consumes_projection_lookup_value_type() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let year_sym = interner.intern("year");
    let resolver = Resolver::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let i64_ty = types.primitive(Primitive::Int);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let spec = SpaceDomainSpec {
        space_def_id: DefId(500),
        type_param_names: Vec::new(),
        axes: vec![SpaceAxisSpec {
            def_id: DefId(501),
            origin: None,
            name: year_sym,
            order: 0,
            ty: i32_ty,
            domain: SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Int(2010),
                SpaceAxisValue::Int(2012),
            ]),
            extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: Vec::new(),
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(DefId(500), spec);
    let space_ty = types.intern(Type::Space(DefId(500)));

    let checker = build_checker(&mut types, &resolver, &interner);
    let ProjectionLookup::Resolved(ResolvedProjection { value_ty, .. }) =
        checker.lookup_named_projection(space_ty, year_sym)
    else {
        panic!("expected resolved year axis projection");
    };
    let carrier = observed_grouped_result_cell(&checker, i64_ty, value_ty).expect("year carrier");
    assert_eq!(
        carrier,
        GroupedResultCarrier::ObservedKeyField {
            key_ty: i32_ty,
            key_width: NumericWidth::I32,
            value_ty: i64_ty,
            presence_tracked: true,
        }
    );
}

#[test]
fn observed_grouped_result_cell_refuses_nullable_union_and_non_integer_keys() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let resolver = Resolver::new();
    let i64_ty = types.primitive(Primitive::Int);
    let text_ty = types.primitive(Primitive::String);
    let opt_ty = types.option(i64_ty);
    let union_ty = types.union_absorb_never(vec![i64_ty, text_ty]);
    let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
    let wrapping_ty = types.ranged_int(IntPolicy::Wrapping, NumericWidth::I64, 0, 100);
    let checker = build_checker(&mut types, &resolver, &interner);

    assert_eq!(
        observed_grouped_result_cell(&checker, i64_ty, opt_ty),
        Err(ObservedGroupKeyError::NullableKey)
    );
    assert_eq!(
        observed_grouped_result_cell(&checker, i64_ty, union_ty),
        Err(ObservedGroupKeyError::UnionKey)
    );
    assert_eq!(
        observed_grouped_result_cell(&checker, i64_ty, inf_ty),
        Err(ObservedGroupKeyError::UnboundedInteger)
    );
    assert_eq!(
        observed_grouped_result_cell(&checker, i64_ty, text_ty),
        Err(ObservedGroupKeyError::NotSupportedInteger)
    );
    assert_eq!(
        observed_grouped_result_cell(&checker, i64_ty, wrapping_ty),
        Err(ObservedGroupKeyError::NotSupportedInteger)
    );
}
