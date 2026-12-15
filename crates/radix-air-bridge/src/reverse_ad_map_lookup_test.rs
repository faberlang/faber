//! BO-M-4 U3: O(1) `MatMul` transpose-type map lookup regression tests.
//!
//! The `MatMul` VJP arm resolves each operand's transposed type through the
//! `(operand_ty → transposed_ty)` map returned by
//! [`super::ensure_matmul_transpose_types`] and threaded into
//! [`super::transform_reverse_ad`] (D-BO-M-4-1). The O(T) whole-`TypeTable`
//! scan (`transpose_tensor_type`) is deleted — the map is the only resolution
//! path. These tests assert the map path directly:
//!
//! 1. the map carries exactly the pre-interned `(operand_ty → transposed_ty)`
//!    pairs for every `MatMul` operand, and the values are table types with
//!    the swapped shape;
//! 2. the transform consumes the map and emits `Transpose` bindings typed
//!    exactly as the map specifies (rectangular shapes whose transposes
//!    appear nowhere else in the table);
//! 3. an empty map fails closed with `TypeAbsent` /
//!    `reverse_ad_missing_transpose_type` — proving no scan fallback remains.

use crate::test_support::{make_matmul_primal, setup_matmul_types};
use handroll::FxHashMap;
use radix_air::reverse_ad::ReverseAdError;
use radix_air::{AirExpr, AirNameAllocator, AirTensorOp, validate_program};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Type, TypeId, TypeTable};

/// The concrete literal dims of a rank-2 tensor type, in order.
fn tensor_dims(types: &TypeTable, ty: TypeId) -> Vec<u64> {
    let Type::Tensor(_, shape_id) = types.get(ty) else {
        panic!("expected tensor type");
    };
    let IndexExpr::Tuple(dims) = types.get_index(*shape_id) else {
        panic!("expected tuple shape");
    };
    dims.iter()
        .map(|d| match types.get_index(*d) {
            IndexExpr::Literal(v) => *v,
            _ => panic!("expected literal dim"),
        })
        .collect()
}

/// U3-① — the producer returns a map that carries exactly the
/// `(operand_ty → transposed_ty)` pairs for every `MatMul` operand, and the
/// values are table types structurally carrying the swapped dims under the
/// same element type.
#[test]
fn test_matmul_transpose_map_contains_all_operands() {
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_types(2, 3, 4);
    let primal = make_matmul_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);

    let map = radix_air::reverse_ad::ensure_matmul_transpose_types(&primal, &mut types);

    assert_eq!(map.len(), 2, "one entry per MatMul operand, and only those");

    let lhs_transposed = *map
        .get(&lhs_ty)
        .expect("map must carry lhs [2,3] → transposed [3,2]");
    let rhs_transposed = *map
        .get(&rhs_ty)
        .expect("map must carry rhs [3,4] → transposed [4,3]");

    assert_eq!(tensor_dims(&types, lhs_transposed), vec![3, 2]);
    assert_eq!(tensor_dims(&types, rhs_transposed), vec![4, 3]);

    let f32_id = types.primitive(radix_types::Primitive::Float);
    assert_eq!(
        *match types.get(lhs_transposed) {
            Type::Tensor(elem, _) => elem,
            _ => panic!("lhs transposed must be a tensor"),
        },
        f32_id,
        "lhs transpose must keep the element type"
    );
    assert_ne!(
        lhs_transposed, rhs_transposed,
        "the two operands transpose to different types"
    );
}

/// U3-② — the transform consumes the map and emits `Transpose` bindings
/// typed exactly as the map specifies; the companion validates and lowers.
#[test]
fn test_transform_resolves_transposed_types_via_map() {
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_types(2, 3, 4);
    let primal = make_matmul_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);

    let map = radix_air::reverse_ad::ensure_matmul_transpose_types(&primal, &mut types);
    let lhs_transposed = *map.get(&lhs_ty).unwrap();
    let rhs_transposed = *map.get(&rhs_ty).unwrap();

    let mut names = AirNameAllocator::new();
    let companion = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &map,
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("MatMul VJP with the O(1) map must succeed");

    // The companion must contain exactly the two Transpose bindings the map
    // specified (same TypeIds, since the transform copies the map values).
    let transpose_tys: Vec<TypeId> = companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Transpose,
                ..
            } => Some(b.ty),
            _ => None,
        })
        .collect();

    assert_eq!(transpose_tys.len(), 2, "expected two Transpose bindings");
    assert!(
        transpose_tys.contains(&lhs_transposed),
        "one Transpose must produce the lhs transpose [3,2] (map value {lhs_transposed:?}), got {transpose_tys:?}"
    );
    assert!(
        transpose_tys.contains(&rhs_transposed),
        "one Transpose must produce the rhs transpose [4,3] (map value {rhs_transposed:?}), got {transpose_tys:?}"
    );

    // The generated companion is valid AIR and re-lowers to MIR.
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&program).expect("companion must pass AIR validation");
    let _mir = crate::to_mir_program(&program, &crate::AirToMirContext::new())
        .expect("companion must re-lower to MIR");
}

/// U3-③ — with an empty map the walk fails closed on `TypeAbsent` with the
/// unchanged `reverse_ad_missing_transpose_type` issue: the O(T) scan is
/// gone and the map is the only resolution path.
#[test]
fn test_empty_map_fails_closed_missing_type() {
    let (types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_types(2, 3, 4);
    let primal = make_matmul_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);

    let mut names = AirNameAllocator::new();
    let result = radix_air::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );

    let errors = result.expect_err("empty map must fail closed");
    let missing = errors.iter().find(|e| {
        matches!(
            e,
            ReverseAdError::TypeAbsent {
                issue: "reverse_ad_missing_transpose_type",
                ..
            }
        )
    });
    assert!(
        missing.is_some(),
        "expected TypeAbsent with issue 'reverse_ad_missing_transpose_type', got {errors:?}"
    );
}
