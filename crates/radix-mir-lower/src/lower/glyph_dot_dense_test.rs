#![cfg(feature = "private-tests")]
//! Source-to-MIR coverage for mixed `f16`/`bf16` with `f32` dense `⋅` contractions.

use super::byte_slice_view_pipeline_test::with_lowered_case;
use radix_mir::{MirBinOp, MirIntrinsic, MirStatementKind, MirValueKind};
use radix_types::{NumericWidth, Primitive, Type};

fn is_float_width(types: &radix_types::TypeTable, ty: radix_types::TypeId, width: NumericWidth) -> bool {
    matches!(types.get(ty), Type::SizedNumeric(Primitive::Float, found) if *found == width)
}

#[test]
fn glyph_dot_dense_mixed_narrow_promotes_only_narrow_operands() {
    let cases = [
        // (source, narrow_width, expected_converts, expected_muls, expected_adds)
        (
            "fn f(matrix<f16, [2, 3]> a, matrix<f32, [3, 2]> b) → matrix<f32, [2, 2]> { return a ⋅ b }\nmain {}",
            NumericWidth::F16,
            12,
            12,
            8,
        ),
        (
            "fn f(matrix<f32, [2, 3]> a, matrix<f16, [3, 2]> b) → matrix<f32, [2, 2]> { return a ⋅ b }\nmain {}",
            NumericWidth::F16,
            12,
            12,
            8,
        ),
        (
            "fn f(matrix<bf16, [2, 3]> a, matrix<f32, [3, 2]> b) → matrix<f32, [2, 2]> { return a ⋅ b }\nmain {}",
            NumericWidth::BF16,
            12,
            12,
            8,
        ),
        (
            "fn f(matrix<f32, [2, 3]> a, matrix<bf16, [3, 2]> b) → matrix<f32, [2, 2]> { return a ⋅ b }\nmain {}",
            NumericWidth::BF16,
            12,
            12,
            8,
        ),
        (
            "fn f(matrix<f16, [2, 3]> m, vector<f32, [3]> v) → vector<f32, [2]> { return m ⋅ v }\nmain {}",
            NumericWidth::F16,
            6,
            6,
            4,
        ),
        (
            "fn f(matrix<f32, [2, 3]> m, vector<f16, [3]> v) → vector<f32, [2]> { return m ⋅ v }\nmain {}",
            NumericWidth::F16,
            6,
            6,
            4,
        ),
        (
            "fn f(matrix<bf16, [2, 3]> m, vector<f32, [3]> v) → vector<f32, [2]> { return m ⋅ v }\nmain {}",
            NumericWidth::BF16,
            6,
            6,
            4,
        ),
        (
            "fn f(matrix<f32, [2, 3]> m, vector<bf16, [3]> v) → vector<f32, [2]> { return m ⋅ v }\nmain {}",
            NumericWidth::BF16,
            6,
            6,
            4,
        ),
        (
            "fn f(vector<f16, [3]> v, matrix<f32, [3, 2]> m) → vector<f32, [2]> { return v ⋅ m }\nmain {}",
            NumericWidth::F16,
            6,
            6,
            4,
        ),
        (
            "fn f(vector<f32, [3]> v, matrix<f16, [3, 2]> m) → vector<f32, [2]> { return v ⋅ m }\nmain {}",
            NumericWidth::F16,
            6,
            6,
            4,
        ),
        (
            "fn f(vector<bf16, [3]> v, matrix<f32, [3, 2]> m) → vector<f32, [2]> { return v ⋅ m }\nmain {}",
            NumericWidth::BF16,
            6,
            6,
            4,
        ),
        (
            "fn f(vector<f32, [3]> v, matrix<bf16, [3, 2]> m) → vector<f32, [2]> { return v ⋅ m }\nmain {}",
            NumericWidth::BF16,
            6,
            6,
            4,
        ),
        (
            "fn f(vector<f16, [3]> a, vector<f32, [3]> b) → f32 { return a ⋅ b }\nmain {}",
            NumericWidth::F16,
            3,
            3,
            2,
        ),
        (
            "fn f(vector<f32, [3]> a, vector<bf16, [3]> b) → f32 { return a ⋅ b }\nmain {}",
            NumericWidth::BF16,
            3,
            3,
            2,
        ),
        // Homogeneous forms emit zero conversions.
        (
            "fn f(matrix<f32, [2, 3]> a, matrix<f32, [3, 2]> b) → matrix<f32, [2, 2]> { return a ⋅ b }\nmain {}",
            NumericWidth::F32,
            0,
            12,
            8,
        ),
        (
            "fn f(matrix<f16, [2, 3]> m, vector<f16, [3]> v) → vector<f16, [2]> { return m ⋅ v }\nmain {}",
            NumericWidth::F16,
            0,
            6,
            4,
        ),
        (
            "fn f(vector<bf16, [3]> v, matrix<bf16, [3, 2]> m) → vector<bf16, [2]> { return v ⋅ m }\nmain {}",
            NumericWidth::BF16,
            0,
            6,
            4,
        ),
    ];

    for (source, narrow_width, expected_converts, expected_muls, expected_adds) in cases {
        with_lowered_case(source, "en", false, |program, types| {
            let function = program
                .functions
                .iter()
                .find(|f| {
                    f.blocks.iter().flat_map(|b| &b.statements).any(|s| {
                        matches!(
                            &s.kind,
                            MirStatementKind::Assign { value, .. }
                                if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
                        )
                    })
                })
                .expect("function f lowered with Mul");
            let mut converts = 0usize;
            let mut muls = 0usize;
            let mut adds = 0usize;
            let expected_arith_width = if expected_converts > 0 {
                NumericWidth::F32
            } else {
                narrow_width
            };
            for statement in function.blocks.iter().flat_map(|b| &b.statements) {
                match &statement.kind {
                    MirStatementKind::RuntimeCall { call, .. } => {
                        if let MirIntrinsic::Convert(conv) = &call.intrinsic {
                            converts += 1;
                            assert!(
                                is_float_width(types, conv.source_ty.semantic_id(), narrow_width),
                                "expected convert source {narrow_width:?} in {source}"
                            );
                            assert!(
                                is_float_width(types, conv.target_ty.semantic_id(), NumericWidth::F32),
                                "expected convert target F32 in {source}"
                            );
                        }
                    }
                    MirStatementKind::Assign { value, .. } => {
                        if let MirValueKind::Binary { op, .. } = &value.kind {
                            match op {
                                MirBinOp::Mul => {
                                    muls += 1;
                                    assert!(
                                        is_float_width(types, value.ty.semantic_id(), expected_arith_width),
                                        "expected Mul at {expected_arith_width:?} in {source}"
                                    );
                                }
                                MirBinOp::Add => {
                                    adds += 1;
                                    assert!(
                                        is_float_width(types, value.ty.semantic_id(), expected_arith_width),
                                        "expected Add at {expected_arith_width:?} in {source}"
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(converts, expected_converts, "convert count mismatch for {source}");
            assert_eq!(muls, expected_muls, "mul count mismatch for {source}");
            assert_eq!(adds, expected_adds, "add count mismatch for {source}");
        });
    }
}
