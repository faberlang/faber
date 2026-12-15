#![cfg(feature = "private-tests")]
//! Source-to-MIR coverage for register determinants.

use super::byte_slice_view_pipeline_test::with_lowered_case;
use radix_mir::{MirBinOp, MirStatementKind, MirValueKind};

#[test]
fn determinant_lowers_supported_sizes_to_scalar_arithmetic() {
    for (n, multiplies, additions) in [(2, 2, 1), (3, 9, 5), (4, 40, 23)] {
        let source = format!("fn determinant(matrix<f32, [{n}, {n}]> m) → f32 {{ return m.det() }}\nmain {{}}");
        with_lowered_case(&source, "en", false, |program, _| {
            let function = program.functions.iter().find(|f| {
                f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind,
                    MirStatementKind::Assign { value, .. } if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })))
            }).expect("determinant function contains arithmetic");
            let ops: Vec<_> = function
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .filter_map(|s| {
                    if let MirStatementKind::Assign { value, .. } = &s.kind {
                        if let MirValueKind::Binary { op, .. } = &value.kind {
                            return Some(*op);
                        }
                    }
                    None
                })
                .collect();
            assert_eq!(ops.iter().filter(|&&op| op == MirBinOp::Mul).count(), multiplies);
            assert_eq!(
                ops.iter()
                    .filter(|&&op| matches!(op, MirBinOp::Add | MirBinOp::Sub))
                    .count(),
                additions
            );
        });
    }
}
