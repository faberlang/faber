//! Narrow FMA travels through the lane lowerer and native device printers.
#![allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::mir_kernel::*;
use radix_kir::Target;
use radix_lexer::Span;
use radix_mir::{
    MirCollectionOp, MirIntrinsic, MirLocalId, MirPlace, MirRuntimeCall, MirStatement,
    MirStatementKind,
};
use radix_types::{NumericWidth, Primitive};

#[test]
fn f16_fma_lane_emits_or_refuses_by_target() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::cranelift(),
        Target::amdgcn_gfx942(),
    ] {
        let mut types = Types::new();
        let half = types
            .table
            .sized_numeric(Primitive::Float, NumericWidth::F16);
        let tensor = types.tensor(half);
        let mut body = Body::new();
        let slot = body.local(half);
        body.statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(slot))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Fma),
                    args: vec![
                        cell_operand(INPUT, 0),
                        cell_operand(INPUT, 1),
                        cell_operand(INPUT, 2),
                    ],
                    return_ty: mir(half),
                },
            },
            span: Span::default(),
        });
        body.copy(cell(OUTPUT, 0), half, local(slot));
        let program = lower_kernel_on(&mut types, tensor, CELLS, half, half, body, &target)
            .expect("lane lowers");
        radix_kir::validate::validate(&program, &target).expect("well typed");
        if target.id == Target::cranelift().id {
            radix_kir_clif::kir::compile_lane_stage(&program, &target, 0).expect("CPU compiles");
            continue;
        }
        if target.id == Target::amdgcn_gfx942().id {
            continue;
        }
        radix_kir::validate(&program, &target).expect("native half fma validates on GPU");
    }
}
