//! Intra-iteration loads through MIR lane lowering.
#[allow(dead_code, reason = "shared test harness")]
mod common;
use common::mir_kernel::*;
use radix_kir::{Expr, KernelTier, Target, types::AccessWidth};
use radix_mir::{MirBinOp, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirProjection};
use radix_types::{NumericWidth, Primitive};

#[test]
fn packed_word_reads_coalesce_through_lane_lowering() {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let int_ty = types.int();
    let tensor = types.tensor(f32_ty);
    let mut body = Body::new();
    let base = body.local(int_ty);
    body.copy(MirPlace::local(MirLocalId(base)), int_ty, int(0));
    let mut vals = Vec::new();
    for i in 0..4 {
        let idx = body.temp(int_ty);
        body.binary(
            MirPlace::temp(radix_mir::MirTempId(idx)),
            int_ty,
            MirBinOp::Add,
            local(base),
            int(i),
        );
        let value = body.temp(f32_ty);
        body.copy(
            MirPlace::temp(radix_mir::MirTempId(value)),
            f32_ty,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(INPUT)),
                projections: vec![MirProjection::ProvenIndex(temp(idx))],
            }),
        );
        vals.push(value);
    }
    for (i, value) in vals.into_iter().enumerate() {
        body.copy(cell(OUTPUT, i as i64), f32_ty, temp(value));
    }
    let program = lower_kernel_on_tier(
        &mut types,
        tensor,
        CELLS,
        f32_ty,
        f32_ty,
        body,
        &Target::metal(),
        KernelTier::Default,
    )
    .unwrap();
    let body = &program.stages[0].kernel().unwrap().body;
    let mut wide = 0;
    radix_kir::for_each_expr_in_block(body, &mut |e| {
        if matches!(
            e,
            Expr::Load {
                width: AccessWidth::W4,
                ..
            }
        ) {
            wide += 1
        }
    });
    assert_eq!(wide, 1, "{body:#?}");
    radix_kir::validate(&program, &Target::metal()).unwrap();
    let input = [0.25_f32, -3.0, 17.0, -0.0, 6.0, 7.0, 8.0, 9.0];
    let bits: Vec<_> = input.iter().map(|v| i64::from(v.to_bits())).collect();
    let result = run_program(
        &program,
        radix_kir::ScalarType::F32,
        &bits,
        radix_kir::ScalarType::F32,
    );
    assert_eq!(&result.out[..4], &bits[..4]);
    assert!(result.fault.is_none());
}

#[test]
fn packed_word_loop_loads_coalesce() {
    let mut types = Types::new();
    let f32_ty = types
        .table
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let int_ty = types.int();
    let flag = types.flag();
    let tensor = types.tensor(f32_ty);
    let mut body = Body::new();
    let word = body.local(int_ty);
    body.copy(MirPlace::local(MirLocalId(word)), int_ty, int(0));
    let header = body.statements.len();
    let cond = body.temp(flag);
    body.binary(
        MirPlace::temp(radix_mir::MirTempId(cond)),
        flag,
        MirBinOp::Lt,
        local(word),
        int(2),
    );
    let loop_body = body.statements.len();
    let base = body.temp(int_ty);
    body.binary(
        MirPlace::temp(radix_mir::MirTempId(base)),
        int_ty,
        MirBinOp::Mul,
        local(word),
        int(4),
    );
    let mut vals = vec![];
    let mut indexes = vec![];
    for i in 0..4 {
        let idx = body.temp(int_ty);
        body.binary(
            MirPlace::temp(radix_mir::MirTempId(idx)),
            int_ty,
            MirBinOp::Add,
            temp(base),
            int(i),
        );
        let value = body.temp(f32_ty);
        body.copy(
            MirPlace::temp(radix_mir::MirTempId(value)),
            f32_ty,
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(INPUT)),
                projections: vec![MirProjection::ProvenIndex(temp(idx))],
            }),
        );
        vals.push(value);
        indexes.push(idx);
    }
    for (idx, value) in indexes.into_iter().zip(vals) {
        body.copy(
            MirPlace {
                base: MirPlaceBase::Local(MirLocalId(OUTPUT)),
                projections: vec![MirProjection::ProvenIndex(temp(idx))],
            },
            f32_ty,
            temp(value),
        );
    }
    let next = body.temp(int_ty);
    body.binary(
        MirPlace::temp(radix_mir::MirTempId(next)),
        int_ty,
        MirBinOp::Add,
        local(word),
        int(1),
    );
    body.copy(MirPlace::local(MirLocalId(word)), int_ty, temp(next));
    let end = body.statements.len();
    body.counted_loop = Some((header, loop_body, end, temp(cond)));
    let program = lower_kernel_on_tier(
        &mut types,
        tensor,
        CELLS,
        f32_ty,
        f32_ty,
        body,
        &Target::metal(),
        KernelTier::Default,
    )
    .unwrap();
    let body = &program.stages[0].kernel().unwrap().body;
    let mut wide = 0;
    radix_kir::for_each_expr_in_block(body, &mut |e| {
        if matches!(
            e,
            Expr::Load {
                width: AccessWidth::W4,
                ..
            }
        ) {
            wide += 1
        }
    });
    assert_eq!(wide, 1, "{body:#?}");
    let input: Vec<i64> = [1.0_f32, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]
        .iter()
        .map(|v| i64::from(v.to_bits()))
        .collect();
    let result = run_program(
        &program,
        radix_kir::ScalarType::F32,
        &input,
        radix_kir::ScalarType::F32,
    );
    assert_eq!(result.fault, None);
    assert_eq!(result.out, input);
}
