//! Tests for `PhysicalOrigin` aliasing provenance and `copy_physical` staging elision.

use crate::aggregate::PhysicalOrigin;
use crate::{lower_program, validate};
use radix_lexer::{Interner, Span};
use radix_lir::{Op, Program, SlotId};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirFunction, MirFunctionId, MirInterner, MirLocal, MirLocalId,
    MirOperand, MirOptionOp, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, ValidatedMir,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::new(0, 0)
}

fn local_place(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: span(),
    }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: span(),
    }
}

fn make_fn(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    return_ty: MirType,
    statements: Vec<MirStatement>,
    terminator: MirTerminatorKind,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![],
        return_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: terminator,
                span: span(),
            },
            span: span(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: span(),
    }
}

fn lower_and_validate(func: MirFunction, types: &TypeTable, interner: &Interner) -> Program {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let mir = ValidatedMir::new(
        MirProgram {
            functions: vec![func],
            ..MirProgram::default()
        },
        ctx,
    )
    .expect("valid MIR");
    let lir = lower_program(&mir).expect("lower program");
    validate(&lir).expect("validate LIR");
    lir
}

fn count_memcopies(lir: &Program) -> usize {
    lir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|inst| matches!(inst.op, Op::MemCopy { .. }))
        .count()
}

fn count_memcopies_of_size(lir: &Program, size: i64) -> usize {
    let mut const_vals = std::collections::HashMap::new();
    for block in &lir.functions[0].blocks {
        for inst in &block.insts {
            if let Op::Const(radix_lir::Constant::I64(v)) = inst.op
                && let Some((id, _)) = inst.results.first()
            {
                const_vals.insert(*id, v);
            }
        }
    }
    lir.functions[0]
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|inst| matches!(inst.op, Op::MemCopy { len, .. } if const_vals.get(&len) == Some(&size)))
        .count()
}

#[test]
fn physical_origin_disjointness_matrix() {
    let p0 = PhysicalOrigin::Place(MirPlaceBase::Local(MirLocalId(0)));
    let p1 = PhysicalOrigin::Place(MirPlaceBase::Local(MirLocalId(1)));
    let s0 = PhysicalOrigin::FreshSlot(SlotId(0));
    let s1 = PhysicalOrigin::FreshSlot(SlotId(1));
    let unk = PhysicalOrigin::Unknown;

    assert!(p0.is_disjoint_from(&p1));
    assert!(!p0.is_disjoint_from(&p0));

    assert!(s0.is_disjoint_from(&p0));
    assert!(p0.is_disjoint_from(&s0));

    assert!(s0.is_disjoint_from(&s1));
    assert!(!s0.is_disjoint_from(&s0));

    assert!(!unk.is_disjoint_from(&p0));
    assert!(!p0.is_disjoint_from(&unk));
    assert!(!unk.is_disjoint_from(&s0));
    assert!(!s0.is_disjoint_from(&unk));
    assert!(!unk.is_disjoint_from(&unk));

    assert_eq!(p0.as_place(), Some(&MirPlaceBase::Local(MirLocalId(0))));
    assert_eq!(s0.as_place(), None);
    assert_eq!(unk.as_place(), None);
}

#[test]
fn wide_limbs_binary_op_assigns_in_single_memcpy() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u256 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(256),
    )));
    let func = make_fn(
        vec![param(0, u256), param(1, u256)],
        vec![local(0, u256), local(1, u256), local(2, u256)],
        u256,
        vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: local_place(2),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(local_place(0)),
                        rhs: MirOperand::Place(local_place(1)),
                    },
                    ty: u256,
                    span: span(),
                },
            },
            span: span(),
        }],
        MirTerminatorKind::Return(Some(MirOperand::Place(local_place(2)))),
    );
    let lir = lower_and_validate(func, &types, &interner);
    let f = &lir.functions[0];
    // 2 params + 1 local `out` + 1 fresh result slot from `lower_wide_binary` (no duplicate staging slot).
    assert_eq!(
        f.slots.len(),
        4,
        "expected no redundant staging slot, got {:?}",
        f.slots
    );
    // 2 prologue param copies + 1 direct copy from fresh wide slot to `out` + 1 return copy.
    assert_eq!(count_memcopies_of_size(&lir, 40), 4);
}

#[test]
fn wide_limbs_self_copy_keeps_staging_memcpy_and_cross_copy_skips_it() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u256 = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(256),
    )));
    let void_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Void)));
    let make_copy_fn = |dst: u32, src: u32| {
        make_fn(
            vec![param(0, u256)],
            vec![local(0, u256), local(1, u256)],
            void_ty,
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: local_place(dst),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(local_place(src))),
                        ty: u256,
                        span: span(),
                    },
                },
                span: span(),
            }],
            MirTerminatorKind::Return(None),
        )
    };

    let self_copy = lower_and_validate(make_copy_fn(0, 0), &types, &interner);
    // 1 prologue param copy + 2 staging copies (`x -> tmp -> x`).
    assert_eq!(count_memcopies(&self_copy), 3);
    assert_eq!(self_copy.functions[0].slots.len(), 3);

    let cross_copy = lower_and_validate(make_copy_fn(1, 0), &types, &interner);
    // 1 prologue param copy + 1 direct copy (`x -> y`).
    assert_eq!(count_memcopies(&cross_copy), 2);
    assert_eq!(cross_copy.functions[0].slots.len(), 2);
}

#[test]
fn fresh_slot_option_none_and_some_assign_in_single_memcpy() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let u256_id = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(256),
    ));
    let opt_u256 = MirType::semantic(types.intern(Type::Option(u256_id)));
    let u256 = MirType::semantic(u256_id);
    let void_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Void)));
    let make_opt_fn = |opt_op: MirOptionOp| {
        make_fn(
            vec![param(0, u256)],
            vec![local(0, u256), local(1, opt_u256)],
            void_ty,
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: local_place(1),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Option(opt_op),
                        ty: opt_u256,
                        span: span(),
                    },
                },
                span: span(),
            }],
            MirTerminatorKind::Return(None),
        )
    };

    let none_lir = lower_and_validate(make_opt_fn(MirOptionOp::None), &types, &interner);
    // 1 prologue param copy + 1 direct copy from fresh option slot to `out`.
    assert_eq!(count_memcopies(&none_lir), 2);
    assert_eq!(none_lir.functions[0].slots.len(), 3);

    let some_lir = lower_and_validate(
        make_opt_fn(MirOptionOp::Some(MirOperand::Place(local_place(0)))),
        &types,
        &interner,
    );
    // 1 prologue param copy + 1 payload copy into fresh option slot + 1 direct copy to `out`.
    assert_eq!(count_memcopies(&some_lir), 3);
    assert_eq!(some_lir.functions[0].slots.len(), 3);
}
