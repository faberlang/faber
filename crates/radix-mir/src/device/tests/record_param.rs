//! Structural-record parameters of lane-form kernels: a record parameter whose
//! layout resolves passes the device gate, named field-chain reads walk nested
//! record layouts (`p.inner.x`), and whole-parameter reads, field writes,
//! non-lane-form uses, a missing interner, and record returns keep their named
//! refusals.

use super::*;
use crate::validate::ValidatedMir;
use crate::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirInterner, MirKernelShaderStage, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProjection, MirStatement,
    MirStatementKind, MirTerminator, MirTerminatorKind, MirValidationContext, MirValue, MirValueId,
    MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_types::{Lowerability, NumericWidth};

/// The record shapes a fixture parameter can carry.
enum Shape {
    /// `outer { inner { x: f32, y: numerus } }`
    Nested,
    /// `{ x: f32, y: numerus }`
    Flat,
    /// `{ x: f32, flag: bivalens }` — a refused leaf
    BoolLeaf,
}

enum Body {
    /// `local = p.inner.x`
    NestedRead,
    /// `local = p.y`
    FlatRead,
    /// `p.inner.x = 1.0`
    Write,
    /// `local = p` (the whole record as a value)
    WholeRead,
    /// no statements
    Empty,
}

/// Build and classify a lane-form kernel with one record parameter `p`, an
/// input tensor, a `mut` output tensor, and (in lane form) the trailing Lane
/// parameter. `interner_present == false` strips the context's interner.
fn run(
    shape: Shape,
    body: Body,
    lane_form: bool,
    interner_present: bool,
    record_return: bool,
) -> Lowerability {
    let mut types = TypeTable::new();
    let f32_id = f32_ty(&mut types).semantic_id();
    let wide = types.primitive(Primitive::Int);
    let u32t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let vacuum = MirType::semantic(types.intern(Type::Primitive(Primitive::Void)));
    let mut interner = Interner::new();
    let inner_sym = interner.intern("inner");
    let x_sym = interner.intern("x");
    let y_sym = interner.intern("y");
    let flag_sym = interner.intern("flag");
    let inner = types.record([(x_sym, f32_id), (y_sym, wide)]);
    let outer = types.record([(inner_sym, inner)]);
    let flat = types.record([(x_sym, f32_id), (y_sym, wide)]);
    let bool_leaf = types.record([
        (x_sym, f32_id),
        (flag_sym, types.primitive(Primitive::Bool)),
    ]);
    let param_ty = MirType::semantic(match shape {
        Shape::Nested => outer,
        Shape::Flat => flat,
        Shape::BoolLeaf => bool_leaf,
    });
    let tensor = rank2_tensor_ty(&mut types, [2, 4]);

    let mut params = Vec::new();
    let mut locals = Vec::new();
    let push_binding = |index: u32, ty, mode, mutable, params: &mut Vec<_>, locals: &mut Vec<_>| {
        params.push(MirParam {
            local: MirLocalId(index),
            name: None,
            ty,
            mode,
            span: test_span(),
        });
        locals.push(MirLocal {
            id: MirLocalId(index),
            name: None,
            ty,
            mutable,
            span: test_span(),
        });
    };
    push_binding(
        0,
        param_ty.clone(),
        MirParamMode::Owned,
        false,
        &mut params,
        &mut locals,
    );
    push_binding(
        1,
        tensor,
        MirParamMode::Ref,
        false,
        &mut params,
        &mut locals,
    );
    push_binding(
        2,
        rank2_tensor_ty(&mut types, [2, 4]),
        MirParamMode::MutRef,
        true,
        &mut params,
        &mut locals,
    );
    let mut next = 3u32;
    if lane_form {
        push_binding(
            next,
            u32t,
            MirParamMode::Lane,
            false,
            &mut params,
            &mut locals,
        );
        next += 1;
    }
    let record_place = |projections: Vec<MirProjection>| MirPlace {
        base: crate::MirPlaceBase::Local(MirLocalId(0)),
        projections,
    };
    let value = |kind, ty| MirValue {
        id: MirValueId(0),
        kind,
        ty,
        span: test_span(),
    };
    let field = |name| MirProjection::Field(name);
    let statements = match body {
        Body::Empty => Vec::new(),
        Body::NestedRead | Body::FlatRead => {
            let (projections, read_ty) = match body {
                Body::NestedRead => (
                    vec![field(inner_sym), field(x_sym)],
                    MirType::semantic(f32_id),
                ),
                _ => (vec![field(y_sym)], MirType::semantic(wide)),
            };
            let target = MirLocalId(next);
            locals.push(MirLocal {
                id: target,
                name: None,
                ty: read_ty.clone(),
                mutable: true,
                span: test_span(),
            });
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(target),
                    value: value(
                        MirValueKind::Operand(MirOperand::Place(record_place(projections))),
                        read_ty,
                    ),
                },
                span: test_span(),
            }]
        }
        Body::Write => vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: record_place(vec![field(inner_sym), field(x_sym)]),
                value: value(
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                    MirType::semantic(f32_id),
                ),
            },
            span: test_span(),
        }],
        Body::WholeRead => {
            let target = MirLocalId(next);
            locals.push(MirLocal {
                id: target,
                name: None,
                ty: param_ty.clone(),
                mutable: true,
                span: test_span(),
            });
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(target),
                    value: value(
                        MirValueKind::Operand(MirOperand::Place(record_place(Vec::new()))),
                        param_ty,
                    ),
                },
                span: test_span(),
            }]
        }
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(1)),
        name: Some(interner.intern("record_kernel")),
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: if record_return {
                    // A record return: validation needs a value, and the gate must
                    // refuse the record result type before any body walk.
                    MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(
                        0,
                    )))))
                } else {
                    MirTerminatorKind::Return(None)
                },
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: if record_return {
            MirType::semantic(outer)
        } else {
            vacuum
        },
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: test_span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    if interner_present {
        ctx.interner = MirInterner::Borrowed(&interner);
    }
    let validated = ValidatedMir::new(
        crate::MirProgram {
            functions: vec![function],
        },
        ctx,
    )
    .expect("the record kernel fixture validates");
    classify_device_safe_for_target_entry(&validated, &kernel_device_context())
}

fn shapes(gate: &Lowerability) -> Vec<String> {
    gate.gaps()
        .iter()
        .map(|gap| gap.shape().to_owned())
        .collect()
}

#[test]
fn gate_admits_a_nested_record_field_read() {
    let gate = run(Shape::Nested, Body::NestedRead, true, true, false);
    assert!(
        gate.is_capable(),
        "p.inner.x must pass the gate: {:?}",
        shapes(&gate)
    );
}

#[test]
fn gate_admits_a_flat_record_field_read() {
    let gate = run(Shape::Flat, Body::FlatRead, true, true, false);
    assert!(
        gate.is_capable(),
        "p.y must pass the gate: {:?}",
        shapes(&gate)
    );
}

#[test]
fn gate_refuses_a_record_param_with_a_bool_leaf_by_name() {
    let gate = run(Shape::BoolLeaf, Body::Empty, true, true, false);
    assert!(
        shapes(&gate).contains(&"device genus parameter: bool field".to_owned()),
        "got {:?}",
        shapes(&gate)
    );
}

#[test]
fn gate_refuses_a_record_param_without_an_interner_by_name() {
    let gate = run(Shape::Nested, Body::Empty, true, false, false);
    assert!(
        shapes(&gate).contains(&"device genus parameter: record requires an interner".to_owned()),
        "got {:?}",
        shapes(&gate)
    );
}

#[test]
fn gate_refuses_a_whole_record_param_read() {
    let gate = run(Shape::Nested, Body::WholeRead, true, true, false);
    assert!(
        shapes(&gate).contains(
            &"device genus parameter: only a named field-chain read is admitted".to_owned()
        ),
        "got {:?}",
        shapes(&gate)
    );
}

#[test]
fn gate_refuses_a_record_field_write() {
    let gate = run(Shape::Nested, Body::Write, true, true, false);
    assert!(
        shapes(&gate).contains(&"device genus parameter: field write".to_owned()),
        "got {:?}",
        shapes(&gate)
    );
}

#[test]
fn gate_refuses_a_record_param_outside_lane_form() {
    let gate = run(Shape::Nested, Body::Empty, false, true, false);
    assert!(
        shapes(&gate)
            .iter()
            .any(|shape| shape.starts_with("device aggregate value type")),
        "got {:?}",
        shapes(&gate)
    );
}

#[test]
fn gate_refuses_a_record_return_by_name() {
    let gate = run(Shape::Nested, Body::Empty, true, true, true);
    assert!(
        shapes(&gate)
            .iter()
            .any(|shape| shape.starts_with("device aggregate value type")),
        "a record return must stay refused: {:?}",
        shapes(&gate)
    );
}
