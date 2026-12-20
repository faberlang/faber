//! gpu-reset C4-6b: a `genus` (struct) PARAMETER of a lane-form kernel passes
//! the device gate when its layout resolves and the body only reads scalar or
//! vector fields; the ABI turns it into a count-one `GenusParam` resource that
//! binds at its declared parameter position.

use super::*;
use crate::abi::{MirKernelResourceKind, MirKernelSignature};
use crate::validate::ValidatedMir;
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBlock, MirBlockId, MirConstant,
    MirFunction, MirKernelShaderStage, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirParam,
    MirParamMode, MirPlace, MirProjection, MirStatement, MirStatementKind, MirStructLayout,
    MirTerminator, MirTerminatorKind, MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use radix_types::{Lowerability, TypeId};

const GENUS: DefId = DefId(7);
const NESTED: DefId = DefId(8);
const NESTED_TENSOR: DefId = DefId(9);

#[derive(Clone, Copy)]
enum Field {
    F32,
    Vec2,
    Bool,
    /// A nominal class whose own fields are `i64 wide` then `f32 small`.
    NestedGenus,
    /// A nominal class whose only field is a dense tensor.
    NestedGenusTensor,
    Tensor,
}

#[derive(Clone, Copy)]
enum Body {
    Empty,
    /// `local = p.field`
    Read(usize),
    /// `local_i = p.field_i` for every declared field (for non-tensor/unsupported testing)
    ReadAll,
    /// `p.field = 1.0`
    Write(usize),
    /// `local = p.field[0]`
    TensorRead(usize),
    /// `p.field[0] = 1.0`
    TensorWrite(usize),
    /// `TensorSet(p.field)` after tensor-set lowering.
    TensorSetWrite(usize),
    /// `local = p.f0; p.f1[0] = p.f2[0]` (reads f0 scalar/vec + f2 tensor, writes f1 tensor)
    MixedTensorAndUniformWrite {
        scalar_field: usize,
        read_tensor: usize,
        write_tensor: usize,
    },
    /// `local = p` (the whole genus used as a value)
    WholeCopy,
    /// `local = p.field.small` (a chained read into a nested class's `f32` field)
    NestedRead(usize),
    /// declare a mutable genus local, construct it field-by-field, then read
    /// one field back into a `fields[0]`-typed local.
    LocalConstructRead,
    /// declare a mutable genus local only; its field types are the only
    /// thing the gate sees (used when a nested field cannot be constructed).
    LocalDeclare,
}

fn sym(index: usize) -> Symbol {
    Symbol(100_000 - u32::try_from(index).expect("small index"))
}

struct Run {
    gate: Lowerability,
    signature: Result<MirKernelSignature, String>,
    layout: Result<MirStructLayout, crate::StructLayoutRefusal>,
    reflection: Option<crate::abi::MirKernelReflection>,
}

/// Build and run a lane-form kernel. `order` lists the declared parameters
/// before the trailing Lane parameter: `g` genus, `i` input tensor, `m` `mut`
/// output tensor. `lane_form == false` drops the Lane parameter.
fn run(fields: &[Field], order: &str, body: Body, lane_form: bool) -> Run {
    run_with_mut(fields, &[], order, body, lane_form)
}

/// Build and run a lane-form kernel with optional mutable struct fields. `order` lists declared
/// parameters before the trailing Lane parameter: `g` read-only class, `G` `mut` class, `i`
/// input tensor, `m` `mut` output tensor.
fn run_with_mut(
    fields: &[Field],
    mutable_fields: &[usize],
    order: &str,
    body: Body,
    lane_form: bool,
) -> Run {
    let mut types = TypeTable::new();
    let f32_id = f32_ty(&mut types).semantic_id();
    let i64_id = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let genus = types.intern(Type::Struct(GENUS));
    let tensor_field_id = rank2_tensor_ty(&mut types, [2, 4]).semantic_id();
    let field_ids: Vec<TypeId> = fields
        .iter()
        .map(|field| match field {
            Field::F32 => f32_id,
            Field::Vec2 => {
                let width = types.intern_index(IndexExpr::Literal(2));
                types.intern(Type::Vector(f32_id, width))
            }
            Field::Bool => types.primitive(Primitive::Bool),
            Field::NestedGenus => types.intern(Type::Struct(NESTED)),
            Field::NestedGenusTensor => types.intern(Type::Struct(NESTED_TENSOR)),
            Field::Tensor => tensor_field_id,
        })
        .collect();
    let tensor = rank2_tensor_ty(&mut types, [2, 4]);
    let u32t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let vacuum = MirType::semantic(types.intern(Type::Primitive(Primitive::Void)));
    let genus = MirType::semantic(genus);
    let mut interner = Interner::new();

    let mut params = Vec::new();
    let mut locals = Vec::new();
    for (index, kind) in order.chars().enumerate() {
        let (ty, mode, mutable) = match kind {
            'g' => (genus, MirParamMode::Owned, false),
            'G' => (genus, MirParamMode::MutRef, true),
            'i' => (tensor, MirParamMode::Ref, false),
            'm' => (tensor, MirParamMode::MutRef, true),
            other => panic!("unknown param kind {other}"),
        };
        let id = u32::try_from(index).unwrap();
        params.push(MirParam {
            local: MirLocalId(id),
            name: Some(interner.intern(&format!("p{index}"))),
            ty,
            mode,
            span: test_span(),
        });
        locals.push(MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable,
            span: test_span(),
        });
    }
    let mut next = u32::try_from(order.len()).unwrap();
    if lane_form {
        params.push(MirParam {
            local: MirLocalId(next),
            name: Some(interner.intern("lane")),
            ty: u32t,
            mode: MirParamMode::Lane,
            span: test_span(),
        });
        locals.push(MirLocal {
            id: MirLocalId(next),
            name: None,
            ty: u32t,
            mutable: false,
            span: test_span(),
        });
        next += 1;
    }
    let genus_local = MirLocalId(u32::try_from(order.find(['g', 'G']).unwrap_or(0)).unwrap());
    let field_place = |index: usize| MirPlace {
        base: crate::MirPlaceBase::Local(genus_local),
        projections: vec![MirProjection::Field(sym(index))],
    };
    let field_elem_place = |index: usize| MirPlace {
        base: crate::MirPlaceBase::Local(genus_local),
        projections: vec![
            MirProjection::Field(sym(index)),
            MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
        ],
    };
    let value = |kind, ty| MirValue {
        id: MirValueId(0),
        kind,
        ty,
        span: test_span(),
    };
    let assign = |place, value| MirStatement {
        kind: MirStatementKind::Assign { place, value },
        span: test_span(),
    };
    let mut next_val = 1u32;
    let mut next_value = |kind, ty| {
        let id = MirValueId(next_val);
        next_val += 1;
        MirValue {
            id,
            kind,
            ty,
            span: test_span(),
        }
    };
    let statements = match body {
        Body::Empty => Vec::new(),
        Body::Read(index) => {
            let ty = MirType::semantic(field_ids[index]);
            let target = MirLocalId(next);
            locals.push(MirLocal {
                id: target,
                name: None,
                ty,
                mutable: true,
                span: test_span(),
            });
            vec![assign(
                MirPlace::local(target),
                value(
                    MirValueKind::Operand(MirOperand::Place(field_place(index))),
                    ty,
                ),
            )]
        }
        Body::ReadAll => fields
            .iter()
            .enumerate()
            .map(|(index, _)| {
                let ty = MirType::semantic(field_ids[index]);
                let target = MirLocalId(next);
                next += 1;
                locals.push(MirLocal {
                    id: target,
                    name: None,
                    ty,
                    mutable: true,
                    span: test_span(),
                });
                assign(
                    MirPlace::local(target),
                    next_value(
                        MirValueKind::Operand(MirOperand::Place(field_place(index))),
                        ty,
                    ),
                )
            })
            .collect(),
        Body::Write(index) => vec![assign(
            field_place(index),
            value(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                MirType::semantic(field_ids[index]),
            ),
        )],
        Body::TensorRead(index) => {
            let ty = MirType::semantic(f32_id);
            let target = MirLocalId(next);
            locals.push(MirLocal {
                id: target,
                name: None,
                ty,
                mutable: true,
                span: test_span(),
            });
            vec![assign(
                MirPlace::local(target),
                value(
                    MirValueKind::Operand(MirOperand::Place(field_elem_place(index))),
                    ty,
                ),
            )]
        }
        Body::TensorWrite(index) => vec![assign(
            field_elem_place(index),
            value(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                MirType::semantic(f32_id),
            ),
        )],
        Body::TensorSetWrite(index) => vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                call: crate::MirRuntimeCall {
                    intrinsic: crate::MirIntrinsic::Collection(
                        radix_types::MirCollectionOp::TensorSet,
                    ),
                    args: vec![
                        MirOperand::Place(field_place(index)),
                        MirOperand::Constant(MirConstant::Int(0)),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                    ],
                    return_ty: vacuum,
                },
                destination: None,
            },
            span: test_span(),
        }],
        Body::MixedTensorAndUniformWrite {
            scalar_field,
            read_tensor,
            write_tensor,
        } => {
            let scalar_ty = MirType::semantic(field_ids[scalar_field]);
            let scalar_target = MirLocalId(next);
            next += 1;
            locals.push(MirLocal {
                id: scalar_target,
                name: None,
                ty: scalar_ty,
                mutable: true,
                span: test_span(),
            });
            let f32_ty = MirType::semantic(f32_id);
            let read_target = MirLocalId(next);
            locals.push(MirLocal {
                id: read_target,
                name: None,
                ty: f32_ty,
                mutable: true,
                span: test_span(),
            });
            vec![
                assign(
                    MirPlace::local(scalar_target),
                    next_value(
                        MirValueKind::Operand(MirOperand::Place(field_place(scalar_field))),
                        scalar_ty,
                    ),
                ),
                assign(
                    MirPlace::local(read_target),
                    next_value(
                        MirValueKind::Operand(MirOperand::Place(field_elem_place(read_tensor))),
                        f32_ty,
                    ),
                ),
                assign(
                    field_elem_place(write_tensor),
                    next_value(
                        MirValueKind::Operand(MirOperand::Place(MirPlace::local(read_target))),
                        f32_ty,
                    ),
                ),
            ]
        }
        Body::WholeCopy => {
            let target = MirLocalId(next);
            locals.push(MirLocal {
                id: target,
                name: None,
                ty: genus,
                mutable: true,
                span: test_span(),
            });
            vec![assign(
                MirPlace::local(target),
                value(
                    MirValueKind::Operand(MirOperand::Place(MirPlace::local(genus_local))),
                    genus,
                ),
            )]
        }
        Body::NestedRead(index) => {
            let ty = MirType::semantic(f32_id);
            let target = MirLocalId(next);
            locals.push(MirLocal {
                id: target,
                name: None,
                ty,
                mutable: true,
                span: test_span(),
            });
            vec![assign(
                MirPlace::local(target),
                value(
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: crate::MirPlaceBase::Local(genus_local),
                        projections: vec![
                            MirProjection::Field(sym(index)),
                            MirProjection::Field(sym(51)),
                        ],
                    })),
                    ty,
                ),
            )]
        }
        Body::LocalConstructRead => {
            let local = MirLocalId(next);
            locals.push(MirLocal {
                id: local,
                name: None,
                ty: genus,
                mutable: true,
                span: test_span(),
            });
            next += 1;
            let ty = MirType::semantic(field_ids[0]);
            let field_local = MirLocalId(next);
            locals.push(MirLocal {
                id: field_local,
                name: None,
                ty,
                mutable: true,
                span: test_span(),
            });
            let field_local_place = MirPlace::local(field_local);
            let named = (0..fields.len())
                .map(|index| MirNamedOperand {
                    name: sym(index),
                    value: MirOperand::Place(field_local_place.clone()),
                })
                .collect();
            vec![
                assign(
                    field_local_place.clone(),
                    value(
                        MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                        ty,
                    ),
                ),
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(local),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Struct(GENUS),
                            ty: genus,
                            fields: MirAggregateFields::Named(named),
                        },
                    },
                    span: test_span(),
                },
                assign(
                    field_local_place,
                    value(
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: crate::MirPlaceBase::Local(local),
                            projections: vec![MirProjection::Field(sym(0))],
                        })),
                        ty,
                    ),
                ),
            ]
        }
        Body::LocalDeclare => {
            let local = MirLocalId(next);
            locals.push(MirLocal {
                id: local,
                name: None,
                ty: genus,
                mutable: true,
                span: test_span(),
            });
            Vec::new()
        }
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(1)),
        name: Some(interner.intern("genus_kernel")),
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: test_span(),
            },
            span: test_span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: test_span(),
    };

    let mut ctx = MirValidationContext::new(&types);
    let order_syms: Vec<Symbol> = (0..fields.len()).map(sym).collect();
    ctx.struct_fields.insert(
        GENUS,
        order_syms
            .iter()
            .zip(&field_ids)
            .map(|(name, ty)| (*name, MirType::semantic(*ty)))
            .collect(),
    );
    ctx.struct_field_order.insert(GENUS, order_syms.clone());
    if fields
        .iter()
        .any(|field| matches!(field, Field::NestedGenus))
    {
        // `i64 wide` then `f32 small`: the nested class keeps declaration order,
        // internal padding, and its own alignment.
        ctx.struct_fields.insert(
            NESTED,
            [
                (sym(50), MirType::semantic(i64_id)),
                (sym(51), MirType::semantic(f32_id)),
            ]
            .into_iter()
            .collect(),
        );
        ctx.struct_field_order
            .insert(NESTED, vec![sym(50), sym(51)]);
    }
    if fields
        .iter()
        .any(|field| matches!(field, Field::NestedGenusTensor))
    {
        let tensor_name = sym(50);
        ctx.struct_fields.insert(
            NESTED_TENSOR,
            [(tensor_name, MirType::semantic(tensor_field_id))]
                .into_iter()
                .collect(),
        );
        ctx.struct_field_order
            .insert(NESTED_TENSOR, vec![tensor_name]);
    }
    let mutable_set: handroll::FxHashSet<Symbol> = mutable_fields
        .iter()
        .map(|&index| order_syms[index])
        .collect();
    if !mutable_set.is_empty() {
        ctx.mutable_struct_fields.insert(GENUS, mutable_set);
    }
    let validated = ValidatedMir::new(
        crate::MirProgram {
            functions: vec![function],
        },
        ctx,
    )
    .expect("the genus kernel fixture validates");
    let layout = crate::resolve_struct_layout(genus, validated.validation());
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &validated.program().functions[0],
        validated.validation(),
        &interner,
    )
    .map_err(|error| error.message);
    let reflection = signature.as_ref().ok().map(|signature| {
        crate::abi::MirKernelReflection::from_signature("k", signature, validated.validation())
            .expect("a genus resource reflects without a scalar element")
    });
    Run {
        reflection,
        gate: classify_device_safe_for_target_entry(&validated, &kernel_device_context()),
        signature,
        layout,
    }
}

fn shapes(gate: &Lowerability) -> Vec<String> {
    gate.gaps()
        .iter()
        .map(|gap| gap.shape().to_owned())
        .collect()
}

const PARAMS_LIKE: [Field; 3] = [Field::F32, Field::Vec2, Field::F32];

#[test]
fn gate_admits_a_params_like_genus_read_through_field() {
    for index in 0..PARAMS_LIKE.len() {
        let run = run(&PARAMS_LIKE, "gim", Body::Read(index), true);
        assert!(
            run.gate.is_capable(),
            "genus field {index} read must pass the gate: {:?}",
            shapes(&run.gate)
        );
    }
}

#[test]
fn gate_refuses_a_genus_with_a_bool_field_by_name() {
    let run = run(&[Field::F32, Field::Bool], "gim", Body::Read(1), true);
    assert!(
        shapes(&run.gate).contains(&"device genus parameter: bool field".to_owned()),
        "got {:?}",
        shapes(&run.gate)
    );
}

#[test]
fn gate_admits_a_nested_scalar_genus_read_through_a_chained_field() {
    let run = run(
        &[Field::F32, Field::NestedGenus],
        "gim",
        Body::NestedRead(1),
        true,
    );
    assert!(
        run.gate.is_capable(),
        "a chained read into a scalar-only nested class must pass the gate: {:?}",
        shapes(&run.gate)
    );
    // The nested class packs its own fields (`i64 wide` at 0, `f32 small` at 8),
    // so the stripped uniform layout of field 1 alone is 16 bytes.
    let signature = run.signature.expect("nested genus signature");
    let genus = signature
        .resources()
        .find(|r| matches!(r.kind, MirKernelResourceKind::StructParam { .. }))
        .expect("genus resource");
    assert_eq!(
        genus.kind,
        MirKernelResourceKind::StructParam { size_bytes: 16 }
    );
    assert_eq!(genus.uniform_fields(), Some(&[sym(1)][..]));
    let layout = run.layout.expect("nested genus layout");
    assert_eq!(
        layout
            .fields
            .iter()
            .map(|field| (field.offset, field.size))
            .collect::<Vec<_>>(),
        vec![(0, 4), (8, 16)]
    );
}

#[test]
fn gate_refuses_a_nested_genus_tensor_field_by_name() {
    let run = run(
        &[Field::F32, Field::NestedGenusTensor],
        "gim",
        Body::Read(1),
        true,
    );
    assert!(
        shapes(&run.gate).contains(&"device genus parameter: tensor field".to_owned()),
        "got {:?}",
        shapes(&run.gate)
    );
}

#[test]
fn gate_refuses_a_field_write() {
    let run = run(&PARAMS_LIKE, "gim", Body::Write(0), true);
    assert!(
        shapes(&run.gate).contains(&"device genus parameter: field write".to_owned()),
        "got {:?}",
        shapes(&run.gate)
    );
}

#[test]
fn gate_admits_a_genus_local_constructed_and_read_in_lane_form() {
    let run = run(
        &[Field::F32, Field::F32],
        "im",
        Body::LocalConstructRead,
        true,
    );
    assert!(
        run.gate.is_capable(),
        "a constructed genus local and its field read must pass the gate: {:?}",
        shapes(&run.gate)
    );
}

#[test]
fn gate_refuses_a_genus_local_outside_lane_form() {
    let run = run(
        &[Field::F32, Field::F32],
        "im",
        Body::LocalConstructRead,
        false,
    );
    assert!(
        shapes(&run.gate)
            .iter()
            .any(|shape| shape.starts_with("device aggregate value type")),
        "got {:?}",
        shapes(&run.gate)
    );
}

#[test]
fn gate_refuses_a_genus_local_with_a_nested_genus_field_by_name() {
    let run = run(
        &[Field::F32, Field::NestedGenus],
        "im",
        Body::LocalDeclare,
        true,
    );
    assert!(
        shapes(&run.gate).contains(&"device genus local: nested genus field".to_owned()),
        "got {:?}",
        shapes(&run.gate)
    );
}

#[test]
fn gate_refuses_a_whole_genus_parameter_copy_by_name() {
    let run = run(&PARAMS_LIKE, "gim", Body::WholeCopy, true);
    assert!(
        shapes(&run.gate).contains(
            &"device genus parameter: only a named field-chain read is admitted".to_owned()
        ),
        "got {:?}",
        shapes(&run.gate)
    );
}

#[test]
fn gate_refuses_a_genus_parameter_outside_lane_form() {
    let run = run(&PARAMS_LIKE, "gim", Body::Empty, false);
    assert!(
        !run.gate.is_capable(),
        "only lane-form kernels admit a genus"
    );
}

#[test]
fn abi_binds_a_genus_between_tensors_at_its_declared_position() {
    // declared order: input tensor, genus, mut output.
    let run = run(&PARAMS_LIKE, "igm", Body::ReadAll, true);
    let signature = run
        .signature
        .expect("the genus kernel has an ABI signature");
    let layout = run.layout.expect("Params-like layout");
    let mut slots: Vec<(u32, MirKernelResourceKind, u64)> = signature
        .resources()
        .map(|resource| (resource.binding, resource.kind, resource.element_count))
        .collect();
    slots.sort_by_key(|(binding, _, _)| *binding);
    assert_eq!(
        slots,
        vec![
            (0, MirKernelResourceKind::StorageBuffer, 8),
            (
                1,
                MirKernelResourceKind::StructParam {
                    size_bytes: layout.size
                },
                1
            ),
            (2, MirKernelResourceKind::StorageBuffer, 8),
        ]
    );
    // f32 + vec2 (align 8) + f32, rounded to 8.
    assert_eq!(layout.size, 24);
    let genus = signature
        .resources()
        .find(|resource| matches!(resource.kind, MirKernelResourceKind::StructParam { .. }))
        .expect("genus resource");
    assert_eq!(genus.source_local, Some(MirLocalId(1)));
}

#[test]
fn reflection_carries_the_genus_as_raw_bytes_of_the_struct_size() {
    let run = run(&PARAMS_LIKE, "igm", Body::ReadAll, true);
    let reflection = run.reflection.expect("reflection");
    let genus = reflection
        .resources
        .iter()
        .find(|resource| matches!(resource.kind, MirKernelResourceKind::StructParam { .. }))
        .expect("genus reflection");
    assert_eq!((genus.element_byte_width, genus.buffer_byte_len), (24, 24));
}

#[test]
fn abi_binds_a_genus_first_when_it_is_the_only_input() {
    // The single non-output input is the genus: it must not take the
    // single-tensor-input arm.
    let run = run(&PARAMS_LIKE, "gm", Body::ReadAll, true);
    let signature = run
        .signature
        .expect("the genus kernel has an ABI signature");
    assert!(matches!(
        signature.input.kind,
        MirKernelResourceKind::StructParam { size_bytes: 24 }
    ));
    assert_eq!(signature.output.binding, 1);
}

#[test]
fn abi_refuses_an_unresolvable_genus_by_name() {
    let run = run(&[Field::Bool], "igm", Body::Read(0), true);
    assert_eq!(
        run.signature.err().as_deref(),
        Some("device genus parameter: bool field")
    );
}

#[test]
fn dead_field_stripping_omits_unused_class_fields_and_whole_unused_class_params() {
    // Only field 0 (f32 = 4 bytes) is read; vec2 and f32 are stripped.
    let partial = run(&PARAMS_LIKE, "igm", Body::Read(0), true);
    assert!(partial.gate.is_capable(), "{:?}", shapes(&partial.gate));
    let signature = partial.signature.expect("partial genus signature");
    let genus = signature
        .resources()
        .find(|r| matches!(r.kind, MirKernelResourceKind::StructParam { .. }))
        .expect("genus resource");
    assert_eq!(
        genus.kind,
        MirKernelResourceKind::StructParam { size_bytes: 4 }
    );
    assert_eq!(genus.uniform_fields(), Some(&[sym(0)][..]));

    // Empty body strips the entire unused class param (even with bool/nested fields).
    let all_dead = run(
        &[Field::F32, Field::Bool, Field::NestedGenus, Field::Tensor],
        "igm",
        Body::Empty,
        true,
    );
    assert!(all_dead.gate.is_capable(), "{:?}", shapes(&all_dead.gate));
    let dead_sig = all_dead.signature.expect("dead-stripped signature");
    let bindings: Vec<_> = dead_sig
        .resources_by_binding()
        .map(|r| (r.binding, r.kind, r.source_local))
        .collect();
    assert_eq!(
        bindings,
        vec![
            (0, MirKernelResourceKind::StorageBuffer, Some(MirLocalId(0))),
            (1, MirKernelResourceKind::StorageBuffer, Some(MirLocalId(2))),
        ]
    );
}

#[test]
fn tensor_fields_flatten_with_read_and_mut_readwrite_bindings() {
    let fields = [
        Field::Vec2,
        Field::Tensor, // live read-only (`let`)
        Field::Tensor, // live writable (`mut`)
        Field::Tensor, // unused (dead-stripped)
    ];
    let run = run_with_mut(
        &fields,
        &[2],
        "G",
        Body::MixedTensorAndUniformWrite {
            scalar_field: 0,
            read_tensor: 1,
            write_tensor: 2,
        },
        true,
    );
    assert!(run.gate.is_capable(), "{:?}", shapes(&run.gate));
    let sig = run.signature.expect("flattened class signature");
    let summary: Vec<_> = sig
        .resources_by_binding()
        .map(|r| (r.binding, r.kind, r.access, r.source_field()))
        .collect();
    assert_eq!(
        summary,
        vec![
            (
                0,
                MirKernelResourceKind::StorageBuffer,
                crate::abi::MirKernelResourceAccess::Read,
                Some(sym(1)),
            ),
            (
                1,
                MirKernelResourceKind::StorageBuffer,
                crate::abi::MirKernelResourceAccess::ReadWrite,
                Some(sym(2)),
            ),
            (
                2,
                MirKernelResourceKind::StructParam { size_bytes: 8 },
                crate::abi::MirKernelResourceAccess::Read,
                None,
            ),
        ]
    );
    assert_eq!(
        sig.input
            .uniform_fields()
            .or_else(|| sig.extra_inputs.iter().find_map(|r| r.uniform_fields())),
        Some(&[sym(0)][..])
    );
}

#[test]
fn mutable_read_and_written_fields_keep_bindings_and_disable_legacy_output() {
    let run = run_with_mut(
        &[Field::F32, Field::Tensor, Field::Tensor],
        &[1, 2],
        "Gi",
        Body::MixedTensorAndUniformWrite {
            scalar_field: 0,
            read_tensor: 1,
            write_tensor: 2,
        },
        true,
    );
    assert!(run.gate.is_capable(), "{:?}", shapes(&run.gate));
    let signature = run.signature.expect("mixed class signature");
    let resources: Vec<_> = signature
        .resources_by_binding()
        .map(|r| {
            (
                r.binding,
                r.role,
                r.access,
                r.source_local,
                r.source_field(),
            )
        })
        .collect();
    use crate::abi::{MirKernelResourceAccess as Access, MirKernelResourceRole as Role};
    assert_eq!(
        resources,
        vec![
            (
                0,
                Role::Input,
                Access::Read,
                Some(MirLocalId(0)),
                Some(sym(1))
            ),
            (
                1,
                Role::Output,
                Access::ReadWrite,
                Some(MirLocalId(0)),
                Some(sym(2))
            ),
            (2, Role::Input, Access::Read, Some(MirLocalId(0)), None),
            (3, Role::Input, Access::Read, Some(MirLocalId(1)), None),
        ]
    );
    assert_eq!(signature.output.binding, 1);
}

#[test]
fn mutable_class_tensor_reads_stay_inputs_and_legacy_output_uses_last_parameter() {
    let run = run_with_mut(&[Field::Tensor], &[0], "Gi", Body::TensorRead(0), true);
    assert!(run.gate.is_capable(), "{:?}", shapes(&run.gate));
    let signature = run.signature.expect("legacy output signature");
    let resources: Vec<_> = signature
        .resources_by_binding()
        .map(|resource| {
            (
                resource.binding,
                resource.role,
                resource.access,
                resource.source_local,
                resource.source_field(),
            )
        })
        .collect();
    assert_eq!(
        resources,
        vec![
            (
                0,
                crate::abi::MirKernelResourceRole::Input,
                crate::abi::MirKernelResourceAccess::Read,
                Some(MirLocalId(0)),
                Some(sym(0)),
            ),
            (
                1,
                crate::abi::MirKernelResourceRole::Output,
                crate::abi::MirKernelResourceAccess::Write,
                Some(MirLocalId(1)),
                None,
            ),
        ]
    );
    assert_eq!(signature.output.binding, 1);
}

#[test]
fn tensor_set_write_is_abi_output_while_raw_call_remains_refused() {
    let run = run_with_mut(&[Field::Tensor], &[0], "Gi", Body::TensorSetWrite(0), true);
    assert_eq!(shapes(&run.gate), vec!["kernel runtime call TensorSet"]);
    let signature = run.signature.expect("effective class write signature");
    let resources: Vec<_> = signature
        .resources_by_binding()
        .map(|resource| {
            (
                resource.binding,
                resource.role,
                resource.access,
                resource.source_local,
                resource.source_field(),
            )
        })
        .collect();
    assert_eq!(
        resources,
        vec![
            (
                0,
                crate::abi::MirKernelResourceRole::Output,
                crate::abi::MirKernelResourceAccess::ReadWrite,
                Some(MirLocalId(0)),
                Some(sym(0)),
            ),
            (
                1,
                crate::abi::MirKernelResourceRole::Input,
                crate::abi::MirKernelResourceAccess::Read,
                Some(MirLocalId(1)),
                None,
            ),
        ]
    );
    assert_eq!(signature.output.binding, 0);
    assert_eq!(signature.output.source_field(), Some(sym(0)));
}

#[test]
fn read_only_mutable_class_tensor_without_legacy_output_is_rejected() {
    let run = run_with_mut(&[Field::Tensor], &[0], "G", Body::TensorRead(0), true);
    assert!(run.gate.is_capable(), "{:?}", shapes(&run.gate));
    assert_eq!(
        run.signature.err().as_deref(),
        Some("indexed view kernel requires a mutable output parameter or mutable tensor field")
    );
}

#[test]
fn class_tensor_field_writes_require_mut_param_and_mut_field() {
    // Non-mut class param reading a tensor field passes gate & binds Read.
    let read_only = run_with_mut(&[Field::Tensor], &[], "gm", Body::TensorRead(0), true);
    assert!(read_only.gate.is_capable(), "{:?}", shapes(&read_only.gate));

    // Non-mut class param writing to a `mut` field -> refused.
    let read_only_param = run_with_mut(&[Field::Tensor], &[0], "g", Body::TensorWrite(0), true);
    assert!(!read_only_param.gate.is_capable());

    // Mut class param writing to a `let` field -> refused.
    let immutable_field = run_with_mut(&[Field::Tensor], &[], "G", Body::TensorWrite(0), true);
    assert!(!immutable_field.gate.is_capable());
}

/// A size-generic class specialized at the kernel boundary carries its own instantiated field
/// types through the device ABI: the live tensor field becomes one output storage buffer at its
/// concrete shape, the live scalar field packs into one `GenusParam` uniform, and the dead
/// field is stripped. Field identity and order stay the declaration's.
#[test]
fn signature_instantiates_specialized_genus_fields_at_the_device_abi() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let f32_ty = MirType::semantic(f32_id);
    let mut interner = Interner::new();
    let d_param = interner.intern("D");
    let data = interner.intern("data");
    let scale = interner.intern("scale");
    let spare = interner.intern("spare");
    let shape_param = types.intern_index(IndexExpr::Param(d_param));
    let declared_data = MirType::semantic(types.tensor_with_shape(f32_id, shape_param));

    let def_id = DefId(9);
    let struct_ty = types.intern(Type::Struct(def_id));
    let two = types.intern_index(IndexExpr::Literal(2));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape_2_4 = types.intern_index(IndexExpr::Tuple(vec![two, four]));
    let app = types.intern(Type::Applied(
        struct_ty,
        vec![radix_types::AppliedArg::Size(shape_2_4)],
    ));
    let params = handroll::FxHashMap::from_iter([(def_id, vec![d_param])]);
    let fields = handroll::FxHashMap::from_iter([(
        def_id,
        handroll::FxHashMap::from_iter([(data, declared_data), (scale, f32_ty), (spare, f32_ty)]),
    )]);
    crate::class_param::materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialization converges");
    assert!(
        types.find_equal(&Type::Tensor(f32_id, shape_2_4)).is_some(),
        "the application's concrete tensor field was materialized"
    );
    let u32t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));

    let mut validation = MirValidationContext::new(&types);
    validation.struct_type_params = params;
    validation
        .struct_field_order
        .insert(def_id, vec![data, scale, spare]);
    validation.struct_fields = fields;
    validation
        .mutable_struct_fields
        .insert(def_id, handroll::FxHashSet::from_iter([data]));

    let span = test_span();
    let genus_local = MirLocalId(0);
    let lane_local = MirLocalId(1);
    let read_local = MirLocalId(2);
    let function = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(1)),
        name: Some(interner.intern("specialized_genus_kernel")),
        params: vec![
            MirParam {
                local: genus_local,
                name: Some(interner.intern("g")),
                ty: MirType::semantic(app),
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: lane_local,
                name: Some(interner.intern("lane")),
                ty: u32t,
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: genus_local,
                name: None,
                ty: MirType::semantic(app),
                mutable: false,
                span,
            },
            MirLocal {
                id: lane_local,
                name: None,
                ty: u32t,
                mutable: false,
                span,
            },
            MirLocal {
                id: read_local,
                name: None,
                ty: f32_ty,
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: crate::MirPlaceBase::Local(genus_local),
                            projections: vec![
                                MirProjection::Field(data),
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                            ],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(
                                1.0,
                            ))),
                            ty: f32_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(read_local),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: crate::MirPlaceBase::Local(genus_local),
                                projections: vec![MirProjection::Field(scale)],
                            })),
                            ty: f32_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span,
    };
    let validated = ValidatedMir::new(
        crate::MirProgram {
            functions: vec![function],
        },
        validation,
    )
    .expect("the specialized genus kernel fixture validates");
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &validated.program().functions[0],
        validated.validation(),
        &interner,
    )
    .expect("the specialized genus kernel builds a device ABI");
    let resources: Vec<_> = signature.resources_by_binding().collect();
    assert_eq!(
        resources.len(),
        2,
        "dead field stripped, two live field resources"
    );
    let data_resource = resources
        .iter()
        .find(|resource| {
            resource.class_origin == Some(crate::abi::MirClassResourceOrigin::TensorField(data))
        })
        .expect("tensor field resource");
    assert_eq!(
        data_resource.kind,
        MirKernelResourceKind::StorageBuffer,
        "tensor field binds its own buffer"
    );
    assert_eq!(
        data_resource.access,
        crate::abi::MirKernelResourceAccess::ReadWrite,
        "mut tensor field under a mut param is written"
    );
    assert_eq!(
        data_resource.element_ty, f32_ty,
        "element type is the application's instantiated element"
    );
    assert_eq!(
        data_resource.element_count, 8,
        "the instantiated [2,4] shape yields a static element count"
    );
    let scale_resource = resources
        .iter()
        .find(|resource| resource.uniform_fields() == Some([scale].as_slice()))
        .expect("uniform field resource");
    assert!(matches!(
        scale_resource.kind,
        MirKernelResourceKind::StructParam { size_bytes: 4 }
    ));
}

/// A specialized class whose live uniform field instantiates to a layout the packed record
/// encoding refuses stays refused at the ABI: specialization admits applications, it does not
/// loosen the field-layout gates.
#[test]
fn signature_refuses_a_specialized_genus_with_a_non_admitted_uniform_field() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let flag_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let mut interner = Interner::new();
    let n_param = interner.intern("N");
    let t_param = interner.intern("T");
    let data = interner.intern("data");
    let flag = interner.intern("flag");
    let shape_param = types.intern_index(IndexExpr::Param(n_param));
    let element_param = types.intern(Type::Param(t_param));
    let declared_data = MirType::semantic(types.tensor_with_shape(f32_id, shape_param));

    let def_id = DefId(10);
    let struct_ty = types.intern(Type::Struct(def_id));
    let four = types.intern_index(IndexExpr::Literal(4));
    let app = types.intern(Type::Applied(
        struct_ty,
        vec![
            radix_types::AppliedArg::Size(four),
            radix_types::AppliedArg::Type(flag_ty.semantic_id()),
        ],
    ));
    let params = handroll::FxHashMap::from_iter([(def_id, vec![n_param, t_param])]);
    let fields = handroll::FxHashMap::from_iter([(
        def_id,
        handroll::FxHashMap::from_iter([
            (data, declared_data),
            (flag, MirType::semantic(element_param)),
        ]),
    )]);
    crate::class_param::materialize_applied_class_fields(&mut types, &params, &fields)
        .expect("materialization converges");
    let u32t = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));

    let mut validation = MirValidationContext::new(&types);
    validation.struct_type_params = params;
    validation
        .struct_field_order
        .insert(def_id, vec![data, flag]);
    validation.struct_fields = fields;

    let span = test_span();
    let genus_local = MirLocalId(0);
    let lane_local = MirLocalId(1);
    let read_local = MirLocalId(2);
    let function = MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(1)),
        name: Some(interner.intern("specialized_refusal_kernel")),
        params: vec![
            MirParam {
                local: genus_local,
                name: Some(interner.intern("g")),
                ty: MirType::semantic(app),
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: lane_local,
                name: Some(interner.intern("lane")),
                ty: u32t,
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: genus_local,
                name: None,
                ty: MirType::semantic(app),
                mutable: false,
                span,
            },
            MirLocal {
                id: lane_local,
                name: None,
                ty: u32t,
                mutable: false,
                span,
            },
            MirLocal {
                id: read_local,
                name: None,
                ty: flag_ty,
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(read_local),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: crate::MirPlaceBase::Local(genus_local),
                            projections: vec![MirProjection::Field(flag)],
                        })),
                        ty: flag_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span,
    };
    let validated = ValidatedMir::new(
        crate::MirProgram {
            functions: vec![function],
        },
        validation,
    )
    .expect("the refusal fixture validates");
    assert!(
        MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .is_err(),
        "a boolean uniform field is refused at the ABI"
    );
    // The refusal is the layout resolver's named category, not a new one.
    let refusal = crate::resolve_struct_uniform_layout(
        MirType::semantic(app),
        validated.validation(),
        &[flag],
    )
    .expect_err("a boolean uniform field is not an admitted record encoding");
    assert_eq!(refusal, crate::StructLayoutRefusal::Bool);
}
