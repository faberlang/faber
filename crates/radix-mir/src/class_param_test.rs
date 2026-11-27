use super::*;
use crate::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirParam,
    MirTerminator, MirTerminatorKind, MirValue, MirValueId,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

#[test]
fn class_param_use_strips_dead_fields_and_separates_tensors_from_uniforms() {
    let mut types = TypeTable::new();
    let f32_ty = types.intern(Type::SizedNumeric(
        Primitive::Fractus,
        radix_types::NumericWidth::F32,
    ));
    let vec_shape = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, vec_shape));
    let def_id = DefId(99);
    let struct_ty = types.intern(Type::Struct(def_id));

    let mut interner = Interner::new();
    let live_u = interner.intern("live_u");
    let dead_u = interner.intern("dead_u");
    let live_t = interner.intern("live_t");
    let dead_t = interner.intern("dead_t");
    let writable_t = interner.intern("writable_t");

    let mut validation = MirValidationContext::new(&types);
    validation
        .struct_field_order
        .insert(def_id, vec![live_u, dead_u, live_t, dead_t, writable_t]);
    let mut fields = FxHashMap::default();
    fields.insert(live_u, MirType::semantic(f32_ty));
    fields.insert(dead_u, MirType::semantic(f32_ty));
    fields.insert(live_t, MirType::semantic(tensor_ty));
    fields.insert(dead_t, MirType::semantic(tensor_ty));
    fields.insert(writable_t, MirType::semantic(tensor_ty));
    validation.struct_fields.insert(def_id, fields);
    let mut muts = FxHashSet::default();
    muts.insert(writable_t);
    validation.mutable_struct_fields.insert(def_id, muts);

    let span = Span::default();
    let p_local = MirLocalId(0);
    let tmp_local = MirLocalId(1);
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: p_local,
            name: None,
            ty: MirType::semantic(struct_ty),
            mode: MirParamMode::MutRef,
            span,
        }],
        locals: vec![
            MirLocal {
                id: p_local,
                name: None,
                ty: MirType::semantic(struct_ty),
                mutable: false,
                span,
            },
            MirLocal {
                id: tmp_local,
                name: None,
                ty: MirType::semantic(f32_ty),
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
                        place: MirPlace::local(tmp_local),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(p_local),
                                projections: vec![MirProjection::Field(live_u)],
                            })),
                            ty: MirType::semantic(f32_ty),
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(p_local),
                            projections: vec![
                                MirProjection::Field(writable_t),
                                MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                            ],
                        },
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(p_local),
                                projections: vec![
                                    MirProjection::Field(live_t),
                                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(0))),
                                ],
                            })),
                            ty: MirType::semantic(f32_ty),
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
        return_ty: MirType::semantic(types.primitive(Primitive::Vacuum)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span,
    };

    let uses = collect_class_param_uses(&function, &validation);
    let info = uses.get(&p_local).expect("class use recorded");
    assert_eq!(info.uniform_fields, vec![live_u]);
    assert_eq!(info.tensor_fields.len(), 2);
    assert_eq!(info.tensor_fields[0].field, live_t);
    assert!(!info.tensor_fields[0].writable);
    assert!(!info.tensor_fields[0].written_in_body);
    assert_eq!(info.tensor_fields[1].field, writable_t);
    assert!(info.tensor_fields[1].writable);
    assert!(info.tensor_fields[1].written_in_body);
}
