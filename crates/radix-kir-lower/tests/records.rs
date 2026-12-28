//! Records from `resolve_struct_layout`, on two struct shapes and the refusals.

use handroll::FxHashMap;
use radix_hir::DefId;
use radix_kir::types::{Field, VectorWidth};
use radix_kir::{Record, ScalarType, Type};
use radix_kir_lower::LowerError;
use radix_kir_lower::RefusalClass;
use radix_kir_lower::records::{record_for_genus, record_for_genus_fields, record_from_layout};
use radix_lexer::{Interner, Symbol};
use radix_mir::{
    MirInterner, MirType, MirValidationContext, StructLayoutRefusal, resolve_struct_layout,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type as HostType, TypeId, TypeTable};

const DEF: DefId = DefId(7);

struct Fixture {
    table: TypeTable,
    genus: TypeId,
    interner: Interner,
}

impl Fixture {
    fn new() -> Self {
        let mut table = TypeTable::new();
        let genus = table.intern(HostType::Struct(DEF));
        Self {
            table,
            genus,
            interner: Interner::new(),
        }
    }

    fn sized(&mut self, prim: Primitive, width: NumericWidth) -> TypeId {
        self.table.sized_numeric(prim, width)
    }

    fn vector(&mut self, element: TypeId, width: u64) -> TypeId {
        let width = self.table.intern_index(IndexExpr::Literal(width));
        self.table.intern(HostType::Vector(element, width))
    }

    fn bounded_array(&mut self, element: TypeId, capacity: u64) -> TypeId {
        let capacity = self.table.intern_index(IndexExpr::Literal(capacity));
        self.table.bounded_array(element, capacity)
    }

    /// Name the fields (interned, in declaration order) and build the context.
    fn context<'a>(
        &'a self,
        names: &[Symbol],
        fields: &[TypeId],
        with_interner: bool,
    ) -> MirValidationContext<'a> {
        let mut ctx = MirValidationContext::new(&self.table);
        let map: FxHashMap<Symbol, radix_mir::MirType> = names
            .iter()
            .zip(fields)
            .map(|(name, ty)| (*name, MirType::semantic(*ty)))
            .collect();
        ctx.struct_fields.insert(DEF, map);
        ctx.struct_field_order.insert(DEF, names.to_vec());
        if with_interner {
            ctx.interner = MirInterner::Borrowed(&self.interner);
        }
        ctx
    }

    fn names(&mut self, names: &[&str]) -> Vec<Symbol> {
        names
            .iter()
            .map(|name| self.interner.intern(name))
            .collect()
    }
}

fn scalar_field(name: &str, offset: u32, ty: ScalarType) -> Field {
    Field {
        name: name.to_owned(),
        offset,
        ty: Type::Scalar(ty),
    }
}

#[test]
fn nested_scalar_genus_fields_lower_to_nested_kir_records() {
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let i64_ty = fx.sized(Primitive::Int, NumericWidth::I64);
    let inner_ty = fx.table.intern(HostType::Struct(DefId(8)));
    let names = fx.names(&["before", "inner", "after"]);
    let inner_names = fx.names(&["wide", "small"]);
    let ctx = {
        let mut ctx = fx.context(&names, &[f32_ty, inner_ty, f32_ty], true);
        ctx.struct_fields.insert(
            DefId(8),
            [
                (inner_names[0], MirType::semantic(i64_ty)),
                (inner_names[1], MirType::semantic(f32_ty)),
            ]
            .into_iter()
            .collect(),
        );
        ctx.struct_field_order.insert(DefId(8), inner_names);
        ctx
    };
    let record = record_for_genus("outer", MirType::semantic(fx.genus), &ctx)
        .expect("nested genus KIR record");
    assert_eq!((record.size, record.align), (32, 8));
    assert_eq!(record.fields[1].offset, 8);
    let Type::Record(inner) = &record.fields[1].ty else {
        panic!("nested field must retain its KIR record type");
    };
    assert_eq!((inner.size, inner.align), (16, 8));
    assert_eq!(
        inner.fields.iter().map(|f| f.offset).collect::<Vec<_>>(),
        vec![0, 8]
    );
}

#[test]
fn a_scalar_and_vector_genus_becomes_a_record_with_the_resolvers_offsets() {
    // genus Particle { f32 mass; i32 id; vec2 position; vec4 colour; f32 charge }
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let i32_ty = fx.sized(Primitive::Int, NumericWidth::I32);
    let v2 = fx.vector(f32_ty, 2);
    let v4 = fx.vector(f32_ty, 4);
    let names = fx.names(&["mass", "id", "position", "colour", "charge"]);
    let ctx = fx.context(&names, &[f32_ty, i32_ty, v2, v4, f32_ty], true);
    let record = record_for_genus("particle", MirType::semantic(fx.genus), &ctx).expect("lowers");
    assert_eq!(
        record,
        Record {
            name: "particle".into(),
            size: 48,
            align: 16,
            fields: vec![
                scalar_field("mass", 0, ScalarType::F32),
                scalar_field("id", 4, ScalarType::I32),
                Field {
                    name: "position".into(),
                    offset: 8,
                    ty: Type::Vector {
                        elem: ScalarType::F32,
                        width: VectorWidth::W2
                    }
                },
                Field {
                    name: "colour".into(),
                    offset: 16,
                    ty: Type::Vector {
                        elem: ScalarType::F32,
                        width: VectorWidth::W4
                    }
                },
                scalar_field("charge", 32, ScalarType::F32),
            ],
        }
    );
    assert!(record.is_consistent());
    // The KIR record is the resolver's layout, not a second computation.
    let layout = resolve_struct_layout(MirType::semantic(fx.genus), &ctx).unwrap();
    assert_eq!((record.size, record.align), (layout.size, layout.align));
    for (kir, mir) in record.fields.iter().zip(&layout.fields) {
        assert_eq!(kir.offset, mir.offset);
        assert_eq!(kir.ty.size_bytes(), mir.size);
    }
}

#[test]
fn a_mixed_width_genus_keeps_its_padding() {
    // genus Row { u8 tag; i64 key; i16 delta; bf16 weight }
    let mut fx = Fixture::new();
    let u8_ty = fx.sized(Primitive::Int, NumericWidth::U8);
    let i64_ty = fx.sized(Primitive::Int, NumericWidth::I64);
    let i16_ty = fx.sized(Primitive::Int, NumericWidth::I16);
    let bf16_ty = fx.sized(Primitive::Float, NumericWidth::BF16);
    let names = fx.names(&["tag", "key", "delta", "weight"]);
    let ctx = fx.context(&names, &[u8_ty, i64_ty, i16_ty, bf16_ty], true);
    let record = record_for_genus("row", MirType::semantic(fx.genus), &ctx).expect("lowers");
    assert_eq!(
        record.fields.iter().map(|f| f.offset).collect::<Vec<_>>(),
        vec![0, 8, 16, 18]
    );
    assert_eq!((record.size, record.align), (24, 8));
    assert_eq!(
        record
            .fields
            .iter()
            .map(|f| f.ty.clone())
            .collect::<Vec<_>>(),
        vec![
            Type::Scalar(ScalarType::U8),
            Type::Scalar(ScalarType::I64),
            Type::Scalar(ScalarType::I16),
            Type::Scalar(ScalarType::Bf16)
        ]
    );
    assert!(record.is_consistent());
}

#[test]
fn field_names_come_from_declaration_order_not_symbol_order() {
    // Interned in reverse of declaration, so a symbol-ordered build would swap the fields.
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let u8_ty = fx.sized(Primitive::Int, NumericWidth::U8);
    let second = fx.interner.intern("second");
    let first = fx.interner.intern("first");
    let ctx = fx.context(&[first, second], &[u8_ty, f32_ty], true);
    let record = record_for_genus("pair", MirType::semantic(fx.genus), &ctx).unwrap();
    assert_eq!(record.fields[0].name, "first");
    assert_eq!(record.fields[0].ty, Type::Scalar(ScalarType::U8));
    assert_eq!(
        (record.fields[1].name.as_str(), record.fields[1].offset),
        ("second", 4)
    );
}

#[test]
fn a_field_with_no_kir_type_is_refused_by_name() {
    let mut fx = Fixture::new();
    let f16 = fx.sized(Primitive::Float, NumericWidth::F16);
    let i8_ty = fx.sized(Primitive::Int, NumericWidth::I8);
    let row = fx.bounded_array(i8_ty, 32);
    // An f16 scalar field maps to KIR ScalarType::F16; the inline array field is still refused.
    let names = fx.names(&["scale"]);
    let ctx = fx.context(&names, &[f16], true);
    let f16_rec = record_for_genus("scale_only", MirType::semantic(fx.genus), &ctx)
        .expect("f16 field lowers to KIR");
    assert_eq!(f16_rec.fields[0].ty, Type::Scalar(ScalarType::F16));
    let names = fx.names(&["scale", "quants"]);
    let ctx = fx.context(&names, &[f16, row], true);
    let error = record_for_genus("block", MirType::semantic(fx.genus), &ctx).unwrap_err();
    assert_eq!(
        error,
        LowerError::RecordField {
            field: "quants".into(),
            reason: "an inline fixed-size array field has no KIR type",
            class: RefusalClass::Impossible
        }
    );
    assert_eq!(error.class(), RefusalClass::Impossible);
    // The array field alone is refused for its own reason.
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let names = fx.names(&["scale", "quants"]);
    let ctx = fx.context(&names, &[f32_ty, row], true);
    let error = record_for_genus("block", MirType::semantic(fx.genus), &ctx).unwrap_err();
    let LowerError::RecordField {
        field,
        reason,
        class,
    } = &error
    else {
        panic!("expected a refusal naming the field, got {error:?}")
    };
    assert_eq!(field, "quants");
    assert!(reason.contains("array"), "{reason}");
    assert_eq!(*class, RefusalClass::Impossible);
}

#[test]
fn the_resolvers_refusals_arrive_by_name() {
    let mut fx = Fixture::new();
    let f64_ty = fx.sized(Primitive::Float, NumericWidth::F64);
    let names = fx.names(&["x"]);
    let ctx = fx.context(&names, &[f64_ty], true);
    assert_eq!(
        record_for_genus("r", MirType::semantic(fx.genus), &ctx),
        Err(LowerError::Layout {
            refusal: StructLayoutRefusal::F64,
            class: RefusalClass::Impossible
        })
    );
    let not_a_genus = MirType::semantic(f64_ty);
    assert_eq!(
        record_for_genus("r", not_a_genus, &ctx),
        Err(LowerError::Layout {
            refusal: StructLayoutRefusal::NotAClass,
            class: RefusalClass::Internal
        })
    );
}

#[test]
fn a_vector_field_whose_size_is_not_its_width_is_refused() {
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let v4 = fx.vector(f32_ty, 4);
    let names = fx.names(&["colour"]);
    let ctx = fx.context(&names, &[v4], true);
    let mut layout = resolve_struct_layout(MirType::semantic(fx.genus), &ctx).unwrap();
    assert!(record_from_layout("r", &layout, &["colour"]).is_ok());
    // A vector of 4 floats is 16 bytes; a layout that says 8 does not agree.
    layout.fields[0].size = 8;
    assert!(matches!(
        record_from_layout("r", &layout, &["colour"]),
        Err(LowerError::RecordField { .. })
    ));
}

#[test]
fn a_context_without_an_interner_cannot_name_fields() {
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let names = fx.names(&["x"]);
    let ctx = fx.context(&names, &[f32_ty], false);
    assert_eq!(
        record_for_genus("r", MirType::semantic(fx.genus), &ctx),
        Err(LowerError::NoInterner)
    );
    // The layout-level entry needs no interner: the caller names the fields.
    let layout = resolve_struct_layout(MirType::semantic(fx.genus), &ctx).unwrap();
    let record = record_from_layout("r", &layout, &["x"]).unwrap();
    assert_eq!(record.fields, vec![scalar_field("x", 0, ScalarType::F32)]);
    assert!(matches!(
        record_from_layout("r", &layout, &["x", "y"]),
        Err(LowerError::RecordField { .. })
    ));
}

#[test]
fn d64_field_maps_to_i64_in_a_kir_record() {
    let mut fx = Fixture::new();
    let d64_ty = fx.sized(Primitive::Int, NumericWidth::D64);
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let names = fx.names(&["price", "weight"]);
    let ctx = fx.context(&names, &[d64_ty, f32_ty], true);
    let record = record_for_genus("quote", MirType::semantic(fx.genus), &ctx).expect("lowers");
    assert_eq!(record.fields[0].name, "price");
    assert_eq!(record.fields[0].ty, Type::Scalar(ScalarType::I64));
    assert_eq!(record.fields[0].offset, 0);
    assert_eq!(record.fields[1].name, "weight");
    assert_eq!(record.fields[1].ty, Type::Scalar(ScalarType::F32));
    assert_eq!(record.fields[1].offset, 8);
    assert!(record.is_consistent());
}

#[test]
fn record_for_genus_fields_strips_unselected_fields() {
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let bool_ty = fx.table.primitive(Primitive::Bool);
    let v2 = fx.vector(f32_ty, 2);
    let names = fx.names(&["unused_scalar", "vec", "dead_bool"]);
    let ctx = fx.context(&names, &[f32_ty, v2, bool_ty], true);
    let record =
        record_for_genus_fields("cfg", MirType::semantic(fx.genus), Some(&[names[1]]), &ctx)
            .expect("dead bool and unused scalar are stripped");
    assert_eq!(record.size, 8);
    assert_eq!(record.fields.len(), 1);
    assert_eq!(record.fields[0].name, "vec");
    assert_eq!(
        record.fields[0].ty,
        Type::Vector {
            elem: ScalarType::F32,
            width: VectorWidth::W2
        }
    );
}

#[test]
fn flattened_class_kernel_lowers_tensors_vectors_and_strips_dead_fields() {
    use radix_kir::{Determinism, KernelTier, Param, Target};
    use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
    use radix_lexer::Span;
    use radix_mir::{
        MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId,
        MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
        MirPlaceBase, MirProjection, MirStatement, MirStatementKind, MirTerminator,
        MirTerminatorKind, MirValue, MirValueId, MirValueKind,
    };

    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let bool_ty = fx.table.primitive(Primitive::Bool);
    let u32_ty = fx.sized(Primitive::Int, NumericWidth::U32);
    let vacuum = fx.table.primitive(Primitive::Void);
    let v2 = fx.vector(f32_ty, 2);
    let shape4 = fx.table.intern_index(IndexExpr::Literal(4));
    let tensor4 = fx.table.tensor_with_shape(f32_ty, shape4);
    let names = fx.names(&["src", "dst", "coeffs", "unused_tensor", "unused_bool"]);

    let view_local = MirLocalId(0);
    let lane_local = MirLocalId(1);
    let tmp_src = MirLocalId(2);
    let tmp_coeff = MirLocalId(3);
    let span = Span::default();
    let guard_cmp = MirPlace::local(MirLocalId(4));

    let value = |id: u32, kind: MirValueKind, ty: TypeId| MirValue {
        id: MirValueId(id),
        kind,
        ty: MirType::semantic(ty),
        span,
    };
    let field_elem = |field: Symbol| MirPlace {
        base: MirPlaceBase::Local(view_local),
        projections: vec![
            MirProjection::Field(field),
            MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane_local))),
        ],
    };
    let stmts = vec![
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(tmp_src),
                value: value(
                    1,
                    MirValueKind::Operand(MirOperand::Place(field_elem(names[0]))),
                    f32_ty,
                ),
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(tmp_coeff),
                value: value(
                    2,
                    MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(view_local),
                        projections: vec![
                            MirProjection::Field(names[2]),
                            MirProjection::VectorLane(1),
                        ],
                    })),
                    f32_ty,
                ),
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: field_elem(names[1]),
                value: value(
                    3,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(tmp_src)),
                        rhs: MirOperand::Place(MirPlace::local(tmp_coeff)),
                    },
                    f32_ty,
                ),
            },
            span,
        },
    ];
    let guard_assign = MirStatement {
        kind: MirStatementKind::Assign {
            place: guard_cmp.clone(),
            value: value(
                0,
                MirValueKind::Binary {
                    op: MirBinOp::GtEq,
                    lhs: MirOperand::Place(MirPlace::local(lane_local)),
                    rhs: MirOperand::Constant(MirConstant::UInt(4)),
                },
                bool_ty,
            ),
        },
        span,
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(fx.interner.intern("view_kernel")),
        params: vec![
            MirParam {
                local: view_local,
                name: Some(fx.interner.intern("view")),
                ty: MirType::semantic(fx.genus),
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: lane_local,
                name: Some(fx.interner.intern("lane")),
                ty: MirType::semantic(u32_ty),
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: view_local,
                name: None,
                ty: MirType::semantic(fx.genus),
                mutable: true,
                span,
            },
            MirLocal {
                id: lane_local,
                name: None,
                ty: MirType::semantic(u32_ty),
                mutable: false,
                span,
            },
            MirLocal {
                id: tmp_src,
                name: None,
                ty: MirType::semantic(f32_ty),
                mutable: true,
                span,
            },
            MirLocal {
                id: tmp_coeff,
                name: None,
                ty: MirType::semantic(f32_ty),
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: MirType::semantic(bool_ty),
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![guard_assign],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(guard_cmp),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: stmts,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
        ],
        return_ty: MirType::semantic(vacuum),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let mut ctx = fx.context(&names, &[tensor4, tensor4, v2, tensor4, bool_ty], true);
    ctx.mutable_struct_fields
        .insert(DEF, [names[1]].into_iter().collect());
    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &ctx,
        &fx.interner,
    )
    .expect("flattened class signature succeeds");
    let kernel = LaneKernel {
        name: "view_kernel",
        function: &function,
        signature: &signature,
        context: &ctx,
        domain: Some(1), // `dst` is the second storage buffer (index 1)
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program =
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .expect("flattened class kernel lowers to KIR");
        let params = program.stages[0].params();
        assert_eq!(params.len(), 3, "only src, dst, and coeffs uniform record");
        assert!(matches!(params[0], Param::Buffer { .. }));
        assert!(matches!(params[1], Param::Buffer { .. }));
        assert!(matches!(
            &params[2],
            Param::Scalar {
                ty: Type::Record(rec),
                ..
            } if rec.size == 8 && rec.fields.len() == 1 && rec.fields[0].name == "coeffs"
        ));
    }
}

#[test]
fn record_for_genus_fields_preserves_multilevel_alias_layout_and_selection() {
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let i64_ty = fx.sized(Primitive::Int, NumericWidth::I64);
    let inner = fx.table.intern(HostType::Struct(DefId(8)));
    let deep = fx.table.intern(HostType::Struct(DefId(9)));
    let alias = fx.table.intern(HostType::Alias(DefId(10), inner));
    let names = fx.names(&["unused", "inner", "tail"]);
    let inner_names = fx.names(&["first", "deep"]);
    let deep_names = fx.names(&["wide"]);
    let mut ctx = fx.context(&names, &[f32_ty, alias, f32_ty], true);
    ctx.struct_fields.insert(
        DefId(8),
        [
            (inner_names[0], MirType::semantic(f32_ty)),
            (inner_names[1], MirType::semantic(deep)),
        ]
        .into_iter()
        .collect(),
    );
    ctx.struct_field_order.insert(DefId(8), inner_names);
    ctx.struct_fields.insert(
        DefId(9),
        [(deep_names[0], MirType::semantic(i64_ty))]
            .into_iter()
            .collect(),
    );
    ctx.struct_field_order.insert(DefId(9), deep_names);
    let record = record_for_genus_fields(
        "config",
        MirType::semantic(fx.genus),
        Some(&[names[2], names[1]]),
        &ctx,
    )
    .unwrap();
    assert_eq!((record.size, record.align), (24, 8));
    assert_eq!(
        record
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.offset))
            .collect::<Vec<_>>(),
        vec![("inner", 0), ("tail", 16)]
    );
    let Type::Record(inner) = &record.fields[0].ty else {
        panic!("inner record")
    };
    assert_eq!((inner.size, inner.align), (16, 8));
    assert_eq!(inner.fields[1].offset, 8);
    let Type::Record(deep) = &inner.fields[1].ty else {
        panic!("deep record")
    };
    assert_eq!(deep.fields, vec![scalar_field("wide", 0, ScalarType::I64)]);
}

#[test]
fn record_for_genus_fields_refuses_tensor_inside_selected_nested_record() {
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let dim = fx.table.intern_index(IndexExpr::Literal(4));
    let shape = fx.table.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = fx.table.tensor_with_shape(f32_ty, shape);
    let inner = fx.table.intern(HostType::Struct(DefId(8)));
    let names = fx.names(&["value", "inner"]);
    let inner_names = fx.names(&["tensor"]);
    let mut ctx = fx.context(&names, &[f32_ty, inner], true);
    ctx.struct_fields.insert(
        DefId(8),
        [(inner_names[0], MirType::semantic(tensor))]
            .into_iter()
            .collect(),
    );
    ctx.struct_field_order.insert(DefId(8), inner_names);
    assert!(matches!(
        record_for_genus_fields(
            "config",
            MirType::semantic(fx.genus),
            Some(&[names[1]]),
            &ctx
        ),
        Err(LowerError::Layout {
            refusal: StructLayoutRefusal::Tensor,
            ..
        })
    ));
    assert!(
        record_for_genus_fields(
            "config",
            MirType::semantic(fx.genus),
            Some(&[names[0]]),
            &ctx
        )
        .is_ok()
    );
}

#[test]
fn a_flattened_class_kernel_lowers_nested_scalar_and_vector_fields_to_flat_reads() {
    use radix_kir::{Determinism, KernelTier, Param, StageWork, Target};
    use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
    use radix_lexer::Span;
    use radix_mir::{
        MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId,
        MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
        MirPlaceBase, MirProjection, MirStatement, MirStatementKind, MirTerminator,
        MirTerminatorKind, MirValue, MirValueId, MirValueKind,
    };

    // class Deep { let f32 bias }
    // class Inner { let f32 factor; let Deep deep; let vector<f32, size 2> v2 }
    // class C { let tensor<f32, [4]> src; mut tensor<f32, [4]> dst; let Inner coeffs; let f32 unused }
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let bool_ty = fx.table.primitive(Primitive::Bool);
    let u32_ty = fx.sized(Primitive::Int, NumericWidth::U32);
    let vacuum = fx.table.primitive(Primitive::Void);
    let v2 = fx.vector(f32_ty, 2);
    let shape4 = fx.table.intern_index(IndexExpr::Literal(4));
    let tensor4 = fx.table.tensor_with_shape(f32_ty, shape4);
    let inner = fx.table.intern(HostType::Struct(DefId(8)));
    let deep = fx.table.intern(HostType::Struct(DefId(9)));

    let names = fx.names(&["src", "dst", "coeffs", "unused"]);
    let inner_names = fx.names(&["factor", "deep", "v2"]);
    let deep_names = fx.names(&["bias"]);
    let kernel_name = fx.interner.intern("nested_view_kernel");
    let view_name = fx.interner.intern("view");
    let lane_name = fx.interner.intern("lane");
    let mut ctx = fx.context(&names, &[tensor4, tensor4, inner, f32_ty], true);
    ctx.struct_fields.insert(
        DefId(8),
        [
            (inner_names[0], MirType::semantic(f32_ty)),
            (inner_names[1], MirType::semantic(deep)),
            (inner_names[2], MirType::semantic(v2)),
        ]
        .into_iter()
        .collect(),
    );
    ctx.struct_field_order.insert(DefId(8), inner_names.clone());
    ctx.struct_fields.insert(
        DefId(9),
        [(deep_names[0], MirType::semantic(f32_ty))]
            .into_iter()
            .collect(),
    );
    ctx.struct_field_order.insert(DefId(9), deep_names.clone());
    ctx.mutable_struct_fields
        .insert(DEF, [names[1]].into_iter().collect());

    let view_local = MirLocalId(0);
    let lane_local = MirLocalId(1);
    let tmp_src = MirLocalId(2);
    let tmp_factor = MirLocalId(3);
    let tmp_bias = MirLocalId(4);
    let tmp_lane = MirLocalId(5);
    let span = Span::default();
    let guard_cmp = MirPlace::local(MirLocalId(6));

    let value = |id: u32, kind: MirValueKind, ty: TypeId| MirValue {
        id: MirValueId(id),
        kind,
        ty: MirType::semantic(ty),
        span,
    };
    let field_elem = |field: Symbol| MirPlace {
        base: MirPlaceBase::Local(view_local),
        projections: vec![
            MirProjection::Field(field),
            MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(lane_local))),
        ],
    };
    let nested_read = |projections: Vec<MirProjection>| MirPlace {
        base: MirPlaceBase::Local(view_local),
        projections,
    };
    let stmts = vec![
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(tmp_src),
                value: value(
                    1,
                    MirValueKind::Operand(MirOperand::Place(field_elem(names[0]))),
                    f32_ty,
                ),
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(tmp_factor),
                value: value(
                    2,
                    MirValueKind::Operand(MirOperand::Place(nested_read(vec![
                        MirProjection::Field(names[2]),
                        MirProjection::Field(inner_names[0]),
                    ]))),
                    f32_ty,
                ),
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(tmp_bias),
                value: value(
                    3,
                    MirValueKind::Operand(MirOperand::Place(nested_read(vec![
                        MirProjection::Field(names[2]),
                        MirProjection::Field(inner_names[1]),
                        MirProjection::Field(deep_names[0]),
                    ]))),
                    f32_ty,
                ),
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(tmp_lane),
                value: value(
                    4,
                    MirValueKind::Operand(MirOperand::Place(nested_read(vec![
                        MirProjection::Field(names[2]),
                        MirProjection::Field(inner_names[2]),
                        MirProjection::VectorLane(1),
                    ]))),
                    f32_ty,
                ),
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: field_elem(names[1]),
                value: value(
                    5,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(tmp_src)),
                        rhs: MirOperand::Place(MirPlace::local(tmp_factor)),
                    },
                    f32_ty,
                ),
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: field_elem(names[1]),
                value: value(
                    6,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(tmp_lane)),
                        rhs: MirOperand::Place(MirPlace::local(tmp_bias)),
                    },
                    f32_ty,
                ),
            },
            span,
        },
    ];
    let guard_assign = MirStatement {
        kind: MirStatementKind::Assign {
            place: guard_cmp.clone(),
            value: value(
                0,
                MirValueKind::Binary {
                    op: MirBinOp::GtEq,
                    lhs: MirOperand::Place(MirPlace::local(lane_local)),
                    rhs: MirOperand::Constant(MirConstant::UInt(4)),
                },
                bool_ty,
            ),
        },
        span,
    };
    let mut locals = vec![
        MirLocal {
            id: view_local,
            name: None,
            ty: MirType::semantic(fx.genus),
            mutable: true,
            span,
        },
        MirLocal {
            id: lane_local,
            name: None,
            ty: MirType::semantic(u32_ty),
            mutable: false,
            span,
        },
        MirLocal {
            id: tmp_src,
            name: None,
            ty: MirType::semantic(f32_ty),
            mutable: true,
            span,
        },
        MirLocal {
            id: tmp_factor,
            name: None,
            ty: MirType::semantic(f32_ty),
            mutable: true,
            span,
        },
        MirLocal {
            id: tmp_bias,
            name: None,
            ty: MirType::semantic(f32_ty),
            mutable: true,
            span,
        },
        MirLocal {
            id: tmp_lane,
            name: None,
            ty: MirType::semantic(f32_ty),
            mutable: true,
            span,
        },
        MirLocal {
            id: MirLocalId(6),
            name: None,
            ty: MirType::semantic(bool_ty),
            mutable: true,
            span,
        },
    ];
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(kernel_name),
        params: vec![
            MirParam {
                local: view_local,
                name: Some(view_name),
                ty: MirType::semantic(fx.genus),
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: lane_local,
                name: Some(lane_name),
                ty: MirType::semantic(u32_ty),
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: std::mem::take(&mut locals),
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![guard_assign],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(guard_cmp),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: stmts,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
        ],
        return_ty: MirType::semantic(vacuum),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &ctx,
        &fx.interner,
    )
    .expect("nested class signature succeeds");
    let kernel = LaneKernel {
        name: "nested_view_kernel",
        function: &function,
        signature: &signature,
        context: &ctx,
        domain: Some(1), // `dst` is the second storage buffer
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program =
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .unwrap_or_else(|error| panic!("{target:?}: {error}"));
        let params = program.stages[0].params();
        assert_eq!(params.len(), 3, "src, dst, and the nested uniform record");
        assert!(matches!(params[0], Param::Buffer { .. }));
        assert!(matches!(params[1], Param::Buffer { .. }));
        let Param::Scalar { ty, .. } = &params[2] else {
            panic!("{target:?}: the third parameter is not a record");
        };
        let Type::Record(record) = ty else {
            panic!("{target:?}: the nested uniform is not a record");
        };
        // The nested class flattens into one field per leaf, at the leaf's
        // absolute offset in the packed bytes: `factor` at 0, the deep `bias`
        // at 4 (the nested class's own packing), and `v2` at 8.
        assert_eq!((record.size, record.align), (16, 8));
        let flat: Vec<(&str, u32)> = record
            .fields
            .iter()
            .map(|field| (field.name.as_str(), field.offset))
            .collect();
        assert_eq!(
            flat,
            vec![
                ("coeffs.factor", 0),
                ("coeffs.deep.bias", 4),
                ("coeffs.v2", 8)
            ]
        );
        assert!(record.is_consistent());
        // The body reads every leaf through one FieldOf at its flat name.
        let StageWork::Kernel(kernel) = &program.stages[0].work else {
            panic!("{target:?}: no kernel stage");
        };
        let read: Vec<String> = kernel
            .record_fields_read()
            .into_iter()
            .map(|(_, field)| field)
            .collect();
        assert_eq!(
            read,
            vec![
                "coeffs.deep.bias".to_owned(),
                "coeffs.factor".to_owned(),
                "coeffs.v2".to_owned(),
            ]
        );
        assert!(program.stages[0].params().contains(&params[2]));
    }
}

#[test]
fn a_structural_record_field_of_a_class_parameter_is_refused_by_name() {
    use radix_kir::{Determinism, KernelTier, Target};
    use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
    use radix_lexer::Span;
    use radix_mir::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirKernelSignature, MirLocal, MirLocalId,
        MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirStatement,
        MirStatementKind, MirTerminator, MirTerminatorKind, MirValue, MirValueId, MirValueKind,
    };

    // class C { mut tensor<f32, [4]> dst; let { bias: f32 } coeffs }
    // A structural record field has no class identity to walk by symbol, so
    // the lane lowering refuses it even though its layout resolves.
    let mut fx = Fixture::new();
    let f32_ty = fx.sized(Primitive::Float, NumericWidth::F32);
    let u32_ty = fx.sized(Primitive::Int, NumericWidth::U32);
    let vacuum = fx.table.primitive(Primitive::Void);
    let bool_ty = fx.table.primitive(Primitive::Bool);
    let shape4 = fx.table.intern_index(IndexExpr::Literal(4));
    let tensor4 = fx.table.tensor_with_shape(f32_ty, shape4);
    let leaf = fx.interner.intern("bias");
    let record_ty = fx.table.record([(leaf, f32_ty)]);

    let names = fx.names(&["dst", "coeffs"]);
    let kernel_name = fx.interner.intern("record_field_kernel");
    let view_name = fx.interner.intern("view");
    let lane_name = fx.interner.intern("lane");
    let mut ctx = fx.context(&names, &[tensor4, record_ty], true);
    ctx.mutable_struct_fields
        .insert(DEF, [names[0]].into_iter().collect());

    let view_local = MirLocalId(0);
    let lane_local = MirLocalId(1);
    let tmp = MirLocalId(2);
    let span = Span::default();
    let guard_cmp = MirPlace::local(MirLocalId(3));
    let guard_assign = MirStatement {
        kind: MirStatementKind::Assign {
            place: guard_cmp.clone(),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: radix_mir::MirBinOp::GtEq,
                    lhs: MirOperand::Place(MirPlace::local(lane_local)),
                    rhs: MirOperand::Constant(radix_mir::MirConstant::UInt(4)),
                },
                ty: MirType::semantic(bool_ty),
                span,
            },
        },
        span,
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(kernel_name),
        params: vec![
            MirParam {
                local: view_local,
                name: Some(view_name),
                ty: MirType::semantic(fx.genus),
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: lane_local,
                name: Some(lane_name),
                ty: MirType::semantic(u32_ty),
                mode: MirParamMode::Lane,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: view_local,
                name: None,
                ty: MirType::semantic(fx.genus),
                mutable: true,
                span,
            },
            MirLocal {
                id: lane_local,
                name: None,
                ty: MirType::semantic(u32_ty),
                mutable: false,
                span,
            },
            MirLocal {
                id: tmp,
                name: None,
                ty: MirType::semantic(record_ty),
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: MirType::semantic(bool_ty),
                mutable: true,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![guard_assign],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(guard_cmp),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(tmp),
                            value: MirValue {
                                id: MirValueId(1),
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(view_local),
                                    projections: vec![MirProjection::Field(names[1])],
                                })),
                                ty: MirType::semantic(record_ty),
                                span,
                            },
                        },
                        span,
                    },
                    // The mutable tensor field stays live as the output.
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace {
                                base: MirPlaceBase::Local(view_local),
                                projections: vec![
                                    MirProjection::Field(names[0]),
                                    MirProjection::ProvenIndex(MirOperand::Place(MirPlace::local(
                                        lane_local,
                                    ))),
                                ],
                            },
                            value: MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                    tmp,
                                ))),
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
            },
        ],
        return_ty: MirType::semantic(vacuum),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &ctx,
        &fx.interner,
    )
    .expect("a structural record field resolves a signature");
    let kernel = LaneKernel {
        name: "record_field_kernel",
        function: &function,
        signature: &signature,
        context: &ctx,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("a structural record field is refused");
    assert!(
        error
            .to_string()
            .contains("a structural record field of a record parameter"),
        "{error}"
    );
}
