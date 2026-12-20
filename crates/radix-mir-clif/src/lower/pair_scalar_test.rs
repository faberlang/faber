//! Unit tests for `pair_scalar` nonescaping two-integer record eligibility analysis.

use radix_hir::{DefId, HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirClosureCallee, MirClosureEnvironmentId, MirClosureValue,
    MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirDeviceBlockOp,
    MirEligibilityScopeOp, MirFunction, MirFunctionId, MirHostLaneCaptureMode, MirHostLaneLaunch,
    MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirOptionOp, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirSwitchCase, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirTypeCheckOp, MirUnOp, MirValue, MirValueId, MirValueKind,
};
use radix_types::{AppliedArg, NumericWidth, Primitive, Type, TypeTable};

use super::StructMeta;
use super::pair_scalar::{PairRejectReason, SlotId, analyze_construct, find_eligible_pairs};

struct Fixture {
    types: TypeTable,
    structs: StructMeta,
    int_ty: MirType,
    pair_def: DefId,
    pair_ty: MirType,
    slot_ty: MirType,
    field_a: Symbol,
    field_b: Symbol,
    field_c: Symbol,
    field_current: Symbol,
}

impl Fixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let int_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
        let pair_def = DefId(4096);
        let pair_ty = MirType::semantic(types.intern(Type::Struct(pair_def)));
        let slot_def = DefId(4097);
        let slot_ty = MirType::semantic(types.intern(Type::Struct(slot_def)));
        let field_a = interner.intern("a");
        let field_b = interner.intern("b");
        let field_c = interner.intern("c");
        let field_current = interner.intern("current");

        let mut structs = StructMeta::default();
        structs.order.insert(pair_def, vec![field_a, field_b]);
        structs.fields.insert(
            pair_def,
            [(field_a, int_ty), (field_b, int_ty)].into_iter().collect(),
        );
        structs.order.insert(slot_def, vec![field_current]);
        structs
            .fields
            .insert(slot_def, [(field_current, pair_ty)].into_iter().collect());

        Self {
            types,
            structs,
            int_ty,
            pair_def,
            pair_ty,
            slot_ty,
            field_a,
            field_b,
            field_c,
            field_current,
        }
    }

    fn pair_struct_stmt(&self, dest: MirPlace, a: MirOperand, b: MirOperand) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: dest,
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Struct(self.pair_def),
                    ty: self.pair_ty,
                    fields: MirAggregateFields::Named(vec![
                        MirNamedOperand {
                            name: self.field_a,
                            value: a,
                        },
                        MirNamedOperand {
                            name: self.field_b,
                            value: b,
                        },
                    ]),
                },
            },
            span: Span::default(),
        }
    }

    fn pair_field_place(&self, base: MirPlaceBase, field: Symbol) -> MirPlace {
        MirPlace {
            base,
            projections: vec![MirProjection::Field(field)],
        }
    }

    fn assign_operand(
        &self,
        id: u32,
        dest: MirPlace,
        ty: MirType,
        operand: MirOperand,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place: dest,
                value: MirValue {
                    id: MirValueId(id),
                    kind: MirValueKind::Operand(operand),
                    ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }
    }

    fn assign_binary(
        &self,
        id: u32,
        dest: MirPlace,
        ty: MirType,
        op: MirBinOp,
        lhs: MirOperand,
        rhs: MirOperand,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place: dest,
                value: MirValue {
                    id: MirValueId(id),
                    kind: MirValueKind::Binary { op, lhs, rhs },
                    ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }
    }

    fn convert_stmt(
        &self,
        dest: Option<MirPlace>,
        source_ty: MirType,
        target_ty: MirType,
        arg: MirOperand,
        recovery: Option<MirOperand>,
        recovery_block: Option<MirBlockId>,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: dest,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: Some(HirStoreSite {
                            kind: HirStoreKind::Return,
                            slot: None,
                            inferred_from: None,
                            inferred_text: None,
                        }),
                        flavor: MirConversionFlavor::Runtime,
                        source_ty,
                        target_ty,
                        params: Vec::new(),
                        recovery,
                        recovery_block,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![arg],
                    return_ty: target_ty,
                },
            },
            span: Span::default(),
        }
    }

    fn func(
        &self,
        params: Vec<MirParam>,
        locals: Vec<MirLocal>,
        temps: Vec<MirTemp>,
        stmts: Vec<MirStatement>,
        terminator: MirTerminatorKind,
    ) -> MirFunction {
        MirFunction {
            id: MirFunctionId(0),
            name: Some(self.field_a),
            source: None,
            params,
            locals,
            temps,
            return_ty: self.int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: stmts,
                terminator: MirTerminator {
                    kind: terminator,
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            span: Span::default(),
        }
    }

    fn int_param(&self, id: u32, name: Symbol) -> MirParam {
        MirParam {
            local: MirLocalId(id),
            name: Some(name),
            ty: self.int_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }
    }

    fn local(&self, id: u32, ty: MirType, mutable: bool) -> MirLocal {
        MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable,
            span: Span::default(),
        }
    }

    fn temp(&self, id: u32, ty: MirType) -> MirTemp {
        MirTemp {
            id: MirTempId(id),
            ty,
            span: Span::default(),
        }
    }

    /// Build the exact lowered MIR shape of #234's `sum_pair_record(int a, int b) -> int`:
    ///   0: Construct t0 = Pair { a: l0, b: l1 }
    ///   1: Assign l2 = v0(Temp(t0))
    ///   2: Assign t1 = v1(Binary Add(l2.a, l2.b))
    ///   3: RuntimeCall t2 = Convert(Temp(t1)) -> int (return store)
    ///   terminator: Return(Some(Temp(t2)))
    fn sum_pair_record_fn(&self) -> MirFunction {
        let l0 = MirPlace::local(MirLocalId(0));
        let l1 = MirPlace::local(MirLocalId(1));
        let l2 = MirPlace::local(MirLocalId(2));
        let t0 = MirPlace::temp(MirTempId(0));
        let t1 = MirPlace::temp(MirTempId(1));
        let t2 = MirPlace::temp(MirTempId(2));
        let stmts = vec![
            self.pair_struct_stmt(t0, MirOperand::Place(l0), MirOperand::Place(l1)),
            self.assign_operand(0, l2, self.pair_ty, MirOperand::Temp(MirTempId(0))),
            self.assign_binary(
                1,
                t1,
                self.int_ty,
                MirBinOp::Add,
                MirOperand::Place(
                    self.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), self.field_a),
                ),
                MirOperand::Place(
                    self.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), self.field_b),
                ),
            ),
            self.convert_stmt(
                Some(t2),
                self.int_ty,
                self.int_ty,
                MirOperand::Temp(MirTempId(1)),
                None,
                None,
            ),
        ];
        self.func(
            vec![
                self.int_param(0, self.field_a),
                self.int_param(1, self.field_b),
            ],
            vec![self.local(2, self.pair_ty, false)],
            vec![
                self.temp(0, self.pair_ty),
                self.temp(1, self.int_ty),
                self.temp(2, self.int_ty),
            ],
            stmts,
            MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
        )
    }
}

#[test]
fn accepts_issue_234_sum_pair_record_shape() {
    let f = Fixture::new();
    let func = f.sum_pair_record_fn();
    let eligible = find_eligible_pairs(&func, &f.types, &f.structs);
    assert_eq!(eligible.len(), 1);
    let pair = &eligible[0];
    assert_eq!(pair.block, MirBlockId(0));
    assert_eq!(pair.construct_stmt_idx, 0);
    assert_eq!(pair.struct_def, f.pair_def);
    assert_eq!(pair.construct_dest, SlotId::Temp(MirTempId(0)));
    assert_eq!(pair.move_stmts, vec![1]);
    assert_eq!(pair.carrier, SlotId::Local(MirLocalId(2)));
    assert!(pair.source_order_matches_schema);
    assert!(!pair.read_in_return);
    assert_eq!(pair.last_use_stmt_idx, Some(2));
    assert_eq!(pair.fields[0].slot_index, 0);
    assert_eq!(pair.fields[0].name, f.field_a);
    assert_eq!(
        pair.fields[0].operand,
        MirOperand::Place(MirPlace::local(MirLocalId(0)))
    );
    assert_eq!(pair.fields[1].slot_index, 1);
    assert_eq!(pair.fields[1].name, f.field_b);
    assert_eq!(
        pair.fields[1].operand,
        MirOperand::Place(MirPlace::local(MirLocalId(1)))
    );
    assert_eq!(pair.field_reads.len(), 2);
    assert_eq!(pair.field_reads[0].slot_index, 0);
    assert_eq!(pair.field_reads[0].stmt_idx, Some(2));
    assert_eq!(pair.field_reads[1].slot_index, 1);
    assert_eq!(pair.field_reads[1].stmt_idx, Some(2));
}

#[test]
fn accepts_direct_temp_reads_and_multi_step_temp_chain() {
    let f = Fixture::new();
    let l0 = MirPlace::local(MirLocalId(0));
    let l1 = MirPlace::local(MirLocalId(1));
    let t0 = MirPlace::temp(MirTempId(0));
    let t1 = MirPlace::temp(MirTempId(1));
    let direct = f.func(
        vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        Vec::new(),
        vec![f.temp(0, f.pair_ty), f.temp(1, f.int_ty)],
        vec![
            f.pair_struct_stmt(
                t0,
                MirOperand::Place(l0.clone()),
                MirOperand::Place(l1.clone()),
            ),
            f.assign_binary(
                0,
                t1,
                f.int_ty,
                MirBinOp::Add,
                MirOperand::Place(f.pair_field_place(MirPlaceBase::Temp(MirTempId(0)), f.field_a)),
                MirOperand::Place(f.pair_field_place(MirPlaceBase::Temp(MirTempId(0)), f.field_b)),
            ),
        ],
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
    );
    let pair =
        analyze_construct(&direct, &f.types, &f.structs, 0, 0).expect("eligible direct temp");
    assert!(pair.move_stmts.is_empty());
    assert_eq!(pair.carrier, SlotId::Temp(MirTempId(0)));

    let chained = f.func(
        vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        vec![f.local(2, f.pair_ty, false)],
        vec![
            f.temp(0, f.pair_ty),
            f.temp(1, f.pair_ty),
            f.temp(2, f.int_ty),
        ],
        vec![
            f.pair_struct_stmt(
                MirPlace::temp(MirTempId(0)),
                MirOperand::Place(l0),
                MirOperand::Place(l1),
            ),
            f.assign_operand(
                0,
                MirPlace::temp(MirTempId(1)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(0)),
            ),
            f.assign_operand(
                1,
                MirPlace::local(MirLocalId(2)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(1)),
            ),
            f.assign_binary(
                2,
                MirPlace::temp(MirTempId(2)),
                f.int_ty,
                MirBinOp::Add,
                MirOperand::Place(
                    f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
                ),
                MirOperand::Place(
                    f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_b),
                ),
            ),
        ],
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
    );
    let pair = analyze_construct(&chained, &f.types, &f.structs, 0, 0).expect("eligible chain");
    assert_eq!(pair.move_stmts, vec![1, 2]);
    assert_eq!(pair.carrier, SlotId::Local(MirLocalId(2)));
}

#[test]
fn accepts_field_reads_in_return_unary_operand_convert_and_multiple_pairs() {
    let f = Fixture::new();
    let p_a = MirOperand::Place(f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a));
    let p_b = MirOperand::Place(f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_b));
    let ret_read = f.func(
        vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        vec![f.local(2, f.pair_ty, false)],
        vec![f.temp(0, f.pair_ty)],
        vec![
            f.pair_struct_stmt(
                MirPlace::temp(MirTempId(0)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ),
            f.assign_operand(
                0,
                MirPlace::local(MirLocalId(2)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(0)),
            ),
        ],
        MirTerminatorKind::Return(Some(p_a.clone())),
    );
    let pair =
        analyze_construct(&ret_read, &f.types, &f.structs, 0, 0).expect("eligible return field");
    assert!(pair.read_in_return);
    assert_eq!(pair.last_use_stmt_idx, None);

    let separate = f.func(
        vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        vec![f.local(2, f.pair_ty, false), f.local(3, f.int_ty, false)],
        vec![
            f.temp(0, f.pair_ty),
            f.temp(1, f.int_ty),
            f.temp(2, f.int_ty),
        ],
        vec![
            f.pair_struct_stmt(
                MirPlace::temp(MirTempId(0)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ),
            f.assign_operand(
                0,
                MirPlace::local(MirLocalId(2)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(0)),
            ),
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(1)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Unary {
                            op: MirUnOp::Neg,
                            operand: p_a,
                        },
                        ty: f.int_ty,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            },
            f.convert_stmt(
                Some(MirPlace::local(MirLocalId(3))),
                f.int_ty,
                f.int_ty,
                p_b,
                None,
                None,
            ),
            f.assign_binary(
                2,
                MirPlace::temp(MirTempId(2)),
                f.int_ty,
                MirBinOp::Add,
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Place(MirPlace::local(MirLocalId(3))),
            ),
        ],
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
    );
    let pair =
        analyze_construct(&separate, &f.types, &f.structs, 0, 0).expect("eligible separate reads");
    assert_eq!(pair.field_reads.len(), 2);
    assert_eq!(pair.last_use_stmt_idx, Some(3));

    // Two independent pairs in one block are both accepted.
    let two_pairs = f.func(
        vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        vec![f.local(2, f.pair_ty, false), f.local(3, f.pair_ty, false)],
        vec![
            f.temp(0, f.pair_ty),
            f.temp(1, f.pair_ty),
            f.temp(2, f.int_ty),
        ],
        vec![
            f.pair_struct_stmt(
                MirPlace::temp(MirTempId(0)),
                MirOperand::Constant(MirConstant::Int(1)),
                MirOperand::Constant(MirConstant::Int(2)),
            ),
            f.assign_operand(
                0,
                MirPlace::local(MirLocalId(2)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(0)),
            ),
            f.pair_struct_stmt(
                MirPlace::temp(MirTempId(1)),
                MirOperand::Constant(MirConstant::Int(3)),
                MirOperand::Constant(MirConstant::Int(4)),
            ),
            f.assign_operand(
                1,
                MirPlace::local(MirLocalId(3)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(1)),
            ),
            f.assign_binary(
                2,
                MirPlace::temp(MirTempId(2)),
                f.int_ty,
                MirBinOp::Add,
                MirOperand::Place(
                    f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
                ),
                MirOperand::Place(
                    f.pair_field_place(MirPlaceBase::Local(MirLocalId(3)), f.field_b),
                ),
            ),
        ],
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
    );
    assert_eq!(
        find_eligible_pairs(&two_pairs, &f.types, &f.structs).len(),
        2
    );
}

#[test]
fn preserves_schema_evaluation_order_and_snapshot_semantics() {
    let f = Fixture::new();
    // Reversed named fields in MIR: { b: xs[0], a: l0 }, followed by mutation of l0 before reading.
    let mut types = f.types.clone();
    let list_ty_id = types.intern(Type::Array(f.int_ty.semantic_id()));
    let xs_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    };
    let reversed = MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Struct(f.pair_def),
                ty: f.pair_ty,
                fields: MirAggregateFields::Named(vec![
                    MirNamedOperand {
                        name: f.field_b,
                        value: MirOperand::Place(xs_place.clone()),
                    },
                    MirNamedOperand {
                        name: f.field_a,
                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                ]),
            },
        },
        span: Span::default(),
    };
    let func = f.func(
        vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(f.field_a),
                ty: f.int_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(f.field_b),
                ty: MirType::semantic(list_ty_id),
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        vec![f.local(2, f.pair_ty, false)],
        vec![f.temp(0, f.pair_ty), f.temp(1, f.int_ty)],
        vec![
            reversed,
            f.assign_operand(
                0,
                MirPlace::local(MirLocalId(2)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(0)),
            ),
            f.assign_operand(
                1,
                MirPlace::local(MirLocalId(0)),
                f.int_ty,
                MirOperand::Constant(MirConstant::Int(99)),
            ),
            f.assign_binary(
                2,
                MirPlace::temp(MirTempId(1)),
                f.int_ty,
                MirBinOp::Add,
                MirOperand::Place(
                    f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
                ),
                MirOperand::Place(
                    f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_b),
                ),
            ),
        ],
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
    );
    let pair = analyze_construct(&func, &types, &f.structs, 0, 0).expect("eligible snapshot");
    assert!(!pair.source_order_matches_schema);
    assert_eq!(pair.construct_stmt_idx, 0);
    // Ordered strictly in StructMeta::order ([a, b]) to match named_aggregate.
    assert_eq!(pair.fields[0].name, f.field_a);
    assert_eq!(
        pair.fields[0].operand,
        MirOperand::Place(MirPlace::local(MirLocalId(0)))
    );
    assert_eq!(pair.fields[1].name, f.field_b);
    assert_eq!(pair.fields[1].operand, MirOperand::Place(xs_place));
}

#[test]
fn accepts_supported_narrow_and_signed_integer_fields() {
    let mut f = Fixture::new();
    let widths = [
        NumericWidth::I8,
        NumericWidth::I16,
        NumericWidth::I32,
        NumericWidth::I64,
        NumericWidth::U8,
        NumericWidth::U16,
        NumericWidth::U32,
    ];
    for width in widths {
        let ty = MirType::semantic(f.types.intern(Type::SizedNumeric(Primitive::Int, width)));
        f.structs.fields.insert(
            f.pair_def,
            [(f.field_a, ty), (f.field_b, ty)].into_iter().collect(),
        );
        let func = f.sum_pair_record_fn();
        assert!(
            analyze_construct(&func, &f.types, &f.structs, 0, 0).is_ok(),
            "width {width:?}"
        );
    }
    let signed_ty = MirType::semantic(f.types.intern(Type::Primitive(Primitive::Signed)));
    f.structs.fields.insert(
        f.pair_def,
        [(f.field_a, signed_ty), (f.field_b, signed_ty)]
            .into_iter()
            .collect(),
    );
    assert!(analyze_construct(&f.sum_pair_record_fn(), &f.types, &f.structs, 0, 0).is_ok());
}

#[test]
fn rejects_aliasing_and_hidden_temp_copies() {
    let f = Fixture::new();
    // pair_escape_slot: slot.current <- p
    let mut slot_esc = f.sum_pair_record_fn();
    slot_esc.params.push(MirParam {
        local: MirLocalId(3),
        name: None,
        ty: f.slot_ty,
        mode: MirParamMode::MutRef,
        span: Span::default(),
    });
    slot_esc.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            f.pair_field_place(MirPlaceBase::Local(MirLocalId(3)), f.field_current),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    assert_eq!(
        analyze_construct(&slot_esc, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Aliasing)
    );

    // User-level alias: let q = p; return p.a + q.b
    let mut alias_local = f.sum_pair_record_fn();
    alias_local.locals.push(f.local(3, f.pair_ty, false));
    alias_local.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::local(MirLocalId(3)),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    assert_eq!(
        analyze_construct(&alias_local, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Aliasing)
    );

    // Hidden copy into temp after local binding (even if dead).
    let mut dead_temp_copy = f.sum_pair_record_fn();
    dead_temp_copy.temps.push(f.temp(3, f.pair_ty));
    dead_temp_copy.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::temp(MirTempId(3)),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    assert_eq!(
        analyze_construct(&dead_temp_copy, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Aliasing)
    );

    // Forked temp copy right after Construct: t0 -> t_copy AND t0 -> l2.
    let mut forked = f.sum_pair_record_fn();
    forked.temps.push(f.temp(3, f.pair_ty));
    forked.blocks[0].statements.insert(
        1,
        f.assign_operand(
            10,
            MirPlace::temp(MirTempId(3)),
            f.pair_ty,
            MirOperand::Temp(MirTempId(0)),
        ),
    );
    assert_eq!(
        analyze_construct(&forked, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Aliasing)
    );

    // Hidden use through MirValueId defined by move statement (v0).
    let mut value_alias = f.sum_pair_record_fn();
    value_alias.locals.push(f.local(3, f.pair_ty, false));
    value_alias.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::local(MirLocalId(3)),
            f.pair_ty,
            MirOperand::Value(MirValueId(0)),
        ),
    );
    assert_eq!(
        analyze_construct(&value_alias, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Aliasing)
    );

    // Stored into an array aggregate.
    let mut in_array = f.sum_pair_record_fn();
    in_array.temps.push(f.temp(3, f.pair_ty));
    in_array.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(3)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: f.pair_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    )]),
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&in_array, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Aliasing)
    );

    // Redefining the move's MirValueId later in the block before returning the new value is NOT a false rejection.
    let mut redef_val = f.sum_pair_record_fn();
    redef_val.blocks[0].statements.push(f.assign_operand(
        0,
        MirPlace::temp(MirTempId(2)),
        f.int_ty,
        MirOperand::Constant(MirConstant::Int(7)),
    ));
    redef_val.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Value(MirValueId(0))));
    // Note: temp 2 is written twice now, so use a fresh temp 3 for the redefinition test.
    redef_val.blocks[0].statements.pop();
    redef_val.temps.push(f.temp(3, f.int_ty));
    redef_val.blocks[0].statements.push(f.assign_operand(
        0,
        MirPlace::temp(MirTempId(3)),
        f.int_ty,
        MirOperand::Constant(MirConstant::Int(7)),
    ));
    assert!(analyze_construct(&redef_val, &f.types, &f.structs, 0, 0).is_ok());
}

#[test]
fn rejects_identity_observation_direct_and_via_temp_copy() {
    let f = Fixture::new();

    let mut eq_fn = f.sum_pair_record_fn();
    eq_fn.temps.push(f.temp(3, f.int_ty));
    eq_fn.blocks[0].statements.insert(
        2,
        f.assign_binary(
            10,
            MirPlace::temp(MirTempId(3)),
            f.int_ty,
            MirBinOp::Eq,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    assert_eq!(
        analyze_construct(&eq_fn, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::IdentityObservation)
    );

    // TypeCheck (`est`).
    let mut typecheck = f.sum_pair_record_fn();
    typecheck.temps.push(f.temp(3, f.int_ty));
    typecheck.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                        positive: true,
                        ty: f.pair_ty,
                    }),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    return_ty: f.int_ty,
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&typecheck, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::IdentityObservation)
    );

    // Duplicate (`copy p`).
    let mut dup = f.sum_pair_record_fn();
    dup.temps.push(f.temp(3, f.pair_ty));
    dup.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(3))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Duplicate,
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    return_ty: f.pair_ty,
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&dup, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::IdentityObservation)
    );

    // MirOptionOp observing whole record.
    let mut opt_op = f.sum_pair_record_fn();
    opt_op.temps.push(f.temp(3, f.int_ty));
    opt_op.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(3)),
                value: MirValue {
                    id: MirValueId(10),
                    kind: MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(
                        MirPlace::local(MirLocalId(2)),
                    ))),
                    ty: f.int_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&opt_op, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::IdentityObservation)
    );

    // Hidden equality via temp copy.
    let mut hidden_eq = f.sum_pair_record_fn();
    hidden_eq.temps.push(f.temp(3, f.pair_ty));
    hidden_eq.temps.push(f.temp(4, f.int_ty));
    hidden_eq.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::temp(MirTempId(3)),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    hidden_eq.blocks[0].statements.insert(
        3,
        f.assign_binary(
            11,
            MirPlace::temp(MirTempId(4)),
            f.int_ty,
            MirBinOp::NotEq,
            MirOperand::Temp(MirTempId(3)),
            MirOperand::Temp(MirTempId(3)),
        ),
    );
    assert_eq!(
        analyze_construct(&hidden_eq, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::IdentityObservation)
    );
}

#[test]
fn rejects_mutation_and_reassignment() {
    let f = Fixture::new();
    // Field write: p.a <- 10
    let mut mutate = f.sum_pair_record_fn();
    mutate.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
            f.int_ty,
            MirOperand::Constant(MirConstant::Int(10)),
        ),
    );
    assert_eq!(
        analyze_construct(&mutate, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Mutation)
    );

    // Self-overwrite: p.a <- p.a + p.b
    let mut self_mut = f.sum_pair_record_fn();
    self_mut.blocks[0].statements[2] = f.assign_binary(
        1,
        f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
        f.int_ty,
        MirBinOp::Add,
        MirOperand::Place(f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a)),
        MirOperand::Place(f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_b)),
    );
    assert_eq!(
        analyze_construct(&self_mut, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::Mutation)
    );

    // Whole-slot reassignment from a second distinct constructor.
    let mut reassign = f.sum_pair_record_fn();
    reassign.temps.push(f.temp(3, f.pair_ty));
    reassign.blocks[0].statements.push(f.pair_struct_stmt(
        MirPlace::temp(MirTempId(3)),
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    ));
    reassign.blocks[0].statements.push(f.assign_operand(
        10,
        MirPlace::local(MirLocalId(2)),
        f.pair_ty,
        MirOperand::Temp(MirTempId(3)),
    ));
    assert_eq!(
        analyze_construct(&reassign, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ReassignedOrParameterSlot)
    );

    // Construct directly into projected field slot.
    let mut proj_dest = f.sum_pair_record_fn();
    proj_dest.params.push(MirParam {
        local: MirLocalId(3),
        name: None,
        ty: f.slot_ty,
        mode: MirParamMode::MutRef,
        span: Span::default(),
    });
    proj_dest.blocks[0].statements[0] = f.pair_struct_stmt(
        f.pair_field_place(MirPlaceBase::Local(MirLocalId(3)), f.field_current),
        MirOperand::Place(MirPlace::local(MirLocalId(0))),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(
        analyze_construct(&proj_dest, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::InvalidDestination)
    );
}

#[test]
fn rejects_calls_returns_closures_and_display_including_hidden_copies() {
    let f = Fixture::new();

    // Direct call with record (also matches genus `creo` hook pattern).
    let mut call_rec = f.sum_pair_record_fn();
    call_rec.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&call_rec, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::CallWithRecord)
    );

    // Hidden call via temp copy after Construct.
    let hidden_call = f.func(
        vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        Vec::new(),
        vec![f.temp(0, f.pair_ty), f.temp(1, f.pair_ty)],
        vec![
            f.pair_struct_stmt(
                MirPlace::temp(MirTempId(0)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ),
            f.assign_operand(
                0,
                MirPlace::temp(MirTempId(1)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(0)),
            ),
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Temp(MirTempId(1))],
                },
                span: Span::default(),
            },
        ],
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
    );
    assert_eq!(
        analyze_construct(&hidden_call, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::CallWithRecord)
    );

    // Hidden call via local -> temp copy.
    let mut hidden_call_local = f.sum_pair_record_fn();
    hidden_call_local.temps.push(f.temp(3, f.pair_ty));
    hidden_call_local.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::temp(MirTempId(3)),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    hidden_call_local.blocks[0].statements.insert(
        3,
        MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Temp(MirTempId(3))],
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&hidden_call_local, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::CallWithRecord)
    );

    // Hidden call via MirValueId (v0 from move).
    let mut hidden_call_val = f.sum_pair_record_fn();
    hidden_call_val.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Value(MirValueId(0))],
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&hidden_call_val, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::CallWithRecord)
    );

    // pair_escape_list: kept.append(p)
    let mut esc_list = f.sum_pair_record_fn();
    esc_list.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    return_ty: f.int_ty,
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&esc_list, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::CallWithRecord)
    );

    // pair_escape_return: return p
    let mut esc_ret = f.sum_pair_record_fn();
    esc_ret.return_ty = f.pair_ty;
    esc_ret.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))));
    assert_eq!(
        analyze_construct(&esc_ret, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ReturnOfRecord)
    );

    // Hidden return via temp copy.
    let mut hidden_ret = f.sum_pair_record_fn();
    hidden_ret.temps.push(f.temp(3, f.pair_ty));
    hidden_ret.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::temp(MirTempId(3)),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    hidden_ret.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(3))));
    assert_eq!(
        analyze_construct(&hidden_ret, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ReturnOfRecord)
    );

    // Closure environment capture.
    let mut closure_env = f.sum_pair_record_fn();
    closure_env.temps.push(f.temp(3, f.pair_ty));
    closure_env.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(3)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::ClosureEnvironment(MirClosureEnvironmentId(0)),
                    ty: f.pair_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    )]),
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&closure_env, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ClosureCapture)
    );

    // Closure value environment.
    let mut closure_val = f.sum_pair_record_fn();
    closure_val.temps.push(f.temp(3, f.pair_ty));
    closure_val.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(3)),
                value: MirValue {
                    id: MirValueId(10),
                    kind: MirValueKind::Closure(MirClosureValue {
                        function: MirFunctionId(1),
                        environment: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        environment_id: MirClosureEnvironmentId(0),
                    }),
                    ty: f.pair_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&closure_val, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ClosureCapture)
    );

    // Closure callee environment.
    let mut closure_callee = f.sum_pair_record_fn();
    closure_callee.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Closure(MirClosureCallee {
                    function: MirFunctionId(1),
                    environment: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    environment_id: MirClosureEnvironmentId(0),
                }),
                args: Vec::new(),
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&closure_callee, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ClosureCapture)
    );

    // Host lane launch capturing record.
    let mut host_lane = f.sum_pair_record_fn();
    host_lane.blocks[0].statements.insert(
        2,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                        body: MirFunctionId(1),
                        captures: vec![MirHostLaneCaptureMode::Owned],
                        min_parallel_lanes: 4,
                    }),
                    args: vec![
                        MirOperand::Constant(MirConstant::Int(16)),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    return_ty: f.int_ty,
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&host_lane, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ClosureCapture)
    );

    // Display / FormatString / FormatValue / Convert / TextBytesView.
    for intrinsic in [
        MirIntrinsic::FormatString {
            template: f.field_a,
        },
        MirIntrinsic::FormatValue { spec: f.field_a },
        MirIntrinsic::TextBytesView,
    ] {
        let mut display = f.sum_pair_record_fn();
        display.blocks[0].statements.insert(
            2,
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic,
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                        return_ty: f.int_ty,
                    },
                },
                span: Span::default(),
            },
        );
        assert_eq!(
            analyze_construct(&display, &f.types, &f.structs, 0, 0),
            Err(PairRejectReason::DisplayOrConversion)
        );
    }

    let mut conv_rec = f.sum_pair_record_fn();
    conv_rec.blocks[0].statements.insert(
        2,
        f.convert_stmt(
            None,
            f.pair_ty,
            f.int_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            None,
            None,
        ),
    );
    assert_eq!(
        analyze_construct(&conv_rec, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::DisplayOrConversion)
    );
}

#[test]
fn rejects_non_straight_line_cfg_joins_and_recovery_ambiguity() {
    let f = Fixture::new();

    // Branch terminator.
    let mut branch = f.sum_pair_record_fn();
    branch.blocks[0].terminator.kind = MirTerminatorKind::Branch {
        condition: MirOperand::Constant(MirConstant::Bool(true)),
        then_block: MirBlockId(1),
        else_block: MirBlockId(1),
    };
    branch.blocks.push(MirBlock {
        id: MirBlockId(1),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
            span: Span::default(),
        },
        span: Span::default(),
    });
    assert_eq!(
        analyze_construct(&branch, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::NonStraightLineCfg)
    );

    // Switch terminator.
    let mut switch = f.sum_pair_record_fn();
    switch.blocks[0].terminator.kind = MirTerminatorKind::Switch {
        value: MirOperand::Constant(MirConstant::Int(0)),
        cases: vec![MirSwitchCase {
            value: MirConstant::Int(0),
            target: MirBlockId(1),
        }],
        default: MirBlockId(1),
    };
    assert_eq!(
        analyze_construct(&switch, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::NonStraightLineCfg)
    );

    // Goto terminator.
    let mut goto = f.sum_pair_record_fn();
    goto.blocks[0].terminator.kind = MirTerminatorKind::Goto(MirBlockId(1));
    assert_eq!(
        analyze_construct(&goto, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::NonStraightLineCfg)
    );

    // Loop back-edge pointing to bb0.
    let mut loop_pred = f.sum_pair_record_fn();
    loop_pred.blocks.push(MirBlock {
        id: MirBlockId(1),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Goto(MirBlockId(0)),
            span: Span::default(),
        },
        span: Span::default(),
    });
    assert_eq!(
        analyze_construct(&loop_pred, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::NonStraightLineCfg)
    );

    // Non-entry block construct.
    let mut non_entry = f.sum_pair_record_fn();
    let entry_block = MirBlock {
        id: MirBlockId(1),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Goto(MirBlockId(0)),
            span: Span::default(),
        },
        span: Span::default(),
    };
    non_entry.blocks.insert(0, entry_block);
    assert_eq!(
        analyze_construct(&non_entry, &f.types, &f.structs, 1, 0),
        Err(PairRejectReason::NonStraightLineCfg)
    );

    // Mention in another block (even unreachable).
    let mut cross_block = f.sum_pair_record_fn();
    cross_block.blocks.push(MirBlock {
        id: MirBlockId(1),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(
                2,
            ))))),
            span: Span::default(),
        },
        span: Span::default(),
    });
    assert_eq!(
        analyze_construct(&cross_block, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::UnknownUse)
    );

    // Failable function, async, generator.
    let mut failable = f.sum_pair_record_fn();
    failable.error_ty = Some(f.int_ty);
    assert_eq!(
        analyze_construct(&failable, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::FailableFunction)
    );
    let mut async_fn = f.sum_pair_record_fn();
    async_fn.is_async = true;
    assert_eq!(
        analyze_construct(&async_fn, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::AsyncOrGeneratorFunction)
    );
    let mut gen_fn = f.sum_pair_record_fn();
    gen_fn.is_generator = true;
    assert_eq!(
        analyze_construct(&gen_fn, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::AsyncOrGeneratorFunction)
    );

    // Convert with recovery operand or recovery block in live window.
    let mut rec_op = f.sum_pair_record_fn();
    rec_op.blocks[0].statements.insert(
        2,
        f.convert_stmt(
            None,
            f.int_ty,
            f.int_ty,
            MirOperand::Constant(MirConstant::Int(1)),
            Some(MirOperand::Constant(MirConstant::Int(0))),
            None,
        ),
    );
    assert_eq!(
        analyze_construct(&rec_op, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::RecoveryAmbiguity)
    );

    let mut rec_block = f.sum_pair_record_fn();
    rec_block.blocks[0].statements.insert(
        2,
        f.convert_stmt(
            None,
            f.int_ty,
            f.int_ty,
            MirOperand::Constant(MirConstant::Int(1)),
            None,
            Some(MirBlockId(1)),
        ),
    );
    assert_eq!(
        analyze_construct(&rec_block, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::RecoveryAmbiguity)
    );

    // DeviceBlock / Suspend / EligibilityScope inside live window.
    for intrinsic in [
        MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Enter {
            omnia: false,
            handler: MirBlockId(1),
        }),
        MirIntrinsic::Suspend,
        MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Enter),
    ] {
        let mut scope = f.sum_pair_record_fn();
        scope.blocks[0].statements.insert(
            2,
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic,
                        args: Vec::new(),
                        return_ty: f.int_ty,
                    },
                },
                span: Span::default(),
            },
        );
        assert_eq!(
            analyze_construct(&scope, &f.types, &f.structs, 0, 0),
            Err(PairRejectReason::RecoveryAmbiguity)
        );
    }
}

#[test]
fn rejects_unsupported_schemas_field_types_and_unknown_uses() {
    let f = Fixture::new();

    // 1-field and 3-field records.
    let mut one_field = f.structs.clone();
    one_field.order.insert(f.pair_def, vec![f.field_a]);
    assert_eq!(
        analyze_construct(&f.sum_pair_record_fn(), &f.types, &one_field, 0, 0),
        Err(PairRejectReason::NotTwoFields)
    );

    let mut three_fields = f.structs.clone();
    three_fields
        .order
        .insert(f.pair_def, vec![f.field_a, f.field_b, f.field_c]);
    assert_eq!(
        analyze_construct(&f.sum_pair_record_fn(), &f.types, &three_fields, 0, 0),
        Err(PairRejectReason::NotTwoFields)
    );

    // Disallowed field types: u64, i128, u128, inf, float, bool, string, Option<int>.
    let mut types = f.types.clone();
    let bad_field_types = [
        types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)),
        types.intern(Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::SignedBits(128),
        )),
        types.intern(Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::UnsignedBits(128),
        )),
        types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)),
        types.intern(Type::Primitive(Primitive::Float)),
        types.intern(Type::Primitive(Primitive::Bool)),
        types.intern(Type::Primitive(Primitive::String)),
        types.intern(Type::Option(f.int_ty.semantic_id())),
    ];
    for bad in bad_field_types {
        let mut s = f.structs.clone();
        s.fields.insert(
            f.pair_def,
            [(f.field_a, f.int_ty), (f.field_b, MirType::semantic(bad))]
                .into_iter()
                .collect(),
        );
        assert_eq!(
            analyze_construct(&f.sum_pair_record_fn(), &types, &s, 0, 0),
            Err(PairRejectReason::NonIntegerField)
        );
    }

    // Omitted field (e.g., omitted optional), duplicate field, unknown field.
    let mut omitted = f.sum_pair_record_fn();
    omitted.blocks[0].statements[0] = MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Struct(f.pair_def),
                ty: f.pair_ty,
                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                    name: f.field_a,
                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                }]),
            },
        },
        span: Span::default(),
    };
    assert_eq!(
        analyze_construct(&omitted, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::IncompleteOrDuplicateFields)
    );

    let mut dup_field = f.sum_pair_record_fn();
    dup_field.blocks[0].statements[0] = MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Struct(f.pair_def),
                ty: f.pair_ty,
                fields: MirAggregateFields::Named(vec![
                    MirNamedOperand {
                        name: f.field_a,
                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    },
                    MirNamedOperand {
                        name: f.field_a,
                        value: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    },
                ]),
            },
        },
        span: Span::default(),
    };
    assert_eq!(
        analyze_construct(&dup_field, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::IncompleteOrDuplicateFields)
    );

    // Non-struct aggregate kinds: Record, Tuple, EnumVariant.
    for kind in [
        MirAggregateKind::Record,
        MirAggregateKind::Tuple,
        MirAggregateKind::EnumVariant(f.pair_def),
    ] {
        let mut non_struct = f.sum_pair_record_fn();
        if let MirStatementKind::Construct { aggregate, .. } =
            &mut non_struct.blocks[0].statements[0].kind
        {
            aggregate.kind = kind;
        }
        assert_eq!(
            analyze_construct(&non_struct, &f.types, &f.structs, 0, 0),
            Err(PairRejectReason::NotNamedStruct)
        );
    }

    // Applied/generic struct type.
    let applied_ty = MirType::semantic(types.intern(Type::Applied(
        f.pair_ty.semantic_id(),
        vec![AppliedArg::Type(f.int_ty.semantic_id())],
    )));
    let mut applied = f.sum_pair_record_fn();
    if let MirStatementKind::Construct { aggregate, .. } = &mut applied.blocks[0].statements[0].kind
    {
        aggregate.ty = applied_ty;
    }
    assert_eq!(
        analyze_construct(&applied, &types, &f.structs, 0, 0),
        Err(PairRejectReason::UnsupportedSchema)
    );

    // Unknown/nested projection read and zero reads.
    let mut nested = f.sum_pair_record_fn();
    nested.blocks[0].statements[2] = f.assign_operand(
        1,
        MirPlace::temp(MirTempId(1)),
        f.int_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(2)),
            projections: vec![
                MirProjection::Field(f.field_a),
                MirProjection::Field(f.field_b),
            ],
        }),
    );
    assert_eq!(
        analyze_construct(&nested, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::UnknownUse)
    );

    let unused = f.func(
        vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        vec![f.local(2, f.pair_ty, false)],
        vec![f.temp(0, f.pair_ty)],
        vec![
            f.pair_struct_stmt(
                MirPlace::temp(MirTempId(0)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ),
            f.assign_operand(
                0,
                MirPlace::local(MirLocalId(2)),
                f.pair_ty,
                MirOperand::Temp(MirTempId(0)),
            ),
        ],
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(0)))),
    );
    assert_eq!(
        analyze_construct(&unused, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::UnknownUse)
    );

    // Self-referential Construct: t0 = Pair { a: t0.a, b: l1 }
    let mut self_ref = f.sum_pair_record_fn();
    self_ref.blocks[0].statements[0] = f.pair_struct_stmt(
        MirPlace::temp(MirTempId(0)),
        MirOperand::Place(f.pair_field_place(MirPlaceBase::Temp(MirTempId(0)), f.field_a)),
        MirOperand::Place(MirPlace::local(MirLocalId(1))),
    );
    assert_eq!(
        analyze_construct(&self_ref, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::UnknownUse)
    );

    // p.a used as an index operand (xs[p.a]).
    let mut idx_use = f.sum_pair_record_fn();
    idx_use.locals.push(f.local(3, f.int_ty, false));
    idx_use.blocks[0].statements[2] = f.assign_operand(
        1,
        MirPlace::temp(MirTempId(1)),
        f.int_ty,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(3)),
            projections: vec![MirProjection::Index(MirOperand::Place(
                f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
            ))],
        }),
    );
    assert_eq!(
        analyze_construct(&idx_use, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::UnknownUse)
    );

    // p used inside TensorExtent.
    let mut extent_use = f.sum_pair_record_fn();
    extent_use.blocks[0].statements[2] = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(1)),
            value: MirValue {
                id: MirValueId(1),
                kind: MirValueKind::TensorExtent {
                    tensor: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    axis: 0,
                },
                ty: f.int_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    assert_eq!(
        analyze_construct(&extent_use, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::UnknownUse)
    );

    // Slot typed as Option<Pair> rather than Pair.
    let opt_pair_ty = MirType::semantic(types.intern(Type::Option(f.pair_ty.semantic_id())));
    let mut opt_slot = f.sum_pair_record_fn();
    opt_slot.locals[0].ty = opt_pair_ty;
    assert_eq!(
        analyze_construct(&opt_slot, &types, &f.structs, 0, 0),
        Err(PairRejectReason::UnsupportedSchema)
    );

    // Destination slot is a function parameter.
    let mut param_dest = f.sum_pair_record_fn();
    param_dest.params.push(MirParam {
        local: MirLocalId(2),
        name: None,
        ty: f.pair_ty,
        mode: MirParamMode::MutRef,
        span: Span::default(),
    });
    assert_eq!(
        analyze_construct(&param_dest, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ReassignedOrParameterSlot)
    );

    // Hidden FormatString & ClosureEnvironment through temp copies.
    let mut hidden_fmt = f.sum_pair_record_fn();
    hidden_fmt.temps.push(f.temp(3, f.pair_ty));
    hidden_fmt.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::temp(MirTempId(3)),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    hidden_fmt.blocks[0].statements.insert(
        3,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::FormatString {
                        template: f.field_a,
                    },
                    args: vec![MirOperand::Temp(MirTempId(3))],
                    return_ty: f.int_ty,
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&hidden_fmt, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::DisplayOrConversion)
    );

    let mut hidden_closure = f.sum_pair_record_fn();
    hidden_closure.temps.push(f.temp(3, f.pair_ty));
    hidden_closure.temps.push(f.temp(4, f.pair_ty));
    hidden_closure.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            MirPlace::temp(MirTempId(3)),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );
    hidden_closure.blocks[0].statements.insert(
        3,
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(MirTempId(4)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::ClosureEnvironment(MirClosureEnvironmentId(0)),
                    ty: f.pair_ty,
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
                        MirOperand::Temp(MirTempId(3)),
                    )]),
                },
            },
            span: Span::default(),
        },
    );
    assert_eq!(
        analyze_construct(&hidden_closure, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::ClosureCapture)
    );

    // Recovery conversion strictly AFTER last field read does not poison the dead record.
    let mut rec_after = f.sum_pair_record_fn();
    rec_after.blocks[0].statements.push(f.convert_stmt(
        None,
        f.int_ty,
        f.int_ty,
        MirOperand::Constant(MirConstant::Int(1)),
        Some(MirOperand::Constant(MirConstant::Int(0))),
        None,
    ));
    assert!(analyze_construct(&rec_after, &f.types, &f.structs, 0, 0).is_ok());

    // TryCall terminator rejects as NonStraightLineCfg.
    let mut try_call = f.sum_pair_record_fn();
    try_call.blocks[0].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::Function(MirFunctionId(1)),
        args: Vec::new(),
        ok_block: MirBlockId(1),
        error_place: MirPlace::local(MirLocalId(2)),
        error_block: MirBlockId(1),
    };
    assert_eq!(
        analyze_construct(&try_call, &f.types, &f.structs, 0, 0),
        Err(PairRejectReason::NonStraightLineCfg)
    );

    // Non-Construct statement rejected as NotNamedStruct.
    assert_eq!(
        analyze_construct(&f.sum_pair_record_fn(), &f.types, &f.structs, 0, 1),
        Err(PairRejectReason::NotNamedStruct)
    );
}
