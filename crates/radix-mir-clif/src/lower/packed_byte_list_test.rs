//! Positive and negative MIR eligibility fixtures for Issue #240 (Epic #225).
//!
//! Pins the closed use set (`Construct`, `Append`, `Length`, scalar `b8` indexed
//! read) and verifies that aliases, parameters, borrowed byte views, bounded/ranged
//! lists, non-`b8` elements, escapes, generic/indirect calls, raw views, indexed
//! writes, conversions, unsupported collection ops, spreads, non-linear temp handoffs,
//! and self-referential ops are all excluded with explicit rejection reasons.

use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCallee, MirClosureCapture, MirClosureEnvironmentId, MirClosureValue,
    MirCollectionOp, MirConstant, MirConversion, MirFunction, MirFunctionId, MirHostLaneLaunch,
    MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirOptionOp, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirUnOp,
    MirValue, MirValueId, MirValueKind,
};
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, SemanticMutability, TypeTable};

use super::{PackedByteListAnalysis, PackedByteListFacts, PackedByteListRejection};

struct ByteTypes {
    table: TypeTable,
    b8: MirType,
    u8_ty: MirType,
    int: MirType,
    bool_ty: MirType,
    void_ty: MirType,
    byte_list: MirType,
    byte_list_ref: MirType,
    byte_list_mut_ref: MirType,
    bounded_bytes: MirType,
    bounded_array: MirType,
    ranged_array: MirType,
    bytes_prim: MirType,
    b16_list: MirType,
    u8_list: MirType,
    byte_opt: MirType,
    byte_list_opt: MirType,
    range_tuple: MirType,
    string_ty: MirType,
}

impl ByteTypes {
    fn new() -> Self {
        let mut table = TypeTable::new();
        let b8_id = table.bits(BitsWidth::B8);
        let b16_id = table.bits(BitsWidth::B16);
        let u8_id = table.sized_numeric(Primitive::Int, NumericWidth::U8);
        let int_id = table.primitive(Primitive::Int);
        let bool_id = table.primitive(Primitive::Bool);
        let void_id = table.primitive(Primitive::Void);
        let byte_list_id = table.array(b8_id);
        let byte_list_ref_id = table.reference(SemanticMutability::Immutable, byte_list_id);
        let byte_list_mut_ref_id = table.reference(SemanticMutability::Mutable, byte_list_id);
        let cap = table.intern_index(IndexExpr::Literal(16));
        let bounded_bytes_id = table.bounded_octeti(cap);
        let bounded_array_id = table.bounded_array(b8_id, cap);
        let ranged_array_id = table.ranged_array(b8_id, 0, Some(16));
        let bytes_prim_id = table.primitive(Primitive::Bytes);
        let b16_list_id = table.array(b16_id);
        let u8_list_id = table.array(u8_id);
        let byte_opt_id = table.option(b8_id);
        let byte_list_opt_id = table.option(byte_list_id);
        let range_tuple_id = table.tuple(vec![int_id, int_id]);
        let string_id = table.primitive(Primitive::String);
        Self {
            table,
            b8: MirType::semantic(b8_id),
            u8_ty: MirType::semantic(u8_id),
            int: MirType::semantic(int_id),
            bool_ty: MirType::semantic(bool_id),
            void_ty: MirType::semantic(void_id),
            byte_list: MirType::semantic(byte_list_id),
            byte_list_ref: MirType::semantic(byte_list_ref_id),
            byte_list_mut_ref: MirType::semantic(byte_list_mut_ref_id),
            bounded_bytes: MirType::semantic(bounded_bytes_id),
            bounded_array: MirType::semantic(bounded_array_id),
            ranged_array: MirType::semantic(ranged_array_id),
            bytes_prim: MirType::semantic(bytes_prim_id),
            b16_list: MirType::semantic(b16_list_id),
            u8_list: MirType::semantic(u8_list_id),
            byte_opt: MirType::semantic(byte_opt_id),
            byte_list_opt: MirType::semantic(byte_list_opt_id),
            range_tuple: MirType::semantic(range_tuple_id),
            string_ty: MirType::semantic(string_id),
        }
    }
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn local(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: Span::default(),
    }
}

fn temp(id: u32, ty: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty,
        span: Span::default(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind,
            span: Span::default(),
        },
        span: Span::default(),
    }
}

fn make_fn(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps,
        blocks,
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn construct_list(dest: MirPlace, ty: MirType, items: Vec<MirAggregateItem>) -> MirStatement {
    stmt(MirStatementKind::Construct {
        destination: dest,
        aggregate: MirAggregate {
            kind: MirAggregateKind::Array,
            ty,
            fields: MirAggregateFields::Ordered(items),
        },
    })
}

fn assign_operand(dest: MirPlace, value_id: u32, op: MirOperand, ty: MirType) -> MirStatement {
    stmt(MirStatementKind::Assign {
        place: dest,
        value: MirValue {
            id: MirValueId(value_id),
            kind: MirValueKind::Operand(op),
            ty,
            span: Span::default(),
        },
    })
}

fn append_stmt(buf: MirLocalId, elem: MirOperand, void_ty: MirType) -> MirStatement {
    stmt(MirStatementKind::RuntimeCall {
        destination: None,
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Append),
            args: vec![MirOperand::Place(MirPlace::local(buf)), elem],
            return_ty: void_ty,
        },
    })
}

fn len_stmt(dest: MirPlace, buf: MirLocalId, int_ty: MirType) -> MirStatement {
    stmt(MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Length),
            args: vec![MirOperand::Place(MirPlace::local(buf))],
            return_ty: int_ty,
        },
    })
}

fn index_call_stmt(
    dest: MirPlace,
    buf: MirLocalId,
    index: MirOperand,
    return_ty: MirType,
) -> MirStatement {
    stmt(MirStatementKind::RuntimeCall {
        destination: Some(dest),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Index),
            args: vec![MirOperand::Place(MirPlace::local(buf)), index],
            return_ty,
        },
    })
}

fn indexed_place(buf: MirLocalId, index: MirOperand, proven: bool) -> MirPlace {
    let projection = if proven {
        MirProjection::ProvenIndex(index)
    } else {
        MirProjection::Index(index)
    };
    MirPlace {
        base: MirPlaceBase::Local(buf),
        projections: vec![projection],
    }
}

/// Positive: exact shape emitted by `radix-mir-lower` for a local byte checksum loop:
/// fresh `Temp(0)` -> `Assign` to `Local(0)`, `Append`, `Length`, `ProvenIndex` read.
#[test]
fn admits_lowered_checksum_loop_via_linear_temp_and_proven_index() {
    let t = ByteTypes::new();
    let buf = MirLocalId(0);
    let len_l = MirLocalId(1);
    let byte_l = MirLocalId(2);
    let idx_l = MirLocalId(3);
    let func = make_fn(
        vec![],
        vec![
            local(0, t.byte_list, true),
            local(1, t.int, false),
            local(2, t.b8, false),
            local(3, t.int, false),
        ],
        vec![temp(0, t.byte_list)],
        vec![block(
            0,
            vec![
                construct_list(MirPlace::temp(MirTempId(0)), t.byte_list, vec![]),
                assign_operand(
                    MirPlace::local(buf),
                    0,
                    MirOperand::Temp(MirTempId(0)),
                    t.byte_list,
                ),
                append_stmt(buf, MirOperand::Constant(MirConstant::Int(0)), t.void_ty),
                append_stmt(buf, MirOperand::Constant(MirConstant::Int(255)), t.void_ty),
                len_stmt(MirPlace::local(len_l), buf, t.int),
                assign_operand(
                    MirPlace::local(idx_l),
                    1,
                    MirOperand::Constant(MirConstant::Int(1)),
                    t.int,
                ),
                assign_operand(
                    MirPlace::local(byte_l),
                    2,
                    MirOperand::Place(indexed_place(
                        buf,
                        MirOperand::Place(MirPlace::local(idx_l)),
                        true,
                    )),
                    t.b8,
                ),
                // Also admit unchecked projection and scalar CollectionOp::Index.
                assign_operand(
                    MirPlace::local(byte_l),
                    3,
                    MirOperand::Place(indexed_place(
                        buf,
                        MirOperand::Constant(MirConstant::Int(0)),
                        false,
                    )),
                    t.b8,
                ),
                index_call_stmt(
                    MirPlace::local(byte_l),
                    buf,
                    MirOperand::Constant(MirConstant::Int(0)),
                    t.b8,
                ),
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(len_l)))),
        )],
        t.int,
    );

    let analysis = PackedByteListAnalysis::analyze(&func, &t.table);
    assert_eq!(
        analysis.facts(buf),
        Some(PackedByteListFacts {
            construction_count: 1,
            append_count: 2,
            length_count: 1,
            index_read_count: 3,
            proven_index_read_count: 1,
        })
    );
    assert_eq!(analysis.rejection(buf), None);
    assert_eq!(analysis.temp_owner(MirTempId(0)), Some(buf));
    let admitted = analysis.admitted_slots();
    assert!(admitted.contains(&super::super::Slot::Local(buf)));
    assert!(admitted.contains(&super::super::Slot::Temp(MirTempId(0))));
    assert!(!admitted.contains(&super::super::Slot::Local(len_l)));
}

/// Positive: direct construction into `Local(0)` with literal bytes (`0`, `255`),
/// followed by returning a scalar `b8` element (NOT the buffer itself).
#[test]
fn admits_direct_construction_and_scalar_element_return() {
    let t = ByteTypes::new();
    let buf = MirLocalId(0);
    let func = make_fn(
        vec![],
        vec![local(0, t.byte_list, false)],
        vec![],
        vec![block(
            0,
            vec![construct_list(
                MirPlace::local(buf),
                t.byte_list,
                vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(0))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(255))),
                ],
            )],
            MirTerminatorKind::Return(Some(MirOperand::Place(indexed_place(
                buf,
                MirOperand::Constant(MirConstant::Int(1)),
                false,
            )))),
        )],
        t.b8,
    );

    let analysis = PackedByteListAnalysis::analyze(&func, &t.table);
    assert_eq!(
        analysis.facts(buf),
        Some(PackedByteListFacts {
            construction_count: 1,
            append_count: 0,
            length_count: 0,
            index_read_count: 1,
            proven_index_read_count: 0,
        })
    );
}

/// Negative: parameters, borrowed `ref list<b8>`, bounded/ranged lists, `bytes`,
/// non-`b8` lists, and optional byte lists are all rejected by type/role.
#[test]
fn rejects_non_owned_or_non_unbounded_byte_list_candidates() {
    let t = ByteTypes::new();
    let func = make_fn(
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: t.byte_list,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        vec![
            local(0, t.byte_list, false),
            local(1, t.byte_list_ref, false),
            local(2, t.byte_list_mut_ref, true),
            local(3, t.bounded_bytes, true),
            local(4, t.bounded_array, true),
            local(5, t.ranged_array, true),
            local(6, t.bytes_prim, true),
            local(7, t.b16_list, true),
            local(8, t.u8_list, true),
            local(9, t.byte_list_opt, true),
        ],
        vec![],
        vec![block(0, vec![], MirTerminatorKind::Return(None))],
        t.void_ty,
    );

    let analysis = PackedByteListAnalysis::analyze(&func, &t.table);
    assert!(analysis.eligible().is_empty());
    assert_eq!(
        analysis.rejection(MirLocalId(0)),
        Some(PackedByteListRejection::IsParameter)
    );
    for id in 1..=9 {
        assert_eq!(
            analysis.rejection(MirLocalId(id)),
            Some(PackedByteListRejection::NotOwnedUnboundedByteList),
            "local {id} must be rejected"
        );
    }
}

/// Negative: async, generator, and shader functions are excluded.
#[test]
fn rejects_async_generator_and_shader_functions() {
    let t = ByteTypes::new();
    let buf = MirLocalId(0);
    for mode in 0..3 {
        let mut func = make_fn(
            vec![],
            vec![local(0, t.byte_list, true)],
            vec![],
            vec![block(
                0,
                vec![construct_list(MirPlace::local(buf), t.byte_list, vec![])],
                MirTerminatorKind::Return(None),
            )],
            t.void_ty,
        );
        match mode {
            0 => func.is_async = true,
            1 => func.is_generator = true,
            _ => func.shader_stage = Some(radix_mir::MirKernelShaderStage::Compute),
        }
        let analysis = PackedByteListAnalysis::analyze(&func, &t.table);
        assert_eq!(
            analysis.rejection(buf),
            Some(PackedByteListRejection::UnsupportedFunctionKind)
        );
    }
}

/// Negative: aliasing, `MirValueId` reuse, non-linear temp handoff, and uninitialized locals.
#[test]
fn rejects_aliases_and_non_linear_construction() {
    let t = ByteTypes::new();
    let buf = MirLocalId(0);
    let alias = MirLocalId(1);

    // Alias via assignment RHS: `alias ← buf`.
    let alias_rhs = make_fn(
        vec![],
        vec![local(0, t.byte_list, true), local(1, t.byte_list, false)],
        vec![],
        vec![block(
            0,
            vec![
                construct_list(MirPlace::local(buf), t.byte_list, vec![]),
                assign_operand(
                    MirPlace::local(alias),
                    0,
                    MirOperand::Place(MirPlace::local(buf)),
                    t.byte_list,
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        t.void_ty,
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&alias_rhs, &t.table).rejection(buf),
        Some(PackedByteListRejection::AliasedByAssignment)
    );

    // Fresh temp read twice before assignment: non-linear handoff.
    let temp_reused = make_fn(
        vec![],
        vec![local(0, t.byte_list, true), local(1, t.byte_list, false)],
        vec![temp(0, t.byte_list)],
        vec![block(
            0,
            vec![
                construct_list(MirPlace::temp(MirTempId(0)), t.byte_list, vec![]),
                assign_operand(
                    MirPlace::local(buf),
                    0,
                    MirOperand::Temp(MirTempId(0)),
                    t.byte_list,
                ),
                assign_operand(
                    MirPlace::local(alias),
                    1,
                    MirOperand::Temp(MirTempId(0)),
                    t.byte_list,
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        t.void_ty,
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&temp_reused, &t.table).rejection(buf),
        Some(PackedByteListRejection::TempNotLinear)
    );

    // Cross-block temp handoff: rejected.
    let cross_block = make_fn(
        vec![],
        vec![local(0, t.byte_list, true)],
        vec![temp(0, t.byte_list)],
        vec![
            block(
                0,
                vec![construct_list(
                    MirPlace::temp(MirTempId(0)),
                    t.byte_list,
                    vec![],
                )],
                MirTerminatorKind::Goto(MirBlockId(1)),
            ),
            block(
                1,
                vec![assign_operand(
                    MirPlace::local(buf),
                    0,
                    MirOperand::Temp(MirTempId(0)),
                    t.byte_list,
                )],
                MirTerminatorKind::Return(None),
            ),
        ],
        t.void_ty,
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&cross_block, &t.table).rejection(buf),
        Some(PackedByteListRejection::TempNotLinear)
    );

    // Block-local MirValueId reused after `Assign` into `buf`.
    let value_reused = make_fn(
        vec![],
        vec![local(0, t.byte_list, true), local(1, t.byte_list, false)],
        vec![temp(0, t.byte_list)],
        vec![block(
            0,
            vec![
                construct_list(MirPlace::temp(MirTempId(0)), t.byte_list, vec![]),
                assign_operand(
                    MirPlace::local(buf),
                    0,
                    MirOperand::Temp(MirTempId(0)),
                    t.byte_list,
                ),
                assign_operand(
                    MirPlace::local(alias),
                    1,
                    MirOperand::Value(MirValueId(0)),
                    t.byte_list,
                ),
            ],
            MirTerminatorKind::Return(None),
        )],
        t.void_ty,
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&value_reused, &t.table).rejection(buf),
        Some(PackedByteListRejection::AliasedByAssignment)
    );

    // Spread construction: `[spread other]`.
    let spread = make_fn(
        vec![MirParam {
            local: MirLocalId(1),
            name: None,
            ty: t.byte_list,
            mode: MirParamMode::Ref,
            span: Span::default(),
        }],
        vec![local(0, t.byte_list, true), local(1, t.byte_list, false)],
        vec![],
        vec![block(
            0,
            vec![construct_list(
                MirPlace::local(buf),
                t.byte_list,
                vec![MirAggregateItem::Spread(MirOperand::Place(
                    MirPlace::local(MirLocalId(1)),
                ))],
            )],
            MirTerminatorKind::Return(None),
        )],
        t.void_ty,
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&spread, &t.table).rejection(buf),
        Some(PackedByteListRejection::SpreadConstruction)
    );

    // Never constructed.
    let uninit = make_fn(
        vec![],
        vec![local(0, t.byte_list, true)],
        vec![],
        vec![block(0, vec![], MirTerminatorKind::Return(None))],
        t.void_ty,
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&uninit, &t.table).rejection(buf),
        Some(PackedByteListRejection::NoFreshConstruction)
    );
}

/// Negative: escapes through return, call (including generic/ref ABI), try_call,
/// host-lane launch, aggregate/closure capture, option, value op, conversion, raw view.
#[test]
fn rejects_escapes_and_raw_views() {
    let t = ByteTypes::new();
    let buf = MirLocalId(0);
    let tmp = MirLocalId(1);
    let interner = Interner::new();
    let _ = interner;

    let wrap = |extra: Vec<MirStatement>, term: MirTerminatorKind| {
        let mut stmts = vec![construct_list(MirPlace::local(buf), t.byte_list, vec![])];
        stmts.extend(extra);
        make_fn(
            vec![],
            vec![
                local(0, t.byte_list, true),
                local(1, t.int, true),
                local(2, t.byte_opt, true),
                local(3, t.byte_list_ref, true),
            ],
            vec![],
            vec![block(0, stmts, term)],
            t.byte_list,
        )
    };

    // Return escape.
    let f = wrap(
        vec![],
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(buf)))),
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesReturn)
    );

    // Call escape (covers generic ABI crossings and `ref list<b8>` params).
    let f = wrap(
        vec![stmt(MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Definition {
                source: DefId(99),
                type_args: vec![t.byte_list],
            },
            args: vec![MirOperand::Place(MirPlace::local(buf))],
        })],
        MirTerminatorKind::Return(None),
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesCall)
    );

    // TryCall escape.
    let f = wrap(
        vec![],
        MirTerminatorKind::TryCall {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![MirOperand::Place(MirPlace::local(buf))],
            ok_block: MirBlockId(0),
            error_place: MirPlace::local(tmp),
            error_block: MirBlockId(0),
        },
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesCall)
    );

    // HostLaneLaunch escape.
    let f = wrap(
        vec![stmt(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                    body: MirFunctionId(1),
                    captures: vec![radix_mir::MirHostLaneCaptureMode::Ref],
                    min_parallel_lanes: 1,
                }),
                args: vec![
                    MirOperand::Constant(MirConstant::Int(4)),
                    MirOperand::Place(MirPlace::local(buf)),
                ],
                return_ty: t.void_ty,
            },
        })],
        MirTerminatorKind::Return(None),
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesCall)
    );

    // Aggregate / closure-environment escape.
    let f = wrap(
        vec![stmt(MirStatementKind::Construct {
            destination: MirPlace::local(tmp),
            aggregate: MirAggregate {
                kind: MirAggregateKind::ClosureEnvironment(MirClosureEnvironmentId(0)),
                ty: t.int,
                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                    name: Interner::new().intern("buf"),
                    value: MirOperand::Place(MirPlace::local(buf)),
                }]),
            },
        })],
        MirTerminatorKind::Return(None),
    );
    let _ = (
        MirClosureCapture {
            source: DefId(0),
            name: Interner::new().intern("buf"),
            ty: t.byte_list,
            source_place: MirPlace::local(buf),
            mode: radix_mir::MirCaptureMode::Shared,
        },
        MirClosureValue {
            function: MirFunctionId(1),
            environment: MirOperand::Place(MirPlace::local(tmp)),
            environment_id: MirClosureEnvironmentId(0),
        },
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesAggregate)
    );

    // Option escape.
    let f = wrap(
        vec![stmt(MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(MirPlace::local(
                    buf,
                )))),
                ty: t.byte_list_opt,
                span: Span::default(),
            },
        })],
        MirTerminatorKind::Return(None),
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesOption)
    );

    // Value binary op escape (e.g. `buf ≅ other`).
    let f = wrap(
        vec![stmt(MirStatementKind::Assign {
            place: MirPlace::local(tmp),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: MirOperand::Place(MirPlace::local(buf)),
                    rhs: MirOperand::Place(MirPlace::local(buf)),
                },
                ty: t.bool_ty,
                span: Span::default(),
            },
        })],
        MirTerminatorKind::Return(None),
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesValueOp)
    );

    // Raw borrowed view escape (`ByteViewChecked` and `TextBytesView`).
    let f = wrap(
        vec![stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(3))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked),
                args: vec![
                    MirOperand::Place(MirPlace::local(buf)),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                return_ty: t.byte_list_ref,
            },
        })],
        MirTerminatorKind::Return(None),
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesRawView)
    );

    // Conversion escape (`buf ↦ string`).
    let f = wrap(
        vec![stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(tmp)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    source_ty: t.byte_list,
                    target_ty: t.string_ty,
                    flavor: radix_mir::MirConversionFlavor::Runtime,
                    recovery_block: None,
                    store: None,
                    recovery: None,
                    struct_defaults: vec![],
                    params: vec![],
                }),
                args: vec![MirOperand::Place(MirPlace::local(buf))],
                return_ty: t.string_ty,
            },
        })],
        MirTerminatorKind::Return(None),
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesConversion)
    );

    // Scalar element conversion `(buf[i] ↦ u8)` MUST stay admitted!
    let f_scalar_conv = make_fn(
        vec![],
        vec![local(0, t.byte_list, true), local(1, t.u8_ty, true)],
        vec![],
        vec![block(
            0,
            vec![
                construct_list(MirPlace::local(buf), t.byte_list, vec![]),
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(tmp)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(MirConversion {
                            source_ty: t.b8,
                            target_ty: t.u8_ty,
                            flavor: radix_mir::MirConversionFlavor::Runtime,
                            recovery_block: None,
                            store: None,
                            recovery: None,
                            struct_defaults: vec![],
                            params: vec![],
                        }),
                        args: vec![MirOperand::Place(indexed_place(
                            buf,
                            MirOperand::Constant(MirConstant::Int(0)),
                            true,
                        ))],
                        return_ty: t.u8_ty,
                    },
                }),
            ],
            MirTerminatorKind::Return(None),
        )],
        t.void_ty,
    );
    assert_eq!(
        PackedByteListAnalysis::analyze(&f_scalar_conv, &t.table).facts(buf),
        Some(PackedByteListFacts {
            construction_count: 1,
            append_count: 0,
            length_count: 0,
            index_read_count: 1,
            proven_index_read_count: 1,
        })
    );
}

/// Negative: indexed write, range/optional index, unsupported mutation/collection ops,
/// and self-referential ops are all excluded.
#[test]
fn rejects_unsupported_mutations_range_index_and_self_reference() {
    let t = ByteTypes::new();
    let buf = MirLocalId(0);
    let out = MirLocalId(1);
    let opt = MirLocalId(2);
    let range = MirLocalId(3);

    let wrap = |extra: Vec<MirStatement>| {
        let mut stmts = vec![construct_list(MirPlace::local(buf), t.byte_list, vec![])];
        stmts.extend(extra);
        make_fn(
            vec![],
            vec![
                local(0, t.byte_list, true),
                local(1, t.b8, true),
                local(2, t.byte_opt, true),
                local(3, t.range_tuple, true),
            ],
            vec![],
            vec![block(0, stmts, MirTerminatorKind::Return(None))],
            t.void_ty,
        )
    };

    // Indexed write: `buf[0] ← 1`.
    let f = wrap(vec![assign_operand(
        indexed_place(buf, MirOperand::Constant(MirConstant::Int(0)), false),
        0,
        MirOperand::Constant(MirConstant::Int(1)),
        t.b8,
    )]);
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::IndexedWrite)
    );

    // Optional `buf.get(0)` returns `b8 ∪ none`, not `b8`.
    let f = wrap(vec![index_call_stmt(
        MirPlace::local(opt),
        buf,
        MirOperand::Constant(MirConstant::Int(0)),
        t.byte_opt,
    )]);
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::RangeOrNonByteIndex)
    );

    // Range index `buf[a‥b]` uses a tuple index operand.
    let f = wrap(vec![index_call_stmt(
        MirPlace::local(out),
        buf,
        MirOperand::Place(MirPlace::local(range)),
        t.b8,
    )]);
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::RangeOrNonByteIndex)
    );

    // Unsupported collection ops (mutation and non-admitted queries).
    for op in [
        MirCollectionOp::ReverseInPlace,
        MirCollectionOp::RemoveFirst,
        MirCollectionOp::RemoveLast,
        MirCollectionOp::Sort,
        MirCollectionOp::Reverse,
        MirCollectionOp::Slice,
        MirCollectionOp::Contains,
        MirCollectionOp::AppendEncodedBytes { big: false },
        MirCollectionOp::AppendImmutable,
        MirCollectionOp::Take,
    ] {
        let f = wrap(vec![stmt(MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: vec![MirOperand::Place(MirPlace::local(buf))],
                return_ty: t.void_ty,
            },
        })]);
        assert_eq!(
            PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
            Some(PackedByteListRejection::UnsupportedCollectionOp(op)),
            "op {op:?} must be rejected"
        );
    }

    // `Duplicate` (`copy buf`).
    let f = wrap(vec![stmt(MirStatementKind::RuntimeCall {
        destination: Some(MirPlace::local(out)),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Duplicate,
            args: vec![MirOperand::Place(MirPlace::local(buf))],
            return_ty: t.byte_list,
        },
    })]);
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::UnsupportedIntrinsic)
    );

    // Self-referential append: `buf.append(buf[0])`.
    let f = wrap(vec![append_stmt(
        buf,
        MirOperand::Place(indexed_place(
            buf,
            MirOperand::Constant(MirConstant::Int(0)),
            false,
        )),
        t.void_ty,
    )]);
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::SelfReferentialOp)
    );

    // Unary escape (not valid MIR for lists, still closed by default).
    let f = wrap(vec![stmt(MirStatementKind::Assign {
        place: MirPlace::local(out),
        value: MirValue {
            id: MirValueId(0),
            kind: MirValueKind::Unary {
                op: MirUnOp::IsNil,
                operand: MirOperand::Place(MirPlace::local(buf)),
            },
            ty: t.bool_ty,
            span: Span::default(),
        },
    })]);
    assert_eq!(
        PackedByteListAnalysis::analyze(&f, &t.table).rejection(buf),
        Some(PackedByteListRejection::EscapesValueOp)
    );
}
