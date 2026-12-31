use radix_mir_core::MirProgram;
use radix_types::TypeTable;

fn round_trip_program(program: &MirProgram) -> [MirProgram; 2] {
    let json = serde_json::to_string(program).unwrap();
    let bytes = postcard::to_allocvec(program).unwrap();
    [
        serde_json::from_str(&json).unwrap(),
        postcard::from_bytes(&bytes).unwrap(),
    ]
}

fn round_trip_snapshots(table: &TypeTable) -> [radix_types::TypeTableSnapshot; 2] {
    let snapshot = table.snapshot();
    let json = serde_json::to_string(&snapshot).unwrap();
    let bytes = postcard::to_allocvec(&snapshot).unwrap();
    [
        serde_json::from_str(&json).unwrap(),
        postcard::from_bytes(&bytes).unwrap(),
    ]
}

#[test]
fn primitive_discriminants_and_types_round_trip_through_serialization() {
    use radix_types::{NumericWidth, Primitive, Type};

    // These are the postcard tags used by FMIR schema v41, including the
    // appended Signed, Unsigned and Decimal variants.
    assert_eq!(crate::schema::PACKAGE_MIR_ARTIFACT_VERSION, 42);
    let variants = [
        (Primitive::Ascii, 0),
        (Primitive::String, 1),
        (Primitive::Int, 2),
        (Primitive::Float, 3),
        (Primitive::Bool, 4),
        (Primitive::None, 5),
        (Primitive::Void, 6),
        (Primitive::Never, 7),
        (Primitive::Unknown, 8),
        (Primitive::Bytes, 9),
        (Primitive::Regex, 10),
        (Primitive::Match, 11),
        (Primitive::Json, 12),
        (Primitive::Value, 13),
        (Primitive::Instant, 14),
        (Primitive::Signed, 15),
        (Primitive::Unsigned, 16),
        (Primitive::Decimal, 17),
    ];
    let mut table = TypeTable::new();
    for (primitive, tag) in variants {
        let bytes = postcard::to_allocvec(&primitive).expect("encode primitive");
        assert_eq!(bytes, [tag], "postcard tag for {primitive:?}");
        let decoded: Primitive = postcard::from_bytes(&[tag]).expect("decode primitive");
        assert_eq!(decoded, primitive);
    }
    let sized = table.sized_numeric(Primitive::Int, NumericWidth::I8);
    for snapshot in round_trip_snapshots(&table) {
        let restored = TypeTable::from_snapshot(snapshot).expect("restore type table");
        for (primitive, _) in variants {
            assert_eq!(
                restored.get(table.primitive(primitive)),
                &Type::Primitive(primitive)
            );
        }
        assert_eq!(
            restored.get(sized),
            &Type::SizedNumeric(Primitive::Int, NumericWidth::I8)
        );
    }
}

#[test]
fn parameterized_integer_widths_round_trip_through_serialization() {
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

    let mut table = TypeTable::new();
    let mut expected = Vec::new();
    for (bits, signed, width) in [
        (2, true, NumericWidth::SignedBits(2)),
        (8, true, NumericWidth::I8),
        (64, true, NumericWidth::I64),
        (1, false, NumericWidth::UnsignedBits(1)),
        (7, false, NumericWidth::UnsignedBits(7)),
        (64, false, NumericWidth::U64),
    ] {
        let index = table.intern_index(IndexExpr::Literal(bits));
        let id = table
            .concrete_parameterized_integer(index, signed)
            .expect("valid extent")
            .expect("concrete extent");
        expected.push((id, Type::SizedNumeric(Primitive::Int, width)));
    }
    for snapshot in round_trip_snapshots(&table) {
        let restored = TypeTable::from_snapshot(snapshot).expect("restore type table");
        for (id, ty) in &expected {
            assert_eq!(restored.get(*id), ty);
        }
    }
}

#[test]
fn symbolic_integer_and_bare_primitive_types_round_trip_through_serialization() {
    use radix_types::{IndexExpr, Primitive, Type};

    let mut table = TypeTable::new();
    let width_param = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(77)));
    let sym_signed = table.symbolic_signed(width_param);
    let sym_unsigned = table.symbolic_unsigned(width_param);
    let bare_signed = table.primitive(Primitive::Signed);
    let bare_unsigned = table.primitive(Primitive::Unsigned);
    let bare_decimal = table.primitive(Primitive::Decimal);
    let scale_param = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(78)));
    let sym_decimal = table.symbolic_decimal(width_param, scale_param);
    let dec_currency = table.sized_numeric(
        Primitive::Int,
        radix_types::NumericWidth::decimal_bits(64, 2).expect("valid decimal"),
    );
    let expected = [
        (sym_signed, Type::SymbolicSigned { width: width_param }),
        (sym_unsigned, Type::SymbolicUnsigned { width: width_param }),
        (bare_signed, Type::Primitive(Primitive::Signed)),
        (bare_unsigned, Type::Primitive(Primitive::Unsigned)),
        (bare_decimal, Type::Primitive(Primitive::Decimal)),
        (
            sym_decimal,
            Type::SymbolicDecimal {
                width: width_param,
                scale: scale_param,
            },
        ),
        (
            dec_currency,
            Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::decimal_bits(64, 2).expect("valid decimal"),
            ),
        ),
    ];

    for snapshot in round_trip_snapshots(&table) {
        let restored = TypeTable::from_snapshot(snapshot).expect("restore type table");
        for (id, ty) in &expected {
            assert_eq!(restored.get(*id), ty);
        }
    }
}

#[test]
fn parameterized_and_symbolic_bits_types_round_trip_through_serialization() {
    use radix_types::{BitsWidth, IndexExpr, Type, add_index_terms};

    let mut table = TypeTable::new();
    let s = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(71)));
    let e = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(72)));
    let m = table.intern_index(IndexExpr::Param(radix_lexer::Symbol(73)));
    let se = add_index_terms(&mut table, s, e).expect("S + E");
    let sem = add_index_terms(&mut table, se, m).expect("S + E + M");

    let b1 = table.bits(BitsWidth::Width(1));
    let b4 = table.bits(BitsWidth::Width(4));
    let b63 = table.bits(BitsWidth::Width(63));
    let sym_bits = table.symbolic_bits(sem);
    let expected = [
        (b1, Type::Bits(BitsWidth::Width(1))),
        (b4, Type::Bits(BitsWidth::Width(4))),
        (b63, Type::Bits(BitsWidth::Width(63))),
        (sym_bits, Type::SymbolicBits { width: sem }),
    ];

    for snapshot in round_trip_snapshots(&table) {
        let restored = TypeTable::from_snapshot(snapshot).expect("restore type table");
        for (id, ty) in &expected {
            assert_eq!(restored.get(*id), ty);
        }
        assert_eq!(restored.first_non_byte_bits(), Some(BitsWidth::Width(1)));
    }
}

#[test]
fn shaped_compare_intrinsic_round_trips_through_serialization() {
    use radix_mir_core::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
        MirOperand, MirParam, MirParamMode, MirPlace, MirRuntimeCall, MirShapedCompare,
        MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind,
        MirType,
    };
    use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedCompareOp, ShapedFamily};
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

    let mut table = TypeTable::new();
    let f32_id = table.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bool_id = table.primitive(Primitive::Bool);
    let shape = table.intern_index(IndexExpr::Literal(4));
    let tensor_id = table.intern(Type::Tensor(f32_id, shape));
    let f32_ty = MirType::semantic(f32_id);
    let bool_ty = MirType::semantic(bool_id);
    let tensor_ty = MirType::semantic(tensor_id);
    let span = radix_lexer::Span::new(0, 0);

    let compare = MirShapedCompare {
        op: ShapedCompareOp::BelowEq,
        family: ShapedFamily::Tensor,
        broadcast: ShapedCompareBroadcast::ShapeScalar,
        element: f32_ty,
        shape,
    };
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(radix_lexer::Symbol(1)),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(radix_lexer::Symbol(2)),
                ty: tensor_ty,
                mode: MirParamMode::Owned,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(radix_lexer::Symbol(3)),
                ty: f32_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(radix_lexer::Symbol(2)),
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(radix_lexer::Symbol(3)),
                ty: f32_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: bool_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                span,
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ShapedCompare(compare.clone()),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        ],
                        return_ty: bool_ty,
                    },
                },
            }],
            terminator: MirTerminator {
                span,
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
            },
            span,
        }],
        return_ty: bool_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    for decoded_program in round_trip_program(&program) {
        assert_eq!(decoded_program.functions.len(), 1);
        match &decoded_program.functions[0].blocks[0].statements[0].kind {
            MirStatementKind::RuntimeCall { call, .. } => {
                assert_eq!(call.intrinsic, MirIntrinsic::ShapedCompare(compare.clone()));
            }
            other => panic!("expected RuntimeCall(ShapedCompare), got {other:?}"),
        }
    }
}

#[test]
fn host_lane_launch_round_trips_binary_and_text() {
    use radix_mir_core::{
        MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirHostLaneCaptureMode,
        MirHostLaneLaunch, MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirRuntimeCall,
        MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    };
    let table = TypeTable::new();
    let vacuum = MirType::semantic(table.primitive(radix_types::Primitive::Void));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
            body: MirFunctionId(7),
            captures: vec![
                MirHostLaneCaptureMode::Owned,
                MirHostLaneCaptureMode::Ref,
                MirHostLaneCaptureMode::MutRef,
            ],
            min_parallel_lanes: 17,
        }),
        args: vec![
            MirOperand::Constant(MirConstant::Int(9)),
            MirOperand::Constant(MirConstant::Bool(true)),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
            MirOperand::Place(MirPlace::local(MirLocalId(3))),
        ],
        return_ty: vacuum,
    };
    let span = radix_lexer::Span::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: call.clone(),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    for program in round_trip_program(&program) {
        let MirStatementKind::RuntimeCall {
            destination,
            call: decoded,
        } = &program.functions[0].blocks[0].statements[0].kind
        else {
            panic!("missing launch")
        };
        assert!(destination.is_none());
        assert_eq!(decoded, &call);
    }
}

/// The internal axis-permutation carrier survives both serialization formats with
/// its checked map intact; decoding re-checks the bijection, so a corrupted
/// map fails closed.
#[test]
fn tensor_permute_round_trips_binary_and_text() {
    use radix_mir_core::{
        MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirOperand,
        MirRuntimeCall, MirStatement, MirStatementKind, MirTensorPermute, MirTerminator,
        MirTerminatorKind, MirType,
    };
    let table = TypeTable::new();
    let vacuum = MirType::semantic(table.primitive(radix_types::Primitive::Void));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::TensorPermute(MirTensorPermute::from_usizes(&[1, 0]).unwrap()),
        args: vec![MirOperand::Constant(MirConstant::Int(9))],
        return_ty: vacuum,
    };
    let span = radix_lexer::Span::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: call.clone(),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    for program in round_trip_program(&program) {
        let MirStatementKind::RuntimeCall { call: decoded, .. } =
            &program.functions[0].blocks[0].statements[0].kind
        else {
            panic!("missing permute")
        };
        assert_eq!(decoded, &call);
    }

    // Deserialization is checked: a bijection-violating map cannot decode.
    let mut value = serde_json::to_value(&program).unwrap();
    value["functions"][0]["blocks"][0]["statements"][0]["kind"]["RuntimeCall"]["call"]["intrinsic"]
        ["TensorPermute"] = serde_json::json!([1, 1]);
    assert!(serde_json::from_value::<MirProgram>(value).is_err());
}

#[test]
fn thread_ordered_collective_codec_test() {
    use radix_mir_core::{
        MirFilumForm, MirFilumReduceOp, MirIntrinsic, MirLocalId, MirReduceOp, MirScanOp,
        MirScanTotal, MirType,
    };
    let ty = MirType::semantic(radix_types::TypeId(0));
    for ordered in [false, true] {
        let operations = [
            MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                virtual_domain: None,
                ordered,
                op: MirReduceOp::Sum,
                form: MirFilumForm::Grid,
                filum_binder: None,
                term_binder: MirLocalId(0),
                term_binder_name: None,
                coordinates: vec![],
                lane_width: 256,
                term_body: vec![],
                term_captures: None,
                term_result: MirLocalId(0),
                term_ty: ty,
                group: None,
            }),
            MirIntrinsic::Scan(MirScanOp {
                ordered,
                op: MirReduceOp::Sum,
                total: MirScanTotal::Exclusive,
                reverse: true,
                rank: 1,
                term_ty: ty,
                result_element_ty: ty,
                term_captures: 0,
                group: None,
            }),
        ];
        for op in operations {
            let portable = postcard::to_allocvec(&op).unwrap();
            assert_eq!(postcard::from_bytes::<MirIntrinsic>(&portable).unwrap(), op);
            let json = serde_json::to_vec(&op).unwrap();
            assert_eq!(serde_json::from_slice::<MirIntrinsic>(&json).unwrap(), op);
        }
    }
}

#[test]
fn mir_function_is_arena_round_trips() {
    use radix_mir_core::{
        MirBlock, MirBlockId, MirFunction, MirFunctionId, MirTerminator, MirTerminatorKind, MirType,
    };
    let vacuum = MirType::semantic(radix_types::TypeId(0));
    let span = radix_lexer::Span::default();
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: true,
            shader_stage: None,
            span,
        }],
    };
    for decoded in round_trip_program(&program) {
        assert!(decoded.functions[0].is_arena);
    }

    let mut value = serde_json::to_value(&program).unwrap();
    value["functions"][0]
        .as_object_mut()
        .unwrap()
        .remove("is_arena");
    let defaulted: MirProgram = serde_json::from_value(value).unwrap();
    assert!(!defaulted.functions[0].is_arena);
}
