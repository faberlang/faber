//! Execute optional JSON wrapping and narrowing through the CLIF JIT.

use super::*;
use radix_mir::{MirOptionOp, MirOptionUnwrapMode};

unsafe extern "C" fn unexpected_conversion_fault(
    _: *const std::ffi::c_void,
    _: *const u8,
    _: *const u8,
    _: i8,
) {
    std::process::abort();
}

#[test]
fn optional_json_null_is_present_and_unwraps_to_null() {
    let mut types = TypeTable::new();
    let json_id = types.primitive(Primitive::Json);
    let json = MirType::semantic(json_id);
    let optional = MirType::semantic(types.option(json_id));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let value_ty = MirType::semantic(types.primitive(Primitive::Value));
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let interner = Interner::new();
    let span = Span::default();
    let place = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let assign = |id, ty, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(id)),
            value: MirValue {
                id: MirValueId(id),
                ty,
                kind,
                span,
            },
        },
        span,
    };
    let branch = |condition, then_block, else_block| MirTerminator {
        kind: MirTerminatorKind::Branch {
            condition: place(condition),
            then_block: MirBlockId(then_block),
            else_block: MirBlockId(else_block),
        },
        span,
    };
    let ret = |n| MirTerminator {
        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(n)))),
        span,
    };
    for variant in 0..12 {
        let mut structs = crate::StructMeta::default();
        if variant % 3 == 2 {
            structs
                .optional_params
                .insert((MirFunctionId(3), 0), optional);
        }
        let wrap = if variant / 3 == 3 {
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    callee: MirCallee::Function(MirFunctionId(2)),
                    args: vec![place(0)],
                },
                span,
            }
        } else if variant / 3 == 2 {
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![],
                },
                span,
            }
        } else if variant / 3 == 1 {
            assign(1, optional, MirValueKind::Operand(place(0)))
        } else {
            assign(
                1,
                optional,
                MirValueKind::Option(MirOptionOp::Some(place(0))),
            )
        };
        let narrow = match variant % 3 {
            0 => assign(3, json, MirValueKind::Operand(place(1))),
            1 => assign(
                3,
                json,
                MirValueKind::Option(MirOptionOp::Unwrap {
                    value: place(1),
                    mode: MirOptionUnwrapMode::Assert,
                }),
            ),
            _ => MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace::local(MirLocalId(3))),
                    callee: MirCallee::Function(MirFunctionId(3)),
                    args: vec![place(1)],
                },
                span,
            },
        };
        let program = MirProgram {
            functions: vec![
                MirFunction {
                    id: MirFunctionId(0),
                    source: None,
                    name: None,
                    params: Vec::new(),
                    locals: vec![
                        integer_local(0, json),
                        integer_local(1, optional),
                        integer_local(2, boolean),
                        integer_local(3, json),
                        integer_local(4, boolean),
                        integer_local(5, optional),
                        integer_local(6, boolean),
                        integer_local(7, value_ty),
                        integer_local(8, boolean),
                        integer_local(9, json),
                        integer_local(10, boolean),
                        integer_local(11, optional),
                        integer_local(12, boolean),
                        integer_local(13, json),
                        integer_local(14, boolean),
                        integer_local(15, boolean),
                        integer_local(16, json),
                        integer_local(17, optional),
                        integer_local(18, json),
                        integer_local(19, boolean),
                        integer_local(20, boolean),
                    ],
                    temps: Vec::new(),
                    return_ty: integer,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span,
                    blocks: vec![
                        MirBlock {
                            id: MirBlockId(0),
                            span,
                            statements: vec![
                                assign(
                                    0,
                                    json,
                                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                                ),
                                wrap,
                                assign(
                                    2,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::IsNotNil,
                                        operand: place(1),
                                    },
                                ),
                            ],
                            terminator: branch(2, 5, 4),
                        },
                        MirBlock {
                            id: MirBlockId(1),
                            span,
                            statements: vec![
                                narrow,
                                assign(
                                    4,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::IsNil,
                                        operand: place(3),
                                    },
                                ),
                            ],
                            terminator: branch(4, 2, 4),
                        },
                        MirBlock {
                            id: MirBlockId(2),
                            span,
                            statements: vec![
                                assign(5, optional, MirValueKind::Option(MirOptionOp::None)),
                                assign(
                                    6,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::IsNil,
                                        operand: place(5),
                                    },
                                ),
                            ],
                            terminator: branch(6, 7, 4),
                        },
                        MirBlock {
                            id: MirBlockId(7),
                            span,
                            statements: vec![
                                assign(
                                    11,
                                    optional,
                                    MirValueKind::Option(MirOptionOp::Coalesce {
                                        value: place(5),
                                        fallback: place(0),
                                    }),
                                ),
                                assign(
                                    12,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::IsNotNil,
                                        operand: place(11),
                                    },
                                ),
                            ],
                            terminator: branch(12, 8, 4),
                        },
                        MirBlock {
                            id: MirBlockId(8),
                            span,
                            statements: vec![
                                assign(
                                    13,
                                    json,
                                    MirValueKind::Option(MirOptionOp::Unwrap {
                                        value: place(11),
                                        mode: MirOptionUnwrapMode::Assert,
                                    }),
                                ),
                                assign(
                                    14,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::IsNil,
                                        operand: place(13),
                                    },
                                ),
                            ],
                            terminator: branch(14, 9, 4),
                        },
                        MirBlock {
                            id: MirBlockId(9),
                            span,
                            statements: vec![
                                assign(
                                    15,
                                    boolean,
                                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(
                                        false,
                                    ))),
                                ),
                                MirStatement {
                                    kind: MirStatementKind::RuntimeCall {
                                        destination: Some(MirPlace::local(MirLocalId(16))),
                                        call: MirRuntimeCall {
                                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                                store: None,
                                                flavor: MirConversionFlavor::Runtime,
                                                source_ty: boolean,
                                                target_ty: json,
                                                params: vec![],
                                                recovery: None,
                                                recovery_block: None,
                                                struct_defaults: vec![],
                                            }),
                                            args: vec![place(15)],
                                            return_ty: json,
                                        },
                                    },
                                    span,
                                },
                                assign(
                                    17,
                                    optional,
                                    MirValueKind::Option(MirOptionOp::Some(place(16))),
                                ),
                                assign(
                                    18,
                                    json,
                                    MirValueKind::Option(MirOptionOp::Unwrap {
                                        value: place(17),
                                        mode: MirOptionUnwrapMode::Assert,
                                    }),
                                ),
                                MirStatement {
                                    kind: MirStatementKind::RuntimeCall {
                                        destination: Some(MirPlace::local(MirLocalId(19))),
                                        call: MirRuntimeCall {
                                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                                store: None,
                                                flavor: MirConversionFlavor::Runtime,
                                                source_ty: json,
                                                target_ty: boolean,
                                                params: vec![],
                                                recovery: None,
                                                recovery_block: None,
                                                struct_defaults: vec![],
                                            }),
                                            args: vec![place(18)],
                                            return_ty: boolean,
                                        },
                                    },
                                    span,
                                },
                                assign(
                                    20,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::Not,
                                        operand: place(19),
                                    },
                                ),
                            ],
                            terminator: branch(20, 3, 4),
                        },
                        MirBlock {
                            id: MirBlockId(3),
                            span,
                            statements: vec![],
                            terminator: ret(1),
                        },
                        MirBlock {
                            id: MirBlockId(5),
                            span,
                            statements: vec![
                                MirStatement {
                                    kind: MirStatementKind::RuntimeCall {
                                        destination: Some(MirPlace::local(MirLocalId(7))),
                                        call: MirRuntimeCall {
                                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                                store: None,
                                                flavor: MirConversionFlavor::Runtime,
                                                source_ty: optional,
                                                target_ty: value_ty,
                                                params: vec![],
                                                recovery: None,
                                                recovery_block: None,
                                                struct_defaults: vec![],
                                            }),
                                            args: vec![place(1)],
                                            return_ty: value_ty,
                                        },
                                    },
                                    span,
                                },
                                assign(
                                    8,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::IsNil,
                                        operand: place(7),
                                    },
                                ),
                            ],
                            terminator: branch(8, 6, 4),
                        },
                        MirBlock {
                            id: MirBlockId(6),
                            span,
                            statements: vec![
                                assign(
                                    9,
                                    json,
                                    MirValueKind::Option(MirOptionOp::Coalesce {
                                        value: place(1),
                                        fallback: place(0),
                                    }),
                                ),
                                assign(
                                    10,
                                    boolean,
                                    MirValueKind::Unary {
                                        op: MirUnOp::IsNil,
                                        operand: place(9),
                                    },
                                ),
                            ],
                            terminator: branch(10, 1, 4),
                        },
                        MirBlock {
                            id: MirBlockId(4),
                            span,
                            statements: vec![],
                            terminator: ret(0),
                        },
                    ],
                },
                MirFunction {
                    id: MirFunctionId(1),
                    source: None,
                    name: None,
                    params: Vec::new(),
                    locals: vec![integer_local(0, json)],
                    temps: Vec::new(),
                    return_ty: optional,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span,
                    blocks: vec![MirBlock {
                        id: MirBlockId(0),
                        span,
                        statements: vec![assign(
                            0,
                            json,
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                        )],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(place(0))),
                            span,
                        },
                    }],
                },
                MirFunction {
                    id: MirFunctionId(2),
                    source: None,
                    name: None,
                    params: vec![owned_param(0, optional)],
                    locals: vec![integer_local(0, optional)],
                    temps: Vec::new(),
                    return_ty: optional,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span,
                    blocks: vec![MirBlock {
                        id: MirBlockId(0),
                        span,
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(place(0))),
                            span,
                        },
                    }],
                },
                MirFunction {
                    id: MirFunctionId(3),
                    source: None,
                    name: None,
                    params: vec![owned_param(0, json)],
                    locals: vec![integer_local(0, json)],
                    temps: Vec::new(),
                    return_ty: json,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span,
                    blocks: vec![MirBlock {
                        id: MirBlockId(0),
                        span,
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(place(0))),
                            span,
                        },
                    }],
                },
            ],
        };
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                bare_int_set_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::OPT_SOME.name, bare_int_opt_some as *const u8),
            (crate::abi::DYN_BOX.name, bare_int_dyn_box as *const u8),
            (
                crate::abi::OPT_BITS_OR.name,
                bare_int_opt_bits_or as *const u8,
            ),
            (
                crate::abi::UNION_HAS_TAG.name,
                bare_int_union_has_tag as *const u8,
            ),
            (crate::abi::TRAP.name, trap_value as *const u8),
            (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
            (
                crate::abi::TRAP_CONVERSION_FAULT.name,
                unexpected_conversion_fault as *const u8,
            ),
        ];
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let jit = lower_program_jit_value(&input, &symbols).expect("optional JSON lowers");
        let mut probe = BareIntProbe::default();
        let mut cell = [0_i64; 2];
        // SAFETY: the callbacks accept this arena and allocate live boxes for the JIT run.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(cell, [crate::abi::TAG_INT, 1], "variant={variant}");
    }
}

unsafe extern "C" fn check_optional_value_json(
    arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
) -> i32 {
    // SAFETY: the test passes a pointer to its observation cell and live dynamic boxes.
    let observed = unsafe { &mut *arena.cast::<i64>() };
    *observed = unsafe { handle.as_ref() }.map_or(-1, |value| value.bits);
    1
}

#[test]
fn optional_value_to_json_preserves_some_and_none() {
    let mut types = TypeTable::new();
    let value = MirType::semantic(types.primitive(Primitive::Value));
    let optional = MirType::semantic(types.option(value.semantic_id()));
    let json = MirType::semantic(types.primitive(Primitive::Json));
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let span = Span::default();
    let place = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let convert = |id, source_ty, target_ty, arg| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: vec![],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: vec![],
                }),
                args: vec![arg],
                return_ty: target_ty,
            },
        },
        span,
    };
    let assign = |id, ty, kind| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(id)),
            value: MirValue {
                id: MirValueId(id),
                ty,
                kind,
                span,
            },
        },
        span,
    };
    for present in [false, true] {
        let option = if present {
            MirOptionOp::Some(place(0))
        } else {
            MirOptionOp::None
        };
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![
                    integer_local(0, value),
                    integer_local(1, optional),
                    integer_local(2, json),
                    integer_local(3, boolean),
                ],
                temps: vec![],
                return_ty: integer,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
                blocks: vec![
                    MirBlock {
                        id: MirBlockId(0),
                        span,
                        statements: vec![
                            convert(
                                0,
                                integer,
                                value,
                                MirOperand::Constant(MirConstant::Int(42)),
                            ),
                            assign(1, optional, MirValueKind::Option(option)),
                            convert(2, optional, json, place(1)),
                            assign(
                                3,
                                boolean,
                                MirValueKind::Unary {
                                    op: MirUnOp::IsNil,
                                    operand: place(2),
                                },
                            ),
                        ],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Branch {
                                condition: place(3),
                                then_block: MirBlockId(1),
                                else_block: MirBlockId(2),
                            },
                            span,
                        },
                    },
                    MirBlock {
                        id: MirBlockId(1),
                        span,
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))),
                            span,
                        },
                    },
                    MirBlock {
                        id: MirBlockId(2),
                        span,
                        statements: vec![],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                                MirConstant::Int(1),
                            ))),
                            span,
                        },
                    },
                ],
            }],
        };
        let verdict = crate::capability::classify_with_types(&program, &types);
        assert!(verdict.is_capable(), "{:?}", verdict.gaps());
        let structs = crate::StructMeta::default();
        let interner = Interner::new();
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let symbols = [
            (
                crate::abi::SET_DISPLAY_TOKENS.name,
                bare_int_set_tokens as *const u8,
            ),
            (
                crate::abi::CALL_ENTER.name,
                call_boundary_value as *const u8,
            ),
            (
                crate::abi::CALL_LEAVE.name,
                call_boundary_value as *const u8,
            ),
            (crate::abi::DYN_BOX.name, bare_int_dyn_box as *const u8),
            (
                crate::abi::DYN_JSON.name,
                check_optional_value_json as *const u8,
            ),
            (
                crate::abi::TRAP_CONVERSION_FAULT.name,
                unexpected_conversion_fault as *const u8,
            ),
        ];
        let jit = lower_program_jit_value(&input, &symbols).expect("optional value to JSON lowers");
        let mut observed = -2_i64;
        let mut cell = [0_i64; 2];
        // SAFETY: callbacks use this observation cell and live allocated boxes.
        let status = unsafe { (jit.value_entry())((&raw mut observed).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(cell, [crate::abi::TAG_INT, i64::from(present)]);
        assert_eq!(observed, if present { 42 } else { -1 });
    }
}
