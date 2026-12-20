use crate::lower::{ProgramInput, lower_program_jit};
use crate::{StructMeta, abi};
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{Primitive, Type, TypeTable};
use std::ffi::c_void;
use std::sync::Mutex;

static MODES: Mutex<Vec<(i64, i64, i32)>> = Mutex::new(Vec::new());

unsafe extern "C" fn boundary(_: *const c_void) {}
unsafe extern "C" fn set_tokens(
    _: *const c_void,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}
unsafe extern "C" fn set_new(_: *const c_void, _: i32) -> i64 {
    static NEXT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(100);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
unsafe extern "C" fn set_subset(_: *const c_void, left: i64, right: i64, mode: i32) -> i8 {
    MODES
        .lock()
        .expect("set relation modes")
        .push((left, right, mode));
    1
}

#[test]
fn set_relation_ops_dispatch_exact_runtime_modes_in_jit() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);
    let set_ty = types.intern(Type::Set(int_ty));
    let set_mir = MirType::semantic(set_ty);
    let bool_mir = MirType::semantic(bool_ty);
    let void_mir = MirType::semantic(void_ty);
    let interner = Interner::new();
    let span = Span::default();

    let ops = [
        (MirCollectionOp::IsSubset, 0),
        (MirCollectionOp::IsSuperset, 1),
        (MirCollectionOp::IsStrictSubset, 2),
        (MirCollectionOp::IsStrictSuperset, 3),
    ];

    let mut statements = vec![
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Set,
                    ty: set_mir,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(1)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Set,
                    ty: set_mir,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                },
            },
            span,
        },
    ];
    for (idx, (op, _)) in ops.iter().enumerate() {
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(idx as u32))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(*op),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: bool_mir,
                },
            },
            span,
        });
    }

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: set_mir,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: set_mir,
                    mutable: false,
                    span,
                },
            ],
            temps: (0..ops.len() as u32)
                .map(|id| MirTemp {
                    id: MirTempId(id),
                    ty: bool_mir,
                    span,
                })
                .collect(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: void_mir,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };

    assert!(crate::capability::classify_with_types(&program, &types).is_capable());
    let structs = StructMeta::default();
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
    let runtime = [
        (
            abi::SET_DISPLAY_TOKENS.name,
            (set_tokens as *const ()).cast::<u8>(),
        ),
        (abi::CALL_ENTER.name, (boundary as *const ()).cast::<u8>()),
        (abi::CALL_LEAVE.name, (boundary as *const ()).cast::<u8>()),
        (abi::MAP_NEW.name, (set_new as *const ()).cast::<u8>()),
        (abi::SET_SUBSET.name, (set_subset as *const ()).cast::<u8>()),
    ];
    MODES.lock().expect("set relation modes").clear();
    let jit = lower_program_jit(&input, &runtime).expect("set relations MIR lowers");
    // SAFETY: test callbacks touch only test-owned atomics and mutex state.
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    let observed: Vec<i32> = MODES
        .lock()
        .expect("set relation modes")
        .iter()
        .map(|(_, _, mode)| *mode)
        .collect();
    assert_eq!(observed, vec![0, 1, 2, 3]);
}

static INTERVAL_MODES: Mutex<Vec<i32>> = Mutex::new(Vec::new());

unsafe extern "C" fn list_new(_: *const c_void) -> i64 {
    static NEXT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(500);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
unsafe extern "C" fn list_push(_: *const c_void, _: i64, _: i32, _: i64) {}
unsafe extern "C" fn trap_stub(_: *const c_void, _: *const u8, _: i64) {}
unsafe extern "C" fn interval_relation(_: *const c_void, mode: i32, _left: i64, _right: i64) -> i8 {
    INTERVAL_MODES
        .lock()
        .expect("interval relation modes")
        .push(mode);
    1
}

#[test]
fn interval_relation_ops_dispatch_exact_runtime_modes_in_jit() {
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);
    let signed_range = MirType::semantic(types.intervallum(int_ty));
    let bool_mir = MirType::semantic(bool_ty);
    let void_mir = MirType::semantic(void_ty);
    let interner = Interner::new();
    let span = Span::default();

    let ops = [
        MirCollectionOp::IsSubset,
        MirCollectionOp::IsSuperset,
        MirCollectionOp::IsStrictSubset,
        MirCollectionOp::IsStrictSuperset,
    ];

    let mut statements = vec![
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Interval { inclusive: false },
                    ty: signed_range,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(5))),
                    ]),
                },
            },
            span,
        },
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(1)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Interval { inclusive: true },
                    ty: signed_range,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(1))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(4))),
                    ]),
                },
            },
            span,
        },
    ];
    for (idx, op) in ops.iter().enumerate() {
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(idx as u32))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(*op),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    return_ty: bool_mir,
                },
            },
            span,
        });
    }

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: signed_range,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: signed_range,
                    mutable: false,
                    span,
                },
            ],
            temps: (0..ops.len() as u32)
                .map(|id| MirTemp {
                    id: MirTempId(id),
                    ty: bool_mir,
                    span,
                })
                .collect(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span,
                },
                span,
            }],
            return_ty: void_mir,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };

    assert!(crate::capability::classify_with_types(&program, &types).is_capable());
    let structs = StructMeta::default();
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
    let runtime = [
        (
            abi::SET_DISPLAY_TOKENS.name,
            (set_tokens as *const ()).cast::<u8>(),
        ),
        (abi::CALL_ENTER.name, (boundary as *const ()).cast::<u8>()),
        (abi::CALL_LEAVE.name, (boundary as *const ()).cast::<u8>()),
        (abi::LIST_NEW.name, (list_new as *const ()).cast::<u8>()),
        (abi::LIST_PUSH.name, (list_push as *const ()).cast::<u8>()),
        (abi::TRAP.name, (trap_stub as *const ()).cast::<u8>()),
        (
            abi::INTERVAL_RELATION.name,
            (interval_relation as *const ()).cast::<u8>(),
        ),
    ];
    INTERVAL_MODES
        .lock()
        .expect("interval relation modes")
        .clear();
    let jit = lower_program_jit(&input, &runtime).expect("interval relations MIR lowers");
    assert_eq!(unsafe { (jit.incipit())(std::ptr::null()) }, 0);
    let observed: Vec<i32> = INTERVAL_MODES
        .lock()
        .expect("interval relation modes")
        .clone();
    assert_eq!(observed, vec![0, 1, 2, 3]);
}
