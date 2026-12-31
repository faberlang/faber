//! Multi-entry `JitBundle` lowering, shared helper deduplication, per-entry tokens, and memory
//! release tests.

use super::*;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCallee, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirRuntimeCall,
    MirSermoOp, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType,
};
use radix_types::{Primitive, Type, TypeTable};

#[derive(Default)]
struct TokenProbe {
    last_true: String,
    last_tuple: String,
    calls: usize,
    steps: Vec<i64>,
}

unsafe extern "C" fn capture_tokens(
    arena: *mut TokenProbe,
    true_ptr: *const u8,
    true_len: i64,
    _false_ptr: *const u8,
    _false_len: i64,
    _none_ptr: *const u8,
    _none_len: i64,
    tuple_ptr: *const u8,
    tuple_len: i64,
) {
    // SAFETY: the test passes a live, exclusively borrowed `TokenProbe` as the arena pointer and
    // Cranelift emits valid UTF-8 token slices.
    let true_bytes =
        unsafe { std::slice::from_raw_parts(true_ptr, usize::try_from(true_len).unwrap_or(0)) };
    let tuple_bytes =
        unsafe { std::slice::from_raw_parts(tuple_ptr, usize::try_from(tuple_len).unwrap_or(0)) };
    let true_text = std::str::from_utf8(true_bytes).unwrap_or("").to_owned();
    let tuple_text = std::str::from_utf8(tuple_bytes).unwrap_or("").to_owned();
    unsafe {
        (*arena).last_true = true_text;
        (*arena).last_tuple = tuple_text;
        (*arena).calls += 1;
    }
}

unsafe extern "C" fn noop_trap(_arena: *const std::ffi::c_void, _ptr: *const u8, _len: i64) {}
unsafe extern "C" fn noop_trap_text(_arena: *const std::ffi::c_void, _handle: *const u8) {}

unsafe extern "C" fn noop_call_hook(_arena: *const std::ffi::c_void) {}

fn make_helper_and_entries() -> (TypeTable, Interner, MirProgram) {
    let types = TypeTable::new();
    let interner = Interner::new();
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::new(0, 0);

    // Helper: fn helper(x: int) -> int { return x + 10 }
    let param_x = radix_mir::MirLocalId(0);
    let temp_sum = MirTempId(0);
    let helper = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: param_x,
            name: None,
            ty: integer,
            mode: MirParamMode::Owned,
            span,
        }],
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        locals: vec![radix_mir::MirLocal {
            id: param_x,
            name: None,
            ty: integer,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: temp_sum,
            ty: integer,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace {
                        base: MirPlaceBase::Temp(temp_sum),
                        projections: Vec::new(),
                    },
                    value: radix_mir::MirValue {
                        id: radix_mir::MirValueId(0),
                        ty: integer,
                        kind: radix_mir::MirValueKind::Binary {
                            op: radix_mir::MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(param_x),
                                projections: Vec::new(),
                            }),
                            rhs: MirOperand::Constant(MirConstant::Int(10)),
                        },
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(temp_sum))),
                span,
            },
            span,
        }],
        span,
    };

    let make_entry = |id: u32, arg: i64| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: Vec::new(),
        return_ty: integer,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: integer,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![MirOperand::Constant(MirConstant::Int(arg))],
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Temp(MirTempId(0)),
                        projections: Vec::new(),
                    }),
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        span,
    };

    let program = MirProgram {
        functions: vec![helper, make_entry(1, 5), make_entry(2, 32)],
    };
    (types, interner, program)
}

#[test]
fn multi_entry_jit_bundle_compiles_shared_helper_once_and_runs_each_entry() {
    let (types, interner, program) = make_helper_and_entries();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            capture_tokens as *const u8,
        ),
        (crate::abi::TRAP.name, noop_trap as *const u8),
        (crate::abi::TRAP_TEXT.name, noop_trap_text as *const u8),
        (crate::abi::CALL_ENTER.name, noop_call_hook as *const u8),
        (crate::abi::CALL_LEAVE.name, noop_call_hook as *const u8),
    ];
    let entries = vec![
        (
            MirFunctionId(1),
            ["true", "false", "none", "tuple"].map(str::to_owned),
        ),
        (
            MirFunctionId(2),
            ["verum", "falsum", "nihil", "iuncta"].map(str::to_owned),
        ),
        // Duplicate entry IDs are deduplicated cleanly.
        (
            MirFunctionId(1),
            ["ignored", "false", "none", "tuple"].map(str::to_owned),
        ),
    ];

    let bundle =
        lower_program_jit_entries(&input, &symbols, &entries).expect("bundle emits cleanly");
    assert_eq!(bundle.len(), 2);
    assert!(!bundle.is_empty());
    assert!(bundle.entry_for(MirFunctionId(99)).is_none());

    let entry1 = bundle.entry_for(MirFunctionId(1)).expect("entry 1 exists");
    let entry2 = bundle.entry_for(MirFunctionId(2)).expect("entry 2 exists");

    let mut probe = TokenProbe::default();
    // SAFETY: `bundle` is live and `probe` serves as the test arena for `capture_tokens`.
    let status1 = unsafe { entry1((&raw mut probe).cast()) };
    assert_eq!(status1, 15);
    assert_eq!(probe.last_true, "true");
    assert_eq!(probe.last_tuple, "tuple");

    // SAFETY: `bundle` is live and `probe` serves as the test arena for `capture_tokens`.
    let status2 = unsafe { entry2((&raw mut probe).cast()) };
    assert_eq!(status2, 42);
    assert_eq!(probe.last_true, "verum");
    assert_eq!(probe.last_tuple, "iuncta");
    assert_eq!(probe.calls, 2);

    // SAFETY: no entry pointers are invoked after this release.
    unsafe { bundle.free_memory() };
}

#[test]
fn multi_entry_jit_bundle_declines_entry_with_parameters() {
    let (types, interner, program) = make_helper_and_entries();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let symbols = [(
        crate::abi::SET_DISPLAY_TOKENS.name,
        capture_tokens as *const u8,
    )];
    let entries = vec![(
        MirFunctionId(0),
        ["true", "false", "none", "tuple"].map(str::to_owned),
    )];
    let err = lower_program_jit_entries(&input, &symbols, &entries)
        .err()
        .expect("entry with params must decline");
    assert_eq!(err.shape, "entry with parameters");
}

/// Minimal arena-scoped runtime harness for testing `JitBundle` shared-helper tuple and boolean
/// display lowering within `radix-mir-clif` (which cannot depend on `runtime/clif` directly).
#[derive(Default)]
struct DisplayArena {
    true_word: String,
    false_word: String,
    tuple_word: String,
    lists: Vec<Box<Vec<(i32, i64)>>>,
    texts: Vec<Box<Vec<u8>>>,
    printed: Vec<String>,
}

impl DisplayArena {
    fn alloc_text(&mut self, text: &str) -> *const u8 {
        let mut buf = Vec::with_capacity(8 + text.len());
        buf.extend_from_slice(&(text.len() as i64).to_ne_bytes());
        buf.extend_from_slice(text.as_bytes());
        let boxed = Box::new(buf);
        let ptr = boxed.as_ptr();
        self.texts.push(boxed);
        ptr
    }
}

unsafe fn read_text_handle(handle: *const u8) -> String {
    let len = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    let bytes = unsafe { std::slice::from_raw_parts(handle.add(8), usize::try_from(len).unwrap()) };
    String::from_utf8(bytes.to_vec()).expect("utf-8 text handle")
}

unsafe extern "C" fn arena_set_display_tokens(
    arena: *mut DisplayArena,
    true_ptr: *const u8,
    true_len: i64,
    false_ptr: *const u8,
    false_len: i64,
    _none_ptr: *const u8,
    _none_len: i64,
    tuple_ptr: *const u8,
    tuple_len: i64,
) {
    let read = |ptr: *const u8, len: i64| -> String {
        let bytes = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap_or(0)) };
        std::str::from_utf8(bytes).unwrap_or("").to_owned()
    };
    unsafe {
        (*arena).true_word = read(true_ptr, true_len);
        (*arena).false_word = read(false_ptr, false_len);
        (*arena).tuple_word = read(tuple_ptr, tuple_len);
    }
}

unsafe extern "C" fn arena_list_new(arena: *mut DisplayArena) -> *mut Vec<(i32, i64)> {
    let mut list = Box::new(Vec::new());
    let ptr = (&raw mut *list).cast();
    unsafe { (*arena).lists.push(list) };
    ptr
}

unsafe extern "C" fn arena_list_push(
    _arena: *mut DisplayArena,
    list: *mut Vec<(i32, i64)>,
    tag: i32,
    bits: i64,
) {
    unsafe { (*list).push((tag, bits)) };
}

unsafe extern "C" fn arena_list_get(
    _arena: *mut DisplayArena,
    list: *const Vec<(i32, i64)>,
    index: i64,
) -> i64 {
    unsafe { (&*list)[usize::try_from(index).unwrap()].1 }
}

unsafe extern "C" fn arena_text_tuple_prefix(arena: *mut DisplayArena) -> *const u8 {
    let prefix = format!("{} [", unsafe { &(*arena).tuple_word });
    unsafe { (*arena).alloc_text(&prefix) }
}

unsafe extern "C" fn arena_text_from_bool(arena: *mut DisplayArena, value: i8) -> *const u8 {
    let word = unsafe {
        if value != 0 {
            (*arena).true_word.clone()
        } else {
            (*arena).false_word.clone()
        }
    };
    unsafe { (*arena).alloc_text(&word) }
}

unsafe extern "C" fn arena_text_from_i64(arena: *mut DisplayArena, value: i64) -> *const u8 {
    unsafe { (*arena).alloc_text(&value.to_string()) }
}

unsafe extern "C" fn arena_text_concat(
    arena: *mut DisplayArena,
    left: *const u8,
    right: *const u8,
) -> *const u8 {
    let combined = format!("{}{}", unsafe { read_text_handle(left) }, unsafe {
        read_text_handle(right)
    });
    unsafe { (*arena).alloc_text(&combined) }
}

unsafe extern "C" fn arena_open_console(_: *mut DisplayArena, route: *const u8, len: i64) -> i64 {
    assert_eq!(
        unsafe { std::slice::from_raw_parts(route, len as usize) },
        b"consolum:dic"
    );
    42
}

unsafe extern "C" fn arena_send_text(
    arena: *mut DisplayArena,
    channel: i64,
    tag: i32,
    handle: *const u8,
) -> i8 {
    assert_eq!(channel, 42);
    assert_eq!(i64::from(tag), crate::abi::TAG_TEXT);
    let text = unsafe { read_text_handle(handle) };
    unsafe { (*arena).printed.push(text) };
    1
}

fn make_shared_tuple_display_program() -> (TypeTable, Interner, MirProgram) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let template = interner.intern("§");
    let route = interner.intern("consolum:dic");
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let tuple_ty = MirType::semantic(types.intern(Type::Tuple(vec![
        integer.semantic_id(),
        boolean.semantic_id(),
    ])));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let view = MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(902))));
    let span = Span::new(0, 0);

    // Shared helper: fn helper(flag: bool) { print (7, flag); print flag }
    let param_flag = MirLocalId(0);
    let local_tuple = MirLocalId(1);
    let helper = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: param_flag,
            name: None,
            ty: boolean,
            mode: MirParamMode::Owned,
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        locals: vec![
            MirLocal {
                id: param_flag,
                name: None,
                ty: boolean,
                mutable: false,
                span,
            },
            MirLocal {
                id: local_tuple,
                name: None,
                ty: tuple_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: view,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: None,
                ty: text_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: None,
                ty: view,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(4))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ChannelOpen,
                            args: vec![MirOperand::Constant(MirConstant::String(route))],
                            return_ty: view,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(2))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(MirSermoOp::SendView),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(4)))],
                            return_ty: view,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(local_tuple),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple_ty,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    7,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                    param_flag,
                                ))),
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatString { template },
                            args: vec![MirOperand::Place(MirPlace::local(local_tuple))],
                            return_ty: text_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(MirSermoOp::Send),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            ],
                            return_ty: void_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::FormatString { template },
                            args: vec![MirOperand::Place(MirPlace::local(param_flag))],
                            return_ty: text_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(MirSermoOp::Send),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            ],
                            return_ty: void_ty,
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
        span,
    };

    let make_entry = |id: u32| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: Vec::new(),
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(true))],
                        destination: None,
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        callee: MirCallee::Function(MirFunctionId(0)),
                        args: vec![MirOperand::Constant(MirConstant::Bool(false))],
                        destination: None,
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
        span,
    };

    let program = MirProgram {
        functions: vec![helper, make_entry(1), make_entry(2)],
    };
    (types, interner, program)
}

#[test]
fn multi_entry_jit_bundle_shared_helper_alternates_tuple_and_bool_tokens() {
    let (types, interner, program) = make_shared_tuple_display_program();
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            arena_set_display_tokens as *const u8,
        ),
        (crate::abi::LIST_NEW.name, arena_list_new as *const u8),
        (crate::abi::LIST_PUSH.name, arena_list_push as *const u8),
        (crate::abi::LIST_GET.name, arena_list_get as *const u8),
        (
            crate::abi::TEXT_TUPLE_PREFIX.name,
            arena_text_tuple_prefix as *const u8,
        ),
        (
            crate::abi::TEXT_FROM_BOOL.name,
            arena_text_from_bool as *const u8,
        ),
        (
            crate::abi::TEXT_FROM_I64.name,
            arena_text_from_i64 as *const u8,
        ),
        (crate::abi::TEXT_CONCAT.name, arena_text_concat as *const u8),
        (crate::abi::SERMO_OPEN.name, arena_open_console as *const u8),
        (crate::abi::SERMO_SEND.name, arena_send_text as *const u8),
        (crate::abi::TRAP.name, noop_trap as *const u8),
        (crate::abi::TRAP_TEXT.name, noop_trap_text as *const u8),
        (crate::abi::CALL_ENTER.name, noop_call_hook as *const u8),
        (crate::abi::CALL_LEAVE.name, noop_call_hook as *const u8),
    ];
    let entries = vec![
        (
            MirFunctionId(1),
            ["true", "false", "none", "tuple"].map(str::to_owned),
        ),
        (
            MirFunctionId(2),
            ["verum", "falsum", "nihil", "iuncta"].map(str::to_owned),
        ),
    ];

    let bundle =
        lower_program_jit_entries(&input, &symbols, &entries).expect("bundle emits cleanly");
    let entry_a = bundle.entry_for(MirFunctionId(1)).expect("entry A exists");
    let entry_b = bundle.entry_for(MirFunctionId(2)).expect("entry B exists");

    let mut arena = DisplayArena::default();
    for entry in [entry_a, entry_b, entry_a] {
        // SAFETY: `bundle` is live and `arena` backs every runtime symbol registered above.
        assert_eq!(unsafe { entry((&raw mut arena).cast()) }, 0);
    }

    assert_eq!(
        arena.printed,
        vec![
            "tuple [7, true]",
            "true",
            "tuple [7, false]",
            "false",
            "iuncta [7, verum]",
            "verum",
            "iuncta [7, falsum]",
            "falsum",
            "tuple [7, true]",
            "true",
            "tuple [7, false]",
            "false",
        ]
    );

    // SAFETY: no entry pointers are invoked after this release.
    unsafe { bundle.free_memory() };
}

unsafe extern "C" fn capture_step(arena: *mut TokenProbe, id: i64) {
    // SAFETY: this test runs the JIT with a live, exclusively borrowed TokenProbe.
    unsafe { (*arena).steps.push(id) };
}

#[test]
fn designated_step_entries_count_fresh_calls() {
    let (types, interner, program) = make_helper_and_entries();
    let structs = crate::StructMeta::default();
    let route = crate::capability::DeviceRoute {
        counted_functions: [MirFunctionId(0), MirFunctionId(2)].into_iter().collect(),
        ..Default::default()
    };
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types: &types,
        interner: &interner,
        entry: None,
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let symbols = [
        (
            crate::abi::SET_DISPLAY_TOKENS.name,
            capture_tokens as *const u8,
        ),
        (crate::abi::TRAP.name, noop_trap as *const u8),
        (crate::abi::TRAP_TEXT.name, noop_trap_text as *const u8),
        (crate::abi::CALL_ENTER.name, noop_call_hook as *const u8),
        (crate::abi::CALL_LEAVE.name, noop_call_hook as *const u8),
        (
            crate::abi::device::STEP_ENTRY.name,
            capture_step as *const u8,
        ),
        (
            crate::abi::device::DEVICE_FINISH.name,
            noop_call_hook as *const u8,
        ),
    ];
    let entries = [(
        MirFunctionId(1),
        ["true", "false", "none", "tuple"].map(str::to_owned),
    )];
    let bundle = lower_program_jit_entries(&input, &symbols, &entries).expect("bundle emits");
    let entry = bundle.entry_for(MirFunctionId(1)).expect("entry");
    let mut probe = TokenProbe::default();
    // SAFETY: bundle and arena remain live during both calls.
    unsafe {
        assert_eq!(entry((&raw mut probe).cast()), 15);
        assert_eq!(entry((&raw mut probe).cast()), 15);
    }
    assert_eq!(probe.steps, vec![0, 0]);
    // SAFETY: no entry pointer is used after release.
    unsafe { bundle.free_memory() };
}
