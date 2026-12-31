use std::cell::RefCell;

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{Primitive, TypeTable};

use crate::abi;
use crate::lower::{ProgramInput, StructMeta, lower_program_jit};

thread_local! {
    static REGISTERED: RefCell<Vec<(String, usize)>> = const { RefCell::new(Vec::new()) };
    static COLLECTED: RefCell<Vec<i64>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn stub_set_display_tokens(
    _arena: *const std::ffi::c_void,
    _t: *const u8,
    _tl: i64,
    _f: *const u8,
    _fl: i64,
    _n: *const u8,
    _nl: i64,
    _u: *const u8,
    _ul: i64,
) {
}

unsafe extern "C" fn stub_call_enter(_arena: *const std::ffi::c_void) {}
unsafe extern "C" fn stub_call_leave(_arena: *const std::ffi::c_void) {}

unsafe extern "C" fn stub_register_static_route(
    _arena: *const std::ffi::c_void,
    route: *const u8,
    route_len: i64,
    handler: *const u8,
) {
    let bytes = unsafe { std::slice::from_raw_parts(route, usize::try_from(route_len).unwrap()) };
    let name = std::str::from_utf8(bytes).unwrap().to_owned();
    REGISTERED.with(|cell| cell.borrow_mut().push((name, handler as usize)));
}

unsafe extern "C" fn stub_dyn_box(
    _arena: *const std::ffi::c_void,
    _tag: i32,
    bits: i64,
) -> *const std::ffi::c_void {
    bits as *const std::ffi::c_void
}

unsafe extern "C" fn stub_trap(_arena: *const std::ffi::c_void, _ptr: *const u8, _len: i64) -> ! {
    std::process::abort()
}

unsafe extern "C" fn stub_trap_conversion_status(
    _arena: *const std::ffi::c_void,
    _status: i32,
) -> ! {
    std::process::abort()
}

unsafe extern "C" fn stub_union_has_tag(
    _arena: *const std::ffi::c_void,
    _boxed: *const std::ffi::c_void,
    _tag: i32,
) -> i8 {
    1
}

unsafe extern "C" fn stub_opt_bits(
    _arena: *const std::ffi::c_void,
    boxed: *const std::ffi::c_void,
) -> i64 {
    boxed as i64
}

unsafe extern "C" fn stub_opt_bits_or(
    _arena: *const std::ffi::c_void,
    boxed: *const std::ffi::c_void,
    fallback: i64,
) -> i64 {
    if boxed.is_null() {
        fallback
    } else {
        boxed as i64
    }
}

unsafe extern "C" fn stub_convert_message(
    _arena: *const std::ffi::c_void,
    _code: i32,
) -> *const u8 {
    std::ptr::null()
}

unsafe extern "C" fn stub_text_from_str(
    _arena: *const std::ffi::c_void,
    _a: *const u8,
    _b: *const u8,
    _c: *const u8,
) -> *const u8 {
    std::ptr::null()
}

unsafe extern "C" fn stub_trap_store(
    _arena: *const std::ffi::c_void,
    _v: i64,
    _p: *const u8,
    _l: i64,
) -> ! {
    std::process::abort()
}

unsafe extern "C" fn stub_parse_int(
    _arena: *const std::ffi::c_void,
    _s: *const u8,
    _r: i64,
) -> i64 {
    0
}

unsafe extern "C" fn stub_parse_status(_arena: *const std::ffi::c_void) -> i32 {
    0
}

unsafe extern "C" fn stub_text_parse_bool(_arena: *const std::ffi::c_void, _s: *const u8) -> i8 {
    -1
}

unsafe extern "C" fn stub_list_new(_arena: *const std::ffi::c_void) -> *const std::ffi::c_void {
    COLLECTED.with(|cell| cell.borrow_mut().clear());
    0x1000usize as *const std::ffi::c_void
}

unsafe extern "C" fn stub_list_push(
    _arena: *const std::ffi::c_void,
    _list: *const std::ffi::c_void,
    _tag: i32,
    bits: i64,
) {
    COLLECTED.with(|cell| cell.borrow_mut().push(bits));
}

unsafe extern "C" fn stub_producer_yield(_arena: *const std::ffi::c_void, _bits: i64) -> i64 {
    0
}

fn empty_entry_function(id: MirFunctionId, void_ty: MirType) -> MirFunction {
    let span = Span::default();
    MirFunction {
        id,
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

fn double_handler_function(id: MirFunctionId, signed_ty: MirType) -> MirFunction {
    let span = Span::default();
    let param_local = MirLocalId(0);
    let out_temp = MirTempId(0);
    MirFunction {
        id,
        source: None,
        name: None,
        params: vec![MirParam {
            local: param_local,
            name: None,
            ty: signed_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: param_local,
            name: None,
            ty: signed_ty,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: out_temp,
            ty: signed_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace {
                        base: MirPlaceBase::Temp(out_temp),
                        projections: Vec::new(),
                    },
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(param_local),
                                projections: Vec::new(),
                            }),
                            rhs: MirOperand::Constant(MirConstant::Int(2)),
                        },
                        ty: signed_ty,
                        span,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(out_temp))),
                span,
            },
            span,
        }],
        return_ty: signed_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn module_without_answer_routes_does_not_import_static_route_registration() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let program = MirProgram {
        functions: vec![empty_entry_function(MirFunctionId(0), void_ty)],
    };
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
    // Supply ONLY display-token and call-frame stubs; omit `SERMO_REGISTER_STATIC_ROUTE`
    // to verify modules without `answer` routes never import it.
    let runtime: &[(&str, *const u8)] = &[
        (
            abi::SET_DISPLAY_TOKENS.name,
            stub_set_display_tokens as *const u8,
        ),
        (abi::CALL_ENTER.name, stub_call_enter as *const u8),
        (abi::CALL_LEAVE.name, stub_call_leave as *const u8),
    ];
    let jit = lower_program_jit(&input, runtime).expect("minimal module without routes");
    let status = unsafe { jit.incipit()(std::ptr::null()) };
    assert_eq!(status, 0);
}

#[test]
fn answer_handler_emits_and_registers_c_abi_trampoline_on_incipit() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let signed_ty = MirType::semantic(types.primitive(Primitive::Signed));
    let program = MirProgram {
        functions: vec![
            empty_entry_function(MirFunctionId(0), void_ty),
            double_handler_function(MirFunctionId(1), signed_ty),
        ],
    };
    let mut structs = StructMeta::default();
    structs
        .handler_targets
        .insert("@acme/math:double".to_owned(), MirFunctionId(1));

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
    let runtime: &[(&str, *const u8)] = &[
        (
            abi::SET_DISPLAY_TOKENS.name,
            stub_set_display_tokens as *const u8,
        ),
        (abi::CALL_ENTER.name, stub_call_enter as *const u8),
        (abi::CALL_LEAVE.name, stub_call_leave as *const u8),
        (
            abi::SERMO_REGISTER_STATIC_ROUTE.name,
            stub_register_static_route as *const u8,
        ),
        (abi::DYN_BOX.name, stub_dyn_box as *const u8),
        (abi::TRAP.name, stub_trap as *const u8),
        (abi::TRAP_CONVERSION.name, stub_trap as *const u8),
        (
            abi::TRAP_CONVERSION_STATUS.name,
            stub_trap_conversion_status as *const u8,
        ),
        (abi::UNION_HAS_TAG.name, stub_union_has_tag as *const u8),
        (abi::OPT_BITS.name, stub_opt_bits as *const u8),
        (abi::OPT_BITS_OR.name, stub_opt_bits_or as *const u8),
        (abi::CONVERT_MESSAGE.name, stub_convert_message as *const u8),
        (
            abi::CONVERSION_FAULT_TEXT.name,
            stub_text_from_str as *const u8,
        ),
        (abi::TRAP_STORE.name, stub_trap_store as *const u8),
        (abi::PARSE_INT.name, stub_parse_int as *const u8),
        (abi::PARSE_STATUS.name, stub_parse_status as *const u8),
        (abi::TEXT_PARSE_BOOL.name, stub_text_parse_bool as *const u8),
    ];

    REGISTERED.with(|cell| cell.borrow_mut().clear());
    let jit = lower_program_jit(&input, runtime).expect("module with static answer route");
    let status = unsafe { jit.incipit()(std::ptr::null()) };
    assert_eq!(status, 0);

    let entries = REGISTERED.with(|cell| cell.borrow().clone());
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, "@acme/math:double");
    assert_ne!(entries[0].1, 0);

    // Invoke the registered C-ABI trampoline directly: 21 * 2 -> 42.
    type Trampoline =
        unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void, *mut i64) -> i32;
    let trampoline: Trampoline = unsafe { std::mem::transmute(entries[0].1) };
    let mut out_reply = 0i64;
    let rc = unsafe {
        trampoline(
            std::ptr::null(),
            21usize as *const std::ffi::c_void,
            &raw mut out_reply,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(out_reply, 42);
}

#[test]
fn generator_answer_emits_streaming_trampoline_returning_status_two() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let span = Span::default();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let signed_ty = MirType::semantic(types.primitive(Primitive::Signed));

    let param_local = MirLocalId(0);
    let yield_temp = MirTempId(0);
    let gen_fn = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: param_local,
            name: None,
            ty: signed_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: param_local,
            name: None,
            ty: signed_ty,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: yield_temp,
            ty: signed_ty,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Temp(yield_temp),
                        projections: Vec::new(),
                    }),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Suspend,
                        args: vec![MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(param_local),
                            projections: Vec::new(),
                        })],
                        return_ty: signed_ty,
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
        return_ty: signed_ty,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![empty_entry_function(MirFunctionId(0), void_ty), gen_fn],
    };
    let mut structs = StructMeta::default();
    structs
        .handler_targets
        .insert("@acme/stream:gen".to_owned(), MirFunctionId(1));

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
    let runtime: &[(&str, *const u8)] = &[
        (
            abi::SET_DISPLAY_TOKENS.name,
            stub_set_display_tokens as *const u8,
        ),
        (abi::CALL_ENTER.name, stub_call_enter as *const u8),
        (abi::CALL_LEAVE.name, stub_call_leave as *const u8),
        (
            abi::SERMO_REGISTER_STATIC_ROUTE.name,
            stub_register_static_route as *const u8,
        ),
        (abi::DYN_BOX.name, stub_dyn_box as *const u8),
        (abi::LIST_NEW.name, stub_list_new as *const u8),
        (abi::LIST_PUSH.name, stub_list_push as *const u8),
        (abi::PRODUCER_YIELD.name, stub_producer_yield as *const u8),
        (abi::TRAP.name, stub_trap as *const u8),
        (abi::TRAP_CONVERSION.name, stub_trap as *const u8),
        (
            abi::TRAP_CONVERSION_STATUS.name,
            stub_trap_conversion_status as *const u8,
        ),
        (abi::UNION_HAS_TAG.name, stub_union_has_tag as *const u8),
        (abi::OPT_BITS.name, stub_opt_bits as *const u8),
        (abi::OPT_BITS_OR.name, stub_opt_bits_or as *const u8),
        (abi::CONVERT_MESSAGE.name, stub_convert_message as *const u8),
        (
            abi::CONVERSION_FAULT_TEXT.name,
            stub_text_from_str as *const u8,
        ),
        (abi::TRAP_STORE.name, stub_trap_store as *const u8),
        (abi::PARSE_INT.name, stub_parse_int as *const u8),
        (abi::PARSE_STATUS.name, stub_parse_status as *const u8),
        (abi::TEXT_PARSE_BOOL.name, stub_text_parse_bool as *const u8),
    ];

    REGISTERED.with(|cell| cell.borrow_mut().clear());
    let jit = lower_program_jit(&input, runtime).expect("module with generator answer route");
    assert_eq!(unsafe { jit.incipit()(std::ptr::null()) }, 0);

    let entries = REGISTERED.with(|cell| cell.borrow().clone());
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, "@acme/stream:gen");

    type Trampoline =
        unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void, *mut i64) -> i32;
    let trampoline: Trampoline = unsafe { std::mem::transmute(entries[0].1) };
    let mut out_reply = 0i64;
    let rc = unsafe {
        trampoline(
            std::ptr::null(),
            77usize as *const std::ffi::c_void,
            &raw mut out_reply,
        )
    };
    assert_eq!(rc, 2);
    assert_eq!(out_reply, 0x1000);
    assert_eq!(COLLECTED.with(|cell| cell.borrow().clone()), vec![77]);
}
