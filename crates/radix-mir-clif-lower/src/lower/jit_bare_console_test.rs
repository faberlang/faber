//! Bare integer display through the live channel-send lowering.
use super::*;

#[derive(Default)]
struct ConsoleProbe {
    printed: Vec<String>,
    texts: Vec<Box<[u64]>>,
}

impl ConsoleProbe {
    fn text(&mut self, value: String) -> *const u8 {
        let bytes = value.as_bytes();
        let mut data = vec![0u64; (8 + bytes.len()).div_ceil(8)].into_boxed_slice();
        let ptr = data.as_mut_ptr().cast::<u8>();
        // SAFETY: the allocation holds the header and all bytes, and remains owned by the probe.
        unsafe {
            ptr.cast::<i64>().write(i64::try_from(bytes.len()).unwrap());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(8), bytes.len());
        }
        self.texts.push(data);
        ptr
    }
}

unsafe extern "C" fn console_i64(arena: *mut ConsoleProbe, value: i64) -> *const u8 {
    // SAFETY: the JIT entry receives a live ConsoleProbe as its arena.
    unsafe { &mut *arena }.text(value.to_string())
}
unsafe extern "C" fn console_wide(arena: *mut ConsoleProbe, low: i64, high: i64) -> *const u8 {
    let value =
        ((u128::from(high.cast_unsigned()) << 64) | u128::from(low.cast_unsigned())).cast_signed();
    // SAFETY: the JIT entry receives a live ConsoleProbe as its arena.
    unsafe { &mut *arena }.text(value.to_string())
}
unsafe extern "C" fn console_open(_: *mut ConsoleProbe, ptr: *const u8, len: i64) -> i64 {
    // SAFETY: the JIT supplies the interned route and its length.
    let route = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap()) };
    assert_eq!(route, b"consolum:dic");
    1
}
unsafe extern "C" fn console_send(
    arena: *mut ConsoleProbe,
    handle: i64,
    tag: i32,
    bits: i64,
) -> i8 {
    assert_eq!(handle, 1);
    assert_eq!(i64::from(tag), crate::abi::TAG_TEXT);
    // SAFETY: a text send carries a live, length-prefixed text allocated by the probe.
    let ptr = bits as *const u8;
    let len = unsafe { std::ptr::read_unaligned(ptr.cast::<i64>()) };
    let bytes = unsafe { std::slice::from_raw_parts(ptr.add(8), usize::try_from(len).unwrap()) };
    // SAFETY: the JIT entry receives a live ConsoleProbe as its arena.
    unsafe { &mut *arena }
        .printed
        .push(std::str::from_utf8(bytes).unwrap().to_owned());
    1
}

fn runtime(
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    destination: Option<MirPlace>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: Span::default(),
    }
}
fn bare_int_print_stmt(
    operand: MirOperand,
    text: MirType,
    template: radix_lexer::Symbol,
) -> MirStatement {
    runtime(
        MirIntrinsic::FormatString { template },
        vec![operand],
        Some(MirPlace::local(MirLocalId(4))),
        text,
    )
}
fn install_sink(
    program: &mut MirProgram,
    route: radix_lexer::Symbol,
    handle: MirType,
    view: MirType,
    text: MirType,
    integer: MirType,
) {
    let function = &mut program.functions[0];
    if function.locals.len() == 1 {
        function.locals.push(integer_local(1, integer));
    }
    function.locals.extend([
        integer_local(2, handle),
        integer_local(3, view),
        integer_local(4, text),
    ]);
    let place = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let statements = &mut function.blocks[0].statements;
    let original = std::mem::take(statements);
    statements.push(runtime(
        MirIntrinsic::ChannelOpen,
        vec![MirOperand::Constant(MirConstant::String(route))],
        Some(MirPlace::local(MirLocalId(2))),
        handle,
    ));
    statements.push(runtime(
        MirIntrinsic::Channel(radix_mir::MirSermoOp::SendView),
        vec![place(2)],
        Some(MirPlace::local(MirLocalId(3))),
        view,
    ));
    statements.extend(original);
}

fn send_output(unit: MirType) -> MirStatement {
    let place = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    runtime(
        MirIntrinsic::Channel(radix_mir::MirSermoOp::Send),
        vec![place(3), place(4)],
        None,
        unit,
    )
}

#[test]
fn bare_int_unsigned_store_and_print_preserve_exact_high_values() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§");
    let text = MirType::semantic(types.primitive(Primitive::String));
    let handle = MirType::semantic(types.intern(radix_types::Type::Struct(radix_hir::DefId(900))));
    let base = types.intern(radix_types::Type::Struct(radix_hir::DefId(901)));
    let view = MirType::semantic(types.intern(radix_types::Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    let structs = crate::StructMeta::default();
    let unsigned = MirType::semantic(types.primitive(Primitive::Unsigned));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    // Compute 2^63 via `i64::MAX + 1`, store into bare `unsigned`, print it,
    // then store `u64::MAX` into bare `unsigned`, print it, and return it.
    let mut program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, unsigned), integer_local(1, unsigned)],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                ty: int_ty,
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Constant(MirConstant::Int(i64::MAX)),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                span,
                            },
                        },
                        span,
                    },
                    bare_int_store_stmt(
                        MirPlace::local(MirLocalId(0)),
                        MirOperand::Temp(MirTempId(0)),
                        int_ty,
                        unsigned,
                    ),
                    bare_int_print_stmt(
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        text,
                        template,
                    ),
                    send_output(void_ty),
                    bare_int_store_stmt(
                        MirPlace::local(MirLocalId(1)),
                        MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                        unsigned,
                        unsigned,
                    ),
                    bare_int_print_stmt(
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        text,
                        template,
                    ),
                    send_output(void_ty),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: unsigned,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    install_sink(&mut program, route, handle, view, text, int_ty);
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
        (crate::abi::TEXT_FROM_I64.name, console_i64 as *const u8),
        (crate::abi::TEXT_FROM_WIDE.name, console_wide as *const u8),
        (crate::abi::SERMO_OPEN.name, console_open as *const u8),
        (crate::abi::SERMO_SEND.name, console_send as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_TEXT.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
        (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            trap_store_wide_value as *const u8,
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
    let jit =
        lower_program_jit_value(&input, &symbols).expect("bare unsigned store+print image lowers");
    let mut probe = ConsoleProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: the callbacks use the hidden arena pointer solely as this live probe.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(
        probe.printed,
        vec![
            "9223372036854775808".to_owned(),
            "18446744073709551615".to_owned(),
        ]
    );
    assert_eq!(cell, [crate::abi::TAG_U64, u64::MAX.cast_signed()]);
}

#[test]
fn bare_int_signed_store_preserves_negative_value_and_prints() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§");
    let text = MirType::semantic(types.primitive(Primitive::String));
    let handle = MirType::semantic(types.intern(radix_types::Type::Struct(radix_hir::DefId(900))));
    let base = types.intern(radix_types::Type::Struct(radix_hir::DefId(901)));
    let view = MirType::semantic(types.intern(radix_types::Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(text.semantic_id())],
    )));
    let structs = crate::StructMeta::default();
    let signed = MirType::semantic(types.primitive(Primitive::Signed));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    for value in [-3_i64, i64::MIN] {
        let mut program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![integer_local(0, signed)],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::Int(value)),
                            int_ty,
                            signed,
                        ),
                        bare_int_print_stmt(
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            text,
                            template,
                        ),
                        send_output(void_ty),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        )))),
                        span,
                    },
                    span,
                }],
                return_ty: signed,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            }],
        };
        install_sink(&mut program, route, handle, view, text, int_ty);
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
            (crate::abi::TEXT_FROM_I64.name, console_i64 as *const u8),
            (crate::abi::TEXT_FROM_WIDE.name, console_wide as *const u8),
            (crate::abi::SERMO_OPEN.name, console_open as *const u8),
            (crate::abi::SERMO_SEND.name, console_send as *const u8),
            (crate::abi::TRAP.name, trap_value as *const u8),
            (crate::abi::TRAP_TEXT.name, trap_value as *const u8),
            (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
            (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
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
        let jit = lower_program_jit_value(&input, &symbols)
            .expect("bare signed store+print image lowers");
        let mut probe = ConsoleProbe::default();
        let mut cell = [0_i64; 2];
        // SAFETY: the callbacks use the hidden arena pointer solely as this live probe.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        assert_eq!(probe.printed, vec![value.to_string()]);
        assert_eq!(cell, [crate::abi::TAG_INT, value]);
    }
}
