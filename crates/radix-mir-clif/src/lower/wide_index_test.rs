use super::*;

/// Build a two-element list local, read/write it through index projections, and
/// return `first + second`.
fn lower_index_program(
    int_ty: MirType,
    list_ty: MirType,
    reads: [(u32, MirOperand); 2],
    write: Option<(MirOperand, i64)>,
) -> MirProgram {
    let span = Span::default();
    let mut statements = vec![MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(0)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: list_ty,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(10))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(20))),
                ]),
            },
        },
        span,
    }];
    let mut value_id = 0_u32;
    let mut assign = |statements: &mut Vec<MirStatement>, place, operand: MirOperand| {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(value_id),
                    ty: int_ty,
                    kind: MirValueKind::Operand(operand),
                    span,
                },
            },
            span,
        });
        value_id += 1;
    };
    if let Some((index, value)) = write {
        assign(
            &mut statements,
            MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: vec![MirProjection::Index(index)],
            },
            MirOperand::Constant(MirConstant::Int(value)),
        );
    }
    for (local, index) in reads {
        assign(
            &mut statements,
            MirPlace::local(MirLocalId(local)),
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: vec![MirProjection::Index(index)],
            }),
        );
    }
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(0)),
            value: MirValue {
                id: MirValueId(value_id),
                ty: int_ty,
                kind: MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                },
                span,
            },
        },
        span,
    });
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: list_ty,
                    mutable: true,
                    span,
                },
                integer_local(1, int_ty),
                integer_local(2, int_ty),
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                    span,
                },
                span,
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    }
}

fn run_index_program(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
) -> (i64, usize, usize) {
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
        (crate::abi::LIST_NEW.name, list_new_value as *const u8),
        (crate::abi::LIST_PUSH.name, list_push_value as *const u8),
        (crate::abi::LIST_GET.name, counting_list_get as *const u8),
        (crate::abi::LIST_SET.name, counting_list_set as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
    ];
    let structs = crate::StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &symbols).expect("index projection program lowers");
    let mut probe = InlineListProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    (cell[1], probe.list_get_calls, probe.list_set_calls)
}

#[test]
fn inline_list_element_read_and_write_bypass_runtime_calls() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let list_ty = MirType::semantic(types.array(int_id));
    let program = lower_index_program(
        int_ty,
        list_ty,
        [
            (1, MirOperand::Constant(MirConstant::Int(1))),
            (2, MirOperand::Constant(MirConstant::Int(0))),
        ],
        Some((MirOperand::Constant(MirConstant::Int(0)), 35)),
    );
    let (result, get_calls, set_calls) = run_index_program(&program, &types, &interner);
    assert_eq!(result, 55, "20 is read before the slot is rewritten to 35");
    assert_eq!(
        (get_calls, set_calls),
        (0, 0),
        "in-range element reads and writes run inline without runtime calls"
    );
}

#[test]
fn out_of_range_list_indexes_take_the_runtime_fallback() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let list_ty = MirType::semantic(types.array(int_id));
    let program = lower_index_program(
        int_ty,
        list_ty,
        [
            (1, MirOperand::Constant(MirConstant::Int(5))),
            (2, MirOperand::Constant(MirConstant::Int(-1))),
        ],
        None,
    );
    let (result, get_calls, set_calls) = run_index_program(&program, &types, &interner);
    assert_eq!(result, 0);
    assert_eq!(
        (get_calls, set_calls),
        (2, 0),
        "past-the-end and negative indexes branch to the trapping runtime read"
    );
}

// This probe exercises the generated narrowing edge; production supplies the wide runtime.
static WIDE_INDEX_STATUS: AtomicI64 = AtomicI64::new(0);

unsafe extern "C" fn wide_index_from_dec(
    _: *const std::ffi::c_void,
    out: *mut u8,
    text: *const u8,
    len: i64,
    _: i32,
    _: i32,
    _: i32,
) {
    let bytes = unsafe { std::slice::from_raw_parts(text, len as usize) };
    let value: i128 = std::str::from_utf8(bytes).unwrap().parse().unwrap();
    unsafe { out.add(8).cast::<i128>().write_unaligned(value) };
}

unsafe extern "C" fn wide_index_copy(
    _: *const std::ffi::c_void,
    dst: *mut u8,
    src: *const u8,
    _: i32,
) {
    unsafe { std::ptr::copy(src, dst, 24) };
}

unsafe extern "C" fn wide_index_narrow(
    _: *const std::ffi::c_void,
    ptr: *const u8,
    lo: i64,
    lo_hi: i64,
    hi: i64,
    hi_hi: i64,
    policy: i32,
    suffix: *const u8,
    len: i64,
) -> i64 {
    assert_eq!(
        (lo, lo_hi, hi, hi_hi, policy, len),
        (i64::MIN, -1, i64::MAX, 0, 0, 0)
    );
    assert!(suffix.is_null());
    let value = unsafe { ptr.add(8).cast::<i128>().read_unaligned() };
    WIDE_INDEX_STATUS.store(i64::from(i64::try_from(value).is_err()), Ordering::SeqCst);
    value as i64
}

unsafe extern "C" fn wide_index_status(_: *const std::ffi::c_void) -> i32 {
    WIDE_INDEX_STATUS.load(Ordering::SeqCst) as i32
}

#[test]
fn wide_list_index_checked_before_access() {
    const CHILD: &str = "RADIX_WIDE_INDEX_TRAP_CHILD";
    let child = std::env::var(CHILD).ok();
    let mut types = TypeTable::new();
    let int_id = types.primitive(Primitive::Int);
    let int_ty = MirType::semantic(int_id);
    let list_ty = MirType::semantic(types.array(int_id));
    let wide_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let wide_index = MirOperand::Place(MirPlace::local(MirLocalId(3)));
    let mut program = lower_index_program(
        int_ty,
        list_ty,
        [
            (1, wide_index),
            (2, MirOperand::Constant(MirConstant::Int(0))),
        ],
        None,
    );
    let function = &mut program.functions[0];
    function.locals.push(integer_local(3, wide_ty));
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(3)),
                value: MirValue {
                    id: MirValueId(100),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                        match child.as_deref() {
                            Some("large") => "18446744073709551617",
                            Some("negative") => "-1",
                            _ => "1",
                        }
                        .to_owned(),
                    ))),
                    ty: wide_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        },
    );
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
        (crate::abi::LIST_NEW.name, list_new_value as *const u8),
        (crate::abi::LIST_PUSH.name, list_push_value as *const u8),
        (crate::abi::LIST_GET.name, counting_list_get as *const u8),
        (crate::abi::LIST_SET.name, counting_list_set as *const u8),
        (crate::abi::TRAP.name, bare_int_trap_probe as *const u8),
        (
            crate::abi::WIDE_LIMBS_COPY.name,
            wide_index_copy as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            wide_index_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            wide_index_narrow as *const u8,
        ),
        (
            crate::abi::PARSE_STATUS.name,
            wide_index_status as *const u8,
        ),
    ];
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
    let jit = lower_program_jit_value(&input, &symbols).expect("wide index image lowers");
    let mut probe = InlineListProbe::default();
    let mut result = [0_i64; 2];
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), result.as_mut_ptr()) };
    assert_ne!(
        child.as_deref(),
        Some("large"),
        "oversized index returned instead of trapping"
    );
    if child.as_deref() == Some("negative") {
        assert_eq!((status, result[1], probe.list_get_calls), (0, 10, 1));
        return;
    }
    assert_eq!((status, result[1], probe.list_get_calls), (0, 30, 0));
    let name = format!(
        "{}::wide_list_index_checked_before_access",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    let output = Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg(&name)
        .arg("--nocapture")
        .env(CHILD, "large")
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(BARE_INT_OVERFLOW_EXIT),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains(&format!(
        "trap={}",
        crate::lower::trap_text::INTEGER_INDEX_OUT_OF_RANGE
    )));
    let negative = Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg(name)
        .arg("--nocapture")
        .env(CHILD, "negative")
        .output()
        .unwrap();
    assert!(
        negative.status.success(),
        "negative-index child: {}",
        String::from_utf8_lossy(&negative.stdout)
    );
}
