use super::*;

pub(super) fn bare_int_store_stmt(
    destination: MirPlace,
    source: MirOperand,
    source_ty: MirType,
    target_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: Some(radix_hir::HirStoreSite {
                        kind: radix_hir::HirStoreKind::Declaration,
                        slot: None,
                        inferred_from: None,
                        inferred_text: None,
                    }),
                    flavor: MirConversionFlavor::Runtime,
                    source_ty,
                    target_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![source],
                return_ty: target_ty,
            },
        },
        span: Span::default(),
    }
}

#[test]
fn bare_int_unsigned_max_plus_one_traps_integer_overflow() {
    const CHILD_FLAG: &str = "FABER_CLIF_BARE_INT_OVERFLOW_CHILD";
    if std::env::var_os(CHILD_FLAG).is_some() {
        let types = TypeTable::new();
        let interner = Interner::new();
        let structs = crate::StructMeta::default();
        let unsigned = MirType::semantic(types.primitive(Primitive::Unsigned));
        let span = Span::default();
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![integer_local(0, unsigned)],
                temps: vec![MirTemp {
                    id: MirTempId(0),
                    ty: unsigned,
                    span,
                }],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                            unsigned,
                            unsigned,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(MirTempId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    ty: unsigned,
                                    kind: MirValueKind::Binary {
                                        op: MirBinOp::Add,
                                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                                    },
                                    span,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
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
            (crate::abi::TRAP.name, bare_int_trap_probe as *const u8),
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
            lower_program_jit_value(&input, &symbols).expect("bare unsigned overflow image lowers");
        let mut probe = BareIntProbe::default();
        let mut cell = [0_i64; 2];
        // SAFETY: `bare_int_trap_probe` exits the child before the backstop trap executes.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        panic!("u64::MAX + 1 must trap NUMERUS_OVERFLOW, not return {status}");
    }
    let name = format!(
        "{}::bare_int_unsigned_max_plus_one_traps_integer_overflow",
        module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, path)| path)
    );
    let child = Command::new(std::env::current_exe().expect("test binary path"))
        .arg("--exact")
        .arg(&name)
        .arg("--nocapture")
        .env(CHILD_FLAG, "1")
        .output()
        .expect("spawn bare unsigned overflow child");
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert_eq!(
        child.status.code(),
        Some(BARE_INT_OVERFLOW_EXIT),
        "expected overflow trap exit, stdout={stdout:?}, stderr={:?}",
        String::from_utf8_lossy(&child.stderr),
    );
    let expected = format!("trap={}", crate::lower::trap_text::NUMERUS_OVERFLOW);
    assert!(
        stdout.lines().any(|line| line == expected),
        "expected {expected:?} in stdout, got {stdout:?}"
    );
}

#[repr(C)]
pub(super) struct BareIntPresent {
    tag: i32,
    pub(super) bits: i64,
}

pub(super) unsafe extern "C" fn bare_int_opt_some(
    _arena: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) -> *mut BareIntPresent {
    Box::into_raw(Box::new(BareIntPresent { tag, bits }))
}

pub(super) unsafe extern "C" fn bare_int_opt_bits_or(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
    fallback: i64,
) -> i64 {
    unsafe { handle.as_ref() }.map_or(fallback, |present| present.bits)
}

pub(super) unsafe extern "C" fn bare_int_union_has_tag(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
    tag: i32,
) -> i8 {
    i8::from(unsafe { handle.as_ref() }.is_some_and(|present| present.tag == tag))
}

#[test]
fn bare_int_union_membership_matches_boxed_unsigned_above_i64_max() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let signed_id = types.primitive(Primitive::Signed);
    let text_id = types.primitive(Primitive::String);
    let union_id = types.intern(radix_types::Type::Union(vec![unsigned_id, text_id]));
    let unsigned = MirType::semantic(unsigned_id);
    let signed = MirType::semantic(signed_id);
    let union_ty = MirType::semantic(union_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    // Box `u64::MAX` into `unsigned ∪ string`, verify `is unsigned` holds while `is signed` fails.
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                integer_local(0, unsigned),
                integer_local(1, union_ty),
                integer_local(2, bool_ty),
                integer_local(3, bool_ty),
            ],
            temps: Vec::new(),
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                            unsigned,
                            unsigned,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(1)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    ty: union_ty,
                                    kind: MirValueKind::Operand(MirOperand::Place(
                                        MirPlace::local(MirLocalId(0)),
                                    )),
                                    span,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(2))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                        positive: true,
                                        ty: unsigned,
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                    return_ty: bool_ty,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(3))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                        positive: true,
                                        ty: signed,
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                    return_ty: bool_ty,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(3),
                        },
                        span,
                    },
                    span,
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            then_block: MirBlockId(3),
                            else_block: MirBlockId(2),
                        },
                        span,
                    },
                    span,
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(1),
                        ))),
                        span,
                    },
                    span,
                },
                MirBlock {
                    id: MirBlockId(3),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))),
                        span,
                    },
                    span,
                },
            ],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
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
        (
            crate::abi::UNION_HAS_TAG.name,
            bare_int_union_has_tag as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_FAULT.name,
            trap_conversion_probe as *const u8,
        ),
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
    let jit = lower_program_jit_value(&input, &symbols)
        .expect("bare unsigned union membership image lowers");
    let mut probe = BareIntProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: callbacks ignore the arena or treat it as no-op and allocate boxed cells on heap.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
}

#[derive(Default)]
struct BareIntJsonProbe {
    map_entries: Vec<(String, i32, i64)>,
    record_fields: Vec<(usize, i32, i64)>,
    schemas: Vec<String>,
    /// Optional forced entry returned by `MAP_GET_OPEN` instead of looking up the map.
    forced_open_entry: Option<(i32, i64)>,
}

pub(super) fn bare_int_read_text(ptr: *const u8) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: `text_data` lays out an `i64` length followed by UTF-8 bytes.
    let len = usize::try_from(unsafe { *ptr.cast::<i64>() }).unwrap_or(0);
    let bytes = unsafe { std::slice::from_raw_parts(ptr.add(crate::abi::TEXT_HEADER), len) };
    String::from_utf8_lossy(bytes).into_owned()
}

unsafe extern "C" fn bare_int_map_new(
    _arena: *mut std::ffi::c_void,
    _flag: i32,
) -> *mut Vec<(String, i32, i64)> {
    Box::into_raw(Box::new(Vec::new()))
}

unsafe extern "C" fn bare_int_map_set(
    arena: *mut std::ffi::c_void,
    map: *mut Vec<(String, i32, i64)>,
    _key_tag: i32,
    key_bits: i64,
    val_tag: i32,
    val_bits: i64,
) {
    let key = bare_int_read_text(key_bits as *const u8);
    // SAFETY: `map` came from `bare_int_map_new` and `arena` is `&mut BareIntJsonProbe`.
    unsafe { (*map).push((key.clone(), val_tag, val_bits)) };
    unsafe { &mut *arena.cast::<BareIntJsonProbe>() }
        .map_entries
        .push((key, val_tag, val_bits));
}

pub(super) unsafe extern "C" fn bare_int_dyn_box(
    _arena: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) -> *mut BareIntPresent {
    Box::into_raw(Box::new(BareIntPresent { tag, bits }))
}

unsafe extern "C" fn bare_int_dyn_json(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
) -> i32 {
    i32::from(
        unsafe { handle.as_ref() }
            .is_some_and(|present| present.tag == i32::try_from(crate::abi::TAG_MAP).unwrap_or(0)),
    )
}

unsafe extern "C" fn bare_int_dyn_map(
    _arena: *mut std::ffi::c_void,
    handle: *const BareIntPresent,
    _flag: i32,
) -> *mut Vec<(String, i32, i64)> {
    let Some(present) = (unsafe { handle.as_ref() }) else {
        return std::ptr::null_mut();
    };
    if present.tag != i32::try_from(crate::abi::TAG_MAP).unwrap_or(0) {
        return std::ptr::null_mut();
    }
    present.bits as *mut Vec<(String, i32, i64)>
}

unsafe extern "C" fn bare_int_map_get_open(
    arena: *mut std::ffi::c_void,
    map: *const Vec<(String, i32, i64)>,
    _key_tag: i32,
    key_bits: i64,
) -> *mut BareIntPresent {
    let probe = unsafe { &*arena.cast::<BareIntJsonProbe>() };
    if let Some((tag, bits)) = probe.forced_open_entry {
        return Box::into_raw(Box::new(BareIntPresent { tag, bits }));
    }
    let wanted = bare_int_read_text(key_bits as *const u8);
    let entries = unsafe { &*map };
    entries
        .iter()
        .rev()
        .find(|(key, _, _)| key == &wanted)
        .map_or(std::ptr::null_mut(), |&(_, tag, bits)| {
            Box::into_raw(Box::new(BareIntPresent { tag, bits }))
        })
}

unsafe extern "C" fn bare_int_record_new(
    _arena: *mut std::ffi::c_void,
    _name: *const u8,
    _variant: i32,
) -> *mut TestRecord {
    TestRecord::new_boxed()
}

unsafe extern "C" fn bare_int_record_new_wide(
    _arena: *mut std::ffi::c_void,
    _name: *const u8,
    _variant: i32,
    _field_capacity: i64,
    _wide_words: i64,
) -> *mut TestRecord {
    TestRecord::new_boxed()
}

unsafe extern "C" fn bare_int_record_set(
    arena: *mut std::ffi::c_void,
    record: *mut TestRecord,
    position: i64,
    name: *const u8,
    tag: i32,
    bits: i64,
) {
    let position = usize::try_from(position).expect("record field position");
    unsafe { &mut *record }.set(position, name, tag, bits);
    unsafe { &mut *arena.cast::<BareIntJsonProbe>() }
        .record_fields
        .push((position, tag, bits));
}

unsafe extern "C" fn bare_int_record_get(
    _arena: *mut std::ffi::c_void,
    record: *const TestRecord,
    position: i64,
) -> i64 {
    let position = usize::try_from(position).expect("record field position");
    unsafe { &*record }.get(position)
}

unsafe extern "C" fn bare_int_dyn_json_record_list(
    arena: *mut std::ffi::c_void,
    _entry: *const BareIntPresent,
    _name: *const u8,
    schema: *const u8,
) -> *mut Vec<i64> {
    let decoded = bare_int_read_text(schema);
    unsafe { &mut *arena.cast::<BareIntJsonProbe>() }
        .schemas
        .push(decoded);
    Box::into_raw(Box::new(Vec::new()))
}

#[test]
fn bare_int_open_data_and_json_record_fields_preserve_high_unsigned() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let unsigned = MirType::semantic(unsigned_id);
    let json_ty = MirType::semantic(types.primitive(Primitive::Json));
    let span = Span::default();

    let row_def = radix_hir::DefId(10);
    let row_id = types.intern(radix_types::Type::Struct(row_def));
    let row_ty = MirType::semantic(row_id);
    let count_sym = interner.intern("count");
    let rows_sym = interner.intern("rows");
    let batch_def = radix_hir::DefId(11);
    let batch_id = types.intern(radix_types::Type::Struct(batch_def));
    let batch_ty = MirType::semantic(batch_id);
    let row_list_ty = MirType::semantic(types.intern(radix_types::Type::Array(row_id)));

    let mut structs = crate::StructMeta::default();
    structs.names.insert(row_def, "Row".to_owned());
    structs.order.insert(row_def, vec![count_sym]);
    structs
        .fields
        .insert(row_def, [(count_sym, unsigned)].into_iter().collect());
    structs.names.insert(batch_def, "Batch".to_owned());
    structs.order.insert(batch_def, vec![rows_sym]);
    structs
        .fields
        .insert(batch_def, [(rows_sym, row_list_ty)].into_iter().collect());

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
        (crate::abi::MAP_NEW.name, bare_int_map_new as *const u8),
        (crate::abi::MAP_SET.name, bare_int_map_set as *const u8),
        (
            crate::abi::MAP_GET_OPEN.name,
            bare_int_map_get_open as *const u8,
        ),
        (crate::abi::DYN_BOX.name, bare_int_dyn_box as *const u8),
        (crate::abi::DYN_JSON.name, bare_int_dyn_json as *const u8),
        (crate::abi::DYN_MAP.name, bare_int_dyn_map as *const u8),
        (crate::abi::OPT_SOME.name, bare_int_opt_some as *const u8),
        (
            crate::abi::OPT_BITS_OR.name,
            bare_int_opt_bits_or as *const u8,
        ),
        (
            crate::abi::UNION_HAS_TAG.name,
            bare_int_union_has_tag as *const u8,
        ),
        (
            crate::abi::RECORD_NEW.name,
            bare_int_record_new as *const u8,
        ),
        (
            crate::abi::RECORD_NEW_WIDE.name,
            bare_int_record_new_wide as *const u8,
        ),
        (
            crate::abi::RECORD_SET.name,
            bare_int_record_set as *const u8,
        ),
        (
            crate::abi::RECORD_GET.name,
            bare_int_record_get as *const u8,
        ),
        (
            crate::abi::DYN_JSON_RECORD_LIST.name,
            bare_int_dyn_json_record_list as *const u8,
        ),
        (crate::abi::LIST_NEW.name, list_new_value as *const u8),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_FAULT.name,
            trap_conversion_probe as *const u8,
        ),
        (crate::abi::TRAP_STORE.name, trap_store_value as *const u8),
        (
            crate::abi::TRAP_STORE_WIDE.name,
            trap_store_wide_value as *const u8,
        ),
    ];

    // 1. Round-trip `Row { count: u64::MAX }` -> `json` -> `Row` and read `Row.count` back.
    for value in [1_u64 << 63, u64::MAX] {
        let program = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: Vec::new(),
                locals: vec![
                    integer_local(0, unsigned),
                    integer_local(1, row_ty),
                    integer_local(2, json_ty),
                    integer_local(3, row_ty),
                    integer_local(4, row_ty),
                ],
                temps: Vec::new(),
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        bare_int_store_stmt(
                            MirPlace::local(MirLocalId(0)),
                            MirOperand::Constant(MirConstant::UInt(value)),
                            unsigned,
                            unsigned,
                        ),
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(1)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Struct(row_def),
                                    ty: row_ty,
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: count_sym,
                                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    }]),
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(4)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Struct(row_def),
                                    ty: row_ty,
                                    fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                        name: count_sym,
                                        value: MirOperand::Constant(MirConstant::UInt(0)),
                                    }]),
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(2))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: row_ty,
                                        target_ty: json_ty,
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                    return_ty: json_ty,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(3))),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: json_ty,
                                        target_ty: row_ty,
                                        params: Vec::new(),
                                        recovery: Some(MirOperand::Place(MirPlace::local(
                                            MirLocalId(4),
                                        ))),
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                                    return_ty: row_ty,
                                },
                            },
                            span,
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(3)),
                            projections: vec![MirProjection::Field(count_sym)],
                        }))),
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
            .expect("bare unsigned struct json round-trip lowers");
        let mut probe = BareIntJsonProbe::default();
        let mut cell = [0_i64; 2];
        // SAFETY: probe lives for the entire JIT invocation.
        let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
        assert_eq!(status, 0);
        let u64_tag = i32::try_from(crate::abi::TAG_U64).expect("u64 tag fits i32");
        assert_eq!(
            probe.map_entries,
            vec![("count".to_owned(), u64_tag, value.cast_signed())]
        );
        assert_eq!(cell, [crate::abi::TAG_U64, value.cast_signed()]);
        assert_eq!(
            probe.record_fields.last(),
            Some(&(0, u64_tag, value.cast_signed()))
        );

        // Negative signed integer in JSON must fail decoding and select the fallback `0`.
        let mut neg_probe = BareIntJsonProbe {
            forced_open_entry: Some((i32::try_from(crate::abi::TAG_INT).expect("signed tag"), -1)),
            ..BareIntJsonProbe::default()
        };
        let mut neg_cell = [0_i64; 2];
        let neg_status =
            unsafe { (jit.value_entry())((&raw mut neg_probe).cast(), neg_cell.as_mut_ptr()) };
        assert_eq!(neg_status, 0);
        assert_eq!(neg_cell, [crate::abi::TAG_U64, 0]);
    }

    // 2. Decoding `Batch { rows: list<Row> }` emits the `'u'` JSON record schema for `count`.
    let batch_program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                integer_local(0, row_ty),
                integer_local(1, json_ty),
                integer_local(2, batch_ty),
                integer_local(3, batch_ty),
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Struct(row_def),
                                ty: row_ty,
                                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                    name: count_sym,
                                    value: MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                                }]),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: row_ty,
                                    target_ty: json_ty,
                                    params: Vec::new(),
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: json_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: json_ty,
                                    target_ty: batch_ty,
                                    params: Vec::new(),
                                    recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(
                                        3,
                                    )))),
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                return_ty: batch_ty,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Int)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let batch_input = ProgramInput {
        structs: &structs,
        program: &batch_program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let batch_jit = lower_program_jit_value(&batch_input, &symbols)
        .expect("bare unsigned nested json record schema lowers");
    let mut batch_probe = BareIntJsonProbe::default();
    let mut batch_cell = [0_i64; 2];
    let status = unsafe {
        (batch_jit.value_entry())((&raw mut batch_probe).cast(), batch_cell.as_mut_ptr())
    };
    assert_eq!(status, 0);
    assert_eq!(
        batch_probe.schemas,
        vec!["u0000000500000005countcount".to_owned()]
    );
}

#[test]
fn bare_int_call_boxes_constant_unsigned_argument_with_u64_tag() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let signed_id = types.primitive(Primitive::Signed);
    let text_id = types.primitive(Primitive::String);
    let union_id = types.intern(radix_types::Type::Union(vec![unsigned_id, text_id]));
    let opt_unsigned_id = types.intern(radix_types::Type::Option(unsigned_id));
    let unsigned = MirType::semantic(unsigned_id);
    let signed = MirType::semantic(signed_id);
    let union_ty = MirType::semantic(union_id);
    let opt_unsigned = MirType::semantic(opt_unsigned_id);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    // Helper checking that a boxed parameter matches `is unsigned` (TAG_U64) and not `is signed`.
    let make_checker = |id: u32, param_ty: MirType| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: param_ty,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![
            integer_local(0, param_ty),
            integer_local(1, bool_ty),
            integer_local(2, bool_ty),
        ],
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                    positive: true,
                                    ty: unsigned,
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: bool_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::TypeCheck(radix_mir::MirTypeCheckOp {
                                    positive: true,
                                    ty: signed,
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: bool_ty,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        then_block: MirBlockId(3),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        0,
                    )))),
                    span,
                },
                span,
            },
        ],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // Call union helper with constant `UInt(u64::MAX)` and option helper with constant `Int(42)`.
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![
            integer_local(0, int_ty),
            integer_local(1, int_ty),
            integer_local(2, int_ty),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Constant(MirConstant::UInt(u64::MAX))],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: vec![MirOperand::Constant(MirConstant::Int(42))],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            ty: int_ty,
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span,
            },
            span,
        }],
        return_ty: int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![
            entry,
            make_checker(1, union_ty),
            make_checker(2, opt_unsigned),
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
        (
            crate::abi::UNION_HAS_TAG.name,
            bare_int_union_has_tag as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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
        .expect("constant unsigned call-argument boxing lowers");
    let mut probe = BareIntProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: callbacks allocate boxed cells on the heap and ignore the arena pointer.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 2]);
}

#[derive(Default)]
struct BareIntBoxTagProbe {
    tags: Vec<i32>,
}

unsafe extern "C" fn bare_int_recording_opt_some(
    arena: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) -> *mut BareIntPresent {
    // SAFETY: test passes `&mut BareIntBoxTagProbe` as the hidden arena pointer.
    unsafe { &mut *arena.cast::<BareIntBoxTagProbe>() }
        .tags
        .push(tag);
    Box::into_raw(Box::new(BareIntPresent { tag, bits }))
}

#[test]
fn bare_int_union_assignment_preserves_constant_f32_and_u64_tags() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let structs = crate::StructMeta::default();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let text_id = types.primitive(Primitive::String);
    let signed_id = types.primitive(Primitive::Signed);
    let unsigned_id = types.primitive(Primitive::Unsigned);
    let f32_union_id = types.intern(radix_types::Type::Union(vec![f32_id, text_id]));
    let int_union_id = types.intern(radix_types::Type::Union(vec![signed_id, unsigned_id]));
    let f32_ty = MirType::semantic(f32_id);
    let unsigned_ty = MirType::semantic(unsigned_id);
    let f32_union = MirType::semantic(f32_union_id);
    let int_union = MirType::semantic(int_union_id);
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let span = Span::default();

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![integer_local(0, f32_union), integer_local(1, int_union)],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                ty: f32_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Float(1.5),
                                )),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                ty: unsigned_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(42),
                                )),
                                span,
                            },
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                        1,
                    )))),
                    span,
                },
                span,
            }],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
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
        (
            crate::abi::OPT_SOME.name,
            bare_int_recording_opt_some as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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
        lower_program_jit_value(&input, &symbols).expect("constant union assignment boxing lowers");
    let mut probe = BareIntBoxTagProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(
        probe.tags,
        vec![
            i32::try_from(crate::abi::TAG_FLOAT32).expect("f32 tag"),
            i32::try_from(crate::abi::TAG_U64).expect("u64 tag"),
        ]
    );
}

#[derive(Default)]
struct InlineRecordProbe {
    record_set_calls: usize,
    record_get_calls: usize,
}

unsafe extern "C" fn counting_record_set(
    arena: *mut std::ffi::c_void,
    record: *mut TestRecord,
    position: i64,
    name: *const u8,
    tag: i32,
    bits: i64,
) {
    let position = usize::try_from(position).expect("record position");
    unsafe { &mut *record }.set(position, name, tag, bits);
    unsafe { &mut *arena.cast::<InlineRecordProbe>() }.record_set_calls += 1;
}

unsafe extern "C" fn counting_record_get(
    arena: *mut std::ffi::c_void,
    record: *const TestRecord,
    position: i64,
) -> i64 {
    let position = usize::try_from(position).expect("record position");
    unsafe { &mut *arena.cast::<InlineRecordProbe>() }.record_get_calls += 1;
    unsafe { &*record }.get(position)
}
#[test]
fn inline_record_field_read_and_write_bypass_runtime_calls() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let span = Span::default();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let def = radix_hir::DefId(4200);
    let x_sym = interner.intern("x");
    let y_sym = interner.intern("y");
    let struct_ty = MirType::semantic(types.intern(radix_types::Type::Struct(def)));

    let mut structs = crate::StructMeta::default();
    structs.names.insert(def, "Point".to_owned());
    structs.order.insert(def, vec![x_sym, y_sym]);
    structs.fields.insert(
        def,
        [(x_sym, int_ty), (y_sym, int_ty)].into_iter().collect(),
    );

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
                    ty: struct_ty,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: int_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: None,
                    ty: int_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: int_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Struct(def),
                                ty: struct_ty,
                                fields: MirAggregateFields::Named(vec![
                                    MirNamedOperand {
                                        name: x_sym,
                                        value: MirOperand::Constant(MirConstant::Int(10)),
                                    },
                                    MirNamedOperand {
                                        name: y_sym,
                                        value: MirOperand::Constant(MirConstant::Int(20)),
                                    },
                                ]),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Field(x_sym)],
                            },
                            value: MirValue {
                                id: MirValueId(0),
                                ty: int_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(35),
                                )),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(1),
                                ty: int_ty,
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![MirProjection::Field(x_sym)],
                                })),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(2)),
                            value: MirValue {
                                id: MirValueId(2),
                                ty: int_ty,
                                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![MirProjection::Field(y_sym)],
                                })),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(3),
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
                    },
                ],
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
            is_arena: false,
            shader_stage: None,
            span,
        }],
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
        (
            crate::abi::RECORD_NEW.name,
            bare_int_record_new as *const u8,
        ),
        (
            crate::abi::RECORD_NEW_WIDE.name,
            bare_int_record_new_wide as *const u8,
        ),
        (
            crate::abi::RECORD_SET.name,
            counting_record_set as *const u8,
        ),
        (
            crate::abi::RECORD_GET.name,
            counting_record_get as *const u8,
        ),
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::TRAP_FAULT.name, trap_fault_value as *const u8),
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
        lower_program_jit_value(&input, &symbols).expect("inline record field program lowers");
    let mut probe = InlineRecordProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[1], 55);
    assert_eq!(
        probe.record_set_calls, 2,
        "only initial struct construction calls RECORD_SET; field mutation runs inline"
    );
    assert_eq!(
        probe.record_get_calls, 0,
        "field reads run inline without calling RECORD_GET"
    );
}
