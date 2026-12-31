//! Lowering, declaration, and emitted CLIF IR tests for #239 (scalar replacement of proven
//! local integer pairs).

use std::ffi::c_void;

use cranelift_module::Module;
use radix_hir::{DefId, HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBinOp, MirBlock, MirBlockId, MirCallee,
    MirConstant, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

use crate::StructMeta;
use crate::abi;
use crate::lower::{
    ProgramInput, lower_program, lower_program_jit_value, lower_test::with_captured_ir,
};

const RECORD_RUNTIME_SYMBOLS: &[&str] = &[
    abi::RECORD_NEW.name,
    abi::RECORD_NEW_WIDE.name,
    abi::RECORD_SET.name,
    abi::RECORD_SET_WIDE.name,
    abi::RECORD_GET.name,
];

fn assert_no_record_symbols_declared(module: &cranelift_object::ObjectModule, context: &str) {
    let declared: Vec<String> = module
        .declarations()
        .get_functions()
        .map(|(id, decl)| decl.linkage_name(id).into_owned())
        .collect();
    for sym in RECORD_RUNTIME_SYMBOLS {
        assert!(
            !declared.iter().any(|name| name == sym),
            "{context}: expected zero `{sym}` imports in module declarations, got: {declared:?}"
        );
    }
}

fn assert_has_record_symbols_declared(module: &cranelift_object::ObjectModule, context: &str) {
    let declared: Vec<String> = module
        .declarations()
        .get_functions()
        .map(|(id, decl)| decl.linkage_name(id).into_owned())
        .collect();
    let has_new = declared
        .iter()
        .any(|name| name == abi::RECORD_NEW.name || name == abi::RECORD_NEW_WIDE.name);
    let has_set = declared
        .iter()
        .any(|name| name == abi::RECORD_SET.name || name == abi::RECORD_SET_WIDE.name);
    assert!(
        has_new && has_set,
        "{context}: expected record allocation and field init imports in module declarations, got: {declared:?}"
    );
}

#[derive(Default)]
struct ProbeState {
    map_get_keys: Vec<i64>,
    next_map_tag: i64,
    trap_called: bool,
}

unsafe extern "C" fn display_tokens_stub(
    _arena: *const c_void,
    _true_ptr: *const c_void,
    _true_len: i64,
    _false_ptr: *const c_void,
    _false_len: i64,
    _none_ptr: *const c_void,
    _none_len: i64,
    _tuple_ptr: *const c_void,
    _tuple_len: i64,
) {
}

unsafe extern "C" fn call_boundary_stub(_arena: *const c_void) {}

unsafe extern "C" fn trap_flag_stub(arena: *mut c_void, _ptr: *const u8, _len: i64) {
    if !arena.is_null() {
        // SAFETY: tests that trigger traps pass a live `&mut ProbeState`.
        unsafe { (*arena.cast::<ProbeState>()).trap_called = true };
    }
}

unsafe extern "C" fn trap_fault_stub(_arena: *mut c_void, _code: i32, _ptr: *const u8, _len: i64) {}

unsafe extern "C" fn trap_store_stub(
    arena: *mut c_void,
    _lo: i64,
    _hi: i64,
    _ptr: *const u8,
    _len: i64,
) {
    if !arena.is_null() {
        // SAFETY: tests that trigger traps pass a live `&mut ProbeState`.
        unsafe { (*arena.cast::<ProbeState>()).trap_called = true };
    }
}

unsafe extern "C" fn trap_store_wide_stub(
    arena: *mut c_void,
    _lo: i64,
    _hi: i64,
    _ptr: *const u8,
    _len: i64,
    _unsigned: i8,
) {
    if !arena.is_null() {
        // SAFETY: tests that trigger traps pass a live `&mut ProbeState`.
        unsafe { (*arena.cast::<ProbeState>()).trap_called = true };
    }
}

unsafe extern "C" fn map_get_log_stub(arena: *mut c_void, map: i64, _tag: i32, key: i64) -> i64 {
    // SAFETY: `arena` points to a live `ProbeState` in `reversed_field_order_evaluates_in_schema_order_and_snapshots`.
    let state = unsafe { &mut *arena.cast::<ProbeState>() };
    state.map_get_keys.push(key);
    // Encode distinct return value from map tag and key so subtraction checks snapshot order.
    map + key
}

unsafe extern "C" fn map_new_seq_stub(arena: *mut c_void, _kind: i32) -> i64 {
    // SAFETY: `arena` points to a live `ProbeState` in `reversed_field_order_evaluates_in_schema_order_and_snapshots`.
    let state = unsafe { &mut *arena.cast::<ProbeState>() };
    if state.next_map_tag == 0 {
        state.next_map_tag = 100;
    } else {
        state.next_map_tag = 500;
    }
    state.next_map_tag
}

unsafe extern "C" fn unexpected_abort() {
    std::process::abort();
}

unsafe extern "C" fn replay_noop() {}

unsafe extern "C" fn replay_narrow_store_fail(arena: *mut c_void) -> i64 {
    if !arena.is_null() {
        // SAFETY: `arena` points to a live `ProbeState` in `overflow_cold_replay_traps_without_record_calls`.
        unsafe { (*arena.cast::<ProbeState>()).trap_called = true };
    }
    0
}

unsafe extern "C" fn parse_status_fail(_arena: *const c_void) -> i32 {
    1
}

unsafe extern "C" fn zero_i64(_arena: *const c_void) -> i64 {
    0
}

/// Stub table that intentionally OMITS all `__faber_clif_v1_record_*` symbols:
/// any emitted record runtime call causes JIT finalization to fail.
/// Cold-replay wide-limb helpers abort if ever reached on the non-overflowing hot path.
fn scalar_only_stubs() -> [(&'static str, *const u8); 16] {
    [
        (
            abi::SET_DISPLAY_TOKENS.name,
            display_tokens_stub as *const u8,
        ),
        (abi::CALL_ENTER.name, call_boundary_stub as *const u8),
        (abi::CALL_LEAVE.name, call_boundary_stub as *const u8),
        (abi::TRAP.name, trap_flag_stub as *const u8),
        (abi::TRAP_TEXT.name, trap_flag_stub as *const u8),
        (abi::TRAP_FAULT.name, trap_fault_stub as *const u8),
        (abi::TRAP_STORE.name, trap_store_stub as *const u8),
        (abi::TRAP_STORE_WIDE.name, trap_store_wide_stub as *const u8),
        (abi::WIDE_LIMBS_FROM_I64.name, unexpected_abort as *const u8),
        (abi::WIDE_LIMBS_FROM_U64.name, unexpected_abort as *const u8),
        (
            abi::WIDE_LIMBS_FROM_I128.name,
            unexpected_abort as *const u8,
        ),
        (abi::WIDE_LIMBS_BINOP.name, unexpected_abort as *const u8),
        (abi::WIDE_LIMBS_COPY.name, unexpected_abort as *const u8),
        (
            abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            unexpected_abort as *const u8,
        ),
        (abi::PARSE_STATUS.name, unexpected_abort as *const u8),
        (abi::WIDE_HI.name, unexpected_abort as *const u8),
    ]
}

fn wide_replay_stubs() -> [(&'static str, *const u8); 16] {
    [
        (
            abi::SET_DISPLAY_TOKENS.name,
            display_tokens_stub as *const u8,
        ),
        (abi::CALL_ENTER.name, call_boundary_stub as *const u8),
        (abi::CALL_LEAVE.name, call_boundary_stub as *const u8),
        (abi::TRAP.name, trap_flag_stub as *const u8),
        (abi::TRAP_TEXT.name, trap_flag_stub as *const u8),
        (abi::TRAP_FAULT.name, trap_fault_stub as *const u8),
        (abi::TRAP_STORE.name, trap_store_stub as *const u8),
        (abi::TRAP_STORE_WIDE.name, trap_store_wide_stub as *const u8),
        (abi::WIDE_LIMBS_FROM_I64.name, replay_noop as *const u8),
        (abi::WIDE_LIMBS_FROM_U64.name, replay_noop as *const u8),
        (abi::WIDE_LIMBS_FROM_I128.name, replay_noop as *const u8),
        (abi::WIDE_LIMBS_BINOP.name, replay_noop as *const u8),
        (abi::WIDE_LIMBS_COPY.name, replay_noop as *const u8),
        (
            abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            replay_narrow_store_fail as *const u8,
        ),
        (abi::PARSE_STATUS.name, parse_status_fail as *const u8),
        (abi::WIDE_HI.name, zero_i64 as *const u8),
    ]
}

fn new_object_module() -> cranelift_object::ObjectModule {
    let builder = cranelift_object::ObjectBuilder::new(
        cranelift_native::builder_with_options(false)
            .expect("native builder")
            .finish(cranelift_codegen::settings::Flags::new(
                cranelift_codegen::settings::builder(),
            ))
            .expect("isa"),
        "test",
        cranelift_module::default_libcall_names(),
    )
    .expect("object builder");
    cranelift_object::ObjectModule::new(builder)
}

struct TestFixture {
    types: TypeTable,
    interner: Interner,
    structs: StructMeta,
    int_ty: MirType,
    wide_ty: MirType,
    bool_ty: MirType,
    pair_def: DefId,
    pair_ty: MirType,
    slot_ty: MirType,
    field_a: Symbol,
    field_b: Symbol,
    field_current: Symbol,
}

impl TestFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let int_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
        let wide_ty = MirType::semantic(types.intern(Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::SignedBits(65),
        )));
        let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));
        let pair_def = DefId(4096);
        let pair_ty = MirType::semantic(types.intern(Type::Struct(pair_def)));
        let slot_def = DefId(4097);
        let slot_ty = MirType::semantic(types.intern(Type::Struct(slot_def)));
        let field_a = interner.intern("a");
        let field_b = interner.intern("b");
        let field_current = interner.intern("current");

        let mut structs = StructMeta::default();
        structs.order.insert(pair_def, vec![field_a, field_b]);
        structs.fields.insert(
            pair_def,
            [(field_a, int_ty), (field_b, int_ty)].into_iter().collect(),
        );
        structs.names.insert(pair_def, "Pair".to_owned());
        structs.order.insert(slot_def, vec![field_current]);
        structs
            .fields
            .insert(slot_def, [(field_current, pair_ty)].into_iter().collect());
        structs.names.insert(slot_def, "PairSlot".to_owned());

        Self {
            types,
            interner,
            structs,
            int_ty,
            wide_ty,
            bool_ty,
            pair_def,
            pair_ty,
            slot_ty,
            field_a,
            field_b,
            field_current,
        }
    }

    fn pair_field_place(&self, base: MirPlaceBase, field: Symbol) -> MirPlace {
        MirPlace {
            base,
            projections: vec![MirProjection::Field(field)],
        }
    }

    fn pair_construct(&self, dest: MirPlace, a: MirOperand, b: MirOperand) -> MirStatement {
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

    fn convert_int_return(
        &self,
        dest: MirPlace,
        source: MirOperand,
        source_ty: MirType,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(dest),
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
                        target_ty: self.int_ty,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![source],
                    return_ty: self.int_ty,
                },
            },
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

    fn sum_pair_record_fn(&self, id: MirFunctionId) -> MirFunction {
        let sum_ty = self.wide_ty;
        MirFunction {
            id,
            name: Some(self.field_a),
            source: None,
            params: vec![
                self.int_param(0, self.field_a),
                self.int_param(1, self.field_b),
            ],
            locals: vec![
                self.local(0, self.int_ty, false),
                self.local(1, self.int_ty, false),
                self.local(2, self.pair_ty, false),
            ],
            temps: vec![
                self.temp(0, self.pair_ty),
                self.temp(1, sum_ty),
                self.temp(2, self.int_ty),
            ],
            return_ty: self.int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    self.pair_construct(
                        MirPlace::temp(MirTempId(0)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ),
                    self.assign_operand(
                        0,
                        MirPlace::local(MirLocalId(2)),
                        self.pair_ty,
                        MirOperand::Temp(MirTempId(0)),
                    ),
                    self.assign_binary(
                        1,
                        MirPlace::temp(MirTempId(1)),
                        sum_ty,
                        MirBinOp::Add,
                        MirOperand::Place(
                            self.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), self.field_a),
                        ),
                        MirOperand::Place(
                            self.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), self.field_b),
                        ),
                    ),
                    self.convert_int_return(
                        MirPlace::temp(MirTempId(2)),
                        MirOperand::Temp(MirTempId(1)),
                        sum_ty,
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            span: Span::default(),
        }
    }

    fn call_entry(&self, callee: MirFunctionId, a: i64, b: i64) -> MirFunction {
        MirFunction {
            id: MirFunctionId(0),
            name: None,
            source: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: vec![self.temp(0, self.int_ty)],
            return_ty: self.int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(0))),
                        callee: MirCallee::Function(callee),
                        args: vec![
                            MirOperand::Constant(MirConstant::Int(a)),
                            MirOperand::Constant(MirConstant::Int(b)),
                        ],
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            span: Span::default(),
        }
    }
}

#[test]
fn admitted_sum_pair_record_emits_no_record_calls_in_jit_or_object_ir() {
    let f = TestFixture::new();
    let program = MirProgram {
        functions: vec![
            f.call_entry(MirFunctionId(1), 19, 23),
            f.sum_pair_record_fn(MirFunctionId(1)),
        ],
    };
    let input = ProgramInput {
        structs: &f.structs,
        program: &program,
        types: &f.types,
        interner: &f.interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    // JIT path: omit ALL `__faber_clif_v1_record_*` stubs (any reference fails finalization)
    // and assert `exact_store` fuses `l2.a + l2.b` directly to native `sadd_overflow`.
    let (jit, jit_ir) = with_captured_ir(|| {
        lower_program_jit_value(&input, &scalar_only_stubs())
            .expect("admitted sum_pair_record must lower without any record runtime symbols")
    });
    assert!(
        jit_ir.iter().any(|ir| ir.contains("sadd_overflow")),
        "expected fused native sadd_overflow for sum_pair_record:\n{}",
        jit_ir.join("\n")
    );
    let mut cell = [0_i64; 2];
    let mut probe = ProbeState::default();
    // SAFETY: `probe` and `cell` live for the duration of the call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], abi::TAG_INT);
    assert_eq!(cell[1], 42);
    assert!(!probe.trap_called);

    // Native AOT object path: assert zero `__faber_clif_v1_record_*` imports in module declarations.
    let mut module = new_object_module();
    let mut state =
        crate::lower::build_module_state(&mut module, &input, crate::lower::EntryMode::InProcess);
    state.function_id(MirFunctionId(1)).expect("declare");
    crate::lower::drain_pending_lowering(&mut state).expect("lower sum_pair_record");
    assert_no_record_symbols_declared(&module, "AOT object sum_pair_record");

    let object_bytes = lower_program(&input).expect("AOT object lowering succeeds");
    assert!(!object_bytes.is_empty());
}

#[test]
fn escaping_mutable_and_branching_controls_keep_record_runtime_calls() {
    let f = TestFixture::new();

    // 1. Escaping return: make_pair(a, b) -> Pair
    let make_pair = MirFunction {
        id: MirFunctionId(0),
        name: Some(f.field_a),
        source: None,
        params: vec![f.int_param(0, f.field_a), f.int_param(1, f.field_b)],
        locals: vec![
            f.local(0, f.int_ty, false),
            f.local(1, f.int_ty, false),
            f.local(2, f.pair_ty, false),
        ],
        temps: vec![f.temp(0, f.pair_ty)],
        return_ty: f.pair_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                f.pair_construct(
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
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(2),
                )))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        span: Span::default(),
    };

    // 2. Escaping slot: slot.current <- p
    let mut escape_slot = f.sum_pair_record_fn(MirFunctionId(0));
    escape_slot.params.push(MirParam {
        local: MirLocalId(3),
        name: None,
        ty: f.slot_ty,
        mode: MirParamMode::MutRef,
        span: Span::default(),
    });
    escape_slot.locals.push(f.local(3, f.slot_ty, true));
    escape_slot.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            f.pair_field_place(MirPlaceBase::Local(MirLocalId(3)), f.field_current),
            f.pair_ty,
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ),
    );

    // 3. Mutable field write: p.a <- 99
    let mut mutable_pair = f.sum_pair_record_fn(MirFunctionId(0));
    mutable_pair.locals[2].mutable = true;
    mutable_pair.blocks[0].statements.insert(
        2,
        f.assign_operand(
            10,
            f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
            f.int_ty,
            MirOperand::Constant(MirConstant::Int(99)),
        ),
    );

    // 4. Branching CFG reading p.a / p.b across blocks
    let branching = MirFunction {
        id: MirFunctionId(0),
        name: Some(f.field_a),
        source: None,
        params: vec![
            f.int_param(0, f.field_a),
            f.int_param(1, f.field_b),
            MirParam {
                local: MirLocalId(3),
                name: None,
                ty: f.bool_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![
            f.local(0, f.int_ty, false),
            f.local(1, f.int_ty, false),
            f.local(2, f.pair_ty, false),
            f.local(3, f.bool_ty, false),
        ],
        temps: vec![f.temp(0, f.pair_ty)],
        return_ty: f.int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    f.pair_construct(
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
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(
                        f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
                    ))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(
                        f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_b),
                    ))),
                    span: Span::default(),
                },
                span: Span::default(),
            },
        ],
        span: Span::default(),
    };

    for (label, func) in [
        ("escape_return", make_pair),
        ("escape_slot", escape_slot),
        ("mutable_pair", mutable_pair),
        ("branching", branching),
    ] {
        let program = MirProgram {
            functions: vec![func],
        };
        let mut module = new_object_module();
        let input = ProgramInput {
            structs: &f.structs,
            program: &program,
            types: &f.types,
            interner: &f.interner,
            entry: None,
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let mut state = crate::lower::build_module_state(
            &mut module,
            &input,
            crate::lower::EntryMode::InProcess,
        );
        state.function_id(MirFunctionId(0)).expect("declare");
        crate::lower::drain_pending_lowering(&mut state).expect("lower control");
        assert_has_record_symbols_declared(&module, label);
    }
}

#[test]
fn reversed_field_order_evaluates_in_schema_order_and_snapshots() {
    let mut f = TestFixture::new();
    let map_ty = MirType::semantic(
        f.types
            .intern(Type::Map(f.int_ty.semantic_id(), f.int_ty.semantic_id())),
    );
    let xs_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(10),
        ))],
    };
    let ys_place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(20),
        ))],
    };
    // Source names reversed relative to StructMeta::order ([a, b]):
    //   Pair { b: ys[20], a: xs[10] }
    // Then overwrite l0 (xs) before reading `p.b` FIRST and `p.a` SECOND.
    let helper = MirFunction {
        id: MirFunctionId(1),
        name: Some(f.field_a),
        source: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(f.field_a),
                ty: map_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(f.field_b),
                ty: map_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![
            f.local(0, map_ty, true),
            f.local(1, map_ty, false),
            f.local(2, f.pair_ty, false),
        ],
        temps: vec![f.temp(0, f.pair_ty), f.temp(1, f.int_ty)],
        return_ty: f.int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Struct(f.pair_def),
                            ty: f.pair_ty,
                            fields: MirAggregateFields::Named(vec![
                                MirNamedOperand {
                                    name: f.field_b,
                                    value: MirOperand::Place(ys_place),
                                },
                                MirNamedOperand {
                                    name: f.field_a,
                                    value: MirOperand::Place(xs_place),
                                },
                            ]),
                        },
                    },
                    span: Span::default(),
                },
                f.assign_operand(
                    0,
                    MirPlace::local(MirLocalId(2)),
                    f.pair_ty,
                    MirOperand::Temp(MirTempId(0)),
                ),
                // Overwrite source local `l0` AFTER construction to prove snapshot semantics.
                f.assign_operand(
                    1,
                    MirPlace::local(MirLocalId(0)),
                    map_ty,
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ),
                // Read `p.b` FIRST and `p.a` SECOND.
                f.assign_binary(
                    2,
                    MirPlace::temp(MirTempId(1)),
                    f.int_ty,
                    MirBinOp::Sub,
                    MirOperand::Place(
                        f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_b),
                    ),
                    MirOperand::Place(
                        f.pair_field_place(MirPlaceBase::Local(MirLocalId(2)), f.field_a),
                    ),
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        span: Span::default(),
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        name: None,
        source: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![f.temp(0, map_ty), f.temp(1, map_ty), f.temp(2, f.int_ty)],
        return_ty: f.int_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Map,
                            ty: map_ty,
                            fields: MirAggregateFields::Keyed(Vec::new()),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::temp(MirTempId(1)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Map,
                            ty: map_ty,
                            fields: MirAggregateFields::Keyed(Vec::new()),
                        },
                    },
                    span: Span::default(),
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::temp(MirTempId(2))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![
                            MirOperand::Temp(MirTempId(0)),
                            MirOperand::Temp(MirTempId(1)),
                        ],
                    },
                    span: Span::default(),
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![entry, helper],
    };
    let input = ProgramInput {
        structs: &f.structs,
        program: &program,
        types: &f.types,
        interner: &f.interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    // Omit all `__faber_clif_v1_record_*` stubs so any emitted record call fails finalization.
    let stubs = [
        (
            abi::SET_DISPLAY_TOKENS.name,
            display_tokens_stub as *const u8,
        ),
        (abi::CALL_ENTER.name, call_boundary_stub as *const u8),
        (abi::CALL_LEAVE.name, call_boundary_stub as *const u8),
        (abi::TRAP.name, trap_flag_stub as *const u8),
        (abi::TRAP_FAULT.name, trap_fault_stub as *const u8),
        (abi::MAP_NEW.name, map_new_seq_stub as *const u8),
        (abi::MAP_GET.name, map_get_log_stub as *const u8),
    ];
    let jit =
        lower_program_jit_value(&input, &stubs).expect("reversed pair lowers without record calls");
    let mut probe = ProbeState::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` and `cell` live for the duration of the call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    // Schema order is [a, b], so `a` (key 10) MUST be evaluated before `b` (key 20)
    // even though the construct wrote `{ b, a }` and the sum read `p.b - p.a`.
    assert_eq!(probe.map_get_keys, vec![10, 20]);
    // Snapshotted values: p.a = 100 + 10 = 110, p.b = 500 + 20 = 520, p.b - p.a = 410.
    // If `l0` had been lazily re-read after `l0 <- l1`, `p.a` would be 500 + 10 = 510 (diff 10).
    assert_eq!(cell[1], 410);
}

#[test]
fn overflow_cold_replay_traps_without_record_calls() {
    let f = TestFixture::new();
    let program = MirProgram {
        functions: vec![
            f.call_entry(MirFunctionId(1), i64::MAX, 1),
            f.sum_pair_record_fn(MirFunctionId(1)),
        ],
    };
    let input = ProgramInput {
        structs: &f.structs,
        program: &program,
        types: &f.types,
        interner: &f.interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let jit = lower_program_jit_value(&input, &wide_replay_stubs())
        .expect("overflowing sum_pair_record lowers without record calls");
    let mut probe = ProbeState::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` and `cell` live for the duration of the call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert!(
        probe.trap_called,
        "overflow must replay into trap_store_wide"
    );
}
