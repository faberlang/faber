//! Lowering, module declaration, emitted CLIF IR, and execution tests for #3172
//! (scalar replacement of nonescaping `MirAggregateKind::Point` values).

use std::ffi::c_void;

use cranelift_module::Module;
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirConstant, MirFunction, MirFunctionId, MirLocal, MirLocalId, MirOperand,
    MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatement, MirStatementKind, MirTemp,
    MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{
    IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateExpr, SpaceRef, Type, TypeTable,
};

use crate::StructMeta;
use crate::abi;
use crate::lower::{
    EntryMode, ProgramInput, build_module_state, drain_pending_lowering, lower_program,
    lower_program_jit_value, lower_test::with_captured_ir,
};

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

unsafe extern "C" fn trap_stub(_arena: *mut c_void, _ptr: *const u8, _len: i64) {
    panic!("unexpected runtime trap");
}

unsafe extern "C" fn trap_fault_stub(_arena: *mut c_void, _code: i32, _ptr: *const u8, _len: i64) {
    panic!("unexpected runtime fault");
}

fn no_list_stubs() -> [(&'static str, *const u8); 6] {
    [
        (
            abi::SET_DISPLAY_TOKENS.name,
            display_tokens_stub as *const u8,
        ),
        (abi::CALL_ENTER.name, call_boundary_stub as *const u8),
        (abi::CALL_LEAVE.name, call_boundary_stub as *const u8),
        (abi::TRAP.name, trap_stub as *const u8),
        (abi::TRAP_TEXT.name, trap_stub as *const u8),
        (abi::TRAP_FAULT.name, trap_fault_stub as *const u8),
    ]
}

fn test_module() -> cranelift_object::ObjectModule {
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

fn declared_functions(module: &cranelift_object::ObjectModule) -> Vec<String> {
    module
        .declarations()
        .get_functions()
        .map(|(id, decl)| decl.linkage_name(id).into_owned())
        .collect()
}

struct Fixture {
    types: TypeTable,
    interner: Interner,
    structs: StructMeta,
    int_ty: MirType,
    bool_ty: MirType,
    point_ty: MirType,
    axis_x: Symbol,
    axis_y: Symbol,
}

impl Fixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let int_ty_id = types.intern(Type::Primitive(Primitive::Int));
        let int_ty = MirType::semantic(int_ty_id);
        let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));
        let axis_x = interner.intern("x");
        let axis_y = interner.intern("y");
        let extent = types.intern_index(IndexExpr::Literal(3));
        let space_def = DefId(6000);
        types.register_space_domain(
            space_def,
            SpaceDomainSpec {
                space_def_id: space_def,
                type_param_names: Vec::new(),
                axes: vec![
                    SpaceAxisSpec {
                        def_id: DefId(6001),
                        origin: None,
                        name: axis_x,
                        order: 0,
                        ty: int_ty_id,
                        domain: SpaceAxisDomain::IntRange {
                            start: SpaceAxisValue::Int(0),
                            end: SpaceAxisValue::Int(3),
                            inclusive: false,
                            step: 1,
                        },
                        extent,
                        requires_runtime_uniqueness_check: false,
                    },
                    SpaceAxisSpec {
                        def_id: DefId(6002),
                        origin: None,
                        name: axis_y,
                        order: 1,
                        ty: int_ty_id,
                        domain: SpaceAxisDomain::IntRange {
                            start: SpaceAxisValue::Int(0),
                            end: SpaceAxisValue::Int(3),
                            inclusive: false,
                            step: 1,
                        },
                        extent,
                        requires_runtime_uniqueness_check: false,
                    },
                ],
                methods: Vec::new(),
                predicate: SpacePredicateExpr::bool(true),
            },
        );
        let point_ty = MirType::semantic(types.intern(Type::Point(SpaceRef::Named(space_def))));
        Self {
            types,
            interner,
            structs: StructMeta::default(),
            int_ty,
            bool_ty,
            point_ty,
            axis_x,
            axis_y,
        }
    }

    fn local(&self, id: u32, ty: MirType) -> MirLocal {
        MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: true,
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

    fn field(&self, local: u32, name: Symbol) -> MirOperand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(local)),
            projections: vec![MirProjection::Field(name)],
        })
    }

    fn assign_op(&self, val_id: u32, place: MirPlace, ty: MirType, op: MirOperand) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(val_id),
                    kind: MirValueKind::Operand(op),
                    ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }
    }

    fn assign_add(
        &self,
        val_id: u32,
        place: MirPlace,
        lhs: MirOperand,
        rhs: MirOperand,
    ) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place,
                value: MirValue {
                    id: MirValueId(val_id),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs,
                        rhs,
                    },
                    ty: self.int_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }
    }

    fn loop_program(&self, mutate_axis_after_construct: bool) -> MirProgram {
        let mut decode_stmts = vec![
            self.assign_op(
                3,
                MirPlace::local(MirLocalId(2)),
                self.int_ty,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
            ),
            self.assign_op(
                4,
                MirPlace::local(MirLocalId(3)),
                self.int_ty,
                MirOperand::Constant(MirConstant::Int(10)),
            ),
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::temp(MirTempId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Point,
                        ty: self.point_ty,
                        fields: MirAggregateFields::Ordered(vec![
                            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(2),
                            ))),
                            MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(3),
                            ))),
                        ]),
                    },
                },
                span: Span::default(),
            },
        ];
        if mutate_axis_after_construct {
            // Mutate source axis local `x` after construct and before move/read:
            // snapshot semantics must preserve the value captured at construct time.
            decode_stmts.push(self.assign_op(
                99,
                MirPlace::local(MirLocalId(2)),
                self.int_ty,
                MirOperand::Constant(MirConstant::Int(1000)),
            ));
        }
        decode_stmts.push(self.assign_op(
            5,
            MirPlace::local(MirLocalId(4)),
            self.point_ty,
            MirOperand::Temp(MirTempId(0)),
        ));

        let func = MirFunction {
            id: MirFunctionId(0),
            name: None,
            source: None,
            params: Vec::new(),
            locals: vec![
                self.local(0, self.int_ty),
                self.local(1, self.int_ty),
                self.local(2, self.int_ty),
                self.local(3, self.int_ty),
                self.local(4, self.point_ty),
            ],
            temps: vec![
                self.temp(0, self.point_ty),
                self.temp(1, self.bool_ty),
                self.temp(2, self.int_ty),
            ],
            return_ty: self.int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        self.assign_op(
                            0,
                            MirPlace::local(MirLocalId(0)),
                            self.int_ty,
                            MirOperand::Constant(MirConstant::Int(0)),
                        ),
                        self.assign_op(
                            1,
                            MirPlace::local(MirLocalId(1)),
                            self.int_ty,
                            MirOperand::Constant(MirConstant::Int(0)),
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Lt,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Constant(MirConstant::Int(4)),
                                },
                                ty: self.bool_ty,
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Temp(MirTempId(1)),
                            then_block: MirBlockId(2),
                            else_block: MirBlockId(5),
                        },
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: decode_stmts,
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(3)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(3),
                    statements: vec![
                        self.assign_add(
                            6,
                            MirPlace::temp(MirTempId(2)),
                            self.field(4, self.axis_x),
                            self.field(4, self.axis_y),
                        ),
                        self.assign_add(
                            7,
                            MirPlace::local(MirLocalId(1)),
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Temp(MirTempId(2)),
                        ),
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(4)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(4),
                    statements: vec![self.assign_add(
                        8,
                        MirPlace::local(MirLocalId(0)),
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(1)),
                    )],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(5),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            span: Span::default(),
        };

        MirProgram {
            functions: vec![func],
        }
    }

    fn program_input<'a>(&'a self, program: &'a MirProgram) -> ProgramInput<'a> {
        ProgramInput {
            structs: &self.structs,
            program,
            types: &self.types,
            interner: &self.interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        }
    }

    fn return_whole_point_program(&self) -> MirProgram {
        let func = MirFunction {
            id: MirFunctionId(0),
            name: None,
            source: None,
            params: Vec::new(),
            locals: vec![self.local(0, self.point_ty)],
            temps: vec![self.temp(0, self.point_ty)],
            return_ty: self.point_ty,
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
                                kind: MirAggregateKind::Point,
                                ty: self.point_ty,
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(1),
                                    )),
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(2),
                                    )),
                                ]),
                            },
                        },
                        span: Span::default(),
                    },
                    self.assign_op(
                        1,
                        MirPlace::local(MirLocalId(0)),
                        self.point_ty,
                        MirOperand::Temp(MirTempId(0)),
                    ),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            span: Span::default(),
        };
        MirProgram {
            functions: vec![func],
        }
    }
}

#[test]
fn point_scalar_loop_eliminates_list_new_and_sums_axes() {
    let f = Fixture::new();
    let program = f.loop_program(false);
    let input = f.program_input(&program);

    let mut module = test_module();
    let ((), aot_ir) = with_captured_ir(|| {
        let mut state = build_module_state(&mut module, &input, EntryMode::InProcess);
        state.function_id(MirFunctionId(0)).expect("declare");
        drain_pending_lowering(&mut state).expect("lower loop");
    });
    let declared = declared_functions(&module);
    assert!(
        !declared.iter().any(|name| name == abi::LIST_NEW.name),
        "expected no {} declaration for eligible point loop, got: {declared:?}",
        abi::LIST_NEW.name
    );
    assert!(
        !declared.iter().any(|name| name == abi::LIST_PUSH.name),
        "expected no {} declaration for eligible point loop, got: {declared:?}",
        abi::LIST_PUSH.name
    );
    let ir_text = aot_ir.join("\n");
    assert!(
        !ir_text.contains(abi::LIST_NEW.name) && !ir_text.contains(abi::LIST_PUSH.name),
        "expected emitted CLIF IR to contain no LIST_NEW/LIST_PUSH:\n{ir_text}"
    );
    let object_bytes = lower_program(&input).expect("AOT object lowering succeeds");
    assert!(!object_bytes.is_empty());

    // Omitting LIST_NEW / LIST_PUSH stubs ensures finalization itself rejects any list call.
    let jit = lower_program_jit_value(&input, &no_list_stubs()).expect("jit execute loop");
    let mut cell = [0_i64; 2];
    let mut arena = 0_u64;
    // SAFETY: `arena` and `cell` live for the duration of the call.
    let status = unsafe { (jit.value_entry())((&raw mut arena).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], abi::TAG_INT);
    // Iterations i=0..4: (0+10) + (1+10) + (2+10) + (3+10) = 46.
    assert_eq!(cell[1], 46);
}

#[test]
fn point_scalar_snapshots_axes_at_construct_time() {
    let f = Fixture::new();
    let program = f.loop_program(true);
    let input = f.program_input(&program);
    let jit = lower_program_jit_value(&input, &no_list_stubs()).expect("jit execute snapshot loop");
    let mut cell = [0_i64; 2];
    let mut arena = 0_u64;
    // SAFETY: `arena` and `cell` live for the duration of the call.
    let status = unsafe { (jit.value_entry())((&raw mut arena).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], abi::TAG_INT);
    // Even though source axis local `x` is overwritten with 1000 after construct,
    // reads must observe the values snapshotted at construct time (total 46).
    assert_eq!(cell[1], 46);
}

#[test]
fn whole_point_return_keeps_list_new() {
    let f = Fixture::new();
    let program = f.return_whole_point_program();
    let input = f.program_input(&program);
    let mut module = test_module();
    let mut state = build_module_state(&mut module, &input, EntryMode::InProcess);
    state.function_id(MirFunctionId(0)).expect("declare");
    drain_pending_lowering(&mut state).expect("lower whole point return");
    let declared = declared_functions(&module);
    assert!(
        declared.iter().any(|name| name == abi::LIST_NEW.name),
        "expected {} declaration for escaping whole-point return, got: {declared:?}",
        abi::LIST_NEW.name
    );
}
