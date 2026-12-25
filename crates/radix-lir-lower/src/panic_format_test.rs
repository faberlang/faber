//! Tests for outlined physical `Enum`/`Union` panic-formatting helpers and the
//! shared `IoFault` payload-formatting tail.

use crate::{LowerConfig, lower_program, lower_program_with_config};
use radix_abi::{
    SYMBOL_TEXT_CONCAT, SYMBOL_TEXT_DEBUG, SYMBOL_TRAP, TRAP_KIND_ABORT, TRAP_KIND_PROGRAM_LOGIC,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{Import, Op, Program, Term, TrapKind, validate};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBlock, MirBlockId, MirConstant,
    MirFunction, MirFunctionId, MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirNamedOperand,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirSwitchCase, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, ValidatedMir,
};
use radix_types::{Primitive, Type, TypeTable};

#[derive(Default)]
struct PanicHost {
    traps: Vec<(String, i32)>,
}

impl PanicHost {
    fn read_text(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("text len");
        let len = usize::try_from(u64::from_le_bytes(len_bytes.try_into().expect("8 bytes")))
            .expect("len");
        let bytes = mem.read(ptr + 8, len).expect("text bytes");
        String::from_utf8(bytes.to_vec()).expect("utf8 text")
    }

    fn alloc_text(mem: &mut OracleMemory, s: &str) -> u64 {
        let bytes = s.as_bytes();
        let ptr = mem.alloc_bytes(8 + bytes.len(), 8);
        mem.write(ptr, &(bytes.len() as u64).to_le_bytes())
            .expect("write len");
        mem.write(ptr + 8, bytes).expect("write bytes");
        ptr
    }
}

impl RuntimeHost for PanicHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        let offset = usize::from(args.len() > 2 && import.name == SYMBOL_TRAP)
            + usize::from(args.len() > 1 && import.name == SYMBOL_TEXT_DEBUG)
            + usize::from(args.len() > 2 && import.name == SYMBOL_TEXT_CONCAT);
        let ptr_arg = |i: usize| match args[offset + i] {
            Scalar::Ptr(p) => p,
            other => panic!("expected Ptr at arg {i} for {}, got {other:?}", import.name),
        };
        let i32_arg = |i: usize| match args[offset + i] {
            Scalar::I32(v) => v,
            other => panic!("expected I32 at arg {i} for {}, got {other:?}", import.name),
        };
        match import.name.as_str() {
            SYMBOL_TEXT_DEBUG => {
                let s = Self::read_text(mem, ptr_arg(0));
                let out = format!("{s:?}");
                Ok(Some(Scalar::Ptr(Self::alloc_text(mem, &out))))
            }
            SYMBOL_TEXT_CONCAT => {
                let a = Self::read_text(mem, ptr_arg(0));
                let b = Self::read_text(mem, ptr_arg(1));
                let mut out = a;
                out.push_str(&b);
                Ok(Some(Scalar::Ptr(Self::alloc_text(mem, &out))))
            }
            SYMBOL_TRAP => {
                let msg = Self::read_text(mem, ptr_arg(0));
                self.traps.push((msg, i32_arg(1)));
                Ok(None)
            }
            other => panic!("unexpected import {other}"),
        }
    }
}

fn span() -> Span {
    Span::default()
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: true,
        span: span(),
    }
}

fn panic_stmt(local_id: u32, never_ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Panic,
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(local_id)))],
                return_ty: never_ty,
            },
        },
        span: span(),
    }
}

fn count_import_calls(program: &Program, func: &radix_lir::Function, name: &str) -> usize {
    let Some(import_idx) = program.imports.iter().position(|imp| imp.name == name) else {
        return 0;
    };
    let import_id = radix_lir::ImportId(u32::try_from(import_idx).expect("import id"));
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|inst| matches!(inst.op, Op::CallImport { import, .. } if import == import_id))
        .count()
}

fn count_direct_calls(func: &radix_lir::Function, target: radix_lir::FuncId) -> usize {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|inst| matches!(inst.op, Op::Call { func: f, .. } if f == target))
        .count()
}

fn build_full_io_fault_fixture(variant_to_panic: &[usize]) -> Program {
    const VARIANTS: &[&str] = &[
        "NotFound",
        "Permission",
        "NotADirectory",
        "IsADirectory",
        "InvalidArgument",
        "AlreadyExists",
        "TimedOut",
        "ConnectionRefused",
        "ConnectionReset",
        "AddrInUse",
        "Io",
        "Closed",
        "Unset",
        "Unavailable",
        "Cancelled",
    ];
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let path_sym = interner.intern("path");
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let enum_def = DefId(500);
    let enum_ty = MirType::semantic(types.intern(Type::Enum(enum_def)));

    let mut ctx = MirValidationContext::new(&types);
    let mut variant_defs = Vec::with_capacity(VARIANTS.len());
    ctx.display_names.insert(enum_def, "IoFault".into());
    for (idx, vname) in VARIANTS.iter().enumerate() {
        let vdef = DefId(501 + u32::try_from(idx).expect("idx"));
        variant_defs.push(vdef);
        ctx.variant_parents.insert(vdef, enum_def);
        ctx.variant_positions.insert(vdef, idx);
        ctx.variant_fields.insert(vdef, Default::default());
        ctx.variant_fields
            .get_mut(&vdef)
            .expect("variant fields")
            .insert(path_sym, str_ty);
        ctx.variant_field_order.insert(vdef, vec![path_sym]);
        ctx.display_names.insert(vdef, format!("IoFault.{vname}"));
    }
    ctx.enum_variants.insert(enum_def, variant_defs.clone());

    let p_sel = MirParam {
        local: MirLocalId(0),
        name: None,
        ty: bool_ty,
        mode: MirParamMode::Owned,
        span: span(),
    };
    let mut blocks = Vec::new();
    let mut locals = vec![local(0, bool_ty)];
    for (site, &vidx) in variant_to_panic.iter().enumerate() {
        let err_local = u32::try_from(site + 1).expect("local id");
        locals.push(local(err_local, enum_ty));
        let path_val = interner.intern(&format!("/tmp/path-{site}"));
        let bb = u32::try_from(blocks.len()).expect("bb");
        let stmts = vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(err_local)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::EnumVariant(variant_defs[vidx]),
                        ty: enum_ty,
                        fields: MirAggregateFields::Named(vec![MirNamedOperand {
                            name: path_sym,
                            value: MirOperand::Constant(MirConstant::String(path_val)),
                        }]),
                    },
                },
                span: span(),
            },
            panic_stmt(err_local, never_ty),
        ];
        blocks.push(MirBlock {
            id: MirBlockId(bb),
            statements: stmts,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Unreachable,
                span: span(),
            },
            span: span(),
        });
    }
    if variant_to_panic.len() >= 2 {
        let mut new_blocks = vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    then_block: MirBlockId(1),
                    else_block: MirBlockId(2),
                },
                span: span(),
            },
            span: span(),
        }];
        for (i, mut b) in blocks.into_iter().enumerate() {
            b.id = MirBlockId(u32::try_from(i + 1).expect("bb id"));
            new_blocks.push(b);
        }
        blocks = new_blocks;
    }

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![p_sel],
        locals,
        temps: vec![],
        blocks,
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mir = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(mir, ctx).expect("valid IoFault MIR");
    let lir =
        lower_program_with_config(&validated, LowerConfig::canonical()).expect("lower IoFault MIR");
    validate(&lir).expect("valid IoFault LIR");
    lir
}

#[test]
fn io_fault_multiple_sites_share_one_helper_and_one_text_debug_tail() {
    let lir = build_full_io_fault_fixture(&[0, 10]);

    let helpers: Vec<_> = lir
        .functions
        .iter()
        .filter(|f| f.name.starts_with("__faber_panic_format_"))
        .collect();
    assert_eq!(helpers.len(), 1, "expected exactly one panic format helper");
    let helper = helpers[0];
    let caller = &lir.functions[0];

    assert_eq!(
        count_direct_calls(caller, helper.id),
        2,
        "each panic site must emit one Op::Call to the shared helper"
    );
    assert_eq!(
        count_import_calls(&lir, caller, SYMBOL_TEXT_DEBUG),
        0,
        "caller must not inline text_debug calls"
    );
    assert_eq!(
        count_import_calls(&lir, caller, SYMBOL_TEXT_CONCAT),
        0,
        "caller must not inline text_concat calls"
    );
    assert!(
        helper
            .blocks
            .iter()
            .any(|b| matches!(b.term, Term::Switch { .. })),
        "IoFault panic helper must dispatch via Term::Switch"
    );
    assert_eq!(
        count_import_calls(&lir, helper, SYMBOL_TEXT_DEBUG),
        1,
        "IoFault helper must call text_debug once in the shared tail"
    );
    assert_eq!(
        count_import_calls(&lir, helper, SYMBOL_TEXT_CONCAT),
        2,
        "IoFault helper must call text_concat twice in the shared tail"
    );

    let checked = validate(&lir).expect("validated LIR");
    let mut host_true = PanicHost::default();
    let out_true = run(
        &checked,
        lir.functions[0].id,
        &[Scalar::Ptr(0), Scalar::I8(1)],
        &mut host_true,
    )
    .expect("oracle run NotFound");
    assert!(matches!(out_true, Outcome::Trapped { .. }));
    assert_eq!(
        host_true.traps,
        vec![(
            "ERR001 IoFault.NotFound { path = \"/tmp/path-0\" }".to_owned(),
            TRAP_KIND_ABORT
        )]
    );

    let mut host_false = PanicHost::default();
    let out_false = run(
        &checked,
        lir.functions[0].id,
        &[Scalar::Ptr(0), Scalar::I8(0)],
        &mut host_false,
    )
    .expect("oracle run Io");
    assert!(matches!(out_false, Outcome::Trapped { .. }));
    assert_eq!(
        host_false.traps,
        vec![(
            "ERR011 IoFault.Io { path = \"/tmp/path-1\" }".to_owned(),
            TRAP_KIND_ABORT
        )]
    );
}

#[test]
fn io_fault_mixed_variants_and_distinct_enums_stay_exact() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let path_sym = interner.intern("path");
    let code_sym = interner.intern("code");
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));

    // Enum A: IoFault with unit variant, single text-field variant, and multi-field variant.
    let io_def = DefId(600);
    let v_unit = DefId(601);
    let v_path = DefId(602);
    let v_multi = DefId(603);
    let io_ty = MirType::semantic(types.intern(Type::Enum(io_def)));

    // Enum B: distinct plain enum (must get its own helper, never collide with Enum A).
    let plain_def = DefId(700);
    let p_a = DefId(701);
    let p_b = DefId(702);
    let plain_ty = MirType::semantic(types.intern(Type::Enum(plain_def)));

    let mut ctx = MirValidationContext::new(&types);
    ctx.enum_variants
        .insert(io_def, vec![v_unit, v_path, v_multi]);
    ctx.variant_parents.insert(v_unit, io_def);
    ctx.variant_parents.insert(v_path, io_def);
    ctx.variant_parents.insert(v_multi, io_def);
    ctx.variant_positions.insert(v_unit, 0);
    ctx.variant_positions.insert(v_path, 1);
    ctx.variant_positions.insert(v_multi, 2);
    ctx.variant_fields.insert(v_unit, Default::default());
    ctx.variant_field_order.insert(v_unit, vec![]);
    ctx.variant_fields.insert(v_path, Default::default());
    ctx.variant_fields
        .get_mut(&v_path)
        .expect("v_path")
        .insert(path_sym, str_ty);
    ctx.variant_field_order.insert(v_path, vec![path_sym]);
    ctx.variant_fields.insert(v_multi, Default::default());
    ctx.variant_fields
        .get_mut(&v_multi)
        .expect("v_multi")
        .insert(path_sym, str_ty);
    ctx.variant_fields
        .get_mut(&v_multi)
        .expect("v_multi")
        .insert(code_sym, i64_ty);
    ctx.variant_field_order
        .insert(v_multi, vec![path_sym, code_sym]);
    ctx.display_names.insert(io_def, "IoFault".into());
    ctx.display_names.insert(v_unit, "IoFault.Closed".into());
    ctx.display_names.insert(v_path, "IoFault.Cancelled".into());
    ctx.display_names.insert(v_multi, "IoFault.Io".into());

    ctx.enum_variants.insert(plain_def, vec![p_a, p_b]);
    ctx.variant_parents.insert(p_a, plain_def);
    ctx.variant_parents.insert(p_b, plain_def);
    ctx.variant_positions.insert(p_a, 0);
    ctx.variant_positions.insert(p_b, 1);
    ctx.variant_fields.insert(p_a, Default::default());
    ctx.variant_field_order.insert(p_a, vec![]);
    ctx.variant_fields.insert(p_b, Default::default());
    ctx.variant_field_order.insert(p_b, vec![]);
    ctx.display_names.insert(plain_def, "Color".into());
    ctx.display_names.insert(p_a, "Color.Red".into());
    ctx.display_names.insert(p_b, "Color.Blue".into());

    let p_str = interner.intern("stop");
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: i64_ty,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: vec![
            local(0, i64_ty),
            local(1, io_ty),
            local(2, io_ty),
            local(3, plain_ty),
            local(4, plain_ty),
        ],
        temps: vec![],
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Switch {
                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        cases: vec![
                            MirSwitchCase {
                                value: MirConstant::Int(0),
                                target: MirBlockId(1),
                            },
                            MirSwitchCase {
                                value: MirConstant::Int(1),
                                target: MirBlockId(2),
                            },
                            MirSwitchCase {
                                value: MirConstant::Int(2),
                                target: MirBlockId(3),
                            },
                        ],
                        default: MirBlockId(4),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(v_unit),
                                ty: io_ty,
                                fields: MirAggregateFields::Named(vec![]),
                            },
                        },
                        span: span(),
                    },
                    panic_stmt(1, never_ty),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(2)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(v_path),
                                ty: io_ty,
                                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                                    name: path_sym,
                                    value: MirOperand::Constant(MirConstant::String(p_str)),
                                }]),
                            },
                        },
                        span: span(),
                    },
                    panic_stmt(2, never_ty),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(3)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(p_a),
                                ty: plain_ty,
                                fields: MirAggregateFields::Named(vec![]),
                            },
                        },
                        span: span(),
                    },
                    panic_stmt(3, never_ty),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(4)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::EnumVariant(p_b),
                                ty: plain_ty,
                                fields: MirAggregateFields::Named(vec![]),
                            },
                        },
                        span: span(),
                    },
                    panic_stmt(4, never_ty),
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Unreachable,
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };
    let mir = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    ctx.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(mir, ctx).expect("valid mixed MIR");
    // Exercise the default arena-threaded `(arena, ptr) -> ptr` helper signature.
    let lir = lower_program(&validated).expect("lower mixed MIR");
    let checked = validate(&lir).expect("valid mixed LIR");

    let helpers: Vec<_> = lir
        .functions
        .iter()
        .filter(|f| f.name.starts_with("__faber_panic_format_"))
        .collect();
    assert_eq!(
        helpers.len(),
        2,
        "distinct enums must emit separate cached helpers"
    );
    let caller = &lir.functions[0];
    assert_eq!(count_direct_calls(caller, helpers[0].id), 2);
    assert_eq!(count_direct_calls(caller, helpers[1].id), 2);

    for (tag, expected_msg, expected_kind) in [
        (0i64, "ERR012 IoFault.Closed", TRAP_KIND_ABORT),
        (
            1i64,
            "ERR015 IoFault.Cancelled { path = \"stop\" }",
            TRAP_KIND_ABORT,
        ),
        (2i64, "Color.Red", TRAP_KIND_PROGRAM_LOGIC),
        (3i64, "Color.Blue", TRAP_KIND_PROGRAM_LOGIC),
    ] {
        let mut host = PanicHost::default();
        let out = run(
            &checked,
            lir.functions[0].id,
            &[Scalar::Ptr(0), Scalar::I64(tag)],
            &mut host,
        )
        .expect("oracle run");
        assert!(matches!(out, Outcome::Trapped { .. }));
        assert_eq!(host.traps, vec![(expected_msg.to_owned(), expected_kind)]);
    }
}
