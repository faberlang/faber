//! Tests for `CordCursor`, elementwise array lifts (`ArrayAdd..ArrayNot`),
//! `BoundedArray` ops (`Append`, `Contains`, `Sort`, `DropFirst`), scalar `Compare`,
//! IEEE 754-2019 float `Minimum`/`Maximum`, `lower_word_bit` bit-pattern narrowing,
//! and bounded string/ascii/ranged-list conversions.

use crate::{LowerConfig, lower_program_with_config};
use radix_lexer::{Interner, Span};
use radix_lir::{CmpOp, ConvertOp, Op, Program, Term, TrapKind, validate};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, ValidatedMir,
};
use radix_types::{
    IndexExpr, MirCollectionOp, NumericWidth, Primitive, Type, TypeTable, WordBitOp,
};

fn make_lir(types: TypeTable, func: MirFunction) -> Program {
    let program = MirProgram {
        functions: vec![func],
        ..MirProgram::default()
    };
    let interner = Interner::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated =
        ValidatedMir::new(program, ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let lir = lower_program_with_config(&validated, LowerConfig::canonical())
        .unwrap_or_else(|e| panic!("LIR lowering failed: {e}"));
    validate(&lir).unwrap_or_else(|errs| panic!("LIR validation errors: {errs:?}"));
    lir
}

fn stmt(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn local(id: u32, ty: MirType, mutable: bool) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: Span::default(),
    }
}

fn collection_call(
    dst: Option<u32>,
    op: MirCollectionOp,
    args: Vec<MirOperand>,
    return_ty: MirType,
) -> MirStatement {
    stmt(MirStatementKind::RuntimeCall {
        destination: dst.map(|id| MirPlace::local(MirLocalId(id))),
        call: MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(op),
            args,
            return_ty,
        },
    })
}

fn make_fn(
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    ret_ty: MirType,
    stmts: Vec<MirStatement>,
    ret_op: Option<MirOperand>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals,
        temps: vec![],
        return_ty: ret_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: stmts,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(ret_op),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        is_async: false,
        is_arena: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn import_names(lir: &Program) -> Vec<&str> {
    lir.imports.iter().map(|i| i.name.as_str()).collect()
}

fn has_import(lir: &Program, name: &str) -> bool {
    lir.imports.iter().any(|i| i.name == name)
}

fn has_data_str(lir: &Program, needle: &str) -> bool {
    lir.data
        .iter()
        .any(|d| String::from_utf8_lossy(&d.bytes).contains(needle))
}

fn all_insts(lir: &Program) -> impl Iterator<Item = &radix_lir::Inst> {
    lir.functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.insts)
}

fn all_terms(lir: &Program) -> impl Iterator<Item = &Term> {
    lir.functions
        .iter()
        .flat_map(|f| &f.blocks)
        .map(|b| &b.term)
}

#[test]
fn cord_cursor_lowers_text_and_ascii_via_text_chars() {
    for is_ascii in [false, true] {
        let mut types = TypeTable::new();
        let recv_ty = MirType::semantic(types.intern(Type::Primitive(if is_ascii {
            Primitive::Ascii
        } else {
            Primitive::String
        })));
        let one = types.intern_index(IndexExpr::Literal(1));
        let ch_ty = if is_ascii {
            types.intern(Type::BoundedAscii { capacity: one })
        } else {
            types.intern(Type::BoundedString { capacity: one })
        };
        let arr_ty = MirType::semantic(types.intern(Type::Cursor(ch_ty)));
        let f = make_fn(
            vec![param(0, recv_ty)],
            vec![local(0, recv_ty, false), local(1, arr_ty, false)],
            arr_ty,
            vec![collection_call(
                Some(1),
                MirCollectionOp::CordCursor,
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                arr_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        );
        let lir = make_lir(types, f);
        assert!(has_import(&lir, "__faber_rt_v1_text_chars"));
        assert_eq!(
            has_import(&lir, "__faber_rt_v1_text_from_ascii"),
            is_ascii,
            "ascii={is_ascii}: {:?}",
            import_names(&lir)
        );
    }
}

#[test]
fn array_lift_list_list_and_scalar_broadcasts_lower_and_check_lengths() {
    let ops = [
        (MirCollectionOp::ArrayAdd, Primitive::Int, Primitive::Int),
        (MirCollectionOp::ArraySub, Primitive::Int, Primitive::Int),
        (MirCollectionOp::ArrayMul, Primitive::Int, Primitive::Int),
        (
            MirCollectionOp::ArrayMod,
            Primitive::Float,
            Primitive::Float,
        ),
        (
            MirCollectionOp::ArrayTrueDiv,
            Primitive::Int,
            Primitive::Float,
        ),
        (MirCollectionOp::ArrayLt, Primitive::Int, Primitive::Bool),
        (
            MirCollectionOp::ArrayValueEq,
            Primitive::Int,
            Primitive::Bool,
        ),
        (MirCollectionOp::ArrayAnd, Primitive::Bool, Primitive::Bool),
    ];

    for (op, elem_prim, out_prim) in ops {
        let mut types = TypeTable::new();
        let elem = types.intern(Type::Primitive(elem_prim));
        let out_elem = types.intern(Type::Primitive(out_prim));
        let list_ty = MirType::semantic(types.intern(Type::Array(elem)));
        let out_ty = MirType::semantic(types.intern(Type::Array(out_elem)));
        let f = make_fn(
            vec![param(0, list_ty), param(1, list_ty)],
            vec![
                local(0, list_ty, false),
                local(1, list_ty, false),
                local(2, out_ty, false),
            ],
            out_ty,
            vec![collection_call(
                Some(2),
                op,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                out_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        );
        let lir = make_lir(types, f);
        assert!(has_import(&lir, "__faber_rt_v1_array_length"));
        assert!(has_import(&lir, "__faber_rt_v1_array_new"));
        assert!(has_import(&lir, "__faber_rt_v1_array_get"));
        assert!(has_import(&lir, "__faber_rt_v1_array_push"));
        assert!(has_import(&lir, "__faber_rt_v1_trap"));
        assert!(!has_import(&lir, "__faber_rt_v1_bounded_range_trap"));
        assert!(has_data_str(
            &lir,
            radix_runtime_contract::trap::text::list_lift_length_mismatch(match op {
                MirCollectionOp::ArrayAdd => "add",
                MirCollectionOp::ArraySub => "sub",
                MirCollectionOp::ArrayMul => "mul",
                MirCollectionOp::ArrayDiv => "div",
                MirCollectionOp::ArrayMod => "mod",
                MirCollectionOp::ArrayTrueDiv => "true div",
                MirCollectionOp::ArrayLt => "lt",
                MirCollectionOp::ArrayGt => "gt",
                MirCollectionOp::ArrayLtEq => "lt-eq",
                MirCollectionOp::ArrayGtEq => "gt-eq",
                MirCollectionOp::ArrayValueEq => "value-eq",
                MirCollectionOp::ArrayValueNotEq => "value-not-eq",
                MirCollectionOp::ArrayAnd => "and",
                MirCollectionOp::ArrayOr => "or",
                MirCollectionOp::ArrayNot => "not",
                _ => "neg",
            })
            .as_str()
        ));
        if matches!(op, MirCollectionOp::ArrayMod) {
            assert!(has_import(&lir, "__faber_rt_v1_float_rem"));
        }
        if matches!(op, MirCollectionOp::ArrayTrueDiv) {
            assert!(has_data_str(
                &lir,
                radix_runtime_contract::trap::text::NUMERUS_DIVISION_FAILED
            ));
        }
    }

    // Scalar-left and scalar-right broadcast: `10 - xs` and `xs - 10`.
    for scalar_left in [true, false] {
        let mut types = TypeTable::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let list_ty = MirType::semantic(types.intern(Type::Array(int_id)));
        let args = if scalar_left {
            vec![
                MirOperand::Constant(MirConstant::Int(10)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
            ]
        } else {
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Int(10)),
            ]
        };
        let f = make_fn(
            vec![param(0, list_ty)],
            vec![local(0, list_ty, false), local(1, list_ty, false)],
            list_ty,
            vec![collection_call(
                Some(1),
                MirCollectionOp::ArraySub,
                args,
                list_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        );
        let lir = make_lir(types, f);
        assert!(has_import(&lir, "__faber_rt_v1_array_new"));
        assert!(has_import(&lir, "__faber_rt_v1_array_push"));
        // Single-list broadcast does not emit a length-mismatch trap.
        assert!(!has_import(&lir, "__faber_rt_v1_trap"));
        assert!(!has_import(&lir, "__faber_rt_v1_bounded_range_trap"));
    }

    // Unary lifts: ArrayNeg on int list, ArrayNot on bool list.
    {
        let mut types = TypeTable::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let list_ty = MirType::semantic(types.intern(Type::Array(int_id)));
        let f = make_fn(
            vec![param(0, list_ty)],
            vec![local(0, list_ty, false), local(1, list_ty, false)],
            list_ty,
            vec![collection_call(
                Some(1),
                MirCollectionOp::ArrayNeg,
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                list_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        );
        let lir = make_lir(types, f);
        assert!(has_import(&lir, "__faber_rt_v1_array_push"));
    }
    {
        let mut types = TypeTable::new();
        let bool_id = types.intern(Type::Primitive(Primitive::Bool));
        let list_ty = MirType::semantic(types.intern(Type::Array(bool_id)));
        let f = make_fn(
            vec![param(0, list_ty)],
            vec![local(0, list_ty, false), local(1, list_ty, false)],
            list_ty,
            vec![collection_call(
                Some(1),
                MirCollectionOp::ArrayNot,
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                list_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        );
        let lir = make_lir(types, f);
        assert!(has_import(&lir, "__faber_rt_v1_array_push"));
    }
}

#[test]
fn array_lift_decimal_and_bounded_array_lower() {
    // Decimal list add/sub.
    {
        let mut types = TypeTable::new();
        let dec_id = types.intern(Type::Primitive(Primitive::Decimal));
        let list_ty = MirType::semantic(types.intern(Type::Array(dec_id)));
        let f = make_fn(
            vec![param(0, list_ty), param(1, list_ty)],
            vec![
                local(0, list_ty, false),
                local(1, list_ty, false),
                local(2, list_ty, false),
            ],
            list_ty,
            vec![collection_call(
                Some(2),
                MirCollectionOp::ArrayAdd,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                list_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        );
        let lir = make_lir(types, f);
        assert!(has_import(&lir, "__faber_rt_v1_dec_binary"));
        assert!(has_import(&lir, "__faber_rt_v1_trap"));
        assert!(!has_import(&lir, "__faber_rt_v1_bounded_range_trap"));
    }

    // BoundedArray list + list -> BoundedArray.
    {
        let mut types = TypeTable::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let cap = types.intern_index(IndexExpr::Literal(4));
        let barr_ty = MirType::semantic(types.intern(Type::BoundedArray {
            element: int_id,
            capacity: cap,
        }));
        let f = make_fn(
            vec![param(0, barr_ty), param(1, barr_ty)],
            vec![
                local(0, barr_ty, false),
                local(1, barr_ty, false),
                local(2, barr_ty, false),
            ],
            barr_ty,
            vec![collection_call(
                Some(2),
                MirCollectionOp::ArrayAdd,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                barr_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        );
        let lir = make_lir(types, f);
        assert!(has_import(&lir, "__faber_rt_v1_trap"));
        assert!(!has_import(&lir, "__faber_rt_v1_bounded_range_trap"));
        assert!(all_terms(&lir).any(|t| matches!(
            t,
            Term::Trap {
                kind: TrapKind::IndexOutOfBounds,
                ..
            }
        )));
    }
}

#[test]
fn bounded_array_append_contains_sort_drop_first_lower() {
    let mut types = TypeTable::new();
    let int_id = types.intern(Type::Primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));
    let void_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Void)));
    let cap = types.intern_index(IndexExpr::Literal(4));
    let barr_ty = MirType::semantic(types.intern(Type::BoundedArray {
        element: int_id,
        capacity: cap,
    }));
    let rarr_ty = MirType::semantic(types.intern(Type::Array(int_id)));

    // Append traps with ProgramLogic and "bounded collection push at capacity" when full.
    let f_append = make_fn(
        vec![param(0, barr_ty)],
        vec![local(0, barr_ty, true)],
        void_ty,
        vec![collection_call(
            None,
            MirCollectionOp::Append,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Int(7)),
            ],
            void_ty,
        )],
        None,
    );
    let lir_append = make_lir(types.clone(), f_append);
    assert!(all_terms(&lir_append).any(|t| matches!(
        t,
        Term::Trap {
            kind: TrapKind::ProgramLogic,
            ..
        }
    )));
    assert!(
        lir_append
            .imports
            .iter()
            .any(|i| i.name == radix_abi::SYMBOL_TRAP),
        "expected bounded append capacity trap to call __faber_rt_v1_trap"
    );
    assert!(
        lir_append.data.iter().any(|d| d
            .bytes
            .windows("bounded collection push at capacity".len())
            .any(|w| w == b"bounded collection push at capacity")),
        "expected bounded append capacity message in data table"
    );

    // Contains loops inline over elements.
    let f_contains = make_fn(
        vec![param(0, barr_ty)],
        vec![local(0, barr_ty, false), local(1, bool_ty, false)],
        bool_ty,
        vec![collection_call(
            Some(1),
            MirCollectionOp::Contains,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Int(3)),
            ],
            bool_ty,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
    );
    let lir_contains = make_lir(types.clone(), f_contains);
    assert!(lir_contains.functions[0].blocks.len() >= 3);

    // Sort & DropFirst materialize a temporary RuntimeArray and delegate.
    let f_sort = make_fn(
        vec![param(0, barr_ty)],
        vec![local(0, barr_ty, false), local(1, rarr_ty, false)],
        rarr_ty,
        vec![collection_call(
            Some(1),
            MirCollectionOp::Sort,
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            rarr_ty,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
    );
    let lir_sort = make_lir(types.clone(), f_sort);
    assert!(has_import(&lir_sort, "__faber_rt_v1_array_sort"));

    let f_drop = make_fn(
        vec![param(0, barr_ty)],
        vec![local(0, barr_ty, false), local(1, rarr_ty, false)],
        rarr_ty,
        vec![collection_call(
            Some(1),
            MirCollectionOp::DropFirst,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Int(1)),
            ],
            rarr_ty,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
    );
    let lir_drop = make_lir(types, f_drop);
    assert!(has_import(&lir_drop, "__faber_rt_v1_array_range"));
}

#[test]
fn scalar_compare_and_float_minmax_lower_ieee_semantics() {
    // Scalar Compare on f64 uses bitcast + sign-magnitude xor for IEEE totalOrder.
    let mut types = TypeTable::new();
    let f64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F64)));
    let i64_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Int)));
    let f_cmp = make_fn(
        vec![param(0, f64_ty), param(1, f64_ty)],
        vec![
            local(0, f64_ty, false),
            local(1, f64_ty, false),
            local(2, i64_ty, false),
        ],
        i64_ty,
        vec![collection_call(
            Some(2),
            MirCollectionOp::Compare,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            i64_ty,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
    );
    let lir_cmp = make_lir(types.clone(), f_cmp);
    assert!(all_insts(&lir_cmp).any(|i| matches!(
        i.op,
        Op::Convert {
            op: ConvertOp::Bitcast,
            ..
        }
    )));

    // Scalar Compare on int returns -1 / 0 / 1 in I64.
    let f_icmp = make_fn(
        vec![param(0, i64_ty), param(1, i64_ty)],
        vec![
            local(0, i64_ty, false),
            local(1, i64_ty, false),
            local(2, i64_ty, false),
        ],
        i64_ty,
        vec![collection_call(
            Some(2),
            MirCollectionOp::Compare,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            i64_ty,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
    );
    let lir_icmp = make_lir(types.clone(), f_icmp);
    assert!(all_insts(&lir_icmp).any(|i| matches!(i.op, Op::Cmp { op: CmpOp::SLt, .. })));
    assert!(all_insts(&lir_icmp).any(|i| matches!(i.op, Op::Cmp { op: CmpOp::SGt, .. })));

    // Float Minimum / Maximum on f32 and f64 emit NaN checks (FNe) and signed-zero bit ops.
    for width in [NumericWidth::F32, NumericWidth::F64] {
        let mut t = TypeTable::new();
        let fty = MirType::semantic(t.intern(Type::SizedNumeric(Primitive::Float, width)));
        for op in [MirCollectionOp::Minimum, MirCollectionOp::Maximum] {
            let f = make_fn(
                vec![param(0, fty), param(1, fty)],
                vec![
                    local(0, fty, false),
                    local(1, fty, false),
                    local(2, fty, false),
                ],
                fty,
                vec![collection_call(
                    Some(2),
                    op,
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ],
                    fty,
                )],
                Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            );
            let lir = make_lir(t.clone(), f);
            let fne_count = all_insts(&lir)
                .filter(|i| matches!(i.op, Op::Cmp { op: CmpOp::FNe, .. }))
                .count();
            assert_eq!(fne_count, 2, "must test both operands for NaN");
            assert!(
                all_insts(&lir).any(|i| matches!(i.op, Op::Cmp { op: CmpOp::FEq, .. })),
                "must check equality for signed-zero tie-break"
            );
        }
    }
    // (Both `Compare` and `Minimum`/`Maximum` enforce matching operand types in MIR validation,
    // while `lower_scalar_compare` and `scalar_math.rs` still widen mixed widths defensively.)
}

#[test]
fn word_bit_rotl_narrow_signed_truncates_without_overflow_trap() {
    let mut types = TypeTable::new();
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let f = make_fn(
        vec![param(0, i8_ty)],
        vec![local(0, i8_ty, false), local(1, i8_ty, false)],
        i8_ty,
        vec![stmt(MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::WordBit(WordBitOp::Rotl),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(7)),
                ],
                return_ty: i8_ty,
            },
        })],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
    );
    let lir = make_lir(types, f);
    assert!(
        all_insts(&lir).any(|i| matches!(
            i.op,
            Op::Convert {
                op: ConvertOp::Trunc,
                ..
            }
        )),
        "rotl into i8 must truncate bit pattern"
    );
    assert!(
        !all_terms(&lir).any(|t| matches!(
            t,
            Term::Trap {
                kind: TrapKind::StoreOverflow,
                ..
            }
        )),
        "rotl bit-pattern narrowing must never trap StoreOverflow"
    );
}

#[test]
fn bounded_string_ascii_use_exact_length_and_ranged_array_supports_recovery_block() {
    // BoundedString checks exact length (`CmpOp::Ne`).
    {
        let mut types = TypeTable::new();
        let str_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::String)));
        let cap = types.intern_index(IndexExpr::Literal(3));
        let bstr_ty = MirType::semantic(types.intern(Type::BoundedString { capacity: cap }));
        let conv = MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: str_ty,
            target_ty: bstr_ty,
            params: vec![],
            recovery: None,
            recovery_block: None,
            struct_defaults: vec![],
        };
        let f = make_fn(
            vec![param(0, str_ty)],
            vec![local(0, str_ty, false), local(1, bstr_ty, false)],
            bstr_ty,
            vec![stmt(MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conv),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: bstr_ty,
                },
            })],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        );
        let lir = make_lir(types, f);
        assert!(all_insts(&lir).any(|i| matches!(i.op, Op::Cmp { op: CmpOp::Ne, .. })));
    }

    // RangedArray conversion jumps to `recovery_block` when out of bounds.
    {
        let mut types = TypeTable::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let arr_ty = MirType::semantic(types.intern(Type::Array(int_id)));
        let rarr_ty = MirType::semantic(types.intern(Type::RangedArray {
            element: int_id,
            min: 2,
            max: Some(4),
        }));
        let conv = MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: arr_ty,
            target_ty: rarr_ty,
            params: vec![],
            recovery: None,
            recovery_block: Some(MirBlockId(1)),
            struct_defaults: vec![],
        };
        let f = MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![param(0, arr_ty)],
            locals: vec![local(0, arr_ty, false), local(1, rarr_ty, false)],
            temps: vec![],
            return_ty: rarr_ty,
            error_ty: None,
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![stmt(MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(conv),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: rarr_ty,
                        },
                    })],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            is_async: false,
            is_arena: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        };
        let lir = make_lir(types, f);
        assert!(all_insts(&lir).any(|i| matches!(i.op, Op::Cmp { op: CmpOp::ULt, .. })));
        assert!(all_insts(&lir).any(|i| matches!(i.op, Op::Cmp { op: CmpOp::UGt, .. })));
        assert!(
            !has_import(&lir, "__faber_rt_v1_bounded_range_trap"),
            "recovery_block should handle OOB without trapping"
        );
    }
}

#[test]
fn bounded_text_and_ascii_exact_length_execution_oracle() {
    use radix_abi::{
        SYMBOL_ASCII_EQ, SYMBOL_TEXT_BYTE_LEN, SYMBOL_TEXT_EQ, SYMBOL_TEXT_FROM_ASCII,
        SYMBOL_TEXT_LENGTH,
    };
    use radix_lir::semantics::Scalar;
    use radix_lir::sexp;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_mir::MirBinOp;

    struct TextLenHost;

    impl TextLenHost {
        fn read_bytes(mem: &OracleMemory, ptr: u64) -> Vec<u8> {
            let len_bytes = mem.read(ptr, 8).expect("len header");
            let len =
                usize::try_from(u64::from_le_bytes(len_bytes.try_into().unwrap())).expect("len");
            mem.read(ptr + 8, len).expect("payload").to_vec()
        }

        fn read_cstr(mem: &OracleMemory, mut ptr: u64) -> Vec<u8> {
            let mut out = Vec::new();
            loop {
                let b = mem.read(ptr, 1).expect("cstr byte")[0];
                if b == 0 {
                    return out;
                }
                out.push(b);
                ptr += 1;
            }
        }
    }

    impl RuntimeHost for TextLenHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            let rest = &args[1..];
            match import.name.as_str() {
                SYMBOL_TEXT_FROM_ASCII => {
                    let [Scalar::Ptr(ptr)] = rest else {
                        panic!("bad text_from_ascii args: {rest:?}");
                    };
                    let bytes = Self::read_cstr(mem, *ptr);
                    let mut buf = Vec::with_capacity(8 + bytes.len());
                    buf.extend_from_slice(&u64::try_from(bytes.len()).unwrap().to_le_bytes());
                    buf.extend_from_slice(&bytes);
                    let out = mem.alloc_bytes(buf.len(), 8);
                    mem.write(out, &buf).expect("write text");
                    Ok(Some(Scalar::Ptr(out)))
                }
                SYMBOL_TEXT_LENGTH => {
                    let [Scalar::Ptr(ptr)] = rest else {
                        panic!("bad text_length args: {rest:?}");
                    };
                    let bytes = Self::read_bytes(mem, *ptr);
                    let s = std::str::from_utf8(&bytes).expect("utf8");
                    Ok(Some(Scalar::I64(i64::try_from(s.chars().count()).unwrap())))
                }
                SYMBOL_TEXT_BYTE_LEN => {
                    let [Scalar::Ptr(ptr)] = rest else {
                        panic!("bad text_byte_len args: {rest:?}");
                    };
                    let bytes = Self::read_bytes(mem, *ptr);
                    Ok(Some(Scalar::I64(i64::try_from(bytes.len()).unwrap())))
                }
                SYMBOL_TEXT_EQ => {
                    let [Scalar::Ptr(a), Scalar::Ptr(b)] = rest else {
                        panic!("bad text_eq args: {rest:?}");
                    };
                    let eq = Self::read_bytes(mem, *a) == Self::read_bytes(mem, *b);
                    Ok(Some(Scalar::I8(i8::from(eq))))
                }
                SYMBOL_ASCII_EQ => {
                    let [Scalar::Ptr(a), Scalar::Ptr(b)] = rest else {
                        panic!("bad ascii_eq args: {rest:?}");
                    };
                    let eq = Self::read_cstr(mem, *a) == Self::read_cstr(mem, *b);
                    Ok(Some(Scalar::I8(i8::from(eq))))
                }
                other => panic!("unexpected import in exact-length oracle test: {other}"),
            }
        }
    }

    let cases = [
        (false, "hi", "------", "------"),
        (false, "abcdef", "------", "abcdef"),
        (true, "hi", "------", "------"),
        (true, "abcdef", "------", "abcdef"),
    ];

    for (is_ascii, input_lit, fallback_lit, expected_lit) in cases {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let cap = types.intern_index(IndexExpr::Literal(6));
        let bool_ty = MirType::semantic(types.intern(Type::Primitive(Primitive::Bool)));
        let (src_ty, dst_ty, in_const, fb_const, exp_const) = if is_ascii {
            let s = MirType::semantic(types.intern(Type::Primitive(Primitive::Ascii)));
            let d = MirType::semantic(types.intern(Type::BoundedAscii { capacity: cap }));
            let in_sym = interner.intern(input_lit);
            let fb_sym = interner.intern(fallback_lit);
            let exp_sym = interner.intern(expected_lit);
            (
                s,
                d,
                MirConstant::Ascii(in_sym),
                MirConstant::Ascii(fb_sym),
                MirConstant::Ascii(exp_sym),
            )
        } else {
            let s = MirType::semantic(types.intern(Type::Primitive(Primitive::String)));
            let d = MirType::semantic(types.intern(Type::BoundedString { capacity: cap }));
            let in_sym = interner.intern(input_lit);
            let fb_sym = interner.intern(fallback_lit);
            let exp_sym = interner.intern(expected_lit);
            (
                s,
                d,
                MirConstant::String(in_sym),
                MirConstant::String(fb_sym),
                MirConstant::String(exp_sym),
            )
        };
        let conv = MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: src_ty,
            target_ty: dst_ty,
            params: vec![],
            recovery: Some(MirOperand::Constant(fb_const)),
            recovery_block: None,
            struct_defaults: vec![],
        };
        let func = make_fn(
            vec![],
            vec![local(0, dst_ty, false), local(1, bool_ty, false)],
            bool_ty,
            vec![
                stmt(MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conv),
                        args: vec![MirOperand::Constant(in_const)],
                        return_ty: dst_ty,
                    },
                }),
                stmt(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: radix_mir::MirValue {
                        id: radix_mir::MirValueId(0),
                        kind: radix_mir::MirValueKind::Binary {
                            op: MirBinOp::Eq,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(exp_const),
                        },
                        ty: bool_ty,
                        span: Span::default(),
                    },
                }),
            ],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        );
        let program = MirProgram {
            functions: vec![func],
            ..MirProgram::default()
        };
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = radix_mir::MirInterner::Borrowed(&interner);
        let validated = ValidatedMir::new(program, ctx).expect("MIR valid");
        let lir =
            lower_program_with_config(&validated, LowerConfig::canonical()).expect("LIR lower");
        let encoded = sexp::encode(&lir).to_string_pretty();
        let decoded = sexp::decode(&encoded).expect("decode LIR");
        let checked = validate(&decoded).expect("LIR valid");

        let mut host = TextLenHost;
        let entry = decoded.functions[0].id;
        let outcome = run(&checked, entry, &[Scalar::Ptr(0)], &mut host).expect("oracle run");
        assert_eq!(
            outcome,
            Outcome::Returned(vec![Scalar::I8(1)]),
            "case is_ascii={is_ascii}, input={input_lit}, expected={expected_lit}"
        );
    }
}

#[test]
fn array_lift_length_mismatch_traps_program_logic_and_u8_sum_formats_element_store_overflow() {
    use radix_abi::{
        SYMBOL_ARRAY_GET, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_PUSH, SYMBOL_TRAP,
        SYMBOL_TRAP_STORE, TRAP_KIND_PROGRAM_LOGIC,
    };
    use radix_lir::semantics::Scalar;
    use radix_lir::sexp;
    use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
    use radix_types::NumericWidth;

    struct LiftTrapHost {
        arrays: Vec<Vec<i64>>,
        traps: Vec<(String, i32)>,
        store_traps: Vec<(i64, String, i8)>,
    }

    impl LiftTrapHost {
        fn read_len_prefixed(mem: &OracleMemory, ptr: u64) -> String {
            let len_bytes = mem.read(ptr, 8).expect("read len");
            let len =
                usize::try_from(i64::from_le_bytes(len_bytes.try_into().unwrap())).expect("len");
            let buf = mem.read(ptr + 8, len).expect("read str");
            String::from_utf8(buf.to_vec()).expect("utf8")
        }

        fn read_raw(mem: &OracleMemory, ptr: u64, len: i64) -> String {
            let buf = mem
                .read(ptr, usize::try_from(len).expect("len"))
                .expect("read raw");
            String::from_utf8(buf.to_vec()).expect("utf8")
        }
    }

    impl RuntimeHost for LiftTrapHost {
        fn call_import(
            &mut self,
            import: &radix_lir::Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            match import.name.as_str() {
                SYMBOL_ARRAY_NEW => {
                    let id = self.arrays.len() + 1;
                    self.arrays.push(Vec::new());
                    Ok(Some(Scalar::Ptr(id as u64)))
                }
                SYMBOL_ARRAY_LENGTH => {
                    let Scalar::Ptr(id) = args[1] else {
                        panic!("bad array ptr: {args:?}");
                    };
                    let len = self.arrays[(id - 1) as usize].len() as i64;
                    Ok(Some(Scalar::I64(len)))
                }
                SYMBOL_ARRAY_GET => {
                    let (Scalar::Ptr(id), Scalar::I64(idx)) = (args[1], args[2]) else {
                        panic!("bad array_get args: {args:?}");
                    };
                    let val = self.arrays[(id - 1) as usize][idx as usize];
                    Ok(Some(Scalar::I64(val)))
                }
                SYMBOL_ARRAY_PUSH => {
                    let (Scalar::Ptr(id), Scalar::I64(val)) = (args[1], args[2]) else {
                        panic!("bad array_push args: {args:?}");
                    };
                    self.arrays[(id - 1) as usize].push(val);
                    Ok(Some(Scalar::Ptr(id)))
                }
                SYMBOL_TRAP => {
                    let (Scalar::Ptr(ptr), Scalar::I32(kind)) = (args[1], args[2]) else {
                        panic!("bad trap args: {args:?}");
                    };
                    self.traps.push((Self::read_len_prefixed(mem, ptr), kind));
                    Err(TrapKind::ProgramLogic)
                }
                SYMBOL_TRAP_STORE => {
                    let (Scalar::I64(val), Scalar::Ptr(ptr), Scalar::I64(len), Scalar::I8(uns)) =
                        (args[1], args[2], args[3], args[4])
                    else {
                        panic!("bad trap_store args: {args:?}");
                    };
                    self.store_traps
                        .push((val, Self::read_raw(mem, ptr, len), uns));
                    Err(TrapKind::StoreOverflow)
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    // 1. Length mismatch traps with TRAP_KIND_PROGRAM_LOGIC (exit 70), not bounded_range_trap (exit 65).
    {
        let mut types = TypeTable::new();
        let int_id = types.intern(Type::Primitive(Primitive::Int));
        let list_ty = MirType::semantic(types.intern(Type::Array(int_id)));
        let f = make_fn(
            vec![param(0, list_ty), param(1, list_ty)],
            vec![
                local(0, list_ty, false),
                local(1, list_ty, false),
                local(2, list_ty, false),
            ],
            list_ty,
            vec![collection_call(
                Some(2),
                MirCollectionOp::ArrayAdd,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                list_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        );
        let lir = make_lir(types, f);
        let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode");
        let checked = validate(&decoded).expect("validate");
        let mut host = LiftTrapHost {
            arrays: vec![vec![1, 2], vec![1]],
            traps: vec![],
            store_traps: vec![],
        };
        let out = run(
            &checked,
            decoded.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(1), Scalar::Ptr(2)],
            &mut host,
        )
        .expect("run");
        assert_eq!(
            out,
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                site: 0,
            }
        );
        assert_eq!(
            host.traps,
            vec![(
                "list add length mismatch".to_owned(),
                TRAP_KIND_PROGRAM_LOGIC
            )]
        );
    }

    // 2. `lista<u8> [200, 100, 50] + [100, 100, 100]` traps `300 does not fit in `u8` (collection element) (integer overflow)`.
    {
        let mut types = TypeTable::new();
        let u8_id = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
        let list_ty = MirType::semantic(types.intern(Type::Array(u8_id)));
        let f = make_fn(
            vec![param(0, list_ty), param(1, list_ty)],
            vec![
                local(0, list_ty, false),
                local(1, list_ty, false),
                local(2, list_ty, false),
            ],
            list_ty,
            vec![collection_call(
                Some(2),
                MirCollectionOp::ArrayAdd,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                list_ty,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        );
        let lir = make_lir(types, f);
        let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode");
        let checked = validate(&decoded).expect("validate");
        let mut host = LiftTrapHost {
            arrays: vec![vec![200, 100, 50], vec![100, 100, 100]],
            traps: vec![],
            store_traps: vec![],
        };
        let out = run(
            &checked,
            decoded.functions[0].id,
            &[Scalar::Ptr(0), Scalar::Ptr(1), Scalar::Ptr(2)],
            &mut host,
        )
        .expect("run");
        assert_eq!(
            out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                site: 0,
            }
        );
        assert_eq!(
            host.store_traps,
            vec![(
                300,
                " does not fit in `u8` (collection element) (integer overflow)".to_owned(),
                1
            )]
        );
    }
}
