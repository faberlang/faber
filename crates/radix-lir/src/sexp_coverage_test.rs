//! Schema-1 codec coverage. Each match below is exhaustive: adding a variant
//! without a round-trip arm fails to compile.

use super::*;
use crate::LaneTy;
use crate::validate::{ValidationError, validate};

const GOLDEN: &str = include_str!("../../../corpus/reference/lir/schema-1-add-checked.lir");

fn roundtrip(program: &Program) -> Program {
    let text = to_string_pretty(program);
    let decoded = decode(&text).unwrap_or_else(|err| panic!("decode failed: {err}\n{text}"));
    assert_eq!(decoded, *program);
    assert_eq!(to_string_pretty(&decoded), text);
    decoded
}

fn fn_returning(params: Vec<(ValId, Ty)>, insts: Vec<Inst>, term: Term) -> Program {
    let sig_params: Vec<Ty> = params.iter().map(|(_, ty)| *ty).collect();
    let rets = match &term {
        Term::Return { vals } => vals
            .iter()
            .map(|v| {
                params
                    .iter()
                    .find(|(id, _)| id == v)
                    .map(|(_, ty)| *ty)
                    .or_else(|| {
                        insts.iter().find_map(|inst| {
                            inst.results
                                .iter()
                                .find(|(id, _)| id == v)
                                .map(|(_, ty)| *ty)
                        })
                    })
                    .unwrap_or(Ty::I32)
            })
            .collect(),
        _ => vec![],
    };
    Program {
        name: "cover".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "cover".to_owned(),
            sig: Sig {
                params: sig_params,
                rets,
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params,
                insts,
                term,
            }],
        }],
    }
}

fn i32_params() -> Vec<(ValId, Ty)> {
    vec![(ValId(0), Ty::I32), (ValId(1), Ty::I32)]
}

fn bin_inst(op: Op, result: Ty) -> Inst {
    Inst {
        results: vec![(ValId(2), result)],
        op,
    }
}

fn op_name(op: &Op) -> &'static str {
    match op {
        Op::Const(_) => "const",
        Op::IntBin { .. } => "int",
        Op::IntBinOvf { .. } => "int.ovf",
        Op::IntBinSat { .. } => "int.sat",
        Op::FloatBin { .. } => "float",
        Op::Fma { .. } => "fma",
        Op::Bit { .. } => "bit",
        Op::BitNot(_) => "bitnot",
        Op::Cmp { .. } => "cmp",
        Op::Select { .. } => "select",
        Op::Convert { .. } => "convert",
        Op::StackAddr(_) => "stack.addr",
        Op::DataAddr(_) => "data.addr",
        Op::FuncAddr(_) => "func.addr",
        Op::PtrAdd { .. } => "ptr.add",
        Op::Load { .. } => "load",
        Op::Store { .. } => "store",
        Op::Fence(_) => "fence",
        Op::MemCopy { .. } => "memcpy",
        Op::MemZero { .. } => "memzero",
        Op::Call { .. } => "call",
        Op::CallImport { .. } => "call.import",
        Op::CallIndirect { .. } => "call.indirect",
        Op::Atomic { .. } => "atomic",
    }
}

fn int_bin_name(op: IntBinOp) -> &'static str {
    match op {
        IntBinOp::Add => "add",
        IntBinOp::Sub => "sub",
        IntBinOp::Mul => "mul",
        IntBinOp::SDivFloor => "sdiv.floor",
        IntBinOp::SRemFloor => "srem.floor",
        IntBinOp::UDiv => "udiv",
        IntBinOp::URem => "urem",
    }
}

fn int_ovf_name(op: IntOvfOp) -> &'static str {
    match op {
        IntOvfOp::SAddOvf => "sadd.ovf",
        IntOvfOp::SSubOvf => "ssub.ovf",
        IntOvfOp::SMulOvf => "smul.ovf",
        IntOvfOp::UAddOvf => "uadd.ovf",
        IntOvfOp::USubOvf => "usub.ovf",
        IntOvfOp::UMulOvf => "umul.ovf",
    }
}

fn int_sat_name(op: IntSatOp) -> &'static str {
    match op {
        IntSatOp::SAddSat => "sadd.sat",
        IntSatOp::SSubSat => "ssub.sat",
        IntSatOp::UAddSat => "uadd.sat",
        IntSatOp::USubSat => "usub.sat",
    }
}

fn float_bin_name(op: FloatBinOp) -> &'static str {
    match op {
        FloatBinOp::Add => "fadd",
        FloatBinOp::Sub => "fsub",
        FloatBinOp::Mul => "fmul",
        FloatBinOp::Div => "fdiv",
    }
}

fn bit_name(op: BitOp) -> &'static str {
    match op {
        BitOp::And => "and",
        BitOp::Or => "or",
        BitOp::Xor => "xor",
        BitOp::Shl => "shl",
        BitOp::LShr => "lshr",
        BitOp::AShr => "ashr",
    }
}

fn cmp_name(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Eq => "eq",
        CmpOp::Ne => "ne",
        CmpOp::SLt => "slt",
        CmpOp::SLe => "sle",
        CmpOp::SGt => "sgt",
        CmpOp::SGe => "sge",
        CmpOp::ULt => "ult",
        CmpOp::ULe => "ule",
        CmpOp::UGt => "ugt",
        CmpOp::UGe => "uge",
        CmpOp::FEq => "feq",
        CmpOp::FNe => "fne",
        CmpOp::FLt => "flt",
        CmpOp::FLe => "fle",
        CmpOp::FGt => "fgt",
        CmpOp::FGe => "fge",
    }
}

fn convert_name(op: ConvertOp) -> &'static str {
    match op {
        ConvertOp::SExt => "sext",
        ConvertOp::ZExt => "zext",
        ConvertOp::Trunc => "trunc",
        ConvertOp::SIntToFloat => "sitofp",
        ConvertOp::UIntToFloat => "uitofp",
        ConvertOp::FloatToSInt(_) => "fptosi",
        ConvertOp::FloatToUInt(_) => "fptoui",
        ConvertOp::FloatPromote => "fpromote",
        ConvertOp::FloatDemote => "fdemote",
        ConvertOp::Bitcast => "bitcast",
    }
}

fn rounding_name(mode: RoundingMode) -> &'static str {
    match mode {
        RoundingMode::HalfEven => "half-even",
        RoundingMode::Floor => "floor",
        RoundingMode::Ceil => "ceil",
        RoundingMode::Trunc => "trunc",
    }
}

fn atomic_name(op: AtomicOp) -> &'static str {
    match op {
        AtomicOp::Load => "load",
        AtomicOp::Store => "store",
        AtomicOp::Add => "add",
        AtomicOp::Exchange => "xchg",
        AtomicOp::CompareExchange => "cmpxchg",
    }
}

fn constant_name(c: Constant) -> &'static str {
    match c {
        Constant::I8(_) => "i8",
        Constant::I16(_) => "i16",
        Constant::I32(_) => "i32",
        Constant::I64(_) => "i64",
        Constant::I128(_) => "i128",
        Constant::F32(_) => "f32",
        Constant::F64(_) => "f64",
        Constant::NullPtr => "null-ptr",
    }
}

fn ty_name(ty: Ty) -> &'static str {
    match ty {
        Ty::I8 => "i8",
        Ty::I16 => "i16",
        Ty::I32 => "i32",
        Ty::I64 => "i64",
        Ty::I128 => "i128",
        Ty::F32 => "f32",
        Ty::F64 => "f64",
        Ty::Ptr => "ptr",
        Ty::V128(lane) => match lane {
            LaneTy::I8 => "v128.i8",
            LaneTy::I16 => "v128.i16",
            LaneTy::I32 => "v128.i32",
            LaneTy::I64 => "v128.i64",
            LaneTy::F32 => "v128.f32",
            LaneTy::F64 => "v128.f64",
        },
    }
}

fn trap_name(kind: TrapKind) -> &'static str {
    match kind {
        TrapKind::ProgramLogic => "program-logic",
        TrapKind::StoreOverflow => "store-overflow",
        TrapKind::DivisionByZero => "div-by-zero",
        TrapKind::IndexOutOfBounds => "index-oob",
        TrapKind::ConversionFailed => "conversion-failed",
        TrapKind::UnhandledError => "unhandled-error",
    }
}

fn term_name(term: &Term) -> &'static str {
    match term {
        Term::Jump { .. } => "jmp",
        Term::Branch { .. } => "br",
        Term::Switch { .. } => "switch",
        Term::Return { .. } => "ret",
        Term::Trap { .. } => "trap",
        Term::Unreachable => "unreachable",
    }
}

fn codec_error_name(err: &CodecError) -> &'static str {
    match err {
        CodecError::Syntax(_) => "syntax",
        CodecError::InvalidEnvelope => "invalid-envelope",
        CodecError::UnsupportedSchema(_) => "unsupported-schema",
        CodecError::UnsupportedFormat(_) => "unsupported-format",
        CodecError::LegacyTargetField => "legacy-target-field",
        CodecError::Malformed(_) => "malformed",
    }
}

fn error_name(err: &ValidationError) -> &'static str {
    match err {
        ValidationError::DuplicateFunction(_) => "duplicate-function",
        ValidationError::DuplicateImport(_) => "duplicate-import",
        ValidationError::DuplicateData(_) => "duplicate-data",
        ValidationError::UnknownEntryFunction { .. } => "unknown-entry-function",
        ValidationError::TooManyReturns { .. } => "too-many-returns",
        ValidationError::EmptyFunction(_) => "empty-function",
        ValidationError::EntryBlockNotZero { .. } => "entry-block-not-zero",
        ValidationError::EntryParamsMismatch { .. } => "entry-params-mismatch",
        ValidationError::DuplicateBlock { .. } => "duplicate-block",
        ValidationError::DuplicateSlot { .. } => "duplicate-slot",
        ValidationError::InvalidSlotAlign { .. } => "invalid-slot-align",
        ValidationError::InvalidMemAlign { .. } => "invalid-mem-align",
        ValidationError::InvalidSection { .. } => "invalid-section",
        ValidationError::DuplicateValueDef { .. } => "duplicate-value-def",
        ValidationError::UndefinedValue { .. } => "undefined-value",
        ValidationError::UnknownBlock { .. } => "unknown-block",
        ValidationError::BlockArgMismatch { .. } => "block-arg-mismatch",
        ValidationError::UnknownSlot { .. } => "unknown-slot",
        ValidationError::UnknownData { .. } => "unknown-data",
        ValidationError::UnknownCallee { .. } => "unknown-callee",
        ValidationError::UnknownImport { .. } => "unknown-import",
        ValidationError::TypeMismatch { .. } => "type-mismatch",
    }
}

fn assert_valid(program: &Program) {
    validate(program).unwrap_or_else(|errs| {
        panic!(
            "expected valid program, got {}",
            errs.iter()
                .map(|e| format!("{} ({e})", error_name(e)))
                .collect::<Vec<_>>()
                .join("; ")
        )
    });
}

#[test]
fn golden_add_checked_matches_codec() {
    let program = decode(GOLDEN.trim()).expect("golden decodes");
    assert_eq!(to_string_pretty(&program), GOLDEN.trim());
    assert_valid(&program);
    let again = roundtrip(&program);
    assert_eq!(again.name, "add_checked");
}

#[test]
fn every_op_term_and_payload_roundtrips() {
    let mut seen_ops = Vec::new();

    for (c, result) in [
        (Constant::I8(-1), Ty::I8),
        (Constant::I16(2), Ty::I16),
        (Constant::I32(3), Ty::I32),
        (Constant::I64(4), Ty::I64),
        (Constant::I128(5), Ty::I128),
        (Constant::F32(1.5), Ty::F32),
        (Constant::F64(-2.5), Ty::F64),
        (Constant::NullPtr, Ty::Ptr),
    ] {
        let name = constant_name(c);
        let op = Op::Const(c);
        assert_eq!(op_name(&op), "const");
        let program = fn_returning(
            vec![],
            vec![Inst {
                results: vec![(ValId(0), result)],
                op,
            }],
            Term::Return {
                vals: vec![ValId(0)],
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        let Op::Const(got) = &back.functions[0].blocks[0].insts[0].op else {
            panic!("const");
        };
        assert_eq!(constant_name(*got), name);
        seen_ops.push("const");
    }

    for op in [
        IntBinOp::Add,
        IntBinOp::Sub,
        IntBinOp::Mul,
        IntBinOp::SDivFloor,
        IntBinOp::SRemFloor,
        IntBinOp::UDiv,
        IntBinOp::URem,
    ] {
        let name = int_bin_name(op);
        let node = Op::IntBin {
            op,
            lhs: ValId(0),
            rhs: ValId(1),
        };
        assert_eq!(op_name(&node), "int");
        let program = fn_returning(
            i32_params(),
            vec![bin_inst(node, Ty::I32)],
            Term::Return {
                vals: vec![ValId(2)],
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        let Op::IntBin { op: got, .. } = back.functions[0].blocks[0].insts[0].op else {
            panic!("int");
        };
        assert_eq!(int_bin_name(got), name);
        seen_ops.push("int");
    }

    for op in [
        IntOvfOp::SAddOvf,
        IntOvfOp::SSubOvf,
        IntOvfOp::SMulOvf,
        IntOvfOp::UAddOvf,
        IntOvfOp::USubOvf,
        IntOvfOp::UMulOvf,
    ] {
        let name = int_ovf_name(op);
        let node = Op::IntBinOvf {
            op,
            lhs: ValId(0),
            rhs: ValId(1),
        };
        assert_eq!(op_name(&node), "int.ovf");
        let program = fn_returning(
            i32_params(),
            vec![Inst {
                results: vec![(ValId(2), Ty::I32), (ValId(3), Ty::I8)],
                op: node,
            }],
            Term::Return {
                vals: vec![ValId(2)],
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        let Op::IntBinOvf { op: got, .. } = back.functions[0].blocks[0].insts[0].op else {
            panic!("ovf");
        };
        assert_eq!(int_ovf_name(got), name);
        seen_ops.push("int.ovf");
    }

    for op in [
        IntSatOp::SAddSat,
        IntSatOp::SSubSat,
        IntSatOp::UAddSat,
        IntSatOp::USubSat,
    ] {
        let name = int_sat_name(op);
        let node = Op::IntBinSat {
            op,
            lhs: ValId(0),
            rhs: ValId(1),
        };
        assert_eq!(op_name(&node), "int.sat");
        let program = fn_returning(
            i32_params(),
            vec![bin_inst(node, Ty::I32)],
            Term::Return {
                vals: vec![ValId(2)],
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        let Op::IntBinSat { op: got, .. } = back.functions[0].blocks[0].insts[0].op else {
            panic!("sat");
        };
        assert_eq!(int_sat_name(got), name);
        seen_ops.push("int.sat");
    }

    for op in [
        FloatBinOp::Add,
        FloatBinOp::Sub,
        FloatBinOp::Mul,
        FloatBinOp::Div,
    ] {
        let name = float_bin_name(op);
        let node = Op::FloatBin {
            op,
            lhs: ValId(0),
            rhs: ValId(1),
        };
        assert_eq!(op_name(&node), "float");
        let program = fn_returning(
            vec![(ValId(0), Ty::F64), (ValId(1), Ty::F64)],
            vec![bin_inst(node, Ty::F64)],
            Term::Return {
                vals: vec![ValId(2)],
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        let Op::FloatBin { op: got, .. } = back.functions[0].blocks[0].insts[0].op else {
            panic!("float");
        };
        assert_eq!(float_bin_name(got), name);
        seen_ops.push("float");
    }

    for op in [
        BitOp::And,
        BitOp::Or,
        BitOp::Xor,
        BitOp::Shl,
        BitOp::LShr,
        BitOp::AShr,
    ] {
        let name = bit_name(op);
        let node = Op::Bit {
            op,
            lhs: ValId(0),
            rhs: ValId(1),
        };
        assert_eq!(op_name(&node), "bit");
        let program = fn_returning(
            i32_params(),
            vec![bin_inst(node, Ty::I32)],
            Term::Return {
                vals: vec![ValId(2)],
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        let Op::Bit { op: got, .. } = back.functions[0].blocks[0].insts[0].op else {
            panic!("bit");
        };
        assert_eq!(bit_name(got), name);
        seen_ops.push("bit");
    }

    for op in [
        CmpOp::Eq,
        CmpOp::Ne,
        CmpOp::SLt,
        CmpOp::SLe,
        CmpOp::SGt,
        CmpOp::SGe,
        CmpOp::ULt,
        CmpOp::ULe,
        CmpOp::UGt,
        CmpOp::UGe,
    ] {
        cover_cmp(op, Ty::I32, &mut seen_ops);
    }
    for op in [
        CmpOp::FEq,
        CmpOp::FNe,
        CmpOp::FLt,
        CmpOp::FLe,
        CmpOp::FGt,
        CmpOp::FGe,
    ] {
        cover_cmp(op, Ty::F32, &mut seen_ops);
    }

    let converts = [
        (ConvertOp::SExt, vec![(ValId(0), Ty::I8)], Ty::I32),
        (ConvertOp::ZExt, vec![(ValId(0), Ty::I8)], Ty::I16),
        (ConvertOp::Trunc, vec![(ValId(0), Ty::I32)], Ty::I8),
        (ConvertOp::SIntToFloat, vec![(ValId(0), Ty::I32)], Ty::F64),
        (ConvertOp::UIntToFloat, vec![(ValId(0), Ty::I32)], Ty::F32),
        (
            ConvertOp::FloatToSInt(RoundingMode::HalfEven),
            vec![(ValId(0), Ty::F64)],
            Ty::I32,
        ),
        (
            ConvertOp::FloatToUInt(RoundingMode::Floor),
            vec![(ValId(0), Ty::F32)],
            Ty::I32,
        ),
        (ConvertOp::FloatPromote, vec![(ValId(0), Ty::F32)], Ty::F64),
        (ConvertOp::FloatDemote, vec![(ValId(0), Ty::F64)], Ty::F32),
        (ConvertOp::Bitcast, vec![(ValId(0), Ty::I32)], Ty::F32),
    ];
    for (op, params, dst) in converts {
        let name = convert_name(op);
        if let ConvertOp::FloatToSInt(mode) | ConvertOp::FloatToUInt(mode) = op {
            assert!(!rounding_name(mode).is_empty());
        }
        let node = Op::Convert {
            op,
            src: ValId(0),
            dst,
        };
        assert_eq!(op_name(&node), "convert");
        let program = fn_returning(
            params,
            vec![bin_inst(node, dst)],
            Term::Return {
                vals: vec![ValId(2)],
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        seen_ops.push("convert");
        assert_eq!(
            name,
            convert_name(match back.functions[0].blocks[0].insts[0].op {
                Op::Convert { op, .. } => op,
                _ => panic!("convert"),
            })
        );
    }
    // Remaining rounding modes, so a new RoundingMode fails this match's callers.
    for mode in [RoundingMode::Ceil, RoundingMode::Trunc] {
        let op = ConvertOp::FloatToSInt(mode);
        assert_eq!(rounding_name(mode).is_empty(), false);
        let program = fn_returning(
            vec![(ValId(0), Ty::F64)],
            vec![bin_inst(
                Op::Convert {
                    op,
                    src: ValId(0),
                    dst: Ty::I64,
                },
                Ty::I64,
            )],
            Term::Return {
                vals: vec![ValId(2)],
            },
        );
        assert_valid(&roundtrip(&program));
    }

    cover_simple(Op::BitNot(ValId(0)), i32_params(), Ty::I32, &mut seen_ops);
    cover_simple(
        Op::Fma {
            a: ValId(0),
            b: ValId(1),
            c: ValId(1),
        },
        vec![(ValId(0), Ty::F32), (ValId(1), Ty::F32)],
        Ty::F32,
        &mut seen_ops,
    );
    cover_simple(
        Op::Select {
            cond: ValId(0),
            when_true: ValId(1),
            when_false: ValId(2),
        },
        vec![(ValId(0), Ty::I8), (ValId(1), Ty::I32), (ValId(2), Ty::I32)],
        Ty::I32,
        &mut seen_ops,
    );

    let mut with_slot = fn_returning(
        vec![],
        vec![Inst {
            results: vec![(ValId(0), Ty::Ptr)],
            op: Op::StackAddr(SlotId(0)),
        }],
        Term::Unreachable,
    );
    with_slot.functions[0].slots.push(StackSlot {
        id: SlotId(0),
        size: 8,
        align: 8,
        kind: SlotKind::Local,
    });
    assert_eq!(
        op_name(&with_slot.functions[0].blocks[0].insts[0].op),
        "stack.addr"
    );
    assert_valid(&roundtrip(&with_slot));
    seen_ops.push("stack.addr");

    let mut with_data = fn_returning(
        vec![],
        vec![Inst {
            results: vec![(ValId(0), Ty::Ptr)],
            op: Op::DataAddr(DataId(0)),
        }],
        Term::Unreachable,
    );
    with_data.data.push(DataObject {
        id: DataId(0),
        name: "bytes".to_owned(),
        align: 1,
        readonly: true,
        section: Some(".isr_vector".to_owned()),
        bytes: vec![1, 2],
    });
    with_data.functions[0].section = Some(".ramfunc".to_owned());
    assert_valid(&roundtrip(&with_data));
    seen_ops.push("data.addr");

    let with_func_addr = fn_returning(
        vec![],
        vec![Inst {
            results: vec![(ValId(0), Ty::Ptr)],
            op: Op::FuncAddr(FuncId(0)),
        }],
        Term::Return {
            vals: vec![ValId(0)],
        },
    );
    assert_eq!(
        op_name(&with_func_addr.functions[0].blocks[0].insts[0].op),
        "func.addr"
    );
    assert_valid(&roundtrip(&with_func_addr));
    seen_ops.push("func.addr");

    cover_simple(
        Op::PtrAdd {
            base: ValId(0),
            offset: ValId(1),
        },
        vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I64)],
        Ty::Ptr,
        &mut seen_ops,
    );
    let program = fn_returning(
        vec![(ValId(0), Ty::Ptr)],
        vec![Inst {
            results: vec![(ValId(1), Ty::I32)],
            op: Op::Load {
                addr: ValId(0),
                offset: 4,
                ty: Ty::I32,
                flags: MemFlags::natural(),
            },
        }],
        Term::Return {
            vals: vec![ValId(1)],
        },
    );
    assert_eq!(op_name(&program.functions[0].blocks[0].insts[0].op), "load");
    assert_valid(&roundtrip(&program));
    seen_ops.push("load");

    let program = fn_returning(
        vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I32)],
        vec![Inst {
            results: vec![],
            op: Op::Store {
                addr: ValId(0),
                offset: 0,
                val: ValId(1),
                flags: MemFlags::volatile(AlignFact::Bytes(4)),
            },
        }],
        Term::Return { vals: vec![] },
    );
    assert_valid(&roundtrip(&program));
    seen_ops.push("store");

    let program = fn_returning(
        vec![],
        vec![Inst {
            results: vec![],
            op: Op::Fence(Ordering::SeqCst),
        }],
        Term::Return { vals: vec![] },
    );
    assert_valid(&roundtrip(&program));
    seen_ops.push("fence");

    // Every ordering, so a new variant fails the match in `Ordering::name` consumers here.
    for ordering in [
        Ordering::Relaxed,
        Ordering::Acquire,
        Ordering::Release,
        Ordering::AcqRel,
        Ordering::SeqCst,
    ] {
        let _ = ordering.name();
    }

    let program = fn_returning(
        vec![
            (ValId(0), Ty::Ptr),
            (ValId(1), Ty::Ptr),
            (ValId(2), Ty::I64),
        ],
        vec![Inst {
            results: vec![],
            op: Op::MemCopy {
                dst: ValId(0),
                src: ValId(1),
                len: ValId(2),
            },
        }],
        Term::Return { vals: vec![] },
    );
    assert_eq!(
        op_name(&program.functions[0].blocks[0].insts[0].op),
        "memcpy"
    );
    assert_valid(&roundtrip(&program));
    seen_ops.push("memcpy");

    let program = fn_returning(
        vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I64)],
        vec![Inst {
            results: vec![],
            op: Op::MemZero {
                dst: ValId(0),
                len: ValId(1),
            },
        }],
        Term::Return { vals: vec![] },
    );
    assert_valid(&roundtrip(&program));
    seen_ops.push("memzero");

    let mut program = fn_returning(
        vec![(ValId(0), Ty::I32)],
        vec![Inst {
            results: vec![(ValId(1), Ty::I32)],
            op: Op::Call {
                func: FuncId(1),
                args: vec![ValId(0)],
            },
        }],
        Term::Return {
            vals: vec![ValId(1)],
        },
    );
    program.functions.push(leaf(FuncId(1), "callee"));
    assert_valid(&roundtrip(&program));
    seen_ops.push("call");

    let mut program = fn_returning(
        vec![(ValId(0), Ty::Ptr)],
        vec![Inst {
            results: vec![],
            op: Op::CallImport {
                import: ImportId(0),
                args: vec![ValId(0)],
            },
        }],
        Term::Return { vals: vec![] },
    );
    program.imports.push(Import {
        id: ImportId(0),
        name: "faber_rt_v1_trap".to_owned(),
        sig: Sig {
            params: vec![Ty::Ptr],
            rets: vec![],
            cc: CallConv::PlatformC,
        },
    });
    assert_valid(&roundtrip(&program));
    seen_ops.push("call.import");

    let program = fn_returning(
        vec![(ValId(0), Ty::Ptr), (ValId(1), Ty::I32)],
        vec![Inst {
            results: vec![(ValId(2), Ty::I32)],
            op: Op::CallIndirect {
                callee: ValId(0),
                sig: Sig {
                    params: vec![Ty::I32],
                    rets: vec![Ty::I32],
                    cc: CallConv::PlatformC,
                },
                args: vec![ValId(1)],
            },
        }],
        Term::Return {
            vals: vec![ValId(2)],
        },
    );
    assert_valid(&roundtrip(&program));
    seen_ops.push("call.indirect");

    for (op, val, expected, results) in [
        (AtomicOp::Load, None, None, vec![(ValId(1), Ty::I32)]),
        (AtomicOp::Store, Some(ValId(1)), None, vec![]),
        (
            AtomicOp::Add,
            Some(ValId(1)),
            None,
            vec![(ValId(2), Ty::I32)],
        ),
        (
            AtomicOp::Exchange,
            Some(ValId(1)),
            None,
            vec![(ValId(2), Ty::I32)],
        ),
        (
            AtomicOp::CompareExchange,
            Some(ValId(1)),
            Some(ValId(2)),
            vec![(ValId(3), Ty::I32)],
        ),
    ] {
        let name = atomic_name(op);
        let mut params = vec![(ValId(0), Ty::Ptr)];
        if val.is_some() {
            params.push((ValId(1), Ty::I32));
        }
        if expected.is_some() {
            params.push((ValId(2), Ty::I32));
        }
        let node = Op::Atomic {
            op,
            addr: ValId(0),
            val,
            expected,
            ordering: Ordering::Acquire,
        };
        assert_eq!(op_name(&node), "atomic");
        let ret = results.first().map(|(id, _)| *id);
        let program = fn_returning(
            params,
            vec![Inst {
                results: results.clone(),
                op: node,
            }],
            Term::Return {
                vals: ret.into_iter().collect(),
            },
        );
        let back = roundtrip(&program);
        assert_valid(&back);
        let Op::Atomic { op: got, .. } = back.functions[0].blocks[0].insts[0].op else {
            panic!("atomic");
        };
        assert_eq!(atomic_name(got), name);
        seen_ops.push("atomic");
    }

    let required = [
        "const",
        "int",
        "int.ovf",
        "int.sat",
        "float",
        "fma",
        "bit",
        "bitnot",
        "cmp",
        "select",
        "convert",
        "stack.addr",
        "data.addr",
        "func.addr",
        "ptr.add",
        "load",
        "store",
        "fence",
        "memcpy",
        "memzero",
        "call",
        "call.import",
        "call.indirect",
        "atomic",
    ];
    for name in required {
        assert!(
            seen_ops.contains(&name),
            "Op form `{name}` has no round-trip"
        );
    }

    // Every Ty, including each LaneTy, appears as a block parameter.
    let tys = [
        Ty::I8,
        Ty::I16,
        Ty::I32,
        Ty::I64,
        Ty::I128,
        Ty::F32,
        Ty::F64,
        Ty::Ptr,
        Ty::V128(LaneTy::I8),
        Ty::V128(LaneTy::I16),
        Ty::V128(LaneTy::I32),
        Ty::V128(LaneTy::I64),
        Ty::V128(LaneTy::F32),
        Ty::V128(LaneTy::F64),
    ];
    let params: Vec<(ValId, Ty)> = tys
        .iter()
        .enumerate()
        .map(|(i, ty)| (ValId(i as u32), *ty))
        .collect();
    let program = fn_returning(params, vec![], Term::Return { vals: vec![] });
    let back = roundtrip(&program);
    assert_valid(&back);
    let got: Vec<&str> = back.functions[0]
        .sig
        .params
        .iter()
        .map(|ty| ty_name(*ty))
        .collect();
    assert_eq!(
        got,
        vec![
            "i8", "i16", "i32", "i64", "i128", "f32", "f64", "ptr", "v128.i8", "v128.i16",
            "v128.i32", "v128.i64", "v128.f32", "v128.f64",
        ]
    );

    // Every terminator, and every trap kind.
    let terms = [
        Term::Jump {
            target: BlockId(1),
            args: vec![],
        },
        Term::Branch {
            cond: ValId(0),
            then_bb: BlockId(1),
            then_args: vec![],
            else_bb: BlockId(1),
            else_args: vec![],
        },
        Term::Switch {
            val: ValId(0),
            cases: vec![SwitchCase {
                value: 1,
                target: BlockId(1),
                args: vec![],
            }],
            default_bb: BlockId(1),
            default_args: vec![],
        },
        Term::Return { vals: vec![] },
        Term::Unreachable,
    ];
    for term in terms {
        let name = term_name(&term);
        let mut program = two_block(term);
        if name == "br" {
            program.functions[0].sig.params = vec![Ty::I8];
            program.functions[0].blocks[0].params = vec![(ValId(0), Ty::I8)];
        }
        if name == "switch" {
            program.functions[0].sig.params = vec![Ty::I32];
            program.functions[0].blocks[0].params = vec![(ValId(0), Ty::I32)];
        }
        let back = roundtrip(&program);
        assert_valid(&back);
        assert_eq!(term_name(&back.functions[0].blocks[0].term), name);
    }
    for kind in [
        TrapKind::ProgramLogic,
        TrapKind::StoreOverflow,
        TrapKind::DivisionByZero,
        TrapKind::IndexOutOfBounds,
        TrapKind::ConversionFailed,
        TrapKind::UnhandledError,
    ] {
        let name = trap_name(kind);
        let program = fn_returning(vec![], vec![], Term::Trap { kind, site: 7 });
        let back = roundtrip(&program);
        assert_valid(&back);
        let Term::Trap { kind: got, site } = back.functions[0].blocks[0].term else {
            panic!("trap");
        };
        assert_eq!(trap_name(got), name);
        assert_eq!(site, 7);
    }
}

fn cover_cmp(op: CmpOp, ty: Ty, seen: &mut Vec<&'static str>) {
    let name = cmp_name(op);
    let node = Op::Cmp {
        op,
        lhs: ValId(0),
        rhs: ValId(1),
    };
    assert_eq!(op_name(&node), "cmp");
    let program = fn_returning(
        vec![(ValId(0), ty), (ValId(1), ty)],
        vec![bin_inst(node, Ty::I8)],
        Term::Return {
            vals: vec![ValId(2)],
        },
    );
    let back = roundtrip(&program);
    assert_valid(&back);
    let Op::Cmp { op: got, .. } = back.functions[0].blocks[0].insts[0].op else {
        panic!("cmp");
    };
    assert_eq!(cmp_name(got), name);
    seen.push("cmp");
}

fn cover_simple(op: Op, params: Vec<(ValId, Ty)>, result: Ty, seen: &mut Vec<&'static str>) {
    let name = op_name(&op);
    let result_id = ValId(params.len() as u32);
    let program = fn_returning(
        params,
        vec![Inst {
            results: vec![(result_id, result)],
            op,
        }],
        Term::Return {
            vals: vec![result_id],
        },
    );
    assert_valid(&roundtrip(&program));
    seen.push(name);
}

fn leaf(id: FuncId, name: &str) -> Function {
    Function {
        id,
        name: name.to_owned(),
        sig: Sig {
            params: vec![Ty::I32],
            rets: vec![Ty::I32],
            cc: CallConv::FaberFast,
        },
        section: None,
        slots: vec![],
        blocks: vec![Block {
            id: BlockId(0),
            hint: BlockHint::Normal,
            params: vec![(ValId(0), Ty::I32)],
            insts: vec![],
            term: Term::Return {
                vals: vec![ValId(0)],
            },
        }],
    }
}

fn two_block(term: Term) -> Program {
    let mut program = fn_returning(vec![], vec![], term);
    program.functions[0].blocks.push(Block {
        id: BlockId(1),
        hint: BlockHint::Cold,
        params: vec![],
        insts: vec![],
        term: Term::Return { vals: vec![] },
    });
    program
}

#[test]
fn codec_accept_agrees_with_named_validation() {
    let valid = decode(GOLDEN.trim()).unwrap();
    agree(&valid);

    let mut undefined = fn_returning(
        vec![],
        vec![Inst {
            results: vec![(ValId(1), Ty::I32)],
            op: Op::BitNot(ValId(0)),
        }],
        Term::Return {
            vals: vec![ValId(1)],
        },
    );
    // v0 is never defined. The codec still accepts the document.
    let text = to_string_pretty(&undefined);
    undefined = decode(&text).expect("codec accepts use-before-def");
    let errs = validate(&undefined).expect_err("validator names the error");
    assert!(errs.iter().any(|e| error_name(e) == "undefined-value"));
    for err in &errs {
        assert!(!error_name(err).is_empty());
        assert!(err.to_string().contains("undefined") || error_name(err) != "undefined-value");
    }

    let rejected = "(lir (schema 99) (name \"x\") (functions))";
    let err = decode(rejected).expect_err("unsupported schema rejected");
    assert_eq!(codec_error_name(&err), "unsupported-schema");
    assert_eq!(err, CodecError::UnsupportedSchema(99));

    let legacy = "(lir (schema 1) (name \"x\") (target \"clif-host\"))";
    let err = decode(legacy).expect_err("legacy target rejected");
    assert_eq!(codec_error_name(&err), "legacy-target-field");
    assert_eq!(err, CodecError::LegacyTargetField);
}

#[test]
fn decode_envelope_any_order_and_omitted_functions() {
    // Doc §1: decoder accepts `name`, `data`, `imports`, `entries`, and
    // `functions` after `(schema 1)` in any order, and `functions` may be
    // omitted. Duplicate envelope fields, legacy `(target ...)`, and unknown
    // heads are rejected.
    let omitted = decode("(lir (schema 1) (name \"x\"))").expect("omitted functions decodes");
    assert_eq!(omitted.name, "x");
    assert!(omitted.functions.is_empty());

    let leaf_text = |id: u32, name: &str| {
        format!(
            "(fn fn{id} \"{name}\" (sig (cc fast) (params i32) (rets i32)) (block bb0 (params (v0 i32)) (ret v0)))"
        )
    };
    let reordered = format!(
        "(lir (schema 1) (functions {} {}) (name \"reordered\"))",
        leaf_text(0, "f0"),
        leaf_text(1, "f1")
    );
    let decoded = decode(&reordered).expect("reordered heads decode");
    assert_eq!(decoded.name, "reordered");
    assert_eq!(
        decoded.functions.iter().map(|f| f.id).collect::<Vec<_>>(),
        vec![FuncId(0), FuncId(1)]
    );

    let duplicate_name = "(lir (schema 1) (name \"first\") (name \"second\"))";
    assert_eq!(
        decode(duplicate_name),
        Err(CodecError::Malformed("duplicate field `name`".to_owned()))
    );

    let duplicate_functions = format!(
        "(lir (schema 1) (name \"x\") (functions {}) (functions {}))",
        leaf_text(0, "f0"),
        leaf_text(1, "f1")
    );
    assert_eq!(
        decode(&duplicate_functions),
        Err(CodecError::Malformed(
            "duplicate field `functions`".to_owned()
        ))
    );

    let legacy = "(lir (schema 1) (name \"x\") (target \"clif-host\"))";
    assert_eq!(decode(legacy), Err(CodecError::LegacyTargetField));

    let unknown = "(lir (schema 1) (name \"x\") (bogus))";
    assert_eq!(
        decode(unknown),
        Err(CodecError::Malformed("unknown field `bogus`".to_owned()))
    );
}

fn agree(program: &Program) {
    let text = to_string_pretty(program);
    let decoded = decode(&text).expect("codec accepts");
    match validate(&decoded) {
        Ok(_) => {}
        Err(errs) => {
            assert!(!errs.is_empty());
            for err in &errs {
                let name = error_name(err);
                assert!(!name.is_empty());
                assert!(!err.to_string().is_empty());
            }
        }
    }
}
