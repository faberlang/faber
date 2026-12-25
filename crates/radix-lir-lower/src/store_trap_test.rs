//! Regression tests for store-overflow cold-path diagnostic preservation (`#899`)
//! and strict separation between `__faber_rt_v1_trap`, typed store-trap imports,
//! and bare `Term::Trap` terminators.

use crate::*;
use radix_abi::{
    SYMBOL_TRAP, SYMBOL_TRAP_FLOAT_STORE, SYMBOL_TRAP_STORE, SYMBOL_TRAP_STORE_WIDE,
    TRAP_KIND_ABORT, TRAP_KIND_PROGRAM_LOGIC,
};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span};
use radix_lir::semantics::Scalar;
use radix_lir::{Import, sexp};
use radix_lir_oracle::{OracleMemory, Outcome, RuntimeHost, run};
use radix_mir::{
    MirBlock, MirConversion, MirConversionFlavor, MirInterner, MirIntrinsic, MirLocal, MirParam,
    MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirTerminator,
    MirValidationContext,
};
use radix_runtime_contract::display::display_fractus;
use radix_runtime_contract::trap::{
    TrapKind as ContractTrapKind, exit_status, text::UNSIGNED_SLOT_NEGATIVE, trap_line,
};
use radix_types::FloatPolicy;

#[derive(Debug, Clone, PartialEq)]
enum CapturedTrap {
    Store {
        value: i64,
        suffix: String,
        unsigned_slot: i8,
        stderr: String,
        exit_code: i32,
    },
    StoreWide {
        value: i128,
        suffix: String,
        unsigned_slot: i8,
        stderr: String,
        exit_code: i32,
    },
    FloatStore {
        value_bits: u64,
        suffix: String,
        stderr: String,
        exit_code: i32,
    },
    Panic {
        message: String,
        kind: i32,
    },
}

struct TrapCaptureHost {
    thread_arena: bool,
    seen_imports: Vec<String>,
    events: Vec<CapturedTrap>,
}

impl Default for TrapCaptureHost {
    fn default() -> Self {
        Self {
            thread_arena: true,
            seen_imports: Vec::new(),
            events: Vec::new(),
        }
    }
}

impl TrapCaptureHost {
    fn read_raw_utf8(mem: &OracleMemory, ptr: u64, len: i64) -> String {
        let len = usize::try_from(len).expect("non-negative suffix len");
        let bytes = mem.read(ptr, len).expect("read raw utf8 suffix");
        String::from_utf8(bytes.to_vec()).expect("valid utf8 suffix")
    }

    fn read_len_prefixed_utf8(mem: &OracleMemory, ptr: u64) -> String {
        let len_bytes = mem.read(ptr, 8).expect("read text len");
        let len = i64::from_le_bytes(len_bytes.try_into().expect("8 bytes"));
        let raw = mem
            .read(ptr + 8, usize::try_from(len).expect("non-negative len"))
            .expect("read text payload");
        String::from_utf8(raw.to_vec()).expect("valid utf8 text")
    }
}

impl RuntimeHost for TrapCaptureHost {
    fn call_import(
        &mut self,
        import: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        self.seen_imports.push(import.name.clone());
        let args = if self.thread_arena {
            assert!(
                matches!(args.first(), Some(Scalar::Ptr(_))),
                "thread_arena import `{}` missing leading Ptr arena arg: {args:?}",
                import.name
            );
            &args[1..]
        } else {
            args
        };
        let program_logic_exit = exit_status(ContractTrapKind::ProgramLogic);
        match import.name.as_str() {
            SYMBOL_TRAP_STORE => {
                let [
                    Scalar::I64(value),
                    Scalar::Ptr(ptr),
                    Scalar::I64(len),
                    Scalar::I8(unsigned_slot),
                ] = args
                else {
                    panic!("unexpected args for {SYMBOL_TRAP_STORE}: {args:?}");
                };
                let suffix = Self::read_raw_utf8(mem, *ptr, *len);
                // Mirror runtime/clif/src/lib.rs::__faber_clif_v1_trap_store exactly.
                let mut message = format!("{value}{suffix}");
                if *value < 0 && *unsigned_slot != 0 {
                    message.push_str(UNSIGNED_SLOT_NEGATIVE);
                }
                self.events.push(CapturedTrap::Store {
                    value: *value,
                    suffix,
                    unsigned_slot: *unsigned_slot,
                    stderr: trap_line(&message),
                    exit_code: program_logic_exit,
                });
                Ok(None)
            }
            SYMBOL_TRAP_STORE_WIDE => {
                let [
                    Scalar::I64(low),
                    Scalar::I64(high),
                    Scalar::Ptr(ptr),
                    Scalar::I64(len),
                    Scalar::I8(unsigned_slot),
                ] = args
                else {
                    panic!("unexpected args for {SYMBOL_TRAP_STORE_WIDE}: {args:?}");
                };
                let suffix = Self::read_raw_utf8(mem, *ptr, *len);
                let value = (i128::from(*high) << 64) | i128::from(low.cast_unsigned());
                // Mirror runtime/clif/src/lib.rs::__faber_clif_v1_trap_store_wide exactly.
                let mut message = format!("{value}{suffix}");
                if value < 0 && *unsigned_slot != 0 {
                    message.push_str(UNSIGNED_SLOT_NEGATIVE);
                }
                self.events.push(CapturedTrap::StoreWide {
                    value,
                    suffix,
                    unsigned_slot: *unsigned_slot,
                    stderr: trap_line(&message),
                    exit_code: program_logic_exit,
                });
                Ok(None)
            }
            SYMBOL_TRAP_FLOAT_STORE => {
                let [Scalar::F64(value), Scalar::Ptr(ptr), Scalar::I64(len)] = args else {
                    panic!("unexpected args for {SYMBOL_TRAP_FLOAT_STORE}: {args:?}");
                };
                let suffix = Self::read_raw_utf8(mem, *ptr, *len);
                // Mirror runtime/clif/src/lib.rs::__faber_clif_v1_trap_float_store exactly.
                let message = format!("{}{suffix}", display_fractus(*value));
                self.events.push(CapturedTrap::FloatStore {
                    value_bits: value.to_bits(),
                    suffix,
                    stderr: trap_line(&message),
                    exit_code: program_logic_exit,
                });
                Ok(None)
            }
            radix_abi::SYMBOL_MATH_F64 => {
                let (op, x) = match args {
                    [Scalar::I32(op), Scalar::F64(x)] | [_, Scalar::I32(op), Scalar::F64(x)] => {
                        (*op, *x)
                    }
                    _ => panic!("unexpected args for math_f64: {args:?}"),
                };
                let r = match op {
                    23 => x.floor(),
                    24 => x.ceil(),
                    25 => x.round_ties_even(),
                    26 => x.trunc(),
                    _ => panic!("unexpected math_f64 op {op}"),
                };
                Ok(Some(Scalar::F64(r)))
            }
            SYMBOL_TRAP => {
                let [Scalar::Ptr(ptr), Scalar::I32(kind)] = args else {
                    panic!("unexpected args for {SYMBOL_TRAP}: {args:?}");
                };
                let message = Self::read_len_prefixed_utf8(mem, *ptr);
                self.events.push(CapturedTrap::Panic {
                    message,
                    kind: *kind,
                });
                Ok(None)
            }
            other => panic!("unexpected runtime import `{other}`"),
        }
    }
}

fn store_convert_program(
    interner: &mut Interner,
    src_ty: MirType,
    dst_ty: MirType,
    slot_name: &str,
) -> MirProgram {
    let slot = interner.intern(slot_name);
    let span = Span::default();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: src_ty,
                mode: MirParamMode::Owned,
                span,
            }],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: src_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: Some(slot),
                    ty: dst_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: Some(HirStoreSite {
                                    kind: HirStoreKind::Declaration,
                                    slot: Some(slot),
                                    inferred_from: None,
                                    inferred_text: None,
                                }),
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: src_ty,
                                target_ty: dst_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: dst_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: dst_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    }
}

fn lower_and_validate(
    types: &TypeTable,
    interner: &Interner,
    program: MirProgram,
    config: LowerConfig,
) -> Program {
    let mut ctx = MirValidationContext::new(types);
    ctx.interner = MirInterner::Borrowed(interner);
    let mir = ValidatedMir::new(program, ctx).expect("valid MIR");
    let lir = lower_program_with_config(&mir, config).expect("lower MIR to LIR");
    let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("roundtrip sexp");
    validate(&decoded).expect("validate LIR");
    lir
}

#[test]
fn renamed_narrowing_locals_produce_distinct_diagnostic_payloads_matching_clif() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));

    let mut interner_z = Interner::new();
    let prog_z = store_convert_program(&mut interner_z, int_ty, u8_ty, "z");
    let lir_z = lower_and_validate(&types, &interner_z, prog_z, LowerConfig::default());

    let mut interner_other = Interner::new();
    let prog_other = store_convert_program(&mut interner_other, int_ty, u8_ty, "other");
    let lir_other = lower_and_validate(&types, &interner_other, prog_other, LowerConfig::default());

    let sexp_z = sexp::format_section(&lir_z);
    let sexp_other = sexp::format_section(&lir_other);
    assert_ne!(
        sexp_z, sexp_other,
        "renaming narrowing local must produce distinct LIR diagnostic payloads"
    );
    assert!(
        sexp_z.contains(SYMBOL_TRAP_STORE),
        "expected {SYMBOL_TRAP_STORE} import in LIR:\n{sexp_z}"
    );
    assert!(
        !lir_z.imports.iter().any(|imp| imp.name == SYMBOL_TRAP),
        "store overflow must not reuse {SYMBOL_TRAP}"
    );

    let suffix_z = " does not fit in `u8` (declaration of `z`) (integer overflow)";
    let suffix_other = " does not fit in `u8` (declaration of `other`) (integer overflow)";
    assert!(
        lir_z
            .data
            .iter()
            .any(|obj| obj.bytes == suffix_z.as_bytes()),
        "missing raw UTF-8 suffix for `z` in {:?}",
        lir_z.data
    );
    assert!(
        lir_other
            .data
            .iter()
            .any(|obj| obj.bytes == suffix_other.as_bytes()),
        "missing raw UTF-8 suffix for `other` in {:?}",
        lir_other.data
    );

    let checked_z = validate(&lir_z).expect("validate z");
    let checked_other = validate(&lir_other).expect("validate other");

    let mut host_z = TrapCaptureHost::default();
    let out_z = run(
        &checked_z,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(300)],
        &mut host_z,
    )
    .expect("run z");
    assert_eq!(
        out_z,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert_eq!(
        host_z.events,
        vec![CapturedTrap::Store {
            value: 300,
            suffix: suffix_z.to_owned(),
            unsigned_slot: 1,
            stderr: "error: 300 does not fit in `u8` (declaration of `z`) (integer overflow)"
                .to_owned(),
            exit_code: 70,
        }]
    );

    let mut host_other = TrapCaptureHost::default();
    let out_other = run(
        &checked_other,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(300)],
        &mut host_other,
    )
    .expect("run other");
    assert_eq!(
        out_other,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert_eq!(
        host_other.events,
        vec![CapturedTrap::Store {
            value: 300,
            suffix: suffix_other.to_owned(),
            unsigned_slot: 1,
            stderr: "error: 300 does not fit in `u8` (declaration of `other`) (integer overflow)"
                .to_owned(),
            exit_code: 70,
        }]
    );

    // Valid in-range value takes the hot path with zero runtime import calls.
    let mut ok_host = TrapCaptureHost::default();
    assert_eq!(
        run(
            &checked_z,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(42)],
            &mut ok_host,
        )
        .expect("run ok"),
        Outcome::Returned(vec![Scalar::I8(42)])
    );
    assert!(ok_host.seen_imports.is_empty());
}

#[test]
fn store_trap_import_respects_thread_arena_config() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let mut interner = Interner::new();
    let prog = store_convert_program(&mut interner, int_ty, u8_ty, "cell");
    let lir = lower_and_validate(
        &types,
        &interner,
        prog,
        LowerConfig {
            thread_arena: true,
            ..LowerConfig::default()
        },
    );

    let import = lir
        .imports
        .iter()
        .find(|imp| imp.name == SYMBOL_TRAP_STORE)
        .expect("trap_store import present");
    assert_eq!(
        import.sig.params,
        vec![Ty::Ptr, Ty::I64, Ty::Ptr, Ty::I64, Ty::I8]
    );

    let checked = validate(&lir).expect("validate");
    let mut host = TrapCaptureHost {
        thread_arena: true,
        ..TrapCaptureHost::default()
    };
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0x1234), Scalar::I64(300)],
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
        host.events,
        vec![CapturedTrap::Store {
            value: 300,
            suffix: " does not fit in `u8` (declaration of `cell`) (integer overflow)".to_owned(),
            unsigned_slot: 1,
            stderr: "error: 300 does not fit in `u8` (declaration of `cell`) (integer overflow)"
                .to_owned(),
            exit_code: 70,
        }]
    );
}

#[test]
fn negative_value_into_unsigned_slot_preserves_signed_value_and_unsigned_flag() {
    let mut types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));

    // Narrowing i64 -> u8 with -1.
    let mut interner = Interner::new();
    let prog = store_convert_program(&mut interner, int_ty, u8_ty, "neg");
    let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate");
    let mut host = TrapCaptureHost::default();
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(-1)],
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
        host.events,
        vec![CapturedTrap::Store {
            value: -1,
            suffix: " does not fit in `u8` (declaration of `neg`) (integer overflow)".to_owned(),
            unsigned_slot: 1,
            stderr: "error: -1 does not fit in `u8` (declaration of `neg`) (integer overflow) (a negative value cannot be stored in an unsigned slot)".to_owned(),
            exit_code: 70,
        }]
    );

    // Widening i8 -> u64 with -5 must sign-extend to -5 (not zero-extend to 251).
    let mut interner = Interner::new();
    let prog = store_convert_program(&mut interner, i8_ty, u64_ty, "big");
    let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate");
    let mut host = TrapCaptureHost::default();
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I8(-5)],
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
        host.events,
        vec![CapturedTrap::Store {
            value: -5,
            suffix: " does not fit in `u64` (declaration of `big`) (integer overflow)".to_owned(),
            unsigned_slot: 1,
            stderr: "error: -5 does not fit in `u64` (declaration of `big`) (integer overflow) (a negative value cannot be stored in an unsigned slot)".to_owned(),
            exit_code: 70,
        }]
    );

    // Same-carrier u8 -> i8 with 200 must zero-extend to 200 (not sign-extend to -56).
    let mut interner = Interner::new();
    let prog = store_convert_program(&mut interner, u8_ty, i8_ty, "signed_byte");
    let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate");
    let mut host = TrapCaptureHost::default();
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I8(200u8 as i8)],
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
        host.events,
        vec![CapturedTrap::Store {
            value: 200,
            suffix: " does not fit in `i8` (declaration of `signed_byte`) (integer overflow)"
                .to_owned(),
            unsigned_slot: 0,
            stderr:
                "error: 200 does not fit in `i8` (declaration of `signed_byte`) (integer overflow)"
                    .to_owned(),
            exit_code: 70,
        }]
    );
}

#[test]
fn wide_and_unsigned_64_overflow_use_trap_store_wide() {
    let mut types = TypeTable::new();
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));

    // Unsigned u64::MAX -> u8 must route through trap_store_wide so it renders 18446744073709551615.
    let mut interner = Interner::new();
    let prog = store_convert_program(&mut interner, u64_ty, u8_ty, "narrow_u");
    let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate");
    let mut host = TrapCaptureHost::default();
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(u64::MAX.cast_signed())],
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
    assert_eq!(host.seen_imports, vec![SYMBOL_TRAP_STORE_WIDE]);
    assert_eq!(
        host.events,
        vec![CapturedTrap::StoreWide {
            value: i128::from(u64::MAX),
            suffix: " does not fit in `u8` (declaration of `narrow_u`) (integer overflow)"
                .to_owned(),
            unsigned_slot: 1,
            stderr: format!(
                "error: {} does not fit in `u8` (declaration of `narrow_u`) (integer overflow)",
                u64::MAX
            ),
            exit_code: 70,
        }]
    );

    // Wide i128 (-1) -> u8 routes through trap_store_wide and preserves unsigned negative note.
    let mut interner = Interner::new();
    let prog = store_convert_program(&mut interner, i128_ty, u8_ty, "narrow_w");
    let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate");
    let mut host = TrapCaptureHost::default();
    let out = run(
        &checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I128(-1)],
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
    assert_eq!(host.seen_imports, vec![SYMBOL_TRAP_STORE_WIDE]);
    assert_eq!(
        host.events,
        vec![CapturedTrap::StoreWide {
            value: -1,
            suffix: " does not fit in `u8` (declaration of `narrow_w`) (integer overflow)"
                .to_owned(),
            unsigned_slot: 1,
            stderr: "error: -1 does not fit in `u8` (declaration of `narrow_w`) (integer overflow) (a negative value cannot be stored in an unsigned slot)".to_owned(),
            exit_code: 70,
        }]
    );
}

#[test]
fn float_store_overflow_uses_trap_float_store_with_clif_suffix() {
    let mut types = TypeTable::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let trap_f32 = MirType::semantic(
        types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32)),
    );
    let mut interner = Interner::new();
    let prog = store_convert_program(&mut interner, f64_ty, trap_f32, "fx");
    let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate");

    // Finite value in f32 range takes the hot path without calling any runtime import.
    let mut ok_host = TrapCaptureHost::default();
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(1.5)],
            &mut ok_host,
        )
        .expect("ok"),
        Outcome::Returned(vec![Scalar::F32(1.5)])
    );
    assert!(ok_host.seen_imports.is_empty());

    // Overflowing f64 -> trapping<f32> passes pre-rounding f64 and suffix without "(integer overflow)".
    let expected_suffix = " does not fit in `f32` (declaration of `fx`)";
    for bad in [1.0e40_f64, -1.0e40_f64, f64::INFINITY, f64::NAN] {
        let mut host = TrapCaptureHost::default();
        let out = run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(bad)],
            &mut host,
        )
        .expect("trap");
        assert_eq!(
            out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                site: 0,
            }
        );
        assert_eq!(host.seen_imports, vec![SYMBOL_TRAP_FLOAT_STORE]);
        assert_eq!(
            host.events,
            vec![CapturedTrap::FloatStore {
                value_bits: bad.to_bits(),
                suffix: expected_suffix.to_owned(),
                stderr: trap_line(&format!("{}{expected_suffix}", display_fractus(bad))),
                exit_code: 70,
            }]
        );
    }

    // Without a store site, an explicit trapping float conversion lowers and traps with
    // `TrapKind::ConversionFailed` on non-finite / overflowing values rather than refusing.
    let mut no_store_prog = store_convert_program(&mut interner, f64_ty, trap_f32, "fx");
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut no_store_prog.functions[0].blocks[0].statements[0].kind
        && let MirIntrinsic::Convert(conv) = &mut call.intrinsic
    {
        conv.store = None;
    }
    let no_store_lir = lower_and_validate(&types, &interner, no_store_prog, LowerConfig::default());
    let no_store_checked = validate(&no_store_lir).expect("validate no-store trapping float");
    let mut no_store_host = TrapCaptureHost::default();
    assert_eq!(
        run(
            &no_store_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(1.5)],
            &mut no_store_host
        )
        .expect("no-store ok"),
        Outcome::Returned(vec![Scalar::F32(1.5)])
    );
    for bad in [1.0e40_f64, -1.0e40_f64, f64::INFINITY, f64::NAN] {
        let mut h = TrapCaptureHost::default();
        assert_eq!(
            run(
                &no_store_checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(bad)],
                &mut h
            )
            .expect("no-store trap"),
            Outcome::Trapped {
                kind: TrapKind::ConversionFailed,
                site: 0,
            }
        );
    }
}

#[test]
fn division_by_zero_panic_abort_and_store_traps_are_strictly_distinct() {
    let symbols = [
        SYMBOL_TRAP,
        SYMBOL_TRAP_STORE,
        SYMBOL_TRAP_STORE_WIDE,
        SYMBOL_TRAP_FLOAT_STORE,
    ];
    for i in 0..symbols.len() {
        for j in (i + 1)..symbols.len() {
            assert_ne!(
                symbols[i], symbols[j],
                "trap runtime symbols must not overlap"
            );
        }
    }

    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let never_ty = MirType::semantic(types.primitive(Primitive::Never));
    let span = Span::default();

    // Division by zero uses bare Term::Trap(DivisionByZero) with zero runtime imports.
    let div_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: int_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: MirLocalId(1),
                    name: None,
                    ty: int_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: int_ty,
                    mutable: false,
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
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Div,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                }],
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
        }],
    };
    let div_lir = lower_and_validate(&types, &Interner::new(), div_prog, LowerConfig::default());
    assert!(
        div_lir.imports.is_empty(),
        "division by zero must not pull in trap runtime imports: {:?}",
        div_lir.imports
    );
    let div_checked = validate(&div_lir).expect("validate div");
    let mut div_host = TrapCaptureHost::default();
    assert_eq!(
        run(
            &div_checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I64(10), Scalar::I64(0)],
            &mut div_host
        )
        .expect("run div"),
        Outcome::Trapped {
            kind: TrapKind::DivisionByZero,
            site: 0,
        }
    );
    assert!(div_host.seen_imports.is_empty());

    // Panic uses TRAP_KIND_PROGRAM_LOGIC and Abort uses TRAP_KIND_ABORT, never store-trap imports.
    for (intrinsic, expected_kind) in [
        (MirIntrinsic::Panic, TRAP_KIND_PROGRAM_LOGIC),
        (MirIntrinsic::Abort, TRAP_KIND_ABORT),
    ] {
        let mut interner = Interner::new();
        let boom = interner.intern("boom");
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic,
                                args: vec![MirOperand::Constant(MirConstant::String(boom))],
                                return_ty: never_ty,
                            },
                        },
                        span,
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Unreachable,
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
            }],
        };
        let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
        assert_eq!(
            lir.imports
                .iter()
                .map(|i| i.name.as_str())
                .collect::<Vec<_>>(),
            vec![SYMBOL_TRAP]
        );
        let checked = validate(&lir).expect("validate panic");
        let mut host = TrapCaptureHost::default();
        assert_eq!(
            run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run panic"),
            Outcome::Trapped {
                kind: TrapKind::ProgramLogic,
                site: 0,
            }
        );
        assert_eq!(host.seen_imports, vec![SYMBOL_TRAP]);
        assert_eq!(
            host.events,
            vec![CapturedTrap::Panic {
                message: "boom".to_owned(),
                kind: expected_kind,
            }]
        );
    }
}

#[test]
fn exact_message_and_status_traps_for_modular_div_shift_unwrap_abs_and_parse() {
    use radix_abi::{
        SYMBOL_PARSE_STATUS, SYMBOL_TEXT_PARSE_U64_STATUS, SYMBOL_TRAP_CONVERSION_STATUS,
    };
    use radix_mir::MirOptionOp;
    use radix_runtime_contract::trap::text as trap_text;

    struct DiagHost {
        traps: Vec<(String, i32)>,
        statuses: Vec<i32>,
        parse_ok: i8,
        parse_val: u64,
        parse_status: i32,
    }
    impl RuntimeHost for DiagHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            let rest = &args[1..];
            match import.name.as_str() {
                SYMBOL_TRAP => {
                    let [Scalar::Ptr(p), Scalar::I32(k)] = rest else {
                        panic!("bad trap args: {rest:?}");
                    };
                    self.traps
                        .push((TrapCaptureHost::read_len_prefixed_utf8(mem, *p), *k));
                    Ok(None)
                }
                SYMBOL_TRAP_CONVERSION_STATUS => {
                    let [Scalar::I32(st)] = rest else {
                        panic!("bad status trap args: {rest:?}");
                    };
                    self.statuses.push(*st);
                    Ok(None)
                }
                SYMBOL_PARSE_STATUS => Ok(Some(Scalar::I32(self.parse_status))),
                SYMBOL_TEXT_PARSE_U64_STATUS => {
                    let [_, _, Scalar::Ptr(out)] = rest else {
                        panic!("bad parse args: {rest:?}");
                    };
                    if self.parse_ok != 0 {
                        mem.write(*out, &self.parse_val.to_le_bytes())
                            .expect("write parsed");
                    }
                    Ok(Some(Scalar::I8(self.parse_ok)))
                }
                other => panic!("unexpected import {other}"),
            }
        }
    }

    let span = Span::default();
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let i8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8)));
    let u8_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8)));
    let str_ty = MirType::semantic(types.primitive(Primitive::String));
    let opt_i64 = MirType::semantic(types.intern(Type::Option(i64_ty.semantic_id())));
    let w_i64 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I64)));

    // 1. Modular div by zero -> "modular division failed", TRAP_KIND_PROGRAM_LOGIC.
    let mod_div_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: w_i64,
                mutable: true,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Div,
                                lhs: MirOperand::Constant(MirConstant::Int(10)),
                                rhs: MirOperand::Constant(MirConstant::Int(0)),
                            },
                            ty: w_i64,
                            span,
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
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let lir = lower_and_validate(&types, &interner, mod_div_prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate mod div");
    let mut host = DiagHost {
        traps: vec![],
        statuses: vec![],
        parse_ok: 0,
        parse_val: 0,
        parse_status: 0,
    };
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run mod div"),
        Outcome::Trapped {
            kind: TrapKind::DivisionByZero,
            site: 0,
        }
    );
    assert_eq!(
        host.traps,
        vec![(
            trap_text::MODULUS_DIVISION_FAILED.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC
        )]
    );

    // 2. Negative shift count -> "negative shift count", TRAP_KIND_PROGRAM_LOGIC.
    let neg_shift_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: i64_ty,
                mutable: true,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Shl,
                                lhs: MirOperand::Constant(MirConstant::Int(1)),
                                rhs: MirOperand::Constant(MirConstant::Int(-1)),
                            },
                            ty: i64_ty,
                            span,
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
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let lir = lower_and_validate(&types, &interner, neg_shift_prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate shift");
    host.traps.clear();
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run shift"),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0,
        }
    );
    assert_eq!(
        host.traps,
        vec![(
            trap_text::NEGATIVE_SHIFT_COUNT.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC
        )]
    );

    // 3. Option unwrap of none -> "unwrap of none", TRAP_KIND_PROGRAM_LOGIC.
    let unwrap_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: opt_i64,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: i64_ty,
                    mutable: true,
                    span,
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                                ty: opt_i64,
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
                                kind: MirValueKind::Option(MirOptionOp::Unwrap {
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    mode: radix_mir::MirOptionUnwrapMode::Assume,
                                }),
                                ty: i64_ty,
                                span,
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
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let lir = lower_and_validate(&types, &interner, unwrap_prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate unwrap");
    host.traps.clear();
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run unwrap"),
        Outcome::Trapped {
            kind: TrapKind::ProgramLogic,
            site: 0,
        }
    );
    assert_eq!(
        host.traps,
        vec![(
            trap_text::UNWRAP_OF_NIHIL.to_owned(),
            TRAP_KIND_PROGRAM_LOGIC
        )]
    );

    // 4. (-128i8).abs() -> widens before negate so store into i8 traps StoreOverflow.
    let abs_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: i8_ty,
                    mutable: true,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: i8_ty,
                    mutable: true,
                    span,
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(-128),
                                )),
                                ty: i8_ty,
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(
                                    radix_mir::MirCollectionOp::Absolute,
                                ),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: i8_ty,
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
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let lir = lower_and_validate(&types, &interner, abs_prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate abs");
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut host).expect("run abs"),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );

    // 5. text -> u8 parse failure reads parse_status; range failure passes status 2.
    let txt_sym = interner.intern("256");
    let parse_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: u8_ty,
                mutable: true,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(MirConversion {
                                store: None,
                                flavor: MirConversionFlavor::Runtime,
                                source_ty: str_ty,
                                target_ty: u8_ty,
                                params: vec![],
                                recovery: None,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Constant(MirConstant::String(txt_sym))],
                            return_ty: u8_ty,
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
            return_ty: void_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let lir = lower_and_validate(&types, &interner, parse_prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate text parse");

    let mut fail_host = DiagHost {
        traps: vec![],
        statuses: vec![],
        parse_ok: 0,
        parse_val: 0,
        parse_status: 1,
    };
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut fail_host).expect("run parse fail"),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0,
        }
    );
    assert_eq!(fail_host.statuses, vec![1]);

    let mut range_host = DiagHost {
        traps: vec![],
        statuses: vec![],
        parse_ok: 1,
        parse_val: 256,
        parse_status: 0,
    };
    assert_eq!(
        run(&checked, FuncId(0), &[Scalar::Ptr(0)], &mut range_host).expect("run range fail"),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0,
        }
    );
    assert_eq!(range_host.statuses, vec![2]);

    // 6. i128.abs() must not emit a same-width SExt (I128 -> I128) and must validate cleanly.
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));
    let abs_i128_prog = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: i128_ty,
                mode: MirParamMode::Owned,
                span,
            }],
            locals: vec![MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: i128_ty,
                mutable: true,
                span,
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(
                                radix_mir::MirCollectionOp::Absolute,
                            ),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                            return_ty: i128_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: i128_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    };
    let lir = lower_and_validate(&types, &interner, abs_i128_prog, LowerConfig::default());
    let checked = validate(&lir).expect("validate i128 abs");
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I128(-42)],
            &mut host
        )
        .expect("run i128 abs"),
        Outcome::Returned(vec![Scalar::I128(42)])
    );
    assert_eq!(
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::I128(i128::MIN)],
            &mut host
        )
        .expect("run i128 min abs"),
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
}

#[test]
fn float_neg_preserves_negative_zero() {
    let span = Span::default();
    for (width, is_f32) in [(NumericWidth::F64, false), (NumericWidth::F32, true)] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let ty = MirType::semantic(types.sized_numeric(Primitive::Float, width));
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty,
                    mode: MirParamMode::Owned,
                    span,
                }],
                locals: vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty,
                        mutable: false,
                        span,
                    },
                ],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: radix_mir::MirValue {
                                id: radix_mir::MirValueId(0),
                                kind: radix_mir::MirValueKind::Unary {
                                    op: radix_mir::MirUnOp::Neg,
                                    operand: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                },
                                ty,
                                span,
                            },
                        },
                        span,
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span,
                    },
                    span,
                }],
                return_ty: ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            }],
            ..MirProgram::default()
        };
        let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
        let checked = validate(&lir).expect("validate");
        let mut host = TrapCaptureHost::default();
        if is_f32 {
            let Outcome::Returned(vals) = run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F32(0.0)],
                &mut host,
            )
            .expect("run -(+0.0_f32)") else {
                panic!("expected return");
            };
            let [Scalar::F32(v)] = vals.as_slice() else {
                panic!("expected f32");
            };
            assert_eq!(v.to_bits(), (-0.0_f32).to_bits());
            let Outcome::Returned(vals) = run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F32(-0.0)],
                &mut host,
            )
            .expect("run -(-0.0_f32)") else {
                panic!("expected return");
            };
            let [Scalar::F32(v)] = vals.as_slice() else {
                panic!("expected f32");
            };
            assert_eq!(v.to_bits(), 0.0_f32.to_bits());
        } else {
            let Outcome::Returned(vals) = run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(0.0)],
                &mut host,
            )
            .expect("run -(+0.0_f64)") else {
                panic!("expected return");
            };
            let [Scalar::F64(v)] = vals.as_slice() else {
                panic!("expected f64");
            };
            assert_eq!(v.to_bits(), (-0.0_f64).to_bits());
            let Outcome::Returned(vals) = run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(-0.0)],
                &mut host,
            )
            .expect("run -(-0.0_f64)") else {
                panic!("expected return");
            };
            let [Scalar::F64(v)] = vals.as_slice() else {
                panic!("expected f64");
            };
            assert_eq!(v.to_bits(), 0.0_f64.to_bits());
        }
    }
}

#[test]
fn saturating_and_ranged_float_stores_clamp_preserve_neg_zero_and_trap_nan() {
    // saturating<f32>
    {
        let mut types = TypeTable::new();
        let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
        let sat_f32 = MirType::semantic(types.intern(Type::PolicyFloat(
            FloatPolicy::Saturating,
            NumericWidth::F32,
        )));
        let mut interner = Interner::new();
        let prog = store_convert_program(&mut interner, f64_ty, sat_f32, "s32");
        let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
        let checked = validate(&lir).expect("validate");
        let mut host = TrapCaptureHost::default();
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(f64::INFINITY)],
                &mut host
            )
            .expect("pos inf"),
            Outcome::Returned(vec![Scalar::F32(f32::MAX)])
        );
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(-1.0e40)],
                &mut host
            )
            .expect("neg ovf"),
            Outcome::Returned(vec![Scalar::F32(-f32::MAX)])
        );
        let Outcome::Returned(neg_zero) = run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(-0.0)],
            &mut host,
        )
        .expect("neg zero") else {
            panic!("expected return");
        };
        let [Scalar::F32(nz)] = neg_zero.as_slice() else {
            panic!("expected f32");
        };
        assert_eq!(nz.to_bits(), (-0.0_f32).to_bits());

        let mut nan_host = TrapCaptureHost::default();
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(f64::NAN)],
                &mut nan_host
            )
            .expect("nan"),
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                site: 0,
            }
        );
        assert!(matches!(
            nan_host.events.as_slice(),
            [CapturedTrap::FloatStore { stderr, exit_code: 70, .. }]
                if stderr.contains("NaN does not fit in `saturating<f32>` (declaration of `s32`)")
        ));
    }

    // saturating<f64, 0.0 … 1.0>
    {
        let mut types = TypeTable::new();
        let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
        let ranged = MirType::semantic(types.intern(Type::RangedFloat {
            policy: FloatPolicy::Saturating,
            width: NumericWidth::F64,
            lo: 0.0_f64.to_bits(),
            hi: 1.0_f64.to_bits(),
            hi_inclusive: true,
        }));
        let mut interner = Interner::new();
        let prog = store_convert_program(&mut interner, f64_ty, ranged, "r");
        let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
        let checked = validate(&lir).expect("validate");
        let mut host = TrapCaptureHost::default();
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(2.5)],
                &mut host
            )
            .expect("hi"),
            Outcome::Returned(vec![Scalar::F64(1.0)])
        );
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(-2.5)],
                &mut host
            )
            .expect("lo"),
            Outcome::Returned(vec![Scalar::F64(0.0)])
        );
        let Outcome::Returned(neg_zero) = run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(-0.0)],
            &mut host,
        )
        .expect("neg zero") else {
            panic!("expected return");
        };
        let [Scalar::F64(nz)] = neg_zero.as_slice() else {
            panic!("expected f64");
        };
        assert_eq!(nz.to_bits(), (-0.0_f64).to_bits());
        let mut nan_host = TrapCaptureHost::default();
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(f64::NAN)],
                &mut nan_host
            )
            .expect("nan"),
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                site: 0,
            }
        );
        assert!(matches!(
            nan_host.events.as_slice(),
            [CapturedTrap::FloatStore { stderr, exit_code: 70, .. }]
                if stderr.contains("NaN does not fit in `saturating<f64, 0.0 … 1.0>`")
        ));
    }

    // trapping<f64, -1.0 ‥ 0.0> (half-open upper bound rejects -0.0 and 0.0)
    {
        let mut types = TypeTable::new();
        let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
        let ranged = MirType::semantic(types.intern(Type::RangedFloat {
            policy: FloatPolicy::Trapping,
            width: NumericWidth::F64,
            lo: (-1.0_f64).to_bits(),
            hi: 0.0_f64.to_bits(),
            hi_inclusive: false,
        }));
        let mut interner = Interner::new();
        let prog = store_convert_program(&mut interner, f64_ty, ranged, "rt");
        let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
        let checked = validate(&lir).expect("validate");
        let mut host = TrapCaptureHost::default();
        assert_eq!(
            run(
                &checked,
                FuncId(0),
                &[Scalar::Ptr(0), Scalar::F64(-0.5)],
                &mut host
            )
            .expect("ok"),
            Outcome::Returned(vec![Scalar::F64(-0.5)])
        );
        for bad in [-0.0_f64, 0.0, f64::NAN, -1.5] {
            let mut h = TrapCaptureHost::default();
            assert_eq!(
                run(
                    &checked,
                    FuncId(0),
                    &[Scalar::Ptr(0), Scalar::F64(bad)],
                    &mut h
                )
                .expect("trap"),
                Outcome::Trapped {
                    kind: TrapKind::StoreOverflow,
                    site: 0,
                }
            );
            assert!(matches!(
                h.events.as_slice(),
                [CapturedTrap::FloatStore { stderr, exit_code: 70, .. }]
                    if stderr.contains("does not fit in `trapping<f64, -1.0 ‥ 0.0>`")
            ));
        }
    }

    // saturating<f32, -1.0 ‥ 0.0> clamps to largest f32 strictly below 0.0
    {
        let mut types = TypeTable::new();
        let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
        let ranged = MirType::semantic(types.intern(Type::RangedFloat {
            policy: FloatPolicy::Saturating,
            width: NumericWidth::F32,
            lo: (-1.0_f64).to_bits(),
            hi: 0.0_f64.to_bits(),
            hi_inclusive: false,
        }));
        let mut interner = Interner::new();
        let prog = store_convert_program(&mut interner, f64_ty, ranged, "rs32");
        let lir = lower_and_validate(&types, &interner, prog, LowerConfig::default());
        let checked = validate(&lir).expect("validate");
        let mut host = TrapCaptureHost::default();
        let Outcome::Returned(vals) = run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(0.0)],
            &mut host,
        )
        .expect("hi") else {
            panic!("expected return");
        };
        let [Scalar::F32(v)] = vals.as_slice() else {
            panic!("expected f32");
        };
        assert_eq!(v.to_bits(), (-f32::from_bits(1)).to_bits());
    }
}

#[test]
fn float_to_wrapping_saturating_and_half_even_int_conversions() {
    let span = Span::default();
    let run_conv = |types: &TypeTable,
                    interner: &Interner,
                    src_ty: MirType,
                    dst_ty: MirType,
                    params: Vec<radix_lexer::Symbol>,
                    input: f64|
     -> Outcome {
        let prog = MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: src_ty,
                    mode: MirParamMode::Owned,
                    span,
                }],
                locals: vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: src_ty,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: dst_ty,
                        mutable: false,
                        span,
                    },
                ],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    source_ty: src_ty,
                                    target_ty: dst_ty,
                                    flavor: MirConversionFlavor::Runtime,
                                    params,
                                    store: None,
                                    recovery: None,
                                    recovery_block: None,
                                    struct_defaults: vec![],
                                }),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                                return_ty: dst_ty,
                            },
                        },
                        span,
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(1),
                        )))),
                        span,
                    },
                    span,
                }],
                return_ty: dst_ty,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            }],
            ..MirProgram::default()
        };
        let lir = lower_and_validate(types, interner, prog, LowerConfig::default());
        let checked = validate(&lir).expect("validate");
        let mut host = TrapCaptureHost::default();
        run(
            &checked,
            FuncId(0),
            &[Scalar::Ptr(0), Scalar::F64(input)],
            &mut host,
        )
        .expect("run")
    };

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let mod_u8 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U8)));
    let mod_i64 = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::I64)));
    let sat_u8 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U8)));
    let sat_u64 = MirType::semantic(types.intern(Type::SaturatingWord(NumericWidth::U64)));
    let trap_f32 = MirType::semantic(
        types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32)),
    );
    let i64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let trunc_sym = interner.intern("trunc");
    let ceil_sym = interner.intern("ceil");
    let half_even_sym = interner.intern("half_even");

    // 2^64 wrapping and saturating
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_u8,
            vec![trunc_sym],
            18_446_744_073_709_551_616.0
        ),
        Outcome::Returned(vec![Scalar::I8(0)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_i64,
            vec![trunc_sym],
            18_446_744_073_709_551_616.0
        ),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            sat_u8,
            vec![trunc_sym],
            18_446_744_073_709_551_616.0
        ),
        Outcome::Returned(vec![Scalar::I8(-1)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_i64,
            vec![trunc_sym],
            18_446_744_073_709_555_712.0
        ),
        Outcome::Returned(vec![Scalar::I64(4096)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_i64,
            vec![trunc_sym],
            9_223_372_036_854_777_856.0
        ),
        Outcome::Returned(vec![Scalar::I64(-9_223_372_036_854_773_760)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_i64,
            vec![trunc_sym],
            -9_223_372_036_854_777_856.0
        ),
        Outcome::Returned(vec![Scalar::I64(9_223_372_036_854_773_760)])
    );
    assert_eq!(
        run_conv(&types, &interner, f64_ty, mod_u8, vec![trunc_sym], -300.0),
        Outcome::Returned(vec![Scalar::I8(212_u8.cast_signed())])
    );
    assert_eq!(
        run_conv(&types, &interner, f64_ty, sat_u8, vec![trunc_sym], -300.0),
        Outcome::Returned(vec![Scalar::I8(0)])
    );
    // Rounding across width edge must not trap for saturatus<u8>
    assert_eq!(
        run_conv(&types, &interner, f64_ty, sat_u8, vec![ceil_sym], 255.6),
        Outcome::Returned(vec![Scalar::I8(-1)])
    );
    // Non-finite + huge finite
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_i64,
            vec![trunc_sym],
            f64::NAN
        ),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_i64,
            vec![trunc_sym],
            f64::INFINITY
        ),
        Outcome::Returned(vec![Scalar::I64(i64::MAX)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            sat_u64,
            vec![trunc_sym],
            f64::INFINITY
        ),
        Outcome::Returned(vec![Scalar::I64(-1)])
    );
    assert_eq!(
        run_conv(
            &types,
            &interner,
            f64_ty,
            mod_i64,
            vec![trunc_sym],
            2.0_f64.powi(120)
        ),
        Outcome::Returned(vec![Scalar::I64(0)])
    );
    // half_even underscore param
    assert_eq!(
        run_conv(&types, &interner, f64_ty, i64_ty, vec![half_even_sym], 2.5),
        Outcome::Returned(vec![Scalar::I64(2)])
    );
    assert_eq!(
        run_conv(&types, &interner, f64_ty, i64_ty, vec![half_even_sym], 3.5),
        Outcome::Returned(vec![Scalar::I64(4)])
    );
    // Explicit `f64 ↦ trapping<f32>` (store: None) traps with ConversionFailed
    assert_eq!(
        run_conv(&types, &interner, f64_ty, trap_f32, vec![], 1.5),
        Outcome::Returned(vec![Scalar::F32(1.5)])
    );
    assert_eq!(
        run_conv(&types, &interner, f64_ty, trap_f32, vec![], 1.0e40),
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0,
        }
    );
}

#[test]
fn ranged_int_trapping_saturating_and_wrapping_stores_match_clif_semantics() {
    use radix_types::IntPolicy;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let i64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    let u64_ty =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64)));
    let i128_ty = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    )));

    let run_ranged = |types: &TypeTable,
                      interner: &mut Interner,
                      src_ty: MirType,
                      dst_ty: MirType,
                      input: Scalar,
                      with_store: bool|
     -> (Outcome, Vec<CapturedTrap>) {
        let mut prog = store_convert_program(interner, src_ty, dst_ty, "x");
        if !with_store
            && let MirStatementKind::RuntimeCall { call, .. } =
                &mut prog.functions[0].blocks[0].statements[0].kind
            && let MirIntrinsic::Convert(conv) = &mut call.intrinsic
        {
            conv.store = None;
        }
        let lir = lower_and_validate(types, interner, prog, LowerConfig::default());
        let decoded = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode LIR");
        let checked = validate(&decoded).expect("validate decoded LIR");
        let mut host = TrapCaptureHost::default();
        let out =
            run(&checked, FuncId(0), &[Scalar::Ptr(0), input], &mut host).expect("oracle run");
        (out, host.events)
    };

    // 1. Trapping u64 range above i64::MAX: exact marker `trapping<u64, lo‥hi+1>`.
    let u64_hi_lo = i128::from(i64::MAX) + 1;
    let u64_hi_hi = i128::from(u64::MAX);
    let trap_u64_hi = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::U64,
        lo: u64_hi_lo,
        hi: u64_hi_hi,
    }));
    let (ok, events) = run_ranged(
        &types,
        &mut interner,
        u64_ty,
        trap_u64_hi,
        Scalar::I64(u64::MAX.cast_signed()),
        true,
    );
    assert_eq!(ok, Outcome::Returned(vec![Scalar::I64(-1)]));
    assert!(events.is_empty());

    let (oob_below, events_below) = run_ranged(
        &types,
        &mut interner,
        i64_ty,
        trap_u64_hi,
        Scalar::I64(-1),
        true,
    );
    assert_eq!(
        oob_below,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert_eq!(events_below.len(), 1);
    match &events_below[0] {
        CapturedTrap::StoreWide {
            value,
            suffix,
            unsigned_slot,
            ..
        } => {
            assert_eq!(*value, -1);
            assert_eq!(*unsigned_slot, 1);
            assert!(
                suffix.contains("trapping<u64, 9223372036854775808‥18446744073709551616>"),
                "unexpected suffix: {suffix}"
            );
        }
        other => panic!("expected StoreWide trap, got {other:?}"),
    }

    // Explicit `conv.store == None` traps with ConversionFailed (status 6).
    let mut no_store_prog = store_convert_program(&mut interner, i64_ty, trap_u64_hi, "x");
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut no_store_prog.functions[0].blocks[0].statements[0].kind
        && let MirIntrinsic::Convert(conv) = &mut call.intrinsic
    {
        conv.store = None;
    }
    let no_store_lir = lower_and_validate(&types, &interner, no_store_prog, LowerConfig::default());
    let no_store_decoded =
        sexp::decode(&sexp::encode(&no_store_lir).to_string_pretty()).expect("decode LIR");
    let no_store_checked = validate(&no_store_decoded).expect("validate decoded LIR");
    struct StatusHost {
        statuses: Vec<i32>,
    }
    impl RuntimeHost for StatusHost {
        fn call_import(
            &mut self,
            import: &Import,
            args: &[Scalar],
            _mem: &mut OracleMemory,
        ) -> Result<Option<Scalar>, TrapKind> {
            assert_eq!(import.name, radix_abi::SYMBOL_TRAP_CONVERSION_STATUS);
            if let Some(Scalar::I32(code)) = args.get(1) {
                self.statuses.push(*code);
            }
            Ok(None)
        }
    }
    let mut status_host = StatusHost { statuses: vec![] };
    let no_store_oob = run(
        &no_store_checked,
        FuncId(0),
        &[Scalar::Ptr(0), Scalar::I64(5)],
        &mut status_host,
    )
    .expect("oracle run");
    assert_eq!(
        no_store_oob,
        Outcome::Trapped {
            kind: TrapKind::ConversionFailed,
            site: 0,
        }
    );
    assert_eq!(status_host.statuses, vec![6]);

    // 2. Trapping i128 range ending at i128::MAX uses closed `…` fallback marker.
    let trap_i128_max = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::SignedBits(128),
        lo: 10,
        hi: i128::MAX,
    }));
    let (oob_max, events_max) = run_ranged(
        &types,
        &mut interner,
        i128_ty,
        trap_i128_max,
        Scalar::I128(9),
        true,
    );
    assert_eq!(
        oob_max,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    match &events_max[0] {
        CapturedTrap::StoreWide { value, suffix, .. } => {
            assert_eq!(*value, 9);
            assert!(
                suffix.contains(&format!("trapping<i128, 10…{}>", i128::MAX)),
                "unexpected suffix: {suffix}"
            );
        }
        other => panic!("expected StoreWide trap, got {other:?}"),
    }

    // 3. Saturating ranged u64 clamps below to lo and above to hi.
    let sat_u64_mid = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Saturating,
        width: NumericWidth::U64,
        lo: u64_hi_lo,
        hi: u64_hi_lo + 10,
    }));
    assert_eq!(
        run_ranged(
            &types,
            &mut interner,
            i64_ty,
            sat_u64_mid,
            Scalar::I64(-5),
            true
        )
        .0,
        Outcome::Returned(vec![Scalar::I64((u64_hi_lo as u64).cast_signed())])
    );
    assert_eq!(
        run_ranged(
            &types,
            &mut interner,
            u64_ty,
            sat_u64_mid,
            Scalar::I64(u64::MAX.cast_signed()),
            true
        )
        .0,
        Outcome::Returned(vec![Scalar::I64(((u64_hi_lo + 10) as u64).cast_signed())])
    );

    // 4. Wrapping ranged ints use exact Euclidean modulo for positive and negative inputs.
    let wrap_cases = [
        (
            i64_ty,
            0_i128,
            u64_hi_lo,
            u64_hi_hi,
            Scalar::I64(u64_hi_lo as i64),
        ),
        (i64_ty, -1, 0, u64_hi_hi, Scalar::I64(-1)),
        (
            i64_ty,
            -1,
            1,
            u64_hi_hi,
            Scalar::I64(18_446_744_073_709_551_614_u64.cast_signed()),
        ),
        (
            u64_ty,
            i128::from(u64::MAX),
            u64_hi_lo,
            u64_hi_lo + 2,
            Scalar::I64(9_223_372_036_854_775_809_u64.cast_signed()),
        ),
        (i64_ty, 6, -2, 2, Scalar::I64(1)),
        (i64_ty, -3, -2, 2, Scalar::I64(2)),
        (
            i64_ty,
            42,
            u64_hi_hi,
            u64_hi_hi,
            Scalar::I64(u64::MAX.cast_signed()),
        ),
    ];
    for (src_ty, input, lo, hi, expected) in wrap_cases {
        let dst_ty = MirType::semantic(types.intern(Type::RangedInt {
            policy: IntPolicy::Wrapping,
            width: if lo < 0 {
                NumericWidth::I64
            } else {
                NumericWidth::U64
            },
            lo,
            hi,
        }));
        let in_scalar = if src_ty == u64_ty {
            Scalar::I64((input as u64).cast_signed())
        } else {
            Scalar::I64(input as i64)
        };
        let (out, events) = run_ranged(&types, &mut interner, src_ty, dst_ty, in_scalar, true);
        assert_eq!(
            out,
            Outcome::Returned(vec![expected]),
            "wrap failed for input={input} in [{lo}, {hi}]"
        );
        assert!(events.is_empty());
    }

    // 5. Float -> narrow trapping/saturating ranged int widens before checking range
    // so e.g. `130.0 -> trapping<i8, -128‥101>` traps instead of wrapping to `-126`.
    let f64_ty = MirType::semantic(types.primitive(Primitive::Float));
    let i8_trapping_ranged = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Trapping,
        width: NumericWidth::I8,
        lo: -128,
        hi: 100,
    }));
    let (out, events) = run_ranged(
        &types,
        &mut interner,
        f64_ty,
        i8_trapping_ranged,
        Scalar::F64(130.0),
        true,
    );
    assert_eq!(
        out,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert!(matches!(
        events.as_slice(),
        [CapturedTrap::StoreWide { value: 130, suffix, .. }]
            if suffix.contains("trapping<i8, -128‥101>")
    ));

    let i8_sat_ranged = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Saturating,
        width: NumericWidth::I8,
        lo: -128,
        hi: 100,
    }));
    let (out, events) = run_ranged(
        &types,
        &mut interner,
        f64_ty,
        i8_sat_ranged,
        Scalar::F64(130.0),
        true,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(100)]));
    assert!(events.is_empty());

    // 6. Floats outside i64 (1e30), outside i128 (1e40), and NaN trap with StoreOverflow
    // on trapping ranged stores rather than failing inside FloatToSInt.
    let (out, events) = run_ranged(
        &types,
        &mut interner,
        f64_ty,
        i8_trapping_ranged,
        Scalar::F64(1e30),
        true,
    );
    assert_eq!(
        out,
        Outcome::Trapped {
            kind: TrapKind::StoreOverflow,
            site: 0,
        }
    );
    assert!(matches!(
        events.as_slice(),
        [CapturedTrap::StoreWide { suffix, .. }]
            if suffix.contains("trapping<i8, -128‥101>")
    ));

    for oob_f in [1e40, f64::NAN] {
        let (out, events) = run_ranged(
            &types,
            &mut interner,
            f64_ty,
            i8_trapping_ranged,
            Scalar::F64(oob_f),
            true,
        );
        assert_eq!(
            out,
            Outcome::Trapped {
                kind: TrapKind::StoreOverflow,
                site: 0,
            },
            "expected StoreOverflow for {oob_f}"
        );
        assert!(
            matches!(
                events.as_slice(),
                [CapturedTrap::FloatStore { suffix, .. }]
                    if suffix.contains("trapping<i8, -128‥101>")
            ),
            "unexpected trap events for {oob_f}: {events:?}"
        );
    }

    // 7. Wrapping float residue reduces against the actual ranged span even beyond i128.
    let i64_wrap_neg2_2 = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Wrapping,
        width: NumericWidth::I64,
        lo: -2,
        hi: 2,
    }));
    let two_128 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0_f64;
    for (input_f, expected) in [
        (18_446_744_073_709_551_616.0_f64, 1_i64), // 2^64 mod 5 == 1
        (two_128, 1_i64),                          // 2^128 mod 5 == 1
        (-two_128, -1_i64),                        // -2^128 -> 4 mod 5 -> -1 in [-2, 2]
        (f64::MAX, -2_i64),                        // (2^53 - 1) * 2^971 ≡ 3 mod 5 -> -2
        (f64::NAN, 0_i64),
    ] {
        let (out, events) = run_ranged(
            &types,
            &mut interner,
            f64_ty,
            i64_wrap_neg2_2,
            Scalar::F64(input_f),
            true,
        );
        assert_eq!(
            out,
            Outcome::Returned(vec![Scalar::I64(expected)]),
            "wrapping float failed for {input_f}"
        );
        assert!(events.is_empty());
    }

    // Power-of-two span <= 2^75 shortcut: 2^128 is an exact multiple of 2^64 -> 0.
    let u64_wrap_full = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Wrapping,
        width: NumericWidth::U64,
        lo: 0,
        hi: i128::from(u64::MAX),
    }));
    let (out, events) = run_ranged(
        &types,
        &mut interner,
        f64_ty,
        u64_wrap_full,
        Scalar::F64(two_128),
        true,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I64(0)]));
    assert!(events.is_empty());

    // Wide span > u64::MAX (doubling loop): 2^128 ≡ 1 (mod 2^128 - 1) in [i128::MIN, i128::MAX-1].
    let i128_wrap_wide = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Wrapping,
        width: NumericWidth::SignedBits(128),
        lo: i128::MIN,
        hi: i128::MAX - 1,
    }));
    let (out, events) = run_ranged(
        &types,
        &mut interner,
        f64_ty,
        i128_wrap_wide,
        Scalar::F64(two_128),
        true,
    );
    assert_eq!(out, Outcome::Returned(vec![Scalar::I128(1)]));
    assert!(events.is_empty());

    // 8. Saturating ranged float handles non-finite values without trapping.
    let i8_sat_pos = MirType::semantic(types.intern(Type::RangedInt {
        policy: IntPolicy::Saturating,
        width: NumericWidth::I8,
        lo: 10,
        hi: 100,
    }));
    assert_eq!(
        run_ranged(
            &types,
            &mut interner,
            f64_ty,
            i8_sat_pos,
            Scalar::F64(f64::NEG_INFINITY),
            true,
        )
        .0,
        Outcome::Returned(vec![Scalar::I8(10)])
    );
    assert_eq!(
        run_ranged(
            &types,
            &mut interner,
            f64_ty,
            i8_sat_pos,
            Scalar::F64(f64::NAN),
            true,
        )
        .0,
        Outcome::Returned(vec![Scalar::I8(10)])
    );
}
