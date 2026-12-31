use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue,
    MirValueId, MirValueKind,
};
use radix_types::{BitsWidth, NumericWidth, Primitive, TypeTable};

use crate::lower::ProgramInput;
use crate::lower::jit::lower_program_jit_value;

unsafe extern "C" fn trap_value(_arena: *mut std::ffi::c_void, _text: *const u8, _len: i64) {}

unsafe extern "C" fn call_boundary_value(_arena: *const std::ffi::c_void) {}

unsafe extern "C" fn bare_int_set_tokens(
    _arena: *mut std::ffi::c_void,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct TestWideHeader {
    bits: u16,
    limb_count: u16,
    signed: u8,
    is_bits: u8,
    pad: u16,
}

unsafe fn test_wide_write(dst: *mut u8, bits: u16, signed: bool, is_bits: bool, limbs: &[u64]) {
    let count = handroll::wide_limbs::limb_count(bits);
    let header = TestWideHeader {
        bits,
        limb_count: u16::try_from(count).expect("limb_count"),
        signed: u8::from(signed),
        is_bits: u8::from(is_bits),
        pad: 0,
    };
    // SAFETY: Caller provides a stack slot sized for header + `count` u64 limbs.
    unsafe {
        dst.cast::<TestWideHeader>().write(header);
        let payload = dst.add(std::mem::size_of::<TestWideHeader>()).cast::<u64>();
        for i in 0..count {
            payload.add(i).write(limbs.get(i).copied().unwrap_or(0));
        }
    }
}

unsafe fn test_wide_read<'a>(src: *const u8) -> (TestWideHeader, &'a [u64]) {
    // SAFETY: Caller passes a pointer to an initialized test wide stack slot.
    unsafe {
        let header = *src.cast::<TestWideHeader>();
        let payload = src.add(std::mem::size_of::<TestWideHeader>()).cast::<u64>();
        let limbs = std::slice::from_raw_parts(payload, usize::from(header.limb_count));
        (header, limbs)
    }
}

unsafe extern "C" fn test_wide_copy(
    arena: *const std::ffi::c_void,
    dst: *mut u8,
    src: *const u8,
    dst_bits: i32,
) {
    assert!(arena.is_null(), "wide copy must not require an arena");
    if dst.is_null() || src.is_null() || std::ptr::eq(dst.cast_const(), src) {
        return;
    }
    let dst_bits = u16::try_from(dst_bits).expect("dst_bits");
    // SAFETY: Stack slots allocated by lowered CLIF functions.
    let (h, limbs) = unsafe { test_wide_read(src) };
    // SAFETY: Stack slot allocated by lowered CLIF functions.
    unsafe {
        test_wide_write(
            dst,
            h.bits.min(dst_bits),
            h.signed != 0,
            h.is_bits != 0,
            limbs,
        )
    };
}

unsafe extern "C" fn test_wide_from_u64(
    arena: *const std::ffi::c_void,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    assert!(arena.is_null(), "wide from_u64 must not require an arena");
    let bits = u16::try_from(bits).expect("bits");
    let limbs = handroll::wide_limbs::limbs_from_u64_buf(value.cast_unsigned(), bits);
    // SAFETY: Stack slot allocated by lowered CLIF functions.
    unsafe { test_wide_write(out, bits, signed != 0, is_bits != 0, &limbs) };
}

unsafe extern "C" fn test_wide_from_dec(
    arena: *const std::ffi::c_void,
    out: *mut u8,
    ptr: *const u8,
    len: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    assert!(arena.is_null(), "wide from_dec must not require an arena");
    let bits = u16::try_from(bits).expect("bits");
    let len = usize::try_from(len).expect("len");
    // SAFETY: Constant bytes embedded in the JIT data section.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    let text = std::str::from_utf8(bytes).expect("utf8 decimal");
    let limbs =
        handroll::wide_limbs::limbs_parse_decimal_wrapping(text, bits).expect("valid decimal");
    // SAFETY: Stack slot allocated by lowered CLIF functions.
    unsafe { test_wide_write(out, bits, signed != 0, is_bits != 0, &limbs) };
}

unsafe extern "C" fn test_wide_binop(
    arena: *const std::ffi::c_void,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    assert!(arena.is_null(), "wide binop must not require an arena");
    assert_eq!(op, 0, "test only exercises add");
    let dst_bits = u16::try_from(dst_bits).expect("dst_bits");
    // SAFETY: Stack slots allocated by lowered CLIF functions.
    let (lh, ll) = unsafe { test_wide_read(lhs) };
    // SAFETY: Stack slots allocated by lowered CLIF functions.
    let (rh, rl) = unsafe { test_wide_read(rhs) };
    let sum = handroll::wide_limbs::limbs_add(
        ll,
        lh.bits,
        lh.signed != 0,
        rl,
        rh.bits,
        rh.signed != 0,
        dst_bits,
    );
    // SAFETY: Stack slot allocated by lowered CLIF functions.
    unsafe { test_wide_write(out, dst_bits, dst_signed != 0, false, &sum) };
}

unsafe extern "C" fn test_wide_cmp(
    arena: *const std::ffi::c_void,
    lhs: *const u8,
    rhs: *const u8,
) -> i32 {
    assert!(arena.is_null(), "wide cmp must not require an arena");
    // SAFETY: Stack slots allocated by lowered CLIF functions.
    let (lh, ll) = unsafe { test_wide_read(lhs) };
    // SAFETY: Stack slots allocated by lowered CLIF functions.
    let (rh, rl) = unsafe { test_wide_read(rhs) };
    match handroll::wide_limbs::limbs_cmp_int(
        ll,
        lh.bits,
        lh.signed != 0,
        rl,
        rh.bits,
        rh.signed != 0,
    ) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

#[test]
fn wide_sret_return_and_mut_param_writeback_execute_without_boxing() {
    let mut types = TypeTable::new();
    let u256_id = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    let u256_ty = MirType::semantic(u256_id);
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let span = Span::default();
    let mut interner = Interner::new();
    let mut next_val = 0_u32;
    let mut val = |kind: MirValueKind, ty: MirType| {
        let id = MirValueId(next_val);
        next_val += 1;
        MirValue { id, ty, kind, span }
    };

    // f1(mut target: u256, delta: u256) -> u256:
    //   target = target + delta
    //   return target + delta
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("bump_u256")),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(interner.intern("target")),
                ty: u256_ty,
                mode: MirParamMode::MutRef,
                span,
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(interner.intern("delta")),
                ty: u256_ty,
                mode: MirParamMode::Owned,
                span,
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("target")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("delta")),
                ty: u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: u256_ty,
                span,
            },
        ],
        return_ty: u256_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(1)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            },
                            u256_ty,
                        ),
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1)))),
                span,
            },
            span,
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // f0() -> i64:
    //   let mut x: u256 = 2^128
    //   let d: u256 = 100
    //   let ret: u256 = bump_u256(&mut x, d)
    //   return if (x == 2^128 + 100 && ret == 2^128 + 200) { 1 } else { 0 }
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("main")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("x")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("d")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: Some(interner.intern("ret")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: Some(interner.intern("exp_x")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: Some(interner.intern("exp_ret")),
                ty: u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: bool_ty,
                span,
            },
        ],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768211456".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(100))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            callee: MirCallee::Function(MirFunctionId(1)),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            ],
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768211556".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(4)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768211656".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Eq,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                },
                                bool_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(1)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(1)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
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
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![entry, helper],
    };
    let structs = crate::StructMeta::default();
    // Intentionally omit `WIDE_LIMBS_BOX` and pass a null arena pointer to prove neither
    // the sret return nor the mutable-parameter write-back allocates or boxes in the arena.
    let runtime_syms = [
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
        (crate::abi::TRAP.name, trap_value as *const u8),
        (
            crate::abi::WIDE_LIMBS_COPY.name,
            test_wide_copy as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_U64.name,
            test_wide_from_u64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            test_wide_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            test_wide_binop as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, test_wide_cmp as *const u8),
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("wide sret + mut-param lowers without WIDE_LIMBS_BOX");
    let mut cell = [0_i64; 2];
    // SAFETY: No arena-allocating runtime helper is invoked by `entry` or `helper`.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
}

#[repr(C)]
struct TestWideRecord {
    header: radix_runtime_contract::clif_shapes::FaberClifRecordHeader,
    fields_vec: Vec<radix_runtime_contract::clif_shapes::FaberClifRecordField>,
    wide_storage: Vec<u64>,
}

#[repr(C)]
struct TestWideList {
    header: radix_runtime_contract::clif_shapes::FaberClifListHeader,
    items: Vec<(i32, i64)>,
    wide_storage: Vec<u64>,
}

impl TestWideList {
    fn new(item_cap: usize, words: usize) -> Self {
        let mut list = Self {
            header: radix_runtime_contract::clif_shapes::FaberClifListHeader {
                items: std::ptr::null_mut(),
                len: 0,
                capacity: 0,
                wide_storage: std::ptr::null_mut(),
                wide_len: 0,
                wide_capacity: 0,
            },
            items: Vec::with_capacity(item_cap),
            wide_storage: Vec::with_capacity(words),
        };
        list.sync();
        list
    }

    /// Republish the buffer pointers after a growth step, so inline element access
    /// reads the same bytes the runtime list holds.
    fn sync(&mut self) {
        self.header.items = self.items.as_mut_ptr().cast();
        self.header.len = self.items.len();
        self.header.capacity = self.items.capacity();
        self.header.wide_storage = self.wide_storage.as_mut_ptr();
        self.header.wide_len = self.wide_storage.len();
        self.header.wide_capacity = self.wide_storage.capacity();
    }
}

#[derive(Default)]
struct WideAggregateProbe {
    records: Vec<Box<TestWideRecord>>,
    lists: Vec<Box<TestWideList>>,
    maps: Vec<Box<TestWideMap>>,
    optionals: Vec<Box<TestWidePresent>>,
    overwrite_allocs: usize,
    in_place_record_overwrites: usize,
    in_place_list_overwrites: usize,
    in_place_map_overwrites: usize,
    in_place_set_reuses: usize,
    opt_wide_allocs: usize,
}

#[repr(C)]
struct TestWidePresent {
    tag: i32,
    bits: i64,
    inline_words: [u64; 5], // header + up to 256-bit limbs
}

struct TestWideMap {
    is_set: bool,
    entries: Vec<(i32, i64, i32, i64)>,
    wide_storage: Vec<u64>,
}

unsafe extern "C" fn agg_wide_copy(
    _arena: *const std::ffi::c_void,
    dst: *mut u8,
    src: *const u8,
    dst_bits: i32,
) {
    unsafe { test_wide_copy(std::ptr::null(), dst, src, dst_bits) };
}

unsafe extern "C" fn agg_wide_from_u64(
    _arena: *const std::ffi::c_void,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    unsafe { test_wide_from_u64(std::ptr::null(), out, value, bits, signed, is_bits) };
}

unsafe extern "C" fn agg_wide_from_dec(
    _arena: *const std::ffi::c_void,
    out: *mut u8,
    ptr: *const u8,
    len: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    unsafe { test_wide_from_dec(std::ptr::null(), out, ptr, len, bits, signed, is_bits) };
}

unsafe extern "C" fn agg_wide_binop(
    _arena: *const std::ffi::c_void,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    unsafe { test_wide_binop(std::ptr::null(), out, op, lhs, rhs, dst_bits, dst_signed) };
}

unsafe extern "C" fn agg_wide_cmp(
    _arena: *const std::ffi::c_void,
    lhs: *const u8,
    rhs: *const u8,
) -> i32 {
    unsafe { test_wide_cmp(std::ptr::null(), lhs, rhs) }
}

unsafe extern "C" fn agg_record_new_wide(
    arena: *mut std::ffi::c_void,
    _name: *const u8,
    _variant: i32,
    field_cap: i64,
    wide_words: i64,
) -> *mut TestWideRecord {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let cap = usize::try_from(field_cap).unwrap_or(0);
    let words = usize::try_from(wide_words).unwrap_or(0);
    let mut rec = Box::new(TestWideRecord {
        header: radix_runtime_contract::clif_shapes::FaberClifRecordHeader {
            fields: std::ptr::null_mut(),
            len: 0,
            capacity: cap,
        },
        fields_vec: Vec::with_capacity(cap),
        wide_storage: Vec::with_capacity(words),
    });
    rec.header.fields = rec.fields_vec.as_mut_ptr();
    let ptr = (&raw mut *rec);
    probe.records.push(rec);
    ptr
}

unsafe extern "C" fn agg_record_set_wide(
    arena: *mut std::ffi::c_void,
    record: *mut TestWideRecord,
    index: i64,
    field: *const u8,
    tag: i32,
    src: *const u8,
    bits: i32,
) {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let rec = unsafe { &mut *record };
    let idx = usize::try_from(index).expect("field index");
    let dst_bits = u16::try_from(bits).expect("bits");
    let (h, limbs) = unsafe { test_wide_read(src) };
    let limbs_copy = limbs.to_vec();
    if let Some(existing) = rec.fields_vec.get_mut(idx)
        && existing.initialized != 0
    {
        unsafe {
            test_wide_write(
                existing.bits as *mut u8,
                dst_bits,
                h.signed != 0,
                h.is_bits != 0,
                &limbs_copy,
            );
        }
        existing.tag = tag;
        probe.in_place_record_overwrites += 1;
        return;
    }
    if rec.fields_vec.len() <= idx {
        rec.fields_vec.resize(
            idx + 1,
            radix_runtime_contract::clif_shapes::FaberClifRecordField {
                name: field,
                tag: 0,
                initialized: 0,
                bits: 0,
            },
        );
    }
    let words = 1 + handroll::wide_limbs::limb_count(dst_bits);
    let start = rec.wide_storage.len();
    let old_cap = rec.wide_storage.capacity();
    rec.wide_storage.resize(start + words, 0);
    if rec.wide_storage.capacity() != old_cap {
        probe.overwrite_allocs += 1;
    }
    let slot_ptr = unsafe { rec.wide_storage.as_mut_ptr().add(start).cast::<u8>() };
    unsafe {
        test_wide_write(
            slot_ptr,
            dst_bits,
            h.signed != 0,
            h.is_bits != 0,
            &limbs_copy,
        )
    };
    rec.fields_vec[idx] = radix_runtime_contract::clif_shapes::FaberClifRecordField {
        name: field,
        tag,
        initialized: 1,
        bits: slot_ptr as i64,
    };
    rec.header.fields = rec.fields_vec.as_mut_ptr();
    rec.header.len = rec.fields_vec.len();
    rec.header.capacity = rec.fields_vec.capacity();
}

unsafe extern "C" fn agg_record_get(
    _arena: *mut std::ffi::c_void,
    record: *const TestWideRecord,
    index: i64,
) -> i64 {
    let rec = unsafe { &*record };
    let idx = usize::try_from(index).unwrap_or(usize::MAX);
    rec.fields_vec.get(idx).map_or(0, |f| f.bits)
}

unsafe extern "C" fn agg_list_new_wide(
    arena: *mut std::ffi::c_void,
    item_cap: i64,
    wide_words: i64,
) -> *mut TestWideList {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let cap = usize::try_from(item_cap).unwrap_or(0);
    let words = usize::try_from(wide_words).unwrap_or(0);
    let mut list = Box::new(TestWideList::new(cap, words));
    let ptr = &raw mut *list;
    probe.lists.push(list);
    ptr
}

unsafe extern "C" fn agg_list_push_wide(
    arena: *mut std::ffi::c_void,
    list: *mut TestWideList,
    tag: i32,
    src: *const u8,
    bits: i32,
) {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let list = unsafe { &mut *list };
    let dst_bits = u16::try_from(bits).expect("bits");
    let (h, limbs) = unsafe { test_wide_read(src) };
    let limbs_copy = limbs.to_vec();
    let words = 1 + handroll::wide_limbs::limb_count(dst_bits);
    let start = list.wide_storage.len();
    let old_cap = list.wide_storage.capacity();
    list.wide_storage.resize(start + words, 0);
    if list.wide_storage.capacity() != old_cap {
        probe.overwrite_allocs += 1;
    }
    let slot_ptr = unsafe { list.wide_storage.as_mut_ptr().add(start).cast::<u8>() };
    unsafe {
        test_wide_write(
            slot_ptr,
            dst_bits,
            h.signed != 0,
            h.is_bits != 0,
            &limbs_copy,
        )
    };
    list.items.push((tag, slot_ptr as i64));
    list.sync();
}

unsafe extern "C" fn agg_list_set_wide(
    arena: *mut std::ffi::c_void,
    list: *mut TestWideList,
    index: i64,
    tag: i32,
    src: *const u8,
    bits: i32,
) {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let list = unsafe { &mut *list };
    let idx = usize::try_from(index).expect("list index");
    let dst_bits = u16::try_from(bits).expect("bits");
    let (h, limbs) = unsafe { test_wide_read(src) };
    let limbs_copy = limbs.to_vec();
    {
        let existing = list.items.get_mut(idx).expect("in-bounds list index");
        unsafe {
            test_wide_write(
                existing.1 as *mut u8,
                dst_bits,
                h.signed != 0,
                h.is_bits != 0,
                &limbs_copy,
            );
        }
        existing.0 = tag;
    }
    list.sync();
    probe.in_place_list_overwrites += 1;
}

unsafe extern "C" fn agg_list_get(
    _arena: *mut std::ffi::c_void,
    list: *const TestWideList,
    index: i64,
) -> i64 {
    let list = unsafe { &*list };
    let idx = usize::try_from(index).expect("list index");
    list.items[idx].1
}

#[test]
fn wide_aggregate_struct_and_list_lifetime_and_repeated_overwrite_execute_without_boxing() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u256_id = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    let u256_ty = MirType::semantic(u256_id);
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let list_u256_id = types.array(u256_id);
    let list_u256_ty = MirType::semantic(list_u256_id);
    let rec_def = radix_hir::DefId(77);
    let x_sym = interner.intern("x");
    let rec_ty = MirType::semantic(types.intern(radix_types::Type::Struct(rec_def)));
    let span = Span::default();

    let mut structs = crate::StructMeta::default();
    structs.names.insert(rec_def, "WideBox".to_owned());
    structs.order.insert(rec_def, vec![x_sym]);
    structs
        .fields
        .insert(rec_def, [(x_sym, u256_ty)].into_iter().collect());

    let mut next_val = 0_u32;
    let mut val = |kind: MirValueKind, ty: MirType| {
        let id = MirValueId(next_val);
        next_val += 1;
        MirValue { id, ty, kind, span }
    };

    // f1() -> WideBox: build WideBox { x: 2^128 + 10 }, clobber local `v = 999`, return record.
    let build_record = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("build_wide_record")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("v")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("r")),
                ty: rec_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        return_ty: rec_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                "340282366920938463463374607431768211466".to_owned(),
                            ))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: radix_mir::MirAggregate {
                            kind: radix_mir::MirAggregateKind::Struct(rec_def),
                            ty: rec_ty,
                            fields: radix_mir::MirAggregateFields::Named(vec![
                                radix_mir::MirNamedOperand {
                                    name: x_sym,
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                },
                            ]),
                        },
                    },
                    span,
                },
                // Mutate stack local before returning to prove aggregate copied the limbs.
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(999))),
                            u256_ty,
                        ),
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // f2() -> [u256]: build [2^128 + 10], clobber local `v = 999`, return list.
    let build_list = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(interner.intern("build_wide_list")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("v")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("xs")),
                ty: list_u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        return_ty: list_u256_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                "340282366920938463463374607431768211466".to_owned(),
                            ))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: radix_mir::MirAggregate {
                            kind: radix_mir::MirAggregateKind::Array,
                            ty: list_u256_ty,
                            fields: radix_mir::MirAggregateFields::Ordered(vec![
                                radix_mir::MirAggregateItem::Operand(MirOperand::Place(
                                    MirPlace::local(MirLocalId(0)),
                                )),
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(999))),
                            u256_ty,
                        ),
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // f0() -> i64:
    //   let mut r = build_wide_record()
    //   let mut xs = build_wide_list()
    //   let one: u256 = 1
    //   let mut i: i64 = 0
    //   while i < 1000 { r.x = r.x + one; xs[0] = xs[0] + one; i = i + 1 }
    //   return if r.x == 2^128 + 1010 && xs[0] == 2^128 + 1010 { 1 } else { 0 }
    let r_field = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(x_sym)],
    };
    let xs_zero = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(0),
        ))],
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("main")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("r")),
                ty: rec_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("xs")),
                ty: list_u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: Some(interner.intern("one")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: Some(interner.intern("i")),
                ty: i64_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: Some(interner.intern("expected")),
                ty: u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(4),
                ty: bool_ty,
                span,
            },
        ],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            callee: MirCallee::Function(MirFunctionId(1)),
                            args: Vec::new(),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            callee: MirCallee::Function(MirFunctionId(2)),
                            args: Vec::new(),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(2)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(1))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                                i64_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(4)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768212466".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            // Loop header (block 1)
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Lt,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                rhs: MirOperand::Constant(MirConstant::Int(1000)),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            // Loop body (block 2): overwrite r.x and xs[0] in place 1,000 times
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(r_field.clone()),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                },
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: r_field.clone(),
                            value: val(
                                MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(2)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(xs_zero.clone()),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                },
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: xs_zero.clone(),
                            value: val(
                                MirValueKind::Operand(MirOperand::Temp(MirTempId(2))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                i64_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            // Check r.x == expected (block 3)
            MirBlock {
                id: MirBlockId(3),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(3)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(r_field),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(3)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(6),
                    },
                    span,
                },
                span,
            },
            // Check xs[0] == expected (block 4)
            MirBlock {
                id: MirBlockId(4),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(4)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(xs_zero),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(4)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(5),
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
                id: MirBlockId(6),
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
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![entry, build_record, build_list],
    };
    // Intentionally omit `WIDE_LIMBS_BOX` to prove struct/list construction and 1,000
    // projected overwrites never box wide values individually in the arena.
    let runtime_syms = [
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
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::WIDE_LIMBS_COPY.name, agg_wide_copy as *const u8),
        (
            crate::abi::WIDE_LIMBS_FROM_U64.name,
            agg_wide_from_u64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            agg_wide_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            agg_wide_binop as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, agg_wide_cmp as *const u8),
        (
            crate::abi::RECORD_NEW_WIDE.name,
            agg_record_new_wide as *const u8,
        ),
        (
            crate::abi::RECORD_SET_WIDE.name,
            agg_record_set_wide as *const u8,
        ),
        (crate::abi::RECORD_GET.name, agg_record_get as *const u8),
        (
            crate::abi::LIST_NEW_WIDE.name,
            agg_list_new_wide as *const u8,
        ),
        (
            crate::abi::LIST_PUSH_WIDE.name,
            agg_list_push_wide as *const u8,
        ),
        (
            crate::abi::LIST_SET_WIDE.name,
            agg_list_set_wide as *const u8,
        ),
        (crate::abi::LIST_GET.name, agg_list_get as *const u8),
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("wide struct + list aggregate program lowers without WIDE_LIMBS_BOX");
    let mut probe = WideAggregateProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
    assert_eq!(probe.overwrite_allocs, 0);
    assert_eq!(probe.in_place_record_overwrites, 1000);
    assert_eq!(probe.in_place_list_overwrites, 1000);
}

unsafe fn agg_map_find_wide(map: &TestWideMap, key: *const u8) -> Option<usize> {
    map.entries.iter().position(|&(_, kb, _, _)| {
        // SAFETY: Both pointers refer to initialized `TestWideHeader` slots.
        unsafe { test_wide_cmp(std::ptr::null(), kb as *const u8, key) == 0 }
    })
}

unsafe extern "C" fn agg_map_new_wide(
    arena: *mut std::ffi::c_void,
    set: i32,
    entry_cap: i64,
    wide_words: i64,
) -> *mut TestWideMap {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let cap = usize::try_from(entry_cap).unwrap_or(0);
    let words = usize::try_from(wide_words).unwrap_or(0);
    let mut map = Box::new(TestWideMap {
        is_set: set == 1,
        entries: Vec::with_capacity(cap),
        wide_storage: Vec::with_capacity(words),
    });
    let ptr = &raw mut *map;
    probe.maps.push(map);
    ptr
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn agg_map_set_wide(
    arena: *mut std::ffi::c_void,
    map: *mut TestWideMap,
    key_tag: i32,
    key: i64,
    key_bits: i32,
    val_tag: i32,
    val: i64,
    val_bits: i32,
) {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let map = unsafe { &mut *map };
    let key_w = u16::try_from(key_bits).expect("key_bits");
    let val_w = u16::try_from(val_bits).expect("val_bits");
    if let Some(at) = unsafe { agg_map_find_wide(map, key as *const u8) } {
        if val_w == 0 {
            probe.in_place_set_reuses += 1;
            return;
        }
        let (h, limbs) = unsafe { test_wide_read(val as *const u8) };
        let limbs_copy = limbs.to_vec();
        let existing_val_ptr = map.entries[at].3 as *mut u8;
        unsafe {
            test_wide_write(
                existing_val_ptr,
                val_w,
                h.signed != 0,
                h.is_bits != 0,
                &limbs_copy,
            );
        }
        map.entries[at].2 = val_tag;
        probe.in_place_map_overwrites += 1;
        return;
    }

    let mut stored_key = key;
    if key_w > 0 {
        let (h, limbs) = unsafe { test_wide_read(key as *const u8) };
        let limbs_copy = limbs.to_vec();
        let words = 1 + handroll::wide_limbs::limb_count(key_w);
        let start = map.wide_storage.len();
        let old_cap = map.wide_storage.capacity();
        map.wide_storage.resize(start + words, 0);
        if map.wide_storage.capacity() != old_cap {
            probe.overwrite_allocs += 1;
        }
        let slot_ptr = unsafe { map.wide_storage.as_mut_ptr().add(start).cast::<u8>() };
        unsafe {
            test_wide_write(slot_ptr, key_w, h.signed != 0, h.is_bits != 0, &limbs_copy);
        }
        stored_key = slot_ptr as i64;
    }
    let mut stored_val = val;
    if val_w > 0 {
        let (h, limbs) = unsafe { test_wide_read(val as *const u8) };
        let limbs_copy = limbs.to_vec();
        let words = 1 + handroll::wide_limbs::limb_count(val_w);
        let start = map.wide_storage.len();
        let old_cap = map.wide_storage.capacity();
        map.wide_storage.resize(start + words, 0);
        if map.wide_storage.capacity() != old_cap {
            probe.overwrite_allocs += 1;
        }
        let slot_ptr = unsafe { map.wide_storage.as_mut_ptr().add(start).cast::<u8>() };
        unsafe {
            test_wide_write(slot_ptr, val_w, h.signed != 0, h.is_bits != 0, &limbs_copy);
        }
        stored_val = slot_ptr as i64;
    }
    debug_assert!(!map.is_set || val_w == 0);
    map.entries.push((key_tag, stored_key, val_tag, stored_val));
}

unsafe extern "C" fn agg_map_get(
    _arena: *mut std::ffi::c_void,
    map: *const TestWideMap,
    _key_tag: i32,
    key: i64,
) -> i64 {
    let map = unsafe { &*map };
    let at = unsafe { agg_map_find_wide(map, key as *const u8) }.expect("map key exists");
    map.entries[at].3
}

unsafe extern "C" fn agg_map_has(
    _arena: *mut std::ffi::c_void,
    map: *const TestWideMap,
    _key_tag: i32,
    key: i64,
) -> i8 {
    let map = unsafe { &*map };
    i8::from(unsafe { agg_map_find_wide(map, key as *const u8) }.is_some())
}

#[test]
fn wide_map_and_set_lifetime_and_repeated_overwrite_execute_without_boxing() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u256_id = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    let u256_ty = MirType::semantic(u256_id);
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let map_u256_ty = MirType::semantic(types.map(u256_id, u256_id));
    let set_u256_ty = MirType::semantic(types.set(u256_id));
    let span = Span::default();

    let mut next_val = 0_u32;
    let mut val = |kind: MirValueKind, ty: MirType| {
        let id = MirValueId(next_val);
        next_val += 1;
        MirValue { id, ty, kind, span }
    };

    // f1() -> Map<u256, u256>: build { (2^128 + 7): (2^128 + 10) }, clobber locals, return map.
    let build_map = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("build_wide_map")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("k")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("v")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: Some(interner.intern("m")),
                ty: map_u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        return_ty: map_u256_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                "340282366920938463463374607431768211463".to_owned(),
                            ))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                "340282366920938463463374607431768211466".to_owned(),
                            ))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(2)),
                        aggregate: radix_mir::MirAggregate {
                            kind: radix_mir::MirAggregateKind::Map,
                            ty: map_u256_ty,
                            fields: radix_mir::MirAggregateFields::Keyed(vec![
                                radix_mir::MirKeyValueOperand {
                                    key: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                },
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(999))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(888))),
                            u256_ty,
                        ),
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
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // f2() -> Set<u256>: build { 2^128 + 7 }, clobber local `k = 999`, return set.
    let build_set = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: Some(interner.intern("build_wide_set")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("k")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("s")),
                ty: set_u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        return_ty: set_u256_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                "340282366920938463463374607431768211463".to_owned(),
                            ))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: radix_mir::MirAggregate {
                            kind: radix_mir::MirAggregateKind::Set,
                            ty: set_u256_ty,
                            fields: radix_mir::MirAggregateFields::Ordered(vec![
                                radix_mir::MirAggregateItem::Operand(MirOperand::Place(
                                    MirPlace::local(MirLocalId(0)),
                                )),
                            ]),
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(999))),
                            u256_ty,
                        ),
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // f0() -> i64:
    //   let mut m = build_wide_map()
    //   let mut s = build_wide_set()
    //   let k: u256 = 2^128 + 7
    //   let one: u256 = 1
    //   let mut i: i64 = 0
    //   while i < 1000 { m[k] = m[k] + one; s.append(k); i = i + 1 }
    //   return if (m[k] == 2^128 + 1010 && s.contains(k)) { 1 } else { 0 }
    let map_at_k = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Place(MirPlace::local(
            MirLocalId(2),
        )))],
    };
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("main")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("m")),
                ty: map_u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("s")),
                ty: set_u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: Some(interner.intern("k")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: Some(interner.intern("one")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: Some(interner.intern("i")),
                ty: i64_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(5),
                name: Some(interner.intern("expected")),
                ty: u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: bool_ty,
                span,
            },
        ],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            callee: MirCallee::Function(MirFunctionId(1)),
                            args: Vec::new(),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            callee: MirCallee::Function(MirFunctionId(2)),
                            args: Vec::new(),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(2)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768211463".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(1))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(4)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                                i64_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(5)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768212466".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Lt,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                rhs: MirOperand::Constant(MirConstant::Int(1000)),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(map_at_k.clone()),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                },
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: map_at_k.clone(),
                            value: val(
                                MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: radix_mir::MirRuntimeCall {
                                intrinsic: radix_mir::MirIntrinsic::Collection(
                                    radix_mir::MirCollectionOp::Append,
                                ),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                ],
                                return_ty: void_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(4)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                i64_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(2)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(map_at_k),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(2)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(6),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(3))),
                        call: radix_mir::MirRuntimeCall {
                            intrinsic: radix_mir::MirIntrinsic::Collection(
                                radix_mir::MirCollectionOp::Contains,
                            ),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            ],
                            return_ty: bool_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(3)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(5),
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
                id: MirBlockId(6),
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
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![entry, build_map, build_set],
    };
    let structs = crate::StructMeta::default();
    // Intentionally omit `WIDE_LIMBS_BOX`, `MAP_NEW`, and `MAP_SET` to prove wide map/set
    // construction, membership checks, and 1,000 overwrites never box wide values individually.
    let runtime_syms = [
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
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::WIDE_LIMBS_COPY.name, agg_wide_copy as *const u8),
        (
            crate::abi::WIDE_LIMBS_FROM_U64.name,
            agg_wide_from_u64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            agg_wide_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            agg_wide_binop as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, agg_wide_cmp as *const u8),
        (crate::abi::MAP_NEW_WIDE.name, agg_map_new_wide as *const u8),
        (crate::abi::MAP_SET_WIDE.name, agg_map_set_wide as *const u8),
        (crate::abi::MAP_GET.name, agg_map_get as *const u8),
        (crate::abi::MAP_HAS.name, agg_map_has as *const u8),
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("wide map + set aggregate program lowers without WIDE_LIMBS_BOX");
    let mut probe = WideAggregateProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
    assert_eq!(probe.overwrite_allocs, 0);
    assert_eq!(probe.in_place_map_overwrites, 1000);
    assert_eq!(probe.in_place_set_reuses, 1000);
}

unsafe extern "C" fn agg_opt_some_wide(
    arena: *mut std::ffi::c_void,
    tag: i32,
    src: *const u8,
    bits: i32,
) -> *const TestWidePresent {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let dst_bits = u16::try_from(bits).expect("opt wide bits");
    let (h, limbs) = unsafe { test_wide_read(src) };
    let limbs_copy = limbs.to_vec();
    let mut cell = Box::new(TestWidePresent {
        tag,
        bits: 0,
        inline_words: [0; 5],
    });
    let inline_ptr = cell.inline_words.as_mut_ptr().cast::<u8>();
    unsafe {
        test_wide_write(
            inline_ptr,
            dst_bits,
            h.signed != 0,
            h.is_bits != 0,
            &limbs_copy,
        );
    }
    cell.bits = inline_ptr as i64;
    let ptr = &raw const *cell;
    probe.optionals.push(cell);
    probe.opt_wide_allocs += 1;
    ptr
}

unsafe extern "C" fn agg_opt_bits(
    _arena: *mut std::ffi::c_void,
    handle: *const TestWidePresent,
) -> i64 {
    unsafe { &*handle }.bits
}

unsafe extern "C" fn agg_opt_bits_or(
    _arena: *mut std::ffi::c_void,
    handle: *const TestWidePresent,
    fallback: i64,
) -> i64 {
    unsafe { handle.as_ref() }.map_or(fallback, |present| present.bits)
}

#[test]
fn wide_optional_lifetime_and_repeated_replacement_execute_without_boxing() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u256_id = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    let u256_ty = MirType::semantic(u256_id);
    let opt_u256_ty = MirType::semantic(types.option(u256_id));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let span = Span::default();

    let mut next_val = 0_u32;
    let mut val = |kind: MirValueKind, ty: MirType| {
        let id = MirValueId(next_val);
        next_val += 1;
        MirValue { id, ty, kind, span }
    };

    // f1() -> Option<u256>: build Some(2^128 + 10), clobber local `v = 999`, return opt.
    let build_opt = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: Some(interner.intern("build_wide_opt")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("v")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("opt")),
                ty: opt_u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: Vec::new(),
        return_ty: opt_u256_ty,
        error_ty: None,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                "340282366920938463463374607431768211466".to_owned(),
                            ))),
                            u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: val(
                            MirValueKind::Option(radix_mir::MirOptionOp::Some(MirOperand::Place(
                                MirPlace::local(MirLocalId(0)),
                            ))),
                            opt_u256_ty,
                        ),
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: val(
                            MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(999))),
                            u256_ty,
                        ),
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                )))),
                span,
            },
            span,
        }],
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // f0() -> i64:
    //   let mut opt = build_wide_opt()
    //   let saved = opt
    //   let one: u256 = 1
    //   let mut i: i64 = 0
    //   while i < 1000 { opt = Some(unwrap(opt) + one); i = i + 1 }
    //   let none_opt: Option<u256> = None
    //   let coalesced: u256 = none_opt ?? expected_final
    //   return if (unwrap(saved) == 2^128 + 10 && unwrap(opt) == coalesced) { 1 } else { 0 }
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("main")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("opt")),
                ty: opt_u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("saved")),
                ty: opt_u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: Some(interner.intern("one")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: Some(interner.intern("i")),
                ty: i64_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: Some(interner.intern("expected_init")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(5),
                name: Some(interner.intern("expected_final")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(6),
                name: Some(interner.intern("none_opt")),
                ty: opt_u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(3),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(4),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(5),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(6),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(7),
                ty: bool_ty,
                span,
            },
        ],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: Some(MirPlace::local(MirLocalId(0))),
                            callee: MirCallee::Function(MirFunctionId(1)),
                            args: Vec::new(),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                    MirLocalId(0),
                                ))),
                                opt_u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(2)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(1))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                                i64_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(4)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768211466".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(5)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768212466".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(6)),
                            value: val(
                                MirValueKind::Option(radix_mir::MirOptionOp::None),
                                opt_u256_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Lt,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                rhs: MirOperand::Constant(MirConstant::Int(1000)),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: val(
                                MirValueKind::Option(radix_mir::MirOptionOp::Unwrap {
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    mode: radix_mir::MirOptionUnwrapMode::Assert,
                                }),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(2)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Temp(MirTempId(1)),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                },
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: val(
                                MirValueKind::Option(radix_mir::MirOptionOp::Some(
                                    MirOperand::Temp(MirTempId(2)),
                                )),
                                opt_u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(3)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                i64_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(3)),
                            value: val(
                                MirValueKind::Option(radix_mir::MirOptionOp::Unwrap {
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    mode: radix_mir::MirOptionUnwrapMode::Assert,
                                }),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(4)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Eq,
                                    lhs: MirOperand::Temp(MirTempId(3)),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                },
                                bool_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(4)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(6),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(4),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(5)),
                            value: val(
                                MirValueKind::Option(radix_mir::MirOptionOp::Unwrap {
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    mode: radix_mir::MirOptionUnwrapMode::Assert,
                                }),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(6)),
                            value: val(
                                MirValueKind::Option(radix_mir::MirOptionOp::Coalesce {
                                    value: MirOperand::Place(MirPlace::local(MirLocalId(6))),
                                    fallback: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                                }),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(7)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Eq,
                                    lhs: MirOperand::Temp(MirTempId(5)),
                                    rhs: MirOperand::Temp(MirTempId(6)),
                                },
                                bool_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(7)),
                        then_block: MirBlockId(5),
                        else_block: MirBlockId(6),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(5),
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
                id: MirBlockId(6),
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
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![entry, build_opt],
    };
    let structs = crate::StructMeta::default();
    // Intentionally omit `WIDE_LIMBS_BOX` and `OPT_SOME` to prove wide optional construction,
    // coalescing, and 1,000 replacements use optional-owned inline storage exclusively.
    let runtime_syms = [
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
        (crate::abi::TRAP.name, trap_value as *const u8),
        (crate::abi::WIDE_LIMBS_COPY.name, agg_wide_copy as *const u8),
        (
            crate::abi::WIDE_LIMBS_FROM_U64.name,
            agg_wide_from_u64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            agg_wide_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            agg_wide_binop as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, agg_wide_cmp as *const u8),
        (
            crate::abi::OPT_SOME_WIDE.name,
            agg_opt_some_wide as *const u8,
        ),
        (crate::abi::OPT_BITS.name, agg_opt_bits as *const u8),
        (crate::abi::OPT_BITS_OR.name, agg_opt_bits_or as *const u8),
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("wide optional program lowers without WIDE_LIMBS_BOX or OPT_SOME");
    let mut probe = WideAggregateProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
    assert_eq!(probe.opt_wide_allocs, 1001);
}

unsafe extern "C" fn agg_wide_from_i64(
    _arena: *const std::ffi::c_void,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let dst_bits = u16::try_from(bits).expect("bits");
    let count = handroll::wide_limbs::limb_count(dst_bits);
    let mut limbs = vec![0_u64; count];
    if value < 0 {
        limbs.fill(u64::MAX);
    }
    limbs[0] = value.cast_unsigned();
    if is_bits != 0
        && let Some(top) = limbs.last_mut()
    {
        *top &= handroll::wide_limbs::top_limb_mask(dst_bits);
    }
    // SAFETY: Caller supplies a stack slot sized for `dst_bits`.
    unsafe { test_wide_write(out, dst_bits, signed != 0, is_bits != 0, &limbs) };
}

unsafe extern "C" fn agg_map_new(arena: *mut std::ffi::c_void, set: i32) -> *mut TestWideMap {
    unsafe { agg_map_new_wide(arena, set, 0, 0) }
}

unsafe extern "C" fn agg_map_has_text(
    _arena: *mut std::ffi::c_void,
    map: *const TestWideMap,
    _key_tag: i32,
    key: i64,
) -> i8 {
    let map = unsafe { &*map };
    let target =
        unsafe { std::slice::from_raw_parts((key as *const u8).add(8), *(key as *const usize)) };
    let found = map.entries.iter().any(|&(_, kb, _, _)| {
        let existing =
            unsafe { std::slice::from_raw_parts((kb as *const u8).add(8), *(kb as *const usize)) };
        existing == target
    });
    i8::from(found)
}

unsafe extern "C" fn agg_map_get_open_text(
    arena: *mut std::ffi::c_void,
    map: *const TestWideMap,
    _key_tag: i32,
    key: i64,
) -> *const TestWidePresent {
    let map = unsafe { &*map };
    let target =
        unsafe { std::slice::from_raw_parts((key as *const u8).add(8), *(key as *const usize)) };
    for &(_, kb, vt, vb) in &map.entries {
        let existing =
            unsafe { std::slice::from_raw_parts((kb as *const u8).add(8), *(kb as *const usize)) };
        if existing == target {
            if i64::from(vt) == crate::abi::TAG_WIDE_INT
                || i64::from(vt) == crate::abi::TAG_WIDE_BITS
            {
                return unsafe { agg_opt_some_wide(arena, vt, vb as *const u8, 256) };
            }
            let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
            let cell = Box::new(TestWidePresent {
                tag: vt,
                bits: vb,
                inline_words: [0; 5],
            });
            let ptr = &raw const *cell;
            probe.optionals.push(cell);
            return ptr;
        }
    }
    std::ptr::null()
}

unsafe extern "C" fn agg_dyn_box(
    arena: *mut std::ffi::c_void,
    tag: i32,
    bits: i64,
) -> *const TestWidePresent {
    let probe = unsafe { &mut *arena.cast::<WideAggregateProbe>() };
    let cell = Box::new(TestWidePresent {
        tag,
        bits,
        inline_words: [0; 5],
    });
    let ptr = &raw const *cell;
    probe.optionals.push(cell);
    ptr
}

unsafe extern "C" fn agg_union_has_tag(
    _arena: *mut std::ffi::c_void,
    handle: *const TestWidePresent,
    tag: i32,
) -> i8 {
    i8::from(unsafe { handle.as_ref() }.is_some_and(|p| p.tag == tag))
}

unsafe extern "C" fn agg_union_is_struct(
    _arena: *mut std::ffi::c_void,
    _handle: *const TestWidePresent,
    _name: *const u8,
) -> i8 {
    0
}

unsafe extern "C" fn agg_trap_conversion_text(_arena: *mut std::ffi::c_void, _text: *const u8) {}

#[test]
fn wide_valor_struct_conversion_and_repeated_replacement_execute_without_boxing() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let u256_id = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(256));
    let u256_ty = MirType::semantic(u256_id);
    let text_id = types.primitive(Primitive::String);
    let text_ty = MirType::semantic(text_id);
    let valor_ty = MirType::semantic(types.primitive(Primitive::Value));
    let map_ty = MirType::semantic(types.map(text_id, u256_id));
    let i64_ty = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let rec_def = radix_hir::DefId(88);
    let x_sym = interner.intern("x");
    let rec_ty = MirType::semantic(types.intern(radix_types::Type::Struct(rec_def)));
    let span = Span::default();

    let mut structs = crate::StructMeta::default();
    structs.names.insert(rec_def, "WideValorBox".to_owned());
    structs.order.insert(rec_def, vec![x_sym]);
    structs
        .fields
        .insert(rec_def, [(x_sym, u256_ty)].into_iter().collect());

    let mut next_val = 0_u32;
    let mut val = |kind: MirValueKind, ty: MirType| {
        let id = MirValueId(next_val);
        next_val += 1;
        MirValue { id, ty, kind, span }
    };

    let r_field = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(3)),
        projections: vec![MirProjection::Field(x_sym)],
    };

    // main() -> i64:
    //   let mut src: u256 = 2^128 + 10
    //   let m: Map<text, u256> = { "x": src }
    //   src = 999
    //   let v: valor = convert(m -> valor)
    //   let mut r: WideValorBox = convert(v -> WideValorBox)
    //   for i in 0..1000 { r.x = r.x + 1 }
    //   return if r.x == 2^128 + 1010 { 1 } else { 0 }
    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("main")),
        params: Vec::new(),
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: Some(interner.intern("src")),
                ty: u256_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: Some(interner.intern("m")),
                ty: map_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(2),
                name: Some(interner.intern("v")),
                ty: valor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(3),
                name: Some(interner.intern("r")),
                ty: rec_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(4),
                name: Some(interner.intern("one")),
                ty: u256_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(5),
                name: Some(interner.intern("i")),
                ty: i64_ty,
                mutable: true,
                span,
            },
            MirLocal {
                id: MirLocalId(6),
                name: Some(interner.intern("expected")),
                ty: u256_ty,
                mutable: false,
                span,
            },
        ],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: bool_ty,
                span,
            },
            MirTemp {
                id: MirTempId(1),
                ty: u256_ty,
                span,
            },
            MirTemp {
                id: MirTempId(2),
                ty: bool_ty,
                span,
            },
        ],
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768211466".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: radix_mir::MirAggregate {
                                kind: radix_mir::MirAggregateKind::Map,
                                ty: map_ty,
                                fields: radix_mir::MirAggregateFields::Keyed(vec![
                                    radix_mir::MirKeyValueOperand {
                                        key: MirOperand::Constant(MirConstant::String(x_sym)),
                                        value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    },
                                ]),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(999))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(2))),
                            call: radix_mir::MirRuntimeCall {
                                intrinsic: radix_mir::MirIntrinsic::Convert(
                                    radix_mir::MirConversion {
                                        store: None,
                                        flavor: radix_mir::MirConversionFlavor::Runtime,
                                        source_ty: map_ty,
                                        target_ty: valor_ty,
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    },
                                ),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                                return_ty: valor_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(3))),
                            call: radix_mir::MirRuntimeCall {
                                intrinsic: radix_mir::MirIntrinsic::Convert(
                                    radix_mir::MirConversion {
                                        store: None,
                                        flavor: radix_mir::MirConversionFlavor::Runtime,
                                        source_ty: valor_ty,
                                        target_ty: rec_ty,
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    },
                                ),
                                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                                return_ty: rec_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(4)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(1))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(5)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                                i64_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(6)),
                            value: val(
                                MirValueKind::Operand(MirOperand::Constant(MirConstant::Magnus(
                                    "340282366920938463463374607431768212466".to_owned(),
                                ))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Lt,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                                rhs: MirOperand::Constant(MirConstant::Int(1000)),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(0)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(2),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(1)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(r_field.clone()),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                },
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: r_field.clone(),
                            value: val(
                                MirValueKind::Operand(MirOperand::Temp(MirTempId(1))),
                                u256_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(5)),
                            value: val(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(5))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                i64_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(3),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(2)),
                        value: val(
                            MirValueKind::Binary {
                                op: MirBinOp::Eq,
                                lhs: MirOperand::Place(r_field),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(6))),
                            },
                            bool_ty,
                        ),
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(MirTempId(2)),
                        then_block: MirBlockId(4),
                        else_block: MirBlockId(5),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(4),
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
                id: MirBlockId(5),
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
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let _ = text_ty;
    let program = MirProgram {
        functions: vec![entry],
    };
    // Intentionally omit `WIDE_LIMBS_BOX`, `RECORD_NEW`, and `RECORD_SET` to prove open-data
    // record conversion and 1,000 repeated field overwrites stay in record-owned storage.
    let runtime_syms = [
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
        (crate::abi::TRAP.name, trap_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_TEXT.name,
            agg_trap_conversion_text as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_COPY.name, agg_wide_copy as *const u8),
        (
            crate::abi::WIDE_LIMBS_FROM_I64.name,
            agg_wide_from_i64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_U64.name,
            agg_wide_from_u64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            agg_wide_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            agg_wide_binop as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, agg_wide_cmp as *const u8),
        (
            crate::abi::RECORD_NEW_WIDE.name,
            agg_record_new_wide as *const u8,
        ),
        (
            crate::abi::RECORD_SET_WIDE.name,
            agg_record_set_wide as *const u8,
        ),
        (crate::abi::RECORD_GET.name, agg_record_get as *const u8),
        (crate::abi::MAP_NEW.name, agg_map_new as *const u8),
        (crate::abi::MAP_NEW_WIDE.name, agg_map_new_wide as *const u8),
        (crate::abi::MAP_SET_WIDE.name, agg_map_set_wide as *const u8),
        (crate::abi::MAP_HAS.name, agg_map_has_text as *const u8),
        (
            crate::abi::MAP_GET_OPEN.name,
            agg_map_get_open_text as *const u8,
        ),
        (crate::abi::DYN_BOX.name, agg_dyn_box as *const u8),
        (
            crate::abi::UNION_HAS_TAG.name,
            agg_union_has_tag as *const u8,
        ),
        (
            crate::abi::UNION_IS_STRUCT.name,
            agg_union_is_struct as *const u8,
        ),
        (crate::abi::OPT_BITS_OR.name, agg_opt_bits_or as *const u8),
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("valor -> wide struct conversion lowers without WIDE_LIMBS_BOX or RECORD_SET");
    let mut probe = WideAggregateProbe::default();
    let mut cell = [0_i64; 2];
    // SAFETY: `probe` lives for the duration of the JIT call.
    let status = unsafe { (jit.value_entry())((&raw mut probe).cast(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
    assert_eq!(probe.overwrite_allocs, 0);
    assert_eq!(probe.in_place_record_overwrites, 1000);
}

// Per-thread `PARSE_STATUS`/`WIDE_HI` state for the site-less narrow-store stubs below.
thread_local! {
    static TEST_NARROW_STORE_HI: std::cell::Cell<i64> = const { std::cell::Cell::new(0) };
    static TEST_NARROW_STORE_STATUS: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

unsafe extern "C" fn test_wide_limbs_to_narrow_store(
    arena: *const std::ffi::c_void,
    handle: i64,
    lo_lo: i64,
    lo_hi: i64,
    hi_lo: i64,
    hi_hi: i64,
    policy: i32,
    _trap: *const u8,
    _trap_len: i64,
) -> i64 {
    assert!(
        arena.is_null(),
        "siteless narrow store must not require an arena"
    );
    // The bound halves are bit patterns, not signed halves.
    let lo = i128::from(lo_lo.cast_unsigned()) | (i128::from(lo_hi.cast_unsigned()) << 64);
    let hi = i128::from(hi_lo.cast_unsigned()) | (i128::from(hi_hi.cast_unsigned()) << 64);
    // SAFETY: Stack slot allocated by lowered CLIF functions.
    let (header, limbs) = unsafe { test_wide_read(handle as *const u8) };
    let stored = handroll::wide_limbs::limbs_narrow_store(
        limbs,
        header.bits,
        header.signed != 0,
        lo,
        hi,
        policy,
    );
    let value = stored.unwrap_or(lo);
    TEST_NARROW_STORE_HI.set((value >> 64) as i64);
    TEST_NARROW_STORE_STATUS.set(i32::from(stored.is_none()));
    value as i64
}

unsafe extern "C" fn test_wide_hi(_arena: *const std::ffi::c_void) -> i64 {
    TEST_NARROW_STORE_HI.get()
}

unsafe extern "C" fn test_parse_status(_arena: *const std::ffi::c_void) -> i32 {
    TEST_NARROW_STORE_STATUS.get()
}

#[test]
fn narrow_store_stub_state_is_thread_local() {
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        for value in [1, 2] {
            let barrier = &barrier;
            scope.spawn(move || {
                TEST_NARROW_STORE_HI.set(value);
                TEST_NARROW_STORE_STATUS.set(value as i32);
                barrier.wait();
                assert_eq!(unsafe { test_wide_hi(std::ptr::null()) }, value);
                assert_eq!(unsafe { test_parse_status(std::ptr::null()) }, value as i32);
            });
        }
    });
}

unsafe extern "C" fn test_wide_from_i64(
    _arena: *const std::ffi::c_void,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let dst_bits = u16::try_from(bits).expect("bits");
    let count = handroll::wide_limbs::limb_count(dst_bits);
    let mut limbs = vec![0_u64; count];
    if value < 0 {
        limbs.fill(u64::MAX);
    }
    limbs[0] = value.cast_unsigned();
    // SAFETY: Caller supplies a stack slot sized for `dst_bits`.
    unsafe { test_wide_write(out, dst_bits, signed != 0, is_bits != 0, &limbs) };
}

unsafe extern "C" fn narrow_overflow_trap(
    _arena: *mut std::ffi::c_void,
    text: *const u8,
    len: i64,
) {
    // SAFETY: The JIT passes a live static diagnostic and its byte length.
    let bytes = unsafe { std::slice::from_raw_parts(text, usize::try_from(len).unwrap()) };
    eprintln!("{}", std::str::from_utf8(bytes).unwrap());
    std::process::exit(86);
}

unsafe extern "C" fn narrow_overflow_trap_text(_arena: *mut std::ffi::c_void, handle: *const u8) {
    // SAFETY: The JIT passes a live text handle (inline `[i64 len][bytes]` or `TextView`).
    let word0 = unsafe { std::ptr::read_unaligned(handle.cast::<i64>()) };
    let bytes = if word0 < 0 {
        let len = usize::try_from(word0 & ((1_i64 << 62) - 1)).unwrap();
        let ptr = unsafe { *handle.add(8).cast::<*const u8>() };
        unsafe { std::slice::from_raw_parts(ptr, len) }
    } else {
        let len = usize::try_from(word0).unwrap();
        unsafe { std::slice::from_raw_parts(handle.add(8), len) }
    };
    eprintln!("{}", std::str::from_utf8(bytes).unwrap());
    std::process::exit(86);
}

#[test]
fn node_free_wide_narrow_store_overflow_traps() {
    for route in ["direct", "operand"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "lower::wide_limbs::wide_limbs_jit_test::node_free_wide_chain_assigns_store_through_the_runtime_narrow_store", "--nocapture"])
            .env("RADIX_TEST_NARROW_OVERFLOW", route)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(86), "{route}: {output:?}");
        assert_eq!(
            String::from_utf8(output.stderr).unwrap().trim(),
            "integer overflow"
        );
    }
}

/// A node-free `assign` of a wide-limbs result into an integer slot converts through the
/// runtime narrow store (destination bounds, wrapping/saturating policy, trapping status)
/// instead of storing the limbs address or declining the representation mismatch: direct
/// and operand-routed values, signed and unsigned destinations, the `i64` low edge, ranged
/// wrapping/saturation, and a wide `saturating<u64>` carrier slot all keep exact values.
#[test]
fn node_free_wide_chain_assigns_store_through_the_runtime_narrow_store() {
    let mut types = TypeTable::new();
    let wide_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let i64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let wrap_ty = MirType::semantic(types.ranged_int(
        radix_types::IntPolicy::Wrapping,
        NumericWidth::I32,
        0,
        100,
    ));
    let sat_ty = MirType::semantic(types.ranged_int(
        radix_types::IntPolicy::Saturating,
        NumericWidth::I64,
        -3,
        7,
    ));
    let saturating_u64_ty =
        MirType::semantic(types.intern(radix_types::Type::SaturatingWord(NumericWidth::U64)));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let span = Span::default();
    let mut interner = Interner::new();
    // One builder owns the value-id counter, so no two closures borrow it at once.
    struct Values {
        next: u32,
        span: Span,
    }
    impl Values {
        fn val(&mut self, kind: MirValueKind, ty: MirType) -> MirValue {
            let id = MirValueId(self.next);
            self.next += 1;
            MirValue {
                id,
                ty,
                kind,
                span: self.span,
            }
        }
        fn int_val(&mut self, value: i64, ty: MirType) -> MirValue {
            self.val(
                MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(value))),
                ty,
            )
        }
        fn add_wide(&mut self, lhs: u32, rhs: u32, wide_ty: MirType) -> MirValue {
            self.val(
                MirValueKind::Binary {
                    op: MirBinOp::Add,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(lhs))),
                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(rhs))),
                },
                wide_ty,
            )
        }
    }
    let mut values = Values { next: 0, span };
    let assign = |place: MirPlace, value: MirValue| MirStatement {
        kind: MirStatementKind::Assign { place, value },
        span,
    };

    // f() -> i64:
    //   let int a <- 2000000000; let int b <- 3000000000
    //   let i64 v <- a + b            (direct node-free wide assign, trapping i64 bounds)
    //   let signed[128] w <- a + b    (a wide slot keeps its handle)
    //   let i64 v2 <- w               (a node-free assign routed through an operand)
    //   let u64 u <- a + b            (unsigned trapping bounds)
    //   let int n <- i64::MIN; let int z <- 0
    //   let i64 e <- n + z            (the i64 low edge stays exact)
    //   let wrapping<0..100> r <- a + b     (5000000000 wraps to 50)
    //   let saturating<-3..7> s <- a + b    (5000000000 saturates to 7)
    //   let saturating<u64> g <- a + b      (wide carrier slot keeps 5000000000)
    //   return the conjunction of the seven value checks
    let a = 0_u32;
    let b = 1_u32;
    let v = 2_u32;
    let w = 3_u32;
    let v2 = 4_u32;
    let u = 5_u32;
    let n = 6_u32;
    let z = 7_u32;
    let e = 8_u32;
    let r = 9_u32;
    let s = 10_u32;
    let g = 11_u32;
    let checks = [
        (v, 5000000000_i64),
        (v2, 5000000000),
        (u, 5000000000),
        (e, i64::MIN),
        (r, 50),
        (s, 7),
    ];
    let mut temps = Vec::new();
    let mut statements = vec![
        assign(
            MirPlace::local(MirLocalId(a)),
            values.int_val(2000000000, int_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(b)),
            values.int_val(3000000000, int_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(v)),
            values.add_wide(a, b, wide_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(w)),
            values.add_wide(a, b, wide_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(v2)),
            values.val(
                MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(w)))),
                i64_ty,
            ),
        ),
        assign(
            MirPlace::local(MirLocalId(u)),
            values.add_wide(a, b, wide_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(n)),
            values.int_val(i64::MIN, int_ty),
        ),
        assign(MirPlace::local(MirLocalId(z)), values.int_val(0, int_ty)),
        assign(
            MirPlace::local(MirLocalId(e)),
            values.add_wide(n, z, wide_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(r)),
            values.add_wide(a, b, wide_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(s)),
            values.add_wide(a, b, wide_ty),
        ),
        assign(
            MirPlace::local(MirLocalId(g)),
            values.add_wide(a, b, wide_ty),
        ),
    ];
    let overflow = std::env::var("RADIX_TEST_NARROW_OVERFLOW").ok();
    if let Some(route) = overflow.as_deref() {
        let (lhs, rhs) = if route == "operand" {
            (i64::MIN, -1)
        } else {
            (i64::MAX, 1)
        };
        statements[0] = assign(MirPlace::local(MirLocalId(a)), values.int_val(lhs, int_ty));
        statements[1] = assign(MirPlace::local(MirLocalId(b)), values.int_val(rhs, int_ty));
        if route == "operand" {
            statements.remove(2);
        }
    }
    // Check temps 0..5 hold the six narrow-store value booleans, temp 6 the
    // `saturating<u64>` wide-slot check, and temp 7 their conjunction.
    for (index, (slot, expected)) in checks.iter().enumerate() {
        let id = MirTempId(u32::try_from(index).expect("check temp"));
        temps.push(MirTemp {
            id,
            ty: bool_ty,
            span,
        });
        statements.push(assign(
            MirPlace::temp(id),
            values.val(
                MirValueKind::Binary {
                    op: MirBinOp::Eq,
                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(*slot))),
                    rhs: MirOperand::Constant(MirConstant::Int(*expected)),
                },
                bool_ty,
            ),
        ));
    }
    let g_check = MirTempId(6);
    temps.push(MirTemp {
        id: g_check,
        ty: bool_ty,
        span,
    });
    statements.push(assign(
        MirPlace::temp(g_check),
        values.val(
            MirValueKind::Binary {
                op: MirBinOp::Eq,
                lhs: MirOperand::Place(MirPlace::local(MirLocalId(g))),
                rhs: MirOperand::Constant(MirConstant::UInt(5000000000)),
            },
            bool_ty,
        ),
    ));
    let all = MirTempId(7);
    temps.push(MirTemp {
        id: all,
        ty: bool_ty,
        span,
    });
    let mut fold = MirOperand::Temp(MirTempId(0));
    for index in 1_u32..=6 {
        statements.push(assign(
            MirPlace::temp(all),
            values.val(
                MirValueKind::Binary {
                    op: MirBinOp::And,
                    lhs: fold,
                    rhs: MirOperand::Temp(MirTempId(index)),
                },
                bool_ty,
            ),
        ));
        fold = MirOperand::Temp(all);
    }

    let entry = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: Some(interner.intern("main")),
        params: Vec::new(),
        locals: vec![
            ("a", a, int_ty),
            ("b", b, int_ty),
            ("v", v, i64_ty),
            ("w", w, wide_ty),
            ("v2", v2, i64_ty),
            ("u", u, u64_ty),
            ("n", n, int_ty),
            ("z", z, int_ty),
            ("e", e, i64_ty),
            ("r", r, wrap_ty),
            ("s", s, sat_ty),
            ("g", g, saturating_u64_ty),
        ]
        .into_iter()
        .map(|(text, id, ty)| MirLocal {
            id: MirLocalId(id),
            name: Some(interner.intern(text)),
            ty,
            mutable: true,
            span,
        })
        .collect(),
        temps,
        return_ty: i64_ty,
        error_ty: None,
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Temp(all),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span,
                },
                span,
            },
            MirBlock {
                id: MirBlockId(1),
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
                id: MirBlockId(2),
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
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let program = MirProgram {
        functions: vec![entry],
    };
    let structs = crate::StructMeta::default();
    let runtime_syms = [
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
            crate::abi::TRAP.name,
            if overflow.is_some() {
                narrow_overflow_trap as *const u8
            } else {
                trap_value as *const u8
            },
        ),
        (
            crate::abi::WIDE_LIMBS_COPY.name,
            test_wide_copy as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_U64.name,
            test_wide_from_u64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_I64.name,
            test_wide_from_i64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            test_wide_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            test_wide_binop as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, test_wide_cmp as *const u8),
        (
            crate::abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            test_wide_limbs_to_narrow_store as *const u8,
        ),
        (crate::abi::WIDE_HI.name, test_wide_hi as *const u8),
        (
            crate::abi::PARSE_STATUS.name,
            test_parse_status as *const u8,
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("node-free wide assigns lower without a representation mismatch");
    let mut cell = [0_i64; 2];
    // SAFETY: No arena-allocating runtime helper is invoked by `entry`.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell, [crate::abi::TAG_INT, 1]);
}

unsafe extern "C" fn test_wide_from_i128(
    _arena: *const std::ffi::c_void,
    out: *mut u8,
    low: i64,
    high: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let bits = u16::try_from(bits).expect("bits");
    let value = i128::from(low.cast_unsigned()) | (i128::from(high.cast_unsigned()) << 64);
    let limbs = handroll::wide_limbs::limbs_from_i128_buf(value, bits);
    // SAFETY: Caller supplies a stack slot sized for `bits`.
    unsafe { test_wide_write(out, bits, signed != 0, is_bits != 0, &limbs) };
}

/// A `b64` read as exact `u64`, promoted into a wide (128-bit) intermediate and narrowed back
/// through the checked conversion: the executed image must hand back the whole value, including
/// the upper half above `i64::MAX` that a signed carrier would lose.
fn limb_promotion_program(types: &mut TypeTable, lhs: u64, rhs: u64, expected: u64) -> MirProgram {
    let span = Span::default();
    let bits64 = MirType::semantic(types.bits(BitsWidth::B64));
    let u64_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let u128_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(128)));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let convert = |source_ty, target_ty| MirRuntimeCall {
        intrinsic: MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty,
            target_ty,
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        }),
        args: Vec::new(),
        return_ty: target_ty,
    };
    let mut read = convert(bits64, u64_ty);
    read.args = vec![MirOperand::Constant(MirConstant::UInt(lhs))];
    let mut second_read = convert(bits64, u64_ty);
    second_read.args = vec![MirOperand::Constant(MirConstant::UInt(rhs))];
    let mut narrow = convert(u128_ty, u64_ty);
    narrow.args = vec![MirOperand::Temp(MirTempId(2))];
    let mut value_id = 0_u32;
    let mut next_value = |kind, ty| {
        let value = MirValue {
            id: MirValueId(value_id),
            ty,
            span,
            kind,
        };
        value_id += 1;
        value
    };
    let temps = [
        (MirTempId(0), u64_ty),
        (MirTempId(1), u64_ty),
        (MirTempId(2), u128_ty),
        (MirTempId(3), u64_ty),
        (MirTempId(4), bool_ty),
    ]
    .into_iter()
    .map(|(id, ty)| MirTemp { id, ty, span })
    .collect();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(MirTempId(0))),
                            call: read,
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(MirTempId(1))),
                            call: second_read,
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(2)),
                            value: next_value(
                                MirValueKind::Binary {
                                    op: MirBinOp::Add,
                                    lhs: MirOperand::Temp(MirTempId(0)),
                                    rhs: MirOperand::Temp(MirTempId(1)),
                                },
                                u128_ty,
                            ),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(MirTempId(3))),
                            call: narrow,
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(4)),
                            value: next_value(
                                MirValueKind::Binary {
                                    op: MirBinOp::Eq,
                                    lhs: MirOperand::Temp(MirTempId(3)),
                                    rhs: MirOperand::Constant(MirConstant::UInt(expected)),
                                },
                                bool_ty,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(4)))),
                    span,
                },
                span,
            }],
            return_ty: bool_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    }
}

/// Execute one promotion image, handing an uncaught checked-narrowing failure to `trap`.
fn run_limb_promotion_image(
    program: &MirProgram,
    types: &TypeTable,
    interner: &Interner,
    trap: *const u8,
) -> [i64; 2] {
    let structs = crate::StructMeta::default();
    let runtime_syms = [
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
        (crate::abi::TRAP.name, trap),
        (crate::abi::TRAP_CONVERSION.name, trap),
        (crate::abi::TRAP_CONVERSION_TEXT.name, trap),
        (crate::abi::TRAP_CONVERSION_FAULT.name, trap),
        (
            crate::abi::WIDE_LIMBS_FROM_I128.name,
            test_wide_from_i128 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_COPY.name,
            test_wide_copy as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            test_wide_binop as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            test_wide_limbs_to_narrow_store as *const u8,
        ),
        (crate::abi::WIDE_HI.name, test_wide_hi as *const u8),
        (
            crate::abi::PARSE_STATUS.name,
            test_parse_status as *const u8,
        ),
    ];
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("promoted wide arithmetic and checked narrowing lower");
    let mut cell = [0_i64; 2];
    // SAFETY: the token callback ignores the arena and `cell` holds the two shim words.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    cell
}

#[test]
fn limb_promotion_keeps_checked_narrowed_values_above_i64_max() {
    let interner = Interner::new();
    for (lhs, rhs, expected) in [
        (u64::MAX, 0, u64::MAX),
        (0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff, u64::MAX),
        (0x8000_0000_0000_0001, 0x7fff_ffff_ffff_fffe, u64::MAX),
        (0, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
    ] {
        let mut types = TypeTable::new();
        let program = limb_promotion_program(&mut types, lhs, rhs, expected);
        let cell = run_limb_promotion_image(&program, &types, &interner, trap_value as *const u8);
        assert_eq!(cell, [crate::abi::TAG_BOOL, 1], "{lhs} + {rhs}");
    }
}

#[test]
fn limb_promotion_checked_narrowing_refuses_a_result_above_u64() {
    const CHILD: &str = "RADIX_TEST_LIMB_PROMOTION_OVERFLOW";
    if std::env::var_os(CHILD).is_some() {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let program = limb_promotion_program(&mut types, u64::MAX, 1, u64::MAX);
        run_limb_promotion_image(
            &program,
            &types,
            &interner,
            narrow_overflow_trap_text as *const u8,
        );
        panic!("out-of-range widened result returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lower::wide_limbs::wide_limbs_jit_test::limb_promotion_checked_narrowing_refuses_a_result_above_u64", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(86), "{output:?}");
    assert_eq!(
        String::from_utf8(output.stderr).unwrap().trim(),
        "integer overflow"
    );
}

// -------------------------------------------------------------------------
// Ruled wide bits conversion rows: `bN ↦ uM` (`M ≥ N`, `M > 64`) zero-extends
// into the unsigned wide limbs, and `bits[N] ↦ int` (`N > 64`) narrows through
// the whole magnitude and takes the conversion failure route on overflow.
// -------------------------------------------------------------------------

/// A single explicit conversion statement destination/builder pair used below.
fn bits_widening_convert_call(
    source_ty: MirType,
    target_ty: MirType,
    argument: MirOperand,
    recovery: Option<MirConstant>,
) -> MirRuntimeCall {
    MirRuntimeCall {
        intrinsic: MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty,
            target_ty,
            params: Vec::new(),
            recovery: recovery.map(MirOperand::Constant),
            recovery_block: None,
            struct_defaults: Vec::new(),
        }),
        args: vec![argument],
        return_ty: target_ty,
    }
}

/// One function returning a bare `int`:
///   let bits_src: SOURCE ← PATTERN
///   return bits_src ↦ TARGET ⊥ DEFAULT
fn bits_widening_convert_program(
    types: &mut TypeTable,
    source: BitsWidth,
    target: MirType,
    pattern: MirConstant,
    recovery: Option<MirConstant>,
) -> MirProgram {
    let span = Span::default();
    let source_ty = MirType::semantic(types.bits(source));
    let bare_int = MirType::semantic(types.primitive(Primitive::Int));
    let mut interner = Interner::new();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: Some(interner.intern("bits_widen")),
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: Some(interner.intern("bits_src")),
                    ty: source_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: Some(interner.intern("narrowed")),
                    ty: target.clone(),
                    mutable: false,
                    span,
                },
            ],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                ty: source_ty,
                                kind: MirValueKind::Operand(MirOperand::Constant(pattern)),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::local(MirLocalId(1))),
                            call: bits_widening_convert_call(
                                source_ty,
                                target,
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                recovery,
                            ),
                        },
                        span,
                    },
                ],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(1),
                    )))),
                    span,
                },
                span,
            }],
            return_ty: bare_int,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    }
}

/// One function returning a bare `int` that converts a narrow bits value into a
/// wide unsigned target and reports whether the executed limbs equal `expected`:
///   let bits_src: SOURCE ← PATTERN
///   let wide: TARGET ← bits_src ↦ TARGET
///   let expected: TARGET ← EXPECTED
///   return (wide ≡ expected) ↦ int
fn bits_zero_extend_program(
    types: &mut TypeTable,
    source: BitsWidth,
    target_bits: u16,
    pattern: MirConstant,
    expected: &str,
) -> MirProgram {
    let span = Span::default();
    let source_ty = MirType::semantic(types.bits(source));
    let wide_ty = MirType::semantic(
        types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(target_bits)),
    );
    let bare_int = MirType::semantic(types.primitive(Primitive::Int));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let mut interner = Interner::new();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: Some(interner.intern("bits_zero_extend")),
            params: Vec::new(),
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: Some(interner.intern("bits_src")),
                    ty: source_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: Some(interner.intern("wide")),
                    ty: wide_ty.clone(),
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: MirLocalId(2),
                    name: Some(interner.intern("expected")),
                    ty: wide_ty.clone(),
                    mutable: false,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: bool_ty,
                span,
            }],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    ty: source_ty,
                                    kind: MirValueKind::Operand(MirOperand::Constant(pattern)),
                                    span,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::local(MirLocalId(1))),
                                call: bits_widening_convert_call(
                                    source_ty,
                                    wide_ty.clone(),
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    None,
                                ),
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(2)),
                                value: MirValue {
                                    id: MirValueId(1),
                                    ty: wide_ty,
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Magnus(expected.to_owned()),
                                    )),
                                    span,
                                },
                            },
                            span,
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(MirTempId(0)),
                                value: MirValue {
                                    id: MirValueId(2),
                                    ty: bool_ty,
                                    kind: MirValueKind::Binary {
                                        op: MirBinOp::Eq,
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
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Temp(MirTempId(0)),
                            then_block: MirBlockId(1),
                            else_block: MirBlockId(2),
                        },
                        span,
                    },
                    span,
                },
                MirBlock {
                    id: MirBlockId(1),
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
                    id: MirBlockId(2),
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
            return_ty: bare_int,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }],
    }
}

unsafe extern "C" fn test_wide_reinterpret(
    arena: *const std::ffi::c_void,
    out: *mut u8,
    operand: *const u8,
    dst_bits: i32,
    dst_signed: i32,
    dst_is_bits: i32,
) {
    assert!(
        arena.is_null(),
        "siteless reinterpret must not require an arena"
    );
    let dst_bits = u16::try_from(dst_bits).expect("reinterpret dst bits");
    // SAFETY: Stack slots allocated by lowered CLIF functions.
    let (src_header, limbs) = unsafe { test_wide_read(operand) };
    if src_header.bits == 129 && dst_signed == 0 && dst_is_bits == 0 {
        assert_eq!(dst_bits, 200, "wide widening uses destination width");
        // SAFETY: this test's destination is a 200-bit stack slot.
        unsafe {
            out.add(std::mem::size_of::<TestWideHeader>())
                .cast::<u64>()
                .add(3)
                .write(u64::MAX)
        };
    }
    // SAFETY: Stack slot allocated by lowered CLIF functions; missing limbs zero-fill.
    unsafe { test_wide_write(out, dst_bits, dst_signed != 0, dst_is_bits != 0, limbs) };
    if src_header.bits == 129 && dst_bits == 200 {
        // SAFETY: the destination was initialized above.
        let (header, written) = unsafe { test_wide_read(out) };
        assert_eq!((header.bits, header.limb_count), (200, 4));
        assert_eq!(&written[..limbs.len()], limbs);
        assert_eq!(written[3], 0);
    }
}

/// Exit the child on the uncaught conversion fault, recording its failure class.
unsafe extern "C" fn bits_conversion_fault_probe(
    _arena: *const std::ffi::c_void,
    _from: *const u8,
    _to: *const u8,
    out_of_range: i8,
) {
    eprintln!("conversion out_of_range={out_of_range}");
    std::process::exit(if out_of_range == 1 { 87 } else { 88 });
}

/// Execute a `bits` conversion program on the JIT and return the bare-int result word.
///
/// # Panics
///
/// Panics when the program does not lower or the entry status is nonzero.
fn run_bits_widening_image(program: &MirProgram, types: &TypeTable, interner: &Interner) -> i64 {
    let structs = crate::StructMeta::default();
    let runtime_syms = [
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
        (crate::abi::TRAP.name, trap_value as *const u8),
        (
            crate::abi::TRAP_CONVERSION_FAULT.name,
            bits_conversion_fault_probe as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_COPY.name,
            test_wide_copy as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_U64.name,
            test_wide_from_u64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_I64.name,
            test_wide_from_i64 as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_FROM_DEC.name,
            test_wide_from_dec as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_REINTERPRET.name,
            test_wide_reinterpret as *const u8,
        ),
        (
            crate::abi::WIDE_LIMBS_BINOP.name,
            test_wide_binop as *const u8,
        ),
        (crate::abi::WIDE_LIMBS_CMP.name, test_wide_cmp as *const u8),
        (
            crate::abi::WIDE_LIMBS_TO_NARROW_STORE.name,
            test_wide_limbs_to_narrow_store as *const u8,
        ),
        (crate::abi::WIDE_HI.name, test_wide_hi as *const u8),
        (
            crate::abi::PARSE_STATUS.name,
            test_parse_status as *const u8,
        ),
    ];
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
    let jit = lower_program_jit_value(&input, &runtime_syms)
        .expect("ruled wide bits conversion rows lower and execute");
    let mut cell = [0_i64; 2];
    // SAFETY: the program's runtime doubles ignore the arena and `cell` holds the shim words.
    let status = unsafe { (jit.value_entry())(std::ptr::null(), cell.as_mut_ptr()) };
    assert_eq!(status, 0);
    assert_eq!(cell[0], crate::abi::TAG_INT);
    cell[1]
}

#[test]
fn ruled_bits_widening_plans_wide_unsigned_and_wide_bits_to_bare_int() {
    let mut types = TypeTable::new();
    let bare_int = types.primitive(Primitive::Int);
    let b8 = types.bits(BitsWidth::B8);
    let b64 = types.bits(BitsWidth::B64);
    let b129 = types.bits(BitsWidth::from_bits(129).unwrap());
    let u129 = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(129));
    let u200 = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(200));
    let i129 = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(129));
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let b200 = types.bits(BitsWidth::from_bits(200).unwrap());
    let b16 = types.bits(BitsWidth::B16);
    let b32 = types.bits(BitsWidth::B32);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let u24_ty = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(24));
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let i16_ty = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let i24_ty = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(24));
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let plan = |source, target| crate::lower::numeric_conversion(&types, source, target).is_some();
    for (source, target) in [
        (b8, u16_ty),
        (b8, u32_ty),
        (b16, u32_ty),
        (b32, u64_ty),
        (b8, bare_int),
        (b32, bare_int),
        (b64, u64_ty),
    ] {
        assert!(plan(source, target));
    }
    for (source, target) in [
        (b16, u8_ty),
        (b8, i16_ty),
        (b8, f32_ty),
        (b32, u24_ty),
        (b64, i24_ty),
        (b64, u24_ty),
    ] {
        assert!(!plan(source, target));
    }
    // Ruled zero-extending rows into wide unsigned targets, and wide bits into
    // bare `int` (the failure route covers values above the signed range).
    assert!(plan(b8, u129), "b8 → unsigned[129]");
    assert!(plan(b64, u129), "b64 → unsigned[129]");
    assert!(plan(b129, u129), "bits[129] → unsigned[129]");
    assert!(plan(b129, u200), "bits[129] → unsigned[200]");
    assert!(plan(b129, bare_int), "bits[129] → signed");
    // Signed wide targets, unsigned narrowing, signed narrowing and the reverse
    // widening row keep the planner's refusal.
    assert!(!plan(b8, i129), "b8 → signed[129]");
    assert!(!plan(b129, u64_ty), "bits[129] → u64");
    assert!(!plan(b129, i64_ty), "bits[129] → i64");
    assert!(!plan(u129, b200), "unsigned[129] → bits[200]");
}

#[test]
fn bits_narrow_conversions_execute_and_report_unhandled_overflow() {
    const CHILD: &str = "RADIX_TEST_BITS_UNHANDLED_OVERFLOW";
    let interner = Interner::new();
    if std::env::var_os(CHILD).is_some() {
        let mut types = TypeTable::new();
        let target = MirType::semantic(types.primitive(Primitive::Int));
        let program = bits_widening_convert_program(
            &mut types,
            BitsWidth::B64,
            target,
            MirConstant::Int(i64::MIN),
            None,
        );
        run_bits_widening_image(&program, &types, &interner);
        panic!("unhandled out-of-range conversion returned");
    }
    let mut types = TypeTable::new();
    let target = MirType::semantic(types.primitive(Primitive::Int));
    let program = bits_widening_convert_program(
        &mut types,
        BitsWidth::B64,
        target,
        MirConstant::Int(i64::MAX),
        None,
    );
    assert_eq!(
        run_bits_widening_image(&program, &types, &interner),
        i64::MAX
    );

    for (width, pattern, expected) in [
        (BitsWidth::B32, 0x8000_0000, 0x8000_0000),
        (BitsWidth::B32, 0xffff_ffff, 0xffff_ffff),
    ] {
        let mut types = TypeTable::new();
        let target = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
        let program = bits_widening_convert_program(
            &mut types,
            width,
            target,
            MirConstant::Int(pattern),
            None,
        );
        assert_eq!(
            run_bits_widening_image(&program, &types, &interner),
            expected,
            "{width:?}"
        );
    }
    for pattern in [0x8000_0000_0000_0000, u64::MAX] {
        let mut types = TypeTable::new();
        let program = limb_promotion_program(&mut types, pattern, 0, pattern);
        assert_eq!(
            run_limb_promotion_image(&program, &types, &interner, trap_value as *const u8),
            [crate::abi::TAG_BOOL, 1],
            "b64 → u64 {pattern:#x}"
        );
    }

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lower::wide_limbs::wide_limbs_jit_test::bits_narrow_conversions_execute_and_report_unhandled_overflow", "--nocapture"])
        .env(CHILD, "1")
        .output().unwrap();
    assert_eq!(output.status.code(), Some(87), "{output:?}");
    assert_eq!(
        String::from_utf8(output.stderr).unwrap().trim(),
        "conversion out_of_range=1"
    );
}

#[test]
fn bits_zero_extend_executes_into_wide_unsigned_limbs() {
    let interner = Interner::new();
    if std::env::var_os("RADIX_BITS_UNHANDLED_CHILD").is_some() {
        let mut types = TypeTable::new();
        let bare_int = MirType::semantic(types.primitive(Primitive::Int));
        let program = bits_widening_convert_program(
            &mut types,
            BitsWidth::B64,
            bare_int,
            MirConstant::Int(i64::MIN),
            None,
        );
        run_bits_widening_image(&program, &types, &interner);
        panic!("unhandled conversion returned");
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lower::wide_limbs::wide_limbs_jit_test::bits_zero_extend_executes_into_wide_unsigned_limbs"])
        .env("RADIX_BITS_UNHANDLED_CHILD", "1")
        .output().unwrap();
    assert_eq!(child.status.code(), Some(87), "{child:?}");
    for (width, pattern, expected) in [
        (BitsWidth::B8, 0, 0),
        (BitsWidth::B8, 128, 128),
        (BitsWidth::B8, 255, 255),
        (BitsWidth::B32, 0xffff_ffff, 0xffff_ffff),
        (BitsWidth::B64, i64::MAX, i64::MAX),
        (BitsWidth::B64, i64::MIN, -2),
        (BitsWidth::B64, -1, -2),
    ] {
        let mut types = TypeTable::new();
        let bare_int = MirType::semantic(types.primitive(Primitive::Int));
        let program = bits_widening_convert_program(
            &mut types,
            width,
            bare_int,
            MirConstant::Int(pattern),
            Some(MirConstant::Int(-2)),
        );
        assert_eq!(
            run_bits_widening_image(&program, &types, &interner),
            expected
        );
    }
    for (width, target, pattern, expected) in [
        (BitsWidth::B8, NumericWidth::U16, 0, 0),
        (BitsWidth::B8, NumericWidth::U32, 128, 128),
        (BitsWidth::B8, NumericWidth::U32, 255, 255),
        (BitsWidth::B16, NumericWidth::U32, 0, 0),
        (BitsWidth::B16, NumericWidth::U32, 32768, 32768),
        (BitsWidth::B16, NumericWidth::U32, 65535, 65535),
        (BitsWidth::B32, NumericWidth::U64, 0, 0),
        (BitsWidth::B32, NumericWidth::U64, 2147483648, 2147483648),
        (BitsWidth::B32, NumericWidth::U64, 4294967295, 4294967295),
    ] {
        let mut types = TypeTable::new();
        let target = MirType::semantic(types.sized_numeric(Primitive::Int, target));
        let program = bits_widening_convert_program(
            &mut types,
            width,
            target,
            MirConstant::Int(pattern),
            None,
        );
        assert_eq!(
            run_bits_widening_image(&program, &types, &interner),
            expected
        );
    }
    let mut types = TypeTable::new();
    let explicit = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let program = bits_widening_convert_program(
        &mut types,
        BitsWidth::B64,
        explicit,
        MirConstant::Int(-1),
        None,
    );
    assert_eq!(run_bits_widening_image(&program, &types, &interner), -1);
    for (source, target_bits, pattern, expected) in [
        (BitsWidth::B8, 129, MirConstant::Int(0xFF), "255"),
        (
            BitsWidth::B64,
            129,
            MirConstant::Int(i64::MAX),
            "9223372036854775807",
        ),
        (
            BitsWidth::from_bits(129).unwrap(),
            200,
            MirConstant::Magnus("18446744073709551617".to_owned()),
            "18446744073709551617",
        ),
    ] {
        let mut types = TypeTable::new();
        let program = bits_zero_extend_program(&mut types, source, target_bits, pattern, expected);
        let result = run_bits_widening_image(&program, &types, &interner);
        assert_eq!(
            result, 1,
            "{source:?} → unsigned[{target_bits}] ≡ {expected}"
        );
    }
}

#[test]
fn wide_bits_to_bare_int_checks_the_whole_magnitude() {
    let interner = Interner::new();
    let default = MirConstant::Int(-2);
    for (magnitude, expected) in [
        // Fits by construction.
        ("5", 5),
        // The signed upper edge stays exact.
        ("9223372036854775807", i64::MAX),
        // `2^64 - 1`: the low limb alone would not flag this, the magnitude does.
        ("18446744073709551615", -2),
        // `2^64 + 5`: a low-limb-only check sees the fitting limb `5` and would
        // wrongly admit; the whole-magnitude check takes the failure default.
        ("18446744073709551621", -2),
    ] {
        let mut types = TypeTable::new();
        let bare_int = MirType::semantic(types.primitive(Primitive::Int));
        let program = bits_widening_convert_program(
            &mut types,
            BitsWidth::from_bits(129).unwrap(),
            bare_int,
            MirConstant::Magnus(magnitude.to_owned()),
            Some(default.clone()),
        );
        let result = run_bits_widening_image(&program, &types, &interner);
        assert_eq!(result, expected, "bits[129] {magnitude} ↦ signed ⊥ -2");
    }
}
