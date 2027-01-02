use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::normalize::NormalizeBudget;
use crate::lower::control::reduction::space_opt::range_proof::{
    ExactIntRange, ExecutionTargetContract, IntegerRangeProof, ProvenIntWidth, prove_dynamic_row_sum_preflight,
    prove_normalized_quadratic_ranges,
};
use crate::lower::control::reduction::space_opt::safety::{InputStability, SafetyInputFacts};
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::{LocalBinding, MirLocalDecl, MirParam, MirParamMode};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirRangeKind,
    HirRangeStepFact, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId, MirCallee, MirCollectionOp, MirConstant,
    MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirOptionOp,
    MirOptionUnwrapMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirStatementKind, MirTerminatorKind,
    MirType, MirValidationContext, MirValueKind, ValidatedMir, validate_program,
};
use radix_mir_clif::abi;
use radix_types::{
    IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateUnOp, SpaceRef, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, VecDeque};
use std::ffi::c_void;

// ============================================================================
// In-process CLIF JIT runtime with frame/tensor-create tracking & wide limbs
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
struct WideLimbsHeader {
    bits: u16,
    signed: u8,
    is_bits: u8,
    limb_count: u32,
}

#[derive(Clone)]
struct JitTensor {
    shape: Vec<i64>,
    data: Vec<i64>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct JitListCell {
    tag: i32,
    _pad: i32,
    bits: i64,
}

#[repr(C)]
struct JitList {
    items: *mut JitListCell,
    len: usize,
    capacity: usize,
    wide_storage: *mut u64,
    wide_len: usize,
    wide_capacity: usize,
    backing: Vec<JitListCell>,
}

impl JitList {
    fn new() -> Self {
        Self {
            items: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            wide_storage: std::ptr::null_mut(),
            wide_len: 0,
            wide_capacity: 0,
            backing: Vec::new(),
        }
    }

    fn push(&mut self, tag: i32, bits: i64) {
        self.backing.push(JitListCell { tag, _pad: 0, bits });
        self.items = self.backing.as_mut_ptr();
        self.len = self.backing.len();
        self.capacity = self.backing.capacity();
    }

    fn items_i64(&self) -> Vec<i64> {
        self.backing.iter().map(|c| c.bits).collect()
    }
}

struct JitOptCell {
    _tag: i32,
    bits: i64,
}

struct FrameAlloc {
    ptr: *mut i64,
    len: usize,
}

struct RuntimeState {
    next_tensor_id: i64,
    tensors: FxHashMap<i64, JitTensor>,
    frames: Vec<FrameAlloc>,
    lists: Vec<Box<JitList>>,
    opts: Vec<Box<JitOptCell>>,
    infs: Vec<Box<i128>>,
    texts: Vec<Box<[u64]>>,
    stdin_queue: VecDeque<String>,
    frame_enter_count: usize,
    frame_leave_count: usize,
    worker_frame_depth: Option<usize>,
    total_tensor_create_count: usize,
    worker_tensor_create_count: usize,
    parse_status: i32,
    wide_hi: i64,
}

impl Default for RuntimeState {
    fn default() -> Self {
        Self {
            next_tensor_id: 1,
            tensors: FxHashMap::default(),
            frames: Vec::new(),
            lists: Vec::new(),
            opts: Vec::new(),
            infs: Vec::new(),
            texts: Vec::new(),
            stdin_queue: VecDeque::new(),
            frame_enter_count: 0,
            frame_leave_count: 0,
            worker_frame_depth: None,
            total_tensor_create_count: 0,
            worker_tensor_create_count: 0,
            parse_status: 0,
            wide_hi: 0,
        }
    }
}

impl RuntimeState {
    fn reset(&mut self, inputs: Vec<String>) {
        while let Some(frame) = self.frames.pop() {
            if !frame.ptr.is_null() {
                unsafe {
                    drop(Vec::from_raw_parts(frame.ptr, frame.len, frame.len));
                }
            }
        }
        *self = Self { stdin_queue: inputs.into(), ..Self::default() };
    }

    fn sweep_unrooted_tensors(&mut self) {
        let mut live_handles = std::collections::HashSet::new();
        for frame in &self.frames {
            if !frame.ptr.is_null() && frame.len > 0 {
                let slice = unsafe { std::slice::from_raw_parts(frame.ptr, frame.len) };
                for &word in slice {
                    if word > 0 {
                        live_handles.insert(word);
                    }
                }
            }
        }
        self.tensors
            .retain(|handle, _| live_handles.contains(handle));
    }
}

thread_local! {
    static RT: RefCell<RuntimeState> = RefCell::new(RuntimeState::default());
}

unsafe extern "C" fn rt_boundary(_: *const c_void) {}

unsafe extern "C" fn rt_set_display_tokens(
    _: *const c_void,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
    _: *const u8,
    _: i64,
) {
}

unsafe extern "C" fn rt_trap(_: *const c_void, ptr: *const u8, len: i64) -> ! {
    let msg = if ptr.is_null() || len <= 0 {
        "trap".to_owned()
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(ptr, usize::try_from(len).unwrap_or(0)) };
        String::from_utf8_lossy(bytes).into_owned()
    };
    panic!("CLIF runtime trap: {msg}");
}

unsafe extern "C" fn rt_abort_text(_: *const c_void, ptr: *const u8) -> ! {
    let msg = if ptr.is_null() {
        "abort".to_owned()
    } else {
        unsafe { read_rt_text(ptr) }
    };
    panic!("CLIF runtime abort: {msg}");
}

unsafe extern "C" fn rt_trap_store(_: *const c_void, _: *const u8, _: i64, _: i64, _: i64) -> ! {
    panic!("CLIF runtime trap_store");
}

unsafe extern "C" fn rt_trap_store_wide(_: *const c_void, _: *const u8, _: i64, _: i64, _: *const u8) -> ! {
    panic!("CLIF runtime trap_store_wide");
}

unsafe extern "C" fn rt_trap_conversion(_: *const c_void, _: i32, _: *const u8, _: *const u8, _: i64) -> ! {
    panic!("CLIF runtime trap_conversion");
}

unsafe extern "C" fn rt_trap_conversion_status(_: *const c_void, _: i32) -> ! {
    panic!("CLIF runtime trap_conversion_status");
}

unsafe extern "C" fn rt_trap_conversion_fault(_: *const c_void, _: i32, _: *const u8, _: *const u8) -> ! {
    panic!("CLIF runtime trap_conversion_fault");
}

unsafe extern "C" fn rt_unused() -> i64 {
    0
}

unsafe fn alloc_rt_text(state: &mut RuntimeState, bytes: &[u8]) -> *const u8 {
    let words = bytes.len().div_ceil(8);
    let mut buf = vec![0u64; 1 + words].into_boxed_slice();
    buf[0] = bytes.len() as u64;
    if !bytes.is_empty() {
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr().add(1).cast::<u8>(), bytes.len());
        }
    }
    let ptr = buf.as_ptr().cast::<u8>();
    state.texts.push(buf);
    ptr
}

unsafe fn read_rt_text(ptr: *const u8) -> String {
    let len = usize::try_from(unsafe { *ptr.cast::<i64>() }).unwrap_or(0);
    let bytes = unsafe { std::slice::from_raw_parts(ptr.add(8), len) };
    String::from_utf8_lossy(bytes).into_owned()
}

unsafe extern "C" fn rt_read_all(_: *const c_void) -> *const u8 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let next = st.stdin_queue.pop_front().unwrap_or_default();
        let txt = unsafe { alloc_rt_text(&mut st, next.as_bytes()) };
        let mut opt = Box::new(JitOptCell { _tag: abi::TAG_TEXT as i32, bits: txt as i64 });
        let ptr = (&raw mut *opt).cast::<u8>();
        st.opts.push(opt);
        ptr
    })
}

unsafe extern "C" fn rt_opt_some(_: *const c_void, tag: i32, bits: i64) -> *const u8 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut opt = Box::new(JitOptCell { _tag: tag, bits });
        let ptr = (&raw mut *opt).cast::<u8>();
        st.opts.push(opt);
        ptr
    })
}

unsafe extern "C" fn rt_opt_bits(_: *const c_void, opt: *const u8) -> i64 {
    unsafe { (*opt.cast::<JitOptCell>()).bits }
}

unsafe extern "C" fn rt_opt_bits_or(_: *const c_void, opt: *const u8, fallback: i64) -> i64 {
    if opt.is_null() {
        fallback
    } else {
        unsafe { (*opt.cast::<JitOptCell>()).bits }
    }
}

unsafe extern "C" fn rt_parse_int(_: *const c_void, text: *const u8, radix: i32, low: i64, high: i64) -> i64 {
    let s = unsafe { read_rt_text(text) };
    let (status, val) = match i128::from_str_radix(s.trim(), u32::try_from(radix).unwrap_or(10)) {
        Ok(v) if (i128::from(low)..=i128::from(high)).contains(&v) => (0, i64::try_from(v).unwrap_or(0)),
        Ok(_) => (2, 0),
        Err(_) => (1, 0),
    };
    RT.with(|cell| cell.borrow_mut().parse_status = status);
    val
}

unsafe extern "C" fn rt_parse_status(_: *const c_void) -> i32 {
    RT.with(|cell| cell.borrow().parse_status)
}

unsafe extern "C" fn rt_convert_message(_: *const c_void, _: i32) -> *const u8 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        unsafe { alloc_rt_text(&mut st, b"conversion failed") }
    })
}

unsafe extern "C" fn rt_list_new(_: *const c_void) -> *mut c_void {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut list = Box::new(JitList::new());
        let ptr = (&raw mut *list).cast::<c_void>();
        st.lists.push(list);
        ptr
    })
}

unsafe extern "C" fn rt_list_push(_: *const c_void, list: *mut c_void, tag: i32, bits: i64) {
    let list_ref = unsafe { &mut *list.cast::<JitList>() };
    list_ref.push(tag, bits);
}

unsafe extern "C" fn rt_list_len(_: *const c_void, list: *mut c_void) -> i64 {
    let list_ref = unsafe { &*list.cast::<JitList>() };
    i64::try_from(list_ref.backing.len()).unwrap_or(0)
}

unsafe extern "C" fn rt_list_get(_: *const c_void, list: *mut c_void, index: i64) -> i64 {
    let list_ref = unsafe { &*list.cast::<JitList>() };
    let idx = usize::try_from(index).unwrap_or(0);
    list_ref.backing[idx].bits
}

unsafe extern "C" fn rt_list_get_opt(_: *const c_void, list: *mut c_void, index: i64) -> *const u8 {
    let list_ref = unsafe { &*list.cast::<JitList>() };
    let Ok(idx) = usize::try_from(index) else {
        return std::ptr::null();
    };
    let Some(cell_val) = list_ref.backing.get(idx) else {
        return std::ptr::null();
    };
    let bits = cell_val.bits;
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut opt = Box::new(JitOptCell { _tag: abi::TAG_INT as i32, bits });
        let ptr = (&raw mut *opt).cast::<u8>();
        st.opts.push(opt);
        ptr
    })
}

unsafe extern "C" fn rt_tensor_shape(_: *const c_void, handle: i64) -> *mut c_void {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let shape = st
            .tensors
            .get(&handle)
            .expect("live tensor handle")
            .shape
            .clone();
        let mut list = Box::new(JitList::new());
        for dim in shape {
            list.push(abi::TAG_INT as i32, dim);
        }
        let ptr = (&raw mut *list).cast::<c_void>();
        st.lists.push(list);
        ptr
    })
}

unsafe extern "C" fn rt_frame_enter(_: *const c_void, words: i64) -> *mut i64 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.frame_enter_count += 1;
        let len = usize::try_from(words).unwrap_or(0);
        let mut buf = vec![0i64; len];
        let ptr = buf.as_mut_ptr();
        std::mem::forget(buf);
        st.frames.push(FrameAlloc { ptr, len });
        if st.frames.len() >= 2 && st.worker_frame_depth.is_none() {
            st.worker_frame_depth = Some(st.frames.len());
        }
        ptr
    })
}

unsafe extern "C" fn rt_frame_leave(_: *const c_void, base: *mut i64) {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.frame_leave_count += 1;
        let leaving_depth = st.frames.len();
        if let Some(pos) = st.frames.iter().rposition(|f| std::ptr::eq(f.ptr, base)) {
            let frame = st.frames.remove(pos);
            if !frame.ptr.is_null() {
                unsafe {
                    drop(Vec::from_raw_parts(frame.ptr, frame.len, frame.len));
                }
            }
        }
        st.sweep_unrooted_tensors();
        if st.worker_frame_depth == Some(leaving_depth) {
            st.worker_frame_depth = None;
        }
    })
}

unsafe extern "C" fn rt_tensor_empty(_: *const c_void) -> i64 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let handle = st.next_tensor_id;
        st.next_tensor_id += 1;
        st.tensors
            .insert(handle, JitTensor { shape: Vec::new(), data: Vec::new() });
        handle
    })
}

unsafe extern "C" fn rt_tensor_create(
    _: *const c_void,
    _fill_tag: i32,
    fill_bits: i64,
    shape_list: *mut c_void,
    _kind: i64,
) -> i64 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.total_tensor_create_count += 1;
        if st.worker_frame_depth.is_some() {
            st.worker_tensor_create_count += 1;
        }
        let shape = unsafe { &*shape_list.cast::<JitList>() }.items_i64();
        let mut total = 1usize;
        for &d in &shape {
            let du = usize::try_from(d).expect("negative tensor shape dimension");
            total = total.checked_mul(du).expect("tensor size overflow");
        }
        let handle = st.next_tensor_id;
        st.next_tensor_id += 1;
        st.tensors
            .insert(handle, JitTensor { shape, data: vec![fill_bits; total] });
        handle
    })
}

fn flat_index(tensor: &JitTensor, coords: &[i64]) -> usize {
    assert_eq!(coords.len(), tensor.shape.len(), "tensor rank mismatch");
    let mut flat = 0usize;
    for (&coord, &dim) in coords.iter().zip(&tensor.shape) {
        assert!(coord >= 0 && coord < dim, "tensor index {coord} out of bounds for dim {dim}");
        let cu = usize::try_from(coord).unwrap_or(0);
        let du = usize::try_from(dim).unwrap_or(0);
        flat = flat * du + cu;
    }
    flat
}

unsafe extern "C" fn rt_tensor_get(_: *const c_void, handle: i64, index_list: *mut c_void) -> i64 {
    let coords = unsafe { &*index_list.cast::<JitList>() }.items_i64();
    RT.with(|cell| {
        let st = cell.borrow();
        let t = st.tensors.get(&handle).expect("live tensor handle");
        let idx = flat_index(t, &coords);
        t.data[idx]
    })
}

unsafe extern "C" fn rt_tensor_get_coords(_: *const c_void, handle: i64, ptr: *const i64, count: i64) -> i64 {
    let len = usize::try_from(count).unwrap_or(0);
    let coords = unsafe { std::slice::from_raw_parts(ptr, len) };
    RT.with(|cell| {
        let st = cell.borrow();
        let t = st.tensors.get(&handle).expect("live tensor handle");
        let idx = flat_index(t, coords);
        t.data[idx]
    })
}

unsafe extern "C" fn rt_tensor_set(_: *const c_void, handle: i64, index_list: *mut c_void, _tag: i32, bits: i64) {
    let coords = unsafe { &*index_list.cast::<JitList>() }.items_i64();
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let t = st.tensors.get_mut(&handle).expect("live tensor handle");
        let idx = flat_index(t, &coords);
        t.data[idx] = bits;
    });
}

unsafe extern "C" fn rt_tensor_set_coords(
    _: *const c_void,
    handle: i64,
    ptr: *const i64,
    count: i64,
    _tag: i32,
    bits: i64,
) {
    let len = usize::try_from(count).unwrap_or(0);
    let coords = unsafe { std::slice::from_raw_parts(ptr, len) };
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let t = st.tensors.get_mut(&handle).expect("live tensor handle");
        let idx = flat_index(t, coords);
        t.data[idx] = bits;
    });
}

unsafe extern "C" fn rt_tensor_extent(_: *const c_void, handle: i64, axis: i32) -> i64 {
    RT.with(|cell| {
        let st = cell.borrow();
        let t = st.tensors.get(&handle).expect("live tensor handle");
        let idx = usize::try_from(axis).unwrap_or(0);
        t.shape[idx]
    })
}

unsafe extern "C" fn rt_tensor_rank(_: *const c_void, handle: i64) -> i64 {
    RT.with(|cell| {
        let st = cell.borrow();
        let t = st.tensors.get(&handle).expect("live tensor handle");
        i64::try_from(t.shape.len()).unwrap_or(0)
    })
}

unsafe fn write_wide_i128(out: *mut u8, bits: i32, signed: i32, is_bits: i32, value: i128) {
    let bits_u16 = u16::try_from(bits).unwrap_or(128);
    let limb_count = usize::from(bits_u16).div_ceil(64);
    let header = WideLimbsHeader {
        bits: bits_u16,
        signed: u8::from(signed != 0),
        is_bits: u8::from(is_bits != 0),
        limb_count: u32::try_from(limb_count).unwrap_or(2),
    };
    let raw = value.cast_unsigned();
    let fill = if signed != 0 && is_bits == 0 && value < 0 {
        u64::MAX
    } else {
        0
    };
    unsafe {
        out.cast::<WideLimbsHeader>().write(header);
        let limbs = out.add(8).cast::<u64>();
        for i in 0..limb_count {
            limbs.add(i).write(match i {
                0 => raw as u64,
                1 => (raw >> 64) as u64,
                _ => fill,
            });
        }
    }
}

unsafe fn read_wide_i128(ptr: *const u8) -> (WideLimbsHeader, i128) {
    let header = unsafe { *ptr.cast::<WideLimbsHeader>() };
    let limbs = unsafe { std::slice::from_raw_parts(ptr.add(8).cast::<u64>(), header.limb_count as usize) };
    let lo = u128::from(*limbs.first().unwrap_or(&0));
    let hi = u128::from(*limbs.get(1).unwrap_or(&0));
    let mut val = (hi << 64) | lo;
    let bits = u32::from(header.bits);
    if bits < 128 {
        let mask = (1u128 << bits) - 1;
        val &= mask;
        if header.signed != 0 && header.is_bits == 0 && ((val >> (bits - 1)) & 1) != 0 {
            val |= !mask;
        }
    }
    (header, val.cast_signed())
}

unsafe extern "C" fn rt_wide_from_i64(_: *const c_void, out: *mut u8, v: i64, bits: i32, signed: i32, is_bits: i32) {
    let val = if is_bits != 0 {
        i128::from(v.cast_unsigned())
    } else {
        i128::from(v)
    };
    unsafe { write_wide_i128(out, bits, signed, is_bits, val) };
}

unsafe extern "C" fn rt_wide_from_u64(_: *const c_void, out: *mut u8, v: i64, bits: i32, signed: i32, is_bits: i32) {
    unsafe { write_wide_i128(out, bits, signed, is_bits, i128::from(v.cast_unsigned())) };
}

unsafe extern "C" fn rt_wide_from_i128(
    _: *const c_void,
    out: *mut u8,
    lo: i64,
    hi: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
    unsafe { write_wide_i128(out, bits, signed, is_bits, val) };
}

unsafe extern "C" fn rt_wide_copy(_: *const c_void, dst: *mut u8, src: *const u8, dst_bits: i32) {
    let (h, val) = unsafe { read_wide_i128(src) };
    let bits = if dst_bits == 0 { i32::from(h.bits) } else { dst_bits };
    unsafe { write_wide_i128(dst, bits, i32::from(h.signed), i32::from(h.is_bits), val) };
}

unsafe extern "C" fn rt_wide_store(
    _: *const c_void,
    out: *mut u8,
    src: *const u8,
    bits: i32,
    signed: i32,
    _policy: i32,
    _trap_ptr: *const u8,
    _trap_len: i64,
) {
    let (_, val) = unsafe { read_wide_i128(src) };
    unsafe { write_wide_i128(out, bits, signed, 0, val) };
}

unsafe extern "C" fn rt_wide_binop(
    _: *const c_void,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    let (_, a) = unsafe { read_wide_i128(lhs) };
    let (_, b) = unsafe { read_wide_i128(rhs) };
    let res = match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_sub(b),
        2 => a.wrapping_mul(b),
        3 => a / b,
        4 => a % b,
        5 => a & b,
        6 => a | b,
        7 => a ^ b,
        8 => a.wrapping_shl(u32::try_from(b).unwrap_or(0)),
        9 => a.wrapping_shr(u32::try_from(b).unwrap_or(0)),
        _ => 0,
    };
    unsafe { write_wide_i128(out, dst_bits, dst_signed, 0, res) };
}

unsafe extern "C" fn rt_wide_cmp(_: *const c_void, lhs: *const u8, rhs: *const u8) -> i32 {
    let (_, a) = unsafe { read_wide_i128(lhs) };
    let (_, b) = unsafe { read_wide_i128(rhs) };
    match a.cmp(&b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

unsafe extern "C" fn rt_wide_to_narrow_store(
    _: *const c_void,
    operand: *const u8,
    lo_lo: i64,
    lo_hi: i64,
    hi_lo: i64,
    hi_hi: i64,
    policy: i32,
    _trap_ptr: *const u8,
    _trap_len: i64,
) -> i64 {
    let lo = (i128::from(lo_hi) << 64) | i128::from(lo_lo.cast_unsigned());
    let hi = (i128::from(hi_hi) << 64) | i128::from(hi_lo.cast_unsigned());
    let (_, val) = unsafe { read_wide_i128(operand) };
    let result = match policy {
        1 => {
            if lo == i128::from(i64::MIN) && hi == i128::from(i64::MAX) {
                i128::from(val as i64)
            } else if lo == 0 && hi == i128::from(u64::MAX) {
                i128::from(val as u64)
            } else {
                let width = hi.wrapping_sub(lo).wrapping_add(1);
                lo + (val - lo).rem_euclid(width)
            }
        }
        2 => val.clamp(lo, hi),
        _ => {
            if val < lo || val > hi {
                RT.with(|cell| {
                    let mut st = cell.borrow_mut();
                    st.parse_status = 1;
                    st.wide_hi = 0;
                });
                return 0;
            }
            val
        }
    };
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.parse_status = 0;
        st.wide_hi = (result >> 64) as i64;
    });
    result as i64
}

unsafe extern "C" fn rt_wide_hi(_: *const c_void) -> i64 {
    RT.with(|cell| cell.borrow().wide_hi)
}

unsafe extern "C" fn rt_inf_int(_: *const c_void, value: i64) -> *mut c_void {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut inf = Box::new(i128::from(value));
        let ptr = (&raw mut *inf).cast::<c_void>();
        st.infs.push(inf);
        ptr
    })
}

unsafe extern "C" fn rt_inf_wide(_: *const c_void, lo: i64, hi: i64) -> *mut c_void {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
        let mut inf = Box::new(val);
        let ptr = (&raw mut *inf).cast::<c_void>();
        st.infs.push(inf);
        ptr
    })
}

unsafe extern "C" fn rt_inf_binary(_: *const c_void, lhs: *const c_void, rhs: *const c_void, op: i32) -> *mut c_void {
    let a = unsafe { *lhs.cast::<i128>() };
    let b = unsafe { *rhs.cast::<i128>() };
    let res = match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a.div_euclid(b),
        4 => a.rem_euclid(b),
        5 => a & b,
        6 => a | b,
        7 => a ^ b,
        _ => 0,
    };
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut inf = Box::new(res);
        let ptr = (&raw mut *inf).cast::<c_void>();
        st.infs.push(inf);
        ptr
    })
}

unsafe extern "C" fn rt_inf_compare(_: *const c_void, lhs: *const c_void, rhs: *const c_void) -> i32 {
    let a = unsafe { *lhs.cast::<i128>() };
    let b = unsafe { *rhs.cast::<i128>() };
    match a.cmp(&b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

unsafe extern "C" fn rt_inf_to_int(_: *const c_void, val_ptr: *const c_void, lo: i64, hi: i64) -> i64 {
    let val = unsafe { *val_ptr.cast::<i128>() };
    if val < i128::from(lo) || val > i128::from(hi) {
        RT.with(|cell| cell.borrow_mut().parse_status = 6);
        0
    } else {
        RT.with(|cell| cell.borrow_mut().parse_status = 0);
        val as i64
    }
}

unsafe extern "C" fn rt_inf_release(_: *const c_void, _ptr: *const c_void) {}

unsafe extern "C" fn rt_wide_to_inf(_: *const c_void, ptr: *const u8) -> *mut c_void {
    let (_, val) = unsafe { read_wide_i128(ptr) };
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut inf = Box::new(val);
        let out_ptr = (&raw mut *inf).cast::<c_void>();
        st.infs.push(inf);
        out_ptr
    })
}

unsafe extern "C" fn rt_wide_from_inf(
    _: *const c_void,
    out: *mut u8,
    inf_ptr: *const c_void,
    bits: i32,
    signed: i32,
    _policy: i32,
    _trap_ptr: *const u8,
    _trap_len: i64,
) {
    let val = unsafe { *inf_ptr.cast::<i128>() };
    unsafe { write_wide_i128(out, bits, signed, 0, val) };
}

fn jit_runtime_symbols() -> Vec<(&'static str, *const u8)> {
    let overrides: &[(&str, *const u8)] = &[
        (abi::SET_DISPLAY_TOKENS.name, rt_set_display_tokens as *const u8),
        (abi::CALL_ENTER.name, rt_boundary as *const u8),
        (abi::CALL_LEAVE.name, rt_boundary as *const u8),
        (abi::TRAP.name, rt_trap as *const u8),
        (abi::TRAP_TEXT.name, rt_abort_text as *const u8),
        (abi::ABORT_TEXT.name, rt_abort_text as *const u8),
        (abi::TRAP_STORE.name, rt_trap_store as *const u8),
        (abi::TRAP_STORE_WIDE.name, rt_trap_store_wide as *const u8),
        (abi::TRAP_CONVERSION.name, rt_trap_conversion as *const u8),
        (abi::TRAP_CONVERSION_TEXT.name, rt_abort_text as *const u8),
        (abi::TRAP_CONVERSION_STATUS.name, rt_trap_conversion_status as *const u8),
        (abi::TRAP_CONVERSION_FAULT.name, rt_trap_conversion_fault as *const u8),
        (abi::READ_ALL.name, rt_read_all as *const u8),
        (abi::OPT_SOME.name, rt_opt_some as *const u8),
        (abi::OPT_BITS.name, rt_opt_bits as *const u8),
        (abi::OPT_BITS_OR.name, rt_opt_bits_or as *const u8),
        (abi::PARSE_INT.name, rt_parse_int as *const u8),
        (abi::PARSE_STATUS.name, rt_parse_status as *const u8),
        (abi::CONVERT_MESSAGE.name, rt_convert_message as *const u8),
        (abi::LIST_NEW.name, rt_list_new as *const u8),
        (abi::LIST_PUSH.name, rt_list_push as *const u8),
        (abi::LIST_LEN.name, rt_list_len as *const u8),
        (abi::LIST_GET.name, rt_list_get as *const u8),
        (abi::LIST_GET_OPT.name, rt_list_get_opt as *const u8),
        (abi::device::FRAME_ENTER.name, rt_frame_enter as *const u8),
        (abi::device::FRAME_LEAVE.name, rt_frame_leave as *const u8),
        (abi::device::DEVICE_FINISH.name, rt_boundary as *const u8),
        (abi::device::DEVICE_FLUSH.name, rt_boundary as *const u8),
        (abi::device::TENSOR_EMPTY.name, rt_tensor_empty as *const u8),
        (abi::device::TENSOR_CREATE.name, rt_tensor_create as *const u8),
        (abi::device::TENSOR_GET.name, rt_tensor_get as *const u8),
        (abi::device::TENSOR_GET_COORDS.name, rt_tensor_get_coords as *const u8),
        (abi::device::TENSOR_SET.name, rt_tensor_set as *const u8),
        (abi::device::TENSOR_SET_COORDS.name, rt_tensor_set_coords as *const u8),
        (abi::device::TENSOR_EXTENT.name, rt_tensor_extent as *const u8),
        (abi::device::TENSOR_RANK.name, rt_tensor_rank as *const u8),
        (abi::device::TENSOR_SHAPE.name, rt_tensor_shape as *const u8),
        (abi::WIDE_LIMBS_FROM_I64.name, rt_wide_from_i64 as *const u8),
        (abi::WIDE_LIMBS_FROM_U64.name, rt_wide_from_u64 as *const u8),
        (abi::WIDE_LIMBS_FROM_I128.name, rt_wide_from_i128 as *const u8),
        (abi::WIDE_LIMBS_COPY.name, rt_wide_copy as *const u8),
        (abi::WIDE_LIMBS_STORE.name, rt_wide_store as *const u8),
        (abi::WIDE_LIMBS_BINOP.name, rt_wide_binop as *const u8),
        (abi::WIDE_LIMBS_CMP.name, rt_wide_cmp as *const u8),
        (abi::WIDE_LIMBS_TO_NARROW_STORE.name, rt_wide_to_narrow_store as *const u8),
        (abi::WIDE_LIMBS_FROM_INF.name, rt_wide_from_inf as *const u8),
        (abi::WIDE_LIMBS_TO_INF.name, rt_wide_to_inf as *const u8),
        (abi::WIDE_HI.name, rt_wide_hi as *const u8),
        (abi::INF_INT.name, rt_inf_int as *const u8),
        (abi::INF_WIDE.name, rt_inf_wide as *const u8),
        (abi::INF_BINARY.name, rt_inf_binary as *const u8),
        (abi::INF_COMPARE.name, rt_inf_compare as *const u8),
        (abi::INF_TO_INT.name, rt_inf_to_int as *const u8),
        (abi::INF_RELEASE.name, rt_inf_release as *const u8),
    ];
    let mut symbols: Vec<(&str, *const u8)> = abi::RUNTIME_SYMBOLS
        .iter()
        .filter(|sym| !overrides.iter().any(|(name, _)| *name == sym.name))
        .map(|sym| (sym.name, rt_unused as *const u8))
        .collect();
    symbols.extend_from_slice(overrides);
    symbols
}

// ============================================================================
// Fixture & MIR helpers
// ============================================================================

struct FoldFixture {
    interner: Interner,
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    opt_point_ty: TypeId,
    int_ty: TypeId,
    opt_int_ty: TypeId,
    inf_ty: TypeId,
    opt_inf_ty: TypeId,
    bool_ty: TypeId,
    void_ty: TypeId,
    list_int_ty: TypeId,
    tensor_2x3_ty: TypeId,
    tensor_2x2_ty: TypeId,
    tensor_2_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl FoldFixture {
    fn new_with_predicate(predicate: SpacePredicateExpr, empty_a_axis: bool) -> Self {
        let mut interner = Interner::new();
        let a_sym = interner.intern("a");
        let b_sym = interner.intern("b");
        let c_sym = interner.intern("c");

        let mut types = TypeTable::new();
        ensure_host_scratch_types(&mut types);
        let int_ty = types.primitive(Primitive::Int);
        let opt_int_ty = types.option(int_ty);
        let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let opt_inf_ty = types.option(inf_ty);
        let bool_ty = types.primitive(Primitive::Bool);
        let void_ty = types.primitive(Primitive::Void);
        let list_int_ty = types.array(int_ty);

        let d0 = types.intern_index(IndexExpr::Literal(0));
        let d2 = types.intern_index(IndexExpr::Literal(2));
        let d3 = types.intern_index(IndexExpr::Literal(3));
        let shape_2x3 = types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
        let shape_2x2 = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
        let shape_2 = types.intern_index(IndexExpr::Tuple(vec![d2]));

        let tensor_2x3_ty = types.tensor_with_shape(int_ty, shape_2x3);
        let tensor_2x2_ty = types.tensor_with_shape(int_ty, shape_2x2);
        let tensor_2_ty = types.tensor_with_shape(int_ty, shape_2);

        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_id = DefId(USER_DEF_ID_BASE + 2);
        let b_id = DefId(USER_DEF_ID_BASE + 3);
        let c_id = DefId(USER_DEF_ID_BASE + 4);

        let (a_domain, a_extent) = if empty_a_axis {
            (SpaceAxisDomain::Values(Vec::new()), d0)
        } else {
            (
                SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2), SpaceAxisValue::Int(1)]),
                d3,
            )
        };

        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: a_id,
                    origin: None,
                    name: a_sym,
                    order: 0,
                    ty: int_ty,
                    domain: a_domain,
                    extent: a_extent,
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: b_id,
                    origin: None,
                    name: b_sym,
                    order: 1,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(1),
                        SpaceAxisValue::Int(3),
                    ]),
                    extent: d3,
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: c_id,
                    origin: None,
                    name: c_sym,
                    order: 2,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                    extent: d2,
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate,
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));
        let opt_point_ty = types.option(point_ty);

        Self {
            interner,
            types,
            space_def_id,
            space_ty,
            point_ty,
            opt_point_ty,
            int_ty,
            opt_int_ty,
            inf_ty,
            opt_inf_ty,
            bool_ty,
            void_ty,
            list_int_ty,
            tensor_2x3_ty,
            tensor_2x2_ty,
            tensor_2_ty,
            a_sym,
            b_sym,
            c_sym,
            next_hir_id: Cell::new(4000),
        }
    }

    fn new() -> Self {
        Self::new_with_predicate(SpacePredicateExpr::bool(true), false)
    }

    fn hir_id(&self) -> HirId {
        let id = self.next_hir_id.get();
        self.next_hir_id.set(id + 1);
        HirId(id)
    }

    fn expr(&self, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
        HirExpression { id: self.hir_id(), kind, ty, span: Span::default() }
    }

    fn path(&self, def_id: DefId, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Path(def_id), Some(ty))
    }

    fn int_lit(&self, value: u64) -> HirExpression {
        self.expr(HirExpressionKind::Literal(HirLiteral::Int(value)), Some(self.int_ty))
    }

    fn neg_int_lit(&self, value: u64) -> HirExpression {
        let inner = self.int_lit(value);
        self.expr(
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(inner)),
            Some(self.int_ty),
        )
    }

    fn point_field(&self, point_def: DefId, field_sym: Symbol) -> HirExpression {
        let point = self.path(point_def, self.point_ty);
        self.expr(HirExpressionKind::Field(Box::new(point), field_sym), Some(self.int_ty))
    }

    fn bin_ty(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)), Some(ty))
    }

    fn bin(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        let ty = lhs.ty.unwrap_or(self.int_ty);
        self.bin_ty(op, lhs, rhs, ty)
    }

    fn widen_to_inf(&self, operand: HirExpression) -> HirExpression {
        let from = operand.ty.unwrap_or(self.int_ty);
        self.expr(
            HirExpressionKind::Widen { operand: Box::new(operand), from, to: self.inf_ty },
            Some(self.inf_ty),
        )
    }

    fn index_1d(&self, base: HirExpression, idx: HirExpression, elem_ty: TypeId) -> HirExpression {
        self.expr(HirExpressionKind::Index(Box::new(base), Box::new(idx)), Some(elem_ty))
    }

    fn index_2d(
        &self,
        base: HirExpression,
        idx0: HirExpression,
        idx1: HirExpression,
        elem_ty: TypeId,
    ) -> HirExpression {
        let bracket = self.expr(
            HirExpressionKind::Array(vec![HirArrayElement::Expr(idx0), HirArrayElement::Expr(idx1)]),
            Some(self.list_int_ty),
        );
        self.expr(HirExpressionKind::Index(Box::new(base), Box::new(bracket)), Some(elem_ty))
    }

    fn range_excl(&self, start: HirExpression, end: HirExpression) -> HirExpression {
        self.expr(
            HirExpressionKind::Range {
                start: Box::new(start),
                end: Box::new(end),
                step: None,
                implied_start: true,
                descending: false,
                kind: HirRangeKind::Exclusive,
                step_fact: HirRangeStepFact::Absent,
            },
            Some(self.int_ty),
        )
    }

    fn sum_reduction(&self, source: HirExpression, row_var: DefId, row_sym: Symbol, body: HirBlock) -> HirExpression {
        let ret_ty = body
            .statements
            .iter()
            .find_map(|s| match &s.kind {
                HirStatementKind::Return(Some(e)) => e.ty,
                _ => None,
            })
            .unwrap_or(self.int_ty);
        self.expr(
            HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(source),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some((row_var, row_sym)),
                filter: None,
                body: Some(body),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(ret_ty),
        )
    }

    fn return_stmt(&self, value: HirExpression) -> HirStatement {
        HirStatement { id: self.hir_id(), kind: HirStatementKind::Return(Some(value)), span: Span::default() }
    }

    fn reduction_shell(&self, op: HirReductionOp, source: &HirExpression, result_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Reduction {
                op,
                source: Box::new(source.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: None,
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(result_ty),
        )
    }

    fn descriptor(&self) -> SpaceLoweringDescriptor {
        SpaceLoweringDescriptor::from_space_def(self.space_def_id, &self.types)
            .expect("registered space")
            .expect("concrete descriptor")
    }
}

fn pred_eq_axis(axis: u32, value: i128) -> SpacePredicateExpr {
    SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(axis)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(value))),
    }
}

fn pred_and(lhs: SpacePredicateExpr, rhs: SpacePredicateExpr) -> SpacePredicateExpr {
    SpacePredicateExpr::Binary { op: SpacePredicateBinOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs) }
}

fn pred_not(inner: SpacePredicateExpr) -> SpacePredicateExpr {
    SpacePredicateExpr::Unary { op: SpacePredicateUnOp::Not, operand: Box::new(inner) }
}

fn finalize_builder(mut builder: FunctionBuilder<'_>, id: MirFunctionId, return_ty: MirType) -> MirFunction {
    let span = Span::default();
    let blocks = builder.finish_blocks();
    MirFunction {
        id,
        source: None,
        name: None,
        params: builder.storage.params,
        locals: builder.storage.locals,
        temps: builder.temps,
        blocks,
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

fn add_param(builder: &mut FunctionBuilder<'_>, local_id: u32, def_id: Option<DefId>, ty: TypeId) -> MirLocalId {
    let span = Span::default();
    let mir_ty = MirType::semantic(ty);
    let local = MirLocalId(local_id);
    builder
        .storage
        .params
        .push(MirParam { local, name: None, ty: mir_ty, mode: MirParamMode::Owned, span });
    builder
        .storage
        .locals
        .push(MirLocalDecl { id: local, name: None, ty: mir_ty, mutable: false, span });
    if let Some(def) = def_id {
        builder
            .bindings
            .insert(def, LocalBinding { local, ty: mir_ty });
    }
    local
}

fn append_list_i64(builder: &mut FunctionBuilder<'_>, list_local: MirLocalId, value: MirOperand, void_ty: MirType) {
    let span = Span::default();
    builder.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::Append),
        vec![MirOperand::Place(MirPlace::local(list_local)), value],
        void_ty,
        span,
    );
}

fn emit_create_filled_tensor(
    builder: &mut FunctionBuilder<'_>,
    fx: &FoldFixture,
    shape: &[i64],
    values: &[MirOperand],
    tensor_ty: TypeId,
) -> MirLocalId {
    let span = Span::default();
    let mir_ty = MirType::semantic(tensor_ty);
    let void_ty = MirType::semantic(fx.void_ty);
    let seed = builder.construct_temp(MirAggregateKind::Tensor, MirAggregateFields::Ordered(Vec::new()), mir_ty, span);
    let shape_ops: Vec<MirOperand> = shape
        .iter()
        .map(|&d| MirOperand::Constant(MirConstant::Int(d)))
        .collect();
    let shape_list = builder
        .scan_index_list(shape_ops, span)
        .expect("shape list");
    let created = builder.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
        vec![seed, MirOperand::Constant(MirConstant::Int(0)), shape_list],
        mir_ty,
        span,
    );
    let local = builder.next_local_id();
    builder
        .storage
        .locals
        .push(MirLocalDecl { id: local, name: None, ty: mir_ty, mutable: false, span });
    builder.assign(MirPlace::local(local), created, mir_ty, span);

    if shape.len() == 1 {
        for (idx, val) in values.iter().enumerate() {
            let coord = builder
                .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(idx as i64))], span)
                .expect("coord");
            builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![MirOperand::Place(MirPlace::local(local)), coord, val.clone()],
                void_ty,
                span,
            );
        }
    } else if shape.len() == 2 {
        let cols = usize::try_from(shape[1]).expect("cols");
        for (flat, val) in values.iter().enumerate() {
            let r = (flat / cols) as i64;
            let c = (flat % cols) as i64;
            let coord = builder
                .scan_index_list(
                    vec![
                        MirOperand::Constant(MirConstant::Int(r)),
                        MirOperand::Constant(MirConstant::Int(c)),
                    ],
                    span,
                )
                .expect("coord");
            builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![MirOperand::Place(MirPlace::local(local)), coord, val.clone()],
                void_ty,
                span,
            );
        }
    }
    local
}

fn emit_push_result_to_list(
    builder: &mut FunctionBuilder<'_>,
    fx: &FoldFixture,
    op: HirReductionOp,
    result_ty: TypeId,
    result_op: MirOperand,
    out_list: MirLocalId,
) {
    let span = Span::default();
    let void_ty = MirType::semantic(fx.void_ty);
    let bool_ty = MirType::semantic(fx.bool_ty);
    let point_ty = MirType::semantic(fx.point_ty);
    let is_optional = matches!(fx.types.get(result_ty), Type::Option(_));
    let is_arg = matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax);

    let push_point = |b: &mut FunctionBuilder<'_>, pt_op: MirOperand| {
        let pt_local = b.next_local_id();
        b.storage
            .locals
            .push(MirLocalDecl { id: pt_local, name: None, ty: point_ty, mutable: false, span });
        b.assign(MirPlace::local(pt_local), pt_op, point_ty, span);
        for sym in [fx.a_sym, fx.b_sym, fx.c_sym] {
            let mut place = MirPlace::local(pt_local);
            place.projections.push(MirProjection::Field(sym));
            append_list_i64(b, out_list, MirOperand::Place(place), void_ty);
        }
    };

    let push_scalar_as_i64 = |b: &mut FunctionBuilder<'_>, val_op: MirOperand| {
        let inner = b.types.nullable_inner(result_ty).unwrap_or(result_ty);
        if b.types.equals(inner, fx.inf_ty) {
            let conv = b.runtime_call_value(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: MirType::semantic(fx.inf_ty),
                    target_ty: MirType::semantic(fx.int_ty),
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![val_op],
                MirType::semantic(fx.int_ty),
                span,
            );
            append_list_i64(b, out_list, conv, void_ty);
        } else {
            append_list_i64(b, out_list, val_op, void_ty);
        }
    };

    if !is_optional {
        if is_arg {
            push_point(builder, result_op);
        } else {
            push_scalar_as_i64(builder, result_op);
        }
        return;
    }

    let opt_local = builder.next_local_id();
    let opt_ty = MirType::semantic(result_ty);
    builder
        .storage
        .locals
        .push(MirLocalDecl { id: opt_local, name: None, ty: opt_ty, mutable: false, span });
    builder.assign(MirPlace::local(opt_local), result_op, opt_ty, span);

    let is_nil = builder.assign_temp(
        MirValueKind::Option(MirOptionOp::IsNil(MirOperand::Place(MirPlace::local(opt_local)))),
        bool_ty,
        span,
    );
    let nil_block = builder.fresh_block(span);
    let some_block = builder.fresh_block(span);
    let join_block = builder.fresh_block(span);
    builder.terminate_current(
        MirTerminatorKind::Branch { condition: is_nil, then_block: nil_block, else_block: some_block },
        span,
    );

    builder.switch_to(nil_block);
    append_list_i64(builder, out_list, MirOperand::Constant(MirConstant::Int(0)), void_ty);
    builder.terminate_current(MirTerminatorKind::Goto(join_block), span);

    builder.switch_to(some_block);
    append_list_i64(builder, out_list, MirOperand::Constant(MirConstant::Int(1)), void_ty);
    let inner_id = fx.types.nullable_inner(result_ty).unwrap_or(fx.int_ty);
    let inner_ty = if is_arg { point_ty } else { MirType::semantic(inner_id) };
    let unwrapped = builder.assign_temp(
        MirValueKind::Option(MirOptionOp::Unwrap {
            value: MirOperand::Place(MirPlace::local(opt_local)),
            mode: MirOptionUnwrapMode::Assume,
        }),
        inner_ty,
        span,
    );
    if is_arg {
        push_point(builder, unwrapped);
    } else if fx.types.equals(inner_id, fx.inf_ty) {
        let conv = builder.runtime_call_value(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: MirType::semantic(fx.inf_ty),
                target_ty: MirType::semantic(fx.int_ty),
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![unwrapped],
            MirType::semantic(fx.int_ty),
            span,
        );
        append_list_i64(builder, out_list, conv, void_ty);
    } else {
        append_list_i64(builder, out_list, unwrapped, void_ty);
    }
    builder.terminate_current(MirTerminatorKind::Goto(join_block), span);
    builder.switch_to(join_block);
}

fn compile_and_run_with_counts(
    program: MirProgram,
    types: &TypeTable,
    interner: &Interner,
    inputs: Vec<String>,
) -> (Vec<i64>, usize, usize) {
    let ctx = MirValidationContext::new(types);
    validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, interner, &symbols, &Default::default())
        .unwrap_or_else(|e| panic!("CLIF JIT failed: {e:?}"));
    RT.with(|cell| cell.borrow_mut().reset(inputs));
    let status = unsafe { (jit.incipit())(std::ptr::null_mut()) };
    assert_eq!(status, 0, "JIT exit status non-zero");
    RT.with(|cell| {
        let st = cell.borrow();
        assert_eq!(
            st.frame_enter_count, st.frame_leave_count,
            "unbalanced FRAME_ENTER/FRAME_LEAVE: {} vs {}",
            st.frame_enter_count, st.frame_leave_count
        );
        assert_eq!(st.tensors.len(), 0, "leaked tensors after exit: {}", st.tensors.len());
        (
            st.lists[0].items_i64(),
            st.worker_tensor_create_count,
            st.total_tensor_create_count,
        )
    })
}

fn compile_and_run(program: MirProgram, types: &TypeTable, interner: &Interner, inputs: Vec<String>) -> Vec<i64> {
    compile_and_run_with_counts(program, types, interner, inputs).0
}

fn result_type_for(fx: &FoldFixture, op: HirReductionOp, optional: bool) -> TypeId {
    match (op, optional) {
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, true) => fx.opt_point_ty,
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, false) => fx.point_ty,
        (HirReductionOp::Min | HirReductionOp::Max, true) => fx.opt_int_ty,
        (HirReductionOp::Min | HirReductionOp::Max, false) => fx.int_ty,
        _ => panic!("unsupported op"),
    }
}

fn inf_result_type_for(fx: &FoldFixture, op: HirReductionOp, optional: bool) -> TypeId {
    match (op, optional) {
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, true) => fx.opt_point_ty,
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, false) => fx.point_ty,
        (HirReductionOp::Min | HirReductionOp::Max, true) => fx.opt_inf_ty,
        (HirReductionOp::Min | HirReductionOp::Max, false) => fx.inf_ty,
        _ => panic!("unsupported op"),
    }
}

fn build_scalar_dials_body(fx: &FoldFixture, point_def: DefId) -> HirBlock {
    let a = fx.point_field(point_def, fx.a_sym);
    let b = fx.point_field(point_def, fx.b_sym);
    let c = fx.point_field(point_def, fx.c_sym);

    let u = fx.bin(
        HirBinOp::Sub,
        fx.bin(HirBinOp::Add, fx.bin(HirBinOp::Add, a.clone(), b.clone()), c.clone()),
        fx.int_lit(4),
    );
    let v = fx.bin(
        HirBinOp::Sub,
        fx.bin(
            HirBinOp::Add,
            fx.bin(HirBinOp::Sub, fx.bin(HirBinOp::Mul, fx.int_lit(2), a), b),
            fx.bin(HirBinOp::Mul, fx.int_lit(2), c),
        ),
        fx.int_lit(1),
    );
    let score = fx.bin(
        HirBinOp::Add,
        fx.bin(HirBinOp::Mul, u.clone(), u),
        fx.bin(HirBinOp::Mul, v.clone(), v),
    );
    HirBlock::simple(vec![fx.return_stmt(score)], None, Span::default())
}

struct RowDialsIds {
    a_tensor: DefId,
    b_tensor: DefId,
    c_tensor: DefId,
    t_tensor: DefId,
    point_def: DefId,
    coords: [(DefId, Symbol); 3],
    body: HirBlock,
}

fn build_row_dials_hir(fx: &FoldFixture) -> RowDialsIds {
    let a_tensor = DefId(USER_DEF_ID_BASE + 20);
    let b_tensor = DefId(USER_DEF_ID_BASE + 21);
    let c_tensor = DefId(USER_DEF_ID_BASE + 22);
    let t_tensor = DefId(USER_DEF_ID_BASE + 23);
    let row_var = DefId(USER_DEF_ID_BASE + 25);
    let point_def = DefId(USER_DEF_ID_BASE + 26);
    let a_pos = DefId(USER_DEF_ID_BASE + 27);
    let b_pos = DefId(USER_DEF_ID_BASE + 28);
    let c_pos = DefId(USER_DEF_ID_BASE + 29);

    let a_ref = fx.widen_to_inf(fx.index_2d(
        fx.path(a_tensor, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(a_pos, fx.int_ty),
        fx.int_ty,
    ));
    let b_ref = fx.widen_to_inf(fx.index_2d(
        fx.path(b_tensor, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(b_pos, fx.int_ty),
        fx.int_ty,
    ));
    let c_ref = fx.widen_to_inf(fx.index_2d(
        fx.path(c_tensor, fx.tensor_2x2_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(c_pos, fx.int_ty),
        fx.int_ty,
    ));
    let t_ref = fx.widen_to_inf(fx.index_1d(fx.path(t_tensor, fx.tensor_2_ty), fx.path(row_var, fx.int_ty), fx.int_ty));
    let res = fx.bin_ty(
        HirBinOp::Sub,
        fx.bin_ty(
            HirBinOp::Add,
            fx.bin_ty(HirBinOp::Add, a_ref, b_ref, fx.inf_ty),
            c_ref,
            fx.inf_ty,
        ),
        t_ref,
        fx.inf_ty,
    );
    let sq = fx.bin_ty(HirBinOp::Mul, res.clone(), res, fx.inf_ty);
    let sum_body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());
    let range = fx.range_excl(fx.int_lit(0), fx.int_lit(2));
    let sum_expr = fx.sum_reduction(range, row_var, Symbol(40), sum_body);
    let body = HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default());

    RowDialsIds {
        a_tensor,
        b_tensor,
        c_tensor,
        t_tensor,
        point_def,
        coords: [(a_pos, Symbol(51)), (b_pos, Symbol(52)), (c_pos, Symbol(53))],
        body,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_scalar_route_jit(
    fx: &FoldFixture,
    op: HirReductionOp,
    optional: bool,
    constant_body: Option<i64>,
    identity_int: Option<i64>,
    identity_point: Option<[i64; 3]>,
    mode: HostSpaceOptRouteMode,
    preflight_override: Option<IntegerRangeProof>,
) -> (Vec<i64>, usize) {
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = result_type_for(fx, op, optional);
    let shell = fx.reduction_shell(op, &source, result_ty);
    let body = match constant_body {
        Some(v) => HirBlock::simple(vec![fx.return_stmt(fx.int_lit(v as u64))], None, Span::default()),
        None => build_scalar_dials_body(fx, point_def),
    };

    let fallback_pt_def = DefId(101);
    let identity_expr = if let Some(val) = identity_int {
        Some(if val < 0 {
            fx.neg_int_lit(val.unsigned_abs())
        } else {
            fx.int_lit(val as u64)
        })
    } else if identity_point.is_some() {
        Some(fx.path(fallback_pt_def, fx.point_ty))
    } else {
        None
    };

    let red = ReductionExpr {
        op,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&body),
        identity: identity_expr.as_ref(),
        conversion: None,
        expr: &shell,
    };

    let mut worker = FunctionBuilder::new(&fx.types);
    let out_list_param = add_param(&mut worker, 0, None, fx.list_int_ty);
    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);

    if let Some(coords) = identity_point {
        let pt_local = worker.next_local_id();
        let pt_mir_ty = MirType::semantic(fx.point_ty);
        worker.storage.locals.push(MirLocalDecl {
            id: pt_local,
            name: None,
            ty: pt_mir_ty,
            mutable: false,
            span: Span::default(),
        });
        let fields = coords
            .into_iter()
            .map(|c| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(c))))
            .collect();
        let pt_val = worker.construct_temp(
            MirAggregateKind::Point,
            MirAggregateFields::Ordered(fields),
            pt_mir_ty,
            Span::default(),
        );
        worker.assign(MirPlace::local(pt_local), pt_val, pt_mir_ty, Span::default());
        worker
            .bindings
            .insert(fallback_pt_def, LocalBinding { local: pt_local, ty: pt_mir_ty });
    }

    let fold_res = worker
        .lower_space_extremum_with_route_mode(
            red,
            HostRouteOptions {
                mode,
                max_scratch_bytes: 2048,
                dynamic_row_extent_expr: None,
                visit_counter: None,
                preflight_override,
            },
        )
        .expect("lower_space_extremum_with_route_mode succeeds");
    assert!(worker.errors.is_empty(), "errors: {:?}", worker.errors);
    emit_push_result_to_list(&mut worker, fx, op, result_ty, fold_res.operand, out_list_param);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

    let mut caller = FunctionBuilder::new(&fx.types);
    let c_entry = caller.fresh_block(Span::default());
    caller.switch_to(c_entry);
    let out_list = caller.next_local_id();
    let list_ty = MirType::semantic(fx.list_int_ty);
    caller.storage.locals.push(MirLocalDecl {
        id: out_list,
        name: None,
        ty: list_ty,
        mutable: true,
        span: Span::default(),
    });
    let empty_list = caller.construct_temp(
        MirAggregateKind::Array,
        MirAggregateFields::Ordered(Vec::new()),
        list_ty,
        Span::default(),
    );
    caller.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());
    caller.append_stmt(radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![MirOperand::Place(MirPlace::local(out_list))],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

    let (items, _worker_creates, total_creates) = compile_and_run_with_counts(
        MirProgram { functions: vec![caller_fn, worker_fn] },
        &fx.types,
        &fx.interner,
        vec![],
    );
    (items, total_creates)
}

#[allow(clippy::too_many_arguments)]
fn run_row_route_jit(
    fx: &FoldFixture,
    op: HirReductionOp,
    optional: bool,
    t_values: [i64; 2],
    mode: HostSpaceOptRouteMode,
    preflight_override: Option<IntegerRangeProof>,
    count_visits: bool,
) -> (Vec<i64>, usize, MirFunction, HostFactoredFoldResult) {
    let ids = build_row_dials_hir(fx);
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = inf_result_type_for(fx, op, optional);
    let shell = fx.reduction_shell(op, &source, result_ty);
    let binding = (ids.point_def, Symbol(50));
    let red = ReductionExpr {
        op,
        source: &source,
        lockstep: &[],
        coordinates: &ids.coords,
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&ids.body),
        identity: None,
        conversion: None,
        expr: &shell,
    };

    let mut worker = FunctionBuilder::new(&fx.types);
    let _la = add_param(&mut worker, 0, Some(ids.a_tensor), fx.tensor_2x3_ty);
    let _lb = add_param(&mut worker, 1, Some(ids.b_tensor), fx.tensor_2x3_ty);
    let _lc = add_param(&mut worker, 2, Some(ids.c_tensor), fx.tensor_2x2_ty);
    let _lt = add_param(&mut worker, 3, Some(ids.t_tensor), fx.tensor_2_ty);
    let out_list_param = add_param(&mut worker, 4, None, fx.list_int_ty);

    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);

    let int_mir_ty = MirType::semantic(fx.int_ty);
    let visit_counter = if count_visits {
        let vc = worker.next_local_id();
        worker.storage.locals.push(MirLocalDecl {
            id: vc,
            name: None,
            ty: int_mir_ty,
            mutable: true,
            span: Span::default(),
        });
        worker.assign(
            MirPlace::local(vc),
            MirOperand::Constant(MirConstant::Int(0)),
            int_mir_ty,
            Span::default(),
        );
        Some(vc)
    } else {
        None
    };

    let fold_res = worker
        .lower_space_extremum_with_route_mode(
            red,
            HostRouteOptions {
                mode,
                max_scratch_bytes: 2048,
                dynamic_row_extent_expr: None,
                visit_counter,
                preflight_override,
            },
        )
        .expect("row route lowering succeeds");
    assert!(worker.errors.is_empty(), "errors: {:?}", worker.errors);
    emit_push_result_to_list(&mut worker, fx, op, result_ty, fold_res.operand.clone(), out_list_param);
    if let Some(vc) = visit_counter {
        append_list_i64(
            &mut worker,
            out_list_param,
            MirOperand::Place(MirPlace::local(vc)),
            MirType::semantic(fx.void_ty),
        );
    }
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

    let mut caller = FunctionBuilder::new(&fx.types);
    let c_entry = caller.fresh_block(Span::default());
    caller.switch_to(c_entry);
    let out_list = caller.next_local_id();
    let list_ty = MirType::semantic(fx.list_int_ty);
    caller.storage.locals.push(MirLocalDecl {
        id: out_list,
        name: None,
        ty: list_ty,
        mutable: true,
        span: Span::default(),
    });
    let empty_list = caller.construct_temp(
        MirAggregateKind::Array,
        MirAggregateFields::Ordered(Vec::new()),
        list_ty,
        Span::default(),
    );
    caller.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());

    let to_ops = |vals: &[i64]| -> Vec<MirOperand> {
        vals.iter()
            .map(|&v| MirOperand::Constant(MirConstant::Int(v)))
            .collect()
    };
    let la = emit_create_filled_tensor(&mut caller, fx, &[2, 3], &to_ops(&[0, 2, 1, 0, 4, 2]), fx.tensor_2x3_ty);
    let lb = emit_create_filled_tensor(&mut caller, fx, &[2, 3], &to_ops(&[0, 1, 3, 0, -1, -3]), fx.tensor_2x3_ty);
    let lc = emit_create_filled_tensor(&mut caller, fx, &[2, 2], &to_ops(&[0, 2, 0, 4]), fx.tensor_2x2_ty);
    let lt = emit_create_filled_tensor(&mut caller, fx, &[2], &to_ops(&t_values), fx.tensor_2_ty);

    caller.append_stmt(radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![
                MirOperand::Place(MirPlace::local(la)),
                MirOperand::Place(MirPlace::local(lb)),
                MirOperand::Place(MirPlace::local(lc)),
                MirOperand::Place(MirPlace::local(lt)),
                MirOperand::Place(MirPlace::local(out_list)),
            ],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

    let (items, creates, _) = compile_and_run_with_counts(
        MirProgram { functions: vec![caller_fn, worker_fn.clone()] },
        &fx.types,
        &fx.interner,
        vec![],
    );
    (items, creates, worker_fn, fold_res)
}

// ============================================================================
// Acceptance Tests (space_opt_3_2_*)
// ============================================================================

#[test]
fn space_opt_3_2_dials_all_four_ops_direct_vs_factored_and_partitioned_tie() {
    let fx = FoldFixture::new();
    let ops = [
        HirReductionOp::Min,
        HirReductionOp::Max,
        HirReductionOp::ArgMin,
        HirReductionOp::ArgMax,
    ];

    // 1. Scalar Dials (u² + v², equivalent to T = [4, 1]) across all 4 operators
    for &op in &ops {
        let (direct, _) = run_scalar_route_jit(&fx, op, false, None, None, None, HostSpaceOptRouteMode::Direct, None);
        let (factored, creates) =
            run_scalar_route_jit(&fx, op, false, None, None, None, HostSpaceOptRouteMode::Factored, None);
        assert_eq!(creates, 1, "scalar factored {op:?} must allocate 1 scratch table");
        assert_eq!(factored, direct, "scalar Direct vs Factored parity failed for {op:?}");
        match op {
            HirReductionOp::Min => assert_eq!(factored, vec![1]),
            HirReductionOp::Max => assert_eq!(factored, vec![49]),
            HirReductionOp::ArgMin => assert_eq!(factored, vec![0, 3, 2]),
            HirReductionOp::ArgMax => assert_eq!(factored, vec![2, 0, 2]),
            _ => panic!("unexpected op"),
        }
    }

    // 2. Two-row Dials: T = [4, 1] and T = [0, 0] across all 4 operators
    for &op in &ops {
        let (direct, _, _, _) = run_row_route_jit(&fx, op, false, [4, 1], HostSpaceOptRouteMode::Direct, None, false);
        let (factored, creates, _, _) =
            run_row_route_jit(&fx, op, false, [4, 1], HostSpaceOptRouteMode::Factored, None, false);
        assert_eq!(creates, 1, "two-row factored {op:?} must allocate 1 scratch table");
        assert_eq!(factored, direct, "two-row T=[4,1] Direct vs Factored parity failed for {op:?}");
        match op {
            HirReductionOp::Min => assert_eq!(factored, vec![1]),
            HirReductionOp::Max => assert_eq!(factored, vec![49]),
            HirReductionOp::ArgMin => assert_eq!(factored, vec![0, 3, 2]),
            HirReductionOp::ArgMax => assert_eq!(factored, vec![2, 0, 2]),
            _ => panic!("unexpected op"),
        }

        let (direct_zero, _, _, _) =
            run_row_route_jit(&fx, op, false, [0, 0], HostSpaceOptRouteMode::Direct, None, false);
        let (factored_zero, _, _, _) =
            run_row_route_jit(&fx, op, false, [0, 0], HostSpaceOptRouteMode::Factored, None, false);
        assert_eq!(
            factored_zero, direct_zero,
            "two-row T=[0,0] Direct vs Factored parity failed for {op:?}"
        );
        match op {
            HirReductionOp::Min => assert_eq!(factored_zero, vec![0]),
            HirReductionOp::ArgMin => assert_eq!(factored_zero, vec![0, 0, 0]),
            _ => {}
        }
    }

    // 3. All-equal scores (constant 7 everywhere) across all 4 operators
    for &op in &ops {
        let (direct, _) =
            run_scalar_route_jit(&fx, op, false, Some(7), None, None, HostSpaceOptRouteMode::Direct, None);
        let (factored, _) =
            run_scalar_route_jit(&fx, op, false, Some(7), None, None, HostSpaceOptRouteMode::Factored, None);
        assert_eq!(factored, direct, "constant-7 Direct vs Factored parity failed for {op:?}");
        match op {
            HirReductionOp::Min | HirReductionOp::Max => assert_eq!(factored, vec![7]),
            HirReductionOp::ArgMin | HirReductionOp::ArgMax => assert_eq!(factored, vec![0, 0, 0]),
            _ => panic!("unexpected op"),
        }
    }

    // 4. Partitioned tie test (explicit acceptance case):
    // Stream partition B [9..18) FIRST (sees tied point [1,2,0] ordinal 10, score 1),
    // then partition A [0..9) (sees tied point [0,2,1] ordinal 5, score 1).
    // Test BOTH merge(dst=part_b, src=part_a) AND reverse merge(dst=part_a, src=part_b).
    {
        let descriptor = fx.descriptor();
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);
        let body = build_scalar_dials_body(&fx, point_def);
        let red = ReductionExpr {
            op: HirReductionOp::ArgMin,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &shell,
        };

        let mut worker = FunctionBuilder::new(&fx.types);
        let out_list_param = add_param(&mut worker, 0, None, fx.list_int_ty);
        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);

        let candidate = worker
            .discover_space_extremum_candidate(red)
            .expect("candidate");
        let deps = worker
            .analyze_space_extremum_dependencies(&candidate, red, DependencyBudget::default())
            .expect("deps");
        let safety = worker.analyze_space_extremum_safety(&candidate, red, &deps, &SafetyInputFacts::default());
        let normalized = worker
            .normalize_space_extremum_quadratic(&candidate, red, &safety, NormalizeBudget::default())
            .expect("normalized");
        let proof = prove_normalized_quadratic_ranges(
            &candidate,
            &descriptor,
            &safety,
            &normalized,
            ExecutionTargetContract::HostExact,
        )
        .expect("proof");
        let tables = worker
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: 2048,
                span: Span::default(),
            })
            .expect("prep");

        // Merge direction 1: part_b [9, 18) streamed FIRST, then part_a [0, 9), merge part_a into part_b
        let (part_b, _) = worker
            .emit_stream_factored_partial(HostFactoredFoldRequest {
                reduction: red,
                candidate: &candidate,
                descriptor: &descriptor,
                tables: &tables,
                ordinal_range: Some((9, 18)),
                visit_counter: None,
            })
            .expect("part_b");
        let (part_a, _) = worker
            .emit_stream_factored_partial(HostFactoredFoldRequest {
                reduction: red,
                candidate: &candidate,
                descriptor: &descriptor,
                tables: &tables,
                ordinal_range: Some((0, 9)),
                visit_counter: None,
            })
            .expect("part_a");
        worker
            .emit_merge_factored_partials(&part_b, &part_a, Span::default())
            .expect("merge a into b");
        let win_b = worker
            .emit_finish_factored_partial(&part_b, red, &descriptor, None)
            .expect("finish b");
        emit_push_result_to_list(&mut worker, &fx, HirReductionOp::ArgMin, fx.point_ty, win_b, out_list_param);
        append_list_i64(
            &mut worker,
            out_list_param,
            MirOperand::Place(MirPlace::local(part_b.winner_ordinal)),
            MirType::semantic(fx.void_ty),
        );
        append_list_i64(
            &mut worker,
            out_list_param,
            MirOperand::Temp(part_b.bucket.score),
            MirType::semantic(fx.void_ty),
        );

        // Reverse merge direction 2: stream fresh part_a2 [0, 9) and part_b2 [9, 18), merge part_b2 into part_a2
        let (part_a2, _) = worker
            .emit_stream_factored_partial(HostFactoredFoldRequest {
                reduction: red,
                candidate: &candidate,
                descriptor: &descriptor,
                tables: &tables,
                ordinal_range: Some((0, 9)),
                visit_counter: None,
            })
            .expect("part_a2");
        let (part_b2, _) = worker
            .emit_stream_factored_partial(HostFactoredFoldRequest {
                reduction: red,
                candidate: &candidate,
                descriptor: &descriptor,
                tables: &tables,
                ordinal_range: Some((9, 18)),
                visit_counter: None,
            })
            .expect("part_b2");
        worker
            .emit_merge_factored_partials(&part_a2, &part_b2, Span::default())
            .expect("merge b into a");
        let win_a = worker
            .emit_finish_factored_partial(&part_a2, red, &descriptor, None)
            .expect("finish a");
        emit_push_result_to_list(&mut worker, &fx, HirReductionOp::ArgMin, fx.point_ty, win_a, out_list_param);
        append_list_i64(
            &mut worker,
            out_list_param,
            MirOperand::Place(MirPlace::local(part_a2.winner_ordinal)),
            MirType::semantic(fx.void_ty),
        );
        append_list_i64(
            &mut worker,
            out_list_param,
            MirOperand::Temp(part_a2.bucket.score),
            MirType::semantic(fx.void_ty),
        );

        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

        let mut caller = FunctionBuilder::new(&fx.types);
        let c_entry = caller.fresh_block(Span::default());
        caller.switch_to(c_entry);
        let out_list = caller.next_local_id();
        let list_ty = MirType::semantic(fx.list_int_ty);
        caller.storage.locals.push(MirLocalDecl {
            id: out_list,
            name: None,
            ty: list_ty,
            mutable: true,
            span: Span::default(),
        });
        let empty_list = caller.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            list_ty,
            Span::default(),
        );
        caller.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());
        caller.append_stmt(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Place(MirPlace::local(out_list))],
            },
            span: Span::default(),
        });
        caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

        let output = compile_and_run(
            MirProgram { functions: vec![caller_fn, worker_fn] },
            &fx.types,
            &fx.interner,
            vec![],
        );
        // [a, b, c, ordinal, score] for both merge directions
        assert_eq!(output, vec![0, 3, 2, 5, 1, 0, 3, 2, 5, 1]);
    }
}

#[test]
fn space_opt_3_2_holes_empty_domain_and_first_row_removed_parity() {
    let ops = [
        HirReductionOp::Min,
        HirReductionOp::Max,
        HirReductionOp::ArgMin,
        HirReductionOp::ArgMax,
    ];

    // 1. First winner removed: `without a == 0 and b == 3 and c == 2`
    {
        let pred = pred_not(pred_and(pred_and(pred_eq_axis(0, 0), pred_eq_axis(1, 3)), pred_eq_axis(2, 2)));
        let fx = FoldFixture::new_with_predicate(pred, false);
        for &op in &ops {
            let (direct, _) =
                run_scalar_route_jit(&fx, op, true, None, None, None, HostSpaceOptRouteMode::Direct, None);
            let (factored, _) =
                run_scalar_route_jit(&fx, op, true, None, None, None, HostSpaceOptRouteMode::Factored, None);
            assert_eq!(factored, direct, "one-hole parity failed for {op:?}");
            match op {
                HirReductionOp::Min => assert_eq!(factored, vec![1, 1]),
                HirReductionOp::Max => assert_eq!(factored, vec![1, 49]),
                HirReductionOp::ArgMin => assert_eq!(factored, vec![1, 2, 3, 0]),
                HirReductionOp::ArgMax => assert_eq!(factored, vec![1, 2, 0, 2]),
                _ => panic!("unexpected op"),
            }
        }
    }

    // 2. All members removed: unsatisfiable predicate `with a == 99` AND zero-extent empty domain
    for (fx, label) in [
        (FoldFixture::new_with_predicate(pred_eq_axis(0, 99), false), "unsatisfiable"),
        (
            FoldFixture::new_with_predicate(SpacePredicateExpr::bool(true), true),
            "zero_extent",
        ),
    ] {
        for &op in &ops {
            // 2a. Optional result -> none (`[0]`)
            let (direct_none, _) =
                run_scalar_route_jit(&fx, op, true, None, None, None, HostSpaceOptRouteMode::Direct, None);
            let (factored_none, _) =
                run_scalar_route_jit(&fx, op, true, None, None, None, HostSpaceOptRouteMode::Factored, None);
            assert_eq!(factored_none, vec![0], "{label} optional {op:?} must return none");
            assert_eq!(factored_none, direct_none, "{label} optional parity failed for {op:?}");

            // 2b. With identity fallback -> exact fallback
            let (id_int, id_pt) = if matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax) {
                (None, Some([99, 99, 99]))
            } else {
                (Some(-1), None)
            };
            let (direct_id, _) =
                run_scalar_route_jit(&fx, op, false, None, id_int, id_pt, HostSpaceOptRouteMode::Direct, None);
            let (factored_id, _) =
                run_scalar_route_jit(&fx, op, false, None, id_int, id_pt, HostSpaceOptRouteMode::Factored, None);
            assert_eq!(factored_id, direct_id, "{label} identity parity failed for {op:?}");
            if matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax) {
                assert_eq!(factored_id, vec![99, 99, 99]);
            } else {
                assert_eq!(factored_id, vec![-1]);
            }
        }
    }

    // 3. First complete row removed: `without a == 0` (removes ordinals 0..6)
    {
        let fx = FoldFixture::new_with_predicate(pred_not(pred_eq_axis(0, 0)), false);
        for &op in &ops {
            let (direct, _) =
                run_scalar_route_jit(&fx, op, true, None, None, None, HostSpaceOptRouteMode::Direct, None);
            let (factored, _) =
                run_scalar_route_jit(&fx, op, true, None, None, None, HostSpaceOptRouteMode::Factored, None);
            assert_eq!(factored, direct, "first-row-removed parity failed for {op:?}");
            match op {
                HirReductionOp::Min => assert_eq!(factored, vec![1, 1]),
                HirReductionOp::Max => assert_eq!(factored, vec![1, 49]),
                HirReductionOp::ArgMin => assert_eq!(factored, vec![1, 2, 3, 0]),
                HirReductionOp::ArgMax => assert_eq!(factored, vec![1, 2, 0, 2]),
                _ => panic!("unexpected op"),
            }
        }
    }

    // 4. Runtime preflight fallback on Factored route executes Direct fallback cleanly with ZERO scratch TensorCreate
    {
        let fx = FoldFixture::new();
        let ids = build_row_dials_hir(&fx);
        let mut proof = prove_dynamic_row_sum_preflight(
            2,
            4,
            &[
                (ids.a_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] }),
                (ids.b_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] }),
                (ids.c_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 2] }),
                (ids.t_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2] }),
            ],
            None,
            ExecutionTargetContract::HostExact,
        )
        .expect("preflight proof");
        if let Some(guard) = &mut proof.preflight {
            for input in &mut guard.input_guards {
                input.allowed_range = ExactIntRange { lo: -10, hi: 10 };
            }
        }

        for &op in &ops {
            let (direct, _, _, _) =
                run_row_route_jit(&fx, op, false, [99, 1], HostSpaceOptRouteMode::Direct, None, false);
            let (factored, creates, _, _) = run_row_route_jit(
                &fx,
                op,
                false,
                [99, 1],
                HostSpaceOptRouteMode::Factored,
                Some(proof.clone()),
                false,
            );
            assert_eq!(creates, 0, "runtime preflight fallback for {op:?} must emit ZERO TensorCreate");
            assert_eq!(factored, direct, "runtime preflight fallback parity failed for {op:?}");
        }
    }
}

#[test]
fn space_opt_3_2_visit_counts_and_mir_excludes_full_grid_and_row_recomputation() {
    // 1. Visit counts across unrestricted, one-hole, first-row-removed, and empty domains
    let visit_cases = [
        (FoldFixture::new(), 18_i64, "unrestricted"),
        (
            FoldFixture::new_with_predicate(
                pred_not(pred_and(pred_and(pred_eq_axis(0, 0), pred_eq_axis(1, 3)), pred_eq_axis(2, 2))),
                false,
            ),
            17_i64,
            "one_hole",
        ),
        (
            FoldFixture::new_with_predicate(pred_not(pred_eq_axis(0, 0)), false),
            12_i64,
            "first_row_removed",
        ),
        (
            FoldFixture::new_with_predicate(pred_eq_axis(0, 99), false),
            0_i64,
            "unsatisfiable_empty",
        ),
        (
            FoldFixture::new_with_predicate(SpacePredicateExpr::bool(true), true),
            0_i64,
            "zero_extent_empty",
        ),
    ];

    for (fx, expected_visits, label) in visit_cases {
        let optional = label != "unrestricted";
        let (out, _, _, _) = run_row_route_jit(
            &fx,
            HirReductionOp::ArgMin,
            optional,
            [4, 1],
            HostSpaceOptRouteMode::Factored,
            None,
            true,
        );
        let actual_visits = *out.last().expect("visit counter pushed");
        assert_eq!(actual_visits, expected_visits, "visit count mismatch for {label}");
    }

    // 2. Inspect generated MIR of the factored two-row Dials ArgMin function directly
    {
        let fx = FoldFixture::new();
        let (out, creates, worker_fn, fold_res) = run_row_route_jit(
            &fx,
            HirReductionOp::ArgMin,
            false,
            [4, 1],
            HostSpaceOptRouteMode::Factored,
            None,
            false,
        );
        assert_eq!(out, vec![0, 3, 2]);
        assert_eq!(creates, 1);
        assert!(!fold_res.point_loop_blocks.is_empty(), "factored loop blocks must be recorded");
        assert!(
            fold_res.fold_entry_block.0 < worker_fn.blocks.len() as u32
                && fold_res.fold_exit_block.0 < worker_fn.blocks.len() as u32
        );

        let loop_set: BTreeSet<MirBlockId> = fold_res.point_loop_blocks.iter().copied().collect();

        // Find the single TensorCreate destination buffer_local across the function
        let mut tensor_creates = Vec::new();
        for block in &worker_fn.blocks {
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { destination: Some(dest), call } = &stmt.kind
                    && call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorCreate)
                {
                    tensor_creates.push(dest.clone());
                }
            }
        }
        assert_eq!(
            tensor_creates.len(),
            1,
            "expected exactly 1 TensorCreate (30-cell factor table)"
        );

        // Find the MirLocalId holding the created factor buffer (assigned from `tensor_creates[0]`)
        let created_place = &tensor_creates[0];
        let buffer_local = worker_fn
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .find_map(|stmt| match &stmt.kind {
                MirStatementKind::Assign {
                    place: MirPlace { base: MirPlaceBase::Local(local), projections },
                    value,
                } if projections.is_empty() => {
                    let matches_place = matches!(
                        &value.kind,
                        MirValueKind::Operand(MirOperand::Place(p)) if p == created_place
                    );
                    let matches_temp = matches!(
                        (&created_place.base, &value.kind),
                        (
                            MirPlaceBase::Temp(t1),
                            MirValueKind::Operand(MirOperand::Temp(t2)),
                        ) if t1 == t2 && created_place.projections.is_empty()
                    );
                    (matches_place || matches_temp).then_some(*local)
                }
                _ => None,
            })
            .expect("buffer_local assigned from TensorCreate");

        // Identify the `else_block` (direct runtime fallback) of the `ready_local` branch so we
        // can inspect both `point_loop_blocks` and the entire factored execution path.
        // Identify the `else_block` (direct runtime fallback) of the `ready_local` branch:
        // it is the unique `Branch` whose `then_block` reaches `point_loop_blocks` and whose
        // `else_block` does not reach `point_loop_blocks`.
        let reaches_loop = |start: MirBlockId| -> bool {
            let mut seen = BTreeSet::new();
            let mut stack = vec![start];
            while let Some(cur) = stack.pop() {
                if !seen.insert(cur) || cur == fold_res.fold_exit_block {
                    continue;
                }
                if loop_set.contains(&cur) {
                    return true;
                }
                stack.extend(radix_mir::visit::terminator_successors(
                    &worker_fn.blocks[cur.0 as usize].terminator.kind,
                ));
            }
            false
        };
        let direct_fallback_entry = worker_fn.blocks.iter().find_map(|b| {
            if let MirTerminatorKind::Branch { then_block, else_block, .. } = &b.terminator.kind
                && reaches_loop(*then_block)
                && !reaches_loop(*else_block)
            {
                return Some(*else_block);
            }
            None
        });
        let mut factored_path_blocks = BTreeSet::new();
        let mut bfs = vec![MirBlockId(0)];
        while let Some(cur) = bfs.pop() {
            if Some(cur) == direct_fallback_entry || !factored_path_blocks.insert(cur) {
                continue;
            }
            bfs.extend(radix_mir::visit::terminator_successors(
                &worker_fn.blocks[cur.0 as usize].terminator.kind,
            ));
        }

        let mut loop_tensor_gets = 0usize;
        let mut factored_points = 0usize;
        for (idx, block) in worker_fn.blocks.iter().enumerate() {
            let block_id = MirBlockId(u32::try_from(idx).expect("block id"));
            let in_loop = loop_set.contains(&block_id);
            let on_factored_path = factored_path_blocks.contains(&block_id);
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                    match call.intrinsic {
                        MirIntrinsic::Collection(MirCollectionOp::TensorCreate) => {
                            assert!(!in_loop, "TensorCreate must NOT appear inside point_loop_blocks");
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TensorSet) => {
                            assert!(!in_loop, "TensorSet must NOT appear inside point_loop_blocks");
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TensorGet) => {
                            if in_loop {
                                loop_tensor_gets += 1;
                                assert_eq!(
                                    call.args.first(),
                                    Some(&MirOperand::Place(MirPlace::local(buffer_local))),
                                    "point_loop_blocks TensorGet must target ONLY tables.buffer_local (no row recomputation)"
                                );
                            }
                        }
                        _ => {}
                    }
                }
                if let MirStatementKind::Construct { aggregate, .. } = &stmt.kind
                    && aggregate.kind == MirAggregateKind::Point
                {
                    assert!(
                        !in_loop,
                        "MirAggregateKind::Point must NOT be constructed inside point_loop_blocks"
                    );
                    if on_factored_path {
                        factored_points += 1;
                    }
                }
            }
        }
        assert!(loop_tensor_gets > 0, "factored loop must read from factor buffer");
        assert_eq!(
            factored_points, 1,
            "Point must be constructed strictly once at the factored result boundary"
        );
    }

    // 3. I128-accumulated factored fold (`accumulator_width == I128`, narrowing to `i64` score) matches Direct
    {
        let fx = FoldFixture::new();
        let descriptor = fx.descriptor();
        let ops = [
            HirReductionOp::Min,
            HirReductionOp::Max,
            HirReductionOp::ArgMin,
            HirReductionOp::ArgMax,
        ];

        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
        let body = build_scalar_dials_body(&fx, point_def);
        let red = ReductionExpr {
            op: HirReductionOp::Min,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &shell,
        };
        let b = FunctionBuilder::new(&fx.types);
        let cand = b.discover_space_extremum_candidate(red).expect("cand");
        let deps = b
            .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
            .expect("deps");
        let safety = b.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
        let norm = b
            .normalize_space_extremum_quadratic(&cand, red, &safety, NormalizeBudget::default())
            .expect("norm");
        let mut proof_i128 =
            prove_normalized_quadratic_ranges(&cand, &descriptor, &safety, &norm, ExecutionTargetContract::HostExact)
                .expect("proof");
        proof_i128.table_cell_width = ProvenIntWidth::I128;
        proof_i128.accumulator_width = ProvenIntWidth::I128;

        for &op in &ops {
            let (direct, _) =
                run_scalar_route_jit(&fx, op, false, None, None, None, HostSpaceOptRouteMode::Direct, None);
            let (factored, creates) = run_scalar_route_jit(
                &fx,
                op,
                false,
                None,
                None,
                None,
                HostSpaceOptRouteMode::Factored,
                Some(proof_i128.clone()),
            );
            assert_eq!(creates, 1);
            assert_eq!(factored, direct, "I128->i64 factored parity failed for {op:?}");
        }
    }
}

#[test]
fn space_opt_3_2_soundness_declines_hole_overflow_and_runtime_identity_fallback() {
    use crate::lower::control::reduction::space_opt::candidate::SpaceExtremumOp;
    use crate::lower::control::reduction::space_opt::row_factors::RowWeightTerm;
    use crate::lower::control::reduction::space_opt::safety::ReuseLegality;

    // 1. GuardedByMaskOnly hole-overflow safety:
    //    `a in [0, 1, 10_000_000_000] without a == 10_000_000_000`, body `a * a` (`i64`).
    //    Speculating the hole overflows i64; safety classifies GuardedByMaskOnly, so factored
    //    lowering MUST decline cleanly and fall back to Direct (creates == 0, no trap).
    {
        let mut interner = Interner::new();
        let a_sym = interner.intern("a");
        let mut types = TypeTable::new();
        ensure_host_scratch_types(&mut types);
        let int_ty = types.primitive(Primitive::Int);
        let opt_int_ty = types.option(int_ty);
        let bool_ty = types.primitive(Primitive::Bool);
        let void_ty = types.primitive(Primitive::Void);
        let list_int_ty = types.array(int_ty);
        let d3 = types.intern_index(IndexExpr::Literal(3));

        let space_def_id = DefId(USER_DEF_ID_BASE + 201);
        let a_id = DefId(USER_DEF_ID_BASE + 202);
        let huge_hole = 10_000_000_000_i128;
        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: a_id,
                origin: None,
                name: a_sym,
                order: 0,
                ty: int_ty,
                domain: SpaceAxisDomain::Values(vec![
                    SpaceAxisValue::Int(0),
                    SpaceAxisValue::Int(1),
                    SpaceAxisValue::Int(huge_hole),
                ]),
                extent: d3,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: pred_not(pred_eq_axis(0, huge_hole)),
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));
        let opt_point_ty = types.option(point_ty);

        let mut next_id = 8000_u32;
        let mut mk_id = || {
            let id = HirId(next_id);
            next_id += 1;
            id
        };
        let point_def = DefId(USER_DEF_ID_BASE + 203);
        let binding = (point_def, Symbol(203));
        let source = HirExpression {
            id: mk_id(),
            kind: HirExpressionKind::Path(space_def_id),
            ty: Some(space_ty),
            span: Span::default(),
        };
        let p_ref = HirExpression {
            id: mk_id(),
            kind: HirExpressionKind::Path(point_def),
            ty: Some(point_ty),
            span: Span::default(),
        };
        let a_field = HirExpression {
            id: mk_id(),
            kind: HirExpressionKind::Field(Box::new(p_ref), a_sym),
            ty: Some(int_ty),
            span: Span::default(),
        };
        let sq = HirExpression {
            id: mk_id(),
            kind: HirExpressionKind::Binary(HirBinOp::Mul, Box::new(a_field.clone()), Box::new(a_field)),
            ty: Some(int_ty),
            span: Span::default(),
        };
        let body = HirBlock::simple(
            vec![HirStatement { id: mk_id(), kind: HirStatementKind::Return(Some(sq)), span: Span::default() }],
            None,
            Span::default(),
        );

        for op in [
            HirReductionOp::Min,
            HirReductionOp::Max,
            HirReductionOp::ArgMin,
            HirReductionOp::ArgMax,
        ] {
            let res_ty = if matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax) {
                opt_point_ty
            } else {
                opt_int_ty
            };
            let shell = HirExpression {
                id: mk_id(),
                kind: HirExpressionKind::Reduction {
                    op,
                    source: Box::new(source.clone()),
                    lockstep: Vec::new(),
                    coordinates: Vec::new(),
                    walk_coordinates: Vec::new(),
                    group: None,
                    filum: None,
                    binding: None,
                    filter: None,
                    body: None,
                    identity: None,
                    mutable: false,
                    prelude: Vec::new(),
                    raw_binding: None,
                },
                ty: Some(res_ty),
                span: Span::default(),
            };
            let red = ReductionExpr {
                op,
                source: &source,
                lockstep: &[],
                coordinates: &[],
                group: None,
                filum: None,
                binding: Some(&binding),
                filter: None,
                body: Some(&body),
                identity: None,
                conversion: None,
                expr: &shell,
            };

            // Verify safety classifies this as GuardedByMaskOnly (NOT SpeculatableUnconditionally).
            let probe_builder = FunctionBuilder::new(&types);
            let cand = probe_builder
                .discover_space_extremum_candidate(red)
                .expect("cand");
            let deps = probe_builder
                .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
                .expect("deps");
            let safety = probe_builder.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
            assert!(matches!(safety.legality, ReuseLegality::GuardedByMaskOnly { .. }));

            let run_mode = |mode: HostSpaceOptRouteMode| -> (Vec<i64>, usize) {
                let mut worker = FunctionBuilder::new(&types);
                let out_list_param = add_param(&mut worker, 0, None, list_int_ty);
                let entry = worker.fresh_block(Span::default());
                worker.switch_to(entry);
                let fold_res = worker
                    .lower_space_extremum_with_route_mode(
                        red,
                        HostRouteOptions {
                            mode,
                            max_scratch_bytes: 2048,
                            dynamic_row_extent_expr: None,
                            visit_counter: None,
                            preflight_override: None,
                        },
                    )
                    .expect("lowers via Direct fallback");
                assert!(worker.errors.is_empty());
                if mode == HostSpaceOptRouteMode::Factored {
                    assert!(
                        fold_res.point_loop_blocks.is_empty(),
                        "GuardedByMaskOnly must fall back to Direct"
                    );
                }

                // Unwrap Option<int> or Option<Point> (pushing [1, val])
                let opt_local = worker.next_local_id();
                let opt_mir = MirType::semantic(res_ty);
                worker.storage.locals.push(MirLocalDecl {
                    id: opt_local,
                    name: None,
                    ty: opt_mir,
                    mutable: false,
                    span: Span::default(),
                });
                worker.assign(MirPlace::local(opt_local), fold_res.operand, opt_mir, Span::default());
                let is_arg = matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax);
                let inner_mir = MirType::semantic(if is_arg { point_ty } else { int_ty });
                let unwrapped = worker.assign_temp(
                    MirValueKind::Option(MirOptionOp::Unwrap {
                        value: MirOperand::Place(MirPlace::local(opt_local)),
                        mode: MirOptionUnwrapMode::Assume,
                    }),
                    inner_mir,
                    Span::default(),
                );
                if is_arg {
                    let pt_local = worker.next_local_id();
                    worker.storage.locals.push(MirLocalDecl {
                        id: pt_local,
                        name: None,
                        ty: inner_mir,
                        mutable: false,
                        span: Span::default(),
                    });
                    worker.assign(MirPlace::local(pt_local), unwrapped, inner_mir, Span::default());
                    let mut p = MirPlace::local(pt_local);
                    p.projections.push(MirProjection::Field(a_sym));
                    append_list_i64(&mut worker, out_list_param, MirOperand::Place(p), MirType::semantic(void_ty));
                } else {
                    append_list_i64(&mut worker, out_list_param, unwrapped, MirType::semantic(void_ty));
                }
                let _ = bool_ty;
                worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
                let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(void_ty));

                let mut caller = FunctionBuilder::new(&types);
                let c_entry = caller.fresh_block(Span::default());
                caller.switch_to(c_entry);
                let out_list = caller.next_local_id();
                let list_mir = MirType::semantic(list_int_ty);
                caller.storage.locals.push(MirLocalDecl {
                    id: out_list,
                    name: None,
                    ty: list_mir,
                    mutable: true,
                    span: Span::default(),
                });
                let empty_list = caller.construct_temp(
                    MirAggregateKind::Array,
                    MirAggregateFields::Ordered(Vec::new()),
                    list_mir,
                    Span::default(),
                );
                caller.assign(MirPlace::local(out_list), empty_list, list_mir, Span::default());
                caller.append_stmt(radix_mir::MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Place(MirPlace::local(out_list))],
                    },
                    span: Span::default(),
                });
                caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
                let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(void_ty));

                let (items, _, total_creates) = compile_and_run_with_counts(
                    MirProgram { functions: vec![caller_fn, worker_fn] },
                    &types,
                    &interner,
                    vec![],
                );
                (items, total_creates)
            };

            let (direct, _) = run_mode(HostSpaceOptRouteMode::Direct);
            let (factored, creates) = run_mode(HostSpaceOptRouteMode::Factored);
            assert_eq!(creates, 0, "GuardedByMaskOnly must allocate 0 scratch tables");
            assert_eq!(factored, direct, "GuardedByMaskOnly fallback parity failed for {op:?}");
            match op {
                HirReductionOp::Min | HirReductionOp::ArgMin => assert_eq!(factored, vec![0]),
                HirReductionOp::Max | HirReductionOp::ArgMax => assert_eq!(factored, vec![1]),
                _ => {}
            }
        }
    }

    // 2. prove_row_plan_for_host and term/filter/policy declines
    {
        let fx = FoldFixture::new();
        let ids = build_row_dials_hir(&fx);
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.inf_ty);
        let binding = (ids.point_def, Symbol(50));
        let red = ReductionExpr {
            op: HirReductionOp::Min,
            source: &source,
            lockstep: &[],
            coordinates: &ids.coords,
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&ids.body),
            identity: None,
            conversion: None,
            expr: &shell,
        };
        let b = FunctionBuilder::new(&fx.types);
        let cand = b.discover_space_extremum_candidate(red).expect("cand");
        let deps = b
            .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
            .expect("deps");
        let safety = b.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
        let base_plan = b
            .extract_space_extremum_row_factors(&cand, red, &safety, NormalizeBudget::default())
            .expect("plan");

        // 2a. Validated HostExact proof (never DeviceFinite, tightened safe_m, matching cell & acc width)
        let valid_proof = prove_row_plan_for_host(&cand, &base_plan, &safety).expect("valid host proof");
        assert_eq!(valid_proof.authorized_target, ExecutionTargetContract::HostExact);
        assert_eq!(valid_proof.table_cell_width, ProvenIntWidth::I128);
        assert_eq!(valid_proof.accumulator_width, ProvenIntWidth::I128);

        // Also test finite i64 term + i64 result: HostExact proof tightens allowed_range to <= i64 bounds
        // and uses I64 cell & accumulator widths.
        let mut i64_cand = cand.clone();
        i64_cand.arithmetic_policy.term_policy =
            NumericArithmeticPolicy::ExactSignedInt { width_bits: Some(64), policy: None, ranged: false };
        i64_cand.arithmetic_policy.result_policy =
            NumericArithmeticPolicy::ExactSignedInt { width_bits: Some(64), policy: None, ranged: false };
        let i64_proof = prove_row_plan_for_host(&i64_cand, &base_plan, &safety).expect("valid i64 host proof");
        assert_eq!(i64_proof.authorized_target, ExecutionTargetContract::HostExact);
        assert_eq!(i64_proof.table_cell_width, ProvenIntWidth::I64);
        assert_eq!(i64_proof.accumulator_width, ProvenIntWidth::I64);
        let guard = i64_proof.preflight.as_ref().expect("preflight");
        assert!(
            guard
                .input_guards
                .iter()
                .all(|g| g.allowed_range.hi < 1_000_000_000)
        );

        // 2b. Non-zero scalar_constant -> None
        let mut bad_const_plan = base_plan.clone();
        bad_const_plan.constant_recipe.scalar_constant = 7;
        assert!(prove_row_plan_for_host(&cand, &bad_const_plan, &safety).is_none());

        // 2c. RowWeightTerm::Constant(0) with row_extent > 0 -> None
        let mut zero_weight_plan = base_plan.clone();
        zero_weight_plan.residuals[0].weight = Some(RowWeightTerm::Constant(0));
        assert!(prove_row_plan_for_host(&cand, &zero_weight_plan, &safety).is_none());

        // 2d. i128::MIN coefficient -> None without panicking
        let mut min_coeff_plan = base_plan.clone();
        min_coeff_plan.residuals[0].constant_atoms[0].coeff = i128::MIN;
        assert!(prove_row_plan_for_host(&cand, &min_coeff_plan, &safety).is_none());

        // 2e. Wrapping/trapping result_policy on Min -> None
        let mut wrap_cand = i64_cand.clone();
        wrap_cand.arithmetic_policy.result_policy = NumericArithmeticPolicy::ExactSignedInt {
            width_bits: Some(64),
            policy: Some(radix_types::IntPolicy::Wrapping),
            ranged: false,
        };
        assert!(prove_row_plan_for_host(&wrap_cand, &base_plan, &safety).is_none());
        let mut trap_cand = i64_cand.clone();
        trap_cand.arithmetic_policy.result_policy = NumericArithmeticPolicy::ExactSignedInt {
            width_bits: Some(64),
            policy: Some(radix_types::IntPolicy::Trapping),
            ranged: false,
        };
        assert!(prove_row_plan_for_host(&trap_cand, &base_plan, &safety).is_none());

        // 2f. Fixed-point D64 term type rejected cleanly (never misclassified as integer)
        let mut types_d64 = fx.types.clone();
        let d64_ty = types_d64.sized_numeric(Primitive::Int, NumericWidth::D64);
        assert!(!is_supported_integer_term(&types_d64, d64_ty));
        let d64_shell = fx.reduction_shell(HirReductionOp::Min, &source, d64_ty);
        let d64_expr = fx.expr(HirExpressionKind::Literal(HirLiteral::Int(1)), Some(d64_ty));
        let d64_body = HirBlock::simple(vec![fx.return_stmt(d64_expr)], None, Span::default());
        let d64_red = ReductionExpr {
            op: HirReductionOp::Min,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&d64_body),
            identity: None,
            conversion: None,
            expr: &d64_shell,
        };
        let mut d64_builder = FunctionBuilder::new(&types_d64);
        let d64_entry = d64_builder.fresh_block(Span::default());
        d64_builder.switch_to(d64_entry);
        let d64_cand =
            SpaceExtremumCandidate { op: SpaceExtremumOp::Min, term_ty: d64_ty, result_ty: d64_ty, ..cand.clone() };
        assert!(!d64_builder.can_emit_stream_fold_static(d64_red, &d64_cand, &fx.descriptor(), &valid_proof));
        assert!(d64_builder.errors.is_empty());

        // 2g. reduction.filter.is_some() declines factored execution cleanly before MIR emission
        let filter_expr = fx.expr(HirExpressionKind::Literal(HirLiteral::Bool(true)), Some(fx.bool_ty));
        let mut filter_builder = FunctionBuilder::new(&fx.types);
        let f_entry = filter_builder.fresh_block(Span::default());
        filter_builder.switch_to(f_entry);
        let point_def = DefId(100);
        let s_binding = (point_def, Symbol(100));
        let s_body = build_scalar_dials_body(&fx, point_def);
        let s_shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.opt_point_ty);
        let filter_red = ReductionExpr {
            op: HirReductionOp::ArgMin,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&s_binding),
            filter: Some(&filter_expr),
            body: Some(&s_body),
            identity: None,
            conversion: None,
            expr: &s_shell,
        };
        let filter_res = filter_builder
            .lower_space_extremum_with_route_mode(
                filter_red,
                HostRouteOptions {
                    mode: HostSpaceOptRouteMode::Factored,
                    max_scratch_bytes: 2048,
                    dynamic_row_extent_expr: None,
                    visit_counter: None,
                    preflight_override: None,
                },
            )
            .expect("filter falls back to Direct");
        assert!(
            filter_res.point_loop_blocks.is_empty(),
            "filtered reduction must fall back to Direct"
        );
        assert!(filter_builder.errors.is_empty());
        let has_tensor_create = filter_builder.blocks.iter().any(|blk| {
            blk.statements.iter().any(|st| {
                matches!(
                    &st.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorCreate)
                )
            })
        });
        assert!(!has_tensor_create, "declined filtered reduction must allocate 0 scratch tables");
    }

    // 3. Runtime preflight fallback (ready_local == false) with non-None `identity`
    {
        let fx = FoldFixture::new();
        let ids = build_row_dials_hir(&fx);
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let binding = (ids.point_def, Symbol(50));
        let fallback_pt_def = DefId(USER_DEF_ID_BASE + 99);

        let mut proof = prove_dynamic_row_sum_preflight(
            2,
            4,
            &[
                (ids.a_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] }),
                (ids.b_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] }),
                (ids.c_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 2] }),
                (ids.t_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2] }),
            ],
            None,
            ExecutionTargetContract::HostExact,
        )
        .expect("preflight proof");
        if let Some(guard) = &mut proof.preflight {
            for input in &mut guard.input_guards {
                input.allowed_range = ExactIntRange { lo: -10, hi: 10 };
            }
        }

        for op in [
            HirReductionOp::Min,
            HirReductionOp::Max,
            HirReductionOp::ArgMin,
            HirReductionOp::ArgMax,
        ] {
            let is_arg = matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax);
            let result_ty = inf_result_type_for(&fx, op, false);
            let shell = fx.reduction_shell(op, &source, result_ty);
            let identity_expr = if is_arg {
                fx.path(fallback_pt_def, fx.point_ty)
            } else {
                fx.widen_to_inf(fx.neg_int_lit(1))
            };
            let red = ReductionExpr {
                op,
                source: &source,
                lockstep: &[],
                coordinates: &ids.coords,
                group: None,
                filum: None,
                binding: Some(&binding),
                filter: None,
                body: Some(&ids.body),
                identity: Some(&identity_expr),
                conversion: None,
                expr: &shell,
            };

            let run_with_mode = |mode: HostSpaceOptRouteMode| -> (Vec<i64>, usize) {
                let mut worker = FunctionBuilder::new(&fx.types);
                let _la = add_param(&mut worker, 0, Some(ids.a_tensor), fx.tensor_2x3_ty);
                let _lb = add_param(&mut worker, 1, Some(ids.b_tensor), fx.tensor_2x3_ty);
                let _lc = add_param(&mut worker, 2, Some(ids.c_tensor), fx.tensor_2x2_ty);
                let _lt = add_param(&mut worker, 3, Some(ids.t_tensor), fx.tensor_2_ty);
                let out_list_param = add_param(&mut worker, 4, None, fx.list_int_ty);

                let entry = worker.fresh_block(Span::default());
                worker.switch_to(entry);

                let pt_local = worker.next_local_id();
                let pt_mir_ty = MirType::semantic(fx.point_ty);
                worker.storage.locals.push(MirLocalDecl {
                    id: pt_local,
                    name: None,
                    ty: pt_mir_ty,
                    mutable: false,
                    span: Span::default(),
                });
                let fields = [99_i64, 99, 99]
                    .into_iter()
                    .map(|c| MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(c))))
                    .collect();
                let pt_val = worker.construct_temp(
                    MirAggregateKind::Point,
                    MirAggregateFields::Ordered(fields),
                    pt_mir_ty,
                    Span::default(),
                );
                worker.assign(MirPlace::local(pt_local), pt_val, pt_mir_ty, Span::default());
                worker
                    .bindings
                    .insert(fallback_pt_def, LocalBinding { local: pt_local, ty: pt_mir_ty });

                let fold_res = worker
                    .lower_space_extremum_with_route_mode(
                        red,
                        HostRouteOptions {
                            mode,
                            max_scratch_bytes: 2048,
                            dynamic_row_extent_expr: None,
                            visit_counter: None,
                            preflight_override: Some(proof.clone()),
                        },
                    )
                    .expect("lowers cleanly");
                assert!(worker.errors.is_empty());
                emit_push_result_to_list(&mut worker, &fx, op, result_ty, fold_res.operand, out_list_param);
                worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
                let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

                let mut caller = FunctionBuilder::new(&fx.types);
                let c_entry = caller.fresh_block(Span::default());
                caller.switch_to(c_entry);
                let out_list = caller.next_local_id();
                let list_ty = MirType::semantic(fx.list_int_ty);
                caller.storage.locals.push(MirLocalDecl {
                    id: out_list,
                    name: None,
                    ty: list_ty,
                    mutable: true,
                    span: Span::default(),
                });
                let empty_list = caller.construct_temp(
                    MirAggregateKind::Array,
                    MirAggregateFields::Ordered(Vec::new()),
                    list_ty,
                    Span::default(),
                );
                caller.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());

                let to_ops = |vals: &[i64]| -> Vec<MirOperand> {
                    vals.iter()
                        .map(|&v| MirOperand::Constant(MirConstant::Int(v)))
                        .collect()
                };
                let la = emit_create_filled_tensor(
                    &mut caller,
                    &fx,
                    &[2, 3],
                    &to_ops(&[0, 2, 1, 0, 4, 2]),
                    fx.tensor_2x3_ty,
                );
                let lb = emit_create_filled_tensor(
                    &mut caller,
                    &fx,
                    &[2, 3],
                    &to_ops(&[0, 1, 3, 0, -1, -3]),
                    fx.tensor_2x3_ty,
                );
                let lc = emit_create_filled_tensor(&mut caller, &fx, &[2, 2], &to_ops(&[0, 2, 0, 4]), fx.tensor_2x2_ty);
                let lt = emit_create_filled_tensor(&mut caller, &fx, &[2], &to_ops(&[99, 1]), fx.tensor_2_ty);

                caller.append_stmt(radix_mir::MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![
                            MirOperand::Place(MirPlace::local(la)),
                            MirOperand::Place(MirPlace::local(lb)),
                            MirOperand::Place(MirPlace::local(lc)),
                            MirOperand::Place(MirPlace::local(lt)),
                            MirOperand::Place(MirPlace::local(out_list)),
                        ],
                    },
                    span: Span::default(),
                });
                caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
                let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

                let (items, creates, _) = compile_and_run_with_counts(
                    MirProgram { functions: vec![caller_fn, worker_fn] },
                    &fx.types,
                    &fx.interner,
                    vec![],
                );
                (items, creates)
            };

            let (direct, _) = run_with_mode(HostSpaceOptRouteMode::Direct);
            let (factored, creates) = run_with_mode(HostSpaceOptRouteMode::Factored);
            assert_eq!(creates, 0, "runtime fallback with identity for {op:?} must emit 0 TensorCreate");
            assert_eq!(factored, direct, "runtime fallback with identity parity failed for {op:?}");
        }
    }
}
