use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::host_fold::{HostRouteOptions, HostSpaceOptRouteMode};
use crate::lower::control::reduction::space_opt::host_prep::{
    HostFactorPrepRequest, HostFactorSource, ensure_host_scratch_types,
};
use crate::lower::control::reduction::space_opt::normalize::NormalizeBudget;
use crate::lower::control::reduction::space_opt::prefix_bounds::PrefixBoundDecline;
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
    HirRangeStepFact, HirReductionOp, HirStatement, HirStatementKind, HirUnOp,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId, MirCallee, MirCollectionOp, MirConstant,
    MirConversion, MirConversionFlavor, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirOptionOp,
    MirOptionUnwrapMode, MirPlace, MirProgram, MirProjection, MirStatementKind, MirTerminatorKind, MirType,
    MirValidationContext, MirValueKind, ValidatedMir, validate_program,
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
// In-process CLIF JIT runtime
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
        let idx = flat_index(t, &coords);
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

struct BoundedFixture {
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

impl BoundedFixture {
    fn new_with_a_values(a_values: Vec<i128>, predicate: SpacePredicateExpr) -> Self {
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

        let a_extent = types.intern_index(IndexExpr::Literal(a_values.len() as u64));
        let a_domain = SpaceAxisDomain::Values(a_values.into_iter().map(SpaceAxisValue::Int).collect());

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
            next_hir_id: Cell::new(5000),
        }
    }

    fn extended_dials(predicate: SpacePredicateExpr) -> Self {
        Self::new_with_a_values(vec![0, 2, 1, 9], predicate)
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
        self.expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)), Some(self.int_ty))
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

fn declare_i64_counter(builder: &mut FunctionBuilder<'_>, int_ty: TypeId) -> MirLocalId {
    let span = Span::default();
    let mir_ty = MirType::semantic(int_ty);
    let local = builder.next_local_id();
    builder
        .storage
        .locals
        .push(MirLocalDecl { id: local, name: None, ty: mir_ty, mutable: true, span });
    builder.assign(MirPlace::local(local), MirOperand::Constant(MirConstant::Int(0)), mir_ty, span);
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
    fx: &BoundedFixture,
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
    fx: &BoundedFixture,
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
) -> (Vec<i64>, usize, usize) {
    let ctx = MirValidationContext::new(types);
    validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, interner, &symbols, &Default::default())
        .unwrap_or_else(|e| panic!("CLIF JIT failed: {e:?}"));
    RT.with(|cell| cell.borrow_mut().reset(Vec::new()));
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

fn wrap_worker_and_run(fx: &BoundedFixture, worker_fn: MirFunction) -> (Vec<i64>, usize, usize) {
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

    compile_and_run_with_counts(MirProgram { functions: vec![caller_fn, worker_fn] }, &fx.types, &fx.interner)
}

fn result_type_for(fx: &BoundedFixture, op: HirReductionOp, optional: bool) -> TypeId {
    match (op, optional) {
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, true) => fx.opt_point_ty,
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, false) => fx.point_ty,
        (HirReductionOp::Min | HirReductionOp::Max, true) => fx.opt_int_ty,
        (HirReductionOp::Min | HirReductionOp::Max, false) => fx.int_ty,
        _ => panic!("unsupported op"),
    }
}

fn inf_result_type_for(fx: &BoundedFixture, op: HirReductionOp, optional: bool) -> TypeId {
    match (op, optional) {
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, true) => fx.opt_point_ty,
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, false) => fx.point_ty,
        (HirReductionOp::Min | HirReductionOp::Max, true) => fx.opt_inf_ty,
        (HirReductionOp::Min | HirReductionOp::Max, false) => fx.inf_ty,
        _ => panic!("unsupported op"),
    }
}

fn build_scalar_dials_body(fx: &BoundedFixture, point_def: DefId) -> HirBlock {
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

fn build_inconsistent_minima_body(fx: &BoundedFixture, point_def: DefId) -> HirBlock {
    // `10 + a - 2*b - 2*c + 2*b*c`:
    // row_ext_{b,c}(0)=0, row_ext_{b,c}(1)=0, row_ext_{b,c}(3)=0
    // axis_best(b) = -6 (at b=3, c=0), axis_best(c) = -4 (at c=2), so bound = a
    // whereas true min for a=0 is 4 (at b=3, c=0), a=1 is 5, a=2 is 6.
    let a = fx.point_field(point_def, fx.a_sym);
    let b = fx.point_field(point_def, fx.b_sym);
    let c = fx.point_field(point_def, fx.c_sym);

    let base = fx.bin(HirBinOp::Add, fx.int_lit(10), a);
    let two_b = fx.bin(HirBinOp::Mul, fx.int_lit(2), b.clone());
    let two_c = fx.bin(HirBinOp::Mul, fx.int_lit(2), c.clone());
    let two_bc = fx.bin(HirBinOp::Mul, fx.bin(HirBinOp::Mul, fx.int_lit(2), b), c);
    let score = fx.bin(
        HirBinOp::Add,
        fx.bin(HirBinOp::Sub, fx.bin(HirBinOp::Sub, base, two_b), two_c),
        two_bc,
    );
    HirBlock::simple(vec![fx.return_stmt(score)], None, Span::default())
}

#[allow(clippy::too_many_arguments)]
fn run_scalar_bounded_jit(
    fx: &BoundedFixture,
    op: HirReductionOp,
    optional: bool,
    body: HirBlock,
    identity_int: Option<i64>,
    identity_point: Option<[i64; 3]>,
    split_depth: usize,
    prefix_order: HostPrefixOrder,
    seed_mode: HostBoundedSeedMode,
    proof_override: Option<IntegerRangeProof>,
) -> (Vec<i64>, [i64; 4], usize, MirFunction, HostBoundedFoldResult) {
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = result_type_for(fx, op, optional);
    let shell = fx.reduction_shell(op, &source, result_ty);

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

    let descriptor = fx.descriptor();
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

    let c_pruned = declare_i64_counter(&mut worker, fx.int_ty);
    let c_retained = declare_i64_counter(&mut worker, fx.int_ty);
    let c_scored = declare_i64_counter(&mut worker, fx.int_ty);
    let c_probes = declare_i64_counter(&mut worker, fx.int_ty);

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
    let proof = proof_override.unwrap_or_else(|| {
        prove_normalized_quadratic_ranges(
            &candidate,
            &descriptor,
            &safety,
            &normalized,
            ExecutionTargetContract::HostExact,
        )
        .expect("proof")
    });
    let tables = worker
        .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
            candidate: &candidate,
            descriptor: &descriptor,
            source: HostFactorSource::Scalar(&normalized),
            proof: &proof,
            max_scratch_bytes: 4096,
            span: Span::default(),
        })
        .expect("prep");

    let bounded_res = worker
        .emit_host_bounded_fold(HostBoundedFoldRequest {
            reduction: red,
            candidate: &candidate,
            descriptor: &descriptor,
            tables: &tables,
            proof: &proof,
            safety: &safety,
            guarded_full_ranges: None,
            split_depth,
            max_scratch_bytes: 4096,
            prefix_order,
            seed_mode,
            pilot_prefixes: None,
            counters: HostBoundedCounters {
                prefixes_pruned: Some(c_pruned),
                prefixes_retained: Some(c_retained),
                scored_members: Some(c_scored),
                seed_probes: Some(c_probes),
                ..Default::default()
            },
        })
        .expect("bounded fold succeeds");
    assert!(worker.errors.is_empty(), "errors: {:?}", worker.errors);

    emit_push_result_to_list(&mut worker, fx, op, result_ty, bounded_res.operand.clone(), out_list_param);
    let void_ty = MirType::semantic(fx.void_ty);
    for counter in [c_pruned, c_retained, c_scored, c_probes] {
        append_list_i64(
            &mut worker,
            out_list_param,
            MirOperand::Place(MirPlace::local(counter)),
            void_ty,
        );
    }
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), void_ty);

    let (mut items, _worker_creates, total_creates) = wrap_worker_and_run(fx, worker_fn.clone());
    let len = items.len();
    assert!(len >= 4, "expected 4 trailing counter values");
    let counters = [items[len - 4], items[len - 3], items[len - 2], items[len - 1]];
    items.truncate(len - 4);
    (items, counters, total_creates, worker_fn, bounded_res)
}

fn run_scalar_direct_jit(
    fx: &BoundedFixture,
    op: HirReductionOp,
    optional: bool,
    body: HirBlock,
    identity_int: Option<i64>,
    identity_point: Option<[i64; 3]>,
) -> Vec<i64> {
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = result_type_for(fx, op, optional);
    let shell = fx.reduction_shell(op, &source, result_ty);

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

    let direct = worker
        .lower_space_extremum_with_route_mode(
            red,
            HostRouteOptions {
                mode: HostSpaceOptRouteMode::Direct,
                max_scratch_bytes: 4096,
                dynamic_row_extent_expr: None,
                visit_counter: None,
                preflight_override: None,
            },
        )
        .expect("direct succeeds");
    emit_push_result_to_list(&mut worker, fx, op, result_ty, direct.operand, out_list_param);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

    wrap_worker_and_run(fx, worker_fn).0
}

fn run_scalar_bounded_route_jit(
    fx: &BoundedFixture,
    op: HirReductionOp,
    optional: bool,
    body: HirBlock,
    split_depth: usize,
    max_scratch_bytes: u64,
    preflight_override: Option<IntegerRangeProof>,
) -> (Vec<i64>, [i64; 4], usize, HostBoundedRouteOutcome) {
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = result_type_for(fx, op, optional);
    let shell = fx.reduction_shell(op, &source, result_ty);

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

    let mut worker = FunctionBuilder::new(&fx.types);
    let out_list_param = add_param(&mut worker, 0, None, fx.list_int_ty);
    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);

    let c_pruned = declare_i64_counter(&mut worker, fx.int_ty);
    let c_retained = declare_i64_counter(&mut worker, fx.int_ty);
    let c_scored = declare_i64_counter(&mut worker, fx.int_ty);
    let c_probes = declare_i64_counter(&mut worker, fx.int_ty);

    let route_res = worker
        .emit_host_bounded_route(
            red,
            HostBoundedRouteOptions {
                split_depth,
                max_scratch_bytes,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
                pilot_prefixes: None,
                counters: HostBoundedCounters {
                    prefixes_pruned: Some(c_pruned),
                    prefixes_retained: Some(c_retained),
                    scored_members: Some(c_scored),
                    seed_probes: Some(c_probes),
                    ..Default::default()
                },
                dynamic_row_extent_expr: None,
                preflight_override,
            },
        )
        .expect("route lowering succeeds");
    assert!(worker.errors.is_empty(), "errors: {:?}", worker.errors);

    emit_push_result_to_list(&mut worker, fx, op, result_ty, route_res.operand.clone(), out_list_param);
    let void_ty = MirType::semantic(fx.void_ty);
    for counter in [c_pruned, c_retained, c_scored, c_probes] {
        append_list_i64(
            &mut worker,
            out_list_param,
            MirOperand::Place(MirPlace::local(counter)),
            void_ty,
        );
    }
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), void_ty);

    let (mut items, _worker_creates, total_creates) = wrap_worker_and_run(fx, worker_fn);
    let len = items.len();
    let counters = [items[len - 4], items[len - 3], items[len - 2], items[len - 1]];
    items.truncate(len - 4);
    (items, counters, total_creates, route_res.outcome)
}

// ============================================================================
// Acceptance Tests (space_opt_4_4_*)
// ============================================================================

#[test]
fn space_opt_4_4_dials_a9_prunes_six_completions_and_matches_exhaustive_24() {
    let fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(true));
    let body = build_scalar_dials_body(&fx, DefId(100));

    // 1. Min & ArgMin with FirstFeasibleInMir and InjectedPosition at (0, 3, 2) (dense pos 5)
    for op in [HirReductionOp::Min, HirReductionOp::ArgMin] {
        let direct = run_scalar_direct_jit(&fx, op, false, body.clone(), None, None);
        for seed_mode in [
            HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
            HostBoundedSeedMode::InjectedPosition { dense_position: 5 },
            HostBoundedSeedMode::None,
        ] {
            let (out, [pruned, retained, scored, probes], creates, _, _) = run_scalar_bounded_jit(
                &fx,
                op,
                false,
                body.clone(),
                None,
                None,
                1,
                HostPrefixOrder::Forward,
                seed_mode,
                None,
            );
            assert_eq!(creates, 2, "expected 2 TensorCreate (factor table + row extrema)");
            assert_eq!(pruned, 1, "a=9 prefix must be pruned for {op:?} ({seed_mode:?})");
            assert_eq!(retained, 3, "only 3 prefixes retained for {op:?} ({seed_mode:?})");
            assert_eq!(scored, 18, "all 6 completions of a=9 skipped (24 - 6 = 18)");
            let expected_probes = i64::from(seed_mode != HostBoundedSeedMode::None);
            assert_eq!(probes, expected_probes);
            assert_eq!(out, direct, "bounded vs exhaustive 24-pt mismatch for {op:?}");
            match op {
                HirReductionOp::Min => assert_eq!(out, vec![1]),
                HirReductionOp::ArgMin => assert_eq!(out, vec![0, 3, 2]),
                _ => panic!("unexpected op"),
            }
        }
    }

    // 2. Max & ArgMax on the exact same 24-point inputs
    for op in [HirReductionOp::Max, HirReductionOp::ArgMax] {
        let direct = run_scalar_direct_jit(&fx, op, false, body.clone(), None, None);
        let (out, [pruned, retained, scored, probes], creates, _, _) = run_scalar_bounded_jit(
            &fx,
            op,
            false,
            body.clone(),
            None,
            None,
            1,
            HostPrefixOrder::Forward,
            HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
            None,
        );
        assert_eq!(creates, 2);
        assert_eq!(pruned, 1, "a=1 prefix must be pruned for {op:?} (upper bound 26 < 49)");
        assert_eq!(retained, 3, "only 3 prefixes retained for {op:?}");
        assert_eq!(scored, 18, "all 6 completions of a=1 skipped (24 - 6 = 18)");
        assert_eq!(probes, 1);
        assert_eq!(out, direct, "bounded vs exhaustive 24-pt mismatch for {op:?}");
        match op {
            HirReductionOp::Max => assert_eq!(out, vec![490]),
            HirReductionOp::ArgMax => assert_eq!(out, vec![9, 0, 2]),
            _ => panic!("unexpected op"),
        }
    }
}

#[test]
fn space_opt_4_4_tied_later_seed_inverted_prefix_order_holes_and_empty() {
    // 1. Seeded from LATER tied winner (2, 3, 0) at dense pos 10 (score 1),
    //    reversed prefix order (a = 9, 1, 2, 0), and a hole at (1, 0, 0).
    {
        let hole_pred = pred_not(pred_and(pred_and(pred_eq_axis(0, 1), pred_eq_axis(1, 0)), pred_eq_axis(2, 0)));
        let fx = BoundedFixture::extended_dials(hole_pred);
        let body = build_scalar_dials_body(&fx, DefId(100));

        for op in [HirReductionOp::ArgMin, HirReductionOp::Min] {
            let direct = run_scalar_direct_jit(&fx, op, true, body.clone(), None, None);
            let (out, [pruned, retained, scored, probes], _, _, _) = run_scalar_bounded_jit(
                &fx,
                op,
                true,
                body.clone(),
                None,
                None,
                1,
                HostPrefixOrder::Reversed,
                HostBoundedSeedMode::InjectedPosition { dense_position: 10 },
                None,
            );
            assert_eq!(pruned, 1, "a=9 visited first in reverse order must prune immediately");
            assert_eq!(retained, 3);
            assert_eq!(scored, 17, "18 completions across 3 retained prefixes minus 1 hole");
            assert_eq!(probes, 1);
            assert_eq!(out, direct, "reversed-order tie-break mismatch for {op:?}");
            match op {
                HirReductionOp::ArgMin => assert_eq!(out, vec![1, 0, 3, 2]),
                HirReductionOp::Min => assert_eq!(out, vec![1, 1]),
                _ => panic!("unexpected op"),
            }
        }
    }

    // 2. Empty domains (zero-extent axis AND all-masked predicate) across all 4 ops
    for (fx, label) in [
        (
            BoundedFixture::new_with_a_values(Vec::new(), SpacePredicateExpr::bool(true)),
            "zero_extent",
        ),
        (BoundedFixture::extended_dials(pred_eq_axis(0, 99)), "all_masked"),
    ] {
        let body = build_scalar_dials_body(&fx, DefId(100));
        for op in [
            HirReductionOp::Min,
            HirReductionOp::Max,
            HirReductionOp::ArgMin,
            HirReductionOp::ArgMax,
        ] {
            // Optional result -> none (`[0]`) with 0 allocations, 0 probes, 0 scored via route
            let direct_none = run_scalar_direct_jit(&fx, op, true, body.clone(), None, None);
            let (out_none, [pruned, retained, scored, probes], creates, outcome) =
                run_scalar_bounded_route_jit(&fx, op, true, body.clone(), 1, 4096, None);
            assert_eq!(out_none, vec![0], "{label} optional {op:?} must return none");
            assert_eq!(out_none, direct_none);
            assert_eq!(creates, 0, "{label}: empty domain must allocate 0 tensors");
            assert!(matches!(outcome, HostBoundedRouteOutcome::DirectFallback(_)));
            assert_eq!([pruned, retained, scored, probes], [0, 0, 0, 0]);

            // Identity fallback via route
            let (id_int, id_pt) = if matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax) {
                (None, Some([99, 99, 99]))
            } else {
                (Some(-1), None)
            };
            let direct_id = run_scalar_direct_jit(&fx, op, false, body.clone(), id_int, id_pt);
            let (out_id, [pruned, retained, scored, probes], creates_id, _) = {
                let point_def = DefId(100);
                let binding = (point_def, Symbol(100));
                let source = fx.path(fx.space_def_id, fx.space_ty);
                let result_ty = result_type_for(&fx, op, false);
                let shell = fx.reduction_shell(op, &source, result_ty);
                let fallback_pt_def = DefId(101);
                let identity_expr = if let Some(val) = id_int {
                    Some(if val < 0 {
                        fx.neg_int_lit(val.unsigned_abs())
                    } else {
                        fx.int_lit(val as u64)
                    })
                } else if id_pt.is_some() {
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
                if let Some(coords) = id_pt {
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
                let c_pruned = declare_i64_counter(&mut worker, fx.int_ty);
                let c_retained = declare_i64_counter(&mut worker, fx.int_ty);
                let c_scored = declare_i64_counter(&mut worker, fx.int_ty);
                let c_probes = declare_i64_counter(&mut worker, fx.int_ty);
                let route_res = worker
                    .emit_host_bounded_route(
                        red,
                        HostBoundedRouteOptions {
                            split_depth: 1,
                            max_scratch_bytes: 4096,
                            prefix_order: HostPrefixOrder::Forward,
                            seed_mode: HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 8 },
                            pilot_prefixes: None,
                            counters: HostBoundedCounters {
                                prefixes_pruned: Some(c_pruned),
                                prefixes_retained: Some(c_retained),
                                scored_members: Some(c_scored),
                                seed_probes: Some(c_probes),
                                ..Default::default()
                            },
                            dynamic_row_extent_expr: None,
                            preflight_override: None,
                        },
                    )
                    .expect("route empty domain");
                emit_push_result_to_list(&mut worker, &fx, op, result_ty, route_res.operand, out_list_param);
                let void_ty = MirType::semantic(fx.void_ty);
                for counter in [c_pruned, c_retained, c_scored, c_probes] {
                    append_list_i64(
                        &mut worker,
                        out_list_param,
                        MirOperand::Place(MirPlace::local(counter)),
                        void_ty,
                    );
                }
                worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
                let worker_fn = finalize_builder(worker, MirFunctionId(1), void_ty);
                let (mut items, _, creates) = wrap_worker_and_run(&fx, worker_fn);
                let len = items.len();
                let counters = [items[len - 4], items[len - 3], items[len - 2], items[len - 1]];
                items.truncate(len - 4);
                (items, counters, creates, route_res.outcome)
            };
            assert_eq!(out_id, direct_id, "{label} identity parity failed for {op:?}");
            assert_eq!(creates_id, 0, "{label} identity must allocate 0 tensors");
            assert_eq!([pruned, retained, scored, probes], [0, 0, 0, 0]);
        }
    }

    // 3. Direct emit_host_bounded_fold empty-domain fast-path (is_constantly_false predicate)
    {
        let unmasked_fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(true));
        let masked_fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(false));
        let body = build_scalar_dials_body(&masked_fx, DefId(100));
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = masked_fx.path(masked_fx.space_def_id, masked_fx.space_ty);
        let shell = masked_fx.reduction_shell(HirReductionOp::ArgMin, &source, masked_fx.opt_point_ty);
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
        let unmasked_desc = unmasked_fx.descriptor();
        let masked_desc = masked_fx.descriptor();

        let mut worker = FunctionBuilder::new(&masked_fx.types);
        let out_list_param = add_param(&mut worker, 0, None, masked_fx.list_int_ty);
        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);
        let c_pruned = declare_i64_counter(&mut worker, masked_fx.int_ty);
        let c_retained = declare_i64_counter(&mut worker, masked_fx.int_ty);
        let c_scored = declare_i64_counter(&mut worker, masked_fx.int_ty);
        let c_probes = declare_i64_counter(&mut worker, masked_fx.int_ty);

        let (safety, norm, proof) = {
            let probe = FunctionBuilder::new(&unmasked_fx.types);
            let u_body = build_scalar_dials_body(&unmasked_fx, DefId(100));
            let u_source = unmasked_fx.path(unmasked_fx.space_def_id, unmasked_fx.space_ty);
            let u_shell = unmasked_fx.reduction_shell(HirReductionOp::ArgMin, &u_source, unmasked_fx.opt_point_ty);
            let u_red = ReductionExpr { source: &u_source, body: Some(&u_body), expr: &u_shell, ..red };
            let u_cand = probe
                .discover_space_extremum_candidate(u_red)
                .expect("cand");
            let u_deps = probe
                .analyze_space_extremum_dependencies(&u_cand, u_red, DependencyBudget::default())
                .expect("deps");
            let u_safety = probe.analyze_space_extremum_safety(&u_cand, u_red, &u_deps, &SafetyInputFacts::default());
            let u_norm = probe
                .normalize_space_extremum_quadratic(&u_cand, u_red, &u_safety, NormalizeBudget::default())
                .expect("norm");
            let u_proof = prove_normalized_quadratic_ranges(
                &u_cand,
                &unmasked_desc,
                &u_safety,
                &u_norm,
                ExecutionTargetContract::HostExact,
            )
            .expect("proof");
            (u_safety, u_norm, u_proof)
        };
        let cand = worker.discover_space_extremum_candidate(red).expect("cand");
        let tables = worker
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &cand,
                descriptor: &unmasked_desc,
                source: HostFactorSource::Scalar(&norm),
                proof: &proof,
                max_scratch_bytes: 4096,
                span: Span::default(),
            })
            .expect("prep");
        let bounded_res = worker
            .emit_host_bounded_fold(HostBoundedFoldRequest {
                reduction: red,
                candidate: &cand,
                descriptor: &masked_desc,
                tables: &tables,
                proof: &proof,
                safety: &safety,
                guarded_full_ranges: None,
                split_depth: 1,
                max_scratch_bytes: 4096,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 4 },
                pilot_prefixes: None,
                counters: HostBoundedCounters {
                    prefixes_pruned: Some(c_pruned),
                    prefixes_retained: Some(c_retained),
                    scored_members: Some(c_scored),
                    seed_probes: Some(c_probes),
                    ..Default::default()
                },
            })
            .expect("empty fast-path succeeds");
        assert_eq!(bounded_res.row_extrema_bytes, 0);
        assert!(bounded_res.row_extrema_entry_block.is_none());
        assert!(bounded_res.suffix_loop_blocks.is_empty());

        emit_push_result_to_list(
            &mut worker,
            &masked_fx,
            HirReductionOp::ArgMin,
            masked_fx.opt_point_ty,
            bounded_res.operand,
            out_list_param,
        );
        let void_ty = MirType::semantic(masked_fx.void_ty);
        for counter in [c_pruned, c_retained, c_scored, c_probes] {
            append_list_i64(
                &mut worker,
                out_list_param,
                MirOperand::Place(MirPlace::local(counter)),
                void_ty,
            );
        }
        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker_fn = finalize_builder(worker, MirFunctionId(1), void_ty);
        let (items, _, creates) = wrap_worker_and_run(&masked_fx, worker_fn);
        assert_eq!(creates, 1, "only prep table; 0 allocations in empty fast-path");
        assert_eq!(items, vec![0, 0, 0, 0, 0]);
    }
}

#[test]
fn space_opt_4_4_weak_bound_retains_all_and_mir_bypass_cfg_inspection() {
    // 1. All-equal constant score (7) retains all prefixes and keeps earliest winner (0, 0, 0)
    {
        let fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(true));
        let const_body = HirBlock::simple(vec![fx.return_stmt(fx.int_lit(7))], None, Span::default());
        for op in [
            HirReductionOp::Min,
            HirReductionOp::Max,
            HirReductionOp::ArgMin,
            HirReductionOp::ArgMax,
        ] {
            let (out, [pruned, retained, scored, probes], creates, _, res) = run_scalar_bounded_jit(
                &fx,
                op,
                false,
                const_body.clone(),
                None,
                None,
                1,
                HostPrefixOrder::Forward,
                HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
                None,
            );
            assert_eq!(creates, 1, "constant body has no free-free pairs");
            assert_eq!(res.row_extrema_bytes, 0);
            assert_eq!(pruned, 0, "equal bound must never prune for {op:?}");
            assert_eq!(retained, 4);
            assert_eq!(scored, 24);
            assert_eq!(probes, 1);
            match op {
                HirReductionOp::Min | HirReductionOp::Max => assert_eq!(out, vec![7]),
                HirReductionOp::ArgMin | HirReductionOp::ArgMax => assert_eq!(out, vec![0, 0, 0]),
                _ => panic!("unexpected op"),
            }
        }
    }

    // 2. Inconsistent-minimizers weak bound retains all prefixes and matches Direct
    {
        let fx = BoundedFixture::new_with_a_values(vec![0, 1, 2], SpacePredicateExpr::bool(true));
        let body = build_inconsistent_minima_body(&fx, DefId(100));
        for op in [HirReductionOp::Min, HirReductionOp::ArgMin] {
            let direct = run_scalar_direct_jit(&fx, op, false, body.clone(), None, None);
            let (out, [pruned, retained, scored, _], _, _, _) = run_scalar_bounded_jit(
                &fx,
                op,
                false,
                body.clone(),
                None,
                None,
                1,
                HostPrefixOrder::Forward,
                HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
                None,
            );
            assert_eq!(pruned, 0, "inconsistent minimizers must retain all 3 prefixes");
            assert_eq!(retained, 3);
            assert_eq!(scored, 18);
            assert_eq!(out, direct);
            match op {
                HirReductionOp::Min => assert_eq!(out, vec![4]),
                HirReductionOp::ArgMin => assert_eq!(out, vec![0, 3, 0]),
                _ => panic!("unexpected op"),
            }
        }
    }

    // 3. Inspect emitted MIR CFG on Extended Dials ArgMin
    {
        let fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(true));
        let body = build_scalar_dials_body(&fx, DefId(100));
        let (out, [pruned, retained, scored, _], creates, worker_fn, bounded_res) = run_scalar_bounded_jit(
            &fx,
            HirReductionOp::ArgMin,
            false,
            body,
            None,
            None,
            1,
            HostPrefixOrder::Forward,
            HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
            None,
        );
        assert_eq!(out, vec![0, 3, 2]);
        assert_eq!(pruned, 1);
        assert_eq!(retained, 3);
        assert_eq!(scored, 18);
        assert_eq!(creates, 2);
        assert_eq!(bounded_res.row_extrema_bytes, 24);
        assert!(bounded_res.row_extrema_entry_block.is_some());
        assert!(!bounded_res.row_extrema_blocks.is_empty());
        assert!(!bounded_res.seed_blocks.is_empty());
        assert!(!bounded_res.suffix_loop_blocks.is_empty());

        // Check `prune_branch_block` -> `Branch { then_block: prune_skip_block, .. }`
        let prune_branch = &worker_fn.blocks[bounded_res.prune_branch_block.0 as usize];
        let MirTerminatorKind::Branch { then_block, else_block, .. } = &prune_branch.terminator.kind else {
            panic!("prune_branch_block must terminate with Branch");
        };
        assert_eq!(*then_block, bounded_res.prune_skip_block);
        assert_ne!(*else_block, bounded_res.prune_skip_block);

        // Identify the prefix loop's `prefix_cond` block (the target of `prefix_increment`'s Goto).
        let skip_block = &worker_fn.blocks[bounded_res.prune_skip_block.0 as usize];
        let MirTerminatorKind::Goto(prefix_inc_block) = skip_block.terminator.kind else {
            panic!("prune_skip_block must Goto prefix_increment");
        };
        let MirTerminatorKind::Goto(prefix_cond_block) = worker_fn.blocks[prefix_inc_block.0 as usize]
            .terminator
            .kind
        else {
            panic!("prefix_increment must Goto prefix_cond");
        };

        // None of `suffix_loop_blocks` may be reachable from `prune_skip_block` before reaching `prefix_cond_block`.
        let suffix_set: BTreeSet<MirBlockId> = bounded_res.suffix_loop_blocks.iter().copied().collect();
        let mut seen = BTreeSet::new();
        let mut stack = vec![bounded_res.prune_skip_block];
        while let Some(cur) = stack.pop() {
            if cur == prefix_cond_block || !seen.insert(cur) {
                continue;
            }
            assert!(
                !suffix_set.contains(&cur),
                "prune_skip_block must bypass suffix_loop_blocks (reached {cur:?})"
            );
            stack.extend(radix_mir::visit::terminator_successors(
                &worker_fn.blocks[cur.0 as usize].terminator.kind,
            ));
        }

        // Verify row_extrema TensorCreate is inside `row_extrema_blocks` and outside suffix/seed loops,
        // and NO Point or Struct construction occurs inside `suffix_loop_blocks`, `row_extrema_blocks`, or `seed_blocks`.
        let row_ext_set: BTreeSet<MirBlockId> = bounded_res.row_extrema_blocks.iter().copied().collect();
        let seed_set: BTreeSet<MirBlockId> = bounded_res.seed_blocks.iter().copied().collect();
        let mut row_ext_creates = 0usize;
        let mut total_point_constructs = 0usize;

        for (idx, block) in worker_fn.blocks.iter().enumerate() {
            let bid = MirBlockId(u32::try_from(idx).expect("block id"));
            let in_suffix = suffix_set.contains(&bid);
            let in_row_ext = row_ext_set.contains(&bid);
            let in_seed = seed_set.contains(&bid);
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                    match call.intrinsic {
                        MirIntrinsic::Collection(MirCollectionOp::TensorCreate) => {
                            assert!(!in_suffix, "TensorCreate forbidden inside suffix_loop_blocks");
                            assert!(!in_seed, "TensorCreate forbidden inside seed_blocks");
                            if in_row_ext {
                                row_ext_creates += 1;
                            }
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TensorSet) => {
                            assert!(!in_suffix, "TensorSet forbidden inside suffix_loop_blocks");
                            assert!(!in_seed, "TensorSet forbidden inside seed_blocks");
                        }
                        _ => {}
                    }
                }
                if let MirStatementKind::Construct { aggregate, .. } = &stmt.kind
                    && matches!(aggregate.kind, MirAggregateKind::Point | MirAggregateKind::Struct(_))
                {
                    assert!(!in_suffix, "Point/Struct forbidden inside suffix_loop_blocks");
                    assert!(!in_row_ext, "Point/Struct forbidden inside row_extrema_blocks");
                    assert!(!in_seed, "Point/Struct forbidden inside seed_blocks");
                    if aggregate.kind == MirAggregateKind::Point {
                        total_point_constructs += 1;
                    }
                }
            }
        }
        assert_eq!(
            row_ext_creates, 1,
            "expected 1 row_extrema TensorCreate outside prefix/suffix loops"
        );
        assert_eq!(total_point_constructs, 1, "Point must be constructed once at result boundary");
    }
}

#[test]
fn space_opt_4_4_declines_masked_guard_overflow_budget_and_falls_back_cleanly() {
    // 1. Static declines without mutating builder
    {
        let fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(true));
        let body = build_scalar_dials_body(&fx, DefId(100));
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);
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
        let descriptor = fx.descriptor();

        let mut b = FunctionBuilder::new(&fx.types);
        let entry = b.fresh_block(Span::default());
        b.switch_to(entry);

        let cand = b.discover_space_extremum_candidate(red).expect("cand");
        let deps = b
            .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
            .expect("deps");
        let safety = b.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
        let norm = b
            .normalize_space_extremum_quadratic(&cand, red, &safety, NormalizeBudget::default())
            .expect("norm");
        let proof =
            prove_normalized_quadratic_ranges(&cand, &descriptor, &safety, &norm, ExecutionTargetContract::HostExact)
                .expect("proof");
        let tables = b
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &cand,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&norm),
                proof: &proof,
                max_scratch_bytes: 4096,
                span: Span::default(),
            })
            .expect("prep");

        let assert_no_mutation = |builder: &mut FunctionBuilder<'_>,
                                  req: HostBoundedFoldRequest<'_>,
                                  check: Box<dyn FnOnce(HostBoundedDecline)>| {
            let blocks_before = builder.blocks.len();
            let locals_before = builder.storage.locals.len();
            let temps_before = builder.temps.len();
            let errors_before = builder.errors.len();
            let limes_before = builder
                .context
                .tensor_edges
                .pending_limes
                .lock()
                .expect("limes")
                .len();
            let sorts_before = builder
                .context
                .tensor_edges
                .pending_sort_directions
                .lock()
                .expect("sorts")
                .len();
            let policies_before = builder
                .context
                .tensor_edges
                .pending_tensor_policies
                .lock()
                .expect("policies")
                .len();
            let err = builder
                .emit_host_bounded_fold(req)
                .expect_err("expected static decline");
            assert_eq!(builder.blocks.len(), blocks_before);
            assert_eq!(builder.storage.locals.len(), locals_before);
            assert_eq!(builder.temps.len(), temps_before);
            assert_eq!(builder.errors.len(), errors_before);
            assert_eq!(
                builder
                    .context
                    .tensor_edges
                    .pending_limes
                    .lock()
                    .expect("limes")
                    .len(),
                limes_before
            );
            assert_eq!(
                builder
                    .context
                    .tensor_edges
                    .pending_sort_directions
                    .lock()
                    .expect("sorts")
                    .len(),
                sorts_before
            );
            assert_eq!(
                builder
                    .context
                    .tensor_edges
                    .pending_tensor_policies
                    .lock()
                    .expect("policies")
                    .len(),
                policies_before
            );
            check(err);
        };

        // 1a. InvalidSplitDepth (0 and rank)
        for bad_depth in [0, descriptor.rank()] {
            assert_no_mutation(
                &mut b,
                HostBoundedFoldRequest {
                    reduction: red,
                    candidate: &cand,
                    descriptor: &descriptor,
                    tables: &tables,
                    proof: &proof,
                    safety: &safety,
                    guarded_full_ranges: None,
                    split_depth: bad_depth,
                    max_scratch_bytes: 4096,
                    prefix_order: HostPrefixOrder::Forward,
                    seed_mode: HostBoundedSeedMode::None,
                    pilot_prefixes: None,
                    counters: HostBoundedCounters::default(),
                },
                Box::new(|err| assert!(matches!(err, HostBoundedDecline::InvalidSplitDepth { .. }), "got {err:?}")),
            );
        }

        // 1b. TargetNotAuthorized (DeviceFinite)
        let mut dev_proof = proof.clone();
        dev_proof.authorized_target = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };
        assert_no_mutation(
            &mut b,
            HostBoundedFoldRequest {
                reduction: red,
                candidate: &cand,
                descriptor: &descriptor,
                tables: &tables,
                proof: &dev_proof,
                safety: &safety,
                guarded_full_ranges: None,
                split_depth: 1,
                max_scratch_bytes: 4096,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::None,
                pilot_prefixes: None,
                counters: HostBoundedCounters::default(),
            },
            Box::new(|err| assert!(matches!(err, HostBoundedDecline::TargetNotAuthorized), "got {err:?}")),
        );

        // 1c. ScratchBudgetExceeded (covers tables.layout.padded_total_bytes, not tables + 24 bytes row_extrema)
        let tight_budget = tables.layout.padded_total_bytes;
        assert_no_mutation(
            &mut b,
            HostBoundedFoldRequest {
                reduction: red,
                candidate: &cand,
                descriptor: &descriptor,
                tables: &tables,
                proof: &proof,
                safety: &safety,
                guarded_full_ranges: None,
                split_depth: 1,
                max_scratch_bytes: tight_budget,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::None,
                pilot_prefixes: None,
                counters: HostBoundedCounters::default(),
            },
            Box::new(|err| {
                assert_eq!(
                    err,
                    HostBoundedDecline::ScratchBudgetExceeded {
                        required_bytes: tight_budget + 24,
                        budget_bytes: tight_budget,
                    }
                );
            }),
        );

        // 1d. AccumulatorRangeExceeded (inconsistent-minima / huge range exceeding I64)
        let mut overflow_proof = proof.clone();
        overflow_proof.ranges.constant_range = ExactIntRange::singleton(i64::MAX as i128);
        if let Some(u0) = overflow_proof.ranges.unary_ranges.values_mut().next() {
            *u0 = ExactIntRange::singleton(i64::MAX as i128);
        }
        assert_no_mutation(
            &mut b,
            HostBoundedFoldRequest {
                reduction: red,
                candidate: &cand,
                descriptor: &descriptor,
                tables: &tables,
                proof: &overflow_proof,
                safety: &safety,
                guarded_full_ranges: None,
                split_depth: 1,
                max_scratch_bytes: 4096,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::None,
                pilot_prefixes: None,
                counters: HostBoundedCounters::default(),
            },
            Box::new(|err| {
                assert!(
                    matches!(
                        err,
                        HostBoundedDecline::PrefixBoundDeclined(PrefixBoundDecline::AccumulatorRangeExceeded { .. })
                    ),
                    "got {err:?}"
                );
            }),
        );

        // 1e. GuardedByMaskOnly (masked hole overflow)
        let mut hole_safety = safety.clone();
        hole_safety.legality = super::safety::ReuseLegality::GuardedByMaskOnly { guarded_exprs: vec![shell.id] };
        assert_no_mutation(
            &mut b,
            HostBoundedFoldRequest {
                reduction: red,
                candidate: &cand,
                descriptor: &descriptor,
                tables: &tables,
                proof: &proof,
                safety: &hole_safety,
                guarded_full_ranges: None,
                split_depth: 1,
                max_scratch_bytes: 4096,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::None,
                pilot_prefixes: None,
                counters: HostBoundedCounters::default(),
            },
            Box::new(|err| {
                assert_eq!(
                    err,
                    HostBoundedDecline::PrefixBoundDeclined(PrefixBoundDecline::MaskedReadRequiresGuard)
                );
            }),
        );

        // 1f. Mid-emission rollback: passes static validation, fails during emission -> zero leaked state
        // (i) Unbound pure identity fails inside `lower_expr_value` before loop
        let bad_id_expr = fx.path(DefId(USER_DEF_ID_BASE + 9999), fx.point_ty);
        let mut bad_id_red = red;
        bad_id_red.identity = Some(&bad_id_expr);
        assert_no_mutation(
            &mut b,
            HostBoundedFoldRequest {
                reduction: bad_id_red,
                candidate: &cand,
                descriptor: &descriptor,
                tables: &tables,
                proof: &proof,
                safety: &safety,
                guarded_full_ranges: None,
                split_depth: 1,
                max_scratch_bytes: 4096,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::None,
                pilot_prefixes: None,
                counters: HostBoundedCounters::default(),
            },
            Box::new(|err| {
                assert!(matches!(err, HostBoundedDecline::FoldDeclined(_)), "got {err:?}");
            }),
        );

        // (ii) Out-of-range space predicate `Axis(99)` passes static validation and fails mid-suffix-loop
        // inside `emit_loop_membership_guard` AFTER row_extrema/seed/prefix blocks were staged.
        let bad_pred_fx = BoundedFixture::extended_dials(pred_eq_axis(99, 0));
        let bad_pred_desc = bad_pred_fx.descriptor();
        let bad_pred_source = bad_pred_fx.path(bad_pred_fx.space_def_id, bad_pred_fx.space_ty);
        let bad_pred_shell =
            bad_pred_fx.reduction_shell(HirReductionOp::ArgMin, &bad_pred_source, bad_pred_fx.opt_point_ty);
        let bad_pred_body = build_scalar_dials_body(&bad_pred_fx, point_def);
        let bad_pred_red =
            ReductionExpr { source: &bad_pred_source, body: Some(&bad_pred_body), expr: &bad_pred_shell, ..red };
        assert_no_mutation(
            &mut b,
            HostBoundedFoldRequest {
                reduction: bad_pred_red,
                candidate: &cand,
                descriptor: &bad_pred_desc,
                tables: &tables,
                proof: &proof,
                safety: &safety,
                guarded_full_ranges: None,
                split_depth: 1,
                max_scratch_bytes: 4096,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
                pilot_prefixes: None,
                counters: HostBoundedCounters::default(),
            },
            Box::new(|err| {
                assert!(matches!(err, HostBoundedDecline::FoldDeclined(_)), "got {err:?}");
            }),
        );

        // (iii) Route-level mid-emission rollback: `emit_host_bounded_route` with `bad_pred_red` fails
        // inside `Bounded` (and `FactoredFallback` / `DirectFallback`), leaving `b` completely untouched.
        {
            let blocks_before = b.blocks.len();
            let locals_before = b.storage.locals.len();
            let temps_before = b.temps.len();
            let errors_before = b.errors.len();
            let limes_before = b
                .context
                .tensor_edges
                .pending_limes
                .lock()
                .expect("limes")
                .len();
            let sorts_before = b
                .context
                .tensor_edges
                .pending_sort_directions
                .lock()
                .expect("sorts")
                .len();
            let policies_before = b
                .context
                .tensor_edges
                .pending_tensor_policies
                .lock()
                .expect("policies")
                .len();

            let mut route_builder = FunctionBuilder::new(&bad_pred_fx.types);
            let r_entry = route_builder.fresh_block(Span::default());
            route_builder.switch_to(r_entry);
            let rb_blocks = route_builder.blocks.len();
            let rb_locals = route_builder.storage.locals.len();
            let rb_temps = route_builder.temps.len();
            let rb_errors = route_builder.errors.len();
            assert!(
                route_builder
                    .emit_host_bounded_route(
                        bad_pred_red,
                        HostBoundedRouteOptions {
                            split_depth: 1,
                            max_scratch_bytes: 4096,
                            prefix_order: HostPrefixOrder::Forward,
                            seed_mode: HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
                            pilot_prefixes: None,
                            counters: HostBoundedCounters::default(),
                            dynamic_row_extent_expr: None,
                            preflight_override: Some(proof.clone()),
                        },
                    )
                    .is_none()
            );
            assert_eq!(route_builder.blocks.len(), rb_blocks);
            assert_eq!(route_builder.storage.locals.len(), rb_locals);
            assert_eq!(route_builder.temps.len(), rb_temps);
            assert_eq!(route_builder.errors.len(), rb_errors);

            assert_eq!(b.blocks.len(), blocks_before);
            assert_eq!(b.storage.locals.len(), locals_before);
            assert_eq!(b.temps.len(), temps_before);
            assert_eq!(b.errors.len(), errors_before);
            assert_eq!(
                b.context
                    .tensor_edges
                    .pending_limes
                    .lock()
                    .expect("limes")
                    .len(),
                limes_before
            );
            assert_eq!(
                b.context
                    .tensor_edges
                    .pending_sort_directions
                    .lock()
                    .expect("sorts")
                    .len(),
                sorts_before
            );
            assert_eq!(
                b.context
                    .tensor_edges
                    .pending_tensor_policies
                    .lock()
                    .expect("policies")
                    .len(),
                policies_before
            );
        }
    }

    // 2. Route-level fallbacks & I128 widened accumulator parity via CLIF JIT
    {
        let fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(true));
        let body = build_scalar_dials_body(&fx, DefId(100));
        let descriptor = fx.descriptor();
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);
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
        let b = FunctionBuilder::new(&fx.types);
        let cand = b.discover_space_extremum_candidate(red).expect("cand");
        let deps = b
            .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
            .expect("deps");
        let safety = b.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
        let norm = b
            .normalize_space_extremum_quadratic(&cand, red, &safety, NormalizeBudget::default())
            .expect("norm");
        let base_proof =
            prove_normalized_quadratic_ranges(&cand, &descriptor, &safety, &norm, ExecutionTargetContract::HostExact)
                .expect("proof");
        let layout = super::layout::FactorTableLayout::plan(&super::layout::FactorLayoutRequest {
            extents: descriptor.extents().to_vec(),
            present_unary_axes: norm.present_unary_axes(),
            present_pairs: norm.present_pairs(),
            config: super::layout::FactorLayoutConfig::host_i64(4096),
        })
        .expect("layout");

        let direct_argmin = run_scalar_direct_jit(&fx, HirReductionOp::ArgMin, false, body.clone(), None, None);

        // 2a. DeviceFinite proof declines prep -> DirectFallback (0 allocations)
        let mut dev_proof = base_proof.clone();
        dev_proof.authorized_target = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };
        let (out_dev, _, creates_dev, outcome_dev) =
            run_scalar_bounded_route_jit(&fx, HirReductionOp::ArgMin, false, body.clone(), 1, 4096, Some(dev_proof));
        assert_eq!(creates_dev, 0);
        assert!(matches!(outcome_dev, HostBoundedRouteOutcome::DirectFallback(_)));
        assert_eq!(out_dev, direct_argmin);

        // 2b. Tight scratch budget (covers tables, not tables + row_extrema) -> FactoredFallback (1 allocation)
        let (out_tight, [_, _, scored_tight, _], creates_tight, outcome_tight) = run_scalar_bounded_route_jit(
            &fx,
            HirReductionOp::ArgMin,
            false,
            body.clone(),
            1,
            layout.padded_total_bytes,
            None,
        );
        assert_eq!(creates_tight, 1);
        assert!(matches!(outcome_tight, HostBoundedRouteOutcome::FactoredFallback(_)));
        assert_eq!(scored_tight, 24);
        assert_eq!(out_tight, direct_argmin);

        // 2c. I128 widened accumulator (both I128 cells and I64->I128 widening) across all 4 ops
        let mut proof_i128 = base_proof.clone();
        proof_i128.table_cell_width = ProvenIntWidth::I128;
        proof_i128.accumulator_width = ProvenIntWidth::I128;

        let mut proof_mixed = base_proof;
        proof_mixed.table_cell_width = ProvenIntWidth::I64;
        proof_mixed.accumulator_width = ProvenIntWidth::I128;

        for (proof_w, label) in [(proof_i128, "I128/I128"), (proof_mixed, "I64/I128")] {
            for op in [
                HirReductionOp::Min,
                HirReductionOp::Max,
                HirReductionOp::ArgMin,
                HirReductionOp::ArgMax,
            ] {
                let direct = run_scalar_direct_jit(&fx, op, false, body.clone(), None, None);
                let (out, [pruned, retained, scored, _], creates, outcome) =
                    run_scalar_bounded_route_jit(&fx, op, false, body.clone(), 1, 8192, Some(proof_w.clone()));
                assert!(matches!(outcome, HostBoundedRouteOutcome::Bounded(_)), "{label} {op:?}");
                assert_eq!(creates, 2, "{label} {op:?} allocates tables + row_extrema");
                assert_eq!(out, direct, "{label} {op:?} parity failed");
                if matches!(op, HirReductionOp::Min | HirReductionOp::ArgMin) {
                    assert_eq!(pruned, 1, "{label} {op:?} must prune a=9");
                    assert_eq!(retained, 3);
                    assert_eq!(scored, 18);
                }
            }
        }
    }

    // 3. GuardedByMaskOnly route fallback via CLIF JIT (0 allocations, matches Direct)
    {
        let huge_hole = 10_000_000_000_i128;
        let pred = pred_not(pred_eq_axis(0, huge_hole));
        let fx = BoundedFixture::new_with_a_values(vec![0, 1, huge_hole], pred);
        let a_ref = fx.point_field(DefId(100), fx.a_sym);
        let sq = fx.bin(HirBinOp::Mul, a_ref.clone(), a_ref);
        let body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());

        for op in [
            HirReductionOp::Min,
            HirReductionOp::Max,
            HirReductionOp::ArgMin,
            HirReductionOp::ArgMax,
        ] {
            let direct = run_scalar_direct_jit(&fx, op, true, body.clone(), None, None);
            let (out, _, creates, outcome) = run_scalar_bounded_route_jit(&fx, op, true, body.clone(), 1, 4096, None);
            assert_eq!(creates, 0, "GuardedByMaskOnly must emit 0 TensorCreate");
            assert!(matches!(outcome, HostBoundedRouteOutcome::DirectFallback(_)));
            assert_eq!(out, direct);
        }
    }

    // 4. Dynamic row-sum preflight proof route fallback (passing & failing preflight) via CLIF JIT
    {
        let fx = BoundedFixture::extended_dials(SpacePredicateExpr::bool(true));
        let a_tensor = DefId(USER_DEF_ID_BASE + 20);
        let b_tensor = DefId(USER_DEF_ID_BASE + 21);
        let c_tensor = DefId(USER_DEF_ID_BASE + 22);
        let t_tensor = DefId(USER_DEF_ID_BASE + 23);
        let row_var = DefId(USER_DEF_ID_BASE + 25);
        let point_def = DefId(USER_DEF_ID_BASE + 26);
        let a_pos = DefId(USER_DEF_ID_BASE + 27);
        let b_pos = DefId(USER_DEF_ID_BASE + 28);
        let c_pos = DefId(USER_DEF_ID_BASE + 29);

        let mut types = fx.types.clone();
        let d4 = types.intern_index(IndexExpr::Literal(4));
        let d2 = types.intern_index(IndexExpr::Literal(2));
        let shape_2x4 = types.intern_index(IndexExpr::Tuple(vec![d2, d4]));
        let tensor_2x4_ty = types.tensor_with_shape(fx.int_ty, shape_2x4);

        let a_ref = fx.widen_to_inf(fx.index_2d(
            fx.path(a_tensor, tensor_2x4_ty),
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
        let t_ref =
            fx.widen_to_inf(fx.index_1d(fx.path(t_tensor, fx.tensor_2_ty), fx.path(row_var, fx.int_ty), fx.int_ty));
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
        let sum_expr = fx.sum_reduction(fx.range_excl(fx.int_lit(0), fx.int_lit(2)), row_var, Symbol(40), sum_body);
        let body = HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default());

        let mut proof = prove_dynamic_row_sum_preflight(
            2,
            4,
            &[
                (a_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 4] }),
                (b_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] }),
                (c_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 2] }),
                (t_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2] }),
            ],
            None,
            ExecutionTargetContract::HostExact,
        )
        .expect("preflight proof");
        if let Some(guard) = &mut proof.preflight {
            for input in &mut guard.input_guards {
                input.allowed_range = ExactIntRange { lo: -20, hi: 20 };
            }
        }

        let source = fx.path(fx.space_def_id, fx.space_ty);
        let result_ty = inf_result_type_for(&fx, HirReductionOp::ArgMin, false);
        let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, result_ty);
        let binding = (point_def, Symbol(50));
        let coords = [(a_pos, Symbol(51)), (b_pos, Symbol(52)), (c_pos, Symbol(53))];
        let red = ReductionExpr {
            op: HirReductionOp::ArgMin,
            source: &source,
            lockstep: &[],
            coordinates: &coords,
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &shell,
        };

        for (t_vals, expected_creates) in [([4_i64, 1], 1usize), ([99_i64, 1], 0usize)] {
            let mut worker = FunctionBuilder::new(&types);
            let _la = add_param(&mut worker, 0, Some(a_tensor), tensor_2x4_ty);
            let _lb = add_param(&mut worker, 1, Some(b_tensor), fx.tensor_2x3_ty);
            let _lc = add_param(&mut worker, 2, Some(c_tensor), fx.tensor_2x2_ty);
            let _lt = add_param(&mut worker, 3, Some(t_tensor), fx.tensor_2_ty);
            let out_list_param = add_param(&mut worker, 4, None, fx.list_int_ty);

            let entry = worker.fresh_block(Span::default());
            worker.switch_to(entry);
            let route_res = worker
                .emit_host_bounded_route(
                    red,
                    HostBoundedRouteOptions {
                        split_depth: 1,
                        max_scratch_bytes: 4096,
                        prefix_order: HostPrefixOrder::Forward,
                        seed_mode: HostBoundedSeedMode::FirstFeasibleInMir { max_probes: 1 },
                        pilot_prefixes: None,
                        counters: HostBoundedCounters::default(),
                        dynamic_row_extent_expr: None,
                        preflight_override: Some(proof.clone()),
                    },
                )
                .expect("route succeeds via FactoredFallback");
            assert!(matches!(route_res.outcome, HostBoundedRouteOutcome::FactoredFallback(_)));
            emit_push_result_to_list(
                &mut worker,
                &fx,
                HirReductionOp::ArgMin,
                result_ty,
                route_res.operand,
                out_list_param,
            );
            worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
            let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

            let mut caller = FunctionBuilder::new(&types);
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
                &[2, 4],
                &to_ops(&[0, 2, 1, 9, 0, 4, 2, 18]),
                tensor_2x4_ty,
            );
            let lb =
                emit_create_filled_tensor(&mut caller, &fx, &[2, 3], &to_ops(&[0, 1, 3, 0, -1, -3]), fx.tensor_2x3_ty);
            let lc = emit_create_filled_tensor(&mut caller, &fx, &[2, 2], &to_ops(&[0, 2, 0, 4]), fx.tensor_2x2_ty);
            let lt = emit_create_filled_tensor(&mut caller, &fx, &[2], &to_ops(&t_vals), fx.tensor_2_ty);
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

            let (items, creates, _) =
                compile_and_run_with_counts(MirProgram { functions: vec![caller_fn, worker_fn] }, &types, &fx.interner);
            assert_eq!(creates, expected_creates);
            if t_vals == [4, 1] {
                assert_eq!(items, vec![0, 3, 2]);
            }
        }
    }
}
