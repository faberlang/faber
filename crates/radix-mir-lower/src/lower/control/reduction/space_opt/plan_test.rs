use super::*;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::candidate::SpaceExtremumDecline;
use crate::lower::control::reduction::space_opt::host_prep::ensure_host_scratch_types;
use crate::lower::control::reduction::space_opt::range_proof::ProvenIntWidth;
use crate::lower::{FunctionBuilder, KernelLowering, LocalBinding, MirLocalDecl, MirParam, MirParamMode};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirId, HirLiteral, HirRangeKind, HirRangeStepFact, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregateFields, MirAggregateKind, MirCallee, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor,
    MirDeviceRole, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirOptionOp, MirOptionUnwrapMode,
    MirPlace, MirProgram, MirProjection, MirStatementKind, MirTerminatorKind, MirType, MirValidationContext,
    MirValueKind, ValidatedMir, validate_program,
};
use radix_mir_clif::abi;
use radix_types::{
    IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateUnOp, SpaceRef, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ffi::c_void;

// ============================================================================
// In-process CLIF JIT runtime with tensor-create & tensor-get tracking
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
    worker_tensor_get_count: usize,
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
            worker_tensor_get_count: 0,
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
        let mut st = cell.borrow_mut();
        if st.worker_frame_depth.is_some() {
            st.worker_tensor_get_count += 1;
        }
        let t = st.tensors.get(&handle).expect("live tensor handle");
        let idx = flat_index(t, &coords);
        t.data[idx]
    })
}

unsafe extern "C" fn rt_tensor_get_coords(_: *const c_void, handle: i64, ptr: *const i64, count: i64) -> i64 {
    let len = usize::try_from(count).unwrap_or(0);
    let coords = unsafe { std::slice::from_raw_parts(ptr, len) };
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.worker_frame_depth.is_some() {
            st.worker_tensor_get_count += 1;
        }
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

struct PlanFixture {
    interner: Interner,
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    opt_point_ty: TypeId,
    int_ty: TypeId,
    i16_ty: TypeId,
    opt_int_ty: TypeId,
    inf_ty: TypeId,
    string_ty: TypeId,
    opt_string_ty: TypeId,
    bool_ty: TypeId,
    void_ty: TypeId,
    list_int_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl PlanFixture {
    fn new_dials() -> Self {
        Self::new_with_axes(vec![vec![0, 2, 1], vec![0, 1, 3], vec![0, 2]], SpacePredicateExpr::bool(true))
    }

    fn new_6x5x4() -> Self {
        Self::new_with_axes(
            vec![(0..6).collect(), (0..5).collect(), (0..4).collect()],
            SpacePredicateExpr::bool(true),
        )
    }

    fn new_with_axes(axis_values: Vec<Vec<i128>>, predicate: SpacePredicateExpr) -> Self {
        let mut interner = Interner::new();
        let a_sym = interner.intern("a");
        let b_sym = interner.intern("b");
        let c_sym = interner.intern("c");

        let mut types = TypeTable::new();
        ensure_host_scratch_types(&mut types);
        let int_ty = types.primitive(Primitive::Int);
        let i16_ty = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(16));
        let opt_int_ty = types.option(int_ty);
        let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let string_ty = types.primitive(Primitive::String);
        let opt_string_ty = types.option(string_ty);
        let bool_ty = types.primitive(Primitive::Bool);
        let void_ty = types.primitive(Primitive::Void);
        let list_int_ty = types.array(int_ty);

        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let axis_syms = [a_sym, b_sym, c_sym];
        let mut axes = Vec::with_capacity(axis_values.len());
        for (idx, vals) in axis_values.into_iter().enumerate() {
            let ext_id = types.intern_index(IndexExpr::Literal(u64::try_from(vals.len()).expect("axis len")));
            let domain = SpaceAxisDomain::Values(vals.into_iter().map(SpaceAxisValue::Int).collect());
            axes.push(SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + 2 + u32::try_from(idx).expect("axis idx")),
                origin: None,
                name: axis_syms[idx],
                order: u32::try_from(idx).expect("axis order"),
                ty: int_ty,
                domain,
                extent: ext_id,
                requires_runtime_uniqueness_check: false,
            });
        }

        let spec = SpaceDomainSpec { space_def_id, type_param_names: Vec::new(), axes, methods: Vec::new(), predicate };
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
            i16_ty,
            opt_int_ty,
            inf_ty,
            string_ty,
            opt_string_ty,
            bool_ty,
            void_ty,
            list_int_ty,
            a_sym,
            b_sym,
            c_sym,
            next_hir_id: Cell::new(4000),
        }
    }

    fn tensor_ty_1d(&mut self, elem: TypeId, d0: i64) -> TypeId {
        let i0 = self
            .types
            .intern_index(IndexExpr::Literal(u64::try_from(d0).expect("d0")));
        let shape = self.types.intern_index(IndexExpr::Tuple(vec![i0]));
        self.types.tensor_with_shape(elem, shape)
    }

    fn tensor_ty_2d(&mut self, elem: TypeId, d0: i64, d1: i64) -> TypeId {
        let i0 = self
            .types
            .intern_index(IndexExpr::Literal(u64::try_from(d0).expect("d0")));
        let i1 = self
            .types
            .intern_index(IndexExpr::Literal(u64::try_from(d1).expect("d1")));
        let shape = self.types.intern_index(IndexExpr::Tuple(vec![i0, i1]));
        self.types.tensor_with_shape(elem, shape)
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

    fn convert_to(&self, source: HirExpression, dst_ty: TypeId) -> HirExpression {
        self.expr(
            HirExpressionKind::Conversion {
                source: Box::new(source),
                target: HirConversionTarget::Type(dst_ty),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            },
            Some(dst_ty),
        )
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

fn emit_read_stdin_i64(builder: &mut FunctionBuilder<'_>, fx: &PlanFixture) -> MirOperand {
    let span = Span::default();
    let str_ty = MirType::semantic(fx.string_ty);
    let int_ty = MirType::semantic(fx.int_ty);
    let opt_str =
        builder.runtime_call_value(MirIntrinsic::ReadAll, Vec::new(), MirType::semantic(fx.opt_string_ty), span);
    let raw = builder.assign_temp(
        MirValueKind::Option(MirOptionOp::Unwrap { value: opt_str, mode: MirOptionUnwrapMode::Assume }),
        str_ty,
        span,
    );
    builder.runtime_call_value(
        MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: str_ty,
            target_ty: int_ty,
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        }),
        vec![raw],
        int_ty,
        span,
    )
}

fn emit_create_filled_tensor(
    builder: &mut FunctionBuilder<'_>,
    fx: &PlanFixture,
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
    fx: &PlanFixture,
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

    if !is_optional {
        if is_arg {
            push_point(builder, result_op);
        } else {
            append_list_i64(builder, out_list, result_op, void_ty);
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
) -> (Vec<i64>, usize, usize, usize) {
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
        assert_eq!(st.frame_enter_count, st.frame_leave_count);
        assert_eq!(st.tensors.len(), 0);
        (
            st.lists[0].items_i64(),
            st.worker_tensor_create_count,
            st.total_tensor_create_count,
            st.worker_tensor_get_count,
        )
    })
}

fn count_mir_collection_ops(func: &MirFunction) -> (usize, usize) {
    let mut creates = 0usize;
    let mut sets = 0usize;
    for block in &func.blocks {
        for stmt in &block.statements {
            if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                match call.intrinsic {
                    MirIntrinsic::Collection(MirCollectionOp::TensorCreate) => creates += 1,
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet) => sets += 1,
                    _ => {}
                }
            }
        }
    }
    (creates, sets)
}

fn result_type_for(fx: &PlanFixture, op: HirReductionOp, optional: bool) -> TypeId {
    match (op, optional) {
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, true) => fx.opt_point_ty,
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, false) => fx.point_ty,
        (HirReductionOp::Min | HirReductionOp::Max, true) => fx.opt_int_ty,
        (HirReductionOp::Min | HirReductionOp::Max, false) => fx.int_ty,
        _ => panic!("unsupported op"),
    }
}

fn build_scalar_dials_body(fx: &PlanFixture, point_def: DefId) -> HirBlock {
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

struct RowFixtureHir {
    a_tensor: DefId,
    b_tensor: DefId,
    c_tensor: DefId,
    t_tensor: DefId,
    a_ty: TypeId,
    b_ty: TypeId,
    c_ty: TypeId,
    t_ty: TypeId,
    point_def: DefId,
    coords: [(DefId, Symbol); 3],
    body: HirBlock,
}

#[allow(clippy::too_many_arguments)]
fn build_row_hir(
    fx: &mut PlanFixture,
    extents: [i64; 3],
    tensor_rows: i64,
    elem_ty: TypeId,
    use_inf: bool,
    end_expr: HirExpression,
) -> RowFixtureHir {
    let a_ty = fx.tensor_ty_2d(elem_ty, tensor_rows, extents[0]);
    let b_ty = fx.tensor_ty_2d(elem_ty, tensor_rows, extents[1]);
    let c_ty = fx.tensor_ty_2d(elem_ty, tensor_rows, extents[2]);
    let t_ty = fx.tensor_ty_1d(elem_ty, tensor_rows);

    let a_tensor = DefId(USER_DEF_ID_BASE + 20);
    let b_tensor = DefId(USER_DEF_ID_BASE + 21);
    let c_tensor = DefId(USER_DEF_ID_BASE + 22);
    let t_tensor = DefId(USER_DEF_ID_BASE + 23);
    let row_var = DefId(USER_DEF_ID_BASE + 25);
    let point_def = DefId(USER_DEF_ID_BASE + 26);
    let a_pos = DefId(USER_DEF_ID_BASE + 27);
    let b_pos = DefId(USER_DEF_ID_BASE + 28);
    let c_pos = DefId(USER_DEF_ID_BASE + 29);

    let lift = |raw: HirExpression| -> HirExpression {
        let wide = if elem_ty == fx.int_ty {
            raw
        } else {
            fx.convert_to(raw, fx.int_ty)
        };
        if use_inf { fx.widen_to_inf(wide) } else { wide }
    };

    let arith_ty = if use_inf { fx.inf_ty } else { fx.int_ty };
    let a_ref = lift(fx.index_2d(
        fx.path(a_tensor, a_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(a_pos, fx.int_ty),
        elem_ty,
    ));
    let b_ref = lift(fx.index_2d(
        fx.path(b_tensor, b_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(b_pos, fx.int_ty),
        elem_ty,
    ));
    let c_ref = lift(fx.index_2d(
        fx.path(c_tensor, c_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(c_pos, fx.int_ty),
        elem_ty,
    ));
    let t_ref = lift(fx.index_1d(fx.path(t_tensor, t_ty), fx.path(row_var, fx.int_ty), elem_ty));
    let res = fx.bin_ty(
        HirBinOp::Sub,
        fx.bin_ty(HirBinOp::Add, fx.bin_ty(HirBinOp::Add, a_ref, b_ref, arith_ty), c_ref, arith_ty),
        t_ref,
        arith_ty,
    );
    let sq = fx.bin_ty(HirBinOp::Mul, res.clone(), res, arith_ty);
    let sum_body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());
    let range = fx.range_excl(fx.int_lit(0), end_expr);
    let sum_expr = fx.sum_reduction(range, row_var, Symbol(40), sum_body);
    let body = HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default());

    RowFixtureHir {
        a_tensor,
        b_tensor,
        c_tensor,
        t_tensor,
        a_ty,
        b_ty,
        c_ty,
        t_ty,
        point_def,
        coords: [(a_pos, Symbol(51)), (b_pos, Symbol(52)), (c_pos, Symbol(53))],
        body,
    }
}

fn brute_force_row_oracle(
    op: HirReductionOp,
    extents: [usize; 3],
    axis_vals: [&[i64]; 3],
    rows: usize,
    a: &[i64],
    b: &[i64],
    c: &[i64],
    t: &[i64],
) -> Vec<i64> {
    let mut best_score: Option<i128> = None;
    let mut best_coords = [0_i64; 3];
    for i in 0..extents[0] {
        for j in 0..extents[1] {
            for k in 0..extents[2] {
                let mut total = 0_i128;
                for r in 0..rows {
                    let av = i128::from(a[r * extents[0] + i]);
                    let bv = i128::from(b[r * extents[1] + j]);
                    let cv = i128::from(c[r * extents[2] + k]);
                    let tv = i128::from(t[r]);
                    let diff = av + bv + cv - tv;
                    total += diff * diff;
                }
                let better = match (op, best_score) {
                    (_, None) => true,
                    (HirReductionOp::Min | HirReductionOp::ArgMin, Some(cur)) => total < cur,
                    (HirReductionOp::Max | HirReductionOp::ArgMax, Some(cur)) => total > cur,
                    _ => false,
                };
                if better {
                    best_score = Some(total);
                    best_coords = [axis_vals[0][i], axis_vals[1][j], axis_vals[2][k]];
                }
            }
        }
    }
    match op {
        HirReductionOp::Min | HirReductionOp::Max => vec![i64::try_from(best_score.expect("nonempty")).expect("i64")],
        HirReductionOp::ArgMin | HirReductionOp::ArgMax => best_coords.to_vec(),
        _ => panic!("unsupported op"),
    }
}

fn gen_6x5x4_data(rows: usize) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>) {
    let mut a = Vec::with_capacity(rows * 6);
    let mut b = Vec::with_capacity(rows * 5);
    let mut c = Vec::with_capacity(rows * 4);
    let mut t = Vec::with_capacity(rows);
    for r in 0..rows {
        let rs = r as i64;
        for i in 0..6 {
            a.push(((rs * 3 + i as i64 * 5) % 19) - 9);
        }
        for j in 0..5 {
            b.push(((rs * 7 + j as i64 * 4) % 17) - 8);
        }
        for k in 0..4 {
            c.push(((rs * 11 + k as i64 * 3) % 15) - 7);
        }
        t.push(((rs * 5 + 3) % 13) - 6);
    }
    (a, b, c, t)
}

#[allow(clippy::too_many_arguments)]
fn run_static_6x5x4_jit(
    op: HirReductionOp,
    max_scratch_bytes: u64,
    rows: usize,
) -> (Vec<i64>, usize, MirFunction, HostSpaceOptDecisionRecord) {
    let mut fx = PlanFixture::new_6x5x4();
    let end_expr = fx.int_lit(rows as u64);
    let elem_ty = fx.i16_ty;
    let ids = build_row_hir(&mut fx, [6, 5, 4], rows as i64, elem_ty, false, end_expr);
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = result_type_for(&fx, op, false);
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
    worker.space_opt_plan_config = HostPlanConfig { max_scratch_bytes, ..Default::default() };
    let _la = add_param(&mut worker, 0, Some(ids.a_tensor), ids.a_ty);
    let _lb = add_param(&mut worker, 1, Some(ids.b_tensor), ids.b_ty);
    let _lc = add_param(&mut worker, 2, Some(ids.c_tensor), ids.c_ty);
    let _lt = add_param(&mut worker, 3, Some(ids.t_tensor), ids.t_ty);
    let out_list_param = add_param(&mut worker, 4, None, fx.list_int_ty);

    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);
    let operand = worker
        .lower_reduction_expr(red)
        .expect("reduction lowering succeeds");
    assert!(worker.errors.is_empty(), "errors: {:?}", worker.errors);
    assert_eq!(worker.space_opt_decisions.len(), 1);
    let decision = worker.space_opt_decisions[0].clone();

    emit_push_result_to_list(&mut worker, &fx, op, result_ty, operand, out_list_param);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

    let (a_vals, b_vals, c_vals, t_vals) = gen_6x5x4_data(rows);
    let to_ops = |vals: &[i64]| -> Vec<MirOperand> {
        vals.iter()
            .map(|&v| MirOperand::Constant(MirConstant::Int(v)))
            .collect()
    };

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

    let la = emit_create_filled_tensor(&mut caller, &fx, &[rows as i64, 6], &to_ops(&a_vals), ids.a_ty);
    let lb = emit_create_filled_tensor(&mut caller, &fx, &[rows as i64, 5], &to_ops(&b_vals), ids.b_ty);
    let lc = emit_create_filled_tensor(&mut caller, &fx, &[rows as i64, 4], &to_ops(&c_vals), ids.c_ty);
    let lt = emit_create_filled_tensor(&mut caller, &fx, &[rows as i64], &to_ops(&t_vals), ids.t_ty);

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

    let (items, worker_creates, _, _) = compile_and_run_with_counts(
        MirProgram { functions: vec![caller_fn, worker_fn.clone()] },
        &fx.types,
        &fx.interner,
        vec![],
    );
    let expected = brute_force_row_oracle(
        op,
        [6, 5, 4],
        [&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4], &[0, 1, 2, 3]],
        rows,
        &a_vals,
        &b_vals,
        &c_vals,
        &t_vals,
    );
    assert_eq!(items, expected, "parity mismatch for {op:?}");
    (items, worker_creates, worker_fn, decision)
}

// ============================================================================
// Acceptance Tests (space_opt_3_3_*)
// ============================================================================

#[test]
fn space_opt_3_3_cost_model_tiny_direct_vs_multi_row_factored_and_overflow_declines() {
    // 1. Pure peak-byte and work unit tests for 18-point 2-row Dials, 18-point scalar Dials, and [6, 5, 4] R=8
    let dials_peak = estimate_peak_scratch_bytes(
        &[3, 3, 2],
        &[0, 1, 2],
        &[(0, 1), (0, 2), (1, 2)],
        ProvenIntWidth::I64,
        HostPlanConfig::default(),
    )
    .expect("dials peak");
    assert_eq!(dials_peak.logical_cell_count, 30);
    assert_eq!(dials_peak.logical_bytes, 240);
    assert_eq!(dials_peak.padded_total_bytes, 240);

    let dials_two_row_work = estimate_host_work(&HostWorkInput {
        capacity: 18,
        admitted_member_count: None,
        source: HostWorkSource::RowSum {
            row_extent: Some(2),
            residual_count: 1,
            axis_reads_per_row: 3,
            row_only_reads_per_row: 1,
            weight_reads_per_row: 0,
            present_unary: 3,
            present_pairs: 3,
            unary_cells: 8,
            pair_cells: 21,
            preflight_elements_per_row: 9,
        },
        logical_cell_count: 30,
        cell_width: ProvenIntWidth::I64,
        accumulator_width: ProvenIntWidth::I64,
        has_runtime_preflight: true,
    })
    .expect("two-row dials work");
    assert_eq!(dials_two_row_work.direct_work, 828);
    assert_eq!(dials_two_row_work.factored_work, 1594);
    assert!(!dials_two_row_work.economic);

    let dials_scalar_work = estimate_host_work(&HostWorkInput {
        capacity: 18,
        admitted_member_count: None,
        source: HostWorkSource::Scalar {
            present_unary: 3,
            present_pairs: 3,
            unary_cells: 8,
            pair_cells: 21,
            expanded_squares: 2,
        },
        logical_cell_count: 30,
        cell_width: ProvenIntWidth::I64,
        accumulator_width: ProvenIntWidth::I64,
        has_runtime_preflight: false,
    })
    .expect("scalar dials work");
    assert_eq!(dials_scalar_work.direct_work, 252);
    assert_eq!(dials_scalar_work.factored_work, 909);
    assert!(!dials_scalar_work.economic);

    let rep_654_peak = estimate_peak_scratch_bytes(
        &[6, 5, 4],
        &[0, 1, 2],
        &[(0, 1), (0, 2), (1, 2)],
        ProvenIntWidth::I64,
        HostPlanConfig::default(),
    )
    .expect("6x5x4 peak");
    assert_eq!(rep_654_peak.logical_cell_count, 90);
    assert_eq!(rep_654_peak.padded_total_bytes, 720);

    let rep_654_work = estimate_host_work(&HostWorkInput {
        capacity: 120,
        admitted_member_count: None,
        source: HostWorkSource::RowSum {
            row_extent: Some(8),
            residual_count: 1,
            axis_reads_per_row: 3,
            row_only_reads_per_row: 1,
            weight_reads_per_row: 0,
            present_unary: 3,
            present_pairs: 3,
            unary_cells: 15,
            pair_cells: 74,
            preflight_elements_per_row: 16,
        },
        logical_cell_count: 90,
        cell_width: ProvenIntWidth::I64,
        accumulator_width: ProvenIntWidth::I64,
        has_runtime_preflight: true,
    })
    .expect("6x5x4 work");
    assert_eq!(rep_654_work.direct_work, 22_080);
    assert_eq!(rep_654_work.factored_work, 13_398);
    assert!(rep_654_work.economic);

    // 2. Unknown dynamic cost, overflow, and valid-count narrowing unit checks
    assert_eq!(
        estimate_host_work(&HostWorkInput {
            capacity: 120,
            admitted_member_count: None,
            source: HostWorkSource::RowSum {
                row_extent: None,
                residual_count: 1,
                axis_reads_per_row: 3,
                row_only_reads_per_row: 1,
                weight_reads_per_row: 0,
                present_unary: 3,
                present_pairs: 3,
                unary_cells: 15,
                pair_cells: 74,
                preflight_elements_per_row: 16,
            },
            logical_cell_count: 90,
            cell_width: ProvenIntWidth::I64,
            accumulator_width: ProvenIntWidth::I64,
            has_runtime_preflight: true,
        }),
        Err(HostPlanDeclineReason::UnknownDynamicCost)
    );

    assert_eq!(
        estimate_peak_scratch_bytes(
            &[u64::MAX, 2],
            &[0, 1],
            &[(0, 1)],
            ProvenIntWidth::I64,
            HostPlanConfig::default(),
        ),
        Err(HostPlanDeclineReason::CostOverflow)
    );

    assert_eq!(
        estimate_host_work(&HostWorkInput {
            capacity: u64::MAX,
            admitted_member_count: None,
            source: HostWorkSource::Scalar {
                present_unary: 3,
                present_pairs: 3,
                unary_cells: 8,
                pair_cells: 21,
                expanded_squares: 2,
            },
            logical_cell_count: 30,
            cell_width: ProvenIntWidth::I64,
            accumulator_width: ProvenIntWidth::I64,
            has_runtime_preflight: false,
        }),
        Err(HostPlanDeclineReason::CostOverflow)
    );

    // Valid-count narrowing: sparse [6, 5, 4] with only 12 admitted members out of 120 flips back to Direct!
    let sparse_654 = estimate_host_work(&HostWorkInput {
        capacity: 120,
        admitted_member_count: Some(12),
        source: HostWorkSource::RowSum {
            row_extent: Some(8),
            residual_count: 1,
            axis_reads_per_row: 3,
            row_only_reads_per_row: 1,
            weight_reads_per_row: 0,
            present_unary: 3,
            present_pairs: 3,
            unary_cells: 15,
            pair_cells: 74,
            preflight_elements_per_row: 16,
        },
        logical_cell_count: 90,
        cell_width: ProvenIntWidth::I64,
        accumulator_width: ProvenIntWidth::I64,
        has_runtime_preflight: true,
    })
    .expect("sparse 6x5x4");
    assert_eq!(sparse_654.scored_points, 12);
    assert!(!sparse_654.economic);

    // Dynamic crossover check: exact minimal crossover for [6, 5, 4] i64 is 5 rows
    let dyn_input = HostWorkInput {
        capacity: 120,
        admitted_member_count: None,
        source: HostWorkSource::RowSum {
            row_extent: None,
            residual_count: 1,
            axis_reads_per_row: 3,
            row_only_reads_per_row: 1,
            weight_reads_per_row: 0,
            present_unary: 3,
            present_pairs: 3,
            unary_cells: 15,
            pair_cells: 74,
            preflight_elements_per_row: 16,
        },
        logical_cell_count: 90,
        cell_width: ProvenIntWidth::I64,
        accumulator_width: ProvenIntWidth::I64,
        has_runtime_preflight: true,
    };
    assert_eq!(compute_min_crossover_rows(&dyn_input, 10), Ok(5));
    assert!(matches!(
        compute_min_crossover_rows(&dyn_input, 4),
        Err(HostPlanDeclineReason::Uneconomic { .. })
    ));

    // 3. Real lower_reduction_expr_staged dispatch on 18-point scalar Dials -> Direct (zero TensorCreate)
    {
        let fx = PlanFixture::new_dials();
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
        let mut builder = FunctionBuilder::new(&fx.types);
        let out_list_param = add_param(&mut builder, 0, None, fx.list_int_ty);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let operand = builder
            .lower_reduction_expr(red)
            .expect("scalar dials lowers");
        assert!(builder.errors.is_empty());
        assert_eq!(builder.space_opt_decisions.len(), 1);
        assert_eq!(
            builder.space_opt_decisions[0],
            HostSpaceOptDecisionRecord {
                reduction_expr_id: shell.id,
                selection: HostSpaceOptSelection::Direct {
                    reason: HostPlanDeclineReason::Uneconomic { direct_work: 252, factored_work: 909 },
                },
                peak_scratch: Some(dials_peak),
                work_estimate: Some(dials_scalar_work),
                bounded_estimate: None,
                min_crossover_rows: None,
            }
        );
        emit_push_result_to_list(&mut builder, &fx, HirReductionOp::ArgMin, fx.point_ty, operand, out_list_param);
        builder.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker_fn = finalize_builder(builder, MirFunctionId(1), MirType::semantic(fx.void_ty));
        assert_eq!(count_mir_collection_ops(&worker_fn), (0, 0));
    }

    // 4. Real lower_reduction_expr_staged dispatch on 18-point 2-row Dials -> Direct (zero TensorCreate)
    {
        let mut fx = PlanFixture::new_dials();
        let end_expr = fx.int_lit(2);
        let elem_ty = fx.i16_ty;
        let ids = build_row_hir(&mut fx, [3, 3, 2], 2, elem_ty, false, end_expr);
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);
        let binding = (ids.point_def, Symbol(50));
        let red = ReductionExpr {
            op: HirReductionOp::ArgMin,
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
        let _la = add_param(&mut worker, 0, Some(ids.a_tensor), ids.a_ty);
        let _lb = add_param(&mut worker, 1, Some(ids.b_tensor), ids.b_ty);
        let _lc = add_param(&mut worker, 2, Some(ids.c_tensor), ids.c_ty);
        let _lt = add_param(&mut worker, 3, Some(ids.t_tensor), ids.t_ty);
        let out_list_param = add_param(&mut worker, 4, None, fx.list_int_ty);
        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);
        let operand = worker
            .lower_reduction_expr(red)
            .expect("2-row dials lowers");
        assert!(worker.errors.is_empty());
        assert_eq!(worker.space_opt_decisions.len(), 1);
        assert_eq!(
            worker.space_opt_decisions[0],
            HostSpaceOptDecisionRecord {
                reduction_expr_id: shell.id,
                selection: HostSpaceOptSelection::Direct {
                    reason: HostPlanDeclineReason::Uneconomic { direct_work: 828, factored_work: 1594 },
                },
                peak_scratch: Some(dials_peak),
                work_estimate: Some(dials_two_row_work),
                bounded_estimate: None,
                min_crossover_rows: None,
            }
        );
        emit_push_result_to_list(&mut worker, &fx, HirReductionOp::ArgMin, fx.point_ty, operand, out_list_param);
        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));
        assert_eq!(count_mir_collection_ops(&worker_fn), (0, 0));
    }

    // 5. Real lower_reduction_expr_staged dispatch on [6, 5, 4] R=8 across all 4 ops -> automatic Factored!
    for op in [
        HirReductionOp::Min,
        HirReductionOp::Max,
        HirReductionOp::ArgMin,
        HirReductionOp::ArgMax,
    ] {
        let (_, worker_creates, worker_fn, decision) = run_static_6x5x4_jit(op, DEFAULT_HOST_SCRATCH_BUDGET_BYTES, 8);
        assert_eq!(worker_creates, 1, "{op:?} should allocate 1 factor table at runtime");
        assert_eq!(count_mir_collection_ops(&worker_fn).0, 1);
        assert_eq!(decision.selection, HostSpaceOptSelection::Factored { has_runtime_guard: true });
        assert_eq!(decision.peak_scratch, Some(rep_654_peak));
        assert_eq!(decision.work_estimate, Some(rep_654_work));
        assert_eq!(decision.min_crossover_rows, None);
    }
}

#[test]
fn space_opt_3_3_scratch_byte_limit_boundary_and_runtime_guard_single_route() {
    // 1. Scratch byte limit boundary: exact 720 bytes -> Factored; 719 bytes -> Direct (0 TensorCreate), identical result
    let (res_720, creates_720, fn_720, dec_720) = run_static_6x5x4_jit(HirReductionOp::ArgMin, 720, 8);
    assert_eq!(creates_720, 1);
    assert_eq!(count_mir_collection_ops(&fn_720).0, 1);
    assert_eq!(dec_720.selection, HostSpaceOptSelection::Factored { has_runtime_guard: true });

    let (res_719, creates_719, fn_719, dec_719) = run_static_6x5x4_jit(HirReductionOp::ArgMin, 719, 8);
    assert_eq!(creates_719, 0);
    assert_eq!(count_mir_collection_ops(&fn_719), (0, 0));
    assert_eq!(
        dec_719.selection,
        HostSpaceOptSelection::Direct {
            reason: HostPlanDeclineReason::ScratchBudgetExceeded { required_bytes: 720, budget_bytes: 719 },
        }
    );
    assert_eq!(res_719, res_720);

    // 2. Dynamic row extent [6, 5, 4] (i64 -> inf, ArgMin) compiled ONCE and executed with:
    //    (a) row_count = 1 (< min_crossover_rows): 0 TensorCreate, direct-only TensorGet count, exact oracle
    //    (b) row_count = 10 (>= min_crossover_rows): 1 TensorCreate, factored-only TensorGet count, exact oracle
    //    (c) row_count = 10 with out-of-range T[0] failing preflight: 0 TensorCreate, direct fallback, exact oracle
    let mut fx = PlanFixture::new_6x5x4();
    let row_count_def = DefId(USER_DEF_ID_BASE + 90);
    let dyn_end_expr = fx.path(row_count_def, fx.int_ty);
    let elem_ty = fx.int_ty;
    let ids = build_row_hir(&mut fx, [6, 5, 4], 10, elem_ty, true, dyn_end_expr);
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = result_type_for(&fx, HirReductionOp::ArgMin, false);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, result_ty);
    let binding = (ids.point_def, Symbol(50));
    let red = ReductionExpr {
        op: HirReductionOp::ArgMin,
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
    let _la = add_param(&mut worker, 0, Some(ids.a_tensor), ids.a_ty);
    let _lb = add_param(&mut worker, 1, Some(ids.b_tensor), ids.b_ty);
    let _lc = add_param(&mut worker, 2, Some(ids.c_tensor), ids.c_ty);
    let _lt = add_param(&mut worker, 3, Some(ids.t_tensor), ids.t_ty);
    let _lr = add_param(&mut worker, 4, Some(row_count_def), fx.int_ty);
    let out_list_param = add_param(&mut worker, 5, None, fx.list_int_ty);

    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);
    let operand = worker
        .lower_reduction_expr(red)
        .expect("dynamic row reduction lowers");
    assert!(worker.errors.is_empty(), "errors: {:?}", worker.errors);
    assert_eq!(worker.space_opt_decisions.len(), 1);
    let dec = &worker.space_opt_decisions[0];
    assert_eq!(dec.selection, HostSpaceOptSelection::Factored { has_runtime_guard: true });
    assert_eq!(dec.min_crossover_rows, Some(7));
    assert_eq!(dec.peak_scratch.expect("peak").padded_total_bytes, 1440);

    emit_push_result_to_list(&mut worker, &fx, HirReductionOp::ArgMin, result_ty, operand, out_list_param);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

    // Build caller reading row_count and t0_override from stdin, creating [10, 6], [10, 5], [10, 4], [10] tensors
    let (a_vals, b_vals, c_vals, t_vals) = gen_6x5x4_data(10);
    let to_ops = |vals: &[i64]| -> Vec<MirOperand> {
        vals.iter()
            .map(|&v| MirOperand::Constant(MirConstant::Int(v)))
            .collect()
    };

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

    let row_count_in = emit_read_stdin_i64(&mut caller, &fx);
    let t0_override = emit_read_stdin_i64(&mut caller, &fx);

    let la = emit_create_filled_tensor(&mut caller, &fx, &[10, 6], &to_ops(&a_vals), ids.a_ty);
    let lb = emit_create_filled_tensor(&mut caller, &fx, &[10, 5], &to_ops(&b_vals), ids.b_ty);
    let lc = emit_create_filled_tensor(&mut caller, &fx, &[10, 4], &to_ops(&c_vals), ids.c_ty);
    let lt = emit_create_filled_tensor(&mut caller, &fx, &[10], &to_ops(&t_vals), ids.t_ty);
    let idx0 = caller
        .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(0))], Span::default())
        .expect("idx0");
    caller.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![MirOperand::Place(MirPlace::local(lt)), idx0, t0_override],
        MirType::semantic(fx.void_ty),
        Span::default(),
    );

    caller.append_stmt(radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![
                MirOperand::Place(MirPlace::local(la)),
                MirOperand::Place(MirPlace::local(lb)),
                MirOperand::Place(MirPlace::local(lc)),
                MirOperand::Place(MirPlace::local(lt)),
                row_count_in,
                MirOperand::Place(MirPlace::local(out_list)),
            ],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

    let program = MirProgram { functions: vec![caller_fn, worker_fn] };
    let ctx = MirValidationContext::new(&fx.types);
    validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, &fx.interner, &symbols, &Default::default())
        .unwrap_or_else(|e| panic!("CLIF JIT failed: {e:?}"));

    let run_jit = |rows_arg: i64, t0_val: i64| -> (Vec<i64>, usize, usize) {
        RT.with(|cell| {
            cell.borrow_mut()
                .reset(vec![rows_arg.to_string(), t0_val.to_string()]);
        });
        let status = unsafe { (jit.incipit())(std::ptr::null_mut()) };
        assert_eq!(status, 0);
        RT.with(|cell| {
            let st = cell.borrow();
            assert_eq!(st.frame_enter_count, st.frame_leave_count);
            assert_eq!(st.tensors.len(), 0);
            (
                st.lists[0].items_i64(),
                st.worker_tensor_create_count,
                st.worker_tensor_get_count,
            )
        })
    };

    // Case A: row_count = 1 (< min_crossover_rows = 7) -> 0 TensorCreate, ONLY direct route (120 * 8 = 960 TensorGets for res*res)
    let (out_1, creates_1, gets_1) = run_jit(1, t_vals[0]);
    let expected_1 = brute_force_row_oracle(
        HirReductionOp::ArgMin,
        [6, 5, 4],
        [&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4], &[0, 1, 2, 3]],
        1,
        &a_vals,
        &b_vals,
        &c_vals,
        &t_vals,
    );
    assert_eq!(out_1, expected_1);
    assert_eq!(creates_1, 0, "failed crossover guard must execute 0 TensorCreate");
    assert_eq!(gets_1, 960, "failed crossover guard must execute ONLY direct route");

    // Case B: row_count = 10 (>= 7) -> 1 TensorCreate, ONLY factored route (no direct fallback!)
    // Preflight: 10 * 16 = 160; Prep: 10 * (1 + 15*2 + 74*2) = 1790; Lookup (I128 = 2 words/cell): 120 * (1 + 3*2 + 3*2) = 1560 (or 120 * 6*2 + const) -> strictly < direct (4800) and NOT factored + direct (4800 + ...)
    let (out_10, creates_10, gets_10) = run_jit(10, t_vals[0]);
    let expected_10 = brute_force_row_oracle(
        HirReductionOp::ArgMin,
        [6, 5, 4],
        [&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4], &[0, 1, 2, 3]],
        10,
        &a_vals,
        &b_vals,
        &c_vals,
        &t_vals,
    );
    assert_eq!(out_10, expected_10);
    assert_eq!(creates_10, 1, "passing crossover guard must execute 1 TensorCreate");
    assert!(
        gets_10 < 4800,
        "passing factored route must NOT execute both routes (got {gets_10} TensorGets)"
    );

    // Case C: row_count = 10 with huge T[0] failing dynamic preflight -> 0 TensorCreate, exact direct fallback
    let huge_t0 = 2_000_000_000_000_000_000_i64;
    let (out_fail, creates_fail, _) = run_jit(10, huge_t0);
    let mut t_fail = t_vals;
    t_fail[0] = huge_t0;
    let expected_fail = brute_force_row_oracle(
        HirReductionOp::ArgMin,
        [6, 5, 4],
        [&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4], &[0, 1, 2, 3]],
        10,
        &a_vals,
        &b_vals,
        &c_vals,
        &t_fail,
    );
    assert_eq!(out_fail, expected_fail);
    assert_eq!(creates_fail, 0, "failing preflight must execute 0 TensorCreate");
}

#[test]
fn space_opt_3_3_preserves_errors_effects_device_target_and_clean_direct_mir() {
    // 1. Opaque call in reduction.identity declines FilterOrEffectfulIdentity with 0 TensorCreate / 0 TensorSet
    {
        let fx = PlanFixture::new_6x5x4();
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
        let body = build_scalar_dials_body(&fx, point_def);

        let fn_ty = fx.types.primitive(Primitive::Unknown);
        let callee = fx.path(DefId(USER_DEF_ID_BASE + 300), fn_ty);
        let opaque_identity = fx.expr(
            HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::<HirCallArg>::new(), None),
            Some(fx.int_ty),
        );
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
            identity: Some(&opaque_identity),
            conversion: None,
            expr: &shell,
        };
        let mut builder = FunctionBuilder::new(&fx.types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let lowered = builder.try_lower_planned_host_space_extremum(red);
        assert!(lowered.is_none());
        assert!(builder.errors.is_empty());
        assert_eq!(
            builder.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::FilterOrEffectfulIdentity }
        );
        let fn_mir = finalize_builder(builder, MirFunctionId(0), MirType::semantic(fx.void_ty));
        assert_eq!(count_mir_collection_ops(&fn_mir), (0, 0));
    }

    // 2. Effectful body declines CandidateDeclined(EffectfulBody) and preserves ordinary lowering with 0 TensorCreate / 0 TensorSet
    {
        let fx = PlanFixture::new_6x5x4();
        let point_def = DefId(100);
        let outer_var = DefId(USER_DEF_ID_BASE + 301);
        let binding = (point_def, Symbol(100));
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
        let assign_expr = fx.expr(
            HirExpressionKind::Assign(Box::new(fx.path(outer_var, fx.int_ty)), Box::new(fx.int_lit(1))),
            Some(fx.void_ty),
        );
        let mut body = build_scalar_dials_body(&fx, point_def);
        body.statements.insert(
            0,
            HirStatement { id: fx.hir_id(), kind: HirStatementKind::Expr(assign_expr), span: Span::default() },
        );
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
        let mut builder = FunctionBuilder::new(&fx.types);
        let outer_local = builder.next_local_id();
        builder.storage.locals.push(MirLocalDecl {
            id: outer_local,
            name: None,
            ty: MirType::semantic(fx.int_ty),
            mutable: true,
            span: Span::default(),
        });
        builder
            .bindings
            .insert(outer_var, LocalBinding { local: outer_local, ty: MirType::semantic(fx.int_ty) });
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let lowered = builder.lower_reduction_expr(red);
        assert!(lowered.is_some());
        assert!(builder.errors.is_empty());
        assert_eq!(
            builder.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Direct {
                reason: HostPlanDeclineReason::CandidateDeclined(SpaceExtremumDecline::EffectfulBody),
            }
        );
        builder.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let fn_mir = finalize_builder(builder, MirFunctionId(0), MirType::semantic(fx.void_ty));
        assert_eq!(count_mir_collection_ops(&fn_mir), (0, 0));
    }

    // 3. GuardedByMaskOnly trapping hole (`a in [0, 1, 10_000_000_000] without a == 10_000_000_000`)
    //    declines SafetyNotSpeculatable, emits 0 TensorCreate / 0 TensorSet, and runs without trapping!
    {
        let huge_hole = 10_000_000_000_i128;
        let pred = SpacePredicateExpr::Unary {
            op: SpacePredicateUnOp::Not,
            operand: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(huge_hole))),
            }),
        };
        let fx = PlanFixture::new_with_axes(vec![vec![0, 1, huge_hole]], pred);
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Max, &source, fx.opt_int_ty);
        let a = fx.point_field(point_def, fx.a_sym);
        let sq = fx.bin(HirBinOp::Mul, a.clone(), a);
        let body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());
        let red = ReductionExpr {
            op: HirReductionOp::Max,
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
        let lowered = worker
            .lower_reduction_expr(red)
            .expect("hole reduction lowers");
        assert!(worker.errors.is_empty());
        assert_eq!(
            worker.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::SafetyNotSpeculatable }
        );
        emit_push_result_to_list(&mut worker, &fx, HirReductionOp::Max, fx.opt_int_ty, lowered, out_list_param);
        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));
        assert_eq!(count_mir_collection_ops(&worker_fn), (0, 0));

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
        let (out, creates, _, _) = compile_and_run_with_counts(
            MirProgram { functions: vec![caller_fn, worker_fn] },
            &fx.types,
            &fx.interner,
            vec![],
        );
        assert_eq!(creates, 0);
        assert_eq!(out, vec![1, 1]);
    }

    // 4. Device lowering declines DeviceTarget without touching virtual device lowering
    {
        let fx = PlanFixture::new_6x5x4();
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
        let mut device = FunctionBuilder::new(&fx.types);
        device.context.kernel_lowering = KernelLowering::Device;
        device.device.role = Some(MirDeviceRole::Kernel);
        let entry = device.fresh_block(Span::default());
        device.switch_to(entry);
        let lowered = device.lower_reduction_expr(red);
        assert!(lowered.is_none());
        assert!(
            !device.errors.is_empty(),
            "ordinary virtual device reduction error must be preserved"
        );
        assert_eq!(
            device.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::DeviceTarget }
        );
    }
}

#[test]
fn space_opt_3_3_dynamic_max_rows_intersection_rollback_and_identity_purity() {
    // 1. Dynamic max_rows intersects facts.row_var_extents when a dead/cancelled smaller-extent
    //    tensor U is dropped from plan.residuals:
    //    (a) U: [3] (< min_crossover_rows = 5) alongside [20, ...] residual tensors -> declines statically (Uneconomic)
    //    (b) U: [5] (== min_crossover_rows = 5) alongside [20, ...] residual tensors -> Factored at row_count=5,
    //        but row_count=10 > 5 falls back to Direct (0 TensorCreate) preserving the U[5] OOB trap!
    let build_cancelled_u_case = |u_rows: i64| {
        let mut fx = PlanFixture::new_6x5x4();
        let row_count_def = DefId(USER_DEF_ID_BASE + 401);
        let u_tensor = DefId(USER_DEF_ID_BASE + 402);
        let u_ty = fx.tensor_ty_1d(fx.i16_ty, u_rows);
        let dyn_end_expr = fx.path(row_count_def, fx.int_ty);

        let a_ty = fx.tensor_ty_2d(fx.i16_ty, 20, 6);
        let b_ty = fx.tensor_ty_2d(fx.i16_ty, 20, 5);
        let c_ty = fx.tensor_ty_2d(fx.i16_ty, 20, 4);
        let t_ty = fx.tensor_ty_1d(fx.i16_ty, 20);

        let a_tensor = DefId(USER_DEF_ID_BASE + 20);
        let b_tensor = DefId(USER_DEF_ID_BASE + 21);
        let c_tensor = DefId(USER_DEF_ID_BASE + 22);
        let t_tensor = DefId(USER_DEF_ID_BASE + 23);
        let row_var = DefId(USER_DEF_ID_BASE + 25);
        let point_def = DefId(USER_DEF_ID_BASE + 26);
        let a_pos = DefId(USER_DEF_ID_BASE + 27);
        let b_pos = DefId(USER_DEF_ID_BASE + 28);
        let c_pos = DefId(USER_DEF_ID_BASE + 29);

        let lift = |raw: HirExpression| fx.convert_to(raw, fx.int_ty);
        let a_ref = lift(fx.index_2d(
            fx.path(a_tensor, a_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(a_pos, fx.int_ty),
            fx.i16_ty,
        ));
        let b_ref = lift(fx.index_2d(
            fx.path(b_tensor, b_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(b_pos, fx.int_ty),
            fx.i16_ty,
        ));
        let c_ref = lift(fx.index_2d(
            fx.path(c_tensor, c_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(c_pos, fx.int_ty),
            fx.i16_ty,
        ));
        let t_ref = lift(fx.index_1d(fx.path(t_tensor, t_ty), fx.path(row_var, fx.int_ty), fx.i16_ty));
        let u_ref1 = lift(fx.index_1d(fx.path(u_tensor, u_ty), fx.path(row_var, fx.int_ty), fx.i16_ty));
        let u_ref2 = lift(fx.index_1d(fx.path(u_tensor, u_ty), fx.path(row_var, fx.int_ty), fx.i16_ty));
        let cancelled_u = fx.bin(HirBinOp::Sub, u_ref1, u_ref2);

        let res = fx.bin(
            HirBinOp::Add,
            fx.bin(
                HirBinOp::Sub,
                fx.bin(HirBinOp::Add, fx.bin(HirBinOp::Add, a_ref, b_ref), c_ref),
                t_ref,
            ),
            cancelled_u,
        );
        let sq = fx.bin(HirBinOp::Mul, res.clone(), res);
        let sum_body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());
        let range = fx.range_excl(fx.int_lit(0), dyn_end_expr);
        let sum_expr = fx.sum_reduction(range, row_var, Symbol(40), sum_body);
        let body = HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default());

        (
            fx,
            row_count_def,
            u_tensor,
            u_ty,
            a_tensor,
            b_tensor,
            c_tensor,
            t_tensor,
            a_ty,
            b_ty,
            c_ty,
            t_ty,
            point_def,
            [(a_pos, Symbol(51)), (b_pos, Symbol(52)), (c_pos, Symbol(53))],
            body,
        )
    };

    // 1a. U: [3] -> max_rows = 3 < min_crossover_rows (5) -> declines statically (Uneconomic, 0 TensorCreate)
    {
        let (
            fx,
            row_count_def,
            u_tensor,
            u_ty,
            a_tensor,
            b_tensor,
            c_tensor,
            t_tensor,
            a_ty,
            b_ty,
            c_ty,
            t_ty,
            point_def,
            coords,
            body,
        ) = build_cancelled_u_case(3);
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);
        let binding = (point_def, Symbol(50));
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
        let mut worker = FunctionBuilder::new(&fx.types);
        let _la = add_param(&mut worker, 0, Some(a_tensor), a_ty);
        let _lb = add_param(&mut worker, 1, Some(b_tensor), b_ty);
        let _lc = add_param(&mut worker, 2, Some(c_tensor), c_ty);
        let _lt = add_param(&mut worker, 3, Some(t_tensor), t_ty);
        let _lu = add_param(&mut worker, 4, Some(u_tensor), u_ty);
        let _lr = add_param(&mut worker, 5, Some(row_count_def), fx.int_ty);
        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);
        assert!(worker.try_lower_planned_host_space_extremum(red).is_none());
        assert!(matches!(
            worker.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::Uneconomic { .. } }
        ));
        let worker_fn = finalize_builder(worker, MirFunctionId(0), MirType::semantic(fx.void_ty));
        assert_eq!(count_mir_collection_ops(&worker_fn), (0, 0));
    }

    // 1b. U: [5] -> guard.row_extent = 5; row_count=5 runs Factored (1 TensorCreate),
    //     while row_count=10 > 5 falls back to Direct (0 TensorCreate) preserving the U[5] OOB trap!
    {
        let (
            fx,
            row_count_def,
            u_tensor,
            u_ty,
            a_tensor,
            b_tensor,
            c_tensor,
            t_tensor,
            a_ty,
            b_ty,
            c_ty,
            t_ty,
            point_def,
            coords,
            body,
        ) = build_cancelled_u_case(5);
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let result_ty = result_type_for(&fx, HirReductionOp::ArgMin, false);
        let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, result_ty);
        let binding = (point_def, Symbol(50));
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
        let mut worker = FunctionBuilder::new(&fx.types);
        let _la = add_param(&mut worker, 0, Some(a_tensor), a_ty);
        let _lb = add_param(&mut worker, 1, Some(b_tensor), b_ty);
        let _lc = add_param(&mut worker, 2, Some(c_tensor), c_ty);
        let _lt = add_param(&mut worker, 3, Some(t_tensor), t_ty);
        let _lu = add_param(&mut worker, 4, Some(u_tensor), u_ty);
        let _lr = add_param(&mut worker, 5, Some(row_count_def), fx.int_ty);
        let out_list_param = add_param(&mut worker, 6, None, fx.list_int_ty);
        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);
        let operand = worker.lower_reduction_expr(red).expect("U[5] lowers");
        assert!(worker.errors.is_empty());
        assert_eq!(
            worker.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Factored { has_runtime_guard: true }
        );
        assert_eq!(worker.space_opt_decisions[0].min_crossover_rows, Some(5));
        emit_push_result_to_list(&mut worker, &fx, HirReductionOp::ArgMin, result_ty, operand, out_list_param);
        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

        // Verify emitted MIR checks `row_count <= 5` (clamped by U: [5]), NOT `<= 20`.
        let has_le_5 = worker_fn.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign { value, .. }
                        if matches!(
                            &value.kind,
                            MirValueKind::Binary {
                                op: radix_mir::MirBinOp::LtEq,
                                rhs: MirOperand::Constant(MirConstant::Int(5)),
                                ..
                            }
                        )
                )
            })
        });
        let has_le_20 = worker_fn.blocks.iter().any(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::Assign { value, .. }
                        if matches!(
                            &value.kind,
                            MirValueKind::Binary {
                                op: radix_mir::MirBinOp::LtEq,
                                rhs: MirOperand::Constant(MirConstant::Int(20)),
                                ..
                            }
                        )
                )
            })
        });
        assert!(has_le_5, "emitted MIR must enforce guard.row_extent <= 5 from U: [5]");
        assert!(!has_le_20, "emitted MIR must NOT allow row_extent up to 20");

        let (a_vals, b_vals, c_vals, t_vals) = gen_6x5x4_data(20);
        let u_vals = vec![1_i64; 5];
        let to_ops = |vals: &[i64]| -> Vec<MirOperand> {
            vals.iter()
                .map(|&v| MirOperand::Constant(MirConstant::Int(v)))
                .collect()
        };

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

        let row_count_in = emit_read_stdin_i64(&mut caller, &fx);
        let la = emit_create_filled_tensor(&mut caller, &fx, &[20, 6], &to_ops(&a_vals), a_ty);
        let lb = emit_create_filled_tensor(&mut caller, &fx, &[20, 5], &to_ops(&b_vals), b_ty);
        let lc = emit_create_filled_tensor(&mut caller, &fx, &[20, 4], &to_ops(&c_vals), c_ty);
        let lt = emit_create_filled_tensor(&mut caller, &fx, &[20], &to_ops(&t_vals), t_ty);
        let lu = emit_create_filled_tensor(&mut caller, &fx, &[5], &to_ops(&u_vals), u_ty);
        caller.append_stmt(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![
                    MirOperand::Place(MirPlace::local(la)),
                    MirOperand::Place(MirPlace::local(lb)),
                    MirOperand::Place(MirPlace::local(lc)),
                    MirOperand::Place(MirPlace::local(lt)),
                    MirOperand::Place(MirPlace::local(lu)),
                    row_count_in,
                    MirOperand::Place(MirPlace::local(out_list)),
                ],
            },
            span: Span::default(),
        });
        caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

        let program = MirProgram { functions: vec![caller_fn, worker_fn] };
        let ctx = MirValidationContext::new(&fx.types);
        validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
        let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
        let symbols = jit_runtime_symbols();
        let jit = radix_mir_clif::emit_jit_with_device(&validated, &fx.interner, &symbols, &Default::default())
            .unwrap_or_else(|e| panic!("CLIF JIT failed: {e:?}"));

        // row_count = 5: passes guard.row_extent == 5, allocates 1 factor table, matches oracle
        RT.with(|cell| cell.borrow_mut().reset(vec!["5".to_owned()]));
        let status_5 = unsafe { (jit.incipit())(std::ptr::null_mut()) };
        assert_eq!(status_5, 0);
        let (out_5, creates_5) = RT.with(|cell| {
            let st = cell.borrow();
            (st.lists[0].items_i64(), st.worker_tensor_create_count)
        });
        assert_eq!(creates_5, 1);
        assert_eq!(
            out_5,
            brute_force_row_oracle(
                HirReductionOp::ArgMin,
                [6, 5, 4],
                [&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4], &[0, 1, 2, 3]],
                5,
                &a_vals,
                &b_vals,
                &c_vals,
                &t_vals,
            )
        );

        // row_count = 4 (< min_crossover_rows = 5): Direct route (0 TensorCreate), matches oracle
        RT.with(|cell| cell.borrow_mut().reset(vec!["4".to_owned()]));
        let status_4 = unsafe { (jit.incipit())(std::ptr::null_mut()) };
        assert_eq!(status_4, 0);
        let (out_4, creates_4) = RT.with(|cell| {
            let st = cell.borrow();
            (st.lists[0].items_i64(), st.worker_tensor_create_count)
        });
        assert_eq!(creates_4, 0);
        assert_eq!(
            out_4,
            brute_force_row_oracle(
                HirReductionOp::ArgMin,
                [6, 5, 4],
                [&[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4], &[0, 1, 2, 3]],
                4,
                &a_vals,
                &b_vals,
                &c_vals,
                &t_vals,
            )
        );
    }

    // 2. Mid-emission failure rollback: unbound Path in pure identity triggers failure inside
    //    emit_factored_branch AFTER emit_prepare_host_factor_tables_with_crossover emitted MIR.
    //    Verify clean rollback (0 leaked blocks/locals/temps/TensorCreate/TensorSet/errors, open CFG,
    //    LoweringPreconditionFailed decision recorded).
    {
        let mut fx = PlanFixture::new_6x5x4();
        let end_expr = fx.int_lit(8);
        let elem_ty = fx.i16_ty;
        let ids = build_row_hir(&mut fx, [6, 5, 4], 8, elem_ty, false, end_expr);
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
        let binding = (ids.point_def, Symbol(50));
        let unbound_identity = fx.path(DefId(USER_DEF_ID_BASE + 999), fx.int_ty);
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
            identity: Some(&unbound_identity),
            conversion: None,
            expr: &shell,
        };
        let mut worker = FunctionBuilder::new(&fx.types);
        let _la = add_param(&mut worker, 0, Some(ids.a_tensor), ids.a_ty);
        let _lb = add_param(&mut worker, 1, Some(ids.b_tensor), ids.b_ty);
        let _lc = add_param(&mut worker, 2, Some(ids.c_tensor), ids.c_ty);
        let _lt = add_param(&mut worker, 3, Some(ids.t_tensor), ids.t_ty);
        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);

        let blocks_before = worker.blocks.len();
        let stmts_before = worker.blocks[0].statements.len();
        let locals_before = worker.storage.locals.len();
        let temps_before = worker.temps.len();
        let errors_before = worker.errors.len();

        let lowered = worker.try_lower_planned_host_space_extremum(red);
        assert!(lowered.is_none());
        assert_eq!(worker.blocks.len(), blocks_before, "no leaked blocks on rollback");
        assert_eq!(worker.blocks[0].statements.len(), stmts_before, "no leaked stmts on rollback");
        assert_eq!(worker.storage.locals.len(), locals_before, "no leaked locals on rollback");
        assert_eq!(worker.temps.len(), temps_before, "no leaked temps on rollback");
        assert_eq!(worker.errors.len(), errors_before, "no leaked errors on rollback");
        assert!(worker.current_is_open(), "CFG frontier remains open on rollback");
        assert_eq!(
            worker.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::LoweringPreconditionFailed }
        );
        let worker_fn = finalize_builder(worker, MirFunctionId(0), MirType::semantic(fx.void_ty));
        assert_eq!(count_mir_collection_ops(&worker_fn), (0, 0));
    }

    // 3. Tightened is_pure_identity_expr: reject Div/TrueDiv/Mod/HadamardDiv/Shl/Shr,
    //    narrowing Conversion, and Index; accept lossless i16 -> i64 Conversion.
    {
        let mut fx = PlanFixture::new_6x5x4();
        let end_expr = fx.int_lit(8);
        let elem_ty = fx.i16_ty;
        let ids = build_row_hir(&mut fx, [6, 5, 4], 8, elem_ty, false, end_expr);
        let source = fx.path(fx.space_def_id, fx.space_ty);
        let shell = fx.reduction_shell(HirReductionOp::Min, &source, fx.int_ty);
        let binding = (ids.point_def, Symbol(50));

        let rejected_identities = [
            fx.bin(HirBinOp::Div, fx.int_lit(10), fx.int_lit(0)),
            fx.bin(HirBinOp::TrueDiv, fx.int_lit(10), fx.int_lit(0)),
            fx.bin(HirBinOp::Mod, fx.int_lit(10), fx.int_lit(0)),
            fx.bin(HirBinOp::HadamardDiv, fx.int_lit(10), fx.int_lit(1)),
            fx.bin(HirBinOp::Shl, fx.int_lit(1), fx.int_lit(2)),
            fx.bin(HirBinOp::Shr, fx.int_lit(4), fx.int_lit(1)),
            fx.convert_to(fx.int_lit(10), fx.i16_ty),
            fx.index_1d(fx.path(ids.t_tensor, ids.t_ty), fx.int_lit(0), fx.i16_ty),
        ];

        for bad_id in &rejected_identities {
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
                identity: Some(bad_id),
                conversion: None,
                expr: &shell,
            };
            let mut builder = FunctionBuilder::new(&fx.types);
            let _la = add_param(&mut builder, 0, Some(ids.a_tensor), ids.a_ty);
            let _lb = add_param(&mut builder, 1, Some(ids.b_tensor), ids.b_ty);
            let _lc = add_param(&mut builder, 2, Some(ids.c_tensor), ids.c_ty);
            let _lt = add_param(&mut builder, 3, Some(ids.t_tensor), ids.t_ty);
            let entry = builder.fresh_block(Span::default());
            builder.switch_to(entry);
            assert!(builder.try_lower_planned_host_space_extremum(red).is_none());
            assert_eq!(
                builder.space_opt_decisions[0].selection,
                HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::FilterOrEffectfulIdentity }
            );
            let fn_mir = finalize_builder(builder, MirFunctionId(0), MirType::semantic(fx.void_ty));
            assert_eq!(count_mir_collection_ops(&fn_mir), (0, 0));
        }

        // Lossless widening i16 -> i64 conversion in identity is admitted cleanly
        let i16_lit = fx.expr(HirExpressionKind::Literal(HirLiteral::Int(7)), Some(fx.i16_ty));
        let lossless_id = fx.convert_to(i16_lit, fx.int_ty);
        assert!(is_pure_identity_expr_with_types(&fx.types, &lossless_id));
        let red_ok = ReductionExpr {
            op: HirReductionOp::Min,
            source: &source,
            lockstep: &[],
            coordinates: &ids.coords,
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&ids.body),
            identity: Some(&lossless_id),
            conversion: None,
            expr: &shell,
        };
        let mut builder = FunctionBuilder::new(&fx.types);
        let _la = add_param(&mut builder, 0, Some(ids.a_tensor), ids.a_ty);
        let _lb = add_param(&mut builder, 1, Some(ids.b_tensor), ids.b_ty);
        let _lc = add_param(&mut builder, 2, Some(ids.c_tensor), ids.c_ty);
        let _lt = add_param(&mut builder, 3, Some(ids.t_tensor), ids.t_ty);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        assert!(
            builder
                .try_lower_planned_host_space_extremum(red_ok)
                .is_some()
        );
        assert_eq!(
            builder.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Factored { has_runtime_guard: true }
        );
    }
}
