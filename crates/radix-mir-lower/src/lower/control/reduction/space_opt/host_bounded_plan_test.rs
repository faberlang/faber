use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::candidate::ExtremumDirection;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::host_bounded::{
    HostBoundedCounters, HostBoundedDecline, HostBoundedFoldRequest, HostBoundedSeedMode, HostPrefixOrder,
};
use crate::lower::control::reduction::space_opt::host_fold::{
    HostRouteOptions, HostSpaceOptRouteMode, compute_guarded_row_sum_full_ranges, compute_row_sum_full_factor_ranges,
};
use crate::lower::control::reduction::space_opt::host_prep::{
    HostFactorPrepRequest, HostFactorSource, ensure_host_scratch_types,
};
use crate::lower::control::reduction::space_opt::layout::{FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use crate::lower::control::reduction::space_opt::normalize::NormalizeBudget;
use crate::lower::control::reduction::space_opt::plan::{
    DEFAULT_HOST_SCRATCH_BUDGET_BYTES, ExclusionCount, HostBoundedRawCounts, HostPlanConfig, HostPlanDeclineReason,
    HostSpaceOptDecisionRecord, HostSpaceOptSelection, build_host_search_coverage, reconcile_coverage_exact,
};
use crate::lower::control::reduction::space_opt::prefix_bounds::{
    PrefixBoundDecline, plan_prefix_bounds, plan_prefix_bounds_for_guarded_row_sum,
};
use crate::lower::control::reduction::space_opt::range_proof::{
    ExactIntRange, ExecutionTargetContract, ProvenIntWidth, prove_dynamic_row_sum_preflight,
};
use crate::lower::control::reduction::space_opt::row_factors::RowExtentSpec;
use crate::lower::control::reduction::space_opt::safety::{InputStability, SafetyDeclineReason, SafetyInputFacts};
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::{FunctionBuilder, LocalBinding, MirLocalDecl, MirParam, MirParamMode};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId,
    HirLiteral, HirRangeKind, HirRangeStepFact, HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregateFields, MirAggregateKind, MirCallee, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor,
    MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirOptionOp, MirOptionUnwrapMode, MirPlace,
    MirProgram, MirProjection, MirStatementKind, MirTerminatorKind, MirType, MirValidationContext, MirValueKind,
    ValidatedMir, validate_program,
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
// In-process CLIF JIT runtime with tensor-create tracking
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
    total_tensor_create_count: usize,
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
            total_tensor_create_count: 0,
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
        ptr
    })
}

unsafe extern "C" fn rt_frame_leave(_: *const c_void, base: *mut i64) {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.frame_leave_count += 1;
        if let Some(pos) = st.frames.iter().rposition(|f| std::ptr::eq(f.ptr, base)) {
            let frame = st.frames.remove(pos);
            if !frame.ptr.is_null() {
                unsafe {
                    drop(Vec::from_raw_parts(frame.ptr, frame.len, frame.len));
                }
            }
        }
        st.sweep_unrooted_tensors();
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

struct BoundedPlanFixture {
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

impl BoundedPlanFixture {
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
            next_hir_id: Cell::new(5000),
        }
    }

    fn new_12x3x2(predicate: SpacePredicateExpr) -> Self {
        Self::new_with_axes(
            vec![
                vec![0, 2, 1, 9, 12, 15, 18, 21, 24, 27, 30, 33],
                vec![0, 1, 3],
                vec![0, 2],
            ],
            predicate,
        )
    }

    fn new_12x4x3(predicate: SpacePredicateExpr) -> Self {
        Self::new_with_axes(
            vec![
                vec![0, 2, 1, 9, 12, 15, 18, 21, 24, 27, 30, 33],
                vec![0, 1, 3, 4],
                vec![0, 2, 5],
            ],
            predicate,
        )
    }

    fn new_dials() -> Self {
        Self::new_with_axes(vec![vec![0, 2, 1], vec![0, 1, 3], vec![0, 2]], SpacePredicateExpr::bool(true))
    }

    fn descriptor(&self) -> SpaceLoweringDescriptor {
        SpaceLoweringDescriptor::from_space_def(self.space_def_id, &self.types)
            .expect("space registered")
            .expect("valid descriptor")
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

fn result_type_for(fx: &BoundedPlanFixture, op: HirReductionOp, optional: bool) -> TypeId {
    match (op, optional) {
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, true) => fx.opt_point_ty,
        (HirReductionOp::ArgMin | HirReductionOp::ArgMax, false) => fx.point_ty,
        (HirReductionOp::Min | HirReductionOp::Max, true) => fx.opt_int_ty,
        (HirReductionOp::Min | HirReductionOp::Max, false) => fx.int_ty,
        _ => panic!("unsupported op"),
    }
}

fn build_scalar_dials_body(fx: &BoundedPlanFixture, point_def: DefId) -> HirBlock {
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

#[derive(Clone, Copy)]
struct CounterLocals {
    pruned: MirLocalId,
    retained: MirLocalId,
    scored: MirLocalId,
    probes: MirLocalId,
    pilot_tested: MirLocalId,
    switched: MirLocalId,
    refinements: MirLocalId,
}

impl CounterLocals {
    fn new(builder: &mut FunctionBuilder<'_>, int_ty: TypeId) -> Self {
        Self {
            pruned: declare_i64_counter(builder, int_ty),
            retained: declare_i64_counter(builder, int_ty),
            scored: declare_i64_counter(builder, int_ty),
            probes: declare_i64_counter(builder, int_ty),
            pilot_tested: declare_i64_counter(builder, int_ty),
            switched: declare_i64_counter(builder, int_ty),
            refinements: declare_i64_counter(builder, int_ty),
        }
    }

    fn as_bounded_counters(self) -> HostBoundedCounters {
        HostBoundedCounters {
            prefixes_pruned: Some(self.pruned),
            prefixes_retained: Some(self.retained),
            scored_members: Some(self.scored),
            seed_probes: Some(self.probes),
            pilot_prefixes_tested: Some(self.pilot_tested),
            switched_to_dense: Some(self.switched),
            refinements: Some(self.refinements),
        }
    }

    fn append_to_list(self, builder: &mut FunctionBuilder<'_>, out_list: MirLocalId, void_ty: MirType) {
        for local in [
            self.pruned,
            self.retained,
            self.scored,
            self.probes,
            self.pilot_tested,
            self.switched,
            self.refinements,
        ] {
            append_list_i64(builder, out_list, MirOperand::Place(MirPlace::local(local)), void_ty);
        }
    }
}

fn raw_counts_from_tail(tail: &[i64]) -> HostBoundedRawCounts {
    assert_eq!(tail.len(), 7, "expected 7 counter entries");
    HostBoundedRawCounts {
        prefixes_pruned: u64::try_from(tail[0]).expect("nonneg pruned"),
        prefixes_retained: u64::try_from(tail[1]).expect("nonneg retained"),
        distinct_scored_members: u64::try_from(tail[2]).expect("nonneg scored"),
        seed_probes: u64::try_from(tail[3]).expect("nonneg probes"),
        pilot_prefixes_tested: u64::try_from(tail[4]).expect("nonneg pilot"),
        switched_to_dense: tail[5] != 0,
        refinements: u64::try_from(tail[6]).expect("nonneg refinements"),
    }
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

fn emit_read_stdin_i64(builder: &mut FunctionBuilder<'_>, fx: &BoundedPlanFixture) -> MirOperand {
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
    fx: &BoundedPlanFixture,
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
    fx: &BoundedPlanFixture,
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
) -> (Vec<i64>, usize) {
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
        (st.lists[0].items_i64(), st.total_tensor_create_count)
    })
}

fn wrap_worker_and_run(fx: &BoundedPlanFixture, worker_fn: MirFunction) -> (Vec<i64>, usize) {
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
    compile_and_run_with_counts(
        MirProgram { functions: vec![caller_fn, worker_fn] },
        &fx.types,
        &fx.interner,
        vec![],
    )
}

#[derive(Clone, Copy)]
enum ScalarRouteChoice {
    Planned,
    Direct,
    DenseFactored,
}

fn run_scalar_12x3x2(
    fx: &BoundedPlanFixture,
    op: HirReductionOp,
    optional: bool,
    body: HirBlock,
    route: ScalarRouteChoice,
    max_scratch_bytes: u64,
) -> (
    Vec<i64>,
    Option<HostBoundedRawCounts>,
    usize,
    Option<HostSpaceOptDecisionRecord>,
) {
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
    let counters = CounterLocals::new(&mut worker, fx.int_ty);
    worker.space_opt_plan_config =
        HostPlanConfig { max_scratch_bytes, bounded_counters: Some(counters.as_bounded_counters()) };

    let operand = match route {
        ScalarRouteChoice::Planned => worker
            .try_lower_planned_host_space_extremum(red)
            .unwrap_or_else(|| worker.lower_space_reduction(red).expect("direct fallback")),
        ScalarRouteChoice::Direct => worker.lower_space_reduction(red).expect("direct lowers"),
        ScalarRouteChoice::DenseFactored => {
            worker
                .lower_space_extremum_with_route_mode(
                    red,
                    HostRouteOptions {
                        mode: HostSpaceOptRouteMode::Factored,
                        max_scratch_bytes,
                        dynamic_row_extent_expr: None,
                        visit_counter: None,
                        preflight_override: None,
                    },
                )
                .expect("dense factored lowers")
                .operand
        }
    };
    assert!(worker.errors.is_empty(), "errors: {:?}", worker.errors);
    let decision = worker.space_opt_decisions.first().cloned();
    emit_push_result_to_list(&mut worker, fx, op, result_ty, operand, out_list_param);
    if matches!(route, ScalarRouteChoice::Planned) {
        counters.append_to_list(&mut worker, out_list_param, MirType::semantic(fx.void_ty));
    }
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));
    let (mut items, creates) = wrap_worker_and_run(fx, worker_fn);
    let raw = if matches!(route, ScalarRouteChoice::Planned) {
        let split = items.len() - 7;
        let tail = items.split_off(split);
        Some(raw_counts_from_tail(&tail))
    } else {
        None
    };
    (items, raw, creates, decision)
}

struct Row12x3x2Hir {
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

fn build_row_12x4x3_hir(fx: &mut BoundedPlanFixture, rows: i64) -> Row12x3x2Hir {
    let a_ty = fx.tensor_ty_2d(fx.i16_ty, rows, 12);
    let b_ty = fx.tensor_ty_2d(fx.i16_ty, rows, 4);
    let c_ty = fx.tensor_ty_2d(fx.i16_ty, rows, 3);
    let t_ty = fx.tensor_ty_1d(fx.i16_ty, rows);

    let a_tensor = DefId(USER_DEF_ID_BASE + 20);
    let b_tensor = DefId(USER_DEF_ID_BASE + 21);
    let c_tensor = DefId(USER_DEF_ID_BASE + 22);
    let t_tensor = DefId(USER_DEF_ID_BASE + 23);
    let row_var = DefId(USER_DEF_ID_BASE + 25);
    let point_def = DefId(USER_DEF_ID_BASE + 26);
    let a_pos = DefId(USER_DEF_ID_BASE + 27);
    let b_pos = DefId(USER_DEF_ID_BASE + 28);
    let c_pos = DefId(USER_DEF_ID_BASE + 29);

    let a_ref = fx.convert_to(
        fx.index_2d(
            fx.path(a_tensor, a_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(a_pos, fx.int_ty),
            fx.i16_ty,
        ),
        fx.int_ty,
    );
    let b_ref = fx.convert_to(
        fx.index_2d(
            fx.path(b_tensor, b_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(b_pos, fx.int_ty),
            fx.i16_ty,
        ),
        fx.int_ty,
    );
    let c_ref = fx.convert_to(
        fx.index_2d(
            fx.path(c_tensor, c_ty),
            fx.path(row_var, fx.int_ty),
            fx.path(c_pos, fx.int_ty),
            fx.i16_ty,
        ),
        fx.int_ty,
    );
    let t_ref = fx.convert_to(
        fx.index_1d(fx.path(t_tensor, t_ty), fx.path(row_var, fx.int_ty), fx.i16_ty),
        fx.int_ty,
    );

    let res = fx.bin(
        HirBinOp::Sub,
        fx.bin(HirBinOp::Add, fx.bin(HirBinOp::Add, a_ref, b_ref), c_ref),
        t_ref,
    );
    let sq = fx.bin(HirBinOp::Mul, res.clone(), res);
    let sum_body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());
    let range = fx.range_excl(fx.int_lit(0), fx.int_lit(u64::try_from(rows).expect("rows")));
    let sum_expr = fx.sum_reduction(range, row_var, Symbol(40), sum_body);
    let body = HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default());

    Row12x3x2Hir {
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

fn pred_eq_axis(axis: u32, val: i128) -> SpacePredicateExpr {
    SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(axis)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))),
    }
}

fn pred_and(lhs: SpacePredicateExpr, rhs: SpacePredicateExpr) -> SpacePredicateExpr {
    SpacePredicateExpr::Binary { op: SpacePredicateBinOp::And, lhs: Box::new(lhs), rhs: Box::new(rhs) }
}

fn pred_not(operand: SpacePredicateExpr) -> SpacePredicateExpr {
    SpacePredicateExpr::Unary { op: SpacePredicateUnOp::Not, operand: Box::new(operand) }
}

// ============================================================================
// Acceptance Tests (space_opt_4_5_*)
// ============================================================================

#[test]
fn space_opt_4_5_automatic_bounded_selection_skips_prefixes_and_reconciles_coverage() {
    // 1. Unconstrained 12x3x2 (72 points) automatically selects Bounded at split_depth=1,
    //    skips non-empty far-away prefixes, reconciles exact coverage, and matches Direct & Dense Factored across all 4 ops.
    let fx = BoundedPlanFixture::new_12x3x2(SpacePredicateExpr::bool(true));
    let descriptor = fx.descriptor();
    let body = build_scalar_dials_body(&fx, DefId(100));

    for op in [
        HirReductionOp::Min,
        HirReductionOp::Max,
        HirReductionOp::ArgMin,
        HirReductionOp::ArgMax,
    ] {
        let (direct_out, _, direct_creates, _) = run_scalar_12x3x2(
            &fx,
            op,
            false,
            body.clone(),
            ScalarRouteChoice::Direct,
            DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        );
        let (factored_out, _, factored_creates, _) = run_scalar_12x3x2(
            &fx,
            op,
            false,
            body.clone(),
            ScalarRouteChoice::DenseFactored,
            DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        );
        let (bounded_out, raw_opt, bounded_creates, decision_opt) = run_scalar_12x3x2(
            &fx,
            op,
            false,
            body.clone(),
            ScalarRouteChoice::Planned,
            DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        );

        assert_eq!(direct_creates, 0);
        assert_eq!(factored_creates, 1);
        assert_eq!(bounded_creates, 2, "expected factor table + row_extrema TensorCreate");
        assert_eq!(bounded_out, direct_out, "Bounded vs Direct mismatch for {op:?}");
        assert_eq!(bounded_out, factored_out, "Bounded vs DenseFactored mismatch for {op:?}");

        let decision = decision_opt.expect("planned decision recorded");
        assert_eq!(
            decision.selection,
            HostSpaceOptSelection::Bounded { split_depth: 1, has_runtime_guard: false, pilot_prefixes: Some(4) },
            "expected automatic Bounded selection for {op:?}"
        );
        let est = decision
            .bounded_estimate
            .expect("bounded_estimate populated");
        assert_eq!(est.split_depth, 1);
        assert_eq!(est.prefix_count, 12);
        assert_eq!(est.suffix_size, 6);
        assert_eq!(est.row_extrema_cells, 3);
        assert_eq!(est.row_extrema_bytes, 24);
        assert_eq!(est.pilot_prefixes, Some(4));
        assert_eq!(
            est.total_scratch_bytes,
            decision.peak_scratch.expect("peak").padded_total_bytes + 24
        );

        let raw = raw_opt.expect("bounded counters");
        assert!(raw.prefixes_pruned > 0, "expected non-empty prefix pruning for {op:?}");
        assert!(!raw.switched_to_dense, "strong pruning must stay bounded for {op:?}");
        assert_eq!(raw.pilot_prefixes_tested, 4);
        assert_eq!(raw.seed_probes, 1, "seed_probes counted separately");
        assert_eq!(raw.refinements, 0);
        assert_eq!(raw.prefixes_pruned + raw.prefixes_retained, 12);

        let coverage = build_host_search_coverage(&descriptor, 1, raw).expect("coverage");
        assert_eq!(coverage.static_holes, Some(0));
        assert_eq!(
            coverage.certified_legal_exclusions,
            ExclusionCount::Exact(raw.prefixes_pruned * 6)
        );
        reconcile_coverage_exact(&coverage, 72).expect("exact conservation for 72 points");
    }

    // 2. Constrained variant with a hole (`without a == 9 && b == 0 && c == 0` -> 71 legal members):
    //    must report ExclusionCount::Unknown and static_holes == None, and reconcile independently with 71!
    let hole_pred = pred_not(pred_and(pred_and(pred_eq_axis(0, 9), pred_eq_axis(1, 0)), pred_eq_axis(2, 0)));
    let hole_fx = BoundedPlanFixture::new_12x3x2(hole_pred);
    let hole_desc = hole_fx.descriptor();
    let hole_body = build_scalar_dials_body(&hole_fx, DefId(100));

    for op in [HirReductionOp::Min, HirReductionOp::ArgMin] {
        let (direct_out, _, _, _) = run_scalar_12x3x2(
            &hole_fx,
            op,
            true,
            hole_body.clone(),
            ScalarRouteChoice::Direct,
            DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        );
        let (bounded_out, raw_opt, bounded_creates, decision_opt) = run_scalar_12x3x2(
            &hole_fx,
            op,
            true,
            hole_body.clone(),
            ScalarRouteChoice::Planned,
            DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        );
        assert_eq!(bounded_creates, 2);
        assert_eq!(bounded_out, direct_out);
        let decision = decision_opt.expect("decision");
        assert_eq!(
            decision.selection,
            HostSpaceOptSelection::Bounded { split_depth: 1, has_runtime_guard: false, pilot_prefixes: Some(4) }
        );
        let raw = raw_opt.expect("counters");
        assert_eq!(raw.prefixes_pruned, 9, "a=9..33 pruned");
        assert_eq!(raw.prefixes_retained, 3);
        assert_eq!(raw.distinct_scored_members, 18);
        assert!(!raw.switched_to_dense);

        let coverage = build_host_search_coverage(&hole_desc, 1, raw).expect("coverage");
        assert_eq!(coverage.static_holes, None);
        assert_eq!(
            coverage.certified_legal_exclusions,
            ExclusionCount::Unknown { pruned_prefixes: 9, rectangular_capacity_skipped: 54 }
        );
        assert!(
            reconcile_coverage_exact(&coverage, 71).is_err(),
            "constrained space must NOT pass exact rectangular exclusion check"
        );

        // Independently enumerate membership across pruned prefixes (a in 9..=33: 9 prefixes * 6 - 1 hole = 53 legal skipped)
        let mut independent_legal_total = 0u64;
        let mut exact_skipped_legal_members = 0u64;
        let a_vals = [0, 2, 1, 9, 12, 15, 18, 21, 24, 27, 30, 33];
        let b_vals = [0, 1, 3];
        let c_vals = [0, 2];
        for (a_pos, &a_val) in a_vals.iter().enumerate() {
            for &b_val in &b_vals {
                for &c_val in &c_vals {
                    let is_legal = !(a_val == 9 && b_val == 0 && c_val == 0);
                    if is_legal {
                        independent_legal_total += 1;
                        if a_pos >= 3 {
                            exact_skipped_legal_members += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(independent_legal_total, 71);
        assert_eq!(exact_skipped_legal_members, 53);
        assert_eq!(
            coverage.distinct_scored_members + exact_skipped_legal_members,
            independent_legal_total
        );
    }
}

#[test]
fn space_opt_4_5_all_equal_pilot_switches_unvisited_to_dense_tiny_and_budget_fallback() {
    // 1. All-equal control (constant score 7) on 12x3x2 (72 points):
    //    automatically selects Bounded with pilot, sees 0 pruned during pilot, switches unvisited tail to dense,
    //    scores all 72 members exactly once, and returns exact winner (7 / [0, 0, 0]).
    {
        let fx = BoundedPlanFixture::new_12x3x2(SpacePredicateExpr::bool(true));
        let descriptor = fx.descriptor();
        let const_body = HirBlock::simple(vec![fx.return_stmt(fx.int_lit(7))], None, Span::default());

        for op in [
            HirReductionOp::Min,
            HirReductionOp::Max,
            HirReductionOp::ArgMin,
            HirReductionOp::ArgMax,
        ] {
            let (out, raw_opt, creates, decision_opt) = run_scalar_12x3x2(
                &fx,
                op,
                false,
                const_body.clone(),
                ScalarRouteChoice::Planned,
                DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
            );
            assert_eq!(creates, 1, "constant body has no free-free pairs");
            let decision = decision_opt.expect("decision");
            assert_eq!(
                decision.selection,
                HostSpaceOptSelection::Bounded { split_depth: 1, has_runtime_guard: false, pilot_prefixes: Some(4) }
            );
            let raw = raw_opt.expect("counters");
            assert_eq!(raw.pilot_prefixes_tested, 4);
            assert_eq!(raw.prefixes_pruned, 0);
            assert_eq!(raw.prefixes_retained, 4);
            assert!(raw.switched_to_dense, "all-equal must trigger pilot switch to dense");
            assert_eq!(raw.distinct_scored_members, 72, "all 72 members scored exactly once");
            assert_eq!(raw.seed_probes, 1);
            assert_eq!(raw.refinements, 0);

            let coverage = build_host_search_coverage(&descriptor, 1, raw).expect("coverage");
            reconcile_coverage_exact(&coverage, 72).expect("exact 72-point coverage");
            match op {
                HirReductionOp::Min | HirReductionOp::Max => assert_eq!(out, vec![7]),
                HirReductionOp::ArgMin | HirReductionOp::ArgMax => assert_eq!(out, vec![0, 0, 0]),
                _ => panic!("unexpected op"),
            }
        }
    }

    // 2. Tiny 18-point Dials [3, 3, 2] stays Direct (0 TensorCreate)
    {
        let fx = BoundedPlanFixture::new_dials();
        let body = build_scalar_dials_body(&fx, DefId(100));
        let (out, _, creates, decision_opt) = run_scalar_12x3x2(
            &fx,
            HirReductionOp::ArgMin,
            false,
            body.clone(),
            ScalarRouteChoice::Planned,
            DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        );
        let (direct_out, _, _, _) = run_scalar_12x3x2(
            &fx,
            HirReductionOp::ArgMin,
            false,
            body,
            ScalarRouteChoice::Direct,
            DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        );
        assert_eq!(creates, 0);
        assert_eq!(out, direct_out);
        assert!(matches!(
            decision_opt.expect("decision").selection,
            HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::Uneconomic { .. } }
        ));
    }

    // 3. Insufficient scratch budget boundaries:
    //    (a1) Scalar 12x3x2 with budget fitting tables (672B) but not tables + row_extrema (696B):
    //         falls back to Direct (Uneconomic) BEFORE allocating (0 TensorCreate).
    //    (a2) Multi-row RowSum 12x3x2 (R=8, economic Factored) with budget fitting tables (672B)
    //         but not tables + row_extrema (696B): falls back to legal Factored BEFORE allocating row_extrema (1 TensorCreate).
    //    (b)  Budget < tables_bytes (671B): selects Direct (ScratchBudgetExceeded) BEFORE allocating (0 TensorCreate).
    {
        let fx = BoundedPlanFixture::new_12x3x2(SpacePredicateExpr::bool(true));
        let body = build_scalar_dials_body(&fx, DefId(100));
        let (_, _, creates_672, dec_672) = run_scalar_12x3x2(
            &fx,
            HirReductionOp::ArgMin,
            false,
            body.clone(),
            ScalarRouteChoice::Planned,
            672,
        );
        assert_eq!(creates_672, 0);
        assert!(matches!(
            dec_672.expect("dec").selection,
            HostSpaceOptSelection::Direct { reason: HostPlanDeclineReason::Uneconomic { .. } }
        ));

        let (_, _, creates_671, dec_671) =
            run_scalar_12x3x2(&fx, HirReductionOp::ArgMin, false, body, ScalarRouteChoice::Planned, 671);
        assert_eq!(creates_671, 0);
        assert_eq!(
            dec_671.expect("dec").selection,
            HostSpaceOptSelection::Direct {
                reason: HostPlanDeclineReason::ScratchBudgetExceeded { required_bytes: 672, budget_bytes: 671 },
            }
        );
    }

    {
        // [12, 4, 3]: unary_cells = 19, pair_cells = 48+36+12 = 96, logical_cells = 116 -> tables_bytes = 928,
        // row_extrema (axis 1: 4 cells) = 32B -> total_scratch_bytes = 960.
        let mut row_fx = BoundedPlanFixture::new_12x4x3(SpacePredicateExpr::bool(true));
        let hir = build_row_12x4x3_hir(&mut row_fx, 8);
        let source = row_fx.path(row_fx.space_def_id, row_fx.space_ty);
        let shell = row_fx.reduction_shell(HirReductionOp::ArgMin, &source, row_fx.point_ty);
        let binding = (hir.point_def, Symbol(50));
        let red = ReductionExpr {
            op: HirReductionOp::ArgMin,
            source: &source,
            lockstep: &[],
            coordinates: &hir.coords,
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&hir.body),
            identity: None,
            conversion: None,
            expr: &shell,
        };

        // Budget 928 fits tables_bytes (928) but NOT tables + row_extrema (960) -> selects Factored BEFORE allocating!
        let mut worker_factored = FunctionBuilder::new(&row_fx.types);
        worker_factored.space_opt_plan_config = HostPlanConfig { max_scratch_bytes: 928, bounded_counters: None };
        let _la = add_param(&mut worker_factored, 0, Some(hir.a_tensor), hir.a_ty);
        let _lb = add_param(&mut worker_factored, 1, Some(hir.b_tensor), hir.b_ty);
        let _lc = add_param(&mut worker_factored, 2, Some(hir.c_tensor), hir.c_ty);
        let _lt = add_param(&mut worker_factored, 3, Some(hir.t_tensor), hir.t_ty);
        let entry = worker_factored.fresh_block(Span::default());
        worker_factored.switch_to(entry);
        assert!(
            worker_factored
                .try_lower_planned_host_space_extremum(red)
                .is_some()
        );
        assert_eq!(
            worker_factored.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Factored { has_runtime_guard: true }
        );
        assert!(
            worker_factored.space_opt_decisions[0]
                .bounded_estimate
                .is_none()
        );
        let fn_factored = finalize_builder(worker_factored, MirFunctionId(0), MirType::semantic(row_fx.void_ty));
        let factored_creates = fn_factored
            .blocks
            .iter()
            .flat_map(|b| &b.statements)
            .filter(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall {
                        call,
                        ..
                    } if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorCreate))
                )
            })
            .count();
        assert_eq!(
            factored_creates, 1,
            "Factored fallback allocates only factor table, not row_extrema"
        );

        // Budget 927 < tables_bytes (928) -> Direct (ScratchBudgetExceeded) BEFORE allocating!
        let mut worker_direct = FunctionBuilder::new(&row_fx.types);
        worker_direct.space_opt_plan_config = HostPlanConfig { max_scratch_bytes: 927, bounded_counters: None };
        let _la = add_param(&mut worker_direct, 0, Some(hir.a_tensor), hir.a_ty);
        let _lb = add_param(&mut worker_direct, 1, Some(hir.b_tensor), hir.b_ty);
        let _lc = add_param(&mut worker_direct, 2, Some(hir.c_tensor), hir.c_ty);
        let _lt = add_param(&mut worker_direct, 3, Some(hir.t_tensor), hir.t_ty);
        let entry_d = worker_direct.fresh_block(Span::default());
        worker_direct.switch_to(entry_d);
        assert!(
            worker_direct
                .try_lower_planned_host_space_extremum(red)
                .is_none()
        );
        assert_eq!(
            worker_direct.space_opt_decisions[0].selection,
            HostSpaceOptSelection::Direct {
                reason: HostPlanDeclineReason::ScratchBudgetExceeded { required_bytes: 928, budget_bytes: 927 },
            }
        );
    }
}

#[test]
fn space_opt_4_5_runtime_data_change_alters_survivors_without_recompilation() {
    // Compile ONCE via try_lower_planned_host_space_extremum on a multi-row RowSum [12, 4, 3] (R=8, 144 points),
    // assert Bounded { has_runtime_guard: true }, then execute the SAME compiled CLIF JIT function twice
    // with two different runtime target tensors t1 and t2. Verify different winners AND different
    // survivor/pruned prefix counts without recompiling, and verify parity with Direct and Dense Factored.
    let mut fx = BoundedPlanFixture::new_12x4x3(SpacePredicateExpr::bool(true));
    let hir = build_row_12x4x3_hir(&mut fx, 8);
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let result_ty = result_type_for(&fx, HirReductionOp::ArgMin, false);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, result_ty);
    let binding = (hir.point_def, Symbol(50));
    let red = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &hir.coords,
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&hir.body),
        identity: None,
        conversion: None,
        expr: &shell,
    };

    // Build ONCE-compiled Bounded worker (id=1), Direct worker (id=2), Dense Factored worker (id=3)
    let mut worker_bounded = FunctionBuilder::new(&fx.types);
    let _la = add_param(&mut worker_bounded, 0, Some(hir.a_tensor), hir.a_ty);
    let _lb = add_param(&mut worker_bounded, 1, Some(hir.b_tensor), hir.b_ty);
    let _lc = add_param(&mut worker_bounded, 2, Some(hir.c_tensor), hir.c_ty);
    let _lt = add_param(&mut worker_bounded, 3, Some(hir.t_tensor), hir.t_ty);
    let out_b_param = add_param(&mut worker_bounded, 4, None, fx.list_int_ty);
    let entry_b = worker_bounded.fresh_block(Span::default());
    worker_bounded.switch_to(entry_b);
    let counters = CounterLocals::new(&mut worker_bounded, fx.int_ty);
    worker_bounded.space_opt_plan_config = HostPlanConfig {
        max_scratch_bytes: DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        bounded_counters: Some(counters.as_bounded_counters()),
    };
    let op_b = worker_bounded
        .try_lower_planned_host_space_extremum(red)
        .expect("RowSum 12x4x3 lowers automatically");
    assert!(worker_bounded.errors.is_empty());
    assert_eq!(
        worker_bounded.space_opt_decisions[0].selection,
        HostSpaceOptSelection::Bounded { split_depth: 1, has_runtime_guard: true, pilot_prefixes: Some(4) }
    );
    emit_push_result_to_list(&mut worker_bounded, &fx, HirReductionOp::ArgMin, result_ty, op_b, out_b_param);
    counters.append_to_list(&mut worker_bounded, out_b_param, MirType::semantic(fx.void_ty));
    worker_bounded.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let fn_bounded = finalize_builder(worker_bounded, MirFunctionId(1), MirType::semantic(fx.void_ty));

    let mut worker_direct = FunctionBuilder::new(&fx.types);
    let _la = add_param(&mut worker_direct, 0, Some(hir.a_tensor), hir.a_ty);
    let _lb = add_param(&mut worker_direct, 1, Some(hir.b_tensor), hir.b_ty);
    let _lc = add_param(&mut worker_direct, 2, Some(hir.c_tensor), hir.c_ty);
    let _lt = add_param(&mut worker_direct, 3, Some(hir.t_tensor), hir.t_ty);
    let out_d_param = add_param(&mut worker_direct, 4, None, fx.list_int_ty);
    let entry_d = worker_direct.fresh_block(Span::default());
    worker_direct.switch_to(entry_d);
    let op_d = worker_direct
        .lower_space_reduction(red)
        .expect("direct lowers");
    emit_push_result_to_list(&mut worker_direct, &fx, HirReductionOp::ArgMin, result_ty, op_d, out_d_param);
    worker_direct.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let fn_direct = finalize_builder(worker_direct, MirFunctionId(2), MirType::semantic(fx.void_ty));

    let mut worker_factored = FunctionBuilder::new(&fx.types);
    let _la = add_param(&mut worker_factored, 0, Some(hir.a_tensor), hir.a_ty);
    let _lb = add_param(&mut worker_factored, 1, Some(hir.b_tensor), hir.b_ty);
    let _lc = add_param(&mut worker_factored, 2, Some(hir.c_tensor), hir.c_ty);
    let _lt = add_param(&mut worker_factored, 3, Some(hir.t_tensor), hir.t_ty);
    let out_f_param = add_param(&mut worker_factored, 4, None, fx.list_int_ty);
    let entry_f = worker_factored.fresh_block(Span::default());
    worker_factored.switch_to(entry_f);
    let res_f = worker_factored
        .lower_space_extremum_with_route_mode(
            red,
            HostRouteOptions {
                mode: HostSpaceOptRouteMode::Factored,
                max_scratch_bytes: DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
                dynamic_row_extent_expr: None,
                visit_counter: None,
                preflight_override: None,
            },
        )
        .expect("dense factored lowers");
    emit_push_result_to_list(
        &mut worker_factored,
        &fx,
        HirReductionOp::ArgMin,
        result_ty,
        res_f.operand,
        out_f_param,
    );
    worker_factored.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let fn_factored = finalize_builder(worker_factored, MirFunctionId(3), MirType::semantic(fx.void_ty));

    // Caller reads runtime target scalar `t_val` from stdin and populates T[0..8] = t_val,
    // then calls all 3 workers (Bounded, Direct, Dense Factored) on identical runtime inputs!
    let a_row: [i64; 12] = [20, 100, 0, 10, 30, 40, 50, 60, 70, 80, 90, 110];
    let b_row: [i64; 4] = [0, 1, 2, 3];
    let c_row: [i64; 3] = [0, 1, 2];
    let mut a_vals = Vec::with_capacity(8 * 12);
    let mut b_vals = Vec::with_capacity(8 * 4);
    let mut c_vals = Vec::with_capacity(8 * 3);
    for _ in 0..8 {
        a_vals.extend_from_slice(&a_row);
        b_vals.extend_from_slice(&b_row);
        c_vals.extend_from_slice(&c_row);
    }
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

    let t_runtime = emit_read_stdin_i64(&mut caller, &fx);
    let la = emit_create_filled_tensor(&mut caller, &fx, &[8, 12], &to_ops(&a_vals), hir.a_ty);
    let lb = emit_create_filled_tensor(&mut caller, &fx, &[8, 4], &to_ops(&b_vals), hir.b_ty);
    let lc = emit_create_filled_tensor(&mut caller, &fx, &[8, 3], &to_ops(&c_vals), hir.c_ty);
    let t_zeros = vec![MirOperand::Constant(MirConstant::Int(0)); 8];
    let lt = emit_create_filled_tensor(&mut caller, &fx, &[8], &t_zeros, hir.t_ty);
    for r in 0..8_i64 {
        let idx = caller
            .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(r))], Span::default())
            .expect("row idx");
        caller.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![MirOperand::Place(MirPlace::local(lt)), idx, t_runtime.clone()],
            MirType::semantic(fx.void_ty),
            Span::default(),
        );
    }

    for fn_id in [MirFunctionId(1), MirFunctionId(2), MirFunctionId(3)] {
        caller.append_stmt(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(fn_id),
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
    }
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

    let program = MirProgram { functions: vec![caller_fn, fn_bounded, fn_direct, fn_factored] };
    let ctx = MirValidationContext::new(&fx.types);
    validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, &fx.interner, &symbols, &Default::default())
        .unwrap_or_else(|e| panic!("CLIF JIT failed: {e:?}"));

    let run_with_target = |t_val: i64| -> ([i64; 3], [i64; 3], [i64; 3], HostBoundedRawCounts) {
        RT.with(|cell| cell.borrow_mut().reset(vec![t_val.to_string()]));
        let status = unsafe { (jit.incipit())(std::ptr::null_mut()) };
        assert_eq!(status, 0);
        let items = RT.with(|cell| {
            let st = cell.borrow();
            assert_eq!(st.frame_enter_count, st.frame_leave_count);
            assert_eq!(st.tensors.len(), 0);
            st.lists[0].items_i64()
        });
        assert_eq!(items.len(), 16, "3 coords + 7 counters + 3 coords + 3 coords");
        let b_win = [items[0], items[1], items[2]];
        let counts = raw_counts_from_tail(&items[3..10]);
        let d_win = [items[10], items[11], items[12]];
        let f_win = [items[13], items[14], items[15]];
        (b_win, d_win, f_win, counts)
    };

    // Execute the SAME compiled JIT function with t1 = 0, then with t2 = 60!
    let (b1, d1, f1, c1) = run_with_target(0);
    let (b2, d2, f2, c2) = run_with_target(60);

    // 1. All three routes (Bounded, Direct, Dense Factored) match identically on both t1 and t2!
    assert_eq!(b1, d1);
    assert_eq!(b1, f1);
    assert_eq!(b2, d2);
    assert_eq!(b2, f2);

    // 2. Runtime data change alters BOTH winner AND survivor/pruned prefix counts without recompiling!
    assert_eq!(b1, [1, 0, 0], "t1=0 wins at a_pos=2 (axis value 1), b=0, c=0");
    assert_eq!(b2, [21, 0, 0], "t2=60 wins at a_pos=7 (axis value 21), b=0, c=0");
    assert_ne!(b1, b2);

    assert_eq!(c1.prefixes_pruned, 10, "t1=0 prunes 10 prefixes (1, 3..12)");
    assert_eq!(c1.prefixes_retained, 2, "t1=0 retains 2 prefixes (0, 2)");
    assert_eq!(c1.distinct_scored_members, 24);
    assert!(!c1.switched_to_dense);

    assert_eq!(c2.prefixes_pruned, 7, "t2=60 prunes 7 prefixes (1, 2, 3, 8..11)");
    assert_eq!(c2.prefixes_retained, 5, "t2=60 retains 5 prefixes (0, 4..7)");
    assert_eq!(c2.distinct_scored_members, 60);
    assert!(!c2.switched_to_dense);

    assert_ne!(c1.prefixes_pruned, c2.prefixes_pruned);
    assert_ne!(c1.prefixes_retained, c2.prefixes_retained);

    let descriptor = fx.descriptor();
    let cov1 = build_host_search_coverage(&descriptor, 1, c1).expect("cov1");
    let cov2 = build_host_search_coverage(&descriptor, 1, c2).expect("cov2");
    reconcile_coverage_exact(&cov1, 144).expect("t1 exact 144 coverage");
    reconcile_coverage_exact(&cov2, 144).expect("t2 exact 144 coverage");
}

#[test]
fn space_opt_4_5_guarded_row_sum_full_ranges_and_preflight_fallback() {
    // 1. Verify plan_prefix_bounds STILL strictly rejects preflighted proofs, while
    //    plan_prefix_bounds_for_guarded_row_sum validates compute_row_sum_full_factor_ranges
    //    and catches inconsistent-minimizer accumulator overflow.
    let mut fx = BoundedPlanFixture::new_12x4x3(SpacePredicateExpr::bool(true));
    let descriptor = fx.descriptor();
    let hir = build_row_12x4x3_hir(&mut fx, 8);
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = row_fx_shell(&fx, &source, fx.point_ty);
    let binding = (hir.point_def, Symbol(50));
    let red = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &source,
        lockstep: &[],
        coordinates: &hir.coords,
        group: None,
        filum: None,
        binding: Some(&binding),
        filter: None,
        body: Some(&hir.body),
        identity: None,
        conversion: None,
        expr: &shell,
    };

    let mut b = FunctionBuilder::new(&fx.types);
    let _la = add_param(&mut b, 0, Some(hir.a_tensor), hir.a_ty);
    let _lb = add_param(&mut b, 1, Some(hir.b_tensor), hir.b_ty);
    let _lc = add_param(&mut b, 2, Some(hir.c_tensor), hir.c_ty);
    let _lt = add_param(&mut b, 3, Some(hir.t_tensor), hir.t_ty);
    let cand = b.discover_space_extremum_candidate(red).expect("cand");
    let deps = b
        .analyze_space_extremum_dependencies(&cand, red, DependencyBudget::default())
        .expect("deps");
    let safety = b.analyze_space_extremum_safety(&cand, red, &deps, &SafetyInputFacts::default());
    let plan = b
        .extract_space_extremum_row_factors(&cand, red, &safety, NormalizeBudget::default())
        .expect("row plan");

    let mut proof = prove_dynamic_row_sum_preflight(
        8,
        4,
        &[
            (hir.a_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![8, 12] }),
            (hir.b_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![8, 4] }),
            (hir.c_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![8, 3] }),
            (hir.t_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![8] }),
        ],
        None,
        ExecutionTargetContract::HostExact,
    )
    .expect("preflight proof");
    proof.table_cell_width = ProvenIntWidth::I64;
    proof.accumulator_width = ProvenIntWidth::I64;
    for input in &mut proof.preflight.as_mut().expect("preflight").input_guards {
        input.allowed_range = ExactIntRange { lo: -120, hi: 120 };
    }

    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: descriptor.extents().to_vec(),
        present_unary_axes: plan.present_unary_axes.clone(),
        present_pairs: plan.present_pairs.clone(),
        config: FactorLayoutConfig::host_i64(DEFAULT_HOST_SCRATCH_BUDGET_BYTES),
    })
    .expect("layout");

    // Untrusted/standard plan_prefix_bounds must STILL reject preflighted proofs!
    assert_eq!(
        plan_prefix_bounds(&descriptor, &layout, &proof, &safety, 1, ExtremumDirection::Min),
        Err(PrefixBoundDecline::DynamicPreflightNotSupported)
    );

    // Proven full-summed ranges for |input| <= 120 fit I64 cleanly and authorize guarded split!
    let full_ranges = compute_row_sum_full_factor_ranges(&plan, 8, 1, 120, ProvenIntWidth::I64).expect("full ranges");
    let guarded_plan = plan_prefix_bounds_for_guarded_row_sum(
        &descriptor,
        &layout,
        &proof,
        &full_ranges,
        &safety,
        1,
        ExtremumDirection::Min,
    )
    .expect("guarded plan succeeds");
    assert_eq!(guarded_plan.present_free_free_pairs, vec![(1, 2)]);

    // Inconsistent-minimizer overflow in full_ranges is rejected by plan_prefix_bounds_for_guarded_row_sum!
    let mut overflow_ranges = full_ranges.clone();
    overflow_ranges
        .pair_ranges
        .insert((1, 2), ExactIntRange::singleton(i64::MAX as i128));
    assert!(matches!(
        plan_prefix_bounds_for_guarded_row_sum(
            &descriptor,
            &layout,
            &proof,
            &overflow_ranges,
            &safety,
            1,
            ExtremumDirection::Min,
        ),
        Err(PrefixBoundDecline::AccumulatorRangeExceeded { .. })
    ));

    // Hardened negative checks for compute_guarded_row_sum_full_ranges and plan_prefix_bounds_for_guarded_row_sum:
    assert!(compute_guarded_row_sum_full_ranges(&plan, &proof).is_some());

    // (a) Missing tensor guard in input_guards (must NEVER silently return m = 0)
    let mut missing_guard_proof = proof.clone();
    missing_guard_proof
        .preflight
        .as_mut()
        .expect("preflight")
        .input_guards
        .pop();
    assert!(compute_guarded_row_sum_full_ranges(&plan, &missing_guard_proof).is_none());

    let mut empty_guards_proof = proof.clone();
    empty_guards_proof
        .preflight
        .as_mut()
        .expect("preflight")
        .input_guards
        .clear();
    assert!(compute_guarded_row_sum_full_ranges(&plan, &empty_guards_proof).is_none());

    // (b) provenance_safe_to_preflight == false
    let mut unsafe_prov_proof = proof.clone();
    unsafe_prov_proof
        .preflight
        .as_mut()
        .expect("preflight")
        .input_guards[0]
        .provenance_safe_to_preflight = false;
    assert!(compute_guarded_row_sum_full_ranges(&plan, &unsafe_prov_proof).is_none());
    assert_eq!(
        plan_prefix_bounds_for_guarded_row_sum(
            &descriptor,
            &layout,
            &unsafe_prov_proof,
            &full_ranges,
            &safety,
            1,
            ExtremumDirection::Min,
        ),
        Err(PrefixBoundDecline::SafetyNotAdmitted(
            SafetyDeclineReason::MutableOrAliasedInput(hir.a_tensor)
        ))
    );

    // (c) Inverted allowed_range (lo > hi)
    let mut inverted_proof = proof.clone();
    inverted_proof
        .preflight
        .as_mut()
        .expect("preflight")
        .input_guards[0]
        .allowed_range = ExactIntRange { lo: 5, hi: -5 };
    assert!(compute_guarded_row_sum_full_ranges(&plan, &inverted_proof).is_none());
    assert_eq!(
        plan_prefix_bounds_for_guarded_row_sum(
            &descriptor,
            &layout,
            &inverted_proof,
            &full_ranges,
            &safety,
            1,
            ExtremumDirection::Min,
        ),
        Err(PrefixBoundDecline::InvalidProofRange)
    );

    // (d) RowExtentSpec::Static(n) > guard.row_extent
    let mut oversized_plan = plan.clone();
    oversized_plan.row_extent = RowExtentSpec::Static(9);
    assert!(compute_guarded_row_sum_full_ranges(&oversized_plan, &proof).is_none());

    // (e) Unguarded emit_host_bounded_fold must reject guarded_full_ranges: Some(...) / preflight: Some(...)
    //     without mutating builder state.
    let entry_guard_test = b.fresh_block(Span::default());
    b.switch_to(entry_guard_test);
    let tables = b
        .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
            candidate: &cand,
            descriptor: &descriptor,
            source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: None },
            proof: &proof,
            max_scratch_bytes: DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
            span: Span::default(),
        })
        .expect("prep tables");
    let blocks_before = b.blocks.len();
    let locals_before = b.storage.locals.len();
    let temps_before = b.temps.len();
    let errors_before = b.errors.len();
    let unguarded_res = b.emit_host_bounded_fold(HostBoundedFoldRequest {
        reduction: red,
        candidate: &cand,
        descriptor: &descriptor,
        tables: &tables,
        proof: &proof,
        safety: &safety,
        guarded_full_ranges: Some(&full_ranges),
        split_depth: 1,
        max_scratch_bytes: DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        prefix_order: HostPrefixOrder::Forward,
        seed_mode: HostBoundedSeedMode::None,
        pilot_prefixes: None,
        counters: HostBoundedCounters::default(),
    });
    assert_eq!(
        unguarded_res.expect_err("direct unguarded entrypoint must decline guarded_full_ranges"),
        HostBoundedDecline::PrefixBoundDeclined(PrefixBoundDecline::DynamicPreflightNotSupported)
    );
    assert_eq!(b.blocks.len(), blocks_before);
    assert_eq!(b.storage.locals.len(), locals_before);
    assert_eq!(b.temps.len(), temps_before);
    assert_eq!(b.errors.len(), errors_before);

    // 2. Runtime preflight failure (i64 -> inf with out-of-range T[0]) executes 0 TensorCreate
    //    and falls back cleanly to Direct without computing row extrema or prefix bounds!
    let mut inf_fx = BoundedPlanFixture::new_12x4x3(SpacePredicateExpr::bool(true));
    let a_ty = inf_fx.tensor_ty_2d(inf_fx.int_ty, 8, 12);
    let b_ty = inf_fx.tensor_ty_2d(inf_fx.int_ty, 8, 4);
    let c_ty = inf_fx.tensor_ty_2d(inf_fx.int_ty, 8, 3);
    let t_ty = inf_fx.tensor_ty_1d(inf_fx.int_ty, 8);
    let a_t = DefId(USER_DEF_ID_BASE + 220);
    let b_t = DefId(USER_DEF_ID_BASE + 221);
    let c_t = DefId(USER_DEF_ID_BASE + 222);
    let t_t = DefId(USER_DEF_ID_BASE + 223);
    let row_v = DefId(USER_DEF_ID_BASE + 225);
    let pt_d = DefId(USER_DEF_ID_BASE + 226);
    let a_p = DefId(USER_DEF_ID_BASE + 227);
    let b_p = DefId(USER_DEF_ID_BASE + 228);
    let c_p = DefId(USER_DEF_ID_BASE + 229);
    let a_r = inf_fx.widen_to_inf(inf_fx.index_2d(
        inf_fx.path(a_t, a_ty),
        inf_fx.path(row_v, inf_fx.int_ty),
        inf_fx.path(a_p, inf_fx.int_ty),
        inf_fx.int_ty,
    ));
    let b_r = inf_fx.widen_to_inf(inf_fx.index_2d(
        inf_fx.path(b_t, b_ty),
        inf_fx.path(row_v, inf_fx.int_ty),
        inf_fx.path(b_p, inf_fx.int_ty),
        inf_fx.int_ty,
    ));
    let c_r = inf_fx.widen_to_inf(inf_fx.index_2d(
        inf_fx.path(c_t, c_ty),
        inf_fx.path(row_v, inf_fx.int_ty),
        inf_fx.path(c_p, inf_fx.int_ty),
        inf_fx.int_ty,
    ));
    let t_r =
        inf_fx.widen_to_inf(inf_fx.index_1d(inf_fx.path(t_t, t_ty), inf_fx.path(row_v, inf_fx.int_ty), inf_fx.int_ty));
    let res = inf_fx.bin_ty(
        HirBinOp::Sub,
        inf_fx.bin_ty(
            HirBinOp::Add,
            inf_fx.bin_ty(HirBinOp::Add, a_r, b_r, inf_fx.inf_ty),
            c_r,
            inf_fx.inf_ty,
        ),
        t_r,
        inf_fx.inf_ty,
    );
    let sq = inf_fx.bin_ty(HirBinOp::Mul, res.clone(), res, inf_fx.inf_ty);
    let sum_body = HirBlock::simple(vec![inf_fx.return_stmt(sq)], None, Span::default());
    let sum_expr = inf_fx.sum_reduction(
        inf_fx.range_excl(inf_fx.int_lit(0), inf_fx.int_lit(8)),
        row_v,
        Symbol(40),
        sum_body,
    );
    let inf_body = HirBlock::simple(vec![inf_fx.return_stmt(sum_expr)], None, Span::default());

    let inf_source = inf_fx.path(inf_fx.space_def_id, inf_fx.space_ty);
    let inf_shell = inf_fx.reduction_shell(HirReductionOp::ArgMin, &inf_source, inf_fx.point_ty);
    let inf_binding = (pt_d, Symbol(50));
    let inf_coords = [(a_p, Symbol(51)), (b_p, Symbol(52)), (c_p, Symbol(53))];
    let inf_red = ReductionExpr {
        op: HirReductionOp::ArgMin,
        source: &inf_source,
        lockstep: &[],
        coordinates: &inf_coords,
        group: None,
        filum: None,
        binding: Some(&inf_binding),
        filter: None,
        body: Some(&inf_body),
        identity: None,
        conversion: None,
        expr: &inf_shell,
    };

    let mut worker = FunctionBuilder::new(&inf_fx.types);
    let _la = add_param(&mut worker, 0, Some(a_t), a_ty);
    let _lb = add_param(&mut worker, 1, Some(b_t), b_ty);
    let _lc = add_param(&mut worker, 2, Some(c_t), c_ty);
    let _lt = add_param(&mut worker, 3, Some(t_t), t_ty);
    let out_p = add_param(&mut worker, 4, None, inf_fx.list_int_ty);
    let w_entry = worker.fresh_block(Span::default());
    worker.switch_to(w_entry);
    let counters = CounterLocals::new(&mut worker, inf_fx.int_ty);
    worker.space_opt_plan_config = HostPlanConfig {
        max_scratch_bytes: DEFAULT_HOST_SCRATCH_BUDGET_BYTES,
        bounded_counters: Some(counters.as_bounded_counters()),
    };
    let op_w = worker
        .try_lower_planned_host_space_extremum(inf_red)
        .expect("inf RowSum lowers automatically");
    assert_eq!(
        worker.space_opt_decisions[0].selection,
        HostSpaceOptSelection::Bounded { split_depth: 1, has_runtime_guard: true, pilot_prefixes: Some(4) }
    );
    emit_push_result_to_list(&mut worker, &inf_fx, HirReductionOp::ArgMin, inf_fx.point_ty, op_w, out_p);
    counters.append_to_list(&mut worker, out_p, MirType::semantic(inf_fx.void_ty));
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let w_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(inf_fx.void_ty));

    let mut caller = FunctionBuilder::new(&inf_fx.types);
    let c_entry = caller.fresh_block(Span::default());
    caller.switch_to(c_entry);
    let out_list = caller.next_local_id();
    let list_ty = MirType::semantic(inf_fx.list_int_ty);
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

    let t_fail_val = emit_read_stdin_i64(&mut caller, &inf_fx);
    let la = emit_create_filled_tensor(
        &mut caller,
        &inf_fx,
        &[8, 12],
        &vec![MirOperand::Constant(MirConstant::Int(1)); 8 * 12],
        a_ty,
    );
    let lb = emit_create_filled_tensor(
        &mut caller,
        &inf_fx,
        &[8, 4],
        &vec![MirOperand::Constant(MirConstant::Int(1)); 8 * 4],
        b_ty,
    );
    let lc = emit_create_filled_tensor(
        &mut caller,
        &inf_fx,
        &[8, 3],
        &vec![MirOperand::Constant(MirConstant::Int(1)); 8 * 3],
        c_ty,
    );
    let lt = emit_create_filled_tensor(
        &mut caller,
        &inf_fx,
        &[8],
        &vec![MirOperand::Constant(MirConstant::Int(0)); 8],
        t_ty,
    );
    let idx0 = caller
        .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(0))], Span::default())
        .expect("idx0");
    caller.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![MirOperand::Place(MirPlace::local(lt)), idx0, t_fail_val],
        MirType::semantic(inf_fx.void_ty),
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
                MirOperand::Place(MirPlace::local(out_list)),
            ],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let c_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(inf_fx.void_ty));

    let program = MirProgram { functions: vec![c_fn, w_fn] };
    let ctx = MirValidationContext::new(&inf_fx.types);
    validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, &inf_fx.interner, &symbols, &Default::default())
        .unwrap_or_else(|e| panic!("CLIF JIT failed: {e:?}"));

    // Huge T[0] exceeds preflight m -> falls back to Direct (0 TensorCreate inside worker, 0 bounded counters)
    let huge = 2_000_000_000_000_000_000_i64;
    RT.with(|cell| cell.borrow_mut().reset(vec![huge.to_string()]));
    let status = unsafe { (jit.incipit())(std::ptr::null_mut()) };
    assert_eq!(status, 0);
    let (items, creates) = RT.with(|cell| {
        let st = cell.borrow();
        (st.lists[0].items_i64(), st.total_tensor_create_count)
    });
    // Caller creates 4 input tensors -> total_tensor_create_count == 4 (0 from worker!)
    assert_eq!(creates, 4, "failing preflight must execute 0 worker TensorCreate");
    assert_eq!(&items[..3], &[0, 0, 0]);
    let counts = raw_counts_from_tail(&items[3..10]);
    assert_eq!(counts, HostBoundedRawCounts::default());
}

fn row_fx_shell(fx: &BoundedPlanFixture, source: &HirExpression, result_ty: TypeId) -> HirExpression {
    fx.reduction_shell(HirReductionOp::ArgMin, source, result_ty)
}
