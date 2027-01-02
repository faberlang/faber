use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::normalize::NormalizeBudget;
use crate::lower::control::reduction::space_opt::range_proof::{
    DynamicInputBounds, DynamicPreflightGuard, ExactIntRange, ExecutionTargetContract, IntegerRangeProof,
    ProvenIntWidth, prove_dynamic_row_sum_preflight, prove_normalized_quadratic_ranges,
};
use crate::lower::control::reduction::space_opt::row_factors::{EvalTensorInput, EvaluatedFactorTables};
use crate::lower::control::reduction::space_opt::safety::{InputStability, SafetyInputFacts, SpaceSafetyReport};
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::{LocalBinding, MirLocalDecl, MirParam, MirParamMode};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirRangeKind, HirRangeStepFact,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregateFields, MirAggregateKind, MirBinOp, MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirOptionUnwrapMode, MirPlace, MirProgram, MirStatementKind,
    MirTerminatorKind, MirType, MirValidationContext, MirValueKind, ValidatedMir, validate_program,
};
use radix_mir_clif::abi;
use radix_types::{
    IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateExpr, SpaceRef, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ffi::c_void;

// ============================================================================
// In-process CLIF JIT runtime with root-frame tracking & wide-limb support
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

struct JitList {
    items: Vec<i64>,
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
    texts: Vec<Box<[u64]>>,
    stdin_queue: VecDeque<String>,
    frame_enter_count: usize,
    frame_leave_count: usize,
    tensor_create_count: usize,
    worker_frame_depth: Option<usize>,
    tensors_at_worker_enter: usize,
    worker_tensor_create_count: usize,
    max_live_tensors: usize,
    live_tensors_after_worker_leave: usize,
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
            texts: Vec::new(),
            stdin_queue: VecDeque::new(),
            frame_enter_count: 0,
            frame_leave_count: 0,
            tensor_create_count: 0,
            worker_frame_depth: None,
            tensors_at_worker_enter: 0,
            worker_tensor_create_count: 0,
            max_live_tensors: 0,
            live_tensors_after_worker_leave: 0,
            parse_status: 0,
            wide_hi: 0,
        }
    }
}

impl RuntimeState {
    fn reset(&mut self, inputs: Vec<String>) {
        // Free any leftover frame allocations before resetting.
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
        let mut list = Box::new(JitList { items: Vec::new() });
        let ptr = (&raw mut *list).cast::<c_void>();
        st.lists.push(list);
        ptr
    })
}

unsafe extern "C" fn rt_list_push(_: *const c_void, list: *mut c_void, _tag: i32, bits: i64) {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let list_ref = unsafe { &mut *list.cast::<JitList>() };
        list_ref.items.push(bits);
        // Record appends to the first/observed list or track all pushed values?
        // In our tests, only the output collector list receives `Append` calls (`LIST_PUSH`).
        // Index lists created by `scan_index_list` use `TENSOR_GET_COORDS` / `TENSOR_SET_COORDS`
        // or are consumed by `TENSOR_CREATE`! Wait: `TENSOR_CREATE` shape list uses `LIST_PUSH`!
        // So we read `observed_outputs` directly from the returned/tagged list or via `JitList`!
        let _ = &mut st;
    });
}

unsafe extern "C" fn rt_list_len(_: *const c_void, list: *mut c_void) -> i64 {
    let list_ref = unsafe { &*list.cast::<JitList>() };
    i64::try_from(list_ref.items.len()).unwrap_or(0)
}

unsafe extern "C" fn rt_list_get(_: *const c_void, list: *mut c_void, index: i64) -> i64 {
    let list_ref = unsafe { &*list.cast::<JitList>() };
    let idx = usize::try_from(index).unwrap_or(0);
    list_ref.items[idx]
}

unsafe extern "C" fn rt_list_get_opt(_: *const c_void, list: *mut c_void, index: i64) -> *const u8 {
    let list_ref = unsafe { &*list.cast::<JitList>() };
    let Ok(idx) = usize::try_from(index) else {
        return std::ptr::null();
    };
    let Some(&bits) = list_ref.items.get(idx) else {
        return std::ptr::null();
    };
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
        let mut list = Box::new(JitList { items: shape });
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
            st.tensors_at_worker_enter = st.tensors.len();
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
            st.live_tensors_after_worker_leave = st.tensors.len();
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
        st.max_live_tensors = st.max_live_tensors.max(st.tensors.len());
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
        st.tensor_create_count += 1;
        if st.worker_frame_depth.is_some() {
            st.worker_tensor_create_count += 1;
        }
        let shape = unsafe { &*shape_list.cast::<JitList>() }.items.clone();
        let mut total = 1usize;
        for &d in &shape {
            let du = usize::try_from(d).expect("negative tensor shape dimension");
            total = total.checked_mul(du).expect("tensor size overflow");
        }
        let handle = st.next_tensor_id;
        st.next_tensor_id += 1;
        st.tensors
            .insert(handle, JitTensor { shape, data: vec![fill_bits; total] });
        st.max_live_tensors = st.max_live_tensors.max(st.tensors.len());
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
    let coords = unsafe { &*index_list.cast::<JitList>() }.items.clone();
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
    let coords = unsafe { &*index_list.cast::<JitList>() }.items.clone();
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

// Output observer hook via SERMO_SEND(handle, tag, bits) or dedicated list capture.
// We use `LIST_LEN` / `SERMO_OPEN` / `SERMO_SEND`? Even simpler: `SERMO_SEND` with `TAG_INT`
// pushes directly into `RT.observed_outputs`! Let's check: or we pass an `Array<int>` and
// `SERMO_SEND` isn't even needed if we read `RT.lists` — wait: `SERMO_OPEN` + `SERMO_SEND`
// or `PRINT`? Actually, `SERMO_OPEN` + `SERMO_SEND` is even cleaner OR `rt_list_push`!
// Wait: in `rt_list_push`, `TENSOR_CREATE` shape list ALSO calls `LIST_PUSH`!
// Whereas if our worker prints/records via `MirIntrinsic::Channel` (`SERMO_SEND`), or if we
// inspect the return value of `MirFunctionId(0)` or `LIST_GET` on `out_cells` inside the JIT
// or read `RT.lists.last()`! Wait: `MirFunctionId(0)` constructs `out_cells = []` AFTER all
// `TENSOR_CREATE` calls (or `out_cells` is `JitList` #0 created first in `MirFunctionId(0)`),
// AND even better: `MirIntrinsic::ChannelOpen` / `Channel` (`Sermo`) records ONLY our observed
// outputs! Let's check: OR we just pass `out_cells` as the FIRST `LIST_NEW` in `MirFunctionId(0)`
// and read `st.lists[out_idx].items`! Wait — if `out_cells` is created first in `MirFunctionId(0)`,
// we know its exact `JitList` index (`0`)! Even simpler: create `out_cells` via
// `Construct(Array)` at the very start of `MirFunctionId(0)`, so `st.lists[0].items` contains
// ONLY the exact values pushed into `out_cells`!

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
        (abi::WIDE_HI.name, rt_wide_hi as *const u8),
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

struct PrepFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    int_ty: TypeId,
    inf_ty: TypeId,
    bool_ty: TypeId,
    void_ty: TypeId,
    string_ty: TypeId,
    opt_string_ty: TypeId,
    i128_ty: TypeId,
    mod_i64_ty: TypeId,
    list_int_ty: TypeId,
    tensor_2x3_ty: TypeId,
    tensor_2x2_ty: TypeId,
    tensor_2_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl PrepFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        ensure_host_scratch_types(&mut types);
        let int_ty = types.primitive(Primitive::Int);
        let inf_ty = types.sized_numeric(Primitive::Int, NumericWidth::Inf);
        let bool_ty = types.primitive(Primitive::Bool);
        let void_ty = types.primitive(Primitive::Void);
        let string_ty = types.primitive(Primitive::String);
        let opt_string_ty = types.option(string_ty);
        let i128_ty = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
        let mod_i64_ty = types.intern(Type::ModularWord(NumericWidth::I64));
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
        let a_sym = Symbol(10);
        let b_sym = Symbol(11);
        let c_sym = Symbol(12);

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
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(2),
                        SpaceAxisValue::Int(1),
                    ]),
                    extent: d3,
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
            predicate: SpacePredicateExpr::bool(true),
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));

        Self {
            types,
            space_def_id,
            space_ty,
            point_ty,
            int_ty,
            inf_ty,
            bool_ty,
            void_ty,
            string_ty,
            opt_string_ty,
            i128_ty,
            mod_i64_ty,
            list_int_ty,
            tensor_2x3_ty,
            tensor_2x2_ty,
            tensor_2_ty,
            a_sym,
            b_sym,
            c_sym,
            next_hir_id: Cell::new(3000),
        }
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

    fn tuple_expr(&self, elems: Vec<HirExpression>) -> HirExpression {
        self.expr(HirExpressionKind::Tuple(elems, None), Some(self.int_ty))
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
        let tuple = self.tuple_expr(vec![idx0, idx1]);
        self.expr(HirExpressionKind::Index(Box::new(base), Box::new(tuple)), Some(elem_ty))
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

fn emit_read_stdin_i64(builder: &mut FunctionBuilder<'_>, fx: &PrepFixture) -> MirOperand {
    let span = Span::default();
    let opt_str = builder.runtime_call_value(MirIntrinsic::ReadAll, vec![], MirType::semantic(fx.opt_string_ty), span);
    let str_val = builder.assign_temp(
        MirValueKind::Option(radix_mir::MirOptionOp::Unwrap { value: opt_str, mode: MirOptionUnwrapMode::Assume }),
        MirType::semantic(fx.string_ty),
        span,
    );
    builder.runtime_call_value(
        MirIntrinsic::Convert(radix_mir::MirConversion {
            store: None,
            flavor: radix_mir::MirConversionFlavor::Runtime,
            source_ty: MirType::semantic(fx.string_ty),
            target_ty: MirType::semantic(fx.int_ty),
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        }),
        vec![str_val],
        MirType::semantic(fx.int_ty),
        span,
    )
}

fn emit_create_filled_2d_tensor(
    builder: &mut FunctionBuilder<'_>,
    fx: &PrepFixture,
    rows: usize,
    cols: usize,
    values: &[i64],
    tensor_ty: TypeId,
) -> MirLocalId {
    let span = Span::default();
    let mir_ty = MirType::semantic(tensor_ty);
    let void_ty = MirType::semantic(fx.void_ty);
    let seed = builder.construct_temp(MirAggregateKind::Tensor, MirAggregateFields::Ordered(Vec::new()), mir_ty, span);
    let shape = builder
        .scan_index_list(
            vec![
                MirOperand::Constant(MirConstant::Int(rows as i64)),
                MirOperand::Constant(MirConstant::Int(cols as i64)),
            ],
            span,
        )
        .expect("shape list");
    let created = builder.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
        vec![seed, MirOperand::Constant(MirConstant::Int(0)), shape],
        mir_ty,
        span,
    );
    let local = builder.next_local_id();
    builder
        .storage
        .locals
        .push(MirLocalDecl { id: local, name: None, ty: mir_ty, mutable: false, span });
    builder.assign(MirPlace::local(local), created, mir_ty, span);
    for r in 0..rows {
        for c in 0..cols {
            let idx = builder
                .scan_index_list(
                    vec![
                        MirOperand::Constant(MirConstant::Int(r as i64)),
                        MirOperand::Constant(MirConstant::Int(c as i64)),
                    ],
                    span,
                )
                .expect("coord list");
            builder.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    MirOperand::Place(MirPlace::local(local)),
                    idx,
                    MirOperand::Constant(MirConstant::Int(values[r * cols + c])),
                ],
                void_ty,
                span,
            );
        }
    }
    local
}

fn emit_inspect_prepared_cells_to_list(
    builder: &mut FunctionBuilder<'_>,
    tables: &PreparedHostFactorTables,
    out_list: MirLocalId,
    fx: &PrepFixture,
) {
    let span = Span::default();
    let void_ty = MirType::semantic(fx.void_ty);
    let bool_ty = MirType::semantic(fx.bool_ty);
    let int_ty = MirType::semantic(fx.int_ty);

    // First push ready flag (1 or 0).
    let ready_block = builder.fresh_block(span);
    let not_ready_block = builder.fresh_block(span);
    let done_block = builder.fresh_block(span);
    builder.terminate_current(
        MirTerminatorKind::Branch {
            condition: MirOperand::Place(MirPlace::local(tables.ready_local)),
            then_block: ready_block,
            else_block: not_ready_block,
        },
        span,
    );

    builder.switch_to(not_ready_block);
    append_list_i64(builder, out_list, MirOperand::Constant(MirConstant::Int(0)), void_ty);
    builder.terminate_current(MirTerminatorKind::Goto(done_block), span);

    builder.switch_to(ready_block);
    append_list_i64(builder, out_list, MirOperand::Constant(MirConstant::Int(1)), void_ty);
    let cell_count = i64::try_from(tables.layout.logical_cell_count).expect("cell count");
    for cell_idx in 0..cell_count {
        let val = builder
            .emit_read_factor_cell(tables, MirOperand::Constant(MirConstant::Int(cell_idx)), span)
            .expect("read factor cell");
        if tables.accumulator_width == ProvenIntWidth::I128 {
            // Split i128 into (lo, hi) words for observation in `out_list`.
            let i128_ty = MirType::semantic(fx.i128_ty);
            let val_tmp = builder.assign_temp(MirValueKind::Operand(val), i128_ty, span);
            let lo_mod = builder.runtime_call_value(
                MirIntrinsic::Convert(radix_mir::MirConversion {
                    store: None,
                    flavor: radix_mir::MirConversionFlavor::Runtime,
                    source_ty: i128_ty,
                    target_ty: MirType::semantic(fx.mod_i64_ty),
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![val_tmp.clone()],
                MirType::semantic(fx.mod_i64_ty),
                span,
            );
            let lo_i64 = builder.runtime_call_value(
                MirIntrinsic::Convert(radix_mir::MirConversion {
                    store: None,
                    flavor: radix_mir::MirConversionFlavor::Runtime,
                    source_ty: MirType::semantic(fx.mod_i64_ty),
                    target_ty: int_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![lo_mod],
                int_ty,
                span,
            );
            let shifted = builder.binary_temp(
                MirBinOp::Shr,
                val_tmp,
                MirOperand::Constant(MirConstant::Int(64)),
                i128_ty,
                span,
            );
            let hi_i64 = builder.runtime_call_value(
                MirIntrinsic::Convert(radix_mir::MirConversion {
                    store: None,
                    flavor: radix_mir::MirConversionFlavor::Runtime,
                    source_ty: i128_ty,
                    target_ty: int_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![shifted],
                int_ty,
                span,
            );
            append_list_i64(builder, out_list, lo_i64, void_ty);
            append_list_i64(builder, out_list, hi_i64, void_ty);
        } else {
            append_list_i64(builder, out_list, val, void_ty);
        }
    }
    let _ = bool_ty;
    builder.terminate_current(MirTerminatorKind::Goto(done_block), span);
    builder.switch_to(done_block);
}

fn emit_reconstruct_all_dials_scores(
    builder: &mut FunctionBuilder<'_>,
    tables: &PreparedHostFactorTables,
    out_list: MirLocalId,
    fx: &PrepFixture,
) {
    let span = Span::default();
    let void_ty = MirType::semantic(fx.void_ty);
    let int_ty = MirType::semantic(fx.int_ty);

    let ready_block = builder.fresh_block(span);
    let done_block = builder.fresh_block(span);
    builder.terminate_current(
        MirTerminatorKind::Branch {
            condition: MirOperand::Place(MirPlace::local(tables.ready_local)),
            then_block: ready_block,
            else_block: done_block,
        },
        span,
    );
    builder.switch_to(ready_block);
    for pa in 0..3_i64 {
        for pb in 0..3_i64 {
            for pc in 0..2_i64 {
                let c = builder
                    .emit_read_constant_factor(tables, span)
                    .expect("const factor");
                let ua = builder
                    .emit_read_unary_factor(tables, 0, MirOperand::Constant(MirConstant::Int(pa)), span)
                    .expect("ua");
                let ub = builder
                    .emit_read_unary_factor(tables, 1, MirOperand::Constant(MirConstant::Int(pb)), span)
                    .expect("ub");
                let uc = builder
                    .emit_read_unary_factor(tables, 2, MirOperand::Constant(MirConstant::Int(pc)), span)
                    .expect("uc");
                let pab = builder
                    .emit_read_pair_factor(
                        tables,
                        0,
                        1,
                        MirOperand::Constant(MirConstant::Int(pa)),
                        MirOperand::Constant(MirConstant::Int(pb)),
                        span,
                    )
                    .expect("pab");
                // Also verify transposed pair read (1, 0) equals (0, 1) on (0, 0, 0) below in Rust assertions.
                let pac = builder
                    .emit_read_pair_factor(
                        tables,
                        0,
                        2,
                        MirOperand::Constant(MirConstant::Int(pa)),
                        MirOperand::Constant(MirConstant::Int(pc)),
                        span,
                    )
                    .expect("pac");
                let pbc = builder
                    .emit_read_pair_factor(
                        tables,
                        2,
                        1, // test transposed order!
                        MirOperand::Constant(MirConstant::Int(pc)),
                        MirOperand::Constant(MirConstant::Int(pb)),
                        span,
                    )
                    .expect("pbc");

                let mut total = builder.binary_temp(MirBinOp::Add, c, ua, int_ty, span);
                total = builder.binary_temp(MirBinOp::Add, total, ub, int_ty, span);
                total = builder.binary_temp(MirBinOp::Add, total, uc, int_ty, span);
                total = builder.binary_temp(MirBinOp::Add, total, pab, int_ty, span);
                total = builder.binary_temp(MirBinOp::Add, total, pac, int_ty, span);
                total = builder.binary_temp(MirBinOp::Add, total, pbc, int_ty, span);
                append_list_i64(builder, out_list, total, void_ty);
            }
        }
    }
    builder.terminate_current(MirTerminatorKind::Goto(done_block), span);
    builder.switch_to(done_block);
}

fn compile_and_run(program: MirProgram, types: &TypeTable, inputs: Vec<String>) -> Vec<i64> {
    let interner = Interner::new();
    let ctx = MirValidationContext::new(types);
    validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, &interner, &symbols, &Default::default())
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
        st.lists[0].items.clone()
    })
}

fn build_dials_scalar_phase2(fx: &PrepFixture) -> (SpaceExtremumCandidate, NormalizedQuadratic, IntegerRangeProof) {
    let point_def = DefId(100);
    let binding = (point_def, Symbol(100));
    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);

    let a = fx.point_field(point_def, fx.a_sym);
    let b = fx.point_field(point_def, fx.b_sym);
    let c = fx.point_field(point_def, fx.c_sym);

    // u = a + b + c - 4
    let u = fx.bin(
        HirBinOp::Sub,
        fx.bin(HirBinOp::Add, fx.bin(HirBinOp::Add, a.clone(), b.clone()), c.clone()),
        fx.int_lit(4),
    );
    // v = 2*a - b + 2*c - 1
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
    let body = HirBlock::simple(vec![fx.return_stmt(score)], None, Span::default());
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

    let builder = FunctionBuilder::new(&fx.types);
    let descriptor = fx.descriptor();
    let candidate = builder
        .discover_space_extremum_candidate(red)
        .expect("candidate");
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, red, DependencyBudget::default())
        .expect("deps");
    let safety = builder.analyze_space_extremum_safety(&candidate, red, &deps, &SafetyInputFacts::default());
    let normalized = builder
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
    (candidate, normalized, proof)
}

#[allow(clippy::type_complexity)]
fn build_dials_row_phase2(
    fx: &PrepFixture,
    dynamic_extent: bool,
) -> (
    SpaceExtremumCandidate,
    RowFactorPlan,
    IntegerRangeProof,
    DefId,
    DefId,
    DefId,
    DefId,
    Option<HirExpression>,
    SpaceSafetyReport,
) {
    let a_tensor = DefId(USER_DEF_ID_BASE + 20);
    let b_tensor = DefId(USER_DEF_ID_BASE + 21);
    let c_tensor = DefId(USER_DEF_ID_BASE + 22);
    let t_tensor = DefId(USER_DEF_ID_BASE + 23);
    let row_len_def = DefId(USER_DEF_ID_BASE + 24);
    let row_var = DefId(USER_DEF_ID_BASE + 25);
    let point_def = DefId(USER_DEF_ID_BASE + 26);

    let a_pos = DefId(USER_DEF_ID_BASE + 27);
    let b_pos = DefId(USER_DEF_ID_BASE + 28);
    let c_pos = DefId(USER_DEF_ID_BASE + 29);

    let a_ref = fx.index_2d(
        fx.path(a_tensor, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(a_pos, fx.int_ty),
        fx.inf_ty,
    );
    let b_ref = fx.index_2d(
        fx.path(b_tensor, fx.tensor_2x3_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(b_pos, fx.int_ty),
        fx.inf_ty,
    );
    let c_ref = fx.index_2d(
        fx.path(c_tensor, fx.tensor_2x2_ty),
        fx.path(row_var, fx.int_ty),
        fx.path(c_pos, fx.int_ty),
        fx.inf_ty,
    );
    let t_ref = fx.index_1d(fx.path(t_tensor, fx.tensor_2_ty), fx.path(row_var, fx.int_ty), fx.inf_ty);
    let res = fx.bin(
        HirBinOp::Sub,
        fx.bin(HirBinOp::Add, fx.bin(HirBinOp::Add, a_ref, b_ref), c_ref),
        t_ref,
    );
    let sq = fx.bin(HirBinOp::Mul, res.clone(), res);
    let sum_body = HirBlock::simple(vec![fx.return_stmt(sq)], None, Span::default());

    let dynamic_expr = if dynamic_extent {
        Some(fx.path(row_len_def, fx.int_ty))
    } else {
        None
    };
    let end_expr = dynamic_expr.clone().unwrap_or_else(|| fx.int_lit(2));
    let range = fx.range_excl(fx.int_lit(0), end_expr);
    let sum_expr = fx.sum_reduction(range, row_var, Symbol(40), sum_body);
    let outer_body = HirBlock::simple(vec![fx.return_stmt(sum_expr)], None, Span::default());

    let source = fx.path(fx.space_def_id, fx.space_ty);
    let shell = fx.reduction_shell(HirReductionOp::ArgMin, &source, fx.point_ty);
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
        body: Some(&outer_body),
        identity: None,
        conversion: None,
        expr: &shell,
    };

    let mut facts = SafetyInputFacts::default();
    if dynamic_extent {
        facts.row_var_extents.insert(row_var, 2);
    }
    for (id, extents) in [
        (a_tensor, vec![2, 3]),
        (b_tensor, vec![2, 3]),
        (c_tensor, vec![2, 2]),
        (t_tensor, vec![2]),
    ] {
        facts
            .input_stability
            .insert(id, InputStability::ProvenReadOnlyContainer { extents });
    }

    let builder = FunctionBuilder::new(&fx.types);
    let _descriptor = fx.descriptor();
    let candidate = builder
        .discover_space_extremum_candidate(red)
        .expect("candidate");
    let deps = builder
        .analyze_space_extremum_dependencies(&candidate, red, DependencyBudget::default())
        .expect("deps");
    let safety = builder.analyze_space_extremum_safety(&candidate, red, &deps, &facts);
    assert!(safety.can_reuse_under_mask(), "safety: {:?}", safety.legality);
    let plan = builder
        .extract_space_extremum_row_factors(&candidate, red, &safety, NormalizeBudget::default())
        .expect("row factor plan");

    let mut proof = prove_dynamic_row_sum_preflight(
        2,
        3,
        &[
            (a_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] }),
            (b_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 3] }),
            (c_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2, 2] }),
            (t_tensor, InputStability::ProvenReadOnlyContainer { extents: vec![2] }),
        ],
        None,
        ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 },
    )
    .expect("preflight proof");
    proof.authorized_target = ExecutionTargetContract::HostExact;

    (
        candidate,
        plan,
        proof,
        a_tensor,
        b_tensor,
        c_tensor,
        t_tensor,
        dynamic_expr,
        safety,
    )
}

fn flatten_phase2_scalar_cells(norm: &NormalizedQuadratic, layout: &FactorTableLayout) -> Vec<i64> {
    let mut cells = vec![0i64; usize::try_from(layout.logical_cell_count).expect("cells")];
    cells[usize::try_from(layout.constant.offset_cells).expect("off")] = i64::try_from(norm.constant).expect("i64");
    for (&ax, slice) in &layout.unary {
        let base = usize::try_from(slice.slice.offset_cells).expect("off");
        for pos in 0..slice.extent {
            let v = match ax {
                0 => [0, 2, 1][pos as usize],
                1 => [0, 1, 3][pos as usize],
                2 => [0, 2][pos as usize],
                _ => 0,
            };
            let val = norm.evaluate_unary(ax, v).expect("unary");
            cells[base + pos as usize] = i64::try_from(val).expect("i64");
        }
    }
    for (&(l, r), slice) in &layout.pairs {
        let base = usize::try_from(slice.slice.offset_cells).expect("off");
        for pl in 0..slice.left_extent {
            for pr in 0..slice.right_extent {
                let vl = match l {
                    0 => [0, 2, 1][pl as usize],
                    1 => [0, 1, 3][pl as usize],
                    2 => [0, 2][pl as usize],
                    _ => 0,
                };
                let vr = match r {
                    0 => [0, 2, 1][pr as usize],
                    1 => [0, 1, 3][pr as usize],
                    2 => [0, 2][pr as usize],
                    _ => 0,
                };
                let val = norm.evaluate_pair(l, r, vl, vr).expect("pair");
                cells[base + (pl * slice.right_extent + pr) as usize] = i64::try_from(val).expect("i64");
            }
        }
    }
    cells
}

fn flatten_phase2_row_cells(eval: &EvaluatedFactorTables, layout: &FactorTableLayout) -> Vec<i64> {
    let mut cells = vec![0i64; usize::try_from(layout.logical_cell_count).expect("cells")];
    cells[usize::try_from(layout.constant.offset_cells).expect("off")] = i64::try_from(eval.constant).expect("i64");
    for (&ax, slice) in &layout.unary {
        let base = usize::try_from(slice.slice.offset_cells).expect("off");
        let table = &eval.unary[&ax];
        for pos in 0..slice.extent {
            cells[base + pos as usize] = i64::try_from(table[pos as usize]).expect("i64");
        }
    }
    for (&pair_key, slice) in &layout.pairs {
        let base = usize::try_from(slice.slice.offset_cells).expect("off");
        let table = &eval.pairs[&pair_key];
        for idx in 0..table.len() {
            cells[base + idx] = i64::try_from(table[idx]).expect("i64");
        }
    }
    cells
}

// ============================================================================
// Acceptance Tests (space_opt_3_1_*)
// ============================================================================

#[test]
fn space_opt_3_1_dials_scalar_and_two_row_match_phase2_all_30_cells_and_18_scores() {
    let expected_18_scores: [i64; 18] = [17, 13, 13, 5, 17, 1, 13, 49, 5, 37, 1, 25, 10, 26, 4, 16, 4, 8];

    // Part A: Scalar NormalizedQuadratic Dials
    {
        let fx = PrepFixture::new();
        let descriptor = fx.descriptor();
        let (candidate, normalized, proof) = build_dials_scalar_phase2(&fx);

        let mut builder = FunctionBuilder::new(&fx.types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);

        let out_list = builder.next_local_id();
        let list_ty = MirType::semantic(fx.list_int_ty);
        builder.storage.locals.push(MirLocalDecl {
            id: out_list,
            name: None,
            ty: list_ty,
            mutable: true,
            span: Span::default(),
        });
        let empty_list = builder.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            list_ty,
            Span::default(),
        );
        builder.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());

        let tables = builder
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            })
            .expect("scalar prep succeeds");
        assert!(builder.errors.is_empty());
        assert_eq!(tables.layout.logical_cell_count, 30);
        assert_eq!(tables.layout.padded_total_bytes, 240);

        emit_inspect_prepared_cells_to_list(&mut builder, &tables, out_list, &fx);
        emit_reconstruct_all_dials_scores(&mut builder, &tables, out_list, &fx);
        builder.terminate_current(MirTerminatorKind::Return(None), Span::default());

        let func = finalize_builder(builder, MirFunctionId(0), MirType::semantic(fx.void_ty));
        let output = compile_and_run(MirProgram { functions: vec![func] }, &fx.types, vec![]);
        assert_eq!(output[0], 1, "ready_local must be true");
        let jit_cells = &output[1..31];
        let jit_scores = &output[31..49];
        let expected_cells = flatten_phase2_scalar_cells(&normalized, &tables.layout);
        assert_eq!(jit_cells, expected_cells.as_slice(), "all 30 scalar cells must match Phase 2");
        assert_eq!(jit_scores, &expected_18_scores, "all 18 Dials scores must match #3068");
    }

    // Part B: Two-row RowFactorPlan Dials
    {
        let fx = PrepFixture::new();
        let descriptor = fx.descriptor();
        let (candidate, plan, proof, a_id, b_id, c_id, t_id, _, _) = build_dials_row_phase2(&fx, false);

        // Build Phase 2 oracle table evaluation
        let mut oracle_inputs = FxHashMap::default();
        oracle_inputs.insert(a_id, EvalTensorInput { shape: vec![2, 3], data: vec![0, 2, 1, 0, 4, 2] });
        oracle_inputs.insert(b_id, EvalTensorInput { shape: vec![2, 3], data: vec![0, 1, 3, 0, -1, -3] });
        oracle_inputs.insert(c_id, EvalTensorInput { shape: vec![2, 2], data: vec![0, 2, 0, 4] });
        oracle_inputs.insert(t_id, EvalTensorInput { shape: vec![2], data: vec![4, 1] });
        let oracle_tables = plan
            .evaluate_tables(&descriptor, 2, &oracle_inputs)
            .expect("oracle evaluate_tables");

        // Build worker MirFunctionId(1) taking (A, B, C, T, out_list)
        let mut worker = FunctionBuilder::new(&fx.types);
        let _la = add_param(&mut worker, 0, Some(a_id), fx.tensor_2x3_ty);
        let _lb = add_param(&mut worker, 1, Some(b_id), fx.tensor_2x3_ty);
        let _lc = add_param(&mut worker, 2, Some(c_id), fx.tensor_2x2_ty);
        let _lt = add_param(&mut worker, 3, Some(t_id), fx.tensor_2_ty);
        let out_list_param = add_param(&mut worker, 4, None, fx.list_int_ty);

        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);
        let tables = worker
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: None },
                proof: &proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            })
            .expect("row prep succeeds");
        assert!(worker.errors.is_empty());
        assert_eq!(tables.layout.logical_cell_count, 30);
        assert_eq!(tables.layout.padded_total_bytes, 240);

        emit_inspect_prepared_cells_to_list(&mut worker, &tables, out_list_param, &fx);
        emit_reconstruct_all_dials_scores(&mut worker, &tables, out_list_param, &fx);
        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

        // Build entry MirFunctionId(0) creating A, B, C, T and out_list, calling worker(1)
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

        let la = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 3, &[0, 2, 1, 0, 4, 2], fx.tensor_2x3_ty);
        let lb = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 3, &[0, 1, 3, 0, -1, -3], fx.tensor_2x3_ty);
        let lc = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 2, &[0, 2, 0, 4], fx.tensor_2x2_ty);
        let t_seed = caller.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            MirType::semantic(fx.tensor_2_ty),
            Span::default(),
        );
        let t_shape = caller
            .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(2))], Span::default())
            .expect("shape");
        let lt_created = caller.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![t_seed, MirOperand::Constant(MirConstant::Int(0)), t_shape],
            MirType::semantic(fx.tensor_2_ty),
            Span::default(),
        );
        let lt_local = caller.next_local_id();
        caller.storage.locals.push(MirLocalDecl {
            id: lt_local,
            name: None,
            ty: MirType::semantic(fx.tensor_2_ty),
            mutable: false,
            span: Span::default(),
        });
        caller.assign(
            MirPlace::local(lt_local),
            lt_created,
            MirType::semantic(fx.tensor_2_ty),
            Span::default(),
        );
        for (idx, val) in [(0i64, 4i64), (1, 1)] {
            let coord = caller
                .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(idx))], Span::default())
                .expect("coord");
            caller.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    MirOperand::Place(MirPlace::local(lt_local)),
                    coord,
                    MirOperand::Constant(MirConstant::Int(val)),
                ],
                MirType::semantic(fx.void_ty),
                Span::default(),
            );
        }

        caller.append_stmt(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![
                    MirOperand::Place(MirPlace::local(la)),
                    MirOperand::Place(MirPlace::local(lb)),
                    MirOperand::Place(MirPlace::local(lc)),
                    MirOperand::Place(MirPlace::local(lt_local)),
                    MirOperand::Place(MirPlace::local(out_list)),
                ],
            },
            span: Span::default(),
        });
        caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

        let output = compile_and_run(MirProgram { functions: vec![caller_fn, worker_fn] }, &fx.types, vec![]);
        assert_eq!(output[0], 1, "ready_local must be true");
        let jit_cells = &output[1..31];
        let jit_scores = &output[31..49];
        let expected_cells = flatten_phase2_row_cells(&oracle_tables, &tables.layout);
        assert_eq!(jit_cells, expected_cells.as_slice(), "all 30 row cells must match Phase 2");
        assert_eq!(jit_scores, &expected_18_scores, "all 18 row Dials scores must match #3068");
    }
}

#[test]
fn space_opt_3_1_repeated_calls_follow_inputs_and_return_allocations_to_baseline() {
    let fx = PrepFixture::new();
    let row_len_def = DefId(USER_DEF_ID_BASE + 24);
    let descriptor = fx.descriptor();
    let (candidate, plan, proof, a_id, b_id, c_id, t_id, dyn_expr, _) = build_dials_row_phase2(&fx, true);

    // Build ONE worker function MirFunctionId(1) taking (A, B, C, T, row_count, early_exit, out_list)
    let mut worker = FunctionBuilder::new(&fx.types);
    let _la = add_param(&mut worker, 0, Some(a_id), fx.tensor_2x3_ty);
    let _lb = add_param(&mut worker, 1, Some(b_id), fx.tensor_2x3_ty);
    let _lc = add_param(&mut worker, 2, Some(c_id), fx.tensor_2x2_ty);
    let _lt = add_param(&mut worker, 3, Some(t_id), fx.tensor_2_ty);
    let _lrow = add_param(&mut worker, 4, Some(row_len_def), fx.int_ty);
    let early_exit_local = add_param(&mut worker, 5, None, fx.int_ty);
    let out_list_param = add_param(&mut worker, 6, None, fx.list_int_ty);

    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);
    let tables = worker
        .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
            candidate: &candidate,
            descriptor: &descriptor,
            source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: dyn_expr.as_ref() },
            proof: &proof,
            max_scratch_bytes: 1024,
            span: Span::default(),
        })
        .expect("dynamic row prep succeeds");

    // Support early-exit path right after preparation
    let early_ret_block = worker.fresh_block(Span::default());
    let inspect_block = worker.fresh_block(Span::default());
    let is_early = worker.binary_temp(
        MirBinOp::NotEq,
        MirOperand::Place(MirPlace::local(early_exit_local)),
        MirOperand::Constant(MirConstant::Int(0)),
        MirType::semantic(fx.bool_ty),
        Span::default(),
    );
    worker.terminate_current(
        MirTerminatorKind::Branch { condition: is_early, then_block: early_ret_block, else_block: inspect_block },
        Span::default(),
    );
    worker.switch_to(early_ret_block);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());

    worker.switch_to(inspect_block);
    emit_inspect_prepared_cells_to_list(&mut worker, &tables, out_list_param, &fx);
    emit_reconstruct_all_dials_scores(&mut worker, &tables, out_list_param, &fx);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

    // Entry MirFunctionId(0) reads [row_count, t0, t1, early_exit] from stdin queue and calls worker(1)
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

    let row_count_op = emit_read_stdin_i64(&mut caller, &fx);
    let t0_op = emit_read_stdin_i64(&mut caller, &fx);
    let t1_op = emit_read_stdin_i64(&mut caller, &fx);
    let early_op = emit_read_stdin_i64(&mut caller, &fx);

    let la = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 3, &[0, 2, 1, 0, 4, 2], fx.tensor_2x3_ty);
    let lb = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 3, &[0, 1, 3, 0, -1, -3], fx.tensor_2x3_ty);
    let lc = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 2, &[0, 2, 0, 4], fx.tensor_2x2_ty);

    let t_seed = caller.construct_temp(
        MirAggregateKind::Tensor,
        MirAggregateFields::Ordered(Vec::new()),
        MirType::semantic(fx.tensor_2_ty),
        Span::default(),
    );
    let t_shape = caller
        .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(2))], Span::default())
        .expect("shape");
    let lt_created = caller.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
        vec![t_seed, MirOperand::Constant(MirConstant::Int(0)), t_shape],
        MirType::semantic(fx.tensor_2_ty),
        Span::default(),
    );
    let lt_local = caller.next_local_id();
    caller.storage.locals.push(MirLocalDecl {
        id: lt_local,
        name: None,
        ty: MirType::semantic(fx.tensor_2_ty),
        mutable: false,
        span: Span::default(),
    });
    caller.assign(
        MirPlace::local(lt_local),
        lt_created,
        MirType::semantic(fx.tensor_2_ty),
        Span::default(),
    );
    for (idx, val_op) in [(0i64, t0_op), (1, t1_op)] {
        let coord = caller
            .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(idx))], Span::default())
            .expect("coord");
        caller.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![MirOperand::Place(MirPlace::local(lt_local)), coord, val_op],
            MirType::semantic(fx.void_ty),
            Span::default(),
        );
    }

    caller.append_stmt(radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![
                MirOperand::Place(MirPlace::local(la)),
                MirOperand::Place(MirPlace::local(lb)),
                MirOperand::Place(MirPlace::local(lc)),
                MirOperand::Place(MirPlace::local(lt_local)),
                row_count_op,
                early_op,
                MirOperand::Place(MirPlace::local(out_list)),
            ],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

    // Compile ONCE
    let program = MirProgram { functions: vec![caller_fn, worker_fn] };
    let interner = Interner::new();
    let ctx = MirValidationContext::new(&fx.types);
    validate_program(&program, &ctx).expect("MIR validates");
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, &interner, &symbols, &Default::default())
        .expect("compile once");

    let run_once = |row_count: i64, t0: i64, t1: i64, early: i64| -> (Vec<i64>, usize, usize) {
        RT.with(|cell| {
            cell.borrow_mut()
                .reset(vec![row_count.to_string(), t0.to_string(), t1.to_string(), early.to_string()]);
        });
        let status = unsafe { (jit.incipit())(std::ptr::null_mut()) };
        assert_eq!(status, 0);
        RT.with(|cell| {
            let st = cell.borrow();
            assert_eq!(st.frame_enter_count, st.frame_leave_count, "frames balanced");
            assert_eq!(st.tensors.len(), 0, "all tensors cleaned up at exit");
            assert_eq!(
                st.live_tensors_after_worker_leave, st.tensors_at_worker_enter,
                "worker scratch allocations must return strictly to worker-entry baseline at worker FRAME_LEAVE"
            );
            (st.lists[0].items.clone(), st.worker_tensor_create_count, st.frame_enter_count)
        })
    };

    let mut oracle_base = FxHashMap::default();
    oracle_base.insert(a_id, EvalTensorInput { shape: vec![2, 3], data: vec![0, 2, 1, 0, 4, 2] });
    oracle_base.insert(b_id, EvalTensorInput { shape: vec![2, 3], data: vec![0, 1, 3, 0, -1, -3] });
    oracle_base.insert(c_id, EvalTensorInput { shape: vec![2, 2], data: vec![0, 2, 0, 4] });

    // Call 1: T = [4, 1], row_count = 2
    let (out1, creates1, enters1) = run_once(2, 4, 1, 0);
    assert_eq!(creates1, 1);
    assert_eq!(enters1, 2);
    assert_eq!(out1[0], 1);
    assert_eq!(
        &out1[31..49],
        &[17, 13, 13, 5, 17, 1, 13, 49, 5, 37, 1, 25, 10, 26, 4, 16, 4, 8]
    );

    // Call 2: T = [0, 0], row_count = 2
    let mut oracle_zero = oracle_base.clone();
    oracle_zero.insert(t_id, EvalTensorInput { shape: vec![2], data: vec![0, 0] });
    let eval_zero = plan
        .evaluate_tables(&descriptor, 2, &oracle_zero)
        .expect("eval [0,0]");
    let expected_zero_cells = flatten_phase2_row_cells(&eval_zero, &tables.layout);
    let (out2, creates2, _) = run_once(2, 0, 0, 0);
    assert_eq!(creates2, 1);
    assert_eq!(out2[0], 1);
    assert_eq!(&out2[1..31], expected_zero_cells.as_slice());
    let scores2 = &out2[31..49];
    assert_eq!(scores2[0], 0, "unique minimum at (0,0,0) must be 0");
    assert!(scores2[1..].iter().all(|&s| s > 0), "all other scores for T=[0,0] must be > 0");

    // Call 3: T = [4, 1], row_count = 2 (zero coefficient leakage!)
    let (out3, creates3, _) = run_once(2, 4, 1, 0);
    assert_eq!(creates3, 1);
    assert_eq!(out3, out1, "Call 3 must match Call 1 identically");

    // Call 4: row_count = 0 (zero rows -> all 30 cells are 0)
    let (out4, creates4, _) = run_once(0, 4, 1, 0);
    assert_eq!(creates4, 1);
    assert_eq!(out4[0], 1);
    assert!(out4[1..31].iter().all(|&c| c == 0), "row_count=0 must zero-fill all 30 cells");
    assert!(out4[31..49].iter().all(|&s| s == 0), "row_count=0 must yield 0 scores");

    // Call 5: early exit right after prep
    let (out5, creates5, _) = run_once(2, 4, 1, 1);
    assert_eq!(creates5, 1);
    assert!(out5.is_empty(), "early exit skipped inspection");

    // Call 6: negative dynamic row_count = -1 -> ready_local == false, ZERO worker TensorCreate calls!
    let (out6, creates6, _) = run_once(-1, 4, 1, 0);
    assert_eq!(creates6, 0, "negative dynamic row_count must decline before TensorCreate");
    assert_eq!(out6, vec![0], "ready_local must be false");
}

#[test]
fn space_opt_3_1_empty_domain_budget_preflight_declines_and_mir_outside_point_loop() {
    let fx = PrepFixture::new();
    let descriptor = fx.descriptor();
    let (candidate, normalized, proof) = build_dials_scalar_phase2(&fx);

    // 1. Static declines leave zero MIR statements/blocks/locals and empty builder.errors
    let assert_clean_decline =
        |builder: &mut FunctionBuilder<'_>, req: HostFactorPrepRequest<'_>, expected: HostPrepDecline| {
            let blocks_before = builder.blocks.len();
            let stmts_before = builder.blocks[0].statements.len();
            let locals_before = builder.storage.locals.len();
            let err = builder
                .emit_prepare_host_factor_tables(&req)
                .expect_err("must decline");
            assert_eq!(err, expected);
            assert!(builder.errors.is_empty(), "decline must not pollute builder.errors");
            assert_eq!(builder.blocks.len(), blocks_before, "decline must add 0 blocks");
            assert_eq!(
                builder.blocks[0].statements.len(),
                stmts_before,
                "decline must add 0 statements"
            );
            assert_eq!(builder.storage.locals.len(), locals_before, "decline must add 0 locals");
        };

    // 1a. Insufficient scratch budget (239 vs required 240)
    {
        let mut builder = FunctionBuilder::new(&fx.types);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: 239,
                span: Span::default(),
            },
            HostPrepDecline::LayoutDeclined(FactorLayoutDecline::ScratchBudgetExceeded {
                required_bytes: 240,
                budget_bytes: 239,
            }),
        );
    }

    // 1b. Unauthorized DeviceFinite proof
    {
        let mut device_proof = proof.clone();
        device_proof.authorized_target = ExecutionTargetContract::DeviceFinite { max_accumulator_bits: 64 };
        let mut builder = FunctionBuilder::new(&fx.types);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&normalized),
                proof: &device_proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            },
            HostPrepDecline::TargetNotAuthorized,
        );
    }

    // 1c. Empty space (`is_empty()` and `is_constantly_false`)
    {
        let mut empty_desc = descriptor.clone();
        empty_desc.layout.capacity = 0;
        let mut builder = FunctionBuilder::new(&fx.types);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &empty_desc,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            },
            HostPrepDecline::EmptyDomain,
        );

        let mut false_desc = descriptor.clone();
        false_desc.is_constantly_false = true;
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &false_desc,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            },
            HostPrepDecline::EmptyDomain,
        );
    }

    // 1d. Synthetic size overflow (extent > i64::MAX)
    {
        let mut huge_desc = descriptor.clone();
        huge_desc.layout.extents[0] = u64::MAX;
        let mut builder = FunctionBuilder::new(&fx.types);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &huge_desc,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: u64::MAX,
                span: Span::default(),
            },
            HostPrepDecline::AxisExtentOverflow(0),
        );
    }

    // 1e. Missing scratch types (fresh TypeTable without ensure_host_scratch_types)
    {
        let bare_types = TypeTable::new();
        let mut builder = FunctionBuilder::new(&bare_types);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            },
            HostPrepDecline::MissingScratchType("host factor index array"),
        );
    }

    // 2. Dynamic runtime preflight failure skips TensorCreate completely (`ready_local == false`)
    {
        let (_, plan, mut preflight_proof, a_id, b_id, c_id, t_id, _, _) = build_dials_row_phase2(&fx, false);
        // Tight preflight bound [-10, 10] so an input of 99 fails at runtime
        if let Some(guard) = &mut preflight_proof.preflight {
            for input in &mut guard.input_guards {
                input.allowed_range = ExactIntRange { lo: -10, hi: 10 };
            }
        }

        let mut worker = FunctionBuilder::new(&fx.types);
        let _la = add_param(&mut worker, 0, Some(a_id), fx.tensor_2x3_ty);
        let _lb = add_param(&mut worker, 1, Some(b_id), fx.tensor_2x3_ty);
        let _lc = add_param(&mut worker, 2, Some(c_id), fx.tensor_2x2_ty);
        let _lt = add_param(&mut worker, 3, Some(t_id), fx.tensor_2_ty);
        let out_list_param = add_param(&mut worker, 4, None, fx.list_int_ty);

        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);
        let tables = worker
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: None },
                proof: &preflight_proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            })
            .expect("preflight prep builds");
        emit_inspect_prepared_cells_to_list(&mut worker, &tables, out_list_param, &fx);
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

        let t0_op = emit_read_stdin_i64(&mut caller, &fx);
        let la = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 3, &[0, 2, 1, 0, 4, 2], fx.tensor_2x3_ty);
        let lb = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 3, &[0, 1, 3, 0, -1, -3], fx.tensor_2x3_ty);
        let lc = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 2, &[0, 2, 0, 4], fx.tensor_2x2_ty);

        let t_seed = caller.construct_temp(
            MirAggregateKind::Tensor,
            MirAggregateFields::Ordered(Vec::new()),
            MirType::semantic(fx.tensor_2_ty),
            Span::default(),
        );
        let t_shape = caller
            .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(2))], Span::default())
            .expect("shape");
        let lt_created = caller.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![t_seed, MirOperand::Constant(MirConstant::Int(0)), t_shape],
            MirType::semantic(fx.tensor_2_ty),
            Span::default(),
        );
        let lt_local = caller.next_local_id();
        caller.storage.locals.push(MirLocalDecl {
            id: lt_local,
            name: None,
            ty: MirType::semantic(fx.tensor_2_ty),
            mutable: false,
            span: Span::default(),
        });
        caller.assign(
            MirPlace::local(lt_local),
            lt_created,
            MirType::semantic(fx.tensor_2_ty),
            Span::default(),
        );
        for (idx, val_op) in [(0i64, t0_op), (1, MirOperand::Constant(MirConstant::Int(1)))] {
            let coord = caller
                .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(idx))], Span::default())
                .expect("coord");
            caller.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![MirOperand::Place(MirPlace::local(lt_local)), coord, val_op],
                MirType::semantic(fx.void_ty),
                Span::default(),
            );
        }
        caller.append_stmt(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![
                    MirOperand::Place(MirPlace::local(la)),
                    MirOperand::Place(MirPlace::local(lb)),
                    MirOperand::Place(MirPlace::local(lc)),
                    MirOperand::Place(MirPlace::local(lt_local)),
                    MirOperand::Place(MirPlace::local(out_list)),
                ],
            },
            span: Span::default(),
        });
        caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

        // Out-of-range T[0] = 99 (> 10): ready_local == false, 0 worker TensorCreate calls!
        let out_fail = compile_and_run(
            MirProgram { functions: vec![caller_fn.clone(), worker_fn.clone()] },
            &fx.types,
            vec!["99".to_owned()],
        );
        assert_eq!(out_fail, vec![0]);
        RT.with(|cell| {
            assert_eq!(
                cell.borrow().worker_tensor_create_count,
                0,
                "preflight failure must execute ZERO TensorCreate calls"
            );
        });

        // In-range T[0] = 4 (<= 10): ready_local == true, 1 worker TensorCreate call!
        let out_ok = compile_and_run(
            MirProgram { functions: vec![caller_fn, worker_fn] },
            &fx.types,
            vec!["4".to_owned()],
        );
        assert_eq!(out_ok[0], 1);
        assert_eq!(out_ok.len(), 31);
        RT.with(|cell| {
            assert_eq!(cell.borrow().worker_tensor_create_count, 1);
        });
    }

    // 3. I128-widened case: intermediate & cell values exceed i64::MAX and i64::MIN!
    {
        let huge_const = 10_000_000_000_000_000_000_i128; // > i64::MAX (9.22e18)
        let mut wide_norm = normalized.clone();
        wide_norm.constant = huge_const;
        if let Some(u0) = wide_norm.unary.get_mut(&0) {
            u0.square_coeff = 2_000_000_000_000_000_000_i128;
            u0.linear_coeff = -5_000_000_000_000_000_000_i128;
        }
        let mut wide_proof = proof.clone();
        wide_proof.table_cell_width = ProvenIntWidth::I128;
        wide_proof.accumulator_width = ProvenIntWidth::I128;

        let mut builder = FunctionBuilder::new(&fx.types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);

        let out_list = builder.next_local_id();
        let list_ty = MirType::semantic(fx.list_int_ty);
        builder.storage.locals.push(MirLocalDecl {
            id: out_list,
            name: None,
            ty: list_ty,
            mutable: true,
            span: Span::default(),
        });
        let empty_list = builder.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            list_ty,
            Span::default(),
        );
        builder.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());

        let tables = builder
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&wide_norm),
                proof: &wide_proof,
                max_scratch_bytes: 2048,
                span: Span::default(),
            })
            .expect("i128 prep succeeds");
        assert_eq!(tables.layout.logical_cell_count, 30);
        assert_eq!(tables.layout.padded_total_bytes, 480); // 30 * 16 bytes

        emit_inspect_prepared_cells_to_list(&mut builder, &tables, out_list, &fx);
        builder.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let func = finalize_builder(builder, MirFunctionId(0), MirType::semantic(fx.void_ty));

        let output = compile_and_run(MirProgram { functions: vec![func] }, &fx.types, vec![]);
        assert_eq!(output[0], 1);
        assert_eq!(output.len(), 1 + 60, "30 i128 cells -> 60 i64 [lo, hi] words");

        // Reconstruct each i128 from [lo, hi] and verify against exact i128 evaluator!
        let mut reconstructed = Vec::with_capacity(30);
        for i in 0..30 {
            let lo = output[1 + 2 * i];
            let hi = output[1 + 2 * i + 1];
            let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
            reconstructed.push(val);
        }
        assert_eq!(reconstructed[0], huge_const);
        // axis 0 pos 1 has value 2: 2e18 * 4 - 5e18 * 2 = -2e18
        // axis 0 pos 2 has value 1: 2e18 * 1 - 5e18 * 1 = -3e18
        // also check negative huge const or large positive:
        assert_eq!(reconstructed[1], 0);
        assert_eq!(reconstructed[2], -2_000_000_000_000_000_000_i128);
        assert_eq!(reconstructed[3], -3_000_000_000_000_000_000_i128);
    }

    // 4. MIR CFG check: TensorCreate and TensorSet live ONLY inside prep blocks, ZERO inside downstream point loop!
    {
        let mut builder = FunctionBuilder::new(&fx.types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);

        let tables = builder
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&normalized),
                proof: &proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            })
            .expect("prep succeeds");
        let prep_block_count = builder.blocks.len();
        assert_eq!(tables.prep_entry_block, MirBlockId(0));
        assert!(tables.prep_exit_block.0 < prep_block_count as u32);

        // Emit a downstream point loop after `prep_exit_block`
        let out_list = builder.next_local_id();
        let list_ty = MirType::semantic(fx.list_int_ty);
        builder.storage.locals.push(MirLocalDecl {
            id: out_list,
            name: None,
            ty: list_ty,
            mutable: true,
            span: Span::default(),
        });
        let empty_list = builder.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            list_ty,
            Span::default(),
        );
        builder.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());

        let loop_start = builder.blocks.len();
        emit_reconstruct_all_dials_scores(&mut builder, &tables, out_list, &fx);
        builder.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let func = finalize_builder(builder, MirFunctionId(0), MirType::semantic(fx.void_ty));

        let mut prep_tensor_creates = 0usize;
        let mut prep_tensor_sets = 0usize;
        let mut downstream_tensor_creates = 0usize;
        let mut downstream_tensor_sets = 0usize;
        let mut downstream_tensor_gets = 0usize;

        for (idx, block) in func.blocks.iter().enumerate() {
            let in_prep = idx < prep_block_count && idx != loop_start;
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                    match call.intrinsic {
                        MirIntrinsic::Collection(MirCollectionOp::TensorCreate) => {
                            if in_prep {
                                prep_tensor_creates += 1;
                            } else {
                                downstream_tensor_creates += 1;
                            }
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TensorSet) => {
                            if in_prep {
                                prep_tensor_sets += 1;
                            } else {
                                downstream_tensor_sets += 1;
                            }
                        }
                        MirIntrinsic::Collection(MirCollectionOp::TensorGet) => {
                            if !in_prep {
                                downstream_tensor_gets += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(prep_tensor_creates, 1, "exactly one TensorCreate in prep");
        assert!(prep_tensor_sets > 0, "TensorSet writes must occur in prep");
        assert_eq!(downstream_tensor_creates, 0, "ZERO TensorCreate in downstream loop");
        assert_eq!(downstream_tensor_sets, 0, "ZERO TensorSet in downstream loop");
        assert!(downstream_tensor_gets > 0, "consumer reads in downstream loop use TensorGet");
    }

    // Also verify MissingCapturedTensor and MissingDynamicRowExtent declines
    {
        let (_, plan, row_proof, _, _, _, _, _, _) = build_dials_row_phase2(&fx, true);
        let mut builder = FunctionBuilder::new(&fx.types);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: None },
                proof: &row_proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            },
            HostPrepDecline::MissingDynamicRowExtent(match plan.row_extent {
                RowExtentSpec::Dynamic { source_expr_id } => source_expr_id,
                RowExtentSpec::Static(_) => HirId(0),
            }),
        );
    }

    {
        let (_, plan, row_proof, a_id, _, _, _, _, _) = build_dials_row_phase2(&fx, false);
        let mut builder = FunctionBuilder::new(&fx.types);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        // No bindings added -> MissingCapturedTensor
        assert_clean_decline(
            &mut builder,
            HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: None },
                proof: &row_proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            },
            HostPrepDecline::MissingCapturedTensor(a_id),
        );
    }
}

#[test]
fn space_opt_3_1_weighted_row_transposed_axis_value_and_i128_accumulator_narrow_to_i64() {
    use super::row_factors::{
        ConstantFactorRecipe, PairFactorRecipe, RowAffineAtom, RowAxisSlot, RowSquaredResidual, RowTensorRead,
        UnaryFactorRecipe,
    };

    let fx = PrepFixture::new();
    let descriptor = fx.descriptor();
    let (candidate, _, mut proof) = build_dials_scalar_phase2(&fx);
    // Test I64 cell storage with I128 accumulator!
    proof.table_cell_width = ProvenIntWidth::I64;
    proof.accumulator_width = ProvenIntWidth::I128;

    let w_id = DefId(USER_DEF_ID_BASE + 80);
    let at_id = DefId(USER_DEF_ID_BASE + 81); // transposed 3x2 tensor A_T[pos, r]

    let mut fx2 = PrepFixture::new();
    let d3_i = fx2.types.intern_index(IndexExpr::Literal(3));
    let d2_i = fx2.types.intern_index(IndexExpr::Literal(2));
    let shape_3x2 = fx2.types.intern_index(IndexExpr::Tuple(vec![d3_i, d2_i]));
    let shape_2_1d = fx2.types.intern_index(IndexExpr::Tuple(vec![d2_i]));
    let tensor_3x2_ty = fx2.types.tensor_with_shape(fx2.int_ty, shape_3x2);
    let tensor_2_1d_ty = fx2.types.tensor_with_shape(fx2.int_ty, shape_2_1d);

    let row_var = DefId(USER_DEF_ID_BASE + 82);
    let b_def = candidate.axes[1].def_id;
    let a_def = candidate.axes[0].def_id;

    // Residual: W[r] * (A_T[pos_a, r] + b - 1)^2
    // where A_T is indexed by (row_dim=1, axis_slot=(dim=0, axis=0, CoordinatePosition))
    // and b is RowAtomSource::AxisValue(1, b_def)!
    let plan = RowFactorPlan {
        row_var,
        row_extent: RowExtentSpec::Static(2),
        captured_tensors: vec![w_id, at_id],
        residuals: vec![RowSquaredResidual {
            weight: Some(RowWeightTerm::RowRead(RowTensorRead {
                expr_id: HirId(1),
                tensor_def_id: w_id,
                row_dim: 0,
                axis_slot: None,
                rank: 1,
            })),
            constant_atoms: vec![RowAffineAtom { coeff: -1, source: RowAtomSource::Constant }],
            axis_atoms: std::collections::BTreeMap::from([
                (
                    0,
                    vec![RowAffineAtom {
                        coeff: 1,
                        source: RowAtomSource::AxisRead(RowTensorRead {
                            expr_id: HirId(2),
                            tensor_def_id: at_id,
                            row_dim: 1,
                            axis_slot: Some(RowAxisSlot {
                                dim: 0,
                                axis_index: 0,
                                axis_def_id: a_def,
                                mode: RowAxisIndexMode::CoordinatePosition,
                            }),
                            rank: 2,
                        }),
                    }],
                ),
                (1, vec![RowAffineAtom { coeff: 1, source: RowAtomSource::AxisValue(1, b_def) }]),
            ]),
        }],
        present_unary_axes: vec![0, 1],
        present_pairs: vec![(0, 1)],
        constant_recipe: ConstantFactorRecipe { scalar_constant: 5, residual_indices: vec![0], provenance: Vec::new() },
        unary_recipes: std::collections::BTreeMap::from([
            (
                0,
                UnaryFactorRecipe {
                    axis_index: 0,
                    axis_def_id: a_def,
                    residual_indices: vec![0],
                    provenance: Vec::new(),
                },
            ),
            (
                1,
                UnaryFactorRecipe {
                    axis_index: 1,
                    axis_def_id: b_def,
                    residual_indices: vec![0],
                    provenance: Vec::new(),
                },
            ),
        ]),
        pair_recipes: std::collections::BTreeMap::from([(
            (0, 1),
            PairFactorRecipe {
                left_axis: 0,
                right_axis: 1,
                left_axis_def_id: a_def,
                right_axis_def_id: b_def,
                residual_indices: vec![0],
                provenance: Vec::new(),
            },
        )]),
        provenance: Vec::new(),
    };

    // Build oracle inputs: W = [2, 3], A_T (3x2): row0=[1,2], row1=[3,4], row2=[-1,0]
    let mut oracle_inputs = FxHashMap::default();
    oracle_inputs.insert(w_id, EvalTensorInput { shape: vec![2], data: vec![2, 3] });
    oracle_inputs.insert(at_id, EvalTensorInput { shape: vec![3, 2], data: vec![1, 2, 3, 4, -1, 0] });
    let oracle_tables = plan
        .evaluate_tables(&descriptor, 2, &oracle_inputs)
        .expect("oracle eval");

    let mut worker = FunctionBuilder::new(&fx2.types);
    let _lw = add_param(&mut worker, 0, Some(w_id), tensor_2_1d_ty);
    let _lat = add_param(&mut worker, 1, Some(at_id), tensor_3x2_ty);
    let out_list_param = add_param(&mut worker, 2, None, fx2.list_int_ty);

    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);
    let tables = worker
        .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
            candidate: &candidate,
            descriptor: &descriptor,
            source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: None },
            proof: &proof,
            max_scratch_bytes: 1024,
            span: Span::default(),
        })
        .expect("weighted transposed prep succeeds");
    assert_eq!(tables.layout.logical_cell_count, 16); // 1 + 3 + 3 + 9
    emit_inspect_prepared_cells_to_list(&mut worker, &tables, out_list_param, &fx2);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx2.void_ty));

    let mut caller = FunctionBuilder::new(&fx2.types);
    let c_entry = caller.fresh_block(Span::default());
    caller.switch_to(c_entry);
    let out_list = caller.next_local_id();
    let list_ty = MirType::semantic(fx2.list_int_ty);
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

    let lat = emit_create_filled_2d_tensor(&mut caller, &fx2, 3, 2, &[1, 2, 3, 4, -1, 0], tensor_3x2_ty);

    // Create 1D W = [2, 3]
    let w_seed = caller.construct_temp(
        MirAggregateKind::Tensor,
        MirAggregateFields::Ordered(Vec::new()),
        MirType::semantic(tensor_2_1d_ty),
        Span::default(),
    );
    let w_shape = caller
        .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(2))], Span::default())
        .expect("shape");
    let lw_created = caller.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
        vec![w_seed, MirOperand::Constant(MirConstant::Int(0)), w_shape],
        MirType::semantic(tensor_2_1d_ty),
        Span::default(),
    );
    let lw_local = caller.next_local_id();
    caller.storage.locals.push(MirLocalDecl {
        id: lw_local,
        name: None,
        ty: MirType::semantic(tensor_2_1d_ty),
        mutable: false,
        span: Span::default(),
    });
    caller.assign(
        MirPlace::local(lw_local),
        lw_created,
        MirType::semantic(tensor_2_1d_ty),
        Span::default(),
    );
    for (idx, val) in [(0i64, 2i64), (1, 3)] {
        let coord = caller
            .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(idx))], Span::default())
            .expect("coord");
        caller.runtime_call_value(
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![
                MirOperand::Place(MirPlace::local(lw_local)),
                coord,
                MirOperand::Constant(MirConstant::Int(val)),
            ],
            MirType::semantic(fx2.void_ty),
            Span::default(),
        );
    }

    caller.append_stmt(radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![
                MirOperand::Place(MirPlace::local(lw_local)),
                MirOperand::Place(MirPlace::local(lat)),
                MirOperand::Place(MirPlace::local(out_list)),
            ],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx2.void_ty));

    let output = compile_and_run(MirProgram { functions: vec![caller_fn, worker_fn] }, &fx2.types, vec![]);
    assert_eq!(output[0], 1);
    assert_eq!(output.len(), 1 + 32); // 16 i128-accumulated cells -> 32 [lo, hi] words
    let expected_cells = flatten_phase2_row_cells(&oracle_tables, &tables.layout);
    let mut jit_cells = Vec::with_capacity(16);
    for i in 0..16 {
        let lo = output[1 + 2 * i];
        let hi = output[1 + 2 * i + 1];
        let val = (i128::from(hi) << 64) | i128::from(lo.cast_unsigned());
        jit_cells.push(i64::try_from(val).expect("fits i64"));
    }
    assert_eq!(jit_cells, expected_cells);
}

#[test]
fn space_opt_3_1_axis_value_read_preflight_extents_and_row_bound_declines() {
    use super::row_factors::{
        ConstantFactorRecipe, RowAffineAtom, RowAxisSlot, RowSquaredResidual, RowTensorRead, UnaryFactorRecipe,
    };

    let fx = PrepFixture::new();
    let descriptor = fx.descriptor();
    let (candidate, _, base_proof) = build_dials_scalar_phase2(&fx);
    let a_def = candidate.axes[0].def_id;
    let m_id = DefId(USER_DEF_ID_BASE + 90);
    let row_var = DefId(USER_DEF_ID_BASE + 91);
    let row_len_def = DefId(USER_DEF_ID_BASE + 92);
    let dyn_row_expr = fx.path(row_len_def, fx.int_ty);
    let dyn_source_id = dyn_row_expr.id;

    let build_axis_value_plan = |row_extent: RowExtentSpec| RowFactorPlan {
        row_var,
        row_extent,
        captured_tensors: vec![m_id],
        residuals: vec![RowSquaredResidual {
            weight: None,
            constant_atoms: vec![RowAffineAtom { coeff: 1, source: RowAtomSource::Constant }],
            axis_atoms: std::collections::BTreeMap::from([(
                0,
                vec![RowAffineAtom {
                    coeff: 1,
                    source: RowAtomSource::AxisRead(RowTensorRead {
                        expr_id: HirId(901),
                        tensor_def_id: m_id,
                        row_dim: 0,
                        axis_slot: Some(RowAxisSlot {
                            dim: 1,
                            axis_index: 0,
                            axis_def_id: a_def,
                            mode: RowAxisIndexMode::AxisValue,
                        }),
                        rank: 2,
                    }),
                }],
            )]),
        }],
        present_unary_axes: vec![0],
        present_pairs: Vec::new(),
        constant_recipe: ConstantFactorRecipe { scalar_constant: 0, residual_indices: vec![0], provenance: Vec::new() },
        unary_recipes: std::collections::BTreeMap::from([(
            0,
            UnaryFactorRecipe { axis_index: 0, axis_def_id: a_def, residual_indices: vec![0], provenance: Vec::new() },
        )]),
        pair_recipes: std::collections::BTreeMap::new(),
        provenance: Vec::new(),
    };

    let mut proof = base_proof;
    proof.table_cell_width = ProvenIntWidth::I64;
    proof.accumulator_width = ProvenIntWidth::I64;
    proof.preflight = Some(DynamicPreflightGuard {
        row_extent: 2,
        input_guards: vec![DynamicInputBounds {
            tensor_def_id: m_id,
            allowed_range: ExactIntRange { lo: -10, hi: 10 },
            provenance_safe_to_preflight: true,
        }],
    });

    // 1. Static(n) > guard.row_extent declines statically with ZERO MIR emitted and empty errors.
    {
        let static_too_big = build_axis_value_plan(RowExtentSpec::Static(3));
        let mut builder = FunctionBuilder::new(&fx.types);
        let _lm = add_param(&mut builder, 0, Some(m_id), fx.tensor_2x3_ty);
        let b0 = builder.fresh_block(Span::default());
        builder.switch_to(b0);
        let blocks_before = builder.blocks.len();
        let stmts_before = builder.blocks[0].statements.len();
        let locals_before = builder.storage.locals.len();
        let err = builder
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::RowSum { plan: &static_too_big, dynamic_row_extent_expr: None },
                proof: &proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            })
            .expect_err("Static(3) > guard.row_extent(2) must decline");
        assert_eq!(err, HostPrepDecline::BufferLengthOverflow);
        assert!(builder.errors.is_empty());
        assert_eq!(builder.blocks.len(), blocks_before);
        assert_eq!(builder.blocks[0].statements.len(), stmts_before);
        assert_eq!(builder.storage.locals.len(), locals_before);
    }

    // 2. Dynamic runtime tests for AxisValue read + preflight + row_extent + tensor shape bounds.
    let dyn_plan = build_axis_value_plan(RowExtentSpec::Dynamic { source_expr_id: dyn_source_id });
    let mut worker = FunctionBuilder::new(&fx.types);
    let _lm = add_param(&mut worker, 0, Some(m_id), fx.tensor_2x3_ty);
    let _lrow = add_param(&mut worker, 1, Some(row_len_def), fx.int_ty);
    let out_list_param = add_param(&mut worker, 2, None, fx.list_int_ty);

    let entry = worker.fresh_block(Span::default());
    worker.switch_to(entry);
    let tables = worker
        .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
            candidate: &candidate,
            descriptor: &descriptor,
            source: HostFactorSource::RowSum { plan: &dyn_plan, dynamic_row_extent_expr: Some(&dyn_row_expr) },
            proof: &proof,
            max_scratch_bytes: 1024,
            span: Span::default(),
        })
        .expect("dynamic AxisValue prep succeeds");
    assert_eq!(tables.layout.logical_cell_count, 4);
    emit_inspect_prepared_cells_to_list(&mut worker, &tables, out_list_param, &fx);
    worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let worker_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx.void_ty));

    // Caller reads [row_count, alloc_rows, alloc_cols, m01_val] from stdin, builds dynamic-shaped M, calls worker(1).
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

    let row_count_op = emit_read_stdin_i64(&mut caller, &fx);
    let alloc_rows_op = emit_read_stdin_i64(&mut caller, &fx);
    let alloc_cols_op = emit_read_stdin_i64(&mut caller, &fx);
    let m01_op = emit_read_stdin_i64(&mut caller, &fx);

    let m_seed = caller.construct_temp(
        MirAggregateKind::Tensor,
        MirAggregateFields::Ordered(Vec::new()),
        MirType::semantic(fx.tensor_2x3_ty),
        Span::default(),
    );
    let m_shape = caller
        .scan_index_list(vec![alloc_rows_op.clone(), alloc_cols_op.clone()], Span::default())
        .expect("shape");
    let m_created = caller.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
        vec![m_seed, MirOperand::Constant(MirConstant::Int(1)), m_shape],
        MirType::semantic(fx.tensor_2x3_ty),
        Span::default(),
    );
    let lm_local = caller.next_local_id();
    caller.storage.locals.push(MirLocalDecl {
        id: lm_local,
        name: None,
        ty: MirType::semantic(fx.tensor_2x3_ty),
        mutable: false,
        span: Span::default(),
    });
    caller.assign(
        MirPlace::local(lm_local),
        m_created,
        MirType::semantic(fx.tensor_2x3_ty),
        Span::default(),
    );
    // Write M[0, 1] = m01_val only when alloc_cols >= 2 (guarded via branch).
    let has_col1 = caller.binary_temp(
        MirBinOp::GtEq,
        alloc_cols_op,
        MirOperand::Constant(MirConstant::Int(2)),
        MirType::semantic(fx.bool_ty),
        Span::default(),
    );
    let set_block = caller.fresh_block(Span::default());
    let call_block = caller.fresh_block(Span::default());
    caller.terminate_current(
        MirTerminatorKind::Branch { condition: has_col1, then_block: set_block, else_block: call_block },
        Span::default(),
    );
    caller.switch_to(set_block);
    let coord01 = caller
        .scan_index_list(
            vec![
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Constant(MirConstant::Int(1)),
            ],
            Span::default(),
        )
        .expect("coord01");
    caller.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::TensorSet),
        vec![MirOperand::Place(MirPlace::local(lm_local)), coord01, m01_op],
        MirType::semantic(fx.void_ty),
        Span::default(),
    );
    caller.terminate_current(MirTerminatorKind::Goto(call_block), Span::default());

    caller.switch_to(call_block);
    caller.append_stmt(radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![
                MirOperand::Place(MirPlace::local(lm_local)),
                row_count_op,
                MirOperand::Place(MirPlace::local(out_list)),
            ],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx.void_ty));

    let program = MirProgram { functions: vec![caller_fn, worker_fn] };
    let interner = Interner::new();
    let ctx = MirValidationContext::new(&fx.types);
    validate_program(&program, &ctx).expect("MIR validates");
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, &interner, &symbols, &Default::default())
        .expect("compile AxisValue worker");

    let run_case = |row_count: i64, rows: i64, cols: i64, m01: i64| -> (Vec<i64>, usize) {
        RT.with(|cell| {
            cell.borrow_mut().reset(vec![
                row_count.to_string(),
                rows.to_string(),
                cols.to_string(),
                m01.to_string(),
            ]);
        });
        let status = unsafe { (jit.incipit())(std::ptr::null_mut()) };
        assert_eq!(status, 0);
        RT.with(|cell| {
            let st = cell.borrow();
            assert_eq!(st.frame_enter_count, st.frame_leave_count);
            assert_eq!(st.live_tensors_after_worker_leave, st.tensors_at_worker_enter);
            (st.lists[0].items.clone(), st.worker_tensor_create_count)
        })
    };

    // 2a. Valid AxisValue execution matches Phase 2 evaluate_tables cell-for-cell!
    // M = [[1, 3, 1], [1, 1, 1]] (fill 1 except M[0, 1] = 3), a in [0, 2, 1].
    let mut oracle_inputs = FxHashMap::default();
    oracle_inputs.insert(m_id, EvalTensorInput { shape: vec![2, 3], data: vec![1, 3, 1, 1, 1, 1] });
    let oracle_tables = dyn_plan
        .evaluate_tables(&descriptor, 2, &oracle_inputs)
        .expect("AxisValue oracle eval");
    let expected_cells = flatten_phase2_row_cells(&oracle_tables, &tables.layout);
    let (out_ok, creates_ok) = run_case(2, 2, 3, 3);
    assert_eq!(creates_ok, 1);
    assert_eq!(out_ok[0], 1);
    assert_eq!(&out_ok[1..5], expected_cells.as_slice());

    // 2b. Preflight fails under AxisValue when M[0, 1] = 99 (> 10) -> ready == false, 0 TensorCreate!
    let (out_preflight_fail, creates_preflight_fail) = run_case(2, 2, 3, 99);
    assert_eq!(out_preflight_fail, vec![0]);
    assert_eq!(
        creates_preflight_fail, 0,
        "AxisValue preflight fail must execute 0 TensorCreate"
    );

    // 2c. Runtime row_count = 3 > guard.row_extent = 2 -> ready == false, 0 TensorCreate!
    let (out_row_bound, creates_row_bound) = run_case(3, 3, 3, 3);
    assert_eq!(out_row_bound, vec![0]);
    assert_eq!(creates_row_bound, 0, "row_count > guard.row_extent must execute 0 TensorCreate");

    // 2d. Undersized tensor row extent (1x3 when row_count = 2) -> ready == false, 0 TensorCreate (no trap)!
    let (out_short_rows, creates_short_rows) = run_case(2, 1, 3, 3);
    assert_eq!(out_short_rows, vec![0]);
    assert_eq!(creates_short_rows, 0, "undersized row extent must execute 0 TensorCreate");

    // 2e. Undersized tensor column extent (2x2 when AxisValue decodes coord 2) -> ready == false, 0 TensorCreate (no trap)!
    let (out_short_cols, creates_short_cols) = run_case(2, 2, 2, 3);
    assert_eq!(out_short_cols, vec![0]);
    assert_eq!(
        creates_short_cols, 0,
        "undersized AxisValue col extent must execute 0 TensorCreate"
    );

    // 3. Out-of-bounds AxisValue axis value ([0, 2, 5] vs 2x3 M) without preflight declines cleanly at runtime!
    {
        let mut oob_types = TypeTable::new();
        ensure_host_scratch_types(&mut oob_types);
        let int_ty = oob_types.primitive(Primitive::Int);
        let void_ty = oob_types.primitive(Primitive::Void);
        let list_int_ty = oob_types.array(int_ty);
        let d2 = oob_types.intern_index(IndexExpr::Literal(2));
        let d3 = oob_types.intern_index(IndexExpr::Literal(3));
        let shape_2x3 = oob_types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
        let tensor_2x3_ty = oob_types.tensor_with_shape(int_ty, shape_2x3);
        let space_id = DefId(USER_DEF_ID_BASE + 95);
        let ax_id = DefId(USER_DEF_ID_BASE + 96);
        let spec = SpaceDomainSpec {
            space_def_id: space_id,
            type_param_names: Vec::new(),
            axes: vec![SpaceAxisSpec {
                def_id: ax_id,
                origin: None,
                name: Symbol(99),
                order: 0,
                ty: int_ty,
                domain: SpaceAxisDomain::Values(vec![
                    SpaceAxisValue::Int(0),
                    SpaceAxisValue::Int(2),
                    SpaceAxisValue::Int(5),
                ]),
                extent: d3,
                requires_runtime_uniqueness_check: false,
            }],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        };
        oob_types.register_space_domain(space_id, spec);
        let oob_desc = SpaceLoweringDescriptor::from_space_def(space_id, &oob_types)
            .expect("space")
            .expect("desc");
        let oob_plan = RowFactorPlan {
            row_var,
            row_extent: RowExtentSpec::Static(2),
            captured_tensors: vec![m_id],
            residuals: vec![RowSquaredResidual {
                weight: None,
                constant_atoms: Vec::new(),
                axis_atoms: std::collections::BTreeMap::from([(
                    0,
                    vec![RowAffineAtom {
                        coeff: 1,
                        source: RowAtomSource::AxisRead(RowTensorRead {
                            expr_id: HirId(950),
                            tensor_def_id: m_id,
                            row_dim: 0,
                            axis_slot: Some(RowAxisSlot {
                                dim: 1,
                                axis_index: 0,
                                axis_def_id: ax_id,
                                mode: RowAxisIndexMode::AxisValue,
                            }),
                            rank: 2,
                        }),
                    }],
                )]),
            }],
            present_unary_axes: vec![0],
            present_pairs: Vec::new(),
            constant_recipe: ConstantFactorRecipe {
                scalar_constant: 0,
                residual_indices: Vec::new(),
                provenance: Vec::new(),
            },
            unary_recipes: std::collections::BTreeMap::from([(
                0,
                UnaryFactorRecipe {
                    axis_index: 0,
                    axis_def_id: ax_id,
                    residual_indices: vec![0],
                    provenance: Vec::new(),
                },
            )]),
            pair_recipes: std::collections::BTreeMap::new(),
            provenance: Vec::new(),
        };
        let mut oob_proof = proof.clone();
        oob_proof.preflight = None;

        let mut worker = FunctionBuilder::new(&oob_types);
        let _lm = add_param(&mut worker, 0, Some(m_id), tensor_2x3_ty);
        let out_param = add_param(&mut worker, 1, None, list_int_ty);
        let w_entry = worker.fresh_block(Span::default());
        worker.switch_to(w_entry);
        let oob_tables = worker
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &oob_desc,
                source: HostFactorSource::RowSum { plan: &oob_plan, dynamic_row_extent_expr: None },
                proof: &oob_proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            })
            .expect("oob AxisValue MIR builds");
        emit_inspect_prepared_cells_to_list(&mut worker, &oob_tables, out_param, &fx);
        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let w_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(void_ty));

        let mut caller = FunctionBuilder::new(&oob_types);
        let c_entry = caller.fresh_block(Span::default());
        caller.switch_to(c_entry);
        let out_list = caller.next_local_id();
        let list_ty = MirType::semantic(list_int_ty);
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
        let lm = emit_create_filled_2d_tensor(&mut caller, &fx, 2, 3, &[1, 2, 3, 4, 5, 6], tensor_2x3_ty);
        caller.append_stmt(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![
                    MirOperand::Place(MirPlace::local(lm)),
                    MirOperand::Place(MirPlace::local(out_list)),
                ],
            },
            span: Span::default(),
        });
        caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let c_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(void_ty));

        let out_oob = compile_and_run(MirProgram { functions: vec![c_fn, w_fn] }, &oob_types, vec![]);
        assert_eq!(out_oob, vec![0], "out-of-bounds AxisValue coordinate must decline cleanly");
        RT.with(|cell| {
            assert_eq!(cell.borrow().worker_tensor_create_count, 0);
        });
    }
}

#[test]
fn space_opt_3_1_i128_negative_roundtrip_precancellation_and_u64_declines() {
    use super::row_factors::{ConstantFactorRecipe, RowAffineAtom, RowSquaredResidual, RowTensorRead};

    let fx = PrepFixture::new();
    let descriptor = fx.descriptor();
    let (candidate, normalized, proof) = build_dials_scalar_phase2(&fx);

    // 1. Negative i128 round-trip (< i64::MIN, negative hi AND high-bit-set lo)
    {
        let neg_huge = (-2_i128 << 64) | i128::from(0x8000_0000_0000_0005_u64); // hi=-2, lo bit63=1 (< i64::MIN)
        let neg_ten_e18 = -10_000_000_000_000_000_000_i128; // hi=-1, lo > 0 (< i64::MIN)
        let neg_below_min = i128::from(i64::MIN) - 1; // hi=-1, lo=i64::MAX
        let neg_one = -1_i128; // hi=-1, lo=-1

        let mut wide_norm = normalized.clone();
        wide_norm.constant = neg_huge;
        if let Some(u0) = wide_norm.unary.get_mut(&0) {
            u0.square_coeff = neg_ten_e18;
            u0.linear_coeff = 0;
        }
        if let Some(u1) = wide_norm.unary.get_mut(&1) {
            u1.square_coeff = 0;
            u1.linear_coeff = neg_one;
        }
        if let Some(p01) = wide_norm.pairs.get_mut(&(0, 1)) {
            p01.coeff = neg_below_min;
        }
        let mut wide_proof = proof.clone();
        wide_proof.table_cell_width = ProvenIntWidth::I128;
        wide_proof.accumulator_width = ProvenIntWidth::I128;

        let mut builder = FunctionBuilder::new(&fx.types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);

        let out_list = builder.next_local_id();
        let list_ty = MirType::semantic(fx.list_int_ty);
        builder.storage.locals.push(MirLocalDecl {
            id: out_list,
            name: None,
            ty: list_ty,
            mutable: true,
            span: Span::default(),
        });
        let empty_list = builder.construct_temp(
            MirAggregateKind::Array,
            MirAggregateFields::Ordered(Vec::new()),
            list_ty,
            Span::default(),
        );
        builder.assign(MirPlace::local(out_list), empty_list, list_ty, Span::default());

        let tables = builder
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::Scalar(&wide_norm),
                proof: &wide_proof,
                max_scratch_bytes: 2048,
                span: Span::default(),
            })
            .expect("negative i128 prep succeeds");
        emit_inspect_prepared_cells_to_list(&mut builder, &tables, out_list, &fx);
        builder.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let func = finalize_builder(builder, MirFunctionId(0), MirType::semantic(fx.void_ty));

        let output = compile_and_run(MirProgram { functions: vec![func] }, &fx.types, vec![]);
        assert_eq!(output[0], 1);
        let mut cells = Vec::with_capacity(30);
        for i in 0..30 {
            let lo = output[1 + 2 * i];
            let hi = output[1 + 2 * i + 1];
            cells.push((i128::from(hi) << 64) | i128::from(lo.cast_unsigned()));
        }
        assert_eq!(cells[0], neg_huge);
        // axis 0 pos 2 has value 1 -> neg_ten_e18 * 1^2
        let u0_off = tables.layout.unary[&0].slice.offset_cells as usize;
        assert_eq!(cells[u0_off + 2], neg_ten_e18);
        // axis 0 pos 1 has value 2 -> neg_ten_e18 * 4
        assert_eq!(cells[u0_off + 1], neg_ten_e18 * 4);
        // axis 1 pos 1 has value 1 -> neg_one * 1
        let u1_off = tables.layout.unary[&1].slice.offset_cells as usize;
        assert_eq!(cells[u1_off + 1], neg_one);
        // pair (0, 1) pos (1, 2) -> values (2, 3) -> 6 * neg_below_min
        let p01_off = tables.layout.pairs[&(0, 1)].slice.offset_cells as usize;
        assert_eq!(cells[p01_off + 3 + 2], neg_below_min * 6);
    }

    // 2. I128 accumulation narrowing to I64 cells with pre-cancellation intermediate > i64::MAX.
    {
        let mut narrow_proof = proof.clone();
        narrow_proof.table_cell_width = ProvenIntWidth::I64;
        narrow_proof.accumulator_width = ProvenIntWidth::I128;

        let w_id = DefId(USER_DEF_ID_BASE + 101);
        let c_id = DefId(USER_DEF_ID_BASE + 102);
        let row_var = DefId(USER_DEF_ID_BASE + 103);
        let mut fx2 = PrepFixture::new();
        let d2 = fx2.types.intern_index(IndexExpr::Literal(2));
        let shape_2_1d = fx2.types.intern_index(IndexExpr::Tuple(vec![d2]));
        let tensor_2_1d_ty = fx2.types.tensor_with_shape(fx2.int_ty, shape_2_1d);

        // W[0]*C[0]^2 + W[1]*C[1]^2 + 77 where W=[2, -2], C=[3_000_000_000, 3_000_000_000]:
        // Row 0 intermediate = +18_000_000_000_000_000_077 (> i64::MAX!), canceled by row 1 back to 77!
        let cancel_plan = RowFactorPlan {
            row_var,
            row_extent: RowExtentSpec::Static(2),
            captured_tensors: vec![w_id, c_id],
            residuals: vec![RowSquaredResidual {
                weight: Some(RowWeightTerm::RowRead(RowTensorRead {
                    expr_id: HirId(1001),
                    tensor_def_id: w_id,
                    row_dim: 0,
                    axis_slot: None,
                    rank: 1,
                })),
                constant_atoms: vec![RowAffineAtom {
                    coeff: 1,
                    source: RowAtomSource::RowOnlyRead(RowTensorRead {
                        expr_id: HirId(1002),
                        tensor_def_id: c_id,
                        row_dim: 0,
                        axis_slot: None,
                        rank: 1,
                    }),
                }],
                axis_atoms: std::collections::BTreeMap::new(),
            }],
            present_unary_axes: Vec::new(),
            present_pairs: Vec::new(),
            constant_recipe: ConstantFactorRecipe {
                scalar_constant: 77,
                residual_indices: vec![0],
                provenance: Vec::new(),
            },
            unary_recipes: std::collections::BTreeMap::new(),
            pair_recipes: std::collections::BTreeMap::new(),
            provenance: Vec::new(),
        };

        let mut worker = FunctionBuilder::new(&fx2.types);
        let _lw = add_param(&mut worker, 0, Some(w_id), tensor_2_1d_ty);
        let _lc = add_param(&mut worker, 1, Some(c_id), tensor_2_1d_ty);
        let out_param = add_param(&mut worker, 2, None, fx2.list_int_ty);

        let entry = worker.fresh_block(Span::default());
        worker.switch_to(entry);
        let tables = worker
            .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                candidate: &candidate,
                descriptor: &descriptor,
                source: HostFactorSource::RowSum { plan: &cancel_plan, dynamic_row_extent_expr: None },
                proof: &narrow_proof,
                max_scratch_bytes: 1024,
                span: Span::default(),
            })
            .expect("i128 precancellation prep succeeds");
        assert_eq!(tables.cell_width, ProvenIntWidth::I64);
        assert_eq!(tables.accumulator_width, ProvenIntWidth::I128);
        assert_eq!(tables.layout.padded_total_bytes, 8, "I64 backing uses 1 word/cell");
        emit_inspect_prepared_cells_to_list(&mut worker, &tables, out_param, &fx2);
        worker.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let w_fn = finalize_builder(worker, MirFunctionId(1), MirType::semantic(fx2.void_ty));
        assert!(
            w_fn.locals
                .iter()
                .any(|l| l.ty.semantic_id() == fx2.i128_ty),
            "accumulator must use i128 MIR local"
        );

        let mut caller = FunctionBuilder::new(&fx2.types);
        let c_entry = caller.fresh_block(Span::default());
        caller.switch_to(c_entry);
        let out_list = caller.next_local_id();
        let list_ty = MirType::semantic(fx2.list_int_ty);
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

        let mk_1d = |caller: &mut FunctionBuilder<'_>, v0: i64, v1: i64| -> MirLocalId {
            let seed = caller.construct_temp(
                MirAggregateKind::Tensor,
                MirAggregateFields::Ordered(Vec::new()),
                MirType::semantic(tensor_2_1d_ty),
                Span::default(),
            );
            let shape = caller
                .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(2))], Span::default())
                .expect("shape");
            let created = caller.runtime_call_value(
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![seed, MirOperand::Constant(MirConstant::Int(0)), shape],
                MirType::semantic(tensor_2_1d_ty),
                Span::default(),
            );
            let loc = caller.next_local_id();
            caller.storage.locals.push(MirLocalDecl {
                id: loc,
                name: None,
                ty: MirType::semantic(tensor_2_1d_ty),
                mutable: false,
                span: Span::default(),
            });
            caller.assign(
                MirPlace::local(loc),
                created,
                MirType::semantic(tensor_2_1d_ty),
                Span::default(),
            );
            for (idx, v) in [(0i64, v0), (1, v1)] {
                let coord = caller
                    .scan_index_list(vec![MirOperand::Constant(MirConstant::Int(idx))], Span::default())
                    .expect("coord");
                caller.runtime_call_value(
                    MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                    vec![
                        MirOperand::Place(MirPlace::local(loc)),
                        coord,
                        MirOperand::Constant(MirConstant::Int(v)),
                    ],
                    MirType::semantic(fx2.void_ty),
                    Span::default(),
                );
            }
            loc
        };

        let lw = mk_1d(&mut caller, 2, -2);
        let lc = mk_1d(&mut caller, 3_000_000_000, 3_000_000_000);
        caller.append_stmt(radix_mir::MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![
                    MirOperand::Place(MirPlace::local(lw)),
                    MirOperand::Place(MirPlace::local(lc)),
                    MirOperand::Place(MirPlace::local(out_list)),
                ],
            },
            span: Span::default(),
        });
        caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let c_fn = finalize_builder(caller, MirFunctionId(0), MirType::semantic(fx2.void_ty));

        let output = compile_and_run(MirProgram { functions: vec![c_fn, w_fn] }, &fx2.types, vec![]);
        assert_eq!(output[0], 1);
        let val = (i128::from(output[2]) << 64) | i128::from(output[1].cast_unsigned());
        assert_eq!(val, 77);
    }

    // 3. Static declines for u64 (Primitive::Unsigned and NumericWidth::U64) with zero MIR and empty errors.
    {
        let mut u_types = TypeTable::new();
        ensure_host_scratch_types(&mut u_types);
        let u_int_ty = u_types.primitive(Primitive::Int);
        let uint_prim = u_types.primitive(Primitive::Unsigned);
        let u64_ty = u_types.sized_numeric(Primitive::Int, NumericWidth::U64);
        let d2 = u_types.intern_index(IndexExpr::Literal(2));
        let d3 = u_types.intern_index(IndexExpr::Literal(3));
        let shape_2 = u_types.intern_index(IndexExpr::Tuple(vec![d2]));
        let shape_2x3 = u_types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
        let shape_2x2 = u_types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
        let ok_t_ty = u_types.tensor_with_shape(u_int_ty, shape_2);
        let ok_2x3 = u_types.tensor_with_shape(u_int_ty, shape_2x3);
        let ok_2x2 = u_types.tensor_with_shape(u_int_ty, shape_2x2);

        for bad_ty in [uint_prim, u64_ty] {
            // 3a. u64 captured tensor element type
            let (_, plan, row_proof, a_id, b_id, c_id, t_id, _, _) = build_dials_row_phase2(&fx, false);
            let bad_t_ty = u_types.tensor_with_shape(bad_ty, shape_2);
            let mut b1 = FunctionBuilder::new(&u_types);
            add_param(&mut b1, 0, Some(a_id), ok_2x3);
            add_param(&mut b1, 1, Some(b_id), ok_2x3);
            add_param(&mut b1, 2, Some(c_id), ok_2x2);
            add_param(&mut b1, 3, Some(t_id), bad_t_ty);
            let blk = b1.fresh_block(Span::default());
            b1.switch_to(blk);
            let err = b1
                .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                    candidate: &candidate,
                    descriptor: &descriptor,
                    source: HostFactorSource::RowSum { plan: &plan, dynamic_row_extent_expr: None },
                    proof: &row_proof,
                    max_scratch_bytes: 1024,
                    span: Span::default(),
                })
                .expect_err("u64 tensor must decline");
            assert_eq!(err, HostPrepDecline::UnsupportedWidth);
            assert!(b1.errors.is_empty());
            assert_eq!(b1.blocks.len(), 1);
            assert!(b1.blocks[0].statements.is_empty());

            // 3b. u64 dynamic row extent expression
            let row_def = DefId(USER_DEF_ID_BASE + 120);
            let bad_row_expr = HirExpression {
                id: HirId(1200),
                kind: HirExpressionKind::Path(row_def),
                ty: Some(bad_ty),
                span: Span::default(),
            };
            let (_, dyn_plan, dyn_proof, da, db, dc, dt, _, _) = build_dials_row_phase2(&fx, true);
            let mut b2 = FunctionBuilder::new(&u_types);
            add_param(&mut b2, 0, Some(da), ok_2x3);
            add_param(&mut b2, 1, Some(db), ok_2x3);
            add_param(&mut b2, 2, Some(dc), ok_2x2);
            add_param(&mut b2, 3, Some(dt), ok_t_ty);
            add_param(&mut b2, 4, Some(row_def), bad_ty);
            let blk2 = b2.fresh_block(Span::default());
            b2.switch_to(blk2);
            let dyn_plan_matching =
                RowFactorPlan { row_extent: RowExtentSpec::Dynamic { source_expr_id: bad_row_expr.id }, ..dyn_plan };
            let err2 = b2
                .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                    candidate: &candidate,
                    descriptor: &descriptor,
                    source: HostFactorSource::RowSum {
                        plan: &dyn_plan_matching,
                        dynamic_row_extent_expr: Some(&bad_row_expr),
                    },
                    proof: &dyn_proof,
                    max_scratch_bytes: 1024,
                    span: Span::default(),
                })
                .expect_err("u64 dynamic row extent must decline");
            assert_eq!(err2, HostPrepDecline::UnsupportedWidth);
            assert!(b2.errors.is_empty());
            assert_eq!(b2.blocks.len(), 1);
            assert!(b2.blocks[0].statements.is_empty());

            // 3c. u64 axis type
            let mut bad_desc = descriptor.clone();
            bad_desc.spec.axes[0].ty = bad_ty;
            let mut b3 = FunctionBuilder::new(&u_types);
            let blk3 = b3.fresh_block(Span::default());
            b3.switch_to(blk3);
            let err3 = b3
                .emit_prepare_host_factor_tables(&HostFactorPrepRequest {
                    candidate: &candidate,
                    descriptor: &bad_desc,
                    source: HostFactorSource::Scalar(&normalized),
                    proof: &proof,
                    max_scratch_bytes: 1024,
                    span: Span::default(),
                })
                .expect_err("u64 axis type must decline");
            assert_eq!(err3, HostPrepDecline::UnsupportedAxisDecode(0));
            assert!(b3.errors.is_empty());
            assert_eq!(b3.blocks.len(), 1);
            assert!(b3.blocks[0].statements.is_empty());
        }
    }
}
