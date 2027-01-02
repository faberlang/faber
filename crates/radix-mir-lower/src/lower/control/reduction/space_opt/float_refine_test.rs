use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::candidate::{
    ExtremumDirection, NanOrderingPolicy, SpaceExtremumCandidate, SpaceExtremumOp, TieBreakPolicy,
};
use crate::lower::control::reduction::space_opt::float_contract::{
    FloatComparisonContract, FloatContractionPolicy, FloatDeterminismMode, FloatEvalPolicyIdentity,
    FloatEvaluationContract, FloatScalarWidth, FloatTargetKind, FloatWideningMode, SignedZeroRule,
};
use crate::lower::control::reduction::space_opt::float_enclosure::{
    FloatAffineRow, FloatAffineRowProblem, FloatFactorTableInput, prove_host_float_enclosure,
    prove_prefactored_float_enclosure,
};
use crate::lower::control::reduction::space_opt::float_screen::{
    FixedPointScale, FixedPointScreenConfig, FixedPointScreenPlan, ScreenCarrierWidth, ScreeningCenteringMode,
};
use crate::lower::control::reduction::space_opt::host_bounded::HostPrefixOrder;
use crate::lower::control::reduction::space_opt::host_prep::ensure_host_scratch_types;
use crate::lower::control::reduction::space_opt::layout::{FactorLayoutConfig, FactorLayoutRequest, FactorTableLayout};
use crate::lower::control::reduction::space_opt::normalize::TermProvenance;
use crate::lower::control::reduction::space_opt::safety::{ReuseLegality, SpaceSafetyReport};
use crate::lower::space::SpaceLoweringDescriptor;
use crate::lower::{MirLocalDecl, MirParam, MirParamMode};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLiteral, HirReductionOp, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::abi::kernel_vocabulary::GRID_REDUCE_WORKGROUP;
use radix_mir::{
    MirAggregateFields, MirAggregateKind, MirBinOp, MirCallee, MirCollectionOp, MirConstant, MirFunction,
    MirFunctionId, MirIntrinsic, MirLocalId, MirOperand, MirOptionOp, MirOptionUnwrapMode, MirPlace, MirProgram,
    MirProjection, MirStatementKind, MirTerminatorKind, MirType, MirUnOp, MirValidationContext, MirValueKind,
    ValidatedMir, validate_program,
};
use radix_mir_clif::abi;
use radix_types::{
    DensePosition, IndexExpr, NumericWidth, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec,
    SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateUnOp, SpaceRef, Type, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;

// ============================================================================
// In-process CLIF JIT runtime for float refinement tests
// ============================================================================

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
    texts: Vec<Box<[u64]>>,
    stdin_queue: VecDeque<String>,
    frame_enter_count: usize,
    frame_leave_count: usize,
    worker_frame_depth: Option<usize>,
    total_tensor_create_count: usize,
    worker_tensor_create_count: usize,
    worker_max_tensor_len: usize,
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
            worker_frame_depth: None,
            total_tensor_create_count: 0,
            worker_tensor_create_count: 0,
            worker_max_tensor_len: 0,
        }
    }
}

impl RuntimeState {
    fn reset(&mut self) {
        while let Some(frame) = self.frames.pop() {
            if !frame.ptr.is_null() {
                unsafe {
                    drop(Vec::from_raw_parts(frame.ptr, frame.len, frame.len));
                }
            }
        }
        *self = Self::default();
    }

    fn sweep_unrooted_tensors(&mut self) {
        let mut live = std::collections::HashSet::new();
        for frame in &self.frames {
            if !frame.ptr.is_null() && frame.len > 0 {
                let slice = unsafe { std::slice::from_raw_parts(frame.ptr, frame.len) };
                for &word in slice {
                    if word > 0 {
                        live.insert(word);
                    }
                }
            }
        }
        self.tensors.retain(|handle, _| live.contains(handle));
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

unsafe extern "C" fn rt_abort_text(_: *const c_void, _ptr: *const u8) -> ! {
    panic!("CLIF runtime abort");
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

unsafe extern "C" fn rt_read_all(_: *const c_void) -> *const u8 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let next = st.stdin_queue.pop_front().unwrap_or_default();
        unsafe { alloc_rt_text(&mut st, next.as_bytes()) }
    })
}

unsafe extern "C" fn rt_opt_some(_: *const c_void, tag: i32, bits: i64) -> *mut c_void {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        let mut opt = Box::new(JitOptCell { _tag: tag, bits });
        let ptr = (&raw mut *opt).cast::<c_void>();
        st.opts.push(opt);
        ptr
    })
}

unsafe extern "C" fn rt_opt_bits(_: *const c_void, ptr: *const c_void) -> i64 {
    unsafe { (*ptr.cast::<JitOptCell>()).bits }
}

unsafe extern "C" fn rt_opt_bits_or(_: *const c_void, ptr: *const c_void, default_bits: i64) -> i64 {
    if ptr.is_null() {
        default_bits
    } else {
        unsafe { (*ptr.cast::<JitOptCell>()).bits }
    }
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

unsafe extern "C" fn rt_list_push(_: *const c_void, list_ptr: *mut c_void, tag: i32, bits: i64) {
    unsafe { (&mut *list_ptr.cast::<JitList>()).push(tag, bits) };
}

unsafe extern "C" fn rt_list_len(_: *const c_void, list_ptr: *const c_void) -> i64 {
    i64::try_from(unsafe { &*list_ptr.cast::<JitList>() }.backing.len()).unwrap_or(0)
}

unsafe extern "C" fn rt_list_get(_: *const c_void, list_ptr: *const c_void, index: i64) -> i64 {
    let idx = usize::try_from(index).expect("list index >= 0");
    unsafe { &*list_ptr.cast::<JitList>() }.backing[idx].bits
}

unsafe extern "C" fn rt_frame_enter(_: *const c_void, word_count: i64) -> *mut i64 {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.frame_enter_count += 1;
        if st.frame_enter_count == 1 && st.worker_frame_depth.is_none() {
            st.worker_frame_depth = Some(st.frames.len() + 1);
        }
        let len = usize::try_from(word_count).unwrap_or(0);
        if len == 0 {
            st.frames
                .push(FrameAlloc { ptr: std::ptr::null_mut(), len: 0 });
            return std::ptr::null_mut();
        }
        let mut buf = vec![0i64; len];
        let ptr = buf.as_mut_ptr();
        std::mem::forget(buf);
        st.frames.push(FrameAlloc { ptr, len });
        ptr
    })
}

unsafe extern "C" fn rt_frame_leave(_: *const c_void, _ptr: *mut i64, _word_count: i64) {
    RT.with(|cell| {
        let mut st = cell.borrow_mut();
        st.frame_leave_count += 1;
        if st.worker_frame_depth == Some(st.frames.len()) {
            st.worker_frame_depth = None;
        }
        if let Some(frame) = st.frames.pop()
            && !frame.ptr.is_null()
        {
            unsafe {
                drop(Vec::from_raw_parts(frame.ptr, frame.len, frame.len));
            }
        }
        st.sweep_unrooted_tensors();
    });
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
        if st.worker_frame_depth.is_some() {
            st.worker_tensor_create_count += 1;
            st.worker_max_tensor_len = st.worker_max_tensor_len.max(total);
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
        (abi::LIST_NEW.name, rt_list_new as *const u8),
        (abi::LIST_PUSH.name, rt_list_push as *const u8),
        (abi::LIST_LEN.name, rt_list_len as *const u8),
        (abi::LIST_GET.name, rt_list_get as *const u8),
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
// Pure-Rust fixture helpers
// ============================================================================

fn make_descriptor_from_axes(
    space_offset: u32,
    axis_values: &[Vec<f64>],
    predicate: SpacePredicateExpr,
) -> SpaceLoweringDescriptor {
    let mut types = TypeTable::new();
    let f64_ty = types.primitive(Primitive::Float);
    let space_def_id = DefId(USER_DEF_ID_BASE + space_offset);
    let axes = axis_values
        .iter()
        .enumerate()
        .map(|(idx, vals)| {
            let domain = SpaceAxisDomain::Values(
                vals.iter()
                    .map(|v| SpaceAxisValue::FloatBits(v.to_bits()))
                    .collect(),
            );
            SpaceAxisSpec {
                def_id: DefId(USER_DEF_ID_BASE + space_offset + 1 + u32::try_from(idx).unwrap_or(0)),
                origin: None,
                name: Symbol(200 + u32::try_from(idx).unwrap_or(0)),
                order: u32::try_from(idx).unwrap_or(0),
                ty: f64_ty,
                domain,
                extent: types.intern_index(IndexExpr::Literal(vals.len() as u64)),
                requires_runtime_uniqueness_check: false,
            }
        })
        .collect();
    let spec = SpaceDomainSpec { space_def_id, type_param_names: Vec::new(), axes, methods: Vec::new(), predicate };
    types.register_space_domain(space_def_id, spec);
    SpaceLoweringDescriptor::from_space_def(space_def_id, &types)
        .expect("registered space")
        .expect("concrete descriptor")
}

fn make_host_contract(direction: ExtremumDirection) -> FloatEvaluationContract {
    FloatEvaluationContract {
        candidate_id: HirId(900),
        policy: FloatEvalPolicyIdentity {
            target: FloatTargetKind::HostClif,
            determinism: FloatDeterminismMode::Deterministic,
            widening: FloatWideningMode::ExactBinary64PerOperation,
            implicit_host_widening_enabled: false,
            default_contraction: FloatContractionPolicy::ExplicitFmaOnly,
            comparison: FloatComparisonContract {
                direction,
                tie_break: TieBreakPolicy::FirstByDeclarationOrdinal,
                nan_ordering: NanOrderingPolicy::ReplaceNanWithNumeric,
                signed_zero_rule: SignedZeroRule::PreserveFirstSeenSign,
            },
            is_device_callable: false,
            ordered_partials: GRID_REDUCE_WORKGROUP,
            use_exact_dyadic_sum: false,
        },
        factoring_admitted: false,
        term_width: FloatScalarWidth::F64,
        result_width: FloatScalarWidth::F64,
        operand_widths: Vec::new(),
        rounding_boundaries: Vec::new(),
        exceptional_value_risks: Vec::new(),
        unsupported_ops: Vec::new(),
    }
}

fn simple_safety(legality: ReuseLegality, domain_empty: bool) -> SpaceSafetyReport {
    SpaceSafetyReport {
        legality,
        expr_safety: Default::default(),
        captured_inputs: Default::default(),
        domain_empty,
        admitted_member_count: None,
    }
}

fn prefactored_score(input: &FloatFactorTableInput, axis_indices: &[u64]) -> f64 {
    let mut sum = input.constant;
    for (&axis, vals) in &input.unary_cells {
        sum += vals[axis_indices[axis] as usize];
    }
    for (&(l, r), vals) in &input.pair_cells {
        let rext = input.layout.extents[r] as usize;
        sum += vals[(axis_indices[l] as usize) * rext + (axis_indices[r] as usize)];
    }
    sum
}

fn direct_exhaustive_ref<E>(
    descriptor: &SpaceLoweringDescriptor,
    direction: ExtremumDirection,
    mut eval: impl FnMut(&radix_types::DecodedSpacePoint) -> Result<f64, E>,
) -> Result<(Option<FloatDirectWinner>, u64), E> {
    let mut best: Option<FloatDirectWinner> = None;
    let mut count = 0_u64;
    for ord in 0..descriptor.capacity() {
        let pt = descriptor
            .decode_dense_position(DensePosition(ord))
            .expect("decode");
        if !pt.is_member {
            continue;
        }
        count += 1;
        let score = eval(&pt)?;
        let cur = best.as_ref().map(|w| (w.score, w.dense_position));
        if direct_float_candidate_beats(direction, cur, score, pt.dense_position) {
            best = Some(FloatDirectWinner {
                score,
                dense_position: pt.dense_position,
                axis_indices: pt.axis_indices,
                coordinates: pt.coordinates,
            });
        }
    }
    Ok((best, count))
}

fn negate_factor_input(src: &FloatFactorTableInput) -> FloatFactorTableInput {
    FloatFactorTableInput {
        layout: src.layout.clone(),
        constant: -src.constant,
        unary_cells: src
            .unary_cells
            .iter()
            .map(|(&k, v)| (k, v.iter().map(|&x| -x).collect()))
            .collect(),
        pair_cells: src
            .pair_cells
            .iter()
            .map(|(&k, v)| (k, v.iter().map(|&x| -x).collect()))
            .collect(),
        provenance: src.provenance.clone(),
    }
}

// ============================================================================
// Acceptance Case 1:
// Coarse screening reversal, later tied seed + reversed prefix order,
// Min/ArgMin & Max/ArgMax, FixedPointScreened & Unscreened
// ============================================================================

#[test]
fn space_opt_5_4_coarse_screen_reversal_later_tied_seed_and_reversed_order() {
    // Domain: [3, 2, 3] = 18 dense points, 15 legal members (mask excludes a=1, b=1 -> 3 holes).
    // At coarse scale S = 1 (scale_exp = 0), m = 3 (zero constant omitted):
    // - Prefix a = 0 (ords 0..6):
    //   - (0, 0, 0) ord=0: u0=-0.125 (q=-1), u1=-0.125 (q=-1), u2=0.125 (q=0), p01=0.875 (q=0) => Q=-2, direct=0.75
    //   - (0, 0, 1) ord=1: => Q=-2, direct=0.75
    //   - (0, 0, 2) ord=2: u2=5.0 (q=5) => Q=3, direct=5.625 (point-skipped!)
    //   - (0, 1, *) ords 3..5: u1=3.0 (q=3) => Q>=2 (point-skipped!)
    // - Prefix a = 1 (ords 6..12, b=1 masked out -> legal ords 6, 7, 8):
    //   - (1, 0, 0) ord=6: u0=0.125 (q=0), u1=-0.125 (q=-1), u2=0.125 (q=0), p01=0.375 (q=0) => Q=-1, direct=0.50 (TIE WINNER #1 — EARLIER!)
    //   - (1, 0, 1) ord=7: => Q=-1, direct=0.50 (TIE WINNER #2 — LATER!)
    //   - (1, 0, 2) ord=8: u2=5.0 (q=5) => Q=4, iv=[4, 7], direct=5.375 (point-skipped!)
    // - Prefix a = 2 (ords 12..18):
    //   - u0[2]=5.0 (q=5) -> prefix_lo >= 4.875 > incumbent -> ENTIRE PREFIX PRUNED!
    let pred = SpacePredicateExpr::Unary {
        op: SpacePredicateUnOp::Not,
        operand: Box::new(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::And,
            lhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(1.0_f64.to_bits()))),
            }),
            rhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(1)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(1.0_f64.to_bits()))),
            }),
        }),
    };
    let desc = make_descriptor_from_axes(100, &[vec![0.0, 1.0, 2.0], vec![0.0, 1.0], vec![0.0, 1.0, 2.0]], pred);
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 2, 3],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout");

    let min_input = FloatFactorTableInput {
        layout: layout.clone(),
        constant: 0.0,
        unary_cells: BTreeMap::from([
            (0, vec![-0.125, 0.125, 5.0]),
            (1, vec![-0.125, 3.0]),
            (2, vec![0.125, 0.125, 5.0]),
        ]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.875, 0.0, 0.375, 0.0, 0.0, 0.0])]),
        provenance: vec![TermProvenance { expr_id: HirId(901), helper_callee: None }],
    };

    let s1 = FixedPointScale::new(0).expect("S = 1");

    // Verify invalid/non-member InjectedPosition rejection
    let min_contract = make_host_contract(ExtremumDirection::Min);
    let min_enc =
        prove_prefactored_float_enclosure(&min_input, &desc, &safety, &min_contract, 1, ExtremumDirection::Min)
            .expect("min enc");
    assert_eq!(
        run_host_float_refinement(
            &desc,
            ExtremumDirection::Min,
            FloatRefinementMode::Unscreened(&min_enc),
            HostPrefixOrder::Forward,
            FloatRefinementSeedMode::InjectedPosition(9), // (1, 1, 0) is masked out!
            |pt| Ok::<f64, ()>(prefactored_score(&min_input, &pt.axis_indices)),
        ),
        Err(FloatRefinementError::InvalidSeedPosition(9))
    );
    assert_eq!(
        run_host_float_refinement(
            &desc,
            ExtremumDirection::Min,
            FloatRefinementMode::Unscreened(&min_enc),
            HostPrefixOrder::Forward,
            FloatRefinementSeedMode::InjectedPosition(99),
            |pt| Ok::<f64, ()>(prefactored_score(&min_input, &pt.axis_indices)),
        ),
        Err(FloatRefinementError::InvalidSeedPosition(99))
    );

    for direction in [ExtremumDirection::Min, ExtremumDirection::Max] {
        let input = if direction == ExtremumDirection::Min {
            min_input.clone()
        } else {
            negate_factor_input(&min_input)
        };
        let contract = make_host_contract(direction);
        let enc_plan =
            prove_prefactored_float_enclosure(&input, &desc, &safety, &contract, 1, direction).expect("enc plan");
        let screen_plan = FixedPointScreenPlan::from_enclosure(
            &enc_plan,
            &desc,
            &safety,
            FixedPointScreenConfig {
                scale: s1,
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: true,
            },
        )
        .expect("screen plan");

        // Confirm coarse Q reversal/tie behavior on Min (ord=6 has worse Q=-1 than ord=0 Q=-2, yet wins!)
        if direction == ExtremumDirection::Min {
            let ScreenedEvaluation::Bounded { screened_sum_q: q0, interval: iv0 } =
                screen_plan.screen_point(&[0, 0, 0])
            else {
                panic!("bounded ord 0");
            };
            let ScreenedEvaluation::Bounded { screened_sum_q: q6, interval: iv6 } =
                screen_plan.screen_point(&[1, 0, 0])
            else {
                panic!("bounded ord 6");
            };
            assert!(q6 > q0, "screened runner-up q6={q6} must be worse than q0={q0}");
            assert!(iv6.lo <= prefactored_score(&input, &[0, 0, 0]));
            assert!(prefactored_score(&input, &[1, 0, 0]) < prefactored_score(&input, &[0, 0, 0]));
            assert!(iv0.contains(prefactored_score(&input, &[0, 0, 0])));
        }

        let (expected_winner, legal_count) = direct_exhaustive_ref(&desc, direction, |pt| {
            Ok::<f64, ()>(prefactored_score(&input, &pt.axis_indices))
        })
        .expect("ref");
        let expected = expected_winner.expect("non-empty winner");
        assert_eq!(expected.dense_position, DensePosition(6)); // earlier tied optimum (1, 0, 0)
        assert_eq!(legal_count, 15);

        for mode in [
            FloatRefinementMode::Unscreened(&enc_plan),
            FloatRefinementMode::FixedPointScreened(&screen_plan),
        ] {
            for order in [HostPrefixOrder::Forward, HostPrefixOrder::Reversed] {
                for seed in [
                    FloatRefinementSeedMode::None,
                    FloatRefinementSeedMode::FirstFeasible { max_probes: 24 },
                    // Inject the LATER tied optimum ord=7 (1, 0, 1) — ord=6 MUST still win!
                    FloatRefinementSeedMode::InjectedPosition(7),
                ] {
                    let out = run_host_float_refinement(&desc, direction, mode, order, seed, |pt| {
                        Ok::<f64, ()>(prefactored_score(&input, &pt.axis_indices))
                    })
                    .expect("refinement succeeds");

                    assert!(!out.stats.fell_back_to_direct);
                    let winner = out.winner.expect("winner");
                    assert_eq!(winner.score.to_bits(), expected.score.to_bits());
                    assert_eq!(winner.dense_position, DensePosition(6));
                    assert_eq!(winner.axis_indices, vec![1, 0, 0]);

                    let expected_seeds = match seed {
                        FloatRefinementSeedMode::None => 0,
                        FloatRefinementSeedMode::FirstFeasible { .. }
                        | FloatRefinementSeedMode::InjectedPosition(_) => 1,
                    };
                    assert_eq!(out.stats.seed_replays, expected_seeds);
                    assert_eq!(out.stats.prefixes_pruned + out.stats.prefixes_retained, 3);

                    // When prefix a=2 is not visited first without seed, it is pruned;
                    // in Reversed order with InjectedPosition(7), prefix a=2 is ALSO pruned!
                    if !(order == HostPrefixOrder::Reversed && seed == FloatRefinementSeedMode::None) {
                        assert!(
                            out.stats.prefixes_pruned >= 1,
                            "expected prefix pruning for mode={mode:?}, order={order:?}, seed={seed:?}"
                        );
                    }
                    assert!(
                        out.stats.directly_replayed_points < out.stats.screened_points,
                        "expected point screening to skip strictly worse points: replayed={} screened={}",
                        out.stats.directly_replayed_points,
                        out.stats.screened_points
                    );
                }
            }
        }
    }
}

// ============================================================================
// Acceptance Case 2:
// All-overlapping intervals (O(1) bounded memory, replays entire legal domain),
// plus lost-proof (Unknown) and nonfinite runtime fallback
// ============================================================================

#[test]
fn space_opt_5_4_all_overlapping_bounded_memory_and_lost_proof_fallback() {
    let desc = make_descriptor_from_axes(
        200,
        &[vec![0.0, 1.0, 2.0], vec![0.0, 1.0], vec![0.0, 1.0]],
        SpacePredicateExpr::bool(true),
    );
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 2, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout");

    // All terms in [0.0, 0.25) -> at S = 1 (scale_exp=0), every cell quantizes to 0!
    // Every point and every prefix has Q = 0 and interval [0.0, 4.0], overlapping everywhere!
    let overlap_input = FloatFactorTableInput {
        layout: layout.clone(),
        constant: 0.0,
        unary_cells: BTreeMap::from([
            (0, vec![0.0625, 0.0, 0.125]),
            (1, vec![0.0625, 0.125]),
            (2, vec![0.0625, 0.03125]),
        ]),
        pair_cells: BTreeMap::from([((0, 1), vec![0.125, 0.0625, 0.03125, 0.125, 0.0625, 0.03125])]),
        provenance: Vec::new(),
    };
    let s1 = FixedPointScale::new(0).expect("S = 1");
    let contract_min = make_host_contract(ExtremumDirection::Min);
    let enc_min =
        prove_prefactored_float_enclosure(&overlap_input, &desc, &safety, &contract_min, 1, ExtremumDirection::Min)
            .expect("overlap enc");
    let screen_min = FixedPointScreenPlan::from_enclosure(
        &enc_min,
        &desc,
        &safety,
        FixedPointScreenConfig {
            scale: s1,
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: true,
        },
    )
    .expect("overlap screen");

    let (expected_overlap, legal_count) = direct_exhaustive_ref(&desc, ExtremumDirection::Min, |pt| {
        Ok::<f64, ()>(prefactored_score(&overlap_input, &pt.axis_indices))
    })
    .expect("ref");
    let expected_overlap = expected_overlap.expect("winner");
    assert_eq!(legal_count, 12);

    let out_overlap = run_host_float_refinement(
        &desc,
        ExtremumDirection::Min,
        FloatRefinementMode::FixedPointScreened(&screen_min),
        HostPrefixOrder::Reversed,
        FloatRefinementSeedMode::InjectedPosition(11),
        |pt| Ok::<f64, ()>(prefactored_score(&overlap_input, &pt.axis_indices)),
    )
    .expect("all overlapping succeeds");
    assert!(!out_overlap.stats.fell_back_to_direct);
    assert_eq!(out_overlap.stats.prefixes_pruned, 0);
    assert_eq!(out_overlap.stats.prefixes_retained, 3);
    assert_eq!(out_overlap.stats.screened_points, legal_count);
    assert_eq!(out_overlap.stats.directly_replayed_points, legal_count);
    assert_eq!(out_overlap.stats.seed_replays, 1);
    assert_eq!(out_overlap.winner, Some(expected_overlap));

    // Lost proof #1: Unknown enclosure (table_construction_error_units = 1 hitting 0.0)
    let mut zero_ulp_enc = prove_prefactored_float_enclosure(
        &FloatFactorTableInput {
            layout: layout.clone(),
            constant: 0.0,
            unary_cells: BTreeMap::from([(0, vec![0.0, 1.0, 2.0]), (1, vec![0.0, 1.0]), (2, vec![0.0, 0.5])]),
            pair_cells: BTreeMap::from([((0, 1), vec![0.0; 6])]),
            provenance: Vec::new(),
        },
        &desc,
        &safety,
        &contract_min,
        1,
        ExtremumDirection::Min,
    )
    .expect("zero ulp enc");
    zero_ulp_enc.limits.table_construction_error_units = 1;
    assert!(matches!(zero_ulp_enc.enclose_prefix(&[0]), EnclosureOutcome::Unknown(_)));

    let out_unknown = run_host_float_refinement(
        &desc,
        ExtremumDirection::Min,
        FloatRefinementMode::Unscreened(&zero_ulp_enc),
        HostPrefixOrder::Forward,
        FloatRefinementSeedMode::FirstFeasible { max_probes: 4 },
        |pt| Ok::<f64, ()>(f64::from(u32::try_from(pt.dense_position.0).unwrap_or(0)) - 3.0),
    )
    .expect("unknown fallback");
    assert!(out_unknown.stats.fell_back_to_direct);
    assert_eq!(out_unknown.stats.prefixes_pruned, 0);
    assert_eq!(out_unknown.stats.prefixes_retained, 0);
    assert_eq!(out_unknown.stats.screened_points, 0);
    assert_eq!(out_unknown.stats.directly_replayed_points, legal_count);
    let w = out_unknown.winner.expect("winner");
    assert_eq!(w.score, -3.0);
    assert_eq!(w.dense_position, DensePosition(0));

    // Lost proof #2: Direction mismatch fallback
    let out_dir_mismatch = run_host_float_refinement(
        &desc,
        ExtremumDirection::Max,
        FloatRefinementMode::FixedPointScreened(&screen_min),
        HostPrefixOrder::Forward,
        FloatRefinementSeedMode::None,
        |pt| Ok::<f64, ()>(prefactored_score(&overlap_input, &pt.axis_indices)),
    )
    .expect("dir mismatch fallback");
    assert!(out_dir_mismatch.stats.fell_back_to_direct);
    assert_eq!(out_dir_mismatch.stats.directly_replayed_points, legal_count);

    // Lost proof #3: Nonfinite runtime scores (NaN, -inf, all-NaN first-NaN retention)
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0x7ff8_0000_0000_0002);
    let out_nan_replaced = run_host_float_refinement(
        &desc,
        ExtremumDirection::Min,
        FloatRefinementMode::FixedPointScreened(&screen_min),
        HostPrefixOrder::Reversed,
        FloatRefinementSeedMode::InjectedPosition(0),
        |pt| {
            Ok::<f64, ()>(if pt.dense_position.0 == 0 || pt.dense_position.0 == 7 {
                nan1
            } else {
                prefactored_score(&overlap_input, &pt.axis_indices)
            })
        },
    )
    .expect("nan fallback");
    assert!(out_nan_replaced.stats.fell_back_to_direct);
    let (exp_nan_rep, _) = direct_exhaustive_ref(&desc, ExtremumDirection::Min, |pt| {
        Ok::<f64, ()>(if pt.dense_position.0 == 0 || pt.dense_position.0 == 7 {
            nan1
        } else {
            prefactored_score(&overlap_input, &pt.axis_indices)
        })
    })
    .expect("ref");
    assert_eq!(
        out_nan_replaced
            .winner
            .as_ref()
            .map(|w| (w.score.to_bits(), w.dense_position)),
        exp_nan_rep
            .as_ref()
            .map(|w| (w.score.to_bits(), w.dense_position))
    );

    let out_all_nan = run_host_float_refinement(
        &desc,
        ExtremumDirection::Max,
        FloatRefinementMode::Unscreened(&enc_min),
        HostPrefixOrder::Reversed,
        FloatRefinementSeedMode::InjectedPosition(9),
        |pt| Ok::<f64, ()>(if pt.dense_position.0 == 0 { nan1 } else { nan2 }),
    )
    .expect("all nan");
    assert!(out_all_nan.stats.fell_back_to_direct);
    let all_nan_winner = out_all_nan.winner.expect("winner");
    assert_eq!(all_nan_winner.dense_position, DensePosition(0));
    assert_eq!(all_nan_winner.score.to_bits(), nan1.to_bits());

    // Empty domain fast path
    let empty_desc = make_descriptor_from_axes(210, &[vec![0.0, 1.0], Vec::new()], SpacePredicateExpr::bool(true));
    let empty_out = run_host_float_refinement(
        &empty_desc,
        ExtremumDirection::Min,
        FloatRefinementMode::Unscreened(&enc_min),
        HostPrefixOrder::Forward,
        FloatRefinementSeedMode::None,
        |_| Ok::<f64, ()>(0.0),
    )
    .expect("empty");
    assert_eq!(empty_out.winner, None);
    assert_eq!(empty_out.stats, FloatRefinementStats::default());
}

// ============================================================================
// MIR + CLIF JIT fixture for Acceptance Case 3
// ============================================================================

struct FloatMirFixture {
    interner: Interner,
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    f64_ty: TypeId,
    f32_ty: TypeId,
    int_ty: TypeId,
    bool_ty: TypeId,
    void_ty: TypeId,
    list_int_ty: TypeId,
    list_f64_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    score_fn_def: DefId,
    next_hir_id: Cell<u32>,
}

impl FloatMirFixture {
    fn new(axis_values: [Vec<f64>; 3], predicate: SpacePredicateExpr) -> Self {
        let mut interner = Interner::new();
        let a_sym = interner.intern("a");
        let b_sym = interner.intern("b");
        let c_sym = interner.intern("c");

        let mut types = TypeTable::new();
        ensure_host_scratch_types(&mut types);
        let f64_ty = types.primitive(Primitive::Float);
        let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let int_ty = types.primitive(Primitive::Int);
        let bool_ty = types.primitive(Primitive::Bool);
        let void_ty = types.primitive(Primitive::Void);
        let list_int_ty = types.array(int_ty);
        let list_f64_ty = types.array(f64_ty);

        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_id = DefId(USER_DEF_ID_BASE + 2);
        let b_id = DefId(USER_DEF_ID_BASE + 3);
        let c_id = DefId(USER_DEF_ID_BASE + 4);
        let score_fn_def = DefId(USER_DEF_ID_BASE + 50);

        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: [
                (a_id, a_sym, 0_u32, &axis_values[0]),
                (b_id, b_sym, 1_u32, &axis_values[1]),
                (c_id, c_sym, 2_u32, &axis_values[2]),
            ]
            .into_iter()
            .map(|(def_id, name, order, vals)| SpaceAxisSpec {
                def_id,
                origin: None,
                name,
                order,
                ty: f64_ty,
                domain: SpaceAxisDomain::Values(
                    vals.iter()
                        .map(|v| SpaceAxisValue::FloatBits(v.to_bits()))
                        .collect(),
                ),
                extent: types.intern_index(IndexExpr::Literal(vals.len() as u64)),
                requires_runtime_uniqueness_check: false,
            })
            .collect(),
            methods: Vec::new(),
            predicate,
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));

        Self {
            interner,
            types,
            space_def_id,
            space_ty,
            point_ty,
            f64_ty,
            f32_ty,
            int_ty,
            bool_ty,
            void_ty,
            list_int_ty,
            list_f64_ty,
            a_sym,
            b_sym,
            c_sym,
            score_fn_def,
            next_hir_id: Cell::new(8000),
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

    fn point_field(&self, point_def: DefId, sym: Symbol) -> HirExpression {
        let p = self.path(point_def, self.point_ty);
        self.expr(HirExpressionKind::Field(Box::new(p), sym), Some(self.f64_ty))
    }

    fn call_score_f64(&self, a: HirExpression, b: HirExpression, c: HirExpression) -> HirExpression {
        let callee = self.expr(HirExpressionKind::Path(self.score_fn_def), None);
        let args = [a, b, c]
            .into_iter()
            .map(|expr| HirCallArg { name: None, spread: false, marker: None, expr, span: Span::default() })
            .collect();
        self.expr(
            HirExpressionKind::Call(Box::new(callee), Vec::new(), args, None),
            Some(self.f64_ty),
        )
    }

    fn return_stmt(&self, value: HirExpression) -> HirStatement {
        HirStatement { id: self.hir_id(), kind: HirStatementKind::Return(Some(value)), span: Span::default() }
    }

    fn descriptor(&self) -> SpaceLoweringDescriptor {
        SpaceLoweringDescriptor::from_space_def(self.space_def_id, &self.types)
            .expect("registered space")
            .expect("concrete descriptor")
    }
}

fn finalize_builder(
    mut builder: FunctionBuilder<'_>,
    id: MirFunctionId,
    source: Option<DefId>,
    return_ty: MirType,
) -> MirFunction {
    let span = Span::default();
    let blocks = builder.finish_blocks();
    MirFunction {
        id,
        source,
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

fn add_param(builder: &mut FunctionBuilder<'_>, local_id: u32, ty: TypeId) -> MirLocalId {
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

fn build_score_f64_helper(fx: &FloatMirFixture, negate: bool, signed_zero_mode: bool) -> MirFunction {
    // Score formula over coordinates (a, b, c) using a real helper function:
    //   normal mode: (a - b)^2 + c - 0.125  (with optional negation for Max)
    //   signed-zero mode: returns a + b + c (preserving -0.0 when inputs are -0.0)
    let mut b = FunctionBuilder::new(&fx.types);
    let entry = b.fresh_block(Span::default());
    b.switch_to(entry);
    let p_a = add_param(&mut b, 0, fx.f64_ty);
    let p_b = add_param(&mut b, 1, fx.f64_ty);
    let p_c = add_param(&mut b, 2, fx.f64_ty);
    let f64_mir = MirType::semantic(fx.f64_ty);
    let span = Span::default();

    let raw = if signed_zero_mode {
        let ab = b.binary_temp(
            MirBinOp::Add,
            MirOperand::Place(MirPlace::local(p_a)),
            MirOperand::Place(MirPlace::local(p_b)),
            f64_mir,
            span,
        );
        b.binary_temp(MirBinOp::Add, ab, MirOperand::Place(MirPlace::local(p_c)), f64_mir, span)
    } else {
        let diff = b.binary_temp(
            MirBinOp::Sub,
            MirOperand::Place(MirPlace::local(p_a)),
            MirOperand::Place(MirPlace::local(p_b)),
            f64_mir,
            span,
        );
        let sq = b.binary_temp(MirBinOp::Mul, diff.clone(), diff, f64_mir, span);
        let plus_c = b.binary_temp(MirBinOp::Add, sq, MirOperand::Place(MirPlace::local(p_c)), f64_mir, span);
        b.binary_temp(
            MirBinOp::Sub,
            plus_c,
            MirOperand::Constant(MirConstant::Float(0.125)),
            f64_mir,
            span,
        )
    };

    let ret_val = if negate {
        b.assign_temp(MirValueKind::Unary { op: MirUnOp::Neg, operand: raw }, f64_mir, span)
    } else {
        raw
    };
    b.terminate_current(MirTerminatorKind::Return(Some(ret_val)), span);
    finalize_builder(b, MirFunctionId(2), Some(fx.score_fn_def), f64_mir)
}

fn append_list_item(builder: &mut FunctionBuilder<'_>, list_local: MirLocalId, value: MirOperand, void_ty: MirType) {
    let span = Span::default();
    builder.runtime_call_value(
        MirIntrinsic::Collection(MirCollectionOp::Append),
        vec![MirOperand::Place(MirPlace::local(list_local)), value],
        void_ty,
        span,
    );
}

fn push_result_to_lists(
    builder: &mut FunctionBuilder<'_>,
    fx: &FloatMirFixture,
    op: HirReductionOp,
    result_ty: TypeId,
    result_op: MirOperand,
    out_int_list: MirLocalId,
    out_f64_list: MirLocalId,
) {
    let span = Span::default();
    let void_ty = MirType::semantic(fx.void_ty);
    let bool_ty = MirType::semantic(fx.bool_ty);
    let point_ty = MirType::semantic(fx.point_ty);
    let is_opt = matches!(fx.types.get(result_ty), Type::Option(_));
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
            append_list_item(b, out_f64_list, MirOperand::Place(place), void_ty);
        }
    };

    if !is_opt {
        if is_arg {
            push_point(builder, result_op);
        } else {
            append_list_item(builder, out_f64_list, result_op, void_ty);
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
    let nil_bb = builder.fresh_block(span);
    let some_bb = builder.fresh_block(span);
    let join_bb = builder.fresh_block(span);
    builder.terminate_current(
        MirTerminatorKind::Branch { condition: is_nil, then_block: nil_bb, else_block: some_bb },
        span,
    );

    builder.switch_to(nil_bb);
    append_list_item(builder, out_int_list, MirOperand::Constant(MirConstant::Int(0)), void_ty);
    builder.terminate_current(MirTerminatorKind::Goto(join_bb), span);

    builder.switch_to(some_bb);
    append_list_item(builder, out_int_list, MirOperand::Constant(MirConstant::Int(1)), void_ty);
    let inner_id = fx.types.nullable_inner(result_ty).unwrap_or(fx.f64_ty);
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
        append_list_item(builder, out_f64_list, unwrapped, void_ty);
    }
    builder.terminate_current(MirTerminatorKind::Goto(join_bb), span);
    builder.switch_to(join_bb);
}

fn compile_and_run_float_program(
    fx: &FloatMirFixture,
    worker_fn: MirFunction,
    helper_fn: MirFunction,
) -> (Vec<i64>, Vec<u64>, usize, usize) {
    let mut caller = FunctionBuilder::new(&fx.types);
    let c_entry = caller.fresh_block(Span::default());
    caller.switch_to(c_entry);
    let list_int_ty = MirType::semantic(fx.list_int_ty);
    let list_f64_ty = MirType::semantic(fx.list_f64_ty);

    let out_ints = caller.next_local_id();
    caller.storage.locals.push(MirLocalDecl {
        id: out_ints,
        name: None,
        ty: list_int_ty,
        mutable: true,
        span: Span::default(),
    });
    let empty_ints = caller.construct_temp(
        MirAggregateKind::Array,
        MirAggregateFields::Ordered(Vec::new()),
        list_int_ty,
        Span::default(),
    );
    caller.assign(MirPlace::local(out_ints), empty_ints, list_int_ty, Span::default());

    let out_floats = caller.next_local_id();
    caller.storage.locals.push(MirLocalDecl {
        id: out_floats,
        name: None,
        ty: list_f64_ty,
        mutable: true,
        span: Span::default(),
    });
    let empty_floats = caller.construct_temp(
        MirAggregateKind::Array,
        MirAggregateFields::Ordered(Vec::new()),
        list_f64_ty,
        Span::default(),
    );
    caller.assign(MirPlace::local(out_floats), empty_floats, list_f64_ty, Span::default());

    caller.append_stmt(radix_mir::MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args: vec![
                MirOperand::Place(MirPlace::local(out_ints)),
                MirOperand::Place(MirPlace::local(out_floats)),
            ],
        },
        span: Span::default(),
    });
    caller.terminate_current(MirTerminatorKind::Return(None), Span::default());
    let caller_fn = finalize_builder(caller, MirFunctionId(0), None, MirType::semantic(fx.void_ty));

    let program = MirProgram { functions: vec![caller_fn, worker_fn, helper_fn] };
    let ctx = MirValidationContext::new(&fx.types);
    validate_program(&program, &ctx).unwrap_or_else(|e| panic!("MIR validation failed: {e:?}"));
    let validated = ValidatedMir::new(program, ctx).expect("ValidatedMir");
    let symbols = jit_runtime_symbols();
    let jit = radix_mir_clif::emit_jit_with_device(&validated, &fx.interner, &symbols, &Default::default())
        .unwrap_or_else(|e| panic!("CLIF JIT failed: {e:?}"));
    RT.with(|cell| cell.borrow_mut().reset());
    let status = unsafe { (jit.incipit())(std::ptr::null_mut()) };
    assert_eq!(status, 0, "JIT exit status non-zero");
    RT.with(|cell| {
        let st = cell.borrow();
        assert_eq!(st.frame_enter_count, st.frame_leave_count);
        assert_eq!(st.tensors.len(), 0);
        let ints = st.lists[0].items_i64();
        let float_bits: Vec<u64> = st.lists[1]
            .items_i64()
            .into_iter()
            .map(i64::cast_unsigned)
            .collect();
        (ints, float_bits, st.worker_tensor_create_count, st.worker_max_tensor_len)
    })
}

fn make_candidate(builder: &FunctionBuilder<'_>, reduction: ReductionExpr<'_>) -> SpaceExtremumCandidate {
    builder
        .discover_space_extremum_candidate(reduction)
        .expect("discovered float space candidate")
}

fn make_reduction_expr<'a>(
    _fx: &FloatMirFixture,
    hir_op: HirReductionOp,
    _result_ty: TypeId,
    binding: &'a (DefId, Symbol),
    source_expr: &'a HirExpression,
    body: &'a HirBlock,
    shell_expr: &'a HirExpression,
) -> ReductionExpr<'a> {
    ReductionExpr {
        op: hir_op,
        source: source_expr,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(binding),
        conversion: None,
        filter: None,
        body: Some(body),
        identity: None,
        expr: shell_expr,
    }
}

// ============================================================================
// Acceptance Case 3:
// CLIF JIT lowered objective calls, CFG pruning bypass, O(sum extents) buffers,
// signed-zero bit preservation, and nonfinite / unsupported contract fallback
// ============================================================================

#[test]
fn space_opt_5_4_clif_jit_lowered_objective_calls_nonfinite_and_signed_zero() {
    // 4 x 3 x 2 = 24 points; masked predicate excludes a=1.0 && b=1.0 (22 legal members).
    // Score helper computes: (a - b)^2 + c - 0.125 (negated for Max).
    // With a = [0.0, 1.0, 1.0, 4.0], b = [0.0, 1.0, 2.5], c = [0.0, 0.25]:
    // - Prefix a=0.0 (ords 0..6): best is (0, 0, 0) => -0.125.
    // - Prefix a=1.0 (ords 6..12) and a=1.0 (ords 12..18): tied at -0.125 at (1.0, 1.0, 0.0)? Wait:
    //   a=1.0, b=1.0 is masked out! Instead let's exclude a=4.0 && b=2.5 (in pruned prefix) or
    //   a=0.0 && b=2.5 so:
    //   - Prefix a=0.0: (0,0,0) -> -0.125
    //   - Prefix a=1.0 (idx 1, ords 6..12): (1,1,0) -> -0.125 (TIE WINNER #1)
    //   - Prefix a=1.0 (idx 2, ords 12..18): (1,1,0) -> -0.125 (TIE WINNER #2)
    //   - Prefix a=4.0 (idx 3, ords 18..24): min (4 - b)^2 + c - 0.125 = (4 - 2.5)^2 - 0.125 = 2.125 > -0.125 -> PRUNED!
    let pred = SpacePredicateExpr::Unary {
        op: SpacePredicateUnOp::Not,
        operand: Box::new(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::And,
            lhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(0.0_f64.to_bits()))),
            }),
            rhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(1)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(2.5_f64.to_bits()))),
            }),
        }),
    };
    let axis_vals = [vec![0.0, 1.0, 1.0, 4.0], vec![0.0, 1.0, 2.5], vec![0.0, 0.25]];
    let fx = FloatMirFixture::new(axis_vals.clone(), pred.clone());
    let desc = fx.descriptor();
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    assert_eq!(desc.capacity(), 24);

    let point_def = DefId(USER_DEF_ID_BASE + 80);
    let point_sym = fx.interner.lookup("a").unwrap_or(fx.a_sym);
    let source_expr = fx.expr(HirExpressionKind::Empty, Some(fx.space_ty));
    let call_expr = fx.call_score_f64(
        fx.point_field(point_def, fx.a_sym),
        fx.point_field(point_def, fx.b_sym),
        fx.point_field(point_def, fx.c_sym),
    );
    let body = HirBlock::simple(vec![fx.return_stmt(call_expr)], None, Span::default());

    for (hir_op, extremum_op) in [
        (HirReductionOp::Min, SpaceExtremumOp::Min),
        (HirReductionOp::ArgMin, SpaceExtremumOp::ArgMin),
        (HirReductionOp::Max, SpaceExtremumOp::Max),
        (HirReductionOp::ArgMax, SpaceExtremumOp::ArgMax),
    ] {
        let direction = extremum_op.direction();
        let sign = if direction == ExtremumDirection::Min { 1.0 } else { -1.0 };

        // Build exact prefactored table for sign * ((a - b)^2 + c - 0.125):
        // = sign * (-0.125 + a^2 + b^2 + c - 2*a*b)
        let layout = FactorTableLayout::plan(&FactorLayoutRequest {
            extents: vec![4, 3, 2],
            present_unary_axes: vec![0, 1, 2],
            present_pairs: vec![(0, 1)],
            config: FactorLayoutConfig::host_i64(4096),
        })
        .expect("layout");
        let factor_input = FloatFactorTableInput {
            layout: layout.clone(),
            constant: -0.125 * sign,
            unary_cells: BTreeMap::from([
                (0, axis_vals[0].iter().map(|&a| sign * a * a).collect()),
                (1, axis_vals[1].iter().map(|&b| sign * b * b).collect()),
                (2, axis_vals[2].iter().map(|&c| sign * c).collect()),
            ]),
            pair_cells: BTreeMap::from([(
                (0, 1),
                axis_vals[0]
                    .iter()
                    .flat_map(|&a| axis_vals[1].iter().map(move |&b| sign * (-2.0 * a * b)))
                    .collect(),
            )]),
            provenance: Vec::new(),
        };

        let contract = make_host_contract(direction);
        let enc_plan =
            prove_prefactored_float_enclosure(&factor_input, &desc, &safety, &contract, 1, direction).expect("enc");
        // Coarse scale S = 2 (scale_exp = 1) merges 0.125 steps cleanly into coarse integers!
        let screen_plan = FixedPointScreenPlan::from_enclosure(
            &enc_plan,
            &desc,
            &safety,
            FixedPointScreenConfig {
                scale: FixedPointScale::new(1).expect("S = 2"),
                carrier_width: ScreenCarrierWidth::I32,
                centering: ScreeningCenteringMode::Uncentered,
                omit_zero_constant: false,
            },
        )
        .expect("screen");

        let result_ty = if extremum_op.is_arg_extremum() {
            fx.point_ty
        } else {
            fx.f64_ty
        };
        let shell_expr = fx.expr(
            HirExpressionKind::Reduction {
                op: hir_op,
                source: Box::new(source_expr.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some((point_def, point_sym)),
                filter: None,
                body: Some(body.clone()),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(result_ty),
        );
        let binding_pair = (point_def, point_sym);
        let reduction = make_reduction_expr(&fx, hir_op, result_ty, &binding_pair, &source_expr, &body, &shell_expr);
        let candidate = make_candidate(&FunctionBuilder::new(&fx.types), reduction);

        // Compile and run direct reference via ordinary lower_space_reduction
        let helper_fn = build_score_f64_helper(&fx, direction == ExtremumDirection::Max, false);
        let direct_worker = {
            let mut b = FunctionBuilder::new(&fx.types);
            let entry = b.fresh_block(Span::default());
            b.switch_to(entry);
            let out_ints = add_param(&mut b, 0, fx.list_int_ty);
            let out_floats = add_param(&mut b, 1, fx.list_f64_ty);
            let direct_op = b.lower_space_reduction(reduction).expect("direct lower");
            push_result_to_lists(&mut b, &fx, hir_op, result_ty, direct_op, out_ints, out_floats);
            b.terminate_current(MirTerminatorKind::Return(None), Span::default());
            finalize_builder(b, MirFunctionId(1), None, MirType::semantic(fx.void_ty))
        };
        let (_, direct_bits, _, _) = compile_and_run_float_program(&fx, direct_worker, helper_fn.clone());

        for mode in [
            FloatRefinementMode::Unscreened(&enc_plan),
            FloatRefinementMode::FixedPointScreened(&screen_plan),
        ] {
            for (order, seed) in [
                (
                    HostPrefixOrder::Forward,
                    FloatRefinementSeedMode::FirstFeasible { max_probes: 8 },
                ),
                (
                    HostPrefixOrder::Reversed,
                    FloatRefinementSeedMode::InjectedPosition(14), // later tied optimum (1.0, 1.0, 0.0) at ord=14
                ),
            ] {
                let mut b = FunctionBuilder::new(&fx.types);
                let entry = b.fresh_block(Span::default());
                b.switch_to(entry);
                let out_ints = add_param(&mut b, 0, fx.list_int_ty);
                let out_floats = add_param(&mut b, 1, fx.list_f64_ty);
                let c_pruned = declare_i64_counter(&mut b, fx.int_ty);
                let c_retained = declare_i64_counter(&mut b, fx.int_ty);
                let c_screened = declare_i64_counter(&mut b, fx.int_ty);
                let c_replayed = declare_i64_counter(&mut b, fx.int_ty);
                let c_seed = declare_i64_counter(&mut b, fx.int_ty);

                let route_res = b
                    .emit_host_float_refined_route(HostFloatRefinedRouteRequest {
                        reduction,
                        candidate: &candidate,
                        descriptor: &desc,
                        safety: &safety,
                        mode: Some(mode),
                        prefix_order: order,
                        seed_mode: seed,
                        counters: FloatRefinementMirCounters {
                            prefixes_pruned: Some(c_pruned),
                            prefixes_retained: Some(c_retained),
                            screened_points: Some(c_screened),
                            directly_replayed_points: Some(c_replayed),
                            seed_replays: Some(c_seed),
                        },
                    })
                    .expect("route succeeds");

                let HostFloatRefinedRouteOutcome::Refined(ref_res) = route_res.outcome else {
                    panic!("expected Refined outcome");
                };
                push_result_to_lists(&mut b, &fx, hir_op, result_ty, route_res.operand, out_ints, out_floats);
                let void_mir = MirType::semantic(fx.void_ty);
                for ctr in [c_pruned, c_retained, c_screened, c_replayed, c_seed] {
                    append_list_item(&mut b, out_ints, MirOperand::Place(MirPlace::local(ctr)), void_mir);
                }
                b.terminate_current(MirTerminatorKind::Return(None), Span::default());
                let worker_fn = finalize_builder(b, MirFunctionId(1), None, void_mir);

                // (a) Inspect CFG: prune_branch_block branches to prune_skip_block bypassing suffix_loop_blocks!
                let branch_block = &worker_fn.blocks[ref_res.prune_branch_block.0 as usize];
                assert!(matches!(
                    branch_block.terminator.kind,
                    MirTerminatorKind::Branch { then_block, else_block, .. }
                    if then_block == ref_res.prune_skip_block && !ref_res.suffix_loop_blocks.contains(&then_block) && else_block != then_block
                ));

                // (b) Inspect replay_blocks: REAL lowered MirStatementKind::Call to score_f64 helper exists!
                let has_helper_call = ref_res.replay_blocks.iter().any(|bb_id| {
                    worker_fn.blocks[bb_id.0 as usize]
                        .statements
                        .iter()
                        .any(|stmt| {
                            matches!(
                                &stmt.kind,
                                MirStatementKind::Call {
                                    callee: MirCallee::Definition { source, .. },
                                    ..
                                } if *source == fx.score_fn_def
                            )
                        })
                });
                assert!(
                    has_helper_call,
                    "expected real MirStatementKind::Call to score_f64 inside replay_blocks"
                );

                // (c) Execute on CLIF JIT and assert exact f64::to_bits() parity & O(sum extents) tensor bounds!
                let (counts, refined_bits, tensor_creates, max_tensor_len) =
                    compile_and_run_float_program(&fx, worker_fn, helper_fn.clone());
                assert_eq!(refined_bits, direct_bits, "bit-exact parity mismatch for {extremum_op:?}");
                assert!(
                    tensor_creates <= 2,
                    "expected <= 2 factor/row-extrema tensors, got {tensor_creates}"
                );
                assert!(
                    u128::try_from(max_tensor_len).unwrap_or(u128::MAX) < desc.capacity(),
                    "max tensor len {max_tensor_len} must be strictly smaller than full grid {}",
                    desc.capacity()
                );

                let pruned = counts[0];
                let retained = counts[1];
                let screened = counts[2];
                let replayed = counts[3];
                let seeds = counts[4];
                assert_eq!(pruned + retained, 4);
                assert_eq!(seeds, 1);
                assert!(
                    pruned >= 1,
                    "expected prefix a=4.0 pruned for {extremum_op:?} {order:?} mode={mode:?}, counts={counts:?}"
                );
                assert!(
                    replayed < screened,
                    "expected point screening to avoid full replay: replayed={replayed}, screened={screened}"
                );
            }
        }
    }

    // Signed-zero tie control (-0.0 vs +0.0 in both orders, including Reversed + InjectedPosition)!
    for (first_zero, second_zero) in [(-0.0_f64, 0.0_f64), (0.0_f64, -0.0_f64)] {
        let sz_axes = [vec![first_zero, second_zero], vec![-0.0, -0.0], vec![-0.0, -0.0]];
        let sz_fx = FloatMirFixture::new(sz_axes.clone(), SpacePredicateExpr::bool(true));
        let sz_desc = sz_fx.descriptor();
        let sz_layout = FactorTableLayout::plan(&FactorLayoutRequest {
            extents: vec![2, 2, 2],
            present_unary_axes: vec![0],
            present_pairs: Vec::new(),
            config: FactorLayoutConfig::host_i64(4096),
        })
        .expect("sz layout");
        let sz_input = FloatFactorTableInput {
            layout: sz_layout,
            constant: 0.0,
            unary_cells: BTreeMap::from([(0, vec![0.0, 0.0])]),
            pair_cells: BTreeMap::new(),
            provenance: Vec::new(),
        };
        let sz_point_def = DefId(USER_DEF_ID_BASE + 81);
        let sz_src = sz_fx.expr(HirExpressionKind::Empty, Some(sz_fx.space_ty));
        let sz_call = sz_fx.call_score_f64(
            sz_fx.point_field(sz_point_def, sz_fx.a_sym),
            sz_fx.point_field(sz_point_def, sz_fx.b_sym),
            sz_fx.point_field(sz_point_def, sz_fx.c_sym),
        );
        let sz_body = HirBlock::simple(vec![sz_fx.return_stmt(sz_call)], None, Span::default());
        let sz_shell = sz_fx.expr(
            HirExpressionKind::Reduction {
                op: HirReductionOp::Min,
                source: Box::new(sz_src.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some((sz_point_def, sz_fx.a_sym)),
                filter: None,
                body: Some(sz_body.clone()),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(sz_fx.f64_ty),
        );
        let sz_binding = (sz_point_def, sz_fx.a_sym);
        let sz_red = make_reduction_expr(
            &sz_fx,
            HirReductionOp::Min,
            sz_fx.f64_ty,
            &sz_binding,
            &sz_src,
            &sz_body,
            &sz_shell,
        );
        let sz_cand = make_candidate(&FunctionBuilder::new(&sz_fx.types), sz_red);
        let sz_enc = prove_prefactored_float_enclosure(
            &sz_input,
            &sz_desc,
            &safety,
            &make_host_contract(ExtremumDirection::Min),
            1,
            ExtremumDirection::Min,
        )
        .expect("sz enc");
        let sz_helper = build_score_f64_helper(&sz_fx, false, true);

        let sz_direct_worker = {
            let mut b = FunctionBuilder::new(&sz_fx.types);
            let entry = b.fresh_block(Span::default());
            b.switch_to(entry);
            let out_ints = add_param(&mut b, 0, sz_fx.list_int_ty);
            let out_floats = add_param(&mut b, 1, sz_fx.list_f64_ty);
            let op = b.lower_space_reduction(sz_red).expect("sz direct");
            push_result_to_lists(&mut b, &sz_fx, HirReductionOp::Min, sz_fx.f64_ty, op, out_ints, out_floats);
            b.terminate_current(MirTerminatorKind::Return(None), Span::default());
            finalize_builder(b, MirFunctionId(1), None, MirType::semantic(sz_fx.void_ty))
        };
        let (_, sz_direct_bits, _, _) = compile_and_run_float_program(&sz_fx, sz_direct_worker, sz_helper.clone());
        assert_eq!(sz_direct_bits, vec![first_zero.to_bits()]);

        let sz_refined_worker = {
            let mut b = FunctionBuilder::new(&sz_fx.types);
            let entry = b.fresh_block(Span::default());
            b.switch_to(entry);
            let out_ints = add_param(&mut b, 0, sz_fx.list_int_ty);
            let out_floats = add_param(&mut b, 1, sz_fx.list_f64_ty);
            let res = b
                .emit_host_float_refined_route(HostFloatRefinedRouteRequest {
                    reduction: sz_red,
                    candidate: &sz_cand,
                    descriptor: &sz_desc,
                    safety: &safety,
                    mode: Some(FloatRefinementMode::Unscreened(&sz_enc)),
                    prefix_order: HostPrefixOrder::Reversed,
                    seed_mode: FloatRefinementSeedMode::InjectedPosition(7), // seed later +0.0/-0.0, ord=0 MUST win!
                    counters: FloatRefinementMirCounters::default(),
                })
                .expect("sz route");
            assert!(matches!(res.outcome, HostFloatRefinedRouteOutcome::Refined(_)));
            push_result_to_lists(
                &mut b,
                &sz_fx,
                HirReductionOp::Min,
                sz_fx.f64_ty,
                res.operand,
                out_ints,
                out_floats,
            );
            b.terminate_current(MirTerminatorKind::Return(None), Span::default());
            finalize_builder(b, MirFunctionId(1), None, MirType::semantic(sz_fx.void_ty))
        };
        let (_, sz_refined_bits, _, _) = compile_and_run_float_program(&sz_fx, sz_refined_worker, sz_helper);
        assert_eq!(sz_refined_bits, vec![first_zero.to_bits()]);
    }

    // Unsupported narrow-store (F32) & nonfinite NaN / ±inf controls:
    // 1) Narrow F32 contract declines cleanly with zero builder corruption and falls back to ordinary lower_space_reduction.
    let narrow_point_def = DefId(USER_DEF_ID_BASE + 82);
    let narrow_lit = fx.expr(HirExpressionKind::Literal(HirLiteral::Float(1.5)), Some(fx.f32_ty));
    let narrow_body = HirBlock::simple(vec![fx.return_stmt(narrow_lit)], None, Span::default());
    let narrow_shell = fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Min,
            source: Box::new(source_expr.clone()),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((narrow_point_def, point_sym)),
            filter: None,
            body: Some(narrow_body.clone()),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(fx.f32_ty),
    );
    let narrow_binding = (narrow_point_def, point_sym);
    let narrow_red = make_reduction_expr(
        &fx,
        HirReductionOp::Min,
        fx.f32_ty,
        &narrow_binding,
        &source_expr,
        &narrow_body,
        &narrow_shell,
    );
    let narrow_cand = make_candidate(&FunctionBuilder::new(&fx.types), narrow_red);
    let dummy_enc = prove_prefactored_float_enclosure(
        &FloatFactorTableInput {
            layout: FactorTableLayout::plan(&FactorLayoutRequest {
                extents: vec![4, 3, 2],
                present_unary_axes: Vec::new(),
                present_pairs: Vec::new(),
                config: FactorLayoutConfig::host_i64(4096),
            })
            .expect("layout"),
            constant: 0.0,
            unary_cells: BTreeMap::new(),
            pair_cells: BTreeMap::new(),
            provenance: Vec::new(),
        },
        &desc,
        &safety,
        &make_host_contract(ExtremumDirection::Min),
        1,
        ExtremumDirection::Min,
    )
    .expect("dummy enc");

    {
        let mut b = FunctionBuilder::new(&fx.types);
        let entry = b.fresh_block(Span::default());
        b.switch_to(entry);
        let blocks_before = b.blocks.len();
        let locals_before = b.storage.locals.len();
        let temps_before = b.temps.len();
        assert_eq!(
            b.emit_host_float_refined_fold(HostFloatRefinedFoldRequest {
                reduction: narrow_red,
                candidate: &narrow_cand,
                descriptor: &desc,
                safety: &safety,
                mode: FloatRefinementMode::Unscreened(&dummy_enc),
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: FloatRefinementSeedMode::None,
                counters: FloatRefinementMirCounters::default(),
            })
            .unwrap_err(),
            HostFloatRefineDecline::NarrowOrWideCarrierUnsupported
        );
        // Zero builder corruption after decline!
        assert_eq!(b.blocks.len(), blocks_before);
        assert_eq!(b.storage.locals.len(), locals_before);
        assert_eq!(b.temps.len(), temps_before);

        // Route falls back cleanly to DirectFallback
        let fallback_res = b
            .emit_host_float_refined_route(HostFloatRefinedRouteRequest {
                reduction: narrow_red,
                candidate: &narrow_cand,
                descriptor: &desc,
                safety: &safety,
                mode: Some(FloatRefinementMode::Unscreened(&dummy_enc)),
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: FloatRefinementSeedMode::None,
                counters: FloatRefinementMirCounters::default(),
            })
            .expect("route fallback");
        assert!(matches!(fallback_res.outcome, HostFloatRefinedRouteOutcome::DirectFallback(_)));
    }

    // 2) Nonfinite NaN / ±inf input control via DirectFallback executes on CLIF JIT preserving numeric-beats-NaN & all-NaN first-NaN!
    let nan1 = f64::from_bits(0x7ff8_0000_0000_0001);
    let nan2 = f64::from_bits(0x7ff8_0000_0000_0002);
    for (vals, expected_bits) in [
        ([vec![nan1, 2.0], vec![0.0], vec![0.0]], 2.0_f64.to_bits()),
        ([vec![nan1, nan2], vec![0.0], vec![0.0]], nan1.to_bits()),
        (
            [vec![f64::INFINITY, -f64::INFINITY], vec![0.0], vec![0.0]],
            f64::NEG_INFINITY.to_bits(),
        ),
    ] {
        let nf_fx = FloatMirFixture::new(vals, SpacePredicateExpr::bool(true));
        let nf_desc = nf_fx.descriptor();
        let nf_point_def = DefId(USER_DEF_ID_BASE + 83);
        let nf_src = nf_fx.expr(HirExpressionKind::Empty, Some(nf_fx.space_ty));
        let nf_call = nf_fx.call_score_f64(
            nf_fx.point_field(nf_point_def, nf_fx.a_sym),
            nf_fx.point_field(nf_point_def, nf_fx.b_sym),
            nf_fx.point_field(nf_point_def, nf_fx.c_sym),
        );
        let nf_body = HirBlock::simple(vec![nf_fx.return_stmt(nf_call)], None, Span::default());
        let nf_shell = nf_fx.expr(
            HirExpressionKind::Reduction {
                op: HirReductionOp::Min,
                source: Box::new(nf_src.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some((nf_point_def, nf_fx.a_sym)),
                filter: None,
                body: Some(nf_body.clone()),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(nf_fx.f64_ty),
        );
        let nf_binding = (nf_point_def, nf_fx.a_sym);
        let nf_red = make_reduction_expr(
            &nf_fx,
            HirReductionOp::Min,
            nf_fx.f64_ty,
            &nf_binding,
            &nf_src,
            &nf_body,
            &nf_shell,
        );
        let nf_cand = make_candidate(&FunctionBuilder::new(&nf_fx.types), nf_red);
        let nf_helper = build_score_f64_helper(&nf_fx, false, true);

        let nf_worker = {
            let mut b = FunctionBuilder::new(&nf_fx.types);
            let entry = b.fresh_block(Span::default());
            b.switch_to(entry);
            let out_ints = add_param(&mut b, 0, nf_fx.list_int_ty);
            let out_floats = add_param(&mut b, 1, nf_fx.list_f64_ty);
            let res = b
                .emit_host_float_refined_route(HostFloatRefinedRouteRequest {
                    reduction: nf_red,
                    candidate: &nf_cand,
                    descriptor: &nf_desc,
                    safety: &safety,
                    mode: None,
                    prefix_order: HostPrefixOrder::Forward,
                    seed_mode: FloatRefinementSeedMode::None,
                    counters: FloatRefinementMirCounters::default(),
                })
                .expect("nf route");
            assert!(matches!(res.outcome, HostFloatRefinedRouteOutcome::DirectFallback(_)));
            push_result_to_lists(
                &mut b,
                &nf_fx,
                HirReductionOp::Min,
                nf_fx.f64_ty,
                res.operand,
                out_ints,
                out_floats,
            );
            b.terminate_current(MirTerminatorKind::Return(None), Span::default());
            finalize_builder(b, MirFunctionId(1), None, MirType::semantic(nf_fx.void_ty))
        };
        let (_, nf_bits, _, _) = compile_and_run_float_program(&nf_fx, nf_worker, nf_helper);
        assert_eq!(nf_bits, vec![expected_bits]);
    }
}

fn build_same_prefix_helper(fx: &FloatMirFixture) -> MirFunction {
    // Score: (0.125 - 0.25 * b) + (0.875 - 1.5 * c + 0.75 * c * c) + 2.0 * b * c
    let mut b = FunctionBuilder::new(&fx.types);
    let entry = b.fresh_block(Span::default());
    b.switch_to(entry);
    add_param(&mut b, 0, fx.f64_ty);
    let p_b = add_param(&mut b, 1, fx.f64_ty);
    let p_c = add_param(&mut b, 2, fx.f64_ty);
    let f64_mir = MirType::semantic(fx.f64_ty);
    let span = Span::default();
    let qb = b.binary_temp(
        MirBinOp::Mul,
        MirOperand::Constant(MirConstant::Float(0.25)),
        MirOperand::Place(MirPlace::local(p_b)),
        f64_mir,
        span,
    );
    let ub = b.binary_temp(
        MirBinOp::Sub,
        MirOperand::Constant(MirConstant::Float(0.125)),
        qb,
        f64_mir,
        span,
    );
    let c_lin = b.binary_temp(
        MirBinOp::Mul,
        MirOperand::Constant(MirConstant::Float(1.5)),
        MirOperand::Place(MirPlace::local(p_c)),
        f64_mir,
        span,
    );
    let c_sq = b.binary_temp(
        MirBinOp::Mul,
        MirOperand::Place(MirPlace::local(p_c)),
        MirOperand::Place(MirPlace::local(p_c)),
        f64_mir,
        span,
    );
    let c_quad = b.binary_temp(
        MirBinOp::Mul,
        MirOperand::Constant(MirConstant::Float(0.75)),
        c_sq,
        f64_mir,
        span,
    );
    let uc0 = b.binary_temp(
        MirBinOp::Sub,
        MirOperand::Constant(MirConstant::Float(0.875)),
        c_lin,
        f64_mir,
        span,
    );
    let uc = b.binary_temp(MirBinOp::Add, uc0, c_quad, f64_mir, span);
    let bc = b.binary_temp(
        MirBinOp::Mul,
        MirOperand::Place(MirPlace::local(p_b)),
        MirOperand::Place(MirPlace::local(p_c)),
        f64_mir,
        span,
    );
    let pbc = b.binary_temp(MirBinOp::Mul, MirOperand::Constant(MirConstant::Float(2.0)), bc, f64_mir, span);
    let s0 = b.binary_temp(MirBinOp::Add, ub, uc, f64_mir, span);
    let sum = b.binary_temp(MirBinOp::Add, s0, pbc, f64_mir, span);
    b.terminate_current(MirTerminatorKind::Return(Some(sum)), span);
    finalize_builder(b, MirFunctionId(2), Some(fx.score_fn_def), f64_mir)
}

fn build_two_row_pair_helper(fx: &FloatMirFixture) -> MirFunction {
    // Score: (a - b)^2 + (a - c)^2 + (b - c)^2
    let mut b = FunctionBuilder::new(&fx.types);
    let entry = b.fresh_block(Span::default());
    b.switch_to(entry);
    let p_a = add_param(&mut b, 0, fx.f64_ty);
    let p_b = add_param(&mut b, 1, fx.f64_ty);
    let p_c = add_param(&mut b, 2, fx.f64_ty);
    let f64_mir = MirType::semantic(fx.f64_ty);
    let span = Span::default();
    let d1 = b.binary_temp(
        MirBinOp::Sub,
        MirOperand::Place(MirPlace::local(p_a)),
        MirOperand::Place(MirPlace::local(p_b)),
        f64_mir,
        span,
    );
    let r1 = b.binary_temp(MirBinOp::Mul, d1.clone(), d1, f64_mir, span);
    let d2 = b.binary_temp(
        MirBinOp::Sub,
        MirOperand::Place(MirPlace::local(p_a)),
        MirOperand::Place(MirPlace::local(p_c)),
        f64_mir,
        span,
    );
    let r2 = b.binary_temp(MirBinOp::Mul, d2.clone(), d2, f64_mir, span);
    let d3 = b.binary_temp(
        MirBinOp::Sub,
        MirOperand::Place(MirPlace::local(p_b)),
        MirOperand::Place(MirPlace::local(p_c)),
        f64_mir,
        span,
    );
    let r3 = b.binary_temp(MirBinOp::Mul, d3.clone(), d3, f64_mir, span);
    let s12 = b.binary_temp(MirBinOp::Add, r1, r2, f64_mir, span);
    let sum = b.binary_temp(MirBinOp::Add, s12, r3, f64_mir, span);
    b.terminate_current(MirTerminatorKind::Return(Some(sum)), span);
    finalize_builder(b, MirFunctionId(2), Some(fx.score_fn_def), f64_mir)
}

#[test]
fn space_opt_5_4_same_prefix_screened_runner_up_and_eff_ulps_clif_jit() {
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);

    // Part A: Same-prefix / same-row coarse-screened runner-up (single prefix a=0.0, b=[0,1], c=[0,1,3])
    let sp_axes = [vec![0.0], vec![0.0, 1.0], vec![0.0, 1.0, 3.0]];
    let sp_fx = FloatMirFixture::new(sp_axes.clone(), SpacePredicateExpr::bool(true));
    let sp_desc = sp_fx.descriptor();
    let sp_layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![1, 2, 3],
        present_unary_axes: vec![1, 2],
        present_pairs: vec![(1, 2)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("sp layout");
    let sp_input = FloatFactorTableInput {
        layout: sp_layout,
        constant: 0.0,
        unary_cells: BTreeMap::from([(1, vec![0.125, -0.125]), (2, vec![0.875, 0.125, 3.125])]),
        pair_cells: BTreeMap::from([((1, 2), vec![0.0, 0.0, 0.0, 0.0, 2.0, 6.0])]),
        provenance: Vec::new(),
    };
    let sp_enc = prove_prefactored_float_enclosure(
        &sp_input,
        &sp_desc,
        &safety,
        &make_host_contract(ExtremumDirection::Min),
        1,
        ExtremumDirection::Min,
    )
    .expect("sp enc");
    let sp_screen = FixedPointScreenPlan::from_enclosure(
        &sp_enc,
        &sp_desc,
        &safety,
        FixedPointScreenConfig {
            scale: FixedPointScale::new(0).expect("S = 1"),
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: false,
        },
    )
    .expect("sp screen");
    // Inside the SAME prefix a=0: ord 3 (0,1,0) has Q=-1 and score=0.75; ord 1 (0,0,1) has WORSE Q=0 yet BETTER score=0.25;
    // ord 2, 4, 5 have interval.lo >= 1.0 > 0.75 so they are pruned within the same prefix!
    let ScreenedEvaluation::Bounded { screened_sum_q: q_ord3, .. } = sp_screen.screen_point(&[0, 1, 0]) else {
        panic!("ord 3");
    };
    let ScreenedEvaluation::Bounded { screened_sum_q: q_ord1, .. } = sp_screen.screen_point(&[0, 0, 1]) else {
        panic!("ord 1");
    };
    assert!(q_ord1 > q_ord3, "same-prefix runner-up q_ord1={q_ord1} > q_ord3={q_ord3}");

    let sp_out = run_host_float_refinement(
        &sp_desc,
        ExtremumDirection::Min,
        FloatRefinementMode::FixedPointScreened(&sp_screen),
        HostPrefixOrder::Forward,
        FloatRefinementSeedMode::InjectedPosition(3),
        |pt| Ok::<f64, ()>(prefactored_score(&sp_input, &pt.axis_indices)),
    )
    .expect("same-prefix ref");
    let sp_winner = sp_out.winner.expect("winner");
    assert_eq!(sp_winner.dense_position, DensePosition(1));
    assert_eq!(sp_winner.score.to_bits(), 0.25_f64.to_bits());
    assert_eq!(sp_out.stats.prefixes_retained, 1);
    assert!(sp_out.stats.directly_replayed_points < sp_out.stats.screened_points);

    let sp_pdef = DefId(USER_DEF_ID_BASE + 90);
    let sp_psym = sp_fx.a_sym;
    let sp_src = sp_fx.expr(HirExpressionKind::Empty, Some(sp_fx.space_ty));
    let sp_call = sp_fx.call_score_f64(
        sp_fx.point_field(sp_pdef, sp_fx.a_sym),
        sp_fx.point_field(sp_pdef, sp_fx.b_sym),
        sp_fx.point_field(sp_pdef, sp_fx.c_sym),
    );
    let sp_body = HirBlock::simple(vec![sp_fx.return_stmt(sp_call)], None, Span::default());
    let sp_shell = sp_fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::ArgMin,
            source: Box::new(sp_src.clone()),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((sp_pdef, sp_psym)),
            filter: None,
            body: Some(sp_body.clone()),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(sp_fx.point_ty),
    );
    let sp_bind = (sp_pdef, sp_psym);
    let sp_red = make_reduction_expr(
        &sp_fx,
        HirReductionOp::ArgMin,
        sp_fx.point_ty,
        &sp_bind,
        &sp_src,
        &sp_body,
        &sp_shell,
    );
    let sp_cand = make_candidate(&FunctionBuilder::new(&sp_fx.types), sp_red);
    let sp_helper = build_same_prefix_helper(&sp_fx);
    let sp_worker = {
        let mut b = FunctionBuilder::new(&sp_fx.types);
        let entry = b.fresh_block(Span::default());
        b.switch_to(entry);
        let out_ints = add_param(&mut b, 0, sp_fx.list_int_ty);
        let out_floats = add_param(&mut b, 1, sp_fx.list_f64_ty);
        let c_scr = declare_i64_counter(&mut b, sp_fx.int_ty);
        let c_rep = declare_i64_counter(&mut b, sp_fx.int_ty);
        let res = b
            .emit_host_float_refined_route(HostFloatRefinedRouteRequest {
                reduction: sp_red,
                candidate: &sp_cand,
                descriptor: &sp_desc,
                safety: &safety,
                mode: Some(FloatRefinementMode::FixedPointScreened(&sp_screen)),
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: FloatRefinementSeedMode::InjectedPosition(3),
                counters: FloatRefinementMirCounters {
                    screened_points: Some(c_scr),
                    directly_replayed_points: Some(c_rep),
                    ..Default::default()
                },
            })
            .expect("sp route");
        assert!(matches!(res.outcome, HostFloatRefinedRouteOutcome::Refined(_)));
        push_result_to_lists(
            &mut b,
            &sp_fx,
            HirReductionOp::ArgMin,
            sp_fx.point_ty,
            res.operand,
            out_ints,
            out_floats,
        );
        let void_mir = MirType::semantic(sp_fx.void_ty);
        append_list_item(&mut b, out_ints, MirOperand::Place(MirPlace::local(c_scr)), void_mir);
        append_list_item(&mut b, out_ints, MirOperand::Place(MirPlace::local(c_rep)), void_mir);
        b.terminate_current(MirTerminatorKind::Return(None), Span::default());
        finalize_builder(b, MirFunctionId(1), None, void_mir)
    };
    let (sp_counts, sp_coords, _, _) = compile_and_run_float_program(&sp_fx, sp_worker, sp_helper);
    assert_eq!(sp_coords, vec![0.0_f64.to_bits(), 0.0_f64.to_bits(), 1.0_f64.to_bits()]);
    assert!(
        sp_counts[1] < sp_counts[0],
        "same-prefix pruning expected: counts={sp_counts:?}"
    );

    // Part B: Rank-3 CLIF JIT with free-free pair (1, 2) at split_depth=1 (live row_ext) AND eff_ulps > 0!
    // (a - b)^2 + (a - c)^2 + (b - c)^2 over a=[0, 31*2^21, ...], b=[0, 2^23, 2^24, 2^24], c=[0, 2^23, 2^24]:
    // Direct rows <= 1986*2^42 < 2^53, while factored hull = 2178*2^42 > 2^53 -> conversion_error_units=1 & eff_ulps > 0!
    let p23 = f64::from(1_u32 << 23);
    let p24 = f64::from(1_u32 << 24);
    let a_big = f64::from(31_u32 << 21);
    let ef_axes = [
        vec![0.0, a_big, a_big, a_big, a_big, a_big, a_big],
        vec![0.0, p23, p24, p24],
        vec![0.0, p23, p24],
    ];
    let ef_fx = FloatMirFixture::new(ef_axes.clone(), SpacePredicateExpr::bool(true));
    let ef_desc = ef_fx.descriptor();
    let ef_problem = FloatAffineRowProblem {
        axis_values: ef_axes.to_vec(),
        scalar_constant: 0.0,
        rows: vec![
            FloatAffineRow { weight: 1.0, constant: 0.0, axis_coeffs: vec![(0, 1.0), (1, -1.0)], provenance: None },
            FloatAffineRow { weight: 1.0, constant: 0.0, axis_coeffs: vec![(0, 1.0), (2, -1.0)], provenance: None },
            FloatAffineRow { weight: 1.0, constant: 0.0, axis_coeffs: vec![(1, 1.0), (2, -1.0)], provenance: None },
        ],
    };
    let ef_enc = prove_host_float_enclosure(
        &ef_problem,
        &ef_desc,
        &safety,
        &make_host_contract(ExtremumDirection::Min),
        1,
        ExtremumDirection::Min,
    )
    .expect("eff_ulps enc");
    assert!(ef_enc.limits.conversion_error_units > 0);
    assert!(ef_enc.limits.max_factored_intermediate_abs > (1_i128 << 53));
    assert!(ef_enc.layout().pairs.contains_key(&(1, 2)));
    let ef_screen = FixedPointScreenPlan::from_enclosure(
        &ef_enc,
        &ef_desc,
        &safety,
        FixedPointScreenConfig {
            scale: FixedPointScale::new(0).expect("S = 1"),
            carrier_width: ScreenCarrierWidth::I64,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: false,
        },
    )
    .expect("eff_ulps screen");
    assert!(ef_screen.source_limits.conversion_error_units > 0);
    assert!(
        ef_screen
            .prefix_table
            .plan
            .range_summary
            .overall_intermediate_hull
            .hi
            > (1_i128 << 53)
    );

    // Also test a contract/screen with explicit source error ULPs (ulps > 0, triggering both bound_q != 0 and eps widening)
    let mut ef_enc_ulps = ef_enc.clone();
    ef_enc_ulps.limits.summation_error_units = 1;
    let ef_screen_ulps = FixedPointScreenPlan::from_enclosure(
        &ef_enc_ulps,
        &ef_desc,
        &safety,
        FixedPointScreenConfig {
            scale: FixedPointScale::new(0).expect("S = 1"),
            carrier_width: ScreenCarrierWidth::I64,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: false,
        },
    )
    .expect("eff_ulps screen with source error");
    assert!(ef_screen_ulps.point_source_error_ulps > 0);

    let ef_pdef = DefId(USER_DEF_ID_BASE + 91);
    let ef_src = ef_fx.expr(HirExpressionKind::Empty, Some(ef_fx.space_ty));
    let ef_call = ef_fx.call_score_f64(
        ef_fx.point_field(ef_pdef, ef_fx.a_sym),
        ef_fx.point_field(ef_pdef, ef_fx.b_sym),
        ef_fx.point_field(ef_pdef, ef_fx.c_sym),
    );
    let ef_body = HirBlock::simple(vec![ef_fx.return_stmt(ef_call)], None, Span::default());
    let ef_shell = ef_fx.expr(
        HirExpressionKind::Reduction {
            op: HirReductionOp::Min,
            source: Box::new(ef_src.clone()),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((ef_pdef, ef_fx.a_sym)),
            filter: None,
            body: Some(ef_body.clone()),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        Some(ef_fx.f64_ty),
    );
    let ef_bind = (ef_pdef, ef_fx.a_sym);
    let ef_red = make_reduction_expr(
        &ef_fx,
        HirReductionOp::Min,
        ef_fx.f64_ty,
        &ef_bind,
        &ef_src,
        &ef_body,
        &ef_shell,
    );
    let ef_cand = make_candidate(&FunctionBuilder::new(&ef_fx.types), ef_red);
    let ef_helper = build_two_row_pair_helper(&ef_fx);

    for mode in [
        FloatRefinementMode::Unscreened(&ef_enc),
        FloatRefinementMode::FixedPointScreened(&ef_screen),
        FloatRefinementMode::FixedPointScreened(&ef_screen_ulps),
    ] {
        let mut b = FunctionBuilder::new(&ef_fx.types);
        let entry = b.fresh_block(Span::default());
        b.switch_to(entry);
        let out_ints = add_param(&mut b, 0, ef_fx.list_int_ty);
        let out_floats = add_param(&mut b, 1, ef_fx.list_f64_ty);
        let c_pruned = declare_i64_counter(&mut b, ef_fx.int_ty);
        let c_replayed = declare_i64_counter(&mut b, ef_fx.int_ty);
        let res = b
            .emit_host_float_refined_route(HostFloatRefinedRouteRequest {
                reduction: ef_red,
                candidate: &ef_cand,
                descriptor: &ef_desc,
                safety: &safety,
                mode: Some(mode),
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: FloatRefinementSeedMode::FirstFeasible { max_probes: 2 },
                counters: FloatRefinementMirCounters {
                    prefixes_pruned: Some(c_pruned),
                    directly_replayed_points: Some(c_replayed),
                    ..Default::default()
                },
            })
            .expect("ef route");
        assert!(matches!(res.outcome, HostFloatRefinedRouteOutcome::Refined(_)));
        push_result_to_lists(
            &mut b,
            &ef_fx,
            HirReductionOp::Min,
            ef_fx.f64_ty,
            res.operand,
            out_ints,
            out_floats,
        );
        let void_mir = MirType::semantic(ef_fx.void_ty);
        append_list_item(&mut b, out_ints, MirOperand::Place(MirPlace::local(c_pruned)), void_mir);
        append_list_item(&mut b, out_ints, MirOperand::Place(MirPlace::local(c_replayed)), void_mir);
        b.terminate_current(MirTerminatorKind::Return(None), Span::default());
        let worker = finalize_builder(b, MirFunctionId(1), None, void_mir);
        let (counts, bits, tensor_creates, max_len) = compile_and_run_float_program(&ef_fx, worker, ef_helper.clone());
        assert_eq!(bits, vec![0.0_f64.to_bits()]);
        assert_eq!(tensor_creates, 2, "expected factor table + row_ext rbuf tensors");
        assert!(u128::try_from(max_len).unwrap_or(u128::MAX) < ef_desc.capacity());
        assert_eq!(
            counts[0], 6,
            "all 6 a=31*2^21 prefixes must prune despite eff_ulps > 0 widening"
        );
        assert!(counts[1] < 84);
    }
}

#[test]
fn space_opt_5_4_validation_rejects_bad_plans_contracts_and_bodies() {
    let safety = simple_safety(ReuseLegality::SpeculatableUnconditionally, false);
    let axes = [vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0]];
    let fx = FloatMirFixture::new(axes, SpacePredicateExpr::bool(true));
    let desc = fx.descriptor();
    let layout = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![2, 2, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: Vec::new(),
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("layout");
    let enc = prove_prefactored_float_enclosure(
        &FloatFactorTableInput {
            layout,
            constant: 0.0,
            unary_cells: BTreeMap::from([(0, vec![0.0, 1.0]), (1, vec![0.0, 1.0]), (2, vec![0.0, 1.0])]),
            pair_cells: BTreeMap::new(),
            provenance: Vec::new(),
        },
        &desc,
        &safety,
        &make_host_contract(ExtremumDirection::Min),
        1,
        ExtremumDirection::Min,
    )
    .expect("enc");
    let screen = FixedPointScreenPlan::from_enclosure(
        &enc,
        &desc,
        &safety,
        FixedPointScreenConfig {
            scale: FixedPointScale::new(0).expect("S=1"),
            carrier_width: ScreenCarrierWidth::I32,
            centering: ScreeningCenteringMode::Uncentered,
            omit_zero_constant: false,
        },
    )
    .expect("screen");

    let pdef = DefId(USER_DEF_ID_BASE + 95);
    let src = fx.expr(HirExpressionKind::Empty, Some(fx.space_ty));
    let call = fx.call_score_f64(
        fx.point_field(pdef, fx.a_sym),
        fx.point_field(pdef, fx.b_sym),
        fx.point_field(pdef, fx.c_sym),
    );
    let good_body = HirBlock::simple(vec![fx.return_stmt(call)], None, Span::default());
    let bind = (pdef, fx.a_sym);
    let make_shell = |body: &HirBlock| {
        fx.expr(
            HirExpressionKind::Reduction {
                op: HirReductionOp::Min,
                source: Box::new(src.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some(bind),
                filter: None,
                body: Some(body.clone()),
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            Some(fx.f64_ty),
        )
    };
    let good_shell = make_shell(&good_body);
    let good_red = make_reduction_expr(&fx, HirReductionOp::Min, fx.f64_ty, &bind, &src, &good_body, &good_shell);
    let good_cand = make_candidate(&FunctionBuilder::new(&fx.types), good_red);

    let check_decline = |mode: FloatRefinementMode<'_>,
                         red: ReductionExpr<'_>,
                         cand: &SpaceExtremumCandidate,
                         expected: HostFloatRefineDecline| {
        let mut b = FunctionBuilder::new(&fx.types);
        let entry = b.fresh_block(Span::default());
        b.switch_to(entry);
        let (bb_len, loc_len, tmp_len) = (b.blocks.len(), b.storage.locals.len(), b.temps.len());
        let err = b
            .emit_host_float_refined_fold(HostFloatRefinedFoldRequest {
                reduction: red,
                candidate: cand,
                descriptor: &desc,
                safety: &safety,
                mode,
                prefix_order: HostPrefixOrder::Forward,
                seed_mode: FloatRefinementSeedMode::None,
                counters: FloatRefinementMirCounters::default(),
            })
            .unwrap_err();
        assert_eq!(err, expected);
        assert_eq!(
            (b.blocks.len(), b.storage.locals.len(), b.temps.len()),
            (bb_len, loc_len, tmp_len)
        );
    };

    // 1. Mismatched screened_cells.len()
    let mut bad_screen = screen.clone();
    bad_screen.screened_cells.pop();
    check_decline(
        FloatRefinementMode::FixedPointScreened(&bad_screen),
        good_red,
        &good_cand,
        HostFloatRefineDecline::LayoutMismatch,
    );

    // 2. Negative max_factored_intermediate_abs
    let mut bad_neg = enc.clone();
    bad_neg.limits.max_factored_intermediate_abs = -1;
    check_decline(
        FloatRefinementMode::Unscreened(&bad_neg),
        good_red,
        &good_cand,
        HostFloatRefineDecline::UnsupportedContract,
    );

    // 3. Bad comparison policy (EitherSignedZeroAllowed)
    let mut bad_policy = enc.clone();
    bad_policy.limits.policy.comparison.signed_zero_rule = SignedZeroRule::EitherSignedZeroAllowed;
    check_decline(
        FloatRefinementMode::Unscreened(&bad_policy),
        good_red,
        &good_cand,
        HostFloatRefineDecline::UnsupportedContract,
    );

    // 4. Non-yielding fallthrough body (`if true { return 1.0 }` without else or tail expr)
    let cond = fx.expr(HirExpressionKind::Literal(HirLiteral::Bool(true)), Some(fx.bool_ty));
    let val = fx.expr(HirExpressionKind::Literal(HirLiteral::Float(1.0)), Some(fx.f64_ty));
    let if_expr = fx.expr(
        HirExpressionKind::If {
            cond: Box::new(cond),
            then_block: HirBlock::simple(vec![fx.return_stmt(val)], None, Span::default()),
            then_catch: None,
            else_block: None,
        },
        Some(fx.void_ty),
    );
    let if_stmt = HirStatement { id: fx.hir_id(), kind: HirStatementKind::Expr(if_expr), span: Span::default() };
    let fall_body = HirBlock::simple(vec![if_stmt], None, Span::default());
    let fall_shell = make_shell(&fall_body);
    let fall_red = make_reduction_expr(&fx, HirReductionOp::Min, fx.f64_ty, &bind, &src, &fall_body, &fall_shell);
    let fall_cand = make_candidate(&FunctionBuilder::new(&fx.types), fall_red);
    check_decline(
        FloatRefinementMode::Unscreened(&enc),
        fall_red,
        &fall_cand,
        HostFloatRefineDecline::BodyLoweringFailed,
    );

    // 5. Effectful body (`body_has_effects` via ReadLine)
    let read_expr = fx.expr(HirExpressionKind::ReadLine, Some(fx.f64_ty));
    let eff_body = HirBlock::simple(vec![fx.return_stmt(read_expr)], None, Span::default());
    let eff_shell = make_shell(&eff_body);
    let eff_red = make_reduction_expr(&fx, HirReductionOp::Min, fx.f64_ty, &bind, &src, &eff_body, &eff_shell);
    let mut eff_cand = good_cand;
    eff_cand.expr_id = eff_shell.id;
    check_decline(
        FloatRefinementMode::Unscreened(&enc),
        eff_red,
        &eff_cand,
        HostFloatRefineDecline::UnsupportedOperator,
    );
}
