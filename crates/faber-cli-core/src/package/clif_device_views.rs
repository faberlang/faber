//! Bridge tensor views for the CLIF-JIT host: deep copies, reshapes, slices, shape checks.

use super::*;

#[cfg(test)]
#[path = "clif_device_views_test.rs"]
mod tests;
use radix_mir_values::RunnerError;
use radix_mir_values::tensor_edge::{
    CustomEdgeCallbacks, CustomEdgeOracle, RunnerCustomEdgePolicy, custom_edge_error,
};

/// Copy one tensor's logical cells, resolving custom edges outside the bridge borrow.
///
/// An ordinary tensor keeps the deep-copy path (including view addressing and device
/// synchronization). A resolved custom policy reads each cell through the checked path, so a
/// callback can reenter the bridge and a remap failure keeps the interpreter's identity.
pub(super) fn duplicate_tensor_value(
    source: &TensorValue,
) -> Result<Value, radix_mir_values::RunnerError> {
    if source.edge_ops.is_empty() {
        let copied = Value::Tensor(Rc::new(RefCell::new(source.clone()))).deep_copy();
        if let Some(error) = source.take_residency_error() {
            return Err(error);
        }
        return Ok(copied);
    }
    let values = match source.logical_values_checked() {
        Ok(Some(values)) => values,
        Ok(None) => {
            return Err(source.host_read_error(|| {
                RunnerError::internal(Span::default(), "tensor duplicate layout is invalid")
            }));
        }
        Err(error) => return Err(custom_edge_error(error, Span::default())),
    };
    // Copy all cells together so aliases between elements share one copy memo.
    let values = match Value::Array(Rc::new(RefCell::new(values))).deep_copy() {
        Value::Array(values) => values.borrow().clone(),
        _ => {
            return Err(RunnerError::internal(
                Span::default(),
                "tensor duplicate copy is invalid",
            ));
        }
    };
    let copied = TensorValue::try_contiguous(values, source.shape.clone()).ok_or_else(|| {
        RunnerError::internal(Span::default(), "tensor duplicate layout is invalid")
    })?;
    Ok(Value::Tensor(Rc::new(RefCell::new(copied))))
}

// Resolve one logical cell outside the bridge borrow without materializing the tensor:
// custom policies can call back into the bridge, and short-circuiting consumers avoid
// touching cells past the first decisive element.
pub(super) fn view_logical_value(
    arena: &Arena,
    tensor: &TensorValue,
    index: usize,
    layout_error: &str,
) -> Value {
    match tensor.logical_value_checked(index) {
        Ok(Some(value)) => value,
        Ok(None) => with_bridge(arena, |state| match tensor.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, layout_error),
        }),
        Err(error) => with_bridge(arena, |state| {
            let error = radix_mir_values::tensor_edge::custom_edge_error(error, Span::default());
            fail_run(arena, state, &error)
        }),
    }
}

// Resolve outside the bridge borrow: custom policies can call back into the bridge.
pub(super) fn view_logical_values(
    arena: &Arena,
    tensor: &TensorValue,
    layout_error: &str,
) -> Vec<Value> {
    match tensor.logical_values_checked() {
        Ok(Some(values)) => values,
        Ok(None) => with_bridge(arena, |state| match tensor.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, layout_error),
        }),
        Err(error) => with_bridge(arena, |state| {
            let error = radix_mir_values::tensor_edge::custom_edge_error(error, Span::default());
            fail_run(arena, state, &error)
        }),
    }
}

/// Compare tensor shape and all logical cells with value equality.
///
/// # Safety
///
/// Both handles name live tensors in the bridge registry.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_whole_eq(arena: *const Arena, left: i64, right: i64) -> i8 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let (left, right) = with_bridge(arena, |state| {
        (
            lookup_tensor(arena, state, left),
            lookup_tensor(arena, state, right),
        )
    });
    let left = left.borrow().clone();
    let right = right.borrow().clone();
    if left.shape != right.shape {
        return 0;
    }
    let left_values = view_logical_values(arena, &left, "tensor equality layout is invalid");
    let right_values = view_logical_values(arena, &right, "tensor equality layout is invalid");
    i8::from(left_values == right_values)
}

fn compare_bridge_values(arena: &Arena, op_code: i64, left: &Value, right: &Value) -> bool {
    let apply = |ord_ok: bool| ord_ok;
    match (left, right) {
        (Value::Float(a), Value::Float(b)) => apply(match op_code {
            0 => a < b,
            1 => a <= b,
            2 => a > b,
            3 => a >= b,
            _ => trap(arena, "shaped compare operator code is invalid"),
        }),
        (Value::Int(a), Value::Int(b)) => apply(match op_code {
            0 => a < b,
            1 => a <= b,
            2 => a > b,
            3 => a >= b,
            _ => trap(arena, "shaped compare operator code is invalid"),
        }),
        (Value::UInt(a), Value::UInt(b)) => apply(match op_code {
            0 => a < b,
            1 => a <= b,
            2 => a > b,
            3 => a >= b,
            _ => trap(arena, "shaped compare operator code is invalid"),
        }),
        (Value::Int(a), Value::UInt(b)) => {
            let (a, b) = (i128::from(*a), i128::from(*b));
            match op_code {
                0 => a < b,
                1 => a <= b,
                2 => a > b,
                3 => a >= b,
                _ => trap(arena, "shaped compare operator code is invalid"),
            }
        }
        (Value::UInt(a), Value::Int(b)) => {
            let (a, b) = (i128::from(*a), i128::from(*b));
            match op_code {
                0 => a < b,
                1 => a <= b,
                2 => a > b,
                3 => a >= b,
                _ => trap(arena, "shaped compare operator code is invalid"),
            }
        }
        _ => trap(arena, "shaped compare requires matching numeric operands"),
    }
}

fn decode_bridge_scalar(arena: &Arena, tag: i32, bits: i64) -> Value {
    match i64::from(tag) {
        abi::TAG_FLOAT | abi::TAG_FLOAT32 => Value::Float(f64::from_bits(bits.cast_unsigned())),
        abi::TAG_INT => Value::Int(bits),
        abi::TAG_U64 => Value::UInt(bits.cast_unsigned()),
        _ => trap(arena, "shaped compare scalar tag is invalid"),
    }
}

/// Fused whole-tensor comparison reduction for the CLIF-JIT device bridge.
///
/// Short-circuits on the first failing element and never constructs a boolean mask tensor.
///
/// # Safety
///
/// `arena` is the run's live root arena; any `TAG_TENSOR` cell names a live bridge tensor.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_shaped_compare(
    arena: *const Arena,
    op_code: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
) -> i8 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    if !(0..=3).contains(&op_code) {
        trap(arena, "shaped compare operator code is invalid");
    }
    let left_is_tensor = i64::from(left_tag) == abi::TAG_TENSOR;
    let right_is_tensor = i64::from(right_tag) == abi::TAG_TENSOR;
    const LAYOUT_ERROR: &str = "shaped compare tensor layout is invalid";
    match (left_is_tensor, right_is_tensor) {
        (true, true) => {
            let (left, right) = with_bridge(arena, |state| {
                (
                    lookup_tensor(arena, state, left_bits),
                    lookup_tensor(arena, state, right_bits),
                )
            });
            let left = left.borrow().clone();
            let right = right.borrow().clone();
            if left.shape != right.shape {
                trap(arena, "shaped compare tensor shapes do not match");
            }
            let count = left
                .logical_len()
                .unwrap_or_else(|| trap(arena, LAYOUT_ERROR));
            for index in 0..count {
                let a = view_logical_value(arena, &left, index, LAYOUT_ERROR);
                let b = view_logical_value(arena, &right, index, LAYOUT_ERROR);
                if !compare_bridge_values(arena, op_code, &a, &b) {
                    return 0;
                }
            }
            1
        }
        (true, false) => {
            let left = with_bridge(arena, |state| lookup_tensor(arena, state, left_bits));
            let left = left.borrow().clone();
            let scalar = decode_bridge_scalar(arena, right_tag, right_bits);
            let count = left
                .logical_len()
                .unwrap_or_else(|| trap(arena, LAYOUT_ERROR));
            for index in 0..count {
                let a = view_logical_value(arena, &left, index, LAYOUT_ERROR);
                if !compare_bridge_values(arena, op_code, &a, &scalar) {
                    return 0;
                }
            }
            1
        }
        (false, true) => {
            let right = with_bridge(arena, |state| lookup_tensor(arena, state, right_bits));
            let right = right.borrow().clone();
            let scalar = decode_bridge_scalar(arena, left_tag, left_bits);
            let count = right
                .logical_len()
                .unwrap_or_else(|| trap(arena, LAYOUT_ERROR));
            for index in 0..count {
                let b = view_logical_value(arena, &right, index, LAYOUT_ERROR);
                if !compare_bridge_values(arena, op_code, &scalar, &b) {
                    return 0;
                }
            }
            1
        }
        (false, false) => trap(arena, "shaped compare requires at least one shaped operand"),
    }
}

/// Deep-copy one tensor: (handle) -> handle. A `copy` binding is independent
/// storage, so writes through one name never cross the other.
///
/// # Safety
///
/// The arena pointer is the run's live root arena; the handle names a registry tensor.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_duplicate(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let source = with_bridge(arena, move |state| lookup_tensor(arena, state, handle));
    let snapshot = source.borrow().clone();
    // Resolve custom edges outside the bridge borrow: a remap shim reenters the bridge.
    let copied = duplicate_tensor_value(&snapshot)
        .unwrap_or_else(|error| with_bridge(arena, |state| fail_run(arena, state, &error)));
    let Value::Tensor(tensor) = copied else {
        with_bridge(arena, |_state| {
            trap(arena, "tensor duplicate result carrier")
        })
    };
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[handle]);
        tensor_handle(state, &tensor)
    })
}

/// Share storage without forcing a device-resident tensor back to the host.
///
/// # Safety
/// The arena, tensor handle, and integer shape list are live for the call.
pub(super) unsafe extern "C" fn tensor_reshape(
    arena: *const Arena,
    handle: i64,
    shape: *mut List,
) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        use radix_runtime_contract::tensor::{ERR_FORMA_ELEMENT_COUNT, ERR_FORMA_RESHAPE_COUNT};
        collect_if_due(arena, state, &[handle]);
        let shape = shape_from_list(arena, shape, ERR_FORMA_RESHAPE_COUNT);
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        let count = source
            .logical_len()
            .unwrap_or_else(|| trap(arena, "tensor reshape input layout is invalid"));
        match tensor_shape_element_count(&shape) {
            Some(expected) if expected == count => {}
            Some(_) => trap(arena, ERR_FORMA_ELEMENT_COUNT),
            None => trap(arena, ERR_ELEMENT_COUNT_OVERFLOW),
        }
        let view = source
            .reshaped_view(shape)
            .unwrap_or_else(|| trap(arena, "tensor reshape requires a layout-preserving view"));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Broadcast as a shared-storage view; no cells are copied or downloaded.
///
/// # Safety
/// The arena, tensor handle and shape list are live for the call.
pub(super) unsafe extern "C" fn tensor_expand(
    arena: *const Arena,
    handle: i64,
    shape: *mut List,
) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
        let source = lookup_tensor(arena, state, handle);
        let view = source
            .borrow()
            .expanded_view(shape)
            .unwrap_or_else(|| trap(arena, "tensor expanded shape is incompatible with receiver"));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Shift a tensor's logical coordinate space as a lazy view: (handle, signed shift list) -> handle.
///
/// The result shares the receiver's storage and records the displacement in its own edge history,
/// like the runner's `tensor_shift`; nothing is copied or read here. Reads resolve the shift
/// against the receiver's extents, so an unresolved shift yields optional holes and a resolved one
/// maps through its policy. A displacement whose rank differs from the receiver's is the runner's
/// named rank failure.
///
/// # Safety
///
/// The arena, tensor handle and shift list are live for the call.
pub(super) unsafe extern "C" fn tensor_shift(
    arena: *const Arena,
    handle: i64,
    shift: *mut List,
) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        // SAFETY: the caller keeps the shift list live for this call.
        let shift = unsafe { list_cells(arena, shift) }
            .into_iter()
            .map(|(tag, bits)| {
                if tag == abi::TAG_INT as i32 {
                    i128::from(bits)
                } else {
                    trap(arena, ERR_TENSOR_EDGE_RANK_MISMATCH);
                }
            })
            .collect::<Vec<_>>();
        let source = lookup_tensor(arena, state, handle);
        let mut view = source.borrow().clone();
        if shift.len() != view.shape.len() {
            trap(arena, ERR_TENSOR_EDGE_RANK_MISMATCH);
        }
        view.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(shift));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Resolve the newest unresolved shift under one built-in edge policy: (handle, policy) -> handle.
///
/// Policy codes are `0` clamp, `1` reflect and `2` wrap, the runner's built-in mapping set. The
/// view stays lazy: only its coordinate lookup changes, so storage and residency are shared with
/// the receiver exactly as an unresolved shift's are.
///
/// # Safety
///
/// The arena and tensor handle are live for the call.
pub(super) unsafe extern "C" fn tensor_limes_builtin(
    arena: *const Arena,
    handle: i64,
    policy: i64,
) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    let policy = match policy {
        0 => BuiltinEdgePolicy::Clamp,
        1 => BuiltinEdgePolicy::Reflect,
        2 => BuiltinEdgePolicy::Wrap,
        _ => trap(arena, ERR_TENSOR_EDGE_POLICY_INVALID),
    };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let mut view = source.borrow().clone();
        if !view.resolve_edge_shift(TensorEdgeResolution::Builtin(policy)) {
            trap(arena, ERR_TENSOR_EDGE_NOT_SHIFTED);
        }
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// One resolved custom edge policy whose callbacks are generated-code shims.
///
/// The bridge only owns the two code pointers, the empty policy receiver and the run arena; the
/// mapping semantics stay in `radix_mir_values::tensor_edge`, the same helpers the interpreter
/// applies. An in-bounds read never calls back, matching the runner's descriptor contract.
struct JitEdgeCallbacks {
    arena: *const Arena,
    receiver: i64,
    remap: *const u8,
    transform: *const u8,
}

impl JitEdgeCallbacks {
    /// Build the `i64` coordinate list a callback shim takes as its argument.
    fn coordinate_list(&self, coordinates: &[i64]) -> i64 {
        // SAFETY: the arena is the run's live root arena for this read.
        let arena = unsafe { &*self.arena };
        // SAFETY: the runtime owns the fresh list storage.
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for coordinate in coordinates {
            // SAFETY: `list` is live for the call.
            unsafe { push_cell(arena, list, abi::TAG_INT as i32, *coordinate) };
        }
        list as i64
    }
}

impl CustomEdgeOracle for JitEdgeCallbacks {
    fn remap(&self, displaced: &[i64]) -> Result<Vec<i64>, RunnerError> {
        let coordinate = self.coordinate_list(displaced);
        // SAFETY: the shim address is the function-value adapter the lowering emitted for this
        // callback; the arena is live and the coordinate list is a live handle.
        let remap: unsafe extern "C" fn(*const Arena, i64, i64, i64) -> i64 =
            unsafe { std::mem::transmute(self.remap) };
        // SAFETY: the shim takes the arena, one unused environment word, the policy receiver and
        // the coordinate list.
        let mapped = unsafe { remap(self.arena, 0, self.receiver, coordinate) };
        if mapped == 0 {
            return Err(RunnerError::internal(
                Span::default(),
                "tensor edge remap returned no coordinate",
            ));
        }
        // SAFETY: the shim returned a live list of coordinate cells.
        let cells = unsafe { list_cells(&*self.arena, mapped as *mut List) };
        let mut coordinates = Vec::with_capacity(cells.len());
        for (tag, bits) in cells {
            if tag != abi::TAG_INT as i32 {
                return Err(RunnerError::internal(
                    Span::default(),
                    "tensor edge remap returned a non-integer coordinate",
                ));
            }
            coordinates.push(bits);
        }
        Ok(coordinates)
    }

    fn transform(&self, displaced: &[i64], value: Value) -> Result<Value, RunnerError> {
        // A policy that implements only `remap` declares no value transform; the runner's
        // descriptor contract then keeps the selected cell unchanged.
        if self.transform.is_null() {
            return Ok(value);
        }
        let coordinate = self.coordinate_list(displaced);
        // Every numeric element kind crosses the host ABI as its widened carrier (`i64` integer,
        // `f64` float); booleans keep their byte carrier.
        let result = match value {
            // SAFETY: see `Self::remap`; the shim's last parameter and result are the element.
            Value::Float(bits) => {
                let transform: unsafe extern "C" fn(*const Arena, i64, i64, i64, f64) -> f64 =
                    unsafe { std::mem::transmute(self.transform) };
                // SAFETY: live arena, receiver, coordinate list and element.
                Value::Float(unsafe { transform(self.arena, 0, self.receiver, coordinate, bits) })
            }
            Value::Int(bits) => {
                let transform: unsafe extern "C" fn(*const Arena, i64, i64, i64, i64) -> i64 =
                    unsafe { std::mem::transmute(self.transform) };
                // SAFETY: live arena, receiver, coordinate list and element.
                Value::Int(unsafe { transform(self.arena, 0, self.receiver, coordinate, bits) })
            }
            Value::UInt(bits) => {
                let transform: unsafe extern "C" fn(*const Arena, i64, i64, i64, i64) -> i64 =
                    unsafe { std::mem::transmute(self.transform) };
                let wide = i64::from_ne_bytes(bits.to_ne_bytes());
                // SAFETY: live arena, receiver, coordinate list and element.
                let mapped = unsafe { transform(self.arena, 0, self.receiver, coordinate, wide) };
                Value::UInt(u64::from_ne_bytes(mapped.to_ne_bytes()))
            }
            Value::Bool(set) => {
                let transform: unsafe extern "C" fn(*const Arena, i64, i64, i64, i8) -> i8 =
                    unsafe { std::mem::transmute(self.transform) };
                // SAFETY: live arena, receiver, coordinate list and element.
                Value::Bool(unsafe {
                    transform(self.arena, 0, self.receiver, coordinate, i8::from(set)) != 0
                })
            }
            other => {
                return Err(RunnerError::internal(
                    Span::default(),
                    format!("tensor edge transform carrier {other:?}"),
                ));
            }
        };
        Ok(result)
    }
}

/// Resolve the newest unresolved shift under one custom edge policy.
///
/// `receiver` is the empty policy record each callback takes first; `remap` and `transform` are
/// the callback shims' code pointers, with zero meaning the policy declares no value transform.
/// The view stays lazy: the bridge keeps the callbacks and resolves each out-of-bounds read
/// through the runner's own descriptor helpers, so an in-bounds read never reenters generated
/// code.
///
/// # Safety
///
/// The arena and tensor handle are live for the call, and both code pointers are callback shims
/// of this image or zero.
pub(super) unsafe extern "C" fn tensor_limes_custom(
    arena: *const Arena,
    handle: i64,
    receiver: i64,
    remap: *const u8,
    transform: *const u8,
) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    if remap.is_null() {
        trap(arena, ERR_TENSOR_EDGE_POLICY_INVALID);
    }
    let callbacks = CustomEdgeCallbacks::new(Rc::new(JitEdgeCallbacks {
        arena: arena as *const Arena,
        receiver,
        remap,
        transform,
    }));
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let mut view = source.borrow().clone();
        if !view.resolve_edge_shift(TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Host(
            callbacks,
        ))) {
            trap(arena, ERR_TENSOR_EDGE_NOT_SHIFTED);
        }
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Transpose the last two axes as a shared-storage view, without a readback.
///
/// # Safety
/// The arena and tensor handle are live for the call.
pub(super) unsafe extern "C" fn tensor_transpose(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        let view = source
            .transposed_view()
            .unwrap_or_else(|| trap(arena, "tensor transpose view is invalid"));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Permute the axes of a tensor as a shared-storage view, without a readback.
///
/// `axes[output]` names the source axis. A map the storage layout cannot express
/// terminates the run like the interpreter's refused view.
///
/// # Safety
/// The arena, tensor handle and `axes` array of `axis_count` entries are live for the call.
pub(super) unsafe extern "C" fn tensor_permute(
    arena: *const Arena,
    handle: i64,
    axes_ptr: *const i64,
    axis_count: i64,
) -> i64 {
    // SAFETY: generated code passes its live root arena and a valid stack array of axes.
    let arena = unsafe { &*arena };
    let Ok(count) = usize::try_from(axis_count) else {
        trap(arena, "tensor permute axis count must be non-negative");
    };
    let cells = if count == 0 {
        &[]
    } else {
        // SAFETY: `axes_ptr` points to `count` i64 source axes in the caller's stack slot.
        unsafe { std::slice::from_raw_parts(axes_ptr, count) }
    };
    let mut order = Vec::with_capacity(count);
    for &cell in cells {
        let Ok(axis) = usize::try_from(cell) else {
            trap(arena, "tensor permute axes must be non-negative");
        };
        order.push(axis);
    }
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let source = lookup_tensor(arena, state, handle);
        let source = source.borrow();
        let view = source
            .permuted_view(&order)
            .unwrap_or_else(|| trap(arena, "tensor permute view is invalid"));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// Mean uses binary64 accumulation in logical order, including NaN for empty input.
///
/// # Safety
/// The arena and tensor handle are live for the call.
#[allow(clippy::cast_precision_loss)]
pub(super) unsafe extern "C" fn tensor_mean(arena: *const Arena, handle: i64) -> f64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    let source = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = source.borrow().clone();
    let values = view_logical_values(arena, &snapshot, "tensor logical layout is invalid");
    let mut sum = 0.0;
    for value in &values {
        sum += value_as_float(arena, value);
    }
    sum / values.len() as f64
}

/// Materialize a view using the shared typed deep-copy path, not a boxed cell walk.
///
/// # Safety
/// The arena and tensor handle are live for the call.
pub(super) unsafe extern "C" fn tensor_materialize(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena_ref = unsafe { &*arena };
    with_bridge(arena_ref, |state| {
        let source = lookup_tensor(arena_ref, state, handle);
        let source = source.borrow();
        if source.has_unresolved_edge_shift() {
            trap(
                arena_ref,
                "tensor materialize cannot escape unresolved shifted edges",
            );
        }
    });
    // SAFETY: the same live arena and registered tensor handle.
    unsafe { tensor_duplicate(arena, handle) }
}

/// Read a tensor's extents as a fresh list of integer cells, one per axis in axis order.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
pub(super) unsafe extern "C" fn tensor_shape(arena: *const Arena, handle: i64) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for extent in &borrow.shape {
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, list, abi::TAG_INT as i32, *extent) };
        }
        list
    })
}

#[allow(dead_code)]
pub(super) fn reshape_tensor_view(
    tensor: &TensorValue,
    shape: Vec<i64>,
) -> Result<TensorValue, &'static str> {
    let count = tensor
        .logical_len()
        .ok_or("tensor reshape input layout is invalid")?;
    let requested = tensor_shape_element_count(&shape)
        .ok_or(radix_runtime_contract::tensor::ERR_ELEMENT_COUNT_OVERFLOW)?;
    if requested != count {
        return Err(radix_runtime_contract::tensor::ERR_FORMA_ELEMENT_COUNT);
    }
    tensor
        .reshaped_view(shape)
        .ok_or("tensor reshape requires a layout-preserving view")
}

/// Slice and optionally drop axes, preserving shared storage and residency.
///
/// # Safety
/// All five descriptor lists are live for this call; `handle` is a bridge tensor.
pub(super) unsafe extern "C" fn tensor_slice_nd(
    arena: *const Arena,
    handle: i64,
    starts: *mut List,
    ends: *mut List,
    steps: *mut List,
    keeps: *mut List,
    inclusives: *mut List,
) -> i64 {
    // SAFETY: the running image owns this arena throughout the call.
    let arena = unsafe { &*arena };
    let starts = shape_from_list(arena, starts, ERR_ACCIPE_INVALID_INDEX);
    let ends = shape_from_list(arena, ends, ERR_ACCIPE_INVALID_INDEX);
    let steps = shape_from_list(arena, steps, ERR_ACCIPE_INVALID_INDEX);
    let keeps = view_flags(arena, keeps);
    let inclusives = view_flags(arena, inclusives);
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let tensor = lookup_tensor(arena, state, handle);
        let view = slice_tensor_view(
            &tensor.borrow(),
            &starts,
            &ends,
            &steps,
            &keeps,
            &inclusives,
        )
        .unwrap_or_else(|message| trap(arena, message));
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

/// A storage-sharing window over axis zero: `[start, end)` stepped by `step`.
///
/// The generated caller has checked the bounds and the step; an empty window keeps the source
/// offset, so a window at the end of the axis reads nothing past the backing.
///
/// # Safety
/// `handle` is a bridge tensor and `arena` is the run's live root arena.
pub(super) unsafe extern "C" fn tensor_slice(
    arena: *const Arena,
    handle: i64,
    start: i64,
    end: i64,
    step: i64,
) -> i64 {
    // SAFETY: the running image owns this arena throughout the call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let rank = borrow.shape.len();
        if rank == 0 {
            trap(arena, "tensor slice requires rank at least one");
        }
        if rank == 1 && borrow.data.packed_facts().is_some() {
            trap(arena, "tensor slice view crosses packed row padding");
        }
        let (start, end) = if start == end { (0, 0) } else { (start, end) };
        let mut starts = vec![0; rank];
        let mut ends = borrow.shape.clone();
        let mut steps = vec![1; rank];
        starts[0] = start;
        ends[0] = end;
        steps[0] = step;
        let keeps = vec![true; rank];
        let inclusives = vec![false; rank];
        let view = slice_tensor_view(&borrow, &starts, &ends, &steps, &keeps, &inclusives)
            .unwrap_or_else(|message| trap(arena, message));
        drop(borrow);
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    })
}

fn view_flags(arena: &Arena, list: *mut List) -> Vec<bool> {
    // SAFETY: the image holds the descriptor list live throughout the call.
    unsafe { list_cells(arena, list) }
        .into_iter()
        .map(|(tag, bits)| {
            if i64::from(tag) != abi::TAG_BOOL {
                trap(arena, "bivalens list type mismatch");
            }
            bits != 0
        })
        .collect()
}

/// The runner's checked strided-view law, including axis drops and inclusive endpoints.
pub(super) fn slice_tensor_view(
    tensor: &TensorValue,
    starts: &[i64],
    ends: &[i64],
    steps: &[i64],
    keeps: &[bool],
    inclusives: &[bool],
) -> Result<TensorValue, &'static str> {
    let rank = tensor.shape.len();
    if [
        starts.len(),
        ends.len(),
        steps.len(),
        keeps.len(),
        inclusives.len(),
    ]
    .iter()
    .any(|len| *len != rank)
    {
        return Err(ERR_ACCIPE_INVALID_INDEX);
    }
    let mut shape = Vec::with_capacity(rank);
    let mut strides = Vec::with_capacity(rank);
    let mut offset = tensor.offset;
    for axis in 0..rank {
        let step = steps[axis];
        let start = starts[axis];
        let end = ends[axis]
            .checked_add(i64::from(inclusives[axis]))
            .ok_or("tensor slice-nd shape overflow")?;
        if step < 1
            || start < 0
            || start > end
            || end > tensor.shape[axis]
            || (!keeps[axis] && start >= tensor.shape[axis])
        {
            return Err(ERR_ACCIPE_INVALID_INDEX);
        }
        let step_stride = isize::try_from(step).map_err(|_| "tensor slice-nd stride overflow")?;
        let axis_stride = tensor.strides[axis];
        let delta = isize::try_from(start)
            .map_err(|_| "tensor slice-nd offset overflow")?
            .checked_mul(axis_stride)
            .ok_or("tensor slice-nd stride overflow")?;
        offset = offset
            .checked_add(delta)
            .ok_or("tensor slice-nd offset overflow")?;
        if keeps[axis] {
            let extent = usize::try_from(end - start)
                .map_err(|_| "tensor slice-nd shape overflow")?
                .div_ceil(usize::try_from(step).map_err(|_| "tensor slice-nd shape overflow")?);
            shape.push(i64::try_from(extent).map_err(|_| "tensor slice-nd shape overflow")?);
            strides.push(
                axis_stride
                    .checked_mul(step_stride)
                    .ok_or("tensor slice-nd stride overflow")?,
            );
        }
    }
    // Packed sources are aligned, so preserving the complete inner row is
    // equivalent to the packed view law. Keep this in sync with that law and
    // the interpreter's slice-nd guard; rank-1 axis-zero parity is separate.
    if rank > 0 && tensor.data.packed_facts().is_some() {
        let last = rank - 1;
        if !keeps[last]
            || starts[last] != 0
            || steps[last] != 1
            || ends[last].checked_add(i64::from(inclusives[last])) != Some(tensor.shape[last])
        {
            return Err("tensor slice view crosses packed row padding");
        }
    }
    tensor
        .logical_view(shape, strides, offset)
        .ok_or("tensor slice-nd view exceeds backing storage")
}

/// Read one axis extent.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_extent(arena: *const Arena, handle: i64, axis: i32) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        borrow
            .shape
            .get(usize::try_from(axis).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or_else(|| trap(arena, "tensor extent axis is out of range for the carrier"))
    })
}

/// Evaluate a serialized shape-check descriptor against tagged call arguments.
///
/// # Safety
///
/// `descriptor` is `length` readable bytes and `arguments` a live list handle.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_shape_check(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: the lowering emitted the descriptor as module data; it is readable
    // for the image's lifetime.
    let bytes = if descriptor.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    let check = decode_shape_check(arena, bytes);
    with_bridge(arena, |state| {
        // SAFETY: caller holds the list live for the call.
        let (arguments, decoding_errors) =
            decode_shape_arguments(arena, state, unsafe { list_cells(arena, arguments) });
        for binding in &check.size_bindings {
            if radix_mir_values::shape_expr_uses_nil_carrier(&binding.witness, &arguments) {
                continue;
            }
            if let Err(error) =
                recoverable_shape_expression_value(&binding.witness, &arguments, Span::default())
            {
                let message = shape_error_message(
                    &binding.witness,
                    &arguments,
                    &decoding_errors,
                    &error.message,
                );
                return faber_rt_clif::text_from_utf8(arena, message.as_bytes()) as i64;
            }
        }
        for relation in &check.relations {
            if radix_mir_values::shape_expr_uses_nil_carrier(&relation.left, &arguments)
                || radix_mir_values::shape_expr_uses_nil_carrier(&relation.right, &arguments)
            {
                continue;
            }
            let left = match recoverable_shape_expression_value(
                &relation.left,
                &arguments,
                Span::default(),
            ) {
                Ok(value) => value,
                Err(error) => {
                    let message = shape_error_message(
                        &relation.left,
                        &arguments,
                        &decoding_errors,
                        &error.message,
                    );
                    return faber_rt_clif::text_from_utf8(arena, message.as_bytes()) as i64;
                }
            };
            let right = match recoverable_shape_expression_value(
                &relation.right,
                &arguments,
                Span::default(),
            ) {
                Ok(value) => value,
                Err(error) => {
                    let message = shape_error_message(
                        &relation.right,
                        &arguments,
                        &decoding_errors,
                        &error.message,
                    );
                    return faber_rt_clif::text_from_utf8(arena, message.as_bytes()) as i64;
                }
            };
            if left != right {
                let message = format!("tensor runtime shape mismatch: {left} != {right}");
                return faber_rt_clif::text_from_utf8(arena, message.as_bytes()) as i64;
            }
        }
        0
    })
}

/// Evaluate one shape extent against the tagged call arguments and return the exact `u64` extent.
///
/// The descriptor is a shape check with no relations and a single size binding; its witness is
/// the extent. An invalid extent terminates the run with the same failure message.
///
/// # Safety
///
/// `arena` is the run's live root arena, `descriptor` is readable for `length` bytes (or null when
/// `length` is zero), and `arguments` is a live runtime list.
pub(super) unsafe extern "C" fn tensor_shape_size(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    arguments: *mut List,
) -> u64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let length = usize::try_from(length).unwrap_or(0);
    // SAFETY: the lowering emitted the descriptor as module data; it is readable
    // for the image's lifetime.
    let bytes = if descriptor.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(descriptor, length) }
    };
    let check = decode_shape_check(arena, bytes);
    let Some(binding) = check.size_bindings.first() else {
        trap(arena, "device bridge shape descriptor");
    };
    with_bridge(arena, |state| {
        // SAFETY: caller holds the list live for the call.
        let (arguments, decoding_errors) =
            decode_shape_arguments(arena, state, unsafe { list_cells(arena, arguments) });
        match recoverable_shape_expression_value(&binding.witness, &arguments, Span::default()) {
            Ok(extent) => extent,
            Err(error) => trap(
                arena,
                shape_error_message(
                    &binding.witness,
                    &arguments,
                    &decoding_errors,
                    &error.message,
                ),
            ),
        }
    })
}

/// Retain failed scalar decodes until the corresponding shape expression is evaluated.
/// Optional absent tensor carriers can skip an entire relation before its other operands matter.
fn decode_shape_arguments(
    arena: &Arena,
    state: &BridgeState,
    cells: Vec<(i32, i64)>,
) -> (Vec<Value>, Vec<Option<&'static str>>) {
    let mut values = Vec::with_capacity(cells.len());
    let mut errors = Vec::new();
    let count = cells.len();
    for (tag, bits) in cells {
        match shape_argument_value(arena, state, tag, bits) {
            Ok(value) => values.push(value),
            Err(error) => {
                if errors.is_empty() {
                    errors.resize(count, None);
                }
                errors[values.len()] = Some(error);
                values.push(Value::Nil);
            }
        }
    }
    (values, errors)
}

/// Recover the exact wide-scalar error only when it caused the evaluator's first
/// noninteger-scalar failure. Other expression errors retain their original order.
fn shape_error_message<'a>(
    expression: &MirShapeExpr,
    arguments: &[Value],
    decoding_errors: &[Option<&'static str>],
    original: &'a str,
) -> &'a str {
    fn first_noninteger(expression: &MirShapeExpr, arguments: &[Value]) -> Option<usize> {
        match expression {
            MirShapeExpr::ScalarArgument { argument } => {
                let index = usize::try_from(*argument).ok()?;
                (!matches!(arguments.get(index), Some(Value::Int(_) | Value::UInt(_))))
                    .then_some(index)
            }
            MirShapeExpr::Affine { base, .. } => first_noninteger(base, arguments),
            MirShapeExpr::Divide { numerator, .. } => first_noninteger(numerator, arguments),
            MirShapeExpr::Product(factors) => factors
                .iter()
                .find_map(|factor| first_noninteger(factor, arguments)),
            _ => None,
        }
    }
    if original == radix_runtime_contract::trap::text::TENSOR_SHAPE_SCALAR_NOT_INTEGER
        && let Some(index) = first_noninteger(expression, arguments)
        && let Some(Some(message)) = decoding_errors.get(index)
    {
        return message;
    }
    original
}

/// Decode the descriptor encoding of `radix_mir_clif::abi::encode_shape_check`.
fn decode_shape_check(arena: &Arena, bytes: &[u8]) -> MirShapeCheck {
    /// Read four little-endian bytes or trap on a short descriptor.
    fn u32_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> u32 {
        let Some(word) = bytes.get(*at..*at + 4) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 4;
        u32::from_le_bytes([word[0], word[1], word[2], word[3]])
    }
    /// Read eight little-endian bytes or trap on a short descriptor.
    fn u64_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> u64 {
        let Some(word) = bytes.get(*at..*at + 8) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 8;
        u64::from_le_bytes([
            word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7],
        ])
    }
    /// Read sixteen little-endian bytes or trap on a short descriptor.
    fn i128_at(arena: &Arena, bytes: &[u8], at: &mut usize) -> i128 {
        let Some(word) = bytes.get(*at..*at + 16) else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 16;
        i128::from_le_bytes([
            word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7], word[8],
            word[9], word[10], word[11], word[12], word[13], word[14], word[15],
        ])
    }
    /// Read one recursive extent expression.
    fn expr(arena: &Arena, bytes: &[u8], at: &mut usize) -> MirShapeExpr {
        let Some(opcode) = bytes.get(*at).copied() else {
            trap(arena, "device bridge shape descriptor");
        };
        *at += 1;
        match opcode {
            0 => MirShapeExpr::Literal(u64_at(arena, bytes, at)),
            1 => MirShapeExpr::ScalarArgument {
                argument: u32_at(arena, bytes, at),
            },
            2 => MirShapeExpr::TensorAxis {
                argument: u32_at(arena, bytes, at),
                axis: u32_at(arena, bytes, at),
            },
            3 => {
                let count = u32_at(arena, bytes, at) as usize;
                let factors = (0..count)
                    .map(|_| expr(arena, bytes, at))
                    .collect::<Vec<_>>();
                MirShapeExpr::Product(factors)
            }
            4 => MirShapeExpr::Affine {
                base: Box::new(expr(arena, bytes, at)),
                offset: i128_at(arena, bytes, at),
            },
            5 => MirShapeExpr::Divide {
                numerator: Box::new(expr(arena, bytes, at)),
                divisor: u64_at(arena, bytes, at),
            },
            _ => trap(arena, "device bridge shape descriptor"),
        }
    }
    let mut at = 0usize;
    let relations_count = u32_at(arena, bytes, &mut at);
    let bindings_count = u32_at(arena, bytes, &mut at);
    let mut relations = Vec::with_capacity(relations_count as usize);
    for _ in 0..relations_count {
        let left = expr(arena, bytes, &mut at);
        let right = expr(arena, bytes, &mut at);
        relations.push(MirShapeRelation { left, right });
    }
    let mut size_bindings = Vec::with_capacity(bindings_count as usize);
    for _ in 0..bindings_count {
        let parameter = u32_at(arena, bytes, &mut at);
        let witness = expr(arena, bytes, &mut at);
        size_bindings.push(MirShapeBinding { parameter, witness });
    }
    MirShapeCheck {
        relations,
        size_bindings,
    }
}
