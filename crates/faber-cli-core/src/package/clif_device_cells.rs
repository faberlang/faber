//! Bridge value marshalling for the CLIF-JIT host: run cells to runner values and back.

use super::*;

/// The dense backing kind for a wire code, or a trap for an unknown code.
pub(super) fn kind_from_code(arena: &Arena, code: i64) -> DenseKind {
    match code {
        device::TENSOR_KIND_F16 => DenseKind::F16,
        device::TENSOR_KIND_BF16 => DenseKind::BF16,
        x if x == device::DENSE_KIND_F32 => DenseKind::F32,
        x if x == device::DENSE_KIND_F64 => DenseKind::F64,
        x if x == device::DENSE_KIND_I32 => DenseKind::I32,
        x if x == device::DENSE_KIND_I64 => DenseKind::I64,
        device::TENSOR_KIND_I8 | device::TENSOR_KIND_I16 | device::TENSOR_KIND_U16 => {
            DenseKind::I64
        }
        x if x == device::DENSE_KIND_U8 => DenseKind::U8,
        x if x == device::DENSE_KIND_U32 => DenseKind::U32,
        x if x == device::DENSE_KIND_U64 => DenseKind::U64,
        x if x == device::DENSE_KIND_BOOL => DenseKind::Bool,
        _ => trap(arena, "device bridge tensor element kind"),
    }
}

/// Text, complex and optional cells use boxed/packed carriers rather than a scalar dense kind.
pub(super) fn tensor_kind_from_code(arena: &Arena, code: i64) -> Option<DenseKind> {
    if matches!(
        code,
        device::TENSOR_KIND_TEXT
            | device::TENSOR_KIND_OPT
            | device::TENSOR_KIND_CF32
            | device::TENSOR_KIND_CF64
    ) {
        None
    } else {
        Some(kind_from_code(arena, code))
    }
}

/// Read every cell of a runtime list as `(tag, bits)`.
// SAFETY: `list` is a live runtime list handle for the whole call.
pub(super) unsafe fn list_cells(arena: &Arena, list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: the caller holds the list live for the whole iteration.
    unsafe { list_cell_iter(arena, list).collect() }
}

/// Read cells without copying the list, notably while tracing aggregate tensor roots.
// SAFETY: `list` is a live runtime list handle for the whole iteration.
unsafe fn list_cell_iter(
    arena: &Arena,
    list: *mut List,
) -> impl DoubleEndedIterator<Item = (i32, i64)> + ExactSizeIterator + '_ {
    // SAFETY: the list entry points accept a live list handle; indexes are in range.
    let len = unsafe { faber_rt_clif::__faber_clif_v1_list_len(arena as *const Arena, list) };
    let len = usize::try_from(len).expect("runtime list length fits usize");
    (0..len).map(move |index| {
        // The length came from the runtime's i64 list ABI.
        let index = index as i64;
        // SAFETY: live list handle, in-range index.
        let tag =
            unsafe { faber_rt_clif::__faber_clif_v1_list_tag(arena as *const Arena, list, index) };
        // SAFETY: live list handle, in-range index.
        let bits =
            unsafe { faber_rt_clif::__faber_clif_v1_list_get(arena as *const Arena, list, index) };
        (tag, bits)
    })
}

/// Rebuild one runner struct value from a runtime record handle: every field cell is read by
/// its declaration position and re-typed with the spec's tag, mirroring how the generator
/// stored the record. The struct definition names the value; field names come from the run
/// route's interner, matching the dispatcher's layout lookup.
pub(super) fn genus_struct_value(
    arena: &Arena,
    state: &BridgeState,
    spec: &GenusCellSpec,
    record_bits: i64,
) -> Value {
    let record = record_bits as *mut faber_rt_clif::Record;
    let mut fields = handroll::FxHashMap::default();
    for (position, ((name, _), kind)) in spec.fields.iter().zip(spec.field_kinds.iter()).enumerate()
    {
        // SAFETY: the generator emitted a live record handle in this cell.
        let bits = unsafe {
            faber_rt_clif::__faber_clif_v1_record_get(
                arena as *const Arena,
                record,
                i64::try_from(position)
                    .unwrap_or_else(|_| trap(arena, "record field index is out of range")),
            )
        };
        let value = decode_genus_field(arena, state, kind, bits);
        fields.insert(*name, value);
    }
    Value::Struct(spec.def, Rc::new(RefCell::new(fields)))
}

fn decode_genus_field(
    arena: &Arena,
    state: &BridgeState,
    kind: &GenusFieldKind,
    bits: i64,
) -> Value {
    match kind {
        GenusFieldKind::Scalar { cell_tag } => cell_value(arena, state, *cell_tag, bits),
        GenusFieldKind::Vector { lane_tag, lanes } => {
            let cells = unsafe { list_cells(arena, bits as *mut List) };
            if cells.len() != *lanes {
                trap(arena, "record vector has the wrong lane count");
            }
            let items = cells
                .into_iter()
                .map(|(cell_tag, cell_bits)| {
                    if cell_tag != *lane_tag {
                        trap(arena, "record vector has an invalid lane type");
                    }
                    cell_value(arena, state, cell_tag, cell_bits)
                })
                .collect();
            Value::Vector(Rc::new(RefCell::new(items)))
        }
        GenusFieldKind::Array { lane_tag, len } => {
            let cells = unsafe { list_cells(arena, bits as *mut List) };
            if cells.len() != *len {
                trap(arena, "record list has the wrong length");
            }
            let items = cells
                .into_iter()
                .map(|(cell_tag, cell_bits)| {
                    if cell_tag != *lane_tag {
                        trap(arena, "record list has an invalid element type");
                    }
                    cell_value(arena, state, cell_tag, cell_bits)
                })
                .collect();
            Value::Array(Rc::new(RefCell::new(items)))
        }
        GenusFieldKind::Struct(ty) => {
            let Some(nested) = state.value_specs.genus_schemas.get(ty) else {
                trap(arena, "device bridge is missing nested record metadata");
            };
            genus_struct_value(arena, state, nested, bits)
        }
        GenusFieldKind::Optional { inner, .. } => {
            match unsafe { faber_rt_clif::optional_cell(bits as *const faber_rt_clif::Present) } {
                None => Value::Nil,
                Some((_, inner_bits)) => decode_genus_field(arena, state, inner, inner_bits),
            }
        }
    }
}

pub(super) fn encode_struct_from_spec(
    arena: &Arena,
    state: &mut BridgeState,
    spec: &GenusCellSpec,
    value: &Value,
) -> (i32, i64) {
    let Value::Struct(def, fields) = value else {
        trap(arena, "device bridge struct value");
    };
    if *def != spec.def {
        trap(arena, "device bridge struct definition");
    }
    let name = text_cell(spec.name.as_bytes()) as *const u8;
    let record =
        unsafe { faber_rt_clif::__faber_clif_v1_record_new(arena as *const Arena, name, 0) };
    for (position, (((field, _), field_name), kind)) in spec
        .fields
        .iter()
        .zip(spec.field_names.iter())
        .zip(spec.field_kinds.iter())
        .enumerate()
    {
        let Some(value) = fields.borrow().get(field).cloned() else {
            trap(arena, "device bridge is missing a record field");
        };
        let (tag, bits) = encode_genus_field(arena, state, kind, &value);
        let field_text = text_cell(field_name.as_bytes()) as *const u8;
        unsafe {
            faber_rt_clif::__faber_clif_v1_record_set(
                arena as *const Arena,
                record,
                i64::try_from(position)
                    .unwrap_or_else(|_| trap(arena, "device bridge record field index")),
                field_text,
                tag,
                bits,
            )
        };
    }
    (abi::TAG_STRUCT as i32, record as i64)
}

fn encode_genus_field(
    arena: &Arena,
    state: &mut BridgeState,
    kind: &GenusFieldKind,
    value: &Value,
) -> (i32, i64) {
    match kind {
        GenusFieldKind::Scalar { cell_tag } => {
            encode_scalar_with_tag(arena, state, *cell_tag, value)
        }
        GenusFieldKind::Vector { lane_tag, lanes } => {
            let Value::Vector(items) = value else {
                trap(arena, "device bridge expected a vector field");
            };
            let items = items.borrow();
            if items.len() != *lanes {
                trap(arena, "record vector has the wrong lane count");
            }
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
            for item in items.iter() {
                let (tag, bits) = encode_scalar_with_tag(arena, state, *lane_tag, item);
                if tag != *lane_tag {
                    trap(arena, "record vector has an invalid lane type");
                }
                unsafe { push_cell(arena, list, tag, bits) };
            }
            (abi::TAG_LIST as i32, list as i64)
        }
        GenusFieldKind::Array { lane_tag, len } => {
            let Value::Array(items) = value else {
                trap(arena, "device bridge expected a list field");
            };
            let items = items.borrow();
            if items.len() != *len {
                trap(arena, "record list has the wrong length");
            }
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
            for item in items.iter() {
                let (tag, bits) = encode_scalar_with_tag(arena, state, *lane_tag, item);
                if tag != *lane_tag {
                    trap(arena, "record list has an invalid element type");
                }
                unsafe { push_cell(arena, list, tag, bits) };
            }
            (abi::TAG_LIST as i32, list as i64)
        }
        GenusFieldKind::Struct(ty) => {
            let Some(spec) = state.value_specs.genus_schemas.get(ty).cloned() else {
                trap(arena, "device bridge nested struct metadata");
            };
            encode_struct_from_spec(arena, state, &spec, value)
        }
        GenusFieldKind::Optional { inner, .. } => match value {
            Value::Nil => (abi::TAG_OPT as i32, 0),
            other => {
                let (inner_tag, inner_bits) = encode_genus_field(arena, state, inner, other);
                let present = faber_rt_clif::__faber_clif_v1_opt_some(
                    arena as *const Arena,
                    inner_tag,
                    inner_bits,
                );
                (abi::TAG_OPT as i32, present as i64)
            }
        },
    }
}

fn encode_scalar_with_tag(
    arena: &Arena,
    state: &mut BridgeState,
    expected_tag: i32,
    value: &Value,
) -> (i32, i64) {
    if expected_tag == abi::TAG_U64 as i32
        && let Value::UInt(bits) = value
    {
        return (expected_tag, i64::from_ne_bytes(bits.to_ne_bytes()));
    }
    let (mut tag, bits) = value_cell(arena, state, value);
    if expected_tag == abi::TAG_FLOAT32 as i32 && tag == abi::TAG_FLOAT as i32 {
        tag = abi::TAG_FLOAT32 as i32;
    }
    if tag == abi::TAG_TENSOR as i32 && !state.tensors.pin(bits) {
        trap(arena, "device bridge tensor handle");
    }
    (tag, bits)
}

fn record_tensor_struct_value(
    arena: &Arena,
    state: &BridgeState,
    spec: &RecordCellSpec,
    record_bits: i64,
) -> Value {
    let record = record_bits as *mut faber_rt_clif::Record;
    let mut fields = handroll::FxHashMap::default();
    for (position, (name, _, cell)) in spec.fields.iter().enumerate() {
        let bits = unsafe {
            faber_rt_clif::__faber_clif_v1_record_get(
                arena as *const Arena,
                record,
                i64::try_from(position)
                    .unwrap_or_else(|_| trap(arena, "device bridge record field index")),
            )
        };
        let value = match cell {
            FieldCell::Scalar(tag) => cell_value(arena, state, *tag, bits),
            FieldCell::Array { lane_tag, len } => {
                let list = bits as *mut List;
                let values = unsafe { list_cells(arena, list) };
                if values.len() != *len {
                    trap(arena, "device bridge record array length");
                }
                let values = values
                    .into_iter()
                    .map(|(tag, bits)| {
                        if tag != *lane_tag {
                            trap(arena, "device bridge record array lane tag");
                        }
                        cell_value(arena, state, tag, bits)
                    })
                    .collect();
                Value::Array(Rc::new(RefCell::new(values)))
            }
        };
        fields.insert(*name, value);
    }
    Value::Struct(spec.def, Rc::new(RefCell::new(fields)))
}

/// Read one runtime text cell (inline `[length][bytes]` or `TextView`) as an owned string.
pub(super) fn read_text_cell(bits: i64) -> String {
    // SAFETY: `bits` encodes a live text handle from the emitter or runtime.
    unsafe { faber_rt_clif::text_string(bits as *const u8) }
}

/// Decode integer and raw-bits payloads without conflating unsigned patterns with signed integers.
pub(super) fn integer_cell_value(tag: i32, bits: i64) -> Option<Value> {
    let tag_i64 = i64::from(tag);
    if tag_i64 == abi::TAG_INT {
        Some(Value::Int(bits))
    } else if tag_i64 == abi::TAG_U64
        || (abi::TAG_BITS..=(abi::TAG_BITS + 3)).contains(&tag_i64)
        || (abi::TAG_BITS_WIDTH_BASE + 1..=abi::TAG_BITS_WIDTH_BASE + 63).contains(&tag_i64)
    {
        Some(Value::UInt(u64::from_ne_bytes(bits.to_ne_bytes())))
    } else {
        None
    }
}

/// Normalize a raw-bits cell value (`b8`/`b16`/`b32`) to the signed integer carrier
/// that `DenseKind::I64`/`U8`/`U32` typed storage expects, keeping `tensor<b16, ...>`
/// and sibling narrow-bits tensors on typed dense backing rather than falling back to
/// boxed `Value::UInt` cells.
fn dense_storage_value(kind: Option<DenseKind>, value: Value) -> Value {
    match (kind, value) {
        (Some(DenseKind::I64 | DenseKind::U8 | DenseKind::U32), Value::UInt(bits)) => {
            i64::try_from(bits).map_or(Value::UInt(bits), Value::Int)
        }
        (_, value) => value,
    }
}

/// Decode one tagged cell into a runner value; a tensor cell needs the registry.
pub(super) fn cell_value(arena: &Arena, state: &BridgeState, tag: i32, bits: i64) -> Value {
    if let Some(value) = integer_cell_value(tag, bits) {
        return value;
    }
    match tag {
        t if t == abi::TAG_FLOAT as i32 || t == abi::TAG_FLOAT32 as i32 => {
            Value::Float(f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))
        }
        t if t == abi::TAG_BOOL as i32 => Value::Bool(bits != 0),
        t if t == abi::TAG_TEXT as i32 => {
            Value::Str(radix_mir_values::value::Text::new(read_text_cell(bits)))
        }
        t if t == abi::TAG_TENSOR as i32 => Value::Tensor(lookup_tensor(arena, state, bits)),
        // A complex cell is the runtime's arena pair; both components read back as binary64.
        t if t == abi::TAG_COMPLEX as i32 => {
            // SAFETY: a `TAG_COMPLEX` payload is a live arena pair from the runtime.
            let handle = bits as *const u8;
            Value::Complex(
                faber_rt_clif::__faber_clif_v1_complex_re(arena as *const Arena, handle),
                faber_rt_clif::__faber_clif_v1_complex_im(arena as *const Arena, handle),
            )
        }
        t if t == abi::TAG_UNIT as i32 => Value::Unit,
        // An optional cell is the none optional (null bits) or a present box around
        // its inner carrier cell, the same decode the runtime's own display walks.
        t if t == abi::TAG_OPT as i32 => {
            // SAFETY: a `TAG_OPT` payload is null or a live present box from the runtime.
            match unsafe { faber_rt_clif::optional_cell(bits as *const faber_rt_clif::Present) } {
                None => Value::Nil,
                Some((tag, bits)) => cell_value(arena, state, tag, bits),
            }
        }
        // A register vector is a list of lane cells, each its own carrier.
        t if t == abi::TAG_LIST as i32 => {
            // SAFETY: the stored vector's lane list is live for the call.
            let lanes = unsafe { list_cells(arena, bits as *mut List) }
                .into_iter()
                .map(|(lane_tag, lane_bits)| cell_value(arena, state, lane_tag, lane_bits))
                .collect();
            Value::Vector(Rc::new(RefCell::new(lanes)))
        }
        _ => trap(arena, "device bridge cell tag"),
    }
}

/// Decode one operand cell of a shape descriptor's argument list.
///
/// The list carries every operand of the call in order, because a descriptor names its arguments
/// by position. A shape expression reads only numbers and tensors; an operand of another kind (a
/// record the function also takes, say) is never named by an encodable descriptor, so it
/// crosses as nil and keeps its position.
pub(super) fn shape_argument_value(
    arena: &Arena,
    state: &BridgeState,
    tag: i32,
    bits: i64,
) -> Result<Value, &'static str> {
    if i64::from(tag) == abi::TAG_WIDE_INT {
        // SAFETY: a wide list cell owns an initialized wide value for the call.
        let extent =
            unsafe { faber_rt_clif::wide_integer_extent(bits as *const u8) }.map_err(|error| {
                match error {
                    faber_rt_clif::WideExtentError::Negative => {
                        radix_runtime_contract::trap::text::TENSOR_SHAPE_SCALAR_NEGATIVE
                    }
                    faber_rt_clif::WideExtentError::Overflow => {
                        radix_runtime_contract::trap::text::TENSOR_SHAPE_EXPRESSION_OUT_OF_RANGE
                    }
                    faber_rt_clif::WideExtentError::NotInteger => {
                        radix_runtime_contract::trap::text::TENSOR_SHAPE_SCALAR_NOT_INTEGER
                    }
                }
            })?;
        return Ok(Value::UInt(extent));
    }
    let readable = [
        abi::TAG_INT,
        abi::TAG_U64,
        abi::TAG_FLOAT,
        abi::TAG_FLOAT32,
        abi::TAG_BOOL,
        abi::TAG_TENSOR,
        abi::TAG_OPT,
    ]
    .iter()
    .any(|known| *known == i64::from(tag));
    if readable {
        Ok(cell_value(arena, state, tag, bits))
    } else {
        Ok(Value::Nil)
    }
}

/// The registry tensor for a handle, or a trap for a dead handle.
pub(super) fn lookup_tensor(arena: &Arena, state: &BridgeState, handle: i64) -> Tensor {
    state
        .tensors
        .get(handle)
        .unwrap_or_else(|| trap(arena, "device bridge tensor handle"))
}

/// The handle for a tensor, registering it the first time it crosses the bridge.
pub(super) fn tensor_handle(state: &mut BridgeState, tensor: &Tensor) -> i64 {
    state.tensors.handle(tensor)
}

/// Free the tensors nothing names, when enough were registered since the last time to pay for it.
///
/// Called before a registration that follows generated code's own publication of its roots, with
/// the handles of the call in progress as extra roots: a tensor that is only an argument of that
/// call is named nowhere else.
pub(super) fn collect_if_due(arena: &Arena, state: &mut BridgeState, extra_roots: &[i64]) {
    if state.tensors.collection_due() {
        let mut aggregate_roots = Vec::new();
        let mut seen = handroll::FxHashSet::default();
        let mut words = state.roots.words();
        // Scalar-only frames keep the original streaming path: neither buffer allocates until
        // an aggregate is encountered. Share the visited set across slots and caller frames so
        // aliases of a tuple are traced just once per collection.
        let published = std::iter::from_fn(|| {
            loop {
                if let Some(root) = aggregate_roots.pop() {
                    return Some(root);
                }
                let word = words.next()?;
                if word >= 0 {
                    return Some(word);
                }
                let list = (word & !abi::device::AGGREGATE_ROOT_TAG) as *mut List;
                aggregate_tensor_roots(arena, list, &mut seen, &mut aggregate_roots);
            }
        });
        state
            .tensors
            .collect(published.chain(extra_roots.iter().copied()));
    }
}

/// Follow tensor cells in a published tuple list and any nested list aggregates.
///
/// Tuple lists live in the run arena, so the generated frame's marked list pointer keeps their
/// tensor handles reachable without pinning them for the entire run. The visited set also makes
/// this safe for cyclic list values.
fn aggregate_tensor_roots(
    arena: &Arena,
    aggregate: *mut List,
    seen: &mut handroll::FxHashSet<usize>,
    roots: &mut Vec<i64>,
) {
    let tensor_tag = i32::try_from(abi::TAG_TENSOR).unwrap_or_default();
    let list_tag = i32::try_from(abi::TAG_LIST).unwrap_or_default();
    let mut pending = Vec::new();
    let mut list = aggregate;
    loop {
        if !list.is_null() && seen.insert(list as usize) {
            // SAFETY: published tuple pointers and their nested list cells live in the run arena.
            for (tag, bits) in unsafe { list_cell_iter(arena, list) } {
                if tag == tensor_tag {
                    roots.push(bits);
                } else if tag == list_tag && bits != 0 {
                    pending.push(bits as *mut List);
                }
            }
        }
        let Some(next) = pending.pop() else {
            break;
        };
        list = next;
    }
}

fn tensor_read_bits(
    arena: &Arena,
    state: &mut BridgeState,
    value: &Value,
    optional_elements: bool,
) -> i64 {
    if optional_elements {
        if matches!(value, Value::Nil) {
            return 0;
        }
        let (tag, bits) = tensor_value_cell(arena, state, value);
        return faber_rt_clif::__faber_clif_v1_opt_some(arena as *const Arena, tag, bits) as i64;
    }
    tensor_value_cell(arena, state, value).1
}

/// Encode a tensor cell. Complex tensor reads are admitted only for binary64: runner
/// complex values carry no component width, which the runtime needs for narrow display.
fn tensor_value_cell(arena: &Arena, state: &mut BridgeState, value: &Value) -> (i32, i64) {
    if let Value::Complex(re, im) = value {
        const F64_PACKED_FORMAT: i32 = (1 << 16) | (11 << 8) | 52;
        let pair = faber_rt_clif::__faber_clif_v1_complex_new(
            arena as *const Arena,
            *re,
            *im,
            F64_PACKED_FORMAT,
        );
        (abi::TAG_COMPLEX as i32, pair as i64)
    } else {
        value_cell(arena, state, value)
    }
}

/// Encode a runner value as one tagged cell; unsupported carriers trap, since
/// the lowering only marshals the cells the bridge defines.
pub(super) fn value_cell(arena: &Arena, state: &mut BridgeState, value: &Value) -> (i32, i64) {
    match value {
        Value::Nil => (abi::TAG_OPT as i32, 0),
        Value::Int(bits) => (abi::TAG_INT as i32, *bits),
        Value::UInt(bits) => (abi::TAG_INT as i32, i64::from_ne_bytes(bits.to_ne_bytes())),
        Value::Float(bits) => (
            abi::TAG_FLOAT as i32,
            i64::from_ne_bytes(bits.to_bits().to_ne_bytes()),
        ),
        Value::Bool(set) => (abi::TAG_BOOL as i32, i64::from(*set)),
        Value::Str(text) => (
            abi::TAG_TEXT as i32,
            faber_rt_clif::text_from_utf8(arena, text.as_str().as_bytes()) as i64,
        ),
        Value::Tensor(tensor) => {
            let handle = tensor_handle(state, tensor);
            (abi::TAG_TENSOR as i32, handle)
        }
        Value::Struct(def, fields) => {
            if let Some(spec) = state.value_specs.record_cells.get(def).cloned() {
                let name = text_cell(spec.name.as_bytes()) as *const u8;
                let record = unsafe {
                    faber_rt_clif::__faber_clif_v1_record_new(arena as *const Arena, name, 0)
                };
                for (position, (field, field_name, cell)) in spec.fields.iter().enumerate() {
                    let Some(value) = fields.borrow().get(field).cloned() else {
                        trap(arena, "device bridge record field");
                    };
                    let (tag, bits) = match cell {
                        FieldCell::Scalar(expected_tag) => {
                            encode_scalar_with_tag(arena, state, *expected_tag, &value)
                        }
                        FieldCell::Array { lane_tag, len } => {
                            let Value::Array(items) = value else {
                                trap(arena, "device bridge record array field");
                            };
                            let items = items.borrow();
                            if items.len() != *len {
                                trap(arena, "device bridge record array length");
                            }
                            let list =
                                faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
                            for item in items.iter() {
                                let (tag, bits) =
                                    encode_scalar_with_tag(arena, state, *lane_tag, item);
                                if tag != *lane_tag {
                                    trap(arena, "device bridge record array lane tag");
                                }
                                unsafe { push_cell(arena, list, tag, bits) };
                            }
                            (abi::TAG_LIST as i32, list as i64)
                        }
                    };
                    let field_text = text_cell(field_name.as_bytes()) as *const u8;
                    unsafe {
                        faber_rt_clif::__faber_clif_v1_record_set(
                            arena as *const Arena,
                            record,
                            i64::try_from(position).unwrap_or_else(|_| {
                                trap(arena, "device bridge record field index")
                            }),
                            field_text,
                            tag,
                            bits,
                        )
                    };
                }
                (abi::TAG_STRUCT as i32, record as i64)
            } else if let Some(spec) = state.value_specs.genus_defs.get(def).cloned() {
                encode_struct_from_spec(arena, state, &spec, value)
            } else {
                trap(arena, "device bridge record cell layout");
            }
        }
        // A tuple result (a backward companion's gradients) crosses as a runtime list of
        // cells, the representation generated code gives a tuple. Its tensors are not pinned:
        // tuple slots publish their list pointers as aggregate roots, and collection traces those
        // cells until the slot is overwritten. This keeps successive training-step gradients
        // collectible without freeing handles still reachable through a live tuple.
        Value::Tuple(parts) => {
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
            for part in parts {
                let (tag, bits) = value_cell(arena, state, part);
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, bits) };
            }
            (abi::TAG_LIST as i32, list as i64)
        }
        // A vector cell crosses as a fresh list of its lane cells, the representation
        // generated code gives a register vector, so a host read never aliases the stored cell.
        Value::Vector(lanes) => {
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
            for lane in lanes.borrow().iter() {
                let (tag, bits) = value_cell(arena, state, lane);
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, bits) };
            }
            (abi::TAG_LIST as i32, list as i64)
        }
        _ => trap(arena, "device bridge result carrier"),
    }
}

/// Read a runtime list of index cells as extents, mirroring the interpreter's
/// `shape_arg`: every cell is a nonnegative integer, or the named failure ends the run.
pub(super) fn shape_from_list(
    arena: &Arena,
    list: *mut List,
    negative_message: &'static str,
) -> Vec<i64> {
    // SAFETY: caller holds the list live for the call.
    unsafe { list_cells(arena, list) }
        .into_iter()
        .map(|(tag, bits)| {
            if tag == abi::TAG_INT as i32 && bits >= 0 {
                bits
            } else {
                trap(arena, negative_message);
            }
        })
        .collect()
}

/// Push one tagged cell onto a runtime list through the runtime's own entry points.
// SAFETY: `list` is a live runtime list handle.
pub(super) unsafe fn push_cell(arena: &Arena, list: *mut List, tag: i32, bits: i64) {
    // SAFETY: live list handle; the runtime owns cell storage.
    unsafe { faber_rt_clif::__faber_clif_v1_list_push(arena as *const Arena, list, tag, bits) };
}

/// One text cell payload: an eight-aligned `[length][bytes]` leak the runtime
/// may read for the rest of the process. Interpreted argv strings live just as
/// long, so the leak matches the oracle's behavior.
pub(super) fn text_cell(bytes: &[u8]) -> i64 {
    debug_assert_eq!(abi::TEXT_HEADER, 8);
    let mut words = vec![0u64; 1 + bytes.len().div_ceil(8)];
    words[0] = bytes.len() as u64;
    for (index, byte) in bytes.iter().enumerate() {
        words[1 + index / 8] |= u64::from(*byte) << (8 * (index % 8));
    }
    Box::into_raw(words.into_boxed_slice()).cast::<u8>() as i64
}

/// Create one tensor from a fill cell, a shape list and an element kind code.
///
/// # Safety
///
/// `shape` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_create(
    arena: *const Arena,
    fill_tag: i32,
    fill_bits: i64,
    shape: *mut List,
    kind: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    // A packed element-kind code carries its width and signedness; it never names a sparse
    // storage, so the dispatch splits here before the dense-kind decode.
    let packed = device::packed_kind_of(kind);
    let packed_float = device::packed_float_kind_of(kind);
    let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let fill = cell_value(arena, state, fill_tag, fill_bits);
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_CREA_INVALID_SHAPE));
        if let Some((s, e, m)) = packed_float
            && let Some(format) = radix_types::FloatFormat::new(s != 0, e, m)
        {
            let dims = shape
                .iter()
                .map(|dim| {
                    u64::try_from(*dim).unwrap_or_else(|_| trap(arena, ERR_CREA_INVALID_SHAPE))
                })
                .collect::<Vec<u64>>();
            let storage = radix_mir_values::dense::DenseStorage::packed_float_from_values(
                format,
                &dims,
                vec![fill; count],
            )
            .unwrap_or_else(|| trap(arena, "packed float tensor element type mismatch"));
            let tensor = TensorValue::try_contiguous_typed(storage, shape)
                .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
            return tensor_handle(state, &Rc::new(RefCell::new(tensor)));
        }
        if let Some((bits, signed)) = packed {
            // Packed element: the runner's packed word backing, built exactly as the
            // interpreter's construction packs the fill — `packed_from_values` range-checks
            // every store against the K-bit width and proves the element count against the
            // shape, so an out-of-range fill fails with the interpreter's own message.
            let dims = shape
                .iter()
                .map(|dim| {
                    u64::try_from(*dim).unwrap_or_else(|_| trap(arena, ERR_CREA_INVALID_SHAPE))
                })
                .collect::<Vec<u64>>();
            let marker = format!("{}{bits}", if signed { 'i' } else { 'u' });
            let storage = radix_mir_values::dense::DenseStorage::packed_from_values(
                bits,
                signed,
                &dims,
                vec![fill; count],
            )
            .unwrap_or_else(|| {
                trap(
                    arena,
                    &format!("packed tensor element out of range for `{marker}`"),
                )
            });
            let tensor = TensorValue::try_contiguous_typed(storage, shape)
                .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
            return tensor_handle(state, &Rc::new(RefCell::new(tensor)));
        }
        let optional_elements = kind == device::TENSOR_KIND_OPT;
        let kind = tensor_kind_from_code(arena, kind);
        let fill = dense_storage_value(kind, fill);
        match tensor_value_filled(fill, kind, count, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => {
                if optional_elements {
                    tensor.borrow_mut().optional_elements = true;
                }
                tensor_handle(state, &tensor)
            }
            Ok(_) => trap(arena, "tensor create result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Decode a byte list into a dense tensor, the bridge's `list<b8> ↦ tensor via le|be`.
///
/// The decoder is the interpreter's own ([`decode_dense_tensor`]), so both routes read the same
/// bytes the same way. A byte count that is not the shape's element count times the element
/// width returns the zero handle, which generated code routes as the conversion's recoverable
/// failure; a shape cell that is not a nonnegative integer, or a list cell that is not a byte,
/// ends the run.
///
/// # Safety
///
/// `bytes` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_from_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let small_kind = kind;
    let kind = kind_from_code(arena, kind);
    let shape = extents_from_list(arena, shape);
    // SAFETY: caller holds the byte list live for the call.
    let image = unsafe { faber_rt_clif::list_bytes(bytes) }.unwrap_or_else(|| {
        trap(
            arena,
            radix_runtime_contract::trap::text::BYTES_ELEMENT_NOT_A_BYTE,
        )
    });
    super::packed_bytes::decode_dense_image(
        arena,
        std::borrow::Cow::Owned(image),
        shape,
        small_kind,
        kind,
        flags,
    )
}

/// Decode a view through the device bridge so the resulting handle belongs to the device registry.
///
/// # Safety
/// `view` and `shape` are live, and `size` is the view's static length.
pub(super) unsafe extern "C" fn byte_view_tensor(
    arena: *const Arena,
    view: *const faber_rt_clif::ByteView,
    size: i64,
    shape: *mut List,
    kind: i64,
    flags: i32,
) -> i64 {
    if size < 0 {
        return 0;
    }
    // SAFETY: the view and its declared window are live for this call.
    let bytes = unsafe { faber_rt_clif::__faber_clif_v1_byte_view_bytes(arena, view, size) };
    // SAFETY: the fresh list and caller's shape are live in the same arena.
    unsafe { tensor_from_bytes(arena, bytes, shape, kind, flags) }
}

/// Decode fixed-layout little-endian record rows. Invalid byte counts return the zero handle so
/// generated conversion code can take its normal recovery path.
///
/// # Safety
/// `bytes` and `shape` are live runtime list handles.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_from_record_bytes(
    arena: *const Arena,
    bytes: *mut List,
    shape: *mut List,
    element_type: i64,
) -> i64 {
    let arena = unsafe { &*arena };
    let shape = extents_from_list(arena, shape);
    let image: Vec<u8> = unsafe { list_cells(arena, bytes) }
        .into_iter()
        .map(|(_, bits)| {
            u8::try_from(bits).unwrap_or_else(|_| trap(arena, "list<b8> element is not a byte"))
        })
        .collect();
    super::packed_bytes::decode_record_image(
        arena,
        std::borrow::Cow::Owned(image),
        shape,
        element_type,
    )
}

/// Build row-backed record storage from a flat list of struct cells.
///
/// # Safety
/// `flat` and `shape` are live runtime list handles.
pub(super) unsafe extern "C" fn tensor_from_flat_record(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    element_type: i64,
) -> i64 {
    let arena = unsafe { &*arena };
    let shape = extents_from_list(arena, shape);
    let cells = unsafe { list_cells(arena, flat) };
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let element_type = u32::try_from(element_type)
            .unwrap_or_else(|_| trap(arena, "device bridge record tensor layout"));
        let layout = state
            .value_specs
            .record_layouts
            .get(&radix_types::TypeId(element_type))
            .cloned()
            .unwrap_or_else(|| trap(arena, "device bridge record tensor layout"));
        let spec = state
            .value_specs
            .record_cells
            .get(&layout.def())
            .cloned()
            .unwrap_or_else(|| trap(arena, "device bridge record cell layout"));
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        if cells.len() != count {
            state.flat_failure = Some((count, cells.len()));
            return 0;
        }
        count
            .checked_mul(layout.size())
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        let mut storage = DenseStorage::zeros_record(layout, count);
        for (index, (tag, bits)) in cells.into_iter().enumerate() {
            if tag != abi::TAG_STRUCT as i32 {
                trap(arena, "device bridge record cell tag");
            }
            let value = record_tensor_struct_value(arena, state, &spec, bits);
            if !storage.set(index, &value) {
                trap(arena, "device bridge record cell value");
            }
        }
        let tensor = TensorValue::try_contiguous_typed(storage, shape)
            .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    })
}

/// Read a shape list as extents: every cell a nonnegative integer, or the run ends.
pub(super) fn extents_from_list(arena: &Arena, shape: *mut List) -> Vec<i64> {
    // SAFETY: caller holds the shape list live for the call.
    unsafe { list_cells(arena, shape) }
        .into_iter()
        .map(|(tag, bits)| match (tag == abi::TAG_INT as i32, bits) {
            (true, dim) if dim >= 0 => dim,
            (true, dim) => trap(arena, &format!("size lift must be non-negative: {dim}")),
            (false, _) => trap(arena, "tensor shape element is not integer"),
        })
        .collect()
}

/// Build a tensor from a flat list of cells, the bridge's `TensorFromFlat`.
///
/// The exact form needs the list to fill the shape: a count mismatch records the counts and
/// returns the zero handle, which generated code routes as the conversion's recoverable failure
/// worded by [`tensor_flat_failure`]. The padded form fills a shorter list out with the given
/// cell and ends the run on a longer one, as the interpreter does.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
pub(super) unsafe extern "C" fn tensor_from_flat(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    kind: i64,
    fill_tag: i32,
    fill_bits: i64,
    flags: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let optional_elements = kind == device::TENSOR_KIND_OPT;
    let packed = device::packed_kind_of(kind);
    let packed_float = device::packed_float_kind_of(kind);
    let kind = if packed.is_some() || packed_float.is_some() {
        None
    } else {
        tensor_kind_from_code(arena, kind)
    };
    let shape = extents_from_list(arena, shape);
    // SAFETY: caller holds the flat list live for the call.
    let cells = unsafe { list_cells(arena, flat) };
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        let mut data: Vec<Value> = cells
            .iter()
            .map(|&(tag, bits)| dense_storage_value(kind, flat_cell_value(arena, state, tag, bits)))
            .collect();
        if flags & 1 != 0 {
            if data.len() > count {
                trap(
                    arena,
                    radix_mir::list_tensor_conversion::LIST_TO_TENSOR_STRUCTA_COUNT_MSG,
                );
            }
            let fill =
                dense_storage_value(kind, flat_cell_value(arena, state, fill_tag, fill_bits));
            data.resize(count, fill);
        } else if data.len() != count {
            state.flat_failure = Some((count, data.len()));
            return 0;
        }
        if let Some((s, e, m)) = packed_float
            && let Some(format) = radix_types::FloatFormat::new(s != 0, e, m)
        {
            let dims = shape
                .iter()
                .map(|dim| {
                    u64::try_from(*dim).unwrap_or_else(|_| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW))
                })
                .collect::<Vec<u64>>();
            let storage = radix_mir_values::dense::DenseStorage::packed_float_from_values(
                format, &dims, data,
            )
            .unwrap_or_else(|| trap(arena, "packed float tensor element type mismatch"));
            let tensor = TensorValue::try_contiguous_typed(storage, shape)
                .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
            return tensor_handle(state, &Rc::new(RefCell::new(tensor)));
        }
        if let Some((bits, signed)) = packed {
            let dims = shape
                .iter()
                .map(|dim| {
                    u64::try_from(*dim).unwrap_or_else(|_| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW))
                })
                .collect::<Vec<u64>>();
            let marker = format!("{}{bits}", if signed { 'i' } else { 'u' });
            let storage = radix_mir_values::dense::DenseStorage::packed_from_values(
                bits, signed, &dims, data,
            )
            .unwrap_or_else(|| {
                trap(
                    arena,
                    &format!("packed tensor element out of range for `{marker}`"),
                )
            });
            let tensor = TensorValue::try_contiguous_typed(storage, shape)
                .unwrap_or_else(|| trap(arena, "tensor shape has unrepresentable strides"));
            return tensor_handle(state, &Rc::new(RefCell::new(tensor)));
        }
        match tensor_value_kind(data, kind, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => {
                if optional_elements {
                    tensor.borrow_mut().optional_elements = true;
                }
                tensor_handle(state, &tensor)
            }
            Ok(_) => trap(arena, "tensor from flat result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Decode one cell of a flat list that fills a tensor. A decimal handle is a `d64` list
/// element; the tensor stores its raw `i64` mantissa, so the handle takes the `d64` store
/// policy (half-even at scale 8, trapped outside the carrier) and crosses as that carrier.
fn flat_cell_value(arena: &Arena, state: &BridgeState, tag: i32, bits: i64) -> Value {
    if i64::from(tag) != abi::TAG_DEC {
        return cell_value(arena, state, tag, bits);
    }
    const SUFFIX: &[u8] = b" does not fit in `d64` (tensor from flat)";
    // SAFETY: a `TAG_DEC` payload is a live decimal handle from the runtime; the suffix is
    // static readable text of the given length.
    let raw = unsafe {
        faber_rt_clif::__faber_clif_v1_dec_cell(
            arena as *const Arena,
            bits as *const u8,
            SUFFIX.as_ptr(),
            SUFFIX.len() as i64,
        )
    };
    Value::Int(raw)
}

/// Create a vector-element tensor by repeating one fill vector, the bridge's vector-lane
/// `TensorCreate`.
///
/// The fill list carries one tagged scalar cell per lane; every logical cell becomes an
/// independent `Value::Vector` of those lanes, so the storage is the interpreter's boxed
/// construction and kernel binding encodes lanes on upload. The lane count must match the fill
/// list length.
///
/// # Safety
///
/// `fill` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_create_lanes(
    arena: *const Arena,
    fill: *mut List,
    shape: *mut List,
    lane_kind: i64,
    lanes: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let _lane_kind = kind_from_code(arena, lane_kind);
    let lanes = usize::try_from(lanes).unwrap_or_else(|_| trap(arena, "tensor lanes underflow"));
    let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
    // SAFETY: caller holds the fill list live for the call.
    let lane_cells = unsafe { list_cells(arena, fill) };
    if lane_cells.len() != lanes {
        trap(arena, "tensor create lane count");
    }
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let fill = Value::Vector(std::rc::Rc::new(std::cell::RefCell::new(
            lane_cells
                .iter()
                .map(|&(tag, bits)| cell_value(arena, state, tag, bits))
                .collect::<Vec<Value>>(),
        )));
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        match tensor_value_kind(fill.repeated_stores(count), None, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor create result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// Build a vector-element tensor from a flat list of lane lists, the bridge's vector-lane
/// `TensorFromFlat`.
///
/// Each cell of `flat` is a `TAG_LIST` handle of exactly `lanes` scalar cells and becomes one
/// `Value::Vector` element. A count mismatch against the shape records the counts and returns
/// the zero handle for `tensor_flat_failure`, exactly as the scalar symbol does.
///
/// # Safety
///
/// `flat` and `shape` are live runtime list handles for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_from_flat_lanes(
    arena: *const Arena,
    flat: *mut List,
    shape: *mut List,
    lane_kind: i64,
    lanes: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let _lane_kind = kind_from_code(arena, lane_kind);
    let lanes = usize::try_from(lanes).unwrap_or_else(|_| trap(arena, "tensor lanes underflow"));
    let shape = shape_from_list(arena, shape, ERR_CREA_INVALID_SHAPE);
    // SAFETY: caller holds the flat list live for the call.
    let cells = unsafe { list_cells(arena, flat) };
    with_bridge(arena, move |state| {
        collect_if_due(arena, state, &[]);
        let count = tensor_shape_element_count(&shape)
            .unwrap_or_else(|| trap(arena, ERR_ELEMENT_COUNT_OVERFLOW));
        if cells.len() != count {
            state.flat_failure = Some((count, cells.len()));
            return 0;
        }
        let mut data = Vec::with_capacity(cells.len());
        for (index, &(tag, bits)) in cells.iter().enumerate() {
            if tag != abi::TAG_LIST as i32 {
                trap(arena, "tensor from flat lane cell");
            }
            // SAFETY: the generator emitted a live lane-list handle in this cell.
            let lane_cells = unsafe { list_cells(arena, bits as *mut List) };
            if lane_cells.len() != lanes {
                trap(
                    arena,
                    &format!("tensor from flat lane count at element {index}"),
                );
            }
            data.push(Value::Vector(std::rc::Rc::new(std::cell::RefCell::new(
                lane_cells
                    .iter()
                    .map(|&(tag, bits)| cell_value(arena, state, tag, bits))
                    .collect::<Vec<Value>>(),
            ))));
        }
        match tensor_value_kind(data, None, shape, Span::default()) {
            Ok(Value::Tensor(tensor)) => tensor_handle(state, &tensor),
            Ok(_) => trap(arena, "tensor from flat result carrier"),
            Err(error) => trap(arena, &error.message),
        }
    })
}

/// A tensor's element count: the product of its extents, one for rank zero.
pub(super) unsafe extern "C" fn tensor_length(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        borrow
            .shape
            .iter()
            .try_fold(1_usize, |count, extent| {
                usize::try_from(*extent)
                    .ok()
                    .and_then(|extent| count.checked_mul(extent))
            })
            .and_then(|count| i64::try_from(count).ok())
            .unwrap_or_else(|| trap(arena, "tensor element count overflows"))
    })
}

/// The interpreter's wording of the latest flat-list count mismatch.
pub(super) unsafe extern "C" fn tensor_flat_failure(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let (expected, actual) = state.flat_failure.unwrap_or_default();
        text_cell(
            format!("tensor conversion expected {expected} elements, got {actual}").as_bytes(),
        )
    })
}

/// Copy a tensor's logical cells into a fresh list tagged for its element type. A `TAG_LIST`
/// tag selects vector elements: each boxed vector becomes one lane-list cell, with every lane
/// tagged by its own runtime carrier.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
pub(super) unsafe extern "C" fn tensor_flatten(
    arena: *const Arena,
    handle: i64,
    tag: i32,
) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    // Custom edge callbacks may reenter the bridge; keep neither the registry nor the
    // tensor borrowed while resolving the logical cells.
    let values = match snapshot.logical_values_checked() {
        Ok(Some(values)) => values,
        Ok(None) => with_bridge(arena, |state| match snapshot.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, "tensor logical layout is invalid"),
        }),
        Err(error) => with_bridge(arena, |state| {
            let error = radix_mir_values::tensor_edge::custom_edge_error(error, Span::default());
            fail_run(arena, state, &error)
        }),
    };
    with_bridge(arena, |state| {
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for value in &values {
            if let Value::Vector(lanes) = value {
                if tag != abi::TAG_LIST as i32 {
                    trap(arena, "tensor flatten vector cell tag");
                }
                let lane_list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
                for lane in lanes.borrow().iter() {
                    let (lane_tag, bits) = value_cell(arena, state, lane);
                    // SAFETY: fresh live lane-list handle.
                    unsafe { push_cell(arena, lane_list, lane_tag, bits) };
                }
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, lane_list as i64) };
                continue;
            }
            // A decimal tensor cell is its raw carrier; a `list<d64>` holds decimal handles.
            if i64::from(tag) == abi::TAG_DEC
                && let Value::Int(raw) = value
            {
                let handle = faber_rt_clif::__faber_clif_v1_dec_stored(arena as *const Arena, *raw);
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, list, tag, handle as i64) };
                continue;
            }
            let bits = tensor_read_bits(arena, state, value, snapshot.optional_elements);
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, list, tag, bits) };
        }
        list
    })
}

fn resolve_tensor_logical_values(arena: &Arena, snapshot: &TensorValue) -> Vec<Value> {
    // Custom edge callbacks may reenter the bridge; keep neither the registry nor the
    // tensor borrowed while resolving the logical cells.
    match snapshot.logical_values_checked() {
        Ok(Some(values)) => values,
        Ok(None) => with_bridge(arena, |state| match snapshot.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, "tensor logical layout is invalid"),
        }),
        Err(error) => with_bridge(arena, |state| {
            let error = radix_mir_values::tensor_edge::custom_edge_error(error, Span::default());
            fail_run(arena, state, &error)
        }),
    }
}

fn tensor_value_to_word(
    arena: &Arena,
    state: &mut BridgeState,
    value: &Value,
    is_float: bool,
) -> u32 {
    let bits = match value {
        Value::Float(v) => v.to_bits(),
        Value::Int(v) => v.cast_unsigned(),
        Value::UInt(v) => *v,
        other => tensor_value_cell(arena, state, other).1.cast_unsigned(),
    };
    if is_float {
        faber_rt_clif::f32_bits_from_carrier(bits)
    } else {
        u32::try_from(bits & u64::from(u32::MAX)).unwrap_or_default()
    }
}

/// Encode a dense `i32`, `u32` or `f32` tensor's logical cells directly into an exact-sized
/// 1 B/byte [`faber_rt_clif::PackedByteList`], avoiding intermediate logical value vectors,
/// typed lists, temporary tagged byte vectors, and list-to-packed repacking when a contiguous
/// row-major read is valid.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
pub(super) unsafe extern "C" fn tensor_to_packed_bytes(
    arena: *const Arena,
    handle: i64,
    width: i32,
    flags: i32,
) -> *mut faber_rt_clif::PackedByteList {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    if width != 4 || flags & !(1 | 4) != 0 {
        trap(arena, "invalid dense tensor byte encoding");
    }
    let big_endian = flags & 1 != 0;
    let is_float = flags & 4 != 0;
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    if snapshot.is_dense_row_major() {
        let Some(count) = snapshot.logical_len() else {
            trap(arena, "tensor logical layout is invalid");
        };
        if !snapshot.make_host_current(0..count) {
            with_bridge(arena, |state| match snapshot.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor logical layout is invalid"),
            });
        }
        if snapshot.data.is_deferred_zeros() {
            return faber_rt_clif::packed_byte_list_zeroed_four_byte(arena, count)
                .unwrap_or_else(|| trap(arena, "tensor byte list size overflow"));
        }
        let encoded = if is_float {
            snapshot
                .data
                .with_slice::<f32, _>(|items| {
                    items.get(..count).map(|slice| {
                        faber_rt_clif::packed_byte_list_from_f32_bytes(arena, slice, big_endian)
                    })
                })
                .flatten()
        } else {
            snapshot
                .data
                .with_slice::<u32, _>(|items| {
                    items.get(..count).map(|slice| {
                        faber_rt_clif::packed_byte_list_from_u32_bytes(arena, slice, big_endian)
                    })
                })
                .flatten()
                .or_else(|| {
                    snapshot
                        .data
                        .with_slice::<i32, _>(|items| {
                            items.get(..count).map(|slice| {
                                faber_rt_clif::packed_byte_list_from_i32_bytes(
                                    arena, slice, big_endian,
                                )
                            })
                        })
                        .flatten()
                })
        };
        if let Some(result) = encoded {
            return result.unwrap_or_else(|| trap(arena, "tensor byte list size overflow"));
        }
    }
    let values = resolve_tensor_logical_values(arena, &snapshot);
    with_bridge(arena, |state| {
        faber_rt_clif::packed_byte_list_from_four_byte_words(
            arena,
            values.len(),
            big_endian,
            values
                .iter()
                .map(|value| tensor_value_to_word(arena, state, value, is_float)),
        )
        .unwrap_or_else(|| trap(arena, "tensor byte list size overflow"))
    })
}

/// Encode a dense `i32`, `u32` or `f32` tensor's logical cells directly into an exact-sized
/// `list<b8>`, avoiding intermediate logical value vectors, typed lists, and temporary
/// tagged byte vectors when a contiguous row-major read is valid.
///
/// # Safety
///
/// `arena` is the run's live root arena and `handle` names a tensor in the bridge registry.
pub(super) unsafe extern "C" fn tensor_to_bytes(
    arena: *const Arena,
    handle: i64,
    width: i32,
    flags: i32,
) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    if width != 4 || flags & !(1 | 4) != 0 {
        trap(arena, "invalid dense tensor byte encoding");
    }
    let big_endian = flags & 1 != 0;
    let is_float = flags & 4 != 0;
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    if snapshot.is_dense_row_major() && !snapshot.data.is_deferred_zeros() {
        let Some(count) = snapshot.logical_len() else {
            trap(arena, "tensor logical layout is invalid");
        };
        if !snapshot.make_host_current(0..count) {
            with_bridge(arena, |state| match snapshot.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, "tensor logical layout is invalid"),
            });
        }
        if !snapshot.data.is_deferred_zeros() {
            let encoded = if is_float {
                snapshot
                    .data
                    .with_slice::<f32, _>(|items| {
                        items.get(..count).map(|slice| {
                            faber_rt_clif::list_from_f32_bytes(arena, slice, big_endian)
                        })
                    })
                    .flatten()
            } else {
                snapshot
                    .data
                    .with_slice::<u32, _>(|items| {
                        items.get(..count).map(|slice| {
                            faber_rt_clif::list_from_u32_bytes(arena, slice, big_endian)
                        })
                    })
                    .flatten()
                    .or_else(|| {
                        snapshot
                            .data
                            .with_slice::<i32, _>(|items| {
                                items.get(..count).map(|slice| {
                                    faber_rt_clif::list_from_four_byte_words(
                                        arena,
                                        slice.len(),
                                        big_endian,
                                        slice.iter().map(|value| value.cast_unsigned()),
                                    )
                                })
                            })
                            .flatten()
                    })
            };
            if let Some(result) = encoded {
                return result.unwrap_or_else(|| trap(arena, "tensor byte list size overflow"));
            }
        }
    }
    let values = resolve_tensor_logical_values(arena, &snapshot);
    with_bridge(arena, |state| {
        faber_rt_clif::list_from_four_byte_words(
            arena,
            values.len(),
            big_endian,
            values
                .iter()
                .map(|value| tensor_value_to_word(arena, state, value, is_float)),
        )
        .unwrap_or_else(|| trap(arena, "tensor byte list size overflow"))
    })
}

/// The empty tensor aggregate: register one shapeless, dataless tensor.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_empty(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[]);
        let tensor = Rc::new(RefCell::new(TensorValue::empty()));
        tensor_handle(state, &tensor)
    })
}

/// Identify the unshaped seed without confusing it with a backed rank-zero scalar.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_unbacked_seed(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run owns this arena and registry.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let tensor = tensor.borrow();
        i64::from(
            tensor.shape.is_empty()
                && tensor.data.is_empty()
                && tensor.offset == 0
                && tensor.edge_base.is_none()
                && tensor.edge_ops.is_empty(),
        )
    })
}

/// Open a root frame of `words` zeroed words for the calling function.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn frame_enter(arena: *const Arena, words: i64) -> *mut i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        usize::try_from(words)
            .ok()
            .and_then(|count| state.roots.enter(count))
            .unwrap_or_else(|| trap(arena, "device bridge frame stack"))
    })
}

/// Close the root frame at `base`, and any above it.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn frame_leave(arena: *const Arena, base: *mut i64) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| state.roots.leave(base));
}

/// Keep a tensor for the rest of the run: its handle was stored in a runtime aggregate.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_pin(arena: *const Arena, handle: i64) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        if !state.tensors.pin(handle) {
            trap(arena, "device bridge tensor handle");
        }
    });
}

/// Resolve one logical ordinal for a read, preserving a custom edge policy's failure identity.
///
/// An ordinary tensor keeps the `value_at` fast path. A resolved custom policy runs inside the
/// read, so its remap/transform failure is a runner error rather than an absent cell; the bridge
/// ends the run through the interpreter's diagnostic identity instead of reporting a bad index.
pub(super) fn bridge_read(arena: &Arena, tensor: &TensorValue, ordinal: usize) -> Option<Value> {
    use radix_mir_values::tensor_edge::{TensorEdgeResolution, custom_edge_error};
    use radix_mir_values::value::TensorEdgeOp;
    let custom = tensor.edge_ops.iter().any(|operation| {
        matches!(
            operation,
            TensorEdgeOp::Shift { descriptor, .. }
                if matches!(descriptor.resolution, TensorEdgeResolution::Custom(_))
        )
    });
    if !custom {
        return tensor.value_at(ordinal);
    }
    let coordinates = tensor.logical_coordinates(ordinal)?;
    match tensor.resolve_edge_coordinate(&coordinates) {
        Ok(value) => value,
        Err(error) => with_bridge(arena, |state| {
            fail_run(arena, state, &custom_edge_error(error, Span::default()))
        }),
    }
}

/// Check the coordinates and row-major layout together without allocating temporary vectors.
/// A device-backed or lazy tensor can call back into the bridge, so it uses the general path.
fn dense_host_cell(
    tensor: &TensorValue,
    cells: impl DoubleEndedIterator<Item = Option<i64>> + ExactSizeIterator,
) -> Option<(DenseKind, usize)> {
    if tensor.offset != 0 || !tensor.edge_ops.is_empty() || tensor.device_residency().is_some() {
        return None;
    }
    let kind = tensor.data.kind()?;
    if cells.len() != tensor.shape.len() || cells.len() != tensor.strides.len() {
        return None;
    }
    let mut stride = 1_isize;
    let mut offset = 0_isize;
    for ((&extent, &actual_stride), coordinate) in
        tensor.shape.iter().zip(&tensor.strides).zip(cells).rev()
    {
        let extent = isize::try_from(extent).ok()?;
        let coordinate = isize::try_from(coordinate?).ok()?;
        if coordinate < 0 || coordinate >= extent || actual_stride != stride {
            return None;
        }
        let next_stride = stride.checked_mul(extent)?;
        // All less-significant axes contributed less than stride, and coordinate is in bounds.
        offset += coordinate * stride;
        stride = next_stride;
    }
    Some((kind, usize::try_from(offset).ok()?))
}

trait TensorCoordinates {
    fn dense_cell(&self, arena: &Arena, tensor: &TensorValue) -> Option<(DenseKind, usize)>;
    fn checked(&self, arena: &Arena, error: &'static str) -> std::borrow::Cow<'_, [i64]>;
}

/// Internal list adapter. Its pointer must stay live while the bridge reads it.
struct CoordinateList(*mut List);

impl TensorCoordinates for CoordinateList {
    fn dense_cell(&self, arena: &Arena, tensor: &TensorValue) -> Option<(DenseKind, usize)> {
        // SAFETY: the list entry point keeps the coordinate list live.
        let cells = unsafe { list_cell_iter(arena, self.0) };
        dense_host_cell(
            tensor,
            cells.map(|(tag, bits)| (tag == abi::TAG_INT as i32).then_some(bits)),
        )
    }

    fn checked(&self, arena: &Arena, error: &'static str) -> std::borrow::Cow<'_, [i64]> {
        std::borrow::Cow::Owned(shape_from_list(arena, self.0, error))
    }
}

impl TensorCoordinates for &[i64] {
    fn dense_cell(&self, _: &Arena, tensor: &TensorValue) -> Option<(DenseKind, usize)> {
        dense_host_cell(tensor, self.iter().copied().map(Some))
    }

    fn checked(&self, arena: &Arena, error: &'static str) -> std::borrow::Cow<'_, [i64]> {
        if self.iter().any(|word| *word < 0) {
            trap(arena, error);
        }
        std::borrow::Cow::Borrowed(self)
    }
}

/// Read one element by coordinate list; the bits carry the element's own value
/// form and the static call-site type selects the decode.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_get(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    tensor_get_at(arena, handle, CoordinateList(index))
}

/// Read at coordinates in a caller-owned stack array.
/// # Safety
/// The arena is live and `index` points to `count` initialized i64s for this call.
pub(super) unsafe extern "C" fn tensor_get_coords(
    arena: *const Arena,
    handle: i64,
    index: *const i64,
    count: u64,
) -> i64 {
    // SAFETY: the arena and coordinates remain live for the call.
    unsafe {
        tensor_get_at(
            &*arena,
            handle,
            std::slice::from_raw_parts(index, count as usize),
        )
    }
}

fn tensor_get_at(arena: &Arena, handle: i64, index: impl TensorCoordinates) -> i64 {
    let fast = with_bridge(arena, |state| {
        let tensor = state.tensors.get(handle)?;
        let tensor = tensor.borrow();
        let optional_elements = tensor.optional_elements;
        let (_, offset) = index.dense_cell(arena, &tensor)?;
        let value = tensor.data.get(offset)?;
        Some(tensor_read_bits(arena, state, &value, optional_elements))
    });
    if let Some(bits) = fast {
        return bits;
    }
    let index = index.checked(arena, ERR_ACCIPE_INVALID_INDEX);
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let Some(offset) = tensor_flat_offset(&snapshot.shape, &index) else {
        trap(arena, ERR_ACCIPE_INVALID_INDEX);
    };
    let value = bridge_read(arena, &snapshot, offset);
    with_bridge(arena, |state| match value {
        Some(value) => tensor_read_bits(arena, state, &value, snapshot.optional_elements),
        None => match snapshot.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, ERR_ACCIPE_INVALID_INDEX),
        },
    })
}

/// Checked rank-one host projection without a temporary coordinate list.
///
/// # Safety
/// The arena is live and the handle names a registered tensor.
pub(super) unsafe extern "C" fn tensor_get_rank1(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: generated code passes its live root arena.
    let arena = unsafe { &*arena };
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let [extent] = snapshot.shape.as_slice() else {
        trap(arena, ERR_ACCIPE_INVALID_INDEX);
    };
    if index < 0 || index >= *extent {
        trap(arena, ERR_ACCIPE_INVALID_INDEX);
    }
    let index = usize::try_from(index).unwrap_or_else(|_| trap(arena, ERR_ACCIPE_INVALID_INDEX));
    let value = bridge_read(arena, &snapshot, index);
    with_bridge(arena, |state| match value {
        Some(value) => tensor_read_bits(arena, state, &value, snapshot.optional_elements),
        None => match snapshot.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, ERR_ACCIPE_INVALID_INDEX),
        },
    })
}

fn dense_untagged_value(kind: DenseKind, bits: i64) -> Value {
    match kind {
        DenseKind::F16 | DenseKind::BF16 | DenseKind::F32 | DenseKind::F64 => {
            Value::Float(f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))
        }
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => Value::Int(bits),
        DenseKind::U64 => Value::UInt(u64::from_ne_bytes(bits.to_ne_bytes())),
        DenseKind::Bool => Value::Bool(bits != 0),
    }
}

/// Resolve one MIR-proven logical ordinal for a read, skipping the logical-extent check on
/// contiguous row-major storage while preserving custom edge policy failures and residency sync.
fn bridge_read_proven(arena: &Arena, tensor: &TensorValue, ordinal: usize) -> Option<Value> {
    use radix_mir_values::tensor_edge::{TensorEdgeResolution, custom_edge_error};
    use radix_mir_values::value::TensorEdgeOp;
    let custom = tensor.edge_ops.iter().any(|operation| {
        matches!(
            operation,
            TensorEdgeOp::Shift { descriptor, .. }
                if matches!(descriptor.resolution, TensorEdgeResolution::Custom(_))
        )
    });
    if !custom {
        return tensor.value_at_proven(ordinal);
    }
    let coordinates = tensor.logical_coordinates(ordinal)?;
    match tensor.resolve_edge_coordinate(&coordinates) {
        Ok(value) => value,
        Err(error) => with_bridge(arena, |state| {
            fail_run(arena, state, &custom_edge_error(error, Span::default()))
        }),
    }
}

/// Read one element by linear logical index, without building a coordinate list.
/// `value_at` retains view addressing, edge policies and device-to-host coherence.
///
/// # Safety
///
/// `arena` is the live run arena and `handle` names a registered tensor.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_index(arena: *const Arena, handle: i64, index: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = usize::try_from(index).unwrap_or_else(|_| trap(arena, ERR_INDEX_OUT_OF_BOUNDS));
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let value = bridge_read(arena, &snapshot, index);
    with_bridge(arena, |state| match value {
        Some(value) => tensor_read_bits(arena, state, &value, snapshot.optional_elements),
        None => match snapshot.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, ERR_INDEX_OUT_OF_BOUNDS),
        },
    })
}

/// Unchecked linear logical read for a MIR-proven index into a statically known dense scalar
/// tensor. Skips the logical-extent check on contiguous row-major storage while preserving
/// strided views, edge policies, and device-to-host coherence.
///
/// # Safety
///
/// `arena` is the live run arena, `handle` names a registered dense tensor, and `index` was
/// proved in range by MIR.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = usize::try_from(index).unwrap_or_else(|_| trap(arena, ERR_INDEX_OUT_OF_BOUNDS));
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let value = bridge_read_proven(arena, &snapshot, index);
    with_bridge(arena, |state| match value {
        Some(value) => tensor_read_bits(arena, state, &value, snapshot.optional_elements),
        None => match snapshot.take_residency_error() {
            Some(error) => fail_run(arena, state, &error),
            None => trap(arena, ERR_INDEX_OUT_OF_BOUNDS),
        },
    })
}

/// Read one element by coordinate list as an optional; malformed coordinate cells still fail,
/// while a wrong-rank or out-of-range coordinate returns `nil`.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_get_opt(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = shape_from_list(arena, index, ERR_ACCIPE_INVALID_INDEX);
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let Some(offset) = tensor_flat_offset(&snapshot.shape, &index) else {
        return 0;
    };
    let value = bridge_read(arena, &snapshot, offset);
    with_bridge(arena, |state| {
        let Some(value) = value else {
            if let Some(error) = snapshot.take_residency_error() {
                fail_run(arena, state, &error);
            }
            return 0;
        };
        if snapshot.optional_elements && matches!(value, Value::Nil) {
            return 0;
        }
        let (tag, bits) = tensor_value_cell(arena, state, &value);
        faber_rt_clif::__faber_clif_v1_opt_some(arena as *const Arena, tag, bits) as i64
    })
}

/// Write one element by coordinate list.
///
/// # Safety
///
/// `index` is a live runtime list handle for the call.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_set(
    arena: *const Arena,
    handle: i64,
    index: *mut List,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    tensor_set_at(arena, handle, CoordinateList(index), value_tag, value_bits);
}

/// Write at coordinates in a caller-owned stack array.
/// # Safety
/// The arena is live and `index` points to `count` initialized i64s for this call.
pub(super) unsafe extern "C" fn tensor_set_coords(
    arena: *const Arena,
    handle: i64,
    index: *const i64,
    count: u64,
    value_tag: i32,
    value_bits: i64,
) {
    // SAFETY: the arena and coordinates remain live for the call.
    unsafe {
        tensor_set_at(
            &*arena,
            handle,
            std::slice::from_raw_parts(index, count as usize),
            value_tag,
            value_bits,
        )
    };
}

fn tensor_set_at(
    arena: &Arena,
    handle: i64,
    index: impl TensorCoordinates,
    value_tag: i32,
    value_bits: i64,
) {
    let fast = with_bridge(arena, |state| {
        let tensor = state.tensors.get(handle)?;
        let tensor = tensor.borrow();
        let (kind, offset) = index.dense_cell(arena, &tensor)?;
        let value =
            dense_storage_value(Some(kind), cell_value(arena, state, value_tag, value_bits));
        if !tensor.data.set(offset, &value) {
            trap(arena, ERR_PONDE_INVALID_INDEX);
        }
        Some(())
    });
    if fast.is_some() {
        return;
    }
    let index = index.checked(arena, ERR_PONDE_INVALID_INDEX);
    with_bridge(arena, move |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let (offset, record_def, dense_kind) = {
            let borrow = tensor.borrow();
            let Some(offset) = tensor_flat_offset(&borrow.shape, &index) else {
                trap(arena, ERR_PONDE_INVALID_INDEX);
            };
            // Read the row's struct identity from the backing layout, not from a logical cell:
            // a custom edge policy's `value_at` would reenter the bridge while it is borrowed.
            (offset, borrow.data.record_def(), borrow.data.kind())
        };
        let value = if let Some(def) = record_def {
            if value_tag != abi::TAG_STRUCT as i32 {
                trap(arena, "device bridge record cell tag");
            }
            let Some(spec) = state.value_specs.record_cells.get(&def).cloned() else {
                trap(arena, "device bridge record cell layout");
            };
            record_tensor_struct_value(arena, state, &spec, value_bits)
        } else {
            dense_storage_value(dense_kind, cell_value(arena, state, value_tag, value_bits))
        };
        let borrow = tensor.borrow();
        if borrow.set_value_at(offset, value).is_none() {
            match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, ERR_PONDE_INVALID_INDEX),
            }
        }
    })
}

/// Attempt one FP64 add on contiguous host-only backing.
/// # Safety
/// The arena is live and `index` names `count` initialized caller-owned coordinates.
pub(super) unsafe extern "C" fn tensor_try_add_f64_coords(
    arena: *const Arena,
    handle: i64,
    index: *const i64,
    count: u64,
    delta: f64,
) -> i32 {
    // SAFETY: the arena and coordinates remain live for the call.
    let (arena, index) = unsafe { (&*arena, std::slice::from_raw_parts(index, count as usize)) };
    let updated = with_bridge(arena, |state| {
        let tensor = state.tensors.get(handle)?;
        let tensor = tensor.borrow();
        let (kind, offset) = index.dense_cell(arena, &tensor)?;
        Some(kind == DenseKind::F64 && tensor.data.try_add_f64(offset, delta))
    });
    i32::from(updated.unwrap_or(false))
}

/// Write one element by MIR-proven linear logical index without a coordinate list or runtime
/// value-tag check, preserving view strides, element-width validation, and device invalidation.
///
/// # Safety
///
/// `arena` is the live run arena, `handle` names a registered dense tensor, and `index` was
/// proved in range by MIR.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_set_index_unchecked(
    arena: *const Arena,
    handle: i64,
    index: i64,
    value_bits: i64,
) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let index = usize::try_from(index).unwrap_or_else(|_| trap(arena, ERR_PONDE_INVALID_INDEX));
    with_bridge(arena, move |state| {
        let tensor = lookup_tensor(arena, state, handle);
        let borrow = tensor.borrow();
        let Some(dense_kind) = borrow.data.kind() else {
            trap(arena, ERR_PONDE_INVALID_INDEX);
        };
        let value = dense_untagged_value(dense_kind, value_bits);
        if borrow.set_value_at_proven(index, value).is_none() {
            match borrow.take_residency_error() {
                Some(error) => fail_run(arena, state, &error),
                None => trap(arena, ERR_PONDE_INVALID_INDEX),
            }
        }
    })
}

/// Scalar fill keeps dropped-result aliases live, while a bound result owns fresh storage.
/// Both writes and failures go through the same residency-aware cells as coordinate stores.
///
/// # Safety
///
/// `arena` and `handle` belong to the running bridge.
pub(super) unsafe extern "C" fn tensor_fill(
    arena: *const Arena,
    handle: i64,
    value_tag: i32,
    value_bits: i64,
    copy: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        let tensor = lookup_tensor(arena, state, handle);
        let snapshot = tensor.borrow().clone();
        let value = dense_storage_value(
            snapshot.data.kind(),
            cell_value(arena, state, value_tag, value_bits),
        );
        let count = snapshot
            .logical_len()
            .unwrap_or_else(|| trap(arena, "tensor fill input layout is invalid"));
        if copy != 0 {
            return match tensor_value_filled(
                value,
                snapshot.data.kind(),
                count,
                snapshot.shape,
                Span::default(),
            ) {
                Ok(Value::Tensor(filled)) => tensor_handle(state, &filled),
                Ok(_) => trap(arena, "tensor fill result carrier"),
                Err(error) => trap(arena, &error.message),
            };
        }
        for index in 0..count {
            if snapshot.set_value_at(index, value.clone()).is_none() {
                match snapshot.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor fill receiver is a lazy edge view"),
                }
            }
        }
        handle
    })
}

/// Whether a row-fill receiver and fill share a dense kind, or the fill kept
/// boxed `Values` after an exactness-preserving reduction into an f32/f64
/// result kind (`DenseStorage::from_values_exact` falls back when f64 cells do
/// not round-trip through binary32). Softmax VJP's `SumAxis` → `Fill` chain
/// hits that path on host clif-jit; shape still has to match.
fn fill_row_kinds_compatible(
    receiver_kind: Option<DenseKind>,
    fill_kind: Option<DenseKind>,
) -> bool {
    receiver_kind == fill_kind
        || matches!(
            (receiver_kind, fill_kind),
            (
                Some(DenseKind::F16 | DenseKind::BF16 | DenseKind::F32 | DenseKind::F64),
                None
            )
        )
}

/// Row broadcast fill keeps the scalar fill's bound/dropped contract. The fill tensor's
/// shape must equal the receiver's shape without its last axis (the AIR `Fill` shape rule
/// that expands a last-axis reduction); each fill cell fills one row of the receiver's
/// last axis, and an incompatible shape traps like any broadcast mismatch.
///
/// # Safety
///
/// `arena` and the handles belong to the running bridge.
pub(super) unsafe extern "C" fn tensor_fill_row(
    arena: *const Arena,
    handle: i64,
    fill: i64,
    copy: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let roots = [handle, fill];
    let base = with_bridge(arena, |state| {
        let base = state
            .roots
            .enter(roots.len())
            .unwrap_or_else(|| trap(arena, "device bridge frame stack"));
        // SAFETY: the frame has exactly two writable root words.
        unsafe { std::ptr::copy_nonoverlapping(roots.as_ptr(), base, roots.len()) };
        base
    });
    let (snapshot, fill_snapshot, rows, last, count) = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle, fill]);
        let tensor = lookup_tensor(arena, state, handle);
        let source = lookup_tensor(arena, state, fill);
        let snapshot = tensor.borrow().clone();
        let fill_snapshot = source.borrow().clone();
        let prefix = fill_snapshot.shape.len() + 1 == snapshot.shape.len()
            && fill_snapshot
                .shape
                .iter()
                .zip(&snapshot.shape)
                .all(|(cell, receiver)| cell == receiver);
        if !fill_row_kinds_compatible(snapshot.data.kind(), fill_snapshot.data.kind()) || !prefix {
            trap(arena, ERR_BROADCAST_SHAPE);
        }
        let Some(rows) = tensor_shape_element_count(&fill_snapshot.shape) else {
            trap(arena, ERR_BROADCAST_SHAPE);
        };
        let last = usize::try_from(*snapshot.shape.last().unwrap_or(&0))
            .unwrap_or_else(|_| trap(arena, ERR_BROADCAST_SHAPE));
        let count = snapshot
            .logical_len()
            .unwrap_or_else(|| trap(arena, "tensor fill row input layout is invalid"));
        if count != rows.saturating_mul(last) || fill_snapshot.logical_len() != Some(rows) {
            trap(arena, ERR_BROADCAST_SHAPE);
        }
        (snapshot, fill_snapshot, rows, last, count)
    });
    let row_values = super::views::view_logical_values(
        arena,
        &fill_snapshot,
        "tensor fill row source layout is invalid",
    );
    debug_assert_eq!(row_values.len(), rows);
    let result = with_bridge(arena, |state| {
        if copy != 0 {
            let mut cells = Vec::with_capacity(count);
            for value in &row_values {
                for _ in 0..last {
                    cells.push(value.clone());
                }
            }
            return match tensor_value_kind(
                cells,
                snapshot.data.kind(),
                snapshot.shape,
                Span::default(),
            ) {
                Ok(Value::Tensor(filled)) => tensor_handle(state, &filled),
                Ok(_) => trap(arena, "tensor fill row result carrier"),
                Err(error) => trap(arena, &error.message),
            };
        }
        for (row, value) in row_values.iter().enumerate() {
            for column in 0..last {
                if snapshot
                    .set_value_at(row * last + column, value.clone())
                    .is_none()
                {
                    match snapshot.take_residency_error() {
                        Some(error) => fail_run(arena, state, &error),
                        None => trap(arena, "tensor fill row receiver is a lazy edge view"),
                    }
                }
            }
        }
        handle
    });
    with_bridge(arena, |state| state.roots.leave(base));
    result
}

/// Copy tensor cells into the destination's existing backing.
///
/// # Safety
///
/// `destination` and `source` are live tensor handles in the bridge registry.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_copy_into(
    arena: *const Arena,
    destination: i64,
    source: i64,
) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let (destination, source) = with_bridge(arena, |state| {
        (
            lookup_tensor(arena, state, destination),
            lookup_tensor(arena, state, source),
        )
    });
    if Rc::ptr_eq(&destination, &source) {
        return;
    }
    let source = source.borrow().clone();
    let values =
        super::views::view_logical_values(arena, &source, "tensor copy into source layout");
    let destination = destination.borrow().clone();
    if destination.shape != source.shape {
        trap(arena, ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH);
    }
    with_bridge(arena, |state| {
        for (index, value) in values.into_iter().enumerate() {
            if destination.set_value_at(index, value).is_none() {
                match destination.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor copy into destination layout"),
                }
            }
        }
    })
}

/// Copy a tensor's cells into a contiguous leading-axis window of the base's existing
/// backing: (base, leading index, leading extent, source) -> void.
///
/// # Safety
///
/// `base` and `source` are live tensor handles in the bridge registry.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_slice_view_copy_into(
    arena: *const Arena,
    base: i64,
    leading_index: i64,
    leading_extent: i64,
    source: i64,
) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let (base, source) = with_bridge(arena, |state| {
        (
            lookup_tensor(arena, state, base),
            lookup_tensor(arena, state, source),
        )
    });
    let source = source.borrow().clone();
    let values =
        super::views::view_logical_values(arena, &source, "tensor copy into source layout");
    let base = base.borrow().clone();
    let Some((offset, capacity)) =
        tensor_window_offset_and_capacity(&base.shape, leading_index, leading_extent)
    else {
        trap(arena, ERR_SECTIO_WINDOW_BOUNDS);
    };
    if values.len() > capacity {
        trap(arena, ERR_SECTIO_WINDOW_BOUNDS);
    }
    with_bridge(arena, |state| {
        for (index, value) in values.into_iter().enumerate() {
            if base.set_value_at(offset + index, value).is_none() {
                match base.take_residency_error() {
                    Some(error) => fail_run(arena, state, &error),
                    None => trap(arena, "tensor copy into destination layout"),
                }
            }
        }
    })
}

/// Sum a tensor's logical cells using the scalar carrier expected by its element type.
///
/// # Safety
///
/// `handle` names a live tensor in the bridge registry.
#[unsafe(no_mangle)]
pub(super) unsafe extern "C" fn tensor_sum(arena: *const Arena, handle: i64, kind: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let complex =
        super::lift::complex_kind_format(kind).or_else(|| device::complex_sum_kind_format(kind));
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let borrow = tensor.borrow().clone();
    // A complex cell is one boxed runner pair: sum each component as binary64 and
    // re-round once to the declared component format, as the interpreter does.
    if let Some(format) = complex {
        let values =
            super::views::view_logical_values(arena, &borrow, "tensor logical layout is invalid");
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;
        for value in values {
            let Value::Complex(re, im) = value else {
                trap(arena, "complex sum element type mismatch");
            };
            sum_re += re;
            sum_im += im;
        }
        let (re, im) = radix_types::complex_math::round_pair(sum_re, sum_im, format);
        let packed = (i32::from(format.is_signed()) << 16)
            | (i32::from(format.exp_bits()) << 8)
            | i32::from(format.mant_bits());
        let pair =
            faber_rt_clif::__faber_clif_v1_complex_new(arena as *const Arena, re, im, packed);
        return pair as i64;
    }
    let kind = tensor_kind_from_code(arena, kind).unwrap_or(DenseKind::F64);
    // Dense row-major float backings sum their plain binary64 series directly.
    if matches!(kind, DenseKind::F32 | DenseKind::F64)
        && let Some(count) = borrow.logical_len()
        && let Some(values) = borrow.float_prefix(count)
    {
        let total = exact_f64_sum(&values).unwrap_or_else(|error| trap(arena, &error.message));
        return i64::from_ne_bytes(total.to_bits().to_ne_bytes());
    }
    let values =
        super::views::view_logical_values(arena, &borrow, "tensor logical layout is invalid");
    match kind {
        DenseKind::F16 | DenseKind::BF16 | DenseKind::F32 | DenseKind::F64 => {
            let total = radix_mir_values::exact_float_sum(values)
                .unwrap_or_else(|error| trap(arena, &error.message));
            i64::from_ne_bytes(total.to_bits().to_ne_bytes())
        }
        DenseKind::I32 | DenseKind::I64 | DenseKind::U8 | DenseKind::U32 => {
            let mut total = 0_i128;
            for value in values {
                let Value::Int(value) = value else {
                    trap(arena, "tensor sum element type mismatch");
                };
                total = total.checked_add(i128::from(value)).unwrap_or_else(|| {
                    trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
                });
            }
            i64::try_from(total).unwrap_or_else(|_| {
                trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
            })
        }
        DenseKind::U64 => {
            let mut total = 0_u128;
            for value in values {
                let Value::UInt(value) = value else {
                    trap(arena, "tensor sum element type mismatch");
                };
                total = total.checked_add(u128::from(value)).unwrap_or_else(|| {
                    trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
                });
            }
            let total = u64::try_from(total).unwrap_or_else(|_| {
                trap(arena, radix_runtime_contract::trap::text::NUMERUS_OVERFLOW)
            });
            i64::from_ne_bytes(total.to_ne_bytes())
        }
        DenseKind::Bool => trap(arena, "tensor sum requires numeric elements"),
    }
}

/// Read the runtime rank without allocating a shape list.
///
/// # Safety
///
/// `handle` names a live tensor in the bridge registry.
pub(super) unsafe extern "C" fn tensor_rank(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        lookup_tensor(arena, state, handle).borrow().shape.len() as i64
    })
}

/// Count the logical numeric cells exactly as SparseNonzeroCount on the runner does.
/// No representation conversion or per-coordinate runtime call is needed.
///
/// # Safety
///
/// `handle` names a live tensor in the bridge registry.
pub(super) unsafe extern "C" fn sparse_nonzero_count(arena: *const Arena, handle: i64) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let values =
        super::views::view_logical_values(arena, &snapshot, "tensor logical layout is invalid");
    values.iter().fold(0_i64, |count, value| {
        count
            + match value {
                Value::Int(value) => i64::from(*value != 0),
                Value::Float(value) => i64::from(*value != 0.0),
                _ => trap(arena, "sparse nonzero-count element is not numeric"),
            }
    })
}

/// Fold logical cells in runner order; identity is used only if the tensor is empty.
///
/// # Safety
///
/// `handle` names a live tensor; `identity` is null or a live optional float cell.
pub(super) unsafe extern "C" fn tensor_extremum(
    arena: *const Arena,
    handle: i64,
    maximum: i32,
    identity: *const faber_rt_clif::Present,
) -> *const faber_rt_clif::Present {
    // SAFETY: the run's arena is live for the duration of the call.
    let arena = unsafe { &*arena };
    let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, handle));
    let snapshot = tensor.borrow().clone();
    let values =
        super::views::view_logical_values(arena, &snapshot, "tensor logical layout is invalid");
    let mut values = values.iter();
    let Some(first) = values.next() else {
        return identity;
    };
    let mut result = value_as_float(arena, first);
    for value in values {
        let value = value_as_float(arena, value);
        result = if maximum != 0 {
            result.max(value)
        } else {
            result.min(value)
        };
    }
    faber_rt_clif::__faber_clif_v1_opt_some(
        arena,
        i32::try_from(abi::TAG_FLOAT).unwrap_or_else(|_| trap(arena, "invalid float cell tag")),
        i64::from_ne_bytes(result.to_bits().to_ne_bytes()),
    )
}

#[cfg(test)]
#[path = "clif_device_cells_test.rs"]
mod b16_dense_tests;
