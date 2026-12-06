//! Collection conversion, recursive dynamic extraction, and struct defaults for the interpreter.
//!
//! The parent `conversio` dispatcher supplies evaluated values and semantic types. These routines
//! use the runner's coherent type table/interner plus validation-context struct field types,
//! optional-field sets, and wire-key overrides. Conversion-site `MirStructFieldDefaults` carry
//! operands evaluated in the current frame; an empty slice means no declared defaults. Alias
//! chains must be acyclic. Recursive extraction expects finite, noncyclic carrier trees; sharing
//! is allowed, but no cycle detection is performed. Conflicting input-cell borrows panic through
//! `RefCell` rather than returning `RunnerError`.
//!
//! Most conversions allocate new outer `Rc<RefCell<_>>` cells but clone elements shallowly, so
//! nested values can remain shared. Same-definition structs and tensor-to-tensor conversions
//! preserve their existing cell. Cursor targets are eager arrays, not resumable streams. Matrix
//! and vector data retain row-major/lane order; map/set snapshots have unspecified order and
//! pass through the process-configured shuffle in `crate::shuffle`. Tensor backing-count checks
//! depend on the entry path: static list/register conversion checks literal shape products, but
//! dynamic extraction and existing-tensor passthrough do not establish that invariant.
//!
//! Static element conversion and dynamic extraction are distinct paths: JSON-origin struct
//! extraction recursively retains the stricter missing-field policy, whereas value extraction
//! can synthesize zero/empty defaults for selected types. Extra map keys are ignored. Missing
//! required fields and incompatible contents fail conversion; absent struct metadata is an
//! internal error rather than permission to invent a layout.
//!
//! Recovery is selected at collection boundaries, not independently for every element. Some
//! wrappers replace inner errors with one conversion failure; metadata, shape construction, and
//! conversation errors can also propagate directly. Errors are returned with spans, not rendered.
//! Conversation materialization (`sermo.rs`) consumes replies; tensor logical reads can execute
//! custom edge callbacks, and recovery through `Runner::eval_recovery` in `lib.rs` may execute MIR
//! and host effects. Dropping partial output does not roll those effects back. Local collection
//! construction performs no file or process I/O. Scalar and byte codecs remain in sibling modules.

#![allow(
    clippy::cast_lossless,
    clippy::match_same_arms,
    clippy::only_used_in_recursion,
    clippy::too_many_lines,
    clippy::map_unwrap_or,
    clippy::unused_self,
    clippy::wildcard_imports
)]
// Numeric representation bridges include list lengths used as tensor shape dimensions.
#![expect(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "semantic numeric conversions between host value kinds in conversio lowering"
)]

use super::*;
use crate::dense::{DenseStorage, packed_int_of_type};
use crate::value::TensorValue;
use radix_runtime_contract::trap::ConversionTrap;
use radix_runtime_contract::trap::text as trap_text;

fn resolved_key_type(
    declared: radix_types::TypeId,
    types: &radix_types::TypeTable,
) -> radix_types::TypeId {
    let mut ty = types.peel_access_marker(declared).1;
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn applied_field_type(
    field_ty: radix_mir::MirType,
    params: &[Symbol],
    args: &[radix_types::AppliedArg],
    types: &radix_types::TypeTable,
) -> Option<radix_types::TypeId> {
    let mut bindings = radix_mir::MirGenericBindings::default();
    let type_args = args.iter().filter_map(|arg| match arg {
        radix_types::AppliedArg::Type(ty) => Some(*ty),
        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
    });
    for (param, argument) in params.iter().copied().zip(type_args) {
        bindings.insert(param, radix_mir::MirType::semantic(argument));
    }
    if bindings.is_empty() {
        return Some(field_ty.semantic_id());
    }
    radix_mir::instantiate_existing_generic_type(types, field_ty, &bindings, Span::default())
        .ok()
        .map(radix_mir::MirType::semantic_id)
}

fn restore_named_fields(
    fields: &Rc<RefCell<handroll::FxHashMap<Symbol, Value>>>,
    declared_fields: Option<&handroll::FxHashMap<Symbol, radix_mir::MirType>>,
    params: Option<&[Symbol]>,
    args: Option<&[radix_types::AppliedArg]>,
    types: &radix_types::TypeTable,
    context: &radix_mir::MirValidationContext<'_>,
) {
    let Some(declared_fields) = declared_fields else {
        return;
    };
    let mut fields = fields.borrow_mut();
    for (name, value) in fields.iter_mut() {
        if let Some(field_ty) = declared_fields.get(name) {
            let declared = params
                .zip(args)
                .and_then(|(params, args)| applied_field_type(*field_ty, params, args, types))
                .unwrap_or_else(|| field_ty.semantic_id());
            *value = restore_key_carrier(value.clone(), declared, types, context);
        }
    }
}

fn restore_key_carrier(
    value: Value,
    declared: radix_types::TypeId,
    types: &radix_types::TypeTable,
    context: &radix_mir::MirValidationContext<'_>,
) -> Value {
    let ty = resolved_key_type(declared, types);
    match (types.get(ty), value) {
        (Type::Primitive(Primitive::Int), Value::UInt(value)) => i64::try_from(value)
            .map(Value::Int)
            .unwrap_or(Value::UInt(value)),
        (
            Type::SizedNumeric(Primitive::Int, width) | Type::RangedInt { width, .. },
            Value::UInt(value),
        ) if width.is_signed_int() => i64::try_from(value)
            .map(Value::Int)
            .unwrap_or(Value::UInt(value)),
        (Type::SaturatingWord(width), Value::UInt(value)) if width.is_signed_int() => {
            i64::try_from(value)
                .map(Value::Int)
                .unwrap_or(Value::UInt(value))
        }
        (Type::Primitive(Primitive::Char), Value::Str(text)) => {
            let mut chars = text.as_str().chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) => Value::Char(ch),
                _ => Value::Str(text),
            }
        }
        (Type::Primitive(Primitive::Void), Value::Nil) => Value::Unit,
        (Type::Primitive(Primitive::None) | Type::Option(_), Value::Nil) => Value::Nil,
        (Type::Union(members), Value::Nil)
            if members
                .iter()
                .any(|member| matches!(types.get(*member), Type::Primitive(Primitive::None))) =>
        {
            Value::Nil
        }
        (Type::Tuple(elements), Value::Tuple(values)) if elements.len() == values.len() => {
            Value::Tuple(
                values
                    .into_iter()
                    .zip(elements)
                    .map(|(value, element)| restore_key_carrier(value, *element, types, context))
                    .collect(),
            )
        }
        (Type::Struct(expected), Value::Struct(actual, fields)) if *expected == actual => {
            restore_named_fields(
                &fields,
                context.struct_fields.get(expected),
                None,
                None,
                types,
                context,
            );
            Value::Struct(actual, fields)
        }
        (Type::Applied(base, args), Value::Struct(actual, fields)) => {
            let Type::Struct(expected) = types.get(*base) else {
                return Value::Struct(actual, fields);
            };
            if *expected != actual {
                return Value::Struct(actual, fields);
            }
            restore_named_fields(
                &fields,
                context.struct_fields.get(expected),
                context.struct_type_params.get(expected).map(Vec::as_slice),
                Some(args),
                types,
                context,
            );
            Value::Struct(actual, fields)
        }
        (Type::Enum(expected), Value::EnumVariant(variant, fields))
            if types.variant_parent.get(&variant) == Some(expected) =>
        {
            restore_named_fields(
                &fields,
                context.variant_fields.get(&variant),
                None,
                None,
                types,
                context,
            );
            Value::EnumVariant(variant, fields)
        }
        (Type::Applied(base, args), Value::EnumVariant(variant, fields)) => {
            let Type::Enum(expected) = types.get(*base) else {
                return Value::EnumVariant(variant, fields);
            };
            if types.variant_parent.get(&variant) != Some(expected) {
                return Value::EnumVariant(variant, fields);
            }
            restore_named_fields(
                &fields,
                context.variant_fields.get(&variant),
                context.enum_type_params.get(expected).map(Vec::as_slice),
                Some(args),
                types,
                context,
            );
            Value::EnumVariant(variant, fields)
        }
        (_, value) => value,
    }
}

impl<H: super::super::Host + ?Sized> Runner<'_, H> {
    /// Restore a canonical map/set key's runtime carrier using its declared MIR type.
    pub(crate) fn restore_key_carrier(&self, value: Value, declared: radix_types::TypeId) -> Value {
        restore_key_carrier(value, declared, self.types, self.context)
    }

    /// Return the declared key and value types for a typed map or ledger, following aliases.
    pub(crate) fn map_key_and_value_types(
        &self,
        declared: radix_types::TypeId,
    ) -> Option<(radix_types::TypeId, radix_types::TypeId)> {
        match self.types.get(resolved_key_type(declared, self.types)) {
            Type::Map(key, value) | Type::Ledger(key, value) => Some((*key, *value)),
            _ => None,
        }
    }

    /// Return the element type of a typed list result, following aliases.
    pub(crate) fn array_element_type(
        &self,
        declared: radix_types::TypeId,
    ) -> Option<radix_types::TypeId> {
        match self.types.get(resolved_key_type(declared, self.types)) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => Some(*element),
            _ => None,
        }
    }
    /// Materialize an array from a supported collection, byte buffer, or conversation reply.
    ///
    /// `source_ty` selects element conversion or map key/value projection; `element` is the
    /// target element type. Collection outputs have a fresh outer cell, not a deep clone.
    /// Conversations contribute every content item, each dynamically extracted with value
    /// field policy. Opaque bytes have a separate u8-only row. Admitted empty collections produce
    /// empty arrays; success on empty input does not prove a per-element conversion is supported.
    ///
    /// # Errors
    ///
    /// Collection/element failures become one recoverable array-conversion failure. Conversation
    /// consumption errors propagate directly; item-extraction failures recover. `None` recovery
    /// means a conversion error, not an empty array. The byte row has its own recoverable check.
    pub(crate) fn convert_to_array(
        &mut self,
        value: Value,
        source_ty: radix_types::TypeId,
        element: radix_types::TypeId,
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Value::Bytes(bytes) = value {
            return self.convert_octeti_to_lista_u8(&bytes, element, recovery, span);
        }
        if let Value::Conversation(sermo) = value {
            // Observe the terminal before extracting items: a producer failure must not expose
            // a partially converted list. Consuming the conversation itself is not reversible.
            let items = self.sermo_items(&sermo, span)?;
            let converted = items
                .into_iter()
                .map(|item| {
                    self.extract_dynamic_value_for_type(
                        item,
                        element,
                        struct_defaults,
                        span,
                        MissingFieldPolicy::Zero,
                    )
                })
                .collect::<Result<Vec<_>, _>>();
            return match converted {
                Ok(items) => self.list_value_for_element(element, items, span),
                Err(_) => self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("valor", "lista"),
                ),
            };
        }
        // `tensor<uK|iK, …> ↦ lista<b32>` is the whole-word image of the packed
        // storage (#2561 Phase 2): one word per `packed_tensor_word_count` cell,
        // trailing row padding zero by the storage invariant. It has no length
        // failure mode, so it bypasses the generic recovery wrapper below.
        if let Value::Tensor(cell) = &value
            && self.source_is_packed_tensor(source_ty)
            && matches!(
                self.types.get(self.resolve_conversion_target(element)),
                Type::Bits(BitsWidth::B32)
            )
        {
            return self.convert_packed_tensor_to_b32_list(cell, span);
        }
        match self.convert_to_array_inner(value, source_ty, element, struct_defaults, span) {
            Ok(value) => Ok(value),
            Err(_) => self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_failed("valor", "lista"),
            ),
        }
    }

    /// Whether `ty` resolves to a tensor whose element is a bare non-native
    /// integer width (the packed-tensor source of the bulk word/byte codecs).
    fn source_is_packed_tensor(&self, ty: TypeId) -> bool {
        let Type::Tensor(element, _) = self.types.get(self.resolve_conversion_target(ty)) else {
            return false;
        };
        packed_int_of_type(self.types, *element).is_some()
    }

    /// Export a packed tensor's 32-bit word image as a `lista<b32>`: a view is
    /// materialized through its logical elements and re-packed at the view's
    /// shape, so a sliced or broadcast view never leaks its base's padding
    /// rows. Storage failures (unreadable residency, unrepresentable shape)
    /// are internal errors; there is no recovery operand on this path.
    fn convert_packed_tensor_to_b32_list(
        &self,
        cell: &Rc<RefCell<TensorValue>>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let borrow = cell.borrow();
        let Some(facts) = borrow.data.packed_facts() else {
            return Err(RunnerError::internal(
                span,
                "packed tensor word export met non-packed storage",
            ));
        };
        // The dense whole-tensor fast path shares the backing words directly.
        let dense_whole = borrow.is_dense_row_major()
            && borrow
                .logical_len()
                .is_some_and(|len| len == borrow.data.len());
        let words: Vec<u32> = if dense_whole {
            borrow
                .data
                .with_words_b32(|words| words.to_vec())
                .ok_or_else(|| {
                    RunnerError::internal(span, "packed tensor word export met non-packed storage")
                })?
        } else {
            let values = borrow.logical_values().ok_or_else(|| {
                RunnerError::internal(
                    span,
                    "packed tensor word export could not read the tensor elements",
                )
            })?;
            let dims: Option<Vec<u64>> = borrow
                .shape
                .iter()
                .map(|dim| u64::try_from(*dim).ok())
                .collect();
            let storage = dims
                .and_then(|dims| {
                    DenseStorage::packed_from_values(facts.bits, facts.signed, &dims, values)
                })
                .ok_or_else(|| {
                    RunnerError::internal(span, "packed tensor word export shape is invalid")
                })?;
            storage.to_words_b32().unwrap_or(&[]).to_vec()
        };
        Ok(Value::Array(Rc::new(RefCell::new(
            words
                .into_iter()
                .map(|word| Value::UInt(u64::from(word)))
                .collect(),
        ))))
    }

    /// Convert a supported collection and retain it only when its length fits a literal capacity.
    ///
    /// Bounded lists keep the ordinary array carrier. The capacity id belongs to the runner's
    /// type table and must name a literal; a literal not representable as usize is treated as
    /// `usize::MAX`. Element conversion uses the same inner path as unbounded arrays, without
    /// the byte-buffer and conversation entry rows of `convert_to_array`.
    ///
    /// # Errors
    ///
    /// A nonliteral capacity is an internal error without recovery. Inner conversion failure or
    /// excess length evaluates the whole-list fallback, or returns a conversion error if absent.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_to_bounded_array(
        &mut self,
        value: Value,
        source_ty: radix_types::TypeId,
        element: radix_types::TypeId,
        capacity: radix_types::IndexId,
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let radix_types::IndexExpr::Literal(capacity) = self.types.get_index(capacity) else {
            return Err(super::internal_with_legacy_issue(
                span,
                "bounded list requires a literal capacity",
                "runner_bounded_lista_requires_a_literal_capacity".to_owned(),
            ));
        };
        let capacity = usize::try_from(*capacity).unwrap_or(usize::MAX);
        let converted =
            match self.convert_to_array_inner(value, source_ty, element, struct_defaults, span) {
                Ok(converted) => converted,
                Err(_) => {
                    return self.recover_or_fail(recovery, span, trap_text::LIST_TO_BOUNDED_FAILED);
                }
            };
        let fits = match &converted {
            Value::Array(cell) => cell.borrow().len() <= capacity,
            Value::ComplexList(cell) => cell.borrow().len() <= capacity,
            _ => false,
        };
        if fits {
            Ok(converted)
        } else {
            self.recover_or_fail(recovery, span, trap_text::LIST_TO_BOUNDED_FAILED)
        }
    }

    /// Convert a supported collection and require its element count to lie in an inclusive range.
    ///
    /// `min` and `max` count elements, not bytes; `None` for `max` means no upper bound. The
    /// output is a fresh shallow array, with element conversion performed before the length test.
    /// As with bounded arrays, only `convert_to_array_inner` source carriers are accepted.
    ///
    /// # Errors
    ///
    /// Inner conversion failures and out-of-range lengths evaluate recovery or return a
    /// conversion error. A recovered value is returned directly rather than range-checked again.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_to_ranged_array(
        &mut self,
        value: Value,
        source_ty: radix_types::TypeId,
        element: radix_types::TypeId,
        min: u64,
        max: Option<u64>,
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let converted =
            match self.convert_to_array_inner(value, source_ty, element, struct_defaults, span) {
                Ok(converted) => converted,
                Err(_) => {
                    return self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("lista", "ranged lista"),
                    );
                }
            };
        let length = match &converted {
            Value::Array(cell) => Some(cell.borrow().len() as u64),
            Value::ComplexList(cell) => Some(cell.borrow().len() as u64),
            _ => None,
        };
        let fits =
            length.is_some_and(|length| length >= min && max.is_none_or(|max| length <= max));
        if fits {
            Ok(converted)
        } else {
            self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_failed("lista", "ranged lista"),
            )
        }
    }

    /// Expand opaque bytes to nonnegative `Int` cells only for a direct sized-u8 element type.
    /// Other element types take whole-list recovery; an empty byte buffer still checks the type.
    fn convert_octeti_to_lista_u8(
        &mut self,
        bytes: &[u8],
        element: radix_types::TypeId,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if !matches!(
            self.types.get(element),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
        ) {
            return self.recover_or_fail(recovery, span, trap_text::BYTES_TO_LISTA_REQUIRES_U8);
        }
        Ok(Value::Array(Rc::new(RefCell::new(
            bytes
                .iter()
                .copied()
                .map(|byte| Value::Int(i64::from(byte)))
                .collect(),
        ))))
    }

    /// Build a fresh outer array from supported collection carriers, without inline recovery.
    ///
    /// Arrays/registers apply typed element conversion; tensors expose logical values directly.
    /// Sets expose keys and maps select keys or values by target element type. Their snapshots
    /// are shuffled so stable hash iteration cannot accidentally become a sequence contract.
    /// Opaque bytes and conversations are handled only by the outer unbounded-array entry point.
    fn convert_to_array_inner(
        &mut self,
        value: Value,
        source_ty: radix_types::TypeId,
        element: radix_types::TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let target_packed = self.packed_complex_element_format(element);
        let items = match value {
            Value::ComplexList(cell) => {
                if let Some(target_format) = target_packed
                    && cell.borrow().format() == Some(target_format)
                {
                    return Ok(Value::ComplexList(Rc::new(RefCell::new(
                        cell.borrow().clone(),
                    ))));
                }
                let raw = cell.borrow().to_values();
                self.convert_array_elements(&raw, source_ty, element, struct_defaults, span)?
            }
            Value::Array(cell) => self.convert_array_elements(
                &cell.borrow(),
                source_ty,
                element,
                struct_defaults,
                span,
            )?,
            Value::Tensor(cell) => {
                if let Some(target_format) = target_packed {
                    let borrowed = cell.borrow();
                    if borrowed.is_dense_row_major()
                        && borrowed.edge_ops.is_empty()
                        && borrowed.logical_len() == Some(borrowed.data.len())
                        && borrowed
                            .data
                            .complex_layout()
                            .is_some_and(|layout| layout.format() == target_format)
                        && let Some(packed) = borrowed
                            .data
                            .with_byte_slice(0..borrowed.data.len(), |bytes| {
                                radix_mir_values::dense::ComplexListCell::from_le_bytes(
                                    target_format,
                                    bytes,
                                )
                            })
                            .flatten()
                    {
                        return Ok(Value::ComplexList(Rc::new(RefCell::new(packed))));
                    }
                }
                let raw = self.tensor_logical_values(&cell, span)?;
                self.convert_array_elements(&raw, source_ty, element, struct_defaults, span)?
            }
            Value::Vector(cell) => self.convert_array_elements(
                &cell.borrow(),
                source_ty,
                element,
                struct_defaults,
                span,
            )?,
            // Register matrices flatten row-major into the same flat list as
            // a tensor; the source element type picks any element conversion.
            Value::Matrix(cell) => {
                let data = cell.borrow().data.clone();
                self.convert_array_elements(&data, source_ty, element, struct_defaults, span)?
            }
            Value::Set(cell) => {
                let mut items: Vec<Value> = cell
                    .borrow()
                    .iter()
                    .map(|key| self.restore_key_carrier(key.to_value(), element))
                    .collect();
                // Hash iteration is deterministic here, but set order is not a sequence
                // contract. Use the configured process shuffle, including outside tests.
                crate::shuffle::shuffle_unordered(&mut items);
                items
            }
            Value::Map(cell) => {
                let mut items = self.map_to_array(&cell.borrow(), source_ty, element, span)?;
                crate::shuffle::shuffle_unordered(&mut items);
                items
            }
            other => {
                return Err(super::internal_with_legacy_issue(
                    span,
                    format!("unsupported conversion to list from {other:?}"),
                    radix_mir_values::runner_issue(&format!(
                        "unsupported_conversio_to_lista_from_{other:?}"
                    )),
                ));
            }
        };
        self.list_value_for_element(element, items, span)
    }

    /// Copy a map into a fresh outer cell, converting its values according to semantic types.
    ///
    /// The target key must be direct text; keys themselves are preserved, not converted.
    /// `struct_defaults` accompanies recursive value conversion. The result has no sequence order.
    ///
    /// # Errors
    ///
    /// Inner failures become one map-conversion failure with optional whole-map recovery.
    /// Recovery evaluation errors propagate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn convert_to_map(
        &mut self,
        value: Value,
        source_ty: TypeId,
        key: TypeId,
        value_ty: TypeId,
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        match self.convert_to_map_inner(value, source_ty, key, value_ty, struct_defaults, span) {
            Ok(value) => Ok(value),
            Err(_) => self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_failed("valor", "tabula"),
            ),
        }
    }

    /// Enforce the target text-key restriction and convert a map's values without recovery.
    fn convert_to_map_inner(
        &mut self,
        value: Value,
        source_ty: TypeId,
        key: TypeId,
        value_ty: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::Map(cell) => {
                self.require_textus_map_key(key, span)?;
                let converted = self.convert_map_values(
                    &cell.borrow(),
                    source_ty,
                    value_ty,
                    struct_defaults,
                    span,
                )?;
                Ok(Value::Map(Rc::new(RefCell::new(converted))))
            }
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("unsupported conversion to map from {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "unsupported_conversio_to_tabula_from_{other:?}"
                )),
            )),
        }
    }

    /// Require a direct text key type; aliases are not resolved here. Failure is internal.
    fn require_textus_map_key(&self, key: TypeId, span: Span) -> Result<(), RunnerError> {
        if matches!(self.types.get(key), Type::Primitive(Primitive::String)) {
            return Ok(());
        }
        Err(super::internal_with_legacy_issue(
            span,
            "value to map extraction requires text keys",
            "runner_valor_to_tabula_extraction_requires_textus_keys".to_owned(),
        ))
    }

    /// Convert elements when `source_ty` identifies a recognized sequence/register element type.
    ///
    /// Unknown source forms (including aliases not resolved here) or identical element ids return
    /// shallow copies unchanged; this is not recursive validation of the contents. Dynamic source
    /// elements use extraction with value policy; other pairs use ordinary conversion with empty
    /// hints and no per-element fallback. The first element error stops the operation.
    fn convert_array_elements(
        &mut self,
        items: &[Value],
        source_ty: TypeId,
        target_element: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let source_element = match self.types.get(self.resolve_conversion_target(source_ty)) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Queue(element)
            | Type::BoundedQueue { element, .. }
            | Type::Stack(element)
            | Type::BoundedStack { element, .. } => Some(*element),
            Type::Tensor(element, _) | Type::Vector(element, _) | Type::Matrix(element, _) => {
                Some(*element)
            }
            _ => None,
        };
        let Some(source_element) = source_element else {
            return Ok(items.to_vec());
        };
        if source_element == target_element {
            return Ok(items.to_vec());
        }
        items
            .iter()
            .cloned()
            .map(|item| {
                if self.is_dynamic_source(source_element) {
                    self.extract_dynamic_value_for_type(
                        item,
                        target_element,
                        struct_defaults,
                        span,
                        MissingFieldPolicy::Zero,
                    )
                } else {
                    self.convert_to_target(
                        item,
                        source_element,
                        target_element,
                        &[],
                        None,
                        struct_defaults,
                        span,
                    )
                }
            })
            .collect()
    }

    /// Preserve keys while applying value conversion, with no per-entry recovery or hints.
    ///
    /// A source not directly typed as a map, or an identical value type id, yields a shallow
    /// clone. Source aliases are not peeled, and existing key carriers are not revalidated.
    /// Dynamic source values extract recursively with value missing-field policy.
    fn convert_map_values(
        &mut self,
        items: &handroll::FxHashMap<MapKey, Value>,
        source_ty: TypeId,
        target_value: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<handroll::FxHashMap<MapKey, Value>, RunnerError> {
        let source_value = match self.types.get(source_ty) {
            Type::Map(_, value) => Some(*value),
            _ => None,
        };
        let Some(source_value) = source_value else {
            return Ok(items.clone());
        };
        if source_value == target_value {
            return Ok(items.clone());
        }
        let mut out = handroll::FxHashMap::default();
        for (key, item) in items {
            let converted = if self.is_dynamic_source(source_value) {
                self.extract_dynamic_value_for_type(
                    item.clone(),
                    target_value,
                    struct_defaults,
                    span,
                    MissingFieldPolicy::Zero,
                )?
            } else {
                self.convert_to_target(
                    item.clone(),
                    source_value,
                    target_value,
                    &[],
                    None,
                    struct_defaults,
                    span,
                )?
            };
            out.insert(key.clone(), converted);
        }
        Ok(out)
    }

    /// Build a fresh set from array elements or existing set keys, deduplicating equal keys.
    ///
    /// `Value::to_key` determines admissible element carriers; this is not an element-type cast.
    /// Empty input yields an empty set and ordering is unspecified. No fallback is accepted.
    ///
    /// # Errors
    ///
    /// Propagates non-keyable element errors; nonarray/nonset sources return an internal error.
    pub(crate) fn convert_to_set(&self, value: Value, span: Span) -> Result<Value, RunnerError> {
        let mut out = FxHashSet::default();
        match value {
            Value::Array(cell) => {
                for item in cell.borrow().iter() {
                    out.insert(item.to_key(span)?);
                }
            }
            Value::Set(cell) => out.extend(cell.borrow().iter().cloned()),
            Value::ComplexList(cell) => {
                for item in cell.borrow().to_values() {
                    out.insert(item.to_key(span)?);
                }
            }
            other => {
                return Err(super::internal_with_legacy_issue(
                    span,
                    format!("unsupported conversion to set from {other:?}"),
                    radix_mir_values::runner_issue(&format!(
                        "unsupported_conversio_to_copia_from_{other:?}"
                    )),
                ));
            }
        }
        Ok(Value::Set(Rc::new(RefCell::new(out))))
    }

    /// Copy an array into the shared array representation used by queues and stacks.
    ///
    /// Element conversion uses `source_ty` and `element` without hints or per-element recovery.
    /// A fresh outer cell preserves list order: queue front is first, stack top is last, matching
    /// append-at-end and remove-last operations. Nested cells may remain shared.
    ///
    /// # Errors
    ///
    /// Nonarray carriers, including sets, return unsupported errors rather than inventing an
    /// order. Element failures propagate directly; there is no recovery operand on this API.
    pub(crate) fn convert_to_queue_stack(
        &mut self,
        value: Value,
        source_ty: TypeId,
        element: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::Array(cell) => {
                let items = self.convert_array_elements(
                    &cell.borrow(),
                    source_ty,
                    element,
                    struct_defaults,
                    span,
                )?;
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            Value::ComplexList(cell) => {
                let raw = cell.borrow().to_values();
                let items =
                    self.convert_array_elements(&raw, source_ty, element, struct_defaults, span)?;
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            other => Err({
                let mut error = RunnerError::not_yet(
                    span,
                    &format!("runtime conversion to queue/stack from {other:?}"),
                );
                let slug = radix_mir_values::runner_slug(&format!(
                    "runtime_conversio_to_queue_stack_from_{other:?}"
                ));
                error.issue = radix_codegen_shared::not_yet_issue(format!(
                    "runner_faberscript_unsupported_{slug}"
                ));
                error
            }),
        }
    }

    /// Materialize tensor/sparse-tensor data or an eager array-backed cursor.
    ///
    /// `target_ty` must directly identify one of those targets. Existing tensors share their
    /// cell unchanged; lists copy their cells into tensor storage without element conversion,
    /// while vectors/matrices apply element conversion. For dense tensor targets, literal extents
    /// constrain newly built tensor counts; sparse targets currently infer one flat dimension.
    /// Cursor conversion copies arrays or tensor logical values into arrays.
    ///
    /// # Errors
    ///
    /// Unsupported targets/carriers are internal errors. Literal-shape mismatch can recover;
    /// element conversion and tensor construction errors propagate directly. `recovery` is not
    /// a general catch-all for this routine.
    pub(crate) fn convert_to_eager_sequence(
        &mut self,
        value: Value,
        source_ty: TypeId,
        target_ty: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match self.types.get(target_ty) {
            // Sparse and dense operations distinguish representation through the declared
            // type. They can share one tensor cell rather than allocating a sparse carrier.
            Type::Tensor(element, _) | Type::Sparse(element, _) => match value {
                // A representation-only conversion must preserve the existing shared cell.
                Value::Tensor(cell) => Ok(Value::Tensor(cell)),
                Value::Array(cell) => {
                    let element = *element;
                    self.convert_lista_to_tensor(
                        &cell, source_ty, target_ty, element, recovery, span,
                    )
                }
                Value::ComplexList(cell) => {
                    let element = *element;
                    self.convert_complex_list_to_tensor(
                        &cell,
                        source_ty,
                        target_ty,
                        element,
                        struct_defaults,
                        recovery,
                        span,
                    )
                }
                // A register matrix converts like its flat cell list: the
                // row-major data flattened, element-converted when the
                // declared element differs, and built at the target shape.
                Value::Matrix(cell) => {
                    let data = cell.borrow().data.clone();
                    self.convert_register_to_tensor(
                        &data,
                        source_ty,
                        target_ty,
                        *element,
                        struct_defaults,
                        recovery,
                        &trap_text::conversion_failed("matrix", "tensor"),
                        span,
                    )
                }
                // A register vector converts like its flat lane list.
                Value::Vector(cell) => {
                    let lanes = cell.borrow().clone();
                    self.convert_register_to_tensor(
                        &lanes,
                        source_ty,
                        target_ty,
                        *element,
                        struct_defaults,
                        recovery,
                        &trap_text::conversion_failed("vector", "tensor"),
                        span,
                    )
                }
                other => Err(super::internal_with_legacy_issue(
                    span,
                    format!(
                        "unsupported conversion to {:?} from {other:?}",
                        self.types.get(target_ty)
                    ),
                    radix_mir_values::runner_issue(&format!(
                        "unsupported_conversio_to_{:?}_from_{other:?}",
                        self.types.get(target_ty)
                    )),
                )),
            },
            Type::Cursor(element) => {
                let element = *element;
                match value {
                    Value::Array(cell) => {
                        self.list_value_for_element(element, cell.borrow().clone(), span)
                    }
                    Value::ComplexList(cell) => Ok(Value::ComplexList(Rc::new(RefCell::new(
                        cell.borrow().clone(),
                    )))),
                    Value::Tensor(cell) => {
                        let values = self.tensor_logical_values(&cell, span)?;
                        self.list_value_for_element(element, values, span)
                    }
                    other => Err(super::internal_with_legacy_issue(
                        span,
                        format!(
                            "unsupported conversion to {:?} from {other:?}",
                            self.types.get(target_ty)
                        ),
                        radix_mir_values::runner_issue(&format!(
                            "unsupported_conversio_to_{:?}_from_{other:?}",
                            self.types.get(target_ty)
                        )),
                    )),
                }
            }
            _ => Err(RunnerError::internal(
                span,
                format!(
                    "unsupported eager sequence target {:?}",
                    self.types.get(target_ty)
                ),
            )),
        }
    }

    /// Copy list cells into a typed tensor, checking literal target extents before construction.
    ///
    /// The generic conversion path supports recovery, so a count mismatch must select it here
    /// rather than escape as a construction failure. Extent products use checked arithmetic;
    /// overflow or unrepresentable extents count as mismatch. Nonliteral shapes infer one flat
    /// dimension. Element values are cloned without conversion; later construction errors
    /// propagate directly rather than taking recovery. A rank-zero literal shape has product
    /// one, while a zero extent has product zero; neither is inferred from an empty list.
    ///
    /// A bare non-native integer element (`tensor<uK|iK, …>`) packs sub-word, and a
    /// `lista<b32>` source is its whole-word image (#2561 Phase 2): the length is checked
    /// against `packed_tensor_word_count` instead of the element count, and the words pack
    /// through `DenseStorage::packed_from_words`, which normalizes trailing row padding.
    /// Any other source stays the element-list row, whose construction range-checks every
    /// element at its K-bit width exactly as a store would.
    fn convert_lista_to_tensor(
        &mut self,
        items: &Rc<RefCell<Vec<Value>>>,
        source_ty: TypeId,
        target_ty: TypeId,
        element: TypeId,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let data = items.borrow().clone();
        if let Some((bits, signed)) = packed_int_of_type(self.types, element)
            && self.source_is_b32_list(source_ty)
        {
            return self
                .convert_b32_list_to_packed_tensor(data, target_ty, bits, signed, recovery, span);
        }
        if let Some(recovered) =
            self.check_lista_tensor_literal_shape(target_ty, data.len(), recovery, span)?
        {
            return Ok(recovered);
        }
        let shape = lista_to_tensor_shape(target_ty, self.types, data.len());
        crate::runtime::tensor_value_typed(self.types, data, Some(element), shape, span)
    }

    /// Verify a literal tensor target's element count against `actual_len`, returning `Some(value)`
    /// if a mismatch recovered through `recovery` or `None` when construction may proceed.
    fn check_lista_tensor_literal_shape(
        &mut self,
        target_ty: TypeId,
        actual_len: usize,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        if let Some(ListToTensorShape::Literal(dims)) =
            resolve_list_to_tensor_shape(target_ty, self.types)
        {
            let expected = dims.iter().try_fold(1usize, |count, dim| {
                usize::try_from(*dim)
                    .ok()
                    .and_then(|extent| count.checked_mul(extent))
            });
            if expected != Some(actual_len) {
                return self
                    .recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("lista", "tensor"),
                    )
                    .map(Some);
            }
        }
        Ok(None)
    }

    /// Convert a packed complex list into a typed tensor, preserving contiguous `[re, im]`
    /// bytes without re-encoding when source and target share a native component layout.
    #[allow(clippy::too_many_arguments)]
    fn convert_complex_list_to_tensor(
        &mut self,
        items: &Rc<RefCell<radix_mir_values::dense::ComplexListCell>>,
        source_ty: TypeId,
        target_ty: TypeId,
        element: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let len = items.borrow().len();
        if let Some(recovered) =
            self.check_lista_tensor_literal_shape(target_ty, len, recovery, span)?
        {
            return Ok(recovered);
        }
        let shape = lista_to_tensor_shape(target_ty, self.types, len);
        if let Some(target_format) = self.packed_complex_element_format(element)
            && items.borrow().format() == Some(target_format)
        {
            let storage = items.borrow().to_dense_storage();
            let tensor = TensorValue::try_contiguous_typed(storage, shape).ok_or_else(|| {
                RunnerError::internal(span, "tensor shape has unrepresentable strides")
            })?;
            return Ok(Value::Tensor(Rc::new(RefCell::new(tensor))));
        }
        let raw = items.borrow().to_values();
        let data = self.convert_array_elements(&raw, source_ty, element, struct_defaults, span)?;
        crate::runtime::tensor_value_typed(self.types, data, Some(element), shape, span)
    }

    /// `lista<b32> ↦ tensor<uK|iK, …>`: pack the whole 32-bit word image. The length must
    /// be exactly `packed_tensor_word_count` of the target shape at `bits`; anything else
    /// takes the recoverable lista-to-tensor failure. An unrepresentable shape or a
    /// non-pattern word cell is an internal error, and a zero-extent target requires an
    /// empty word list.
    #[allow(clippy::too_many_arguments)]
    fn convert_b32_list_to_packed_tensor(
        &mut self,
        data: Vec<Value>,
        target_ty: TypeId,
        bits: u8,
        signed: bool,
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let shape = lista_to_tensor_shape(target_ty, self.types, data.len());
        let dims: Option<Vec<u64>> = shape.iter().map(|dim| u64::try_from(*dim).ok()).collect();
        let words: Option<Vec<u32>> = data
            .iter()
            .map(|cell| bits_pattern(cell).and_then(|pattern| u32::try_from(pattern).ok()))
            .collect();
        let storage = dims
            .zip(words)
            .and_then(|(dims, words)| DenseStorage::packed_from_words(bits, signed, &dims, words));
        let Some(storage) = storage else {
            return self.recover_or_fail(
                recovery,
                span,
                trap_text::conversion_failed("lista", "tensor"),
            );
        };
        let tensor = TensorValue::try_contiguous_typed(storage, shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor shape has unrepresentable strides")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(tensor))))
    }

    /// Whether `ty` resolves to `lista<b32>` (aliases looked through): the whole-word
    /// image of a packed tensor conversion.
    fn source_is_b32_list(&self, ty: TypeId) -> bool {
        let Type::Array(element) = self.types.get(self.resolve_conversion_target(ty)) else {
            return false;
        };
        matches!(
            self.types.get(self.resolve_conversion_target(*element)),
            Type::Bits(BitsWidth::B32)
        )
    }

    /// `matrix<E, [R, C]> ↦ tensor<E2, S>` and `vector<E, size N> ↦ tensor<E2, S>`:
    /// the row-major cells or lanes become the tensor's flat data, with any
    /// declared element conversion applied. A literal target shape must match
    /// the cell count; a mismatch takes the recovery instead of building a
    /// tensor of the wrong shape, as for `lista ↦ tensor`.
    ///
    /// Conversion precedes shape checking and has no element-level fallback. A nonliteral shape
    /// infers one flat dimension. Element and construction errors propagate directly.
    #[allow(clippy::too_many_arguments)]
    fn convert_register_to_tensor(
        &mut self,
        cells: &[Value],
        source_ty: TypeId,
        target_ty: TypeId,
        element: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        recovery: Option<&MirOperand>,
        mismatch_message: &str,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let data = self.convert_array_elements(cells, source_ty, element, struct_defaults, span)?;
        if let Some(ListToTensorShape::Literal(dims)) =
            resolve_list_to_tensor_shape(target_ty, self.types)
        {
            let expected = dims.iter().try_fold(1usize, |count, dim| {
                usize::try_from(*dim)
                    .ok()
                    .and_then(|extent| count.checked_mul(extent))
            });
            if expected != Some(data.len()) {
                return self.recover_or_fail(recovery, span, mismatch_message);
            }
        }
        let shape = lista_to_tensor_shape(target_ty, self.types, data.len());
        crate::runtime::tensor_value_typed(self.types, data, Some(element), shape, span)
    }

    /// Select map keys or values by semantic equality with the target list element type.
    ///
    /// Keys win when both source types match. No element coercion occurs, and this helper uses
    /// hash iteration order; the caller shuffles the snapshot before exposing a list. A source
    /// not directly typed as a map, or a target matching neither side, returns an internal error.
    fn map_to_array(
        &self,
        map: &handroll::FxHashMap<MapKey, Value>,
        source_ty: radix_types::TypeId,
        element: radix_types::TypeId,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        if let Some((key_ty, value_ty)) = self.map_key_and_value_types(source_ty) {
            if self.types.equals(key_ty, element) {
                return Ok(map
                    .keys()
                    .map(|key| self.restore_key_carrier(key.to_value(), key_ty))
                    .collect());
            }
            if self.types.equals(value_ty, element) {
                return Ok(map.values().cloned().collect());
            }
        }
        Err(super::internal_with_legacy_issue(
            span,
            format!(
                "unsupported map to list element target {:?}",
                self.types.get(element)
            ),
            radix_mir_values::runner_issue(&format!(
                "unsupported_tabula_to_lista_element_target_{:?}",
                self.types.get(element)
            )),
        ))
    }

    /// Extract a struct using validation-context field metadata and conversion-site defaults.
    ///
    /// A same-definition struct preserves its cell. A map is read by wire field keys, ignores
    /// extra keys, and produces a new symbol-keyed struct cell. An alias-resolved JSON source
    /// selects JSON missing-field policy; other source types select value policy. `def_id` and
    /// symbols must belong to this runner's context. Field traversal follows metadata iteration
    /// order, not a promised declaration order. Even an empty target struct requires a field-map
    /// entry; an existing same-definition struct bypasses field extraction and default lookup.
    ///
    /// # Errors
    ///
    /// Wrong carriers, absent required fields, and field-conversion failures take whole-struct
    /// recovery or return conversion errors. Missing field metadata is internal; default operand
    /// evaluation errors propagate directly. An absent optional-field set means no optional fields.
    pub(crate) fn convert_to_struct(
        &mut self,
        value: Value,
        source_ty: TypeId,
        def_id: radix_hir::DefId,
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let missing_policy = if matches!(
            self.types.get(self.resolve_conversion_target(source_ty)),
            Type::Primitive(Primitive::Json)
        ) {
            MissingFieldPolicy::Json
        } else {
            MissingFieldPolicy::Zero
        };
        match value {
            Value::Struct(source_def, cell) if source_def == def_id => {
                Ok(Value::Struct(source_def, cell))
            }
            Value::Map(cell) => {
                let input = cell.borrow().clone();
                self.extract_struct_from_map(
                    def_id,
                    &input,
                    recovery,
                    struct_defaults,
                    span,
                    missing_policy,
                )
            }
            _ => self.recover_or_fail(recovery, span, trap_text::VALOR_TO_GENUS_CONVERSION_FAILED),
        }
    }

    /// Extract declared fields, selecting static or dynamic field conversion from source policy.
    ///
    /// Explicit nil in an optional field is retained, not replaced by its default. For absent
    /// fields, declared default operands win, then optional nil or policy-specific zero/empty
    /// defaults. Defaults are inserted as evaluated, without a second target conversion.
    /// Recovery replaces the whole struct; no partial output escapes on failure, but earlier
    /// operand/callback effects are not undone.
    fn extract_struct_from_map(
        &mut self,
        def_id: radix_hir::DefId,
        input: &handroll::FxHashMap<MapKey, Value>,
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
        missing_policy: MissingFieldPolicy,
    ) -> Result<Value, RunnerError> {
        let Some(fields) = self.context.struct_fields.get(&def_id) else {
            return Err(super::internal_with_legacy_issue(
                span,
                "record conversion is missing field metadata",
                "runner_genus_conversion_is_missing_field_metadata".to_owned(),
            ));
        };
        let fields = fields
            .iter()
            .map(|(name, ty)| (*name, ty.semantic_id()))
            .collect::<Vec<_>>();
        let optional = self
            .context
            .optional_struct_fields
            .get(&def_id)
            .cloned()
            .unwrap_or_default();
        let mut out = handroll::FxHashMap::default();
        for (name, ty) in fields {
            let key = MapKey::Str(self.struct_wire_field_key(def_id, name));
            let converted = match input.get(&key).cloned() {
                Some(Value::Nil) if optional.contains(&name) => Value::Nil,
                Some(field_value) => {
                    let converted = self.convert_struct_field_value(
                        field_value,
                        ty,
                        struct_defaults,
                        span,
                        missing_policy,
                    );
                    match converted {
                        Ok(value) => value,
                        Err(_) => {
                            return self.recover_or_fail(
                                recovery,
                                span,
                                trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
                            );
                        }
                    }
                }
                None if optional.contains(&name) => self
                    .eval_struct_default(def_id, name, struct_defaults, span)?
                    .unwrap_or(Value::Nil),
                None => match self.eval_struct_default(def_id, name, struct_defaults, span)? {
                    Some(default) => default,
                    None => match self.missing_struct_field_default(ty, missing_policy) {
                        Some(default) => default,
                        None => {
                            return self.recover_or_fail(
                                recovery,
                                span,
                                trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
                            );
                        }
                    },
                },
            };
            out.insert(name, converted);
        }
        Ok(Value::Struct(def_id, Rc::new(RefCell::new(out))))
    }

    /// Extract every present field dynamically, retaining the origin policy at all nesting depths.
    ///
    /// Unlike `extract_struct_from_map`, this has no local recovery operand. It returns a field
    /// failure to the enclosing conversion boundary; declared defaults and optional nil still
    /// precede missing-field policy, and extra input keys remain ignored.
    fn extract_struct_from_dynamic_map(
        &mut self,
        def_id: radix_hir::DefId,
        input: &handroll::FxHashMap<MapKey, Value>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
        missing_policy: MissingFieldPolicy,
    ) -> Result<Value, RunnerError> {
        let Some(fields) = self.context.struct_fields.get(&def_id) else {
            return Err(super::internal_with_legacy_issue(
                span,
                "record conversion is missing field metadata",
                "runner_genus_conversion_is_missing_field_metadata".to_owned(),
            ));
        };
        let fields = fields
            .iter()
            .map(|(name, ty)| (*name, ty.semantic_id()))
            .collect::<Vec<_>>();
        let optional = self
            .context
            .optional_struct_fields
            .get(&def_id)
            .cloned()
            .unwrap_or_default();
        let mut out = FxHashMap::default();
        for (name, ty) in fields {
            let key = self.struct_wire_field_key(def_id, name);
            let key = MapKey::Str(key);
            let converted = match input.get(&key).cloned() {
                Some(Value::Nil) if optional.contains(&name) => Value::Nil,
                Some(field_value) => {
                    match self.extract_dynamic_value_for_type(
                        field_value,
                        ty,
                        struct_defaults,
                        span,
                        missing_policy,
                    ) {
                        Ok(value) => value,
                        Err(_) => {
                            return Err(RunnerError::conversion(
                                span,
                                trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
                            ));
                        }
                    }
                }
                None if optional.contains(&name) => self
                    .eval_struct_default(def_id, name, struct_defaults, span)?
                    .unwrap_or(Value::Nil),
                None => match self.eval_struct_default(def_id, name, struct_defaults, span)? {
                    Some(default) => default,
                    None => match self.missing_struct_field_default(ty, missing_policy) {
                        Some(default) => default,
                        None => {
                            return Err(RunnerError::conversion(
                                span,
                                trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
                            ));
                        }
                    },
                },
            };
            out.insert(name, converted);
        }
        Ok(Value::Struct(def_id, Rc::new(RefCell::new(out))))
    }

    /// Return a struct field's configured JSON/wire key, or its interned name when none is set.
    ///
    /// `def_id` and `name` must use this context's identities. An override may be an empty string;
    /// absence, not emptiness, selects the interner fallback. No input map is inspected or changed.
    pub(crate) fn struct_wire_field_key(&self, def_id: radix_hir::DefId, name: Symbol) -> String {
        self.context
            .json_struct_field_keys
            .get(&def_id)
            .and_then(|fields| fields.get(&name))
            .cloned()
            .unwrap_or_else(|| self.interner.resolve(name).to_owned())
    }

    /// Convert a statically interpreted field with its target also used as the source type.
    /// This intentionally uses no hints or local recovery and passes nested defaults through.
    fn convert_to_struct_field(
        &mut self,
        value: Value,
        target: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        self.convert_to_target(value, target, target, &[], None, struct_defaults, span)
    }

    /// Preserve JSON-origin extraction at field boundaries instead of applying static coercions.
    ///
    /// Recursive JSON lists, maps, and structs must keep required-field checks at every depth.
    /// value policy instead uses the static field row, which may parse or truncate scalars.
    /// Neither path supplies a field-local fallback; the enclosing struct handles failure.
    fn convert_struct_field_value(
        &mut self,
        value: Value,
        target: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
        missing_policy: MissingFieldPolicy,
    ) -> Result<Value, RunnerError> {
        match missing_policy {
            MissingFieldPolicy::Json => self.extract_dynamic_value_for_type(
                value,
                target,
                struct_defaults,
                span,
                missing_policy,
            ),
            MissingFieldPolicy::Zero => {
                self.convert_to_struct_field(value, target, struct_defaults, span)
            }
        }
    }

    /// Extract a typed value from dynamic carriers without general static parse/truncation rules.
    ///
    /// Target aliases are peeled. Accepted scalar carriers are target-specific: for example,
    /// integer does not parse strings, float can widen integers, and instans accepts its own
    /// carrier, RFC3339 text, or an integer epoch. Arrays/maps/tensors recursively extract their
    /// elements using `missing_policy`; structs additionally consult context fields/defaults.
    /// Same-definition structs and unrestricted value can pass through with shared storage.
    /// Nullable target forms recognized by `TypeTable::nullable_inner` accept nil or recursively
    /// extract their nonnil payload; nil is not a universal successful extraction value.
    /// The tensor arm selects literal or flat-inferred shape but does not compare its extent
    /// product with the extracted element count, nor does `tensor_value_typed` do that check.
    /// A successful dynamic tensor extraction is therefore not a backing-count proof.
    ///
    /// # Errors
    ///
    /// Incompatible supported carriers normally return conversion errors. Unsupported target
    /// forms, absent metadata, nontext map keys, some invalid instant sources, and delegated
    /// codec/construction failures can return internal or other errors. There is no recovery
    /// operand here: callers choose whether to recover the enclosing conversion.
    pub(crate) fn extract_dynamic_value_for_type(
        &mut self,
        value: Value,
        target: TypeId,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
        missing_policy: MissingFieldPolicy,
    ) -> Result<Value, RunnerError> {
        // Nullable fields use the same nil carrier whether their semantic
        // type is an Option, a nullable union, or an alias of either. Decode
        // present payloads through the ordinary dynamic rules so invalid
        // values still fail at this boundary.
        if let Some(inner) = self.types.nullable_inner(target) {
            return match value {
                Value::Nil => Ok(Value::Nil),
                value => self.extract_dynamic_value_for_type(
                    value,
                    inner,
                    struct_defaults,
                    span,
                    missing_policy,
                ),
            };
        }
        // An alias target decodes as the type it names, the same resolution
        // the static `↦` path applies before it reads its target row.
        let target = self.resolve_conversion_target(target);
        match self.types.get(target) {
            Type::Primitive(Primitive::None) => match value {
                Value::Nil => Ok(Value::Nil),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "nihil"),
                )),
            },
            Type::Primitive(Primitive::Bool) => match value {
                Value::Bool(value) => Ok(Value::Bool(value)),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "bivalens"),
                )),
            },
            // An unbounded target must accept every integer carrier without truncating it.
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => match value {
                Value::Int(_) | Value::UInt(_) | Value::BigInt(_) => Ok(value),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "numerus"),
                )),
            },
            Type::Primitive(Primitive::Int) => match value {
                Value::Int(value) => Ok(Value::Int(value)),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "numerus"),
                )),
            },
            // Dynamic extraction still checks bounded magnitude. Carrying an i64 does not
            // prove that it fits a narrow or unsigned destination.
            Type::SizedNumeric(Primitive::Int, width) => match value {
                Value::Int(value) if super::scalar::numerus_fits_width(value, *width) => {
                    Ok(Value::Int(value))
                }
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "numerus"),
                )),
            },
            // The unsized float rides the f64 carrier; a sized float
            // rounds at the slot exactly as the static `↦ fractus<W>` rows
            // do, so a decoded f32 field holds a binary32 value.
            Type::Primitive(Primitive::Float) => match value {
                Value::Float(value) => Ok(Value::Float(value)),
                Value::Int(value) => Ok(Value::Float(value as f64)),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "fractus"),
                )),
            },
            Type::SizedNumeric(Primitive::Float, width) => {
                super::scalar::extract_float_at_width(value, *width, span)
            }
            Type::Complex(_) => match value {
                Value::Complex(re, im) => {
                    let format = self
                        .types
                        .complex_float_format(target)
                        .ok_or_else(|| dynamic_extract_failed(span, "complex"))?;
                    let (re, im) = radix_types::complex_math::round_pair(re, im, format);
                    Ok(Value::Complex(re, im))
                }
                _ => Err(dynamic_extract_failed(span, "complex")),
            },
            Type::Primitive(Primitive::String) => match value {
                Value::Str(value) => Ok(Value::Str(value)),
                Value::Instant(value) => Ok(Value::Str(value.to_rfc3339().into())),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "textus"),
                )),
            },
            // Authored bytes box as a numeric list; native hosts may supply
            // opaque bytes. Both carriers must extract without text coercion.
            Type::Primitive(Primitive::Bytes) => match value {
                Value::Bytes(_) | Value::Array(_) => self.convert_to_octeti(value, span),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "list<b8>"),
                )),
            },
            Type::Primitive(Primitive::Ascii) => match value {
                Value::Ascii(b) => Ok(Value::Ascii(b)),
                Value::Str(value) if value.is_ascii() => Ok(Value::Str(value)),
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::conversion_failed("valor", "ascii"),
                )),
            },
            Type::Primitive(Primitive::Value) => Ok(value),
            Type::Primitive(Primitive::Json) => {
                self.require_json_value(&value, span)?;
                Ok(value)
            }
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
                let precision = instans_precision(self.types.get(target));
                let instans = match &value {
                    Value::Instant(v) => Some(v.ad_praecisionem(precision)),
                    Value::Str(text) => Instans::from_rfc3339(text, precision),
                    Value::Int(epoch) => Some(Instans::from_epoch_integer(*epoch, precision)),
                    other => {
                        return Err(super::internal_with_legacy_issue(
                            span,
                            format!("unsupported value to instant source {other:?}"),
                            radix_mir_values::runner_issue(&format!(
                                "unsupported_valor_to_instans_source_{other:?}"
                            )),
                        ));
                    }
                };
                instans.map(Value::Instant).ok_or_else(|| {
                    RunnerError::conversion(span, trap_text::VALOR_TO_INSTANS_CONVERSION_FAILED)
                })
            }
            // Dynamic bits extraction checks magnitude rather than reinterpreting negative
            // integers; otherwise malformed host data could silently enter a narrow bits cell.
            Type::Bits(width) => {
                let pattern = match value {
                    Value::UInt(pattern) => pattern,
                    Value::Int(value) if value >= 0 => value.cast_unsigned(),
                    _ => {
                        return Err(RunnerError::conversion(
                            span,
                            trap_text::conversion_failed("valor", "bits"),
                        ));
                    }
                };
                if !bits_pattern_fits_width(pattern, *width) {
                    return Err(RunnerError::conversion(
                        span,
                        trap_text::conversion_failed("valor", "bits"),
                    ));
                }
                Ok(Value::UInt(pattern))
            }
            Type::Array(element) => {
                // Normalize opaque host bytes to the language-visible unsigned byte list.
                if matches!(value, Value::Bytes(_))
                    && matches!(
                        self.types.get(self.resolve_conversion_target(*element)),
                        Type::Bits(radix_types::BitsWidth::B8)
                    )
                {
                    return Ok(super::octeti_into_bits_list(value));
                }
                let raw = match value {
                    Value::Array(items) => items.borrow().clone(),
                    Value::ComplexList(cell) => cell.borrow().to_values(),
                    _ => {
                        return Err(RunnerError::conversion(
                            span,
                            trap_text::conversion_failed("valor", "lista"),
                        ));
                    }
                };
                let converted = raw
                    .into_iter()
                    .map(|item| {
                        self.extract_dynamic_value_for_type(
                            item,
                            *element,
                            struct_defaults,
                            span,
                            missing_policy,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.list_value_for_element(*element, converted, span)
            }
            Type::Map(key, value_ty) => {
                self.require_textus_map_key(*key, span)?;
                let Value::Map(items) = value else {
                    return Err(RunnerError::conversion(
                        span,
                        trap_text::conversion_failed("valor", "tabula"),
                    ));
                };
                let mut out = FxHashMap::default();
                for (key, item) in items.borrow().iter() {
                    let MapKey::Str(key) = key else {
                        return Err(super::internal_with_legacy_issue(
                            span,
                            "value to map extraction requires text keys",
                            "runner_valor_to_tabula_extraction_requires_textus_keys".to_owned(),
                        ));
                    };
                    out.insert(
                        MapKey::Str(key.clone()),
                        self.extract_dynamic_value_for_type(
                            item.clone(),
                            *value_ty,
                            struct_defaults,
                            span,
                            missing_policy,
                        )?,
                    );
                }
                Ok(Value::Map(Rc::new(RefCell::new(out))))
            }
            Type::Struct(def_id) => match value {
                Value::Struct(source_def, cell) if source_def == *def_id => {
                    Ok(Value::Struct(source_def, cell))
                }
                Value::Map(cell) => {
                    let input = cell.borrow().clone();
                    self.extract_struct_from_dynamic_map(
                        *def_id,
                        &input,
                        struct_defaults,
                        span,
                        missing_policy,
                    )
                }
                _ => Err(RunnerError::conversion(
                    span,
                    trap_text::VALOR_TO_GENUS_CONVERSION_FAILED,
                )),
            },
            Type::Tensor(element, _) => {
                let raw = match value {
                    Value::Array(items) => items.borrow().clone(),
                    Value::ComplexList(cell) => cell.borrow().to_values(),
                    _ => {
                        return Err(dynamic_extract_failed(span, "tensor"));
                    }
                };
                let data = raw
                    .into_iter()
                    .map(|item| {
                        self.extract_dynamic_value_for_type(
                            item,
                            *element,
                            struct_defaults,
                            span,
                            missing_policy,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let shape = lista_to_tensor_shape(target, self.types, data.len());
                crate::runtime::tensor_value_typed(self.types, data, Some(*element), shape, span)
            }
            other => Err(super::internal_with_legacy_issue(
                span,
                format!("unsupported value extraction target {other:?}"),
                radix_mir_values::runner_issue(&format!(
                    "unsupported_valor_extraction_target_{other:?}"
                )),
            )),
        }
    }

    /// Find this conversion site's first matching struct/field default and evaluate its operand.
    ///
    /// `Ok(None)` means no operand was supplied, not that its value is nil. Evaluation errors
    /// propagate; a declared default is not replaced with an implicit zero after failure.
    /// This reads a normal operand, not a detached recovery region. Lowering must already have
    /// prepared any computation needed to make that operand readable in the current frame.
    fn eval_struct_default(
        &mut self,
        def_id: radix_hir::DefId,
        field: Symbol,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let Some(defaults) = struct_defaults
            .iter()
            .find(|defaults| defaults.def_id == def_id)
        else {
            return Ok(None);
        };
        let Some(default) = defaults.fields.iter().find(|default| default.name == field) else {
            return Ok(None);
        };
        self.eval_named_default(default, span).map(Some)
    }

    /// Read a declared default in the active frame, preserving ordinary operand errors.
    fn eval_named_default(
        &mut self,
        default: &MirNamedOperand,
        span: Span,
    ) -> Result<Value, RunnerError> {
        self.eval_operand(&default.value, span)
    }

    /// Synthesize a fresh empty/zero value only for the direct target forms listed below.
    ///
    /// JSON policy supplies only nil/nullable nil, resolving aliases first. Value policy
    /// also admits selected direct scalar and collection zeros. `None` means the field is
    /// required without a declared default; it is distinct from `Some(Value::Nil)`.
    fn missing_struct_field_default(
        &self,
        target: TypeId,
        missing_policy: MissingFieldPolicy,
    ) -> Option<Value> {
        let nullable = match missing_policy {
            MissingFieldPolicy::Json => {
                self.types.nullable_inner(target).is_some()
                    || matches!(
                        self.types.get(self.resolve_conversion_target(target)),
                        Type::Primitive(Primitive::None)
                    )
            }
            MissingFieldPolicy::Zero => matches!(
                self.types.get(target),
                Type::Primitive(Primitive::None) | Type::Option(_)
            ),
        };
        if nullable {
            return Some(Value::Nil);
        }
        if matches!(missing_policy, MissingFieldPolicy::Json) {
            return None;
        }
        match self.types.get(target) {
            Type::Primitive(Primitive::Bool) => Some(Value::Bool(false)),
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
                Some(Value::Int(0))
            }
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                Some(Value::Float(0.0))
            }
            Type::Primitive(Primitive::String | Primitive::Ascii) => {
                Some(Value::Str(String::new().into()))
            }
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
                Some(Value::Bytes(Vec::new().into()))
            }
            Type::Array(element) => {
                if let Some(format) = self.packed_complex_element_format(*element)
                    && let Some(cell) =
                        radix_mir_values::dense::ComplexListCell::from_le_bytes(format, &[])
                {
                    return Some(Value::ComplexList(Rc::new(RefCell::new(cell))));
                }
                Some(Value::Array(Rc::new(RefCell::new(Vec::new()))))
            }
            Type::Map(_, _) => Some(Value::Map(Rc::new(RefCell::new(
                handroll::FxHashMap::default(),
            )))),
            Type::Ledger(_, _) => Some(Value::Ledger(Rc::new(RefCell::new(
                crate::value::LedgerValue::default(),
            )))),
            Type::Set(_) => Some(Value::Set(Rc::new(RefCell::new(
                handroll::FxHashSet::default(),
            )))),
            _ => None,
        }
    }

    /// Evaluate a conversion fallback lazily, or return a conversion error when it is absent.
    ///
    /// The caller invokes this only at the chosen failure boundary. `Some` delegates to
    /// `Runner::eval_recovery`, which may execute a recovery region with host effects; the result
    /// is returned without reconversion or validation here. `None` uses `message` and `span`.
    /// Calling this does not undo earlier item conversions, consumed replies, or host effects;
    /// the caller must not treat recovery as a transaction rollback.
    ///
    /// # Errors
    ///
    /// Without recovery, returns `RunnerError::conversion`. With recovery, propagates operand
    /// or recovery-region execution errors, including missing-frame/region failures.
    pub(crate) fn recover_or_fail(
        &mut self,
        recovery: Option<&MirOperand>,
        span: Span,
        message: impl Into<String>,
    ) -> Result<Value, RunnerError> {
        if let Some(recovery) = recovery {
            self.eval_recovery(recovery, span)
        } else {
            Err(RunnerError::conversion(span, message))
        }
    }

    /// `recover_or_fail` for a conversion whose declared built-in fault
    /// identity (`ConversionTrap::fault_identity`, the `runtime/faults.fab`
    /// pair) the structured record carries alongside the unchanged prose.
    /// The caught value and the uncaught report are byte-identical to the
    /// plain-text path; only the failure's facts gain the identity.
    pub(crate) fn recover_or_fail_conversion(
        &mut self,
        recovery: Option<&MirOperand>,
        span: Span,
        trap: &ConversionTrap,
    ) -> Result<Value, RunnerError> {
        if let Some(recovery) = recovery {
            self.eval_recovery(recovery, span)
        } else {
            Err(RunnerError::conversion(span, trap.text()).with_conversion_fault_identity(trap))
        }
    }
}

/// Whether an unsigned `bN` pattern fits `width` (`>= 64` bits holds any `u64`).
fn bits_pattern_fits_width(pattern: u64, width: radix_types::BitsWidth) -> bool {
    width.bits() >= 64 || pattern < (1u64 << width.bits())
}

/// Preserve literal dense-tensor extents, otherwise infer one dimension from the flat count.
///
/// This does not validate count agreement. Static list/register entry points check it separately;
/// dynamic extraction does not. Sparse targets are not recognized by the shared shape resolver.
fn lista_to_tensor_shape(target_ty: TypeId, types: &TypeTable, flat_len: usize) -> Vec<i64> {
    match resolve_list_to_tensor_shape(target_ty, types) {
        Some(ListToTensorShape::Literal(dims)) => dims,
        Some(ListToTensorShape::InferOneD) | None => vec![flat_len as i64],
    }
}

/// Build the conversion failure reported when dynamic extraction rejects a carrier for `target`.
fn dynamic_extract_failed(span: Span, target: &str) -> RunnerError {
    RunnerError::conversion(span, trap_text::conversion_failed("valor", target))
}
