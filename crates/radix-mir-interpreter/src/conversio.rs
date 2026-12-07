//! Target-directed runtime conversion of interpreter values.
//!
//! `runtime.rs` evaluates the source operand, handles nil recovery and implicit stores, and
//! selects runtime conversion rather than cast or proven narrowing. This module then dispatches
//! by `MirConversion`'s semantic source and target types, not just by the `Value` carrier. The
//! runner's type table, interner, validation metadata, and any active-frame default/recovery
//! operands must belong to the same MIR program. Target aliases must be acyclic; the dispatcher
//! resolves them but does not uniformly resolve source aliases in every child row. Values must
//! agree with their declared source representation, and shared cells must be available to borrow.
//!
//! Results are runtime `Value`s, sometimes in freshly allocated collection cells and sometimes
//! sharing an existing cell. `aggregate` owns collection and dynamic extraction, `scalar` owns
//! scalar checks, `bits_list` owns bit-list codecs, and `inf` owns unbounded-integer input rows.
//! Byte/tensor and bounded scalar byte conversions live in the other child modules.
//!
//! Recoverable failures evaluate an optional fallback through the runner; absence of a fallback
//! produces a conversion error. Unsupported targets and broken carrier/metadata assumptions can
//! instead return unsupported or internal errors without recovery. Errors carry the supplied
//! source span; they are returned, not rendered here. Conversion may consume conversation replies
//! through `sermo.rs`; tensor reads can invoke custom edge callbacks, and recovery may execute MIR
//! with host effects. Those effects are not rolled back on a later conversion failure. This
//! dispatcher itself does not open files or launch processes, and success does not promise a deep
//! copy of the source. Destination writes and their storage policy remain in `lib.rs`/`store.rs`.

use super::regex_program::RegexProgram;
use super::value::{
    MapKey, MatrixValue, SermoValue, Value, decimal_scale_factor, float_to_numerus_width,
    float_truncation_fits_width, int_width_range, modular_word_float_result, modular_word_result,
    saturating_word_result, trapping_float_store_fails,
};
use super::{Runner, RunnerError};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Span, Symbol};
use radix_mir::list_tensor_conversion::{ListToTensorShape, resolve_list_to_tensor_shape};
use radix_mir::{MirConversion, MirNamedOperand, MirOperand, MirStructFieldDefaults};
use radix_runtime_contract::instans::{Instans, InstansPraecisio};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{
    BitsWidth, FloatPolicy, InstansPrecision, NumericWidth, Primitive, Type, TypeId, TypeTable,
};
use std::cell::RefCell;
use std::rc::Rc;

mod aggregate;
mod bits_list;
mod complex;
mod inf;
mod littera;
mod octeti_tensor;
mod rounding;
mod scalar;
mod scalar_octeti;

pub(crate) use radix_mir_values::MissingFieldPolicy;

// The historical issue slug is machine-readable identity, not user-facing prose.
fn internal_with_legacy_issue(
    span: Span,
    message: impl Into<String>,
    issue: String,
) -> RunnerError {
    let mut error = RunnerError::internal(span, message);
    error.issue = issue;
    error
}

impl<H: super::Host + ?Sized> Runner<'_, H> {
    /// Normalize a value whose MIR type has decimal width using the matching type table.
    ///
    /// Nondecimal values and exact `Value::Dec` intermediates pass through unchanged; other
    /// decimal carriers go through scalar conversion with no hints or fallback. Exact
    /// intermediates remain exact until storage applies the slot's representation policy.
    ///
    /// # Errors
    ///
    /// Propagates decimal-conversion errors, including unsupported carriers and range failures.
    pub(crate) fn normalize_decimal_value(
        &mut self,
        value: Value,
        ty: TypeId,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // PERF: the prepared width cache answers the common non-decimal case
        // with one dense read; the live walk ran on every expression.
        let Some(width) = self
            .prepared
            .width_facts
            .effective(self.types, ty)
            .filter(|width| width.is_decimal())
        else {
            return Ok(value);
        };
        // Rounding here would lose precision before the destination slot applies its policy.
        if matches!(value, Value::Dec(..) | Value::DecWide(..)) {
            return Ok(value);
        }
        self.convert_to_numerus_from(value, ty, &[], width, None, span)
    }

    /// Convert an already evaluated source according to a runtime conversion's typed payload.
    ///
    /// `conversion` supplies types, interned hints, per-struct defaults, and optional recovery.
    /// `value` must have the declared source representation; it is not evaluated again. This
    /// bypasses the outer evaluator's nil/store/flavor handling; callers must select the runtime
    /// path first. An empty defaults slice means no declared defaults at this site. Hints apply
    /// to the selected outer row: recursive element conversion generally receives empty hints.
    /// The returned carrier is not written to the conversion's destination by this method.
    ///
    /// # Errors
    ///
    /// Returns row-specific conversion, unsupported, or internal errors. A fallback is evaluated
    /// only on paths that explicitly request recovery; errors from that evaluation propagate.
    /// A recovery value is returned as supplied, without retrying conversion. Conversation or
    /// tensor materialization may already have effects even when this method returns an error.
    pub(crate) fn eval_runtime_convert(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        self.convert_to_target(
            value,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
            &conversion.params,
            conversion.recovery.as_ref(),
            &conversion.struct_defaults,
            span,
        )
    }

    /// A standalone cast materializes in logical order, including strided tensor views.
    pub(crate) fn eval_shaped_element_conversion(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        use radix_types::shaped_conversion::{ShapedFamily, parts};
        let source = conversion.source_ty.semantic_id();
        let target = conversion.target_ty.semantic_id();
        let (Some((family, from, _)), Some((target_family, to, _))) =
            (parts(self.types, source), parts(self.types, target))
        else {
            return Err(RunnerError::internal(span, "unshaped element conversion"));
        };
        if family != target_family {
            return Err(RunnerError::internal(
                span,
                "element conversion changes family",
            ));
        }
        let mut convert = |items: Vec<Value>| -> Result<Vec<Value>, RunnerError> {
            items
                .into_iter()
                .map(|item| {
                    self.convert_to_target(
                        item,
                        from,
                        to,
                        &conversion.params,
                        conversion.recovery.as_ref(),
                        &[],
                        span,
                    )
                })
                .collect()
        };
        match (family, value) {
            (ShapedFamily::Tensor, Value::Tensor(cell)) => self.convert_tensor_elements(
                &cell,
                source,
                self.resolve_conversion_target(target),
                &conversion.params,
                conversion.recovery.as_ref(),
                &[],
                span,
            ),
            (ShapedFamily::Vector, Value::Vector(cell)) => {
                let items = convert(cell.borrow().clone())?;
                Ok(Value::Vector(Rc::new(RefCell::new(items))))
            }
            (ShapedFamily::Matrix, Value::Matrix(cell)) => {
                let MatrixValue {
                    rows,
                    columns,
                    data,
                } = cell.borrow().clone();
                let data = convert(data)?;
                Ok(Value::Matrix(Rc::new(RefCell::new(MatrixValue {
                    rows,
                    columns,
                    data,
                }))))
            }
            _ => Err(RunnerError::internal(
                span,
                "shaped conversion source carrier mismatch",
            )),
        }
    }

    /// Convert a byte source to a tensor using already evaluated runtime extents.
    ///
    /// `shape` is the second runtime operand decoded by `runtime.rs`, not a shape inferred from
    /// byte count. The source must be `Value::Bytes` or an array typed as `lista<b8>`; aliases
    /// are resolved when recognizing that list and the tensor target. The child codec prefers
    /// literal target dimensions when available, otherwise it uses `shape`. Extent/count checks
    /// and endian decoding belong to `octeti_tensor`.
    ///
    /// # Errors
    ///
    /// A nonbyte carrier or invalid list element is an internal error. Tensor decoding returns
    /// its own conversion/shape errors and uses the conversion's recovery where supported.
    pub(crate) fn eval_runtime_convert_shaped(
        &mut self,
        conversion: &MirConversion,
        value: Value,
        shape: Vec<i64>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let bytes = match value {
            Value::Bytes(bytes) => Rc::unwrap_or_clone(bytes),
            Value::Array(cell) if self.is_bytes_list_type(conversion.source_ty.semantic_id()) => {
                bytes_of_list(&cell.borrow(), span)?
            }
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("conversion shape operand on a non-byte source: {other:?}"),
                ));
            }
        };
        let target_ty = self.resolve_conversion_target(conversion.target_ty.semantic_id());
        self.convert_octeti_to_tensor(
            bytes,
            target_ty,
            Some(shape),
            &conversion.params,
            conversion.recovery.as_ref(),
            span,
        )
    }

    /// Select a conversion row after resolving target aliases.
    ///
    /// Dynamic extraction must precede static coercion: a boxed string must not acquire the
    /// numeric parse semantics of a statically typed string. Bit reinterpretation and width/text
    /// codecs likewise precede ordinary array conversion. Child rows decide recovery policy.
    /// The static dispatcher then handles byte-carrier normalization and the target-family match.
    /// A source `valor` converted to `valor` deliberately skips extraction so it can preserve its
    /// existing carrier and sharing. Target aliases are resolved, but dynamic-source recognition
    /// itself checks the direct source type only.
    ///
    /// Recursive calls receive the same struct-default table; empty hints and absent recovery
    /// at an element boundary prevent an outer byte-order hint or fallback from being treated
    /// as an independent conversion instruction for every element.
    #[allow(clippy::too_many_arguments)]
    fn convert_to_target(
        &mut self,
        value: Value,
        source_ty: TypeId,
        target_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let target_ty = self.resolve_conversion_target(target_ty);
        let target = self.types.get(target_ty).clone();
        if self.is_dynamic_source(source_ty) && !matches!(target, Type::Primitive(Primitive::Value))
        {
            // A `valor`/`ignotum` source extracts dynamically with the
            // `valor` field policy. The stricter JSON missing-field policy is
            // owned by a JSON source, never by a target: `valor ↦ json` takes
            // `require_json_value`, which consults no policy, and a `json`
            // source reaches its struct extraction through `convert_to_struct`,
            // which selects the JSON policy from the source type.
            return match self.extract_dynamic_value_for_type(
                value,
                target_ty,
                struct_defaults,
                span,
                MissingFieldPolicy::Zero,
            ) {
                Ok(value) => Ok(value),
                Err(_) => self.recover_or_fail(recovery, span, dynamic_conversion_error(&target)),
            };
        }
        // Bit reinterpretation must keep the pattern rather than take a numeric cast.
        if let Some(reinterpreted) = self.reinterpret_bits(&value, source_ty, &target, span)? {
            return Ok(reinterpreted);
        }
        // Complex scalar casts and `via le|be` byte codecs.
        if let Some(converted) =
            self.convert_complex(&value, source_ty, target_ty, params, recovery, span)
        {
            return converted;
        }
        // Width-changing bit lists regroup bytes; element-wise numeric conversion is wrong.
        if let Some(converted) =
            self.convert_bits_list_width(&value, source_ty, &target, params, recovery, span)
        {
            return converted;
        }
        // Text codecs consume code units, not the decimal display of list elements.
        if matches!(target, Type::Primitive(Primitive::String))
            && let Some(width) = self.bits_text_width(source_ty)
        {
            return self.convert_bits_list_to_textus(&value, width, recovery, span);
        }
        if let (Type::Array(elem), Value::Str(text)) = (&target, &value)
            && let Some(width) = self.bits_text_element_width(*elem)
        {
            return Ok(Self::convert_textus_to_bits_list(text, width));
        }
        // A `lista<b8>` value read as a number or as ascii (`bytes ↦ u16 via
        // le`, `bytes ↦ inf via be`) takes the byte rows: gather the patterns
        // into the byte carrier those rows decode.
        let value = match &value {
            Value::Array(cell)
                if matches!(
                    target,
                    Type::Primitive(Primitive::Int | Primitive::Float | Primitive::Ascii)
                        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                ) && self.is_bytes_list_type(source_ty) =>
            {
                cell.borrow()
                    .iter()
                    .map(|item| bits_pattern(item).and_then(|p| u8::try_from(p).ok()))
                    .collect::<Option<Vec<u8>>>()
                    .map_or_else(|| value.clone(), |bytes| Value::Bytes(bytes.into()))
            }
            _ => value,
        };
        // Byte-producing rows use an opaque carrier internally. Normalize it to the target
        // list representation only after decoding the reply, integer, tensor, or text source.
        if let Type::Array(elem) = &target
            && !matches!(value, Value::Array(_))
            && matches!(
                self.types.get(self.resolve_conversion_target(*elem)),
                Type::Bits(BitsWidth::B8)
            )
        {
            let bytes = self.convert_to_octeti_from(value, source_ty, params, span)?;
            return Ok(octeti_into_bits_list(bytes));
        }
        match &target {
            Type::Primitive(Primitive::String) => {
                self.convert_to_textus(value, source_ty, recovery, span)
            }
            Type::Primitive(Primitive::Void) => self.convert_to_vacuum(value, span),
            Type::Primitive(Primitive::Decimal) => self.convert_to_numerus_from(
                value,
                source_ty,
                params,
                NumericWidth::D64,
                recovery,
                span,
            ),
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
                // The declared width controls range checks; the shared i64 carrier alone
                // cannot distinguish a narrow slot. Unsized integer uses i64.
                // Character carriers need digit/code-point conversion, not string parsing.
                // Multi-letter ASCII remains a string and takes the whole-string parse row.
                if matches!(
                    self.types.get(source_ty),
                    Type::Primitive(Primitive::Char | Primitive::Ascii) | Type::BoundedAscii { .. }
                ) && let Some(ch) = littera::littera_value(&value)
                {
                    return self.convert_littera_to_numerus(ch, params, recovery, span);
                }
                let width = match &target {
                    Type::SizedNumeric(_, width) => *width,
                    _ => NumericWidth::I64,
                };
                self.convert_to_numerus_from(value, source_ty, params, width, recovery, span)
            }
            Type::ModularWord(width) => {
                self.convert_to_modular_word(value, source_ty, *width, params, recovery, span)
            }
            Type::SaturatingWord(width) => {
                self.convert_to_saturating_word(value, source_ty, *width, params, recovery, span)
            }
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => self.convert_to_ranged_int(
                value,
                source_ty,
                *policy,
                *width,
                (*lo, *hi),
                params,
                recovery,
                span,
            ),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                let width = match &target {
                    Type::SizedNumeric(_, width) => *width,
                    _ => NumericWidth::F64,
                };
                self.convert_to_fractus_from(value, source_ty, params, width, recovery, span)
            }
            Type::Primitive(Primitive::Bool) => self.convert_to_bivalens(value, recovery, span),
            Type::Primitive(Primitive::Bytes) => {
                self.convert_to_octeti_from(value, source_ty, params, span)
            }
            // `uN ↦ bits[N]` and `bits[N] ↦ bits[N]` at one width keep the pattern
            // masked to `N` bits; bits live as unsigned cells (or nonnegative Magnus > 64 bits).
            Type::Bits(width) => {
                if width.is_wide() {
                    let Some(m) = crate::inf::to_magnus(&value) else {
                        return Err(RunnerError::not_yet(
                            span,
                            &format!("runtime conversio to bits from {value:?}"),
                        ));
                    };
                    let limbs =
                        handroll::wide_limbs::limbs_from_magnus_wrapping(&m, width.bits_u16());
                    if limbs.iter().skip(1).all(|&w| w == 0) {
                        Ok(Value::UInt(limbs.first().copied().unwrap_or(0)))
                    } else {
                        Ok(Value::BigInt(Rc::new(
                            handroll::wide_limbs::limbs_to_magnus_unsigned(
                                &limbs,
                                width.bits_u16(),
                            ),
                        )))
                    }
                } else {
                    match value {
                        Value::UInt(v) => Ok(Value::UInt(v & width.mask_u64())),
                        Value::Int(v) => Ok(Value::UInt(v.cast_unsigned() & width.mask_u64())),
                        Value::BigInt(m) => {
                            let limbs = handroll::wide_limbs::limbs_from_magnus_wrapping(
                                &m,
                                width.bits_u16(),
                            );
                            Ok(Value::UInt(limbs.first().copied().unwrap_or(0)))
                        }
                        other => Err(RunnerError::not_yet(
                            span,
                            &format!("runtime conversio to bits from {other:?}"),
                        )),
                    }
                }
            }
            Type::Primitive(Primitive::Ascii) => self.convert_to_ascii(value, recovery, span),
            Type::Primitive(Primitive::Char) => {
                self.convert_to_littera(value, params, recovery, span)
            }
            Type::BoundedAscii { capacity } => {
                if self.numerus_radix(params).is_some() {
                    self.convert_to_ascii_format_pack(value, *capacity, params, recovery, span)
                } else if matches!(value, Value::Str(_)) {
                    self.convert_ascii_to_bounded_ascii(value, *capacity, recovery, span)
                } else {
                    Err(RunnerError::not_yet(
                        span,
                        &format!("runtime conversio to {target:?}"),
                    ))
                }
            }
            Type::BoundedString { capacity } => {
                self.convert_to_bounded_textus(value, *capacity, recovery, span)
            }
            Type::BoundedBytes { capacity } => {
                if matches!(value, Value::Int(_) | Value::UInt(_) | Value::Float(_)) {
                    self.convert_scalar_to_bounded_octeti(value, source_ty, *capacity, params, span)
                } else {
                    self.convert_to_bounded_octeti(value, *capacity, recovery, span)
                }
            }
            Type::Primitive(Primitive::Regex) => self.convert_to_regex(value, recovery, span),
            Type::Primitive(Primitive::Json) => self.convert_to_json(value, recovery, span),
            Type::Primitive(Primitive::Value) => self.convert_to_valor(value, source_ty, span),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
                self.convert_to_instans(value, &target, recovery, span)
            }
            Type::Array(element) => {
                self.convert_to_array(value, source_ty, *element, recovery, struct_defaults, span)
            }
            Type::Matrix(_, _) => {
                self.convert_to_matrix(value, source_ty, target_ty, recovery, struct_defaults, span)
            }
            Type::Map(key, value_ty) => self.convert_to_map(
                value,
                source_ty,
                *key,
                *value_ty,
                recovery,
                struct_defaults,
                span,
            ),
            Type::Set(_) => self.convert_to_set(value, span),
            // `lista ↦ queue` / `lista ↦ stack` share the array carrier: queue
            // FIFO is list order and stack top is the last element, matching
            // how Append pushes at the end and RemoveLast pops it.
            Type::Queue(element) | Type::Stack(element) => {
                self.convert_to_queue_stack(value, source_ty, *element, struct_defaults, span)
            }
            Type::Cursor(_) | Type::Tensor(_, _) | Type::Sparse(_, _) => match value {
                // `octeti ↦ tensor<E, [shape]> via le|be`: faithful bulk
                // reinterpretation; the `via` hint rides in `params`.
                Value::Bytes(bytes) if matches!(target, Type::Tensor(_, _)) => self
                    .convert_octeti_to_tensor(
                        Rc::unwrap_or_clone(bytes),
                        target_ty,
                        None,
                        params,
                        recovery,
                        span,
                    ),
                // The same row over a `lista<b8>` value held as a list of
                // byte patterns rather than the opaque byte carrier.
                Value::Array(cell)
                    if matches!(target, Type::Tensor(_, _))
                        && self.is_bytes_list_type(source_ty) =>
                {
                    let bytes = bytes_of_list(&cell.borrow(), span)?;
                    self.convert_octeti_to_tensor(bytes, target_ty, None, params, recovery, span)
                }
                Value::Tensor(cell)
                    if matches!(target, Type::Tensor(_, _))
                        && self.tensor_needs_element_conversion(source_ty, target_ty, params) =>
                {
                    self.convert_tensor_elements(
                        &cell,
                        source_ty,
                        target_ty,
                        params,
                        None,
                        struct_defaults,
                        span,
                    )
                }
                value => self.convert_to_eager_sequence(
                    value,
                    source_ty,
                    target_ty,
                    struct_defaults,
                    recovery,
                    span,
                ),
            },
            Type::Struct(def_id) => {
                self.convert_to_struct(value, source_ty, *def_id, recovery, struct_defaults, span)
            }
            // Apply the float width before policy checks so trapping observes the stored
            // representation, including any overflow introduced by narrowing.
            Type::PolicyFloat(policy, width) => self
                .convert_to_policy_float(value, source_ty, *policy, *width, params, recovery, span),
            Type::BoundedArray { element, capacity } => self.convert_to_bounded_array(
                value,
                source_ty,
                *element,
                *capacity,
                recovery,
                struct_defaults,
                span,
            ),
            Type::RangedArray { element, min, max } => self.convert_to_ranged_array(
                value,
                source_ty,
                *element,
                *min,
                *max,
                recovery,
                struct_defaults,
                span,
            ),
            other => Err(RunnerError::not_yet(
                span,
                &format!("runtime conversio to {other:?}"),
            )),
        }
    }

    /// Whether a dense tensor-to-tensor conversion must convert each element rather than
    /// preserve the existing cell (for example float-to-integer rounding or float-width cast).
    fn tensor_needs_element_conversion(
        &self,
        source_ty: TypeId,
        target_ty: TypeId,
        params: &[Symbol],
    ) -> bool {
        let src_resolved =
            self.resolve_conversion_target(self.types.peel_access_marker(source_ty).1);
        let (Type::Tensor(src_elem, _), Type::Tensor(dst_elem, _)) =
            (self.types.get(src_resolved), self.types.get(target_ty))
        else {
            return false;
        };
        let src_elem = self.resolve_conversion_target(*src_elem);
        let dst_elem = self.resolve_conversion_target(*dst_elem);
        src_elem != dst_elem
            && (!params.is_empty()
                || matches!(
                    self.types.get(src_elem),
                    Type::Primitive(Primitive::Float)
                        | Type::SizedNumeric(Primitive::Float, _)
                        | Type::PolicyFloat(_, _)
                        | Type::RangedFloat { .. }
                ))
    }

    /// Elementwise convert a dense tensor to a new dense tensor with `target_ty`'s element type,
    /// propagating conversion hints (`floor`/`ceil`/`half_even`/`trunc`) to every cell.
    fn convert_tensor_elements(
        &mut self,
        cell: &Rc<RefCell<crate::value::TensorValue>>,
        source_ty: TypeId,
        target_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let src_resolved =
            self.resolve_conversion_target(self.types.peel_access_marker(source_ty).1);
        let (Type::Tensor(src_elem, _), Type::Tensor(dst_elem, _)) = (
            self.types.get(src_resolved).clone(),
            self.types.get(target_ty).clone(),
        ) else {
            return Err(RunnerError::internal(
                span,
                "tensor element conversion type mismatch",
            ));
        };
        let dst_elem_resolved = self.resolve_conversion_target(dst_elem);
        let saturating_inf_bounds = match self.types.get(dst_elem_resolved) {
            Type::SaturatingWord(width) => width.integer_range().map(|(lo, hi)| (*width, lo, hi)),
            Type::RangedInt {
                policy: radix_types::IntPolicy::Saturating,
                width,
                lo,
                hi,
            } => Some((*width, *lo, *hi)),
            _ => None,
        };
        let values = self.tensor_logical_values(cell, span)?;
        let shape = cell.borrow().shape.clone();
        let mut converted = Vec::with_capacity(values.len());
        for item in values {
            if let (Value::Float(v), Some((width, lo, hi))) = (&item, saturating_inf_bounds)
                && v.is_infinite()
            {
                let bound = if v.is_sign_negative() { lo } else { hi };
                converted.push(saturating_word_result(bound, width));
                continue;
            }
            converted.push(self.convert_to_target(
                item,
                src_elem,
                dst_elem,
                params,
                recovery,
                struct_defaults,
                span,
            )?);
        }
        crate::runtime::tensor_value_typed(self.types, converted, Some(dst_elem), shape, span)
    }

    /// Build a literal-shape matrix from a flat list or uniformly nested row lists.
    ///
    /// Nested rows must match both declared dimensions; flat lists must match their product.
    /// Cell conversion uses the list converter without an inner fallback. Count or cell failures
    /// recover as one matrix conversion, while nonliteral shapes and wrong carriers are refused.
    /// The result owns a fresh row-major data cell; cloned element values may still share storage.
    fn convert_to_matrix(
        &mut self,
        value: Value,
        source_ty: TypeId,
        target_ty: TypeId,
        recovery: Option<&MirOperand>,
        struct_defaults: &[MirStructFieldDefaults],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Type::Matrix(element, shape) = self.types.get(target_ty) else {
            return Err(RunnerError::internal(
                span,
                "matrix conversio type mismatch",
            ));
        };
        let Some((rows, columns)) =
            radix_mir::matrix_shape::literal_matrix_shape(*shape, self.types)
        else {
            return Err(RunnerError::not_yet(
                span,
                "matrix conversio non-literal shape",
            ));
        };
        let Value::Array(cell) = value else {
            return Err(RunnerError::not_yet(
                span,
                &format!("runtime conversio to Matrix from {value:?}"),
            ));
        };
        // Snapshot rows before running element conversions, which may reenter the interpreter.
        // Uniformly nested input preserves row boundaries for the dimension checks below;
        // mixed flat/nested input instead takes the flat-list path.
        let items = cell.borrow().clone();
        let expected = usize::from(rows) * usize::from(columns);
        let nested = !items.is_empty() && items.iter().all(|item| matches!(item, Value::Array(_)));
        let (items, source_element_ty) = if nested {
            let Type::Array(row_ty) = self.types.get(self.resolve_conversion_target(source_ty))
            else {
                return Err(RunnerError::unsupported(
                    span,
                    "nested lista value has a non-nested source type",
                ));
            };
            if items.len() != usize::from(rows) {
                return self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("lista", "matrix"),
                );
            }
            let mut flattened = Vec::with_capacity(expected);
            for row in items {
                let Value::Array(row) = row else {
                    return self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("lista", "matrix"),
                    );
                };
                let row = row.borrow();
                if row.len() != usize::from(columns) {
                    return self.recover_or_fail(
                        recovery,
                        span,
                        trap_text::conversion_failed("lista", "matrix"),
                    );
                }
                flattened.extend(row.iter().cloned());
            }
            (flattened, *row_ty)
        } else {
            if items.len() != expected {
                return self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("lista", "matrix"),
                );
            }
            (items, source_ty)
        };
        let converted = self.convert_to_array(
            Value::Array(Rc::new(RefCell::new(items))),
            source_element_ty,
            *element,
            None,
            struct_defaults,
            span,
        );
        let data = match converted {
            Ok(Value::Array(items)) => items.borrow().clone(),
            Ok(Value::ComplexList(items)) => items.borrow().to_values(),
            Ok(other) => {
                return Err(RunnerError::internal(
                    span,
                    format!("matrix cell conversion produced {other:?}"),
                ));
            }
            Err(_) => {
                return self.recover_or_fail(
                    recovery,
                    span,
                    trap_text::conversion_failed("lista", "matrix"),
                );
            }
        };
        Ok(Value::Matrix(Rc::new(RefCell::new(MatrixValue {
            rows,
            columns,
            data,
        }))))
    }

    /// Reinterpret a bits/signed-integer or bits/float pair rather than converting its magnitude.
    ///
    /// Callers rely on typechecking for equal widths; signed-integer arms do not recheck that
    /// relation here. `None` means no matching carrier/type row, leaving ordinary dispatch in
    /// charge. Float helpers explicitly restrict supported width pairs.
    fn reinterpret_bits(
        &self,
        value: &Value,
        source_ty: TypeId,
        target: &Type,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let source = self.types.get(self.resolve_conversion_target(source_ty));
        let reinterpreted = match (source, target) {
            (Type::Bits(width), Type::SizedNumeric(Primitive::Int, signed))
                if is_signed_width(*signed) =>
            {
                if width.is_wide() {
                    let Some(m) = crate::inf::to_magnus(value) else {
                        return Ok(None);
                    };
                    let limbs =
                        handroll::wide_limbs::limbs_from_magnus_wrapping(&m, width.bits_u16());
                    let signed_val =
                        handroll::wide_limbs::limbs_to_magnus_signed(&limbs, width.bits_u16());
                    Some(crate::inf::from_magnus(signed_val))
                } else {
                    let Some(pattern) = bits_pattern(value) else {
                        return Ok(None);
                    };
                    let shift = 64 - width.bits();
                    Some(Value::Int((pattern << shift).cast_signed() >> shift))
                }
            }
            (Type::Bits(width), Type::SizedNumeric(Primitive::Int, decimal))
                if decimal.decimal_bit_width() == u8::try_from(width.bits()).ok() =>
            {
                let Some(pattern) = bits_pattern(value) else {
                    return Ok(None);
                };
                let shift = 64 - width.bits();
                let carrier = (pattern << shift).cast_signed() >> shift;
                Some(crate::decimal::stored_value(carrier, *decimal))
            }
            (Type::Bits(radix_types::BitsWidth::B64), Type::Primitive(Primitive::Decimal)) => {
                let Some(pattern) = bits_pattern(value) else {
                    return Ok(None);
                };
                Some(crate::decimal::stored_value(
                    pattern.cast_signed(),
                    NumericWidth::D64,
                ))
            }
            (Type::SizedNumeric(Primitive::Int, decimal), Type::Bits(width))
                if decimal.decimal_bit_width() == u8::try_from(width.bits()).ok() =>
            {
                let Some(display) = crate::decimal::format_value(value) else {
                    return Ok(None);
                };
                let Some(stored) = crate::decimal::store_value_for_width(value, *decimal) else {
                    return Err(RunnerError::internal(
                        span,
                        format!("{display}{}", trap_text::d64_store_suffix("conversion")),
                    ));
                };
                let mask = if width.bits() == 64 {
                    u64::MAX
                } else {
                    (1u64 << width.bits()) - 1
                };
                Some(Value::UInt(stored.cast_unsigned() & mask))
            }
            (Type::Primitive(Primitive::Decimal), Type::Bits(radix_types::BitsWidth::B64)) => {
                let Some(display) = crate::decimal::format_value(value) else {
                    return Ok(None);
                };
                let Some(stored) = crate::decimal::store_value_for_width(value, NumericWidth::D64)
                else {
                    return Err(RunnerError::internal(
                        span,
                        format!("{display}{}", trap_text::d64_store_suffix("conversion")),
                    ));
                };
                Some(Value::UInt(stored.cast_unsigned()))
            }
            (Type::Bits(width), Type::SizedNumeric(Primitive::Float, float)) => {
                let Some(pattern) = bits_pattern(value) else {
                    return Ok(None);
                };
                float_from_pattern(pattern, *width, *float)
            }
            (Type::Bits(width), Type::Primitive(Primitive::Float)) => {
                let Some(pattern) = bits_pattern(value) else {
                    return Ok(None);
                };
                float_from_pattern(pattern, *width, NumericWidth::F64)
            }
            (Type::SizedNumeric(Primitive::Int, signed), Type::Bits(width))
                if is_signed_width(*signed) =>
            {
                if width.is_wide() {
                    let Some(m) = crate::inf::to_magnus(value) else {
                        return Ok(None);
                    };
                    let limbs =
                        handroll::wide_limbs::limbs_from_magnus_wrapping(&m, width.bits_u16());
                    if limbs.iter().skip(1).all(|&w| w == 0) {
                        Some(Value::UInt(limbs.first().copied().unwrap_or(0)))
                    } else {
                        Some(Value::BigInt(Rc::new(
                            handroll::wide_limbs::limbs_to_magnus_unsigned(
                                &limbs,
                                width.bits_u16(),
                            ),
                        )))
                    }
                } else {
                    let Value::Int(v) = value else {
                        return Ok(None);
                    };
                    let mask = if width.bits() == 64 {
                        u64::MAX
                    } else {
                        (1u64 << width.bits()) - 1
                    };
                    Some(Value::UInt(v.cast_unsigned() & mask))
                }
            }
            (Type::SizedNumeric(Primitive::Float, float), Type::Bits(width)) => {
                pattern_from_float(value, *float, *width)
            }
            (Type::Primitive(Primitive::Float), Type::Bits(width)) => {
                pattern_from_float(value, NumericWidth::F64, *width)
            }
            _ => None,
        };
        Ok(reinterpreted)
    }

    /// Whether `ty` is `lista<b8>` (aliases looked through).
    fn is_bytes_list_type(&self, ty: TypeId) -> bool {
        let Type::Array(element) = self.types.get(self.resolve_conversion_target(ty)) else {
            return false;
        };
        matches!(
            self.types.get(self.resolve_conversion_target(*element)),
            Type::Bits(radix_types::BitsWidth::B8)
        )
    }

    /// Recognize direct value/ignotum types; source aliases are not peeled by this predicate.
    fn is_dynamic_source(&self, source_ty: TypeId) -> bool {
        matches!(
            self.types.get(source_ty),
            Type::Primitive(Primitive::Value | Primitive::Unknown)
        )
    }

    /// Peel aliases in the runner's type table, without changing the table or interning a type.
    ///
    /// The caller must provide an in-table id and an acyclic alias chain. No visited set or
    /// cycle error is provided here; an alias cycle would keep this loop from terminating.
    fn resolve_conversion_target(&self, mut target_ty: TypeId) -> TypeId {
        while let Type::Alias(_, inner) = self.types.get(target_ty) {
            target_ty = *inner;
        }
        target_ty
    }
}

/// Copy list patterns into bytes; a noninteger or out-of-byte-range element is an internal error.
///
/// This checks the carrier, not the declared type. Empty input produces an empty byte vector.
fn bytes_of_list(items: &[Value], span: Span) -> Result<Vec<u8>, RunnerError> {
    items
        .iter()
        .map(|item| bits_pattern(item).and_then(|pattern| u8::try_from(pattern).ok()))
        .collect::<Option<Vec<u8>>>()
        .ok_or_else(|| {
            RunnerError::internal(
                span,
                "bytes tensor conversio met an element that is not a byte",
            )
        })
}

/// Restrict sign reinterpretation to bounded signed integer widths, excluding decimal and inf.
fn is_signed_width(width: NumericWidth) -> bool {
    matches!(
        width,
        NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
            | NumericWidth::SignedBits(_)
    )
}

/// A byte value as the `lista<b8>` the language sees: one unsigned pattern
/// per byte in a new array cell, preserving byte order and emptiness. Any other value passes
/// through unchanged, including existing array cells; this helper does not validate their type.
/// This is a representation bridge, not general list conversion: it has no element hints,
/// recovery path, or runner/frame dependency.
pub(crate) fn octeti_into_bits_list(value: Value) -> Value {
    match value {
        Value::Bytes(bytes) => Value::Array(Rc::new(RefCell::new(
            bytes
                .iter()
                .copied()
                .map(|byte| Value::UInt(u64::from(byte)))
                .collect(),
        ))),
        other => other,
    }
}

/// Read integer carriers as unsigned patterns; signed integers retain their two's-complement bits.
///
/// Returns `None` for other carriers. Width masking and range checks belong to the caller.
fn bits_pattern(value: &Value) -> Option<u64> {
    match value {
        Value::UInt(v) => Some(*v),
        Value::Int(v) => Some(v.cast_unsigned()),
        _ => None,
    }
}

/// Read a `bN` pattern as the float of the same width (`f16` and `bf16` pair
/// with `b16`, `f32` with `b32`, `f64` with `b64`). Narrow patterns are masked before decoding.
/// Returns `None` for other pairs; results use the runner's f64 float carrier.
fn float_from_pattern(pattern: u64, width: BitsWidth, float: NumericWidth) -> Option<Value> {
    let value = match (width, float) {
        (BitsWidth::B16, NumericWidth::F16) => {
            let bits = u16::try_from(pattern & 0xffff).ok()?;
            // Bypass the ordinary half helper for NaNs because it canonicalizes their payload.
            if bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0 {
                let sign = u32::from(bits >> 15) << 31;
                let payload = u32::from(bits & 0x03ff) << 13;
                f64::from(f32::from_bits(sign | 0x7f80_0000 | payload))
            } else {
                f64::from(super::half_to_f32(bits))
            }
        }
        (BitsWidth::B16, NumericWidth::BF16) => f64::from(f32::from_bits(
            u32::from(u16::try_from(pattern & 0xffff).ok()?) << 16,
        )),
        (BitsWidth::B32, NumericWidth::F32) => {
            f64::from(f32::from_bits(u32::try_from(pattern & 0xffff_ffff).ok()?))
        }
        (BitsWidth::B64, NumericWidth::F64) => f64::from_bits(pattern),
        (bits_w, NumericWidth::FloatBits(format))
            if u32::from(format.total_bits()) == bits_w.bits() =>
        {
            format.decode_to_f64(pattern)
        }
        _ => return None,
    };
    Some(Value::Float(value))
}

/// Encode a float carrier into the matching bits width; `None` means a wrong carrier or pair.
///
/// Half and bfloat encodings round to nearest, ties to even; NaN branches retain sign and upper
/// payload bits while ensuring the result remains a NaN rather than infinity. Half/bfloat
/// encoding goes through binary32; unlike the specialized f32 list codec in `bits_list`, these
/// helpers do not promise preservation of every signaling-NaN payload across host float casts.
fn pattern_from_float(value: &Value, float: NumericWidth, width: BitsWidth) -> Option<Value> {
    let Value::Float(v) = value else { return None };
    let pattern = match (float, width) {
        (NumericWidth::F16, BitsWidth::B16) => {
            // The half encoder's f32 intermediate is part of its specified rounding path.
            let wide = crate::round_f64_to_f32(*v).to_bits();
            if v.is_nan() {
                // Keep the sign and the top payload bits; never collapse to infinity.
                let payload = ((wide >> 13) & 0x03ff).max(0x0200);
                u64::from(u16::try_from(((wide >> 16) & 0x8000) | 0x7c00 | payload).ok()?)
            } else {
                // The half encoder's f32 intermediate is part of its specified rounding path.
                u64::from(super::f32_to_f16_rn(crate::round_f64_to_f32(*v)))
            }
        }
        (NumericWidth::BF16, BitsWidth::B16) => {
            // Bfloat16 encoding rounds through binary32 by definition.
            let wide = crate::round_f64_to_f32(*v).to_bits();
            if v.is_nan() {
                u64::from(u16::try_from((wide >> 16) | 0x0040).ok()?)
            } else {
                let rounded = wide.wrapping_add(0x7fff + ((wide >> 16) & 1));
                u64::from((rounded >> 16) as u16)
            }
        }
        (NumericWidth::F32, BitsWidth::B32) => {
            // f32 bit encoding requires the IEEE binary32 rounded pattern.
            u64::from(crate::round_f64_to_f32(*v).to_bits())
        }
        (NumericWidth::F64, BitsWidth::B64) => v.to_bits(),
        (NumericWidth::FloatBits(format), bits_w)
            if u32::from(format.total_bits()) == bits_w.bits() =>
        {
            format.encode_f64(*v)
        }
        _ => return None,
    };
    Some(Value::UInt(pattern))
}

/// Collapse dynamic-extraction details into the target-family message used by outer recovery.
fn dynamic_conversion_error(target: &Type) -> String {
    let label = match target {
        Type::Primitive(Primitive::String) => "textus",
        Type::Primitive(Primitive::Int | Primitive::Decimal)
        | Type::SizedNumeric(Primitive::Int, _) => "numerus",
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => "fractus",
        Type::Primitive(Primitive::Bool) => "bivalens",
        Type::Primitive(Primitive::Ascii) => "ascii",
        Type::Primitive(Primitive::Bytes) => "list<b8>",
        Type::Primitive(Primitive::Json) => "json",
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => "instans",
        Type::Array(_) => "lista",
        Type::Map(_, _) => "tabula",
        Type::Struct(_) => "genus",
        Type::Tensor(_, _) => "tensor",
        _ => "target",
    };
    trap_text::conversion_failed("valor", label)
}

/// Translate sized instant precision; unsized instants and other inputs default to seconds.
fn instans_precision(target: &Type) -> InstansPraecisio {
    match target {
        Type::SizedInstant(InstansPrecision::Millis) => InstansPraecisio::Millisecunda,
        Type::SizedInstant(InstansPrecision::Micros) => InstansPraecisio::Microsecunda,
        Type::SizedInstant(InstansPrecision::Nanos) => InstansPraecisio::Nanosecunda,
        _ => InstansPraecisio::Secunda,
    }
}

#[cfg(test)]
#[path = "conversio/english_error_test.rs"]
mod english_error_tests;
