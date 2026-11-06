//! Bulk byte decoding into tensors and numeric tensor encoding into bytes.
//!
//! The conversion dispatcher supplies bytes or a tensor, semantic types from the runner's type
//! table, endian-hint symbols from its interner, and an optional evaluated shape. Types, symbols,
//! and validation metadata must describe the same MIR program; aliases must be acyclic. Literal
//! target dimensions take precedence over that shape. Decoding requires exactly the shape product
//! times the element byte width and produces a contiguous row-major tensor; encoding walks logical
//! tensor order, including views. Dense numeric kinds avoid per-element `Value` storage; small
//! signed integers and `u16` use boxed values. Fixed-layout struct decoding retains the owned
//! little-endian row image, including padding, using field/layout metadata from the validation
//! context. Struct encoding is not implemented here.
//!
//! Invalid lengths are recoverable conversion errors; unsupported types, missing hints/layouts or
//! shape operands, and unrepresentable strides are internal errors. Record length errors separate
//! overflow, partial rows, truncation, and trailing bytes. Recovery may execute MIR; numeric
//! encoding may request host-readable tensor storage through `TensorValue::logical_values`.
//! Recovery values bypass decoding and tensor construction; MIR typing must make them suitable
//! for the destination. There is no direct file or process I/O here. See `scalar_octeti.rs` for
//! scalar encoding and `dense.rs` for typed storage and record layout resolution.

use crate::dense::{DenseKind, DenseStorage, RecordLayout, dense_kind_of_type};
use crate::value::{TensorValue, Value};
use crate::{Host, Runner, RunnerError};
use radix_codegen_shared::hints::{self, EndianHint};
use radix_lexer::{Span, Symbol};
use radix_mir::MirOperand;
use radix_mir::lista_tensor_conversio::literal_tensor_dims;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{NumericWidth, Type, TypeId, effective_width};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

/// Internal issue: a nonliteral tensor target reached execution without an evaluated shape.
const SHAPE_OPERAND_MISSING_ISSUE: &str = "list_b8_to_tensor_shape_operand_missing";

/// Recoverable record decoding issue: an extent or total byte count does not fit `usize`.
pub(crate) const RECORD_OVERFLOW_ISSUE: &str = "runner_list_b8_to_tensor_record_overflow";
/// Recoverable record decoding issue: the input ends inside a fixed-size row.
pub(crate) const RECORD_MISALIGNED_ISSUE: &str = "runner_list_b8_to_tensor_record_misaligned";
/// Recoverable record decoding issue: whole rows are missing from the requested shape.
pub(crate) const RECORD_TRUNCATED_ISSUE: &str = "runner_list_b8_to_tensor_record_truncated";
/// Recoverable record decoding issue: complete rows remain beyond the requested shape.
pub(crate) const RECORD_TRAILING_ISSUE: &str = "runner_list_b8_to_tensor_record_trailing_bytes";
/// Internal issue: validation metadata cannot supply an accepted fixed record layout.
const RECORD_LAYOUT_REFUSED_ISSUE: &str = "list_b8_to_tensor_record_layout_refused";
/// Internal issue: record decoding was requested without the required little-endian hint.
const RECORD_BIG_ENDIAN_ISSUE: &str = "list_b8_to_tensor_record_big_endian";

/// Elements that decode into boxed `Values` (no `DenseKind`).
#[derive(Clone, Copy)]
enum BoxedElement {
    /// One signed byte, sign-extended into `Value::Int`.
    I8,
    /// Two signed bytes, sign-extended into `Value::Int`.
    I16,
    /// Two unsigned bytes, represented exactly in `Value::Int`.
    U16,
}

impl BoxedElement {
    /// Bytes consumed by each boxed element; independent of its wider runtime carrier.
    const fn width(self) -> usize {
        match self {
            Self::I8 => 1,
            Self::I16 | Self::U16 => 2,
        }
    }
}

/// Storage strategy selected after excluding unsupported semantic element types.
enum Element {
    /// Decode directly into a native typed vector.
    Dense(DenseKind),
    /// Decode into individual integer `Value` carriers.
    Boxed(BoxedElement),
}

impl Element {
    /// Bytes in the source image for one logical element, not the storage carrier size.
    const fn width(&self) -> usize {
        match self {
            Self::Dense(kind) => kind.width(),
            Self::Boxed(element) => element.width(),
        }
    }
}

/// One bulk pass over `$bytes` into a `Vec<$ty>`, byte order chosen once
/// outside the loop so the inner loop stays branch-free.
///
/// The caller must already have checked that the byte count is a multiple of the element width;
/// `as_chunks` discards a remainder rather than diagnosing it.
macro_rules! decode_vec {
    ($ty:ty, $bytes:expr, $endian:expr) => {{
        const WIDTH: usize = std::mem::size_of::<$ty>();
        let chunks = $bytes.as_chunks::<WIDTH>().0;
        match $endian {
            EndianHint::Le => chunks
                .iter()
                .map(|chunk| <$ty>::from_le_bytes(*chunk))
                .collect::<Vec<$ty>>(),
            EndianHint::Be => chunks
                .iter()
                .map(|chunk| <$ty>::from_be_bytes(*chunk))
                .collect::<Vec<$ty>>(),
        }
    }};
}

/// Why a byte image did not decode into a dense tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseDecodeError {
    /// The byte count is not the shape's element count times the element width, or a count or
    /// extent overflows. This is the recoverable length mismatch.
    Length,
    /// The shape's row-major strides are not representable.
    Strides,
}

/// Decode a byte image into a contiguous row-major dense tensor of `kind` elements.
///
/// This is the one dense decoder: the interpreter's `octeti ↦ tensor` conversion and the device
/// bridge both call it, so the two routes read the same bytes the same way. `big_endian` selects
/// the byte order of wide elements (a one-byte element has none). The shape is taken as given: a
/// negative extent counts as a length mismatch, and a zero extent requires an empty image. The
/// result owns new storage with zero offset and no residency; a `u8` tensor takes the allocation
/// itself. Floats are decoded without rejecting NaN or infinity.
///
/// # Errors
///
/// [`DenseDecodeError::Length`] when `bytes` is not exactly `shape` product times the element
/// width long, [`DenseDecodeError::Strides`] when the shape has unrepresentable strides.
pub fn decode_dense_tensor(
    bytes: Vec<u8>,
    kind: DenseKind,
    big_endian: bool,
    shape: Vec<i64>,
) -> Result<TensorValue, DenseDecodeError> {
    // The byte count also establishes the backing-length invariant that the tensor constructor
    // does not check. Decode only after this proof, since chunk readers ignore an incomplete
    // trailing element rather than returning an error.
    shape
        .iter()
        .try_fold(kind.width(), |acc, dim| {
            usize::try_from(*dim).ok().and_then(|d| acc.checked_mul(d))
        })
        .filter(|expected| *expected == bytes.len())
        .ok_or(DenseDecodeError::Length)?;
    let endian = if big_endian {
        EndianHint::Be
    } else {
        EndianHint::Le
    };
    TensorValue::try_contiguous_typed(decode_dense(kind, bytes, endian), shape)
        .ok_or(DenseDecodeError::Strides)
}

impl<H: Host + ?Sized> Runner<'_, H> {
    /// Decode an owned byte image into the resolved tensor type `target_ty`.
    ///
    /// `target_ty` must directly name a tensor in this runner's type table. Literal dimensions
    /// override `shape`; `None` is valid only when the type supplies literal dimensions. An empty
    /// shape denotes a rank-zero tensor containing one element, not an empty-tensor sentinel.
    /// A zero extent requires empty bytes. For runtime dimensions the caller must supply the
    /// intended rank and extents: this row checks their product, not agreement with symbolic
    /// dimensions in the type, and never infers a shape from the byte count.
    ///
    /// One-byte numeric elements need no endian hint; wider elements need `Le` or `Be`, and record
    /// elements need `Le` and fixed layout metadata. Success owns new tensor storage with zero
    /// offset, no view history, and no device residency, reusing the byte allocation for `u8` and
    /// records. Float images are decoded without rejecting NaN or infinity.
    ///
    /// # Errors
    /// A negative extent, size overflow, or byte-count mismatch uses conversion recovery (evaluate
    /// `recovery` when present, otherwise return a conversion error). Record errors carry separate
    /// issues and byte-count arguments. Unsupported types, missing hints/shape/layouts, and stride
    /// construction failures return internal errors without recovery.
    pub(crate) fn convert_octeti_to_tensor(
        &mut self,
        bytes: Vec<u8>,
        target_ty: TypeId,
        shape: Option<Vec<i64>>,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Type::Tensor(element_ty, _) = self.types.get(target_ty) else {
            return Err(RunnerError::internal(
                span,
                "list<b8> tensor conversio target is not a tensor",
            ));
        };
        let element_ty = *element_ty;
        let Some(shape) = literal_tensor_dims(target_ty, self.types).or(shape) else {
            return Err(RunnerError::internal_with_issue(
                span,
                "list<b8> tensor conversio needs a shape operand for run-time extents",
                SHAPE_OPERAND_MISSING_ISSUE,
            ));
        };
        if let Type::Struct(_) = self.types.get(self.resolve_conversion_target(element_ty)) {
            return self
                .convert_octeti_to_record_tensor(bytes, element_ty, shape, params, recovery, span);
        }
        let Some(element) = self.octeti_tensor_element(element_ty) else {
            return Err(RunnerError::internal(
                span,
                "list<b8> tensor element unsupported",
            ));
        };
        // A one-byte element has no observable byte order, so decoding needs no explicit hint.
        let endian = hints::endian_hint(params, |param| {
            hints::classify(self.interner.resolve(*param))
        });
        let Some(endian) = endian.or((element.width() == 1).then_some(EndianHint::Le)) else {
            return Err(RunnerError::internal(
                span,
                "list<b8> tensor conversio needs a Be or Le hint",
            ));
        };
        // The byte count also establishes the backing-length invariant that the tensor
        // constructor does not check. Decode only after this proof, since chunk readers ignore
        // an incomplete trailing element rather than returning an error.
        let expected = shape
            .iter()
            .try_fold(element.width(), |acc, dim| {
                usize::try_from(*dim).ok().and_then(|d| acc.checked_mul(d))
            })
            .filter(|expected| *expected == bytes.len());
        if expected.is_none() {
            return self.recover_or_fail(recovery, span, trap_text::BYTES_TENSOR_LENGTH_MISMATCH);
        }
        let tensor = match element {
            Element::Dense(kind) => {
                decode_dense_tensor(bytes, kind, matches!(endian, EndianHint::Be), shape).map_err(
                    |_| RunnerError::internal(span, "tensor shape has unrepresentable strides"),
                )?
            }
            Element::Boxed(element) => {
                TensorValue::try_contiguous_typed(decode_boxed(element, &bytes, endian), shape)
                    .ok_or_else(|| {
                        RunnerError::internal(span, "tensor shape has unrepresentable strides")
                    })?
            }
        };
        Ok(Value::Tensor(Rc::new(RefCell::new(tensor))))
    }

    /// Retain a little-endian fixed-layout record image without decoding its fields.
    ///
    /// `RecordLayout::resolve` uses this runner's validation context to determine row size,
    /// offsets, and field representations. Extent/count failures may evaluate recovery; layout
    /// refusals and wrong byte order are internal errors. Without recovery, count failures carry
    /// `record_bytes` (padded row size), `actual` (input bytes), and `expected` (required bytes or
    /// the string `overflow`) arguments. A negative extent uses the overflow issue as well.
    /// Successful storage owns the input bytes, preserves padding without inspecting its contents,
    /// and decodes a struct only when a row is read. Record storage assumes a nonzero row size;
    /// this helper does not independently reject a zero-size resolved layout.
    fn convert_octeti_to_record_tensor(
        &mut self,
        bytes: Vec<u8>,
        element_ty: TypeId,
        shape: Vec<i64>,
        params: &[Symbol],
        recovery: Option<&MirOperand>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let endian = hints::endian_hint(params, |param| {
            hints::classify(self.interner.resolve(*param))
        });
        if endian != Some(EndianHint::Le) {
            return Err(RunnerError::internal_with_issue(
                span,
                "record tensor conversio needs a Le hint (record layouts are little-endian)",
                RECORD_BIG_ENDIAN_ISSUE,
            ));
        }
        let layout = RecordLayout::resolve(element_ty, self.context).map_err(|refusal| {
            RunnerError::internal_with_issue(
                span,
                format!(
                    "record tensor element has no fixed layout: {}",
                    refusal.reason()
                ),
                RECORD_LAYOUT_REFUSED_ISSUE,
            )
        })?;
        // Row stride includes layout padding: summing encoded field widths instead would
        // misclassify row boundaries and corrupt the retained record image.
        let size = layout.size();
        let rows = shape.iter().try_fold(1_usize, |acc, dim| {
            usize::try_from(*dim).ok().and_then(|d| acc.checked_mul(d))
        });
        let expected = rows.and_then(|rows| rows.checked_mul(size));
        // Diagnose count overflow before inspecting row boundaries, then partial rows before
        // missing or excess complete rows. This order keeps each malformed image's issue stable.
        let failure = match expected {
            None => Some((RECORD_OVERFLOW_ISSUE, "record tensor extent overflows")),
            Some(_) if !bytes.len().is_multiple_of(size) => Some((
                RECORD_MISALIGNED_ISSUE,
                "record tensor bytes are not a whole number of rows",
            )),
            Some(expected) if bytes.len() < expected => Some((
                RECORD_TRUNCATED_ISSUE,
                "record tensor bytes are shorter than the shape",
            )),
            Some(expected) if bytes.len() > expected => Some((
                RECORD_TRAILING_ISSUE,
                "record tensor bytes are longer than the shape",
            )),
            Some(_) => None,
        };
        if let Some((issue, message)) = failure {
            if let Some(recovery) = recovery {
                return self.eval_recovery(recovery, span);
            }
            let mut error = RunnerError::conversion_with_issue(span, message, issue);
            error.args = vec![
                ("record_bytes".to_owned(), size.to_string()),
                ("actual".to_owned(), bytes.len().to_string()),
                (
                    "expected".to_owned(),
                    expected.map_or_else(|| "overflow".to_owned(), |n| n.to_string()),
                ),
            ];
            return Err(error);
        }
        let storage = DenseStorage::from_record_bytes(Arc::new(layout), bytes)
            .ok_or_else(|| RunnerError::internal(span, "record tensor bytes are misaligned"))?;
        let tensor = TensorValue::try_contiguous_typed(storage, shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor shape has unrepresentable strides")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(tensor))))
    }

    /// Encode numeric elements in logical row-major order into a new byte vector.
    ///
    /// `source_ty` may be an alias, but must resolve to a tensor whose element type agrees with
    /// the supplied values. Each element occupies its semantic width, using its low integer bits
    /// or float bits at that width. Multi-byte elements require an endian hint; one-byte elements
    /// preserve their sole byte without one. An empty tensor produces empty bytes; records and
    /// booleans are refused. Runtime shape and view strides come from `tensor`, not the type's
    /// declared shape. Logical reads may synchronize device storage; a view is serialized without
    /// its unrelated backing elements or padding. Integer carriers are not range-checked before
    /// selecting low bits.
    ///
    /// # Errors
    /// Returns an internal error for a non-tensor source type, a missing multi-byte endian hint,
    /// unsupported element type, unreadable tensor storage, or a runtime carrier inconsistent with
    /// the element type. There is no conversion-length failure or recovery operand on this path.
    pub(crate) fn convert_tensor_to_octeti(
        &self,
        tensor: &TensorValue,
        source_ty: TypeId,
        params: &[Symbol],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let mut source_ty = source_ty;
        while let Type::Alias(_, inner) = self.types.get(source_ty) {
            source_ty = *inner;
        }
        let Type::Tensor(element_ty, _) = self.types.get(source_ty) else {
            return Err(RunnerError::internal(
                span,
                "tensor list<b8> conversio source is not a tensor",
            ));
        };
        let Some(element) = self.octeti_tensor_element(*element_ty) else {
            return Err(RunnerError::internal(
                span,
                "tensor list<b8> element unsupported",
            ));
        };
        let width = element.width();
        let endian = hints::endian_hint(params, |param| {
            hints::classify(self.interner.resolve(*param))
        })
        .or_else(|| (width == 1).then_some(EndianHint::Le))
        .ok_or_else(|| {
            RunnerError::internal(span, "tensor list<b8> conversio needs a Be or Le hint")
        })?;
        let float = match effective_width(self.types, *element_ty) {
            Some(NumericWidth::F32) => Some(true),
            Some(NumericWidth::F64) => Some(false),
            _ => None,
        };
        let Some(values) = tensor.logical_values() else {
            return Err(RunnerError::internal(
                span,
                "tensor list<b8> conversio could not read the tensor elements",
            ));
        };
        let mut bytes = Vec::with_capacity(values.len() * width);
        for value in &values {
            let bits: u64 = match (value, float) {
                (Value::Float(v), Some(true)) => u64::from(crate::round_f64_to_f32(*v).to_bits()),
                (Value::Float(v), Some(false)) => v.to_bits(),
                (Value::Int(v), None) => u64::from_le_bytes(v.to_le_bytes()),
                (Value::UInt(v), None) => *v,
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        "tensor list<b8> conversio met a non-numeric element",
                    ));
                }
            };
            match endian {
                EndianHint::Le => bytes.extend_from_slice(&bits.to_le_bytes()[..width]),
                EndianHint::Be => bytes.extend_from_slice(&bits.to_be_bytes()[8 - width..]),
            }
        }
        Ok(Value::Octeti(bytes))
    }

    /// Select a primitive decoding strategy; `None` excludes booleans and unsupported layouts.
    ///
    /// Native dense kinds cover `u8`, 32-/64-bit integers, and `f32`/`f64`; `i8`, `i16`, and `u16`
    /// need boxed carriers. No strategy is supplied for half floats, decimals, or `inf`.
    /// Structs are handled separately on input and have no corresponding output strategy here.
    fn octeti_tensor_element(&self, element_ty: TypeId) -> Option<Element> {
        match dense_kind_of_type(self.types, element_ty) {
            Some(DenseKind::Bool) => None,
            Some(kind) => Some(Element::Dense(kind)),
            None => match effective_width(self.types, element_ty)? {
                NumericWidth::I8 => Some(Element::Boxed(BoxedElement::I8)),
                NumericWidth::I16 => Some(Element::Boxed(BoxedElement::I16)),
                NumericWidth::U16 => Some(Element::Boxed(BoxedElement::U16)),
                _ => None,
            },
        }
    }
}

/// `bytes.len()` is already proven `n * kind.width()`; the input is consumed
/// (a `u8` tensor takes the allocation itself).
fn decode_dense(kind: DenseKind, bytes: Vec<u8>, endian: EndianHint) -> DenseStorage {
    match kind {
        DenseKind::U8 => DenseStorage::U8(bytes),
        // Never reached: `octeti_tensor_element` refuses a bool element.
        DenseKind::Bool => DenseStorage::Bool(bytes.into_iter().map(|byte| byte != 0).collect()),
        DenseKind::F32 => DenseStorage::F32(decode_vec!(f32, bytes, endian)),
        DenseKind::F64 => DenseStorage::F64(decode_vec!(f64, bytes, endian)),
        DenseKind::I32 => DenseStorage::I32(decode_vec!(i32, bytes, endian)),
        DenseKind::I64 => DenseStorage::I64(decode_vec!(i64, bytes, endian)),
        DenseKind::U32 => DenseStorage::U32(decode_vec!(u32, bytes, endian)),
        DenseKind::U64 => DenseStorage::U64(decode_vec!(u64, bytes, endian)),
    }
}

/// Decode the small integer widths without a native dense kind.
///
/// The caller has checked byte alignment. Every result fits `i64`, including unsigned `u16`.
fn decode_boxed(element: BoxedElement, bytes: &[u8], endian: EndianHint) -> DenseStorage {
    let values = match element {
        BoxedElement::I8 => bytes
            .iter()
            .map(|byte| Value::Int(i64::from(i8::from_ne_bytes([*byte]))))
            .collect(),
        BoxedElement::I16 => decode_vec!(i16, bytes, endian)
            .into_iter()
            .map(|v| Value::Int(i64::from(v)))
            .collect(),
        BoxedElement::U16 => decode_vec!(u16, bytes, endian)
            .into_iter()
            .map(|v| Value::Int(i64::from(v)))
            .collect(),
    };
    DenseStorage::Values(values)
}
