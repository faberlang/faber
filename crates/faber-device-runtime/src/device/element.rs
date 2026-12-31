//! Device element codec: the byte layout shared by every device engine.
//!
//! Maps kernel resource types to `ElementKind` and converts between MIR-runner
//! `Value`s and little-endian device bytes. Semantic IDs, field symbols and
//! resolved record layouts must come from the same type/interner context.
//! Scalar/vector cells use packed widths (a width-3 four-byte-lane cell is
//! 12 bytes); records travel as opaque, equal-width rows. Layout resolution and backend argument admission live outside this
//! module, in MIR layout helpers and the image/session dispatcher.
//!
//! Encoding may append a prefix before returning `None`; decoding drops trailing
//! partial cells, so callers that require exact sizes must check them first.
//! Constructed kinds must have nonzero widths, records must not have lanes, and
//! vectors must have 2, 3 or 4 lanes (width 3 requires a four-byte lane). Fallible type resolution enforces vector
//! widths, but the raw kind/record constructors trust their callers.
//!
//! `UnsupportedElement`, `Option` and genus codec error strings are returned to
//! callers, not emitted as diagnostics. These routines allocate host values and
//! byte buffers and may append to supplied output; they perform no device I/O,
//! file access or process execution. CPU execution uses the same codec as the
//! session dispatcher's upload/readback paths.

use radix_hir::DefId;
use radix_mir::{MAX_STRUCT_LAYOUT_BYTES, MirDeviceViewElement, MirScalarLayout, MirStructLayout};
use radix_mir_values::Value;
use radix_mir_values::dense::{DenseCell, DenseKind, RecordLayout};
use radix_types::{Type, TypeTable};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

/// Scalar cell type of a device buffer element (or of one vector lane).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarKind {
    /// Canonical boolean storage: one byte, 0 or 1.
    Bool,
    /// IEEE 754 binary16 (`f16`) tensor storage, carried as an already-rounded runner float.
    F16,
    /// BF16 tensor storage, carried as an already-rounded runner float.
    Bf16,
    /// IEEE 754 binary32, widened to a runner float on decode.
    F32,
    /// IEEE 754 binary64, matching the runner float width.
    F64,
    /// Signed 8-bit integer; no matching typed dense carrier exists.
    I8,
    /// Signed 16-bit integer, widened to a runner `Int` on decode.
    I16,
    /// Signed 32-bit integer, widened to a runner `Int` on decode.
    I32,
    /// Signed 64-bit integer, matching the runner `Int` width.
    I64,
    /// Unsigned 8-bit integer, decoded as a nonnegative runner `Int`.
    U8,
    /// Unsigned 16-bit integer, widened to a runner `Int` on decode.
    U16,
    /// Unsigned 32-bit integer, decoded as a nonnegative runner `Int`.
    U32,
    /// Unsigned 64-bit integer, decoded as a runner `UInt`.
    U64,
    /// One fixed-layout genus row of this many bytes (the layout law of
    /// `resolve_struct_layout`, little-endian). The cell is opaque to the
    /// codec: its bytes move whole, so only a record-typed backing of the same
    /// row width uploads or downloads.
    Record(u32),
    /// A bit-packed non-native integer tensor element (`tensor<uK|iK>`):
    /// one little-endian 32-bit storage word, carrying the element's exact
    /// width and signedness. The word codec moves whole words through
    /// `packed_word_bytes_le` / `packed_write_word_bytes_le`; this kind has no
    /// per-element encode, decode, zero or dense carrier.
    PackedWord { bits: u8, signed: bool },
}

impl ScalarKind {
    /// Bytes of one cell: the fixed width of a scalar kind, or the row width
    /// of a record cell. This is the unit `encode` appends and `decode`
    /// chunks, not a device-buffer alignment.
    pub const fn width(self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::F16 | Self::Bf16 | Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::Record(bytes) => bytes as usize,
            Self::PackedWord { .. } => 4,
        }
    }

    /// The scalar cell a semantic type maps to, or `None` when the type has
    /// no device cell (a string, a tensor, a genus row: the latter only via
    /// the resolved layouts `ElementKind::of_with_records` supplies). The
    /// unsized `Fractus`/`Numerus` primitives are their `f64`/`i64` selves.
    pub fn of(types: &TypeTable, ty: radix_types::TypeId) -> Option<Self> {
        use radix_kir::ScalarType;
        Some(
            match radix_kir_lower::profile_resources::resource_scalar(types, ty)? {
                ScalarType::Bool => Self::Bool,
                ScalarType::F16 => Self::F16,
                ScalarType::Bf16 => Self::Bf16,
                ScalarType::F32 => Self::F32,
                ScalarType::F64 => Self::F64,
                ScalarType::I8 => Self::I8,
                ScalarType::I16 => Self::I16,
                ScalarType::I32 => Self::I32,
                ScalarType::I64 => Self::I64,
                ScalarType::U8 => Self::U8,
                ScalarType::U16 => Self::U16,
                ScalarType::U32 => Self::U32,
                ScalarType::U64 => Self::U64,
                _ => return None,
            },
        )
    }

    /// The scalar cell of one dense storage kind. Total: every dense kind
    /// has a cell. The reverse mapping (`dense_kind_of_scalar`) is partial —
    /// no dense kind stores `I8`, `I16`, `U16`, or a record row.
    pub fn of_dense(kind: DenseKind) -> Self {
        match kind {
            DenseKind::F16 => Self::F16,
            DenseKind::BF16 => Self::Bf16,
            DenseKind::F32 => Self::F32,
            DenseKind::F64 => Self::F64,
            DenseKind::I32 => Self::I32,
            DenseKind::I64 => Self::I64,
            DenseKind::U8 => Self::U8,
            DenseKind::U32 => Self::U32,
            DenseKind::U64 => Self::U64,
            DenseKind::Bool => Self::Bool,
        }
    }

    /// Append the little-endian bytes of `values` to `out`, one cell each.
    /// Integers narrow with a checked cast (out of range is `None`); an `F32`
    /// cell intentionally rounds the runner's `f64` float to the device's
    /// `f32`. Any value the kind cannot carry — a record row among them, it
    /// only moves as bytes — yields `None`, with `out` holding the cells
    /// encoded before the refusal.
    ///
    /// # Errors
    /// Refuses values of the wrong kind and integer narrowing outside the cell's range.
    pub fn encode(self, values: &[Value], out: &mut Vec<u8>) -> Option<()> {
        for value in values {
            match (self, value) {
                (Self::Bool, Value::Bool(v)) => out.push(u8::from(*v)),
                (Self::F16, Value::Float(v)) => {
                    // Transport the F16 slot's existing bits, never introduce a
                    // conversion or silently truncate an unrounded host value.
                    let narrow = *v as f32;
                    let cell = radix_mir_values::f32_to_f16_rn(narrow);
                    let roundtrip = radix_mir_values::half_to_f32(cell);
                    if !v.is_nan()
                        && (f64::from(narrow) != *v || roundtrip.to_bits() != narrow.to_bits())
                    {
                        return None;
                    }
                    out.extend_from_slice(&cell.to_le_bytes());
                }
                (Self::Bf16, Value::Float(v)) => {
                    // Transport the BF16 slot's existing bits, never introduce a
                    // conversion or silently truncate an unrounded host value.
                    let narrow = *v as f32;
                    let bits = narrow.to_bits();
                    if bits & 0xffff != 0 || (!v.is_nan() && f64::from(narrow) != *v) {
                        return None;
                    }
                    let cell = u16::try_from(bits >> 16).ok()?;
                    out.extend_from_slice(&cell.to_le_bytes());
                }
                // cast: an F32 device element intentionally rounds the runner's f64 value
                // to the device's f32 format.
                (Self::F32, Value::Float(v)) => out.extend_from_slice(&(*v as f32).to_le_bytes()),
                (Self::F64, Value::Float(v)) => out.extend_from_slice(&v.to_le_bytes()),
                (Self::I8, Value::Int(v)) => out.push(i8::try_from(*v).ok()?.to_le_bytes()[0]),
                (Self::I16, Value::Int(v)) => {
                    out.extend_from_slice(&i16::try_from(*v).ok()?.to_le_bytes());
                }
                (Self::I32, Value::Int(v)) => {
                    out.extend_from_slice(&i32::try_from(*v).ok()?.to_le_bytes());
                }
                (Self::I64, Value::Int(v)) => out.extend_from_slice(&v.to_le_bytes()),
                (Self::U8, Value::Int(v)) => out.push(u8::try_from(*v).ok()?),
                (Self::U8, Value::UInt(v)) => out.push(u8::try_from(*v).ok()?),
                (Self::U16, Value::Int(v)) => {
                    out.extend_from_slice(&u16::try_from(*v).ok()?.to_le_bytes());
                }
                (Self::U16, Value::UInt(v)) => {
                    out.extend_from_slice(&u16::try_from(*v).ok()?.to_le_bytes());
                }
                (Self::U32, Value::Int(v)) => {
                    out.extend_from_slice(&u32::try_from(*v).ok()?.to_le_bytes());
                }
                (Self::U32, Value::UInt(v)) => {
                    out.extend_from_slice(&u32::try_from(*v).ok()?.to_le_bytes());
                }
                (Self::U64, Value::UInt(v)) => out.extend_from_slice(&v.to_le_bytes()),
                (Self::U64, Value::Int(v)) => {
                    out.extend_from_slice(&u64::try_from(*v).ok()?.to_le_bytes());
                }
                // Also a record row: it has no boxed encoding and travels as bytes.
                _ => return None,
            }
        }
        Some(())
    }

    /// Decode `bytes` into one value per `width`-byte cell (`chunks_exact`:
    /// a trailing partial cell is dropped). Integers widen to the runner's
    /// `Int`/`UInt`; any nonzero boolean byte decodes as true. Record cells
    /// produce `Int(0)` placeholders, not decoded records: callers must use
    /// typed byte readback instead (see `backing_is_typed_for`).
    ///
    /// # Errors
    /// Refuses a packed word cell by name: it has no per-element codec and
    /// moves only as whole words through the packed word transport.
    ///
    /// # Panics
    /// Panics for `Record(0)`, whose width cannot be passed to `chunks_exact`.
    pub fn decode(self, bytes: &[u8]) -> Result<Vec<Value>, UnsupportedElement> {
        if matches!(self, Self::PackedWord { .. }) {
            return Err(packed_word_element_refusal());
        }
        Ok(bytes
            .chunks_exact(self.width())
            .map(|chunk| match self {
                Self::Bool => Some(Value::Bool(chunk[0] != 0)),
                Self::F16 => Some(Value::Float(f64::from(radix_mir_values::half_to_f32(
                    u16::from_le_bytes(chunk.try_into().unwrap_or_default()),
                )))),
                Self::Bf16 => Some(Value::Float(f64::from(f32::from_bits(
                    u32::from(u16::from_le_bytes(chunk.try_into().unwrap_or_default())) << 16,
                )))),
                Self::F32 => Some(Value::Float(f64::from(f32::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                )))),
                Self::F64 => Some(Value::Float(f64::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                ))),
                Self::I8 => Some(Value::Int(i64::from(i8::from_le_bytes([chunk[0]])))),
                Self::I16 => Some(Value::Int(i64::from(i16::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                )))),
                Self::I32 => Some(Value::Int(i64::from(i32::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                )))),
                Self::I64 => Some(Value::Int(i64::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                ))),
                Self::U8 => Some(Value::Int(i64::from(chunk[0]))),
                Self::U16 => Some(Value::Int(i64::from(u16::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                )))),
                Self::U32 => Some(Value::Int(i64::from(u32::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                )))),
                Self::U64 => Some(Value::UInt(u64::from_le_bytes(
                    chunk.try_into().unwrap_or_default(),
                ))),
                // Record contents cannot be reconstructed without their layout; callers
                // must route real readback into record-typed storage, not use this placeholder.
                Self::Record(_) => Some(Value::Int(0)),
                // Refused above; a packed word has no per-element value.
                Self::PackedWord { .. } => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(packed_word_element_refusal)?)
    }
}

/// Element type of one device buffer, resolved from the kernel resource's
/// semantic type when the dispatcher is built. A vector element
/// (`lanes = Some(width)`) is `width` scalar lanes stored contiguously, lane 0
/// first, with a stride of `width * scalar size` bytes (12 for width-3 f32,
/// 16 for width-4 f32, 8 for width-2 f32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElementKind {
    /// The cell type of one lane — of the whole element when `lanes` is
    /// `None`.
    pub scalar: ScalarKind,
    /// Vector lane count, or `None` for a scalar element. Packed widths 2, 3
    /// and 4 are admitted (width 3 requires a four-byte lane).
    pub lanes: Option<u8>,
}

/// Why a kernel resource's element type has no device layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedElement {
    /// The prose reason, rendered in the dispatch error's message.
    pub message: String,
    /// The refused width, when the refusal is an unadmitted vector width;
    /// the structured fact that reaches the dispatch error as its
    /// `vector_width` arg.
    pub vector_width: Option<u8>,
    /// A stable refusal identifier, when the refusal has one; the structured
    /// fact that reaches the error's named args so a test can assert the
    /// class without parsing prose. A not-yet reason ends in `_not_yet`.
    pub reason: Option<String>,
}

impl UnsupportedElement {
    /// A refusal of a feature this crate will never support (language rule,
    /// target or ABI limit, or operator ruling), carried by its message alone.
    pub fn impossible(message: &str) -> Self {
        Self {
            message: message.to_owned(),
            vector_width: None,
            reason: None,
        }
    }

    /// A refusal of a valid feature this crate has not implemented yet,
    /// identified by a stable `reason` beside its message. The shared suffix
    /// makes the reason name its gap.
    pub fn not_yet(message: &str, reason: &str) -> Self {
        Self {
            message: message.to_owned(),
            vector_width: None,
            reason: Some(not_yet_reason(reason)),
        }
    }

    /// A refusal of a valid vector width this crate has not implemented yet,
    /// carried as the structured `vector_width` fact and a stable `reason`
    /// beside its message.
    fn not_yet_vector_width(message: &str, width: u8, reason: &str) -> Self {
        Self {
            message: message.to_owned(),
            vector_width: Some(width),
            reason: Some(not_yet_reason(reason)),
        }
    }

    /// A refusal of a valid feature this crate has not implemented yet,
    /// identified by a stable reason string (the caller's named arg), beside
    /// its message.
    fn not_yet_with_reason(message: &str, reason: &str) -> Self {
        Self {
            message: message.to_owned(),
            vector_width: None,
            reason: Some(not_yet_reason(reason)),
        }
    }
}

/// Append the shared not-yet suffix to a stable refusal reason, once.
fn not_yet_reason(reason: &str) -> String {
    if reason.ends_with("_not_yet") {
        reason.to_owned()
    } else {
        format!("{reason}_not_yet")
    }
}

impl ElementKind {
    /// Bytes of one element (not of one scalar lane).
    pub fn width(self) -> usize {
        self.scalar.width() * usize::from(self.lanes.unwrap_or(1))
    }

    /// Addressable cells of a whole tensor of `shape`: checked 32-bit word
    /// count for a packed word kind, otherwise the checked element product.
    pub fn cell_count_for_shape(self, shape: &[u64]) -> Option<u64> {
        match self.scalar {
            ScalarKind::PackedWord { bits, .. } => {
                radix_types::packed_tensor_word_count(shape, bits)
            }
            _ => shape
                .iter()
                .try_fold(1_u64, |count, extent| count.checked_mul(*extent)),
        }
    }

    /// Bytes a whole tensor of `shape` moves for this element kind: checked
    /// word bytes (words × 4) for a packed word kind, otherwise the checked
    /// element product times the element width.
    pub fn byte_len_for_shape(self, shape: &[u64]) -> Option<u64> {
        self.cell_count_for_shape(shape)?
            .checked_mul(self.width() as u64)
    }

    /// A fixed-layout genus row of `size_bytes` bytes, without validation.
    /// The caller must provide a nonzero, resolved row size within the MIR
    /// struct layout limit before using the kind for encoding or decoding.
    pub const fn record(size_bytes: u32) -> Self {
        Self {
            scalar: ScalarKind::Record(size_bytes),
            lanes: None,
        }
    }

    /// The row width when this is a record element without vector lanes;
    /// `None` for scalar/vector kinds and records with lanes.
    pub fn record_size(self) -> Option<usize> {
        match (self.scalar, self.lanes) {
            (ScalarKind::Record(bytes), None) => Some(bytes as usize),
            _ => None,
        }
    }

    /// Resolve a resource element with its call-site context. A bare
    /// non-native integer (`uK|iK`) is a whole-tensor word kind when the
    /// resource is a tensor (`is_tensor`), and the next native scalar carrier
    /// when it is a count-one scalar slot. Every other type goes through
    /// [`Self::of_with_records`], so uncontexted/genus/dense paths still
    /// refuse packed elements.
    ///
    /// # Errors
    /// Refuses a non-native scalar slot whose next native carrier is 16-bit,
    /// and every refusal `of_with_records` reports.
    pub fn of_resource(
        types: &TypeTable,
        ty: radix_types::TypeId,
        records: &HashMap<radix_types::TypeId, Arc<RecordLayout>>,
        is_tensor: bool,
    ) -> Result<Self, UnsupportedElement> {
        if is_tensor
            && let Some(format) = radix_mir_values::dense::packed_float_of_type(types, ty)
            && matches!(
                (format.is_signed(), format.exp_bits(), format.mant_bits()),
                (false, 8, 0) | (true, 4, 3) | (true, 2, 1)
            )
        {
            return Ok(Self {
                scalar: ScalarKind::PackedWord {
                    bits: format.total_bits(),
                    signed: format.is_signed(),
                },
                lanes: None,
            });
        }
        if let Some((bits, signed)) = radix_mir_values::dense::packed_int_of_type(types, ty) {
            if is_tensor {
                return Ok(Self {
                    scalar: ScalarKind::PackedWord { bits, signed },
                    lanes: None,
                });
            }
            return packed_scalar_carrier(bits, signed)
                .map(|scalar| Self {
                    scalar,
                    lanes: None,
                })
                .ok_or_else(|| {
                    UnsupportedElement::not_yet(
                        "unsupported device element type: packed scalar slot needs a 16-bit carrier",
                        "packed_scalar_slot_carrier_unsupported",
                    )
                });
        }
        Self::of_with_records(types, ty, records)
    }

    /// Like `of`, with the resolved row layout of each record element type
    /// the caller knows (`resolve_struct_layout` needs the validation context a
    /// `TypeTable` alone cannot supply). The record map takes precedence over
    /// scalar/vector resolution; its keys and layouts must belong to `types`.
    /// Only conversion of the row size to `u32` is checked here.
    ///
    /// # Errors
    /// Returns a named refusal for a genus without a supplied layout, an
    /// unrepresentable row size, or any type/width refused by `of`.
    pub fn of_with_records(
        types: &TypeTable,
        ty: radix_types::TypeId,
        records: &HashMap<radix_types::TypeId, Arc<RecordLayout>>,
    ) -> Result<Self, UnsupportedElement> {
        if let Some(layout) = records.get(&ty) {
            let size = u32::try_from(layout.size())
                // target: a device record row is at most a u32 of bytes
                .map_err(|_| UnsupportedElement::impossible("record element row is too wide"))?;
            return Ok(Self::record(size));
        }
        if matches!(types.get(ty), Type::Struct(_)) {
            return Err(UnsupportedElement::not_yet_with_reason(
                "unsupported device element type: genus record without a resolved layout",
                "genus_record_without_resolved_layout",
            ));
        }
        Self::of(types, ty)
    }

    /// Resolve a semantic type to its element kind. A vector type must carry
    /// a literal width of 2, 3 or 4; width 3 requires a four-byte lane. The
    /// record row of a genus type is not resolved here — a `TypeTable` alone
    /// cannot supply the layout — see `of_with_records`.
    ///
    /// # Errors
    /// Returns `UnsupportedElement` for nonliteral or unadmitted widths and
    /// unsupported scalar/lane types; a literal refused width is carried as
    /// the structured `vector_width` fact.
    pub fn of(types: &TypeTable, ty: radix_types::TypeId) -> Result<Self, UnsupportedElement> {
        if let Type::Vector(lane_ty, width) = types.get(ty) {
            let width =
                radix_mir::vector_width::literal_vector_width(*width, types).ok_or_else(|| {
                    UnsupportedElement::not_yet(
                        "vector element width is not a literal",
                        "vector_element_width_not_a_literal",
                    )
                })?;
            if !matches!(width, 2 | 3 | 4) {
                return Err(UnsupportedElement::not_yet_vector_width(
                    &format!(
                        "unsupported device element type: vector width {width} (packed widths are 2, 3, and 4)"
                    ),
                    width,
                    "vector_width_not_admitted",
                ));
            }
            if width == 3 && ScalarKind::of(types, *lane_ty).is_none_or(|lane| lane.width() != 4) {
                return Err(UnsupportedElement::not_yet_vector_width(
                    "unsupported device element type: packed vec3 requires a four-byte lane",
                    width,
                    "packed_vec3_lane_not_four_bytes",
                ));
            }
            let scalar = ScalarKind::of(types, *lane_ty).ok_or_else(|| {
                UnsupportedElement::not_yet(
                    "unsupported device element type: vector lane type",
                    "vector_lane_scalar_unsupported",
                )
            })?;
            if scalar == ScalarKind::F16 {
                return Err(UnsupportedElement::not_yet(
                    "unsupported device element type: F16 vector lane",
                    "f16_vector_lane_unsupported",
                ));
            }
            if scalar == ScalarKind::Bf16 {
                return Err(UnsupportedElement::not_yet(
                    "unsupported device element type: BF16 vector lane",
                    "bf16_vector_lane_unsupported",
                ));
            }
            return Ok(Self {
                scalar,
                lanes: Some(width),
            });
        }
        ScalarKind::of(types, ty)
            .map(|scalar| Self {
                scalar,
                lanes: None,
            })
            .ok_or_else(|| {
                UnsupportedElement::not_yet(
                    "unsupported device element type",
                    "element_type_unsupported",
                )
            })
    }

    /// The zero value of one element: a falsy or zero lane, replicated over
    /// the lanes of a vector element. Used to fill a fresh output tensor no
    /// kernel write has reached yet. Records yield `Int(0)` only as a
    /// placeholder; actual record rows require typed storage, not this value.
    ///
    /// # Errors
    /// Refuses a packed word cell by name: its zero is a whole word range on
    /// the packed word transport, never one per-element value.
    pub fn zero(self) -> Result<Value, UnsupportedElement> {
        if matches!(self.scalar, ScalarKind::PackedWord { .. }) {
            return Err(packed_word_element_refusal());
        }
        let lane = match self.scalar {
            ScalarKind::Bool => Value::Bool(false),
            ScalarKind::F16 | ScalarKind::Bf16 | ScalarKind::F32 | ScalarKind::F64 => {
                Value::Float(0.0)
            }
            ScalarKind::U64 => Value::UInt(0),
            _ => Value::Int(0),
        };
        Ok(match self.lanes {
            None => lane,
            Some(width) => Value::Vector(Rc::new(RefCell::new(vec![lane; usize::from(width)]))),
        })
    }

    /// Append the device bytes of `values`, one element each: each vector
    /// value must carry exactly the element's lane count. `None` on any
    /// value the element cannot carry. On failure `out` retains any prefix,
    /// including lanes already encoded within the failing vector element.
    ///
    /// # Errors
    /// Refuses non-vector values for vector kinds, lane-count mismatches, or any
    /// lane that the scalar encoder cannot represent.
    pub fn encode(self, values: &[Value], out: &mut Vec<u8>) -> Option<()> {
        let Some(width) = self.lanes else {
            return self.scalar.encode(values, out);
        };
        for value in values {
            let Value::Vector(lanes) = value else {
                return None;
            };
            let lanes = lanes.borrow();
            if lanes.len() != usize::from(width) {
                return None;
            }
            self.scalar.encode(&lanes, out)?;
        }
        Some(())
    }

    /// Decode `bytes` into one value per element: a scalar element decodes
    /// cell by cell, a vector element groups each `width`-byte chunk into one
    /// lane vector. A trailing partial element is dropped. Records produce
    /// the scalar decoder's placeholders rather than real record values.
    ///
    /// # Errors
    /// Refuses a packed word cell by name; read packed tensors through their
    /// whole-word transport instead.
    ///
    /// # Panics
    /// Panics when the constructed kind has zero byte width.
    pub fn decode(self, bytes: &[u8]) -> Result<Vec<Value>, UnsupportedElement> {
        if self.lanes.is_none() {
            return self.scalar.decode(bytes);
        }
        bytes
            .chunks_exact(self.width())
            .map(|chunk| {
                self.scalar
                    .decode(chunk)
                    .map(|lanes| Value::Vector(Rc::new(RefCell::new(lanes))))
            })
            .collect()
    }
}

/// Whether a device resource binds a tensor buffer rather than a count-one
/// scalar slot: a non-empty static shape, or an absent shape whose flat count
/// is not a single scalar cell (including runtime-shaped tensors).
pub fn resource_is_tensor(resource: &radix_kir_lower::device_program::DeviceResource) -> bool {
    resource
        .version
        .shape
        .as_ref()
        .map_or(resource.version.element_count != 1, |shape| {
            !shape.is_empty()
        })
}

/// The dense storage kind whose little-endian bytes are exactly this element
/// kind's device bytes: a vector element has none (its lanes are not one dense
/// storage). Boolean cells use their canonical one-byte dense representation.
pub fn dense_kind_of(kind: ElementKind) -> Option<DenseKind> {
    if kind.lanes.is_some() {
        return None;
    }
    dense_kind_of_scalar(kind.scalar)
}

/// Dense scalar carrier and lane count for a vector element; `None` for
/// scalar elements or a lane kind without a typed dense carrier.
pub fn dense_lane_kind_of(kind: ElementKind) -> Option<(DenseKind, u8)> {
    Some((dense_kind_of_scalar(kind.scalar)?, kind.lanes?))
}

/// The dense kind whose little-endian bytes are exactly these scalar cells:
/// `None` for narrow integer cells (no dense kind stores them) and for a record row (its own
/// storage variant, not a `DenseKind`).
fn dense_kind_of_scalar(scalar: ScalarKind) -> Option<DenseKind> {
    Some(match scalar {
        ScalarKind::Bool => DenseKind::Bool,
        ScalarKind::F16 => DenseKind::F16,
        ScalarKind::Bf16 => DenseKind::BF16,
        ScalarKind::F32 => DenseKind::F32,
        ScalarKind::F64 => DenseKind::F64,
        ScalarKind::I8 | ScalarKind::I16 | ScalarKind::U16 => return None,
        ScalarKind::I32 => DenseKind::I32,
        ScalarKind::I64 => DenseKind::I64,
        ScalarKind::U8 => DenseKind::U8,
        ScalarKind::U32 => DenseKind::U32,
        ScalarKind::U64 => DenseKind::U64,
        // A record row is its own storage variant, not a `DenseKind`; a
        // packed word has no per-element dense carrier.
        ScalarKind::Record(_) | ScalarKind::PackedWord { .. } => return None,
    })
}

/// The refusal of a packed word cell on a per-element path: it has no codec
/// of its own and travels only as whole words.
fn packed_word_element_refusal() -> UnsupportedElement {
    UnsupportedElement::not_yet(
        "packed word cells have no per-element codec; read the whole word range",
        "packed_word_element_codec_unsupported",
    )
}

/// The next native scalar carrier of a standalone non-native integer, or
/// `None` for the 9..=16 range (`U16`/`I16` have no device scalar cell).
fn packed_scalar_carrier(bits: u8, signed: bool) -> Option<ScalarKind> {
    Some(match (signed, bits) {
        (true, 1..=8) => ScalarKind::I8,
        (true, 9..=16) => return None,
        (true, 17..=32) => ScalarKind::I32,
        (true, _) => ScalarKind::I64,
        (false, 1..=8) => ScalarKind::U8,
        (false, 9..=16) => return None,
        (false, 17..=32) => ScalarKind::U32,
        (false, _) => ScalarKind::U64,
    })
}

/// Whether `data` is a typed backing whose little-endian bytes are exactly
/// `kind`'s device bytes: the dense kind that matches a scalar element, or a
/// `Record` storage of the same row width for a record element. Equal-width
/// kinds are not aliases, and a vector element has no typed backing.
pub fn backing_is_typed_for(kind: ElementKind, data: &DenseCell) -> bool {
    match kind.record_size() {
        Some(size) => data.record_size() == Some(size),
        None => dense_kind_of(kind).is_some() && data.kind() == dense_kind_of(kind),
    }
}

/// The supported inline-argument scalar kind of one struct-layout scalar.
/// `None` rejects layouts outside the `F32`, `I32`, `U32`, `I64`, `U64` set;
/// this subset is narrower than the tensor element scalar table.
pub fn genus_scalar_kind(scalar: MirScalarLayout) -> Option<ScalarKind> {
    match scalar {
        MirScalarLayout::F32 => Some(ScalarKind::F32),
        MirScalarLayout::I32 => Some(ScalarKind::I32),
        MirScalarLayout::U32 => Some(ScalarKind::U32),
        MirScalarLayout::I64 => Some(ScalarKind::I64),
        MirScalarLayout::U64 => Some(ScalarKind::U64),
        _ => None,
    }
}

/// Pack a genus argument into its parameter bytes: `layout.size` zeroed
/// bytes, each field encoded little-endian at its table offset in table
/// (declaration) order. Padding stays zero. The host value is an unordered
/// field map, so every field is looked up by name; a missing field, a value
/// of the wrong kind or an out-of-range narrowing is an error (the caller
/// reports `E_INVALID_ARGS` before any launch). The inline argument size is
/// capped at `MAX_STRUCT_LAYOUT_BYTES`. `layout` must be a resolved MIR
/// layout with in-bounds field offsets and sizes; field names belong to
/// `interner`. The struct value's definition ID and extra fields are ignored.
///
/// # Errors
/// Returns a string for a non-struct value, oversized layout, absent field,
/// unsupported field encoding, narrowing failure or encoded-width mismatch.
///
/// # Panics
/// Panics if a supplied layout places an encoded field outside `layout.size`,
/// or if a field symbol is outside `interner`'s string table.
pub fn pack_genus(
    value: &Value,
    layout: &MirStructLayout,
    interner: &radix_lexer::Interner,
) -> Result<Vec<u8>, String> {
    pack_genus_expected(value, layout, interner, None)
}

fn pack_genus_expected(
    value: &Value,
    layout: &MirStructLayout,
    interner: &radix_lexer::Interner,
    expected_def: Option<DefId>,
) -> Result<Vec<u8>, String> {
    let Value::Struct(def, fields) = value else {
        return Err("genus argument is not a struct value".to_owned());
    };
    if expected_def.is_some_and(|expected| expected != *def) {
        return Err("nested genus argument has the wrong class identity".to_owned());
    }
    if layout.size > MAX_STRUCT_LAYOUT_BYTES {
        return Err(format!(
            "genus layout of {} bytes exceeds the {MAX_STRUCT_LAYOUT_BYTES}-byte inline argument cap",
            layout.size
        ));
    }
    let fields = fields.borrow();
    let mut bytes = vec![0u8; layout.size as usize];
    for field in &layout.fields {
        let name = interner.resolve(field.name);
        let value = fields
            .get(&field.name)
            .ok_or_else(|| format!("genus argument has no field `{name}`"))?;
        if matches!(field.element, MirDeviceViewElement::Record(_)) {
            let nested_layout = field
                .nested_layout
                .as_deref()
                .ok_or_else(|| format!("genus field `{name}` has no recursive layout"))?;
            let nested_def = field
                .nested_def
                .ok_or_else(|| format!("genus field `{name}` has no nested class identity"))?;
            let encoded = pack_genus_expected(value, nested_layout, interner, Some(nested_def))?;
            if encoded.len() != field.size as usize {
                return Err(format!("genus field `{name}` encodes to the wrong width"));
            }
            let at = field.offset as usize;
            bytes[at..at + encoded.len()].copy_from_slice(&encoded);
            continue;
        }
        let mut encoded = Vec::with_capacity(field.size as usize);
        let (scalar, lanes) = match field.element {
            MirDeviceViewElement::Scalar(scalar) => (scalar, None),
            MirDeviceViewElement::Vector(vector) => (vector.element, Some(vector.width)),
            MirDeviceViewElement::Record(_) | MirDeviceViewElement::PackedInt { .. } => {
                return Err(format!("genus field `{name}` has no device encoding"));
            }
        };
        let kind = genus_scalar_kind(scalar)
            .ok_or_else(|| format!("genus field `{name}` has no device encoding"))?;
        ElementKind {
            scalar: kind,
            lanes,
        }
        .encode(std::slice::from_ref(value), &mut encoded)
        .ok_or_else(|| format!("genus field `{name}` does not match its device type"))?;
        if encoded.len() != field.size as usize {
            return Err(format!("genus field `{name}` encodes to the wrong width"));
        }
        let at = field.offset as usize;
        bytes[at..at + encoded.len()].copy_from_slice(&encoded);
    }
    Ok(bytes)
}

/// The LE element bytes of a typed backing, when its storage kind is
/// exactly the device element kind. `None` keeps the boxed encoding: a
/// `Values` backing, a lane-carrying element, or a storage kind the
/// device kind does not match.
pub fn typed_upload_bytes(kind: ElementKind, data: &DenseCell) -> Option<Vec<u8>> {
    if kind.lanes.is_some() {
        return None;
    }
    if let ScalarKind::PackedWord { bits, signed } = kind.scalar {
        let facts = data.packed_facts()?;
        if facts.bits != bits || facts.signed != signed {
            return None;
        }
        return data.to_bytes_le_be(false);
    }
    if kind.record_size().is_some() {
        return backing_is_typed_for(kind, data)
            .then(|| data.as_le_bytes(0..data.len()))
            .flatten();
    }
    let dense = data.kind()?;
    if ScalarKind::of_dense(dense) != kind.scalar {
        return None;
    }
    data.as_le_bytes(0..data.len())
}

/// Encode a tensor backing for upload; `Values` storage encodes in place, a
/// typed storage through boxed elements when its byte width does not match.
/// Returns the byte capacity of any temporary boxed-element `Vec` used during
/// encoding, or zero when no such temporary is needed. `None` is a codec
/// refusal; `out` may already contain a partially appended encoding.
pub fn encode_backing(kind: ElementKind, data: &DenseCell, out: &mut Vec<u8>) -> Option<usize> {
    if let Some(bytes) = typed_upload_bytes(kind, data) {
        out.extend_from_slice(&bytes);
        return Some(0);
    }
    if let Some(encoded) = data.with_values(|values| kind.encode(values, out)) {
        encoded?;
        Some(0)
    } else {
        let values = data.to_values();
        kind.encode(&values, out)?;
        Some(
            values
                .capacity()
                .saturating_mul(std::mem::size_of::<Value>()),
        )
    }
}

/// Encode one scalar argument into its count-one slot bytes: the value through
/// the element kind's encoding, with `bool` carried as its `u32`/`i32` slot
/// (`false` = 0, `true` = 1). `None` when the value does not match the kind or
/// narrows out of range. Scalar and slot-width admission is the caller's
/// responsibility; this helper itself also accepts vector kinds. Native boolean
/// cells remain one byte; boolean values in numeric slots use that slot's width.
pub fn encode_scalar(value: &Value, kind: ElementKind) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(kind.width());
    encode_scalar_into(value, kind, &mut bytes)?;
    Some(bytes)
}

/// Encode one scalar into reusable caller-owned storage, preserving the bool-to-integer rule.
pub fn encode_scalar_into(value: &Value, kind: ElementKind, out: &mut Vec<u8>) -> Option<()> {
    let value = match value {
        Value::Bool(v) if kind.scalar != ScalarKind::Bool => Value::Int(i64::from(*v)),
        other => other.clone(),
    };
    kind.encode(&[value], out).map(|_| ())
}

/// The inverse of `encode_scalar`: decode one scalar slot. `as_bool`
/// restores a `bool` parameter from its integer slot (any nonzero is `true`);
/// otherwise the slot decodes to the kind's number value. `None` when `bytes`
/// is not exactly one element of `kind`, or `as_bool` is set on a vector or
/// non-integer kind (a native boolean kind is also accepted). The caller must
/// provide a valid, nonzero-width kind as for `ElementKind::decode`.
///
/// # Errors
/// Returns `None` for the length, decode or boolean-conversion refusals above.
pub fn decode_scalar(bytes: &[u8], kind: ElementKind, as_bool: bool) -> Option<Value> {
    if bytes.len() != kind.width() {
        return None;
    }
    let value = kind.decode(bytes).ok()?.pop()?;
    if !as_bool {
        return Some(value);
    }
    match (kind.lanes, value) {
        (None, value @ Value::Bool(_)) => Some(value),
        (None, Value::Int(v)) => Some(Value::Bool(v != 0)),
        (None, Value::UInt(v)) => Some(Value::Bool(v != 0)),
        _ => None,
    }
}

/// The inverse of `pack_genus`: read a genus parameter's bytes back into the
/// `Value::Struct` the runner builds for it. Each field of the layout is
/// decoded little-endian from its table offset and stored under its field
/// name; `def` is the genus definition the struct value carries. Padding is
/// ignored. `bytes` must be exactly `layout.size` long; a field that has no
/// device encoding is an error, as in `pack_genus`. The caller supplies the
/// definition and matching resolved layout; this function does not look up
/// `def` or verify that it owns the layout.
///
/// # Errors
/// Returns a string for a byte-length mismatch, unsupported field kind,
/// out-of-bounds or wrong-width field slice, or failed element decoding.
///
/// # Panics
/// Panics if a field symbol is outside `interner`'s string table.
pub fn unpack_genus(
    bytes: &[u8],
    layout: &MirStructLayout,
    def: DefId,
    interner: &radix_lexer::Interner,
) -> Result<Value, String> {
    unpack_genus_expected(bytes, layout, def, interner)
}

fn unpack_genus_expected(
    bytes: &[u8],
    layout: &MirStructLayout,
    def: DefId,
    interner: &radix_lexer::Interner,
) -> Result<Value, String> {
    if bytes.len() != layout.size as usize {
        return Err(format!(
            "genus bytes are {} long but its layout is {} bytes",
            bytes.len(),
            layout.size
        ));
    }
    let mut fields = Vec::with_capacity(layout.fields.len());
    for field in &layout.fields {
        let name = interner.resolve(field.name);
        if matches!(field.element, MirDeviceViewElement::Record(_)) {
            let nested_layout = field
                .nested_layout
                .as_deref()
                .ok_or_else(|| format!("genus field `{name}` has no recursive layout"))?;
            let nested_def = field
                .nested_def
                .ok_or_else(|| format!("genus field `{name}` has no nested class identity"))?;
            let at = field.offset as usize;
            let end = at + field.size as usize;
            let raw = bytes
                .get(at..end)
                .filter(|raw| raw.len() == nested_layout.size as usize)
                .ok_or_else(|| format!("genus field `{name}` lies outside the genus bytes"))?;
            let value = unpack_genus_expected(raw, nested_layout, nested_def, interner)?;
            fields.push((field.name, value));
            continue;
        }
        let (scalar, lanes) = match field.element {
            MirDeviceViewElement::Scalar(scalar) => (scalar, None),
            MirDeviceViewElement::Vector(vector) => (vector.element, Some(vector.width)),
            MirDeviceViewElement::Record(_) | MirDeviceViewElement::PackedInt { .. } => {
                return Err(format!("genus field `{name}` has no device encoding"));
            }
        };
        let kind = genus_scalar_kind(scalar)
            .ok_or_else(|| format!("genus field `{name}` has no device encoding"))?;
        let kind = ElementKind {
            scalar: kind,
            lanes,
        };
        let at = field.offset as usize;
        let end = at + field.size as usize;
        let raw = bytes
            .get(at..end)
            .filter(|raw| raw.len() == kind.width())
            .ok_or_else(|| format!("genus field `{name}` lies outside the genus bytes"))?;
        let value = kind
            .decode(raw)
            .map_err(|refusal| format!("genus field `{name}`: {}", refusal.message))?
            .pop()
            .ok_or_else(|| format!("genus field `{name}` does not decode"))?;
        fields.push((field.name, value));
    }
    Ok(Value::Struct(
        def,
        Rc::new(RefCell::new(fields.into_iter().collect())),
    ))
}

#[cfg(test)]
#[path = "element_test.rs"]
mod element_test;
