//! Explicit conversion emission for scalar, text, and collection values.
//!
//! `expr.rs` and conversion-assignment handling in `stmt.rs` supply an analyzed source expression,
//! target `TypeId`, resolved hint symbols, and an optional recovery expression. All IDs and symbols
//! must use the emitter's type table and name catalog. `expr.rs` selects inferred ASCII capacities
//! before entering here; resolved `ordo` routes go to `enumeration.rs`, and implicit store nodes
//! use the store machinery rather than this dispatcher. This module does not repeat typechecking.
//!
//! The result is a C expression `Operand`; routines also claim temporary names, intern literals,
//! register runtime facilities, and sometimes mark the result as already range-checked in
//! `Operand::stored`. `helpers.rs` records allocation requirements; `lib.rs` uses them to decide
//! whether to re-emit with an arena parameter. C runtime operations live in `runtime/c/faber.h`,
//! not here. GNU statement expressions keep attempt/status temporaries local to the conversion
//! while yielding one value that enclosing expression and store emission can consume.
//!
//! Total conversions use casts, identity expressions, or allocation helpers. Checked numeric,
//! ASCII, byte-text, and bounded-list conversions use statement expressions to retain status and
//! select a lazy recovery branch, or emit a runtime failure when recovery is absent. Decimal
//! stores additionally route failures through the active error channel. Recovery is not universal:
//! bounded-text checks without recovery and decimal parsing/rounding paths call trapping helpers
//! directly, and width-changing list conversions refuse recovery. Individual methods describe
//! these differences.
//!
//! Where recovery is supported, its expression is translated during emission even though the
//! generated C evaluates it only on failure. Its helpers, literals, and possible effects must
//! therefore be retained even when the source conversion usually succeeds. `Operand::effect`
//! controls sibling ordering; it is not a promise that an unmarked conversion cannot allocate,
//! trap, or leave through a decimal error channel. Runtime-support requirements separately drive
//! arena discovery.
//!
//! Unsupported class pairs, missing literal ASCII capacities, unsuitable hints, and invalid
//! recovery classes return structured `CodegenError` values. Capacity probes for other bounded
//! types can return no literal without issuing an error themselves; callers must supply resolved
//! bounds for the corresponding bounded checks to be selected. Type and index IDs must be valid
//! in the emitter's table (lookups can panic), and alias chains must terminate. Emitter mutations
//! are not rolled back on error; the caller abandons the enclosing emission rather than publishing
//! partial C. No files are written, external tools launched, or runtime conversions executed here.

use crate::Emitter;
use crate::error::{impossible, not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, IntWidth, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::hints::{self, EndianHint};
use radix_hir::HirExpression;
use radix_lexer::Symbol;
use radix_types::{BitsWidth, NumericWidth, Primitive, Type, TypeId};

/// Runtime payload for an out-of-range decimal store, shared by channel and trap emission.
///
/// Kept as one string so local handlers, a function's alternate exit, and the terminal trap
/// report the same failure regardless of which control-flow path receives it.
const DECIMAL_STORE_OUT_OF_RANGE: &str = "text to integer conversion out of range";

/// Runtime failure-message family, separate from the status returned by a conversion attempt.
#[derive(Clone, Copy)]
enum Kind {
    /// Parse text into a range-checked integer.
    TextInt,
    /// Parse text as binary64, optionally narrowed to binary32.
    TextFloat,
    /// Range-check an integer for another integer cell.
    IntInt,
    /// Round a floating-point value and check the resulting integer's range.
    FloatInt,
    /// Parse a character as one ASCII decimal digit.
    CharInt,
    /// Narrow an arbitrary-precision integer to an integer cell.
    MagnusInt,
}

impl Kind {
    /// C constant selecting the message family passed to `faber_conv_fail`.
    fn constant(self) -> &'static str {
        match self {
            Kind::TextInt => "FABER_CONV_TEXT_INT",
            Kind::TextFloat => "FABER_CONV_TEXT_FLOAT",
            Kind::IntInt | Kind::MagnusInt => "FABER_CONV_INT_INT",
            Kind::FloatInt => "FABER_CONV_FLOAT_INT",
            Kind::CharInt => "FABER_CONV_CHAR_INT",
        }
    }
}

/// Integer storage width in bits for plain and sized integer classes.
///
/// `Ty::Int` is signed 64-bit. `None` excludes raw bits, modular/saturating words, and all
/// non-integer classes: sharing a C carrier does not admit them as plain integer conversions.
fn int_width_for_class(class: Ty) -> Option<u8> {
    match class {
        Ty::Sized(IntWidth::I8 | IntWidth::U8) => Some(8),
        Ty::Sized(IntWidth::I16 | IntWidth::U16) => Some(16),
        Ty::Sized(IntWidth::I32 | IntWidth::U32) => Some(32),
        Ty::Int | Ty::Sized(IntWidth::U64) => Some(64),
        _ => None,
    }
}

/// Bit count of a raw-bits class, used to compare views and derive list element byte sizes.
fn bits_width(width: radix_types::BitsWidth) -> u8 {
    width.bits_u8()
}

/// Return the named refusal for a recognized scalar bit-view pair with unequal storage widths.
///
/// `source == None` means no classified source type is available, so this probe returns `None`.
/// `None` also covers same-width pairs and unrelated class pairs; it is not proof that the
/// conversion is supported. Callers still dispatch the actual conversion and reject other cases.
/// This pure probe performs no value conversion and does not compare numeric ranges.
pub(crate) fn bits_conversion_width_mismatch(
    source: Option<Ty>,
    target: Ty,
) -> Option<&'static str> {
    let source = source?;
    match (source, target) {
        (Ty::Bits(from), Ty::Bits(to)) if from != to => {
            Some("raw bits conversion at a different width")
        }
        (Ty::Bits(from), Ty::Int | Ty::Sized(_))
            if int_width_for_class(target) != Some(bits_width(from)) =>
        {
            Some("raw bits to integer conversion at a different width")
        }
        (Ty::Int | Ty::Sized(_), Ty::Bits(to))
            if int_width_for_class(source) != Some(bits_width(to)) =>
        {
            Some("integer to raw bits conversion at a different width")
        }
        (Ty::Bits(from), Ty::Float32) if bits_width(from) != 32 => {
            Some("raw bits to float conversion at a different width")
        }
        (Ty::Bits(from), Ty::Float) if bits_width(from) != 64 => {
            Some("raw bits to float conversion at a different width")
        }
        (Ty::Float32, Ty::Bits(to)) if bits_width(to) != 32 => {
            Some("float to raw bits conversion at a different width")
        }
        (Ty::Float, Ty::Bits(to)) if bits_width(to) != 64 => {
            Some("float to raw bits conversion at a different width")
        }
        _ => None,
    }
}

/// Whether this source originates in `valor`, which grants natural defaults while decoding a genus.
fn valor_origin(types: &radix_types::TypeTable, mut ty: TypeId) -> bool {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
            Type::Primitive(Primitive::Value) => return true,
            _ => return false,
        }
    }
}

/// Inclusive bounds of a plain/sized integer target, plus whether its result needs `Value::Exact`.
///
/// Only `u64` sets the final flag: its full range cannot use the signed `int64_t` operand carrier.
/// `None` means the class is not handled by the checked integer conversion path.
fn int_target(class: Ty) -> Option<(i128, i128, bool)> {
    match class {
        Ty::Int => Some((i128::from(i64::MIN), i128::from(i64::MAX), false)),
        Ty::Sized(width) => {
            let (low, high) = width.range();
            Some((low, high, width == IntWidth::U64))
        }
        _ => None,
    }
}

/// Preserve the source and target list spellings in a structured C-target refusal.
///
/// Width-changing-list failures use this common description for missing hints, unsupported
/// element families, recovery, or incompatible shapes rather than falling back to a C cast.
fn list_width_refusal(from: &str, to: &str) -> CodegenError {
    not_yet(&format!(
        "width-changing list conversion from {from} to {to}"
    ))
}

/// Find a bounded array's element ID after peeling aliases and access markers.
fn bounded_array_element_type(types: &radix_types::TypeTable, mut ty: TypeId) -> Option<TypeId> {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::BoundedArray { element, .. } => return Some(*element),
            _ => return None,
        }
    }
}

/// Find an unbounded array's element ID after peeling aliases and access markers.
///
/// Bounded arrays and non-arrays return `None`. All IDs must be valid in `types`; alias chains
/// must terminate because this lookup has no cycle detection.
fn list_element_type(types: &radix_types::TypeTable, mut ty: TypeId) -> Option<TypeId> {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Array(element) => return Some(*element),
            _ => return None,
        }
    }
}

/// Classify a supported byte-view list element as `(C element family, byte width)`.
///
/// Accepts raw bits of any represented width, and unsigned `u16`, `u32`, or `u64`; `u8` is not
/// the byte-list endpoint used here. Aliases and access markers are peeled. Other types return
/// `None`, including signed integers. IDs and alias chains obey `list_element_type`'s contract.
fn bytes_list_element(types: &radix_types::TypeTable, mut ty: TypeId) -> Option<(Elem, usize)> {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Bits(width) => {
                let elem = Elem::Bits(*width);
                return Some((elem, usize::from(bits_width(*width) / 8)));
            }
            Type::SizedNumeric(Primitive::Int, width) => {
                let (width, bytes) = match width {
                    NumericWidth::U16 => (IntWidth::U16, 2),
                    NumericWidth::U32 => (IntWidth::U32, 4),
                    NumericWidth::U64 => (IntWidth::U64, 8),
                    _ => return None,
                };
                return Some((Elem::Sized(width), bytes));
            }
            _ => return None,
        }
    }
}

/// Whether a type is the dedicated bounded byte-list shape, following aliases and access markers.
pub(crate) fn is_bounded_byte_list_type(types: &radix_types::TypeTable, mut ty: TypeId) -> bool {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::BoundedBytes { .. } => return true,
            _ => return false,
        }
    }
}

/// Whether a type is an unbounded `list<b8>` target, following aliases and access markers.
fn is_unbounded_byte_list_type(types: &radix_types::TypeTable, mut ty: TypeId) -> bool {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Array(element) => return is_b8_type(types, *element),
            _ => return false,
        }
    }
}

/// Whether a type is a byte-list source: `list<b8>` or `list<b8, size N>`.
fn is_byte_list_type(types: &radix_types::TypeTable, ty: TypeId) -> bool {
    is_bounded_byte_list_type(types, ty) || is_unbounded_byte_list_type(types, ty)
}

fn is_b8_type(types: &radix_types::TypeTable, mut ty: TypeId) -> bool {
    loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Bits(BitsWidth::B8) => return true,
            _ => return false,
        }
    }
}

/// C scalar storage type and byte width accepted by scalar-to-bounded-octeti conversion.
fn byte_scalar_representation(class: Ty) -> Option<(&'static str, usize)> {
    match class {
        Ty::Int => Some(("int64_t", 8)),
        Ty::Sized(IntWidth::I16) => Some(("int16_t", 2)),
        Ty::Sized(IntWidth::I32) => Some(("int32_t", 4)),
        Ty::Sized(IntWidth::U16) => Some(("uint16_t", 2)),
        Ty::Sized(IntWidth::U32) => Some(("uint32_t", 4)),
        Ty::Sized(IntWidth::U64) => Some(("uint64_t", 8)),
        Ty::Float32 => Some(("float", 4)),
        Ty::Float => Some(("double", 8)),
        _ => None,
    }
}

/// Decode one supported scalar from an endian-ordered byte list, using `bits` as its u64 pattern.
pub(crate) fn byte_scalar_decode(class: Ty, bits: &str) -> Option<(usize, String)> {
    let (width, decoded) = match class {
        Ty::Int => (8, format!("faber_bits_read_i64((uint64_t){bits})")),
        Ty::Sized(IntWidth::I16) => (
            2,
            format!("((int64_t)faber_bits_read_i16((uint16_t){bits}))"),
        ),
        Ty::Sized(IntWidth::I32) => (
            4,
            format!("((int64_t)faber_bits_read_i32((uint32_t){bits}))"),
        ),
        Ty::Sized(IntWidth::U16) => (
            2,
            format!("((int64_t)faber_bits_read_u16((uint16_t){bits}))"),
        ),
        Ty::Sized(IntWidth::U32) => (
            4,
            format!("((int64_t)faber_bits_read_u32((uint32_t){bits}))"),
        ),
        Ty::Sized(IntWidth::U64) => (
            8,
            format!("((faber_i128)faber_bits_read_u64((uint64_t){bits}))"),
        ),
        Ty::Float32 => (4, format!("faber_f32_of_bits((uint32_t){bits})")),
        Ty::Float => (8, format!("faber_f64_of_bits((uint64_t){bits})")),
        _ => return None,
    };
    Some((width, decoded))
}

/// Recognize an unbounded byte-list/ASCII conversion, following aliases and access markers.
///
/// ASCII and text share a C carrier, but narrowing arbitrary text bytes to ASCII must validate
/// every byte rather than using the more permissive UTF-8 text decoder.
fn is_byte_ascii_conversion(
    types: &radix_types::TypeTable,
    source: TypeId,
    target: TypeId,
) -> bool {
    let is_ascii = |mut ty| loop {
        ty = types.peel_access_marker(ty).1;
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Ascii) => return true,
            _ => return false,
        }
    };
    let is_byte_list = |ty| {
        list_element_type(types, ty).is_some_and(|element| {
            classify(types, element).is_ok_and(|class| class == Ty::Bits(BitsWidth::B8))
        })
    };
    (is_byte_list(source) && is_ascii(target)) || (is_ascii(source) && is_byte_list(target))
}

impl Emitter<'_> {
    /// Dispatch an explicit conversion and return its emitted expression and value class.
    ///
    /// The source and target must be semantically compatible analyzed HIR. Hint symbols use
    /// this emitter's catalog; empty `params` supplies only the path-specific defaults. A
    /// `Some(recovery)` expression is emitted into a lazy failure branch on paths that support
    /// recovery, not evaluated by the emitter. `None` selects that path's runtime failure policy.
    /// Total paths need no recovery and can ignore a supplied expression. Literal bounded targets
    /// and byte/list routes are examined before general scalar classification so their capacities
    /// and representations are retained. The final bounded-text wrapper applies only to the
    /// general scalar path; the earlier collection, ASCII, and byte-text paths return directly.
    /// This dispatch does not enforce every semantic property of a target solely from its `Ty`.
    ///
    /// # Errors
    /// Rejects unsupported types or class pairs, mismatched scalar bit widths, unsupported list
    /// routes, unresolved ASCII capacities, missing required hints, or an incompatible recovery
    /// class. Expression-emission errors propagate. General scalar results inherit the source
    /// effect; path-specific helpers may also combine recovery effects, which callers preserve.
    ///
    /// # Panics
    /// Panics if a type or capacity index reached during dispatch is outside the corresponding
    /// arena in the emitter's type table. Alias walks require terminating chains.
    pub(crate) fn conversion(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        // A direct generator call materializes before the ordinary list
        // conversion path: drain its frame into a list of the yielded element
        // class, then reuse that path. Every other cursor-valued expression keeps
        // its cursor-type refusal.
        if let Ok(Ty::List(target_elem)) = classify(self.type_view(), target)
            && let Some(collected) = self.collect_generator_call(source)?
        {
            let Value::List(element) = collected.value else {
                return Err(unsupported("misclassified collected generator value"));
            };
            if element == target_elem {
                return Ok(collected);
            }
            return self.collection_conversion(collected, Ty::List(target_elem), params, recovery);
        }
        let source_precision = source
            .ty
            .and_then(|ty| crate::ty::instans_precision(self.types, ty));
        let target_precision = crate::ty::instans_precision(self.types, target);
        // Only an implicit store node names the store a ranged trap reports; an
        // authored conversion into a ranged cell has no such site yet.
        if self.type_view().ranged_int_parts(target).is_some() {
            return Err(not_yet("conversion into a ranged integer cell"));
        }
        if source_precision.is_some() && target_precision.is_none() {
            return Err(not_yet("time instant type"));
        }
        // A stored range converts by materialization (`↦ list<int>` or a 1-d tensor);
        // other targets refuse rather than reinterpreting the carrier's struct.
        if matches!(
            source.ty.map(|ty| classify(self.type_view(), ty).ok()),
            Some(Some(Ty::Range))
        ) {
            let class = classify(self.type_view(), target)?;
            if let Ty::List(elem) = class {
                return self.range_materialize_list(source, elem);
            }
            if let Ty::Tensor(element) = class {
                return self.range_materialize_tensor(source, target, element);
            }
            return Err(not_yet("conversion of a range value to this target"));
        }
        if let Some(precision) = target_precision {
            return self.instans_conversion(source, precision, source_precision, recovery);
        }
        if let Ty::Matrix(element, rows, columns) = classify(self.type_view(), target)? {
            return self.matrix_conversion(source, element, rows, columns);
        }
        if let Some(value) = self.tensor_conversion(source, target, params, recovery)? {
            return Ok(value);
        }
        if let Ok(Ty::Vector(element, width)) = classify(self.type_view(), target) {
            return self.vector_conversion(source, (element, width), params, recovery);
        }
        if let Some(capacity) = self.bounded_byte_capacity(target)? {
            let value = self.expr(source)?;
            if value.value == Value::List(Elem::Bits(BitsWidth::B8)) {
                return self.bounded_bytes_copy(&value, capacity, recovery);
            }
            let Some(source_ty) = source.ty else {
                return Err(unsupported(
                    "bounded octeti conversion without a source type",
                ));
            };
            let source_class = classify(self.type_view(), source_ty)?;
            return self.scalar_to_bounded_bytes(&value, source_class, capacity, params);
        }
        if source
            .ty
            .is_some_and(|ty| is_bounded_byte_list_type(self.types, ty))
            && is_unbounded_byte_list_type(self.types, target)
        {
            let value = self.expr(source)?;
            return Ok(self.bounded_bytes_to_unbounded(&value));
        }
        // A bounded list widens to an unbounded list of the same element class by copying
        // into growable storage; the source keeps its own length. An element-class change
        // falls through to the dispatch's named refusals and representation-view routes.
        if let Some(source_ty) = source.ty
            && let Some(source_elem) = bounded_array_element_type(self.types, source_ty)
            && let Some(target_elem) = list_element_type(self.types, target)
            && classify(self.type_view(), source_elem).ok()
                == classify(self.type_view(), target_elem).ok()
        {
            let value = self.expr(source)?;
            let Value::List(elem) = value.value else {
                return Err(not_yet("bounded list widening from a non-list carrier"));
            };
            if elem.ty() != classify(self.type_view(), target_elem)? {
                return Err(unsupported(
                    "bounded list widening of another element class",
                ));
            }
            return self.bounded_list_to_unbounded(&value, elem);
        }
        if let Some((element, capacity)) = self.bounded_list_target(target) {
            let value = self.expr(source)?;
            let Value::List(elem) = value.value else {
                return Err(not_yet("conversion to a bounded list from a non-list"));
            };
            if classify(self.type_view(), element)? != elem.ty() {
                return Err(not_yet(
                    "conversion to a bounded list of another element class",
                ));
            }
            return self.bounded_list(&value, elem, capacity, recovery);
        }
        // Bounded ASCII shares the counted-text carrier, but its literal capacity must remain
        // visible here. An inference hole cannot be treated as an unconstrained text conversion.
        if self.is_bounded_ascii(target) {
            let Some(capacity) = self.ascii_capacity(target) else {
                return Err(not_yet(
                    "bounded ascii with a capacity that is not a literal",
                ));
            };
            let value = self.expr(source)?;
            if matches!(value.value, Value::Int | Value::Exact) {
                return self.ascii_pack(&value, capacity, params, recovery);
            }
            if value.value == Value::Text {
                return self.ascii_resize(&value, capacity, recovery);
            }
            return Err(not_yet("conversion to bounded ascii from this value"));
        }
        // Text uses UTF-8 bytes. A UTF-16/UTF-32 list cannot become text by a cast or by showing
        // its elements, so reject those pairs rather than silently changing the encoding.
        if let Some(source_ty) = source.ty {
            if radix_codegen_shared::is_byte_text_conversion(self.types, source_ty, target) {
                let value = self.expr(source)?;
                return if matches!(value.value, Value::List(_)) {
                    self.bytes_text_decode(&value, recovery)
                } else {
                    Ok(self.text_bytes_encode(&value))
                };
            }
            if is_byte_ascii_conversion(self.types, source_ty, target) {
                let value = self.expr(source)?;
                return if matches!(value.value, Value::List(_)) {
                    self.bytes_ascii_decode(&value, recovery)
                } else {
                    Ok(self.text_bytes_encode(&value))
                };
            }
            if radix_codegen_shared::list_text_conversion(self.types, source_ty, target).is_some() {
                return Err(not_yet("list of raw bits and text"));
            }
            let float_bits_view = source.ty.is_some_and(|source_ty| {
                let source_elem = list_element_type(self.types, source_ty);
                let target_elem = list_element_type(self.types, target);
                match (source_elem, target_elem) {
                    (Some(source_elem), Some(target_elem)) => matches!(
                        (
                            classify(self.type_view(), source_elem).ok(),
                            classify(self.type_view(), target_elem).ok(),
                        ),
                        (Some(Ty::Bits(BitsWidth::B32)), Some(Ty::Float32),)
                            | (Some(Ty::Float32), Some(Ty::Bits(BitsWidth::B32)),)
                            | (Some(Ty::Bits(BitsWidth::B64)), Some(Ty::Float),)
                            | (Some(Ty::Float), Some(Ty::Bits(BitsWidth::B64)),)
                    ),
                    _ => false,
                }
            });
            if !float_bits_view
                && let Some((from, to)) =
                    radix_codegen_shared::list_width_change(self.types, source_ty, target)
            {
                let Some(be) = self.endian_hint(params) else {
                    return Err(list_width_refusal(&from, &to));
                };
                return self.bits_list_width_change(
                    source,
                    target,
                    &from,
                    &to,
                    be,
                    recovery.is_some(),
                );
            }
        }
        if let Some(source_ty) = source.ty
            && is_byte_list_type(self.types, source_ty)
            && byte_scalar_decode(classify(self.type_view(), target)?, "faber_bytes_bits").is_some()
        {
            return self.bytes_to_scalar(source, target, params, recovery);
        }
        let class = classify(self.type_view(), target)?;
        if let (Some(source_ty), Ty::List(target_elem)) = (source.ty, class)
            && let Ty::Vector(element, width) = classify(self.type_view(), source_ty)?
        {
            if target_elem != crate::vector::list_element(element) {
                return Err(unsupported("vector to list element mismatch"));
            }
            return self.vector_to_list(source, element, width);
        }
        if class == Ty::Regex {
            return self.regex_conversion(source, recovery);
        }
        let value = self.store_source(source, class)?;
        // A path through a `ref`/`mut` parameter reads the caller's cell, so the
        // conversion sees the payload class rather than the scalar reference
        // (`classify` refuses a scalar reference at storage boundaries).
        let source_class = source
            .ty
            .map(|ty| classify(self.type_view(), self.types.peel_access_marker(ty).1))
            .transpose()?;
        if value.value == Value::BigInt && class == Ty::List(Elem::Bits(BitsWidth::B8)) {
            return self.magnus_to_bytes(&value, params);
        }
        if value.value == Value::List(Elem::Bits(BitsWidth::B8)) && class == Ty::BigInt {
            return self.bytes_to_magnus(&value, params);
        }
        if value.value == Value::Dynamic || class == Ty::Value {
            let allow_missing_defaults = source
                .ty
                .is_some_and(|source_ty| valor_origin(self.types, source_ty));
            return self.valor_conversion(
                value,
                source_class,
                class,
                recovery,
                allow_missing_defaults,
            );
        }
        if source_class == Some(Ty::Char) && matches!(class, Ty::Int | Ty::Sized(_)) {
            if params
                .iter()
                .any(|param| radix_types::is_code_point_hint(self.names.resolve_symbol(*param)))
            {
                if class != Ty::Sized(IntWidth::U32) {
                    return Err(not_yet("character code-point conversion to a non-u32 type"));
                }
                let mut operand = self.decode_char_text(&value);
                operand.stored = Some(class);
                return Ok(operand);
            }
            // Single-character string literals remain `Value::Text` pointers for
            // string operations; decode the scalar before `character_to_int`, or let
            // radix-hinted parses take the text-to-integer path.
            let has_radix_hint = params
                .iter()
                .any(|param| matches!(self.names.resolve_symbol(*param), "hex" | "bin" | "oct"));
            if !(value.value == Value::Text && has_radix_hint) {
                let decoded = self.decode_char_text(&value);
                return self.character_to_int(&decoded, class, recovery);
            }
        }
        if let Some(construct) = bits_conversion_width_mismatch(source_class, class) {
            // language: bN conversions are explicit and exact-width, with no mixing
            return Err(impossible(construct));
        }
        let source_effect = value.effect;
        // A character is already a validated Unicode scalar. Its text conversion encodes
        // exactly that scalar rather than formatting its numeric code point. Single-character
        // string literals already carry counted `Value::Text` bytes.
        let operand =
            if source_class == Some(Ty::Char) && value.value != Value::Text && class == Ty::Text {
                self.support.need(Helper::TextAlloc);
                Operand::new(
                    format!("faber_char_text(faber_a, (uint32_t)({}))", value.text),
                    Value::Text,
                )
            } else {
                self.bits_scalar_conversion(value, class, source_class, params, recovery)?
            };
        let mut effect = source_effect || operand.effect;
        // `textus ↦ string<N>`: the capacity check is a runtime store. An authored recovery must
        // receive the overflow branch, so bind the source once and select the fallback lazily.
        let operand = match self.text_capacity(target) {
            Some(capacity) if operand.value == Value::Text => {
                self.support.need(Helper::TextRead);
                if let Some(recovery) = recovery {
                    let fallback = self.expr(recovery)?;
                    if fallback.value != Value::Text {
                        return Err(unsupported("recovery value of a different class"));
                    }
                    effect |= fallback.effect;
                    let value = format!("faber_v{}", self.temps);
                    self.temps += 1;
                    Operand::new(
                        format!(
                            "(__extension__ ({{ faber_text {value} = {}; faber_text_length({value}) <= {capacity} ? {value} : {}; }}))",
                            operand.text, fallback.text
                        ),
                        Value::Text,
                    )
                } else {
                    Operand::new(
                        format!("faber_bounded_text({}, {capacity})", operand.text),
                        Value::Text,
                    )
                }
            }
            _ => operand,
        };
        Ok(operand.with_effect(effect))
    }

    /// Compile text to a regex carrier and route scanner rejection through Faber's error channel.
    ///
    /// The C matcher is intentionally unavailable, but conversion is failable and must validate
    /// the dialect at the conversion boundary. The runtime scanner keeps malformed patterns on
    /// the carrier for literal/display-only uses; this explicit conversion turns its diagnostic
    /// into the same text payload used by `⇥` and `cape`.
    pub(crate) fn regex_conversion(
        &mut self,
        source: &HirExpression,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        if recovery.is_some() {
            return Err(not_yet("regex conversion with recovery"));
        }
        let value = self.expr(source)?;
        if value.value != Value::Text {
            return Err(not_yet("conversion to regex from this value"));
        }
        self.support.need(Helper::Regex);
        let n = self.temps;
        self.temps += 1;
        let result = format!("faber_regex_value{n}");
        let failure = self.regex_conversion_failure(&format!("{result}->error"));
        let text = format!(
            "(__extension__ ({{ faber_regex *{result} = faber_regex_from_text(faber_a, {}); \
             if ({result}->error != NULL) {{ {failure} }} {result}; }}))",
            value.text
        );
        Ok(Operand::new(text, Value::Regex).with_effect(true))
    }

    /// Route a regex scanner diagnostic through the nearest handler, function channel, or trap.
    fn regex_conversion_failure(&mut self, payload: &str) -> String {
        if let Some(channel) = self.channels.last().cloned() {
            self.channel_handlers.insert(channel.clone());
            return format!(
                "{channel} = (faber_chan){{true, (const void *)({payload})}}; \
                 goto {channel}_handler;"
            );
        }
        let caller_has_channel = self
            .current
            .and_then(|current| self.functions.get(&current))
            .is_some_and(|current| current.err.is_some());
        if caller_has_channel {
            return format!(
                "*faber_e = (faber_chan){{true, (const void *)({payload})}}; goto faber_fail;"
            );
        }
        self.support.need(Helper::Trap);
        format!("faber_trap({payload});")
    }

    /// Convert a text wire to the C instant carrier at its declared precision.
    ///
    /// The carrier is epoch nanoseconds, matching the shared runtime contract. Invalid text
    /// from a dynamic value follows the active error channel or the local recovery expression.
    fn instans_conversion(
        &mut self,
        source: &HirExpression,
        precision: u8,
        source_precision: Option<u8>,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let value = self.expr(source)?;
        if let Some(_source_precision) = source_precision {
            if value.value != Value::Int {
                return Err(not_yet("instant conversion from a non-instant carrier"));
            }
            self.support.need_ints();
            return Ok(Operand::new(
                format!("faber_instans_truncate({}, {precision})", value.text),
                Value::Int,
            )
            .with_effect(value.effect));
        }
        if value.value == Value::Dynamic {
            self.support.need(Helper::Dynamic);
            self.support.need_ints();
            let temp = format!("faber_instans_result_{}", self.temps);
            self.temps += 1;
            let failure = if let Some(recovery) = recovery {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::Int {
                    return Err(not_yet("time instant recovery value"));
                }
                format!("{temp} = {};", fallback.text)
            } else {
                self.fault_route("\"value to instant conversion failed\"")
            };
            return Ok(Operand::new(
                format!(
                    "(__extension__ ({{ int64_t {temp} = 0; if (!faber_instans_try_from_valor({}, {precision}, &{temp})) {{ {failure} }} {temp}; }}))",
                    value.text
                ),
                Value::Int,
            )
            .with_effect(true));
        }
        if value.value != Value::Text && value.value != Value::Dynamic {
            return Err(not_yet("time instant type"));
        }
        self.support.need_ints();
        Ok(Operand::new(
            format!("faber_instans_from_text({}, {precision})", value.text),
            Value::Int,
        )
        .with_effect(value.effect))
    }

    /// Emit a same-width scalar bit-pattern view, or delegate a non-view pair.
    ///
    /// The dispatcher has already rejected recognized cross-width pairs. `source_class` is
    /// necessary because `Value::Int`/`Exact` alone cannot distinguish raw bits from integers.
    /// Unsigned casts preserve integer low bits; runtime copy helpers read signed or floating
    /// representations without C's implementation-defined signed cast or aliasing violations.
    /// Unmatched cases retain the plain conversion path's hint and recovery policy. Views do not
    /// establish a new numeric-range proof: copying a representation is not checked narrowing.
    /// The outer dispatcher restores the source effect flag on freshly constructed operands.
    fn bits_scalar_conversion(
        &mut self,
        value: Operand,
        class: Ty,
        source_class: Option<Ty>,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let operand = match (value.value, class) {
            // Raw bits are a same-width view of an integer's low-width
            // pattern. C's conversion to an unsigned cell is defined modulo
            // 2^N, including negative signed sources.
            (Value::Int | Value::Exact, Ty::Bits(width))
                if source_class.and_then(int_width_for_class) == Some(bits_width(width)) =>
            {
                let c_type = crate::ty::int_width_of_bits(width).c_type();
                Operand::new(format!("(({c_type})({}))", value.text), Value::from(class))
            }
            // A bN-to-bN conversion preserves the already unsigned carrier.
            (Value::Int | Value::Exact, Ty::Bits(width))
                if source_class == Some(Ty::Bits(width)) =>
            {
                value
            }
            // Reading raw bits into an integer must copy the representation:
            // an out-of-range unsigned-to-signed C cast is implementation-defined.
            (Value::Int | Value::Exact, Ty::Int)
                if source_class == Some(Ty::Bits(radix_types::BitsWidth::B64)) =>
            {
                Operand::new(format!("faber_bits_read_i64({})", value.text), Value::Int)
            }
            (Value::Int | Value::Exact, Ty::Sized(width)) if matches!(source_class, Some(Ty::Bits(bits)) if int_width_for_class(Ty::Sized(width)) == Some(bits_width(bits))) =>
            {
                // The read returns the width's own C type; the carrier is the wide one.
                let carrier = if matches!(Value::from(class), Value::Exact) {
                    "faber_i128"
                } else {
                    "int64_t"
                };
                Operand::new(
                    format!(
                        "(({carrier})faber_bits_read_{}({}))",
                        width.marker(),
                        value.text
                    ),
                    Value::from(class),
                )
            }
            (Value::Float32, Ty::Bits(radix_types::BitsWidth::B32))
                if source_class == Some(Ty::Float32) =>
            {
                Operand::new(
                    format!("faber_bits_of_f32({})", value.text),
                    Value::from(class),
                )
            }
            (Value::Float, Ty::Bits(radix_types::BitsWidth::B64))
                if source_class == Some(Ty::Float) =>
            {
                Operand::new(
                    format!("faber_bits_of_f64({})", value.text),
                    Value::from(class),
                )
            }
            (Value::Int | Value::Exact, Ty::Float32)
                if source_class == Some(Ty::Bits(radix_types::BitsWidth::B32)) =>
            {
                Operand::new(format!("faber_f32_of_bits({})", value.text), Value::Float32)
            }
            (Value::Int | Value::Exact, Ty::Float)
                if source_class == Some(Ty::Bits(radix_types::BitsWidth::B64)) =>
            {
                Operand::new(format!("faber_f64_of_bits({})", value.text), Value::Float)
            }
            _ => return self.plain_scalar_conversion(value, class, params, recovery),
        };
        Ok(operand)
    }

    /// Emit total scalar casts and display conversions, delegating unmatched pairs.
    ///
    /// Float narrowing is a C cast. Numeric text may allocate; truth text uses the configured
    /// display tokens. These cases do not inspect recovery or hints, and do not supply a failure
    /// branch. The caller restores the source effect flag on the returned operand.
    fn plain_scalar_conversion(
        &mut self,
        value: Operand,
        class: Ty,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let operand = match (value.value, class) {
            // A conversion into a float class is the C cast: `int ↦ float`
            // widens, `float ↦ f32` narrows, and `f32 ↦ float` widens the
            // already-binary32 value.
            (Value::Int | Value::Exact | Value::Float32, Ty::Float) => {
                Operand::new(format!("((double){})", value.text), Value::Float)
            }
            (Value::Int | Value::Exact | Value::Float, Ty::Float32) => {
                Operand::new(format!("((float){})", value.text), Value::Float32)
            }
            (Value::BigInt, Ty::BigInt) => value,
            (Value::Int | Value::Exact, Ty::BigInt) => {
                let effect = value.effect;
                let text = self.magnus_value(&value);
                Operand::new(text, Value::BigInt).with_effect(effect)
            }
            (Value::BigInt, Ty::Float) => {
                self.support.need(Helper::BigInt);
                Operand::new(
                    format!("faber_magnus_f64(faber_a, {})", value.text),
                    Value::Float,
                )
            }
            (Value::BigInt, Ty::Float32) => {
                self.support.need(Helper::BigInt);
                Operand::new(
                    format!("((float)faber_magnus_f64(faber_a, {}))", value.text),
                    Value::Float32,
                )
            }
            (Value::BigInt, Ty::Text) => {
                self.support.need(Helper::BigInt);
                Operand::new(
                    format!("faber_magnus_text_value(faber_a, {})", value.text),
                    Value::Text,
                )
            }
            (Value::Int | Value::Exact, Ty::Text) => Operand::new(self.show(&value)?, Value::Text),
            (Value::Float, Ty::Text) => {
                self.support.need(Helper::FloatText);
                Operand::new(
                    format!("faber_float_display(faber_a, {})", value.text),
                    Value::Text,
                )
            }
            // `f32 ↦ textus` keeps the integral `.0` (the runner's
            // `display_float_at_width`), unlike the binary64 form.
            (Value::Float32, Ty::Text) => {
                self.support.need(Helper::FloatText);
                Operand::new(
                    format!("faber_float_text_f32(faber_a, {})", value.text),
                    Value::Text,
                )
            }
            (Value::Truth, Ty::Text) => {
                let tokens = self.names.display_tokens();
                let (yes, no) = (
                    self.text_literal(&tokens.true_)?,
                    self.text_literal(&tokens.false_)?,
                );
                Operand::new(format!("({} ? {yes} : {no})", value.text), Value::Text)
            }
            (Value::Truth, Ty::Int) => {
                self.support.need_ints();
                Operand::new(
                    format!("({} ? INT64_C(1) : INT64_C(0))", value.text),
                    Value::Int,
                )
            }
            (Value::Int | Value::Exact, Ty::Bool) => {
                Operand::new(format!("(({}) != 0)", value.text), Value::Truth)
            }
            _ => return self.decimal_word_conversion(value, class, params, recovery),
        };
        Ok(operand)
    }

    /// Store an exact decimal at scale eight with half-even rounding and an `i64` carrier check.
    ///
    /// The source is evaluated once by `faber_dec_try_store`. With recovery, a decimal-class
    /// fallback is selected only on failure; this method checks its value class but does not
    /// re-store it. Without recovery, `decimal_store_failure` chooses a channel or terminal
    /// trap. The returned operand is marked stored as `Ty::Decimal` and combines source and
    /// recovery effect flags, including when the recovery branch may not run. Recovery-emission
    /// and wrong-class errors return `CodegenError`. Marking the result stored assumes that an
    /// accepted recovery is already a valid decimal storage value; this method checks only its
    /// `Value::Decimal` carrier, not a second scale/width condition.
    fn decimal_store(
        &mut self,
        value: Operand,
        from: &'static str,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Decimal);
        let n = self.temps;
        self.temps += 1;
        let mut effect = value.effect;
        let (carrier, ok) = (format!("faber_v{n}"), format!("faber_s{n}"));
        let stored = format!("faber_dec_of({carrier})");
        let mut operand = if let Some(recovery) = recovery {
            // Explicit recovery takes precedence over an enclosing channel. Its expression must
            // remain inside the conditional so successful stores do not execute the fallback.
            let fallback = self.expr(recovery)?;
            if fallback.value != Value::Decimal {
                return Err(unsupported("recovery value of a different class"));
            }
            effect |= fallback.effect;
            let text = format!(
                "(__extension__ ({{ int64_t {carrier} = 0; bool {ok} = \
                 faber_dec_try_store({}, &{carrier}); {ok} ? {stored} : {}; }}))",
                value.text, fallback.text
            );
            Operand::new(text, Value::Decimal)
        } else {
            let failure = self.decimal_store_failure(from)?;
            let text = format!(
                "(__extension__ ({{ int64_t {carrier} = 0; if \
                 (!faber_dec_try_store({}, &{carrier})) {{ {failure} }} {stored}; }}))",
                value.text
            );
            Operand::new(text, Value::Decimal)
        };
        operand.effect = effect;
        operand.stored = Some(Ty::Decimal);
        Ok(operand)
    }

    /// Parse decimal text and store it at scale eight, taking `recovery` when the text is not
    /// a number or its carrier leaves the store. The fallback stays inside the conditional so
    /// it runs only on failure.
    fn text_to_decimal_recovering(
        &mut self,
        value: &Operand,
        recovery: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let n = self.temps;
        self.temps += 1;
        let (parsed, carrier, ok) = (
            format!("faber_p{n}"),
            format!("faber_v{n}"),
            format!("faber_s{n}"),
        );
        let fallback = self.expr(recovery)?;
        if fallback.value != Value::Decimal {
            return Err(unsupported("recovery value of a different class"));
        }
        let text = format!(
            "(__extension__ ({{ faber_dec {parsed} = faber_dec_of(0); int64_t {carrier} = 0; \
             bool {ok} = faber_dec_try_parse({}, 8, &{parsed}) == 0 \
             && faber_dec_try_store({parsed}, &{carrier}); \
             {ok} ? faber_dec_of({carrier}) : {}; }}))",
            value.text, fallback.text
        );
        let mut operand = Operand::new(text, Value::Decimal);
        operand.effect = value.effect | fallback.effect;
        operand.stored = Some(Ty::Decimal);
        Ok(operand)
    }

    /// Build decimal overflow control flow, preferring the innermost handler to the caller.
    ///
    /// A local channel is marked as needing a handler label, then receives the shared text
    /// payload. Otherwise a named function with an alternate exit writes `faber_e` and jumps to
    /// `faber_fail`; with neither destination, the generated code traps. Literal-emission errors
    /// propagate, and trap/literal support requirements are registered here. This is generated
    /// control flow, not an emission error. The active statement/function emitter must provide the
    /// channel variable and target label. A closure has `current == None`, so it cannot inherit a
    /// named function's alternate exit merely because its expression was declared inside it.
    fn decimal_store_failure(&mut self, from: &'static str) -> Result<String, CodegenError> {
        if let Some(channel) = self.channels.last().cloned() {
            self.channel_handlers.insert(channel.clone());
            let channel_ty = self.channel_types.get(&channel).copied().flatten();
            let payload = if let Some(Ty::Class(def_id)) = channel_ty
                && self.conversio_fault_info(def_id).is_some()
            {
                let name = self.intern_conversio_fault(def_id, true, from, "decimal")?;
                format!("&{name}")
            } else {
                self.text_literal(DECIMAL_STORE_OUT_OF_RANGE)?
            };
            return Ok(format!(
                "{channel} = (faber_chan){{true, (const void *)({payload})}}; \
                 goto {channel}_handler;"
            ));
        }
        let caller_err = self
            .current
            .and_then(|current| self.functions.get(&current))
            .and_then(|current| current.err);
        if let Some(err_ty) = caller_err {
            let payload = if let Ty::Class(def_id) = err_ty
                && self.conversio_fault_info(def_id).is_some()
            {
                let name = self.intern_conversio_fault(def_id, true, from, "decimal")?;
                format!("&{name}")
            } else {
                self.text_literal(DECIMAL_STORE_OUT_OF_RANGE)?
            };
            return Ok(format!(
                "*faber_e = (faber_chan){{true, (const void *)({payload})}}; goto faber_fail;"
            ));
        }
        self.support.need(Helper::Trap);
        Ok(crate::trap::c_trap_lit(
            DECIMAL_STORE_OUT_OF_RANGE,
            radix_runtime_contract::trap::TrapKind::Conversion,
        ) + ";")
    }

    /// Emit decimal and modular/saturating-word conversions, or delegate other pairs.
    ///
    /// Integer-to-decimal and decimal-to-decimal paths use the checked decimal store and its
    /// recovery/channel handling. Binary64 input is parsed and then checked at the same store
    /// boundary; text input still calls `faber_dec_parse` directly. Decimal-to-integer uses
    /// rounding plus a checked width store. Modular and saturating conversions are total.
    fn decimal_word_conversion(
        &mut self,
        value: Operand,
        class: Ty,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let operand = match (value.value, class) {
            // Decimal computations retain their exact carrier/scale pair; conversion helpers
            // decide where to round or materialize a stored value.
            (Value::Decimal, Ty::Int | Ty::Sized(_)) => {
                self.decimal_to_int(&value, class, params)?
            }
            (Value::Decimal, Ty::Float) => {
                self.support.need(Helper::Decimal);
                Operand::new(format!("faber_dec_f64({})", value.text), Value::Float)
            }
            (Value::Decimal, Ty::Text) => {
                self.support.need(Helper::DecimalText);
                Operand::new(
                    format!("faber_dec_fmt(faber_a, {})", value.text),
                    Value::Text,
                )
            }
            (Value::BigInt, Ty::Decimal) => self.magnus_to_decimal(&value, recovery)?,
            // Integer-to-decimal conversion lands at scale 0 and then uses the checked store.
            (Value::Int | Value::Exact, Ty::Decimal) => {
                self.support.need(Helper::Decimal);
                let pair = Operand::new(
                    format!("faber_dec_int((faber_i128){})", value.text),
                    Value::Decimal,
                );
                self.decimal_store(pair, "numerus", recovery)?
            }
            // An explicit decimal-to-decimal conversion is a storage boundary, not identity:
            // the exact intermediate must be rounded and range-checked here.
            (Value::Decimal, Ty::Decimal) => self.decimal_store(value, "decimal", recovery)?,
            (Value::Float, Ty::Decimal) => {
                self.support.need(Helper::Decimal);
                let parsed = Operand::new(
                    format!(
                        "faber_dec_parse(faber_f64_text({}, (char[FABER_F64_TEXT]){{0}}), 8)",
                        value.text
                    ),
                    Value::Decimal,
                );
                self.decimal_store(parsed, "fractus", recovery)?
            }
            // Without recovery the parse traps itself; with one, a failed parse or a carrier
            // outside the store takes the fallback.
            (Value::Text, Ty::Decimal) => {
                self.support.need(Helper::Decimal);
                match recovery {
                    None => Operand::new(
                        format!("faber_dec_parse({}, 8)", value.text),
                        Value::Decimal,
                    ),
                    Some(recovery) => self.text_to_decimal_recovering(&value, recovery)?,
                }
            }
            // `↦ wrapping<W>` reduces modulo 2^W; `↦ saturating<W>` clamps.
            // Both are total, so a recovery is never taken.
            (Value::Int | Value::Exact, Ty::Modular(width)) => {
                self.store_word(&value, Ty::Modular(width), "wrapping", width)
            }
            (Value::BigInt, Ty::Modular(width)) => {
                self.support.need(Helper::BigInt);
                let reduced = Operand::new(
                    format!("faber_magnus_mod({}, {})", value.text, width.bits()),
                    Value::Exact,
                )
                .with_effect(value.effect);
                self.store_word(&reduced, Ty::Modular(width), "wrapping", width)
            }
            (Value::Int | Value::Exact, Ty::Saturating(width)) => {
                self.store_word(&value, Ty::Saturating(width), "saturating", width)
            }
            (Value::BigInt, Ty::Saturating(width)) => {
                self.support.need(Helper::BigInt);
                let (low, high) = width.range();
                let clamped = Operand::new(
                    format!(
                        "faber_magnus_clamp({}, {}, {})",
                        value.text,
                        bound_text(low),
                        bound_text(high)
                    ),
                    Value::Exact,
                )
                .with_effect(value.effect);
                self.store_word(&clamped, Ty::Saturating(width), "saturating", width)
            }
            _ => return self.collection_conversion(value, class, params, recovery),
        };
        Ok(operand)
    }

    /// Convert a same-width raw-bits/float list through the scalar object-representation helper.
    ///
    /// The source is bound once and each element is copied into a fresh target-family list. Using
    /// `faber_bits_of_f32`/`faber_f32_of_bits` and their binary64 twins preserves patterns that a
    /// numeric cast or a float-width promotion could alter. The destination list's allocation and
    /// push helpers are recorded here; the scalar helpers are in `faber.h`. `source` must match
    /// `value`'s list family, and `conversion` must name the scalar helper for that exact pair;
    /// this routine trusts the dispatcher's fixed mapping rather than validating the helper name.
    /// Empty lists still produce a fresh list. The result is conservatively marked effectful;
    /// binding, C element spelling, and helper-family lookup failures propagate.
    fn bits_float_list_conversion(
        &mut self,
        mut value: Operand,
        source: Elem,
        target: Elem,
        conversion: &str,
    ) -> Result<Operand, CodegenError> {
        let prelude = self.bind(&mut value)?;
        let target_suffix = self.elem_suffix(target)?;
        let target_pointer = self.elem_list_c_pointer(target)?;
        let target_element = self.elem_c_type(target)?;
        self.support.need(Helper::List(target, ListOp::New));
        self.support.need(Helper::List(target, ListOp::Push));
        let text = format!(
            "(__extension__ ({{ {source_pointer} faber_bits_src = {source}; \\
             {target_pointer} faber_bits_out = faber_list_{target_suffix}_new(faber_a, 0); \\
             for (int64_t faber_bits_i = 0; faber_bits_i < (faber_bits_src)->len; faber_bits_i++) {{ \\
             {target_element} faber_bits_item = {conversion}((faber_bits_src)->items[faber_bits_i]); \\
             faber_list_{target_suffix}_push(faber_a, faber_bits_out, faber_bits_item); }} \\
             faber_bits_out; }}))",
            source_pointer = self.elem_list_c_pointer(source)?,
            source = value.text,
        );
        Ok(Operand::new(crate::expr::wrap(&prelude, &text), Value::List(target)).with_effect(true))
    }

    /// Emit supported identity and collection conversions, or delegate to numeric parsing.
    ///
    /// Lists and sets convert through newly allocated runtime objects except set identity.
    /// Same-width bits/unsigned lists copy cells into a fresh target-family list, while raw-bits
    /// and float lists convert each cell through the same object-representation helpers as scalar
    /// conversions. For maps, a target matching the key class selects keys before the value-class
    /// arm is considered; the analyzed route must resolve any ambiguity. No branch here consumes
    /// recovery. Element-family lookup and downstream conversion errors propagate. Identity
    /// preserves the source operand's metadata; fresh copy/conversion paths need not preserve
    /// folds or a previous store proof, because those describe the source representation.
    fn collection_conversion(
        &mut self,
        value: Operand,
        class: Ty,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let operand = match (value.value, class) {
            (Value::Text, Ty::Text)
            | (Value::Float, Ty::Float)
            | (Value::Float32, Ty::Float32)
            | (Value::Truth, Ty::Bool)
            | (Value::Int, Ty::Int) => value,
            // `copia ↦ lista` materializes a new list; `lista ↦ copia`
            // deduplicates into a new set. Both read their source (`↦`).
            (Value::Set(elem), Ty::List(slot)) if slot == elem => {
                self.support.need(Helper::List(elem, ListOp::New));
                Operand::new(
                    format!(
                        "faber_list_{}_copy(faber_a, {})",
                        self.elem_suffix(elem)?,
                        value.text
                    ),
                    Value::List(elem),
                )
            }
            (Value::List(elem), Ty::Set(slot)) if slot == elem => {
                self.support.need(Helper::List(elem, ListOp::New));
                Operand::new(
                    format!(
                        "faber_set_{}_of(faber_a, {})",
                        self.elem_suffix(elem)?,
                        value.text
                    ),
                    Value::Set(elem),
                )
            }
            (Value::Set(elem), Ty::Set(slot)) if slot == elem => value,
            // Float/raw-bits pairs are same-width object-representation views, not numeric
            // conversions. Convert each item with the scalar memcpy helper so NaN payloads and
            // signed zero retain their exact bits.
            (Value::List(Elem::Bits(BitsWidth::B32)), Ty::List(Elem::Float32)) => self
                .bits_float_list_conversion(
                    value,
                    Elem::Bits(BitsWidth::B32),
                    Elem::Float32,
                    "faber_f32_of_bits",
                )?,
            (Value::List(Elem::Float32), Ty::List(Elem::Bits(BitsWidth::B32))) => self
                .bits_float_list_conversion(
                    value,
                    Elem::Float32,
                    Elem::Bits(BitsWidth::B32),
                    "faber_bits_of_f32",
                )?,
            (Value::List(Elem::Bits(BitsWidth::B64)), Ty::List(Elem::Float)) => self
                .bits_float_list_conversion(
                    value,
                    Elem::Bits(BitsWidth::B64),
                    Elem::Float,
                    "faber_f64_of_bits",
                )?,
            (Value::List(Elem::Float), Ty::List(Elem::Bits(BitsWidth::B64))) => self
                .bits_float_list_conversion(
                    value,
                    Elem::Float,
                    Elem::Bits(BitsWidth::B64),
                    "faber_bits_of_f64",
                )?,
            // The unsigned C cells have identical widths, so this list conversion can copy
            // without implementation-defined signed casts. Signed pairings are not admitted.
            (Value::List(Elem::Bits(bits)), Ty::List(Elem::Sized(width)))
                if crate::ty::int_width_of_bits(bits) == width =>
            {
                self.support
                    .need(Helper::List(Elem::Sized(width), ListOp::Of));
                let mut value = value;
                let prelude = self.bind(&mut value)?;
                let call = format!(
                    "faber_list_{}_of(faber_a, ({})->len, ({})->items)",
                    self.elem_suffix(Elem::Sized(width))?,
                    value.text,
                    value.text
                );
                Operand::new(
                    crate::expr::wrap(&prelude, &call),
                    Value::List(Elem::Sized(width)),
                )
                .with_effect(true)
            }
            (Value::List(Elem::Sized(width)), Ty::List(Elem::Bits(bits)))
                if crate::ty::int_width_of_bits(bits) == width =>
            {
                self.support
                    .need(Helper::List(Elem::Bits(bits), ListOp::Of));
                let mut value = value;
                let prelude = self.bind(&mut value)?;
                let call = format!(
                    "faber_list_{}_of(faber_a, ({})->len, ({})->items)",
                    self.elem_suffix(Elem::Bits(bits))?,
                    value.text,
                    value.text
                );
                Operand::new(
                    crate::expr::wrap(&prelude, &call),
                    Value::List(Elem::Bits(bits)),
                )
                .with_effect(true)
            }
            // `tabula ↦ lista<T>`: the target element class picks the keys
            // (`T` is the key class) or the values (`T` is the value class).
            (Value::Map(k, v), Ty::List(slot)) if slot == k => {
                self.support.need(Helper::List(k, ListOp::New));
                Operand::new(
                    format!(
                        "faber_map_{}_keys(faber_a, {})",
                        self.map_suffix(k, v)?,
                        value.text
                    ),
                    Value::List(k),
                )
            }
            (Value::Map(k, v), Ty::List(slot)) if slot == v => {
                self.support.need(Helper::List(v, ListOp::New));
                Operand::new(
                    format!(
                        "faber_map_{}_values(faber_a, {})",
                        self.map_suffix(k, v)?,
                        value.text
                    ),
                    Value::List(v),
                )
            }
            _ => return self.fallible_scalar_conversion(&value, class, params, recovery),
        };
        Ok(operand)
    }

    /// Decode a `Value::Text` operand typed as `Ty::Char` (e.g. a 1-scalar string literal)
    /// into its Unicode scalar code point so character conversions never cast a `const char *`.
    fn decode_char_text(&mut self, value: &Operand) -> Operand {
        if value.value == Value::Text {
            self.support.need(Helper::Types);
            self.support.need(Helper::TextRead);
            Operand::new(format!("faber_text_char({}, 0)", value.text), Value::Int)
                .with_effect(value.effect)
        } else {
            value.clone()
        }
    }

    /// Parse a character's ASCII decimal digit into an integer carrier.
    ///
    /// The character is evaluated once, then checked against `'0'..='9'`. A supplied recovery
    /// is settled to the target integer class and remains lazy; without one, the conversion uses
    /// the shared channel/trap path with the character-specific failure text. The target may be
    /// any plain or sized integer because every decimal digit fits all such classes.
    fn character_to_int(
        &mut self,
        value: &Operand,
        class: Ty,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let Some((_, _, wide)) = int_target(class) else {
            return Err(not_yet("conversion to a non-integer class"));
        };
        self.support.need(Helper::Conv);
        self.support.need(Helper::Types);
        let n = self.temps;
        self.temps += 1;
        let (character, status) = (format!("faber_c{n}"), format!("faber_s{n}"));
        let (carrier, form) = if wide {
            ("faber_i128", Value::Exact)
        } else {
            ("int64_t", Value::Int)
        };
        let converted = format!("(({carrier})({character} - UINT32_C(48)))");
        let mut effect = value.effect;
        let tail = if let Some(recovery) = recovery {
            let fallback = self.expr(recovery)?;
            let fallback = self.settle(fallback, class)?;
            effect |= fallback.effect;
            let fallback_text = match (fallback.value, form) {
                (given, wanted) if given == wanted => fallback.text,
                (Value::Int, Value::Exact) => format!("((faber_i128){})", fallback.text),
                _ => return Err(unsupported("recovery value of a different class")),
            };
            format!("{status} == FABER_CONV_OK ? {converted} : {fallback_text};")
        } else {
            let failure = self.conversion_failure(Kind::CharInt, &status)?;
            format!("if ({status} != FABER_CONV_OK) {{ {failure} }} {converted};")
        };
        let text = format!(
            "(__extension__ ({{ uint32_t {character} = (uint32_t)({}); \\\n             int {status} = ({character} < UINT32_C(48) || {character} > UINT32_C(57)) \\\n             ? FABER_CONV_SYNTAX : FABER_CONV_OK; {tail} }}))",
            value.text,
        );
        let mut operand = Operand::new(text, form).with_effect(effect);
        operand.stored = Some(class);
        Ok(operand)
    }

    /// Select checked integer/text parsing or the remaining truth/float conversions.
    ///
    /// Float-to-integer requires a recognized rounding mode; text-to-float parses binary64
    /// before optional binary32 narrowing. Text-to-truth uses display tokens. Numeric truth
    /// tests and truth-to-float are total and ignore recovery. Unsupported pairs, missing hints,
    /// and incompatible fallback classes return named errors through the selected helper.
    fn fallible_scalar_conversion(
        &mut self,
        value: &Operand,
        class: Ty,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let integer = matches!(value.value, Value::Int | Value::Exact | Value::BigInt);
        let operand = match (value.value, class) {
            (Value::BigInt, Ty::Int | Ty::Sized(_)) => {
                self.fallible_int(value, class, Kind::MagnusInt, None, params, recovery)?
            }
            (Value::List(Elem::Bits(BitsWidth::B8)), Ty::BigInt) => {
                self.bytes_to_magnus(value, params)?
            }
            (Value::Text, Ty::BigInt) => self.text_to_magnus(value, params, recovery)?,
            (Value::Float | Value::Float32, Ty::BigInt) => {
                let mode = self.rounding_mode(params)?;
                self.float_to_magnus(value, mode, recovery)?
            }
            (Value::Decimal, Ty::BigInt) => {
                let mode = self.rounding_mode(params)?;
                self.decimal_to_magnus(value, mode)
            }
            (_, Ty::Int | Ty::Sized(_)) if integer => {
                self.fallible_int(value, class, Kind::IntInt, None, params, recovery)?
            }
            (Value::Text, Ty::Int | Ty::Sized(_)) => {
                self.fallible_int(value, class, Kind::TextInt, None, params, recovery)?
            }
            (Value::Float | Value::Float32, Ty::Int | Ty::Sized(_)) => {
                let mode = self.rounding_mode(params)?;
                self.fallible_int(value, class, Kind::FloatInt, Some(mode), params, recovery)?
            }
            (Value::Text, Ty::Float | Ty::Float32) => {
                let float_value = if class == Ty::Float32 {
                    Value::Float32
                } else {
                    Value::Float
                };
                self.text_to_float(value, recovery, float_value)?
            }
            // Truth parsing uses the output locale's tokens rather than C's English literals.
            // Numeric truth is a nonzero test, so negative zero is false and NaN is true.
            (Value::Text, Ty::Bool) => self.text_to_bool(value, recovery)?,
            (Value::Float, Ty::Bool) => {
                Operand::new(format!("(({}) != 0.0)", value.text), Value::Truth)
            }
            (Value::Float32, Ty::Bool) => {
                Operand::new(format!("(({}) != 0.0f)", value.text), Value::Truth)
            }
            (Value::Truth, Ty::Float) => {
                Operand::new(format!("(({}) ? 1.0 : 0.0)", value.text), Value::Float)
            }
            (Value::Truth, Ty::Float32) => {
                Operand::new(format!("(({}) ? 1.0f : 0.0f)", value.text), Value::Float32)
            }
            _ if class == Ty::Char => return Err(not_yet("character type")),
            _ => return Err(not_yet("conversion between these value classes")),
        };
        Ok(operand)
    }

    /// Test whether a type is bounded ASCII after peeling aliases, without resolving capacity.
    ///
    /// Access markers are not peeled here. `ty` must be valid in this emitter's table and alias
    /// chains must terminate. `true` does not imply `ascii_capacity` can find a literal bound.
    ///
    /// # Panics
    /// Panics if `ty` or an alias target is outside the emitter's type table.
    pub(crate) fn is_bounded_ascii(&self, ty: TypeId) -> bool {
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.is_bounded_ascii(*inner),
            Type::BoundedAscii { .. } => true,
            _ => false,
        }
    }

    /// Return the literal bounded-ASCII capacity in characters after peeling aliases.
    ///
    /// `None` means either another type or an unresolved/non-literal capacity, not a zero bound.
    /// A literal zero is returned as `Some(0)`. This lookup uses the same valid-ID and terminating
    /// alias-chain preconditions as `is_bounded_ascii`. No inference or index-expression
    /// evaluation is attempted here: only an existing `IndexExpr::Literal` supplies a bound.
    ///
    /// # Panics
    /// Panics for an out-of-range type ID, alias target, or bounded-ASCII capacity index.
    pub(crate) fn ascii_capacity(&self, ty: TypeId) -> Option<u64> {
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.ascii_capacity(*inner),
            Type::BoundedAscii { capacity } => match self.types.get_index(*capacity) {
                radix_types::IndexExpr::Literal(value) => Some(*value),
                _ => None,
            },
            _ => None,
        }
    }

    /// Format an integer as exactly `capacity` zero-padded ASCII radix digits in the arena.
    ///
    /// A `Hex`/`hex`, `Bin`/`bin`, or `Oct`/`oct` hint is required; the last recognized hint wins
    /// and other symbols are ignored. Negative values and digits exceeding capacity select text recovery or call
    /// `faber_conv_fail`. The recovery must emit `Value::Text`; boundedness is an upstream type
    /// obligation. Returns hint, expression, or recovery-class errors and preserves effects from
    /// both the source and a potentially effectful recovery. Numeric attempt helpers use an
    /// integer status with zero meaning success; do not substitute the boolean-success convention
    /// used by bounded-list copying or ASCII resizing.
    fn ascii_pack(
        &mut self,
        value: &Operand,
        capacity: u64,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Conv);
        self.support.need(Helper::AsciiPack);
        let mut radix = 10;
        for param in params {
            match self.names.resolve_symbol(*param) {
                "hex" => radix = 16,
                "bin" => radix = 2,
                "oct" => radix = 8,
                _ => {}
            }
        }
        if radix == 10 {
            return Err(not_yet("ascii pack without a hex, bin, or oct hint"));
        }
        let n = self.temps;
        self.temps += 1;
        let (v, s) = (format!("faber_v{n}"), format!("faber_s{n}"));
        let call = format!(
            "faber_try_ascii_pack(faber_a, {}, {radix}, {capacity}, &{s})",
            value.text
        );
        let mut effect = value.effect;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::Text {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!("{s} == 0 ? {v} : {};", fallback.text)
            }
            None => {
                format!("if ({s} != 0) {{ faber_conv_fail(FABER_CONV_ASCII_PACK, {s}); }} {v};")
            }
        };
        let text = format!("(__extension__ ({{ int {s} = 0; faber_text {v} = {call}; {tail} }}))");
        Ok(Operand::new(text, Value::Text).with_effect(effect))
    }

    /// Check a text value against a bounded-ASCII capacity without copying the counted text.
    ///
    /// The generated temporary evaluates the source once. Capacity is checked in code points
    /// with `faber_text_length`, not a byte count or a fresh ASCII-content validation. A text-class
    /// recovery is evaluated only when too long; absent recovery, the program traps. The result
    /// preserves source and recovery effects; content guarantees belong to analysis. Recovery
    /// capacity is not rechecked here, and no new stored-type proof is attached to the result.
    fn ascii_resize(
        &mut self,
        value: &Operand,
        capacity: u64,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::TextRead);
        let n = self.temps;
        self.temps += 1;
        let (v, s) = (format!("faber_v{n}"), format!("faber_s{n}"));
        let mut effect = value.effect;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::Text {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!("{s} ? {v} : {};", fallback.text)
            }
            None => format!(
                "if (!{s}) {{ {}; }} {v};",
                crate::trap::c_trap_lit(
                    "ascii to bounded ascii conversion failed",
                    radix_runtime_contract::trap::TrapKind::Conversion,
                )
            ),
        };
        let text = format!(
            "(__extension__ ({{ faber_text {v} = {}; bool {s} = faber_text_length({v}) <= {capacity}; {tail} }}))",
            value.text
        );
        Ok(Operand::new(text, Value::Text).with_effect(effect))
    }

    /// Decode a byte list through the runtime's UTF-8 validation and allocate counted text.
    ///
    /// The runtime rejects malformed UTF-8 and zero bytes rather than truncating. A text-class
    /// recovery is lazy; without one, `faber_conv_fail` reports the conversion status. Recovery
    /// expression errors or another value class reject emission. Unlike several scalar paths,
    /// this routine combines source and recovery effect flags for surrounding sequencing.
    fn bytes_text_decode(
        &mut self,
        value: &Operand,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.bytes_decode(
            value,
            recovery,
            "faber_try_bytes_text",
            "FABER_CONV_BYTES_TEXT",
        )
    }

    /// Decode a byte list through ASCII validation before sealing it as counted text.
    ///
    /// UTF-8 sequences with any high byte are not ASCII, even when they are valid text. The
    /// runtime reports the conversion status so a text recovery stays lazy like the UTF-8 route.
    fn bytes_ascii_decode(
        &mut self,
        value: &Operand,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.bytes_decode(
            value,
            recovery,
            "faber_try_bytes_ascii",
            "FABER_CONV_BYTES_ASCII",
        )
    }

    /// Decode a byte list with the selected runtime validator and optional text recovery.
    fn bytes_decode(
        &mut self,
        value: &Operand,
        recovery: Option<&HirExpression>,
        decode: &str,
        failure_kind: &str,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Conv);
        // Decoding allocates the text it seals, like a list build.
        self.support.need(Helper::List(
            crate::ty::Elem::Bits(radix_types::BitsWidth::B8),
            ListOp::New,
        ));
        let n = self.temps;
        self.temps += 1;
        let (v, s) = (format!("faber_v{n}"), format!("faber_s{n}"));
        let mut effect = value.effect;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::Text {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!("{s} == 0 ? {v} : {};", fallback.text)
            }
            None => {
                format!("if ({s} != 0) {{ faber_conv_fail({failure_kind}, {s}); }} {v};")
            }
        };
        let text = format!(
            "(__extension__ ({{ int {s} = 0; faber_text {v} = {decode}(faber_a, {}, &{s}); {tail} }}))",
            value.text
        );
        Ok(Operand::new(text, Value::Text).with_effect(effect))
    }

    /// Copy counted text bytes into a fresh byte list, preserving the source effect flag.
    ///
    /// `value` must be a valid runtime text operand. `faber_text_bytes` copies the header's byte
    /// count, not a terminating zero; there is no validation status or conversion-recovery path.
    /// Allocation support is registered even for an empty text.
    fn text_bytes_encode(&mut self, value: &Operand) -> Operand {
        self.support.need(Helper::List(
            crate::ty::Elem::Bits(radix_types::BitsWidth::B8),
            ListOp::New,
        ));
        Operand::new(
            format!("faber_text_bytes(faber_a, {})", value.text),
            Value::List(crate::ty::Elem::Bits(radix_types::BitsWidth::B8)),
        )
        .with_effect(value.effect)
    }

    /// Return a bounded array's element type and literal element-count capacity, peeling aliases.
    ///
    /// `None` means a different target or a non-literal/unresolved capacity; zero is `Some`.
    /// Access wrappers are not peeled. The ID must belong to the emitter's type table and alias
    /// chains must terminate.
    fn bounded_list_target(&self, ty: TypeId) -> Option<(TypeId, u64)> {
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.bounded_list_target(*inner),
            Type::BoundedArray { element, capacity } => match self.types.get_index(*capacity) {
                radix_types::IndexExpr::Literal(value) => Some((*element, *value)),
                _ => None,
            },
            _ => None,
        }
    }

    /// Copy a list into fixed-capacity storage, selecting recovery if its length exceeds the bound.
    ///
    /// The caller has checked that source and target element classes match `elem`. The runtime
    /// helper writes the new pointer only on success. Recovery must be `Value::List(elem)`;
    /// absent recovery, failure traps. The result is marked stored as that list class and carries
    /// source and recovery effects. The fallback's fixed-capacity property is a caller/typecheck
    /// obligation: only its element family is checked here. Boolean success is distinct from the
    /// zero-success status used by numeric parsing. Expression and element-spelling errors
    /// propagate, and fallback-class mismatches reject emission.
    fn bounded_list(
        &mut self,
        value: &Operand,
        elem: crate::ty::Elem,
        capacity: u64,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let static_body = self.current_is_static_body();
        self.support.need(Helper::List(
            elem,
            if static_body {
                ListOp::Struct
            } else {
                ListOp::New
            },
        ));
        let n = self.temps;
        self.temps += 1;
        let (v, s) = (format!("faber_v{n}"), format!("faber_s{n}"));
        let c_type = self.elem_list_c_pointer(elem)?;
        let suffix = self.elem_suffix(elem)?;
        let call = if static_body {
            let stack_cap = u64::try_from(capacity)
                .map_err(|_| unsupported("negative bounded list capacity"))?;
            let (slot, storage) = self.alloc_static_stack_list(
                elem,
                stack_cap,
                "escaping bounded list conversion in an arena-elided static function",
            )?;
            format!(
                "faber_list_{suffix}_bounded_into(&{slot}, {storage}, INT64_C({capacity}), {}, &{v})",
                value.text
            )
        } else {
            format!(
                "faber_list_{suffix}_bounded(faber_a, {}, {capacity}, &{v})",
                value.text
            )
        };
        let mut effect = value.effect;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::List(elem) {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!("{s} ? {v} : {};", fallback.text)
            }
            None => format!(
                "if (!{s}) {{ {}; }} {v};",
                crate::trap::c_trap_lit(
                    "list to bounded list conversion failed",
                    radix_runtime_contract::trap::TrapKind::Conversion,
                )
            ),
        };
        let text =
            format!("(__extension__ ({{ {c_type} {v} = NULL; bool {s} = {call}; {tail} }}))");
        let mut operand = Operand::new(text, Value::List(elem)).with_effect(effect);
        operand.stored = Some(Ty::List(elem));
        Ok(operand)
    }

    /// Copy bytes into the ordinary growable carrier after checking an octeti bound.
    ///
    /// `BoundedOcteti` is a type-level size contract, not a fixed-storage list: its C carrier stays
    /// `faber_list_b8` with ordinary growable storage. A successful conversion makes a fresh copy;
    /// later append emission reads the receiver's semantic capacity and checks it before pushing.
    /// Recovery is lazy and must itself carry the byte-list class.
    fn bounded_bytes_copy(
        &mut self,
        value: &Operand,
        capacity: i64,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let elem = Elem::Bits(BitsWidth::B8);
        let static_body = self.current_is_static_body();
        self.support.need(Helper::List(
            elem,
            if static_body {
                ListOp::Struct
            } else {
                ListOp::Of
            },
        ));
        let mut source = Operand::new(value.text.clone(), value.value).with_effect(value.effect);
        let prelude = self.bind(&mut source)?;
        let n = self.temps;
        self.temps += 1;
        let (copy, ok) = (format!("faber_v{n}"), format!("faber_s{n}"));
        let c_type = self.elem_list_c_pointer(elem)?;
        let mut effect = value.effect;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::List(elem) {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!("{ok} ? {copy} : {};", fallback.text)
            }
            None => format!(
                "if (!{ok}) {{ {}; }} {copy};",
                crate::trap::c_trap_lit(
                    radix_runtime_contract::trap::text::BYTES_TO_BOUNDED_FAILED,
                    radix_runtime_contract::trap::TrapKind::Conversion,
                )
            ),
        };
        let copy_call = if static_body {
            let stack_cap = u64::try_from(capacity)
                .map_err(|_| unsupported("negative bounded byte list capacity"))?;
            let (slot, storage) = self.alloc_static_stack_list(
                elem,
                stack_cap,
                "escaping bounded byte list conversion in an arena-elided static function",
            )?;
            format!(
                "faber_list_b8_copy_into_fixed(&{slot}, {storage}, INT64_C({capacity}), {})",
                source.text
            )
        } else {
            format!("faber_list_b8_copy(faber_a, {})", source.text)
        };
        let text = format!(
            "(__extension__ ({{ {prelude} {c_type} {copy} = NULL; \
             bool {ok} = ({source})->len <= {capacity}; \
             if ({ok}) {{ {copy} = {copy_call}; }} {tail} }}))",
            source = source.text,
        );
        let mut operand = Operand::new(text, Value::List(elem)).with_effect(effect);
        operand.stored = Some(Ty::List(elem));
        Ok(operand)
    }

    /// Widen a bounded list to an unbounded list of the same element class by copying
    /// into growable storage. The caller has proven the element classes equal; the copy
    /// keeps the source's live length.
    fn bounded_list_to_unbounded(
        &mut self,
        value: &Operand,
        elem: Elem,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::List(elem, ListOp::Of));
        Ok(Operand::new(
            format!(
                "faber_list_{}_copy(faber_a, {})",
                self.elem_suffix(elem)?,
                value.text
            ),
            Value::List(elem),
        )
        .with_effect(true))
    }

    /// Widen bounded octeti to an unbounded byte list by copying into growable storage.
    pub(crate) fn bounded_bytes_to_unbounded(&mut self, value: &Operand) -> Operand {
        let elem = Elem::Bits(BitsWidth::B8);
        self.support.need(Helper::List(elem, ListOp::Of));
        Operand::new(
            format!("faber_list_b8_copy(faber_a, {})", value.text),
            Value::List(elem),
        )
        .with_effect(true)
    }

    /// Encode a scalar into the byte list carrier in the required endian order.
    ///
    /// The semantic checker establishes the supported scalar-width/capacity pair. The emitter
    /// repeats the literal capacity equality at this boundary so a mismatched target cannot
    /// silently produce a byte list with a different encoded length.
    fn scalar_to_bounded_bytes(
        &mut self,
        value: &Operand,
        source_class: Ty,
        capacity: i64,
        params: &[Symbol],
    ) -> Result<Operand, CodegenError> {
        let Some((c_type, width)) = byte_scalar_representation(source_class) else {
            return Err(not_yet(
                "scalar to bounded octeti conversion from this type",
            ));
        };
        if i64::try_from(width) != Ok(capacity) {
            return Err(unsupported("scalar to bounded octeti capacity mismatch"));
        }
        let Some(be) = self.endian_hint(params) else {
            return Err(not_yet("scalar to bounded octeti without endian hint"));
        };
        let endian = if be { "true" } else { "false" };
        let elem = Elem::Bits(BitsWidth::B8);
        if self.current_is_static_body() {
            return Err(not_yet(
                "scalar to bounded byte list conversion in an arena-elided static function",
            ));
        }
        self.support.need(Helper::List(elem, ListOp::New));
        let n = self.temps;
        self.temps += 1;
        let encode = format!(
            "faber_bits_from_bytes(faber_a, &faber_scalar_bytes{n}, 1, sizeof faber_scalar_bytes{n}, {endian})"
        );
        let text = format!(
            "(__extension__ ({{ {c_type} faber_scalar_bytes{n} = ({c_type})({}); {encode}; }}))",
            value.text,
        );
        Ok(Operand::new(text, Value::List(elem)).with_effect(true))
    }

    /// Decode a byte-list value into one supported endian-ordered scalar.
    ///
    /// The source is bound once because it is read for both length and byte values. Length
    /// mismatch uses the shared runner text and can select a lazy, class-matched recovery.
    fn bytes_to_scalar(
        &mut self,
        source: &HirExpression,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let class = classify(self.type_view(), target)?;
        let Some((width, _)) = byte_scalar_decode(class, "faber_bytes_bits") else {
            return Err(not_yet(
                "byte list to scalar conversion outside endian widths",
            ));
        };
        let Some(be) = self.endian_hint(params) else {
            return Err(not_yet(
                "byte list to scalar conversion without endian hint",
            ));
        };
        let endian = if be { "true" } else { "false" };
        let mut value = self.expr(source)?;
        if value.value != Value::List(Elem::Bits(BitsWidth::B8)) {
            return Err(not_yet("endian scalar conversion from a non-byte list"));
        }
        let prelude = self.bind(&mut value)?;
        self.support.need(Helper::Trap);
        let n = self.temps;
        self.temps += 1;
        let (bits, index, shift) = (
            format!("faber_bytes_bits{n}"),
            format!("faber_bytes_index{n}"),
            format!("faber_bytes_shift{n}"),
        );
        let Some((_, decoded)) = byte_scalar_decode(class, &bits) else {
            return Err(not_yet(
                "byte list to scalar conversion outside endian widths",
            ));
        };
        let decode = format!(
            "(__extension__ ({{ uint64_t {bits} = 0; \
             for (int64_t {index} = 0; {index} < {width}; ++{index}) {{ \
             size_t {shift} = {endian} ? (size_t)({width} - 1 - {index}) : (size_t){index}; \
             {bits} |= (uint64_t)({source})->items[{index}] << ({shift} * 8); }} \
             {decoded}; }}))",
            source = value.text,
        );
        let mut effect = value.effect;
        let text = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::from(class) {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!(
                    "(__extension__ ({{ {prelude} ({source})->len == {width} ? {decode} : {}; }}))",
                    fallback.text,
                    source = value.text,
                )
            }
            None => {
                let payload = self.text_literal(
                    radix_runtime_contract::trap::text::BYTES_ENDIAN_WIDTH_MISMATCH,
                )?;
                let route = self
                    .fault_route_kind(&payload, radix_runtime_contract::trap::TrapKind::Conversion);
                format!(
                    "(__extension__ ({{ {prelude} if (({source})->len != {width}) {{ {route} }} \
                     {decode}; }}))",
                    source = value.text,
                )
            }
        };
        let mut operand = Operand::new(text, Value::from(class)).with_effect(effect);
        operand.stored = Some(class);
        Ok(operand)
    }

    /// Return a literal text/ASCII capacity in code points, following aliases, not access wrappers.
    ///
    /// `None` covers unbounded text, other types, and non-literal capacities. `Some(0)` is a
    /// real zero bound. IDs must be valid and alias chains terminating. The dispatcher uses this
    /// result for a direct `faber_bounded_text` check, which has no recovery branch.
    fn text_capacity(&self, ty: TypeId) -> Option<u64> {
        match self.types.get(ty) {
            Type::Alias(_, inner) => self.text_capacity(*inner),
            Type::BoundedString { capacity } | Type::BoundedAscii { capacity } => {
                match self.types.get_index(*capacity) {
                    radix_types::IndexExpr::Literal(value) => Some(*value),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Select the first recognized byte-order hint: `Some(true)` is big-endian, `Some(false)`
    /// little-endian, and `None` means absent (including empty parameters).
    ///
    /// Shared hint classification recognizes `Be`/`be` and `Le`/`le`; unrelated hints are ignored,
    /// and contradictory later hints are not diagnosed by this probe.
    pub(crate) fn endian_hint(&self, params: &[Symbol]) -> Option<bool> {
        hints::endian_hint(params, |param| {
            hints::classify(self.names.resolve_symbol(*param))
        })
        .map(|hint| hint == EndianHint::Be)
    }

    /// Emit a width-changing list conversion through the runtime byte view.
    ///
    /// `be` selects big- versus little-endian order; `from` and `to` are descriptions used only
    /// for refusals. One endpoint must be a `b8` list and the other a supported multi-byte raw-bits
    /// or unsigned list. Alias/access peeling applies to both list and element types. The source
    /// is bound once because the byte-view helpers read both its length and items. The fresh
    /// result is conservatively marked effectful, and allocation requirements are registered.
    /// Decode first copies the byte view and then groups it into target-width cells; encode
    /// serializes each source cell into requested wire order. The output length is a byte count
    /// when encoding and an element count when decoding, not the source list's unchanged length.
    ///
    /// # Errors
    /// Refuses recovery, missing source types, unsupported list/element shapes, and inconsistent
    /// emitted element classes. The runtime handles byte-length divisibility failures, not a
    /// recovery branch here. Expression, binding, and element-spelling errors propagate.
    fn bits_list_width_change(
        &mut self,
        source: &HirExpression,
        target_ty: TypeId,
        from: &str,
        to: &str,
        be: bool,
        has_recovery: bool,
    ) -> Result<Operand, CodegenError> {
        if has_recovery {
            return Err(list_width_refusal(from, to));
        }
        let Some(source_ty) = source.ty else {
            return Err(list_width_refusal(from, to));
        };
        let Some(from_type) = list_element_type(self.types, source_ty) else {
            return Err(list_width_refusal(from, to));
        };
        let Some(to_type) = list_element_type(self.types, target_ty) else {
            return Err(list_width_refusal(from, to));
        };
        let Some((from_elem, from_bytes)) = bytes_list_element(self.types, from_type) else {
            return Err(list_width_refusal(from, to));
        };
        let Some((to_elem, to_bytes)) = bytes_list_element(self.types, to_type) else {
            return Err(list_width_refusal(from, to));
        };
        let decode = from_elem == Elem::Bits(BitsWidth::B8) && to_bytes > 1;
        let encode = to_elem == Elem::Bits(BitsWidth::B8) && from_bytes > 1;
        if !decode && !encode {
            return Err(list_width_refusal(from, to));
        }

        let mut value = self.expr(source)?;
        let Value::List(actual_elem) = value.value else {
            return Err(list_width_refusal(from, to));
        };
        if actual_elem != from_elem {
            return Err(list_width_refusal(from, to));
        }
        let prelude = self.bind(&mut value)?;
        let be = if be { "true" } else { "false" };
        if self.current_is_static_body() {
            return Err(not_yet(
                "bits list byte conversion in an arena-elided static function",
            ));
        }
        let call = if decode {
            self.support
                .need(Helper::List(Elem::Bits(BitsWidth::B8), ListOp::New));
            self.support.need(Helper::List(to_elem, ListOp::New));
            let suffix = self.elem_suffix(to_elem)?;
            let bytes = format!(
                "faber_bits_to_bytes(faber_a, {items}->items, {items}->len, sizeof *{items}->items)",
                items = value.text,
            );
            format!("faber_bytes_to_{suffix}(faber_a, {bytes}, {be})")
        } else {
            self.support.need(Helper::List(to_elem, ListOp::New));
            format!(
                "faber_bits_from_bytes(faber_a, {items}->items, {items}->len, sizeof *{items}->items, {be})",
                items = value.text,
            )
        };
        Ok(
            Operand::new(crate::expr::wrap(&prelude, &call), Value::List(to_elem))
                .with_effect(true),
        )
    }

    /// Parse text into an arbitrary-precision integer, preserving recoverable conversion failure.
    fn text_to_magnus(
        &mut self,
        value: &Operand,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::BigInt);
        self.support.need(Helper::Conv);
        self.support.need(Helper::Types);
        let radix = self.radix_hint(params)?;
        let n = self.temps;
        self.temps += 1;
        let (parsed, ok, status) = (
            format!("faber_v{n}"),
            format!("faber_ok{n}"),
            format!("faber_s{n}"),
        );
        let mut effect = value.effect;
        let tail = if let Some(recovery) = recovery {
            let fallback_value = self.expr(recovery)?;
            let fallback = self.settle(fallback_value, Ty::BigInt)?;
            effect |= fallback.effect;
            if fallback.value != Value::BigInt {
                return Err(unsupported("recovery value of a different class"));
            }
            format!("{status} == FABER_CONV_OK ? {parsed} : {}", fallback.text)
        } else {
            let failure = self.conversion_failure(Kind::TextInt, &status)?;
            format!("if ({status} != FABER_CONV_OK) {{ {failure} }} {parsed}")
        };
        let text = format!(
            "(__extension__ ({{ bool {ok} = false; faber_magnus {parsed} = faber_magnus_parse(faber_a, {}, {radix}, &{ok}); int {status} = {ok} ? FABER_CONV_OK : FABER_CONV_SYNTAX; {tail}; }}))",
            value.text,
        );
        Ok(Operand::new(text, Value::BigInt).with_effect(effect))
    }

    /// Round a finite float into an arbitrary-precision integer; NaN and infinities fail.
    fn float_to_magnus(
        &mut self,
        value: &Operand,
        mode: u8,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::BigInt);
        self.support.need(Helper::Conv);
        self.support.need(Helper::Types);
        let n = self.temps;
        self.temps += 1;
        let (parsed, ok, status) = (
            format!("faber_v{n}"),
            format!("faber_ok{n}"),
            format!("faber_s{n}"),
        );
        let mut effect = value.effect;
        let tail = if let Some(recovery) = recovery {
            let fallback_value = self.expr(recovery)?;
            let fallback = self.settle(fallback_value, Ty::BigInt)?;
            effect |= fallback.effect;
            if fallback.value != Value::BigInt {
                return Err(unsupported("recovery value of a different class"));
            }
            format!("{status} == FABER_CONV_OK ? {parsed} : {}", fallback.text)
        } else {
            let failure = self.conversion_failure(Kind::FloatInt, &status)?;
            format!("if ({status} != FABER_CONV_OK) {{ {failure} }} {parsed}")
        };
        let text = format!(
            "(__extension__ ({{ bool {ok} = false; faber_magnus {parsed} = \\
             faber_magnus_from_double(faber_a, {}, {mode}, &{ok}); \\
             int {status} = {ok} ? FABER_CONV_OK : FABER_CONV_RANGE; {tail}; }}))",
            value.text,
        );
        Ok(Operand::new(text, Value::BigInt).with_effect(effect))
    }

    /// Convert an unbounded integer to the checked fixed-width decimal carrier.
    fn magnus_to_decimal(
        &mut self,
        value: &Operand,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::BigInt);
        self.support.need(Helper::Decimal);
        self.support.need(Helper::Conv);
        self.support.need(Helper::Types);
        let n = self.temps;
        self.temps += 1;
        let (raw, fits, cell, status) = (
            format!("faber_v{n}"),
            format!("faber_ok{n}"),
            format!("faber_d{n}"),
            format!("faber_s{n}"),
        );
        let mut effect = value.effect;
        let tail = if let Some(recovery) = recovery {
            let fallback = self.expr(recovery)?;
            if fallback.value != Value::Decimal {
                return Err(unsupported("recovery value of a different class"));
            }
            effect |= fallback.effect;
            format!(
                "{status} == FABER_CONV_OK ? faber_dec_of({cell}) : {}",
                fallback.text
            )
        } else {
            let failure = self.decimal_store_failure("numerus")?;
            format!("if ({status} != FABER_CONV_OK) {{ {failure} }} faber_dec_of({cell})")
        };
        let text = format!(
            "(__extension__ ({{ faber_i128 {raw} = 0; int64_t {cell} = 0; \\
             bool {fits} = faber_magnus_to_i128({}, &{raw}) && \\
             {raw} >= (faber_i128)(-INT64_C(92233720368)) && \\
             {raw} <= (faber_i128)INT64_C(92233720368) && \\
             faber_dec_try_store(faber_dec_int({raw}), &{cell}); \\
             int {status} = {fits} ? FABER_CONV_OK : FABER_CONV_RANGE; {tail}; }}))",
            value.text,
        );
        let mut operand = Operand::new(text, Value::Decimal).with_effect(effect);
        operand.stored = Some(Ty::Decimal);
        Ok(operand)
    }

    /// Resolve the first explicit be/le hint for the unbounded-integer byte route.
    fn inf_endian(&self, params: &[Symbol]) -> Option<EndianHint> {
        hints::endian_hint(params, |param| {
            hints::classify(self.names.resolve_symbol(*param))
        })
    }

    /// Encode an arbitrary-precision integer as minimal two's-complement bytes.
    fn magnus_to_bytes(
        &mut self,
        value: &Operand,
        params: &[Symbol],
    ) -> Result<Operand, CodegenError> {
        let endian = self
            .inf_endian(params)
            .ok_or_else(|| not_yet("inf to list<b8> conversion without a byte-order hint"))?;
        let elem = Elem::Bits(BitsWidth::B8);
        let suffix = self.elem_suffix(elem)?;
        let pointer = self.elem_list_c_pointer(elem)?;
        self.support.need(Helper::BigInt);
        self.support.need(Helper::List(elem, ListOp::New));
        self.support.need(Helper::List(elem, ListOp::Push));
        let n = self.temps;
        self.temps += 1;
        let bytes = format!("faber_mbytes{n}");
        let list = format!("faber_mlist{n}");
        let big_endian = matches!(endian, EndianHint::Be);
        let text = format!(
            "(__extension__ ({{ faber_magnus_bytes {bytes} = faber_magnus_to_bytes(\\
             faber_a, {}, {big_endian}); {pointer} {list} = \\
             faber_list_{suffix}_new(faber_a, (int64_t){bytes}.length); \\
             for (int64_t faber_i = 0; faber_i < (int64_t){bytes}.length; faber_i++) \\
             faber_list_{suffix}_push(faber_a, {list}, {bytes}.items[faber_i]); \\
             {list}; }}))",
            value.text
        );
        Ok(Operand::new(text, Value::List(elem)).with_effect(true))
    }

    /// Decode signed two's-complement bytes in the required endianness.
    fn bytes_to_magnus(
        &mut self,
        value: &Operand,
        params: &[Symbol],
    ) -> Result<Operand, CodegenError> {
        let endian = self
            .inf_endian(params)
            .ok_or_else(|| not_yet("list<b8> to inf conversion without a byte-order hint"))?;
        self.support.need(Helper::BigInt);
        let mut source = value.clone();
        let prelude = self.bind(&mut source)?;
        let big_endian = matches!(endian, EndianHint::Be);
        let text = format!(
            "(__extension__ ({{ {prelude}faber_magnus_from_bytes(faber_a, \\
             ({0})->items, (size_t)({0})->len, {big_endian}); }}))",
            source.text
        );
        Ok(Operand::new(text, Value::BigInt).with_effect(value.effect))
    }

    /// Round the bounded exact decimal carrier into an unbounded integer.
    fn decimal_to_magnus(&mut self, value: &Operand, mode: u8) -> Operand {
        self.support.need(Helper::Decimal);
        self.support.need(Helper::BigInt);
        let helper = match mode {
            0 => "faber_dec_round_floor",
            1 => "faber_dec_round_ceil",
            2 => "faber_dec_round_trunc",
            _ => "faber_dec_round",
        };
        Operand::new(
            format!("faber_magnus_from_i128(faber_a, {helper}({}))", value.text),
            Value::BigInt,
        )
        .with_effect(value.effect)
    }

    /// Map the first recognized rounding hint to the runtime integer mode.
    ///
    /// Modes are floor `0`, ceiling `1`, truncation `2`, and half-even `3`, matched in lower case.
    /// Other hints are ignored. Missing a recognized mode returns a named refusal rather than
    /// choosing implicit rounding.
    fn rounding_mode(&self, params: &[Symbol]) -> Result<u8, CodegenError> {
        for param in params {
            match self.names.resolve_symbol(*param) {
                "floor" => return Ok(0),
                "ceil" => return Ok(1),
                "trunc" => return Ok(2),
                "half_even" => return Ok(3),
                _ => {}
            }
        }
        Err(not_yet(
            "float to integer conversion without a rounding hint",
        ))
    }

    /// Round an exact decimal, then range-check it into a plain or sized integer cell.
    ///
    /// Requires a recognized rounding hint and an integer target class. The returned operand
    /// preserves source effects. Width failures call the runtime's trapping store helpers;
    /// this path has no recovery argument or alternate-exit propagation. Invalid hints or target
    /// classes return named emission errors.
    fn decimal_to_int(
        &mut self,
        value: &Operand,
        class: Ty,
        params: &[Symbol],
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Decimal);
        let rounding = self.rounding_mode(params)?;
        let helper = match rounding {
            0 => "faber_dec_round_floor",
            1 => "faber_dec_round_ceil",
            2 => "faber_dec_round_trunc",
            _ => "faber_dec_round",
        };
        let rounded = Operand::new(format!("{helper}({})", value.text), Value::Exact)
            .with_effect(value.effect);
        match class {
            Ty::Int => {
                self.support.need(Helper::StoreI64);
                Ok(Operand::new(
                    format!("faber_store_i64({}, \"conversion\")", rounded.text),
                    Value::Int,
                )
                .with_effect(value.effect))
            }
            Ty::Sized(width) => Ok(self.store_sized(&rounded, width, "conversion")),
            _ => Err(not_yet("decimal conversion to a non-integer class")),
        }
    }

    /// Choose a text-integer radix: decimal by default, or the last `hex`, `bin`, or `oct` hint.
    ///
    /// Other hints are ignored except `be`, `le`, and `code`, which return a named refusal.
    /// This helper is also called by the checked integer and float-to-integer paths, although
    /// those runtime attempts do not consume its radix result.
    fn radix_hint(&self, params: &[Symbol]) -> Result<u32, CodegenError> {
        let mut radix = 10;
        for param in params {
            match self.names.resolve_symbol(*param) {
                "hex" => radix = 16,
                "bin" => radix = 2,
                "oct" => radix = 8,
                "be" | "le" | "code" => {
                    return Err(not_yet("byte-order or code conversion hint"));
                }
                _ => {}
            }
        }
        Ok(radix)
    }

    /// Build the channel payload for a conversion failure matching the destination type.
    ///
    /// When the destination channel is the built-in `ConversioFault` enum, constructs/selects
    /// a static `g_ConversioFault` record matching its struct layout. Otherwise returns a
    /// counted `faber_text` literal from `faber_conv_reason_text` so text-channel consumers
    /// never read before a bare C string.
    fn conversion_failure_payload(
        &mut self,
        kind: Kind,
        status: &str,
        channel_ty: Option<Ty>,
    ) -> Result<String, CodegenError> {
        if let Some(Ty::Class(def_id)) = channel_ty
            && self.conversio_fault_info(def_id).is_some()
        {
            return match kind {
                Kind::TextInt => {
                    let failed = self.intern_conversio_fault(def_id, false, "textus", "numerus")?;
                    let range = self.intern_conversio_fault(def_id, true, "textus", "numerus")?;
                    Ok(format!(
                        "{status} == FABER_CONV_SYNTAX ? &{failed} : &{range}"
                    ))
                }
                Kind::TextFloat => {
                    let failed = self.intern_conversio_fault(def_id, false, "textus", "fractus")?;
                    Ok(format!("&{failed}"))
                }
                Kind::CharInt => {
                    let failed =
                        self.intern_conversio_fault(def_id, false, "littera", "numerus")?;
                    Ok(format!("&{failed}"))
                }
                Kind::IntInt | Kind::MagnusInt => {
                    let range = self.intern_conversio_fault(def_id, true, "numerus", "numerus")?;
                    Ok(format!("&{range}"))
                }
                Kind::FloatInt => {
                    let range = self.intern_conversio_fault(def_id, true, "fractus", "numerus")?;
                    Ok(format!("&{range}"))
                }
            };
        }
        Ok(format!(
            "faber_conv_reason_text({}, {status})",
            kind.constant()
        ))
    }

    /// Select a recoverable conversion failure's destination, mirroring decimal-store failures.
    ///
    /// An active local handler takes precedence over the function's alternate error channel;
    /// with neither, the conversion keeps the runtime's terminal trap behavior.
    fn conversion_failure(&mut self, kind: Kind, status: &str) -> Result<String, CodegenError> {
        if let Some(channel) = self.channels.last().cloned() {
            self.channel_handlers.insert(channel.clone());
            let channel_ty = self.channel_types.get(&channel).copied().flatten();
            let payload = self.conversion_failure_payload(kind, status, channel_ty)?;
            return Ok(format!(
                "{channel} = (faber_chan){{true, (const void *)({payload})}}; goto {channel}_handler;"
            ));
        }
        let caller_err = self
            .current
            .and_then(|current| self.functions.get(&current))
            .and_then(|current| current.err);
        if let Some(err_ty) = caller_err {
            let payload = self.conversion_failure_payload(kind, status, Some(err_ty))?;
            return Ok(format!(
                "*faber_e = (faber_chan){{true, (const void *)({payload})}}; goto faber_fail;"
            ));
        }
        Ok(format!("faber_conv_fail({}, {status});", kind.constant()))
    }

    /// Emit a checked integer result using a status temporary and target-specific range bounds.
    ///
    /// `kind` must match the source representation; `TextFloat` is refused. `mode` supplies the
    /// float rounding mode, defaulting to floor when absent (the dispatcher normally supplies
    /// it). A `u64` target uses `Value::Exact`; other integer targets use `Value::Int`.
    ///
    /// Recovery is emitted as a lazy runtime branch and settled to the target class, widening an
    /// integer fallback when the result uses the exact carrier. Without recovery, status failure
    /// calls `faber_conv_fail`. Zero status means success; the result temporary must not be read
    /// on a failing attempt. Success marks the result stored to avoid a second narrowing check. A
    /// potentially effectful recovery marks the result effectful for sibling sequencing; the
    /// dispatcher adds the source effect. Invalid targets, hint refusals, and incompatible
    /// recovery classes return emission errors.
    fn fallible_int(
        &mut self,
        value: &Operand,
        class: Ty,
        kind: Kind,
        mode: Option<u8>,
        params: &[Symbol],
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        let Some((low, high, wide)) = int_target(class) else {
            return Err(not_yet("conversion to a non-integer class"));
        };
        self.support.need(Helper::Conv);
        self.support.need(Helper::Types);
        let n = self.temps;
        self.temps += 1;
        let (v, s) = (format!("faber_v{n}"), format!("faber_s{n}"));
        let radix = self.radix_hint(params)?;
        let low_text = bound_text(low);
        let high_text = bound_text(high);
        let attempt = match kind {
            Kind::IntInt => format!(
                "faber_try_int({}, {low_text}, {high_text}, &{v})",
                value.text
            ),
            Kind::MagnusInt => {
                self.support.need(Helper::BigInt);
                format!(
                    "faber_magnus_try_int({}, {low_text}, {high_text}, &{v})",
                    value.text
                )
            }
            Kind::TextInt => format!(
                "faber_try_text_int({}, {radix}, {low_text}, {high_text}, &{v})",
                value.text
            ),
            Kind::FloatInt => format!(
                "faber_try_float_int({}, {}, {low_text}, {high_text}, &{v})",
                value.text,
                mode.unwrap_or(0)
            ),
            Kind::TextFloat => return Err(not_yet("conversion to a non-integer class")),
            Kind::CharInt => {
                return Err(not_yet("character conversion is not an integer parse"));
            }
        };
        let (cast, form) = if wide {
            ("faber_i128", Value::Exact)
        } else {
            ("int64_t", Value::Int)
        };
        let converted = format!("(({cast}){v})");
        let mut effect = false;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                let fallback = self.settle(fallback, class)?;
                effect |= fallback.effect;
                let fallback_text = match (fallback.value, form) {
                    (given, wanted) if given == wanted => fallback.text,
                    // A `u64` result is an exact value; a recovery that fits
                    // an `int64_t` widens to meet it.
                    (Value::Int, Value::Exact) => format!("((faber_i128){})", fallback.text),
                    _ => return Err(unsupported("recovery value of a different class")),
                };
                format!("{s} == 0 ? {converted} : {fallback_text};")
            }
            None => {
                let failure = self.conversion_failure(kind, &s)?;
                format!("if ({s} != 0) {{ {failure} }} {converted};")
            }
        };
        let text = format!("(__extension__ ({{ faber_i128 {v}; int {s} = {attempt}; {tail} }}))");
        let mut operand = Operand::new(text, form).with_effect(effect);
        operand.stored = Some(class);
        Ok(operand)
    }

    /// Parse truth by comparing once-evaluated text with the configured display tokens.
    ///
    /// Comparisons use `strcmp`; no whitespace or case normalization is performed here.
    /// A truth-class fallback is placed only in the unmatched branch; without it, the generated
    /// program calls `faber_conv_fail` with a syntax status. Wrong recovery classes or expression
    /// errors reject emission. The dispatcher adds the source effect flag.
    fn text_to_bool(
        &mut self,
        value: &Operand,
        recovery: Option<&HirExpression>,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Conv);
        let tokens = self.names.display_tokens();
        let (yes, no) = (
            self.text_literal(&tokens.true_)?,
            self.text_literal(&tokens.false_)?,
        );
        let n = self.temps;
        self.temps += 1;
        let (t, v) = (format!("faber_t{n}"), format!("faber_v{n}"));
        let mut effect = false;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != Value::Truth {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!("else {{ {v} = {}; }}", fallback.text)
            }
            None => "else { faber_conv_fail(FABER_CONV_TEXT_BOOL, FABER_CONV_SYNTAX); }".to_owned(),
        };
        let text = format!(
            "(__extension__ ({{ const char *{t} = {}; bool {v}; \
             if (strcmp({t}, {yes}) == 0) {{ {v} = true; }} \
             else if (strcmp({t}, {no}) == 0) {{ {v} = false; }} {tail} {v}; }}))",
            value.text
        );
        Ok(Operand::new(text, Value::Truth).with_effect(effect))
    }

    /// Parse text as binary64 and optionally narrow the result for a binary32 target.
    ///
    /// `float_value` must be `Value::Float` or `Value::Float32`. Parsing supplies a status so
    /// failure selects a same-class lazy fallback or calls `faber_conv_fail`. The narrowing cast
    /// is not a second checked conversion. Wrong recovery classes or expression errors reject
    /// emission. The dispatcher adds the source effect flag. Parsing success need not mean a
    /// finite result, and binary32 narrowing does not select recovery for a binary64 value that
    /// rounds to infinity. The runtime parser, not a host Rust parse during emission, owns the
    /// accepted syntax and status.
    fn text_to_float(
        &mut self,
        value: &Operand,
        recovery: Option<&HirExpression>,
        float_value: Value,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Conv);
        let n = self.temps;
        self.temps += 1;
        let (v, s) = (format!("faber_v{n}"), format!("faber_s{n}"));
        // The parse is binary64 (the runner parses `f64` then rounds at the
        // declared width); an `f32` target narrows the parsed value.
        let narrowed = if float_value == Value::Float32 {
            format!("(float){v}")
        } else {
            v.clone()
        };
        let mut effect = false;
        let tail = match recovery {
            Some(recovery) => {
                let fallback = self.expr(recovery)?;
                if fallback.value != float_value {
                    return Err(unsupported("recovery value of a different class"));
                }
                effect |= fallback.effect;
                format!("{s} == 0 ? {narrowed} : {};", fallback.text)
            }
            None => format!(
                "if ({s} != 0) {{ faber_conv_fail({}, {s}); }} {narrowed};",
                Kind::TextFloat.constant()
            ),
        };
        let text = format!(
            "(__extension__ ({{ double {v} = 0.0; int {s} = faber_try_text_float({}, &{v}); {tail} }}))",
            value.text
        );
        Ok(Operand::new(text, float_value).with_effect(effect))
    }
}

/// Spell an integer-target bound as a C expression accepted by `faber_i128` arguments.
///
/// Callers supply bounds in `[-2^63, 2^64 - 1]`, not arbitrary `i128` values. `INT64_MIN` avoids
/// negating an unrepresentable positive signed literal; larger positive bounds use `UINT64_C`
/// before widening, so C never parses them as overflowing signed constants.
pub(crate) fn bound_text(value: i128) -> String {
    if value == i128::from(i64::MIN) {
        "INT64_MIN".to_owned()
    } else if value < 0 {
        format!("-(faber_i128)INT64_C({})", value.unsigned_abs())
    } else if value > i128::from(i64::MAX) {
        format!("(faber_i128)UINT64_C({value})")
    } else {
        format!("(faber_i128)INT64_C({value})")
    }
}
