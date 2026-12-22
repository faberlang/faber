//! Float cells on the Rust target (N7e, #509).
//!
//! An unranged `saturating<W>` cell is the bare float of width `W`, clamped to
//! `[min_finite, max_finite]` and NaN-trapped where a value is stored into it;
//! an unranged `trapping<W>` cell is the same float, checked for finiteness. A
//! ranged float cell (`trapping|saturating<W, lo…hi>` or `‥`)
//! also carries the bare float of width `W`, with range/NaN traps or NaN-trapping
//! clamps applied inline at stores and explicit conversions. Every type-driven
//! lookup reads a float cell as the bare float of its width (this module's
//! [`effective_width`], [`bare_view`], and `type_from_id`); only store and
//! conversion boundaries inspect the policy and range.

use radix_types::{FloatPolicy, NumericWidth, Type, TypeId, TypeTable};

/// The numeric width of a type, reading a float cell (unranged or ranged) as the
/// bare float of its width (the shared lookup knows only the bare types).
pub(crate) fn effective_width(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    match types.get(ty) {
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => Some(*width),
        Type::Alias(_, inner) => effective_width(types, *inner),
        _ => radix_types::numeric_width::effective_width(types, ty),
    }
}

/// The policy and width of an unranged float cell, looking through aliases.
pub(crate) fn float_cell(types: &TypeTable, ty: TypeId) -> Option<(FloatPolicy, NumericWidth)> {
    match types.get(ty) {
        Type::PolicyFloat(policy, width) => Some((*policy, *width)),
        Type::Alias(_, inner) => float_cell(types, *inner),
        _ => None,
    }
}

/// The width of an unranged `trapping<f32>` or `trapping<f64>` cell. `f16` and
/// `bf16` cells have no Rust carrier and are refused with the bare half floats
/// before a store is reached.
pub(crate) fn trapping_float_cell(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    match float_cell(types, ty)? {
        (FloatPolicy::Trapping, width @ (NumericWidth::F32 | NumericWidth::F64)) => Some(width),
        _ => None,
    }
}

/// The width of an unranged `saturating<f32>` or `saturating<f64>` cell, which
/// clamps to `[min_finite, max_finite]` and traps on NaN at the store or
/// conversion.
pub(crate) fn saturating_float_cell(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    match float_cell(types, ty)? {
        (FloatPolicy::Saturating, width @ (NumericWidth::F32 | NumericWidth::F64)) => Some(width),
        _ => None,
    }
}

/// The finite endpoints of an unranged `saturating<f32/f64>` cell as Rust
/// `from_bits` expressions, so emitted source never rounds a bound.
pub(crate) fn unranged_saturating_bounds(width: NumericWidth) -> (String, String) {
    let format = match width {
        NumericWidth::F32 => radix_types::FloatFormat::F32,
        NumericWidth::F64 => radix_types::FloatFormat::F64,
        _ => return (String::new(), String::new()),
    };
    (
        float_bits_expr(width, format.min_finite().to_bits()),
        float_bits_expr(width, format.max_finite().to_bits()),
    )
}

/// The policy, width, rounded endpoint bits, and upper-bound inclusivity of a
/// ranged float cell (`f32` or `f64`), looking through aliases.
pub(crate) fn ranged_float_cell(
    types: &TypeTable,
    ty: TypeId,
) -> Option<(FloatPolicy, NumericWidth, u64, u64, bool)> {
    match types.ranged_float_parts(ty)? {
        (policy, width @ (NumericWidth::F32 | NumericWidth::F64), lo, hi, hi_inclusive) => {
            Some((policy, width, lo, hi, hi_inclusive))
        }
        _ => None,
    }
}

/// Format an `f64`-bit-encoded bound constant as an exact Rust `f32::from_bits`
/// or `f64::from_bits` expression so emitted source never rounds the bound.
pub(crate) fn float_bits_expr(width: NumericWidth, f64_bits: u64) -> String {
    if width == NumericWidth::F32 {
        #[allow(clippy::cast_possible_truncation)]
        let bits = (f64::from_bits(f64_bits) as f32).to_bits();
        format!("f32::from_bits(0x{bits:08x}_u32)")
    } else {
        format!("f64::from_bits(0x{f64_bits:016x}_u64)")
    }
}

/// Inclusive upper clamp bound expression for a saturating ranged float at `width`.
///
/// For `…` (`hi_inclusive = true`), returns `hi` directly. For `‥`, returns the largest
/// representable float strictly below `hi` at `width` (so `‥∞` maps to `f32::MAX` or
/// `f64::MAX`, and `‥0.0` maps to `-MIN_POSITIVE_SUBNORMAL` at `width`).
pub(crate) fn ranged_float_clamp_upper_expr(
    width: NumericWidth,
    hi_bits: u64,
    hi_inclusive: bool,
) -> String {
    let hi = f64::from_bits(hi_bits);
    if width == NumericWidth::F32 {
        #[allow(clippy::cast_possible_truncation)]
        let narrow = hi as f32;
        let bound = if hi_inclusive {
            narrow
        } else {
            narrow.next_down()
        };
        format!("f32::from_bits(0x{:08x}_u32)", bound.to_bits())
    } else {
        let bound = if hi_inclusive { hi } else { hi.next_down() };
        format!("f64::from_bits(0x{:016x}_u64)", bound.to_bits())
    }
}

/// The type behind `ty` for a type-driven lookup: a float cell (unranged or
/// ranged, directly or through aliases) reads as the bare float of its width; a
/// byte list (`lista<b8>`, the type the word `octeti` resolves to, need 6a13d711)
/// reads as the bytes primitive whose conversion arms it takes; any other type is
/// returned as the table holds it once alias wrappers are peeled (an aliased
/// bounded list converts through the arms of the list it names).
pub(crate) fn bare_view(types: &TypeTable, ty: TypeId) -> &Type {
    static BYTES: Type = Type::Primitive(radix_types::Primitive::Bytes);
    static F16: Type = Type::SizedNumeric(radix_types::Primitive::Float, NumericWidth::F16);
    static BF16: Type = Type::SizedNumeric(radix_types::Primitive::Float, NumericWidth::BF16);
    static F32: Type = Type::SizedNumeric(radix_types::Primitive::Float, NumericWidth::F32);
    static F64: Type = Type::SizedNumeric(radix_types::Primitive::Float, NumericWidth::F64);
    let mut ty = ty;
    while let Type::Alias(_, resolved) = types.get(ty) {
        ty = *resolved;
    }
    let float_width = float_cell(types, ty)
        .map(|(_, width)| width)
        .or_else(|| types.ranged_float_parts(ty).map(|(_, width, ..)| width));
    match float_width {
        Some(NumericWidth::F16) => &F16,
        Some(NumericWidth::BF16) => &BF16,
        Some(NumericWidth::F32) => &F32,
        Some(_) => &F64,
        // `lista<b8>` reads as the byte list the retired `octeti` word named
        // (need 6a13d711).
        None => match types.get(ty) {
            Type::Array(element)
                if matches!(types.get(*element), Type::Bits(radix_types::BitsWidth::B8)) =>
            {
                &BYTES
            }
            other => other,
        },
    }
}
