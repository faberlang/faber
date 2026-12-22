//! Float display helper for the Swift tier.
//!
//! Swift prints `nan` / `1e-05` / `1e+16` where every other target prints
//! `NaN` and plain decimal digits. The contract is the MIR runner's
//! `display_float_at_width` (`radix-runtime-contract::display_fractus`): NaN is
//! `NaN`, infinities are `inf` / `-inf`, a whole value shows one fraction digit
//! (`3.0`, `-0.0`), and no value uses an exponent. An `f64` whole value prints
//! its exact decimal expansion; an `f32` prints its shortest round-trip digits.
//! Floats shown by `print`, `vide`, `mone`, string interpolation, and as
//! members of lists, maps, tuples, options and genus literals go through it.

use crate::SwiftCodegen;
use radix_types::{NumericWidth, Primitive, Type, TypeId};

/// Swift source of the two display functions, emitted once into the prologue
/// of a program that shows a float.
pub(crate) const FLOAT_DISPLAY_HELPER: &str = r#"func faberFractusPlain(_ description: String) -> String {
    var text = Substring(description)
    var sign = ""
    if text.hasPrefix("-") {
        sign = "-"
        text = text.dropFirst()
    }
    var exponent = 0
    if let marker = text.firstIndex(where: { $0 == "e" || $0 == "E" }) {
        exponent = Int(text[text.index(after: marker)...]) ?? 0
        text = text[..<marker]
    }
    var whole = Substring(text)
    var fraction = Substring("")
    if let dot = text.firstIndex(of: ".") {
        whole = text[..<dot]
        fraction = text[text.index(after: dot)...]
    }
    let digits = Array(String(whole) + String(fraction))
    let point = whole.count + exponent
    var shown: String
    if point <= 0 {
        shown = "0." + String(repeating: "0", count: -point) + String(digits)
    } else if point >= digits.count {
        shown = String(digits) + String(repeating: "0", count: point - digits.count) + ".0"
    } else {
        shown = String(digits[..<point]) + "." + String(digits[point...])
    }
    return sign + shown
}

func faberFractus64(_ value: Double) -> String {
    if value.isNaN { return "NaN" }
    if value.isInfinite { return value < 0 ? "-inf" : "inf" }
    if value.rounded(.towardZero) == value {
        let sign = value.sign == .minus ? "-" : ""
        let magnitude = value.magnitude
        if magnitude < 9.0e18 { return sign + String(UInt64(magnitude)) + ".0" }
        var digits = Array(String(magnitude.significandBitPattern | (UInt64(1) << 52)).utf8.reversed().map { $0 - 48 })
        for _ in 0..<(Int(magnitude.exponent) - 52) {
            var carry: UInt8 = 0
            for index in 0..<digits.count {
                let doubled = digits[index] * 2 + carry
                digits[index] = doubled % 10
                carry = doubled / 10
            }
            if carry > 0 { digits.append(carry) }
        }
        return sign + String(decoding: digits.reversed().map { $0 + 48 }, as: UTF8.self) + ".0"
    }
    return faberFractusPlain(value.description)
}

func faberFractus32(_ value: Float) -> String {
    if value.isNaN { return "NaN" }
    if value.isInfinite { return value < 0 ? "-inf" : "inf" }
    return faberFractusPlain(value.description)
}"#;

/// The float width of a displayed type, or `None` for a non-float.
fn float_width(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<NumericWidth> {
    loop {
        match codegen.ty(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Float) => return Some(NumericWidth::F64),
            Type::SizedNumeric(Primitive::Float, width) | Type::PolicyFloat(_, width) => {
                return Some(*width);
            }
            _ => return None,
        }
    }
}

/// Whether `ty` is a float the display helper renders.
pub(crate) fn is_float(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    float_width(codegen, ty).is_some()
}

/// A Swift `String` expression showing `value` of float type `ty`, or `None`
/// when `ty` is not a float. Marks the helper as needed.
pub(crate) fn show_float(codegen: &SwiftCodegen<'_>, value: &str, ty: TypeId) -> Option<String> {
    let width = float_width(codegen, ty)?;
    codegen.uses_float_display.set(true);
    Some(match width {
        NumericWidth::F64 => format!("faberFractus64({value})"),
        NumericWidth::F32 => format!("faberFractus32({value})"),
        _ => format!("faberFractus32(Float({value}))"),
    })
}
