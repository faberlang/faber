//! Swift lowering for the `¶` format operator.
//!
//! The checker has already parsed and validated the literal spec. This module
//! re-parses that shared representation so the Swift expression calls a small
//! prologue renderer with the same subject, alignment and precision facts.

use crate::SwiftCodegen;
use crate::expr::generate_expr;
use crate::float_display;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::HirExpression;
use radix_types::format_spec::{
    FormatAlign, FormatKind, FormatSpec, FormatSubject, InstansPreset, format_subject,
    parse_format_spec,
};

/// Shared Swift-side `¶` renderers. The caller emits this block only when a
/// generated expression names one of its functions.
pub(crate) const HELPERS: &str = r#"func faberFormatPad(_ sign: String, _ body: String, _ fill: String, _ align: String, _ zero: Bool, _ width: Int, _ zeroOK: Bool) -> String {
    let length = sign.unicodeScalars.count + body.unicodeScalars.count
    let padding = max(0, width - length)
    if padding == 0 { return sign + body }
    if zero && zeroOK { return sign + String(repeating: "0", count: padding) + body }
    let spaces = String(repeating: fill, count: padding)
    switch align {
    case "<": return sign + body + spaces
    case "^":
        let left = padding / 2
        return String(repeating: fill, count: left) + sign + body + String(repeating: fill, count: padding - left)
    default: return spaces + sign + body
    }
}
func faberFormatSci(_ value: Double, _ precision: Int) -> String {
    if value == 0 {
        return precision > 0 ? "0." + String(repeating: "0", count: precision) + "e0" : "0e0"
    }
    let raw: String
    if precision >= 0 {
        raw = String(format: "%.*e", locale: Locale(identifier: "en_US_POSIX"), precision, value)
    } else {
        raw = value.description
    }
    let parts = raw.lowercased().split(separator: "e", omittingEmptySubsequences: false)
    var mantissa: String
    var exponent: Int
    if parts.count == 2 {
        mantissa = String(parts[0])
        exponent = Int(parts[1]) ?? 0
    } else {
        let text = String(parts[0])
        let pieces = text.split(separator: ".", omittingEmptySubsequences: false)
        let whole = String(pieces.first ?? "0")
        let fraction = pieces.count > 1 ? String(pieces[1]) : ""
        let digits = whole + fraction
        if let first = digits.firstIndex(where: { $0 != "0" }) {
            let leading = digits.distance(from: digits.startIndex, to: first)
            exponent = whole.count - leading - 1
            let significant = String(digits[first...]).replacingOccurrences(of: "0+$", with: "", options: .regularExpression)
            mantissa = significant.isEmpty ? "0" : String(significant.prefix(1)) + (significant.count > 1 ? "." + significant.dropFirst() : "")
        } else {
            mantissa = "0"
            exponent = 0
        }
    }
    if precision < 0, let dot = mantissa.firstIndex(of: ".") {
        while mantissa.last == "0" { mantissa.removeLast() }
        if mantissa.last == "." { mantissa.removeLast() }
        if mantissa.isEmpty { mantissa = String(mantissa[..<dot]) }
    }
    return mantissa + "e" + String(exponent)
}
func faberFormatInteger(_ value: Int128, _ fill: String, _ align: String, _ plus: Bool, _ zero: Bool, _ width: Int, _ precision: Int, _ kind: String) -> String {
    let negative = value < 0
    let magnitude = value.magnitude
    let body: String
    switch kind {
    case "d": body = String(magnitude)
    case "X": body = String(magnitude, radix: 16).uppercased()
    case "x": body = String(magnitude, radix: 16)
    case "b": body = String(magnitude, radix: 2)
    case "o": body = String(magnitude, radix: 8)
    case "e": body = faberFormatSci(Double(magnitude), precision)
    default:
        let digits = String(magnitude)
        body = precision > 0 ? digits + "." + String(repeating: "0", count: precision) : digits
    }
    let sign = negative ? "-" : (plus ? "+" : "")
    return faberFormatPad(sign, body, fill, align, zero, width, true)
}
func faberFormatFloat(_ value: Double, _ fill: String, _ align: String, _ plus: Bool, _ zero: Bool, _ width: Int, _ precision: Int, _ kind: String, _ ordinary: String) -> String {
    if value.isNaN { return faberFormatPad("", "NaN", fill, align, false, width, false) }
    let negative = value.sign == .minus
    let sign = negative ? "-" : (plus ? "+" : "")
    if value.isInfinite { return faberFormatPad(sign, "∞", fill, align, false, width, false) }
    let magnitude = abs(value)
    let body: String
    if kind == "e" {
        body = faberFormatSci(magnitude, precision)
    } else if precision >= 0 {
        body = String(format: "%.*f", locale: Locale(identifier: "en_US_POSIX"), precision, magnitude)
    } else {
        body = ordinary
    }
    return faberFormatPad(sign, body, fill, align, zero, width, true)
}
func faberFormatText(_ value: String, _ fill: String, _ align: String, _ width: Int, _ precision: Int) -> String {
    let body = precision >= 0 ? String(value.unicodeScalars.prefix(precision)) : value
    return faberFormatPad("", body, fill, align, false, width, false)
}
func faberFormatDecimal(_ value: Int128, _ fill: String, _ align: String, _ plus: Bool, _ zero: Bool, _ width: Int, _ precision: Int, _ kind: String) -> String {
    let negative = value < 0
    let magnitude = value.magnitude
    let body: String
    if kind == "e" {
        body = faberFormatDecimalSci(magnitude, precision)
    } else if precision >= 0 && precision < 8 {
        var divisor: UInt128 = 1
        for _ in 0..<(8 - precision) { divisor *= 10 }
        var rounded = magnitude / divisor
        let remainder = magnitude % divisor
        let half = divisor / 2
        if remainder > half || (remainder == half && rounded % 2 == 1) { rounded += 1 }
        let digits = String(rounded).leftPadded(to: precision + 1)
        let split = digits.index(digits.endIndex, offsetBy: -precision)
        body = precision == 0 ? digits : String(digits[..<split]) + "." + String(digits[split...])
    } else {
        let digits = String(magnitude).leftPadded(to: 9)
        let split = digits.index(digits.endIndex, offsetBy: -8)
        let whole = String(digits[..<split])
        var fraction = String(digits[split...])
        if precision < 0 { while fraction.last == "0" { fraction.removeLast() } }
        else if precision > 8 { fraction += String(repeating: "0", count: precision - 8) }
        body = fraction.isEmpty ? whole : whole + "." + fraction
    }
    let sign = negative ? "-" : (plus ? "+" : "")
    return faberFormatPad(sign, body, fill, align, zero, width, true)
}
private extension String {
    func leftPadded(to width: Int) -> String {
        count >= width ? self : String(repeating: "0", count: width - count) + self
    }
}
func faberFormatDecimalSci(_ magnitude: UInt128, _ precision: Int) -> String {
    if magnitude == 0 { return precision > 0 ? "0." + String(repeating: "0", count: precision) + "e0" : "0e0" }
    var digits = String(magnitude)
    var scale = 8
    var exponent = digits.count - 1 - scale
    while scale > 0 && digits.last == "0" { digits.removeLast(); scale -= 1 }
    while digits.last == "0" { digits.removeLast() }
    if precision >= 0 {
        let significant = precision + 1
        if digits.count > significant {
            let cut = digits.index(digits.startIndex, offsetBy: significant)
            let kept = String(digits[..<cut])
            let discarded = digits[cut...]
            var rounded = UInt128(kept) ?? 0
            let first = discarded.first ?? "0"
            let restNonzero = discarded.dropFirst().contains(where: { $0 != "0" })
            if first > "5" || (first == "5" && (restNonzero || rounded % 2 == 1)) { rounded += 1 }
            digits = String(rounded)
            if digits.count > significant {
                exponent += 1
                digits = String(digits.prefix(significant))
            }
        }
        if digits.count < significant { digits += String(repeating: "0", count: significant - digits.count) }
        let first = String(digits.prefix(1))
        return first + (precision > 0 ? "." + String(digits.dropFirst()) : "") + "e" + String(exponent)
    }
    let coefficient = String(digits.prefix(1)) + (digits.count > 1 ? "." + digits.dropFirst() : "")
    return coefficient + "e" + String(exponent)
}
func faberFormatMagnus(_ value: Magnus, _ fill: String, _ align: String, _ plus: Bool, _ zero: Bool, _ width: Int, _ precision: Int, _ kind: String) -> String {
    let negative = value.isNegative
    let magnitude = negative ? -value : value
    let body: String
    switch kind {
    case "d": body = magnitude.toString(base: 10)
    case "X": body = magnitude.toString(base: 16).uppercased()
    case "x": body = magnitude.toString(base: 16)
    case "b": body = magnitude.toString(base: 2)
    case "o": body = magnitude.toString(base: 8)
    case "e": body = faberFormatMagnusSci(magnitude, precision)
    default:
        let digits = magnitude.toString(base: 10)
        body = precision > 0 ? digits + "." + String(repeating: "0", count: precision) : digits
    }
    let sign = negative ? "-" : (plus ? "+" : "")
    return faberFormatPad(sign, body, fill, align, zero, width, true)
}
func faberFormatMagnusSci(_ magnitude: Magnus, _ precision: Int) -> String {
    var digits = Array(magnitude.toString(base: 10))
    var exponent = digits.count - 1
    if precision >= 0 {
        let significant = precision + 1
        if digits.count > significant {
            let first = digits[significant]
            let restNonzero = digits.dropFirst(significant + 1).contains(where: { $0 != "0" })
            let odd = (digits[significant - 1].wholeNumberValue! % 2) == 1
            let roundUp = first > "5" || (first == "5" && (restNonzero || odd))
            digits = Array(digits.prefix(significant))
            if roundUp {
                var i = digits.count
                while i > 0 {
                    i -= 1
                    if digits[i] != "9" {
                        digits[i] = Character(String(digits[i].wholeNumberValue! + 1))
                        break
                    }
                    digits[i] = "0"
                }
                if digits[0] == "0" { digits[0] = "1"; exponent += 1 }
            }
        }
        if digits.count < significant { digits += Array(repeating: "0", count: significant - digits.count) }
    } else {
        while digits.count > 1 && digits.last == "0" { digits.removeLast() }
    }
    let coefficient = String(digits.prefix(1)) + (digits.count > 1 ? "." + String(digits.dropFirst()) : "")
    return coefficient + "e" + String(exponent)
}
func faberFormatInstant(_ value: Date, _ preset: String) -> String {
    let formatter = ISO8601DateFormatter()
    formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    var iso = formatter.string(from: value)
    if iso.hasSuffix(".000Z") { iso.removeLast(5); iso += "Z" }
    switch preset {
    case "date": return String(iso.prefix(while: { $0 != "T" }))
    case "time":
        guard let marker = iso.firstIndex(of: "T") else { return "" }
        return String(iso[iso.index(after: marker)...].prefix(8))
    default: return iso
    }
}"#;

fn error(message: &str, issue: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
    }
}

fn layout_arguments(
    spec: &radix_types::format_spec::LayoutSpec,
    default_align: FormatAlign,
) -> (String, String, bool, bool, usize, i64, String) {
    let align = match spec.align.unwrap_or(default_align) {
        FormatAlign::Left => "<",
        FormatAlign::Right => ">",
        FormatAlign::Center => "^",
    };
    let kind = match spec.kind {
        Some(FormatKind::Decimal) => "d",
        Some(FormatKind::UpperHex) => "X",
        Some(FormatKind::Hex) => "x",
        Some(FormatKind::Binary) => "b",
        Some(FormatKind::Octal) => "o",
        Some(FormatKind::Scientific) => "e",
        None => " ",
    };
    (
        format!("{:?}", spec.fill.to_string()),
        format!("{align:?}"),
        spec.plus,
        spec.zero,
        spec.width.unwrap_or(0),
        spec.precision
            .map_or(-1, |value| i64::try_from(value).unwrap_or(i64::MAX)),
        format!("{kind:?}"),
    )
}

/// Emit one validated `¶` expression as a call to the corresponding helper.
pub(crate) fn generate_format_expr(
    codegen: &SwiftCodegen<'_>,
    value: &HirExpression,
    spec: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(ty) = value.ty else {
        return Err(error(
            "Swift ¶ formatting needs a resolved operand type",
            "swift_format_type_unresolved",
        ));
    };
    codegen.uses_format_helper.set(true);
    let parsed = parse_format_spec(codegen.resolve_symbol(spec)).map_err(|_| {
        error(
            "Swift ¶ formatting spec did not parse",
            "swift_format_spec_invalid",
        )
    })?;
    let subject = format_subject(codegen.types, ty);
    match (subject, parsed) {
        (FormatSubject::Signed, FormatSpec::Layout(layout))
            if crate::expr::inf::is_inf_expr(codegen, value) =>
        {
            let (fill, align, plus, zero, width, precision, kind) =
                layout_arguments(&layout, FormatAlign::Right);
            writer.write("faberFormatMagnus(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                ", {fill}, {align}, {plus}, {zero}, {width}, {precision}, {kind})"
            ));
        }
        (FormatSubject::Signed | FormatSubject::Unsigned, FormatSpec::Layout(layout)) => {
            let (fill, align, plus, zero, width, precision, kind) =
                layout_arguments(&layout, FormatAlign::Right);
            writer.write("faberFormatInteger(Int128(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                "), {fill}, {align}, {plus}, {zero}, {width}, {precision}, {kind})"
            ));
        }
        (FormatSubject::Decimal, FormatSpec::Layout(layout)) => {
            let (fill, align, plus, zero, width, precision, kind) =
                layout_arguments(&layout, FormatAlign::Right);
            writer.write("faberFormatDecimal(Int128(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(
                "), {fill}, {align}, {plus}, {zero}, {width}, {precision}, {kind})"
            ));
        }
        (FormatSubject::Float, FormatSpec::Layout(layout)) => {
            let (fill, align, plus, zero, width, precision, kind) =
                layout_arguments(&layout, FormatAlign::Right);
            writer.write("({ () -> String in let __faber_format_value = ");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!("; return faberFormatFloat(Double(__faber_format_value), {fill}, {align}, {plus}, {zero}, {width}, {precision}, {kind}, "));
            let ordinary = float_display::show_float(codegen, "abs(__faber_format_value)", ty)
                .ok_or_else(|| {
                    error(
                        "Swift ¶ float type has no display width",
                        "swift_format_float_width",
                    )
                })?;
            writer.write(&ordinary);
            writer.write(") })()");
        }
        (FormatSubject::Text, FormatSpec::Layout(layout)) => {
            let (fill, align, _, _, width, precision, _) =
                layout_arguments(&layout, FormatAlign::Left);
            writer.write("faberFormatText(");
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(", {fill}, {align}, {width}, {precision})"));
        }
        (FormatSubject::Instant, FormatSpec::Preset(preset)) => {
            let preset = match preset {
                InstansPreset::Iso => "iso",
                InstansPreset::Date => "date",
                InstansPreset::Time => "time",
            };
            let (_, payload) = codegen.types.peel_access_marker(ty);
            if matches!(codegen.ty(payload), radix_types::Type::SizedInstant(_)) {
                writer.write("faberSizedInstansFormat(");
                generate_expr(codegen, value, writer)?;
                writer.write(&format!(", {preset:?})"));
            } else {
                writer.write("faberFormatInstant(");
                generate_expr(codegen, value, writer)?;
                writer.write(&format!(", {preset:?})"));
            }
        }
        _ => {
            return Err(error(
                "Swift ¶ formatting does not support this operand/spec pair",
                "swift_format_unsupported",
            ));
        }
    }
    Ok(())
}
