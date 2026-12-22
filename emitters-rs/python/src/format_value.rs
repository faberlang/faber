//! Python emission for the `¶` format operator on integers (D2.1, D2.5; inf
//! ruling 42).
//!
//! The Python floor lowers `¶` for integer subjects only (`numerus`, every
//! bounded width, and the unbounded `inf`, which Python's own `int` carries):
//! one `_faber_fmt_int` helper call per site, with the parsed spec spelled as
//! arguments. The helper reproduces the integer arm of the reference renderer
//! in `radix_types::format_spec` (precision pads zeros, radix kinds print sign
//! plus magnitude, scientific uses the `1.5e3` shape, widths count code
//! points). Float, text and instant subjects stay declined, as before.

use crate::PythonCodegen;
use crate::error::not_yet;
use crate::expr::{generate_expr, python_string};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_types::format_spec::{
    FormatAlign, FormatKind, FormatSpec, FormatSubject, InstansPreset, LayoutSpec, format_subject,
    parse_format_spec,
};

const HELPERS: &str = r#"def _faber_fmt_sci(mag, precision):
    if precision >= 0:
        text = "%.*e" % (precision, float(mag))
    else:
        from decimal import Decimal
        text = format(Decimal(repr(float(mag))).normalize(), "e")
    mantissa, exponent = text.split("e")
    return mantissa + "e" + str(int(exponent))

def _faber_fmt_int(value, fill, align, plus, zero, width, precision, kind):
    negative = value < 0
    magnitude = -value if negative else value
    if kind in ("d", "x", "X", "b", "o"):
        body = format(magnitude, kind)
    elif kind == "e":
        body = _faber_fmt_sci(magnitude, precision)
    else:
        body = str(magnitude) + ("." + "0" * precision if precision > 0 else "")
    sign = "-" if negative else ("+" if plus else "")
    pad = width - len(sign) - len(body)
    if pad <= 0:
        return sign + body
    if zero:
        return sign + "0" * pad + body
    if align == "<":
        return sign + body + fill * pad
    if align == "^":
        return fill * (pad // 2) + sign + body + fill * (pad - pad // 2)
    return fill * pad + sign + body
"#;

const FLOAT_HELPER: &str = r#"def _faber_fmt_float(value, fill, align, plus, zero, width, precision, kind):
    if value != value:
        sign, body, zero_ok = "", "NaN", False
    else:
        negative = __import__("math").copysign(1, value) < 0
        sign = "-" if negative else ("+" if plus else "")
        magnitude = abs(value)
        zero_ok = True
        if magnitude == float("inf"):
            body, zero_ok = "\u221e", False
        elif kind == "e":
            body = _faber_fmt_sci(magnitude, precision)
        elif precision >= 0:
            body = "%.*f" % (precision, magnitude)
        elif magnitude == int(magnitude):
            body = "%.1f" % magnitude
        else:
            from decimal import Decimal
            body = format(Decimal(repr(magnitude)), "f")
            if "." in body:
                body = body.rstrip("0").rstrip(".")
    pad = width - len(sign) - len(body)
    if pad <= 0:
        return sign + body
    if zero and zero_ok:
        return sign + "0" * pad + body
    if align == "<":
        return sign + body + fill * pad
    if align == "^":
        return fill * (pad // 2) + sign + body + fill * (pad - pad // 2)
    return fill * pad + sign + body
"#;

const TEXT_HELPER: &str = r#"def _faber_fmt_text(value, fill, align, width, precision):
    body = value[:precision] if precision >= 0 else value
    pad = width - len(body)
    if pad <= 0:
        return body
    if align == ">":
        return fill * pad + body
    if align == "^":
        return fill * (pad // 2) + body + fill * (pad - pad // 2)
    return body + fill * pad
"#;

const DECIMAL_HELPER: &str = r#"def _faber_fmt_dec_sci(magnitude, scale, precision):
    if magnitude == 0:
        if precision > 0:
            return "0." + "0" * precision + "e0"
        return "0e0"
    digits = str(magnitude)
    while scale > 0 and digits.endswith("0"):
        digits = digits[:-1]
        scale -= 1
    exponent = len(digits) - 1 - scale
    if precision >= 0:
        significant = precision + 1
        if len(digits) > significant:
            dropped = len(digits) - significant
            divisor = 10 ** dropped
            whole, remainder = divmod(int(digits), divisor)
            twice = remainder * 2
            if twice > divisor or (twice == divisor and whole % 2 == 1):
                whole += 1
            digits = str(whole)
            while len(digits) > significant and digits.endswith("0"):
                digits = digits[:-1]
                exponent += 1
        elif len(digits) < significant:
            digits = digits + "0" * (significant - len(digits))
        body = digits[0]
        if precision > 0:
            body = body + "." + digits[1:]
        return body + "e" + str(exponent)
    coefficient = digits.rstrip("0")
    if len(coefficient) > 1:
        return coefficient[0] + "." + coefficient[1:] + "e" + str(exponent)
    return coefficient + "e" + str(exponent)

def _faber_fmt_dec(carrier, fill, align, plus, zero, width, precision, kind):
    scale = 8
    magnitude = abs(carrier)
    if kind == "e":
        body = _faber_fmt_dec_sci(magnitude, scale, precision)
    else:
        if precision >= 0 and precision < scale:
            divisor = 10 ** (scale - precision)
            whole, remainder = divmod(magnitude, divisor)
            twice = remainder * 2
            if twice > divisor or (twice == divisor and whole % 2 == 1):
                whole += 1
            text = str(whole).rjust(precision + 1, "0")
            whole_part = text[:-precision] if precision > 0 else text
            fraction = text[-precision:] if precision > 0 else ""
        else:
            text = str(magnitude).rjust(scale + 1, "0")
            whole_part = text[:-scale] if scale > 0 else text
            fraction = text[-scale:] if scale > 0 else ""
            if precision < 0:
                fraction = fraction.rstrip("0")
            else:
                fraction = fraction + "0" * (precision - scale)
        body = whole_part if fraction == "" else whole_part + "." + fraction
    sign = "-" if carrier < 0 else ("+" if plus else "")
    pad = width - len(sign) - len(body)
    if pad <= 0:
        return sign + body
    if zero:
        return sign + "0" * pad + body
    if align == "<":
        return sign + body + fill * pad
    if align == "^":
        return fill * (pad // 2) + sign + body + fill * (pad - pad // 2)
    return fill * pad + sign + body
"#;

/// The layout of a `¶` site this backend lowers, with its subject: an
/// integer, a float (not a bare `f32` display) or a text.
fn layout_of(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
) -> Option<(FormatSubject, LayoutSpec)> {
    let HirExpressionKind::Format { value, spec } = &expr.kind else {
        return None;
    };
    let subject = value.ty.map_or(FormatSubject::Unsupported, |ty| {
        format_subject(codegen.types, ty)
    });
    if !matches!(
        subject,
        FormatSubject::Signed
            | FormatSubject::Unsigned
            | FormatSubject::Float
            | FormatSubject::Text
            | FormatSubject::Decimal
    ) {
        return None;
    }
    let Ok(FormatSpec::Layout(layout)) = parse_format_spec(codegen.resolve_symbol(*spec)) else {
        return None;
    };
    // A bare `f32` shows its shortest `f32` digits, which this helper does not carry.
    if subject == FormatSubject::Float
        && layout.precision.is_none()
        && layout.kind.is_none()
        && crate::intrinsic::float_width(codegen, value) == Some(crate::intrinsic::FloatWidth::F32)
    {
        return None;
    }
    Some((subject, layout))
}

/// Which `¶` helpers the unit needs.
#[derive(Default, Clone, Copy)]
pub(crate) struct Uses {
    numeric: NumericUses,
    text: bool,
}

/// Numeric formatting helpers, distinct from text layout.
#[derive(Default, Clone, Copy)]
struct NumericUses {
    int: bool,
    float: bool,
    decimal: bool,
}

/// Which `¶` helpers the unit's sites need.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> Uses {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        uses: Uses,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match layout_of(self.codegen, expr).map(|(subject, _)| subject) {
                Some(FormatSubject::Signed | FormatSubject::Unsigned) => {
                    self.uses.numeric.int = true;
                }
                Some(FormatSubject::Float) => {
                    self.uses.numeric.float = true;
                    self.uses.numeric.int = true;
                }
                Some(FormatSubject::Text) => self.uses.text = true,
                Some(FormatSubject::Decimal) => self.uses.numeric.decimal = true,
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        uses: Uses::default(),
    };
    finder.visit_program(hir);
    finder.uses
}

pub(crate) fn write_helpers(writer: &mut CodeWriter, used: Uses) {
    if used.numeric.int {
        for line in HELPERS.lines() {
            writer.writeln(line);
        }
        writer.newline();
    }
    if used.numeric.float {
        for line in FLOAT_HELPER.lines() {
            writer.writeln(line);
        }
        writer.newline();
    }
    if used.text {
        for line in TEXT_HELPER.lines() {
            writer.writeln(line);
        }
        writer.newline();
    }
    if used.numeric.decimal {
        for line in DECIMAL_HELPER.lines() {
            writer.writeln(line);
        }
        writer.newline();
    }
}

/// Emit `value ¶ "spec"` as one `_faber_fmt_int` call.
///
/// # Errors
///
/// A subject other than an integer, or a spec that does not parse for one.
pub(crate) fn generate_format_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // An `instans` takes the named presets `iso`/`date`/`time`; the value is
    // nanoseconds and the static type carries the precision.
    if let HirExpressionKind::Format { value, spec } = &expr.kind
        && value
            .ty
            .is_some_and(|ty| crate::instans::is_instans(codegen, ty))
    {
        let Ok(FormatSpec::Preset(preset)) = parse_format_spec(codegen.resolve_symbol(*spec))
        else {
            return Err(not_yet(
                "format",
                "¶ format operator on this operand type or spec",
            ));
        };
        let code = match preset {
            InstansPreset::Iso => 0,
            InstansPreset::Date => 1,
            InstansPreset::Time => 2,
        };
        return crate::instans::write_preset(codegen, value, code, writer);
    }
    let Some((subject, layout)) = layout_of(codegen, expr) else {
        return Err(not_yet(
            "format",
            "¶ format operator on this operand type or spec",
        ));
    };
    let default_align = if subject == FormatSubject::Text {
        FormatAlign::Left
    } else {
        FormatAlign::Right
    };
    let align = match layout.align.unwrap_or(default_align) {
        FormatAlign::Left => "<",
        FormatAlign::Right => ">",
        FormatAlign::Center => "^",
    };
    let kind = match layout.kind {
        Some(FormatKind::Decimal) => "d",
        Some(FormatKind::UpperHex) => "X",
        Some(FormatKind::Hex) => "x",
        Some(FormatKind::Binary) => "b",
        Some(FormatKind::Octal) => "o",
        Some(FormatKind::Scientific) => "e",
        None => "",
    };
    let precision = layout
        .precision
        .map_or(-1, |p| i64::try_from(p).unwrap_or(i64::MAX));
    let fill = python_string(&layout.fill.to_string());
    if subject == FormatSubject::Text {
        writer.write("_faber_fmt_text(");
        generate_expr(codegen, value, writer)?;
        writer.write(&format!(
            ", {fill}, \"{align}\", {}, {precision})",
            layout.width.unwrap_or(0)
        ));
        return Ok(());
    }
    if subject == FormatSubject::Decimal {
        writer.write("_faber_fmt_dec(");
        generate_expr(codegen, value, writer)?;
        writer.write(&format!(
            ", {fill}, \"{align}\", {}, {}, {}, {precision}, \"{kind}\")",
            py_bool(layout.plus),
            py_bool(layout.zero),
            layout.width.unwrap_or(0),
        ));
        return Ok(());
    }
    writer.write(if subject == FormatSubject::Float {
        "_faber_fmt_float("
    } else {
        "_faber_fmt_int("
    });
    generate_expr(codegen, value, writer)?;
    writer.write(&format!(
        ", {fill}, \"{align}\", {}, {}, {}, {precision}, \"{kind}\")",
        py_bool(layout.plus),
        py_bool(layout.zero),
        layout.width.unwrap_or(0),
    ));
    Ok(())
}

fn py_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}
