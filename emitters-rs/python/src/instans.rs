//! `instans` (absolute point-in-time) as Python nanoseconds since the Unix
//! epoch.
//!
//! The runner stores `(nanos, praecisio)` and truncates at construction, at
//! every comparison (coarser operand) and at emit. This backend stores the
//! bare nanosecond count and reads the declared precision off the static type
//! at each use site, so the two are equivalent: parse, re-tag, compare and
//! emit all truncate to the static precision exactly where the runner's value
//! truncates to its carried one.
//!
//! Precision ranks are `0` seconds, `1` milliseconds, `2` microseconds, `3`
//! nanoseconds. The parse/emit helpers are a faithful port of
//! `radix-runtime-contract/src/instans.rs` (RFC3339 with `Z` or a `±HH:MM` /
//! `±HHMM` / `±HH` offset).

use crate::PythonCodegen;
use crate::error::not_yet;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirModule};
use radix_types::{InstansPrecision, Primitive, Type, TypeId};

/// Whether a peeled type is an `instans` at any precision.
pub(crate) fn is_instans(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        crate::arith::peel_type(codegen, ty),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
    )
}

/// The precision rank of an `instans` type (`0` seconds, `3` nanoseconds).
pub(crate) fn precision(codegen: &PythonCodegen<'_>, ty: TypeId) -> u8 {
    match crate::arith::peel_type(codegen, ty) {
        Type::SizedInstant(InstansPrecision::Millis) => 1,
        Type::SizedInstant(InstansPrecision::Micros) => 2,
        Type::SizedInstant(InstansPrecision::Nanos) => 3,
        _ => 0,
    }
}

/// The precision rank of an expression's `instans` type.
pub(crate) fn precision_of_expr(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> u8 {
    expr.ty.map_or(0, |ty| precision(codegen, ty))
}

/// Whether an expression anywhere in the unit is typed `instans`; the helpers
/// are small and emitted once when one is.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if expr.ty.is_some_and(|ty| is_instans(self.codegen, ty)) {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// Emit an authored `↦` row this module owns, or `Ok(false)` when not one.
pub(crate) fn generate_conversio(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return Ok(false);
    };
    if !params.is_empty() {
        return Ok(false);
    }
    let source_is_instans = source.ty.is_some_and(|ty| is_instans(codegen, ty));
    if is_instans(codegen, *target) {
        let rank = precision(codegen, *target);
        if source_is_instans {
            writer.write("_faber_instans_truncate(");
            crate::convert::write_source(codegen, source, writer)?;
            writer.write(&format!(", {rank})"));
            return Ok(true);
        }
        if crate::convert::is_text_source(codegen, source) {
            writer.write("_faber_instans_parse(");
            crate::convert::write_source(codegen, source, writer)?;
            writer.write(&format!(", {rank}, "));
            crate::convert::write_recovery(codegen, recovery.as_deref(), writer)?;
            writer.write(")");
            return Ok(true);
        }
        if crate::convert::is_valor_source(codegen, source) {
            writer.write("_faber_instans_from_valor(");
            crate::convert::write_source(codegen, source, writer)?;
            writer.write(&format!(", {rank}, "));
            crate::convert::write_recovery(codegen, recovery.as_deref(), writer)?;
            writer.write(")");
            return Ok(true);
        }
        if crate::convert::is_int_source(codegen, source) {
            writer.write("_faber_instans_epoch(");
            crate::convert::write_source(codegen, source, writer)?;
            writer.write(&format!(", {rank})"));
            return Ok(true);
        }
        return Ok(false);
    }
    if source_is_instans
        && matches!(
            crate::arith::peel_type(codegen, *target),
            Type::Primitive(Primitive::String)
        )
    {
        let rank = precision_of_expr(codegen, source);
        writer.write("_faber_instans_format(");
        crate::convert::write_source(codegen, source, writer)?;
        writer.write(&format!(", {rank})"));
        return Ok(true);
    }
    Ok(false)
}

/// Emit an `instans` comparison at the coarser operand precision, or
/// `Ok(false)` when the operands are not both instants.
pub(crate) fn write_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let left = lhs.ty.is_some_and(|ty| is_instans(codegen, ty));
    let right = rhs.ty.is_some_and(|ty| is_instans(codegen, ty));
    if !left || !right {
        return Ok(false);
    }
    let token = match op {
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        HirBinOp::GtEq => ">=",
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!=",
        _ => {
            return Err(not_yet("binop", format!("instans operator {op:?}")));
        }
    };
    let rank = precision_of_expr(codegen, lhs).min(precision_of_expr(codegen, rhs));
    writer.write("(");
    writer.write("_faber_instans_truncate(");
    crate::expr::generate_expr(codegen, lhs, writer)?;
    writer.write(&format!(", {rank}) {token} _faber_instans_truncate("));
    crate::expr::generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(", {rank}))"));
    Ok(true)
}

/// Emit the `¶` preset renderer used by `format_value`.
pub(crate) fn write_preset(
    codegen: &PythonCodegen<'_>,
    value: &HirExpression,
    preset: u8,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let rank = precision_of_expr(codegen, value);
    writer.write("_faber_instans_preset(");
    crate::expr::generate_expr(codegen, value, writer)?;
    writer.write(&format!(", {rank}, {preset})"));
    Ok(())
}

const HELPERS: &str = r#"_FABER_NS_SECOND = 1000000000
_FABER_NS_DAY = 86400 * _FABER_NS_SECOND

def _faber_instans_modulus(precision):
    return (1000000000, 1000000, 1000, 1)[precision]

def _faber_instans_truncate(nanos, precision):
    modulus = _faber_instans_modulus(precision)
    return (nanos // modulus) * modulus

def _faber_instans_days_in_month(year, month):
    days = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[month - 1]
    if month == 2 and (year % 4 == 0 and year % 100 != 0 or year % 400 == 0):
        days += 1
    return days

def _faber_instans_days_from_civil(year, month, day):
    y = year - (1 if month <= 2 else 0)
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (month - 3 if month > 2 else month + 9) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468

def _faber_instans_offset_minutes(zone):
    if zone in ("Z", "z", "+00:00", "-00:00"):
        return 0
    if not zone or zone[0] not in ("+", "-"):
        return None
    sign = 1 if zone[0] == "+" else -1
    rest = zone[1:]
    try:
        if ":" in rest:
            hours, mins = rest.split(":", 1)
            hours, mins = int(hours), int(mins)
        elif len(rest) == 4:
            hours, mins = int(rest[0:2]), int(rest[2:4])
        elif len(rest) == 2:
            hours, mins = int(rest), 0
        else:
            return None
    except ValueError:
        return None
    if hours > 23 or mins > 59:
        return None
    return sign * (hours * 60 + mins)

def _faber_instans_parse_nanos(text):
    t = text.find("T")
    if t < 0:
        t = text.find("t")
    if t < 0:
        return None
    date, rest = text[:t], text[t + 1:]
    if len(date) != 10 or date[4] != "-" or date[7] != "-":
        return None
    try:
        year, month, day = int(date[0:4]), int(date[5:7]), int(date[8:10])
    except ValueError:
        return None
    if len(rest) < 8 or rest[2] != ":" or rest[5] != ":":
        return None
    try:
        hour, minute, second = int(rest[0:2]), int(rest[3:5]), int(rest[6:8])
    except ValueError:
        return None
    cursor = 8
    fraction = 0
    if cursor < len(rest) and rest[cursor] == ".":
        cursor += 1
        start = cursor
        while cursor < len(rest) and rest[cursor].isdigit():
            cursor += 1
        if start == cursor:
            return None
        fraction = int((rest[start:cursor] + "0" * 9)[:9])
    offset = _faber_instans_offset_minutes(rest[cursor:])
    if offset is None:
        return None
    if not 1 <= month <= 12 or not 1 <= day <= _faber_instans_days_in_month(year, month):
        return None
    if hour > 23 or minute > 59 or second > 59:
        return None
    day_nanos = _faber_instans_days_from_civil(year, month, day) * _FABER_NS_DAY
    time_nanos = (hour * 3600 + minute * 60 + second) * _FABER_NS_SECOND + fraction
    return day_nanos + time_nanos - offset * 60 * _FABER_NS_SECOND

def _faber_instans_civil_from_days(z):
    z = z + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    year = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    day = doy - (153 * mp + 2) // 5 + 1
    month = mp + 3 if mp < 10 else mp - 9
    if month <= 2:
        year += 1
    return year, month, day

def _faber_instans_format(nanos, precision):
    nanos = _faber_instans_truncate(nanos, precision)
    day_index = nanos // _FABER_NS_DAY
    nanos_of_day = nanos % _FABER_NS_DAY
    year, month, day = _faber_instans_civil_from_days(day_index)
    secs_of_day = nanos_of_day // _FABER_NS_SECOND
    remainder = nanos_of_day % _FABER_NS_SECOND
    hour = secs_of_day // 3600
    minute = secs_of_day % 3600 // 60
    second = secs_of_day % 60
    text = "%04d-%02d-%02dT%02d:%02d:%02d" % (year, month, day, hour, minute, second)
    digits = (0, 3, 6, 9)[precision]
    if digits > 0:
        text += "." + str(remainder // 10 ** (9 - digits)).zfill(digits)
    return text + "Z"

def _faber_instans_parse(text, precision, recover):
    nanos = _faber_instans_parse_nanos(text) if isinstance(text, str) else None
    if nanos is None:
        if recover is not None:
            return recover()
        raise FaberError("text to instant conversion failed")
    return _faber_instans_truncate(nanos, precision)

def _faber_instans_from_valor(value, precision, recover):
    if isinstance(value, str):
        try:
            return _faber_instans_parse(value, precision, None)
        except FaberError:
            pass
    if recover is not None:
        return recover()
    raise FaberError("value to instant conversion failed")

def _faber_instans_epoch(value, precision):
    factor = (1000000000, 1000000, 1000, 1)[precision]
    return _faber_instans_truncate(value * factor, precision)

def _faber_instans_preset(nanos, precision, preset):
    iso = _faber_instans_format(nanos, precision)
    if preset == 0:
        return iso
    date, _, time = iso.partition("T")
    if preset == 1:
        return date
    return time[:8]
"#;

/// Emit the `instans` runtime pieces a unit uses.
pub(crate) fn write_helpers(writer: &mut CodeWriter) {
    for line in HELPERS.lines() {
        writer.writeln(line);
    }
    writer.newline();
}
