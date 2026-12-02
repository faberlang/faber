//! Shared parser, subject validator, and reference renderers for `¶` format specifications.
//!
//! Typechecking in `radix-semantic` classifies a type, parses the literal specification, then
//! validates the permitted parts. Runtime consumers such as `radix-mir-interpreter` reuse the
//! parser and renderers; target emitters own their output implementation. This module does
//! not itself establish cross-target equivalence or emit diagnostics.
//!
//! Layout text follows `[fill][align][sign][0][width][.precision][kind]`; `instans` instead
//! uses `iso`, `date`, or `time`. Parsing establishes grammar only. Rendering requires a
//! layout validated for its subject, and performs no second validation. Width/truncation
//! count Unicode scalars, not bytes, grapheme clusters, or display columns. Numeric precision
//! and rounding depend on the renderer, not merely the parsed layout.
//!
//! Inputs are specification text, table-local type handles for classification, or already
//! decoded values for rendering. Outputs are plain errors or owned strings. No I/O occurs;
//! widths and precisions can request large allocations, so callers needing resource limits
//! must impose them separately. Runtime timestamp decoding and ordinary float display live
//! outside this module.

use crate::numeric_width::NumericWidth;
use crate::types::{Primitive, Type, TypeId, TypeTable};
use handroll::{Magnus, Radix};

/// Alignment inside the minimum width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatAlign {
    /// `<`: body first, padding after it.
    Left,
    /// `>`: padding first, body after it.
    Right,
    /// `^`: split padding around the body, placing an odd extra scalar on the right.
    Center,
}

/// Presentation kind for numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatKind {
    /// `d` decimal.
    Decimal,
    /// `X` uppercase hexadecimal.
    UpperHex,
    /// `x` lowercase hexadecimal.
    Hex,
    /// `b` binary.
    Binary,
    /// `o` octal.
    Octal,
    /// `e` scientific (`1.5e3`, Rust `LowerExp` shape).
    Scientific,
}

impl FormatKind {
    /// Radix of the integer digit kinds; `None` for scientific.
    #[must_use]
    pub fn radix(self) -> Option<u32> {
        match self {
            Self::Decimal => Some(10),
            Self::Hex | Self::UpperHex => Some(16),
            Self::Binary => Some(2),
            Self::Octal => Some(8),
            Self::Scientific => None,
        }
    }
}

/// Named `instans` presets; arbitrary strftime-style patterns are not parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstansPreset {
    /// Full ISO 8601 / RFC 3339 UTC wire at the value's precision.
    Iso,
    /// `YYYY-MM-DD` (UTC).
    Date,
    /// `HH:MM:SS` (UTC).
    Time,
}

/// Parsed layout, with optional controls and defaults for omitted parts.
///
/// Default is space fill, implicit subject alignment, no forced sign or zero padding, and
/// no width, precision, or kind. Public fields may describe a layout that validation would
/// reject. Renderers assume [`validate_format_spec`] has succeeded for their subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutSpec {
    /// Padding scalar, defaulting to space. Parsing sets a nondefault fill only with
    /// explicit alignment; direct construction can bypass that grammar constraint.
    pub fill: char,
    /// Explicit alignment; `None` defaults to right for numbers and left for text.
    pub align: Option<FormatAlign>,
    /// `+`: always show the sign.
    pub plus: bool,
    /// `0`: zero-pad after the sign.
    pub zero: bool,
    /// Minimum width in Unicode scalars; `None` adds no minimum. Width never truncates
    /// a number or text; text truncation is controlled separately by precision.
    pub width: Option<usize>,
    /// `.N`: fractional digits for numbers, maximum scalar count for text. `None`
    /// selects the renderer's ordinary/shortest form; `Some(0)` is explicit zero precision.
    pub precision: Option<usize>,
    /// Optional numeric kind; `None` selects ordinary decimal/float presentation.
    pub kind: Option<FormatKind>,
}

impl Default for LayoutSpec {
    fn default() -> Self {
        Self {
            fill: ' ',
            align: None,
            plus: false,
            zero: false,
            width: None,
            precision: None,
            kind: None,
        }
    }
}

/// A grammatically parsed specification, not proof of compatibility with a subject.
///
/// Pair with [`validate_format_spec`] before selecting a renderer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatSpec {
    /// `[fill][align][sign][0][width][.precision][kind]`.
    Layout(LayoutSpec),
    /// `iso`, `date`, or `time` (instans only).
    Preset(InstansPreset),
}

/// Built-in subject category used to validate permitted format controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatSubject {
    /// Signed integers (`numerus`, `i8`…`i64`, `inf`, signed `modulus<W>`).
    Signed,
    /// Unsigned integers (`u8`…`u64`, unsigned `modulus<W>`).
    Unsigned,
    /// `fractus` of any width.
    Float,
    /// `textus`.
    Text,
    /// `instans` of any precision.
    Instant,
    /// `d64`: exact decimal digits, with half-even precision rounding.
    Decimal,
    /// Anything else; user types format through an ordinary function.
    Unsupported,
}

/// One named part of the spec pattern, for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatSpecPart {
    /// Padding character before an explicit alignment marker.
    Fill,
    /// Explicit left, right, or center alignment.
    Align,
    /// Forced plus-sign control.
    Sign,
    /// Sign-aware zero-padding control.
    Zero,
    /// Minimum rendered scalar count.
    Width,
    /// Fractional digits or text truncation count.
    Precision,
    /// Numeric radix or scientific presentation.
    Kind,
}

impl FormatSpecPart {
    /// Stable diagnostic spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fill => "fill",
            Self::Align => "align",
            Self::Sign => "sign",
            Self::Zero => "zero",
            Self::Width => "width",
            Self::Precision => "precision",
            Self::Kind => "kind",
        }
    }
}

/// Why a spec was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatSpecError {
    /// The text does not follow the spec pattern.
    Malformed,
    /// The part is legal in the pattern but not for this subject.
    PartNotAllowed(FormatSpecPart),
    /// `instans` accepts only the named presets.
    PresetRequired,
    /// A named preset on a non-`instans` subject.
    PresetNotAllowed,
}

/// Recognize only the three alignment scalars, so a preceding scalar can serve as fill.
fn align_of(c: char) -> Option<FormatAlign> {
    match c {
        '<' => Some(FormatAlign::Left),
        '>' => Some(FormatAlign::Right),
        '^' => Some(FormatAlign::Center),
        _ => None,
    }
}

/// Consume an ASCII decimal field; absent digits return `None`, while a value outside
/// `u32` is malformed. The parser uses this bound for both width and precision.
fn digits(chars: &[char], at: &mut usize) -> Result<Option<usize>, FormatSpecError> {
    let start = *at;
    while chars.get(*at).is_some_and(char::is_ascii_digit) {
        *at += 1;
    }
    if *at == start {
        return Ok(None);
    }
    let text: String = chars[start..*at].iter().collect();
    text.parse::<u32>()
        .map(|n| Some(n as usize))
        .map_err(|_| FormatSpecError::Malformed)
}

/// Parse specification text without checking which subject will be formatted.
///
/// Empty text yields the default layout. Preset names are exact and case-sensitive. Fill is
/// one Unicode scalar followed by alignment; width and precision are ASCII decimal values
/// limited to `u32::MAX`. There is no whitespace trimming or resource-budget check. Even
/// combinations rejected by [`validate_format_spec`] can parse successfully.
///
/// # Errors
/// Returns [`FormatSpecError::Malformed`] for trailing text, unknown kinds, missing precision
/// digits, or a width/precision field outside `u32`.
pub fn parse_format_spec(text: &str) -> Result<FormatSpec, FormatSpecError> {
    match text {
        "iso" => return Ok(FormatSpec::Preset(InstansPreset::Iso)),
        "date" => return Ok(FormatSpec::Preset(InstansPreset::Date)),
        "time" => return Ok(FormatSpec::Preset(InstansPreset::Time)),
        _ => {}
    }
    let chars: Vec<char> = text.chars().collect();
    let mut spec = LayoutSpec::default();
    let mut at = 0;
    // Prefer fill+alignment over a lone alignment so `<<` can mean '<' fill, left aligned.
    if let Some(align) = chars.get(1).copied().and_then(align_of) {
        spec.fill = chars[0];
        spec.align = Some(align);
        at = 2;
    } else if let Some(align) = chars.first().copied().and_then(align_of) {
        spec.align = Some(align);
        at = 1;
    }
    if chars.get(at) == Some(&'+') {
        spec.plus = true;
        at += 1;
    }
    if chars.get(at) == Some(&'0') {
        spec.zero = true;
        at += 1;
    }
    spec.width = digits(&chars, &mut at)?;
    if chars.get(at) == Some(&'.') {
        at += 1;
        spec.precision = Some(digits(&chars, &mut at)?.ok_or(FormatSpecError::Malformed)?);
    }
    spec.kind = match chars.get(at) {
        Some('d') => Some(FormatKind::Decimal),
        Some('X') => Some(FormatKind::UpperHex),
        Some('x') => Some(FormatKind::Hex),
        Some('b') => Some(FormatKind::Binary),
        Some('o') => Some(FormatKind::Octal),
        Some('e') => Some(FormatKind::Scientific),
        _ => None,
    };
    if spec.kind.is_some() {
        at += 1;
    }
    if at != chars.len() {
        return Err(FormatSpecError::Malformed);
    }
    Ok(FormatSpec::Layout(spec))
}

/// Check subject compatibility after parsing; does not render or normalize a layout.
///
/// Numbers admit sign and padding. Integers disallow precision with a radix kind; floats
/// and decimals disallow radix kinds entirely. Text disallows sign, zero padding, and kind.
/// Zero padding and explicit alignment are mutually exclusive for every subject. `instans`
/// requires a named preset and other subjects refuse presets. Callers should reject
/// `Unsupported` before this call; no spec is accepted for it.
///
/// # Errors
/// Returns the first incompatible part or preset category. Preset compatibility is checked
/// before layout parts, then zero/alignment conflict before subject-specific restrictions.
/// Directly constructed layouts are not re-parsed for grammar or bounded for allocation.
pub fn validate_format_spec(
    spec: &FormatSpec,
    subject: FormatSubject,
) -> Result<(), FormatSpecError> {
    let layout = match (spec, subject) {
        (FormatSpec::Preset(_), FormatSubject::Instant) => return Ok(()),
        (FormatSpec::Preset(_), _) => return Err(FormatSpecError::PresetNotAllowed),
        (FormatSpec::Layout(_), FormatSubject::Instant) => {
            return Err(FormatSpecError::PresetRequired);
        }
        (FormatSpec::Layout(layout), _) => layout,
    };
    let reject = |part| Err(FormatSpecError::PartNotAllowed(part));
    // `0` pads between the sign and the digits; an explicit fill/align would
    // say something different, so the two never combine.
    if layout.zero && layout.align.is_some() {
        return reject(FormatSpecPart::Zero);
    }
    match subject {
        FormatSubject::Signed | FormatSubject::Unsigned => {
            if layout.precision.is_some() && layout.kind.and_then(FormatKind::radix).is_some() {
                return reject(FormatSpecPart::Precision);
            }
            Ok(())
        }
        FormatSubject::Float => {
            if layout.kind.and_then(FormatKind::radix).is_some() {
                return reject(FormatSpecPart::Kind);
            }
            Ok(())
        }
        FormatSubject::Text => {
            if layout.plus {
                return reject(FormatSpecPart::Sign);
            }
            if layout.zero {
                return reject(FormatSpecPart::Zero);
            }
            if layout.kind.is_some() {
                return reject(FormatSpecPart::Kind);
            }
            Ok(())
        }
        FormatSubject::Decimal => {
            // Radix kinds have no meaning for decimal fraction digits; scientific
            // notation is admitted.
            if layout.kind.and_then(FormatKind::radix).is_some() {
                return reject(FormatSpecPart::Kind);
            }
            Ok(())
        }
        FormatSubject::Instant | FormatSubject::Unsupported => Err(FormatSpecError::PresetRequired),
    }
}

/// Classify a type as a built-in formatting subject without changing its type arena.
///
/// Aliases and references are transparent. Non-builtin carriers, errors, and inference holes
/// return `Unsupported`; numeric width distinguishes signed, unsigned, decimal, and float.
///
/// # Panics
/// Panics if `ty` or a traversed payload is outside `types`. Alias/reference chains must
/// terminate; this classification does not detect cycles.
#[must_use]
pub fn format_subject(types: &TypeTable, ty: TypeId) -> FormatSubject {
    let (_, payload) = types.peel_access_marker(ty);
    match types.get(payload) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => format_subject(types, *inner),
        Type::Primitive(Primitive::Int | Primitive::Signed) => FormatSubject::Signed,
        Type::Primitive(Primitive::Unsigned) => FormatSubject::Unsigned,
        Type::Primitive(Primitive::Decimal) => FormatSubject::Decimal,
        Type::SizedNumeric(Primitive::Int, width) | Type::ModularWord(width) => {
            numerus_subject(*width)
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            FormatSubject::Float
        }
        Type::Primitive(Primitive::String) => FormatSubject::Text,
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => FormatSubject::Instant,
        _ => FormatSubject::Unsupported,
    }
}

/// Map storage width to the layout family, keeping decimal and unbounded carriers distinct.
fn numerus_subject(width: NumericWidth) -> FormatSubject {
    if width.is_decimal() {
        FormatSubject::Decimal
    } else if width.is_unbounded() {
        // Unbounded integer storage changes digit rendering, not the admitted layout parts.
        // Keep its subject signed; render_magnus supplies the arbitrary-precision path.
        FormatSubject::Signed
    } else if width.is_unsigned_int() {
        FormatSubject::Unsigned
    } else {
        FormatSubject::Signed
    }
}

/// Apply sign, zero-pad, fill and alignment to a rendered body.
///
/// `zero_ok` is false for text and non-finite floats: padding must use fill rather than
/// introduce digits that would change or misrepresent the displayed body.
fn finish(
    sign: &str,
    body: &str,
    spec: &LayoutSpec,
    default_align: FormatAlign,
    zero_ok: bool,
) -> String {
    let len = sign.chars().count() + body.chars().count();
    let width = spec.width.unwrap_or(0);
    if len >= width {
        return format!("{sign}{body}");
    }
    let pad = width - len;
    if spec.zero && zero_ok {
        return format!("{sign}{}{body}", "0".repeat(pad));
    }
    let fill = |n: usize| spec.fill.to_string().repeat(n);
    match spec.align.unwrap_or(default_align) {
        FormatAlign::Left => format!("{sign}{body}{}", fill(pad)),
        FormatAlign::Right => format!("{}{sign}{body}", fill(pad)),
        FormatAlign::Center => format!("{}{sign}{body}{}", fill(pad / 2), fill(pad - pad / 2)),
    }
}

/// Keep sign separate from magnitude so zero padding goes after it, unlike ordinary fill.
fn sign_of(negative: bool, plus: bool) -> &'static str {
    if negative {
        "-"
    } else if plus {
        "+"
    } else {
        ""
    }
}

/// Render a fixed-width integer using a layout validated for signed/unsigned integers.
///
/// All `i64`/`u64` runtime values fit this `i128` input. Radix kinds print sign and magnitude,
/// never two's complement (`-42` with `x` becomes `-2a`). Precision appends fractional zeros;
/// scientific notation converts the magnitude to `f64` and can lose large-integer digits.
/// Width is a minimum, with right alignment by default. No validation is performed here.
#[must_use]
pub fn render_integer(value: i128, spec: &LayoutSpec) -> String {
    let magnitude = value.unsigned_abs();
    let body = match spec.kind {
        Some(FormatKind::Decimal) => magnitude.to_string(),
        Some(FormatKind::UpperHex) => format!("{magnitude:X}"),
        Some(FormatKind::Hex) => format!("{magnitude:x}"),
        Some(FormatKind::Binary) => format!("{magnitude:b}"),
        Some(FormatKind::Octal) => format!("{magnitude:o}"),
        Some(FormatKind::Scientific) => {
            #[allow(clippy::cast_precision_loss)]
            let float = magnitude as f64;
            scientific(float, spec.precision)
        }
        None => match spec.precision {
            Some(p) if p > 0 => format!("{magnitude}.{}", "0".repeat(p)),
            _ => magnitude.to_string(),
        },
    };
    finish(
        sign_of(value < 0, spec.plus),
        &body,
        spec,
        FormatAlign::Right,
        true,
    )
}

/// Render an unbounded integer with a layout validated for signed integers.
///
/// Ordinary and radix output use exact magnitude digits, with the same sign and padding
/// rules as [`render_integer`]. Scientific output uses `f64` formatting while conversion is
/// finite. Beyond that range it builds a coefficient from exact decimal digits, truncating
/// to an explicit precision and padding zeros rather than rounding discarded digits.
/// No validation or bit-length budget is applied here.
#[must_use]
pub fn render_magnus(value: &Magnus, spec: &LayoutSpec) -> String {
    let magnitude = value.abs();
    let body = match spec.kind {
        Some(FormatKind::Decimal) => magnitude.to_string_radix(Radix::Dec),
        Some(FormatKind::UpperHex) => magnitude.to_string_radix(Radix::Hex).to_ascii_uppercase(),
        Some(FormatKind::Hex) => magnitude.to_string_radix(Radix::Hex),
        Some(FormatKind::Binary) => magnitude.to_string_radix(Radix::Bin),
        Some(FormatKind::Octal) => magnitude.to_string_radix(Radix::Oct),
        Some(FormatKind::Scientific) => scientific_digits(&magnitude, spec.precision),
        None => {
            let digits = magnitude.to_string_radix(Radix::Dec);
            match spec.precision {
                Some(p) if p > 0 => format!("{digits}.{}", "0".repeat(p)),
                _ => digits,
            }
        }
    };
    finish(
        sign_of(value.is_negative(), spec.plus),
        &body,
        spec,
        FormatAlign::Right,
        true,
    )
}

/// Scientific integer output: preserve the ordinary float formatter while it is finite,
/// then fall back to decimal-string construction when the magnitude exceeds `f64` range.
fn scientific_digits(magnitude: &Magnus, precision: Option<usize>) -> String {
    let float = magnitude.to_f64();
    if float.is_finite() {
        return scientific(float, precision);
    }
    let digits = magnitude.to_string_radix(Radix::Dec);
    let exponent = digits.len() - 1;
    let coefficient = if let Some(p) = precision {
        // Truncate to `p` fractional digits (the value is far past f64, so
        // the digit string is the exact source of truth).
        let take = (p + 1).min(digits.len());
        let mut shown = digits[..take].to_owned();
        shown.push_str(&"0".repeat(p + 1 - take));
        if p > 0 {
            shown.insert(1, '.');
        }
        shown
    } else {
        let trimmed = digits.trim_end_matches('0');
        let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
        if trimmed.len() > 1 {
            format!("{}.{}", &trimmed[..1], &trimmed[1..])
        } else {
            trimmed.to_owned()
        }
    };
    format!("{coefficient}e{exponent}")
}

/// Use Rust's lower-exponent formatter for finite numeric scientific presentation.
fn scientific(magnitude: f64, precision: Option<usize>) -> String {
    match precision {
        Some(p) => format!("{magnitude:.p$e}"),
        None => format!("{magnitude:e}"),
    }
}

/// Render a float with a layout validated for the float subject.
///
/// `display` is called exactly once only for a finite value with neither kind nor precision;
/// it receives the non-negative magnitude, including positive zero, and should supply the
/// consumer's ordinary float body without a sign. Precision/scientific paths use Rust float
/// formatting instead. The original sign, including negative zero, is restored separately.
/// NaN prints `NaN` without a sign; infinities print `∞` with the applicable sign. Non-finite
/// values ignore kind/precision and use fill rather than zero padding. No validation occurs
/// here; panics/effects from the supplied callback propagate to the caller.
#[must_use]
pub fn render_float(value: f64, spec: &LayoutSpec, display: impl FnOnce(f64) -> String) -> String {
    if value.is_nan() {
        return finish("", "NaN", spec, FormatAlign::Right, false);
    }
    let negative = value.is_sign_negative();
    let sign = sign_of(negative, spec.plus);
    let magnitude = value.abs();
    if magnitude.is_infinite() {
        return finish(sign, "∞", spec, FormatAlign::Right, false);
    }
    let body = match (spec.kind, spec.precision) {
        (Some(FormatKind::Scientific), precision) => scientific(magnitude, precision),
        (_, Some(p)) => format!("{magnitude:.p$}"),
        (_, None) => display(magnitude),
    };
    finish(sign, &body, spec, FormatAlign::Right, true)
}

/// Render the exact decimal `carrier * 10^-scale` using a decimal-validated layout.
///
/// A spec prints exactly what it says: `.N` rounds the exact digits half-even
/// to `N` fraction digits and pads with zeros when the value has fewer
/// (`12.5 ¶ ".2"` = `12.50`); with no precision the shortest form prints
/// (trailing fraction zeros dropped, `12.50` is `12.5`, `3.00` is `3`). Sign,
/// zero, fill, align and width behave as for floats. The original carrier sign is retained,
/// so a negative value rounded to zero still has a minus sign (`-0` at zero precision,
/// `-0.0` at precision one). Scientific output uses exact digits and half-even rounding,
/// without float conversion. The caller must validate kind compatibility beforehand and
/// bound scale/precision/width if allocations must be limited; this function does not.
#[must_use]
pub fn render_decimal(carrier: i128, scale: u32, spec: &LayoutSpec) -> String {
    let magnitude = carrier.unsigned_abs();
    let body = if spec.kind == Some(FormatKind::Scientific) {
        scientific_decimal(magnitude, scale, spec.precision)
    } else {
        let digits = scale as usize;
        let (whole, fraction) = match spec.precision {
            None => {
                let (whole, fraction) = split_fraction(magnitude, digits);
                (whole, fraction.trim_end_matches('0').to_owned())
            }
            Some(p) if p >= digits => {
                let (whole, mut fraction) = split_fraction(magnitude, digits);
                fraction.push_str(&"0".repeat(p - digits));
                (whole, fraction)
            }
            Some(p) => {
                let rounded = round_half_even_pow10(magnitude, digits - p);
                split_fraction(rounded, p)
            }
        };
        if fraction.is_empty() {
            whole
        } else {
            format!("{whole}.{fraction}")
        }
    };
    finish(
        sign_of(carrier < 0, spec.plus),
        &body,
        spec,
        FormatAlign::Right,
        true,
    )
}

/// The integer digits and the `digits` fraction digits of `magnitude × 10^-digits`.
fn split_fraction(magnitude: u128, digits: usize) -> (String, String) {
    let text = format!("{magnitude:0>width$}", width = digits + 1);
    let (whole, fraction) = text.split_at(text.len() - digits);
    (whole.to_owned(), fraction.to_owned())
}

/// `magnitude / 10^shift` rounded to the nearest integer, ties to even.
fn round_half_even_pow10(magnitude: u128, shift: usize) -> u128 {
    let Some(divisor) = u32::try_from(shift)
        .ok()
        .and_then(|shift| 10_u128.checked_pow(shift))
    else {
        // 10^shift exceeds every `u128`, so the quotient is zero and the
        // remainder is below half of the divisor.
        return 0;
    };
    let quotient = magnitude / divisor;
    let remainder = magnitude % divisor;
    let half = divisor / 2;
    if remainder > half || (remainder == half && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    }
}

/// Render a scaled decimal in scientific notation without converting to float.
fn scientific_decimal(magnitude: u128, mut scale: u32, precision: Option<usize>) -> String {
    if magnitude == 0 {
        return match precision {
            Some(p) if p > 0 => format!("0.{}e0", "0".repeat(p)),
            _ => "0e0".to_owned(),
        };
    }

    let mut normalized_magnitude = magnitude;
    let mut digits = magnitude.to_string();
    while scale > 0 && digits.ends_with('0') {
        digits.pop();
        normalized_magnitude /= 10;
        scale -= 1;
    }
    let mut exponent = i64::from(normalized_magnitude.ilog10()) - i64::from(scale);

    if let Some(p) = precision {
        let significant_digits = p + 1;
        if digits.len() > significant_digits {
            let dropped = digits.len() - significant_digits;
            normalized_magnitude = round_half_even_pow10(normalized_magnitude, dropped);
            digits = normalized_magnitude.to_string();
            // Rounding can carry into a new leading digit (9.99 -> 10.0). Move
            // that carry into the exponent once, then trim the coefficient to its
            // requested precision.
            if digits.len() > significant_digits {
                exponent += 1;
                while digits.len() > significant_digits && digits.ends_with('0') {
                    digits.pop();
                }
            }
        } else if digits.len() < significant_digits {
            digits.push_str(&"0".repeat(significant_digits - digits.len()));
        }

        let mut body = digits[..1].to_owned();
        if p > 0 {
            body.push('.');
            body.push_str(&digits[1..]);
        }
        format!("{body}e{exponent}")
    } else {
        let coefficient = digits.trim_end_matches('0');
        if coefficient.len() > 1 {
            format!("{}.{}e{exponent}", &coefficient[..1], &coefficient[1..])
        } else {
            format!("{coefficient}e{exponent}")
        }
    }
}

/// Render text with a layout validated for text: truncate first, then pad to minimum width.
///
/// Precision is a maximum Unicode scalar count, not a byte or grapheme count; `None` keeps
/// all text. Width counts the resulting scalars. Default alignment is left; a center layout
/// places odd excess padding on the right. Numeric controls must have been rejected before
/// this call and are not revalidated here.
#[must_use]
pub fn render_text(value: &str, spec: &LayoutSpec) -> String {
    let body: String = match spec.precision {
        Some(n) => value.chars().take(n).collect(),
        None => value.to_owned(),
    };
    finish("", &body, spec, FormatAlign::Left, false)
}

/// Derive a preset's text from the value's full ISO wire
/// (`[±]YYYY…-MM-DDTHH:MM:SS[.fff]Z`).
///
/// `date` is everything before the first `T`; `time` is up to eight Unicode scalars after
/// it, omitting subseconds. `iso` returns the input unchanged. This is slicing, not timestamp
/// validation: with no `T`, date is the whole input and time is empty. The caller must supply
/// a canonical UTC wire if UTC/preset correctness is required.
#[must_use]
pub fn render_instans_preset(iso: &str, preset: InstansPreset) -> String {
    let (date, time) = iso.split_once('T').unwrap_or((iso, ""));
    match preset {
        InstansPreset::Iso => iso.to_owned(),
        InstansPreset::Date => date.to_owned(),
        InstansPreset::Time => time.chars().take(8).collect(),
    }
}

#[cfg(test)]
#[path = "format_spec_rt_parity_test.rs"]
mod format_spec_rt_parity_test;
#[cfg(test)]
#[path = "format_spec_test.rs"]
mod format_spec_test;
