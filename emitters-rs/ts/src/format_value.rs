//! TypeScript emission for the `¶` format operator (D2.1, D2.5, D2.7).
//!
//! Each site calls one `format` runtime-package renderer (`format.int`,
//! `format.float`, `format.text`, `format.instans`), spelled from the canonical
//! helper table; the file imports the namespace only when it uses `¶`. The
//! renderers (`faber/runtime/typescript/format.ts`) reproduce the reference
//! renderer in `radix_types::format_spec`: integer precision pads, radix kinds
//! print sign plus magnitude, non-finite floats print `NaN`/`∞`/`-∞`,
//! scientific uses the `1.5e3` shape, the default float body is the Faber
//! `float` display, and widths count code points. The corpus golden pins them.

use crate::TsCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::runtime_api::{
    FORMAT_FLOAT, FORMAT_INSTANS, FORMAT_INT, FORMAT_PAD, FORMAT_TEXT, RuntimeItem,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::HirExpression;
use radix_lexer::Symbol;
use radix_types::format_spec::{
    FormatAlign, FormatKind, FormatSpec, FormatSubject, InstansPreset, LayoutSpec, format_subject,
    parse_format_spec,
};

fn format_error(message: &str) -> CodegenError {
    CodegenError {
        message: format!("¶ format: {message}"),
        args: Vec::new(),
    }
}

fn js_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn spec_literal(spec: &LayoutSpec, default_align: FormatAlign) -> String {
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
        None => "",
    };
    let precision = spec
        .precision
        .map_or(-1, |p| i64::try_from(p).unwrap_or(i64::MAX));
    format!(
        "{{ fill: {}, align: \"{align}\", plus: {}, zero: {}, width: {}, precision: {precision}, kind: \"{kind}\" }}",
        js_string(&spec.fill.to_string()),
        spec.plus,
        spec.zero,
        spec.width.unwrap_or(0),
    )
}

/// Emit `value ¶ "spec"` as one helper call.
///
/// # Errors
///
/// When the spec does not parse or the operand is not a `¶` subject;
/// typecheck rejects both first, so either is an internal inconsistency.
pub fn generate_format_expr(
    codegen: &TsCodegen<'_>,
    value: &HirExpression,
    spec: Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let parsed = parse_format_spec(codegen.interner.resolve(spec))
        .map_err(|_| format_error("spec did not parse"))?;
    let subject = value.ty.map_or(FormatSubject::Unsupported, |ty| {
        format_subject(codegen.types, ty)
    });
    if let (FormatSubject::Decimal, FormatSpec::Layout(layout)) = (subject, &parsed) {
        return write_decimal_format(codegen, value, layout, writer);
    }
    let (helper, layout, align): (&RuntimeItem, _, _) = match (subject, parsed) {
        (FormatSubject::Signed | FormatSubject::Unsigned, FormatSpec::Layout(layout)) => {
            (&FORMAT_INT, layout, FormatAlign::Right)
        }
        (FormatSubject::Float, FormatSpec::Layout(layout)) => {
            (&FORMAT_FLOAT, layout, FormatAlign::Right)
        }
        (FormatSubject::Text, FormatSpec::Layout(layout)) => {
            (&FORMAT_TEXT, layout, FormatAlign::Left)
        }
        (FormatSubject::Instant, FormatSpec::Preset(preset)) => {
            let preset = match preset {
                InstansPreset::Iso => "i",
                InstansPreset::Date => "d",
                InstansPreset::Time => "t",
            };
            writer.write(&format!("{}((", codegen.runtime_helper(&FORMAT_INSTANS)));
            generate_expr(codegen, value, writer)?;
            writer.write(&format!(").text(), \"{preset}\")"));
            return Ok(());
        }
        _ => return Err(format_error("operand type not admitted")),
    };
    writer.write(&format!("{}(", codegen.runtime_helper(helper)));
    generate_expr(codegen, value, writer)?;
    writer.write(", ");
    writer.write(&spec_literal(&layout, align));
    writer.write(")");
    Ok(())
}

/// `decimal ¶ "spec"`: the exact digits of the carrier, rounded half-even to
/// the spec's fraction digits (zero-padded when it has fewer), the shortest
/// form without a precision, laid out by `format.pad` like every other
/// renderer. The `e` kind renders the scientific form (`1.2345e3`) from the
/// exact bigint carrier, never through `Number`. Mirrors
/// `radix_types::format_spec::render_decimal`.
fn write_decimal_format(
    codegen: &TsCodegen<'_>,
    value: &HirExpression,
    layout: &LayoutSpec,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let pad = codegen.runtime_helper(&FORMAT_PAD);
    writer.write(&format!(
        "((__c: [bigint, number], __s: any): string => {{ \
         const __m = __c[0] < 0n ? -__c[0] : __c[0]; const __d = __c[1]; \
         let __body: string; \
         if (__s.kind === \"e\") {{ \
         if (__m === 0n) {{ __body = __s.precision > 0 ? \"0.\" + \"0\".repeat(__s.precision) + \"e0\" : \"0e0\"; }} \
         else {{ let __u = __m; let __digits = __u.toString(); let __scale = __d; \
         while (__scale > 0 && __digits.endsWith(\"0\")) {{ __digits = __digits.slice(0, -1); __u /= 10n; __scale -= 1; }} \
         let __exp = __digits.length - 1 - __scale; \
         if (__s.precision >= 0) {{ const __sig = __s.precision + 1; \
         if (__digits.length > __sig) {{ const __k = 10n ** BigInt(__digits.length - __sig); \
         let __q = __u / __k; const __r = __u % __k; \
         if (__r * 2n > __k || (__r * 2n === __k && __q % 2n === 1n)) {{ __q += 1n; }} \
         __digits = __q.toString(); \
         while (__digits.length > __sig && __digits.endsWith(\"0\")) {{ __digits = __digits.slice(0, -1); __exp += 1; }} }} \
         else if (__digits.length < __sig) {{ __digits = __digits.padEnd(__sig, \"0\"); }} \
         __body = __s.precision > 0 ? __digits.slice(0, 1) + \".\" + __digits.slice(1) + \"e\" + __exp : __digits.slice(0, 1) + \"e\" + __exp; }} \
         else {{ const __coef = __digits.replace(/0+$/, \"\"); \
         __body = __coef.length > 1 ? __coef.slice(0, 1) + \".\" + __coef.slice(1) + \"e\" + __exp : __coef + \"e\" + __exp; }} }} }} \
         else {{ let __q: bigint; let __p: number; \
         if (__s.precision < 0) {{ __p = __d; __q = __m; }} \
         else if (__s.precision >= __d) {{ __p = __s.precision; __q = __m * 10n ** BigInt(__s.precision - __d); }} \
         else {{ __p = __s.precision; const __k = 10n ** BigInt(__d - __s.precision); __q = __m / __k; const __r = __m % __k; \
         if (__r * 2n > __k || (__r * 2n === __k && __q % 2n === 1n)) {{ __q += 1n; }} }} \
         const __t = __q.toString().padStart(__p + 1, \"0\"); \
         const __w = __t.slice(0, __t.length - __p); let __f = __t.slice(__t.length - __p); \
         if (__s.precision < 0) {{ __f = __f.replace(/0+$/, \"\"); }} \
         __body = __f === \"\" ? __w : __w + \".\" + __f; }} \
         return {pad}(__c[0] < 0n ? \"-\" : __s.plus ? \"+\" : \"\", __body, __s, __s.zero); }})("
    ));
    crate::expr::write_decimal_operand(codegen, value, writer)?;
    writer.write(", ");
    writer.write(&spec_literal(layout, FormatAlign::Right));
    writer.write(")");
    Ok(())
}
