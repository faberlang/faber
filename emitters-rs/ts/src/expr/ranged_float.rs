//! TypeScript lowering for ranged float policy cells (`saturating<W, lo …/‥ hi>`
//! and `trapping<W, lo …/‥ hi>`), matching host CLIF store and conversion semantics.

use crate::expr::{
    exact, generate_expr, normalize_receiver_type, write_conversion_routes, write_conversion_source,
};
use crate::module::TsCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirConversionTarget, HirExpression};
use radix_lexer::Symbol;
use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeId};

/// Decoded ranged float cell descriptor from `TypeTable::ranged_float_parts`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RangedFloatCell {
    pub policy: FloatPolicy,
    pub width: NumericWidth,
    pub lo_bits: u64,
    pub hi_bits: u64,
    pub hi_inclusive: bool,
}

impl RangedFloatCell {
    /// Canonical Faber spelling (`saturating<f64, 0.0 … 1.0>`, `trapping<f32, 0.0 ‥ ∞>`, etc.).
    pub(crate) fn display(self) -> String {
        radix_types::ranged_float_display(
            self.policy,
            self.width,
            self.lo_bits,
            self.hi_bits,
            self.hi_inclusive,
        )
    }

    /// Upper clamp endpoint at `self.width`, matching CLIF's `ranged_float_clamp_upper`:
    /// `hi` for inclusive `…`, and the largest representable float strictly below `hi`
    /// at `self.width` for half-open `‥`.
    pub(crate) fn clamp_upper(self) -> f64 {
        let hi = f64::from_bits(self.hi_bits);
        if self.hi_inclusive {
            return hi;
        }
        if let Some(format) = self.width.float_format() {
            return format.next_below(hi).unwrap_or(format.min_finite());
        }
        hi.next_down()
    }
}

/// Inspect `ty` (peeling aliases) for a ranged float policy cell.
pub(crate) fn cell(codegen: &TsCodegen<'_>, ty: TypeId) -> Option<RangedFloatCell> {
    let (policy, width, lo_bits, hi_bits, hi_inclusive) = codegen.types.ranged_float_parts(ty)?;
    Some(RangedFloatCell {
        policy,
        width,
        lo_bits,
        hi_bits,
        hi_inclusive,
    })
}

/// Bit-exact JavaScript number literal for an IEEE 754 `f64` bound value.
pub(crate) fn js_float_literal(value: f64) -> String {
    if value.is_infinite() {
        if value.is_sign_negative() {
            "-Infinity".to_owned()
        } else {
            "Infinity".to_owned()
        }
    } else if value == 0.0 {
        if value.is_sign_negative() {
            "-0".to_owned()
        } else {
            "0".to_owned()
        }
    } else {
        format!("{value:?}")
    }
}

/// Correct ECMAScript's ties-away decimal rounding to Dragon4's ties-to-even.
/// `e` is a shortest round-tripping exponential candidate for finite `v`.
/// Compare the exact binary value to the decimal midpoint with BigInts: parsing
/// either midpoint as a JS number would lose the tie. The adjacent lower
/// candidate must also round-trip, including at powers-of-ten boundaries.
pub(crate) const EVEN_SHORTEST: &str = r#"const bits = new DataView(new ArrayBuffer(8)); bits.setFloat64(0, Math.abs(v)); const raw = bits.getBigUint64(0); const be = Number((raw >> 52n) & 2047n); const mant = (raw & ((1n << 52n) - 1n)) | (be === 0 ? 0n : 1n << 52n); const shift = (be === 0 ? -1022 : be - 1023) - 52; const parts = /^(-?)(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(e) as RegExpExecArray; const ds = parts[2] + (parts[3] ?? ""); const d = BigInt(ds); const carry = d === 10n ** BigInt(ds.length - 1); const upper = carry ? d * 10n : d; const scale = Number(parts[4]) - ds.length + 1 - (carry ? 1 : 0); if ((upper & 1n) !== 0n || carry) { let left = mant * 2n; let right = upper * 2n - 1n; if (shift >= 0) left <<= BigInt(shift); else right <<= BigInt(-shift); if (scale >= 0) right *= 10n ** BigInt(scale); else left *= 10n ** BigInt(-scale); if (left === right) { const lower = (upper - 1n).toString(); const exponent = Number(parts[4]) - (carry ? 1 : 0); const candidate = parts[1] + lower[0] + (lower.length > 1 ? "." + lower.slice(1) : "") + "e" + (exponent >= 0 ? "+" : "") + exponent; if ((narrow ? Math.fround(Number(candidate)) : Number(candidate)) === v) e = candidate; } }"#;

/// JS statement that probes the adjacent higher candidate at the current
/// `toExponential(p)` precision when rounding toward zero missed an asymmetric
/// power-of-2 lower boundary (`2^-96`, `2^87`, `2^90`, `2^-1017`, ...).
pub(crate) fn step_up_shortest(val: &str, exp_var: &str, round_up: &str) -> String {
    format!(
        r#"if (Math.abs(Number({exp_var})) < Math.abs({val})) {{ const __um = /^(-?)(\d)(?:\.(\d+))?e([+-]\d+)$/.exec({exp_var}) as RegExpExecArray; const __uds = __um[2] + (__um[3] ?? ""); const __un = (BigInt(__uds) + 1n).toString(); const __uc = __un.length > __uds.length; const __ud = __uc ? __un.slice(0, -1) : __un; const __ue = Number(__um[4]) + (__uc ? 1 : 0); const __up = __um[1] + __ud[0] + (__ud.length > 1 ? "." + __ud.slice(1) : "") + "e" + (__ue >= 0 ? "+" : "") + __ue; if ({round_up} === {val}) {{ {exp_var} = __up; break; }} }}"#
    )
}

/// JS expression formatting `__r` on a ranged-float failure.
///
/// Recoverable (`⇥`) messages use Go `'g'` shortest digits at the cell width:
/// scientific form when the exponent is `< -4` or `>= 6`, with a signed
/// two-digit exponent (`1e+06`, `1e-05`), and `-0` / `0` for zeros.
/// Fatal traps use ordinary display: the same shortest digits written
/// positionally (never JavaScript `String`, whose exponent thresholds differ),
/// with `.0` on a zero fraction and `-0.0` / `0.0` for zeros.
/// Non-finite values are `NaN`, `inf`, and `-inf` on both paths. `f32` digits
/// round-trip through `Math.fround`.
fn float_failure_digits(width: NumericWidth, recoverable_g: bool) -> String {
    let narrow = if width == NumericWidth::F32 {
        "true"
    } else {
        "false"
    };
    let g = if recoverable_g { "true" } else { "false" };
    let step_up = step_up_shortest(
        "__v",
        "__e",
        "(__narrow ? Math.fround(Number(__up)) : Number(__up))",
    );
    let even = EVEN_SHORTEST;
    format!(
        r#"(() => {{ const __narrow = {narrow}; const __g = {g}; const __v = __narrow ? Math.fround(__r) : __r; if (!Number.isFinite(__v)) return Number.isNaN(__v) ? "NaN" : __v > 0 ? "inf" : "-inf"; if (Object.is(__v, -0)) return __g ? "-0" : "-0.0"; if (__v === 0) return __g ? "0" : "0.0"; if (!__g && !__narrow && Number.isInteger(__v)) return BigInt(__v).toString() + ".0"; const __max = __narrow ? 8 : 16; let __e = __v.toExponential(0); for (let __p = 0; __p <= __max; __p++) {{ __e = __v.toExponential(__p); const __n = __narrow ? Math.fround(Number(__e)) : Number(__e); if (__n === __v) break; {step_up} }} {{ const v = __v; const narrow = __narrow; let e = __e; {even} __e = e; }} const __m = /^(-?)(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(__e) as RegExpExecArray; const __sign = __m[1]; const __digits = __m[2] + (__m[3] ?? ""); const __exp = Number(__m[4]); if (__g && (__exp < -4 || __exp >= 6)) {{ const __frac = __digits.length > 1 ? "." + __digits.slice(1) : ""; const __ae = Math.abs(__exp); return __sign + __digits[0] + __frac + "e" + (__exp < 0 ? "-" : "+") + (__ae < 10 ? "0" : "") + __ae; }} if (__exp < 0) return __sign + "0." + "0".repeat(-__exp - 1) + __digits; const __pad = __exp + 1 - __digits.length; if (__pad >= 0) return __sign + __digits + "0".repeat(__pad) + (__g ? "" : ".0"); return __sign + __digits.slice(0, __exp + 1) + "." + __digits.slice(__exp + 1); }})()"#
    )
}

/// JS predicate that is `true` when `__r` is NaN or outside `[lo, hi]` / `[lo, hi)`.
///
/// IEEE comparisons treat `-0.0 == 0.0`, so `-0.0` is inside `0.0…1.0` and outside `-1.0‥0.0`.
/// Any NaN makes both ordered comparisons `false`, so negating their conjunction catches NaN too.
fn out_of_range_expr(cell: RangedFloatCell) -> String {
    let lo = js_float_literal(f64::from_bits(cell.lo_bits));
    let hi = js_float_literal(f64::from_bits(cell.hi_bits));
    let cmp = if cell.hi_inclusive { "<=" } else { "<" };
    format!("!(__r >= {lo} && __r {cmp} {hi})")
}

/// JS expression clamping a non-NaN `__r` into `[lo, upper]` while preserving `-0.0` in range.
///
/// Uses explicit `<` / `>` comparisons rather than `Math.max` / `Math.min` because
/// `Math.max(0, -0)` normalizes `-0.0` to `+0.0` in ECMAScript.
fn clamp_expr(cell: RangedFloatCell) -> String {
    let lo = js_float_literal(f64::from_bits(cell.lo_bits));
    let upper = js_float_literal(cell.clamp_upper());
    format!("(__r < {lo} ? {lo} : __r > {upper} ? {upper} : __r)")
}

/// Emit an inline IIFE enforcing a ranged float store policy (`saturating` clamp + NaN trap,
/// or `trapping` range/NaN trap) with exit-70 trap semantics.
pub(crate) fn write_store_wrapper(
    codegen: &TsCodegen<'_>,
    cell: RangedFloatCell,
    position_suffix: &str,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let rounded = exact::saturating_float_rounded(codegen, cell.width);
    let display = cell.display();
    match cell.policy {
        FloatPolicy::Saturating => {
            let message =
                exact::js_string(&format!("NaN does not fit in `{display}`{position_suffix}"));
            let clamp = clamp_expr(cell);
            writer.write(&format!(
                "((__s: number): number => {{ const __r = {rounded}; if (Number.isNaN(__r)) {{ throw __faberRaise({message},70,false); }} return {clamp}; }})("
            ));
        }
        FloatPolicy::Trapping => {
            let cond = out_of_range_expr(cell);
            let val_disp = float_failure_digits(cell.width, false);
            let tail = exact::js_string(&format!(" does not fit in `{display}`{position_suffix}"));
            writer.write(&format!(
                "((__s: number): number => {{ const __r = {rounded}; if ({cond}) {{ throw __faberRaise({val_disp} + {tail},70,false); }} return __r; }})("
            ));
        }
    }
    value(writer)?;
    writer.write(")");
    Ok(())
}

/// Infallible variant of [`write_store_wrapper`] for already-rendered value expressions.
pub(crate) fn write_store_wrapper_str(
    codegen: &TsCodegen<'_>,
    cell: RangedFloatCell,
    position_suffix: &str,
    value: &str,
    writer: &mut CodeWriter,
) {
    let rounded = exact::saturating_float_rounded(codegen, cell.width);
    let display = cell.display();
    match cell.policy {
        FloatPolicy::Saturating => {
            let message =
                exact::js_string(&format!("NaN does not fit in `{display}`{position_suffix}"));
            let clamp = clamp_expr(cell);
            writer.write(&format!(
                "((__s: number): number => {{ const __r = {rounded}; if (Number.isNaN(__r)) {{ throw __faberRaise({message},70,false); }} return {clamp}; }})({value})"
            ));
        }
        FloatPolicy::Trapping => {
            let cond = out_of_range_expr(cell);
            let val_disp = float_failure_digits(cell.width, false);
            let tail = exact::js_string(&format!(" does not fit in `{display}`{position_suffix}"));
            writer.write(&format!(
                "((__s: number): number => {{ const __r = {rounded}; if ({cond}) {{ throw __faberRaise({val_disp} + {tail},70,false); }} return __r; }})({value})"
            ));
        }
    }
}

/// Emit an explicit `source ↦ ranged_float [⊥ recovery]` conversion.
///
/// Text sources parse strictly before range enforcement so parse failures report
/// `"text to float conversion failed"` while parsed out-of-range values report
/// `"<val> does not fit in `<display>`"`, matching host CLIF order.
pub(crate) fn write_conversion(
    codegen: &TsCodegen<'_>,
    cell: RangedFloatCell,
    source: &HirExpression,
    target: &HirConversionTarget,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let text_source = source.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen),
            Type::Primitive(Primitive::String | Primitive::Ascii)
        )
    });
    let rounded = exact::saturating_float_rounded(codegen, cell.width);
    let display = cell.display();
    let in_failable = codegen.current_err_ty().is_some();

    if text_source {
        // `Number` accepts leading and trailing whitespace. Rust `f64::from_str`
        // (the CLIF text parser) does not, so padding is a parse failure before
        // the range check. `__t.trim()` is only the boundary test.
        writer.write("((__raw: string): number => { const __t = String(__raw); const __padded = __t !== __t.trim(); const __isNan = /^[+-]?nan$/i.test(__t); const __s = __padded || __t === \"\" || /^[+-]?0[xbo]/i.test(__t) ? NaN : /^[+-]?inf(?:inity)?$/i.test(__t) ? (__t.startsWith(\"-\") ? -Infinity : Infinity) : __isNan ? NaN : Number(__t); const __parseFailed = __padded || __t === \"\" || (!__isNan && Number.isNaN(__s)); ");
        if recovery.is_none() {
            if in_failable {
                writer.write("if (__parseFailed) { throw { __faberFail: true, error: \"text to float conversion failed\" }; } ");
            } else {
                writer.write("if (__parseFailed) { throw Object.assign(__faberRaise(\"text to float conversion failed\",65,false),{__faberConversion:true}); } ");
            }
        }
        writer.write(&format!("const __r = {rounded}; "));
        write_policy_tail(codegen, cell, &display, recovery, true, writer)?;
        writer.write(" })(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }

    writer.write(&format!(
        "((__s: number): number => {{ const __r = {rounded}; "
    ));
    write_policy_tail(codegen, cell, &display, recovery, false, writer)?;
    writer.write(" })(");
    write_conversion_routes(codegen, source, target, params, recovery, writer)?;
    writer.write(")");
    Ok(())
}

fn write_policy_tail(
    codegen: &TsCodegen<'_>,
    cell: RangedFloatCell,
    display: &str,
    recovery: Option<&HirExpression>,
    check_parse_failed: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_failable = codegen.current_err_ty().is_some();
    match cell.policy {
        FloatPolicy::Saturating => {
            let clamp = clamp_expr(cell);
            let fail_cond = if check_parse_failed && recovery.is_some() {
                "(__parseFailed || Number.isNaN(__r))"
            } else {
                "Number.isNaN(__r)"
            };
            if let Some(rec) = recovery {
                writer.write(&format!("return {fail_cond} ? "));
                generate_expr(codegen, rec, writer)?;
                writer.write(&format!(" : {clamp};"));
            } else {
                let message = exact::js_string(&format!("NaN does not fit in `{display}`"));
                if in_failable {
                    writer.write(&format!(
                        "if ({fail_cond}) {{ throw {{ __faberFail: true, error: {message} }}; }} return {clamp};"
                    ));
                } else {
                    writer.write(&format!(
                        "if ({fail_cond}) {{ throw __faberRaise({message},70,false); }} return {clamp};"
                    ));
                }
            }
        }
        FloatPolicy::Trapping => {
            let range_cond = out_of_range_expr(cell);
            let fail_cond = if check_parse_failed && recovery.is_some() {
                format!("(__parseFailed || {range_cond})")
            } else {
                range_cond
            };
            if let Some(rec) = recovery {
                writer.write(&format!("return {fail_cond} ? "));
                generate_expr(codegen, rec, writer)?;
                writer.write(" : __r;");
            } else {
                let tail = exact::js_string(&format!(" does not fit in `{display}`"));
                if in_failable {
                    let val_disp = float_failure_digits(cell.width, true);
                    writer.write(&format!(
                        "if ({fail_cond}) {{ throw {{ __faberFail: true, error: {val_disp} + {tail} }}; }} return __r;"
                    ));
                } else {
                    let val_disp = float_failure_digits(cell.width, false);
                    writer.write(&format!(
                        "if ({fail_cond}) {{ throw __faberRaise({val_disp} + {tail},70,false); }} return __r;"
                    ));
                }
            }
        }
    }
    Ok(())
}
