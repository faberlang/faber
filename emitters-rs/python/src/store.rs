//! Implicit store nodes (d11-6 ruling 17b) over Python's arbitrary
//! precision `int`.
//!
//! Arithmetic is exact by construction, so the only work is the slot policy
//! at the store: a trapping slot range-checks and raises with the runner's
//! message, `wrapping<W>` reduces mod 2^W, `saturating<W>` clamps. An `inf`
//! slot (inf ruling 38) is unbounded, so a store into it is the bare value.
//!
//! A float cell (N7e D1, D2) is the bare Python `float`. A bare `fractus`
//! (binary64) or sized float stores as it is (bare IEEE, no clamp), and a
//! `trapping<W>` cell is checked only here, at the implicit store node: a NaN
//! or infinite value (for `f16`, `bf16` and `f32`, one that rounds to
//! infinity in the format) raises with the runner's message. Nothing is
//! checked per operation. A `saturating<W>` cell clamps at this store: a NaN
//! raises, and a value beyond the width's finite range clamps to the nearest
//! finite bound.

use crate::PythonCodegen;
use crate::error::not_yet;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirConversionTarget, HirExpression, HirExpressionKind, HirIncDec, HirIncDecOp, HirLiteral,
    HirModule, HirStatement, HirStatementKind, HirStoreKind, HirStoreSite,
};
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};
use radix_types::{FloatPolicy, Primitive, Type, TypeId};

#[derive(Clone, Copy)]
enum Slot {
    Trapping(NumericWidth),
    Wrapping(NumericWidth),
    Saturating(NumericWidth),
}

fn integer_slot(codegen: &PythonCodegen<'_>, target: TypeId) -> Option<Slot> {
    if let Some(width) = numerus_integer_width(codegen.types, target) {
        return Some(Slot::Trapping(width));
    }
    match codegen.types.get(target) {
        Type::ModularWord(width) => Some(Slot::Wrapping(*width)),
        Type::SaturatingWord(width) => Some(Slot::Saturating(*width)),
        _ => None,
    }
}

pub(crate) fn is_integer_value(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) && expr.ty.is_none() {
        return true;
    }
    expr.ty.is_some_and(|ty| {
        numerus_integer_width(codegen.types, ty).is_some()
            || matches!(
                codegen.types.get(ty),
                Type::ModularWord(_) | Type::SaturatingWord(_)
            )
    })
}

/// The policy and width of a float cell that carries a policy of its own
/// (`saturating<W>`, `trapping<W>`), looking through aliases. A bare sized
/// float has no policy of its own: it stores as the bare row below.
fn policy_float_cell(
    codegen: &PythonCodegen<'_>,
    target: TypeId,
) -> Option<(FloatPolicy, NumericWidth)> {
    let mut target = target;
    while let Type::Alias(_, inner) = codegen.types.get(target) {
        target = *inner;
    }
    match codegen.types.get(target) {
        Type::PolicyFloat(policy, width) => Some((*policy, *width)),
        _ => None,
    }
}

/// The policy and width of a float cell, looking through aliases.
fn float_cell(codegen: &PythonCodegen<'_>, target: TypeId) -> Option<(FloatPolicy, NumericWidth)> {
    let mut target = target;
    while let Type::Alias(_, inner) = codegen.types.get(target) {
        target = *inner;
    }
    match codegen.types.get(target) {
        Type::PolicyFloat(policy, width) => Some((*policy, *width)),
        // A bare sized float (`f64`) is bare IEEE with no policy of its own,
        // so it takes the bare store row: the value as it is, no clamp and no
        // check. The width only matters to a `trapping` cell.
        Type::SizedNumeric(Primitive::Float, width) => Some((FloatPolicy::Saturating, *width)),
        // The bare `fractus` is binary64, the same row.
        Type::Primitive(Primitive::Float) => Some((FloatPolicy::Saturating, NumericWidth::F64)),
        _ => None,
    }
}

/// Whether `expr` is a float value (or an untyped numeric literal) a float
/// cell can be stored from.
fn is_float_value(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    match expr.ty {
        Some(ty) => matches!(
            crate::arith::peel_type(codegen, ty),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        ),
        None => matches!(
            expr.kind,
            HirExpressionKind::Literal(
                HirLiteral::Int(_) | HirLiteral::Infinity | HirLiteral::NaN | HirLiteral::Float(_),
            )
        ),
    }
}

/// A rounding glyph's float carrier is integral, but still needs conversion at
/// the destination store. Do not admit other float expressions here.
pub(crate) fn is_rounding_value(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    is_float_value(codegen, expr)
        && matches!(&expr.kind, HirExpressionKind::MethodCall(_, name, type_args, args, _)
            if type_args.is_empty() && args.is_empty()
                && matches!(codegen.resolve_symbol(*name),
                    "__faber_glyph_round:floor" | "__faber_glyph_round:ceiling"
                    | "__faber_glyph_round:round" | "__faber_glyph_round:truncate"))
}

/// Whether the expression's type is `ignotum` (a foreign value whose type the
/// checker could not name), looking through aliases.
fn is_ignotum_value(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    let Some(mut ty) = expr.ty else {
        return false;
    };
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            other => return matches!(other, Type::Primitive(Primitive::Unknown)),
        }
    }
}

/// The implicit-store node's parts when this backend lowers it: an integer
/// stored into an integer slot, a rounded float carrier stored into a checked
/// integer slot, a float stored into a float cell, or an
/// `ignotum` (foreign) value crossing into a scalar cell, which the boundary
/// coerces to the cell's runtime type (caca80ca rule 1).
pub(crate) fn as_implicit_store<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, TypeId, &'e HirStoreSite)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        route: None,
        implicit: Some(site),
        params,
        recovery,
        ..
    } = &expr.kind
    else {
        return None;
    };
    let scalar_cell = integer_slot(codegen, *target).is_some()
        || float_cell(codegen, *target).is_some()
        || matches!(
            codegen.types.get(*target),
            Type::Primitive(Primitive::String | Primitive::Bool)
        );
    let tensor_cell = crate::scan::rank_one_tensor_element(codegen, Some(*target))
        .and_then(|element| integer_slot(codegen, element));
    ((integer_slot(codegen, *target).is_some() && is_integer_value(codegen, source))
        || (matches!(integer_slot(codegen, *target), Some(Slot::Trapping(width)) if width.integer_range().is_some() && !matches!(width, NumericWidth::I64 | NumericWidth::U64))
            && is_rounding_value(codegen, source)
            && recovery.is_none()
            && params.len() <= 1
            && (params.is_empty() || crate::convert::rounding_hint(codegen, params).is_some()))
        || (float_cell(codegen, *target).is_some() && is_float_value(codegen, source))
        || (scalar_cell && is_ignotum_value(codegen, source))
        || (tensor_cell.is_some() && is_tensor_integer_value(codegen, source)))
    .then_some((source, *target, site))
}

/// Whether the value is a rank-one tensor of integer elements: the source
/// shape the elementwise store accepts (the checker keeps the container kind
/// and shape, so the element's scalar store rule carries over per cell).
fn is_tensor_integer_value(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    let Some(ty) = expr.ty else {
        return false;
    };
    crate::scan::rank_one_tensor_element(codegen, Some(ty))
        .is_some_and(|element| numerus_integer_width(codegen.types, element).is_some())
}

/// The implicit store node's parts when it lands a decimal in a `d64` slot.
pub(crate) fn as_decimal_store<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, &'e HirStoreSite)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        route: None,
        implicit: Some(site),
        ..
    } = &expr.kind
    else {
        return None;
    };
    (radix_codegen_shared::decimal::decimal_expr_width(source, codegen.types).is_some()
        && radix_types::numeric_width::effective_width(codegen.types, *target)
            .is_some_and(NumericWidth::is_decimal))
    .then_some((source, site))
}

/// Checked narrow of a present range extremum. An empty reduction stays `None`
/// and performs no conversion; a selected wide integer lands in the destination
/// integer slot with that slot's store check.
fn is_optional_extremum_store<'e>(
    codegen: &PythonCodegen<'_>,
    expr: &'e HirExpression,
) -> Option<(&'e HirExpression, Slot, &'e HirStoreSite)> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        route: None,
        implicit: Some(site),
        ..
    } = &expr.kind
    else {
        return None;
    };
    if !matches!(source.kind, HirExpressionKind::Reduction {
        op: radix_hir::HirReductionOp::Min | radix_hir::HirReductionOp::Max,
        ref source, ..
    } if matches!(source.kind, HirExpressionKind::Range { .. }))
    {
        return None;
    }
    let Type::Option(payload) = codegen.types.get(*target) else {
        return None;
    };
    let slot = integer_slot(codegen, *payload)?;
    Some((source, slot, site))
}

pub(crate) fn generate_optional_extremum_store(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some((source, slot, site)) = is_optional_extremum_store(codegen, expr) else {
        return Ok(false);
    };
    let temp = format!("__faber_ext{}", expr.id.0);
    writer.write("(None if (");
    writer.write(&temp);
    writer.write(" := ");
    generate_expr(codegen, source, writer)?;
    writer.write(") is None else ");
    write_store(slot, &store_position(codegen, site), "", writer, |writer| {
        writer.write(&temp);
        Ok(())
    })?;
    writer.write(")");
    Ok(true)
}

/// The implicit decimal store (D11.7): the exact value rounds half-even to
/// scale 8 and traps outside the `d64` carrier.
pub(crate) fn generate_decimal_store(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !radix_codegen_shared::decimal::is_decimal_computation(
        source,
        codegen.types,
        codegen.interner(),
    ) && !crate::expr::exact_branching(source, codegen)
    {
        return generate_expr(codegen, source, writer);
    }
    let inferred = site.inferred_origin().map_or_else(String::new, |origin| {
        let name = site.slot.map_or_else(
            || "the slot".to_owned(),
            |s| codegen.resolve_symbol(s).to_owned(),
        );
        format!("; `{name}` was inferred as `d64` from {origin}, declare its type")
    });
    writer.write("_faber_dec_store(");
    crate::expr::write_dec(codegen, source, writer)?;
    writer.write(&format!(
        ", {:?}, {inferred:?})",
        store_position(codegen, site)
    ));
    Ok(())
}

/// Whether any expression in the unit needs the store helpers.
pub(crate) fn module_uses_store(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::IncDec(inc_dec) = &stmt.kind
                && inc_dec
                    .target
                    .ty
                    .is_some_and(|ty| integer_slot(self.codegen, ty).is_some())
            {
                self.found = true;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if as_implicit_store(self.codegen, expr).is_some_and(|(_, target, _)| {
                integer_slot(self.codegen, target).is_some()
                    || crate::scan::rank_one_tensor_element(self.codegen, Some(target))
                        .and_then(|element| integer_slot(self.codegen, element))
                        .is_some()
            }) || is_optional_extremum_store(self.codegen, expr).is_some()
            {
                self.found = true;
            } else {
                walk_expr(self, expr);
            }
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// Python callback for the tensor carrier's element-store boundary.
///
/// Tensor storage is shared behind one Python object, so the carrier applies
/// this policy on every element write rather than clamping arithmetic values.
pub(crate) fn tensor_store_policy(codegen: &PythonCodegen<'_>, target: TypeId) -> Option<String> {
    element_store_policy(codegen, target, "tensor element", true)
}

/// Python callback for a register vector or matrix lane store. The runner
/// names a register destination `collection element`, not `tensor element`.
pub(crate) fn collection_store_policy(
    codegen: &PythonCodegen<'_>,
    target: TypeId,
) -> Option<String> {
    element_store_policy(codegen, target, "collection element", false)
}

fn element_store_policy(
    codegen: &PythonCodegen<'_>,
    target: TypeId,
    at: &str,
    picklable: bool,
) -> Option<String> {
    if let Type::Bits(width) = codegen.types.get(crate::arith::peel(codegen, target)) {
        let bits = width.bits();
        let mask = if bits == 128 {
            u128::MAX
        } else {
            (1_u128 << bits) - 1
        };
        return Some(if picklable {
            format!("_FaberTensorPolicy(_faber_bit_mask, {mask})")
        } else {
            format!("lambda value: int(value) & {mask}")
        });
    }
    if let Some(slot) = integer_slot(codegen, target) {
        return match slot {
            Slot::Trapping(width) if width.is_unbounded() => None,
            Slot::Trapping(width) => {
                let (lo, hi) = width.integer_range()?;
                let ty = crate::expr::python_string(width.rust_type());
                Some(if picklable {
                    format!("_FaberTensorPolicy(_faber_store, {lo}, {hi}, {ty}, {at:?}, \"\")")
                } else {
                    format!("lambda value: _faber_store(value, {lo}, {hi}, {ty}, {at:?}, \"\")")
                })
            }
            Slot::Wrapping(width) | Slot::Saturating(width) => {
                let (lo, hi) = width.integer_range()?;
                let helper = if matches!(slot, Slot::Wrapping(_)) {
                    "_faber_wrap"
                } else {
                    "_faber_clamp"
                };
                Some(if picklable {
                    format!("_FaberTensorPolicy({helper}, {lo}, {hi})")
                } else {
                    format!("lambda value: {helper}(value, {lo}, {hi})")
                })
            }
        };
    }
    float_cell(codegen, target).and_then(|(policy, width)| {
        (policy == FloatPolicy::Trapping).then(|| {
            let tie = float_cell_tie(width);
            let ty = crate::expr::python_string(width.rust_type());
            if picklable {
                format!("_FaberTensorPolicy(_faber_fstore, {tie}, {ty}, {at:?}, \"\")")
            } else {
                format!("lambda value: _faber_fstore(value, {tie}, {ty}, {at:?}, \"\")")
            }
        })
    })
}

/// Whether any implicit store in the unit lands in a `trapping` float cell,
/// which needs the float store helper.
pub(crate) fn module_uses_float_store(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if as_implicit_store(self.codegen, expr).is_some_and(|(_, target, _)| {
                float_cell(self.codegen, target)
                    .is_some_and(|(policy, _)| policy == FloatPolicy::Trapping)
            }) {
                self.found = true;
            } else {
                walk_expr(self, expr);
            }
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// The helper behind a `trapping` float cell store (N7e D1): `tie` is the
/// magnitude at which the format's value rounds to infinity (infinity itself
/// for `f64`), so a NaN or a value at or past it does not fit. The text is the
/// value as the cell's width holds it, as the runner names it.
pub(crate) fn write_float_store_helper(writer: &mut CodeWriter) {
    let raise = format!(
        "raise FaberTrap(f\"{{text}} does not fit in `{{ty}}` ({{at}}){{inferred}}\", {})",
        crate::trap::program_logic_class()
    );
    writer.writeln("def _faber_fstore(value, tie, ty, at, inferred):");
    writer.indented(|writer| {
        writer.writeln("if value != value or abs(value) >= tie:");
        writer.indented(|writer| {
            writer.writeln("if value != value:");
            writer.indented(|writer| writer.writeln("text = \"NaN\""));
            writer.writeln("elif ty == \"f32\" or abs(value) == float(\"inf\"):");
            writer.indented(|writer| {
                writer.writeln("text = \"-inf\" if value < 0 else \"inf\"");
            });
            writer.writeln("else:");
            writer.indented(|writer| writer.writeln("text = repr(value)"));
            writer.writeln(&raise);
        });
        writer.writeln("return value");
    });
    writer.newline();
}

/// The helper behind a `saturating` float cell store: a NaN raises with the
/// runner's store wording, and any other value clamps into the width's finite
/// range (an infinity arrives as the nearest finite bound).
pub(crate) fn write_float_saturate_helper(writer: &mut CodeWriter) {
    let raise = format!(
        "raise FaberTrap(f\"NaN does not fit in `saturating<{{ty}}>`{{' (' + at + ')' if at else ''}}{{inferred}}\", {})",
        crate::trap::program_logic_class()
    );
    writer.writeln("def _faber_fsaturate(value, hi, ty, at, inferred):");
    writer.indented(|writer| {
        writer.writeln("if value != value:");
        writer.indented(|writer| writer.writeln(&raise));
        writer.writeln(
            "return __import__(\"builtins\").min(__import__(\"builtins\").max(value, -hi), hi)",
        );
    });
    writer.newline();
}

/// The Python text of the largest finite magnitude of the float format of
/// `width`: the bound a `saturating` cell clamps to.
pub(crate) fn float_finite_extent(width: NumericWidth) -> String {
    match width {
        // 65504 is the largest finite binary16.
        NumericWidth::F16 => "65504.0".to_owned(),
        // 2^128 - 2^120 (bfloat16) and 2^128 - 2^104 (binary32).
        NumericWidth::BF16 => format!("{:e}", 2f64.powi(128) - 2f64.powi(120)),
        NumericWidth::F32 => format!("{:e}", 2f64.powi(128) - 2f64.powi(104)),
        _ => "1.7976931348623157e308".to_owned(),
    }
}

/// Whether any implicit store in the unit lands in a `saturating` float cell,
/// which needs the saturating store helper.
pub(crate) fn module_uses_float_saturate(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if as_implicit_store(self.codegen, expr).is_some_and(|(_, target, _)| {
                float_cell(self.codegen, target).is_some_and(|(policy, _)| {
                    policy == FloatPolicy::Saturating
                        && policy_float_cell(self.codegen, target).is_some()
                })
            }) {
                self.found = true;
            } else {
                walk_expr(self, expr);
            }
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// The Python text of the magnitude at which a value rounds to infinity in
/// the float format of `width` (infinity for `f64`).
pub(crate) fn float_cell_tie(width: NumericWidth) -> String {
    match width {
        // 65504 is the largest finite binary16; 65520 is the tie that rounds up.
        NumericWidth::F16 => "65520.0".to_owned(),
        // The ties that round up to infinity: 2^128 - 2^119 (bfloat16),
        // 2^128 - 2^103 (binary32).
        NumericWidth::BF16 => format!("{:e}", 2f64.powi(128) - 2f64.powi(119)),
        NumericWidth::F32 => format!("{:e}", 2f64.powi(128) - 2f64.powi(103)),
        _ => "float(\"inf\")".to_owned(),
    }
}

pub(crate) fn write_store_helpers(writer: &mut CodeWriter) {
    let raise = format!(
        "raise FaberTrap(f\"{{value}} does not fit in `{{ty}}` ({{at}}){{inferred}}{{note}}\", {})",
        crate::trap::program_logic_class()
    );
    let raise_i64 = format!(
        "raise FaberTrap(f\"{{value}} does not fit in `i64` ({{at}})\", {})",
        crate::trap::program_logic_class()
    );
    // The glyph has already rounded its float carrier. The conversion hint is
    // applied again as in the MIR store; reject non-finite carriers at the
    // store even when the saturated i64 payload would fit the destination.
    writer.writeln("def _faber_store_round(value, mode, ty, at, inferred):");
    writer.indented(|writer| {
        writer.writeln("import math");
        writer.writeln("if not math.isfinite(value):");
        writer.indented(|writer| {
            writer.writeln("value = 0 if math.isnan(value) else (-9223372036854775808 if value < 0 else 9223372036854775807)");
            writer.writeln("note = ''");
            writer.writeln(&raise);
        });
        writer.writeln("return {'floor': math.floor, 'ceil': math.ceil, 'halfeven': round, 'trunc': math.trunc}[mode](value)");
    });
    writer.newline();
    writer.writeln("def _faber_store(value, lo, hi, ty, at, inferred):");
    writer.indented(|writer| {
        writer.writeln("if lo <= value <= hi:");
        writer.indented(|writer| writer.writeln("return value"));
        writer.writeln("note = \" (a negative value cannot be stored in an unsigned slot)\" if value < 0 and lo == 0 else \"\"");
        writer.writeln(&raise);
    });
    writer.newline();
    writer.writeln("def _faber_i64(value, at):");
    writer.indented(|writer| {
        writer.writeln("if -9223372036854775808 <= value <= 9223372036854775807:");
        writer.indented(|writer| writer.writeln("return value"));
        writer.writeln(&raise_i64);
    });
    writer.newline();
    writer.writeln("def _faber_wrap(value, lo, hi):");
    writer.indented(|writer| {
        writer.writeln("return (value - lo) % (hi - lo + 1) + lo");
    });
    writer.newline();
    writer.writeln("def _faber_clamp(value, lo, hi):");
    writer.indented(|writer| {
        writer.writeln("return min(max(value, lo), hi)");
    });
    writer.newline();
    writer.writeln("def _faber_store_list(values, lo, hi, ty, at, inferred):");
    writer.indented(|writer| {
        writer.writeln("is_tensor = type(values).__name__ == \"_FaberTensor\"");
        writer.writeln("source = values.flatten() if is_tensor else values");
        writer.writeln("items = [_faber_store(v, lo, hi, ty, at, inferred) for v in source]");
        writer.writeln("if is_tensor:");
        writer.indented(|writer| {
            writer.writeln("return type(values)(items, list(values.shape), _FaberTensorPolicy(_faber_store, lo, hi, ty, at, inferred))");
        });
        writer.writeln("return items");
    });
    writer.newline();
    writer.writeln("def _faber_wrap_list(values, lo, hi):");
    writer.indented(|writer| {
        writer.writeln("is_tensor = type(values).__name__ == \"_FaberTensor\"");
        writer.writeln("source = values.flatten() if is_tensor else values");
        writer.writeln("items = [_faber_wrap(v, lo, hi) for v in source]");
        writer.writeln("if is_tensor:");
        writer.indented(|writer| {
            writer.writeln(
                "return type(values)(items, list(values.shape), _FaberTensorPolicy(_faber_wrap, lo, hi))",
            );
        });
        writer.writeln("return items");
    });
    writer.newline();
    writer.writeln("def _faber_clamp_list(values, lo, hi):");
    writer.indented(|writer| {
        writer.writeln("is_tensor = type(values).__name__ == \"_FaberTensor\"");
        writer.writeln("source = values.flatten() if is_tensor else values");
        writer.writeln("items = [_faber_clamp(v, lo, hi) for v in source]");
        writer.writeln("if is_tensor:");
        writer.indented(|writer| {
            writer.writeln(
                "return type(values)(items, list(values.shape), _FaberTensorPolicy(_faber_clamp, lo, hi))",
            );
        });
        writer.writeln("return items");
    });
    writer.newline();
}

fn store_position(codegen: &PythonCodegen<'_>, site: &HirStoreSite) -> String {
    let slot = site
        .slot
        .map(|slot| codegen.resolve_symbol(slot).to_owned());
    match (site.kind, slot) {
        (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
        (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
        (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
        (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
        (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
        (kind, _) => match kind {
            HirStoreKind::Declaration => "declaration",
            HirStoreKind::Assignment => "assignment",
            HirStoreKind::Argument => "argument",
            HirStoreKind::ParameterDefault => "parameter default",
            HirStoreKind::Return => "return",
            HirStoreKind::Yield => "yield",
            HirStoreKind::Throw => "throw",
            HirStoreKind::Field => "field",
            HirStoreKind::Element => "collection element",
            HirStoreKind::TuplePosition => "tuple position",
            HirStoreKind::ConversionDefault => "conversion default",
            HirStoreKind::AwaitBinding => "await-binding",
        }
        .to_owned(),
    }
}

/// Emit a Python string literal (double-quoted, escaped).
fn py_str(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Emit the store: the exact source value lands in the slot under its policy.
pub(crate) fn generate_implicit_store(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((policy, width)) = float_cell(codegen, target) {
        // A `saturating<W>` cell clamps at this store; a bare float, the same
        // `float_cell` row, stores as it is. `policy_float_cell` tells the
        // two apart.
        let clamps =
            policy == FloatPolicy::Saturating && policy_float_cell(codegen, target).is_some();
        return generate_float_store(codegen, source, clamps, policy, width, site, writer);
    }
    // A rank-one tensor store narrows elementwise: every cell lands under the
    // element slot's policy, with the scalar store's trap wording, applied
    // once at this store — never mid-expression.
    if crate::scan::rank_one_tensor_element(codegen, Some(target)).is_some() {
        return generate_tensor_store(codegen, source, target, site, writer);
    }
    // An `ignotum` source lands in a text or truth cell through the target's
    // total runtime coercion; nothing else checks it.
    if matches!(
        codegen.types.get(target),
        Type::Primitive(Primitive::String | Primitive::Bool)
    ) {
        let coercion = match codegen.types.get(target) {
            Type::Primitive(Primitive::String) => "str",
            _ => "bool",
        };
        writer.write(&format!("{coercion}("));
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    let Some(slot) = integer_slot(codegen, target) else {
        return Err(CodegenError {
            message: "implicit store target is not an integer or float slot".to_owned(),
            args: Vec::new(),
        });
    };
    if let Slot::Trapping(width) = slot
        && !is_ignotum_value(codegen, source)
        && !is_rounding_value(codegen, source)
        && let Some((lo, hi)) = width.integer_range()
        && crate::arith::expr_int_bounds(codegen, source)
            .is_some_and(|(s_lo, s_hi)| s_lo >= lo && s_hi <= hi)
    {
        return generate_expr(codegen, source, writer);
    }
    let inferred = site.inferred_origin().map_or_else(String::new, |origin| {
        let name = site.slot.map_or_else(
            || "the slot".to_owned(),
            |s| codegen.resolve_symbol(s).to_owned(),
        );
        let ty = slot_type_name(slot);
        format!("; `{name}` was inferred as `{ty}` from {origin}, declare its type")
    });
    write_store(
        slot,
        &store_position(codegen, site),
        &inferred,
        writer,
        |writer| {
            if is_rounding_value(codegen, source)
                && let HirExpressionKind::Conversion { params, .. } = &expr.kind
            {
                let mode = crate::convert::rounding_hint(codegen, params)
                    .map_or("trunc", |rounding| rounding.mode());
                writer.write("_faber_store_round(");
                generate_expr(codegen, source, writer)?;
                writer.write(&format!(
                    ", {mode:?}, {}, {}, {})",
                    py_str(slot_type_name(slot)),
                    py_str(&store_position(codegen, site)),
                    py_str(&inferred)
                ));
                Ok(())
            } else if matches!(
                slot,
                Slot::Wrapping(width) if width.int_bit_width().is_some_and(|bits| bits <= 64)
            ) && crate::arith::is_checked_wrapping_product(codegen, source)
            {
                writer.write("_faber_int(");
                write_coerced(codegen, source, "int", writer)?;
                writer.write(")");
                Ok(())
            } else {
                write_coerced(codegen, source, "int", writer)
            }
        },
    )
}

/// The elementwise implicit store into a rank-one tensor: the exact source
/// list's cells land under the element slot's policy, once, at this store,
/// with the scalar store's trap wording.
fn generate_tensor_store(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element = crate::scan::rank_one_tensor_element(codegen, Some(target));
    let Some(slot) = element.and_then(|element| integer_slot(codegen, element)) else {
        return Err(CodegenError {
            message: "implicit tensor store element is not an integer slot".to_owned(),
            args: Vec::new(),
        });
    };
    let inferred = site.inferred_origin().map_or_else(String::new, |origin| {
        let name = site.slot.map_or_else(
            || "the slot".to_owned(),
            |s| codegen.resolve_symbol(s).to_owned(),
        );
        let ty = slot_type_name(slot);
        format!("; `{name}` was inferred as `{ty}` from {origin}, declare its type")
    });
    let position = store_position(codegen, site);
    let bounds = |width: NumericWidth| {
        width.integer_range().ok_or_else(|| CodegenError {
            message: "implicit store slot has no integer range".to_owned(),
            args: Vec::new(),
        })
    };
    match slot {
        // An `inf` element has nothing to check (ruling 38): the store is total.
        Slot::Trapping(width) if width.is_unbounded() => {
            write_coerced(codegen, source, "list", writer)?;
        }
        Slot::Trapping(width) => {
            let (lo, hi) = bounds(width)?;
            writer.write("_faber_store_list(");
            write_coerced(codegen, source, "list", writer)?;
            writer.write(&format!(
                ", {lo}, {hi}, {}, {}, {})",
                py_str(width.rust_type()),
                py_str(&position),
                py_str(&inferred)
            ));
        }
        Slot::Wrapping(width) | Slot::Saturating(width) => {
            let (lo, hi) = bounds(width)?;
            let helper = if matches!(slot, Slot::Wrapping(_)) {
                "_faber_wrap_list("
            } else {
                "_faber_clamp_list("
            };
            writer.write(helper);
            write_coerced(codegen, source, "list", writer)?;
            writer.write(&format!(", {lo}, {hi})"));
        }
    }
    Ok(())
}

/// The store's source value: an `ignotum` (foreign) value crosses the
/// boundary through the target's runtime coercion (`int(...)`, `float(...)`,
/// caca80ca rule 1), a typed value is emitted bare.
fn write_coerced(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    coercion: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_ignotum_value(codegen, source) {
        writer.write(&format!("{coercion}("));
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    } else {
        generate_expr(codegen, source, writer)?;
    }
    Ok(())
}

/// The implicit float store (N7e D1, D2): a `saturating` cell clamps the
/// value into its width's finite range and raises on NaN; a bare float (the
/// same `saturating` row) stores as it is; a `trapping` cell raises where the
/// value is NaN or does not fit its width, and stores the bare float
/// otherwise.
fn generate_float_store(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    clamps: bool,
    policy: FloatPolicy,
    width: NumericWidth,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if clamps {
        let ty = width.rust_type();
        let inferred = site.inferred_origin().map_or_else(String::new, |origin| {
            let name = site.slot.map_or_else(
                || "the slot".to_owned(),
                |s| codegen.resolve_symbol(s).to_owned(),
            );
            format!("; `{name}` was inferred as `{ty}` from {origin}, declare its type")
        });
        writer.write("_faber_fsaturate(");
        write_coerced(codegen, source, "float", writer)?;
        writer.write(&format!(
            ", {}, {}, {}, {})",
            float_finite_extent(width),
            py_str(ty),
            py_str(&store_position(codegen, site)),
            py_str(&inferred)
        ));
        return Ok(());
    }
    if policy != FloatPolicy::Trapping {
        return write_coerced(codegen, source, "float", writer);
    }
    let ty = width.rust_type();
    let inferred = site.inferred_origin().map_or_else(String::new, |origin| {
        let name = site.slot.map_or_else(
            || "the slot".to_owned(),
            |s| codegen.resolve_symbol(s).to_owned(),
        );
        format!("; `{name}` was inferred as `{ty}` from {origin}, declare its type")
    });
    writer.write("_faber_fstore(");
    write_coerced(codegen, source, "float", writer)?;
    writer.write(&format!(
        ", {}, {}, {}, {})",
        float_cell_tie(width),
        py_str(ty),
        py_str(&store_position(codegen, site)),
        py_str(&inferred)
    ));
    Ok(())
}

fn slot_type_name(slot: Slot) -> &'static str {
    match slot {
        Slot::Trapping(width) | Slot::Wrapping(width) | Slot::Saturating(width) => {
            width.rust_type()
        }
    }
}

fn write_store(
    slot: Slot,
    position: &str,
    inferred: &str,
    writer: &mut CodeWriter,
    write_source: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let bounds = |width: NumericWidth| {
        width.integer_range().ok_or_else(|| CodegenError {
            message: "implicit store slot has no integer range".to_owned(),
            args: Vec::new(),
        })
    };
    match slot {
        // An `inf` slot has nothing to check (ruling 38): the store is total.
        Slot::Trapping(width) if width.is_unbounded() => write_source(writer)?,
        Slot::Trapping(width) if width == NumericWidth::I64 && inferred.is_empty() => {
            writer.write("_faber_i64(");
            write_source(writer)?;
            writer.write(&format!(", {})", py_str(position)));
        }
        Slot::Trapping(width) => {
            let (lo, hi) = bounds(width)?;
            writer.write("_faber_store(");
            write_source(writer)?;
            writer.write(&format!(
                ", {lo}, {hi}, {}, {}, {})",
                py_str(width.rust_type()),
                py_str(position),
                py_str(inferred)
            ));
        }
        Slot::Wrapping(width) => {
            let (lo, hi) = bounds(width)?;
            if let Some(mask) = crate::arith::unsigned_wrap_mask(lo, hi) {
                writer.write("((");
                write_source(writer)?;
                writer.write(&format!(") & 0x{mask:x})"));
            } else {
                writer.write("_faber_wrap(");
                write_source(writer)?;
                writer.write(&format!(", {lo}, {hi})"));
            }
        }
        Slot::Saturating(width) => {
            let (lo, hi) = bounds(width)?;
            writer.write("_faber_clamp(");
            write_source(writer)?;
            writer.write(&format!(", {lo}, {hi})"));
        }
    }
    Ok(())
}

/// Emit `place ↑` / `place ↓`: the exact step, then the store under the
/// place's slot policy. The place's receiver and index evaluate once.
pub(crate) fn generate_inc_dec(
    codegen: &PythonCodegen<'_>,
    stmt: &HirStatement,
    inc_dec: &HirIncDec,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let id = stmt.id.0;
    let target = &inc_dec.target;
    let (place, position) = match &target.kind {
        HirExpressionKind::Path(def) => {
            let name = codegen.resolve_def(*def)?.to_owned();
            let position = format!("assignment to `{name}`");
            (name, position)
        }
        HirExpressionKind::Field(recv, name) => {
            let recv = stable_operand(codegen, recv, &format!("__t{id}"), writer)?;
            (
                format!("{recv}.{}", codegen.resolve_ident(*name)),
                format!("assignment to `{}`", codegen.resolve_symbol(*name)),
            )
        }
        HirExpressionKind::Index(recv, index) => {
            let recv = stable_operand(codegen, recv, &format!("__t{id}"), writer)?;
            let index = stable_operand(codegen, index, &format!("__i{id}"), writer)?;
            (format!("{recv}[{index}]"), "assignment".to_owned())
        }
        _ => return Err(not_yet("incdec", "unsupported postfix target")),
    };
    let sign = match inc_dec.op {
        HirIncDecOp::Inc => "+",
        HirIncDecOp::Dec => "-",
    };
    let step = format!("{place} {sign} 1");
    writer.write(&format!("{place} = "));
    match target.ty.and_then(|ty| integer_slot(codegen, ty)) {
        Some(slot) => write_store(slot, &position, "", writer, |writer| {
            writer.write(&step);
            Ok(())
        })?,
        None => writer.write(&step),
    }
    writer.newline();
    Ok(())
}

/// The operand as text that is safe to repeat: names and literals stay
/// inline, anything else is bound to `temp` first.
fn stable_operand(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    temp: &str,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    match &expr.kind {
        HirExpressionKind::Path(def) => Ok(codegen.resolve_def(*def)?.to_owned()),
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Ok(value.to_string()),
        _ => {
            writer.write(&format!("{temp} = "));
            generate_expr(codegen, expr, writer)?;
            writer.newline();
            Ok(temp.to_owned())
        }
    }
}
