//! `sort via asc|desc from|ref <source> [body]` expressions.
//!
//! A sort lowers to `sorted(source, key=..., reverse=...)`: a fresh list, the
//! source untouched. `sorted` is stable and `reverse=True` keeps the original
//! order of equal elements (it behaves as if every comparison were swapped,
//! not as a reversal of the ascending result), so ties keep source order in
//! both directions, as the MIR runner's `compare_sort_values` does. A `from`
//! map yields its values and a `ref` map its keys. Integers, text (code point
//! order) and booleans order natively; float keys go through
//! `_faber_sort_fkey`, an IEEE 754 totalOrder key (`-0.0` below `+0.0`, NaN
//! above every number). Other key types and key bodies with statements keep a
//! named refusal.

use crate::PythonCodegen;
use crate::arith::peel_type;
use crate::error::{not_yet, unsupported};
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirModule, HirSortDirection, HirSortSource,
    HirStatementKind,
};
use radix_types::{Primitive, Type};

/// How a sort key orders in Python.
#[derive(Clone, Copy, PartialEq, Eq)]
enum KeyOrder {
    /// `int`, `str` and `bool` order natively.
    Native,
    /// Float keys need the totalOrder key.
    Float,
}

fn key_order(codegen: &PythonCodegen<'_>, key: radix_types::TypeId) -> Option<KeyOrder> {
    match peel_type(codegen, key) {
        Type::Primitive(Primitive::Int | Primitive::String | Primitive::Bool) => {
            Some(KeyOrder::Native)
        }
        Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => Some(KeyOrder::Native),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            Some(KeyOrder::Float)
        }
        _ => None,
    }
}

/// The key expression of a body: its tail value, or the last valued `redde`.
fn key_value(body: &HirBlock) -> Option<&HirExpression> {
    body.expr.as_deref().or_else(|| {
        body.statements
            .last()
            .and_then(|statement| match &statement.kind {
                HirStatementKind::Return(Some(value)) => Some(value),
                _ => None,
            })
    })
}

/// Whether this sort body's key needs a statement-function definition before
/// the enclosing expression.
pub(crate) fn needs_hoisted_key(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Sort {
            body: Some(body),
            ..
        } if !body.statements.is_empty()
    )
}

/// Emit a local key function for a sort body with statements.
pub(crate) fn write_hoisted_key(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Sort {
        binding: Some((binding, _)),
        body: Some(body),
        ..
    } = &expr.kind
    else {
        return Err(unsupported("sort_key_body", "missing keyed sort body"));
    };
    writer.write(&format!("def {}(", key_function_name(expr.id)));
    writer.write(codegen.resolve_def(*binding)?);
    writer.writeln("):");
    writer.indent();
    let result = crate::stmt::generate_block(codegen, body, writer);
    writer.dedent();
    result
}

fn key_function_name(id: radix_hir::HirId) -> String {
    format!("__faber_sort_key_{}", id.0)
}

/// The key order a sort expression needs, or the named refusal.
fn sort_plan<'a>(
    codegen: &PythonCodegen<'_>,
    expr: &'a HirExpression,
) -> Result<(KeyOrder, Option<&'a HirExpression>), CodegenError> {
    let HirExpressionKind::Sort { binding, body, .. } = &expr.kind else {
        return Err(unsupported(
            "sort",
            "sort_plan was called for a node that is not Sort",
        ));
    };
    let (key_ty, key) = match (binding, body) {
        (Some((_, _)), Some(body)) => {
            let value = key_value(body).ok_or_else(|| {
                unsupported("sort_key_body", "sort key body without a final value")
            })?;
            (value.ty, Some(value))
        }
        (None, None) => {
            // The elements are the keys: the result list's element type.
            let element = expr.ty.and_then(|ty| match peel_type(codegen, ty) {
                Type::Array(element) => Some(*element),
                _ => None,
            });
            (element, None)
        }
        _ => return Err(unsupported("sort", "sort binding without a body")),
    };
    let order = key_ty
        .and_then(|ty| key_order(codegen, ty))
        .ok_or_else(|| not_yet("sort_key_type", "sort key type the runner cannot order"))?;
    Ok((order, key))
}

/// Emit a `sort` expression as `sorted(...)`.
pub(crate) fn generate_sort_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Sort {
        direction,
        source_mode,
        source,
        binding,
        ..
    } = &expr.kind
    else {
        return Err(unsupported(
            "sort",
            "generate_sort_expr was called for a node that is not Sort",
        ));
    };
    if matches!(direction, HirSortDirection::Param(_)) {
        return Err(not_yet("sort", "parameterized sort direction"));
    }
    let source_type = source.ty.map(|ty| peel_type(codegen, ty));
    let is_map = matches!(source_type, Some(Type::Map(_, _)));
    let is_collection = matches!(
        source_type,
        Some(Type::Array(_) | Type::BoundedArray { .. } | Type::Set(_) | Type::Map(_, _))
    );
    if !is_collection {
        return Err(not_yet(
            "sort_source",
            "sort source other than a list, set or map",
        ));
    }
    let (order, key) = sort_plan(codegen, expr)?;

    writer.write("sorted(");
    generate_expr(codegen, source, writer)?;
    if is_map && *source_mode == HirSortSource::Values {
        writer.write(".values()");
    }
    match (binding, key) {
        (Some((def_id, _)), Some(key)) => {
            if needs_hoisted_key(expr) {
                writer.write(", key=");
                if order == KeyOrder::Float {
                    writer.write("lambda ");
                    writer.write(codegen.resolve_def(*def_id)?);
                    writer.write(": _faber_sort_fkey(");
                    writer.write(&key_function_name(expr.id));
                    writer.write("(");
                    writer.write(codegen.resolve_def(*def_id)?);
                    writer.write("))");
                } else {
                    writer.write(&key_function_name(expr.id));
                }
            } else {
                writer.write(", key=lambda ");
                writer.write(codegen.resolve_def(*def_id)?);
                writer.write(": ");
                if order == KeyOrder::Float {
                    writer.write("_faber_sort_fkey(");
                    generate_expr(codegen, key, writer)?;
                    writer.write(")");
                } else {
                    generate_expr(codegen, key, writer)?;
                }
            }
        }
        _ if order == KeyOrder::Float => writer.write(", key=_faber_sort_fkey"),
        _ => {}
    }
    if *direction == HirSortDirection::Descending {
        writer.write(", reverse=True");
    }
    writer.write(")");
    Ok(())
}

/// Whether any sort in the unit orders float keys.
pub(crate) fn module_uses_float_key(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Sort { .. })
                && sort_plan(self.codegen, expr).is_ok_and(|(order, _)| order == KeyOrder::Float)
            {
                self.found = true;
                return;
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

/// Whether the unit calls the ordering contract's `compare` on a generic
/// type parameter, which has no Python method of its own.
pub(crate) fn module_uses_order_compare(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &expr.kind
                && self.codegen.resolve_symbol(*name) == "compare"
                && args.len() == 1
                && !args[0].spread
                && recv.ty.is_some_and(|ty| {
                    matches!(
                        peel_type(self.codegen, ty),
                        Type::Param(_) | Type::Applied(..)
                    )
                })
            {
                self.found = true;
                return;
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

/// The contract's `compare`: a conforming class's own method, lexical tuple
/// order, IEEE 754 totalOrder for floats, and value order for the remaining
/// conforming builtins.
pub(crate) fn write_order_compare_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_compare(a, b):",
        "    if isinstance(a, tuple) and isinstance(b, tuple):",
        "        for left, right in zip(a, b):",
        "            order = _faber_compare(left, right)",
        "            if order != 0:",
        "                return order",
        "        return (len(a) > len(b)) - (len(a) < len(b))",
        "    compare = getattr(a, \"compare\", None)",
        "    if compare is not None:",
        "        return compare(b)",
        "    if isinstance(a, float) and isinstance(b, float):",
        "        import math",
        "        if a != a:",
        "            left = (1, 0.0, 0.0)",
        "        else:",
        "            left = (0, math.copysign(1.0, a), a)",
        "        if b != b:",
        "            right = (1, 0.0, 0.0)",
        "        else:",
        "            right = (0, math.copysign(1.0, b), b)",
        "        return (left > right) - (left < right)",
        "    return (a > b) - (a < b)",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}

/// The totalOrder float key: NaN after every number, `-0.0` before `+0.0`.
pub(crate) fn write_float_key_helper(writer: &mut CodeWriter) {
    for line in [
        "def _faber_sort_fkey(x):",
        "    import math",
        "    if x != x:",
        "        return (1, 0.0, 0.0)",
        "    return (0, x, math.copysign(1.0, x))",
    ] {
        writer.writeln(line);
    }
    writer.newline();
}
