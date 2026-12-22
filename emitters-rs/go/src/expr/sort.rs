//! `sort via asc|desc from|ref source [body]` for Go.
//!
//! The result is always a fresh list. The source is walked once into a slice
//! of `(key, value, source-order)` items (a set or map through Go's map iteration, `ref`
//! over a map yielding its keys, `from` its values), the key is the element
//! itself or the body's value (evaluated once per element, like the MIR
//! lowering), and `slices.SortFunc` orders the items. The source-order field
//! makes the comparator's result total while preserving stable ordering for
//! equal keys. Floats order by IEEE 754 totalOrder, using direct `<` except
//! when NaN or signed-zero ordering needs `rt.OrderOrder` (the same order as
//! the runner's `compare_sort_values`: -NaN < -inf < ... < -0.0 < +0.0 < ...
//! < +inf < +NaN). Map iteration is random in Go, so values with equal keys
//! come out in an unspecified order; unique keys are deterministic.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{INF_FROM_KEY, ORDER_ORDER};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{HirBlock, HirSortDirection, HirSortSource, HirStatement, HirStatementKind};

pub(super) struct SortParts<'a> {
    pub direction: HirSortDirection,
    pub source_mode: HirSortSource,
    pub source: &'a HirExpression,
    pub binding: Option<&'a (radix_hir::DefId, radix_lexer::Symbol)>,
    pub body: Option<&'a HirBlock>,
}

fn decline(message: &str, issue: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![DiagnosticArg::new("issue", issue)],
    }
}

/// Type of the value a sort-key body returns: its tail expression, or the
/// last `redde` in the key body's lexical scope. Returns inside a nested
/// closure belong to that closure and cannot determine the key's result type.
fn key_type(body: &HirBlock) -> Option<radix_types::TypeId> {
    struct Last(Option<radix_types::TypeId>);
    impl HirVisitor for Last {
        fn visit_expr(&mut self, expr: &HirExpression) {
            // The sort key's return type belongs to its own lexical body;
            // nested closure returns are not returns from that key body.
            if !matches!(expr.kind, HirExpressionKind::Closure(..)) {
                walk_expr(self, expr);
            }
        }

        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                self.0 = value.ty;
            }
            walk_stmt(self, stmt);
        }
    }
    if let Some(tail) = body.expr.as_deref() {
        return tail.ty;
    }
    let mut last = Last(None);
    last.visit_block(body);
    last.0
}

fn is_integer_key_type(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Primitive(Primitive::Int)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal() && !width.is_unbounded(),
        Type::RangedInt { .. } | Type::WitnessRangedInt { .. } => true,
        _ => false,
    }
}

/// Go `x < y` over key values of type `ty`.
fn less(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
    x: &str,
    y: &str,
) -> Result<String, CodegenError> {
    if inf::is_inf_type(codegen, ty) {
        return inf::less_than(codegen, Some(ty), x, y);
    }
    let ty = normalize_receiver_type(codegen.types.get(ty), codegen.types);
    Ok(match ty {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(
            Primitive::Float,
            radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64,
        )
        | Type::PolicyFloat(_, radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64) => {
            // Ordinary values use Go's direct operator. Only the cases where
            // IEEE totalOrder differs from `<` fall back to the runtime.
            format!(
                "({x} < {y}) || (({x} != {x} || {y} != {y} || ({x} == 0 && {y} == 0)) && {}({x}, {y}) < 0)",
                codegen.rt_helper(&ORDER_ORDER)?
            )
        }
        Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Int) => {
            format!("{x} < {y}")
        }
        Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => {
            format!("{x} < {y}")
        }
        Type::Bits(_) | Type::ModularWord(_) | Type::SaturatingWord(_) | Type::RangedInt { .. } => {
            format!("{x} < {y}")
        }
        Type::Primitive(Primitive::Bool) => format!("!{x} && {y}"),
        _ => format!("{}({x}, {y}) < 0", codegen.rt_helper(&ORDER_ORDER)?),
    })
}

pub(super) fn generate_sort_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    parts: &SortParts<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let SortParts {
        direction,
        source_mode,
        source,
        binding,
        body,
    } = parts;
    let refusal = || {
        decline(
            "sort expressions need a typed list, set or map source on the Go target",
            "go_sort_source_unsupported",
        )
    };
    let result_ty = expr.ty.ok_or_else(refusal)?;
    let source_ty = source.ty.ok_or_else(refusal)?;
    let Type::Array(elem) = normalize_receiver_type(codegen.types.get(result_ty), codegen.types)
    else {
        return Err(refusal());
    };
    let elem = *elem;
    let elem_go = types::type_to_go(codegen, elem)?;

    // How the source's elements are walked and spelled as list elements.
    let site = codegen.next_site_key();
    let each = codegen.temp_name('e', site);
    let src = codegen.temp_name('s', site);
    let header = match normalize_receiver_type(codegen.types.get(source_ty), codegen.types) {
        Type::Array(_) | Type::BoundedArray { .. } => format!("_, {each} := range {src}"),
        Type::Set(set_elem) => {
            if super::is_tuple_map_key(codegen, *set_elem) {
                return Err(decline(
                    "sorting a set of tuples is not lowered for the go target",
                    "go_sort_tuple_key_unsupported",
                ));
            }
            format!("{each} := range {src}")
        }
        Type::Map(key_ty, _) => match source_mode {
            HirSortSource::Values => format!("_, {each} := range {src}"),
            HirSortSource::Keys => {
                if super::is_tuple_map_key(codegen, *key_ty) {
                    return Err(decline(
                        "sorting the keys of a tuple-keyed map is not lowered for the go target",
                        "go_sort_tuple_key_unsupported",
                    ));
                }
                format!("{each} := range {src}")
            }
        },
        _ => return Err(refusal()),
    };
    let value_item = sort_value_item(codegen, source_ty, *source_mode, &each)?;

    let key_ty = sort_key_type(*body, elem)?;
    let key_go = types::type_to_go(codegen, key_ty)?;
    let (item, items, out, i) = (
        codegen.temp_name('t', site),
        codegen.temp_name('m', site),
        codegen.temp_name('o', site),
        codegen.temp_name('i', site),
    );
    let integer_key = is_integer_key_type(codegen, key_ty);
    let (left, right) = match direction {
        HirSortDirection::Ascending => ("a.k", "b.k"),
        HirSortDirection::Descending => ("b.k", "a.k"),
        HirSortDirection::Param(_) => {
            return Err(CodegenError::not_yet(
                "parameterized sort direction is not lowered for the Go target",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_sort_direction_unsupported",
                )],
            ));
        }
    };
    let order = less(codegen, key_ty, left, right)?;
    let compare = if integer_key {
        format!(
            "if a.k == b.k {{ if a.n < b.n {{ return -1 }}; if a.n > b.n {{ return 1 }}; return 0 }}; if {order} {{ return -1 }}; return 1"
        )
    } else {
        let reverse_order = less(codegen, key_ty, right, left)?;
        format!(
            "if {order} {{ return -1 }}; if {reverse_order} {{ return 1 }}; if a.n < b.n {{ return -1 }}; if a.n > b.n {{ return 1 }}; return 0"
        )
    };

    writer.write(&format!("func() []{elem_go} {{ {src} := "));
    generate_narrowed_use_expr(codegen, source, writer)?;
    writer.write(&format!(
        "; type {item} struct {{ k {key_go}; v {elem_go}; n int }}; {items} := make([]{item}, 0, len({src})); for {header} {{ "
    ));
    match (binding, body) {
        (Some((def_id, _)), Some(body)) => {
            let name = codegen.resolve_def(*def_id);
            writer.write(&format!(
                "{name} := {value_item}; _ = {name}; {items} = append({items}, {item}{{k: func() {key_go} "
            ));
            crate::stmt::write_value_block(codegen, body, key_ty, writer)?;
            writer.write(&format!("(), v: {name}, n: len({items})}}) "));
        }
        _ => {
            writer.write(&format!(
                "{items} = append({items}, {item}{{k: {value_item}, v: {value_item}, n: len({items})}}) "
            ));
        }
    }
    writer.write(&format!(
        "}}; slices.SortFunc({items}, func(a, b {item}) int {{ {compare} }}); {out} := make([]{elem_go}, len({items})); for {i} := range {items} {{ {out}[{i}] = {items}[{i}].v }}; return {out} }}()"
    ));
    Ok(())
}

fn sort_key_type(
    body: Option<&HirBlock>,
    elem: radix_types::TypeId,
) -> Result<radix_types::TypeId, CodegenError> {
    match body {
        Some(body) => key_type(body).ok_or_else(|| {
            decline(
                "sort key bodies must return a value on the go target",
                "go_sort_key_body_unsupported",
            )
        }),
        None => Ok(elem),
    }
}

/// The value written into a sort item: an `inf` element or key is stored as its
/// decimal-string key, so the item reads it back through the runtime helper;
/// anything else is the walked element itself.
fn sort_value_item(
    codegen: &GoCodegen<'_>,
    source_ty: radix_types::TypeId,
    source_mode: HirSortSource,
    value_expr: &str,
) -> Result<String, CodegenError> {
    let inf_stored = match normalize_receiver_type(codegen.types.get(source_ty), codegen.types) {
        Type::Set(set_elem) => super::is_inf_key(codegen, *set_elem),
        Type::Map(key_ty, _) => {
            matches!(source_mode, HirSortSource::Keys) && super::is_inf_key(codegen, *key_ty)
        }
        _ => false,
    };
    Ok(if inf_stored {
        format!("{}({value_expr})", codegen.rt_helper(&INF_FROM_KEY)?)
    } else {
        value_expr.to_owned()
    })
}
