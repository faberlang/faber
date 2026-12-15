//! Deterministic AIR dump rendering for debugging and test assertions.
//!
//! Renders an `AirProgram` or sectioned AIR inspection payload as text with
//! stable function and value naming. Owns no program analysis, no formatting
//! configuration, and no serialization format.

use crate::{
    AirBinding, AirBlock, AirExpr, AirFieldKey, AirFunction, AirLiteral, AirNames, AirPattern,
    AirProgram, AirStructField, AirTensorOp, AirValueId,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};

/// Sectioned AIR inspection payload for `faber debug air`.
pub struct AirInspectionDump<'a> {
    pub primals: &'a [AirFunction],
    pub annotated_companions: &'a [AirFunction],
    pub forward_saved_companions: &'a [AirFunction],
    pub unannotated_companions: &'a [AirFunction],
}

/// Render lowered AIR primal graphs and synthesized backward companions with
/// resolved function, parameter, and field names.
#[must_use]
pub fn dump_inspection(dump: &AirInspectionDump<'_>, interner: &Interner) -> String {
    let sections: [(&str, &[AirFunction]); 4] = [
        ("primal graphs", dump.primals),
        ("backward companions", dump.annotated_companions),
        ("forward-saved companions", dump.forward_saved_companions),
        ("callee companions", dump.unannotated_companions),
    ];

    if sections.iter().all(|(_, funcs)| funcs.is_empty()) {
        return "no air functions\n".to_owned();
    }

    let mut callee_names: FxHashMap<DefId, Symbol> = FxHashMap::default();
    for (_, funcs) in &sections {
        for function in *funcs {
            callee_names.insert(function.source, function.name);
        }
    }

    let mut out = String::new();
    let mut first_section = true;
    for (title, funcs) in sections {
        if funcs.is_empty() {
            continue;
        }
        if !first_section {
            out.push('\n');
        }
        first_section = false;
        push_line(&mut out, &format!("; {title}"));
        for function in funcs {
            dump_named_function(&mut out, function, interner, &callee_names);
        }
    }
    out
}

fn dump_named_function(
    out: &mut String,
    function: &AirFunction,
    interner: &Interner,
    callee_names: &FxHashMap<DefId, Symbol>,
) {
    let name = interner.resolve(function.name);
    push_line(
        out,
        &format!(
            "air fn {name} (f{} def#{}) -> ty#{}",
            function.id.0, function.source.0, function.return_ty.0
        ),
    );
    for param in &function.params {
        let param_label = match param.name {
            Some(symbol) => format!("{} def#{}", interner.resolve(symbol), param.source.0),
            None => format!("def#{}", param.source.0),
        };
        push_line(
            out,
            &format!(
                "  param {} ({param_label}) : ty#{}",
                AirNames::value(param.value),
                param.ty.0
            ),
        );
    }
    dump_named_block(out, &function.body, 2, interner, callee_names);
}

fn dump_named_block(
    out: &mut String,
    block: &AirBlock,
    indent: usize,
    interner: &Interner,
    callee_names: &FxHashMap<DefId, Symbol>,
) {
    for binding in &block.bindings {
        dump_named_binding(out, binding, indent, interner, callee_names);
    }
    if let Some(result) = block.result {
        push_line(
            out,
            &format!("{}result {}", " ".repeat(indent), AirNames::value(result)),
        );
    }
}

fn dump_named_binding(
    out: &mut String,
    binding: &AirBinding,
    indent: usize,
    interner: &Interner,
    callee_names: &FxHashMap<DefId, Symbol>,
) {
    let pad = " ".repeat(indent);
    match &binding.expr {
        AirExpr::Block(block) => {
            push_line(
                out,
                &format!(
                    "{pad}{}: ty#{} = block {{",
                    AirNames::value(binding.value),
                    binding.ty.0
                ),
            );
            dump_named_block(out, block, indent + 2, interner, callee_names);
            push_line(out, &format!("{pad}}}"));
        }
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => {
            push_line(
                out,
                &format!(
                    "{pad}{}: ty#{} = if {} {{",
                    AirNames::value(binding.value),
                    binding.ty.0,
                    AirNames::value(*cond)
                ),
            );
            dump_named_block(out, then_block, indent + 2, interner, callee_names);
            if let Some(else_block) = else_block {
                push_line(out, &format!("{pad}}} else {{"));
                dump_named_block(out, else_block, indent + 2, interner, callee_names);
            }
            push_line(out, &format!("{pad}}}"));
        }
        AirExpr::Match { scrutinees, arms } => {
            push_line(
                out,
                &format!(
                    "{pad}{}: ty#{} = match [{}] {{",
                    AirNames::value(binding.value),
                    binding.ty.0,
                    format_values(scrutinees)
                ),
            );
            for (index, arm) in arms.iter().enumerate() {
                let patterns = arm
                    .patterns
                    .iter()
                    .map(|pattern| format_pattern(pattern, interner))
                    .collect::<Vec<_>>()
                    .join(", ");
                push_line(out, &format!("{pad}  arm#{index} [{patterns}] {{"));
                dump_named_block(out, &arm.body, indent + 4, interner, callee_names);
                push_line(out, &format!("{pad}  }}"));
            }
            push_line(out, &format!("{pad}}}"));
        }
        other => {
            push_line(
                out,
                &format!(
                    "{pad}{}: ty#{} = {}",
                    AirNames::value(binding.value),
                    binding.ty.0,
                    named_expr_label(other, interner, callee_names)
                ),
            );
        }
    }
}

fn format_pattern(pattern: &AirPattern, interner: &Interner) -> String {
    match pattern {
        AirPattern::Wildcard => "_".to_owned(),
        AirPattern::Binding(id, name) => format!("{} def#{}", interner.resolve(*name), id.0),
        AirPattern::Alias(id, name, inner) => format!(
            "{} def#{} @ {}",
            interner.resolve(*name),
            id.0,
            format_pattern(inner, interner)
        ),
        AirPattern::Variant(id, fields) => format!(
            "variant def#{}({})",
            id.0,
            fields
                .iter()
                .map(|field| format_pattern(field, interner))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        AirPattern::Literal(literal) => format_literal(literal, interner),
    }
}

fn named_expr_label(
    expr: &AirExpr,
    interner: &Interner,
    callee_names: &FxHashMap<DefId, Symbol>,
) -> String {
    match expr {
        AirExpr::Copy(value) => format!("copy {}", AirNames::value(*value)),
        AirExpr::Literal(literal) => format!("literal {}", format_literal(literal, interner)),
        AirExpr::Unit => "unit".to_owned(),
        AirExpr::ShapeSize { shape, axis } => match axis {
            Some(axis) => format!("shape_size shape#{} axis {axis}", shape.0),
            None => format!("shape_size shape#{}", shape.0),
        },
        AirExpr::Unary { op, operand } => format!("unary {op:?} {}", AirNames::value(*operand)),
        AirExpr::Binary { op, lhs, rhs } => format!(
            "binary {op:?} {} {}",
            AirNames::value(*lhs),
            AirNames::value(*rhs)
        ),
        AirExpr::Field { object, field } => match field {
            AirFieldKey::Name(symbol) => {
                format!(
                    "field {}.{}",
                    AirNames::value(*object),
                    interner.resolve(*symbol)
                )
            }
            AirFieldKey::Position(pos) => format!("field {}.{pos}", AirNames::value(*object)),
        },
        AirExpr::Index { object, index } => format!(
            "index {}[{}]",
            AirNames::value(*object),
            AirNames::value(*index)
        ),
        AirExpr::Range { start, end, step } => match step {
            Some(step) => format!(
                "range {}..{} step {}",
                AirNames::value(*start),
                AirNames::value(*end),
                AirNames::value(*step)
            ),
            None => format!(
                "range {}..{}",
                AirNames::value(*start),
                AirNames::value(*end)
            ),
        },
        AirExpr::Array(values) => format!("array [{}]", format_values(values)),
        AirExpr::Struct { def_id, fields } => {
            format!(
                "struct def#{} {{ {} }}",
                def_id.0,
                format_fields(fields, interner)
            )
        }
        AirExpr::Record { fields } => {
            format!("record {{ {} }}", format_fields(fields, interner))
        }
        AirExpr::Tuple(values) => format!("tuple ({})", format_values(values)),
        AirExpr::Block(_) => "block".to_owned(),
        AirExpr::If { .. } => "if".to_owned(),
        AirExpr::Match { arms, .. } => format!("match {}", arms.len()),
        AirExpr::Call { callee, args } => {
            let target = match callee_names.get(callee) {
                Some(symbol) => format!("{} (def#{})", interner.resolve(*symbol), callee.0),
                None => format!("def#{}", callee.0),
            };
            format!("call {target}({})", format_values(args))
        }
        AirExpr::RoutedContraction { args, .. } => {
            format!("tensor.routed_contraction({})", format_values(args))
        }
        AirExpr::ScaledContraction { contract, args } => {
            format!(
                "tensor.scaled_contraction {:?}({})",
                contract.orientation,
                format_values(args)
            )
        }
        AirExpr::TensorOp { op, args } => {
            format!(
                "tensor.{}{}({})",
                tensor_op_name(*op),
                tensor_op_attributes(*op),
                format_values(args)
            )
        }
        AirExpr::Materialize { width, value } => {
            format!(
                "materialize {} {}",
                width.faber_marker(),
                AirNames::value(*value)
            )
        }
    }
}

fn tensor_op_attributes(op: AirTensorOp) -> String {
    match op {
        AirTensorOp::Permute(map) => format!("[map={:?}]", map.as_slice()),
        AirTensorOp::Concat { axis } => format!("[axis={axis}]"),
        AirTensorOp::SliceAxis { axis, index } => format!("[axis={axis}, index={index}]"),
        AirTensorOp::LogSumExp { axis }
        | AirTensorOp::LogSumExpVjp { axis }
        | AirTensorOp::SumAxis { axis } => format!("[axis={axis}]"),
        AirTensorOp::LayerNorm {
            axis,
            epsilon_bits,
            has_gamma,
            has_beta,
        } => {
            format!(
                "[axis={axis}, epsilon_bits={epsilon_bits}, has_gamma={has_gamma}, has_beta={has_beta}]"
            )
        }
        AirTensorOp::RmsNorm { axis, epsilon_bits } => {
            format!("[axis={axis}, epsilon_bits={epsilon_bits:?}]")
        }
        AirTensorOp::Rope { pos, dim } => format!("[pos={pos}, dim={dim}]"),
        AirTensorOp::BatchedAttention {
            policy,
            kv_heads,
            q_per_kv,
            seq,
            head_dim,
            hidden,
        } => {
            format!(
                "[policy={policy:?}, kv_heads={kv_heads}, q_per_kv={q_per_kv}, seq={seq}, head_dim={head_dim}, hidden={hidden}]"
            )
        }
        AirTensorOp::IndexedGather { axis } => format!("[axis={axis}]"),
        AirTensorOp::IndexedScatter { axis, policy } => format!("[axis={axis}, policy={policy:?}]"),
        AirTensorOp::Scan { combine } => format!("[combine=def#{}]", combine.0),
        AirTensorOp::Cast
        | AirTensorOp::Add
        | AirTensorOp::Sub
        | AirTensorOp::Mul
        | AirTensorOp::Div
        | AirTensorOp::Neg
        | AirTensorOp::Abs
        | AirTensorOp::Round
        | AirTensorOp::Sum
        | AirTensorOp::Mean
        | AirTensorOp::Max
        | AirTensorOp::Min
        | AirTensorOp::MatMul
        | AirTensorOp::Transpose
        | AirTensorOp::Fill
        | AirTensorOp::Expand
        | AirTensorOp::Reshape
        | AirTensorOp::Exp
        | AirTensorOp::Log
        | AirTensorOp::Relu
        | AirTensorOp::Sqrt
        | AirTensorOp::Gelu
        | AirTensorOp::Tanh
        | AirTensorOp::Softmax
        | AirTensorOp::CrossEntropy
        | AirTensorOp::CrossEntropyInteger
        | AirTensorOp::CrossEntropyIntegerVjp
        | AirTensorOp::Lt
        | AirTensorOp::Gt
        | AirTensorOp::LtEq
        | AirTensorOp::GtEq
        | AirTensorOp::Eq
        | AirTensorOp::NotEq
        | AirTensorOp::And
        | AirTensorOp::Or
        | AirTensorOp::Not
        | AirTensorOp::Select
        | AirTensorOp::Gather
        | AirTensorOp::ScatterAdd
        | AirTensorOp::Detach => String::new(),
    }
}

fn format_values(values: &[AirValueId]) -> String {
    values
        .iter()
        .map(|value| AirNames::value(*value))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_fields(fields: &[AirStructField], interner: &Interner) -> String {
    fields
        .iter()
        .map(|field| {
            format!(
                "{}: {}",
                interner.resolve(field.name),
                AirNames::value(field.value)
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_literal(literal: &AirLiteral, interner: &Interner) -> String {
    match literal {
        AirLiteral::Int(value) => value.to_string(),
        AirLiteral::Float(value) => format!("{value:?}"),
        AirLiteral::ExactDec(text) => format!("exact_dec({:?})", interner.resolve(*text)),
        AirLiteral::SymConst(symbol) => format!("sym_const({})", symbol.name()),
        AirLiteral::String(symbol) => format!("{:?}", interner.resolve(*symbol)),
        AirLiteral::Ascii(symbol) => format!("ascii({:?})", interner.resolve(*symbol)),
        AirLiteral::Bytes(symbol) => format!("bytes({:?})", interner.resolve(*symbol)),
        AirLiteral::Regex { pattern, flags } => match flags {
            Some(flags) => format!(
                "/{}/{}",
                interner.resolve(*pattern),
                interner.resolve(*flags)
            ),
            None => format!("/{}/", interner.resolve(*pattern)),
        },
        AirLiteral::Bool(value) => value.to_string(),
        AirLiteral::Nil => "nil".to_owned(),
    }
}

/// Append one line of text to `out`.
fn push_line(out: &mut String, line: &str) {
    out.push_str(line);
    out.push('\n');
}

#[must_use]
pub fn dump_program(program: &AirProgram) -> String {
    let mut out = String::new();
    for function in &program.functions {
        dump_function(&mut out, function);
    }
    out
}

fn dump_function(out: &mut String, function: &AirFunction) {
    push_line(
        out,
        &format!(
            "air fn f{} def#{} -> ty#{}",
            function.id.0, function.source.0, function.return_ty.0
        ),
    );
    for param in &function.params {
        push_line(
            out,
            &format!(
                "  param {} def#{} ty#{}",
                AirNames::value(param.value),
                param.source.0,
                param.ty.0
            ),
        );
    }
    dump_block(out, &function.body, 2);
}

fn dump_block(out: &mut String, block: &AirBlock, indent: usize) {
    for binding in &block.bindings {
        dump_binding(out, binding, indent);
    }
    if let Some(result) = block.result {
        push_line(
            out,
            &format!("{}result {}", " ".repeat(indent), AirNames::value(result)),
        );
    }
}

fn dump_binding(out: &mut String, binding: &AirBinding, indent: usize) {
    push_line(
        out,
        &format!(
            "{}{}: ty#{} = {}",
            " ".repeat(indent),
            AirNames::value(binding.value),
            binding.ty.0,
            expr_label(&binding.expr)
        ),
    );
}

fn expr_label(expr: &AirExpr) -> String {
    match expr {
        AirExpr::Copy(value) => format!("copy {}", AirNames::value(*value)),
        AirExpr::Literal(_) => "literal".to_owned(),
        AirExpr::Unit => "vacua".to_owned(),
        AirExpr::ShapeSize { shape, axis } => {
            format!("shape_size shape#{} axis {axis:?}", shape.0)
        }
        AirExpr::Unary { operand, .. } => format!("unary {}", AirNames::value(*operand)),
        AirExpr::Binary { lhs, rhs, .. } => {
            format!("binary {} {}", AirNames::value(*lhs), AirNames::value(*rhs))
        }
        AirExpr::Field { object, .. } => format!("field {}", AirNames::value(*object)),
        AirExpr::Index { object, index } => format!(
            "index {} {}",
            AirNames::value(*object),
            AirNames::value(*index)
        ),
        AirExpr::Range { start, end, .. } => format!(
            "range {} {}",
            AirNames::value(*start),
            AirNames::value(*end)
        ),
        AirExpr::Array(values) => format!("array {}", values.len()),
        AirExpr::Struct { fields, .. } => format!("struct {}", fields.len()),
        AirExpr::Record { fields } => format!("record {}", fields.len()),
        AirExpr::Tuple(values) => format!("tuple {}", values.len()),
        AirExpr::Block(_) => "block".to_owned(),
        AirExpr::If { .. } => "if".to_owned(),
        AirExpr::Match { arms, .. } => format!("match {}", arms.len()),
        AirExpr::Call { callee, args } => format!("call def#{} {}", callee.0, args.len()),
        AirExpr::RoutedContraction { args, .. } => format!("tensor.routed_contraction {args:?}"),
        AirExpr::ScaledContraction { contract, args } => {
            format!(
                "tensor.scaled_contraction {:?} {args:?}",
                contract.orientation
            )
        }
        AirExpr::TensorOp { op, args } => format!("tensor.{} {}", tensor_op_name(*op), args.len()),
        AirExpr::Materialize { width, value } => {
            format!(
                "materialize {} {}",
                width.faber_marker(),
                AirNames::value(*value)
            )
        }
    }
}

fn tensor_op_name(op: AirTensorOp) -> &'static str {
    op.method_name()
}

#[cfg(test)]
#[path = "dump_test.rs"]
mod tests;
