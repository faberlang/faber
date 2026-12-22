//! Emission for a concrete field walk (`itera ex <subject> apud [name] sit value`).
//!
//! Typecheck unrolls the walk into one checked step per immediate instance
//! field, each binding `name` as the field's spelling text and `value` as that
//! field's own concrete value, so emission needs no union or erased carrier.
//! The subject is evaluated once, then each step's body runs in its own branch:
//! a step loop carries `perge` to the next step and `rumpe` to the shared exit,
//! the same targets the MIR lowering gives them.
//!
//! A zero-field walk keeps its body unexecuted but still evaluates the subject
//! once. Step order comes from typecheck for determinism only; no field order
//! is promised to a program.

use crate::module::TsCodegen;
use crate::stmt;
use crate::text_literal::ts_string_literal;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirExpression, HirExpressionKind, HirFieldStep, HirId};

/// Emit a field walk in statement position: a scoped block holding the subject
/// temporary and the step loop, so `redde`, `perge` and `rumpe` in a step body
/// keep their enclosing-function and enclosing-loop targets natively.
pub(crate) fn write_itera_campi_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::ForFields {
        source,
        name_binding,
        value_binding,
        steps,
        ..
    } = &expr.kind
    else {
        return Ok(());
    };
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_walk(
            codegen,
            expr.id,
            source,
            *name_binding,
            *value_binding,
            steps,
            writer,
        );
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// Emit a field walk in expression position as an IIFE, matching the other
/// statement-shaped expressions. A `redde` in a step body would leave the
/// IIFE rather than the enclosing function, so it is refused here; the
/// statement emitter handles it natively.
pub(crate) fn write_itera_campi_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::ForFields {
        source,
        name_binding,
        value_binding,
        steps,
        ..
    } = &expr.kind
    else {
        return Ok(());
    };
    if super::expr_suspends(source, codegen)
        || steps
            .iter()
            .any(|step| super::expr_suspends_in_block(&step.body, codegen))
    {
        return Err(stmt::block_value_control_flow_refusal());
    }
    if steps
        .iter()
        .any(|step| stmt::block_contains_return_outside_closure(&step.body))
    {
        return Err(stmt::block_value_control_flow_refusal());
    }
    writer.writeln("(() => {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_walk(
            codegen,
            expr.id,
            source,
            *name_binding,
            *value_binding,
            steps,
            writer,
        );
    });
    result?;
    writer.write("})()");
    Ok(())
}

/// The walk itself: one subject evaluation, then one branch per checked step.
fn write_walk(
    codegen: &TsCodegen<'_>,
    expr_id: HirId,
    source: &HirExpression,
    name_binding: radix_hir::DefId,
    value_binding: radix_hir::DefId,
    steps: &[HirFieldStep],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: `void` evaluates a source spelled as an object literal (side effects
    // included) without letting it parse as a block, and a zero-field walk has
    // no branch to run.
    if steps.is_empty() {
        writer.write("void (");
        super::generate_expr(codegen, source, writer)?;
        writer.writeln(");");
        return Ok(());
    }
    let subject = codegen.temp_name('u', expr_id.0);
    let index = codegen.temp_name('w', expr_id.0);
    let name_ident = codegen.resolve_def(name_binding).to_owned();
    let value_ident = codegen.resolve_def(value_binding).to_owned();

    writer.write("const ");
    writer.write(&subject);
    writer.write(" = ");
    super::generate_expr(codegen, source, writer)?;
    writer.writeln(";");
    writer.writeln(&format!(
        "for (let {index} = 0; {index} < {}; {index}++) {{",
        steps.len()
    ));
    let mut result = Ok(());
    writer.indented(|writer| {
        for (step_index, step) in steps.iter().enumerate() {
            writer.ensure_line_start();
            let open = if step_index == 0 { "if" } else { "} else if" };
            writer.writeln(&format!("{open} ({index} === {step_index}) {{"));
            writer.indented(|writer| {
                writer.writeln(&format!(
                    "const {name_ident} = {};",
                    ts_string_literal(codegen.resolve_symbol(step.name))
                ));
                writer.writeln(&format!(
                    "const {value_ident} = {subject}.{};",
                    codegen.resolve_symbol(step.name)
                ));
                if let Err(err) = stmt::generate_loop_block(codegen, &step.body, false, writer) {
                    result = Err(err);
                }
            });
            if result.is_err() {
                return;
            }
        }
        writer.ensure_line_start();
        writer.writeln("}");
    });
    result?;
    writer.writeln("}");
    Ok(())
}
