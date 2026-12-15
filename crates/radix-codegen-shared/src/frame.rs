//! Text-only structured-control frames for source emitters.
//!
//! Callers supply rendered conditions, declarations, expressions, and statement
//! lines. This module composes them into owned strings or line vectors; it does
//! not walk MIR/HIR, compute conditions, check types, or choose backend syntax.
//! `ident` owns the bounded candidate-name policy used by the two naming helpers.
//!
//! `indent` is one indentation unit, not an absolute depth. Outer statements are
//! one unit deep and body statements normally two. Unless an item says otherwise,
//! line arrays arrive already indented, declarations include their terminators,
//! and output callbacks return complete unindented statements. Conditions gain
//! parentheses even when already parenthesized. Results have no final newline.
//!
//! Inputs are trusted target text: malformed syntax or an empty switch case set
//! is not diagnosed. Callbacks run during text construction, not at program
//! runtime, and their effects or panics belong to the caller. Apart from those
//! callbacks, helpers only allocate text and perform no I/O or shared mutation.

use std::fmt::Write as _;

use crate::ident::{
    SCALAR_LOOP_CANDIDATES, SCALAR_LOOP_FALLBACK, VALUE_JOIN_CANDIDATES, VALUE_JOIN_FALLBACK,
    unclaimed_name,
};

/// Select a value-join local using [`unclaimed_name`]'s exact-string rule.
///
/// Falls back to `VALUE_JOIN_FALLBACK` without checking it; the caller must keep
/// that name free. No name is reserved and compound index expressions are not parsed.
#[must_use]
pub fn value_join_name(param_name: &str, output_buffer: &str, index_expr: &str) -> &'static str {
    unclaimed_name(
        VALUE_JOIN_CANDIDATES,
        param_name,
        output_buffer,
        index_expr,
        VALUE_JOIN_FALLBACK,
    )
}

/// Select a scalar-loop local using [`unclaimed_name`]'s exact-string rule.
///
/// Falls back to `SCALAR_LOOP_FALLBACK` without checking it; the caller must keep
/// that name free. Repeated calls with the same inputs return the same name.
#[must_use]
pub fn scalar_loop_name(param_name: &str, output_buffer: &str, index_expr: &str) -> &'static str {
    unclaimed_name(
        SCALAR_LOOP_CANDIDATES,
        param_name,
        output_buffer,
        index_expr,
        SCALAR_LOOP_FALLBACK,
    )
}

/// One `if`/`else if` arm of a switch chain whose body is statement lines
/// (the indexed-switch frame).
pub struct SwitchArmLines {
    /// The arm condition, rendered and parenthesized by the backend.
    pub condition: String,
    /// Statement lines already indented for the arm body; empty means an empty body.
    pub lines: Vec<String>,
}

/// One `if`/`else if` arm of a switch chain whose body is a single output
/// store (the scalar-switch frame).
pub struct SwitchArmStore {
    /// The arm condition, rendered and parenthesized by the backend.
    pub condition: String,
    /// Rendered expression passed verbatim to the output-store callback.
    pub expr: String,
}

/// Render an if/else whose arms each store one expression.
///
/// `output_assign` is called once for `then_expr`, then once for `else_expr`.
/// It must return a complete statement without indentation; each is placed two
/// units deep. The returned frame starts one unit deep and has no final newline.
#[must_use]
pub fn if_else_store(
    condition: &str,
    then_expr: &str,
    else_expr: &str,
    indent: &str,
    output_assign: impl Fn(&str) -> String,
) -> String {
    let then_line = output_assign(then_expr);
    let else_line = output_assign(else_expr);
    format!(
        "{indent}if ({condition}) {{\n{indent}{indent}{then_line}\n{indent}}} else {{\n{indent}{indent}{else_line}\n{indent}}}"
    )
}

/// Render an if/else around already-indented arm lines.
///
/// Both line arrays are joined verbatim with newlines, including empty arrays.
/// Only frame headers and closing braces gain the supplied outer indent.
#[must_use]
pub fn if_else_lines(
    condition: &str,
    then_lines: &[String],
    else_lines: &[String],
    indent: &str,
) -> String {
    let then_text = then_lines.join("\n");
    let else_text = else_lines.join("\n");
    format!("{indent}if ({condition}) {{\n{then_text}\n{indent}}} else {{\n{else_text}\n{indent}}}")
}

/// Render an ordered conditional chain with statement bodies and a default arm.
///
/// `cases` must be nonempty; otherwise the result begins with a standalone
/// `else`, with no error returned. All body lines must already be indented;
/// empty bodies are retained. Case order and the default body are preserved.
#[must_use]
pub fn indexed_switch(cases: &[SwitchArmLines], default_lines: &[String], indent: &str) -> String {
    let mut rendered = String::new();
    // Retain the separator space in addition to each arm's outer indentation;
    // changing this would change the frame's established text shape.
    for (index, case) in cases.iter().enumerate() {
        let prefix = if index == 0 { "if" } else { "else if" };
        if !rendered.is_empty() {
            rendered.push(' ');
        }
        write!(
            rendered,
            "{indent}{prefix} ({}) {{\n{}\n{indent}}}",
            case.condition,
            case.lines.join("\n")
        )
        .ok();
    }
    write!(
        rendered,
        " else {{\n{}\n{indent}}}",
        default_lines.join("\n")
    )
    .ok();
    rendered
}

/// Render an ordered conditional chain with one output store per arm.
///
/// Requires nonempty `cases`; empty input produces a standalone `else` rather
/// than an error. The callback is called for every case in order, then the
/// default, and must return complete unindented store statements. These are
/// indented two units; only one arm executes in the generated program.
#[must_use]
pub fn scalar_switch(
    cases: &[SwitchArmStore],
    default_expr: &str,
    indent: &str,
    output_assign: impl Fn(&str) -> String,
) -> String {
    let mut rendered = String::new();
    // Retain the separator space in addition to each arm's outer indentation;
    // changing this would change the frame's established text shape.
    for (index, case) in cases.iter().enumerate() {
        let prefix = if index == 0 { "if" } else { "else if" };
        if !rendered.is_empty() {
            rendered.push(' ');
        }
        let store_line = output_assign(&case.expr);
        write!(
            rendered,
            "{indent}{prefix} ({}) {{\n{indent}{indent}{store_line}\n{indent}}}",
            case.condition
        )
        .ok();
    }
    let default_line = output_assign(default_expr);
    write!(
        rendered,
        " else {{\n{indent}{indent}{default_line}\n{indent}}}"
    )
    .ok();
    rendered
}

/// Render an unconditional WGSL-style `loop` block.
///
/// `body_lines` are already indented. `indent` is the indentation of the loop
/// frame itself. The result has no final newline.
#[must_use]
pub fn loop_lines(body_lines: &[String], indent: &str) -> String {
    format!("{indent}loop {{\n{}\n{indent}}}", body_lines.join("\n"))
}

/// Render a declaration, while loop, and optional post-loop output store.
///
/// `declaration` is an unindented complete declaration; `body_lines` are already
/// indented and may be empty. `exit_expr == None` omits the store and never calls
/// `output_assign`. Otherwise it is called once for a complete unindented store
/// statement placed one unit deep after the loop. No condition is evaluated here.
#[must_use]
pub fn while_loop(
    declaration: &str,
    condition: &str,
    body_lines: &[String],
    exit_expr: Option<&str>,
    indent: &str,
    output_assign: impl Fn(&str) -> String,
) -> String {
    let body_text = body_lines.join("\n");
    let mut rendered =
        format!("{indent}{declaration}\n{indent}while ({condition}) {{\n{body_text}\n{indent}}}");
    if let Some(exit_expr) = exit_expr {
        let exit_line = output_assign(exit_expr);
        write!(rendered, "\n{indent}{exit_line}").ok();
    }
    rendered
}

/// Declare a join local, assign it in each branch, then emit one output store.
///
/// `declaration` must declare the supplied `join_name` without indentation and
/// include its terminator. Both arm expressions are rendered verbatim. The
/// callback receives `join_name` once and returns a complete unindented store;
/// this places the final store after the join rather than duplicating it.
#[must_use]
pub fn value_join(
    declaration: &str,
    join_name: &str,
    condition: &str,
    then_expr: &str,
    else_expr: &str,
    indent: &str,
    output_assign: impl Fn(&str) -> String,
) -> String {
    let store_line = output_assign(join_name);
    format!(
        "{indent}{declaration}\n{indent}if ({condition}) {{\n{indent}{indent}{join_name} = {then_expr};\n{indent}}} else {{\n{indent}{indent}{join_name} = {else_expr};\n{indent}}}\n{indent}{store_line}"
    )
}

/// Build body lines for a guarded control transfer followed by continuation.
///
/// `keyword` must be valid target control text such as `break` or `continue`;
/// a semicolon is appended without validation. The guard is two units deep.
/// Already-indented continuation lines follow verbatim, even if empty.
#[must_use]
pub fn loop_control_body_lines(
    condition: &str,
    keyword: &str,
    continuation_lines: &[String],
    indent: &str,
) -> Vec<String> {
    let mut lines = vec![
        format!("{indent}{indent}if ({condition}) {{"),
        format!("{indent}{indent}{indent}{keyword};"),
        format!("{indent}{indent}}}"),
    ];
    lines.extend_from_slice(continuation_lines);
    lines
}

/// Build body lines for a nested branch followed by an unconditional continuation.
///
/// The guard is two units deep; every supplied `then_lines` entry gains one
/// indent unit on top of its existing indentation. Continuation lines are
/// appended unchanged. Empty line arrays still retain the branch frame.
#[must_use]
pub fn nested_branch_body_lines(
    condition: &str,
    then_lines: &[String],
    continuation_lines: &[String],
    indent: &str,
) -> Vec<String> {
    let mut lines = vec![format!("{indent}{indent}if ({condition}) {{")];
    lines.extend(then_lines.iter().map(|line| format!("{indent}{line}")));
    lines.push(format!("{indent}{indent}}}"));
    lines.extend_from_slice(continuation_lines);
    lines
}

/// Build a nested branch with a guarded control transfer and update lines.
///
/// The outer guard is two units deep, the inner guard three, and the keyword
/// four. A semicolon is appended to the unvalidated `keyword`. Update lines gain
/// one unit of indentation inside the outer arm; continuation lines follow it
/// unchanged. Empty line arrays do not remove either guard.
#[must_use]
pub fn nested_control_body_lines(
    outer_condition: &str,
    inner_condition: &str,
    keyword: &str,
    nested_update_lines: &[String],
    continuation_lines: &[String],
    indent: &str,
) -> Vec<String> {
    let mut lines = vec![
        format!("{indent}{indent}if ({outer_condition}) {{"),
        format!("{indent}{indent}{indent}if ({inner_condition}) {{"),
        format!("{indent}{indent}{indent}{indent}{keyword};"),
        format!("{indent}{indent}{indent}}}"),
    ];
    lines.extend(
        nested_update_lines
            .iter()
            .map(|line| format!("{indent}{line}")),
    );
    lines.push(format!("{indent}{indent}}}"));
    lines.extend_from_slice(continuation_lines);
    lines
}

/// Render `{loop_name} = {expr};` at two indent units, without a newline.
///
/// Both strings must already be valid target text; no escaping is performed.
#[must_use]
pub fn loop_local_assign(loop_name: &str, expr: &str, indent: &str) -> String {
    format!("{indent}{indent}{loop_name} = {expr};")
}

/// The indent of statements inside a loop or arm body (two indent units),
/// for backends rendering their own output-assign lines through the frame
/// builders' callback seam.
#[must_use]
pub fn body_indent(indent: &str) -> String {
    format!("{indent}{indent}")
}

#[cfg(test)]
#[path = "frame_test.rs"]
mod tests;
