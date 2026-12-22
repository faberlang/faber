//! Closures: a pure-expression body is a `lambda`, anything with statements or
//! a write to a captured variable is a hoisted `def`.
//!
//! Faber captures a variable by reference where it is ever rebound and a
//! `const` binding (a loop variable included) per iteration. Python closes over
//! the variable, so a captured name that no code ever rebinds is bound at
//! definition through a keyword-only default; a rebound one is read live, and
//! a write to it from the closure is declared `nonlocal` (or `global` for a
//! name the entry block binds at module level). A rebound loop binder is both:
//! the capture is a per-iteration cell owned by a closure factory.

use crate::PythonCodegen;
use crate::error::not_yet;
use crate::expr::{generate_expr, is_statement_form};
use crate::stmt::generate_block;
use handroll::FxHashSet;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirModule, HirParam, HirStatement,
    HirStatementKind,
};

/// Module-wide facts the capture analysis reads.
#[derive(Default)]
pub(crate) struct ClosureFacts {
    /// Local variables, parameters and loop bindings (not items).
    pub locals: FxHashSet<DefId>,
    /// Names some code rebinds after their declaration.
    pub assigned: FxHashSet<DefId>,
    pub loop_bindings: FxHashSet<DefId>,
    /// Names the entry block binds at module level.
    pub entry_bound: FxHashSet<DefId>,
}

/// The root variable of an assignment target, if the target is a plain name.
fn target_def(target: &HirExpression) -> Option<DefId> {
    match target.kind {
        HirExpressionKind::Path(def_id) => Some(def_id),
        _ => None,
    }
}

/// A `mut` call argument copies the callee's result back to its source binding.
fn note_mut_args(args: &[radix_hir::HirCallArg], assigned: &mut FxHashSet<DefId>) {
    for arg in args {
        if arg.marker == Some(radix_hir::HirArgMarker::Mut)
            && let Some(def_id) = target_def(&arg.expr)
        {
            assigned.insert(def_id);
        }
    }
}

fn note_rebinding(expr: &HirExpression, assigned: &mut FxHashSet<DefId>) {
    match &expr.kind {
        HirExpressionKind::Assign(target, _)
        | HirExpressionKind::ConversionAssign { target, .. }
        | HirExpressionKind::CopyInto { target, .. } => {
            if let Some(def_id) = target_def(target) {
                assigned.insert(def_id);
            }
        }
        HirExpressionKind::Call(_, _, args, _)
        | HirExpressionKind::MethodCall(_, _, _, args, _) => {
            note_mut_args(args, assigned);
        }
        _ => {}
    }
}

#[derive(Default)]
struct Scan {
    defs: FxHashSet<DefId>,
    assigned: FxHashSet<DefId>,
    loop_bindings: FxHashSet<DefId>,
}

impl HirVisitor for Scan {
    fn visit_def(&mut self, def_id: DefId, _name: radix_lexer::Symbol) {
        self.defs.insert(def_id);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind
            && let Some(def_id) = target_def(&inc_dec.target)
        {
            self.assigned.insert(def_id);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        note_rebinding(expr, &mut self.assigned);
        match &expr.kind {
            HirExpressionKind::For {
                binding,
                coordinates,
                ..
            } => {
                self.loop_bindings.insert(*binding);
                self.loop_bindings
                    .extend(coordinates.iter().map(|(id, _)| *id));
            }
            HirExpressionKind::ForLockstep {
                bindings,
                coordinates,
                ..
            } => {
                self.loop_bindings
                    .extend(bindings.iter().chain(coordinates).map(|(id, _)| *id));
            }
            HirExpressionKind::ForRange { bindings, .. } => {
                self.loop_bindings
                    .extend(bindings.iter().map(|(id, _)| *id));
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

pub(crate) fn collect_facts(hir: &HirModule) -> ClosureFacts {
    let mut items = FxHashSet::default();
    for item in &hir.items {
        items.insert(item.def_id);
        match &item.kind {
            radix_hir::HirItemKind::Struct(strukt) => {
                items.extend(strukt.methods.iter().map(|method| method.def_id));
                items.extend(strukt.fields.iter().map(|field| field.def_id));
            }
            radix_hir::HirItemKind::Enum(enum_item) => {
                items.extend(enum_item.variants.iter().map(|variant| variant.def_id));
            }
            radix_hir::HirItemKind::Interface(interface) => {
                items.extend(interface.methods.iter().map(|method| method.def_id));
            }
            _ => {}
        }
    }
    let mut scan = Scan::default();
    radix_hir::visit::walk_program(&mut scan, hir);
    // Every entry block (sync, async, and CLI) executes inside `_faber_main`,
    // so entry-bound variables are function locals captured with `nonlocal`.
    ClosureFacts {
        locals: scan.defs.difference(&items).copied().collect(),
        assigned: scan.assigned,
        loop_bindings: scan.loop_bindings,
        entry_bound: FxHashSet::default(),
    }
}

/// What a closure takes from its surroundings.
#[derive(Default)]
struct Captures {
    /// Captured names no code rebinds: bound at definition.
    by_value: Vec<DefId>,
    /// Captured names the closure itself rebinds.
    written: Vec<DefId>,
}

#[derive(Default)]
struct Uses {
    used: Vec<DefId>,
    bound: FxHashSet<DefId>,
    written: FxHashSet<DefId>,
}

impl HirVisitor for Uses {
    fn visit_def(&mut self, def_id: DefId, _name: radix_lexer::Symbol) {
        self.bound.insert(def_id);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind
            && let Some(def_id) = target_def(&inc_dec.target)
        {
            self.written.insert(def_id);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = expr.kind
            && !self.used.contains(&def_id)
        {
            self.used.push(def_id);
        }
        note_rebinding(expr, &mut self.written);
        walk_expr(self, expr);
    }
}

fn analyze(codegen: &PythonCodegen<'_>, params: &[HirParam], body: &HirExpression) -> Captures {
    let mut uses = Uses::default();
    for param in params {
        uses.bound.insert(param.def_id);
    }
    uses.visit_expr(body);
    let facts = codegen.closure_facts();
    let mut captures = Captures::default();
    for def_id in &uses.used {
        if uses.bound.contains(def_id) || !facts.locals.contains(def_id) {
            continue;
        }
        if uses.written.contains(def_id) {
            captures.written.push(*def_id);
        }
        if facts.loop_bindings.contains(def_id) || !facts.assigned.contains(def_id) {
            captures.by_value.push(*def_id);
        }
    }
    captures
}

/// Emit `nonlocal` / `global` declarations for enclosing bindings written by
/// `expr` (used by hoisted helpers such as carried reductions).
pub(crate) fn write_captured_write_decls(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    extra_bound: &[DefId],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut uses = Uses::default();
    for def_id in extra_bound {
        uses.bound.insert(*def_id);
    }
    uses.visit_expr(expr);
    write_uses_write_decls(codegen, &uses, writer)
}

/// Emit `nonlocal` / `global` declarations for enclosing bindings written by
/// `block` (used by nested carried step helpers).
pub(crate) fn write_captured_block_write_decls(
    codegen: &PythonCodegen<'_>,
    block: &HirBlock,
    extra_bound: &[DefId],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut uses = Uses::default();
    for def_id in extra_bound {
        uses.bound.insert(*def_id);
    }
    uses.visit_block(block);
    write_uses_write_decls(codegen, &uses, writer)
}

fn write_uses_write_decls(
    codegen: &PythonCodegen<'_>,
    uses: &Uses,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let facts = codegen.closure_facts();
    for def_id in &uses.used {
        if uses.bound.contains(def_id)
            || !facts.locals.contains(def_id)
            || !uses.written.contains(def_id)
        {
            continue;
        }
        let keyword = if facts.entry_bound.contains(def_id) {
            "global"
        } else {
            "nonlocal"
        };
        writer.writeln(&format!("{keyword} {}", codegen.resolve_def(*def_id)?));
    }
    Ok(())
}

/// Whether a closure must be a hoisted `def` rather than a `lambda`.
pub(crate) fn needs_def(
    codegen: &PythonCodegen<'_>,
    params: &[HirParam],
    body: &HirExpression,
) -> bool {
    matches!(body.kind, HirExpressionKind::Block(_))
        || is_statement_form(body)
        || contains_carried_reduce(body)
        || params.iter().any(is_mut_param)
        || !analyze(codegen, params, body).written.is_empty()
}

fn contains_carried_reduce(expr: &HirExpression) -> bool {
    struct Finder(bool);
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.0 || matches!(expr.kind, HirExpressionKind::CarriedReduce { .. }) {
                self.0 = true;
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut finder = Finder(false);
    finder.visit_expr(expr);
    finder.0
}

/// A `mut` parameter is a mutable reference: it arrives in a one-element box
/// the body copies out of and every assignment syncs back into, exactly as a
/// declared function's does, so the closure needs a statement body.
fn is_mut_param(param: &HirParam) -> bool {
    param.mode == radix_hir::HirParamMode::Mut
}

/// The box variable a `mut` closure parameter arrives in.
fn box_name(codegen: &PythonCodegen<'_>, param: &HirParam) -> Result<String, CodegenError> {
    Ok(format!(
        "__faber_box_{}",
        codegen.resolve_def(param.def_id)?
    ))
}

fn reject_params(params: &[HirParam]) -> Result<(), CodegenError> {
    if params
        .iter()
        .any(|param| param.optional || param.default.is_some())
    {
        return Err(not_yet("clausura", "closure parameter with a default"));
    }
    Ok(())
}

fn write_params(
    codegen: &PythonCodegen<'_>,
    params: &[HirParam],
    captures: &Captures,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (index, param) in params.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        if is_mut_param(param) {
            writer.write(&box_name(codegen, param)?);
        } else {
            writer.write(codegen.resolve_def(param.def_id)?);
        }
    }
    if !captures.by_value.is_empty() {
        if !params.is_empty() {
            writer.write(", ");
        }
        writer.write("*");
        for def_id in &captures.by_value {
            let name = codegen.resolve_def(*def_id)?;
            writer.write(&format!(", {name}={name}"));
        }
    }
    Ok(())
}

/// Emit an expression-bodied closure as a `lambda`.
pub(crate) fn generate_lambda(
    codegen: &PythonCodegen<'_>,
    params: &[HirParam],
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    reject_params(params)?;
    let captures = analyze(codegen, params, body);
    writer.write("(lambda");
    if !params.is_empty() || !captures.by_value.is_empty() {
        writer.write(" ");
    }
    write_params(codegen, params, &captures, writer)?;
    writer.write(": ");
    generate_expr(codegen, body, writer)?;
    writer.write(")");
    Ok(())
}

/// The name a hoisted closure takes.
pub(crate) fn def_name(id: radix_hir::HirId) -> String {
    format!("__cl{}", id.0)
}

/// The closures of one statement that need a `def`: blocks are separate
/// statements (hoisted when they are emitted) and are not entered.
struct Hoist<'c, 'a> {
    codegen: &'c PythonCodegen<'a>,
    found: Vec<HirExpression>,
    sort_keys: Vec<HirExpression>,
    carried_reduces: Vec<HirExpression>,
}

impl HirVisitor for Hoist<'_, '_> {
    fn visit_block(&mut self, _block: &HirBlock) {}

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Closure(params, _, _, body) = &expr.kind {
            if needs_def(self.codegen, params, body) {
                self.found.push(expr.clone());
            }
            return;
        }
        if matches!(expr.kind, HirExpressionKind::CarriedReduce { .. }) {
            self.carried_reduces.push(expr.clone());
            return;
        }
        if let HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        } = &expr.kind
            && then_block.statements.is_empty()
            && else_block.statements.is_empty()
            && let (Some(then_expr), Some(else_expr)) =
                (then_block.expr.as_deref(), else_block.expr.as_deref())
        {
            self.visit_expr(cond);
            self.visit_expr(then_expr);
            self.visit_expr(else_expr);
            return;
        }
        if crate::sort::needs_hoisted_key(expr) {
            self.sort_keys.push(expr.clone());
            if let HirExpressionKind::Sort { source, .. } = &expr.kind {
                self.visit_expr(source);
            }
            return;
        }
        walk_expr(self, expr);
    }
}

/// Hoist every closure in `exprs` that needs a `def`: its definition is written
/// before the statement that uses it, and the expression then names it.
pub(crate) fn hoist<'e>(
    codegen: &PythonCodegen<'_>,
    exprs: impl IntoIterator<Item = &'e HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut hoist = Hoist {
        codegen,
        found: Vec::new(),
        sort_keys: Vec::new(),
        carried_reduces: Vec::new(),
    };
    for expr in exprs {
        hoist.visit_expr(expr);
    }
    for closure in hoist.found {
        let HirExpressionKind::Closure(params, ret, _, body) = &closure.kind else {
            continue;
        };
        reject_params(params)?;
        let captures = analyze(codegen, params, body);
        let snapshots: Vec<_> = captures
            .written
            .iter()
            .filter(|id| captures.by_value.contains(id))
            .collect();
        if !snapshots.is_empty() {
            writer.write(&format!("def __faber_capture_{}(", closure.id.0));
            for (index, id) in snapshots.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                writer.write(codegen.resolve_def(**id)?);
            }
            writer.writeln("):");
            writer.indent();
        }
        let mut inner_captures = Captures {
            by_value: captures.by_value.clone(),
            written: captures.written.clone(),
        };
        inner_captures
            .by_value
            .retain(|id| !snapshots.contains(&id));
        writer.write(&format!("def {}(", def_name(closure.id)));
        write_params(codegen, params, &inner_captures, writer)?;
        writer.writeln("):");
        writer.indent();
        // A hoisted closure body starts fresh: it does not inherit the
        // enclosing error context, so a failed conversion inside it raises
        // the trap class like any other non-failable body.
        let result = codegen.with_err_context(false, |codegen| {
            write_def_body(codegen, params, &inner_captures, *ret, body, writer)
        });
        writer.dedent();
        result?;
        if !snapshots.is_empty() {
            writer.writeln(&format!("return {}", def_name(closure.id)));
            writer.dedent();
            writer.write(&format!(
                "{} = __faber_capture_{}(",
                def_name(closure.id),
                closure.id.0
            ));
            for (index, id) in snapshots.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                writer.write(codegen.resolve_def(**id)?);
            }
            writer.writeln(")");
        }
        codegen.mark_hoisted(closure.id);
    }
    for sort in hoist.sort_keys {
        if !codegen.is_hoisted(sort.id) {
            crate::sort::write_hoisted_key(codegen, &sort, writer)?;
            codegen.mark_hoisted(sort.id);
        }
    }
    for carried in hoist.carried_reduces {
        if !codegen.is_hoisted(carried.id) {
            crate::reduction::write_hoisted_carried_reduce(codegen, &carried, writer)?;
            codegen.mark_hoisted(carried.id);
        }
    }
    Ok(())
}

fn write_def_body(
    codegen: &PythonCodegen<'_>,
    params: &[HirParam],
    captures: &Captures,
    ret: Option<radix_types::TypeId>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let facts = codegen.closure_facts();
    for def_id in &captures.written {
        let keyword = if facts.entry_bound.contains(def_id) {
            "global"
        } else {
            "nonlocal"
        };
        writer.writeln(&format!("{keyword} {}", codegen.resolve_def(*def_id)?));
    }
    let outer_boxes = codegen.mut_boxes_snapshot();
    let mut boxes = outer_boxes.clone();
    for param in params.iter().filter(|param| is_mut_param(param)) {
        let name = box_name(codegen, param)?;
        writer.writeln(&format!(
            "{} = {name}[0]",
            codegen.resolve_def(param.def_id)?
        ));
        boxes.insert(param.def_id, name);
    }
    codegen.set_mut_boxes(boxes);
    let outer_lane_kernel = codegen.lane_kernel();
    codegen.set_lane_kernel(None);
    let saved_carried = codegen.replace_carried_step(None);
    let result = write_def_body_statements(codegen, ret, body, writer);
    codegen.replace_carried_step(saved_carried);
    codegen.set_mut_boxes(outer_boxes);
    codegen.set_lane_kernel(outer_lane_kernel);
    result
}

fn write_def_body_statements(
    codegen: &PythonCodegen<'_>,
    ret: Option<radix_types::TypeId>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &body.kind {
        HirExpressionKind::Block(block) => generate_block(codegen, block, writer),
        _ if is_statement_form(body) => {
            let block = HirBlock::simple(Vec::new(), Some(Box::new(body.clone())), body.span);
            generate_block(codegen, &block, writer)
        }
        _ => {
            hoist(codegen, Some(body), writer)?;
            let returns_value = ret.is_some_and(|ty| {
                !matches!(
                    codegen.types.get(ty),
                    radix_types::Type::Primitive(
                        radix_types::Primitive::Void | radix_types::Primitive::Never
                    )
                )
            });
            if returns_value {
                writer.write("return ");
            }
            generate_expr(codegen, body, writer)?;
            writer.newline();
            Ok(())
        }
    }
}
