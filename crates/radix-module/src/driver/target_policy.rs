//! Syntax-level target refusals applied by the module driver before semantic analysis.
//!
//! Rust currently retains a syntax traversal for future policy checks. Go has no syntax-level
//! refusal here: async streams use the Go emitter's existing lazy iterator, and await operations
//! are emitted synchronously. Type legality, package discovery, and emitter-specific subset checks
//! remain with their owning phases. The driver dispatches these collectors by target identity,
//! independently of whether a backend is compiled in. A policy pass is therefore not an
//! availability check.
//!
//! The Rust walker covers statement bodies and expression children. It is a policy-specific walk,
//! not an exhaustive AST visitor. It borrows syntax without rewriting it or resolving names.
//! Empty output means only that this scan found no refusal. No collector reads files, invokes
//! tools, or reports diagnostics outside its result.

use crate::diagnostics::Diagnostic;
#[allow(clippy::wildcard_imports)]
// Syntax identities are shared with the parser through the radix-syntax re-exports.
use crate::syntax::*;

/// Traverse one parsed program under the Rust syntax-policy surface.
///
/// The retained walk currently installs no Rust refusal; it records the executable surfaces where
/// a future syntax policy would need to look. `file` is an attribution label, not a path to open.
#[must_use]
pub(super) fn collect_rust_unsupported_errors(program: &Program, file: &str) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    for stmt in &program.statements {
        scan_rust_stmt(stmt, file, &mut diagnostics);
    }
    diagnostics
}

fn scan_rust_stmt(stmt: &Stmt, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match &stmt.kind {
        StmtKind::Block(block) => scan_rust_block(block, file, diagnostics),
        StmtKind::Func(func) => {
            if let Some(body) = &func.body {
                scan_rust_block(body, file, diagnostics);
            }
        }
        StmtKind::Class(class) => {
            for member in &class.members {
                if let ClassMemberKind::Method(method) = &member.kind
                    && let Some(body) = &method.body
                {
                    scan_rust_block(body, file, diagnostics);
                }
            }
        }
        StmtKind::Describe(test) => scan_rust_probandum(test, file, diagnostics),
        StmtKind::Test(test) => scan_rust_block(&test.body, file, diagnostics),
        StmtKind::If(if_stmt) => {
            scan_rust_expr(&if_stmt.cond, file, diagnostics);
            scan_rust_if_body(&if_stmt.then, file, diagnostics);
            if let Some(catch) = &if_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
            if let Some(else_) = &if_stmt.else_ {
                scan_rust_else(else_, file, diagnostics);
            }
        }
        StmtKind::While(while_stmt) => {
            scan_rust_expr(&while_stmt.cond, file, diagnostics);
            scan_rust_if_body(&while_stmt.body, file, diagnostics);
            if let Some(catch) = &while_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::For(iter_stmt) => {
            for clause in &iter_stmt.clauses {
                for source in &clause.sources {
                    scan_rust_expr(source, file, diagnostics);
                }
            }
            scan_rust_if_body(&iter_stmt.body, file, diagnostics);
            if let Some(catch) = &iter_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::Switch(switch_stmt) => {
            scan_rust_expr(&switch_stmt.expr, file, diagnostics);
            for case in &switch_stmt.cases {
                for value in &case.values {
                    scan_rust_expr(value, file, diagnostics);
                }
                scan_rust_if_body(&case.body, file, diagnostics);
            }
            if let Some(default) = &switch_stmt.default {
                scan_rust_if_body(&default.body, file, diagnostics);
            }
            if let Some(catch) = &switch_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::Match(match_stmt) => {
            for subject in &match_stmt.subjects {
                scan_rust_expr(subject, file, diagnostics);
            }
            for arm in &match_stmt.arms {
                scan_rust_if_body(&arm.body, file, diagnostics);
            }
            if let Some(default) = &match_stmt.default {
                scan_rust_if_body(&default.body, file, diagnostics);
            }
        }
        StmtKind::Guard(guard_stmt) => {
            for clause in &guard_stmt.clauses {
                scan_rust_expr(&clause.cond, file, diagnostics);
                scan_rust_if_body(&clause.body, file, diagnostics);
            }
        }
        StmtKind::Do(fac_stmt) => {
            scan_rust_block(&fac_stmt.body, file, diagnostics);
            if let Some(catch) = &fac_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
            if let Some(cond) = &fac_stmt.while_ {
                scan_rust_expr(cond, file, diagnostics);
            }
        }
        StmtKind::Return(ret) => {
            if let Some(value) = &ret.value {
                scan_rust_expr(value, file, diagnostics);
            }
        }
        StmtKind::ReturnThread(ret) => {
            if let Some(value) = &ret.value {
                scan_rust_expr(value, file, diagnostics);
            }
        }
        StmtKind::Throw(stmt) => {
            scan_rust_expr(&stmt.value, file, diagnostics);
        }
        StmtKind::Panic(stmt) => scan_rust_expr(&stmt.value, file, diagnostics),
        StmtKind::Assert(stmt) => {
            scan_rust_expr(&stmt.cond, file, diagnostics);
            if let Some(message) = &stmt.message {
                scan_rust_expr(message, file, diagnostics);
            }
        }
        StmtKind::Require(stmt) => {
            scan_rust_expr(&stmt.cond, file, diagnostics);
            scan_rust_expr(&stmt.error, file, diagnostics);
        }
        StmtKind::Reject(stmt) => {
            scan_rust_expr(&stmt.cond, file, diagnostics);
            scan_rust_expr(&stmt.error, file, diagnostics);
        }
        StmtKind::Output(stmt) => {
            for arg in &stmt.args {
                scan_rust_expr(arg, file, diagnostics);
            }
        }
        StmtKind::Entry(entry) => {
            if let Some(exitus) = &entry.exitus {
                scan_rust_expr(exitus, file, diagnostics);
            }
            scan_rust_if_body(&entry.body, file, diagnostics);
        }
        StmtKind::Expr(expr) => scan_rust_expr(&expr.expr, file, diagnostics),
        StmtKind::IncDec(stmt) => scan_rust_expr(&stmt.target, file, diagnostics),
        StmtKind::Var(decl) => {
            if let Some(init) = &decl.init {
                scan_rust_expr(init, file, diagnostics);
            }
        }
        StmtKind::Interface(_)
        | StmtKind::Import(_)
        | StmtKind::TypeAlias(_)
        | StmtKind::Enum(_)
        | StmtKind::Union(_)
        | StmtKind::Schema(_)
        | StmtKind::Break(_)
        | StmtKind::Continue(_)
        | StmtKind::Pass(_)
        | StmtKind::Stop => {}
        StmtKind::ReturnAwait(stmt) => scan_rust_expr(&stmt.future, file, diagnostics),
        StmtKind::SizeDecl(decl) => scan_rust_expr(&decl.init, file, diagnostics),
        StmtKind::AwaitDiscard(stmt) => scan_rust_expr(&stmt.future, file, diagnostics),
        StmtKind::YieldAwait(stmt) => scan_rust_expr(&stmt.future, file, diagnostics),
        StmtKind::Extract(stmt) => scan_rust_expr(&stmt.source, file, diagnostics),
    }
}

/// Keep Rust test setup, case bodies, and nested groups inside the traversal surface.
fn scan_rust_probandum(test: &DescribeDecl, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    for setup in &test.body.setup {
        scan_rust_block(&setup.body, file, diagnostics);
    }
    for case in &test.body.tests {
        scan_rust_block(&case.body, file, diagnostics);
    }
    for nested in &test.body.nested {
        scan_rust_probandum(nested, file, diagnostics);
    }
}

/// Visit statements in source order without rewriting or semantically analyzing them.
fn scan_rust_block(block: &BlockStmt, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    for stmt in &block.statements {
        scan_rust_stmt(stmt, file, diagnostics);
    }
}

/// Handle block and single-statement bodies uniformly for Rust policy traversal.
fn scan_rust_if_body(body: &IfBody, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match body {
        IfBody::Block(block) => scan_rust_block(block, file, diagnostics),
        IfBody::Then(stmt) => scan_rust_stmt(stmt, file, diagnostics),
    }
}

/// Follow alternate branches and catches rather than treating an else chain as a leaf.
fn scan_rust_else(clause: &ElseClause, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match clause {
        ElseClause::ElseIf { stmt, .. } => {
            scan_rust_expr(&stmt.cond, file, diagnostics);
            scan_rust_if_body(&stmt.then, file, diagnostics);
            if let Some(catch) = &stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
            if let Some(else_) = &stmt.else_ {
                scan_rust_else(else_, file, diagnostics);
            }
        }
        ElseClause::Block { body, catch, .. } => {
            scan_rust_block(body, file, diagnostics);
            if let Some(catch) = catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
        ElseClause::Stmt { stmt, catch, .. } => {
            scan_rust_stmt(stmt, file, diagnostics);
            if let Some(catch) = catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
    }
}

/// Follow expression children and nested bodies; currently no expression emits a Rust refusal.
fn scan_rust_expr(expr: &Expr, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match &expr.kind {
        ExprKind::Binary(binary) => {
            scan_rust_expr(&binary.lhs, file, diagnostics);
            scan_rust_expr(&binary.rhs, file, diagnostics);
        }
        ExprKind::Unary(unary) => scan_rust_expr(&unary.operand, file, diagnostics),
        ExprKind::Call(call) => {
            scan_rust_expr(&call.callee, file, diagnostics);
            for arg in &call.args {
                scan_rust_expr(&arg.value, file, diagnostics);
            }
        }
        ExprKind::Member(member) => scan_rust_expr(&member.object, file, diagnostics),
        ExprKind::Index(index) => {
            scan_rust_expr(&index.object, file, diagnostics);
            scan_rust_expr(&index.index, file, diagnostics);
        }
        ExprKind::Gradient(gradient) => {
            scan_rust_expr(&gradient.call, file, diagnostics);
            for selector in &gradient.selectors {
                scan_rust_expr(selector, file, diagnostics);
            }
        }
        ExprKind::OptionalChain(chain) => {
            scan_rust_expr(&chain.object, file, diagnostics);
            match &chain.chain {
                OptionalChainKind::Member(_) => {}
                OptionalChainKind::Index(index) => scan_rust_expr(index, file, diagnostics),
                OptionalChainKind::Call(args) => {
                    for arg in args {
                        scan_rust_expr(&arg.value, file, diagnostics);
                    }
                }
            }
        }
        ExprKind::NonNull(chain) => {
            scan_rust_expr(&chain.object, file, diagnostics);
            match &chain.chain {
                NonNullKind::Member(_) => {}
                NonNullKind::Index(index) => scan_rust_expr(index, file, diagnostics),
                NonNullKind::Call(args) => {
                    for arg in args {
                        scan_rust_expr(&arg.value, file, diagnostics);
                    }
                }
            }
        }
        ExprKind::Assign(assign) => {
            scan_rust_expr(&assign.target, file, diagnostics);
            scan_rust_expr(&assign.value, file, diagnostics);
            // `↤` inline recovery (`⊥ fallback`) is part of the assignment's
            // expression surface; it must not escape the target-policy scan.
            if let Some(recovery) = &assign.recovery {
                scan_rust_expr(recovery, file, diagnostics);
            }
        }
        ExprKind::Ternary(ternary) => {
            scan_rust_expr(&ternary.cond, file, diagnostics);
            scan_rust_expr(&ternary.then, file, diagnostics);
            scan_rust_expr(&ternary.else_, file, diagnostics);
        }
        ExprKind::Array(items) => {
            for item in &items.elements {
                match item {
                    ArrayElement::Expr { expr, .. } | ArrayElement::Spread { expr, .. } => {
                        scan_rust_expr(expr, file, diagnostics);
                    }
                    ArrayElement::Infer(_) => {}
                }
            }
        }
        ExprKind::Object(fields) => {
            for field in &fields.fields {
                match &field.key {
                    ObjectKey::Computed(expr) | ObjectKey::Spread(expr) => {
                        scan_rust_expr(expr, file, diagnostics);
                    }
                    ObjectKey::Ident(_) | ObjectKey::String(_) => {}
                }
                if let Some(value) = &field.value {
                    scan_rust_expr(value, file, diagnostics);
                }
            }
        }
        ExprKind::FormatCall(scriptum) => {
            for arg in &scriptum.args {
                scan_rust_expr(arg, file, diagnostics);
            }
        }
        ExprKind::Closure(clausura) => match &clausura.body {
            ClosureBody::Expr(expr) => scan_rust_expr(expr, file, diagnostics),
            ClosureBody::Block(block) | ClosureBody::Then(block) => scan_rust_block(block, file, diagnostics),
            ClosureBody::Do(stmt) => {
                scan_rust_block(&stmt.body, file, diagnostics);
                if let Some(catch) = &stmt.catch {
                    scan_rust_block(&catch.body, file, diagnostics);
                }
                if let Some(while_) = &stmt.while_ {
                    scan_rust_expr(while_, file, diagnostics);
                }
            }
        },
        ExprKind::ShapedConversion(conversion) => {
            scan_rust_expr(&conversion.expr, file, diagnostics);
            if let Some(recovery) = &conversion.recovery {
                scan_rust_expr(recovery, file, diagnostics);
            }
        }
        ExprKind::Conversion(conversio) => {
            scan_rust_expr(&conversio.expr, file, diagnostics);
            if let Some(recovery) = &conversio.recovery {
                scan_rust_expr(recovery, file, diagnostics);
            }
        }
        ExprKind::Yield(cede) => scan_rust_expr(&cede.expr, file, diagnostics),
        ExprKind::Ascribe(verte) => scan_rust_expr(&verte.expr, file, diagnostics),
        ExprKind::TypeCheck(type_check) => {
            scan_rust_expr(&type_check.expr, file, diagnostics);
        }
        ExprKind::Range(range) => {
            scan_rust_expr(&range.start, file, diagnostics);
            scan_rust_expr(&range.end, file, diagnostics);
            if let Some(step) = &range.step {
                scan_rust_expr(step, file, diagnostics);
            }
        }
        ExprKind::Variant(finge) => {
            for field in &finge.fields {
                scan_rust_expr(&field.value, file, diagnostics);
            }
        }
        ExprKind::Tuple(iuncta) => {
            for expr in &iuncta.elements {
                scan_rust_expr(expr, file, diagnostics);
            }
        }
        ExprKind::Comptime(praefixum) => scan_rust_block(&praefixum.body, file, diagnostics),
        // Capture does not hide declarations in its body from target admission checks.
        ExprKind::Trap(trap) => scan_rust_block(&trap.body, file, diagnostics),
        ExprKind::CallDefault(call_default) => {
            scan_rust_expr(&call_default.call, file, diagnostics);
            scan_rust_expr(&call_default.default, file, diagnostics);
        }
        ExprKind::Reduce(reduction) => {
            scan_rust_expr(&reduction.source, file, diagnostics);
            for source in &reduction.lockstep {
                scan_rust_expr(source, file, diagnostics);
            }
            if let Some(group) = &reduction.group {
                scan_rust_expr(group, file, diagnostics);
            }
            if let Some(body) = &reduction.body {
                scan_rust_block(body, file, diagnostics);
            }
            if let Some(identity) = &reduction.identity {
                scan_rust_expr(identity, file, diagnostics);
            }
        }
        ExprKind::CarriedReduce(reduction) => {
            for clause in &reduction.clauses {
                for source in &clause.sources {
                    scan_rust_expr(source, file, diagnostics);
                }
            }
            scan_rust_expr(&reduction.init, file, diagnostics);
            scan_rust_block(&reduction.body, file, diagnostics);
        }
        ExprKind::Map(map) => {
            for source in &map.sources {
                scan_rust_expr(source, file, diagnostics);
            }
            scan_rust_block(&map.body, file, diagnostics);
        }
        ExprKind::Scan(scan) => {
            scan_rust_expr(&scan.source, file, diagnostics);
            if let Some(group) = &scan.group {
                scan_rust_expr(group, file, diagnostics);
            }
            scan_rust_block(&scan.body, file, diagnostics);
        }
        ExprKind::Sort(sort) => {
            scan_rust_expr(&sort.source, file, diagnostics);
            if let Some(body) = &sort.body {
                scan_rust_block(body, file, diagnostics);
            }
        }
        // `⇇` copy-into: same contract as the Go scanner — walk
        // subexpressions only.
        ExprKind::CopyInto(copy) => {
            scan_rust_expr(&copy.target, file, diagnostics);
            scan_rust_expr(&copy.value, file, diagnostics);
        }
        ExprKind::Paren(expr) => scan_rust_expr(expr, file, diagnostics),
        ExprKind::Format(format) => scan_rust_expr(&format.value, file, diagnostics),
        ExprKind::Literal(_)
        | ExprKind::Empty(_)
        | ExprKind::KeywordLiteral(_)
        | ExprKind::Ident(_)
        | ExprKind::Read(_)
        | ExprKind::Self_(_)
        | ExprKind::Embed(_)
        | ExprKind::Route(_)
        | ExprKind::Construct(_) => {}
    }
}

#[cfg(test)]
#[path = "target_policy_test.rs"]
mod tests;
