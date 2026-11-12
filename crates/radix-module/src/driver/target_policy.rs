//! Syntax-level target refusals applied by the module driver before semantic analysis.
//!
//! Inputs are the parsed `Program` (possibly the driver's filtered recovered tree) and its source
//! name. The Go collector currently rejects async-stream declarations in functions, class methods,
//! interface methods; Rust currently has no syntax refusals. These are narrow policy scans, not
//! proofs that a backend exists or accepts the rest of the program. Type legality,
//! package discovery, and emitter-specific subset checks remain with their owning phases.
//! The driver dispatches these collectors by target identity, independently of whether a backend
//! is compiled in. A policy pass is therefore not an availability check.
//!
//! The Go walker covers statement bodies and expression children, including test hooks and
//! closures, but not parameter defaults, class field initializers, annotations, or type syntax.
//! It is a policy-specific walk, not an exhaustive AST visitor. Refusals depend on declaration
//! posture, not reachability: an unused declaration in a visited body is still rejected.
//!
//! Retain the Rust statement traversal even while it installs no refusals: it records the
//! executable surfaces where a future Rust syntax policy would need to look.
//!
//! Walkers borrow syntax without rewriting it or resolving names. They append analysis-phase
//! `TARGET001` errors carrying an `issue`, source file, and original body-relative byte span;
//! empty output means only that this scan found no refusal. The driver stops on these errors
//! before CLI/semantic analysis and adjusts document line numbers at its outer boundary. No
//! collector reads files, invokes tools, or reports diagnostics outside its result.

use crate::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticPhase};
#[allow(clippy::wildcard_imports)]
// Syntax identities are shared with the parser through the radix-syntax re-exports.
use crate::syntax::*;

/// Refusal text for Go async-stream declarations.
///
/// Async-stream production is not admitted on this route, even for bodyless signatures. Rejecting
/// the declaration before semantic lowering avoids promising a callable whose stream production
/// cannot be emitted. The check applies to free functions, class methods, and interface methods;
/// it does not reject synchronous generators merely because they yield values.
const GO_ASYNC_STREAM_UNSUPPORTED_MESSAGE: &str = "fient async streams are not supported for Go targets yet";
/// Stable catalog issue attached to every Go async-stream refusal.
const GO_ASYNC_STREAM_UNSUPPORTED_ISSUE: &str = "go_target_async_stream_unsupported";

/// Append one source-attributed refusal without stopping the scan of sibling declarations.
fn reject_go_async_stream_posture(file: &str, span: crate::lexer::Span, diagnostics: &mut Vec<Diagnostic>) {
    diagnostics.push(target_exception_diagnostic(
        file,
        span,
        GO_ASYNC_STREAM_UNSUPPORTED_MESSAGE,
        GO_ASYNC_STREAM_UNSUPPORTED_ISSUE,
    ));
}

/// Traverse one parsed program under the Rust syntax-policy surface.
///
/// Currently returns an empty vector for every tree: no Rust refusal is installed in these
/// walkers. `program` may be recovered syntax, and `file` is an attribution label, not a path to
/// open. The source name is carried for future diagnostics; no semantic checks or I/O occur.
/// This result says nothing about later semantic, target-availability, or emitter gates.
#[must_use]
pub(super) fn collect_rust_unsupported_errors(program: &Program, file: &str) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    for stmt in &program.statements {
        scan_rust_stmt(stmt, file, &mut diagnostics);
    }
    diagnostics
}

/// Collect Go async-stream declaration errors in statement traversal order.
///
/// `file` labels diagnostics rather than naming a file to open. The interner is unused because the
/// policy depends on parsed callable posture, not identifier spelling. Returns all discovered
/// refusals, or an empty vector if none were visited; it neither mutates syntax nor typechecks it.
/// Free functions are attributed to their name spans, class methods to member spans, and
/// interface methods to signature spans. No deduplication or source-position sorting is applied;
/// declaration errors precede errors from their bodies.
#[must_use]
pub(super) fn collect_go_unsupported_errors(
    program: &Program,
    file: &str,
    _interner: &crate::lexer::Interner,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();

    for stmt in &program.statements {
        scan_go_stmt(stmt, file, &mut diagnostics);
    }

    diagnostics
}

/// Inspect declaration posture and descend through executable statement bodies and expressions.
/// Interface methods need checking even though they have no implementation body to visit.
/// Callable signatures are checked from their parsed posture, without inferring whether a body
/// actually yields or awaits; changing body contents cannot make a refused signature supported.
fn scan_go_stmt(stmt: &Stmt, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match &stmt.kind {
        StmtKind::Block(block) => scan_go_block(block, file, diagnostics),
        StmtKind::Func(func) => {
            if func.posture == CallablePosture::AsyncStream {
                reject_go_async_stream_posture(file, func.name.span, diagnostics);
            }
            if let Some(body) = &func.body {
                scan_go_block(body, file, diagnostics);
            }
        }
        StmtKind::Class(class) => {
            for member in &class.members {
                if let ClassMemberKind::Method(method) = &member.kind {
                    if method.posture == CallablePosture::AsyncStream {
                        reject_go_async_stream_posture(file, member.span, diagnostics);
                    }
                    if let Some(body) = &method.body {
                        scan_go_block(body, file, diagnostics);
                    }
                }
            }
        }
        StmtKind::Interface(interface) => {
            for method in &interface.methods {
                if method.posture == CallablePosture::AsyncStream {
                    reject_go_async_stream_posture(file, method.span, diagnostics);
                }
            }
        }
        StmtKind::Probandum(test) => scan_go_probandum(test, file, diagnostics),
        StmtKind::Proba(test) => {
            scan_go_block(&test.body, file, diagnostics);
        }
        StmtKind::Si(if_stmt) => {
            scan_go_expr(&if_stmt.cond, file, diagnostics);
            scan_go_if_body(&if_stmt.then, file, diagnostics);
            if let Some(catch) = &if_stmt.catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
            if let Some(else_) = &if_stmt.else_ {
                scan_go_else(else_, file, diagnostics);
            }
        }
        StmtKind::Dum(while_stmt) => {
            scan_go_expr(&while_stmt.cond, file, diagnostics);
            scan_go_if_body(&while_stmt.body, file, diagnostics);
            if let Some(catch) = &while_stmt.catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::Itera(iter_stmt) => {
            for clause in &iter_stmt.clauses {
                for source in &clause.sources {
                    scan_go_expr(source, file, diagnostics);
                }
            }
            scan_go_if_body(&iter_stmt.body, file, diagnostics);
            if let Some(catch) = &iter_stmt.catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::Elige(switch_stmt) => {
            scan_go_expr(&switch_stmt.expr, file, diagnostics);
            for case in &switch_stmt.cases {
                scan_go_expr(&case.value, file, diagnostics);
                scan_go_if_body(&case.body, file, diagnostics);
            }
            if let Some(default) = &switch_stmt.default {
                scan_go_if_body(&default.body, file, diagnostics);
            }
            if let Some(catch) = &switch_stmt.catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::Discerne(match_stmt) => {
            for subject in &match_stmt.subjects {
                scan_go_expr(subject, file, diagnostics);
            }
            for arm in &match_stmt.arms {
                scan_go_if_body(&arm.body, file, diagnostics);
            }
            if let Some(default) = &match_stmt.default {
                scan_go_if_body(&default.body, file, diagnostics);
            }
        }
        StmtKind::Custodi(guard_stmt) => {
            for clause in &guard_stmt.clauses {
                scan_go_expr(&clause.cond, file, diagnostics);
                scan_go_if_body(&clause.body, file, diagnostics);
            }
        }
        StmtKind::Fac(fac_stmt) => {
            scan_go_block(&fac_stmt.body, file, diagnostics);
            if let Some(catch) = &fac_stmt.catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
            if let Some(cond) = &fac_stmt.while_ {
                scan_go_expr(cond, file, diagnostics);
            }
        }
        StmtKind::Redde(ret) => {
            if let Some(value) = &ret.value {
                scan_go_expr(value, file, diagnostics);
            }
        }
        StmtKind::ReddeFilum(ret) => {
            if let Some(value) = &ret.value {
                scan_go_expr(value, file, diagnostics);
            }
        }
        StmtKind::Iace(stmt) => {
            scan_go_expr(&stmt.value, file, diagnostics);
        }
        StmtKind::Mori(stmt) => {
            scan_go_expr(&stmt.value, file, diagnostics);
        }
        StmtKind::Adfirma(stmt) => {
            scan_go_expr(&stmt.cond, file, diagnostics);
            if let Some(message) = &stmt.message {
                scan_go_expr(message, file, diagnostics);
            }
        }
        StmtKind::Require(stmt) => {
            scan_go_expr(&stmt.cond, file, diagnostics);
            scan_go_expr(&stmt.error, file, diagnostics);
        }
        StmtKind::Reject(stmt) => {
            scan_go_expr(&stmt.cond, file, diagnostics);
            scan_go_expr(&stmt.error, file, diagnostics);
        }
        StmtKind::Scribe(stmt) => {
            for arg in &stmt.args {
                scan_go_expr(arg, file, diagnostics);
            }
        }
        StmtKind::Incipit(entry) => {
            if let Some(exitus) = &entry.exitus {
                scan_go_expr(exitus, file, diagnostics);
            }
            scan_go_if_body(&entry.body, file, diagnostics);
        }
        StmtKind::Expr(expr) => scan_go_expr(&expr.expr, file, diagnostics),
        StmtKind::IncDec(stmt) => {
            scan_go_expr(&stmt.target, file, diagnostics);
        }
        StmtKind::Var(decl) => {
            if let Some(init) = &decl.init {
                scan_go_expr(init, file, diagnostics);
            }
        }
        StmtKind::SizeDecl(decl) => scan_go_expr(&decl.init, file, diagnostics),
        StmtKind::Ex(stmt) => scan_go_expr(&stmt.source, file, diagnostics),
        StmtKind::Reddet(stmt) => scan_go_expr(&stmt.future, file, diagnostics),
        StmtKind::Tacebit(stmt) => scan_go_expr(&stmt.future, file, diagnostics),
        StmtKind::Import(_)
        | StmtKind::TypeAlias(_)
        | StmtKind::Enum(_)
        | StmtKind::Union(_)
        | StmtKind::Schema(_)
        | StmtKind::Rumpe(_)
        | StmtKind::Perge(_)
        | StmtKind::Tacet(_) => {}
    }
}

/// Include setup, cases, and nested test groups so test-only declarations obey the same policy.
fn scan_go_probandum(test: &ProbandumDecl, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    for setup in &test.body.setup {
        scan_go_block(&setup.body, file, diagnostics);
    }
    for case in &test.body.tests {
        scan_go_block(&case.body, file, diagnostics);
    }
    for nested in &test.body.nested {
        scan_go_probandum(nested, file, diagnostics);
    }
}

/// Preserve statement order when collecting multiple independent refusals.
fn scan_go_block(block: &BlockStmt, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    for stmt in &block.statements {
        scan_go_stmt(stmt, file, diagnostics);
    }
}

/// Cover both block and single-statement bodies; neither form hides nested declarations.
fn scan_go_if_body(body: &IfBody, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match body {
        IfBody::Block(block) => scan_go_block(block, file, diagnostics),
        IfBody::Ergo(stmt) => scan_go_stmt(stmt, file, diagnostics),
    }
}

/// Include chained conditions, alternate bodies, and attached catch blocks in the same scan.
fn scan_go_else(clause: &SecusClause, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match clause {
        SecusClause::Sin { stmt, .. } => {
            scan_go_expr(&stmt.cond, file, diagnostics);
            scan_go_if_body(&stmt.then, file, diagnostics);
            if let Some(catch) = &stmt.catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
            if let Some(else_) = &stmt.else_ {
                scan_go_else(else_, file, diagnostics);
            }
        }
        SecusClause::Block { body, catch, .. } => {
            scan_go_block(body, file, diagnostics);
            if let Some(catch) = catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
        }
        SecusClause::Stmt { stmt, catch, .. } => {
            scan_go_stmt(stmt, file, diagnostics);
            if let Some(catch) = catch {
                scan_go_block(&catch.body, file, diagnostics);
            }
        }
    }
}

/// Reach statement-bearing expressions, including closures and capture boundaries.
/// This is a policy-specific traversal, not general expression/type validation.
fn scan_go_expr(expr: &Expr, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match &expr.kind {
        ExprKind::Binary(binary) => {
            scan_go_expr(&binary.lhs, file, diagnostics);
            scan_go_expr(&binary.rhs, file, diagnostics);
        }
        ExprKind::Unary(unary) => scan_go_expr(&unary.operand, file, diagnostics),
        ExprKind::Call(call) => {
            scan_go_expr(&call.callee, file, diagnostics);
            for arg in &call.args {
                scan_go_expr(&arg.value, file, diagnostics);
            }
        }
        ExprKind::Member(member) => {
            scan_go_expr(&member.object, file, diagnostics);
        }
        ExprKind::Index(index) => {
            scan_go_expr(&index.object, file, diagnostics);
            scan_go_expr(&index.index, file, diagnostics);
        }
        ExprKind::Gradient(gradient) => {
            scan_go_expr(&gradient.call, file, diagnostics);
            for selector in &gradient.selectors {
                scan_go_expr(selector, file, diagnostics);
            }
        }
        ExprKind::OptionalChain(chain) => {
            scan_go_expr(&chain.object, file, diagnostics);
            match &chain.chain {
                OptionalChainKind::Member(_) => {}
                OptionalChainKind::Index(index) => scan_go_expr(index, file, diagnostics),
                OptionalChainKind::Call(args) => {
                    for arg in args {
                        scan_go_expr(&arg.value, file, diagnostics);
                    }
                }
            }
        }
        ExprKind::NonNull(chain) => {
            scan_go_expr(&chain.object, file, diagnostics);
            match &chain.chain {
                NonNullKind::Member(_) => {}
                NonNullKind::Index(index) => scan_go_expr(index, file, diagnostics),
                NonNullKind::Call(args) => {
                    for arg in args {
                        scan_go_expr(&arg.value, file, diagnostics);
                    }
                }
            }
        }
        ExprKind::Assign(assign) => {
            scan_go_expr(&assign.target, file, diagnostics);
            scan_go_expr(&assign.value, file, diagnostics);
            // `↤` inline recovery (`⊥ fallback`) is part of the assignment's
            // expression surface; it must not escape the target-policy scan.
            if let Some(recovery) = &assign.recovery {
                scan_go_expr(recovery, file, diagnostics);
            }
        }
        ExprKind::Ternary(ternary) => {
            scan_go_expr(&ternary.cond, file, diagnostics);
            scan_go_expr(&ternary.then, file, diagnostics);
            scan_go_expr(&ternary.else_, file, diagnostics);
        }
        ExprKind::Array(items) => {
            for item in &items.elements {
                match item {
                    ArrayElement::Expr(expr) | ArrayElement::Spread(expr) => {
                        scan_go_expr(expr, file, diagnostics);
                    }
                    ArrayElement::Infer(_) => {}
                }
            }
        }
        ExprKind::Object(fields) => {
            for field in &fields.fields {
                match &field.key {
                    ObjectKey::Computed(expr) | ObjectKey::Spread(expr) => {
                        scan_go_expr(expr, file, diagnostics);
                    }
                    ObjectKey::Ident(_) | ObjectKey::String(_) => {}
                }
                if let Some(value) = &field.value {
                    scan_go_expr(value, file, diagnostics);
                }
            }
        }
        ExprKind::Scriptum(scriptum) => {
            for arg in &scriptum.args {
                scan_go_expr(arg, file, diagnostics);
            }
        }
        ExprKind::Clausura(clausura) => match &clausura.body {
            ClausuraBody::Expr(expr) => scan_go_expr(expr, file, diagnostics),
            ClausuraBody::Block(block) => scan_go_block(block, file, diagnostics),
            ClausuraBody::Fac(stmt) => {
                scan_go_block(&stmt.body, file, diagnostics);
                if let Some(catch) = &stmt.catch {
                    scan_go_block(&catch.body, file, diagnostics);
                }
                if let Some(while_) = &stmt.while_ {
                    scan_go_expr(while_, file, diagnostics);
                }
            }
        },
        ExprKind::Conversio(conversio) => {
            scan_go_expr(&conversio.expr, file, diagnostics);
            if let Some(recovery) = &conversio.recovery {
                scan_go_expr(recovery, file, diagnostics);
            }
        }
        ExprKind::Cede(cede) => scan_go_expr(&cede.expr, file, diagnostics),
        ExprKind::Verte(verte) => scan_go_expr(&verte.expr, file, diagnostics),
        ExprKind::TypeCheck(type_check) => {
            scan_go_expr(&type_check.expr, file, diagnostics);
        }
        ExprKind::Intervallum(range) => {
            scan_go_expr(&range.start, file, diagnostics);
            scan_go_expr(&range.end, file, diagnostics);
            if let Some(step) = &range.step {
                scan_go_expr(step, file, diagnostics);
            }
        }
        ExprKind::Finge(finge) => {
            for field in &finge.fields {
                scan_go_expr(&field.value, file, diagnostics);
            }
        }
        ExprKind::Iuncta(iuncta) => {
            for expr in &iuncta.elements {
                scan_go_expr(expr, file, diagnostics);
            }
        }
        ExprKind::Praefixum(praefixum) => scan_go_block(&praefixum.body, file, diagnostics),
        // Capture does not hide declarations in its body from target admission checks.
        ExprKind::Trap(trap) => scan_go_block(&trap.body, file, diagnostics),
        ExprKind::CallDefault(call_default) => {
            scan_go_expr(&call_default.call, file, diagnostics);
            scan_go_expr(&call_default.default, file, diagnostics);
        }
        ExprKind::Reducta(reduction) => {
            scan_go_expr(&reduction.source, file, diagnostics);
            if let Some(group) = &reduction.group {
                scan_go_expr(group, file, diagnostics);
            }
            if let Some(body) = &reduction.body {
                scan_go_block(body, file, diagnostics);
            }
            if let Some(identity) = &reduction.identity {
                scan_go_expr(identity, file, diagnostics);
            }
        }
        ExprKind::Scan(scan) => {
            scan_go_expr(&scan.source, file, diagnostics);
            if let Some(group) = &scan.group {
                scan_go_expr(group, file, diagnostics);
            }
            scan_go_block(&scan.body, file, diagnostics);
        }
        ExprKind::Sort(sort) => {
            scan_go_expr(&sort.source, file, diagnostics);
            if let Some(body) = &sort.body {
                scan_go_block(body, file, diagnostics);
            }
        }
        // `⇇` copy-into: walk the subexpressions only; per-target support is
        // decided by the emitter.
        ExprKind::CopyInto(copy) => {
            scan_go_expr(&copy.target, file, diagnostics);
            scan_go_expr(&copy.value, file, diagnostics);
        }
        // `⇜` sink-into: walk the subexpressions only; semantic lowering fails
        // closed for unsupported sinking forms.
        ExprKind::SinkInto(sink) => {
            scan_go_expr(&sink.sink, file, diagnostics);
            scan_go_expr(&sink.item, file, diagnostics);
        }
        ExprKind::Paren(expr) => scan_go_expr(expr, file, diagnostics),
        ExprKind::Format(format) => scan_go_expr(&format.value, file, diagnostics),
        ExprKind::Literal(_)
        | ExprKind::Vacua(_)
        | ExprKind::KeywordLiteral(_)
        | ExprKind::Ident(_)
        | ExprKind::Lege(_)
        | ExprKind::Ego(_)
        | ExprKind::Insere(_)
        | ExprKind::Ad(_)
        | ExprKind::Construct(_) => {}
    }
}

/// Retain the Rust statement traversal even though no Rust refusal is currently installed.
/// It mirrors the executable surfaces where a future syntax policy would need to look.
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
        StmtKind::Probandum(test) => scan_rust_probandum(test, file, diagnostics),
        StmtKind::Proba(test) => scan_rust_block(&test.body, file, diagnostics),
        StmtKind::Si(if_stmt) => {
            scan_rust_expr(&if_stmt.cond, file, diagnostics);
            scan_rust_if_body(&if_stmt.then, file, diagnostics);
            if let Some(catch) = &if_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
            if let Some(else_) = &if_stmt.else_ {
                scan_rust_else(else_, file, diagnostics);
            }
        }
        StmtKind::Dum(while_stmt) => {
            scan_rust_expr(&while_stmt.cond, file, diagnostics);
            scan_rust_if_body(&while_stmt.body, file, diagnostics);
            if let Some(catch) = &while_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::Itera(iter_stmt) => {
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
        StmtKind::Elige(switch_stmt) => {
            scan_rust_expr(&switch_stmt.expr, file, diagnostics);
            for case in &switch_stmt.cases {
                scan_rust_expr(&case.value, file, diagnostics);
                scan_rust_if_body(&case.body, file, diagnostics);
            }
            if let Some(default) = &switch_stmt.default {
                scan_rust_if_body(&default.body, file, diagnostics);
            }
            if let Some(catch) = &switch_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
        StmtKind::Discerne(match_stmt) => {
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
        StmtKind::Custodi(guard_stmt) => {
            for clause in &guard_stmt.clauses {
                scan_rust_expr(&clause.cond, file, diagnostics);
                scan_rust_if_body(&clause.body, file, diagnostics);
            }
        }
        StmtKind::Fac(fac_stmt) => {
            scan_rust_block(&fac_stmt.body, file, diagnostics);
            if let Some(catch) = &fac_stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
            if let Some(cond) = &fac_stmt.while_ {
                scan_rust_expr(cond, file, diagnostics);
            }
        }
        StmtKind::Redde(ret) => {
            if let Some(value) = &ret.value {
                scan_rust_expr(value, file, diagnostics);
            }
        }
        StmtKind::ReddeFilum(ret) => {
            if let Some(value) = &ret.value {
                scan_rust_expr(value, file, diagnostics);
            }
        }
        StmtKind::Iace(stmt) => {
            scan_rust_expr(&stmt.value, file, diagnostics);
        }
        StmtKind::Mori(stmt) => scan_rust_expr(&stmt.value, file, diagnostics),
        StmtKind::Adfirma(stmt) => {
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
        StmtKind::Scribe(stmt) => {
            for arg in &stmt.args {
                scan_rust_expr(arg, file, diagnostics);
            }
        }
        StmtKind::Incipit(entry) => {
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
        | StmtKind::Rumpe(_)
        | StmtKind::Perge(_)
        | StmtKind::Tacet(_) => {}
        StmtKind::Reddet(stmt) => scan_rust_expr(&stmt.future, file, diagnostics),
        StmtKind::SizeDecl(decl) => scan_rust_expr(&decl.init, file, diagnostics),
        StmtKind::Tacebit(stmt) => scan_rust_expr(&stmt.future, file, diagnostics),
        StmtKind::Ex(stmt) => scan_rust_expr(&stmt.source, file, diagnostics),
    }
}

/// Keep Rust test setup, case bodies, and nested groups inside the traversal surface.
fn scan_rust_probandum(test: &ProbandumDecl, file: &str, diagnostics: &mut Vec<Diagnostic>) {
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
        IfBody::Ergo(stmt) => scan_rust_stmt(stmt, file, diagnostics),
    }
}

/// Follow alternate branches and catches rather than treating an else chain as a leaf.
fn scan_rust_else(clause: &SecusClause, file: &str, diagnostics: &mut Vec<Diagnostic>) {
    match clause {
        SecusClause::Sin { stmt, .. } => {
            scan_rust_expr(&stmt.cond, file, diagnostics);
            scan_rust_if_body(&stmt.then, file, diagnostics);
            if let Some(catch) = &stmt.catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
            if let Some(else_) = &stmt.else_ {
                scan_rust_else(else_, file, diagnostics);
            }
        }
        SecusClause::Block { body, catch, .. } => {
            scan_rust_block(body, file, diagnostics);
            if let Some(catch) = catch {
                scan_rust_block(&catch.body, file, diagnostics);
            }
        }
        SecusClause::Stmt { stmt, catch, .. } => {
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
                    ArrayElement::Expr(expr) | ArrayElement::Spread(expr) => {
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
        ExprKind::Scriptum(scriptum) => {
            for arg in &scriptum.args {
                scan_rust_expr(arg, file, diagnostics);
            }
        }
        ExprKind::Clausura(clausura) => match &clausura.body {
            ClausuraBody::Expr(expr) => scan_rust_expr(expr, file, diagnostics),
            ClausuraBody::Block(block) => scan_rust_block(block, file, diagnostics),
            ClausuraBody::Fac(stmt) => {
                scan_rust_block(&stmt.body, file, diagnostics);
                if let Some(catch) = &stmt.catch {
                    scan_rust_block(&catch.body, file, diagnostics);
                }
                if let Some(while_) = &stmt.while_ {
                    scan_rust_expr(while_, file, diagnostics);
                }
            }
        },
        ExprKind::Conversio(conversio) => {
            scan_rust_expr(&conversio.expr, file, diagnostics);
            if let Some(recovery) = &conversio.recovery {
                scan_rust_expr(recovery, file, diagnostics);
            }
        }
        ExprKind::Cede(cede) => scan_rust_expr(&cede.expr, file, diagnostics),
        ExprKind::Verte(verte) => scan_rust_expr(&verte.expr, file, diagnostics),
        ExprKind::TypeCheck(type_check) => {
            scan_rust_expr(&type_check.expr, file, diagnostics);
        }
        ExprKind::Intervallum(range) => {
            scan_rust_expr(&range.start, file, diagnostics);
            scan_rust_expr(&range.end, file, diagnostics);
            if let Some(step) = &range.step {
                scan_rust_expr(step, file, diagnostics);
            }
        }
        ExprKind::Finge(finge) => {
            for field in &finge.fields {
                scan_rust_expr(&field.value, file, diagnostics);
            }
        }
        ExprKind::Iuncta(iuncta) => {
            for expr in &iuncta.elements {
                scan_rust_expr(expr, file, diagnostics);
            }
        }
        ExprKind::Praefixum(praefixum) => scan_rust_block(&praefixum.body, file, diagnostics),
        // Capture does not hide declarations in its body from target admission checks.
        ExprKind::Trap(trap) => scan_rust_block(&trap.body, file, diagnostics),
        ExprKind::CallDefault(call_default) => {
            scan_rust_expr(&call_default.call, file, diagnostics);
            scan_rust_expr(&call_default.default, file, diagnostics);
        }
        ExprKind::Reducta(reduction) => {
            scan_rust_expr(&reduction.source, file, diagnostics);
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
        // `⇜` sink-into: walk the subexpressions only; semantic lowering fails
        // closed for unsupported sinking forms.
        ExprKind::SinkInto(sink) => {
            scan_rust_expr(&sink.sink, file, diagnostics);
            scan_rust_expr(&sink.item, file, diagnostics);
        }
        ExprKind::Paren(expr) => scan_rust_expr(expr, file, diagnostics),
        ExprKind::Format(format) => scan_rust_expr(&format.value, file, diagnostics),
        ExprKind::Literal(_)
        | ExprKind::Vacua(_)
        | ExprKind::KeywordLiteral(_)
        | ExprKind::Ident(_)
        | ExprKind::Lege(_)
        | ExprKind::Ego(_)
        | ExprKind::Insere(_)
        | ExprKind::Ad(_)
        | ExprKind::Construct(_) => {}
    }
}

/// Build an analysis error with a stable issue argument, leaving localization and reporting to
/// callers. Preserve the parser's byte coordinates rather than inventing a line/column here;
/// the driver still has the peeled source needed to translate the location for presentation.
fn target_exception_diagnostic(file: &str, span: crate::lexer::Span, message: &str, issue: &str) -> Diagnostic {
    Diagnostic::error(message)
        .with_phase(DiagnosticPhase::Analysis)
        .with_code("TARGET001")
        .with_file(file)
        .with_span(span)
        .with_args(vec![DiagnosticArg::new("issue", issue)])
}

#[cfg(test)]
#[path = "target_policy_test.rs"]
mod tests;
