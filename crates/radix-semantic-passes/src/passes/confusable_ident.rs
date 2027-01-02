//! Same-scope UTS #39 confusable-identifier advisory pass on parsed syntax.
//!
//! Walks the AST with explicit lexical scope frames and computes the UTS #39
//! [`radix_lexer::confusable_skeleton`] for every declared identifier in each frame.
//! When two distinct spellings in the same scope share a skeleton, emits a non-fatal
//! [`radix_diagnostics::DiagnosticId::ConfusableIdentifier`] (`W0067`) warning at the
//! later declaration.
//!
//! Repeated uses or declarations of the exact same spelling are never flagged, and
//! identifiers confined to separate lexical scopes do not collide. Existing mixed-script
//! (`W0003`) and operator-lookalike diagnostics remain independent. The AST and interner
//! are read-only, and no I/O is performed.

use crate::{SemanticError, SemanticErrorKind, WarningKind};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{Interner, Symbol, confusable_skeleton};
use radix_syntax::{
    BindingPattern, BlockStmt, CatchClause, ClassDecl, ClassMemberKind, ClosureBody, DescribeDecl,
    ElseClause, Expr, ExprKind, ExtractField, FuncDecl, FuncModifier, Ident, IfBody, IfStmt,
    ImportKind, InterfaceDecl, MatchStmt, Param, Pattern, PatternBind, Program, Stmt, StmtKind,
    TypeParam, UnionDecl, Visitor, walk_expr,
};

/// Seen spellings for one confusable skeleton within a single lexical scope frame.
struct SkeletonBucket {
    /// First declared spelling that claimed this skeleton in the current frame.
    first: Symbol,
    /// All distinct spellings already observed for this skeleton in the current frame.
    seen: FxHashSet<Symbol>,
}

/// One lexical scope frame mapping confusable skeletons to their declared spellings.
#[derive(Default)]
struct ScopeFrame {
    by_skeleton: FxHashMap<String, SkeletonBucket>,
}

/// Warn when two distinct identifier spellings share a UTS #39 confusable skeleton
/// within the same lexical scope.
///
/// `interner` must own the AST's identifier symbols. Findings carry `identifier`
/// and `existing` arguments at the later colliding declaration span and use
/// [`WarningKind::ConfusableIdentifier`]. Repeated identical spellings and
/// identifiers in separate scopes produce no warning.
///
/// # Panics
///
/// Panics if a checked identifier symbol is outside `interner`.
#[must_use]
pub fn check(program: &Program, interner: &Interner) -> Vec<SemanticError> {
    let mut checker = Checker {
        interner,
        scopes: vec![ScopeFrame::default()],
        warnings: Vec::new(),
    };
    // Declare all top-level module bindings in the root frame first so sibling
    // module items are checked together before descending into nested scopes.
    for stmt in &program.statements {
        checker.declare_top_level_stmt(stmt);
    }
    for stmt in &program.statements {
        checker.walk_top_level_stmt_bodies(stmt);
    }
    checker.warnings
}

struct Checker<'a> {
    interner: &'a Interner,
    scopes: Vec<ScopeFrame>,
    warnings: Vec<SemanticError>,
}

impl Checker<'_> {
    fn push_scope(&mut self) {
        self.scopes.push(ScopeFrame::default());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// Record one declared identifier in the active scope frame, warning if a
    /// distinct spelling in the same frame already owns its UTS #39 skeleton.
    fn declare_ident(&mut self, ident: &Ident) {
        let name = self.interner.resolve(ident.name);
        if name.is_empty() || name == "_" || name == "?" {
            return;
        }
        let Some(frame) = self.scopes.last_mut() else {
            return;
        };
        let skeleton = confusable_skeleton(name);
        if let Some(bucket) = frame.by_skeleton.get_mut(&skeleton) {
            if bucket.seen.insert(ident.name) {
                let existing = self.interner.resolve(bucket.first);
                self.warnings.push(
                    SemanticError::from_id(
                        DiagnosticId::ConfusableIdentifier,
                        SemanticErrorKind::Warning(WarningKind::ConfusableIdentifier),
                        ident.span,
                    )
                    .with_arg("identifier", name)
                    .with_arg("existing", existing),
                );
            }
        } else {
            let mut seen = FxHashSet::default();
            seen.insert(ident.name);
            frame.by_skeleton.insert(
                skeleton,
                SkeletonBucket {
                    first: ident.name,
                    seen,
                },
            );
        }
    }

    fn declare_type_params(&mut self, type_params: &[TypeParam]) {
        for param in type_params {
            self.declare_ident(&param.name);
        }
    }

    fn declare_params(&mut self, params: &[Param]) {
        for param in params {
            self.declare_ident(param.alias.as_ref().unwrap_or(&param.name));
        }
    }

    fn declare_func_modifiers(&mut self, modifiers: &[FuncModifier]) {
        for modifier in modifiers {
            let ident = match modifier {
                FuncModifier::Arguments(ident)
                | FuncModifier::Errors(ident)
                | FuncModifier::Options(ident)
                | FuncModifier::Exit(radix_syntax::ExitValue::Name(ident)) => ident,
                _ => continue,
            };
            self.declare_ident(ident);
        }
    }

    fn declare_binding_pattern(&mut self, pattern: &BindingPattern) {
        match pattern {
            BindingPattern::Ident(ident) => self.declare_ident(ident),
            BindingPattern::Wildcard(_) | BindingPattern::NameHole(_) => {}
            BindingPattern::Array {
                elements, is_rest, ..
            } => {
                for element in elements {
                    self.declare_binding_pattern(element);
                }
                if let Some(rest) = is_rest {
                    self.declare_ident(rest);
                }
            }
            BindingPattern::Object {
                fields, is_rest, ..
            } => {
                for field in fields {
                    self.declare_ident(field.alias.as_ref().unwrap_or(&field.name));
                }
                if let Some(rest) = is_rest {
                    self.declare_ident(rest);
                }
            }
        }
    }

    fn declare_extract_field(&mut self, field: &ExtractField) {
        self.declare_ident(field.alias.as_ref().unwrap_or(&field.name));
    }

    fn declare_pattern_bind(&mut self, bind: &PatternBind) {
        match bind {
            PatternBind::Alias(ident) => self.declare_ident(ident),
            PatternBind::Bindings { bindings, .. } => {
                for field in bindings {
                    self.declare_extract_field(field);
                }
            }
        }
    }

    fn declare_pattern(&mut self, pattern: &Pattern) {
        match pattern {
            Pattern::Ident(_, bind) | Pattern::Type(_, bind) => {
                if let Some(bind) = bind {
                    self.declare_pattern_bind(bind);
                }
            }
            Pattern::Path(path) => {
                if let Some(bind) = &path.bind {
                    self.declare_pattern_bind(bind);
                }
            }
            Pattern::Or(alternatives) => {
                for alternative in alternatives {
                    self.declare_pattern(alternative);
                }
            }
            Pattern::Wildcard(_) | Pattern::Literal(..) | Pattern::NegatedLiteral(..) => {}
        }
    }

    fn declare_import(&mut self, import: &radix_syntax::ImportDecl) {
        match &import.kind {
            ImportKind::Named { name, alias, .. } => {
                self.declare_ident(alias.as_ref().unwrap_or(name));
            }
            ImportKind::Wildcard { alias } => self.declare_ident(alias),
            ImportKind::Selective { members } => {
                for member in members {
                    self.declare_ident(member.alias.as_ref().unwrap_or(&member.name));
                }
            }
        }
    }

    fn declare_top_level_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Var(decl) => self.declare_binding_pattern(&decl.binding),
            StmtKind::SizeDecl(decl) => self.declare_ident(&decl.name),
            StmtKind::Func(decl) => self.declare_ident(&decl.name),
            StmtKind::Class(decl) => self.declare_ident(&decl.name),
            StmtKind::Interface(decl) => self.declare_ident(&decl.name),
            StmtKind::TypeAlias(decl) => self.declare_ident(&decl.name),
            StmtKind::Schema(decl) => self.declare_ident(&decl.name),
            StmtKind::Space(decl) => self.declare_ident(&decl.name),
            StmtKind::Enum(decl) => self.declare_ident(&decl.name),
            StmtKind::Union(decl) => self.declare_ident(&decl.name),
            StmtKind::Import(decl) => self.declare_import(decl),
            StmtKind::Extract(stmt) => {
                for field in &stmt.fields {
                    self.declare_extract_field(field);
                }
                if let Some(rest) = &stmt.is_rest {
                    self.declare_ident(rest);
                }
            }
            _ => {}
        }
    }

    fn walk_top_level_stmt_bodies(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Var(decl) => {
                if let Some(init) = &decl.init {
                    self.visit_expr(init);
                }
            }
            StmtKind::SizeDecl(decl) => self.visit_expr(&decl.init),
            StmtKind::Func(decl) => self.check_func_body(decl),
            StmtKind::Class(decl) => self.check_class_members(decl),
            StmtKind::Interface(decl) => self.check_interface_members(decl),
            StmtKind::TypeAlias(decl) => {
                if !decl.type_params.is_empty() {
                    self.push_scope();
                    self.declare_type_params(&decl.type_params);
                    self.pop_scope();
                }
            }
            StmtKind::Schema(decl) => {
                self.push_scope();
                for column in &decl.columns {
                    self.declare_ident(&column.name);
                }
                self.pop_scope();
            }
            StmtKind::Space(decl) => {
                self.push_scope();
                self.declare_type_params(&decl.type_params);
                for axis in &decl.axes {
                    self.declare_ident(&axis.name);
                    self.visit_expr(&axis.domain);
                }
                for constraint in &decl.constraints {
                    self.visit_expr(&constraint.predicate);
                }
                for method in &decl.methods {
                    self.declare_ident(&method.name);
                    self.visit_expr(&method.body);
                }
                self.pop_scope();
            }
            StmtKind::Enum(decl) => {
                self.push_scope();
                for member in &decl.members {
                    self.declare_ident(&member.name);
                }
                self.pop_scope();
            }
            StmtKind::Union(decl) => self.check_union_members(decl),
            StmtKind::Import(_) => {}
            StmtKind::Extract(stmt) => self.visit_expr(&stmt.source),
            _ => self.check_stmt(stmt),
        }
    }

    /// Walk a function or method signature and body within one fresh lexical frame
    /// so parameters and immediate function-body locals share a scope.
    fn check_func_body(&mut self, decl: &FuncDecl) {
        self.push_scope();
        self.declare_type_params(&decl.type_params);
        self.declare_params(&decl.params);
        self.declare_func_modifiers(&decl.modifiers);
        for param in &decl.params {
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }
        if let Some(body) = &decl.body {
            self.check_statements_in_current_scope(&body.statements);
        }
        self.pop_scope();
    }

    fn check_class_members(&mut self, decl: &ClassDecl) {
        self.push_scope();
        self.declare_type_params(&decl.type_params);
        for member in &decl.members {
            match &member.kind {
                ClassMemberKind::Field(field) => self.declare_ident(&field.name),
                ClassMemberKind::ConstSize { name, .. } => self.declare_ident(name),
                ClassMemberKind::Method(method) => self.declare_ident(&method.name),
            }
        }
        for member in &decl.members {
            match &member.kind {
                ClassMemberKind::Field(field) => {
                    if let Some(init) = &field.init {
                        self.visit_expr(init);
                    }
                }
                ClassMemberKind::ConstSize { init, .. } => {
                    if let Some(init) = init {
                        self.visit_expr(init);
                    }
                }
                ClassMemberKind::Method(method) => self.check_func_body(method),
            }
        }
        self.pop_scope();
    }

    fn check_interface_members(&mut self, decl: &InterfaceDecl) {
        self.push_scope();
        self.declare_type_params(&decl.type_params);
        for method in &decl.methods {
            self.declare_ident(&method.name);
        }
        for method in &decl.methods {
            self.push_scope();
            self.declare_params(&method.params);
            self.declare_func_modifiers(&method.modifiers);
            for param in &method.params {
                if let Some(default) = &param.default {
                    self.visit_expr(default);
                }
            }
            self.pop_scope();
        }
        self.pop_scope();
    }

    fn check_union_members(&mut self, decl: &UnionDecl) {
        self.push_scope();
        self.declare_type_params(&decl.type_params);
        for shared in &decl.shared_fields {
            self.declare_ident(&shared.field.name);
        }
        for variant in &decl.variants {
            self.declare_ident(&variant.name);
        }
        for shared in &decl.shared_fields {
            if let Some(init) = &shared.field.init {
                self.visit_expr(init);
            }
        }
        for variant in &decl.variants {
            self.push_scope();
            for field in &variant.fields {
                self.declare_ident(&field.name);
            }
            self.pop_scope();
        }
        self.pop_scope();
    }

    fn check_statements_in_current_scope(&mut self, statements: &[Stmt]) {
        for stmt in statements {
            self.check_stmt(stmt);
        }
    }

    fn check_block_in_new_scope(&mut self, block: &BlockStmt) {
        self.push_scope();
        self.check_statements_in_current_scope(&block.statements);
        self.pop_scope();
    }

    fn check_if_body_in_current_scope(&mut self, body: &IfBody) {
        match body {
            IfBody::Block(block) => self.check_statements_in_current_scope(&block.statements),
            IfBody::Then(stmt) => self.check_stmt(stmt),
        }
    }

    fn check_if_body_in_new_scope(&mut self, body: &IfBody) {
        self.push_scope();
        self.check_if_body_in_current_scope(body);
        self.pop_scope();
    }

    fn check_catch(&mut self, catch: Option<&CatchClause>) {
        let Some(catch) = catch else {
            return;
        };
        self.push_scope();
        self.declare_ident(&catch.binding);
        self.check_statements_in_current_scope(&catch.body.statements);
        self.pop_scope();
    }

    fn check_if(&mut self, stmt: &IfStmt) {
        self.visit_expr(&stmt.cond);
        self.check_if_body_in_new_scope(&stmt.then);
        self.check_catch(stmt.catch.as_ref());
        if let Some(else_) = &stmt.else_ {
            match else_ {
                ElseClause::ElseIf { stmt, .. } => self.check_if(stmt),
                ElseClause::Block { body, catch, .. } => {
                    self.check_block_in_new_scope(body);
                    self.check_catch(catch.as_ref());
                }
                ElseClause::Stmt { stmt, catch, .. } => {
                    self.push_scope();
                    self.check_stmt(stmt);
                    self.pop_scope();
                    self.check_catch(catch.as_ref());
                }
            }
        }
    }

    fn check_match(&mut self, stmt: &MatchStmt) {
        for subject in &stmt.subjects {
            self.visit_expr(subject);
        }
        for arm in &stmt.arms {
            self.push_scope();
            for pattern in &arm.patterns {
                self.declare_pattern(pattern);
            }
            self.check_if_body_in_current_scope(&arm.body);
            self.pop_scope();
        }
        if let Some(default) = &stmt.default {
            self.check_if_body_in_new_scope(&default.body);
        }
    }

    fn check_describe(&mut self, decl: &DescribeDecl) {
        for hook in &decl.body.setup {
            self.check_block_in_new_scope(&hook.body);
        }
        for test in &decl.body.tests {
            self.check_block_in_new_scope(&test.body);
        }
        for nested in &decl.body.nested {
            self.check_describe(nested);
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Var(decl) => {
                if let Some(init) = &decl.init {
                    self.visit_expr(init);
                }
                self.declare_binding_pattern(&decl.binding);
            }
            StmtKind::SizeDecl(decl) => {
                self.visit_expr(&decl.init);
                self.declare_ident(&decl.name);
            }
            StmtKind::Func(decl) => {
                self.declare_ident(&decl.name);
                self.check_func_body(decl);
            }
            StmtKind::Class(decl) => {
                self.declare_ident(&decl.name);
                self.check_class_members(decl);
            }
            StmtKind::Interface(decl) => {
                self.declare_ident(&decl.name);
                self.check_interface_members(decl);
            }
            StmtKind::TypeAlias(decl) => {
                self.declare_ident(&decl.name);
                if !decl.type_params.is_empty() {
                    self.push_scope();
                    self.declare_type_params(&decl.type_params);
                    self.pop_scope();
                }
            }
            StmtKind::Schema(decl) => {
                self.declare_ident(&decl.name);
                self.push_scope();
                for column in &decl.columns {
                    self.declare_ident(&column.name);
                }
                self.pop_scope();
            }
            StmtKind::Space(decl) => {
                self.declare_ident(&decl.name);
                self.push_scope();
                self.declare_type_params(&decl.type_params);
                for axis in &decl.axes {
                    self.declare_ident(&axis.name);
                    self.visit_expr(&axis.domain);
                }
                for constraint in &decl.constraints {
                    self.visit_expr(&constraint.predicate);
                }
                for method in &decl.methods {
                    self.declare_ident(&method.name);
                    self.visit_expr(&method.body);
                }
                self.pop_scope();
            }
            StmtKind::Enum(decl) => {
                self.declare_ident(&decl.name);
                self.push_scope();
                for member in &decl.members {
                    self.declare_ident(&member.name);
                }
                self.pop_scope();
            }
            StmtKind::Union(decl) => {
                self.declare_ident(&decl.name);
                self.check_union_members(decl);
            }
            StmtKind::Import(decl) => self.declare_import(decl),
            StmtKind::Block(block) => self.check_block_in_new_scope(block),
            StmtKind::Expr(expr_stmt) => self.visit_expr(&expr_stmt.expr),
            StmtKind::IncDec(inc_dec) => self.visit_expr(&inc_dec.target),
            StmtKind::If(if_stmt) => self.check_if(if_stmt),
            StmtKind::For(for_stmt) => {
                for clause in &for_stmt.clauses {
                    for source in &clause.sources {
                        self.visit_expr(source);
                    }
                }
                self.push_scope();
                for group in &for_stmt.bindings {
                    for binding in group {
                        self.declare_binding_pattern(binding);
                    }
                }
                for group in &for_stmt.apud {
                    for coord in group {
                        if let Some(label) = &coord.label {
                            self.declare_ident(label);
                        }
                        self.declare_ident(&coord.binding);
                    }
                }
                if let Some(guard) = &for_stmt.guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = &for_stmt.filter {
                    self.visit_expr(filter);
                }
                self.check_if_body_in_current_scope(&for_stmt.body);
                self.pop_scope();
                self.check_catch(for_stmt.catch.as_ref());
            }
            StmtKind::Switch(switch_stmt) => {
                self.visit_expr(&switch_stmt.expr);
                for case in &switch_stmt.cases {
                    for value in &case.values {
                        self.visit_expr(value);
                    }
                    self.check_if_body_in_new_scope(&case.body);
                }
                if let Some(default) = &switch_stmt.default {
                    self.check_if_body_in_new_scope(&default.body);
                }
                self.check_catch(switch_stmt.catch.as_ref());
            }
            StmtKind::Match(match_stmt) => self.check_match(match_stmt),
            StmtKind::Guard(guard_stmt) => {
                for clause in &guard_stmt.clauses {
                    self.visit_expr(&clause.cond);
                    self.check_if_body_in_new_scope(&clause.body);
                }
            }
            StmtKind::Do(do_stmt) => {
                self.check_block_in_new_scope(&do_stmt.body);
                self.check_catch(do_stmt.catch.as_ref());
            }
            StmtKind::Return(ret) => {
                if let Some(value) = &ret.value {
                    self.visit_expr(value);
                }
            }
            StmtKind::ReturnThread(ret) => {
                if let Some(value) = &ret.value {
                    self.visit_expr(value);
                }
            }
            StmtKind::Throw(throw_stmt) => self.visit_expr(&throw_stmt.value),
            StmtKind::Panic(panic_stmt) => self.visit_expr(&panic_stmt.value),
            StmtKind::ReturnAwait(ret_await) => self.visit_expr(&ret_await.future),
            StmtKind::YieldAwait(yield_await) => self.visit_expr(&yield_await.future),
            StmtKind::AwaitDiscard(await_discard) => self.visit_expr(&await_discard.future),
            StmtKind::Assert(assert_stmt) => {
                self.visit_expr(&assert_stmt.cond);
                if let Some(message) = &assert_stmt.message {
                    self.visit_expr(message);
                }
            }
            StmtKind::Require(req) => {
                self.visit_expr(&req.cond);
                self.visit_expr(&req.error);
            }
            StmtKind::Reject(rej) => {
                self.visit_expr(&rej.cond);
                self.visit_expr(&rej.error);
            }
            StmtKind::Output(out) => {
                for arg in &out.args {
                    self.visit_expr(arg);
                }
            }
            StmtKind::Entry(entry) => {
                self.push_scope();
                if let Some(args) = &entry.args {
                    self.declare_ident(args);
                }
                self.check_if_body_in_current_scope(&entry.body);
                if let Some(exitus) = &entry.exitus {
                    self.visit_expr(exitus);
                }
                self.pop_scope();
            }
            StmtKind::Describe(desc) => self.check_describe(desc),
            StmtKind::Test(case) => self.check_block_in_new_scope(&case.body),
            StmtKind::Extract(extract) => {
                self.visit_expr(&extract.source);
                for field in &extract.fields {
                    self.declare_extract_field(field);
                }
                if let Some(rest) = &extract.is_rest {
                    self.declare_ident(rest);
                }
            }
            StmtKind::Break(_) | StmtKind::Continue(_) | StmtKind::Pass(_) | StmtKind::Stop => {}
        }
    }
}

impl Visitor for Checker<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        self.check_stmt(stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Closure(closure) => {
                self.push_scope();
                for param in &closure.params {
                    self.declare_ident(&param.name);
                }
                match &closure.body {
                    ClosureBody::Expr(body) => self.visit_expr(body),
                    ClosureBody::Block(block) | ClosureBody::Then(block) => {
                        self.check_statements_in_current_scope(&block.statements);
                    }
                    ClosureBody::Do(do_stmt) => {
                        self.check_statements_in_current_scope(&do_stmt.body.statements);
                        self.check_catch(do_stmt.catch.as_ref());
                    }
                }
                self.pop_scope();
            }
            ExprKind::Reduce(reduce) => {
                self.visit_expr(&reduce.source);
                for source in &reduce.lockstep {
                    self.visit_expr(source);
                }
                if let Some(group) = &reduce.group {
                    self.visit_expr(group);
                }
                if let Some(identity) = &reduce.identity {
                    self.visit_expr(identity);
                }
                self.push_scope();
                for coord in &reduce.apud {
                    if let Some(label) = &coord.label {
                        self.declare_ident(label);
                    }
                    self.declare_ident(&coord.binding);
                }
                if let Some(binding) = &reduce.binding {
                    self.declare_ident(binding);
                }
                if let Some(pattern) = &reduce.binding_pattern {
                    self.declare_binding_pattern(pattern);
                }
                for binding in &reduce.lockstep_bindings {
                    self.declare_ident(binding);
                }
                for filter in &reduce.filters {
                    self.visit_expr(filter);
                }
                if let Some(body) = &reduce.body {
                    self.check_statements_in_current_scope(&body.statements);
                }
                self.pop_scope();
            }
            ExprKind::CarriedReduce(carried) => {
                for clause in &carried.clauses {
                    for source in &clause.sources {
                        self.visit_expr(source);
                    }
                }
                self.visit_expr(&carried.init);
                self.push_scope();
                self.declare_ident(&carried.carry);
                for group in &carried.apud {
                    for coord in group {
                        self.declare_ident(coord);
                    }
                }
                for group in &carried.bindings {
                    for binding in group {
                        self.declare_binding_pattern(binding);
                    }
                }
                for filter in &carried.filters {
                    self.visit_expr(filter);
                }
                self.check_statements_in_current_scope(&carried.body.statements);
                self.pop_scope();
            }
            ExprKind::Scan(scan) => {
                self.visit_expr(&scan.source);
                if let Some(group) = &scan.group {
                    self.visit_expr(group);
                }
                self.push_scope();
                for coord in &scan.apud {
                    self.declare_ident(coord);
                }
                self.declare_ident(&scan.binding);
                self.check_statements_in_current_scope(&scan.body.statements);
                self.pop_scope();
            }
            _ => walk_expr(self, expr),
        }
    }
}
