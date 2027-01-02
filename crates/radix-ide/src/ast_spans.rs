//! Exact AST identifier spans and lexer-backed token lookup for `radix-lsp`.
//!
//! HIR declarations retain whole-construct spans rather than separate identifier
//! spans and lower syntactic type annotations to `TypeId`. Extracting exact
//! `Ident.span` coordinates from the parsed `Program` alongside a token-level
//! `TokenIndex` from `radix-lexer` eliminates substring-matching fragility
//! against comments and string literals, and enables go-to-definition /
//! find-references on type annotations and `match` variant patterns.

use radix_module::diagnostics::Span;
use radix_module::lexer::{Interner, KeywordPack, LexOptions, TokenKind, lex_with_options};
use radix_module::locale::LocalePack;
use radix_module::syntax::{
    BindingPattern, CatchClause, ClassMemberKind, ClosureBody, ElseClause, Expr, ExprKind,
    FuncDecl, GenericArgExpr, IfStmt, Pattern, Program, Stmt, StmtKind, TypeExpr, TypeExprKind,
};
use std::collections::BTreeMap;

/// Sorted identifier tokens lexed from the peeled Faber body.
///
/// Contains only `TokenKind::Ident` tokens, so comments, string literals,
/// guillemet blocks, and numeric tokens never cause false matches.
#[derive(Debug, Clone, Default)]
pub struct TokenIndex {
    idents: Vec<(Span, String)>,
}

impl TokenIndex {
    /// Lex `body` under `locale_pack` and retain all identifier tokens in span order.
    #[must_use]
    pub fn new(body: &str, locale_pack: Option<&LocalePack>) -> Self {
        let pack = locale_pack.map(|p| p as &dyn KeywordPack);
        let lexed = lex_with_options(body, pack, LexOptions::default());
        let mut idents = Vec::new();
        for token in &lexed.tokens {
            if let TokenKind::Ident(sym) = token.kind {
                idents.push((token.span, lexed.interner.resolve(sym).to_owned()));
            }
        }
        idents.sort_by_key(|(span, _)| (span.start, span.end));
        Self { idents }
    }

    /// Return the first identifier token matching `name` strictly inside `range`.
    #[must_use]
    pub fn first_ident_in(&self, range: Span, name: &str) -> Option<Span> {
        let start_idx = self
            .idents
            .partition_point(|(span, _)| span.start < range.start);
        for (span, text) in &self.idents[start_idx..] {
            if span.start >= range.end {
                break;
            }
            if span.end <= range.end && text == name {
                return Some(*span);
            }
        }
        None
    }

    /// Return the last identifier token matching `name` strictly inside `range`.
    #[must_use]
    pub fn last_ident_in(&self, range: Span, name: &str) -> Option<Span> {
        let start_idx = self
            .idents
            .partition_point(|(span, _)| span.start < range.start);
        let mut found = None;
        for (span, text) in &self.idents[start_idx..] {
            if span.start >= range.end {
                break;
            }
            if span.end <= range.end && text == name {
                found = Some(*span);
            }
        }
        found
    }
}

/// One pattern path (`Color.Red` or bare `Red`) extracted from an AST `match` arm.
#[derive(Debug, Clone)]
pub struct AstPatternPath {
    /// Ordered `(segment_name, segment_span)` pairs.
    pub segments: Vec<(String, Span)>,
}

/// Exact identifier, type-reference, and pattern-path spans collected from `Program`.
#[derive(Debug, Clone, Default)]
pub struct AstSpanFacts {
    /// Maps an enclosing declaration/member/param `(span.start, span.end)` to its `Ident.span`.
    decl_name_spans: BTreeMap<(u32, u32), Span>,
    /// Maps `(enclosing_for_start, enclosing_for_end, binder_name)` to its exact `Ident.span`.
    loop_binder_spans: BTreeMap<(u32, u32, String), Span>,
    /// All non-builtin named type references `(type_name, ident_span)` across the document.
    pub type_name_refs: Vec<(String, Span)>,
    /// All qualified two-segment type references `((namespace, ns_span), (member, member_span))`.
    pub qualified_type_refs: Vec<((String, Span), (String, Span))>,
    /// All variant/ident paths occurring in `match` patterns.
    pub pattern_paths: Vec<AstPatternPath>,
}

impl AstSpanFacts {
    /// Walk `program` and collect exact declaration name spans, type-position references,
    /// and `match` pattern paths.
    #[must_use]
    pub fn collect(program: &Program, interner: &Interner) -> Self {
        let mut facts = Self::default();
        radix_module::syntax::Visitor::visit_program(
            &mut SpanVisitor {
                facts: &mut facts,
                interner,
            },
            program,
        );
        facts
    }

    /// Look up the exact identifier span for an AST declaration covering `enclosing`.
    #[must_use]
    pub fn decl_name_span(&self, enclosing: Span) -> Option<Span> {
        self.decl_name_spans
            .get(&(enclosing.start, enclosing.end))
            .copied()
    }

    /// Look up the exact identifier span for a named `for` loop binder or `apud` coordinate.
    #[must_use]
    pub fn loop_binder_span(&self, enclosing: Span, name: &str) -> Option<Span> {
        self.loop_binder_spans
            .get(&(enclosing.start, enclosing.end, name.to_owned()))
            .copied()
    }

    fn record_decl_name(&mut self, enclosing: Span, ident_span: Span) {
        self.decl_name_spans
            .insert((enclosing.start, enclosing.end), ident_span);
    }

    fn record_stmt(&mut self, stmt: &Stmt, interner: &Interner) {
        match &stmt.kind {
            StmtKind::Func(func) => {
                self.record_decl_name(stmt.span, func.name.span);
                self.record_func(func);
            }
            StmtKind::Class(class) => {
                self.record_decl_name(stmt.span, class.name.span);
                for tp in &class.type_params {
                    self.record_decl_name(tp.span, tp.name.span);
                }
                for contract in &class.implements {
                    self.type_name_refs.push((
                        interner.resolve(contract.name.name).to_owned(),
                        contract.name.span,
                    ));
                }
                for member in &class.members {
                    match &member.kind {
                        ClassMemberKind::Field(field) => {
                            self.record_decl_name(member.span, field.name.span)
                        }
                        ClassMemberKind::ConstSize { name, .. } => {
                            self.record_decl_name(member.span, name.span)
                        }
                        ClassMemberKind::Method(method) => {
                            self.record_decl_name(member.span, method.name.span);
                            self.record_func(method);
                        }
                    }
                }
            }
            StmtKind::Interface(iface) => {
                self.record_decl_name(stmt.span, iface.name.span);
                for tp in &iface.type_params {
                    self.record_decl_name(tp.span, tp.name.span);
                }
                for size in &iface.sizes {
                    self.record_decl_name(size.span, size.name.span);
                }
                for method in &iface.methods {
                    self.record_decl_name(method.span, method.name.span);
                    for param in &method.params {
                        self.record_decl_name(param.span, param.name.span);
                    }
                }
            }
            StmtKind::Enum(enm) => {
                self.record_decl_name(stmt.span, enm.name.span);
                for member in &enm.members {
                    self.record_decl_name(member.span, member.name.span);
                }
            }
            StmtKind::Union(union) => {
                self.record_decl_name(stmt.span, union.name.span);
                for tp in &union.type_params {
                    self.record_decl_name(tp.span, tp.name.span);
                }
                for variant in &union.variants {
                    self.record_decl_name(variant.span, variant.name.span);
                }
            }
            StmtKind::TypeAlias(alias) => {
                self.record_decl_name(stmt.span, alias.name.span);
                for tp in &alias.type_params {
                    self.record_decl_name(tp.span, tp.name.span);
                }
            }
            StmtKind::Schema(schema) => self.record_decl_name(stmt.span, schema.name.span),
            StmtKind::Space(space) => {
                self.record_decl_name(stmt.span, space.name.span);
                for tp in &space.type_params {
                    self.record_decl_name(tp.span, tp.name.span);
                }
            }
            StmtKind::Var(var) => {
                if let BindingPattern::Ident(ident) = &var.binding {
                    self.record_decl_name(stmt.span, ident.span);
                }
            }
            StmtKind::If(if_stmt) => self.record_if_catches(if_stmt),
            StmtKind::Do(stmt) => self.record_catch(stmt.catch.as_ref()),
            StmtKind::Switch(stmt) => self.record_catch(stmt.catch.as_ref()),
            StmtKind::For(for_stmt) => {
                self.record_catch(for_stmt.catch.as_ref());
                for ident in for_stmt
                    .bindings
                    .iter()
                    .flatten()
                    .filter_map(|pat| match pat {
                        BindingPattern::Ident(ident) => Some(ident),
                        _ => None,
                    })
                    .chain(for_stmt.apud.iter().flatten().flat_map(|coord| {
                        coord.label.iter().chain(std::iter::once(&coord.binding))
                    }))
                {
                    self.loop_binder_spans.insert(
                        (
                            stmt.span.start,
                            stmt.span.end,
                            interner.resolve(ident.name).to_owned(),
                        ),
                        ident.span,
                    );
                }
            }
            StmtKind::Match(match_stmt) => {
                for arm in &match_stmt.arms {
                    for pattern in &arm.patterns {
                        self.visit_pattern(pattern, interner);
                    }
                }
            }
            _ => {}
        }
    }

    fn record_catch(&mut self, catch: Option<&CatchClause>) {
        if let Some(catch) = catch {
            self.record_decl_name(catch.span, catch.binding.span);
        }
    }

    fn record_if_catches(&mut self, stmt: &IfStmt) {
        self.record_catch(stmt.catch.as_ref());
        match &stmt.else_ {
            Some(ElseClause::ElseIf { stmt, .. }) => self.record_if_catches(stmt),
            Some(ElseClause::Block { catch, .. } | ElseClause::Stmt { catch, .. }) => {
                self.record_catch(catch.as_ref())
            }
            None => {}
        }
    }

    fn record_func(&mut self, func: &FuncDecl) {
        for tp in &func.type_params {
            self.record_decl_name(tp.span, tp.name.span);
        }
        for param in &func.params {
            self.record_decl_name(param.span, param.name.span);
        }
    }

    fn visit_pattern(&mut self, pattern: &Pattern, interner: &Interner) {
        match pattern {
            Pattern::Ident(ident, _) => {
                self.pattern_paths.push(AstPatternPath {
                    segments: vec![(interner.resolve(ident.name).to_owned(), ident.span)],
                });
            }
            Pattern::Path(path) => {
                let segments = path
                    .segments
                    .iter()
                    .map(|seg| (interner.resolve(seg.name).to_owned(), seg.span))
                    .collect();
                self.pattern_paths.push(AstPatternPath { segments });
            }
            Pattern::Type(_, _) => {}
            Pattern::Or(alts) => {
                for alt in alts {
                    self.visit_pattern(alt, interner);
                }
            }
            Pattern::Wildcard(_) | Pattern::Literal(_, _) | Pattern::NegatedLiteral(_, _) => {}
        }
    }

    fn visit_type_expr(&mut self, ty: &TypeExpr, interner: &Interner) {
        match &ty.kind {
            TypeExprKind::Named(ident, args) => {
                if ty.builtin_head.is_none() {
                    self.type_name_refs
                        .push((interner.resolve(ident.name).to_owned(), ident.span));
                }
                for arg in args {
                    if let GenericArgExpr::Type(inner) = arg {
                        self.visit_type_expr(inner, interner);
                    }
                }
            }
            TypeExprKind::Qualified(segments, args) => {
                if segments.len() == 2 {
                    self.qualified_type_refs.push((
                        (
                            interner.resolve(segments[0].name).to_owned(),
                            segments[0].span,
                        ),
                        (
                            interner.resolve(segments[1].name).to_owned(),
                            segments[1].span,
                        ),
                    ));
                } else if let Some(last) = segments.last() {
                    self.type_name_refs
                        .push((interner.resolve(last.name).to_owned(), last.span));
                }
                for arg in args {
                    if let GenericArgExpr::Type(inner) = arg {
                        self.visit_type_expr(inner, interner);
                    }
                }
            }
            TypeExprKind::Tensor(elem, _)
            | TypeExprKind::Sparse(elem, _)
            | TypeExprKind::Vector(elem, _)
            | TypeExprKind::Matrix(elem, _)
            | TypeExprKind::Atomic(elem) => {
                self.visit_type_expr(elem, interner);
            }
            TypeExprKind::PromiseFailable(ok, err) => {
                self.visit_type_expr(ok, interner);
                self.visit_type_expr(err, interner);
            }
            TypeExprKind::AsyncCursor(item, err) => {
                self.visit_type_expr(item, interner);
                if let Some(err) = err {
                    self.visit_type_expr(err, interner);
                }
            }
            TypeExprKind::Func(func_ty) => {
                for param in &func_ty.params {
                    self.visit_type_expr(param, interner);
                }
                self.visit_type_expr(&func_ty.ret, interner);
                if let Some(err) = &func_ty.err {
                    self.visit_type_expr(err, interner);
                }
            }
            TypeExprKind::Union(members) | TypeExprKind::Intersection(members) => {
                for member in members {
                    self.visit_type_expr(member, interner);
                }
            }
            _ => {}
        }
    }
}

struct SpanVisitor<'a> {
    facts: &'a mut AstSpanFacts,
    interner: &'a Interner,
}

impl radix_module::syntax::Visitor for SpanVisitor<'_> {
    fn visit_stmt(&mut self, stmt: &Stmt) {
        self.facts.record_stmt(stmt, self.interner);
        radix_module::syntax::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &Expr) {
        if let ExprKind::Closure(closure) = &expr.kind {
            for param in &closure.params {
                self.facts.record_decl_name(param.span, param.name.span);
            }
            if let ClosureBody::Do(body) = &closure.body {
                self.facts.record_catch(body.catch.as_ref());
            }
        }
        radix_module::syntax::walk_expr(self, expr);
    }

    fn visit_type_expr(&mut self, ty: &TypeExpr) {
        self.facts.visit_type_expr(ty, self.interner);
    }
}
