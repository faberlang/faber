//! Temporary dependency discovery for the Faber 1.x I/O compatibility forms.

use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_syntax::{
    Expr, ExprKind, NodeId, Program, Stmt, StmtKind, Visitor, walk_expr, walk_stmt,
};

use crate::{Resolver, Symbol, SymbolKind, TypeTable, passes};

/// Non-identifier import contract key, also the provider specifier.
pub const CONSOLE: &str = "norma:console";

/// Internal symbol, distinct from the specifier used by authored selective imports.
pub use radix_types::DEPRECATED_IO_CONSOLE_NAMESPACE as CONSOLE_NAMESPACE;

/// FABER-2-SUNSET: Find actual parser claims, including forms in inline bodies.
/// For line-only callers, use the ordinary shadowed-builtin resolution rule before asking
/// for a provider. Bare whole-input reads never need this interface.
pub fn required(program: &Program, interner: &Interner) -> Option<Span> {
    #[derive(Default)]
    struct Uses {
        output: Option<Span>,
        reads: Vec<(NodeId, Span)>,
    }
    impl Visitor for Uses {
        fn visit_stmt(&mut self, stmt: &Stmt) {
            if matches!(stmt.kind, StmtKind::Output(_)) {
                self.output.get_or_insert(stmt.span);
            } else if self.output.is_none() {
                walk_stmt(self, stmt);
            }
        }
        fn visit_expr(&mut self, expr: &Expr) {
            if let ExprKind::Read(read) = &expr.kind
                && read.is_line
            {
                self.reads.push((expr.id, expr.span));
            } else if self.output.is_none() {
                walk_expr(self, expr);
            }
        }
    }
    let mut uses = Uses::default();
    uses.visit_program(program);
    if uses.output.is_some() || uses.reads.is_empty() {
        return uses.output;
    }
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    // Only the shadow facts these throwaway passes record are read here; their
    // error lists belong to the real analysis, which runs afterwards.
    drop(passes::collect::collect(program, &mut resolver, &mut types));
    drop(passes::resolve::resolve(
        program,
        &mut resolver,
        interner,
        &mut types,
    ));
    uses.reads
        .into_iter()
        .find_map(|(id, span)| resolver.shadowed_builtin(id).is_none().then_some(span))
}

/// Register a consumer-local namespace identity, without declaring any source name.
pub(crate) fn register(resolver: &mut Resolver, interner: &mut Interner) -> Option<DefId> {
    let name = interner.lookup(CONSOLE_NAMESPACE)?;
    if !resolver.namespace_has_file_interface(name) {
        return None;
    }
    let def_id = resolver.fresh_def_id();
    Some(resolver.register_unbound_symbol(Symbol {
        def_id,
        name,
        kind: SymbolKind::Module,
        ty: None,
        mutable: false,
        span: Span::default(),
    }))
}
