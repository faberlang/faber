//! Semantic registration, conservative usage detection, and HIR declaration synthesis for `forma`.
//!
//! The builtin is a non-generic struct with required fields `template: textus` and
//! `params: lista<valor>`. Registration records its identity and field symbols on the resolver;
//! `lower::expr` uses those rows to construct captured templates. Lexing and template argument
//! validation live elsewhere; this module neither renders templates nor runs user code.
//!
//! Resolver, type table, syntax symbols, and interner must come from one analysis. Registration
//! precedes declaration collection; the gateway runs the usage scan at the end of HIR lowering
//! and appends the declaration only when needed. Injection reuses the registered struct ID but
//! allocates fresh field IDs, with default spans and a placeholder HIR ID rather than source sites.
//! Existing bindings/items and missing registration metadata are skipped without diagnostics.
//! An incomplete depth-limited scan conservatively requests injection once registration exists.
//! Effects are confined to in-memory compiler state: no files, tools, or runtime rendering.

use std::collections::HashSet;

use crate::{Primitive, Resolver, SymbolKind, Type, TypeId, TypeTable};
use radix_hir::{DefId, HirField, HirId, HirItem, HirItemKind, HirStruct};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::BuiltinTypeHead;

// Canonical names stored in semantic metadata, independent of reader aliases.
const FORMA_NAME: &str = BuiltinTypeHead::Template.canonical_name();
const TEMPLATE_FIELD: &str = "template";
const PARAMS_FIELD: &str = "params";

/// Register the `forma` struct identity and its two field-name symbols.
///
/// Call before user declaration collection with a coherent resolver, type table, and interner.
/// The identity uses the builtin allocation range, leaving the ordinary definition counter
/// unchanged. When `bind_name` is false the identity is registered without a lexical binding.
/// Otherwise a preexisting type binding is skipped, even when it is not this builtin. If
/// `Resolver::define` fails, registration returns silently without installing the builtin rows;
/// the already allocated ID and interned struct type are not rolled back. No HIR is appended.
pub fn register(
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
    bind_name: bool,
) {
    let name = interner.intern(FORMA_NAME);
    if bind_name && resolver.lookup_type(name).is_some() {
        return;
    }

    let def_id = resolver.fresh_builtin_def_id();
    let symbol = crate::Symbol {
        def_id,
        name,
        kind: SymbolKind::Struct,
        ty: Some(types.intern(Type::Struct(def_id))),
        mutable: false,
        span: Span::default(),
    };
    if bind_name {
        if resolver.define(symbol).is_err() {
            return;
        }
    } else {
        resolver.register_unbound_symbol(symbol);
    }
    resolver.register_builtin_forma(
        def_id,
        interner.intern(TEMPLATE_FIELD),
        interner.intern(PARAMS_FIELD),
    );
}

/// Lookup the builtin `forma` definition id.
///
/// `None` until [`register`] has run for this resolver (or when registration
/// declined because the name was already taken).
#[must_use]
pub fn def_id(resolver: &Resolver) -> Option<DefId> {
    resolver.builtin_forma_def_id()
}

/// Return the registered `template` symbol in the resolver's analysis interner.
///
/// `None` means registration never installed the builtin field row, including a skipped or
/// rejected registration. This does not look up an arbitrary field with the same spelling.
pub(crate) fn template_field(resolver: &Resolver) -> Option<Symbol> {
    resolver.builtin_forma_template_field()
}

/// Return the registered `params` symbol, or `None` when its builtin row was not installed.
///
/// The returned symbol belongs to the same interner as the resolver's other names.
pub(crate) fn params_field(resolver: &Resolver) -> Option<Symbol> {
    resolver.builtin_forma_params_field()
}

/// Intern the nominal struct type used by a captured-template constructor.
///
/// The caller supplies the registered `forma` definition from this analysis; no identity or
/// field validation occurs here. The returned ID belongs to `types`.
pub(crate) fn type_id(types: &mut TypeTable, def_id: DefId) -> TypeId {
    types.intern(Type::Struct(def_id))
}

/// Return whether parsed source references captured `forma` templates.
///
/// Returns `false` immediately if the resolver lacks the builtin identity or its symbol row.
/// Otherwise, returns `true` when the program contains a template type, literal, or a non-member reference
/// to the name `forma`. Member positions (`expr.forma`, optional chains,
/// non-null accesses) are deliberately excluded: those name properties and
/// methods — the tensor reshape member shares this spelling — and must not
/// pull the builtin struct into HIR. This is a spelling scan, not resolved-use analysis: other
/// identifier positions visited by the syntax walker can conservatively count as uses. Syntax
/// and resolver symbols must share an interner; the program is borrowed without mutation.
///
/// Answers fail-closed: if the walker refuses to descend past its depth limit
/// the scan is incomplete, so the builtin item is injected rather than reporting
/// "not used" for a subtree that was never read. The depth failure stays local to this scan;
/// the boolean API emits no diagnostic and does not expose the refused depth.
#[must_use]
pub fn program_uses_forma(program: &radix_syntax::Program, resolver: &Resolver) -> bool {
    program_uses_template_with_names(program, resolver, true)
}

pub(super) fn program_uses_template_with_names(
    program: &radix_syntax::Program,
    resolver: &Resolver,
    scan_names: bool,
) -> bool {
    use radix_syntax::{DepthExceeded, ExprKind, Literal, Program, Visitor, walk_expr, walk_stmt};

    // Addresses distinguish identical spellings at different syntax sites. The program stays
    // immutably borrowed throughout this visitor, so member identifiers cannot move or be reused.
    struct FormaUsageVisitor {
        forma_name: Symbol,
        scan_names: bool,
        found: bool,
        /// Pointers to member-name identifiers, which never name the genus.
        member_names: HashSet<*const radix_syntax::Ident>,
        /// Depth the walker refused to enter, if it stopped short.
        depth_exceeded: Option<DepthExceeded>,
    }

    impl FormaUsageVisitor {
        /// Walk the program, stopping at the first `forma` reference.
        fn scan(&mut self, program: &Program) {
            for stmt in &program.statements {
                self.visit_stmt(stmt);
                if self.found {
                    break;
                }
            }
        }

        /// Record `ident` as a member name so `visit_ident` ignores it.
        fn note_member_name(&mut self, ident: &radix_syntax::Ident) {
            self.member_names.insert(std::ptr::from_ref(ident));
        }
    }

    impl Visitor for FormaUsageVisitor {
        fn on_depth_exceeded(&mut self, exceeded: DepthExceeded) {
            self.depth_exceeded = Some(exceeded);
        }

        fn visit_stmt(&mut self, stmt: &radix_syntax::Stmt) {
            if self.found {
                return;
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &radix_syntax::Expr) {
            if self.found {
                return;
            }
            match &expr.kind {
                ExprKind::Literal(Literal::Template(_)) => {
                    self.found = true;
                    return;
                }
                // A member name is a property or method name, never a reference
                // to the builtin genus: the Latin spelling of `reshape` is
                // `.forma(...)`, and it must not inject the struct. Record the
                // name's address so `visit_ident` skips exactly that site while
                // `walk_expr` keeps its depth guard.
                ExprKind::Member(member) => {
                    self.note_member_name(&member.member);
                }
                ExprKind::OptionalChain(opt) => {
                    if let radix_syntax::OptionalChainKind::Member(ident) = &opt.chain {
                        self.note_member_name(ident);
                    }
                }
                ExprKind::NonNull(non_null) => {
                    if let radix_syntax::NonNullKind::Member(ident) = &non_null.chain {
                        self.note_member_name(ident);
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }

        fn visit_type_expr(&mut self, ty: &radix_syntax::TypeExpr) {
            if ty.builtin_head == Some(radix_syntax::SyntaxBuiltinTypeHead::Template) {
                self.found = true;
                return;
            }
            radix_syntax::walk_type_expr(self, ty);
        }

        fn visit_ident(&mut self, ident: &radix_syntax::Ident) {
            if self.scan_names
                && ident.name == self.forma_name
                && !self.member_names.contains(&std::ptr::from_ref(ident))
            {
                self.found = true;
            }
        }
    }

    let Some(def_id) = def_id(resolver) else {
        return false;
    };
    let Some(symbol) = resolver.get_symbol(def_id) else {
        return false;
    };

    let mut visitor = FormaUsageVisitor {
        forma_name: symbol.name,
        scan_names,
        found: false,
        member_names: HashSet::new(),
        depth_exceeded: None,
    };
    visitor.scan(program);
    visitor.found || visitor.depth_exceeded.is_some()
}

/// Append the builtin `forma` struct item to lowered HIR when needed for
/// codegen.
///
/// Precondition: the caller (`builtins::inject_hir_items`) has already run
/// the usage scan and decided the program needs the builtin; this function
/// only re-checks cheap guards — the item is not already present, and the
/// registered field symbols exist. The field types are fixed (`textus`,
/// `lista<valor>`), so the item carries no type parameters. Like the other
/// injected builtins it has a default span and the placeholder `HirId(0)`:
/// no authored source site exists for it. Missing identity or field rows silently skip injection.
/// All inputs must share the resolver's analysis; new field IDs use its ordinary counter. The
/// fields have no default initializer, and empty method/interface lists declare no extra behavior.
/// This constructs a declaration, not a proof that the resulting module has been typechecked.
pub fn inject_hir_item(
    items: &mut Vec<HirItem>,
    resolver: &mut Resolver,
    types: &mut TypeTable,
    interner: &mut Interner,
) {
    let Some(def_id) = def_id(resolver) else {
        return;
    };

    if items.iter().any(|item| item.def_id == def_id) {
        return;
    }

    let Some(template_name) = template_field(resolver) else {
        return;
    };
    let Some(params_name) = params_field(resolver) else {
        return;
    };

    let text = types.primitive(Primitive::String);
    let value = types.primitive(Primitive::Value);
    let params_ty = types.array(value);

    let strukt = HirStruct {
        name: interner.intern(FORMA_NAME),
        type_params: Vec::new(),
        fields: vec![
            HirField {
                def_id: resolver.fresh_def_id(),
                name: template_name,
                ty: text,
                sponte: false,
                modifier: None,
                annotations: Vec::new(),
                init: None,
                span: Span::default(),
            },
            HirField {
                def_id: resolver.fresh_def_id(),
                name: params_name,
                ty: params_ty,
                sponte: false,
                modifier: None,
                annotations: Vec::new(),
                init: None,
                span: Span::default(),
            },
        ],
        methods: Vec::new(),
        implements: Vec::new(),
    };

    items.push(HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id,
        kind: HirItemKind::Struct(strukt),
        span: Span::default(),
    });
}

// Focused tests cover conservative depth handling and member-name exclusion.
#[cfg(test)]
#[path = "template_usage_budget_test.rs"]
mod forma_usage_budget_test;
