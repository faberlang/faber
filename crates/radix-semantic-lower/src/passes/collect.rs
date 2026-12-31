//! Top-level declaration collection before AST name and type resolution.
//!
//! `collect` reads parser AST and mutates the caller's resolver in its current scope. The semantic
//! coordinator supplies the module/global scope after registering builtins and locale type
//! spellings. Names and spans must belong to the same source/interner as the resolver. New symbol
//! records have fresh resolver-local `DefId`s, no type, and `mutable == false`; later resolution
//! and HIR lowering establish declaration details. The accepted type-table argument is not read or
//! changed here. Definition allocation uses the resolver's user-ID counter, not HIR node IDs.
//!
//! This is a shallow declaration scan, not a body visitor or import loader. It registers named
//! declarations, parent-qualified enum/union variants, module import bindings, and selective-import
//! locals so later statements can refer forward. Variants do not occupy the bare-name scope. Import
//! aliases and inferred names select the caller-visible binding; checking exports against imported
//! interfaces and building schema columns belong to `resolve.rs` and the resolver's import
//! machinery.
//!
//! Errors accumulate in source traversal order while successfully inserted symbols remain visible;
//! even failed ordinary-symbol insertion can consume a definition ID. There is no rollback.
//! Default-name import ambiguity, duplicate selective aliases, disallowed scope collisions, and
//! unsupported top-level destructuring produce structured semantic errors. Existing module bindings
//! may be reused. The resolver also permits modules over type names, and functions/locals over
//! locale-pack type aliases; collection delegates these namespace exceptions to it.
//!
//! Next, `companion_predeclare` reserves generated function names and `resolve` checks AST uses.
//! The coordinator can gather more diagnostics but stops before HIR lowering on collection errors.
//! This pass neither reads imported files nor launches tools, and it does not validate other
//! top-level statement kinds.

use crate::{Resolver, SemanticError, SemanticErrorKind, Symbol, SymbolKind, TypeTable};
use radix_syntax::{Program, StmtKind};

/// Reserve top-level definition identities for subsequent AST resolution and HIR lowering.
///
/// Supply a parsed `program` and its resolver with the intended module scope current. Existing
/// builtin, locale-type, and preseeded module bindings are allowed; this pass does not create or
/// exit a scope. `program` is read-only, `_types` is unchanged, and successful definitions are
/// inserted with no type information. Imports bind aliases when present, otherwise their selected
/// names; selective members become local symbols rather than module namespace symbols.
///
/// `Ok(())` means only that collection found no errors, not that names, types, imports, or
/// executable statements are valid. Repeated collection is not generally idempotent: module
/// bindings can be reused, but ordinary declarations collide. Enum/union variants are unique within
/// their parent, not across unrelated parents. Unsupported top-level statements are left for later
/// phases.
///
/// # Errors
///
/// Returns a nonempty list of structured `SemanticError`s for duplicates, ambiguous inferred import
/// names, repeated selective aliases, or a top-level variable pattern other than one identifier.
/// Processing continues after errors, retaining earlier and later successful insertions in
/// `resolver`; callers must not lower this partial state as if collection had succeeded.
///
/// # Panics
///
/// The resolver's user-ID counter must remain in its allocation band. Its unchecked increment
/// can panic on `u32` overflow with overflow checks enabled; this pass adds no exhaustion check.
pub fn collect(
    program: &Program,
    resolver: &mut Resolver,
    _types: &mut TypeTable,
) -> Result<(), Vec<SemanticError>> {
    let mut errors = Vec::new();
    // Namespace bindings introduced by this file's imports, with whether each
    // is a default (path- or `regio`-derived) name. Two imports that would
    // bind the same default name are ambiguous; an explicit alias disambiguates them.
    // This list tracks named/wildcard namespace imports, not selective local imports. Keep an
    // attempted binding even if resolver insertion fails: a later default-name collision is still
    // ambiguous in this source, independently of the earlier scope error.
    let mut import_bindings: Vec<(radix_lexer::Symbol, bool)> = Vec::new();

    for stmt in &program.statements {
        match &stmt.kind {
            StmtKind::Var(decl) => {
                if let radix_syntax::BindingPattern::Ident(ident) = &decl.binding {
                    define_symbol(
                        resolver,
                        &mut errors,
                        ident.name,
                        ident.span,
                        SymbolKind::Local,
                    );
                } else {
                    errors.push(SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::TopLevelIdentifierBinding,
                        SemanticErrorKind::LoweringError,
                        stmt.span,
                    ));
                }
            }
            StmtKind::SizeDecl(decl) if decl.is_static => {
                define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Local,
                );
            }
            StmtKind::Func(decl) => {
                define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Function,
                );
            }
            StmtKind::Class(decl) => {
                define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Struct,
                );
            }
            StmtKind::Interface(decl) => {
                define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Interface,
                );
            }
            StmtKind::TypeAlias(decl) => {
                define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::TypeAlias,
                );
            }
            StmtKind::Schema(decl) => {
                // Only the schema's type identity is needed for forward references here;
                // resolve owns its ordered column metadata, not a runtime value binding.
                define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Schema,
                );
            }
            StmtKind::Space(decl) => {
                if let Some(space_def) = define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Space,
                ) {
                    resolver.ensure_space_metadata(space_def);
                    resolver.register_space_witness_kinds(
                        space_def,
                        decl.type_params
                            .iter()
                            .map(|param| param.space_kind)
                            .collect(),
                    );
                    if decl.derived.is_some() {
                        resolver.register_space_derived(space_def, Vec::new());
                    }
                    for axis in &decl.axes {
                        let _ = resolver.define_space_axis(space_def, axis.name.name, axis.span);
                    }
                    for method in &decl.methods {
                        let _ =
                            resolver.define_space_method(space_def, method.name.name, method.span);
                    }
                }
            }
            StmtKind::Enum(decl) => {
                let enum_def = define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Enum,
                );
                // Variant insertion needs a valid parent; a duplicate enum name must not attach
                // this declaration's members to the earlier definition.
                for member in &decl.members {
                    if let Some(enum_def) = enum_def
                        && resolver
                            .define_variant(enum_def, member.name.name, member.name.span)
                            .is_none()
                    {
                        duplicate_definition_error(&mut errors, member.name.span);
                    }
                }
            }
            StmtKind::Union(decl) => {
                let enum_def = define_symbol(
                    resolver,
                    &mut errors,
                    decl.name.name,
                    decl.name.span,
                    SymbolKind::Enum,
                );
                // A union uses the same parent-qualified variant namespace as an enum, so equal
                // variant spellings in different parents need not collide.
                for variant in &decl.variants {
                    if let Some(enum_def) = enum_def
                        && resolver
                            .define_variant(enum_def, variant.name.name, variant.name.span)
                            .is_none()
                    {
                        duplicate_definition_error(&mut errors, variant.name.span);
                    }
                }
            }
            StmtKind::Import(decl) => match &decl.kind {
                radix_syntax::ImportKind::Named {
                    name,
                    alias,
                    inferred,
                } => {
                    let binding = alias.as_ref().unwrap_or(name);
                    let is_default = *inferred && alias.is_none();
                    if default_import_name_collides(&import_bindings, binding.name, is_default) {
                        errors.push(SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::DefaultImportNameCollision,
                            SemanticErrorKind::DefinitionDuplicate,
                            binding.span,
                        ));
                        continue;
                    }
                    import_bindings.push((binding.name, is_default));
                    define_import_symbol(
                        resolver,
                        &mut errors,
                        binding.name,
                        binding.span,
                        is_default,
                    );
                }
                radix_syntax::ImportKind::Wildcard { alias } => {
                    if default_import_name_collides(&import_bindings, alias.name, false) {
                        errors.push(SemanticError::from_id(
                            radix_diagnostics::DiagnosticId::DefaultImportNameCollision,
                            SemanticErrorKind::DefinitionDuplicate,
                            alias.span,
                        ));
                        continue;
                    }
                    import_bindings.push((alias.name, false));
                    define_import_symbol(resolver, &mut errors, alias.name, alias.span, false);
                }
                // Selective members need local identities before resolution checks the imported
                // interface. Detect duplicate aliases within this list separately so that error
                // keeps its specific issue instead of becoming a generic scope collision.
                radix_syntax::ImportKind::Selective { members } => {
                    let mut bound = Vec::new();
                    for member in members {
                        let binding = member.alias.as_ref().unwrap_or(&member.name);
                        if bound.contains(&binding.name) {
                            errors.push(SemanticError::from_id(
                                radix_diagnostics::DiagnosticId::SelectiveImportDuplicateAlias,
                                SemanticErrorKind::DefinitionDuplicate,
                                binding.span,
                            ));
                            continue;
                        }
                        bound.push(binding.name);
                        define_symbol(
                            resolver,
                            &mut errors,
                            binding.name,
                            binding.span,
                            SymbolKind::Local,
                        );
                    }
                }
            },
            _ => {}
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Whether an import binding repeats an earlier import's name where at least
/// one of the two is an inferred default rather than an explicitly selected binding.
///
/// Explicit/explicit repeats do not trigger default-name ambiguity: module bindings may be reused
/// by `define_import_symbol`. `earlier` contains namespace-import attempts from this collection
/// call only; an empty list never collides.
fn default_import_name_collides(
    earlier: &[(radix_lexer::Symbol, bool)],
    name: radix_lexer::Symbol,
    is_default: bool,
) -> bool {
    earlier
        .iter()
        .any(|&(bound, bound_default)| bound == name && (is_default || bound_default))
}

/// Reuse a visible module binding or reserve a new namespace import symbol.
///
/// `inferred` selects the inferred-name collision diagnostic for an existing non-type value. Type
/// entries can be replaced by module bindings under the resolver's namespace policy. Reusing a
/// module is intentionally idempotent and does not verify that its import path matches this source.
fn define_import_symbol(
    resolver: &mut Resolver,
    errors: &mut Vec<SemanticError>,
    name: radix_lexer::Symbol,
    span: radix_lexer::Span,
    inferred: bool,
) {
    // Package assembly can pre-seed module imports. Re-collecting the same
    // module binding should remain idempotent, while user declarations still
    // collide normally through `define_symbol`.
    if let Some(existing) = resolver.lookup(name) {
        let existing_kind = resolver.get_symbol(existing).map(|symbol| symbol.kind);
        if existing_kind == Some(SymbolKind::Module) {
            return;
        }
        // A reader-pack type spelling (`json` in the `en` pack) occupies the
        // name in type position; a module import binds the value namespace and
        // may replace it (`bind_name_in_current_scope` allows Module over a
        // type-kind entry). Any other collision still fails closed.
        if !existing_kind.is_some_and(SymbolKind::is_type) && inferred {
            errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::InferredImportNameCollision,
                SemanticErrorKind::DefinitionDuplicate,
                span,
            ));
            return;
        }
    }

    define_symbol(resolver, errors, name, span, SymbolKind::Module);
}

/// Allocate an untyped, initially immutable symbol and attempt current-scope insertion.
///
/// `Some` is the fresh inserted identity. `None` appends a generic duplicate-definition diagnostic
/// without replacing the existing binding; the allocated ID is still consumed. Successful insertion
/// may shadow a locale-pack type alias under the resolver's value-name policy. Declaration-specific
/// type and mutability facts are deferred to resolution rather than inferred from `kind` here.
#[doc(hidden)]
pub fn define_symbol(
    resolver: &mut Resolver,
    errors: &mut Vec<SemanticError>,
    name: radix_lexer::Symbol,
    span: radix_lexer::Span,
    kind: SymbolKind,
) -> Option<radix_hir::DefId> {
    let def_id = resolver.fresh_def_id();
    let symbol = Symbol {
        def_id,
        name,
        kind,
        ty: None,
        mutable: false,
        span,
    };

    if resolver.define(symbol).is_err() {
        duplicate_definition_error(errors, span);
        None
    } else {
        Some(def_id)
    }
}

/// Raise SEM005 for a duplicate top-level or variant definition name.
fn duplicate_definition_error(errors: &mut Vec<SemanticError>, span: radix_lexer::Span) {
    errors.push(SemanticError::from_id(
        radix_diagnostics::DiagnosticId::DuplicateDefinition,
        SemanticErrorKind::DefinitionDuplicate,
        span,
    ));
}
