//! Register generated backward-companion names between declaration collection and resolution.
//!
//! Reads top-level functions in a parsed `Program`, using the same interner and resolver as
//! `passes::collect` and `passes::resolve`. Functions with a parsed backward annotation and an AIR
//! lane receive untyped function symbols and a `CompanionPredeclarations` side table. A braced
//! `forward_saved` request also binds its forward-with-saves name and, when `saves_type` names
//! it, the opaque saves type's name. No HIR or
//! companion bodies are produced here: `radix_lane::collect` validates annotations and reuses these
//! identities, and `companion_signature` attaches types after HIR lowering.
//!
//! Companion IDs use the high-bit namespace (`0x8000_0000 | index`) shared with
//! `RadixLaneMetadata`; they are local semantic identities, not persistent source IDs. Allocation
//! starts at index zero on each call, without consulting the resolver's ordinary-ID allocator.
//! Callers must keep the synthetic range unused and indices below `0x7fff_ffff` (which would encode
//! `DefId::INVALID`); the wrapping counter neither checks collisions by ID nor rejects exhaustion.
//! The primal name must already be visible; an absent name is silently skipped, without checking
//! its symbol kind.
//!
//! Annotation-parser findings are discarded so `radix_lane::collect` owns their diagnostics. Name
//! insertion failures accumulate as structured errors with default spans. Successful insertions
//! remain in the resolver even on failure, but the partial side table is not returned. There is no
//! rollback, file access, process execution, or body generation.

use crate::radix_lane;
use crate::{Resolver, SemanticError, SemanticErrorKind, Symbol, SymbolKind};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol as LexSymbol};
use radix_syntax::{Annotation, Program, StmtKind};

/// Pre-resolve companion identities to pass unchanged to `radix_lane::collect`.
///
/// Symbols belong to the parsed program's interner and IDs to its resolver. The default value has
/// no registered names; the counter field alone cannot distinguish an empty batch from index zero.
#[derive(Debug, Clone, Default)]
pub struct CompanionPredeclarations {
    /// Successfully registered companion names mapped to their synthetic function identities.
    /// An empty map means no companion name was registered, not that annotations were validated.
    pub by_name: FxHashMap<LexSymbol, DefId>,
    /// Each saved pair's opaque saves-type identity, keyed by its `forward_saved` name.
    /// The type is `Type::Struct(id)`, declared by nobody: the compiler owns its layout.
    pub saves_types: FxHashMap<LexSymbol, DefId>,
    /// On an unexhausted allocation range, the highest attempted index before the high-bit tag;
    /// zero also represents an empty batch. The consumer seeds its next index with this value plus
    /// one, so an empty batch still seeds index one. This is not a count of entries in `by_name`.
    /// Failed name insertions consume indices, though an error prevents returning the table.
    pub max_companion_index: u32,
}

/// Make backward companions visible to identifier resolution without creating function bodies.
///
/// Call after declaration collection, in the scope holding the program's top-level functions, and
/// before resolution. `program`, `resolver`, and `interner` must describe the same analysis. Only
/// top-level function statements are considered; statement and declaration annotations are
/// combined. Successful symbols have `ty: None`, are immutable, and carry a default span because
/// there is no source declaration for the generated function. The returned table preserves their
/// identities for metadata collection. This is a one-shot registration pass, not an idempotent
/// update.
///
/// # Errors
///
/// Returns `DefinitionDuplicate` findings with issue `companion_name_collision` when resolver
/// insertion refuses a name in the current scope. The resolver's function-over-locale-type-alias
/// exception still applies. Earlier successful insertions remain in `resolver`, but no partial
/// table is returned. Annotation-parser findings are ignored here; `radix_lane::collect` reports
/// them. A parsed lane/backward pair may therefore be registered before later validation rejects
/// it. Allocation does not advance the resolver's ordinary definition counter.
///
/// # Panics
///
/// May panic when annotation parsing or collision reporting resolves a symbol outside `interner`.
/// The caller must supply symbols from this analysis; this is not source-error recovery.
pub fn predeclare(
    program: &Program,
    resolver: &mut Resolver,
    interner: &Interner,
) -> Result<CompanionPredeclarations, Vec<SemanticError>> {
    let mut errors = Vec::new();
    let mut next_companion_id: u32 = 0;
    let mut by_name: FxHashMap<LexSymbol, DefId> = FxHashMap::default();
    let mut saves_types: FxHashMap<LexSymbol, DefId> = FxHashMap::default();

    for stmt in &program.statements {
        let StmtKind::Func(decl) = &stmt.kind else {
            continue;
        };

        // Both AST attachment sites contribute to the same directive set used by metadata
        // collection.
        let annotations: Vec<&Annotation> = stmt
            .annotations
            .iter()
            .chain(decl.annotations.iter())
            .collect();

        // Reuse the existing annotation parsers — throw away their errors
        // because `radix_lane::collect` owns full error reporting.
        let mut throwaway = Vec::new();

        let lane =
            radix_lane::collect_lane_from_annotations(&annotations, interner, &mut throwaway);
        let backward =
            radix_lane::collect_backward_from_annotations(&annotations, interner, &mut throwaway);

        // Only a parsed backward directive paired with the AIR lane has a generated name to bind.
        let Some(backward) = backward else { continue };
        if lane != Some(radix_lane::RadixLane::Air) {
            continue;
        }

        // This is only a name-availability guard, not a second validation of the primal's kind.
        // Normal callers already collected the function in this scope; diagnostics for a bad
        // declaration remain with collection/resolution.
        let Some(_primal_def_id) = resolver.lookup(decl.name.name) else {
            // Should not happen: collect already registered this name.
            continue;
        };

        // Reserve the same ID namespace as later metadata allocation, even if insertion fails.
        let companion_def_id = DefId(next_companion_id | 0x8000_0000);
        next_companion_id = next_companion_id.wrapping_add(1);

        // Register the companion name so resolve can bind calls to it.
        let companion_symbol = Symbol {
            def_id: companion_def_id,
            name: backward.companion_name,
            kind: SymbolKind::Function,
            ty: None,
            mutable: false,
            span: Span::default(), // No single AST span for a synthetic declaration.
        };

        if let Err(dup) = resolver.define(companion_symbol) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::CompanionNameCollision,
                    SemanticErrorKind::DefinitionDuplicate,
                    Span::default(),
                )
                .with_arg("name", interner.resolve(dup).to_string()),
            );
            continue;
        }

        by_name.insert(backward.companion_name, companion_def_id);

        // A saved pair adds its forward-with-saves companion and, behind it, the
        // opaque saves bundle type. A `saves_type` name binds that type in the same
        // scope so programs can spell it; its identity is the type's own.
        let Some(forward_saved) = &backward.forward_saved else {
            continue;
        };
        let forward_def_id = DefId(next_companion_id | 0x8000_0000);
        next_companion_id = next_companion_id.wrapping_add(1);
        let saves_def_id = DefId(next_companion_id | 0x8000_0000);
        next_companion_id = next_companion_id.wrapping_add(1);
        let register = |resolver: &mut Resolver, name, def_id, kind| {
            let symbol = Symbol {
                def_id,
                name,
                kind,
                ty: None,
                mutable: false,
                span: Span::default(),
            };
            resolver.define(symbol).map_err(|dup| {
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::CompanionNameCollision,
                    SemanticErrorKind::DefinitionDuplicate,
                    Span::default(),
                )
                .with_arg("name", interner.resolve(dup).to_string())
            })
        };
        if let Err(error) = register(
            resolver,
            forward_saved.companion_name,
            forward_def_id,
            SymbolKind::Function,
        ) {
            errors.push(error);
            continue;
        }
        if let Some(saves_type) = forward_saved.saves_type
            && let Err(error) = register(resolver, saves_type, saves_def_id, SymbolKind::Struct)
        {
            errors.push(error);
            continue;
        }
        by_name.insert(forward_saved.companion_name, forward_def_id);
        saves_types.insert(forward_saved.companion_name, saves_def_id);
    }

    let max_companion_index = next_companion_id.saturating_sub(1);

    if errors.is_empty() {
        Ok(CompanionPredeclarations {
            by_name,
            saves_types,
            max_companion_index,
        })
    } else {
        Err(errors)
    }
}
