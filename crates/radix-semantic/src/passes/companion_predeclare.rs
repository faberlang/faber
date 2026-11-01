//! Register generated backward-companion names between declaration collection and resolution.
//!
//! Reads top-level functions in a parsed `Program`, using the same interner and resolver as
//! `passes::collect` and `passes::resolve`. Functions with a parsed backward annotation and an AIR
//! lane receive untyped function symbols and a `CompanionPredeclarations` side table. No HIR or
//! companion bodies are produced here: `radix_lane::collect` validates annotations and reuses these
//! identities, and `companion_signature` attaches types after HIR lowering.
//!
//! Companion IDs use the high-bit namespace (`0x8000_0000 | index`) shared with
//! `RadixLaneMetadata`; they are local semantic identities, not persistent source IDs. The primal
//! must already be visible in the resolver's current scope; an absent primal is silently skipped.
//! Annotation-parser findings are discarded here so the later metadata collection owns those
//! diagnostics.
//!
//! INVARIANTS
//! ==========
//! - Companion `DefId`s use the `0x8000_0000` high-bit scheme shared with
//!   `RadixLaneMetadata::allocate_companion_def_id`.
//! - Only functions that carry **both** `@ radix lane "air"` and
//!   `@ radix backward "name"` are pre-registered.
//! - This pass does **not** emit diagnostics for malformed `@ radix`
//!   annotations — `radix_lane::collect` owns all error reporting for those.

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
    /// Highest attempted allocation index, before the high-bit tag, or zero for an empty batch.
    /// The consumer seeds its next index with this value plus one; failed name insertions still
    /// consume an index. This is not a count of entries in `by_name`.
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
/// Returns `DefinitionDuplicate` findings with issue `companion_name_collision` for names already
/// defined in the current scope. Earlier successful insertions remain in `resolver`, but no partial
/// table is returned. Annotation-parser findings are ignored here; `radix_lane::collect` reports
/// them. A parsed lane/backward pair may therefore be registered before later validation rejects
/// it.
pub fn predeclare(
    program: &Program,
    resolver: &mut Resolver,
    interner: &Interner,
) -> Result<CompanionPredeclarations, Vec<SemanticError>> {
    let mut errors = Vec::new();
    let mut next_companion_id: u32 = 0;
    let mut by_name: FxHashMap<LexSymbol, DefId> = FxHashMap::default();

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

        // The primal function was registered during `passes::collect` — its
        // DefId must be in scope.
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
                SemanticError::structured(SemanticErrorKind::DefinitionDuplicate, Span::default())
                    .with_arg("issue", "companion_name_collision")
                    .with_arg("name", interner.resolve(dup).to_string()),
            );
            continue;
        }

        by_name.insert(backward.companion_name, companion_def_id);
    }

    let max_companion_index = next_companion_id.saturating_sub(1);

    if errors.is_empty() {
        Ok(CompanionPredeclarations {
            by_name,
            max_companion_index,
        })
    } else {
        Err(errors)
    }
}
