//! Select executable declarations from analyzed HIR items for MIR construction.
//!
//! `MirLowerer::lower` collects whole-module maps before constructing this visitor. Inputs
//! are source-ordered HIR items and the matching `BodyLoweringContext`; function signatures,
//! type IDs, symbols, and declaration metadata must come from that same analysis. This pass
//! delegates free functions and struct methods to `MirLowerer`, appending functions,
//! synthetic companions, and any diagnostics to its in-memory state.
//!
//! Unavailable declarations and generic AIR source templates are not executable bodies
//! here. Other declarations (including constants) emit no standalone MIR in this visitor;
//! their uses and metadata are handled by context collection and expression lowering.
//! Structs still contribute their methods in declaration order, with their enclosing struct
//! passed to receiver lowering. An empty item list is valid: entry-block lowering runs
//! separately after this pass in `lower.rs`, followed by whole-program processing/validation.
//!
//! This is selection, not another semantic walk: it does not descend into function bodies
//! with `HirVisitor` or independently validate declarations it skips. Delegated lowering
//! accumulates `MirError`s rather than returning a result from the visitor. There is no
//! file I/O, process launch, or execution of the produced MIR.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for lowering
use super::*;
use radix_hir::visit::HirVisitor;

/// Visitor that lowers the MIR-producing subset of HIR items.
///
/// The pass borrows whole-unit context collected before item lowering. It does
/// not discover semantic facts itself; it selects free functions and struct methods for
/// the main lowerer. The borrows keep the lowerer and its context maps together for the
/// visit; output and errors accumulate in `lowerer`, not in a returned program. Skipping a
/// declaration does not erase its metadata from the collected context and does not imply
/// that every use of that declaration has an implemented MIR route.
pub(super) struct ItemLoweringPass<'lowerer, 'unit, 'maps> {
    /// Destination for emitted functions and diagnostics; also supplies the analyzed HIR.
    lowerer: &'lowerer mut MirLowerer<'unit>,
    /// Previously collected maps used by every body selected during this visit.
    body_ctx: &'maps BodyLoweringContext<'maps, 'unit>,
}

impl<'lowerer, 'unit, 'maps> ItemLoweringPass<'lowerer, 'unit, 'maps> {
    /// Borrow a lowerer and the already-collected body context for its analyzed module.
    ///
    /// Both arguments must describe the same HIR, type arena, and symbols. Construction
    /// itself emits no functions or diagnostics.
    pub(super) fn new(
        lowerer: &'lowerer mut MirLowerer<'unit>,
        body_ctx: &'maps BodyLoweringContext<'maps, 'unit>,
    ) -> Self {
        Self { lowerer, body_ctx }
    }

    /// Visit source items in HIR order and lower the MIR-producing subset.
    ///
    /// Free functions and methods retain source traversal order, with synthetic functions
    /// inserted by the delegated lowerer next to their parent. An empty item list emits
    /// nothing here; it does not suppress the separately lowered module entry block.
    ///
    /// # Errors
    ///
    /// There is no per-item result or early-abort check. Delegated failures append errors
    /// to the lowerer and the walk continues; the outer pipeline rejects error-bearing output.
    /// Functions already appended before an error are not rolled back.
    pub(super) fn lower_items(&mut self) {
        let items = &self.lowerer.unit.hir.items;
        for item in items {
            self.visit_item(item);
        }
    }
}

impl HirVisitor for ItemLoweringPass<'_, '_, '_> {
    /// Select this declaration without recursively walking its children.
    ///
    /// Bodies must be visited by a fresh function builder, while methods require their
    /// enclosing struct's receiver metadata; the generic HIR walker supplies neither.
    fn visit_item(&mut self, item: &HirItem) {
        // A declaration-only `@ nondum` function or bodiless `answer ... external`
        // route contract has no Faber body to lower.
        if item.is_unavailable_declaration(self.lowerer.unit.interner)
            || item.is_external_route(self.lowerer.unit.interner)
        {
            return;
        }
        match &item.kind {
            HirItemKind::Function(function) => {
                // Generic AIR bodies are source templates. Their concrete
                // clones are planned before this pass and are the only AIR
                // functions eligible for MIR lowering; sending the symbolic
                // template through the ordinary MIR route would either
                // reject an AIR-only body or bypass the pre-AIR contract.
                if !function.type_params.is_empty()
                    && self.lowerer.unit.radix_lanes.lane_for(item.def_id) == Some(radix_semantic_core::RadixLane::Air)
                {
                    return;
                }
                self.lowerer.lower_function(item, function, self.body_ctx);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    // A declaration-only `@ nondum` method has no body to lower.
                    if method.is_unavailable_declaration(self.lowerer.unit.interner) {
                        continue;
                    }
                    self.lowerer
                        .lower_method(item, strukt, method, self.body_ctx);
                }
            }
            // These declarations have no standalone executable MIR item. Their absence
            // here is not a claim that expression lowering supports every possible use.
            HirItemKind::Enum(_)
            | HirItemKind::Interface(_)
            | HirItemKind::TypeAlias(_)
            | HirItemKind::Schema(_)
            | HirItemKind::Constant(_)
            | HirItemKind::Import(_)
            | HirItemKind::Space(_) => {}
        }
    }
}
