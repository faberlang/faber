//! Declaration-only `@ nondum` filtering at the HIR emission boundary.
//!
//! These queries and filters recognize bodiless free functions and product-type
//! methods by normalized annotation family. They consume HIR and its matching
//! interner, returning a predicate, a borrowed-or-cloned emission view, or an
//! in-place pruned module. They do not interpret target/reason fields or replace
//! semantic availability checks in `radix-semantic`.
//!
//! Filtering preserves surviving node identities and order, leaving entry and
//! interface signatures intact. It does not update analysis or presentation
//! sidecars: keep the original module for interface extraction and source
//! re-emission in `radix-hir-faber`. `radix-module` codegen uses the pruned view;
//! `radix-mir-lower` uses the item/method predicates while selecting declarations.
//! No diagnostics or I/O occur. Annotation symbols must belong to the supplied
//! interner; resolving an out-of-range family symbol panics.

use crate::{HirItem, HirItemKind, HirMethod, HirModule};
use radix_lexer::Interner;
use std::borrow::Cow;

/// Canonical annotation family used after reader-locale normalization.
const NONDUM_FAMILY: &str = "nondum";

/// Match only the family name; target/reason fields do not affect declaration filtering.
///
/// An empty annotation list does not match. Family symbols must belong to
/// `interner`; resolving an out-of-range symbol panics.
fn has_nondum(annotations: &[crate::HirAnnotation], interner: &Interner) -> bool {
    annotations
        .iter()
        .any(|annotation| interner.resolve(annotation.family) == NONDUM_FAMILY)
}

impl HirItem {
    /// Whether this item is a bodiless free function annotated with `@ nondum`.
    ///
    /// Requires the interner that owns the annotation symbols. Non-function
    /// items, unannotated declarations, and functions with a body return `false`,
    /// even if that body is empty. Annotation target/reason fields are ignored;
    /// this is an emission filter, not a target-availability query.
    ///
    /// # Panics
    ///
    /// Panics if an inspected annotation family symbol is out of range for
    /// `interner`. A different interner with in-range symbols can silently give
    /// the wrong answer and must not be substituted.
    #[must_use]
    pub fn is_unavailable_declaration(&self, interner: &Interner) -> bool {
        let HirItemKind::Function(function) = &self.kind else {
            return false;
        };
        function.body.is_none() && has_nondum(&self.annotations, interner)
    }
}

impl HirMethod {
    /// Whether this method is bodiless and annotated with `@ nondum`.
    ///
    /// Uses the method's own annotations and the interner that owns their
    /// symbols. `None` for the function body denotes a declaration; `Some` of
    /// an empty block is still an implementation and returns `false`. Receiver
    /// mode and annotation target/reason fields do not affect the result.
    ///
    /// # Panics
    ///
    /// Panics if an inspected annotation family symbol is out of range for
    /// `interner`; callers must not substitute another module's interner.
    #[must_use]
    pub fn is_unavailable_declaration(&self, interner: &Interner) -> bool {
        self.func.body.is_none() && has_nondum(&self.annotations, interner)
    }
}

impl HirModule {
    /// Produce an emission view without declaration-only `@ nondum` functions or methods.
    ///
    /// Requires the interner that owns this module's annotation symbols. Returns
    /// `Cow::Borrowed` after one scan when no declarations qualify, including for
    /// an empty module. Otherwise clones the whole module, prunes the clone with
    /// [`HirModule::drop_unavailable_declarations`], and returns `Cow::Owned`.
    /// The original HIR and all external side tables are unchanged.
    ///
    /// Only top-level free functions and methods of top-level product types are
    /// candidates. Surviving order, entry metadata/body, and interface signatures
    /// are preserved; the result is not a newly analyzed or validated module.
    ///
    /// # Panics
    ///
    /// Panics if an inspected annotation family symbol is out of range for
    /// `interner`; using an unrelated interner can also silently misclassify items.
    #[must_use]
    pub fn without_unavailable_declarations(&self, interner: &Interner) -> Cow<'_, Self> {
        // Avoid an emission-only copy when there is nothing to remove.
        if !self.has_unavailable_declarations(interner) {
            return Cow::Borrowed(self);
        }
        let mut pruned = self.clone();
        pruned.drop_unavailable_declarations(interner);
        Cow::Owned(pruned)
    }

    /// Remove declaration-only `@ nondum` free functions and product-type methods in place.
    ///
    /// Requires this module's interner. Retains all other declarations in their
    /// existing order, including bodiless functions without the marker and
    /// marked functions with bodies. Interface methods and entry metadata/body
    /// are untouched. Empty modules and modules already pruned are unchanged.
    ///
    /// No analysis or presentation side table is repaired. Use a separate
    /// emission view when later consumers must retain the original interface
    /// or authored declarations.
    ///
    /// # Panics
    ///
    /// Panics if an inspected annotation family symbol is out of range for
    /// `interner`; this operation is not transactional if inspection panics.
    pub fn drop_unavailable_declarations(&mut self, interner: &Interner) {
        self.items
            .retain(|item| !item.is_unavailable_declaration(interner));
        for item in &mut self.items {
            if let HirItemKind::Struct(strukt) = &mut item.kind {
                strukt
                    .methods
                    .retain(|method| !method.is_unavailable_declaration(interner));
            }
        }
    }

    /// Probe exactly the free-function and product-method candidates the pruner removes.
    ///
    /// Keeping this scope aligned with pruning avoids cloning for declarations
    /// that the emission view intentionally retains, such as interface methods.
    fn has_unavailable_declarations(&self, interner: &Interner) -> bool {
        self.items.iter().any(|item| match &item.kind {
            HirItemKind::Struct(strukt) => strukt
                .methods
                .iter()
                .any(|method| method.is_unavailable_declaration(interner)),
            _ => item.is_unavailable_declaration(interner),
        })
    }
}
