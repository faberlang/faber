//! Default import binding names derived from a provider's `regio` declaration.
//!
//! The parser sees only the consumer and initially uses the final path segment
//! for an inferred name. Import discovery supplies a path-to-region-name map;
//! this module applies it to the consumer AST before binding-keyed export and
//! import surfaces are built. Explicit bindings and target-native imports are
//! left alone. The driver's `ModuleImportContract` carries the same map when
//! analysis parses the consumer again. The rewrite changes only the binding
//! symbol: source spans and the import path remain those of the consumer.
//!
//! Programs and symbols must share an interner. These helpers only inspect or
//! mutate in-memory syntax and intern replacement names: they do not discover
//! files, validate collisions, or emit diagnostics. Discovery lives in
//! `program::compile`; semantic collection diagnoses conflicting bindings.

use std::collections::BTreeMap;

use crate::lexer::Interner;
use crate::syntax::{ImportDecl, ImportKind, Program, StmtKind};

/// Return the authored `regio` name, or `None` when the program has no region.
///
/// `interner` must belong to this parsed program. The returned spelling is owned;
/// this query does not infer a region from a path or validate its uniqueness.
/// The spelling is the interner's identifier form (normally NFKC), not a source slice.
///
/// # Panics
///
/// Panics if the region name contains an out-of-range symbol for `interner`.
#[must_use]
pub fn program_region_name(program: &Program, interner: &Interner) -> Option<String> {
    program
        .region
        .as_ref()
        .map(|region| interner.resolve(region.name.name).to_owned())
}

/// Whether an import's binding is a default name nobody spelled.
///
/// Only these imports take the target's declared name; an explicit name or
/// `ut` alias always wins. This predicate tests the import kind only: callers
/// applying a rename must separately exclude target-native imports. Wildcard
/// and selective import forms never satisfy this predicate.
#[must_use]
pub fn import_takes_default_name(decl: &ImportDecl) -> bool {
    matches!(decl.kind, ImportKind::Named { alias: None, inferred: true, .. })
}

/// Rewrite default-named imports to the declared names in `names`.
///
/// `names` maps an import path spelling to its target's `regio` name. Imports
/// absent from the map keep their path-segment default. Keys are exact authored
/// path spellings, not canonical filesystem paths; an empty map is a no-op.
///
/// Only top-level, non-target-native imports with inferred, unaliased named
/// bindings are changed. `interner` must be the program's interner and receives
/// the replacement symbols. Collision checking belongs to later collection.
/// Replacement spellings use identifier NFKC interning, without parsing or
/// identifier validation here.
/// Applying the same map again keeps the same effective bindings; the `inferred`
/// flag is deliberately retained rather than turning the name into an authored one.
///
/// # Panics
///
/// Panics if a visited import path contains an out-of-range symbol for `interner`.
pub fn apply_default_import_names(program: &mut Program, interner: &mut Interner, names: &BTreeMap<String, String>) {
    if names.is_empty() {
        return;
    }
    for stmt in &mut program.statements {
        let StmtKind::Import(decl) = &mut stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            continue;
        }
        if !import_takes_default_name(decl) {
            continue;
        }
        let Some(declared) = names.get(interner.resolve(decl.path)) else {
            continue;
        };
        // Preserve the inferred posture and original span so source-preserving
        // consumers do not mistake this provider-derived name for an authored alias.
        let declared = interner.intern(declared);
        if let ImportKind::Named { name, .. } = &mut decl.kind {
            name.name = declared;
        }
    }
}

#[cfg(test)]
#[path = "default_import_test.rs"]
mod tests;
