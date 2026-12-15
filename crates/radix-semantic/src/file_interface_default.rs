//! Transport definition-free field defaults across a file interface without reusing arena IDs.
//!
//! `InterfaceFieldDefault` owns a cloned HIR expression and portable type/text side tables.
//! Snapshot accepts finite default-expression/type graphs with a matching producer type table,
//! interner, and resolver; import rebuilds admitted type and symbol references in the consumer
//! arenas through `file_interface.rs`. Expression IDs and spans are retained, not reallocated or
//! rebased; consumers must not mistake these clones for freshly identified consumer HIR. This is
//! not a general HIR linker, constant folder, or typechecker.
//!
//! Both directions use one restricted walker so embedded type targets and literal/key text receive
//! the same remapping. Unsupported HIR or types return `FileInterfaceError`, never a partial
//! default. Imports can extend consumer arenas before failing, but do not emit diagnostics or
//! perform I/O. `scope.rs` installs successful imports as field initializers for construction and
//! later lowering.

use crate::file_interface::{
    FileInterfaceError, FileInterfaceResult, InterfaceLibraryIdentity, InterfaceTypeSnapshot,
    import_interface_type_with_resolver, snapshot_interface_type_with_identity,
};
use crate::{Resolver, TypeId, TypeTable};
use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind, HirLiteral, HirObjectKey};
use radix_lexer::{Interner, Symbol};
use serde::Serialize;

/// Owned field-default HIR whose admitted type and text references use private snapshot-local
/// slots.
///
/// Construct through `snapshot`, then use `import` to obtain HIR with consumer-local references.
/// The stored expression is not suitable for direct analysis: its numeric type/symbol values index
/// these side tables, not a compiler arena. Cloning this record also clones the side tables, so its
/// slots stay paired with the expression. Construction does not evaluate or prove constness, and
/// successful import does not prove that the default is assignable to its enclosing field's type.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceFieldDefault {
    /// Cloned HIR with local slots in every type/symbol position visited by `rewrite_default`.
    expression: HirExpression,
    /// Type snapshots in visit order, one entry per reference occurrence rather than per unique
    /// type.
    types: Vec<InterfaceTypeSnapshot>,
    /// Owned symbol payloads in visit order; repeated strings may occupy separate slots.
    text: Vec<String>,
}

impl InterfaceFieldDefault {
    /// Clone a supported default, replacing its type IDs and text symbols with local slots.
    ///
    /// `expression` must use `types`, `interner`, and `resolver` from the same producer analysis.
    /// Admits literals, `Vacua`, unary/binary trees, explicit array elements/spreads, tuples,
    /// `Scriptum`, and `Verte` ascriptions/entries. Paths, calls, inferred array elements, and
    /// other HIR forms are refused rather than transporting unresolved definition references.
    /// Missing expression types stay `None`; existing HIR IDs and spans are preserved.
    ///
    /// `identity` is the home-module fallback used by type snapshotting; `None` leaves local
    /// nominal types identity-less when the resolver supplies no identity. The source expression
    /// and arenas are not mutated. Type/text slots are allocated per occurrence, with no
    /// deduplication; oversized side tables are rejected rather than aliased to a valid `u32` slot.
    ///
    /// # Errors
    ///
    /// Returns `FieldDefaultUnsupported` for a refused expression form or
    /// `FieldDefaultSlotOverflow` when the local type/text slot namespace is exhausted, and
    /// propagates a type snapshot failure such as an unsupported type, unresolved nominal, or
    /// invalid index arithmetic.
    ///
    /// # Panics
    ///
    /// Panics if a visited type/index ID or symbol is out of range for the supplied arenas.
    pub fn snapshot(
        expression: &HirExpression,
        types: &TypeTable,
        interner: &Interner,
        resolver: &Resolver,
        identity: Option<&InterfaceLibraryIdentity>,
    ) -> FileInterfaceResult<Self> {
        let mut expression = expression.clone();
        let mut snapshots = Vec::new();
        let mut text = Vec::new();
        // Use occurrence slots rather than producer arena ordinals: the consumer may already have
        // unrelated types or text at those ordinals. Both remap tables follow the shared walk's
        // reference order, so repeated references need not be deduplicated.
        rewrite_default(
            &mut expression,
            &mut |ty| {
                let snapshot = snapshot_interface_type_with_identity(
                    *ty, types, interner, resolver, identity,
                )?;
                *ty = TypeId(local_slot(snapshots.len())?);
                snapshots.push(snapshot);
                Ok(())
            },
            &mut |symbol| {
                let value = interner.resolve(*symbol).to_owned();
                *symbol = Symbol(local_slot(text.len())?);
                text.push(value);
                Ok(())
            },
        )?;
        Ok(Self {
            expression,
            types: snapshots,
            text,
        })
    }

    /// Clone the stored default and remap its local slots into the consumer's arenas.
    ///
    /// `resolver` must describe the supplied consumer arenas and already register required nominal
    /// shells. All type snapshots are imported before the literal/key text table is interned and
    /// the expression is rewritten; type import can itself intern names. Success returns HIR whose
    /// visited type/symbol references are consumer-local; optional missing types, producer HIR IDs,
    /// and producer source spans remain unchanged.
    /// Callers needing fresh node identities or relocated spans must arrange those separately.
    /// Neither this snapshot nor its producer arenas are modified; consumer allocations persist
    /// even if a subsequent import fails.
    ///
    /// # Errors
    ///
    /// Propagates type-import failures, including unknown/ambiguous nominals and invalid index
    /// arithmetic. The shared walker can also return `FieldDefaultUnsupported`; ordinarily snapshot
    /// construction has already rejected such a form.
    ///
    /// # Panics
    ///
    /// Can panic if resolver type IDs refer outside `types`, or if stored slots are out of bounds.
    /// Snapshot construction checks that private side-table indices fit their `u32` namespace.
    pub fn import(
        &self,
        types: &mut TypeTable,
        interner: &mut Interner,
        resolver: &Resolver,
    ) -> FileInterfaceResult<HirExpression> {
        // Resolve the fallible type payloads before substituting slots. The final walk can then
        // use direct lookups while returning only a fully remapped clone, never mixed-arena HIR.
        let imported_types = self
            .types
            .iter()
            .map(|snapshot| {
                import_interface_type_with_resolver(snapshot, types, interner, resolver)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?;
        let imported_text: Vec<_> = self.text.iter().map(|text| interner.intern(text)).collect();
        let mut expression = self.expression.clone();
        rewrite_default(
            &mut expression,
            &mut |ty| {
                *ty = imported_types[ty.0 as usize];
                Ok(())
            },
            &mut |symbol| {
                *symbol = imported_text[symbol.0 as usize];
                Ok(())
            },
        )?;
        Ok(expression)
    }

    /// Zero producer-local spans and HIR IDs so interface digests stay stable
    /// across unrelated provider body edits.
    pub(crate) fn scrub_for_digest(&mut self) {
        use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
        struct Scrub;
        impl HirVisitorMut for Scrub {
            fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
                expr.id = radix_hir::HirId(0);
                expr.span = radix_lexer::Span::default();
                walk_expr_mut(self, expr);
            }
        }
        Scrub.visit_expr_mut(&mut self.expression);
    }
}

fn local_slot(index: usize) -> FileInterfaceResult<u32> {
    u32::try_from(index).map_err(|_| FileInterfaceError::FieldDefaultSlotOverflow)
}

/// Apply type/text rewrites only to the admitted expression subset, including embedded type
/// targets.
///
/// Without a linked definition map, paths and calls cannot travel safely. Sharing this walker keeps
/// snapshot/import coverage symmetric; it preserves node IDs, spans, and absent type annotations.
/// Rewrites occur in place before a later error, so callers work on disposable clones. Visit order
/// defines snapshot side-table allocation; both directions must visit the same reference positions.
/// This is transport order, not evaluation order: a `Verte` target is rewritten before its source,
/// and an object's key before its optional value. New admitted HIR forms must cover every embedded
/// type and symbol position without introducing an unmapped definition reference.
fn rewrite_default(
    expression: &mut HirExpression,
    ty: &mut impl FnMut(&mut TypeId) -> FileInterfaceResult<()>,
    text: &mut impl FnMut(&mut Symbol) -> FileInterfaceResult<()>,
) -> FileInterfaceResult<()> {
    // The inferred expression type is independent of embedded type arguments and `Verte` targets;
    // rewriting only this annotation would leave producer arena references inside otherwise valid
    // HIR.
    if let Some(expression_ty) = &mut expression.ty {
        ty(expression_ty)?;
    }
    match &mut expression.kind {
        HirExpressionKind::Literal(literal) => rewrite_literal(literal, text)?,
        HirExpressionKind::Empty => {}
        HirExpressionKind::Unary(_, inner) => rewrite_default(inner, ty, text)?,
        HirExpressionKind::Binary(_, left, right) => {
            rewrite_default(left, ty, text)?;
            rewrite_default(right, ty, text)?;
        }
        HirExpressionKind::Array(items) => {
            for item in items {
                match item {
                    HirArrayElement::Expr(inner) | HirArrayElement::Spread(inner) => {
                        rewrite_default(inner, ty, text)?;
                    }
                    HirArrayElement::Infer(_) => {
                        // A hole is not an initializer expression that this transport can rebuild.
                        return Err(FileInterfaceError::FieldDefaultUnsupported);
                    }
                }
            }
        }
        HirExpressionKind::Tuple(items, arguments) => {
            for item in items {
                rewrite_default(item, ty, text)?;
            }
            if let Some(arguments) = arguments {
                for argument in arguments {
                    ty(argument)?;
                }
            }
        }
        HirExpressionKind::FormatCall(template, items) => {
            text(template)?;
            for item in items {
                rewrite_default(item, ty, text)?;
            }
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => {
            ty(target)?;
            rewrite_default(source, ty, text)?;
            if let Some(entries) = entries {
                for entry in entries {
                    match &mut entry.key {
                        HirObjectKey::Ident(name) | HirObjectKey::String(name) => text(name)?,
                        HirObjectKey::Computed(inner) | HirObjectKey::Spread(inner) => {
                            rewrite_default(inner, ty, text)?;
                        }
                    }
                    if let Some(value) = &mut entry.value {
                        rewrite_default(value, ty, text)?;
                    }
                }
            }
        }
        _ => return Err(FileInterfaceError::FieldDefaultUnsupported),
    }
    Ok(())
}

/// Rewrite every interned literal payload, including retained float spelling and regex flags.
///
/// Numeric/boolean/null payloads and owned JSON values need no interner remap. A missing regex flag
/// stays absent; it is not replaced by an interned empty string.
fn rewrite_literal(
    literal: &mut HirLiteral,
    text: &mut impl FnMut(&mut Symbol) -> FileInterfaceResult<()>,
) -> FileInterfaceResult<()> {
    match literal {
        HirLiteral::String(value) | HirLiteral::Ascii(value) | HirLiteral::Bytes(value) => {
            text(value)?;
        }
        HirLiteral::IntText { text: value, .. } | HirLiteral::FloatText { text: value, .. } => {
            text(value)?
        }
        HirLiteral::Regex(pattern, flags) => {
            text(pattern)?;
            if let Some(flags) = flags {
                text(flags)?;
            }
        }
        HirLiteral::Int(_)
        | HirLiteral::BigInt(_)
        | HirLiteral::Infinity
        | HirLiteral::NaN
        | HirLiteral::Float(_)
        | HirLiteral::JsonValue(_)
        | HirLiteral::Bool(_)
        | HirLiteral::Nil => {}
    }
    Ok(())
}

#[cfg(test)]
#[path = "file_interface_default_test.rs"]
mod tests;
