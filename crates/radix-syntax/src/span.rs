//! Source-range access without inspecting syntax variants.
//!
//! [`Spanned`] exposes the stored ranges on programs, statements, expressions,
//! identifiers, type syntax, and annotations. [`Span`] is re-exported by the lexer
//! from `radix-diagnostics`: it is a half-open byte range in the associated source
//! buffer, not an interner offset or a semantic identity.
//!
//! Implementations here copy the stored range unchanged, including empty or
//! synthetic ranges. They do not validate offsets, inspect children, emit
//! diagnostics, or perform I/O. Producers own source provenance; diagnostic and
//! semantic consumers must retain the source context needed to interpret it.

use super::ast::{Annotation, Expr, Ident, Program, Stmt, TypeExpr};
use radix_lexer::Span;

/// A syntax value with a source range for diagnostics and source mapping.
///
/// A caller receives provenance, not semantic extent or a checked source slice.
/// The AST implementations return the stored `span` field without modification
/// or validation. More precise phase-specific ranges belong in separate data.
/// An empty range can mark a position; this trait assigns no special sentinel
/// meaning to it and carries no source-file identity.
pub trait Spanned {
    /// Return the value's half-open source byte range by value.
    ///
    /// Interpreting or slicing with the result requires the matching source
    /// buffer. The implementations in this module neither mutate nor panic;
    /// they make no additional guarantees about manually constructed ranges.
    fn span(&self) -> Span;
}

impl Spanned for Program {
    /// Copy the stored `Program` range without inspecting its contents.
    fn span(&self) -> Span {
        self.span
    }
}

impl Spanned for Stmt {
    /// Copy the stored `Stmt` range without inspecting its contents.
    fn span(&self) -> Span {
        self.span
    }
}

impl Spanned for Expr {
    /// Copy the stored `Expr` range without inspecting its contents.
    fn span(&self) -> Span {
        self.span
    }
}

impl Spanned for Ident {
    /// Copy the stored `Ident` range without inspecting its contents.
    fn span(&self) -> Span {
        self.span
    }
}

impl Spanned for TypeExpr {
    /// Copy the stored `TypeExpr` range without inspecting its contents.
    fn span(&self) -> Span {
        self.span
    }
}

impl Spanned for Annotation {
    /// Copy the stored `Annotation` range without inspecting its contents.
    fn span(&self) -> Span {
        self.span
    }
}

#[cfg(test)]
#[path = "span_test.rs"]
mod tests;
