//! Untyped, source-shaped syntax shared by parsing, semantic analysis, and tooling.
//!
//! `radix-parser` constructs [`Program`] values from lexer tokens. This crate owns
//! the AST in `ast.rs`, source-location access, retained trivia, annotation field
//! views, and read-only traversal. It does not parse tokens, resolve names, infer
//! semantic types, or establish target legality. Semantic collection, resolution,
//! and AST-to-HIR lowering live in `radix-semantic`; HIR nodes live in `radix-hir`.
//!
//! Keep each tree with its lexer interner and original source context: symbols
//! are local to that interner, and spans are half-open byte ranges, not character
//! positions. Statement and expression [`NodeId`]s identify nodes within one
//! parsed program/session for side tables; they are not persistent identities or
//! HIR definition IDs. Side tables belong to their producing phases, not here.
//!
//! Trees can be constructed directly or retained after parser recovery. Merely
//! owning or visiting a tree proves neither syntactic nor semantic validity.
//! Annotation views inspect selected field shapes, and [`Visitor`] deliberately
//! covers only part of the AST. Consumers must handle malformed views and depth
//! reports rather than interpreting incomplete inspection as successful analysis.
//!
//! These data definitions and helpers do no file or process I/O and emit no
//! diagnostics themselves. Callers own diagnostic policy; symbol-based helpers
//! require the matching interner and may panic on out-of-range symbols.

mod annotation_keys;
mod annotation_promotion;
mod ast;
mod braced_annotation;
mod span;
mod trivia;
mod type_heads;
mod visit;

/// Typed compiler-owned annotation family and field-key identities from `annotation_keys.rs`.
pub use annotation_keys::{AnnotationFamily, AnnotationFieldKey};
/// Typed compiler-owned built-in type-head identities from `type_heads.rs`.
pub use type_heads::SyntaxBuiltinTypeHead;

/// Structured annotation views and promoted statement-form extraction from
/// `annotation_promotion.rs`.
pub use annotation_promotion::{
    AnnotationView, DeprecationView, DiagnosticDirectiveView, FaberKernelView,
    InvalidAnnotationView, RadixLaneView, RadixTypeView, ShaderContractView, TranslateView,
    UnimplementedView, annotation_has_protecta, braced_has_named_field, braced_nondum_view,
    braced_radix_lane_view, braced_radix_lane_view_strict, braced_radix_typus_view,
    braced_radix_typus_view_strict, braced_verte_view, deprecation_view_strict,
    diagnostic_directive_view_strict, faber_kernel_view_strict, nondum_from_stmt,
    radix_lane_from_stmt, shader_contract_from_stmt, verte_from_stmt, verte_rust_methodus,
};
/// Source-shaped nodes, syntax identities, and annotation payloads defined in `ast.rs`.
pub use ast::*;
/// Permissive and strict braced-field views defined in `braced_annotation.rs`.
pub use braced_annotation::{
    BracedAnnotationError, BracedOperandView, BracedOptionView, BracedView, braced_cli_nomen,
    braced_cli_nomen_strict, braced_family_is, braced_imperium_nomen, braced_imperium_nomen_strict,
    braced_operandus_view, braced_operandus_view_strict, braced_optio_view,
    braced_optio_view_strict,
};
/// Common source-range access, implemented in `span.rs`.
pub use span::Spanned;
/// Ordered comment and newline payloads defined in `trivia.rs`.
pub use trivia::{CommentLine, Newline, Trivia};
/// Read-only visitor callbacks, selected walkers, and depth reports from `visit.rs`.
pub use visit::{
    DepthExceeded, MAX_VISIT_DEPTH, Visitor, walk_expr, walk_map_expr, walk_shaped_conversio_expr,
    walk_space_axis, walk_space_constraint, walk_space_decl, walk_space_expr, walk_space_method,
    walk_stmt, walk_type_expr,
};
