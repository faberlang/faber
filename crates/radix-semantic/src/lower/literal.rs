//! Literal mapping shared by expression and pattern lowering.
//!
//! This file owns exactly one responsibility: turning a parsed `Literal` into
//! the `HirLiteral` taxonomy, one surface variant to one HIR variant. It is a
//! pure mapping — it validates nothing except big-integer parsability, types
//! nothing, and expands no sugar — because expression lowering and pattern
//! lowering need the identical translation and must not drift apart. The two
//! callers are the literal arm of expression lowering in `lower/expr.rs` and
//! the literal-pattern arm in `lower/pattern.rs`.
//!
//! Boundary: reads a `Literal` borrowed from the AST and a read-only interner
//! view (used only to resolve big-integer digit text). It returns the HIR
//! literal or one of two `&'static str` failure messages; it records no
//! diagnostics and mutates nothing. The messages are inputs to
//! `Lowerer::error_from_message`, which maps each known message to a stable
//! issue fact (an unrecognized message becomes `unknown_lowering_error`), and
//! the caller picks the recovery node: an `Error` expression in expressions,
//! `Nil` in patterns.

use radix_hir::HirLiteral;
use radix_lexer::Interner;
use radix_syntax::Literal;

/// Map one surface literal into the HIR literal taxonomy.
///
/// Every variant maps one-to-one onto the corresponding `HirLiteral`
/// variant, so the result carries no new decisions beyond the big-integer
/// normalisation below. Two inputs fail instead of mapping:
/// "malformed integer literal" when a `BigInt` payload is not parsable as a
/// digit string of its radix (a value too large for `u64` still succeeds —
/// that is what `BigInt` exists for), and "forma template literals must
/// lower through forma capture" for backtick templates, which are captures
/// rather than literals and may only lower through the forma path in
/// `lower/expr.rs`. The caller owns converting a message into a diagnostic
/// and a recovery node; this function never mutates the interner.
pub(crate) fn literal_to_hir(
    lit: &Literal,
    interner: &Interner,
) -> Result<HirLiteral, &'static str> {
    match lit {
        Literal::Int(value) => Ok(HirLiteral::Int(*value)),
        // Normalised to canonical decimal digits so every later stage reads
        // one spelling (the lexer keeps the authored radix prefix).
        Literal::BigInt(text) => {
            radix_types::big_literal::parse_big_literal(interner.resolve(*text))
                .map(|value| HirLiteral::BigInt(value.to_string().into_boxed_str()))
                .ok_or("malformed integer literal")
        }
        Literal::Float(value) => Ok(HirLiteral::Float(*value)),
        Literal::FloatText { value, text } => Ok(HirLiteral::FloatText {
            value: *value,
            text: *text,
        }),
        Literal::String(value) => Ok(HirLiteral::String(*value)),
        Literal::Ascii(value) => Ok(HirLiteral::Ascii(*value)),
        Literal::Octeti(value) => Ok(HirLiteral::Octeti(*value)),
        // The surface regex literal carries only the pattern body (no suffix
        // flags exist in the source syntax), so the HIR flags slot is `None`
        // here; the slot exists for consumers that can carry flags.
        Literal::Regex(pattern) => Ok(HirLiteral::Regex(*pattern, None)),
        Literal::JsonValor(value) => Ok(HirLiteral::JsonValor(value.clone())),
        Literal::Bool(value) => Ok(HirLiteral::Bool(*value)),
        Literal::Nil => Ok(HirLiteral::Nil),
        Literal::Forma(_) => Err("forma template literals must lower through forma capture"),
    }
}
