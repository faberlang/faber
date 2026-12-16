//! Shared AST-to-HIR literal representation mapping.
//!
//! Expression and pattern lowering use `literal_to_hir` so their payloads agree.
//! Small integers and floats are copied, symbol-backed payloads retain symbols from
//! the supplied interner, JSON values are cloned, and large integers become owned
//! canonical decimal text. No semantic type, pattern legality, or template capture
//! is established here; those decisions belong to `expr.rs`, `pattern.rs`, and
//! subsequent typechecking.
//!
//! The borrowed AST literal and interner must come from the same front end. Mapping
//! returns a literal or a static failure message, without diagnostics, interning,
//! file access, or process execution. Callers convert failures through
//! `Lowerer::error_from_message` and choose recovery: `Error` for expressions,
//! `Literal(Nil)` for patterns. Malformed large-integer text currently reaches the
//! generic `unknown_lowering_error` issue; forma templates have a dedicated issue.

use radix_hir::HirLiteral;
use radix_lexer::Interner;
use radix_syntax::Literal;

/// Map one parsed literal to a HIR payload without assigning its type.
///
/// Symbol-bearing results remain tied to `interner`; only `BigInt` resolves its
/// symbol here, parsing unsigned digits with an optional radix prefix and storing
/// the exact value as owned decimal text. No fixed-width bound is imposed, so a
/// value that fits `u64` also succeeds through this path. `FloatText` keeps both
/// the numeric value and authored text symbol; regex flags are `None` because
/// syntax supplies no separate flags field. NaN and other special floats are
/// copied unchanged; any pattern-specific rejection is the caller's concern.
///
/// # Errors
///
/// Returns `"malformed integer literal"` for a `BigInt` payload that the shared
/// integer parser refuses. Returns
/// `"forma template literals must lower through forma capture"` for `Forma`:
/// expression lowering must build that capture through its separate path.
/// The caller owns diagnostics and recovery.
///
/// # Panics
///
/// Resolving a `BigInt` symbol panics if its index is outside `interner`. Other
/// symbol payloads are copied without validation; foreign in-range handles
/// cannot be detected here and violate the shared-interner precondition.
pub(crate) fn literal_to_hir(
    lit: &Literal,
    interner: &Interner,
) -> Result<HirLiteral, &'static str> {
    match lit {
        Literal::Int(value) | Literal::IntText { value, .. } => Ok(HirLiteral::Int(*value)),
        // A single decimal representation lets later consumers parse the exact
        // value without carrying the lexer's radix-specific spelling rules.
        Literal::BigInt(text) => {
            radix_types::big_literal::parse_big_literal(interner.resolve(*text))
                .map(|value| HirLiteral::BigInt(value.to_string().into_boxed_str()))
                .ok_or("malformed integer literal")
        }
        Literal::Infinity => Ok(HirLiteral::Infinity),
        Literal::NaN => Ok(HirLiteral::NaN),
        Literal::FloatText { value, text } => Ok(HirLiteral::FloatText {
            value: *value,
            text: *text,
            atom: None,
        }),
        // A math constant is its digits: each store rounds them once.
        Literal::MathAtom { atom, text } => Ok(HirLiteral::FloatText {
            value: atom.value(),
            text: *text,
            atom: Some(*atom),
        }),
        Literal::String(value) => Ok(HirLiteral::String(*value)),
        Literal::Ascii(value) => Ok(HirLiteral::Ascii(*value)),
        Literal::Bytes(value) => Ok(HirLiteral::Bytes(*value)),
        // Preserve the absence of flags rather than invent a target-specific default.
        Literal::Regex(pattern) => Ok(HirLiteral::Regex(*pattern, None)),
        Literal::JsonValue(value) => Ok(HirLiteral::JsonValue(value.clone())),
        Literal::Bool(value) => Ok(HirLiteral::Bool(*value)),
        Literal::Nil => Ok(HirLiteral::Nil),
        Literal::Unit => Err("unit literal must lower through expression pass block"),
        Literal::Template(_) => Err("forma template literals must lower through forma capture"),
    }
}
