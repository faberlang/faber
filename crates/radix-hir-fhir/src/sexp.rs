//! Exact S-expression primitives shared by the HIR text codec.
//!
//! These helpers do not validate references against an artifact or encode a full type table.

use handroll::sexp::Sexp;
use radix_lexer::{Interner, Symbol};
use radix_types::{
    CLOSURE_LIFT_DEF_ID_BASE, COMPANION_DEF_ID_FLAG, DefId, HIR_SYNTHETIC_DEF_ID_BASE,
    PACKAGE_MIR_SYNTHETIC_DEF_BASE, PROVIDER_DEF_ID_BASE, USER_DEF_ID_BASE,
};

use crate::HirArtifactError;

fn invalid(detail: &str) -> HirArtifactError {
    HirArtifactError::MalformedSnapshot {
        kind: "sexp",
        detail: detail.to_owned(),
    }
}

/// Parse a single S-expression with the bounded handroll reader.
///
/// # Errors
/// Rejects malformed, inexact, too-deep, or trailing input as an artifact error.
pub fn parse_text(text: &str) -> Result<Sexp, HirArtifactError> {
    handroll::sexp::parse(text).map_err(|error| invalid(&error.to_string()))
}

/// Construct a tagged node with ordered children.
pub fn node(tag: &str, children: impl IntoIterator<Item = Sexp>) -> Sexp {
    Sexp::List(
        std::iter::once(Sexp::Symbol(tag.to_owned()))
            .chain(children)
            .collect(),
    )
}

/// Extract the children of a node with the specified tag and arity.
///
/// # Errors
/// Rejects non-lists, unknown tags, and incorrect arity.
pub fn children<'a>(
    value: &'a Sexp,
    tag: &str,
    arity: usize,
) -> Result<&'a [Sexp], HirArtifactError> {
    match value {
        Sexp::List(items)
            if items.len().checked_sub(1) == Some(arity)
                && matches!(items.first(), Some(Sexp::Symbol(actual)) if actual == tag) =>
        {
            Ok(&items[1..])
        }
        _ => Err(invalid("unexpected node tag or arity")),
    }
}

/// Encode an exact signed integer (including positive values that fit u64).
pub fn encode_i128(value: i128) -> Sexp {
    Sexp::Int(value)
}

/// Decode an exact signed integer atom.
///
/// # Errors
/// Rejects any other atom, including unsigned and floating-point atoms.
pub fn decode_i128(value: &Sexp) -> Result<i128, HirArtifactError> {
    match value {
        Sexp::Int(n) => Ok(*n),
        _ => Err(invalid("expected signed integer")),
    }
}

/// Encode an unsigned integer.
pub fn encode_u64(value: u64) -> Sexp {
    Sexp::Uint(value)
}

/// Decode an unsigned integer atom.
///
/// # Errors
/// Rejects any other atom.
pub fn decode_u64(value: &Sexp) -> Result<u64, HirArtifactError> {
    match value {
        Sexp::Uint(n) => Ok(*n),
        _ => Err(invalid("expected unsigned integer")),
    }
}

/// Encode a floating-point value as its exact binary64 bits.
pub fn encode_f64(value: f64) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("f64-bits".into()),
        Sexp::Uint(value.to_bits()),
    ])
}

/// Decode a binary64 bit-pattern node.
///
/// # Errors
/// Rejects a wrong tag, arity, or non-unsigned bit pattern.
pub fn decode_f64(value: &Sexp) -> Result<f64, HirArtifactError> {
    match value {
        Sexp::List(items) => match items.as_slice() {
            [Sexp::Symbol(tag), Sexp::Uint(bits)] if tag == "f64-bits" => Ok(f64::from_bits(*bits)),
            _ => Err(invalid("expected f64-bits node")),
        },
        _ => Err(invalid("expected f64-bits node")),
    }
}

/// Encode a symbol as its byte-exact interned text.
///
/// # Panics
/// Panics if `symbol` is not in `interner`.
pub fn encode_symbol(symbol: Symbol, interner: &Interner) -> Sexp {
    Sexp::Str(interner.resolve(symbol).to_owned())
}

/// Intern byte-exact symbol text into the destination table.
///
/// # Errors
/// Rejects non-string atoms.
pub fn decode_symbol(value: &Sexp, interner: &mut Interner) -> Result<Symbol, HirArtifactError> {
    match value {
        Sexp::Str(text) => Ok(interner.intern_raw(text)),
        _ => Err(invalid("expected symbol text")),
    }
}

fn band(raw: u32) -> Option<(&'static str, u32)> {
    match raw {
        0 | u32::MAX => None,
        1..USER_DEF_ID_BASE => Some(("builtin", 0)),
        USER_DEF_ID_BASE..HIR_SYNTHETIC_DEF_ID_BASE => Some(("user", USER_DEF_ID_BASE)),
        HIR_SYNTHETIC_DEF_ID_BASE..CLOSURE_LIFT_DEF_ID_BASE => {
            Some(("hir-synthetic", HIR_SYNTHETIC_DEF_ID_BASE))
        }
        CLOSURE_LIFT_DEF_ID_BASE..PACKAGE_MIR_SYNTHETIC_DEF_BASE => {
            Some(("closure-lift", CLOSURE_LIFT_DEF_ID_BASE))
        }
        PACKAGE_MIR_SYNTHETIC_DEF_BASE..PROVIDER_DEF_ID_BASE => {
            Some(("package-mir-synthetic", PACKAGE_MIR_SYNTHETIC_DEF_BASE))
        }
        PROVIDER_DEF_ID_BASE..COMPANION_DEF_ID_FLAG => Some(("provider", PROVIDER_DEF_ID_BASE)),
        _ => Some(("companion", COMPANION_DEF_ID_FLAG)),
    }
}

/// Encode an allocated definition as `(def band offset)`.
///
/// # Errors
/// Rejects zero and the invalid sentinel, neither of which names an allocated definition.
pub fn encode_def_id(id: DefId) -> Result<Sexp, HirArtifactError> {
    let (name, base) = band(id.0).ok_or_else(|| invalid("invalid definition id"))?;
    Ok(Sexp::List(vec![
        Sexp::Symbol("def".into()),
        Sexp::Symbol(name.into()),
        Sexp::Uint(u64::from(id.0 - base)),
    ]))
}

/// Decode a definition node, checking that its offset stays in the named band.
///
/// # Errors
/// Rejects unknown tags and bands, wrong arity, and out-of-band offsets.
pub fn decode_def_id(value: &Sexp) -> Result<DefId, HirArtifactError> {
    let Sexp::List(items) = value else {
        return Err(invalid("expected def node"));
    };
    let [Sexp::Symbol(tag), Sexp::Symbol(name), Sexp::Uint(offset)] = items.as_slice() else {
        return Err(invalid("expected def node"));
    };
    if tag != "def" {
        return Err(invalid("expected def node"));
    }
    let base: u32 = match name.as_str() {
        "builtin" => 0,
        "user" => USER_DEF_ID_BASE,
        "hir-synthetic" => HIR_SYNTHETIC_DEF_ID_BASE,
        "closure-lift" => CLOSURE_LIFT_DEF_ID_BASE,
        "package-mir-synthetic" => PACKAGE_MIR_SYNTHETIC_DEF_BASE,
        "provider" => PROVIDER_DEF_ID_BASE,
        "companion" => COMPANION_DEF_ID_FLAG,
        _ => return Err(invalid("unknown definition band")),
    };
    let raw = u32::try_from(*offset)
        .ok()
        .and_then(|n| base.checked_add(n))
        .ok_or_else(|| invalid("definition offset overflow"))?;
    if !matches!(band(raw), Some((actual, _)) if actual == name) {
        return Err(invalid("definition offset outside band"));
    }
    Ok(DefId(raw))
}

#[cfg(test)]
#[path = "sexp_test.rs"]
mod tests;
