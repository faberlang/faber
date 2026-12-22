//! Character classification support for generated Rust programs.
//!
//! Decimal digits use the Unicode Nd table provided by `regex-syntax`, matching
//! the CLIF runtime rather than Rust's broader numeric classification.

/// Test the Unicode general category Decimal_Number (Nd).
///
/// # Errors
/// Returns an error if the built-in Unicode category cannot be loaded.
pub fn is_decimal_digit(c: char) -> Result<bool, &'static str> {
    use regex_syntax::hir::{Class, HirKind};
    use std::sync::OnceLock;

    static DIGITS: OnceLock<Result<regex_syntax::hir::ClassUnicode, &'static str>> =
        OnceLock::new();
    let digits = DIGITS
        .get_or_init(|| {
            let hir = regex_syntax::Parser::new()
                .parse(r"\p{Nd}")
                .map_err(|_| "Unicode decimal category unavailable")?;
            match hir.kind() {
                HirKind::Class(Class::Unicode(class)) => Ok(class.clone()),
                _ => Err("Unicode decimal category is not a Unicode class"),
            }
        })
        .as_ref()
        .map_err(|error| *error)?;
    Ok(digits
        .ranges()
        .binary_search_by(|range| {
            if range.end() < c {
                std::cmp::Ordering::Less
            } else if range.start() > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok())
}
