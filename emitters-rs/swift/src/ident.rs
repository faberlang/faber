//! Swift identifier escaping.
//!
//! A Faber name that spells a Swift reserved keyword (`in`, `is`, `class`, …)
//! is emitted in Swift's own backtick form (`` `in` ``), which keeps the
//! user's spelling visible. Contextual words that Swift accepts as ordinary
//! identifiers (`open`, `get`, `set`, `willSet`, `didSet`, `final`, `lazy`,
//! `weak`, `async`, …) are deliberately not in the table.
//!
//! `_` is not escaped: it is the wildcard spelling and Swift treats a bare `_`
//! as the discard pattern, which is what an unnamed Faber slot means.
//!
//! Only identifier positions escape (declared and referenced names, call
//! labels). Text positions (string bodies, key strings, comparisons against
//! well-known names, sort keys) keep the raw spelling.
//!
//! Parameters and locals never reach [`SWIFT_KEYWORDS`]: the binding-prefix
//! contract (`p_`/`l_`) always emits those identifiers prefixed, and a
//! prefixed name cannot be a keyword. The list therefore serves un-prefixed
//! names (items, fields, methods, variants, type parameters) and call labels
//! only.

use std::borrow::Cow;

/// Swift reserved keywords usable as identifiers only when backticked:
/// declaration, statement, and expression/type keywords.
pub const SWIFT_KEYWORDS: &[&str] = &[
    // Declarations.
    "associatedtype",
    "class",
    "deinit",
    "enum",
    "extension",
    "fileprivate",
    "func",
    "import",
    "init",
    "inout",
    "internal",
    "let",
    "operator",
    "precedencegroup",
    "private",
    "protocol",
    "public",
    "rethrows",
    "static",
    "struct",
    "subscript",
    "typealias",
    "var",
    // Statements.
    "break",
    "case",
    "catch",
    "continue",
    "default",
    "defer",
    "do",
    "else",
    "fallthrough",
    "for",
    "guard",
    "if",
    "in",
    "repeat",
    "return",
    "switch",
    "throw",
    "where",
    "while",
    // Expressions and types.
    "Any",
    "as",
    "await",
    "false",
    "is",
    "nil",
    "self",
    "Self",
    "super",
    "throws",
    "true",
    "try",
];

/// Whether `name` is a Swift reserved keyword that needs backticks.
#[must_use]
pub fn is_swift_keyword(name: &str) -> bool {
    SWIFT_KEYWORDS.contains(&name)
}

/// Return `name` as a Swift identifier: backticked when it is a reserved
/// keyword, borrowed unchanged otherwise.
#[must_use]
pub fn swift_ident(name: &str) -> Cow<'_, str> {
    if is_swift_keyword(name) {
        Cow::Owned(format!("`{name}`"))
    } else {
        Cow::Borrowed(name)
    }
}

#[cfg(test)]
#[path = "ident_test.rs"]
mod tests;
