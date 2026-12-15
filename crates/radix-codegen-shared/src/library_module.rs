//! Shared stem derivation for emitted library files and ESM import specifiers.
//!
//! A provider/module string becomes one dash-joined stem; the relative-import
//! helper wraps that stem with `./` and `.js`. Callers naming files and imports
//! must use the same mapping. These pure functions do not discover libraries,
//! read files, escape arbitrary path text, or diagnose collisions.
//!
//! Only the explicit exclusions below return `None`. Inputs are expected to be
//! validated library specifiers: passing this filter does not prove path safety
//! or uniqueness. Resolution and output-file writing belong to the caller.

/// Derive a dash-joined stem from a validated provider/module specifier.
///
/// For example, `tela:dom` becomes `tela-dom`, and `triga:graph/object` becomes
/// `triga-graph-object`. Returns `None` for no colon, an empty side, provider
/// `norma`, or a module containing `:` or `*`. Other characters are preserved
/// except module slashes, which become dashes. This mapping is not injective
/// and does not sanitize untrusted filesystem paths.
#[must_use]
pub fn library_module_dash_name(path: &str) -> Option<String> {
    let (provider, module) = path.split_once(':')?;
    if provider.is_empty()
        || module.is_empty()
        || module.contains(':')
        || module.contains('*')
        || provider == "norma"
    {
        return None;
    }
    Some(format!("{provider}-{}", module.replace('/', "-")))
}

/// Wrap [`library_module_dash_name`] as a relative `.js` ESM specifier.
///
/// `tela:dom` becomes `./tela-dom.js`; `None` has exactly the stem helper's
/// meaning. No file is created and no check of its existence is performed.
#[must_use]
pub fn library_specifier_to_relative(path: &str) -> Option<String> {
    library_module_dash_name(path).map(|stem| format!("./{stem}.js"))
}

#[cfg(test)]
#[path = "library_module_test.rs"]
mod tests;
