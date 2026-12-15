//! Source-text probes the run routes use to choose package preparation.
//!
//! They parse top-level statements with the product-default reader, independently of the
//! file's own locale, and return false whenever they cannot tell; the chosen route does the
//! real analysis and reporting.

/// Detect a top-level `@ cli` annotation that requires package CLI argument planning.
///
/// A single-source CLI program needs the same operand/option binding as a package entry; plain
/// interpretation does not install that package CLI plan. The predicate gates only on the `cli`
/// root, matching semantic CLI discovery, rather than treating a stray `option` or `operand`
/// annotation as sufficient to select the route.
///
/// Only top-level statements are scanned, including parser-canonicalized braced `cli`
/// annotations. Like the import probe, this uses the default pack, not source/session locale,
/// and returns false for peeling/pack failure or no recovered program. `false` therefore does
/// not prove the source lacks a CLI entry under its actual reader locale. Parse diagnostics are
/// not an admission check here; the chosen execution route reports them.
pub fn source_declares_cli_entry(name: &str, source: &str) -> bool {
    let Ok(peeled) = radix::module::driver::peel_raw_source(name, source) else {
        return false;
    };
    // Routing uses the product default, not the peeled locale. If the pack is unavailable,
    // do not guess a fallback spelling; the execution path still owns the actual diagnostic.
    let Some(code_pack) =
        crate::package::default_config_with_locale(radix::module::Target::HirTypeScript)
            .ok()
            .and_then(|config| config.locale_pack)
    else {
        return false;
    };
    let lex = radix::module::lexer::lex_with_locale_pack(peeled.body, &code_pack);
    let parse = radix::module::parser::parse(lex);
    let Some(program) = parse.program else {
        return false;
    };
    program.statements.iter().any(|statement| {
        statement.annotations.iter().any(|annotation| {
            match &annotation.kind {
                radix::module::syntax::AnnotationKind::Cli(_) => true,
                // Braced names use the parser's canonical annotation identity rather than
                // the authored spelling, matching the dedicated Cli variant above.
                radix::module::syntax::AnnotationKind::Braced(braced) => {
                    parse.interner.resolve(braced.name.name) == "cli"
                }
                _ => false,
            }
        })
    })
}
