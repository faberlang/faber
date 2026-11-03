//! Reusable syntax and fixed-point checks for Faber re-emission tests.
//!
//! Syntax gates accept a peeled Faber body, not raw `+++` frontmatter, and prove
//! only successful lexing/parsing with a program present. Format gates accept a
//! raw source document and call the checked HIR re-emission workflow in `compile`;
//! idempotency adds a second pass and byte-for-byte output comparison. Neither
//! kind of gate executes the program or establishes cross-target equivalence.
//!
//! Explicit-session formatting requires a stored reader pack and uses it for
//! output. Convenience formatting resolves the source's frontmatter locale or
//! the driver's default (`en`) once, then retains that pack across both passes.
//! Reparse-only helpers without a pack load the default through a fresh config.
//!
//! Errors are test-facing strings rather than compiler diagnostic carriers.
//! These helpers express check failures as `Err`, not assertions, and do not
//! catch panics from their dependencies. Format warnings are omitted from the
//! returned string; successful formatting requires output and no error severity.
//! Locale loading and format analysis may read files, including imports and
//! embeds; these helpers do not write formatted files or launch processes.

use super::reemit_faber;
use crate::driver::Session;
use crate::lexer;
use crate::locale::LocalePack;
use crate::parser;

/// Require a peeled body to lex and parse under the driver's default reader (`en`).
///
/// Loads the pack using a fresh default config. It does not inspect frontmatter,
/// typecheck, or retain the parsed program. Success requires no lexical or parse
/// errors and a present program, not semantic validity.
///
/// # Errors
///
/// Returns a human-readable string for default-pack loading failure, lexical or
/// parse errors, or a successful parse result lacking its program.
pub fn lex_parse(code: &str) -> Result<(), String> {
    lex_parse_with_pack(code, None)
}

/// Require a peeled body to lex and parse under a selected reader pack.
///
/// `Some(pack)` uses that pack directly; `None` loads the driver's default (`en`)
/// using a fresh default config, not a Latin fallback. Use the pack that produced
/// localized output so a different keyword surface cannot invalidate the check.
/// No frontmatter peeling or semantic analysis occurs. Parsing uses default
/// parser options even when the pack was taken from a session that permits
/// bodyless declarations; a pack carries spelling rules, not parser policy.
///
/// # Errors
///
/// Returns a test-facing string for default-pack loading failure, lexical or
/// parse errors, or a parse result without a program. Error details include
/// Debug output and are not a stable diagnostic serialization.
pub fn lex_parse_with_pack(code: &str, pack: Option<&LocalePack>) -> Result<(), String> {
    let lex = match pack {
        Some(pack) => lexer::lex_with_locale_pack(code, pack),
        None => match crate::driver::default_code_pack(&crate::driver::Config::default()) {
            Ok(pack) => lexer::lex_with_locale_pack(code, &pack),
            Err(diagnostic) => return Err(format!("default reader locale failed to load: {}", diagnostic.message)),
        },
    };
    if !lex.success() {
        return Err(format!("lex errors: {:?}", lex.errors));
    }
    let parse = parser::parse(lex);
    if !parse.success() {
        return Err(format!("parse errors: {:?}", parse.errors));
    }
    if parse.program.is_none() {
        return Err("parse succeeded but program is missing".to_owned());
    }
    Ok(())
}

/// Format one raw source document using its resolved reader pack for output.
///
/// Resolves frontmatter or the default reader (`en`) through a development-root
/// config, then delegates to `canonical_format_once_with_session`. `name` labels
/// diagnostics and, when it names a file, anchors imports and embedded inputs.
/// Returns the checked emitted body, without restoring frontmatter delimiters.
///
/// # Errors
///
/// Returns a string for malformed frontmatter, locale loading failure, or failed
/// checked re-emission, including missing output. Semantic and round-trip checks
/// belong to `reemit_faber`, not just the reparse helpers.
pub fn canonical_format_once(name: &str, source: &str) -> Result<String, String> {
    let session = source_locale_session(name, source)?;
    canonical_format_once_with_session(&session, name, source)
}

/// Format one raw source document with the session's stored pack as output locale.
///
/// Requires `session.config.locale_pack` to be `Some`. Input reader selection
/// still follows driver precedence, including the pack's explicit-selection
/// flag; storing a pack alone need not override source frontmatter. `name` is
/// both a diagnostic label and a possible filesystem anchor. Returns only the
/// emitted Faber body; no formatted file is written. The checked driver's
/// authored-constant/Faber-target overrides apply here too, regardless of the
/// session's target. Warnings from a successful result are discarded.
///
/// # Errors
///
/// Returns a string for a missing session pack or failed analysis, emission,
/// round-trip validation, or missing output. Compiler failures are summarized
/// by error diagnostic code and issue, not their localized message text.
pub fn canonical_format_once_with_session(session: &Session, name: &str, source: &str) -> Result<String, String> {
    let emit_pack = session
        .config
        .locale_pack
        .as_ref()
        .ok_or_else(|| "canonical format session has no explicit locale pack".to_owned())?;
    let result = reemit_faber(session, emit_pack, name, source);
    format_result("canonical", result)
}

/// Reduce checked re-emission to source bytes or a compact code/issue summary.
/// Warnings do not fail a successful result and are not returned to the test;
/// missing output fails even when no error diagnostic was recorded.
fn format_result(kind: &str, result: super::FaberReemitResult) -> Result<String, String> {
    if !result.success() {
        let messages: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| format!("{:?}:{:?}", d.code, d.issue()))
            .collect();
        return Err(format!("{kind} format failed: {messages:?}"));
    }
    result
        .output
        .map(|output| output.code)
        .ok_or_else(|| format!("{kind} format succeeded without output"))
}

/// Require two checked format passes to reach a byte-identical fixed point.
///
/// Resolves the raw source's reader pack once from frontmatter or the default
/// (`en`), then uses it for output and both reparse gates. Returns the first
/// formatted body on success. `name` has the same diagnostic and filesystem
/// meaning as in `canonical_format_once`.
///
/// # Errors
///
/// Returns a string for frontmatter or locale failures, any format/reparse
/// failure, or unequal first and second outputs. This is a formatting stability
/// check, not program execution.
pub fn assert_canonical_idempotent(name: &str, source: &str) -> Result<String, String> {
    let session = source_locale_session(name, source)?;
    assert_canonical_idempotent_with_session(&session, name, source)
}

/// Require a checked formatting fixed point under one caller-supplied session.
///
/// The session must store a pack. Each format pass uses that pack for output;
/// both output bodies must also lex and parse under it. Input locale precedence
/// is the same as in `canonical_format_once_with_session`. Returns the first
/// body's exact bytes on success, even when the original source was different.
/// Frontmatter is absent from both returned bodies and from the second input.
/// These are separate analyses and may reread imports or embeds between passes;
/// callers needing a reproducible test must keep those inputs unchanged.
///
/// # Errors
///
/// Returns a string for a missing pack, failed formatting or reparsing, or a
/// byte difference between the two outputs. The mismatch error names `name`
/// without computing a textual diff; failures are returned, not panicked.
pub fn assert_canonical_idempotent_with_session(session: &Session, name: &str, source: &str) -> Result<String, String> {
    let first = canonical_format_once_with_session(session, name, source)?;
    // Reparse before attempting another semantic pass so malformed output is
    // reported at the syntax boundary rather than as a later formatting error.
    assert_canonical_reparses_with_session(session, &first, &format!("{name} (first pass)"))?;
    let second = canonical_format_once_with_session(session, name, &first)?;
    if first != second {
        return Err(format!("{name}: canonical(canonical(x)) != canonical(x)"));
    }
    assert_canonical_reparses_with_session(session, &second, &format!("{name} (second pass)"))?;
    Ok(first)
}

/// Require a peeled output body to parse with the driver's default reader (`en`).
///
/// `label` only prefixes an error; it is not opened as a source path. This checks
/// syntax and program presence, not semantic validity or output idempotency.
///
/// # Errors
///
/// Returns the labeled locale-loading, lexing, or parsing failure from `lex_parse`.
pub fn assert_canonical_reparses(code: &str, label: &str) -> Result<(), String> {
    lex_parse(code).map_err(|detail| format!("{label}: {detail}"))
}

/// Require a peeled output body to parse under an optional explicit reader pack.
///
/// `Some(pack)` should be the output pack; `None` loads the default reader (`en`)
/// through a fresh config. `label` is diagnostic text only, not a filesystem path.
///
/// # Errors
///
/// Returns the labeled locale-loading or syntax failure from `lex_parse_with_pack`.
pub fn assert_canonical_reparses_with(code: &str, label: &str, pack: Option<&LocalePack>) -> Result<(), String> {
    lex_parse_with_pack(code, pack).map_err(|detail| format!("{label}: {detail}"))
}

/// Require a peeled output body to parse using the pack stored in a session.
///
/// Unlike session-based format gates, this permits an absent pack and then loads
/// the default (`en`) with a fresh config. Other session settings, including its
/// locale root and loader, are not passed to that fallback. No session parser
/// options are forwarded, with or without a stored pack. `label` only provides
/// error context; no source file is opened by that name.
///
/// # Errors
///
/// Returns a labeled default-pack loading failure, lexical/parse error, or missing
/// parsed program. It does not validate semantics or peel frontmatter.
pub fn assert_canonical_reparses_with_session(session: &Session, code: &str, label: &str) -> Result<(), String> {
    let pack = session.config.locale_pack.as_ref();
    lex_parse_with_pack(code, pack).map_err(|detail| format!("{label}: {detail}"))
}

/// Resolve the raw source's pack once and store it for repeatable test passes.
///
/// Uses development locale discovery, not a product-supplied embedded loader.
/// Normal resolution chooses frontmatter or `en`; a resolver result of `None`
/// uses the built-in Latin pack. Peeling and locale failures become strings.
/// The resulting pack is marked explicit so frontmatter cannot change the reader
/// between passes after the original declaration has been peeled away. Both
/// branches install `Some(pack)`; the Latin branch does not leave the session
/// pack-free or allow subsequent default-English resolution.
fn source_locale_session(name: &str, source: &str) -> Result<Session, String> {
    use crate::driver::Config;
    use crate::driver::peel_raw_source;

    let base = Session::new(Config::default().with_dev_locale_root());
    let peeled = peel_raw_source(name, source).map_err(|error| error.to_string())?;
    let mut diagnostics = Vec::new();
    let pack = crate::driver::resolve_peeled_lex_pack(&base, &peeled, &mut diagnostics)
        .map_err(|()| format!("source locale pack resolution failed: {diagnostics:?}"))?;
    let config = match pack {
        Some(pack) => Config::default()
            .with_dev_locale_root()
            .with_resolved_locale_pack(pack),
        None => Config::default()
            .with_dev_locale_root()
            .with_resolved_locale_pack(crate::locale::latin_locale_pack()),
    };
    Ok(Session::new(config))
}
