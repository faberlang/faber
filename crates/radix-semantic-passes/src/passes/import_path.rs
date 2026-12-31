//! Lexical validation of ordinary import specifiers in the parsed AST.
//!
//! `validate_import_paths` inspects top-level `Import` statements using the program's interner
//! and optional package-template names. Target-native imports are deliberately skipped: their
//! specifiers belong to the target's module namespace. This pass neither resolves providers nor
//! expands template values, canonicalizes paths, verifies existence, or enforces symlink
//! containment. Those responsibilities belong to the driver and resolution boundary, not this
//! string check.
//!
//! The semantic coordinator invokes this before `resolve` for every analysis mode and accumulates
//! its errors; resolution still runs to collect further diagnostics. Each ordinary import gets at
//! most one `ImportAbsent` error, in statement order: slash-delimited parent traversal first,
//! absolute-path spelling second, then template or scheme checks. A successful result certifies
//! only these lexical rules, not that an import exists or may be loaded.
//!
//! With no template map every leading `§` form is rejected. With a map, template keys and the
//! built-in `src` name are accepted after structural checks; map values are never inspected.
//! Inputs remain immutable and no files or processes are accessed.

use std::collections::BTreeMap;

use crate::{SemanticError, SemanticErrorKind};
use radix_lexer::Interner;
use radix_syntax::{Program, StmtKind};

/// Byte length of the `§` character in UTF-8.
const GLYPH_BYTE_LEN: usize = 2;

/// Validate ordinary import specifiers in `program.statements` without resolving them.
///
/// Path symbols must belong to `interner`. Only top-level imports with no target
/// word are examined; the AST is not recursively walked. `templates = None`
/// rejects all leading `§` paths. `Some`, even an empty map, enables template
/// validation and the implicit `src` name; only keys matter, never expansion values.
/// This routine does not mutate the AST, load modules, or stop later resolution.
///
/// # Errors
///
/// Returns a nonempty vector of `ImportAbsent` errors for forbidden forms, at most
/// one per ordinary import, in statement order. The first applicable check wins;
/// template-specific priority is bare glyph, positional name, repeated glyph, then
/// unknown name. `Ok(())` includes programs with no ordinary imports and proves
/// no provider existence, file containment, or visibility property.
///
/// # Panics
///
/// Panics if an examined path symbol is out of bounds in `interner`.
pub fn validate_import_paths(
    program: &Program,
    interner: &Interner,
    templates: Option<&BTreeMap<String, String>>,
) -> Result<(), Vec<SemanticError>> {
    // Default set of known template names, accepted even when the manifest's
    // template map does not spell them. Expansion of `§src` belongs to the
    // package's source-path policy, not this name check. These defaults apply
    // only when a template map is present; bare-file mode has no expansion context.
    let default_template_names: [&str; 1] = ["src"];
    let mut errors = Vec::new();

    for stmt in &program.statements {
        let StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        if decl.target.is_some() {
            // A target-native import (`import python "math" m`) names the
            // target's own module space; these path rules do not apply.
            continue;
        }
        let path = interner.resolve(decl.path);

        // Each check reports the first matching issue and moves to the next
        // specifier: one error per import, never a cascade.

        // `..` segments could escape the package root.
        if contains_parent_traversal(path) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ImportParentTraversal,
                    SemanticErrorKind::ImportAbsent,
                    decl.span,
                )
                .with_arg("path", path),
            );
            continue;
        }

        // An absolute path (Unix `/` or Windows drive letter) names a
        // machine location, not a package-relative module.
        if is_absolute_path(path) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ImportAbsolutePath,
                    SemanticErrorKind::ImportAbsent,
                    decl.span,
                )
                .with_arg("path", path),
            );
            continue;
        }

        // The specifier must take one of the known forms.
        if path.starts_with('§') {
            // Template form: validate `§name/rest`.
            let Some(templates) = templates else {
                // In no-template modes (script/bare files) there is no
                // package manifest to expand a template against, so every
                // `§` form is rejected — including `§src`, whose implicit
                // admission also requires a package template context.
                errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::ImportUnknownTemplate,
                        SemanticErrorKind::ImportAbsent,
                        decl.span,
                    )
                    .with_arg("name", path),
                );
                continue;
            };

            validate_template_specifier(
                path,
                templates,
                &default_template_names,
                decl.span,
                &mut errors,
            );
        } else if is_valid_provider_import(path) {
            // Provider form: `provider:module` — allowed.
        } else if path.starts_with("./") {
            // Relative form: `./rel` — allowed (`..` was already rejected).
        } else {
            // Not a known form: reject as an unknown scheme.
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ImportUnknownScheme,
                    SemanticErrorKind::ImportAbsent,
                    decl.span,
                )
                .with_arg("path", path),
            );
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Validate one `§name/rest` template specifier against the known template
/// names, appending at most one error.
///
/// Order matters for the reported issue: a bare glyph, then a positional
/// hole, then a duplicate `§`, then the name's existence — the earlier a
/// specifier is structurally broken, the less useful name knowledge is.
/// The caller must have established a leading `§`: byte slicing relies on that
/// UTF-8 prefix. Template values are irrelevant until a later expansion phase.
fn validate_template_specifier(
    path: &str,
    templates: &BTreeMap<String, String>,
    default_names: &[&str],
    span: radix_lexer::Span,
    errors: &mut Vec<SemanticError>,
) {
    // `§` is multi-byte; the constant keeps the byte offset correct where a
    // character count would slice mid-codepoint.
    let after_glyph = &path[GLYPH_BYTE_LEN..];

    // Bare `§/…` — no template name after the glyph.
    if after_glyph.is_empty() || after_glyph.starts_with('/') {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ImportBareGlyph,
            SemanticErrorKind::ImportAbsent,
            span,
        ));
        return;
    }

    // `§N` / `§0` positional holes: a number where a name goes would look
    // like a positional template argument, which the form does not have.
    if after_glyph.starts_with(|c: char| c.is_ascii_digit()) {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ImportPositionalHole,
            SemanticErrorKind::ImportAbsent,
            span,
        ));
        return;
    }

    // Count `§` holes — only one is allowed; a second glyph anywhere in
    // the specifier (including the rest) is a template composition the
    // import form does not express.
    let hole_count = path.matches('§').count();
    if hole_count > 1 {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ImportMultipleHoles,
                SemanticErrorKind::ImportAbsent,
                span,
            )
            .with_arg("path", path),
        );
        return;
    }

    // The name must be a manifest template or one of the built-in names
    // above; anything else names a template nobody declared.
    let name = strip_template_name(path);
    if name.is_empty() {
        errors.push(SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ImportBareGlyph,
            SemanticErrorKind::ImportAbsent,
            span,
        ));
        return;
    }

    let is_known = templates.contains_key(name) || default_names.contains(&name);
    if !is_known {
        errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ImportUnknownTemplate,
                SemanticErrorKind::ImportAbsent,
                span,
            )
            .with_arg("name", name),
        );
    }
}

/// Extract the template name from a `§name/rest` specifier.
///
/// Requires a leading `§`, supplied by the template-validation branch. The name
/// extends to the first `/` or end of input; an absent name returns `""`.
/// The suffix is not validated or expanded by this helper.
fn strip_template_name(path: &str) -> &str {
    let after_glyph = &path[GLYPH_BYTE_LEN..];
    if let Some(slash) = after_glyph.find('/') {
        &after_glyph[..slash]
    } else {
        after_glyph
    }
}

/// Returns `true` if the path contains a `..` segment.
///
/// Uses exact slash-separated components: `...` and `name..` are not traversal.
/// Backslashes and encoded separators are not normalized here, so this is not
/// a substitute for containment checks on a resolved filesystem path.
fn contains_parent_traversal(path: &str) -> bool {
    path.split('/').any(|component| component == "..")
}

/// Recognize a leading `/` or a Windows-style drive prefix (`C:...`).
/// This is a lexical spelling test, not a Windows path parser: it requires an
/// ASCII letter before the colon so malformed `@:mod` specifiers report an
/// unknown scheme rather than an absolute path.
fn is_absolute_path(path: &str) -> bool {
    let mut chars = path.chars();
    match (chars.next(), chars.next()) {
        (Some('/'), _) => true,
        (Some(drive), Some(':')) => drive.is_ascii_alphabetic(),
        _ => false,
    }
}

/// Returns `true` if `segment` is a valid owner or package name inside `@<owner>/<pkg>`.
///
/// Accepts nonempty ASCII alphanumerics, `_`, `-`, and `.`, rejecting `.`, `..`,
/// or any `..` substring so scoped providers cannot smuggle parent traversal.
fn is_valid_scoped_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && !segment.contains("..")
        && segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
}

/// Returns `true` if `provider` is a valid scoped (`@<owner>/<pkg>`) or unscoped
/// provider prefix before `:`.
fn is_valid_provider_prefix(provider: &str) -> bool {
    if let Some(rest) = provider.strip_prefix('@') {
        let Some((owner, pkg)) = rest.split_once('/') else {
            return false;
        };
        if pkg.contains('/') {
            return false;
        }
        return is_valid_scoped_segment(owner) && is_valid_scoped_segment(pkg);
    }
    !provider.is_empty()
        && provider
            .chars()
            .all(|ch| ch.is_alphanumeric() || matches!(ch, '_' | '-'))
}

/// Returns `true` if the path is a valid `provider:module` or `@owner/pkg:module` form.
///
/// Accepts either a scoped provider (`@<owner>/<pkg>`) or an unscoped provider
/// followed by a single `:` and a nonempty `/`-delimited module payload without
/// `//`, extra `:`, whitespace, or `.` / `..` segments. Earlier traversal and
/// absolute-spelling checks still take precedence.
fn is_valid_provider_import(path: &str) -> bool {
    let Some((provider, module)) = path.split_once(':') else {
        return false;
    };
    if !is_valid_provider_prefix(provider) {
        return false;
    }
    if module.is_empty()
        || module.contains("//")
        || module.contains(':')
        || module.chars().any(char::is_whitespace)
    {
        return false;
    }
    module
        .split('/')
        .all(|segment| !segment.is_empty() && segment != "." && segment != "..")
}
