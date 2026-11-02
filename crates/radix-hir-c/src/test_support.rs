//! Source-compilation and output assertions shared by the C target's Rust tests.
//!
//! These helpers pass source through `radix_module::driver::compile` with the C
//! target and development locale root. Callers supply a diagnostic filename and
//! complete source, or use `inline` to add English frontmatter. Success helpers
//! return generated C; rejection helpers require no output and inspect structured
//! diagnostic facts rather than localized prose. Failed expectations panic.
//!
//! Locale loading belongs to the module driver. These helpers do not write files,
//! launch a C compiler, or execute the generated program: pinned text proves emitted
//! shape only. `emitted` additionally normalizes interned text literals for assertions.

use crate::error::UNSUPPORTED_ISSUE;
use radix_module::codegen::Target;
use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{CompileResult, Output};

/// Compile complete source under the C target, retaining output and all diagnostics.
///
/// `name` identifies the source in diagnostics; this helper does not read that path.
/// Earlier front-end failures are returned unchanged, not asserted to be C rejections.
pub(crate) fn compile_c(name: &str, source: &str) -> CompileResult {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirC)
            .with_dev_locale_root(),
    );
    compile(&session, name, source, ModuleCompileRequest::default())
}

/// Extract the C translation unit from a complete-source compilation.
///
/// This checks the output variant, not the absence of warnings or other diagnostics.
///
/// # Panics
/// Panics if compilation produces no output or output for another target.
pub(crate) fn program(name: &str, source: &str) -> String {
    match compile_c(name, source).output {
        Some(Output::C(out)) => out.code,
        _ => panic!("expected a C program for {name}"),
    }
}

/// Return the `construct` argument of the first `CODEGEN001` diagnostic.
///
/// Requires absent output and the C leaf's `issue` and `target` facts. An earlier
/// semantic failure does not satisfy this assertion. Diagnostic arguments, not
/// rendered wording, identify a rejection independently of the message locale.
///
/// # Panics
/// Panics if output exists, the diagnostic or a required argument is missing, or
/// the issue/target does not identify the C leaf's unsupported-construct error.
pub(crate) fn rejected_construct(name: &str, source: &str) -> String {
    let result = compile_c(name, source);
    assert!(result.output.is_none(), "{name} must not emit a program");
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == Some("CODEGEN001"))
        .unwrap_or_else(|| panic!("expected CODEGEN001, got {:?}", result.diagnostics));
    let arg = |wanted: &str| {
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == wanted)
            .map_or_else(
                || panic!("missing diagnostic arg {wanted}"),
                |arg| arg.value.clone(),
            )
    };
    assert_eq!(arg("issue"), UNSUPPORTED_ISSUE);
    assert_eq!(arg("target"), "c");
    arg("construct")
}

/// Wrap a source body in English frontmatter and append a trailing newline.
///
/// `body` must not already contain frontmatter; it is not parsed or escaped here.
pub(crate) fn inline(body: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{body}\n")
}

/// Compile an English source body and normalize literal references in its C output.
///
/// Use `program` instead when literal pooling or static metadata is under test.
///
/// # Panics
/// Panics under the same missing/wrong-output conditions as `program`.
pub(crate) fn emitted(body: &str) -> String {
    deliteralize(&program("case.fab", &inline(body)))
}

/// Remove recognized literal statics and substitute their quoted C source at uses.
///
/// This is a textual normalizer for the emitter's current declaration spelling, not
/// a C parser or a semantics-preserving transformation for arbitrary C. It assumes
/// literal contents contain neither `, ` nor `);`, the delimiters used below.
/// Unrecognized lines remain unchanged. Tests can compare shape without depending
/// on pool indices; they cannot use this to prove the runtime text-header contract.
fn deliteralize(code: &str) -> String {
    let mut out = code.to_owned();
    for line in code.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("FABER_TEXT_LITERAL(") else {
            continue;
        };
        let Some(close) = rest.find(");") else {
            continue;
        };
        let mut parts = rest[..close].splitn(3, ", ");
        let name = parts.next().unwrap_or_default();
        let source = parts.next().unwrap_or_default();
        out = out
            .replace(&format!("{name}.s"), source)
            .replace(&format!("{trimmed}\n"), "");
    }
    out
}

/// Return the named C rejection for an English source body without frontmatter.
///
/// # Panics
/// Panics when the assertions documented by `rejected_construct` are not satisfied.
pub(crate) fn rejected(body: &str) -> String {
    rejected_construct("case.fab", &inline(body))
}
