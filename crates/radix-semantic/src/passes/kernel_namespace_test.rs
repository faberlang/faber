//! Coverage for residual `faber:*` import validation.
//!
//! N2 deleted the kernel modules. `faber:*` imports fail closed as unknown.

use super::kernel_namespace::validate_kernel_imports;
use crate::test_support::args_have_no_legacy_message;
use crate::{SemanticError, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;
use radix_parser;

fn parse_program(source: &str) -> (radix_syntax::Program, radix_lexer::Interner) {
    let lex = crate::test_support::lex_latin(source);
    let parse = radix_parser::parse(lex);
    let interner = parse.interner;
    let program = parse.program.expect("parse");
    (program, interner)
}

fn analyze_imports(source: &str) -> Vec<SemanticError> {
    let (program, interner) = parse_program(source);
    validate_kernel_imports(&program, &interner)
        .err()
        .unwrap_or_default()
}

fn expect_structured_error<'a>(
    errors: &'a [SemanticError],
    kind: SemanticErrorKind,
    id: DiagnosticId,
    expected_args: &[(&str, &str)],
) -> &'a SemanticError {
    let err = errors
        .iter()
        .find(|err| {
            err.kind == kind
                && err.diagnostic_id == Some(id)
                && expected_args.iter().all(|(name, value)| {
                    err.args
                        .iter()
                        .any(|arg| arg.name == *name && arg.value == *value)
                })
        })
        .expect("structured semantic diagnostic");
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
    err
}

#[test]
fn named_faber_imports_pass_kernel_glob_validation() {
    let errors = analyze_imports(
        r#"
importa ex "faber:console" console
importa ex "faber:json" json
importa ex "faber:http/client" client
"#,
    );
    assert!(
        errors.is_empty(),
        "named faber:<module> imports resolve through the built-in stdlib; got {errors:?}"
    );
}

#[test]
fn kernel_glob_import_is_empty() {
    let errors = analyze_imports(r#"importa ex "faber:*" faber"#);
    assert!(
        errors.is_empty(),
        "empty glob still parses; unexpected errors: {errors:?}"
    );
}

#[test]
fn kernel_glob_import_rejects_re_export() {
    let errors = analyze_imports(r#"importa ex "faber:*" publica faber"#);
    assert_eq!(errors.len(), 1);
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImportAbsent,
        DiagnosticId::KernelGlobReexport,
        &[("path", "faber:*")],
    );
}
