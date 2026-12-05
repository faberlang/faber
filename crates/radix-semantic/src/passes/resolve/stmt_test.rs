use crate::passes::{collect, resolve};
use crate::{Resolver, TypeTable};
use radix_diagnostics::DiagnosticId;
use radix_parser::parse;

#[test]
fn modifier_bindings_resolve_in_functions_and_methods() {
    let source = r#"
functio f() argumenta args errata errs optiones opts exitus status {
    nota args, errs, opts, status
}
genus C {
    functio m() argumenta args errata errs optiones opts exitus status {
        nota args, errs, opts, status
    }
}
functio g() exitus 0 { nota missing }
"#;
    let parsed = parse(crate::test_support::lex_latin(source));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");
    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("missing name must be rejected");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(
        errors[0].diagnostic_id,
        Some(DiagnosticId::UnknownIdentifier)
    );
    let span = errors[0].span;
    assert_eq!(&source[span.start as usize..span.end as usize], "missing");
}
