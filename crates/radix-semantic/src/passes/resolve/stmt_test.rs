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

#[test]
fn unresolved_retired_var_in_binding_type_head_surfaces_var_retired() {
    let source = "incipit { sit var x ← 5 }";
    let parsed = parse(crate::test_support::lex_latin(source));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");
    let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect_err("unresolved var in binding type-head must be rejected");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::VarRetired));
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "keyword" && arg.value == "var"),
        "{errors:?}"
    );
    assert!(
        errors[0]
            .args
            .iter()
            .any(|arg| arg.name == "name" && arg.value == "x"),
        "{errors:?}"
    );
}

#[test]
fn declared_type_named_var_remains_valid_in_binding_type_head() {
    let source = "genus var { sit signatus v }\nincipit { sit var x ← var { v ← 1 } }";
    let parsed = parse(crate::test_support::lex_latin(source));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(program, &mut resolver, &mut types).expect("collect");
    resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
        .expect("declared class named var must resolve cleanly");
}

#[test]
fn failure_channel_unknown_namespace_keeps_lowering_diagnostic() {
    for source in [
        "functio f() → textus ⇥ absent.Fault { redde \"x\" }",
        "genus Reader { functio f() → textus ⇥ absent.Fault { redde \"x\" } }",
        "implendum Reader { functio f() → textus ⇥ absent.Fault }",
        "incipit { sit _ f ← functio () → signatus ⇥ absent.Fault { redde 1 } }",
        "functio f((signatus) → signatus ⇥ absent.Fault op) {}",
    ] {
        let parsed = parse(crate::test_support::lex_latin(source));
        assert!(parsed.errors.is_empty(), "{source}: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("program");
        let mut resolver = Resolver::new();
        let mut types = TypeTable::new();
        collect::collect(program, &mut resolver, &mut types).expect("collect");
        let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
            .expect_err("unknown namespace must be rejected");
        assert!(errors.iter().any(|error| error.diagnostic_id == Some(DiagnosticId::SemanticUnknownNamespace008)), "{source}: {errors:?}");
    }
}
