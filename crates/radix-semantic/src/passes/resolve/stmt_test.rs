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

#[test]
fn apud_coordinate_shadowing_reports_e2032_only_in_inner_scopes() {
    let shadowing_cases = [
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs apud [i] sit a {\n        sit _ i ← 9\n        nota i, a\n    }\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    sit _ ys ← [3, 4]\n    itera ex xs apud [i] sit a {\n        itera ex ys apud [i] sit b { nota i, a, b }\n    }\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs apud [i] sit a {\n        sit _ f ← functio (signatus i) → signatus { redde i }\n        nota f, a\n    }\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ab 0‥2, ab 0‥3 apud [i, j] sit x, y { sit _ i ← 9\n nota i, j, x, y, xs }\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs apud [i] sit a {\n        fac { nota a } cape i { nota i }\n    }\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    sit _ r ← reducta via summa ex xs apud [i] sit a { sit _ i ← 1\n redde a + i }\n    nota r\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    sit _ s ← scan via summa ex xs apud [i] filum lane sit a { sit _ i ← 1\n redde a + i }\n    nota s\n}",
    ];
    for source in shadowing_cases {
        let parsed = parse(crate::test_support::lex_latin(source));
        assert!(parsed.errors.is_empty(), "{source}: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("program");
        let mut resolver = Resolver::new();
        let mut types = TypeTable::new();
        collect::collect(program, &mut resolver, &mut types).expect("collect");
        let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
            .expect_err("inner shadowing of apud coordinate must fail");
        assert!(
            errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::ApudCoordinateShadowing)),
            "{source}: expected E2032, got {errors:?}"
        );
    }

    // Same-frame collision must stay DuplicateDefinition, not E2032.
    for source in [
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs apud [i, i] sit a { nota a }\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs apud [i] sit i { nota i }\n}",
    ] {
        let parsed = parse(crate::test_support::lex_latin(source));
        assert!(parsed.errors.is_empty(), "{source}: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("program");
        let mut resolver = Resolver::new();
        let mut types = TypeTable::new();
        collect::collect(program, &mut resolver, &mut types).expect("collect");
        let errors = resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
            .expect_err("same-frame collision must fail");
        assert!(
            errors
                .iter()
                .any(|e| e.diagnostic_id == Some(DiagnosticId::DuplicateDefinition)),
            "{source}: expected DuplicateDefinition, got {errors:?}"
        );
        assert!(
            errors
                .iter()
                .all(|e| e.diagnostic_id != Some(DiagnosticId::ApudCoordinateShadowing)),
            "{source}: unexpected E2032 in same-frame collision: {errors:?}"
        );
    }

    // Reverse direction (apud shadowing ordinary outer local) and sibling loops remain legal.
    for source in [
        "incipit {\n    sit _ i ← 1\n    sit _ xs ← [1, 2]\n    itera ex xs apud [i] sit a { nota i, a }\n    nota i\n}",
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs apud [i] sit a { nota i, a }\n    itera ex xs apud [i] sit b { nota i, b }\n}",
    ] {
        let parsed = parse(crate::test_support::lex_latin(source));
        assert!(parsed.errors.is_empty(), "{source}: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("program");
        let mut resolver = Resolver::new();
        let mut types = TypeTable::new();
        collect::collect(program, &mut resolver, &mut types).expect("collect");
        resolve::resolve(program, &mut resolver, &parsed.interner, &mut types)
            .unwrap_or_else(|e| panic!("{source}: expected clean resolve, got {e:?}"));
    }
}
