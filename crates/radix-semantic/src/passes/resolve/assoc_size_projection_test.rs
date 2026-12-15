use super::*;
use crate::{ScopeKind, SymbolKind};
use radix_parser::parse;

#[test]
fn assoc_size_projection_scoped_bounds() {
    let parsed = parse(crate::test_support::lex_latin(
        "functio f<T implet A ∩ B ∩ A, U implet Empty, V>(T x) {}\nimplendum A { fixum magnitudo N }\nimplendum B { fixum magnitudo N fixum magnitudo M }\nimplendum Empty {}
genus Holder { functio method<T implet B>(T x) {} }
functio unrelated<T implet Empty>(T x) {}",
    ));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().unwrap();
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    crate::passes::collect::collect(program, &mut resolver, &mut types).unwrap();
    resolve(program, &mut resolver, &parsed.interner, &mut types).unwrap();
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!()
    };
    let a = resolver
        .lookup(func.type_params[0].bounds[0].name.name)
        .unwrap();
    let b = resolver
        .lookup(func.type_params[0].bounds[1].name.name)
        .unwrap();
    let StmtKind::Interface(interface) = &program.statements[1].kind else {
        panic!()
    };
    let n = interface.sizes[0].name.name;
    let StmtKind::Interface(interface) = &program.statements[2].kind else {
        panic!()
    };
    let m = interface.sizes[1].name.name;
    // Capture the identities installed by the actual pass, then query them in a
    // fresh lexical frame. The pass has already exited their original scopes.
    let t = resolver
        .projection_param_for_test(func.type_params[0].name.span)
        .unwrap();
    let u = resolver
        .projection_param_for_test(func.type_params[1].name.span)
        .unwrap();
    let v = resolver
        .projection_param_for_test(func.type_params[2].name.span)
        .unwrap();
    assert_eq!(resolver.assoc_size_projection(t, n), None);
    resolver.enter_scope(ScopeKind::Function);
    for id in [t, u, v] {
        let symbol = resolver.get_symbol(id).unwrap().clone();
        resolver.define(symbol).unwrap();
    }
    assert_eq!(resolver.assoc_size_projection(t, n), Some(vec![a, b]));
    assert_eq!(resolver.assoc_size_projection(t, m), Some(vec![b]));
    assert_eq!(resolver.assoc_size_projection(u, n), Some(vec![]));
    assert_eq!(resolver.assoc_size_projection(v, n), None);
    let mut errors = vec![];
    resolver.enter_scope(ScopeKind::Block);
    stmt::define_symbol(
        &mut resolver,
        func.type_params[0].name.name,
        func.type_params[0].name.span,
        SymbolKind::TypeParam,
        false,
        &mut errors,
    );
    assert_eq!(resolver.assoc_size_projection(t, n), None);
    resolver.exit_scope();
    assert_eq!(resolver.assoc_size_projection(t, n), Some(vec![a, b]));
    // Value/field bindings with the same spelling cannot replace a type identity.
    for kind in [SymbolKind::Local, SymbolKind::Field] {
        resolver.enter_scope(ScopeKind::Block);
        stmt::define_symbol(
            &mut resolver,
            func.type_params[0].name.name,
            func.type_params[0].name.span,
            kind,
            false,
            &mut errors,
        );
        let value = resolver.lookup(func.type_params[0].name.name).unwrap();
        assert_eq!(resolver.assoc_size_projection(value, n), None);
        assert_eq!(resolver.assoc_size_projection(t, n), Some(vec![a, b]));
        resolver.exit_scope();
    }
    resolver.exit_scope();
    assert_eq!(resolver.assoc_size_projection(t, n), None);
    let StmtKind::Class(class) = &program.statements[4].kind else {
        panic!()
    };
    let radix_syntax::ClassMemberKind::Method(method) = &class.members[0].kind else {
        panic!()
    };
    let method_t = resolver
        .projection_param_for_test(method.type_params[0].name.span)
        .unwrap();
    resolver.enter_scope(ScopeKind::Function);
    resolver
        .define(resolver.get_symbol(method_t).unwrap().clone())
        .unwrap();
    assert_eq!(resolver.assoc_size_projection(method_t, n), Some(vec![b]));
    assert_eq!(resolver.assoc_size_projection(t, n), None);
    resolver.exit_scope();
    let StmtKind::Func(other_func) = &program.statements[5].kind else {
        panic!()
    };
    let other_t = resolver
        .projection_param_for_test(other_func.type_params[0].name.span)
        .unwrap();
    resolver.enter_scope(ScopeKind::Function);
    resolver
        .define(resolver.get_symbol(other_t).unwrap().clone())
        .unwrap();
    assert_eq!(resolver.assoc_size_projection(other_t, n), Some(vec![]));
    assert_eq!(resolver.assoc_size_projection(t, n), None);
    resolver.exit_scope();
    resolver.enter_scope(ScopeKind::Function);
    stmt::define_symbol(
        &mut resolver,
        func.type_params[0].name.name,
        func.type_params[0].name.span,
        SymbolKind::TypeParam,
        false,
        &mut errors,
    );
    let other = resolver.lookup(func.type_params[0].name.name).unwrap();
    assert_eq!(resolver.assoc_size_projection(other, n), None);
    assert_eq!(resolver.assoc_size_projection(t, n), None);
    resolver.exit_scope();
}

#[test]
fn assoc_size_projection_imported_alias() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceLibraryIdentity, InterfaceNominalExport,
    };
    use std::collections::BTreeMap;
    let make = |sizes: Option<Vec<&str>>| {
        let mut interface = FileInterface::new();
        interface.identity = Some(InterfaceLibraryIdentity {
            provider: "test".into(),
            package: None,
            module_path: vec!["same".into()],
        });
        interface.insert(FileExport {
            name: "Forma".into(),
            kind: FileExportKind::Interface(InterfaceNominalExport {
                name: "Forma".into(),
                params: vec![],
                methods: vec![],
                variants: vec![],
                shared_fields: vec![],
                radix_contract: None,
            }),
        });
        if let Some(sizes) = sizes {
            interface.assoc_size_requirements.insert(
                "Forma".into(),
                sizes.into_iter().map(str::to_owned).collect(),
            );
        }
        interface
    };
    for (left, right, expected) in [
        (Some(vec!["N", "N"]), Some(vec!["N"]), Some(true)),
        (Some(vec![]), Some(vec![]), Some(false)),
        (None, None, None),
        (Some(vec!["N"]), None, None),
        (Some(vec!["N"]), Some(vec![]), None),
    ] {
        let mut parsed = parse(crate::test_support::lex_latin(
            "importa ex \"a\" fixum Forma ut Alias\nfunctio f<T implet Alias>(T x) {}",
        ));
        assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
        let program = parsed.program.as_ref().unwrap();
        let mut resolver = Resolver::new();
        let mut types = TypeTable::new();
        crate::passes::collect::collect(program, &mut resolver, &mut types).unwrap();
        resolver
            .set_file_interfaces_from_snapshots(
                &BTreeMap::from([("a".into(), make(left)), ("b".into(), make(right))]),
                &mut parsed.interner,
                &mut types,
            )
            .unwrap();
        resolve(program, &mut resolver, &parsed.interner, &mut types).unwrap();
        let StmtKind::Func(func) = &program.statements[1].kind else {
            panic!()
        };
        let alias = resolver
            .lookup(func.type_params[0].bounds[0].name.name)
            .unwrap();
        let contract = resolver.selective_import_nominal(alias).unwrap();
        let n = parsed.interner.intern("N");
        let t = resolver
            .projection_param_for_test(func.type_params[0].name.span)
            .unwrap();
        resolver.enter_scope(ScopeKind::Function);
        resolver
            .define(resolver.get_symbol(t).unwrap().clone())
            .unwrap();
        assert_eq!(
            resolver.assoc_size_projection(t, n),
            expected.map(|matches| if matches { vec![contract] } else { vec![] })
        );
    }

    // A rejected duplicate generic cannot attach its bounds to the first parameter.
    let parsed = parse(crate::test_support::lex_latin(
        "functio f<T, T implet A>(T x) {}\nimplendum A { fixum magnitudo N }",
    ));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().unwrap();
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    crate::passes::collect::collect(program, &mut resolver, &mut types).unwrap();
    assert!(resolve(program, &mut resolver, &parsed.interner, &mut types).is_err());
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!()
    };
    let StmtKind::Interface(interface) = &program.statements[1].kind else {
        panic!()
    };
    let t = resolver
        .projection_param_for_test(func.type_params[0].name.span)
        .unwrap();
    resolver.enter_scope(ScopeKind::Function);
    resolver
        .define(resolver.get_symbol(t).unwrap().clone())
        .unwrap();
    assert_eq!(
        resolver.assoc_size_projection(t, interface.sizes[0].name.name),
        None
    );
}
