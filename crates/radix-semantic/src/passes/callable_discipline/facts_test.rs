use super::*;
use crate::test_support::analyze_source_la;

#[test]
fn local_edges_follow_calls_but_not_uninvoked_closure_bodies() {
    let fixture = analyze_source_la(
        r#"
functio leaf() → numerus { redde 1 }
functio hidden() → numerus { redde 2 }
functio middle() → numerus { redde leaf() }
functio top() → numerus {
    sit () → numerus f ← () → numerus ∴ hidden()
    redde middle() + middle()
}
implendum Opus { functio leaf() → numerus }
functio dispatch(Opus o) → numerus { redde o.leaf() }
genus Maker {
    functio leaf() → numerus { redde 3 }
    functio middle(Maker other) → numerus { redde other.leaf() }
}
"#,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let mut names = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                names.insert(
                    fixture.interner.resolve(func.name).to_string(),
                    CallableKey::Function(item.def_id),
                );
            }
            HirItemKind::Struct(s) => {
                for method in &s.methods {
                    names.insert(
                        format!("method_{}", fixture.interner.resolve(method.func.name)),
                        CallableKey::Method(item.def_id, method.func.name),
                    );
                }
            }
            _ => {}
        }
    }
    let edges = local_edges(hir, &fixture.types);
    assert_eq!(edges[&names["top"]], vec![names["middle"]]);
    assert_eq!(edges[&names["middle"]], vec![names["leaf"]]);
    assert!(edges[&names["hidden"]].is_empty());
    assert!(edges[&names["dispatch"]].is_empty());
    assert_eq!(edges[&names["method_middle"]], vec![names["method_leaf"]]);
}

#[test]
fn allocation_sites_exclude_nested_closure_bodies() {
    let fixture = analyze_source_la(
        r#"
functio allocating() → textus { redde "hello" }
functio clean() → numerus { redde 1 }
functio asynchronous() fiet → numerus { redde 1 }
genus Example {
    functio allocating() → textus { redde "hello" }
    functio clean() → numerus { redde 1 }
}
functio outer() → numerus {
    sit () → textus f ← () → textus ∴ "hello"
    redde 1
}
"#,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = crate::passes::kernel_legality::collect_facts(hir, &fixture.interner);
    let authored = super::super::signatures::collect(hir, &fixture.resolver);
    let allocating = allocating_bodies(
        hir,
        &fixture.types,
        &fixture.resolver,
        &facts,
        &fixture.interner,
        &authored,
    );
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            if ["allocating", "clean", "outer", "asynchronous"].contains(&name) {
                assert_eq!(
                    allocating.contains(&CallableKey::Function(item.def_id)),
                    name == "allocating" || name == "asynchronous",
                    "{name}"
                );
            }
        }
        if let HirItemKind::Struct(s) = &item.kind {
            for method in &s.methods {
                let name = fixture.interner.resolve(method.func.name);
                assert_eq!(
                    allocating.contains(&CallableKey::Method(item.def_id, method.func.name)),
                    name == "allocating",
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn allocation_sites_include_copy_arguments_and_receiver_growth() {
    let fixture = analyze_source_la(
        r"
functio dup(copy lista<numerus> xs) → vacuum { nota xs.longitudo() }
functio copied(lista<numerus> xs) → vacuum { dup(copy xs) }
functio grow(varia lista<numerus> xs) → vacuum { xs.appende(1) }
functio read(lista<numerus> xs) → vacuum { nota xs.longitudo() }
functio capture(numerus x) → vacuum {
    sit () captura → numerus f ← () captura → numerus ∴ x
}
functio nested() → vacuum {
    sit () → vacuum f ← () → vacuum ∴ dup(copy [1])
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = crate::passes::kernel_legality::collect_facts(hir, &fixture.interner);
    let authored = super::super::signatures::collect(hir, &fixture.resolver);
    let allocating = allocating_bodies(
        hir,
        &fixture.types,
        &fixture.resolver,
        &facts,
        &fixture.interner,
        &authored,
    );
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            assert_eq!(
                allocating.contains(&CallableKey::Function(item.def_id)),
                name == "copied" || name == "grow" || name == "capture",
                "{name}"
            );
        }
    }
}

#[test]
fn allocation_sites_include_interface_boxing_but_not_passthrough() {
    let fixture = analyze_source_la(
        r"
implendum Lectum { functio lege() → numerus }
genus Liber implet Lectum {
    sit numerus paginae
    functio lege() → numerus { redde ego.paginae }
}
functio boxed_local(Liber l) → vacuum { sit Lectum p ← l }
functio boxed_return(Liber l) → Lectum { redde l }
functio boxed_assign(varia Liber l, varia Lectum p) → vacuum { varia Lectum q ← p
    q ← l }
functio passthrough(Lectum p) → Lectum { sit Lectum q ← p
    redde q }
functio nested(Liber l) → vacuum {
    sit (Liber) → Lectum f ← (Liber x) → Lectum ∴ x
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = crate::passes::kernel_legality::collect_facts(hir, &fixture.interner);
    let authored = super::super::signatures::collect(hir, &fixture.resolver);
    let allocating = allocating_bodies(
        hir,
        &fixture.types,
        &fixture.resolver,
        &facts,
        &fixture.interner,
        &authored,
    );
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            assert_eq!(
                allocating.contains(&CallableKey::Function(item.def_id)),
                name.starts_with("boxed_"),
                "{name}"
            );
        }
    }
}
