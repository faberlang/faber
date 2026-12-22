use super::*;
use crate::test_support::{AnalyzedFixture, analyze_source_la};

fn scan_fixture(fixture: &AnalyzedFixture) -> FxHashMap<CallableKey, CallableFacts> {
    let hir = fixture.hir.as_ref().unwrap();
    let module_facts = crate::passes::kernel_legality::collect_facts(hir, &fixture.interner);
    let contracts = super::super::signatures::collect_contracts(hir, &fixture.resolver);
    let authored = super::super::signatures::collect(hir, &fixture.resolver);
    scan(
        hir,
        &fixture.resolver,
        &fixture.types,
        &fixture.interner,
        &module_facts,
        &contracts,
        &authored,
    )
}

#[test]
fn local_edges_follow_calls_but_not_uninvoked_closure_bodies() {
    let fixture = analyze_source_la(
        r#"
functio leaf() → signatus { redde 1 }
functio hidden() → signatus { redde 2 }
functio middle() → signatus { redde leaf() }
functio top() → signatus {
    sit () → signatus f ← functio () → signatus ∴ hidden()
    redde middle() + middle()
}
implendum Opus { functio leaf() → signatus }
functio dispatch(Opus o) → signatus { redde o.leaf() }
genus Maker {
    functio leaf() → signatus { redde 3 }
    functio middle(Maker other) → signatus { redde other.leaf() }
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
    let facts = scan_fixture(&fixture);
    assert_eq!(facts[&names["top"]].callees, vec![names["middle"]]);
    assert_eq!(facts[&names["middle"]].callees, vec![names["leaf"]]);
    assert!(facts[&names["hidden"]].callees.is_empty());
    assert!(facts[&names["dispatch"]].callees.is_empty());
    assert!(!facts[&names["dispatch"]].intrinsic.is_static);
    assert_eq!(
        facts[&names["method_middle"]].callees,
        vec![names["method_leaf"]]
    );
}

#[test]
fn allocation_sites_exclude_nested_closure_bodies() {
    let fixture = analyze_source_la(
        r#"
functio allocating(signatus n) → textus { redde "hello=§"(n) }
functio literal_text() → textus { redde "hello" }
functio clean() → signatus { redde 1 }
functio asynchronous() fiet → signatus { redde 1 }
genus Example {
    functio allocating(signatus n) → textus { redde "hello=§"(n) }
    functio literal_text() → textus { redde "hello" }
    functio clean() → signatus { redde 1 }
}
functio outer() → signatus {
    sit (signatus) → textus f ← functio (signatus n) → textus ∴ "hello=§"(n)
    redde 1
}
"#,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = scan_fixture(&fixture);
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            if [
                "allocating",
                "literal_text",
                "clean",
                "outer",
                "asynchronous",
            ]
            .contains(&name)
            {
                assert_eq!(
                    !facts[&CallableKey::Function(item.def_id)]
                        .intrinsic
                        .is_static,
                    name == "allocating" || name == "asynchronous",
                    "{name}"
                );
            }
        }
        if let HirItemKind::Struct(s) = &item.kind {
            for method in &s.methods {
                let name = fixture.interner.resolve(method.func.name);
                assert_eq!(
                    !facts[&CallableKey::Method(item.def_id, method.func.name)]
                        .intrinsic
                        .is_static,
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
functio dup(copy lista<signatus> xs) → vacuum { nota xs.longitudo() }
functio copied(lista<signatus> xs) → vacuum { dup(copy xs) }
functio grow(varia lista<signatus> xs) → vacuum { xs.appende(1) }
functio read(lista<signatus> xs) → vacuum { nota xs.longitudo() }
functio capture(signatus x) → vacuum {
    sit () captura → signatus f ← functio () captura → signatus ∴ x
}
functio nested() → vacuum {
    sit () → vacuum f ← functio () → vacuum ∴ dup(copy [1])
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = scan_fixture(&fixture);
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            assert_eq!(
                !facts[&CallableKey::Function(item.def_id)]
                    .intrinsic
                    .is_static,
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
implendum Lectum { functio lege() → signatus }
genus Liber implet Lectum {
    sit signatus paginae
    functio lege() → signatus { redde ego.paginae }
}
functio boxed_local(Liber l) → vacuum { sit Lectum p ← l }
functio boxed_return(Liber l) → Lectum { redde l }
functio boxed_assign(varia Liber l, varia Lectum p) → vacuum { varia Lectum q ← p
    q ← l }
functio passthrough(Lectum p) → Lectum { sit Lectum q ← p
    redde q }
functio nested(Liber l) → vacuum {
    sit (Liber) → Lectum f ← functio (Liber x) → Lectum ∴ x
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = scan_fixture(&fixture);
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            assert_eq!(
                !facts[&CallableKey::Function(item.def_id)]
                    .intrinsic
                    .is_static,
                name.starts_with("boxed_"),
                "{name}"
            );
        }
    }
}

#[test]
fn call_argument_boxing_and_indirect_contracts_falsify_intrinsic_static() {
    let fixture = analyze_source_la(
        r"
implendum Lectum { functio lege() generis → signatus }
genus Liber implet Lectum {
    sit signatus paginae
    functio lege() generis → signatus { redde ego.paginae }
}
genus Capsa {
    functio accipit(Lectum x) → signatus { redde x.lege() }
}
implendum Portus {
    functio accipit_static(Lectum x) generis → signatus
    functio accipit_plain(Lectum x) → signatus
}
functio sink(Lectum x) → signatus { redde x.lege() }
functio boxed_fn_arg(Liber l) → signatus { redde sink(l) }
functio boxed_method_arg(Capsa c, Liber l) → signatus { redde c.accipit(l) }
functio boxed_iface_arg(Portus p, Liber l) → signatus { redde p.accipit_static(l) }
functio passthrough_fn_arg(Lectum x) → signatus { redde sink(x) }
functio passthrough_method_arg(Capsa c, Lectum x) → signatus { redde c.accipit(x) }
functio passthrough_iface_static(Portus p, Lectum x) → signatus { redde p.accipit_static(x) }
functio passthrough_iface_plain(Portus p, Lectum x) → signatus { redde p.accipit_plain(x) }
functio indirect_static((signatus) generis → signatus f, signatus x) → signatus { redde f(x) }
functio indirect_plain((signatus) → signatus f, signatus x) → signatus { redde f(x) }
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = scan_fixture(&fixture);
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            let expect_static = matches!(
                name,
                "sink"
                    | "passthrough_fn_arg"
                    | "passthrough_method_arg"
                    | "passthrough_iface_static"
                    | "indirect_static"
            );
            assert_eq!(
                facts[&CallableKey::Function(item.def_id)]
                    .intrinsic
                    .is_static,
                expect_static,
                "{name}"
            );
        }
    }
}

#[test]
fn purity_facts_record_local_effects_and_skip_uninvoked_closures() {
    let fixture = analyze_source_la(
        r#"
functio clean() → signatus { redde 1 }
functio effect() → vacuum { scribe 1 }
functio asynchronous() fiet → signatus { redde 1 }
functio nested() → vacuum {
    sit () → vacuum f ← functio () → vacuum { scribe 1 }
}
"#,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let facts = scan_fixture(&fixture);
    for item in &fixture.hir.as_ref().unwrap().items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            assert_eq!(
                facts[&CallableKey::Function(item.def_id)].intrinsic.is_pure,
                name == "clean" || name == "nested",
                "{name}"
            );
        }
    }
}

#[test]
fn a_range_index_allocates_so_its_function_is_not_static() {
    let fixture = analyze_source_la(
        r"
functio sub(lista<signatus> xs) → lista<signatus> { redde xs[0 ‥ 2] }
functio first(lista<signatus> xs) → signatus { redde xs[0] }
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = scan_fixture(&fixture);
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            let name = fixture.interner.resolve(func.name);
            assert_eq!(
                facts[&CallableKey::Function(item.def_id)]
                    .intrinsic
                    .is_static,
                name == "first",
                "{name}"
            );
        }
    }
}

#[test]
fn an_allocating_typed_single_element_index_read_is_still_a_read() {
    let fixture = analyze_source_la(
        r"
functio nomen(lista<textus> xs) purus generis → textus { redde xs[0] }
functio primam(lista<lista<signatus>> xss) purus generis → lista<signatus> { redde xss[0] }
functio fenestra(lista<signatus> xs) → lista<signatus> { redde xs[0 ‥ 2] }
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().unwrap();
    let facts = scan_fixture(&fixture);
    let mut checked = 0;
    for item in &hir.items {
        if let HirItemKind::Function(func) = &item.kind {
            checked += 1;
            let name = fixture.interner.resolve(func.name);
            assert_eq!(
                facts[&CallableKey::Function(item.def_id)]
                    .intrinsic
                    .is_static,
                name != "fenestra",
                "{name}"
            );
        }
    }
    assert_eq!(checked, 3);
}
