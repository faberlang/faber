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
