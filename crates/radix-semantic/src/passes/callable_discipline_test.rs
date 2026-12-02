use super::callable_discipline::collect;
use crate::test_support::analyze_source_la;

#[test]
fn collects_authored_function_and_closure_marks() {
    let fixture = analyze_source_la(
        r"
functio duplica(numerus x) purus generis → numerus { redde x + x }
functio ordinaria() → numerus { redde 1 }
incipit {
    sit (numerus) generis → numerus f ← numerus n generis → numerus ∴ n + 1
    sit (numerus) → numerus g ← numerus n → numerus ∴ n + 1
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let marks = collect(fixture.hir.as_ref().unwrap(), &fixture.resolver);
    assert!(
        marks
            .declarations
            .values()
            .any(|m| m.is_pure && m.is_static)
    );
    assert!(
        marks
            .declarations
            .values()
            .any(|m| !m.is_pure && !m.is_static)
    );
    assert_eq!(marks.closures.len(), 2);
    assert_eq!(marks.closures.values().filter(|m| m.is_static).count(), 1);
    assert!(
        marks
            .closures
            .values()
            .all(|m| !m.is_capturing && !m.is_async)
    );
}

#[test]
fn collects_methods_interfaces_and_nested_capture() {
    let fixture = analyze_source_la(
        r"
implendum Lectum { functio lege() generis → numerus }
genus Capsa {
    functio lege() generis → numerus { redde 1 }
}
functio lente() fiet → numerus { redde 1 }
incipit {
    sit numerus x ← 2
    sit () captura → numerus f ← () captura → numerus ∴ x
    sit () → () generis → numerus g ← () → () generis → numerus ∴ () generis → numerus ∴ 1
}
",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let marks = collect(fixture.hir.as_ref().unwrap(), &fixture.resolver);
    assert_eq!(
        marks.declarations.values().filter(|m| m.is_static).count(),
        2
    );
    assert_eq!(
        marks.declarations.values().filter(|m| m.is_async).count(),
        1
    );
    assert_eq!(marks.closures.len(), 3);
    assert_eq!(
        marks.closures.values().filter(|m| m.is_capturing).count(),
        1
    );
    assert_eq!(marks.closures.values().filter(|m| m.is_static).count(), 1);
}
