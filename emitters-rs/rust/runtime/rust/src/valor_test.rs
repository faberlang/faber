use crate::{Tabula, Valor, display::valor};
use std::collections::BTreeMap;

#[test]
fn mutated_order_preserves_duplicates_and_sorted_tail() {
    let fields = BTreeMap::from([
        ("b".to_owned(), Valor::Numerus(2)),
        ("c".to_owned(), Valor::Numerus(3)),
    ]);
    let mut tabula = Tabula::ordered(fields, vec!["c".into(), "missing".into(), "c".into()]);
    tabula.insert("z".into(), Valor::Numerus(26));
    tabula.insert("a".into(), Valor::Numerus(1));
    assert_eq!(
        valor(&Valor::Tabula(tabula)),
        r#"{"c": 3, "c": 3, "a": 1, "b": 2, "z": 26}"#
    );
}

#[test]
fn wide_objects_render_recorded_then_sorted_tail() {
    for n in [200, 400] {
        let fields = (0..n)
            .map(|i| (format!("k{i:03}"), Valor::Numerus(i)))
            .collect();
        let order: Vec<_> = (0..n).rev().filter(|i| i % 2 == 0).collect();
        let tabula = Tabula::ordered(fields, order.iter().map(|i| format!("k{i:03}")).collect());
        let expected = order
            .into_iter()
            .chain((0..n).filter(|i| i % 2 != 0))
            .map(|i| format!("\"k{i:03}\": {i}"))
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(valor(&Valor::Tabula(tabula)), format!("{{{expected}}}"));
    }
}
