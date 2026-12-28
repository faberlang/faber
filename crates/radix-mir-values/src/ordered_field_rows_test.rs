use super::{
    FieldOrder, StructFieldOrder, Value, display_anonymous_construction, display_construction,
    display_json_object,
};
use handroll::FxHashMap;
use radix_lexer::{Interner, Span};
use radix_types::DefId;

#[test]
fn wide_rendering_preserves_declared_duplicates_and_sorted_tail() {
    let mut interner = Interner::new();
    let mut fields = FxHashMap::default();
    let mut symbols = Vec::new();
    // Intern in reverse name order so symbol order cannot stand in for name order.
    for i in (0..220).rev() {
        let symbol = interner.intern(&format!("field{i:03}"));
        fields.insert(symbol, Value::Int(i));
        symbols.push(symbol);
    }
    let stale = interner.intern("missing");
    let declared = [symbols[0], stale, symbols[2], symbols[0]];
    let order_map = StructFieldOrder::default();
    let order = FieldOrder::new(&order_map, &order_map);
    let span = Span::default();
    let mut expected = vec![219, 217, 219];
    expected.extend((0..220).filter(|i| *i != 219 && *i != 217));
    let json = expected
        .iter()
        .map(|i| format!("\"field{i:03}\": {i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let construction = expected
        .iter()
        .map(|i| format!("field{i:03} = {i}"))
        .collect::<Vec<_>>()
        .join(", ");
    assert_eq!(
        display_json_object(&fields, &declared, None, &interner, order, span).unwrap(),
        format!("{{{json}}}")
    );
    assert_eq!(
        display_anonymous_construction(&fields, &declared, &interner, order, span).unwrap(),
        format!("{{ {construction} }}")
    );
    assert_eq!(
        display_construction(
            DefId(42),
            &fields,
            &declared,
            None,
            false,
            &interner,
            order,
            span
        )
        .unwrap(),
        format!("def42 {{ {construction} }}")
    );
}
