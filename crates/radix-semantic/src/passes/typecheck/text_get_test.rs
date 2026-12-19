//! prior work: the text `get` read (la `accipe`) is the optional read: a
//! `littera ∪ nihil`, `none` past the end or at a negative index. It is the
//! same shape as `lista.get`; only `at` (`apud`) is failable. The inner type
//! is `littera` per need 7951 (corpus `text-get/text-get-is-an-optional-character`),
//! which unified text/ascii indexing on `char ∪ none`.

use crate::Type;
use crate::test_support::{analyze_ok_la, entry_local_tys};

#[test]
fn text_get_infers_optional_text() {
    let unit = analyze_ok_la(
        r#"incipit {
    sit textus s ← "hé"
    sit _ found ← s.accipe(0)
    nota found
}"#,
    );
    let tys = entry_local_tys(&unit);
    assert_eq!(tys.len(), 2, "one textus local and one found local");
    assert!(
        matches!(unit.types.get(tys[1]), Type::Option(inner)
            if matches!(unit.types.get(*inner), Type::BoundedString { capacity }
                if matches!(unit.types.get_index(*capacity), crate::IndexExpr::Literal(1)))),
        "text get must return textus[1] ∪ nihil, got {:?}",
        unit.types.get(tys[1])
    );
}
