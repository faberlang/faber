//! GPD-4: named type applications use the declaration's ordered defaults.

use crate::test_support;

#[test]
fn zero_argument_named_types_apply_trailing_defaults() {
    test_support::assert_accepts_la(
        r#"typus Alias<T = textus> = T

genus Box<T = textus> {
    varia T value
}

discretio Maybe<T = textus> {
    Some { T value }
}

implendum Contract<T = textus> {
    functio read(T value) → textus
}

functio use_alias(Alias value) → textus {
    redde value
}

functio make_box() → Box {
    redde Box { value = "salve" }
}

functio make_maybe() → Maybe {
    redde finge Some { value = "salve" } ∷ Maybe
}

functio use_contract(Contract value) → numerus {
    redde 1
}"#,
    );
}
