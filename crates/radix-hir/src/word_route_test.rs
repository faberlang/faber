use super::*;
use crate::DefId;

#[test]
fn division_route_follows_word_aliases_and_prefers_left_width() {
    let mut types = TypeTable::new();
    let left = types.intern(Type::ModularWord(NumericWidth::U16));
    let right = types.intern(Type::ModularWord(NumericWidth::U32));
    let alias = types.intern(Type::Alias(DefId(1), left));
    assert_eq!(
        word_route_for_binary(HirBinOp::Div, Some(alias), Some(right), &types),
        Some(WordRouteFact {
            policy: WordDivisionPolicy::Modular,
            width: NumericWidth::U16,
        })
    );
    assert_eq!(
        word_route_for_binary(HirBinOp::Add, Some(alias), Some(right), &types),
        None
    );
}

#[test]
fn remainder_route_uses_a_word_on_the_right() {
    let mut types = TypeTable::new();
    let word = types.intern(Type::ModularWord(NumericWidth::I32));
    assert_eq!(
        word_route_for_binary(HirBinOp::Mod, None, Some(word), &types),
        Some(WordRouteFact {
            policy: WordDivisionPolicy::Modular,
            width: NumericWidth::I32,
        })
    );
}
