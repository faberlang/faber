use super::*;

#[test]
fn accumulates_independent_fac_modifiers_and_rejects_duplicates() {
    let mut modifiers = FacModifiers::default();
    for word in [
        TokenKind::Generis,
        TokenKind::Machina,
        TokenKind::Purus,
        TokenKind::Immutata,
    ] {
        assert!(modifiers.add(word));
    }
    assert_eq!(modifiers.runtime, DoModifier::Device);
    assert_eq!(
        modifiers.discipline,
        DoDiscipline {
            pure: true,
            readonly: true,
            r#static: true
        }
    );
    for word in [
        TokenKind::Generis,
        TokenKind::Purus,
        TokenKind::Immutata,
        TokenKind::Machina,
        TokenKind::Omnia,
    ] {
        assert!(!modifiers.add(word));
    }
    assert_eq!(modifiers.runtime, DoModifier::Device);
}
