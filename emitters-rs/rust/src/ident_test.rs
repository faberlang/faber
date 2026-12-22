use super::rust_ident;

#[test]
fn positional_name_holes_are_rust_wildcards() {
    assert_eq!(rust_ident("p_?"), "_");
}

#[test]
fn plain_names_pass_through() {
    for name in ["x", "valor", "Cista", "boxed", "types", "r", "_"] {
        assert_eq!(rust_ident(name), name);
    }
}

#[test]
fn every_strict_and_reserved_word_is_escaped() {
    let words = [
        "as", "async", "await", "break", "const", "continue", "dyn", "else", "enum", "extern",
        "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut",
        "pub", "ref", "return", "static", "struct", "trait", "true", "type", "unsafe", "use",
        "where", "while", "abstract", "become", "box", "do", "final", "gen", "macro", "override",
        "priv", "try", "typeof", "unsized", "virtual", "yield",
    ];
    for word in words {
        assert_eq!(rust_ident(word), format!("r#{word}"), "{word}");
    }
}

#[test]
fn keywords_that_cannot_be_raw_take_a_suffix() {
    for word in ["self", "Self", "super", "crate"] {
        assert_eq!(rust_ident(word), format!("{word}_"), "{word}");
    }
}
