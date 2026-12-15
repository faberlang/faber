//! The embedded `operator-group/*/lift-compare.fab` cases teach ordering with the
//! glyph operators `≺` / `≻`; the ASCII `<` / `>` infix spellings do not parse.

use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    let pack_path = crate::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(&pack_path).expect("installed en pack should load")
}

#[test]
fn lift_compare_syntax_fields_teach_glyph_ordering() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for kind in ["vector", "matrix", "tensor"] {
        let path = root.join(format!("corpus/reference/operator-group/{kind}/lift-compare.fab"));
        let source = std::fs::read_to_string(&path).expect("read lift-compare case");
        let syntax = source
            .lines()
            .find_map(|line| line.strip_prefix("syntax = "))
            .unwrap_or_else(|| panic!("{kind}: no syntax field"));
        // Vector and matrix teach both directions; the tensor case only lifts `≻` against a tensor.
        assert!(syntax.contains('≻'), "{kind}: syntax lacks glyph ordering: {syntax}");
        if kind != "tensor" {
            assert!(syntax.contains('≺'), "{kind}: syntax lacks glyph ordering: {syntax}");
        }
        for operand in ["v", "m", "tensor"] {
            for stale in [format!("{operand} < "), format!("{operand} > "), format!("> {operand}")] {
                assert!(!syntax.contains(&stale), "{kind}: stale infix spelling {stale:?} in {syntax}");
            }
        }
        let teaching = source
            .lines()
            .find(|line| line.contains("• Comparisons"))
            .unwrap_or_else(|| panic!("{kind}: no comparison teaching comment"));
        assert!(
            teaching.contains("`≺ ≻ ≼ ≽`"),
            "{kind}: teaching comment still spells ASCII ordering: {teaching}"
        );
    }
}

#[test]
fn lift_compare_glyph_ordering_parses_for_shaped_values() {
    let pack = en_pack();
    for source in [
        "fn below(vector<f32, [3]> a, vector<f32, [3]> b) → vector<bool, [3]> {\n    return a ≺ b\n}\n",
        "fn above(vector<f32, [3]> a, f32 s) → vector<bool, [3]> {\n    return s ≻ a\n}\n",
        "fn below(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<bool, [2, 2]> {\n    return a ≺ b\n}\n",
        "fn above(matrix<f32, [2, 2]> a, f32 s) → matrix<bool, [2, 2]> {\n    return s ≻ a\n}\n",
    ] {
        let lex_result = crate::lexer::lex_with_locale_pack(source, &pack);
        let parsed = crate::parser::parse(lex_result);
        assert!(
            parsed.success(),
            "parse must succeed for {source:?}; errors: {:?}",
            parsed.errors
        );
    }
}

#[test]
fn lift_compare_ascii_ordering_is_refused() {
    let pack = en_pack();
    let source = "fn below(vector<f32, [3]> a, vector<f32, [3]> b) → vector<bool, [3]> {\n    return a < b\n}\n";
    let lex_result = crate::lexer::lex_with_locale_pack(source, &pack);
    let parsed = crate::parser::parse(lex_result);
    assert!(!parsed.success(), "ASCII ordering must not parse");
}
