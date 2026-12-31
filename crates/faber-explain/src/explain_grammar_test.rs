use crate::explain_grammar::{
    GrammarCatalog, format_aligned_rules, project_rhs, render_grammar_json, render_grammar_plain,
};
use faber_package::package::load_embedded_locale_pack;

#[test]
fn embedded_catalog_loads_and_projects_quoted_keywords_for_en_and_la() {
    let identity = GrammarCatalog::embedded().expect("identity grammar catalog");
    let capta = identity.get("capta_expr").expect("capta_expr");
    assert_eq!(capta.rhs, "'capta' block_stmt");

    let en_pack = load_embedded_locale_pack("en").expect("en pack");
    let en = GrammarCatalog::for_pack(&en_pack).expect("en grammar catalog");
    let en_capta = en.get("capta_expr").expect("en capta_expr");
    assert_eq!(en_capta.rhs, "'trap' block_stmt");

    let en_range_bound = en.get("range_bound").expect("en range_bound");
    assert!(en_range_bound.rhs.contains("'size'? IDENTIFIER"));
    assert!(en_range_bound.rhs.contains("'∞'"));

    let la_pack = load_embedded_locale_pack("la").expect("la pack");
    let la = GrammarCatalog::for_pack(&la_pack).expect("la grammar catalog");
    let la_capta = la.get("capta_expr").expect("la capta_expr");
    assert_eq!(la_capta.rhs, "'capta' block_stmt");
}

#[test]
fn project_rhs_preserves_production_names_and_glyphs() {
    let en_pack = load_embedded_locale_pack("en").expect("en pack");
    let projected = project_rhs("'itera' itera_clause 'si' expression '‥' '…'", &en_pack);
    assert_eq!(projected, "'for' itera_clause 'if' expression '‥' '…'");
}

#[test]
fn resolve_ids_validates_membership_and_aligns_rules() {
    let en_pack = load_embedded_locale_pack("en").expect("en pack");
    let en = GrammarCatalog::for_pack(&en_pack).expect("en grammar catalog");
    let rules = en
        .resolve_ids(
            "ranged-saturating.fab",
            &[
                "range_argument".to_owned(),
                "range_glyph".to_owned(),
                "range_bound".to_owned(),
            ],
        )
        .expect("resolve range rules");
    let formatted = format_aligned_rules(&rules);
    assert!(formatted.contains("range_argument ::= range_bound range_glyph range_bound"));
    assert!(formatted.contains("range_glyph    ::= '‥' | '…'"));
    assert!(formatted.contains("range_bound    ::="));

    assert!(
        en.resolve_ids("bad.fab", &["no_such_production".to_owned()])
            .is_err()
    );
}

#[test]
fn render_grammar_plain_and_json_include_rule_and_references() {
    let en_pack = load_embedded_locale_pack("en").expect("en pack");
    let en = GrammarCatalog::for_pack(&en_pack).expect("en grammar catalog");
    let prod = en.get("range_argument").expect("range_argument");

    let plain = render_grammar_plain(&en, prod);
    assert!(plain.contains("RANGE_ARGUMENT(7)"));
    assert!(plain.contains("range_argument ::= range_bound range_glyph range_bound"));
    assert!(plain.contains("REFERENCES\n    range_bound, range_glyph"));

    let json = render_grammar_json(&en, prod).expect("json");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(parsed["id"], "range_argument");
    assert_eq!(parsed["locale"], "en");
    assert_eq!(
        parsed["references"],
        serde_json::json!(["range_bound", "range_glyph"])
    );
}
