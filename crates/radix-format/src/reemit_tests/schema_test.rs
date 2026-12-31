//! Schema declaration canonical Faber re-emission test (census-types S2-U3).

const PERSONA_BREVIS: &str = r"schema PersonaBrevis {
    columna signatus id
    columna textus ∪ nihil nomen : plenum
    columna textus activa : statim
}";

#[test]
fn canonical_reemits_schema_decl() {
    // The HIR-backed emitter must preserve schema decls (no silent drop, no
    // crash) so the schema surface still has a re-emit smoke.
    let pack = radix_module::locale::latin_locale_pack();
    let session = radix_module::driver::Session::new(
        radix_module::driver::Config::default()
            .with_latin_locale()
            .with_resolved_locale_pack(pack.clone())
            .with_dev_locale_root(),
    );
    let result = crate::reemit_faber(&session, &pack, "schema_test.fab", PERSONA_BREVIS);
    assert!(
        result.success(),
        "canonical emit failed: {:?}",
        result.diagnostics
    );
    let code = result.output.expect("canonical output").code;
    assert!(code.contains("schema PersonaBrevis"));
    assert!(code.contains("columna signatus id"));
    assert!(code.contains("nomen : plenum"));
    assert!(code.contains("activa : statim"));
}
