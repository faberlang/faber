//! Compatibility of deprecated output forms with whole-input reading.

#[test]
fn legacy_output_and_whole_input_typecheck_together() {
    let source = r#"+++ toml
locale = "la"

+++ faber
incipit {
    nota "legacy text"
    mone "legacy warning"
    vide "legacy debug"
    nota "legacy compatibility"
    sit _ input ← lege
    nota input
}
"#;
    let dir = tempfile::tempdir().expect("temporary source directory");
    let path = dir.path().join("legacy.fab");
    std::fs::write(&path, source).expect("write source");
    let session = radix_module::driver::Session::new(
        radix_module::driver::Config::default().with_target(radix_target::Target::MirClif),
    );
    let unit = radix_module::program::analyze_prepared_program_path(&session, &path, source)
        .expect("legacy forms typecheck together");
    assert_eq!(
        unit.diagnostics
            .iter()
            .filter(|d| d.code.as_deref() == Some("W0064"))
            .count(),
        5,
        "each deprecated output must warn: {:?}",
        unit.diagnostics
    );
}
