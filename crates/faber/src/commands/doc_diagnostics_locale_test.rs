//! Default `faber doc` diagnostics include catalog message and help without locale flags.

use super::{doc_diagnostics_locale_pack, document_input_with_config};

#[test]
fn default_doc_diagnostics_include_message_and_help_without_locale_flags() {
    let root = tempfile::tempdir().expect("doc fixture");
    let path = root.path().join("bodyless.fab");
    std::fs::write(
        &path,
        "+++ toml\nlocale = \"zh-Hans\"\n\n+++ faber\n\nfn parse(string s) → string\n",
    )
    .expect("write source");

    let config = faber_cli::package::product_locale_base();
    assert!(
        config.locale_pack.is_none(),
        "fixture must not select an explicit --locale reader pack"
    );
    let diagnostics = document_input_with_config(&path, &config)
        .expect_err("a bodyless function is a doc diagnostic");
    let pack = doc_diagnostics_locale_pack(&path, config.locale_pack.as_ref(), None)
        .expect("select doc diagnostics pack")
        .expect("default doc diagnostics pack");
    assert_eq!(pack.metadata.id, "en");
    let rendered =
        radix::module::diagnostics::render_expanded_diagnostics_with_pack(&diagnostics, &pack)
            .expect("render");
    assert!(
        rendered.contains("\nmessage:"),
        "default doc prose includes message:\n{rendered}"
    );
    assert!(
        rendered.contains("\nhelp:"),
        "default doc prose includes help:\n{rendered}"
    );
    assert!(
        !rendered.contains("requires a package path"),
        "rendering must not be a locale-flag refusal:\n{rendered}"
    );
}
