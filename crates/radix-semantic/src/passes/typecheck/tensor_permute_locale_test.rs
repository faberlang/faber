//! la spells tensor `.permute<T>()` as `.permuta<T>()` (`permute = "permuta"`
//! in the la pack); that surface must resolve through the real la pipeline,
//! not report UnknownMethod against the English registry name.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support;
use radix_diagnostics::{Diagnostic, DiagnosticArg, DiagnosticId};
use radix_target::Target;

fn analyze_la(source: &str) -> test_support::AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .expect("installed la pack should load"),
    );
    test_support::analyze_source_with_config(source, config)
}

#[test]
fn la_resolves_permuta_surface() {
    let source = "functio permuta_statica(tf32[2, 3, 4] x) \u{2192} tf32[4, 2, 3] {\n    redde x.permuta<tf32[4, 2, 3]>().materialize()\n}\n";
    let result = analyze_la(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn permute_duplicate_extent_supplies_extent_arg() {
    // Two moving pairs of equal static extents cannot be matched uniquely (E1914).
    test_support::assert_rejects_with_id_and_args_la(
        "functio ambigua(tf32[2, 2, 3, 3] x) \u{2192} tf32[3, 3, 2, 2] {\n    redde x.permuta<tf32[3, 3, 2, 2]>().materialize()\n}\n",
        DiagnosticId::TensorPermuteDuplicateExtentAmbiguous,
        &[DiagnosticArg::new("extent", "3")],
    );
}

#[test]
fn permute_duplicate_size_identity_omits_extent_arg() {
    // Duplicate moving size parameters with no static extent: E1914 without `{extent}`,
    // so the optional pack fragment is omitted instead of rendering `unknown`.
    test_support::assert_rejects_with_id_and_args_la(
        "functio ambigua<magnitudo N, magnitudo M>(tf32[N, M, N, M] x) \u{2192} tf32[M, N, M, N] {\n    redde x.permuta<tf32[M, N, M, N]>().materialize()\n}\n",
        DiagnosticId::TensorPermuteDuplicateExtentAmbiguous,
        &[],
    );
    // Renderer contract via LocalePack (not SemanticError.message): pin the chosen
    // optional-{extent} rendering for both arg shapes.
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
        .expect("installed la pack should load");
    let rendered = pack
        .render_diagnostic_text(&Diagnostic::from_id_bridged(
            DiagnosticId::TensorPermuteDuplicateExtentAmbiguous,
        ))
        .expect("template")
        .expect("E1914 row");
    assert_eq!(
        rendered.message,
        "duo axes motae `.permute` tenent et uniqe congruere non possunt"
    );
    let with_extent = pack
        .render_diagnostic_text(
            &Diagnostic::from_id_bridged(DiagnosticId::TensorPermuteDuplicateExtentAmbiguous)
                .with_arg("extent", "3"),
        )
        .expect("template")
        .expect("E1914 row");
    assert!(with_extent.message.contains("eandem extentum `3`"));
}
