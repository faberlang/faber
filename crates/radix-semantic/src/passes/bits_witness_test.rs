//! English-source checks of raw-bits generic witness admission.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn check(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale"),
    );
    analyze_source_with_config(source, config)
}

#[test]
fn bits_generic_witness_calls() {
    for ty in [
        "b8",
        "b16",
        "b32",
        "b64",
        "b128",
        "b256",
        "b512",
        "bits[1]",
        "bits[65]",
        "bits[65535]",
    ] {
        for call in [format!("keep<{ty}>(x)"), "keep(x)".to_owned()] {
            let source = format!(
                "fn keep<bits B>(B value) → B {{ return value }}\nfn probe({ty} x) → {ty} {{ return {call} }}\n"
            );
            let result = check(&source);
            assert!(result.is_ok(), "{ty}: {call}: {:?}", result.diagnostics);
        }
    }
    for call in ["keep<u32>(x)", "keep(x)"] {
        let source = format!(
            "fn keep<bits B>(B value) → B {{ return value }}\nfn probe(u32 x) → u32 {{ return {call} }}\n"
        );
        let result = check(&source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::BitsParamTypeArgNotBits)),
            "{call}: {:?}",
            result.diagnostics
        );
    }
}
