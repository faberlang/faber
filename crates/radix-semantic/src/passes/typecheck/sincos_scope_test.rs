//! Tensor receivers must not acquire an elementwise sincos operation.

use crate::locale::LocalePack;
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

#[test]
fn tensor_sincos_is_rejected() {
    for (locale, prefix, start, void) in [
        ("en", "", "fn", "void"),
        ("en", "", "kernel", "void"),
        ("la", "", "functio", "vacuum"),
        ("la", "@ nucleum\n", "functio", "vacuum"),
    ] {
        for ty in ["f16", "bf16", "f32", "f64"] {
            let binding = if locale == "en" { "let" } else { "sit" };
            let source = format!(
                "{prefix}{start} f(tensor<{ty}, [2]> t) → {void} {{ {binding} _ pair ← t.sincos() }}"
            );
            let mut config = crate::PassConfig::for_target(Target::HirRust);
            config.locale_pack = Some(
                LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
                    .unwrap(),
            );
            let result = crate::test_support::analyze_source_with_config(&source, config);
            let errors: Vec<_> = result
                .diagnostics
                .iter()
                .filter(|error| error.is_error())
                .collect();
            assert_eq!(errors.len(), 1, "{source}: {:?}", result.diagnostics);
            assert_eq!(
                errors[0].diagnostic_id,
                Some(DiagnosticId::UnknownMethod),
                "{source}: {:?}",
                result.diagnostics
            );
        }
    }
}

/// `.sincos()` on every scalar binary float yields two members of the receiver
/// type, on the host and in a kernel.
#[test]
fn scalar_sincos_binds_two_members_of_the_receiver_type() {
    for (locale, prefix, start, ret) in [
        ("en", "", "fn", "float"),
        ("en", "@ kernel\n", "fn", "float"),
        ("la", "", "functio", "fractus"),
        ("la", "@ nucleum\n", "functio", "fractus"),
    ] {
        for ty in ["f16", "bf16", "f32", "f64", ret] {
            let (binding, keyword) = if locale == "en" {
                ("let", "return")
            } else {
                ("sit", "redde")
            };
            let source = format!(
                "{prefix}{start} sc({ty} x) → {ty} {{ {binding} [s, c] ← x.sincos() {keyword} s * c }}"
            );
            let mut config = crate::PassConfig::for_target(Target::HirRust);
            config.locale_pack = Some(
                LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
                    .unwrap(),
            );
            let result = crate::test_support::analyze_source_with_config(&source, config);
            let errors: Vec<_> = result
                .diagnostics
                .iter()
                .filter(|error| error.is_error())
                .collect();
            assert_eq!(errors.len(), 0, "{source}: {:?}", result.diagnostics);
        }
    }
}
