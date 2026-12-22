//! Performance-family warnings stay silent when the same source forms are host-only.

use crate::locale::LocalePack;
use crate::passes::kernel_requirements::performance_warnings;
use crate::test_support::analyze_source_with_config;
use crate::{PassConfig, SemanticErrorKind, catalog_semantic::PERFORMANCE_WARNINGS};
use radix_target::Target;

#[test]
fn performance_warning_family_is_silent_outside_kernels_and_regions() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let fixture = analyze_source_with_config(
        r"
fn host(tensor<i32, [8]> src, signed index, i32 value) → void {
    let i32 unproven ← src[index]
    let u8 guarded ← value ∧ 511
}
",
        config,
    );
    let authored: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter_map(|diag| match diag.kind {
            SemanticErrorKind::Warning(kind) if PERFORMANCE_WARNINGS.contains(&kind) => Some(kind),
            _ => None,
        })
        .collect();
    assert!(authored.is_empty(), "{authored:?}");
    assert!(
        performance_warnings(
            &fixture.kernel_requirements,
            fixture.hir.as_ref().expect("typed fixture HIR"),
        )
        .is_empty()
    );
}

#[test]
fn batch_host_sync_shape_is_silent_outside_a_batch_block() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let fixture = analyze_source_with_config(
        r"
@ public
kernel fill(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    for from src at [i] thread lane let v {
        out[[i]] ← v
    }
}

fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {
    fill(src, mut out)
    let f32 first ← out[0]
    return first
}
",
        config,
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    let authored: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter_map(|diag| match diag.kind {
            SemanticErrorKind::Warning(kind) if PERFORMANCE_WARNINGS.contains(&kind) => Some(kind),
            _ => None,
        })
        .collect();
    assert!(authored.is_empty(), "{authored:?}");
}
