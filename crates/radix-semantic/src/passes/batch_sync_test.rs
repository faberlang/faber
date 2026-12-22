//! WARN038 fires inside batch blocks and stays silent outside their scope.

use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::{PassConfig, SemanticError, SemanticErrorKind, WarningKind};
use radix_target::Target;

const KERNELS: &str = r"
@ public
kernel fill(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    for from src at [i] thread lane let v {
        out[[i]] ← v
    }
}

@ public
kernel touch(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let v {
        out[[i]] ← v
    }
}
";

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn warning_rows(source: &str) -> Vec<SemanticError> {
    let fixture = analyze_en(source);
    assert!(fixture.success(), "{source}\n{:?}", fixture.diagnostics);
    fixture
        .diagnostics
        .iter()
        .filter(|diag| diag.kind == SemanticErrorKind::Warning(WarningKind::BatchHostSync))
        .cloned()
        .collect()
}

fn arg<'a>(diag: &'a SemanticError, name: &str) -> Option<&'a str> {
    diag.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn assert_fires(source: &str) {
    let warnings = warning_rows(source);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let warning = &warnings[0];
    assert_eq!(
        warning.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::WarnBatchHostSync038)
    );
    assert_eq!(arg(warning, "tensor"), Some("out"));
    assert_eq!(arg(warning, "kernel"), Some("fill"));
}

fn assert_silent(source: &str) {
    let warnings = warning_rows(source);
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn host_read_after_a_launch_warns_inside_do_batch() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {{
    do batch {{
        fill(src, mut out)
        let f32 first ← out[0]
        return first
    }}
    catch err {{
        return 0.0
    }}
}}
"
    );
    assert_fires(&source);
}

#[test]
fn host_read_after_a_launch_warns_inside_legacy_do_all() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {{
    do all {{
        fill(src, mut out)
        let f32 first ← out[0]
        return first
    }}
    catch err {{
        return 0.0
    }}
}}
"
    );
    assert_fires(&source);
}

#[test]
fn host_read_after_the_batch_block_is_silent() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {{
    do batch {{
        fill(src, mut out)
    }}
    catch err {{
        return 0.0
    }}
    let f32 first ← out[0]
    return first
}}
"
    );
    assert_silent(&source);
}

#[test]
fn host_read_of_an_input_only_argument_is_silent() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {{
    do batch {{
        fill(src, mut out)
        let f32 first ← src[0]
        return first
    }}
    catch err {{
        return 0.0
    }}
}}
"
    );
    assert_silent(&source);
}

#[test]
fn passing_the_written_tensor_to_a_second_kernel_is_silent() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {{
    do batch {{
        fill(src, mut out)
        touch(mut out)
    }}
    catch err {{
        print err
    }}
}}
"
    );
    assert_silent(&source);
}

#[test]
fn the_same_sequence_in_plain_do_is_silent() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {{
    do {{
        fill(src, mut out)
        let f32 first ← out[0]
        return first
    }}
    catch err {{
        return 0.0
    }}
}}
"
    );
    assert_silent(&source);
}

#[test]
fn a_device_region_keeps_its_legality_error_without_warn038() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {{
    do device {{
        fill(src, mut out)
        let f32 first ← out[0]
        return first
    }}
    catch err {{
        return 0.0
    }}
}}
"
    );
    let fixture = analyze_en(&source);
    assert!(
        fixture
            .diagnostics
            .iter()
            .filter(|diag| diag.kind == SemanticErrorKind::Warning(WarningKind::BatchHostSync))
            .count()
            == 0,
        "{:?}",
        fixture.diagnostics
    );
    assert!(
        fixture.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::KernelRegionDeviceReadNotBuilt)),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn a_shape_query_after_a_launch_is_silent() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → signed {{
    do batch {{
        fill(src, mut out)
        return out.length()
    }}
    catch err {{
        return 0
    }}
}}
"
    );
    assert_silent(&source);
}

#[test]
fn a_whole_binding_assignment_clears_the_earlier_write() {
    let source = format!(
        r"{KERNELS}
fn host(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → f32 {{
    do batch {{
        fill(src, mut out)
        out ← tf32[4] {{}}
        let f32 first ← out[0]
        return first
    }}
    catch err {{
        return 0.0
    }}
}}
"
    );
    assert_silent(&source);
}
