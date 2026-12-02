//! WARN039 candidates are only explicit, guarded integer narrowing stores in device-intent bodies.

use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::{PassConfig, SemanticError, SemanticErrorKind, WarningKind};
use radix_target::Target;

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
        .filter(|diag| {
            diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::NarrowingAnnotationGuard)
        })
        .cloned()
        .collect()
}

fn assert_fires(source: &str, count: usize) {
    let warnings = warning_rows(source);
    assert_eq!(warnings.len(), count, "{warnings:?}");
    for warning in &warnings {
        assert_eq!(
            warning.kind,
            SemanticErrorKind::Warning(WarningKind::NarrowingAnnotationGuard)
        );
        assert!(!warning.is_error());
        assert_eq!(arg(warning, "width"), Some("u8"));
        assert_eq!(arg(warning, "natural"), Some("i32"));
    }
}

fn arg<'a>(diag: &'a SemanticError, name: &str) -> Option<&'a str> {
    diag.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

#[test]
fn kernel_narrowing_annotation_warns_once_with_structured_widths() {
    let source = r"
@ kernel
fn narrow(i32 x) → void {
    let u8 guarded ← x ∧ 511
}
";
    assert_fires(source, 1);
}

#[test]
fn annotated_path_assignment_records_the_root_trapping_conversion() {
    let source = r"
@ kernel
fn narrow(i32 x) → void {
    mut u8 guarded ← 0
    guarded ← x ∧ 511
}
";
    assert_fires(source, 1);
}

#[test]
fn narrowing_annotation_warning_is_emitted_for_a_device_region() {
    let source = r"
fn host(i32 value) → void {
    do device {
        let u8 guarded ← value
    }
    catch err {
        print err
    }
}
";
    assert_fires(source, 1);
}

#[test]
fn narrowing_annotation_warning_is_silent_for_non_guarded_or_non_device_shapes() {
    let cases = [
        r"
@ kernel
fn narrow(i32 x) → void {
    let u8 guarded ← x ∧ 255
}
",
        r"
@ kernel
fn narrow(i32 x) → void {
    let _ inferred ← x ∧ 511
}
",
        r"
@ kernel
fn add(tensor<i32, [8]> a, tensor<i32, [8]> b, mut tensor<i32, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[i] ← a[i] + b[i]
    }
}
",
        r"
@ kernel
fn add(tensor<i32, [8]> a) → void {
    for from a at [i] thread lane let x {
        let i32 value ← a[i] + a[i]
    }
}
",
        r"
@ kernel
fn counter() → void {
    mut u8 count ← 0
    for exclusive 10 let i {
        count ↑
    }
}
",
        r"
@ kernel
fn wrap() → void {
    let wrapping<u8> reduced ← 1
}
",
        r"
fn host(i32 x) → void {
    let u8 guarded ← x ∧ 511
}
",
        r"
fn helper(i32 x) → void {
    let u8 guarded ← x ∧ 511
}

fn host(i32 x) → void {
    do eligible {
        helper(x)
    }
}
",
    ];
    for source in cases {
        assert_fires(source, 0);
    }
}
