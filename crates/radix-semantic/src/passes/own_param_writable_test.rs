//! OWN-A: `own` and `copy` parameters are writable by the callee.
//!
//! The marker says everything: unmarked reads, `ref` reads, `mut` writes the
//! caller's value, `own`/`copy` write the callee's own value. Each of the four
//! mutation forms (method call, field store, whole reassignment, element
//! store) is accepted on an `own` and on a `copy` parameter and still rejected
//! on an unmarked and on a `ref` parameter. Tests assert issue slugs only.

use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use crate::{SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

const CELL: &str = "class Cell {
    mut signed n = 0

    fn inc() → void {
        self.n ← self.n + 1
    }
}
";

/// One function per mutation form, with `marker` spelled on the parameter.
fn form(marker: &str, form: &str) -> String {
    let body = match form {
        "method" => ("list<signed> xs", "xs.append(9)"),
        "class_method" => ("Cell xs", "xs.inc()"),
        "field" => ("Cell xs", "xs.n ← 5"),
        "reassign" => ("list<signed> xs", "xs ← [1, 2]"),
        "element" => ("list<signed> xs", "xs[0] ← 7"),
        other => panic!("unknown form {other}"),
    };
    format!(
        "{CELL}\nfn f({marker} {}) → void {{\n    {}\n}}\nmain {{}}\n",
        body.0, body.1
    )
}

const FORMS: [&str; 5] = ["method", "class_method", "field", "reassign", "element"];

fn errors(source: &str) -> Vec<Option<DiagnosticId>> {
    analyze_en(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect()
}

fn assert_accepts(source: &str) {
    let errs = errors(source);
    assert!(
        errs.is_empty(),
        "expected acceptance, got {errs:?}\n{source}"
    );
}

fn assert_rejects_sem020_or_sem056(source: &str) {
    let result = analyze_en(source);
    assert!(
        result.diagnostics.iter().any(|d| d.is_error()
            && matches!(
                d.kind,
                SemanticErrorKind::ImmutableAssignment | SemanticErrorKind::AssignToImmutableBorrow
            )),
        "expected a mutability rejection, got {:?}\n{source}",
        result.diagnostics
    );
}

#[test]
fn own_parameter_accepts_every_mutation_form() {
    for name in FORMS {
        assert_accepts(&form("own", name));
    }
}

#[test]
fn copy_parameter_accepts_every_mutation_form() {
    for name in FORMS {
        assert_accepts(&form("copy", name));
    }
}

/// The forms that write through the parameter. Whole reassignment is not one:
/// a bare or `ref` parameter is re-pointable, so `xs ← [1, 2]` rebinds the
/// callee's name and writes nothing of the caller's.
const WRITE_THROUGH_FORMS: [&str; 4] = ["method", "class_method", "field", "element"];

#[test]
fn unmarked_parameter_rejects_every_write_through_form() {
    for name in WRITE_THROUGH_FORMS {
        assert_rejects_sem020_or_sem056(&form("", name));
    }
}

#[test]
fn ref_parameter_rejects_every_write_through_form() {
    for name in WRITE_THROUGH_FORMS {
        assert_rejects_sem020_or_sem056(&form("ref", name));
    }
}

#[test]
fn unmarked_and_ref_parameters_accept_repointing() {
    assert_accepts(&form("", "reassign"));
    assert_accepts(&form("ref", "reassign"));
}

#[test]
fn mut_parameter_accepts_every_mutation_form() {
    for name in FORMS {
        assert_accepts(&form("mut", name));
    }
}

fn warns_unused_own(source: &str) -> bool {
    analyze_en(source).diagnostics.iter().any(|d| {
        matches!(
            d.kind,
            SemanticErrorKind::Warning(WarningKind::UnusedMoveParam)
        ) && d.diagnostic_id == Some(DiagnosticId::UnusedOwnParameter)
    })
}

#[test]
fn warn009_counts_mutation_as_use_of_an_own_parameter() {
    for name in FORMS {
        assert!(
            !warns_unused_own(&form("own", name)),
            "mutation form {name} must count as use"
        );
    }
}

#[test]
fn warn009_still_reports_an_untouched_own_parameter() {
    assert!(warns_unused_own(
        "fn f(own list<signed> xs) → void {}\nmain {}"
    ));
}
