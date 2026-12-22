//! MIR lowering of the membership operators (`∈` / `∉`, membership-glyph 3a).
//!
//! `∈` over a collection is one `Collection::Contains` call; `∉` is the same
//! call followed by the existing boolean `not`. Range containment over a
//! literal `lo‥hi` / `lo…hi` is two scalar compares joined by `and`; over a
//! stored interval value it is one `interval_contains` call. `∉` negates it.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session};
use crate::mir::dump_analyzed_unit;

fn analyze(source: &str) -> AnalyzedModule {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default()).expect("analysis succeeds")
}

fn dump(source: &str) -> String {
    dump_analyzed_unit(analyze(source).application_view()).expect("MIR lowering succeeds")
}

/// The dump with interned-symbol ids blanked: the `non (…)` spelling interns one
/// more source word than the glyph does, which shifts every later `sym#N`.
fn shape(source: &str) -> String {
    dump(source)
        .lines()
        .map(|line| match line.find("sym#") {
            Some(at) => format!("{}sym#_", &line[..at]),
            None => line.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn program(condition: &str) -> String {
    format!(
        "incipit {{\n    sit lista<signatus> xs ← [1, 2]\n    si {condition} {{\n        nota \"hit\"\n    }}\n}}\n"
    )
}

#[test]
fn member_lowers_to_one_contains_call_with_no_negation() {
    let dump = dump(&program("1 ∈ xs"));
    assert_eq!(
        dump.matches("runtime collection contains(_0, const signed 1)")
            .count(),
        1,
        "{dump}"
    );
    assert!(!dump.contains(" = not "), "{dump}");
}

#[test]
fn not_member_is_contains_followed_by_not() {
    let dump = dump(&program("3 ∉ xs"));
    assert_eq!(
        dump.matches("runtime collection contains(_0, const signed 3)")
            .count(),
        1,
        "{dump}"
    );
    assert_eq!(dump.matches(" = not %").count(), 1, "{dump}");
}

#[test]
fn not_member_dump_equals_the_negated_positive_form() {
    assert_eq!(shape(&program("3 ∉ xs")), shape(&program("¬ (3 ∈ xs)")));
}

#[test]
fn literal_range_lowers_to_scalar_compares_with_no_interval_object() {
    let dump = dump("incipit {\n    sit signatus x ← 5\n    si x ∈ 0‥10 { nota \"hit\" }\n}\n");
    assert!(!dump.contains("interval_contains"), "{dump}");
    assert!(!dump.contains("interval"), "{dump}");
    assert_eq!(dump.matches(" >= ").count(), 1, "{dump}");
    assert_eq!(dump.matches(" < ").count(), 1, "{dump}");
    let inclusive = self::dump("incipit {\n    sit signatus x ← 5\n    si x ∈ 0…10 { nota \"hit\" }\n}\n");
    assert_eq!(inclusive.matches(" <= ").count(), 1, "{inclusive}");
    let outside = self::dump("incipit {\n    sit signatus x ← 5\n    si x ∉ 0‥10 { nota \"hit\" }\n}\n");
    assert_eq!(outside.matches(" = not %").count(), 1, "{outside}");
}

#[test]
fn stored_interval_membership_is_one_interval_contains_call() {
    let dump = dump("incipit {\n    sit intervallum<signatus> r ← 0‥4\n    si 3 ∉ r { nota \"hit\" }\n}\n");
    assert_eq!(dump.matches("interval_contains").count(), 1, "{dump}");
    assert_eq!(dump.matches(" = not %").count(), 1, "{dump}");
}

const KERNEL: &str = r"
@ kernel
@ public
fn k(ti32[8] a, mut tensor<wrapping<i32>, [8]> o) → void {
    for from a at [i] thread lane let c {
        if c ∈ 1‥3 {
            o[i] ← 1
        } else {
            o[i] ← 0
        }
        # K1 ruling e24149ab: explicit wrapping storage permits this accumulator store.
        if c ∉ 2…3 {
            o[i] ← o[i] + 10
        }
    }
}
main {
    mut ti32[8] a ← ti32[8] {}
    a[0] ← 0
    a[1] ← 1
    a[2] ← 2
    a[3] ← 3
    a[4] ← 4
    mut tensor<wrapping<i32>, [8]> b ← tensor<wrapping<i32>, [8]> {}
    k(a, mut b)
    print b[0]
    print b[1]
    print b[2]
    print b[3]
    print b[4]
}
";

#[test]
fn range_membership_lowers_in_device_kernel_form_without_interval_ops() {
    let unit = crate::program::analyze_prepared_program_name(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirTypeScript),
        ),
        "range-kernel-device.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{KERNEL}"),
    )
    .expect("analyzes");
    let lowered = crate::mir::lower_analyzed_unit(unit.application_view(), crate::mir::MirLoweringOptions::default())
        .expect("device kernel form lowers");
    let text = radix_mir::dump::dump_program(lowered.validated.program());
    assert!(!text.contains("interval"), "{text}");
}
