use crate::locale::LocalePack;
use crate::test_support::{analyze_source_la, analyze_source_with_config, has_arg};
use crate::{PassConfig, SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze_en_fixture(source: &str) -> crate::test_support::AnalyzedFixture {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("load English locale pack");
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(pack);
    analyze_source_with_config(source, config)
}

fn analyze_en(source: &str) -> Vec<SemanticError> {
    analyze_en_fixture(source).diagnostics.clone()
}

fn assert_no_errors(diagnostics: &[SemanticError]) {
    let errors: Vec<&SemanticError> = diagnostics.iter().filter(|diag| diag.is_error()).collect();
    assert!(errors.is_empty(), "{errors:?}");
}

fn findings(diagnostics: &[SemanticError]) -> Vec<&SemanticError> {
    diagnostics
        .iter()
        .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::UnitStepUnboundedLoop))
        .collect()
}

/// Assert exactly one W0072 per expected `(counter, suggestion)` pair, in order.
fn assert_suggestions(diagnostics: &[SemanticError], expected: &[(&str, &str)]) {
    let found = findings(diagnostics);
    assert_eq!(found.len(), expected.len(), "{diagnostics:?}");
    for (diag, (counter, suggestion)) in found.iter().zip(expected) {
        assert_eq!(
            diag.kind,
            SemanticErrorKind::Warning(WarningKind::UnitStepUnboundedLoop)
        );
        assert!(!diag.is_error());
        assert!(has_arg(diag, "counter", counter), "{:?}", diag.args);
        assert!(has_arg(diag, "suggestion", suggestion), "{:?}", diag.args);
    }
}

fn assert_silent(source: &str) {
    let diagnostics = analyze_en(source);
    assert!(findings(&diagnostics).is_empty(), "{diagnostics:?}");
}

#[test]
fn unit_step_counter_walks_suggest_bounded_ranges() {
    let source = r"
fn keep(signed i, signed end) → signed {
    mut signed total ← 0
    mut signed j ← i
    for ∞ while j ≺ end {
        total ← total + j
        j ↑
    }
    return total
}

fn upto(signed n) → signed {
    mut signed total ← 0
    mut signed k ← 1
    for ∞ while k ≼ n {
        total ← total + k
        k ← k + 1
    }
    return total
}

fn from_zero(signed n) → signed {
    mut signed total ← 0
    mut signed m ← 0
    for ∞ while m ≺ n {
        total ← total + m
        m ↑
    }
    return total
}

fn from_zero_inclusive(signed n) → signed {
    mut signed total ← 0
    mut signed p ← 0
    for ∞ until p ≻ n {
        total ← total + p
        p ↑
    }
    return total
}

fn mirrored(signed lo, signed n) → signed {
    mut signed total ← 0
    mut signed q ← lo + 1
    for ∞ while n - 1 ≻ q {
        total ← total + q
        q ↑
    }
    return total
}
";
    assert_suggestions(
        &analyze_en(source),
        &[
            ("j", "for range i ‥ end let j"),
            ("k", "for range 1 … n let k"),
            ("m", "for exclusive n let m"),
            ("p", "for inclusive n let p"),
            ("q", "for range lo + 1 ‥ n - 1 let q"),
        ],
    );
}

#[test]
fn latin_reader_gets_latin_loop_head() {
    let source = r"
functio summa(signatus n) → signatus {
    varia signatus totum ← 0
    varia signatus i ← 2
    itera ∞ dum i ≺ n {
        totum ← totum + i
        i ↑
    }
    redde totum
}
";
    assert_suggestions(
        &analyze_source_la(source).diagnostics,
        &[("i", "itera ab 2 ‥ n sit i")],
    );
}

#[test]
fn variable_stride_walk_is_silent() {
    assert_silent(
        r"
fn widths(signed n) → signed {
    mut signed i ← 0
    mut signed count ← 0
    for ∞ while i ≺ n {
        let signed step ← 1 + i % 3
        count ↑
        i ← i + step
    }
    return count
}
",
    );
}

#[test]
fn counter_written_elsewhere_in_body_is_silent() {
    assert_silent(
        r"
fn skip(signed n) → signed {
    mut signed i ← 0
    mut signed count ← 0
    for ∞ while i ≺ n {
        if i ≡ 3 {
            i ← i + 2
        }
        count ↑
        i ↑
    }
    return count
}
",
    );
}

#[test]
fn continue_that_skips_the_step_is_silent() {
    assert_silent(
        r"
fn odd(signed n) → signed {
    mut signed i ← 0
    mut signed count ← 0
    for ∞ while i ≺ n {
        if i ≡ 3 {
            continue
        }
        count ↑
        i ↑
    }
    return count
}
",
    );
}

#[test]
fn end_written_in_body_is_silent() {
    assert_silent(
        r"
fn shrink(signed n) → signed {
    mut signed end ← n
    mut signed i ← 0
    for ∞ while i ≺ end {
        end ← end - 1
        i ↑
    }
    return i
}
",
    );
}

#[test]
fn non_unit_and_decrement_steps_are_silent() {
    assert_silent(
        r"
fn evens(signed n) → signed {
    mut signed i ← 0
    mut signed count ← 0
    for ∞ while i ≺ n {
        count ↑
        i ← i + 2
    }
    return count
}

fn down(signed n) → signed {
    mut signed i ← n
    mut signed count ← 0
    for ∞ while i ≻ 0 {
        count ↑
        i ↓
    }
    return count
}
",
    );
}

#[test]
fn compound_guard_and_unknown_start_are_silent() {
    assert_silent(
        r"
fn first_zero(list<signed> xs) → signed {
    mut signed i ← 0
    for ∞ while i ≺ 10 and xs[i] ≢ 0 {
        i ↑
    }
    return i
}

fn from_len(list<signed> xs, signed n) → signed {
    mut signed total ← 0
    mut signed i ← xs.length()
    for ∞ while i ≺ n {
        total ← total + i
        i ↑
    }
    return total
}
",
    );
}

#[test]
fn start_name_rewritten_before_loop_is_silent() {
    assert_silent(
        r"
fn shifted(signed n) → signed {
    mut signed lo ← 1
    mut signed i ← lo
    lo ← 5
    mut signed total ← lo
    for ∞ while i ≺ n {
        total ← total + i
        i ↑
    }
    return total
}
",
    );
}

#[test]
fn counter_from_outer_scope_or_float_counter_is_silent() {
    assert_silent(
        r"
fn outer(signed n) → signed {
    mut signed i ← 0
    mut signed total ← 0
    if n ≻ 0 {
        for ∞ while i ≺ n {
            total ← total + i
            i ↑
        }
    }
    return total
}

fn floats(f64 n) → f64 {
    mut f64 x ← 0.0
    mut f64 total ← 0.0
    for ∞ while x ≺ n {
        total ← total + x
        x ← x + 1.0
    }
    return total
}
",
    );
}

#[test]
fn unbounded_loop_with_coordinates_is_silent() {
    let source = r"
fn with_coord(signed n) → signed {
    mut signed total ← 0
    mut signed j ← 0
    for ∞ while j ≺ n {
        total ← total + j
        j ↑
    }
    return total
}
";
    let mut fixture = analyze_en_fixture(source);
    assert_no_errors(&fixture.result.diagnostics);
    let mut hir = fixture.result.hir.clone().expect("HIR present");
    let before = super::unit_step_loop::check(
        &hir,
        &fixture.result.resolver,
        &fixture.result.types,
        &fixture.interner,
        None,
    );
    assert_eq!(findings(&before).len(), 1, "{before:?}");

    let coord_sym = fixture.interner.intern("i");
    let coord_def = radix_hir::DefId(99_999);
    let mut attached = false;
    for item in &mut hir.items {
        if let radix_hir::HirItemKind::Function(func) = &mut item.kind
            && let Some(body) = &mut func.body
        {
            for stmt in &mut body.statements {
                if let radix_hir::HirStatementKind::Expr(expr) = &mut stmt.kind
                    && let radix_hir::HirExpressionKind::For { coordinates, .. } = &mut expr.kind
                {
                    coordinates.push((coord_def, coord_sym));
                    attached = true;
                }
            }
        }
    }
    assert!(attached, "expected lowered For loop");
    let after = super::unit_step_loop::check(
        &hir,
        &fixture.result.resolver,
        &fixture.result.types,
        &fixture.interner,
        None,
    );
    assert!(findings(&after).is_empty(), "{after:?}");
}

#[test]
fn narrow_and_ranged_integer_counters_are_silent() {
    let source = r"
fn narrow_u8() → signed {
    mut u8 j ← 0
    mut signed total ← 0
    for ∞ while j ≼ 255 {
        total ← total + j
        j ↑
    }
    return total
}

fn narrow_i32(i32 n) → signed {
    mut i32 j ← 0
    mut signed total ← 0
    for ∞ while j ≺ n {
        total ← total + j
        j ↑
    }
    return total
}

fn narrow_i8(i8 n) → signed {
    mut i8 j ← 0
    mut signed total ← 0
    for ∞ while j ≺ n {
        total ← total + j
        j ↑
    }
    return total
}

fn narrow_u16(u16 n) → signed {
    mut u16 j ← 0
    mut signed total ← 0
    for ∞ while j ≺ n {
        total ← total + j
        j ↑
    }
    return total
}

fn ranged_counter() → signed {
    mut trapping<i64, 0 … 10> j ← 0
    mut signed total ← 0
    for ∞ while j ≺ 10 {
        total ← total + j
        j ↑
    }
    return total
}
";
    let diagnostics = analyze_en(source);
    assert_no_errors(&diagnostics);
    assert!(findings(&diagnostics).is_empty(), "{diagnostics:?}");
}

#[test]
fn plain_int_i64_and_alias_counters_still_warn() {
    let source = r"
type Count = signed

fn sized_i64(signed n) → signed {
    mut i64 j ← 0
    mut signed total ← 0
    for ∞ while j ≺ n {
        total ← total + j
        j ↑
    }
    return total
}

fn aliased(signed n) → signed {
    mut Count k ← 0
    mut signed total ← 0
    for ∞ while k ≺ n {
        total ← total + k
        k ↑
    }
    return total
}
";
    let diagnostics = analyze_en(source);
    assert_no_errors(&diagnostics);
    assert_suggestions(
        &diagnostics,
        &[
            ("j", "for exclusive n let j"),
            ("k", "for exclusive n let k"),
        ],
    );
}

#[test]
fn unannotated_mut_method_args_are_silent_and_readonly_method_warns() {
    let source = r"
class Bumper {
    fn bump(mut signed x) → void {
        x ↑
    }

    fn read(signed x) → signed {
        return x
    }
}

interface IBumper {
    fn bump(mut signed x) → void
}

fn method_writes_counter(Bumper b, signed n) → signed {
    mut signed j ← 0
    for ∞ while j ≺ n {
        b.bump(j)
        j ↑
    }
    return j
}

fn method_writes_end(Bumper b, signed n) → signed {
    mut signed end ← n
    mut signed j ← 0
    for ∞ while j ≺ end {
        b.bump(end)
        j ↑
    }
    return j
}

fn interface_writes_counter(IBumper b, signed n) → signed {
    mut signed j ← 0
    for ∞ while j ≺ n {
        b.bump(j)
        j ↑
    }
    return j
}

fn generic_bound_method_is_conservative<T implements IBumper>(T b, signed n) → signed {
    mut signed j ← 0
    for ∞ while j ≺ n {
        b.bump(j)
        j ↑
    }
    return j
}

fn readonly_method_still_warns(Bumper b, signed n) → signed {
    mut signed total ← 0
    mut signed m ← 0
    for ∞ while m ≺ n {
        total ← total + b.read(m)
        m ↑
    }
    return total
}
";
    let diagnostics = analyze_en(source);
    let errors: Vec<&SemanticError> = diagnostics.iter().filter(|diag| diag.is_error()).collect();
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert!(
        errors
            .iter()
            .all(|diag| diag.diagnostic_id == Some(DiagnosticId::CallMarkerMissing)),
        "{errors:?}"
    );
    assert_suggestions(&diagnostics, &[("m", "for exclusive n let m")]);
}

#[test]
fn intrinsic_method_in_loop_body_still_warns() {
    let source = r"
fn collect(signed n) → signed {
    mut list<signed> xs ← []
    mut signed j ← 0
    for ∞ while j ≺ n {
        xs.append(j)
        j ↑
    }
    return xs.length()
}
";
    let diagnostics = analyze_en(source);
    assert_no_errors(&diagnostics);
    assert_suggestions(&diagnostics, &[("j", "for exclusive n let j")]);
}
