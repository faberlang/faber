//! Executable C regressions for optional values.

#[test]
fn optional_record_comparison_checks_presence_and_fields() {
    for (name, source) in [
        (
            "optional-record-compare.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-record-compare.fab"
            ),
        ),
        (
            "optional-nested-record.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-nested-record.fab"
            ),
        ),
    ] {
        let expected = source.split_once("+++ text stdout\n").unwrap().1;
        let code = crate::test_support::program(name, source);
        let output =
            crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
        assert!(output.status.success());
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            expected,
            "{name}"
        );
    }
}

#[test]
fn optional_module_constants_are_stored_and_printed() {
    let stdout =
        crate::test_support::run_c("const bool ∪ none FLAG = false\n\nmain {\n    print FLAG\n}");
    assert_eq!(stdout, "false\n");
}

#[test]
fn optional_case_body_locals() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-body-locals.fab"
    );
    let code = crate::test_support::program("optional-body-locals.fab", source);
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn optional_case_converted_compare() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-converted-compare.fab"
    );
    let code = crate::test_support::program("optional-converted-compare.fab", source);
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn optional_case_f32_payload() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-f32-payload.fab"
    );
    let code = crate::test_support::program("optional-f32-payload.fab", source);
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn optional_case_multi_shared_copy() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-multi-shared-copy.fab"
    );
    let code = crate::test_support::program("optional-multi-shared-copy.fab", source);
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn optional_case_nested_direct_shared() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-nested-direct-shared.fab"
    );
    let code = crate::test_support::program("optional-nested-direct-shared.fab", source);
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn optional_case_nested_shared_record() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-nested-shared-record.fab"
    );
    let code = crate::test_support::program("optional-nested-shared-record.fab", source);
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn optional_comparison_evaluates_both_operands_once() {
    let source = "class Pair { let int x }\nfn value(int n) → Pair ∪ none {\n print n\n if n ≡ 0 { return null }\n return Pair { x = n }\n}\nmain {\n print value(0) ≡ value(1)\n print value(2) ≡ value(2)\n print value(0) ≡ value(0)\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "0\n1\nfalse\n2\n2\ntrue\n0\n0\ntrue\n"
    );
}

#[test]
fn optional_module_constants_round_and_preserve_absence() {
    let source = "const f32 ∪ none VALUE = 16777217.0\nconst bool ∪ none FLAG = false\nconst bool ∪ none MISSING = null\nmain {\n print VALUE\n print FLAG\n print MISSING\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "16777216.0\nfalse\nnone\n"
    );
}

#[test]
fn converted_float_extremum_skips_nan_and_empty_filters() {
    let source = "main {\n print reduce via max from 0 … 2 let x ↦ f64 { return 0.0 / x }\n print reduce via min from 0 … 2 let x ↦ f64 if x ≻ 5.0 { return x }\n}";
    assert_eq!(crate::test_support::run_c(source), "0.0\nnone\n");
}

#[test]
fn true_division_uses_analyzed_width_for_mixed_integer_operands() {
    let source = "main {\n let i16 one ← 1\n let int wide ← 16777217\n let f64 result ← one ÷ wide\n print result ≡ (1.0 / 16777217.0)\n let i16 three ← 3\n let f32 narrow ← one ÷ three\n let f64 widened ← narrow ↦ f64\n print widened ≡ 0.3333333432674408\n}";
    assert_eq!(crate::test_support::run_c(source), "true\ntrue\n");
}

#[test]
fn copy_with_changes_preserves_aliases_without_sharing_the_source() {
    let source = "class Inner { mut int value }\nclass Pair { let Inner a\n let Inner b\n let int n }\nmain {\n mut Inner original ← Inner { value = 1 }\n let Pair p ← Pair { a = original, b = original, n = 0 }\n mut Pair q ← Pair { n = 4 } from p\n original.value ← 2\n print q.a.value\n mut Inner first ← q.a\n first.value ← 3\n print q.b.value\n print original.value\n print q.n\n}";
    assert_eq!(crate::test_support::run_c(source), "1\n3\n2\n4\n");
}

#[test]
fn copy_with_changes_does_not_copy_replaced_list_of_classes() {
    let source = "class Inner { mut int value }\nclass Box { let list<Inner> items\n let int n }\nmain {\n let Inner a ← Inner { value = 1 }\n let Inner b ← Inner { value = 2 }\n let Box original ← Box { items = [a], n = 7 }\n let Box changed ← Box { items = [b] } from original\n print changed.n\n print changed.items[0].value\n}";
    assert_eq!(crate::test_support::run_c(source), "7\n2\n");
}

#[test]
fn copy_with_changes_skips_replaced_list_and_preserves_inherited_aliases() {
    let source = "class Inner { mut int value }\nclass Box { let list<Inner> items\n let Inner first\n let Inner ∪ none second }\nmain {\n mut Inner a ← Inner { value = 1 }\n let Inner b ← Inner { value = 2 }\n let Box original ← Box { items = [a], first = a, second = a }\n mut Box changed ← Box { items = [b] } from original\n a.value ← 3\n mut Inner first ← changed.first\n first.value ← 4\n let Inner second ← changed.second coalesce b\n print second.value\n print a.value\n print changed.items[0].value\n}";
    assert_eq!(crate::test_support::run_c(source), "4\n3\n2\n");
}

#[test]
fn copy_with_changes_evaluates_explicit_values_before_the_base_once() {
    let source = "class Box { let int a\n let int b }\nfn value(int n) → int {\n print n\n return n\n}\nfn base() → Box {\n print 9\n return Box { a = 1, b = 2 }\n}\nmain {\n let Box partial ← Box { a = value(3) } from base()\n print partial.b\n let Box complete ← Box { a = value(4), b = value(5) } from base()\n print complete.a\n}";
    assert_eq!(crate::test_support::run_c(source), "3\n9\n2\n4\n5\n9\n4\n");
}

#[test]
fn static_copy_with_changes_preserves_inherited_aliases() {
    let source = "class Inner { mut int value }\nclass Box { let int n\n let Inner first\n let Inner ∪ none second }\nfn changed_value(Box original) static → int {\n mut Box changed ← Box { n = 3 } from original\n mut Inner first ← changed.first\n first.value ← 4\n let Inner second ← changed.second coalesce first\n return second.value\n}\nmain {\n let Inner a ← Inner { value = 1 }\n let Box original ← Box { n = 0, first = a, second = a }\n print changed_value(original)\n print a.value\n print true\n print false\n}";
    let code =
        crate::test_support::program("static-copy.fab", &crate::test_support::inline(source));
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "4\n1\ntrue\nfalse\n"
    );
}

#[test]
fn static_copy_with_changes_copies_bounded_inherited_list() {
    let source = "class Box { let list<int, size 2> values\n let int n }\nfn changed_value(Box original) static → int {\n let Box changed ← Box { n = 8 } from original\n return changed.values[1] + changed.n\n}\nmain {\n let Box original ← Box { values = [2, 3], n = 1 }\n print changed_value(original)\n}";
    assert_eq!(crate::test_support::run_c(source), "11\n");
}

#[test]
fn static_copy_with_changes_rejects_unbounded_inherited_lists() {
    use radix_diagnostics::DiagnosticId;
    use radix_module::locale::{LocalePack, workspace_locale_pack_path};
    use radix_module::semantic::{
        PassConfig, analyze, passes::callable_discipline::settled_static_defs,
    };

    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).unwrap();
    for ty in ["list<int>", "list<int> ∪ none"] {
        let source = format!(
            "class Box {{ let {ty} values\n let int n }}\nfn changed_value(Box original) static → int {{\n let Box changed ← Box {{ n = 8 }} from original\n return changed.n\n}}"
        );
        let parsed = radix_module::parser::parse(radix_lexer::lex_with_locale_pack(&source, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let mut interner = parsed.interner;
        let analyzed = analyze(&parsed.program.unwrap(), &PassConfig::base(), &mut interner);
        // The driver stops at the semantic allocation error. Feed the intact typed HIR
        // and settled static facts into the C pass to exercise its independent refusal.
        assert_eq!(
            analyzed
                .diagnostics
                .iter()
                .filter(|d| d.is_error())
                .map(|d| d.diagnostic_id)
                .collect::<Vec<_>>(),
            [Some(DiagnosticId::StaticAllocationForbidden)]
        );
        let hir = analyzed.hir.unwrap();
        let mut emitter = crate::CCodegen::new(&hir, &interner);
        emitter.set_static_functions(settled_static_defs(&hir, &analyzed.callable_discipline));
        let Err(error) = emitter.generate_package_unit(&hir, &analyzed.types, false) else {
            panic!("C emission shallow-copied {ty}");
        };
        assert_eq!(
            error
                .args
                .iter()
                .find(|arg| arg.name == "construct")
                .map(|arg| arg.value.as_str()),
            Some("unbounded list copy in an arena-elided static function"),
            "{ty}"
        );
    }
}

#[test]
fn converted_f32_extremum_rounds_each_term_before_comparing() {
    let source =
        "main {\n print reduce via max from 16777217 … 16777218 let x ↦ f32 { return x }\n}";
    assert_eq!(crate::test_support::run_c(source), "16777218.0\n");
}

/// An optional-receiver method call (`subject?.method(…)`) is a guarded genus call: an absent
/// receiver yields none and skips the arguments, while a present one runs the method. The row
/// also mixes copied-argument snapshots and optional-`f32` payloads.
#[test]
fn optional_receiver_calls_print_their_declared_stdout_on_c() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-copy-argument-snapshot.fab"
    );
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let code = crate::test_support::program("optional-copy-argument-snapshot.fab", source);
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

/// A `mut`/`ref` scalar parameter read through a `↦` conversion keeps the payload class: the
/// conversion sees the caller's cell contents, not a scalar reference.
#[test]
fn scalar_reference_conversions_print_their_declared_stdout_on_c() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-f32-functions.fab"
    );
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    let code = crate::test_support::program("optional-f32-functions.fab", source);
    let output = crate::test_support::run_c_output_with(&code, &["-Wall", "-Wextra", "-Werror"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), expected);
}

#[test]
fn optional_first_f32_arithmetic_fixture() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/optional-first-f32-arithmetic.fab"
    );
    let code = crate::test_support::program("optional-first-f32-arithmetic.fab", source);
    let expected = source.split_once("+++ text stdout\n").unwrap().1;
    for flags in [&["-O0"][..], &["-O2"][..]] {
        let output = crate::test_support::run_c_output_with(&code, flags);
        assert!(output.status.success());
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            expected,
            "{flags:?}"
        );
    }
}

#[test]
fn f32_comparisons_preserve_unstored_literals_but_round_stored_values() {
    let source = "main {\n let i16 one ← 1\n let i16 three ← 3\n let f32 value ← one ÷ three\n let f32 stored ← 0.33333334\n print value ≻ 0.33333334\n print 0.33333334 ≺ value\n print value ≢ 0.33333334\n print value ≡ stored\n print -0.33333334 ≻ -value\n print value ≼ 0.33333334\n let f64 wide ← 0.33333334\n print wide ≡ 0.33333334\n}";
    assert_eq!(
        crate::test_support::run_c(source),
        "true\ntrue\ntrue\ntrue\ntrue\nfalse\ntrue\n"
    );
}

#[test]
fn optional_call_effects_sequence_sibling_arguments() {
    let source = "class Item { mut int value }\nclass Inspector {\n fn read(int n) → int { return n }\n}\nfn bump(mut Item item) → int {\n item.value ← 8\n return 1\n}\nfn combine(int ∪ none a, int b) → int { return b }\nfn reverse(int a, int ∪ none b) → int { return a }\nmain {\n mut Item item ← Item { value = 3 }\n let Inspector ∪ none present ← Inspector {}\n let Inspector ∪ none missing ← null\n print combine(present?.read(bump(mut item)), item.value)\n item.value ← 3\n print reverse(item.value, present?.read(bump(mut item)))\n item.value ← 3\n print combine(missing?.read(bump(mut item)), item.value)\n print item.value\n}";
    let code =
        crate::test_support::program("optional-effects.fab", &crate::test_support::inline(source));
    // A C compiler may happen to evaluate arguments left to right even without
    // sequencing. Also require explicit temporaries for both operand orders.
    for line in code.lines().filter(|line| {
        line.contains("printf(") && (line.contains("f_combine(") || line.contains("f_reverse("))
    }) {
        assert!(line.contains("faber_opt_i64 faber_t"), "{line}");
        assert!(line.contains("int64_t faber_t"), "{line}");
    }
    assert_eq!(
        code.lines()
            .filter(|line| line.contains("printf(")
                && (line.contains("f_combine(") || line.contains("f_reverse(")))
            .count(),
        3
    );
    for flags in [&["-O0"][..], &["-O2"][..]] {
        let output = crate::test_support::run_c_output_with(&code, flags);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            "8\n3\n3\n3\n",
            "{flags:?}"
        );
    }
}
