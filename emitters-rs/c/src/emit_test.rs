#![cfg(feature = "private-tests")]
//! Pinned-output tests for the scalar-and-print subset.

use crate::test_support::{emitted, program, run_c, run_c_code, run_c_output_with};

const C_EDGES: &str = include_str!("../tests/fixtures/run/c_edges.c");

#[test]
fn c_edges_program_is_pinned() {
    let source = include_str!("../tests/fixtures/run/c_edges.fab");
    let source = crate::test_support::program("c_edges.fab", source);
    assert_eq!(source, C_EDGES);
}

#[test]
fn a_program_that_prints_nothing_includes_nothing() {
    let code = emitted("main {\n}");
    assert_eq!(code, "int main(void) {\n    return 0;\n}\n");
    assert!(
        !code.contains("size_t"),
        "header-free unit must not emit size_t: {code}"
    );
}

/// `cc` rejects `size_t` unless `<stddef.h>` or `faber.h` comes first. The
/// empty program is the unit that previously emitted `size_t` with neither.
#[test]
fn header_free_program_compiles_without_stddef() {
    let code = emitted("main {\n}");
    let directory = std::env::temp_dir().join(format!("radix-hir-c-stddef-{}", std::process::id()));
    std::fs::create_dir_all(&directory).expect("create compile directory");
    let source = directory.join("main.c");
    let artifact = directory.join("main");
    std::fs::write(&source, &code).expect("write source");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = std::process::Command::new(compiler)
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic"])
        .arg(&source)
        .arg("-o")
        .arg(&artifact)
        .output()
        .expect("run cc");
    let stderr = String::from_utf8_lossy(&build.stderr);
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        build.status.success(),
        "empty program failed to compile:\n{stderr}\n{code}"
    );
}

#[test]
fn a_text_program_includes_only_the_runtime() {
    let code = emitted("main {\n    print \"a\"\n}");
    assert!(
        code.contains("#include \"faber.h\"\n\nint main(void) {"),
        "{code}"
    );
    assert_eq!(code.matches("#include").count(), 1, "{code}");
}

#[test]
fn percent_in_text_is_an_argument_not_a_format() {
    let code = emitted("main {\n    print \"100%s\"\n}");
    assert!(code.contains("printf(\"%s\\n\", \"100%s\");"), "{code}");
}

#[test]
fn non_ascii_text_is_octal_bytes_so_hex_digits_after_it_survive() {
    // é is C3 A9; a `\x` escape would swallow the following `ab`.
    let code = emitted("main {\n    print \"h\u{e9}ab\"\n}");
    assert!(code.contains("\"h\\303\\251ab\""), "{code}");
}

#[test]
fn question_marks_cannot_form_trigraphs() {
    let code = emitted("main {\n    print \"what??!\"\n}");
    assert!(code.contains("\"what\\?\\?!\""), "{code}");
}

/// Names that are ordinary in Faber but reserved in C (keywords, header
/// objects and macros) take the shared `l_` prefix like every other local, so
/// the C keeps the source spelling after the prefix.
#[test]
fn c_words_do_not_collide_with_faber_names() {
    let code = emitted(
        "main {\n    let int char ← 1\n    let int goto ← 2\n    let int stdout ← 3\n    let int INT64_MAX ← 4\n    print char, goto, stdout, INT64_MAX\n}",
    );
    for decl in [
        "const int64_t l_char = INT64_C(1);",
        "const int64_t l_goto = INT64_C(2);",
        "const int64_t l_stdout = INT64_C(3);",
        "const int64_t l_INT64_MAX = INT64_C(4);",
    ] {
        assert!(code.contains(decl), "{decl} in {code}");
    }
    assert!(
        code.contains(", l_char, l_goto, l_stdout, l_INT64_MAX);"),
        "{code}"
    );
}

#[test]
fn no_allocation_or_free_is_emitted() {
    let code = emitted("main {\n    print \"a\"\n}");
    for banned in ["malloc(", "calloc(", "realloc(", "free("] {
        assert!(!code.contains(banned), "{code}");
    }
}

#[test]
/// The runtime lives in `runtime/c/faber.h`: a program that uses it
/// includes it once and defines none of it.
fn the_runtime_is_included_not_inlined() {
    let code = emitted("main {\n    mut int n ← 1\n    n ← n + 1\n    print n\n}");
    assert_eq!(code.matches("#include").count(), 1, "{code}");
    assert!(code.contains("#include \"faber.h\"\n"), "{code}");
    assert!(
        code.contains("faber_store_i64(faber_add(l_n, INT64_C(1))"),
        "{code}"
    );
    for absent in [
        "static faber_i128",
        "static int64_t faber_",
        "typedef struct faber_",
    ] {
        assert!(!code.contains(absent), "{absent} present in {code}");
    }
}

#[test]
fn effectful_and_modular_remainder_stay_exact() {
    let effectful = emitted(
        "fn divisor() → int {\n    print \"divisor\"\n    return 2\n}\nmain {\n    mut int n ← 7\n    let int r ← n % divisor()\n    print r\n}",
    );
    assert!(!effectful.contains("faber_fmod_o"), "{effectful}");
    assert!(
        effectful.contains(
            "int64_t faber_t0 = l_n; int64_t faber_t1 = f_divisor(); faber_rem(faber_t0, faber_t1);"
        ),
        "{effectful}"
    );

    let modular = emitted(
        "main {\n    mut wrapping<u8> n ← 255\n    mut wrapping<u8> d ← 2\n    let wrapping<u8> r ← n % d\n    print r\n}",
    );
    assert!(!modular.contains("faber_fmod_o"), "{modular}");
    assert!(modular.contains("faber_rem_wide"), "{modular}");
}

/// C leaves argument and operand order unspecified; Faber is left to right,
/// so operands that share an evaluation with a call are bound in order.
#[test]
fn calls_are_sequenced_left_to_right() {
    let code = emitted(
        "fn f(int x) → int {\n    print x\n    return x\n}\nmain {\n    print f(1) + f(2)\n}",
    );
    assert!(
        code.contains("int64_t faber_t0 = f_f(INT64_C(1)); int64_t faber_t1 = f_f(INT64_C(2)); faber_add(faber_t0, faber_t1);"),
        "{code}"
    );
}

/// The fallback re-evaluates the expression, so an expression with a call
/// never takes the fast path: the call would run twice.
#[test]
fn an_expression_with_a_call_has_no_fast_path() {
    let code = emitted(
        "fn f() → int {\n    print \"f\"\n    return 1\n}\nmain {\n    mut int n ← 1\n    n ← n + f()\n    print n\n}",
    );
    assert!(!code.contains("faber_add_o"), "{code}");
    assert!(
        code.contains(
            "int64_t faber_t0 = l_n; int64_t faber_t1 = f_f(); faber_add(faber_t0, faber_t1);"
        ),
        "{code}"
    );
}

/// A hole may show an argument twice or not at all, so an argument that is
/// not a plain name is evaluated once, in order, before the join.
#[test]
fn template_arguments_are_evaluated_once_in_order() {
    let code = emitted(
        "fn f(int x) → int {\n    print x\n    return x\n}\nmain {\n    print \"§0 §0 §1\"(f(1), f(2))\n}",
    );
    assert!(
        code.contains(
            "int64_t faber_t0 = f_f(INT64_C(1)); int64_t faber_t1 = f_f(INT64_C(2)); faber_join("
        ),
        "{code}"
    );
}

#[test]
fn template_pieces_split_on_holes_before_decoding() {
    use crate::text::{Piece, template_pieces};
    assert_eq!(
        template_pieces("a=§, b=§, a again §0"),
        vec![
            Piece::Text("a=".to_owned()),
            Piece::Hole(0),
            Piece::Text(", b=".to_owned()),
            Piece::Hole(1),
            Piece::Text(", a again ".to_owned()),
            Piece::Hole(0),
        ]
    );
    // `\u{a7}` decodes to `§` but stays text: the split runs on the raw source.
    assert_eq!(
        template_pieces("x\\u{a7}y§"),
        vec![Piece::Text("x\u{a7}y".to_owned()), Piece::Hole(0)]
    );
}

#[test]
fn a_prefixed_local_does_not_count_as_a_parameter_use() {
    let code = emitted("fn keep(int value) {\n    let int p_value ← 1\n}\nmain {\n    keep(2)\n}");
    assert!(code.contains("    (void)p_value;\n"), "{code}");
}

#[test]
fn identifier_checks_match_c_tokens_not_substrings_or_literals() {
    assert!(crate::mentions_arena("f(faber_a, 1)"));
    assert!(crate::mentions_arena("g(faber_a)"));
    assert!(!crate::mentions_arena("faber_add(x, y) faber_alloc"));
    assert!(!crate::mentions_arena("l_faber_a"));
    assert!(!crate::mentions_arena(r#"printf("faber_a")"#));
    assert!(!crate::mentions_name(
        r#"printf("p_value"); /* p_value */ // p_value"#,
        "p_value"
    ));
    assert!(crate::mentions_name("(p_value)", "p_value"));
}

/// A Faber field may be a C keyword, so members take `m_`; a genus is a
/// forward-declared struct handled by pointer.
#[test]
fn class_members_are_prefixed_and_forward_declared() {
    let code = emitted(
        "class Pouch {\n    mut int default = 1\n    mut int static = 2\n}\nmain {\n    let Pouch p ← { default = 5 }\n    print p.default, p.static\n}",
    );
    for line in [
        "typedef struct g_Pouch g_Pouch;\n",
        "    int64_t m_default;\n    int64_t m_static;\n",
        "    g_Pouch *const l_p = (__extension__ ({ g_Pouch *faber_t0 = faber_alloc(faber_a, sizeof *faber_t0); faber_t0->m_default = INT64_C(5); faber_t0->m_static = INT64_C(2); faber_t0; }));\n",
        "(l_p)->m_default, (l_p)->m_static",
    ] {
        assert!(code.contains(line), "{line:?} missing in {code}");
    }
}

/// A text read yields the `char` carrier's code point, so display must not cast
/// the result as if it were text; `.get` uses the scalar optional, not a text slot.
#[test]
fn text_character_reads_use_the_character_carrier() {
    let code = emitted(
        "main {\n    let string s ← \"héj\"\n    print s[1]\n    print s.get(1)\n    print s.at(9) ⊥ '?'\n}",
    );
    assert!(code.contains("faber_text_char("), "{code}");
    assert!(!code.contains("faber_text_at("), "{code}");
    assert!(code.contains("faber_opt_i64"), "{code}");
}

/// Bracket, `get`, and `at` on text and bare ascii keep the runner's output:
/// a character for a present read, the none token for an absent `get`, and the
/// default for an out-of-range `at`.
#[test]
fn text_and_ascii_character_reads_print_characters() {
    let out = run_c(
        "main {\n    let string s ← \"héj\"\n    print s[1]\n    print s.get(1)\n    print s.get(9)\n    print s.at(1) ⊥ '?'\n    print s.at(9) ⊥ '?'\n    let char c ← s.get(1) coalesce '?'\n    print c\n    let ascii a ← 'hey'\n    print a[1]\n    print a.at(9) ⊥ '?'\n    print a.get(1) coalesce '?'\n}",
    );
    assert_eq!(out, "é\né\nnone\né\n?\né\ne\n?\ne\n");
}

/// The reference cases that regressed on the C target: bracket, `get`, and `at`
/// reads on text in all three forms keep the stdout their own headers pin.
#[test]
fn text_index_reference_cases_keep_their_stdout_on_c() {
    for (name, source, stdout) in [
        (
            "reads-three-ways.fab",
            include_str!("../../../corpus/reference/existing-home/lista/reads-three-ways.fab"),
            "20\né\n20\nnone\né\nnone\n20\n0\né\n?\nlist at reported\ntext at reported\n",
        ),
        (
            "reads-three-ways-la.fab",
            include_str!("../../../corpus/reference/existing-home/lista/reads-three-ways-la.fab"),
            "20\né\n20\nnihil\né\nnihil\n20\n0\né\n?\nlist at reported\ntext at reported\n",
        ),
        (
            "index-unicode.fab",
            include_str!("../../../corpus/reference/type/textus/index-unicode.fab"),
            "G\nü\nß\ne\n",
        ),
        (
            "text-get-is-an-optional-character",
            include_str!(
                "../../../corpus/behavior/text-get/text-get-is-an-optional-character/main.fab"
            ),
            "é\nnihil\nnihil\né\n?\n",
        ),
        (
            "u64-index-in-bounds",
            include_str!("../../../corpus/behavior/text-get/u64-index-in-bounds/main.fab"),
            "b\nc\n?\n",
        ),
    ] {
        let code = program(name, source);
        assert_eq!(run_c_code(&code), stdout, "{name}");
    }
}

/// The edge-c regression compiled the three named cases under `-Werror`: a text
/// character read routed through the removed `faber_text_at` accessor, so display
/// cast a `const char *` to `uint32_t` and a default assigned a code point to a
/// pointer slot. They must now build with warnings fatal and still print the
/// stdout their headers pin.
#[test]
fn text_index_reference_cases_build_under_strict_c() {
    for (name, source, stdout) in [
        (
            "reads-three-ways.fab",
            include_str!("../../../corpus/reference/existing-home/lista/reads-three-ways.fab"),
            "20\né\n20\nnone\né\nnone\n20\n0\né\n?\nlist at reported\ntext at reported\n",
        ),
        (
            "reads-three-ways-la.fab",
            include_str!("../../../corpus/reference/existing-home/lista/reads-three-ways-la.fab"),
            "20\né\n20\nnihil\né\nnihil\n20\n0\né\n?\nlist at reported\ntext at reported\n",
        ),
        (
            "index-unicode.fab",
            include_str!("../../../corpus/reference/type/textus/index-unicode.fab"),
            "G\nü\nß\ne\n",
        ),
    ] {
        let code = program(name, source);
        assert!(!code.contains("faber_text_at("), "{name}: {code}");
        let run = run_c_output_with(&code, &["-Werror"]);
        assert!(
            run.status.success(),
            "{name} failed under -Werror: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), stdout, "{name}");
    }
}

#[test]
fn text_range_index_reference_runs_under_strict_c() {
    let source = include_str!("../../../corpus/reference/existing-home/lista/range-index.fab");
    let code = program("range-index.fab", source);
    let run = run_c_output_with(&code, &["-Werror"]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "[20, 30]\n[20, 30, 40]\n[20, 30]\n[]\n[]\n[40]\n[60]\n[10, 30, 50]\nhello\nhello world\nhlowrd\nworld\nél\n80\n80\n110\n"
    );
}

#[test]
fn text_range_index_unicode_stride_and_empty() {
    let out = run_c(
        "main {\n    let string s ← \"aé🙂z\"\n    print s[1 … 3 step 2]\n    print s[4 ‥ 4]\n    print s[0 ‥ 4 step 9]\n    print s[1]\n}",
    );
    assert_eq!(out, "éz\n\na\né\n");
}

#[test]
fn text_range_index_traps_invalid_step_and_negative_bounds() {
    for (body, message) in [
        (
            "main {\n    let string s ← \"abc\"\n    let int n ← 0\n    print s[0 ‥ 3 step n]\n}",
            "interval step must be positive",
        ),
        (
            "main {\n    let string s ← \"abc\"\n    let int n ← -1\n    print s[n ‥ 3]\n}",
            "expected non-negative integer index",
        ),
    ] {
        let stderr = crate::test_support::run_c_failure(body);
        assert!(stderr.contains(message), "{stderr}");
    }
}

#[test]
fn text_range_index_rejects_outside_and_inclusive_overflow() {
    for (body, message) in [
        (
            "main {\n    let string s ← \"abc\"\n    let int hi ← 99\n    print s[2 ‥ hi]\n}",
            "text range 2‥99 outside 0‥3",
        ),
        (
            "main {\n    let string s ← \"abc\"\n    let int hi ← 9223372036854775807\n    print s[0 … hi]\n}",
            "text range 0‥9223372036854775808 outside 0‥3",
        ),
    ] {
        let stderr = crate::test_support::run_c_failure(body);
        assert!(stderr.contains(message), "{stderr}");
    }
}

#[test]
fn text_range_index_evaluates_operands_once_in_order() {
    let out = run_c(
        "fn source() → string {\n    print 1\n    return \"héllo\"\n}\nfn start() → int {\n    print 2\n    return 1\n}\nfn finish() → int {\n    print 3\n    return 5\n}\nfn stride() → int {\n    print 4\n    return 2\n}\nmain {\n    print source()[start() ‥ finish() step stride()]\n}",
    );
    assert_eq!(out, "1\n2\n3\n4\nél\n");
}

#[test]
fn text_range_index_neighbor_list_inclusive_max_traps() {
    let stderr = crate::test_support::run_c_failure(
        "main {\n    let list<int> xs ← [1, 2]\n    let int n ← 9223372036854775807\n    print xs[0 … n]\n}",
    );
    assert!(
        stderr.contains("list range 0‥9223372036854775808 outside 0‥2"),
        "{stderr}"
    );
}
