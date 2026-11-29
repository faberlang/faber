use super::scrub_rust_source;

fn assert_alignment(source: &str, scrubbed: &str) {
    let src_chars: Vec<char> = source.chars().collect();
    let out_chars: Vec<char> = scrubbed.chars().collect();
    assert_eq!(
        out_chars.len(),
        src_chars.len(),
        "scalar count diverged for input: {source:?}"
    );
    for (idx, (&src, &out)) in src_chars.iter().zip(&out_chars).enumerate() {
        if src == '\n' {
            assert_eq!(
                out, '\n',
                "newline lost at char {idx} for input: {source:?}"
            );
        } else {
            assert!(
                out == ' ' || out == src,
                "unexpected char {out:?} (expected {src:?} or space) at char {idx} for input: {source:?}"
            );
        }
    }
}

#[test]
fn empty_and_plain_code_are_unchanged() {
    assert_eq!(scrub_rust_source(""), "");
    let code = "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
    assert_eq!(scrub_rust_source(code), code);
}

#[test]
fn line_comments_preserve_newlines_and_ignore_inner_delimiters() {
    let source = "let x = 1; // \"unclosed /* not block\nlet y = 2; // trailing eof";
    let scrubbed = scrub_rust_source(source);
    assert_alignment(source, &scrubbed);
    assert_eq!(
        scrubbed,
        "let x = 1;                          \nlet y = 2;                "
    );
}

#[test]
fn block_comments_handle_nesting_edges_and_newlines() {
    let source = "a/* outer\n/* inner \"quote\" */ still\n*/b/**/c";
    let scrubbed = scrub_rust_source(source);
    assert_alignment(source, &scrubbed);
    assert_eq!(scrubbed, "a        \n                         \n  b    c");

    // `/*/` opens a block comment without closing it.
    let unterminated = "a/*/b\nc";
    let scrubbed_unterminated = scrub_rust_source(unterminated);
    assert_alignment(unterminated, &scrubbed_unterminated);
    assert_eq!(scrubbed_unterminated, "a    \n ");

    // Trailing slash right after close remains code.
    let adjacent_slash = "a/**//b";
    assert_eq!(scrub_rust_source(adjacent_slash), "a    /b");
}

#[test]
fn strings_handle_escapes_newlines_and_unterminated_tail() {
    let source = "let s = \"a\\\"b\\\\c\\\n// not comment\";\nlet t = 1;";
    let scrubbed = scrub_rust_source(source);
    assert_alignment(source, &scrubbed);
    assert_eq!(scrubbed, "let s =          \n               ;\nlet t = 1;");

    // Trailing lone backslash at EOF does not panic.
    let trailing_escape = "x\"\\";
    let scrubbed_escape = scrub_rust_source(trailing_escape);
    assert_alignment(trailing_escape, &scrubbed_escape);
    assert_eq!(scrubbed_escape, "x  ");
}

#[test]
fn raw_and_byte_raw_strings_respect_hash_counts_and_ident_boundaries() {
    // Surplus hashes after a match remain visible as code.
    let surplus = "let a = r#\"hi\"###; let b = br##\"x\"#y\"##;";
    let scrubbed = scrub_rust_source(surplus);
    assert_alignment(surplus, &scrubbed);
    assert_eq!(scrubbed, "let a =        ##; let b =             ;");

    // Identifiers ending in `r` or `b` must not open raw strings; plain `b"..."` keeps `b`.
    let boundaries = "bar\"x\" + sub\"y\" + foo_r#\"z\"# + b\"ok\" + r\"raw\"";
    let scrubbed_boundaries = scrub_rust_source(boundaries);
    assert_alignment(boundaries, &scrubbed_boundaries);
    assert_eq!(
        scrubbed_boundaries,
        "bar    + sub    + foo_r#   # + b     +       "
    );

    // `r"a\"` closes at the second quote because backslashes do not escape in raw strings.
    let raw_backslash = "let x = r\"a\\\"; let y = 1;";
    let scrubbed_raw = scrub_rust_source(raw_backslash);
    assert_alignment(raw_backslash, &scrubbed_raw);
    assert_eq!(scrubbed_raw, "let x =      ; let y = 1;");

    // Unterminated raw string blanks through EOF while keeping newlines.
    let unterminated = "let x = r##\"a\n\"#b";
    let scrubbed_unterminated = scrub_rust_source(unterminated);
    assert_alignment(unterminated, &scrubbed_unterminated);
    assert_eq!(scrubbed_unterminated, "let x =      \n   ");
}

#[test]
fn char_literals_and_lifetimes_are_distinguished_cleanly() {
    let source = "fn f<'a, 'static, '_>(x: &'a str) -> (char, char, char, char, char) {\n    ('T', '\\n', '\\'', '\\x7f', '\\u{1F600}')\n}\n";
    let scrubbed = scrub_rust_source(source);
    assert_alignment(source, &scrubbed);
    assert_eq!(
        scrubbed,
        "fn f<  ,        ,   >(x: &   str) -> (char, char, char, char, char) {\n    (   ,     ,     ,       ,            )\n}\n"
    );

    // Empty quotes, non-ASCII scalar char literal, and trailing apostrophe at EOF.
    let edge = "let a = ''; let b = '🦀'; let c = '";
    let scrubbed_edge = scrub_rust_source(edge);
    assert_alignment(edge, &scrubbed_edge);
    assert_eq!(scrubbed_edge, "let a =   ; let b =    ; let c =  ");

    // Lifetime directly adjacent to `r"` consumes `r` as part of the lifetime, leaving `"..."` as a string.
    let adjacent = "'ar\"hi\" + 1";
    let scrubbed_adjacent = scrub_rust_source(adjacent);
    assert_alignment(adjacent, &scrubbed_adjacent);
    assert_eq!(scrubbed_adjacent, "        + 1");

    // Unterminated char literal starting with newline preserves the newline.
    let unterminated_char = "a'\nb";
    let scrubbed_unterminated = scrub_rust_source(unterminated_char);
    assert_alignment(unterminated_char, &scrubbed_unterminated);
    assert_eq!(scrubbed_unterminated, "a \n ");
}

#[test]
fn non_ascii_comments_and_strings_preserve_unicode_scalar_alignment() {
    let source = "let x = \"héllo 🦀\"; // 日本語\n/* αβγ */\nlet y = 1;";
    let scrubbed = scrub_rust_source(source);
    assert_alignment(source, &scrubbed);
    assert!(scrubbed.starts_with("let x =          ;       \n         \nlet y = 1;"));
}

#[test]
fn raw_string_after_closed_region_still_recognizes_left_boundary() {
    // After comments, strings, raw strings, or char literals return to code,
    // an immediately following `r"..."` or `br"..."` has `!prev_ident`.
    let source = "/**/r\"x\" \"a\"br#\"y\"# 'c'r\"z\"";
    let scrubbed = scrub_rust_source(source);
    assert_alignment(source, &scrubbed);
    assert_eq!(scrubbed, "                           ");
}
