//! Round trips, the `+++` invariant, escaping, the depth cap, and structured errors.

use super::{MAX_DEPTH, Sexp, SexpError, parse};

/// Float equality by bit pattern.
fn same(left: &Sexp, right: &Sexp) -> bool {
    match (left, right) {
        (Sexp::Float(a), Sexp::Float(b)) => a.to_bits() == b.to_bits(),
        _ => left == right,
    }
}

fn round_trip(value: &Sexp) {
    let compact = value.to_string_compact();
    assert!(!compact.contains('\n'), "compact {compact} spans lines");
    let back = parse(&compact).expect("compact output parses");
    assert!(same(value, &back), "compact round trip of {compact}");
    let pretty = value.to_string_pretty();
    let back = parse(&pretty).expect("pretty output parses");
    assert!(same(value, &back), "pretty round trip of {pretty}");
    for line in pretty.lines() {
        assert!(
            !line.starts_with("+++"),
            "pretty line starts with +++: {line:?}"
        );
    }
}

fn s(text: &str) -> Sexp {
    Sexp::Str(text.to_owned())
}

fn sym(text: &str) -> Sexp {
    Sexp::Symbol(text.to_owned())
}

fn refused(text: &str, reason: &str) {
    let error = parse(text).expect_err("input must be refused");
    assert_eq!(error.reason, reason, "{text:?}");
    assert!(
        error.line >= 1 && error.column >= 1 && error.offset <= text.len(),
        "{text:?} -> {error}"
    );
}

#[test]
fn every_atom_kind_round_trips_exactly() {
    let values = vec![
        Sexp::List(vec![]),
        Sexp::Uint(0),
        Sexp::Uint(1),
        Sexp::Uint(u64::MAX),
        Sexp::Int(0),
        Sexp::Int(1),
        Sexp::Int(-1),
        Sexp::Int(u64::MAX as i128),
        Sexp::Int(i128::MIN),
        Sexp::Int(i128::MAX),
        Sexp::Int(18_446_744_073_709_551_616),
        Sexp::Int(-9_223_372_036_854_775_809),
        Sexp::Float(0.0),
        Sexp::Float(-0.0),
        Sexp::Float(1.5),
        Sexp::Float(-2.25e10),
        Sexp::Float(0.1),
        Sexp::Float(f64::MAX),
        Sexp::Float(f64::MIN),
        Sexp::Float(f64::MIN_POSITIVE),
        Sexp::Float(f64::from_bits(1)),
        Sexp::Float(f64::INFINITY),
        Sexp::Float(f64::NEG_INFINITY),
        Sexp::Float(f64::NAN),
        s(""),
        s("hello"),
        s("héllo 😀"),
        s("a\nb\r\ntab\tbackslash\\quote\"end"),
        s("\u{0}\u{1}\u{7f}\u{85}"),
        s("line one\n+++ inside a string\n+++ again"),
        s("+++"),
        sym("-"),
        sym("+"),
        sym("<="),
        sym("$u/add"),
        sym("@h14"),
        sym("foo-bar"),
        sym("nil"),
        sym("true"),
        sym("nan"),
        sym("inf.0"),
        sym("-nan.0"),
        sym("0x10"),
        sym(""),
        sym("1"),
        sym("3.14"),
        sym("1e9"),
        sym("+3"),
        sym("#true"),
        sym("+++"),
        sym("+++hello"),
        sym("with space"),
        sym("with\nnewline"),
        sym("paren)"),
        sym("semi;colon"),
        sym("pipe|slash\\quote\""),
        sym("tab\tchar"),
        sym("Σ"),
        Sexp::Bool(true),
        Sexp::Bool(false),
        Sexp::ShortBool(true),
        Sexp::ShortBool(false),
        Sexp::Nil,
        Sexp::List(vec![
            sym("define-shape"),
            Sexp::List(vec![sym("edge"), Sexp::Uint(1), Sexp::Uint(2)]),
            s("a longer body\nover two lines"),
            Sexp::List(vec![Sexp::List(vec![Sexp::Nil]), Sexp::Bool(false)]),
        ]),
    ];
    for value in &values {
        round_trip(value);
    }
}

#[test]
fn short_booleans_are_distinct_atoms() {
    assert_eq!(parse("#t"), Ok(Sexp::ShortBool(true)));
    assert_eq!(parse("#f"), Ok(Sexp::ShortBool(false)));
    assert_ne!(parse("#t"), parse("#true"));
    assert_ne!(parse("#f"), parse("#false"));
    // A bar-quoted symbol keeps the same text a bare short boolean would carry.
    assert_eq!(parse("|#t|"), Ok(sym("#t")));
    refused("#tx", "unknown `#` atom");
}

#[test]
fn no_emitted_line_ever_starts_with_frontmatter_delimiter() {
    let nasty = Sexp::List(vec![
        sym("+++"),
        sym("+++anything"),
        s("\n+++\n+++ at line start"),
        Sexp::List(vec![sym("+nan.0"), s("+++")]),
        s("+++"),
    ]);
    for value in [&nasty, &sym("+++"), &s("+++\n+++")] {
        for printed in [value.to_string_compact(), value.to_string_pretty()] {
            for line in printed.lines() {
                assert!(!line.starts_with("+++"), "line {line:?} in {printed:?}");
            }
        }
    }
}

#[test]
fn ambiguous_symbols_bar_quote_and_plain_ones_stay_bare() {
    assert_eq!(sym("1").to_string_compact(), "|1|");
    assert_eq!(sym("+++").to_string_compact(), "|+++|");
    assert_eq!(sym("with space").to_string_compact(), "|with space|");
    assert_eq!(sym("").to_string_compact(), "||");
    assert_eq!(sym("a|b").to_string_compact(), "|a\\|b|");
    assert_eq!(sym("$u/add").to_string_compact(), "$u/add");
    assert_eq!(sym("-").to_string_compact(), "-");
    assert_eq!(sym("<=").to_string_compact(), "<=");
    assert_eq!(parse("|1|"), Ok(sym("1")));
    assert_eq!(parse("||"), Ok(sym("")));
    assert_eq!(parse("|a\\|b\\n|"), Ok(sym("a|b\n")));
}

#[test]
fn strings_escape_deterministically_and_stay_one_line() {
    let value = s("a\"b\\c\nd\te\u{0}\u{7f}\u{85}é😀");
    assert_eq!(
        value.to_string_compact(),
        "\"a\\\"b\\\\c\\nd\\te\\x00\\x7f\\x85é😀\""
    );
    assert_eq!(parse(&value.to_string_compact()), Ok(value));
    assert_eq!(s("\n+++").to_string_compact(), "\"\\n+++\"");
}

#[test]
fn floats_print_in_exact_canonical_spellings() {
    assert_eq!(Sexp::Float(1.0).to_string_compact(), "1.0");
    assert_eq!(Sexp::Float(-0.0).to_string_compact(), "-0.0");
    assert_eq!(
        Sexp::Float(f64::NAN).to_string_compact(),
        "+nan.0x7ff8000000000000"
    );
    assert_eq!(Sexp::Float(f64::INFINITY).to_string_compact(), "+inf.0");
    assert_eq!(Sexp::Float(f64::NEG_INFINITY).to_string_compact(), "-inf.0");
    assert_eq!(Sexp::Float(1e300).to_string_compact(), "1e300");
    let nan = parse("+nan.0").expect("nan parses");
    assert!(matches!(nan, Sexp::Float(value) if value.is_nan()));
    assert_eq!(parse("-inf.0"), Ok(Sexp::Float(f64::NEG_INFINITY)));
}

#[test]
fn integers_parse_exactly_across_the_u64_and_i128_ranges() {
    assert_eq!(parse("18446744073709551615"), Ok(Sexp::Uint(u64::MAX)));
    assert_eq!(
        parse("18446744073709551616"),
        Ok(Sexp::Int(u64::MAX as i128 + 1))
    );
    assert_eq!(parse("+7"), Ok(Sexp::Int(7)));
    assert_eq!(parse("-1"), Ok(Sexp::Int(-1)));
    assert_eq!(
        parse("-170141183460469231731687303715884105728"),
        Ok(Sexp::Int(i128::MIN))
    );
    assert_eq!(parse("0"), Ok(Sexp::Uint(0)));
    assert_eq!(
        Sexp::Uint(u64::MAX).to_string_compact(),
        "18446744073709551615"
    );
    assert_eq!(
        Sexp::Int(i128::MIN).to_string_compact(),
        "-170141183460469231731687303715884105728"
    );
    assert_eq!(parse("1e"), Ok(sym("1e")));
    assert_eq!(parse(".5"), Ok(sym(".5")));
}

#[test]
fn signed_integers_keep_their_variant_through_a_round_trip() {
    // `Int` and `Uint` overlap in value, so a signed non-negative integer prints with an
    // explicit `+` and a `+`-signed literal reads as `Int`: without that, `Sexp::Int(1)`
    // would print `1` and read back as `Sexp::Uint(1)`.
    assert_eq!(Sexp::Int(0).to_string_compact(), "+0");
    assert_eq!(Sexp::Int(1).to_string_compact(), "+1");
    assert_eq!(
        Sexp::Int(u64::MAX as i128).to_string_compact(),
        "+18446744073709551615"
    );
    assert_eq!(Sexp::Uint(0).to_string_compact(), "0");
    assert_eq!(Sexp::Uint(1).to_string_compact(), "1");
    for value in [
        Sexp::Int(0),
        Sexp::Int(1),
        Sexp::Int(u64::MAX as i128),
        Sexp::Int(-1),
    ] {
        round_trip(&value);
    }
    assert_eq!(parse("+0"), Ok(Sexp::Int(0)));
    assert_eq!(parse("-0"), Ok(Sexp::Int(0)));
    assert_eq!(
        parse("(+1 1 -1)"),
        Ok(Sexp::List(vec![Sexp::Int(1), Sexp::Uint(1), Sexp::Int(-1)]))
    );
    assert_eq!(
        parse("+18446744073709551616"),
        Ok(Sexp::Int(u64::MAX as i128 + 1))
    );
    assert_eq!(
        parse("+170141183460469231731687303715884105727"),
        Ok(Sexp::Int(i128::MAX))
    );
    refused(
        "+170141183460469231731687303715884105729",
        "integer is out of range",
    );
}

#[test]
fn non_ascii_escapes_are_refused_without_panicking() {
    // A `\` followed by a multi-byte character is not a valid escape; reporting it must land
    // on a character boundary, where slicing the input for the line and column would panic.
    for text in [
        "\"\\é\"",
        "|\\é|",
        "\"\\Σ\"",
        "\"\\😀\"",
        "\"\\é",
        "|\\Σ",
        "\"a\\😀b\"",
        "(\"\\é\" 1)",
    ] {
        refused(text, "unknown escape");
    }
}

#[test]
fn comments_and_whitespace_are_ignored() {
    assert_eq!(
        parse("; header comment\n( +1 ; a signed integer\n  -2 ) ; trailer\n"),
        Ok(Sexp::List(vec![Sexp::Int(1), Sexp::Int(-2)]))
    );
    let blank = parse("   ").expect_err("a blank document has no value");
    assert_eq!(
        (blank.offset, blank.line, blank.column, blank.reason),
        (3, 1, 4, "expected a value")
    );
}

#[test]
fn the_reader_accepts_the_issue_cited_symbol_shapes() {
    assert_eq!(
        parse("($u/add @h14 <= - . x)"),
        Ok(Sexp::List(vec![
            sym("$u/add"),
            sym("@h14"),
            sym("<="),
            sym("-"),
            sym("."),
            sym("x"),
        ]))
    );
}

#[test]
fn nesting_at_the_cap_parses_and_one_deeper_is_refused() {
    let at_cap = format!("{}{}", "(".repeat(MAX_DEPTH), ")".repeat(MAX_DEPTH));
    assert!(parse(&at_cap).is_ok());
    let over = format!("{}{}", "(".repeat(MAX_DEPTH + 1), ")".repeat(MAX_DEPTH + 1));
    let error = parse(&over).expect_err("over the cap must be refused");
    assert_eq!(error.reason, "nesting is too deep");
    assert_eq!(error.offset, MAX_DEPTH);
    assert_eq!((error.line, error.column), (1, MAX_DEPTH + 1));
}

#[test]
fn malformed_input_is_refused_with_a_structured_error() {
    for (text, reason) in [
        ("", "expected a value"),
        ("(", "unterminated list"),
        (")", "unexpected `)`"),
        ("(a", "unterminated list"),
        ("(1 2", "unterminated list"),
        ("a b", "trailing content after the top-level form"),
        ("a)(b", "trailing content after the top-level form"),
        ("\"abc", "unterminated quoted atom"),
        ("\"a\\q\"", "unknown escape"),
        ("\"\\x", "short \\x escape"),
        ("\"\\x2\"", "invalid \\x escape"),
        ("\"\\xzz\"", "invalid \\x escape"),
        ("\"\\x\u{4e2d}\"", "short \\x escape"),
        ("\"\\xé\"", "invalid \\x escape"),
        ("\"a\u{1}b\"", "control character in a quoted atom"),
        ("a\u{1}b", "control character in an atom"),
        ("#", "unknown `#` atom"),
        ("#truex", "unknown `#` atom"),
        ("#foo", "unknown `#` atom"),
        ("|", "unterminated quoted atom"),
        ("1e999", "float is out of range"),
        (
            "99999999999999999999999999999999999999999999999999",
            "integer is out of range",
        ),
        (
            "+99999999999999999999999999999999999999999999999999",
            "integer is out of range",
        ),
        (
            "-170141183460469231731687303715884105729",
            "integer is out of range",
        ),
    ] {
        refused(text, reason);
    }
}

#[test]
fn errors_carry_exact_line_column_and_offset() {
    let empty = parse("").expect_err("empty input");
    assert_eq!((empty.offset, empty.line, empty.column), (0, 1, 1));
    assert_eq!(empty.reason, "expected a value");
    let trailing = parse("a\n  b").expect_err("trailing form");
    assert_eq!(trailing.offset, 4);
    assert_eq!((trailing.line, trailing.column), (2, 3));
    let unterminated = parse("\n\n(").expect_err("unterminated list");
    assert_eq!((unterminated.line, unterminated.column), (3, 2));
    assert_eq!(parse("(a))").expect_err("extra closer").offset, 3);
}

#[test]
fn the_error_displays_line_column_and_offset() {
    let error = SexpError {
        offset: 5,
        line: 2,
        column: 3,
        reason: "expected a value",
    };
    assert_eq!(
        error.to_string(),
        "expected a value at line 2, column 3 (byte 5)"
    );
}

#[test]
fn pretty_layout_is_stable_and_wraps_only_what_must_wrap() {
    let small = Sexp::List(vec![
        sym("layout"),
        Sexp::List(vec![sym("a"), Sexp::Uint(1)]),
        s("s"),
    ]);
    assert_eq!(small.to_string_pretty(), "(layout (a 1) \"s\")");
    let wide = Sexp::List(vec![
        sym("head"),
        sym("argument"),
        sym("argument"),
        sym("argument"),
        sym("argument"),
        sym("argument"),
        sym("argument"),
        sym("argument"),
        sym("argument"),
    ]);
    assert!(wide.to_string_compact().chars().count() > 72);
    let expected = format!("(\n  head\n{})", "  argument\n".repeat(8));
    assert_eq!(wide.to_string_pretty(), expected);
    assert_eq!(parse(&wide.to_string_pretty()), Ok(wide));
}

#[test]
fn compact_output_has_no_newline_for_any_shape() {
    let values = vec![
        Sexp::List(vec![sym("a\nb"), s("c\nd"), Sexp::List(vec![sym("e\nf")])]),
        sym("multi\nline\nsymbol"),
    ];
    for value in &values {
        let compact = value.to_string_compact();
        assert!(!compact.contains('\n'), "{compact:?}");
        assert_eq!(parse(&compact), Ok(value.clone()));
    }
}

#[test]
fn nan_bits_round_trip_and_reserved_symbols_remain_distinct() {
    for bits in [
        0x7ff0000000000001,
        0x7ff8000000001234,
        0xfff0000000000001,
        0xfffdeadbeef12345,
    ] {
        let value = Sexp::Float(f64::from_bits(bits));
        for text in [value.to_string_compact(), value.to_string_pretty()] {
            assert!(
                matches!(parse(&text), Ok(Sexp::Float(v)) if v.to_bits() == bits),
                "{text}"
            );
        }
        let symbol = sym(&value.to_string_compact());
        assert!(symbol.to_string_compact().starts_with('|'));
        assert_eq!(parse(&symbol.to_string_compact()), Ok(symbol));
    }
    for text in [
        "+nan.0x7ff0000000000000",
        "+nan.0x7ff800000000000",
        "+nan.0xzzzzzzzzzzzzzzzz",
    ] {
        assert_eq!(parse(text), Ok(sym(text)));
        round_trip(&sym(text));
    }
}

// Keep these inputs in sync with the HIR atom classification corpus case.
#[test]
fn wire_atom_classification_vectors() {
    let Sexp::List(kinds) =
        parse("(#true #nil |#true| +0 -0 18446744073709551615 18446744073709551616 1e3)").unwrap()
    else {
        panic!("expected list");
    };
    assert!(
        matches!(&kinds[..], [Sexp::Bool(true), Sexp::Nil, Sexp::Symbol(s), Sexp::Int(0), Sexp::Int(0), Sexp::Uint(u64::MAX), Sexp::Int(18446744073709551616), Sexp::Float(v)] if s == "#true" && *v == 1000.0)
    );

    let Sexp::List(floats) =
        parse("(1. 1e-2 .5 1e +inf.0 -nan.0 +nan.0x7ff8000000001234 +nan.0x7ff0000000000000 #t)")
            .unwrap()
    else {
        panic!("expected list");
    };
    assert!(
        matches!(&floats[..], [Sexp::Float(a), Sexp::Float(b), Sexp::Symbol(c), Sexp::Symbol(d), Sexp::Float(e), Sexp::Symbol(f), Sexp::Float(g), Sexp::Symbol(h), Sexp::ShortBool(true)] if *a == 1.0 && *b == 0.01 && c == ".5" && d == "1e" && e.is_infinite() && f == "-nan.0" && g.to_bits() == 0x7ff8000000001234 && h == "+nan.0x7ff0000000000000")
    );
    assert!(parse("170141183460469231731687303715884105728").is_err());
    assert!(parse("#bogus").is_err());
}

#[test]
fn bool_and_short_bool_exact_bytes_and_quoted_symbols() {
    let atoms = Sexp::List(vec![
        Sexp::Bool(true),
        Sexp::Bool(false),
        Sexp::ShortBool(true),
        Sexp::ShortBool(false),
        Sexp::Nil,
    ]);
    assert_eq!(atoms.to_string_compact(), "(#true #false #t #f #nil)");
    assert_eq!(atoms.to_string_pretty(), "(#true #false #t #f #nil)");
    assert_eq!(parse("(#true #false #t #f #nil)"), Ok(atoms));

    let quoted = Sexp::List(vec![
        sym("#true"),
        sym("#false"),
        sym("#t"),
        sym("#f"),
        sym("#nil"),
    ]);
    assert_eq!(
        quoted.to_string_compact(),
        "(|#true| |#false| |#t| |#f| |#nil|)"
    );
    assert_eq!(parse("(|#true| |#false| |#t| |#f| |#nil|)"), Ok(quoted));

    for bad in ["#T", "#F", "#TRUE", "#FALSE", "#NIL", "#nilx"] {
        refused(bad, "unknown `#` atom");
    }
}

#[test]
fn int_vs_uint_exact_wire_spellings_and_boundaries() {
    assert_eq!(Sexp::Uint(0).to_string_compact(), "0");
    assert_eq!(
        Sexp::Uint(u64::MAX).to_string_compact(),
        "18446744073709551615"
    );
    assert_eq!(Sexp::Int(0).to_string_compact(), "+0");
    assert_eq!(
        Sexp::Int(u64::MAX as i128).to_string_compact(),
        "+18446744073709551615"
    );
    assert_eq!(
        Sexp::Int(u64::MAX as i128 + 1).to_string_compact(),
        "18446744073709551616"
    );
    assert_eq!(
        Sexp::Int(i128::MAX).to_string_compact(),
        "170141183460469231731687303715884105727"
    );
    assert_eq!(parse("-0"), Ok(Sexp::Int(0)));
    assert_eq!(
        parse("170141183460469231731687303715884105727"),
        Ok(Sexp::Int(i128::MAX))
    );
    refused(
        "170141183460469231731687303715884105728",
        "integer is out of range",
    );
    refused(
        "+170141183460469231731687303715884105728",
        "integer is out of range",
    );
    for text in ["+", "-", "+-1", "--1", "++1"] {
        assert_eq!(parse(text), Ok(sym(text)));
        assert_eq!(sym(text).to_string_compact(), text);
    }
    assert_eq!(parse("1_0"), Ok(sym("1_0")));
    assert_eq!(sym("1_0").to_string_compact(), "|1_0|");
}

#[test]
fn float_special_spellings_sign_bits_and_non_float_symbols() {
    assert_eq!(Sexp::Float(0.0).to_string_compact(), "0.0");
    assert_eq!(Sexp::Float(-0.0).to_string_compact(), "-0.0");
    assert_eq!(Sexp::Float(f64::from_bits(1)).to_string_compact(), "5e-324");
    assert_eq!(
        Sexp::Float(f64::from_bits(0xfff8_0000_0000_0001)).to_string_compact(),
        "+nan.0xfff8000000000001"
    );
    assert_eq!(
        parse("+nan.0x7FF8000000001234").map(|v| match v {
            Sexp::Float(f) => f.to_bits(),
            other => panic!("expected float, got {other:?}"),
        }),
        Ok(0x7ff8_0000_0000_1234)
    );
    assert_eq!(
        parse("(-0. +0. 1.5e-3 1E+2)").map(|v| match v {
            Sexp::List(xs) => xs
                .into_iter()
                .map(|x| match x {
                    Sexp::Float(f) => f.to_bits(),
                    other => panic!("expected float, got {other:?}"),
                })
                .collect::<Vec<_>>(),
            other => panic!("expected list, got {other:?}"),
        }),
        Ok(vec![
            (-0.0_f64).to_bits(),
            0.0_f64.to_bits(),
            1.5e-3_f64.to_bits(),
            100.0_f64.to_bits(),
        ])
    );
    for text in ["-nan.0", "+inf", "-inf", "inf.0", "nan.0"] {
        assert_eq!(parse(text), Ok(sym(text)));
        assert_eq!(sym(text).to_string_compact(), text);
    }
    for reserved in ["+nan.0", "+inf.0", "-inf.0", "+nan.0x7ff8000000000000"] {
        assert_eq!(sym(reserved).to_string_compact(), format!("|{reserved}|"));
    }
    refused("1e309", "float is out of range");
    refused("-1e309", "float is out of range");
}

#[test]
fn bar_quoted_symbols_and_string_escape_asymmetry() {
    for (raw, printed) in [
        ("", "||"),
        (" ", "| |"),
        ("(", "|(|"),
        (")", "|)|"),
        (";", "|;|"),
        ("\"", "|\"|"),
        ("|", "|\\||"),
        ("|x|", "|\\|x\\||"),
        ("a\\b", "a\\b"),
        ("\\ ", "|\\\\ |"),
        ("+1", "|+1|"),
        ("-1.5", "|-1.5|"),
        ("#t", "|#t|"),
        (
            "\r\n\t\x00\x1f\x7f\u{85}\u{9f}",
            "|\\r\\n\\t\\x00\\x1f\\x7f\\x85\\x9f|",
        ),
    ] {
        let value = sym(raw);
        assert_eq!(value.to_string_compact(), printed, "{raw:?}");
        assert_eq!(parse(printed), Ok(value));
    }

    // Raw `|` is unescaped inside `"..."`, while `\"` is invalid inside `|...|` (and vice versa).
    assert_eq!(parse("\"a|b\""), Ok(s("a|b")));
    assert_eq!(s("a|b").to_string_compact(), "\"a|b\"");
    assert_eq!(parse("|a\"b|"), Ok(sym("a\"b")));
    assert_eq!(sym("a\"b").to_string_compact(), "|a\"b|");
    refused("\"a\\|b\"", "unknown escape");
    refused("|a\\\"b|", "unknown escape");

    // `\xNN` covers ASCII controls, printable ASCII, and U+0080..=U+00FF.
    let decoded = parse("\"\\x00\\x09\\x0a\\x0d\\x22\\x4A\\x5c\\x7f\\xff\"").expect("hex escapes");
    assert_eq!(decoded, s("\x00\t\n\r\"J\\\x7f\u{ff}"));
    assert_eq!(
        decoded.to_string_compact(),
        "\"\\x00\\t\\n\\r\\\"J\\\\\\x7fÿ\""
    );
}

#[test]
fn frontmatter_triple_plus_guard_golden_bytes() {
    assert_eq!(sym("+++").to_string_pretty(), "|+++|");
    assert_eq!(sym("+++hir").to_string_pretty(), "|+++hir|");
    assert_eq!(sym("a+++").to_string_compact(), "a+++");
    assert_eq!(sym("+a++").to_string_compact(), "+a++");
    assert_eq!(s("+++\n+++").to_string_pretty(), "\"+++\\n+++\"");

    let tree = Sexp::List(vec![
        sym("+++"),
        sym("+++signature"),
        s("+++\n+++"),
        sym("line1\n+++"),
        sym("filler-to-force-pretty-wrapping-across-multiple-lines-beyond-72"),
    ]);
    let expected_pretty = "\
(
  |+++|
  |+++signature|
  \"+++\\n+++\"
  |line1\\n+++|
  filler-to-force-pretty-wrapping-across-multiple-lines-beyond-72
)";
    assert_eq!(tree.to_string_pretty(), expected_pretty);
    assert_eq!(parse(expected_pretty), Ok(tree));
}

#[test]
fn pretty_width_72_boundary_utf8_chars_and_no_reflow_golden() {
    // Depth 0: compact width 72 stays inline, 73 wraps.
    let exact_72 = Sexp::List(vec![sym("a"), sym(&"x".repeat(68))]);
    assert_eq!(exact_72.to_string_compact().chars().count(), 72);
    assert_eq!(exact_72.to_string_pretty(), exact_72.to_string_compact());

    let exact_73 = Sexp::List(vec![sym("a"), sym(&"x".repeat(69))]);
    assert_eq!(exact_73.to_string_compact().chars().count(), 73);
    assert_eq!(
        exact_73.to_string_pretty(),
        format!("(\n  a\n  {}\n)", "x".repeat(69))
    );

    // Depth 1 (indent = 2): child width 70 stays inline (2 + 70 == 72), child width 71 wraps.
    let child_70 = Sexp::List(vec![sym("c"), sym(&"y".repeat(66))]);
    assert_eq!(child_70.to_string_compact().chars().count(), 70);
    let child_71 = Sexp::List(vec![sym("c"), sym(&"z".repeat(67))]);
    assert_eq!(child_71.to_string_compact().chars().count(), 71);
    let nested = Sexp::List(vec![Sexp::List(vec![]), child_70.clone(), child_71]);
    let expected_nested = format!(
        "(\n  ()\n  (c {})\n  (\n    c\n    {}\n  )\n)",
        "y".repeat(66),
        "z".repeat(67),
    );
    assert_eq!(nested.to_string_pretty(), expected_nested);

    // Non-reflow: inserting an extra sibling leaves earlier children byte-identical.
    let extended = Sexp::List(vec![
        Sexp::List(vec![]),
        child_70,
        Sexp::List(vec![sym("c"), sym(&"z".repeat(67))]),
        sym("extra"),
    ]);
    assert_eq!(
        extended.to_string_pretty(),
        format!(
            "(\n  ()\n  (c {})\n  (\n    c\n    {}\n  )\n  extra\n)",
            "y".repeat(66),
            "z".repeat(67),
        )
    );

    // Width counts Unicode scalar values (`chars().count()`), not UTF-8 byte length.
    let utf8_72_chars = Sexp::List(vec![sym("u"), sym(&"é".repeat(68))]);
    assert_eq!(utf8_72_chars.to_string_compact().chars().count(), 72);
    assert!(utf8_72_chars.to_string_compact().len() > 72);
    assert_eq!(
        utf8_72_chars.to_string_pretty(),
        utf8_72_chars.to_string_compact()
    );

    let hir_doc = Sexp::List(vec![
        sym("hir"),
        Sexp::List(vec![sym("format"), Sexp::Uint(2), Sexp::Uint(0)]),
        Sexp::List(vec![sym("requires"), Sexp::List(vec![sym("rational-v1")])]),
        Sexp::List(vec![
            sym("module"),
            Sexp::List(vec![sym("name"), s("app")]),
            Sexp::List(vec![sym("items")]),
        ]),
    ]);
    let expected_hir = "\
(
  hir
  (format 2 0)
  (requires (rational-v1))
  (module (name \"app\") (items))
)";
    assert_eq!(hir_doc.to_string_pretty(), expected_hir);
    assert_eq!(
        hir_doc.to_string_compact(),
        "(hir (format 2 0) (requires (rational-v1)) (module (name \"app\") (items)))"
    );
    assert_eq!(parse(expected_hir), Ok(hir_doc));
}

#[test]
fn parser_error_locations_cover_depth_trailing_unclosed_escapes_and_utf8() {
    let cases = [
        (
            format!("(a\n  {}{})", "(".repeat(MAX_DEPTH), ")".repeat(MAX_DEPTH)),
            5 + MAX_DEPTH - 1,
            2,
            3 + MAX_DEPTH - 1,
            "nesting is too deep",
        ),
        (
            "(hir)\n; skip comment\n  (extra)".to_owned(),
            23,
            3,
            3,
            "trailing content after the top-level form",
        ),
        (
            "\"é\" b".to_owned(),
            5,
            1,
            6,
            "trailing content after the top-level form",
        ),
        ("(a\n  (b\n    c)".to_owned(), 14, 3, 7, "unterminated list"),
        (
            "\"a\n".to_owned(),
            2,
            1,
            3,
            "control character in a quoted atom",
        ),
        ("\"a\\q\"".to_owned(), 4, 1, 5, "unknown escape"),
        (
            "|a\n".to_owned(),
            2,
            1,
            3,
            "control character in a quoted atom",
        ),
        ("|a\\q|".to_owned(), 4, 1, 5, "unknown escape"),
        ("\"\\".to_owned(), 2, 1, 3, "unterminated escape"),
        ("\"\\x4".to_owned(), 3, 1, 4, "short \\x escape"),
        ("\"\\x4\"".to_owned(), 3, 1, 4, "invalid \\x escape"),
        ("\"\\é\"".to_owned(), 4, 1, 5, "unknown escape"),
        ("; comment\n  )".to_owned(), 12, 2, 3, "unexpected `)`"),
        ("(a\r\n  #bad)".to_owned(), 10, 2, 7, "unknown `#` atom"),
    ];
    for (input, offset, line, column, reason) in cases {
        let err = parse(&input).expect_err("must fail");
        assert_eq!(
            (err.offset, err.line, err.column, err.reason),
            (offset, line, column, reason),
            "input: {input:?} -> {err}"
        );
        assert_eq!(
            err.to_string(),
            format!("{reason} at line {line}, column {column} (byte {offset})")
        );
    }
}
