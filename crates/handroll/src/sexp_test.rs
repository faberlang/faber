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
