use super::{
    FormatSpec, parse_format_spec, render_decimal, render_float, render_integer, render_text,
};

fn layout(spec: &str) -> super::LayoutSpec {
    match parse_format_spec(spec) {
        Ok(FormatSpec::Layout(layout)) => layout,
        other => panic!("{spec:?} did not parse as a layout: {other:?}"),
    }
}

#[test]
fn integers_pad_and_change_radix() {
    assert_eq!(render_integer(255, &layout("08x")), "000000ff");
    assert_eq!(render_integer(-42, &layout("x")), "-2a");
    assert_eq!(render_integer(42, &layout(".2")), "42.00");
    assert_eq!(render_integer(7, &layout("*^5")), "**7**");
}

#[test]
fn floats_decimals_and_text_follow_the_reference_rules() {
    assert_eq!(
        render_float(f64::NAN, &layout("08"), |_| unreachable!()),
        "     NaN"
    );
    assert_eq!(render_float(2.5, &layout(".1"), |_| unreachable!()), "2.5");
    assert_eq!(render_decimal(1_250_000_000, 8, &layout(".1")), "12.5");
    assert_eq!(render_decimal(1_250_000_000, 8, &layout("")), "12.5");
    assert_eq!(render_decimal(12_345, 1, &layout("e")), "1.2345e3");
    assert_eq!(render_decimal(12_345, 1, &layout(".3e")), "1.234e3");
    assert_eq!(render_decimal(-125, 1, &layout("e")), "-1.25e1");
    assert_eq!(render_decimal(1, 8, &layout("e")), "1e-8");
    assert_eq!(render_decimal(0, 8, &layout("e")), "0e0");
    assert_eq!(render_text("abcdef", &layout(">8.3")), "     abc");
}

#[test]
fn presets_and_malformed_specs_are_told_apart() {
    assert!(matches!(
        parse_format_spec("iso"),
        Ok(FormatSpec::Preset(_))
    ));
    assert!(parse_format_spec("5q").is_err());
}

#[test]
fn rust_and_clif_integer_format_building_blocks_agree() {
    use super::{FormatAlign, Magnus, render_magnus};
    use crate::rust_format::{Fmt, int, magnus};

    for text in ["07d", "+05d", "06X", "02x", "08b", "04o", "*^9X", "+8d"] {
        let spec = layout(text);
        let rust_spec = Fmt {
            fill: spec.fill,
            align: match spec.align.unwrap_or(FormatAlign::Right) {
                FormatAlign::Left => '<',
                FormatAlign::Right => '>',
                FormatAlign::Center => '^',
            },
            plus: spec.plus,
            zero: spec.zero,
            width: spec.width.unwrap_or(0),
            precision: spec.precision,
            kind: text.chars().last().expect("kind"),
        };
        for value in [i128::MIN, -255, -42, 0, 42, 255, i128::MAX] {
            let expected = render_integer(value, &spec);
            assert_eq!(int(value, rust_spec), expected, "{value} {text}");
            let big = Magnus::from(value);
            assert_eq!(render_magnus(&big, &spec), expected, "{value} {text}");
            assert_eq!(magnus(&big, rust_spec), expected, "{value} {text}");
        }
    }
    let big =
        Magnus::parse_decimal("340282366920938463463374607431768211455").expect("large integer");
    let rust_spec = Fmt {
        fill: ' ',
        align: '>',
        plus: false,
        zero: false,
        width: 0,
        precision: None,
        kind: 'X',
    };
    assert_eq!(magnus(&big, rust_spec), render_magnus(&big, &layout("X")));
    assert_eq!(magnus(&big, rust_spec), "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF");
}

#[test]
fn decimal_and_upper_hex_integer_runtime_building_blocks() {
    use super::{Magnus, render_magnus};

    for (text, value, expected) in [
        ("07d", -42, "-000042"),
        ("+05d", 42, "+0042"),
        ("06X", -255, "-000FF"),
        ("02x", 255, "ff"),
        ("08b", 5, "00000101"),
        ("04o", 8, "0010"),
    ] {
        let spec = layout(text);
        assert_eq!(render_integer(value, &spec), expected, "{text}");
        assert_eq!(
            render_magnus(&Magnus::from(value), &spec),
            expected,
            "{text}"
        );
    }
    let big =
        Magnus::parse_decimal("340282366920938463463374607431768211456").expect("large integer");
    assert_eq!(
        render_magnus(&big, &layout("X")),
        "100000000000000000000000000000000"
    );
    assert!(parse_format_spec("07dX").is_err());
}

#[test]
fn integer_renderers_match_independent_reference_for_all_ruled_bases() {
    use super::{FormatAlign, Magnus, render_magnus};
    use crate::rust_format::{Fmt, int, magnus};

    for kind in ['d', 'x', 'X', 'b', 'o'] {
        for prefix in ["", "07", "+08", "*<9", "·^10", ">5"] {
            let text = format!("{prefix}{kind}");
            let spec = layout(&text);
            let rust_spec = Fmt {
                fill: spec.fill,
                align: match spec.align.unwrap_or(FormatAlign::Right) {
                    FormatAlign::Left => '<',
                    FormatAlign::Right => '>',
                    FormatAlign::Center => '^',
                },
                plus: spec.plus,
                zero: spec.zero,
                width: spec.width.unwrap_or(0),
                precision: spec.precision,
                kind,
            };
            for value in [i128::MIN, -255, -1, 0, 1, 255, i128::MAX] {
                let magnitude = value.unsigned_abs();
                let digits = match kind {
                    'd' => format!("{magnitude}"),
                    'x' => format!("{magnitude:x}"),
                    'X' => format!("{magnitude:X}"),
                    'b' => format!("{magnitude:b}"),
                    'o' => format!("{magnitude:o}"),
                    _ => unreachable!(),
                };
                let sign = if value < 0 {
                    "-"
                } else if spec.plus {
                    "+"
                } else {
                    ""
                };
                let pad = spec
                    .width
                    .unwrap_or(0)
                    .saturating_sub(sign.len() + digits.len());
                let fill = spec.fill.to_string();
                let expected = if spec.zero {
                    format!("{sign}{}{digits}", "0".repeat(pad))
                } else {
                    let left = match spec.align.unwrap_or(FormatAlign::Right) {
                        FormatAlign::Left => 0,
                        FormatAlign::Right => pad,
                        FormatAlign::Center => pad / 2,
                    };
                    format!(
                        "{}{sign}{digits}{}",
                        fill.repeat(left),
                        fill.repeat(pad - left)
                    )
                };
                let big = Magnus::from(value);
                assert_eq!(
                    render_integer(value, &spec),
                    expected,
                    "CLIF {value} {text}"
                );
                assert_eq!(
                    render_magnus(&big, &spec),
                    expected,
                    "CLIF inf {value} {text}"
                );
                assert_eq!(int(value, rust_spec), expected, "Rust {value} {text}");
                assert_eq!(magnus(&big, rust_spec), expected, "Rust inf {value} {text}");
            }
        }
    }
}

#[test]
fn existing_radix_guards_and_malformed_combinations_remain_rejected() {
    for text in ["07dX", "02xX", "08b2", "04oo", "07d."] {
        assert!(parse_format_spec(text).is_err(), "CLIF {text}");
    }
}

#[test]
fn large_negative_inf_radix_padding_matches_rust() {
    use super::{Magnus, render_magnus};
    use crate::rust_format::{Fmt, magnus};

    let value =
        -Magnus::parse_decimal("340282366920938463463374607431768211455").expect("2^128 - 1");
    for (kind, digits) in [
        ('d', "340282366920938463463374607431768211455".to_owned()),
        ('x', "f".repeat(32)),
        ('X', "F".repeat(32)),
        ('b', "1".repeat(128)),
        ('o', format!("3{}", "7".repeat(42))),
    ] {
        let width = digits.len() + 4;
        let text = format!("0{width}{kind}");
        let spec = layout(&text);
        let rust_spec = Fmt {
            fill: ' ',
            align: '>',
            plus: false,
            zero: true,
            width,
            precision: None,
            kind,
        };
        let expected = format!("-000{digits}");
        assert_eq!(render_magnus(&value, &spec), expected, "CLIF {text}");
        assert_eq!(magnus(&value, rust_spec), expected, "Rust {text}");
    }
}
