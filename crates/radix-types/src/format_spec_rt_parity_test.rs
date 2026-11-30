//! Cross-runtime parity for the `¶` reference renderers.
//!
//! The runtime copies (`runtime/clif`, generated Rust) cannot reach this crate
//! through a cargo edge: the crate-direction law lets runtime crates depend on
//! compiler crates only via `radix-abi`/`faber-leaf`. Their sources are
//! included here by path instead, the same way `runtime/clif` itself includes
//! compiler-side sources for its own tests. Each spec is parsed independently
//! into both runtime layouts, and both renderers must agree with the
//! validated reference output for every base the shared parser admits today.

use super::{
    FormatSpec as SharedSpec, FormatSubject, parse_format_spec as parse_shared,
    render_integer as render_shared, render_magnus as render_shared_magnus, validate_format_spec,
};

/// The handroll bignum the CLIF runtime source reaches as `super::magnus`.
mod magnus {
    pub use handroll::{Magnus, Radix};
}

/// The CLIF runtime parser and renderers, included from their own source; the
/// `super::magnus` inside resolves to the re-export beside it, the same
/// handroll copy this crate links.
#[allow(dead_code)]
#[path = "../../../runtime/clif/src/format_spec.rs"]
mod clif_format_spec;

/// The generated-Rust renderers, included from their own source; their
/// `crate::{Magnus, Radix}` resolves to this crate's root bindings.
#[allow(dead_code)]
#[path = "../../../runtime/rust/src/format.rs"]
mod rust_rt;

#[test]
fn validated_reference_matches_rust_and_clif_renderers_for_existing_bases() {
    use clif_format_spec::{
        FormatAlign, FormatSpec as ClifSpec, LayoutSpec, parse_format_spec as parse_clif,
        render_integer as render_clif, render_magnus as render_clif_magnus,
    };
    use rust_rt::{Fmt, int, magnus};

    fn layout(text: &str) -> LayoutSpec {
        match parse_clif(text) {
            Ok(ClifSpec::Layout(spec)) => spec,
            other => panic!("{text:?} did not parse as a layout: {other:?}"),
        }
    }

    for kind in [' ', 'd', 'x', 'X', 'b', 'o'] {
        for prefix in ["", "07", "+08", "*<9", "·^10", ">5"] {
            let text = if kind == ' ' {
                prefix.to_owned()
            } else {
                format!("{prefix}{kind}")
            };
            let shared = parse_shared(&text).expect("shared parse");
            validate_format_spec(&shared, FormatSubject::Signed).expect("shared validation");
            let SharedSpec::Layout(shared) = shared else {
                panic!("layout")
            };
            let clif = layout(&text);
            let rust = Fmt {
                fill: clif.fill,
                align: match clif.align.unwrap_or(FormatAlign::Right) {
                    FormatAlign::Left => '<',
                    FormatAlign::Right => '>',
                    FormatAlign::Center => '^',
                },
                plus: clif.plus,
                zero: clif.zero,
                width: clif.width.unwrap_or(0),
                precision: clif.precision,
                kind,
            };
            for value in [i128::MIN, -255, -1, 0, 1, 255, i128::MAX] {
                let expected = render_shared(value, &shared);
                assert_eq!(render_clif(value, &clif), expected, "CLIF {value} {text}");
                assert_eq!(int(value, rust), expected, "Rust {value} {text}");
            }
            for text_value in [
                "340282366920938463463374607431768211455",
                "-340282366920938463463374607431768211455",
            ] {
                let big: handroll::Magnus = text_value.parse().expect("large integer");
                let expected = render_shared_magnus(&big, &shared);
                assert_eq!(
                    render_clif_magnus(&big, &clif),
                    expected,
                    "CLIF inf {text_value} {text}"
                );
                assert_eq!(magnus(&big, rust), expected, "Rust inf {text_value} {text}");
            }
        }
    }
}
