//! Integer `potentia` (`power`) and `sinistra`/`sinistrata` (`shift_left`/`shifted_left`)
//! with a literal argument or literal receiver across every integer word width,
//! through MIR lowering and validation.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session};

fn dump_source(source: &str) -> String {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    let unit = crate::driver::analyze_source(&session, "test.fab", source, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("analysis failed for:\n{source}\nerrors: {errors:?}"));
    super::dump_analyzed_unit(unit.application_view())
        .unwrap_or_else(|err| panic!("MIR lowering/validation failed for:\n{source}\nerror: {err:?}"))
}

#[test]
fn power_with_literal_argument_and_literal_receiver_validates_all_widths() {
    for width in ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "numerus"] {
        let source = format!(
            "incipit {{\n\
             \tsit {width} b ← 2\n\
             \tsit {width} p1 ← b.potentia(3)\n\
             \tsit {width} p2 ← b.potentia(0)\n\
             \tsit {width} p3 ← 2.potentia(3)\n\
             \tsit {width} p4 ← 0.potentia(0)\n\
             \tnota p1\n\
             \tnota p2\n\
             \tnota p3\n\
             \tnota p4\n\
             }}\n"
        );
        let dump = dump_source(&source);
        assert!(!dump.is_empty(), "width {width}");
    }
}

#[test]
fn shift_left_with_literal_argument_and_literal_receiver_validates_all_widths() {
    for width in [
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
        "numerus",
        "modulus<i8>",
        "modulus<i16>",
        "modulus<i32>",
        "modulus<i64>",
        "modulus<u8>",
        "modulus<u16>",
        "modulus<u32>",
        "modulus<u64>",
    ] {
        let source = format!(
            "incipit {{\n\
             \tvaria {width} x ← 2\n\
             \tsit {width} s1 ← x.sinistrata(1)\n\
             \tsit {width} s2 ← 2.sinistrata(1)\n\
             \tx.sinistra(1)\n\
             \tnota s1\n\
             \tnota s2\n\
             \tnota x\n\
             }}\n"
        );
        let dump = dump_source(&source);
        assert!(!dump.is_empty(), "width {width}");
    }
}
