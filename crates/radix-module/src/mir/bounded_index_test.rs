//! A policy-wrapped integer index is an integer index. The checker admits
//! `wrapping<W>` / `saturating<W>` scalars wherever it admits an integer
//! (`TypeChecker::is_integer`), and CLIF lowering reads them through
//! `integer_index_for_operand`, so the MIR index check must admit the same
//! carriers instead of failing after the frontend accepted the source.

use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::mir::dump_analyzed_unit;

fn session() -> Session {
    Session::new(Config::default().with_latin_locale())
}

const WRAPPING_INDEX_SOURCE: &str = r##"+++
locale = "en"
+++
class Lut {
    const list<f32, size 16> TABLE = [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
        8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0
    ]
}

fn pick(u32 lane) → f32 {
    let wrapping<i32> index ← (lane ∧ 15) ↦ wrapping<i32>
    return Lut.TABLE[index]
}

main {
    print pick(14)
}"##;

#[test]
fn wrapping_index_into_a_const_bounded_list_lowers_and_validates() {
    let unit = analyze_source(
        &session(),
        "bounded-wrapping-index.fab",
        WRAPPING_INDEX_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("the wrapping index source checks");

    dump_analyzed_unit(unit.application_view())
        .expect("a wrapping<i32> index into a bounded list lowers and validates");
}

const LANE_KERNEL_SOURCE: &str = r##"+++
locale = "en"
+++
class Lut {
    const list<f32, size 16> TABLE = [
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
        8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0
    ]
}

@ kernel
@ public
fn pick(u32 lane) → f32 {
    let wrapping<i32> index ← (lane ∧ 15) ↦ wrapping<i32>
    return Lut.TABLE[index]
}

main {
    print pick(14)
}"##;

#[test]
fn wrapping_index_in_a_lane_kernel_lowers_and_validates() {
    let unit = analyze_source(
        &session(),
        "bounded-wrapping-kernel-index.fab",
        LANE_KERNEL_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("the lane-kernel wrapping index source checks");

    dump_analyzed_unit(unit.application_view()).expect("a wrapping<i32> index in a lane kernel lowers and validates");
}
