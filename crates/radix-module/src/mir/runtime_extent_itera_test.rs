//! Loops over tensors read their bounds from the carrier at run time.
//!
//! The run-time behavior (a run-time `int`, a `size` generic or a `mut`
//! parameter walking the same loop as a literal-shape tensor) lives in
//! `corpus/behavior/runtime-extent-itera/`. What stays here is the lowering
//! fact it rests on: a literal extent folds to a constant bound with no
//! carrier read, and a run-time extent reads `tensor_shape`.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::mir::{MirLoweringOptions, dump_program, lower_analyzed_unit};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

/// Corpus-style English source: the TOML head selects the code locale.
fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn dump(source: &str) -> String {
    let source = english(source);
    let unit = analyze_source(&session(), "runtime-extent-itera.fab", &source, AnalyzeRequest::default())
        .expect("runtime-extent itera source analyzes");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|error| panic!("runtime-extent itera must lower: {error:?}"));
    dump_program(lowered.validated.program())
}

#[test]
fn literal_extent_loop_keeps_literal_bounds_and_runtime_extent_reads_the_carrier() {
    let literal = dump(
        r"
main {
    let tf32[2, 3] a ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ tf32[2, 3]
    mut int acc ← 0
    for from a at [i, j] let c { acc ← acc + i * 10 + j }
    print acc
}
",
    );
    assert!(
        !literal.contains("tensor_shape"),
        "a literal extent folds to a constant bound with no carrier read: {literal}"
    );

    let runtime = dump(
        r"
fn rt(int v) → int { return v }
main {
    let int n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, size n] a ← flat ↦ tf32[2, size n]
    mut int acc ← 0
    for from a at [i, j] let c { acc ← acc + i * 10 + j }
    print acc
}
",
    );
    assert!(
        runtime.contains("tensor_shape"),
        "a runtime extent is read from the carrier shape: {runtime}"
    );
}

#[test]
fn mixed_literal_and_runtime_extent_loop_validates_index_list() {
    let source = r"
fn rt(int v) → int { return v }
main {
    let int n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    let tf32[2, size n] a ← flat ↦ tensor<f32, [2, size n]>
    mut f32 total ← 0.0
    mut int coordinates ← 0
    for from a at [i, j] let c {
        total ← total + c
        coordinates ← coordinates + i * 10 + j
    }
    print total
    print coordinates
}
";
    let dumped = dump(source);
    assert!(dumped.contains("tensor_get"), "mixed shaped loop emits tensor_get: {dumped}");
}

#[test]
fn host_runtime_coordinate_conversions_validate_in_mir() {
    let source = r"
fn rt(int v) → int { return v }
main {
    let int n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0]
    let tf32[size n] a ← flat ↦ tensor<f32, [size n]>
    mut f32 total ← 0.0
    for from a at [j] let c {
        total ← total + (j ↦ f32) + c
    }
    print total
}
";
    let dumped = dump(source);
    assert!(dumped.contains("convert"), "host coordinate conversions emit convert: {dumped}");
}

#[test]
fn host_coordinate_conversions_validate_in_mir() {
    let source = r"
fn rt(int v) → int { return v }

fn sum_generic<float F, unsigned U, size N>(tensor<F, [N]> src) → F {
    mut F acc ← 0.0
    for from src at [j] let c {
        let U p ← j
        acc ← acc + (j ↦ F) + (p ↦ F) + c
    }
    return acc
}

main {
    let int n ← rt(3)
    let list<f32> flat ← [1.0, 2.0, 3.0]
    let tf32[size n] a ← flat ↦ tensor<f32, [size n]>
    mut f32 s32 ← 0.0
    mut f64 s64 ← 0.0
    for from a at [j] let c {
        s32 ← s32 + (j ↦ f32) + c
        s64 ← s64 + (j ↦ f64)
    }
    let f32 g32 ← sum_generic<f32, u32, size n>(a)
    print s32
    print s64
    print g32
}
";
    let dumped = dump(source);
    assert!(dumped.contains("convert"), "host coordinate conversions emit convert: {dumped}");
}
