//! Need, unit 7: the rank-1 tensor bracket range (`t[1 ‥ 4]`)
//! lowers to the `TensorSliceNd` collection op and runs on the MIR runner.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, run_source};

/// Corpus-style English source: the TOML head selects the code locale.
fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

fn ok(body: &str) -> Vec<String> {
    let source = english(&format!("main {{\n{body}\n}}\n"));
    let mut host = BufferHost::default();
    match run_source(&session(), "tensor-bracket-range.fab", &source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(other) => panic!("{body}: {other:?}"),
    }
}

const V: &str = "let vector<f32, size 4> v ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>";

#[test]
fn vector_bracket_range_slice_runs() {
    // WHY: a register vector slice keeps the vector family, so lowering builds
    // a fresh vector from the kept lanes instead of reading one lane.
    let body = format!(
        "{V}\n\
         let vector<f32, size 2> w ← v[1 ‥ 3]\n\
         print w[0]\n\
         print w[1]"
    );
    assert_eq!(ok(&body), ["2.0", "3.0"]);
}

#[test]
fn vector_bracket_range_step_slice_runs() {
    let body = format!(
        "{V}\n\
         let vector<f32, size 2> w ← v[0 ‥ 4 step 2]\n\
         print w[0]\n\
         print w[1]"
    );
    assert_eq!(ok(&body), ["1.0", "3.0"]);
}

#[test]
fn tensor_slice_legal_empty_full_and_stepped_windows_are_unchanged() {
    let body = "let tf32[2] grid ← [10.0, 20.0] ↦ tf32[2]\n\
                print grid.slice(2, 2).flatten()\n\
                print grid.slice(0, 2).flatten()\n\
                print grid.slice(0, 2, 2).flatten()\n\
                let int start ← 1\n\
                let int end ← 2\n\
                do { print grid.slice(start, end).flatten() } catch err { print err }";
    assert_eq!(ok(body), ["[]", "[10.0, 20.0]", "[10.0]", "[20.0]"]);
}
