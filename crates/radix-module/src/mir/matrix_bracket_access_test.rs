//! Need, unit 4: matrix bracket sugar (`m[[r, c]]`) and the coordinate
//! methods (`accipe` / `apud` / `ponde`) lower through the tensor `TensorGet` /
//! `TensorSet` ops and run on the MIR runner. (The run rows moved to
//! `corpus/behavior/matrix-bracket-access/`; the analysis-rejection row stays.)

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

/// A `matrix<f32, [2, 2]>` built from its nested literal grid.
const GRID: &str = "varia matrix<f32, [2, 2]> grid ← [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f32, [2, 2]>";

fn session() -> Session {
    Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    )
}

fn wrap(body: &str) -> String {
    format!("incipit {{\n{body}\n}}\n")
}

#[test]
fn matrix_bracket_read_with_literal_out_of_range_coordinate_fails_analysis() {
    let session = session();
    let source = wrap(&format!("{GRID}\nnota grid[[2, 0]]"));
    let mut host = BufferHost::default();
    let Err(RunSourceError::Frontend(diagnostics)) = run_source(&session, "matrix-bracket.fab", &source, &mut host)
    else {
        panic!("a literal out-of-range coordinate read must fail analysis");
    };
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.issue() == Some("index_provably_out_of_bounds")),
        "{diagnostics:?}"
    );
}
