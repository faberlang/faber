//! K4: tensor elementwise lift. The value, element-store trap, NaN and
//! infinity, rank and both-sides-evaluated behavior lives in
//! `corpus/behavior/tensor-lift/`; what stays here is the fail-closed lane
//! the corpus cannot pin.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, run_source};

#[test]
fn tensor_times_tensor_is_still_rejected_without_a_hint() {
    // K10 owns this decision; K4 pins the status quo.
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let source = "incipit {
sit tensor<f32, [2]> a ← [1.0, 2.0] ↦ tensor<f32, [2]>
sit tensor<f32, [2]> r ← a * a
nota r.planata()
}\n";
    let mut host = BufferHost::default();
    let result = run_source(&session, "lift.fab", source, &mut host);
    assert!(result.is_err(), "tensor * tensor must stay rejected");
}
