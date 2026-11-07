use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

const SLOT_LIFT: &str = r#"+++
locale = "en"
+++
fn make<size H, size W>() → tf32[H, W] {
    let list<f32> zeros ← [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    let tf32[H, W] out ← zeros ↦ tf32[H, W]
    return out
}
main {
    mut int w ← 4
    let tf32[3, 4] a ← make<size 3, size w>()
    print a.shape().get(0)
    print a.shape().get(1)
}
"#;

const PIN: &str = r#"+++
locale = "en"
+++
fn load(textus path) → tf32[_, _] {
    let tf32[2, 3] t ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ tf32[2, 3]
    return t
}
main {
    let size H ← 2
    let size W ← 3
    let tf32[H, W] elev ← load("x")
    print elev.shape().get(0)
    print elev.shape().get(1)
}
"#;

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

// Known gap (Z2-MIR residual): a spelled runtime lift in the call slot
// (`make<size 3, size w>()`) has no caller->callee channel for its value — the
// callee's size param needs a synthetic scalar argument (or equivalent
// operand-backed passing) for pure creators with no tensor argument to
// carry the witness. Check-level binding, the bare-name did-you-mean, the
// pin store, and literal creators all run; these two oracles persist for
// the successor unit.
#[ignore = "runtime size-param passing for pure creators is unimplemented"]
#[test]
fn slot_pin_call_slot_runtime_lift_runs() {
    let mut host = BufferHost::default();
    run_source(&session(), "slot-lift.fab", SLOT_LIFT, &mut host).expect("runtime call-slot lift runs");
    assert_eq!(host.stdout_lines, ["3", "4"]);
}

// Known gap (Z2-MIR residual, sibling of the call-slot pair above): the pin
// store's run-level acceptance needs destination-validation relaxation that
// consults the emitted runtime relation — type-level identity cannot
// discriminate (the destination's ScalarBinding term and the callee's
// FunctionParameterAxis term name the same extent through the call boundary;
// the matching-derived-witness contract correctly forbids accepting on
// runtime-shape alone). The check-level pin, the Store obligation record,
// and the emitted runtime check all land; this run oracle persists for the
// successor unit that gives validate_optional_destination
// relation-coverage semantics.
#[ignore = "pin store run-level blocked on relation-coverage destination validation"]
#[test]
fn slot_pin_opaque_return_store_runs() {
    let mut host = BufferHost::default();
    run_source(&session(), "pin.fab", PIN, &mut host).expect("opaque return pins at declaration store");
    assert_eq!(host.stdout_lines, ["2", "3"]);
}

// Known gap (Z2-MIR residual): a spelled runtime lift in the call slot
// (`make<size 3, size w>()`) has no caller->callee channel for its value — the
// callee's size param needs a synthetic scalar argument (or equivalent
// operand-backed passing) for pure creators with no tensor argument to
// carry the witness. Check-level binding, the bare-name did-you-mean, the
// pin store, and literal creators all run; these two oracles persist for
// the successor unit.
#[ignore = "runtime size-param passing for pure creators is unimplemented"]
#[test]
fn slot_pin_negative_call_slot_lift_is_recoverable() {
    let source = SLOT_LIFT.replace("w ← 4", "w ← -1");
    let mut host = BufferHost::default();
    let error = run_source(&session(), "negative-slot-lift.fab", &source, &mut host).expect_err("negative lift fails");
    let RunSourceError::Stepper(errors) = error else {
        panic!("expected runner error: {error:?}")
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "size_lift_negative"),
        "{errors:?}"
    );
}

// ── size-type Z2 untested oracles (goal.md done-when 3, 4, 6) ─────────────
//
// The run-level companions of this module's check-level slot/pin oracles.
// They live here rather than in `runtime_shape_test.rs` because that module
// asserts analyze/dump facts only; these need the BufferHost runner.
// (The done-when-3 run oracle moved to
// `corpus/behavior/slot-lift/a-size-param-creator-returns-its-shaped-local/`.)

const AFFINE_RETURN: &str = r#"+++
locale = "en"
+++
fn make<size H, size W>() → tf32[H, W] {
    let tf32[H + 1, W] out ← tf32[H + 1, W] {}
    return out
}
main {
    do {
        let tf32[2, 3] a ← make<size 2, size 3>()
        print "returned"
    }
    catch err {
        print "caught"
    }
    print "after"
}
"#;

// Re-pinned under the strue/crea retirement: the zero-fill re-spells to the
// type-expression constructor, whose extent gate declines the affine `H + 1`
// term at check (`SEM008:constructor_affine_extent_unsupported`) — so the
// run-level return-boundary oracle this test used to carry is unreachable
// for this fixture until a construction spelling admits affine extents.
// Probed under the retired `seed.create` costume at `b81752184` (now
// unreachable): the literal-slot instance folded `H + 1` to 3 and `H` to 2,
// so MIR validation rejected the instance up front (`invalid MIR: return
// type mismatch`); the hole-annotation `from_flat` body fired
// `runner_tensor_shape_mismatch` (`3 != 2`) but escaped the catch — the
// callee's FunctionReturn guard emits inside the callee directly before
// `Return`, and the runner routes a `TensorShapeCheck` failure into a
// `TryCall` error block only when the guard is the last statement of the
// caller's TryCall block (`shape_guard_precedes_try_call`); a concrete
// destination at a hole-formal callee crashed lowering. The successor unit
// needs the return-boundary guard routable into the caller's fac/cape
// (sibling of the pin-store relation-coverage residual) plus an admitted
// affine-extent construction spelling.
#[test]
fn size_type_affine_return_zero_fill_declines_at_the_constructor_gate() {
    let mut host = BufferHost::default();
    let error = run_source(&session(), "affine-return.fab", AFFINE_RETURN, &mut host)
        .expect_err("the affine zero-fill must decline at the constructor extent gate");
    let RunSourceError::Frontend(errors) = error else {
        panic!("expected a check-level decline: {error:?}")
    };
    assert!(
        errors
            .iter()
            .any(|diag| diag.code == Some("SEM008") && diag.issue() == Some("constructor_affine_extent_unsupported")),
        "expected the named affine constructor decline, got: {errors:?}"
    );
}
