use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const SLOT_LIFT: &str = r#"+++
locale = "en"
+++
fn make<size H, size W>() → tf32[H, W] {
    let list<f32> zeros ← [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    let tf32[H, W] out ← zeros ↦ tf32[H, W]
    return out
}
main {
    mut signed w ← 4
    let tf32[3, 4] a ← make<size 3, size w>()
    print a.shape().get(0)
    print a.shape().get(1)
}
"#;

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[ignore = "runtime size-param passing for pure creators is unimplemented"]
#[test]
fn slot_pin_negative_call_slot_lift_is_recoverable() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

    let source = SLOT_LIFT.replace("w ← 4", "w ← -1");
    let out = run_source_clif_jit(&ClifRunRequest::new("negative-slot-lift.fab", source));
    assert!(!out.compile_failed, "compile failed: {}", out.stderr);
    assert_ne!(out.exit_code, Some(0), "negative lift must fail");
}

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

#[test]
fn size_type_affine_return_zero_fill_declines_at_the_constructor_gate() {
    let errors = analyze_source(&session(), "affine-return.fab", AFFINE_RETURN, AnalyzeRequest::default())
        .err()
        .expect("the affine zero-fill must decline at the constructor extent gate");
    assert!(
        errors.iter().any(
            |diag| diag.diagnostic_id == Some(crate::diagnostics::DiagnosticId::ConstructorAffineExtentUnsupported)
        ),
        "expected the named affine constructor decline, got: {errors:?}"
    );
}
