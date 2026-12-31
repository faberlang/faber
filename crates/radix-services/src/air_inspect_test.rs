//! End-to-end service tests for `air_output_for_source_with_config`.

use super::air_output_for_source;

#[test]
fn air_inspect_primal_only_module() {
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn scale_sum(tf32[2] x) → f32 {
    return (x + x).sum()
}

main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ out ← scale_sum(x)
}
"#;
    let output =
        air_output_for_source("primal.fab", source).expect("primal AIR inspection should succeed");
    assert!(output.contains("; primal graphs\n"), "{output}");
    assert!(output.contains("air fn scale_sum ("), "{output}");
    assert!(output.contains("tensor.summa("), "{output}");
    assert!(!output.contains("; backward companions"), "{output}");
    assert_eq!(
        output,
        air_output_for_source("primal.fab", source).expect("deterministic second run")
    );
}

#[test]
fn air_inspect_primal_and_backward_companion() {
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
@ faber backward "f_bwd"
fn f(tf32[2] x) → f32 {
    return x.sum()
}

main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ grads ← f_bwd(x, 1.0)
}
"#;
    let output = air_output_for_source("backward.fab", source)
        .expect("primal + backward AIR inspection should succeed");
    assert!(output.contains("; primal graphs\n"), "{output}");
    assert!(output.contains("air fn f ("), "{output}");
    assert!(output.contains("; backward companions\n"), "{output}");
    assert!(output.contains("air fn f_bwd ("), "{output}");
}

#[test]
fn air_inspect_interprocedural_callee_companion() {
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn helper(tf32[2] x) → tf32[2] {
    return x + x
}

@ faber { lane = "air" }
@ faber backward "loss_bwd"
fn loss(tf32[2] x) → f32 {
    return helper(x).sum()
}

main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ grads ← loss_bwd(x, 1.0)
}
"#;
    let output = air_output_for_source("callgraph.fab", source)
        .expect("interprocedural AIR inspection should succeed");
    assert!(output.contains("; primal graphs\n"), "{output}");
    assert!(output.contains("air fn helper ("), "{output}");
    assert!(output.contains("air fn loss ("), "{output}");
    assert!(output.contains("; backward companions\n"), "{output}");
    assert!(output.contains("air fn loss_bwd ("), "{output}");
    assert!(output.contains("; callee companions\n"), "{output}");
    assert!(output.contains("call helper ("), "{output}");
}

#[test]
fn air_inspect_forward_saved_companion() {
    let source = r#"+++
locale = "la"
+++
@ radix { lane = "air", backward = "loss_backward", forward_saved = "loss_forward_saved", saves_type = "LossSaves" }
functio loss(tf32[2] a, tf32[2] b) → fractus {
    sit tf32[2] ea ← a.exp()
    sit tf32[2] eb ← b.exp()
    redde (ea + eb).summa()
}

incipit {
    sit lista<f32> flat ← [0.5, 1.0]
    sit tf32[2] a ← flat ↦ tf32[2]
    sit tf32[2] b ← flat ↦ tf32[2]
    sit [staged, s] ← loss_forward_saved(a, b)
    sit _ grads ← loss_backward(a, b, s, 1.0)
}
"#;
    let output = air_output_for_source("saved.fab", source)
        .expect("forward_saved AIR inspection should succeed");
    assert!(output.contains("; primal graphs\n"), "{output}");
    assert!(output.contains("air fn loss ("), "{output}");
    assert!(output.contains("; backward companions\n"), "{output}");
    assert!(output.contains("air fn loss_backward ("), "{output}");
    assert!(output.contains("; forward-saved companions\n"), "{output}");
    assert!(output.contains("air fn loss_forward_saved ("), "{output}");
}

#[test]
fn air_inspect_without_air_functions_reports_empty() {
    let source = "+++\nlocale = \"en\"\n+++\nmain {\n    let signed n ← 42\n}\n";
    let output = air_output_for_source("plain.fab", source)
        .expect("module without AIR functions should succeed");
    assert_eq!(output, "no air functions\n");
}

#[test]
fn air_inspect_reports_analysis_error() {
    let source = r#"+++
locale = "en"
+++
@ faber { lane = "air" }
fn broken(tf32[2] x) → f32 {
    return unknown_ident
}
"#;
    let errors = air_output_for_source("broken.fab", source)
        .expect_err("undefined identifier must fail AIR inspection");
    assert!(!errors.is_empty(), "expected at least one error message");
}
