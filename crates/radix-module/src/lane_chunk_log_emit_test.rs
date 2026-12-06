//! End-to-end Rust emission for chunk-owned lane write logs.

#[test]
fn own_coordinate_kernel_lane_launch_executes_chunk_log() {
    let source = r#"+++
locale = "en"
+++

@ public
kernel lane_increment(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    for from src at [i] thread lane let v {
        out[[i]] ← v + 1.0
    }
}

main {
    mut tensor<f32, [4]> out ← [0.0, 0.0, 0.0, 0.0] ↦ tensor<f32, [4]>
    let tensor<f32, [4]> src ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    lane_increment(src, mut out)
    print out
}
"#;
    let result = crate::program::compile_cli_source("lane-chunk-log", source, crate::codegen::Target::HirRust);
    for diagnostic in &result.diagnostics {
        assert!(!diagnostic.is_error(), "{diagnostic:?}");
    }
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };
    let binary = crate::backend_smoke::compile_emitted_rust_binary(&output.code, "lane-chunk-log");
    let run = std::process::Command::new(&binary)
        .output()
        .expect("run emitted Rust binary");
    assert!(
        run.status.success(),
        "emitted binary failed (exit {:?}): {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "[2.0, 3.0, 4.0, 5.0]\n");
}
