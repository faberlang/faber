use std::process::Command;
#[test]
fn standalone_node_artifact_embeds_runtime() {
    let code = include_str!("portable/float-param-baseline.ts");
    let artifact = faber_emit_ts::node_artifact::build(code).unwrap();
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/node-artifact-test.mjs");
    std::fs::write(&path, artifact).unwrap();
    let out = Command::new("node").arg(path).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"1.5\n2.5\n");
    assert!(out.stderr.is_empty());
}
