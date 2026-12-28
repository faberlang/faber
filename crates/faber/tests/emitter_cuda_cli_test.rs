//! External CUDA dispatch prepares KIR from a CLI package without runtime operands.
#![cfg(all(unix, feature = "run", feature = "kir"))]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn cli_operand_emits_nvptx_kir_to_external_cuda() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("main.fab");
    fs::write(
        &entry,
        include_str!("../../radix-program/tests/fixtures/kir-cli-operand.fab"),
    )
    .unwrap();
    let plugin = dir.path().join("faber-emit-cuda");
    let schema = radix_kir::program_codec::SCHEMA_VERSION;
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{{\"protocol_version\":1,\"target\":\"cuda\",\"output_extension\":\"ptx\",\"input_tiers\":[{{\"tier\":\"kir\",\"schema_version\":{schema}}}],\"kir_target\":\"nvptx-sm80\"}}'\nelse\n  cat > \"$RECEIVED\"\n  printf 'cuda artifact\\n'\nfi\n"
    );
    fs::write(&plugin, script).unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let received = dir.path().join("received.fab");
    let path = std::env::join_paths([
        dir.path(),
        std::path::Path::new("/usr/bin"),
        std::path::Path::new("/bin"),
    ])
    .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["emit", "-t", "cuda"])
        .arg(&entry)
        .env("FABER_BARE_PLUGIN_DIR", dir.path())
        .env("HOME", dir.path())
        .env("PATH", path)
        .env("RECEIVED", &received)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout, b"cuda artifact\n");
    let text = fs::read_to_string(received).unwrap();
    let split = radix::module::driver::split_frontmatter(&text).unwrap();
    let programs =
        radix_kir::program_codec::decode_programs(split.kir_section().unwrap().content).unwrap();
    assert!(!programs.is_empty());
    assert!(
        programs
            .iter()
            .all(|(_, target)| target.id.0 == "nvptx-sm80")
    );
    assert!(
        programs
            .iter()
            .any(|(program, _)| !program.stages.is_empty())
    );
}
