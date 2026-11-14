use super::tests::run_mir_for_faber;
use radix::module::driver::Config;
use radix::module::mir::BufferHost;
use std::fs;
use std::path::Path;

#[test]
fn package_mir_runner_loads_unreferenced_imported_conversation_recv() {
    let repro = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/simulations/h264-encoder/reference/seam-load-repro");
    let mut host = BufferHost::default();
    let result = run_mir_for_faber(&Config::default(), &repro, &mut host);

    assert!(
        result.is_ok(),
        "expected imported encode module with uncalled explicit recv to load, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["seam-load-repro loaded"]);
}

#[test]
fn package_mir_runner_encodes_native_conversation_byte_identically_to_serial() {
    let workspace = tempfile::tempdir().expect("create temporary h264 runner workspace");
    let package = workspace.path().join("packages/encoder");
    let source = package.join("src");
    let template = workspace.path().join("common/h264");
    fs::create_dir_all(&source).expect("create package source directory");
    fs::create_dir_all(&template).expect("create h264 template directory");

    let h264_source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/simulations/h264-encoder/src");
    for entry in fs::read_dir(&h264_source).expect("read h264 source directory") {
        let path = entry.expect("read h264 source entry").path();
        if path.extension().is_some_and(|extension| extension == "fab") {
            fs::copy(
                &path,
                template.join(path.file_name().expect("source filename")),
            )
            .expect("copy h264 source module");
        }
    }

    fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "h264-conversation-runner"
version = "0.1.0"
edition = "2026"

[paths]
source = "src"
entry = "main.fab"

[paths.templates]
h264 = "../../common/h264"

[locale]
locale = "en"
"#,
    )
    .expect("write temporary package manifest");
    fs::write(
        source.join("main.fab"),
        r#"
import from "§h264/clipgen" clipgen
import from "§h264/encode" encode
import from "§h264/serial" serial

main {
    let list<b8> input ← clipgen.make_clip(16, 16, 2, 20261030)
    let encode.Encoded concurrent ← encode.encode_frames(input, 16, 16, 2, 28, 4, false)
    let serial.SerialEncoded sequential ← serial.encode_serial_frames(input, 16, 16, 2, 28)
    print concurrent.stream ≡ sequential.stream
    print concurrent.reconstruction ≡ sequential.reconstruction
}
"#,
    )
    .expect("write native-versus-serial runner program");

    let mut host = BufferHost::default();
    let result = run_mir_for_faber(&Config::default(), &package, &mut host);
    assert!(
        result.is_ok(),
        "expected native encode_frames conversation to run on the MIR runner, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["true", "true"]);
}
