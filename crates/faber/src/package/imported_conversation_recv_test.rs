use super::tests::run_mir_for_faber;
use radix::module::driver::Config;
use radix::module::mir::BufferHost;
use std::fs;
use std::path::{Path, PathBuf};

fn create_worker_workspace(entry_fab: &str) -> (tempfile::TempDir, PathBuf) {
    let workspace = tempfile::tempdir().expect("create temporary conversation workspace");
    let package = workspace.path().join("packages/runner");
    let source = package.join("src");
    let template = workspace.path().join("common/worker");
    fs::create_dir_all(&source).expect("create package source directory");
    fs::create_dir_all(&template).expect("create worker template directory");

    fs::write(
        template.join("encode.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class BatchResult {
    let list<b8> stream
    let list<b8> reconstruction
}

fn to_byte(int value) → b8 {
    do {
        return (value ↦ u8) ↦ b8
    }
    catch err {
        panic "invalid worker byte"
    }
}

@ answer 'test:work'
fn work_job(list<int> job) → list<int> {
    mut list<int> reply ← []
    for from job let value {
        reply.append((value * 3 + 7) % 251)
    }
    return reply
}

@ public
fn run_batch(list<b8> input, int batch_size) → BatchResult ⇥ string {
    mut list<b8> stream ← empty
    mut list<b8> reconstruction ← empty
    mut int start ← 0
    for ∞ until start ≽ input.length() {
        let int end ← (start + batch_size).minimum(input.length())
        mut list<channel<list<int>, list<int>>> pending ← empty
        mut int i ← start
        for ∞ until i ≽ end {
            let int b0 ← (input[i] ↦ u8) ↦ int
            let int b1 ← (i + 1) % 251
            pending.append(call 'test:work' ([b0, b1]))
            i ← i + 1
        }
        for exclusive pending.length() let slot {
            let channel<list<int>, list<int>> item ← pending[slot]
            let frame<list<int>> ∪ none result ← item.receive<list<int>>().get()
            if result is none {
                panic "worker ended without a reply"
            }
            let list<int> reply ← result!.data
            stream.append(to_byte(reply[0]))
            reconstruction.append(to_byte(reply[1]))
        }
        start ← end
    }
    return BatchResult { stream = stream, reconstruction = reconstruction }
}
"#,
    )
    .expect("write worker encode module");

    fs::write(
        template.join("serial.fab"),
        r#"+++ toml
locale = "en"

+++ faber
@ public
class SerialResult {
    let list<b8> stream
    let list<b8> reconstruction
}

fn to_byte(int value) → b8 {
    do {
        return (value ↦ u8) ↦ b8
    }
    catch err {
        panic "invalid serial byte"
    }
}

@ public
fn run_serial(list<b8> input) → SerialResult {
    mut list<b8> stream ← empty
    mut list<b8> reconstruction ← empty
    for exclusive input.length() let i {
        let int b0 ← (input[i] ↦ u8) ↦ int
        let int b1 ← (i + 1) % 251
        stream.append(to_byte((b0 * 3 + 7) % 251))
        reconstruction.append(to_byte((b1 * 3 + 7) % 251))
    }
    return SerialResult { stream = stream, reconstruction = reconstruction }
}
"#,
    )
    .expect("write worker serial module");

    fs::write(
        package.join("faber.toml"),
        r#"[package]
name = "conversation-runner"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[paths.templates]
worker = "../../common/worker"

[locale]
locale = "en"
"#,
    )
    .expect("write temporary package manifest");
    fs::write(source.join("main.fab"), entry_fab).expect("write runner entry");
    (workspace, package)
}

#[test]
fn package_mir_runner_loads_unreferenced_imported_conversation_recv() {
    let (_workspace, repro) = create_worker_workspace(
        r#"+++ toml
locale = "en"

+++ faber
import from "§worker/encode"

main {
    print "seam-load-repro loaded"
}
"#,
    );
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
    let (_workspace, package) = create_worker_workspace(
        r#"+++ toml
locale = "en"

+++ faber
import from "§worker/encode" encode
import from "§worker/serial" serial

main {
    let list<b8> input ← [(1 ↦ u8 ⊥ 0) ↦ b8, (2 ↦ u8 ⊥ 0) ↦ b8, (3 ↦ u8 ⊥ 0) ↦ b8, (4 ↦ u8 ⊥ 0) ↦ b8, (5 ↦ u8 ⊥ 0) ↦ b8]
    let encode.BatchResult concurrent ← encode.run_batch(input, 2)
    let serial.SerialResult sequential ← serial.run_serial(input)
    print concurrent.stream ≡ sequential.stream
    print concurrent.reconstruction ≡ sequential.reconstruction
}
"#,
    );

    let mut host = BufferHost::default();
    let result = run_mir_for_faber(&Config::default(), &package, &mut host);
    assert!(
        result.is_ok(),
        "expected native conversation to run on the MIR runner, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["true", "true"]);
}

// Snapshot of corpus/simulations/h264-encoder/src, kept independent of the
// simulation's migration so imported conversation execution remains covered.
fn create_h264_workspace() -> (tempfile::TempDir, PathBuf) {
    let (workspace, package) = create_worker_workspace(
        r#"+++ toml
locale = "en"

+++ faber
import from "§worker/clipgen"
import from "§worker/encode"
import from "§worker/serial"

main {
    for from [16, 32] let side {
        let list<b8> clip ← clipgen.make_clip(side, side, 2, 20261030)
        let serial.SerialEncoded sequential ← serial.encode_serial_frames(clip, side, side, 2, 28)
        print sequential.stream.length() ≻ 0
        print sequential.reconstruction.length() ≡ side * side * 3

        for from [1, 4] let workers {
            let encode.Encoded concurrent ← encode.encode_frames(clip, side, side, 2, 28, workers, false)
            print concurrent.stream ≡ sequential.stream
            print concurrent.reconstruction ≡ sequential.reconstruction
        }
    }
}
"#,
    );
    let template = workspace.path().join("common/worker");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/h264-encoder");
    for name in [
        "bits",
        "cavlc",
        "clipgen",
        "encode",
        "inter",
        "intra",
        "serial",
        "transform",
    ] {
        let file = format!("{name}.fab");
        fs::copy(fixture.join(&file), template.join(&file)).expect("copy H.264 fixture module");
    }
    (workspace, package)
}

#[test]
fn package_mir_runner_h264_native_conversation_byte_identically_to_serial() {
    let (_workspace, package) = create_h264_workspace();
    let mut host = BufferHost::default();
    let result = run_mir_for_faber(&Config::default(), &package, &mut host);
    assert!(
        result.is_ok(),
        "expected imported H.264 encoder to run, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    assert_eq!(host.stdout_lines, vec!["true"; 12]);
}
