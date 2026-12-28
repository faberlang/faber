//! End-to-end mock-plugin proof for `--with-tests` CLI dispatch, input/output negotiation,
//! cache partitioning, transactional publication, and rollback (`#829`).

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use faber_cli::emitter_protocol::HIR_SCHEMA;

const COMPANION_TARGET: &str = "mockcomp";
const INLINE_TARGET: &str = "mockinline";
const NO_TEST_TARGET: &str = "mocknotest";

fn faber_bin() -> &'static str {
    env!("CARGO_BIN_EXE_faber-bare")
}

fn fixture_root(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/test-emission")
        .join(name)
}

fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).unwrap();
    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).unwrap();
    path
}

fn mock_plugin_script() -> String {
    r##"#!/usr/bin/env python3
import hashlib
import json
import os
import sys

def main():
    args = sys.argv[1:]
    if not args:
        sys.stderr.write("missing verb\n")
        return 64
    verb = args[0]
    caps_path = os.environ["MOCK_CAPS_PATH"]
    with open(caps_path, "r", encoding="utf-8") as fh:
        caps = json.load(fh)
    if verb == "capabilities":
        sys.stdout.write(json.dumps(caps))
        return 0

    with_tests = "--with-tests" in args
    transport_dir = None
    for item in args[1:]:
        if not item.startswith("-"):
            transport_dir = item
            break

    log_path = os.environ.get("MOCK_LOG_PATH")
    envelope = None
    unit_docs = {}
    if transport_dir is not None:
        pkg_path = os.path.join(transport_dir, "package.json")
        with open(pkg_path, "r", encoding="utf-8") as fh:
            envelope = json.load(fh)
        for mod in envelope["modules"]:
            doc_path = os.path.join(transport_dir, mod["document"])
            with open(doc_path, "r", encoding="utf-8") as fh:
                unit_docs[mod["source"]] = fh.read()
    else:
        stdin_text = sys.stdin.read()
        unit_docs["__stdin__"] = stdin_text

    if log_path:
        with open(log_path, "a", encoding="utf-8") as fh:
            record = {
                "target": caps["target"],
                "argv": args,
                "verb": verb,
                "with_tests": with_tests,
                "envelope": envelope,
            }
            fh.write(json.dumps(record) + "\n")

    ext = caps["output_extension"]
    target = caps["target"]

    if verb == "build-files":
        if os.environ.get("MOCK_FAIL_MIDWAY") == "1":
            bundle = {
                "entry": "main." + ext,
                "files": [
                    {"path": "main." + ext, "text": "partial\n"},
                    {"path": "rollback_conflict", "text": "file-blocking-dir\n"},
                    {"path": "rollback_conflict/boom." + ext, "text": "boom\n"},
                ],
            }
            sys.stdout.write(json.dumps(bundle))
            return 0

        files = []
        entry = None
        if envelope is not None:
            for mod in envelope["modules"]:
                src = mod["source"]
                kind = mod.get("kind", "module")
                doc = unit_docs[src]
                digest = hashlib.sha256(doc.encode("utf-8")).hexdigest()
                if kind == "module":
                    stem = src[:-4] if src.endswith(".fab") else src
                    out_path = stem + "." + ext
                    if envelope.get("entry") == src:
                        entry = out_path
                    files.append({
                        "path": out_path,
                        "text": f"# module {src} sha256={digest}\n",
                    })
                elif with_tests:
                    stem = src
                    for suffix in (".__test__.fab", ".fab", ".proba"):
                        if stem.endswith(suffix):
                            stem = stem[:-len(suffix)]
                            break
                    out_path = f"{stem}.test.{ext}"
                    files.append({
                        "path": out_path,
                        "text": f"# test {src} kind={kind} sha256={digest}\n{doc[:0]}",
                    })
            if with_tests and caps.get("test_emission", {}).get("manifest_filenames"):
                manifest_name = caps["test_emission"]["manifest_filenames"][0]
                tf = envelope.get("test_focus") or {}
                files.append({
                    "path": manifest_name,
                    "text": f"[mock]\ntarget = \"{target}\"\ntotal_cases = {tf.get('total_cases', 0)}\n",
                })
        bundle = {"entry": entry, "files": files}
        sys.stdout.write(json.dumps(bundle))
        return 0

    # Inline single-artifact output (emit / build verb).
    parts = [f"// target={target} with_tests={str(with_tests).lower()}"]
    if envelope is not None:
        for mod in envelope["modules"]:
            src = mod["source"]
            kind = mod.get("kind", "module")
            digest = hashlib.sha256(unit_docs[src].encode("utf-8")).hexdigest()
            parts.append(f"// unit={src} kind={kind} owner={mod.get('owner')} sha256={digest}")
    else:
        digest = hashlib.sha256(unit_docs["__stdin__"].encode("utf-8")).hexdigest()
        parts.append(f"// unit=__stdin__ sha256={digest}")
    sys.stdout.write("\n".join(parts) + "\n")
    return 0

if __name__ == "__main__":
    sys.exit(main())
"##
    .to_owned()
}

struct MockEnv {
    _root: tempfile::TempDir,
    bin_dir: PathBuf,
    home_dir: PathBuf,
    log_path: PathBuf,
    caps_paths: BTreeMap<String, PathBuf>,
}

impl MockEnv {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let bin_dir = root.path().join("bin");
        let home_dir = root.path().join("home");
        let caps_dir = root.path().join("caps");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::create_dir_all(&home_dir).unwrap();
        fs::create_dir_all(&caps_dir).unwrap();
        let log_path = root.path().join("invocations.jsonl");

        let script = mock_plugin_script();
        let mut caps_paths = BTreeMap::new();

        let companion_caps = serde_json::json!({
            "protocol_version": 1,
            "target": COMPANION_TARGET,
            "description": "Mock companion test emitter",
            "output_extension": "py",
            "library_output_extension": "py",
            "supports_package": true,
            "supports_rational": true,
            "supports_build": true,
            "distinct_build_verb": true,
            "package_files_v1": true,
            "input_tiers": [{"tier": "hir", "schema_version": HIR_SCHEMA}],
            "test_emission": {
                "version": 1,
                "supported": true,
                "layouts": ["companion"],
                "supports_entryless_library": true,
                "supports_test_only_inputs": true,
                "manifest_filenames": ["Cargo.toml", "rollback_conflict"]
            }
        });
        let inline_caps = serde_json::json!({
            "protocol_version": 1,
            "target": INLINE_TARGET,
            "description": "Mock inline test emitter",
            "output_extension": "rs",
            "library_output_extension": "rs",
            "supports_package": true,
            "supports_rational": true,
            "supports_build": true,
            "distinct_build_verb": true,
            "package_files_v1": true,
            "input_tiers": [{"tier": "hir", "schema_version": HIR_SCHEMA}],
            "test_emission": {
                "version": 1,
                "supported": true,
                "layouts": ["inline"],
                "supports_entryless_library": true,
                "supports_test_only_inputs": true,
                "manifest_filenames": ["Cargo.toml"]
            }
        });
        let no_test_caps = serde_json::json!({
            "protocol_version": 1,
            "target": NO_TEST_TARGET,
            "description": "Mock emitter without test_emission",
            "output_extension": "txt",
            "supports_package": true,
            "supports_rational": true,
            "supports_build": true,
            "distinct_build_verb": true,
            "package_files_v1": true,
            "input_tiers": [{"tier": "hir", "schema_version": HIR_SCHEMA}]
        });

        for (target, caps) in [
            (COMPANION_TARGET, companion_caps),
            (INLINE_TARGET, inline_caps),
            (NO_TEST_TARGET, no_test_caps),
        ] {
            let caps_path = caps_dir.join(format!("{target}.json"));
            fs::write(&caps_path, serde_json::to_string_pretty(&caps).unwrap()).unwrap();
            let wrapper = format!(
                "#!/bin/sh\nMOCK_CAPS_PATH='{}' exec '{}' \"$@\"\n",
                caps_path.display(),
                bin_dir.join("mock_impl.py").display()
            );
            write_executable(&bin_dir, &format!("faber-emit-{target}"), &wrapper);
            caps_paths.insert(target.to_owned(), caps_path);
        }
        write_executable(&bin_dir, "mock_impl.py", &script);

        Self {
            _root: root,
            bin_dir,
            home_dir,
            log_path,
            caps_paths,
        }
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(faber_bin());
        let old_path = std::env::var_os("PATH").unwrap_or_default();
        let mut paths = vec![self.bin_dir.clone()];
        paths.extend(std::env::split_paths(&old_path));
        let joined = std::env::join_paths(paths).unwrap();
        cmd.env("PATH", joined)
            .env("HOME", &self.home_dir)
            .env("MOCK_LOG_PATH", &self.log_path)
            .env_remove("MOCK_FAIL_MIDWAY");
        let _ = &self.caps_paths;
        cmd
    }

    fn invocations(&self) -> Vec<serde_json::Value> {
        let Ok(text) = fs::read_to_string(&self.log_path) else {
            return Vec::new();
        };
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn clear_log(&self) {
        let _ = fs::remove_file(&self.log_path);
    }
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut map = BTreeMap::new();
    collect_tree(root, root, &mut map);
    map
}

fn collect_tree(base: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_tree(base, &path, out);
        } else {
            let rel = path
                .strip_prefix(base)
                .unwrap()
                .components()
                .map(|c| c.as_os_str().to_str().unwrap())
                .collect::<Vec<_>>()
                .join("/");
            out.insert(rel, fs::read(&path).unwrap());
        }
    }
}

fn run_ok(cmd: &mut Command) -> Output {
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "expected success, got {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn write_dual_package(root: &Path, test_marker: &str) {
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        root.join("src/main.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn double(signed x) → signed {{\n    return x * 2\n}}\n\nmain {{\n    let signed y ← double(2)\n    assert y ≡ 4\n}}\n\n+++ faber test\ndescribe \"double\" {{\n    test \"{test_marker}\" {{\n        assert double(3) ≡ 6\n    }}\n}}\n"
        ),
    )
    .unwrap();
}

#[test]
fn off_on_off_transitions_match_cold_and_warm_and_clean_stale_companions() {
    let env = MockEnv::new();
    let work = tempfile::tempdir().unwrap();
    let pkg = work.path().join("pkg");
    write_dual_package(&pkg, "case_v1");

    // Cold off -> on -> off sequence.
    let cold_out = work.path().join("cold-out");
    fs::create_dir_all(&cold_out).unwrap();
    fs::write(cold_out.join("README.toml"), "unrelated-keep\n").unwrap();

    run_ok(
        env.command()
            .args([
                "build",
                "-t",
                COMPANION_TARGET,
                "--no-ir-cache",
                "--out-dir",
            ])
            .arg(&cold_out)
            .arg(&pkg),
    );
    let cold_off_1 = snapshot_tree(&cold_out);
    assert!(cold_off_1.contains_key("src/main.py"));
    assert!(!cold_off_1.contains_key("src/main.test.py"));
    assert!(!cold_off_1.contains_key("Cargo.toml"));
    assert_eq!(cold_off_1["README.toml"], b"unrelated-keep\n");

    run_ok(
        env.command()
            .args([
                "build",
                "-t",
                COMPANION_TARGET,
                "--with-tests",
                "--no-ir-cache",
                "--out-dir",
            ])
            .arg(&cold_out)
            .arg(&pkg),
    );
    let cold_on = snapshot_tree(&cold_out);
    assert!(cold_on.contains_key("src/main.py"));
    assert!(cold_on.contains_key("src/main.test.py"));
    assert!(cold_on.contains_key("Cargo.toml"));
    assert_eq!(cold_on["README.toml"], b"unrelated-keep\n");

    run_ok(
        env.command()
            .args([
                "build",
                "-t",
                COMPANION_TARGET,
                "--no-ir-cache",
                "--out-dir",
            ])
            .arg(&cold_out)
            .arg(&pkg),
    );
    let cold_off_2 = snapshot_tree(&cold_out);
    assert_eq!(
        cold_off_2, cold_off_1,
        "on -> off must remove stale companion test files and manifest cleanly"
    );

    // Warm off -> on -> off sequence with IR cache enabled.
    let warm_out = work.path().join("warm-out");
    fs::create_dir_all(&warm_out).unwrap();
    fs::write(warm_out.join("README.toml"), "unrelated-keep\n").unwrap();

    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--out-dir"])
            .arg(&warm_out)
            .arg(&pkg),
    );
    assert_eq!(snapshot_tree(&warm_out), cold_off_1);

    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&warm_out)
            .arg(&pkg),
    );
    let warm_on = snapshot_tree(&warm_out);
    assert_eq!(warm_on, cold_on);

    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--out-dir"])
            .arg(&warm_out)
            .arg(&pkg),
    );
    let warm_off_2 = snapshot_tree(&warm_out);
    assert_eq!(warm_off_2, cold_off_1);
}

#[test]
fn test_only_edit_updates_emitted_test_without_stale_artifacts() {
    let env = MockEnv::new();
    let work = tempfile::tempdir().unwrap();
    let pkg = work.path().join("pkg");
    let out = work.path().join("out");
    write_dual_package(&pkg, "case_alpha_v1");

    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&out)
            .arg(&pkg),
    );
    let first_tree = snapshot_tree(&out);
    let first_test = String::from_utf8(first_tree["src/main.test.py"].clone()).unwrap();

    // Modify ONLY the +++ faber test section.
    write_dual_package(&pkg, "case_alpha_v2_updated");
    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&out)
            .arg(&pkg),
    );
    let second_tree = snapshot_tree(&out);
    let second_test = String::from_utf8(second_tree["src/main.test.py"].clone()).unwrap();
    assert_ne!(
        first_test, second_test,
        "test-only edit must regenerate test artifact with updated digest"
    );
    assert_eq!(
        first_tree.keys().collect::<Vec<_>>(),
        second_tree.keys().collect::<Vec<_>>(),
        "test-only edit must not leave stale artifacts behind"
    );
}

#[test]
fn refuses_unrelated_manifest_overwrite_and_rolls_back_on_publish_failure() {
    let env = MockEnv::new();
    let work = tempfile::tempdir().unwrap();
    let pkg = work.path().join("pkg");
    write_dual_package(&pkg, "case_v1");

    // 1. Pre-existing unrelated Cargo.toml must block publish completely.
    let guarded = work.path().join("guarded");
    fs::create_dir_all(&guarded).unwrap();
    fs::write(guarded.join("Cargo.toml"), "hand-authored\n").unwrap();
    let blocked = env
        .command()
        .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
        .arg(&guarded)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!blocked.status.success());
    assert_eq!(
        fs::read_to_string(guarded.join("Cargo.toml")).unwrap(),
        "hand-authored\n"
    );
    assert!(!guarded.join("src/main.py").exists());
    assert!(!guarded.join("src/main.test.py").exists());

    // 2. Simulated midway publish failure must roll back all prior owned files and index.
    let rollback_out = work.path().join("rollback");
    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&rollback_out)
            .arg(&pkg),
    );
    let before = snapshot_tree(&rollback_out);

    let failed = env
        .command()
        .env("MOCK_FAIL_MIDWAY", "1")
        .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
        .arg(&rollback_out)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    let after = snapshot_tree(&rollback_out);
    assert_eq!(
        after, before,
        "midway publish failure must restore exact previous output tree"
    );
}

#[test]
fn refuses_unsupported_plugin_conflicting_destinations_and_builtin_with_tests() {
    let env = MockEnv::new();
    let work = tempfile::tempdir().unwrap();
    let pkg = work.path().join("pkg");
    let out = work.path().join("out");
    write_dual_package(&pkg, "case_v1");

    // Plugin lacking test_emission.
    let denied_build = env
        .command()
        .args(["build", "-t", NO_TEST_TARGET, "--with-tests", "--out-dir"])
        .arg(&out)
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(denied_build.status.code(), Some(69));
    assert!(!out.exists());

    let denied_emit = env
        .command()
        .args(["emit", "-t", NO_TEST_TARGET, "--with-tests"])
        .arg(pkg.join("src/main.fab"))
        .output()
        .unwrap();
    assert_eq!(denied_emit.status.code(), Some(69));

    // Conflicting -o and --out-dir on faber emit.
    let single_file = work.path().join("single.rs");
    let conflict = env
        .command()
        .args(["emit", "-t", INLINE_TARGET, "--with-tests", "-o"])
        .arg(&single_file)
        .arg("--out-dir")
        .arg(&out)
        .arg(pkg.join("src/main.fab"))
        .output()
        .unwrap();
    assert_eq!(conflict.status.code(), Some(64));
    assert!(!single_file.exists());
    assert!(!out.exists());

    // Companion plugin rejects stdout and -o without --out-dir.
    let comp_stdout = env
        .command()
        .args(["emit", "-t", COMPANION_TARGET, "--with-tests"])
        .arg(pkg.join("src/main.fab"))
        .output()
        .unwrap();
    assert_eq!(comp_stdout.status.code(), Some(64));

    let comp_file = env
        .command()
        .args(["emit", "-t", COMPANION_TARGET, "--with-tests", "-o"])
        .arg(&single_file)
        .arg(pkg.join("src/main.fab"))
        .output()
        .unwrap();
    assert_eq!(comp_file.status.code(), Some(64));
    assert!(!single_file.exists());

    // Builtin targets refuse --with-tests.
    let clif_denied = env
        .command()
        .args(["build", "-t", "clif", "--with-tests", "--out-dir"])
        .arg(&out)
        .arg(&pkg)
        .output()
        .unwrap();
    assert_eq!(clif_denied.status.code(), Some(64));
    assert!(!out.exists());

    let hir_denied = env
        .command()
        .args(["emit", "-t", "hir", "--with-tests"])
        .arg(pkg.join("src/main.fab"))
        .output()
        .unwrap();
    assert_eq!(hir_denied.status.code(), Some(64));
}

#[test]
fn paired_single_file_negotiates_envelope_input_and_output_destination_separately() {
    let env = MockEnv::new();
    let work = tempfile::tempdir().unwrap();
    let file = work.path().join("math.fab");
    fs::write(
        &file,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn add(signed a, signed b) → signed {\n    return a + b\n}\n\nmain {\n    let signed y ← add(1, 2)\n    assert y ≡ 3\n}\n\n+++ faber test\ndescribe \"add\" {\n    test \"sums\" {\n        assert add(2, 3) ≡ 5\n    }\n}\n",
    )
    .unwrap();

    // 1. Inline emit to stdout STILL uses package envelope on input (2 units).
    env.clear_log();
    let inline_stdout = run_ok(
        env.command()
            .args(["emit", "-t", INLINE_TARGET, "--with-tests"])
            .arg(&file),
    );
    let text = String::from_utf8(inline_stdout.stdout).unwrap();
    assert!(text.contains("with_tests=true"));
    assert!(text.contains("kind=module"));
    assert!(text.contains("kind=test_section"));
    assert!(text.contains("owner=math.fab"));
    let logs = env.invocations();
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0]["verb"], "emit");
    assert_eq!(logs[0]["with_tests"], true);
    let modules = logs[0]["envelope"]["modules"].as_array().unwrap();
    assert_eq!(modules.len(), 2);
    let env_text = serde_json::to_string(&logs[0]["envelope"]).unwrap();
    assert!(
        !env_text.contains("::test"),
        "transport envelope must never contain ::test"
    );

    // 2. Inline emit to -o single file succeeds.
    let single_out = work.path().join("math.rs");
    run_ok(
        env.command()
            .args(["emit", "-t", INLINE_TARGET, "--with-tests", "-o"])
            .arg(&single_out)
            .arg(&file),
    );
    assert!(
        fs::read_to_string(&single_out)
            .unwrap()
            .contains("kind=test_section")
    );

    // 3. Companion emit with --out-dir succeeds and cleans up on subsequent off emit.
    let comp_out = work.path().join("comp-out");
    run_ok(
        env.command()
            .args(["emit", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&comp_out)
            .arg(&file),
    );
    assert!(comp_out.join("math.py").is_file());
    assert!(comp_out.join("math.test.py").is_file());
    assert!(comp_out.join("Cargo.toml").is_file());

    run_ok(
        env.command()
            .args(["emit", "-t", COMPANION_TARGET, "--out-dir"])
            .arg(&comp_out)
            .arg(&file),
    );
    assert!(comp_out.join("math.py").is_file());
    assert!(!comp_out.join("math.test.py").exists());
    assert!(!comp_out.join("Cargo.toml").exists());
}

#[test]
fn entryless_library_and_test_only_inputs_publish_without_entry() {
    let env = MockEnv::new();
    let work = tempfile::tempdir().unwrap();
    let core_pkg = fixture_root("core-discovery");

    // Entryless lib package via `faber emit --library --with-tests --out-dir`.
    let lib_emit_out = work.path().join("lib-emit-out");
    run_ok(
        env.command()
            .args([
                "emit",
                "-t",
                COMPANION_TARGET,
                "--library",
                "--with-tests",
                "--out-dir",
            ])
            .arg(&lib_emit_out)
            .arg(&core_pkg),
    );
    assert!(lib_emit_out.join("src/vault.py").is_file());
    assert!(lib_emit_out.join("src/vault.test.py").is_file());
    assert!(lib_emit_out.join("src/public_api.test.py").is_file());
    assert!(lib_emit_out.join("Cargo.toml").is_file());

    // Entryless lib package via `faber build --with-tests --out-dir`.
    let lib_build_out = work.path().join("lib-build-out");
    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&lib_build_out)
            .arg(&core_pkg),
    );
    assert_eq!(snapshot_tree(&lib_build_out), snapshot_tree(&lib_emit_out));

    // Standalone test-only .fab input.
    let solo_fab = work.path().join("solo_only.fab");
    fs::write(
        &solo_fab,
        "+++ faber test\ndescribe \"solo\" {\n    test \"ok\" { assert 2 * 3 ≡ 6 }\n}\n",
    )
    .unwrap();
    let solo_out = work.path().join("solo-out");
    env.clear_log();
    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&solo_out)
            .arg(&solo_fab),
    );
    assert!(solo_out.join("solo_only.test.py").is_file());
    assert!(solo_out.join("Cargo.toml").is_file());
    let solo_logs = env.invocations();
    assert_eq!(solo_logs[0]["envelope"]["entry"], serde_json::Value::Null);
    assert_eq!(solo_logs[0]["envelope"]["modules"][0]["kind"], "test_file");

    // Standalone *.proba input.
    let proba_file = fixture_root("binary-only").join("src/cli_smoke.proba");
    let proba_out = work.path().join("proba-out");
    env.clear_log();
    run_ok(
        env.command()
            .args(["build", "-t", COMPANION_TARGET, "--with-tests", "--out-dir"])
            .arg(&proba_out)
            .arg(&proba_file),
    );
    assert!(proba_out.join("src/cli_smoke.test.py").is_file());
    assert!(proba_out.join("Cargo.toml").is_file());
    let proba_logs = env.invocations();
    assert_eq!(proba_logs[0]["envelope"]["entry"], serde_json::Value::Null);
    assert_eq!(proba_logs[0]["envelope"]["modules"][0]["kind"], "test_file");
}
