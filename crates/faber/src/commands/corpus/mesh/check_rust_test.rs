use super::*;
use crate::commands::corpus::mesh::protocol::{ArtifactContent, ArtifactFile};
#[cfg(unix)]
use faber_leaf::{Arg, Reply};
use std::sync::Arc;
use std::thread;

fn text_request(
    job_id: &str,
    entry: &str,
    files: Vec<(&str, &str)>,
    args: Vec<&str>,
    timeout_ms: u64,
) -> TargetJobRequest {
    TargetJobRequest {
        job_id: job_id.to_owned(),
        case_id: job_id.to_owned(),
        target: "rust".to_owned(),
        tier: Tier::Check,
        entry: entry.to_owned(),
        files: files
            .into_iter()
            .map(|(p, c)| ArtifactFile {
                path: p.to_owned(),
                content: ArtifactContent::Text(c.to_owned()),
            })
            .collect(),
        args: args.into_iter().map(str::to_owned).collect(),
        stdin: None,
        timeout_ms,
    }
}

#[test]
fn probes_rustc_version_capability() {
    let checker = RustChecker::new(None);
    let caps = checker.capabilities();
    assert_eq!(caps.len(), 1);
    assert_eq!(caps[0].target, "rust");
    assert_eq!(caps[0].tiers, vec![Tier::Check]);
    assert!(
        caps[0].toolchain_id.contains("rustc"),
        "expected rustc version, got {:?}",
        caps[0].toolchain_id
    );
    assert!(caps[0].max_payload_bytes > 0);
}

#[test]
fn unavailable_rustc_reports_empty_capabilities() {
    let checker = RustChecker::with_rustc_bin("faber-nonexistent-rustc-binary-xyz", None);
    assert!(checker.capabilities().is_empty());
    let req = text_request(
        "j-missing",
        "main.rs",
        vec![("main.rs", "fn main() {}")],
        vec![],
        5000,
    );
    let resp = checker.check(&req);
    assert!(!resp.ok);
    assert_eq!(resp.phase, "check");
    assert!(resp.diagnostics.contains("unavailable"));
}

#[test]
fn valid_binary_passes_emit_metadata() {
    let checker = RustChecker::new(None);
    let req = text_request(
        "valid-bin",
        "main.rs",
        vec![("main.rs", "fn main() { let x: i32 = 1 + 2; let _ = x; }\n")],
        vec![],
        15_000,
    );
    let resp = checker.check(&req);
    assert!(resp.ok, "expected ok, got: {}", resp.diagnostics);
    assert_eq!(resp.phase, "check");
    assert_eq!(resp.exit_code, Some(0));
}

#[test]
fn type_and_borrow_errors_fail_with_rustc_diagnostics() {
    let checker = RustChecker::new(None);

    let type_req = text_request(
        "type-err",
        "main.rs",
        vec![(
            "main.rs",
            "fn main() { let x: i32 = \"not an int\"; let _ = x; }\n",
        )],
        vec![],
        15_000,
    );
    let type_resp = checker.check(&type_req);
    assert!(!type_resp.ok);
    assert_eq!(type_resp.phase, "check");
    assert!(type_resp.exit_code.is_some_and(|c| c != 0));
    assert!(
        type_resp.diagnostics.contains("E0308")
            || type_resp.diagnostics.contains("mismatched types"),
        "expected type error diagnostic, got: {}",
        type_resp.diagnostics
    );

    let borrow_req = text_request(
        "borrow-err",
        "main.rs",
        vec![(
            "main.rs",
            "fn main() { let s = String::from(\"hi\"); let t = s; println!(\"{s} {t}\"); }\n",
        )],
        vec![],
        15_000,
    );
    let borrow_resp = checker.check(&borrow_req);
    assert!(!borrow_resp.ok);
    assert!(borrow_resp.exit_code.is_some_and(|c| c != 0));
    assert!(
        borrow_resp.diagnostics.contains("E0382")
            || borrow_resp.diagnostics.contains("borrow of moved value"),
        "expected borrow error diagnostic, got: {}",
        borrow_resp.diagnostics
    );
}

#[test]
fn library_check_only_and_no_main_pass_via_crate_type_lib() {
    let checker = RustChecker::new(None);

    let lib_req = text_request(
        "no-main-lib",
        "lib.rs",
        vec![("lib.rs", "pub fn add(a: i32, b: i32) -> i32 { a + b }\n")],
        vec![],
        15_000,
    );
    let lib_resp = checker.check(&lib_req);
    assert!(
        lib_resp.ok,
        "expected lib ok, got: {}",
        lib_resp.diagnostics
    );
    assert_eq!(lib_resp.exit_code, Some(0));

    let check_only_req = text_request(
        "check-only-with-main",
        "main.rs",
        vec![(
            "main.rs",
            "pub fn helper() -> i32 { 7 }\nfn main() { let _ = helper(); }\n",
        )],
        vec!["--check-only"],
        15_000,
    );
    assert_eq!(select_crate_type(&check_only_req, "fn main() {}"), "lib");
    let check_only_resp = checker.check(&check_only_req);
    assert!(
        check_only_resp.ok,
        "expected check_only ok, got: {}",
        check_only_resp.diagnostics
    );

    let multi_req = text_request(
        "multi-file",
        "main.rs",
        vec![
            (
                "main.rs",
                "mod helper;\nfn main() { assert_eq!(helper::answer(), 42); }\n",
            ),
            ("helper.rs", "pub fn answer() -> i32 { 42 }\n"),
        ],
        vec![],
        15_000,
    );
    let multi_resp = checker.check(&multi_req);
    assert!(
        multi_resp.ok,
        "expected multi-file ok, got: {}",
        multi_resp.diagnostics
    );
}

#[test]
fn crate_type_and_main_detection_handle_comments_and_whitespace() {
    assert!(!has_fn_main("// fn main() {}\npub fn f() {}"));
    assert!(!has_fn_main("/* fn main() {} */\npub fn f() {}"));
    assert!(!has_fn_main("pub fn main_helper() {}"));
    assert!(has_fn_main("fn main() {}"));
    assert!(has_fn_main("pub fn main ( ) {}"));
    assert!(has_fn_main("async fn main() {}"));

    let bin_req = text_request(
        "b",
        "main.rs",
        vec![("main.rs", "fn main() {}")],
        vec![],
        1000,
    );
    assert_eq!(select_crate_type(&bin_req, "fn main() {}"), "bin");
    assert_eq!(select_crate_type(&bin_req, "pub fn only_lib() {}"), "lib");

    let lib_entry_req = text_request(
        "l",
        "src/lib.rs",
        vec![("src/lib.rs", "fn main() {}")],
        vec![],
        1000,
    );
    assert_eq!(select_crate_type(&lib_entry_req, "fn main() {}"), "lib");
}

#[test]
fn safe_join_relative_rejects_traversal_and_absolute_paths() {
    let dir = tempfile::tempdir().unwrap();
    assert!(safe_join_relative(dir.path(), "src/main.rs").is_ok());
    assert!(safe_join_relative(dir.path(), "../escape.rs").is_err());
    assert!(safe_join_relative(dir.path(), "/etc/passwd").is_err());
    assert!(safe_join_relative(dir.path(), "").is_err());
}

#[test]
fn runtime_libs_wiring_and_ready_cache_reuse() {
    let dir = tempfile::tempdir().unwrap();
    let deps_dir = dir.path().join("deps");
    fs::create_dir_all(&deps_dir).unwrap();
    let faber_rlib = deps_dir.join("libfaber.rlib");
    let norma_rlib = deps_dir.join("libfaber_gen_norma.rlib");
    fs::write(&faber_rlib, b"stub-faber").unwrap();
    fs::write(&norma_rlib, b"stub-norma").unwrap();

    let libs = RuntimeLibs {
        deps_dir: deps_dir.clone(),
        faber_rlib: faber_rlib.clone(),
        norma_rlib: Some(norma_rlib.clone()),
        linked_paths: vec!["native=/opt/lib".to_owned()],
        linked_libs: vec!["framework=Security".to_owned()],
    };

    let entry = Path::new("/tmp/main.rs");
    let out = Path::new("/tmp/out.rmeta");
    let args = build_rustc_args(entry, out, "bin", "demo", Some(&libs), true, true);
    assert!(args.contains(&"--emit=metadata".to_owned()));
    assert!(args.contains(&format!("dependency={}", deps_dir.display())));
    assert!(args.contains(&format!("faber={}", faber_rlib.display())));
    assert!(args.contains(&format!("faber_gen_norma={}", norma_rlib.display())));
    assert!(args.contains(&"native=/opt/lib".to_owned()));
    assert!(args.contains(&"framework=Security".to_owned()));

    let std_args = build_rustc_args(entry, out, "bin", "demo", Some(&libs), false, false);
    assert!(!std_args.iter().any(|a| a.starts_with("faber=")));
    assert!(!std_args.iter().any(|a| a.starts_with("dependency=")));

    let spec = RuntimeCacheSpec {
        cache_dir: dir.path().join("cache"),
        runtime_crate_dir: dir.path().join("fake-runtime"),
        norma_crate_dir: Some(dir.path().join("fake-norma")),
        features: vec!["leaf".to_owned()],
    };
    fs::create_dir_all(spec.runtime_crate_dir.join("src")).unwrap();
    fs::write(
        spec.runtime_crate_dir.join("Cargo.toml"),
        "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(
        spec.runtime_crate_dir.join("src/lib.rs"),
        "pub fn v() -> i32 { 1 }\n",
    )
    .unwrap();
    fs::create_dir_all(spec.norma_crate_dir.as_ref().unwrap().join("src")).unwrap();
    fs::write(
        spec.norma_crate_dir.as_ref().unwrap().join("src/lib.rs"),
        "pub fn n() -> i32 { 2 }\n",
    )
    .unwrap();

    let (_, sig) = probe_rustc("rustc");
    let sig = sig.unwrap_or_default();
    let key = runtime_cache_key(&spec, &sig).unwrap();
    let slot = spec.cache_dir.join(format!("rustc-deps-{key}"));
    fs::create_dir_all(&slot).unwrap();
    fs::write(slot.join("ready.json"), serde_json::to_vec(&libs).unwrap()).unwrap();

    // Reuses the pre-populated ready.json without invoking Cargo at all.
    let checker = RustChecker::with_runtime_cache(spec.clone());
    let first = checker.resolve_runtime(true).unwrap().unwrap();
    let second = checker.resolve_runtime(true).unwrap().unwrap();
    assert_eq!(first, second);
    assert_eq!(first.faber_rlib, faber_rlib);
    assert_eq!(first.norma_rlib, Some(norma_rlib));

    // Editing fixture source changes the content-hashed cache key.
    fs::write(
        spec.runtime_crate_dir.join("src/lib.rs"),
        "pub fn v() -> i32 { 2 }\n",
    )
    .unwrap();
    let updated_key = runtime_cache_key(&spec, &sig).unwrap();
    assert_ne!(key, updated_key);
}

#[test]
fn cache_key_tracks_sibling_manifest_path_dep_and_caches_build_error() {
    let dir = tempfile::tempdir().unwrap();
    let dep = dir.path().join("sibling-dep");
    let rt = dir.path().join("runtime");
    fs::create_dir_all(dep.join("src")).unwrap();
    fs::create_dir_all(rt.join("src")).unwrap();
    fs::write(
        dep.join("Cargo.toml"),
        "[package]\nname = \"sib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(dep.join("src/lib.rs"), "pub fn s() -> i32 { 1 }\n").unwrap();
    fs::write(
        rt.join("Cargo.toml"),
        "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[dependencies]\nsib = { path = \"../sibling-dep\" }\n",
    )
    .unwrap();
    fs::write(rt.join("src/lib.rs"), "pub fn r() -> i32 { 1 }\n").unwrap();

    let spec = RuntimeCacheSpec {
        cache_dir: dir.path().join("cache"),
        runtime_crate_dir: rt.clone(),
        norma_crate_dir: None,
        features: vec![],
    };
    let (_, sig) = probe_rustc("rustc");
    let sig = sig.unwrap_or_default();
    let key_before = runtime_cache_key(&spec, &sig).unwrap();
    fs::write(dep.join("src/lib.rs"), "pub fn s() -> i32 { 99 }\n").unwrap();
    let key_after = runtime_cache_key(&spec, &sig).unwrap();
    assert_ne!(key_before, key_after);

    // First cache build failure is cached in memory so subsequent jobs fail fast
    // without re-invoking Cargo on every corpus case.
    let rt_bak = dir.path().join("runtime-bak");
    fs::rename(&rt, &rt_bak).unwrap();
    let checker = RustChecker::with_runtime_cache(spec.clone());
    let first_err = checker.resolve_runtime(false).unwrap_err();
    fs::rename(&rt_bak, &rt).unwrap();

    let deps_dir = dir.path().join("deps");
    fs::create_dir_all(&deps_dir).unwrap();
    let faber_rlib = deps_dir.join("libfaber.rlib");
    fs::write(&faber_rlib, b"stub").unwrap();
    let libs = RuntimeLibs {
        deps_dir,
        faber_rlib,
        norma_rlib: None,
        linked_paths: vec![],
        linked_libs: vec![],
    };
    let slot = spec.cache_dir.join(format!("rustc-deps-{key_after}"));
    fs::create_dir_all(&slot).unwrap();
    fs::write(slot.join("ready.json"), serde_json::to_vec(&libs).unwrap()).unwrap();

    let second_err = checker.resolve_runtime(false).unwrap_err();
    assert_eq!(second_err, first_err);
}

#[test]
fn real_cargo_cache_build_without_norma_builds_faber_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let rt = dir.path().join("rt");
    fs::create_dir_all(rt.join("src")).unwrap();
    fs::write(
        rt.join("Cargo.toml"),
        "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .unwrap();
    fs::write(rt.join("src/lib.rs"), "pub fn answer() -> i32 { 42 }\n").unwrap();

    let spec = RuntimeCacheSpec {
        cache_dir: dir.path().join("cache"),
        runtime_crate_dir: rt,
        norma_crate_dir: None,
        features: vec![],
    };
    let checker = RustChecker::with_runtime_cache(spec);
    let req = text_request(
        "faber-only",
        "main.rs",
        vec![("main.rs", "fn main() { let _ = faber::answer(); }\n")],
        vec![],
        30_000,
    );
    let resp = checker.check(&req);
    assert!(
        resp.ok,
        "expected faber-only cached check ok, got: {}",
        resp.diagnostics
    );
    assert_eq!(resp.exit_code, Some(0));

    // A Norma-referencing job must fail without poisoning the valid faber cache.
    let norma_err = checker.resolve_runtime(true).unwrap_err();
    assert!(norma_err.contains("incomplete"), "got: {norma_err}");
    let resp2 = checker.check(&req);
    assert!(
        resp2.ok,
        "expected subsequent faber-only check to stay ok, got: {}",
        resp2.diagnostics
    );
}

#[test]
fn real_cargo_cache_build_stages_norma_against_same_faber_instance() {
    let dir = tempfile::tempdir().unwrap();
    let rt = dir.path().join("rt");
    let norma = dir.path().join("norma-src");
    fs::create_dir_all(rt.join("src")).unwrap();
    fs::create_dir_all(norma.join("src")).unwrap();
    fs::write(
        rt.join("Cargo.toml"),
        "[package]\nname = \"faber\"\nversion = \"0.1.0\"\nedition = \"2021\"\n[features]\nleaf = []\nregex = []\n",
    )
    .unwrap();
    fs::write(
        rt.join("src/lib.rs"),
        "pub struct Token(pub i32);\npub fn make() -> Token { Token(7) }\n",
    )
    .unwrap();
    // Intentionally omit Cargo.toml from norma-src to mirror the embedded Norma source layout.
    fs::write(
        norma.join("src/lib.rs"),
        "pub fn unwrap_token(t: faber::Token) -> i32 { t.0 }\n",
    )
    .unwrap();

    let spec = RuntimeCacheSpec {
        cache_dir: dir.path().join("cache"),
        runtime_crate_dir: rt,
        norma_crate_dir: Some(norma),
        features: vec![],
    };
    let checker = RustChecker::with_runtime_cache(spec);
    let req = text_request(
        "norma-real",
        "main.rs",
        vec![(
            "main.rs",
            "fn main() { let t = faber::make(); let v: i32 = faber_gen_norma::unwrap_token(t); let _ = v; }\n",
        )],
        vec![],
        30_000,
    );
    let resp = checker.check(&req);
    assert!(
        resp.ok,
        "expected real cached norma check ok, got: {}",
        resp.diagnostics
    );
    assert_eq!(resp.exit_code, Some(0));

    // Second check reuses the cached rlibs cleanly.
    let resp2 = checker.check(&req);
    assert!(
        resp2.ok,
        "expected second check ok, got: {}",
        resp2.diagnostics
    );
}

#[test]
fn cache_build_resolves_renamed_runtime_package_name() {
    let dir = tempfile::tempdir().unwrap();
    let rt = dir.path().join("rt");
    let norma = dir.path().join("norma-src");
    fs::create_dir_all(rt.join("src")).unwrap();
    fs::create_dir_all(norma.join("src")).unwrap();
    fs::write(
        rt.join("Cargo.toml"),
        "[package]\nname = \"faber-rt-rust\" # comment\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[lib]\nname = \"faber\"\n\n[features]\nleaf = []\nregex = []\n",
    )
    .unwrap();
    fs::write(
        rt.join("src/lib.rs"),
        "pub struct Token(pub i32);\npub fn make() -> Token { Token(11) }\n",
    )
    .unwrap();
    fs::write(
        norma.join("src/lib.rs"),
        "pub fn unwrap_token(t: faber::Token) -> i32 { t.0 }\n",
    )
    .unwrap();

    let spec = RuntimeCacheSpec {
        cache_dir: dir.path().join("cache"),
        runtime_crate_dir: rt,
        norma_crate_dir: Some(norma),
        features: vec![],
    };
    let manifest = check_rust_cache::render_cache_cargo_toml(&spec, None);
    assert!(
        manifest.contains("package = \"faber-rt-rust\""),
        "expected real package name in manifest: {manifest}"
    );

    let checker = RustChecker::with_runtime_cache(spec);
    let req = text_request(
        "renamed-rt",
        "main.rs",
        vec![(
            "main.rs",
            "fn main() { let t = faber::make(); let v: i32 = faber_gen_norma::unwrap_token(t); let _ = v; }\n",
        )],
        vec![],
        30_000,
    );
    let resp = checker.check(&req);
    assert!(
        resp.ok,
        "expected renamed runtime package check ok, got: {}",
        resp.diagnostics
    );
}

#[cfg(unix)]
#[test]
fn fallback_runner_drains_large_stderr_without_deadlocking() {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("big-stderr.sh");
    // Emit ~160 KiB to stderr (well past the 64 KiB OS pipe buffer) and exit 3.
    fs::write(
        &script,
        "#!/bin/sh\ni=0\nwhile [ \"$i\" -lt 2000 ]; do printf '01234567890123456789012345678901234567890123456789012345678901234567890123456789\\n' >&2; i=$((i+1)); done\nexit 3\n",
    )
    .unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).unwrap();
    }
    let dl = Some(Instant::now() + Duration::from_secs(10));
    match check_rust_support::run_rustc_fallback(&script.display().to_string(), &[], dir.path(), dl)
    {
        check_rust_support::RunOutcome::Exited { code, stderr } => {
            assert_eq!(code, Some(3));
            assert!(
                stderr.len() >= 150_000,
                "expected full stderr drained, got {} bytes",
                stderr.len()
            );
        }
        check_rust_support::RunOutcome::TimedOut => panic!("deadlocked on large stderr pipe"),
        check_rust_support::RunOutcome::Failed(msg) => panic!("spawn failed: {msg}"),
    }
}

#[cfg(unix)]
#[test]
fn timeout_kills_child_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let script = dir.path().join("fake-rustc.sh");
    let pid_file = dir.path().join("child.pid");
    let body = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo \"rustc 0.0.0-fake\"; exit 0; fi\nif [ \"$1\" = \"-vV\" ]; then echo \"rustc 0.0.0-fake\"; exit 0; fi\necho $$ > \"{}\"\nsleep 30\n",
        pid_file.display()
    );
    fs::write(&script, body).unwrap();
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).unwrap();
    }

    let checker = RustChecker::with_rustc_bin(&script.display().to_string(), None);
    assert_eq!(checker.capabilities().len(), 1);
    let req = text_request(
        "timeout-case",
        "main.rs",
        vec![("main.rs", "fn main() {}\n")],
        vec![],
        250,
    );
    let start = Instant::now();
    let resp = checker.check(&req);
    assert!(!resp.ok);
    assert_eq!(resp.phase, "timeout");
    assert!(start.elapsed() < Duration::from_secs(5));

    if let Ok(pid_str) = fs::read_to_string(&pid_file)
        && let Ok(pid) = pid_str.trim().parse::<i64>()
    {
        let dl = Instant::now() + Duration::from_secs(2);
        while Instant::now() < dl {
            if matches!(
                faber_leaf::serve("faber:process/pid_alive", &[Arg::Int(pid)]),
                Some(Ok(Reply::Bool(false)))
            ) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(
            faber_leaf::serve("faber:process/pid_alive", &[Arg::Int(pid)])
                .unwrap()
                .unwrap(),
            Reply::Bool(false)
        );
    }
}

#[test]
fn concurrent_checks_do_not_steal_each_others_events() {
    let checker = Arc::new(RustChecker::new(None));
    let mut handles = Vec::new();
    for i in 0..6 {
        let c = Arc::clone(&checker);
        handles.push(thread::spawn(move || {
            let (src, expect_ok) = if i % 2 == 0 {
                (
                    format!("fn main() {{ let v: i32 = {i}; let _ = v; }}\n"),
                    true,
                )
            } else {
                (
                    format!("fn main() {{ let v: i32 = \"bad-{i}\"; let _ = v; }}\n"),
                    false,
                )
            };
            let req = text_request(
                &format!("conc-{i}"),
                "main.rs",
                vec![("main.rs", &src)],
                vec![],
                15_000,
            );
            let resp = c.check(&req);
            (i, resp, expect_ok)
        }));
    }
    for h in handles {
        let (i, resp, expect_ok) = h.join().unwrap();
        assert_eq!(
            resp.ok, expect_ok,
            "case {i} mismatch: diagnostics={}",
            resp.diagnostics
        );
        if !expect_ok {
            assert!(
                resp.diagnostics.contains("E0308") || resp.diagnostics.contains("mismatched types"),
                "case {i} missing type error diagnostic: {}",
                resp.diagnostics
            );
        }
    }
}
