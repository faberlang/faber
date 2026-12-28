//! Exercise the shipped Norma interface without a library checkout or cache.

use std::fs;
use std::process::Command;

#[test]
fn embedded_norma_check_and_run_do_not_extract_sources() {
    let root = tempfile::tempdir().expect("temporary workspace");
    let cache = root.path().join("cache");
    let input = root.path().join("main.fab");
    fs::write(
        &input,
        r#"import from "norma:console" let norma_console
import from "faber:console" let faber_console
import from "norma:json" let json
import from "norma:fs" let fs

main {
    do {
        let string encoded ← json.stringify(json.parse("{}"))
        norma_console.out ⇇ "§\n"(encoded)
    }
    catch err { panic err }
    faber_console.out ⇇ "done\n"
}
"#,
    )
    .expect("write test program");

    for command in ["check", "run"] {
        let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .arg(command)
            .arg(&input)
            .current_dir(root.path())
            .env("HOME", root.path())
            .env("XDG_CACHE_HOME", &cache)
            .env_remove("LIBRARY_HOME")
            .output()
            .expect("run faber");
        assert!(
            output.status.success(),
            "{command} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        if command == "run" {
            assert_eq!(String::from_utf8_lossy(&output.stdout), "{}\ndone\n");
        }
    }
    let runtime_cache = cache.join("faber");
    if let Ok(entries) = fs::read_dir(runtime_cache) {
        for entry in entries {
            let path = entry.expect("cache entry").path();
            assert!(!path.join("native/norma").exists(), "Norma was extracted");
        }
    }
}

#[test]
fn embedded_norma_emit_hir_resolves_transitive_norma_interfaces() {
    let root = tempfile::tempdir().expect("temporary workspace");
    let hello = root.path().join("hello");
    fs::create_dir_all(hello.join("src")).expect("create hello/src");
    fs::write(
        hello.join("faber.toml"),
        "[package]\nname = \"smoke-hello\"\nversion = \"0.0.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\ntarget = \"clif\"\nkind = \"bin\"\n",
    )
    .expect("write faber.toml");
    let main = hello.join("src/main.fab");
    fs::write(&main, "print \"Salve, munde!\"\n").expect("write main.fab");

    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["emit", "--target", "hir"])
        .arg(&main)
        .current_dir(root.path())
        .env("HOME", root.path())
        .env_remove("LIBRARY_HOME")
        .output()
        .expect("run faber emit --target hir");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "emit --target hir failed:\n{stderr}"
    );
    assert!(
        !stderr.contains("W0027"),
        "embedded Norma transitive imports must not skip exports (W0027):\n{stderr}"
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("+++ sexp hir"),
        "expected portable HIR output"
    );
}
