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
        let output = Command::new(env!("CARGO_BIN_EXE_faber"))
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
