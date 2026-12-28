//! `faber emit --cache` for a Lean plugin that asks for HIR and AIR.
//! Availability follows the compiled tiers: both features splice one stamped
//! model; either gap refuses before the plugin emit verb runs.

#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

const SOURCE: &str = concat!(
    "+++ toml\n",
    "locale = \"en\"\n",
    "\n",
    "+++ faber\n",
    "@ faber { lane = \"air\" }\n",
    "fn scale_sum(tf32[2] x) → f32 {\n",
    "    return (x + x).sum()\n",
    "}\n",
    "\n",
    "main {\n",
    "    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]\n",
    "    let _ out ← scale_sum(x)\n",
    "}\n",
    "\n",
    "+++ lean proof\n",
    "theorem ok : True := trivial\n",
);

const HIR_ONLY_SOURCE: &str = concat!(
    "+++ toml\n",
    "locale = \"en\"\n",
    "\n",
    "+++ faber\n",
    "fn answer() → signed {\n",
    "    return 1\n",
    "}\n",
    "\n",
    "+++ lean proof\n",
    "theorem ok : True := trivial\n",
);

fn install_plugin(dir: &Path, name: &str, tiers_json: &str, schema_versions: &str) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"{name}","description":"mock lean","output_extension":"lean","supports_build":false,"input_tiers":[{tiers_json}],"schema_versions":{{{schema_versions}}},"cache_section":"lean model"}}"#
    );
    let caps = dir.join(format!("{name}-caps.json"));
    let received = dir.join(format!("{name}-received.fab"));
    let emits = dir.join(format!("{name}-emits"));
    fs::write(&caps, &descriptor).unwrap();
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat '{}'\n    ;;\n  emit)\n    printf 'x\\n' >> '{}'\n    cat > '{}'\n    printf 'def cached : True := trivial\\n'\n    ;;\n  *)\n    echo \"unknown argument: $1\" >&2\n    exit 2\n    ;;\nesac\n",
        caps.display(),
        emits.display(),
        received.display(),
    );
    let path = dir.join(format!("faber-emit-{name}"));
    fs::write(&path, script).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn faber(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    let paths = [dir, Path::new("/usr/bin"), Path::new("/bin")];
    command.env("HOME", dir);
    command.env("PATH", std::env::join_paths(paths).unwrap());
    command
}

fn emit_count(dir: &Path, name: &str) -> usize {
    let path = dir.join(format!("{name}-emits"));
    if !path.exists() {
        return 0;
    }
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|line| !line.is_empty())
        .count()
}

#[test]
fn lean_hir_air_cache_honors_compiled_tier_availability() {
    let dir = tempfile::tempdir().unwrap();
    #[cfg(feature = "device")]
    let air_schema = radix::module::air::sexp::SCHEMA_VERSION;
    #[cfg(not(feature = "device"))]
    let air_schema = 1u32;
    let hir_schema = radix_hir_fhir::SCHEMA_VERSION;
    install_plugin(
        dir.path(),
        "lean-air",
        &format!(
            r#"{{"tier":"hir","schema_version":{hir_schema}}},{{"tier":"air","schema_version":{air_schema}}}"#
        ),
        &format!(r#""hir":{hir_schema},"air":{air_schema}"#),
    );
    let source = dir.path().join("kernel.fab");
    fs::write(&source, SOURCE).unwrap();
    let output = faber(dir.path())
        .args(["emit", "--target", "lean-air", "--cache"])
        .arg(&source)
        .output()
        .unwrap();

    #[cfg(all(feature = "hir-fhir", feature = "device"))]
    {
        assert!(
            output.status.success(),
            "hybrid lean cache failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            emit_count(dir.path(), "lean-air"),
            1,
            "mock emit verb runs once"
        );
        let received = fs::read_to_string(dir.path().join("lean-air-received.fab")).unwrap();
        assert!(
            received.contains("+++ sexp hir\n"),
            "plugin must receive HIR:\n{received}"
        );
        assert!(
            received.contains("+++ sexp air\n"),
            "plugin must receive AIR:\n{received}"
        );
        let after = fs::read_to_string(&source).unwrap();
        let models = after.matches("+++ lean model ").count();
        assert_eq!(models, 1, "one stamped model:\n{after}");
        assert!(
            after.contains("+++ lean model sha256:"),
            "model must carry a freshness stamp:\n{after}"
        );
        assert!(
            after.contains("def cached : True := trivial\n"),
            "plugin payload must be spliced:\n{after}"
        );
        assert!(
            after.contains("+++ lean proof\ntheorem ok : True := trivial\n"),
            "proof text must survive the splice:\n{after}"
        );
    }
    #[cfg(not(all(feature = "hir-fhir", feature = "device")))]
    {
        assert_eq!(
            output.status.code(),
            Some(faber_cli::exit_status::UNAVAILABLE)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("unavailable"),
            "hybrid route must report unavailable:\n{stderr}"
        );
        assert_eq!(emit_count(dir.path(), "lean-air"), 0);
        assert!(
            !dir.path().join("lean-air-received.fab").exists(),
            "unavailable hybrid cache must not call emit"
        );
        assert_eq!(fs::read_to_string(&source).unwrap(), SOURCE);
    }

    #[cfg(feature = "hir-fhir")]
    {
        install_plugin(
            dir.path(),
            "lean-hir",
            &format!(r#"{{"tier":"hir","schema_version":{hir_schema}}}"#),
            &format!(r#""hir":{hir_schema}"#),
        );
        let hir_source = dir.path().join("host.fab");
        fs::write(&hir_source, HIR_ONLY_SOURCE).unwrap();
        let hir = faber(dir.path())
            .args(["emit", "--target", "lean-hir", "--cache"])
            .arg(&hir_source)
            .output()
            .unwrap();
        assert!(
            hir.status.success(),
            "HIR-only lean cache must succeed with hir-fhir alone:\n{}",
            String::from_utf8_lossy(&hir.stderr)
        );
        assert_eq!(emit_count(dir.path(), "lean-hir"), 1);
        let after = fs::read_to_string(&hir_source).unwrap();
        assert_eq!(after.matches("+++ lean model ").count(), 1, "{after}");
        assert!(after.contains("+++ lean proof\ntheorem ok : True := trivial\n"));
        let received = fs::read_to_string(dir.path().join("lean-hir-received.fab")).unwrap();
        assert!(received.contains("+++ sexp hir\n"), "{received}");
        assert!(
            !received.contains("+++ sexp air\n"),
            "HIR-only plugin must not receive AIR:\n{received}"
        );
    }
}
