use super::*;
use std::fs;
use tempfile::tempdir;

fn parse_with_target(manifest: &str, target: &str) -> Result<Case, String> {
    let dir = tempdir().expect("temporary case directory");
    fs::write(dir.path().join("main.fab"), "main { }\n").expect("write input");
    let manifest_path = dir.path().join("case.toml");
    parse_case(
        manifest,
        &manifest_path,
        dir.path(),
        target,
        &BTreeMap::new(),
        &BTreeMap::new(),
        None,
    )
}

const CASE: &str = "version = 1\ninput = 'main.fab'\n[expect]\ncheck_only = true\n";

#[test]
fn interpreter_cpu_pin_is_inherited_by_external_target_sweeps() {
    let manifest = format!(
        "{CASE}\n[targets.interpreter]\nengine = 'cpu'\nthreads = [4, 2]\n\
         [targets.python]\nargs = ['from-python-pin']\n"
    );
    let case = parse_with_target(&manifest, "python").expect("python case loads");
    assert_eq!(case.target.engine.as_deref(), Some("cpu"));
    assert_eq!(case.target.threads.as_deref(), Some(&[4, 2][..]));
    assert_eq!(case.args, ["from-python-pin"]);
}

#[test]
fn inherited_cpu_thread_pins_fall_back_on_targets_without_sweeps() {
    let manifest = format!("{CASE}\n[targets.interpreter]\nengine = 'cpu'\nthreads = [2]\n");
    for target in ["rust", "canonical", "gpu", "roundtrip", "mir"] {
        let case = parse_with_target(&manifest, target)
            .unwrap_or_else(|error| panic!("inherited CPU pin should not block {target}: {error}"));
        assert_eq!(case.target.engine, None, "target {target}");
        assert_eq!(case.target.threads, None, "target {target}");
    }
}

#[test]
fn explicit_cpu_thread_pins_are_rejected_on_targets_without_sweeps() {
    for target in ["rust", "canonical", "gpu", "roundtrip", "mir"] {
        let manifest = format!("{CASE}\n[targets.{target}]\nengine = 'cpu'\nthreads = [2]\n");
        let error = match parse_with_target(&manifest, target) {
            Ok(_) => panic!("unsupported target must reject an explicit CPU sweep"),
            Err(error) => error,
        };
        assert!(
            error.contains(&format!(
                "CPU thread sweeps are not supported by the {target} target"
            )),
            "unexpected error for {target}: {error}"
        );
    }
}

#[test]
fn clif_jit_can_load_a_fallback_interpreter_cpu_pin_without_sweeping() {
    let case = parse_with_target(
        &format!("{CASE}\n[targets.interpreter]\nengine = 'cpu'\nthreads = [2]\n"),
        "clif-jit",
    )
    .expect("clif-jit should load the interpreter fallback pin");
    assert_eq!(case.target.engine, None);
    assert_eq!(case.target.threads, None);
}

#[test]
fn explicit_cpu_pins_on_clif_jit_are_rejected() {
    let error = match parse_with_target(
        &format!("{CASE}\n[targets.clif-jit]\nengine = 'cpu'\nthreads = [2]\n"),
        "clif-jit",
    ) {
        Ok(_) => panic!("clif-jit does not implement CPU thread sweeps"),
        Err(error) => error,
    };
    assert!(error.contains("CPU thread sweeps are not supported by the clif-jit target"));
}
