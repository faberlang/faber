use std::path::{Path, PathBuf};
use std::process::Command;

use super::doctor::{
    common_device_plugins, common_emitter_targets, doctor_report_for,
    doctor_report_for_with_plugins, render_doctor_report, render_doctor_warnings,
};
use super::format_test::faber_binary;
use faber_cli::library::{KNOWN_LIBRARIES, LibraryHomeSource};

fn kv(report: &str, key: &str) -> String {
    let prefix = format!("{key}=");
    for line in report.lines() {
        if let Some(value) = line.strip_prefix(&prefix) {
            return value.to_owned();
        }
    }
    panic!("missing key {key} in:\n{report}");
}

fn write_file(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, contents).expect("write file");
}

#[test]
fn doctor_report_emits_structural_availability_keys() {
    let root = tempfile::tempdir().expect("temp home");
    write_file(
        &root.path().join("norma/cista.toml"),
        "this is not toml {{{",
    );
    write_file(
        &root.path().join("norma/src/solum.fab"),
        "fn x() → signed { return 1 }\n",
    );
    write_file(
        &root.path().join("triga/faber.toml"),
        "[package]\nname = \"triga\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"triga\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write_file(
        &root.path().join("triga/src/math.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn one() → signed {\n    return 1\n}\n",
    );

    let report = doctor_report_for(
        Path::new("/tmp/doctor-cwd").to_path_buf(),
        Some(root.path().to_path_buf()),
        Some(LibraryHomeSource::Configured),
    );
    let rendered = render_doctor_report(&report);

    assert_eq!(kv(&rendered, "cwd"), "/tmp/doctor-cwd");
    assert_eq!(
        kv(&rendered, "library_home"),
        root.path().display().to_string()
    );
    assert_eq!(kv(&rendered, "library_home_source"), "configured");
    assert_eq!(
        kv(&rendered, "library.norma.availability"),
        "cista-source-package"
    );
    assert_eq!(kv(&rendered, "library.norma.identity"), "builtin");
    assert_eq!(
        kv(&rendered, "library.norma.root"),
        root.path().join("norma/src").display().to_string()
    );
    assert_eq!(kv(&rendered, "library.triga.availability"), "faber-package");
    assert_eq!(kv(&rendered, "library.triga.identity"), "package");
    assert_eq!(kv(&rendered, "library.gradus.availability"), "not-found");
    assert_eq!(kv(&rendered, "library.tela.availability"), "not-found");
    assert_eq!(kv(&rendered, "library.pagina.availability"), "not-found");
    assert!(
        !rendered.contains("library.gradus.root="),
        "not-found rows omit root:\n{rendered}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn doctor_cli_exits_zero_with_structural_keys() {
    let binary = faber_binary();
    let output = Command::new(&binary)
        .args(["doctor"])
        .output()
        .expect("run faber doctor");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "faber doctor must exit 0:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(!kv(&stdout, "library_home").is_empty());
    let source = kv(&stdout, "library_home_source");
    assert!(
        source == "env" || source == "embedded",
        "library_home_source must be env or embedded, got {source}"
    );
    assert_eq!(kv(&stdout, "library.norma.identity"), "builtin");
    assert!(
        stdout.contains("library.norma.availability="),
        "doctor must report norma availability:\n{stdout}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn doctor_cli_honors_explicit_library_home() {
    let root = tempfile::tempdir().expect("temp home");
    write_file(&root.path().join("norma/cista.toml"), "not-toml");
    write_file(&root.path().join("norma/src/.keep"), "");

    let binary = faber_binary();
    let output = Command::new(&binary)
        .args(["doctor", "--library-home"])
        .arg(root.path())
        .output()
        .expect("run faber doctor");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    assert!(
        output.status.success(),
        "faber doctor must exit 0:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert_eq!(
        kv(&stdout, "library_home"),
        root.path().display().to_string()
    );
    assert_eq!(kv(&stdout, "library_home_source"), "configured");
    assert_eq!(
        kv(&stdout, "library.norma.availability"),
        "cista-source-package"
    );
    assert_eq!(kv(&stdout, "library.norma.identity"), "builtin");
    assert_eq!(kv(&stdout, "library.triga.availability"), "not-found");
}

#[cfg(unix)]
fn write_executable(dir: &Path, name: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    write_file(&path, "#!/bin/sh\nexit 0\n");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("mark plugin executable");
    path
}

#[cfg(not(unix))]
fn write_executable(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    write_file(&path, "");
    path
}

#[test]
fn doctor_report_missing_libraries_and_plugins_emit_keys_and_warnings() {
    let root = tempfile::tempdir().expect("temp home");
    let empty_emitters = root.path().join("emitters");
    let empty_devices = root.path().join("devices");
    std::fs::create_dir_all(&empty_emitters).expect("create emitters dir");
    std::fs::create_dir_all(&empty_devices).expect("create devices dir");

    let report = doctor_report_for_with_plugins(
        Path::new("/tmp/doctor-cwd").to_path_buf(),
        Some(root.path().to_path_buf()),
        Some(LibraryHomeSource::Configured),
        &[empty_emitters],
        &[empty_devices],
    );
    let rendered = render_doctor_report(&report);
    let warnings = render_doctor_warnings(&report);

    // Stdout remains strictly `key=value` lines.
    for line in rendered.lines() {
        assert!(line.contains('='), "expected key=value line: {line}");
    }
    for target in common_emitter_targets() {
        assert_eq!(
            kv(&rendered, &format!("emitter.{target}.availability")),
            "not-found"
        );
        assert!(
            !rendered.contains(&format!("emitter.{target}.path=")),
            "not-found emitter omits path:\n{rendered}"
        );
    }
    let expected_device_availability = if cfg!(feature = "device-runtime") {
        "built-in"
    } else {
        "not-found"
    };
    for backend in common_device_plugins() {
        assert_eq!(
            kv(&rendered, &format!("device.{backend}.availability")),
            expected_device_availability
        );
        assert!(
            !rendered.contains(&format!("device.{backend}.path=")),
            "built-in or not-found device omits path:\n{rendered}"
        );
    }

    assert!(
        warnings.contains("warning: missing libraries:"),
        "{warnings}"
    );
    assert!(warnings.contains("norma"), "{warnings}");
    assert!(
        warnings.contains("warning: no emitter plugins installed"),
        "{warnings}"
    );
    assert!(
        warnings.contains("faber library install @faberlang/faber-emit-<target>"),
        "{warnings}"
    );
    if cfg!(feature = "device-runtime") {
        assert!(
            !warnings.contains("warning: no device runtime plugin installed"),
            "built-in device runtime should not warn about missing plugin:\n{warnings}"
        );
    } else {
        assert!(
            warnings.contains("warning: no device runtime plugin installed"),
            "{warnings}"
        );
        assert!(
            warnings.contains("faber library install @faberlang/faber-device-runtime"),
            "{warnings}"
        );
    }
}

#[test]
fn doctor_report_installed_plugins_report_paths_and_suppress_warnings() {
    let root = tempfile::tempdir().expect("temp home");
    let libraries = root.path().join("libraries");
    let emitters_dir = root.path().join(".faber/emitters");
    let devices_dir = root.path().join(".faber/devices");

    for lib in KNOWN_LIBRARIES {
        write_file(&libraries.join(lib).join("cista.toml"), "manifest");
        write_file(&libraries.join(lib).join("src/.keep"), "");
    }
    for target in common_emitter_targets() {
        write_executable(&emitters_dir, &format!("faber-emit-{target}"));
    }
    let extra_emitter = write_executable(&emitters_dir, "faber-emit-swift");
    let runtime_device = write_executable(&devices_dir, "faber-device-runtime");
    let extra_device = write_executable(&devices_dir, "faber-device-cluster");

    let report = doctor_report_for_with_plugins(
        Path::new("/tmp/doctor-cwd").to_path_buf(),
        Some(libraries),
        Some(LibraryHomeSource::Configured),
        &[emitters_dir.clone()],
        &[devices_dir],
    );
    let rendered = render_doctor_report(&report);
    let warnings = render_doctor_warnings(&report);

    assert_eq!(kv(&rendered, "emitter.rust.availability"), "installed");
    assert_eq!(
        kv(&rendered, "emitter.rust.path"),
        emitters_dir.join("faber-emit-rust").display().to_string()
    );
    assert_eq!(kv(&rendered, "emitter.swift.availability"), "installed");
    assert_eq!(
        kv(&rendered, "emitter.swift.path"),
        extra_emitter.display().to_string()
    );
    assert_eq!(common_device_plugins(), &["runtime"]);
    assert!(
        !rendered.contains("device.metal.availability="),
        "stale device.metal must not appear when only device.runtime is checked:\n{rendered}"
    );
    assert_eq!(kv(&rendered, "device.runtime.availability"), "installed");
    assert_eq!(
        kv(&rendered, "device.runtime.path"),
        runtime_device.display().to_string()
    );
    assert_eq!(kv(&rendered, "device.cluster.availability"), "installed");
    assert_eq!(
        kv(&rendered, "device.cluster.path"),
        extra_device.display().to_string()
    );
    assert!(
        warnings.is_empty(),
        "all known libraries, common emitters, and device runtime installed should emit no warnings:\n{warnings}"
    );
}
