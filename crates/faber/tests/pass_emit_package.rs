//! Integration coverage for `faber emit -p/--pass` package HIR pipelines (`#4863`).

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use radix_hir_fhir::{SCHEMA_VERSION, wire_shape_hash};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";

fn faber_bare() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_faber-bare"))
}

fn shell_quote(path: &Path) -> String {
    let text = path.to_string_lossy();
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).expect("write fixture executable");
    #[cfg(unix)]
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod 0755");
    path
}

fn pass_caps_json(name: &str, supports_package: bool) -> String {
    let shape = wire_shape_hash();
    format!(
        r#"{{"protocol_version":1,"role":"pass","name":"{name}","description":"fixture pass {name}","supports_package":{supports_package},"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}}}}"#
    )
}

fn install_pkg_literal_pass(
    dir: &Path,
    name: &str,
    target_rel_path: &str,
    awk_expr: &str,
    transform_log: &Path,
) -> PathBuf {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    fs::write(&caps_path, pass_caps_json(name, true)).expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    if [ \"$2\" != \"--package\" ] || [ \"$4\" != \"--out-dir\" ]; then\n      echo \"unexpected package transform args: $*\" >&2\n      exit 64\n    fi\n    in_dir=\"$3\"\n    out_dir=\"$5\"\n    printf 'transform\\n' >> {}\n    cp \"$in_dir/package.json\" \"$out_dir/package.json\"\n    for f in \"$in_dir\"/module-*.fab; do\n      base=$(basename \"$f\")\n      rel=$(awk '/^[[:space:]]*\\(?source$/ || /\\(source / {{ in_src = 1 }} in_src {{ line = $0; while (match(line, /\"[^\"]*\"/)) {{ count++; val = substr(line, RSTART + 1, RLENGTH - 2); if (count == 2) {{ print val; exit }} line = substr(line, RSTART + RLENGTH) }} }}' \"$f\")\n      if [ \"$rel\" = \"{target_rel_path}\" ]; then\n        awk '{{\n          if (match($0, /\\(literal \\(int [0-9]+\\)\\)/)) {{\n            before = substr($0, 1, RSTART - 1)\n            seg = substr($0, RSTART, RLENGTH)\n            after = substr($0, RSTART + RLENGTH)\n            sub(/\\(literal \\(int /, \"\", seg)\n            sub(/\\)\\)/, \"\", seg)\n            val = {awk_expr}\n            printf \"%s(literal (int %d))%s\\n\", before, val, after\n          }} else {{\n            print $0\n          }}\n        }}' \"$f\" > \"$out_dir/$base\"\n      else\n        cp \"$f\" \"$out_dir/$base\"\n      fi\n    done\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(transform_log),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

fn install_pkg_raw_pass(
    dir: &Path,
    name: &str,
    supports_package: bool,
    transform_body: &str,
    transform_log: &Path,
) -> PathBuf {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    fs::write(&caps_path, pass_caps_json(name, supports_package)).expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    printf 'transform\\n' >> {}\n    {transform_body}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(transform_log),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

fn install_mock_pkg_emitter(
    dir: &Path,
    name: &str,
    supports_package: bool,
    emit_log: &Path,
) -> PathBuf {
    let caps_path = dir.join(format!("{name}.emit.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":1,"target":"{name}","description":"Mock package HIR emitter","output_extension":"txt","supports_package":{supports_package},"supports_emit_library":true,"input_tiers":[{{"tier":"hir","schema_version":{SCHEMA_VERSION}}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write emitter caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  emit)\n    printf 'emit\\n' >> {}\n    shift\n    has_lib=no\n    pkg_dir=\"\"\n    for arg in \"$@\"; do\n      if [ \"$arg\" = \"--library\" ]; then\n        has_lib=yes\n      else\n        pkg_dir=\"$arg\"\n      fi\n    done\n    if [ -n \"$(cat)\" ]; then\n      echo \"expected empty stdin for package emit\" >&2\n      exit 65\n    fi\n    if [ -z \"$pkg_dir\" ] || [ ! -f \"$pkg_dir/package.json\" ]; then\n      echo \"missing package.json in staged dir '$pkg_dir'\" >&2\n      exit 65\n    fi\n    entry=$(awk 'match($0, /\"entry\":(\"[^\"]+\"|null)/) {{\n      s = substr($0, RSTART + 8, RLENGTH - 8)\n      gsub(/\"/, \"\", s)\n      print s\n      exit\n    }}' \"$pkg_dir/package.json\")\n    printf 'mockpkg:library=%s;entry=%s\\n' \"$has_lib\" \"$entry\"\n    for f in \"$pkg_dir\"/module-*.fab; do\n      rel=$(awk '/^[[:space:]]*\\(?source$/ || /\\(source / {{ in_src = 1 }} in_src {{ line = $0; while (match(line, /\"[^\"]*\"/)) {{ count++; val = substr(line, RSTART + 1, RLENGTH - 2); if (count == 2) {{ print val; exit }} line = substr(line, RSTART + RLENGTH) }} }}' \"$f\")\n      val=$(awk 'match($0, /\\(literal \\(int [0-9]+\\)\\)/) {{\n        s = substr($0, RSTART, RLENGTH)\n        sub(/\\(literal \\(int /, \"\", s)\n        sub(/\\)\\)/, \"\", s)\n        print s\n        exit\n      }}' \"$f\")\n      printf '%s=%s\\n' \"$rel\" \"$val\"\n    done | sort\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(emit_log),
    );
    write_executable(dir, &format!("faber-emit-{name}"), &script)
}

fn bare_command(plugin_dir: &Path, home_dir: &Path) -> Command {
    let mut cmd = Command::new(faber_bare());
    cmd.env("HOME", home_dir)
        .env("FABER_BARE_PLUGIN_DIR", plugin_dir)
        .env("PATH", "/usr/bin:/bin")
        .env_remove(PHASE_COUNTS_ENV)
        .env_remove("FABER_TOOLCHAIN_DIR")
        .env_remove("LIBRARY_HOME");
    cmd
}

fn line_count(path: &Path) -> usize {
    if !path.exists() {
        return 0;
    }
    fs::read_to_string(path)
        .expect("read counter file")
        .lines()
        .count()
}

fn write_two_module_package(root: &Path) {
    fs::create_dir_all(root.join("src")).expect("create two_pkg src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"two-pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write two-pkg faber.toml");
    fs::write(
        root.join("src/helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn helper_val() → signed {\n    return 10\n}\n",
    )
    .expect("write helper.fab");
    fs::write(
        root.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\"\n\nfn entry_val() → signed {\n    return 1\n}\n\nmain {\n}\n",
    )
    .expect("write main.fab");
}

fn write_diamond_package(root: &Path) {
    fs::create_dir_all(root.join("src")).expect("create diamond src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"diamond-pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write diamond faber.toml");
    fs::write(
        root.join("src/base.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn base_val() → signed {\n    return 5\n}\n",
    )
    .expect("write base.fab");
    fs::write(
        root.join("src/left.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./base\"\n\n@ public\nfn left_val() → signed {\n    return base.base_val() + 100\n}\n",
    )
    .expect("write left.fab");
    fs::write(
        root.join("src/right.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./base\"\n\n@ public\nfn right_val() → signed {\n    return base.base_val() + 200\n}\n",
    )
    .expect("write right.fab");
    fs::write(
        root.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./left\"\nimport from \"./right\"\n\nfn main_val() → signed {\n    return left.left_val() + right.right_val() + 1\n}\n\nmain {\n}\n",
    )
    .expect("write main.fab");
}

fn write_entryless_library_package(root: &Path) {
    fs::create_dir_all(root.join("src")).expect("create lib src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"lib-pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"lib-pkg\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .expect("write lib faber.toml");
    fs::write(
        root.join("src/base.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn base_val() → signed {\n    return 5\n}\n",
    )
    .expect("write lib base.fab");
    fs::write(
        root.join("src/left.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./base\"\n\n@ public\nfn left_val() → signed {\n    return base.base_val() + 100\n}\n",
    )
    .expect("write lib left.fab");
}

#[test]
fn pass_emit_package_entry_forms_diamond_library_and_phase_counts() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    fs::create_dir_all(&plugin_dir).expect("create plugin dir");
    fs::create_dir_all(&home_dir).expect("create home dir");

    let helper_add1_log = temp.path().join("helper_add1.count");
    let helper_double_log = temp.path().join("helper_double.count");
    let base_add1_log = temp.path().join("base_add1.count");
    let base_double_log = temp.path().join("base_double.count");
    let mockpkg_log = temp.path().join("mockpkg.count");

    install_pkg_literal_pass(
        &plugin_dir,
        "helper_add1",
        "helper.fab",
        "seg + 1",
        &helper_add1_log,
    );
    install_pkg_literal_pass(
        &plugin_dir,
        "helper_double",
        "helper.fab",
        "seg * 2",
        &helper_double_log,
    );
    install_pkg_literal_pass(
        &plugin_dir,
        "base_add1",
        "base.fab",
        "seg + 1",
        &base_add1_log,
    );
    install_pkg_literal_pass(
        &plugin_dir,
        "base_double",
        "base.fab",
        "seg * 2",
        &base_double_log,
    );
    install_mock_pkg_emitter(&plugin_dir, "mockpkg", true, &mockpkg_log);

    let two_pkg = temp.path().join("two-pkg");
    write_two_module_package(&two_pkg);

    let diamond_pkg = temp.path().join("diamond-pkg");
    write_diamond_package(&diamond_pkg);

    let lib_pkg = temp.path().join("lib-pkg");
    write_entryless_library_package(&lib_pkg);

    // 1. Two-module package: explicit `--package <entry.fab>`, directory input, and `faber.toml`
    //    manifest input all transform non-entry `src/helper.fab` (10 -> 11 -> 22) while keeping
    //    `src/main.fab` intact (=1), with exact phase counts (1 preflight analysis, 0 prepare
    //    analyses, 1 capability probe, 1 terminal emitter launch).
    let expected_two_out = "mockpkg:library=no;entry=src/main.fab\nhelper.fab=22\nmain.fab=1\n";
    let two_inputs: [(&str, Vec<String>); 3] = [
        (
            "explicit --package entry.fab",
            vec![
                "emit".into(),
                "--package".into(),
                "-p".into(),
                "helper_add1".into(),
                "--pass".into(),
                "helper_double".into(),
                "-t".into(),
                "mockpkg".into(),
                two_pkg.join("src/main.fab").display().to_string(),
            ],
        ),
        (
            "directory path",
            vec![
                "emit".into(),
                "--no-ir-cache".into(),
                "-p".into(),
                "helper_add1".into(),
                "-p".into(),
                "helper_double".into(),
                "-t".into(),
                "mockpkg".into(),
                two_pkg.display().to_string(),
            ],
        ),
        (
            "faber.toml manifest path",
            vec![
                "emit".into(),
                "--no-ir-cache".into(),
                "-p".into(),
                "helper_add1".into(),
                "-p".into(),
                "helper_double".into(),
                "-t".into(),
                "mockpkg".into(),
                two_pkg.join("faber.toml").display().to_string(),
            ],
        ),
    ];

    for (idx, (label, argv)) in two_inputs.iter().enumerate() {
        let counts_path = temp.path().join(format!("two-counts-{idx}.json"));
        let before_emit = line_count(&mockpkg_log);
        let out = bare_command(&plugin_dir, &home_dir)
            .env(PHASE_COUNTS_ENV, &counts_path)
            .args(argv)
            .output()
            .expect("run two-module package pass emit");
        assert!(
            out.status.success(),
            "{label} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8(out.stdout).expect("UTF-8 stdout"),
            expected_two_out,
            "{label} output mismatch"
        );
        assert_eq!(
            line_count(&mockpkg_log) - before_emit,
            1,
            "{label} must invoke terminal emitter exactly once"
        );
        let counts: serde_json::Value =
            serde_json::from_slice(&fs::read(&counts_path).expect("read phase counts"))
                .expect("parse phase counts JSON");
        assert_eq!(counts["package_mode"], true, "{label}");
        assert_eq!(counts["preflight"]["analyses"], 1, "{label}");
        assert_eq!(counts["prepare"]["analyses"], 0, "{label}");
        assert_eq!(counts["transport"]["prepare_subprocesses"], 0, "{label}");
        assert_eq!(counts["plugin"]["capability_probes"], 1, "{label}");
        assert_eq!(counts["plugin"]["launches"], 1, "{label}");
    }

    // 2. 4-module diamond (`main -> {left, right} -> base`): transform leaf `src/base.fab`
    //    with `[base_add1, base_double]` -> (5 + 1) * 2 = 12, leaving left/right/main intact.
    let diamond_counts_path = temp.path().join("diamond-counts.json");
    let before_emit = line_count(&mockpkg_log);
    let diamond_out = bare_command(&plugin_dir, &home_dir)
        .env(PHASE_COUNTS_ENV, &diamond_counts_path)
        .args([
            "emit",
            "-p",
            "base_add1",
            "-p",
            "base_double",
            "-t",
            "mockpkg",
        ])
        .arg(&diamond_pkg)
        .output()
        .expect("run 4-module diamond package pass emit");
    assert!(
        diamond_out.status.success(),
        "diamond package pass emit failed: {}",
        String::from_utf8_lossy(&diamond_out.stderr)
    );
    assert_eq!(
        String::from_utf8(diamond_out.stdout).expect("UTF-8 diamond stdout"),
        "mockpkg:library=no;entry=src/main.fab\nbase.fab=12\nleft.fab=100\nmain.fab=1\nright.fab=200\n"
    );
    assert_eq!(line_count(&mockpkg_log) - before_emit, 1);
    let diamond_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&diamond_counts_path).expect("read diamond counts"))
            .expect("parse diamond counts JSON");
    assert_eq!(diamond_counts["preflight"]["analyses"], 1);
    assert_eq!(diamond_counts["prepare"]["analyses"], 0);
    assert_eq!(diamond_counts["plugin"]["launches"], 1);

    // 3. Reversed diamond `[base_double, base_add1]` -> (5 * 2) + 1 = 11 with `--library` and `-o`.
    let diamond_lib_file = temp.path().join("out").join("diamond-lib.txt");
    let before_emit = line_count(&mockpkg_log);
    let diamond_lib_out = bare_command(&plugin_dir, &home_dir)
        .args([
            "emit",
            "--library",
            "-p",
            "base_double",
            "-p",
            "base_add1",
            "-t",
            "mockpkg",
            "-o",
        ])
        .arg(&diamond_lib_file)
        .arg(diamond_pkg.join("faber.toml"))
        .output()
        .expect("run diamond --library -o");
    assert!(
        diamond_lib_out.status.success(),
        "diamond --library -o failed: {}",
        String::from_utf8_lossy(&diamond_lib_out.stderr)
    );
    assert_eq!(
        fs::read_to_string(&diamond_lib_file).expect("read diamond-lib file"),
        "mockpkg:library=yes;entry=src/main.fab\nbase.fab=11\nleft.fab=100\nmain.fab=1\nright.fab=200\n"
    );
    assert_eq!(line_count(&mockpkg_log) - before_emit, 1);

    // 4. Entryless `[build] kind = "lib"` package with `--library` and `[base_add1, base_double]`.
    let before_emit = line_count(&mockpkg_log);
    let lib_out = bare_command(&plugin_dir, &home_dir)
        .args([
            "emit",
            "--library",
            "--package",
            "-p",
            "base_add1",
            "--pass",
            "base_double",
            "-t",
            "mockpkg",
        ])
        .arg(&lib_pkg)
        .output()
        .expect("run entryless library package pass emit");
    assert!(
        lib_out.status.success(),
        "entryless library package pass emit failed: {}",
        String::from_utf8_lossy(&lib_out.stderr)
    );
    assert_eq!(
        String::from_utf8(lib_out.stdout).expect("UTF-8 lib stdout"),
        "mockpkg:library=yes;entry=null\nbase.fab=12\nleft.fab=100\n"
    );
    assert_eq!(line_count(&mockpkg_log) - before_emit, 1);
}

#[test]
fn pass_emit_package_preflight_refusals_and_atomic_stage_failures() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    fs::create_dir_all(&plugin_dir).expect("create plugin dir");
    fs::create_dir_all(&home_dir).expect("create home dir");

    let pkg_add1_log = temp.path().join("pkg_add1.count");
    let unit_only_log = temp.path().join("unit_only.count");
    let refuse_log = temp.path().join("refuse.count");
    let bad_d1_log = temp.path().join("bad_d1.count");
    let mockpkg_log = temp.path().join("mockpkg.count");
    let mocksingle_log = temp.path().join("mocksingle.count");

    install_pkg_literal_pass(
        &plugin_dir,
        "pkg_add1",
        "helper.fab",
        "seg + 1",
        &pkg_add1_log,
    );
    install_pkg_raw_pass(&plugin_dir, "unit_only", false, "cat", &unit_only_log);
    install_pkg_raw_pass(
        &plugin_dir,
        "pkg_refuse",
        true,
        "printf '{\"protocol_version\":1,\"kind\":\"refusal\",\"category\":\"pass\",\"target\":\"pkg_refuse\",\"message\":\"intentional stage-2 refusal\"}\\n' >&2\nexit 65",
        &refuse_log,
    );
    install_pkg_raw_pass(
        &plugin_dir,
        "pkg_bad_d1",
        true,
        "in_dir=\"$3\"\nout_dir=\"$5\"\ncp \"$in_dir\"/module-*.fab \"$out_dir/\"\nsed 's/\"imports\":\\[[^]]*\\]/\"imports\":[]/g' \"$in_dir/package.json\" > \"$out_dir/package.json\"",
        &bad_d1_log,
    );
    install_mock_pkg_emitter(&plugin_dir, "mockpkg", true, &mockpkg_log);
    install_mock_pkg_emitter(&plugin_dir, "mocksingle", false, &mocksingle_log);

    let two_pkg = temp.path().join("two-pkg");
    write_two_module_package(&two_pkg);

    // 1. Preflight refusals BEFORE any pass `transform` executes:
    //    - single-unit-only pass (`supports_package: false`) against package input
    //    - single-unit-only terminal (`supports_package: false`) against package input
    //    - built-in `-t hir` against package input (with package-capable pass!)
    let preflight_cases: Vec<Vec<String>> = vec![
        vec![
            "emit".into(),
            "-p".into(),
            "pkg_add1".into(),
            "-p".into(),
            "unit_only".into(),
            "-t".into(),
            "mockpkg".into(),
            two_pkg.display().to_string(),
        ],
        vec![
            "emit".into(),
            "--package".into(),
            "-p".into(),
            "unit_only".into(),
            "-t".into(),
            "mockpkg".into(),
            two_pkg.join("src/main.fab").display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "pkg_add1".into(),
            "-t".into(),
            "mocksingle".into(),
            two_pkg.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "pkg_add1".into(),
            "-t".into(),
            "hir".into(),
            two_pkg.display().to_string(),
        ],
        vec![
            "emit".into(),
            "-p".into(),
            "pkg_add1".into(),
            "-t".into(),
            "hir".into(),
            two_pkg.join("faber.toml").display().to_string(),
        ],
        vec![
            "emit".into(),
            "--package".into(),
            "-p".into(),
            "pkg_add1".into(),
            "-t".into(),
            "hir".into(),
            two_pkg.join("src/main.fab").display().to_string(),
        ],
    ];

    for argv in &preflight_cases {
        let out = bare_command(&plugin_dir, &home_dir)
            .args(argv)
            .output()
            .expect("run preflight refusal case");
        assert!(
            !out.status.success(),
            "preflight-incompatible route should fail: {argv:?}"
        );
    }
    assert_eq!(
        line_count(&pkg_add1_log),
        0,
        "pkg_add1 transform must not execute when preflight refuses"
    );
    assert_eq!(
        line_count(&unit_only_log),
        0,
        "unit_only transform must not execute when preflight refuses"
    );
    assert_eq!(line_count(&mockpkg_log), 0);
    assert_eq!(line_count(&mocksingle_log), 0);

    // 2. Multi-stage chain where stage 1 succeeds (`pkg_add1`) and stage 2 fails (`pkg_refuse`)
    //    or fails D1 validation (`pkg_bad_d1`):
    //    - non-zero exit
    //    - ZERO terminal emitter dispatches
    //    - pre-existing `-o <sentinel>` remains completely untouched (no mixed output)
    let sentinel = temp.path().join("sentinel.out");
    fs::write(&sentinel, "SENTINEL_UNTOUCHED\n").expect("write sentinel");

    for stage2 in ["pkg_refuse", "pkg_bad_d1"] {
        let before_stage1 = line_count(&pkg_add1_log);
        let out = bare_command(&plugin_dir, &home_dir)
            .args([
                "emit", "-p", "pkg_add1", "-p", stage2, "-t", "mockpkg", "-o",
            ])
            .arg(&sentinel)
            .arg(&two_pkg)
            .output()
            .expect("run stage-2 failing package pipeline");
        assert!(
            !out.status.success(),
            "stage-2 failure `{stage2}` must exit non-zero"
        );
        assert_eq!(
            line_count(&pkg_add1_log) - before_stage1,
            1,
            "stage 1 should have executed once before stage 2 `{stage2}` failed"
        );
        assert_eq!(
            line_count(&mockpkg_log),
            0,
            "terminal emitter must have ZERO dispatches after `{stage2}` fails"
        );
        assert_eq!(
            fs::read_to_string(&sentinel).expect("read sentinel"),
            "SENTINEL_UNTOUCHED\n",
            "sentinel file must stay untouched when `{stage2}` fails"
        );
    }
}

#[cfg(unix)]
mod real_package_parity_f1 {
    use std::collections::BTreeMap;
    use std::fs;
    use std::io::Read as _;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use faber_cli::ir_driver::emitter_package::prepare_sealed_hir_package_for_target;
    use faber_cli::ir_driver::linked_pass::{
        PackagePassPipelineErrorKind, SealedHirPackage, execute_package_pass_pipeline,
        execute_package_pass_pipeline_tracked,
    };
    use faber_cli::ir_driver::pass_plan::{PassPlanOptions, plan_hir_pass_chain_with};
    use faber_cli::ir_driver::pass_process::TransformLimits;
    use faber_emitter_protocol::PROTOCOL_MAJOR;
    use faber_emitter_protocol::faber_emitter_api::{
        EmitterError, EmitterOptions, EmitterRequest, InProcessEmitter, InProcessPass, PassInput,
        PassOutput, PassRequest, register_pass_if_absent,
    };
    use radix_hir::{HirExpressionKind, HirItemKind, HirLiteral, HirStatementKind};
    use radix_hir_fhir::pass_package::{PackagePassDelta, PassPackageErrorKind};
    use radix_hir_fhir::{
        ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap, HirArtifact,
        SCHEMA_VERSION, wire_shape_hash,
    };

    use super::{bare_command, faber_bare, shell_quote, write_executable};

    const SHIM_VERB_ENV: &str = "FABER_PASS_PKG_SWIFT_VERB";
    const SHIM_LIB_ENV: &str = "FABER_PASS_PKG_SWIFT_LIB";
    const SHIM_DIR_ENV: &str = "FABER_PASS_PKG_SWIFT_DIR";
    const SHIM_OUT_ENV: &str = "FABER_PASS_PKG_SWIFT_OUT";
    const SHIM_ERR_ENV: &str = "FABER_PASS_PKG_SWIFT_ERR";

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/faber has workspace root")
            .to_path_buf()
    }

    fn build_pure_faber_pass(
        native_home: &Path,
        pkg_dir: &Path,
        out_dir: &Path,
        bin_name: &str,
    ) -> PathBuf {
        let output = Command::new(faber_bare())
            .args(["build", "-t", "clif", "--library-home"])
            .arg(native_home)
            .arg("--out-dir")
            .arg(out_dir)
            .arg(pkg_dir)
            .output()
            .expect("build pure-Faber pass binary");
        assert!(
            output.status.success(),
            "failed to build {bin_name}:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let built = out_dir.join(bin_name);
        assert!(
            built.is_file(),
            "expected built pass executable at {}",
            built.display()
        );
        built
    }

    fn install_counting_pass_wrapper(
        plugin_dir: &Path,
        pass_name: &str,
        real_bin: &Path,
        log_path: &Path,
    ) -> PathBuf {
        let script = format!(
            "#!/bin/sh\nprintf '%s\\n' \"$1\" >> {}\nexec {} \"$@\"\n",
            shell_quote(log_path),
            shell_quote(real_bin),
        );
        write_executable(plugin_dir, &format!("faber-pass-{pass_name}"), &script)
    }

    fn install_swift_pkg_emitter_shim(
        plugin_dir: &Path,
        io_dir: &Path,
        log_path: &Path,
    ) -> PathBuf {
        fs::create_dir_all(io_dir).expect("create swift shim io dir");
        let test_exe = std::env::current_exe().expect("current integration test binary");
        let script = format!(
            "#!/bin/sh\nverb=\"$1\"\nshift || true\nprintf '%s\\n' \"$verb\" >> {log}\nlib=0\npkg_dir=\"\"\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"--library\" ]; then\n    lib=1\n  else\n    pkg_dir=\"$arg\"\n  fi\ndone\nout_file={io}/out.$$\nerr_file={io}/err.$$\n{v_env}=\"$verb\" {l_env}=\"$lib\" {d_env}=\"$pkg_dir\" {o_env}=\"$out_file\" {e_env}=\"$err_file\" {exe} --exact pass_emit_package::real_package_parity_f1::swift_pkg_shim --nocapture >/dev/null 2>&1\nrc=$?\nif [ -f \"$out_file\" ]; then cat \"$out_file\"; fi\nif [ -f \"$err_file\" ]; then cat \"$err_file\" >&2; fi\nexit \"$rc\"\n",
            log = shell_quote(log_path),
            io = shell_quote(io_dir),
            v_env = SHIM_VERB_ENV,
            l_env = SHIM_LIB_ENV,
            d_env = SHIM_DIR_ENV,
            o_env = SHIM_OUT_ENV,
            e_env = SHIM_ERR_ENV,
            exe = shell_quote(&test_exe),
        );
        write_executable(plugin_dir, "faber-emit-swift", &script)
    }

    fn count_verb(log_path: &Path, verb: &str) -> usize {
        if !log_path.exists() {
            return 0;
        }
        fs::read_to_string(log_path)
            .expect("read invocation log")
            .lines()
            .filter(|line| *line == verb)
            .count()
    }

    fn emit_swift_sealed(sealed: &SealedHirPackage) -> String {
        let payload = (sealed.package.clone(), sealed.artifacts.clone());
        let req = EmitterRequest::emit_sealed_ir(&payload).with_options(EmitterOptions::default());
        let emitted = faber_emit_swift::PLUGIN
            .execute(req)
            .expect("in-process Swift sealed-IR package emit succeeds");
        String::from_utf8(emitted.bytes).expect("UTF-8 Swift output")
    }

    fn extract_swift_fn_body(swift_code: &str, fn_name: &str) -> String {
        let marker = format!("func {fn_name}()");
        let start = swift_code
            .find(&marker)
            .unwrap_or_else(|| panic!("missing `{marker}` in Swift output:\n{swift_code}"));
        let rest = &swift_code[start..];
        let end = rest.find("\n}").map_or(rest.len(), |idx| idx + 2);
        rest[..end].to_owned()
    }

    fn rewrite_target_return_add_one(
        sealed: &SealedHirPackage,
    ) -> Result<SealedHirPackage, EmitterError> {
        let mut next = sealed.clone();
        let mut matches = 0usize;
        for artifact in &mut next.artifacts {
            let mut unit_matched = false;
            for item in &mut artifact.hir.items {
                if let HirItemKind::Function(func) = &mut item.kind
                    && artifact
                        .interner
                        .get(func.name.0 as usize)
                        .is_some_and(|name| name == "target")
                {
                    let Some(body) = func.body.as_mut() else {
                        return Err(EmitterError::usage(
                            "add-one-linked",
                            "target() missing body",
                        ));
                    };
                    let Some(stmt) = body.statements.first_mut() else {
                        return Err(EmitterError::usage(
                            "add-one-linked",
                            "target() missing return statement",
                        ));
                    };
                    let HirStatementKind::Return(Some(expr)) = &mut stmt.kind else {
                        return Err(EmitterError::usage(
                            "add-one-linked",
                            "target() first statement is not return",
                        ));
                    };
                    let HirExpressionKind::Literal(HirLiteral::Int(val)) = expr.kind else {
                        return Err(EmitterError::usage(
                            "add-one-linked",
                            "target() return is not int literal",
                        ));
                    };
                    expr.kind = HirExpressionKind::Literal(HirLiteral::Int(val + 1));
                    unit_matched = true;
                }
            }
            if unit_matched {
                matches += 1;
            }
        }
        if matches != 1 {
            return Err(EmitterError::usage(
                "add-one-linked",
                format!("expected exactly 1 target() match across package, found {matches}"),
            ));
        }
        Ok(next)
    }

    fn read_target_return_int(artifacts: &[HirArtifact]) -> Option<u64> {
        for artifact in artifacts {
            for item in &artifact.hir.items {
                if let HirItemKind::Function(func) = &item.kind
                    && artifact
                        .interner
                        .get(func.name.0 as usize)
                        .is_some_and(|name| name == "target")
                    && let Some(body) = &func.body
                    && let Some(stmt) = body.statements.first()
                    && let HirStatementKind::Return(Some(expr)) = &stmt.kind
                    && let HirExpressionKind::Literal(HirLiteral::Int(val)) = expr.kind
                {
                    return Some(val);
                }
            }
        }
        None
    }

    fn pass_caps_json(name: &str) -> String {
        let shape = wire_shape_hash();
        format!(
            r#"{{"protocol_version":{PROTOCOL_MAJOR},"role":"pass","name":"{name}","description":"linked package pass {name}","supports_package":true,"deterministic":true,"cacheable":true,"input":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}}}}"#,
        )
    }

    #[derive(Clone, Copy)]
    enum LinkedPkgKind {
        Identity,
        AddOne,
        RedirectInterfaceIdentity,
    }

    struct LinkedPkgPass {
        name: &'static str,
        kind: LinkedPkgKind,
        calls: AtomicU64,
    }

    impl LinkedPkgPass {
        const fn new(name: &'static str, kind: LinkedPkgKind) -> Self {
            Self {
                name,
                kind,
                calls: AtomicU64::new(0),
            }
        }
    }

    impl InProcessPass for LinkedPkgPass {
        fn name(&self) -> &'static str {
            self.name
        }

        fn supports_sealed_ir(&self) -> bool {
            true
        }

        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok(pass_caps_json(self.name))
        }

        fn transform(&self, request: PassRequest<'_>) -> Result<PassOutput, EmitterError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let PassInput::SealedIr(any) = request.input else {
                return Err(EmitterError::usage(self.name, "expected sealed IR input"));
            };
            let input = any
                .downcast_ref::<SealedHirPackage>()
                .ok_or_else(|| EmitterError::usage(self.name, "expected SealedHirPackage"))?;

            match self.kind {
                LinkedPkgKind::Identity => Ok(PassOutput::Unchanged),
                LinkedPkgKind::AddOne => {
                    let next = rewrite_target_return_add_one(input)?;
                    Ok(PassOutput::SealedIr(Box::new(next)))
                }
                LinkedPkgKind::RedirectInterfaceIdentity => {
                    let mut bad = input.clone();
                    for artifact in &mut bad.artifacts {
                        if let Some((_, iface)) = artifact.resolver.file_interfaces.first_mut()
                            && let Some(identity) = iface.identity.as_mut()
                        {
                            identity.module_path = vec!["forged_owner".to_owned()];
                            break;
                        }
                    }
                    Ok(PassOutput::SealedIr(Box::new(bad)))
                }
            }
        }
    }

    static LINKED_IDENTITY: LinkedPkgPass =
        LinkedPkgPass::new("lp-pkg-identity-4870", LinkedPkgKind::Identity);
    static LINKED_ADD_ONE: LinkedPkgPass =
        LinkedPkgPass::new("lp-pkg-add-one-4870", LinkedPkgKind::AddOne);
    static LINKED_NEG_ADD_ONE: LinkedPkgPass =
        LinkedPkgPass::new("lp-pkg-neg-add-one-4870", LinkedPkgKind::AddOne);
    static LINKED_FORGE_IFACE: LinkedPkgPass = LinkedPkgPass::new(
        "lp-pkg-forge-iface-4870",
        LinkedPkgKind::RedirectInterfaceIdentity,
    );

    fn register_f1_passes() {
        let _ = register_pass_if_absent(&LINKED_IDENTITY);
        let _ = register_pass_if_absent(&LINKED_ADD_ONE);
        let _ = register_pass_if_absent(&LINKED_NEG_ADD_ONE);
        let _ = register_pass_if_absent(&LINKED_FORGE_IFACE);
    }

    #[test]
    fn swift_pkg_shim() {
        let Some(verb) = std::env::var_os(SHIM_VERB_ENV) else {
            return;
        };
        let verb = verb.to_string_lossy();
        let out_path = PathBuf::from(std::env::var_os(SHIM_OUT_ENV).expect("shim out path"));
        let err_path = PathBuf::from(std::env::var_os(SHIM_ERR_ENV).expect("shim err path"));

        match verb.as_ref() {
            "capabilities" => {
                let caps = faber_emit_swift::PLUGIN
                    .capabilities_json()
                    .expect("swift capabilities");
                fs::write(&out_path, caps).expect("write swift capabilities");
                std::process::exit(0);
            }
            "emit" => {
                let library = std::env::var_os(SHIM_LIB_ENV).is_some_and(|val| val == "1");
                let options = EmitterOptions {
                    library,
                    ..EmitterOptions::default()
                };
                let pkg_dir = std::env::var_os(SHIM_DIR_ENV)
                    .map(|val| val.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let result = if !pkg_dir.is_empty() && Path::new(&pkg_dir).is_dir() {
                    let req =
                        EmitterRequest::emit_package_dir(Path::new(&pkg_dir)).with_options(options);
                    faber_emit_swift::PLUGIN.execute(req)
                } else {
                    let mut input = String::new();
                    std::io::stdin()
                        .read_to_string(&mut input)
                        .expect("read stdin in swift shim");
                    let req = EmitterRequest::emit_document(&input).with_options(options);
                    faber_emit_swift::PLUGIN.execute(req)
                };
                match result {
                    Ok(payload) => {
                        fs::write(&out_path, &payload.bytes).expect("write swift output");
                        std::process::exit(0);
                    }
                    Err(err) => {
                        fs::write(&err_path, err.to_stderr_bytes()).expect("write swift refusal");
                        std::process::exit(i32::from(err.status()));
                    }
                }
            }
            other => {
                let msg = format!(
                    "{{\"kind\":\"refusal\",\"category\":\"usage\",\"issue\":\"swift_usage_error\",\"target\":\"swift\",\"shape\":\"cli\",\"message\":\"unexpected verb: {other}\"}}\n"
                );
                fs::write(&err_path, msg).expect("write usage error");
                std::process::exit(64);
            }
        }
    }

    #[test]
    fn pass_emit_package_real_faber_parity_and_mixed_swift_equivalence() {
        register_f1_passes();
        let root = workspace_root();
        let native_home = root.join("native");
        let two_fixture = native_home.join("passes/fixtures/two-module");
        let diamond_fixture = native_home.join("passes/fixtures/diamond");

        let temp = tempfile::tempdir().expect("create temp dir");
        let raw_passes = temp.path().join("raw-passes");
        let plugin_dir = temp.path().join("plugins");
        let home_dir = temp.path().join("home");
        let shim_io = temp.path().join("swift-shim-io");
        fs::create_dir_all(&raw_passes).expect("create raw passes dir");
        fs::create_dir_all(&plugin_dir).expect("create plugin dir");
        fs::create_dir_all(&home_dir).expect("create home dir");

        let id_bin = build_pure_faber_pass(
            &native_home,
            &native_home.join("passes/identity"),
            &raw_passes,
            "faber-pass-identity",
        );
        let add_one_bin = build_pure_faber_pass(
            &native_home,
            &native_home.join("passes/add-one"),
            &raw_passes,
            "faber-pass-add-one",
        );

        let id_log = temp.path().join("identity.log");
        let add_one_log = temp.path().join("add-one.log");
        let swift_log = temp.path().join("swift.log");
        install_counting_pass_wrapper(&plugin_dir, "identity", &id_bin, &id_log);
        install_counting_pass_wrapper(&plugin_dir, "add-one", &add_one_bin, &add_one_log);
        install_swift_pkg_emitter_shim(&plugin_dir, &shim_io, &swift_log);

        let plan_opts = PassPlanOptions {
            pass_search_dirs: Some(vec![plugin_dir.clone()]),
            resolve_linked_with_search_dirs: true,
            emitter_search_dirs: Some(vec![plugin_dir.clone()]),
            ..PassPlanOptions::default()
        };

        let fixtures: [(&str, &Path, &str, u64, &str, &str, u64); 2] = [
            (
                "two-module",
                &two_fixture,
                "src/helper.fab",
                10,
                "control",
                "return 100",
                100,
            ),
            (
                "diamond",
                &diamond_fixture,
                "src/base.fab",
                5,
                "base_control",
                "return 50",
                50,
            ),
        ];

        for (
            label,
            fixture_dir,
            target_rel,
            initial_target,
            control_fn,
            control_stmt,
            _control_val,
        ) in fixtures
        {
            let fixture_str = fixture_dir.display().to_string();
            let prepared =
                prepare_sealed_hir_package_for_target(&fixture_str, Some(&native_home), "swift")
                    .unwrap_or_else(|err| panic!("prepare {label} failed: {err}"));
            let module_count = prepared.artifacts.len() as u64;
            assert_eq!(
                read_target_return_int(&prepared.artifacts),
                Some(initial_target)
            );

            // 1. Byte-identical parity: no-pass CLI vs no-pass sealed vs external real `identity` vs linked `identity`.
            let nopass_cli_out = bare_command(&plugin_dir, &home_dir)
                .args(["emit", "-t", "swift"])
                .arg(fixture_dir)
                .output()
                .expect("run no-pass swift emit");
            assert!(
                nopass_cli_out.status.success(),
                "{label} no-pass swift emit failed: {}",
                String::from_utf8_lossy(&nopass_cli_out.stderr)
            );
            let swift_nopass_cli =
                String::from_utf8(nopass_cli_out.stdout).expect("UTF-8 no-pass Swift");
            let swift_nopass_sealed = emit_swift_sealed(&prepared);
            assert_eq!(
                swift_nopass_cli, swift_nopass_sealed,
                "{label}: CLI no-pass vs sealed-IR no-pass Swift mismatch"
            );

            let prev_id = count_verb(&id_log, "transform");
            let prev_swift = count_verb(&swift_log, "emit");
            let ext_id_out = bare_command(&plugin_dir, &home_dir)
                .args(["emit", "--package", "-p", "identity", "-t", "swift"])
                .arg(fixture_dir)
                .output()
                .expect("run external identity swift emit");
            assert!(
                ext_id_out.status.success(),
                "{label} external identity failed: {}",
                String::from_utf8_lossy(&ext_id_out.stderr)
            );
            assert_eq!(
                count_verb(&id_log, "transform") - prev_id,
                1,
                "{label}: identity must execute once per package"
            );
            assert_eq!(count_verb(&swift_log, "emit") - prev_swift, 1);
            let swift_ext_id =
                String::from_utf8(ext_id_out.stdout).expect("UTF-8 external identity Swift");
            assert_eq!(
                swift_ext_id, swift_nopass_cli,
                "{label}: external identity Swift must be byte-identical to no-pass"
            );

            let linked_id_plan =
                plan_hir_pass_chain_with(&[LINKED_IDENTITY.name], "swift", true, &plan_opts)
                    .expect("plan linked identity");
            let (linked_id_out, linked_id_cnt) = execute_package_pass_pipeline_tracked(
                &linked_id_plan,
                &prepared.package,
                &prepared.artifacts,
                None,
                TransformLimits::default(),
            )
            .expect("linked identity pipeline succeeds");
            assert_eq!(linked_id_cnt.sexp_encodes, 0);
            assert_eq!(linked_id_cnt.sexp_decodes, 0);
            assert_eq!(linked_id_cnt.linked_sealed_calls, 1);
            assert_eq!(linked_id_cnt.external_process_calls, 0);
            assert_eq!(linked_id_out.stages[0].delta, PackagePassDelta::Identity);
            let swift_linked_id = emit_swift_sealed(&SealedHirPackage {
                package: linked_id_out.package,
                artifacts: linked_id_out.artifacts,
            });
            assert_eq!(
                swift_linked_id, swift_nopass_cli,
                "{label}: linked identity Swift must be byte-identical to no-pass"
            );

            // 2. Real external `faber-pass-add-one` on normal compiler path (`--package -p add-one -t swift`).
            let prev_add = count_verb(&add_one_log, "transform");
            let prev_swift = count_verb(&swift_log, "emit");
            let ext_add1_out = bare_command(&plugin_dir, &home_dir)
                .args(["emit", "--package", "-p", "add-one", "-t", "swift"])
                .arg(fixture_dir)
                .output()
                .expect("run external add-one swift emit");
            assert!(
                ext_add1_out.status.success(),
                "{label} external add-one failed: {}",
                String::from_utf8_lossy(&ext_add1_out.stderr)
            );
            assert_eq!(
                count_verb(&add_one_log, "transform") - prev_add,
                1,
                "{label}: add-one must execute once per package"
            );
            assert_eq!(count_verb(&swift_log, "emit") - prev_swift, 1);
            let swift_ext_add1 =
                String::from_utf8(ext_add1_out.stdout).expect("UTF-8 external add-one Swift");

            let expected_after_one = initial_target + 1;
            let target_body_after_one = extract_swift_fn_body(&swift_ext_add1, "target");
            assert!(
                target_body_after_one.contains(&format!("return {expected_after_one}")),
                "{label}: expected `return {expected_after_one}` in target():\n{target_body_after_one}"
            );
            assert_eq!(
                extract_swift_fn_body(&swift_ext_add1, control_fn),
                extract_swift_fn_body(&swift_nopass_cli, control_fn),
                "{label}: control helper `{control_fn}` must stay identical"
            );
            assert!(
                extract_swift_fn_body(&swift_ext_add1, control_fn).contains(control_stmt),
                "{label}: control helper must retain `{control_stmt}`"
            );
            assert_eq!(
                extract_swift_fn_body(&swift_ext_add1, "entry_control"),
                extract_swift_fn_body(&swift_nopass_cli, "entry_control"),
                "{label}: entry_control() must stay identical"
            );

            // 3. Mixed linked + external package chains via `execute_package_pass_pipeline_tracked`.
            let mixed_id_add1_plan = plan_hir_pass_chain_with(
                &[LINKED_IDENTITY.name, "add-one"],
                "swift",
                true,
                &plan_opts,
            )
            .expect("plan [linked-identity, external-add-one]");
            let prev_add = count_verb(&add_one_log, "transform");
            let (mixed1_out, mixed1_cnt) = execute_package_pass_pipeline_tracked(
                &mixed_id_add1_plan,
                &prepared.package,
                &prepared.artifacts,
                None,
                TransformLimits::default(),
            )
            .expect("mixed [linked-identity, external-add-one] succeeds");
            assert_eq!(count_verb(&add_one_log, "transform") - prev_add, 1);
            assert_eq!(mixed1_cnt.linked_sealed_calls, 1);
            assert_eq!(mixed1_cnt.external_process_calls, 1);
            assert_eq!(mixed1_cnt.sexp_encodes, module_count);
            assert_eq!(mixed1_cnt.sexp_decodes, module_count);
            assert_eq!(mixed1_out.stages[0].delta, PackagePassDelta::Identity);
            assert_eq!(
                mixed1_out.stages[1].delta,
                PackagePassDelta::Transformed {
                    edited_modules: vec![target_rel.to_owned()],
                }
            );
            assert_eq!(
                read_target_return_int(&mixed1_out.artifacts),
                Some(expected_after_one)
            );
            let swift_mixed1 = emit_swift_sealed(&SealedHirPackage {
                package: mixed1_out.package,
                artifacts: mixed1_out.artifacts,
            });
            assert_eq!(
                swift_mixed1, swift_ext_add1,
                "{label}: mixed [linked-identity, external-add-one] must match external add-one Swift"
            );

            let mixed_add1_linked_plan = plan_hir_pass_chain_with(
                &["add-one", LINKED_ADD_ONE.name],
                "swift",
                true,
                &plan_opts,
            )
            .expect("plan [external-add-one, linked-add-one]");
            let prev_add = count_verb(&add_one_log, "transform");
            let (mixed2_out, mixed2_cnt) = execute_package_pass_pipeline_tracked(
                &mixed_add1_linked_plan,
                &prepared.package,
                &prepared.artifacts,
                None,
                TransformLimits::default(),
            )
            .expect("mixed [external-add-one, linked-add-one] succeeds");
            assert_eq!(count_verb(&add_one_log, "transform") - prev_add, 1);
            assert_eq!(mixed2_cnt.linked_sealed_calls, 1);
            assert_eq!(mixed2_cnt.external_process_calls, 1);
            assert_eq!(
                mixed2_out.stages[0].delta,
                PackagePassDelta::Transformed {
                    edited_modules: vec![target_rel.to_owned()],
                }
            );
            assert_eq!(
                mixed2_out.stages[1].delta,
                PackagePassDelta::Transformed {
                    edited_modules: vec![target_rel.to_owned()],
                }
            );
            let expected_after_two = initial_target + 2;
            assert_eq!(
                read_target_return_int(&mixed2_out.artifacts),
                Some(expected_after_two)
            );
            let swift_mixed2 = emit_swift_sealed(&SealedHirPackage {
                package: mixed2_out.package,
                artifacts: mixed2_out.artifacts,
            });

            // Compare against running external `add-one` twice (`-p add-one -p add-one`): 2 invocations, byte-identical Swift.
            let prev_add = count_verb(&add_one_log, "transform");
            let prev_swift = count_verb(&swift_log, "emit");
            let double_ext_out = bare_command(&plugin_dir, &home_dir)
                .args([
                    "emit",
                    "--package",
                    "-p",
                    "add-one",
                    "-p",
                    "add-one",
                    "-t",
                    "swift",
                ])
                .arg(fixture_dir)
                .output()
                .expect("run -p add-one -p add-one swift emit");
            assert!(
                double_ext_out.status.success(),
                "{label} -p add-one -p add-one failed: {}",
                String::from_utf8_lossy(&double_ext_out.stderr)
            );
            assert_eq!(
                count_verb(&add_one_log, "transform") - prev_add,
                2,
                "{label}: two occurrences of add-one must invoke binary twice"
            );
            assert_eq!(count_verb(&swift_log, "emit") - prev_swift, 1);
            let swift_double_ext =
                String::from_utf8(double_ext_out.stdout).expect("UTF-8 double add-one Swift");
            assert_eq!(
                swift_double_ext, swift_mixed2,
                "{label}: mixed [external add-one, linked add-one] must match external [add-one, add-one] Swift"
            );
            assert!(
                extract_swift_fn_body(&swift_mixed2, "target")
                    .contains(&format!("return {expected_after_two}"))
            );
            assert_eq!(
                extract_swift_fn_body(&swift_mixed2, control_fn),
                extract_swift_fn_body(&swift_nopass_cli, control_fn)
            );
            assert_eq!(
                extract_swift_fn_body(&swift_mixed2, "entry_control"),
                extract_swift_fn_body(&swift_nopass_cli, "entry_control")
            );
        }
    }

    #[test]
    fn pass_emit_package_real_binary_negative_controls_and_sentinel() {
        register_f1_passes();
        let root = workspace_root();
        let native_home = root.join("native");
        let two_fixture = native_home.join("passes/fixtures/two-module");
        let diamond_fixture = native_home.join("passes/fixtures/diamond");

        let temp = tempfile::tempdir().expect("create temp dir");
        let raw_passes = temp.path().join("raw-passes");
        let plugin_dir = temp.path().join("plugins");
        let home_dir = temp.path().join("home");
        let shim_io = temp.path().join("swift-shim-io");
        fs::create_dir_all(&raw_passes).expect("create raw passes dir");
        fs::create_dir_all(&plugin_dir).expect("create plugin dir");
        fs::create_dir_all(&home_dir).expect("create home dir");

        let id_bin = build_pure_faber_pass(
            &native_home,
            &native_home.join("passes/identity"),
            &raw_passes,
            "faber-pass-identity",
        );
        let double_bin = build_pure_faber_pass(
            &native_home,
            &native_home.join("passes/double"),
            &raw_passes,
            "faber-pass-double",
        );

        let double_log = temp.path().join("double.log");
        let drop_mod_log = temp.path().join("drop_mod.log");
        let bad_own_log = temp.path().join("bad_own.log");
        let swift_log = temp.path().join("swift.log");

        // 1. Real `faber-pass-double` advertises `supports_package: false`.
        install_counting_pass_wrapper(&plugin_dir, "double", &double_bin, &double_log);

        // 2. Real `faber-pass-identity` wrapped in its own plugin dir to drop `module-0.fab` from `--out-dir`.
        let drop_mod_plugin_dir = temp.path().join("plugins-drop-mod");
        fs::create_dir_all(&drop_mod_plugin_dir).expect("create drop-mod plugin dir");
        let drop_mod_script = format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then\n  exec {} capabilities\nfi\nprintf '%s\\n' \"$1\" >> {}\n{} \"$@\"\nrc=$?\nif [ \"$rc\" -ne 0 ]; then exit \"$rc\"; fi\nout_dir=\"$5\"\nrm -f \"$out_dir/module-0.fab\"\n",
            shell_quote(&id_bin),
            shell_quote(&drop_mod_log),
            shell_quote(&id_bin),
        );
        write_executable(
            &drop_mod_plugin_dir,
            "faber-pass-identity",
            &drop_mod_script,
        );
        install_swift_pkg_emitter_shim(&drop_mod_plugin_dir, &shim_io, &swift_log);

        // 3. Real `faber-pass-identity` wrapped in its own plugin dir to alter `imports` ownership in `$out_dir/package.json`.
        let bad_own_plugin_dir = temp.path().join("plugins-bad-own");
        fs::create_dir_all(&bad_own_plugin_dir).expect("create bad-own plugin dir");
        let bad_own_script = format!(
            "#!/bin/sh\nif [ \"$1\" = \"capabilities\" ]; then\n  exec {} capabilities\nfi\nprintf '%s\\n' \"$1\" >> {}\n{} \"$@\"\nrc=$?\nif [ \"$rc\" -ne 0 ]; then exit \"$rc\"; fi\nout_dir=\"$5\"\nsed 's/\"imports\":\\[[^]]*\\]/\"imports\":[]/g' \"$out_dir/package.json\" > \"$out_dir/package.json.tmp\" && mv \"$out_dir/package.json.tmp\" \"$out_dir/package.json\"\n",
            shell_quote(&id_bin),
            shell_quote(&bad_own_log),
            shell_quote(&id_bin),
        );
        write_executable(&bad_own_plugin_dir, "faber-pass-identity", &bad_own_script);
        install_swift_pkg_emitter_shim(&bad_own_plugin_dir, &shim_io, &swift_log);

        install_swift_pkg_emitter_shim(&plugin_dir, &shim_io, &swift_log);

        let sentinel = temp.path().join("sentinel.swift");
        fs::write(&sentinel, "SENTINEL_UNTOUCHED\n").expect("write sentinel");

        // Negative control A: unsupported mode (`supports_package: false` real binary on `--package`).
        let out_unsupported = bare_command(&plugin_dir, &home_dir)
            .args(["emit", "--package", "-p", "double", "-t", "swift", "-o"])
            .arg(&sentinel)
            .arg(&two_fixture)
            .output()
            .expect("run unsupported package pass");
        assert!(
            !out_unsupported.status.success(),
            "supports_package=false pass must be refused on package emit"
        );
        assert_eq!(count_verb(&double_log, "transform"), 0);
        assert_eq!(count_verb(&swift_log, "emit"), 0);
        assert_eq!(
            fs::read_to_string(&sentinel).expect("read sentinel"),
            "SENTINEL_UNTOUCHED\n"
        );

        // Negative control B: missing module in output dir.
        let out_missing_mod = bare_command(&drop_mod_plugin_dir, &home_dir)
            .args(["emit", "--package", "-p", "identity", "-t", "swift", "-o"])
            .arg(&sentinel)
            .arg(&two_fixture)
            .output()
            .expect("run missing output module pass");
        assert!(
            !out_missing_mod.status.success(),
            "missing module in output dir must be refused"
        );
        assert_eq!(count_verb(&drop_mod_log, "transform"), 1);
        assert_eq!(count_verb(&swift_log, "emit"), 0);
        assert_eq!(
            fs::read_to_string(&sentinel).expect("read sentinel"),
            "SENTINEL_UNTOUCHED\n"
        );

        // Negative control C: altered dependency/ownership metadata in output `package.json`.
        let out_bad_own = bare_command(&bad_own_plugin_dir, &home_dir)
            .args(["emit", "--package", "-p", "identity", "-t", "swift", "-o"])
            .arg(&sentinel)
            .arg(&two_fixture)
            .output()
            .expect("run bad ownership pass");
        assert!(
            !out_bad_own.status.success(),
            "altered import/ownership graph in output must be refused"
        );
        assert_eq!(count_verb(&bad_own_log, "transform"), 1);
        assert_eq!(count_verb(&swift_log, "emit"), 0);
        assert_eq!(
            fs::read_to_string(&sentinel).expect("read sentinel"),
            "SENTINEL_UNTOUCHED\n"
        );

        // Negative control D: D1 rejects altered external-definition ownership and redirected
        // file-interface identity on real `diamond` prepared package BEFORE stage 2 (`LINKED_NEG_ADD_ONE`) runs.
        let diamond_prepared = prepare_sealed_hir_package_for_target(
            &diamond_fixture.display().to_string(),
            Some(&native_home),
            "swift",
        )
        .expect("prepare diamond package");
        let plan_opts = PassPlanOptions {
            pass_search_dirs: Some(vec![plugin_dir.clone()]),
            resolve_linked_with_search_dirs: true,
            emitter_search_dirs: Some(vec![plugin_dir]),
            ..PassPlanOptions::default()
        };

        let prev_add_calls = LINKED_NEG_ADD_ONE.calls.load(Ordering::Relaxed);
        let forged_plan = plan_hir_pass_chain_with(
            &[LINKED_FORGE_IFACE.name, LINKED_NEG_ADD_ONE.name],
            "swift",
            true,
            &plan_opts,
        )
        .expect("plan forged interface identity");
        let err_iface = execute_package_pass_pipeline(
            &forged_plan,
            &diamond_prepared.package,
            &diamond_prepared.artifacts,
            None,
            TransformLimits::default(),
        )
        .expect_err("D1 must reject altered file_interface ownership");
        assert_eq!(
            err_iface.kind,
            PackagePassPipelineErrorKind::ValidationRejected
        );
        assert_eq!(err_iface.stage_index, Some(0));
        assert_eq!(
            err_iface.package_error.as_ref().expect("D1 error").kind,
            PassPackageErrorKind::StaleDependentMetadata
        );
        assert_eq!(
            LINKED_NEG_ADD_ONE.calls.load(Ordering::Relaxed),
            prev_add_calls,
            "stage 2 must not run after D1 rejects altered ownership"
        );

        // Also test ExternalDefinitionMap with an unreachable/altered provider on `diamond` (`src/main.fab`
        // claiming a definition owned by unreachable/wrong module `src/right.fab` vs `src/base.fab`).
        let mut wrong_ext_defs = BTreeMap::new();
        let mut right_ext = ExternalDefinitionMap::new();
        let mut base_target_def = None;
        for artifact in &diamond_prepared.artifacts {
            if artifact.source_identity.relative_path.ends_with("base.fab") {
                for item in &artifact.hir.items {
                    if let HirItemKind::Function(func) = &item.kind
                        && artifact
                            .interner
                            .get(func.name.0 as usize)
                            .is_some_and(|name| name == "target")
                    {
                        base_target_def = Some(item.def_id);
                    }
                }
            }
        }
        let target_def = base_target_def.expect("diamond base.fab target() DefId");
        right_ext
            .insert(
                target_def,
                ExternalDefExpectation {
                    kind: ExternalDefKind::Function,
                    provider: "src/left.fab".to_owned(),
                    target: "fn:target".to_owned(),
                },
            )
            .expect("insert external def expectation");
        wrong_ext_defs.insert("src/right.fab".to_owned(), right_ext);

        let id_plan = plan_hir_pass_chain_with(
            &[LINKED_IDENTITY.name, LINKED_NEG_ADD_ONE.name],
            "swift",
            true,
            &plan_opts,
        )
        .expect("plan identity + add-one");
        let err_ext = execute_package_pass_pipeline(
            &id_plan,
            &diamond_prepared.package,
            &diamond_prepared.artifacts,
            Some(&wrong_ext_defs),
            TransformLimits::default(),
        )
        .expect_err("D1 must reject unreachable/mis-owned external definition");
        assert_eq!(
            err_ext.kind,
            PackagePassPipelineErrorKind::ValidationRejected
        );
        assert_eq!(err_ext.stage_index, Some(0));
        assert_eq!(
            err_ext.package_error.as_ref().expect("D1 error").kind,
            PassPackageErrorKind::ExternalReferenceViolation
        );
        assert_eq!(
            LINKED_NEG_ADD_ONE.calls.load(Ordering::Relaxed),
            prev_add_calls,
            "stage 2 must not run after ExternalReferenceViolation"
        );
    }
}
