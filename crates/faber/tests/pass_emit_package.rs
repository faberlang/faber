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
