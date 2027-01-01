//! Integration coverage for D4 pipeline-keyed HIR pass output caching (`#4864`).

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use radix::program::ir_cache::STORE_V2_RELATIVE_ROOT;
use radix_hir_fhir::{SCHEMA_VERSION, wire_shape_hash};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";

const ANSWER_SOURCE: &str = "\
fn answer() → signed {
    return 3
}

main {
}
";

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
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod 0755");
    path
}

fn pass_caps_json(
    name: &str,
    supports_package: bool,
    deterministic: bool,
    cacheable: bool,
) -> String {
    let shape = wire_shape_hash();
    format!(
        r#"{{"protocol_version":1,"role":"pass","name":"{name}","description":"fixture pass {name}","supports_package":{supports_package},"deterministic":{deterministic},"cacheable":{cacheable},"input":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}},"output":{{"tier":"hir","schema_version":{SCHEMA_VERSION},"shape_hash":"{shape}"}}}}"#
    )
}

fn install_unit_literal_pass(
    dir: &Path,
    name: &str,
    awk_expr: &str,
    deterministic: bool,
    cacheable: bool,
    transform_log: &Path,
) -> PathBuf {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    fs::write(
        &caps_path,
        pass_caps_json(name, false, deterministic, cacheable),
    )
    .expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    printf 'transform\\n' >> {}\n    awk '{{\n      if (match($0, /\\(literal \\(int [0-9]+\\)\\)/)) {{\n        before = substr($0, 1, RSTART - 1)\n        seg = substr($0, RSTART, RLENGTH)\n        after = substr($0, RSTART + RLENGTH)\n        sub(/\\(literal \\(int /, \"\", seg)\n        sub(/\\)\\)/, \"\", seg)\n        val = {awk_expr}\n        printf \"%s(literal (int %d))%s\\n\", before, val, after\n      }} else {{\n        print $0\n      }}\n    }}'\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(transform_log),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

fn install_unit_raw_pass(
    dir: &Path,
    name: &str,
    transform_body: &str,
    transform_log: &Path,
) -> PathBuf {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    fs::write(&caps_path, pass_caps_json(name, false, true, true)).expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    printf 'transform\\n' >> {}\n    {transform_body}\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(transform_log),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

fn install_pkg_literal_pass(
    dir: &Path,
    name: &str,
    target_rel_path: &str,
    awk_expr: &str,
    transform_log: &Path,
) -> PathBuf {
    let caps_path = dir.join(format!("{name}.pass.caps.json"));
    fs::write(&caps_path, pass_caps_json(name, true, true, true)).expect("write pass caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  transform)\n    if [ \"$2\" != \"--package\" ] || [ \"$4\" != \"--out-dir\" ]; then\n      echo \"unexpected package transform args: $*\" >&2\n      exit 64\n    fi\n    in_dir=\"$3\"\n    out_dir=\"$5\"\n    printf 'transform\\n' >> {}\n    cp \"$in_dir/package.json\" \"$out_dir/package.json\"\n    for f in \"$in_dir\"/module-*.fab; do\n      base=$(basename \"$f\")\n      rel=$(awk '/^[[:space:]]*\\(?source$/ || /\\(source / {{ in_src = 1 }} in_src {{ line = $0; while (match(line, /\"[^\"]*\"/)) {{ count++; val = substr(line, RSTART + 1, RLENGTH - 2); if (count == 2) {{ print val; exit }} line = substr(line, RSTART + RLENGTH) }} }}' \"$f\")\n      if [ \"$rel\" = \"{target_rel_path}\" ]; then\n        awk '{{\n          if (match($0, /\\(literal \\(int [0-9]+\\)\\)/)) {{\n            before = substr($0, 1, RSTART - 1)\n            seg = substr($0, RSTART, RLENGTH)\n            after = substr($0, RSTART + RLENGTH)\n            sub(/\\(literal \\(int /, \"\", seg)\n            sub(/\\)\\)/, \"\", seg)\n            val = {awk_expr}\n            printf \"%s(literal (int %d))%s\\n\", before, val, after\n          }} else {{\n            print $0\n          }}\n        }}' \"$f\" > \"$out_dir/$base\"\n      else\n        cp \"$f\" \"$out_dir/$base\"\n      fi\n    done\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(transform_log),
    );
    write_executable(dir, &format!("faber-pass-{name}"), &script)
}

fn install_mock_hir_emitter(dir: &Path, name: &str, emit_log: &Path) -> PathBuf {
    let caps_path = dir.join(format!("{name}.emit.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":1,"target":"{name}","description":"Mock HIR emitter","output_extension":"txt","supports_package":false,"supports_emit_library":true,"input_tiers":[{{"tier":"hir","schema_version":{SCHEMA_VERSION}}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write emitter caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  emit)\n    printf 'emit\\n' >> {}\n    has_lib=no\n    for arg in \"$@\"; do\n      if [ \"$arg\" = \"--library\" ]; then\n        has_lib=yes\n      fi\n    done\n    val=$(awk 'match($0, /\\(literal \\(int [0-9]+\\)\\)/) {{\n      seg = substr($0, RSTART, RLENGTH)\n      sub(/\\(literal \\(int /, \"\", seg)\n      sub(/\\)\\)/, \"\", seg)\n      print seg\n      exit\n    }}')\n    printf '%s:library=%s;literal=%s\\n' '{name}' \"$has_lib\" \"$val\"\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(emit_log),
    );
    write_executable(dir, &format!("faber-emit-{name}"), &script)
}

fn install_mock_pkg_emitter(
    dir: &Path,
    name: &str,
    omit_local_providers: bool,
    emit_log: &Path,
) -> PathBuf {
    let caps_path = dir.join(format!("{name}.emit.caps.json"));
    let caps = format!(
        r#"{{"protocol_version":1,"target":"{name}","description":"Mock package HIR emitter","output_extension":"txt","supports_package":true,"supports_emit_library":true,"package_omit_local_providers":{omit_local_providers},"package_compact_hir":false,"input_tiers":[{{"tier":"hir","schema_version":{SCHEMA_VERSION}}}]}}"#
    );
    fs::write(&caps_path, caps).expect("write emitter caps");
    let script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  emit)\n    printf 'emit\\n' >> {}\n    shift\n    has_lib=no\n    pkg_dir=\"\"\n    for arg in \"$@\"; do\n      if [ \"$arg\" = \"--library\" ]; then\n        has_lib=yes\n      else\n        pkg_dir=\"$arg\"\n      fi\n    done\n    entry=$(awk 'match($0, /\"entry\":(\"[^\"]+\"|null)/) {{\n      s = substr($0, RSTART + 8, RLENGTH - 8)\n      gsub(/\"/, \"\", s)\n      print s\n      exit\n    }}' \"$pkg_dir/package.json\")\n    printf '%s:library=%s;entry=%s\\n' '{name}' \"$has_lib\" \"$entry\"\n    for f in \"$pkg_dir\"/module-*.fab; do\n      rel=$(awk '/^[[:space:]]*\\(?source$/ || /\\(source / {{ in_src = 1 }} in_src {{ line = $0; while (match(line, /\"[^\"]*\"/)) {{ count++; val = substr(line, RSTART + 1, RLENGTH - 2); if (count == 2) {{ print val; exit }} line = substr(line, RSTART + RLENGTH) }} }}' \"$f\")\n      val=$(awk 'match($0, /\\(literal \\(int [0-9]+\\)\\)/) {{\n        s = substr($0, RSTART, RLENGTH)\n        sub(/\\(literal \\(int /, \"\", s)\n        sub(/\\)\\)/, \"\", s)\n        print s\n        exit\n      }}' \"$f\")\n      printf '%s=%s\\n' \"$rel\" \"$val\"\n    done | sort\n    ;;\n  *)\n    echo \"unexpected verb: $1\" >&2\n    exit 64\n    ;;\nesac\n",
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

fn write_two_module_package(root: &Path, helper_val: i64) {
    fs::create_dir_all(root.join("src")).expect("create two_pkg src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"two-pkg\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write two-pkg faber.toml");
    fs::write(
        root.join("src/helper.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn helper_val() → signed {{\n    return {helper_val}\n}}\n"
        ),
    )
    .expect("write helper.fab");
    fs::write(
        root.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\"\n\nfn entry_val() → signed {\n    return 1\n}\n\nmain {\n}\n",
    )
    .expect("write main.fab");
}

fn snapshot_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(base: &Path, cur: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        if !cur.exists() {
            return;
        }
        let mut entries: Vec<_> = fs::read_dir(cur)
            .expect("read dir")
            .filter_map(Result::ok)
            .collect();
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out);
            } else if path.is_file() {
                let rel = path
                    .strip_prefix(base)
                    .expect("strip prefix")
                    .to_string_lossy()
                    .into_owned();
                out.insert(rel, fs::read(&path).expect("read file"));
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn assert_ok(out: &Output, label: &str) {
    assert!(
        out.status.success(),
        "{label} failed (status {:?}): {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn pass_cache_cold_warm_invalidations_preflight_and_bypass() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    let work_dir = temp.path().join("work");
    fs::create_dir_all(&plugin_dir).expect("create plugin dir");
    fs::create_dir_all(&home_dir).expect("create home dir");
    fs::create_dir_all(&work_dir).expect("create work dir");

    let add1_log = temp.path().join("add1.count");
    let double_log = temp.path().join("double.count");
    let mockhir_log = temp.path().join("mockhir.count");
    let mockhir2_log = temp.path().join("mockhir2.count");

    let add1_path =
        install_unit_literal_pass(&plugin_dir, "add1", "seg + 1", true, true, &add1_log);
    let double_path =
        install_unit_literal_pass(&plugin_dir, "double", "seg * 2", true, true, &double_log);
    let mockhir_path = install_mock_hir_emitter(&plugin_dir, "mockhir", &mockhir_log);
    install_mock_hir_emitter(&plugin_dir, "mockhir2", &mockhir2_log);

    let src = work_dir.join("answer.fab");
    fs::write(&src, ANSWER_SOURCE).expect("write answer.fab");

    // 1. Cold vs warm equality on stdout (`-p add1 -p double -t mockhir`).
    let cold_counts_path = temp.path().join("cold-counts.json");
    let cold_out = bare_command(&plugin_dir, &home_dir)
        .env(PHASE_COUNTS_ENV, &cold_counts_path)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run cold pass emit");
    assert_ok(&cold_out, "cold [add1, double]");
    assert_eq!(
        String::from_utf8(cold_out.stdout.clone()).unwrap(),
        "mockhir:library=no;literal=8\n"
    );
    assert_eq!(line_count(&add1_log), 1);
    assert_eq!(line_count(&double_log), 1);
    assert_eq!(line_count(&mockhir_log), 1);
    let cold_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&cold_counts_path).unwrap()).unwrap();
    assert_eq!(cold_counts["preflight"]["analyses"], 1);
    assert_eq!(cold_counts["plugin"]["launches"], 1);
    assert_eq!(cold_counts["ir_cache"]["enabled"], true);
    assert_eq!(cold_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);

    // Warm hit: stdout & `-o` file match byte-for-byte with ZERO pass or emitter executions!
    let warm_counts_path = temp.path().join("warm-counts.json");
    let warm_out = bare_command(&plugin_dir, &home_dir)
        .env(PHASE_COUNTS_ENV, &warm_counts_path)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run warm pass emit");
    assert_ok(&warm_out, "warm [add1, double]");
    assert_eq!(warm_out.stdout, cold_out.stdout);
    assert_eq!(line_count(&add1_log), 1);
    assert_eq!(line_count(&double_log), 1);
    assert_eq!(line_count(&mockhir_log), 1);
    let warm_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&warm_counts_path).unwrap()).unwrap();
    assert_eq!(warm_counts["preflight"]["analyses"], 0);
    assert_eq!(warm_counts["prepare"]["analyses"], 0);
    assert_eq!(warm_counts["plugin"]["launches"], 0);
    assert_eq!(warm_counts["ir_cache"]["enabled"], true);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);

    let warm_file = temp.path().join("out").join("warm.txt");
    let warm_file_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "mockhir", "-o"])
        .arg(&warm_file)
        .arg(&src)
        .output()
        .expect("run warm -o pass emit");
    assert_ok(&warm_file_out, "warm -o [add1, double]");
    assert_eq!(fs::read(&warm_file).unwrap(), cold_out.stdout);
    assert_eq!(line_count(&add1_log), 1);
    assert_eq!(line_count(&double_log), 1);
    assert_eq!(line_count(&mockhir_log), 1);

    // 2. Forced cache misses:
    // (a) Pass order flip: [double, add1] -> (3 * 2) + 1 = 7.
    let flip_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "double", "-p", "add1", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run flipped order");
    assert_ok(&flip_out, "flipped [double, add1]");
    assert_eq!(
        String::from_utf8(flip_out.stdout).unwrap(),
        "mockhir:library=no;literal=7\n"
    );
    assert_eq!(line_count(&add1_log), 2);
    assert_eq!(line_count(&double_log), 2);
    assert_eq!(line_count(&mockhir_log), 2);

    // (b) Multiplicity: [add1] vs [add1, add1].
    let single_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run [add1]");
    assert_ok(&single_out, "[add1]");
    assert_eq!(
        String::from_utf8(single_out.stdout).unwrap(),
        "mockhir:library=no;literal=4\n"
    );
    assert_eq!(line_count(&add1_log), 3);
    assert_eq!(line_count(&mockhir_log), 3);

    let repeat_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "add1", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run [add1, add1]");
    assert_ok(&repeat_out, "[add1, add1]");
    assert_eq!(
        String::from_utf8(repeat_out.stdout).unwrap(),
        "mockhir:library=no;literal=5\n"
    );
    assert_eq!(line_count(&add1_log), 5);
    assert_eq!(line_count(&mockhir_log), 4);

    // (d) Options: `--library` forces miss and produces `library=yes`.
    let lib_out = bare_command(&plugin_dir, &home_dir)
        .args([
            "emit",
            "-p",
            "add1",
            "-p",
            "double",
            "-t",
            "mockhir",
            "--library",
        ])
        .arg(&src)
        .output()
        .expect("run --library");
    assert_ok(&lib_out, "--library [add1, double]");
    assert_eq!(
        String::from_utf8(lib_out.stdout).unwrap(),
        "mockhir:library=yes;literal=8\n"
    );
    assert_eq!(line_count(&add1_log), 6);
    assert_eq!(line_count(&double_log), 3);
    assert_eq!(line_count(&mockhir_log), 5);

    // (f) Terminal target change: `-t hir` and `-t mockhir2` with same passes [add1, double].
    let hir_counts_path = temp.path().join("hir-cold.json");
    let hir_out = bare_command(&plugin_dir, &home_dir)
        .env(PHASE_COUNTS_ENV, &hir_counts_path)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "hir"])
        .arg(&src)
        .output()
        .expect("run -t hir cold");
    assert_ok(&hir_out, "-t hir cold");
    assert!(
        String::from_utf8_lossy(&hir_out.stdout).contains("(literal (int 8))"),
        "expected literal 8 in HIR"
    );
    assert_eq!(line_count(&add1_log), 7);
    assert_eq!(line_count(&double_log), 4);
    let hir_warm = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "hir"])
        .arg(&src)
        .output()
        .expect("run -t hir warm");
    assert_ok(&hir_warm, "-t hir warm");
    assert_eq!(hir_warm.stdout, hir_out.stdout);
    assert_eq!(line_count(&add1_log), 7);
    assert_eq!(line_count(&double_log), 4);

    let mockhir2_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "mockhir2"])
        .arg(&src)
        .output()
        .expect("run -t mockhir2");
    assert_ok(&mockhir2_out, "-t mockhir2");
    assert_eq!(
        String::from_utf8(mockhir2_out.stdout).unwrap(),
        "mockhir2:library=no;literal=8\n"
    );
    assert_eq!(line_count(&mockhir2_log), 1);

    // (g) `--no-ir-cache` bypasses even when cache is warm!
    let bypass_counts_path = temp.path().join("bypass-counts.json");
    let before_add1 = line_count(&add1_log);
    let before_double = line_count(&double_log);
    let before_mockhir = line_count(&mockhir_log);
    let bypass_out = bare_command(&plugin_dir, &home_dir)
        .env(PHASE_COUNTS_ENV, &bypass_counts_path)
        .args([
            "emit",
            "--no-ir-cache",
            "-p",
            "add1",
            "-p",
            "double",
            "-t",
            "mockhir",
        ])
        .arg(&src)
        .output()
        .expect("run --no-ir-cache");
    assert_ok(&bypass_out, "--no-ir-cache");
    assert_eq!(line_count(&add1_log), before_add1 + 1);
    assert_eq!(line_count(&double_log), before_double + 1);
    assert_eq!(line_count(&mockhir_log), before_mockhir + 1);
    let bypass_counts: serde_json::Value =
        serde_json::from_slice(&fs::read(&bypass_counts_path).unwrap()).unwrap();
    assert_eq!(bypass_counts["ir_cache"]["enabled"], false);
    assert_eq!(bypass_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(bypass_counts["ir_cache"]["last_miss_reason"], "bypassed");

    // Fresh dir with `--no-ir-cache` must create NO cache directory at all.
    let fresh_dir = temp.path().join("fresh-bypass");
    fs::create_dir_all(&fresh_dir).unwrap();
    let fresh_src = fresh_dir.join("answer.fab");
    fs::write(&fresh_src, ANSWER_SOURCE).unwrap();
    let fresh_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "--no-ir-cache", "-p", "add1", "-t", "mockhir"])
        .arg(&fresh_src)
        .output()
        .expect("run fresh --no-ir-cache");
    assert_ok(&fresh_out, "fresh --no-ir-cache");
    assert!(!fresh_dir.join(STORE_V2_RELATIVE_ROOT).exists());

    // (c) Replace provider executable bytes at the SAME path (`faber-pass-add1` -> +10 instead of +1).
    let replaced_caps = temp.path().join("add1.pass.caps.json");
    fs::write(&replaced_caps, pass_caps_json("add1", false, true, true)).unwrap();
    install_unit_literal_pass(&plugin_dir, "add1", "seg + 10", true, true, &add1_log);
    let before_add1 = line_count(&add1_log);
    let before_double = line_count(&double_log);
    let before_mockhir = line_count(&mockhir_log);
    let replaced_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run after provider byte replacement");
    assert_ok(&replaced_out, "replaced provider bytes");
    assert_eq!(
        String::from_utf8(replaced_out.stdout).unwrap(),
        "mockhir:library=no;literal=26\n"
    );
    assert_eq!(line_count(&add1_log), before_add1 + 1);
    assert_eq!(line_count(&double_log), before_double + 1);
    assert_eq!(line_count(&mockhir_log), before_mockhir + 1);

    // 3. Unavailable/removed provider after a warm hit MUST fail during preflight.
    let double_backup = temp.path().join("faber-pass-double.bak");
    fs::rename(&double_path, &double_backup).expect("remove double pass");
    let missing_pass_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run with missing double pass");
    assert!(
        !missing_pass_out.status.success(),
        "missing pass provider after warm hit must fail preflight"
    );
    fs::rename(&double_backup, &double_path).expect("restore double pass");

    let emitter_backup = temp.path().join("faber-emit-mockhir.bak");
    fs::rename(&mockhir_path, &emitter_backup).expect("remove mockhir emitter");
    let missing_emitter_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "double", "-t", "mockhir"])
        .arg(&src)
        .output()
        .expect("run with missing terminal emitter");
    assert!(
        !missing_emitter_out.status.success(),
        "missing terminal emitter after warm hit must fail preflight"
    );
    fs::rename(&emitter_backup, &mockhir_path).expect("restore mockhir emitter");
    let _ = add1_path;
}

#[test]
fn pass_cache_uncacheable_nondeterministic_and_failing_runs() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    let work_dir = temp.path().join("work");
    fs::create_dir_all(&plugin_dir).unwrap();
    fs::create_dir_all(&home_dir).unwrap();
    fs::create_dir_all(&work_dir).unwrap();

    let add1_log = temp.path().join("add1.count");
    let nondet_log = temp.path().join("nondet.count");
    let uncache_log = temp.path().join("uncache.count");
    let fail_log = temp.path().join("fail.count");
    let emitter_log = temp.path().join("mockhir.count");

    install_unit_literal_pass(&plugin_dir, "add1", "seg + 1", true, true, &add1_log);
    install_unit_literal_pass(&plugin_dir, "nondet", "seg + 2", false, true, &nondet_log);
    install_unit_literal_pass(&plugin_dir, "uncache", "seg + 3", true, false, &uncache_log);
    install_unit_raw_pass(
        &plugin_dir,
        "fail",
        "printf '{\"protocol_version\":1,\"kind\":\"refusal\",\"category\":\"pass\",\"target\":\"fail\",\"message\":\"intentional refusal\"}\\n' >&2\nexit 65",
        &fail_log,
    );
    install_mock_hir_emitter(&plugin_dir, "mockhir", &emitter_log);

    let src = work_dir.join("answer.fab");
    fs::write(&src, ANSWER_SOURCE).unwrap();

    // 1. Failing run publishes NOTHING to cache and leaves sentinel untouched.
    let sentinel = temp.path().join("sentinel.out");
    fs::write(&sentinel, "SENTINEL\n").unwrap();
    let fail_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-p", "fail", "-t", "mockhir", "-o"])
        .arg(&sentinel)
        .arg(&src)
        .output()
        .expect("run failing pass chain");
    assert!(!fail_out.status.success());
    assert_eq!(fs::read_to_string(&sentinel).unwrap(), "SENTINEL\n");
    assert!(!work_dir.join(STORE_V2_RELATIVE_ROOT).exists());
    assert_eq!(line_count(&emitter_log), 0);

    // 2. `deterministic: false` executes on EVERY run (no cache read or write).
    for expected_runs in 1..=2 {
        let counts_path = temp.path().join(format!("nondet-{expected_runs}.json"));
        let out = bare_command(&plugin_dir, &home_dir)
            .env(PHASE_COUNTS_ENV, &counts_path)
            .args(["emit", "-p", "add1", "-p", "nondet", "-t", "mockhir"])
            .arg(&src)
            .output()
            .expect("run nondet");
        assert_ok(&out, "nondet");
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            "mockhir:library=no;literal=6\n"
        );
        assert_eq!(line_count(&nondet_log), expected_runs);
        let counts: serde_json::Value =
            serde_json::from_slice(&fs::read(&counts_path).unwrap()).unwrap();
        assert_eq!(counts["ir_cache"]["exact_hits"], 0);
        assert_eq!(counts["plugin"]["launches"], 1);
    }
    assert!(!work_dir.join(STORE_V2_RELATIVE_ROOT).exists());

    // 3. `cacheable: false` executes on EVERY run (no cache read or write).
    for expected_runs in 1..=2 {
        let counts_path = temp.path().join(format!("uncache-{expected_runs}.json"));
        let out = bare_command(&plugin_dir, &home_dir)
            .env(PHASE_COUNTS_ENV, &counts_path)
            .args(["emit", "-p", "uncache", "-t", "mockhir"])
            .arg(&src)
            .output()
            .expect("run uncacheable");
        assert_ok(&out, "uncacheable");
        assert_eq!(
            String::from_utf8(out.stdout).unwrap(),
            "mockhir:library=no;literal=6\n"
        );
        assert_eq!(line_count(&uncache_log), expected_runs);
        let counts: serde_json::Value =
            serde_json::from_slice(&fs::read(&counts_path).unwrap()).unwrap();
        assert_eq!(counts["ir_cache"]["exact_hits"], 0);
        assert_eq!(counts["plugin"]["launches"], 1);
    }
    assert!(!work_dir.join(STORE_V2_RELATIVE_ROOT).exists());
}

#[test]
fn pass_cache_package_dependency_invalidation_and_zero_pass_isolation() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    fs::create_dir_all(&plugin_dir).unwrap();
    fs::create_dir_all(&home_dir).unwrap();

    let helper_add1_log = temp.path().join("helper_add1.count");
    let helper_id_log = temp.path().join("helper_id.count");
    let wasm_log = temp.path().join("wasm.count");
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
        "helper_id",
        "helper.fab",
        "seg",
        &helper_id_log,
    );
    // Mock `wasm` emitter with `package_omit_local_providers: true` so zero-pass `emit -t wasm`
    // uses the full base HIR generation + zero-pass output cache!
    install_mock_pkg_emitter(&plugin_dir, "wasm", true, &wasm_log);
    install_mock_pkg_emitter(&plugin_dir, "mockpkg", true, &mockpkg_log);

    // Direction 1: zero-pass `-t wasm` FIRST, then pass-bearing `-p helper_add1 -t wasm` and
    // `-p helper_id -t wasm`, then zero-pass `-t wasm` again!
    let pkg1 = temp.path().join("pkg1");
    write_two_module_package(&pkg1, 10);

    let zero_cold = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-t", "wasm"])
        .arg(&pkg1)
        .output()
        .expect("zero-pass wasm cold");
    assert_ok(&zero_cold, "zero-pass wasm cold");
    assert_eq!(
        String::from_utf8(zero_cold.stdout.clone()).unwrap(),
        "wasm:library=no;entry=src/main.fab\nhelper.fab=10\nmain.fab=1\n"
    );
    assert_eq!(line_count(&wasm_log), 1);

    let gens_before = snapshot_tree(&pkg1.join(STORE_V2_RELATIVE_ROOT).join("generations"));
    let heads_before = snapshot_tree(&pkg1.join(STORE_V2_RELATIVE_ROOT).join("heads"));
    assert!(
        !gens_before.is_empty() && !heads_before.is_empty(),
        "zero-pass wasm must populate base generations and heads"
    );

    // Pass-bearing `-p helper_add1` -> 11, must NOT touch base generations or heads!
    let pass_cold = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_add1", "-t", "wasm"])
        .arg(&pkg1)
        .output()
        .expect("pass wasm cold");
    assert_ok(&pass_cold, "pass wasm cold");
    assert_eq!(
        String::from_utf8(pass_cold.stdout.clone()).unwrap(),
        "wasm:library=no;entry=src/main.fab\nhelper.fab=11\nmain.fab=1\n"
    );
    assert_eq!(line_count(&helper_add1_log), 1);
    assert_eq!(line_count(&wasm_log), 2);
    assert_eq!(
        snapshot_tree(&pkg1.join(STORE_V2_RELATIVE_ROOT).join("generations")),
        gens_before,
        "pass-bearing emit must never overwrite base HIR generations"
    );
    assert_eq!(
        snapshot_tree(&pkg1.join(STORE_V2_RELATIVE_ROOT).join("heads")),
        heads_before,
        "pass-bearing emit must never overwrite base HIR heads"
    );

    // Identity pass `-p helper_id` must NOT falsely hit zero-pass cache!
    let id_cold = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_id", "-t", "wasm"])
        .arg(&pkg1)
        .output()
        .expect("identity pass wasm cold");
    assert_ok(&id_cold, "identity pass wasm cold");
    assert_eq!(line_count(&helper_id_log), 1);
    assert_eq!(line_count(&wasm_log), 3);

    // Zero-pass `-t wasm` again -> hits clean base HIR output (10, NOT 11) with 0 launches!
    let zero_warm = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-t", "wasm"])
        .arg(&pkg1)
        .output()
        .expect("zero-pass wasm warm");
    assert_ok(&zero_warm, "zero-pass wasm warm");
    assert_eq!(zero_warm.stdout, zero_cold.stdout);
    assert_eq!(line_count(&wasm_log), 3);

    // Pass-bearing `-p helper_add1 -t wasm` again -> hits transformed output (11) with 0 launches!
    let pass_warm = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_add1", "-t", "wasm"])
        .arg(&pkg1)
        .output()
        .expect("pass wasm warm");
    assert_ok(&pass_warm, "pass wasm warm");
    assert_eq!(pass_warm.stdout, pass_cold.stdout);
    assert_eq!(line_count(&helper_add1_log), 1);
    assert_eq!(line_count(&wasm_log), 3);

    // Direction 2: pass-bearing FIRST on a fresh package `pkg2`, then zero-pass `-t wasm`.
    let pkg2 = temp.path().join("pkg2");
    write_two_module_package(&pkg2, 10);

    let pkg2_pass = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_add1", "-t", "wasm"])
        .arg(&pkg2)
        .output()
        .expect("pkg2 pass first");
    assert_ok(&pkg2_pass, "pkg2 pass first");
    assert_eq!(
        String::from_utf8(pkg2_pass.stdout).unwrap(),
        "wasm:library=no;entry=src/main.fab\nhelper.fab=11\nmain.fab=1\n"
    );
    assert!(
        !pkg2
            .join(STORE_V2_RELATIVE_ROOT)
            .join("generations")
            .exists()
    );
    assert!(!pkg2.join(STORE_V2_RELATIVE_ROOT).join("heads").exists());
    assert_eq!(line_count(&helper_add1_log), 2);
    assert_eq!(line_count(&wasm_log), 4);

    let pkg2_zero = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-t", "wasm"])
        .arg(&pkg2)
        .output()
        .expect("pkg2 zero-pass after pass");
    assert_ok(&pkg2_zero, "pkg2 zero-pass after pass");
    assert_eq!(
        String::from_utf8(pkg2_zero.stdout).unwrap(),
        "wasm:library=no;entry=src/main.fab\nhelper.fab=10\nmain.fab=1\n"
    );
    assert_eq!(line_count(&wasm_log), 5);

    // (e) Dependency/source module content change in a package invalidates and revert restores hit!
    let pkg3 = temp.path().join("pkg3");
    write_two_module_package(&pkg3, 10);

    let p3_cold = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_add1", "-t", "mockpkg"])
        .arg(&pkg3)
        .output()
        .expect("pkg3 cold");
    assert_ok(&p3_cold, "pkg3 cold");
    assert_eq!(
        String::from_utf8(p3_cold.stdout.clone()).unwrap(),
        "mockpkg:library=no;entry=src/main.fab\nhelper.fab=11\nmain.fab=1\n"
    );
    assert_eq!(line_count(&mockpkg_log), 1);

    // Different entry form (faber.toml) hits the same warm package cache!
    let p3_manifest_warm = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_add1", "-t", "mockpkg"])
        .arg(pkg3.join("faber.toml"))
        .output()
        .expect("pkg3 manifest warm");
    assert_ok(&p3_manifest_warm, "pkg3 manifest warm");
    assert_eq!(p3_manifest_warm.stdout, p3_cold.stdout);
    assert_eq!(line_count(&mockpkg_log), 1);

    // Edit dependency `src/helper.fab` (10 -> 20) -> forced miss -> 21!
    write_two_module_package(&pkg3, 20);
    let p3_edited = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_add1", "-t", "mockpkg"])
        .arg(&pkg3)
        .output()
        .expect("pkg3 edited");
    assert_ok(&p3_edited, "pkg3 edited");
    assert_eq!(
        String::from_utf8(p3_edited.stdout).unwrap(),
        "mockpkg:library=no;entry=src/main.fab\nhelper.fab=21\nmain.fab=1\n"
    );
    assert_eq!(line_count(&mockpkg_log), 2);

    // Revert dependency `src/helper.fab` back to 10 -> hits original warm cache!
    write_two_module_package(&pkg3, 10);
    let p3_reverted = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "helper_add1", "-t", "mockpkg"])
        .arg(&pkg3)
        .output()
        .expect("pkg3 reverted");
    assert_ok(&p3_reverted, "pkg3 reverted");
    assert_eq!(p3_reverted.stdout, p3_cold.stdout);
    assert_eq!(line_count(&mockpkg_log), 2);

    // `cache doctor` reports healthy on a store populated with pass-cache outputs.
    let doctor_out = bare_command(&plugin_dir, &home_dir)
        .args(["cache", "doctor"])
        .arg(&pkg3)
        .output()
        .expect("cache doctor");
    assert_ok(&doctor_out, "cache doctor");
}

#[test]
fn pass_cache_replays_warnings_and_respects_deny_warnings_invalidation() {
    let temp = tempfile::tempdir().expect("create temp dir");
    let plugin_dir = temp.path().join("plugins");
    let home_dir = temp.path().join("home");
    let work_dir = temp.path().join("work");
    fs::create_dir_all(&plugin_dir).unwrap();
    fs::create_dir_all(&home_dir).unwrap();
    fs::create_dir_all(&work_dir).unwrap();

    let add1_log = temp.path().join("add1.count");
    let warnhir_log = temp.path().join("warnhir.count");

    install_unit_literal_pass(&plugin_dir, "add1", "seg + 1", true, true, &add1_log);

    // Mock emitter that writes an advisory warning to stderr on every cold emit.
    let caps_path = plugin_dir.join("warnhir.emit.caps.json");
    let caps = format!(
        r#"{{"protocol_version":1,"target":"warnhir","description":"Warning HIR emitter","output_extension":"txt","supports_package":false,"input_tiers":[{{"tier":"hir","schema_version":{SCHEMA_VERSION}}}]}}"#
    );
    fs::write(&caps_path, caps).unwrap();
    let warnhir_script = format!(
        "#!/bin/sh\ncase \"$1\" in\n  capabilities)\n    cat {}\n    ;;\n  emit)\n    printf 'emit\\n' >> {}\n    printf 'warning: mock emitter advisory\\n' >&2\n    printf 'warnhir-ok\\n'\n    ;;\n  *)\n    exit 64\n    ;;\nesac\n",
        shell_quote(&caps_path),
        shell_quote(&warnhir_log),
    );
    write_executable(&plugin_dir, "faber-emit-warnhir", &warnhir_script);

    // Source with a compiler warning (unused function W0014) whose only literal is `return 3`.
    let warn_src = work_dir.join("warn.fab");
    fs::write(
        &warn_src,
        "fn unused_helper() → signed {\n    return 3\n}\n\nmain {\n}\n",
    )
    .unwrap();

    let cold_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-t", "warnhir"])
        .arg(&warn_src)
        .output()
        .expect("cold warning run");
    assert_ok(&cold_out, "cold warning run");
    assert_eq!(line_count(&add1_log), 1);
    assert_eq!(line_count(&warnhir_log), 1);
    let cold_stderr = String::from_utf8_lossy(&cold_out.stderr);
    assert!(
        cold_stderr.contains("warning: mock emitter advisory"),
        "expected emitter warning in cold stderr:\n{cold_stderr}"
    );
    assert!(
        !cold_stderr.trim().is_empty(),
        "expected compiler + emitter warnings in cold stderr"
    );

    let warm_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "-p", "add1", "-t", "warnhir"])
        .arg(&warn_src)
        .output()
        .expect("warm warning run");
    assert_ok(&warm_out, "warm warning run");
    assert_eq!(warm_out.stdout, cold_out.stdout);
    assert_eq!(warm_out.stderr, cold_out.stderr);
    assert_eq!(line_count(&add1_log), 1);
    assert_eq!(line_count(&warnhir_log), 1);

    // Changing `--deny-warnings` must miss and fail rather than returning cached output!
    let deny_out = bare_command(&plugin_dir, &home_dir)
        .args(["emit", "--deny-warnings", "-p", "add1", "-t", "warnhir"])
        .arg(&warn_src)
        .output()
        .expect("deny-warnings run");
    assert!(
        !deny_out.status.success(),
        "--deny-warnings must miss cache and fail on warning-bearing source"
    );
    assert_eq!(line_count(&warnhir_log), 1);
}
