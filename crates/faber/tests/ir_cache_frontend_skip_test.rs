//! End-to-end integration tests for summary-backed frontend skipping (F2, #339).
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";
const MOD: i64 = 1_000_000_007;

struct MockPluginOpts<'a> {
    dump_dir: Option<&'a Path>,
}

fn write_wasm_plugin(dir: &Path, opts: &MockPluginOpts<'_>) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":false,"host_float_widen":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let dump = opts.dump_dir.map_or_else(String::new, |path| {
        format!(
            "  mkdir -p '{dump}'\n  cp \"$2\"/* '{dump}/'\n",
            dump = path.display()
        )
    });
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n{dump}  printf 'wasm-ok'\nfi\n"
    );
    let path = dir.join("faber-emit-wasm");
    fs::write(&path, script).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
}

fn faber_cmd(plugin_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    let paths = [plugin_dir, Path::new("/usr/bin"), Path::new("/bin")];
    cmd.env("HOME", plugin_dir);
    cmd.env("PATH", std::env::join_paths(paths).unwrap());
    cmd.env_remove(PHASE_COUNTS_ENV);
    cmd.env_remove(IR_CACHE_ENV);
    cmd.env_remove(IR_CACHE_BYPASS_ENV);
    cmd
}

fn run_emit_raw(
    plugin_dir: &Path,
    vendor_home: &Path,
    pkg: &Path,
    counts_path: &Path,
    use_cache: bool,
) -> (Output, serde_json::Value) {
    let mut cmd = faber_cmd(plugin_dir);
    cmd.env(PHASE_COUNTS_ENV, counts_path);
    if use_cache {
        cmd.env(IR_CACHE_ENV, "1");
    }
    let out = cmd
        .args(["emit", "--target", "wasm", "--package", "--library-home"])
        .arg(vendor_home)
        .arg(pkg)
        .output()
        .unwrap();
    let json = serde_json::from_slice(&fs::read(counts_path).unwrap()).unwrap();
    (out, json)
}

fn run_emit(
    plugin_dir: &Path,
    vendor_home: &Path,
    pkg: &Path,
    counts_path: &Path,
    use_cache: bool,
) -> serde_json::Value {
    let (out, json) = run_emit_raw(plugin_dir, vendor_home, pkg, counts_path, use_cache);
    assert!(
        out.status.success(),
        "emit failed (cache={use_cache}): {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "expected warning-free emit (cache={use_cache}), got: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    json
}

fn load_module_bytes_by_source(dir: &Path) -> (serde_json::Value, BTreeMap<String, Vec<u8>>) {
    let pkg_json: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("package.json")).unwrap()).unwrap();
    let mut by_source = BTreeMap::new();
    for module in pkg_json["modules"].as_array().unwrap() {
        let source = module["source"].as_str().unwrap().to_owned();
        let doc = module["document"].as_str().unwrap();
        let bytes = fs::read(dir.join(doc)).unwrap();
        by_source.insert(source, bytes);
    }
    (pkg_json, by_source)
}

fn normalize_package_json(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(modules) = value["modules"].as_array_mut() {
        for module in modules.iter_mut() {
            if let Some(obj) = module.as_object_mut() {
                obj.insert(
                    "document".to_owned(),
                    serde_json::Value::String("<doc>".to_owned()),
                );
            }
        }
        modules.sort_by(|a, b| a["source"].as_str().cmp(&b["source"].as_str()));
    }
    value
}

fn assert_transport_byte_exact(cached_dir: &Path, clean_dir: &Path) {
    let (cached_json, cached_mods) = load_module_bytes_by_source(cached_dir);
    let (clean_json, clean_mods) = load_module_bytes_by_source(clean_dir);
    assert_eq!(
        normalize_package_json(cached_json),
        normalize_package_json(clean_json),
        "package.json metadata mismatch between cached and clean builds"
    );
    assert_eq!(
        cached_mods.keys().collect::<Vec<_>>(),
        clean_mods.keys().collect::<Vec<_>>(),
        "module source set mismatch between cached and clean builds"
    );
    for (source, cached_bytes) in &cached_mods {
        let clean_bytes = &clean_mods[source];
        assert_eq!(
            cached_bytes, clean_bytes,
            "byte mismatch in module `{source}` between frontend-skipped cached and clean builds"
        );
    }
}

fn diamond_body_helper(stem: &str, seed: i64, body_lines: i64) -> String {
    let mut lines = vec![
        format!("\nfn {stem}_work(int x) → int {{"),
        format!("    mut int acc ← x % {MOD}"),
    ];
    for step in 0..body_lines {
        let delta = ((seed + step) % 7) + 1;
        match step % 3 {
            0 => lines.push(format!("    acc ← acc * 3 + x + {delta}")),
            1 => lines.push(format!("    acc ← acc % {MOD}")),
            _ => {
                let mod_k = ((seed + step) % 5) + 3;
                let rem_k = step % mod_k;
                let bonus = ((seed * 3 + step) % 11) + 1;
                lines.push(format!(
                    "    if (acc % {mod_k}) ≡ {rem_k} then acc ← acc + {bonus}"
                ));
            }
        }
    }
    lines.push("    return acc\n}\n".to_owned());
    lines.join("\n")
}

/// Build the exact `2:2:16` (`m8`, 8 local modules + `extlib:badge`) diamond fixture.
fn build_m8_fixture(root: &Path) -> (PathBuf, PathBuf) {
    let body_lines = 16;
    let fan_out = 2;
    let cross_links = 2;
    let vendor_home = root.join("vendor");
    let extlib_dir = vendor_home.join("extlib");
    let consumer_dir = root.join("consumer");
    fs::create_dir_all(extlib_dir.join("src")).unwrap();
    fs::create_dir_all(consumer_dir.join("src/core")).unwrap();
    fs::create_dir_all(consumer_dir.join("src/alt")).unwrap();

    fs::write(
        extlib_dir.join("faber.toml"),
        "[package]\nname = \"extlib\"\nversion = \"0.1.0\"\n\n\
         [library]\nprovider = \"extlib\"\n\n\
         [paths]\nsource = \"src\"\n\n\
         [build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    )
    .unwrap();
    fs::write(
        extlib_dir.join("src/badge.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn tag() → int {\n    return 7001\n}\n",
    )
    .unwrap();
    fs::write(
        consumer_dir.join("faber.toml"),
        "[package]\nname = \"shared-import-diamond\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [routes]\ndia = \"@demo/dia\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [paths.templates]\ncore = \"src/core\"\nalt = \"src/alt\"\nmid = \"src/mid\"\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .unwrap();

    let leaf_extra = diamond_body_helper("leaf", 1, body_lines);
    fs::write(
        consumer_dir.join("src/core/leaf.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule leaf\n{leaf_extra}\n\
             @ public\nfn leaf_base(int x) → int {{\n    return leaf_work(x) + 11\n}}\n\n\
             @ public\nfn leaf_sel() → int {{\n    return 13\n}}\n"
        ),
    )
    .unwrap();

    let core_util_extra = diamond_body_helper("core_util", 2, body_lines);
    fs::write(
        consumer_dir.join("src/core/util.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\n\
             import from \"./leaf\" let core_leaf\n{core_util_extra}\n\
             @ public\nfn code() → int {{\n    return core_util_work(0) + 201 + core_leaf.leaf_base(0)\n}}\n"
        ),
    )
    .unwrap();

    let alt_util_extra = diamond_body_helper("alt_util", 3, body_lines);
    fs::write(
        consumer_dir.join("src/alt/util.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule util\n\n\
             import from \"§core/leaf\" let alt_leaf\n\
             import from \"extlib:badge\" let ext_badge\n{alt_util_extra}\n\
             @ public\nfn code() → int {{\n    return alt_util_work(0) + 307 + alt_leaf.leaf_base(0) + ext_badge.tag()\n}}\n"
        ),
    )
    .unwrap();

    let mut main_imports = vec![
        "import from \"norma:console\"".to_owned(),
        "import from \"§core/leaf\" let tpl_leaf".to_owned(),
        "import from \"./core/leaf\" let rel_leaf".to_owned(),
        "import from \"./core/util\" let core_util".to_owned(),
        "import from \"./alt/util\" let alt_util".to_owned(),
        "import from \"extlib:badge\" let ext_badge".to_owned(),
    ];
    let mut main_terms = vec![
        "tpl_leaf.leaf_base(1)".to_owned(),
        "rel_leaf.leaf_base(2)".to_owned(),
        "core_util.code()".to_owned(),
        "alt_util.code()".to_owned(),
        "ext_badge.tag()".to_owned(),
    ];

    for branch in 0..fan_out {
        let bdir = consumer_dir.join(format!("src/mid/branch_{branch}"));
        fs::create_dir_all(&bdir).unwrap();
        let helper_extra = diamond_body_helper("helper", 10 + branch, body_lines);
        let helper_val_base = 500 + branch * 13;
        fs::write(
            bdir.join("helper.fab"),
            format!(
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\n\
                 import from \"§core/leaf\" let helper_leaf\n{helper_extra}\n\
                 @ public\nfn helper_val() → int {{\n    return helper_work(0) + {helper_val_base} + helper_leaf.leaf_base(0)\n}}\n"
            ),
        )
        .unwrap();

        let mut node_imports = vec![
            "import from \"§core/leaf\" let core_leaf".to_owned(),
            "import from \"§core/leaf\" let { leaf_sel }".to_owned(),
            "import from \"§core/util\" let core_util".to_owned(),
            "import from \"§alt/util\" let alt_util".to_owned(),
            "import from \"./helper\" let local_helper".to_owned(),
            "import from \"extlib:badge\" let ext_badge".to_owned(),
        ];
        let tag = 1000 + branch * 17;
        let node_extra = diamond_body_helper("node", 100 + branch, body_lines);
        let mut node_terms = vec![
            "node_work(0) + branch_tag()".to_owned(),
            format!("core_leaf.leaf_base({branch})"),
            "leaf_sel()".to_owned(),
            "core_util.code()".to_owned(),
            "alt_util.code()".to_owned(),
            "local_helper.helper_val()".to_owned(),
            "ext_badge.tag()".to_owned(),
        ];
        let start = (branch - cross_links).max(0);
        for prev in start..branch {
            node_imports.push(format!(
                "import from \"§mid/branch_{prev}/node\" let prev_{prev}"
            ));
            node_terms.push(format!("prev_{prev}.branch_tag()"));
        }
        let routes_block = "\n[routes]\ndia = \"@demo/dia\"\n";
        let mut answer_block = format!(
            "\n@ answer 'dia:branch_{branch}'\nfn ans_branch_{branch}(int x) → int {{\n    return eval() + x\n}}\n"
        );
        if branch == 0 {
            answer_block.push_str(
                "\n@ answer 'dia:leaf_sel'\nfn ans_leaf_sel(int x) → int {\n    return leaf_sel() + x\n}\n",
            );
        }
        let mut node_eval_lines = vec!["    mut int total ← 0".to_owned()];
        for term in &node_terms {
            node_eval_lines.push(format!("    total ← total + {term}"));
        }
        node_eval_lines.push("    return total".to_owned());
        fs::write(
            bdir.join("node.fab"),
            format!(
                "+++ toml\nlocale = \"en\"\n{routes_block}\n+++ faber\nmodule node\n\n{}\n{node_extra}\n\
                 @ public\nfn branch_tag() → int {{\n    return {tag}\n}}\n\n\
                 @ public\nfn eval() → int {{\n{}\n}}\n{answer_block}",
                node_imports.join("\n"),
                node_eval_lines.join("\n")
            ),
        )
        .unwrap();
        main_imports.push(format!(
            "import from \"./mid/branch_{branch}/node\" let branch_{branch}"
        ));
        main_terms.push(format!("branch_{branch}.eval()"));
    }

    let mut main_body_lines = vec!["    mut int total ← 0".to_owned()];
    for term in &main_terms {
        main_body_lines.push(format!("    total ← total + {term}"));
    }
    main_body_lines.push("    console.out ⇇ \"§\\n\"(total)".to_owned());
    fs::write(
        consumer_dir.join("src/main.fab"),
        format!(
            "+++ toml\nlocale = \"en\"\n\n[routes]\ndia = \"@demo/dia\"\n\n+++ faber\n{}\n\n\
             main {{\n{}\n}}\n\n\
             @ answer 'dia:core_util'\nfn ans_core_util(int x) → int {{\n    return core_util.code() + x\n}}\n\n\
             @ answer 'dia:alt_util'\nfn ans_alt_util(int x) → int {{\n    return alt_util.code() + x\n}}\n\n\
             @ answer 'dia:branch_mid'\nfn ans_branch_mid(int x) → int {{\n    return branch_1.eval() + x\n}}\n",
            main_imports.join("\n"),
            main_body_lines.join("\n")
        ),
    )
    .unwrap();

    (vendor_home, consumer_dir)
}

fn build_two_module_fixture(root: &Path) -> (PathBuf, PathBuf) {
    let vendor_home = root.join("vendor");
    let pkg = root.join("two_mod");
    fs::create_dir_all(&vendor_home).unwrap();
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"two_mod\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        pkg.join("src/provider.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule provider\n\n\
         @ public\nfn value() → int {\n    return 13\n}\n",
    )
    .unwrap();
    fs::write(
        pkg.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n\
         import from \"norma:console\"\n\
         import from \"./provider\" let prov\n\n\
         main {\n    console.out ⇇ \"§\\n\"(prov.value())\n}\n",
    )
    .unwrap();
    (vendor_home, pkg)
}

#[test]
fn two_module_body_edit_skips_caller_frontend_and_matches_clean_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let plugin_cached = tmp.path().join("plugin_cached");
    let dump_cached = tmp.path().join("dump_cached");
    let plugin_clean = tmp.path().join("plugin_clean");
    let dump_clean = tmp.path().join("dump_clean");
    fs::create_dir_all(&plugin_cached).unwrap();
    fs::create_dir_all(&plugin_clean).unwrap();
    write_wasm_plugin(
        &plugin_cached,
        &MockPluginOpts {
            dump_dir: Some(&dump_cached),
        },
    );
    write_wasm_plugin(
        &plugin_clean,
        &MockPluginOpts {
            dump_dir: Some(&dump_clean),
        },
    );
    let (vendor_home, pkg) = build_two_module_fixture(tmp.path());

    // 1. Cold build populates generation with #339 evidence.
    let cold = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("cold.json"),
        true,
    );
    assert_eq!(cold["preflight"]["modules_analyzed"], 2);
    assert_eq!(cold["preflight"]["modules_skipped_frontend"], 0);
    assert_eq!(cold["prepare"]["hir_snapshots_encoded"], 2);
    assert_eq!(cold["ir_cache"]["generations_published"], 1);

    // 2. Provider body-only edit: 13 -> 14.
    let prov_path = pkg.join("src/provider.fab");
    let updated = fs::read_to_string(&prov_path)
        .unwrap()
        .replace("return 13", "return 14");
    fs::write(&prov_path, updated).unwrap();

    let warm = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("warm.json"),
        true,
    );
    assert_eq!(warm["preflight"]["modules_analyzed"], 1, "warm={warm}");
    assert_eq!(
        warm["preflight"]["modules_skipped_frontend"], 1,
        "warm={warm}"
    );
    assert_eq!(warm["prepare"]["modules_analyzed"], 0, "warm={warm}");
    assert_eq!(warm["prepare"]["hir_snapshots_encoded"], 1, "warm={warm}");
    assert_eq!(
        warm["ir_cache"]["transport_modules_reused"], 1,
        "warm={warm}"
    );
    assert_eq!(warm["ir_cache"]["generations_published"], 1, "warm={warm}");

    // 3. Clean build comparison (byte-exact transport parity).
    let _clean = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // Confirm updated provider body (14) actually reached transport.
    let (_, cached_mods) = load_module_bytes_by_source(&dump_cached);
    let prov_text = String::from_utf8_lossy(&cached_mods["src/provider.fab"]);
    assert!(
        prov_text.contains("(int 14)") || prov_text.contains(" 14"),
        "expected updated body 14 in:\n{prov_text}"
    );
    assert!(
        !prov_text.contains("(int 13)") && !prov_text.contains("(value \"13\")"),
        "stale integer literal 13 must be gone"
    );

    // 4. Second consecutive body-only edit: 14 -> 15 still skips caller!
    let updated2 = fs::read_to_string(&prov_path)
        .unwrap()
        .replace("return 14", "return 15");
    fs::write(&prov_path, updated2).unwrap();
    let warm2 = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("warm2.json"),
        true,
    );
    assert_eq!(warm2["preflight"]["modules_analyzed"], 1, "warm2={warm2}");
    assert_eq!(
        warm2["preflight"]["modules_skipped_frontend"], 1,
        "warm2={warm2}"
    );
    assert_eq!(
        warm2["prepare"]["hir_snapshots_encoded"], 1,
        "warm2={warm2}"
    );
    assert_eq!(
        warm2["ir_cache"]["transport_modules_reused"], 1,
        "warm2={warm2}"
    );
}

#[test]
fn m8_diamond_leaf_sel_body_edit_analyzes_1_of_8_and_matches_clean_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let plugin_cached = tmp.path().join("plugin_cached");
    let dump_cached = tmp.path().join("dump_cached");
    let plugin_clean = tmp.path().join("plugin_clean");
    let dump_clean = tmp.path().join("dump_clean");
    fs::create_dir_all(&plugin_cached).unwrap();
    fs::create_dir_all(&plugin_clean).unwrap();
    write_wasm_plugin(
        &plugin_cached,
        &MockPluginOpts {
            dump_dir: Some(&dump_cached),
        },
    );
    write_wasm_plugin(
        &plugin_clean,
        &MockPluginOpts {
            dump_dir: Some(&dump_clean),
        },
    );
    let (vendor_home, pkg) = build_m8_fixture(tmp.path());

    // 1. Cold build populates generation with #339 evidence.
    let cold = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("cold.json"),
        true,
    );
    assert_eq!(cold["preflight"]["modules_analyzed"], 8, "cold={cold}");
    assert_eq!(
        cold["preflight"]["modules_skipped_frontend"], 0,
        "cold={cold}"
    );
    assert_eq!(cold["prepare"]["hir_snapshots_encoded"], 8, "cold={cold}");
    assert_eq!(cold["ir_cache"]["generations_published"], 1, "cold={cold}");

    // 2. Edit `leaf_sel` body 13 -> 14.
    let leaf_path = pkg.join("src/core/leaf.fab");
    let updated = fs::read_to_string(&leaf_path)
        .unwrap()
        .replace("return 13", "return 14");
    fs::write(&leaf_path, updated).unwrap();

    let warm = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("warm.json"),
        true,
    );
    assert_eq!(warm["preflight"]["modules_analyzed"], 1, "warm={warm}");
    assert_eq!(
        warm["preflight"]["modules_skipped_frontend"], 7,
        "warm={warm}"
    );
    assert_eq!(warm["prepare"]["modules_analyzed"], 0, "warm={warm}");
    assert_eq!(warm["prepare"]["hir_snapshots_encoded"], 1, "warm={warm}");
    assert_eq!(
        warm["ir_cache"]["transport_modules_reused"], 7,
        "warm={warm}"
    );
    assert_eq!(warm["ir_cache"]["generations_published"], 1, "warm={warm}");

    // 3. Clean build comparison (byte-exact parity across all 8 modules + package.json).
    let _clean = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // 4. Second consecutive edit `14 -> 15` still analyzes 1/8 and skips 7/8!
    let updated2 = fs::read_to_string(&leaf_path)
        .unwrap()
        .replace("return 14", "return 15");
    fs::write(&leaf_path, updated2).unwrap();
    let warm2 = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("warm2.json"),
        true,
    );
    assert_eq!(warm2["preflight"]["modules_analyzed"], 1, "warm2={warm2}");
    assert_eq!(
        warm2["preflight"]["modules_skipped_frontend"], 7,
        "warm2={warm2}"
    );
    assert_eq!(
        warm2["prepare"]["hir_snapshots_encoded"], 1,
        "warm2={warm2}"
    );
    assert_eq!(
        warm2["ir_cache"]["transport_modules_reused"], 7,
        "warm2={warm2}"
    );
    let _clean2 = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean2.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean);
}

#[test]
fn provider_public_signature_change_reanalyzes_consumers_with_clean_diagnostics() {
    let tmp = tempfile::tempdir().unwrap();
    let plugin = tmp.path().join("plugin");
    fs::create_dir_all(&plugin).unwrap();
    write_wasm_plugin(&plugin, &MockPluginOpts { dump_dir: None });
    let (vendor_home, pkg) = build_m8_fixture(tmp.path());

    let cold = run_emit(
        &plugin,
        &vendor_home,
        &pkg,
        &tmp.path().join("cold.json"),
        true,
    );
    assert_eq!(cold["preflight"]["modules_analyzed"], 8);

    // Change public return type `leaf_sel() → int` -> `leaf_sel() → text`.
    let leaf_path = pkg.join("src/core/leaf.fab");
    let broken = fs::read_to_string(&leaf_path).unwrap().replace(
        "fn leaf_sel() → int {\n    return 13\n}",
        "fn leaf_sel() → text {\n    return \"oops\"\n}",
    );
    fs::write(&leaf_path, broken).unwrap();

    let (cached_out, cached_counts) = run_emit_raw(
        &plugin,
        &vendor_home,
        &pkg,
        &tmp.path().join("cached_err.json"),
        true,
    );
    let (clean_out, _clean_counts) = run_emit_raw(
        &plugin,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_err.json"),
        false,
    );

    assert!(!cached_out.status.success(), "expected type error");
    assert_eq!(cached_out.status.code(), clean_out.status.code());
    assert_eq!(
        String::from_utf8_lossy(&cached_out.stderr),
        String::from_utf8_lossy(&clean_out.stderr),
        "cached diagnostic output must match clean build identically"
    );
    assert_eq!(
        cached_counts["preflight"]["modules_skipped_frontend"], 0,
        "signature change must not skip affected consumers: {cached_counts}"
    );
}

#[test]
fn unsupported_constructs_and_external_edits_fall_back_conservatively() {
    let tmp = tempfile::tempdir().unwrap();
    let plugin_cached = tmp.path().join("plugin_cached");
    let dump_cached = tmp.path().join("dump_cached");
    let plugin_clean = tmp.path().join("plugin_clean");
    let dump_clean = tmp.path().join("dump_clean");
    fs::create_dir_all(&plugin_cached).unwrap();
    fs::create_dir_all(&plugin_clean).unwrap();
    write_wasm_plugin(
        &plugin_cached,
        &MockPluginOpts {
            dump_dir: Some(&dump_cached),
        },
    );
    write_wasm_plugin(
        &plugin_clean,
        &MockPluginOpts {
            dump_dir: Some(&dump_clean),
        },
    );
    let (vendor_home, pkg) = build_m8_fixture(tmp.path());

    // Warm baseline.
    let cold = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("cold.json"),
        true,
    );
    assert_eq!(cold["preflight"]["modules_analyzed"], 8);

    // 1. Add generic export in `leaf.fab` -> conservative miss (falls back to full analysis).
    let leaf_path = pkg.join("src/core/leaf.fab");
    let orig_leaf = fs::read_to_string(&leaf_path).unwrap();
    fs::write(
        &leaf_path,
        format!("{orig_leaf}\n@ public\nfn id<T>(T x) → T {{\n    return x\n}}\n"),
    )
    .unwrap();
    let gen_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("generic.json"),
        true,
    );
    assert_eq!(
        gen_counts["preflight"]["modules_skipped_frontend"], 0,
        "generic export must trigger conservative fallback: {gen_counts}"
    );
    let _clean_gen = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_gen.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // Restore plain leaf and re-baseline.
    fs::write(&leaf_path, &orig_leaf).unwrap();
    let _ = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("rebaseline.json"),
        true,
    );

    // 2. Edit external library (`extlib:badge`) -> conservative miss (falls back cleanly).
    let badge_path = vendor_home.join("extlib/src/badge.fab");
    let orig_badge = fs::read_to_string(&badge_path).unwrap();
    fs::write(&badge_path, orig_badge.replace("7001", "7002")).unwrap();
    let ext_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("extlib.json"),
        true,
    );
    assert_eq!(
        ext_counts["preflight"]["modules_skipped_frontend"], 0,
        "external library edit must trigger conservative fallback: {ext_counts}"
    );
    let _clean_ext = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_ext.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean);

    // Restore badge and re-baseline.
    fs::write(&badge_path, &orig_badge).unwrap();
    let _ = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("rebaseline2.json"),
        true,
    );

    // 3. Route conflict (`dia:leaf_sel` duplicated) -> falls back cleanly with identical error.
    let util_path = pkg.join("src/core/util.fab");
    let orig_util = fs::read_to_string(&util_path).unwrap();
    fs::write(
        &util_path,
        orig_util.replace(
            "+++ toml\nlocale = \"en\"\n",
            "+++ toml\nlocale = \"en\"\n\n[routes]\ndia = \"@demo/dia\"\n",
        ) + "\n@ answer 'dia:leaf_sel'\nfn dup_leaf_sel(int x) → int {\n    return x\n}\n",
    )
    .unwrap();
    let (cached_route_err, route_counts) = run_emit_raw(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("route_err.json"),
        true,
    );
    let (clean_route_err, _) = run_emit_raw(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_route_err.json"),
        false,
    );
    assert!(!cached_route_err.status.success());
    assert_eq!(
        String::from_utf8_lossy(&cached_route_err.stderr),
        String::from_utf8_lossy(&clean_route_err.stderr),
        "route conflict diagnostics must match clean build identically"
    );
    assert_eq!(
        route_counts["preflight"]["modules_skipped_frontend"], 0,
        "route conflict must not skip modules: {route_counts}"
    );

    // 4. Restore util and re-baseline, then introduce a warning in leaf.fab -> conservative miss.
    fs::write(&util_path, &orig_util).unwrap();
    let _ = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("rebaseline3.json"),
        true,
    );
    let warn_leaf = orig_leaf.replace("return 13", "let int unused_val ← 42\n    return 13");
    fs::write(&leaf_path, warn_leaf).unwrap();
    let (warn_out, warn_counts) = run_emit_raw(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("warn.json"),
        true,
    );
    let (clean_warn_out, _) = run_emit_raw(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_warn.json"),
        false,
    );
    assert!(
        warn_out.status.success(),
        "expected warning-bearing build to succeed: {}",
        String::from_utf8_lossy(&warn_out.stderr)
    );
    assert!(
        !warn_out.stderr.is_empty(),
        "expected warning on stderr for unused_val"
    );
    assert_eq!(
        String::from_utf8_lossy(&warn_out.stderr),
        String::from_utf8_lossy(&clean_warn_out.stderr),
        "warning stderr must match clean build identically"
    );
    assert_eq!(
        warn_counts["preflight"]["modules_skipped_frontend"], 0,
        "warning-bearing build must fall back conservatively: {warn_counts}"
    );
}
