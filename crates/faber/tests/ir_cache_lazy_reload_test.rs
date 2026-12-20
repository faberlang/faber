//! End-to-end mixed-build integration tests integrating summary-only frontend skipping (`#339` F2)
//! with validated on-demand lazy body reload (`#343` F5 / `#344` F6).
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
            if let Some(imports) = module["imports"].as_array_mut() {
                imports.sort_by_key(|item| serde_json::to_string(item).unwrap());
            }
            if let Some(providers) = module["providers"].as_array_mut() {
                providers.sort_by_key(|item| serde_json::to_string(item).unwrap());
            }
        }
        modules.sort_by(|a, b| a["source"].as_str().cmp(&b["source"].as_str()));
    }
    value
}

fn assert_transport_byte_exact(cached_dir: &Path, clean_dir: &Path, label: &str) {
    let (cached_json, cached_mods) = load_module_bytes_by_source(cached_dir);
    let (clean_json, clean_mods) = load_module_bytes_by_source(clean_dir);
    assert_eq!(
        normalize_package_json(cached_json),
        normalize_package_json(clean_json),
        "{label}: package.json metadata mismatch between cached and clean builds"
    );
    assert_eq!(
        cached_mods.keys().collect::<Vec<_>>(),
        clean_mods.keys().collect::<Vec<_>>(),
        "{label}: module source set mismatch between cached and clean builds"
    );
    for (source, cached_bytes) in &cached_mods {
        let clean_bytes = &clean_mods[source];
        assert_eq!(
            cached_bytes, clean_bytes,
            "{label}: byte mismatch in module `{source}` between cached and clean builds"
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

/// Build the `2:2:16` (`m8`, 8 local modules + `extlib:badge`) diamond fixture.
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

fn find_cached_blob_path(pkg: &Path, source_path: &str) -> PathBuf {
    let store_root = pkg.join("target/faber/ir/v2");
    let head: serde_json::Value =
        serde_json::from_slice(&fs::read(store_root.join("heads/wasm-emit.json")).unwrap())
            .unwrap();
    let gen_id = head["generation_id"].as_str().unwrap();
    let gen_json: serde_json::Value = serde_json::from_slice(
        &fs::read(
            store_root
                .join("generations")
                .join(format!("{gen_id}.json")),
        )
        .unwrap(),
    )
    .unwrap();
    let sha = gen_json["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|art| art["module"]["source_path"].as_str() == Some(source_path))
        .unwrap()["payload_digest"]["sha256"]
        .as_str()
        .unwrap();
    store_root
        .join("blobs")
        .join(&sha[..2])
        .join(format!("{sha}.blob"))
}

#[test]
fn m8_mixed_builds_cover_repeat_leaf_mid_root_and_simultaneous_edits() {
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

    // 0. Cold build populates baseline generation.
    let cold = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("cold.json"),
        true,
    );
    assert_eq!(cold["preflight"]["modules_analyzed"], 8, "cold={cold}");
    assert_eq!(cold["preflight"]["modules_skipped_frontend"], 0);
    assert_eq!(cold["preflight"]["modules_reloaded_lazy"], 0);
    assert_eq!(cold["preflight"]["lazy_reload_fallbacks"], 0);
    assert_eq!(cold["decodes"]["hir_document_decodes"], 0);
    assert_eq!(cold["prepare"]["hir_snapshots_encoded"], 8);

    // 1. Repeat (no-op exact hit): 0 analyzed, 0 skipped, 0 reloaded, 0 encoded, 0 decodes.
    let repeat = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("repeat.json"),
        true,
    );
    assert_eq!(repeat["ir_cache"]["exact_hits"], 1, "repeat={repeat}");
    assert_eq!(repeat["preflight"]["modules_analyzed"], 0);
    assert_eq!(repeat["preflight"]["modules_skipped_frontend"], 0);
    assert_eq!(repeat["preflight"]["modules_reloaded_lazy"], 0);
    assert_eq!(repeat["decodes"]["hir_document_decodes"], 0);
    assert_eq!(repeat["prepare"]["hir_snapshots_encoded"], 0);
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_repeat.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "repeat");

    // 2. Local leaf body edit (`leaf_sel 13 -> 14`): 1 analyzed, 7 skipped, 0 reloaded, 0 decodes.
    let leaf_path = pkg.join("src/core/leaf.fab");
    let leaf_14 = fs::read_to_string(&leaf_path)
        .unwrap()
        .replace("return 13", "return 14");
    fs::write(&leaf_path, &leaf_14).unwrap();
    let leaf_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("leaf.json"),
        true,
    );
    assert_eq!(
        leaf_counts["preflight"]["modules_analyzed"], 1,
        "{leaf_counts}"
    );
    assert_eq!(
        leaf_counts["preflight"]["modules_skipped_frontend"], 7,
        "{leaf_counts}"
    );
    assert_eq!(
        leaf_counts["preflight"]["modules_reloaded_lazy"], 0,
        "{leaf_counts}"
    );
    assert_eq!(
        leaf_counts["preflight"]["lazy_reload_fallbacks"], 0,
        "{leaf_counts}"
    );
    assert_eq!(
        leaf_counts["decodes"]["hir_document_decodes"], 0,
        "{leaf_counts}"
    );
    assert_eq!(
        leaf_counts["prepare"]["hir_snapshots_encoded"], 1,
        "{leaf_counts}"
    );
    assert_eq!(
        leaf_counts["ir_cache"]["transport_modules_reused"], 7,
        "{leaf_counts}"
    );
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_leaf.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "leaf_body_edit");

    // 3a. Mid-tier helper edit (`branch_0/helper.fab`): 1 analyzed, 1 lazily reloaded (`leaf.fab`),
    //     6 summary-skipped with 0 HIR decode!
    let helper0_path = pkg.join("src/mid/branch_0/helper.fab");
    let helper0_orig = fs::read_to_string(&helper0_path).unwrap();
    fs::write(&helper0_path, helper0_orig.replace("+ 500 +", "+ 501 +")).unwrap();
    let helper0_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("helper0.json"),
        true,
    );
    assert_eq!(
        helper0_counts["preflight"]["modules_analyzed"], 1,
        "{helper0_counts}"
    );
    assert_eq!(
        helper0_counts["preflight"]["modules_reloaded_lazy"], 1,
        "{helper0_counts}"
    );
    assert_eq!(
        helper0_counts["preflight"]["modules_skipped_frontend"], 6,
        "{helper0_counts}"
    );
    assert_eq!(
        helper0_counts["preflight"]["lazy_reload_fallbacks"], 0,
        "{helper0_counts}"
    );
    assert_eq!(
        helper0_counts["decodes"]["hir_document_decodes"], 1,
        "{helper0_counts}"
    );
    assert_eq!(
        helper0_counts["prepare"]["hir_snapshots_encoded"], 1,
        "{helper0_counts}"
    );
    assert_eq!(
        helper0_counts["ir_cache"]["transport_modules_reused"], 7,
        "{helper0_counts}"
    );
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_helper0.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "mid_helper_edit");

    // 3b. Mid-branch node edit (`branch_0/node.fab`): exercises lazy reload of `alt/util.fab`
    //     (which carries external library `extlib:badge`) while skipping 3 untouched modules.
    let node0_path = pkg.join("src/mid/branch_0/node.fab");
    let node0_orig = fs::read_to_string(&node0_path).unwrap();
    fs::write(
        &node0_path,
        node0_orig.replace("return 1000", "return 1005"),
    )
    .unwrap();
    let node0_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("node0.json"),
        true,
    );
    assert_eq!(
        node0_counts["preflight"]["modules_analyzed"], 1,
        "{node0_counts}"
    );
    assert_eq!(
        node0_counts["preflight"]["modules_reloaded_lazy"], 4,
        "{node0_counts}"
    );
    assert_eq!(
        node0_counts["preflight"]["modules_skipped_frontend"], 3,
        "{node0_counts}"
    );
    assert_eq!(
        node0_counts["preflight"]["lazy_reload_fallbacks"], 0,
        "{node0_counts}"
    );
    assert_eq!(
        node0_counts["decodes"]["hir_document_decodes"], 4,
        "{node0_counts}"
    );
    assert_eq!(
        node0_counts["prepare"]["hir_snapshots_encoded"], 1,
        "{node0_counts}"
    );
    assert_eq!(
        node0_counts["ir_cache"]["transport_modules_reused"], 7,
        "{node0_counts}"
    );
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_node0.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "mid_node_edit");

    // 3c. Root edit (`src/main.fab`): 1 analyzed, 7 lazily reloaded, 0 skipped, 1 encoded, 7 reused.
    let main_path = pkg.join("src/main.fab");
    let main_orig = fs::read_to_string(&main_path).unwrap();
    fs::write(
        &main_path,
        main_orig.replace("mut int total ← 0", "mut int total ← 9"),
    )
    .unwrap();
    let root_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("root.json"),
        true,
    );
    assert_eq!(
        root_counts["preflight"]["modules_analyzed"], 1,
        "{root_counts}"
    );
    assert_eq!(
        root_counts["preflight"]["modules_reloaded_lazy"], 7,
        "{root_counts}"
    );
    assert_eq!(
        root_counts["preflight"]["modules_skipped_frontend"], 0,
        "{root_counts}"
    );
    assert_eq!(
        root_counts["preflight"]["lazy_reload_fallbacks"], 0,
        "{root_counts}"
    );
    assert_eq!(
        root_counts["decodes"]["hir_document_decodes"], 7,
        "{root_counts}"
    );
    assert_eq!(
        root_counts["prepare"]["hir_snapshots_encoded"], 1,
        "{root_counts}"
    );
    assert_eq!(
        root_counts["ir_cache"]["transport_modules_reused"], 7,
        "{root_counts}"
    );
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_root.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "root_edit");

    // 3d. Simultaneous leaf + root body edit: 2 analyzed, 6 lazily reloaded (receiving fresh leaf).
    let leaf_15 = leaf_14.replace("return 14", "return 15");
    fs::write(&leaf_path, &leaf_15).unwrap();
    fs::write(
        &main_path,
        main_orig.replace("mut int total ← 0", "mut int total ← 12"),
    )
    .unwrap();
    let both_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("both.json"),
        true,
    );
    assert_eq!(
        both_counts["preflight"]["modules_analyzed"], 2,
        "{both_counts}"
    );
    assert_eq!(
        both_counts["preflight"]["modules_reloaded_lazy"], 6,
        "{both_counts}"
    );
    assert_eq!(
        both_counts["preflight"]["modules_skipped_frontend"], 0,
        "{both_counts}"
    );
    assert_eq!(
        both_counts["prepare"]["hir_snapshots_encoded"], 2,
        "{both_counts}"
    );
    assert_eq!(
        both_counts["ir_cache"]["transport_modules_reused"], 6,
        "{both_counts}"
    );
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_both.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "simultaneous_leaf_and_root");
}

#[test]
fn m8_signature_external_unsupported_and_corrupt_blob_fall_back_safely() {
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

    // Baseline cold build.
    let _ = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("cold.json"),
        true,
    );

    // 4. Public signature change (`leaf_sel() → int` -> `leaf_sel() → text`).
    let leaf_path = pkg.join("src/core/leaf.fab");
    let orig_leaf = fs::read_to_string(&leaf_path).unwrap();
    fs::write(
        &leaf_path,
        orig_leaf.replace(
            "fn leaf_sel() → int {\n    return 13\n}",
            "fn leaf_sel() → text {\n    return \"oops\"\n}",
        ),
    )
    .unwrap();
    let (sig_cached_out, sig_cached_counts) = run_emit_raw(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("sig_cached.json"),
        true,
    );
    let (sig_clean_out, _) = run_emit_raw(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("sig_clean.json"),
        false,
    );
    assert!(!sig_cached_out.status.success());
    assert_eq!(sig_cached_out.status.code(), sig_clean_out.status.code());
    assert_eq!(
        String::from_utf8_lossy(&sig_cached_out.stderr),
        String::from_utf8_lossy(&sig_clean_out.stderr),
        "signature edit diagnostics must match clean build identically"
    );
    assert_eq!(
        sig_cached_counts["preflight"]["modules_skipped_frontend"],
        0
    );
    assert_eq!(sig_cached_counts["preflight"]["modules_reloaded_lazy"], 0);

    // Restore leaf and re-baseline.
    fs::write(&leaf_path, &orig_leaf).unwrap();
    let _ = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("rebaseline_sig.json"),
        true,
    );

    // 5. External provider edit (`extlib:badge` 7001 -> 7002).
    let badge_path = vendor_home.join("extlib/src/badge.fab");
    let orig_badge = fs::read_to_string(&badge_path).unwrap();
    fs::write(&badge_path, orig_badge.replace("7001", "7002")).unwrap();
    let ext_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("ext.json"),
        true,
    );
    assert_eq!(ext_counts["preflight"]["modules_skipped_frontend"], 0);
    assert_eq!(ext_counts["preflight"]["modules_reloaded_lazy"], 0);
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_ext.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "external_provider_edit");

    // Restore badge and re-baseline.
    fs::write(&badge_path, &orig_badge).unwrap();
    let _ = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("rebaseline_ext.json"),
        true,
    );

    // 6. Unsupported body-use edit (generic export in leaf.fab).
    fs::write(
        &leaf_path,
        format!("{orig_leaf}\n@ public\nfn id<T>(T x) → T {{\n    return x\n}}\n"),
    )
    .unwrap();
    let gen_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("gen.json"),
        true,
    );
    assert_eq!(gen_counts["preflight"]["modules_skipped_frontend"], 0);
    assert_eq!(gen_counts["preflight"]["modules_reloaded_lazy"], 0);
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_gen.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "unsupported_generic_edit");

    // Restore leaf and re-baseline.
    fs::write(&leaf_path, &orig_leaf).unwrap();
    let _ = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("rebaseline_corrupt.json"),
        true,
    );

    // 7. Corrupt cached blob on demanded provider (`src/core/leaf.fab`) during lazy reload.
    let leaf_blob = find_cached_blob_path(&pkg, "src/core/leaf.fab");
    assert!(leaf_blob.is_file(), "expected cached blob at {leaf_blob:?}");
    fs::write(&leaf_blob, b"corrupted-hir-blob").unwrap();

    let helper0_path = pkg.join("src/mid/branch_0/helper.fab");
    let helper0_orig = fs::read_to_string(&helper0_path).unwrap();
    fs::write(&helper0_path, helper0_orig.replace("+ 500 +", "+ 502 +")).unwrap();

    let corrupt_counts = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("corrupt.json"),
        true,
    );
    // The pinned-generation gate rejects a corrupted blob before any partial arena is built,
    // falls back cleanly to full source analysis, and atomically replaces the corrupt blob.
    assert!(
        corrupt_counts["ir_cache"]["blobs_replaced_corrupt"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected blobs_replaced_corrupt >= 1 on corrupt demanded blob: {corrupt_counts}"
    );
    assert_eq!(
        corrupt_counts["preflight"]["modules_reloaded_lazy"], 0,
        "corrupt reload must leave zero leaked partial arenas: {corrupt_counts}"
    );
    assert_eq!(
        corrupt_counts["preflight"]["modules_skipped_frontend"], 0,
        "corrupt reload must fall back cleanly to full analysis: {corrupt_counts}"
    );
    let _ = run_emit(
        &plugin_clean,
        &vendor_home,
        &pkg,
        &tmp.path().join("clean_corrupt.json"),
        false,
    );
    assert_transport_byte_exact(&dump_cached, &dump_clean, "corrupt_demanded_blob_fallback");

    // Confirm cache recovered cleanly on the next mid-tier edit.
    fs::write(&helper0_path, helper0_orig.replace("+ 500 +", "+ 503 +")).unwrap();
    let recovered = run_emit(
        &plugin_cached,
        &vendor_home,
        &pkg,
        &tmp.path().join("recovered.json"),
        true,
    );
    assert_eq!(recovered["preflight"]["modules_analyzed"], 1, "{recovered}");
    assert_eq!(
        recovered["preflight"]["modules_reloaded_lazy"], 1,
        "{recovered}"
    );
    assert_eq!(
        recovered["preflight"]["modules_skipped_frontend"], 6,
        "{recovered}"
    );
    assert_eq!(
        recovered["preflight"]["lazy_reload_fallbacks"], 0,
        "{recovered}"
    );
}
