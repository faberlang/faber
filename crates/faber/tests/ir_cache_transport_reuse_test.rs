//! End-to-end tests for per-module transport reuse after fresh analysis (F1, #338)
//! on the exact `2:2:16` (`m8`, 8-module) diamond fixture from `provider_mutation_matrix.py`.
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";
const MOD: i64 = 1_000_000_007;

struct MockPluginOpts<'a> {
    omit_local: bool,
    compact_hir: bool,
    host_float_widen: bool,
    supports_rational: bool,
    package_module_digests: bool,
    dump_dir: Option<&'a Path>,
}

impl Default for MockPluginOpts<'_> {
    fn default() -> Self {
        Self {
            omit_local: true,
            compact_hir: false,
            host_float_widen: false,
            supports_rational: false,
            package_module_digests: false,
            dump_dir: None,
        }
    }
}

fn write_wasm_plugin(dir: &Path, opts: &MockPluginOpts<'_>) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":{},"package_compact_hir":{},"host_float_widen":{},"supports_rational":{},"package_module_digests":{},"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        opts.omit_local,
        opts.compact_hir,
        opts.host_float_widen,
        opts.supports_rational,
        opts.package_module_digests,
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
/// Returns `(vendor_home, consumer_dir)`.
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

fn run_emit(
    plugin_dir: &Path,
    vendor_home: &Path,
    pkg: &Path,
    counts_path: &Path,
    use_cache: bool,
) -> serde_json::Value {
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
    serde_json::from_slice(&fs::read(counts_path).unwrap()).unwrap()
}

/// Load a captured transport directory keyed by resolved `source` identity from `package.json`.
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
    if let Some(modules) = value
        .get_mut("modules")
        .and_then(serde_json::Value::as_array_mut)
    {
        for module in modules.iter_mut() {
            if let Some(imports) = module
                .get_mut("imports")
                .and_then(serde_json::Value::as_array_mut)
            {
                imports.sort_by_key(|item| serde_json::to_string(item).unwrap());
            }
            if let Some(providers) = module
                .get_mut("providers")
                .and_then(serde_json::Value::as_array_mut)
            {
                providers.sort_by_key(|item| serde_json::to_string(item).unwrap());
            }
        }
        modules.sort_by(|a, b| a["source"].as_str().cmp(&b["source"].as_str()));
    }
    value
}

fn assert_byte_parity(reused_dir: &Path, fresh_dir: &Path, label: &str) {
    let (reused_pkg, reused_docs) = load_module_bytes_by_source(reused_dir);
    let (fresh_pkg, fresh_docs) = load_module_bytes_by_source(fresh_dir);
    assert_eq!(
        normalize_package_json(reused_pkg),
        normalize_package_json(fresh_pkg),
        "{label}: package.json differs from fresh build"
    );
    assert_eq!(reused_docs.len(), 8, "{label}: expected 8 modules");
    let fresh_keys: Vec<_> = fresh_docs.keys().collect();
    let reused_keys: Vec<_> = reused_docs.keys().collect();
    assert_eq!(
        reused_keys, fresh_keys,
        "{label}: module source sets differ"
    );
    for (source, fresh_bytes) in &fresh_docs {
        assert_eq!(
            &reused_docs[source], fresh_bytes,
            "{label}: module `{source}` bytes differ from fresh clean build"
        );
    }
}

fn replace_once(path: &Path, old: &str, new: &str) {
    let text = fs::read_to_string(path).unwrap();
    assert_eq!(
        text.matches(old).count(),
        1,
        "expected exactly one occurrence of `{old}` in {}",
        path.display()
    );
    fs::write(path, text.replacen(old, new, 1)).unwrap();
}

fn cache_root(pkg: &Path) -> PathBuf {
    pkg.join("target/faber/ir/v2")
}

/// Find the cached blob path backing a specific module source in the current head generation.
fn blob_path_for_module(pkg: &Path, source: &str) -> PathBuf {
    let root = cache_root(pkg);
    let head: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("heads/wasm-emit.json")).unwrap()).unwrap();
    let gen_id = head["generation_id"].as_str().unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(
        &fs::read(root.join("generations").join(format!("{gen_id}.json"))).unwrap(),
    )
    .unwrap();
    let artifact = manifest["artifacts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["module"]["source_path"].as_str() == Some(source))
        .unwrap();
    let sha = artifact["payload_digest"]["sha256"].as_str().unwrap();
    root.join("blobs")
        .join(&sha[..2])
        .join(format!("{sha}.blob"))
}

#[test]
fn m8_transport_reuse_scenarios_match_fresh_builds_byte_for_byte() {
    let dir = tempfile::tempdir().unwrap();
    let (vendor_home, pkg) = build_m8_fixture(dir.path());
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();

    // 1. Cold opt-in populate (reduced, pretty).
    let cold_dump = dir.path().join("dump-cold");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&cold_dump),
            ..Default::default()
        },
    );
    let cold_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("cold.json"),
        true,
    );
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(cold_counts["ir_cache"]["transport_modules_reused"], 0);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert_eq!(cold_counts["prepare"]["hir_snapshots_encoded"], 8);

    // 2. No-op repeat -> whole-package exact hit, 0 encodes!
    let noop_dump = dir.path().join("dump-noop");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&noop_dump),
            ..Default::default()
        },
    );
    let noop_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("noop.json"),
        true,
    );
    assert_eq!(noop_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(noop_counts["preflight"]["analyses"], 0);
    assert_eq!(noop_counts["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(noop_counts["ir_cache"]["transport_modules_reused"], 0);
    assert_byte_parity(&noop_dump, &cold_dump, "noop exact hit");

    // 3. leaf_sel 13 -> 14 (reduced carriage): ONLY 1 module re-encoded, 7/8 reused byte-for-byte!
    replace_once(&pkg.join("src/core/leaf.fab"), "return 13", "return 14");
    let leaf_reused_dump = dir.path().join("dump-leaf-reused");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&leaf_reused_dump),
            ..Default::default()
        },
    );
    let leaf_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("leaf.json"),
        true,
    );
    assert_eq!(leaf_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(leaf_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(leaf_counts["preflight"]["analyses"], 1);
    assert_eq!(leaf_counts["prepare"]["analyses"], 0);
    assert_eq!(leaf_counts["prepare"]["hir_snapshots_encoded"], 1);
    assert_eq!(leaf_counts["ir_cache"]["transport_modules_reused"], 7);
    assert_eq!(leaf_counts["ir_cache"]["generations_published"], 1);
    assert_eq!(leaf_counts["transport"]["document_writes"], 8);
    assert_eq!(leaf_counts["transport"]["manifest_writes"], 1);

    let leaf_fresh_dump = dir.path().join("dump-leaf-fresh");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&leaf_fresh_dump),
            ..Default::default()
        },
    );
    let leaf_fresh = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("leaf-fresh.json"),
        false,
    );
    assert_eq!(leaf_fresh["prepare"]["hir_snapshots_encoded"], 8);
    assert_byte_parity(&leaf_reused_dump, &leaf_fresh_dump, "leaf_sel 13 -> 14");

    // 4. Declaration reorder in src/core/leaf.fab (reduced carriage):
    // byte-identical to fresh build; count matches exact modules whose own HIR stayed unchanged.
    let old_block = "@ public\nfn leaf_base(int x) → int {\n    return leaf_work(x) + 11\n}\n\n@ public\nfn leaf_sel() → int {\n    return 14\n}";
    let new_block = "@ public\nfn leaf_sel() → int {\n    return 14\n}\n\n@ public\nfn leaf_base(int x) → int {\n    return leaf_work(x) + 11\n}";
    replace_once(&pkg.join("src/core/leaf.fab"), old_block, new_block);
    let (_, before_reorder_docs) = load_module_bytes_by_source(&leaf_fresh_dump);
    let reorder_reused_dump = dir.path().join("dump-reorder-reused");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&reorder_reused_dump),
            ..Default::default()
        },
    );
    let reorder_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("reorder.json"),
        true,
    );
    assert_eq!(reorder_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(reorder_counts["preflight"]["analyses"], 1);
    let reorder_fresh_dump = dir.path().join("dump-reorder-fresh");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&reorder_fresh_dump),
            ..Default::default()
        },
    );
    let _ = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("reorder-fresh.json"),
        false,
    );
    assert_byte_parity(
        &reorder_reused_dump,
        &reorder_fresh_dump,
        "declaration_reorder",
    );
    let (_, after_reorder_docs) = load_module_bytes_by_source(&reorder_fresh_dump);
    let reorder_changed_count = after_reorder_docs
        .iter()
        .filter(|(src, bytes)| before_reorder_docs.get(*src) != Some(*bytes))
        .count() as u64;
    assert_eq!(
        reorder_counts["prepare"]["hir_snapshots_encoded"]
            .as_u64()
            .unwrap()
            + reorder_counts["ir_cache"]["transport_modules_reused"]
                .as_u64()
                .unwrap(),
        8
    );
    assert_eq!(
        reorder_counts["prepare"]["hir_snapshots_encoded"]
            .as_u64()
            .unwrap(),
        reorder_changed_count,
        "declaration_reorder should re-encode exactly the modules whose own HIR bytes changed: counts={reorder_counts}"
    );

    // 5. extlib:badge 7001 -> 7002 (reduced carriage):
    // 4 modules embed extlib:badge -> 4 re-encoded, 4/8 reused byte-for-byte!
    replace_once(
        &vendor_home.join("extlib/src/badge.fab"),
        "return 7001",
        "return 7002",
    );
    let badge_reused_dump = dir.path().join("dump-badge-reused");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&badge_reused_dump),
            ..Default::default()
        },
    );
    let badge_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("badge.json"),
        true,
    );
    assert_eq!(badge_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(badge_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(badge_counts["preflight"]["analyses"], 1);
    assert_eq!(badge_counts["prepare"]["analyses"], 0);
    assert_eq!(badge_counts["prepare"]["hir_snapshots_encoded"], 4);
    assert_eq!(badge_counts["ir_cache"]["transport_modules_reused"], 4);
    assert_eq!(badge_counts["ir_cache"]["generations_published"], 1);
    let badge_fresh_dump = dir.path().join("dump-badge-fresh");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&badge_fresh_dump),
            ..Default::default()
        },
    );
    let _ = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("badge-fresh.json"),
        false,
    );
    assert_byte_parity(
        &badge_reused_dump,
        &badge_fresh_dump,
        "extlib:badge 7001 -> 7002",
    );

    // 6. Corrupted single module blob: `GenerationStore::open_pinned_generation` fails closed
    // for the whole generation, so all 8 modules re-encode freshly, zero corrupt bytes are served,
    // and the corrupt blob is replaced atomically to heal the cache.
    let corrupt_blob = blob_path_for_module(&pkg, "src/core/util.fab");
    let mut corrupt_bytes = fs::read(&corrupt_blob).unwrap();
    corrupt_bytes[0] ^= 0xff;
    fs::write(&corrupt_blob, corrupt_bytes).unwrap();
    let heal_dump = dir.path().join("dump-heal");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&heal_dump),
            ..Default::default()
        },
    );
    let heal_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("heal.json"),
        true,
    );
    assert_eq!(heal_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(heal_counts["ir_cache"]["exact_misses"], 1);
    assert_eq!(heal_counts["prepare"]["hir_snapshots_encoded"], 8);
    assert_eq!(heal_counts["ir_cache"]["transport_modules_reused"], 0);
    assert_eq!(heal_counts["ir_cache"]["generations_published"], 1);
    assert!(
        heal_counts["ir_cache"]["blobs_replaced_corrupt"]
            .as_u64()
            .unwrap()
            >= 1,
        "expected corrupt blob replacement: {heal_counts}"
    );
    assert_byte_parity(&heal_dump, &badge_fresh_dump, "corrupted single blob heal");

    // Subsequent run hits whole-package exact cache again!
    let post_heal = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("post-heal.json"),
        true,
    );
    assert_eq!(post_heal["ir_cache"]["exact_hits"], 1);
    assert_eq!(post_heal["prepare"]["hir_snapshots_encoded"], 0);

    // 7. Capability/encoding switch (compact_hir = true): 0/8 reused, 8/8 re-encoded!
    let compact_reused_dump = dir.path().join("dump-compact-reused");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            compact_hir: true,
            dump_dir: Some(&compact_reused_dump),
            ..Default::default()
        },
    );
    let compact_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("compact.json"),
        true,
    );
    assert_eq!(compact_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(compact_counts["prepare"]["hir_snapshots_encoded"], 8);
    assert_eq!(compact_counts["ir_cache"]["transport_modules_reused"], 0);
    let compact_fresh_dump = dir.path().join("dump-compact-fresh");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            compact_hir: true,
            dump_dir: Some(&compact_fresh_dump),
            ..Default::default()
        },
    );
    let _ = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("compact-fresh.json"),
        false,
    );
    assert_byte_parity(
        &compact_reused_dump,
        &compact_fresh_dump,
        "compact_hir switch",
    );

    // 8. Widening switch (host_float_widen = true): 0/8 reused, 8/8 re-encoded!
    let widen_reused_dump = dir.path().join("dump-widen-reused");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            compact_hir: true,
            host_float_widen: true,
            dump_dir: Some(&widen_reused_dump),
            ..Default::default()
        },
    );
    let widen_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("widen.json"),
        true,
    );
    assert_eq!(widen_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(widen_counts["prepare"]["hir_snapshots_encoded"], 8);
    assert_eq!(widen_counts["ir_cache"]["transport_modules_reused"], 0);
    let widen_fresh_dump = dir.path().join("dump-widen-fresh");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            compact_hir: true,
            host_float_widen: true,
            dump_dir: Some(&widen_fresh_dump),
            ..Default::default()
        },
    );
    let _ = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("widen-fresh.json"),
        false,
    );
    assert_byte_parity(
        &widen_reused_dump,
        &widen_fresh_dump,
        "host_float_widen switch",
    );

    // 9. Full carriage (omit_local = false): 0/8 reused, 8/8 re-encoded, never publishes full carriage!
    let full_reused_dump = dir.path().join("dump-full-reused");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            omit_local: false,
            dump_dir: Some(&full_reused_dump),
            ..Default::default()
        },
    );
    let full_counts = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("full.json"),
        true,
    );
    assert_eq!(full_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(full_counts["prepare"]["hir_snapshots_encoded"], 8);
    assert_eq!(full_counts["ir_cache"]["transport_modules_reused"], 0);
    assert_eq!(full_counts["ir_cache"]["generations_published"], 0);
    let full_fresh_dump = dir.path().join("dump-full-fresh");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            omit_local: false,
            dump_dir: Some(&full_fresh_dump),
            ..Default::default()
        },
    );
    let _ = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("full-fresh.json"),
        false,
    );
    assert_byte_parity(&full_reused_dump, &full_fresh_dump, "full carriage");

    // Editing leaf_sel under full carriage also safely misses all 8/8!
    replace_once(&pkg.join("src/core/leaf.fab"), "return 14", "return 15");
    let full_edit_reused_dump = dir.path().join("dump-full-edit-reused");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            omit_local: false,
            dump_dir: Some(&full_edit_reused_dump),
            ..Default::default()
        },
    );
    let full_edit = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("full-edit.json"),
        true,
    );
    assert_eq!(full_edit["prepare"]["hir_snapshots_encoded"], 8);
    assert_eq!(full_edit["ir_cache"]["transport_modules_reused"], 0);
    let full_edit_fresh_dump = dir.path().join("dump-full-edit-fresh");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            omit_local: false,
            dump_dir: Some(&full_edit_fresh_dump),
            ..Default::default()
        },
    );
    let _ = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("full-edit-fresh.json"),
        false,
    );
    assert_byte_parity(
        &full_edit_reused_dump,
        &full_edit_fresh_dump,
        "full carriage leaf_sel edit",
    );
}

fn load_module_digests(dump_dir: &Path) -> BTreeMap<String, Option<String>> {
    let meta: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dump_dir.join("package.json")).unwrap()).unwrap();
    meta["modules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|module| {
            let source = module["source"].as_str().unwrap().to_owned();
            let digest = module
                .get("module_digest")
                .map(|value| value.as_str().unwrap().to_owned());
            (source, digest)
        })
        .collect()
}

#[test]
fn module_digest_ipc_is_capability_negotiated_and_stable_across_leaf_edit() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    fs::create_dir_all(&plugin_dir).unwrap();
    let (vendor_home, pkg) = build_m8_fixture(dir.path());

    // 1. Cold run with legacy plugin (package_module_digests=false): omits module_digest.
    let legacy_cold_dump = dir.path().join("dump-legacy-cold");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            dump_dir: Some(&legacy_cold_dump),
            ..Default::default()
        },
    );
    let legacy_cold = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("legacy-cold.json"),
        true,
    );
    assert_eq!(legacy_cold["ir_cache"]["generations_published"], 1);
    let legacy_cold_digests = load_module_digests(&legacy_cold_dump);
    assert_eq!(legacy_cold_digests.len(), 8);
    assert!(legacy_cold_digests.values().all(Option::is_none));

    // 2. Exact hit with modern plugin (package_module_digests=true): still hits & exposes digests.
    let modern_hit_dump = dir.path().join("dump-modern-hit");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            package_module_digests: true,
            dump_dir: Some(&modern_hit_dump),
            ..Default::default()
        },
    );
    let modern_hit = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("modern-hit.json"),
        true,
    );
    assert_eq!(modern_hit["ir_cache"]["exact_hits"], 1);
    let base_digests = load_module_digests(&modern_hit_dump);
    assert_eq!(base_digests.len(), 8);
    for (source, digest) in &base_digests {
        let hex = digest
            .as_deref()
            .unwrap_or_else(|| panic!("missing module_digest for {source}"));
        assert_eq!(hex.len(), 64, "{source}: {hex}");
        assert!(
            hex.bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
            "{source}: {hex}"
        );
    }

    // 3. Exact hit back with legacy plugin: still hits & omits module_digest completely.
    let legacy_hit_dump = dir.path().join("dump-legacy-hit");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            package_module_digests: false,
            dump_dir: Some(&legacy_hit_dump),
            ..Default::default()
        },
    );
    let legacy_hit = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("legacy-hit.json"),
        true,
    );
    assert_eq!(legacy_hit["ir_cache"]["exact_hits"], 1);
    assert!(
        load_module_digests(&legacy_hit_dump)
            .values()
            .all(Option::is_none)
    );

    // 4. Leaf edit with modern plugin: only src/core/leaf.fab digest changes; 7 unchanged keep exact digest.
    replace_once(&pkg.join("src/core/leaf.fab"), "return 13", "return 14");
    let modern_leaf_dump = dir.path().join("dump-modern-leaf");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            package_module_digests: true,
            dump_dir: Some(&modern_leaf_dump),
            ..Default::default()
        },
    );
    let modern_leaf = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("modern-leaf.json"),
        true,
    );
    assert_eq!(modern_leaf["ir_cache"]["exact_hits"], 0);
    let after_digests = load_module_digests(&modern_leaf_dump);
    assert_eq!(after_digests.len(), 8);
    let mut changed = Vec::new();
    for (source, after) in &after_digests {
        assert!(after.is_some(), "missing module_digest for {source}");
        if base_digests.get(source) != Some(after) {
            changed.push(source.clone());
        }
    }
    assert_eq!(changed, vec!["src/core/leaf.fab".to_owned()]);

    // 5. FABER_IR_CACHE disabled: remains opt-in and omits module_digest even when negotiated.
    let disabled_dump = dir.path().join("dump-disabled");
    write_wasm_plugin(
        &plugin_dir,
        &MockPluginOpts {
            package_module_digests: true,
            dump_dir: Some(&disabled_dump),
            ..Default::default()
        },
    );
    let _ = run_emit(
        &plugin_dir,
        &vendor_home,
        &pkg,
        &dir.path().join("disabled.json"),
        false,
    );
    assert!(
        load_module_digests(&disabled_dump)
            .values()
            .all(Option::is_none)
    );
}
