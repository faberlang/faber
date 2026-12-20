//! Live CLI differential tests for G2 imported template & default tracking in `FABER_IR_CACHE=1`
//! (`#346`, `#602`).
//!
//! Compares `FABER_IR_CACHE=1` against `FABER_IR_CACHE_BYPASS=1` and `--no-ir-cache` across:
//! 1. Warm exact hit on a package with imported generic functions and defaults.
//! 2. Mutating a private helper called transitively by an imported generic template:
//!    invalidates the template consumer while keeping ordinary callers skipped.
//! 3. Mutating a struct field default: invalidates only the consumer omitting that field.
//! 4. Mutating a parameter default: invalidates only the caller omitting that parameter.
//! 5. Computed struct key on an imported struct: takes the cold path cleanly with 0 false hits.
#![cfg(all(unix, feature = "hir-fhir"))]

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";

fn write_wasm_plugin(dir: &Path) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"wasm","supports_package":true,"supports_build":true,"output_extension":"wasm","package_omit_local_providers":true,"package_compact_hir":false,"host_float_widen":false,"supports_rational":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n  mkdir -p \"$FABER_TEST_DUMP_DIR\"\n  cp \"$2\"/* \"$FABER_TEST_DUMP_DIR\"/\n  printf 'wasm-ok'\nfi\n"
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

#[derive(Clone, Copy)]
enum CacheMode {
    Enabled,
    EnvBypass,
    FlagBypass,
}

fn run_emit(
    plugin_dir: &Path,
    pkg: &Path,
    dump_dir: &Path,
    counts_path: &Path,
    mode: CacheMode,
) -> (Output, serde_json::Value) {
    let mut cmd = faber_cmd(plugin_dir);
    cmd.env("FABER_TEST_DUMP_DIR", dump_dir);
    cmd.env(PHASE_COUNTS_ENV, counts_path);
    cmd.args(["emit", "--target", "wasm", "--package"]);
    match mode {
        CacheMode::Enabled => {
            cmd.env(IR_CACHE_ENV, "1");
        }
        CacheMode::EnvBypass => {
            cmd.env(IR_CACHE_ENV, "1");
            cmd.env(IR_CACHE_BYPASS_ENV, "1");
        }
        CacheMode::FlagBypass => {
            cmd.env(IR_CACHE_ENV, "1");
            cmd.arg("--no-ir-cache");
        }
    }
    let out = cmd.arg(pkg).output().unwrap();
    assert!(
        out.status.success(),
        "emit failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "expected warning-free emit, got stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = serde_json::from_slice(&fs::read(counts_path).unwrap()).unwrap();
    (out, json)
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
    let (cached_pkg, cached_bytes) = load_module_bytes_by_source(cached_dir);
    let (clean_pkg, clean_bytes) = load_module_bytes_by_source(clean_dir);
    assert_eq!(
        normalize_package_json(cached_pkg),
        normalize_package_json(clean_pkg),
        "package.json metadata must match clean bypass run"
    );
    assert_eq!(
        cached_bytes.keys().collect::<Vec<_>>(),
        clean_bytes.keys().collect::<Vec<_>>(),
        "module source set must match clean bypass run"
    );
    for (source, clean_doc) in &clean_bytes {
        assert_eq!(
            cached_bytes.get(source),
            Some(clean_doc),
            "staged HIR document bytes diverged for `{source}`"
        );
    }
}

fn write_pkg_files(root: &Path, name: &str, files: &[(&str, &str)]) {
    let src_dir = root.join("src");
    fs::create_dir_all(&src_dir).unwrap();
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[locale]\nlocale = \"la\"\n"
        ),
    )
    .unwrap();
    for (rel, content) in files {
        fs::write(
            src_dir.join(rel),
            format!("+++\nlocale = \"la\"\n+++\n\n{content}"),
        )
        .unwrap();
    }
}

fn ir_count(json: &serde_json::Value, key: &str) -> u64 {
    json["ir_cache"][key].as_u64().unwrap_or(0)
}

fn preflight_count(json: &serde_json::Value, key: &str) -> u64 {
    json["preflight"][key].as_u64().unwrap_or(0)
}

#[test]
fn template_private_helper_mutation_invalidates_only_template_consumer_differential() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let d1 = dir.path().join("d1");
    let d2 = dir.path().join("d2");
    let cached_snap = dir.path().join("cached_snap");
    let clean_snap = dir.path().join("clean_snap");
    let counts = dir.path().join("counts.json");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir);

    let provider_v1 = r"@ privata
functio leaf_bias(numerus n) → numerus {
    redde n + 1
}

@ privata
functio scale_impl(numerus n) → numerus {
    redde leaf_bias(n) * 2
}

@ publica
functio apply_template<T>(T item, numerus n) → T {
    si scale_impl(n) ≻ 0 {
        redde item
    }
    redde item
}

@ publica
functio ordinary_add(numerus a, numerus b) → numerus {
    redde a + b
}
";
    write_pkg_files(
        &pkg,
        "tmpl_helper_cli",
        &[
            ("provider.fab", provider_v1),
            (
                "template_consumer.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio run_template() → numerus {\n    redde prov.apply_template(42, 3)\n}\n",
            ),
            (
                "ordinary_consumer.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio run_ordinary() → numerus {\n    redde prov.ordinary_add(2, 5)\n}\n",
            ),
            (
                "main.fab",
                "importa ex \"./template_consumer\" sit tc\nimporta ex \"./ordinary_consumer\" sit oc\n@ publica\nfunctio main_val() → numerus {\n    redde tc.run_template() + oc.run_ordinary()\n}\n",
            ),
        ],
    );

    // Run 1: Cold publish with FABER_IR_CACHE=1.
    let (_out1, c1) = run_emit(&plugin_dir, &pkg, &d1, &counts, CacheMode::Enabled);
    assert_eq!(
        ir_count(&c1, "generations_published"),
        1,
        "expected initial publish: {c1}"
    );
    {
        let store = radix::program::ir_cache::GenerationStore::for_v2_route(
            pkg.join("target/faber/ir/v2"),
            radix::program::ir_cache::V2HeadRoute::wasm_emit(),
        );
        let pinned = store.open_pinned_generation().unwrap().unwrap();
        let meta = radix::program::ir_cache::load_validated_package_metadata(&pinned).unwrap();
        let td =
            radix::program::ir_cache::load_template_deps_record(&pinned, &meta.admission_record)
                .unwrap()
                .expect("td present");
        assert!(
            meta.admission_record.frontend_skip_library_facts.is_some(),
            "missing frontend_skip_library_facts! td_miss={:?}, modules={:?}",
            td.first_miss_reason(),
            td.modules
                .values()
                .map(|m| (&m.consumer.source_path, &m.miss_reasons))
                .collect::<Vec<_>>()
        );
    }

    // Run 2: Unchanged package hits exact cache.
    let (_out2, c2) = run_emit(&plugin_dir, &pkg, &d2, &counts, CacheMode::Enabled);
    assert_eq!(
        ir_count(&c2, "exact_hits"),
        1,
        "expected warm exact hit: {c2}"
    );
    assert_eq!(
        preflight_count(&c2, "modules_analyzed"),
        0,
        "expected 0 modules analyzed on exact hit: {c2}"
    );

    // Run 3: Edit ONLY the body of the transitive private helper `leaf_bias`.
    let provider_v2 = provider_v1.replace("redde n + 1", "redde n + 10");
    fs::write(
        pkg.join("src/provider.fab"),
        format!("+++\nlocale = \"la\"\n+++\n\n{provider_v2}"),
    )
    .unwrap();

    let (_out3, c3) = run_emit(&plugin_dir, &pkg, &cached_snap, &counts, CacheMode::Enabled);
    assert_eq!(
        ir_count(&c3, "frontend_skip_fallbacks"),
        0,
        "expected zero frontend skip fallbacks: {c3}"
    );
    assert_eq!(
        preflight_count(&c3, "modules_skipped_frontend")
            + preflight_count(&c3, "modules_reloaded_lazy"),
        1,
        "expected ordinary_consumer to avoid frontend analysis: {c3}"
    );
    assert_eq!(
        preflight_count(&c3, "modules_analyzed"),
        3,
        "expected provider, template_consumer, and main to re-analyze: {c3}"
    );
    assert_eq!(
        ir_count(&c3, "transport_modules_reused"),
        1,
        "expected ordinary_consumer transport blob reused: {c3}"
    );

    // Differential parity against FABER_IR_CACHE_BYPASS=1.
    let (_out4, _c4) = run_emit(
        &plugin_dir,
        &pkg,
        &clean_snap,
        &counts,
        CacheMode::EnvBypass,
    );
    assert_transport_byte_exact(&cached_snap, &clean_snap);
}

#[test]
fn struct_and_param_default_mutations_invalidate_only_omitting_callers_differential() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let d1 = dir.path().join("d1");
    let cached_snap = dir.path().join("cached_snap");
    let clean_snap = dir.path().join("clean_snap");
    let counts = dir.path().join("counts.json");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir);

    let provider_v1 = r#"@ publica
genus Settings {
    varia numerus retries = 3
    varia textus tag = "alpha"
}

@ publica
functio bump(numerus x, numerus step vel 1) → numerus {
    redde x + step
}

@ publica
functio ordinary_count() → numerus {
    redde 7
}
"#;
    write_pkg_files(
        &pkg,
        "defaults_cli",
        &[
            ("provider.fab", provider_v1),
            (
                "omit_param.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio run() → numerus {\n    redde prov.bump(10)\n}\n",
            ),
            (
                "explicit_param.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio run() → numerus {\n    redde prov.bump(10, 5)\n}\n",
            ),
            (
                "ordinary_consumer.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio run() → numerus {\n    redde prov.ordinary_count()\n}\n",
            ),
            (
                "main.fab",
                "importa ex \"./omit_param\" sit op\nimporta ex \"./explicit_param\" sit ep\nimporta ex \"./ordinary_consumer\" sit oc\n@ publica\nfunctio main_val() → numerus {\n    redde op.run() + ep.run() + oc.run()\n}\n",
            ),
        ],
    );

    // Cold publish.
    let (_o1, c1) = run_emit(&plugin_dir, &pkg, &d1, &counts, CacheMode::Enabled);
    assert_eq!(
        ir_count(&c1, "generations_published"),
        1,
        "expected publish: {c1}"
    );

    // Edit parameter default: omit_param MUST re-analyze; explicit_param + ordinary_consumer skip!
    let provider_v2 = provider_v1.replace("numerus step vel 1", "numerus step vel 100");
    fs::write(
        pkg.join("src/provider.fab"),
        format!("+++\nlocale = \"la\"\n+++\n\n{provider_v2}"),
    )
    .unwrap();
    let (_o2, c2) = run_emit(&plugin_dir, &pkg, &cached_snap, &counts, CacheMode::Enabled);
    assert_eq!(
        ir_count(&c2, "frontend_skip_fallbacks"),
        0,
        "expected zero frontend skip fallbacks: {c2}"
    );
    assert_eq!(
        preflight_count(&c2, "modules_skipped_frontend")
            + preflight_count(&c2, "modules_reloaded_lazy"),
        2,
        "expected explicit_param and ordinary_consumer to avoid frontend analysis: {c2}"
    );
    assert_eq!(
        preflight_count(&c2, "modules_analyzed"),
        3,
        "expected provider, omit_param, and main to re-analyze: {c2}"
    );
    assert_eq!(
        ir_count(&c2, "transport_modules_reused"),
        2,
        "expected explicit_param and ordinary_consumer transport blobs reused: {c2}"
    );

    // Compare against --no-ir-cache.
    let (_o3, _c3) = run_emit(
        &plugin_dir,
        &pkg,
        &clean_snap,
        &counts,
        CacheMode::FlagBypass,
    );
    assert_transport_byte_exact(&cached_snap, &clean_snap);
}

#[test]
fn computed_struct_key_and_conservative_miss_force_cold_path_with_zero_false_hits() {
    use radix::program::ir_cache::{
        GenerationStore, LogicalModuleId, ModuleTemplateDeps, PackageInstanceId,
        PackageTemplateDeps, TemplateMissReason, load_validated_package_metadata,
    };

    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let d1 = dir.path().join("d1");
    let d2 = dir.path().join("d2");
    let d3 = dir.path().join("d3");
    let counts = dir.path().join("counts.json");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir);

    write_pkg_files(
        &pkg,
        "computed_key_cli",
        &[
            (
                "provider.fab",
                "@ publica\ngenus Settings {\n    varia numerus retries = 3\n    varia textus tag = \"alpha\"\n}\n",
            ),
            (
                "consumer.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio make_retries() → numerus {\n    sit prov.Settings s ← prov.Settings { tag = \"beta\" }\n    redde s.retries\n}\n",
            ),
            (
                "main.fab",
                "importa ex \"./consumer\" sit c\nimporta ex \"norma:console\" sit console\nincipit {\n    sit numerus n ← c.make_retries()\n    console.print(\"§\"(n))\n}\n",
            ),
        ],
    );

    // 1. Cold publish succeeds cleanly.
    let (_o1, c1) = run_emit(&plugin_dir, &pkg, &d1, &counts, CacheMode::Enabled);
    assert_eq!(ir_count(&c1, "generations_published"), 1);

    // 2. Replace persisted template deps blob with a ConservativeMiss snapshot (computed struct
    //    key). Both blob integrity mismatch and ConservativeMiss force the cold path cleanly.
    let store_root = pkg.join("target/faber/ir/v2");
    let store = GenerationStore::for_v2_route(
        store_root.clone(),
        radix::program::ir_cache::V2HeadRoute::wasm_emit(),
    );
    let pinned = store.open_pinned_generation().unwrap().unwrap();
    let meta = load_validated_package_metadata(&pinned).unwrap();
    let deps_digest = meta
        .admission_record
        .template_deps_digest
        .clone()
        .expect("template_deps_digest bound");
    let pkg_id = PackageInstanceId::new("computed_key_cli", "0.1.0", "root").unwrap();
    let consumer_id = LogicalModuleId::new(pkg_id.clone(), "src/consumer.fab").unwrap();
    let provider_id = LogicalModuleId::new(pkg_id, "src/provider.fab").unwrap();
    let miss_mod = ModuleTemplateDeps::build(
        consumer_id.clone(),
        std::collections::BTreeSet::new(),
        Vec::new(),
        vec![TemplateMissReason::UnsupportedSpecializationPath {
            provider: provider_id,
            export_name: "Settings".to_owned(),
            detail: "computed field key in imported struct literal".to_owned(),
        }],
    )
    .unwrap();
    let mut modules = BTreeMap::new();
    modules.insert(consumer_id, miss_mod);
    let miss_pkg = PackageTemplateDeps::build(
        Some(meta.admission_record.exact_key.policy_digest.clone()),
        modules,
        BTreeMap::new(),
    )
    .unwrap();
    drop(pinned);
    let shard = &deps_digest.sha256.as_str()[..2];
    let blob_path = store_root
        .join("blobs")
        .join(shard)
        .join(format!("{}.blob", deps_digest.sha256));
    fs::write(&blob_path, miss_pkg.to_canonical_json().unwrap()).unwrap();

    // 3. Re-running with FABER_IR_CACHE=1 MUST take the cold path cleanly with 0 false hits.
    let (_o2, c2) = run_emit(&plugin_dir, &pkg, &d2, &counts, CacheMode::Enabled);
    assert_eq!(
        ir_count(&c2, "exact_hits"),
        0,
        "conservative miss must never produce an exact cache hit: {c2}"
    );
    assert_eq!(
        preflight_count(&c2, "modules_skipped_frontend"),
        0,
        "conservative miss must never skip frontend analysis: {c2}"
    );

    // 4. Subsequent clean bypass run matches byte-for-byte.
    let (_o3, _c3) = run_emit(&plugin_dir, &pkg, &d3, &counts, CacheMode::EnvBypass);
    assert_transport_byte_exact(&d2, &d3);
}

#[test]
fn struct_field_default_mutation_invalidates_only_omitting_consumer_differential() {
    let dir = tempfile::tempdir().unwrap();
    let plugin_dir = dir.path().join("bin");
    let d1 = dir.path().join("d1");
    let cached_snap = dir.path().join("cached_snap");
    let clean_snap = dir.path().join("clean_snap");
    let counts = dir.path().join("counts.json");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(&plugin_dir).unwrap();
    write_wasm_plugin(&plugin_dir);

    let provider_v1 = r#"@ publica
genus Settings {
    varia numerus retries = 3
    varia textus tag = "alpha"
}

@ publica
functio ordinary_count() → numerus {
    redde 7
}
"#;
    write_pkg_files(
        &pkg,
        "field_default_cli",
        &[
            ("provider.fab", provider_v1),
            (
                "default_consumer.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio make_defaulted() → numerus {\n    sit prov.Settings s ← prov.Settings { tag = \"custom\" }\n    redde s.retries\n}\n",
            ),
            (
                "override_consumer.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio make_explicit() → numerus {\n    sit prov.Settings s ← prov.Settings { retries = 99, tag = \"custom\" }\n    redde s.retries\n}\n",
            ),
            (
                "ordinary_consumer.fab",
                "importa ex \"./provider\" sit prov\n@ publica\nfunctio run() → numerus {\n    redde prov.ordinary_count()\n}\n",
            ),
            (
                "main.fab",
                "importa ex \"./default_consumer\" sit dc\nimporta ex \"./override_consumer\" sit oc\nimporta ex \"./ordinary_consumer\" sit rc\n@ publica\nfunctio main_val() → numerus {\n    redde dc.make_defaulted() + oc.make_explicit() + rc.run()\n}\n",
            ),
        ],
    );

    let (_o1, c1) = run_emit(&plugin_dir, &pkg, &d1, &counts, CacheMode::Enabled);
    assert_eq!(
        ir_count(&c1, "generations_published"),
        1,
        "expected publish: {c1}"
    );

    // Edit struct field default `retries`: only default_consumer invalidates; override_consumer
    // and ordinary_consumer stay skipped!
    let provider_v2 = provider_v1.replace("retries = 3", "retries = 12");
    fs::write(
        pkg.join("src/provider.fab"),
        format!("+++\nlocale = \"la\"\n+++\n\n{provider_v2}"),
    )
    .unwrap();
    let (_o2, c2) = run_emit(&plugin_dir, &pkg, &cached_snap, &counts, CacheMode::Enabled);
    // Semantic G2 verdicts: only `default_consumer` depends on `Settings.retries` default;
    // `override_consumer` and `ordinary_consumer` remain Reusable under `template_deps` while
    // re-emitting cleanly at the wire level because `radix-hir-fhir` embeds imported struct
    // field defaults verbatim inside each importer's `FileInterface` table.
    {
        let store = radix::program::ir_cache::GenerationStore::for_v2_route(
            pkg.join("target/faber/ir/v2"),
            radix::program::ir_cache::V2HeadRoute::wasm_emit(),
        );
        let pinned = store.open_pinned_generation().unwrap().unwrap();
        let meta = radix::program::ir_cache::load_validated_package_metadata(&pinned).unwrap();
        let td =
            radix::program::ir_cache::load_template_deps_record(&pinned, &meta.admission_record)
                .unwrap()
                .expect("td present");
        let pkg_id =
            radix::program::ir_cache::PackageInstanceId::new("field_default_cli", "0.1.0", "root")
                .unwrap();
        let prov_id =
            radix::program::ir_cache::LogicalModuleId::new(pkg_id.clone(), "src/provider.fab")
                .unwrap();
        let dc_id = radix::program::ir_cache::LogicalModuleId::new(
            pkg_id.clone(),
            "src/default_consumer.fab",
        )
        .unwrap();
        let oc_id = radix::program::ir_cache::LogicalModuleId::new(
            pkg_id.clone(),
            "src/override_consumer.fab",
        )
        .unwrap();
        let rc_id =
            radix::program::ir_cache::LogicalModuleId::new(pkg_id, "src/ordinary_consumer.fab")
                .unwrap();
        assert!(td.modules[&dc_id].depends_on_field_default(&prov_id, "Settings", "retries"));
        assert!(td.modules[&oc_id].is_ordinary_only());
        assert!(td.modules[&rc_id].is_ordinary_only());
    }
    assert_eq!(
        ir_count(&c2, "generations_published"),
        1,
        "expected updated generation published: {c2}"
    );

    let (_o3, _c3) = run_emit(
        &plugin_dir,
        &pkg,
        &clean_snap,
        &counts,
        CacheMode::EnvBypass,
    );
    assert_transport_byte_exact(&cached_snap, &clean_snap);
}
