use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use radix_module::codegen::Target;
use radix_module::driver::Config;

use super::{
    ConcreteArgWitness, ModuleTemplateDeps, PackageTemplateDeps, TEMPLATE_DEPS_SCHEMA_VERSION,
    TemplateDepKind, TemplateDepRecord, TemplateInstantiationKey, TemplateInvalidationReason,
    TemplateMissReason, TemplateReuseVerdict, capture_template_deps_from_analyzed_program,
    evaluate_module_template_reuse, evaluate_package_template_reuse,
};
use crate::analyze::{AnalysisSeams, analyze_package};
use crate::discovery::PackageSpec;
use crate::ir_cache::{LogicalModuleId, PackageInstanceId, Sha256Hex};
use crate::library::LibraryResolver;

fn no_locale(
    _path: &Path,
    _name: Option<&str>,
) -> Result<Option<radix_module::locale::LocalePack>, Box<radix_module::diagnostics::Diagnostic>> {
    Ok(None)
}

fn no_manifest_check(
    _spec: &PackageSpec,
) -> Result<(), Box<radix_module::diagnostics::Diagnostic>> {
    Ok(())
}

fn empty_resolver(
    _config: &Config,
    _root: &Path,
) -> Result<LibraryResolver, Vec<radix_module::diagnostics::Diagnostic>> {
    Ok(LibraryResolver::with_optional_home(None))
}

fn test_seams() -> AnalysisSeams {
    AnalysisSeams {
        locale_loader: no_locale,
        manifest_validator: no_manifest_check,
        resolver_for_package: empty_resolver,
    }
}

fn test_package_id(name: &str) -> PackageInstanceId {
    PackageInstanceId::new(name, "0.1.0", format!("local:{name}")).expect("package id")
}

fn analyze_temp_package(root: &Path) -> crate::analyze::AnalyzedProgram {
    let config = Config::default()
        .with_target(Target::HirFhir)
        .with_latin_locale();
    analyze_package(&config, root, &test_seams()).unwrap_or_else(|diags| {
        let msgs: Vec<String> = diags
            .iter()
            .map(|d| {
                format!(
                    "{} ({:?}, {:?}): {}",
                    d.message,
                    d.code,
                    d.file,
                    d.diagnostic_id
                        .map(|id| format!("{id:?}"))
                        .unwrap_or_default()
                )
            })
            .collect();
        panic!("analyze_package failed: {}", msgs.join(" | "))
    })
}

fn write_pkg_files(root: &Path, name: &str, files: &[(&str, &str)]) {
    let src_dir = root.join("src");
    fs::create_dir_all(&src_dir).expect("create src dir");
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n"
        ),
    )
    .expect("write faber.toml");
    for (rel, content) in files {
        let full = src_dir.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(full, content).expect("write source");
    }
}

fn module_id(pkg: &PackageInstanceId, rel: &str) -> LogicalModuleId {
    LogicalModuleId::new(pkg.clone(), rel).expect("module id")
}

fn policy_digest(label: &str) -> Sha256Hex {
    Sha256Hex::of_bytes(label.as_bytes())
}

#[test]
fn private_helper_edit_invalidates_template_consumer_but_preserves_ordinary_caller() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("pkg");
    let pkg = test_package_id("helper_inval");

    let provider_v1 = r"@ privata
functio leaf_bias(numerus n) → numerus {
    redde n + 1
}

@ privata
functio scale_impl(numerus n) → numerus {
    redde leaf_bias(n) * 2
}

@ publica
functio apply_template<T>(T item, numerus n) → numerus {
    redde scale_impl(n)
}

@ publica
functio ordinary_add(numerus a, numerus b) → numerus {
    redde a + b
}
";
    let template_consumer = r#"importa ex "./provider" prov

@ publica
functio run_template() → numerus {
    redde prov.apply_template(42, 3)
}
"#;
    let ordinary_consumer = r#"importa ex "./provider" prov

@ publica
functio run_ordinary() → numerus {
    redde prov.ordinary_add(2, 5)
}
"#;
    let main_src = r#"importa ex "./template_consumer" tc
importa ex "./ordinary_consumer" oc

@ publica
functio main_val() → numerus {
    redde tc.run_template() + oc.run_ordinary()
}
"#;

    write_pkg_files(
        &root,
        "helper_inval",
        &[
            ("provider.fab", provider_v1),
            ("template_consumer.fab", template_consumer),
            ("ordinary_consumer.fab", ordinary_consumer),
            ("main.fab", main_src),
        ],
    );

    let prog_v1 = analyze_temp_package(&root);
    let baseline = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &prog_v1,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture baseline");

    let tc_id = module_id(&pkg, "src/template_consumer.fab");
    let oc_id = module_id(&pkg, "src/ordinary_consumer.fab");
    let prov_id = module_id(&pkg, "src/provider.fab");

    let tc_base = &baseline.modules[&tc_id];
    assert!(tc_base.depends_on_template(&prov_id, "apply_template"));
    assert!(tc_base.depends_on_helper(&format!("{}::fn:scale_impl", prov_id.canonical_label())));
    assert!(tc_base.depends_on_helper(&format!("{}::fn:leaf_bias", prov_id.canonical_label())));
    assert!(!tc_base.has_conservative_miss());

    let oc_base = &baseline.modules[&oc_id];
    assert!(oc_base.is_ordinary_only());
    assert!(oc_base.ordinary_deps.contains(&prov_id));

    // Edit ONLY a comment inside the transitive private helper -> stays reusable.
    let provider_comment = provider_v1.replace("redde n + 1", "# harmless note\n    redde n + 1");
    fs::write(root.join("src/provider.fab"), &provider_comment).expect("write comment edit");
    let prog_comment = analyze_temp_package(&root);
    let after_comment = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &prog_comment,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture comment edit");
    let comment_verdicts = evaluate_package_template_reuse(Some(&baseline), &after_comment);
    assert_eq!(comment_verdicts[&tc_id], TemplateReuseVerdict::Reusable);
    assert_eq!(comment_verdicts[&oc_id], TemplateReuseVerdict::Reusable);

    // Edit ONLY the body of the transitive private helper `leaf_bias` (public template signature unchanged!).
    let provider_v2 = provider_v1.replace("redde n + 1", "redde n + 10");
    fs::write(root.join("src/provider.fab"), &provider_v2).expect("write v2");
    let prog_v2 = analyze_temp_package(&root);
    let after_v2 = capture_template_deps_from_analyzed_program(
        pkg,
        &prog_v2,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture v2");
    let v2_verdicts = evaluate_package_template_reuse(Some(&baseline), &after_v2);

    // Template consumer MUST be invalidated citing `leaf_bias`!
    match &v2_verdicts[&tc_id] {
        TemplateReuseVerdict::Invalidated { reasons } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    TemplateInvalidationReason::HelperBodyChanged {
                        export_name,
                        changed_helpers,
                        ..
                    } if export_name == "apply_template"
                        && changed_helpers.iter().any(|h| h.ends_with("fn:leaf_bias"))
                )),
                "expected HelperBodyChanged naming leaf_bias, got {reasons:?}"
            );
        }
        other => panic!("expected Invalidated for template_consumer, got {other:?}"),
    }

    // Unrelated ordinary caller importing ordinary_add from the SAME provider stays Reusable!
    assert_eq!(v2_verdicts[&oc_id], TemplateReuseVerdict::Reusable);
}

#[test]
fn struct_field_default_edit_invalidates_only_consumer_relying_on_default() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("pkg");
    let pkg = test_package_id("field_default");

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
    let default_consumer = r#"importa ex "./provider" prov

@ publica
functio make_defaulted() → numerus {
    varia prov.Settings s ← prov.Settings { tag = "custom" }
    redde s.retries
}
"#;
    let override_consumer = r#"importa ex "./provider" prov

@ publica
functio make_explicit() → numerus {
    varia prov.Settings s ← prov.Settings { retries = 99, tag = "custom" }
    redde s.retries
}
"#;
    let ordinary_consumer = r#"importa ex "./provider" prov

@ publica
functio run() → numerus {
    redde prov.ordinary_count()
}
"#;
    let main_src = r#"importa ex "./default_consumer" dc
importa ex "./override_consumer" oc
importa ex "./ordinary_consumer" rc

@ publica
functio main_val() → numerus {
    redde dc.make_defaulted() + oc.make_explicit() + rc.run()
}
"#;

    write_pkg_files(
        &root,
        "field_default",
        &[
            ("provider.fab", provider_v1),
            ("default_consumer.fab", default_consumer),
            ("override_consumer.fab", override_consumer),
            ("ordinary_consumer.fab", ordinary_consumer),
            ("main.fab", main_src),
        ],
    );

    let prog_v1 = analyze_temp_package(&root);
    let baseline = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &prog_v1,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture baseline");

    let prov_id = module_id(&pkg, "src/provider.fab");
    let dc_id = module_id(&pkg, "src/default_consumer.fab");
    let oc_id = module_id(&pkg, "src/override_consumer.fab");
    let rc_id = module_id(&pkg, "src/ordinary_consumer.fab");

    // Change only `retries` default expression from `3` to `12`.
    let provider_v2 =
        provider_v1.replace("varia numerus retries = 3", "varia numerus retries = 12");
    fs::write(root.join("src/provider.fab"), &provider_v2).expect("write v2");
    let prog_v2 = analyze_temp_package(&root);
    let after_v2 = capture_template_deps_from_analyzed_program(
        pkg,
        &prog_v2,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture v2");

    let dc_deps = &baseline.modules[&dc_id];
    let oc_deps = &baseline.modules[&oc_id];

    assert!(
        dc_deps.depends_on_field_default(&prov_id, "Settings", "retries"),
        "expected default_consumer to depend on Settings.retries default; got template_deps={:?}, miss_reasons={:?}",
        dc_deps.template_deps,
        dc_deps.miss_reasons
    );
    let verdicts = evaluate_package_template_reuse(Some(&baseline), &after_v2);
    match &verdicts[&dc_id] {
        TemplateReuseVerdict::Invalidated { reasons } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    TemplateInvalidationReason::DefaultExprChanged {
                        export_name,
                        member_name,
                        ..
                    } if export_name == "Settings" && member_name.as_deref() == Some("retries")
                )),
                "expected DefaultExprChanged on Settings.retries, got {reasons:?}"
            );
        }
        other => panic!("expected Invalidated for default_consumer, got {other:?}"),
    }
    assert!(!oc_deps.depends_on_field_default(&prov_id, "Settings", "retries"));
    assert_eq!(verdicts[&oc_id], TemplateReuseVerdict::Reusable);
    assert_eq!(verdicts[&rc_id], TemplateReuseVerdict::Reusable);
}

#[test]
fn varying_concrete_type_and_size_args_produce_distinct_instantiation_keys() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("pkg");
    let pkg = test_package_id("concrete_args");

    let provider = r"@ publica
functio echo_val<T>(T x) → T {
    redde x
}

@ publica
functio sized_sum<magnitudo N>(lista<numerus, magnitudo N> xs) → numerus {
    redde xs.longitudo()
}
";
    let main_v1 = r#"importa ex "./provider" prov

@ publica
functio run() → numerus {
    varia numerus a ← prov.echo_val(5)
    varia textus b ← prov.echo_val("hi")
    varia lista<numerus, magnitudo 4> xs4 ← [1, 2, 3, 4]
    varia numerus c ← prov.sized_sum(xs4)
    redde a + c
}
"#;
    let main_v2 = r#"importa ex "./provider" prov

@ publica
functio run() → numerus {
    varia numerus a ← prov.echo_val(5)
    varia textus b ← prov.echo_val("hi")
    varia lista<numerus, magnitudo 8> xs8 ← [1, 2, 3, 4, 5, 6, 7, 8]
    varia numerus c ← prov.sized_sum(xs8)
    redde a + c
}
"#;

    write_pkg_files(
        &root,
        "concrete_args",
        &[("provider.fab", provider), ("main.fab", main_v1)],
    );
    let prog_v1 = analyze_temp_package(&root);
    let baseline = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &prog_v1,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture v1");

    let main_id = module_id(&pkg, "src/main.fab");
    let prov_id = module_id(&pkg, "src/provider.fab");
    let main_deps = &baseline.modules[&main_id];

    let echo_keys: Vec<_> = main_deps
        .template_deps
        .iter()
        .filter(|rec| rec.key.provider == prov_id && rec.key.export_name == "echo_val")
        .collect();
    assert_eq!(
        echo_keys.len(),
        2,
        "expected distinct keys for echo_val<int> and echo_val<text>, got {echo_keys:?}"
    );
    assert_ne!(echo_keys[0].key.key_digest, echo_keys[1].key.key_digest);

    let sized_v1: Vec<_> = main_deps
        .template_deps
        .iter()
        .filter(|rec| rec.key.provider == prov_id && rec.key.export_name == "sized_sum")
        .collect();
    assert_eq!(
        sized_v1.len(),
        1,
        "expected 1 sized_sum dep, got {sized_v1:?}"
    );
    assert!(
        sized_v1[0]
            .key
            .concrete_args
            .contains(&ConcreteArgWitness::Size("lit:4".to_owned())),
        "expected size witness lit:4, got {:?}",
        sized_v1[0].key.concrete_args
    );

    // Also verify concrete size arg change (`size 4` -> `size 8`) produces distinct key and invalidates.
    fs::write(root.join("src/main.fab"), main_v2).expect("write v2");
    let prog_v2 = analyze_temp_package(&root);
    let after_v2 = capture_template_deps_from_analyzed_program(
        pkg,
        &prog_v2,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture v2");
    let sized_v2: Vec<_> = after_v2.modules[&main_id]
        .template_deps
        .iter()
        .filter(|rec| rec.key.provider == prov_id && rec.key.export_name == "sized_sum")
        .collect();
    assert_eq!(sized_v2.len(), 1);
    assert!(
        sized_v2[0]
            .key
            .concrete_args
            .contains(&ConcreteArgWitness::Size("lit:8".to_owned())),
        "expected size witness lit:8, got {:?}",
        sized_v2[0].key.concrete_args
    );
    assert_ne!(sized_v1[0].key.key_digest, sized_v2[0].key.key_digest);
    let verdict = evaluate_module_template_reuse(Some(main_deps), &after_v2.modules[&main_id]);
    assert!(
        verdict.is_invalidated(),
        "expected size instantiation change to invalidate, got {verdict:?}"
    );

    // Verify key builder itself distinguishes type, size, and policy witnesses.
    let k_int = TemplateInstantiationKey::build(
        prov_id.clone(),
        "f".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Type("int".to_owned())],
        Some(policy_digest("p1")),
    )
    .expect("k_int");
    let k_float = TemplateInstantiationKey::build(
        prov_id.clone(),
        "f".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Type("float".to_owned())],
        Some(policy_digest("p1")),
    )
    .expect("k_float");
    let k_s4 = TemplateInstantiationKey::build(
        prov_id.clone(),
        "f".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Size("lit:4".to_owned())],
        Some(policy_digest("p1")),
    )
    .expect("k_s4");
    let k_s8 = TemplateInstantiationKey::build(
        prov_id.clone(),
        "f".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Size("lit:8".to_owned())],
        Some(policy_digest("p1")),
    )
    .expect("k_s8");
    let k_p2 = TemplateInstantiationKey::build(
        prov_id,
        "f".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Size("lit:4".to_owned())],
        Some(policy_digest("p2")),
    )
    .expect("k_p2");
    let unique: BTreeSet<_> = [
        &k_int.key_digest,
        &k_float.key_digest,
        &k_s4.key_digest,
        &k_s8.key_digest,
        &k_p2.key_digest,
    ]
    .into_iter()
    .collect();
    assert_eq!(unique.len(), 5);
}

#[test]
fn param_default_edit_invalidates_only_omitting_caller() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("pkg");
    let pkg = test_package_id("param_default");

    let provider_v1 = r"@ publica
functio bump(numerus x, numerus step vel 1) → numerus {
    redde x + step
}
";
    let omit_caller = r#"importa ex "./provider" prov

@ publica
functio run() → numerus {
    redde prov.bump(10)
}
"#;
    let explicit_caller = r#"importa ex "./provider" prov

@ publica
functio run() → numerus {
    redde prov.bump(10, 5)
}
"#;
    let main_src = r#"importa ex "./omit_caller" oc
importa ex "./explicit_caller" ec

@ publica
functio main_val() → numerus {
    redde oc.run() + ec.run()
}
"#;

    write_pkg_files(
        &root,
        "param_default",
        &[
            ("provider.fab", provider_v1),
            ("omit_caller.fab", omit_caller),
            ("explicit_caller.fab", explicit_caller),
            ("main.fab", main_src),
        ],
    );
    let prog_v1 = analyze_temp_package(&root);
    let baseline = capture_template_deps_from_analyzed_program(
        pkg.clone(),
        &prog_v1,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture baseline");

    let prov_id = module_id(&pkg, "src/provider.fab");
    let oc_id = module_id(&pkg, "src/omit_caller.fab");
    let ec_id = module_id(&pkg, "src/explicit_caller.fab");

    assert!(baseline.modules[&oc_id].depends_on_param_default(&prov_id, "bump", "step"));
    assert!(baseline.modules[&ec_id].is_ordinary_only());

    let provider_v2 = provider_v1.replace("numerus step vel 1", "numerus step vel 100");
    fs::write(root.join("src/provider.fab"), &provider_v2).expect("write v2");
    let prog_v2 = analyze_temp_package(&root);
    let after_v2 = capture_template_deps_from_analyzed_program(
        pkg,
        &prog_v2,
        Some(policy_digest("policy-v1")),
    )
    .expect("capture v2");

    let verdicts = evaluate_package_template_reuse(Some(&baseline), &after_v2);
    match &verdicts[&oc_id] {
        TemplateReuseVerdict::Invalidated { reasons } => {
            assert!(
                reasons.iter().any(|r| matches!(
                    r,
                    TemplateInvalidationReason::DefaultExprChanged {
                        export_name,
                        member_name,
                        ..
                    } if export_name == "bump" && member_name.as_deref() == Some("step")
                )),
                "expected DefaultExprChanged on bump.step, got {reasons:?}"
            );
        }
        other => panic!("expected Invalidated for omit_caller, got {other:?}"),
    }
    assert_eq!(verdicts[&ec_id], TemplateReuseVerdict::Reusable);
}

#[test]
fn unavailable_body_tampered_record_and_missing_baseline_emit_conservative_miss() {
    let pkg = test_package_id("cold_path");
    let consumer = module_id(&pkg, "src/main.fab");
    let provider = module_id(&pkg, "src/provider.fab");

    // 1. Unavailable template body forces ConservativeMiss (cold path).
    let unavail = ModuleTemplateDeps::build(
        consumer.clone(),
        BTreeSet::new(),
        Vec::new(),
        vec![TemplateMissReason::TemplateBodyUnavailable {
            provider: provider.clone(),
            export_name: "walk_fields".to_owned(),
        }],
    )
    .expect("build unavail");
    let verdict = evaluate_module_template_reuse(Some(&unavail), &unavail);
    assert!(verdict.is_conservative_miss());

    // 2. Unsupported specialization path forces ConservativeMiss.
    let unsup = ModuleTemplateDeps::build(
        consumer.clone(),
        BTreeSet::new(),
        Vec::new(),
        vec![TemplateMissReason::UnsupportedSpecializationPath {
            provider: provider.clone(),
            export_name: "generic_fn".to_owned(),
            detail: "template referenced outside a direct call site".to_owned(),
        }],
    )
    .expect("build unsup");
    assert!(evaluate_module_template_reuse(Some(&unsup), &unsup).is_conservative_miss());

    // 3. Valid record round-trips via JSON and fails closed if tampered or schema version changes.
    let key = TemplateInstantiationKey::build(
        provider,
        "id".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Type("int".to_owned())],
        None,
    )
    .expect("key");
    let rec =
        TemplateDepRecord::build(key, Sha256Hex::of_bytes(b"body"), BTreeMap::new()).expect("rec");
    let good = ModuleTemplateDeps::build(consumer, BTreeSet::new(), vec![rec], Vec::new())
        .expect("build good");
    let json = serde_json::to_string(&good).expect("serialize");
    let reloaded: ModuleTemplateDeps = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(reloaded, good);
    assert_eq!(
        evaluate_module_template_reuse(Some(&reloaded), &good),
        TemplateReuseVerdict::Reusable
    );

    // Missing baseline -> Invalidated(NoBaselineModule).
    assert_eq!(
        evaluate_module_template_reuse(None, &good),
        TemplateReuseVerdict::Invalidated {
            reasons: vec![TemplateInvalidationReason::NoBaselineModule]
        }
    );

    // Tampered record digest -> ConservativeMiss(InvalidRecord).
    let mut tampered = good.clone();
    tampered.record_digest = Sha256Hex::of_bytes(b"tampered");
    assert!(evaluate_module_template_reuse(Some(&good), &tampered).is_conservative_miss());

    // Unsupported schema version -> ConservativeMiss(InvalidRecord).
    let mut bad_ver = good;
    bad_ver.schema_version = TEMPLATE_DEPS_SCHEMA_VERSION + 1;
    assert!(evaluate_module_template_reuse(Some(&reloaded), &bad_ver).is_conservative_miss());

    // PackageTemplateDeps JSON round-trip.
    let pkg_deps = PackageTemplateDeps::build(None, BTreeMap::new(), BTreeMap::new()).expect("pkg");
    let pkg_json = serde_json::to_string(&pkg_deps).expect("pkg json");
    let pkg_reloaded: PackageTemplateDeps = serde_json::from_str(&pkg_json).expect("pkg reload");
    assert_eq!(pkg_reloaded, pkg_deps);
}
