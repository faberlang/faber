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
functio leaf_bias(signatus n) → signatus {
    redde n + 1
}

@ privata
functio scale_impl(signatus n) → signatus {
    redde leaf_bias(n) * 2
}

@ publica
functio apply_template<T>(T item, signatus n) → signatus {
    redde scale_impl(n)
}

@ publica
functio ordinary_add(signatus a, signatus b) → signatus {
    redde a + b
}
";
    let template_consumer = r#"importa ex "./provider" prov

@ publica
functio run_template() → signatus {
    redde prov.apply_template(42, 3)
}
"#;
    let ordinary_consumer = r#"importa ex "./provider" prov

@ publica
functio run_ordinary() → signatus {
    redde prov.ordinary_add(2, 5)
}
"#;
    let main_src = r#"importa ex "./template_consumer" tc
importa ex "./ordinary_consumer" oc

@ publica
functio main_val() → signatus {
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
    varia signatus retries = 3
    varia textus tag = "alpha"
}

@ publica
functio ordinary_count() → signatus {
    redde 7
}
"#;
    let default_consumer = r#"importa ex "./provider" prov

@ publica
functio make_defaulted() → signatus {
    varia prov.Settings s ← prov.Settings { tag = "custom" }
    redde s.retries
}
"#;
    let override_consumer = r#"importa ex "./provider" prov

@ publica
functio make_explicit() → signatus {
    varia prov.Settings s ← prov.Settings { retries = 99, tag = "custom" }
    redde s.retries
}
"#;
    let ordinary_consumer = r#"importa ex "./provider" prov

@ publica
functio run() → signatus {
    redde prov.ordinary_count()
}
"#;
    let main_src = r#"importa ex "./default_consumer" dc
importa ex "./override_consumer" oc
importa ex "./ordinary_consumer" rc

@ publica
functio main_val() → signatus {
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
        provider_v1.replace("varia signatus retries = 3", "varia signatus retries = 12");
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
functio sized_sum<magnitudo N>(lista<signatus, magnitudo N> xs) → signatus {
    redde xs.longitudo()
}
";
    let main_v1 = r#"importa ex "./provider" prov

@ publica
functio run() → signatus {
    varia signatus a ← prov.echo_val(5)
    varia textus b ← prov.echo_val("hi")
    varia lista<signatus, magnitudo 4> xs4 ← [1, 2, 3, 4]
    varia signatus c ← prov.sized_sum(xs4)
    redde a + c
}
"#;
    let main_v2 = r#"importa ex "./provider" prov

@ publica
functio run() → signatus {
    varia signatus a ← prov.echo_val(5)
    varia textus b ← prov.echo_val("hi")
    varia lista<signatus, magnitudo 8> xs8 ← [1, 2, 3, 4, 5, 6, 7, 8]
    varia signatus c ← prov.sized_sum(xs8)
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
        "expected distinct keys for echo_val<signed> and echo_val<text>, got {echo_keys:?}"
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
functio bump(signatus x, signatus step vel 1) → signatus {
    redde x + step
}
";
    let omit_caller = r#"importa ex "./provider" prov

@ publica
functio run() → signatus {
    redde prov.bump(10)
}
"#;
    let explicit_caller = r#"importa ex "./provider" prov

@ publica
functio run() → signatus {
    redde prov.bump(10, 5)
}
"#;
    let main_src = r#"importa ex "./omit_caller" oc
importa ex "./explicit_caller" ec

@ publica
functio main_val() → signatus {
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

    let provider_v2 = provider_v1.replace("signatus step vel 1", "signatus step vel 100");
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

#[test]
fn body_hash_distinguishes_semantic_payloads_and_fails_closed_on_non_canonical_types() {
    use radix_hir::{
        HirArgMarker, HirPolicyDispatchArm, HirPolicyPattern, HirShapedConversion,
        HirShapedConversionAssign,
    };
    use radix_module::hir::{
        HirExpression, HirExpressionKind, HirId, HirLiteral, HirMatchArm, HirPattern,
    };
    use radix_module::lexer::Span;
    use radix_types::shaped_compare::{
        ShapedCompare, ShapedCompareOp, ShapedCompareOperands, ShapedCompareType, ShapedFamily,
    };
    use radix_types::{IndexExpr, Primitive, Type};

    use super::hash_expr_body;
    use crate::ir_cache::declaration_summary::canonical_interface_identity_for_module;

    let tmp = tempfile::tempdir().expect("tempdir");
    write_pkg_files(
        tmp.path(),
        "payload_hash_pkg",
        &[("main.fab", "incipit {}\n")],
    );
    let analyzed = analyze_temp_package(tmp.path());
    let mut analysis = analyzed.entry_node().expect("entry").analysis.clone();

    let s_p = analysis.interner.intern("P");
    let s_q = analysis.interner.intern("Q");
    let s_a = analysis.interner.intern("a");
    let s_b = analysis.interner.intern("b");
    let s_spec1 = analysis.interner.intern(".2f");
    let s_spec2 = analysis.interner.intern(".4f");
    let s_hint1 = analysis.interner.intern("wrap");
    let s_hint2 = analysis.interner.intern("sat");

    let ty_int = analysis.types.intern(Type::Primitive(Primitive::Int));
    let ty_bool = analysis.types.intern(Type::Primitive(Primitive::Bool));
    let ty_err = analysis.types.intern(Type::Error);
    let idx_4 = analysis.types.intern_index(IndexExpr::Literal(4));
    let idx_8 = analysis.types.intern_index(IndexExpr::Literal(8));

    let pkg = test_package_id("payload_hash_pkg");
    let logical = module_id(&pkg, "main.fab");
    let identity = canonical_interface_identity_for_module(&logical);
    let defs = BTreeMap::new();

    let make_expr = |kind, ty| HirExpression {
        id: HirId(0),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    };
    let hash_one = |analysis: &radix_module::driver::AnalyzedModule, expr: &HirExpression| {
        hash_expr_body(expr, analysis, &defs, &identity)
            .expect("canonical hash")
            .0
    };

    // 1. PolicyTest: param, member, negated.
    let pt_base = make_expr(
        HirExpressionKind::PolicyTest {
            param: s_p,
            member: s_a,
            negated: false,
            member_span: Span::new(0, 1),
        },
        ty_bool,
    );
    let pt_neg = make_expr(
        HirExpressionKind::PolicyTest {
            param: s_p,
            member: s_a,
            negated: true,
            member_span: Span::new(0, 1),
        },
        ty_bool,
    );
    let pt_member = make_expr(
        HirExpressionKind::PolicyTest {
            param: s_p,
            member: s_b,
            negated: false,
            member_span: Span::new(0, 1),
        },
        ty_bool,
    );
    let pt_param = make_expr(
        HirExpressionKind::PolicyTest {
            param: s_q,
            member: s_a,
            negated: false,
            member_span: Span::new(0, 1),
        },
        ty_bool,
    );
    let pt_span = make_expr(
        HirExpressionKind::PolicyTest {
            param: s_p,
            member: s_a,
            negated: false,
            member_span: Span::new(10, 15),
        },
        ty_bool,
    );
    let h_pt = hash_one(&analysis, &pt_base);
    assert_eq!(
        h_pt,
        hash_one(&analysis, &pt_span),
        "spans must not affect hash"
    );
    assert_ne!(h_pt, hash_one(&analysis, &pt_neg), "PolicyTest.negated");
    assert_ne!(h_pt, hash_one(&analysis, &pt_member), "PolicyTest.member");
    assert_ne!(h_pt, hash_one(&analysis, &pt_param), "PolicyTest.param");

    // 2. PolicyDispatch: param, exhaustive, arm.pattern, arm.is_default, arm order.
    let body_1 = make_expr(HirExpressionKind::Literal(HirLiteral::Int(1)), ty_int);
    let body_2 = make_expr(HirExpressionKind::Literal(HirLiteral::Int(2)), ty_int);
    let pd_base = make_expr(
        HirExpressionKind::PolicyDispatch {
            param: s_p,
            param_span: Span::new(0, 1),
            arms: vec![
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Member(s_a),
                    is_default: false,
                    body: body_1.clone(),
                    span: Span::new(0, 1),
                },
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Wildcard,
                    is_default: true,
                    body: body_2.clone(),
                    span: Span::new(2, 3),
                },
            ],
            exhaustive: false,
        },
        ty_int,
    );
    let pd_exhaustive = make_expr(
        HirExpressionKind::PolicyDispatch {
            param: s_p,
            param_span: Span::new(0, 1),
            arms: vec![
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Member(s_a),
                    is_default: false,
                    body: body_1.clone(),
                    span: Span::new(0, 1),
                },
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Wildcard,
                    is_default: true,
                    body: body_2.clone(),
                    span: Span::new(2, 3),
                },
            ],
            exhaustive: true,
        },
        ty_int,
    );
    let pd_pat = make_expr(
        HirExpressionKind::PolicyDispatch {
            param: s_p,
            param_span: Span::new(0, 1),
            arms: vec![
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Member(s_b),
                    is_default: false,
                    body: body_1.clone(),
                    span: Span::new(0, 1),
                },
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Wildcard,
                    is_default: true,
                    body: body_2.clone(),
                    span: Span::new(2, 3),
                },
            ],
            exhaustive: false,
        },
        ty_int,
    );
    let pd_default = make_expr(
        HirExpressionKind::PolicyDispatch {
            param: s_p,
            param_span: Span::new(0, 1),
            arms: vec![
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Member(s_a),
                    is_default: false,
                    body: body_1.clone(),
                    span: Span::new(0, 1),
                },
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Wildcard,
                    is_default: false,
                    body: body_2.clone(),
                    span: Span::new(2, 3),
                },
            ],
            exhaustive: false,
        },
        ty_int,
    );
    let pd_param = make_expr(
        HirExpressionKind::PolicyDispatch {
            param: s_q,
            param_span: Span::new(0, 1),
            arms: vec![
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Member(s_a),
                    is_default: false,
                    body: body_1.clone(),
                    span: Span::new(0, 1),
                },
                HirPolicyDispatchArm {
                    pattern: HirPolicyPattern::Wildcard,
                    is_default: true,
                    body: body_2.clone(),
                    span: Span::new(2, 3),
                },
            ],
            exhaustive: false,
        },
        ty_int,
    );
    let h_pd = hash_one(&analysis, &pd_base);
    assert_ne!(
        h_pd,
        hash_one(&analysis, &pd_exhaustive),
        "PolicyDispatch.exhaustive"
    );
    assert_ne!(
        h_pd,
        hash_one(&analysis, &pd_pat),
        "PolicyDispatch.arm.pattern"
    );
    assert_ne!(
        h_pd,
        hash_one(&analysis, &pd_default),
        "PolicyDispatch.arm.is_default"
    );
    assert_ne!(h_pd, hash_one(&analysis, &pd_param), "PolicyDispatch.param");

    // 3. TypeCheck: positive, ty.
    let tc_base = make_expr(
        HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(body_1.clone()),
            ty: ty_int,
        },
        ty_bool,
    );
    let tc_neg = make_expr(
        HirExpressionKind::TypeCheck {
            positive: false,
            expr: Box::new(body_1.clone()),
            ty: ty_int,
        },
        ty_bool,
    );
    let tc_ty = make_expr(
        HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(body_1.clone()),
            ty: ty_bool,
        },
        ty_bool,
    );
    assert_ne!(
        hash_one(&analysis, &tc_base),
        hash_one(&analysis, &tc_neg),
        "TypeCheck.positive"
    );
    assert_ne!(
        hash_one(&analysis, &tc_base),
        hash_one(&analysis, &tc_ty),
        "TypeCheck.ty"
    );

    // 4. Format: spec.
    let fmt_1 = make_expr(
        HirExpressionKind::Format {
            value: Box::new(body_1.clone()),
            spec: s_spec1,
        },
        ty_int,
    );
    let fmt_2 = make_expr(
        HirExpressionKind::Format {
            value: Box::new(body_1.clone()),
            spec: s_spec2,
        },
        ty_int,
    );
    assert_ne!(
        hash_one(&analysis, &fmt_1),
        hash_one(&analysis, &fmt_2),
        "Format.spec"
    );

    // 5. Marked: marker.
    let mk_copy = make_expr(
        HirExpressionKind::Marked {
            marker: HirArgMarker::Copy,
            expr: Box::new(body_1.clone()),
        },
        ty_int,
    );
    let mk_own = make_expr(
        HirExpressionKind::Marked {
            marker: HirArgMarker::Own,
            expr: Box::new(body_1.clone()),
        },
        ty_int,
    );
    assert_ne!(
        hash_one(&analysis, &mk_copy),
        hash_one(&analysis, &mk_own),
        "Marked.marker"
    );

    // 6. ShapedCompare: op, family, element, shape, broadcast.
    let sc_base = make_expr(
        HirExpressionKind::ShapedCompare(ShapedCompare {
            op: ShapedCompareOp::Below,
            ty: ShapedCompareType {
                family: ShapedFamily::Vector,
                element: ty_int,
                shape: idx_4,
            },
            operands: ShapedCompareOperands::Shapes {
                left: Box::new(body_1.clone()),
                right: Box::new(body_2.clone()),
            },
        }),
        ty_bool,
    );
    let sc_op = make_expr(
        HirExpressionKind::ShapedCompare(ShapedCompare {
            op: ShapedCompareOp::AboveEq,
            ty: ShapedCompareType {
                family: ShapedFamily::Vector,
                element: ty_int,
                shape: idx_4,
            },
            operands: ShapedCompareOperands::Shapes {
                left: Box::new(body_1.clone()),
                right: Box::new(body_2.clone()),
            },
        }),
        ty_bool,
    );
    let sc_shape = make_expr(
        HirExpressionKind::ShapedCompare(ShapedCompare {
            op: ShapedCompareOp::Below,
            ty: ShapedCompareType {
                family: ShapedFamily::Vector,
                element: ty_int,
                shape: idx_8,
            },
            operands: ShapedCompareOperands::Shapes {
                left: Box::new(body_1.clone()),
                right: Box::new(body_2.clone()),
            },
        }),
        ty_bool,
    );
    let sc_bcast = make_expr(
        HirExpressionKind::ShapedCompare(ShapedCompare {
            op: ShapedCompareOp::Below,
            ty: ShapedCompareType {
                family: ShapedFamily::Vector,
                element: ty_int,
                shape: idx_4,
            },
            operands: ShapedCompareOperands::ShapeScalar {
                left: Box::new(body_1.clone()),
                right: Box::new(body_2.clone()),
            },
        }),
        ty_bool,
    );
    let h_sc = hash_one(&analysis, &sc_base);
    assert_ne!(h_sc, hash_one(&analysis, &sc_op), "ShapedCompare.op");
    assert_ne!(h_sc, hash_one(&analysis, &sc_shape), "ShapedCompare.shape");
    assert_ne!(
        h_sc,
        hash_one(&analysis, &sc_bcast),
        "ShapedCompare.broadcast"
    );

    // 7. ShapedConversion: target_element, params.
    let sconv_base = make_expr(
        HirExpressionKind::ShapedConversion(HirShapedConversion {
            operator_span: Span::new(0, 1),
            source: Box::new(body_1.clone()),
            target_element: ty_int,
            params: vec![s_hint1],
            recovery: None,
            span: Span::new(0, 1),
        }),
        ty_int,
    );
    let sconv_ty = make_expr(
        HirExpressionKind::ShapedConversion(HirShapedConversion {
            operator_span: Span::new(0, 1),
            source: Box::new(body_1.clone()),
            target_element: ty_bool,
            params: vec![s_hint1],
            recovery: None,
            span: Span::new(0, 1),
        }),
        ty_int,
    );
    let sconv_param = make_expr(
        HirExpressionKind::ShapedConversion(HirShapedConversion {
            operator_span: Span::new(0, 1),
            source: Box::new(body_1.clone()),
            target_element: ty_int,
            params: vec![s_hint2],
            recovery: None,
            span: Span::new(0, 1),
        }),
        ty_int,
    );
    assert_ne!(
        hash_one(&analysis, &sconv_base),
        hash_one(&analysis, &sconv_ty),
        "ShapedConversion.target_element"
    );
    assert_ne!(
        hash_one(&analysis, &sconv_base),
        hash_one(&analysis, &sconv_param),
        "ShapedConversion.params"
    );

    // 8. ShapedConversionAssign: params.
    let sca_1 = make_expr(
        HirExpressionKind::ShapedConversionAssign(HirShapedConversionAssign {
            operator_span: Span::new(0, 1),
            target: Box::new(body_1.clone()),
            source: Box::new(body_2.clone()),
            params: vec![s_hint1],
            recovery: None,
            span: Span::new(0, 1),
        }),
        ty_int,
    );
    let sca_2 = make_expr(
        HirExpressionKind::ShapedConversionAssign(HirShapedConversionAssign {
            operator_span: Span::new(0, 1),
            target: Box::new(body_1.clone()),
            source: Box::new(body_2.clone()),
            params: vec![s_hint2],
            recovery: None,
            span: Span::new(0, 1),
        }),
        ty_int,
    );
    assert_ne!(
        hash_one(&analysis, &sca_1),
        hash_one(&analysis, &sca_2),
        "ShapedConversionAssign.params"
    );

    // 9. Match: exhaustive & patterns.
    let m_1 = make_expr(
        HirExpressionKind::Match {
            scrutinees: vec![body_1.clone()],
            arms: vec![HirMatchArm {
                patterns: vec![HirPattern::Literal(HirLiteral::Int(1))],
                body: body_1.clone(),
                span: Span::new(0, 1),
            }],
            exhaustive: false,
        },
        ty_int,
    );
    let m_ex = make_expr(
        HirExpressionKind::Match {
            scrutinees: vec![body_1.clone()],
            arms: vec![HirMatchArm {
                patterns: vec![HirPattern::Literal(HirLiteral::Int(1))],
                body: body_1.clone(),
                span: Span::new(0, 1),
            }],
            exhaustive: true,
        },
        ty_int,
    );
    let m_pat = make_expr(
        HirExpressionKind::Match {
            scrutinees: vec![body_1.clone()],
            arms: vec![HirMatchArm {
                patterns: vec![HirPattern::Literal(HirLiteral::Int(2))],
                body: body_1.clone(),
                span: Span::new(0, 1),
            }],
            exhaustive: false,
        },
        ty_int,
    );
    assert_ne!(
        hash_one(&analysis, &m_1),
        hash_one(&analysis, &m_ex),
        "Match.exhaustive"
    );
    assert_ne!(
        hash_one(&analysis, &m_1),
        hash_one(&analysis, &m_pat),
        "Match.patterns"
    );

    // 10. Non-canonicalizable type fails closed instead of falling back to Debug.
    let bad_ty_expr = make_expr(HirExpressionKind::Literal(HirLiteral::Int(1)), ty_err);
    assert!(
        hash_expr_body(&bad_ty_expr, &analysis, &defs, &identity).is_err(),
        "Type::Error must fail closed"
    );
    let err_tc = make_expr(
        HirExpressionKind::TypeCheck {
            positive: true,
            expr: Box::new(body_1),
            ty: ty_err,
        },
        ty_bool,
    );
    assert!(
        hash_expr_body(&err_tc, &analysis, &defs, &identity).is_err(),
        "TypeCheck with non-canonicalizable target type must fail closed"
    );
}

#[test]
fn package_template_deps_canonical_json_round_trip_and_schema_guard() {
    let pkg = test_package_id("json_round_trip");
    let consumer = module_id(&pkg, "src/main.fab");
    let provider = module_id(&pkg, "src/provider.fab");
    let key = TemplateInstantiationKey::build(
        provider,
        "apply_template".to_owned(),
        None,
        TemplateDepKind::GenericFunction,
        vec![ConcreteArgWitness::Type("int".to_owned())],
        Some(policy_digest("policy-v1")),
    )
    .expect("key");
    let rec = TemplateDepRecord::build(key, policy_digest("own-v1"), BTreeMap::new()).expect("rec");
    let mod_deps =
        ModuleTemplateDeps::build(consumer.clone(), BTreeSet::new(), vec![rec], Vec::new())
            .expect("mod_deps");
    let mut modules = BTreeMap::new();
    modules.insert(consumer, mod_deps);
    let snapshot =
        PackageTemplateDeps::build(Some(policy_digest("policy-v1")), modules, BTreeMap::new())
            .expect("snapshot");

    let json = snapshot.to_canonical_json().expect("serialize");
    let decoded = PackageTemplateDeps::from_canonical_json(&json).expect("deserialize");
    assert_eq!(decoded, snapshot);
    assert!(!decoded.has_conservative_miss());

    // Unsupported schema version fails closed with typed error.
    let mut raw: serde_json::Value = serde_json::from_str(&json).expect("parse value");
    raw["schema_version"] = serde_json::json!(TEMPLATE_DEPS_SCHEMA_VERSION + 99);
    let bad_ver = raw.to_string();
    assert!(matches!(
        PackageTemplateDeps::from_canonical_json(&bad_ver),
        Err(super::TemplateDepsError::UnsupportedSchemaVersion { found, expected })
            if found == TEMPLATE_DEPS_SCHEMA_VERSION + 99
                && expected == TEMPLATE_DEPS_SCHEMA_VERSION
    ));

    // Tampered package digest fails closed.
    let mut tampered: serde_json::Value = serde_json::from_str(&json).expect("parse value");
    tampered["package_digest"] = serde_json::json!(policy_digest("wrong").as_str());
    assert!(PackageTemplateDeps::from_canonical_json(&tampered.to_string()).is_err());
}

#[test]
fn project_template_deps_tracks_comment_helper_and_missing_body_fail_closed() {
    use super::project_template_deps_for_incremental;

    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().join("pkg");
    let pkg = test_package_id("proj_inval");
    let policy = policy_digest("policy-v1");

    let provider_v1 = r"@ privata
functio leaf_bias(signatus n) → signatus {
    redde n + 1
}

@ publica
functio apply_template<T>(T item, signatus n) → signatus {
    redde leaf_bias(n) * 2
}

@ publica
functio ordinary_add(signatus a, signatus b) → signatus {
    redde a + b
}
";
    let template_consumer = r#"importa ex "./provider" prov

@ publica
functio run_template() → signatus {
    redde prov.apply_template(42, 3)
}
"#;
    let ordinary_consumer = r#"importa ex "./provider" prov

@ publica
functio run_ordinary() → signatus {
    redde prov.ordinary_add(2, 5)
}
"#;
    let main_src = r#"importa ex "./template_consumer" tc
importa ex "./ordinary_consumer" oc

@ publica
functio main_val() → signatus {
    redde tc.run_template() + oc.run_ordinary()
}
"#;

    write_pkg_files(
        &root,
        "proj_inval",
        &[
            ("provider.fab", provider_v1),
            ("template_consumer.fab", template_consumer),
            ("ordinary_consumer.fab", ordinary_consumer),
            ("main.fab", main_src),
        ],
    );

    let prog_v1 = analyze_temp_package(&root);
    let baseline =
        capture_template_deps_from_analyzed_program(pkg.clone(), &prog_v1, Some(policy.clone()))
            .expect("capture baseline");
    let tc_id = module_id(&pkg, "src/template_consumer.fab");
    let oc_id = module_id(&pkg, "src/ordinary_consumer.fab");

    let project_provider = |prog: &crate::analyze::AnalyzedProgram| {
        let mut fresh = BTreeMap::new();
        for (mod_id, node) in &prog.nodes {
            if node.path.ends_with("provider.fab") {
                fresh.insert(
                    mod_id.clone(),
                    (
                        node.path.as_path(),
                        &node.analysis,
                        prog.imports.local_edges(mod_id),
                        node.expanded_library_imports.as_slice(),
                    ),
                );
            }
        }
        project_template_deps_for_incremental(&pkg, &baseline, &root, &fresh, Some(&policy))
            .expect("project")
    };

    // 1. Comment-only edit in private helper -> both consumers remain Reusable.
    fs::write(
        root.join("src/provider.fab"),
        provider_v1.replace("redde n + 1", "# note\n    redde n + 1"),
    )
    .expect("write comment edit");
    let prog_comment = analyze_temp_package(&root);
    let proj_comment = project_provider(&prog_comment);
    let comment_verdicts = evaluate_package_template_reuse(Some(&baseline), &proj_comment);
    assert_eq!(comment_verdicts[&tc_id], TemplateReuseVerdict::Reusable);
    assert_eq!(comment_verdicts[&oc_id], TemplateReuseVerdict::Reusable);

    // 2. Helper body edit -> template_consumer Invalidated, ordinary_consumer Reusable.
    fs::write(
        root.join("src/provider.fab"),
        provider_v1.replace("redde n + 1", "redde n + 99"),
    )
    .expect("write helper edit");
    let prog_helper = analyze_temp_package(&root);
    let proj_helper = project_provider(&prog_helper);
    let helper_verdicts = evaluate_package_template_reuse(Some(&baseline), &proj_helper);
    assert!(helper_verdicts[&tc_id].is_invalidated());
    assert_eq!(helper_verdicts[&oc_id], TemplateReuseVerdict::Reusable);

    // 3. Removing the template from provider -> ConservativeMiss (fail-closed cold path).
    let provider_no_tmpl = "@ publica\nfunctio ordinary_add(signatus a, signatus b) → signatus {\n    redde a + b\n}\n";
    let mut fresh_only_prov = BTreeMap::new();
    let prov_path = root.join("src/provider.fab");
    fs::write(&prov_path, provider_no_tmpl).expect("write provider without template");
    // Analyze provider alone via a minimal package with just provider as entry.
    let single_dir = tempfile::tempdir().expect("single tempdir");
    let single_root = single_dir.path().join("pkg");
    write_pkg_files(
        &single_root,
        "proj_inval",
        &[("main.fab", provider_no_tmpl)],
    );
    let single_prog = analyze_temp_package(&single_root);
    let (only_id, only_node) = single_prog.nodes.iter().next().expect("single node");
    fresh_only_prov.insert(
        only_id.clone(),
        (
            prov_path.as_path(),
            &only_node.analysis,
            single_prog.imports.local_edges(only_id),
            only_node.expanded_library_imports.as_slice(),
        ),
    );
    let proj_missing = project_template_deps_for_incremental(
        &pkg,
        &baseline,
        &root,
        &fresh_only_prov,
        Some(&policy),
    )
    .expect("project missing");
    let missing_verdicts = evaluate_package_template_reuse(Some(&baseline), &proj_missing);
    assert!(missing_verdicts[&tc_id].is_conservative_miss());
}
