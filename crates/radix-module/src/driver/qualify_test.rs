//! The FHIR artifact is the neutral form: analyzed and typechecked, but not
//! folded, not evaluated and not bound to a build target. A consumer
//! qualifies the loaded unit for its target ([`qualify_for_target`]) and gets
//! what direct compilation for that target produces.
#![cfg(feature = "hir-fhir")]

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source, qualify_for_target};
use crate::hir::artifact::load_hir_sexp;
use crate::hir::serialize::from_analyzed;
use crate::hir::visit::HirVisitor;
use crate::hir::{HirExpression, HirExpressionKind, HirLiteral, HirLocal};
use crate::semantic::passes::comptime::evaluation_order;

/// A module constant from a `praefixum` body, a float expression of literals,
/// and a literal float expression behind a constant.
const SOURCE: &str = "fixum signatus CINQUE = praefixum {\n    redde 2 + 3\n}\n\
incipit {\n    sit fractus y ← 0.1 + 0.2\n    nota y\n    nota CINQUE\n}\n";

const PYTHON_IMPORT: &str = "importa python \"math\" m\n\nincipit {\n    scribe m.pi\n}\n";

fn config(target: Target) -> Config {
    Config::default()
        .with_latin_locale()
        .with_dev_locale_root()
        .with_target(target)
}

fn analyze(target: Target, source: &str) -> Result<AnalyzedModule, Vec<crate::diagnostics::Diagnostic>> {
    analyze_source(&Session::new(config(target)), "qualify.fab", source, AnalyzeRequest::default())
}

/// The artifact round trip a consumer sees: serialize, then load.
fn loaded(unit: &AnalyzedModule) -> AnalyzedModule {
    let artifact = from_analyzed(unit, "hash", "qualify.fab");
    let bytes = radix_hir_fhir::encode_sexp(&artifact).expect("serialize artifact");
    load_hir_sexp(&bytes).expect("load artifact")
}

fn pending_sites(unit: &AnalyzedModule) -> usize {
    evaluation_order(&unit.hir, &unit.types).map_or(0, |sites| sites.len())
}

fn local_init(unit: &AnalyzedModule, name: &str) -> HirExpression {
    struct Find<'a> {
        unit: &'a AnalyzedModule,
        name: &'a str,
        found: Option<HirExpression>,
    }
    impl HirVisitor for Find<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            if self.unit.interner.resolve(local.name) == self.name {
                self.found = local.init.clone();
            }
            radix_hir::visit::walk_local(self, local);
        }
    }
    let mut find = Find { unit, name, found: None };
    find.visit_program(&unit.hir);
    find.found
        .unwrap_or_else(|| panic!("local {name} not found"))
}

fn is_float_literal(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Literal(HirLiteral::Float(_) | HirLiteral::FloatText { .. })
    )
}

#[test]
fn a_loaded_artifact_is_unevaluated_and_unfolded_until_it_is_qualified() {
    let neutral = analyze(Target::HirFhir, SOURCE).expect("analysis for the artifact");
    assert_eq!(pending_sites(&neutral), 1, "the writer must not evaluate praefixum");
    assert!(
        !is_float_literal(&local_init(&neutral, "y")),
        "the writer must not fold the float expression"
    );

    let mut loaded = loaded(&neutral);
    assert_eq!(pending_sites(&loaded), 1, "the load must not evaluate praefixum");
    assert!(!is_float_literal(&local_init(&loaded, "y")));

    qualify_for_target(&mut loaded, &config(Target::HirRust), "qualify.fab", "").expect("qualify for rust");
    assert_eq!(pending_sites(&loaded), 0, "qualification evaluates praefixum");
    assert!(is_float_literal(&local_init(&loaded, "y")), "qualification folds floats");

    // Qualifying again changes nothing.
    qualify_for_target(&mut loaded, &config(Target::HirRust), "qualify.fab", "").expect("requalify");
    assert_eq!(pending_sites(&loaded), 0);
}

#[test]
fn a_qualified_loaded_unit_matches_direct_compilation() {
    let direct = analyze(Target::HirRust, SOURCE).expect("direct analysis");
    let mut via = loaded(&analyze(Target::HirFhir, SOURCE).expect("analysis for the artifact"));
    qualify_for_target(&mut via, &config(Target::HirRust), "qualify.fab", "").expect("qualify for rust");
    assert_eq!(
        format!("{:?}", local_init(&via, "y").kind),
        format!("{:?}", local_init(&direct, "y").kind)
    );
    assert_eq!(pending_sites(&via), pending_sites(&direct));
}

#[test]
fn faber_re_emission_keeps_the_authored_forms_after_load() {
    let mut via = loaded(&analyze(Target::HirFhir, SOURCE).expect("analysis for the artifact"));
    qualify_for_target(&mut via, &config(Target::HirFaber), "qualify.fab", "").expect("qualify for faber");
    assert_eq!(pending_sites(&via), 1);
    assert!(!is_float_literal(&local_init(&via, "y")));
}

#[test]
fn a_target_native_import_binds_the_build_not_the_artifact() {
    // The artifact is written for no build target: the import is not refused.
    let neutral = analyze(Target::HirFhir, PYTHON_IMPORT).expect("analysis for the artifact");

    // Python accepts its own import.
    let mut python = loaded(&neutral);
    qualify_for_target(&mut python, &config(Target::HirPython), "qualify.fab", "").expect("python accepts");

    // Faber re-emission keeps the authored import: no build binds it and the
    // retained target word survives qualification.
    let mut faber = loaded(&neutral);
    qualify_for_target(&mut faber, &config(Target::HirFaber), "qualify.fab", "")
        .expect("faber keeps the authored import");
    let word = faber
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Import(import) => import.target,
            _ => None,
        })
        .next()
        .expect("the import keeps its target");
    assert_eq!(faber.interner.resolve(word), "python");

    // Any compiling build refuses it by name at load.
    for build in [Target::HirRust, Target::HirTypeScript, Target::MirStepper] {
        let mut unit = loaded(&neutral);
        let refused = qualify_for_target(&mut unit, &config(build), "qualify.fab", "")
            .err()
            .expect("a target-native import binds the program to its target");
        let found: Vec<_> = refused
            .iter()
            .filter(|d| d.diagnostic_id == Some(DiagnosticId::ImportTargetBound))
            .collect();
        assert_eq!(found.len(), 1, "{build}: {refused:?}");
    }
}

#[test]
fn direct_analysis_for_another_target_still_refuses_the_import() {
    for build in [Target::HirRust] {
        let diagnostics = analyze(build, PYTHON_IMPORT)
            .err()
            .expect("refused at analysis");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportTargetBound)),
            "{build}: {diagnostics:?}"
        );
    }
}

#[test]
fn direct_analysis_for_faber_re_emission_keeps_the_import() {
    analyze(Target::HirFaber, PYTHON_IMPORT).expect("faber re-emission keeps a target-native import");
}

#[test]
fn imported_compiled_device_mode_is_checked_before_any_target_output() {
    use radix_hir_fhir::{
        DeviceBodyChannelWire, DeviceContractWire, DeviceRoleWire, DeviceVisibilityWire, FileInterfaceSnapshot,
    };
    use radix_types::DeviceMode;

    for producer in [DeviceMode::Explicit, DeviceMode::Eligible] {
        let mut unit = analyze(Target::HirFhir, SOURCE).expect("neutral source");
        let namespace = unit.interner.intern("math");
        let member = unit.interner.intern("twice");
        let mut snapshot = crate::hir::resolver_snapshot::resolver_to_snapshot(&unit.resolver);
        snapshot.file_interfaces.push((
            namespace,
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                identity: None,
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                exports: Vec::new(),
                unavailable: Vec::new(),
                const_values: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: vec![(
                    member,
                    DeviceContractWire {
                        role: DeviceRoleWire::Kernel,
                        visibility: DeviceVisibilityWire::Private,
                        // This isolates the policy gate: it must run before any
                        // compiled-body decoding or target-specific emit work.
                        body: DeviceBodyChannelWire::Canonical { template: vec![], device_mode: producer },
                    },
                )],
            },
        ));
        unit.resolver = crate::hir::resolver_snapshot::resolver_from_snapshot(snapshot);
        for consumer in [DeviceMode::Explicit, DeviceMode::Eligible] {
            let config = config(Target::HirFhir).with_device_mode(consumer);
            let result = qualify_for_target(&mut unit.clone(), &config, "qualify.fab", SOURCE);
            if producer == consumer {
                assert!(result.is_ok(), "matching profile: {result:?}");
            } else {
                let errors = result.expect_err("neutral output cannot launder a compiled mode");
                assert_eq!(errors.len(), 1);
                let error = &errors[0];
                assert_eq!(error.diagnostic_id, Some(DiagnosticId::KernelFragmentEffectLowering));
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == "reason" && arg.value == "incompatible_body_mode")
                );
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == "expected_mode" && arg.value == consumer.as_str())
                );
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == "found_mode" && arg.value == producer.as_str())
                );
            }
        }
    }
}

#[test]
fn float_generic_template_is_untouched_on_faber_and_widened_on_executable_targets() {
    let source = "functio chain<fractus F>(F x, F y, F z) → F {\n    redde (x + y) * z\n}\n\n\
        incipit {\n    sit f32 a ← 1.5\n    sit f32 b ← 2.5\n    sit f32 c ← 0.5\n    nota chain(a, b, c)\n}\n";

    let mut faber_unit = analyze(Target::HirFhir, source).expect("analyze neutral");
    qualify_for_target(&mut faber_unit, &config(Target::HirFaber), "qualify.fab", source).expect("qualify for faber");
    let faber_names: Vec<String> = faber_unit
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(func) => Some(faber_unit.interner.resolve(func.name).to_owned()),
            _ => None,
        })
        .collect();
    assert_eq!(faber_names, vec!["chain".to_owned()]);

    let mut rust_unit = analyze(Target::HirFhir, source).expect("analyze neutral");
    qualify_for_target(&mut rust_unit, &config(Target::HirRust), "qualify.fab", source).expect("qualify for rust");
    let rust_fn = rust_unit
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(func) => Some(func),
            _ => None,
        })
        .expect("specialized f32 clone");
    assert_eq!(rust_unit.interner.resolve(rust_fn.name), "chain__f32");
    assert!(rust_fn.type_params.is_empty());

    // Two chained f32 operations ((x + y) * z) widen to f64 arithmetic with one ↦ f32 store.
    struct WidenedF64Ops<'a> {
        types: &'a crate::semantic::TypeTable,
        f64_binary_ops: usize,
        f32_stores: usize,
    }
    impl HirVisitor for WidenedF64Ops<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Binary(_, _, _) => {
                    if expr
                        .ty
                        .and_then(|ty| radix_types::effective_width(self.types, ty))
                        == Some(radix_types::NumericWidth::F64)
                    {
                        self.f64_binary_ops += 1;
                    }
                }
                HirExpressionKind::Conversion { .. } => {
                    if expr
                        .ty
                        .and_then(|ty| radix_types::effective_width(self.types, ty))
                        == Some(radix_types::NumericWidth::F32)
                    {
                        self.f32_stores += 1;
                    }
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut visitor = WidenedF64Ops { types: &rust_unit.types, f64_binary_ops: 0, f32_stores: 0 };
    visitor.visit_function(rust_fn);
    assert_eq!(visitor.f64_binary_ops, 2, "both + and * compute in f64");
    assert_eq!(visitor.f32_stores, 1, "single rounding store to f32");
}

#[test]
fn a_host_only_helper_widens_while_a_device_demanded_one_keeps_per_operation_rounding() {
    #[derive(Default)]
    struct Counts {
        f64_binary: usize,
        f32_binary: usize,
        f32_stores: usize,
    }
    struct Count<'a> {
        types: &'a crate::semantic::TypeTable,
        counts: Counts,
    }
    impl HirVisitor for Count<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Binary(..) => {
                    match expr
                        .ty
                        .and_then(|ty| radix_types::effective_width(self.types, ty))
                    {
                        Some(radix_types::NumericWidth::F64) => self.counts.f64_binary += 1,
                        Some(radix_types::NumericWidth::F32) => self.counts.f32_binary += 1,
                        _ => {}
                    }
                }
                HirExpressionKind::Conversion { .. } => {
                    if expr
                        .ty
                        .and_then(|ty| radix_types::effective_width(self.types, ty))
                        == Some(radix_types::NumericWidth::F32)
                    {
                        self.counts.f32_stores += 1;
                    }
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let helper = "functio catena(f32 a, f32 b) → f32 {\n    redde a + b - a\n}\n";
    for (label, source) in [
        (
            "plain host call",
            format!(
                "{helper}\nincipit {{\n    sit f32 a ← 16777216.0 + 0.0\n    sit f32 unus ← 1.0 + 0.0\n    \
                 nota catena(a, unus)\n}}\n"
            ),
        ),
        (
            "eligible region",
            format!(
                "{helper}\nincipit {{\n    sit f32 a ← 16777216.0 + 0.0\n    sit f32 unus ← 1.0 + 0.0\n    \
                 fac idonea {{\n        nota catena(a, unus)\n    }}\n}}\n"
            ),
        ),
        ("entry-less unit", helper.to_owned()),
    ] {
        let mut unit = analyze(Target::HirFhir, &source).expect("analyze neutral");
        qualify_for_target(&mut unit, &config(Target::HirRust), "qualify.fab", &source).expect("qualify for rust");
        let (def_id, function) = unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                crate::hir::HirItemKind::Function(function) if unit.interner.resolve(function.name) == "catena" => {
                    Some((item.def_id, function.as_ref()))
                }
                _ => None,
            })
            .expect("helper survives qualification");
        assert!(
            unit.kernel_eligibility.eligible_helpers().contains(&def_id),
            "{label}: the helper must be proven eligible, or widening would skip it for the wrong reason"
        );
        let mut count = Count { types: &unit.types, counts: Counts::default() };
        count.visit_function(function);
        match label {
            // `a + b - a` computes in f64 at both operations and rounds once into the return slot.
            "plain host call" => {
                assert_eq!(count.counts.f64_binary, 2, "{label}: both + and - compute in f64");
                assert_eq!(count.counts.f32_stores, 1, "{label}: single rounding store to f32");
            }
            // A device body executes its own body, so the same helper keeps its declared width.
            "eligible region" => {
                assert_eq!(
                    count.counts.f64_binary, 0,
                    "{label}: a demanded helper keeps per-operation rounding"
                );
                assert_eq!(
                    count.counts.f32_stores, 0,
                    "{label}: no conversion is inserted into a device body"
                );
                assert_eq!(count.counts.f32_binary, 2, "{label}: the authored f32 operations stay");
            }
            // With no entry there is no host-scope root to tell a plain call from a consumer's
            // device call, so a proved helper keeps per-operation rounding.
            _ => {
                assert_eq!(
                    count.counts.f64_binary, 0,
                    "{label}: an entry-less unit keeps proved helpers at width"
                );
                assert_eq!(count.counts.f32_binary, 2, "{label}: the authored f32 operations stay");
            }
        }
    }
}

fn widths(
    hir: &crate::hir::HirModule,
    types: &crate::semantic::TypeTable,
    interner: &crate::lexer::Interner,
    name: &str,
) -> Vec<radix_types::NumericWidth> {
    struct Widths<'a> {
        types: &'a crate::semantic::TypeTable,
        widths: Vec<radix_types::NumericWidth>,
    }
    impl HirVisitor for Widths<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Binary(..)) {
                if let Some(w) = expr
                    .ty
                    .and_then(|ty| radix_types::effective_width(self.types, ty))
                {
                    self.widths.push(w);
                }
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let f = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(f) if interner.resolve(f.name) == name => Some(f),
            _ => None,
        })
        .unwrap_or_else(|| {
            panic!(
                "missing {name}; items: {:?}",
                hir.items
                    .iter()
                    .filter_map(|item| match &item.kind {
                        crate::hir::HirItemKind::Function(f) => Some(interner.resolve(f.name)),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            )
        });
    let mut visit = Widths { types, widths: Vec::new() };
    visit.visit_function(f);
    visit.widths
}

#[test]
fn carried_provider_qualification_matches_source_constants_and_device_rounding() {
    use crate::driver::{CarriedProviderUnit, ProviderUnit};
    use radix_types::DeviceMode;
    use std::sync::{Arc, Mutex};

    let source = "fixum signatus CINQUE = praefixum { redde 2 + 3 }\n\
@ radix lane \"air\"\nfunctio via(f32 a, f32 b) → f32 { redde a + b - a }\n\
functio catena(f32 a, f32 b) → f32 { redde a + b - a }\n";
    for has_entry in [false, true] {
        let source = format!("{source}{}", if has_entry { "incipit {}\n" } else { "" });
        for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
            let cfg = config(Target::MirClif).with_device_mode(mode);
            let direct = analyze_source(&Session::new(cfg.clone()), "provider.fab", &source, AnalyzeRequest::default())
                .expect("source provider");
            for evaluated in [false, true] {
                let mut neutral = analyze(Target::HirFhir, &source).expect("neutral provider");
                if evaluated {
                    super::evaluate_praefixum_for_importers(&mut neutral, &cfg, "provider.fab", &source)
                        .expect("evaluate for importer");
                }
                let local_constant_facts = neutral.local_constant_facts.clone();
                let provider = ProviderUnit {
                    hir: neutral.hir,
                    types: neutral.types,
                    interner: neutral.interner,
                    resolver: neutral.resolver,
                    tensor_edge_policies: neutral.tensor_edge_policies,
                    radix_lanes: neutral.radix_lanes,
                    kernel_eligibility: neutral.kernel_eligibility,
                    shape_obligations: neutral.shape_obligations,
                    diagnostics: neutral.diagnostics,
                    nested: neutral.provider_units,
                    local_constant_facts,
                };
                let mut root = analyze(Target::HirFhir, "incipit {}\n").unwrap();
                root.provider_units
                    .insert("provider", CarriedProviderUnit::Unit(Arc::new(Mutex::new(provider))));
                let root = loaded(&root);
                let handle = root.provider_units.get("provider").unwrap().clone();
                let mut provider = handle.lock_unit_mut().unwrap();
                let neutral_hir = provider.hir.clone();
                super::qualify_provider_unit_for_target(&mut provider, &config(Target::HirFhir), "provider", false)
                    .expect("preserve neutral provider");
                assert_eq!(provider.hir, neutral_hir);
                assert_eq!(
                    evaluation_order(&provider.hir, &provider.types)
                        .unwrap()
                        .len(),
                    usize::from(!evaluated)
                );
                super::qualify_provider_unit_for_target(&mut provider, &cfg, "provider", false)
                    .expect("qualify carried");
                assert_eq!(
                    evaluation_order(&provider.hir, &provider.types)
                        .unwrap()
                        .len(),
                    0
                );
                let first_hir = provider.hir.clone();
                super::qualify_provider_unit_for_target(&mut provider, &cfg, "provider", false)
                    .expect("requalify carried");
                assert_eq!(
                    provider.hir, first_hir,
                    "already installed initializers must not be evaluated again"
                );
                let constant = |hir: &crate::hir::HirModule| {
                    hir.items
                        .iter()
                        .find_map(|item| match &item.kind {
                            crate::hir::HirItemKind::Constant(c) => Some(format!("{:?}", c.value.kind)),
                            _ => None,
                        })
                        .unwrap()
                };
                assert_eq!(constant(&provider.hir), constant(&direct.hir));
                for name in ["via", "catena"] {
                    let expected = widths(&direct.hir, &direct.types, &direct.interner, name);
                    assert_eq!(
                        widths(&provider.hir, &provider.types, &provider.interner, name),
                        expected,
                        "{name}, {mode:?}"
                    );
                    let width = if name == "via" || !has_entry {
                        radix_types::NumericWidth::F32
                    } else {
                        radix_types::NumericWidth::F64
                    };
                    assert_eq!(expected, vec![width; 2]);
                }
            }
        }
    }
}

#[test]
fn carried_provider_source_less_constant_matches_prepared_source() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("main.fab");
    let provider_path = dir.path().join("provider.fab");
    let source = "import from \"./provider\" provider\nmain { print provider.value() }\n";
    std::fs::write(&root, source).unwrap();
    let provider_source = "const signed K = comptime { return 2 + 3 }\n@ public\nfn value() → signed { return K }\n@ radix lane \"air\"\nfn via(f32 a, f32 b) → f32 { return a + b - a }\n";
    std::fs::write(&provider_path, provider_source).unwrap();
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let rust = Session::new(Config::default().with_target(Target::HirRust));
    let original = crate::program::analyze_prepared_program_path(&neutral, &root, source).unwrap();
    let direct = crate::program::compile_prepared_program_path(&rust, &root, source);
    let Some(crate::Output::Rust(direct)) = direct.output else {
        panic!("{:?}", direct.diagnostics)
    };
    let payload = radix_hir_fhir::encode_sexp(&from_analyzed(&original, "", "main.fab")).unwrap();
    std::fs::remove_file(provider_path).unwrap();
    let document = format!("+++ sexp hir\n{payload}");
    let loaded = crate::program::compile_prepared_program_path(&rust, &root, &document);
    let Some(crate::Output::Rust(loaded)) = loaded.output else {
        panic!("{:?}", loaded.diagnostics)
    };
    assert_eq!(loaded.code, direct.code);
}

#[test]
fn carried_provider_device_demand_reaches_helpers_but_not_host_calls() {
    use crate::driver::{CarriedProviderUnit, ProviderUnit};
    use std::sync::{Arc, Mutex};
    let source = "functio catena(f32 a, f32 b) → f32 { redde a + b - a }\n\
functio host(f32 a, f32 b) → f32 { redde a + b - a }\n\
functio via(f32 a, f32 b) → f32 { redde catena(a, b) }\n\
incipit { sit f32 a ← 1.0\n nota host(a, a)\n fac idonea { nota via(a, a) } }\n";
    let cfg = config(Target::MirClif).with_device_mode(radix_types::DeviceMode::Eligible);
    let direct = analyze_source(&Session::new(cfg.clone()), "provider.fab", source, AnalyzeRequest::default()).unwrap();
    let neutral = analyze(Target::HirFhir, source).unwrap();
    let local_constant_facts = neutral.local_constant_facts.clone();
    let provider = ProviderUnit {
        hir: neutral.hir,
        types: neutral.types,
        interner: neutral.interner,
        resolver: neutral.resolver,
        tensor_edge_policies: neutral.tensor_edge_policies,
        radix_lanes: neutral.radix_lanes,
        kernel_eligibility: neutral.kernel_eligibility,
        shape_obligations: neutral.shape_obligations,
        diagnostics: neutral.diagnostics,
        nested: neutral.provider_units,
        local_constant_facts,
    };
    let mut root = analyze(Target::HirFhir, "incipit {}\n").unwrap();
    root.provider_units
        .insert("provider", CarriedProviderUnit::Unit(Arc::new(Mutex::new(provider))));
    let root = loaded(&root);
    let handle = root.provider_units.get("provider").unwrap().clone();
    let mut provider = handle.lock_unit_mut().unwrap();
    super::qualify_provider_unit_for_target(&mut provider, &cfg, "provider", false).unwrap();
    for (name, width) in [
        ("catena", radix_types::NumericWidth::F32),
        ("host", radix_types::NumericWidth::F64),
    ] {
        let expected = widths(&direct.hir, &direct.types, &direct.interner, name);
        assert_eq!(expected, vec![width; 2]);
        assert_eq!(widths(&provider.hir, &provider.types, &provider.interner, name), expected);
    }
}

#[test]
fn width_constant_carried_provider_checks_deferred_locals_before_emission() {
    use crate::driver::{CarriedProviderUnit, ProviderUnit};
    use radix_diagnostics::DiagnosticId;
    use radix_hir::visit::HirVisitor;
    use std::sync::{Arc, Mutex};

    /// Carry the provider through the artifact wire a consumer loads, so its
    /// admission facts must survive the round trip rather than stay in memory.
    fn carried(neutral: AnalyzedModule) -> CarriedProviderUnit {
        let facts = neutral.local_constant_facts.clone();
        let mut root = analyze(Target::HirFhir, "incipit {}\n").expect("consumer analyzes");
        root.provider_units.insert(
            "provider",
            CarriedProviderUnit::Unit(Arc::new(Mutex::new(ProviderUnit {
                hir: neutral.hir,
                types: neutral.types,
                interner: neutral.interner,
                resolver: neutral.resolver,
                tensor_edge_policies: neutral.tensor_edge_policies,
                radix_lanes: neutral.radix_lanes,
                kernel_eligibility: neutral.kernel_eligibility,
                shape_obligations: neutral.shape_obligations,
                diagnostics: neutral.diagnostics,
                nested: neutral.provider_units,
                local_constant_facts: facts.clone(),
            }))),
        );
        let mut root = loaded(&root);
        let handle = root.provider_units.units.remove("provider").unwrap();
        let provider = handle.lock_unit().expect("carried unit");
        assert_eq!(provider.local_constant_facts, facts, "the facts survive the wire");
        drop(provider);
        handle
    }

    // The provider's own host function calls its generic helper, whose local
    // waits for the `i32` witness: qualification of the carried provider must
    // refuse the overflowing instance before anything is emitted.
    let overflow = [
        DiagnosticId::ConstantArithmeticOverflow,
        DiagnosticId::StoreConstantOutOfRange,
    ];
    for (initializer, fault) in [
        ("fixum I n = I.MAX + 1\n", &overflow[..]),
        (
            "fixum I z = I.MAX - I.MAX\n fixum I n = I.MAX / z\n",
            &[DiagnosticId::ConstantDivisionByZero][..],
        ),
    ] {
        let source = format!(
            "functio auxilium<signatus I>(I x) → I {{ {initializer} redde n }}\n\
             functio hospes() → i32 {{ redde auxilium<i32>(0) }}\n"
        );
        for target in [Target::HirRust, Target::MirClif] {
            // Each target sees the same neutral provider through the wire.
            let neutral = analyze(Target::HirFhir, &source).expect("provider analyzes");
            let handle = carried(neutral);
            let mut provider = handle.lock_unit_mut().expect("carried unit");
            let errors =
                super::qualify_provider_unit_for_target(&mut provider, &config(target.clone()), "provider.fab", false)
                    .unwrap_err();
            let error = errors
                .iter()
                .find(|error| error.diagnostic_id.is_some_and(|id| fault.contains(&id)))
                .unwrap_or_else(|| panic!("{target:?}: {fault:?} in {errors:?}"));
            let span = error.span.expect("fault span");
            let text = &source[span.start as usize..span.end as usize];
            assert!(text.contains("I.MAX"), "{target:?}: the fault names the initializer: {text}");
        }
    }

    // A sound deferred chain qualifies, and the instance carries the folded values.
    let source = "functio auxilium<signatus I>(I x) → I { fixum I n = I.MAX\n fixum I m = n - n\n fixum I p = m + 1\n redde p }\n\
                  functio hospes() → i32 { redde auxilium<i32>(0) }\n";
    let neutral = analyze(Target::HirFhir, source).expect("provider analyzes");
    let handle = carried(neutral);
    let mut provider = handle.lock_unit_mut().expect("carried unit");
    super::qualify_provider_unit_for_target(&mut provider, &config(Target::HirRust), "provider.fab", false)
        .expect("sound deferred locals qualify");
    let instance = provider
        .hir
        .items
        .iter()
        .find(|item| {
            matches!(&item.kind, radix_hir::HirItemKind::Function(f)
                if provider.interner.resolve(f.name).starts_with("auxilium__"))
        })
        .expect("specialized helper");
    struct Inits(Vec<i128>);
    impl HirVisitor for Inits {
        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if let Some(init) = &local.init
                && let radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(v)) = &init.kind
            {
                self.0.push(i128::from(*v));
            }
            radix_hir::visit::walk_local(self, local);
        }
    }
    let mut inits = Inits(Vec::new());
    if let radix_hir::HirItemKind::Function(function) = &instance.kind {
        inits.visit_function(function);
    }
    assert_eq!(inits.0, [i128::from(i32::MAX), 0, 1]);
}

#[test]
fn width_constant_fhir_root_preserves_witness_gate_and_refuses_before_retargeting() {
    use radix_diagnostics::DiagnosticId;
    let source = "functio bad<signatus I>(I x) → I {\n    fixum I z = I.MAX - I.MAX\n    fixum I n = I.MAX / z\n    redde n\n}\nincipit { nota bad<i32>(0) }\n";
    let neutral = analyze(Target::HirFhir, source).expect("symbolic template analyzes");
    let mut unit = loaded(&neutral);
    assert_eq!(unit.local_constant_facts, neutral.local_constant_facts);
    assert!(!unit.local_constant_facts.is_empty());
    let before = unit.hir.clone();
    let errors = super::qualify_for_target(&mut unit, &config(Target::HirRust), "loaded.fab", "")
        .expect_err("the witness rejects division by zero");
    let fault = errors
        .iter()
        .find(|error| error.diagnostic_id == Some(DiagnosticId::ConstantDivisionByZero))
        .unwrap_or_else(|| panic!("{errors:?}"));
    assert_eq!(fault.file, "loaded.fab");
    assert_eq!(unit.hir, before, "failed materialization must not retarget the call");
}

#[test]
fn qualify_and_portable_widen_fold_zero_one_and_two_op_f32_literals_before_widening() {
    const WITNESS: &str = "1.00000017881393421514957253748434595763683319091796875";
    let source = format!(
        "incipit {{\n\
         \x20   sit f32 lone ← {WITNESS}\n\
         \x20   sit f32 oneop ← {WITNESS} + 0.0\n\
         \x20   sit f32 twoop ← {WITNESS} + 0.0 + 0.0\n\
         \x20   sit f32 neg ← -{WITNESS}\n\
         }}\n"
    );

    // Neutral FHIR and Faber re-emission keep authored FloatText / binary trees untouched.
    let neutral = analyze(Target::HirFhir, &source).expect("neutral analysis");
    assert!(
        matches!(
            local_init(&neutral, "lone").kind,
            HirExpressionKind::Literal(HirLiteral::FloatText { .. })
        ),
        "FHIR must preserve authored lone FloatText"
    );
    assert!(
        matches!(local_init(&neutral, "twoop").kind, HirExpressionKind::Binary(..)),
        "FHIR must preserve authored 2-op tree"
    );

    let mut faber = loaded(&neutral);
    qualify_for_target(&mut faber, &config(Target::HirFaber), "qualify.fab", "").expect("qualify for faber");
    assert!(
        matches!(
            local_init(&faber, "lone").kind,
            HirExpressionKind::Literal(HirLiteral::FloatText { .. })
        ),
        "Faber re-emission must preserve authored lone FloatText"
    );
    assert!(
        matches!(local_init(&faber, "twoop").kind, HirExpressionKind::Binary(..)),
        "Faber re-emission must preserve authored 2-op tree"
    );

    // Qualification for an executable target folds 0-op, 1-op, and 2-op directly to 0x3f800001
    // before float_widen runs (no f64-widening conversion wrapper).
    let mut qualified = loaded(&neutral);
    qualify_for_target(&mut qualified, &config(Target::MirClif), "qualify.fab", "").expect("qualify for clif");
    for (name, expected_bits) in [
        ("lone", 0x3f80_0001_u32),
        ("oneop", 0x3f80_0001_u32),
        ("twoop", 0x3f80_0001_u32),
        ("neg", 0xbf80_0001_u32),
    ] {
        let init = local_init(&qualified, name);
        let value = match &init.kind {
            HirExpressionKind::Literal(HirLiteral::Float(v)) => *v,
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
                HirExpressionKind::Literal(HirLiteral::Float(v)) => -*v,
                other => panic!("{name}: expected folded negative literal, got {other:?}"),
            },
            other => panic!("{name}: expected folded literal, got {other:?}"),
        };
        #[allow(clippy::cast_possible_truncation)]
        let bits = (value as f32).to_bits();
        assert_eq!(bits, expected_bits, "{name}: got {bits:#010x}");
    }

    // Portable HIR negotiated host-float adaptation also folds before widening.
    let mut portable = loaded(&neutral);
    super::widen_portable_host_floats(&mut portable, &config(Target::HirFhir));
    let HirExpressionKind::Literal(HirLiteral::Float(twoop_val)) = local_init(&portable, "twoop").kind else {
        panic!(
            "portable host float widen must fold pure literal trees before widening: {:?}",
            local_init(&portable, "twoop").kind
        );
    };
    #[allow(clippy::cast_possible_truncation)]
    let twoop_bits = (twoop_val as f32).to_bits();
    assert_eq!(twoop_bits, 0x3f80_0001_u32);
}

#[test]
fn dual_called_helper_and_transitive_chain_preserve_host_f64_widening_and_device_f32_rounding() {
    let source = "\
functio shared(f32 hi) → f32 ∴ (hi * hi) / hi
functio inner(f32 hi) → f32 ∴ (hi * hi) / hi
functio outer(f32 hi) → f32 ∴ inner(hi)
functio only_dev(f32 hi) → f32 ∴ (hi * hi) / hi
@ publica
nucleum k(tf32[1] xs, varia tf32[1] o) → vacuum {
    itera ex xs apud [i] filum lane sit x {
        o[[i]] ← shared(x) + outer(x) + only_dev(x)
    }
}
incipit {
    sit f32 hi ← 1.0e20
    sit f32 ? ← shared(hi)
    sit f32 ? ← outer(hi)
    sit tf32[1] xs ↤ [hi]
    varia tf32[1] o ← tf32[1] {}
    k(xs, varia o)
}
";
    let find_id = |unit: &AnalyzedModule, name: &str| {
        unit.hir.items.iter().find_map(|item| match &item.kind {
            crate::hir::HirItemKind::Function(f) if unit.interner.resolve(f.name) == name => Some(item.def_id),
            _ => None,
        })
    };
    let calls_in_fn = |unit: &AnalyzedModule, name: &str| {
        struct Calls(Vec<radix_hir::DefId>);
        impl HirVisitor for Calls {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                    && let HirExpressionKind::Path(id) = callee.kind
                {
                    self.0.push(id);
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let func = unit
            .hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                crate::hir::HirItemKind::Function(f) if unit.interner.resolve(f.name) == name => Some(f.as_ref()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing function {name}"));
        let mut scan = Calls(Vec::new());
        scan.visit_function(func);
        scan.0
    };

    let neutral = analyze(Target::HirFhir, source).expect("analyze neutral");
    for target in [Target::MirClif, Target::HirRust] {
        let mut unit = loaded(&neutral);
        qualify_for_target(&mut unit, &config(target.clone()), "qualify.fab", source).expect("qualify");

        let shared_id = find_id(&unit, "shared").expect("host shared");
        let shared_dev_id = find_id(&unit, "shared__device").expect("device shared");
        let inner_id = find_id(&unit, "inner").expect("host inner");
        let inner_dev_id = find_id(&unit, "inner__device").expect("device inner");
        let outer_id = find_id(&unit, "outer").expect("host outer");
        let outer_dev_id = find_id(&unit, "outer__device").expect("device outer");
        let only_dev_id = find_id(&unit, "only_dev").expect("kernel-only helper");
        assert!(
            find_id(&unit, "only_dev__device").is_none(),
            "{target:?}: kernel-only helper must not be cloned"
        );
        assert_ne!(shared_id, shared_dev_id);
        assert_ne!(inner_id, inner_dev_id);
        assert_ne!(outer_id, outer_dev_id);

        assert_eq!(
            widths(&unit.hir, &unit.types, &unit.interner, "shared"),
            vec![radix_types::NumericWidth::F64; 2],
            "{target:?}: host shared must widen to f64"
        );
        assert_eq!(
            widths(&unit.hir, &unit.types, &unit.interner, "shared__device"),
            vec![radix_types::NumericWidth::F32; 2],
            "{target:?}: device shared must keep per-op f32"
        );
        assert_eq!(
            widths(&unit.hir, &unit.types, &unit.interner, "inner"),
            vec![radix_types::NumericWidth::F64; 2],
            "{target:?}: host inner must widen to f64"
        );
        assert_eq!(
            widths(&unit.hir, &unit.types, &unit.interner, "inner__device"),
            vec![radix_types::NumericWidth::F32; 2],
            "{target:?}: device inner must keep per-op f32"
        );
        assert_eq!(
            widths(&unit.hir, &unit.types, &unit.interner, "only_dev"),
            vec![radix_types::NumericWidth::F32; 2],
            "{target:?}: kernel-only helper must keep per-op f32"
        );

        assert_eq!(calls_in_fn(&unit, "outer"), vec![inner_id]);
        assert_eq!(calls_in_fn(&unit, "outer__device"), vec![inner_dev_id]);
        let kernel_calls = calls_in_fn(&unit, "k");
        assert!(
            kernel_calls.contains(&shared_dev_id)
                && kernel_calls.contains(&outer_dev_id)
                && kernel_calls.contains(&only_dev_id)
                && !kernel_calls.contains(&shared_id)
                && !kernel_calls.contains(&outer_id),
            "{target:?}: kernel must call device specializations: {kernel_calls:?}"
        );
        for dev_id in [shared_dev_id, inner_dev_id, outer_dev_id] {
            assert!(
                unit.kernel_eligibility.eligible_helpers().contains(&dev_id),
                "{target:?}: device specialization {dev_id:?} must retain Proven eligibility"
            );
        }

        let once = unit.hir.clone();
        qualify_for_target(&mut unit, &config(target.clone()), "qualify.fab", source).expect("requalify");
        assert_eq!(unit.hir, once, "{target:?}: requalification must be idempotent");
    }

    // Portable HIR negotiated host-float adaptation must specialize dual helpers and reload cleanly.
    let mut portable = loaded(&neutral);
    super::widen_portable_host_floats(&mut portable, &config(Target::HirFhir));
    let reloaded = loaded(&portable);
    assert_eq!(
        widths(&reloaded.hir, &reloaded.types, &reloaded.interner, "shared"),
        vec![radix_types::NumericWidth::F64; 2]
    );
    assert_eq!(
        widths(&reloaded.hir, &reloaded.types, &reloaded.interner, "shared__device"),
        vec![radix_types::NumericWidth::F32; 2]
    );
    assert_eq!(
        widths(&reloaded.hir, &reloaded.types, &reloaded.interner, "inner"),
        vec![radix_types::NumericWidth::F64; 2]
    );
    assert_eq!(
        widths(&reloaded.hir, &reloaded.types, &reloaded.interner, "inner__device"),
        vec![radix_types::NumericWidth::F32; 2]
    );
}
