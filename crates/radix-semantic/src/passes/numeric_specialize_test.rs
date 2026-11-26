use super::*;
use crate::PassConfig;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceCallableParam,
    InterfaceParam, InterfaceTypeParamConstraint, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::{analyze_source_for_target_la, analyze_source_with_config_la};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirItemKind};
use radix_syntax::GenericParamKind;
use radix_target::Target;
use std::collections::BTreeMap;

fn function_names(hir: &HirModule, interner: &Interner) -> Vec<String> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some(interner.resolve(function.name).to_owned()),
            _ => None,
        })
        .collect()
}

fn collect_direct_callees(hir: &HirModule, interner: &Interner) -> Vec<String> {
    struct Visitor<'a> {
        hir: &'a HirModule,
        interner: &'a Interner,
        callees: Vec<String>,
    }
    impl HirVisitor for Visitor<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let HirExpressionKind::Path(def_id) = callee.kind
                && let Some(name) = self.hir.items.iter().find_map(|item| {
                    (item.def_id == def_id)
                        .then(|| match &item.kind {
                            HirItemKind::Function(func) => {
                                Some(self.interner.resolve(func.name).to_owned())
                            }
                            _ => None,
                        })
                        .flatten()
                })
            {
                self.callees.push(name);
            }
            walk_expr(self, expr);
        }
    }
    let mut visitor = Visitor {
        hir,
        interner,
        callees: Vec::new(),
    };
    visitor.visit_program(hir);
    visitor.callees
}

#[test]
fn f32_and_f64_call_sites_materialize_named_clones_and_remove_template() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio scale<fractus F>(F x, F factor) → F {
    redde x * factor
}

incipit {
    sit f32 a ← 1.5
    sit f32 fa ← 1.5
    sit f64 b ← 2.5
    sit f64 fb ← 1.5
    nota scale(a, fa)
    nota scale(b, fb)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let report = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    assert_eq!(report.instances.len(), 2);
    let names = function_names(&hir, &interner);
    assert!(names.contains(&"scale__f32".to_owned()), "names: {names:?}");
    assert!(names.contains(&"scale__f64".to_owned()), "names: {names:?}");
    assert!(
        !names.contains(&"scale".to_owned()),
        "template removed: {names:?}"
    );
    for (_, def_id) in &report.instance_defs {
        assert_ne!(
            lanes.lane_for(*def_id),
            Some(crate::RadixLane::Air),
            "float clones must not be placed on AIR lane"
        );
    }
    let callees = collect_direct_callees(&hir, &interner);
    assert_eq!(
        callees,
        vec!["scale__f32".to_owned(), "scale__f64".to_owned()]
    );
}

#[test]
fn explicit_f64_call_materializes_f64_instance() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio scale<fractus F>(F x, F factor) → F {
    redde x * factor
}

incipit {
    nota scale<f64>(1.5, 2.5)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    let names = function_names(&hir, &interner);
    assert_eq!(names, vec!["scale__f64".to_owned()]);
}

#[test]
fn nested_generic_to_generic_call_specializes_both_and_removes_both_templates() {
    let mut fixture = analyze_source_for_target_la(
        r#"
functio inner<fractus F>(F x) → F {
    redde x + 1.0
}

functio outer<fractus F>(F x) → F {
    redde inner(x)
}

incipit {
    sit f32 a ← 1.5
    nota outer(a)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let report = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    assert_eq!(report.instances.len(), 2);
    let names = function_names(&hir, &interner);
    assert!(names.contains(&"outer__f32".to_owned()), "names: {names:?}");
    assert!(names.contains(&"inner__f32".to_owned()), "names: {names:?}");
    assert!(!names.contains(&"outer".to_owned()), "names: {names:?}");
    assert!(!names.contains(&"inner".to_owned()), "names: {names:?}");
    let callees = collect_direct_callees(&hir, &interner);
    assert!(
        callees.contains(&"outer__f32".to_owned()),
        "callees: {callees:?}"
    );
    assert!(
        callees.contains(&"inner__f32".to_owned()),
        "callees: {callees:?}"
    );
    assert!(
        !callees.contains(&"outer".to_owned()),
        "callees: {callees:?}"
    );
    assert!(
        !callees.contains(&"inner".to_owned()),
        "callees: {callees:?}"
    );
}

#[test]
fn template_referenced_by_symbolic_kernel_call_is_kept() {
    let mut fixture = analyze_source_for_target_la(
        r#"
@ nucleum fragment
functio helper<fractus F>(F x) → F {
    redde x
}

@ nucleum
functio kern<fractus F>(F v) → F {
    redde helper(v)
}

incipit {
    sit f32 a ← 1.5
    nota helper(a)
}
"#,
        Target::HirRust,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect("numeric_specialize succeeds");

    let names = function_names(&hir, &interner);
    assert!(
        names.contains(&"helper__f32".to_owned()),
        "names: {names:?}"
    );
    assert!(
        names.contains(&"helper".to_owned()),
        "template with symbolic kernel caller must be kept: {names:?}"
    );
}

fn float_scale_interface() -> FileInterface {
    let mut interface = FileInterface::new();
    let param_f = InterfaceTypeSnapshot::Param("F".to_owned());
    interface.insert(FileExport {
        name: "scale".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            type_params: vec![InterfaceCallableParam {
                name: "F".to_owned(),
                kind: GenericParamKind::Typus,
                constraint: InterfaceTypeParamConstraint::Float,
                default: None,
            }],
            params: vec![
                InterfaceParam {
                    ty: param_f.clone(),
                    mode: crate::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                },
                InterfaceParam {
                    ty: param_f.clone(),
                    mode: crate::SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                },
            ],
            ret: Box::new(param_f),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
        }),
    });
    interface
}

#[test]
fn cross_module_namespace_call_to_float_generic_function_is_refused() {
    let interface = float_scale_interface();
    let mut config = PassConfig::base();
    config.target = Target::HirRust;
    config.namespace_exports = BTreeMap::from([(
        "lib".to_owned(),
        BTreeMap::from([("scale".to_owned(), VisibilityTier::Publica)]),
    )]);
    config.file_interfaces = BTreeMap::from([
        ("lib".to_owned(), interface.clone()),
        ("./lib".to_owned(), interface),
    ]);

    let mut fixture = analyze_source_with_config_la(
        r#"importa ex "./lib" lib

incipit {
    sit f32 a ← 1.5
    nota lib.scale(a, a)
}
"#,
        config,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let errors = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect_err("cross-module call must be refused");

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert_eq!(errors[0].kind, SemanticErrorKind::OperandTypesInvalid);
    assert_eq!(
        errors[0].issue(),
        Some("numeric_param_cross_module_unspecialized")
    );
}

#[test]
fn cross_module_selective_import_call_to_float_generic_function_is_refused() {
    let interface = float_scale_interface();
    let mut config = PassConfig::base();
    config.target = Target::HirRust;
    config.file_interfaces = BTreeMap::from([("./lib".to_owned(), interface)]);

    let mut fixture = analyze_source_with_config_la(
        r#"importa ex "./lib" fixum scale

incipit {
    sit f32 a ← 1.5
    nota scale(a, a)
}
"#,
        config,
    );
    assert!(fixture.success(), "diagnostics: {:?}", fixture.diagnostics);
    let mut hir = fixture.hir.take().expect("typed HIR");
    let mut lanes = fixture.radix_lanes.clone();
    let mut types = fixture.types.clone();
    let mut interner = fixture.interner.clone();

    let errors = specialize(
        &mut hir,
        &fixture.resolver,
        &mut lanes,
        &mut types,
        &mut interner,
    )
    .expect_err("cross-module selective import call must be refused");

    assert_eq!(errors.len(), 1, "errors: {errors:?}");
    assert_eq!(errors[0].kind, SemanticErrorKind::OperandTypesInvalid);
    assert_eq!(
        errors[0].issue(),
        Some("numeric_param_cross_module_unspecialized")
    );
}
