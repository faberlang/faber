#![cfg(feature = "private-tests")]
//! Field-map unrolling over a record or genus: per-field binder types,
//! freshened step locals, and discerne arm pruning.

use crate::test_support;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
use radix_hir::{HirExpression, HirExpressionKind, HirFieldStep};

/// Collect each map's binder and checked steps.
struct Maps {
    found: Vec<(radix_hir::DefId, Vec<HirFieldStep>)>,
}

impl HirVisitor for Maps {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::MapFields { binder, steps, .. } = &expr.kind {
            self.found.push((*binder, steps.clone()));
        }
        walk_expr(self, expr);
    }
}

#[test]
fn map_fields_over_genus_bind_each_field_at_its_own_type() {
    struct BodyFacts<'a> {
        binder: radix_hir::DefId,
        interner: &'a radix_lexer::Interner,
        read_types: Vec<crate::TypeId>,
        w_defs: Vec<radix_hir::DefId>,
    }
    impl HirVisitor for BodyFacts<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Path(def) if *def == self.binder)
                && let Some(ty) = expr.ty
            {
                self.read_types.push(ty);
            }
            walk_expr(self, expr);
        }
        fn visit_local(&mut self, local: &radix_hir::HirLocal) {
            if self.interner.resolve(local.name) == "w" {
                self.w_defs.push(local.def_id);
            }
            walk_local(self, local);
        }
    }

    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus nomen
    sit signatus quantitas
    sit bivalens activum
    fixum signatus SPECIES = 3
}

functio copia(Mixtura m) → Mixtura {
    redde mapa ex m sit v {
        sit signatus w ← 1
        redde v
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    struct SourceType(Option<(Option<crate::TypeId>, Option<crate::TypeId>)>);
    impl HirVisitor for SourceType {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MapFields {
                source,
                authored_body,
                ..
            } = &expr.kind
            {
                assert!(matches!(
                    authored_body.statements.last().map(|s| &s.kind),
                    Some(radix_hir::HirStatementKind::Return(Some(_)))
                ));
                self.0 = Some((expr.ty, source.ty));
            }
            walk_expr(self, expr);
        }
    }
    let mut source_type = SourceType(None);
    source_type.visit_program(hir);
    let (map_type, source_type) = source_type.0.expect("map");
    assert!(map_type.is_some());
    assert_eq!(map_type, source_type);
    let mut maps = Maps { found: Vec::new() };
    maps.visit_program(hir);
    assert_eq!(maps.found.len(), 1, "one map expression");
    let (binder, steps) = &maps.found[0];
    // Static (`fixum`) fields are excluded; the remaining fields keep the
    // declaration's source order.
    assert_eq!(steps.len(), 3, "static field skipped");
    let mut field_types = Vec::new();
    let mut local_defs = Vec::new();
    for step in steps {
        let mut facts = BodyFacts {
            binder: *binder,
            interner: &result.interner,
            read_types: Vec::new(),
            w_defs: Vec::new(),
        };
        facts.visit_block(&step.body);
        assert_eq!(facts.read_types.len(), 1, "each step reads its binder once");
        assert!(step.body.discipline.pure);
        let radix_hir::HirStatementKind::Return(Some(value)) =
            &step.body.statements.last().unwrap().kind
        else {
            panic!("valued return")
        };
        assert_eq!(value.ty, Some(facts.read_types[0]));
        field_types.push(facts.read_types[0]);
        assert_eq!(facts.w_defs.len(), 1, "each step has its freshened w local");
        local_defs.push(facts.w_defs[0]);
    }
    assert!(matches!(
        result.result.types.get(field_types[0]),
        radix_types::Type::Primitive(radix_types::Primitive::String)
    ));
    assert!(matches!(
        result.result.types.get(field_types[1]),
        radix_types::Type::Primitive(radix_types::Primitive::Int)
    ));
    assert!(matches!(
        result.result.types.get(field_types[2]),
        radix_types::Type::Primitive(radix_types::Primitive::Bool)
    ));
    assert_ne!(local_defs[0], local_defs[1]);
    assert_ne!(local_defs[0], local_defs[2]);
    assert_ne!(local_defs[1], local_defs[2]);
}

#[test]
fn map_fields_discerne_prunes_arms_per_field() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus nomen
    sit signatus quantitas
}

functio copia(Mixtura m) → Mixtura {
    redde mapa ex m sit v {
        discerne v {
            casu textus ut s { redde s }
            casu signatus ut n { redde n }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    struct Arms {
        arms: Vec<usize>,
    }
    impl HirVisitor for Arms {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Match { arms, .. } = &expr.kind {
                self.arms.push(arms.len());
            }
            walk_expr(self, expr);
        }
    }
    let mut arms = Arms { arms: Vec::new() };
    arms.visit_program(hir);
    // The authored body keeps both arms for re-emission; each checked step
    // clone keeps exactly one arm after per-field pruning.
    assert_eq!(arms.arms, vec![2, 1, 1]);
}

#[test]
fn map_fields_step_bodies_are_pure_clones_of_the_authored_body() {
    let result = test_support::analyze_source_la(
        r#"
functio copia(ratio<nomen: textus, aetas: signatus> r) → ratio<nomen: textus, aetas: signatus> {
    redde mapa ex r sit x { redde x }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("analyzed HIR");
    struct Facts {
        steps: usize,
        pure: Vec<bool>,
        authored_redde: bool,
    }
    impl HirVisitor for Facts {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MapFields {
                authored_body,
                steps,
                ..
            } = &expr.kind
            {
                self.steps = steps.len();
                for step in steps {
                    self.pure.push(step.body.discipline.pure);
                }
                self.authored_redde = authored_body
                    .statements
                    .iter()
                    .any(|stmt| matches!(stmt.kind, radix_hir::HirStatementKind::Return(Some(_))));
            }
            walk_expr(self, expr);
        }
    }
    let mut facts = Facts {
        steps: 0,
        pure: Vec::new(),
        authored_redde: false,
    };
    facts.visit_program(hir);
    assert_eq!(facts.steps, 2);
    assert_eq!(facts.pure, vec![true, true]);
    assert!(facts.authored_redde, "authored body survives re-emission");
}

#[test]
fn map_fields_requires_single_valued_return_in_each_step() {
    let result = test_support::analyze_source_la(
        r#"
functio f(ratio<aetas: signatus> r) → ratio<aetas: signatus> {
    redde mapa ex r sit x {
        redde x
        redde x
    }
}
"#,
    );
    assert!(
        result.result.diagnostics.iter().any(|e| e.is_error()
            && e.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ReductionBodyRequiresSingleReturn)),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_fields_empty_term_body_is_refused() {
    let result = test_support::analyze_source_la(
        r#"
functio f(ratio<aetas: signatus> r) → ratio<aetas: signatus> {
    redde mapa ex r sit x { }
}
"#,
    );
    assert!(
        result.result.diagnostics.iter().any(|e| e.is_error()
            && e.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ReductionBodyRequiresSingleReturn)),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_fields_empty_class_still_requires_a_term_return() {
    let result = test_support::analyze_source_la(
        r#"
genus Vacua { }
functio f(Vacua r) → Vacua {
    redde mapa ex r sit x { }
}
"#,
    );
    assert!(
        result.result.diagnostics.iter().any(|e| e.is_error()
            && e.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ReductionBodyRequiresSingleReturn)),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_fields_private_class_field_is_refused_once() {
    use crate::Primitive;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceNominalKind,
        InterfaceNominalType, InterfaceStructExport, InterfaceStructField, InterfaceTypeSnapshot,
    };
    use crate::passes::visibility_annotation::VisibilityTier;
    use radix_syntax::{FieldModifier, MemberVisibility};
    use std::collections::BTreeMap;

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "Arca".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: "Arca".to_owned(),
            fields: vec![
                InterfaceStructField {
                    name: "secretum".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                    optional: false,
                    required: true,
                    default: None,
                    modifier: Some(FieldModifier::Let),
                    visibility: MemberVisibility::Private,
                },
                InterfaceStructField {
                    name: "apertum".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
                    optional: false,
                    required: true,
                    default: None,
                    modifier: Some(FieldModifier::Let),
                    visibility: MemberVisibility::Public,
                },
            ],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    });
    interface.insert(FileExport {
        name: "fac".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            params: Vec::new(),
            ret: Box::new(InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
                name: "Arca".to_owned(),
                kind: InterfaceNominalKind::Struct,
                identity: None,
                kind_guessed: false,
            })),
            err: None,
            is_async: false,
            is_generator: false,
            tensor_edge_policy_requirements: Vec::new(),
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });

    for (expression, result_type) in [
        ("mapa ex a sit valor { redde valor }", "arcae.Arca"),
        (
            "mapa ex a sit valor → textus { redde \"a\" }",
            "ratio<secretum: textus, apertum: textus>",
        ),
        (
            "mapa ex r et a sit x et valor { redde x }",
            "ratio<secretum: signatus, apertum: signatus>",
        ),
        (
            "mapa ex r et a sit x et valor → textus { redde \"a\" }",
            "ratio<secretum: textus, apertum: textus>",
        ),
    ] {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.namespace_exports = BTreeMap::from([(
            "arcae".to_owned(),
            BTreeMap::from([
                ("Arca".to_owned(), VisibilityTier::Public),
                ("fac".to_owned(), VisibilityTier::Public),
            ]),
        )]);
        config.file_interfaces = BTreeMap::from([("arcae".to_owned(), interface.clone())]);
        config.namespace_seams = BTreeMap::from([("arcae".to_owned(), true)]);

        let source = format!(
            r#"
importa ex "./arcae" arcae
functio mostra(arcae.Arca a, ratio<secretum: signatus, apertum: signatus> r) → {result_type} {{
    redde {expression}
}}
"#
        );
        let outside = test_support::analyze_source_with_config_la(&source, config);
        let errors: Vec<_> = outside
            .result
            .diagnostics
            .iter()
            .filter(|e| e.is_error())
            .collect();
        assert_eq!(errors.len(), 1, "{expression}: {errors:?}");
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::MapClassFieldsUnreachable)
        );
    }
}

#[test]
fn map_fields_freshening_remaps_stored_binder_and_reads_in_independent_clones() {
    let result = test_support::analyze_source_la(
        "functio f(ratio<a: signatus> r) → ratio<a: signatus> { redde mapa ex r sit x { redde x } }",
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
    struct Find(Option<HirExpression>);
    impl HirVisitor for Find {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::MapFields { .. }) {
                self.0 = Some(expr.clone());
            } else {
                walk_expr(self, expr);
            }
        }
    }
    let mut find = Find(None);
    find.visit_program(result.result.hir.as_ref().unwrap());
    let map = find.0.unwrap();
    let original = radix_hir::HirBlock::simple(Vec::new(), Some(Box::new(map.clone())), map.span);
    let mut next_def = 50_000_000;
    let mut next_hir = 50_000_000;
    let mut ids = Vec::new();
    for _ in 0..2 {
        let mut block = original.clone();
        super::for_fields::freshen_defs(&mut next_def, &mut next_hir, &mut block);
        let HirExpressionKind::MapFields {
            binder,
            authored_body,
            steps,
            ..
        } = &block.expr.as_ref().unwrap().kind
        else {
            panic!("map")
        };
        let original_binder = match &map.kind {
            HirExpressionKind::MapFields { binder, .. } => *binder,
            _ => unreachable!(),
        };
        assert_ne!(*binder, original_binder);
        for body in std::iter::once(&**authored_body).chain(steps.iter().map(|step| &*step.body)) {
            let radix_hir::HirStatementKind::Return(Some(value)) = &body.statements[0].kind else {
                panic!("return")
            };
            assert!(matches!(value.kind, HirExpressionKind::Path(id) if id == *binder));
        }
        ids.push(*binder);
    }
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn map_fields_allows_pure_local_allocation() {
    let result = test_support::analyze_source_la(
        r#"
functio f(ratio<a: signatus> r) → ratio<a: signatus> {
    redde mapa ex r sit x {
        sit lista<signatus> values ← [1, 2]
        redde x
    }
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn map_fields_allows_pure_host_call() {
    let result = test_support::analyze_source_la(
        r#"
functio idem(signatus x) purus → signatus { redde x }
functio f(ratio<a: signatus> r) → ratio<a: signatus> {
    redde mapa ex r sit x { redde idem(x) }
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn map_fields_conversion_returns_record_of_requested_type() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura { sit signatus a sit bivalens b }
functio f(Mixtura r) → ratio<a: textus, b: textus> {
    redde mapa ex r sit x → textus { redde "ok" }
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn map_fields_lockstep_name_and_label_mismatch() {
    let result = test_support::analyze_source_la(
        r#"
functio f(ratio<a: signatus, b: textus> a, ratio<b: bivalens, a: textus> b) → ratio<a: textus, b: textus> {
    redde mapa ex a et b apud [n] sit x et y → textus { redde n }
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
    let mismatch = test_support::analyze_source_la(
        r#"
functio f(ratio<a: signatus> a, ratio<b: signatus> b) → ratio<a: signatus> {
    redde mapa ex a et b sit x et y { redde x }
}
"#,
    );
    assert!(
        mismatch
            .result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::MapFieldsLabelMismatch)),
        "{:?}",
        mismatch.result.diagnostics
    );
}

#[test]
fn map_fields_conversion_wrong_return_identifies_field() {
    let result = test_support::analyze_source_la(
        r#"
functio f(ratio<a: signatus> a) → ratio<a: textus> {
    redde mapa ex a sit x → textus { redde x }
}
"#,
    );
    assert!(
        result.result.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::MapFieldsReturnTypeMismatch)
            && d.args.iter().any(|a| a.name == "field" && a.value == "a")),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_fields_private_fields_visible_in_defining_module() {
    let result = test_support::analyze_source_la(
        r#"
genus Arca {
    @ privata
    sit signatus secretum
    fixum signatus constante = 3
}
functio f(Arca a) → Arca {
    redde mapa ex a sit x { redde x }
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn generic_map_specializes_for_distinct_record_shapes() {
    let result = test_support::analyze_source_la(
        r#"
functio copia<T>(T res) → T {
    redde mapa ex res sit v { redde v }
}
incipit {
    sit ratio<a: signatus> r1 ← ratio<a: signatus> { a = 1 }
    sit ratio<x: textus, y: bivalens> r2 ← ratio<x: textus, y: bivalens> { x = "hi", y = verum }
    nota copia(r1)
    nota copia(r2)
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("hir");
    assert_eq!(hir.items.iter().filter(|item| matches!(&item.kind, radix_hir::HirItemKind::Function(f) if f.field_walk_template)).count(), 1);
    assert_eq!(hir.items.iter().filter(|item| matches!(&item.kind, radix_hir::HirItemKind::Function(f) if f.field_walk_instance)).count(), 2);
}

#[test]
fn recursive_generic_map_specializes_nested_shapes() {
    let result = test_support::analyze_source_la(
        r#"
functio sgd<T, G>(T params, G grads, f32 lr) → T {
    redde mapa ex params et grads sit p et g {
        discerne g {
            casu nihil { redde p }
            casu ratio ut r { redde sgd(p, r, lr) }
            casu tensor ut t { redde p - lr * t }
        }
    }
}
incipit {
    sit ratio<layer: ratio<w: tensor<f32, [2]>, frozen: tensor<f32, [2]>>> p ← ratio<layer: ratio<w: tensor<f32, [2]>, frozen: tensor<f32, [2]>>> { layer = ratio<w: tensor<f32, [2]>, frozen: tensor<f32, [2]>> { w = [1.0, 2.0] ↦ tensor<f32, [2]>, frozen = [3.0, 4.0] ↦ tensor<f32, [2]> } }
    sit ratio<layer: ratio<w: tensor<f32, [2]>, frozen: nihil>> g ← ratio<layer: ratio<w: tensor<f32, [2]>, frozen: nihil>> { layer = ratio<w: tensor<f32, [2]>, frozen: nihil> { w = [1.0, 1.0] ↦ tensor<f32, [2]>, frozen = nulla } }
    sit _ updated ← sgd(p, g, 0.5)
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn recursive_map_corpus_analyzes() {
    let text = include_str!("../../../../../corpus/behavior/map-fields/recursive-sgd/main.fab");
    let source = text
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let mut config = crate::PassConfig::for_checking();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = test_support::analyze_source_with_config(source, config);
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    struct Calls(Vec<radix_hir::DefId>);
    impl HirVisitor for Calls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, ..) = &expr.kind
                && let HirExpressionKind::Path(def) = callee.kind
            {
                self.0.push(def);
            }
            walk_expr(self, expr);
        }
    }
    struct StepCalls(Vec<Vec<radix_hir::DefId>>);
    impl HirVisitor for StepCalls {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MapFields { steps, .. } = &expr.kind {
                for step in steps {
                    let mut calls = Calls(Vec::new());
                    calls.visit_block(&step.body);
                    self.0.push(calls.0);
                }
            }
            walk_expr(self, expr);
        }
    }
    let hir = result.result.hir.as_ref().unwrap();
    let instances: std::collections::HashSet<_> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if f.field_walk_instance => Some(item.def_id),
            _ => None,
        })
        .collect();
    let mut found_distinct = false;
    for item in &hir.items {
        if !instances.contains(&item.def_id) {
            continue;
        }
        let mut calls = StepCalls(Vec::new());
        calls.visit_item(item);
        let targets: Vec<_> = calls
            .0
            .iter()
            .filter_map(|calls| calls.iter().find(|id| instances.contains(id)))
            .collect();
        if targets.len() >= 2 {
            assert_ne!(
                targets[0], targets[1],
                "different nested witnesses must target different instances"
            );
            found_distinct = true;
        }
    }
    assert!(found_distinct, "expected two recursive steps");
}

#[test]
fn imported_generic_map_template_specializes() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceCallableParam,
        InterfaceFieldWalkTemplate, InterfaceParam, InterfaceTypeSnapshot,
    };
    use crate::{PassConfig, SemanticParamMode};
    use radix_syntax::GenericParamKind;
    let provider = test_support::analyze_source_la(
        r#"
functio copia<T, U>(T res, U replacement) → T {
    redde mapa ex res apud [n] sit v → U { redde replacement }
}
"#,
    );
    assert!(
        provider.is_ok(),
        "provider diagnostics: {:?}",
        provider.result.diagnostics
    );
    let item = provider.result.hir.as_ref().unwrap().items.iter().find(|item| matches!(&item.kind, radix_hir::HirItemKind::Function(f) if f.field_walk_template)).unwrap();
    let radix_hir::HirItemKind::Function(func) = &item.kind else {
        unreachable!()
    };
    let template = InterfaceFieldWalkTemplate::snapshot(
        func,
        &item.annotations,
        &provider.result.types,
        &provider.interner,
        &provider.result.resolver,
        None,
    )
    .expect("map template snapshot");
    let mut iface = FileInterface::new();
    iface
        .field_walk_templates
        .insert("copia".into(), Some(template));
    iface.insert(FileExport {
        name: "copia".into(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![
                InterfaceCallableParam {
                    domain: None,
                    domain_named: false,
                    name: "T".into(),
                    kind: GenericParamKind::Type,
                    constraint: crate::file_interface::InterfaceTypeParamConstraint::Any,
                    default: None,
                },
                InterfaceCallableParam {
                    domain: None,
                    domain_named: false,
                    name: "U".into(),
                    kind: GenericParamKind::Type,
                    constraint: crate::file_interface::InterfaceTypeParamConstraint::Any,
                    default: None,
                },
            ],
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![
                InterfaceParam {
                    ty: InterfaceTypeSnapshot::Param("T".into()),
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
                InterfaceParam {
                    ty: InterfaceTypeSnapshot::Param("U".into()),
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
            ],
            ret: Box::new(InterfaceTypeSnapshot::Param("T".into())),
            err: None,
            is_async: false,
            is_generator: false,
            eligibility: None,
            device: None,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        }),
    });
    let mut config = PassConfig::for_checking();
    config.file_interfaces.insert("./pkg".into(), iface.clone());
    config.file_interfaces.insert("pkg".into(), iface);
    let consumer = test_support::analyze_source_with_config_la(
        r#"
importa ex "./pkg" pkg
incipit {
    sit ratio<a: textus, b: textus> r ← ratio<a: textus, b: textus> { a = "x", b = "y" }
    sit _ out ← pkg.copia(r, "z")
    nota out
}
"#,
        config,
    );
    assert!(
        consumer.is_ok(),
        "consumer diagnostics: {:?}",
        consumer.result.diagnostics
    );
    assert!(consumer.result.hir.as_ref().unwrap().items.iter().any(
        |item| matches!(&item.kind, radix_hir::HirItemKind::Function(f) if f.field_walk_instance)
    ));
}

#[test]
fn generic_map_conversion_uses_concrete_witness() {
    let result = test_support::analyze_source_la(
        r#"
functio fill<T, U>(T value, U replacement) → T {
    redde mapa ex value sit x → U { redde replacement }
}
incipit {
    sit ratio<a: textus, b: textus> r ← ratio<a: textus, b: textus> { a = "a", b = "b" }
    sit _ filled ← fill(r, "x")
    nota filled
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn concrete_map_contributes_to_complexity() {
    let result = test_support::analyze_source_la(
        r#"
functio copy(ratio<a: signatus> r) → ratio<a: signatus> {
    redde mapa ex r sit x { redde x }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let function = result
        .result
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) => Some(func),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        crate::passes::complexity::function_complexity(function),
        Some(1)
    );
}
