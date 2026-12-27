//! Concrete field walk over a record or genus: unrolling, order, refusals.
//!
//! Assertions read the analyzed HIR and structured diagnostics; they never
//! assert rendered prose.

use crate::test_support::{self, AnalyzedFixture};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpressionKind, HirModule};

/// One field walk's step spellings, in the producer's order.
fn field_walks(result: &AnalyzedFixture) -> Vec<Vec<String>> {
    struct Walks<'a> {
        interner: &'a radix_lexer::Interner,
        found: Vec<Vec<String>>,
    }
    impl HirVisitor for Walks<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let HirExpressionKind::ForFields { steps, .. } = &expr.kind {
                self.found.push(
                    steps
                        .iter()
                        .map(|step| self.interner.resolve(step.name).to_owned())
                        .collect(),
                );
            }
            walk_expr(self, expr);
        }
    }
    let hir: &HirModule = result.result.hir.as_ref().expect("hir");
    let mut walks = Walks {
        interner: &result.interner,
        found: Vec::new(),
    };
    walks.visit_program(hir);
    walks.found
}

fn find_id(result: &AnalyzedFixture, expected: DiagnosticId) -> bool {
    result
        .diagnostics
        .iter()
        .any(|err| err.is_error() && err.diagnostic_id == Some(expected))
}

#[test]
fn genus_walk_unrolls_in_source_order_skipping_static_fields() {
    let result = test_support::analyze_source_la(
        r#"
genus Persona {
    sit textus nomen
    sit signatus aetas
    fixum signatus SPECIES = 3
}

functio mostra(Persona p) → vacuum {
    itera ex p apud [clavis] sit valor {
        nota clavis, valor
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    assert_eq!(
        field_walks(&result),
        vec![vec!["nomen".to_owned(), "aetas".to_owned()]],
        "declaration order, static field skipped"
    );
}

#[test]
fn record_walk_unrolls_sorted_by_spelling() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(ratio<nomen: textus, aetas: signatus> r) → vacuum {
    itera ex r apud [clavis] sit valor {
        nota clavis, valor
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    assert_eq!(
        field_walks(&result),
        vec![vec!["aetas".to_owned(), "nomen".to_owned()]],
        "record order is sorted by spelling"
    );
}

#[test]
fn varia_field_walk_binder_is_refused_by_name() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(ratio<aetas: signatus> r) → vacuum {
    itera ex r apud [clavis] varia valor {
        tacet
    }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::ForLoopCampiBinderRequiresLet),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn two_apud_names_over_a_record_are_refused_by_name() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(ratio<aetas: signatus> r) → vacuum {
    itera ex r apud [primus, secundus] sit valor {
        tacet
    }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::ForLoopCampiRequiresSingleApud),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn heterogeneous_genus_fields_keep_their_types_with_user_chosen_binders() {
    use radix_hir::visit::walk_local;

    struct Steps {
        found: Vec<(radix_hir::DefId, Vec<radix_hir::HirFieldStep>)>,
    }
    impl HirVisitor for Steps {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let HirExpressionKind::ForFields {
                value_binding,
                steps,
                ..
            } = &expr.kind
            {
                self.found.push((*value_binding, steps.clone()));
            }
            walk_expr(self, expr);
        }
    }

    struct BodyFacts<'a> {
        value_binding: radix_hir::DefId,
        interner: &'a radix_lexer::Interner,
        read_types: Vec<crate::TypeId>,
        w_defs: Vec<radix_hir::DefId>,
    }
    impl HirVisitor for BodyFacts<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Path(def) if *def == self.value_binding) {
                if let Some(ty) = expr.ty {
                    self.read_types.push(ty);
                }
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
}

functio mostra(Mixtura p) → vacuum {
    itera ex p apud [k] sit v {
        sit signatus w ← 1
        nota k, v, w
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
    let mut finder = Steps { found: Vec::new() };
    finder.visit_program(hir);
    assert_eq!(finder.found.len(), 1);
    let (value_binding, steps) = &finder.found[0];
    assert_eq!(steps.len(), 3);
    let mut field_types = Vec::new();
    let mut local_defs = Vec::new();
    for step in steps {
        let mut facts = BodyFacts {
            value_binding: *value_binding,
            interner: &result.interner,
            read_types: Vec::new(),
            w_defs: Vec::new(),
        };
        facts.visit_block(&step.body);
        assert_eq!(
            facts.read_types.len(),
            1,
            "each step reads its value binder once"
        );
        field_types.push(facts.read_types[0]);
        assert_eq!(facts.w_defs.len(), 1, "each step has its freshened w local");
        local_defs.push(facts.w_defs[0]);
    }
    assert_ne!(field_types[0], field_types[1]);
    assert_ne!(field_types[0], field_types[2]);
    assert_ne!(field_types[1], field_types[2]);
    assert!(matches!(
        result.result.types.get(field_types[0]),
        radix_types::Type::Primitive(radix_types::Primitive::String)
    ));
    assert!(matches!(
        result.result.types.get(field_types[1]),
        radix_types::Type::Primitive(radix_types::Primitive::Signed)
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
fn nested_explicit_field_walk_unrolls_each_inner_walk() {
    let result = test_support::analyze_source_la(
        r#"
genus A {
    sit signatus first
    sit signatus second
}
genus B {
    sit signatus one
    sit signatus two
    sit signatus three
}
functio f(A a, B b) → vacuum {
    itera ex a apud [k] sit v {
        itera ex b apud [j] sit w {
            nota k, j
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
    let walks = field_walks(&result);
    assert_eq!(
        walks.len(),
        3,
        "one outer walk plus one inner walk per A field"
    );
    assert_eq!(walks[0].len(), 2, "the outer walk has |A| steps");
    assert!(
        walks[1..].iter().all(|steps| steps.len() == 3),
        "each inner walk has |B| steps"
    );
}

#[test]
fn lockstep_field_walk_is_refused_by_name() {
    let result = test_support::analyze_source_la(
        r#"
functio f(ratio<left: signatus> a, ratio<right: signatus> b) → vacuum {
    itera ex a cum b sit x cum y {
        tacet
    }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::ForLoopCampiLockstepUnsupported),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn non_indexed_non_record_field_walk_falls_back_to_indexed_refusal() {
    let result = test_support::analyze_source_la(
        r#"
functio f(sparsa<f32, [2, 3]> s) → vacuum {
    itera ex s apud [k] sit x {
        tacet
    }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::ForLoopApudRequiresIndexedIterable),
        "diagnostics: {:?}",
        result.result.diagnostics
    );

    // Unindexed iterables like sets take a rank-1 dense ordinal, never a field walk.
    let set_result = test_support::analyze_source_la(
        r#"
functio g(copia<signatus> s) → vacuum {
    itera ex s apud [k] sit x {
        tacet
    }
}
"#,
    );
    assert!(
        set_result.is_ok(),
        "diagnostics: {:?}",
        set_result.result.diagnostics
    );
    assert!(
        field_walks(&set_result).is_empty(),
        "set apud [k] must not unroll as a field walk"
    );
}

#[test]
fn private_genus_field_walk_is_read_checked() {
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

    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.namespace_exports = BTreeMap::from([(
        "arcae".to_owned(),
        BTreeMap::from([
            ("Arca".to_owned(), VisibilityTier::Public),
            ("fac".to_owned(), VisibilityTier::Public),
        ]),
    )]);
    config.file_interfaces = BTreeMap::from([("arcae".to_owned(), interface)]);
    config.namespace_seams = BTreeMap::from([("arcae".to_owned(), true)]);

    let outside = test_support::analyze_source_with_config_la(
        r#"
importa ex "./arcae" arcae

functio mostra(arcae.Arca a) → vacuum {
    itera ex a apud [clavis] sit valor {
        nota clavis
    }
}
"#,
        config,
    );
    assert!(
        find_id(&outside, DiagnosticId::MemberPrivateRead),
        "diagnostics: {:?}",
        outside.result.diagnostics
    );

    let same_module = test_support::analyze_source_la(
        r#"
genus Arca {
    @ privata
    sit signatus secretum
    sit signatus apertum

    functio mostra() → vacuum {
        itera ex ego apud [clavis] sit valor {
            nota clavis
        }
    }
}

functio mostra_free(Arca a) → vacuum {
    itera ex a apud [clavis] sit valor {
        nota clavis
    }
}
"#,
    );
    assert!(
        same_module.is_ok(),
        "same-module code may walk private fields: {:?}",
        same_module.result.diagnostics
    );
}

#[test]
fn unmatched_field_in_field_walk_match_emits_structured_diagnostic() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus nomen
    sit signatus quantitas
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus ut s { nota s }
        }
    }
}
"#,
    );
    let err = result
        .diagnostics
        .iter()
        .find(|diag| {
            diag.is_error()
                && diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopCampiFieldUnmatched)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected itera_campi_field_unmatched, got: {:?}",
                result.result.diagnostics
            )
        });
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM010");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "field" && arg.value == "quantitas"),
        "expected field=quantitas arg, got: {:?}",
        err.args
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "signatus"),
        "expected type=signatus arg, got: {:?}",
        err.args
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|diag| crate::semantic_spec(diag.kind).code == "SEM040"),
        "unmatched field should not also emit SEM040: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn remaining_arms_after_field_walk_pruning_run_sem040_exhaustiveness() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus ∪ signatus val
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus ut s { nota s }
            casu bivalens ut b { nota b }
        }
    }
}
"#,
    );
    let err = result
        .diagnostics
        .iter()
        .find(|diag| crate::semantic_spec(diag.kind).code == "SEM040")
        .unwrap_or_else(|| {
            panic!(
                "expected SEM040 on remaining arms, got: {:?}",
                result.result.diagnostics
            )
        });
    assert_eq!(
        err.diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::MissingUnionMembers)
    );
    assert!(
        !find_id(&result, DiagnosticId::MatchPatternNotInClosedSet),
        "impossible bivalens arm should have been skipped: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn impossible_arm_outside_field_walk_still_reports_closed_set_error() {
    let result = test_support::analyze_source_la(
        r#"
functio mostra(signatus n) → vacuum {
    discerne n {
        casu textus { tacet }
        casu _ { tacet }
    }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::MatchPatternNotInClosedSet),
        "expected discerne_pattern_not_in_closed_set outside field walk: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn heterogeneous_field_walk_with_type_switching_match_succeeds() {
    let result = test_support::analyze_source_la(
        r#"
discretio Color { Ruber, Caeruleus }

genus Mixtura {
    sit textus nomen
    sit signatus quantitas
    sit Color color
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus ut s { nota k, s }
            casu signatus ut n { nota k, n + 1 }
            casu Ruber { nota k, "ruber" }
            casu Caeruleus { nota k, "caeruleus" }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected heterogeneous field walk match to succeed: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn family_pattern_on_non_union_record_and_tensor_fields_succeeds() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit ratio<x: signatus> r
    sit tensor<f32, [2]> t
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu ratio ut rec { nota k, rec.x }
            casu tensor ut ten { nota k, ten.rank() }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected non-union record and tensor family arms to succeed: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn non_matching_family_arm_is_pruned_in_field_walk() {
    let result = test_support::analyze_source_la(
        r#"
genus ScalarOnly {
    sit signatus n
}

functio mostra(ScalarOnly s) → vacuum {
    itera ex s apud [k] sit v {
        discerne v {
            casu ratio ut rec { nota k, rec.x }
            casu signatus ut x { nota k, x }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected non-matching family arm to be pruned cleanly: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn partial_pruning_of_or_alternatives_in_field_walk() {
    let result = test_support::analyze_source_la(
        r#"
genus Mixtura {
    sit textus nomen
}

functio mostra(Mixtura m) → vacuum {
    itera ex m apud [k] sit v {
        discerne v {
            casu textus aut signatus { nota k }
        }
    }
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected Or pattern with one matching alternative to succeed: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn generic_field_walk_template_flagged_and_instantiated_for_two_record_shapes() {
    let result = test_support::analyze_source_la(
        r#"
functio summa<T>(T res) → signatus {
    varia signatus total ← 0
    itera ex res apud [k] sit v {
        discerne v {
            casu signatus ut n { total ← total + n }
            casu textus ut s { total ← total + 1 }
            ceterum {}
        }
    }
    redde total
}

incipit {
    sit ratio<a: signatus, b: textus> r1 ← ratio<a: signatus, b: textus> { a = 10, b = "x" }
    sit ratio<x: signatus, y: signatus, z: bivalens> r2 ← ratio<x: signatus, y: signatus, z: bivalens> { x = 3, y = 4, z = verum }
    sit ratio<a: signatus, b: textus> r3 ← ratio<a: signatus, b: textus> { a = 20, b = "y" }
    nota summa(r1)
    nota summa(r2)
    nota summa(r3)
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected generic field walk over two record shapes to succeed: {:?}",
        result.result.diagnostics
    );
    let hir = result.result.hir.as_ref().expect("hir");
    let templates: Vec<_> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) if func.field_walk_template => Some(item.def_id),
            _ => None,
        })
        .collect();
    assert_eq!(templates.len(), 1, "expected 1 field_walk_template");
    let instances: Vec<_> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) if func.field_walk_instance => {
                assert!(func.type_params.is_empty());
                Some(item.def_id)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        instances.len(),
        2,
        "expected 2 deduplicated concrete instances (r1/r3 share one, r2 gets one)"
    );
    let instance_names: std::collections::BTreeSet<String> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(func) if func.field_walk_instance => {
                Some(result.interner.resolve(func.name).to_owned())
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        instance_names.len(),
        2,
        "expected distinct mangled names for each concrete instance, got: {instance_names:?}"
    );
    for name in &instance_names {
        assert!(
            name.starts_with("summa__"),
            "expected mangled instance name to start with `summa__`, got: {name}"
        );
    }

    // Calls in `incipit` should be retargeted to the concrete instances, not the template.
    let template_id = templates[0];
    let mut called_defs = Vec::new();
    if let Some(entry) = &hir.entry {
        use radix_hir::visit::{HirVisitor, walk_expr};
        struct CallCollector<'a>(&'a mut Vec<radix_types::DefId>);
        impl HirVisitor for CallCollector<'_> {
            fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                if let HirExpressionKind::Call(callee, ..) = &expr.kind
                    && let HirExpressionKind::Path(def_id) = callee.kind
                {
                    self.0.push(def_id);
                }
                walk_expr(self, expr);
            }
        }
        CallCollector(&mut called_defs).visit_block(entry);
    }
    assert!(
        !called_defs.contains(&template_id),
        "expected calls in entry to be retargeted away from template"
    );
    for inst in &instances {
        assert!(
            called_defs.contains(inst),
            "expected entry to call instance {inst:?}"
        );
    }
}

#[test]
fn generic_field_walk_via_local_declared_as_type_param() {
    let result = test_support::analyze_source_la(
        r#"
functio summa<T>(T res) → signatus {
    sit T localis ← res
    varia signatus total ← 0
    itera ex localis apud [k] sit v {
        discerne v {
            casu signatus ut n { total ← total + n }
            ceterum {}
        }
    }
    redde total
}

incipit {
    sit ratio<a: signatus> r1 ← ratio<a: signatus> { a = 7 }
    nota summa(r1)
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected generic field walk via local declared as T to succeed: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn generic_field_walk_nested_template_calls_worklist() {
    let result = test_support::analyze_source_la(
        r#"
functio inner<U>(U u) → signatus {
    varia signatus n ← 0
    itera ex u apud [k] sit v {
        discerne v {
            casu signatus ut x { n ← n + x }
            ceterum {}
        }
    }
    redde n
}

functio outer<T>(T res) → signatus {
    varia signatus total ← 0
    itera ex res apud [k] sit v {
        discerne v {
            casu signatus ut x { total ← total + x }
            ceterum {}
        }
    }
    redde total + inner(res)
}

incipit {
    sit ratio<a: signatus, b: signatus> r ← ratio<a: signatus, b: signatus> { a = 2, b = 3 }
    nota outer(r)
}
"#,
    );
    assert!(
        result.is_ok(),
        "expected nested field-walk template calls to succeed: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn ordinary_generic_without_field_walk_stays_rigid() {
    let result = test_support::analyze_source_la(
        r#"
functio bad<T>(T x) → T {
    redde x + x
}
"#,
    );
    assert!(!result.is_ok(), "expected ordinary generic x + x to reject");
    assert!(
        result.result.diagnostics.iter().any(|diag| diag.is_error()
            && diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired)),
        "expected numeric_operands_required, got: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn unflagged_field_walk_over_type_param_reports_structure_unresolved() {
    let result = test_support::analyze_source_la(
        r#"
functio bad<T>(lista<T> xs) → vacuum {
    itera ex xs[0] apud [k] sit v {
        nota k
    }
}
"#,
    );
    assert!(
        !result.is_ok(),
        "expected unflagged walk over Type::Param to reject"
    );
    assert!(
        result.result.diagnostics.iter().any(|diag| diag.is_error()
            && diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::ForLoopCampiStructureUnresolved)),
        "expected itera_campi_structure_unresolved, got: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn template_call_without_concrete_witnesses_reports_template_call_unresolved() {
    let result = test_support::analyze_source_la(
        r#"
functio walk<T>(T res) → vacuum {
    itera ex res apud [k] sit v {
        nota k
    }
}

functio caller<U>(U u) → vacuum {
    walk(u)
}
"#,
    );
    assert!(
        !result.is_ok(),
        "expected template call with Type::Param witness to reject"
    );
    assert!(
        result.result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved)
        }),
        "expected itera_campi_template_call_unresolved, got: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn cross_package_template_call_instantiates_for_two_record_shapes() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceCallableParam,
        InterfaceFieldWalkTemplate, InterfaceParam, InterfaceTypeSnapshot,
    };
    use crate::{PassConfig, Primitive, SemanticParamMode};
    use radix_syntax::GenericParamKind;
    use std::collections::BTreeMap;

    let provider = test_support::analyze_source_la(
        r#"
functio count_fields<T>(T res) → signatus {
    varia signatus n ← 0
    itera ex res apud [k] sit v {
        n ← n + 1
    }
    redde n
}
"#,
    );
    assert!(
        provider.is_ok(),
        "provider diagnostics: {:?}",
        provider.result.diagnostics
    );
    let template_item = provider
        .result
        .hir
        .as_ref()
        .expect("provider hir")
        .items
        .iter()
        .find(|item| {
            matches!(
                &item.kind,
                radix_hir::HirItemKind::Function(func) if func.field_walk_template
            )
        })
        .expect("provider must flag count_fields as field_walk_template");
    let radix_hir::HirItemKind::Function(template_func) = &template_item.kind else {
        unreachable!();
    };
    let template = InterfaceFieldWalkTemplate::snapshot(
        template_func,
        &template_item.annotations,
        &provider.result.types,
        &provider.interner,
        &provider.result.resolver,
        None,
    )
    .expect("field_walk_template must snapshot");

    let mut iface = FileInterface::new();
    iface
        .field_walk_templates
        .insert("count_fields".to_owned(), Some(template));
    iface.insert(FileExport {
        name: "count_fields".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![InterfaceCallableParam {
                domain: None,
                domain_named: false,
                name: "T".to_owned(),
                kind: GenericParamKind::Type,
                constraint: crate::file_interface::InterfaceTypeParamConstraint::Any,
                default: None,
            }],
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Param("T".to_owned()),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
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

    let mut file_interfaces = BTreeMap::new();
    file_interfaces.insert("pkg".to_owned(), iface.clone());
    file_interfaces.insert("./pkg".to_owned(), iface);
    let mut config = PassConfig::for_checking();
    config.file_interfaces = file_interfaces.clone();

    let result = test_support::analyze_source_with_config_la(
        r#"
importa ex "./pkg" pkg

incipit {
    sit ratio<a: signatus> r1 ← ratio<a: signatus> { a = 1 }
    sit ratio<x: textus, y: bivalens> r2 ← ratio<x: textus, y: bivalens> { x = "hi", y = verum }
    sit signatus n1 ← pkg.count_fields(r1)
    sit signatus n2 ← pkg.count_fields(r2)
    nota n1, n2
}
"#,
        config,
    );
    assert!(
        result.is_ok(),
        "expected cross-package template calls to instantiate, got: {:?}",
        result.result.diagnostics
    );
    let instance_count = result
        .result
        .hir
        .as_ref()
        .expect("consumer hir")
        .items
        .iter()
        .filter(|item| {
            matches!(
                &item.kind,
                radix_hir::HirItemKind::Function(func) if func.field_walk_instance
            )
        })
        .count();
    assert_eq!(
        instance_count, 2,
        "expected 2 cross-package field_walk_instance functions"
    );

    let mut unresolved_config = PassConfig::for_checking();
    unresolved_config.file_interfaces = file_interfaces;
    let unresolved = test_support::analyze_source_with_config_la(
        r#"
importa ex "./pkg" pkg

functio caller<U>(U u) → signatus {
    redde pkg.count_fields(u)
}
"#,
        unresolved_config,
    );
    assert!(
        !unresolved.is_ok(),
        "expected cross-package call without concrete witnesses to reject"
    );
    assert!(
        unresolved.result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved)
        }),
        "expected itera_campi_template_call_unresolved, got: {:?}",
        unresolved.result.diagnostics
    );
}

#[test]
fn cross_package_template_call_without_body_reports_template_call_unresolved() {
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceCallableParam,
        InterfaceParam, InterfaceTypeSnapshot,
    };
    use crate::{PassConfig, Primitive, SemanticParamMode};
    use radix_syntax::GenericParamKind;
    use std::collections::BTreeMap;

    let mut iface = FileInterface::new();
    iface.field_walk_templates.insert("walk".to_owned(), None);
    iface.insert(FileExport {
        name: "walk".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: vec![InterfaceCallableParam {
                domain: None,
                domain_named: false,
                name: "T".to_owned(),
                kind: GenericParamKind::Type,
                constraint: crate::file_interface::InterfaceTypeParamConstraint::Any,
                default: None,
            }],
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![InterfaceParam {
                ty: InterfaceTypeSnapshot::Param("T".to_owned()),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Void)),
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

    let mut file_interfaces = BTreeMap::new();
    file_interfaces.insert("pkg".to_owned(), iface.clone());
    file_interfaces.insert("./pkg".to_owned(), iface);
    let mut config = PassConfig::for_checking();
    config.file_interfaces = file_interfaces;

    let result = test_support::analyze_source_with_config_la(
        r#"
importa ex "./pkg" pkg

incipit {
    sit ratio<a: signatus> r ← ratio<a: signatus> { a = 1 }
    pkg.walk(r)
}
"#,
        config,
    );
    assert!(
        !result.is_ok(),
        "expected cross-package template call to reject"
    );
    assert!(
        result.result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved)
        }),
        "expected itera_campi_template_call_unresolved, got: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn itera_campi_template_snapshot_rewrites_all_symbol_fields() {
    use crate::file_interface::InterfaceFieldWalkTemplate;
    use radix_hir::{
        DefId, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
        HirFunction, HirId, HirLiteral, HirLocal, HirLocalSize, HirMatchArm, HirNonNullKind,
        HirOptionalChainKind, HirPattern, HirReductionOp, HirStatement, HirStatementKind,
    };
    use radix_lexer::{Interner, Span, Symbol};

    let mut producer_interner = Interner::new();
    // Pre-populate producer interner so its Symbol IDs do NOT match a fresh consumer interner.
    let _pad_a = producer_interner.intern("pad_a");
    let _pad_b = producer_interner.intern("pad_b");
    let _pad_c = producer_interner.intern("pad_c");

    let sym_fn = producer_interner.intern("tmpl");
    let sym_param = producer_interner.intern("x");
    let sym_k = producer_interner.intern("k");
    let sym_v = producer_interner.intern("v");
    let sym_spec = producer_interner.intern("04d");
    let sym_hint = producer_interner.intern("hex");
    let sym_assign_hint = producer_interner.intern("trim");
    let sym_named_opt = producer_interner.intern("opt_arg");
    let sym_named_nn = producer_interner.intern("nn_arg");
    let sym_route = producer_interner.intern("/route");
    let sym_neg_float = producer_interner.intern("1.25");
    let sym_raw = producer_interner.intern("raw_element");
    let sym_conversion_mid = producer_interner.intern("converted_element");

    let mut types = crate::TypeTable::new();
    let num_ty = types.intern(crate::Type::Primitive(crate::Primitive::Int));
    let txt_ty = types.intern(crate::Type::Primitive(crate::Primitive::String));
    let vac_ty = types.intern(crate::Type::Primitive(crate::Primitive::Void));
    let span = Span::new(0, 0);

    let expr = |kind| HirExpression {
        id: HirId(0),
        kind,
        ty: Some(num_ty),
        span,
    };
    let pat_expr = expr(HirExpressionKind::Match {
        scrutinees: vec![expr(HirExpressionKind::Path(DefId(1)))],
        arms: vec![HirMatchArm {
            patterns: vec![HirPattern::NegatedLiteral(HirLiteral::FloatText {
                text: sym_neg_float,
                value: 1.25,
                atom: None,
            })],
            body: expr(HirExpressionKind::Empty),
            span,
        }],
        exhaustive: false,
    });
    let body = HirBlock {
        discipline: Default::default(),
        statements: vec![
            HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::Format {
                    value: Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    spec: sym_spec,
                })),
                span,
            },
            HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::Conversion {
                    source: Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    target: HirConversionTarget::Type(txt_ty),
                    params: vec![sym_hint],
                    recovery: None,
                    route: None,
                    implicit: None,
                })),
                span,
            },
            HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::ConversionAssign {
                    target: Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    source: Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    recovery: None,
                    params: vec![sym_assign_hint],
                })),
                span,
            },
            HirStatement {
                id: HirId(4),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::OptionalChain(
                    Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    HirOptionalChainKind::Call(vec![HirCallArg {
                        name: Some(sym_named_opt),
                        spread: false,
                        marker: None,
                        expr: expr(HirExpressionKind::Path(DefId(1))),
                        span,
                    }]),
                ))),
                span,
            },
            HirStatement {
                id: HirId(5),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::NonNull(
                    Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    HirNonNullKind::Call(vec![HirCallArg {
                        name: Some(sym_named_nn),
                        spread: false,
                        marker: None,
                        expr: expr(HirExpressionKind::Path(DefId(1))),
                        span,
                    }]),
                ))),
                span,
            },
            HirStatement {
                id: HirId(6),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::TypeCheck {
                    positive: true,
                    expr: Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    ty: num_ty,
                })),
                span,
            },
            HirStatement {
                id: HirId(7),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::Route {
                    route: sym_route,
                    opener: None,
                })),
                span,
            },
            HirStatement {
                id: HirId(8),
                kind: HirStatementKind::Expr(pat_expr),
                span,
            },
            HirStatement {
                id: HirId(9),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::ForFields {
                    source: Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    name_binding: DefId(2),
                    name_binding_name: sym_k,
                    value_binding: DefId(3),
                    value_binding_name: sym_v,
                    guard: None,
                    filter: None,
                    authored_body: Box::new(HirBlock {
                        discipline: Default::default(),
                        statements: Vec::new(),
                        expr: None,
                        end: None,
                        breakable: None,
                        span,
                    }),
                    steps: Vec::new(),
                })),
                span,
            },
            HirStatement {
                id: HirId(10),
                kind: HirStatementKind::Expr(expr(HirExpressionKind::Reduction {
                    op: HirReductionOp::Sum,
                    source: Box::new(expr(HirExpressionKind::Path(DefId(1)))),
                    lockstep: Vec::new(),
                    coordinates: Vec::new(),
                    walk_coordinates: Vec::new(),
                    group: None,
                    filum: None,
                    binding: Some((DefId(5), sym_conversion_mid)),
                    filter: None,
                    body: Some(HirBlock {
                        discipline: Default::default(),
                        statements: vec![HirStatement {
                            id: HirId(13),
                            kind: HirStatementKind::Return(Some(expr(HirExpressionKind::Path(
                                DefId(5),
                            )))),
                            span,
                        }],
                        expr: None,
                        end: None,
                        breakable: None,
                        span,
                    }),
                    identity: None,
                    mutable: false,
                    prelude: vec![HirStatement {
                        id: HirId(11),
                        kind: HirStatementKind::Local(HirLocal {
                            def_id: DefId(5),
                            name: sym_conversion_mid,
                            ty: Some(num_ty),
                            init: Some(expr(HirExpressionKind::Path(DefId(4)))),
                            mutable: false,
                            is_await: false,
                            runtime_provided: false,
                            await_store: None,
                            size: HirLocalSize::None,
                        }),
                        span,
                    }],
                    raw_binding: Some((DefId(4), sym_raw)),
                })),
                span,
            },
        ],
        expr: None,
        end: None,
        breakable: None,
        span,
    };

    let func = HirFunction {
        name: sym_fn,
        type_params: Vec::new(),
        params: vec![radix_hir::HirParam {
            def_id: DefId(1),
            name: sym_param,
            ty: num_ty,
            mode: radix_hir::HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        cli_args: None,
        ret_ty: Some(vac_ty),
        err_ty: None,
        body: Some(body),
        posture: radix_syntax::CallablePosture::default(),
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: true,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };

    let resolver = crate::Resolver::new();
    let template = InterfaceFieldWalkTemplate::snapshot(
        &func,
        &[],
        &types,
        &producer_interner,
        &resolver,
        None,
    )
    .expect("snapshot must succeed");

    // Import into a consumer interner with completely different pre-existing symbols.
    let mut consumer_interner = Interner::new();
    for i in 0..20 {
        consumer_interner.intern(&format!("consumer_noise_{i}"));
    }
    let consumer_resolver = crate::Resolver::new();
    let (imported, _) = template
        .import(&mut types, &mut consumer_interner, &consumer_resolver)
        .expect("import must succeed");

    let stmts = &imported.body.expect("body").statements;
    let resolve = |s: Symbol| consumer_interner.resolve(s);
    assert_eq!(resolve(imported.name), "tmpl");
    match &stmts[0].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::Format { spec, .. } => assert_eq!(resolve(*spec), "04d"),
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[1].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::Conversion { params, .. } => {
                assert_eq!(resolve(params[0]), "hex");
            }
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[2].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::ConversionAssign { params, .. } => {
                assert_eq!(resolve(params[0]), "trim");
            }
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[3].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::OptionalChain(_, HirOptionalChainKind::Call(args)) => {
                assert_eq!(resolve(args[0].name.expect("opt arg name")), "opt_arg");
            }
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[4].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::NonNull(_, HirNonNullKind::Call(args)) => {
                assert_eq!(resolve(args[0].name.expect("nn arg name")), "nn_arg");
            }
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[5].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::TypeCheck { positive, .. } => {
                assert!(*positive);
            }
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[6].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::Route { route, .. } => assert_eq!(resolve(*route), "/route"),
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[7].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::Match { arms, .. } => match &arms[0].patterns[0] {
                HirPattern::NegatedLiteral(HirLiteral::FloatText { text, .. }) => {
                    assert_eq!(resolve(*text), "1.25");
                }
                other => panic!("unexpected {other:?}"),
            },
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[8].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::ForFields {
                name_binding_name,
                value_binding_name,
                ..
            } => {
                assert_eq!(resolve(*name_binding_name), "k");
                assert_eq!(resolve(*value_binding_name), "v");
            }
            other => panic!("unexpected {other:?}"),
        },
        other => panic!("unexpected {other:?}"),
    }
    match &stmts[9].kind {
        HirStatementKind::Expr(e) => {
            let HirExpressionKind::Reduction {
                raw_binding,
                binding,
                prelude,
                ..
            } = &e.kind
            else {
                panic!("expected reduction prelude");
            };
            assert_eq!(resolve(raw_binding.unwrap().1), "raw_element");
            assert_eq!(resolve(binding.unwrap().1), "converted_element");
            let HirStatementKind::Local(local) = &prelude[0].kind else {
                panic!("expected prelude local");
            };
            assert_eq!(resolve(local.name), "converted_element");
            assert_eq!(local.def_id, DefId(5));
            assert!(matches!(
                local.init.as_ref().map(|init| &init.kind),
                Some(HirExpressionKind::Path(DefId(4)))
            ));
        }
        other => panic!("unexpected {other:?}"),
    }
}

mod reduction_prelude_freshen_test {
    use super::super::for_fields::freshen_defs;
    use super::super::*;
    use radix_hir::{HirLocalSize, HirReductionOp};

    #[test]
    fn reduction_prelude_freshens_raw_binding_and_paths() {
        let span = Span::default();
        let path = |id, def| HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Path(DefId(def)),
            ty: None,
            span,
        };
        let local = HirLocal {
            def_id: DefId(2),
            name: Symbol(2),
            ty: None,
            init: Some(path(2, 1)),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        };
        let reduction = HirExpression {
            id: HirId(0),
            ty: None,
            span,
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(path(1, 99)),
                lockstep: vec![],
                coordinates: vec![],
                walk_coordinates: vec![],
                group: None,
                filum: None,
                binding: Some((DefId(2), Symbol(2))),
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude: vec![HirStatement {
                    id: HirId(3),
                    span,
                    kind: HirStatementKind::Local(local),
                }],
                raw_binding: Some((DefId(1), Symbol(1))),
            },
        };
        let mut block = HirBlock::simple(vec![], Some(Box::new(reduction)), span);
        freshen_defs(&mut 100, &mut 100, &mut block);
        let HirExpressionKind::Reduction {
            raw_binding: Some((raw, _)),
            prelude,
            ..
        } = &block.expr.as_ref().unwrap().kind
        else {
            panic!()
        };
        let HirStatementKind::Local(local) = &prelude[0].kind else {
            panic!()
        };
        assert_ne!(*raw, DefId(1));
        assert!(
            matches!(local.init.as_ref().unwrap().kind, HirExpressionKind::Path(id) if id == *raw)
        );
        assert_ne!(local.def_id, DefId(2));
    }
}

mod reduction_prelude_remap_test {
    use crate::file_interface::{FileInterfaceError, InterfaceFieldWalkTemplate};
    use crate::{Primitive, Resolver, Type, TypeTable};
    use radix_hir::{
        DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirLocal,
        HirLocalSize, HirReductionOp, HirStatement, HirStatementKind,
    };
    use radix_lexer::{Interner, Span, Symbol};

    /// A raw → mid → binder prelude snapshots, imports and remaps every local
    /// def and name in order; an external reference stays refused.
    #[test]
    fn reduction_prelude_remap_collects_and_remaps_ordered_defs_and_names() {
        let mut producer = Interner::new();
        for pad in ["pad_a", "pad_b", "pad_c"] {
            producer.intern(pad);
        }
        let sym_fn = producer.intern("tmpl");
        let sym_param = producer.intern("x");
        let sym_raw = producer.intern("raw_element");
        let sym_mid = producer.intern("converted_mid");
        let sym_binder = producer.intern("reducta_binder");

        let mut types = TypeTable::new();
        let num_ty = types.intern(Type::Primitive(Primitive::Int));
        let span = Span::new(0, 0);
        let path = |def| HirExpression {
            id: HirId(0),
            kind: HirExpressionKind::Path(def),
            ty: None,
            span,
        };
        let local = |def, name, init| HirStatement {
            id: HirId(0),
            kind: HirStatementKind::Local(HirLocal {
                def_id: def,
                name,
                ty: None,
                init: Some(init),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span,
        };
        let reduction = |body_def: DefId| HirExpression {
            id: HirId(2),
            ty: None,
            span,
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(path(DefId(1))),
                lockstep: vec![],
                coordinates: vec![],
                walk_coordinates: vec![],
                group: None,
                filum: None,
                binding: Some((DefId(6), sym_binder)),
                filter: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(7),
                        kind: HirStatementKind::Return(Some(path(body_def))),
                        span,
                    }],
                    None,
                    span,
                )),
                identity: None,
                mutable: false,
                prelude: vec![
                    local(DefId(5), sym_mid, path(DefId(4))),
                    local(DefId(6), sym_binder, path(DefId(5))),
                ],
                raw_binding: Some((DefId(4), sym_raw)),
            },
        };
        let func = |body_def: DefId| HirFunction {
            name: sym_fn,
            type_params: Vec::new(),
            params: vec![radix_hir::HirParam {
                def_id: DefId(1),
                name: sym_param,
                ty: num_ty,
                mode: radix_hir::HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span,
            }],
            cli_args: None,
            ret_ty: Some(num_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(1),
                    span,
                    kind: HirStatementKind::Expr(reduction(body_def)),
                }],
                None,
                span,
            )),
            posture: radix_syntax::CallablePosture::default(),
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: true,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        };

        let resolver = Resolver::new();
        // External DefId(999) is nobody's local: the snapshot must refuse it.
        let external = InterfaceFieldWalkTemplate::snapshot(
            &func(DefId(999)),
            &[],
            &types,
            &producer,
            &resolver,
            None,
        );
        assert!(matches!(
            external,
            Err(FileInterfaceError::FieldWalkTemplateUnsupported)
        ));

        let template = InterfaceFieldWalkTemplate::snapshot(
            &func(DefId(6)),
            &[],
            &types,
            &producer,
            &resolver,
            None,
        )
        .expect("snapshot must collect the raw binder and every ordered prelude local");

        let mut consumer = Interner::new();
        for i in 0..12 {
            consumer.intern(&format!("consumer_noise_{i}"));
        }
        let mut consumer_types = TypeTable::new();
        let consumer_resolver = Resolver::new();
        let (imported, _) = template
            .import(&mut consumer_types, &mut consumer, &consumer_resolver)
            .expect("import must succeed");

        let resolve = |s: Symbol| consumer.resolve(s).to_owned();
        let stmts = &imported.body.as_ref().expect("body").statements;
        let HirStatementKind::Expr(reduction_stmt) = &stmts[0].kind else {
            panic!("expected the reduction statement");
        };
        let HirExpressionKind::Reduction {
            binding,
            raw_binding,
            prelude,
            ..
        } = &reduction_stmt.kind
        else {
            panic!("expected a reduction");
        };
        // Every def stayed function-local through the remap.
        assert_eq!(raw_binding.as_ref().expect("raw binder").0, DefId(4));
        assert_eq!(binding.as_ref().expect("authored binder").0, DefId(6));
        let locals: Vec<(DefId, String)> = prelude
            .iter()
            .map(|stmt| match &stmt.kind {
                HirStatementKind::Local(local) => (local.def_id, resolve(local.name)),
                other => panic!("expected prelude locals, got {other:?}"),
            })
            .collect();
        assert_eq!(
            locals,
            vec![
                (DefId(5), "converted_mid".to_owned()),
                (DefId(6), "reducta_binder".to_owned()),
            ]
        );
        assert_eq!(
            resolve(raw_binding.as_ref().expect("raw binder").1),
            "raw_element"
        );
        assert_eq!(
            resolve(binding.as_ref().expect("authored binder").1),
            "reducta_binder"
        );
    }
}
