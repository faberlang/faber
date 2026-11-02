//! Type-level constants (`const T X = e`): a genus member that belongs to
//! the type, read through the type name, never stored on an instance.

use crate::test_support::emitted;
use radix_codegen_shared::Codegen;
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirItemKind};
use radix_module::driver::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};

#[test]
fn a_type_level_constant_reads_through_the_type() {
    let code = emitted(
        "class Tab {\n    const int LIMIT = 3\n    const int TWICE = 3 * 2\n}\nmain {\n    print Tab.LIMIT\n    print Tab.TWICE\n}",
    );
    assert!(
        code.contains("static const int64_t k_Tab_LIMIT __attribute__((unused)) = INT64_C(3);"),
        "{code}"
    );
    assert!(
        code.contains("static const int64_t k_Tab_TWICE __attribute__((unused)) = INT64_C(6);"),
        "{code}"
    );
    assert!(code.contains("k_Tab_LIMIT"), "{code}");
    assert!(code.contains("k_Tab_TWICE"), "{code}");
}

#[test]
fn a_text_type_level_constant_reads_through_the_type() {
    let code = emitted(
        "class Color {\n    const string RUBER = \"#ff0000\"\n}\nmain {\n    print Color.RUBER\n}",
    );
    assert!(
        code.contains(
            "static const char *const k_Color_RUBER __attribute__((unused)) = \"#ff0000\";"
        ),
        "{code}"
    );
}

#[test]
fn runtime_constants_initialize_in_dependency_order_across_items() {
    let source = "class Alpha {\n    const list<int> FIRST = Alpha.SECOND\n    const list<int> SECOND = Beta.VALUE\n}\nclass Beta {\n    const list<int> VALUE = [7]\n}\nmain {\n    print Alpha.FIRST\n}";
    let result = crate::test_support::compile_c("case.fab", &crate::test_support::inline(source));
    let code = match result.output {
        Some(radix_module::Output::C(output)) => output.code,
        _ => panic!("expected C output, got {:?}", result.diagnostics),
    };
    let beta = code.find("k_Beta_VALUE = faber_list_i64_of").unwrap();
    let alpha_second = code.find("k_Alpha_SECOND = k_Beta_VALUE").unwrap();
    let alpha_first = code.find("k_Alpha_FIRST = k_Alpha_SECOND").unwrap();
    assert!(beta < alpha_second && alpha_second < alpha_first, "{code}");
}

#[test]
fn a_module_initializer_waits_for_a_class_constant_dependency() {
    let source = "class Alpha {\n    const list<int> VALUE = [7]\n}\nconst list<int> MODULE = [1]\nmain {\n    print MODULE\n}";
    let session = Session::new(Config::default().with_dev_locale_root());
    let mut analyzed = analyze_source(
        &session,
        "case.fab",
        &crate::test_support::inline(source),
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract::default(),
        },
    )
    .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"));
    let (genus_id, field_name) = analyzed
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Struct(genus) => Some((item.def_id, genus.fields[0].name)),
            _ => None,
        })
        .expect("class constant");
    let module = analyzed
        .hir
        .items
        .iter_mut()
        .find_map(|item| match &mut item.kind {
            HirItemKind::Constant(constant) => Some(constant),
            _ => None,
        })
        .expect("module constant");
    let base = HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Path(genus_id),
        ty: None,
        span: module.value.span,
    };
    module.value.kind = HirExpressionKind::Field(Box::new(base), field_name);

    let codegen = crate::CCodegen::new(&analyzed.hir, &analyzed.interner);
    let code = codegen
        .generate(&analyzed.hir, &analyzed.types, &analyzed.interner)
        .expect("C emission");
    let class_init = code.code.find("k_Alpha_VALUE = faber_list_i64_of").unwrap();
    let module_init = code.code.find("k_MODULE = k_Alpha_VALUE").unwrap();
    assert!(class_init < module_init, "{}", code.code);
}

#[test]
fn module_constants_initialize_in_dependency_order() {
    let code = emitted(
        "const list<int> FIRST = SECOND\nconst list<int> SECOND = [9]\nmain {\n    print FIRST\n}",
    );
    let second = code.find("k_SECOND = faber_list_i64_of").unwrap();
    let first = code.find("k_FIRST = k_SECOND").unwrap();
    assert!(second < first, "{code}");
}

#[test]
fn a_cycle_in_runtime_class_constants_is_named_and_rejected() {
    let source = "class Cycle {\n    const list<int> FIRST = Cycle.SECOND\n    const list<int> SECOND = Cycle.FIRST\n}\nmain {\n    print Cycle.FIRST\n}";
    let result = crate::test_support::compile_c("case.fab", &crate::test_support::inline(source));
    assert!(result.output.is_none(), "cycle must not emit a program");
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == Some("CODEGEN001"))
        .expect("named cycle codegen diagnostic");
    let arg = |name: &str| {
        diagnostic
            .args
            .iter()
            .find(|argument| argument.name == name)
            .map(|argument| argument.value.as_str())
            .unwrap_or_else(|| panic!("missing {name} diagnostic argument"))
    };
    assert_eq!(arg("issue"), "c_constant_initialization_cycle");
    assert_eq!(arg("target"), "c");
    assert!(arg("cycle").contains("Cycle.FIRST"));
    assert!(arg("cycle").contains("Cycle.SECOND"));
}

#[test]
fn a_type_level_constant_is_not_an_instance_member() {
    let code = emitted(
        "class Tab {\n    const int LIMIT = 3\n    mut int w = 1\n}\nmain {\n    mut Tab t ← { w = 4 }\n    print t.w, Tab.LIMIT\n}",
    );
    assert!(!code.contains("m_LIMIT"), "{code}");
    assert!(code.contains("m_w"), "{code}");
}
