//! Regression coverage for concrete generic-genus collection and classification.

use crate::test_support::{compile_c, emitted};
use radix_module::driver::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};

#[test]
fn collected_synthetic_ids_fit_the_sixteen_bit_genus_payload() {
    let source = crate::test_support::inline(
        "class Box<T> { mut T value }\nmain { let Box<int> value ← Box<int> { value = 1 } }",
    );
    let session = Session::new(Config::default().with_dev_locale_root());
    let analyzed = analyze_source(
        &session,
        "instance-id.fab",
        &source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract::default(),
        },
    )
    .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"));
    let instances = crate::instance::InstanceTable::collect(&analyzed.hir, &analyzed.types)
        .expect("one applied generic genus fits the instance ID window");
    for (id, _, _) in instances.iter() {
        assert!(id.0 <= 0xffff, "synthetic ID {} exceeds Elem payload", id.0);
    }
}

#[test]
fn two_generic_genus_applications_emit_distinct_structs() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n}\nmain {\n    let Box<int> number ← Box<int> { value = 4 }\n    let Box<string> text ← Box<string> { value = \"x\" }\n    print number.value\n    print text.value\n}",
    );
    assert!(code.contains("g_Box_0"), "{code}");
    assert!(code.contains("g_Box_1"), "{code}");
    assert!(code.contains("int64_t m_value;"), "{code}");
    assert!(code.contains("char *m_value;"), "{code}");
}

#[test]
fn repeated_application_and_alias_argument_reuse_one_struct() {
    let code = emitted(
        "type Count = int\nclass Box<T> {\n    mut T value\n}\nmain {\n    let Box<int> first ← Box<int> { value = 1 }\n    let Box<int> second ← Box<int> { value = 2 }\n    let Box<Count> third ← Box<Count> { value = 3 }\n    print first.value, second.value, third.value\n}",
    );
    assert_eq!(code.matches("typedef struct g_Box_").count(), 1, "{code}");
}

#[test]
fn a_generic_genus_method_is_emitted_once_per_instance() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n    fn get() → T { return self.value }\n    fn set(T next) → void { self.value ← next }\n}\nmain {\n    mut Box<int> number ← Box<int> { value = 4 }\n    mut Box<string> text ← Box<string> { value = \"x\" }\n    number.set(7)\n    text.set(\"y\")\n    print number.get()\n    print text.get()\n}",
    );
    // Two instances keep distinct symbols for the same declared method.
    assert!(code.contains("g_Box_0_get"), "{code}");
    assert!(code.contains("g_Box_1_get"), "{code}");
    assert!(code.contains("g_Box_0_set"), "{code}");
    assert!(code.contains("g_Box_1_set"), "{code}");
}

#[test]
fn a_generic_genus_method_parameter_and_result_follow_the_instance() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n    fn get() → T { return self.value }\n    fn set(T next) → void { self.value ← next }\n}\nmain {\n    mut Box<int> number ← Box<int> { value = 4 }\n    mut Box<string> text ← Box<string> { value = \"x\" }\n    print number.get()\n    print text.get()\n}",
    );
    // The setter's parameter and the getter's result are the instance's own class.
    assert!(
        code.contains("g_Box_0_set(faber_arena *faber_a, g_Box_0 *faber_self, int64_t p_next)"),
        "{code}"
    );
    assert!(
        code.contains("g_Box_1_set(faber_arena *faber_a, g_Box_1 *faber_self, const char *p_next)"),
        "{code}"
    );
}

#[test]
fn a_nested_application_lays_out_its_argument_instance() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n}\nmain {\n    let Box<Box<int>> outer ← Box<Box<int>> { value = Box<int> { value = 5 } }\n    print outer.value.value\n}",
    );
    // The argument application is laid out first, then the application over it.
    assert!(code.contains("typedef struct g_Box_0 g_Box_0;"), "{code}");
    assert!(code.contains("typedef struct g_Box_1 g_Box_1;"), "{code}");
    // The outer layout stores a pointer to the argument's own instance layout.
    assert!(
        code.contains("struct g_Box_1 {\n    g_Box_0 *m_value;"),
        "{code}"
    );
}

#[test]
fn a_nested_instance_field_write_copies_through_the_argument_instance() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n}\nmain {\n    mut Box<Box<int>> outer ← Box<Box<int>> { value = Box<int> { value = 5 } }\n    outer.value ← Box<int> { value = 7 }\n    print outer.value.value\n}",
    );
    assert!(code.contains("typedef struct g_Box_0 g_Box_0;"), "{code}");
    assert!(code.contains("typedef struct g_Box_1 g_Box_1;"), "{code}");
}

#[test]
fn an_unrecorded_nested_application_keeps_its_named_refusal() {
    let result = compile_c(
        "nested-application.fab",
        "+++ toml\nlocale = \"en\"\n+++ faber\nclass Pair<A, B> {\n    let A a\n    let B b\n    fn flip() → Pair<B, A> { return Pair<B, A> { a = self.b, b = self.a } }\n}\nmain {\n    let Pair<int, string> pair ← Pair<int, string> { a = 1, b = \"x\" }\n    print pair.a\n}\n",
    );
    assert!(result.output.is_none());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|d| d.code == Some("CODEGEN001"))
        .unwrap_or_else(|| panic!("{:?}", result.diagnostics));
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "generic genus application"),
        "{:?}",
        diagnostic.args
    );
}

#[test]
fn an_unapplied_generic_genus_is_not_collected() {
    let code = emitted("class Box<T> {\n    mut T value\n}\nmain { print 1 }");
    assert!(!code.contains("g_Box"), "{code}");
}

#[test]
fn a_list_of_an_applied_genus_uses_its_synthetic_identity() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n}\nmain {\n    let Box<int> value ← Box<int> { value = 9 }\n    let list<Box<int>> values ← [value]\n    print values[0]!.value\n}",
    );
    assert!(
        code.contains("FABER_LIST_FAMILY(g_Box_0, faber_elem_g_Box_0, NULL)"),
        "{code}"
    );
    assert!(code.contains("faber_list_g_Box_0"), "{code}");
}

#[test]
fn a_generic_function_over_an_instance_is_emitted_once_per_argument_list() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n}\nfn valor<T>(Box<T> b) → T { return b.value }\nmain {\n    let Box<int> number ← Box<int> { value = 7 }\n    let Box<string> word ← Box<string> { value = \"seven\" }\n    print valor<int>(number)\n    print valor<string>(word)\n}",
    );
    // Each concrete argument list gets its own copy, with the instance's own
    // layout as the parameter's carrier.
    assert!(
        code.contains("f_valor(faber_arena *faber_a, g_Box_0 *p_b)"),
        "{code}"
    );
    assert!(
        code.contains("f_valor_1(faber_arena *faber_a, g_Box_1 *p_b)"),
        "{code}"
    );
    // The copies read the field of the layout their substitution named.
    assert!(code.contains("return (p_b)->m_value;"), "{code}");
}

#[test]
fn repeated_generic_function_calls_reuse_one_copy() {
    let code = emitted(
        "class Box<T> {\n    mut T value\n}\nfn valor<T>(Box<T> b) → T { return b.value }\nmain {\n    let Box<int> first ← Box<int> { value = 1 }\n    let Box<int> second ← Box<int> { value = 2 }\n    print valor<int>(first)\n    print valor<int>(second)\n}",
    );
    // One prototype and one definition for the shared argument list.
    assert_eq!(code.matches("f_valor(faber_arena").count(), 2, "{code}");
    assert_eq!(code.matches("f_valor(faber_a").count(), 4, "{code}");
}

#[test]
fn a_defaulted_type_parameter_keeps_its_named_refusal() {
    let result = compile_c(
        "generic-function-default.fab",
        "+++ toml\nlocale = \"en\"\n+++ faber\nclass Box<T> {\n    mut T value\n}\nfn valor<T = int>(Box<T> b) → T { return b.value }\nmain {\n    let Box<int> number ← Box<int> { value = 7 }\n    print valor<int>(number)\n}\n",
    );
    assert!(result.output.is_none());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|d| d.code == Some("CODEGEN001"))
        .unwrap_or_else(|| panic!("{:?}", result.diagnostics));
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "generic or propagating call"),
        "{:?}",
        diagnostic.args
    );
}
