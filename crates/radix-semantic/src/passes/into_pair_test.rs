//! Target-directed resolution and structured pair diagnostics for `⇇`.

use crate::SemanticErrorKind;
use crate::test_support::analyze_source_with_config;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};

fn analyze_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn assert_pair_error(source: &str) {
    let result = analyze_en(source);
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.kind == SemanticErrorKind::OperandTypesInvalid
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::IntoPairUndefined)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected SEM011:into_pair_undefined, got {:?}",
                result.diagnostics
            )
        });
    for name in ["target", "value"] {
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == name && !arg.value.is_empty()),
            "missing displayed {name} type: {:?}",
            diagnostic.args
        );
    }
}

#[test]
fn undefined_scalar_matrix_and_list_pairs_name_both_types() {
    assert_pair_error("fn send(signed target) → void { target ⇇ \"text\" }\nmain {}");
    assert_pair_error(
        "fn send(mut matrix<f32, [2, 2]> target, tf32[2, 2] value) → void { target ⇇ value }\nmain {}",
    );
    assert_pair_error(
        "fn send(mut list<string> target, list<string> value) → void { target ⇇ value }\nmain {}",
    );
}

#[test]
fn tensor_target_non_tensor_values_name_both_types() {
    for source in [
        "fn send(mut tf32[2] target, signed value) → void { target ⇇ value }\nmain {}",
        "fn send(mut tf32[2] target, string value) → void { target ⇇ value }\nmain {}",
        "fn send(mut tf32[2] target, vector<f32, size 2> value) → void { target ⇇ value }\nmain {}",
    ] {
        assert_pair_error(source);
    }
}

#[derive(Default)]
struct IntoKinds(Vec<&'static str>);

impl HirVisitor for IntoKinds {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match expr.kind {
            HirExpressionKind::SinkInto { .. } => self.0.push("sink"),
            HirExpressionKind::CopyInto { .. } => self.0.push("copy"),
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn into_kinds(hir: &HirModule) -> Vec<&'static str> {
    let mut visitor = IntoKinds::default();
    walk_program(&mut visitor, hir);
    visitor.0
}

fn assert_sink_rewrite(source: &str) {
    let result = analyze_en(source);
    assert!(result.success(), "{:?}", result.result.diagnostics);
    assert_eq!(
        into_kinds(result.result.hir.as_ref().expect("HIR")),
        ["sink"]
    );
}

#[test]
fn sink_rewrite_in_a_value_position_keeps_the_value_used_diagnostic() {
    let result = analyze_en(
        "fn send(mut list<string> target, list<string> value) → void { let signed x ← target ⇇ value }\nmain {}",
    );
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.kind == SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::CopyIntoValueUsed)
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn fieldless_module_sink_constant_accepts_operator_and_method_forms() {
    let result = analyze_en(
        r#"@ radix contract "sinking"
interface Sink<T> {
    fn sink(T item) → void ⇥ Oops
    fn flush() → void ⇥ Oops
}
union Oops { Broken { string path } }
class Output implements Sink<string> {
    fn sink(string item) → void ⇥ Oops {}
    fn flush() → void ⇥ Oops {}
}
const Output OUT = Output {}
main {
    OUT ⇇ "hi"
    OUT.sink("hi")
}"#,
    );
    assert!(result.success(), "{:?}", result.result.diagnostics);
}

#[test]
fn set_bounded_ranged_generic_and_open_send_targets_rewrite_to_sink() {
    for source in [
        "fn send(mut set<string> target) → void { target ⇇ \"text\" }\nmain {}",
        "fn send(mut list<string, size 4> target) → void { target ⇇ \"text\" }\nmain {}",
        "fn send(mut list<string, size 1 ‥ 4> target) → void { target ⇇ \"text\" }\nmain {}",
        "@ radix contract \"sinking\"\ninterface Sink<T> {\n    fn sink(T item) → void ⇥ Oops\n    fn flush() → void ⇥ Oops\n}\nunion Oops { Broken { string path } }\nfn feed<T implements Sink<T>>(mut T target, T item) → void { target ⇇ item }\nmain {}",
    ] {
        assert_sink_rewrite(source);
    }

    let source = "main {\n    let channel s ← call 'runtime:echo' (\"salve\")\n    let send<string> output ← s.send<string>()\n    output ⇇ \"ping\"\n    let status done ← output.finish()\n}";
    assert_sink_rewrite(source);
}

#[test]
fn immutable_list_sink_target_uses_the_method_receiver_diagnostic() {
    let result =
        analyze_en("main {\n    let list<string> target ← empty\n    target ⇇ \"text\"\n}");
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && diagnostic.kind == SemanticErrorKind::ImmutableAssignment
                && diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver)
        }),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn aggregate_target_rewrites_to_sink_while_tensor_target_keeps_copy() {
    let aggregate =
        analyze_en("fn send(mut list<string> target) → void { target ⇇ \"text\" }\nmain {}");
    assert!(aggregate.success(), "{:?}", aggregate.result.diagnostics);
    assert_eq!(
        into_kinds(aggregate.result.hir.as_ref().expect("HIR")),
        ["sink"]
    );

    let field = analyze_en(
        r#"@ radix contract "sinking"
interface Sink<T> {
    fn sink(T item) → void ⇥ Oops
    fn flush() → void ⇥ Oops
}
union Oops { Broken { string path } }
class Box implements Sink<string> {
    mut list<string> items = empty
    fn sink(string item) → void ⇥ Oops { self.items.append(item) }
    fn flush() → void ⇥ Oops {}
}
class Holder { mut Box output }
fn send(mut Holder holder) → void { holder.output ⇇ "text" }
main {}"#,
    );
    assert!(field.success(), "{:?}", field.result.diagnostics);
    assert_eq!(
        into_kinds(field.result.hir.as_ref().expect("HIR")),
        ["sink"]
    );

    let tensor =
        analyze_en("fn send(mut tf32[2] target, tf32[2] value) → void { target ⇇ value }\nmain {}");
    assert!(tensor.success(), "{:?}", tensor.result.diagnostics);
    assert_eq!(
        into_kinds(tensor.result.hir.as_ref().expect("HIR")),
        ["copy"]
    );
}
