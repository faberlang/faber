#![cfg(feature = "private-tests")]
//! `sink ⇇ item` sink-into: the lowering and typing rules 3, 5 and 8.
//!
//! `⇇` is the operator form of `sink.sink(item)`. It dies on a failed write
//! where the method call reports, and it writes exactly the item it is given.
//! Each rule below has a positive fixture and negative fixtures asserting the
//! diagnostic kind and issue (never prose).
//!
//! - R3 the item is exactly the sink's `T`, with no implicit conversion
//! - R5 the statement has no value: it cannot initialize or assign a binding
//! - R8 the left operand conforms to the sinking contract; lists, bounded lists
//!   and sets sink their elements, while tensors/vectors/matrices are not sinks
//!   (`⇇` stays the tensor write)
//!
//! Rules 6 (the access rules) and 7 (no chains) live with their own units.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn assert_accepts(source: &str) {
    let result = analyze_en(source);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(super::super::error::SemanticError::is_error),
        "expected no error, got: {:?}",
        result.diagnostics
    );
}

fn assert_rejects(source: &str, kind: SemanticErrorKind, expected: DiagnosticId) {
    let result = analyze_en(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.kind == kind && d.diagnostic_id == Some(expected)),
        "expected {kind:?} {expected:?}, got: {:?}",
        result.diagnostics
    );
}

/// The sinking contract as norma declares it, plus one conforming class.
const SINKING: &str = r#"@ radix contract "sinking"
interface Sink<T> {
    fn sink(T item) → void ⇥ Oops
    fn flush() → void ⇥ Oops
}

union Oops {
    Broken { string path }
}

class Box implements Sink<string> {
    mut list<string> items = empty

    fn sink(string item) → void ⇥ Oops {
        self.items.append(item)
    }

    fn flush() → void ⇥ Oops {
    }
}

"#;

fn with_sinking(body: &str) -> String {
    format!("{SINKING}{body}")
}

// =============================================================================
// Accepted shapes
// =============================================================================

#[test]
fn sink_operator_corpus_handlers_typecheck() {
    for case in [
        include_str!(
            "../../../../corpus/behavior/sink-into/operator-failure-bypasses-catch/main.fab"
        ),
        include_str!(
            "../../../../corpus/behavior/sink-into/operand-failure-reaches-catch/main.fab"
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let source = source.split_once("+++ text stdout").unwrap().0;
        assert_accepts(source);
    }
}

#[test]
fn a_conforming_class_takes_the_operator_form() {
    assert_accepts(&with_sinking(
        r#"fn write(mut Box sink) → void {
    sink ⇇ "x"
}
main {}"#,
    ));
}

#[test]
fn a_parameter_bounded_by_the_sinking_contract_takes_the_operator_form() {
    assert_accepts(&with_sinking(
        r"fn feed<T implements Sink<T>>(mut T sink, T item) → void {
    sink ⇇ item
}
main {}",
    ));
}

// =============================================================================
// R3 exact item type, no implicit conversion
// =============================================================================

#[test]
fn rule3_an_int_item_into_a_string_sink_is_rejected() {
    assert_rejects(
        &with_sinking(
            r"fn write(mut Box sink) → void {
    sink ⇇ 1
}
main {}",
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::SinkIntoItemTypeMismatch,
    );
}

#[test]
fn rule3_a_wider_item_is_not_converted() {
    assert_rejects(
        &with_sinking(
            r"fn write(mut Box sink, f64 n) → void {
    sink ⇇ n
}
main {}",
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::SinkIntoItemTypeMismatch,
    );
}

// =============================================================================
// R5 the statement has no value
// =============================================================================

#[test]
fn rule5_a_sink_into_is_not_a_value_to_initialize_with() {
    assert_rejects(
        &with_sinking(
            r#"fn write(mut Box sink) → void {
    let signed v ← sink ⇇ "x"
}
main {}"#,
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::CopyIntoValueUsed,
    );
}

// =============================================================================
// R8 the left operand is a Sink<T>
// =============================================================================

#[test]
fn rule8_a_tensor_target_rejects_a_non_tensor_item_as_a_copy() {
    assert_rejects(
        &with_sinking(
            r#"fn write(mut tf32[2, 2] grid) → void {
    grid ⇇ "x"
}
main {}"#,
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

#[test]
fn rule8_an_int_receiver_is_not_a_sink() {
    assert_rejects(
        &with_sinking(
            r#"fn write(signed x) → void {
    x ⇇ "x"
}
main {}"#,
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

// A `list<T>` receiver is neither `Sink<T>` nor writable tensor storage, so `⇇`
// rejects the `(value, target)` pair as `into_pair_undefined` rather than
// `sink_into_item_type_mismatch`.
#[test]
fn rule8_a_list_receiver_rejects_a_wider_item() {
    assert_rejects(
        &with_sinking(
            r"fn write(mut list<string> xs) → void {
    xs ⇇ 1
}
main {}",
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

#[test]
fn read_only_list_and_ref_view_targets_are_rejected_by_the_operator() {
    assert_rejects(
        r#"main {
    let list<string> target ← empty
    target ⇇ "text"
}"#,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver,
    );
    assert_rejects(
        r#"fn send(ref list<string> target) → void {
    target ⇇ "text"
}
main {}"#,
        SemanticErrorKind::AssignToImmutableBorrow,
        DiagnosticId::MutatingReceiverThroughRef,
    );
}

// =============================================================================
// R6 `const` is deep: a sink reached through a `let` name is refused
// =============================================================================

#[test]
fn rule6_a_sink_reached_through_a_let_name_is_rejected() {
    assert_rejects(
        &with_sinking(
            r#"main {
    let Box sink ← Box { items = [] }
    sink ⇇ "x"
}"#,
        ),
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver,
    );
}

#[test]
fn rule6_a_mut_local_is_writable() {
    assert_accepts(&with_sinking(
        r#"main {
    mut Box sink ← Box { items = [] }
    sink ⇇ "x"
}"#,
    ));
}

// =============================================================================
// The var lint counts a sink write as the mutation: a `mut` local written only
// through `⇇` or `.sink` draws no `unnecessary_varia` warning (WARN013).
// =============================================================================

#[test]
fn a_mut_list_written_only_through_the_operator_is_not_an_unneeded_mut() {
    let fixture = analyze_en(
        r#"main {
    mut list<string> xs ← []
    xs ⇇ "x"
}"#,
    );
    assert!(
        !fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnnecessaryMut013)),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn a_mut_list_written_only_through_the_method_is_not_an_unneeded_mut() {
    let fixture = analyze_en(
        r#"main {
    mut list<string> xs ← []
    xs.sink("x")
}"#,
    );
    assert!(
        !fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnnecessaryMut013)),
        "{:?}",
        fixture.diagnostics
    );
}

#[test]
fn a_mut_sink_written_only_through_the_operator_is_not_an_unneeded_mut() {
    let fixture = analyze_en(&with_sinking(
        r#"main {
    mut Box sink ← Box { items = [] }
    sink ⇇ "x"
}"#,
    ));
    assert!(
        !fixture
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnnecessaryMut013)),
        "{:?}",
        fixture.diagnostics
    );
}

// =============================================================================
// R7 no `⇇` into a collection the enclosing loop iterates
// =============================================================================

#[test]
fn rule7_a_sink_into_inside_a_loop_over_the_same_name_is_rejected() {
    assert_rejects(
        &with_sinking(
            r#"main {
    mut list<string> xs ← ["a"]
    for from xs let x {
        xs ⇇ x
    }
}"#,
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::LoopCollectionShapeChange,
    );
}
