//! Regression tests for the C target's explicit refusal of `--with-tests` and test functions.

use crate::CCodegen;
use crate::document::EmitError;
use crate::error::UNSUPPORTED_ISSUE;
use crate::instance::InstanceTable;
use crate::protocol::{EXIT_TARGET_REFUSAL, Refusal, TEST_EMISSION_VERSION, capabilities_json};
use radix_codegen_shared::Codegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBlock, HirFunction, HirId, HirItem, HirItemKind, HirModule, HirTestMetadata,
};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeTable};
use std::process::ExitCode;

fn test_module(names: &mut radix_lexer::Interner, types: &TypeTable) -> (HirModule, HirFunction) {
    let fn_name = names.intern("case_adds");
    let display_name = names.intern("adds numbers");
    let void = types.primitive(Primitive::Void);
    let function = HirFunction {
        name: fn_name,
        type_params: vec![],
        params: vec![],
        cli_args: None,
        ret_ty: Some(void),
        err_ty: None,
        body: Some(HirBlock::simple(vec![], None, Span::new(0, 0))),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: Some(HirTestMetadata {
            name: display_name,
            suite_path: vec![],
            modifiers: vec![],
            case_body: None,
            is_async: false,
            hook_bodies: vec![],
            span: Span::new(0, 0),
        }),
        field_walk_template: false,
        field_walk_instance: false,
    };
    let module = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(1),
            annotations: vec![],
            kind: HirItemKind::Function(Box::new(function.clone())),
            span: Span::new(0, 0),
        }],
        entry: Some(HirBlock::simple(vec![], None, Span::new(0, 0))),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    (module, function)
}

#[test]
fn capabilities_explicitly_disable_test_emission() {
    let value: serde_json::Value = serde_json::from_str(&capabilities_json()).unwrap();
    let test_emission = value["test_emission"].as_object().unwrap();
    assert_eq!(test_emission.len(), 2, "{test_emission:?}");
    assert_eq!(test_emission["version"], TEST_EMISSION_VERSION);
    assert_eq!(test_emission["supported"], false);
}

#[test]
fn direct_test_function_signature_refuses_with_named_not_yet() {
    let mut names = radix_lexer::Interner::new();
    let types = TypeTable::new();
    let (module, function) = test_module(&mut names, &types);
    let instances = InstanceTable::collect(&module, &types).unwrap();
    let codegen = CCodegen::new(&module, &names);
    let mut emitter = codegen.build_emitter(&module, &types, &instances, false);

    let err = emitter
        .signature(DefId(1), DefId(1), &function, None, None, false, false)
        .expect_err("test function signature must be refused");
    assert_eq!(err.message, "unsupported on target c: test function");
    let arg = |name: &str| {
        err.args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str())
    };
    let expected_issue = radix_codegen_shared::not_yet_issue(UNSUPPORTED_ISSUE);
    assert_eq!(arg("issue"), Some(expected_issue.as_str()));
    assert_eq!(arg("construct"), Some("test function"));
    assert_eq!(arg("target"), Some("c"));

    let (refusal, status) = Refusal::from_emit_error(&EmitError::Codegen(err));
    assert_eq!(status, ExitCode::from(EXIT_TARGET_REFUSAL));
    assert_eq!(refusal.kind, "refusal");
    assert_eq!(refusal.category, "not_yet");
    assert_eq!(refusal.target, "c");
    assert_eq!(refusal.issue, expected_issue);
    assert_eq!(refusal.message, "unsupported on target c: test function");
}

#[test]
fn flag_off_emission_skips_test_function_and_emits_main() {
    let mut names = radix_lexer::Interner::new();
    let types = TypeTable::new();
    let (module, _) = test_module(&mut names, &types);
    let codegen = CCodegen::new(&module, &names);
    let output = codegen.generate(&module, &types, &names).unwrap();
    assert!(output.code.contains("int main(void)"), "{}", output.code);
    assert!(!output.code.contains("case_adds"), "{}", output.code);
}
