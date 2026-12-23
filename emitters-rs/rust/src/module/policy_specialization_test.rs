use super::*;

#[test]
fn specialized_nominal_without_policy_arguments_is_refused() {
    let hir = radix_hir::HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = radix_lexer::Interner::new();
    let codegen = RustCodegen::new(&hir, &interner);
    let args = [radix_types::AppliedArg::Type(radix_types::TypeId(0))];
    assert!(codegen.applied_policy_suffix(&args).is_empty());
    let errors = codegen.take_deferred_errors();
    assert_eq!(errors.len(), 1);
    assert!(errors[0].message.contains("no policy arguments"));
}
