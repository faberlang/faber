use super::{reject_kernel_role_function, reject_non_kernel_device_role};
use radix_hir::HirFunction;
use radix_lexer::Interner;

#[allow(clippy::default_trait_access)]
fn function() -> HirFunction {
    let mut interner = Interner::new();
    HirFunction {
        name: interner.intern("work"),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: None,
        posture: Default::default(),
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    }
}

fn args_of(error: &crate::CodegenError) -> Vec<(&str, &str)> {
    error
        .args
        .iter()
        .map(|arg| (arg.name, arg.value.as_str()))
        .collect()
}

#[test]
fn ordinary_function_is_admitted() {
    assert!(reject_kernel_role_function("go", "work", &function()).is_ok());
}

#[test]
fn the_kernel_role_is_rejected_with_named_facts() {
    let mut func = function();
    func.is_kernel = true;
    let error = reject_kernel_role_function("swift", "paint", &func)
        .expect_err("role-bearing function must be refused");
    assert_eq!(
        args_of(&error),
        vec![
            (
                "issue",
                "emitted_kernel_parallel_lowering_unavailable_not_yet"
            ),
            ("target", "swift"),
            ("function", "paint"),
            ("role", "kernel"),
        ]
    );
}

#[test]
fn plain_kernel_is_admitted_for_kernel_capable_emitters() {
    let mut func = function();
    func.is_kernel = true;
    assert!(reject_non_kernel_device_role("swift", "work", &func).is_ok());
}

#[test]
fn plain_kernel_is_admitted_without_parallel_lowering_check() {
    let mut func = function();
    func.is_kernel = true;
    assert!(reject_kernel_role_function("go", "blend", &func).is_err());
    assert!(reject_non_kernel_device_role("swift", "blend", &func).is_ok());
}
