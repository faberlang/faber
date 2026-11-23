use super::reject_kernel_role_function;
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
        nucleum_fragment: false,
        is_vertex: false,
        is_fragment: false,
        test: None,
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
fn each_device_or_shader_role_is_rejected_with_named_facts() {
    for (set_role, expected_role) in [
        (0, "kernel"),
        (1, "nucleum_fragment"),
        (2, "vertex"),
        (3, "fragment"),
    ] {
        let mut func = function();
        match set_role {
            0 => func.is_kernel = true,
            1 => func.nucleum_fragment = true,
            2 => func.is_vertex = true,
            3 => func.is_fragment = true,
            _ => unreachable!(),
        }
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
                ("role", expected_role),
            ]
        );
    }
}

#[test]
fn kernel_role_takes_precedence_when_flags_coexist() {
    let mut func = function();
    func.is_kernel = true;
    func.nucleum_fragment = true;
    func.is_vertex = true;
    func.is_fragment = true;
    let error = reject_kernel_role_function("ts", "blend", &func)
        .expect_err("first matching role must be reported");
    assert_eq!(args_of(&error).last(), Some(&("role", "kernel")));
}
