//! Focused execution-policy proof for `@ kernel` functions: the default route
//! refuses them, the CPU route (host kernel lowering plus the `Execute`
//! runner policy) runs them. Both directions are pinned.

use super::{RunSourceError, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};
use radix_mir_interpreter::RUNNER_KERNEL_REFUSED_ISSUE;
use radix_mir_values::BufferHost;

const MARKED_KERNEL_CALLED_FROM_MAIN: &str = r#"+++
locale = "en"
+++

@ kernel
@ public
fn marked() → void {
}

main {
    marked()
}
"#;

#[test]
fn kernel_function_called_from_main_is_refused_by_runner() {
    let mut host = BufferHost::default();
    let error = run_source(
        &Session::new(Config::default().with_target(Target::HirRust)),
        "kernel-ban.fab",
        MARKED_KERNEL_CALLED_FROM_MAIN,
        &mut host,
    )
    .expect_err("the MIR runner must refuse a call to a @ kernel function");

    let RunSourceError::Stepper(errors) = error else {
        panic!("kernel execution should fail in the runner: {error:?}");
    };
    assert_eq!(errors.len(), 1, "the refusal should be the only runner error");
    assert_eq!(errors[0].issue, RUNNER_KERNEL_REFUSED_ISSUE);
    assert!(host.stdout_lines.is_empty(), "refused code must not execute");
}
