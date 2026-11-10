use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirTypeScript))
}

#[test]
fn conversion_check_element_mismatch_is_rejected_at_check() {
    let source = r#"+++
locale = "en"
+++
main {
    let list<i32> flat ← [1, 2, 3, 4, 5, 6]
    let tf32[2, 3] tensor ← flat ↦ tf32[2, 3]
}
"#;
    let mut host = BufferHost::default();
    let error = run_source(&session(), "conversion-element-mismatch.fab", source, &mut host)
        .expect_err("integer list cannot convert to float tensor");
    let RunSourceError::Frontend(errors) = error else {
        panic!("expected check failure: {error:?}")
    };
    assert!(format!("{errors:?}").contains("lista_to_tensor_element_mismatch"), "{errors:?}");
}
