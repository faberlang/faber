use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};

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
    let Err(errors) = analyze_source(&session(), "conversion-element-mismatch.fab", source, AnalyzeRequest::default())
    else {
        panic!("integer list cannot convert to float tensor");
    };
    assert!(
        errors
            .iter()
            .any(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::ListToTensorElementMismatch)),
        "{errors:?}"
    );
}
