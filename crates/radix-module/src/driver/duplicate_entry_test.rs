use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, ModuleCompileRequest, analyze_source, compile};
use crate::test_support::test_session;

#[test]
fn duplicate_entries_are_rejected_per_source_unit() {
    let session = test_session(Target::MirClif);
    let source = "+++\nlocale = \"en\"\n+++\n\nmain {\n}\n\nmain {\n}\n\nmain {\n}\n";
    let errors = match analyze_source(&session, "duplicate.fab", source, AnalyzeRequest::default()) {
        Err(errors) => errors,
        Ok(_) => panic!("duplicate entries were accepted"),
    };
    let duplicates: Vec<_> = errors.iter().filter(|d| d.code == Some("E1930")).collect();
    assert_eq!(duplicates.len(), 2, "{errors:?}");
    assert_eq!(duplicates[0].line, Some(8));
    assert_eq!(duplicates[1].line, Some(11));
    assert_eq!(duplicates[0].source_line.as_deref(), Some("main {"));
    assert!(duplicates.iter().all(|d| {
        d.args
            .iter()
            .any(|arg| arg.name == "first_line" && arg.value == "2")
    }));

    let compiled = compile(&session, "duplicate.fab", source, ModuleCompileRequest::default());
    assert!(compiled.output.is_none());
    assert!(compiled.diagnostics.iter().any(|d| d.code == Some("E1930")));

    let single = "+++\nlocale = \"en\"\n+++\n\nmain {\n}\n";
    for name in ["first.fab", "second.fab"] {
        assert!(
            analyze_source(&session, name, single, AnalyzeRequest::default()).is_ok(),
            "{name}"
        );
    }
}
