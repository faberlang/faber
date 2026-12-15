//! The `norma:console` stand-in must cover every deprecated I/O rewrite, not only the
//! output sinks: `read line` rewrites to `console.read_line()`, so a fixture that installs
//! the stand-in and reads a line must analyze cleanly instead of reporting a missing export.

use radix_diagnostics::DiagnosticId;
use radix_hir::{HirExpressionKind, HirStatement, HirStatementKind};

#[test]
fn line_read_types_against_the_console_stand_in() {
    for separator in [" ", "\n"] {
        let source = format!("incipit {{ sit _ a ← lege{separator}lineam }}");
        let fixture = crate::test_support::analyze_source_with_console_la(&source);
        assert!(fixture.is_ok(), "{source}: {:?}", fixture.diagnostics);
        assert!(
            fixture
                .diagnostics
                .iter()
                .all(|diag| diag.diagnostic_id != Some(DiagnosticId::NamespaceMissingExport)),
            "{source}: {:?}",
            fixture.diagnostics
        );
        let warnings: Vec<_> = fixture
            .diagnostics
            .iter()
            .filter(|diag| diag.diagnostic_id == Some(DiagnosticId::IoFormDeprecated))
            .collect();
        assert_eq!(warnings.len(), 1, "{source}");
        assert!(
            warnings[0]
                .args
                .iter()
                .any(|arg| arg.name == "replacement" && arg.value == "console.read_line()"),
            "{source}"
        );
        let hir = fixture.hir.as_ref().expect("hir");
        let entry = hir.entry.as_ref().expect("incipit");
        let [
            HirStatement {
                kind: HirStatementKind::Local(local),
                ..
            },
        ] = entry.statements.as_slice()
        else {
            panic!("{source}: expected one local")
        };
        let Some(init) = &local.init else {
            panic!("{source}: no initializer")
        };
        let HirExpressionKind::MethodCall(receiver, method, args, _, _) = &init.kind else {
            panic!("{source}: expected a method call, got {:?}", init.kind)
        };
        assert!(args.is_empty(), "{source}");
        assert_eq!(fixture.interner.resolve(*method), "read_line", "{source}");
        let HirExpressionKind::Path(def_id) = receiver.kind else {
            panic!("{source}: expected a path receiver")
        };
        assert_eq!(
            fixture.interner.resolve(
                fixture
                    .result
                    .resolver
                    .get_symbol(def_id)
                    .expect("console symbol")
                    .name
            ),
            crate::deprecated_io::CONSOLE_NAMESPACE,
            "{source}"
        );
    }
}
