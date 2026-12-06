//! Diagnostic policy for the deprecated I/O forms.

use super::{Config, DiagnosticPolicy};
use crate::diagnostics::{DiagnosticId, Severity};
use crate::services::check_diagnostics_for_source_with_config;

#[test]
fn deprecated_io_rewrite_warning_denial_keeps_replacement() {
    // Compatibility deprecations remain advisory under --deny-warnings.
    // --deny-deprecated or a code-specific denial promotes the same diagnostic.
    for (policy, expected) in [
        (DiagnosticPolicy::deny_warnings(), Severity::Info),
        (DiagnosticPolicy::deny_deprecated(), Severity::Error),
        (DiagnosticPolicy::default().with_deny("W0064"), Severity::Error),
    ] {
        let config = Config::default()
            .with_latin_locale()
            .with_diagnostic_policy(policy);
        let source = "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit { nota 42 }\n";
        let result = check_diagnostics_for_source_with_config("test.fab", source, false, None, None, &config);
        assert_eq!(result.success, expected != Severity::Error, "{:?}", result.diagnostics);
        let [diagnostic] = result.diagnostics.as_slice() else {
            panic!("expected only the I/O deprecation: {:?}", result.diagnostics);
        };
        assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::IoFormDeprecated));
        assert_eq!(diagnostic.severity, expected);
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| { arg.name == "replacement" && arg.value == "console.out ⇇ \"§\\n\"(…)" })
        );
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_leading_literal_and_per_argument_bytes() {
    const CASE: &str = include_str!("../../../../corpus/behavior/deprecated-io/print-grouping/main.fab");
    const CHILD: &str = "FABER_DEPRECATED_IO_GROUPING_CHILD";
    const START: &str = "-- runtime stdout --\n";
    const END: &str = "-- end runtime stdout --\n";
    let (source, expected) = CASE.split_once("+++ text stdout\n").expect("stdout golden");
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let session = super::Session::new(
            Config::default()
                .with_target(crate::codegen::Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(
                    crate::installed_clif_runtime()
                        .expect("runtime symbols")
                        .clone(),
                )),
        );
        let result = super::compile(&session, "print-grouping.fab", source, super::ModuleCompileRequest::default());
        assert!(result.success(), "compile: {:?}", result.diagnostics);
        assert_eq!(
            result
                .diagnostics
                .iter()
                .filter(|d| d.diagnostic_id == Some(DiagnosticId::IoFormDeprecated))
                .count(),
            4,
            "one W0064 per statement: {:?}",
            result.diagnostics,
        );
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image");
        };
        print!("{START}");
        let mut status = None;
        // SAFETY: the production host supplies the live arena expected by the JIT image.
        unsafe {
            (crate::installed_clif_host_ops()
                .expect("host ops")
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((output.program.incipit())(arena.cast_mut()));
            });
        }
        print!("{END}");
        assert_eq!(status, Some(0));
        return;
    }

    // Keep libtest's own output outside the byte comparison.
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "deprecated_io_rewrite_leading_literal_and_per_argument_bytes",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run print-grouping case");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    assert!(output.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
    let (_, runtime) = stdout.split_once(START).expect("start marker");
    let (runtime, _) = runtime.split_once(END).expect("end marker");
    assert_eq!(runtime.as_bytes(), expected.as_bytes());
}
