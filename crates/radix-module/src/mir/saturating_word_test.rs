//! D11.1 runner contract for `saturatus<W>` under d11-6 ruling 3: `+ - * / %`
//! over saturating operands is exact like every integer expression, and only a
//! store into a saturating slot clamps, at both ends of the width, signed and
//! unsigned, including the 64-bit edges; division by zero is an ordinary
//! integer division failure, and `↦` into a saturating width clamps to the
//! range and never fails (ruling 24).

use super::*;
use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::run_source;

fn run_fixture_source(source: &str, host: &mut BufferHost) -> Result<(), Vec<RunnerError>> {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    run_source(&session, "test.fab", source, host).map_err(|error| match error {
        RunSourceError::Stepper(errors) => errors,
        RunSourceError::Frontend(diagnostics) => {
            panic!("fixture source should analyze cleanly: {diagnostics:?}")
        }
        RunSourceError::Mir(error) => {
            panic!("fixture source should lower cleanly: {error:?}")
        }
    })
}

fn run_lines(source: &str) -> Vec<String> {
    let mut host = BufferHost::default();
    run_fixture_source(source, &mut host).expect("runner runs saturating fixture");
    host.stdout_lines
}

#[test]
fn saturating_division_by_zero_is_an_integer_division_failure() {
    for body in ["nota level / zero", "nota level % zero", "nota level + 1 / zero"] {
        let mut host = BufferHost::default();
        let source = format!(
            r"
incipit {{
    sit saturatus<u8> level ← 9
    sit saturatus<u8> zero ← 0
    {body}
}}
"
        );
        let errors = run_fixture_source(&source, &mut host).expect_err("saturating division by zero fails");
        assert!(
            errors
                .iter()
                .any(|error| error.issue == "runner_numerus_division_failed"),
            "{body}: {errors:?}"
        );
    }
}

