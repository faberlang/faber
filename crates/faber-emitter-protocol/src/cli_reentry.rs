//! Shared process-wide compiler child invocation configuration.
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// Host executable and leading arguments for re-entering the compiler.
#[derive(Clone, Debug)]
pub struct CliReentry {
    /// Host executable.
    pub executable: PathBuf,
    /// Host arguments preceding compiler arguments.
    pub prefix: Vec<OsString>,
}

static REENTRY: OnceLock<CliReentry> = OnceLock::new();

/// Configure child invocations once, before running the CLI. The host must strip
/// the prefix before dispatching every child into the CLI.
///
/// # Errors
/// Returns the rejected configuration if one was already installed.
pub fn configure_cli_reentry(executable: PathBuf, prefix: Vec<OsString>) -> Result<(), CliReentry> {
    REENTRY.set(CliReentry { executable, prefix })
}

/// Return the installed configuration, if any.
pub fn configured_cli_reentry() -> Option<&'static CliReentry> {
    REENTRY.get()
}

/// Return the configured invocation, or the current executable with no prefix.
pub fn cli_reentry() -> std::io::Result<CliReentry> {
    match REENTRY.get() {
        Some(config) => Ok(config.clone()),
        None => Ok(CliReentry {
            executable: std::env::current_exe()?,
            prefix: Vec::new(),
        }),
    }
}

impl CliReentry {
    /// Create a command with the host prefix already applied once.
    pub fn command(&self) -> Command {
        let mut command = Command::new(&self.executable);
        command.args(&self.prefix);
        command
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn prefix_is_preserved_once_and_exit_status_propagates() {
        let invocation = CliReentry {
            executable: PathBuf::from("/bin/sh"),
            prefix: vec![
                "-c".into(),
                "printf '%s\\n' \"$@\"; exit 23".into(),
                "host".into(),
                "compiler prefix".into(),
            ],
        };
        let output = std::thread::spawn(move || {
            invocation
                .command()
                .args(["run", "/tmp/path with spaces/file.fab"])
                .output()
                .unwrap()
        })
        .join()
        .unwrap();
        assert_eq!(output.status.code(), Some(23));
        assert_eq!(
            output.stdout,
            b"compiler prefix\nrun\n/tmp/path with spaces/file.fab\n"
        );
    }

    #[test]
    fn default_reentry_uses_current_executable_without_prefix() {
        // This test intentionally does not mutate the process-wide configuration.
        let current = std::env::current_exe().unwrap();
        let invocation = cli_reentry().unwrap();
        let command = invocation.command();
        assert_eq!(command.get_program(), current.as_os_str());
        assert_eq!(command.get_args().count(), 0);
    }
}
