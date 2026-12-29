//! Host-supplied executable and prefix for compiler child processes.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// Executable and leading host arguments used to re-enter the CLI.
#[derive(Clone, Debug)]
pub struct CliReentry {
    /// The host executable to start.
    pub executable: PathBuf,
    /// Arguments consumed by the host before it dispatches to the compiler.
    pub prefix: Vec<OsString>,
}

static REENTRY: OnceLock<CliReentry> = OnceLock::new();

/// Configure compiler child invocations for the lifetime of this process.
///
/// Call once, before [`crate::run_cli_with_args`]. The host must strip `prefix` before
/// dispatching its child into the CLI as well. With no configuration the current
/// executable is used with an empty prefix.
///
/// # Errors
/// Returns the rejected configuration if one was already installed.
pub fn configure_cli_reentry(executable: PathBuf, prefix: Vec<OsString>) -> Result<(), CliReentry> {
    REENTRY.set(CliReentry { executable, prefix })?;
    #[cfg(feature = "device-runtime")]
    faber_device_runtime::configure_worker_reentry(cli_reentry_command)
        .expect("worker reentry must not be configured separately");
    Ok(())
}

pub(crate) fn cli_reentry() -> std::io::Result<CliReentry> {
    match REENTRY.get() {
        Some(config) => Ok(config.clone()),
        None => Ok(CliReentry {
            executable: std::env::current_exe()?,
            prefix: Vec::new(),
        }),
    }
}

impl CliReentry {
    pub(crate) fn command(&self) -> Command {
        let mut command = Command::new(&self.executable);
        command.args(&self.prefix);
        command
    }
}

pub(crate) fn cli_reentry_command() -> std::io::Result<Command> {
    Ok(cli_reentry()?.command())
}

// Corpus runners also accept explicit executable paths in tests. Preserve those
// overrides; only substitute the configured host for the actual current executable.
pub(crate) fn cli_command_for(path: &Path) -> Command {
    if REENTRY.get().is_some() && std::env::current_exe().is_ok_and(|exe| exe == path) {
        return REENTRY
            .get()
            .expect("configuration checked above")
            .command();
    }
    Command::new(path)
}

pub(crate) fn cli_reentry_configured() -> bool {
    REENTRY.get().is_some()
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
