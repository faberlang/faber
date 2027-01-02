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
#[path = "cli_reentry_test.rs"]
mod tests;
