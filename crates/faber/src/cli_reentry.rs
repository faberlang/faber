//! Host-supplied executable and prefix for compiler child processes.
use std::path::Path;
use std::process::Command;

pub(crate) use faber_emitter_protocol::cli_reentry::cli_reentry;
pub use faber_emitter_protocol::cli_reentry::{CliReentry, configure_cli_reentry};

pub(crate) fn cli_reentry_command() -> std::io::Result<Command> {
    Ok(cli_reentry()?.command())
}

// Corpus runners also accept explicit executable paths in tests. Preserve those
// overrides; only substitute the configured host for the actual current executable.
pub(crate) fn cli_command_for(path: &Path) -> Command {
    if let Some(config) = faber_emitter_protocol::cli_reentry::configured_cli_reentry()
        && std::env::current_exe().is_ok_and(|exe| exe == path)
    {
        return config.command();
    }
    Command::new(path)
}

pub(crate) fn cli_reentry_configured() -> bool {
    faber_emitter_protocol::cli_reentry::configured_cli_reentry().is_some()
}
