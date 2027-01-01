//! Host-visible classification of the parsed CLI request.

/// The operation selected for dispatch. Command names use their canonical clap
/// spelling, even if the invocation used an alias.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CliInvocation {
    /// A top-level subcommand, identified by its canonical name.
    Command(&'static str),
    /// The root `--version` flag.
    Version,
    /// The root `-c` / `--command` form.
    Eval,
    /// The `fsh` multicall entry (which has its own argument grammar).
    Shell,
    /// The private Metal worker protocol.
    InternalMetalWorker,
    /// The private corpus worker protocol.
    InternalCorpusWorker,
}

#[cfg(test)]
#[path = "cli_invocation_test.rs"]
mod tests;

pub(crate) fn classify(cli: &crate::cli::Cli) -> Option<CliInvocation> {
    use crate::cli::Command;
    if cli.version {
        return Some(CliInvocation::Version);
    }
    if cli.eval_source.is_some() {
        return Some(CliInvocation::Eval);
    }
    let name = match cli.command.as_ref()? {
        Command::Build(_) => "build",
        Command::Cache(_) => "cache",
        Command::Corpus(_) => "corpus",
        Command::Perf(_) => "perf",
        Command::Skill(_) => "skill",
        Command::Targets(_) => "targets",
        Command::Passes(_) => "passes",
        Command::Check(_) => "check",
        Command::Library(_) => "library",
        Command::Lift(_) => "lift",
        Command::Doctor(_) => "doctor",
        Command::Update(_) => "update",
        Command::Uninstall(_) => "uninstall",
        Command::Versions(_) => "versions",
        Command::Cost(_) => "cost",
        Command::Init(_) => "init",
        Command::Explain(_) => "explain",
        Command::Run(_) => "run",
        Command::Shell(_) => "shell",
        Command::Worker(_) => "worker",
        Command::Controller(_) => "controller",
        Command::Repl(_) => "repl",
        Command::Test(_) => "test",
        Command::Debug(_) => "debug",
        Command::Emit(_) => "emit",
        Command::Ir(_) => "ir",
        Command::Format(_) => "format",
        Command::Doc(_) => "doc",
        Command::Convert(_) => "convert",
        Command::Migrate(_) => "migrate",
        Command::Host(_) => "host",
        Command::Model(_) => "model",
        Command::Lsp(_) => "lsp",
        Command::Mcp(_) => "mcp",
        Command::Agent(_) => "agent",
    };
    Some(CliInvocation::Command(name))
}
