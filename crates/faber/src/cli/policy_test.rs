use crate::cli::Cli;
use clap::Parser;

#[test]
fn plain_file_check_uses_package_resolver() {
    let parsed = Cli::try_parse_from(["faber", "check", "source.fab"]);
    assert!(parsed.is_ok(), "parse plain-file check");
    if let Ok(cli) = parsed {
        assert!(cli.command.is_some(), "check command");
        if let Some(command) = cli.command {
            assert!(!command.installs_embedded_library_fallback());
        }
    }
}
