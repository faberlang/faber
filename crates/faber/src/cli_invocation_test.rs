use super::{CliInvocation, classify};
use crate::cli::Cli;
use clap::Parser;

#[test]
fn classification_uses_the_parsed_command() {
    for (argv, expected) in [
        (
            vec!["faber", "update", "--check"],
            CliInvocation::Command("update"),
        ),
        (
            vec!["faber", "uninstall", "--all"],
            CliInvocation::Command("uninstall"),
        ),
        (
            vec!["faber", "versions"],
            CliInvocation::Command("versions"),
        ),
        (
            vec!["faber", "skills", "list"],
            CliInvocation::Command("skill"),
        ),
        (
            vec!["faber", "--version", "--verify"],
            CliInvocation::Version,
        ),
        (
            vec!["faber", "-c", "pass", "--", "update"],
            CliInvocation::Eval,
        ),
        (
            vec!["faber", "run", "main.fab", "--", "update"],
            CliInvocation::Command("run"),
        ),
    ] {
        let parsed = Cli::try_parse_from(argv).unwrap();
        assert_eq!(classify(&parsed), Some(expected));
    }
    assert!(Cli::try_parse_from(["faber", "--help"]).is_err());
    assert!(Cli::try_parse_from(["faber", "update", "--unknown"]).is_err());
    assert_eq!(classify(&Cli::try_parse_from(["faber"]).unwrap()), None);
}
