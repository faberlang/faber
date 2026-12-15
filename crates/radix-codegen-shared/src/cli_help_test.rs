//! Help text and help-request detection over hand-built CLI programs.

use super::*;
use crate::cli_ir::{CliDefault, CliType};
use radix_lexer::{Span, Symbol};

fn option(binding: &str, short: Option<&str>, long: Option<&str>, flag: bool) -> CliOption {
    CliOption {
        binding: binding.to_owned(),
        binding_symbol: Symbol(0),
        ty: if flag { CliType::Bool } else { CliType::Text },
        short: short.map(str::to_owned),
        long: long.map(str::to_owned),
        description: Some(format!("{binding} with {{braces}} and \"quotes\"")),
        global: false,
        default: flag.then_some(CliDefault::Bool(false)),
        flag,
        span: Span::default(),
    }
}

fn program(mode: CliMode) -> CliProgram {
    CliProgram {
        name: "tool".to_owned(),
        entry_args: "argv".to_owned(),
        mode,
        version: None,
        description: Some("braces { } {{ {:?} {0}".to_owned()),
        global_options: Vec::new(),
        global_operands: Vec::new(),
        options: vec![
            option("verbose", Some("v"), Some("verbose"), true),
            option("name", Some("n"), Some("name"), false),
        ],
        operands: Vec::new(),
        commands: Vec::new(),
        exit: None,
    }
}

fn argv(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|part| (*part).to_owned()).collect()
}

#[test]
fn single_command_help_prints_descriptions_verbatim() {
    let text = root_help_text(&program(CliMode::SingleCommand)).expect("a CLI has help");
    assert_eq!(
        text,
        concat!(
            "Usage: tool [OPTIONS]\n",
            "\n",
            "braces { } {{ {:?} {0}\n",
            "\n",
            "Options:\n",
            "  -v, --verbose           verbose with {braces} and \"quotes\"\n",
            "  -n, --name <TEXTUS>     name with {braces} and \"quotes\"\n",
            "\n",
            "  -h, --help              Print help",
        )
    );
}

#[test]
fn a_program_that_is_not_a_cli_has_no_help() {
    assert_eq!(root_help_text(&program(CliMode::NotCli)), None);
    assert_eq!(
        requested_help_text(&program(CliMode::NotCli), &argv(&["--help"])),
        None
    );
}

#[test]
fn help_is_requested_by_either_spelling_until_the_delimiter() {
    let single = program(CliMode::SingleCommand);
    assert!(requested_help_text(&single, &argv(&["--help"])).is_some());
    assert!(requested_help_text(&single, &argv(&["-v", "-h"])).is_some());
    assert!(requested_help_text(&single, &argv(&["--verbose"])).is_none());
    assert!(requested_help_text(&single, &argv(&["--", "--help"])).is_none());
    assert!(requested_help_text(&single, &argv(&["-v", "--", "-h"])).is_none());
}

#[test]
fn an_option_value_spelling_help_is_data() {
    let single = program(CliMode::SingleCommand);
    assert!(requested_help_text(&single, &argv(&["--name", "--help"])).is_none());
    assert!(requested_help_text(&single, &argv(&["-n", "-h"])).is_none());
    assert!(requested_help_text(&single, &argv(&["--name=x", "--help"])).is_some());
    // A flag takes no value, so the next argument still asks for help.
    assert!(requested_help_text(&single, &argv(&["--verbose", "--help"])).is_some());
}

#[test]
fn subcommand_programs_answer_root_or_command_help() {
    let mut root = program(CliMode::Subcommand);
    root.options.clear();
    root.global_options = vec![option("quiet", Some("q"), Some("quiet"), true)];
    root.commands = vec![CliCommand {
        path: vec!["build".to_owned()],
        module_path: None,
        function: "build".to_owned(),
        function_symbol: Symbol(0),
        args_binding: None,
        aliases: vec!["b".to_owned()],
        description: Some("Build it".to_owned()),
        options: vec![option("out", Some("o"), Some("out"), false)],
        operands: Vec::new(),
        span: Span::default(),
    }];
    let root_help = requested_help_text(&root, &argv(&["-q", "--help"])).expect("root help");
    assert!(root_help.starts_with("Usage: tool [OPTIONS] <COMMAND>"));
    assert!(root_help.contains("  build                   Build it (alias: b)"));
    let command_help = requested_help_text(&root, &argv(&["build", "--help"])).expect("command");
    assert!(command_help.starts_with("Usage: tool build [OPTIONS]"));
    let alias_help = requested_help_text(&root, &argv(&["b", "-h"])).expect("alias");
    assert_eq!(alias_help, command_help);
    assert!(requested_help_text(&root, &argv(&["build", "--out", "--help"])).is_none());
    assert!(requested_help_text(&root, &argv(&["build"])).is_none());
    assert!(requested_help_text(&root, &argv(&[])).is_none());
}

#[test]
fn version_request_respects_option_values_and_command_boundary() {
    let mut single = program(CliMode::SingleCommand);
    single.version = Some("0.1.0".into());
    assert_eq!(
        requested_version_text(&single, &argv(&["--version"])).as_deref(),
        Some("0.1.0")
    );
    assert_eq!(
        requested_version_text(&single, &argv(&["--name", "--version"])),
        None
    );
    assert_eq!(
        requested_version_text(&single, &argv(&["--", "--version"])),
        None
    );
    assert_eq!(
        requested_version_text(&single, &argv(&["--unknown", "--version"])),
        None
    );
    single.mode = CliMode::Subcommand;
    assert_eq!(
        requested_version_text(&single, &argv(&["greet", "--version"])),
        None
    );
    single.mode = CliMode::NotCli;
    assert_eq!(requested_version_text(&single, &argv(&["--version"])), None);
    single.mode = CliMode::Subcommand;
    single.version = None;
    assert_eq!(requested_version_text(&single, &argv(&["--version"])), None);
}
