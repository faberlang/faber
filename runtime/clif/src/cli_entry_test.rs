use super::*;
use std::sync::{Mutex, MutexGuard};

static CLI_HELP_TEST_LOCK: Mutex<()> = Mutex::new(());

struct CliHelpGuard {
    _guard: MutexGuard<'static, ()>,
}

impl CliHelpGuard {
    fn lock() -> Self {
        let _guard = CLI_HELP_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        crate::clear_cli_usage();
        Self { _guard }
    }
}

impl Drop for CliHelpGuard {
    fn drop(&mut self) {
        crate::clear_cli_usage();
    }
}

#[test]
fn native_cli_command_after_global_option_value() {
    let fields = [Field {
        name: "name",
        kind: Kind::Text,
        source: Source::Option {
            short: "n",
            long: "name",
            flag: false,
        },
        default: None,
    }];
    let args = ["--name", "greet", "version"].map(str::to_owned);
    let commands = vec![vec!["greet"], vec!["version"]];
    assert_eq!(command_index(&args, &fields), Ok(2));
    assert_eq!(select(&commands, &fields, &args), Ok(1));

    let inline_args = ["--name=greet", "version"].map(str::to_owned);
    assert_eq!(command_index(&inline_args, &fields), Ok(1));
    assert_eq!(select(&commands, &fields, &inline_args), Ok(1));
}

#[test]
fn native_cli_rejects_malformed_leading_dashes_and_unknown_commands() {
    let fields = [Field {
        name: "verbose",
        kind: Kind::Bool,
        source: Source::Option {
            short: "",
            long: "verbose",
            flag: true,
        },
        default: Some("false"),
    }];
    let commands = vec![vec!["greet", "g"], vec!["version", "v"]];

    assert!(command_index(&["---".to_owned()], &fields).is_err());
    assert!(command_index(&["--=x".to_owned()], &fields).is_err());
    assert!(select(&commands, &fields, &[]).is_err());
    let unknown = select(&commands, &fields, &["nonsense".to_owned()]).unwrap_err();
    assert!(unknown.contains("nonsense"));
}

#[test]
fn native_cli_error_wording_matches_canonical_cli_diagnostics() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let fields = [
        Field {
            name: "count",
            kind: Kind::Int,
            source: Source::Option {
                short: "c",
                long: "count",
                flag: false,
            },
            default: None,
        },
        Field {
            name: "name",
            kind: Kind::Text,
            source: Source::Operand { rest: false },
            default: None,
        },
        Field {
            name: "n",
            kind: Kind::Int,
            source: Source::Operand { rest: false },
            default: None,
        },
    ];

    assert_eq!(
        parse(arena_ptr, &fields, &["--nope".to_owned()]),
        Err("unknown option '--nope'".to_owned())
    );
    assert_eq!(
        parse(arena_ptr, &fields, &["-z".to_owned()]),
        Err("unknown option '-z'".to_owned())
    );
    assert_eq!(
        parse(arena_ptr, &fields, &["--count".to_owned()]),
        Err("missing value for --count".to_owned())
    );
    assert_eq!(
        parse(arena_ptr, &fields, &["-c".to_owned()]),
        Err("missing value for -c".to_owned())
    );
    assert_eq!(
        parse(
            arena_ptr,
            &fields,
            &["--count".to_owned(), "bad".to_owned()]
        ),
        Err("invalid numerus value 'bad' for option 'count'".to_owned())
    );
    assert_eq!(
        parse(arena_ptr, &fields, &[]),
        Err("missing operand 'name'".to_owned())
    );
    assert_eq!(
        parse(
            arena_ptr,
            &fields,
            &["ada".to_owned(), "not-a-number".to_owned()]
        ),
        Err("invalid numerus value 'not-a-number' for operand 'n'".to_owned())
    );
    assert_eq!(
        parse(
            arena_ptr,
            &fields,
            &["ada".to_owned(), "1".to_owned(), "extra".to_owned()]
        ),
        Err("unexpected operand 'extra'".to_owned())
    );
}

#[test]
fn native_cli_error_appends_recorded_usage_line_from_cli_help() {
    let _cli_help = CliHelpGuard::lock();
    assert_eq!(
        format_cli_error("missing operand 'name'"),
        "missing operand 'name'"
    );

    let help = "Usage: tool [OPTIONS] <name>\n\nOptions:\n  -h, --help  Show help";
    let rc = unsafe {
        crate::__faber_clif_v1_cli_help(std::ptr::null(), help.as_ptr(), help.len() as i64)
    };
    assert_eq!(rc, 0);
    assert_eq!(
        format_cli_error("missing operand 'name'"),
        "missing operand 'name'\nUsage: tool [OPTIONS] <name>"
    );

    crate::clear_cli_usage();
    assert_eq!(
        format_cli_error("missing operand 'name'"),
        "missing operand 'name'"
    );
}

#[test]
fn native_cli_subcommand_error_uses_matched_subcommand_usage() {
    let _cli_help = CliHelpGuard::lock();
    let root_help = "Usage: exemplum [OPTIONS] <COMMAND>\n\nCommands:\n  greet  Greet someone";
    let rc = unsafe {
        crate::__faber_clif_v1_cli_help(
            std::ptr::null(),
            root_help.as_ptr(),
            root_help.len() as i64,
        )
    };
    assert_eq!(rc, 0);

    let greet_fields = [
        Field {
            name: "verbose",
            kind: Kind::Bool,
            source: Source::Option {
                short: "v",
                long: "verbose",
                flag: true,
            },
            default: Some("false"),
        },
        Field {
            name: "nomen",
            kind: Kind::Text,
            source: Source::Operand { rest: false },
            default: None,
        },
    ];
    let version_fields: [Field<'_>; 0] = [];

    // Root parse error keeps the root usage line.
    assert_eq!(
        format_cli_error_with_usage(
            "unknown option '--bogus'",
            record_usage(None, &greet_fields).as_deref()
        ),
        "unknown option '--bogus'\nUsage: exemplum [OPTIONS] <COMMAND>"
    );

    // Subcommand parse error uses the matched subcommand's usage line (not the root usage line).
    let greet_usage = record_usage(Some("greet"), &greet_fields);
    assert_eq!(
        format_cli_error_with_usage("missing operand 'nomen'", greet_usage.as_deref()),
        "missing operand 'nomen'\nUsage: exemplum greet [OPTIONS] <nomen>"
    );
    assert_eq!(
        record_usage(Some("version"), &version_fields).as_deref(),
        Some("Usage: exemplum version")
    );

    // Optional and rest operands mirror `cli_help::usage_suffix`.
    let mixed_fields = [
        Field {
            name: "target",
            kind: Kind::Text,
            source: Source::Operand { rest: false },
            default: Some("world"),
        },
        Field {
            name: "extra",
            kind: Kind::Text,
            source: Source::Operand { rest: true },
            default: None,
        },
    ];
    assert_eq!(
        record_usage(Some("send"), &mixed_fields).as_deref(),
        Some("Usage: exemplum send [target] [extra...]")
    );

    // Recording canonical command overrides an alias while `clear_cli_usage` resets both.
    crate::set_cli_command("greet");
    assert_eq!(crate::cli_command().as_deref(), Some("greet"));
    crate::clear_cli_usage();
    assert_eq!(crate::cli_command(), None);
    assert_eq!(record_usage(Some("greet"), &greet_fields), None);
}
