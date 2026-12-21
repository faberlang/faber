use super::*;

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
    crate::clear_cli_usage();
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
