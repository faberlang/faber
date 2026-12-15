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
