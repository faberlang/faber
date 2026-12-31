//! Tests for `faber shell` / `fsh` argument parsing, locale-aware `-c` wrapping, and `argv[0]`
//! multi-call detection.

use super::shell::{
    ShellAction, ShellRequest, ShellSource, is_fsh_program_name, parse_shell_args, usage_text,
    version_text, wrap_inline_statements,
};
use faber_cli::package::DeviceChoice;
use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

fn os(args: &[&str]) -> Vec<OsString> {
    args.iter().map(OsString::from).collect()
}

#[test]
fn selected_invocation_controls_shell_and_raw_device_arguments() {
    let original = super::invocation_args();
    {
        let _outer = super::InvocationGuard::new(os(&["/outer/fsh", "outer", "extra"]));
        assert!(super::shell::invoked_as_fsh());
        {
            let selected = os(&[
                "faber",
                "shell",
                "script with spaces",
                "",
                "--opt",
                "one",
                "--opt",
                "two",
                "--",
            ]);
            let _inner = super::InvocationGuard::new(selected.clone());
            assert!(!super::shell::invoked_as_fsh());
            assert_eq!(super::device_plugin::raw_cli_args(), selected[1..]);
            let ShellAction::Execute(request) = parse_shell_args(&selected[2..]).expect("parse")
            else {
                panic!("expected execution");
            };
            assert_eq!(request.args, ["", "--opt", "one", "--opt", "two", "--"]);
        }
        assert!(super::shell::invoked_as_fsh());
        assert_eq!(
            super::device_plugin::raw_cli_args(),
            os(&["outer", "extra"])
        );
        {
            let selected = os(&["fsh", "--", "script with spaces", "", "--", "-x", "-x"]);
            let _inner = super::InvocationGuard::new(selected.clone());
            assert!(super::shell::invoked_as_fsh());
            assert_eq!(super::device_plugin::raw_cli_args(), selected[1..]);
            let ShellAction::Execute(request) = parse_shell_args(&selected[1..]).expect("parse")
            else {
                panic!("expected execution");
            };
            assert_eq!(request.args, ["", "--", "-x", "-x"]);
        }
    }
    assert_eq!(super::invocation_args(), original);
}

#[test]
fn fsh_program_name_matches_basename_and_stem() {
    assert!(is_fsh_program_name(OsStr::new("fsh")));
    assert!(is_fsh_program_name(OsStr::new("/opt/faber/bin/fsh")));
    assert!(is_fsh_program_name(OsStr::new("./fsh")));
    assert!(is_fsh_program_name(OsStr::new("fsh.exe")));

    assert!(!is_fsh_program_name(OsStr::new("faber")));
    assert!(!is_fsh_program_name(OsStr::new(
        "/usr/local/bin/faber-1.26.0"
    )));
    assert!(!is_fsh_program_name(OsStr::new("my-fsh")));
    assert!(!is_fsh_program_name(OsStr::new("fsh-helper")));
}

#[test]
fn script_path_terminates_option_parsing_without_double_dash() {
    let action = parse_shell_args(&os(&[
        "script.fab",
        "--help",
        "-V",
        "-l",
        "la",
        "--unknown",
        "value",
    ]))
    .expect("parse script with trailing flags");

    assert_eq!(
        action,
        ShellAction::Execute(ShellRequest {
            source: ShellSource::File(PathBuf::from("script.fab")),
            locale: None,
            library_home: None,
            device: None,
            args: vec![
                "--help".to_owned(),
                "-V".to_owned(),
                "-l".to_owned(),
                "la".to_owned(),
                "--unknown".to_owned(),
                "value".to_owned(),
            ],
        })
    );
}

#[test]
fn pre_source_options_parse_before_script_and_inline_modes() {
    let action = parse_shell_args(&os(&[
        "-l",
        "la",
        "--library-home",
        "/tmp/libs",
        "--device",
        "cpu",
        "my-script",
        "--dry-run",
    ]))
    .expect("parse pre-source options");

    assert_eq!(
        action,
        ShellAction::Execute(ShellRequest {
            source: ShellSource::File(PathBuf::from("my-script")),
            locale: Some("la".to_owned()),
            library_home: Some(PathBuf::from("/tmp/libs")),
            device: Some(DeviceChoice::Cpu),
            args: vec!["--dry-run".to_owned()],
        })
    );

    let eq_action = parse_shell_args(&os(&[
        "--locale=zh-Hans",
        "--library-home=/opt/libs",
        "--device=metal",
        "-c",
        "打印 \"你好\"",
        "-e",
        "trailing",
    ]))
    .expect("parse equals-style options and -c");

    assert_eq!(
        eq_action,
        ShellAction::Execute(ShellRequest {
            source: ShellSource::InlineWrap("打印 \"你好\"".to_owned()),
            locale: Some("zh-Hans".to_owned()),
            library_home: Some(PathBuf::from("/opt/libs")),
            device: Some(DeviceChoice::Metal),
            args: vec!["-e".to_owned(), "trailing".to_owned()],
        })
    );

    let err = parse_shell_args(&os(&["--device=auto", "-c", "print \"hi\""]))
        .expect_err("retired --device=auto must be rejected");
    assert!(
        err.contains("cpu, metal, cuda, amd"),
        "expected supported devices in error: {err}"
    );
}

#[test]
fn command_and_eval_support_stdin_dash_and_raw_dash() {
    assert_eq!(
        parse_shell_args(&os(&["-c", "-", "--flag"])).expect("-c -"),
        ShellAction::Execute(ShellRequest {
            source: ShellSource::StdinWrap,
            locale: None,
            library_home: None,
            device: None,
            args: vec!["--flag".to_owned()],
        })
    );
    assert_eq!(
        parse_shell_args(&os(&["--command=-", "a"])).expect("--command=-"),
        ShellAction::Execute(ShellRequest {
            source: ShellSource::StdinWrap,
            locale: None,
            library_home: None,
            device: None,
            args: vec!["a".to_owned()],
        })
    );
    assert_eq!(
        parse_shell_args(&os(&["-e", "main {}", "-h"])).expect("-e code"),
        ShellAction::Execute(ShellRequest {
            source: ShellSource::InlineRaw("main {}".to_owned()),
            locale: None,
            library_home: None,
            device: None,
            args: vec!["-h".to_owned()],
        })
    );
    assert_eq!(
        parse_shell_args(&os(&["-e", "-", "arg1"])).expect("-e -"),
        ShellAction::Execute(ShellRequest {
            source: ShellSource::StdinRaw,
            locale: None,
            library_home: None,
            device: None,
            args: vec!["arg1".to_owned()],
        })
    );
    assert_eq!(
        parse_shell_args(&os(&["-", "--verbose"])).expect("bare -"),
        ShellAction::Execute(ShellRequest {
            source: ShellSource::StdinRaw,
            locale: None,
            library_home: None,
            device: None,
            args: vec!["--verbose".to_owned()],
        })
    );
}

#[test]
fn help_version_double_dash_and_empty_args() {
    assert_eq!(
        parse_shell_args(&os(&["-h"])).expect("-h"),
        ShellAction::Help
    );
    assert_eq!(
        parse_shell_args(&os(&["--help"])).expect("--help"),
        ShellAction::Help
    );
    assert_eq!(
        parse_shell_args(&os(&["-V"])).expect("-V"),
        ShellAction::Version
    );
    assert_eq!(
        parse_shell_args(&os(&["--version"])).expect("--version"),
        ShellAction::Version
    );
    assert_eq!(
        parse_shell_args(&os(&["--", "-script", "--arg"])).expect("-- script"),
        ShellAction::Execute(ShellRequest {
            source: ShellSource::File(PathBuf::from("-script")),
            locale: None,
            library_home: None,
            device: None,
            args: vec!["--arg".to_owned()],
        })
    );
    assert_eq!(
        parse_shell_args(&os(&[])).expect("empty args"),
        ShellAction::Execute(ShellRequest {
            source: ShellSource::ImplicitStdinOrInteractive,
            locale: None,
            library_home: None,
            device: None,
            args: Vec::new(),
        })
    );
    assert!(usage_text("fsh").contains("fsh [OPTIONS] <SCRIPT> [ARGS...]"));
    assert!(usage_text("faber shell").contains("faber shell [OPTIONS] <SCRIPT> [ARGS...]"));
    assert_eq!(
        version_text("fsh"),
        format!("fsh {}", env!("FABER_DISPLAY_VERSION"))
    );
}

#[test]
fn invalid_pre_source_options_are_rejected() {
    assert!(parse_shell_args(&os(&["--bogus", "script.fab"])).is_err());
    assert!(parse_shell_args(&os(&["-l"])).is_err());
    assert!(parse_shell_args(&os(&["-c"])).is_err());
    assert!(parse_shell_args(&os(&["-e"])).is_err());
    assert!(parse_shell_args(&os(&["--library-home"])).is_err());
    assert!(parse_shell_args(&os(&["--device", "warp"])).is_err());
    assert!(parse_shell_args(&os(&["--"])).is_err());
}

#[test]
fn wrap_inline_statements_hoists_top_level_imports_above_entry_block() {
    assert_eq!(
        wrap_inline_statements("import from \"norma:console\" console.print(\"ok\")", None)
            .unwrap(),
        "import from \"norma:console\"\nmain {\n console.print(\"ok\")\n}\n"
    );
    assert_eq!(
        wrap_inline_statements(
            "print \"before\" import from \"norma:console\"\nconsole.print(\"ok\")",
            None
        )
        .unwrap(),
        "import from \"norma:console\"\nmain {\nprint \"before\" \nconsole.print(\"ok\")\n}\n"
    );
    assert_eq!(
        wrap_inline_statements(
            "import from \"norma:console\" let { print } print \"ok\"",
            None
        )
        .unwrap(),
        "import from \"norma:console\" let { print }\nmain {\n print \"ok\"\n}\n"
    );
    assert_eq!(
        wrap_inline_statements("import from \"norma:console\" let c\nc.print(\"ok\")", None)
            .unwrap(),
        "import from \"norma:console\" let c\nmain {\nc.print(\"ok\")\n}\n"
    );
    assert_eq!(
        wrap_inline_statements(
            "import from \"norma:console\" # module\nconsole.print(\"ok\")",
            None
        )
        .unwrap(),
        "import from \"norma:console\" # module\nmain {\nconsole.print(\"ok\")\n}\n"
    );
    // Imports are module items collected at package level, never executable statements: wrapped
    // inside the entry block they reach HIR lowering as an unhandled statement kind (E0770).
    // They stay above the synthesized entry block, exactly as in a `.fab` file.
    assert_eq!(
        wrap_inline_statements(
            "import from \"norma:console\"\nconsole.print(\"hello\")",
            None,
        )
        .expect("en import hoist"),
        "import from \"norma:console\"\nmain {\nconsole.print(\"hello\")\n}\n"
    );
    // Required tokens may span physical lines, including comments and the path.
    assert_eq!(
        wrap_inline_statements(
            "import\nfrom \"norma:console\"\nconsole.print(\"ok\")",
            None
        )
        .expect("continued import"),
        "import\nfrom \"norma:console\"\nmain {\nconsole.print(\"ok\")\n}\n"
    );
    assert_eq!(
        wrap_inline_statements(
            "import # declaration\nfrom # path follows\n\"norma:console\" let {\n print\n}\nprint \"ok\"",
            None,
        )
        .expect("continued path and selective tail"),
        "import # declaration\nfrom # path follows\n\"norma:console\" let {\n print\n}\nmain {\nprint \"ok\"\n}\n"
    );
    assert_eq!(
        wrap_inline_statements(
            "importa\nex\n\"norma:console\"\nscribe \"salve\"",
            Some("la")
        )
        .expect("continued localized import"),
        "importa\nex\n\"norma:console\"\nincipit {\nscribe \"salve\"\n}\n"
    );
    assert_eq!(
        wrap_inline_statements("import\n{\n from = \"norma:console\"\n}\nprint \"x\"", None)
            .expect("continued record import"),
        "import\n{\n from = \"norma:console\"\n}\nmain {\nprint \"x\"\n}\n"
    );
    // The import keyword follows the active locale pack.
    assert_eq!(
        wrap_inline_statements("importa ex \"norma:console\"\nscribe \"salve\"", Some("la"),)
            .expect("la import hoist"),
        "importa ex \"norma:console\"\nincipit {\nscribe \"salve\"\n}\n"
    );
    // A braced import tail keeps its continuation lines with the declaration.
    assert_eq!(
        wrap_inline_statements(
            "import from \"norma:console\" let {\n    print\n}\nprint \"x\"",
            None,
        )
        .expect("braced import tail"),
        "import from \"norma:console\" let {\n    print\n}\nmain {\nprint \"x\"\n}\n"
    );
    // A record-form import spans lines until its braces close.
    assert_eq!(
        wrap_inline_statements(
            "import {\n    from = \"norma:console\"\n}\nprint \"x\"",
            None,
        )
        .expect("record import"),
        "import {\n    from = \"norma:console\"\n}\nmain {\nprint \"x\"\n}\n"
    );
    // A complete program pasted into `-c` keeps its entry block as an ordinary statement.
    assert_eq!(
        wrap_inline_statements(
            "import from \"norma:console\"\nmain {\n    console.print(\"hello\")\n}",
            None,
        )
        .expect("complete program"),
        "import from \"norma:console\"\nmain {\nmain {\n    console.print(\"hello\")\n}\n}\n"
    );
    // Statements before and after an import all land in the entry body, in order.
    assert_eq!(
        wrap_inline_statements(
            "let signed n ← 1\nimport from \"norma:console\"\nprint n",
            None,
        )
        .expect("import between statements"),
        "import from \"norma:console\"\nmain {\nlet signed n ← 1\nprint n\n}\n"
    );
    // Guillemet blocks span lines: an interior line that starts with the import keyword is
    // string payload, not a declaration, and stays in the entry body.
    assert_eq!(
        wrap_inline_statements("print «usage:\nimport from \"x\" runs the tool\n»", None,)
            .expect("guillemet payload line"),
        "main {\nprint «usage:\nimport from \"x\" runs the tool\n»\n}\n"
    );
    // A `«` inside a string literal does not open a guillemet block.
    assert_eq!(
        wrap_inline_statements(
            "print \"«\"\nimport from \"norma:console\"\nconsole.print(\"ok\")",
            None,
        )
        .expect("guillemet glyph in string"),
        "import from \"norma:console\"\nmain {\nprint \"«\"\nconsole.print(\"ok\")\n}\n"
    );
    // A brace inside a single-quoted ASCII literal does not increment brace depth.
    assert_eq!(
        wrap_inline_statements("console.print('{')\nimport from \"norma:console\"", None,)
            .expect("single-quoted brace before import"),
        "import from \"norma:console\"\nmain {\nconsole.print('{')\n}\n"
    );
    // An escaped apostrophe inside a single-quoted ASCII literal stays inside the literal
    // so a following brace still does not increment brace depth.
    assert_eq!(
        wrap_inline_statements("console.print('\\'{')\nimport from \"norma:console\"", None,)
            .expect("escaped apostrophe before brace"),
        "import from \"norma:console\"\nmain {\nconsole.print('\\'{')\n}\n"
    );
    // An escaped backslash closes the escape, so the following apostrophe ends the ASCII
    // literal and a real block brace after it remains structural.
    assert_eq!(
        wrap_inline_statements(
            "if c == '\\\\' {\n    import from \"nested\"\n}\nimport from \"norma:console\"",
            None,
        )
        .expect("escaped backslash closes ascii literal before real brace"),
        "import from \"norma:console\"\nmain {\nif c == '\\\\' {\n    import from \"nested\"\n}\n}\n"
    );
    // A single-quoted brace inside a block header leaves the real enclosing braces structural.
    assert_eq!(
        wrap_inline_statements(
            "if c == '{' {\n    import from \"nested\"\n}\nimport from \"norma:console\"",
            None,
        )
        .expect("single-quoted brace before real block brace"),
        "import from \"norma:console\"\nmain {\nif c == '{' {\n    import from \"nested\"\n}\n}\n"
    );
    // Single-quoted ASCII literals also shield `#` and `«`, while double-quoted strings shield `'`.
    assert_eq!(
        wrap_inline_statements("console.print('«')\nimport from \"norma:console\"", None,)
            .expect("guillemet glyph in ascii literal"),
        "import from \"norma:console\"\nmain {\nconsole.print('«')\n}\n"
    );
    assert_eq!(
        wrap_inline_statements(
            "if c == '#' {\n    import from \"nested\"\n}\nimport from \"norma:console\"",
            None,
        )
        .expect("hash in ascii literal before real brace"),
        "import from \"norma:console\"\nmain {\nif c == '#' {\n    import from \"nested\"\n}\n}\n"
    );
    assert_eq!(
        wrap_inline_statements(
            "if s == \"'\" {\n    import from \"nested\"\n}\nimport from \"norma:console\"",
            None,
        )
        .expect("apostrophe in double-quoted string before real brace"),
        "import from \"norma:console\"\nmain {\nif s == \"'\" {\n    import from \"nested\"\n}\n}\n"
    );
    // Backtick templates span lines. The whole example stays inside main; an interior
    // import-shaped line is template text. `-c` and `-c -` both call this wrapper.
    assert_eq!(
        wrap_inline_statements("print `start\nimport from \"norma:console\"\nend`", None,)
            .expect("backtick payload line"),
        "main {\nprint `start\nimport from \"norma:console\"\nend`\n}\n"
    );
    // A genuine import after the closing backtick still moves above main.
    assert_eq!(
        wrap_inline_statements(
            "print `start\nimport from \"norma:console\"\nend`\nimport from \"norma:console\"\nconsole.print(\"ok\")",
            None,
        )
        .expect("import after backtick"),
        "import from \"norma:console\"\nmain {\nprint `start\nimport from \"norma:console\"\nend`\nconsole.print(\"ok\")\n}\n"
    );
    // An escaped backtick is not the closer. Braces, quotes, and `#` inside the template
    // do not change depth or end the scan.
    assert_eq!(
        wrap_inline_statements(
            "print `start \\` {\n\"#\nimport from \"norma:console\"\nend`\nimport from \"norma:console\"",
            None,
        )
        .expect("escaped backtick delimiter"),
        "import from \"norma:console\"\nmain {\nprint `start \\` {\n\"#\nimport from \"norma:console\"\nend`\n}\n"
    );
    // Mixed LF and CRLF stay inside each retained span. One real import still hoists.
    let mixed = "import from \"norma:console\"\r\nconsole.print(«a\r\nb\nc»)";
    let wrapped = wrap_inline_statements(mixed, None).expect("crlf payload hoist");
    assert_eq!(
        wrapped,
        "import from \"norma:console\"\r\nmain {\nconsole.print(«a\r\nb\nc»)\n}\n"
    );
    let payload = wrapped
        .split_once('«')
        .and_then(|(_, rest)| rest.split_once('»'))
        .map(|(payload, _)| payload.as_bytes())
        .expect("guillemet payload");
    assert_eq!(payload, b"a\r\nb\nc");
}

#[test]
fn wrap_inline_statements_uses_locale_entry_keyword() {
    assert_eq!(
        wrap_inline_statements("print 1", None).expect("en default"),
        "main {\nprint 1\n}\n"
    );
    assert_eq!(
        wrap_inline_statements("scribe \"salve\"", Some("la")).expect("la"),
        "incipit {\nscribe \"salve\"\n}\n"
    );
    assert_eq!(
        wrap_inline_statements("写入 \"你好\"", Some("zh-Hans")).expect("zh-Hans"),
        "入口 {\n写入 \"你好\"\n}\n"
    );
    assert_eq!(
        wrap_inline_statements("اكتب \"مرحبا\"", Some("ar")).expect("ar"),
        "بداية {\nاكتب \"مرحبا\"\n}\n"
    );
    assert!(wrap_inline_statements("print 1", Some("no-such-locale")).is_err());
}
