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
        "--device=auto",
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
            device: Some(DeviceChoice::Auto),
            args: vec!["-e".to_owned(), "trailing".to_owned()],
        })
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
    assert!(version_text("fsh").starts_with("fsh "));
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
