use crate::cli::{Cli, Command};
use clap::Parser;
use std::path::{Path, PathBuf};

fn parsed_command(argv: &[&str]) -> Command {
    Cli::try_parse_from(argv)
        .unwrap_or_else(|error| panic!("parse {}: {error}", argv.join(" ")))
        .command
        .expect("subcommand")
}

#[test]
fn source_policy_flags_are_shared_and_default_to_manifest_policy() {
    let commands = [
        vec!["faber", "check", "main.fab"],
        vec!["faber", "build", "main.fab"],
        vec!["faber", "run", "main.fab"],
        vec!["faber", "test", "main.fab"],
        vec!["faber", "emit", "main.fab"],
        vec!["faber", "doc", "main.fab"],
        vec!["faber", "cost", "main.fab"],
    ];
    for argv in commands {
        let parsed = Cli::try_parse_from(argv.clone())
            .unwrap_or_else(|error| panic!("parse {}: {error}", argv.join(" ")));
        let source = match parsed.command.expect("subcommand") {
            Command::Check(args) => args.source,
            Command::Build(args) => args.source,
            Command::Run(args) => args.source,
            Command::Test(args) => args.source,
            Command::Emit(args) => args.source,
            Command::Doc(args) => args.source,
            Command::Cost(args) => args.source,
            other => panic!("unexpected command {other:?}"),
        };
        assert_eq!(source.locale, None, "{} preserves reader defaults", argv[1]);
        assert_eq!(
            source.diagnostics_locale, None,
            "{} preserves diagnostic defaults",
            argv[1]
        );

        let parsed = Cli::try_parse_from([
            argv[0],
            argv[1],
            "--locale",
            "la",
            "--diagnostics-locale",
            "th-TH",
            argv[2],
        ])
        .unwrap_or_else(|error| panic!("parse shared policy for {}: {error}", argv[1]));
        let source = match parsed.command.expect("subcommand") {
            Command::Check(args) => args.source,
            Command::Build(args) => args.source,
            Command::Run(args) => args.source,
            Command::Test(args) => args.source,
            Command::Emit(args) => args.source,
            Command::Doc(args) => args.source,
            Command::Cost(args) => args.source,
            other => panic!("unexpected command {other:?}"),
        };
        assert_eq!(source.locale.as_deref(), Some("la"));
        assert_eq!(source.diagnostics_locale.as_deref(), Some("th-TH"));
    }
}

#[test]
fn source_policy_library_home_routes_cover_explicit_manifest_and_multiple_inputs() {
    let explicit_routes: Vec<(Vec<&str>, PathBuf)> = vec![
        (
            vec![
                "faber",
                "doc",
                "--library-home",
                "/explicit",
                "pkg/main.fab",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "cost",
                "--library-home",
                "/explicit",
                "pkg/main.fab",
                "pkg/other.fab",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "corpus",
                "pkg/main.fab",
                "--library-home",
                "/explicit",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "perf",
                "pkg/main.fab",
                "--library-home",
                "/explicit",
            ],
            PathBuf::from("pkg/main.fab"),
        ),
        (
            vec![
                "faber",
                "convert",
                "--to",
                "en",
                "--library-home",
                "/explicit",
                "a.fab",
                "b.fab",
            ],
            PathBuf::from("a.fab"),
        ),
    ];
    for (argv, expected_probe) in explicit_routes {
        let command = parsed_command(&argv);
        let (flag, probe) = command.library_home_inputs();
        assert_eq!(flag.as_deref(), Some(Path::new("/explicit")), "{command:?}");
        assert_eq!(
            probe.as_deref(),
            Some(expected_probe.as_path()),
            "{command:?}"
        );
    }

    let manifest = tempfile::tempdir().expect("manifest package");
    let home = manifest.path().join("providers");
    std::fs::create_dir_all(manifest.path().join("src")).expect("source root");
    std::fs::write(
        manifest.path().join("faber.toml"),
        format!("[paths]\nlibrary_home = {:?}\n", home),
    )
    .expect("write manifest");
    let input = manifest.path().join("src/main.fab");
    let other = manifest.path().join("src/other.fab");
    let directory = manifest.path().to_str().expect("manifest path utf8");
    let input_text = input.to_str().expect("input path utf8");
    let other_text = other.to_str().expect("second path utf8");
    let manifest_routes = [
        vec!["faber".to_owned(), "doc".to_owned(), input_text.to_owned()],
        vec![
            "faber".to_owned(),
            "cost".to_owned(),
            input_text.to_owned(),
            other_text.to_owned(),
        ],
        vec![
            "faber".to_owned(),
            "corpus".to_owned(),
            input_text.to_owned(),
        ],
        vec!["faber".to_owned(), "perf".to_owned(), directory.to_owned()],
        vec![
            "faber".to_owned(),
            "convert".to_owned(),
            "--to".to_owned(),
            "en".to_owned(),
            input_text.to_owned(),
            other_text.to_owned(),
        ],
    ];
    for argv in manifest_routes {
        let command = Cli::try_parse_from(argv.clone())
            .unwrap_or_else(|error| panic!("parse {}: {error}", argv.join(" ")))
            .command
            .expect("subcommand");
        let (flag, probe) = command.library_home_inputs();
        assert_eq!(flag, None, "manifest fallback remains active: {command:?}");
        let expected_probe = if argv.get(1).is_some_and(|name| name == "perf") {
            manifest.path()
        } else {
            input.as_path()
        };
        assert_eq!(probe.as_deref(), Some(expected_probe), "{command:?}");
    }

    // Convert is a multi-input command: every path remains available to its per-input resolver,
    // while the initial ambient probe is the first one.
    let Command::Convert(args) = parsed_command(&[
        "faber",
        "convert",
        "--to",
        "en",
        "--library-home",
        "/explicit",
        "a.fab",
        "b.fab",
    ]) else {
        panic!("expected convert")
    };
    assert_eq!(args.paths, [PathBuf::from("a.fab"), PathBuf::from("b.fab")]);
    assert_eq!(
        args.library.library_home.as_deref(),
        Some(Path::new("/explicit"))
    );
}

struct LibraryHomeReset;

impl Drop for LibraryHomeReset {
    fn drop(&mut self) {
        radix::program::set_configured_library_home(None);
        radix::program::set_norma_fallback_library_home(None);
    }
}

#[test]
fn source_policy_explicit_and_manifest_home_precedence_is_applied_per_input() {
    let _reset = LibraryHomeReset;
    let manifest = tempfile::tempdir().expect("manifest package");
    let manifest_home = manifest.path().join("manifest-home");
    std::fs::write(
        manifest.path().join("faber.toml"),
        format!("[paths]\nlibrary_home = {:?}\n", manifest_home),
    )
    .expect("write manifest");
    let first = manifest.path().join("first.fab");
    let second = manifest.path().join("second.fab");
    let explicit = manifest.path().join("explicit-home");
    for input in [&first, &second] {
        faber_cli::library::reconfigure_library_home_for_input_with_override(
            Some(&explicit),
            input,
            false,
        );
        assert_eq!(
            radix::program::configured_library_home_setting(),
            Some(explicit.clone()),
            "the explicit override wins for every input"
        );
    }
    faber_cli::library::reconfigure_library_home_for_input_with_override(None, &first, false);
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(manifest_home),
        "the nearest manifest home applies when the explicit override is absent"
    );

    let root = tempfile::tempdir().expect("packages");
    let first = root.path().join("first");
    let second = root.path().join("second");
    let no_home = root.path().join("no-home");
    for directory in [&first, &second, &no_home] {
        std::fs::create_dir_all(directory).expect("package directory");
    }
    for directory in [&first, &second] {
        std::fs::write(
            directory.join("faber.toml"),
            "[paths]\nlibrary_home = 'providers'\n",
        )
        .expect("manifest");
    }
    // A nearest manifest without a home must not retain the preceding input's home.
    std::fs::write(no_home.join("faber.toml"), "[paths]\n").expect("empty paths");
    let explicit = root.path().join("override");
    for directory in [&first, &second] {
        let input = directory.join("main.fab");
        faber_cli::library::reconfigure_library_home_for_input_with_override(None, &input, true);
        assert_eq!(
            radix::program::configured_library_home_setting(),
            Some(directory.join("providers"))
        );
        faber_cli::library::reconfigure_library_home_for_input_with_override(
            Some(&explicit),
            &input,
            true,
        );
        assert_eq!(
            radix::program::configured_library_home_setting(),
            Some(explicit.clone())
        );
        assert!(radix::program::norma_fallback_library_home_setting().is_some());
    }
    faber_cli::library::reconfigure_library_home_for_input_with_override(
        None,
        &no_home.join("main.fab"),
        true,
    );
    let embedded =
        radix::program::norma_fallback_library_home_setting().expect("embedded fallback");
    assert_eq!(
        radix::program::configured_library_home_setting(),
        Some(embedded)
    );
}

#[test]
fn source_policy_convert_preserves_from_locale() {
    let command = parsed_command(&[
        "faber",
        "convert",
        "--to",
        "en",
        "--from",
        "la",
        "source.fab",
    ]);
    let Command::Convert(args) = command else {
        panic!("expected convert")
    };
    assert_eq!(args.from.as_deref(), Some("la"));
}

#[test]
fn source_policy_mir_inspection_accepts_home_in_both_routes() {
    for argv in [
        vec!["faber", "mir", "main.fab", "--library-home", "/explicit"],
        vec![
            "faber",
            "debug",
            "mir",
            "main.fab",
            "--library-home",
            "/explicit",
        ],
    ] {
        let command = parsed_command(&argv);
        let args = match &command {
            Command::Mir(args) => args,
            Command::Debug(args) => match &args.command {
                crate::cli::DebugCommand::Mir(args) => args,
                other => panic!("unexpected debug command {other:?}"),
            },
            other => panic!("unexpected command {other:?}"),
        };
        assert_eq!(
            args.library.library_home.as_deref(),
            Some(Path::new("/explicit"))
        );
        assert_eq!(args.input.input, ["main.fab"]);
        assert_eq!(
            command.library_home_inputs(),
            (
                Some(PathBuf::from("/explicit")),
                Some(PathBuf::from("main.fab"))
            )
        );
    }
}
