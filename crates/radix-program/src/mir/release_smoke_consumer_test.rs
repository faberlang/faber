//! The release-archive Norma smoke consumer must compile and run.
//!
//! The release smoke gate (`scripta/smoke-test-release-archive`) runs a clean-environment
//! consumer that imports `norma:console`, `norma:text` and `norma:json` on the default engine
//! and expects `amor` and `{"n":42}`. The fixture first shipped with both `console.print`
//! calls inside the JSON parser's `do`/`catch` handler; the handler rule rejects that source
//! (E0879: a handler must match every handled call's error type, and `console.print` faults
//! with `fault.IoFault`), so `faber run` exited before printing anything and two `build-faber`
//! runs failed the gate. The live corpus fixtures now keep the console calls outside the JSON
//! handler, and these tests hold that line: they compile and execute the fixture sources
//! through the package MIR route on clif, so a fixture that stops compiling fails here before
//! any release build smokes it.
//!
//! The console leaf writes to the real process stdout even under a buffering host, so the
//! value oracles here use the host-routed `print` channel for the same source shape; the
//! corpus cases carry the console-level stdout oracle for `faber corpus`/`faber run`.

use super::*;
use radix_mir_interpreter::BufferHost;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn library_home() -> PathBuf {
    repo_root().join("lib")
}

/// The `+++ faber` section of a corpus case file, without the corpus-only sections.
fn faber_section(relative: &str) -> String {
    let file = fs::read_to_string(repo_root().join(relative))
        .unwrap_or_else(|err| panic!("read {relative}: {err}"));
    let source = file
        .split("+++ faber\n")
        .nth(1)
        .unwrap_or_else(|| panic!("{relative} has no +++ faber section"));
    source
        .split("+++ text stdout")
        .next()
        .unwrap_or_else(|| panic!("{relative} has no +++ text stdout oracle"))
        .to_owned()
}

/// The `+++ text stdout` oracle lines of a corpus case file.
fn stdout_oracle(relative: &str) -> Vec<String> {
    let file = fs::read_to_string(repo_root().join(relative))
        .unwrap_or_else(|err| panic!("read {relative}: {err}"));
    let oracle = file
        .split("+++ text stdout\n")
        .nth(1)
        .unwrap_or_else(|| panic!("{relative} has no +++ text stdout oracle"));
    oracle
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

/// Write a package shaped like the release smoke's Norma consumer fixture: an external
/// manifest selecting the clif target and the `en` locale, and a headerless entry source.
/// The returned guard owns the fixture tree and must stay alive while the entry is used.
fn write_consumer_package(label: &str, source: &str) -> (crate::test_support::TestDir, PathBuf) {
    let dir = crate::test_support::test_temp_dir(label);
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "smoke-norma"
version = "0.0.0"

[paths]
source = "src"
entry = "main.fab"

[build]
target = "clif"
kind = "bin"

[locale]
locale = "en"
"#,
    )
    .expect("write faber.toml");
    let entry = src.join("main.fab");
    fs::write(&entry, source).expect("write entry");
    (dir, entry)
}

/// The consumer source with the console calls on the host-routed `print` channel, so the
/// buffered host observes the same values the release smoke expects on stdout.
const PRINT_CHANNEL_CONSUMER: &str = r#"import from "norma:console"
import from "norma:text"
import from "norma:json"

main {
    print text.reverse("roma")

    mut string output ← ""

    do {
        let json doc ← json.parse("{\"n\":42}")
        output ← json.stringify(doc)
    }
    catch err {
        output ← "parse failed"
    }

    print output
}
"#;

/// The malformed-JSON consumer on the `print` channel: the catch arm must fire and its
/// value must reach stdout.
const PRINT_CHANNEL_INVALID_JSON: &str = r#"import from "norma:console"
import from "norma:json"

main {
    mut string output ← "unexpected success"

    do {
        let json doc ← json.parse("{]")
        output ← json.stringify(doc)
    }
    catch err {
        output ← "parse failed"
    }

    print output
}
"#;

fn run_consumer_on_clif(
    label: &str,
    source: &str,
) -> (
    crate::test_support::TestDir,
    BufferHost,
    Result<(), Vec<Diagnostic>>,
) {
    let (dir, entry) = write_consumer_package(label, source);
    let config = Config::default()
        .with_library_home(library_home())
        .with_target(radix_module::codegen::Target::MirClif);
    let mut host = BufferHost::default();
    let result = run_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        &mut host,
    );
    (dir, host, result)
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_consumer_case_links_and_runs_on_clif() {
    let relative = "corpus/behavior/release-archive-norma-consumer/main.fab";
    let (_dir, _host, result) =
        run_consumer_on_clif("release-smoke-consumer", &faber_section(relative));
    result
        .unwrap_or_else(|diagnostics| panic!("consumer should link and execute: {diagnostics:?}"));
    assert_eq!(
        stdout_oracle(relative),
        ["amor".to_owned(), "{\"n\":42}".to_owned()],
        "the fixture oracle must stay the smoke gate's expected output"
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_consumer_prints_text_and_json_results() {
    let (_dir, host, result) =
        run_consumer_on_clif("release-smoke-consumer-values", PRINT_CHANNEL_CONSUMER);
    result
        .unwrap_or_else(|diagnostics| panic!("consumer should link and execute: {diagnostics:?}"));
    assert_eq!(host.stdout_lines, ["amor", "{\"n\":42}"]);
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_json_escapes_and_invalid_escapes() {
    let source = r#"import from "norma:json"

main {
    do {
        let json doc ← json.parse("{\"s\":\"\\n\\u0041\"}")
        print json.stringify(doc)
    }
    catch err {
        print "unexpected failure"
    }

    do {
        let json doc ← json.parse("{\"s\":\"\\q\"}")
        print json.stringify(doc)
    }
    catch err {
        print "invalid escape"
    }

    do {
        let json doc ← json.parse("{\"s\":\"\\u00X1\"}")
        print json.stringify(doc)
    }
    catch err {
        print "invalid unicode"
    }
}
"#;
    let (_dir, host, result) = run_consumer_on_clif("release-smoke-json-escapes", source);
    result
        .unwrap_or_else(|diagnostics| panic!("consumer should link and execute: {diagnostics:?}"));
    assert_eq!(
        host.stdout_lines,
        [r#"{"s":"\nA"}"#, "invalid escape", "invalid unicode"]
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_invalid_json_case_links_and_runs_on_clif() {
    let relative = "corpus/behavior/release-archive-norma-invalid-json/main.fab";
    let (_dir, _host, result) =
        run_consumer_on_clif("release-smoke-invalid-json", &faber_section(relative));
    result
        .unwrap_or_else(|diagnostics| panic!("consumer should link and execute: {diagnostics:?}"));
    assert_eq!(
        stdout_oracle(relative),
        ["parse failed".to_owned()],
        "the invalid-JSON fixture oracle must keep expecting the catch value"
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_invalid_json_prints_the_catch_value() {
    let (_dir, host, result) = run_consumer_on_clif(
        "release-smoke-invalid-json-values",
        PRINT_CHANNEL_INVALID_JSON,
    );
    result
        .unwrap_or_else(|diagnostics| panic!("consumer should link and execute: {diagnostics:?}"));
    assert_eq!(host.stdout_lines, ["parse failed"]);
}
