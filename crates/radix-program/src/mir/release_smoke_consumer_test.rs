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
//! The console leaf writes to the real process stdout even under a buffering host. An
//! isolated test process captures the actual corpus fixture's console output; the other
//! value oracles use the host-routed `print` channel for the same source shape.

use super::clif_harness_test::{ClifPackageOutput, ClifPackageRequest, run_package_clif_jit};
use super::*;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn library_home() -> PathBuf {
    repo_root().join("native")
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
) -> (crate::test_support::TestDir, ClifPackageOutput) {
    let (dir, entry) = write_consumer_package(label, source);
    let out =
        run_package_clif_jit(&ClifPackageRequest::entry(&entry).with_library_home(library_home()));
    (dir, out)
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_consumer_case_links_and_runs_on_clif() {
    let relative = "corpus/behavior/release-archive-norma-consumer/main.fab";
    let (_dir, out) = run_consumer_on_clif("release-smoke-consumer", &faber_section(relative));
    let lines = out.assert_ok();
    assert_eq!(
        lines,
        &["amor", "{\"n\":42}"],
        "the fixture must print the smoke gate's expected output"
    );
    assert_eq!(
        stdout_oracle(relative),
        ["amor".to_owned(), "{\"n\":42}".to_owned()],
        "the fixture oracle must stay the smoke gate's expected output"
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_consumer_with_stamped_norma() {
    let _guard = crate::test_support::CACHE_HIT_SERIAL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = repo_root();
    let fixture = crate::test_support::test_temp_dir("release-smoke-stamped-norma");
    let (home, _) =
        crate::norma_precompile::tests::stage_stamped_norma_home(fixture.as_ref(), &root);
    let relative = "corpus/behavior/release-archive-norma-consumer/main.fab";
    let (_dir, entry) = write_consumer_package("release-smoke-stamped", &faber_section(relative));
    let mut request = ClifPackageRequest::entry(&entry)
        .with_library_home(home)
        .with_host_kernels();
    request.require_cache_hits = true;
    let out = run_package_clif_jit(&request);
    assert_eq!(out.assert_ok(), &["amor", "{\"n\":42}"]);
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_consumer_prints_text_and_json_results() {
    let (_dir, out) = run_consumer_on_clif("release-smoke-consumer-values", PRINT_CHANNEL_CONSUMER);
    assert_eq!(out.assert_ok(), &["amor", "{\"n\":42}"]);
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
    let (_dir, out) = run_consumer_on_clif("release-smoke-json-escapes", source);
    assert_eq!(
        out.assert_ok(),
        &[r#"{"s":"\nA"}"#, "invalid escape", "invalid unicode"]
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_invalid_json_case_links_and_runs_on_clif() {
    let relative = "corpus/behavior/release-archive-norma-invalid-json/main.fab";
    let (_dir, out) = run_consumer_on_clif("release-smoke-invalid-json", &faber_section(relative));
    assert_eq!(out.assert_ok(), &["parse failed"]);
    assert_eq!(
        stdout_oracle(relative),
        ["parse failed".to_owned()],
        "the invalid-JSON fixture oracle must keep expecting the catch value"
    );
}

#[cfg(feature = "mir-clif")]
#[test]
fn release_smoke_invalid_json_prints_the_catch_value() {
    let (_dir, out) = run_consumer_on_clif(
        "release-smoke-invalid-json-values",
        PRINT_CHANNEL_INVALID_JSON,
    );
    assert_eq!(out.assert_ok(), &["parse failed"]);
}

#[cfg(feature = "mir-clif")]
#[test]
fn stdlib_aliases_and_empty_matmul_corpus_run_on_clif() {
    let relative = "corpus/behavior/faber-stdlib/dual-faber-and-norma-import/main.fab";
    let source = faber_section(relative);
    for source in [source.clone(), source.replace(
        "import from \"faber:console\" let fab_console\nimport from \"norma:console\" let norma_console",
        "import from \"norma:console\" let norma_console\nimport from \"faber:console\" let fab_console",
    )] {
        let (_dir, out) = run_consumer_on_clif("faber-stdlib-corpus", &source);
        assert_eq!(out.assert_ok(), stdout_oracle(relative));
    }
    for relative in [
        "corpus/behavior/faber-stdlib/faber-console-and-json/main.fab",
        "corpus/behavior/device-programs/empty-batched-matmul/main.fab",
    ] {
        let (_dir, entry) =
            write_consumer_package("corpus-stdlib-device", &faber_section(relative));
        let request = ClifPackageRequest::entry(&entry)
            .with_library_home(library_home())
            .with_host_kernels();
        let out = run_package_clif_jit(&request);
        assert_eq!(out.assert_ok(), stdout_oracle(relative), "{relative}");
    }
    let relative = "corpus/behavior/generic-call/projection-infer-unique/main.fab";
    let (_dir, entry) = write_consumer_package("projection-unique", &faber_section(relative));
    let request = ClifPackageRequest::entry(&entry)
        .with_library_home(library_home())
        .with_latin_locale();
    let out = run_package_clif_jit(&request);
    assert_eq!(out.assert_ok(), stdout_oracle(relative), "{relative}");

    let conflict = source.replace("faber:console", "norma:console");
    let (_dir, out) = run_consumer_on_clif("faber-stdlib-conflict", &conflict);
    assert!(out.prepare_failed, "{out:?}");
    assert!(
        out.stderr.contains("library_conflicting_aliases"),
        "{out:?}"
    );
}
