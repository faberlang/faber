use super::*;
use std::path::PathBuf;
use std::process::Command;

fn embedded_entry_and_source(id: &str) -> (&'static CorpusEntryMeta, &'static str) {
    let entry = embedded_corpus::resolve_entry(id)
        .unwrap_or_else(|err| panic!("embedded corpus entry '{id}' must resolve: {err}"));
    let raw = embedded_corpus::read_source(entry)
        .unwrap_or_else(|err| panic!("embedded corpus entry '{id}' must read: {err}"));
    assert!(
        raw.contains("\"norma:console\""),
        "test fixture '{id}' must import norma:console"
    );
    (entry, raw)
}

#[test]
fn render_entry_source_converts_norma_console_entry_to_latin_and_translated_locales() {
    let (entry, raw) = embedded_entry_and_source("reference/conformance/anchors/anchors.fab");
    assert_eq!(entry.locale, "en");

    for (target_locale, expected_import, expected_main) in [
        ("la", "importa ex \"norma:console\"", "incipit {"),
        ("de", "importiere aus \"norma:console\"", "start {"),
        ("fr", "importer de \"norma:console\"", "principal {"),
        ("es", "importar desde \"norma:console\"", "inicio {"),
    ] {
        let rendered =
            render_entry_source(entry, raw, target_locale, true).unwrap_or_else(|(status, err)| {
                panic!(
                    "converting '{}' to '{target_locale}' failed with status {status}: {err}",
                    entry.id
                )
            });
        assert_eq!(rendered.rendered_locale, target_locale);
        assert_eq!(rendered.unconverted_note, None);
        assert!(
            rendered
                .source
                .contains(&format!("locale = \"{target_locale}\"")),
            "converted source for '{target_locale}' must update frontmatter locale:\n{}",
            rendered.source
        );
        assert!(
            rendered.source.contains(expected_import),
            "converted source for '{target_locale}' must emit '{expected_import}':\n{}",
            rendered.source
        );
        assert!(
            rendered.source.contains(expected_main),
            "converted source for '{target_locale}' must emit '{expected_main}':\n{}",
            rendered.source
        );
    }
}

#[test]
fn render_entry_source_converts_multi_norma_entries_to_latin_and_german() {
    let (multi_entry, multi_raw) =
        embedded_entry_and_source("reference/keyword/importa/default-minimal.fab");
    assert!(
        multi_raw.contains("\"norma:text\""),
        "default-minimal fixture must also import norma:text"
    );
    for (target_locale, expected_console, expected_text) in [
        (
            "la",
            "importa ex \"norma:console\"",
            "importa ex \"norma:text\"",
        ),
        (
            "de",
            "importiere aus \"norma:console\"",
            "importiere aus \"norma:text\"",
        ),
    ] {
        let multi_rendered = render_entry_source(multi_entry, multi_raw, target_locale, true)
            .unwrap_or_else(|(status, err)| {
                panic!("default-minimal to {target_locale} failed ({status}): {err}")
            });
        assert_eq!(multi_rendered.rendered_locale, target_locale);
        assert_eq!(multi_rendered.unconverted_note, None);
        assert!(
            multi_rendered.source.contains(expected_console),
            "converted source for '{target_locale}' must contain '{expected_console}':\n{}",
            multi_rendered.source
        );
        assert!(
            multi_rendered.source.contains(expected_text),
            "converted source for '{target_locale}' must contain '{expected_text}':\n{}",
            multi_rendered.source
        );
    }

    let (aux_entry, aux_raw) = embedded_entry_and_source("reference/keyword/importa/auxilium.fab");
    let aux_rendered = render_entry_source(aux_entry, aux_raw, "fr", true)
        .unwrap_or_else(|(status, err)| panic!("auxilium.fab to fr failed ({status}): {err}"));
    assert_eq!(aux_rendered.rendered_locale, "fr");
    assert!(
        aux_rendered
            .source
            .contains("importer de \"norma:console\"")
    );
}

/// Prove `cmd_show` succeeds when invoked from an arbitrary directory outside any
/// repo checkout (no on-disk `native/norma`) and even if a stale library home was
/// previously configured.
#[test]
fn cmd_show_converts_norma_console_entry_from_non_repo_cwd_without_on_disk_norma() {
    const CHILD_DIR: &str = "FABER_CORPUS_SHOW_ISOLATED_DIR";
    const CHILD_LOCALE: &str = "FABER_CORPUS_SHOW_ISOLATED_LOCALE";

    if let (Some(dir), Some(locale)) = (std::env::var_os(CHILD_DIR), std::env::var_os(CHILD_LOCALE))
    {
        let dir = PathBuf::from(dir);
        let locale = locale.to_string_lossy().into_owned();
        // Simulate a stale library home and fallback lacking `console.fab` (which
        // precede the in-tree fallback) so only embedded Norma can satisfy the import.
        radix::program::set_configured_library_home(Some(dir.join("stale")));
        radix::program::set_norma_fallback_library_home(Some(dir.join("stale")));
        cmd_show(&CorpusShowArgs {
            id: "reference/conformance/anchors/anchors.fab".to_owned(),
            locale: Some(locale),
            json: true,
        });
        return;
    }

    let scratch = tempfile::tempdir().expect("create isolated scratch dir");
    let work_dir = scratch.path().join("outside-repo");
    let cache_dir = scratch.path().join("cache");
    std::fs::create_dir_all(&work_dir).expect("create work dir");
    std::fs::create_dir_all(&cache_dir).expect("create cache dir");
    std::fs::create_dir_all(scratch.path().join("stale/norma/src"))
        .expect("create stale norma dir");

    for (target_locale, expected_import) in [
        ("la", "importa ex \"norma:console\""),
        ("de", "importiere aus \"norma:console\""),
    ] {
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "commands::corpus::embedded::tests::cmd_show_converts_norma_console_entry_from_non_repo_cwd_without_on_disk_norma",
                "--nocapture",
            ])
            .current_dir(&work_dir)
            .env(CHILD_DIR, scratch.path())
            .env(CHILD_LOCALE, target_locale)
            .env("HOME", scratch.path())
            .env("XDG_CACHE_HOME", &cache_dir)
            .output()
            .expect("spawn isolated cmd_show child");

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "isolated cmd_show --locale {target_locale} failed (exit {:?}):\nstderr:\n{stderr}",
            output.status.code()
        );
        assert!(
            stderr.trim().is_empty(),
            "isolated cmd_show --locale {target_locale} must produce clean stderr:\n{stderr}"
        );

        let stdout = String::from_utf8_lossy(&output.stdout);
        let json_start = stdout
            .find('{')
            .unwrap_or_else(|| panic!("expected JSON payload in stdout:\n{stdout}"));
        let json_end = stdout
            .rfind('}')
            .unwrap_or_else(|| panic!("expected closing brace in stdout:\n{stdout}"));
        let payload: serde_json::Value = serde_json::from_str(&stdout[json_start..=json_end])
            .unwrap_or_else(|err| panic!("parse cmd_show JSON payload: {err}\nstdout:\n{stdout}"));
        assert_eq!(payload["rendered_locale"], target_locale);
        let source = payload["source"]
            .as_str()
            .expect("JSON payload must carry converted source string");
        assert!(
            source.contains(expected_import),
            "JSON source for '{target_locale}' must contain '{expected_import}':\n{source}"
        );
    }
}
