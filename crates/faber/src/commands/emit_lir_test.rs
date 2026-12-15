use std::fs::{self, File};

use faber_cli::{exit_status, package};
use radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES;

use super::imp::refresh_portable_lir_cache_file;
use crate::commands::source::read_source_file_with_limit;

const LIR_FIXTURE: &str = concat!(
    "+++ toml\n",
    "locale = \"la\"\n",
    "\n",
    "+++ faber\n",
    "# multi-byte UTF-8 comment: →\n",
    "functio saluta() {}\n",
);

fn test_config() -> radix::module::driver::Config {
    package::product_locale_base().with_target(radix::module::codegen::Target::MirStepper)
}

#[test]
fn portable_lir_cache_respects_source_byte_limit() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Oversized input at the production 64 MiB limit is rejected before analysis without touching the file.
    let oversized_sparse = dir.path().join("oversized-sparse.fab");
    let sparse_len = MAX_PACKAGE_SOURCE_BYTES + 1;
    let file = File::create(&oversized_sparse).expect("create sparse file");
    file.set_len(sparse_len).expect("size sparse file");
    drop(file);

    let err = refresh_portable_lir_cache_file(&oversized_sparse, MAX_PACKAGE_SOURCE_BYTES, || {
        panic!("config must not be built for oversized input")
    })
    .expect_err("oversized sparse input must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    let combined = err.messages.join("\n");
    assert!(
        combined.contains(&MAX_PACKAGE_SOURCE_BYTES.to_string()),
        "diagnostic should name the byte limit: {combined}"
    );
    assert_eq!(
        fs::metadata(&oversized_sparse).expect("metadata").len(),
        sparse_len,
        "oversized sparse input must stay untouched"
    );

    // 2. Oversized input against a small injected limit fails without touching the file.
    let small_oversized = dir.path().join("small-oversized.fab");
    fs::write(&small_oversized, LIR_FIXTURE).expect("write fixture");
    let fixture_bytes = u64::try_from(LIR_FIXTURE.len()).expect("fixture len");
    let err = refresh_portable_lir_cache_file(&small_oversized, fixture_bytes - 1, || {
        panic!("config must not be built for oversized input")
    })
    .expect_err("input 1 byte over limit must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert_eq!(
        fs::read(&small_oversized).expect("read back"),
        LIR_FIXTURE.as_bytes(),
        "oversized input must remain unmodified"
    );

    // 3. Measure exact refreshed UTF-8 byte length on a probe file.
    let probe = dir.path().join("probe.fab");
    fs::write(&probe, LIR_FIXTURE).expect("write probe");
    refresh_portable_lir_cache_file(&probe, MAX_PACKAGE_SOURCE_BYTES, test_config)
        .expect("probe refresh succeeds");
    let probe_text = fs::read_to_string(&probe).expect("read probe");
    let refreshed_bytes = u64::try_from(probe_text.len()).expect("refreshed byte len");
    let refreshed_chars = u64::try_from(probe_text.chars().count()).expect("refreshed char len");
    assert!(
        refreshed_bytes > fixture_bytes,
        "spliced LIR cache must grow the source file"
    );
    assert!(
        refreshed_bytes > refreshed_chars + 1,
        "fixture must carry multi-byte UTF-8 so byte length exceeds char count"
    );

    // 4. Legal input whose splice crosses the limit by 1 UTF-8 byte fails without modifying the file.
    let boundary = dir.path().join("boundary.fab");
    fs::write(&boundary, LIR_FIXTURE).expect("write boundary");
    let err = refresh_portable_lir_cache_file(&boundary, refreshed_bytes - 1, test_config)
        .expect_err("splice 1 byte over limit must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    let combined = err.messages.join("\n");
    assert!(
        combined.contains(&refreshed_bytes.to_string())
            && combined.contains(&(refreshed_bytes - 1).to_string()),
        "diagnostic should report refreshed size and limit: {combined}"
    );
    assert_eq!(
        fs::read(&boundary).expect("read after splice refusal"),
        LIR_FIXTURE.as_bytes(),
        "refused splice must leave source intact"
    );

    // 5. Legal input at exact input equality whose splice crosses the limit fails without modifying the file.
    let err = refresh_portable_lir_cache_file(&boundary, fixture_bytes, test_config)
        .expect_err("exact-limit input whose splice grows must be refused");
    assert_eq!(err.status, exit_status::DATA_ERROR);
    assert_eq!(
        fs::read(&boundary).expect("read after exact-input refusal"),
        LIR_FIXTURE.as_bytes(),
        "refused splice on exact-limit input must leave source intact"
    );

    // 6. Equality at the refreshed limit is allowed.
    refresh_portable_lir_cache_file(&boundary, refreshed_bytes, test_config)
        .expect("exact refreshed byte limit must succeed");
    let after_refresh = fs::read(&boundary).expect("read refreshed");
    assert_eq!(
        u64::try_from(after_refresh.len()).expect("written len"),
        refreshed_bytes
    );
    let after_refresh_str = String::from_utf8(after_refresh.clone()).expect("utf-8");
    let split = radix::module::driver::split_frontmatter(&after_refresh_str).expect("split");
    assert!(split.lir_section().is_some(), "stamped LIR section written");

    // 7. Fresh hit at exact limit stays byte-identical.
    refresh_portable_lir_cache_file(&boundary, refreshed_bytes, test_config)
        .expect("fresh hit at exact limit must succeed");
    assert_eq!(
        fs::read(&boundary).expect("read after fresh hit"),
        after_refresh,
        "fresh hit must leave file byte-identical"
    );

    // 8. Standalone emit can read back the refreshed file through the bounded source reader.
    let read_back = read_source_file_with_limit(&boundary, refreshed_bytes)
        .expect("bounded source reader must accept exact-limit refreshed file");
    let emitted = radix::services::emit_portable_lir_document(
        &boundary.display().to_string(),
        &read_back,
        test_config(),
    )
    .expect("standalone emit must succeed on refreshed file");
    assert!(
        emitted.text.starts_with("+++ sexp lir\n"),
        "{}",
        emitted.text
    );
    assert!(emitted.text.contains("(schema 1)"), "{}", emitted.text);
    assert!(emitted.text.contains("\"saluta\""), "{}", emitted.text);
}

#[test]
fn emit_lir_links_norma_console_print_and_format() {
    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("console_probe.fab");
    fs::write(
        &src,
        concat!(
            "+++ toml\n",
            "locale = \"en\"\n\n",
            "+++ faber\n",
            "import from \"norma:console\"\n\n",
            "main {\n",
            "    console.out ⇇ \"hello\\n\"\n",
            "    console.out ⇇ \"val=§\\n\"(42)\n",
            "    console.print(\"hi\")\n",
            "}\n",
        ),
    )
    .expect("write probe");
    let mut config = test_config();
    config.norma_fallback_home = Some(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("lib")
            .join("norma")
            .join("src"),
    );
    let document = package::with_interpreted_lowered_package_mir(&config, &src, |lowered| {
        radix::services::lower_validated_mir_to_lir_document(&lowered.validated)
    })
    .expect("package MIR")
    .expect("lower linked Norma console MIR to LIR");

    assert!(document.starts_with("+++ sexp lir\n"), "{document}");
    assert!(document.contains("(schema 1)"), "{document}");
    for expected in [
        "\"print\"",
        "\"sink\"",
        "__faber_rt_v1_text_i64",
        "__faber_rt_v1_text_concat",
    ] {
        assert!(
            document.contains(expected),
            "expected `{expected}` in emitted LIR document"
        );
    }
}
