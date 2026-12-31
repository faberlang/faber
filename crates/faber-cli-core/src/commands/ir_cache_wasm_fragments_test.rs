//! Unit and concurrency tests for parent-owned Wasm L3 fragment staging and publication (`#730`).

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use radix::program::ir_cache::{
    StorageBudget, TMP_DIR_NAME, V2CleanOutcome, V2GcOutcome, V2HeadRoute, V2Store,
    WASM_FRAG_STAGE_DIR_PREFIX, WASM_FRAGMENTS_DIR_NAME,
};
use tempfile::TempDir;

use super::ir_cache_wasm_fragments::{
    WasmFragmentSession, compute_fwlf_trailer, publish_staged_wasm_fragments, validate_fwlf_bytes,
};

const TEST_SCHEMA: u32 = radix_hir_fhir::SCHEMA_VERSION;
const OP_I32_CONST: u8 = 0x41;

fn emitter_hex(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn digest_hex(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn sym_ctx_hex(ch: char) -> String {
    std::iter::repeat_n(ch, 32).collect()
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    out.extend_from_slice(&(u32::try_from(bytes.len()).expect("len")).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn build_fwlf(
    format_version: u32,
    hir_schema: u32,
    module_digest: &str,
    unit_key: &str,
    sym_ctx_digest: &str,
    code: &[u8],
    relocs: &[(u32, u32, &str)],
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"FWLF");
    buf.extend_from_slice(&format_version.to_le_bytes());
    buf.extend_from_slice(&hir_schema.to_le_bytes());
    push_str(&mut buf, module_digest);
    push_str(&mut buf, unit_key);
    push_str(&mut buf, sym_ctx_digest);
    buf.extend_from_slice(&1u32.to_le_bytes()); // fn_count
    buf.extend_from_slice(&0u32.to_le_bytes()); // decl_idx
    buf.extend_from_slice(&42i64.to_le_bytes()); // def_id
    push_str(&mut buf, "default"); // policy_key
    buf.extend_from_slice(&0u32.to_le_bytes()); // type_idx
    buf.extend_from_slice(&0u32.to_le_bytes()); // locals_len
    buf.extend_from_slice(&(u32::try_from(code.len()).expect("code len")).to_le_bytes());
    buf.extend_from_slice(code);
    buf.extend_from_slice(&(u32::try_from(relocs.len()).expect("reloc len")).to_le_bytes());
    for &(pos, leb_len, text) in relocs {
        buf.extend_from_slice(&pos.to_le_bytes());
        buf.extend_from_slice(&leb_len.to_le_bytes());
        push_str(&mut buf, text);
    }
    let trailer = compute_fwlf_trailer(&buf);
    buf.extend_from_slice(&trailer);
    buf
}

fn valid_fwlf(module_digest: &str, sym_ctx_digest: &str) -> Vec<u8> {
    // `i32.const 0; end` with one valid string relocation at byte offset 1, length 1.
    build_fwlf(
        1,
        TEST_SCHEMA,
        module_digest,
        "pkg/src/mod.fab",
        sym_ctx_digest,
        &[OP_I32_CONST, 0x00, 0x0b],
        &[(1, 1, "hello")],
    )
}

fn valid_stage_files(dir: &Path, digest: &str, sym_ctx: &str) -> Vec<u8> {
    let bytes = valid_fwlf(digest, sym_ctx);
    fs::write(dir.join(format!("{digest}.fwlf")), &bytes).expect("write valid staged fragment");
    bytes
}

#[test]
fn session_publishes_valid_fragments_reserves_budget_and_cleans_stage_dir() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let emitter = emitter_hex('e');
    let d1 = digest_hex('1');
    let d2 = digest_hex('2');
    let sym = sym_ctx_hex('a');
    let budget = StorageBudget::new(1024 * 1024, Duration::from_secs(3600));

    // Normal exit: publishes valid staged fragments, updates budget-state.json, deletes stage dir.
    let session =
        WasmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::wasm_build())
            .expect("open session");
    let stage_dir = session.stage_dir().to_path_buf();
    assert!(stage_dir.is_dir());
    let b1 = valid_stage_files(&stage_dir, &d1, &sym);
    let b2 = valid_stage_files(&stage_dir, &d2, &sym);
    // Leftover child temp file must be ignored and cleaned up.
    fs::write(stage_dir.join(format!("{d1}.fwlf.tmp-999")), b"partial").expect("write partial");

    let report = session.finish_and_publish();
    assert_eq!(report.published, 2);
    assert_eq!(report.skipped_existing, 0);
    assert_eq!(report.rejected, 0);
    assert!(!report.budget_skipped);
    assert!(!report.oversize_skipped);
    assert!(
        !stage_dir.exists(),
        "stage dir must be cleaned up on finish"
    );

    let frag_dir = cache_root.join(WASM_FRAGMENTS_DIR_NAME).join(&emitter);
    assert_eq!(fs::read(frag_dir.join(format!("{d1}.fwlf"))).unwrap(), b1);
    assert_eq!(fs::read(frag_dir.join(format!("{d2}.fwlf"))).unwrap(), b2);

    let store = V2Store::new(&cache_root);
    let state = store
        .read_budget_state()
        .expect("read budget state")
        .expect("budget state created by reserve_budget");
    assert_eq!(state.pending_reserved_bytes(), 0);

    // Early drop (simulating child failure or parent error): RAII guard removes stage dir
    // without publishing anything.
    let d3 = digest_hex('3');
    let session2 =
        WasmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::wasm_build())
            .expect("open session 2");
    let stage_dir2 = session2.stage_dir().to_path_buf();
    valid_stage_files(&stage_dir2, &d3, &sym);
    drop(session2);
    assert!(!stage_dir2.exists(), "stage dir must be cleaned up on drop");
    assert!(!frag_dir.join(format!("{d3}.fwlf")).exists());
}

#[test]
fn rejects_corrupt_truncated_bad_checksum_bad_reloc_and_symlink_staged_files() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let emitter = emitter_hex('e');
    let sym = sym_ctx_hex('a');
    let good = digest_hex('1');
    let budget = StorageBudget::new(1024 * 1024, Duration::from_secs(3600));

    let session =
        WasmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::wasm_build())
            .expect("open session");
    let stage_dir = session.stage_dir().to_path_buf();

    // 1. Valid file that MUST be published.
    let good_bytes = valid_stage_files(&stage_dir, &good, &sym);

    // 2. Corrupt payload byte (bad checksum).
    let d_payload = digest_hex('2');
    let mut bad_payload = valid_fwlf(&d_payload, &sym);
    bad_payload[15] ^= 0xFF;
    fs::write(stage_dir.join(format!("{d_payload}.fwlf")), bad_payload).unwrap();

    // 3. Flipped trailer byte.
    let d_trailer = digest_hex('3');
    let mut bad_trailer = valid_fwlf(&d_trailer, &sym);
    *bad_trailer.last_mut().unwrap() ^= 0x01;
    fs::write(stage_dir.join(format!("{d_trailer}.fwlf")), bad_trailer).unwrap();

    // 4. Truncated file.
    let d_trunc = digest_hex('4');
    let full = valid_fwlf(&d_trunc, &sym);
    fs::write(
        stage_dir.join(format!("{d_trunc}.fwlf")),
        &full[..full.len() / 2],
    )
    .unwrap();

    // 5. Trailing garbage before trailer (valid checksum, fails exact EOF).
    let d_trail_g = digest_hex('5');
    let mut with_garbage = valid_fwlf(&d_trail_g, &sym);
    let payload_end = with_garbage.len() - 16;
    with_garbage.insert(payload_end, 0xAB);
    let payload_len = with_garbage.len() - 16;
    let new_trailer = compute_fwlf_trailer(&with_garbage[..payload_len]);
    with_garbage[payload_len..].copy_from_slice(&new_trailer);
    fs::write(stage_dir.join(format!("{d_trail_g}.fwlf")), with_garbage).unwrap();

    // 6. Bad format version (valid checksum).
    let d_fmt = digest_hex('6');
    let bad_fmt = build_fwlf(
        99,
        TEST_SCHEMA,
        &d_fmt,
        "u",
        &sym,
        &[OP_I32_CONST, 0, 0x0b],
        &[],
    );
    fs::write(stage_dir.join(format!("{d_fmt}.fwlf")), bad_fmt).unwrap();

    // 7. Bad HIR schema version (valid checksum).
    let d_schema = digest_hex('7');
    let bad_schema = build_fwlf(
        1,
        TEST_SCHEMA + 7,
        &d_schema,
        "u",
        &sym,
        &[OP_I32_CONST, 0, 0x0b],
        &[],
    );
    fs::write(stage_dir.join(format!("{d_schema}.fwlf")), bad_schema).unwrap();

    // 8. Wrong filename vs internal module_digest.
    let d_mismatch = digest_hex('8');
    let mismatch_bytes = valid_fwlf(&digest_hex('9'), &sym);
    fs::write(stage_dir.join(format!("{d_mismatch}.fwlf")), mismatch_bytes).unwrap();

    // 9. Bad relocation (does not follow OP_I32_CONST).
    let d_reloc = digest_hex('a');
    let bad_reloc = build_fwlf(
        1,
        TEST_SCHEMA,
        &d_reloc,
        "u",
        &sym,
        &[0x01, 0x00, 0x0b],
        &[(1, 1, "x")],
    );
    fs::write(stage_dir.join(format!("{d_reloc}.fwlf")), bad_reloc).unwrap();

    // 10. Non-hex filename.
    fs::write(stage_dir.join("not-a-digest.fwlf"), valid_fwlf(&good, &sym)).unwrap();

    // 11. Symlinked staged .fwlf pointing to a valid file outside stage_dir.
    let d_sym = digest_hex('b');
    let outside_valid = dir.path().join("outside-valid.fwlf");
    fs::write(&outside_valid, valid_fwlf(&d_sym, &sym)).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside_valid, stage_dir.join(format!("{d_sym}.fwlf"))).unwrap();

    let report = session.finish_and_publish();
    assert_eq!(report.published, 1, "report={report:?}");
    #[cfg(unix)]
    assert_eq!(report.rejected, 10, "report={report:?}");
    #[cfg(not(unix))]
    assert_eq!(report.rejected, 9, "report={report:?}");

    let frag_dir = cache_root.join(WASM_FRAGMENTS_DIR_NAME).join(&emitter);
    let published_names: Vec<String> = fs::read_dir(&frag_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(published_names, vec![format!("{good}.fwlf")]);
    assert_eq!(
        fs::read(frag_dir.join(format!("{good}.fwlf"))).unwrap(),
        good_bytes
    );
    assert!(
        outside_valid.is_file(),
        "symlink target must remain untouched"
    );
}

#[test]
fn oversize_staging_and_over_budget_publish_fail_open_cleanly() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let emitter = emitter_hex('e');
    let d1 = digest_hex('1');
    let sym = sym_ctx_hex('a');
    let store = V2Store::new(&cache_root);

    let stage_dir = cache_root
        .join(TMP_DIR_NAME)
        .join(format!("{WASM_FRAG_STAGE_DIR_PREFIX}oversize"));
    fs::create_dir_all(&stage_dir).unwrap();
    let canonical_root = fs::canonicalize(&cache_root).unwrap();
    let bytes = valid_stage_files(&stage_dir, &d1, &sym);

    // Staging cap smaller than the single fragment -> oversize_skipped, nothing published.
    let over_stage = publish_staged_wasm_fragments(
        &store,
        &emitter,
        &stage_dir,
        &canonical_root,
        StorageBudget::new(1024 * 1024, Duration::ZERO),
        &[V2HeadRoute::wasm_build()],
        (bytes.len() as u64) - 1,
        TEST_SCHEMA,
    );
    assert!(over_stage.oversize_skipped);
    assert_eq!(over_stage.published, 0);
    assert!(!cache_root.join(WASM_FRAGMENTS_DIR_NAME).exists());

    // Budget cap smaller than the fragment -> budget_skipped, nothing published.
    let over_budget = publish_staged_wasm_fragments(
        &store,
        &emitter,
        &stage_dir,
        &canonical_root,
        StorageBudget::new((bytes.len() as u64) - 1, Duration::ZERO),
        &[V2HeadRoute::wasm_build()],
        1024 * 1024,
        TEST_SCHEMA,
    );
    assert!(over_budget.budget_skipped);
    assert_eq!(over_budget.published, 0);
    assert!(!cache_root.join(WASM_FRAGMENTS_DIR_NAME).exists());
}

#[test]
fn destination_valid_preserved_corrupt_replaced_and_symlink_refused() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let emitter = emitter_hex('e');
    let d_valid = digest_hex('1');
    let d_corrupt = digest_hex('2');
    let d_sym = digest_hex('3');
    let sym = sym_ctx_hex('a');
    let budget = StorageBudget::new(1024 * 1024, Duration::from_secs(3600));

    let frag_dir = cache_root.join(WASM_FRAGMENTS_DIR_NAME).join(&emitter);
    fs::create_dir_all(&frag_dir).unwrap();

    // Existing valid fragment with distinct unit_key must NOT be overwritten.
    let existing_valid = build_fwlf(
        1,
        TEST_SCHEMA,
        &d_valid,
        "original-unit",
        &sym,
        &[OP_I32_CONST, 0x00, 0x0b],
        &[(1, 1, "orig")],
    );
    fs::write(frag_dir.join(format!("{d_valid}.fwlf")), &existing_valid).unwrap();

    // Existing corrupt fragment must be replaced atomically.
    fs::write(frag_dir.join(format!("{d_corrupt}.fwlf")), b"corrupt-dest").unwrap();

    // Existing symlink destination must be refused and target preserved.
    let outside = dir.path().join("outside-dst.fwlf");
    fs::write(&outside, b"do-not-clobber").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, frag_dir.join(format!("{d_sym}.fwlf"))).unwrap();

    let session =
        WasmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::wasm_build())
            .expect("open session");
    let stage_dir = session.stage_dir().to_path_buf();
    valid_stage_files(&stage_dir, &d_valid, &sym);
    let replacement = valid_stage_files(&stage_dir, &d_corrupt, &sym);
    valid_stage_files(&stage_dir, &d_sym, &sym);

    let report = session.finish_and_publish();
    assert_eq!(report.published, 1);
    assert_eq!(report.skipped_existing, 1);
    #[cfg(unix)]
    assert_eq!(report.rejected, 1);

    assert_eq!(
        fs::read(frag_dir.join(format!("{d_valid}.fwlf"))).unwrap(),
        existing_valid
    );
    assert_eq!(
        fs::read(frag_dir.join(format!("{d_corrupt}.fwlf"))).unwrap(),
        replacement
    );
    assert_eq!(fs::read(&outside).unwrap(), b"do-not-clobber");
}

#[test]
fn concurrency_race_against_clean_gc_publisher_and_long_lived_reader() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let emitter = emitter_hex('e');
    let sym = sym_ctx_hex('a');
    let store = V2Store::new(&cache_root);
    let budget = StorageBudget::new(4 * 1024 * 1024, Duration::ZERO);

    let digests: Vec<String> = (0..12).map(|i| format!("{i:064x}")).collect();

    // Long-lived reader holds LifetimeSharedLease during the first phase.
    let reader_lease = store
        .acquire_lifetime_shared_for_write()
        .expect("acquire reader lease");

    let stop = Arc::new(AtomicBool::new(false));
    let barrier = Arc::new(Barrier::new(4));

    // Publisher 1
    let c1 = cache_root.clone();
    let e1 = emitter.clone();
    let s1 = sym.clone();
    let d1 = digests.clone();
    let b1 = Arc::clone(&barrier);
    let pub1 = thread::spawn(move || {
        b1.wait();
        for round in 0..8usize {
            if let Some(session) =
                WasmFragmentSession::open(&c1, &e1, budget, V2HeadRoute::wasm_build())
            {
                let sd = session.stage_dir().to_path_buf();
                for d in &d1[..8] {
                    valid_stage_files(&sd, d, &s1);
                }
                if round % 2 == 0 {
                    // Inject a corrupt file on alternating rounds.
                    fs::write(sd.join(format!("{}.fwlf", digest_hex('f'))), b"bad").unwrap();
                }
                let _report = session.finish_and_publish();
            }
        }
    });

    // Publisher 2 (overlapping digests)
    let c2 = cache_root.clone();
    let e2 = emitter.clone();
    let s2 = sym.clone();
    let d2 = digests.clone();
    let b2 = Arc::clone(&barrier);
    let pub2 = thread::spawn(move || {
        b2.wait();
        for _ in 0..8usize {
            if let Some(session) =
                WasmFragmentSession::open(&c2, &e2, budget, V2HeadRoute::wasm_emit())
            {
                let sd = session.stage_dir().to_path_buf();
                for d in &d2[4..] {
                    valid_stage_files(&sd, d, &s2);
                }
                let _report = session.finish_and_publish();
            }
        }
    });

    // GC & clean racer
    let gc_store = store.clone();
    let stop_gc = Arc::clone(&stop);
    let b3 = Arc::clone(&barrier);
    let gc_thread = thread::spawn(move || {
        b3.wait();
        while !stop_gc.load(Ordering::Relaxed) {
            let outcome = gc_store.collect_garbage(budget).expect("gc ok");
            assert!(matches!(
                outcome,
                V2GcOutcome::Completed(_) | V2GcOutcome::DeferredContended
            ));
            let clean = gc_store.clean(Duration::ZERO).expect("clean ok");
            assert!(matches!(
                clean,
                V2CleanOutcome::Completed(_) | V2CleanOutcome::Busy
            ));
            thread::yield_now();
        }
    });

    // Main thread also acts as long-lived reader checking zero corrupt fragments at all times.
    barrier.wait();
    let frag_dir = cache_root.join(WASM_FRAGMENTS_DIR_NAME).join(&emitter);
    // While reader_lease is held, clean/GC must never delete live fragments under us.
    for _ in 0..10 {
        assert_eq!(
            store.clean(Duration::ZERO).expect("clean busy"),
            V2CleanOutcome::Busy
        );
        if let Ok(entries) = fs::read_dir(&frag_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                let stem = name.strip_suffix(".fwlf").expect("only .fwlf in frag dir");
                let raw = fs::read(entry.path()).expect("read fragment under shared lease");
                validate_fwlf_bytes(&raw, stem, TEST_SCHEMA)
                    .expect("no corrupt fragments visible to reader");
            }
        }
        thread::yield_now();
    }
    drop(reader_lease);

    pub1.join().expect("pub1");
    pub2.join().expect("pub2");
    stop.store(true, Ordering::Relaxed);
    gc_thread.join().expect("gc");

    // Final invariant: every surviving fragment (if not just cleaned) is strictly valid, and zero
    // orphaned staging directories remain.
    if frag_dir.is_dir() {
        for entry in fs::read_dir(&frag_dir).expect("read final frag dir") {
            let entry = entry.expect("entry");
            let name = entry.file_name().to_string_lossy().into_owned();
            let stem = name
                .strip_suffix(".fwlf")
                .expect("no stray temp files in wasm-fragments");
            let raw = fs::read(entry.path()).expect("read final fragment");
            validate_fwlf_bytes(&raw, stem, TEST_SCHEMA).expect("final fragment valid");
        }
    }
    let tmp_dir = cache_root.join(TMP_DIR_NAME);
    if tmp_dir.is_dir() {
        for entry in fs::read_dir(&tmp_dir).expect("read tmp dir") {
            let name = entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned();
            assert!(
                !name.starts_with(WASM_FRAG_STAGE_DIR_PREFIX),
                "leaked staging dir: {name}"
            );
        }
    }
}
