//! Unit and integration tests for parent-owned LLVM CGU fragment staging and publication
//! (`#2446`).

use std::fs;
use std::path::Path;
use std::time::Duration;

use radix::program::ir_cache::{
    LLVM_FRAG_STAGE_DIR_PREFIX, LLVM_FRAGMENTS_DIR_NAME, LLVM_THINLTO_CACHE_DIR_NAME,
    StorageBudget, TMP_DIR_NAME, V2CleanOutcome, V2HeadRoute, V2Store,
};
use tempfile::TempDir;

use super::cache_doctor::{DoctorSeverity, audit_cache};
use super::ir_cache_llvm_fragments::{
    LLVM_BITCODE_RAW_MAGIC, LLVM_BITCODE_WRAPPER_MAGIC, LlvmFragmentSession,
    publish_staged_llvm_fragments, validate_llvm_bc_bytes,
};

fn hex64(ch: char) -> String {
    std::iter::repeat_n(ch, 64).collect()
}

fn raw_bc(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&LLVM_BITCODE_RAW_MAGIC);
    out.extend_from_slice(payload);
    out
}

fn wrapped_bc(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&LLVM_BITCODE_WRAPPER_MAGIC);
    out.extend_from_slice(payload);
    out
}

fn write_staged_bc(stage_dir: &Path, key: &str, bytes: &[u8]) {
    fs::write(stage_dir.join(format!("{key}.bc")), bytes).expect("write staged .bc");
}

#[test]
fn warm_full_hit_and_partial_hit_after_one_body_edit() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let emitter = hex64('e');
    let budget = StorageBudget::new(1024 * 1024, Duration::from_secs(3600));

    let k0 = hex64('0');
    let k1 = hex64('1');
    let k2 = hex64('2');
    let k3 = hex64('3');
    let k2_dirty = hex64('d');

    let b0 = raw_bc(b"cgu-000");
    let b1 = wrapped_bc(b"cgu-001");
    let b2 = raw_bc(b"cgu-002-v1");
    let b3 = raw_bc(b"cgu-003");
    let b2_dirty = raw_bc(b"cgu-002-v2");

    // 1. Cold build populates all 4 CGU fragments into V2Store.
    let cold = LlvmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::llvm_build())
        .expect("open cold session");
    let cold_stage = cold.stage_dir().to_path_buf();
    write_staged_bc(&cold_stage, &k0, &b0);
    write_staged_bc(&cold_stage, &k1, &b1);
    write_staged_bc(&cold_stage, &k2, &b2);
    write_staged_bc(&cold_stage, &k3, &b3);
    // Partial temp file written by child must be ignored and cleaned up.
    fs::write(cold_stage.join(format!("{k0}.bc.tmp-99")), b"partial").expect("write partial");

    let cold_report = cold.finish_and_publish(Some(&emitter));
    assert_eq!(cold_report.published, 4, "{cold_report:?}");
    assert_eq!(cold_report.skipped_existing, 0);
    assert_eq!(cold_report.rejected, 0);
    assert!(!cold_report.emitter_mismatch);
    assert!(
        !cold_stage.exists(),
        "staging dir must be deleted after finish"
    );

    let frag_dir = cache_root.join(LLVM_FRAGMENTS_DIR_NAME).join(&emitter);
    assert_eq!(fs::read(frag_dir.join(format!("{k0}.bc"))).unwrap(), b0);
    assert_eq!(fs::read(frag_dir.join(format!("{k1}.bc"))).unwrap(), b1);
    assert_eq!(fs::read(frag_dir.join(format!("{k2}.bc"))).unwrap(), b2);
    assert_eq!(fs::read(frag_dir.join(format!("{k3}.bc"))).unwrap(), b3);

    // 2. Warm full hit: re-staging the same 4 keys publishes 0 new and skips all 4 existing.
    let warm = LlvmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::llvm_build())
        .expect("open warm session");
    let warm_stage = warm.stage_dir().to_path_buf();
    assert_eq!(warm.read_dir(), frag_dir.as_path());
    write_staged_bc(&warm_stage, &k0, &b0);
    write_staged_bc(&warm_stage, &k1, &b1);
    write_staged_bc(&warm_stage, &k2, &b2);
    write_staged_bc(&warm_stage, &k3, &b3);
    let warm_report = warm.finish_and_publish(Some(&emitter));
    assert_eq!(warm_report.published, 0);
    assert_eq!(warm_report.skipped_existing, 4);
    assert_eq!(warm_report.rejected, 0);

    // 3. 1-CGU partial hit after 1-body edit: k0, k1, k3 untouched; only k2_dirty published.
    let edit = LlvmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::llvm_emit())
        .expect("open edit session");
    let edit_stage = edit.stage_dir().to_path_buf();
    write_staged_bc(&edit_stage, &k2_dirty, &b2_dirty);
    let edit_report = edit.finish_and_publish(Some(&emitter));
    assert_eq!(edit_report.published, 1);
    assert_eq!(edit_report.skipped_existing, 0);
    assert_eq!(edit_report.rejected, 0);
    assert_eq!(
        fs::read(frag_dir.join(format!("{k2_dirty}.bc"))).unwrap(),
        b2_dirty
    );
    assert_eq!(fs::read(frag_dir.join(format!("{k0}.bc"))).unwrap(), b0);

    // 4. Early drop (child failure) removes staging dir without publishing.
    let k_drop = hex64('a');
    let dropped =
        LlvmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::llvm_build())
            .expect("open drop session");
    let drop_stage = dropped.stage_dir().to_path_buf();
    write_staged_bc(&drop_stage, &k_drop, &raw_bc(b"never-published"));
    drop(dropped);
    assert!(!drop_stage.exists());
    assert!(!frag_dir.join(format!("{k_drop}.bc")).exists());
}

#[test]
fn rejects_corrupt_symlink_traversal_oversize_and_mutated_emitter() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let emitter = hex64('e');
    let other_emitter = hex64('f');
    let budget = StorageBudget::new(1024 * 1024, Duration::from_secs(3600));

    let k_good = hex64('1');
    let k_bad_magic = hex64('2');
    let k_empty = hex64('3');
    let k_sym = hex64('4');
    let k_short = hex64('5');
    let good_bytes = raw_bc(b"valid-bitcode");

    let session =
        LlvmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::llvm_build())
            .expect("open session");
    let stage_dir = session.stage_dir().to_path_buf();

    write_staged_bc(&stage_dir, &k_good, &good_bytes);
    write_staged_bc(&stage_dir, &k_bad_magic, b"\x7fELFnot-bitcode");
    write_staged_bc(&stage_dir, &k_empty, b"");
    write_staged_bc(&stage_dir, &k_short, b"BC");
    // Non-hex filename and traversal-like name.
    fs::write(stage_dir.join("not-a-hex-digest.bc"), &good_bytes).unwrap();
    fs::write(stage_dir.join("UPPERCASE.bc"), &good_bytes).unwrap();

    // Symlink pointing outside stage dir to valid bitcode must be rejected.
    let outside_valid = dir.path().join("outside-valid.bc");
    fs::write(&outside_valid, raw_bc(b"outside")).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside_valid, stage_dir.join(format!("{k_sym}.bc"))).unwrap();

    let report = session.finish_and_publish(Some(&emitter));
    assert_eq!(report.published, 1, "{report:?}");
    #[cfg(unix)]
    assert_eq!(report.rejected, 6, "{report:?}");
    #[cfg(not(unix))]
    assert_eq!(report.rejected, 5, "{report:?}");

    let frag_dir = cache_root.join(LLVM_FRAGMENTS_DIR_NAME).join(&emitter);
    assert_eq!(
        fs::read(frag_dir.join(format!("{k_good}.bc"))).unwrap(),
        good_bytes
    );
    assert!(!frag_dir.join(format!("{k_bad_magic}.bc")).exists());
    assert!(!frag_dir.join(format!("{k_empty}.bc")).exists());
    assert!(!frag_dir.join(format!("{k_sym}.bc")).exists());
    assert!(outside_valid.is_file());

    // Mutated emitter SHA-256 during child run fails closed without publishing.
    let k_mut = hex64('9');
    let mut_session =
        LlvmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::llvm_build())
            .expect("open mut session");
    let mut_stage = mut_session.stage_dir().to_path_buf();
    write_staged_bc(&mut_stage, &k_mut, &raw_bc(b"mutated-emitter"));
    let mut_report = mut_session.finish_and_publish(Some(&other_emitter));
    assert!(mut_report.emitter_mismatch);
    assert_eq!(mut_report.published, 0);
    assert!(!mut_stage.exists());
    assert!(!frag_dir.join(format!("{k_mut}.bc")).exists());

    // Oversize file exceeding max_stage_bytes is rejected fail-closed.
    let store = V2Store::new(&cache_root);
    let oversize_stage = cache_root
        .join(TMP_DIR_NAME)
        .join(format!("{LLVM_FRAG_STAGE_DIR_PREFIX}oversize"));
    fs::create_dir_all(&oversize_stage).unwrap();
    let canonical_root = fs::canonicalize(&cache_root).unwrap();
    let k_big = hex64('b');
    let big_bytes = raw_bc(&vec![0x42u8; 512]);
    write_staged_bc(&oversize_stage, &k_big, &big_bytes);
    let over = publish_staged_llvm_fragments(
        &store,
        &emitter,
        &oversize_stage,
        &canonical_root,
        budget,
        &[V2HeadRoute::llvm_build()],
        128,
    );
    assert!(over.oversize_skipped);
    assert_eq!(over.published, 0);
    assert!(!frag_dir.join(format!("{k_big}.bc")).exists());
}

#[test]
fn unified_budget_accounting_cache_clean_and_readonly_doctor() {
    let dir = TempDir::new().expect("tempdir");
    let cache_root = dir.path().join("target/faber/ir/v2");
    let store = V2Store::new(&cache_root);
    let emitter = hex64('e');
    let k1 = hex64('1');
    let k2 = hex64('2');
    let b1 = raw_bc(&vec![1u8; 100]);
    let b2 = wrapped_bc(&vec![2u8; 120]);

    // 1. Over-budget publish fails open without writing anything.
    let tight_budget = StorageBudget::new(64, Duration::ZERO);
    let over_stage = cache_root
        .join(TMP_DIR_NAME)
        .join(format!("{LLVM_FRAG_STAGE_DIR_PREFIX}tight"));
    fs::create_dir_all(&over_stage).unwrap();
    let _ = store.acquire_lifetime_shared_for_write().unwrap();
    let canonical_root = fs::canonicalize(&cache_root).unwrap();
    write_staged_bc(&over_stage, &k1, &b1);
    let tight_report = publish_staged_llvm_fragments(
        &store,
        &emitter,
        &over_stage,
        &canonical_root,
        tight_budget,
        &[V2HeadRoute::llvm_build()],
        1024,
    );
    assert!(tight_report.budget_skipped);
    assert_eq!(tight_report.published, 0);
    fs::remove_dir_all(&over_stage).unwrap();

    // 2. Normal publish + managed ThinLTO linker cache file counted in V2StoreStatus.
    let budget = StorageBudget::new(1024 * 1024, Duration::from_secs(3600));
    let session =
        LlvmFragmentSession::open(&cache_root, &emitter, budget, V2HeadRoute::llvm_build())
            .expect("open session");
    let stage = session.stage_dir().to_path_buf();
    write_staged_bc(&stage, &k1, &b1);
    write_staged_bc(&stage, &k2, &b2);
    let pub_report = session.finish_and_publish(Some(&emitter));
    assert_eq!(pub_report.published, 2);

    let lto_dir = cache_root.join(LLVM_THINLTO_CACHE_DIR_NAME);
    fs::create_dir_all(&lto_dir).unwrap();
    fs::write(lto_dir.join("llvmcache-0001"), vec![9u8; 80]).unwrap();

    let status = store.status().expect("status");
    assert_eq!(status.llvm_fragments_count, 2);
    assert_eq!(status.llvm_fragments_bytes, (b1.len() + b2.len()) as u64);
    assert_eq!(status.llvm_thinlto_cache_count, 1);
    assert_eq!(status.llvm_thinlto_cache_bytes, 80);
    assert_eq!(
        status.total_bytes,
        status.heads_bytes
            + status.generations_bytes
            + status.blobs_bytes
            + status.outputs_bytes
            + status.wasm_fragments_bytes
            + status.llvm_fragments_bytes
            + status.llvm_thinlto_cache_bytes
            + status.tmp_bytes
            + status.budget_state_bytes
            + status.lock_files_bytes
            + status.other_bytes
    );

    // 3. Doctor inspects read-only: healthy before corruption, detects corrupt .bc + orphan stage.
    let healthy = audit_cache(dir.path());
    assert!(healthy.exists);
    assert!(healthy.healthy, "{:?}", healthy.findings);
    assert_eq!(healthy.checked_llvm_fragments, 2);

    let k_corrupt = hex64('c');
    let corrupt_path = cache_root
        .join(LLVM_FRAGMENTS_DIR_NAME)
        .join(&emitter)
        .join(format!("{k_corrupt}.bc"));
    fs::write(&corrupt_path, b"not-bitcode").unwrap();
    let orphan_stage = cache_root
        .join(TMP_DIR_NAME)
        .join(format!("{LLVM_FRAG_STAGE_DIR_PREFIX}999-1"));
    fs::create_dir_all(&orphan_stage).unwrap();

    let bad_doc = audit_cache(dir.path());
    assert!(!bad_doc.healthy);
    assert!(
        bad_doc
            .findings
            .iter()
            .any(|f| f.area == "llvm_fragments" && f.severity == DoctorSeverity::Error),
        "expected llvm_fragments error: {:?}",
        bad_doc.findings
    );
    assert!(
        bad_doc
            .findings
            .iter()
            .any(|f| f.area == "tmp" && f.severity == DoctorSeverity::Warning),
        "expected orphan llvm stage warning: {:?}",
        bad_doc.findings
    );
    // Strictly read-only: corrupt file and orphan stage dir still exist untouched.
    assert!(corrupt_path.is_file());
    assert!(orphan_stage.is_dir());

    // 4. `clean_all` removes llvm-fragments/, llvm-thinlto-cache/, and orphan stage dir.
    let clean = match store.clean_all().expect("clean_all") {
        V2CleanOutcome::Completed(report) => report,
        V2CleanOutcome::Busy => panic!("expected clean completion"),
    };
    assert_eq!(clean.bytes_after, 0);
    assert!(!cache_root.join(LLVM_FRAGMENTS_DIR_NAME).exists());
    assert!(!cache_root.join(LLVM_THINLTO_CACHE_DIR_NAME).exists());
    assert!(!orphan_stage.exists());
    assert!(validate_llvm_bc_bytes(&b1, &k1).is_ok());
    assert!(validate_llvm_bc_bytes(&b2, &k2).is_ok());
    assert!(validate_llvm_bc_bytes(b"bad", &k1).is_err());
    assert!(validate_llvm_bc_bytes(&b1, "not-hex").is_err());
}
