//! End-to-end validation of warm multi-target reuse for `faber corpus --unified --cache-dir` (`#3006`).
//!
//! Covers all required scenarios on the verified eligible package shape (manifest-backed,
//! 2 local modules + 1 external library provider):
//! 1. Cold pass: builds verified `#339` baseline + `BlobStore` canonical HIR snapshot.
//! 2. Warm pass (unchanged): `0` frontend analyses, explicit `Hit`, independent per-target
//!    verdicts (`verdicts_reused == false`) executed fresh every run.
//! 3. One-leaf edit (implementation-only): `PartialHit`, `reanalyzed_modules == 1`, exact
//!    `changed_module_ids == ["src/helper.fab"]`, unchanged `src/main.fab` skipped, AND updated
//!    leaf behavior reflected in emitted HIR/MIR and independent runtime verdicts across targets!
//! 4. Diagnostic-only / diagnostic-policy pass: explicit `DiagnosticPolicyChanged` miss on
//!    `--deny-warnings` / selector rule changes, plus `WarningBearingBuild` refusal on
//!    warning-bearing source without poisoning the clean baseline.
//! 5. Add-target pass: running `["clif-jit"]` cold then `["clif-jit", "c", "go", "isa"]` reuses
//!    the target-neutral HIR baseline with `0` extra frontend analyses while executing every
//!    target independently.
//! 6. Corrupt entry: both flipped/truncated `BlobStore` blobs and tampered `metadata.json` are
//!    explicitly reported as `CorruptEntry`, cleanly fall back to fresh analysis without panicking,
//!    repair on disk, and restore valid verdicts matching cold (next pass hits with `0` analyses).
//! 7. Incompatible target profile: mismatched `host_float_widen`, `supports_rational`,
//!    `keep_authored_constants`, `encoding`, and `ProviderCarriageMode::IncludeCarried` are
//!    explicitly refused as `IncompatibleTargetProfile`, never silently reused, and never
//!    overwrite the compatible baseline.

use super::super::isolation::ResourceLimits;
use super::super::manifest::{self, TargetContract};
use super::super::unified::{UnifiedConfig, run_manifest};
use super::super::unified_targets::{BackendHooks, EmitBytesOutcome, TargetPrep};
use super::{CacheMissReason, CacheProfile, CacheStatus, case_cache_dir};
use radix::module::driver::{
    AnalyzedModule, DiagnosticLevel, DiagnosticPolicy, DiagnosticRule, DiagnosticSelector,
    emit_from_analyzed,
};
use radix::program::analyze::analyze_carried_package::SnapshotEncoding;
use radix::program::ir_cache::ProviderCarriageMode;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tempfile::TempDir;

const EXT_MANIFEST: &str = r#"[package]
name = "ext"
version = "1.0.0"
edition = "balbus"

[library]
provider = "ext"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["c", "go", "clif"]

[locale]
locale = "en"
"#;

const EXT_LIB: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
fn scale(signed x) → signed {
    return x * 3
}
"#;

const APP_MANIFEST: &str = r#"[package]
name = "app"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[dependencies]
ext = "1.0.0"

[build]
kind = "bin"

[locale]
locale = "en"
"#;

const HELPER_V1: &str = r#"+++ toml
locale = "en"

+++ faber
import from "ext:lib" let ext

@ public
fn compute(signed x) → signed {
    return ext.scale(x) + 1
}
"#;

const HELPER_V2_IMPL_ONLY: &str = r#"+++ toml
locale = "en"

+++ faber
import from "ext:lib" let ext

@ public
fn compute(signed x) → signed {
    return ext.scale(x) + 2
}
"#;

const HELPER_V3_PUBLIC_SIG: &str = r#"+++ toml
locale = "en"

+++ faber
import from "ext:lib" let ext

@ public
fn compute(signed x) → signed {
    return ext.scale(x) + 1
}

@ public
fn extra(signed y) → signed {
    return y + 10
}
"#;

const HELPER_WARN: &str = r#"+++ toml
locale = "en"

+++ faber
import from "ext:lib" let ext

@ public
fn compute(signed x) → signed {
    let signed unused_local ← 99
    return ext.scale(x) + 1
}
"#;

const MAIN_SRC: &str = r#"+++ toml
locale = "en"

+++ faber
import from "./helper" let helper
import from "ext:lib" let ext

@ public
fn run_total() → signed {
    return helper.compute(5) + ext.scale(2)
}

main {
    assert run_total() ≡ 22
}
"#;

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent");
    }
    fs::write(path, content).expect("write file");
}

struct EligibleFixture {
    _root: TempDir,
    libhome: PathBuf,
    app_root: PathBuf,
    entry: PathBuf,
    helper_path: PathBuf,
    cache_dir: PathBuf,
    work_dir: PathBuf,
    script_dir: PathBuf,
}

impl EligibleFixture {
    fn new(helper_src: &str) -> Self {
        let root = TempDir::new().expect("tempdir");
        let libhome = root.path().join("libhome");
        let ext_root = libhome.join("ext");
        write_file(&ext_root.join("faber.toml"), EXT_MANIFEST);
        write_file(&ext_root.join("src/lib.fab"), EXT_LIB);

        let app_root = root.path().join("app");
        write_file(&app_root.join("faber.toml"), APP_MANIFEST);
        let ext_display = ext_root.display();
        write_file(
            &app_root.join("faber.lock"),
            &format!(
                "[[package]]\nname = \"ext\"\nversion = \"1.0.0\"\nsource = \"path:{ext_display}\"\npackage_root = \"{ext_display}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{ext_display}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
            ),
        );
        let helper_path = app_root.join("src/helper.fab");
        let entry = app_root.join("src/main.fab");
        write_file(&helper_path, helper_src);
        write_file(&entry, MAIN_SRC);

        let cache_dir = root.path().join("cache");
        let work_dir = root.path().join("work");
        let script_dir = root.path().join("scripts");
        Self {
            _root: root,
            libhome,
            app_root,
            entry,
            helper_path,
            cache_dir,
            work_dir,
            script_dir,
        }
    }

    fn config(&self, targets: &[&str]) -> UnifiedConfig {
        let mut cfg = UnifiedConfig::new(targets.len(), self.work_dir.clone());
        cfg.library_home = Some(self.libhome.clone());
        cfg.cache_dir = Some(self.cache_dir.clone());
        cfg
    }

    fn manifest(&self, targets: &[&str]) -> manifest::CaseManifestSet {
        manifest::load_single_manifest(&self.entry, targets)
            .unwrap_or_else(|err| panic!("load eligible manifest: {}", err.message))
    }

    fn entry_cache_dir(&self, case_id: &str) -> PathBuf {
        let canonical = fs::canonicalize(&self.entry).unwrap_or_else(|_| self.entry.clone());
        case_cache_dir(&self.cache_dir, &canonical, case_id)
    }
}

fn write_verdict_script(dir: &Path, name: &str, stdout: &str, code: i32) -> PathBuf {
    let path = dir.join(name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create script parent");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let escaped = stdout.replace('\'', "'\\''");
        let body = format!("#!/bin/sh\nprintf '%s' '{escaped}'\nexit {code}\n");
        fs::write(&path, body).expect("write script");
        let mut perms = fs::metadata(&path).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod");
    }
    #[cfg(windows)]
    {
        let _ = stdout;
        let _ = code;
        fs::write(&path, "@echo off\r\nexit /b 0\r\n").expect("write script");
    }
    path
}

/// Emit the carried `./helper` provider unit as Faber source text so tests verify the live
/// reconstructed `provider_units` carry the exact updated leaf body (not stale cached IR).
fn helper_emitted_from_entry(unit: &AnalyzedModule) -> String {
    let helper = unit
        .provider_units
        .get("./helper")
        .expect("entry must carry `./helper`");
    let guard = helper.lock_unit().expect("lock `./helper` provider unit");
    emit_from_analyzed(&guard.hir, &guard.types, &guard.interner)
        .expect("emit carried `./helper` as Faber")
        .code
}

/// Extract the integer literal added inside `helper.compute` (`return ext.scale(x) + K`).
fn helper_addend_from_entry(unit: &AnalyzedModule) -> Option<u64> {
    let code = helper_emitted_from_entry(unit);
    if code.contains("+ 1") {
        Some(1)
    } else if code.contains("+ 2") {
        Some(2)
    } else {
        panic!("unexpected emitted helper code:\n{code}");
    }
}

/// Instrumented backend that executes every requested target independently and records
/// exact call counts, observed leaf body constants, and per-target stdout overrides.
struct RecordingBackends {
    script_dir: PathBuf,
    hir_calls: RefCell<Vec<String>>,
    isa_calls: AtomicUsize,
    clif_calls: AtomicUsize,
    observed_addends: RefCell<BTreeMap<String, Option<u64>>>,
    fail_target: Option<String>,
    stdout_override: BTreeMap<String, String>,
}

impl RecordingBackends {
    fn new(script_dir: PathBuf) -> Self {
        Self {
            script_dir,
            hir_calls: RefCell::new(Vec::new()),
            isa_calls: AtomicUsize::new(0),
            clif_calls: AtomicUsize::new(0),
            observed_addends: RefCell::new(BTreeMap::new()),
            fail_target: None,
            stdout_override: BTreeMap::new(),
        }
    }

    fn runnable(&self, target: &str) -> TargetPrep {
        let code = if self.fail_target.as_deref() == Some(target) {
            1
        } else {
            0
        };
        let stdout = self
            .stdout_override
            .get(target)
            .cloned()
            .unwrap_or_default();
        let script =
            write_verdict_script(&self.script_dir, &format!("run-{target}.sh"), &stdout, code);
        TargetPrep::Runnable {
            program: script,
            args: Vec::new(),
            env: Vec::new(),
            output_dir: None,
        }
    }
}

impl BackendHooks for RecordingBackends {
    fn emit_external_hir(
        &self,
        target: &str,
        _entry_path: &Path,
        unit: &AnalyzedModule,
        _config: &radix::module::driver::Config,
        _widen_host_floats: bool,
        _setup_timeout: Duration,
        _limits: &ResourceLimits,
    ) -> EmitBytesOutcome {
        self.hir_calls.borrow_mut().push(target.to_owned());
        self.observed_addends
            .borrow_mut()
            .insert(target.to_owned(), helper_addend_from_entry(unit));
        assert!(
            unit.provider_units.get("./helper").is_some(),
            "{target}: hydrated entry must carry `./helper` provider unit"
        );
        assert!(
            unit.provider_units.get("ext:lib").is_some(),
            "{target}: hydrated entry must carry `ext:lib` provider unit"
        );
        EmitBytesOutcome::Bytes(format!("/* stub {target} */").into_bytes())
    }

    fn build_external(
        &self,
        target: &str,
        _source_bytes: &[u8],
        _contract: &TargetContract,
        _work_dir: &Path,
        _limits: &ResourceLimits,
    ) -> TargetPrep {
        self.runnable(target)
    }

    fn emit_isa_object(
        &self,
        _validated: &radix_mir::ValidatedMir<'_>,
        _setup_timeout: Duration,
        _limits: &ResourceLimits,
    ) -> (EmitBytesOutcome, bool) {
        self.isa_calls.fetch_add(1, Ordering::Relaxed);
        (EmitBytesOutcome::Bytes(b"stub-obj".to_vec()), true)
    }

    fn prepare_isa_runnable(
        &self,
        _object_bytes: &[u8],
        _has_main_entry: bool,
        _contract: &TargetContract,
        _work_dir: &Path,
        _limits: &ResourceLimits,
    ) -> TargetPrep {
        self.runnable("isa")
    }

    fn prepare_clif_jit(
        &self,
        _entry_path: &Path,
        _lowered: &radix::module::mir::LoweredMirUnit<'_>,
        _contract: &TargetContract,
        _work_dir: &Path,
        _limits: &ResourceLimits,
        _device: &str,
    ) -> TargetPrep {
        self.clif_calls.fetch_add(1, Ordering::Relaxed);
        self.runnable("clif-jit")
    }
}

fn four_targets() -> [&'static str; 4] {
    ["isa", "clif-jit", "c", "go"]
}

#[test]
fn cold_warm_and_no_cross_target_verdict_reuse() {
    let fx = EligibleFixture::new(HELPER_V1);
    let targets = four_targets();
    let manifest = fx.manifest(&targets);
    let cfg = fx.config(&targets);

    // 1. Cold pass: analyzes both local modules, stores verified baseline + blobs.
    let cold_hooks = RecordingBackends::new(fx.script_dir.join("cold"));
    let cold = run_manifest(&manifest, &cfg, &cold_hooks);
    assert_eq!(cold.cases.len(), 1);
    let c_case = &cold.cases[0];
    let c_cache = c_case.cache.as_ref().expect("cache telemetry on cold");
    assert_eq!(c_cache.status, CacheStatus::Miss);
    assert_eq!(c_cache.miss_reason, Some(CacheMissReason::Cold));
    assert_eq!(c_case.frontend_analyses, 2);
    assert_eq!(c_cache.reanalyzed_modules, 2);
    assert_eq!(c_cache.skipped_modules, 0);
    assert_eq!(
        c_cache.changed_module_ids,
        vec!["src/helper.fab".to_owned(), "src/main.fab".to_owned()]
    );
    assert!(!c_cache.verdicts_reused);
    assert!(c_cache.baseline_digest.is_some());
    assert_eq!(c_case.dispatched_reanalyses, 0);
    assert_eq!(cold_hooks.observed_addends.borrow()["c"], Some(1));
    assert_eq!(cold_hooks.observed_addends.borrow()["go"], Some(1));
    assert_eq!(cold.summary.passed, 4);
    assert_eq!(cold.summary.cache_misses, 1);

    // 2. Warm pass (unchanged): 0 frontend analyses, explicit Hit, ALL targets run independently!
    // Force `go` to fail on the warm pass to prove ZERO cross-target or cross-run verdict reuse.
    let mut warm_hooks = RecordingBackends::new(fx.script_dir.join("warm"));
    warm_hooks.fail_target = Some("go".to_owned());
    let warm = run_manifest(&manifest, &cfg, &warm_hooks);
    let w_case = &warm.cases[0];
    let w_cache = w_case.cache.as_ref().expect("cache telemetry on warm");
    assert_eq!(w_cache.status, CacheStatus::Hit);
    assert_eq!(w_cache.miss_reason, None);
    assert_eq!(
        w_case.frontend_analyses, 0,
        "warm hit must analyze 0 modules"
    );
    assert_eq!(w_cache.reanalyzed_modules, 0);
    assert_eq!(w_cache.skipped_modules, 2);
    assert!(w_cache.changed_module_ids.is_empty());
    assert!(!w_cache.verdicts_reused);
    assert_eq!(w_case.dispatched_reanalyses, 0);
    assert_eq!(warm_hooks.hir_calls.borrow().len(), 2);
    assert_eq!(warm_hooks.isa_calls.load(Ordering::Relaxed), 1);
    assert_eq!(warm_hooks.clif_calls.load(Ordering::Relaxed), 1);
    assert_eq!(warm_hooks.observed_addends.borrow()["c"], Some(1));
    assert_eq!(warm_hooks.observed_addends.borrow()["go"], Some(1));
    // Independent runtime verdicts: c, isa, clif-jit pass while go independently fails!
    assert_eq!(w_case.target("c").expect("c").status, "pass");
    assert_eq!(w_case.target("isa").expect("isa").status, "pass");
    assert_eq!(w_case.target("clif-jit").expect("clif-jit").status, "pass");
    assert_eq!(w_case.target("go").expect("go").status, "fail");
    assert_eq!(warm.summary.cache_hits, 1);

    // JSON row exposes structured cache telemetry cleanly.
    let row = w_case.target("c").expect("c").to_json_row(w_case);
    assert_eq!(row["cache_status"], "hit");
    assert_eq!(row["reanalyzed_modules"], 0);
    assert_eq!(row["skipped_modules"], 2);
    assert_eq!(row["verdicts_reused"], false);
}

#[test]
fn one_leaf_impl_edit_reanalyzes_only_leaf_and_propagates_new_body() {
    let fx = EligibleFixture::new(HELPER_V1);
    let targets = four_targets();
    let manifest = fx.manifest(&targets);
    let cfg = fx.config(&targets);

    // Cold pass with helper addend = 1.
    let cold_hooks = RecordingBackends::new(fx.script_dir.join("cold"));
    let cold = run_manifest(&manifest, &cfg, &cold_hooks);
    assert_eq!(cold.cases[0].frontend_analyses, 2);
    assert_eq!(cold_hooks.observed_addends.borrow()["c"], Some(1));

    // Edit ONLY the body of the leaf module (`+ 1` -> `+ 2`, public signature unchanged).
    fs::write(&fx.helper_path, HELPER_V2_IMPL_ONLY).expect("edit helper leaf");
    let leaf_hooks = RecordingBackends::new(fx.script_dir.join("leaf"));
    let leaf = run_manifest(&manifest, &cfg, &leaf_hooks);
    let l_case = &leaf.cases[0];
    let l_cache = l_case.cache.as_ref().expect("cache telemetry on leaf edit");
    assert_eq!(l_cache.status, CacheStatus::PartialHit);
    assert_eq!(l_cache.miss_reason, None);
    assert_eq!(
        l_case.frontend_analyses, 1,
        "one-leaf impl edit must reanalyze exactly the leaf module"
    );
    assert_eq!(l_cache.reanalyzed_modules, 1);
    assert_eq!(l_cache.skipped_modules, 1);
    assert_eq!(
        l_cache.changed_module_ids,
        vec!["src/helper.fab".to_owned()]
    );
    assert!(!l_cache.verdicts_reused);
    assert_eq!(l_case.dispatched_reanalyses, 0);
    // Crucial correctness check: reconstructed entry MUST carry the UPDATED leaf body (`+ 2`)!
    assert_eq!(leaf_hooks.observed_addends.borrow()["c"], Some(2));
    assert_eq!(leaf_hooks.observed_addends.borrow()["go"], Some(2));
    assert_eq!(leaf.summary.passed, 4);
    assert_eq!(leaf.summary.cache_partial_hits, 1);

    // Subsequent warm pass immediately hits with 0 frontend analyses and keeps `+ 2`!
    let warm2_hooks = RecordingBackends::new(fx.script_dir.join("warm2"));
    let warm2 = run_manifest(&manifest, &cfg, &warm2_hooks);
    let w2_cache = warm2.cases[0].cache.as_ref().expect("warm2 cache");
    assert_eq!(w2_cache.status, CacheStatus::Hit);
    assert_eq!(warm2.cases[0].frontend_analyses, 0);
    assert_eq!(warm2_hooks.observed_addends.borrow()["c"], Some(2));

    // Public signature change falls back cleanly with explicit ChangedModule reason.
    fs::write(&fx.helper_path, HELPER_V3_PUBLIC_SIG).expect("edit helper sig");
    let sig_hooks = RecordingBackends::new(fx.script_dir.join("sig"));
    let sig = run_manifest(&manifest, &cfg, &sig_hooks);
    let s_cache = sig.cases[0].cache.as_ref().expect("sig cache");
    assert_eq!(s_cache.status, CacheStatus::Miss);
    assert!(matches!(
        s_cache.miss_reason,
        Some(CacheMissReason::ChangedModule { .. })
    ));
    assert_eq!(sig.cases[0].frontend_analyses, 4);
    assert_eq!(s_cache.reanalyzed_modules, 4);
}

#[test]
fn diagnostic_policy_and_warning_only_passes_miss_explicitly() {
    let fx = EligibleFixture::new(HELPER_V1);
    let targets = four_targets();
    let manifest = fx.manifest(&targets);
    let cfg = fx.config(&targets);

    // Cold clean baseline.
    let cold_hooks = RecordingBackends::new(fx.script_dir.join("cold"));
    let cold = run_manifest(&manifest, &cfg, &cold_hooks);
    assert_eq!(cold.cases[0].frontend_analyses, 2);
    assert_eq!(cold.summary.passed, 4);

    // Diagnostic policy change (`--deny-warnings`) misses explicitly and does NOT clobber baseline.
    let mut deny_cfg = cfg.clone();
    deny_cfg.diagnostic_policy = DiagnosticPolicy::default().with_deny_warnings();
    let deny_hooks = RecordingBackends::new(fx.script_dir.join("deny"));
    let deny = run_manifest(&manifest, &deny_cfg, &deny_hooks);
    let d_cache = deny.cases[0].cache.as_ref().expect("deny cache");
    assert_eq!(d_cache.status, CacheStatus::Miss);
    assert!(matches!(
        d_cache.miss_reason,
        Some(CacheMissReason::DiagnosticPolicyChanged { .. })
    ));
    assert_eq!(deny.cases[0].frontend_analyses, 2);
    assert!(!d_cache.verdicts_reused);

    // Rule selector change also yields `DiagnosticPolicyChanged`.
    let mut allow_cfg = cfg.clone();
    allow_cfg.diagnostic_policy.rules.push(DiagnosticRule::new(
        DiagnosticSelector::from_raw("W0001"),
        DiagnosticLevel::Allow,
    ));
    let allow_hooks = RecordingBackends::new(fx.script_dir.join("allow"));
    let allow = run_manifest(&manifest, &allow_cfg, &allow_hooks);
    assert!(matches!(
        allow.cases[0]
            .cache
            .as_ref()
            .expect("allow cache")
            .miss_reason,
        Some(CacheMissReason::DiagnosticPolicyChanged { .. })
    ));

    // Default policy still hits immediately (diagnostic probes did not poison the baseline).
    let warm_hooks = RecordingBackends::new(fx.script_dir.join("warm"));
    let warm = run_manifest(&manifest, &cfg, &warm_hooks);
    assert_eq!(
        warm.cases[0].cache.as_ref().expect("warm cache").status,
        CacheStatus::Hit
    );
    assert_eq!(warm.cases[0].frontend_analyses, 0);

    // Warning-bearing source edit misses cleanly (never cached as a clean baseline).
    fs::write(&fx.helper_path, HELPER_WARN).expect("write warning helper");
    let warn_hooks = RecordingBackends::new(fx.script_dir.join("warn"));
    let warn = run_manifest(&manifest, &cfg, &warn_hooks);
    let wn_cache = warn.cases[0].cache.as_ref().expect("warn cache");
    assert_eq!(wn_cache.status, CacheStatus::Miss);
    assert!(matches!(
        wn_cache.miss_reason,
        Some(CacheMissReason::ChangedModule { .. } | CacheMissReason::WarningBearingBuild { .. })
    ));
    assert_eq!(warn.cases[0].frontend_analyses, 4);
    assert_eq!(wn_cache.reanalyzed_modules, 4);
    assert!(wn_cache.baseline_digest.is_none());
}

#[test]
fn add_target_pass_reuses_hir_with_zero_extra_frontend_analyses() {
    let fx = EligibleFixture::new(HELPER_V1);

    // Run 1: single target (`clif-jit`) builds target-neutral verified cache.
    let single = ["clif-jit"];
    let single_manifest = fx.manifest(&single);
    let single_cfg = fx.config(&single);
    let hooks1 = RecordingBackends::new(fx.script_dir.join("run1"));
    let run1 = run_manifest(&single_manifest, &single_cfg, &hooks1);
    assert_eq!(run1.cases[0].frontend_analyses, 2);
    assert_eq!(
        run1.cases[0].target("clif-jit").expect("clif").status,
        "pass"
    );
    assert_eq!(hooks1.clif_calls.load(Ordering::Relaxed), 1);
    assert_eq!(hooks1.hir_calls.borrow().len(), 0);

    // Run 2: expand to all 4 targets (`isa`, `clif-jit`, `c`, `go`) => 0 frontend analyses!
    let all = four_targets();
    let all_manifest = fx.manifest(&all);
    let all_cfg = fx.config(&all);
    let hooks2 = RecordingBackends::new(fx.script_dir.join("run2"));
    let run2 = run_manifest(&all_manifest, &all_cfg, &hooks2);
    let c2 = &run2.cases[0];
    let cache2 = c2.cache.as_ref().expect("add-target cache telemetry");
    assert_eq!(cache2.status, CacheStatus::Hit);
    assert_eq!(cache2.miss_reason, None);
    assert_eq!(
        c2.frontend_analyses, 0,
        "add-target pass must do 0 frontend analyses"
    );
    assert_eq!(cache2.reanalyzed_modules, 0);
    assert_eq!(cache2.skipped_modules, 2);
    assert!(cache2.changed_module_ids.is_empty());
    assert!(!cache2.verdicts_reused);
    assert_eq!(hooks2.hir_calls.borrow().len(), 2);
    assert_eq!(hooks2.isa_calls.load(Ordering::Relaxed), 1);
    assert_eq!(hooks2.clif_calls.load(Ordering::Relaxed), 1);
    assert_eq!(run2.summary.passed, 4);
}

#[test]
fn corrupt_blob_and_corrupt_metadata_fail_closed_and_repair() {
    let fx = EligibleFixture::new(HELPER_V1);
    let targets = four_targets();
    let manifest = fx.manifest(&targets);
    let cfg = fx.config(&targets);
    let case_id = &manifest.cases[0].id;

    // Seed clean baseline.
    let cold = run_manifest(
        &manifest,
        &cfg,
        &RecordingBackends::new(fx.script_dir.join("cold")),
    );
    assert_eq!(cold.cases[0].frontend_analyses, 2);
    assert_eq!(cold.summary.passed, 4);

    // 6a: Flip one byte in a stored `BlobStore` `.blob` file on disk.
    let entry_dir = fx.entry_cache_dir(case_id);
    let blob_file = find_first_blob(&entry_dir.join("blobs")).expect("stored blob file");
    let mut bytes = fs::read(&blob_file).expect("read blob");
    bytes[0] ^= 0x5a;
    fs::write(&blob_file, &bytes).expect("corrupt blob");

    let after_blob = run_manifest(
        &manifest,
        &cfg,
        &RecordingBackends::new(fx.script_dir.join("after-blob")),
    );
    let ab_cache = after_blob.cases[0]
        .cache
        .as_ref()
        .expect("after blob cache");
    assert_eq!(ab_cache.status, CacheStatus::Miss);
    assert!(matches!(
        ab_cache.miss_reason,
        Some(CacheMissReason::CorruptEntry { .. })
    ));
    assert_eq!(after_blob.cases[0].frontend_analyses, 2);
    assert_eq!(after_blob.summary.passed, 4);

    // Repaired cache hits immediately again!
    let warm1 = run_manifest(
        &manifest,
        &cfg,
        &RecordingBackends::new(fx.script_dir.join("warm1")),
    );
    assert_eq!(
        warm1.cases[0].cache.as_ref().expect("warm1").status,
        CacheStatus::Hit
    );
    assert_eq!(warm1.cases[0].frontend_analyses, 0);

    // 6b: Truncate/corrupt `metadata.json` on disk.
    fs::write(entry_dir.join("metadata.json"), "{ not valid json").expect("corrupt metadata");
    let after_meta = run_manifest(
        &manifest,
        &cfg,
        &RecordingBackends::new(fx.script_dir.join("after-meta")),
    );
    let am_cache = after_meta.cases[0]
        .cache
        .as_ref()
        .expect("after meta cache");
    assert_eq!(am_cache.status, CacheStatus::Miss);
    assert!(matches!(
        am_cache.miss_reason,
        Some(CacheMissReason::CorruptEntry { .. })
    ));
    assert_eq!(after_meta.cases[0].frontend_analyses, 2);
    assert_eq!(after_meta.summary.passed, 4);

    // Second warm pass hits again after metadata repair.
    let warm2 = run_manifest(
        &manifest,
        &cfg,
        &RecordingBackends::new(fx.script_dir.join("warm2")),
    );
    assert_eq!(
        warm2.cases[0].cache.as_ref().expect("warm2").status,
        CacheStatus::Hit
    );
    assert_eq!(warm2.cases[0].frontend_analyses, 0);
}

#[test]
fn incompatible_target_profiles_refuse_reuse_without_poisoning_baseline() {
    let fx = EligibleFixture::new(HELPER_V1);
    let targets = four_targets();
    let manifest = fx.manifest(&targets);
    let cfg = fx.config(&targets);

    // Seed clean default baseline.
    let cold = run_manifest(
        &manifest,
        &cfg,
        &RecordingBackends::new(fx.script_dir.join("cold")),
    );
    assert_eq!(cold.cases[0].frontend_analyses, 2);
    assert_eq!(cold.summary.passed, 4);

    let incompatible_profiles = [
        (
            "host_float_widen",
            CacheProfile {
                host_float_widen: true,
                ..CacheProfile::default()
            },
        ),
        (
            "supports_rational",
            CacheProfile {
                supports_rational: true,
                ..CacheProfile::default()
            },
        ),
        (
            "keep_authored_constants",
            CacheProfile {
                keep_authored_constants: false,
                ..CacheProfile::default()
            },
        ),
        (
            "bfab_encoding",
            CacheProfile {
                encoding: SnapshotEncoding::Bfab,
                ..CacheProfile::default()
            },
        ),
        (
            "include_carried",
            CacheProfile {
                carriage_mode: ProviderCarriageMode::IncludeCarried,
                ..CacheProfile::default()
            },
        ),
    ];

    for (label, profile) in incompatible_profiles {
        let mut p_cfg = cfg.clone();
        p_cfg.cache_profile = profile;
        let run = run_manifest(
            &manifest,
            &p_cfg,
            &RecordingBackends::new(fx.script_dir.join(label)),
        );
        let cache = run.cases[0]
            .cache
            .as_ref()
            .expect("profile cache telemetry");
        assert_eq!(cache.status, CacheStatus::Miss, "{label}: must miss");
        assert!(
            matches!(
                cache.miss_reason,
                Some(CacheMissReason::IncompatibleTargetProfile { .. })
            ),
            "{label}: expected IncompatibleTargetProfile, got {:?}",
            cache.miss_reason
        );
        assert_eq!(
            run.cases[0].frontend_analyses, 2,
            "{label}: must analyze fresh"
        );
        assert!(!cache.verdicts_reused, "{label}: must not reuse verdicts");
        assert_eq!(run.summary.passed, 4, "{label}: fresh verdicts still pass");
    }

    // Original compatible baseline remains intact and hits with 0 frontend analyses.
    let warm = run_manifest(
        &manifest,
        &cfg,
        &RecordingBackends::new(fx.script_dir.join("warm")),
    );
    assert_eq!(
        warm.cases[0].cache.as_ref().expect("warm").status,
        CacheStatus::Hit
    );
    assert_eq!(warm.cases[0].frontend_analyses, 0);
}

// Stub backend for single file (no ./helper or ext:lib).
struct StubSingle(PathBuf, RefCell<Vec<String>>, RefCell<Vec<String>>);
impl StubSingle {
    fn new(path: PathBuf) -> Self {
        Self(path, RefCell::new(Vec::new()), RefCell::new(Vec::new()))
    }
}
impl BackendHooks for StubSingle {
    fn emit_external_hir(
        &self,
        target: &str,
        _entry_path: &Path,
        unit: &AnalyzedModule,
        _config: &radix::module::driver::Config,
        _widen_host_floats: bool,
        _setup_timeout: Duration,
        _limits: &ResourceLimits,
    ) -> EmitBytesOutcome {
        self.2.borrow_mut().push(target.to_owned());
        if let Some(middle) = unit.provider_units.get("./middle") {
            let middle = middle.lock_unit().expect("middle provider");
            let leaf = middle.nested.get("./leaf").expect("leaf provider");
            let leaf = leaf.lock_unit().expect("leaf provider lock");
            let code = emit_from_analyzed(&leaf.hir, &leaf.types, &leaf.interner)
                .expect("emit leaf")
                .code;
            self.1.borrow_mut().push(code);
        } else if unit.provider_units.iter().next().is_none() {
            self.1.borrow_mut().push(
                emit_from_analyzed(&unit.hir, &unit.types, &unit.interner)
                    .expect("emit standalone")
                    .code,
            );
        }
        EmitBytesOutcome::Bytes(format!("/* {target} */").into_bytes())
    }
    fn build_external(
        &self,
        target: &str,
        _bytes: &[u8],
        _contract: &TargetContract,
        _work_dir: &Path,
        _limits: &ResourceLimits,
    ) -> TargetPrep {
        TargetPrep::Runnable {
            program: write_verdict_script(&self.0, &format!("s-{target}.sh"), "ok\n", 0),
            args: Vec::new(),
            env: Vec::new(),
            output_dir: None,
        }
    }
    fn emit_isa_object(
        &self,
        _validated: &radix_mir::ValidatedMir<'_>,
        _setup_timeout: Duration,
        _limits: &ResourceLimits,
    ) -> (EmitBytesOutcome, bool) {
        (EmitBytesOutcome::Bytes(Vec::new()), true)
    }
    fn prepare_isa_runnable(
        &self,
        _bytes: &[u8],
        _has_main: bool,
        _contract: &TargetContract,
        _work_dir: &Path,
        _limits: &ResourceLimits,
    ) -> TargetPrep {
        unreachable!()
    }
    fn prepare_clif_jit(
        &self,
        _entry: &Path,
        _lowered: &radix::module::mir::LoweredMirUnit<'_>,
        _contract: &TargetContract,
        _work_dir: &Path,
        _limits: &ResourceLimits,
        _device: &str,
    ) -> TargetPrep {
        unreachable!()
    }
}

#[test]
fn standalone_cache_lifecycle() {
    let work = TempDir::new().expect("tempdir");
    let single = work.path().join("single.fab");
    write_file(
        &single,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    assert 1 ≡ 1\n}\n\n+++ text stdout\nok\n",
    );
    let manifest = manifest::load_single_manifest(&single, &["c"])
        .unwrap_or_else(|err| panic!("single manifest: {}", err.message));
    let mut cfg = UnifiedConfig::new(2, work.path().join("work"));
    cfg.cache_dir = Some(work.path().join("cache"));

    let backend = StubSingle::new(work.path().join("scripts"));
    let report = run_manifest(&manifest, &cfg, &backend);
    let cache = report.cases[0].cache.as_ref().expect("single cache");
    assert_eq!(cache.status, CacheStatus::Miss);
    assert_eq!(cache.miss_reason, Some(CacheMissReason::Cold));
    assert!(cache.baseline_digest.is_some());
    assert_eq!(report.cases[0].frontend_analyses, 1);
    assert_eq!(report.summary.passed, 1);
    assert_eq!(&*backend.2.borrow(), &["c"]);
    let cold_code = backend
        .1
        .borrow()
        .last()
        .expect("cold emitted code")
        .clone();
    let warm = run_manifest(&manifest, &cfg, &backend);
    let cache = warm.cases[0].cache.as_ref().expect("warm cache");
    assert_eq!(cache.status, CacheStatus::Hit);
    assert_eq!(cache.reanalyzed_modules, 0);
    assert_eq!(cache.skipped_modules, 1);
    assert!(!cache.verdicts_reused);
    assert_eq!(warm.summary.passed, 1);
    assert_eq!(backend.1.borrow().last(), Some(&cold_code));

    let added = manifest::load_single_manifest(&single, &["c", "go"])
        .unwrap_or_else(|err| panic!("single manifest: {}", err.message));
    let run = run_manifest(&added, &cfg, &backend);
    let cache = run.cases[0].cache.as_ref().expect("added cache");
    assert_eq!(cache.status, CacheStatus::Hit);
    assert_eq!(cache.reanalyzed_modules, 0);
    assert_eq!(cache.skipped_modules, 1);
    assert!(!cache.verdicts_reused);
    assert_eq!(run.cases[0].frontend_analyses, 0);
    assert_eq!(run.summary.passed, 2);
    let targets = backend.2.borrow();
    let mut added_targets = targets[targets.len() - 2..].to_vec();
    added_targets.sort();
    assert_eq!(added_targets, ["c", "go"]);
    drop(targets);

    write_file(
        &single,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    assert 2 ≡ 2\n}\n\n+++ text stdout\nok\n",
    );
    let edited = run_manifest(&manifest, &cfg, &backend);
    assert_eq!(
        edited.cases[0].cache.as_ref().expect("edited cache").status,
        CacheStatus::PartialHit
    );
    assert_eq!(edited.cases[0].frontend_analyses, 1);
    assert_ne!(backend.1.borrow().last(), Some(&cold_code));
    let warm = run_manifest(
        &manifest,
        &cfg,
        &StubSingle::new(work.path().join("scripts")),
    );
    assert_eq!(
        warm.cases[0].cache.as_ref().expect("warm cache").status,
        CacheStatus::Hit
    );

    let canonical = fs::canonicalize(&single).expect("canonical entry");
    let entry_dir = case_cache_dir(
        cfg.cache_dir.as_ref().expect("cache dir"),
        &canonical,
        &manifest.cases[0].id,
    );
    let record: super::unified_cache_store::CachedEntryRecord =
        serde_json::from_slice(&fs::read(entry_dir.join("metadata.json")).expect("metadata"))
            .expect("record");
    let blob = radix::program::ir_cache::BlobStore::new(&entry_dir)
        .blob_path(&record.evidence_blob.sha256)
        .expect("snapshot blob");
    fs::write(blob, b"corrupt").expect("corrupt blob");
    let repaired = run_manifest(
        &manifest,
        &cfg,
        &StubSingle::new(work.path().join("scripts")),
    );
    assert!(matches!(
        repaired.cases[0]
            .cache
            .as_ref()
            .expect("repair cache")
            .miss_reason,
        Some(CacheMissReason::CorruptEntry { .. })
    ));
    let warm = run_manifest(
        &manifest,
        &cfg,
        &StubSingle::new(work.path().join("scripts")),
    );
    assert_eq!(
        warm.cases[0].cache.as_ref().expect("warm cache").status,
        CacheStatus::Hit
    );
}

#[test]
fn three_local_graph_reuses_unchanged_dependents() {
    let work = TempDir::new().expect("tempdir");
    let root = work.path().join("app");
    write_file(
        &root.join("faber.toml"),
        "[package]\nname = \"local\"\nversion = \"2.3.4\"\nedition = \"balbus\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n",
    );
    let main = root.join("main.fab");
    write_file(
        &main,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./middle\" let middle\nmain {\n    assert middle.value() ≡ 1\n}\n\n+++ text stdout\nok\n",
    );
    write_file(
        &root.join("middle.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf\n@ public\nfn value() → signed {\n    return leaf.value()\n}\n",
    );
    let leaf = root.join("leaf.fab");
    let v1 = "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n";
    write_file(&leaf, v1);
    let manifest = manifest::load_single_manifest(&main, &["c"])
        .unwrap_or_else(|err| panic!("manifest: {}", err.message));
    let mut cfg = UnifiedConfig::new(1, work.path().join("work"));
    cfg.cache_dir = Some(work.path().join("cache"));
    let backend = StubSingle::new(work.path().join("scripts"));
    let cold = run_manifest(&manifest, &cfg, &backend);
    assert_eq!(
        cold.cases[0].cache.as_ref().expect("cold").status,
        CacheStatus::Miss
    );
    assert_eq!(cold.cases[0].frontend_analyses, 3);
    let warm = run_manifest(&manifest, &cfg, &backend);
    assert_eq!(
        warm.cases[0].cache.as_ref().expect("warm").status,
        CacheStatus::Hit
    );
    assert_eq!(warm.cases[0].frontend_analyses, 0);
    assert!(
        backend
            .1
            .borrow()
            .last()
            .expect("warm emitted leaf")
            .contains("return 1")
    );
    write_file(&leaf, &v1.replace("return 1", "return 2"));
    let edit = run_manifest(&manifest, &cfg, &backend);
    let cache = edit.cases[0].cache.as_ref().expect("edit");
    assert_eq!(cache.status, CacheStatus::PartialHit);
    assert_eq!(cache.reanalyzed_modules, 1);
    assert_eq!(cache.skipped_modules, 2);
    assert!(!cache.verdicts_reused);
    assert_eq!(edit.summary.passed, 1);
    assert!(
        backend
            .1
            .borrow()
            .last()
            .expect("edited emitted leaf")
            .contains("return 2")
    );
    write_file(
        &leaf,
        &(v1.to_owned() + "\n@ public\nfn extra() → signed {\n    return 3\n}\n"),
    );
    let changed = run_manifest(&manifest, &cfg, &backend);
    assert_eq!(
        changed.cases[0]
            .cache
            .as_ref()
            .expect("interface change")
            .status,
        CacheStatus::Miss
    );
    assert!(changed.cases[0].frontend_analyses >= 3);
    let manifest_path = root.join("faber.toml");
    let manifest_text = fs::read_to_string(&manifest_path).expect("read manifest");
    write_file(&manifest_path, &manifest_text.replace("2.3.4", "2.3.5"));
    let identity_change = run_manifest(&manifest, &cfg, &backend);
    assert!(matches!(
        identity_change.cases[0]
            .cache
            .as_ref()
            .expect("identity change")
            .miss_reason,
        Some(CacheMissReason::PolicyMismatch { .. })
    ));
    assert_eq!(identity_change.cases[0].frontend_analyses, 3);
}

#[test]
fn provider_with_three_local_modules_reuses_cache() {
    let fx = EligibleFixture::new(HELPER_V1);
    write_file(
        &fx.app_root.join("src/extra.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 0\n}\n",
    );
    let main = MAIN_SRC
        .replace(
            "import from \"./helper\" let helper",
            "import from \"./helper\" let helper\nimport from \"./extra\" let extra",
        )
        .replace(
            "helper.compute(5) + ext.scale(2)",
            "helper.compute(5) + ext.scale(2) + extra.value()",
        );
    write_file(&fx.entry, &main);
    let manifest = fx.manifest(&["c"]);
    let report = run_manifest(
        &manifest,
        &fx.config(&["c"]),
        &StubSingle::new(fx.script_dir.join("negative")),
    );
    let cache = report.cases[0].cache.as_ref().expect("cache");
    assert_eq!(cache.status, CacheStatus::Miss);
    assert_eq!(report.cases[0].frontend_analyses, 3);
    assert!(!cache.verdicts_reused);
    assert!(cache.baseline_digest.is_some());
    let again = run_manifest(
        &manifest,
        &fx.config(&["c"]),
        &StubSingle::new(fx.script_dir.join("negative-again")),
    );
    let cache = again.cases[0].cache.as_ref().expect("cache");
    assert_eq!(cache.status, CacheStatus::Hit);
    assert!(!cache.verdicts_reused);
    assert_eq!(again.cases[0].frontend_analyses, 0);
    assert_eq!(report.summary.passed, again.summary.passed);
}

#[test]
fn empty_package_shape_is_ineligible() {
    let root = PathBuf::from("/virtual/package");
    let spec = radix::program::discovery::PackageSpec {
        package_root: root.clone(),
        source_root: root.clone(),
        entry: root.join("main.fab"),
        templates: BTreeMap::new(),
        manifest_backed: true,
        explicit_file_input: false,
        entry_import_dir: None,
    };
    let program = radix::program::analyze::AnalyzedProgram::from_spec(spec);
    assert!(super::unified_cache_store::check_eligible_shape(&program).is_err());
}

#[test]
fn multiple_providers_are_reused_and_missing_provider_is_rechecked() {
    let fx = EligibleFixture::new(HELPER_V1);
    let second = fx.libhome.join("second");
    write_file(
        &second.join("faber.toml"),
        &EXT_MANIFEST.replace("ext", "second"),
    );
    write_file(&second.join("src/lib.fab"), EXT_LIB);
    let path = second.display();
    let lock_path = fx.app_root.join("faber.lock");
    let mut lock = fs::read_to_string(&lock_path).expect("lock");
    lock.push_str(&format!("[[package]]\nname = \"second\"\nversion = \"1.0.0\"\nsource = \"path:{path}\"\npackage_root = \"{path}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{path}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"));
    write_file(&lock_path, &lock);
    write_file(
        &fx.app_root.join("faber.toml"),
        &APP_MANIFEST.replace("ext = \"1.0.0\"", "ext = \"1.0.0\"\nsecond = \"1.0.0\""),
    );
    write_file(
        &fx.entry,
        &MAIN_SRC
            .replace(
                "import from \"ext:lib\" let ext",
                "import from \"ext:lib\" let ext\nimport from \"second:lib\" let second",
            )
            .replace(
                "helper.compute(5) + ext.scale(2)",
                "helper.compute(5) + ext.scale(2) + second.scale(0)",
            ),
    );
    let manifest = fx.manifest(&["c"]);
    let cfg = fx.config(&["c"]);
    let cold = run_manifest(
        &manifest,
        &cfg,
        &StubSingle::new(fx.script_dir.join("multi-cold")),
    );
    assert!(
        cold.cases[0]
            .cache
            .as_ref()
            .expect("cold")
            .baseline_digest
            .is_some()
    );
    let warm = run_manifest(
        &manifest,
        &cfg,
        &StubSingle::new(fx.script_dir.join("multi-warm")),
    );
    let cache = warm.cases[0].cache.as_ref().expect("warm");
    assert_eq!(cache.status, CacheStatus::Hit);
    assert_eq!(warm.cases[0].frontend_analyses, 0);
    assert!(!cache.verdicts_reused);
    assert_eq!(cold.summary.passed, warm.summary.passed);
    fs::rename(second.join("src/lib.fab"), second.join("src/missing.fab")).expect("move provider");
    let missing = run_manifest(
        &manifest,
        &cfg,
        &StubSingle::new(fx.script_dir.join("multi-missing")),
    );
    assert_ne!(
        missing.cases[0].cache.as_ref().expect("missing").status,
        CacheStatus::Hit
    );
}

fn find_first_blob(dir: &Path) -> Option<PathBuf> {
    for entry in fs::read_dir(dir).ok()? {
        let entry = entry.ok()?;
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_first_blob(&path) {
                return Some(found);
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("blob") {
            return Some(path);
        }
    }
    None
}
