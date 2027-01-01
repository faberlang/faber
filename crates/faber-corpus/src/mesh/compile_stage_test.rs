use super::*;
use crate::manifest;
use crate::mesh::protocol::Tier;
use faber_cli_core::emitter_protocol::faber_emitter_api::{
    self, EmitterError, EmitterInput, EmitterPayload, EmitterRefusal, EmitterRequest, EmitterVerb,
    InProcessEmitter,
};
use std::fs;
use std::sync::{Mutex, Once};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordedCall {
    verb: String,
    input_kind: String,
    artifact_ptr: Option<usize>,
    has_package_json: bool,
    doc_has_hir: bool,
    doc_has_mir: bool,
}

static TEST_LOCK: Mutex<()> = Mutex::new(());
static CALL_LOG: Mutex<Vec<(String, RecordedCall)>> = Mutex::new(Vec::new());
static REGISTER_ONCE: Once = Once::new();

struct MockEmitter {
    name: &'static str,
    build_files: bool,
    doc_only: bool,
    sealed: bool,
}

impl InProcessEmitter for MockEmitter {
    fn target(&self) -> &'static str {
        self.name
    }
    fn supports_sealed_ir(&self) -> bool {
        self.sealed
    }
    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(format!(r#"{{"target":"{}"}}"#, self.name))
    }
    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        let mut artifact_ptr = None;
        let mut has_package_json = false;
        let mut doc_has_hir = false;
        let mut doc_has_mir = false;
        let input_kind = match request.input {
            EmitterInput::Document(doc) => {
                doc_has_hir = doc.contains("+++ sexp hir");
                doc_has_mir = doc.contains("+++ sexp mir");
                "document".to_owned()
            }
            EmitterInput::PackageDir(dir) => {
                has_package_json = dir.join("package.json").is_file();
                "package_dir".to_owned()
            }
            EmitterInput::SealedIr(ir) => {
                #[cfg(feature = "hir-fhir")]
                {
                    if let Some(art) = ir.downcast_ref::<radix_hir_fhir::HirArtifact>() {
                        artifact_ptr = Some(std::ptr::from_ref(art) as usize);
                        "sealed_artifact".to_owned()
                    } else if ir
                        .downcast_ref::<(
                            radix_hir_fhir::emitter_package::EmitterPackage,
                            Vec<radix_hir_fhir::HirArtifact>,
                        )>()
                        .is_some()
                    {
                        "sealed_package".to_owned()
                    } else {
                        "sealed_other".to_owned()
                    }
                }
                #[cfg(not(feature = "hir-fhir"))]
                {
                    let _ = ir;
                    "sealed_other".to_owned()
                }
            }
        };
        CALL_LOG.lock().unwrap().push((
            self.name.to_owned(),
            RecordedCall {
                verb: request.verb.as_str().to_owned(),
                input_kind: input_kind.clone(),
                artifact_ptr,
                has_package_json,
                doc_has_hir,
                doc_has_mir,
            },
        ));
        if self.build_files && request.verb == EmitterVerb::BuildFiles {
            let ext = default_ext(self.name);
            let json = serde_json::json!({
                "entry": format!("main.{ext}"),
                "files": [
                    {"path": format!("helper.{ext}"), "text": "// helper\n"},
                    {"path": format!("main.{ext}"), "text": "// main\n"}
                ]
            });
            return Ok(EmitterPayload::text(json.to_string()));
        }
        if self.doc_only && input_kind != "document" {
            return Err(EmitterError::Refusal(EmitterRefusal {
                status: 64,
                kind: "usage".to_owned(),
                category: "usage".to_owned(),
                issue: "doc_only".to_owned(),
                target: self.name.to_owned(),
                shape: String::new(),
                message: "expected document input".to_owned(),
            }));
        }
        let payload = match self.name {
            "wasm" => EmitterPayload::bytes(b"\0asm\x01\0\0\0".to_vec()),
            "basic" => EmitterPayload::text("10 REM emitted\n".to_owned()),
            other => EmitterPayload::text(format!("// emitted {other}\n")),
        };
        Ok(payload)
    }
}

fn ensure_mock_emitters() {
    static C: MockEmitter = MockEmitter {
        name: "c",
        build_files: true,
        doc_only: false,
        sealed: true,
    };
    static GO: MockEmitter = MockEmitter {
        name: "go",
        build_files: true,
        doc_only: false,
        sealed: true,
    };
    static PY: MockEmitter = MockEmitter {
        name: "python",
        build_files: true,
        doc_only: false,
        sealed: true,
    };
    static TS: MockEmitter = MockEmitter {
        name: "ts",
        build_files: true,
        doc_only: false,
        sealed: true,
    };
    static RS: MockEmitter = MockEmitter {
        name: "rust",
        build_files: false,
        doc_only: false,
        sealed: true,
    };
    static SW: MockEmitter = MockEmitter {
        name: "swift",
        build_files: false,
        doc_only: false,
        sealed: true,
    };
    static WASM: MockEmitter = MockEmitter {
        name: "wasm",
        build_files: false,
        doc_only: false,
        sealed: false,
    };
    static WGSL: MockEmitter = MockEmitter {
        name: "wgsl",
        build_files: false,
        doc_only: true,
        sealed: false,
    };
    static BASIC: MockEmitter = MockEmitter {
        name: "basic",
        build_files: false,
        doc_only: true,
        sealed: false,
    };
    REGISTER_ONCE.call_once(|| {
        for e in [&C, &GO, &PY, &TS, &RS, &SW, &WASM, &WGSL, &BASIC] {
            faber_emitter_api::register(e);
        }
    });
}

fn calls_for(target: &str) -> Vec<RecordedCall> {
    CALL_LOG
        .lock()
        .unwrap()
        .iter()
        .filter(|(t, _)| t == target)
        .map(|(_, c)| c.clone())
        .collect()
}

fn clear_calls() {
    CALL_LOG.lock().unwrap().clear();
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn make_request(id: &str, targets: &[&str]) -> CompileCaseRequest {
    CompileCaseRequest {
        job_id: "job-1".to_owned(),
        case_id: id.to_owned(),
        input_path: id.to_owned(),
        targets: targets.iter().map(|s| (*s).to_owned()).collect(),
        tier: Tier::Check,
        timeout_ms: 10_000,
    }
}

#[test]
fn package_files_v1_validates_strict_schema() {
    let ok = br#"{"entry":"main.c","files":[{"path":"helper.c","text":"int h(void);"},{"path":"main.c","text":"int main(void){return 0;}"}]}"#;
    let set = parse_package_files_v1(ok, "c").unwrap();
    assert_eq!(set.target, "c");
    assert_eq!(set.entry, "main.c");
    assert_eq!(set.files.len(), 2);

    let with_ver = br#"{"version":1,"entry":"main.c","files":[{"path":"main.c","text":"x"}]}"#;
    assert!(parse_package_files_v1(with_ver, "c").is_err());
    assert!(parse_package_files_v1(br#"{"entry":"","files":[]}"#, "c").is_err());
    assert!(parse_package_files_v1(br#"{"entry":"main.c","files":[]}"#, "c").is_err());
    assert!(
        parse_package_files_v1(
            br#"{"entry":"missing.c","files":[{"path":"other.c","text":"x"}]}"#,
            "c"
        )
        .is_err()
    );
}

#[test]
fn single_file_single_frontend_analysis_and_zero_reanalyses() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_mock_emitters();
    clear_calls();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("single.fab");
    fs::write(
        &path,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let f32 x ← 1.5\n    let signed y ← 0\n}\n",
    )
    .unwrap();
    let targets = [
        "hir", "c", "python", "go", "rust", "swift", "ts", "wasm", "wgsl", "basic", "mir",
        "clif-jit",
    ];
    let set = manifest::load_single_manifest(&path, &targets)
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let entry = &set.cases[0];
    let req = make_request(&entry.id, &targets);
    let compiled = compile_case(&req, entry, &CompileStageConfig::new("cpu"));

    assert_eq!(compiled.frontend_analyses, 1);
    assert_eq!(compiled.dispatched_reanalyses, 0);
    assert_eq!(compiled.shared_mir_lowerings, 1);
    assert!(!compiled.cache_hit);

    for t in targets {
        let in_outcomes = compiled.response.outcomes.iter().any(|o| o.target == t);
        let in_artifacts = compiled.response.artifacts.iter().any(|a| a.target == t);
        assert_ne!(
            in_outcomes, in_artifacts,
            "target {t} must appear in exactly one of outcomes ({in_outcomes}) or artifacts ({in_artifacts})"
        );
    }
    for t in ["hir", "wasm", "basic", "mir", "clif-jit"] {
        let o = compiled
            .response
            .outcomes
            .iter()
            .find(|o| o.target == t)
            .unwrap_or_else(|| panic!("missing outcome for {t}"));
        assert!(o.ok, "target {t} failed: {}", o.diagnostics);
        assert!(
            !compiled.response.artifacts.iter().any(|a| a.target == t),
            "in-process target {t} must not also emit Stage-2 artifact"
        );
    }
    for t in ["c", "python", "go", "rust", "swift", "ts", "wgsl"] {
        assert!(
            compiled.response.artifacts.iter().any(|a| a.target == t),
            "Stage-2 target {t} missing artifact"
        );
        assert!(
            !compiled.response.outcomes.iter().any(|o| o.target == t),
            "Stage-2 target {t} must not emit premature outcome"
        );
    }

    #[cfg(feature = "hir-fhir")]
    {
        let c_ptr = calls_for("c").last().unwrap().artifact_ptr;
        let py_ptr = calls_for("python").last().unwrap().artifact_ptr;
        assert!(c_ptr.is_some());
        assert_eq!(c_ptr, py_ptr, "c and python must share widened HirArtifact");
        let go_ptr = calls_for("go").last().unwrap().artifact_ptr;
        assert!(go_ptr.is_some());
        assert_ne!(c_ptr, go_ptr, "widened and unwidened artifacts must differ");
        for t in ["rust", "swift", "ts"] {
            assert_eq!(
                calls_for(t).last().unwrap().artifact_ptr,
                go_ptr,
                "{t} must share unwidened HirArtifact with go"
            );
        }
        {
            let wgsl = calls_for("wgsl").pop().unwrap();
            assert_eq!(wgsl.input_kind, "document");
            assert!(wgsl.doc_has_hir, "wgsl document missing +++ sexp hir");
        }
        {
            let basic = calls_for("basic").pop().unwrap();
            assert_eq!(basic.input_kind, "document");
            assert!(basic.doc_has_hir, "basic document missing +++ sexp hir");
            assert!(basic.doc_has_mir, "basic document missing +++ sexp mir");
        }
    }
}

#[test]
fn multi_file_product_package_uses_build_files_and_marks_single_file_only_na() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_mock_emitters();
    clear_calls();
    let dir = tempfile::TempDir::new().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"mf-test\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        src.join("helper.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule helper\n\n@ public\nfn add(signed a, signed b) → signed {\n    return a + b\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./helper\" let h\n\nmain {\n    let signed s ← h.add(1, 2)\n}\n",
    )
    .unwrap();

    let targets = [
        "c",
        "ts",
        "go",
        "python",
        "rust",
        "swift",
        "wasm",
        "wgsl",
        "basic",
        "roundtrip",
    ];
    let set = manifest::load_single_manifest(dir.path(), &targets)
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let entry = &set.cases[0];
    let req = make_request(&entry.id, &targets);
    let compiled = compile_case(&req, entry, &CompileStageConfig::new("cpu"));

    assert_eq!(compiled.frontend_analyses, 2);
    assert_eq!(compiled.dispatched_reanalyses, 0);

    for t in ["c", "ts", "go", "python"] {
        let call = calls_for(t).pop().unwrap();
        assert_eq!(call.verb, "build-files", "{t}");
        assert_eq!(call.input_kind, "sealed_package", "{t}");
        let set = compiled
            .response
            .artifacts
            .iter()
            .find(|a| a.target == t)
            .unwrap();
        assert_eq!(set.files.len(), 2, "{t}");
        assert!(
            !compiled.response.outcomes.iter().any(|o| o.target == t),
            "Stage-2 target {t} must not emit premature outcome"
        );
    }
    for t in ["rust", "swift"] {
        let call = calls_for(t).pop().unwrap();
        assert_eq!(call.verb, "emit", "{t}");
        assert_eq!(call.input_kind, "sealed_package", "{t}");
        assert!(
            compiled.response.artifacts.iter().any(|a| a.target == t),
            "Stage-2 target {t} missing artifact"
        );
        assert!(
            !compiled.response.outcomes.iter().any(|o| o.target == t),
            "Stage-2 target {t} must not emit premature outcome"
        );
    }
    let wasm_call = calls_for("wasm").pop().unwrap();
    assert_eq!(wasm_call.verb, "emit");
    assert_eq!(wasm_call.input_kind, "package_dir");
    assert!(wasm_call.has_package_json);
    assert!(
        compiled
            .response
            .outcomes
            .iter()
            .any(|o| o.target == "wasm")
    );
    assert!(
        !compiled
            .response
            .artifacts
            .iter()
            .any(|a| a.target == "wasm")
    );

    for t in ["wgsl", "basic", "roundtrip"] {
        let o = compiled
            .response
            .outcomes
            .iter()
            .find(|o| o.target == t)
            .unwrap();
        assert_eq!(o.phase, "not-applicable", "{t}");
        assert!(!compiled.response.artifacts.iter().any(|a| a.target == t));
    }
    assert!(
        calls_for("basic").is_empty(),
        "basic must not be invoked on multi-file packages"
    );

    // Multi-file package requesting only `basic` short-circuits before view/qualify/MIR lowering.
    let basic_only_req = make_request(&entry.id, &["basic"]);
    let basic_only_set = manifest::load_single_manifest(dir.path(), &["basic"])
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let basic_only = compile_case(
        &basic_only_req,
        &basic_only_set.cases[0],
        &CompileStageConfig::new("cpu"),
    );
    assert_eq!(basic_only.shared_mir_lowerings, 0);
    let bo = basic_only
        .response
        .outcomes
        .iter()
        .find(|o| o.target == "basic")
        .unwrap();
    assert!(bo.ok);
    assert_eq!(bo.phase, "not-applicable");
}

#[test]
fn libhome_package_resolution_cross_package_ad() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_mock_emitters();
    let pkg = repo_root().join("corpus/product/cross-package-ad");
    let targets = ["hir"];
    let set = manifest::load_single_manifest(&pkg, &targets)
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let entry = &set.cases[0];
    assert!(
        entry.package_library_home.is_some(),
        "expected package_library_home for cross-package-ad"
    );

    let cfg = CompileStageConfig::new("cpu");
    assert!(cfg.library_home.is_none());
    let req = make_request(&entry.id, &targets);
    let compiled = compile_case(&req, entry, &cfg);
    assert_eq!(compiled.dispatched_reanalyses, 0);
    let o = compiled
        .response
        .outcomes
        .iter()
        .find(|o| o.target == "hir")
        .unwrap();
    assert!(o.ok, "cross-package-ad hir emit failed: {}", o.diagnostics);
}

#[test]
fn compile_stage_with_v2_cache_warm_hit_zero_frontend_analyses() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_mock_emitters();
    let src_dir = tempfile::TempDir::new().unwrap();
    let cache_dir = tempfile::TempDir::new().unwrap();
    let path = src_dir.path().join("cached.fab");
    fs::write(
        &path,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"§\\n\"(77)\n}\n",
    )
    .unwrap();
    let targets = [
        "roundtrip",
        "wgsl",
        "basic",
        "c",
        "go",
        "ts",
        "python",
        "rust",
        "swift",
        "hir",
        "mir",
        "clif-jit",
    ];
    let set = manifest::load_single_manifest(&path, &targets)
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let entry = &set.cases[0];
    let req = make_request(&entry.id, &targets);
    let mut cfg = CompileStageConfig::new("cpu");
    cfg.cache_dir = Some(cache_dir.path().to_path_buf());

    let cold = compile_case(&req, entry, &cfg);
    assert!(!cold.cache_hit);
    assert_eq!(cold.frontend_analyses, 1);
    assert_eq!(cold.dispatched_reanalyses, 0);

    let warm = compile_case(&req, entry, &cfg);
    assert!(warm.cache_hit);
    assert_eq!(warm.frontend_analyses, 0);
    assert_eq!(warm.dispatched_reanalyses, 0);
    assert!(warm.cache_telemetry.is_some_and(|t| !t.verdicts_reused));

    let strip_timing = |outcomes: &[PreJudgedOutcome]| -> Vec<PreJudgedOutcome> {
        outcomes
            .iter()
            .map(|o| {
                let mut cloned = o.clone();
                cloned.timing_ms = 0;
                cloned
            })
            .collect()
    };
    assert_eq!(
        strip_timing(&warm.response.outcomes),
        strip_timing(&cold.response.outcomes),
        "warm-cache outcomes must match cold outcomes identically (ignoring timing_ms)"
    );
    assert_eq!(
        warm.response.artifacts, cold.response.artifacts,
        "warm-cache artifacts must match cold artifacts identically"
    );
    for t in ["roundtrip", "wgsl", "basic"] {
        if let Some(o) = warm.response.outcomes.iter().find(|o| o.target == t) {
            assert_ne!(
                o.phase, "not-applicable",
                "single-file target {t} must not become not-applicable on warm V2Store hit"
            );
        }
    }
}

#[test]
fn lir_and_kir_targets_always_emit_one_outcome_each() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_mock_emitters();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("lir_kir.fab");
    fs::write(
        &path,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed _x ← 1\n}\n",
    )
    .unwrap();
    let targets = [
        "mir", "lir", "isa", "llvm", "wasm32", "kir", "metal", "cuda", "amd",
    ];
    let set = manifest::load_single_manifest(&path, &targets)
        .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
    let entry = &set.cases[0];
    let req = make_request(&entry.id, &targets);
    let compiled = compile_case(&req, entry, &CompileStageConfig::new("cpu"));

    assert_eq!(compiled.dispatched_reanalyses, 0);
    for t in targets {
        let out_count = compiled
            .response
            .outcomes
            .iter()
            .filter(|o| o.target == t)
            .count();
        let art_count = compiled
            .response
            .artifacts
            .iter()
            .filter(|a| a.target == t)
            .count();
        assert_eq!(
            out_count + art_count,
            1,
            "expected exactly one outcome or artifact for target `{t}`, got out={out_count} art={art_count}"
        );
        #[cfg(not(feature = "lir"))]
        if matches!(t, "lir" | "isa" | "llvm" | "wasm32") {
            let o = compiled
                .response
                .outcomes
                .iter()
                .find(|o| o.target == t)
                .unwrap();
            assert!(!o.ok, "{t} should report unavailable without `lir` feature");
            assert_eq!(o.phase, "emit", "{t}");
            assert_eq!(o.refusal_class.as_deref(), Some("never"), "{t}");
            assert!(
                o.diagnostics.contains("without `lir` feature"),
                "{t}: {}",
                o.diagnostics
            );
        }
        #[cfg(not(feature = "kir"))]
        if matches!(t, "kir" | "metal" | "cuda" | "amd") {
            let o = compiled
                .response
                .outcomes
                .iter()
                .find(|o| o.target == t)
                .unwrap();
            assert!(!o.ok, "{t} should report unavailable without `kir` feature");
            assert_eq!(o.phase, "emit", "{t}");
            assert_eq!(o.refusal_class.as_deref(), Some("never"), "{t}");
            assert!(
                o.diagnostics.contains("without `kir` feature"),
                "{t}: {}",
                o.diagnostics
            );
        }
    }
}

#[test]
fn stage1_artifacts_dispatch_through_scheduler_to_stage2_workers() {
    use crate::mesh::protocol::{
        MAX_WIRE_PAYLOAD_BYTES, RegisterRequest, TargetCapability, WorkerKind,
        compile_worker_route, worker_route,
    };
    use crate::mesh::scheduler::{MeshScheduler, SchedulerAction, SchedulerConfig};
    use std::time::Instant;

    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ensure_mock_emitters();
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("dispatch.fab");
    fs::write(
        &path,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    let signed _x ← 1\n}\n",
    )
    .unwrap();

    for (tier, targets, expected_stage2) in [
        (Tier::Check, vec!["hir", "python"], vec!["python"]),
        (
            Tier::Run,
            vec!["hir", "python", "wasm"],
            vec!["python", "wasm"],
        ),
    ] {
        let set = manifest::load_single_manifest(&path, &targets)
            .unwrap_or_else(|e| panic!("manifest load failed: {e}"));
        let entry = set.cases[0].clone();
        let target_names: Vec<String> = targets.iter().map(|s| (*s).to_owned()).collect();
        let mut sched = MeshScheduler::new(
            vec![entry.clone()],
            SchedulerConfig::default_for(tier, target_names.clone(), 1),
        );
        sched.on_worker_registered(RegisterRequest {
            protocol_version: crate::mesh::protocol::PROTOCOL_VERSION,
            worker_id: "c-1".to_owned(),
            node_id: "1".to_owned(),
            route: compile_worker_route("c-1"),
            kind: WorkerKind::Compile,
            slots: 2,
            max_inflight_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
            capabilities: Vec::new(),
        });
        sched.on_worker_registered(RegisterRequest {
            protocol_version: crate::mesh::protocol::PROTOCOL_VERSION,
            worker_id: "t-1".to_owned(),
            node_id: "2".to_owned(),
            route: worker_route("t-1"),
            kind: WorkerKind::Target,
            slots: 4,
            max_inflight_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
            capabilities: expected_stage2
                .iter()
                .map(|t| TargetCapability {
                    target: (*t).to_owned(),
                    tiers: vec![tier],
                    toolchain_id: "mock".to_owned(),
                    max_payload_bytes: MAX_WIRE_PAYLOAD_BYTES as u64,
                })
                .collect(),
        });
        let now = Instant::now();
        let actions = sched.poll_actions(now);
        let (compile_req_id, compile_req) = actions
            .into_iter()
            .find_map(|a| match a {
                SchedulerAction::DispatchCompile {
                    req_id, request, ..
                } => Some((req_id, request)),
                _ => None,
            })
            .expect("expected DispatchCompile");
        let compiled = compile_case(&compile_req, &entry, &CompileStageConfig::new("cpu"));
        for t in &targets {
            let in_o = compiled.response.outcomes.iter().any(|o| o.target == *t);
            let in_a = compiled.response.artifacts.iter().any(|a| a.target == *t);
            assert_ne!(in_o, in_a, "{tier:?} target {t} violated disjointness");
        }
        sched.on_compile_complete(compile_req_id, compiled.response);
        let dispatched: Vec<String> = sched
            .poll_actions(now)
            .into_iter()
            .filter_map(|a| match a {
                SchedulerAction::DispatchTarget { target, .. } => Some(target),
                _ => None,
            })
            .collect();
        for t in expected_stage2 {
            assert!(
                dispatched.iter().any(|d| d == t),
                "{tier:?}: expected DispatchTarget for `{t}`, got {dispatched:?}"
            );
        }
    }
}

#[test]
fn emitter_panic_is_isolated_to_panicking_target_and_refusal_formats_e1765() {
    struct PanicEmitter;
    impl InProcessEmitter for PanicEmitter {
        fn target(&self) -> &'static str {
            "panic-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("{}".to_owned())
        }
        fn execute(&self, _request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            panic!("boom inside emitter");
        }
    }
    let req = EmitterRequest {
        verb: EmitterVerb::Emit,
        input: EmitterInput::Document(""),
        options: faber_cli_core::emitter_protocol::faber_emitter_api::EmitterOptions::default(),
    };
    let err = execute_emitter_isolated(&PanicEmitter, req).expect_err("panic must become Err");
    assert!(
        err.contains("emitter panicked: boom inside emitter"),
        "unexpected panic err: {err}"
    );
    let outcome = outcome_from_emit_err("swift", "emit", &err, 1);
    assert!(!outcome.ok);
    assert_eq!(outcome.phase, "emit");
    assert!(outcome.refusal_class.is_none());

    let refusal = EmitterError::Refusal(EmitterRefusal {
        status: 65,
        kind: "not_yet".to_owned(),
        category: "not_yet".to_owned(),
        issue: "sample_not_yet".to_owned(),
        target: "c".to_owned(),
        shape: "sample".to_owned(),
        message: "not yet".to_owned(),
    });
    let formatted = format_emitter_error(&refusal);
    assert!(formatted.starts_with("error[E1765] codegen\n"));
    assert!(formatted.contains("sample_not_yet"));
}

#[test]
fn never_and_unsupported_emitter_refusals_preserve_class_and_feature_with_e1765_prefix() {
    struct RefusalEmitter(EmitterRefusal);
    impl InProcessEmitter for RefusalEmitter {
        fn target(&self) -> &'static str {
            "refusal-test"
        }
        fn capabilities_json(&self) -> Result<String, EmitterError> {
            Ok("{}".to_owned())
        }
        fn execute(&self, _request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
            Err(EmitterError::Refusal(self.0.clone()))
        }
    }

    for (category, issue, expected_class) in [
        ("never", "target_feature_never", "never"),
        ("unsupported", "target_feature_absent", "never"),
        ("unsupported", "target_feature_not_yet", "not-yet"),
    ] {
        let emitter = RefusalEmitter(EmitterRefusal {
            status: 65,
            kind: "refusal".to_owned(),
            category: category.to_owned(),
            issue: issue.to_owned(),
            target: "c".to_owned(),
            shape: "sample".to_owned(),
            message: "refused".to_owned(),
        });
        let req = EmitterRequest {
            verb: EmitterVerb::Emit,
            input: EmitterInput::Document(""),
            options: faber_cli_core::emitter_protocol::faber_emitter_api::EmitterOptions::default(),
        };
        let err = execute_emitter_isolated(&emitter, req).expect_err("refusal must become Err");
        assert!(
            err.starts_with("error[E1765] codegen\n"),
            "missing E1765 prefix: {err}"
        );
        let outcome = outcome_from_emit_err("c", "emit", &err, 1);
        assert!(!outcome.ok);
        assert_eq!(outcome.refusal_class.as_deref(), Some(expected_class));
        assert_eq!(outcome.refusal_feature.as_deref(), Some(issue));
    }
}
