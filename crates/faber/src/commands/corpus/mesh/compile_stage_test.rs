use super::*;
use crate::commands::corpus::manifest;
use crate::commands::corpus::mesh::protocol::Tier;
use faber_cli::emitter_protocol::faber_emitter_api::{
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
        let input_kind = match request.input {
            EmitterInput::Document(doc) => {
                doc_has_hir = doc.contains("+++ sexp hir");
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
        let o = compiled
            .response
            .outcomes
            .iter()
            .find(|o| o.target == t)
            .unwrap_or_else(|| panic!("missing outcome for {t}"));
        assert!(o.ok, "target {t} failed: {}", o.diagnostics);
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
        for t in ["wgsl", "basic"] {
            let call = calls_for(t).pop().unwrap();
            assert_eq!(call.input_kind, "document");
            assert!(call.doc_has_hir, "{t} document missing +++ sexp hir");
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
    }
    for t in ["rust", "swift"] {
        let call = calls_for(t).pop().unwrap();
        assert_eq!(call.verb, "emit", "{t}");
        assert_eq!(call.input_kind, "sealed_package", "{t}");
    }
    let wasm_call = calls_for("wasm").pop().unwrap();
    assert_eq!(wasm_call.verb, "emit");
    assert_eq!(wasm_call.input_kind, "package_dir");
    assert!(wasm_call.has_package_json);

    for t in ["wgsl", "basic", "roundtrip"] {
        let o = compiled
            .response
            .outcomes
            .iter()
            .find(|o| o.target == t)
            .unwrap();
        assert_eq!(o.phase, "not-applicable", "{t}");
    }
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
    let targets = ["hir", "mir", "clif-jit"];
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
        let matches: Vec<_> = compiled
            .response
            .outcomes
            .iter()
            .filter(|o| o.target == t)
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "expected exactly one outcome for target `{t}`, got {matches:?}"
        );
        #[cfg(not(feature = "lir"))]
        if matches!(t, "lir" | "isa" | "llvm" | "wasm32") {
            let o = matches[0];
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
            let o = matches[0];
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
