use super::*;
use crate::analyze::{ModuleGraph, ModuleId};
use crate::artifact_plan::PackageId;
use radix_module::driver::{AnalyzeRequest, Session, analyze_source};
use radix_program_core::discovery::PackageSpec;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[test]
fn unregistered_deferred_evaluator_fails_closed() {
    let empty_slot: OnceLock<DeferredModuleEvaluator> = OnceLock::new();
    let config = Config::default();
    let session = Session::new(config.clone());
    let mut analysis = analyze_source(&session, "main.fab", "main {}", AnalyzeRequest::default())
        .expect("minimal source analyzes");
    let spec = PackageSpec {
        package_root: PathBuf::from("/tmp/pkg"),
        source_root: PathBuf::from("/tmp/pkg"),
        entry: PathBuf::from("/tmp/pkg/main.fab"),
        templates: BTreeMap::new(),
        manifest_backed: false,
        explicit_file_input: false,
        entry_import_dir: None,
    };
    let imports = ModuleGraph::default();
    let nodes = BTreeMap::new();
    let library_resolver = LibraryResolver::with_optional_home(None);
    let link = DeferredLink {
        spec: &spec,
        imports: &imports,
        nodes: &nodes,
        config: &config,
        library_resolver: &library_resolver,
    };
    let mut library_cache = LibraryInterfaceCache::with_config(&config);
    let module = ModuleId {
        package: PackageId {
            name: "pkg".to_owned(),
            version: None,
        },
        segments: vec!["main".to_owned()],
    };
    let result = evaluate_with_slot(
        &empty_slot,
        &link,
        &module,
        &mut analysis,
        Path::new("main.fab"),
        "main {}",
        &mut library_cache,
    );
    let diags = result.expect_err("unregistered deferred evaluator must fail closed");
    assert_eq!(diags.len(), 1);
    assert_eq!(
        diags[0].diagnostic_id,
        Some(DiagnosticId::PackageBuildFailed)
    );
    assert!(
        diags[0]
            .args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "deferred_comptime_evaluator_unregistered"),
        "expected unregistered issue arg, got: {:?}",
        diags[0].args
    );
}
