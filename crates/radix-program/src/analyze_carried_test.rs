//! Carried-provider identity preservation for transitive `faber:*` Norma imports.

use std::collections::BTreeMap;
use std::fs;

use radix_module::codegen::Target;
use radix_module::driver::Config;

use crate::analyze::{
    AnalyzedProgram, AnalyzedProgramNode, ModuleId, analyze_package_retaining_library_cache,
    link_snapshot_entry,
};
use crate::discovery::PackageSpec;
use crate::test_support::{test_analysis_seams, test_temp_dir};

#[test]
fn link_snapshot_entry_canonicalizes_transitive_faber_provider_identity() {
    let dir = test_temp_dir("carried-faber-provider-identity");
    let entry = dir.path().join("main.fab");
    fs::write(
        &entry,
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"ok\\n\"\n}\n",
    )
    .expect("write fixture");
    let canonical_entry = fs::canonicalize(&entry).expect("canonicalize fixture");
    let config = Config::default().with_target(Target::HirFhir);
    let (analyzed, _) =
        analyze_package_retaining_library_cache(&config, &canonical_entry, &test_analysis_seams())
            .expect("analyze console fixture");
    let entry_id = analyzed.entry.clone().expect("entry id");
    let node = analyzed.nodes.get(&entry_id).expect("entry node").clone();
    let reader = node
        .locale_pack
        .clone()
        .or(analyzed.locale_pack.clone())
        .expect("resolved reader");

    let root = canonical_entry.parent().expect("parent dir").to_owned();
    let spec = PackageSpec {
        package_root: root.clone(),
        source_root: root,
        entry: canonical_entry.clone(),
        templates: BTreeMap::new(),
        manifest_backed: false,
        explicit_file_input: true,
        entry_import_dir: None,
    };
    let id = ModuleId::for_spec(&spec, node.module_segments.clone());
    let mut graph = AnalyzedProgram::from_spec(spec);
    graph.locale_pack = Some(reader.clone());
    graph.entry = Some(id.clone());
    graph.roots.push(id.clone());
    graph.nodes.insert(
        id,
        AnalyzedProgramNode {
            path: canonical_entry.clone(),
            module_segments: node.module_segments,
            is_entry: true,
            analysis: node.analysis,
            file_interface: Default::default(),
            export_names: Vec::new(),
            namespace_exports: BTreeMap::new(),
            portable_hir_import_digests: None,
            expanded_library_imports: Vec::new(),
            locale_pack: Some(reader.clone()),
        },
    );

    link_snapshot_entry(&mut graph).expect("link carried console and transitive faber:fault");

    let fault_node = graph
        .nodes
        .values()
        .find(|n| {
            n.analysis
                .module_identity
                .as_ref()
                .is_some_and(|ident| ident.module_path.as_slice() == ["fault"])
        })
        .expect("carried fault provider node");
    let fault_identity = fault_node
        .analysis
        .module_identity
        .as_ref()
        .expect("fault identity");
    assert_eq!(
        fault_identity.provider, "package",
        "transitive `faber:fault` must recover its resolved package identity"
    );
    assert_eq!(
        fault_identity.package.as_deref(),
        Some("norma"),
        "transitive `faber:fault` must resolve to canonical package `norma`"
    );

    #[cfg(feature = "package-mir")]
    {
        let native = config
            .with_target(Target::MirClif)
            .with_resolved_locale_pack(reader);
        crate::qualify::qualify_program(&mut graph, &native).expect("qualify linked snapshot");
        crate::mir::with_check_lowered_package_mir_qualified(
            &native,
            graph,
            None,
            &crate::test_support::test_mir_seams(),
            |lowered| {
                assert!(
                    !lowered.validated.program().functions.is_empty(),
                    "lowered MIR should contain functions"
                );
            },
        )
        .expect("MIR lowering and validation must succeed without E0470 type mismatch");
    }
}
