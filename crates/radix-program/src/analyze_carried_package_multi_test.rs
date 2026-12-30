use super::*;
use crate::analyze::analyze_package_retaining_library_cache;
use crate::library::library_cached_analysis;
use crate::test_support::{test_analysis_seams, test_temp_dir};
use radix_module::codegen::Target;
use radix_module::driver::Config;
use std::fs;

fn render(unit: &AnalyzedModule) -> String {
    radix_module::driver::emit_from_analyzed(&unit.hir, &unit.types, &unit.interner)
        .expect("emit analyzed unit")
        .code
}

struct DuplicateProviderMap<'a>(&'a QualifiedProviderEvidence);

impl serde::Serialize for DuplicateProviderMap<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("first:lib", self.0)?;
        map.serialize_entry("first:lib", self.0)?;
        map.end()
    }
}

#[derive(serde::Deserialize)]
struct DecodedProviderMap(
    #[serde(deserialize_with = "deserialize_provider_map")]
    BTreeMap<String, QualifiedProviderEvidence>,
);

#[test]
fn multi_provider_round_trip_and_reject_invalid_handles() {
    let dir = test_temp_dir("multi-provider-snapshot");
    let root = dir.path();
    let app = root.join("app");
    fs::create_dir_all(app.join("src")).expect("app directory");
    let mut lock = String::new();
    for name in ["shared", "first", "second"] {
        let lib = root.join("libhome").join(name);
        fs::create_dir_all(lib.join("src")).expect("library directory");
        fs::write(lib.join("faber.toml"), format!("[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[library]\nprovider = \"{name}\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n[locale]\nlocale = \"en\"\n")).expect("library manifest");
        let source = if name != "shared" {
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"shared:lib\" let shared\n@ public\nfn value() → signed {\n    return shared.value()\n}\n"
        } else {
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n"
        };
        fs::write(lib.join("src/lib.fab"), source).expect("library source");
        if name != "shared" {
            use std::io::Write;
            let mut manifest = fs::OpenOptions::new()
                .append(true)
                .open(lib.join("faber.toml"))
                .expect("manifest");
            manifest
                .write_all(b"[dependencies]\nshared = \"1.0.0\"\n")
                .expect("dependency");
        }
        let path = lib.display();
        lock.push_str(&format!("[[package]]\nname = \"{name}\"\nversion = \"1.0.0\"\nsource = \"path:{path}\"\npackage_root = \"{path}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{path}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"));
    }
    fs::write(app.join("faber.toml"), "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[dependencies]\nfirst = \"1.0.0\"\nsecond = \"1.0.0\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n").expect("app manifest");
    for name in ["first", "second"] {
        fs::write(root.join("libhome").join(name).join("faber.lock"), &lock).expect("library lock");
    }
    fs::write(app.join("faber.lock"), lock).expect("lock");
    fs::write(app.join("src/main.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./middle\" let middle\nimport from \"first:lib\" let first\nimport from \"second:lib\" let second\nmain {\n    assert middle.value() + first.value() + second.value() ≡ 3\n}\n").expect("entry");
    fs::write(app.join("src/middle.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf\nimport from \"first:lib\" let first\n@ public\nfn value() → signed {\n    return leaf.value() + first.value() - 1\n}\n").expect("middle");
    fs::write(app.join("src/leaf.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n").expect("leaf");
    let cfg = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(root.join("libhome"));
    let (program, mut cache) =
        analyze_package_retaining_library_cache(&cfg, &app, &test_analysis_seams())
            .expect("analyze");
    assert!(program.diagnostics.iter().all(|d| !d.is_error()));
    let mut inputs = Vec::new();
    for name in ["first", "second"] {
        let binding = program
            .nodes
            .values()
            .flat_map(|n| &n.expanded_library_imports)
            .find(|i| i.module.package == name)
            .expect("import");
        let analysis = library_cached_analysis(binding, &program.library_resolver, &mut cache)
            .expect("provider analysis")
            .clone();
        let exports = collect_export_surface(&analysis.hir, &analysis.interner)
            .into_keys()
            .collect();
        inputs.push(QualifiedProviderInput {
            import_path: format!("{name}:lib"),
            identity: InterfaceLibraryIdentity {
                provider: "package".to_owned(),
                package: Some(name.to_owned()),
                module_path: vec!["lib".to_owned()],
            },
            analysis,
            source_hash: sha256_hex(
                &fs::read(root.join("libhome").join(name).join("src/lib.fab"))
                    .expect("provider source"),
            ),
            locale_pack: LocalePack::from_toml_path(
                radix_module::locale::workspace_locale_pack_path("en"),
            )
            .expect("reader"),
            export_names: exports,
        });
    }
    let hashes = program
        .nodes
        .values()
        .map(|n| {
            (
                n.path.clone(),
                sha256_hex(&fs::read(&n.path).expect("source")),
            )
        })
        .collect();
    let snapshot = capture_multi_provider_package_snapshot(
        &program,
        Some("app".into()),
        &hashes,
        &inputs,
        None,
    )
    .expect("capture");
    assert!(
        capture_multi_provider_package_snapshot(&program, None, &hashes, &inputs[..1], None)
            .is_err()
    );
    let mut conflicting = inputs.clone();
    conflicting[0].analysis.provider_units.insert(
        "shared:lib",
        CarriedProviderUnit::Failed {
            message: "conflicting nested provider".to_owned(),
        },
    );
    assert!(
        capture_multi_provider_package_snapshot(&program, None, &hashes, &conflicting, None)
            .is_err()
    );
    let mut duplicate = inputs.clone();
    duplicate.push(inputs[0].clone());
    assert!(
        capture_multi_provider_package_snapshot(&program, None, &hashes, &duplicate, None).is_err()
    );
    let valid_map = postcard::to_allocvec(&snapshot.providers).expect("provider map encoding");
    let DecodedProviderMap(valid_providers) =
        postcard::from_bytes(&valid_map).expect("provider map decoding");
    assert_eq!(valid_providers.len(), 2);
    let duplicates = postcard::to_allocvec(&DuplicateProviderMap(&snapshot.providers["first:lib"]))
        .expect("duplicate map encoding");
    assert!(postcard::from_bytes::<DecodedProviderMap>(&duplicates).is_err());
    let local_outputs: BTreeMap<_, _> = program
        .nodes
        .values()
        .map(|node| {
            (
                node.path.strip_prefix(&app).expect("local path").to_owned(),
                render(&node.analysis),
            )
        })
        .collect();
    let provider_outputs: BTreeMap<_, _> = inputs
        .iter()
        .map(|input| (input.import_path.clone(), render(&input.analysis)))
        .collect();
    let first_carried = program
        .nodes
        .values()
        .find_map(|node| node.analysis.provider_units.get("first:lib"))
        .expect("first carried");
    let first_unit = first_carried.lock_unit().expect("first unit");
    let shared = first_unit
        .nested
        .get("shared:lib")
        .expect("shared carried")
        .lock_unit()
        .expect("shared unit");
    let shared_analysis =
        AnalyzedModule::from_carried_provider(&shared, inputs[0].analysis.display_tokens.clone());
    let shared_output = render(&shared_analysis);
    drop(shared);
    drop(first_unit);
    let wire = encode_multi_provider_package_snapshot(&snapshot).expect("encode");
    let decoded = decode_multi_provider_package_snapshot(&wire).expect("decode");
    drop(dir); // All subsequent graph reconstruction must work without fixture sources.
    let virtual_dir = test_temp_dir("multi-conflicting-virtual-manifest");
    fs::write(
        virtual_dir.path().join("faber.toml"),
        "[package]\nname = \"other\"\nversion = \"9.9.9\"\nedition = \"balbus\"\n",
    )
    .expect("conflicting manifest");
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let restore = |s: &MultiProviderPackageSnapshot| {
            reconstruct_multi_provider_package(
                s,
                Path::new("/virtual/app"),
                encoding,
                &snapshot.providers,
                None,
                None,
            )
        };
        assert!(
            reconstruct_multi_provider_package(
                &decoded,
                Path::new("/virtual/app"),
                encoding,
                &snapshot.providers,
                Some("stale"),
                None
            )
            .is_err()
        );
        let mut stale_manifest = decoded.clone();
        stale_manifest
            .manifest
            .as_mut()
            .expect("manifest")
            .bytes
            .push(b' ');
        assert!(restore(&stale_manifest).is_err());
        let mut stale_resolution = decoded.clone();
        stale_resolution.resolved_targets.clear();
        assert!(restore(&stale_resolution).is_err());
        let conflicting_root = reconstruct_multi_provider_package(
            &decoded,
            virtual_dir.path(),
            encoding,
            &snapshot.providers,
            None,
            None,
        )
        .expect("reconstruct despite unrelated virtual manifest");
        for id in conflicting_root.nodes.keys() {
            assert_eq!(id.package.name, snapshot.package_identity.name);
            assert_eq!(id.package.version, snapshot.package_identity.version);
        }
        let graph = restore(&decoded).expect("reconstruct");
        assert_eq!(graph.nodes.len(), 6);
        let identities: BTreeSet<_> = graph
            .nodes
            .values()
            .filter_map(|node| {
                node.analysis
                    .module_identity
                    .as_ref()
                    .and_then(|id| id.package.clone())
            })
            .collect();
        assert!(identities.contains("first"));
        assert!(identities.contains("second"));
        let links = graph.carried_links.as_ref().expect("links");
        assert_eq!(
            links[Path::new("/virtual/app/src/main.fab")]["first"],
            links[Path::new("/virtual/app/src/middle.fab")]["first"]
        );
        assert_ne!(
            links[Path::new("/virtual/app/src/main.fab")]["first"],
            links[Path::new("/virtual/app/src/main.fab")]["second"]
        );
        let first = &links[Path::new("/virtual/app/src/main.fab")]["first"];
        let second = &links[Path::new("/virtual/app/src/main.fab")]["second"];
        assert_eq!(links[first]["shared"], links[second]["shared"]);
        for (relative, expected) in &local_outputs {
            let path = Path::new("/virtual/app").join(relative);
            let node = graph
                .nodes
                .values()
                .find(|node| node.path == path)
                .expect("restored local");
            assert_eq!(&render(&node.analysis), expected);
        }
        for (key, path) in [("first:lib", first), ("second:lib", second)] {
            let node = graph
                .nodes
                .values()
                .find(|node| &node.path == path)
                .expect("restored provider");
            assert_eq!(render(&node.analysis), provider_outputs[key]);
        }
        let shared_path = &links[first]["shared"];
        let shared_node = graph
            .nodes
            .values()
            .find(|node| &node.path == shared_path)
            .expect("restored shared provider");
        assert_eq!(render(&shared_node.analysis), shared_output);

        let mut stale = decoded.clone();
        stale
            .providers
            .get_mut("first:lib")
            .expect("provider")
            .source_hash = "stale".into();
        assert!(restore(&stale).is_err());
        assert!(
            reconstruct_multi_provider_package(
                &stale,
                Path::new("/virtual/app"),
                encoding,
                &stale.providers,
                None,
                None
            )
            .is_err()
        );
        let mut stale = decoded.clone();
        let digest = stale.providers["first:lib"].reader_digest.clone();
        stale.reader_images.get_mut(&digest).expect("reader")[0] ^= 1;
        assert!(restore(&stale).is_err());
        let mut stale = decoded.clone();
        stale
            .providers
            .get_mut("first:lib")
            .expect("provider")
            .export_names
            .push("wrong".into());
        assert!(restore(&stale).is_err());
        // Even if the caller presents the same bad evidence, the payload and
        // extracted interface must independently reject the changed surface.
        assert!(
            reconstruct_multi_provider_package(
                &stale,
                Path::new("/virtual/app"),
                encoding,
                &stale.providers,
                None,
                None
            )
            .is_err()
        );
        let mut missing = decoded.clone();
        match encoding {
            SnapshotEncoding::CompactSexp => {
                missing.compact_payloads.remove("provider:first:lib");
            }
            SnapshotEncoding::Bfab => {
                missing.bfab_payloads.remove("provider:first:lib");
            }
        }
        assert!(restore(&missing).is_err());
        let mut wrong_link = decoded.clone();
        let entry = wrong_link
            .local_modules
            .iter_mut()
            .find(|m| m.is_entry)
            .expect("entry");
        entry.links.get_mut("first").expect("first link").target =
            VerifiedLinkTarget::ExternalProvider("second:lib".into());
        assert!(restore(&wrong_link).is_err());

        let mut stale = decoded.clone();
        let payloads = match encoding {
            SnapshotEncoding::CompactSexp => &mut stale.compact_payloads,
            SnapshotEncoding::Bfab => &mut stale.bfab_payloads,
        };
        let first = payloads["provider:first:lib"].clone();
        let second = payloads["provider:second:lib"].clone();
        payloads.insert("provider:first:lib".into(), second);
        payloads.insert("provider:second:lib".into(), first);
        assert!(restore(&stale).is_err());
    }
}

#[test]
fn general_snapshot_accepts_no_providers() {
    let dir = test_temp_dir("multi-no-provider");
    let file = dir.path().join("main.fab");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    assert 1 ≡ 1\n}\n";
    fs::write(&file, source).expect("source");
    let cfg = Config::default().with_target(Target::HirFhir);
    let (program, _) = analyze_package_retaining_library_cache(&cfg, &file, &test_analysis_seams())
        .expect("analyze");
    let hashes = program
        .nodes
        .values()
        .map(|node| (node.path.clone(), sha256_hex(source.as_bytes())))
        .collect();
    let captured = capture_multi_provider_package_snapshot(&program, None, &hashes, &[], None)
        .expect("capture");
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let graph = reconstruct_multi_provider_package(
            &captured,
            Path::new("/virtual/single"),
            encoding,
            &BTreeMap::new(),
            None,
            None,
        )
        .expect("reconstruct");
        assert_eq!(graph.nodes.len(), 1);
    }
}

#[test]
fn implicit_console_round_trips_without_sources() {
    use radix_module::semantic::deprecated_io::CONSOLE;
    let dir = test_temp_dir("multi-implicit-console");
    let file = dir.path().join("main.fab");
    let source = "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    print \"console\"\n}\n";
    fs::write(&file, source).expect("source");
    let cfg = Config::default().with_target(Target::HirFhir);
    let (program, mut cache) =
        analyze_package_retaining_library_cache(&cfg, &file, &test_analysis_seams())
            .expect("analyze");
    assert!(program.diagnostics.iter().all(|d| !d.is_error()));
    let binding = program
        .nodes
        .values()
        .flat_map(|node| &node.expanded_library_imports)
        .find(|import| import.binding == CONSOLE)
        .expect("implicit console binding");
    let provider = library_cached_analysis(binding, &program.library_resolver, &mut cache)
        .expect("console analysis")
        .clone();
    let identity = provider.module_identity.clone().expect("console identity");
    let exports = collect_export_surface(&provider.hir, &provider.interner)
        .into_keys()
        .collect();
    let input = QualifiedProviderInput {
        import_path: CONSOLE.to_owned(),
        identity,
        analysis: provider,
        source_hash: sha256_hex(&fs::read(&binding.module.interface_path).expect("console source")),
        locale_pack: LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path(
            "en",
        ))
        .expect("reader"),
        export_names: exports,
    };
    let hashes = program
        .nodes
        .values()
        .map(|node| (node.path.clone(), sha256_hex(source.as_bytes())))
        .collect();
    let snapshot = capture_multi_provider_package_snapshot(&program, None, &hashes, &[input], None)
        .expect("capture implicit console");
    let expected_entry = render(&program.entry_node().expect("entry").analysis);
    let bytes = encode_multi_provider_package_snapshot(&snapshot).expect("encode");
    drop(dir);
    let decoded = decode_multi_provider_package_snapshot(&bytes).expect("decode");
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let graph = reconstruct_multi_provider_package(
            &decoded,
            Path::new("/virtual/implicit"),
            encoding,
            &snapshot.providers,
            None,
            None,
        )
        .expect("reconstruct implicit console");
        let entry = graph.entry_node().expect("entry");
        assert_eq!(render(&entry.analysis), expected_entry);
        let links = graph.carried_links.as_ref().expect("links");
        let console_path = &links[&entry.path][CONSOLE];
        assert!(graph.nodes.values().any(|node| &node.path == console_path));
        assert!(
            !links[console_path].is_empty(),
            "console dependencies were not restored"
        );
    }
}

#[test]
fn multi_provider_reconstruction_preserves_local_closure_and_marks_incomplete() {
    use crate::analyze::SourceClosureEdgeKind;
    use crate::read_observer::Observer;

    let dir = test_temp_dir("multi-provider-closure-parity");
    let root = dir.path();
    let app = root.join("app");
    fs::create_dir_all(app.join("src")).expect("app directory");
    let mut lock = String::new();
    for name in ["shared", "first", "second"] {
        let lib = root.join("libhome").join(name);
        fs::create_dir_all(lib.join("src")).expect("library directory");
        fs::write(
            lib.join("faber.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[library]\nprovider = \"{name}\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n[locale]\nlocale = \"en\"\n"),
        )
        .expect("library manifest");
        let source = if name != "shared" {
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"shared:lib\" let shared\n@ public\nfn value() → signed {\n    return shared.value()\n}\n"
        } else {
            "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n"
        };
        fs::write(lib.join("src/lib.fab"), source).expect("library source");
        if name != "shared" {
            use std::io::Write;
            let mut manifest = fs::OpenOptions::new()
                .append(true)
                .open(lib.join("faber.toml"))
                .expect("manifest");
            manifest
                .write_all(b"[dependencies]\nshared = \"1.0.0\"\n")
                .expect("dependency");
        }
        let path = lib.display();
        lock.push_str(&format!("[[package]]\nname = \"{name}\"\nversion = \"1.0.0\"\nsource = \"path:{path}\"\npackage_root = \"{path}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{path}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"));
    }
    fs::write(
        app.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[dependencies]\nfirst = \"1.0.0\"\nsecond = \"1.0.0\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n",
    )
    .expect("app manifest");
    for name in ["first", "second"] {
        fs::write(root.join("libhome").join(name).join("faber.lock"), &lock).expect("library lock");
    }
    fs::write(app.join("faber.lock"), lock).expect("lock");
    fs::write(
        app.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./middle\" let middle\nimport from \"first:lib\" let first\nimport from \"second:lib\" let second\nmain {\n    assert middle.value() + first.value() + second.value() ≡ 3\n}\n",
    )
    .expect("entry");
    fs::write(
        app.join("src/middle.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf\nimport from \"first:lib\" let first\n@ public\nfn value() → signed {\n    return leaf.value() + first.value() - 1\n}\n",
    )
    .expect("middle");
    fs::write(
        app.join("src/leaf.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n",
    )
    .expect("leaf");

    let cfg = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(root.join("libhome"));
    let (program, mut cache) =
        analyze_package_retaining_library_cache(&cfg, &app, &test_analysis_seams())
            .expect("analyze");
    let source_closure = program.imports.source_closure().clone();
    assert!(source_closure.is_complete());
    assert!(
        source_closure
            .edges()
            .iter()
            .any(|edge| edge.kind == SourceClosureEdgeKind::Library)
    );
    let expected_local_edges: BTreeSet<_> = source_closure
        .edges()
        .iter()
        .filter(|edge| edge.kind == SourceClosureEdgeKind::Local)
        .cloned()
        .collect();
    assert_eq!(expected_local_edges.len(), 2);

    let mut inputs = Vec::new();
    for name in ["first", "second"] {
        let binding = program
            .nodes
            .values()
            .flat_map(|n| &n.expanded_library_imports)
            .find(|i| i.module.package == name)
            .expect("import");
        let analysis = library_cached_analysis(binding, &program.library_resolver, &mut cache)
            .expect("provider analysis")
            .clone();
        let exports = collect_export_surface(&analysis.hir, &analysis.interner)
            .into_keys()
            .collect();
        inputs.push(QualifiedProviderInput {
            import_path: format!("{name}:lib"),
            identity: InterfaceLibraryIdentity {
                provider: "package".to_owned(),
                package: Some(name.to_owned()),
                module_path: vec!["lib".to_owned()],
            },
            analysis,
            source_hash: sha256_hex(
                &fs::read(&binding.module.interface_path).expect("provider source"),
            ),
            locale_pack: LocalePack::from_toml_path(
                radix_module::locale::workspace_locale_pack_path("en"),
            )
            .expect("reader"),
            export_names: exports,
        });
    }
    let hashes = program
        .nodes
        .values()
        .map(|n| {
            (
                n.path.clone(),
                sha256_hex(&fs::read(&n.path).expect("source")),
            )
        })
        .collect();
    let manifest_digest = sha256_hex(&fs::read(app.join("faber.toml")).expect("manifest"));
    let snapshot = capture_multi_provider_package_snapshot(
        &program,
        Some("app".to_owned()),
        &hashes,
        &inputs,
        Some(&manifest_digest),
    )
    .expect("capture");
    let bytes = encode_multi_provider_package_snapshot(&snapshot).expect("encode");
    drop(dir);

    let decoded = decode_multi_provider_package_snapshot(&bytes).expect("decode");
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let observer = Observer::install();
        let restored = reconstruct_multi_provider_package(
            &decoded,
            &app,
            encoding,
            &snapshot.providers,
            Some(&manifest_digest),
            None,
        )
        .expect("reconstruct");
        let reads = observer.collect();
        assert!(reads.is_empty(), "unexpected source reads: {reads:?}");

        let restored_closure = restored.imports.source_closure();
        assert!(!restored_closure.is_complete());
        assert_eq!(restored_closure.roots(), source_closure.roots());
        assert_eq!(
            restored_closure.local_inputs(),
            source_closure.local_inputs()
        );
        assert_eq!(restored_closure.edges(), &expected_local_edges);
        assert!(
            restored_closure
                .inputs()
                .iter()
                .all(|path| !path.to_string_lossy().contains(".carried")),
            "synthesized carried path leaked into inventory: {:?}",
            restored_closure.inputs()
        );
        assert_ne!(restored_closure, &source_closure);

        let entry_id = restored.entry.clone().expect("entry id");
        assert_eq!(restored.imports.local_edges(&entry_id).len(), 3);
    }
}
