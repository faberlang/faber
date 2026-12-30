use super::*;
use crate::analyze::analyze_package_retaining_library_cache;
use crate::test_support::{test_analysis_seams, test_temp_dir};
use radix_module::codegen::Target;
use radix_module::driver::Config;
use std::fs;

fn snapshot(chain: bool) -> LocalPackageSnapshot {
    let dir = test_temp_dir("local-snapshot");
    let root = dir.path();
    let main = root.join("main.fab");
    if chain {
        fs::write(root.join("faber.toml"), "[package]\nname = \"local\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n").expect("manifest");
        fs::write(&main, "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./middle\" let middle\nmain {\n    assert middle.value() ≡ 1\n}\n").expect("main");
        fs::write(root.join("middle.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf\n@ public\nfn value() → signed {\n    return leaf.value()\n}\n").expect("middle");
        fs::write(root.join("leaf.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n").expect("leaf");
    } else {
        fs::write(
            &main,
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    assert 1 ≡ 1\n}\n",
        )
        .expect("main");
    }
    let input = if chain { root } else { &main };
    let cfg = Config::default().with_target(Target::HirFhir);
    let (program, _) = analyze_package_retaining_library_cache(&cfg, input, &test_analysis_seams())
        .expect("analyze");
    let hashes = program
        .nodes
        .values()
        .map(|n| {
            (
                n.path.clone(),
                handroll::sha256_hex(&fs::read(&n.path).expect("source")),
            )
        })
        .collect();
    let manifest_digest =
        chain.then(|| sha256_hex(&fs::read(root.join("faber.toml")).expect("manifest")));
    if chain {
        assert!(
            capture_local_package_snapshot_with_manifest_identity(
                &program,
                Some("local".to_owned()),
                &hashes,
                Some("stale")
            )
            .is_err()
        );
    }
    capture_local_package_snapshot_with_manifest_identity(
        &program,
        chain.then(|| "local".to_owned()),
        &hashes,
        manifest_digest.as_deref(),
    )
    .expect("capture")
}

#[test]
fn local_graphs_round_trip_from_bytes_and_reject_damage() {
    for chain in [false, true] {
        let captured = snapshot(chain); // source directory is gone
        let bytes = encode_local_package_snapshot(&captured).expect("encode");
        let mut damaged_bytes = bytes.clone();
        let last = damaged_bytes.len() - 1;
        damaged_bytes[last] ^= 1;
        assert!(decode_local_package_snapshot(&damaged_bytes).is_err());
        for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
            let decoded = decode_local_package_snapshot(&bytes).expect("decode");
            let restored =
                reconstruct_local_package(&decoded, Path::new("/virtual/local"), encoding, None)
                    .expect("reconstruct");
            assert_eq!(restored.nodes.len(), if chain { 3 } else { 1 });
            assert_eq!(
                restored.entry_node().expect("entry").path,
                Path::new("/virtual/local/main.fab")
            );
            assert!(restored.entry_node().expect("entry").locale_pack.is_some());
            assert_eq!(
                restored
                    .entry_node()
                    .expect("entry")
                    .locale_pack
                    .as_ref()
                    .expect("reader")
                    .metadata
                    .id,
                "en"
            );
            assert_eq!(
                restored
                    .carried_links
                    .as_ref()
                    .expect("links")
                    .values()
                    .map(BTreeMap::len)
                    .sum::<usize>(),
                if chain { 2 } else { 0 }
            );
            if chain {
                let links = restored.carried_links.as_ref().expect("links");
                assert_eq!(
                    links[Path::new("/virtual/local/main.fab")]["middle"],
                    Path::new("/virtual/local/middle.fab")
                );
                assert_eq!(
                    links[Path::new("/virtual/local/middle.fab")]["leaf"],
                    Path::new("/virtual/local/leaf.fab")
                );
            }
            let mut malformed = decoded.clone();
            malformed.entry_path = "wrong.fab".to_owned();
            assert!(
                reconstruct_local_package(&malformed, Path::new("/virtual/local"), encoding, None)
                    .is_err()
            );
            let mut corrupt = decoded.clone();
            let payloads = match encoding {
                SnapshotEncoding::CompactSexp => &mut corrupt.compact_payloads,
                SnapshotEncoding::Bfab => &mut corrupt.bfab_payloads,
            };
            payloads.get_mut("local:0").expect("payload")[0] ^= 1;
            assert!(
                reconstruct_local_package(&corrupt, Path::new("/virtual/local"), encoding, None)
                    .is_err()
            );
            let mut stale = decoded.clone();
            let digest = stale.local_modules[0].reader_digest.clone();
            stale.reader_images.get_mut(&digest).expect("reader")[0] ^= 1;
            assert!(
                reconstruct_local_package(&stale, Path::new("/virtual/local"), encoding, None)
                    .is_err()
            );
            if chain {
                let mut missing = decoded.clone();
                missing
                    .local_modules
                    .iter_mut()
                    .find(|m| !m.links.is_empty())
                    .expect("linked module")
                    .links
                    .clear();
                assert!(
                    reconstruct_local_package(
                        &missing,
                        Path::new("/virtual/local"),
                        encoding,
                        None
                    )
                    .is_err()
                );
            }
        }
    }
}

#[test]
fn rejects_stale_manifest_identity() {
    let captured = snapshot(true);
    let digest = captured.manifest.as_ref().expect("manifest").digest.clone();
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        assert!(
            reconstruct_local_package_with_manifest_identity(
                &captured,
                Path::new("/virtual/local"),
                encoding,
                Some(&digest),
                None
            )
            .is_ok()
        );
        assert!(
            reconstruct_local_package_with_manifest_identity(
                &captured,
                Path::new("/virtual/local"),
                encoding,
                Some("stale"),
                None
            )
            .is_err()
        );
        let mut tampered = captured.clone();
        tampered
            .manifest
            .as_mut()
            .expect("manifest")
            .bytes
            .push(b' ');
        assert!(
            reconstruct_local_package(&tampered, Path::new("/virtual/local"), encoding, None)
                .is_err()
        );
    }
    assert!(snapshot(false).manifest.is_none());
}

#[test]
fn rejects_alternate_existing_resolution_candidate() {
    let dir = test_temp_dir("local-precedence");
    let root = dir.path();
    fs::write(root.join("faber.toml"), "[package]\nname = \"local\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n").expect("manifest");
    fs::create_dir_all(root.join("helper")).expect("helper directory");
    fs::write(root.join("main.fab"), "+++ faber\nimport from \"./helper\" let helper\nimport from \"./helper/main.fab\" let alternate\nmain {\n    assert helper.value() ≡ 1\n    assert alternate.value() ≡ 1\n}\n").expect("entry");
    let module = "+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n";
    fs::write(root.join("helper.fab"), module).expect("first candidate");
    fs::write(
        root.join("helper/main.fab"),
        "+++ toml\ngroup = \"alternate\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n",
    )
    .expect("alternate candidate");
    let cfg = Config::default().with_target(Target::HirFhir);
    let (program, _) = analyze_package_retaining_library_cache(&cfg, root, &test_analysis_seams())
        .expect("analyze");
    let entry_id = program.entry.as_ref().expect("entry id");
    let edges: BTreeMap<_, _> = program
        .imports
        .local_edges(entry_id)
        .iter()
        .cloned()
        .collect();
    assert_eq!(
        program.nodes[&edges["helper"]].path,
        root.join("helper.fab")
    );
    assert_eq!(
        program.nodes[&edges["alternate"]].path,
        root.join("helper/main.fab")
    );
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
    let captured = capture_local_package_snapshot(&program, Some("local".to_owned()), &hashes)
        .expect("capture");
    assert!(
        captured
            .local_modules
            .iter()
            .any(|m| m.rel_path == "helper/main.fab")
    );
    drop(dir);
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let bytes = encode_local_package_snapshot(&captured).expect("encode");
        let mut decoded = decode_local_package_snapshot(&bytes).expect("decode");
        assert!(
            reconstruct_local_package(&decoded, Path::new("/virtual/local"), encoding, None)
                .is_ok()
        );
        let entry = decoded
            .local_modules
            .iter_mut()
            .find(|m| m.is_entry)
            .expect("entry");
        entry.links.get_mut("helper").expect("link").target =
            VerifiedLinkTarget::Local("helper/main.fab".to_owned());
        assert!(
            reconstruct_local_package(&decoded, Path::new("/virtual/local"), encoding, None)
                .is_err()
        );
    }
}

#[test]
fn self_provider_local_link_replays_without_sources() {
    let dir = test_temp_dir("local-self-provider");
    let root = dir.path().join("local");
    fs::create_dir_all(root.join("src")).expect("source root");
    fs::write(root.join("faber.toml"), "[package]\nname = \"local\"\n[library]\nprovider = \"local\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"lib\"\ntarget = \"clif\"\ntargets = [\"clif\"]\n").expect("manifest");
    fs::write(root.join("src/main.fab"), "+++ faber\nimport from \"local:helper\" let helper\n@ public\nfn value() → signed {\n    return helper.value()\n}\n").expect("entry");
    fs::write(
        root.join("src/helper.fab"),
        "+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n",
    )
    .expect("helper");
    let cfg = Config::default()
        .with_target(Target::HirFhir)
        .with_library_home(dir.path().to_path_buf());
    let (program, _) = analyze_package_retaining_library_cache(
        &cfg,
        &root.join("src/main.fab"),
        &test_analysis_seams(),
    )
    .expect("analyze");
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
    let captured = capture_local_package_snapshot(&program, Some("local".to_owned()), &hashes)
        .expect("capture");
    let bytes = encode_local_package_snapshot(&captured).expect("encode");
    drop(dir);
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let decoded = decode_local_package_snapshot(&bytes).expect("decode");
        let restored =
            reconstruct_local_package(&decoded, Path::new("/virtual/local"), encoding, None)
                .expect("reconstruct");
        assert_eq!(
            restored.carried_links.as_ref().expect("links")
                [Path::new("/virtual/local/src/main.fab")]["helper"],
            Path::new("/virtual/local/src/helper.fab")
        );
    }
}

#[test]
fn reconstruction_keeps_package_identity_with_conflicting_virtual_manifest() {
    let captured = snapshot(true);
    let virtual_dir = test_temp_dir("local-conflicting-virtual-manifest");
    fs::write(
        virtual_dir.path().join("faber.toml"),
        "[package]\nname = \"other\"\nversion = \"9.9.9\"\nedition = \"balbus\"\n",
    )
    .expect("conflicting manifest");
    for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
        let graph = reconstruct_local_package(&captured, virtual_dir.path(), encoding, None)
            .expect("reconstruct");
        for id in graph.nodes.keys() {
            assert_eq!(id.package.name, captured.package_identity.name);
            assert_eq!(id.package.version, captured.package_identity.version);
        }
    }
}

#[test]
fn local_reconstruction_preserves_complete_source_closure_without_reads() {
    use crate::read_observer::Observer;

    for chain in [false, true] {
        let dir = test_temp_dir("local-closure-parity");
        let root = dir.path().to_path_buf();
        let main = root.join("main.fab");
        if chain {
            fs::write(
                root.join("faber.toml"),
                "[package]\nname = \"local\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n[locale]\nlocale = \"en\"\n",
            )
            .expect("manifest");
            fs::write(
                &main,
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./middle\" let middle\nmain {\n    assert middle.value() ≡ 1\n}\n",
            )
            .expect("main");
            fs::write(
                root.join("middle.fab"),
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./leaf\" let leaf\n@ public\nfn value() → signed {\n    return leaf.value()\n}\n",
            )
            .expect("middle");
            fs::write(
                root.join("leaf.fab"),
                "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn value() → signed {\n    return 1\n}\n",
            )
            .expect("leaf");
        } else {
            fs::write(
                &main,
                "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {\n    assert 1 ≡ 1\n}\n",
            )
            .expect("main");
        }
        let input = if chain {
            root.as_path()
        } else {
            main.as_path()
        };
        let cfg = Config::default().with_target(Target::HirFhir);
        let (source_program, _) =
            analyze_package_retaining_library_cache(&cfg, input, &test_analysis_seams())
                .expect("analyze");
        let source_closure = source_program.imports.source_closure().clone();
        assert!(source_closure.is_complete());
        let hashes = source_program
            .nodes
            .values()
            .map(|n| {
                (
                    n.path.clone(),
                    sha256_hex(&fs::read(&n.path).expect("source")),
                )
            })
            .collect();
        let captured = capture_local_package_snapshot(
            &source_program,
            chain.then(|| "local".to_owned()),
            &hashes,
        )
        .expect("capture");
        let bytes = encode_local_package_snapshot(&captured).expect("encode");
        drop(dir);

        for encoding in [SnapshotEncoding::CompactSexp, SnapshotEncoding::Bfab] {
            let decoded = decode_local_package_snapshot(&bytes).expect("decode");
            let observer = Observer::install();
            let restored =
                reconstruct_local_package(&decoded, &root, encoding, None).expect("reconstruct");
            let reads = observer.collect();
            assert!(reads.is_empty(), "unexpected source reads: {reads:?}");

            let restored_closure = restored.imports.source_closure();
            assert!(restored_closure.is_complete());
            assert_eq!(restored_closure, &source_closure);
        }
    }
}
