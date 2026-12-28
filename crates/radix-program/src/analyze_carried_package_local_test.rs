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
    capture_local_package_snapshot(&program, chain.then(|| "local".to_owned()), &hashes)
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
