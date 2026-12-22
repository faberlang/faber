//! Streaming HIR-only package staging tests (#318).

#[cfg(all(unix, feature = "hir-fhir"))]
use super::*;

#[cfg(all(unix, feature = "hir-fhir"))]
fn read_transport_snapshot(dir: &Path) -> std::collections::BTreeMap<String, Vec<u8>> {
    let mut files = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().to_str().unwrap().to_owned();
        let bytes = std::fs::read(entry.path()).unwrap();
        files.insert(name, bytes);
    }
    files
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn write_flat_n_module_package(root: &Path, total_modules: usize) {
    assert!(total_modules >= 2);
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"streaming-scale\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();

    let mut imports = Vec::new();
    let mut terms = Vec::new();
    for idx in 1..total_modules {
        let mod_name = format!("m{idx:02}");
        // Vary body length slightly across modules so max_doc_bytes is clearly distinct
        // from average and sum_doc_bytes.
        let body_lines = 40 + (idx % 4) * 15;
        let mut src = format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nmodule {mod_name}\n\n@ public\nfn compute(signed x) → signed {{\n    mut signed acc ← x\n"
        );
        for step in 0..body_lines {
            let delta = ((idx + step) % 7) + 1;
            src.push_str(&format!("    acc ← acc + ({delta} - {delta})\n"));
        }
        src.push_str(&format!("    return acc + {idx}\n}}\n"));
        std::fs::write(root.join(format!("src/{mod_name}.fab")), src).unwrap();
        imports.push(format!("import from \"./{mod_name}\" let {mod_name}"));
        terms.push(format!("{mod_name}.compute({idx})"));
    }

    let main_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}\n\nmain {{\n    print {}\n}}\n",
        imports.join("\n"),
        terms.join(" + ")
    );
    std::fs::write(root.join("src/main.fab"), main_src).unwrap();
}

#[cfg(all(unix, feature = "hir-fhir"))]
fn record_document_write_with_sizes(
    root: &Path,
    document: &str,
    tiers: &[(Tier, String)],
    sizes: &mut Vec<(String, usize)>,
) -> Result<(), Failure> {
    let raw_bytes: usize = tiers.iter().map(|(_, text)| text.len()).sum();
    sizes.push((document.to_owned(), raw_bytes));
    let text = crate::commands::emitter_plugin::bundle(tiers).map_err(Failure::from)?;
    std::fs::write(root.join(document), &text)
        .map_err(|error| Failure::new(faber_cli::exit_status::CANT_CREATE, error.to_string()))?;
    phase_counts::record_document_write(text.len());
    Ok(())
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn hir_only_streaming_writes_in_deterministic_order_before_manifest() {
    let params = DiamondFixtureParams {
        fan_out: 3,
        cross_links: 1,
        body_lines: 2,
    };
    let fixture = generate_shared_import_diamond(params);
    let mut written_order = Vec::new();
    let mut manifest_seen_during_doc_write = false;

    let (transport, report) = phase_counts::capture("emit", "wasm", || {
        crate::commands::emitter_package::prepare_with_strategy_and_writer(
            fixture.consumer_dir.to_str().unwrap(),
            Some(&fixture.vendor_home),
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "wasm",
            false,
            crate::commands::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
            crate::commands::emitter_package::PackageHirLayout::Compact,
            true,
            &mut |root, document, tiers| {
                if root.join("package.json").exists() {
                    manifest_seen_during_doc_write = true;
                }
                written_order.push(document.to_owned());
                let text = crate::commands::emitter_plugin::bundle(tiers).map_err(Failure::from)?;
                std::fs::write(root.join(document), &text).map_err(|error| {
                    Failure::new(faber_cli::exit_status::CANT_CREATE, error.to_string())
                })?;
                phase_counts::record_document_write(text.len());
                Ok(())
            },
        )
        .unwrap()
    });

    assert!(
        !manifest_seen_during_doc_write,
        "package.json must not exist until every module document succeeds"
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(transport.path().join("package.json")).unwrap())
            .unwrap();
    let envelope: radix_hir_fhir::emitter_package::EmitterPackage =
        serde_json::from_value(metadata.clone()).unwrap();
    envelope.validate().unwrap();
    let expected_order: Vec<String> = metadata["modules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|module| module["document"].as_str().unwrap().to_owned())
        .collect();
    assert_eq!(written_order, expected_order);
    let sequential: Vec<String> = (0..expected_order.len())
        .map(|index| format!("module-{index}.fab"))
        .collect();
    assert_eq!(written_order, sequential);
    assert_eq!(
        report.transport.document_writes,
        expected_order.len() as u64
    );
    assert_eq!(report.transport.manifest_writes, 1);
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn hir_only_streaming_matches_buffered_diamond_byte_for_byte() {
    let params = DiamondFixtureParams {
        fan_out: 3,
        cross_links: 1,
        body_lines: 4,
    };
    let fixture = generate_shared_import_diamond(params);

    for (carriage, layout) in [
        (
            crate::commands::emitter_package::PackageProviderCarriage::Full,
            crate::commands::emitter_package::PackageHirLayout::Pretty,
        ),
        (
            crate::commands::emitter_package::PackageProviderCarriage::Full,
            crate::commands::emitter_package::PackageHirLayout::Compact,
        ),
        (
            crate::commands::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
            crate::commands::emitter_package::PackageHirLayout::Pretty,
        ),
        (
            crate::commands::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
            crate::commands::emitter_package::PackageHirLayout::Compact,
        ),
    ] {
        let mut buffered_sizes = Vec::new();
        let (buffered_dir, buffered_report) = phase_counts::capture("emit", "wasm", || {
            crate::commands::emitter_package::prepare_with_strategy_and_writer(
                fixture.consumer_dir.to_str().unwrap(),
                Some(&fixture.vendor_home),
                true,
                false,
                false,
                None,
                None,
                None,
                false,
                "wasm",
                false,
                carriage,
                layout,
                false,
                &mut |root, document, tiers| {
                    record_document_write_with_sizes(root, document, tiers, &mut buffered_sizes)
                },
            )
            .unwrap()
        });

        let mut streaming_sizes = Vec::new();
        let (streaming_dir, streaming_report) = phase_counts::capture("emit", "wasm", || {
            crate::commands::emitter_package::prepare_with_strategy_and_writer(
                fixture.consumer_dir.to_str().unwrap(),
                Some(&fixture.vendor_home),
                true,
                false,
                false,
                None,
                None,
                None,
                false,
                "wasm",
                false,
                carriage,
                layout,
                true,
                &mut |root, document, tiers| {
                    record_document_write_with_sizes(root, document, tiers, &mut streaming_sizes)
                },
            )
            .unwrap()
        });

        let buffered_files = read_transport_snapshot(buffered_dir.path());
        let streaming_files = read_transport_snapshot(streaming_dir.path());
        assert_eq!(
            streaming_files, buffered_files,
            "streaming output must be byte-for-byte identical to buffered output for {carriage:?}/{layout:?}"
        );
        assert_eq!(streaming_sizes, buffered_sizes);
        assert_eq!(streaming_report.prepare, buffered_report.prepare);
        assert_eq!(streaming_report.decodes, buffered_report.decodes);
        assert_eq!(
            streaming_report.transport.document_writes,
            buffered_report.transport.document_writes
        );
        assert_eq!(
            streaming_report.transport.manifest_writes,
            buffered_report.transport.manifest_writes
        );
        assert_eq!(
            streaming_report.transport.transport_bytes_written,
            buffered_report.transport.transport_bytes_written
        );

        let sum_bytes: u64 = streaming_sizes.iter().map(|(_, size)| *size as u64).sum();
        let max_bytes: u64 = streaming_sizes
            .iter()
            .map(|(_, size)| *size as u64)
            .max()
            .unwrap_or(0);
        assert_eq!(
            buffered_report.transport.peak_pending_document_bytes,
            sum_bytes
        );
        assert_eq!(
            streaming_report.transport.peak_pending_document_bytes,
            max_bytes
        );
        assert!(
            streaming_report.transport.peak_pending_document_bytes
                < buffered_report.transport.peak_pending_document_bytes
        );
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn hir_only_streaming_peak_pending_bytes_scales_with_max_module_not_sum() {
    let work = tempfile::tempdir().unwrap();
    for module_count in [4usize, 8, 12] {
        let pkg = work.path().join(format!("pkg-{module_count}"));
        write_flat_n_module_package(&pkg, module_count);

        let mut buffered_sizes = Vec::new();
        let (_buffered_dir, buffered_report) = phase_counts::capture("emit", "wasm", || {
            crate::commands::emitter_package::prepare_with_strategy_and_writer(
                pkg.to_str().unwrap(),
                None,
                true,
                false,
                false,
                None,
                None,
                None,
                false,
                "wasm",
                false,
                crate::commands::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
                crate::commands::emitter_package::PackageHirLayout::Compact,
                false,
                &mut |root, document, tiers| {
                    record_document_write_with_sizes(root, document, tiers, &mut buffered_sizes)
                },
            )
            .unwrap()
        });

        let mut streaming_sizes = Vec::new();
        let (_streaming_dir, streaming_report) = phase_counts::capture("emit", "wasm", || {
            crate::commands::emitter_package::prepare_with_strategy_and_writer(
                pkg.to_str().unwrap(),
                None,
                true,
                false,
                false,
                None,
                None,
                None,
                false,
                "wasm",
                false,
                crate::commands::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
                crate::commands::emitter_package::PackageHirLayout::Compact,
                true,
                &mut |root, document, tiers| {
                    record_document_write_with_sizes(root, document, tiers, &mut streaming_sizes)
                },
            )
            .unwrap()
        });

        assert_eq!(buffered_sizes.len(), module_count);
        assert_eq!(streaming_sizes, buffered_sizes);
        let sum_bytes: u64 = streaming_sizes.iter().map(|(_, size)| *size as u64).sum();
        let max_bytes: u64 = streaming_sizes
            .iter()
            .map(|(_, size)| *size as u64)
            .max()
            .unwrap_or(0);
        eprintln!(
            "streaming-scale modules={module_count} buffered_peak_bytes={} streaming_peak_bytes={} max_single_doc_bytes={} sum_doc_bytes={} total_transport_bytes={}",
            buffered_report.transport.peak_pending_document_bytes,
            streaming_report.transport.peak_pending_document_bytes,
            max_bytes,
            sum_bytes,
            streaming_report.transport.transport_bytes_written
        );
        assert_eq!(
            buffered_report.transport.peak_pending_document_bytes, sum_bytes,
            "buffered baseline must retain all completed module docs simultaneously"
        );
        assert_eq!(
            streaming_report.transport.peak_pending_document_bytes, max_bytes,
            "streaming path must retain at most the single largest module doc"
        );
        assert_eq!(
            streaming_report.transport.transport_bytes_written,
            buffered_report.transport.transport_bytes_written
        );
        assert_eq!(
            streaming_report.transport.document_writes,
            module_count as u64
        );
        assert_eq!(
            buffered_report.transport.document_writes,
            module_count as u64
        );
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn simulated_mid_write_failure_drops_staging_dir_without_manifest() {
    let work = tempfile::tempdir().unwrap();
    let pkg = work.path().join("pkg-4");
    write_flat_n_module_package(&pkg, 4);

    let mut captured_staging: Option<PathBuf> = None;
    let mut written = Vec::new();
    let (result, report) = phase_counts::capture("emit", "wasm", || {
        crate::commands::emitter_package::prepare_with_strategy_and_writer(
            pkg.to_str().unwrap(),
            None,
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "wasm",
            false,
            crate::commands::emitter_package::PackageProviderCarriage::OmitLocalDocuments,
            crate::commands::emitter_package::PackageHirLayout::Compact,
            true,
            &mut |root, document, tiers| {
                captured_staging = Some(root.to_path_buf());
                assert!(
                    !root.join("package.json").exists(),
                    "package.json must never be written before all module documents finish"
                );
                if document == "module-2.fab" {
                    return Err(Failure::new(
                        faber_cli::exit_status::CANT_CREATE,
                        "simulated mid-write failure",
                    ));
                }
                let text = crate::commands::emitter_plugin::bundle(tiers).map_err(Failure::from)?;
                std::fs::write(root.join(document), &text).map_err(|error| {
                    Failure::new(faber_cli::exit_status::CANT_CREATE, error.to_string())
                })?;
                written.push(document.to_owned());
                phase_counts::record_document_write(text.len());
                Ok(())
            },
        )
    });

    let failure = result.unwrap_err();
    assert_eq!(failure.status, faber_cli::exit_status::CANT_CREATE);
    assert!(failure.contains("simulated mid-write failure"));
    assert_eq!(written, vec!["module-0.fab", "module-1.fab"]);
    assert_eq!(report.transport.document_writes, 2);
    assert_eq!(report.transport.manifest_writes, 0);
    let staging_dir = captured_staging.expect("staging dir should be created before writes");
    assert!(
        !staging_dir.exists(),
        "staging directory must be removed on mid-write failure"
    );
    assert!(
        !staging_dir.join("package.json").exists(),
        "no partial manifest may remain on mid-write failure"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn late_module_rational_failure_leaves_no_manifest_and_never_invokes_plugin() {
    let work = tempfile::tempdir().unwrap();
    let pkg = work.path().join("rat-late");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"rat-late\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/a_clean.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn ok() → signed { return 1 }\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/z_rational.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn tenth() → rational { return 0.1 }\n",
    )
    .unwrap();
    std::fs::write(
        pkg.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./a_clean\" a\nimport from \"./z_rational\" z\nmain { print a.ok() }\n",
    )
    .unwrap();

    let dir = tempfile::tempdir().unwrap();
    let caps = caps_json(
        "wasm",
        &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
        r#", "supports_package":true, "package_omit_local_providers":true"#,
    );
    std::fs::write(dir.path().join("caps.json"), caps).unwrap();
    let invoked = dir.path().join("invoked");
    let output = dir.path().join("artifact");
    std::fs::write(&output, "previous").unwrap();
    write_executable(
        dir.path(),
        "faber-emit-wasm",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then cat \"$MOCK_CAPS\"; else touch '{}'; fi\n",
            invoked.display()
        ),
    );

    let (failure, report) = phase_counts::capture("emit", "wasm", || {
        with_mock_env(dir.path(), &dir.path().join("unused"), None, |_| {
            emit_with_mode(
                "wasm",
                pkg.to_str().unwrap(),
                None,
                Some(&output),
                None,
                true,
                None,
                Tier::preparation_available,
                &canned_prepare,
            )
            .unwrap_err()
        })
    });
    assert!(failure.contains("rational"), "{failure}");
    assert!(!invoked.exists(), "plugin must never run on failure");
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "previous");
    assert_eq!(report.transport.manifest_writes, 0);
}

#[cfg(all(unix, feature = "hir-fhir", feature = "run", feature = "kir"))]
#[test]
fn mixed_tier_hir_kir_and_hir_mir_remain_buffered_and_valid() {
    // 1. HIR + KIR must keep buffered staging behavior and valid device.fab.
    let kir_pkg = faber_cli::package::absolutize_path(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/kernel-imported-generic"),
    );
    let config = faber_cli::package::product_locale_base();
    let kir = faber_cli::package::kir_document::emit_documents(&config, &kir_pkg, "metal").unwrap();
    let (kir_dir, kir_report) = phase_counts::capture("emit", "hybrid", || {
        crate::commands::emitter_package::prepare_with_options(
            kir_pkg.to_str().unwrap(),
            None,
            true,
            true,
            false,
            Some(kir),
            None,
            None,
            false,
            "hybrid",
            false,
            crate::commands::emitter_package::PackageProviderCarriage::Full,
            crate::commands::emitter_package::PackageHirLayout::Pretty,
        )
        .unwrap()
    });
    let kir_meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(kir_dir.path().join("package.json")).unwrap())
            .unwrap();
    let kir_modules = kir_meta["modules"].as_array().unwrap();
    assert_eq!(kir_modules.len(), 2);
    assert_eq!(kir_meta["device"], "device.fab");
    assert!(kir_dir.path().join("device.fab").exists());
    let largest_kir_doc = kir_modules
        .iter()
        .map(|module| {
            std::fs::read_to_string(kir_dir.path().join(module["document"].as_str().unwrap()))
                .unwrap()
                .len() as u64
        })
        .max()
        .unwrap_or(0);
    assert!(
        kir_report.transport.peak_pending_document_bytes > largest_kir_doc,
        "HIR+KIR package must stay on buffered staging path (peak={}, max_single={largest_kir_doc})",
        kir_report.transport.peak_pending_document_bytes
    );

    // 2. HIR + MIR must keep buffered staging behavior and preserve both tiers and mir_links.
    let mir_pkg =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/module-literal-text");
    let (mir_dir, mir_report) = phase_counts::capture("emit", "mixed", || {
        crate::commands::emitter_package::prepare_with_options(
            mir_pkg.to_str().unwrap(),
            None,
            true,
            false,
            true,
            None,
            None,
            None,
            false,
            "mixed",
            false,
            crate::commands::emitter_package::PackageProviderCarriage::Full,
            crate::commands::emitter_package::PackageHirLayout::Pretty,
        )
        .unwrap()
    });
    let mir_meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(mir_dir.path().join("package.json")).unwrap())
            .unwrap();
    let mir_modules = mir_meta["modules"].as_array().unwrap();
    assert_eq!(mir_modules.len(), 2);
    let mut max_mir_doc = 0u64;
    for module in mir_modules {
        let text =
            std::fs::read_to_string(mir_dir.path().join(module["document"].as_str().unwrap()))
                .unwrap();
        max_mir_doc = max_mir_doc.max(text.len() as u64);
        let split = radix::module::driver::split_frontmatter(&text).unwrap();
        assert!(split.hir_section().is_some());
        assert!(split.mir_section().is_some());
        assert!(split.kir_section().is_none());
    }
    let main = mir_modules
        .iter()
        .find(|module| module["source"] == "main.fab")
        .unwrap();
    let sibling = mir_modules
        .iter()
        .find(|module| module["source"] == "words.fab")
        .unwrap();
    let links = main["mir_links"].as_object().unwrap();
    assert!(!links.is_empty());
    let mut decoded_mir = std::collections::BTreeMap::new();
    for entry in mir_modules
        .iter()
        .chain(mir_meta["mir_providers"].as_array().into_iter().flatten())
    {
        let doc_name = entry["document"].as_str().unwrap().to_owned();
        let doc_text = std::fs::read_to_string(mir_dir.path().join(&doc_name)).unwrap();
        let doc_split = radix::module::driver::split_frontmatter(&doc_text).unwrap();
        decoded_mir.insert(
            doc_name,
            radix_mir::sexp::serde_codec::decode_self_contained(
                doc_split.mir_section().unwrap().content,
            )
            .unwrap(),
        );
    }
    let mut sibling_links = 0usize;
    for link in links.values() {
        let target_doc = link["document"].as_str().unwrap();
        if target_doc == sibling["document"].as_str().unwrap() {
            sibling_links += 1;
        }
        let id = radix_mir::MirFunctionId(link["function"].as_u64().unwrap().try_into().unwrap());
        let body = decoded_mir[target_doc].function_by_id(id).unwrap();
        assert_eq!(
            u64::from(body.source.unwrap().0),
            link["definition"].as_u64().unwrap()
        );
    }
    assert_eq!(sibling_links, 2);
    assert!(
        mir_report.transport.peak_pending_document_bytes > max_mir_doc,
        "HIR+MIR package must stay on buffered staging path (peak={}, max_single={max_mir_doc})",
        mir_report.transport.peak_pending_document_bytes
    );
}
