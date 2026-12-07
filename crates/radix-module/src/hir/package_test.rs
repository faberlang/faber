//! Tests for `crate::hir::package`: package build/load round-trips,
//! determinism, and fail-closed loading.

use super::*;
use crate::codegen::{Target, generate_from_analyzed};
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::locale::{KeywordSurface, latin_locale_pack};
use crate::mir::MirLoweringOptions;
use radix_hir_fhir::encode_package_msgpack;

fn analyze(name: &str, source: &str) -> AnalyzedModule {
    analyze_with(name, source, Config::default().with_latin_locale())
}

fn analyze_with(name: &str, source: &str, config: Config) -> AnalyzedModule {
    let session = Session::new(config);
    analyze_source(&session, name, source, AnalyzeRequest::default()).expect("analyze test source")
}

fn input<'a>(relative_path: &'a str, is_entry: bool, analysis: &'a AnalyzedModule) -> PackageUnitInput<'a> {
    PackageUnitInput {
        relative_path: relative_path.to_owned(),
        module_segments: vec![relative_path.to_owned()],
        is_entry,
        export_names: vec!["greet".to_owned()],
        local_links: vec![],
        library_imports: vec![],
        content_hash: format!("sha256:{relative_path}"),
        analysis,
    }
}

fn sample_source(name: &str) -> String {
    format!("incipit {{\n    nota \"{name}\"\n}}\n")
}

fn sample_dependencies() -> Vec<PackageDependencyWire> {
    vec![PackageDependencyWire {
        name: "norma".to_owned(),
        version: "1.0.0".to_owned(),
        lock_identity: "path:/tmp/norma".to_owned(),
        checksum: None,
    }]
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_round_trip_two_modules() {
    let main = analyze("main.fab", &sample_source("salve"));
    let aux = analyze("aux.fab", &sample_source("vale"));
    let pkg = build_package(
        PackageIdentityWire { name: "exemplum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "main.fab",
        None,
        vec![input("aux.fab", false, &aux), input("main.fab", true, &main)],
        sample_dependencies(),
    )
    .expect("build package");
    let bytes = encode_package_msgpack(&pkg).expect("encode package");

    let loaded = load_package(&bytes).expect("load package");
    assert_eq!(loaded.identity.name, "exemplum");
    assert_eq!(loaded.entry_path, "main.fab");
    assert_eq!(loaded.modules.len(), 2);
    assert_eq!(loaded.dependencies.len(), 1);

    let entry = loaded
        .modules
        .iter()
        .find(|module| module.is_entry)
        .expect("entry module");
    assert_eq!(entry.relative_path, "main.fab");

    // Loaded units must codegen identically to the originals (per-unit
    // source → fhir → target == source → target).
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    for (loaded_module, original) in loaded.modules.iter().zip([&aux, &main]) {
        let loaded_output =
            generate_from_analyzed(Target::HirRust, &loaded_module.unit, &surface).expect("loaded codegen");
        let original_output = generate_from_analyzed(Target::HirRust, original, &surface).expect("original codegen");
        assert_eq!(output_code(&loaded_output), output_code(&original_output));
    }
}

/// Extract the code string from a codegen [`crate::Output`] (Rust lane).
fn output_code(output: &crate::Output) -> &str {
    match output {
        crate::Output::Rust(o) => &o.code,
        _ => panic!("unexpected non-Rust output variant in package test"),
    }
}

#[test]
fn loaded_package_preserves_links_and_faber_output() {
    let main = analyze(
        "main.fab",
        r#"
discretio Event { Click { numerus x }, Quit }
@ publica
functio computa(numerus x) → numerus {
    si x ≻ 10 { redde x * 2 }
    redde x + 1
}
incipit {
    sit Event event ← finge Click { x = 7 }
    discerne event {
        casu Click sit x { nota computa(x) }
        casu Quit { nota "quit" }
    }
}
"#,
    );
    let aux = analyze(
        "aux.fab",
        r"
@ publica
functio auxilia(numerus x) → numerus {
    sit numerus duplum ← x * 2
    redde duplum + 1
}
",
    );
    let mut main_input = input("main.fab", true, &main);
    main_input.export_names = vec!["computa".to_owned()];
    main_input.local_links = vec![LocalLinkWire { binding: "aux".to_owned(), target: "aux.fab".to_owned() }];
    main_input.library_imports = vec![LibraryImportWire {
        binding: "mathesis".to_owned(),
        package: "norma".to_owned(),
        module: vec!["mathesis".to_owned()],
    }];
    let mut aux_input = input("aux.fab", false, &aux);
    aux_input.export_names = vec!["auxilia".to_owned()];
    let pkg = build_package(
        PackageIdentityWire { name: "exemplum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "main.fab",
        None,
        vec![aux_input, main_input],
        sample_dependencies(),
    )
    .expect("build package");
    let loaded = load_package(&encode_package_msgpack(&pkg).expect("encode")).expect("load");
    assert_eq!(loaded.identity, pkg.identity);
    assert_eq!(loaded.entry_path, pkg.entry_path);
    assert_eq!(loaded.entry_frontmatter, pkg.entry_frontmatter);
    assert_eq!(loaded.dependencies, pkg.dependencies);
    assert_eq!(loaded.modules.len(), 2);
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    for (module, original) in loaded.modules.iter().zip([&aux, &main]) {
        let record = pkg
            .modules
            .iter()
            .find(|record| record.path == module.relative_path)
            .expect("record");
        assert_eq!(module.module_segments, record.module_segments);
        assert_eq!(module.is_entry, record.is_entry);
        assert_eq!(module.export_names, record.export_names);
        assert_eq!(module.local_links, record.local_links);
        assert_eq!(module.library_imports, record.library_imports);
        let original_output = generate_from_analyzed(Target::HirFaber, original, &surface).expect("original emit");
        let loaded_output = generate_from_analyzed(Target::HirFaber, &module.unit, &surface).expect("loaded emit");
        let (crate::Output::Faber(original_output), crate::Output::Faber(loaded_output)) =
            (original_output, loaded_output)
        else {
            panic!("expected Faber output");
        };
        assert!(!loaded_output.code.is_empty());
        assert_eq!(loaded_output.code, original_output.code);
    }
}

#[test]
fn package_build_is_deterministic_across_input_order() {
    let main = analyze("main.fab", &sample_source("salve"));
    let aux = analyze("aux.fab", &sample_source("vale"));

    let build = |modules: Vec<PackageUnitInput<'_>>| {
        build_package(
            PackageIdentityWire {
                name: "exemplum".to_owned(),
                version: "1.0.0".to_owned(),
                edition: "balbus".to_owned(),
            },
            "main.fab",
            None,
            modules,
            sample_dependencies(),
        )
        .expect("build package")
    };

    let forward = encode_package_msgpack(&build(vec![input("aux.fab", false, &aux), input("main.fab", true, &main)]))
        .expect("encode forward");

    let reversed = encode_package_msgpack(&build(vec![input("main.fab", true, &main), input("aux.fab", false, &aux)]))
        .expect("encode reversed");

    assert_eq!(forward, reversed, "input order must not affect package bytes");
}

#[test]
fn package_load_from_disk_round_trip() {
    let unit = analyze("main.fab", &sample_source("salve"));
    let pkg = build_package(
        PackageIdentityWire { name: "exemplum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "main.fab",
        None,
        vec![input("main.fab", true, &unit)],
        vec![],
    )
    .expect("build package");
    let bytes = encode_package_msgpack(&pkg).expect("encode package");

    // Write and read back from disk: the loader must not need the source or
    // any in-memory analysis state (source-independent re-entry).
    let path = std::env::temp_dir().join(format!("radix-fhir-package-test-{}.fhirpkg", std::process::id()));
    std::fs::write(&path, &bytes).expect("write package artifact");
    let from_disk = std::fs::read(&path).expect("read package artifact");
    let _ = std::fs::remove_file(&path);

    let loaded = load_package(&from_disk).expect("load package from disk");
    assert_eq!(loaded.modules.len(), 1);
    assert!(loaded.modules[0].is_entry);
}

#[test]
fn package_load_rejects_tampered_unit_payload() {
    let unit = analyze("main.fab", &sample_source("salve"));
    let pkg = build_package(
        PackageIdentityWire { name: "exemplum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "main.fab",
        None,
        vec![input("main.fab", true, &unit)],
        vec![],
    )
    .expect("build package");
    let mut bytes = encode_package_msgpack(&pkg).expect("encode package");
    // Flip a byte in the unit payload region (past the version prefix + a
    // couple of fields). Any decode outcome must be a structured error —
    // never a panic, never a silently truncated package.
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xff;
    assert!(load_package(&bytes).is_err(), "tampered unit payload must fail closed");
}

#[test]
fn load_package_rejects_legacy_postcard_fail_closed() {
    // FPF-5: the v1 postcard envelope is retired. The product loader reads
    // only the v2 MessagePack wire and rejects postcard bytes with the named
    // legacy error naming the ratchet — no fallback decode, no dual writer.
    let unit = analyze("main.fab", &sample_source("salve"));
    let mut pkg = build_package(
        PackageIdentityWire { name: "exemplum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "main.fab",
        None,
        vec![input("main.fab", true, &unit)],
        vec![],
    )
    .expect("build package");
    pkg.package_schema_version = 1;
    let legacy_bytes = postcard::to_allocvec(&pkg).expect("encode legacy postcard package");

    match load_package(&legacy_bytes) {
        Err(FhirPackageError::LegacyPostcardPackage { found, expected }) => {
            assert_eq!(found, 1);
            assert_eq!(expected, 2);
            let text = FhirPackageError::LegacyPostcardPackage { found, expected }.to_string();
            assert!(text.contains("legacy"), "the rejection must name the legacy wire: {text}");
            assert!(text.contains("v2"), "the rejection must name the ratchet target: {text}");
        }
        Err(other) => panic!("expected the named legacy rejection, got {other:?}"),
        Ok(loaded) => panic!("legacy postcard bytes must not load, got {} modules", loaded.modules.len()),
    }
}

#[test]
fn package_entry_flag_is_single_and_matches_entry_path() {
    let main = analyze("main.fab", &sample_source("salve"));
    let aux = analyze("aux.fab", &sample_source("vale"));
    let pkg = build_package(
        PackageIdentityWire { name: "exemplum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "main.fab",
        None,
        vec![input("aux.fab", false, &aux), input("main.fab", true, &main)],
        vec![],
    )
    .expect("build package");
    let loaded = load_package(&encode_package_msgpack(&pkg).expect("encode package")).expect("load package");
    let flagged = loaded
        .modules
        .iter()
        .filter(|module| module.is_entry)
        .collect::<Vec<_>>();
    assert_eq!(flagged.len(), 1);
    assert_eq!(flagged[0].relative_path, loaded.entry_path);
}

#[test]
fn package_dependencies_survive_round_trip() {
    let unit = analyze("main.fab", &sample_source("salve"));
    let pkg = build_package(
        PackageIdentityWire { name: "exemplum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "main.fab",
        None,
        vec![input("main.fab", true, &unit)],
        sample_dependencies(),
    )
    .expect("build package");
    let loaded = load_package(&encode_package_msgpack(&pkg).expect("encode package")).expect("load package");
    assert_eq!(loaded.dependencies.len(), 1);
    assert_eq!(loaded.dependencies[0].name, "norma");
    assert_eq!(loaded.dependencies[0].lock_identity, "path:/tmp/norma");
}

/// Device source: a plain helper, a public `@ nucleum` entry, and a private
/// `@ nucleum` helper — visibility is the launch surface.
fn kernel_source() -> &'static str {
    r"
@ nucleum
functio helper(f32 x) → f32 {
    redde x
}

@ publica
@ nucleum
functio k(f32 x) → f32 {
    redde helper(x)
}

@ nucleum
functio secret(f32 x) → f32 {
    redde x
}
"
}

fn kernel_input<'a>(relative_path: &'a str, analysis: &'a AnalyzedModule) -> PackageUnitInput<'a> {
    PackageUnitInput {
        relative_path: relative_path.to_owned(),
        module_segments: vec![relative_path.to_owned()],
        is_entry: true,
        export_names: vec!["helper".to_owned(), "k".to_owned()],
        local_links: vec![],
        library_imports: vec![],
        content_hash: format!("sha256:{relative_path}"),
        analysis,
    }
}

fn kernel_item<'a>(metadata: &'a NucleumProgramMetadata, name: &str) -> &'a NucleumItemMetadata {
    metadata
        .items
        .iter()
        .find(|item| item.name == name)
        .unwrap_or_else(|| panic!("item {name}"))
}

#[test]
fn kernel_metadata_filters_launch_surface_by_public_visibility() {
    // DFV2-5: dispatch/reflection metadata admits only `@ nucleum @ publica`.
    // A private kernel never gets a launch row; the private helper kernel and
    // `secret` are omitted from target symbols too.
    let unit = analyze("device.fab", kernel_source());
    let metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect nucleum metadata");
    assert_eq!(metadata.dispatch_and_reflection_names(), vec!["k".to_owned()]);
    assert_eq!(
        metadata.omitted_target_symbol_names(),
        vec!["helper".to_owned(), "secret".to_owned()]
    );

    let k = kernel_item(&metadata, "k");
    assert_eq!(k.visibility, NucleumVisibility::Public);
    assert!(k.is_launch_entry());

    let secret = kernel_item(&metadata, "secret");
    assert_eq!(secret.visibility, NucleumVisibility::Private);
    assert!(!secret.is_launch_entry());
}

#[test]
fn kernel_metadata_records_device_body_identity() {
    // Kernel entries carry the artifact skeleton with an empty effect table.
    let unit = analyze("device.fab", kernel_source());
    let metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect nucleum metadata");
    // Device-body and host-call ABIs are independent compatibility contracts.
    assert_eq!(NUCLEUM_DEVICE_ABI_VERSION, 9);
    for name in ["k", "secret"] {
        let body = kernel_item(&metadata, name)
            .body
            .as_ref()
            .unwrap_or_else(|| panic!("device body artifact for {name}"));
        assert_eq!(body.compiler_version, NUCLEUM_COMPILER_VERSION);
        assert_eq!(body.abi_version, NUCLEUM_DEVICE_ABI_VERSION);
        assert!(body.mir.is_empty(), "canonical bytes attach from the lowered unit");
        assert!(
            body.body_hash.is_empty(),
            "the hash covers the serialized bytes, not a fingerprint"
        );
        assert!(!body.type_constraints.is_empty());
        assert!(body.effect_summary.is_empty());
    }
}

#[test]
fn kernel_package_round_trip_preserves_visibility_roles() {
    let unit = analyze("device.fab", kernel_source());
    let pkg = build_package(
        PackageIdentityWire { name: "nucleum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "device.fab",
        None,
        vec![kernel_input("device.fab", &unit)],
        vec![],
    )
    .expect("build package");
    let loaded = load_package(&encode_package_msgpack(&pkg).expect("encode")).expect("load");
    assert_eq!(loaded.nucleum.dispatch_and_reflection_names(), vec!["k".to_owned()]);
    assert_eq!(
        loaded.nucleum.omitted_target_symbol_names(),
        vec!["helper".to_owned(), "secret".to_owned()]
    );
    assert_eq!(kernel_item(&loaded.nucleum, "k").visibility, NucleumVisibility::Public);
    assert_eq!(kernel_item(&loaded.nucleum, "secret").visibility, NucleumVisibility::Private);
    for name in ["k", "secret"] {
        let body = kernel_item(&loaded.nucleum, name)
            .body
            .as_ref()
            .expect("body survives package round trip");
        assert!(
            body.effect_summary.is_empty(),
            "{name} must not acquire device effects on the wire"
        );
    }
}

#[test]
fn package_build_rejects_signature_only_public_kernel() {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_bodyless_functions(),
    );
    let unit = analyze_source(
        &session,
        "iface.fab",
        "@ publica\n@ nucleum\nfunctio helper(f32 x) → f32\n",
        AnalyzeRequest::default(),
    )
    .expect("bodyless kernel declaration analyzes");
    let result = build_package(
        PackageIdentityWire { name: "nucleum".to_owned(), version: "1.0.0".to_owned(), edition: "balbus".to_owned() },
        "iface.fab",
        None,
        vec![kernel_input("iface.fab", &unit)],
        vec![],
    );
    assert!(matches!(
        result,
        Err(FhirPackageError::MalformedUnit { module, detail })
            if module == "iface.fab"
                && detail == "signature-only nucleum device function `helper` cannot be imported"
    ));
}

#[test]
fn signature_only_public_kernel_import_fails_closed() {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_bodyless_functions(),
    );
    let unit = analyze_source(
        &session,
        "iface.fab",
        "@ publica\n@ nucleum\nfunctio helper(f32 x) → f32\n",
        AnalyzeRequest::default(),
    )
    .expect("bodyless kernel declaration analyzes");
    let error = collect_nucleum_metadata(&unit, "iface.fab").expect_err("public kernel with no body is not importable");
    assert!(matches!(error, NucleumPackageError::SignatureOnlyImport { .. }));

    let private_unit = analyze_source(
        &session,
        "private.fab",
        "@ nucleum\nfunctio helper(f32 x) → f32\n",
        AnalyzeRequest::default(),
    )
    .expect("private bodyless kernel declaration analyzes");
    collect_nucleum_metadata(&private_unit, "private.fab").expect("private kernel is not an import");

    // Metadata-level gate is visibility-only: a private device record is never
    // importable, while a public device record requires a body.
    let item = |name: &str, visibility: NucleumVisibility| NucleumItemMetadata {
        name: name.to_owned(),
        relative_path: "iface.fab".to_owned(),
        def_id: 1,
        visibility,
        has_hir_body: false,
        body: None,
        device_callees: Vec::new(),
    };
    let mut metadata = NucleumProgramMetadata::new();
    metadata.items = vec![item("helper", NucleumVisibility::Private)];
    metadata
        .require_importable_device_bodies()
        .expect("a private device record is not an export");
    let contract = metadata.items[0]
        .device_contract()
        .expect("private kernel contract");
    assert_eq!(contract.visibility, crate::file_interface::InterfaceDeviceVisibility::Private);
    assert!(matches!(contract.body, crate::file_interface::InterfaceBodyChannel::Missing));
    assert!(!contract.is_composable());

    metadata.items = vec![item("open", NucleumVisibility::Public)];
    let err = metadata
        .require_importable_device_bodies()
        .expect_err("signature-only public entry must fail");
    assert!(matches!(&err, NucleumPackageError::SignatureOnlyImport { name, .. } if name == "open"));
    let contract = metadata.items[0]
        .device_contract()
        .expect("public kernel contract");
    assert_eq!(contract.visibility, crate::file_interface::InterfaceDeviceVisibility::Public);
    assert!(matches!(contract.body, crate::file_interface::InterfaceBodyChannel::Missing));
    assert!(!contract.is_composable());

    metadata.items = vec![item("secret", NucleumVisibility::Private)];
    metadata
        .require_importable_device_bodies()
        .expect("private helpers are not on the import surface");
}

/// Lower the unit and attach canonical MIR bodies to `metadata`.
#[cfg(feature = "mir-core")]
fn attach_bodies(metadata: &mut NucleumProgramMetadata, unit: &mut AnalyzedModule) {
    let lowered = crate::mir::lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("lower device unit");
    metadata.attach_canonical_mir(lowered.validated.program(), "device.fab", radix_types::DeviceMode::Explicit);
}

#[test]
fn device_body_cache_key_tracks_hash_compiler_abi_caps_and_bindings() {
    let mut unit = analyze("device.fab", kernel_source());
    let mut metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    #[cfg(feature = "mir-core")]
    attach_bodies(&mut metadata, &mut unit);
    let body = kernel_item(&metadata, "k").body.as_ref().expect("body");
    let key = device_body_cache_key(body, &["metal", "wgsl"], &["f32"], &["4"]);
    assert!(key.starts_with("sha256:"));
    let other_caps = device_body_cache_key(body, &["llvm"], &["f32"], &["4"]);
    let other_types = device_body_cache_key(body, &["metal", "wgsl"], &["i32"], &["4"]);
    let other_shapes = device_body_cache_key(body, &["metal", "wgsl"], &["f32"], &["8"]);
    assert_ne!(key, other_caps);
    assert_ne!(key, other_types);
    assert_ne!(key, other_shapes);

    // Cache identity moves with the body hash, the compiler, and the ABI:
    // a re-hashed body, a rebuilt compiler, and an ABI bump are three
    // different cache subjects.
    let mut rehashed = body.clone();
    rehashed.body_hash = "sha256:other".to_owned();
    assert_ne!(key, device_body_cache_key(&rehashed, &["metal", "wgsl"], &["f32"], &["4"]));
    let mut other_compiler = body.clone();
    other_compiler.compiler_version = "0.0.0-test".to_owned();
    assert_ne!(
        key,
        device_body_cache_key(&other_compiler, &["metal", "wgsl"], &["f32"], &["4"])
    );
    let mut other_mode = body.clone();
    other_mode.device_mode = radix_types::DeviceMode::Eligible;
    assert_ne!(key, device_body_cache_key(&other_mode, &["metal", "wgsl"], &["f32"], &["4"]));
    let mut other_abi = body.clone();
    other_abi.abi_version += 1;
    assert_ne!(key, device_body_cache_key(&other_abi, &["metal", "wgsl"], &["f32"], &["4"]));
}

#[test]
fn device_call_graph_rejects_cycle_after_import() {
    let ping = analyze(
        "ping.fab",
        r"
@ nucleum
functio ping(f32 x) → f32 {
    redde pong(x)
}

@ nucleum
functio pong(f32 x) → f32 {
    redde ping(x)
}
",
    );
    let err = collect_nucleum_metadata(&ping, "ping.fab").expect_err("cycle");
    match err {
        NucleumPackageError::CyclicCallGraph { cycle } => {
            assert!(cycle.contains("ping"), "{cycle}");
            assert!(cycle.contains("pong"), "{cycle}");
        }
        other => panic!("expected cycle, got {other:?}"),
    }
}

#[test]
fn device_call_graph_rejects_kernel_cycle() {
    // v2 composition covers entry-to-entry calls, so the package call graph
    // must see kernel-to-kernel edges too, not only fragment edges.
    let unit = analyze(
        "cycle.fab",
        r"
@ publica
@ nucleum
functio k1(f32 x) → f32 {
    redde k2(x)
}

@ publica
@ nucleum
functio k2(f32 x) → f32 {
    redde k1(x)
}
",
    );
    let err = collect_nucleum_metadata(&unit, "cycle.fab").expect_err("kernel cycle");
    match err {
        NucleumPackageError::CyclicCallGraph { cycle } => {
            assert!(cycle.contains("k1"), "{cycle}");
            assert!(cycle.contains("k2"), "{cycle}");
        }
        other => panic!("expected cycle, got {other:?}"),
    }
}

#[test]
fn device_call_graph_keeps_same_named_functions_of_different_modules_apart() {
    // `a.fab` has `f → g` and `b.fab` has `g → f`, but the two `f`s and the two
    // `g`s are different functions. Keyed by bare name the merged package graph
    // reads `f → g → f`; keyed by module and name it has no cycle.
    let a = analyze(
        "a.fab",
        r"
@ nucleum
functio g(f32 x) → f32 {
    redde x
}

@ nucleum
functio f(f32 x) → f32 {
    redde g(x)
}
",
    );
    let b = analyze(
        "b.fab",
        r"
@ nucleum
functio f(f32 x) → f32 {
    redde x
}

@ nucleum
functio g(f32 x) → f32 {
    redde f(x)
}
",
    );
    let metadata = nucleum_metadata_from_unit_inputs(&[kernel_input("a.fab", &a), kernel_input("b.fab", &b)])
        .expect("same-named functions of different modules are not a call cycle");
    assert_eq!(metadata.items.len(), 4);
}

#[test]
fn non_launch_device_bodies_are_omitted_from_target_symbols() {
    let unit = analyze("device.fab", kernel_source());
    let metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    let symbols = metadata.omitted_target_symbol_names();
    assert_eq!(symbols, vec!["helper".to_owned(), "secret".to_owned()]);
    for omitted in &symbols {
        assert!(!metadata.dispatch_and_reflection_names().contains(omitted));
    }
}

#[cfg(feature = "mir-core")]
#[test]
fn importable_device_bodies_carry_canonical_mir_artifact() {
    let mut unit = analyze("device.fab", kernel_source());
    let mut metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    attach_bodies(&mut metadata, &mut unit);
    metadata
        .verify_importable_device_bodies()
        .expect("attached bodies verify");

    // The public entry's artifact carries the actual serialized body —
    // decodable postcard MIR for that exact definition, hashed over the
    // bytes that travel.
    let k = kernel_item(&metadata, "k");
    let body = k.body.as_ref().expect("entry body artifact");
    assert!(!body.mir.is_empty(), "the launch entry's canonical body is required for import");
    let decoded: crate::mir::MirFunction = postcard::from_bytes(&body.mir).expect("decode MIR function");
    assert_eq!(decoded.source, Some(crate::hir::DefId(k.def_id)));
    assert_eq!(body.body_hash, format!("sha256:{}", handroll::sha256_hex(&body.mir)));
}

#[cfg(feature = "mir-core")]
#[test]
fn device_body_import_gate_fails_closed_on_missing_tampered_and_stale_bodies() {
    let mut unit = analyze("device.fab", kernel_source());
    let mut metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");

    // Missing: the pre-attach artifact has no canonical bytes.
    let err = metadata
        .verify_importable_device_bodies()
        .expect_err("pre-attach bodies are not importable");
    assert!(matches!(err, NucleumPackageError::MirBodyMissing { .. }));
    assert_eq!(err.reason(), "missing_body");

    attach_bodies(&mut metadata, &mut unit);
    metadata
        .verify_importable_device_bodies()
        .expect("attached bodies verify");

    // Tampered: bytes that no longer match the recorded hash.
    let mut tampered = metadata.clone();
    tampered
        .items
        .iter_mut()
        .find(|item| item.name == "k")
        .and_then(|item| item.body.as_mut())
        .expect("k body")
        .mir[0] ^= 0xff;
    let err = tampered
        .verify_importable_device_bodies()
        .expect_err("tampered body must fail");
    assert!(matches!(&err, NucleumPackageError::BodyHashMismatch { name, .. } if name == "k"));
    assert_eq!(err.reason(), "body_hash_mismatch");

    // Stale: an artifact from another compiler/ABI generation.
    let mut stale = metadata.clone();
    {
        let body = stale
            .items
            .iter_mut()
            .find(|item| item.name == "k")
            .and_then(|item| item.body.as_mut())
            .expect("k body");
        body.compiler_version = "0.0.0-old".to_owned();
        body.abi_version -= 1;
    }
    let err = stale
        .verify_importable_device_bodies()
        .expect_err("stale body must fail");
    assert!(matches!(&err, NucleumPackageError::IncompatibleBodyVersion { name, .. } if name == "k"));
    assert_eq!(err.reason(), "stale_body_version");

    // A host-call ABI version is not a substitute for the device-body ABI,
    // even when the compiler version and body digest match.
    let mut wrong_abi = metadata.clone();
    wrong_abi
        .items
        .iter_mut()
        .find(|item| item.name == "k")
        .unwrap()
        .body
        .as_mut()
        .unwrap()
        .abi_version = crate::mir::HOST_CALL_ABI_VERSION;
    assert_ne!(crate::mir::HOST_CALL_ABI_VERSION, NUCLEUM_DEVICE_ABI_VERSION);
    assert!(matches!(
        wrong_abi.verify_importable_device_bodies(),
        Err(NucleumPackageError::IncompatibleBodyVersion { name, .. }) if name == "k"
    ));
    assert!(matches!(
        kernel_item(&wrong_abi, "k").device_contract().unwrap().body,
        crate::file_interface::InterfaceBodyChannel::Missing
    ));

    // The transport bridge degrades every failure to the fail-closed
    // `Missing` channel — never a signature-only callable.
    let contract = |metadata: &NucleumProgramMetadata, name: &str| {
        kernel_item(metadata, name)
            .device_contract()
            .expect("kernel item contract")
    };
    assert!(matches!(
        contract(&metadata, "k").body,
        crate::file_interface::InterfaceBodyChannel::Canonical(_)
    ));
    assert!(matches!(
        contract(&tampered, "k").body,
        crate::file_interface::InterfaceBodyChannel::Missing
    ));
    assert!(matches!(
        contract(&stale, "k").body,
        crate::file_interface::InterfaceBodyChannel::Missing
    ));
    let pre_attach = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    assert!(matches!(
        contract(&pre_attach, "k").body,
        crate::file_interface::InterfaceBodyChannel::Missing
    ));
}

#[cfg(feature = "mir-core")]
#[test]
fn device_contract_bridge_carries_role_visibility_and_template() {
    // DFV2-5 (a): the package artifact is usable by the DFV2-3/DFV2-4
    // transport — role and launch visibility map through, and the canonical
    // template is the serialized body bytes.
    let mut unit = analyze("device.fab", kernel_source());
    let mut metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    attach_bodies(&mut metadata, &mut unit);

    let k = kernel_item(&metadata, "k").clone();
    let contract = k.device_contract().expect("kernel contract");
    assert_eq!(contract.role, crate::file_interface::InterfaceDeviceRole::Kernel);
    assert_eq!(contract.visibility, crate::file_interface::InterfaceDeviceVisibility::Public);
    let crate::file_interface::InterfaceBodyChannel::Canonical(canonical) = &contract.body else {
        panic!("attached public entry must carry a canonical body");
    };
    assert_eq!(canonical.template, k.body.as_ref().expect("body").mir);
    assert_eq!(canonical.device_mode, k.body.as_ref().expect("body").device_mode);
    assert!(!canonical.body_hash.is_empty());
    assert!(contract.is_composable());

    let secret = kernel_item(&metadata, "secret").clone();
    let contract = secret.device_contract().expect("private kernel contract");
    assert_eq!(contract.visibility, crate::file_interface::InterfaceDeviceVisibility::Private);
}

#[test]
fn device_callee_in_a_copy_into_value_is_recorded() {
    // `walk_expr_callees` covers `HirExpressionKind::CopyInto`: a device
    // function called in the value of `target ⇇ value` is a called device
    // callee, so the post-import call graph records the edge instead of
    // silently dropping it through the catch-all.
    let unit = analyze(
        "device.fab",
        r"
@ nucleum
functio emit(tf32[4] x) → tf32[4] { redde x }

@ nucleum
functio k(tf32[4] x, varia tf32[4] out) → vacuum {
    out ⇇ emit(x)
}
",
    );
    let metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    let k = metadata
        .items
        .iter()
        .find(|item| item.name == "k")
        .expect("k entry");
    assert_eq!(k.device_callees, vec!["emit".to_owned()]);
}

#[cfg(feature = "mir-core")]
#[test]
fn compiled_device_bodies_require_matching_mode() {
    let mut unit = analyze("device.fab", kernel_source());
    let mut metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    metadata
        .require_compilation_mode(radix_types::DeviceMode::Eligible)
        .expect("source HIR is portable");
    attach_bodies(&mut metadata, &mut unit);
    metadata
        .require_compilation_mode(radix_types::DeviceMode::Explicit)
        .expect("matching mode");
    let error = metadata
        .require_compilation_mode(radix_types::DeviceMode::Eligible)
        .expect_err("wrong mode refused");
    assert!(matches!(
        error,
        NucleumPackageError::IncompatibleBodyMode {
            expected: radix_types::DeviceMode::Eligible,
            found: radix_types::DeviceMode::Explicit,
            ..
        }
    ));
}

#[cfg(feature = "mir-core")]
#[test]
fn compiled_device_metadata_preserves_both_compilation_modes() {
    let unit = analyze("device.fab", kernel_source());
    let mut metadata = collect_nucleum_metadata(&unit, "device.fab").expect("collect");
    let lowered =
        crate::mir::lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("lower");
    for mode in [radix_types::DeviceMode::Explicit, radix_types::DeviceMode::Eligible] {
        metadata.attach_canonical_mir(lowered.validated.program(), "device.fab", mode);
        metadata
            .require_compilation_mode(mode)
            .expect("matching mode");
        // The launch entry's canonical body attaches; the private helper is
        // inlined into its caller and pruned from the lowered program, so its
        // metadata body stays a stub without a canonical mode.
        assert_eq!(
            kernel_item(&metadata, "k")
                .body
                .as_ref()
                .expect("body")
                .device_mode,
            mode
        );
    }
}
