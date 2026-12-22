//! Tests for loaded units and device metadata collection.

use super::*;
use crate::codegen::{Target, generate_from_analyzed};
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::locale::{KeywordSurface, latin_locale_pack};
use crate::mir::MirLoweringOptions;

fn analyze(name: &str, source: &str) -> AnalyzedModule {
    analyze_with(name, source, Config::default().with_latin_locale())
}

fn analyze_with(name: &str, source: &str, config: Config) -> AnalyzedModule {
    let session = Session::new(config);
    analyze_source(&session, name, source, AnalyzeRequest::default()).expect("analyze test source")
}

#[test]
fn sexp_loaded_unit_preserves_faber_output() {
    let original = analyze(
        "main.fab",
        r#"
@ publica
functio computa(signatus x) → signatus {
    si x ≻ 10 { redde x * 2 }
    redde x + 1
}
incipit { nota computa(7) }
"#,
    );
    let artifact = crate::hir::serialize::from_analyzed(&original, "hash", "main.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("encode");
    let loaded = crate::hir::artifact::load_hir_sexp(&text).expect("load");
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    let original_output = generate_from_analyzed(Target::HirFaber, &original, &surface).expect("original emit");
    let loaded_output = generate_from_analyzed(Target::HirFaber, &loaded, &surface).expect("loaded emit");
    let (crate::Output::Faber(original_output), crate::Output::Faber(loaded_output)) = (original_output, loaded_output)
    else {
        panic!("expected Faber output")
    };
    assert!(!loaded_output.code.is_empty());
    assert_eq!(loaded_output.code, original_output.code);
}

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
fn metadata_rejects_signature_only_public_kernel() {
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
    let result = merge_nucleum_units([(&unit, "iface.fab")].into_iter());
    assert!(matches!(result, Err(NucleumPackageError::SignatureOnlyImport { module, name })
        if module == "iface.fab" && name == "helper"));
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
    let metadata = merge_nucleum_units([(&a, "a.fab"), (&b, "b.fab")].into_iter())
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
