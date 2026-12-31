//! Unit tests for the versioned binary (`FBHM` v1) plain-host MIR cache codec and single-pass lookup.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirInterner, MirOperand,
    MirProgram, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
};
use radix_module::lexer::Interner;
use radix_types::{Type, TypeId, TypeTable};

use super::*;
use crate::ir_cache::{
    CacheControlMode, GenerationStore, HOST_MIR_CACHE_SCHEMA_VERSION, HostMirCache,
    HostMirCacheKeyInputs, HostMirDecodedLookupOutcome, HostMirLoweringPolicy, HostMirMissReason,
    LogicalModuleId, ManagedCache, PackageInstanceId, PayloadEncoding, Sha256Hex, StorageBudget,
    StoreFaultPolicy,
};

fn sample_inputs() -> HostMirCacheKeyInputs {
    let pkg = PackageInstanceId::new("local_app", "0.1.0", "root").expect("package id");
    HostMirCacheKeyInputs {
        cache_schema_version: HOST_MIR_CACHE_SCHEMA_VERSION,
        module: LogicalModuleId::new(pkg, "src/helper.fab").expect("module id"),
        source_digest: Sha256Hex::of_bytes(b"source-v1"),
        validated_hir_digest: Sha256Hex::of_bytes(b"hir-v1"),
        imported_nominal_layouts_digest: Sha256Hex::of_bytes(b"layouts-v1"),
        imported_function_params_digest: Sha256Hex::of_bytes(b"imported-params-v1"),
        imported_interface_digests: BTreeMap::new(),
        resolved_imports: BTreeMap::new(),
        producer_version: "1.41.0".to_owned(),
        producer_build_identity: Some("commit-deadbeef".to_owned()),
        edition: "balbus".to_owned(),
        policy: HostMirLoweringPolicy::plain_host(true),
    }
}

fn sample_valid_mir() -> (MirProgram, TypeTable, Interner) {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let name = interner.intern_raw("answer");
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let bool_ty = TypeId(3);
    let layout = ctx
        .layouts
        .layout_id_for_semantic_type(bool_ty)
        .expect("bool layout");
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            name: Some(name),
            source: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            params: Vec::new(),
            return_ty: MirType::with_layout(bool_ty, layout),
            error_ty: None,
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Bool(
                        true,
                    )))),
                    span: Default::default(),
                },
                span: Default::default(),
            }],
            span: Default::default(),
        }],
    };
    (program, types, interner)
}

#[test]
fn binary_host_mir_round_trips_program_types_layouts_and_symbols() {
    let (program, types, interner) = sample_valid_mir();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);

    let encoded = encode_binary_host_mir_bytes(&program, &ctx).expect("encode binary MIR");
    assert_eq!(&encoded[..4], HOST_MIR_BINARY_MAGIC);

    let reconstructed =
        reconstruct_binary_plain_host_mir_unit(&encoded).expect("reconstruct binary MIR");
    assert_eq!(reconstructed.validated.program(), &program);
    assert_eq!(
        reconstructed.validated.validation().types.snapshot(),
        types.snapshot()
    );
    assert_eq!(reconstructed.interner.strings(), interner.strings());
}

#[test]
fn binary_host_mir_rejects_legacy_text_bad_header_truncation_trailing_and_missing_symbols() {
    let (program, types, interner) = sample_valid_mir();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let encoded = encode_binary_host_mir_bytes(&program, &ctx).expect("encode binary MIR");

    // Legacy text S-exp fails closed on magic header.
    let legacy =
        radix_mir::sexp::serde_codec::encode_arena_document(&program, &ctx).expect("encode sexp");
    assert!(decode_binary_host_mir_bytes(legacy.as_bytes()).is_err());

    // Short header fails closed.
    assert!(decode_binary_host_mir_bytes(&encoded[..8]).is_err());

    // Wrong format version fails closed.
    let mut bad_fmt = encoded.clone();
    bad_fmt[4..8].copy_from_slice(&99_u32.to_le_bytes());
    assert!(decode_binary_host_mir_bytes(&bad_fmt).is_err());

    // Wrong MIR wire schema version fails closed.
    let mut bad_schema = encoded.clone();
    bad_schema[8..16].copy_from_slice(&3_u64.to_le_bytes());
    assert!(decode_binary_host_mir_bytes(&bad_schema).is_err());

    // Truncated body fails closed.
    assert!(decode_binary_host_mir_bytes(&encoded[..encoded.len() - 1]).is_err());

    // Trailing garbage fails closed.
    let mut trailing = encoded;
    trailing.push(0xAA);
    assert!(decode_binary_host_mir_bytes(&trailing).is_err());

    // Missing embedded symbol table fails closed.
    let no_symbols_ctx = MirValidationContext::new(&types);
    let no_symbols = encode_binary_host_mir_bytes(&MirProgram::default(), &no_symbols_ctx)
        .expect("encode without symbols");
    assert!(decode_binary_host_mir_bytes(&no_symbols).is_err());
}

#[test]
fn binary_host_mir_rejects_out_of_range_ids_and_cyclic_types() {
    let mut interner = Interner::new();
    interner.intern_raw("bad");

    let types = TypeTable::new();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let mut bad_program = MirProgram::default();
    bad_program.functions.push(MirFunction {
        id: MirFunctionId(0),
        name: None,
        source: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        params: Vec::new(),
        return_ty: MirType::semantic(TypeId(u32::MAX)),
        error_ty: None,
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: Vec::new(),
        span: Default::default(),
    });
    let encoded_bad_ty =
        encode_binary_host_mir_bytes(&bad_program, &ctx).expect("encode bad type id");
    assert!(decode_binary_host_mir_bytes(&encoded_bad_ty).is_err());

    let mut cyclic = TypeTable::new();
    let id = TypeId(cyclic.type_count() as u32);
    cyclic.intern(Type::Tuple(vec![id]));
    let mut cyclic_ctx = MirValidationContext::new(&cyclic);
    cyclic_ctx.interner = MirInterner::Borrowed(&interner);
    let encoded_cyclic =
        encode_binary_host_mir_bytes(&MirProgram::default(), &cyclic_ctx).expect("encode cyclic");
    assert!(decode_binary_host_mir_bytes(&encoded_cyclic).is_err());

    let mut null_only = TypeTable::new();
    let none = null_only.primitive(radix_types::Primitive::None);
    null_only.intern(Type::Union(vec![none]));
    let mut null_ctx = MirValidationContext::new(&null_only);
    null_ctx.interner = MirInterner::Borrowed(&interner);
    let encoded_null =
        encode_binary_host_mir_bytes(&MirProgram::default(), &null_ctx).expect("encode null union");
    assert!(decode_binary_host_mir_bytes(&encoded_null).is_err());
}

#[test]
fn host_mir_lookup_decoded_invokes_decoder_once_and_rejects_corrupt_payload() {
    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path());
    let cache = HostMirCache::new(ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    ));
    let inputs = sample_inputs();
    let (program, types, interner) = sample_valid_mir();
    let mut ctx = MirValidationContext::new(&types);
    ctx.interner = MirInterner::Borrowed(&interner);
    let encoded = encode_binary_host_mir_bytes(&program, &ctx).expect("encode");

    cache
        .publish_prevalidated(&inputs, &encoded, PayloadEncoding::Bfab)
        .expect("publish");

    let decode_calls = AtomicUsize::new(0);
    let outcome = cache
        .lookup_decoded(&inputs, |bytes| {
            decode_calls.fetch_add(1, Ordering::SeqCst);
            reconstruct_binary_plain_host_mir_unit(bytes)
        })
        .expect("lookup decoded");
    assert_eq!(decode_calls.load(Ordering::SeqCst), 1);
    let HostMirDecodedLookupOutcome::Hit { value, .. } = outcome else {
        panic!("expected cache hit");
    };
    assert_eq!(value.validated.program(), &program);

    // Rejecting decoder turns into Miss(InvalidPayload) in one pass.
    let miss = cache
        .lookup_decoded(&inputs, |_bytes| Err::<(), _>("corrupt".to_owned()))
        .expect("lookup reject");
    assert!(matches!(
        miss,
        HostMirDecodedLookupOutcome::Miss(HostMirMissReason::InvalidPayload { .. })
    ));
}

#[test]
fn host_mir_cache_key_mismatches_legacy_record_without_fbhm_format_tag() {
    use crate::ir_cache::{
        ArtifactTier, DerivationInputs, DerivationKey, EntryMetadata, GenerationManifest,
        MergeConflictPolicy, ModuleArtifactRecord, STORE_SCHEMA_VERSION,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::new(dir.path());
    let cache = HostMirCache::new(ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    ));
    let inputs = sample_inputs();
    let current_key = crate::ir_cache::HostMirCacheKey::derive(&inputs).expect("derive key");

    // Seed a legacy text-format record whose derivation key lacks `host_mir.payload_format`.
    let legacy_bytes =
        b"(mir (schema 4) (program ()) (types ()) (layouts ()) (metadata ()) (symbols ()))";
    let legacy_digest = match cache
        .managed_cache()
        .publish_blob_bytes(legacy_bytes, PayloadEncoding::Text)
        .expect("publish legacy blob")
    {
        crate::ir_cache::CacheOpOutcome::Completed((digest, _)) => digest,
        crate::ir_cache::CacheOpOutcome::Degraded(reason) => {
            panic!("unexpected degraded publish: {reason}")
        }
    };
    let legacy_derivation = DerivationKey::derive(&DerivationInputs {
        store_schema_version: STORE_SCHEMA_VERSION,
        module: inputs.module.clone(),
        tier: ArtifactTier::Mir,
        profile: current_key.tier_profile().clone(),
        source_digest: inputs.source_digest.clone(),
        producer_version: inputs.producer_version.clone(),
        edition: inputs.edition.clone(),
        semantic_options: BTreeMap::from([(
            "host_mir.mir_schema_version".to_owned(),
            "4".to_owned(),
        )]),
        dependency_digests: BTreeMap::new(),
        upstream_derivation: None,
    })
    .expect("legacy derivation");
    let manifest = GenerationManifest::build(
        inputs.module.package.clone(),
        EntryMetadata {
            entry_module: None,
            edition: inputs.edition.clone(),
            package_kind: Some("ir-cache".to_owned()),
        },
        Sha256Hex::of_bytes(b"pkg-inputs"),
        vec![ModuleArtifactRecord {
            module: inputs.module.clone(),
            display_name: Some(crate::ir_cache::HOST_MIR_DISPLAY_NAME.to_owned()),
            tier: ArtifactTier::Mir,
            profile: current_key.tier_profile().clone(),
            derivation_key: legacy_derivation,
            payload_digest: legacy_digest,
            metadata_digest: Some(Sha256Hex::of_bytes(b"legacy-key-without-fbhm")),
        }],
        Vec::new(),
    )
    .expect("manifest");
    cache
        .managed_cache()
        .update_generation(&manifest, MergeConflictPolicy::PreferIncoming)
        .expect("seed legacy generation");

    let outcome = cache
        .lookup_decoded(&inputs, reconstruct_binary_plain_host_mir_unit)
        .expect("lookup legacy entry");
    assert!(matches!(
        outcome,
        HostMirDecodedLookupOutcome::Miss(HostMirMissReason::KeyMismatch { .. })
    ));
}
