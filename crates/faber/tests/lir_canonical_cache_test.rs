//! Integration tests proving canonical LIR `(format 1) (requires (...))` cache isolation
//! and pre-dispatch feature negotiation across `radix-lir`, `radix-program`, and
//! `faber-emitter-protocol`.

#![cfg(feature = "lir")]

use std::collections::BTreeMap;

use faber_emitter_protocol::{
    Capabilities, HostTierSupport, LIR_CANONICAL_FORMAT, LIR_SCHEMA, NegotiatedTier,
    RequiredFeature, Tier, WireFamily as ProtocolWireFamily,
};
use radix::program::ir_cache::{
    CacheControlMode, GenerationStore, HOST_LIR_CACHE_SCHEMA_VERSION, HostLirAbiProfile,
    HostLirCache, HostLirCacheKey, HostLirCacheKeyInputs, HostLirLookupOutcome,
    HostLirLoweringSettings, HostLirMissReason, HostLirWireFamily, LogicalModuleId, ManagedCache,
    PackageInstanceId, PayloadEncoding, Sha256Hex, StorageBudget, StoreFaultPolicy, V2HeadRoute,
};
use radix_lir::sexp::{
    WireFamily as LirWireFamily, decode_with_header, format_section, format_section_canonical,
};
use radix_lir::{
    Block, BlockHint, BlockId, CallConv, FuncId, Function, Inst, IntBinOp, Op, Program, Sig, Term,
    Ty, ValId,
};

fn sample_program(ty: Ty) -> Program {
    Program {
        name: "cache_isolation".to_owned(),
        data: vec![],
        imports: vec![],
        entries: vec![],
        functions: vec![Function {
            id: FuncId(0),
            name: "add".to_owned(),
            sig: Sig {
                params: vec![ty, ty],
                rets: vec![ty],
                cc: CallConv::FaberFast,
            },
            section: None,
            slots: vec![],
            blocks: vec![Block {
                id: BlockId(0),
                hint: BlockHint::Normal,
                params: vec![(ValId(0), ty), (ValId(1), ty)],
                insts: vec![Inst {
                    results: vec![(ValId(2), ty)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: ValId(0),
                        rhs: ValId(1),
                    },
                }],
                term: Term::Return {
                    vals: vec![ValId(2)],
                },
            }],
        }],
    }
}

fn validate_family(bytes: &[u8], expected: HostLirWireFamily) -> Result<(), String> {
    let text = std::str::from_utf8(bytes).map_err(|err| err.to_string())?;
    let payload = text
        .strip_prefix("+++ sexp lir\n")
        .ok_or_else(|| "missing `+++ sexp lir` header".to_owned())?;
    let decoded = decode_with_header(payload).map_err(|err| err.to_string())?;
    let actual = match decoded.header.family {
        LirWireFamily::Legacy => HostLirWireFamily::Legacy,
        LirWireFamily::Canonical => HostLirWireFamily::Canonical,
    };
    if actual != expected {
        return Err(format!(
            "wire family mismatch: expected {}, got {}",
            expected.as_str(),
            actual.as_str()
        ));
    }
    radix_lir::validate(&decoded.program).map_err(|errs| {
        errs.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    Ok(())
}

#[test]
fn host_lir_cache_isolates_legacy_schema_1_and_canonical_format_1() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store = GenerationStore::for_v2_route(temp.path(), V2HeadRoute::lir());
    let cache = HostLirCache::new(ManagedCache::new(
        store,
        CacheControlMode::Enabled,
        StorageBudget::default(),
        StoreFaultPolicy::FailOpen,
    ));

    let pkg = PackageInstanceId::new("lir-iso", "0.1.0", "root").expect("pkg");
    let module = LogicalModuleId::new(pkg, "src/main.fab").expect("module");
    let abi = HostLirAbiProfile::clif_host();
    let target_features: std::collections::BTreeSet<String> = radix_lir::Target::clif_host()
        .features
        .into_iter()
        .map(|f| f.name().to_owned())
        .collect();
    assert_eq!(
        abi.features, target_features,
        "HostLirAbiProfile::clif_host() must match radix_lir::Target::clif_host()"
    );
    let legacy_inputs = HostLirCacheKeyInputs {
        cache_schema_version: HOST_LIR_CACHE_SCHEMA_VERSION,
        wire_family: HostLirWireFamily::Legacy,
        lir_schema_version: radix_lir::sexp::SCHEMA_VERSION,
        module,
        input_ir_digest: Sha256Hex::of_bytes(b"mir-input"),
        imported_interface_digests: BTreeMap::new(),
        producer_version: env!("CARGO_PKG_VERSION").to_owned(),
        producer_build_identity: Some("test-build-sha".to_owned()),
        edition: "balbus".to_owned(),
        target_id: "clif-host".to_owned(),
        abi,
        lowering: HostLirLoweringSettings::default(),
        package_transport: false,
    };
    let mut canonical_inputs = legacy_inputs.clone();
    canonical_inputs.wire_family = HostLirWireFamily::Canonical;
    canonical_inputs.lir_schema_version = u64::from(radix_lir::sexp::CANONICAL_FORMAT_VERSION);

    assert_eq!(
        legacy_inputs.lir_schema_version,
        canonical_inputs.lir_schema_version
    );
    let legacy_key = HostLirCacheKey::derive(&legacy_inputs).expect("legacy key");
    let canonical_key = HostLirCacheKey::derive(&canonical_inputs).expect("canonical key");
    assert_eq!(legacy_key.wire_family(), HostLirWireFamily::Legacy);
    assert_eq!(canonical_key.wire_family(), HostLirWireFamily::Canonical);
    assert_ne!(legacy_key.digest(), canonical_key.digest());
    assert_ne!(legacy_key.profile_digest(), canonical_key.profile_digest());
    assert_ne!(legacy_key.derivation_key(), canonical_key.derivation_key());

    let prog = sample_program(Ty::I64);
    let legacy_doc = format_section(&prog);
    let canonical_doc = format_section_canonical(&prog);
    assert!(legacy_doc.contains("(schema 1)"));
    assert!(canonical_doc.contains("(format 1)"));
    assert!(canonical_doc.contains("(requires (int-64-v1))"));
    assert!(validate_family(canonical_doc.as_bytes(), HostLirWireFamily::Legacy).is_err());
    assert!(validate_family(legacy_doc.as_bytes(), HostLirWireFamily::Canonical).is_err());

    let first_legacy = cache
        .lookup_or_compute(
            &legacy_inputs,
            PayloadEncoding::Text,
            |b| validate_family(b, HostLirWireFamily::Legacy),
            || Ok(legacy_doc.clone().into_bytes()),
        )
        .expect("store legacy");
    assert!(!first_legacy.is_hit());

    assert_eq!(
        cache
            .lookup(&canonical_inputs, |b| {
                validate_family(b, HostLirWireFamily::Canonical)
            })
            .expect("canonical must miss legacy entry"),
        HostLirLookupOutcome::Miss(HostLirMissReason::EntryNotFound)
    );

    let first_canon = cache
        .lookup_or_compute(
            &canonical_inputs,
            PayloadEncoding::Text,
            |b| validate_family(b, HostLirWireFamily::Canonical),
            || Ok(canonical_doc.clone().into_bytes()),
        )
        .expect("store canonical");
    assert!(!first_canon.is_hit());

    let hit_legacy = cache
        .lookup_or_compute(
            &legacy_inputs,
            PayloadEncoding::Text,
            |b| validate_family(b, HostLirWireFamily::Legacy),
            || Err("legacy must hit".to_owned()),
        )
        .expect("hit legacy");
    assert!(hit_legacy.is_hit());
    assert_eq!(hit_legacy.bytes(), legacy_doc.as_bytes());

    let hit_canon = cache
        .lookup_or_compute(
            &canonical_inputs,
            PayloadEncoding::Text,
            |b| validate_family(b, HostLirWireFamily::Canonical),
            || Err("canonical must hit".to_owned()),
        )
        .expect("hit canonical");
    assert!(hit_canon.is_hit());
    assert_eq!(hit_canon.bytes(), canonical_doc.as_bytes());

    // Pre-dispatch negotiation agrees with canonical header `requires`.
    let decoded = decode_with_header(
        canonical_doc
            .strip_prefix("+++ sexp lir\n")
            .expect("strip lir header"),
    )
    .expect("decode canonical");
    let reqs: Vec<RequiredFeature> = decoded
        .header
        .requires
        .into_iter()
        .map(RequiredFeature::new)
        .collect();
    let dual_json = format!(
        r#"{{"protocol_version":1,"target":"isa","output_extension":"o","supports_package":false,"supports_build":false,"supports_run":false,"input_tiers":[{{"tier":"lir","schema_version":{LIR_SCHEMA},"formats":[{LIR_CANONICAL_FORMAT}],"features":["int-64-v1"]}}]}}"#
    );
    let dual: Capabilities = serde_json::from_str(&dual_json).expect("dual descriptor");
    let (_, negotiated) = dual
        .check_dispatch_negotiated(
            false,
            false,
            |tier| tier == Tier::Lir,
            HostTierSupport::current,
            &[(Tier::Lir, &reqs)],
        )
        .expect("dual negotiates canonical");
    assert_eq!(
        negotiated,
        vec![NegotiatedTier {
            tier: Tier::Lir,
            family: ProtocolWireFamily::Canonical,
            version: LIR_CANONICAL_FORMAT,
        }]
    );
}
