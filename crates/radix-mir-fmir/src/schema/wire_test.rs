//! GI4-2 tests: the session/cadence wire types (the versioned session
//! surface) round-trip on the wire and carry stable spellings — the wire
//! mirrors of the GI4-1-frozen facts are serializable, deterministic, and
//! never silently widened.

use super::{
    FmirArtifactReflection, FmirReflectedKernel, FmirReflectedResource, WireInputUpdateCadence,
    WireInvocationMode, WireKvCacheAttentionFamily, WireKvCacheCapacityPolicy, WireKvCacheDtype,
    WireKvCacheLayout, WireKvCacheRopePairing, WireKvCacheSemanticV2, WireKvCacheVLayout,
    WireKvReservePolicy, WireSessionInput, WireSessionObservationCadence,
};

#[test]
fn reflection_carrier_content_round_trips_through_the_wire() {
    // DDCP4-U4 content: the reflection carrier (with the leaf-mapped content
    // shape) survives the binary wire verbatim with its own version ratchet.
    let reflection = FmirArtifactReflection {
        v: super::super::ARTIFACT_REFLECTION_VERSION,
        kernels: vec![FmirReflectedKernel {
            function: 7,
            entry_name: "addita".to_owned(),
            resources: vec![
                FmirReflectedResource {
                    name: "x".to_owned(),
                    binding: 0,
                },
                FmirReflectedResource {
                    name: "y".to_owned(),
                    binding: 1,
                },
            ],
        }],
    };
    let bytes = postcard::to_allocvec(&reflection).expect("reflection serializes");
    let decoded: FmirArtifactReflection = postcard::from_bytes(&bytes).expect("reflection decodes");
    assert_eq!(decoded, reflection);
    assert_eq!(decoded.v, super::super::ARTIFACT_REFLECTION_VERSION);
}

#[test]
fn session_wire_types_round_trip_through_postcard() {
    // Input cadence: both variants survive the wire verbatim.
    for cadence in [
        WireInputUpdateCadence::Resident,
        WireInputUpdateCadence::PerInvocation,
    ] {
        let bytes = postcard::to_allocvec(&cadence).expect("cadence serializes");
        let decoded: WireInputUpdateCadence =
            postcard::from_bytes(&bytes).expect("cadence decodes");
        assert_eq!(decoded, cadence);
    }
    // Invocation modes: both workload modes survive the wire verbatim.
    for mode in [
        WireInvocationMode::Prefill,
        WireInvocationMode::ScalarDecode,
    ] {
        let bytes = postcard::to_allocvec(&mode).expect("mode serializes");
        let decoded: WireInvocationMode = postcard::from_bytes(&bytes).expect("mode decodes");
        assert_eq!(decoded, mode);
    }
    // Observation cadences: both cadences survive the wire verbatim.
    for cadence in [
        WireSessionObservationCadence::PerInvocation,
        WireSessionObservationCadence::PerSession,
    ] {
        let bytes = postcard::to_allocvec(&cadence).expect("cadence serializes");
        let decoded: WireSessionObservationCadence =
            postcard::from_bytes(&bytes).expect("cadence decodes");
        assert_eq!(decoded, cadence);
    }
}

#[test]
fn spellings_are_stable_and_mirror_the_contract_vocabulary() {
    // The regime labels are the GI4-1 frozen spellings (the S6 regime schema
    // — GI4 owns the `decode` label; no end-to-end number is mislabeled).
    assert_eq!(WireInvocationMode::Prefill.spelling(), "prefill");
    assert_eq!(WireInvocationMode::ScalarDecode.spelling(), "scalar_decode");
    assert_eq!(WireKvCacheDtype::F32.spelling(), "f32");
    assert_eq!(
        WireSessionObservationCadence::PerInvocation.spelling(),
        "per-invocation"
    );
    assert_eq!(
        WireSessionObservationCadence::PerSession.spelling(),
        "per-session"
    );
}

#[test]
fn kv_layout_round_trips_with_all_carried_facts_preserved() {
    let layout = WireKvCacheLayout {
        slots: 1,
        context_length: 8192,
        layer_count: 32,
        kv_head_count: 5,
        head_dim: 64,
        dtype: WireKvCacheDtype::F32,
        reserve_policy: WireKvReservePolicy { bytes: 0 },
    };
    let bytes = postcard::to_allocvec(&layout).expect("layout serializes");
    let decoded: WireKvCacheLayout = postcard::from_bytes(&bytes).expect("layout decodes");
    // Every carried fact survives the wire (the carriage is field-for-field).
    assert_eq!(decoded.slots, 1);
    assert_eq!(decoded.context_length, 8192);
    assert_eq!(decoded.layer_count, 32);
    assert_eq!(decoded.kv_head_count, 5);
    assert_eq!(decoded.head_dim, 64);
    assert_eq!(decoded.dtype, WireKvCacheDtype::F32);
    assert_eq!(decoded.reserve_policy, WireKvReservePolicy { bytes: 0 });
    // The dtype surface is closed: the wire carries exactly the declared f32
    // representation (a dtype change is a contract revision).
    assert!(matches!(decoded.dtype, WireKvCacheDtype::F32));
}

#[test]
fn kv_semantic_v2_round_trips_all_static_facts() {
    let semantic = WireKvCacheSemanticV2 {
        semantic_contract_version: super::WIRE_KV_CACHE_SEMANTIC_CONTRACT_VERSION,
        // These are separate fields even though the integrated route uses F32
        // for both sides of the cache.
        kv_dtype_k: WireKvCacheDtype::F32,
        kv_dtype_v: WireKvCacheDtype::F32,
        v_layout: WireKvCacheVLayout::Straight,
        attention_family: WireKvCacheAttentionFamily::Flash,
        query_head_count: 15,
        kv_head_count: 5,
        head_dim: 64,
        layer_count: 32,
        context_capacity: 8192,
        capacity_policy: WireKvCacheCapacityPolicy::Fixed,
        rope_dimension: 64,
        rope_frequency_base: 100_000.0,
        rope_frequency_scale: 1.0,
        rope_pairing: WireKvCacheRopePairing::RotateHalf,
        k_stored_post_rope: true,
    };

    let bytes = postcard::to_allocvec(&semantic).expect("semantic v2 serializes");
    let decoded: WireKvCacheSemanticV2 = postcard::from_bytes(&bytes).expect("semantic v2 decodes");
    assert_eq!(decoded, semantic);
    assert_eq!(decoded.semantic_contract_version, 2);
    assert_eq!(decoded.kv_dtype_k, WireKvCacheDtype::F32);
    assert_eq!(decoded.kv_dtype_v, WireKvCacheDtype::F32);
    assert_eq!(decoded.query_head_count % decoded.kv_head_count, 0);
    assert_eq!(decoded.rope_pairing.spelling(), "rotate_half");
    assert!(decoded.k_stored_post_rope);
}

#[test]
fn kv_semantic_v2_wire_has_no_runtime_fact_fields() {
    let semantic = WireKvCacheSemanticV2 {
        semantic_contract_version: super::WIRE_KV_CACHE_SEMANTIC_CONTRACT_VERSION,
        kv_dtype_k: WireKvCacheDtype::F32,
        kv_dtype_v: WireKvCacheDtype::F32,
        v_layout: WireKvCacheVLayout::Transposed,
        attention_family: WireKvCacheAttentionFamily::Classic,
        query_head_count: 8,
        kv_head_count: 8,
        head_dim: 64,
        layer_count: 1,
        context_capacity: 2048,
        capacity_policy: WireKvCacheCapacityPolicy::Fixed,
        rope_dimension: 64,
        rope_frequency_base: 100_000.0,
        rope_frequency_scale: 1.0,
        rope_pairing: WireKvCacheRopePairing::ConsecutivePair,
        k_stored_post_rope: true,
    };

    let value = serde_json::to_value(semantic).expect("semantic v2 JSON serializes");
    let object = value.as_object().expect("semantic v2 is an object");
    let mut keys: Vec<String> = object.keys().cloned().collect();
    keys.sort();
    assert_eq!(
        keys,
        vec![
            "attention_family",
            "capacity_policy",
            "context_capacity",
            "head_dim",
            "k_stored_post_rope",
            "kv_dtype_k",
            "kv_dtype_v",
            "kv_head_count",
            "layer_count",
            "query_head_count",
            "rope_dimension",
            "rope_frequency_base",
            "rope_frequency_scale",
            "rope_pairing",
            "semantic_contract_version",
            "v_layout",
        ]
    );
    assert_eq!(
        object["rope_pairing"],
        serde_json::json!("consecutive_pair")
    );
    assert!(!object.contains_key("cursor"));
    assert!(!object.contains_key("buffer_identity"));
    assert!(!object.contains_key("allocation"));
    assert!(!object.contains_key("view"));
    assert!(!object.contains_key("backend_binding"));
}

#[test]
fn session_input_slot_round_trips_with_its_cadence() {
    for cadence in [
        WireInputUpdateCadence::Resident,
        WireInputUpdateCadence::PerInvocation,
    ] {
        let input = WireSessionInput { slot: 7, cadence };
        let bytes = postcard::to_allocvec(&input).expect("input serializes");
        let decoded: WireSessionInput = postcard::from_bytes(&bytes).expect("input decodes");
        assert_eq!(decoded.slot, 7);
        assert_eq!(decoded.cadence, cadence);
    }
}

#[test]
#[cfg(feature = "kir")]
fn scatter_add_standalone_facts_round_trip_and_reject_invalid() {
    use super::{WireScatterAddFacts, WireScatterExtent};
    use radix_kir_lower::kernel_plan::{PlanDim, ScatterAddPlan};
    use radix_mir_core::MirScalarLayout;

    for extent in [PlanDim::Literal(0), PlanDim::Literal(3), PlanDim::Runtime] {
        let plan = ScatterAddPlan {
            id_count: extent,
            update_rows: extent,
            update_cols: PlanDim::Literal(5),
            result_rows: PlanDim::Runtime,
            result_cols: PlanDim::Literal(5),
            ids_layout: MirScalarLayout::U32,
            element_layout: MirScalarLayout::F32,
        };
        let facts = WireScatterAddFacts::from(plan);
        let bytes = postcard::to_allocvec(&facts).unwrap();
        let decoded: WireScatterAddFacts = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(ScatterAddPlan::try_from(decoded).unwrap(), plan);
        let text = serde_json::to_string(&facts).unwrap();
        let decoded: WireScatterAddFacts = serde_json::from_str(&text).unwrap();
        assert_eq!(ScatterAddPlan::try_from(decoded).unwrap(), plan);
    }

    let facts = WireScatterAddFacts {
        id_count: WireScatterExtent::Literal(3),
        update_rows: WireScatterExtent::Literal(3),
        update_cols: WireScatterExtent::Literal(5),
        result_rows: WireScatterExtent::Literal(11),
        result_cols: WireScatterExtent::Literal(5),
        ids_layout: MirScalarLayout::U32,
        element_layout: MirScalarLayout::F32,
    };
    for element_layout in [
        MirScalarLayout::F16,
        MirScalarLayout::Bf16,
        MirScalarLayout::F32,
        MirScalarLayout::F64,
    ] {
        assert!(
            ScatterAddPlan::try_from(WireScatterAddFacts {
                element_layout,
                ..facts
            })
            .is_ok()
        );
    }
    let mut object = serde_json::to_value(facts).unwrap();
    object
        .as_object_mut()
        .unwrap()
        .insert("unexpected".into(), true.into());
    assert!(serde_json::from_value::<WireScatterAddFacts>(object).is_err());
    assert!(
        ScatterAddPlan::try_from(WireScatterAddFacts {
            result_rows: WireScatterExtent::Literal(0),
            ..facts
        })
        .is_ok()
    );
    for invalid in [
        WireScatterAddFacts {
            update_rows: WireScatterExtent::Runtime,
            ..facts
        },
        WireScatterAddFacts {
            result_cols: WireScatterExtent::Literal(6),
            ..facts
        },
        WireScatterAddFacts {
            ids_layout: MirScalarLayout::I32,
            ..facts
        },
        WireScatterAddFacts {
            ids_layout: MirScalarLayout::F32,
            ..facts
        },
        WireScatterAddFacts {
            element_layout: MirScalarLayout::U32,
            ..facts
        },
    ] {
        assert!(ScatterAddPlan::try_from(invalid).is_err());
    }
}

#[test]
fn bound_distributed_plan_hash_spelling_contract_is_frozen() {
    use super::SHA256_IDENTITY_PREFIX;
    // MD2-B1 computes `bound_distributed_plan_hash` in the public faber crate over
    // the `BoundDistributedPlan` canonical bytes (the logical hash + binding
    // facts). H1 freezes the spelling: the same `sha256:<64-hex>` format as
    // A10 and the logical hash. Physical ids enter THIS bound-plan domain —
    // never A10 (naming contract §2).
    assert_eq!(SHA256_IDENTITY_PREFIX, "sha256:");

    // Representative bound-plan canonical bytes under the documented
    // contract: the spelling is a pure function of the bytes — identical
    // bytes → identical spelling, canonical 64-hex digest.
    let bound_canonical = b"bound-distributed-plan-canonical-bytes";
    let spelling = format!(
        "{SHA256_IDENTITY_PREFIX}{}",
        handroll::sha256_hex(bound_canonical)
    );
    assert_eq!(spelling.len(), SHA256_IDENTITY_PREFIX.len() + 64);
    assert!(
        spelling[SHA256_IDENTITY_PREFIX.len()..]
            .chars()
            .all(|c| c.is_ascii_hexdigit()),
        "bound-plan digest must be lowercase hex"
    );
    assert_eq!(
        spelling,
        format!(
            "{SHA256_IDENTITY_PREFIX}{}",
            handroll::sha256_hex(bound_canonical)
        )
    );
}
