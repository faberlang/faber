use super::*;
use radix_mir_fmir::schema::{
    EXECUTOR_PLAN_V2_VERSION, ExecutorPlanAdmissionError, FmirExecutorPlanSectionV2,
    FmirSessionSectionV2, LEGACY_SESSION_SECTION_VERSION, WIRE_KV_CACHE_SEMANTIC_CONTRACT_VERSION,
    WIRE_SESSION_SECTION_VERSION, WireAllocationFact, WireAllocationIdentity, WireBindDescriptor,
    WireBinding, WireBufferLifetime, WireBufferRole, WireExecutorPlan, WireExecutorPlanSource,
    WireExecutorPlanV2, WireInitializationPolicy, WireInvocationMode, WireKvCacheAttentionFamily,
    WireKvCacheCapacityPolicy, WireKvCacheDtype, WireKvCacheRopePairing, WireKvCacheSemanticV2,
    WireKvCacheVLayout, WireLaunchBinding, WireLogicalSignature, WirePlanProvenance,
    WireRuntimeSource, WireSessionObservationCadence, WireStorageLayout, WireViewFact,
    admit_executor_plan_section_v2_with_version,
};

const KERNEL_COUNT: usize = 1;

fn semantic_v2() -> WireKvCacheSemanticV2 {
    WireKvCacheSemanticV2 {
        semantic_contract_version: WIRE_KV_CACHE_SEMANTIC_CONTRACT_VERSION,
        kv_dtype_k: WireKvCacheDtype::F32,
        kv_dtype_v: WireKvCacheDtype::F32,
        v_layout: WireKvCacheVLayout::Straight,
        attention_family: WireKvCacheAttentionFamily::Flash,
        query_head_count: 16,
        kv_head_count: 4,
        head_dim: 64,
        layer_count: 32,
        context_capacity: 8192,
        capacity_policy: WireKvCacheCapacityPolicy::Fixed,
        rope_dimension: 64,
        rope_frequency_base: 100_000.0,
        rope_frequency_scale: 1.0,
        rope_pairing: WireKvCacheRopePairing::RotateHalf,
        k_stored_post_rope: true,
    }
}

fn session_v2(semantic: WireKvCacheSemanticV2) -> FmirSessionSectionV2 {
    FmirSessionSectionV2::from_semantic(
        Vec::new(),
        vec![
            WireInvocationMode::Prefill,
            WireInvocationMode::ScalarDecode,
        ],
        WireSessionObservationCadence::PerInvocation,
        semantic,
    )
}

fn runtime_v2() -> FmirExecutorPlanSectionV2 {
    FmirExecutorPlanSectionV2::from_runtime_bindings(WireExecutorPlanV2 {
        abi_version: EXECUTOR_PLAN_V2_VERSION,
        selections: vec![WireExecutorPlan {
            kernel_index: 0,
            library_entry: Some("kv_append".to_owned()),
            logical_signature: WireLogicalSignature {
                operation: "kv_append".to_owned(),
                inputs: vec!["k".to_owned()],
                outputs: vec!["cache_k".to_owned()],
            },
            primary_bind: WireBindDescriptor {
                dims: vec![2, 4],
                strides: vec![4, 1],
                layout: "strided".to_owned(),
                grid: [1, 1, 1],
            },
            binds: Vec::new(),
            uniforms: Vec::new(),
            offsets: Vec::new(),
            workspace: None,
            backend_requirements: Vec::new(),
            provenance: WirePlanProvenance {
                pass: "kv-cache-plan".to_owned(),
                revision: 2,
                source_nodes: vec![17],
            },
        }],
        allocations: vec![WireAllocationFact {
            buffer: WireAllocationIdentity {
                id: 7,
                name: "cache_k".to_owned(),
                role: WireBufferRole::InOut,
                storage: WireStorageLayout::DeviceHandle,
                lifetime: WireBufferLifetime::PerProgram,
            },
            dtype: "F32".to_owned(),
            capacity_bytes: 4096,
            lifetime: WireBufferLifetime::PerProgram,
            initialization: WireInitializationPolicy::ZeroFill,
        }],
        views: vec![WireViewFact {
            allocation: 7,
            logical_dims: vec![2, 4],
            strides: vec![4, 1],
            static_base: 0,
            maximum_span: 32,
        }],
        launch_bindings: vec![WireLaunchBinding {
            kernel_index: 0,
            handle: 7,
            binding: WireBinding {
                group: 0,
                binding: 3,
            },
            byte_offset: 0,
            view_span: 32,
            runtime_source: WireExecutorPlanSource::Runtime {
                source: WireRuntimeSource::Position,
            },
        }],
    })
}

/// Portable Radix semantic matrix applied to the decoded carrier fields.
fn semantic_matrix_ok(semantic: &WireKvCacheSemanticV2) -> bool {
    semantic.semantic_contract_version == WIRE_KV_CACHE_SEMANTIC_CONTRACT_VERSION
        && matches!(semantic.kv_dtype_k, WireKvCacheDtype::F32)
        && matches!(semantic.kv_dtype_v, WireKvCacheDtype::F32)
        && semantic.query_head_count > 0
        && semantic.kv_head_count > 0
        && semantic.head_dim > 0
        && semantic.layer_count > 0
        && semantic.context_capacity > 0
        && semantic
            .query_head_count
            .is_multiple_of(semantic.kv_head_count)
        && semantic.rope_dimension > 0
        && semantic.rope_dimension.is_multiple_of(2)
        && semantic.rope_dimension <= semantic.head_dim
        && semantic.rope_frequency_base.is_finite()
        && semantic.rope_frequency_base > 0.0
        && semantic.rope_frequency_scale.is_finite()
        && semantic.rope_frequency_scale > 0.0
        && matches!(semantic.capacity_policy, WireKvCacheCapacityPolicy::Fixed)
        && semantic.k_stored_post_rope
}

fn faber_accepts(
    session: &FmirSessionSectionV2,
    runtime: &FmirExecutorPlanSectionV2,
) -> Result<(), Vec<Diagnostic>> {
    admit_kv_cache_v2_sections(session, runtime, KERNEL_COUNT)
}

fn radix_accepts(
    session: &FmirSessionSectionV2,
    runtime: &FmirExecutorPlanSectionV2,
) -> Result<(), String> {
    if !session.has_supported_version() {
        return Err(format!(
            "unsupported session-section version {}; expected {}",
            session.v, WIRE_SESSION_SECTION_VERSION
        ));
    }
    if !semantic_matrix_ok(&session.semantic) {
        return Err("portable semantic matrix rejected the decoded carrier".to_owned());
    }
    admit_executor_plan_section_v2_with_version(runtime.v, &runtime.runtime_bindings, KERNEL_COUNT)
        .map_err(|error| match error {
            ExecutorPlanAdmissionError::UnsupportedSectionVersion { actual, expected } => {
                format!("unsupported executor-plan section version {actual}; expected {expected}")
            }
            other => other.to_string(),
        })
}

fn assert_layers_agree(
    session: &FmirSessionSectionV2,
    runtime: &FmirExecutorPlanSectionV2,
    expect_ok: bool,
    expect_issue: Option<&str>,
) {
    let faber = faber_accepts(session, runtime);
    let radix = radix_accepts(session, runtime);
    assert_eq!(
        faber.is_ok(),
        radix.is_ok(),
        "Faber and portable Radix disagreed: faber={faber:?} radix={radix:?}"
    );
    assert_eq!(
        faber.is_ok(),
        expect_ok,
        "unexpected verdict: faber={faber:?} radix={radix:?}"
    );
    if let Some(issue) = expect_issue {
        let faber_err = faber.expect_err("expected Faber rejection");
        assert!(
            faber_err
                .iter()
                .any(|diagnostic| diagnostic.issue() == Some(issue)),
            "Faber diagnostic must carry issue `{issue}`, got: {faber_err:?}"
        );
    }
}

#[test]
fn valid_v2_pair_round_trips_and_admits_on_both_layers() {
    let session = session_v2(semantic_v2());
    let runtime = runtime_v2();
    assert_layers_agree(&session, &runtime, true, None);

    let session_bytes = encode_session_section_v2(&session).expect("session serializes");
    let decoded_session =
        decode_session_section_v2(&session_bytes).expect("session decodes on the Faber wire");
    assert_eq!(decoded_session, session);

    let runtime_bytes = encode_executor_plan_section_v2(&runtime).expect("runtime serializes");
    let decoded_runtime =
        decode_executor_plan_section_v2(&runtime_bytes).expect("runtime decodes on the Faber wire");
    assert_eq!(decoded_runtime, runtime);
    assert_layers_agree(&decoded_session, &decoded_runtime, true, None);
}

#[test]
fn gqa_that_does_not_divide_is_rejected_by_both_layers() {
    let mut semantic = semantic_v2();
    semantic.query_head_count = 15;
    semantic.kv_head_count = 4;
    assert_ne!(semantic.query_head_count % semantic.kv_head_count, 0);
    assert_layers_agree(
        &session_v2(semantic),
        &runtime_v2(),
        false,
        Some("E_DEVICE_SESSION_SECTION"),
    );
}

#[test]
fn zero_capacity_is_rejected_by_both_layers() {
    let mut semantic = semantic_v2();
    semantic.context_capacity = 0;
    assert_layers_agree(
        &session_v2(semantic),
        &runtime_v2(),
        false,
        Some("E_DEVICE_SESSION_SECTION"),
    );
}

#[test]
fn rope_facts_out_of_bounds_are_rejected_by_both_layers() {
    let mut semantic = semantic_v2();
    semantic.rope_dimension = 66;
    assert_layers_agree(
        &session_v2(semantic),
        &runtime_v2(),
        false,
        Some("E_DEVICE_SESSION_SECTION"),
    );
}

#[test]
fn unknown_runtime_source_is_rejected_by_both_layers() {
    let mut runtime = runtime_v2();
    runtime.runtime_bindings.launch_bindings[0].runtime_source = WireExecutorPlanSource::Runtime {
        source: WireRuntimeSource::Unknown("future_cursor".to_owned()),
    };
    assert_layers_agree(
        &session_v2(semantic_v2()),
        &runtime,
        false,
        Some("E_DEVICE_SESSION_SECTION"),
    );
}

#[test]
fn session_section_version_skew_is_rejected_by_both_layers() {
    let mut session = session_v2(semantic_v2());
    session.v = LEGACY_SESSION_SECTION_VERSION;
    assert!(!session.has_supported_version());
    assert_layers_agree(
        &session,
        &runtime_v2(),
        false,
        Some("E_DEVICE_SESSION_SECTION"),
    );
}

#[test]
fn executor_plan_section_version_skew_is_rejected_by_both_layers() {
    let mut runtime = runtime_v2();
    runtime.v = 1;
    assert!(!runtime.has_supported_version());
    assert_layers_agree(
        &session_v2(semantic_v2()),
        &runtime,
        false,
        Some("E_DEVICE_SESSION_SECTION"),
    );
}

#[test]
fn missing_kv_dtype_facts_fail_closed_on_both_decode_layers() {
    let mut value = serde_json::to_value(semantic_v2()).expect("semantic JSON serializes");
    let object = value.as_object_mut().expect("semantic JSON is an object");
    assert!(object.remove("kv_dtype_k").is_some());
    assert!(object.remove("kv_dtype_v").is_some());

    let radix: Result<WireKvCacheSemanticV2, _> = serde_json::from_value(value.clone());
    assert!(
        radix.is_err(),
        "portable Radix carrier must reject missing K/V dtype facts"
    );

    let mut session_value =
        serde_json::to_value(session_v2(semantic_v2())).expect("session JSON serializes");
    session_value["semantic"] = value;
    let faber: Result<FmirSessionSectionV2, _> = serde_json::from_value(session_value);
    assert!(
        faber.is_err(),
        "Faber wire must reject a session carrier whose K/V dtype facts are missing"
    );
}

/// Encode a v2 session-section carrier as owned postcard bytes for boundary tests.
///
/// Serialization does not validate the section version or semantic facts; run
/// `admit_kv_cache_v2_sections` separately before relying on the decoded content.
///
/// # Errors
/// Returns `E_DEVICE_SESSION_SECTION` diagnostics when postcard serialization fails.
#[cfg(test)]
pub(crate) fn encode_session_section_v2(
    section: &FmirSessionSectionV2,
) -> Result<Vec<u8>, Vec<Diagnostic>> {
    postcard::to_allocvec(section).map_err(|error| {
        kv_cache_v2_invalid(format!("session v2 section failed to serialize: {error}"))
    })
}

/// Decode test postcard bytes into a v2 session-section carrier without admitting it.
///
/// # Errors
/// Returns `E_DEVICE_SESSION_SECTION` diagnostics when postcard cannot decode the carrier.
/// Successful decoding alone does not establish a supported version or valid semantic fields.
#[cfg(test)]
pub(crate) fn decode_session_section_v2(
    bytes: &[u8],
) -> Result<FmirSessionSectionV2, Vec<Diagnostic>> {
    postcard::from_bytes(bytes).map_err(|error| {
        kv_cache_v2_invalid(format!("session v2 section failed to decode: {error}"))
    })
}

/// Encode a v2 executor-plan carrier as owned postcard bytes for boundary tests.
///
/// No version, selection, allocation, or runtime-source validation occurs during encoding.
///
/// # Errors
/// Returns `E_DEVICE_SESSION_SECTION` diagnostics when postcard serialization fails.
#[cfg(test)]
pub(crate) fn encode_executor_plan_section_v2(
    section: &FmirExecutorPlanSectionV2,
) -> Result<Vec<u8>, Vec<Diagnostic>> {
    postcard::to_allocvec(section).map_err(|error| {
        kv_cache_v2_invalid(format!(
            "executor-plan v2 section failed to serialize: {error}"
        ))
    })
}

/// Decode test postcard bytes into a v2 executor-plan carrier without admitting it.
///
/// # Errors
/// Returns `E_DEVICE_SESSION_SECTION` diagnostics for postcard decode failures. Admission
/// against a program's kernel count is a separate operation after successful decoding.
#[cfg(test)]
pub(crate) fn decode_executor_plan_section_v2(
    bytes: &[u8],
) -> Result<FmirExecutorPlanSectionV2, Vec<Diagnostic>> {
    postcard::from_bytes(bytes).map_err(|error| {
        kv_cache_v2_invalid(format!(
            "executor-plan v2 section failed to decode: {error}"
        ))
    })
}

/// Check a v2 session/executor-plan pair in boundary tests, without executing kernels.
///
/// Checks the session version first, then static KV-cache semantics, then delegates runtime
/// binding admission to the portable schema helper using the supplied program kernel count.
/// These are separate carriers; successful postcard decoding is not a substitute for the checks.
///
/// # Errors
/// Stops at the first failing stage with `E_DEVICE_SESSION_SECTION` diagnostics: unsupported
/// versions, rejected static facts, or runtime-source, selection, dtype, and span-arithmetic
/// failures from executor-plan admission. Inputs are not mutated.
#[cfg(test)]
pub(crate) fn admit_kv_cache_v2_sections(
    session: &FmirSessionSectionV2,
    runtime: &FmirExecutorPlanSectionV2,
    kernel_count: usize,
) -> Result<(), Vec<Diagnostic>> {
    if !session.has_supported_version() {
        return Err(vec![
            Diagnostic::error(format!(
                "unsupported session-section version {}; expected {}",
                session.v, WIRE_SESSION_SECTION_VERSION
            ))
            .with_arg("issue", "E_DEVICE_SESSION_SECTION")
            .with_arg("session_version", session.v.to_string()),
        ]);
    }
    admit_kv_cache_semantic_v2(&session.semantic)?;
    admit_executor_plan_section_v2_with_version(runtime.v, &runtime.runtime_bindings, kernel_count)
        .map_err(kv_cache_v2_runtime_diag)
}

/// Check the static KV-cache facts used by the test admission path.
///
/// Requires the current semantic contract, f32 K/V storage, positive counts, an integral
/// query-to-KV head ratio, fixed capacity, finite positive RoPE base/scale, and a positive
/// rotated dimension within one head. Typed pairings require an even dimension, and cached K
/// must already be rotated. These field checks do not prove correspondence with MIR bodies.
#[cfg(test)]
fn admit_kv_cache_semantic_v2(semantic: &WireKvCacheSemanticV2) -> Result<(), Vec<Diagnostic>> {
    if semantic.semantic_contract_version != WIRE_KV_CACHE_SEMANTIC_CONTRACT_VERSION {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic contract version {} is unsupported; expected {}",
            semantic.semantic_contract_version, WIRE_KV_CACHE_SEMANTIC_CONTRACT_VERSION
        )));
    }
    if !matches!(semantic.kv_dtype_k, WireKvCacheDtype::F32)
        || !matches!(semantic.kv_dtype_v, WireKvCacheDtype::F32)
    {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic record carries K dtype {} and V dtype {}; both distinct dtype facts must be present on the closed f32 surface",
            semantic.kv_dtype_k.spelling(),
            semantic.kv_dtype_v.spelling()
        )));
    }
    for (name, value) in [
        ("query_head_count", semantic.query_head_count),
        ("kv_head_count", semantic.kv_head_count),
        ("head_dim", semantic.head_dim),
        ("layer_count", semantic.layer_count),
        ("context_capacity", semantic.context_capacity),
    ] {
        if value == 0 {
            return Err(kv_cache_v2_invalid(format!(
                "KV semantic record declares `{name}` 0; {name} must be positive"
            )));
        }
    }
    if !semantic
        .query_head_count
        .is_multiple_of(semantic.kv_head_count)
    {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic record declares query_head_count {} not divisible by kv_head_count {}; GQA requires an integral query-to-KV head ratio",
            semantic.query_head_count, semantic.kv_head_count
        )));
    }
    if !matches!(semantic.capacity_policy, WireKvCacheCapacityPolicy::Fixed) {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic record declares capacity policy {}; only fixed-capacity caches are admitted",
            semantic.capacity_policy.spelling()
        )));
    }
    if !semantic.rope_frequency_base.is_finite() || semantic.rope_frequency_base <= 0.0 {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic record declares RoPE frequency base {}; it must be finite and positive",
            semantic.rope_frequency_base
        )));
    }
    if !semantic.rope_frequency_scale.is_finite() || semantic.rope_frequency_scale <= 0.0 {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic record declares RoPE frequency scale {}; it must be finite and positive",
            semantic.rope_frequency_scale
        )));
    }
    if semantic.rope_dimension == 0 {
        return Err(kv_cache_v2_invalid(
            "KV semantic record declares `rope_dimension` 0; the rotated dimension must be positive",
        ));
    }
    if semantic.rope_dimension > semantic.head_dim {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic record declares rope_dimension {} larger than head_dim {}; RoPE cannot address dimensions outside one head",
            semantic.rope_dimension, semantic.head_dim
        )));
    }
    if matches!(
        semantic.rope_pairing,
        WireKvCacheRopePairing::ConsecutivePair | WireKvCacheRopePairing::RotateHalf
    ) && !semantic.rope_dimension.is_multiple_of(2)
    {
        return Err(kv_cache_v2_invalid(format!(
            "KV semantic record declares rope_dimension {} with {} pairing; the typed pairing requires an even rotated dimension",
            semantic.rope_dimension,
            semantic.rope_pairing.spelling()
        )));
    }
    if !semantic.k_stored_post_rope {
        return Err(kv_cache_v2_invalid(
            "KV semantic record declares cached K before RoPE; the contract requires K stored after RoPE",
        ));
    }
    Ok(())
}

/// Preserve the runtime admission detail under the package session-section issue.
#[cfg(test)]
fn kv_cache_v2_runtime_diag(error: ExecutorPlanAdmissionError) -> Vec<Diagnostic> {
    let message = match error {
        ExecutorPlanAdmissionError::UnsupportedSectionVersion { actual, expected } => {
            format!("unsupported executor-plan section version {actual}; expected {expected}")
        }
        other => other.to_string(),
    };
    vec![
        Diagnostic::error(format!("session section: {message}"))
            .with_arg("issue", "E_DEVICE_SESSION_SECTION"),
    ]
}

/// Wrap a static semantic or codec failure in the same session-section diagnostic shape.
#[cfg(test)]
fn kv_cache_v2_invalid(detail: impl Into<String>) -> Vec<Diagnostic> {
    vec![
        Diagnostic::error(format!("session section: {}", detail.into()))
            .with_arg("issue", "E_DEVICE_SESSION_SECTION"),
    ]
}
