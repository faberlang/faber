use super::*;

#[test]
fn builtins_have_distinct_ids_and_documented_facts() {
    let all = Target::builtins();
    let mut ids: Vec<_> = all.iter().map(|t| t.id.0.clone()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 6);
    let metal = Target::metal();
    assert!(!metal.supports(Feature::Matmul2d));
    let metal4 = Target::metal4();
    assert_eq!(metal4.kind, TargetKind::Metal);
    assert!(metal4.supports(Feature::Matmul2d));
    assert_eq!(
        (
            metal4.subgroup_width,
            metal4.max_workgroup,
            metal4.shared_bytes
        ),
        (
            metal.subgroup_width,
            metal.max_workgroup,
            metal.shared_bytes
        )
    );
    assert_eq!(
        (
            metal.subgroup_width,
            metal.max_workgroup,
            metal.shared_bytes
        ),
        (32, 1024, 32 * 1024)
    );
    let nv = Target::nvptx_sm80();
    assert_eq!(
        (nv.subgroup_width, nv.max_workgroup, nv.shared_bytes),
        (32, 1024, 48 * 1024)
    );
    let amd = Target::amdgcn_gfx942();
    assert_eq!(
        (amd.subgroup_width, amd.max_workgroup, amd.shared_bytes),
        (64, 1024, 64 * 1024)
    );
    let wgsl = Target::wgsl();
    assert_eq!(
        (
            wgsl.max_workgroup,
            wgsl.shared_bytes,
            wgsl.uniform_control_required
        ),
        (256, 16 * 1024, true)
    );
    assert_eq!(Target::cranelift().subgroup_width, 1);
    for target in &all {
        assert_eq!(target.fill.grid_partial_cap, 1024);
        assert_eq!(target.fill.gemv_rows_per_workgroup, 8);
        assert!(Target::builtin(&target.id).is_some());
    }
}

#[test]
fn fragment_tables_follow_the_design() {
    let f32_at = |target: &Target, tier| {
        target
            .fragment(ScalarType::F32, tier)
            .map(|e| (e.shape, e.precision))
    };
    let metal = Target::metal();
    for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
        assert_eq!(
            f32_at(&metal, tier),
            Some((FragShape { m: 8, n: 8, k: 8 }, FragPrecision::Exact))
        );
    }
    let amd = Target::amdgcn_gfx942();
    assert_eq!(
        f32_at(&amd, KernelTier::Default),
        Some((FragShape { m: 16, n: 16, k: 4 }, FragPrecision::Exact))
    );
    assert_eq!(
        f32_at(&amd, KernelTier::Relaxed),
        Some((FragShape { m: 16, n: 16, k: 8 }, FragPrecision::Xf32))
    );
    assert_eq!(
        f32_at(&amd, KernelTier::Unsafe),
        Some((FragShape { m: 16, n: 16, k: 8 }, FragPrecision::Xf32))
    );
    let nv = Target::nvptx_sm80();
    assert_eq!(f32_at(&nv, KernelTier::Default), None);
    assert_eq!(
        f32_at(&nv, KernelTier::Relaxed).map(|(_, p)| p),
        Some(FragPrecision::Tf32)
    );
    for target in [Target::wgsl(), Target::cranelift()] {
        assert_eq!(target.fragments, Vec::new());
        assert_eq!(f32_at(&target, KernelTier::Unsafe), None);
    }
}

#[test]
fn metal_emitter_protocol_target_descriptor_matches_target_metal() {
    let protocol_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../emitters/metal/src/protocol.fab");
    let source = std::fs::read_to_string(&protocol_path)
        .expect("emitters/metal/src/protocol.fab must exist");
    let fn_start = source
        .find("fn target_descriptor_json()")
        .expect("target_descriptor_json() missing from emitters/metal/src/protocol.fab");
    let rest = &source[fn_start..];
    let open = rest
        .find('«')
        .expect("opening guillemet missing in target_descriptor_json()");
    let after_open = &rest[open + '«'.len_utf8()..];
    let close = after_open
        .find('»')
        .expect("closing guillemet missing in target_descriptor_json()");
    let emitter_json = &after_open[..close];

    let emitter_val: serde_json::Value =
        serde_json::from_str(emitter_json).expect("target_descriptor_json() must be valid JSON");
    let compiler_json =
        crate::target_codec::encode_target(&Target::metal()).expect("Target::metal() must encode");
    let compiler_val: serde_json::Value = serde_json::from_str(&compiler_json)
        .expect("encode_target(&Target::metal()) must be valid JSON");
    assert_eq!(
        emitter_val, compiler_val,
        "emitters/metal/src/protocol.fab target_descriptor_json() drifted from radix_kir::Target::metal()"
    );
    let decoded = crate::target_codec::decode_target(emitter_json)
        .expect("target_descriptor_json() must decode");
    assert_eq!(decoded, Target::metal());
}
