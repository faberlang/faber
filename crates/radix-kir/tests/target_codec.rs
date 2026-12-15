use radix_kir::capability::Feature;
use radix_kir::fragment::FragPrecision;
use radix_kir::target::{Target, accelerate_routines};
use radix_kir::target_codec::{
    NVIDIA_TF32_ALIAS, NVIDIA_TF32_WIRE, SIGNED_4BIT_ALIAS, SIGNED_4BIT_WIRE, TargetCodecError,
    UNSIGNED_4BIT_ALIAS, UNSIGNED_4BIT_WIRE, decode_target, encode_target,
};

#[test]
fn target_codec_roundtrip_complete_and_deterministic() {
    for mut target in Target::builtins() {
        target.routines = accelerate_routines();
        let text = encode_target(&target).unwrap();
        assert_eq!(text, encode_target(&target).unwrap());
        assert_eq!(decode_target(&text).unwrap(), target);
        assert_eq!(encode_target(&decode_target(&text).unwrap()).unwrap(), text);
        assert!(text.contains("\"schema\":1"));
        assert!(text.contains("\"provider\":\"accelerate\""));
    }
}

#[test]
fn target_codec_rejects_invalid_and_unsupported() {
    let mut target = Target::nvptx_sm80();
    let valid = encode_target(&target).unwrap();
    let mut json: serde_json::Value = serde_json::from_str(&valid).unwrap();
    json["schema"] = 2.into();
    assert_eq!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::UnsupportedSchema(2))
    );
    json["schema"] = 1.into();
    json["features"][0] = "not-a-feature".into();
    assert!(matches!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::UnknownTag {
            field: "feature",
            ..
        })
    ));
    let mut json: serde_json::Value = serde_json::from_str(&valid).unwrap();
    json["fragments"][0]["shape"]["m"] = 0.into();
    assert_eq!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::Invalid("fragment"))
    );
    target.fragments[0].shape.m = 0;
    assert_eq!(
        encode_target(&target),
        Err(TargetCodecError::Invalid("fragment"))
    );
    let mut json: serde_json::Value = serde_json::from_str(&valid).unwrap();
    json["extra"] = true.into();
    assert!(matches!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::Malformed(_))
    ));
    assert!(matches!(
        decode_target("{"),
        Err(TargetCodecError::Malformed(_))
    ));

    let mut target = Target::nvptx_sm80();
    target.subgroup_width = 0;
    assert_eq!(
        encode_target(&target),
        Err(TargetCodecError::Invalid("launch limits"))
    );
    let mut json: serde_json::Value = serde_json::from_str(&valid).unwrap();
    json["subgroup_width"] = 0.into();
    assert_eq!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::Invalid("launch limits"))
    );
}

#[test]
fn target_codec_requires_complete_fields_and_preserves_order() {
    let mut target = Target::nvptx_sm80();
    target.id.0 = "custom \"device\"\nα".into();
    target.fragments.reverse();
    target.features.reverse();
    target.routines = accelerate_routines();
    target.routines[0].min_work = u64::MAX;
    target.max_private_bytes = Some(u64::MAX);
    let text = encode_target(&target).unwrap();
    assert_eq!(decode_target(&text).unwrap(), target);
    let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
    json.as_object_mut().unwrap().remove("shared_banks");
    assert!(matches!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::Malformed(_))
    ));
    let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
    json.as_object_mut().unwrap().remove("max_private_bytes");
    assert!(matches!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::Malformed(_))
    ));
    let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
    json["kind"] = "amdgcn-future".into();
    assert!(matches!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::UnknownTag { field: "kind", .. })
    ));
}

#[test]
fn target_codec_canonical_wire_and_fragment_refusals() {
    let mut target = Target::wgsl();
    target.features.clear();
    let expected = concat!(
        "{\"schema\":1,\"id\":\"wgsl\",\"kind\":\"wgsl\",\"subgroup_width\":1,",
        "\"max_workgroup\":256,\"max_grid\":[65535,65535,65535],\"shared_bytes\":16384,",
        "\"shared_banks\":null,\"shared_pad\":0,\"vector_width_bytes\":16,",
        "\"vector_align\":\"natural\",\"uniform_control_required\":true,\"fragments\":[],",
        "\"routines\":[],\"math_library\":\"wgsl-builtins\",",
        "\"fill\":{\"grid_partial_cap\":1024,\"gemv_rows_per_workgroup\":8},",
        "\"max_private_bytes\":null,\"features\":[]}"
    );
    assert_eq!(encode_target(&target).unwrap(), expected);
    assert_eq!(decode_target(expected).unwrap(), target);

    let mut nv = Target::nvptx_sm80();
    nv.fragments[0].tier = radix_syntax::KernelTier::Default;
    assert_eq!(
        encode_target(&nv),
        Err(TargetCodecError::Invalid("fragment"))
    );
    let mut json: serde_json::Value =
        serde_json::from_str(&encode_target(&Target::nvptx_sm80()).unwrap()).unwrap();
    json["fragments"][0]["tier"] = "default".into();
    assert_eq!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::Invalid("fragment"))
    );
    nv = Target::nvptx_sm80();
    nv.fragments[1].bits = 3;
    assert_eq!(
        encode_target(&nv),
        Err(TargetCodecError::Invalid("fragment"))
    );
}

#[test]
fn nvptx_keeps_tf32_and_four_bit_spellings_and_accepts_aliases() {
    let nv = Target::nvptx_sm80();
    let text = encode_target(&nv).unwrap();
    let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let fragments = json["fragments"].as_array().unwrap();
    let tf32 = fragments
        .iter()
        .find(|row| row["precision"] == NVIDIA_TF32_WIRE)
        .expect("emitted NVIDIA tf32 tag");
    assert_eq!(tf32["elem"], "f32");
    assert_ne!(NVIDIA_TF32_WIRE, NVIDIA_TF32_ALIAS);
    let four_bit: Vec<_> = fragments.iter().filter(|row| row["bits"] == 4).collect();
    assert!(four_bit.iter().any(|row| row["elem"] == SIGNED_4BIT_WIRE));
    assert!(four_bit.iter().any(|row| row["elem"] == UNSIGNED_4BIT_WIRE));
    assert!(nv.fragments.iter().any(|row| {
        row.precision == FragPrecision::Tf32 && row.elem == radix_kir::types::ScalarType::F32
    }));

    for row in json["fragments"].as_array_mut().unwrap() {
        if row["precision"] == NVIDIA_TF32_WIRE {
            row["precision"] = NVIDIA_TF32_ALIAS.into();
        }
        if row["bits"] == 4 && row["elem"] == SIGNED_4BIT_WIRE {
            row["elem"] = SIGNED_4BIT_ALIAS.into();
        }
        if row["bits"] == 4 && row["elem"] == UNSIGNED_4BIT_WIRE {
            row["elem"] = UNSIGNED_4BIT_ALIAS.into();
        }
    }
    assert_eq!(decode_target(&json.to_string()).unwrap(), nv);

    let mut bad = json.clone();
    bad["fragments"][0]["elem"] = SIGNED_4BIT_ALIAS.into();
    bad["fragments"][0]["bits"] = 8.into();
    assert_eq!(
        decode_target(&bad.to_string()),
        Err(TargetCodecError::Invalid("fragment"))
    );
}

#[test]
fn target_codec_rejects_duplicate_features() {
    let mut target = Target::wgsl();
    let feature = target.features[0];
    target.features.push(feature);
    assert_eq!(
        encode_target(&target),
        Err(TargetCodecError::Invalid("duplicate feature"))
    );

    // A repeat that is not adjacent is still a duplicate.
    let mut target = Target::wgsl();
    target.features = vec![Feature::Dot, Feature::SharedMemory, Feature::Dot];
    assert_eq!(
        encode_target(&target),
        Err(TargetCodecError::Invalid("duplicate feature"))
    );

    let mut json: serde_json::Value =
        serde_json::from_str(&encode_target(&Target::wgsl()).unwrap()).unwrap();
    json["features"] = serde_json::json!(["dot", "shared-memory", "dot"]);
    assert_eq!(
        decode_target(&json.to_string()),
        Err(TargetCodecError::Invalid("duplicate feature"))
    );
}

#[test]
fn target_codec_all_feature_tags_match_capability_names() {
    let mut target = Target::cranelift();
    target.features = vec![
        Feature::SharedMemory,
        Feature::WorkgroupBarrier,
        Feature::SubgroupFold,
        Feature::SubgroupBroadcast,
        Feature::SubgroupShuffle,
        Feature::AtomicWorkgroup,
        Feature::AtomicDevice,
        Feature::TileMma,
        Feature::Matmul2d,
        Feature::Dot,
        Feature::IntDot,
        Feature::FloatFromBits,
        Feature::FloatToBits,
        Feature::MulHi,
        Feature::Decimal128,
        Feature::Packed,
        Feature::Float64,
        Feature::Int64,
        Feature::WideIntegerCarrier,
        Feature::WideUnsignedCarrier,
        Feature::Scan,
    ];
    let text = encode_target(&target).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let tags: Vec<_> = json["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(
        tags,
        target.features.iter().map(|f| f.name()).collect::<Vec<_>>()
    );
    assert_eq!(decode_target(&text).unwrap(), target);
}
