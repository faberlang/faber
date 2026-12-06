use radix_kir_lower::device_semantics::DeviceEffectBoundaryKind;

#[test]
fn device_effect_legacy_tags() {
    for (kind, tag, spelling) in [
        (DeviceEffectBoundaryKind::Ad, "Ad", "ad"),
        (DeviceEffectBoundaryKind::Channel, "Sermo", "sermo"),
        (
            DeviceEffectBoundaryKind::Cancellation,
            "Cancellation",
            "cancellation",
        ),
        (
            DeviceEffectBoundaryKind::UnresolvedHostEffect,
            "UnresolvedHostEffect",
            "unresolved-host-effect",
        ),
    ] {
        let json = format!("\"{tag}\"");
        assert_eq!(serde_json::to_string(&kind).unwrap(), json);
        assert_eq!(
            serde_json::from_str::<DeviceEffectBoundaryKind>(&json).unwrap(),
            kind
        );
        assert_eq!(kind.spelling(), spelling);
    }
}
