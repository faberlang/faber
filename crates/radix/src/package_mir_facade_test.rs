#[test]
fn package_mir_facade_exposes_device_policy() {
    use crate::program::mir::{DeviceManifestConfig, DeviceSelection, MirPreparationTiming};

    let config = DeviceManifestConfig::default();
    assert!(config.selection.is_none());
    assert_eq!(
        DeviceSelection::from_spelling("cpu"),
        Some(DeviceSelection::Cpu)
    );
    assert!(DeviceSelection::from_spelling("CPU").is_none());
    let _: Option<MirPreparationTiming> = None;
}
