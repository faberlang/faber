use super::DeviceMode;

#[test]
fn canonical_compilation_modes_are_closed_and_stable() {
    for mode in [DeviceMode::Explicit, DeviceMode::Eligible] {
        let text = serde_json::to_string(&mode).expect("encode mode");
        assert_eq!(text, format!("\"{}\"", mode.as_str()));
        assert_eq!(
            serde_json::from_str::<DeviceMode>(&text).expect("decode mode"),
            mode
        );
    }
    assert!(serde_json::from_str::<DeviceMode>("\"automatic\"").is_err());
}
