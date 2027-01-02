use super::{scalar_shape_supported, supported_target};

#[test]
fn only_metal_targets_are_supported() {
    assert!(supported_target("metal"));
    assert!(supported_target("metal4"));
    assert!(!supported_target("cuda"));
    assert!(!supported_target("metal5"));
}

#[test]
fn scalar_shape_accepts_only_scalar_encodings() {
    assert!(scalar_shape_supported(&[]));
    assert!(scalar_shape_supported(&[1]));
    assert!(!scalar_shape_supported(&[0]));
    assert!(!scalar_shape_supported(&[2]));
    assert!(!scalar_shape_supported(&[1, 1]));
}
