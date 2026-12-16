//! Backend/class vocabulary tests: stable spellings, the class extension,
//! and fail-closed parsing of unknown spellings.

use crate::backend::{DeviceBackend, DeviceClass};

#[test]
fn backend_spellings_round_trip() {
    for backend in [
        DeviceBackend::Metal,
        DeviceBackend::Cuda,
        DeviceBackend::Amd,
    ] {
        assert_eq!(
            DeviceBackend::from_spelling(backend.spelling()),
            Some(backend)
        );
        assert_eq!(backend.to_string(), backend.spelling());
    }
    assert_eq!(DeviceBackend::Metal.spelling(), "metal");
    assert_eq!(DeviceBackend::Cuda.spelling(), "cuda");
    assert_eq!(DeviceBackend::Amd.spelling(), "amd");
    assert_eq!(DeviceBackend::from_spelling("cpu"), None);
    assert_eq!(DeviceBackend::from_spelling("metal-runtime"), None);
}

#[test]
fn device_class_extends_backend_with_cpu() {
    // Every backend is a class (From), and Cpu is the additional class.
    assert_eq!(
        DeviceClass::from(DeviceBackend::Metal),
        DeviceClass::Backend(DeviceBackend::Metal)
    );
    assert_eq!(DeviceClass::Cpu.backend(), None);
    assert_eq!(
        DeviceClass::Backend(DeviceBackend::Cuda).backend(),
        Some(DeviceBackend::Cuda)
    );

    // Spellings: the class surface is backend spellings + "cpu".
    assert_eq!(DeviceClass::Cpu.spelling(), "cpu");
    assert_eq!(
        DeviceClass::Backend(DeviceBackend::Metal).spelling(),
        "metal"
    );
    for spelling in ["cpu", "metal", "cuda", "amd"] {
        let class =
            DeviceClass::from_spelling(spelling).unwrap_or_else(|| panic!("{spelling} parses"));
        assert_eq!(class.spelling(), spelling);
        assert_eq!(class.to_string(), spelling);
    }
    assert_eq!(DeviceClass::from_spelling("sycl"), None);
}

#[test]
fn class_ordering_is_deterministic() {
    // Cpu sorts before the backend classes; a stable order keeps registry
    // candidate walks deterministic. AMD sorts last, so automatic selection (first healthy
    // class in this order) never prefers it over Metal or CUDA.
    let mut classes = [
        DeviceClass::Backend(DeviceBackend::Amd),
        DeviceClass::Backend(DeviceBackend::Cuda),
        DeviceClass::Cpu,
        DeviceClass::Backend(DeviceBackend::Metal),
    ];
    classes.sort();
    assert_eq!(
        classes,
        [
            DeviceClass::Cpu,
            DeviceClass::Backend(DeviceBackend::Metal),
            DeviceClass::Backend(DeviceBackend::Cuda),
            DeviceClass::Backend(DeviceBackend::Amd),
        ]
    );
}
