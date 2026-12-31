//! Empty-extent quantized matmul KIR build validation (paired with `launch_geometry_test`).

use radix_mir::abi::PackedStorageLayout;

#[test]
fn empty_quantized_matmul_builds_valid_kir() {
    for (m, k, n) in [(0, 32, 4), (2, 32, 0), (2, 0, 4)] {
        let spec = crate::quantized::QuantizedSpec {
            name: "empty_quantized".into(),
            layout: PackedStorageLayout::Q8_0,
            m,
            k,
            n,
            left: ("a".into(), radix_kir::ScalarType::F32),
            right: "b".into(),
            output: ("o".into(), radix_kir::ScalarType::F32),
            determinism: radix_kir::Determinism::Bounded,
        };
        let target = radix_kir::Target::metal();
        let program =
            crate::quantized::build(&spec, &target, radix_kir::KernelTier::Default).unwrap();
        radix_kir::validate(&program, &target).unwrap();
    }
}
