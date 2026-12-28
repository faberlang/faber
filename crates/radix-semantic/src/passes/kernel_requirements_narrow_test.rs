use crate::passes::kernel_requirements::KernelNumericPolicy;
use crate::test_support::analyze_source_with_config;
use crate::{NumericWidth, PassConfig};
use radix_target::Target;

#[test]
fn narrow_saturating_locals_are_admitted_on_metal() {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let fixture = analyze_source_with_config(
        r"
@ kernel
@ public
fn plain(tensor<u32, [4]> a, mut tensor<u32, [4]> o) → void {
    for from a at [i] thread lane let v {
        let saturating<u8> s ← (v ↦ i32 ⊥ 0) ↦ saturating<u8>
        o[[i]] ← (s ↦ u8) ↦ u32
    }
}
@ kernel
@ public
fn full_range(tensor<u32, [4]> a, mut tensor<u32, [4]> o) → void {
    for from a at [i] thread lane let v {
        let saturating<u8, 0 ‥ 255> s ← (v ↦ i32 ⊥ 0) ↦ saturating<u8, 0 ‥ 255>
        o[[i]] ← (s ↦ u8) ↦ u32
    }
}
main {}
",
        config,
    );
    assert!(fixture.is_ok(), "{:?}", fixture.diagnostics);
    for name in ["plain", "full_range"] {
        let metal = fixture
            .kernel_requirements
            .kernels
            .iter()
            .find(|kernel| kernel.name == name)
            .expect("kernel")
            .target_reports
            .iter()
            .find(|row| row.target == Target::MirMetal)
            .expect("Metal row");
        assert!(metal.admitted, "{name}: {:?}", metal.failures);
        assert!(metal.widths.iter().any(|row| row.width == NumericWidth::U8
            && (row.policy == KernelNumericPolicy::Saturating
                || (name == "full_range" && row.policy == KernelNumericPolicy::SaturatingRanged))));
    }
}
