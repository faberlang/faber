use super::{amd_device_target_id, amd_target_for};

#[test]
fn amd_target_default_is_the_admitted_gfx942() {
    assert_eq!(amd_target_for(None), "gfx942");
}

#[test]
fn amd_target_host_fact_overrides_default() {
    assert_eq!(amd_target_for(Some("gfx942")), "gfx942");
    assert_eq!(amd_target_for(Some("gfx90a")), "gfx90a");
}

#[test]
fn amd_artifact_target_id_equals_compiled_arch() {
    let compiled = amd_target_for(None);
    let target = amd_device_target_id(compiled);
    assert_eq!(target.id, "gfx942");
    assert_eq!(target.required_features, vec!["amdgpu", "cdna3", "gfx942"]);
}

#[test]
fn amd_target_id_for_unfamiliar_arch_claims_no_isa_family() {
    let target = amd_device_target_id("gfx90a");
    assert_eq!(target.id, "gfx90a");
    assert_eq!(target.required_features, vec!["amdgpu", "gfx90a"]);
}

#[test]
fn amd_target_id_features_are_those_of_the_fmir_amd_row() {
    let row = radix_mir_fmir::default_compatibility_table()
        .rows
        .iter()
        .find(|row| row.backend == "amd" && row.target == "gfx942")
        .copied()
        .expect("amd gfx942 row");
    let target = amd_device_target_id("gfx942");
    let mut features = target.required_features.clone();
    features.sort();
    let mut expected: Vec<String> = row.features.iter().map(|f| (*f).to_owned()).collect();
    expected.sort();
    assert_eq!(features, expected);
}
