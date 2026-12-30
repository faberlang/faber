//! Image construction follows the selected host roots, not all package kernels.

use super::*;

#[test]
fn selected_roots_scope_image_construction() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("probe.fab");
    std::fs::write(
        &entry,
        r#"+++ toml
locale = "en"
+++ faber
@ public
kernel fill(mut tensor<i32, [2]> y) → void {
    for from y at [i] thread lane { y[[i]] ← 7 }
}
@ public
kernel other(mut tensor<i32, [2]> y) → void {
    for from y at [i] thread lane { y[[i]] ← 9 }
}
fn helper(mut tensor<i32, [2]> y) → void { fill(mut y) }
fn chosen(mut tensor<i32, [2]> y) → void { helper(mut y) }
fn unchosen(mut tensor<i32, [2]> y) → void { other(mut y) }
fn closure_caller() → void {
    let () → void thunk ← fn () → void {
        mut tensor<i32, [2]> y ← ti32[2] {}
        fill(mut y)
    }
    thunk()
}
main {
    mut tensor<i32, [2]> y ← ti32[2] {}
    chosen(mut y)
    unchosen(mut y)
    closure_caller()
}
"#,
    )
    .unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let id = |name: &str| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
                })
                .unwrap()
                .id
        };
        let chosen = id("chosen");
        let unchosen = id("unchosen");
        let closure_caller = id("closure_caller");
        let fill = id("fill");
        let other = id("other");
        for (roots, expected) in [
            (Some(vec![]), vec![]),
            (Some(vec![chosen]), vec![fill]),
            (Some(vec![unchosen]), vec![other]),
            (Some(vec![chosen, unchosen]), vec![fill, other]),
            (None, vec![fill, other]),
        ] {
            let (image, omitted, _, _) = device_image_for_lowered_in(
                lowered,
                DeviceImageBackend::Cpu,
                None,
                radix_kir::Determinism::Bounded,
                roots.as_deref(),
            )
            .expect("image builds");
            assert!(omitted.is_empty(), "{omitted:?}");
            let actual: std::collections::BTreeSet<_> =
                image.kernels.iter().map(|(id, _)| *id).collect();
            assert_eq!(actual, expected.into_iter().collect());
        }
        let (image, _, _, _) = device_image_for_lowered_in(
            lowered,
            DeviceImageBackend::Cpu,
            None,
            radix_kir::Determinism::Bounded,
            Some(&[closure_caller]),
        )
        .expect("closure image builds");
        assert!(image.kernels.iter().any(|(id, _)| *id == fill));
        assert!(!image.kernels.iter().any(|(id, _)| *id == other));
    })
    .expect("fixture lowers");
}

#[test]
fn target_omissions_follow_image_roots() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("probe.fab");
    std::fs::write(
        &entry,
        r"@ kernel
@ public { }
fn quadratum(tf32[2] x) → tf32[2] {
    return x ⊙ x
}
@ kernel
@ public { }
fn duplum(tf64[2] x) → tf64[2] {
    return x ⊙ x
}",
    )
    .unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let id = |name: &str| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
                })
                .unwrap()
                .id
        };
        let good = id("quadratum");
        let refused = id("duplum");
        for (roots, expected_kernels, expected_omissions) in [
            (Some(vec![good]), vec![good], vec![]),
            (Some(vec![refused]), vec![], vec![refused]),
            (Some(vec![good, refused]), vec![good], vec![refused]),
            (None, vec![good], vec![refused]),
        ] {
            let (image, omissions, _, _) = device_image_for_lowered_in(
                lowered,
                DeviceImageBackend::Metal,
                None,
                radix_kir::Determinism::Bounded,
                roots.as_deref(),
            )
            .expect("image builds");
            let kernels: std::collections::BTreeSet<_> =
                image.kernels.iter().map(|(id, _)| *id).collect();
            let omitted: std::collections::BTreeSet<_> =
                omissions.iter().map(|(id, _)| *id).collect();
            assert_eq!(kernels, expected_kernels.into_iter().collect());
            assert_eq!(omitted, expected_omissions.into_iter().collect());
            assert!(
                omissions
                    .iter()
                    .all(|(_, reason)| reason.contains(super::super::TARGET_REQUIREMENTS_ISSUE))
            );
        }
    })
    .expect("fixture lowers");
}

#[test]
fn selected_primal_keeps_only_its_device_companion() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("probe.fab");
    std::fs::write(
        &entry,
        r#"@ kernel
@ radix lane "air"
@ radix backward "first_backward"
fn first(tf32[4] x) → tf32[4] {
    return x ⊙ x
}
@ kernel
@ radix lane "air"
@ radix backward "second_backward"
fn second(tf32[4] x) → tf32[4] {
    return x ⊙ x
}
"#,
    )
    .unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let id = |name: &str| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
                })
                .unwrap()
                .id
        };
        let first = id("first");
        let first_backward = id("first_backward");
        let second_backward = id("second_backward");
        let (image, omitted, _, _) = device_image_for_lowered_in(
            lowered,
            DeviceImageBackend::Metal,
            None,
            radix_kir::Determinism::Bounded,
            Some(&[first]),
        )
        .expect("image builds");
        assert!(omitted.is_empty(), "{omitted:?}");
        assert!(image.kernels.iter().any(|(id, _)| *id == first_backward));
        assert!(!image.kernels.iter().any(|(id, _)| *id == second_backward));
        assert!(image.backward.contains(&first_backward));
        assert!(!image.backward.contains(&second_backward));
    })
    .expect("fixture lowers");
}

#[test]
fn image_retains_device_semantics_and_caller_prepared_regions() {
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("kv_handoff.fab");
    std::fs::write(
        &entry,
        r#"+++ toml
locale = "en"
+++ faber
@ public
kernel sink_append(tensor<i32, [4]> src, mut tensor<i32, [4]> sink) → void {
    for from src at [i] thread lane { sink[[i]] ← src[[i]] }
}
@ public
kernel ordinary_append(tensor<i32, [4]> sink, mut tensor<i32, [4]> kv) → void {
    for from sink at [i] thread lane { kv[[i]] ← sink[[i]] + 1 }
}
@ public
kernel block_flush(tensor<i32, [4]> kv, mut tensor<i32, [4]> out) → void {
    for from kv at [i] thread lane { out[[i]] ← kv[[i]] }
}
fn kv_step(tensor<i32, [4]> src, mut tensor<i32, [4]> sink, mut tensor<i32, [4]> kv, mut tensor<i32, [4]> out) → void {
    sink_append(src, mut sink)
    ordinary_append(sink, mut kv)
    block_flush(kv, mut out)
}
main {
    let tensor<i32, [4]> src ← ti32[4] {}
    mut tensor<i32, [4]> sink ← ti32[4] {}
    mut tensor<i32, [4]> kv ← ti32[4] {}
    mut tensor<i32, [4]> out ← ti32[4] {}
    kv_step(src, mut sink, mut kv, mut out)
}
"#,
    )
    .unwrap();
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::test_support::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let kv_step = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|symbol| lowered.interner.resolve(symbol) == "kv_step")
            })
            .expect("kv_step function")
            .id;
        let (image, omitted, _, _) = device_image_for_lowered_in(
            lowered,
            DeviceImageBackend::Cpu,
            None,
            radix_kir::Determinism::Bounded,
            None,
        )
        .expect("image builds");
        assert!(omitted.is_empty(), "{omitted:?}");
        assert_eq!(image.launches.len(), 3);
        assert!(
            !image.semantics.values.is_empty(),
            "DeviceSemantics values must be retained on DeviceImage"
        );
        assert!(
            !image.semantics.bindings.is_empty(),
            "DeviceSemantics bindings must be retained on DeviceImage"
        );
        assert!(
            !image.semantics.generations.is_empty(),
            "DeviceSemantics write generations must be retained on DeviceImage"
        );
        assert!(
            !image.prepared_regions.is_empty(),
            "prepared regions must be derived and retained on DeviceImage"
        );
        let caller_regions = image
            .caller_regions
            .get(&kv_step)
            .expect("caller_regions must retain scoped regions for kv_step");
        assert!(!caller_regions.is_empty());
        let launch_ids: Vec<_> = image.launches.iter().map(|launch| launch.id).collect();
        image
            .semantics
            .validate_regions_for_caller(kv_step, &launch_ids, caller_regions)
            .expect("retained caller regions pass semantic validation");
    })
    .expect("fixture lowers");
}
