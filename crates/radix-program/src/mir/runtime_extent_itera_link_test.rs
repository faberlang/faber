//! REI-L: runtime-extent itera host-coordinate conversions across package MIR.
//!
//! A `<float F, unsigned U, size N>` host function called at a runtime size
//! (`size n` bound to a run-time `int` local) must lower and link: the formal
//! `tensor<F, [N]>` carries the size, so the instance keeps a stable formal
//! carrier witness instead of refusing
//! `invalid_mir_runtime_generic_shape_has_no_stable_formal_carrier_witness`.
//! The run-time behavior lives in `corpus/behavior/runtime-extent-itera/`;
//! what stays here is the package-path lowering fact the corpus case rests on.

use super::*;

const REI_MAIN: &str = r#"+++
locale = "en"
+++
fn rt(signed v) → signed {
    return v
}

fn sum_with_coords<float F, unsigned U, size N>(tensor<F, [N]> src) → F {
    mut F acc ← 0.0

    for from src at [j] let c {
        let U p ← j
        acc ← acc + (j ↦ F) + (p ↦ F) + c
    }

    return acc
}

main {
    let signed n ← rt(3)
    let list<f32> flat32 ← [1.0, 2.0, 3.0]
    let tf32[size n] a ← flat32 ↦ tensor<f32, [size n]>
    mut f32 s32 ← 0.0
    mut f64 s64 ← 0.0

    for from a at [j] let c {
        s32 ← s32 + (j ↦ f32) + c
        s64 ← s64 + (j ↦ f64)
    }

    let list<f64> flat64 ← [1.0, 2.0, 3.0]
    let tf64[size n] b ← flat64 ↦ tensor<f64, [size n]>
    let f32 g32 ← sum_with_coords<f32, u32, size n>(a)
    let f64 g64 ← sum_with_coords<f64, u64, size n>(b)

    print s32
    print s64
    print g32
    print g64
}
"#;

fn write_rei_package(dir: &std::path::Path) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "runtime-extent-itera-coords"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write faber.toml");
    fs::write(src.join("main.fab"), REI_MAIN).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn package_mir_instantiates_generic_host_coordinate_fn_at_runtime_size() {
    let dir = crate::test_support::test_temp_dir("runtime-extent-itera-coords");
    let entry = write_rei_package(dir.as_ref());
    let config = Config::default();

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let names: Vec<_> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|function| function.name.map(|name| lowered.interner.resolve(name)))
                .collect();
            assert!(
                names.contains(&"sum_with_coords__f32__u32"),
                "missing f32 instance: {names:?}"
            );
            assert!(
                names.contains(&"sum_with_coords__f64__u64"),
                "missing f64 instance: {names:?}"
            );
        },
    )
    .unwrap_or_else(|errors| {
        panic!("runtime-extent itera coordinate package must link, got {errors:?}")
    });
}
