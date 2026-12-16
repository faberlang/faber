//! A genus parameter on a physical Metal device (gpu-reset C4-6c/6d). Two
//! packages run through `SessionKernelDispatcher` and read back every packed
//! field the kernel selects: the `corpus/device/c4-genus-probe` mixed-field
//! genus (f32, i32, vec2, vec4) and A2's real 68-byte `params.Params` with
//! fields spread across offsets (0, 4, 8, 16, 60, 64). Both skip without a
//! Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn acceptance_package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

/// `faber run --device cpu corpus/device/c4-genus-probe`, the sequential oracle,
/// captured 2026-10-08.
#[test]
fn struct_parameter_probe_matches_the_sequential_oracle() {
    let Some((stdout, _)) = run_on_metal(&acceptance_package("c4-genus-probe"), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(
        stdout,
        [
            "1.5", "33.0", "2.25", "-3.5", "0.125", "10.5", "-20.25", "30.75", "-40.125"
        ]
    );
}

fn read_params_source() -> String {
    let fields = [
        ("dx", "250.5 ↦ f32"),
        ("g", "9.8125 ↦ f32"),
        ("cfl", "0.4375 ↦ f32"),
        ("dt_max", "60.0 ↦ f32"),
        ("h_dry", "0.015625 ↦ f32"),
        ("manning", "0.025 ↦ f32"),
        ("ocean_floor", "10000000.0 ↦ f32"),
        ("flip_start", "0.0 ↦ f32"),
        ("flip_duration", "129600.0 ↦ f32"),
        ("flip_power", "0.75 ↦ f32"),
        ("flip_k", "1.25 ↦ f32"),
        ("radius", "6371000.0 ↦ f32"),
        ("omega0", "0.000072921 ↦ f32"),
        ("axis_x", "0.5 ↦ f32"),
        ("axis_y", "-0.25 ↦ f32"),
        ("axis_z", "-0.875 ↦ f32"),
        ("geo_step", "12"),
    ]
    .map(|(name, value)| format!("        {name} = {value}"))
    .join(",\n");
    format!(
        r#"import from "./params" params

@ kernel
@ public
fn read_params(params.Params p, tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> out) → void {{
    for from src at [r, c] thread lane let s {{
        let i32 i ← r * 3 + c
        if i ≡ 0 {{
            out[[r, c]] ← p.dx
        }}
        if i ≡ 1 {{
            out[[r, c]] ← p.g
        }}
        if i ≡ 2 {{
            out[[r, c]] ← p.cfl
        }}
        if i ≡ 3 {{
            out[[r, c]] ← p.h_dry
        }}
        if i ≡ 4 {{
            out[[r, c]] ← p.axis_z
        }}
        if i ≡ 5 {{
            out[[r, c]] ← p.geo_step ↦ f32
        }}
    }}
}}

main {{
    let params.Params p ← params.Params {{
{fields}
    }}
    mut tensor<f32, [2, 3]> src ← tf32[2, 3] {{}}
    mut tensor<f32, [2, 3]> out ← tf32[2, 3] {{}}
    read_params(p, src, mut out)
    for range 0‥2 let r {{
        for range 0‥3 let c {{
            print out[[r, c]]
        }}
    }}
}}
"#
    )
}

const A2_PARAMS_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
class Params {
    let f32 dx
    let f32 g
    let f32 cfl
    let f32 dt_max
    let f32 h_dry
    let f32 manning
    let f32 ocean_floor
    let f32 flip_start
    let f32 flip_duration
    let f32 flip_power
    let f32 flip_k
    let f32 radius
    let f32 omega0
    let f32 axis_x
    let f32 axis_y
    let f32 axis_z
    let i32 geo_step
}
"#;

/// The real A2 `Params` genus (68 bytes, align 4), packed by the dispatcher
/// and read back at offsets 0 (`dx`), 4 (`g`), 8 (`cfl`), 16 (`h_dry`),
/// 60 (`axis_z`) and 64 (`geo_step`).
#[test]
fn a2_params_round_trips_across_offsets() {
    let root = std::env::temp_dir().join(format!("faber-genus-params-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    std::fs::write(root.join("src").join("params.fab"), A2_PARAMS_SOURCE).expect("write params");
    let entry = root.join("src").join("main.fab");
    std::fs::write(&entry, read_params_source()).expect("write source");
    let Some((stdout, _)) = run_on_metal(&entry, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(
        stdout,
        ["250.5", "9.8125", "0.4375", "0.015625", "-0.875", "12.0"]
    );
}
