//! The shapes the A2 flood solver needs, on Metal through KIR: a record wider than Metal's
//! buffer table passed to a kernel (one packed argument, read by field offset), a whole-grid
//! reduction whose term captures that record, a vector-element source, a tensor read at a
//! runtime out slot and a tensor read inline over literal shapes, and tensor `%` against a
//! scalar (the floored remainder, NaN propagating). Every launch is a KIR launch. Skips without a
//! Metal device.

#![cfg(all(
    target_os = "macos",
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif"
))]

use std::fmt::Write as _;
use std::fs;
use std::process::{Command, Stdio};

fn source() -> String {
    let mut text = String::from("class Big {\n");
    for index in 0..40 {
        let _ = writeln!(text, "    let f32 f{index}");
    }
    text.push_str("    let i32 n\n}\n");
    text.push_str(
        r#"
@ public
kernel scaled(Big p, tf32[8] x, mut tf32[8] y) → void {
    for from x at [i] thread lane let v {
        y[i] ← v * p.f3 + p.f39 + (p.n ↦ f32)
    }
}

kernel weigh(Big p, vector<f32, size 4> v) → f32 {
    return v[0] * p.f7 + v[1] * p.f8 + v[2] * p.f9 + v[3]
}

@ public
kernel biggest<size H, size W>(Big p, tensor<vector<f32, size 4>, [H, W]> s, tensor<f32, [H, W]> w, i32 slot, mut tf32[4] out) relaxed → void {
    out[slot] ← reduce via max from s at [i, j] thread lane let v {
        return weigh(p, v) + w[[i, j]] * p.f1
    } coalesce 0.0
}

@ public
kernel inline_read<size H, size W>(tensor<f32, [H, W]> s, tensor<f32, [H, W]> w, mut tf32[1] out) → void {
    out[0] ← reduce via max from s at [i, j] thread lane let v {
        return v + w[[i, j]]
    } coalesce 0.0
}

@ public
kernel k_mod(tf32[4] a, f32 m) → tf32[4] {
    return a % m
}

fn row(string name, tf32[4] t) → void {
    mut string line ← name
    for range 0 ‥ 4 let i {
        line ← line + " " + "§"(t[[i]])
    }
    print line
}

main {
    mut tf32[8] x ← tf32[8] {}
    for range 0 ‥ 8 let i {
        x[i] ← (i ↦ f32)
    }
    mut tf32[8] y ← tf32[8] {}
    let Big p ← Big { "#,
    );
    for index in 0..40 {
        let _ = write!(text, "f{index} = {index}.5, ");
    }
    text.push_str(
        r#"n = 100 }
    scaled(p, x, mut y)
    row("scaled", [y[[0]], y[[1]], y[[6]], y[[7]]] ↦ tf32[4])
    let tf32[2] z ← [0.0, 0.0] ↦ tf32[2]
    let tf32[2] nan2 ← z ÷ z
    let tf32[4] a ← [1.0, 5.5, nan2[[0]], -5.5] ↦ tf32[4]
    mut tensor<vector<f32, size 4>, [2, 3]> s ← tensor<vector<f32, size 4>, [2, 3]> {}
    mut tensor<f32, [2, 3]> w ← tensor<f32, [2, 3]> {}
    mut tensor<f32, [2, 3]> plain ← tensor<f32, [2, 3]> {}
    for range 0 ‥ 2 let i {
        for range 0 ‥ 3 let j {
            let f32 base ← ((i * 3 + j) ↦ f32)
            s[[i, j]] ← [base, 1.0, 2.0, 3.0] ↦ vector<f32, size 4>
            w[[i, j]] ← base * 10.0
            plain[[i, j]] ← base
        }
    }
    mut tf32[4] out ← tf32[4] {}
    biggest(p, s, w, 2, mut out)
    row("biggest", out)
    mut tf32[1] top ← tf32[1] {}
    inline_read(plain, w, mut top)
    print top[[0]]
    row("mod2", k_mod(a, 2.0))
    row("modneg", k_mod(a, -3.0))
}
"#,
    );
    text
}

fn metal_device_present() -> bool {
    radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| radix_device_metal::SystemMetalDriver::open(info.registry_id).is_ok())
}

#[test]
fn the_flood_solver_shapes_launch_through_kir_on_metal() {
    if !metal_device_present() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let directory = tempfile::tempdir().expect("create package");
    let source_dir = directory.path().join("src");
    fs::create_dir_all(&source_dir).expect("create source directory");
    fs::write(source_dir.join("main.fab"), source()).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        "[package]\nname = \"a2-flood-kir\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", "metal", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .stdin(Stdio::null())
        .output()
        .expect("run faber");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "stdout={stdout:?} stderr={stderr:?}"
    );
    let printed: Vec<&str> = stdout
        .lines()
        .filter(|line| {
            !line.starts_with("device:")
                && !line.starts_with("engine:")
                && !line.starts_with("kernels:")
        })
        .collect();
    // scaled: i * 3.5 + 39.5 + 100. biggest: the term is 7.5 b + 30.5 + 15 b over cells b = 0..5,
    // so 143 at slot 2 and the other slots untouched. inline_read: 5 + 50 = 55. The remainder
    // takes the divisor's sign and NaN propagates.
    assert_eq!(
        printed,
        [
            "scaled 139.5 143.0 160.5 164.0",
            "biggest 0.0 0.0 143.0 0.0",
            "55.0",
            "mod2 1.0 1.5 NaN 0.5",
            "modneg -2.0 -0.5 NaN -2.5",
        ],
        "{stdout}"
    );

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    // One row per kernel (scaled, biggest, inline_read, k_mod), five launches in all.
    assert_eq!(launches.len(), 4, "{kir}");
    let calls: u64 = launches
        .iter()
        .filter_map(|row| row["calls"].as_u64())
        .sum();
    assert_eq!(calls, 5, "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "no launch takes the old path: {kir}"
    );
}
