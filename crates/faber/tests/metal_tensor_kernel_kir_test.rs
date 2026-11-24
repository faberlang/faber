//! Tensor-expression kernels on Metal launch through KIR: an elementwise body over tensors
//! (with a scalar parameter), a transpose, a
//! tree reduction over several workgroups, and a scalar kernel over a by-value vector. Each
//! prints its hand-computed value, every launch is a KIR launch, and no launch is named in
//! `device.kir.old_path`. Skips without a Metal device.

#![cfg(all(
    target_os = "macos",
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif"
))]

use std::fs;
use std::process::{Command, Stdio};

const SOURCE: &str = r#"@ public
kernel scaled(tf32[2, 3] a, tf32[2, 3] b, f32 s) → tf32[2, 3] {
    return (a + b) ⊙ a
}

@ public
kernel flip(tf32[2, 3] a) → tf32[3, 2] {
    return a.transpose()
}

@ public
kernel average(tf32[600] x) → f32 {
    return x.mean()
}

@ public
kernel edge(vf32[4] v) → f32 {
    return v[3] - v[0]
}

main {
    let tf32[2, 3] a ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ tensor<f32, [2, 3]>
    let tf32[2, 3] b ← [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]] ↦ tensor<f32, [2, 3]>
    let tf32[2, 3] out ← scaled(a, b, 2.0)
    print out[[1, 2]]
    let tf32[3, 2] t ← flip(a)
    print t[[2, 1]]
    mut tensor<f32, [600]> x ← tf32[600] {}
    for range 0 ‥ 600 let i {
        x[i] ← 1.5
    }
    print average(x)
    let vf32[4] v ← [1.0, 2.0, 3.0, 7.5] ↦ vector<f32, size 4>
    print edge(v)
}
"#;

fn metal_device_present() -> bool {
    radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| radix_device_metal::SystemMetalDriver::open(info.registry_id).is_ok())
}

const RUNTIME_TRANSPOSE_SOURCE: &str =
    include_str!("../../../corpus/acceptance/runtime-transpose/src/main.fab");

#[test]
fn runtime_size_transpose_launches_through_kir_on_metal() {
    if !metal_device_present() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let directory = tempfile::tempdir().expect("create package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(source.join("main.fab"), RUNTIME_TRANSPOSE_SOURCE).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        concat!(
            "[package]\nname = \"runtime-transpose-kir\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n",
            "[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n",
            "[locale]\nlocale = \"en\"\n",
        ),
    )
    .expect("write manifest");
    let stats = directory.path().join("stats.json");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["run", "--device", "metal", "--stats-file"])
        .arg(&stats)
        .arg(directory.path())
        .args(["--", "2", "3"])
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
        .filter(|line| !line.starts_with("device:") && !line.starts_with("engine:"))
        .collect();
    assert_eq!(printed, ["0.0", "10.0", "1.0", "11.0", "2.0", "12.0"]);
    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let launches = artifact["device"]["kir"]["launches"]
        .as_array()
        .expect("KIR launch records");
    assert_eq!(launches.len(), 1, "{launches:?}");
}

#[test]
fn tensor_expression_kernels_launch_through_kir_on_metal() {
    if !metal_device_present() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let directory = tempfile::tempdir().expect("create package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(source.join("main.fab"), SOURCE).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        "[package]\nname = \"tensor-kernel-kir\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n\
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
    // (6 + 60) * 6 = 396; the transpose of [[1,2,3],[4,5,6]] at [2, 1] is 6;
    // the mean of 600 copies of 1.5; the vector's last lane less its first.
    let printed: Vec<&str> = stdout
        .lines()
        .filter(|line| !line.starts_with("device:") && !line.starts_with("engine:"))
        .collect();
    assert_eq!(printed, ["396.0", "6.0", "1.5", "6.5"], "{stdout}");

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 4, "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "no launch takes the old path: {kir}"
    );
}

const RUNTIME_REDUCTION_SOURCE: &str = r#"@ public
kernel total<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.sum()
}

@ public
kernel average<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.mean()
}

@ public
kernel largest<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.max()
}

@ public
kernel smallest<size N>(tensor<f32, [N]> xs) → f32 {
    return xs.min()
}

@ kernel
@ public
fn argmax_token<size V>(tensor<f32, [V]> atx, mut tensor<i32, [1]> atid) → void {
    atid[0] ← reduce via argmax from atx at [i] thread lane let v {
        return v
    } coalesce 0
}

main {
    let size N ← 1000
    mut tensor<f32, [size N]> xs ← tf32[size N] {}
    for range 0 ‥ 1000 let i {
        xs[i] ← (i ↦ f32) + 1.0
    }
    print total(xs)
    print average(xs)
    print largest(xs)
    print smallest(xs)
    mut tensor<i32, [1]> token ← ti32[1] {}
    argmax_token(xs, mut token)
    print token[0]
}
"#;

#[test]
fn runtime_length_reductions_launch_through_kir_on_metal() {
    if !metal_device_present() {
        eprintln!("no Metal device: skipped");
        return;
    }
    let directory = tempfile::tempdir().expect("create package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(source.join("main.fab"), RUNTIME_REDUCTION_SOURCE).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        "[package]\nname = \"runtime-reduction-kir\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n\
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
    // 1 + 2 + ... + 1000; their mean; the largest and the smallest; the index of the largest.
    let printed: Vec<&str> = stdout
        .lines()
        .filter(|line| !line.starts_with("device:") && !line.starts_with("engine:"))
        .collect();
    assert_eq!(
        printed,
        ["500500.0", "500.5", "1000.0", "1.0", "999"],
        "{stdout}"
    );

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 5, "{kir}");
    assert!(
        launches.iter().all(|launch| launch["target"] == "metal"),
        "{kir}"
    );
    assert!(kir["not_yet"].as_array().is_none_or(Vec::is_empty), "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "no launch takes the old path: {kir}"
    );
}
