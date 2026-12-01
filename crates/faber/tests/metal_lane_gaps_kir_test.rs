//! Lane-lowering forms that launch through KIR on Metal, each printing its hand-computed
//! value:
//!
//! * every comparison and boolean tensor lift (`≺ ≻ ≼ ≽ ≅ ≇`, `and`, `or`, `not`, and the
//!   select with tensor and scalar branches), with NaN operands;
//! * records whose fields are vectors, read whole and by lane, in a kernel generic in its
//!   vector width and tensor extent (each call site has its own width);
//! * a throw whose message is held in a slot, as it is once its function is inlined;
//! * `f32` remainder, `exp` and `ln`, which need no binary64.
//!
//! Every launch is a KIR launch and none takes the old path. Skips without a Metal device.

#![cfg(all(
    target_os = "macos",
    feature = "device-runtime",
    feature = "run",
    feature = "mir-clif"
))]

use std::fs;
use std::process::{Command, Stdio};

const SOURCE: &str = r#"
@ public
kernel k_lt(tf32[6] a, tf32[6] b) → tf32[6] {
    return a ≺ b ✓ 1.0 ✗ 0.0
}

@ public
kernel k_gt(tf32[6] a, tf32[6] b) → tf32[6] {
    return a ≻ b ✓ 1.0 ✗ 0.0
}

@ public
kernel k_le(tf32[6] a, tf32[6] b) → tf32[6] {
    return a ≼ b ✓ 1.0 ✗ 0.0
}

@ public
kernel k_ge(tf32[6] a, tf32[6] b) → tf32[6] {
    return a ≽ b ✓ 1.0 ✗ 0.0
}

@ public
kernel k_eq(tf32[6] a, tf32[6] b) → tf32[6] {
    return a ≅ b ✓ 1.0 ✗ 0.0
}

@ public
kernel k_ne(tf32[6] a, tf32[6] b) → tf32[6] {
    return a ≇ b ✓ 1.0 ✗ 0.0
}

@ public
kernel k_and(tf32[6] a, tf32[6] b) → tf32[6] {
    return (a ≻ 2.0 and b ≻ 2.0) ✓ 1.0 ✗ 0.0
}

@ public
kernel k_or(tf32[6] a, tf32[6] b) → tf32[6] {
    return (a ≻ 2.0 or b ≻ 2.0) ✓ 1.0 ✗ 0.0
}

@ public
kernel k_not(tf32[6] a) → tf32[6] {
    return (not (a ≻ 2.0)) ✓ 1.0 ✗ 0.0
}

@ public
kernel k_pick(tf32[6] a, tf32[6] b) → tf32[6] {
    return a ≻ b ✓ a ✗ b
}

@ public
kernel k_scalar(tf32[6] a) → tf32[6] {
    return a ≻ 2.5 ✓ 1.0 ✗ 0.0
}

class Pair {
    let vector<f32, size 4> lo
    let vector<f32, size 4> hi
}

kernel build(vector<f32, size 4> c, f32 d) → Pair {
    let vector<f32, size 4> up ← c + ([d, d, d, d] ↦ vector<f32, size 4>)
    return Pair { lo = c, hi = up }
}

@ public
kernel pair_sum<size M>(tensor<vector<f32, size 4>, [M]> src, mut tensor<vector<f32, size 4>, [M]> dst, mut tensor<f32, [M]> third) → void {
    for from src at [i] thread lane let c {
        let Pair p ← build(c, 1.0)
        dst[[i]] ← p.lo + p.hi
        third[[i]] ← p.hi[2]
    }
}

@ public
kernel width_sum<size N, size M>(tensor<vector<f32, size N>, [M]> src, mut tensor<f32, [M]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v[0] + v[1]
    }
}

kernel guard(f32 v) → f32 ⇥ string {
    if v ≺ 0.0 {
        throw "negative lane"
    }
    return v * 2.0
}

@ public
kernel guarded(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void ⇥ string {
    for from src at [k] thread lane let v {
        dst[k] ← guard(v)
    }
}

@ public
kernel numbers(tensor<f32, [4]> x, mut tensor<f32, [4]> r, mut tensor<f32, [4]> e, mut tensor<f32, [4]> l) → void {
    for from x at [i] thread lane let v {
        r[i] ← v % 1.0
        e[i] ← (v - 4.0).exp()
        l[i] ← (v + 6.0).ln()
    }
}

fn row(string name, tensor<f32, [6]> t) → void {
    mut string line ← name
    for range 0 ‥ 6 let i {
        line ← line + " " + "§"(t[[i]])
    }
    print line
}

main {
    let tf32[2] z ← [0.0, 0.0] ↦ tensor<f32, [2]>
    let tf32[2] nan2 ← z ÷ z
    let tf32[6] a ← [1.0, 2.0, 3.0, 4.0, 5.0, nan2[[0]]] ↦ tensor<f32, [6]>
    let tf32[6] b ← [4.0, 3.0, 3.0, 1.0, nan2[[1]], nan2[[1]]] ↦ tensor<f32, [6]>
    row("lt", k_lt(a, b))
    row("gt", k_gt(a, b))
    row("le", k_le(a, b))
    row("ge", k_ge(a, b))
    row("eq", k_eq(a, b))
    row("ne", k_ne(a, b))
    row("and", k_and(a, b))
    row("or", k_or(a, b))
    row("not", k_not(a))
    row("pick", k_pick(a, b))
    row("scalar", k_scalar(a))

    mut tensor<vector<f32, size 4>, [3]> src ← tensor<vector<f32, size 4>, [3]> {}
    for range 0 ‥ 3 let i {
        let f32 base ← (i * 10) ↦ f32
        src[[i]] ← [base, base + 1.0, base + 2.0, base + 3.0] ↦ vector<f32, size 4>
    }
    mut tensor<vector<f32, size 4>, [3]> doubled ← tensor<vector<f32, size 4>, [3]> {}
    mut tensor<f32, [3]> third ← tf32[3] {}
    pair_sum(src, mut doubled, mut third)
    print doubled[[2]][3]
    print third[[1]]

    mut tensor<vector<f32, size 2>, [2]> narrow ← tensor<vector<f32, size 2>, [2]> {}
    narrow[[1]] ← [3.0, 4.0] ↦ vector<f32, size 2>
    mut tensor<f32, [2]> narrow_sum ← tf32[2] {}
    width_sum(narrow, mut narrow_sum)
    mut tensor<f32, [3]> wide_sum ← tf32[3] {}
    width_sum(src, mut wide_sum)
    print narrow_sum[[1]]
    print wide_sum[[2]]

    mut tensor<f32, [4]> input ← tf32[4] {}
    input[0] ← 1.0
    input[1] ← 2.0
    input[2] ← -1.0
    input[3] ← 4.0
    mut tensor<f32, [4]> output ← tf32[4] {}
    do all {
        guarded(input, mut output)
    }
    catch err {
        print err
    }

    mut tensor<f32, [4]> x ← tf32[4] {}
    x[0] ← 5.5
    x[1] ← -5.5
    x[2] ← 0.25
    x[3] ← 5.0
    mut tensor<f32, [4]> r ← tf32[4] {}
    mut tensor<f32, [4]> e ← tf32[4] {}
    mut tensor<f32, [4]> l ← tf32[4] {}
    numbers(x, mut r, mut e, mut l)
    print r[[0]]
    print r[[1]]
    print r[[2]]
    let int e_scaled ← e[[3]] * 1000.0 ↦ int via floor
    let int l_scaled ← l[[3]] * 1000.0 ↦ int via floor
    print e_scaled
    print l_scaled
}
"#;

fn metal_device_present() -> bool {
    radix_device_metal::system_devices()
        .into_iter()
        .next()
        .is_some_and(|info| radix_device_metal::SystemMetalDriver::open(info.registry_id).is_ok())
}

#[test]
fn lane_lowering_gaps_launch_through_kir_on_metal() {
    if !metal_device_present() {
        eprintln!("lane_lowering_gaps_launch_through_kir_on_metal: no Metal device: skipped");
        return;
    }
    let directory = tempfile::tempdir().expect("create package");
    let source = directory.path().join("src");
    fs::create_dir_all(&source).expect("create source directory");
    fs::write(source.join("main.fab"), SOURCE).expect("write source");
    fs::write(
        directory.path().join("faber.toml"),
        "[package]\nname = \"lane-gaps-kir\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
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
        .filter(|line| !line.starts_with("device:") && !line.starts_with("engine:"))
        .collect();
    // a = [1, 2, 3, 4, 5, NaN] against b = [4, 3, 3, 1, NaN, NaN]: a NaN is unordered, so
    // every comparison of one is false, except `≇`.
    let expected = [
        "lt 1.0 1.0 0.0 0.0 0.0 0.0",
        "gt 0.0 0.0 0.0 1.0 0.0 0.0",
        "le 1.0 1.0 1.0 0.0 0.0 0.0",
        "ge 0.0 0.0 1.0 1.0 0.0 0.0",
        "eq 0.0 0.0 1.0 0.0 0.0 0.0",
        "ne 1.0 1.0 0.0 1.0 1.0 1.0",
        "and 0.0 0.0 1.0 0.0 0.0 0.0",
        "or 1.0 1.0 1.0 1.0 1.0 0.0",
        "not 1.0 1.0 0.0 0.0 0.0 1.0",
        "pick 4.0 3.0 3.0 4.0 NaN NaN",
        "scalar 0.0 0.0 1.0 1.0 1.0 0.0",
        // `p.lo + p.hi` of [20, 21, 22, 23] with `hi = lo + 1`: the last lane is 23 + 24.
        "47.0",
        // `p.hi[2]` of element 1 ([10, 11, 12, 13] + 1).
        "13.0",
        // The generic width: lanes 0 and 1 of [3, 4] and of [20, 21, 22, 23].
        "7.0",
        "41.0",
        // The inlined throw: lane 2 is negative.
        "negative lane",
        // `v % 1.0` takes the divisor's sign: 0.5, 0.5, 0.25.
        "0.5",
        "0.5",
        "0.25",
        // `exp(5.0 - 4.0)` and `ln(5.0 + 6.0)`, times 1000, floored.
        "2718",
        "2397",
    ];
    assert_eq!(printed, expected, "{stdout}");

    let artifact: serde_json::Value =
        serde_json::from_slice(&fs::read(&stats).expect("stats file")).expect("stats JSON");
    let kir = &artifact["device"]["kir"];
    let launches = kir["launches"].as_array().expect("KIR launches");
    assert_eq!(launches.len(), 16, "{kir}");
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "no launch takes the old path: {kir}"
    );
}
