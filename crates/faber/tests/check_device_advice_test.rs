//! `faber check --device D --partitions N`: "serialized by the backend"
//! advice (`INFO001`, info severity) on an acceptance package. The check is
//! static (the device image is built, nothing runs), so no GPU is needed.
//!
//! Identity assertions target the rendered label (`INFO001:<issue>`) and the
//! back-quoted kernel and entry names, never prose. The rows are read from the
//! compact form (`--no-diagnostics`), one line per advice row.
#![cfg(all(feature = "run", feature = "device-runtime"))]

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::TempDir;

fn acceptance(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

fn faber_check(args: &[&str], package: &Path) -> (String, Option<i32>) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("check")
        .arg("--no-diagnostics")
        .args(args)
        .arg(package)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber check");
    (
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code(),
    )
}

/// The split-advice lines of `stderr`: `info[I0004..I0007]`, excluding the kernel
/// tier/region `I0001` rows and `I0003` (`device_eligibility`).
fn advice(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|line| {
            matches!(
                line.strip_prefix("info[")
                    .and_then(|rest| rest.split_once(']'))
                    .map(|(code, _)| code),
                Some("I0002" | "I0004" | "I0005" | "I0006" | "I0007")
            )
        })
        .collect()
}

#[test]
fn library_recipes_are_advised_as_not_splitting_across_metal_partitions() {
    let (stderr, code) = faber_check(
        &["--device", "metal", "--partitions", "2"],
        &acceptance("a1-rungs"),
    );
    assert_eq!(code, Some(0), "advice never fails the check:\n{stderr}");
    let rows = advice(&stderr);
    // `gemv` and `softmax_rows` have no advice row: a spanned Metal image
    // launches through KIR and takes each kernel's span from its class
    // programs (4a160b2d86), so those row programs split. `rope_lane` is f32;
    // the lane simplifier rebuilds its neighbour-read offset index, so KIR
    // admits it and it splits by its lanes. Only `residual_add` is not split.
    assert_eq!(rows.len(), 1, "{stderr}");
    // Compact output omits the named arguments; verify the same CLI advice in JSON.
    assert!(
        rows[0].starts_with("info[I0005]"),
        "residual_add (k0) is advised as not splitting:\n{stderr}"
    );
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("check")
        .args(["--device=metal", "--partitions=2", "--json"])
        .arg(acceptance("a1-rungs"))
        .output()
        .expect("device JSON advice check");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("JSON stdout");
    let rows: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON row"))
        .filter(|row: &serde_json::Value| {
            row["kind"] == "diagnostic" && row["data"]["code"] == "I0005"
        })
        .collect();
    assert_eq!(rows.len(), 1, "{stdout}");
    let args = rows[0]["data"]["args"].as_array().expect("diagnostic args");
    for (name, value) in [("kernel", "residual_add"), ("entry", "k0")] {
        assert!(
            args.iter()
                .any(|arg| arg["name"] == name && arg["value"] == value),
            "missing {name}={value}: {stdout}"
        );
    }
}

#[test]
fn without_device_the_check_prints_no_advice() {
    let (stderr, code) = faber_check(&[], &acceptance("a1-rungs"));
    assert_eq!(code, Some(0), "{stderr}");
    assert!(advice(&stderr).is_empty(), "{stderr}");
}

#[test]
fn a_cuda_check_over_one_partition_prints_no_sync_audit() {
    let (stderr, code) = faber_check(&["--device", "cuda"], &acceptance("a2-flood-stencil"));
    assert_eq!(code, Some(0), "{stderr}");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        !stderr.contains("I0002"),
        "one partition syncs nothing:\n{stderr}"
    );
}

/// The planner audit (need, U3): on A2 the stencil kernels gather
/// their own writes whole for want of a read set, and the CFL maximum is a
/// reduction right after the kernel that wrote its source. Identity targets
/// the rendered label and the back-quoted names, never prose.
#[test]
fn a_cuda_check_audits_the_cross_partition_syncs_of_a2() {
    let (stderr, code) = faber_check(
        &["--device", "cuda", "--partitions", "2"],
        &acceptance("a2-flood-stencil"),
    );
    assert_eq!(code, Some(0), "advice never fails the check:\n{stderr}");
    let audit: Vec<&str> = stderr
        .lines()
        .filter(|line| line.starts_with("info[I0002]"))
        .collect();
    for kernel in ["stage1", "stage2"] {
        assert!(
            audit.iter().any(|row| row.contains(&format!("`{kernel}`"))
                && row.contains("own-write-gather")
                && row.contains("unbounded-read")
                && row.contains("no read set")),
            "{kernel} gathers its writes whole:\n{stderr}"
        );
    }
    assert!(
        audit.iter().any(|row| row.contains("`wave_speed`")
            && row.contains("partials-all-gather")
            && row.contains("fusable-with-previous")
            && row.contains("(stage2)")),
        "wave_speed fuses into stage2:\n{stderr}"
    );
    // The reduction is the only fusable row, and a replicated single lane
    // kernel (advance) syncs nothing.
    assert_eq!(
        audit
            .iter()
            .filter(|row| row.contains("fusable-with-previous"))
            .count(),
        1,
        "{stderr}"
    );
    assert!(
        !audit.iter().any(|row| row.contains("`advance`")),
        "{stderr}"
    );
}

#[test]
fn a_metal_check_prints_no_sync_audit() {
    // Metal partitions share one memory: no gather, nothing to audit.
    let (stderr, code) = faber_check(
        &["--device", "metal", "--partitions", "2"],
        &acceptance("a2-flood-stencil"),
    );
    assert_eq!(code, Some(0), "{stderr}");
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(!stderr.contains("I0002"), "{stderr}");
}

/// The placement table (need, S4) names every multi-element buffer of
/// the KIR launch image. A split lane grid's output and a GEMV's weight rows and
/// output are slab candidates when the image states their slab origins; since
/// cc4c190cdd the plan keeps a candidate a replica while its full replica fits
/// the smallest partition's budget, and an unknown budget also keeps it a
/// replica, named as such; inspection opens no device, so `a`, `o`, `u` and `w`
/// are replicas with the unknown budget named. Any binding that needs the buffer
/// whole keeps it a replica and names the forcing binding: here `t` is written
/// by the lane grid `fill_lane` but read and written whole by the single-lane
/// kernel `bump`, so it is forced by that binding.
#[test]
fn a_cuda_check_prints_the_placement_table() {
    let (stderr, code) = faber_check(
        &["--device", "cuda", "--partitions", "2"],
        &acceptance("c4-slab-placement"),
    );
    assert_eq!(code, Some(0), "advice never fails the check:\n{stderr}");
    let table: Vec<&str> = stderr
        .lines()
        .skip_while(|line| !line.starts_with("placement"))
        .skip(1)
        .take_while(|line| line.starts_with("  "))
        .map(str::trim)
        .collect();
    assert_eq!(
        table,
        vec![
            "a: replica, budget unknown",
            "o: replica, budget unknown",
            "t: replica, forced_by bump (binding 1, single-lane)",
            "u: replica, budget unknown",
            "w: replica, budget unknown",
            "x: replica",
        ],
        "{stderr}"
    );
}

#[test]
fn a_check_without_a_spanned_cuda_device_prints_no_placement_table() {
    for args in [
        &["--device", "cuda"][..],
        &["--device", "metal", "--partitions", "2"][..],
    ] {
        let (stderr, code) = faber_check(args, &acceptance("c4-slab-placement"));
        assert_eq!(code, Some(0), "{stderr}");
        assert!(!stderr.contains("placement ("), "{stderr}");
    }
}

/// A failed `check --device` over a manifest input names the entry file of
/// the failing package in the rendered diagnostic, never the manifest: the
/// package-MIR driver attaches the dependency-cycle locations against the
/// entry file, and a second attachment against the CLI input would read the
/// manifest as entry source text and fabricate `faber.toml:line` locations
/// over the correct ones. The manifest here is padded past the entry's
/// body spans — the exact shape in which a fabricated attachment fits and
/// overwrites the driver's location.
#[test]
fn a_manifest_check_locates_a_dependency_cycle_in_the_entry_file_not_the_manifest() {
    let package = TempDir::new("device-advice", "manifest-cycle");
    std::fs::create_dir_all(package.join("src")).expect("src dir");
    // Long enough that any entry-body span "fits" inside the manifest text:
    // a fabricated attachment must not pass its own bounds check.
    let mut manifest = String::from(
        "[package]\nname = \"manifest-cycle\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    );
    for index in 0..80 {
        manifest.push_str(&format!("# filler line {index} past every entry span\n"));
    }
    std::fs::write(package.join("faber.toml"), manifest).expect("manifest");
    std::fs::write(package.join("src").join("main.fab"), format!(
        "@ kernel\n@ public\nfn react(tensor<f32, [4]> old, mut tensor<f32, [4]> stage) \u{2192} void {{\n    for from old at [i] thread lane let value {{\n        stage[[i]] \u{2190} value + 1.0\n    }}\n}}\n\n@ kernel\n@ public\nfn finish(tensor<f32, [4]> stage, mut tensor<f32, [4]> old) \u{2192} void {{\n    for from stage at [i] thread lane let value {{\n        old[[i]] \u{2190} value * 2.0\n    }}\n}}\n\nmain {{\n    mut tensor<f32, [4]> old \u{2190} [1.0, 2.0, 3.0, 4.0] \u{21a6} tensor<f32, [4]>\n    mut tensor<f32, [4]> stage \u{2190} tf32[4] {{}}\n    react(old, mut stage)\n    finish(stage, mut old)\n    react(old, mut stage)\n    print old.flatten()\n}}\n"
    )).expect("entry");

    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("check")
        .arg("--device")
        .arg("cpu")
        .arg(package.join("faber.toml"))
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber check");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_ne!(
        output.status.code(),
        Some(0),
        "a device dependency cycle fails the check:\n{stderr}"
    );
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        stderr.contains("error[E0491]"),
        "the failure names its code:\n{stderr}"
    );
    let file_lines: Vec<&str> = stderr
        .lines()
        .filter(|line| line.starts_with("file: "))
        .collect();
    assert!(
        file_lines
            .iter()
            .all(|line| line.contains("probe.fab") || line.contains("main.fab")),
        "the cycle is located in the entry file, never the manifest:\n{stderr}"
    );
    assert!(
        !file_lines.is_empty(),
        "the cycle diagnostic carries its entry location:\n{stderr}"
    );
}

fn device_eligibility_json(package: &Path, mode: &str) -> Vec<serde_json::Value> {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("check")
        .arg(package)
        .args(["--device=cpu", "--json", "--device-mode", mode])
        .output()
        .expect("device JSON check");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("JSON stdout");
    let rows: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON Lines row"))
        .collect();
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|row| row["schema_version"] == 1));
    rows
}

#[test]
fn device_eligibility_json_reports_stored_facts_in_both_modes() {
    let root = std::env::temp_dir().join(format!(
        "faber-eligibility-report-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir(&root).expect("scratch");
    let file = root.join("main.fab");
    std::fs::write(
        &file,
        r#"+++
locale = "en"
+++
fn leaf(f32 value) → f32 { return value * 2.0 }
fn caller(f32 value) → f32 { return leaf(value) }
fn host_effect(f32 value) → f32 { print value
    return value }
@ kernel
@ public
fn transform(f32 value) → f32 { return value * 2.0 }
"#,
    )
    .expect("source");
    let explicit = device_eligibility_json(&file, "explicit");
    let eligible = device_eligibility_json(&file, "eligible");
    let proofs = |rows: Vec<serde_json::Value>| {
        rows.into_iter()
            .filter(|row| row["kind"] == "device_eligibility")
            .collect::<Vec<_>>()
    };
    let explicit = proofs(explicit);
    assert_eq!(explicit, proofs(eligible));
    assert_eq!(explicit, proofs(device_eligibility_json(&file, "explicit")));
    assert_eq!(explicit.len(), 4);
    let caller = explicit
        .iter()
        .find(|row| row["data"]["eligibility"]["callable"]["name"] == "caller")
        .expect("caller proof");
    assert_eq!(caller["data"]["eligibility"]["status"], "proven");
    assert_eq!(
        caller["data"]["eligibility"]["dependencies"][0]["name"],
        "leaf"
    );
    let effect = explicit
        .iter()
        .find(|row| row["data"]["eligibility"]["callable"]["name"] == "host_effect")
        .expect("effect proof");
    assert_eq!(effect["data"]["eligibility"]["status"], "rejected");
    assert_eq!(effect["data"]["diagnostic"]["code"], "I0003");
    assert_eq!(effect["data"]["diagnostic"]["diagnostic_id"], "I0003");
    assert!(
        effect["data"]["eligibility"]["reasons"]
            .as_array()
            .expect("reasons")
            .iter()
            .any(|reason| {
                reason["rule"] == "legality"
                    && reason["code"] == "E0678"
                    && reason["issue"].is_null()
            })
    );
    std::fs::remove_file(file).expect("remove source");
    std::fs::remove_dir(root).expect("remove scratch");
}

#[test]
fn device_eligibility_json_retains_advice_and_labels_placement_text() {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .arg("check")
        .arg(acceptance("c4-slab-placement"))
        .args(["--device=cuda", "--partitions=2", "--json"])
        .output()
        .expect("device JSON placement check");
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("JSON stdout");
    let rows: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSON row"))
        .collect();
    assert!(rows.iter().any(|row| {
        row["kind"] == "diagnostic"
            && matches!(
                row["data"]["code"].as_str(),
                Some("I0001" | "I0002" | "I0004" | "I0005" | "I0006" | "I0007")
            )
    }));
    let placement = rows
        .iter()
        .find(|row| row["kind"] == "placement_text")
        .expect("placement text payload");
    assert_eq!(placement["data"]["partitions"], 2);
    assert!(
        placement["data"]["lines"]
            .as_array()
            .expect("text lines")
            .iter()
            .all(serde_json::Value::is_string)
    );
}

#[test]
fn lane_lowering_refusals_are_advised_on_each_device() {
    for device in ["cpu", "metal", "cuda"] {
        for partitions in ["1", "2"] {
            let (stderr, code) = faber_check(
                &["--device", device, "--partitions", partitions],
                &acceptance("lane-kir-refusals/main.fab"),
            );
            assert_eq!(code, Some(0), "{device}/{partitions}: {stderr}");
            let rows = advice(&stderr);
            for kernel in ["narrow", "expm1_lane"] {
                assert!(
                    rows.iter().any(|row| row.starts_with("info[I0004]")
                        && row.contains(&format!("`{kernel}`"))),
                    "{device}/{partitions}: {stderr}"
                );
            }
            let name = "supported";
            let supported = format!("`{name}`");
            assert!(
                !rows
                    .iter()
                    .any(|row| row.starts_with("info[I0004]") && row.contains(&supported)),
                "{device}/{partitions}: {stderr}"
            );
        }
    }
}
