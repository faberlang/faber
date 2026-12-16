//! Production CPU streaming regression: compare every element and require the streaming route.
mod support;
use std::fs;
use std::process::{Command, Stdio};

#[test]
fn cpu_streamed_lanes_match_whole_transfer_with_tail() {
    let package = tempfile::tempdir().expect("package directory");
    fs::create_dir(package.path().join("src")).expect("source directory");
    fs::write(
        package.path().join("faber.toml"),
        "[package]\nname = \"cpu-stream-lanes\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    let source = r#"@ public
kernel add_one(tensor<i32, [1805]> x, mut tensor<i32, [1805]> y) → void {
    for from x at [i] thread lane let v {
        y[[i]] ← v + 1
    }
}

main {
    mut tensor<i32, [1805]> x ← ti32[1805] {}
    for exclusive 1805 let i {
        x[[i]] ← (i * 3) ↦ i32
    }
    mut tensor<i32, [1805]> y ← ti32[1805] {}
    add_one(x, mut y)
    mut i32 checksum ← 0
    for exclusive 1805 let i {
        print y[[i]]
        checksum ← checksum + y[[i]]
    }
    print checksum
}
"#;
    let source_path = package.path().join("src/main.fab");
    fs::write(&source_path, source).expect("source");

    let run = |chunk: Option<&str>, stats_name: &str| {
        let stats = package.path().join(stats_name);
        let mut command = Command::new(crate::support::faber_bin::faber_bin());
        command.args([
            "run",
            "--device",
            "cpu",
            "--partitions",
            "1",
            "--stats-file",
        ]);
        command.arg(&stats);
        if let Some(chunk) = chunk {
            command.args(["--stream-chunk-bytes", chunk]);
        }
        let output = command
            .arg(package.path())
            .stdin(Stdio::null())
            .output()
            .expect("run faber");
        assert!(
            output.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let receipt: serde_json::Value =
            serde_json::from_slice(&fs::read(stats).expect("stats")).expect("stats JSON");
        // Device receipts include allocation and launch counts, which legitimately differ.
        let program = output
            .stdout
            .split_inclusive(|byte| *byte == b'\n')
            .filter(|line| !line.starts_with(b"device: "))
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        (program, receipt)
    };
    // Without statistics the process stdout is only program output; compare it
    // unfiltered as well as comparing the stats-enabled runs below.
    let raw_run = |chunk: Option<&str>| {
        let mut command = Command::new(crate::support::faber_bin::faber_bin());
        command.args(["run", "--device", "cpu", "--partitions", "1"]);
        if let Some(chunk) = chunk {
            command.args(["--stream-chunk-bytes", chunk]);
        }
        let output = command
            .arg(package.path())
            .stdin(Stdio::null())
            .output()
            .expect("run faber");
        assert!(
            output.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        output.stdout
    };
    assert_eq!(raw_run(None), raw_run(Some("1024")));
    let (whole, whole_stats) = run(None, "whole.json");
    let (streamed, streamed_stats) = run(Some("1024"), "streamed.json");
    assert_eq!(whole, streamed);
    assert!(
        whole.ends_with(b"5413\n4886135\n"),
        "unexpected tail: {}",
        String::from_utf8_lossy(&whole)
    );
    assert_eq!(whole_stats["device"]["stream"]["launches"], 0);
    assert!(whole_stats["device"]["stream"].get("chunk_bytes").is_none());
    assert!(
        streamed_stats["device"]["stream"]["chunk_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(
        streamed_stats["device"]["stream"]
            .get("inter_chunk_idle_ns")
            .is_none()
    );
    assert!(
        streamed_stats["device"]["stream"]["launches"]
            .as_u64()
            .unwrap()
            > 0,
        "{streamed_stats}"
    );
    assert!(
        streamed_stats["device"]["stream"]["chunks"]
            .as_u64()
            .unwrap()
            > 1,
        "{streamed_stats}"
    );

    assert_eq!(streamed_stats["device"]["uploads"], 0, "{streamed_stats}");
    assert_eq!(
        streamed_stats["device"]["uploaded_bytes"], 0,
        "{streamed_stats}"
    );
    assert!(whole_stats["device"]["uploads"].as_u64().unwrap() >= 1);

    // A real fault site forces the next kernel off the streaming route. Its
    // input is the streamed result, so ordinary binding must materialize it.
    let fault_kernel = r#"@ public
kernel copy_checked(tensor<i32, [1805]> x, mut tensor<i32, [1805]> y) → void ⇥ string {
    for from x at [i] thread lane let v {
        if v ≺ 0 {
            throw "negative lane"
        }
        y[[i]] ← v
    }
}

"#;
    let materialize_source = format!("{fault_kernel}{source}").replace(
        "    mut i32 checksum ← 0",
        "    mut tensor<i32, [1805]> z ← ti32[1805] {}\n    copy_checked(y, mut z)\n    mut i32 checksum ← 0",
    ).replace("print y[[i]]", "print z[[i]]")
     .replace("checksum + y[[i]]", "checksum + z[[i]]");
    fs::write(&source_path, materialize_source).expect("materialization source");
    let (materialized, materialized_stats) = run(Some("1024"), "materialized.json");
    assert_eq!(streamed, materialized);
    assert_eq!(
        materialized_stats["device"]["uploads"].as_u64().unwrap()
            - streamed_stats["device"]["uploads"].as_u64().unwrap(),
        1,
        "{materialized_stats}"
    );
    assert_eq!(
        materialized_stats["device"]["uploaded_bytes"]
            .as_u64()
            .unwrap()
            - streamed_stats["device"]["uploaded_bytes"].as_u64().unwrap(),
        7220,
        "{materialized_stats}"
    );
    assert!(
        materialized_stats["device"]["stream"]["fallbacks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["reason"] == "fault_record"),
        "{materialized_stats}"
    );
    fs::write(&source_path, source).expect("restore source");

    // The manifest enables streaming without a CLI flag; a larger CLI value
    // overrides it; 7220 <= 16384 invokes the single-transfer Off rule.
    let manifest_path = package.path().join("faber.toml");
    let manifest = fs::read_to_string(&manifest_path).expect("read manifest");
    fs::write(
        &manifest_path,
        format!("{manifest}\n[device]\nstream_chunk_bytes = 1024\n"),
    )
    .expect("write streaming manifest");
    let (manifest_output, manifest_stats) = run(None, "manifest.json");
    assert_eq!(whole, manifest_output);
    assert!(
        manifest_stats["device"]["stream"]["launches"]
            .as_u64()
            .unwrap()
            > 0,
        "{manifest_stats}"
    );
    let (override_output, override_stats) = run(Some("16384"), "override.json");
    assert_eq!(whole, override_output);
    assert_eq!(override_stats["device"]["stream"]["launches"], 0);
}

#[test]
fn cpu_streamed_read_write_lanes_preserve_input() {
    let package = tempfile::tempdir().expect("package directory");
    fs::create_dir(package.path().join("src")).expect("source directory");
    fs::write(
        package.path().join("faber.toml"),
        "[package]\nname = \"cpu-stream-in-place\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    ).expect("manifest");
    fs::write(
        package.path().join("src/main.fab"),
        r#"@ public
kernel increment(mut tensor<i32, [1805]> x) → void {
    for from x at [i] thread lane let v {
        x[[i]] ← v + 1
    }
}

main {
    mut tensor<i32, [1805]> x ← ti32[1805] {}
    for exclusive 1805 let i {
        x[[i]] ← (i * 3) ↦ i32
    }
    increment(mut x)
    mut i32 checksum ← 0
    for exclusive 1805 let i {
        checksum ← checksum + x[[i]]
    }
    print checksum
}
"#,
    )
    .expect("source");
    let run = |chunk: Option<&str>, name: &str| {
        let stats = package.path().join(name);
        let mut command = Command::new(crate::support::faber_bin::faber_bin());
        command.args([
            "run",
            "--device",
            "cpu",
            "--partitions",
            "1",
            "--stats-file",
        ]);
        command.arg(&stats);
        if let Some(chunk) = chunk {
            command.args(["--stream-chunk-bytes", chunk]);
        }
        let output = command
            .arg(package.path())
            .stdin(Stdio::null())
            .output()
            .expect("run faber");
        assert!(
            output.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let receipt: serde_json::Value =
            serde_json::from_slice(&fs::read(stats).expect("stats")).expect("stats JSON");
        let program = output
            .stdout
            .split_inclusive(|byte| *byte == b'\n')
            .filter(|line| !line.starts_with(b"device: "))
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        (program, receipt)
    };
    let (whole, whole_stats) = run(None, "whole.json");
    let (streamed, stats) = run(Some("1024"), "streamed.json");
    assert_eq!(whole, streamed);
    assert!(streamed.ends_with(b"4886135\n"));
    assert_eq!(whole_stats["device"]["stream"]["launches"], 0);
    assert!(
        stats["device"]["stream"]["launches"].as_u64().unwrap() > 0,
        "{stats}"
    );
    assert_eq!(stats["device"]["stream"]["h2d_bytes"], 7220, "{stats}");
    assert_eq!(stats["device"]["uploads"], 0, "{stats}");
}
