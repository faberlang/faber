//! Run the real CLI across its process boundary with an isolated AIR consumer.
//! The external XLA suite checks the MLIR printer and numerical results.
use std::{fs, os::unix::fs::PermissionsExt, process::Command};

#[test]
fn stablehlo_emit_route_is_deterministic_and_refuses_host_code_before_dispatch() {
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("faber-emit-stablehlo");
    let receipt = dir.path().join("received");
    fs::write(&plugin, r#"#!/bin/sh
set -eu
if [ "$1" = capabilities ]; then
  echo '{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","input_tiers":["air"],"schema_versions":{"air":1},"standalone_air":true}'
  exit 0
fi
[ "$1" = emit ]
/bin/cat > "$RECEIPT"
/bin/cat "$RECEIPT"
"#).unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let run = |name: &str, source: &str| {
        Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .env("FABER_BARE_PLUGIN_DIR", dir.path())
            .env("HOME", dir.path())
            .env("PATH", dir.path())
            .env("RECEIPT", &receipt)
            .args(["emit", "--target", name, source])
            .output()
            .unwrap()
    };
    let input = dir.path().join("unit.fab");
    let path = input.to_str().unwrap();
    for extra in ["main {}", "fn host<T>(T x) → T { return x }"] {
        fs::write(
            &input,
            format!("@ faber lane \"air\"\nfn f(i32 x) → i32 {{ return x }}\n{extra}"),
        )
        .unwrap();
        let output = run("stablehlo", path);
        assert_eq!(output.status.code(), Some(65));
        assert!(output.stdout.is_empty() && !receipt.exists());
        let stderr = String::from_utf8_lossy(&output.stderr);
        let code = stderr.lines().find_map(|line| {
            line.strip_prefix("error[")?
                .split_once(']')
                .map(|(code, _)| code)
        });
        assert_eq!(code, Some("E1765"));
    }
    let sources = [
        "functio dense(tf32[2, 3] x, tf32[3, 4] w) → tf32[2, 4] { sit tf32[2, 4] z ← x ⋅ w\n redde z.softmax(axis 1) }",
        "functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] { redde x.rms_norm(axis 1, 1e-5, gamma) }",
        "@ faber backward \"loss_backward\"\nfunctio loss(tf32[5] x, tf32[5] y) → tf32[5] { redde x + y }",
        "functio step(tf32[4, 4] grid, tensor<i32, [4]> north, tensor<i32, [4]> south, tensor<i32, [4]> west, tensor<i32, [4]> east) → tf32[4, 4] {\n sit tf32[4, 4] n ← grid.gather(axis 0, north)\n sit tf32[4, 4] s ← grid.gather(axis 0, south)\n sit tf32[4, 4] w ← grid.gather(axis 1, west)\n sit tf32[4, 4] e ← grid.gather(axis 1, east)\n redde n + s + w + e\n}",
    ];
    for (index, source) in sources.iter().enumerate() {
        let text = format!("+++\nlocale = \"la\"\n+++\n@ faber lane \"air\"\n{source}\n");
        fs::write(&input, text).unwrap();
        let reference = run("stablehlo", path);
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        for alias in ["stablehlo", "tpu", "xla"] {
            let output = run(alias, path);
            assert!(output.status.success());
            assert_eq!(output.stdout, reference.stdout);
        }
        let air = run("air", path);
        assert!(
            air.status.success(),
            "{}",
            String::from_utf8_lossy(&air.stderr)
        );
        let doc = String::from_utf8(reference.stdout).unwrap();
        let bundled_air = doc
            .find("+++ sexp air\n")
            .map(|start| &doc[start..])
            .expect("bundled document must contain +++ sexp air section");
        assert_eq!(
            String::from_utf8(air.stdout).unwrap(),
            bundled_air,
            "emit --target air and emit --target stablehlo must produce byte-identical canonical AIR"
        );
        assert_eq!(doc.matches("+++ sexp air").count(), 1);
        assert!(doc.contains("(schema 1)"));
        assert!(doc.contains("(device false)"));
        if index == 2 {
            assert!(doc.contains("loss_backward"));
        }
    }
}

#[test]
fn stablehlo_library_dispatch_preserves_selection_and_refusals() {
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("faber-emit-stablehlo");
    let receipt = dir.path().join("received");
    fs::write(
        &plugin,
        r#"#!/bin/sh
set -eu
if [ "$1" = capabilities ]; then
  /bin/cat "$DESCRIPTOR"
  exit 0
fi
[ "$1" = emit ]
/bin/cat > "$RECEIPT"
/bin/cat "$RECEIPT"
"#,
    )
    .unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let descriptor = dir.path().join("descriptor");
    let set_descriptor = |text: &str| fs::write(&descriptor, text).unwrap();
    set_descriptor(
        r#"{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","input_tiers":["air"],"schema_versions":{"air":1},"standalone_air":true}"#,
    );
    let input = dir.path().join("library.fab");
    let run = |path: &std::path::Path| {
        let _ = fs::remove_file(&receipt);
        Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .env("FABER_BARE_PLUGIN_DIR", dir.path())
            .env("HOME", dir.path())
            .env("PATH", dir.path())
            .env("DESCRIPTOR", &descriptor)
            .env("RECEIPT", &receipt)
            .args(["emit", "--target", "stablehlo", "--library"])
            .arg(path)
            .output()
            .unwrap()
    };
    let mixed = "+++\nlocale = \"en\"\n+++\nfn host(i32 x) → i32 { return x }\n@ faber { lane = \"air\" }\nfn selected(tf32[2] x) → tf32[2] { return x + x }\nmain { let i32 x ← host(1) }\n";
    fs::write(&input, mixed).unwrap();
    let output = run(&input);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let doc = fs::read_to_string(&receipt).unwrap();
    assert!(doc.contains("selected"), "{doc}");
    assert!(!doc.contains("host"), "{doc}");
    assert_eq!(output.stdout, doc.as_bytes());

    fs::write(
        &input,
        "+++\nlocale = \"en\"\n+++\nfn host(i32 x) → i32 { return x }\nmain {}\n",
    )
    .unwrap();
    let output = run(&input);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("standalone AIR requires a concrete function")
    );
    assert!(output.stdout.is_empty() && !receipt.exists());

    fs::write(&input, "+++\nlocale = \"en\"\n+++\nfn host(tf32[2] x) → tf32[2] { return x + x }\n@ faber { lane = \"air\" }\nfn selected(tf32[2] x) → tf32[2] { return host(x) }\n").unwrap();
    let output = run(&input);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    let code = stderr.lines().find_map(|line| {
        let line = line.strip_prefix("error: ").unwrap_or(line);
        line.strip_prefix("error[")?
            .split_once(']')
            .map(|(code, _)| code)
    });
    assert_eq!(code, Some("E1610"));
    assert!(output.stdout.is_empty() && !receipt.exists());

    fs::write(&input, mixed).unwrap();
    for descriptor_text in [
        r#"{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","input_tiers":["air"],"schema_versions":{"air":1}}"#,
        r#"{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","input_tiers":["hir"],"schema_versions":{"hir":HIR_SCHEMA_FIXTURE}}"#,
    ] {
        set_descriptor(&descriptor_text.replace(
            "HIR_SCHEMA_FIXTURE",
            &radix_hir_fhir::SCHEMA_VERSION.to_string(),
        ));
        let output = run(&input);
        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(
                "stablehlo requires an emit-only MLIR plugin with standalone_air support"
            ),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty() && !receipt.exists());
    }
    let output = run(dir.path());
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--library is not supported for this target")
    );
    assert!(output.stdout.is_empty() && !receipt.exists());
}

#[test]
fn stablehlo_library_exports_only_air_and_rejects_empty_surface() {
    let dir = tempfile::tempdir().unwrap();
    let plugin = dir.path().join("faber-emit-stablehlo");
    fs::write(&plugin, r##"#!/bin/sh
set -eu
if [ "$1" = capabilities ]; then
  echo '{"protocol_version":1,"target":"stablehlo","output_extension":"mlir","input_tiers":["air"],"schema_versions":{"air":1},"standalone_air":true}'
  exit 0
fi
/bin/cat
"##).unwrap();
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).unwrap();
    let input = dir.path().join("unit.fab");
    fs::write(&input, "+++\nlocale = \"en\"\n+++\nfn host(i32 x) → i32 { return x }\n@ faber { lane = \"air\" }\nfn selected(tf32[2] x) → tf32[2] { return x + x }\nmain { let i32 x ← host(1) }\n").unwrap();
    let run = |library: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
        command
            .env("FABER_BARE_PLUGIN_DIR", dir.path())
            .env("HOME", dir.path())
            .env("PATH", dir.path())
            .args(["emit", "-t", "stablehlo"]);
        if library {
            command.arg("--library");
        }
        command.arg(&input).output().unwrap()
    };
    let strict = run(false);
    assert!(!strict.status.success());
    let stderr = String::from_utf8_lossy(&strict.stderr);
    let code = stderr.lines().find_map(|line| {
        line.strip_prefix("error[")?
            .split_once(']')
            .map(|(code, _)| code)
    });
    assert_eq!(code, Some("E1765"));
    let library = run(true);
    assert!(
        library.status.success(),
        "{}",
        String::from_utf8_lossy(&library.stderr)
    );
    let text = String::from_utf8(library.stdout).unwrap();
    assert!(text.contains("selected"), "{text}");
    assert!(!text.contains("host"), "{text}");
    // The omitted host function may use types that the AIR wire cannot carry.
    fs::write(&input, "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio host(inf x) → inf { redde x }\n@ faber lane \"air\"\nfunctio selected(tf32[2] x) → tf32[2] { redde x + x }\nincipit {}\n").unwrap();
    let library = run(true);
    assert!(
        library.status.success(),
        "{}",
        String::from_utf8_lossy(&library.stderr)
    );
    let text = String::from_utf8(library.stdout).unwrap();
    assert!(text.contains("selected"));
    assert!(!text.contains("host"));
    // An exported function cannot retain a call to an omitted host function.
    fs::write(&input, "+++\nlocale = \"en\"\n+++\nfn host(i32 x) → i32 { return x }\n@ faber { lane = \"air\" }\nfn selected(i32 x) → i32 { return host(x) }\nmain {}\n").unwrap();
    assert!(!run(true).status.success());
    // The same type on the exported surface must still fail closed.
    fs::write(&input, "+++ toml\nlocale = \"la\"\n\n+++ faber\n@ faber lane \"air\"\nfunctio selected(inf x) → inf { redde x }\n").unwrap();
    assert!(!run(true).status.success());
    fs::write(&input, "+++\nlocale = \"en\"\n+++\nmain {}\n").unwrap();
    assert!(!run(true).status.success());
}
