//! CLI-level KIR document emission, including both output destinations.
#![cfg(all(feature = "run", feature = "device", feature = "device-runtime"))]

use std::process::Command;

#[test]
fn kir_cli_documents_round_trip_profile_on_stdout_and_file() {
    let entry = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product/kernel-scale-add");
    let temp = tempfile::tempdir().expect("temporary output directory");
    for profile in ["metal", "cranelift"] {
        let expected = radix_kir::Target::builtin(&radix_kir::TargetId::new(profile))
            .expect("built-in target");
        let output_path = temp.path().join(format!("{profile}.kir"));
        let mut documents = Vec::new();
        for file in [false, true] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_faber"));
            command.args(["emit", "--target", "kir", "--kir-target", profile]);
            if file {
                command.arg("-o").arg(&output_path);
            }
            let output = command.arg(&entry).output().expect("run faber emit");
            assert!(
                output.status.success(),
                "{profile}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let text = if file {
                assert!(
                    output.stdout.is_empty(),
                    "file output must not write to stdout"
                );
                std::fs::read_to_string(&output_path).expect("read emitted file")
            } else {
                String::from_utf8(output.stdout).expect("UTF-8 stdout")
            };
            assert!(
                !text.is_empty() && text.ends_with('\n'),
                "{profile}: missing documents"
            );
            let split = radix::module::driver::split_frontmatter(&text).expect("valid .fab");
            assert!(split.is_ir_only());
            let section = text
                .strip_prefix("+++ toml\n\n+++ sexp kir\n")
                .expect("IR-only .fab sections");
            assert_eq!(split.kir_section().expect("KIR section").content, section);
            assert!(!section.is_empty(), "{profile}: missing KIR programs");
            let programs = radix_kir::program_codec::decode_programs(section)
                .unwrap_or_else(|error| panic!("{profile}: {error}"));
            assert!(programs.len() > 1, "{profile}: expected multiple kernels");
            for (_, target) in &programs {
                assert_eq!(*target, expected, "{profile}: selected profile");
            }
            assert_eq!(
                radix_kir::program_codec::encode_programs(&programs).unwrap(),
                section.trim_end()
            );
            documents.push(text);
        }
        assert_eq!(
            documents[0], documents[1],
            "{profile}: output destinations differ"
        );
    }
}

#[test]
fn kir_cli_without_kernels_refuses_empty_ir_document() {
    let temp = tempfile::tempdir().expect("temporary source directory");
    let entry = temp.path().join("main.fab");
    std::fs::write(&entry, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n")
        .expect("write source");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "--target", "kir", "--kir-target", "cranelift"])
        .arg(entry)
        .output()
        .expect("run faber emit");
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("no device kernels"));
}

/// The KIR route is a package-analysis route, so it must resolve provider imports
/// through the shared emit CLI's `--library-home` override exactly as the package
/// `emit` route does. Without the flag the provider is absent and the run refuses;
/// with it the documents are emitted.
#[test]
fn kir_cli_resolves_provider_imports_through_the_library_home_flag() {
    let work = tempfile::tempdir().expect("temporary workspace");
    let home = work.path().join("vendor");
    write_provider(&home);
    let consumer = work.path().join("consumer");
    write_consumer(&consumer, None);

    let without_flag = faber()
        .args(["emit", "--target", "kir", "--kir-target", "cranelift"])
        .arg(&consumer)
        .current_dir(work.path())
        .output()
        .expect("run faber emit without --library-home");
    assert!(
        !without_flag.status.success(),
        "an absent provider must refuse: {}",
        String::from_utf8_lossy(&without_flag.stderr)
    );
    assert!(
        without_flag.stdout.is_empty(),
        "a refused run must not write a partial document"
    );

    let with_flag = faber()
        .args(["emit", "--target", "kir", "--kir-target", "cranelift"])
        .args(["--library-home"])
        .arg(&home)
        .arg(&consumer)
        .current_dir(work.path())
        .output()
        .expect("run faber emit with --library-home");
    assert!(
        with_flag.status.success(),
        "the KIR route must resolve provider imports through --library-home: {}",
        String::from_utf8_lossy(&with_flag.stderr)
    );
    assert_kir_document(&with_flag.stdout);
}

/// The same route without the flag: the nearest manifest's `[paths] library_home`
/// selects the provider, and an explicit `--library-home` still wins over a broken
/// manifest home.
#[test]
fn kir_cli_resolves_manifest_library_home_and_flag_overrides_it() {
    let work = tempfile::tempdir().expect("temporary workspace");
    let manifest_home = work.path().join("manifest-home");
    let consumer = manifest_home.join("consumer");
    write_provider(&consumer.join("vendor"));
    write_consumer(&consumer, Some("vendor"));

    let output = faber()
        .args(["emit", "--target", "kir", "--kir-target", "cranelift"])
        .arg(&consumer)
        .current_dir(work.path())
        .output()
        .expect("run faber emit through the manifest library home");
    assert!(
        output.status.success(),
        "the KIR route must resolve the manifest's [paths] library_home: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_kir_document(&output.stdout);

    let flag_home = work.path().join("flag-home");
    write_provider(&flag_home);
    let broken = work.path().join("broken-manifest");
    write_consumer(&broken, Some("missing-home"));
    let output = faber()
        .args(["emit", "--target", "kir", "--kir-target", "cranelift"])
        .args(["--library-home"])
        .arg(&flag_home)
        .arg(&broken)
        .current_dir(work.path())
        .output()
        .expect("run faber emit with an overriding --library-home");
    assert!(
        output.status.success(),
        "--library-home must win over a broken manifest home on the KIR route: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_kir_document(&output.stdout);
}

fn faber() -> Command {
    Command::new(env!("CARGO_BIN_EXE_faber"))
}

fn write(path: &std::path::Path, contents: &str) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create parent");
    }
    std::fs::write(path, contents).expect("write file");
}

/// A provider checkout named by the `gradus` specifier under `home`.
fn write_provider(home: &std::path::Path) {
    write(
        &home.join("gradus/faber.toml"),
        "[package]\nname = \"gradus\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"gradus\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    );
    write(
        &home.join("gradus/src/gradient.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn marker() \u{2192} int {\n    return 1\n}\n",
    );
}

/// A package importing the provider, with one device kernel so the route
/// emits a non-empty document. `library_home` is the manifest key's value.
fn write_consumer(root: &std::path::Path, library_home: Option<&str>) {
    let home_row =
        library_home.map_or_else(String::new, |home| format!("library_home = \"{home}\"\n"));
    write(
        &root.join("faber.toml"),
        &format!(
            "[package]\nname = \"consumer\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n{home_row}"
        ),
    );
    write(
        &root.join("src/main.fab"),
        concat!(
            "+++\nlocale = \"en\"\n+++\n\n",
            "import from \"gradus:gradient\" let gradient\n\n",
            "@ public\n",
            "kernel fill<size N>(mut tensor<i32, [N]> out) \u{2192} void {\n",
            "    for from out at [i] thread lane let old {\n",
            "        out[[i]] \u{2190} (13 * i + 7) % 1000 \u{21a6} i32\n",
            "    }\n",
            "}\n\n",
            "main {\n",
            "    let size N \u{2190} 4\n",
            "    mut tensor<i32, [size N]> out \u{2190} ti32[size N] {}\n",
            "    fill(mut out)\n",
            "    print out[[0]]\n",
            "}\n",
        ),
    );
}

fn assert_kir_document(stdout: &[u8]) {
    let text = String::from_utf8(stdout.to_vec()).expect("UTF-8 KIR stdout");
    let section = text
        .strip_prefix("+++ toml\n\n+++ sexp kir\n")
        .expect("IR-only KIR document header");
    assert!(!section.is_empty(), "the KIR document must carry programs");
}
