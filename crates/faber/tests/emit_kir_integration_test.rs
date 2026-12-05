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
