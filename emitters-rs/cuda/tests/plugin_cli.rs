//! End-to-end CLI integration tests for the `faber-emit-cuda` plugin binary.

use faber_emit_cuda::PtxPrinter;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::printer::{Artifact, Printer};
use radix_kir::program_codec::{encode_program, encode_programs};
use radix_kir::{Access, Determinism, KernelTier, Launch, Program, ScalarType, Size, Target};
use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_faber-emit-cuda"))
}

fn sample_add_program(name: &str, target: &Target) -> Program {
    let mut kernel = KernelBuilder::new(name);
    let a = kernel.buffer("a", ScalarType::F32, Access::Read);
    let b = kernel.buffer("b", ScalarType::F32, Access::Read);
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    let tid = expr::thread_x();
    let sum = expr::add(a.load(tid.clone()), b.load(tid.clone()));
    kernel.store(out.at(tid), sum);
    let mut program = ProgramBuilder::new(name, target, KernelTier::Default);
    program.determinism(Determinism::Bounded);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    program.build()
}

#[test]
fn capabilities_handshake_declares_kir_tier_and_sm80_profile() {
    let output = bin()
        .arg("capabilities")
        .output()
        .expect("run capabilities");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let caps: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("capabilities must be valid JSON");
    assert_eq!(caps["protocol_version"], 1);
    assert_eq!(caps["target"], "cuda");
    assert_eq!(caps["output_extension"], "ptx");
    assert_eq!(caps["input_tiers"], serde_json::json!(["kir"]));
    assert_eq!(caps["schema_versions"]["kir"], 1);
    assert_eq!(caps["kir_target"], "nvptx-sm80");
    assert_eq!(caps["kir_target_descriptor"]["id"], "nvptx-sm80");
    assert_eq!(caps["kir_target_descriptor"]["kind"], "nvptx");
    assert_eq!(caps["kir_target_descriptor"]["subgroup_width"], 32);
}

#[test]
fn emit_single_program_from_stdin_matches_ptx_printer_byte_for_byte() {
    let target = Target::nvptx_sm80();
    let program = sample_add_program("vec_add", &target);
    let expected = match PtxPrinter::nvptx()
        .print(&program, &target)
        .unwrap()
        .artifact
    {
        Artifact::Text(text) => text,
        Artifact::Bytes(_) => panic!("expected text PTX"),
    };

    let sexp = encode_program(&program, &target).expect("encode program");
    let fenced = format!("+++ toml\n\n+++ sexp kir\n{sexp}\n");

    let mut child = bin()
        .arg("emit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(fenced.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait emit");
    assert!(
        output.status.success(),
        "emit failed ({}): {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let actual = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert_eq!(
        actual, expected,
        "plugin PTX output must match PtxPrinter verbatim"
    );
}

#[test]
fn emit_multi_program_collection_and_json_mode() {
    let target = Target::nvptx_sm80();
    let p1 = sample_add_program("add_a", &target);
    let p2 = sample_add_program("add_b", &target);
    let expected_dispatch: Vec<_> = [&p1, &p2]
        .into_iter()
        .map(|program| {
            let printed = PtxPrinter::nvptx().print(program, &target).unwrap();
            serde_json::to_value(radix_kir::DispatchRecord::new(program, &printed).unwrap())
                .unwrap()
        })
        .collect();
    let sexp = encode_programs(&[(p1, target.clone()), (p2, target)]).expect("encode programs");
    let fenced = format!("+++ toml\n\n+++ sexp kir\n{sexp}\n");

    let mut child = bin()
        .args(["emit", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit --json");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(fenced.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait emit --json");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("valid JSON output");
    let items = parsed.as_array().expect("array of programs");
    assert_eq!(items.len(), 2);
    for (item, expected) in items.iter().zip(expected_dispatch) {
        assert_eq!(item["dispatch"], expected);
    }
    assert_eq!(items[0]["name"], "add_a");
    assert_eq!(items[0]["entries"], serde_json::json!(["kir_add_a"]));
    assert!(
        items[0]["ptx"]
            .as_str()
            .unwrap()
            .contains(".entry kir_add_a")
    );
    assert_eq!(items[1]["name"], "add_b");
    assert_eq!(items[1]["entries"], serde_json::json!(["kir_add_b"]));
    assert!(
        items[1]["ptx"]
            .as_str()
            .unwrap()
            .contains(".entry kir_add_b")
    );
}

#[test]
fn emit_refuses_wrong_target_with_structured_json_refusal_and_exit_2() {
    let metal = Target::metal();
    let program = sample_add_program("metal_only", &metal);
    let sexp = encode_program(&program, &metal).expect("encode metal program");
    let fenced = format!("+++ toml\n\n+++ sexp kir\n{sexp}\n");

    let mut child = bin()
        .arg("emit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(fenced.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait emit");
    assert_eq!(
        output.status.code(),
        Some(2),
        "expected exit 2 on target refusal"
    );
    assert!(output.stdout.is_empty());

    let refusal: serde_json::Value =
        serde_json::from_slice(&output.stderr).expect("stderr must be JSON refusal");
    assert_eq!(refusal["kind"], "target_refusal");
    assert_eq!(refusal["target"], "cuda");
}

#[test]
fn emit_refuses_missing_kir_section_with_exit_65() {
    let mut child = bin()
        .arg("emit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"+++ toml\n\n+++ sexp hir\n(artifact)\n")
        .unwrap();
    let output = child.wait_with_output().expect("wait emit");
    assert_eq!(
        output.status.code(),
        Some(65),
        "expected exit 65 on missing section"
    );
    let refusal: serde_json::Value =
        serde_json::from_slice(&output.stderr).expect("stderr must be JSON refusal");
    assert_eq!(refusal["kind"], "section");
    assert_eq!(refusal["issue"], "cuda_section_error");
}

#[test]
fn text_collection_shares_one_module_and_disambiguates_colliding_entries() {
    let target = Target::nvptx_sm80();
    let item = (sample_add_program("same", &target), target);
    let document = encode_programs(&[item.clone(), item]).unwrap();
    for include_kir in [false, true] {
        let text = faber_emit_cuda::document::emit_ptx_module(&document, include_kir).unwrap();
        for header in [".version ", ".target ", ".address_size "] {
            assert_eq!(text.matches(header).count(), 1, "{text}");
        }
        assert_eq!(
            text.matches("// === KIR (").count(),
            if include_kir { 2 } else { 0 }
        );
        let entries: std::collections::BTreeSet<_> = text
            .lines()
            .filter_map(|line| line.split_once(".entry ").map(|(_, entry)| entry))
            .collect();
        assert_eq!(entries.len(), 2);
    }
}
