//! End-to-end CLI integration tests for the `faber-emit-metal` plugin binary.

use faber_emit_metal::kir::MetalPrinter;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::printer::{Artifact, Printer};
use radix_kir::program_codec::{encode_program, encode_programs};
use radix_kir::{Access, Determinism, KernelTier, Launch, Program, ScalarType, Size, Target};
use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_faber-emit-metal"))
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
fn capabilities_handshake_declares_kir_tier_and_metal_profile() {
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
    assert_eq!(caps["target"], "metal");
    assert_eq!(caps["output_extension"], "metal");
    assert_eq!(caps["input_tiers"], serde_json::json!(["kir"]));
    assert_eq!(caps["schema_versions"]["kir"], 1);
    assert_eq!(caps["kir_target"], "metal");
    assert_eq!(caps["kir_target_descriptor"]["id"], "metal");
    assert_eq!(caps["kir_target_descriptor"]["kind"], "metal");
    assert_eq!(caps["kir_target_descriptor"]["subgroup_width"], 32);
}

#[test]
fn emit_single_program_from_stdin_matches_metal_printer_byte_for_byte() {
    let target = Target::metal();
    let program = sample_add_program("vec_add", &target);
    let expected = match MetalPrinter.print(&program, &target).unwrap().artifact {
        Artifact::Text(text) => text,
        Artifact::Bytes(_) => panic!("expected text MSL"),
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
        "plugin MSL output must match MetalPrinter verbatim"
    );
}

#[test]
fn emit_multi_program_collection_and_json_mode() {
    let target = Target::metal();
    let p1 = sample_add_program("add_a", &target);
    let p2 = sample_add_program("add_b", &target);
    let expected_dispatch: Vec<_> = [&p1, &p2]
        .into_iter()
        .map(|program| {
            let printed = MetalPrinter.print(program, &target).unwrap();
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
    assert!(items[0]["msl"].as_str().unwrap().contains("kernel void "));
    assert_eq!(items[1]["name"], "add_b");
    assert!(items[1]["msl"].as_str().unwrap().contains("kernel void "));
}

#[test]
fn emit_refuses_wrong_target_with_structured_json_refusal_and_exit_2() {
    let cuda = Target::nvptx_sm80();
    let program = sample_add_program("cuda_only", &cuda);
    let sexp = encode_program(&program, &cuda).expect("encode cuda program");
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
    assert_eq!(refusal["target"], "metal");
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
    assert_eq!(refusal["issue"], "metal_section_error");
}

#[test]
fn text_collection_shares_one_library_and_disambiguates_colliding_entries() {
    let target = Target::metal();
    let item = (sample_add_program("same", &target), target);
    let document = encode_programs(&[item.clone(), item]).unwrap();
    let text = faber_emit_metal::document::emit_msl_module(&document, false).unwrap();
    assert_eq!(text.matches("#include <metal_stdlib>").count(), 1);
    let entries: std::collections::BTreeSet<_> = text
        .lines()
        .filter_map(|line| {
            line.strip_prefix("kernel void ")
                .and_then(|rest| rest.split('(').next())
        })
        .collect();
    assert_eq!(entries.len(), 2);
}

#[test]
fn emit_module_json_batches_into_one_library_with_isolated_programs() {
    let target = Target::metal();
    let p1 = sample_add_program("same", &target);
    let p2 = sample_add_program("same", &target);
    let mut expected_module = faber_emit_metal::kir::MetalModule::default();
    let out1 = MetalPrinter
        .print_into(&mut expected_module, &p1, &target)
        .unwrap();
    let out2 = MetalPrinter
        .print_into(&mut expected_module, &p2, &target)
        .unwrap();
    let expected_d1 =
        serde_json::to_value(radix_kir::DispatchRecord::new(&p1, &out1).unwrap()).unwrap();
    let expected_d2 =
        serde_json::to_value(radix_kir::DispatchRecord::new(&p2, &out2).unwrap()).unwrap();
    let sexp = encode_programs(&[(p1, target.clone()), (p2, target)]).unwrap();
    let fenced = format!("+++ sexp kir\n{sexp}\n");

    let mut child = bin()
        .args(["emit", "--module", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit --module --json");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(fenced.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait emit --module --json");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("valid module JSON");
    assert_eq!(parsed["msl"].as_str().unwrap(), expected_module.text());
    assert_eq!(
        parsed["entries"],
        serde_json::json!(["kir_same", "kir_same_2"])
    );
    let programs = parsed["programs"].as_array().expect("programs array");
    assert_eq!(programs.len(), 2);
    assert_eq!(programs[0]["dispatch"], expected_d1);
    assert_eq!(programs[1]["dispatch"], expected_d2);
    assert_eq!(programs[0]["isolated_msl"], expected_module.text_of(0..1));
    assert_eq!(programs[1]["isolated_msl"], expected_module.text_of(1..2));
    assert_eq!(programs[0]["kernel_start"], 0);
    assert_eq!(programs[0]["kernel_end"], 1);
    assert_eq!(programs[1]["kernel_start"], 1);
    assert_eq!(programs[1]["kernel_end"], 2);
}

#[test]
fn emit_json_with_taken_entry_disambiguates_and_capability_refusal_is_structured() {
    let target = Target::metal();
    let p = sample_add_program("same", &target);
    let sexp = encode_program(&p, &target).unwrap();
    let fenced = format!("+++ sexp kir\n{sexp}\n");

    let mut child = bin()
        .args(["emit", "--json", "--taken", "kir_same"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit --json --taken");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(fenced.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait emit --json --taken");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid JSON");
    let items = parsed.as_array().expect("array");
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["entries"], serde_json::json!(["kir_same_2"]));
    assert!(
        items[0]["msl"]
            .as_str()
            .unwrap()
            .contains("kernel void kir_same_2(")
    );

    // A valid KIR construct MetalPrinter refuses (e.g. an integer shift) returns exit 2 + structured JSON.
    let mut k = KernelBuilder::new("shift_kernel");
    let a = k.buffer("a", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let tid = expr::thread_x();
    k.store(
        out.at(tid.clone()),
        expr::shl(a.load(tid), expr::lit_int(ScalarType::I32, 1)),
    );
    let mut shift_prog = ProgramBuilder::new("shift_kernel", &target, KernelTier::Default);
    shift_prog.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    let shift_sexp = encode_program(&shift_prog.build(), &target).unwrap();
    let shift_fenced = format!("+++ sexp kir\n{shift_sexp}\n");

    let mut child = bin()
        .args(["emit", "--json"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn emit shift");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(shift_fenced.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait emit shift");
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let refusal: serde_json::Value =
        serde_json::from_slice(&output.stderr).expect("valid refusal JSON");
    assert_eq!(refusal["kind"], "target_refusal");
    assert_eq!(refusal["category"], "not_yet");
    assert_eq!(refusal["target"], "metal");

    // Capability refusal maps to `msl_capability_refused` so callers distinguish it from defects.
    let mut k = KernelBuilder::new("f64_copy");
    let a = k.buffer("a", ScalarType::F64, Access::Read);
    let out = k.buffer("out", ScalarType::F64, Access::Write);
    k.store(out.at(expr::thread_x()), a.load(expr::thread_x()));
    let mut f64_prog = ProgramBuilder::new("f64_copy", &target, KernelTier::Default);
    f64_prog.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    let missing = radix_kir::capability::report(&f64_prog.build(), &target);
    assert!(!missing.is_supported());
    let (cap_refusal, cap_code) = faber_emit_metal::protocol::Refusal::from_emit_error(
        &faber_emit_metal::document::EmitError::Print {
            program: "f64_copy".to_owned(),
            error: radix_kir::printer::PrintError::Refused { missing },
        },
    );
    assert_eq!(cap_refusal.kind, "target_refusal");
    assert_eq!(cap_refusal.category, "unsupported");
    assert_eq!(cap_refusal.issue, "msl_capability_refused");
    assert_eq!(
        cap_code,
        std::process::ExitCode::from(faber_emit_metal::protocol::EXIT_TARGET_REFUSAL)
    );
}
