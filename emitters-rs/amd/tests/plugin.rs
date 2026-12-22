use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use std::io::Write;
use std::process::{Command, Stdio};

fn fixture() -> (String, radix_kir::Program, Target) {
    let target = Target::amdgcn_gfx942();
    let mut kernel = KernelBuilder::new("k");
    let lhs = kernel.buffer("x", ScalarType::F32, Access::Read);
    let rhs = kernel.buffer("z", ScalarType::F32, Access::Read);
    let out = kernel.buffer("y", ScalarType::F32, Access::Write);
    kernel.store(
        out.at(expr::thread_x()),
        expr::add(lhs.load(expr::thread_x()), rhs.load(expr::thread_x())),
    );
    let mut builder = ProgramBuilder::new("t", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let program = builder.build();
    let doc = radix_kir::program_codec::encode_program(&program, &target).unwrap();
    (doc, program, target)
}

fn run(args: &[&str], input: &str) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-amd"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn llvm_and_direct_cli_match_snapshot_printers() {
    let (doc, program, target) = fixture();
    let llvm = radix_kir_llvm::LlvmPrinter::amdgcn_gfx942()
        .print(&program, &target)
        .unwrap();
    let direct = radix_amd_gfx942::AmdDirectPrinter::gfx942()
        .print(&program, &target)
        .unwrap();
    let output = run(&["emit"], &doc);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        llvm.artifact.text().unwrap()
    );
    let output = run(&["emit", "--direct"], &doc);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let radix_kir::Artifact::Bytes(expected) = direct.artifact else {
        panic!("expected bytes")
    };
    assert_eq!(output.stdout, expected);
    assert!(output.stdout.starts_with(b"\x7fELF"));
    let llvm_record = radix_kir::DispatchRecord::new(&program, &llvm).unwrap();
    let direct = faber_emit_amd::document::emit_direct_document(&doc).unwrap();
    assert_eq!(direct[0].dispatch, llvm_record);
    let output = run(&["emit", "--direct", "--json"], &doc);
    assert!(output.status.success());
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json[0]["hsaco"], serde_json::to_value(&expected).unwrap());
    assert_eq!(
        json[0]["dispatch"],
        serde_json::to_value(&llvm_record).unwrap()
    );
}

#[test]
fn malformed_input_refuses_with_no_output() {
    let output = run(&["emit"], "+++ sexp kir\n(kir bad)");
    assert_eq!(output.status.code(), Some(65));
    assert_eq!(output.stdout, Vec::<u8>::new());
    let refusal: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(refusal["target"], "amd");
}

#[test]
fn capabilities_describe_snapshot_profile() {
    let output = run(&["capabilities"], "");
    assert!(output.status.success());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["target"], "amd");
    assert_eq!(value["kir_target"], "amdgcn-gfx942");
    assert_eq!(
        value["schema_versions"]["kir"],
        radix_kir::program_codec::SCHEMA_VERSION
    );
}

#[test]
fn multiple_programs_require_json_for_artifacts() {
    let (_, program, target) = fixture();
    let doc = radix_kir::program_codec::encode_programs(&[
        (program.clone(), target.clone()),
        (program, target),
    ])
    .unwrap();
    let refused = run(&["emit"], &doc);
    assert!(!refused.status.success());
    assert_eq!(refused.stdout, Vec::<u8>::new());
    let output = run(&["emit", "--json"], &doc);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json.as_array().unwrap().len(), 2);
    assert!(
        json[0]["llvm_ir"]
            .as_str()
            .unwrap()
            .contains("amdgpu_kernel")
    );
}

#[test]
fn direct_mode_refusals_report_not_yet_category_and_feature() {
    let target = Target::amdgcn_gfx942();

    let mut group_kernel = KernelBuilder::new("k");
    let x = group_kernel.buffer("x", ScalarType::F32, Access::Read);
    let y = group_kernel.buffer("y", ScalarType::F32, Access::Write);
    let group = radix_kir::ir::Expr::GroupId(radix_kir::ir::Axis::Y);
    group_kernel.store(y.at(group.clone()), x.load(group));
    let mut pb = ProgramBuilder::new("t", &target, KernelTier::Default);
    pb.stage(
        group_kernel.finish(),
        Launch::linear(Size::lit(64), Size::lit(1)),
    );
    let doc = radix_kir::program_codec::encode_program(&pb.build(), &target).unwrap();
    let output = run(&["emit", "--direct", "--json"], &doc);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let refusal: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(refusal["kind"], "target_refusal");
    assert_eq!(refusal["category"], "not_yet");
    assert_eq!(refusal["target"], "amd");
    assert!(
        refusal["shape"].as_str().unwrap().contains("GroupId(Y)"),
        "{refusal}"
    );

    let mut bool_kernel = KernelBuilder::new("choose");
    let flag = bool_kernel.scalar("negate", ScalarType::Bool);
    let out = bool_kernel.buffer("out", ScalarType::Bool, Access::Write);
    bool_kernel.store(out.at(expr::thread_x()), flag);
    let mut pb = ProgramBuilder::new("t", &target, KernelTier::Default);
    pb.stage(
        bool_kernel.finish(),
        Launch::linear(Size::lit(64), Size::lit(1)),
    );
    let doc = radix_kir::program_codec::encode_program(&pb.build(), &target).unwrap();
    let output = run(&["emit", "--direct", "--json"], &doc);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let refusal: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(refusal["kind"], "target_refusal");
    assert_eq!(refusal["category"], "not_yet");
    let shape = refusal["shape"].as_str().unwrap();
    assert!(shape.contains("negate"), "{refusal}");
    assert!(shape.contains("amdgcn-gfx942"), "{refusal}");
}

#[test]
fn hsaco_json_flag_combination_is_accepted_and_invalid_combos_refused() {
    let invalid = run(&["emit", "--hsaco", "--direct"], "+++ sexp kir\n(kir bad)");
    assert_eq!(invalid.status.code(), Some(64));

    let bad_kir = run(&["emit", "--hsaco", "--json"], "+++ sexp kir\n(kir bad)");
    assert_eq!(bad_kir.status.code(), Some(65));
    assert!(bad_kir.stdout.is_empty());
}
