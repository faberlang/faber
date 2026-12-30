use faber_emitter_api::{
    AmdOutputMode, EmitterError, EmitterOptions, EmitterPayload, EmitterRequest, InProcessEmitter,
    OutputFormat,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};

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

fn run_emit(input: &str, options: EmitterOptions) -> Result<EmitterPayload, EmitterError> {
    faber_emit_amd::PLUGIN.execute(EmitterRequest::emit_document(input).with_options(options))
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
    let output = run_emit(&doc, EmitterOptions::default()).unwrap();
    assert_eq!(
        String::from_utf8(output.bytes).unwrap(),
        llvm.artifact.text().unwrap()
    );
    let output = run_emit(
        &doc,
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Direct),
            ..EmitterOptions::default()
        },
    )
    .unwrap();
    let radix_kir::Artifact::Bytes(expected) = direct.artifact else {
        panic!("expected bytes")
    };
    assert_eq!(output.bytes, expected);
    assert!(output.bytes.starts_with(b"\x7fELF"));
    let llvm_record = radix_kir::DispatchRecord::new(&program, &llvm).unwrap();
    let direct = faber_emit_amd::document::emit_direct_document(&doc).unwrap();
    assert_eq!(direct[0].dispatch, llvm_record);
    let output = run_emit(
        &doc,
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Direct),
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        },
    )
    .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&output.bytes).unwrap();
    assert_eq!(json[0]["hsaco"], serde_json::to_value(&expected).unwrap());
    assert_eq!(
        json[0]["dispatch"],
        serde_json::to_value(&llvm_record).unwrap()
    );
}

#[test]
fn malformed_input_refuses_with_no_output() {
    let err = run_emit("+++ sexp kir\n(kir bad)", EmitterOptions::default()).unwrap_err();
    assert_eq!(err.status(), 65);
    let refusal: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes()).unwrap();
    assert_eq!(refusal["target"], "amd");
}

#[test]
fn capabilities_describe_snapshot_profile() {
    let json = faber_emit_amd::PLUGIN.capabilities_json().unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["target"], "amd");
    assert_eq!(value["kir_target"], "amdgcn-gfx942");
    assert_eq!(
        value["schema_versions"]["kir"],
        radix_kir::program_codec::SCHEMA_VERSION
    );
}

#[test]
fn multiple_programs_merge_in_text_mode_and_split_in_json_mode() {
    let (_, program, target) = fixture();
    let doc = radix_kir::program_codec::encode_programs(&[
        (program.clone(), target.clone()),
        (program, target),
    ])
    .unwrap();
    let text_output = run_emit(&doc, EmitterOptions::default()).unwrap();
    let text = String::from_utf8(text_output.bytes).unwrap();
    assert_eq!(text.matches("target datalayout = ").count(), 1, "{text}");
    assert_eq!(text.matches("target triple = ").count(), 1, "{text}");
    assert_eq!(text.matches("attributes #0 = ").count(), 1, "{text}");
    assert_eq!(
        text.matches("define amdgpu_kernel void @").count(),
        2,
        "{text}"
    );
    assert!(text.contains("define amdgpu_kernel void @kir_k("), "{text}");
    assert!(
        text.contains("define amdgpu_kernel void @kir_k_2("),
        "{text}"
    );

    let kir_output = run_emit(
        &doc,
        EmitterOptions {
            output_format: OutputFormat::Kir,
            ..EmitterOptions::default()
        },
    )
    .unwrap();
    let kir_text = String::from_utf8(kir_output.bytes).unwrap();
    assert_eq!(
        kir_text.matches("; === KIR (t) ===").count(),
        2,
        "{kir_text}"
    );
    assert_eq!(
        kir_text.matches("target triple = ").count(),
        1,
        "{kir_text}"
    );

    let output = run_emit(
        &doc,
        EmitterOptions {
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        },
    )
    .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&output.bytes).unwrap();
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
    let err = run_emit(
        &doc,
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Direct),
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.status(), 2);
    let refusal: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes()).unwrap();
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
    let err = run_emit(
        &doc,
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Direct),
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(err.status(), 2);
    let refusal: serde_json::Value = serde_json::from_slice(&err.to_stderr_bytes()).unwrap();
    assert_eq!(refusal["kind"], "target_refusal");
    assert_eq!(refusal["category"], "not_yet");
    let shape = refusal["shape"].as_str().unwrap();
    assert!(shape.contains("negate"), "{refusal}");
    assert!(shape.contains("amdgcn-gfx942"), "{refusal}");
}

#[test]
fn hsaco_json_flag_combination_is_accepted_and_invalid_combos_refused() {
    let invalid = run_emit(
        "+++ sexp kir\n(kir bad)",
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Hsaco),
            output_format: OutputFormat::Kir,
            ..EmitterOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(invalid.status(), 64);

    let bad_kir = run_emit(
        "+++ sexp kir\n(kir bad)",
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Hsaco),
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(bad_kir.status(), 65);
}

#[test]
fn sealed_ir_matches_document_byte_for_byte() {
    assert!(faber_emit_amd::PLUGIN.supports_sealed_ir());
    let (doc, program, target) = fixture();
    let batch = vec![(program, target)];

    for options in [
        EmitterOptions::default(),
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Direct),
            ..EmitterOptions::default()
        },
        EmitterOptions {
            amd_mode: Some(AmdOutputMode::Direct),
            output_format: OutputFormat::Json,
            ..EmitterOptions::default()
        },
    ] {
        let doc_out = run_emit(&doc, options.clone()).expect("document emit");
        let sealed_out = faber_emit_amd::PLUGIN
            .execute(EmitterRequest::emit_sealed_ir(&batch).with_options(options))
            .expect("sealed emit");
        assert_eq!(sealed_out.bytes, doc_out.bytes);
    }

    let bad = faber_emit_amd::PLUGIN
        .execute(EmitterRequest::emit_sealed_ir(&42u32))
        .expect_err("wrong sealed IR type must refuse");
    assert_eq!(bad.status(), 64);
}
