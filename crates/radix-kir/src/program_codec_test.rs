use super::*;
use crate::build::{KernelBuilder, ProgramBuilder};
use crate::{Expr, KernelTier, Launch, Param, ScalarType, Size};

// Construct syntactically valid wire documents without the encoder's validation.
fn document(program: Program, target: &Target) -> String {
    let wire = Wire {
        schema: SCHEMA_VERSION,
        target: encode_target(target).unwrap(),
        program,
    };
    let mut text = String::from("(kir ");
    emit(&serde_json::to_value(wire).unwrap(), &mut text).unwrap();
    text.push(')');
    text
}

#[test]
fn program_codec_decode_rejects_invalid_stages_and_assumptions() {
    let target = Target::cranelift();
    let mut kernel = KernelBuilder::new("k");
    kernel.param(Param::Scalar {
        name: "n".into(),
        ty: ScalarType::U32.into(),
    });
    kernel.assumptions(vec![Expr::compare(
        crate::ir::CompareOp::Ge,
        Expr::ScalarOf("n".into()),
        Expr::u32(1),
    )]);
    let mut builder = ProgramBuilder::new("p", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let valid = builder.build();
    assert!(decode_program(&document(valid.clone(), &target)).is_ok());
    let wire = Wire {
        schema: SCHEMA_VERSION,
        target: encode_target(&target).unwrap(),
        program: valid.clone(),
    };
    let mut missing = serde_json::to_value(&wire).unwrap();
    missing["program"]
        .as_object_mut()
        .unwrap()
        .remove("selection");
    let mut text = String::from("(kir ");
    emit(&missing, &mut text).unwrap();
    text.push(')');
    assert!(decode_program(&text).is_err());
    let mut extra = serde_json::to_value(&wire).unwrap();
    extra["program"]["unexpected"] = true.into();
    let mut text = String::from("(kir ");
    emit(&extra, &mut text).unwrap();
    text.push(')');
    assert!(decode_program(&text).is_err());
    let mut wrong = valid.clone();
    let binding = crate::param::ExtentBinding {
        logical: ("a".into(), 0),
        physical: ("a".into(), 0),
    };
    wrong.extent_map.entries = vec![binding.clone(), binding];
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    wrong.target.0 = "wrong-device".into();
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    let mut later = wrong.stages[0].clone();
    later.launch.workgroup[0] = Size::lit(0);
    wrong.stages.push(later);
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    let crate::StageWork::Kernel(k) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    k.private.push(crate::program::PrivateArray {
        name: "lut".into(),
        elem: ScalarType::U32.into(),
        len: Size::lit(2),
        max_len: None,
        init: Some(vec![crate::ir::Constant::Int {
            ty: ScalarType::U32,
            value: 1,
        }]),
    });
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    wrong.stages[0].launch.workgroup[0] = Size::lit(0);
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    let crate::StageWork::Kernel(k) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    k.signature.clear();
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    let crate::StageWork::Kernel(k) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    k.assumptions = vec![Expr::u32(1)];
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid;
    let crate::StageWork::Kernel(k) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    k.assumptions = vec![Expr::compare(
        crate::ir::CompareOp::Ge,
        Expr::ScalarOf("absent".into()),
        Expr::u32(1),
    )];
    assert!(decode_program(&document(wrong, &target)).is_err());
}

#[test]
fn program_codec_decode_rejects_invalid_routine_parameters() {
    use crate::param::Access;
    use crate::program::{RoutineCall, RoutineOp};
    let mut target = Target::cranelift();
    target.routines = crate::target::accelerate_routines();
    let call = RoutineCall {
        name: "gemm".into(),
        params: vec![
            Param::buffer("a", ScalarType::F32, Access::Read),
            Param::buffer("b", ScalarType::F32, Access::Read),
            Param::buffer("out", ScalarType::F32, Access::Write),
        ],
        op: RoutineOp::Gemm {
            left: "a".into(),
            right: "b".into(),
            out: "out".into(),
            m: Size::lit(2),
            k: Size::lit(3),
            n: Size::lit(4),
        },
    };
    let mut builder = ProgramBuilder::new("gemm", &target, KernelTier::Default);
    builder.routine(call, Launch::linear(Size::lit(1), Size::lit(1)));
    let valid = builder.build();
    assert!(decode_program(&document(valid.clone(), &target)).is_ok());
    let mut wrong = valid.clone();
    let crate::StageWork::Routine(call) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    call.params.push(call.params[0].clone());
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    let crate::StageWork::Routine(call) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    call.params[0] = Param::buffer("a", ScalarType::U32, Access::Read);
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid.clone();
    let crate::StageWork::Routine(call) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    call.params[1] = Param::buffer("b", ScalarType::F32, Access::Write);
    assert!(decode_program(&document(wrong, &target)).is_err());
    let mut wrong = valid;
    let crate::StageWork::Routine(call) = &mut wrong.stages[0].work else {
        unreachable!()
    };
    call.params.push(Param::extent("a", 0));
    assert!(decode_program(&document(wrong, &target)).is_err());
}

#[test]
fn program_codec_round_trips_legalized_arithmetic_and_rejects_invalid_stages() {
    use crate::ir::{ArithOp, Stmt, StorePolicy};
    use crate::param::Access;
    let target = Target::cranelift();
    let mut kernel = KernelBuilder::new("arithmetic");
    let input = kernel.buffer("input", ScalarType::I64, Access::Read);
    let output = kernel.buffer("output", ScalarType::I64, Access::Write);
    let x = kernel.bind(input.load(Expr::u32(0)));
    kernel.store(
        output.at(Expr::u32(0)),
        Expr::arith(ArithOp::Add, x.clone(), x),
    );
    let mut builder = ProgramBuilder::new("arithmetic", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let raw = builder.build();
    crate::validate::validate(&raw, &target).unwrap();
    let legal = crate::legalize::legalize(&raw, &target).unwrap();
    assert!(crate::validate::validate(legal.program(), &target).is_err());
    let text = encode_program(legal.program(), &target).unwrap();
    let (decoded, decoded_target) = decode_program(&text).unwrap();
    assert_eq!(&decoded, legal.program());
    assert_eq!(decoded_target, target);

    let mut invalid = decoded.clone();
    invalid.stages[0].launch.workgroup[0] = Size::lit(0);
    assert!(decode_program(&document(invalid, &target)).is_err());
    let mut invalid = decoded;
    let crate::StageWork::Kernel(k) = &mut invalid.stages[0].work else {
        unreachable!()
    };
    k.body.push(Stmt::Store {
        target: output.at(Expr::u32(0)),
        value: crate::build::expr::lit_int(ScalarType::I64, 1),
        width: crate::types::AccessWidth::W1,
        policy: StorePolicy::Trapping,
        align: crate::AlignFact::Element,
    });
    assert!(decode_program(&document(invalid, &target)).is_err());
}

#[test]
fn program_codec_parser_bounds_nesting() {
    for (arrays, accepted) in [(MAX_DEPTH - 1, true), (MAX_DEPTH, false)] {
        let text = format!("{}(null){}", "(array ".repeat(arrays), ")".repeat(arrays));
        stacker::maybe_grow(CODEC_STACK, CODEC_STACK, || {
            let mut parser = Parser {
                text: &text,
                pos: 0,
                depth: 0,
            };
            assert_eq!(parser.value().is_ok(), accepted);
        });
    }
}

#[test]
fn program_codec_round_trips_deep_expression() {
    use crate::param::Access;
    let target = Target::cranelift();
    let mut kernel = KernelBuilder::new("deep");
    let output = kernel.buffer("output", ScalarType::U32, Access::Write);
    let mut value = Expr::u32(1);
    for _ in 0..300 {
        value = Expr::arith(crate::ir::ArithOp::Add, value, Expr::u32(1));
    }
    kernel.store(output.at(Expr::u32(0)), value);
    let mut builder = ProgramBuilder::new("deep", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = builder.build();
    let text = encode_program(&program, &target).unwrap();
    let (decoded, decoded_target) = decode_program(&text).unwrap();
    assert_eq!(decoded, program);
    assert_eq!(decoded_target, target);
}

// A chain of `len` nested additions around one literal.
fn nested_chain(len: usize, target: &Target) -> Program {
    use crate::param::Access;
    let mut kernel = KernelBuilder::new("nested");
    let output = kernel.buffer("output", ScalarType::U32, Access::Write);
    let mut value = Expr::u32(1);
    for _ in 0..len {
        value = Expr::arith(crate::ir::ArithOp::Add, value, Expr::u32(1));
    }
    kernel.store(output.at(Expr::u32(0)), value);
    let mut builder = ProgramBuilder::new("nested", target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    builder.build()
}

#[test]
fn program_codec_nesting_guard_bounds_the_in_memory_depth() {
    let target = Target::cranelift();
    let mut accepted = 1;
    while nesting_depth(&nested_chain(accepted * 2, &target)).is_ok() {
        accepted *= 2;
    }
    assert!(nesting_depth(&nested_chain(accepted, &target)).is_ok());
    let error = nesting_depth(&nested_chain(accepted * 2, &target))
        .expect_err("over-deep program measured past the limit");
    assert!(error.0.contains("nesting"), "{error}");
}

#[test]
fn program_codec_accepts_nesting_up_to_the_wire_limit() {
    let target = Target::cranelift();
    // The decoder bounds the wire form first, so the largest encodable chain
    // sits just under the limit; find it and prove it round-trips.
    let (mut low, mut high) = (1, 2);
    while encode_program(&nested_chain(high, &target), &target).is_ok() {
        low = high;
        high *= 2;
    }
    while high - low > 1 {
        let mid = (low + high) / 2;
        if encode_program(&nested_chain(mid, &target), &target).is_ok() {
            low = mid;
        } else {
            high = mid;
        }
    }
    let program = nested_chain(low, &target);
    let text = encode_program(&program, &target).unwrap();
    let (decoded, decoded_target) = decode_program(&text).unwrap();
    assert_eq!(decoded, program);
    assert_eq!(decoded_target, target);
    assert!(encode_program(&nested_chain(low + 1, &target), &target).is_err());
}

#[test]
fn program_codec_rejects_over_deep_program_without_aborting() {
    let target = Target::cranelift();
    stacker::maybe_grow(CODEC_STACK, CODEC_STACK, || {
        let program = nested_chain(200_000, &target);
        let error = encode_program(&program, &target).expect_err("over-deep program encoded");
        assert!(error.0.contains("nesting"), "{error}");
    });
}

// This exact native-emitter sample is consumed by the Norma wire corpus.
#[test]
fn program_codec_wire_atom_sample() {
    let sample = serde_json::json!([
        "-170141183460469231731687303715884105728",
        "é\n\u{0001}",
        9223372036854775808_u64,
        9221120237041095220_u64,
        18446744073709551615_u64,
    ]);
    let mut text = String::new();
    emit(&sample, &mut text).unwrap();
    assert_eq!(
        text,
        "(array (string \"-170141183460469231731687303715884105728\") (string \"é\\n\\u0001\") (number 9223372036854775808) (number 9221120237041095220) (number 18446744073709551615))"
    );
}

// This exact JSON sample is produced by `norma:kir/record::encode_json` and
// must deserialize and round-trip byte-for-byte with `radix_kir::DispatchRecord`.
#[test]
fn norma_dispatch_record_json_matches_radix_kir_schema() {
    let norma_json = r#"{"program":"demo","target":"metal","selection":{"All":[{"Compare":{"lhs":{"Extent":{"buffer":"a","axis":0}},"op":"Ge","rhs":{"Literal":4}}},{"Not":{"Compare":{"lhs":{"Extent":{"buffer":"a","axis":0}},"op":"Eq","rhs":{"Literal":1}}}}]},"stages":[{"entry":"demo_k_0","launch":{"workgroup":[{"Literal":128},{"Literal":1},{"Literal":1}],"grid":[{"Min":[{"DivCeil":[{"Extent":{"buffer":"a","axis":0}},{"Literal":128}]},{"Literal":1024}]},{"Literal":1},{"Literal":1}]},"bindings":[{"slot":0,"source":{"Param":{"Buffer":{"name":"a","elem":{"Packed":{"bits":4,"block":32}},"access":"Read","align":{"Bytes":16}}}}},{"slot":1,"source":{"Param":{"Buffer":{"name":"out","elem":{"Value":{"Scalar":"F32"}},"access":"Write","align":"Element"}}}},{"slot":2,"source":{"Param":{"Scalar":{"name":"cfg","record":{"name":"Params","size":8,"align":4,"fields":[{"name":"x","offset":0,"ty":{"Scalar":"F32"}},{"name":"n","offset":4,"ty":{"Scalar":"U32"}}]}}}}},{"slot":3,"source":{"Scratch":"tmp"}},{"slot":4,"source":{"Constants":{"name":"constants","entries":[{"offset":0,"value":{"Extent":{"buffer":"a","axis":0}}},{"offset":8,"value":{"Window":"win"}},{"offset":16,"value":{"SlabOrigin":{"buffer":"out"}}},{"offset":32,"value":{"Scalar":{"name":"alpha","ty":"F32"}}}],"size":40}}},{"slot":5,"source":"FaultRecord"}],"span":{"SplitWorkgroupsTiled":{"range":"win","workgroups_per_unit":2,"tile":{"rows":8,"columns":16,"stride_bytes":{"Literal":16}},"owned":[{"target":{"Buffer":"out"},"bytes_per_unit":{"Literal":4},"order":"Mirrored","total_bytes":{"Literal":16}}],"reads":[{"target":{"Buffer":"a"},"relative":{"bytes_per_unit":{"Literal":4},"before_bytes":{"Literal":16},"after_bytes":{"Literal":16},"align_rows":8},"absolute":[{"Literal":1},{"Literal":4}]}]}},"wide_buffers":["out"],"no_buffer_reads":true}],"extent_map":{"entries":[{"logical":["a",0],"physical":["a",1]}]},"scratch":[{"name":"tmp","elem":"Decimal128","len":{"Literal":16},"init":"Zero"}]}"#;
    let decoded: crate::DispatchRecord =
        serde_json::from_str(norma_json).expect("norma DispatchRecord JSON must deserialize");
    assert_eq!(decoded.program, "demo");
    assert_eq!(decoded.target.0, "metal");
    assert_eq!(decoded.stages.len(), 1);
    assert_eq!(decoded.stages[0].entry, "demo_k_0");
    assert_eq!(decoded.stages[0].bindings.len(), 6);
    assert!(decoded.stages[0].no_buffer_reads);
    assert_eq!(decoded.stages[0].wide_buffers, vec!["out".to_owned()]);
    let roundtripped = serde_json::to_string(&decoded).expect("re-serialize DispatchRecord");
    assert_eq!(roundtripped, norma_json);
}
