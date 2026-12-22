#![cfg(feature = "private-tests")]
//! Source-to-KIR cached attention, executed against an independent CPU reference.
use crate::codegen::Target as CodegenTarget;
use crate::driver::{Config, Session};
use crate::mir::{MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_kir::{Determinism, KernelTier, ScalarType, Target, validate};
use radix_kir_lower::attention_operands::{CursorOperand, ScaleOperand};
use radix_kir_oracle::{Buffer, Memory, Value, run};

#[test]
fn cached_attention_source_runs_with_runtime_scalars() {
    check_cached_attention(false);
}

#[test]
fn cached_attention_source_runs_with_runtime_capacity() {
    check_cached_attention(true);
}

fn check_cached_attention(runtime_capacity: bool) {
    let file = include_str!("../../../../corpus/device/attention-cached/src/main.fab");
    let source = file
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let source = if runtime_capacity {
        source.replacen("kernel attend(", "kernel attend<size C>(", 1)
            .replacen("tensor<f32, [1, 4, 2]> k", "tensor<f32, [1, C, 2]> k", 1)
            .replacen("tensor<f32, [1, 4, 2]> v", "tensor<f32, [1, C, 2]> v", 1)
            .replace("main {", "@ cli { name = \"attention-capacity\" }\n@ operand { type = int, binding = n }\nmain args args {\n    let signed n ← args.n\n    let size C ← n")
            .replace("[1, 4, 2]", "[1, size C, 2]")
    } else {
        source.to_owned()
    };
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(CodegenTarget::HirTypeScript)),
        "attention-cached.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{source}"),
    )
    .expect("source analyzes");
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("source lowers");
    let f = lowered.validated.program().functions.iter().find(|f| f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, radix_mir::MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorBatchedAttention)))).unwrap();
    let validation = lowered.validated.validation();
    let contract = radix_mir::abi::collection_op_contract(f, validation)
        .unwrap()
        .unwrap();
    let signature = radix_kir_lower::device_program_plans::contract_shape_signature(f, &contract, validation).unwrap();
    let plan = radix_kir_lower::device_program_plans::kernel_plan_for_function(f, &signature, validation)
        .unwrap()
        .unwrap();
    let emission = radix_kir_lower::KernelEmission { function: f.clone(), signature, types: None };
    let operands = radix_kir_lower::attention_operands::attention_operands(&emission, &plan).unwrap();
    assert_eq!(operands.capacity_runtime, runtime_capacity);
    let ScaleOperand::Binding(scale) = operands.scale else {
        panic!("scale must be bound")
    };
    let Some((CursorOperand::Binding(valid), CursorOperand::Binding(pos))) = operands.scalar_cursor else {
        panic!("cursor must be bound")
    };
    let binding_for_param = |index: usize| {
        emission
            .signature
            .resources()
            .find(|r| r.source_local == Some(f.params[index].local))
            .expect("parameter resource")
            .binding
    };
    assert_eq!(valid, binding_for_param(4), "valid_len is the first cursor argument");
    assert_eq!(pos, binding_for_param(5), "query_pos is the second cursor argument");
    let elems = emission
        .signature
        .resources()
        .filter(|r| r.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|r| {
            (
                r.binding,
                if r.binding == valid || r.binding == pos {
                    ScalarType::I32
                } else {
                    ScalarType::F32
                },
            )
        })
        .collect();
    let programs = radix_kir_lower::attention_operands::lower_attention_kernel(
        "attend",
        &plan,
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    validate(&programs[0], &Target::metal()).unwrap();
    let name = radix_kir_lower::recipes::buffer_name;
    for (scale_value, valid_value, pos_value, capacity) in [
        (0.5, 2, 1, 4),
        (1.0, 3, 2, 4),
        (0.5, 1, 3, 4),
        (0.5, 0, 0, 4),
        (0.05, 4, 3, if runtime_capacity { 2 } else { 4 }),
    ] {
        let mut mem = Memory::new()
            .with_buffer(&name(operands.q), Buffer::from_f32(&[1.0, 0.0]))
            .with_buffer(&name(operands.k), Buffer::from_f32(&[0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 99.0, 0.0]))
            .with_buffer(
                &name(operands.v),
                Buffer::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 100.0, 101.0]),
            )
            .with_buffer(&name(operands.out), Buffer::zeroed(ScalarType::F32, 2))
            .with_extent(&name(operands.k), 1, capacity)
            .with_scalar(&name(scale), Value::F32(scale_value))
            .with_scalar(&name(valid), Value::Int(valid_value.into()))
            .with_scalar(&name(pos), Value::Int(pos_value.into()));
        run(&programs[0], &mut mem).expect("CPU KIR oracle");
        let got = mem.buffer(&name(operands.out)).unwrap().f32s();
        let end = (pos_value + 1).min(valid_value).min(capacity as i32) as usize;
        let weights: Vec<f32> = (0..end)
            .map(|i| (scale_value * if i == 3 { 99.0 } else { i as f32 }).exp())
            .collect();
        for d in 0..2 {
            let expected = if end == 0 {
                0.0
            } else {
                weights
                    .iter()
                    .enumerate()
                    .map(|(i, w)| w * if i == 3 { (100 + d) as f32 } else { (2 * i + d) as f32 })
                    .sum::<f32>()
                    / weights.iter().sum::<f32>()
            };
            assert!((got[d] - expected).abs() < 1e-5, "{got:?} vs {expected}");
        }
    }
}
