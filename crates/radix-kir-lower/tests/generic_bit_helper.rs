//! Source-to-KIR coverage for shape-generic bit helpers.
#[path = "common/shift_span.rs"]
mod shift_span;

use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use radix_kir_oracle::{Buffer, Memory, Value};

#[test]
fn generic_bit_helpers_match_inline() {
    shift_span::with_device_program(
        "behavior/host-kernel/generic-bit-helper/main.fab",
        |lowered, device, emissions| {
            for (name, input_type, values) in [
                (
                    "generic",
                    ScalarType::U32,
                    [0_u32, 1, 127, 128, 255, 0x80000000, u32::MAX],
                ),
                (
                    "generic_byte",
                    ScalarType::U8,
                    [0_u32, 1, 127, 128, 255, 126, 254],
                ),
            ] {
                let (unit, emission) = device
                    .kernels
                    .iter()
                    .zip(emissions)
                    .find(|(unit, _)| {
                        lowered.validated.program().functions.iter().any(|f| {
                            f.id == unit.function
                                && f.name.is_some_and(|n| lowered.interner.resolve(n) == name)
                        })
                    })
                    .expect("generic kernel");
                let kernel = LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context: lowered.validated.validation(),
                    domain: Some(0),
                    rank: 0,
                    nested_workgroup: None,
                    functions: &lowered.validated.program().functions,
                    recoverable: &[],
                    checked_slots: &[],
                };
                let program = lower_lane_kernel(
                    &kernel,
                    &Target::cranelift(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .expect("generic helpers lower");
                let mut src = Buffer::zeroed(input_type, values.len());
                for (i, value) in values.iter().enumerate() {
                    src.write(
                        i as i128,
                        &Value::Int((*value).into()),
                        radix_kir::ir::StorePolicy::Plain,
                    )
                    .unwrap();
                }
                let mut memory = Memory::new()
                    .with_buffer("b0", src)
                    .with_buffer("b1", Buffer::zeroed(ScalarType::U32, values.len()))
                    .with_extent("b0", 0, values.len() as u64)
                    .with_extent("b1", 0, values.len() as u64);
                let result = radix_kir_oracle::run(&program, &mut memory).unwrap();
                assert_eq!(result.fault, None);
                for i in 0..values.len() {
                    assert_eq!(
                        memory.buffer("b1").unwrap().read(i as i128).unwrap(),
                        Value::Int(1)
                    );
                }
            }
        },
    );
}
