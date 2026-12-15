use super::lane_tests::{grid, native, one_stage};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::thread_x;
use radix_kir::{Access, ScalarType};
use radix_kir_oracle::{Buffer, Memory, Value};

#[test]
fn bool_scalar_launch_argument_reaches_lane() {
    let mut k = KernelBuilder::new("bool_scalar");
    k.lane_domain();
    let flag = k.scalar("flag", ScalarType::Bool);
    let out = k.buffer("out", ScalarType::Bool, Access::Write);
    k.store(out.at(thread_x()), flag);
    let program = one_stage(k.finish(), grid(1));
    for flag in [false, true] {
        let memory = Memory::new()
            .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 1))
            .with_scalar("flag", Value::Bool(flag));
        let result = native(&program, &memory, &[(0, 1)]);
        assert_eq!(result.buffers["out"], [u8::from(flag)]);
    }
}
