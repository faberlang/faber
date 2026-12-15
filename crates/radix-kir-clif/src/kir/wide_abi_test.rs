use super::{compile_lane_stage, lane_tests};
use crate::abi::{PackedArgRepr, STATUS_RECOVERABLE};
use radix_kir::build::expr::{add, convert, eq, extract, group_x, lit_u64, mul, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{Access, Expr, KernelTier, Launch, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory};

#[test]
fn fault_status_keeps_the_first_lane_and_site_above_u32() {
    let target = Target::cranelift();
    let mut kernel = KernelBuilder::new("wide_fault");
    kernel.lane_domain();
    let first = (1 << 32) + 20;
    let lane_id = add(
        mul(convert(group_x(), ScalarType::U64), lit_u64(3)),
        convert(thread_x(), ScalarType::U64),
    );
    for (lane, site) in [(first + 2, 11), (first + 1, 7)] {
        kernel.if_then(eq(lane_id.clone(), lit_u64(lane)), |k| k.fault(site, None));
    }
    // Invoke only a small chunk of this grid.
    let mut program = ProgramBuilder::new("wide_fault", &target, KernelTier::Default);
    program.stage(
        kernel.finish(),
        Launch::linear(Size::lit(3), Size::lit(1 << 31)),
    );
    let stage = compile_lane_stage(&program.build(), &target, 0).unwrap();
    let record = [0u8; 32];
    let rows = [PackedArgRepr {
        read: record.as_ptr(),
        scratch: std::ptr::null_mut(),
        len: record.len(),
        element: 0,
    }];
    let mut status = [0u32; 4];
    // SAFETY: exactly one live binding and four writable status words.
    unsafe {
        (stage.entry())(
            first,
            first + 3,
            rows.as_ptr(),
            rows.len(),
            status.as_mut_ptr(),
        )
    };
    assert_eq!(status, [STATUS_RECOVERABLE, 21, 7, 1]);
}

#[test]
fn slab_remap_in_clif_preserves_offsets_above_both_word_boundaries() {
    let target = Target::cranelift();
    for origin in [(1 << 31) + 5, (1 << 32) + 13] {
        let mut kernel = KernelBuilder::new("wide_origin");
        kernel.lane_domain();
        let input = kernel.buffer("in", ScalarType::U32, Access::Read);
        let output = kernel.buffer("out", ScalarType::U32, Access::Write);
        let base = extract(kernel.slab_origin("in"), 0);
        let at = Expr::arith(radix_kir::ir::ArithOp::WrapSub, lit_u64(origin + 1), base);
        kernel.store(output.at(thread_x()), input.load(at));
        let mut program = ProgramBuilder::new("wide_origin", &target, KernelTier::Default);
        program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let memory = Memory::new()
            .with_slab_origin("in", origin, 0)
            .with_buffer(
                "in",
                Buffer::from_bytes(
                    ScalarType::U32,
                    [3u32, 91].into_iter().flat_map(u32::to_le_bytes).collect(),
                ),
            )
            .with_buffer("out", Buffer::zeroed(ScalarType::U32, 1));
        let actual = lane_tests::native(&program.build(), &memory, &[(0, 1)]);
        assert_eq!(actual.status[0], 0);
        assert_eq!(actual.buffers["out"], 91u32.to_le_bytes());
    }
}
