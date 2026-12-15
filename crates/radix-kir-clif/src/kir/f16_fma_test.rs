//! Execute half-precision FMA through the CPU printer and its lane ABI.
use super::lane_tests::{grid, native, one_stage};
use crate::abi;
use radix_kir::ScalarType;
use radix_kir::build::{KernelBuilder, expr};
use radix_kir::param::Access;
use radix_kir_oracle::{Buffer, Memory};

#[test]
fn f16_fma_is_single_rounded_on_cpu() {
    let mut k = KernelBuilder::new("half_fma");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::F16, Access::Read);
    let b = k.buffer("b", ScalarType::F16, Access::Read);
    let c = k.buffer("c", ScalarType::F16, Access::Read);
    let out = k.buffer("out", ScalarType::F16, Access::Write);
    let i = k.bind(expr::add(
        expr::mul(expr::group_x(), expr::group_size_x()),
        expr::thread_x(),
    ));
    let half = |v| expr::convert(v, ScalarType::F16);
    let result = expr::fma(
        half(a.load(i.clone())),
        half(b.load(i.clone())),
        half(c.load(i.clone())),
    );
    k.store(out.at(i), expr::convert(result, ScalarType::F32));
    let program = one_stage(k.finish(), grid(4));
    let bytes = |x: [u16; 4]| x.into_iter().flat_map(u16::to_le_bytes).collect();
    let memory = Memory::new()
        .with_buffer(
            "a",
            Buffer::from_bytes(ScalarType::F16, bytes([0x62c4, 0x3c01, 0x7c00, 0x8000])),
        )
        .with_buffer(
            "b",
            Buffer::from_bytes(ScalarType::F16, bytes([0xc0e6, 0x3c01, 0x3c00, 0x3c00])),
        )
        .with_buffer(
            "c",
            Buffer::from_bytes(ScalarType::F16, bytes([0x25ff, 0xbc02, 0x3c00, 0x8000])),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::F16, 4));
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(got.status[abi::STATUS_KIND], abi::STATUS_OK);
    let words: Vec<u16> = got.buffers["out"]
        .chunks_exact(2)
        .map(|x| u16::from_le_bytes([x[0], x[1]]))
        .collect();
    // First distinguishes an f32 FMA narrowed to f16; second distinguishes
    // unfused half multiply/add; the final cases cover infinity and signed zero.
    assert_eq!(words, [0xe825, 0x0010, 0x7c00, 0x8000]);
}
