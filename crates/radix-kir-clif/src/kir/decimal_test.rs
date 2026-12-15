//! `d64` arithmetic through the Cranelift printer: a hand-built lane kernel
//! over stored `i64` cells (mantissas at scale 8) is JIT-compiled and run, and
//! every written word must equal the reference meaning
//! (`radix_kir::decimal`). The oracle does not run decimal arithmetic, so the
//! reference supplies the expected bytes.

use super::lane_tests::{grid, lane_count, native, one_stage};
use radix_kir::ScalarType;
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{self, add, decimal, lit_int, mul, select, thread_x};
use radix_kir::decimal::{self as reference, Decimal, DecimalRounding};
use radix_kir::ir::{CompareOp, DecimalOp};
use radix_kir::param::Access;
use radix_kir_oracle::{Buffer, Memory, Value};

const ONE: i64 = 100_000_000;
const A: [i64; 8] = [
    ONE * 42 / 10,
    -ONE * 3,
    ONE / 3,
    123_456_789,
    i64::MAX / 2,
    0,
    5,
    -15,
];
const B: [i64; 8] = [
    ONE / 10,
    ONE * 2,
    ONE / 3,
    -987_654_321,
    ONE,
    1,
    ONE / 2,
    ONE / 2,
];
const C: [i64; 8] = [
    ONE * 3,
    ONE * 2,
    ONE * 3,
    ONE * 2,
    ONE,
    ONE / 2,
    ONE / 100,
    ONE / 100,
];
const D: [i64; 8] = [
    ONE * 6,
    ONE * 7,
    ONE * 3,
    0,
    ONE / 2,
    ONE * 3,
    ONE * 8,
    ONE * 8,
];

fn cells(values: &[i64]) -> Buffer {
    let mut buffer = Buffer::zeroed(ScalarType::I64, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(
                index as i128,
                &Value::Int(i128::from(*value)),
                radix_kir::ir::StorePolicy::Plain,
            )
            .unwrap();
    }
    buffer
}

fn words(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn op(op: DecimalOp, args: Vec<radix_kir::Expr>) -> radix_kir::Expr {
    decimal(op, args)
}

/// The stored word of `value`, `-1` when it is bad.
fn word(value: Decimal) -> i64 {
    if value.bad { -1 } else { value.value as i64 }
}

#[test]
fn decimal_lane_arithmetic_matches_the_reference() {
    let mut k = KernelBuilder::new("money");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::I64, Access::Read);
    let b = k.buffer("b", ScalarType::I64, Access::Read);
    let c = k.buffer("c", ScalarType::I64, Access::Read);
    let d = k.buffer("d", ScalarType::I64, Access::Read);
    let quotient = k.buffer("quotient", ScalarType::I64, Access::Write);
    let rounded = k.buffer("rounded", ScalarType::I64, Access::Write);
    let negated = k.buffer("negated", ScalarType::I64, Access::Write);
    let from_int = k.buffer("from_int", ScalarType::I64, Access::Write);
    let roots = k.buffer("roots", ScalarType::I64, Access::Write);
    let less = k.buffer("less", ScalarType::Bool, Access::Write);
    let i = k.bind(add(mul(expr::group_x(), expr::group_size_x()), thread_x()));
    let i = k.bind(expr::convert(i, ScalarType::I64));
    let wa = k.bind(op(DecimalOp::Widen, vec![a.load(i.clone())]));
    let wb = k.bind(op(DecimalOp::Widen, vec![b.load(i.clone())]));
    let wc = k.bind(op(DecimalOp::Widen, vec![c.load(i.clone())]));
    let wd = k.bind(op(DecimalOp::Widen, vec![d.load(i.clone())]));
    let product = k.bind(op(DecimalOp::Mul, vec![wb.clone(), wc]));
    let root = k.bind(op(
        DecimalOp::Store,
        vec![op(DecimalOp::Sqrt, vec![product.clone()])],
    ));
    let sum = k.bind(op(DecimalOp::Add, vec![wa.clone(), product]));
    let stored = k.bind(op(
        DecimalOp::Store,
        vec![op(DecimalOp::Div, vec![sum.clone(), wd])],
    ));
    let guard = |value: radix_kir::Expr, ty: ScalarType| {
        select(
            op(DecimalOp::IsBad, vec![value.clone()]),
            lit_int(ScalarType::I64, -1),
            op(DecimalOp::Mantissa(ty), vec![value]),
        )
    };
    k.store(roots.at(i.clone()), guard(root, ScalarType::I64));
    k.store(quotient.at(i.clone()), guard(stored, ScalarType::I64));
    let whole = k.bind(op(
        DecimalOp::ToInt {
            mode: DecimalRounding::HalfEven,
            to: ScalarType::I64,
        },
        vec![sum],
    ));
    k.store(rounded.at(i.clone()), guard(whole, ScalarType::I64));
    let flipped = k.bind(op(
        DecimalOp::Store,
        vec![op(
            DecimalOp::Neg,
            vec![op(DecimalOp::Sub, vec![wa.clone(), wb.clone()])],
        )],
    ));
    k.store(negated.at(i.clone()), guard(flipped, ScalarType::I64));
    let scaled = k.bind(op(
        DecimalOp::Store,
        vec![op(DecimalOp::FromInt, vec![i.clone()])],
    ));
    k.store(from_int.at(i.clone()), guard(scaled, ScalarType::I64));
    k.store(
        less.at(i),
        op(DecimalOp::Compare(CompareOp::Lt), vec![wa, wb]),
    );
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer("a", cells(&A))
        .with_buffer("b", cells(&B))
        .with_buffer("c", cells(&C))
        .with_buffer("d", cells(&D))
        .with_buffer("quotient", Buffer::zeroed(ScalarType::I64, 8))
        .with_buffer("rounded", Buffer::zeroed(ScalarType::I64, 8))
        .with_buffer("negated", Buffer::zeroed(ScalarType::I64, 8))
        .with_buffer("from_int", Buffer::zeroed(ScalarType::I64, 8))
        .with_buffer("roots", Buffer::zeroed(ScalarType::I64, 8))
        .with_buffer("less", Buffer::zeroed(ScalarType::Bool, 8));
    let got = native(&program, &memory, &[(0, lane_count(&program))]);

    let mut want_quotient = Vec::new();
    let mut want_rounded = Vec::new();
    let mut want_negated = Vec::new();
    let mut want_from_int = Vec::new();
    let mut want_less = Vec::new();
    let mut want_roots = Vec::new();
    for lane in 0..8 {
        let (wa, wb, wc, wd) = (
            reference::widen(A[lane]),
            reference::widen(B[lane]),
            reference::widen(C[lane]),
            reference::widen(D[lane]),
        );
        want_roots.push(word(reference::store(reference::sqrt(reference::mul(
            wb, wc,
        )))));
        let sum = reference::add(wa, reference::mul(wb, wc));
        want_quotient.push(word(reference::store(reference::div(sum, wd))));
        want_rounded.push(word(reference::to_integer(
            sum,
            DecimalRounding::HalfEven,
            false,
        )));
        want_negated.push(word(reference::store(reference::neg(reference::sub(
            wa, wb,
        )))));
        want_from_int.push(word(reference::store(reference::from_integer(
            lane as i128,
        ))));
        want_less.push(u8::from(reference::holds(CompareOp::Lt, wa, wb)));
    }
    assert_eq!(words(&got.buffers["roots"]), want_roots);
    assert_eq!(want_roots[3], -1);
    assert_eq!(words(&got.buffers["quotient"]), want_quotient);
    assert_eq!(words(&got.buffers["rounded"]), want_rounded);
    assert_eq!(words(&got.buffers["negated"]), want_negated);
    assert_eq!(words(&got.buffers["from_int"]), want_from_int);
    assert_eq!(got.buffers["less"], want_less);
    // Lane 3 divides by zero: bad, so the sentinel.
    assert_eq!(want_quotient[3], -1);
}
