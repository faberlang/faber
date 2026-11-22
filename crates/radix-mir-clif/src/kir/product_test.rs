//! The CPU matrix-product classes, JIT-compiled through the Cranelift
//! printer. The row-lane class must write the element class's bytes on every
//! shape, the column tails that are not a multiple of four included, and the
//! printer must print the four-column walk as one packed load, fma and store.

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test data over small, known element counts"
)]

use super::lane_tests::{assert_matches_oracle, lane_count, native};
use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target, validate};
use radix_kir_lower::product::{
    CPU_ROW_MAX_COLUMNS, ProductSpec, RightLayout, build_classes, build_cpu_element, build_cpu_row,
};
use radix_kir_oracle::{Buffer, Memory};

use super::ClifPrinter;

/// One product case: literal extents, so the row class's accumulator length is
/// fixed at build time.
struct Case {
    spec: ProductSpec,
    batch: usize,
    right_batch: usize,
    m: usize,
    k: usize,
    n: usize,
}

/// Deterministic values in `[-scale, scale]`, so no two shapes share data.
fn data(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn case(
    batch: usize,
    right_batch: usize,
    m: usize,
    k: usize,
    n: usize,
    layout: RightLayout,
    elems: (ScalarType, ScalarType, ScalarType),
) -> Case {
    let lit = |value: usize| Size::lit(value as u64);
    let (left, right, output) = elems;
    Case {
        spec: ProductSpec {
            name: "product".into(),
            left: ("a".into(), left),
            right: ("w".into(), right),
            output: ("y".into(), output),
            m: lit(m),
            k: lit(k),
            n: lit(n),
            batch: lit(batch),
            right_batch: lit(right_batch),
            layout,
            determinism: Determinism::Deterministic,
        },
        batch,
        right_batch,
        m,
        k,
        n,
    }
}

const F32: ScalarType = ScalarType::F32;
const BF16: ScalarType = ScalarType::Bf16;

/// Shapes with whole column groups, every kind of tail, the grouped-query
/// share, a batch, and the `bf16` operands.
fn cases() -> Vec<Case> {
    use RightLayout::{OutIn, RowMajor};
    let f = (F32, F32, F32);
    vec![
        // Whole four-column groups.
        case(1, 1, 2, 4, 4, RowMajor, f),
        case(1, 1, 5, 16, 64, RowMajor, f),
        // Column tails: one, two and three columns past the last group.
        case(1, 1, 3, 5, 5, RowMajor, f),
        case(1, 1, 2, 7, 6, RowMajor, f),
        case(1, 1, 4, 9, 13, RowMajor, f),
        case(1, 1, 9, 17, 33, RowMajor, f),
        case(1, 1, 6, 33, 130, RowMajor, f),
        // A single column, and a single row of one column.
        case(1, 1, 7, 11, 1, RowMajor, f),
        case(1, 1, 1, 11, 1, RowMajor, f),
        // Every batch, and the grouped-query share.
        case(3, 3, 4, 6, 9, RowMajor, f),
        case(6, 2, 3, 5, 7, RowMajor, f),
        // A row count of one is the element class's, and keeps its bits.
        case(4, 2, 1, 13, 17, RowMajor, f),
        // bf16 operands widen exactly; a bf16 output narrows at the store.
        case(1, 1, 3, 5, 7, RowMajor, (BF16, F32, F32)),
        case(1, 1, 3, 5, 7, RowMajor, (F32, BF16, F32)),
        case(1, 1, 3, 5, 7, RowMajor, (F32, F32, BF16)),
        // A resident transposed right operand keeps the element class.
        case(1, 1, 3, 5, 7, OutIn, f),
    ]
}

fn buffer(values: &[f32], elem: ScalarType) -> Buffer {
    if elem == ScalarType::Bf16 {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        Buffer::from_bytes(ScalarType::Bf16, bytes)
    } else {
        Buffer::from_f32(values)
    }
}

fn memory(case: &Case) -> Memory {
    let (batch, rb, m, k, n) = (case.batch, case.right_batch, case.m, case.k, case.n);
    Memory::new()
        .with_buffer("a", buffer(&data(3, batch * m * k, 2.0), case.spec.left.1))
        .with_buffer("w", buffer(&data(5, rb * k * n, 2.0), case.spec.right.1))
        .with_buffer("y", Buffer::zeroed(case.spec.output.1, batch * m * n))
}

/// The chunk intervals that cover a program's whole launch.
fn whole(program: &Program) -> [(u32, u32); 1] {
    [(0, lane_count(program))]
}

fn cpu(program: &Program) -> Program {
    let target = Target::cranelift();
    validate(program, &target).unwrap_or_else(|errors| panic!("{}: {errors:?}", program.name));
    program.clone()
}

fn row_program(case: &Case) -> Program {
    cpu(
        &build_cpu_row(&case.spec, &Target::cranelift(), KernelTier::Default)
            .unwrap_or_else(|error| panic!("{}: {error}", case.spec.name)),
    )
}

fn element_program(case: &Case) -> Program {
    cpu(
        &build_cpu_element(&case.spec, &Target::cranelift(), KernelTier::Default)
            .unwrap_or_else(|error| panic!("{}: {error}", case.spec.name)),
    )
}

/// Whether the spec is one the row class admits (the element class serves the
/// rest, and is its own reference there).
fn takes_the_row_class(case: &Case) -> bool {
    case.spec.layout == RightLayout::RowMajor && case.m != 1
}

#[test]
fn a_row_lane_product_writes_the_element_class_bytes_on_every_shape() {
    for case in cases() {
        let (batch, m, k, n) = (case.batch, case.m, case.k, case.n);
        let shape = format!("{batch}x{m}x{k}x{n} {:?}", case.spec.layout);
        let memory = memory(&case);
        let element = element_program(&case);
        let want = native(&element, &memory, &whole(&element));
        assert_eq!(want.status[0], 0, "{shape}: the element class faulted");
        if !takes_the_row_class(&case) {
            continue;
        }
        let row = row_program(&case);
        // One lane per row of every batch.
        assert_eq!(u64::from(lane_count(&row)), (batch * m) as u64, "{shape}");
        let got = native(&row, &memory, &whole(&row));
        assert_eq!(got.status[0], 0, "{shape}: the row class faulted");
        assert_eq!(
            got.buffers["y"], want.buffers["y"],
            "{shape}: the row lane class differs from the element class"
        );
        // A lane owns its whole row, so the lane interval splits anywhere.
        let lanes = lane_count(&row);
        let split = native(
            &row,
            &memory,
            &[(0, 1), (1, lanes.min(2)), (lanes.min(2), lanes)],
        );
        assert_eq!(split.status[0], 0, "{shape}: a split run faulted");
        assert_eq!(split.buffers["y"], want.buffers["y"], "{shape}: split");
        // And the bits are the oracle's, not only the element class's.
        assert_matches_oracle(&row, &memory, &whole(&row));
    }
}

#[test]
fn the_row_lane_class_holds_its_column_limit_and_a_wider_product_keeps_the_element_class() {
    // The widest row the accumulator admits still writes the element bytes.
    let limit = usize::try_from(CPU_ROW_MAX_COLUMNS).expect("the column limit fits a usize");
    let mut case = case(1, 1, 2, 3, limit, RightLayout::RowMajor, (F32, F32, F32));
    let memory = memory(&case);
    let element = element_program(&case);
    let want = native(&element, &memory, &whole(&element));
    assert_eq!(want.status[0], 0, "the element class faulted at the limit");
    let row = row_program(&case);
    let got = native(&row, &memory, &whole(&row));
    assert_eq!(got.status[0], 0, "the row class faulted at the limit");
    assert_eq!(
        got.buffers["y"], want.buffers["y"],
        "the row lane class differs from the element class at the column limit"
    );
    // One column past the accumulator length keeps the element class.
    case.n = limit + 1;
    case.spec.n = Size::lit(CPU_ROW_MAX_COLUMNS + 1);
    let target = Target::cranelift();
    let names: Vec<String> = build_classes(&case.spec, &target, KernelTier::Default)
        .expect("builds")
        .iter()
        .map(|program| program.name.clone())
        .collect();
    assert_eq!(names, ["product.cpu"]);
}

#[test]
fn the_row_lane_class_prints_one_four_wide_load_fma_and_store() {
    let case = case(1, 1, 4, 9, 13, RightLayout::RowMajor, (F32, F32, F32));
    let row = row_program(&case);
    let text = ClifPrinter
        .print(&row, &Target::cranelift())
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    for op in ["load.f32x4", "fma.f32x4", "store.f32x4"] {
        assert!(text.contains(op), "the row class prints no `{op}`:\n{text}");
    }
}

#[test]
fn the_cpu_class_list_takes_the_row_body_where_it_can_and_the_element_body_elsewhere() {
    let target = Target::cranelift();
    let names = |case: &Case| -> Vec<String> {
        build_classes(&case.spec, &target, KernelTier::Default)
            .expect("builds")
            .iter()
            .map(|program| program.name.clone())
            .collect()
    };
    // A product of more than one row takes the row body alone.
    assert_eq!(
        names(&case(
            1,
            1,
            4,
            9,
            13,
            RightLayout::RowMajor,
            (F32, F32, F32)
        )),
        ["product.cpu_row"]
    );
    // A product of one row keeps the element body: one lane is no use.
    assert_eq!(
        names(&case(
            1,
            1,
            1,
            9,
            13,
            RightLayout::RowMajor,
            (F32, F32, F32)
        )),
        ["product.cpu"]
    );
    // A resident transposed right operand has no four contiguous columns.
    assert_eq!(
        names(&case(1, 1, 4, 9, 13, RightLayout::OutIn, (F32, F32, F32))),
        ["product.cpu"]
    );
    // A run-time width has no accumulator length.
    let mut runtime = case(1, 1, 4, 9, 13, RightLayout::RowMajor, (F32, F32, F32)).spec;
    runtime.n = Size::extent("w", 1);
    let list = build_classes(&runtime, &target, KernelTier::Default).expect("builds");
    assert_eq!(
        list.iter()
            .map(|program| program.name.clone())
            .collect::<Vec<_>>(),
        ["product.cpu"]
    );
    // A run-time row may be one: the element body states that predicate, and
    // the row body is the class list's always-selected end.
    let mut runtime = case(1, 1, 4, 9, 13, RightLayout::RowMajor, (F32, F32, F32)).spec;
    runtime.m = Size::extent("a", 0);
    let list = build_classes(&runtime, &target, KernelTier::Default).expect("builds");
    assert_eq!(
        list.iter()
            .map(|program| program.name.clone())
            .collect::<Vec<_>>(),
        ["product.cpu", "product.cpu_row"]
    );
    assert!(list[0].selection.is_some());
    assert!(list[1].selection.is_none());
}
