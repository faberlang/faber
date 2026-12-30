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
use radix_kir::{
    Access, BoundParam, Determinism, KernelTier, Launch, Param, Program, RoutineCall, RoutineOp,
    ScalarType, Size, SpanReason, StageSpan, Target, validate,
};
use radix_kir_lower::product::{
    CPU_ROW_MAX_COLUMNS, ProductSpec, RightLayout, build_classes, build_cpu_element, build_cpu_row,
};
use radix_kir_oracle::{Buffer, Memory, reduction_within_bound, run_reference};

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
            left_batch: lit(batch),
            right_batch: lit(right_batch),
            layout,
            determinism: Determinism::Deterministic,
            gemm_extents: None,
            scaled: None,
            bias: None,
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
fn f32_row_major_fallback_is_fault_free_at_default() {
    let spec = case(1, 1, 17, 33, 65, RightLayout::RowMajor, (F32, F32, F32)).spec;
    let classes = build_classes(&spec, &Target::cranelift(), KernelTier::Default).expect("builds");
    let fallback = classes.last().expect("KIR fallback");
    let kernel = fallback.stages[0].kernel().expect("fallback kernel");
    assert!(
        !kernel.faults(),
        "the Default f32 RowMajor fallback must be fault-free"
    );
    assert!(!kernel.reports_site());
}

fn routine_program() -> Program {
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    let (m, k, n) = (
        Size::extent("a", 1),
        Size::extent("a", 2),
        Size::extent("w", 2),
    );
    let params = vec![
        Param::buffer("a", F32, Access::Read),
        Param::buffer("w", F32, Access::Read),
        Param::buffer("y", F32, Access::Write),
        Param::extent("a", 1),
        Param::extent("a", 2),
        Param::extent("w", 2),
    ];
    let mut builder =
        radix_kir::build::ProgramBuilder::new("product.routine_gemm", &target, KernelTier::Default);
    builder.determinism(Determinism::Bounded);
    builder.routine(
        RoutineCall {
            name: "product.routine_gemm".into(),
            params,
            op: RoutineOp::Gemm {
                left: "a".into(),
                right: "w".into(),
                out: "y".into(),
                m,
                k,
                n,
            },
        },
        Launch::linear(Size::lit(1), Size::lit(1)),
    );
    builder.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    let program = builder.build();
    validate(&program, &target).expect("valid routine program");
    program
}

/// The pinned native-gemm record's binding shape: three buffer bindings, then
/// one constants block over the `m`, `k`, and `n` extents at +0, +4, and +8,
/// padded to the block length the native entry reads.
fn assert_native_gemm_bindings(bindings: &[radix_kir::printer::Binding]) {
    use radix_kir::ConstantValue;
    use radix_kir::printer::BindingSource;
    assert_eq!(bindings.len(), 4, "{bindings:?}");
    for (slot, name) in [(0usize, "a"), (1, "w"), (2, "y")] {
        let BindingSource::Param(BoundParam::Buffer { name: bound, .. }) = &bindings[slot].source
        else {
            panic!(
                "binding {slot} is not buffer `{name}`: {:?}",
                bindings[slot].source
            );
        };
        assert_eq!(bound, name);
        assert_eq!(bindings[slot].slot, slot as u32);
    }
    assert_eq!(bindings[3].slot, 3);
    let BindingSource::Constants(block) = &bindings[3].source else {
        panic!("no constants block: {:?}", bindings[3].source);
    };
    let values = block
        .entries
        .iter()
        .map(|entry| (entry.offset, entry.value.clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        values,
        vec![
            (
                0,
                ConstantValue::Extent {
                    buffer: "a".into(),
                    axis: 1
                }
            ),
            (
                4,
                ConstantValue::Extent {
                    buffer: "a".into(),
                    axis: 2
                }
            ),
            (
                8,
                ConstantValue::Extent {
                    buffer: "w".into(),
                    axis: 2
                }
            ),
        ],
        "{block:?}"
    );
    assert_eq!(
        block.size as usize,
        super::NATIVE_GEMM_EXTENTS_LEN,
        "{block:?}"
    );
}

/// The routine stage's record: three buffer bindings and one extents block,
/// on every host. The host that runs the native entry also compiles the lane
/// stage to that same record; other hosts refuse the routine by name first.
#[test]
fn native_gemm_routine_stage_binds_three_buffers_and_one_extents_block() {
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    let program = routine_program();
    let printed = super::printed_routine_stage(&program.stages[0], 1).expect("prints");
    assert_eq!(printed.entry, "native_product.routine_gemm");
    assert_native_gemm_bindings(&printed.bindings);
    #[cfg(target_os = "macos")]
    {
        let compiled = super::compile_lane_stage(&program, &target, 0)
            .expect("the native host compiles the routine stage");
        assert_eq!(compiled.stage, printed);
    }
    #[cfg(not(target_os = "macos"))]
    {
        assert!(matches!(
            super::compile_lane_stage(&program, &target, 0),
            Err(radix_kir::printer::PrintError::RoutineStage { stage: 1, .. })
        ));
    }
}

#[cfg(target_os = "macos")]
#[test]
fn accelerate_gemm_conforms_to_the_element_class_and_f64_reference() {
    let shapes = [
        (1, 1, 1),
        (1, 64, 1),
        (17, 33, 65),
        (128, 128, 128),
        (300, 257, 129),
        (7, 0, 5),
    ];
    for (m, k, n, row_class) in shapes
        .into_iter()
        .flat_map(|(m, k, n)| [(m, k, n, false), (m, k, n, true)])
        .filter(|&(_, _, n, row_class)| !row_class || n > 1)
    {
        let mut case = case(1, 1, m, k, n, RightLayout::RowMajor, (F32, F32, F32));
        case.spec.determinism = Determinism::Bounded;
        case.spec.m = Size::extent("a", 1);
        case.spec.k = Size::extent("a", 2);
        case.spec.gemm_extents = Some((("a".into(), 1), ("a".into(), 2), ("w".into(), 2)));
        if !row_class {
            case.spec.n = Size::extent("w", 2);
        }
        let mut target = Target::cranelift();
        target.routines = radix_kir::target::accelerate_routines();
        let classes = build_classes(&case.spec, &target, KernelTier::Default).unwrap();
        assert_eq!(classes[0].name, "product.routine_gemm");
        let routine = classes[0].clone();
        let printed = ClifPrinter
            .print(&routine, &target)
            .expect("print native routine");
        assert_eq!(printed.stages.len(), 1);
        assert_eq!(printed.stages[0].entry, "native_product.routine_gemm");
        assert_native_gemm_bindings(&printed.stages[0].bindings);
        let element = classes.last().unwrap().clone();
        assert!(
            element
                .name
                .ends_with(if row_class { ".cpu_row" } else { ".cpu" })
        );
        let memory = memory(&case)
            .with_extent("a", 1, m as u64)
            .with_extent("a", 2, k as u64)
            .with_extent("w", 2, n as u64);
        let mut reference = memory.clone();
        run_reference(&element, &mut reference).expect("f64 element reference");
        let expected = reference.reference("y").expect("reference output");
        let routine_got = native(&routine, &memory, &[(0, 1)]);
        let element_got = native(
            &element,
            &memory,
            &[(0, if row_class { m } else { m * n } as u32)],
        );
        assert_eq!(routine_got.status[0], 0, "routine {m}x{k}x{n}");
        assert_eq!(element_got.status[0], 0, "KIR {m}x{k}x{n}");
        let routine_bytes = &routine_got.buffers["y"];
        let element_bytes = &element_got.buffers["y"];
        let routine_values: Vec<f32> = routine_bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 bytes")))
            .collect();
        let element_values: Vec<f32> = element_bytes
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 bytes")))
            .collect();
        let left = data(3, m * k, 2.0);
        let right = data(5, k * n, 2.0);
        for row in 0..m {
            for col in 0..n {
                let sum_abs: f64 = (0..k)
                    .map(|inner| {
                        f64::from(left[row * k + inner]).abs()
                            * f64::from(right[inner * n + col]).abs()
                    })
                    .sum();
                let index = row * n + col;
                assert!(
                    reduction_within_bound(routine_values[index], expected[index], k, sum_abs),
                    "routine reference at {m}x{k}x{n}, element {index}"
                );
                assert!(
                    reduction_within_bound(element_values[index], expected[index], k, sum_abs),
                    "KIR reference at {m}x{k}x{n}, element {index}"
                );
            }
        }
        if (m, k, n) == (1, 1, 1) || k == 0 {
            assert_eq!(routine_bytes, element_bytes, "exact {m}x{k}x{n}");
        }
    }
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

#[test]
fn native_gemm_rejects_unsupported_layouts() {
    let program = routine_program();
    let radix_kir::StageWork::Routine(mut call) = program.stages[0].work.clone() else {
        panic!("routine")
    };
    assert!(super::native_gemm_layout(&call));
    call.params.swap(0, 1);
    assert!(!super::native_gemm_layout(&call));
    call.params.swap(0, 1);
    let RoutineOp::Gemm { m, .. } = &mut call.op;
    *m = Size::lit(1);
    assert!(!super::native_gemm_layout(&call));

    let mut renamed = program;
    let radix_kir::StageWork::Routine(call) = &mut renamed.stages[0].work else {
        panic!("routine")
    };
    call.name = "other.gemm".into();
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    validate(&renamed, &target).expect("renamed routine is valid");
}

#[cfg(not(target_os = "macos"))]
#[test]
fn native_gemm_non_macos_refuses_by_name() {
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    let program = routine_program();
    assert!(matches!(
        super::compile_lane_stage(&program, &target, 0),
        Err(radix_kir::printer::PrintError::RoutineStage { stage: 1, routine, .. })
            if routine == "product.routine_gemm"
    ));
    assert!(matches!(
        super::compile_lane_stage(&program, &target, 1),
        Err(radix_kir::printer::PrintError::NotImplemented { .. })
    ));
    let mut renamed = program.clone();
    let radix_kir::StageWork::Routine(call) = &mut renamed.stages[0].work else {
        panic!("routine")
    };
    call.name = "other.gemm".into();
    validate(&renamed, &target).expect("renamed routine is valid");
    assert!(matches!(
        super::compile_lane_stage(&renamed, &target, 0),
        Err(radix_kir::printer::PrintError::RoutineStage { stage: 1, routine, .. })
            if routine == "other.gemm"
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn native_gemm_compiler_refuses_valid_reordered_and_literal_calls() {
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    let mut program = routine_program();
    let radix_kir::StageWork::Routine(call) = &mut program.stages[0].work else {
        panic!("routine")
    };
    call.params.swap(0, 1);
    validate(&program, &target).expect("reordered routine is valid");
    assert!(matches!(
        ClifPrinter.print(&program, &target),
        Err(radix_kir::printer::PrintError::RoutineStage { stage: 1, .. })
    ));
    assert!(matches!(
        super::compile_lane_stage(&program, &target, 0),
        Err(radix_kir::printer::PrintError::RoutineStage { stage: 1, .. })
    ));
    let radix_kir::StageWork::Routine(call) = &mut program.stages[0].work else {
        panic!("routine")
    };
    call.params.swap(0, 1);
    let RoutineOp::Gemm { m, .. } = &mut call.op;
    *m = Size::lit(1);
    validate(&program, &target).expect("literal dimension is valid");
    assert!(matches!(
        super::compile_lane_stage(&program, &target, 0),
        Err(radix_kir::printer::PrintError::RoutineStage { stage: 1, .. })
    ));
}

#[cfg(target_os = "macos")]
#[test]
fn native_gemm_checks_buffer_alignment() {
    use crate::abi::{FATAL_BOUNDS, PackedArgRepr, STATUS_FATAL, STATUS_OK};

    let mut buffers = [vec![1.0f32; 6], vec![1.0; 12], vec![0.0; 8]];
    let mut block = [0u8; 16];
    block[0..4].copy_from_slice(&2u32.to_le_bytes());
    block[4..8].copy_from_slice(&3u32.to_le_bytes());
    block[8..12].copy_from_slice(&4u32.to_le_bytes());
    let mut rows: Vec<_> = buffers
        .iter_mut()
        .map(|b| PackedArgRepr {
            read: b.as_ptr().cast(),
            scratch: b.as_mut_ptr().cast(),
            len: b.len() * 4,
            element: 4,
        })
        .collect();
    rows.push(PackedArgRepr {
        read: block.as_ptr(),
        scratch: std::ptr::null_mut(),
        len: block.len(),
        element: 0,
    });
    let run = |rows: &[PackedArgRepr]| {
        let mut status = [0; 4];
        unsafe { super::native_gemm_entry(0, 1, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        status
    };
    assert_eq!(run(&rows)[0], STATUS_OK);
    // Only input read pointers and output scratch are used by the bridge.
    let (scratch, read) = (rows[0].scratch, rows[2].read);
    rows[0].scratch = scratch.wrapping_add(1);
    rows[2].read = read.wrapping_add(1);
    assert_eq!(run(&rows)[0], STATUS_OK);
    rows[0].scratch = scratch;
    rows[2].read = read;
    // The block row is a packed byte row and may be unaligned like any byte row.
    let mut unaligned_block = [0u8; 17];
    unaligned_block[1..].copy_from_slice(&block);
    rows[3].read = unaligned_block.as_ptr().wrapping_add(1);
    assert_eq!(run(&rows)[0], STATUS_OK);
    rows[3].read = block.as_ptr();
    for slot in 0..3 {
        let (read, scratch) = (rows[slot].read, rows[slot].scratch);
        if slot == 2 {
            rows[slot].scratch = scratch.wrapping_add(1);
        } else {
            rows[slot].read = read.wrapping_add(1);
        }
        let status = run(&rows);
        assert_eq!(
            (status[0], status[2]),
            (STATUS_FATAL, FATAL_BOUNDS),
            "slot {slot}"
        );
        rows[slot].read = read;
        rows[slot].scratch = scratch;
    }
    // Empty inputs need no alignment, but k=0 still writes the output.
    block[4..8].copy_from_slice(&0u32.to_le_bytes());
    rows[0].read = rows[0].read.wrapping_add(1);
    rows[1].read = rows[1].read.wrapping_add(1);
    assert_eq!(run(&rows)[0], STATUS_OK);
    rows[2].scratch = rows[2].scratch.wrapping_add(1);
    let status = run(&rows);
    assert_eq!((status[0], status[2]), (STATUS_FATAL, FATAL_BOUNDS));

    // Zero output extent never enters the bridge, even with an unaligned output.
    block[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(run(&rows)[0], STATUS_OK);
    let mut status = [0; 4];
    unsafe { super::native_gemm_entry(1, 2, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!(status[0], STATUS_OK);
}

#[cfg(target_os = "macos")]
#[test]
fn native_gemm_checks_packed_lengths() {
    use crate::abi::{FATAL_BOUNDS, PackedArgRepr, STATUS_FATAL};
    let mut buffers = [vec![0u8; 24], vec![0; 48], vec![0; 32]];
    let mut block = [0u8; 16];
    block[0..4].copy_from_slice(&2u32.to_le_bytes());
    block[4..8].copy_from_slice(&3u32.to_le_bytes());
    block[8..12].copy_from_slice(&4u32.to_le_bytes());
    let mut rows: Vec<_> = buffers
        .iter_mut()
        .map(|b| PackedArgRepr {
            read: b.as_ptr(),
            scratch: b.as_mut_ptr(),
            len: b.len(),
            element: 4,
        })
        .collect();
    rows.push(PackedArgRepr {
        read: block.as_ptr(),
        scratch: std::ptr::null_mut(),
        len: block.len(),
        element: 0,
    });
    for slot in 0..4 {
        let old = rows[slot].len;
        rows[slot].len = old - 1;
        let mut status = [0; 4];
        unsafe { super::native_gemm_entry(0, 1, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
        assert_eq!(status[0], STATUS_FATAL, "slot {slot}");
        assert_eq!(status[2], FATAL_BOUNDS, "slot {slot}");
        rows[slot].len = old;
    }
    // k=0 still writes the entire output.
    block[4..8].copy_from_slice(&0u32.to_le_bytes());
    rows[2].len -= 1;
    let mut status = [0; 4];
    unsafe { super::native_gemm_entry(0, 1, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
    assert_eq!((status[0], status[2]), (STATUS_FATAL, FATAL_BOUNDS));
}
