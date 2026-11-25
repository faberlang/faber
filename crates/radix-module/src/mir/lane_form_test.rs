//! Lane-form lowering of a top-level `thread lane` loop (gpu-reset C4-0).

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::lower::lane_form::{LANE_FORM_POST_LOOP_ISSUE, LANE_FORM_SECOND_REGION_ISSUE};
use crate::mir::{KernelLowering, MirError, MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::dump::dump_program;
use radix_mir::{MirLocalId, MirParamMode};

fn english(source: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n{source}")
}

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "lane-form.fab",
        &english(source),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

/// The dump of the lowered program plus the modes of `f0`'s parameters.
fn lower(source: &str, kernel_lowering: KernelLowering) -> Result<(String, Vec<MirParamMode>), Vec<MirError>> {
    let unit = analyze(source);
    let options = MirLoweringOptions { kernel_lowering, ..Default::default() };
    lower_analyzed_unit(unit.application_view(), options).map(|lowered| {
        let program = lowered.validated.program();
        let modes = program.functions[0]
            .params
            .iter()
            .map(|param| param.mode)
            .collect();
        (dump_program(program), modes)
    })
}

/// The block lines of `f0`, with the `: ty#N` suffixes dropped so the
/// snapshot does not depend on type-arena numbering.
fn blocks_of_f0(dump: &str) -> Vec<String> {
    let start = dump.find("function f0 ").expect("f0 in the dump");
    let function = &dump[start..];
    let function = &function[..function.find("\n}\n").map_or(function.len(), |end| end + 2)];
    let blocks = &function[function.find("  bb0:").expect("f0 has blocks")..];
    blocks
        .lines()
        .filter(|line| *line != "}")
        .map(|line| {
            line.split(": ty#")
                .next()
                .unwrap_or(line)
                .trim_end()
                .to_owned()
        })
        .collect()
}

const COPY: &str = r"
@ kernel
@ public
fn copy(tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v
    }
}
main {}
";

#[test]
fn copy_lowers_to_the_lane_form() {
    let (dump, modes) = lower(COPY, KernelLowering::Device).expect("device lowering validates");
    assert_eq!(
        modes,
        [MirParamMode::Owned, MirParamMode::MutRef, MirParamMode::Lane],
        "the lane id is the one trailing Lane builtin parameter"
    );
    let expected = [
        "  bb0:",
        "    %0 = extent _0 axis 0",
        "    %1 = extent _0 axis 1",
        "    %2 = %0 * %1",
        "    %3 = _2 >= %2",
        "    branch %3 bb1 bb2",
        "  bb1:",
        "    return",
        "  bb2:",
        "    %4 = _2 % %1",
        "    %5 = _2 / %1",
        "    _3 = %5",
        "    _4 = %4",
        "    _5 = _0[_2]",
        "    %6 = extent _1 axis 1",
        "    %7 = _3 * %6",
        "    %8 = %7 + _4",
        "    _1[%8] = _5",
        "    goto bb3",
        "  bb3:",
        "    return",
    ];
    assert_eq!(blocks_of_f0(&dump), expected, "{dump}");
    assert!(!dump.contains("tensor_get") && !dump.contains("tensor_shape"), "{dump}");
}

#[test]
fn lowered_lane_metadata_keeps_the_iteration_source_local() {
    let unit = analyze(
        r#"
@ kernel
@ public
fn copy(tensor<f32, [3]> other, tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v + other[0]
    }
}
main {}
"#,
    );
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() },
    )
    .expect("device lane form lowers");
    let function = &lowered.validated.program().functions[0];
    let metadata = lowered
        .device_function_metadata
        .get(&function.id)
        .expect("device metadata");
    assert_eq!(metadata.lane_domain_local, Some(MirLocalId(1)));
}

#[test]
fn a_lane_region_over_a_shift_view_takes_the_base_parameter_for_its_domain() {
    let unit = analyze(
        r#"
@ kernel
@ public
fn iterate(tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src.shift([0, -1]).edge<wrap>() at [i, j] thread lane let w {
        dst[[i, j]] ← w * 10.0 + src[[i, j]]
    }
}
main {}
"#,
    );
    let lowered = lower_analyzed_unit(
        unit.application_view(),
        MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() },
    )
    .expect("device lane form lowers");
    let function = &lowered.validated.program().functions[0];
    let metadata = lowered
        .device_function_metadata
        .get(&function.id)
        .expect("device metadata");
    assert_eq!(
        metadata.lane_domain_local,
        Some(MirLocalId(0)),
        "the view has its base's shape: the domain is the parameter it reads"
    );
}

#[test]
fn host_form_of_the_same_kernel_is_unchanged() {
    let (dump, modes) = lower(COPY, KernelLowering::Host).expect("host lowering validates");
    assert_eq!(
        modes,
        [MirParamMode::Owned, MirParamMode::MutRef],
        "host form has no lane parameter"
    );
    let expected = [
        "  bb0:",
        "    %0 = runtime collection tensor_shape(_0) -> ty#38",
        "    %1 = runtime collection index(%0, const int 0) -> ty#39",
        "    %2 = option unwrap_assume(%1)",
        "    %3 = runtime collection index(%0, const int 1) -> ty#39",
        "    %4 = option unwrap_assume(%3)",
        "    _3 = const int 0",
        "    goto bb2",
        "  bb1:",
        "    return",
        "  bb2:",
        "    %5 = _3 < %2",
        "    branch %5 bb3 bb5",
        "  bb3:",
        "    _4 = const int 0",
        "    goto bb6",
        "  bb4:",
        "    %12 = _3 + const int 1",
        "    _3 = %12",
        "    goto bb2",
        "  bb5:",
        "    goto bb1",
        "  bb6:",
        "    %6 = _4 < %4",
        "    branch %6 bb7 bb9",
        "  bb7:",
        "    %7 = construct array",
        "    %8 = runtime collection tensor_get(_0, %7) -> ty#41",
        "    %9 = option unwrap_assume(%8)",
        "    _2 = %9",
        "    %10 = construct array",
        "    runtime collection tensor_set(_1, %10, _2) -> ty#5",
        "    goto bb8",
        "  bb8:",
        "    %11 = _4 + const int 1",
        "    _4 = %11",
        "    goto bb6",
        "  bb9:",
        "    goto bb4",
    ];
    // The host snapshot keeps its `-> ty#N` call suffixes out of the
    // comparison too: only the op names and operands are pinned.
    let strip = |line: &str| line.split(" -> ty#").next().unwrap_or(line).to_owned();
    let actual: Vec<String> = blocks_of_f0(&dump).iter().map(|line| strip(line)).collect();
    let expected: Vec<String> = expected.iter().map(|line| strip(line)).collect();
    assert_eq!(actual, expected, "{dump}");
}

const TWO_REGIONS: &str = r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v
    }
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v + 1.0
    }
}
main {}
";

const POST_LOOP: &str = r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v
    }
    dst[[0, 0]] ← 1.0
}
main {}
";

fn issues(source: &str) -> Vec<String> {
    lower(source, KernelLowering::Device)
        .expect_err("the kernel must fail closed")
        .into_iter()
        .map(|error| error.issue)
        .collect()
}

#[test]
fn a_second_lane_region_fails_closed_with_a_named_issue() {
    assert_eq!(issues(TWO_REGIONS), [LANE_FORM_SECOND_REGION_ISSUE]);
}

#[test]
fn a_statement_after_the_lane_region_fails_closed_with_a_named_issue() {
    assert_eq!(issues(POST_LOOP), [LANE_FORM_POST_LOOP_ISSUE]);
}

#[test]
fn host_lowering_accepts_the_kernels_device_lowering_refuses() {
    for source in [TWO_REGIONS, POST_LOOP] {
        lower(source, KernelLowering::Host).expect("host form is the sequential oracle and has no lane regions");
    }
}

/// Gpu-reset C4-2g: the lane id and the grid arithmetic run in the `u32`
/// device word (the 32-bit GlobalInvocationX), not in `numerus` (i64). The
/// program-visible binders keep their `int` meaning (F9 ruling 27).
#[test]
fn lane_id_and_grid_arithmetic_are_u32_while_binders_stay_int() {
    use radix_types::{NumericWidth, Primitive, Type};
    let unit = analyze(COPY);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options).expect("device lowering validates");
    let types = &lowered.validated.validation().types;
    let function = &lowered.validated.program().functions[0];
    let u32_ty = types
        .find_sized_numeric(Primitive::Numerus, NumericWidth::U32)
        .expect("device lowering interns the u32 word");
    let int_ty = types.primitive(Primitive::Numerus);
    assert!(matches!(
        types.get(u32_ty),
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U32)
    ));
    let lane = function
        .params
        .iter()
        .find(|param| param.mode == MirParamMode::Lane)
        .expect("lane parameter");
    assert_eq!(lane.ty.semantic_id(), u32_ty, "the Lane builtin is the u32 invocation id");
    // %0 %1 extents, %2 product, %3 guard (bool), %4 lane % E1, %5 lane / E1.
    let temp = |index: usize| function.temps[index].ty.semantic_id();
    for index in [0, 1, 2, 4, 5] {
        assert_eq!(temp(index), u32_ty, "temp %{index} runs in the u32 word");
    }
    let binders: Vec<_> = function
        .locals
        .iter()
        .filter(|local| local.name.is_some())
        .collect();
    assert!(
        binders.iter().any(|local| local.ty.semantic_id() == int_ty),
        "the coordinate binders keep their `int` meaning"
    );
}

#[test]
fn coordinate_float_conversions_take_the_int_binder_directly() {
    use radix_mir::{MirIntrinsic, MirOperand, MirPlaceBase, MirStatementKind};
    use radix_types::{NumericWidth, Primitive, Type};
    let source = COPY.replace("dst[[i, j]] ← v", "dst[[i, j]] ← (i ↦ f32) + (j ↦ f32)");
    let unit = analyze(&source);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options)
        .expect("coordinate conversions must agree with their operand types");
    let types = &lowered.validated.validation().types;
    let function = &lowered.validated.program().functions[0];
    let int_ty = types.primitive(Primitive::Numerus);
    assert_eq!(
        function
            .locals
            .iter()
            .filter(|local| local.name.is_some() && local.ty.semantic_id() == int_ty)
            .count(),
        2
    );
    let mut sources = Vec::new();
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
            continue;
        };
        assert_eq!(conversion.source_ty.semantic_id(), int_ty);
        sources.push(call.args[0].clone());
    }
    assert_eq!(sources.len(), 2);
    for source in &sources {
        let MirOperand::Place(place) = source else {
            panic!("a coordinate conversion reads the binder place: {source:?}");
        };
        let MirPlaceBase::Local(local) = place.base else {
            panic!("a coordinate conversion reads a local binder: {place:?}");
        };
        assert!(place.projections.is_empty(), "no i32 view temp: {place:?}");
        assert_eq!(
            function.locals[local.0 as usize].ty.semantic_id(),
            int_ty,
            "the conversion source is the int binder local"
        );
    }
    assert!(
        !function
            .locals
            .iter()
            .map(|local| local.ty)
            .chain(function.temps.iter().map(|temp| temp.ty))
            .any(|ty| matches!(
                types.get(ty.semantic_id()),
                Type::SizedNumeric(Primitive::Numerus, NumericWidth::I32)
            )),
        "no i32 coordinate carrier is materialized"
    );
}

// ---------------------------------------------------------------------------
// Lane-region identity: an inner loop at a lane body's tail is never the
// lane region. The HIR lowerer builds nested `Itera` nodes from a stale
// `current_span`, so a tail inner loop can carry the same span as its
// enclosing lane loop; the region is therefore keyed by node identity
// (`LaneRegion::id`), never by span.
// ---------------------------------------------------------------------------

/// One lane writing several columns of its own row through a serial inner
/// `for from` loop that is the last statement of the lane body.
const ROW_LOOPED: &str = r"
@ kernel
@ public
fn row_looped(tensor<f32, [6]> src, tensor<f32, [4]> cols, mut tensor<f32, [6, 4]> out) → void {
    for from src at [s] thread lane let v {
        for from cols at [c] let cv {
            out[[s, c]] ← v * cv
        }
    }
}
main {}
";

/// A serial inner `for range` loop that is the last statement of the lane
/// body (the store sits inside it), and the same kernel with the store after
/// the loop.
const SUM_INSIDE: &str = r"
@ kernel
@ public
fn sum_inside(tensor<f32, [6]> src, mut tensor<f32, [6]> out) → void {
    for from src at [s] thread lane let v {
        mut f32 acc ← 0.0
        for range 0 ‥ 4 let k {
            acc ← acc + v * ((k + 1) ↦ f32)
            out[[s]] ← acc
        }
    }
}
main {}
";

/// One lane writing all six columns of its own row in straight-line code:
/// no inner loop, six repeated stores to the lane's own cells.
const SIX_COMPONENTS: &str = r"
@ kernel
@ public
fn components(tensor<f32, [4]> src, mut tensor<f32, [4, 6]> out) → void {
    for from src at [s] thread lane let v {
        out[[s, 0]] ← v
        out[[s, 1]] ← v * 2.0
        out[[s, 2]] ← v * 3.0
        out[[s, 3]] ← v * 4.0
        out[[s, 4]] ← v * 5.0
        out[[s, 5]] ← v * 6.0
    }
}
main {}
";

const SUM_AFTER: &str = r"
@ kernel
@ public
fn sum_after(tensor<f32, [6]> src, mut tensor<f32, [6]> out) → void {
    for from src at [s] thread lane let v {
        mut f32 acc ← 0.0
        for range 0 ‥ 4 let k {
            acc ← acc + v * ((k + 1) ↦ f32)
        }
        out[[s]] ← acc
    }
}
main {}
";

/// `blocks_of_f0` with the runtime-call `-> ty#N` suffixes also dropped, so
/// lines with calls compare by op name and operands only.
fn op_blocks(dump: &str) -> Vec<String> {
    blocks_of_f0(dump)
        .into_iter()
        .map(|line| {
            line.split(" -> ty#")
                .next()
                .unwrap_or(&line)
                .trim_end()
                .to_owned()
        })
        .collect()
}

#[test]
fn a_tail_inner_from_loop_lowers_as_an_ordinary_loop() {
    let (dump, modes) = lower(ROW_LOOPED, KernelLowering::Device)
        .unwrap_or_else(|errors| panic!("the tail inner loop must not be taken for the lane region: {errors:?}"));
    assert_eq!(
        modes,
        [
            MirParamMode::Owned,
            MirParamMode::Owned,
            MirParamMode::MutRef,
            MirParamMode::Lane
        ],
        "exactly one lane parameter: the region"
    );
    // The lane region is the outer loop over `src`: the guard reads the lane
    // against src's extent (6), the element binder is src[lane], and the
    // inner loop over `cols` is an ordinary counted loop reading through
    // `tensor_get` — never a second lane form over the outer lane id.
    let expected = [
        "  bb0:",
        "    %0 = _3 >= const int 6",
        "    branch %0 bb1 bb2",
        "  bb1:",
        "    return",
        "  bb2:",
        "    _4 = _3",
        "    _5 = _0[_3]",
        "    _7 = const int 0",
        "    goto bb5",
        "  bb3:",
        "    return",
        "  bb4:",
        "    goto bb3",
        "  bb5:",
        "    %1 = _7 < const int 4",
        "    branch %1 bb6 bb8",
        "  bb6:",
        "    %2 = construct array",
        "    %3 = runtime collection tensor_get(_1, %2)",
        "    %4 = option unwrap_assume(%3)",
        "    _6 = %4",
        "    %5 = _4 * const int 4",
        "    %6 = %5 + _7",
        "    %7 = _5 * _6",
        "    _2[%6] = %7",
        "    goto bb7",
        "  bb7:",
        "    %8 = _7 + const int 1",
        "    _7 = %8",
        "    goto bb5",
        "  bb8:",
        "    goto bb4",
    ];
    assert_eq!(op_blocks(&dump), expected, "{dump}");
}

#[test]
fn a_tail_inner_range_loop_lowers_as_an_ordinary_loop() {
    // The same computation with the store after the inner loop lowers today;
    // the tail placement must not change which loop is the lane region.
    for source in [SUM_INSIDE, SUM_AFTER] {
        let (dump, modes) = lower(source, KernelLowering::Device).unwrap_or_else(|errors| {
            panic!("a tail inner range loop must not be taken for the lane region: {errors:?}")
        });
        assert_eq!(
            modes,
            [MirParamMode::Owned, MirParamMode::MutRef, MirParamMode::Lane],
            "exactly one lane parameter: the region"
        );
        assert!(dump.contains(">= const int 6"), "the guard reads src's extent: {dump}");
        assert!(
            dump.contains("const int 4"),
            "the inner range loop keeps its counted bound: {dump}"
        );
        assert!(
            !dump.contains("construct"),
            "a range loop materializes no coordinate array: {dump}"
        );
        assert!(dump.contains("_1[_3] = "), "the store writes the lane's own cell: {dump}");
    }
}

#[test]
fn six_straight_line_component_stores_lower_to_one_lane_region() {
    let (dump, modes) = lower(SIX_COMPONENTS, KernelLowering::Device)
        .unwrap_or_else(|errors| panic!("straight-line stores to a lane's own row must lower: {errors:?}"));
    assert_eq!(
        modes,
        [MirParamMode::Owned, MirParamMode::MutRef, MirParamMode::Lane],
        "exactly one lane parameter: the region"
    );
    let stores = dump
        .lines()
        .filter(|line| line.contains("_1[") && line.contains("] = "))
        .count();
    assert_eq!(stores, 6, "six stores into the lane's own row: {dump}");
}

#[test]
fn lane_coordinate_clamp_lowers_direct_receivers_and_arguments_at_both_ranks() {
    let rank_one = r#"
@ kernel
@ public
fn clamp(
    tensor<i32, [4]> src,
    mut tensor<i32, [4]> minimum,
    mut tensor<i32, [4]> maximum,
    mut tensor<i32, [4]> chained,
    mut tensor<i32, [4]> argument,
    mut tensor<i32, [4]> edge
) → void {
    for from src at [i] thread lane let value {
        minimum[[i]] ← i.minimum(2)
        maximum[[i]] ← i.maximum(2)
        chained[[i]] ← i.maximum(1).minimum(2)
        argument[[i]] ← i.maximum(i)
        edge[[i]] ← i.maximum(2147483647)
    }
}
main {}
"#;
    let (rank_one_dump, _) = lower(rank_one, KernelLowering::Device)
        .expect("rank-one device lowering validates direct min/max receivers and arguments");
    assert_eq!(
        rank_one_dump.matches("runtime collection maximum").count(),
        4,
        "{rank_one_dump}"
    );
    assert_eq!(
        rank_one_dump.matches("runtime collection minimum").count(),
        2,
        "{rank_one_dump}"
    );

    let rank_two = r#"
@ kernel
@ public
fn clamp(
    tensor<i32, [2, 2]> src,
    mut tensor<i32, [2, 2]> maximum,
    mut tensor<i32, [2, 2]> minimum,
    mut tensor<i32, [2, 2]> chained
) → void {
    for from src at [i, j] thread lane let value {
        maximum[[i, j]] ← i.maximum(j)
        minimum[[i, j]] ← j.minimum(i)
        chained[[i, j]] ← i.maximum(j).minimum(1)
    }
}
main {}
"#;
    let (rank_two_dump, _) = lower(rank_two, KernelLowering::Device)
        .expect("rank-two device lowering validates coordinate receiver and argument carriers");
    assert_eq!(
        rank_two_dump.matches("runtime collection maximum").count(),
        2,
        "{rank_two_dump}"
    );
    assert_eq!(
        rank_two_dump.matches("runtime collection minimum").count(),
        2,
        "{rank_two_dump}"
    );
}

/// The host form (the sequential oracle) prints one tensor line per call.
#[cfg(feature = "interpreter")]
fn host_form_lines(source: &str) -> Vec<String> {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_host_kernels(),
    );
    let mut host = crate::mir::BufferHost::default();
    crate::mir::run_source(&session, "lane-form-run.fab", &english(source), &mut host)
        .unwrap_or_else(|error| panic!("the host form must run: {error:?}"));
    host.stdout_lines
}

#[cfg(feature = "interpreter")]
fn device_form_lanes(
    source: &str,
    args: Vec<radix_mir_interpreter::Value>,
    grid: u32,
) -> Vec<radix_mir_interpreter::Value> {
    use radix_mir_interpreter::kernel_lanes::run_device_form_lanes;
    let unit = analyze(source);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options)
        .unwrap_or_else(|errors| panic!("device lowering: {errors:?}"));
    let validated = &lowered.validated;
    let function = &validated.program().functions[0];
    let lane_param = function
        .params
        .iter()
        .find(|param| param.mode == MirParamMode::Lane)
        .expect("the lane parameter");
    let builtins = [radix_mir::MirKernelBuiltinInput {
        local: lane_param.local,
        source_name: None,
        builtin: radix_mir::MirKernelBuiltin::GlobalInvocationX,
        ty: lane_param.ty,
    }];
    let mut host = crate::mir::BufferHost::default();
    let lanes = (0..grid + 2).map(|lane| [lane, 0, 0]);
    run_device_form_lanes(validated, function.id, &mut host, &args, &builtins, lanes)
        .unwrap_or_else(|failure| panic!("lane run: {:?}", failure.errors));
    args
}

#[cfg(feature = "interpreter")]
fn tensor_argument(values: &[f32], shape: &[i64]) -> radix_mir_interpreter::Value {
    use radix_mir_interpreter::value::TensorValue;
    let data = values
        .iter()
        .map(|value| radix_mir_interpreter::Value::Float(f64::from(*value)))
        .collect();
    radix_mir_interpreter::Value::Tensor(std::rc::Rc::new(std::cell::RefCell::new(
        TensorValue::try_contiguous(data, shape.to_vec()).expect("contiguous tensor"),
    )))
}

#[cfg(feature = "interpreter")]
fn tensor_contents(argument: &radix_mir_interpreter::Value) -> Vec<f32> {
    let radix_mir_interpreter::Value::Tensor(tensor) = argument else {
        panic!("not a tensor");
    };
    tensor
        .borrow()
        .data
        .to_values()
        .iter()
        .map(|element| match element {
            radix_mir_interpreter::Value::Float(value) => *value as f32,
            other => panic!("non-float element {other:?}"),
        })
        .collect()
}

/// Row `s` of the expected output: `(s + 1) * [1, 2, 3, 4]`.
#[cfg(feature = "interpreter")]
fn row_major_rows() -> Vec<f32> {
    (1..=6)
        .flat_map(|row| [1, 2, 3, 4].map(|column| row as f32 * column as f32))
        .collect()
}

#[cfg(feature = "interpreter")]
#[test]
fn row_write_device_form_matches_the_host_form_lane_by_lane() {
    let source = ROW_LOOPED.replace(
        "main {}",
        r"
main {
    let tensor<f32, [6]> src ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tensor<f32, [6]>
    let tensor<f32, [4]> cols ← [1.0, 2.0, 3.0, 4.0] ↦ tensor<f32, [4]>
    mut tensor<f32, [6, 4]> out ← tf32[6, 4] {}
    do device {
        row_looped(src, cols, mut out)
    }
    catch err {
        print err
    }
    print out
}",
    );
    let oracle = host_form_lines(&source);
    assert_eq!(oracle.len(), 1, "one printed row-major tensor: {oracle:?}");

    let src = tensor_argument(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);
    let cols = tensor_argument(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let out = tensor_argument(&[0.0; 24], &[6, 4]);
    let args = device_form_lanes(&source, vec![src, cols, out.clone()], 6);
    let expected = row_major_rows();
    assert_eq!(tensor_contents(&args[2]), expected, "every lane wrote its whole row");
    let printed: Vec<f32> = oracle[0]
        .trim_matches(|c| c == '[' || c == ']')
        .split(", ")
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|_| panic!("runner value {value:?}"))
        })
        .collect();
    assert_eq!(tensor_contents(&args[2]), printed, "device form equals the host form");
}

#[cfg(feature = "interpreter")]
#[test]
fn tail_range_loop_device_form_matches_the_host_form_lane_by_lane() {
    let source = SUM_INSIDE.replace(
        "main {}",
        r"
main {
    let tensor<f32, [6]> src ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tensor<f32, [6]>
    mut tensor<f32, [6]> out ← tf32[6] {}
    do device {
        sum_inside(src, mut out)
    }
    catch err {
        print err
    }
    print out
}",
    );
    let oracle = host_form_lines(&source);
    assert_eq!(oracle.len(), 1, "one printed tensor: {oracle:?}");

    let src = tensor_argument(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[6]);
    let out = tensor_argument(&[0.0; 6], &[6]);
    let args = device_form_lanes(&source, vec![src, out.clone()], 6);
    let expected: Vec<f32> = (1..=6).map(|value| 10.0 * value as f32).collect();
    assert_eq!(tensor_contents(&args[1]), expected, "10 * v per lane");
    let printed: Vec<f32> = oracle[0]
        .trim_matches(|c| c == '[' || c == ']')
        .split(", ")
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|_| panic!("runner value {value:?}"))
        })
        .collect();
    assert_eq!(tensor_contents(&args[1]), printed, "device form equals the host form");
}
