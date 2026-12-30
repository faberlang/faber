//! Behaviour tests of the KIR printer for Metal: the printed text states what
//! the program means (explicit FMA, math namespaces, the kernel ABI), and
//! everything outside the subset is refused by name.

use crate::kir::MetalPrinter;
use radix_kir::build::expr::{
    self, add, convert, convert_with, fma, group_size_x, group_x, lit_bool, lit_f32, lit_i32,
    lit_u32, lit_u64, lt, math1, mul, select, sub, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{AtomicOp, MathFn, MemoryOrder, Rounding, Scope, StorePolicy};
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, Printed, Printer, RefusalClass};
use radix_kir::types::AccessWidth;
use radix_kir::validate::ValidationError;
use radix_kir::{Determinism, Kernel, KernelTier, Launch, Program, ScalarType, Size, Target};

fn metal() -> Target {
    Target::metal()
}

fn program_at(tier: KernelTier, kernel: Kernel) -> Program {
    let mut p = ProgramBuilder::new("t", &metal(), tier);
    p.stage(kernel, Launch::linear(Size::lit(32), Size::lit(1)));
    p.build()
}

fn program_of(kernel: Kernel) -> Program {
    program_at(KernelTier::Default, kernel)
}

fn print(program: &Program) -> Result<Printed, PrintError> {
    MetalPrinter.print(program, &metal())
}

fn text(printed: &Printed) -> &str {
    printed
        .artifact
        .text()
        .expect("the Metal printer prints text")
}

#[test]
fn a_signed_word_intermediate_outside_i64_is_refused_by_capability_name() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::capability::Feature;
    use radix_kir::ir::{ArithOp, Expr};

    let target = metal();
    let mut k = KernelBuilder::new("wide_intermediate");
    let a = k.scalar("a", ScalarType::I64);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let sum = Expr::arith(ArithOp::Add, a, lit_int(ScalarType::I64, 1));
    let value = Expr::arith(ArithOp::Div, sum, lit_int(ScalarType::I64, 2));
    k.store(out.at(lit_u32(0)), value);
    let error = MetalPrinter
        .print(&program_of(k.finish()), &target)
        .expect_err("an i64-only carrier cannot preserve the intermediate");
    match error {
        PrintError::Refused { missing } => assert!(
            missing
                .missing
                .iter()
                .any(|requirement| requirement.feature == Feature::WideIntegerCarrier),
            "{}",
            missing.render()
        ),
        other => panic!("expected wide-carrier refusal, got {other:?}"),
    }
}

#[test]
fn one_constants_block_binds_the_window_and_three_slab_origins() {
    use radix_kir::ir::Expr;
    use radix_kir::param::{ConstantSlot, Param};

    let mut k = KernelBuilder::new("constants");
    k.buffer("a", ScalarType::U32, Access::Read);
    k.buffer("b", ScalarType::U32, Access::Read);
    k.buffer("c", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.param(Param::Constants {
        name: "cfg".into(),
        slots: vec![
            ConstantSlot::Window("window".into()),
            ConstantSlot::SlabOrigin { buffer: "a".into() },
            ConstantSlot::SlabOrigin { buffer: "b".into() },
            ConstantSlot::SlabOrigin { buffer: "c".into() },
        ],
    });
    let values = [
        Expr::Extract {
            vector: Box::new(Expr::RangeOf("window".into())),
            lane: 0,
        },
        Expr::Extract {
            vector: Box::new(Expr::SlabOriginOf("a".into())),
            lane: 0,
        },
        Expr::Extract {
            vector: Box::new(Expr::SlabOriginOf("b".into())),
            lane: 0,
        },
        Expr::Extract {
            vector: Box::new(Expr::SlabOriginOf("c".into())),
            lane: 0,
        },
    ];
    for (index, value) in values.into_iter().enumerate() {
        k.store(
            out.at(lit_u32(u32::try_from(index).expect("small index"))),
            radix_kir::build::expr::convert(value, ScalarType::U32),
        );
    }
    let mut p = ProgramBuilder::new("constants", &metal(), KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = print(&p.build()).expect("prints constants block");
    let msl = text(&printed);
    assert_eq!(msl.matches("k_cfg [[buffer(").count(), 1, "{msl}");
    assert!(msl.contains("constant uint2* k_cfg [[buffer("), "{msl}");
    assert!(
        msl.contains("k_cfg[0].x")
            && msl.contains("((constant ulong*)k_cfg)[1]")
            && msl.contains("((constant ulong*)k_cfg)[3]")
            && msl.contains("((constant ulong*)k_cfg)[5]"),
        "{msl}"
    );
}

/// The window, two extents, a number scalar and any `Param::Constants`
/// slots fold into one block; a record scalar keeps a binding of its own.
#[test]
fn the_constants_block_folds_the_window_extents_and_number_scalars() {
    use radix_kir::ir::Expr;
    use radix_kir::param::Param;
    use radix_kir::printer::BindingSource;
    use radix_kir::types::{Field, Record, Type};

    let record = Record {
        name: "pair".to_owned(),
        size: 8,
        align: 4,
        fields: vec![
            Field {
                name: "x".to_owned(),
                offset: 0,
                ty: Type::Scalar(ScalarType::F32),
            },
            Field {
                name: "y".to_owned(),
                offset: 4,
                ty: Type::Scalar(ScalarType::F32),
            },
        ],
    };
    assert!(record.is_consistent());
    let mut k = KernelBuilder::new("folded");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let fout = k.buffer("fout", ScalarType::F32, Access::Write);
    let rows = k.extent(&a, 0);
    let columns = k.extent(&a, 1);
    let scale = k.scalar("scale", ScalarType::F32);
    k.scalar("pair", Type::Record(record));
    k.param(Param::Range {
        name: "window".to_owned(),
    });
    k.store(out.at(lit_u32(0)), rows);
    k.store(out.at(lit_u32(1)), columns);
    k.store(
        out.at(lit_u32(2)),
        Expr::Extract {
            vector: Box::new(Expr::RangeOf("window".to_owned())),
            lane: 0,
        },
    );
    k.store(fout.at(lit_u32(0)), add(scale, expr::field_of("pair", "x")));
    let program = program_of(k.finish());
    let printed = print(&program).expect("prints");
    let msl = text(&printed);
    assert_eq!(msl.matches("k_stage [[buffer(").count(), 1, "{msl}");
    assert!(
        msl.contains("constant uint2* k_stage [[buffer(3)]]"),
        "{msl}"
    );
    assert!(!msl.contains(" e_a_0"), "{msl}");
    assert!(!msl.contains(" e_a_1"), "{msl}");
    assert!(!msl.contains(" r_window"), "{msl}");
    assert!(!msl.contains(" s_scale"), "{msl}");
    assert!(
        msl.contains("constant uchar* s_pair [[buffer(4)]]"),
        "{msl}"
    );

    let stage = &program.stages[0];
    let kernel = stage.kernel().expect("a kernel stage");
    let block =
        radix_kir::ConstantsBlock::layout("stage", &kernel.params).expect("the block lays out");
    assert_eq!(
        block
            .entries
            .iter()
            .map(|entry| (entry.offset, entry.value.name().to_owned()))
            .collect::<Vec<_>>(),
        vec![
            (0, "a".to_owned()),
            (4, "a".to_owned()),
            (8, "scale".to_owned()),
            (16, "window".to_owned()),
        ],
        "{block:?}"
    );
    let bindings = &printed.stages[0].bindings;
    assert_eq!(
        bindings
            .iter()
            .map(|binding| binding.slot)
            .collect::<Vec<_>>(),
        (0..bindings.len() as u32).collect::<Vec<_>>()
    );
    assert_eq!(
        bindings
            .iter()
            .filter(|binding| matches!(binding.source, BindingSource::Constants(_)))
            .count(),
        1
    );
    assert!(matches!(
        &bindings[3].source,
        BindingSource::Constants(found) if found == &block
    ));
}

/// `out[i] = fma(a[i], b[i], c[i])` for `i < n`, `n` a run-time extent.
#[allow(
    clippy::many_single_char_names,
    reason = "a, b, c, k, n, i and p are the operand names of the fma program"
)]
fn fma_tail() -> Program {
    let mut k = KernelBuilder::new("fma_tail");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let b = k.buffer("b", ScalarType::F32, Access::Read);
    let c = k.buffer("c", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let n = k.extent(&out, 0);
    let i = k.bind(add(mul(group_x(), group_size_x()), thread_x()));
    k.if_then(lt(i.clone(), n), |k| {
        k.store(
            out.at(i.clone()),
            fma(a.load(i.clone()), b.load(i.clone()), c.load(i)),
        )
    });
    let mut p = ProgramBuilder::new("fma_tail", &metal(), KernelTier::Default);
    p.stage(
        k.finish(),
        Launch::linear(
            Size::lit(64),
            Size::extent("out", 0).div_ceil(Size::lit(64)),
        ),
    );
    p.build()
}

// ---- FMA policy ---------------------------------------------------------------

#[test]
fn an_explicit_fma_prints_as_a_real_fused_operation() {
    let printed = print(&fma_tail()).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("fma(b_a[v0], b_b[v0], b_c[v0])"), "{msl}");
}

#[test]
fn an_explicit_f16_fma_prints_as_a_native_half_fma() {
    let mut k = KernelBuilder::new("half_fma");
    let a = k.buffer("a", ScalarType::F16, Access::Read);
    let b = k.buffer("b", ScalarType::F16, Access::Read);
    let c = k.buffer("c", ScalarType::F16, Access::Read);
    let out = k.buffer("out", ScalarType::F16, Access::Write);
    let i = k.bind(thread_x());
    let half = |v| convert(v, ScalarType::F16);
    let result = fma(
        half(a.load(i.clone())),
        half(b.load(i.clone())),
        half(c.load(i.clone())),
    );
    k.store(out.at(i), convert(result, ScalarType::F32));
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(
        msl.contains("fma(half(float(b_a[v0])), half(float(b_b[v0])), half(float(b_c[v0])))"),
        "{msl}"
    );
}

#[test]
fn a_plain_multiply_and_add_is_not_turned_into_an_fma_by_the_printer() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        add(mul(lit_f32(2.0), lit_f32(3.0)), lit_f32(1.0)),
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(!msl.contains("fma("), "{msl}");
    assert!(msl.contains("((2.0f * 3.0f) + 1.0f)"), "{msl}");
}

fn program_with(tier: KernelTier, determinism: Determinism, kernel: Kernel) -> Program {
    let mut p = ProgramBuilder::new("t", &metal(), tier);
    p.determinism(determinism);
    p.stage(kernel, Launch::linear(Size::lit(32), Size::lit(1)));
    p.build()
}

#[test]
fn contraction_is_off_only_for_a_deterministic_program() {
    let pragma = "#pragma clang fp contract(off)";
    let kernel = || fma_tail().stages[0].kernel().expect("kernel stage").clone();
    // A bounded program permits contraction at every tier: no pragma.
    for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
        let printed = print(&program_with(tier, Determinism::Bounded, kernel())).expect("prints");
        assert!(
            !text(&printed).contains("contract"),
            "{tier:?}: {}",
            text(&printed)
        );
    }
    assert_eq!(
        program_at(KernelTier::Default, kernel()).determinism,
        Determinism::Bounded
    );
    // A deterministic program disables it at every tier, as the first line of
    // the kernel body, so it cannot reach another kernel in the library.
    for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
        let printed =
            print(&program_with(tier, Determinism::Deterministic, kernel())).expect("prints");
        assert!(
            text(&printed).contains(pragma),
            "{tier:?}: {}",
            text(&printed)
        );
        assert_eq!(text(&printed).matches(pragma).count(), 1);
        let body = text(&printed).find("{\n").expect("a kernel body");
        assert!(text(&printed).find(pragma) > Some(body));
        assert!(text(&printed).contains(&format!("{{\n    {pragma}\n")));
    }
}

#[test]
fn an_explicit_fma_still_prints_as_fma_in_a_deterministic_program() {
    let printed = print(&program_with(
        KernelTier::Default,
        Determinism::Deterministic,
        fma_tail().stages[0].kernel().expect("kernel stage").clone(),
    ))
    .expect("prints");
    assert!(
        text(&printed).contains("fma(b_a[v0], b_b[v0], b_c[v0])"),
        "{}",
        text(&printed)
    );
}

#[test]
fn a_deterministic_program_with_a_hardware_ordered_float_sum_is_refused_before_printing() {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let sum = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Subgroup,
        FoldOrder::Target,
        Size::lit(32),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    let kernel = k.finish();
    let error = print(&program_with(
        KernelTier::Default,
        Determinism::Deterministic,
        kernel,
    ))
    .unwrap_err();
    assert!(matches!(error, PrintError::Invalid(_)), "{error}");
    assert!(
        error.to_string().contains("deterministic program"),
        "{error}"
    );
}

// ---- the kernel ABI -----------------------------------------------------------

#[test]
fn the_kernel_binds_buffers_extents_and_scalars_by_parameter_position() {
    let mut k = KernelBuilder::new("abi");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::ReadWrite);
    let rows = k.extent(&a, 0);
    let scale = k.scalar("scale", ScalarType::F32);
    let ids = k.buffer("ids", ScalarType::U32, Access::Read);
    k.store(
        out.at(rows),
        add(scale, convert(ids.load(lit_u32(0)), ScalarType::F32)),
    );
    let _ = a;
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    for line in [
        "kernel void kir_abi(",
        "device const float* b_a [[buffer(0)]],",
        "device float* b_out [[buffer(1)]],",
        "constant uint2* k_stage [[buffer(2)]],",
        "device const uint* b_ids [[buffer(3)]],",
        "uint3 kir_tid [[thread_position_in_threadgroup]],",
        "uint3 kir_gid [[threadgroup_position_in_grid]],",
        "uint3 kir_gsz [[threads_per_threadgroup]],",
        "uint kir_sl [[thread_index_in_simdgroup]])",
    ] {
        assert!(msl.contains(line), "missing `{line}` in:\n{msl}");
    }
    assert!(
        msl.contains(
            "const float kir_stage_scalar_0 = (*(constant float*)((constant uchar*)k_stage + 4));"
        ),
        "{msl}"
    );
    assert!(
        msl.contains(
            "b_out[((constant uint*)k_stage)[0]] = (kir_stage_scalar_0 + ((float)b_ids[0u]));"
        ),
        "{msl}"
    );
    let stage = &printed.stages[0];
    assert_eq!(stage.entry, "kir_abi");
    assert_eq!(
        stage.bindings.iter().map(|b| b.slot).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(printed.extent_map.entries.len(), 1);
}

#[test]
fn the_launch_and_extent_map_travel_with_the_stage() {
    let program = fma_tail();
    let printed = print(&program).expect("prints");
    assert_eq!(printed.stages.len(), 1);
    assert_eq!(printed.stages[0].launch, program.stages[0].launch);
    assert_eq!(printed.extent_map, program.extent_map);
    assert_eq!(printed.stages[0].entry, "kir_fma_tail");
}

#[test]
fn stages_with_one_name_get_unique_entries() {
    let stage = || {
        let mut k = KernelBuilder::new("dup.name");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.store(out.at(lit_u32(0)), lit_f32(1.0));
        k.finish()
    };
    let mut p = ProgramBuilder::new("t", &metal(), KernelTier::Default);
    p.stage(stage(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.stage(stage(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = print(&p.build()).expect("prints");
    let entries: Vec<&str> = printed.stages.iter().map(|s| s.entry.as_str()).collect();
    assert_eq!(entries, vec!["kir_dup_name", "kir_dup_name_2"]);
    assert!(text(&printed).contains("kernel void kir_dup_name_2("));
}

#[test]
fn a_counted_loop_prints_its_counter_type_and_size_step() {
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let n = k.extent(&a, 0);
    let acc = k.var(ScalarType::F32, lit_f32(0.0));
    k.for_range(thread_x(), n, Size::lit(32), |k, i| {
        k.assign(acc, add(acc.get(), a.load(i)))
    });
    k.for_range(
        lit_i32(0),
        lit_i32(4),
        Size::extent("a", 0).div_ceil(Size::lit(8)),
        |_, _| {},
    );
    k.store(out.at(lit_u32(0)), acc.get());
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(
        msl.contains("for (uint v1 = kir_tid.x; v1 < ((constant uint*)k_stage)[0]; v1 += 32u) {"),
        "{msl}"
    );
    assert!(
        msl.contains(
            "for (int v2 = 0; v2 < 4; v2 += (int)(((((constant uint*)k_stage)[0] >> 3u) + ((((constant uint*)k_stage)[0] & 7u) != 0u ? 1u : 0u)))) {"
        ),
        "{msl}"
    );
    assert!(msl.contains("float v0;\n    v0 = 0.0f;"), "{msl}");
}

#[test]
fn ceiling_size_division_uses_shift_or_one_division_helper() {
    let mut k = KernelBuilder::new("ceil_sizes");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let b = k.buffer("b", ScalarType::F32, Access::Read);
    let _ = k.extent(&a, 0);
    let _ = k.extent(&b, 0);
    let value = Size::Add(Box::new(Size::extent("a", 0)), Box::new(Size::lit(7)));
    for divisor in [
        Size::lit(1),
        Size::lit(8),
        Size::lit(3),
        Size::extent("b", 0),
    ] {
        k.for_range(
            lit_i32(0),
            lit_i32(4),
            value.clone().div_ceil(divisor),
            |_, _| {},
        );
    }
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains(">> 0u) + (("), "{msl}");
    assert!(msl.contains("& 0u) != 0u"), "{msl}");
    assert!(msl.contains(">> 3u) + (("), "{msl}");
    assert!(msl.contains("& 7u) != 0u"), "{msl}");
    assert!(
        msl.contains("kir_div_ceil((((constant uint*)k_stage)[0] + 7u), 3u)"),
        "{msl}"
    );
    assert!(
        msl.contains(
            "kir_div_ceil((((constant uint*)k_stage)[0] + 7u), ((constant uint*)k_stage)[1])"
        ),
        "{msl}"
    );
    assert_eq!(
        msl.matches("static inline uint kir_div_ceil").count(),
        1,
        "{msl}"
    );
    assert!(
        msl.contains("uint q = a / b; return q + (q * b != a ? 1u : 0u);"),
        "{msl}"
    );
}

#[test]
fn if_else_select_compare_and_constants() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let flag = k.bind(lt(lit_i32(-3), lit_i32(i32::MIN)));
    k.if_else(
        flag,
        |k| k.store(out.at(lit_u32(0)), lit_i32(i32::MIN)),
        |k| {
            k.store(
                out.at(lit_u32(1)),
                select(lit_bool(true), lit_i32(-7), lit_i32(-2)),
            )
        },
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(
        msl.contains("const bool v0 = ((-3) < (-2147483647 - 1));"),
        "{msl}"
    );
    assert!(msl.contains("} else {"), "{msl}");
    assert!(msl.contains("(true ? (-7) : (-2))"), "{msl}");
}

#[test]
fn float_constants_round_trip() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    for (slot, value) in [0.1f32, -0.0, 1.0e-7, 3.0e20, f32::INFINITY, f32::NAN]
        .into_iter()
        .enumerate()
    {
        k.store(
            out.at(lit_u32(u32::try_from(slot).expect("a small slot"))),
            lit_f32(value),
        );
    }
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    for want in [
        "0.1f",
        "(-0.0f)",
        "1e-7f",
        "3e20f",
        "as_type<float>(0x7f800000u)",
        "as_type<float>(0x7fc00000u)",
    ] {
        assert!(msl.contains(want), "missing {want} in:\n{msl}");
    }
}

// ---- math ---------------------------------------------------------------------

fn math_program(tier: KernelTier, determinism: Determinism) -> Program {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let x = lit_f32(0.5);
    for (slot, func) in [
        MathFn::Exp,
        MathFn::Exp2,
        MathFn::Log,
        MathFn::Log2,
        MathFn::Floor,
        MathFn::Abs,
        MathFn::Sqrt,
        MathFn::Rsqrt,
        MathFn::Tanh,
    ]
    .into_iter()
    .enumerate()
    {
        k.store(
            out.at(lit_u32(u32::try_from(slot).expect("a small slot"))),
            math1(func, x.clone()),
        );
    }
    k.store(out.at(lit_u32(9)), math1(MathFn::Erf, x.clone()));
    k.store(
        out.at(lit_u32(10)),
        expr::math2(MathFn::Pow, x.clone(), lit_f32(3.0)),
    );
    let mut p = ProgramBuilder::new("t", &metal(), tier);
    p.determinism(determinism);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    p.build()
}

#[test]
fn math_uses_precise_at_default_bounded_expansions_for_deterministic_and_fast_under_relaxed() {
    let default = print(&math_program(KernelTier::Default, Determinism::Bounded)).expect("prints");
    let msl = text(&default);
    for want in [
        "static inline float kir_math_erf(float a0)",
        "precise::exp(0.5f)",
        "precise::exp2(0.5f)",
        "precise::log(0.5f)",
        "precise::log2(0.5f)",
        "(1.0f / precise::sqrt(0.5f))",
        "precise::tanh(0.5f)",
        "kir_math_erf(0.5f)",
        "precise::sqrt(0.5f)",
        "precise::pow(0.5f, 3.0f)",
    ] {
        assert!(msl.contains(want), "missing {want} in:\n{msl}");
    }
    assert!(!msl.contains("fast::"), "{msl}");
    assert!(!msl.contains("kir_math_exp("), "{msl}");
    assert!(!msl.contains("kir_math_exp2("), "{msl}");
    assert!(!msl.contains("kir_math_log("), "{msl}");
    assert!(!msl.contains("kir_math_log2("), "{msl}");
    assert!(!msl.contains("kir_math_tanh("), "{msl}");
    assert!(!msl.contains("kir_math_pow("), "{msl}");
    // Exact functions need no precision namespace.
    assert!(
        msl.contains("= floor(0.5f);") && msl.contains("= fabs(0.5f);"),
        "{msl}"
    );

    for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
        let det = print(&math_program(tier, Determinism::Deterministic)).expect("prints");
        let msl = text(&det);
        for want in [
            "static inline float kir_math_exp(float a0)",
            "static inline float kir_math_erf(float a0)",
            "#pragma clang fp contract(off)",
            "kir_math_exp(0.5f)",
            "kir_math_exp2(0.5f)",
            "kir_math_log(0.5f)",
            "kir_math_log2(0.5f)",
            "kir_math_rsqrt(0.5f)",
            "kir_math_tanh(0.5f)",
            "kir_math_erf(0.5f)",
            "precise::sqrt(0.5f)",
            "kir_math_pow(0.5f, 3.0f)",
        ] {
            assert!(
                msl.contains(want),
                "missing {want} at {tier:?} det in:\n{msl}"
            );
        }
        assert!(!msl.contains("fast::"), "{msl}");
    }

    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        let printed = print(&math_program(tier, Determinism::Bounded)).expect("prints");
        let msl = text(&printed);
        assert!(
            msl.contains("fast::exp(0.5f)")
                && msl.contains("fast::exp2(0.5f)")
                && msl.contains("fast::log(0.5f)")
                && msl.contains("fast::log2(0.5f)")
                && msl.contains("fast::rsqrt(0.5f)")
                && msl.contains("fast::tanh(0.5f)")
                && msl.contains("fast::sqrt(0.5f)")
                && msl.contains("fast::pow(0.5f, 3.0f)")
                && msl.contains("kir_math_erf(0.5f)"),
            "{msl}"
        );
        assert!(!msl.contains("precise::"), "{msl}");
        assert!(!msl.contains("kir_math_exp("), "{msl}");
    }
}

/// The elementary math pointwise route: a guarded lane kernel (`exp2`/`log2`
/// over a buffer) prints `precise::*` at Default Bounded, `kir_math_*` under
/// `--deterministic`, and `fast::*` under `relaxed`/`unsafe` Bounded.
#[test]
fn elementary_pointwise_exp2_and_log2_follow_the_tier_routes() {
    for func in [MathFn::Exp2, MathFn::Log2] {
        let name = func.name();
        for (tier, det) in [
            (KernelTier::Default, Determinism::Bounded),
            (KernelTier::Default, Determinism::Deterministic),
            (KernelTier::Relaxed, Determinism::Bounded),
            (KernelTier::Unsafe, Determinism::Bounded),
        ] {
            let mut k = KernelBuilder::new("k");
            let x = k.buffer("x", ScalarType::F32, Access::Read);
            let y = k.buffer("y", ScalarType::F32, Access::Write);
            let i = k.bind(add(mul(group_x(), group_size_x()), thread_x()));
            k.if_then(lt(i.clone(), lit_u32(1024)), |k| {
                k.store(y.at(i.clone()), math1(func, x.load(i)));
            });
            let mut p = ProgramBuilder::new("t", &metal(), tier);
            p.determinism(det);
            p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
            let printed = print(&p.build()).expect("prints");
            let msl = text(&printed);
            match (tier, det) {
                (KernelTier::Default, Determinism::Bounded) => {
                    assert!(
                        msl.contains(&format!("precise::{name}("))
                            && !msl.contains("fast::")
                            && !msl.contains("kir_math_"),
                        "{name} at Default Bounded must print precise::*:\n{msl}"
                    );
                }
                (_, Determinism::Deterministic) => {
                    assert!(
                        msl.contains(&format!("kir_math_{name}(")) && !msl.contains("fast::"),
                        "{name} under Deterministic must print the expansion:\n{msl}"
                    );
                }
                (KernelTier::Relaxed | KernelTier::Unsafe, Determinism::Bounded) => {
                    assert!(
                        msl.contains(&format!("fast::{name}("))
                            && !msl.contains("kir_math_")
                            && !msl.contains("precise::"),
                        "{name} at {tier:?} Bounded must print the fast form:\n{msl}"
                    );
                }
            }
        }
    }
}

/// f32 division follows the tier: an IEEE `/` at the default tier, a single
/// `fast::divide` under `relaxed` and `unsafe` (the charter's division
/// bullet).
#[test]
fn f32_division_follows_the_tier() {
    for (tier, plain) in [
        (KernelTier::Default, true),
        (KernelTier::Relaxed, false),
        (KernelTier::Unsafe, false),
    ] {
        let mut k = KernelBuilder::new("k");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.store(out.at(lit_u32(0)), expr::div(lit_f32(1.0), lit_f32(-2.0)));
        let printed = print(&program_at(tier, k.finish())).expect("prints");
        let msl = text(&printed);
        if plain {
            assert!(msl.contains(" / "), "{msl}");
            assert!(!msl.contains("fast::"), "{msl}");
        } else {
            assert!(msl.contains("fast::divide("), "{msl}");
            assert!(!msl.contains(" / "), "{msl}");
        }
    }
}

/// Integer division has no fast form: under `relaxed` only the f32 quotient
/// prints `fast::divide`, and the signed integer division keeps its defined
/// helper.
#[test]
fn integer_division_has_no_fast_form_under_relaxed() {
    let mut k = KernelBuilder::new("k");
    let floats = k.buffer("floats", ScalarType::F32, Access::Write);
    let words = k.buffer("words", ScalarType::I64, Access::Write);
    let n = k.extent("words", 0);
    let quotient = expr::div(lit_f32(1.0), lit_f32(-2.0));
    let word = expr::div(lit_i32(-7), convert(n, ScalarType::I32));
    k.store(floats.at(lit_u32(0)), quotient);
    k.store(words.at(lit_u32(0)), word);
    let printed = print(&program_at(KernelTier::Relaxed, k.finish())).expect("prints");
    let msl = text(&printed);
    assert_eq!(msl.matches("fast::divide(").count(), 1, "{msl}");
    assert!(msl.contains("kir_floor_div32("), "{msl}");
}

// ---- refusals -----------------------------------------------------------------

/// Integer division and remainder print for every width and signedness; a
/// divisor not proven nonzero goes through a defined helper (the lane
/// lowering writes the zero-divisor fault ahead of it).
#[test]
fn integer_division_and_remainder_print_for_each_integer_type() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I64, Access::ReadWrite);
    let n = k.extent("out", 0);
    let signed = k.bind(expr::div(lit_i32(-7), convert(n.clone(), ScalarType::I32)));
    let signed_rem = k.bind(expr::rem(lit_i32(-7), convert(n.clone(), ScalarType::I32)));
    let wide_signed = k.bind(expr::div(
        convert(lit_i32(-7), ScalarType::I64),
        convert(lit_i32(3), ScalarType::I64),
    ));
    let wide_rem = k.bind(expr::rem(
        convert(lit_i32(-7), ScalarType::I64),
        convert(lit_i32(3), ScalarType::I64),
    ));
    let small = k.bind(expr::div(lit_u32(7), n.clone()));
    let wide = k.bind(expr::rem(lit_u64(7), convert(n, ScalarType::U64)));
    k.store(out.at(lit_u32(0)), convert(signed, ScalarType::I64));
    k.store(out.at(lit_u32(1)), convert(signed_rem, ScalarType::I64));
    k.store(out.at(lit_u32(2)), convert(small, ScalarType::I64));
    k.store(out.at(lit_u32(3)), convert(wide, ScalarType::I64));
    k.store(out.at(lit_u32(4)), wide_signed);
    k.store(out.at(lit_u32(5)), wide_rem);
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    for needle in [
        // The quotient of two 32-bit integers is exact: a 64-bit word, never
        // narrowed back to the operands' type. A remainder is within the divisor.
        "const long v0 = kir_floor_div32(",
        "const int v1 = kir_floor_rem32(",
        "kir_floor_div(((long)(-7)), ((long)3))",
        "kir_floor_rem(",
        "static inline long kir_floor_div32(",
        "static inline int kir_floor_rem32(",
        // An extent is proven nonzero, so the unsigned operations are native.
        "(7u / ((constant uint*)k_stage)[0])",
        "(7ul % ((ulong)((constant uint*)k_stage)[0]))",
        "static inline long kir_floor_div(",
    ] {
        assert!(msl.contains(needle), "{needle}\n{msl}");
    }
    assert!(msl.contains("long q = a / b; long r = a - q * b;"), "{msl}");
    assert!(msl.contains("long r = a % b;"), "{msl}");
    assert!(
        !msl.contains("kir_udiv") && !msl.contains("kir_urem"),
        "an extent divisor needs no zero-divisor helper:\n{msl}"
    );
}

/// `atan2` prints in the tier's namespace: `precise::` at Default Bounded,
/// the radix-kir-math expansion under `--deterministic`, and `fast::` under
/// `relaxed`/`unsafe` Bounded.
#[test]
fn atan2_prints_in_the_tier_namespace() {
    for (tier, det, namespace) in [
        (KernelTier::Default, Determinism::Bounded, "precise::atan2("),
        (
            KernelTier::Default,
            Determinism::Deterministic,
            "kir_math_atan2(",
        ),
        (KernelTier::Relaxed, Determinism::Bounded, "fast::atan2("),
    ] {
        let mut k = KernelBuilder::new("k");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.store(
            out.at(lit_u32(0)),
            expr::math2(MathFn::Atan2, lit_f32(1.0), lit_f32(-2.0)),
        );
        let mut p = ProgramBuilder::new("t", &metal(), tier);
        p.determinism(det);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        let printed = print(&p.build()).expect("prints");
        assert!(text(&printed).contains(namespace), "{}", text(&printed));
    }
}

/// `hypot` emits `kir_math_hypot(y, x)` at every tier and determinism mode,
/// guarding `KIR_HELPER_MATH_HYPOT` with IEEE `Inf`/`NaN` precedence, overflow-
/// safe `lo / hi` ratio, and subnormal pre-scaling.
#[test]
fn math_hypot_prints_helper_across_tiers_and_determinism() {
    for (tier, det) in [
        (KernelTier::Default, Determinism::Bounded),
        (KernelTier::Default, Determinism::Deterministic),
        (KernelTier::Relaxed, Determinism::Bounded),
        (KernelTier::Unsafe, Determinism::Bounded),
    ] {
        let mut k = KernelBuilder::new("k");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.store(
            out.at(lit_u32(0)),
            expr::math2(MathFn::Hypot, lit_f32(3.0), lit_f32(4.0)),
        );
        k.store(
            out.at(lit_u32(1)),
            expr::math2(MathFn::Hypot, lit_f32(1.0e30), lit_f32(1.0e-30)),
        );
        let mut p = ProgramBuilder::new("t", &metal(), tier);
        p.determinism(det);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        let printed = print(&p.build()).expect("hypot prints across tiers");
        let msl = text(&printed);
        assert!(msl.contains("kir_math_hypot(3.0f, 4.0f)"), "{msl}");
        assert_eq!(
            msl.matches("#ifndef KIR_HELPER_MATH_HYPOT").count(),
            1,
            "{msl}"
        );
        assert!(
            msl.contains("static inline float kir_math_hypot(float y, float x)"),
            "{msl}"
        );
        assert!(msl.contains("#pragma clang fp contract(off)"), "{msl}");
        // IEEE-754: infinity must take precedence over NaN so hypot(±inf, NaN) == +inf.
        let inf_idx = msl
            .find("uy == 0x7f800000u || ux == 0x7f800000u")
            .expect("inf check");
        let nan_idx = msl
            .find("uy > 0x7f800000u || ux > 0x7f800000u")
            .expect("nan check");
        assert!(inf_idx < nan_idx, "inf must be checked before nan:\n{msl}");
        // Subnormal pre-scaling + overflow-safe ratio with precise sqrt(fma(r, r, 1)).
        assert!(msl.contains("if (uh < 0x08000000u)"), "{msl}");
        assert!(
            msl.contains("precise::sqrt(metal::fma(r, r, 1.0f))"),
            "{msl}"
        );
    }
}

fn refused_feature(program: &Program) -> String {
    match print(program) {
        Err(PrintError::NotImplemented {
            feature, printer, ..
        }) => {
            assert_eq!(printer, "metal");
            feature
        }
        other => panic!("expected NotImplemented, got {other:?}"),
    }
}

/// A one-buffer kernel with `body` appended.
fn with_out_at(
    tier: KernelTier,
    body: impl FnOnce(&mut KernelBuilder, &radix_kir::build::BufferRef),
) -> Program {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::ReadWrite);
    body(&mut k, &out);
    program_at(tier, k.finish())
}

fn with_out(body: impl FnOnce(&mut KernelBuilder, &radix_kir::build::BufferRef)) -> Program {
    with_out_at(KernelTier::Default, body)
}

#[test]
fn every_construct_outside_the_subset_is_refused_by_name() {
    let cases: Vec<(&str, Program)> = vec![
        (
            "an atomic add on anything but a 32-bit integer",
            with_out_at(KernelTier::Relaxed, |k, out| {
                k.atomic(
                    AtomicOp::Add,
                    out.at(lit_u32(0)),
                    lit_f32(1.0),
                    Scope::Device,
                    MemoryOrder::Relaxed,
                )
            }),
        ),
        (
            "a serial fold",
            with_out(|k, _| {
                k.fold(
                    FoldOp::Sum,
                    ScalarType::F32,
                    FoldScope::Serial,
                    FoldOrder::defined(4),
                    Size::lit(8),
                    |_| lit_f32(1.0),
                );
            }),
        ),
        (
            "extract (vector values)",
            with_out(|k, out| {
                k.bind(expr::extract(
                    expr::load_wide(
                        out.at(lit_u32(0)),
                        AccessWidth::W4,
                        radix_kir::AlignFact::Bytes(16),
                    ),
                    0,
                ));
            }),
        ),
        (
            "bitnot (raw-bits types)",
            with_out(|k, _| {
                k.bind(expr::bit_not(lit_u32(1)));
            }),
        ),
        (
            "convert with the wrapping policy",
            with_out(|k, _| {
                k.bind(convert_with(
                    lit_f32(1.0),
                    ScalarType::I32,
                    StorePolicy::Wrapping,
                    Rounding::NearestEven,
                ));
            }),
        ),
        (
            "convert with toward-zero rounding",
            with_out(|k, _| {
                k.bind(convert_with(
                    lit_i32(1),
                    ScalarType::F32,
                    StorePolicy::Plain,
                    Rounding::TowardZero,
                ));
            }),
        ),
        (
            "an exact left shift (its lost bits need a fault)",
            with_out(|k, _| {
                let value = k.scalar("value", ScalarType::U32);
                let shift = k.scalar("shift", ScalarType::U32);
                k.bind(expr::shl(value, shift));
            }),
        ),
        ("a shared array whose length is not a literal", {
            let mut k = KernelBuilder::new("k");
            let n = Size::extent("out", 0);
            k.buffer("out", ScalarType::F32, Access::Write);
            k.extent("out", 0);
            k.shared_array(radix_kir::program::SharedArray {
                name: "tile".into(),
                elem: ScalarType::F32.into(),
                len: n,
                stride: None,
                max_len: Some(64),
            });
            program_of(k.finish())
        }),
        (
            "a fold of 8 partials on 64 lanes (needs a power of two from the SIMD width 32 to the partial count)",
            {
                let mut k = KernelBuilder::new("k");
                let out = k.buffer("out", ScalarType::F32, Access::Write);
                let total = k.fold(
                    FoldOp::Sum,
                    ScalarType::F32,
                    FoldScope::Workgroup,
                    FoldOrder::defined(8),
                    Size::lit(8),
                    |_| lit_f32(1.0),
                );
                k.store(out.at(lit_u32(0)), total);
                let mut p = ProgramBuilder::new("t", &metal(), KernelTier::Default);
                p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
                p.build()
            },
        ),
        ("a range value outside extract", {
            let mut k = KernelBuilder::new("k");
            let window = k.range("lanes");
            k.bind(window);
            program_of(k.finish())
        }),
        ("a packed buffer that is not read-only", {
            let mut k = KernelBuilder::new("k");
            k.param(radix_kir::Param::Buffer {
                name: "q".into(),
                elem: radix_kir::types::ElemType::Packed(radix_kir::types::Packed {
                    bits: 4,
                    block: 32,
                }),
                access: Access::ReadWrite,
                align: radix_kir::AlignFact::Element,
            });
            program_of(k.finish())
        }),
    ];
    for (name, program) in cases {
        assert_eq!(refused_feature(&program), name);
    }
}

#[test]
fn uncounted_loops_and_saturating_float_stores_print() {
    let looped = print(&with_out(|k, _| k.loop_(KernelBuilder::break_))).expect("prints");
    let msl = text(&looped);
    assert!(
        msl.contains("while (true)") && msl.contains("break;"),
        "{msl}"
    );
    print(&with_out(|k, out| {
        k.store_with(
            out.at(lit_u32(0)),
            lit_f32(1.0),
            AccessWidth::W1,
            StorePolicy::Saturating,
        )
    }))
    .expect("a saturating store into a float cell prints");
}

#[test]
fn a_division_whose_divisor_is_not_proven_nonzero_prints_through_the_checked_helper() {
    // An unproven unsigned divisor prints through the helper that gives 0 for a
    // zero divisor; the lane lowering writes the fault before it.
    let program = with_out(|k, _| {
        let d = k.scalar("d", ScalarType::U32);
        k.bind(expr::div(lit_u32(1), d));
    });
    let text = print(&program)
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    assert!(text.contains("kir_udiv"), "{text}");

    // An extent is proven nonzero, so its division stays native.
    let program = with_out(|k, _| {
        let n = k.extent("out", 0);
        k.bind(expr::div(lit_u32(1), n));
    });
    let text = print(&program)
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    assert!(!text.contains("kir_udiv"), "{text}");
    assert!(
        text.contains("(1u / ((constant uint*)k_stage)[0])"),
        "{text}"
    );
}

#[test]
fn matrix_fragments_print_as_simdgroup_operations() {
    use radix_kir::fragment::{FragShape, FragmentSpec};
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let program = with_out(|k, out| {
        let acc = k.frag_fill(spec, lit_f32(0.0));
        let a = k.frag_fill(spec, lit_f32(1.0));
        let b = k.frag_fill(spec, lit_f32(2.0));
        k.tile_mma(spec, a, b, acc);
        k.frag_store(acc, out.at(lit_u32(0)), lit_u32(8));
    });
    let text = print(&program)
        .expect("prints")
        .artifact
        .text()
        .unwrap()
        .to_owned();
    for expected in [
        "make_filled_simdgroup_matrix<float, 8>",
        "simdgroup_multiply_accumulate(",
        "simdgroup_store(",
    ] {
        assert!(text.contains(expected), "{expected}: {text}");
    }
}

#[test]
fn a_fused_epilogue_store_prints_through_the_kernel_printer() {
    use radix_kir::fragment::{FragShape, FragmentSpec};
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let program = with_out(|k, out| {
        let acc = k.frag_fill(spec, lit_f32(0.0));
        let gate = k.frag_fill(spec, lit_f32(1.0));
        k.frag_store_epilogue(
            acc,
            out.at(lit_u32(0)),
            lit_u32(8),
            radix_kir::FragEpilogue::PairedSwiGLU {
                gate,
                bias_a: None,
                bias_b: None,
            },
        );
        let acc2 = k.frag_fill(spec, lit_f32(0.5));
        k.frag_store_epilogue(
            acc2,
            out.at(lit_u32(0)),
            lit_u32(8),
            radix_kir::FragEpilogue::ScaledResidual {
                residual: out.at(lit_u32(0)),
                scale: lit_f32(0.5),
            },
        );
    });
    let text = print(&program)
        .expect("prints")
        .artifact
        .text()
        .unwrap()
        .to_owned();
    // Paired SwiGLU is applied to the accumulator slice before its store.
    assert!(text.contains("* g;"), "{text}");
    assert!(text.contains("simdgroup_store(kir_frag0"), "{text}");
    // Scaled residual load-modify-stores a fragment (no per-thread pointer race).
    assert!(text.contains("simdgroup_load(kir_frag2_r"), "{text}");
    assert!(
        text.contains("kir_frag2_r[i] += (0.5f) * kir_frag2[i];"),
        "{text}"
    );
    assert!(text.contains("simdgroup_store(kir_frag2_r"), "{text}");
    assert!(!text.contains("device float *r"), "{text}");
}

#[test]
fn a_fragment_of_another_shape_or_memory_is_refused_by_name() {
    use radix_kir::fragment::{FragShape, FragmentSpec};
    let wide = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 16, n: 16, k: 4 },
    };
    // Metal's table has no 16x16x4 entry: the validator refuses it.
    let program = with_out(|k, out| {
        let acc = k.frag_fill(wide, lit_f32(0.0));
        k.frag_store(acc, out.at(lit_u32(0)), lit_u32(16));
    });
    assert!(print(&program).is_err());
}

#[test]
fn a_type_outside_the_subset_is_refused_by_name() {
    // A narrow integer buffer is inside the subset.
    let mut k = KernelBuilder::new("k");
    k.buffer("bytes", ScalarType::U8, Access::Read);
    print(&program_of(k.finish())).expect("a u8 buffer prints");
    // A vector-typed scalar parameter is not.
    let mut k = KernelBuilder::new("k");
    k.param(radix_kir::Param::Scalar {
        name: "v".into(),
        ty: radix_kir::types::Type::Vector {
            elem: ScalarType::F32,
            width: radix_kir::types::VectorWidth::W4,
        },
    });
    assert_eq!(
        refused_feature(&program_of(k.finish())),
        "type vector<f32, 4>"
    );
    // Cross-domain arithmetic is invalid KIR, not a missing Metal lowering.
    // Validation must name the operation and both types before printing.
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), sub(lit_f32(1.0), lit_u32(1)));
    let error = print(&program_of(k.finish())).expect_err("mixed domains are invalid");
    assert_eq!(
        error,
        PrintError::Invalid(vec![ValidationError::TypeChecking {
            kernel: "k".into(),
            context: "sub".into(),
            reason: "incompatible operand domains: f32 and u32".into(),
        }]),
    );
    assert_eq!(
        error.to_string(),
        "invalid program: kernel `k`: type-checking sub: incompatible operand domains: f32 and u32",
    );
}

#[test]
fn malformed_unsupported_constructs_are_refused_by_validation_before_printing() {
    // Keep the original malformed fixtures as exact early-refusal regressions.
    // Their valid counterparts above must still name the missing Metal lowering.
    let cases = [
        (
            with_out(|k, out| {
                k.atomic(
                    AtomicOp::Add,
                    out.at(lit_u32(0)),
                    lit_f32(1.0),
                    Scope::Device,
                    MemoryOrder::Relaxed,
                );
            }),
            ValidationError::FloatAtomicTier {
                kernel: "k".into(),
                place: "out".into(),
            },
            "invalid program: kernel `k`: atomic float accumulation into `out` needs relaxed tier",
        ),
        (
            with_out(|k, out| {
                k.store_with(
                    out.at(lit_u32(0)),
                    lit_f32(1.0),
                    AccessWidth::W4,
                    StorePolicy::Plain,
                );
            }),
            ValidationError::TypeChecking {
                kernel: "k".into(),
                context: "store".into(),
                reason: "cannot store f32 into vector<f32, 4>; crossing families needs Convert"
                    .into(),
            },
            "invalid program: kernel `k`: type-checking store: cannot store f32 into vector<f32, 4>; crossing families needs Convert",
        ),
        (
            with_out(|k, _| {
                k.bind(expr::dot(lit_f32(1.0), lit_f32(1.0), AccessWidth::W2));
            }),
            ValidationError::TypeChecking {
                kernel: "k".into(),
                context: "dot".into(),
                reason: "expected matching numeric vectors of the stated width".into(),
            },
            "invalid program: kernel `k`: type-checking dot: expected matching numeric vectors of the stated width",
        ),
        (
            with_out(|k, _| {
                k.bind(expr::mul_hi(lit_u32(1), lit_u32(2)));
            }),
            ValidationError::TypeChecking {
                kernel: "k".into(),
                context: "mulhi".into(),
                reason: "expected matching 64-bit integers".into(),
            },
            "invalid program: kernel `k`: type-checking mulhi: expected matching 64-bit integers",
        ),
    ];
    for (program, expected, diagnostic) in cases {
        let error = print(&program).expect_err("invalid KIR must not reach the printer");
        assert_eq!(error, PrintError::Invalid(vec![expected]));
        assert_eq!(error.to_string(), diagnostic);
    }
}

#[test]
fn valid_mixed_width_integer_domains_widen_except_a_u64_with_arithmetic() {
    // Exact KIR integer arithmetic and comparison can mix widths and
    // signedness. Operands of differing 32-bit types widen to `long`, and a
    // `u64` compares exactly against any integer.
    for value in [
        sub(lit_i32(1), lit_u32(1)),
        lt(lit_i32(1), lit_u32(1)),
        lt(lit_u64(1), lit_i32(1)),
    ] {
        let program = with_out(|k, _| {
            k.bind(value);
        });
        print(&program).expect("a valid mixed-width integer expression prints");
    }
    // Arithmetic between a u64 and another type has no i64 to widen to.
    let program = with_out(|k, _| {
        k.bind(sub(lit_u64(1), lit_i32(1)));
    });
    let feature = refused_feature(&program);
    assert!(
        feature.starts_with("sub between a u64 and i32"),
        "{feature}"
    );
}

#[test]
fn a_program_the_target_lacks_a_type_for_is_refused_with_the_capability_report() {
    // Metal has no f64: valid KIR, refused as a capability gap, before any printing.
    let mut k = KernelBuilder::new("k");
    k.buffer("wide", ScalarType::F64, Access::Read);
    match print(&program_of(k.finish())) {
        Err(PrintError::Refused { missing }) => {
            assert!(missing.render().contains("float64"), "{}", missing.render())
        }
        other => panic!("expected Refused, got {other:?}"),
    }
}

#[test]
fn an_invalid_program_is_refused_before_printing_and_another_targets_program_is_not_printed() {
    let mut k = KernelBuilder::new("k");
    k.buffer("out", ScalarType::F32, Access::Write);
    k.break_();
    assert!(matches!(
        print(&program_of(k.finish())),
        Err(PrintError::Invalid(_))
    ));
    let nv = Target::nvptx_sm80();
    let mut p = ProgramBuilder::new("t", &nv, KernelTier::Default);
    p.stage(
        KernelBuilder::new("k").finish(),
        Launch::linear(Size::lit(1), Size::lit(1)),
    );
    let error = MetalPrinter.print(&p.build(), &nv).unwrap_err();
    assert!(
        matches!(&error, PrintError::NotImplemented { feature, .. } if feature.contains("nvptx-sm80")),
        "{error:?}"
    );
}

#[test]
fn packed_load_helpers_use_byte_aligned_packed_vectors_and_keep_w1_scalar() {
    for (width, vector) in [
        (AccessWidth::W2, "packed_uchar2"),
        (AccessWidth::W4, "packed_uchar4"),
    ] {
        let mut k = KernelBuilder::new("k");
        k.param(radix_kir::Param::Buffer {
            name: "p".into(),
            elem: radix_kir::types::ElemType::Packed(radix_kir::types::Packed {
                bits: 8,
                block: 32,
            }),
            access: Access::Read,
            align: radix_kir::AlignFact::Element,
        });
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let value = k.bind(expr::packed_load(expr::buffer_at("p", lit_u32(3)), width));
        k.store(out.at(lit_u32(0)), value);
        let printed = print(&program_of(k.finish())).expect("packed load prints");
        let text = text(&printed);
        assert!(text.contains(vector), "{text}");
        assert!(!text.contains("p[i + 1ul]"), "{text}");
    }

    let mut k = KernelBuilder::new("k");
    k.param(radix_kir::Param::Buffer {
        name: "p".into(),
        elem: radix_kir::types::ElemType::Packed(radix_kir::types::Packed { bits: 8, block: 32 }),
        access: Access::Read,
        align: radix_kir::AlignFact::Element,
    });
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let value = k.bind(expr::packed_load(
        expr::buffer_at("p", lit_u32(3)),
        AccessWidth::W1,
    ));
    k.store(out.at(lit_u32(0)), value);
    let printed = print(&program_of(k.finish())).expect("W1 packed load prints");
    assert!(
        text(&printed).contains("uint(b_p[3u])"),
        "{}",
        text(&printed)
    );
}

#[test]
fn a_dot_prints_the_native_dot_of_two_packed_loads() {
    let program = with_out(|k, out| {
        let a = expr::load_wide(
            out.at(lit_u32(0)),
            AccessWidth::W4,
            radix_kir::AlignFact::Element,
        );
        let b = expr::load_wide(
            out.at(lit_u32(4)),
            AccessWidth::W4,
            radix_kir::AlignFact::Element,
        );
        let d = k.bind(expr::dot(a, b, AccessWidth::W4));
        k.store(out.at(lit_u32(0)), d);
    });
    let printed = print(&program).expect("prints");
    assert!(
        text(&printed).contains(
            "dot(float4(*(device const packed_float4*)(&b_out[0u])), float4(*(device const packed_float4*)(&b_out[4u])))"
        ),
        "{}",
        text(&printed)
    );
}

#[test]
fn a_bound_wide_load_is_one_packed_vector_whose_lanes_are_read_by_field() {
    for (scalar, vector, packed) in [
        (ScalarType::F32, "float4", "packed_float4"),
        (ScalarType::I32, "int4", "packed_int4"),
        // Four contiguous weight words: one sixteen-byte group load.
        (ScalarType::U32, "uint4", "packed_uint4"),
        (ScalarType::I8, "char4", "packed_char4"),
        (ScalarType::I16, "short4", "packed_short4"),
        (ScalarType::U16, "ushort4", "packed_ushort4"),
        (ScalarType::I64, "long4", "packed_long4"),
        (ScalarType::U64, "ulong4", "packed_ulong4"),
    ] {
        let mut k = KernelBuilder::new("k");
        let input = k.buffer("in", scalar, Access::Read);
        let out = k.buffer("out", scalar, Access::Write);
        let wide = k.bind(expr::load_wide(
            input.at(lit_u32(0)),
            AccessWidth::W4,
            radix_kir::AlignFact::Element,
        ));
        k.store(
            out.at(lit_u32(0)),
            convert(
                add(expr::extract(wide.clone(), 0), expr::extract(wide, 3)),
                scalar,
            ),
        );
        let printed = print(&program_of(k.finish()))
            .unwrap_or_else(|error| panic!("{scalar} wide arithmetic: {error}"));
        let text = text(&printed);
        let load = format!("{vector}(*(device const {packed}*)(&b_in[0u]))");
        assert_eq!(text.matches(&load).count(), 1, "{text}");
        assert!(
            text.contains(".x") && text.contains(" + ") && text.contains(".w"),
            "{text}"
        );
    }
}

#[test]
fn a_wide_bf16_load_is_converted_to_a_float_vector() {
    let mut k = KernelBuilder::new("bf16_wide");
    let input = k.buffer("input", ScalarType::Bf16, Access::Read);
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let wide = expr::load_wide(
        input.at(lit_u32(0)),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    );
    k.store_with(
        output.at(lit_u32(0)),
        wide,
        AccessWidth::W4,
        StorePolicy::Plain,
    );
    let printed = print(&program_of(k.finish())).expect("wide bf16 load prints");
    let text = text(&printed);
    assert!(
        text.contains("kir_bf16x4_to_f32(ushort4(*(device const packed_ushort4*)(&b_input[0u])))"),
        "{text}"
    );
    assert!(!text.contains("bfloat4("), "{text}");

    let mut k = KernelBuilder::new("bf16_wide_store");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let output = k.buffer("output", ScalarType::Bf16, Access::Write);
    let wide = expr::load_wide(
        input.at(lit_u32(0)),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    );
    k.store_with(
        output.at(lit_u32(0)),
        wide,
        AccessWidth::W4,
        StorePolicy::Plain,
    );
    let error = print(&program_of(k.finish())).expect_err("wide bf16 stores are out of scope");
    assert!(
        matches!(
            error,
            PrintError::NotImplemented { ref feature, .. } if feature == "a wide store of bf16 elements"
        ),
        "{error:?}"
    );
}

#[test]
fn a_wide_load_from_a_shared_array_reads_threadgroup_memory_not_device_memory() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let tile = k.shared("tile", ScalarType::F32, Size::lit(8));
    let wide = k.bind(expr::load_wide(
        tile.at(lit_u32(0)),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    ));
    k.store(out.at(lit_u32(0)), expr::extract(wide, 1));
    let printed = print(&program_of(k.finish())).expect("prints");
    let text = text(&printed);
    assert!(text.contains("threadgroup const packed_float4*"), "{text}");
    assert!(!text.contains("device const packed_float4*"), "{text}");
}

/// A wide store prints one packed write at element alignment, in the place's
/// address space, for both element types; a wide store under a narrowing
/// policy is refused by name.
#[test]
fn a_wide_store_is_one_packed_write_and_a_narrowing_policy_is_refused() {
    for (scalar, packed) in [
        (ScalarType::F32, "packed_float4"),
        (ScalarType::I32, "packed_int4"),
    ] {
        let mut k = KernelBuilder::new("k");
        let input = k.buffer("in", scalar, Access::Read);
        let out = k.buffer("out", scalar, Access::Write);
        let tile = k.shared("tile", scalar, Size::lit(8));
        let wide = k.bind(expr::load_wide(
            input.at(lit_u32(0)),
            AccessWidth::W4,
            radix_kir::AlignFact::Element,
        ));
        k.store_with(
            out.at(lit_u32(0)),
            wide.clone(),
            AccessWidth::W4,
            StorePolicy::Plain,
        );
        k.store_with(
            tile.at(lit_u32(4)),
            wide,
            AccessWidth::W4,
            StorePolicy::Plain,
        );
        let printed = print(&program_of(k.finish())).expect("prints");
        let text = text(&printed);
        let device = format!("*(device {packed}*)(&b_out[0u]) = ");
        let shared = format!("*(threadgroup {packed}*)(&sh_tile[4u]) = ");
        assert!(text.contains(&device), "{text}");
        assert!(text.contains(&shared), "{text}");
    }
    // An integer buffer: a float wrapping store is refused by validation.
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I32, Access::ReadWrite);
    let wide = k.bind(expr::load_wide(
        out.at(lit_u32(0)),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    ));
    k.store_with(
        out.at(lit_u32(4)),
        wide,
        AccessWidth::W4,
        StorePolicy::Wrapping,
    );
    let wrapping = program_of(k.finish());
    assert_eq!(
        refused_feature(&wrapping),
        "a wide store under the wrapping policy"
    );
}

#[test]
fn a_wrapping_left_shift_of_a_signed_word_shifts_its_unsigned_bits() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    // A signed left shift that overflows is undefined in MSL: the shift runs on
    // the unsigned word and the result reads back signed.
    let shifted = Expr::arith(
        ArithOp::WrapShl,
        lit_int(ScalarType::I64, 1),
        convert(thread_x(), ScalarType::I64),
    );
    k.store(out.at(lit_u32(0)), shifted);
    let printed = print(&program_of(k.finish())).expect("prints");
    let text = text(&printed);
    assert!(text.contains("(long)((ulong)1l <<"), "{text}");
}

#[test]
fn a_saturating_float_to_integer_conversion_clamps_and_sends_nan_to_zero() {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let x = input.load(lit_u32(0));
    for (at, to) in [
        (0, ScalarType::I32),
        (1, ScalarType::I64),
        (2, ScalarType::U32),
    ] {
        k.store(
            out.at(lit_u32(at)),
            convert(
                convert_with(x.clone(), to, StorePolicy::Saturating, Rounding::TowardZero),
                ScalarType::I64,
            ),
        );
    }
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    for needle in [
        "static inline T kir_sat_f2i(",
        "isnan(x) ? T(0)",
        "kir_sat_f2i32(",
        "int(select(0.0f, x, fits))",
        // The limits are the powers of two just past each end, exact as floats.
        "x < 2147483648.0f",
        "kir_sat_f2i<long>(",
        "kir_sat_f2i<uint>(",
    ] {
        assert!(msl.contains(needle), "{needle}\n{msl}");
    }
}

#[test]
fn a_ring_add_sub_and_mul_run_on_the_unsigned_word() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let z = convert(thread_x(), ScalarType::I64);
    for (at, op) in [
        (0, ArithOp::WrapAdd),
        (1, ArithOp::WrapSub),
        (2, ArithOp::WrapMul),
    ] {
        k.store(
            out.at(lit_u32(at)),
            Expr::arith(op, z.clone(), lit_int(ScalarType::I64, 3)),
        );
    }
    // A 32-bit operand pair widens to the 64-bit word first.
    k.store(
        out.at(lit_u32(3)),
        convert(
            Expr::arith(ArithOp::WrapMul, lit_i32(7), lit_i32(9)),
            ScalarType::I64,
        ),
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let text = text(&printed);
    for needle in [
        "(long)((ulong)",
        ") + (ulong)3l))",
        ") - (ulong)3l))",
        ") * (ulong)3l))",
        "((ulong)((long)7) * (ulong)((long)9))",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

#[test]
fn a_hardware_ordered_subgroup_sum_prints_simd_sum_over_one_register_per_lane() {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let sum = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Subgroup,
        FoldOrder::Target,
        Size::lit(100),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    let printed = print(&program_of(k.finish())).expect("prints");
    let text = text(&printed);
    assert!(text.contains("simd_sum(f0_v0)"), "{text}");
    assert!(text.contains("+ kir_sl"), "{text}");
}

/// An integer arg fold's tie goes to the lower domain index: every combine
/// (the element loop, the threadgroup tree, the SIMD read-back and the
/// register shuffles) takes the value side only when its index is lower than
/// the accumulator's, so the extremum's first index wins and a seen element
/// equal to the identity beats the unseen sentinel.
#[test]
fn an_integer_arg_fold_combines_ties_to_the_lower_domain_index() {
    for (op, cmp) in [(FoldOp::ArgMax, ">"), (FoldOp::ArgMin, "<")] {
        let mut k = KernelBuilder::new("k");
        let input = k.buffer("in", ScalarType::I64, Access::Read);
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let found = k.fold(
            op,
            ScalarType::U32,
            FoldScope::Workgroup,
            FoldOrder::defined(128),
            Size::lit(256),
            |i| input.load(i),
        );
        k.store(out.at(lit_u32(0)), found);
        let mut p = ProgramBuilder::new("t", &metal(), KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(128), Size::lit(1)));
        let printed = MetalPrinter.print(&p.build(), &metal()).expect("prints");
        let text = text(&printed);
        for line in [
            format!(
                "if (f0_e {cmp} f0_v0 || (f0_e == f0_v0 && v0 < f0_i0)) \
                 {{ f0_v0 = f0_e; f0_i0 = v0; }}"
            ),
            format!(
                "if (f0_hv {cmp} f0_lv || (f0_hv == f0_lv && f0_hi < f0_li)) \
                 {{ f0_lv = f0_hv; f0_li = f0_hi; }}"
            ),
            format!(
                "if (f0_uv {cmp} f0_sv || (f0_uv == f0_sv && f0_ui < f0_si)) \
                 {{ f0_sv = f0_uv; f0_si = f0_ui; }}"
            ),
            format!(
                "if (f0_sv_s16 {cmp} f0_sv || (f0_sv_s16 == f0_sv && f0_si_s16 < f0_si)) \
                 {{ f0_sv = f0_sv_s16; f0_si = f0_si_s16; }}"
            ),
        ] {
            assert!(text.contains(&line), "missing `{line}` in:\n{text}");
        }
    }
}

#[test]
fn a_bounded_extremum_fold_uses_native_fmax_or_fmin() {
    for op in [FoldOp::Max, FoldOp::Min] {
        for tier in [KernelTier::Default, KernelTier::Relaxed, KernelTier::Unsafe] {
            let mut k = KernelBuilder::new("k");
            let input = k.buffer("in", ScalarType::F32, Access::Read);
            let out = k.buffer("out", ScalarType::F32, Access::Write);
            let value = k.fold(
                op,
                ScalarType::F32,
                FoldScope::Workgroup,
                FoldOrder::defined(128),
                Size::lit(333),
                |i| input.load(i),
            );
            k.store(out.at(lit_u32(0)), value);
            let mut p = ProgramBuilder::new("t", &metal(), tier);
            p.stage(k.finish(), Launch::linear(Size::lit(128), Size::lit(1)));
            let printed = print(&p.build()).expect("prints");
            let text = text(&printed);
            let name = if op == FoldOp::Max { "fmax" } else { "fmin" };
            assert!(
                text.contains(&format!("{name}(")),
                "{op:?} {tier:?}:\n{text}"
            );
            assert!(
                text.contains("as_type<float>(0x7fc00000u)"),
                "{op:?} {tier:?}:\n{text}"
            );
            assert!(!text.contains("kir_outranks"), "{op:?} {tier:?}:\n{text}");
            assert!(!text.contains("kir_fold_i"), "{op:?} {tier:?}:\n{text}");
        }
    }
}

#[test]
fn a_deterministic_or_arg_extremum_fold_keeps_the_ordered_law() {
    for (op, result) in [
        (FoldOp::Max, ScalarType::F32),
        (FoldOp::Min, ScalarType::F32),
        (FoldOp::ArgMax, ScalarType::U32),
        (FoldOp::ArgMin, ScalarType::U32),
    ] {
        let mut k = KernelBuilder::new("k");
        let input = k.buffer("in", ScalarType::F32, Access::Read);
        let out = k.buffer("out", result, Access::Write);
        let value = k.fold(
            op,
            result,
            FoldScope::Workgroup,
            FoldOrder::defined(128),
            Size::lit(333),
            |i| input.load(i),
        );
        k.store(out.at(lit_u32(0)), value);
        let mut p = ProgramBuilder::new("t", &metal(), KernelTier::Default);
        p.determinism(Determinism::Deterministic);
        p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        let printed = print(&p.build()).expect("prints");
        let text = text(&printed);
        let helper = if matches!(op, FoldOp::Max | FoldOp::ArgMax) {
            "kir_outranks_max"
        } else {
            "kir_outranks_min"
        };
        assert!(text.contains(helper), "{op:?}:\n{text}");
        assert!(!text.contains("fmax("), "{op:?}:\n{text}");
        assert!(!text.contains("fmin("), "{op:?}:\n{text}");
        assert!(text.contains("kir_fold_i"), "{op:?}:\n{text}");
    }
}

#[test]
fn a_hardware_ordered_fold_other_than_a_subgroup_sum_is_refused_by_name() {
    for (op, scope) in [
        (FoldOp::Max, FoldScope::Subgroup),
        (FoldOp::Sum, FoldScope::Workgroup),
    ] {
        let mut k = KernelBuilder::new("k");
        let input = k.buffer("in", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let value = k.fold(
            op,
            ScalarType::F32,
            scope,
            FoldOrder::Target,
            Size::lit(32),
            |i| input.load(i),
        );
        k.store(out.at(lit_u32(0)), value);
        let error = print(&program_of(k.finish())).unwrap_err();
        assert!(
            matches!(error, PrintError::NotImplemented { .. }),
            "{op:?} {scope:?}: {error}"
        );
    }
}

#[test]
fn a_fault_in_a_launch_with_more_lanes_than_the_record_numbers_is_refused_by_name() {
    let mut k = KernelBuilder::new("faulting");
    k.buffer("out", ScalarType::F32, Access::Write);
    k.fault(1, None);
    let mut p = ProgramBuilder::new("t", &metal(), KernelTier::Default);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(1024), Size::lit(1 << 21)),
    );
    let error = print(&p.build()).unwrap_err();
    let PrintError::NotImplemented { feature, .. } = error else {
        panic!("expected NotImplemented, got {error}");
    };
    assert!(feature.contains("fault record"), "{feature}");
}

/// `out[0] = a[0] / b[0]` over `u32` cells: a division whose divisor is not
/// known nonzero calls a file-scope helper.
fn helper_program(name: &str) -> Program {
    let mut k = KernelBuilder::new(name);
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        expr::div(a.load(lit_u32(0)), b.load(lit_u32(0))),
    );
    program_of(k.finish())
}

/// `out[0] = a[0]`: no helper.
fn plain_program(name: &str) -> Program {
    let mut k = KernelBuilder::new(name);
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), a.load(lit_u32(0)));
    program_of(k.finish())
}

#[test]
fn a_kernels_isolated_library_holds_only_the_helpers_it_calls() {
    let mut module = crate::kir::MetalModule::default();
    let first = module.kernel_count();
    MetalPrinter
        .print_into(&mut module, &helper_program("divides"), &metal())
        .unwrap();
    let second = module.kernel_count();
    MetalPrinter
        .print_into(&mut module, &plain_program("copies"), &metal())
        .unwrap();
    let end = module.kernel_count();
    let divides = module.text_of(first..second);
    let copies = module.text_of(second..end);
    assert!(divides.contains("kir_udiv"), "{divides}");
    // A helper one class needs is not in another class's library, so one that
    // fails to compile cannot take the other with it.
    assert!(!copies.contains("kir_udiv"), "{copies}");
    assert!(!copies.contains("KIR_HELPER"), "{copies}");
    // The shared library still holds the helper once.
    let all = module.text();
    assert_eq!(
        all.matches("static inline ulong kir_udiv").count(),
        1,
        "{all}"
    );
    assert_eq!(module.text_of(first..end), all);
}

/// A shift keeps its left operand's type whatever the count's type is.
#[test]
fn a_shift_does_not_unify_its_operand_with_its_count() {
    use radix_kir::build::expr::{lit_int, shr};
    use radix_kir::ir::{ArithOp, Expr};
    let word = convert(thread_x(), ScalarType::U64);
    let signed_word = convert(thread_x(), ScalarType::I64);
    let narrow_count = lit_int(ScalarType::I32, 3);
    for (value, needles) in [
        // A u64 shifted by an i32 or an i64 count stays a u64.
        (
            shr(word.clone(), narrow_count.clone()),
            vec!["(ulong)", ">> 3)"],
        ),
        (
            shr(word, convert(thread_x(), ScalarType::I64)),
            vec!["((ulong)", ">> ("],
        ),
        // An i64 shifted by a u64 count stays an i64 and keeps its sign.
        (
            shr(signed_word, lit_u64(1 << 63)),
            vec![">> min(((ulong)", "63ul"],
        ),
        // A 32-bit word stays 32 bits.
        (shr(thread_x(), narrow_count.clone()), vec![">> 3)"]),
        // A wrapping left shift is the 64-bit ring: a 32-bit word widens first.
        (
            Expr::arith(ArithOp::WrapShl, thread_x(), narrow_count),
            vec!["(ulong)((long)", "<< 3)"],
        ),
    ] {
        let mut k = KernelBuilder::new("shifts");
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        k.store(out.at(thread_x()), convert(value, ScalarType::I64));
        let printed = print(&program_of(k.finish())).unwrap_or_else(|error| panic!("{error}"));
        let text = text(&printed);
        for needle in needles {
            assert!(text.contains(needle), "{needle}\n{text}");
        }
    }
}

/// A fragment defined again under a branch writes the variable of its first
/// definition, so a store or multiply after the branch reads the right tile.
#[test]
fn a_fragment_defined_again_under_a_branch_assigns_the_first_definition() {
    use radix_kir::fragment::{FragShape, FragmentSpec};
    use radix_kir::{FragId, Stmt};
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    fn retarget(block: &mut [Stmt], from: u32, to: FragId) {
        for stmt in block {
            match stmt {
                Stmt::FragFill { frag, .. } | Stmt::FragLoad { frag, .. } if frag.0 == from => {
                    *frag = to;
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    retarget(then_block, from, to);
                    retarget(else_block, from, to);
                }
                Stmt::For { body, .. } => retarget(body, from, to),
                _ => {}
            }
        }
    }
    // Each case defines the fragment again under a branch (a fill of the
    // accumulator, a load of the left operand) and, in the last, under a loop
    // that may not run.
    for (redefine_accumulator, in_loop) in [(true, false), (false, false), (true, true)] {
        let mut k = KernelBuilder::new("k");
        let input = k.buffer("in", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::ReadWrite);
        let acc = k.frag_fill(spec, lit_f32(0.0));
        let a = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
        let b = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
        k.tile_mma(spec, a, b, acc);
        let again = |k: &mut KernelBuilder| {
            if redefine_accumulator {
                k.frag_fill(spec, lit_f32(1.0));
            } else {
                k.frag_load(spec, input.at(lit_u32(1)), lit_u32(8), false);
            }
        };
        if in_loop {
            k.for_range(lit_u32(0), thread_x(), Size::lit(1), |k, _| again(k));
        } else {
            k.if_then(lt(thread_x(), lit_u32(1)), again);
        }
        k.frag_store(acc, out.at(lit_u32(0)), lit_u32(8));
        let mut kernel = k.finish();
        // The builder only makes fresh fragments: define one under the branch,
        // then point it at the earlier fragment.
        retarget(
            &mut kernel.body,
            3,
            if redefine_accumulator { acc } else { a },
        );
        let printed = print(&program_of(kernel)).expect("prints");
        let text = text(&printed);
        let id = if redefine_accumulator { acc } else { a };
        let name = format!("kir_frag{}", id.0);
        assert_eq!(
            text.matches(&format!("simdgroup_float8x8 {name}")).count(),
            1,
            "{name} is declared once: {text}"
        );
        let writes = if redefine_accumulator {
            format!("{name} = make_filled_simdgroup_matrix")
        } else {
            format!("simdgroup_load({name},")
        };
        assert_eq!(text.matches(&writes).count(), 2, "{text}");
    }
}

/// A record parameter is one packed argument whatever its field count: a
/// record wider than Metal's buffer table prints, binds once, and reads each
/// field at its byte offset.
#[test]
fn a_record_parameter_is_one_buffer_slot_read_by_field_offset() {
    use radix_kir::printer::BindingSource;
    use radix_kir::types::{Field, Record, Type};
    // Forty f32 fields: a per-field scheme would need forty argument slots.
    let fields = (0..40)
        .map(|index| Field {
            name: format!("f{index}"),
            offset: 4 * index,
            ty: Type::Scalar(ScalarType::F32),
        })
        .collect();
    let record = Record {
        name: "wide".to_owned(),
        size: 160,
        align: 4,
        fields,
    };
    assert!(record.is_consistent());
    let mut k = KernelBuilder::new("wide");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.scalar("p", Type::Record(record));
    k.store(
        out.at(lit_u32(0)),
        add(expr::field_of("p", "f3"), expr::field_of("p", "f39")),
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("constant uchar* s_p"), "{msl}");
    assert!(
        msl.contains("(*reinterpret_cast<constant float*>(s_p + 12))"),
        "{msl}"
    );
    assert!(
        msl.contains("(*reinterpret_cast<constant float*>(s_p + 156))"),
        "{msl}"
    );
    assert!(!msl.contains("s_p_f3"), "{msl}");
    let records = printed.stages[0]
        .bindings
        .iter()
        .filter(|binding| {
            matches!(
                &binding.source,
                BindingSource::Param(radix_kir::BoundParam::Scalar { .. })
            )
        })
        .count();
    assert_eq!(records, 1);
    assert_eq!(printed.stages[0].bindings.len(), 2);
}

#[test]
fn mul_hi_prints_for_signed_and_unsigned() {
    let mut k = KernelBuilder::new("mulhi");
    let out_s = k.buffer("out_s", ScalarType::I64, Access::Write);
    let out_u = k.buffer("out_u", ScalarType::U64, Access::Write);
    k.store(
        out_s.at(lit_u32(0)),
        expr::mul_hi(
            expr::lit_int(ScalarType::I64, -3),
            expr::lit_int(ScalarType::I64, 7),
        ),
    );
    k.store(
        out_u.at(lit_u32(0)),
        expr::mul_hi(lit_u64(u64::MAX), lit_u64(3)),
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("mulhi("), "{msl}");
}

#[test]
fn subgroup_ops_print_msl_simd_builtins() {
    let mut k = KernelBuilder::new("sg");
    let out_u = k.buffer("out_u", ScalarType::U32, Access::Write);
    let out_f = k.buffer("out_f", ScalarType::F32, Access::Write);
    let lane = k.bind(expr::subgroup_lane());
    let width = k.bind(expr::subgroup_width());
    let bcast = k.bind(expr::subgroup_broadcast(lit_f32(1.5), lit_u32(0)));
    let shuf = k.bind(expr::subgroup_shuffle(bcast, lane.clone()));
    k.store(out_u.at(lit_u32(0)), lane);
    k.store(out_u.at(lit_u32(1)), width);
    k.store(out_f.at(lit_u32(0)), shuf);
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("kir_sl"), "{msl}");
    assert!(msl.contains("32u"), "{msl}");
    assert!(msl.contains("simd_broadcast("), "{msl}");
    assert!(msl.contains("simd_shuffle("), "{msl}");
}

#[test]
fn trapping_float_and_bf16_stores_check_nonfinite_before_the_store() {
    let mut k = KernelBuilder::new("trap_f");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out_f = k.buffer("out_f", ScalarType::F32, Access::Write);
    let out_bf = k.buffer("out_bf", ScalarType::Bf16, Access::Write);
    let x = k.bind(input.load(lit_u32(0)));
    k.store_with(
        out_f.at(lit_u32(0)),
        x.clone(),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    k.store_with(
        out_bf.at(lit_u32(0)),
        x,
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    let finite_f32 = "if (((v1 != v1) || ((v1 > 3.4028235e38f)";
    let finite_bf16 = "if (((v2 != v2) || ((v2 > 3.3895314e38f)";
    assert!(msl.contains(finite_f32), "{msl}");
    assert!(msl.contains(finite_bf16), "{msl}");
    assert!(msl.contains("kir_fault"), "{msl}");
    let check_f = msl.find(finite_f32).expect("the f32 non-finite check");
    let store_f = msl.find("b_out_f[0u] = v1;").expect("the f32 store");
    let check_bf = msl.find(finite_bf16).expect("the bf16 non-finite check");
    let store_bf = msl
        .find("b_out_bf[0u] = as_type<bfloat>(kir_f32_to_bf16_rne(v2));")
        .expect("the bf16 store");
    assert!(check_f < store_f && check_bf < store_bf, "{msl}");
    assert!(!msl.contains("bfloat("), "{msl}");
    assert!(!msl.contains("isfinite("), "{msl}");
    assert!(
        printed.stages[0]
            .bindings
            .iter()
            .any(|b| matches!(b.source, radix_kir::printer::BindingSource::FaultRecord)),
        "expected FaultRecord binding"
    );
}

#[test]
fn f16_buffer_read_and_write_prints_msl_half_conversions() {
    let mut k = KernelBuilder::new("half_io");
    let input = k.buffer("in", ScalarType::F16, Access::Read);
    let output = k.buffer("out", ScalarType::F16, Access::Write);
    let x = k.bind(input.load(lit_u32(0)));
    let doubled = k.bind(mul(x, lit_f32(2.0)));
    k.store(output.at(lit_u32(0)), doubled);
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("device const half* b_in"), "{msl}");
    assert!(msl.contains("device half* b_out"), "{msl}");
    assert!(msl.contains("float(b_in[0u])"), "{msl}");
    assert!(msl.contains("b_out[0u] = half("), "{msl}");
}

#[test]
fn float_from_bits_and_float_to_bits_print_half_and_bfloat_msl() {
    use radix_kir::build::expr::{float_from_bits, float_to_bits};
    use radix_kir::ir::FloatBits;

    let mut k = KernelBuilder::new("half_bits_msl");
    let bits_in = k.buffer("bits_in", ScalarType::U16, Access::Read);
    let f16_out = k.buffer("f16_out", ScalarType::F32, Access::Write);
    let bf16_out = k.buffer("bf16_out", ScalarType::F32, Access::Write);
    let bits_f16_out = k.buffer("bits_f16_out", ScalarType::U16, Access::Write);
    let bits_bf16_out = k.buffer("bits_bf16_out", ScalarType::U16, Access::Write);
    let w = k.bind(convert(bits_in.load(lit_u32(0)), ScalarType::U32));
    let h = k.bind(float_from_bits(w.clone(), FloatBits::Half));
    let bf = k.bind(float_from_bits(w, FloatBits::Brain));
    k.store(f16_out.at(lit_u32(0)), h.clone());
    k.store(bf16_out.at(lit_u32(0)), bf.clone());
    k.store_with(
        bits_f16_out.at(lit_u32(0)),
        convert(float_to_bits(h, FloatBits::Half), ScalarType::U16),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    k.store_with(
        bits_bf16_out.at(lit_u32(0)),
        convert(float_to_bits(bf, FloatBits::Brain), ScalarType::U16),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("float(as_type<half>(ushort("), "{msl}");
    assert!(
        msl.contains("as_type<float>((v0 & 0xffffu) << 16)"),
        "{msl}"
    );
    assert!(msl.contains("uint(as_type<ushort>(half("), "{msl}");
    assert!(msl.contains("uint(kir_f32_to_bf16_rne("), "{msl}");
    assert!(!msl.contains("bfloat("), "{msl}");
}

#[test]
fn bf16_loads_stores_and_constants_avoid_hardware_bfloat_casts() {
    use radix_kir::ir::Constant;

    let mut k = KernelBuilder::new("bf16_subnormals");
    let input = k.buffer("in_bf", ScalarType::Bf16, Access::Read);
    let output = k.buffer("out_bf", ScalarType::Bf16, Access::Write);
    // Smallest positive bf16 subnormal: 0x0001 << 16 = 2^-133.
    let subnormal_f64 = f64::from(f32::from_bits(0x0001_0000));
    let lut = k.const_array(
        "lut",
        ScalarType::Bf16,
        vec![
            Constant::Float {
                ty: ScalarType::F32,
                value: subnormal_f64,
            },
            Constant::Float {
                ty: ScalarType::F32,
                value: 0.0,
            },
        ],
    );
    let x = k.bind(input.load(lit_u32(0)));
    let c = k.bind(lut.load(lit_u32(0)));
    k.store(output.at(lit_u32(0)), add(x, c));
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("KIR_HELPER_BFLOAT16"), "{msl}");
    assert!(
        msl.contains("as_type<bfloat>(static_cast<ushort>(0x0001u))"),
        "{msl}"
    );
    assert!(msl.contains("kir_bf16_to_f32(b_in_bf[0u])"), "{msl}");
    assert!(
        msl.contains("kir_bf16_to_f32(kir_bf16_subnormals_c_lut[0u])"),
        "{msl}"
    );
    assert!(
        msl.contains("b_out_bf[0u] = as_type<bfloat>(kir_f32_to_bf16_rne("),
        "{msl}"
    );
    assert!(!msl.contains("bfloat("), "{msl}");
    assert!(!msl.contains("float(b_"), "{msl}");
}

#[test]
fn checked_arithmetic_under_a_32_bit_conversion_prints_before_the_store() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::{ArithOp, Expr};

    let mut k = KernelBuilder::new("checked_index_conversion");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let input = k.buffer("input", ScalarType::U64, Access::Read);
    let sum = Expr::arith(
        ArithOp::Add,
        input.load(lit_u32(0)),
        lit_int(ScalarType::U64, 2),
    );
    let remainder = Expr::arith(ArithOp::Rem, sum, lit_int(ScalarType::U64, 17));
    let value = Expr::Convert {
        value: Box::new(remainder),
        to: ScalarType::U32,
        policy: StorePolicy::Wrapping,
        rounding: Rounding::NearestEven,
    };
    k.store(out.at(lit_u32(0)), value);

    let printed = print(&program_of(k.finish())).expect("prints checked index conversion");
    let msl = text(&printed);
    let guard = msl
        .find("if (kir_add_overflows(")
        .expect("checked add guard");
    let store = msl.find("b_out[0u] = ").expect("converted store");
    assert!(
        guard < store,
        "the exact inner check precedes the store:\n{msl}"
    );
    assert!(
        msl[store..].contains("((uint)"),
        "the result is cast to u32:\n{msl}"
    );
}

#[test]
fn signed_64_arithmetic_takes_the_fatal_arithmetic_fault_on_overflow() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("checked");
    let a = k.buffer("a", ScalarType::I64, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let x = a.load(lit_u32(0));
    for (slot, op) in [(0, ArithOp::Add), (1, ArithOp::Sub), (2, ArithOp::Mul)] {
        k.store_with(
            out.at(lit_u32(slot)),
            Expr::arith(op, x.clone(), expr::lit_int(ScalarType::I64, 2)),
            AccessWidth::W1,
            StorePolicy::Trapping,
        );
    }
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    for needle in [
        "if (kir_add_overflows(",
        "if (kir_sub_overflows(",
        "if (kir_mul_overflows(",
    ] {
        assert!(msl.contains(needle), "no `{needle}`:\n{msl}");
    }
    assert!(msl.contains("2147483650u"), "{msl}");
}

/// The unsigned multiply check divides by nothing: its earlier `a > (~0ul / b)`
/// form put a 64-bit division by a run-time word inside a fault-guarded branch,
/// and the Metal shader compiler service fails to legalize that shape (the
/// run-time-extent rope and gather kernels died at pipeline creation with
/// XPC_ERROR_CONNECTION_INTERRUPTED on macOS 27.2.1 / M5 Max). The helper must
/// stay comparison-only, so the printed definition carries no `/` at all.
#[test]
fn unsigned_mul_overflow_helper_divides_by_nothing() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("helper_prints");
    let input = k.buffer("in", ScalarType::U64, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let value = input.load(lit_u32(0));
    k.store_with(
        out.at(lit_u32(0)),
        Expr::arith(ArithOp::Mul, value, lit_u64(2)),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    let start = msl
        .find("static inline bool kir_mul_overflows(ulong a, ulong b)")
        .expect("the unsigned multiply check prints");
    let end = msl[start..].find("}").expect("the helper ends") + start;
    let helper = &msl[start..=end];
    assert!(!helper.contains('/'), "division in the helper:\n{helper}");
    assert!(helper.contains("return mulhi(a, b) != 0ul;"), "{helper}");
}

/// The unsigned multiply check reads the high half of the 128-bit product
/// with the device's `mulhi`, which absorbs the low-half carry by
/// construction: its exactness over the old halves-algorithm's counterexample
/// (`a = 0xffffffff, b = 0x1ffffffff`, where a high half without that carry
/// reported no overflow for a product of about 3.69e19), the boundary pairs
/// and 250k random words is proven against `u64::checked_mul` by the host-C++
/// shim test (`kir/checked_arith_test.rs`), which runs the printed helper
/// text itself. This test pins that text so a drift cannot slip past it.
#[test]
fn unsigned_mul_overflow_helper_prints_the_mulhi_form() {
    use radix_kir::ir::{ArithOp, Expr};
    const EXPECTED_HELPER: &str = concat!(
        "static inline bool kir_mul_overflows(ulong a, ulong b) {\n",
        "    return mulhi(a, b) != 0ul;\n",
        "}",
    );
    let mut k = KernelBuilder::new("helper_low_carry");
    let input = k.buffer("in", ScalarType::U64, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let value = input.load(lit_u32(0));
    k.store_with(
        out.at(lit_u32(0)),
        Expr::arith(ArithOp::Mul, value, lit_u64(2)),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    let start = msl
        .find("static inline bool kir_mul_overflows(ulong a, ulong b)")
        .expect("the unsigned multiply check prints");
    let end = msl[start..].find('}').expect("the helper ends") + start;
    let helper = &msl[start..=end];
    assert_eq!(helper, EXPECTED_HELPER, "the printed helper drifts");
}

#[test]
fn unsigned_64_arithmetic_uses_unsigned_overflow_helpers() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("checked_unsigned");
    let input = k.buffer("in", ScalarType::U64, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let value = input.load(lit_u32(0));
    k.store_with(
        out.at(lit_u32(0)),
        Expr::arith(ArithOp::Add, value, lit_u64(1)),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(msl.contains("kir_add_overflows(v0, v1)"), "{msl}");
    assert!(
        msl.contains("kir_add_overflows(ulong a, ulong b)"),
        "the checked helper uses unsigned bounds for a u64 carrier: {msl}"
    );
}

#[test]
fn mixed_width_signed_64_arithmetic_takes_the_fatal_arithmetic_fault_on_overflow() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("checked_mixed");
    let a = k.buffer("a", ScalarType::I64, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let x = a.load(lit_u32(0));
    // The `i32` operand widens to `long`, so the sum and difference run on the
    // signed 64-bit word and can still leave it.
    for (slot, op) in [(0, ArithOp::Add), (1, ArithOp::Sub)] {
        k.store_with(
            out.at(lit_u32(slot)),
            Expr::arith(op, x.clone(), lit_i32(1)),
            AccessWidth::W1,
            StorePolicy::Trapping,
        );
    }
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    for needle in ["if (kir_add_overflows(", "if (kir_sub_overflows("] {
        assert!(msl.contains(needle), "no `{needle}`:\n{msl}");
    }
}

#[test]
fn a_routine_stage_is_refused_by_name() {
    use radix_kir::program::{RoutineCall, RoutineOp, StageSpan};
    use radix_kir::target::accelerate_routines;
    // Rows on the target are what let the program validate at all: the
    // refusal below is the printer's, not the table's.
    let mut target = metal();
    target.routines = accelerate_routines();
    let call = RoutineCall {
        name: "gemm_f32".into(),
        params: vec![
            radix_kir::param::Param::buffer("left", ScalarType::F32, Access::Read),
            radix_kir::param::Param::buffer("right", ScalarType::F32, Access::Read),
            radix_kir::param::Param::buffer("out", ScalarType::F32, Access::Write),
        ],
        op: RoutineOp::Gemm {
            left: "left".into(),
            right: "right".into(),
            out: "out".into(),
            m: Size::lit(4),
            k: Size::lit(4),
            n: Size::lit(4),
        },
    };
    let mut builder = ProgramBuilder::new("gemm", &target, KernelTier::Default);
    builder.routine(call, Launch::linear(Size::lit(1), Size::lit(1)));
    builder.span(StageSpan::default());
    let program = builder.build();
    let error = MetalPrinter
        .print(&program, &target)
        .expect_err("the Metal printer lowers kernel bodies only");
    match error {
        PrintError::RoutineStage {
            stage,
            routine,
            printer,
        } => assert_eq!((stage, routine.as_str(), printer), (1, "gemm_f32", "metal")),
        other => panic!("expected RoutineStage, got {other:?}"),
    }
}

/// The Metal printer's not-implemented refusal carries a not-yet diagnostic issue.
#[test]
fn not_implemented_refusals_carry_a_not_yet_issue() {
    let error = PrintError::not_implemented("a construct", "metal");
    assert_eq!(error.issue(), Some("metal_not_yet"));
    assert!(
        error
            .issue()
            .is_some_and(|issue| issue.ends_with("_not_yet"))
    );
}

#[test]
fn a_constant_private_array_prints_in_constant_space() {
    use radix_kir::ir::Constant;

    let mut k = KernelBuilder::new("lut");
    let lut = k.const_array(
        "e2m1",
        ScalarType::F32,
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
            .into_iter()
            .map(|v| Constant::Float {
                ty: ScalarType::F32,
                value: v,
            })
            .collect(),
    );
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(thread_x()), lut.load(thread_x()));
    let printed = print(&program_of(k.finish())).expect("const private array prints");
    let msl = text(&printed);
    assert!(
        msl.contains("constant float kir_lut_c_e2m1[8] = {"),
        "missing constant table:\n{msl}"
    );
    assert!(msl.contains("kir_lut_c_e2m1["), "missing load:\n{msl}");
}

#[test]
fn a_constant_f16_private_array_keeps_half_storage_and_widens_its_load() {
    use radix_kir::ir::Constant;

    let mut k = KernelBuilder::new("lut");
    let lut = k.const_array(
        "halves",
        ScalarType::F16,
        [0.0, 0.5, 1.0, 1.5]
            .into_iter()
            .map(|value| Constant::Float {
                ty: ScalarType::F32,
                value,
            })
            .collect(),
    );
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(thread_x()), lut.load(thread_x()));
    let printed = print(&program_of(k.finish())).expect("const f16 private array prints");
    let msl = text(&printed);
    assert!(
        msl.contains(
            "constant half kir_lut_c_halves[4] = { half(0.0f), half(0.5f), half(1.0f), half(1.5f) };"
        ),
        "missing half constant table:\n{msl}"
    );
    assert!(
        msl.contains("float(kir_lut_c_halves["),
        "a half load should widen to float:\n{msl}"
    );
}

#[test]
fn a_mutable_f16_private_array_keeps_half_storage_and_narrows_its_store() {
    let mut k = KernelBuilder::new("accum");
    let acc = k.private("halves", ScalarType::F16, Size::lit(2));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(acc.at(lit_u32(0)), lit_f32(1.5));
    k.store(out.at(thread_x()), acc.load(lit_u32(0)));
    let printed = print(&program_of(k.finish())).expect("mutable f16 private array prints");
    let msl = text(&printed);
    assert!(
        msl.contains("half p_halves[2] = {};"),
        "missing half thread-private array:\n{msl}"
    );
    assert!(
        msl.contains("p_halves[0u] = half(1.5f);"),
        "a float store should narrow to half:\n{msl}"
    );
    assert!(
        msl.contains("float(p_halves[0u])"),
        "a half load should widen to float:\n{msl}"
    );
}

#[test]
fn a_mutable_private_array_prints_in_thread_scope_with_load_and_store() {
    use radix_kir::build::expr::rem;

    let mut k = KernelBuilder::new("accum");
    let acc = k.private("acc", ScalarType::F32, Size::lit(4));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let idx = rem(thread_x(), lit_u32(4));
    k.store(acc.at(lit_u32(0)), lit_f32(1.0));
    k.store(acc.at(idx.clone()), add(acc.load(lit_u32(0)), lit_f32(2.0)));
    k.store(out.at(thread_x()), acc.load(idx));
    let printed = print(&program_of(k.finish())).expect("mutable private array prints");
    let msl = text(&printed);
    assert!(
        msl.contains("float p_acc[4] = {};"),
        "missing thread-private array declaration:\n{msl}"
    );
    assert!(
        !msl.contains("constant float p_acc"),
        "mutable private array should not be in constant space:\n{msl}"
    );
    assert!(msl.contains("p_acc[0u] = "), "missing store:\n{msl}");
    assert!(
        msl.contains("p_acc["),
        "missing private array access:\n{msl}"
    );
    assert!(
        msl.contains("b_out[kir_tid.x] = p_acc["),
        "missing load into output buffer:\n{msl}"
    );
}

/// A counted loop whose bounds are 64-bit words prints a 64-bit counter: the
/// lane-local accumulator recipe reads extents as U64, so `for exclusive M`
/// over a shape parameter lowers to a U64-bounded loop, and the printer takes
/// it like the CPU route does.
#[test]
fn a_counted_loop_with_word_bounds_prints_a_64_bit_counter() {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.var(ScalarType::F32, lit_f32(0.0));
    k.for_range(lit_u64(0), lit_u64(4), Size::lit(1), |k, i| {
        k.assign(acc, add(acc.get(), convert(i.clone(), ScalarType::F32)));
    });
    k.store(out.at(lit_u32(0)), acc.get());
    let printed = print(&program_of(k.finish())).expect("prints");
    let msl = text(&printed);
    assert!(
        msl.contains("for (ulong v1 = 0ul; v1 < 4ul; v1 += 1u) {"),
        "{msl}"
    );
}

#[test]
fn integer_dot_sums_lanes_before_adding_the_accumulator() {
    let mut k = KernelBuilder::new("dot_accumulator");
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    for (index, (a_signed, b_signed)) in
        [(true, true), (true, false), (false, true), (false, false)]
            .into_iter()
            .enumerate()
    {
        k.store(
            out.at(lit_u32(index as u32)),
            expr::int_dot(
                lit_u32(0x0000_7f7f),
                lit_u32(0x0000_ff01),
                lit_i32(if a_signed && b_signed {
                    i32::MAX - 1
                } else {
                    0
                }),
                a_signed,
                b_signed,
            ),
        );
    }
    let printed = print(&program_of(k.finish())).unwrap();
    let source = text(&printed);
    let sum = "return c + (int(x.x) * int(y.x) + int(x.y) * int(y.y) + int(x.z) * int(y.z) + int(x.w) * int(y.w));";
    assert_eq!(source.matches(sum).count(), 4);
    for (suffix, a, b) in [
        ("ss", "char4", "char4"),
        ("su", "char4", "uchar4"),
        ("us", "uchar4", "char4"),
        ("uu", "uchar4", "uchar4"),
    ] {
        let body = format!(
            "static inline int kir_dot4_{suffix}(uint a, uint b, int c) {{\n    {a} x = as_type<{a}>(a); {b} y = as_type<{b}>(b);\n    {sum}\n}}"
        );
        assert!(source.contains(&body), "missing {suffix} helper:\n{source}");
    }
    // The first product would overflow if added to c before the second
    // product cancels it. The final result is representable.
    assert_eq!(
        radix_kir::semantics::int_dot(0x0000_7f7f, 0x0000_ff01, i32::MAX - 1, true, true),
        i128::from(i32::MAX - 1)
    );
    assert_eq!(
        radix_kir::semantics::int_dot(0x0000_7f7f, 0x0000_ff01, 0, false, false),
        32512
    );
}

#[test]
fn nested_i32_quotient_keeps_its_wide_value() {
    let mut k = KernelBuilder::new("nested");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let inner = expr::div(lit_i32(i32::MIN), lit_i32(-1));
    let quotient = expr::div(inner.clone(), lit_i32(1));
    let remainder = expr::rem(inner, lit_i32(3));
    k.store(out.at(lit_u32(0)), quotient);
    k.store(out.at(lit_u32(1)), remainder);
    let printed = print(&program_of(k.finish())).expect("nested division prints");
    let msl = text(&printed);
    assert_eq!(msl.matches("kir_floor_div32(").count(), 3, "{msl}");
    assert!(!msl.contains("kir_floor_div("), "{msl}");
    assert!(!msl.contains("kir_floor_rem("), "{msl}");
    assert!(msl.contains("(ulong)kir_floor_div32"), "{msl}");
    assert!(!msl.contains("kir_floor_rem32("), "{msl}");
}

#[test]
fn math_ldexp_emits_clamped_msl_ldexp() {
    let mut k = KernelBuilder::new("ldexp_kernel");
    let x = k.scalar("x", ScalarType::F32);
    let ki = k.scalar("ki", ScalarType::I64);
    let ku = k.scalar("ku", ScalarType::U64);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        expr::math2(MathFn::Ldexp, x.clone(), ki),
    );
    k.store(out.at(lit_u32(1)), expr::math2(MathFn::Ldexp, x, ku));
    let printed = print(&program_of(k.finish())).unwrap();
    let source = text(&printed);
    assert!(source.contains("ldexp("), "{source}");
    assert!(source.contains("clamp("), "{source}");
    assert!(source.contains("2048ul"), "{source}");
}

#[test]
fn three_fault_sites_share_one_helper() {
    let mut kernel = KernelBuilder::new("three_faults");
    for code in [1, 2, 3] {
        kernel.if_then(lt(thread_x(), lit_u32(code)), |then| {
            then.fault(code, Some(thread_x()));
        });
    }
    let printed = print(&program_of(kernel.finish())).unwrap();
    let msl = text(&printed);
    assert_eq!(
        msl.matches("atomic_compare_exchange_weak_explicit").count(),
        1,
        "{msl}"
    );
    assert_eq!(
        msl.matches("kir_fault_write(kir_fault, kir_f_want,")
            .count(),
        3,
        "{msl}"
    );
    for code in [1, 2, 3] {
        assert!(
            msl.contains(&format!("kir_fault_write(kir_fault, kir_f_want, {code}u,")),
            "{msl}"
        );
    }
}

#[test]
fn fault_helper_is_guarded_and_only_emitted_for_faulting_kernels() {
    let mut module = crate::kir::MetalModule::default();
    let mut k = KernelBuilder::new("fault_one");
    k.fault(1, None);
    MetalPrinter
        .print_into(&mut module, &program_of(k.finish()), &metal())
        .unwrap();
    let second = module.kernel_count();
    MetalPrinter
        .print_into(&mut module, &plain_program("no_fault"), &metal())
        .unwrap();
    let third = module.kernel_count();
    let mut k = KernelBuilder::new("fault_two");
    k.fault(2, Some(lit_i32(-7)));
    MetalPrinter
        .print_into(&mut module, &program_of(k.finish()), &metal())
        .unwrap();
    let all = module.text();
    assert_eq!(
        all.matches("#ifndef KIR_HELPER_FAULT_WRITE").count(),
        1,
        "{all}"
    );
    assert_eq!(
        all.matches("static __attribute__((noinline)) void kir_fault_write")
            .count(),
        1,
        "{all}"
    );
    assert!(!module.text_of(second..third).contains("kir_fault_write"));
    assert!(all.contains("kir_f_want, 1u, 0ul"), "{all}");
    assert!(all.contains("kir_f_want, 2u, ulong("), "{all}");
}

#[test]
fn a_workgroup_broadcast_publishes_lane_zero_through_threadgroup_memory() {
    let mut k = KernelBuilder::new("wb");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let broadcast = k.bind(expr::workgroup_broadcast(thread_x()));
    k.store(out.at(lit_u32(0)), broadcast);
    let printed = print(&program_of(k.finish())).expect("a workgroup broadcast prints");
    let text = text(&printed);
    assert!(text.contains("threadgroup uint kir_wb0[1];"), "{text}");
    assert!(
        text.contains("if (kir_tid.x == 0u && kir_tid.y == 0u && kir_tid.z == 0u) {"),
        "{text}"
    );
    assert!(
        text.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"),
        "{text}"
    );
    assert!(text.contains("uint kir_wb0_v = kir_wb0[0];"), "{text}");
    assert!(text.contains("kir_wb0[0] = kir_tid.x;"), "{text}");
    assert!(
        text.rfind("threadgroup_barrier(mem_flags::mem_threadgroup);")
            .unwrap()
            > text.find("uint kir_wb0_v = kir_wb0[0];").unwrap(),
        "{text}"
    );
    assert_eq!(
        text.matches("threadgroup_barrier(mem_flags::mem_threadgroup);")
            .count(),
        2,
        "{text}"
    );
}

#[test]
fn positive_signed_division_uses_unsigned_operations() {
    let mut k = KernelBuilder::new("positive_division");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    for (slot, ty) in [(0, ScalarType::I32), (3, ScalarType::I64)] {
        let a = expr::lit_int(ty, 100);
        k.store(
            out.at(lit_u32(slot)),
            expr::div(a.clone(), expr::lit_int(ty, 4)),
        );
        k.store(
            out.at(lit_u32(slot + 1)),
            expr::rem(a.clone(), expr::lit_int(ty, 4)),
        );
        k.store(
            out.at(lit_u32(slot + 2)),
            expr::div(a, expr::lit_int(ty, 3)),
        );
    }
    let n = k.extent("out", 0);
    for (slot, ty) in [(6, ScalarType::I32), (8, ScalarType::I64)] {
        let a = convert(thread_x(), ty);
        let b = convert(n.clone(), ty);
        k.store(out.at(lit_u32(slot)), expr::div(a.clone(), b.clone()));
        k.store(out.at(lit_u32(slot + 1)), expr::rem(a, b));
    }
    let printed = print(&program_of(k.finish())).unwrap();
    let source = text(&printed);
    assert!(source.contains(">> 2u"), "{source}");
    assert!(source.contains(" & "), "{source}");
    assert!(source.contains(" / "), "{source}");
    assert!(!source.contains("kir_floor_"), "{source}");
}

#[path = "kir_packed_alignment_test.rs"]
mod packed_alignment_test;

#[path = "kir_division_flow_test.rs"]
mod division_flow_test;

#[test]
fn stage_scalars_are_hoisted_once_without_hoisting_buffer_reads() {
    let mut k = KernelBuilder::new("stage_scalar_loop");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let scale = k.scalar("scale", ScalarType::F32);
    let _unused = k.scalar("unused", ScalarType::F32);
    k.for_range(lit_u32(0), lit_u32(4), Size::lit(1), |k, i| {
        k.if_then(lt(lit_f32(0.0), scale.clone()), |k| {
            k.store(output.at(i.clone()), add(scale, input.load(i)));
        });
    });
    let printed = print(&program_of(k.finish())).unwrap();
    let msl = text(&printed);
    let (before, body) = msl.split_once("for (").unwrap();
    assert!(
        before.contains(
            "const float kir_stage_scalar_0 = (*(constant float*)((constant uchar*)k_stage + 0));"
        ),
        "{msl}"
    );
    assert_eq!(msl.matches("(constant uchar*)k_stage").count(), 1, "{msl}");
    assert_eq!(body.matches("kir_stage_scalar_0").count(), 2, "{msl}");
    assert!(!before.contains("b_input["), "{msl}");
    assert!(body.contains("b_input["), "{msl}");
}

#[test]
fn one_partial_workgroup_float_folds_are_serial_and_broadcast() {
    for (op, identity, operator) in [(FoldOp::Sum, "0.0f", "+"), (FoldOp::Product, "1.0f", "*")] {
        let mut k = KernelBuilder::new("serial_fold");
        let input = k.buffer("in", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let result = k.fold(
            op,
            ScalarType::F32,
            FoldScope::Workgroup,
            FoldOrder::defined(1),
            Size::lit(1024),
            |i| input.load(i),
        );
        k.if_then(expr::eq(thread_x(), lit_u32(0)), |k| {
            k.store(out.at(lit_u32(0)), result)
        });
        let printed = print(&program_of(k.finish())).expect("serial workgroup fold prints");
        let source = text(&printed);
        assert!(
            source.contains(&format!("float f0_v0 = {identity};")),
            "{source}"
        );
        assert!(
            source.contains(&format!("f0_v0 = f0_v0 {operator} f0_e;")),
            "{source}"
        );
        assert_eq!(
            source
                .matches("threadgroup_barrier(mem_flags::mem_threadgroup);")
                .count(),
            2,
            "{source}"
        );
    }
}

#[test]
fn failed_later_stage_rolls_back_module() {
    use crate::kir::MetalModule;
    let target = metal();
    let mut module = MetalModule::default();
    let good = || {
        let mut k = KernelBuilder::new("dup.name");
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        k.store(out.at(lit_u32(0)), lit_f32(1.0));
        k.finish()
    };
    MetalPrinter
        .print_into(&mut module, &program_of(good()), &target)
        .unwrap();
    let before_entries: Vec<_> = module.entries().map(str::to_owned).collect();
    let before_text = module.text();
    let before_count = module.kernel_count();
    let mut bad = KernelBuilder::new("bad");
    let input = bad.buffer("in", ScalarType::F32, Access::Read);
    let out = bad.buffer("out", ScalarType::F32, Access::Write);
    let value = bad.fold(
        FoldOp::Max,
        ScalarType::F32,
        FoldScope::Subgroup,
        FoldOrder::Target,
        Size::lit(32),
        |i| input.load(i),
    );
    bad.store(out.at(lit_u32(0)), value);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(good(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.stage(bad.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let error = MetalPrinter
        .print_into(&mut module, &p.build(), &target)
        .unwrap_err();
    assert!(
        matches!(error, PrintError::NotImplemented { .. }),
        "{error:?}"
    );
    assert_eq!(
        module.entries().collect::<Vec<_>>(),
        before_entries
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
    );
    assert_eq!(module.kernel_count(), before_count);
    assert_eq!(module.text(), before_text);
    let printed = MetalPrinter
        .print_into(&mut module, &program_of(good()), &target)
        .unwrap();
    assert_eq!(printed.stages[0].entry, "kir_dup_name_2");
}

#[test]
fn narrow_integer_scalar_constants_print_typed_msl() {
    use radix_kir::build::expr::lit_int;

    let mut k = KernelBuilder::new("narrow_consts");
    let out_i8 = k.buffer("out_i8", ScalarType::I8, Access::Write);
    let out_u8 = k.buffer("out_u8", ScalarType::U8, Access::Write);
    let out_i16 = k.buffer("out_i16", ScalarType::I16, Access::Write);
    let out_u16 = k.buffer("out_u16", ScalarType::U16, Access::Write);

    k.store(out_i8.at(lit_u32(0)), lit_int(ScalarType::I8, -128));
    k.store(out_i8.at(lit_u32(1)), lit_int(ScalarType::I8, -1));
    k.store(out_i8.at(lit_u32(2)), lit_int(ScalarType::I8, 0));
    k.store(out_i8.at(lit_u32(3)), lit_int(ScalarType::I8, 127));
    let zero_i8 = k.bind(lit_int(ScalarType::I8, 0));
    k.store(out_i8.at(lit_u32(4)), zero_i8);
    k.store(out_u8.at(lit_u32(0)), lit_int(ScalarType::U8, 0));
    k.store(out_u8.at(lit_u32(1)), lit_int(ScalarType::U8, 255));
    k.store(out_i16.at(lit_u32(0)), lit_int(ScalarType::I16, -32768));
    k.store(out_i16.at(lit_u32(1)), lit_int(ScalarType::I16, -1));
    k.store(out_i16.at(lit_u32(2)), lit_int(ScalarType::I16, 0));
    k.store(out_i16.at(lit_u32(3)), lit_int(ScalarType::I16, 32767));
    k.store(out_u16.at(lit_u32(0)), lit_int(ScalarType::U16, 0));
    k.store(out_u16.at(lit_u32(1)), lit_int(ScalarType::U16, 65535));

    let printed = print(&program_of(k.finish())).expect("narrow integer constants print");
    let msl = text(&printed);
    for needle in [
        "b_out_i8[0u] = (char)char(-128);",
        "b_out_i8[1u] = (char)char(-1);",
        "b_out_i8[2u] = (char)char(0);",
        "b_out_i8[3u] = (char)char(127);",
        "const char v0 = char(0);",
        "b_out_i8[4u] = (char)v0;",
        "b_out_u8[0u] = (uchar)uchar(0u);",
        "b_out_u8[1u] = (uchar)uchar(255u);",
        "b_out_i16[0u] = (short)short(-32768);",
        "b_out_i16[1u] = (short)short(-1);",
        "b_out_i16[2u] = (short)short(0);",
        "b_out_i16[3u] = (short)short(32767);",
        "b_out_u16[0u] = (ushort)ushort(0u);",
        "b_out_u16[1u] = (ushort)ushort(65535u);",
    ] {
        assert!(msl.contains(needle), "missing `{needle}`:\n{msl}");
    }
}

#[test]
fn narrow_integer_scalar_constants_reject_out_of_range() {
    use radix_kir::build::expr::lit_int;

    for (ty, bad) in [
        (ScalarType::I8, 128),
        (ScalarType::I8, -129),
        (ScalarType::U8, 256),
        (ScalarType::U8, -1),
        (ScalarType::I16, 32768),
        (ScalarType::I16, -32769),
        (ScalarType::U16, 65536),
        (ScalarType::U16, -1),
    ] {
        let mut k = KernelBuilder::new("bad_narrow_const");
        let out = k.buffer("out", ty, Access::Write);
        k.store(out.at(lit_u32(0)), lit_int(ty, bad));
        let err = print(&program_of(k.finish())).expect_err("out of range must fail");
        assert!(
            matches!(
                err,
                PrintError::Invalid(ref errs)
                    if errs.iter().any(|e| matches!(e, ValidationError::TypeChecking { .. }))
            ),
            "unexpected error for {ty} {bad}: {err:?}"
        );
    }
}

#[test]
fn metal_65536_grid_float_sum_emits_parallel_simd_fold_without_serial_lane_zero_loop() {
    use radix_kir::{NamedExtents, VarId};
    use radix_kir_lower::grid_reduce::{
        ArgCoords, GRID_FOLD_PARTIALS, GridCombine, GridReduceSpec, OutIndex, TERM_VAR_BASE,
        TermStage, build,
    };

    let target = metal();
    let extents = NamedExtents::new().with("x", 0, 65_536);
    let elem = VarId(TERM_VAR_BASE + 1);
    let mut spec = GridReduceSpec {
        virtual_domain: None,
        ordered: false,
        name: "observer_sum_sq".to_owned(),
        op: FoldOp::Sum,
        elem: ScalarType::F32,
        value: radix_kir_lower::lane::ReduceValue::Number,
        term: Some(TermStage {
            value: mul(radix_kir::Expr::Var(elem), radix_kir::Expr::Var(elem)),
            coords: vec![VarId(TERM_VAR_BASE)],
            element: elem,
            element_scalar: ScalarType::F32,
            element_lanes: 1,
            block: Vec::new(),
            value_scalar: ScalarType::F32,
            captures: Vec::new(),
        }),
        group: None,
        group_empty: None,
        group_captures: Vec::new(),
        input: "x".to_owned(),
        output: "out".to_owned(),
        output_elem: ScalarType::F32,
        output_policy: StorePolicy::Plain,
        out_index: OutIndex::Const(0),
        arg_coords: ArgCoords::Flat,
        count: Size::extent("x", 0),
        determinism: Determinism::Bounded,
        combine: GridCombine::LastWorkgroup,
    };

    for (determinism, combine, expected_stages) in [
        (Determinism::Bounded, GridCombine::LastWorkgroup, 1),
        (Determinism::Deterministic, GridCombine::TwoStage, 2),
    ] {
        spec.determinism = determinism;
        spec.combine = combine;
        let program = build(&spec, &target, KernelTier::Default).expect("builds");
        assert_eq!(program.stages.len(), expected_stages, "{combine:?}");
        assert_eq!(
            program.stages[0].launch.workgroup,
            [
                Size::lit(u64::from(GRID_FOLD_PARTIALS)),
                Size::lit(1),
                Size::lit(1)
            ]
        );
        assert_eq!(
            program.stages[0].launch.grid[0].eval(&extents).unwrap(),
            256,
            "65,536 elements must dispatch 256 workgroups of 256 lanes"
        );

        let printed = print(&program).expect("prints MSL");
        let msl = text(&printed);
        assert!(
            msl.contains("threadgroup float kir_fold_v[256];"),
            "missing 256-lane threadgroup fold buffer:\n{msl}"
        );
        assert!(
            msl.contains("simd_shuffle_down("),
            "missing SIMD shuffle reduction:\n{msl}"
        );
        assert!(
            msl.contains("+= 256u)"),
            "missing 256-stride parallel element loop:\n{msl}"
        );
        assert!(
            !msl.contains("float f0_v0 = 0.0f;\n        for (uint"),
            "unexpected serial lane-0 scan loop in emitted MSL:\n{msl}"
        );
        assert!(
            !msl.contains("kir_fault"),
            "unexpected kir_fault spill in emitted MSL:\n{msl}"
        );
        if combine == GridCombine::LastWorkgroup {
            assert!(
                msl.contains("atomic_fetch_add_explicit("),
                "missing LastWorkgroup ticket atomic:\n{msl}"
            );
        }
    }
}

#[test]
fn virtual_grouped_arg_prints_score_seen_and_original_winner() {
    use radix_kir::{Expr, VarId};
    use radix_kir_lower::grid_reduce::{
        ArgCoords, GridCombine, GridReduceSpec, OutIndex, TERM_VAR_BASE, TermStage, VirtualDomain,
        VirtualPredicate, build,
    };
    use radix_kir_lower::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};

    let i = VarId(TERM_VAR_BASE);
    let j = VarId(TERM_VAR_BASE + 1);
    let coords = vec![VarId(KEY_VAR_BASE), VarId(KEY_VAR_BASE + 1)];
    let spec = GridReduceSpec {
        name: "virtual_grouped_arg".into(),
        ordered: true,
        op: FoldOp::ArgMax,
        elem: ScalarType::F32,
        value: radix_kir_lower::lane::ReduceValue::Number,
        term: None,
        virtual_domain: Some(VirtualDomain {
            extents: vec![3, 3],
            term: TermStage {
                coords: vec![i, j],
                element: VarId(TERM_VAR_BASE + 2),
                element_scalar: ScalarType::F32,
                element_lanes: 1,
                block: vec![],
                value: add(
                    mul(convert(Expr::Var(i), ScalarType::F32), lit_f32(10.0)),
                    convert(Expr::Var(j), ScalarType::F32),
                ),
                value_scalar: ScalarType::F32,
                captures: vec![],
            },
            membership: Some(VirtualPredicate {
                block: vec![],
                value: lt(Expr::Var(i), lit_u64(2)),
                captures: vec![],
            }),
            result_presence: Some("present".into()),
            fallback: None,
        }),
        group: Some(ScanGroup {
            axes: vec![KeyAxis {
                min: 0,
                extent: 3,
                coords: coords.clone(),
                block: vec![],
                value: convert(Expr::Var(coords[0]), ScalarType::I64),
            }],
        }),
        group_captures: vec![],
        group_empty: None,
        input: "unused".into(),
        output: "out".into(),
        output_elem: ScalarType::U32,
        output_policy: StorePolicy::Plain,
        out_index: OutIndex::Const(0),
        arg_coords: ArgCoords::Flat,
        count: Size::lit(9),
        determinism: Determinism::Deterministic,
        combine: GridCombine::TwoStage,
    };
    let program = build(&spec, &metal(), KernelTier::Default).expect("grouped virtual arg KIR");
    let printed = print(&program).expect("Metal output");
    let msl = text(&printed);
    println!("{msl}");
    assert!(msl.contains("virtual_group_scores"));
    assert!(msl.contains("virtual_group_seen"));
    assert!(msl.contains("virtual_group_winners"));
}

/// A valid `SplitLanes` stage mirroring `emit_window_guard` prints both words
/// of its replay window into the MSL guard: word 0 (`.x`) offsets the lane and
/// word 1 (`.y`) gates the early `return;`.
#[test]
fn a_split_lanes_window_guard_emits_both_first_and_end_words() {
    use radix_kir::validate::validate;
    use radix_kir::{OwnedWrite, StageSpan, WriteTarget};

    let target = metal();
    let mut k = KernelBuilder::new("windowed");
    k.lane_domain();
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let window = k.range("window");
    let first = k.bind(convert(expr::extract(window.clone(), 0), ScalarType::U64));
    let end = k.bind(convert(expr::extract(window, 1), ScalarType::U64));
    let position = k.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            convert(group_size_x(), ScalarType::U64),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    let lane = k.bind(add(first, position));
    k.if_then(expr::ge(lane.clone(), end), |k| {
        k.return_();
    });
    k.store(out.at(lane.clone()), x.load(lane));

    let mut p = ProgramBuilder::new("windowed", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(8), Size::lit(4)));
    p.span(StageSpan::SplitLanes {
        range: "window".into(),
        lanes: Size::lit(32),
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer("out".into()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(128),
        }],
        reads: Vec::new(),
    });
    let program = p.build();
    assert_eq!(program.stages[0].lane_window(), Some("window"));
    validate(&program, &target).unwrap_or_else(|errors| panic!("{errors:#?}"));

    let printed = print(&program).expect("windowed SplitLanes program prints");
    let msl = text(&printed);

    assert!(
        msl.contains("constant uint2* k_stage [[buffer(2)]]"),
        "{msl}"
    );
    let first_line = msl
        .lines()
        .map(str::trim)
        .find(|line| line.contains("k_stage[0].x"))
        .unwrap_or_else(|| panic!("no window first (.x) binding:\n{msl}"));
    let end_line = msl
        .lines()
        .map(str::trim)
        .find(|line| line.contains("k_stage[0].y"))
        .unwrap_or_else(|| panic!("no window end (.y) binding:\n{msl}"));
    let bind_name = |line: &str| {
        let rhs = line.split('=').next().unwrap_or(line);
        rhs.split_whitespace().last().unwrap_or("").to_owned()
    };
    let first_var = bind_name(first_line);
    let end_var = bind_name(end_line);
    assert!(!first_var.is_empty() && !end_var.is_empty(), "{msl}");
    assert_ne!(first_var, end_var, "{msl}");

    let first_u64 = format!("((ulong){first_var})");
    let end_u64 = format!("((ulong){end_var})");
    let lane_line = msl
        .lines()
        .map(str::trim)
        .find(|line| line.contains(&format!("({first_u64} + ")))
        .unwrap_or_else(|| panic!("window first `{first_var}` does not offset lane:\n{msl}"));
    let lane_var = bind_name(lane_line);
    assert!(!lane_var.is_empty(), "{msl}");

    let lines: Vec<&str> = msl.lines().map(str::trim).collect();
    let guard_index = lines
        .iter()
        .position(|line| {
            line.starts_with("if (") && line.contains(&format!("{lane_var} >= {end_u64}"))
        })
        .unwrap_or_else(|| {
            panic!("no lane >= end guard comparing `{lane_var}` and `{end_var}`:\n{msl}")
        });
    assert!(
        lines
            .get(guard_index + 1)
            .is_some_and(|line| *line == "return;"),
        "guard does not immediately return:\n{msl}"
    );
    assert!(
        msl.contains(&format!("b_out[{lane_var}] =")),
        "store does not use windowed lane `{lane_var}`:\n{msl}"
    );
}
