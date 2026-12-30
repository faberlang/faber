//! Fragments are registers: defining a fragment again, under a branch, writes
//! the registers its earlier definition made.

use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{lit_f32, lit_u32, lt, rem, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, Printer, RefusalClass};
use radix_kir::{
    Determinism, FragEpilogue, FragId, FragShape, FragmentSpec, KernelTier, Launch, ScalarType,
    Size, Stmt, Target,
};

const SPEC: FragmentSpec = FragmentSpec {
    elem: ScalarType::F32,
    shape: FragShape { m: 16, n: 8, k: 8 },
};

/// The PTX of a kernel that fills an accumulator, loads both operands,
/// multiplies, then runs a branch that defines `redefined` again (`acc` for a
/// fill, `a` for a load) before the store.
fn printed(redefine_accumulator: bool) -> String {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("frag");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.frag_fill(SPEC, lit_f32(0.0));
    let a = k.frag_load(SPEC, input.at(lit_u32(0)), lit_u32(8), false);
    let b = k.frag_load(SPEC, input.at(lit_u32(0)), lit_u32(8), false);
    k.tile_mma(SPEC, a, b, acc);
    // The builder only makes fresh fragments: define one under the branch,
    // then point it at the earlier fragment below.
    k.if_then(lt(thread_x(), lit_u32(1)), |k| {
        if redefine_accumulator {
            k.frag_fill(SPEC, lit_f32(1.0));
        } else {
            k.frag_load(SPEC, input.at(lit_u32(1)), lit_u32(8), false);
        }
    });
    k.frag_store(acc, out.at(lit_u32(0)), lit_u32(8));
    let mut kernel = k.finish();
    retarget(&mut kernel.body, if redefine_accumulator { acc } else { a });
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
    p.stage(kernel, Launch::linear(Size::lit(32), Size::lit(32)));
    PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned()
}

fn retarget(block: &mut [Stmt], to: FragId) {
    for stmt in block {
        match stmt {
            Stmt::FragFill { frag, .. } | Stmt::FragLoad { frag, .. } if frag.0 == 3 => {
                *frag = to;
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                retarget(then_block, to);
                retarget(else_block, to);
            }
            _ => {}
        }
    }
}

/// The registers an instruction line writes (the first operand), by opcode.
fn written(text: &str, opcode: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| line.starts_with(opcode))
        .map(|line| {
            let rest = &line[opcode.len()..];
            rest.trim().split(',').next().unwrap().to_owned()
        })
        .collect()
}

fn computed_place_text(shared_memory: bool) -> String {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("frag");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let shared = shared_memory.then(|| k.shared("tile", ScalarType::F32, Size::lit(64)));
    let index = || rem(thread_x(), lit_u32(24));
    let acc = k.frag_fill(SPEC, lit_f32(0.0));
    let a_place = match &shared {
        Some(tile) => tile.at(index()),
        None => input.at(index()),
    };
    let a = k.frag_load(SPEC, a_place, lit_u32(8), false);
    let b_place = match &shared {
        Some(tile) => tile.at(index()),
        None => input.at(index()),
    };
    let b = k.frag_load(SPEC, b_place, lit_u32(8), false);
    k.tile_mma(SPEC, a, b, acc);
    let out_place = match &shared {
        Some(tile) => tile.at(index()),
        None => out.at(index()),
    };
    k.frag_store(acc, out_place, lit_u32(8));
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned()
}

fn fragment_access_counts(text: &str, opcode: &str) -> Vec<usize> {
    let mut counts = Vec::new();
    let mut current = 0;
    for line in text.lines().map(str::trim) {
        if line.starts_with("rem.u32 ") {
            if !counts.is_empty() {
                counts.push(current);
            }
            counts.push(0);
            current = 0;
        } else if line.starts_with(opcode) && !counts.is_empty() {
            current += 1;
        }
    }
    if !counts.is_empty() {
        counts.push(current);
    }
    counts.into_iter().skip(1).step_by(2).collect()
}

#[test]
fn fragment_place_index_and_scalar_accesses_are_hoisted_for_global_and_shared_memory() {
    for (shared, space) in [(false, "global"), (true, "shared")] {
        let text = computed_place_text(shared);
        let indexes: Vec<_> = text
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("rem.u32 "))
            .collect();
        assert_eq!(indexes.len(), 3, "{text}");
        let load_counts = fragment_access_counts(&text, &format!("ld.{space}.f32 "));
        assert_eq!(load_counts, [4, 2, 0], "{text}");
        let store_counts = fragment_access_counts(&text, &format!("st.{space}.f32 "));
        assert_eq!(store_counts, [0, 0, 4], "{text}");
        assert_eq!(
            text.matches(&format!("ld.{space}.f32 ")).count(),
            6,
            "{text}"
        );
        assert_eq!(
            text.matches(&format!("st.{space}.f32 ")).count(),
            4,
            "{text}"
        );
    }
}

#[test]
fn an_accumulator_filled_again_under_a_branch_fills_the_same_registers() {
    let text = printed(true);
    let mma = text
        .lines()
        .find(|l| l.contains("mma.sync"))
        .expect("a multiply");
    let acc: Vec<&str> = mma[mma.find('{').unwrap() + 1..mma.find('}').unwrap()]
        .split(", ")
        .collect();
    assert_eq!(acc.len(), 4, "{mma}");
    let fills = written(&text, "mov.f32");
    for register in &acc {
        // Once for the first fill and once for the one under the branch.
        assert_eq!(
            fills.iter().filter(|written| written == register).count(),
            2,
            "{register}: {text}"
        );
    }
}

#[test]
fn an_operand_loaded_again_under_a_branch_loads_the_same_registers() {
    let text = printed(false);
    let mma = text
        .lines()
        .find(|l| l.contains("mma.sync"))
        .expect("a multiply");
    // The first braces of the multiply are the accumulator, the second the left operand.
    let operand_a: Vec<String> = mma
        .split('{')
        .nth(2)
        .and_then(|part| part.split('}').next())
        .expect("operand a")
        .split(", ")
        .map(str::to_owned)
        .collect();
    assert_eq!(operand_a.len(), 4, "{mma}");
    let rounded = written(&text, "cvt.rna.tf32.f32");
    for register in &operand_a {
        assert_eq!(
            rounded
                .iter()
                .filter(|written| *written == register)
                .count(),
            2,
            "{register}: {text}"
        );
    }
}

/// Unsupported epilogue operands must refuse explicitly rather than emit a plain store.
#[test]
fn unsupported_epilogue_cases_are_refused_explicitly() {
    let target = Target::nvptx_sm80();
    let base_kernel = |name: &str| {
        let mut k = KernelBuilder::new(name);
        let input = k.buffer("in", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let acc = k.frag_fill(SPEC, lit_f32(0.0));
        let a = k.frag_load(SPEC, input.at(lit_u32(0)), lit_u32(8), false);
        let b = k.frag_load(SPEC, input.at(lit_u32(0)), lit_u32(8), false);
        k.tile_mma(SPEC, a, b, acc);
        (k, input, out, acc, a)
    };
    let assert_not_implemented = |k: KernelBuilder, label: &str| {
        let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
        let error = PtxPrinter::nvptx()
            .print(&p.build(), &target)
            .expect_err(label);
        match error {
            PrintError::NotImplemented { printer, .. } => assert_eq!(printer, "ptx", "{label}"),
            other => panic!("{label}: expected NotImplemented, got {other}"),
        }
    };

    // Non-f32 bias for BiasSilu.
    let (mut k, _, out, acc, _) = base_kernel("bad_bias");
    let bias_f16 = k.buffer("bias_f16", ScalarType::F16, Access::Read);
    k.frag_store_epilogue(
        acc,
        out.at(lit_u32(0)),
        lit_u32(8),
        FragEpilogue::BiasSilu {
            place: bias_f16.at(lit_u32(0)),
        },
    );
    assert_not_implemented(k, "f16 bias in BiasSilu");

    // Non-f32 residual for ScaledResidual.
    let (mut k, _, out, acc, _) = base_kernel("bad_res");
    let res_f16 = k.buffer("res_f16", ScalarType::F16, Access::ReadWrite);
    k.frag_store_epilogue(
        acc,
        out.at(lit_u32(0)),
        lit_u32(8),
        FragEpilogue::ScaledResidual {
            residual: res_f16.at(lit_u32(0)),
            scale: lit_f32(0.5),
        },
    );
    assert_not_implemented(k, "f16 residual in ScaledResidual");

    // Non-f32 scale for ScaledResidual.
    let (mut k, _, out, acc, _) = base_kernel("bad_scale");
    let res = k.buffer("res", ScalarType::F32, Access::ReadWrite);
    let scale_f64 = k.scalar("scale_f64", ScalarType::F64);
    k.frag_store_epilogue(
        acc,
        out.at(lit_u32(0)),
        lit_u32(8),
        FragEpilogue::ScaledResidual {
            residual: res.at(lit_u32(0)),
            scale: scale_f64,
        },
    );
    assert_not_implemented(k, "f64 scale in ScaledResidual");

    // Private bias in PairedSwiGLU.
    let (mut k, _, out, acc, _) = base_kernel("bad_priv_bias");
    let gate = k.frag_fill(SPEC, lit_f32(1.0));
    let priv_buf = k.private("priv_bias", ScalarType::F32, Size::lit(8));
    k.frag_store_epilogue(
        acc,
        out.at(lit_u32(0)),
        lit_u32(8),
        FragEpilogue::PairedSwiGLU {
            gate,
            bias_a: Some(priv_buf.at(lit_u32(0))),
            bias_b: None,
        },
    );
    assert_not_implemented(k, "private bias in PairedSwiGLU");

    // Operand fragment passed as gate in PairedGlu.
    let (mut k, _, out, acc, op_a) = base_kernel("bad_gate");
    k.frag_store_epilogue(
        acc,
        out.at(lit_u32(0)),
        lit_u32(8),
        FragEpilogue::PairedGlu {
            gate: op_a,
            bias_a: None,
            bias_b: None,
        },
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    let error = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect_err("operand fragment gate must refuse");
    match error {
        PrintError::NotImplemented {
            printer,
            feature,
            class,
            ..
        } => {
            assert_eq!(printer, "ptx");
            assert_eq!(class, RefusalClass::Internal);
            assert!(feature.contains("gate"), "{feature}");
        }
        other => panic!("expected Internal NotImplemented, got {other}"),
    }
}

#[test]
fn bf16_fragments_use_exact_mixed_input_mma() {
    let target = Target::nvptx_sm80();
    let spec = FragmentSpec {
        elem: ScalarType::Bf16,
        shape: FragShape { m: 16, n: 8, k: 16 },
    };
    let mut k = KernelBuilder::new("bf16_frag");
    let input = k.buffer("input", ScalarType::Bf16, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.frag_fill(spec, lit_f32(0.0));
    let a = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(16), false);
    let b = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), true);
    k.tile_mma(spec, a, b, acc);
    k.frag_store(acc, out.at(lit_u32(0)), lit_u32(8));
    let mut p = ProgramBuilder::new("bf16", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    let text = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints")
        .artifact
        .text()
        .unwrap()
        .to_owned();
    assert!(
        text.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
        "{text}"
    );
    assert_eq!(text.matches("ld.global.b16 ").count(), 12, "{text}");
    assert_eq!(text.matches("mov.b32 ").count(), 6, "{text}");
    assert!(!text.contains("tf32"), "{text}");
    assert!(!text.contains("st.global.b16"), "{text}");
}

#[test]
fn bf16_product_recipe_prints_mma_without_widened_buffers() {
    use radix_kir::{Determinism, Param};
    use radix_kir_lower::product::{ProductSpec, RightLayout, build_mixed_classes};
    let target = Target::nvptx_sm80();
    let mut spec = ProductSpec {
        name: "product".into(),
        left: ("a".into(), ScalarType::Bf16),
        right: ("b".into(), ScalarType::Bf16),
        output: ("c".into(), ScalarType::F32),
        m: Size::lit(32),
        k: Size::lit(32),
        n: Size::lit(16),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism: Determinism::Bounded,
        gemm_extents: None,
        scaled: None,
        bias: None,
    };
    for layout in [RightLayout::RowMajor, RightLayout::OutIn] {
        spec.layout = layout;
        let programs = build_mixed_classes(&spec, &target, KernelTier::Default).unwrap();
        assert_eq!(programs.len(), 1);
        let program = &programs[0];
        let kernel = program.stages[0].kernel().unwrap();
        let buffers: Vec<_> = kernel
            .params
            .iter()
            .filter_map(|param| match param {
                Param::Buffer { name, elem, .. } => Some((name.as_str(), elem.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            buffers,
            [
                ("a", ScalarType::Bf16.into()),
                ("b", ScalarType::Bf16.into()),
                ("c", ScalarType::F32.into())
            ]
        );
        let text = PtxPrinter::nvptx()
            .print(program, &target)
            .unwrap()
            .artifact
            .text()
            .unwrap()
            .to_owned();
        assert!(
            text.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
            "{text}"
        );
        assert!(!text.contains("tf32"), "{text}");
        assert!(!text.contains(".shared"), "{text}");
    }
    spec.k = Size::lit(31);
    let fallback = build_mixed_classes(&spec, &target, KernelTier::Default).unwrap();
    for program in fallback {
        let text = PtxPrinter::nvptx()
            .print(&program, &target)
            .unwrap()
            .artifact
            .text()
            .unwrap()
            .to_owned();
        assert!(!text.contains(".bf16.bf16."), "{text}");
    }
}

#[test]
fn bias_epilogue_uses_output_columns() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("bias_frag");
    let bias = k.buffer("bias", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.frag_fill(SPEC, lit_f32(1.0));
    let a = k.frag_load(SPEC, bias.at(lit_u32(0)), lit_u32(8), false);
    let b = k.frag_load(SPEC, bias.at(lit_u32(0)), lit_u32(8), false);
    k.tile_mma(SPEC, a, b, acc);
    k.frag_store_epilogue(
        acc,
        out.at(lit_u32(0)),
        lit_u32(8),
        FragEpilogue::Bias {
            place: bias.at(lit_u32(3)),
        },
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    let artifact = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .unwrap()
        .artifact;
    let text = artifact.text().unwrap();
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    let even = lines
        .iter()
        .rfind(|l| l.starts_with("shl.b32 "))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let odd = lines
        .iter()
        .find(|l| l.starts_with("add.u32 ") && l.contains(&format!(", {even}, 1;")))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let loads: Vec<_> = lines
        .iter()
        .enumerate()
        .filter(|(pos, l)| {
            *pos > lines
                .iter()
                .rposition(|line| line.starts_with("shl.b32 "))
                .unwrap()
                && l.starts_with("ld.global.f32 ")
        })
        .collect();
    assert_eq!(loads.len(), 4, "{text}");
    for (i, (pos, load)) in loads.iter().enumerate() {
        let address = load
            .split('[')
            .nth(1)
            .unwrap()
            .trim_end_matches("]; ")
            .trim_end_matches("];");
        let addr_line = lines[..*pos]
            .iter()
            .rev()
            .find(|l| l.starts_with(&format!("mad.wide.u32 {address},")))
            .unwrap();
        let col = if i % 2 == 0 { even } else { odd };
        assert!(addr_line.contains(&format!(", {col}, 4,")), "{text}");
        assert!(lines[*pos + 1].starts_with("add.f32 "), "{text}");
    }
}

fn spec_for_tier(tier: KernelTier) -> FragmentSpec {
    if tier == KernelTier::Relaxed {
        SPEC
    } else {
        FragmentSpec {
            elem: ScalarType::F16,
            shape: FragShape { m: 16, n: 8, k: 16 },
        }
    }
}

fn print_epilogue(
    name: &str,
    tier: KernelTier,
    determinism: Determinism,
    build: impl FnOnce(
        &mut KernelBuilder,
        FragmentSpec,
        FragId,
        radix_kir::build::BufferRef,
        radix_kir::build::BufferRef,
    ) -> FragEpilogue,
) -> String {
    let target = Target::nvptx_sm80();
    let spec = spec_for_tier(tier);
    let mut k = KernelBuilder::new(name);
    let input = k.buffer("in", spec.elem, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.frag_fill(spec, lit_f32(1.0));
    let pitch = lit_u32(u32::from(spec.shape.k));
    let a = k.frag_load(spec, input.at(lit_u32(0)), pitch.clone(), false);
    let b = k.frag_load(spec, input.at(lit_u32(0)), pitch, false);
    k.tile_mma(spec, a, b, acc);
    let epilogue = build(&mut k, spec, acc, input, out.clone());
    k.frag_store_epilogue(acc, out.at(lit_u32(0)), lit_u32(8), epilogue);
    let mut p = ProgramBuilder::new("t", &target, tier);
    p.determinism(determinism);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect("prints")
        .artifact
        .text()
        .expect("text")
        .to_owned()
}

fn store_section(text: &str) -> Vec<&str> {
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    let start = lines
        .iter()
        .rposition(|l| l.starts_with("shl.b32 "))
        .expect("even column shift");
    lines[start..].to_vec()
}

#[test]
fn silu_epilogue_follows_math_tier() {
    let relaxed = print_epilogue(
        "silu_r",
        KernelTier::Relaxed,
        Determinism::Bounded,
        |_, _, _, _, _| FragEpilogue::Silu,
    );
    assert_eq!(relaxed.matches("neg.f32 ").count(), 4, "{relaxed}");
    assert_eq!(
        relaxed.matches("ex2.approx.ftz.f32 ").count(),
        4,
        "{relaxed}"
    );
    assert_eq!(relaxed.matches("add.ftz.f32 ").count(), 4, "{relaxed}");
    assert_eq!(
        relaxed.matches("div.approx.ftz.f32 ").count(),
        4,
        "{relaxed}"
    );
    assert_eq!(relaxed.matches("st.global.f32 ").count(), 4, "{relaxed}");
    assert!(relaxed.contains("0f3F800000;"), "{relaxed}");

    let default = print_epilogue(
        "silu_d",
        KernelTier::Default,
        Determinism::Bounded,
        |_, _, _, _, _| FragEpilogue::Silu,
    );
    assert!(!default.contains("ex2.approx"), "{default}");
    assert_eq!(default.matches("div.rn.f32 ").count(), 4, "{default}");
    assert_eq!(default.matches("add.f32 ").count(), 4, "{default}");
    assert_eq!(default.matches("st.global.f32 ").count(), 4, "{default}");

    let unsafe_tier = print_epilogue(
        "silu_u",
        KernelTier::Unsafe,
        Determinism::Bounded,
        |_, _, _, _, _| FragEpilogue::Silu,
    );
    assert_eq!(
        unsafe_tier.matches("ex2.approx.ftz.f32 ").count(),
        4,
        "{unsafe_tier}"
    );
    assert_eq!(
        unsafe_tier.matches("div.approx.ftz.f32 ").count(),
        4,
        "{unsafe_tier}"
    );
    assert_eq!(
        unsafe_tier.matches("add.ftz.f32 ").count(),
        4,
        "{unsafe_tier}"
    );
    assert_eq!(
        unsafe_tier.matches("st.global.f32 ").count(),
        4,
        "{unsafe_tier}"
    );
}

#[test]
fn bias_silu_epilogue_adds_column_bias_before_silu() {
    let relaxed = print_epilogue(
        "bias_silu_r",
        KernelTier::Relaxed,
        Determinism::Bounded,
        |k, _, _, _, _| {
            let bias = k.buffer("bias", ScalarType::F32, Access::Read);
            FragEpilogue::BiasSilu {
                place: bias.at(lit_u32(2)),
            }
        },
    );
    let tail = store_section(&relaxed);
    let even = tail[0]
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let odd = tail
        .iter()
        .find(|l| l.starts_with("add.u32 ") && l.contains(&format!(", {even}, 1;")))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let loads: Vec<_> = tail
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("ld.global.f32 "))
        .collect();
    assert_eq!(loads.len(), 4, "{relaxed}");
    for (i, (pos, load)) in loads.iter().enumerate() {
        let addr = load.split('[').nth(1).unwrap().trim_end_matches("];");
        let addr_line = tail[..*pos]
            .iter()
            .rev()
            .find(|l| l.starts_with(&format!("mad.wide.u32 {addr},")))
            .unwrap();
        let col = if i % 2 == 0 { even } else { odd };
        assert!(addr_line.contains(&format!(", {col}, 4,")), "{relaxed}");
        assert!(tail[*pos + 1].starts_with("add.ftz.f32 "), "{relaxed}");
        assert!(tail[*pos + 2].starts_with("neg.f32 "), "{relaxed}");
    }
    assert_eq!(
        relaxed.matches("ex2.approx.ftz.f32 ").count(),
        4,
        "{relaxed}"
    );
    assert_eq!(
        relaxed.matches("div.approx.ftz.f32 ").count(),
        4,
        "{relaxed}"
    );

    let default = print_epilogue(
        "bias_silu_d",
        KernelTier::Default,
        Determinism::Bounded,
        |k, _, _, _, _| {
            let bias = k.buffer("bias", ScalarType::F32, Access::Read);
            FragEpilogue::BiasSilu {
                place: bias.at(lit_u32(2)),
            }
        },
    );
    assert!(!default.contains("ex2.approx"), "{default}");
    assert_eq!(default.matches("div.rn.f32 ").count(), 4, "{default}");
    assert_eq!(default.matches("st.global.f32 ").count(), 4, "{default}");
}

#[test]
fn scaled_residual_epilogue_updates_residual_in_place() {
    let text = print_epilogue(
        "scaled_res",
        KernelTier::Default,
        Determinism::Bounded,
        |k, _, _, _, _| {
            let residual = k.buffer("res", ScalarType::F32, Access::ReadWrite);
            let scale = k.scalar("scale", ScalarType::F32);
            FragEpilogue::ScaledResidual {
                residual: residual.at(lit_u32(0)),
                scale,
            }
        },
    );
    let tail = store_section(&text);
    let loads: Vec<_> = tail
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("ld.global.f32 "))
        .collect();
    let stores: Vec<_> = tail
        .iter()
        .enumerate()
        .filter(|(_, l)| l.starts_with("st.global.f32 "))
        .collect();
    assert_eq!(loads.len(), 4, "{text}");
    assert_eq!(stores.len(), 4, "{text}");
    let res_ptr = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("ld.param.u64 ") && l.contains("[kir_scaled_res_p2]"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let res_global = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("cvta.to.global.u64 ") && l.ends_with(&format!(", {res_ptr};")))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let res_base = tail
        .iter()
        .find(|l| l.starts_with("mad.wide.u32 ") && l.ends_with(&format!(", {res_global};")))
        .expect("residual place base")
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let out_ptr = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("ld.param.u64 ") && l.contains("[kir_scaled_res_p1]"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    let out_global = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("cvta.to.global.u64 ") && l.ends_with(&format!(", {out_ptr};")))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .trim_end_matches(',');
    for ((lpos, load), (spos, store)) in loads.iter().zip(stores.iter()) {
        let laddr = load.split('[').nth(1).unwrap().split(']').next().unwrap();
        let saddr = store.split('[').nth(1).unwrap().split(']').next().unwrap();
        assert_eq!(laddr, saddr, "RMW must load and store same address: {text}");
        let addr_line = tail[..*lpos]
            .iter()
            .rev()
            .find(|l| l.starts_with(&format!("mad.wide.u32 {laddr},")))
            .unwrap();
        assert!(
            addr_line.ends_with(&format!(", {res_base};")),
            "RMW must address residual buffer: {text}"
        );
        assert_eq!(*spos, lpos + 3, "{text}");
        assert!(tail[lpos + 1].starts_with("mul.f32 "), "{text}");
        assert!(tail[lpos + 2].starts_with("add.f32 "), "{text}");
    }
    assert!(
        !tail.iter().any(|l| l.contains(out_global)),
        "out buffer must not be accessed in ScaledResidual: {text}"
    );
}

#[test]
fn paired_swiglu_and_glu_epilogues_handle_optional_biases_and_gates() {
    for is_swiglu in [true, false] {
        for (with_a, with_b) in [(false, false), (true, false), (false, true), (true, true)] {
            let text = print_epilogue(
                "paired",
                KernelTier::Relaxed,
                Determinism::Bounded,
                |k, spec, _, input, _| {
                    let gate = k.frag_fill(spec, lit_f32(2.0));
                    let a = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
                    let b = k.frag_load(spec, input.at(lit_u32(0)), lit_u32(8), false);
                    k.tile_mma(spec, a, b, gate);
                    let bias_a = with_a.then(|| {
                        let ba = k.buffer("bias_a", ScalarType::F32, Access::Read);
                        ba.at(lit_u32(1))
                    });
                    let bias_b = with_b.then(|| {
                        let bb = k.buffer("bias_b", ScalarType::F32, Access::Read);
                        bb.at(lit_u32(3))
                    });
                    if is_swiglu {
                        FragEpilogue::PairedSwiGLU {
                            gate,
                            bias_a,
                            bias_b,
                        }
                    } else {
                        FragEpilogue::PairedGlu {
                            gate,
                            bias_a,
                            bias_b,
                        }
                    }
                },
            );
            let tail = store_section(&text);
            let expected_bias_loads = (usize::from(with_a) + usize::from(with_b)) * 4;
            let actual_bias_loads = tail
                .iter()
                .filter(|l| l.starts_with("ld.global.f32 "))
                .count();
            assert_eq!(actual_bias_loads, expected_bias_loads, "{text}");
            let even = tail[0]
                .split_whitespace()
                .nth(1)
                .unwrap()
                .trim_end_matches(',');
            let odd = tail
                .iter()
                .find(|l| l.starts_with("add.u32 ") && l.contains(&format!(", {even}, 1;")))
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .trim_end_matches(',');
            for (pos, load) in tail
                .iter()
                .enumerate()
                .filter(|(_, l)| l.starts_with("ld.global.f32 "))
            {
                let addr = load.split('[').nth(1).unwrap().trim_end_matches("];");
                let addr_line = tail[..pos]
                    .iter()
                    .rev()
                    .find(|l| l.starts_with(&format!("mad.wide.u32 {addr},")))
                    .unwrap();
                assert!(
                    addr_line.contains(&format!(", {even}, 4,"))
                        || addr_line.contains(&format!(", {odd}, 4,")),
                    "bias load must use output column index: {text}"
                );
            }
            assert_eq!(text.matches("ex2.approx.ftz.f32 ").count(), 4, "{text}");
            assert_eq!(text.matches("div.approx.ftz.f32 ").count(), 4, "{text}");
            assert_eq!(text.matches("st.global.f32 ").count(), 4, "{text}");
            assert_eq!(
                tail.iter()
                    .filter(|l| l.starts_with("mul.ftz.f32 "))
                    .count(),
                8,
                "{text}"
            );
            for line in tail.iter().filter(|l| l.starts_with("div.approx.ftz.f32 ")) {
                if is_swiglu {
                    assert!(!line.contains(", 0f3F800000,"), "{text}");
                } else {
                    assert!(line.contains(", 0f3F800000,"), "{text}");
                }
            }
        }
    }

    let glu_default = print_epilogue(
        "glu_def",
        KernelTier::Default,
        Determinism::Bounded,
        |k, spec, _, input, _| {
            let gate = k.frag_fill(spec, lit_f32(2.0));
            let pitch = lit_u32(u32::from(spec.shape.k));
            let a = k.frag_load(spec, input.at(lit_u32(0)), pitch.clone(), false);
            let b = k.frag_load(spec, input.at(lit_u32(0)), pitch, false);
            k.tile_mma(spec, a, b, gate);
            FragEpilogue::PairedGlu {
                gate,
                bias_a: None,
                bias_b: None,
            }
        },
    );
    assert!(!glu_default.contains("ex2.approx"), "{glu_default}");
    assert_eq!(
        glu_default.matches("div.rn.f32 ").count(),
        4,
        "{glu_default}"
    );
    assert_eq!(
        glu_default.matches("st.global.f32 ").count(),
        4,
        "{glu_default}"
    );
}
