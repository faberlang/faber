//! Fragments are registers: defining a fragment again, under a branch, writes
//! the registers its earlier definition made.

use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{lit_f32, lit_u32, lt, rem, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, Printer};
use radix_kir::{
    FragEpilogue, FragId, FragShape, FragmentSpec, KernelTier, Launch, ScalarType, Size, Stmt,
    Target,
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

/// A FragStore carrying an epilogue must refuse rather than emit a plain store.
#[test]
fn a_fragment_store_epilogue_is_refused_by_name() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("frag");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let acc = k.frag_fill(SPEC, lit_f32(0.0));
    let a = k.frag_load(SPEC, input.at(lit_u32(0)), lit_u32(8), false);
    let b = k.frag_load(SPEC, input.at(lit_u32(0)), lit_u32(8), false);
    k.tile_mma(SPEC, a, b, acc);
    k.frag_store_epilogue(acc, out.at(lit_u32(0)), lit_u32(8), FragEpilogue::Silu);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Relaxed);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(32)));
    let error = PtxPrinter::nvptx()
        .print(&p.build(), &target)
        .expect_err("epilogue store must refuse");
    match error {
        PrintError::NotImplemented {
            feature, printer, ..
        } => {
            assert_eq!(printer, "ptx");
            assert!(feature.contains("fragment store epilogue"), "{feature}");
        }
        other => panic!("expected NotImplemented, got {other}"),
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
