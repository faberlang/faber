//! Print every recipe program and check the text.

use crate::common::lint::lint;
use crate::common::recipes::{self, Labelled, nvptx};
use faber_emit_cuda::PtxPrinter;
use radix_kir::printer::{PrintError, Printer};
use radix_kir::validate;

fn print(case: &Labelled) -> radix_kir::printer::Printed {
    PtxPrinter::nvptx()
        .print(&case.program, &nvptx())
        .unwrap_or_else(|e| panic!("{} / {}: {e}", case.recipe, case.label))
}

#[test]
fn every_recipe_prints_and_lints() {
    let mut printed = 0;
    for case in recipes::all() {
        validate(&case.program, &nvptx()).unwrap_or_else(|e| panic!("{}: {e:?}", case.label));
        let out = print(&case);
        let text = out.artifact.text().expect("text");
        lint(text).unwrap_or_else(|e| panic!("{} / {}: {e}\n{text}", case.recipe, case.label));
        assert_eq!(out.stages.len(), case.program.stages.len());
        for (stage, source) in out.stages.iter().zip(&case.program.stages) {
            assert_eq!(stage.launch, source.launch);
        }
        printed += 1;
    }
    assert!(printed > 100, "only {printed} programs printed");
}

#[test]
fn unprinted_recipe_constructs_are_refused_by_name() {
    // A guard that the covered set is the whole recipe set this pass names:
    // none of these recipes is skipped silently.
    let all = recipes::all();
    for recipe in ["row statistics", "gemv", "products", "grid reduce", "scans"] {
        assert!(
            all.iter().any(|c| c.recipe == recipe),
            "no {recipe} programs were built"
        );
    }
    let error = PtxPrinter::nvptx()
        .print(&all[0].program, &radix_kir::Target::metal())
        .unwrap_err();
    assert!(
        matches!(error, PrintError::NotImplemented { .. }),
        "{error}"
    );
}

/// A bool cell is a byte: a bool buffer element loads as a byte compared with
/// zero (any nonzero byte is true) and stores as a byte holding 0 or 1.
#[test]
fn a_bool_buffer_element_is_a_byte() {
    use radix_kir::build::expr::{not, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, KernelTier, Launch, ScalarType, Size};
    let target = nvptx();
    let mut kernel = KernelBuilder::new("flip");
    let flags = kernel.buffer("flags", ScalarType::Bool, Access::Read);
    let out = kernel.buffer("out", ScalarType::Bool, Access::Write);
    kernel.store(out.at(thread_x()), not(flags.load(thread_x())));
    let mut program = ProgramBuilder::new("flip", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let text = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("a bool buffer prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    for needle in [
        "ld.global.u8 ",
        "setp.ne.u32 ",
        "selp.u32 ",
        "st.global.u8 ",
    ] {
        assert!(text.contains(needle), "no `{needle}`:\n{text}");
    }
    assert!(
        !text.contains(".pred ["),
        "a predicate was stored whole:\n{text}"
    );
}

/// A constants block is one aligned inline parameter: the window and each slab
/// origin are read there at their `radix_kir::ConstantsBlock` offsets.
#[test]
fn a_constants_block_reads_its_slots_at_their_offsets() {
    use radix_kir::build::expr::lit_u32;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::param::{ConstantSlot, Param};
    use radix_kir::{Access, KernelTier, Launch, ScalarType, Size};

    let target = nvptx();
    let mut kernel = KernelBuilder::new("constants");
    kernel.param(Param::Constants {
        name: "cfg".into(),
        slots: vec![
            ConstantSlot::Window("window".into()),
            ConstantSlot::SlabOrigin { buffer: "a".into() },
            ConstantSlot::SlabOrigin { buffer: "b".into() },
            ConstantSlot::SlabOrigin { buffer: "c".into() },
        ],
    });
    for name in ["a", "b", "c"] {
        kernel.buffer(name, ScalarType::U32, Access::Read);
    }
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    let vectors = [
        radix_kir::ir::Expr::RangeOf("window".into()),
        radix_kir::ir::Expr::SlabOriginOf("a".into()),
        radix_kir::ir::Expr::SlabOriginOf("b".into()),
        radix_kir::ir::Expr::SlabOriginOf("c".into()),
    ];
    for (index, vector) in vectors.into_iter().enumerate() {
        kernel.store(
            out.at(lit_u32(u32::try_from(index).expect("small index"))),
            radix_kir::build::expr::convert(
                radix_kir::ir::Expr::Extract {
                    vector: Box::new(vector),
                    lane: 0,
                },
                radix_kir::ScalarType::U32,
            ),
        );
    }
    let mut program = ProgramBuilder::new("constants", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let printed = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("a constants block prints");
    let text = printed.artifact.text().expect("text").to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        printed.stages[0]
            .bindings
            .iter()
            .any(|binding| matches!(binding.source, radix_kir::BindingSource::Constants(_))),
        "the block is not a constants binding"
    );
    assert!(
        text.contains(".param .align 8 .b8 kir_constants_p0_constants[56]"),
        "the block is not one 56-byte inline parameter:\n{text}"
    );
    assert!(
        !text.contains(".param .u64 kir_constants_p0"),
        "the block stayed a pointer parameter:\n{text}"
    );
    assert!(
        !text.contains("__radix_constants"),
        "the inline block kept the pointer marker:\n{text}"
    );
    for offset in [0, 4, 8, 16, 24, 32, 40, 48] {
        let load = if offset < 8 {
            "ld.param.u32 %r"
        } else {
            "ld.param.u64 %rd"
        };
        let at = format!("[kir_constants_p0_constants+{offset}];");
        assert!(
            text.lines()
                .any(|line| line.contains(load) && line.trim_end().ends_with(&at)),
            "no parameter load at offset {offset}:\n{text}"
        );
    }
}

/// A narrow integer scalar in the inline block keeps its storage width: the
/// `ld.param.s16` / `ld.param.u16` loads sign- or zero-extend into the 32-bit
/// register the body computes on, and never read a widened four-byte word.
#[test]
fn narrow_integer_block_scalars_load_at_their_storage_width() {
    use radix_kir::build::expr::{convert, lit_u32};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, KernelTier, Launch, ScalarType, Size, Type};

    let target = nvptx();
    let mut kernel = KernelBuilder::new("promote");
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    let a = kernel.scalar("a", Type::Scalar(ScalarType::I16));
    let b = kernel.scalar("b", Type::Scalar(ScalarType::U16));
    kernel.store(out.at(lit_u32(0)), convert(a, ScalarType::U32));
    kernel.store(out.at(lit_u32(1)), convert(b, ScalarType::U32));
    let mut program = ProgramBuilder::new("promote", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let text = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("narrow block scalars print")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains(".param .align 8 .b8 kir_promote_p1_constants[8]"),
        "the narrow scalars are not a 8-byte inline block:\n{text}"
    );
    assert!(
        text.contains("ld.param.s16 %r1, [kir_promote_p1_constants+0];"),
        "the i16 scalar is not a two-byte parameter load:\n{text}"
    );
    assert!(
        text.contains("ld.param.u16 %r2, [kir_promote_p1_constants+2];"),
        "the u16 scalar is not a two-byte parameter load:\n{text}"
    );
    assert!(
        !text.contains("ld.param.s32 %r1, [kir_promote_p1_constants+0];"),
        "the i16 scalar was loaded as a widened word:\n{text}"
    );
}

#[test]
fn a_constant_private_array_prints_in_const_space() {
    use radix_kir::build::expr::{lit_f32, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::ir::Constant;
    use radix_kir::{Access, KernelTier, Launch, ScalarType, Size};

    let target = nvptx();
    let mut kernel = KernelBuilder::new("lut");
    let lut = kernel.const_array(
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
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    let _ = lit_f32;
    kernel.store(out.at(thread_x()), lut.load(thread_x()));
    let mut program = ProgramBuilder::new("lut", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(8), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let text = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("const lut prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains(".const .align 4 .f32 kir_lut_c_e2m1[8] = {"),
        "{text}"
    );
    assert!(text.contains("ld.const.f32 "), "{text}");
}

#[test]
fn bool_scalar_launch_argument_prints_as_byte() {
    use radix_kir::build::expr::lit_u32;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Access, KernelTier, Launch, ScalarType, Size};
    let target = nvptx();
    let mut k = KernelBuilder::new("bool_scalar");
    let flag = k.scalar("flag", ScalarType::Bool);
    let out = k.buffer("out", ScalarType::Bool, Access::Write);
    k.store(out.at(lit_u32(0)), flag);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = PtxPrinter::nvptx().print(&p.build(), &target).unwrap();
    let text = printed.artifact.text().unwrap();
    assert!(text.contains("ld.param.u8"));
    assert!(text.contains("setp.ne.u32"));
}

/// A valid `SplitLanes` stage mirroring `emit_window_guard` prints both words
/// of its replay window into the PTX guard: word 0 (`+0`) offsets the lane and
/// word 1 (`+4`) feeds `setp.ge.u64` guarding `ret;`.
#[test]
fn a_split_lanes_window_guard_emits_both_first_and_end_words() {
    use radix_kir::build::expr::{self, add, convert, group_size_x, group_x, mul, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{
        Access, KernelTier, Launch, OwnedWrite, ScalarType, Size, StageSpan, WriteTarget,
    };

    let target = nvptx();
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

    let text = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("windowed SplitLanes program prints")
        .artifact
        .text()
        .expect("text")
        .to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));

    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let param_dest = |suffix: &str| {
        let line = lines
            .iter()
            .find(|line| line.starts_with("ld.param.u32 ") && line.ends_with(suffix))
            .unwrap_or_else(|| panic!("no parameter load ending in `{suffix}`:\n{text}"));
        line.split_whitespace()
            .nth(1)
            .unwrap_or("")
            .trim_end_matches(',')
            .to_owned()
    };
    let first_reg = param_dest("_constants+0];");
    let end_reg = param_dest("_constants+4];");
    assert_ne!(first_reg, end_reg, "{text}");

    let widened_to = |src: &str| {
        let line = lines
            .iter()
            .find(|line| line.starts_with("cvt.u64.u32 ") && line.ends_with(&format!(", {src};")))
            .unwrap_or_else(|| panic!("no cvt.u64.u32 from `{src}`:\n{text}"));
        line.split_whitespace()
            .nth(1)
            .unwrap_or("")
            .trim_end_matches(',')
            .to_owned()
    };
    let first64 = widened_to(&first_reg);
    let end64 = widened_to(&end_reg);

    let lane_line = lines
        .iter()
        .find(|line| {
            line.starts_with("add.u64 ")
                && (line.contains(&format!(", {first64}, "))
                    || line.ends_with(&format!(", {first64};")))
        })
        .unwrap_or_else(|| panic!("window first `{first64}` does not offset lane:\n{text}"));
    let lane_reg = lane_line
        .split_whitespace()
        .nth(1)
        .unwrap_or("")
        .trim_end_matches(',');

    let cmp_index = lines
        .iter()
        .position(|line| {
            line.starts_with("setp.ge.u64 ") && line.ends_with(&format!(", {lane_reg}, {end64};"))
        })
        .unwrap_or_else(|| {
            panic!("no setp.ge.u64 comparing `{lane_reg}` against `{end64}`:\n{text}")
        });
    let pred = lines[cmp_index]
        .split_whitespace()
        .nth(1)
        .unwrap_or("")
        .trim_end_matches(',');
    assert!(
        lines
            .get(cmp_index + 1)
            .is_some_and(|line| line.starts_with(&format!("@!{pred} bra "))),
        "guard predicate `{pred}` does not branch over return:\n{text}"
    );
    assert!(
        lines.get(cmp_index + 2).is_some_and(|line| *line == "ret;"),
        "guard branch does not immediately return:\n{text}"
    );
}
