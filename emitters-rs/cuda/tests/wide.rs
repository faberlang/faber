//! Wide loads bound to a variable: `let v = load(width 4)` and the lanes read
//! with `extract`, for the lane lowering's vectorized walks.

use crate::common::lint::lint;
use crate::common::recipes::nvptx;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::printer::{PrintError, Printer};
use radix_kir::types::AccessWidth;
use radix_kir::{Access, AlignFact, KernelTier, Launch, Program, ScalarType, Size, validate};

/// `out[tid] = lane 0 + lane 3` of a four-wide load of `x` at `tid * 4`.
fn program(scalar: ScalarType, align: AlignFact) -> Program {
    let target = nvptx();
    let mut kernel = KernelBuilder::new("wide");
    let x = kernel.buffer("x", scalar, Access::Read);
    let out = kernel.buffer("out", scalar, Access::Write);
    let tid = expr::thread_x();
    let at = expr::mul(tid.clone(), expr::lit_u32(4));
    let vector = kernel.bind(expr::load_wide(x.at(at), AccessWidth::W4, align));
    kernel.store(
        out.at(tid),
        expr::add(expr::extract(vector.clone(), 0), expr::extract(vector, 3)),
    );
    let mut program = ProgramBuilder::new("wide", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    program.build()
}

fn print(scalar: ScalarType, align: AlignFact) -> String {
    let program = program(scalar, align);
    validate(&program, &nvptx()).unwrap_or_else(|e| panic!("{e:?}"));
    let printed = PtxPrinter::nvptx()
        .print(&program, &nvptx())
        .unwrap_or_else(|e| panic!("{e}"));
    let text = printed.artifact.text().expect("text").to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    text
}

/// `out[tid * lanes ..] = the lanes of a wide load of `x``, with `align` the
/// destination's stated alignment; `shared` puts the destination elements in a
/// shared array instead of the `out` buffer.
fn store_program(
    scalar: ScalarType,
    width: AccessWidth,
    shared: bool,
    align: AlignFact,
) -> Program {
    let target = nvptx();
    let mut kernel = KernelBuilder::new("wide_store");
    let x = kernel.buffer("x", scalar, Access::Read);
    let out = kernel.buffer("out", scalar, Access::Write);
    let tid = expr::thread_x();
    let lanes = u32::from(width.lanes());
    let source = expr::mul(tid.clone(), expr::lit_u32(lanes));
    let vector = kernel.bind(expr::load_wide(x.at(source), width, AlignFact::Bytes(16)));
    let dest = expr::mul(tid, expr::lit_u32(lanes));
    if shared {
        let tile = kernel.shared("tile", scalar, Size::lit(64));
        kernel.store_aligned(
            tile.at(expr::index(dest)),
            vector,
            width,
            radix_kir::ir::StorePolicy::Plain,
            align,
        );
    } else {
        kernel.store_aligned(
            out.at(dest),
            vector,
            width,
            radix_kir::ir::StorePolicy::Plain,
            align,
        );
    }
    let mut program = ProgramBuilder::new("wide_store", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    program.build()
}

/// Validate, print, lint and return the text of `program`.
fn printed(program: &Program, target: &radix_kir::Target) -> String {
    validate(program, target).unwrap_or_else(|e| panic!("{e:?}"));
    let text = PtxPrinter::nvptx()
        .print(program, target)
        .unwrap_or_else(|e| panic!("{e}"))
        .artifact
        .text()
        .expect("text")
        .to_owned();
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    text
}

#[test]
fn a_proven_aligned_wide_load_is_one_vector_load_per_type() {
    let text = print(ScalarType::F32, AlignFact::Bytes(16));
    assert_eq!(text.matches("ld.global.v4.f32").count(), 1, "{text}");
    assert_eq!(text.matches("ld.global.f32").count(), 0, "{text}");
    let text = print(ScalarType::I32, AlignFact::Bytes(16));
    assert_eq!(text.matches("ld.global.v4.s32").count(), 1, "{text}");
    assert_eq!(text.matches("ld.global.s32").count(), 0, "{text}");
    for (scalar, align, expected, count) in [
        (ScalarType::I8, 4, "ld.global.v4.s8", 1),
        (ScalarType::I16, 8, "ld.global.v4.s16", 1),
        (ScalarType::U16, 8, "ld.global.v4.u16", 1),
        (ScalarType::I64, 32, "ld.global.v2.s64", 2),
        (ScalarType::U64, 32, "ld.global.v2.u64", 2),
        (ScalarType::F64, 32, "ld.global.v2.f64", 2),
    ] {
        let text = print(scalar, AlignFact::Bytes(align));
        assert_eq!(text.matches(expected).count(), count, "{scalar}: {text}");
    }
}

#[test]
fn a_wide_load_without_proven_alignment_is_one_element_load_per_lane() {
    let text = print(ScalarType::F32, AlignFact::Element);
    assert_eq!(text.matches("ld.global.f32").count(), 4, "{text}");
    assert!(!text.contains(".v4."), "{text}");
    let text = print(ScalarType::I32, AlignFact::Element);
    assert_eq!(text.matches("ld.global.s32").count(), 4, "{text}");
    assert!(!text.contains(".v4."), "{text}");
    for (scalar, expected) in [
        (ScalarType::I8, "ld.global.s8"),
        (ScalarType::I16, "ld.global.s16"),
        (ScalarType::U16, "ld.global.u16"),
        (ScalarType::I64, "ld.global.s64"),
        (ScalarType::U64, "ld.global.u64"),
        (ScalarType::F64, "ld.global.f64"),
    ] {
        let text = print(scalar, AlignFact::Element);
        assert_eq!(text.matches(expected).count(), 4, "{scalar}: {text}");
        assert!(
            !text.contains(".v4.") && !text.contains(".v2."),
            "{scalar}: {text}"
        );
    }
}

/// A wide store writes one vector store when the destination's stated
/// alignment covers the vector, and one element store per lane otherwise; a
/// wide store under a narrowing policy is refused by name.
#[test]
fn a_wide_store_is_one_element_store_per_lane_and_a_narrowing_policy_is_refused() {
    let target = nvptx();
    let program = |policy| {
        let mut kernel = KernelBuilder::new("wide_store");
        let x = kernel.buffer("x", ScalarType::F32, Access::Read);
        let out = kernel.buffer("out", ScalarType::F32, Access::Write);
        let tid = expr::thread_x();
        let source = expr::mul(tid.clone(), expr::lit_u32(4));
        let vector = kernel.bind(expr::load_wide(
            x.at(source),
            AccessWidth::W4,
            AlignFact::Bytes(16),
        ));
        let dest = expr::mul(tid, expr::lit_u32(4));
        kernel.store_with(out.at(dest), vector, AccessWidth::W4, policy);
        let mut program = ProgramBuilder::new("wide", &target, KernelTier::Default);
        program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
        program.build()
    };
    let text = printed(&program(radix_kir::ir::StorePolicy::Plain), &target);
    let stores: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("st.global.f32"))
        .collect();
    assert_eq!(stores.len(), 4, "{text}");
    assert!(!text.contains("st.global.v4"), "{text}");
    // Each operand is one bracket pair — `[%rdN]` or `[%rdN+offset]`, never
    // `[[` — and the address precedes the value, the way every other `st`
    // orders it. The lanes write the base, base+4, base+8 and base+12.
    let mut offsets: Vec<u32> = Vec::new();
    for store in &stores {
        assert!(!store.contains("[["), "{store}");
        let (operand, value) = store
            .strip_prefix("st.global.f32 ")
            .and_then(|rest| rest.strip_suffix(';'))
            .and_then(|rest| rest.split_once(','))
            .unwrap_or_else(|| panic!("bad store: {store}"));
        let value = value.trim();
        assert!(
            value.starts_with("%f") && value[2..].chars().all(|c| c.is_ascii_digit()),
            "{store}"
        );
        let (base, offset) = operand
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .and_then(|inner| match inner.split_once('+') {
                Some((base, off)) => off.parse::<u32>().ok().map(|off| (base, off)),
                None => Some((inner, 0)),
            })
            .unwrap_or_else(|| panic!("bad store operand: {store}"));
        assert!(base.starts_with("%rd"), "{store}");
        offsets.push(offset);
    }
    offsets.sort_unstable();
    assert_eq!(offsets, [0, 4, 8, 12], "{text}");
    let error = PtxPrinter::nvptx()
        .print(&program(radix_kir::ir::StorePolicy::Saturating), &target)
        .unwrap_err();
    assert!(
        matches!(
            &error,
            PrintError::NotImplemented { feature, .. }
                if feature == "a wide store under the saturating policy"
        ),
        "{error:?}"
    );
}

#[test]
fn a_vector_load_from_a_shared_array_reads_a_symbol_aligned_to_the_vector() {
    let target = nvptx();
    let mut kernel = KernelBuilder::new("wide_shared");
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    let tile = kernel.shared("tile", ScalarType::F32, Size::lit(64));
    let vector = kernel.bind(expr::load_wide(
        tile.at(expr::lit_u32(0)),
        AccessWidth::W4,
        AlignFact::Bytes(16),
    ));
    kernel.store(out.at(expr::thread_x()), expr::extract(vector, 1));
    let mut program = ProgramBuilder::new("wide", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap_or_else(|e| panic!("{e}"));
    let text = printed.artifact.text().expect("text");
    assert_eq!(text.matches("ld.shared.v4.f32").count(), 1, "{text}");
    assert!(text.contains(".shared .align 16 .b8"), "{text}");
}

/// A wide store whose destination states the vector's natural alignment is one
/// vector store of its element suffix and width: `st.global.v2.f32` and
/// `st.global.v4.f32` from the element's four lanes, `st.shared` from a shared
/// array. The address is one bracket pair and precedes the value.
#[test]
fn a_proven_aligned_wide_store_is_one_vector_store_per_type_and_space() {
    let cases = [
        (ScalarType::F32, AccessWidth::W4, false, "st.global.v4.f32"),
        (ScalarType::I32, AccessWidth::W4, false, "st.global.v4.s32"),
        (ScalarType::F32, AccessWidth::W2, false, "st.global.v2.f32"),
        (ScalarType::I32, AccessWidth::W2, false, "st.global.v2.s32"),
        (ScalarType::F32, AccessWidth::W4, true, "st.shared.v4.f32"),
        (ScalarType::F32, AccessWidth::W2, true, "st.shared.v2.f32"),
    ];
    for (scalar, width, shared, expected) in cases {
        let align = AlignFact::Bytes(if width == AccessWidth::W2 { 8 } else { 16 });
        let text = printed(&store_program(scalar, width, shared, align), &nvptx());
        assert_eq!(text.matches(expected).count(), 1, "{expected}\n{text}");
        let line = text
            .lines()
            .map(str::trim)
            .find(|line| line.starts_with(expected))
            .unwrap_or_else(|| panic!("no {expected}\n{text}"));
        assert!(!line.contains("[["), "{line}");
        let (operand, value) = line
            .strip_prefix(expected)
            .and_then(|rest| rest.strip_suffix(';'))
            .and_then(|rest| rest.split_once(','))
            .unwrap_or_else(|| panic!("bad store: {line}"));
        assert!(operand.trim().starts_with('['), "{line}");
        assert!(
            value.trim().starts_with('{') && value.trim().ends_with('}'),
            "{line}"
        );
        let lanes = expected
            .split('.')
            .nth(2)
            .and_then(|v| v.strip_prefix('v'))
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| panic!("bad vector width: {line}"));
        assert_eq!(value.matches('%').count(), lanes, "{line}");
    }
    for (width, alignment, expected) in [
        (AccessWidth::W2, 24, "st.global.v2.f32"),
        (AccessWidth::W4, 32, "st.global.v4.f32"),
    ] {
        let text = printed(
            &store_program(ScalarType::F32, width, false, AlignFact::Bytes(alignment)),
            &nvptx(),
        );
        assert_eq!(text.matches(expected).count(), 1, "{text}");
    }
}

/// The vector's natural alignment must divide the fact: 16 bytes for a `W4`
/// and 8 for a `W2`. Insufficient or incompatible facts keep element stores
/// at offsets `0, 4, 8, 12`.
#[test]
fn a_wide_store_below_the_vector_alignment_is_one_element_store_per_lane() {
    for (width, below, lanes, offsets) in [
        (AccessWidth::W4, AlignFact::Bytes(8), 4, [0, 4, 8, 12]),
        (AccessWidth::W4, AlignFact::Bytes(20), 4, [0, 4, 8, 12]),
        (AccessWidth::W2, AlignFact::Bytes(4), 2, [0, 4, 0, 0]),
        (AccessWidth::W2, AlignFact::Bytes(12), 2, [0, 4, 0, 0]),
        (AccessWidth::W2, AlignFact::Bytes(0), 2, [0, 4, 0, 0]),
    ] {
        let text = printed(
            &store_program(ScalarType::F32, width, false, below),
            &nvptx(),
        );
        assert!(
            !text.contains("st.global.v2.") && !text.contains("st.global.v4."),
            "{text}"
        );
        let stores: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|line| line.starts_with("st.global.f32"))
            .collect();
        assert_eq!(stores.len(), lanes, "{text}");
        let mut written = Vec::new();
        for store in &stores {
            let offset = store
                .split_once('+')
                .and_then(|(_, rest)| rest.split(']').next())
                .and_then(|offset| offset.parse::<u32>().ok())
                .unwrap_or(0);
            written.push(offset);
        }
        written.sort_unstable();
        assert_eq!(written, offsets[..lanes], "{text}");
    }
}

#[test]
fn shared_arrays_whose_names_sanitize_alike_get_distinct_symbols() {
    let target = nvptx();
    let mut kernel = KernelBuilder::new("clash");
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    let dotted = kernel.shared("tile.a", ScalarType::F32, Size::lit(8));
    let plain = kernel.shared("tile_a", ScalarType::F32, Size::lit(8));
    kernel.store(dotted.at(expr::lit_u32(0)), radix_kir::Expr::f32(1.0));
    kernel.store(plain.at(expr::lit_u32(0)), radix_kir::Expr::f32(2.0));
    kernel.store(
        out.at(expr::thread_x()),
        expr::add(dotted.load(expr::lit_u32(0)), plain.load(expr::lit_u32(0))),
    );
    let mut program = ProgramBuilder::new("clash", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .unwrap_or_else(|e| panic!("{e}"));
    let text = printed.artifact.text().expect("text");
    let symbols: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with(".shared "))
        .collect();
    assert_eq!(symbols.len(), 2, "{text}");
    assert_ne!(symbols[0], symbols[1], "{text}");
}

/// A 64-bit buffer index narrows to `mad.wide.u32` when the range facts prove
/// it is in `[0, u32::MAX]`; an unproven one keeps the 64-bit `mad.lo`.
#[test]
fn a_proven_u64_index_narrows_and_an_unproven_one_stays_wide() {
    let target = nvptx();
    let mut kernel = KernelBuilder::new("narrow_index");
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    let proven_u64 = expr::convert(expr::thread_x(), ScalarType::U64);
    kernel.store(out.at(proven_u64), expr::lit_f32(1.0));
    let unproven_u64 = kernel.scalar("n_u64", ScalarType::U64);
    kernel.store(out.at(unproven_u64), expr::lit_f32(2.0));
    let proven_i64 = expr::convert(expr::thread_x(), ScalarType::I64);
    kernel.store(out.at(proven_i64), expr::lit_f32(3.0));
    let unproven_i64 = kernel.scalar("n_i64", ScalarType::I64);
    kernel.store(out.at(unproven_i64), expr::lit_f32(4.0));
    let mut program = ProgramBuilder::new("narrow_index", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let text = printed(&program.build(), &target);
    assert_eq!(
        text.matches("cvt.u32.u64").count(),
        2,
        "missing a narrowing conversion:\n{text}"
    );
    assert_eq!(
        text.matches("mad.wide.u32").count(),
        2,
        "a proven index did not narrow:\n{text}"
    );
    assert!(
        text.contains("mad.lo.u64"),
        "unproven u64 index narrowed:\n{text}"
    );
    assert!(
        text.contains("mad.lo.s64"),
        "unproven i64 index narrowed:\n{text}"
    );
}
