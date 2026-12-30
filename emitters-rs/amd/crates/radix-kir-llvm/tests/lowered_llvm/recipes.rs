//! Recipe-level LLVM IR codegen assertions migrated from
//! `crates/radix-kir-lower` and `crates/mir-emit-harness`.
//!
//! Covers: attention, crux_entropia_int (+ ordered bindings & fused), crux_rows,
//! faults (binding order & lock ordering), gather, gemv (+ shared-input),
//! grid_reduce (float, d64, integer, arg, row-major, wide-integer refusal),
//! logsumexp, product (instruction selection MMA/MFMA/FMA & classes), quantized,
//! row_stats (+ zero dims & f64 NVPTX/AMDGCN), row_wide, scan (forward, reverse,
//! two-level, scan_forms), and stages (scratch & window ABI).

#![allow(
    clippy::cast_precision_loss,
    reason = "small test dimensions converted to f32 scale"
)]

use crate::{llvm_targets, print_llvm};
use radix_kir::build::expr::{
    add, eq, ge, group_size_x, group_x, index, lit_u32, lt, mul, select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::SlotOrder;
use radix_kir::ir::{Expr, StorePolicy};
use radix_kir::printer::{BindingSource, Printer};
use radix_kir::scan::{ScanOp, ScanOrder, ScanTotal};
use radix_kir::{
    Access, Determinism, FAULT_FATAL_BOUNDS, Feature, FoldOp, KernelTier, Launch, OwnedWrite,
    PrintError, Program, ScalarType, ScratchInit, Size, StageSpan, Target, WriteTarget, validate,
};
use radix_kir_llvm::LlvmPrinter;
use radix_kir_lower::attention::{
    self, AttentionOperand, AttentionScale, AttentionSpec, CursorSource,
};
use radix_kir_lower::crux_entropia_int::{
    self, IntegerCrossEntropyParam as IntCeParam, build_row_losses, build_row_statistics,
    build_validated_weights, build_vjp_bound,
};
use radix_kir_lower::crux_rows::{self, CruxRowsSpec};
use radix_kir_lower::gather::{self, GatherParam, GatherSpec};
use radix_kir_lower::gemv::{self, CrossLaneFold, GemvProduct, GemvSpec};
use radix_kir_lower::grid_reduce::{self, ArgCoords, GridCombine, GridReduceSpec, OutIndex};
use radix_kir_lower::kernel_plan::{ComputePrecision, PlanEpsilon};
use radix_kir_lower::lane::ReduceValue;
use radix_kir_lower::logsumexp;
use radix_kir_lower::product::{self, ProductSpec, RightLayout};
use radix_kir_lower::quantized::{self, QuantizedSpec};
use radix_kir_lower::row_stats::{self, Epsilon, RowClass, RowKind, RowParam, RowStatSpec};
use radix_kir_lower::row_wide;
use radix_kir_lower::scan::{self, BLOCK, ScanSpec};
use radix_mir::abi::PackedStorageLayout as Layout;

pub fn attention_specs(determinism: Determinism) -> Vec<AttentionSpec> {
    let mut out = Vec::new();
    for runtime in [false, true] {
        let dim = |value: u64, buffer: &str, axis: u8| {
            if runtime {
                Size::extent(buffer, axis)
            } else {
                Size::lit(value)
            }
        };
        for (kv_heads, q_per_kv, head_dim, rows, capacity, with_cursor) in [
            (2, 3, 64, 9, 9, false),
            (1, 2, 20, 6, 6, false),
            (2, 2, 64, 1, 16, true),
        ] {
            out.push(AttentionSpec {
                name: "attention".into(),
                q: AttentionOperand::new("q", ScalarType::F32),
                k: AttentionOperand::new("k", ScalarType::F32),
                v: AttentionOperand::new("v", ScalarType::F32),
                cursor: with_cursor.then(|| {
                    CursorSource::Buffer(AttentionOperand::new("cursor", ScalarType::U32))
                }),
                out: AttentionOperand::new("out", ScalarType::F32),
                kv_heads,
                q_per_kv,
                head_dim,
                scale: AttentionScale::Literal(1.0 / (head_dim as f32).sqrt()),
                query_rows: dim(rows, "q", 2),
                capacity: dim(capacity, "k", 1),
                determinism,
            });
        }
    }
    out
}

#[test]
fn attention_prints_llvm_for_nvptx_and_amdgcn() {
    for det in [Determinism::Bounded, Determinism::Deterministic] {
        for spec in attention_specs(det) {
            for (printer, target, _) in llvm_targets() {
                let p = attention::build(&spec, &target, KernelTier::Default).unwrap();
                let printed = print_llvm(&printer, &p, &target);
                assert!(printed.artifact.text().unwrap().contains("define "));
                assert_eq!(printed.stages[0].launch, p.stages[0].launch);
            }
        }
    }
}

#[test]
fn integer_cross_entropy_prints_llvm_and_preserves_ordered_bindings() {
    for (printer, target, _) in llvm_targets() {
        for weighted in [false, true] {
            let weights = build_validated_weights(2, weighted, &target).unwrap();
            print_llvm(&printer, &weights, &target);
        }
        for ty in [ScalarType::I32, ScalarType::U32] {
            let losses = build_row_losses(2, 3, ty, &target).unwrap();
            print_llvm(&printer, &losses, &target);
            let stats = build_row_statistics(2, 3, ty, &target).unwrap();
            print_llvm(&printer, &stats, &target);
            for weighted in [false, true] {
                let fwd = crux_entropia_int::build(2, 2, ty, weighted, &target).unwrap();
                print_llvm(&printer, &fwd, &target);
                let vjp = crux_entropia_int::build_vjp(2, 2, ty, weighted, &target).unwrap();
                print_llvm(&printer, &vjp, &target);
            }
        }

        // Ordered bindings + trailing FaultRecord (from crux_entropia_int_binding.rs).
        let params = [
            IntCeParam::Output("b9".into()),
            IntCeParam::Ids("b3".into()),
            IntCeParam::Upstream("b6".into()),
            IntCeParam::Logits("b2".into()),
            IntCeParam::Weights("b8".into()),
        ];
        let program = build_vjp_bound(2, 2, ScalarType::U32, &params, &target).unwrap();
        let printed = print_llvm(&printer, &program, &target);
        let bindings = &printed.stages[0].bindings;
        let actual: Vec<_> = bindings
            .iter()
            .filter_map(|binding| binding.param().map(|p| (binding.slot, p.name())))
            .collect();
        assert_eq!(
            actual,
            [(0, "b9"), (1, "b3"), (2, "b6"), (3, "b2"), (4, "b8")]
        );
        assert_eq!(bindings.last().unwrap().source, BindingSource::FaultRecord);
    }
}

#[test]
fn crux_rows_prints_llvm_for_nvptx_and_amdgcn() {
    let spec = CruxRowsSpec {
        name: "crux_rows".into(),
        logits: "logits".into(),
        targets: "targets".into(),
        scratch: "partials".into(),
        output: "output".into(),
        epsilon: PlanEpsilon::literal(1e-7, ComputePrecision::F32),
        determinism: Determinism::Bounded,
        tier: KernelTier::Default,
    };
    for (printer, target, _) in llvm_targets() {
        let p = crux_rows::build(&spec, 2, 257, &target).unwrap();
        print_llvm(&printer, &p, &target);
    }
}

pub fn guarded_store_fault(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("guarded_store", target, KernelTier::Default);
    let mut k = KernelBuilder::new("guarded_store");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let lane = index(add(mul(group_x(), group_size_x()), thread_x()));
    k.if_then(ge(lane.clone(), lit_u32(10)), |k| {
        k.fault(FAULT_FATAL_BOUNDS, Some(lane.clone()));
    });
    k.store(out.at(lane.clone()), index(mul(lane, lit_u32(2))));
    p.stage(k.finish(), Launch::linear(Size::lit(8), Size::lit(3)));
    p.build()
}

pub fn constant_store_fault(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("constant_store", target, KernelTier::Default);
    let mut k = KernelBuilder::new("constant_store");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.if_then(ge(lit_u32(12), lit_u32(4)), |k| {
        k.fault(FAULT_FATAL_BOUNDS, Some(lit_u32(12)));
    });
    k.store(out.at(lit_u32(12)), lit_u32(7));
    p.stage(k.finish(), Launch::linear(Size::lit(8), Size::lit(3)));
    p.build()
}

/// Migrated from `tests/faults.rs`.
#[test]
fn fault_record_binding_and_lock_ordering_on_llvm() {
    for (printer, target, _) in llvm_targets() {
        let printed = print_llvm(&printer, &guarded_store_fault(&target), &target);
        let bindings = &printed.stages[0].bindings;
        assert_eq!(bindings.last().unwrap().source, BindingSource::FaultRecord);
        let text = printed.artifact.text().unwrap();
        assert!(text.contains("%kir_fault"), "{text}");
        assert!(text.contains("cmpxchg"), "{text}");
        let at = |needle: &str| {
            text.find(needle)
                .unwrap_or_else(|| panic!("{needle}\n{text}"))
        };
        let lock = at("acquire monotonic");
        let detail = at("store atomic i64");
        let unlock = at("release, align 8");
        assert!(lock < detail && detail < unlock, "{text}");
        assert!(!text.contains("monotonic monotonic"), "{text}");
    }
}

/// Migrated from `src/gather_test.rs`.
#[test]
fn gather_prints_llvm_for_nvptx_and_amdgcn() {
    let spec = GatherSpec {
        name: "gather".into(),
        outer: Size::lit(1),
        table_rows: Size::lit(5),
        table_cols: Size::lit(3),
        id_count: Size::lit(2),
        params: vec![
            GatherParam::Table("b0".into(), ScalarType::F32),
            GatherParam::Ids("b1".into()),
            GatherParam::Output("b2".into(), ScalarType::F32),
        ],
        elem: ScalarType::F32,
        determinism: Determinism::Bounded,
    };
    for (printer, target, _) in llvm_targets() {
        for p in gather::build(&spec, &target, KernelTier::Default).unwrap() {
            print_llvm(&printer, &p, &target);
        }
    }
}

pub fn gemv_specs(order: CrossLaneFold) -> Vec<GemvSpec> {
    vec![
        GemvSpec {
            name: "gemv_single".into(),
            input: ("x".into(), ScalarType::F32),
            width: Size::lit(130),
            products: vec![GemvProduct {
                weight: ("w0".into(), ScalarType::F32),
                output: ("y0".into(), ScalarType::F32),
                rows: Size::lit(33),
            }],
            cross_lane: order,
            determinism: Determinism::Bounded,
            scaled: None,
        },
        GemvSpec {
            name: "gemv_qkv".into(),
            input: ("x".into(), ScalarType::F32),
            width: Size::lit(7),
            products: vec![
                GemvProduct {
                    weight: ("w0".into(), ScalarType::F32),
                    output: ("y0".into(), ScalarType::F32),
                    rows: Size::lit(10),
                },
                GemvProduct {
                    weight: ("w1".into(), ScalarType::F32),
                    output: ("y1".into(), ScalarType::F32),
                    rows: Size::lit(4),
                },
                GemvProduct {
                    weight: ("w2".into(), ScalarType::F32),
                    output: ("y2".into(), ScalarType::F32),
                    rows: Size::lit(4),
                },
            ],
            cross_lane: order,
            determinism: Determinism::Bounded,
            scaled: None,
        },
    ]
}

#[test]
fn gemv_and_shared_input_gemv_print_llvm_for_nvptx_and_amdgcn() {
    for order in [CrossLaneFold::Defined, CrossLaneFold::Target] {
        for spec in gemv_specs(order) {
            for (printer, target, _) in llvm_targets() {
                let p = gemv::build(&spec, &target, KernelTier::Default).unwrap();
                let printed = print_llvm(&printer, &p, &target);
                assert!(printed.artifact.text().unwrap().contains("define "));
                assert_eq!(printed.stages.len(), 1);
                assert_eq!(printed.stages[0].launch, p.stages[0].launch);
            }
        }
    }
}

pub fn grid_float_spec(
    op: FoldOp,
    determinism: Determinism,
    combine: GridCombine,
) -> GridReduceSpec {
    GridReduceSpec {
        virtual_domain: None,
        ordered: false,
        name: "grid".into(),
        op,
        elem: ScalarType::F32,
        value: ReduceValue::Number,
        term: None,
        group: None,
        group_captures: Vec::new(),
        group_empty: None,
        input: "x".into(),
        output: "out".into(),
        output_elem: ScalarType::F32,
        output_policy: StorePolicy::Plain,
        out_index: OutIndex::Const(1),
        arg_coords: ArgCoords::Flat,
        count: Size::Mul(
            Box::new(Size::extent("x", 0)),
            Box::new(Size::extent("x", 1)),
        ),
        determinism,
        combine,
    }
}

pub fn grid_int_spec(
    op: FoldOp,
    elem: ScalarType,
    output_elem: ScalarType,
    determinism: Determinism,
    combine: GridCombine,
) -> GridReduceSpec {
    let mut s = grid_float_spec(op, determinism, combine);
    s.elem = elem;
    s.output_elem = output_elem;
    s.output_policy = StorePolicy::Trapping;
    s
}

pub fn grid_int_arg_spec(
    op: FoldOp,
    elem: ScalarType,
    output_elem: ScalarType,
    combine: GridCombine,
) -> GridReduceSpec {
    let mut s = grid_float_spec(op, Determinism::Bounded, combine);
    s.elem = elem;
    s.output_elem = output_elem;
    s.output_policy = StorePolicy::Plain;
    s
}

#[test]
fn grid_reduce_float_int_arg_and_d64_print_llvm_for_nvptx_and_amdgcn() {
    let ops = [FoldOp::Sum, FoldOp::Product, FoldOp::Max, FoldOp::Min];
    for (printer, target, _) in llvm_targets() {
        for op in ops {
            for det in [Determinism::Bounded, Determinism::Deterministic] {
                let p = grid_reduce::build(
                    &grid_float_spec(op, det, GridCombine::TwoStage),
                    &target,
                    KernelTier::Default,
                )
                .unwrap();
                let printed = print_llvm(&printer, &p, &target);
                assert_eq!(printed.stages.len(), 2);
                assert_eq!(printed.scratch.len(), 1);
            }
            let single = grid_reduce::build(
                &grid_float_spec(op, Determinism::Bounded, GridCombine::LastWorkgroup),
                &target,
                KernelTier::Default,
            )
            .unwrap();
            let printed = print_llvm(&printer, &single, &target);
            assert_eq!(printed.stages.len(), 1);
            assert_eq!(printed.scratch.len(), 2);
        }

        // d64 sum: two word partials scratches over two stages.
        let mut d64 = grid_float_spec(FoldOp::Sum, Determinism::Bounded, GridCombine::TwoStage);
        d64.elem = ScalarType::I64;
        d64.output_elem = ScalarType::I64;
        d64.value = ReduceValue::D64;
        let p = grid_reduce::build(&d64, &target, KernelTier::Default).unwrap();
        let printed = print_llvm(&printer, &p, &target);
        assert_eq!(printed.stages.len(), 2);
        assert_eq!(printed.scratch.len(), 2);

        // Integer folds + integer arg folds.
        for (elem, output) in [
            (ScalarType::I32, ScalarType::I32),
            (ScalarType::U64, ScalarType::U64),
            (ScalarType::I8, ScalarType::I64),
        ] {
            for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
                let p = grid_reduce::build(
                    &grid_int_spec(FoldOp::Sum, elem, output, Determinism::Bounded, combine),
                    &target,
                    KernelTier::Default,
                )
                .unwrap();
                print_llvm(&printer, &p, &target);
            }
        }
        for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
            for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
                let p = grid_reduce::build(
                    &grid_int_arg_spec(op, ScalarType::I32, ScalarType::U32, combine),
                    &target,
                    KernelTier::Default,
                )
                .unwrap();
                print_llvm(&printer, &p, &target);
            }
            // Float arg reduction: either prints or refuses naming "arg".
            let mut arg = grid_float_spec(op, Determinism::Bounded, GridCombine::TwoStage);
            arg.output_elem = ScalarType::I32;
            let p = grid_reduce::build(&arg, &target, KernelTier::Default).unwrap();
            validate(&p, &target).unwrap();
            if let Err(error) = printer.print(&p, &target) {
                assert!(error.to_string().contains("arg"), "{}: {error}", target.id);
            }
            // Row-major coordinate arg reduction.
            let mut rm = arg;
            rm.arg_coords = ArgCoords::RowMajor { rank: 2 };
            let p = grid_reduce::build(&rm, &target, KernelTier::Default).unwrap();
            validate(&p, &target).unwrap();
            if let Err(error) = printer.print(&p, &target) {
                assert!(error.to_string().contains("arg"), "{}: {error}", target.id);
            }
        }
    }
}

/// Migrated from `src/reduce_tail_test.rs`: wide-integer-carrier refusal on LLVM.
#[test]
fn wide_integer_carrier_refused_by_llvm_printers() {
    for (printer, target, _) in llvm_targets() {
        let mut p = ProgramBuilder::new("wide_int", &target, KernelTier::Default);
        let mut k = KernelBuilder::new("wide_int");
        let src = k.buffer("src", ScalarType::I64, Access::Read);
        let dst = k.buffer("dst", ScalarType::I64, Access::Write);
        let x = k.bind(src.load(radix_kir::build::expr::lit_int(ScalarType::I64, 0)));
        let mid = add(x.clone(), x.clone());
        k.store(
            dst.at(radix_kir::build::expr::lit_int(ScalarType::I64, 0)),
            add(mid, x),
        );
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let program = p.build();
        match printer.print(&program, &target) {
            Err(PrintError::Refused { missing }) => assert!(
                missing
                    .missing
                    .iter()
                    .any(|req| req.feature == Feature::WideIntegerCarrier),
                "{}: {}",
                target.id,
                missing.render()
            ),
            other => panic!(
                "{}: expected WideIntegerCarrier refusal, got {other:?}",
                target.id
            ),
        }
    }
}

#[test]
fn logsumexp_prints_llvm_for_nvptx_and_amdgcn() {
    for (printer, target, _) in llvm_targets() {
        let p = logsumexp::build(2, 3, &target).unwrap();
        print_llvm(&printer, &p, &target);
        let strided = logsumexp::build_strided(2, 3, 4, &target).unwrap();
        print_llvm(&printer, &strided, &target);
        let vjp = logsumexp::build_vjp_strided(2, 3, 4, &target).unwrap();
        print_llvm(&printer, &vjp, &target);
    }
}

pub fn product_tile_spec() -> ProductSpec {
    ProductSpec {
        name: "product".into(),
        left: ("a".into(), ScalarType::F32),
        right: ("w".into(), ScalarType::F32),
        output: ("y".into(), ScalarType::F32),
        m: Size::lit(64),
        k: Size::lit(32),
        n: Size::lit(64),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism: Determinism::Bounded,
        gemm_extents: None,
        scaled: None,
        bias: None,
    }
}

/// Migrated from `tests/product.rs::the_llvm_printer_selects_the_instruction_from_the_target_row`.
#[test]
fn the_llvm_printer_selects_the_instruction_from_the_target_row() {
    let spec = product_tile_spec();
    let text = |printer: LlvmPrinter, target: Target, tier| {
        let program = product::build_tile(&spec, &target, tier).unwrap();
        print_llvm(&printer, &program, &target)
            .artifact
            .text()
            .unwrap()
            .to_owned()
    };
    let nvidia = |tier| text(LlvmPrinter::nvptx(), Target::nvptx_sm80(), tier);
    // Default-tier f32 on NVIDIA uses no tensor core.
    assert!(!nvidia(KernelTier::Default).contains("mma"));
    assert!(nvidia(KernelTier::Default).contains("llvm.fma.f32"));
    assert!(nvidia(KernelTier::Relaxed).contains("llvm.nvvm.mma.m16n8k8.row.col.tf32"));
    let amd = |tier| text(LlvmPrinter::amdgcn_gfx942(), Target::amdgcn_gfx942(), tier);
    assert!(amd(KernelTier::Default).contains("llvm.amdgcn.mfma.f32.16x16x4f32"));
    assert!(amd(KernelTier::Relaxed).contains("llvm.amdgcn.mfma.f32.16x16x8.xf32"));
}

#[test]
fn product_classes_print_llvm_at_both_tiers() {
    let specs = [
        product_tile_spec(),
        ProductSpec {
            m: Size::extent("a", 0),
            k: Size::extent("a", 1),
            n: Size::lit(64),
            layout: RightLayout::OutIn,
            ..product_tile_spec()
        },
    ];
    for spec in &specs {
        for tier in [KernelTier::Default, KernelTier::Relaxed] {
            for (printer, target, _) in llvm_targets() {
                for program in product::build_classes(spec, &target, tier).unwrap() {
                    let printed = print_llvm(&printer, &program, &target);
                    assert_eq!(printed.stages[0].launch, program.stages[0].launch);
                }
            }
        }
    }
}

pub const QUANT_LAYOUTS: [Layout; 7] = [
    Layout::Q8_0,
    Layout::Q5_0,
    Layout::Q4_K,
    Layout::Q5_K,
    Layout::Q6_K,
    Layout::F16,
    Layout::Bf16,
];

pub fn quantized_spec(layout: Layout, determinism: Determinism) -> QuantizedSpec {
    let (m, k, n) = match layout {
        Layout::F16 | Layout::Bf16 => (3, 70, 5),
        Layout::Q8_0 | Layout::Q5_0 => (3, 160, 5),
        _ => (3, 512, 5),
    };
    QuantizedSpec {
        name: "q".into(),
        layout,
        m,
        k,
        n,
        left: ("x".into(), ScalarType::F32),
        right: "w".into(),
        output: ("y".into(), ScalarType::F32),
        determinism,
    }
}

#[test]
fn quantized_layouts_print_llvm_and_bind_packed_weights() {
    for layout in QUANT_LAYOUTS {
        for (printer, target, _) in llvm_targets() {
            for det in [Determinism::Bounded, Determinism::Deterministic] {
                let p =
                    quantized::build(&quantized_spec(layout, det), &target, KernelTier::Default)
                        .unwrap();
                let printed = print_llvm(&printer, &p, &target);
                assert_eq!(printed.stages[0].launch, p.stages[0].launch);
                assert!(
                    printed.stages[0].bindings.iter().any(|b| matches!(
                        b.param(),
                        Some(radix_kir::BoundParam::Buffer {
                            name,
                            elem: radix_kir::ElemType::Packed(_),
                            ..
                        }) if name == "w"
                    )),
                    "{layout:?} on {}",
                    target.id
                );
            }
        }
    }
}

pub fn row_stat_spec(
    kind: &str,
    rows: u64,
    width: u64,
    runtime: bool,
    elem: ScalarType,
    determinism: Determinism,
) -> RowStatSpec {
    let mut params = vec![RowParam::Input("x".into(), elem)];
    let mut epsilon = None;
    let row_kind = match kind {
        "softmax" => RowKind::Softmax { mask: None },
        "causal" => RowKind::CausalSoftmax {
            matrix_rows: Size::lit(rows.clamp(1, 7)),
        },
        "rms" => {
            params.push(RowParam::Gamma("gamma".into(), elem));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::RmsNorm
        }
        "layer" => {
            params.push(RowParam::Gamma("gamma".into(), elem));
            params.push(RowParam::Beta("beta".into(), elem));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::LayerNorm {
                gamma: true,
                beta: true,
            }
        }
        other => panic!("unknown kind {other}"),
    };
    params.push(RowParam::Output("y".into(), elem));
    let dim = |value, axis| {
        if runtime {
            Size::extent("x", axis)
        } else {
            Size::lit(value)
        }
    };
    if runtime {
        for axis in 0..2 {
            params.push(RowParam::Extent {
                buffer: "x".into(),
                axis,
            });
        }
    }
    RowStatSpec {
        name: kind.into(),
        kind: row_kind,
        params,
        rows: dim(rows, 0),
        width: dim(width, 1),
        epsilon,
        scale: None,
        determinism,
    }
}

#[test]
fn row_stats_and_row_wide_print_llvm_and_f64_is_nvptx_only() {
    for det in [Determinism::Bounded, Determinism::Deterministic] {
        for kind in ["softmax", "causal", "rms", "layer"] {
            for class in [RowClass::Narrow, RowClass::Standard] {
                let spec = row_stat_spec(kind, 5, 300, false, ScalarType::F32, det);
                for (printer, target, _) in llvm_targets() {
                    let p = row_stats::build(&spec, &target, KernelTier::Default, class).unwrap();
                    let printed = print_llvm(&printer, &p, &target);
                    assert!(printed.artifact.text().unwrap().contains("define "));
                    assert_eq!(printed.stages[0].launch, p.stages[0].launch);
                }
            }
            let wide_spec = row_stat_spec(kind, 3, 2048, false, ScalarType::F32, det);
            for (printer, target, _) in llvm_targets() {
                let p = row_wide::build(&wide_spec, &target, KernelTier::Default).unwrap();
                print_llvm(&printer, &p, &target);
            }
        }
    }

    // Zero rows / zero width print cleanly on LLVM.
    for (rows, width) in [(0, 64), (3, 0), (0, 0)] {
        let spec = row_stat_spec(
            "softmax",
            rows,
            width,
            true,
            ScalarType::F32,
            Determinism::Bounded,
        );
        for (printer, target, _) in llvm_targets() {
            let p =
                row_stats::build(&spec, &target, KernelTier::Default, RowClass::Narrow).unwrap();
            print_llvm(&printer, &p, &target);
        }
    }

    // f64 prints `double` on NVPTX and is refused by name on AMDGCN.
    let f64_spec = row_stat_spec(
        "layer",
        5,
        300,
        false,
        ScalarType::F64,
        Determinism::Bounded,
    );
    let nvptx = Target::nvptx_sm80();
    let p_nv = row_stats::build(&f64_spec, &nvptx, KernelTier::Default, RowClass::Narrow).unwrap();
    let printed = print_llvm(&LlvmPrinter::nvptx(), &p_nv, &nvptx);
    assert!(printed.artifact.text().unwrap().contains("double"));

    let amdgcn = Target::amdgcn_gfx942();
    let p_amd =
        row_stats::build(&f64_spec, &amdgcn, KernelTier::Default, RowClass::Narrow).unwrap();
    let amd_refused = LlvmPrinter::amdgcn_gfx942()
        .print(&p_amd, &amdgcn)
        .unwrap_err();
    assert!(
        amd_refused
            .to_string()
            .contains("missing on amdgcn-gfx942: float64"),
        "{amd_refused}"
    );
}

pub fn scan_spec(
    op: ScanOp,
    total: ScanTotal,
    (source, carrier, output): (ScalarType, ScalarType, ScalarType),
    reverse: bool,
    order: ScanOrder,
    determinism: Determinism,
) -> ScanSpec {
    ScanSpec {
        name: "scan".into(),
        op,
        total,
        order,
        reverse,
        group: None,
        carrier,
        term_conversion: None,
        term: None,
        value: ReduceValue::Number,
        source: ("b0".into(), source, 1),
        output: ("b1".into(), output),
        determinism,
    }
}

#[test]
fn scan_forward_reverse_two_level_and_forms_print_llvm() {
    let blocked = ScanOrder::Blocked {
        block: Size::lit(BLOCK),
        carry_order: SlotOrder::Ascending,
    };
    let float = (ScalarType::F32, ScalarType::F32, ScalarType::F32);
    let int = (ScalarType::I32, ScalarType::I32, ScalarType::I32);
    let uint = (ScalarType::U32, ScalarType::U32, ScalarType::U32);
    let count = (ScalarType::Bool, ScalarType::I32, ScalarType::I32);
    let flags = (ScalarType::Bool, ScalarType::U32, ScalarType::Bool);

    for (printer, target, _) in llvm_targets() {
        for (op, total) in [
            (ScanOp::Sum, ScanTotal::Inclusive),
            (ScanOp::Sum, ScanTotal::Exclusive),
            (ScanOp::Product, ScanTotal::Inclusive),
            (ScanOp::Product, ScanTotal::Exclusive),
        ] {
            for reverse in [false, true] {
                let two_level = ScanOrder::TwoLevel {
                    block: Size::lit(2),
                    group: Size::lit(2),
                    carry_order: SlotOrder::Ascending,
                };
                for order in [blocked.clone(), two_level] {
                    let s = scan_spec(op, total, float, reverse, order, Determinism::Deterministic);
                    let p = scan::build(&s, &target, KernelTier::Default).unwrap();
                    let printed = print_llvm(&printer, &p, &target);
                    assert!(printed.artifact.text().unwrap().contains("define "));
                    assert_eq!(printed.stages.len(), 3);
                }
            }
        }
        // Scan forms (extremum, count, all, any).
        for (op, total, types) in [
            (ScanOp::Max, ScanTotal::Inclusive, float),
            (ScanOp::Min, ScanTotal::Inclusive, float),
            (ScanOp::Max, ScanTotal::Inclusive, int),
            (ScanOp::Min, ScanTotal::Inclusive, int),
            (ScanOp::Max, ScanTotal::Inclusive, uint),
            (ScanOp::Sum, ScanTotal::Inclusive, count),
            (ScanOp::Sum, ScanTotal::Exclusive, count),
            (ScanOp::Min, ScanTotal::Inclusive, flags),
            (ScanOp::Max, ScanTotal::Exclusive, flags),
        ] {
            let s = scan_spec(
                op,
                total,
                types,
                false,
                blocked.clone(),
                Determinism::Bounded,
            );
            let p = scan::build(&s, &target, KernelTier::Default).unwrap();
            let printed = print_llvm(&printer, &p, &target);
            assert!(printed.artifact.text().unwrap().contains("define "));
        }
    }
}

pub fn two_stage_scratch(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("staged_sum", target, KernelTier::Default);
    let partials = p.scratch("partials", ScalarType::U32, Size::lit(8), ScratchInit::Zero);
    let mut k = KernelBuilder::new("partials");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        let acc = k.var(ScalarType::U32, lit_u32(0));
        let group = group_x();
        k.for_range(lit_u32(0), lit_u32(64), Size::lit(1), |k, i| {
            let at = index(add(mul(group.clone(), lit_u32(64)), i));
            k.assign(acc, index(add(acc.get(), x.load(at))));
        });
        k.store(partials.at(group), acc.get());
    });
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(8)));
    let mut k = KernelBuilder::new("total");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let acc = k.var(ScalarType::U32, lit_u32(0));
    k.for_range(lit_u32(0), lit_u32(8), Size::lit(1), |k, g| {
        k.assign(acc, index(add(acc.get(), partials.load(g))));
    });
    k.store(out.at(lit_u32(0)), acc.get());
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

pub fn windowed_stage(target: &Target, count: u32) -> Program {
    let mut p = ProgramBuilder::new("windowed", target, KernelTier::Default);
    let mut k = KernelBuilder::new("windowed");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let window = k.range("window");
    let lane = |n| Expr::Extract {
        vector: Box::new(window.clone()),
        lane: n,
    };
    let unit = k.bind(index(add(lane(0), group_x())));
    let end = k.bind(select(lt(lane(1), lit_u32(count)), lane(1), lit_u32(count)));
    k.if_then(lt(unit.clone(), end), |k| {
        k.if_then(eq(thread_x(), lit_u32(0)), |k| {
            k.store(out.at(unit.clone()), index(mul(unit, lit_u32(2))));
        });
    });
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(32), Size::lit(u64::from(count))),
    );
    p.span(StageSpan::SplitWorkgroups {
        range: "window".into(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer("out".into()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(u64::from(count) * 4),
        }],
        reads: Vec::new(),
    });
    p.build()
}

/// Migrated from `tests/stages.rs`.
#[test]
fn scratch_and_window_abi_on_llvm() {
    for (printer, target, _) in llvm_targets() {
        let printed = print_llvm(&printer, &two_stage_scratch(&target), &target);
        assert!(printed.artifact.text().unwrap().contains("%x_partials"));
        let printed = print_llvm(&printer, &windowed_stage(&target, 9), &target);
        let text = printed.artifact.text().unwrap();
        assert!(text.contains("ptr addrspace(1) noundef %k_stage"), "{text}");
        assert!(
            text.contains("load <2 x i32>, ptr addrspace(1) %k_stage.0"),
            "{text}"
        );
    }
}
