//! Every landed recipe the PTX printer covers, built with `radix-kir-lower`
//! for the `nvptx-sm80` target.

use radix_kir::fold::SlotOrder;
use radix_kir::scan::ScanOrder;
use radix_kir::scan::{ScanOp, ScanTotal};
use radix_kir::{Determinism, FoldOp, KernelTier, Program, ScalarType, Size, Target};
use radix_kir_lower::gemv::{self, CrossLaneFold, GemvProduct, GemvSpec};
use radix_kir_lower::grid_reduce::{self, GridCombine, GridReduceSpec};
use radix_kir_lower::lane::ReduceValue;
use radix_kir_lower::product::{self, ProductSpec, RightLayout};
use radix_kir_lower::row_stats::{self, Epsilon, RowClass, RowKind, RowParam, RowStatSpec};
use radix_kir_lower::scan::{self, ScanSpec};

pub const F32: ScalarType = ScalarType::F32;

/// One recipe program with a label that names it in a failure.
pub struct Labelled {
    pub recipe: &'static str,
    pub label: String,
    pub tier: KernelTier,
    pub program: Program,
}

pub fn nvptx() -> Target {
    Target::nvptx_sm80()
}

fn row_spec(kind: &str, runtime: bool, determinism: Determinism, elem: ScalarType) -> RowStatSpec {
    let (rows, width) = (33u64, 160u64);
    let dim = |value: u64, axis: u8| {
        if runtime {
            Size::extent("x", axis)
        } else {
            Size::lit(value)
        }
    };
    let mut params = vec![RowParam::Input("x".into(), elem)];
    let mut epsilon = None;
    let kind = match kind {
        "softmax" => RowKind::Softmax { mask: None },
        "masked" => {
            params.push(RowParam::Mask("mask".into(), F32));
            RowKind::Softmax {
                mask: Some(width * 2),
            }
        }
        "causal" => RowKind::CausalSoftmax {
            matrix_rows: if runtime {
                Size::extent("x", 2)
            } else {
                Size::lit(7)
            },
        },
        "rms" => {
            params.push(RowParam::Gamma("gamma".into(), F32));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::RmsNorm
        }
        "rms-dynamic" => {
            params.push(RowParam::Epsilon("eps".into(), F32));
            params.push(RowParam::Gamma("gamma".into(), F32));
            epsilon = Some(Epsilon::Dynamic);
            RowKind::RmsNorm
        }
        "layer" => {
            params.push(RowParam::Gamma("gamma".into(), F32));
            params.push(RowParam::Beta("beta".into(), F32));
            epsilon = Some(Epsilon::Literal(1e-5));
            RowKind::LayerNorm {
                gamma: true,
                beta: true,
            }
        }
        other => panic!("unknown kind {other}"),
    };
    params.push(RowParam::Output("y".into(), elem));
    if runtime {
        for axis in 0..2 {
            params.push(RowParam::Extent {
                buffer: "x".into(),
                axis,
            });
        }
        if matches!(kind, RowKind::CausalSoftmax { .. }) {
            params.push(RowParam::Extent {
                buffer: "x".into(),
                axis: 2,
            });
        }
    }
    RowStatSpec {
        name: "row_stats".into(),
        kind,
        params,
        rows: dim(rows, 0),
        width: dim(width, 1),
        epsilon,
        scale: None,
        determinism,
    }
}

/// Row statistics: every kind, every class the target admits, both
/// determinisms, literal and run-time extents, `f32` and `bf16` operands.
pub fn row_statistics() -> Vec<Labelled> {
    row_programs(&["rms", "rms-dynamic", "layer"])
}

/// The softmax kinds: their bodies call `exp`, which prints as the `exp`
/// expansion (or `ex2.approx` under `relaxed`).
pub fn softmax_statistics() -> Vec<Labelled> {
    row_programs(&["softmax", "masked", "causal"])
}

fn row_programs(kinds: &[&str]) -> Vec<Labelled> {
    let mut out = Vec::new();
    for determinism in [Determinism::Bounded, Determinism::Deterministic] {
        for kind in kinds.iter().copied() {
            for runtime in [false, true] {
                for elem in [F32, ScalarType::Bf16] {
                    let spec = row_spec(kind, runtime, determinism, elem);
                    let classes = row_stats::build_classes(&spec, &nvptx(), KernelTier::Default)
                        .unwrap_or_else(|e| panic!("{kind}: {e}"));
                    for (index, program) in classes.into_iter().enumerate() {
                        out.push(Labelled {
                            recipe: "row statistics",
                            label: format!(
                                "{kind} runtime={runtime} {elem} {determinism:?} class#{index}"
                            ),
                            tier: KernelTier::Default,
                            program,
                        });
                    }
                }
            }
        }
    }
    // The single classes, by name, so a regression names its class.
    let spec = row_spec(kinds[0], false, Determinism::Bounded, F32);
    for class in [RowClass::Narrow, RowClass::Standard] {
        out.push(Labelled {
            recipe: "row statistics",
            label: format!("{} {}", kinds[0], class.name()),
            tier: KernelTier::Default,
            program: row_stats::build(&spec, &nvptx(), KernelTier::Default, class).unwrap(),
        });
    }
    out
}

fn gemv_case(
    shapes: &[u64],
    width: u64,
    runtime: bool,
    elems: (ScalarType, ScalarType, ScalarType),
    order: CrossLaneFold,
    determinism: Determinism,
) -> GemvSpec {
    let (weight, input, output) = elems;
    GemvSpec {
        name: "gemv".into(),
        input: ("x".into(), input),
        width: if runtime {
            Size::extent("w0", 1)
        } else {
            Size::lit(width)
        },
        products: shapes
            .iter()
            .enumerate()
            .map(|(i, &rows)| GemvProduct {
                weight: (format!("w{i}"), weight),
                output: (format!("y{i}"), output),
                rows: if runtime {
                    Size::extent("w0", 0)
                } else {
                    Size::lit(rows)
                },
            })
            .collect(),
        cross_lane: order,
        determinism,
        scaled: None,
    }
}

/// GEMV: direct and shared-input, both cross-lane orders, both determinisms,
/// the `Dot` body (`f32`) and the scalar body (`bf16`), literal and run-time.
pub fn gemv() -> Vec<Labelled> {
    let mut out = Vec::new();
    for determinism in [Determinism::Bounded, Determinism::Deterministic] {
        for order in [CrossLaneFold::Defined, CrossLaneFold::Target] {
            // The validator refuses a hardware-ordered float sum in a
            // deterministic program; that pair is not a program.
            if order == CrossLaneFold::Target && determinism == Determinism::Deterministic {
                continue;
            }
            let cases = [
                (vec![9u64], 7u64, false, (F32, F32, F32)),
                (vec![33], 128, false, (F32, F32, F32)),
                (vec![257], 960, false, (F32, F32, F32)),
                (vec![33], 130, true, (F32, F32, F32)),
                (vec![9, 3, 20], 7, false, (F32, F32, F32)),
                (vec![16, 16], 64, false, (F32, F32, F32)),
                (vec![33], 130, false, (ScalarType::Bf16, F32, F32)),
                (vec![17], 64, false, (F32, F32, ScalarType::Bf16)),
            ];
            for (shapes, width, runtime, elems) in cases {
                let spec = gemv_case(&shapes, width, runtime, elems, order, determinism);
                out.push(Labelled {
                    recipe: "gemv",
                    label: format!(
                        "{shapes:?} k={width} runtime={runtime} {elems:?} {} {determinism:?}",
                        order.name()
                    ),
                    tier: KernelTier::Default,
                    program: gemv::build(&spec, &nvptx(), KernelTier::Default).unwrap(),
                });
            }
        }
    }
    out
}

fn product_case(
    (batch, right_batch, m, k, n): (u64, u64, u64, u64, u64),
    layout: RightLayout,
    determinism: Determinism,
) -> ProductSpec {
    ProductSpec {
        name: "product".into(),
        left: ("a".into(), F32),
        right: ("w".into(), F32),
        output: ("y".into(), F32),
        m: Size::lit(m),
        k: Size::lit(k),
        n: Size::lit(n),
        batch: Size::lit(batch),
        left_batch: Size::lit(batch),
        right_batch: Size::lit(right_batch),
        layout,
        determinism,
        gemm_extents: None,
        scaled: None,
        bias: None,
    }
}

/// Products: the plain `Fma` tile at the default tier, the `tf32` tile at
/// `relaxed`, and the one-row class.
pub fn products() -> Vec<Labelled> {
    let mut out = Vec::new();
    let shapes = [
        (1, 1, 32, 16, 16),
        (1, 1, 33, 20, 17),
        (1, 1, 5, 7, 3),
        (1, 1, 1, 64, 33),
        (3, 3, 9, 33, 18),
        (6, 2, 5, 24, 20),
    ];
    for tier in [KernelTier::Default, KernelTier::Relaxed] {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            for layout in [RightLayout::RowMajor, RightLayout::OutIn] {
                for shape in shapes {
                    let spec = product_case(shape, layout, determinism);
                    let Ok(classes) = product::build_classes(&spec, &nvptx(), tier) else {
                        continue;
                    };
                    for (index, program) in classes.into_iter().enumerate() {
                        out.push(Labelled {
                            recipe: "products",
                            label: format!(
                                "{shape:?} {layout:?} {determinism:?} {tier:?} class#{index}"
                            ),
                            tier,
                            program,
                        });
                    }
                }
            }
        }
    }
    out
}

/// Grid reduce: every operation, both combines, both determinisms.
pub fn grid_reduces() -> Vec<Labelled> {
    let mut out = Vec::new();
    for op in [FoldOp::Sum, FoldOp::Product, FoldOp::Max, FoldOp::Min] {
        for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                let spec = GridReduceSpec {
                    virtual_domain: None,
                    ordered: false,
                    name: "grid".into(),
                    op,
                    elem: F32,
                    value: ReduceValue::Number,
                    term: None,
                    group: None,
                    group_captures: Vec::new(),
                    group_empty: None,
                    input: "x".into(),
                    output: "out".into(),
                    output_elem: F32,
                    output_policy: radix_kir::ir::StorePolicy::Plain,
                    out_index: radix_kir_lower::grid_reduce::OutIndex::Const(1),
                    count: Size::Mul(
                        Box::new(Size::extent("x", 0)),
                        Box::new(Size::extent("x", 1)),
                    ),
                    arg_coords: radix_kir_lower::grid_reduce::ArgCoords::Flat,
                    determinism,
                    combine,
                };
                let Ok(program) = grid_reduce::build(&spec, &nvptx(), KernelTier::Default) else {
                    continue;
                };
                out.push(Labelled {
                    recipe: "grid reduce",
                    label: format!("{op:?} {combine:?} {determinism:?}"),
                    tier: KernelTier::Default,
                    program,
                });
                // Integer elements fold in 64 bits and land in a cell of any
                // width by its policy.
                for (elem, output) in [
                    (ScalarType::I32, ScalarType::I32),
                    (ScalarType::U64, ScalarType::U32),
                    (ScalarType::I64, ScalarType::I64),
                    (ScalarType::U32, ScalarType::U64),
                ] {
                    let integer = GridReduceSpec {
                        virtual_domain: None,
                        elem,
                        output_elem: output,
                        output_policy: radix_kir::ir::StorePolicy::Trapping,
                        ..spec.clone()
                    };
                    let program = grid_reduce::build(&integer, &nvptx(), KernelTier::Default)
                        .expect("an integer grid reduction builds");
                    out.push(Labelled {
                        recipe: "grid reduce",
                        label: format!("{op:?} {combine:?} {determinism:?} {elem:?} to {output:?}"),
                        tier: KernelTier::Default,
                        program,
                    });
                }
                // An integer arg reduction keeps the winning index beside the
                // widened value, in the same compute type.
                for (elem, output) in [
                    (ScalarType::I32, ScalarType::I32),
                    (ScalarType::U64, ScalarType::U32),
                    (ScalarType::I64, ScalarType::I32),
                    (ScalarType::I8, ScalarType::I32),
                ] {
                    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
                        let arg = GridReduceSpec {
                            virtual_domain: None,
                            op,
                            elem,
                            output_elem: output,
                            ..spec.clone()
                        };
                        let program = grid_reduce::build(&arg, &nvptx(), KernelTier::Default)
                            .expect("an integer arg grid reduction builds");
                        out.push(Labelled {
                            recipe: "grid reduce",
                            label: format!(
                                "{op:?} {combine:?} {determinism:?} {elem:?} to {output:?}"
                            ),
                            tier: KernelTier::Default,
                            program,
                        });
                    }
                }
            }
        }
    }
    out.extend(grid_reduce_forms());
    out
}

/// The grid reductions with a computed term and the grouped ones.
fn grid_reduce_forms() -> Vec<Labelled> {
    use radix_kir::VarId;
    use radix_kir::build::expr::{add, convert, lit_f32, lit_u64, mul, rem};
    use radix_kir_lower::grid_reduce::{TERM_VAR_BASE, TermStage};
    use radix_kir_lower::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};
    let mut out = Vec::new();
    let term = || {
        let coords = vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)];
        let element = VarId(TERM_VAR_BASE + 2);
        TermStage {
            value: add(
                mul(radix_kir::Expr::Var(element), lit_f32(2.0)),
                convert(radix_kir::Expr::Var(coords[0]), ScalarType::F32),
            ),
            coords,
            element,
            element_scalar: F32,
            element_lanes: 1,
            block: Vec::new(),
            value_scalar: F32,
            captures: Vec::new(),
        }
    };
    for determinism in [Determinism::Bounded, Determinism::Deterministic] {
        let computed = GridReduceSpec {
            virtual_domain: None,
            ordered: false,
            name: "grid".into(),
            op: FoldOp::Max,
            elem: F32,
            value: ReduceValue::Number,
            term: Some(term()),
            group: None,
            group_captures: Vec::new(),
            group_empty: None,
            input: "x".into(),
            output: "out".into(),
            output_elem: F32,
            output_policy: radix_kir::ir::StorePolicy::Plain,
            out_index: radix_kir_lower::grid_reduce::OutIndex::Const(1),
            count: Size::Mul(
                Box::new(Size::extent("x", 0)),
                Box::new(Size::extent("x", 1)),
            ),
            arg_coords: radix_kir_lower::grid_reduce::ArgCoords::Flat,
            determinism,
            combine: GridCombine::TwoStage,
        };
        out.push(Labelled {
            recipe: "grid reduce",
            label: format!("computed term {determinism:?}"),
            tier: KernelTier::Default,
            program: grid_reduce::build(&computed, &nvptx(), KernelTier::Default).unwrap(),
        });
        let coord = VarId(KEY_VAR_BASE);
        let grouped = GridReduceSpec {
            virtual_domain: None,
            ordered: false,
            name: "grouped".into(),
            op: FoldOp::Sum,
            elem: F32,
            value: ReduceValue::Number,
            term: None,
            group: Some(ScanGroup {
                axes: vec![KeyAxis {
                    min: 0,
                    extent: 16_384,
                    coords: vec![coord],
                    block: Vec::new(),
                    value: convert(
                        rem(radix_kir::Expr::Var(coord), lit_u64(16_384)),
                        ScalarType::I64,
                    ),
                }],
            }),
            group_captures: Vec::new(),
            group_empty: None,
            input: "x".into(),
            output: "out".into(),
            output_elem: F32,
            output_policy: radix_kir::ir::StorePolicy::Plain,
            out_index: radix_kir_lower::grid_reduce::OutIndex::Const(0),
            count: Size::extent("x", 0),
            arg_coords: radix_kir_lower::grid_reduce::ArgCoords::Flat,
            determinism,
            combine: GridCombine::TwoStage,
        };
        out.push(Labelled {
            recipe: "grid reduce",
            label: format!("grouped {determinism:?}"),
            tier: KernelTier::Default,
            program: grid_reduce::build(&grouped, &nvptx(), KernelTier::Default).unwrap(),
        });
    }
    out
}

/// Scans: sum and product, inclusive and exclusive.
pub fn scans() -> Vec<Labelled> {
    use radix_kir::VarId;
    use radix_kir::build::expr::{convert, lit_u64, rem};
    use radix_kir_lower::scan::{KEY_VAR_BASE, KeyAxis, ScanGroup};
    let mut out = Vec::new();
    // A recurring key over the one coordinate: `i % 7`.
    let key = || {
        let coord = VarId(KEY_VAR_BASE);
        ScanGroup {
            axes: vec![KeyAxis {
                min: 0,
                extent: 7,
                coords: vec![coord],
                block: Vec::new(),
                value: convert(
                    rem(radix_kir::Expr::Var(coord), lit_u64(7)),
                    ScalarType::I64,
                ),
            }],
        }
    };
    for op in [ScanOp::Sum, ScanOp::Product] {
        for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                for (form, reverse, grouped) in [
                    ("", false, false),
                    (" reverse", true, false),
                    (" grouped", false, true),
                    (" grouped reverse", true, true),
                ] {
                    let spec = ScanSpec {
                        name: "scan".into(),
                        op,
                        total,
                        order: ScanOrder::Blocked {
                            block: Size::lit(scan::BLOCK),
                            carry_order: SlotOrder::Ascending,
                        },
                        reverse,
                        group: grouped.then(key),
                        term: None,
                        source: ("b0".into(), F32, 1),
                        output: ("b1".into(), F32),
                        carrier: F32,
                        term_conversion: None,
                        value: ReduceValue::Number,
                        determinism,
                    };
                    out.push(Labelled {
                        recipe: "scans",
                        label: format!("{op:?} {total:?} {determinism:?}{form}"),
                        tier: KernelTier::Default,
                        program: scan::build(&spec, &nvptx(), KernelTier::Default).unwrap(),
                    });
                }
            }
        }
    }
    out
}

/// Every recipe the printer covers.
pub fn all() -> Vec<Labelled> {
    let mut out = row_statistics();
    out.extend(softmax_statistics());
    out.extend(gemv());
    out.extend(products());
    out.extend(grid_reduces());
    out.extend(scans());
    out
}
