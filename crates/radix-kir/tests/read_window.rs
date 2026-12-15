use crate::common::*;
use radix_kir::ir::{ArithOp, CompareOp, Constant, Expr, RangeStorePolicy, Rounding, StorePolicy};
use radix_kir::param::{Access, AlignFact};
use radix_kir::program::{
    KernelDomain, OwnedWrite, ReadWindow, RelativeRead, StageSpan, StageWork, WriteTarget,
};
use radix_kir::types::AccessWidth;
use radix_kir::{
    Launch, Param, Program, ScalarType, Size, Stmt, Target, ValidationError, lane_read_windows,
    validate,
};

fn stage(body: Vec<Stmt>, wide: bool) -> Program {
    let mut params = vec![Param::buffer("u", ScalarType::F32, Access::Read)];
    if wide {
        params.push(Param::Scalar {
            name: "index".into(),
            ty: ScalarType::I64.into(),
        });
    }
    let mut p = program_with_launch(
        &Target::metal(),
        params,
        body,
        Launch::linear(Size::lit(64), Size::lit(1)),
    );
    let StageWork::Kernel(kernel) = &mut p.stages[0].work else {
        unreachable!("the fixture builds kernel stages")
    };
    kernel.domain = KernelDomain::Lane;
    p
}
fn bytes(size: &Size) -> u64 {
    size.literal().unwrap().unwrap()
}

#[test]
fn signed_neighbor_loads_prove_a_four_byte_halo() {
    let body = vec![
        Stmt::Let {
            var: v(0),
            value: load_f32(
                "u",
                Expr::arith(ArithOp::Sub, thread_x().into(), lit(1).into()),
            ),
        },
        Stmt::Let {
            var: v(1),
            value: load_f32("u", thread_x()),
        },
        Stmt::Let {
            var: v(2),
            value: load_f32("u", add(thread_x(), lit(1))),
        },
    ];
    let p = stage(body, false);
    let reads = lane_read_windows(&p.stages[0]);
    assert_eq!(reads.len(), 1);
    let relative = reads[0].relative.as_ref().unwrap();
    assert_eq!(bytes(&relative.bytes_per_unit), 4);
    assert_eq!(bytes(&relative.before_bytes), 4);
    assert_eq!(bytes(&relative.after_bytes), 4);
}

#[test]
fn vector_load_widens_the_after_halo() {
    let wide = Expr::load(buf("u", thread_x()), AccessWidth::W4, AlignFact::Element);
    let p = stage(
        vec![Stmt::Let {
            var: v(0),
            value: wide,
        }],
        false,
    );
    let reads = lane_read_windows(&p.stages[0]);
    let relative = reads[0].relative.as_ref().unwrap();
    assert_eq!(bytes(&relative.bytes_per_unit), 4);
    assert_eq!(bytes(&relative.after_bytes), 12);
}

#[test]
fn literal_zero_is_absolute_only_and_data_dependent_is_unknown() {
    let literal = stage(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", lit(0)),
        }],
        false,
    );
    let reads = lane_read_windows(&literal.stages[0]);
    assert_eq!(reads.len(), 1);
    assert!(reads[0].relative.is_none());
    let (offset, length) = reads[0].absolute.as_ref().unwrap();
    assert_eq!((bytes(offset), bytes(length)), (0, 4));

    let dynamic = stage(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", Expr::ScalarOf("index".into())),
        }],
        true,
    );
    assert!(lane_read_windows(&dynamic.stages[0]).is_empty());
}

fn lane_index() -> Expr {
    add(
        Expr::Extract {
            vector: Box::new(Expr::RangeOf("window".into())),
            lane: 0,
        },
        thread_x(),
    )
}

fn split_program(loads: Vec<Stmt>, include_index: bool, reads: Vec<ReadWindow>) -> Program {
    let mut params = vec![
        Param::buffer("u", ScalarType::F32, Access::Read),
        Param::buffer("out", ScalarType::F32, Access::Write),
        Param::Range {
            name: "window".into(),
        },
    ];
    if include_index {
        params.push(Param::Scalar {
            name: "index".into(),
            ty: ScalarType::I64.into(),
        });
    }
    let lane = lane_index();
    let mut body = loads;
    body.push(store_f32("out", lane, Expr::f32(1.0)));
    let mut p = program_with_launch(
        &Target::metal(),
        params,
        body,
        Launch::linear(Size::lit(64), Size::lit(1)),
    );
    let StageWork::Kernel(kernel) = &mut p.stages[0].work else {
        unreachable!("the fixture builds kernel stages")
    };
    kernel.domain = KernelDomain::Lane;
    p.stages[0].span = StageSpan::SplitLanes {
        range: "window".into(),
        lanes: Size::lit(64),
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer("out".into()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(256),
        }],
        reads,
    };
    p
}

fn relative_read(before: u64, after: u64) -> ReadWindow {
    ReadWindow {
        target: WriteTarget::Buffer("u".into()),
        relative: Some(RelativeRead {
            bytes_per_unit: Size::lit(4),
            before_bytes: Size::lit(before),
            after_bytes: Size::lit(after),
            align_rows: 1,
        }),
        absolute: None,
    }
}

fn absolute_read(offset: u64, length: u64) -> ReadWindow {
    ReadWindow {
        target: WriteTarget::Buffer("u".into()),
        relative: None,
        absolute: Some((Size::lit(offset), Size::lit(length))),
    }
}

fn assert_unproven(p: &Program) {
    let errors = validate(p, &Target::metal()).expect_err("stated read window must be proven");
    assert!(
        errors
            .iter()
            .any(|error| matches!(error, ValidationError::ReadWindowUnproven { .. })),
        "{errors:#?}"
    );
}

#[test]
fn validator_rejects_a_narrow_stated_read_window_by_name() {
    let lane = lane_index();
    let load = Stmt::Let {
        var: v(0),
        value: load_f32("u", Expr::arith(ArithOp::Sub, lane.into(), lit(1).into())),
    };
    assert_unproven(&split_program(vec![load], false, vec![relative_read(0, 0)]));
}

#[test]
fn validator_refuses_a_relative_claim_for_a_data_dependent_load() {
    let load = Stmt::Let {
        var: v(0),
        value: load_f32("u", Expr::ScalarOf("index".into())),
    };
    let p = split_program(vec![load], true, vec![relative_read(0, 0)]);
    assert_unproven(&p);
}

#[test]
fn validator_refuses_a_relative_claim_for_mixed_lane_and_absolute_loads() {
    let loads = vec![
        Stmt::Let {
            var: v(0),
            value: load_f32("u", thread_x()),
        },
        Stmt::Let {
            var: v(1),
            value: load_f32("u", lit(0)),
        },
    ];
    let mixed_claim = ReadWindow {
        target: WriteTarget::Buffer("u".into()),
        relative: Some(RelativeRead {
            bytes_per_unit: Size::lit(4),
            before_bytes: Size::lit(0),
            after_bytes: Size::lit(0),
            align_rows: 1,
        }),
        absolute: Some((Size::lit(0), Size::lit(256))),
    };
    let mixed = split_program(loads.clone(), false, vec![mixed_claim]);
    assert_unproven(&mixed);

    let absolute = split_program(loads, false, vec![absolute_read(0, 256)]);
    validate(&absolute, &Target::metal()).expect("the absolute claim covers both loads");
}

#[test]
fn unstated_read_windows_leave_the_buffer_gathered_whole() {
    let lane = lane_index();
    let load = Stmt::Let {
        var: v(0),
        value: load_f32("u", Expr::arith(ArithOp::Sub, lane.into(), lit(1).into())),
    };
    let p = split_program(vec![load], false, Vec::new());
    validate(&p, &Target::metal()).expect("an unstated window falls back to a whole-buffer gather");
}

#[test]
fn validator_accepts_a_stated_window_wider_than_the_derived_one() {
    let lane = lane_index();
    let load = Stmt::Let {
        var: v(0),
        value: load_f32("u", Expr::arith(ArithOp::Sub, lane.into(), lit(1).into())),
    };
    let p = split_program(vec![load], false, vec![relative_read(8, 0)]);
    validate(&p, &Target::metal()).expect("a wider before-halo contains the derived window");
}

#[test]
fn validator_refuses_two_stated_windows_for_one_buffer() {
    let lane = lane_index();
    let load = Stmt::Let {
        var: v(0),
        value: load_f32("u", lane.into()),
    };
    let p = split_program(
        vec![load],
        false,
        vec![relative_read(0, 0), relative_read(0, 0)],
    );
    assert_unproven(&p);
}

#[test]
fn ranged_signed_offset_derives_radius_one_halo() {
    // `trapping<i32, -1 ‥ 2>` lowers to inclusive `lo = -1, hi = 1`.
    let dx = Expr::Convert {
        value: Box::new(Expr::ScalarOf("index".into())),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: -1,
            hi: 1,
        },
        rounding: Rounding::NearestEven,
    };
    let body = vec![
        Stmt::Let {
            var: v(0),
            value: dx,
        },
        Stmt::Let {
            var: v(1),
            value: load_f32("u", add(thread_x(), var(0))),
        },
    ];
    let p = stage(body, true);
    let reads = lane_read_windows(&p.stages[0]);
    assert_eq!(reads.len(), 1);
    let relative = reads[0].relative.as_ref().expect("relative halo");
    assert_eq!(bytes(&relative.bytes_per_unit), 4);
    assert_eq!(bytes(&relative.before_bytes), 4);
    assert_eq!(bytes(&relative.after_bytes), 4);
}

#[test]
fn saturating_clamp_store_preserves_halo_window() {
    let dx = Expr::Convert {
        value: Box::new(Expr::ScalarOf("index".into())),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: -1,
            hi: 1,
        },
        rounding: Rounding::NearestEven,
    };
    let static_clamped = Expr::Convert {
        value: Box::new(add(thread_x(), var(0))),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Saturating,
            lo: 0,
            hi: 63,
        },
        rounding: Rounding::NearestEven,
    };
    let p_static = stage(
        vec![
            Stmt::Let {
                var: v(0),
                value: dx.clone(),
            },
            Stmt::Let {
                var: v(1),
                value: static_clamped,
            },
            Stmt::Let {
                var: v(2),
                value: load_f32("u", var(1)),
            },
        ],
        true,
    );
    let reads = lane_read_windows(&p_static.stages[0]);
    assert_eq!(reads.len(), 1);
    let relative = reads[0].relative.as_ref().expect("static clamp halo");
    assert_eq!(bytes(&relative.bytes_per_unit), 4);
    assert_eq!(bytes(&relative.before_bytes), 4);
    assert_eq!(bytes(&relative.after_bytes), 4);

    // Witness-ranged runtime clamp: `select(v < 0, 0, select(v > 63, 63, v))`.
    let raw = add(thread_x(), var(0));
    let zero = Expr::Const(Constant::Int {
        value: 0,
        ty: ScalarType::I32,
    });
    let hi = Expr::Const(Constant::Int {
        value: 63,
        ty: ScalarType::I32,
    });
    let witness_clamped = Expr::Select {
        cond: Box::new(Expr::compare(CompareOp::Lt, raw.clone(), zero.clone())),
        then: Box::new(zero),
        otherwise: Box::new(Expr::Select {
            cond: Box::new(Expr::compare(CompareOp::Gt, raw.clone(), hi.clone())),
            then: Box::new(hi),
            otherwise: Box::new(raw),
        }),
    };
    let p_witness = stage(
        vec![
            Stmt::Let {
                var: v(0),
                value: dx,
            },
            Stmt::Let {
                var: v(1),
                value: witness_clamped,
            },
            Stmt::Let {
                var: v(2),
                value: load_f32("u", var(1)),
            },
        ],
        true,
    );
    let reads = lane_read_windows(&p_witness.stages[0]);
    assert_eq!(reads.len(), 1);
    let relative = reads[0].relative.as_ref().expect("witness clamp halo");
    assert_eq!(bytes(&relative.bytes_per_unit), 4);
    assert_eq!(bytes(&relative.before_bytes), 4);
    assert_eq!(bytes(&relative.after_bytes), 4);
}

#[test]
fn narrow_upper_clamp_does_not_derive_relative_halo() {
    let clamped_static = Expr::Convert {
        value: Box::new(thread_x()),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Saturating,
            lo: 0,
            hi: 1,
        },
        rounding: Rounding::NearestEven,
    };
    let p_static = stage(
        vec![
            Stmt::Let {
                var: v(0),
                value: clamped_static,
            },
            Stmt::Let {
                var: v(1),
                value: load_f32("u", var(0)),
            },
        ],
        false,
    );
    let reads = lane_read_windows(&p_static.stages[0]);
    assert!(
        reads.iter().all(|r| r.relative.is_none()),
        "clamp hi=1 below lane extent 63 must not derive a relative halo: {reads:#?}"
    );

    let raw = thread_x();
    let one = Expr::Const(Constant::Int {
        value: 1,
        ty: ScalarType::I32,
    });
    let clamped_select = Expr::Select {
        cond: Box::new(Expr::compare(CompareOp::Gt, raw.clone(), one.clone())),
        then: Box::new(one),
        otherwise: Box::new(raw),
    };
    let p_select = stage(
        vec![
            Stmt::Let {
                var: v(0),
                value: clamped_select,
            },
            Stmt::Let {
                var: v(1),
                value: load_f32("u", var(0)),
            },
        ],
        false,
    );
    let reads = lane_read_windows(&p_select.stages[0]);
    assert!(
        reads.iter().all(|r| r.relative.is_none()),
        "select clamp hi=1 below lane extent 63 must not derive a relative halo: {reads:#?}"
    );
}

#[test]
fn plain_narrow_integer_conversion_does_not_derive_relative_halo() {
    for target_ty in [ScalarType::U8, ScalarType::I16] {
        let converted = Expr::Convert {
            value: Box::new(thread_x()),
            to: target_ty,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        };
        let p = stage(
            vec![
                Stmt::Let {
                    var: v(0),
                    value: converted,
                },
                Stmt::Let {
                    var: v(1),
                    value: load_f32("u", var(0)),
                },
            ],
            false,
        );
        let reads = lane_read_windows(&p.stages[0]);
        assert!(
            reads.iter().all(|r| r.relative.is_none()),
            "plain conversion to {target_ty:?} must not derive a relative halo: {reads:#?}"
        );
    }
}

#[test]
fn extent_bound_lanes_with_a_covering_clamp_still_derive_the_halo() {
    // The launch's workgroup is an extent, so `max_lane` names no exact lane
    // bound. A clamp whose bound covers the Facts upper bound of the stripped
    // index never binds, so the relative window must survive the strip.
    let clamped = |hi: i128| Expr::Convert {
        value: Box::new(thread_x()),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Saturating,
            lo: 0,
            hi,
        },
        rounding: Rounding::NearestEven,
    };
    let program = |index: Expr| {
        let mut p = program_with_launch(
            &Target::metal(),
            vec![Param::buffer("u", ScalarType::F32, Access::Read)],
            vec![
                Stmt::Let {
                    var: v(0),
                    value: index,
                },
                Stmt::Let {
                    var: v(1),
                    value: load_f32("u", var(0)),
                },
            ],
            // Extent workgroup: the Facts thread bound falls back to
            // WORKGROUP, so a clamp of 1023 covers it and 63 does not.
            Launch::linear(Size::extent("wg", 0), Size::lit(1)),
        );
        let StageWork::Kernel(kernel) = &mut p.stages[0].work else {
            unreachable!("the fixture builds kernel stages")
        };
        kernel.domain = KernelDomain::Lane;
        p
    };
    let reads = lane_read_windows(&program(clamped(1023)).stages[0]);
    assert_eq!(reads.len(), 1);
    let relative = reads[0]
        .relative
        .as_ref()
        .expect("a clamp covering the Facts index bound derives the halo");
    assert_eq!(bytes(&relative.bytes_per_unit), 4);
    assert_eq!(bytes(&relative.before_bytes), 0);
    assert_eq!(bytes(&relative.after_bytes), 0);

    // The clamp must actually cover: hi=63 sits below the Facts upper bound
    // of the stripped index, so the window stays refused even though the
    // lane count itself is unknown.
    let reads = lane_read_windows(&program(clamped(63)).stages[0]);
    assert!(
        reads.iter().all(|r| r.relative.is_none()),
        "clamp hi=63 below the Facts index bound must not derive a relative halo: {reads:#?}"
    );
}

#[test]
fn domain_edge_clamp_only_accepts_the_split_domain_extent() {
    let last = |name: &str| {
        Expr::arith(
            ArithOp::Sub,
            Expr::ExtentOf {
                buffer: name.into(),
                axis: 0,
            },
            lit(1),
        )
    };
    let clamp = |edge: Expr, value: Expr| Expr::Select {
        cond: Box::new(Expr::compare(CompareOp::Lt, edge.clone(), value.clone())),
        then: Box::new(edge),
        otherwise: Box::new(value),
    };
    let make = |edge: Expr| {
        let mut p = split_program(
            vec![Stmt::Let {
                var: v(0),
                value: load_f32("u", clamp(edge, add(lane_index(), lit(1)))),
            }],
            false,
            vec![],
        );
        let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span else {
            unreachable!()
        };
        *lanes = Size::extent("u", 0);
        p
    };
    let safe = lane_read_windows(&make(last("u")).stages[0]);
    let relative = safe[0].relative.as_ref().expect("domain bound");
    assert_eq!(bytes(&relative.before_bytes), 0);
    assert_eq!(bytes(&relative.after_bytes), 4);
    for edge in [last("out"), lit(3)] {
        let reads = lane_read_windows(&make(edge).stages[0]);
        assert!(
            reads.iter().all(|r| r.relative.is_none()),
            "unrelated bound: {reads:?}"
        );
    }
}

fn tiled_index(divisor: u32, stride: u32, step_hi: i128, shift: bool) -> Expr {
    let lane = lane_index();
    let tile = Expr::arith(
        if shift { ArithOp::Shr } else { ArithOp::Div },
        lane.clone(),
        lit(if shift {
            divisor.trailing_zeros()
        } else {
            divisor
        }),
    );
    let base = Expr::arith(ArithOp::Mul, tile, lit(divisor * stride));
    let step = Expr::Convert {
        value: Box::new(Expr::ScalarOf("index".into())),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: 0,
            hi: step_hi,
        },
        rounding: Rounding::NearestEven,
    };
    add(
        add(base, Expr::arith(ArithOp::Mul, step, lit(divisor))),
        Expr::arith(ArithOp::BitAnd, lane, lit(divisor - 1)),
    )
}

#[test]
fn tiled_read_windows_require_aligned_cuts_and_bounded_offsets() {
    for (stride, max_step, shift) in [(128, 127, false), (16, 15, true)] {
        let index = tiled_index(32, stride, max_step, shift);
        let load = Stmt::Let {
            var: v(0),
            value: load_f32("u", index),
        };
        let mut p = split_program(vec![load], true, vec![]);
        let reads = lane_read_windows(&p.stages[0]);
        let r = reads[0].relative.as_ref().expect("tiled relative proof");
        assert_eq!(
            (
                bytes(&r.bytes_per_unit),
                bytes(&r.before_bytes),
                bytes(&r.after_bytes),
                r.align_rows
            ),
            (u64::from(stride) * 4, 0, 0, 32)
        );
        let mut claim = reads[0].clone();
        claim.relative.as_mut().unwrap().align_rows = 1;
        if let StageSpan::SplitLanes { reads, .. } = &mut p.stages[0].span {
            *reads = vec![claim];
        }
        assert_unproven(&p);
        if let StageSpan::SplitLanes { reads: stated, .. } = &mut p.stages[0].span {
            *stated = reads;
        }
        validate(&p, &Target::metal()).expect("aligned claim is proven");
    }
    let p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", tiled_index(32, 16, 16, false)),
        }],
        true,
        vec![],
    );
    assert!(
        lane_read_windows(&p.stages[0])
            .iter()
            .all(|r| r.relative.is_none())
    );
    let negative = Expr::arith(ArithOp::Sub, tiled_index(32, 16, 15, false), lit(1));
    let p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", negative),
        }],
        true,
        vec![],
    );
    assert!(
        lane_read_windows(&p.stages[0])
            .iter()
            .all(|r| r.relative.is_none())
    );
}

#[test]
fn tiled_windows_cover_aliases_multiple_loads_and_vector_edges() {
    // 64 blocks of 64 plus the lane-within-warp produce [0, 4063].
    let lane = lane_index();
    let tile = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, lane.clone(), lit(32)),
        lit(4096),
    );
    let block = Expr::Convert {
        value: Box::new(Expr::ScalarOf("index".into())),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: 0,
            hi: 63,
        },
        rounding: Rounding::NearestEven,
    };
    let index = add(
        add(var(0), Expr::arith(ArithOp::Mul, block, lit(64))),
        Expr::arith(ArithOp::BitAnd, lane, lit(31)),
    );
    let p = split_program(
        vec![
            Stmt::Let {
                var: v(0),
                value: tile,
            },
            Stmt::Let {
                var: v(1),
                value: Expr::load(buf("u", index), AccessWidth::W4, AlignFact::Element),
            },
            Stmt::Let {
                var: v(2),
                value: load_f32("u", tiled_index(16, 128, 127, false)),
            },
        ],
        true,
        vec![],
    );
    let reads = lane_read_windows(&p.stages[0]);
    let r = reads[0].relative.as_ref().unwrap();
    assert_eq!(
        (
            bytes(&r.bytes_per_unit),
            bytes(&r.before_bytes),
            bytes(&r.after_bytes),
            r.align_rows
        ),
        (512, 0, 0, 32)
    );

    // At the last element a vector load crosses the tile, so it is not proven.
    let p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: Expr::load(
                buf("u", tiled_index(32, 16, 15, false)),
                AccessWidth::W4,
                AlignFact::Element,
            ),
        }],
        true,
        vec![],
    );
    assert!(
        lane_read_windows(&p.stages[0])
            .iter()
            .all(|r| r.relative.is_none())
    );
}

#[test]
fn tiled_lane_narrowing_requires_a_fitting_domain() {
    let narrow_lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I32,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let base = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, narrow_lane.clone(), lit(32)),
        lit(512),
    );
    let index = add(base, Expr::arith(ArithOp::BitAnd, narrow_lane, lit(31)));
    let mut p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", index),
        }],
        false,
        vec![],
    );
    assert!(lane_read_windows(&p.stages[0])[0].relative.is_some());
    if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
        *lanes = Size::lit(u64::from(i32::MAX as u32) + 2);
    }
    assert!(
        lane_read_windows(&p.stages[0])
            .iter()
            .all(|r| r.relative.is_none())
    );
}

#[test]
fn tiled_index_multiplication_must_not_wrap() {
    let lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I32,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let signed = |value| {
        Expr::Const(Constant::Int {
            ty: ScalarType::I32,
            value,
        })
    };
    let index = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, lane, signed(32)),
        signed(512),
    );
    let mut p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", index),
        }],
        false,
        vec![],
    );
    if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
        *lanes = Size::lit(1 << 27);
    }
    assert!(lane_read_windows(&p.stages[0])[0].relative.is_some());
    if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
        *lanes = Size::lit((1 << 28) + 1);
    }
    assert!(lane_read_windows(&p.stages[0]).is_empty());
}

#[test]
fn widening_does_not_hide_a_wrapped_tiled_base() {
    let signed = |value| {
        Expr::Const(Constant::Int {
            ty: ScalarType::I32,
            value,
        })
    };
    let lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I32,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let base = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, lane, signed(32)),
        signed(512),
    );
    let index = Expr::Convert {
        value: Box::new(base),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let mut p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", index),
        }],
        false,
        vec![],
    );
    assert!(lane_read_windows(&p.stages[0])[0].relative.is_some());
    if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
        *lanes = Size::lit((1 << 28) + 1);
    }
    assert!(lane_read_windows(&p.stages[0]).is_empty());
}

#[test]
fn narrowing_a_tiled_base_must_fit_its_carrier() {
    let base = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, lane_index(), lit(32)),
        lit(512),
    );
    let index = Expr::Convert {
        value: Box::new(base),
        to: ScalarType::U8,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let mut p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", index),
        }],
        false,
        vec![],
    );
    assert!(lane_read_windows(&p.stages[0]).is_empty());
    if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
        *lanes = Size::lit(32);
    }
    assert!(lane_read_windows(&p.stages[0])[0].relative.is_some());
}

#[test]
fn tiled_index_checks_intermediate_additions_and_offsets() {
    let base = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, lane_index(), lit(3)),
        lit(30),
    );
    let mut p = split_program(
        vec![Stmt::Let {
            var: v(0),
            value: load_f32("u", add(base, lit(20))),
        }],
        false,
        vec![],
    );
    assert!(lane_read_windows(&p.stages[0])[0].relative.is_some());
    if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
        *lanes = Size::lit(429_496_729);
    }
    assert!(lane_read_windows(&p.stages[0]).is_empty());

    let base = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, lane_index(), lit(32)),
        lit(512),
    );
    let underflow = add(Expr::arith(ArithOp::Sub, base.clone(), lit(1)), lit(1));
    let wrapped_offset = Expr::arith(ArithOp::BitAnd, add(lit(u32::MAX), lit(1)), lit(31));
    for index in [underflow, add(base, wrapped_offset)] {
        let p = split_program(
            vec![Stmt::Let {
                var: v(0),
                value: load_f32("u", index),
            }],
            false,
            vec![],
        );
        assert!(lane_read_windows(&p.stages[0]).is_empty());
    }
}

#[test]
fn relative_window_alignment_roundtrips_and_defaults_to_one() {
    let mut relative = relative_read(0, 0).relative.unwrap();
    relative.align_rows = 32;
    let json = serde_json::to_value(&relative).unwrap();
    assert_eq!(
        serde_json::from_value::<RelativeRead>(json.clone()).unwrap(),
        relative
    );
    let mut old = json;
    old.as_object_mut().unwrap().remove("align_rows");
    assert_eq!(
        serde_json::from_value::<RelativeRead>(old)
            .unwrap()
            .align_rows,
        1
    );
}

#[test]
fn tiled_read_alignments_combine_by_lcm() {
    let loads = [6, 8]
        .into_iter()
        .enumerate()
        .map(|(i, d)| Stmt::Let {
            var: v(i as u32),
            value: load_f32("u", tiled_index(d, 16, 15, false)),
        })
        .collect();
    let mut p = split_program(loads, true, vec![]);
    let mut read = lane_read_windows(&p.stages[0]).remove(0);
    assert_eq!(read.relative.as_ref().unwrap().align_rows, 24);
    read.relative.as_mut().unwrap().align_rows = 48;
    if let StageSpan::SplitLanes { reads, .. } = &mut p.stages[0].span {
        *reads = vec![read.clone()];
    }
    validate(&p, &Target::metal()).expect("a stronger alignment is proven");
    read.relative.as_mut().unwrap().align_rows = 0;
    if let StageSpan::SplitLanes { reads, .. } = &mut p.stages[0].span {
        *reads = vec![read];
    }
    assert_unproven(&p);
}

#[path = "read_window_runtime_test.rs"]
mod runtime_test;
