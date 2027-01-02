use super::*;
use crate::lower::FunctionBuilder;
use crate::lower::control::reduction::ReductionExpr;
use crate::lower::control::reduction::space_opt::deps::DependencyBudget;
use crate::lower::control::reduction::space_opt::safety::SafetyInputFacts;
use crate::lower::space::SpaceLoweringDescriptor;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{
    IndexExpr, Primitive, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr, SpaceRef, TypeId, TypeTable, USER_DEF_ID_BASE,
};
use std::cell::Cell;
use std::collections::BTreeSet;

struct DialsLayoutFixture {
    types: TypeTable,
    space_def_id: DefId,
    space_ty: TypeId,
    point_ty: TypeId,
    int_ty: TypeId,
    a_sym: Symbol,
    b_sym: Symbol,
    c_sym: Symbol,
    next_hir_id: Cell<u32>,
}

impl DialsLayoutFixture {
    fn new(predicate: SpacePredicateExpr) -> Self {
        let mut types = TypeTable::new();
        let int_ty = types.primitive(Primitive::Int);
        let space_def_id = DefId(USER_DEF_ID_BASE + 1);
        let a_id = DefId(USER_DEF_ID_BASE + 2);
        let b_id = DefId(USER_DEF_ID_BASE + 3);
        let c_id = DefId(USER_DEF_ID_BASE + 4);
        let a_sym = Symbol(10);
        let b_sym = Symbol(11);
        let c_sym = Symbol(12);

        let spec = SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![
                SpaceAxisSpec {
                    def_id: a_id,
                    origin: None,
                    name: a_sym,
                    order: 0,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(2),
                        SpaceAxisValue::Int(1),
                    ]),
                    extent: types.intern_index(IndexExpr::Literal(3)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: b_id,
                    origin: None,
                    name: b_sym,
                    order: 1,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![
                        SpaceAxisValue::Int(0),
                        SpaceAxisValue::Int(1),
                        SpaceAxisValue::Int(3),
                    ]),
                    extent: types.intern_index(IndexExpr::Literal(3)),
                    requires_runtime_uniqueness_check: false,
                },
                SpaceAxisSpec {
                    def_id: c_id,
                    origin: None,
                    name: c_sym,
                    order: 2,
                    ty: int_ty,
                    domain: SpaceAxisDomain::Values(vec![SpaceAxisValue::Int(0), SpaceAxisValue::Int(2)]),
                    extent: types.intern_index(IndexExpr::Literal(2)),
                    requires_runtime_uniqueness_check: false,
                },
            ],
            methods: Vec::new(),
            predicate,
        };
        types.register_space_domain(space_def_id, spec);
        let space_ty = types.space(space_def_id);
        let point_ty = types.point(SpaceRef::Named(space_def_id));
        Self { types, space_def_id, space_ty, point_ty, int_ty, a_sym, b_sym, c_sym, next_hir_id: Cell::new(1) }
    }

    fn alloc_id(&self) -> HirId {
        let id = self.next_hir_id.get();
        self.next_hir_id.set(id + 1);
        HirId(id)
    }

    fn path(&self, def_id: DefId, ty: TypeId) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Path(def_id),
            ty: Some(ty),
            span: Span::default(),
        }
    }

    fn point_field(&self, point_def: DefId, sym: Symbol) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Field(Box::new(self.path(point_def, self.point_ty)), sym),
            ty: Some(self.int_ty),
            span: Span::default(),
        }
    }

    fn int_lit(&self, value: u64) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
            ty: Some(self.int_ty),
            span: Span::default(),
        }
    }

    fn binary(&self, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
            ty: Some(self.int_ty),
            span: Span::default(),
        }
    }

    fn add(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.binary(HirBinOp::Add, lhs, rhs)
    }

    fn sub(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.binary(HirBinOp::Sub, lhs, rhs)
    }

    fn mul(&self, lhs: HirExpression, rhs: HirExpression) -> HirExpression {
        self.binary(HirBinOp::Mul, lhs, rhs)
    }

    fn local_stmt(&self, def_id: DefId, name: Symbol, ty: TypeId, init: HirExpression) -> HirStatement {
        HirStatement {
            id: self.alloc_id(),
            kind: HirStatementKind::Local(HirLocal {
                def_id,
                name,
                ty: Some(ty),
                init: Some(init),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: Span::default(),
        }
    }

    fn return_stmt(&self, value: HirExpression) -> HirStatement {
        HirStatement { id: self.alloc_id(), kind: HirStatementKind::Return(Some(value)), span: Span::default() }
    }

    fn dials_normalized(&self) -> (SpaceExtremumCandidate, NormalizedQuadratic, SpaceLoweringDescriptor) {
        let point_def = DefId(100);
        let binding = (point_def, Symbol(100));
        let source = self.path(self.space_def_id, self.space_ty);
        let shell = HirExpression {
            id: self.alloc_id(),
            kind: HirExpressionKind::Reduction {
                op: HirReductionOp::ArgMin,
                source: Box::new(source.clone()),
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: None,
                binding: Some(binding),
                filter: None,
                body: None,
                identity: None,
                mutable: false,
                prelude: Vec::new(),
                raw_binding: None,
            },
            ty: Some(self.point_ty),
            span: Span::default(),
        };

        let a = self.point_field(point_def, self.a_sym);
        let b = self.point_field(point_def, self.b_sym);
        let c = self.point_field(point_def, self.c_sym);
        let u_def = DefId(300);
        let v_def = DefId(301);
        let u_expr = self.sub(self.add(self.add(a.clone(), b.clone()), c.clone()), self.int_lit(4));
        let v_expr = self.sub(
            self.add(self.sub(self.mul(self.int_lit(2), a), b), self.mul(self.int_lit(2), c)),
            self.int_lit(1),
        );
        let body = HirBlock::simple(
            vec![
                self.local_stmt(u_def, Symbol(300), self.int_ty, u_expr),
                self.local_stmt(v_def, Symbol(301), self.int_ty, v_expr),
                self.return_stmt(self.add(
                    self.mul(self.path(u_def, self.int_ty), self.path(u_def, self.int_ty)),
                    self.mul(self.path(v_def, self.int_ty), self.path(v_def, self.int_ty)),
                )),
            ],
            None,
            Span::default(),
        );

        let reduction = ReductionExpr {
            op: HirReductionOp::ArgMin,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: Some(&binding),
            filter: None,
            body: Some(&body),
            identity: None,
            conversion: None,
            expr: &shell,
        };
        let builder = FunctionBuilder::new(&self.types);
        let candidate = builder
            .discover_space_extremum_candidate(reduction)
            .expect("dials candidate");
        let deps = builder
            .analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default())
            .expect("dials deps");
        let safety = builder.analyze_space_extremum_safety(&candidate, reduction, &deps, &SafetyInputFacts::default());
        let normalized = builder
            .normalize_space_extremum_quadratic(&candidate, reduction, &safety, NormalizeBudget::default())
            .expect("dials normalize");
        let descriptor = SpaceLoweringDescriptor::from_space_def(self.space_def_id, &self.types)
            .expect("registered")
            .expect("valid descriptor");
        (candidate, normalized, descriptor)
    }
}

#[test]
fn space_opt_2_3_dials_3_3_2_exact_counts_offsets_and_alignment() {
    let layout_8 = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 3, 2],
        present_unary_axes: vec![2, 0, 1, 0],
        present_pairs: vec![(2, 0), (1, 2), (0, 1), (1, 0)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("8-byte aligned Dials layout should succeed");

    assert_eq!(layout_8.unary_cell_count, 8);
    assert_eq!(layout_8.pair_cell_count, 21);
    assert_eq!(layout_8.logical_cell_count, 30);
    assert_eq!(layout_8.logical_bytes, 240);
    assert_eq!(layout_8.padded_total_bytes, 240);
    assert_eq!(layout_8.padding_bytes, 0);

    assert_eq!(
        layout_8.constant,
        FactorBufferSlice { offset_cells: 0, len_cells: 1, offset_bytes: 0, len_bytes: 8 }
    );
    assert_eq!(
        layout_8.unary[&0].slice,
        FactorBufferSlice { offset_cells: 1, len_cells: 3, offset_bytes: 8, len_bytes: 24 }
    );
    assert_eq!(
        layout_8.unary[&1].slice,
        FactorBufferSlice { offset_cells: 4, len_cells: 3, offset_bytes: 32, len_bytes: 24 }
    );
    assert_eq!(
        layout_8.unary[&2].slice,
        FactorBufferSlice { offset_cells: 7, len_cells: 2, offset_bytes: 56, len_bytes: 16 }
    );
    assert_eq!(
        layout_8.pairs[&(0, 1)].slice,
        FactorBufferSlice { offset_cells: 9, len_cells: 9, offset_bytes: 72, len_bytes: 72 }
    );
    assert_eq!(
        layout_8.pairs[&(0, 2)].slice,
        FactorBufferSlice { offset_cells: 18, len_cells: 6, offset_bytes: 144, len_bytes: 48 }
    );
    assert_eq!(
        layout_8.pairs[&(1, 2)].slice,
        FactorBufferSlice { offset_cells: 24, len_cells: 6, offset_bytes: 192, len_bytes: 48 }
    );

    let config_64 = FactorLayoutConfig { alignment_bytes: 64, ..FactorLayoutConfig::host_i64(4096) };
    let layout_64 = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 3, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: config_64,
    })
    .expect("64-byte aligned Dials layout should succeed");

    assert_eq!(layout_64.logical_cell_count, 30);
    assert_eq!(layout_64.logical_bytes, 240);
    assert!(layout_64.padded_total_bytes > 240);
    assert_eq!(layout_64.padded_total_bytes % 64, 0);
    assert_eq!(layout_64.padding_bytes, layout_64.padded_total_bytes - 240);
    assert_eq!(layout_64.constant.offset_bytes % 64, 0);
    for slice in layout_64.unary.values() {
        assert_eq!(slice.slice.offset_bytes % 64, 0);
    }
    for slice in layout_64.pairs.values() {
        assert_eq!(slice.slice.offset_bytes % 64, 0);
    }

    let fx = DialsLayoutFixture::new(SpacePredicateExpr::bool(true));
    let (candidate, normalized, descriptor) = fx.dials_normalized();
    let from_norm = FactorTableLayout::from_normalized(&normalized, &descriptor, FactorLayoutConfig::host_i64(4096))
        .expect("from_normalized should match");
    assert_eq!(from_norm, layout_8);

    let from_cand = FactorTableLayout::from_candidate_axes(
        &candidate,
        normalized.present_unary_axes(),
        normalized.present_pairs(),
        FactorLayoutConfig::host_i64(4096),
    )
    .expect("from_candidate_axes should match");
    assert_eq!(from_cand, layout_8);
}

#[test]
fn space_opt_2_3_declaration_order_values_transposed_pairs_asymmetric_and_holes() {
    let fx = DialsLayoutFixture::new(SpacePredicateExpr::bool(true));
    let (_, normalized, descriptor) = fx.dials_normalized();
    let layout = FactorTableLayout::from_normalized(&normalized, &descriptor, FactorLayoutConfig::host_i64(4096))
        .expect("Dials layout");

    // Declaration order: a in [0, 2, 1], b in [0, 1, 3], c in [0, 2].
    assert_eq!(axis_position_for_value(&descriptor, 0, &SpaceAxisValue::Int(2)), Ok(1));
    assert_eq!(axis_position_for_value(&descriptor, 0, &SpaceAxisValue::Int(1)), Ok(2));
    assert_eq!(axis_position_for_value(&descriptor, 1, &SpaceAxisValue::Int(3)), Ok(2));
    assert_eq!(axis_position_for_value(&descriptor, 2, &SpaceAxisValue::Int(2)), Ok(1));
    assert_eq!(
        axis_position_for_value(&descriptor, 0, &SpaceAxisValue::Int(99)),
        Err(FactorIndexError::AxisValueNotFound(0))
    );
    assert_eq!(
        axis_position_for_value(&descriptor, 3, &SpaceAxisValue::Int(0)),
        Err(FactorIndexError::AxisOutOfRange { axis: 3, rank: 3 })
    );

    // Transposed pair lookups map to the exact same cell and byte offset.
    assert_eq!(layout.pair_local_index(1, 2, 0, 1), layout.pair_local_index(0, 1, 1, 2));
    assert_eq!(layout.pair_cell_index(1, 2, 0, 1), layout.pair_cell_index(0, 1, 1, 2));
    assert_eq!(layout.pair_byte_offset(1, 2, 0, 1), layout.pair_byte_offset(0, 1, 1, 2));
    assert_eq!(layout.pair_cell_index(1, 2, 0, 1), Ok(9 + 3 + 2));
    assert_eq!(layout.pair_byte_offset(1, 2, 0, 1), Ok((9 + 3 + 2) * 8));
    assert_eq!(layout.pair_cell_index(0, 0, 0, 0), Err(FactorIndexError::SelfPair(0)));

    // Constrained Dials with hole: without (a == 0 && b == 3 && c == 2).
    let axis_eq = |axis: u32, val: i128| SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::Eq,
        lhs: Box::new(SpacePredicateExpr::Axis(axis)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(val))),
    };
    let hole_pred =
        SpacePredicateExpr::not(SpacePredicateExpr::conjunction([axis_eq(0, 0), axis_eq(1, 3), axis_eq(2, 2)]));
    let fx_hole = DialsLayoutFixture::new(hole_pred);
    let (_, norm_hole, desc_hole) = fx_hole.dials_normalized();
    let layout_hole = FactorTableLayout::from_normalized(&norm_hole, &desc_hole, FactorLayoutConfig::host_i64(4096))
        .expect("constrained Dials layout");
    assert_eq!(layout_hole.extents, vec![3, 3, 2]);
    assert_eq!(layout_hole.logical_cell_count, 30);
    assert_eq!(axis_position_for_value(&desc_hole, 0, &SpaceAxisValue::Int(2)), Ok(1));
    assert_eq!(axis_position_for_value(&desc_hole, 1, &SpaceAxisValue::Int(3)), Ok(2));
    assert_eq!(axis_position_for_value(&desc_hole, 2, &SpaceAxisValue::Int(0)), Ok(0));

    // Asymmetric extents [5, 2, 7]: every valid coordinate maps to unique in-range cells.
    let asym = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![5, 2, 7],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::host_i128(65536),
    })
    .expect("asymmetric layout");

    let mut seen_cells = BTreeSet::new();
    assert!(seen_cells.insert(asym.constant.offset_cells));
    for (axis, extent) in [5u64, 2, 7].into_iter().enumerate() {
        for pos in 0..extent {
            let cell = asym.unary_cell_index(axis, pos).expect("valid unary");
            let byte = asym.unary_byte_offset(axis, pos).expect("valid unary byte");
            assert_eq!(byte, cell * 16);
            assert!(cell < asym.logical_cell_count);
            assert!(seen_cells.insert(cell));
        }
        assert_eq!(
            asym.unary_cell_index(axis, extent),
            Err(FactorIndexError::PositionOutOfBounds { axis, position: extent, extent })
        );
    }
    for (left, le, right, re) in [(0, 5u64, 1, 2u64), (0, 5, 2, 7), (1, 2, 2, 7)] {
        for pl in 0..le {
            for pr in 0..re {
                let cell = asym
                    .pair_cell_index(left, pl, right, pr)
                    .expect("valid pair");
                let rev = asym
                    .pair_cell_index(right, pr, left, pl)
                    .expect("valid transposed pair");
                assert_eq!(cell, rev);
                assert_eq!(asym.pair_byte_offset(left, pl, right, pr), Ok(cell * 16));
                assert!(cell < asym.logical_cell_count);
                assert!(seen_cells.insert(cell));
            }
        }
    }
    assert_eq!(seen_cells.len() as u64, asym.logical_cell_count);
    assert_eq!(
        asym.pair_cell_index(0, 5, 1, 0),
        Err(FactorIndexError::PositionOutOfBounds { axis: 0, position: 5, extent: 5 })
    );
    assert_eq!(
        asym.pair_cell_index(0, 0, 1, 2),
        Err(FactorIndexError::PositionOutOfBounds { axis: 1, position: 2, extent: 2 })
    );
}

#[test]
fn space_opt_2_3_zero_unit_axes_budget_boundary_and_synthetic_overflow() {
    // Zero-length axes [0, 3, 2] and [0, 0, 0] succeed without underflow.
    let zero_mixed = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![0, 3, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("[0, 3, 2] layout");
    assert_eq!(zero_mixed.unary[&0].slice.len_cells, 0);
    assert_eq!(zero_mixed.pairs[&(0, 1)].slice.len_cells, 0);
    assert_eq!(zero_mixed.pairs[&(0, 2)].slice.len_cells, 0);
    assert_eq!(zero_mixed.pairs[&(1, 2)].slice.len_cells, 6);
    assert_eq!(zero_mixed.logical_cell_count, 1 + 5 + 6);
    assert_eq!(
        zero_mixed.unary_cell_index(0, 0),
        Err(FactorIndexError::PositionOutOfBounds { axis: 0, position: 0, extent: 0 })
    );
    assert_eq!(
        zero_mixed.pair_cell_index(0, 0, 1, 0),
        Err(FactorIndexError::PositionOutOfBounds { axis: 0, position: 0, extent: 0 })
    );

    let all_zero = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![0, 0, 0],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::device_i64(4096),
    })
    .expect("[0, 0, 0] layout");
    assert_eq!(all_zero.unary_cell_count, 0);
    assert_eq!(all_zero.pair_cell_count, 0);
    assert_eq!(all_zero.logical_cell_count, 1);
    assert_eq!(all_zero.logical_bytes, 8);
    assert_eq!(all_zero.padded_total_bytes, 8);

    // One-element axes [1, 1, 1].
    let unit = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![1, 1, 1],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::host_i64(4096),
    })
    .expect("[1, 1, 1] layout");
    assert_eq!(unit.unary_cell_count, 3);
    assert_eq!(unit.pair_cell_count, 3);
    assert_eq!(unit.logical_cell_count, 7);
    assert_eq!(unit.logical_bytes, 56);

    // Byte cap boundary: 240 succeeds, 239 declines cleanly.
    let ok_at_240 = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 3, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::host_i64(240),
    });
    assert!(ok_at_240.is_ok());

    let decline_at_239 = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 3, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig::host_i64(239),
    });
    assert_eq!(
        decline_at_239,
        Err(FactorLayoutDecline::ScratchBudgetExceeded { required_bytes: 240, budget_bytes: 239 })
    );

    // Address cap boundary: max_address_bytes = 239 declines with AddressRangeExceeded.
    let addr_decline = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 3, 2],
        present_unary_axes: vec![0, 1, 2],
        present_pairs: vec![(0, 1), (0, 2), (1, 2)],
        config: FactorLayoutConfig { max_address_bytes: 239, ..FactorLayoutConfig::host_i64(4096) },
    });
    assert_eq!(
        addr_decline,
        Err(FactorLayoutDecline::AddressRangeExceeded { required_bytes: 240, max_address_bytes: 239 })
    );

    // Synthetic product overflow declines cleanly without allocating.
    let overflow = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![u64::MAX, u64::MAX],
        present_unary_axes: Vec::new(),
        present_pairs: vec![(0, 1)],
        config: FactorLayoutConfig::host_i64(u64::MAX),
    });
    assert_eq!(overflow, Err(FactorLayoutDecline::ArithmeticOverflow));

    // Config and request validation errors.
    assert_eq!(
        FactorTableLayout::plan(&FactorLayoutRequest {
            extents: vec![2],
            present_unary_axes: Vec::new(),
            present_pairs: Vec::new(),
            config: FactorLayoutConfig { cell_size_bytes: 0, ..FactorLayoutConfig::host_i64(64) },
        }),
        Err(FactorLayoutDecline::InvalidCellSize(0))
    );
    assert_eq!(
        FactorTableLayout::plan(&FactorLayoutRequest {
            extents: vec![2],
            present_unary_axes: Vec::new(),
            present_pairs: Vec::new(),
            config: FactorLayoutConfig { alignment_bytes: 3, ..FactorLayoutConfig::host_i64(64) },
        }),
        Err(FactorLayoutDecline::InvalidAlignment(3))
    );
    assert_eq!(
        FactorTableLayout::plan(&FactorLayoutRequest {
            extents: vec![2, 2],
            present_unary_axes: Vec::new(),
            present_pairs: vec![(1, 1)],
            config: FactorLayoutConfig::host_i64(64),
        }),
        Err(FactorLayoutDecline::SelfPairNotAllowed(1))
    );
    assert_eq!(
        FactorTableLayout::plan(&FactorLayoutRequest {
            extents: vec![2],
            present_unary_axes: vec![1],
            present_pairs: Vec::new(),
            config: FactorLayoutConfig::host_i64(64),
        }),
        Err(FactorLayoutDecline::AxisOutOfRange { axis: 1, rank: 1 })
    );

    // Missing unary/pair lookups return typed errors.
    let sparse = FactorTableLayout::plan(&FactorLayoutRequest {
        extents: vec![3, 3],
        present_unary_axes: vec![0],
        present_pairs: Vec::new(),
        config: FactorLayoutConfig::host_i64(256),
    })
    .expect("sparse layout");
    assert_eq!(sparse.unary_cell_index(1, 0), Err(FactorIndexError::MissingUnaryAxis(1)));
    assert_eq!(sparse.pair_local_index(0, 0, 1, 0), Err(FactorIndexError::MissingPair(0, 1)));
}
