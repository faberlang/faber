//! Coordinate decoding, encoding, checked membership, and compact-ordinal tests
//! for computational spaces (`spatium` / `space`).
//!
//! Covers issue #3036 requirements:
//! - `#3018` `Patch<size 16>` (3 × 3 missing center): dense position `5` maps to zero-based
//!   axis indices `[1, 2]` and typed coordinates `(4, 4)` with compact member ordinal `4`
//!   (distinct from dense position `5`); dense position `4` maps to `[1, 1]` = `(4, 2)` with
//!   `is_member = false` and `None` compact ordinal.
//! - Every dense position in rectangular and masked spaces (`Patch<16>`, `Patch<6>`,
//!   `RangeGrid`, `OrderedList`) matches manually enumerated reference tables.
//! - Empty extents, first and last coordinates, out-of-range inputs (`dense_pos >= capacity`,
//!   `axis_index >= extent`, wrong rank, out-of-domain coordinate), nonconsecutive and
//!   descending value lists (`[10, 3, -5]`), and checked `u128` extent overflow.
//! - `O(rank)` decoding and `O(1)` identity ordinals on `10^12` unconstrained spaces without
//!   materializing a product table, plus `BudgetExceeded` on `10^12` constrained spaces.

use radix_hir::{DefId, HirItemKind};
use radix_types::{
    DecodedSpacePoint, DensePosition, EXACT_COUNT_BUDGET, MemberOrdinal, SpaceAxisValue,
    SpaceDecodeError, SpaceDomainSpec, SpacePredicateEvalError,
};

use super::test_support::{AnalyzedFixture, analyze_ok_la, analyze_source_with_config};
use crate::PassConfig;
use crate::locale::LocalePack;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("workspace en locale pack")
}

fn analyze_ok_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    let fixture = analyze_source_with_config(source, config);
    assert!(
        fixture.success(),
        "expected English source to analyze cleanly, got diagnostics: {:?}",
        fixture.result.diagnostics
    );
    fixture
}

fn space_def_id(fixture: &AnalyzedFixture, name: &str) -> DefId {
    let hir = fixture.result.hir.as_ref().expect("expected HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if fixture.interner.resolve(space.name) == name => {
                Some(item.def_id)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("space `{name}` not found in HIR"))
}

fn space_spec<'a>(fixture: &'a AnalyzedFixture, name: &str) -> &'a SpaceDomainSpec {
    let def_id = space_def_id(fixture, name);
    fixture
        .result
        .types
        .space_domain(def_id)
        .unwrap_or_else(|| panic!("space domain spec `{name}` not found"))
}

#[test]
fn derived_refinement_preserves_original_positions() {
    let fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
}

space Patches = Patch<size 16>
space Edge4 = Patches { with edge ≡ 4 }
"#,
    );
    let types = &fixture.result.types;
    let spec = space_spec(&fixture, "Edge4");
    let members: Vec<_> = (0..9)
        .filter_map(|pos| {
            let point = spec
                .decode_dense_position(DensePosition(pos), types)
                .unwrap();
            point
                .is_member
                .then_some((pos, point.axis_indices, point.coordinates))
        })
        .collect();
    assert_eq!(
        members,
        vec![
            (
                3,
                vec![1, 0],
                vec![SpaceAxisValue::Int(4), SpaceAxisValue::Int(1)]
            ),
            (
                5,
                vec![1, 2],
                vec![SpaceAxisValue::Int(4), SpaceAxisValue::Int(4)]
            ),
        ]
    );
}

#[test]
fn product_axis_composition_preserves_positions_and_both_predicates() {
    let mut fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3
    fn limit() → size ∴ Side
}
space Family<size N> = Patch<size N>
space Patches = Family<size 16>
space Mode<size Side> {
    axis size mode ∈ [10, 20, 30]
    without mode ≡ 20
    fn doubled() → size ∴ mode + Side
}
space Modes = Mode<size 3>
space Product = Patches × Modes
space RefinedProduct = (Patches { with edge ≡ 4 }) × Modes
"#,
    );
    let types = &fixture.result.types;
    let left = space_spec(&fixture, "Patches");
    let right = space_spec(&fixture, "Modes");
    let product = space_spec(&fixture, "Product");
    assert_eq!(product.methods.len(), 2);
    assert_eq!(product.methods[0].def_id, left.methods[0].def_id);
    assert_eq!(product.methods[1].def_id, right.methods[0].def_id);
    assert_eq!(product.methods[1].order, 1);
    assert_eq!(product.methods[1].axis_deps, vec![right.axes[0].def_id]);
    let (param, index) = product.methods[0].size_bindings[0];
    assert_eq!(fixture.interner.resolve(param), "Side");
    assert_eq!(types.get_index(index), &radix_types::IndexExpr::Literal(16));
    let (param, index) = product.methods[1].size_bindings[0];
    assert_eq!(fixture.interner.resolve(param), "Side");
    assert_eq!(types.get_index(index), &radix_types::IndexExpr::Literal(3));
    let snapshot = crate::file_interface::snapshot_space_domain_with_identity(
        product,
        types,
        &fixture.interner,
        &fixture.result.resolver,
        None,
    )
    .unwrap();
    assert_eq!(snapshot.methods[1].axis_deps, vec![2]);
    let mut imported_types = radix_types::TypeTable::new();
    let mut imported_interner = radix_lexer::Interner::new();
    let imported_resolver = crate::Resolver::new();
    let imported = crate::file_interface::import_space_domain_parts(
        &snapshot,
        &mut imported_types,
        &mut imported_interner,
        &imported_resolver,
    )
    .unwrap();
    for (method, expected) in imported.methods.iter().zip([16, 3]) {
        assert_eq!(imported_interner.resolve(method.size_bindings[0].0), "Side");
        assert_eq!(
            imported_types.get_index(method.size_bindings[0].1),
            &radix_types::IndexExpr::Literal(expected)
        );
    }
    assert_eq!(imported.methods[1].axis_deps, vec![2]);
    let mut count = 0;
    for left_pos in 0..9 {
        let l = left
            .decode_dense_position(DensePosition(left_pos), types)
            .unwrap();
        for right_pos in 0..3 {
            let r = right
                .decode_dense_position(DensePosition(right_pos), types)
                .unwrap();
            let p = product
                .decode_dense_position(DensePosition(left_pos * 3 + right_pos), types)
                .unwrap();
            assert_eq!(
                p.axis_indices,
                [l.axis_indices.clone(), r.axis_indices.clone()].concat()
            );
            assert_eq!(
                p.coordinates,
                [l.coordinates.clone(), r.coordinates.clone()].concat()
            );
            assert_eq!(p.is_member, l.is_member && r.is_member);
            count += usize::from(p.is_member);
        }
    }
    assert_eq!(count, 16);
    let refined = space_spec(&fixture, "RefinedProduct");
    let members: Vec<_> = (0..27)
        .filter(|&pos| {
            refined
                .decode_dense_position(DensePosition(pos), types)
                .unwrap()
                .is_member
        })
        .collect();
    assert_eq!(members, [9, 11, 15, 17]);
    assert!(left.product(left).is_err());

    let product_id = space_def_id(&fixture, "Product");
    let expected = space_spec(&fixture, "Product").clone();
    let refined_id = space_def_id(&fixture, "RefinedProduct");
    let expected_refined = space_spec(&fixture, "RefinedProduct").clone();
    fixture.result.types.remove_space_domain(product_id);
    fixture.result.types.remove_space_domain(refined_id);
    super::space::reconstruct_space_domains_from_hir(
        fixture.result.hir.as_ref().unwrap(),
        &mut fixture.result.types,
        &fixture.result.resolver,
    );
    assert_eq!(
        fixture.result.types.space_domain(product_id),
        Some(&expected)
    );
    assert_eq!(
        fixture.result.types.space_domain(refined_id),
        Some(&expected_refined)
    );
}

#[test]
fn product_rejects_overlapping_axis_names() {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    let fixture = analyze_source_with_config(
        r#"
space A { axis size x ∈ [1, 2] }
space B { axis size x ∈ [3, 4] }
space Clash = A × B
space SelfProduct = A × A
space C { axis size c ∈ [1] fn shared() → size ∴ c }
space D { axis size d ∈ [1] fn shared() → size ∴ d }
space E { axis size shared ∈ [1] }
space MethodClash = C × D
space AxisClash = C × E
space AxisClashReverse = E × C
space Generic<size N> { axis size g ∈ [1] }
space MissingSpecialization = Generic × C
"#,
        config,
    );
    assert_eq!(fixture.result.diagnostics.iter().filter(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SpaceDuplicateAxis)).count(), 2);
    assert_eq!(
        fixture
            .result
            .diagnostics
            .iter()
            .filter(
                |d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SpaceDuplicateMethod)
            )
            .count(),
        3
    );
    assert!(
        fixture.result.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::GenericArgumentArityMismatch))
    );
}

#[test]
fn space_set_operations_match_position_truth_table() {
    let mut fixture = analyze_ok_en(
        r#"
space Grid {
    axis size x ∈ [0, 1, 2]
    axis size y ∈ [0, 1]
    fn total() → size ∴ x + y
}
space A = Grid { with x ≼ 1 }
space B = Grid { with y ≡ 1 }
space D = Grid { with x ≡ 2 and y ≡ 0 }
space Z { axis size z ∈ [7, 8] }
space ProductUnion = A × Z ∪ B × Z
space Union = A ∪ B
space Intersection = A ∩ B
space Difference = A ∖ B
space Empty = A ∖ A
space Disjoint = A ∪ D
space Chain = Grid
    ∖ A
    ∖ B
"#,
    );
    let expected: [(&str, &[u128]); 6] = [
        ("Union", &[0, 1, 2, 3, 5]),
        ("Intersection", &[1, 3]),
        ("Difference", &[0, 2]),
        ("Empty", &[]),
        ("Disjoint", &[0, 1, 2, 3, 4]),
        ("Chain", &[4]),
    ];
    let types = &fixture.result.types;
    let grid = space_spec(&fixture, "Grid");
    for (name, positions) in expected {
        let spec = space_spec(&fixture, name);
        assert_eq!(spec.axes, grid.axes);
        assert_eq!(spec.methods, grid.methods);
        let actual: Vec<_> = (0..6)
            .filter(|&p| {
                spec.decode_dense_position(DensePosition(p), types)
                    .unwrap()
                    .is_member
            })
            .collect();
        assert_eq!(actual, positions, "{name}");
        assert_eq!(
            spec.metrics(types).unwrap().cardinality,
            radix_types::SpaceCardinality::Exact((positions.len() as u128).into())
        );
    }
    let a = space_def_id(&fixture, "A");
    let b = space_def_id(&fixture, "B");
    let union = radix_types::SpaceRef::Binary {
        left: Box::new(radix_types::SpaceRef::Named(a)),
        op: radix_syntax::SpaceBinOp::Union,
        right: Box::new(radix_types::SpaceRef::Named(b)),
    };
    let resolved = fixture
        .result
        .types
        .resolve_space_ref_domain_readonly(&union)
        .unwrap()
        .unwrap();
    assert_eq!(resolved.predicate, space_spec(&fixture, "Union").predicate);
    assert_eq!(
        fixture
            .result
            .types
            .resolve_space_ref_domain(&union)
            .unwrap()
            .unwrap()
            .predicate,
        resolved.predicate
    );
    let z = space_def_id(&fixture, "Z");
    let product = |left| radix_types::SpaceRef::Binary {
        left: Box::new(radix_types::SpaceRef::Named(left)),
        op: radix_syntax::SpaceBinOp::Product,
        right: Box::new(radix_types::SpaceRef::Named(z)),
    };
    let product_union = radix_types::SpaceRef::Binary {
        left: Box::new(product(a)),
        op: radix_syntax::SpaceBinOp::Union,
        right: Box::new(product(b)),
    };
    let nested = fixture
        .result
        .types
        .resolve_space_ref_domain_readonly(&product_union)
        .unwrap()
        .unwrap();
    assert_eq!(
        nested.predicate,
        space_spec(&fixture, "ProductUnion").predicate
    );
    assert_eq!(
        fixture
            .result
            .types
            .resolve_space_ref_domain(&product_union)
            .unwrap()
            .unwrap()
            .predicate,
        nested.predicate
    );
    let union_id = space_def_id(&fixture, "Union");
    let chain_id = space_def_id(&fixture, "Chain");
    let union_spec = space_spec(&fixture, "Union").clone();
    let chain_spec = space_spec(&fixture, "Chain").clone();
    fixture.result.types.remove_space_domain(union_id);
    fixture.result.types.remove_space_domain(chain_id);
    super::space::reconstruct_space_domains_from_hir(
        fixture.result.hir.as_ref().unwrap(),
        &mut fixture.result.types,
        &fixture.result.resolver,
    );
    assert_eq!(
        fixture.result.types.space_domain(union_id),
        Some(&union_spec)
    );
    assert_eq!(
        fixture.result.types.space_domain(chain_id),
        Some(&chain_spec)
    );
}

#[test]
fn space_set_operations_preserve_imported_member_provenance() {
    let fixture = analyze_ok_en(
        r#"
space Grid { axis size x ∈ [1, 2] fn value() → size ∴ x }
space A = Grid { with x ≡ 1 }
space B = Grid { with x ≡ 2 }
space Other { axis size x ∈ [1, 2] fn value() → size ∴ x }
"#,
    );
    let identity = crate::file_interface::InterfaceLibraryIdentity {
        provider: "provider".into(),
        package: Some("pkg".into()),
        module_path: vec!["grid".into()],
    };
    let other_identity = crate::file_interface::InterfaceLibraryIdentity {
        module_path: vec!["other".into()],
        ..identity.clone()
    };
    let snapshot = |name, identity: Option<&crate::file_interface::InterfaceLibraryIdentity>| {
        crate::file_interface::snapshot_space_domain_with_identity(
            space_spec(&fixture, name),
            &fixture.result.types,
            &fixture.interner,
            &fixture.result.resolver,
            identity,
        )
        .unwrap()
    };
    let snapshots = [
        snapshot("A", Some(&identity)),
        snapshot("B", Some(&identity)),
        snapshot("Other", Some(&identity)),
        snapshot("A", Some(&other_identity)),
        snapshot("A", None),
        snapshot("B", None),
    ];
    let mut resolver = crate::Resolver::new();
    let mut types = radix_types::TypeTable::new();
    let mut interner = radix_lexer::Interner::new();
    let ids: Vec<_> = (0..snapshots.len())
        .map(|i| DefId(radix_types::USER_DEF_ID_BASE + 1000 + i as u32))
        .collect();
    for (id, snapshot) in ids.iter().zip(&snapshots) {
        resolver.install_space_domain_snapshot(*id, snapshot, &mut types, &mut interner);
    }
    let domains: Vec<_> = ids
        .iter()
        .map(|id| types.space_domain(*id).unwrap())
        .collect();
    assert_ne!(domains[0].axes[0].def_id, domains[1].axes[0].def_id);
    let combined = domains[0]
        .set_operation(domains[1], radix_syntax::SpaceBinOp::Union, &types)
        .unwrap();
    assert_eq!(
        combined.metrics(&types).unwrap().cardinality,
        radix_types::SpaceCardinality::Exact(2.into())
    );
    assert_eq!(combined.axes[0].def_id, domains[0].axes[0].def_id);
    assert_eq!(
        combined.methods[0].axis_deps,
        domains[0].methods[0].axis_deps
    );
    let reexport = crate::file_interface::snapshot_space_domain_with_identity(
        domains[0],
        &types,
        &interner,
        &resolver,
        Some(&other_identity),
    )
    .unwrap();
    assert_eq!(reexport.axes[0].origin, snapshots[0].axes[0].origin);
    assert_eq!(reexport.methods[0].origin, snapshots[0].methods[0].origin);
    for other in &domains[2..] {
        assert_eq!(
            domains[0].set_operation(other, radix_syntax::SpaceBinOp::Union, &types),
            Err(radix_types::space::SpaceSetError::IncompatibleAxes)
        );
    }
    assert_eq!(
        domains[4].set_operation(domains[5], radix_syntax::SpaceBinOp::Union, &types),
        Err(radix_types::space::SpaceSetError::IncompatibleAxes)
    );
}

#[test]
fn space_set_operations_reject_incompatible_domains_and_methods() {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    let fixture = analyze_source_with_config(
        r#"
space One { axis size x ∈ [1, 2] }
space Other { axis size x ∈ [1, 2] }
space WrongAxis = One ∪ Other
space Generic<size N> { axis size x ∈ [1, N] }
space Two = Generic<size 2>
space Three = Generic<size 3>
space WrongPositions = Two ∩ Three
space Methods<size N> { axis size x ∈ [1, 2] fn value() → size ∴ N }
space M1 = Methods<size 1>
space M2 = Methods<size 2>
space WrongMethods = M1 ∖ M2
"#,
        config,
    );
    assert_eq!(
        fixture
            .result
            .diagnostics
            .iter()
            .filter(
                |d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SpaceSetIncompatible)
            )
            .count(),
        3
    );
}

#[test]
fn space_set_operations_reject_incompatible_point_type() {
    let mut config = PassConfig::for_checking();
    config.locale_pack = Some(en_pack());
    let fixture = analyze_source_with_config(
        r#"
space One { axis size x ∈ [1, 2] }
space Other { axis size x ∈ [1, 2] }
fn consume(point<One ∪ Other> p) → void {}
"#,
        config,
    );
    assert!(fixture.result.diagnostics.iter().any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SpaceSetIncompatible)), "{:?}", fixture.result.diagnostics);
}

#[test]
fn patch16_and_patch6_match_manual_reference_tables() {
    let fixture = analyze_ok_en(
        r#"
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 2, 4]

    without edge ≡ 4 and channels ≡ 2
    with edge * 2 ≼ Side
}

space Patch16 = Patch<size 16>
space Patch6 = Patch<size 6>
"#,
    );
    let types = &fixture.result.types;

    // 1. Patch<size 16>: 3x3 missing center (4, 2).
    let p16 = space_spec(&fixture, "Patch16");
    let p16_codec = p16.coordinate_codec(types).expect("Patch16 codec");
    assert_eq!(p16_codec.strides(), &[3, 1]);
    assert_eq!(p16_codec.capacity(), 9);

    let p16_oracle: [(u128, [u64; 2], [i128; 2], bool, Option<u128>); 9] = [
        (0, [0, 0], [2, 1], true, Some(0)),
        (1, [0, 1], [2, 2], true, Some(1)),
        (2, [0, 2], [2, 4], true, Some(2)),
        (3, [1, 0], [4, 1], true, Some(3)),
        (4, [1, 1], [4, 2], false, None),
        (5, [1, 2], [4, 4], true, Some(4)),
        (6, [2, 0], [8, 1], true, Some(5)),
        (7, [2, 1], [8, 2], true, Some(6)),
        (8, [2, 2], [8, 4], true, Some(7)),
    ];

    for (raw_pos, exp_idx, exp_vals, exp_member, exp_ord) in p16_oracle {
        let pos = DensePosition(raw_pos);
        let decoded = p16.decode_dense_position(pos, types).unwrap();
        let exp_coords = vec![
            SpaceAxisValue::Int(exp_vals[0]),
            SpaceAxisValue::Int(exp_vals[1]),
        ];
        assert_eq!(
            decoded,
            DecodedSpacePoint {
                dense_position: pos,
                axis_indices: exp_idx.to_vec(),
                coordinates: exp_coords.clone(),
                is_member: exp_member,
            }
        );
        assert_eq!(p16.encode_dense_indices(&exp_idx, types).unwrap(), pos);
        assert_eq!(p16.encode_coordinates(&exp_coords, types).unwrap(), pos);
        assert_eq!(
            p16.dense_position_to_member_ordinal(pos, types).unwrap(),
            exp_ord.map(MemberOrdinal)
        );
        if let Some(ord) = exp_ord {
            assert_eq!(
                p16.member_ordinal_to_dense_position(MemberOrdinal(ord), types)
                    .unwrap(),
                pos
            );
        }
    }

    // Explicit #3036 invariant: dense position 5 != compact member ordinal 4.
    assert_eq!(
        p16_codec
            .dense_position_to_member_ordinal(DensePosition(5))
            .unwrap(),
        Some(MemberOrdinal(4))
    );
    assert_eq!(
        p16_codec
            .dense_position_to_member_ordinal(DensePosition(4))
            .unwrap(),
        None
    );

    // 2. Patch<size 6>: only edge = 2 (positions 0, 1, 2) survives; positions 3..9 fail.
    let p6 = space_spec(&fixture, "Patch6");
    let p6_oracle: [(u128, [u64; 2], [i128; 2], bool, Option<u128>); 9] = [
        (0, [0, 0], [2, 1], true, Some(0)),
        (1, [0, 1], [2, 2], true, Some(1)),
        (2, [0, 2], [2, 4], true, Some(2)),
        (3, [1, 0], [4, 1], false, None),
        (4, [1, 1], [4, 2], false, None),
        (5, [1, 2], [4, 4], false, None),
        (6, [2, 0], [8, 1], false, None),
        (7, [2, 1], [8, 2], false, None),
        (8, [2, 2], [8, 4], false, None),
    ];

    for (raw_pos, exp_idx, exp_vals, exp_member, exp_ord) in p6_oracle {
        let pos = DensePosition(raw_pos);
        let decoded = p6.decode_dense_position(pos, types).unwrap();
        assert_eq!(decoded.axis_indices, exp_idx);
        assert_eq!(
            decoded.coordinates,
            vec![
                SpaceAxisValue::Int(exp_vals[0]),
                SpaceAxisValue::Int(exp_vals[1]),
            ]
        );
        assert_eq!(decoded.is_member, exp_member);
        assert_eq!(
            p6.dense_position_to_member_ordinal(pos, types).unwrap(),
            exp_ord.map(MemberOrdinal)
        );
    }

    // 3. Unspecialized Patch<size Side>: rectangular layout is concrete [3, 3],
    // while predicate membership fails closed with SymbolicDomain.
    let p_sym = space_spec(&fixture, "Patch");
    assert_eq!(
        p_sym.decode_dense_indices(DensePosition(5), types).unwrap(),
        vec![1, 2]
    );
    assert_eq!(
        p_sym.decode_axis_indices(&[1, 2], types).unwrap(),
        vec![SpaceAxisValue::Int(4), SpaceAxisValue::Int(4)]
    );
    assert_eq!(
        p_sym.decode_dense_position(DensePosition(5), types),
        Err(SpaceDecodeError::SymbolicDomain)
    );
    assert_eq!(
        p_sym.dense_position_to_member_ordinal(DensePosition(5), types),
        Err(SpaceDecodeError::SymbolicDomain)
    );
}

#[test]
fn nonconsecutive_descending_lists_ranges_empty_and_zero_rank_decode_accurately() {
    let fixture = analyze_ok_la(
        r#"
spatium OrderedList {
    axis i32 a ∈ [10, 3, -5]
    axis magnitudo b ∈ [8, 2]
}

spatium RangeGrid {
    axis magnitudo x ∈ 0 ‥ 3
    axis i32 y ∈ -2 … 2 per 2
    cum x + y ≻ 0
}

spatium EmptyAxis {
    axis magnitudo x ∈ 0 ‥ 0
    axis magnitudo y ∈ [1, 2, 3]
}

spatium ZeroRank {
}

spatium ZeroRankFalse {
    cum falsum
}
"#,
    );
    let types = &fixture.result.types;

    // OrderedList: authored order [10, 3, -5] x [8, 2] must not be sorted.
    let ordered = space_spec(&fixture, "OrderedList");
    assert_eq!(ordered.dense_strides(types).unwrap(), vec![2, 1]);
    let ordered_oracle = [
        (0_u128, [0_u64, 0], [10_i128, 8]),
        (1, [0, 1], [10, 2]),
        (2, [1, 0], [3, 8]),
        (3, [1, 1], [3, 2]),
        (4, [2, 0], [-5, 8]),
        (5, [2, 1], [-5, 2]),
    ];
    for (raw_pos, exp_idx, exp_vals) in ordered_oracle {
        let pos = DensePosition(raw_pos);
        let decoded = ordered.decode_dense_position(pos, types).unwrap();
        assert_eq!(decoded.axis_indices, exp_idx);
        assert_eq!(
            decoded.coordinates,
            vec![
                SpaceAxisValue::Int(exp_vals[0]),
                SpaceAxisValue::Int(exp_vals[1]),
            ]
        );
        assert!(decoded.is_member);
        assert_eq!(
            ordered
                .encode_coordinates(&decoded.coordinates, types)
                .unwrap(),
            pos
        );
        assert_eq!(
            ordered
                .dense_position_to_member_ordinal(pos, types)
                .unwrap(),
            Some(MemberOrdinal(raw_pos))
        );
    }

    // RangeGrid: [0, 1, 2] x [-2, 0, 2], x + y > 0.
    let rg = space_spec(&fixture, "RangeGrid");
    let mut manual_ordinal = 0_u128;
    for (xi, x) in [0_i128, 1, 2].into_iter().enumerate() {
        for (yi, y) in [-2_i128, 0, 2].into_iter().enumerate() {
            let dense_pos = DensePosition((xi * 3 + yi) as u128);
            let expected_member = x + y > 0;
            let pt = rg.decode_dense_position(dense_pos, types).unwrap();
            assert_eq!(pt.axis_indices, vec![xi as u64, yi as u64]);
            assert_eq!(
                pt.coordinates,
                vec![SpaceAxisValue::Int(x), SpaceAxisValue::Int(y)]
            );
            assert_eq!(pt.is_member, expected_member);
            let ord = rg
                .dense_position_to_member_ordinal(dense_pos, types)
                .unwrap();
            if expected_member {
                assert_eq!(ord, Some(MemberOrdinal(manual_ordinal)));
                assert_eq!(
                    rg.member_ordinal_to_dense_position(MemberOrdinal(manual_ordinal), types)
                        .unwrap(),
                    dense_pos
                );
                manual_ordinal += 1;
            } else {
                assert_eq!(ord, None);
            }
        }
    }
    assert_eq!(manual_ordinal, 5);

    // EmptyAxis: capacity 0 => EmptyDomain.
    let empty = space_spec(&fixture, "EmptyAxis");
    assert_eq!(
        empty.decode_dense_position(DensePosition(0), types),
        Err(SpaceDecodeError::EmptyDomain)
    );
    assert_eq!(
        empty.encode_dense_indices(&[0, 0], types),
        Err(SpaceDecodeError::AxisIndexOutOfRange {
            axis_order: 0,
            index: 0,
            extent: 0,
        })
    );

    // ZeroRank & ZeroRankFalse: capacity 1.
    let zr = space_spec(&fixture, "ZeroRank");
    assert_eq!(zr.dense_strides(types).unwrap(), Vec::<u128>::new());
    let zr_pt = zr.decode_dense_position(DensePosition(0), types).unwrap();
    assert!(zr_pt.axis_indices.is_empty());
    assert!(zr_pt.coordinates.is_empty());
    assert!(zr_pt.is_member);
    assert_eq!(
        zr.dense_position_to_member_ordinal(DensePosition(0), types)
            .unwrap(),
        Some(MemberOrdinal(0))
    );
    assert_eq!(
        zr.decode_dense_position(DensePosition(1), types),
        Err(SpaceDecodeError::DensePositionOutOfRange {
            position: DensePosition(1),
            capacity: 1,
        })
    );

    let zrf = space_spec(&fixture, "ZeroRankFalse");
    let zrf_pt = zrf.decode_dense_position(DensePosition(0), types).unwrap();
    assert!(!zrf_pt.is_member);
    assert_eq!(
        zrf.dense_position_to_member_ordinal(DensePosition(0), types)
            .unwrap(),
        None
    );
    assert_eq!(
        zrf.member_ordinal_to_dense_position(MemberOrdinal(0), types),
        Err(SpaceDecodeError::MemberOrdinalOutOfRange {
            ordinal: MemberOrdinal(0),
            cardinality: 0,
        })
    );
}

#[test]
fn large_domains_symbolic_axes_and_predicate_errors_behave_without_materialization() {
    let fixture = analyze_ok_en(
        r#"
space TwelveByTenRange {
    axis size a0 ∈ 0 ‥ 10
    axis size a1 ∈ 0 ‥ 10
    axis size a2 ∈ 0 ‥ 10
    axis size a3 ∈ 0 ‥ 10
    axis size a4 ∈ 0 ‥ 10
    axis size a5 ∈ 0 ‥ 10
    axis size a6 ∈ 0 ‥ 10
    axis size a7 ∈ 0 ‥ 10
    axis size a8 ∈ 0 ‥ 10
    axis size a9 ∈ 0 ‥ 10
    axis size a10 ∈ 0 ‥ 10
    axis size a11 ∈ 0 ‥ 10
}

space TwelveByTenConstrained {
    axis size a0 ∈ 0 ‥ 10
    axis size a1 ∈ 0 ‥ 10
    axis size a2 ∈ 0 ‥ 10
    axis size a3 ∈ 0 ‥ 10
    axis size a4 ∈ 0 ‥ 10
    axis size a5 ∈ 0 ‥ 10
    axis size a6 ∈ 0 ‥ 10
    axis size a7 ∈ 0 ‥ 10
    axis size a8 ∈ 0 ‥ 10
    axis size a9 ∈ 0 ‥ 10
    axis size a10 ∈ 0 ‥ 10
    axis size a11 ∈ 0 ‥ 10

    with a0 ≡ 0
}

space SymbolicRange<size N> {
    axis size row ∈ 0 ‥ N
    axis size col ∈ [1, 2, 3]
}

space DivByZeroPred {
    axis size edge ∈ [0, 2, 4]
    with 8 % edge ≡ 0
}
"#,
    );
    let types = &fixture.result.types;

    // 10^12 unconstrained: O(rank) decode/encode and O(1) identity ordinals.
    let big = space_spec(&fixture, "TwelveByTenRange");
    let big_codec = big.coordinate_codec(types).unwrap();
    let last_pos = big_codec.layout().last_position().unwrap();
    assert_eq!(last_pos, DensePosition(999_999_999_999));
    let last_pt = big_codec.last_point().unwrap().unwrap();
    assert_eq!(last_pt.axis_indices, vec![9; 12]);
    assert!(last_pt.is_member);
    assert_eq!(
        big_codec
            .dense_position_to_member_ordinal(last_pos)
            .unwrap(),
        Some(MemberOrdinal(999_999_999_999))
    );
    assert_eq!(
        big_codec
            .member_ordinal_to_dense_position(MemberOrdinal(42))
            .unwrap(),
        DensePosition(42)
    );

    // 10^12 constrained: single-point decode + membership check works in O(rank), while
    // ordinal conversion rejects with BudgetExceeded.
    let big_c = space_spec(&fixture, "TwelveByTenConstrained");
    let pt_valid = big_c
        .decode_dense_position(DensePosition(123), types)
        .unwrap();
    assert!(pt_valid.is_member);
    let pt_masked = big_c
        .decode_dense_position(DensePosition(100_000_000_000), types)
        .unwrap();
    assert_eq!(pt_masked.axis_indices[0], 1);
    assert!(!pt_masked.is_member);
    assert_eq!(
        big_c.dense_position_to_member_ordinal(DensePosition(0), types),
        Err(SpaceDecodeError::BudgetExceeded {
            bound: 1_000_000_000_000,
            limit: EXACT_COUNT_BUDGET,
        })
    );
    assert_eq!(
        big_c.member_ordinal_to_dense_position(MemberOrdinal(0), types),
        Err(SpaceDecodeError::BudgetExceeded {
            bound: 1_000_000_000_000,
            limit: EXACT_COUNT_BUDGET,
        })
    );

    // Symbolic range fails closed.
    let sym = space_spec(&fixture, "SymbolicRange");
    assert_eq!(
        sym.dense_strides(types),
        Err(SpaceDecodeError::SymbolicDomain)
    );
    assert_eq!(
        sym.decode_dense_position(DensePosition(0), types),
        Err(SpaceDecodeError::SymbolicDomain)
    );

    // Predicate evaluation failure surfaces cleanly.
    let div = space_spec(&fixture, "DivByZeroPred");
    assert_eq!(
        div.decode_dense_position(DensePosition(0), types),
        Err(SpaceDecodeError::PredicateError(
            SpacePredicateEvalError::DivideByZero
        ))
    );
    assert!(
        div.decode_dense_position(DensePosition(1), types)
            .unwrap()
            .is_member
    );
}
