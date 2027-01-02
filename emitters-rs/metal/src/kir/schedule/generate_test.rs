use super::*;
use radix_kir::ir::Constant;
use radix_kir::{AlignFact, VarId};

fn terms(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

#[test]
fn common_terms_preserve_multiplicity_and_permutation() {
    let mut groups = vec![terms(&["a", "a", "b"]), terms(&["b", "a", "c"])];
    assert_eq!(take_common(&mut groups), terms(&["a", "b"]));
    assert_eq!(groups, vec![terms(&["a"]), terms(&["c"])]);
}

#[test]
fn vector_padding_repeats_last_actual_alternative() {
    let groups = vec![terms(&["a"]), terms(&["b"]), terms(&["c"])];
    assert_eq!(vector(&groups, 0), "int4(a, b, c, c)");
}

#[test]
fn fused_entry_writes_last_tile_and_reduces_to_group_output() {
    let reduction = Reduction {
        counter: VarId(0),
        extent: 2,
        alternatives: vec![vec![Expr::Load {
            from: Place::Buffer {
                param: "table".into(),
                index: Box::new(Expr::u32(0)),
            },
            width: AccessWidth::W1,
            align: AlignFact::Element,
        }]],
    };
    let bounds = ScheduleBounds {
        groups: 1,
        prefix_count: 1,
        prefix_max: 0,
        table_count: 1,
    };
    let source = generate_fused(&reduction, &bounds, 1).expect("bounded fused kernel");
    assert!(source.contains("kernel void scheduled_fused("));
    assert!(source.contains("t [[buffer(0)]]"));
    assert!(source.contains("prefixes [[buffer(1)]]"));
    assert!(source.contains("out [[buffer(2)]]"));
    assert!(source.contains("tile_scratch [[buffer(3)]]"));
    assert!(source.contains("group >= 0u && group < 1u"));
    assert!(source.contains("tile_scratch[(group - 0u) * 2u + lane + 0u] = lane_value"));
    assert!(source.contains("tile_scratch[(group - 0u) * 2u + lane + 128u] = lane_value"));
    assert!(source.contains("out[group] = winner"));
    let loop_position = source.find("for (uint f =").unwrap();
    let write_position = source.find("tile_scratch[(group -").unwrap();
    let reduce_position = source.find("simd_min(v)").unwrap();
    assert!(loop_position < write_position && write_position < reduce_position);
    assert!(generate_fused(&reduction, &bounds, 0).is_err());
    assert!(generate_fused(&reduction, &bounds, 2).is_err());
    let mut misaligned = bounds;
    misaligned.groups = 5;
    assert!(generate_fused(&reduction, &misaligned, 2).is_err());
}

#[test]
fn invalid_extents_and_excess_alternatives_are_refused() {
    assert!(validate_shape(0, 1).is_err());
    assert!(validate_shape(257, 1).is_err());
    assert!(validate_shape(1, 0).is_err());
    assert!(validate_shape(1, 33).is_err());
    assert!(validate_shape(256, 32).is_ok());
}

#[test]
fn non_load_term_is_refused_for_both_schedules() {
    let reduction = Reduction {
        counter: VarId(0),
        extent: 2,
        alternatives: vec![vec![Expr::Const(Constant::Int {
            ty: ScalarType::I32,
            value: 1,
        })]],
    };
    let bounds = ScheduleBounds {
        groups: 1,
        prefix_count: 1,
        prefix_max: 0,
        table_count: 1,
    };
    for paired in [false, true] {
        assert!(generate(&reduction, &bounds, paired).is_err());
    }
}

#[test]
fn index_guard_applies_to_both_schedules() {
    let load = Expr::Load {
        from: Place::Buffer {
            param: "table".into(),
            index: Box::new(Expr::Const(Constant::Int {
                ty: ScalarType::U32,
                value: 1,
            })),
        },
        width: AccessWidth::W1,
        align: AlignFact::Element,
    };
    let reduction = Reduction {
        counter: VarId(0),
        extent: 2,
        alternatives: vec![vec![load]],
    };
    let mut bounds = ScheduleBounds {
        groups: 1,
        prefix_count: 1,
        prefix_max: 0,
        table_count: 1,
    };
    for paired in [false, true] {
        assert!(generate(&reduction, &bounds, paired).is_err());
    }
    bounds.table_count = 2;
    for paired in [false, true] {
        let result = generate(&reduction, &bounds, paired);
        assert!(result.is_ok(), "{result:?}");
    }
}

#[test]
fn producer_keeps_stage_scalar_and_writes_each_coordinate() {
    let reduction = Reduction {
        counter: VarId(0),
        extent: 3,
        alternatives: vec![vec![Expr::Load {
            from: Place::Buffer {
                param: "table".into(),
                index: Box::new(Expr::ScalarOf("start".into())),
            },
            width: AccessWidth::W1,
            align: AlignFact::Element,
        }]],
    };
    let bounds = ScheduleBounds {
        groups: 4,
        prefix_count: 1,
        prefix_max: 0,
        table_count: 1,
    };
    let source = generate_producer(&reduction, &bounds).expect("bounded producer");
    assert!(source.contains("kernel void scheduled_producer("));
    assert!(source.contains("const int start = *(constant int*)((constant uchar*)k_stage)"));
    assert!(source.contains("t[start]"));
    assert!(source.contains("out[group * 3u + lane + 0u]"));
    assert!(source.contains("out[group * 3u + lane + 128u]"));
    assert!(!source.contains("simd_min"));
    assert!(!source.contains("out[group]"));
}

#[test]
fn producer_rejects_scratch_address_overflow() {
    let reduction = Reduction {
        counter: VarId(0),
        extent: 3,
        alternatives: vec![vec![]],
    };
    let bounds = ScheduleBounds {
        groups: u32::MAX,
        prefix_count: 1,
        prefix_max: 0,
        table_count: 1,
    };
    assert!(generate_producer(&reduction, &bounds).is_err());
}
