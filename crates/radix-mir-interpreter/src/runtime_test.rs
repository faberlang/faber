//! Behaviour tests for runtime dispatch paths without an end-to-end source compiler.

use super::*;
use crate::MapKey;
use crate::value::Text;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirFunction, MirFunctionId, MirIntrinsic, MirOperand, MirProgram, MirRuntimeCall, MirType,
    MirValidationContext,
};
use radix_types::{Primitive, TypeTable};

fn eval_collection(op: MirCollectionOp, values: Vec<Value>) -> Result<Value, RunnerError> {
    let types = TypeTable::new();
    let result_ty = types.primitive(Primitive::Value);
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(result_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    let frame = runner.frames.last_mut().unwrap();
    let args = values
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            let id = MirValueId(u32::try_from(index).unwrap());
            frame.values.insert(id, value);
            MirOperand::Value(id)
        })
        .collect();
    runner.eval_runtime_call(
        &MirRuntimeCall {
            intrinsic: MirIntrinsic::Collection(op),
            args,
            return_ty: MirType::semantic(result_ty),
        },
        Span::default(),
    )
}

fn set(values: &[i64]) -> Value {
    Value::Set(Rc::new(RefCell::new(
        values
            .iter()
            .map(|value| Value::Int(*value).to_key(Span::default()).unwrap())
            .collect(),
    )))
}

fn set_members(value: Value) -> Vec<i64> {
    let Value::Set(values) = value else {
        panic!("runtime set operation returned a non-set value")
    };
    let mut values = values
        .borrow()
        .iter()
        .map(|key| match key {
            MapKey::Int(value) => *value,
            MapKey::UInt(value) => i64::try_from(*value).unwrap(),
            _ => panic!("test set unexpectedly contains a non-integer key"),
        })
        .collect::<Vec<_>>();
    values.sort_unstable();
    values
}

#[test]
fn set_algebra_returns_the_expected_sets_without_mutating_its_operands() {
    let left = set(&[1, 2, 3]);
    let right = set(&[3, 4]);
    for (op, expected) in [
        (MirCollectionOp::Union, vec![1, 2, 3, 4]),
        (MirCollectionOp::Intersection, vec![3]),
        (MirCollectionOp::Difference, vec![1, 2]),
        (MirCollectionOp::SymmetricDifference, vec![1, 2, 4]),
    ] {
        assert_eq!(
            set_members(eval_collection(op, vec![left.clone(), right.clone()]).unwrap()),
            expected
        );
    }
    assert_eq!(
        eval_collection(
            MirCollectionOp::IsSubset,
            vec![set(&[1, 2]), set(&[1, 2, 3])]
        )
        .unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        eval_collection(
            MirCollectionOp::IsSuperset,
            vec![left.clone(), set(&[1, 2])]
        )
        .unwrap(),
        Value::Bool(true)
    );
    for (op, a, b, expected) in [
        (
            MirCollectionOp::IsStrictSubset,
            &[1, 2][..],
            &[1, 2, 3][..],
            true,
        ),
        (
            MirCollectionOp::IsStrictSubset,
            &[1, 2][..],
            &[1, 2][..],
            false,
        ),
        (MirCollectionOp::IsStrictSubset, &[][..], &[1][..], true),
        (MirCollectionOp::IsStrictSubset, &[][..], &[][..], false),
        (
            MirCollectionOp::IsStrictSubset,
            &[1, 4][..],
            &[1, 2, 3][..],
            false,
        ),
        (
            MirCollectionOp::IsStrictSuperset,
            &[1, 2, 3][..],
            &[1, 2][..],
            true,
        ),
        (
            MirCollectionOp::IsStrictSuperset,
            &[1, 2][..],
            &[1, 2][..],
            false,
        ),
        (MirCollectionOp::IsStrictSuperset, &[1][..], &[][..], true),
        (MirCollectionOp::IsStrictSuperset, &[][..], &[][..], false),
        (
            MirCollectionOp::IsStrictSuperset,
            &[1, 2, 3][..],
            &[1, 4][..],
            false,
        ),
    ] {
        assert_eq!(
            eval_collection(op, vec![set(a), set(b)]).unwrap(),
            Value::Bool(expected),
            "{op:?}({a:?}, {b:?})"
        );
    }
    assert_eq!(set_members(left), vec![1, 2, 3]);
    assert_eq!(set_members(right), vec![3, 4]);
}

#[test]
#[ignore = "manual size-scaling benchmark; run with --ignored --nocapture"]
fn ascii_length_and_slice_size_scaling_benchmark() {
    use std::hint::black_box;
    use std::time::Instant;

    for size in [1 << 10, 1 << 14, 1 << 18, 1 << 20] {
        let text = Text::new("a".repeat(size));
        let started = Instant::now();
        let mut checksum = 0_usize;
        for index in 0..size {
            checksum = checksum.wrapping_add(black_box(text.scalar_len()));
            checksum = checksum.wrapping_add(
                black_box(crate::text_slice::slice_text_by_characters(
                    &text,
                    index,
                    index + 1,
                ))
                .len(),
            );
        }
        let elapsed = started.elapsed();
        assert_eq!(checksum, size.wrapping_mul(size).wrapping_add(size));
        println!(
            "ascii length+slice: chars={size} calls={} elapsed_us={}",
            size * 2,
            elapsed.as_micros()
        );
    }
}

#[test]
fn interval_intersection_and_union_report_overlaps_and_gaps() {
    let left = interval_value(Value::Int(1), Value::Int(4), false);
    let right = interval_value(Value::Int(3), Value::Int(6), true);
    assert_eq!(
        eval_collection(
            MirCollectionOp::IntervalIntersect,
            vec![left.clone(), right.clone()],
        )
        .unwrap(),
        interval_value(Value::Int(3), Value::Int(4), false)
    );
    assert_eq!(
        eval_collection(MirCollectionOp::IntervalUnion, vec![left, right]).unwrap(),
        interval_value(Value::Int(1), Value::Int(6), true)
    );
    let first = interval_value(Value::Int(1), Value::Int(2), false);
    let second = interval_value(Value::Int(4), Value::Int(5), true);
    assert_eq!(
        eval_collection(
            MirCollectionOp::IntervalIntersect,
            vec![first.clone(), second.clone()],
        )
        .unwrap(),
        Value::Nil
    );
    assert_eq!(
        eval_collection(MirCollectionOp::IntervalUnion, vec![first, second]).unwrap(),
        Value::Nil
    );
}

#[test]
fn text_slice_traps_on_out_of_bounds_and_preserves_valid_slices() {
    let text = || Value::Str(Text::new("aé中".to_owned()));
    assert_eq!(
        eval_collection(
            MirCollectionOp::Slice,
            vec![text(), Value::Int(1), Value::Int(3)],
        )
        .unwrap(),
        Value::Str(Text::new("é中".to_owned()))
    );
    assert_eq!(
        eval_collection(
            MirCollectionOp::Slice,
            vec![text(), Value::Int(3), Value::Int(3)],
        )
        .unwrap(),
        Value::Str(Text::new(String::new()))
    );
    for (start, end) in [(0, 4), (2, 1), (-1, 2)] {
        assert!(
            eval_collection(
                MirCollectionOp::Slice,
                vec![text(), Value::Int(start), Value::Int(end)],
            )
            .is_err(),
            "slice ({start}, {end}) must trap"
        );
    }
}

#[test]
fn list_lift_labels_match_c_runtime() {
    let c = include_str!("../../../runtime/c/faber_elementwise.inc");
    for (op, expected) in [
        (MirLiftOp::Add, "list add"),
        (MirLiftOp::Sub, "list sub"),
        (MirLiftOp::Mul, "list mul"),
        (MirLiftOp::Div, "list div"),
        (MirLiftOp::Lt, "list lt"),
        (MirLiftOp::Gt, "list gt"),
        (MirLiftOp::LtEq, "list lt-eq"),
        (MirLiftOp::GtEq, "list gt-eq"),
        (MirLiftOp::Eq, "list value-eq"),
        (MirLiftOp::NotEq, "list value-not-eq"),
    ] {
        assert_eq!(lista_label(op), expected);
        assert!(
            c.contains(&format!("\"{expected}\"")),
            "missing C label {expected}"
        );
    }
}

#[test]
fn interval_inclusion_evaluates_point_sets_and_extreme_bounds() {
    let range_i64 = |s: i64, e: i64, inc: bool| {
        Value::Tuple(vec![Value::Int(s), Value::Int(e), Value::Bool(inc)])
    };
    let range_u64 = |s: u64, e: u64, inc: bool| {
        Value::Tuple(vec![Value::UInt(s), Value::UInt(e), Value::Bool(inc)])
    };
    let check = |op: MirCollectionOp, a: Value, b: Value, expected: bool| {
        let got = eval_collection(op, vec![a, b]).expect("interval inclusion succeeds");
        assert_eq!(got, Value::Bool(expected), "{op:?}");
    };

    // Mixed inclusive/half-open equal point sets: 1‥5 == 1…4
    check(
        MirCollectionOp::IsSubset,
        range_i64(1, 5, false),
        range_i64(1, 4, true),
        true,
    );
    check(
        MirCollectionOp::IsSuperset,
        range_i64(1, 5, false),
        range_i64(1, 4, true),
        true,
    );
    check(
        MirCollectionOp::IsStrictSubset,
        range_i64(1, 5, false),
        range_i64(1, 4, true),
        false,
    );
    check(
        MirCollectionOp::IsStrictSuperset,
        range_i64(1, 5, false),
        range_i64(1, 4, true),
        false,
    );

    // Proper subset & descending equivalence: 5‥1 == 2…5 ⊂ 1…5
    check(
        MirCollectionOp::IsSubset,
        range_i64(5, 1, false),
        range_i64(2, 5, true),
        true,
    );
    check(
        MirCollectionOp::IsStrictSubset,
        range_i64(5, 1, false),
        range_i64(2, 5, true),
        false,
    );
    check(
        MirCollectionOp::IsStrictSubset,
        range_i64(5, 1, false),
        range_i64(1, 5, true),
        true,
    );
    check(
        MirCollectionOp::IsStrictSuperset,
        range_i64(1, 5, true),
        range_i64(5, 1, false),
        true,
    );

    // Empty ranges
    check(
        MirCollectionOp::IsSubset,
        range_i64(0, 0, false),
        range_i64(5, 5, false),
        true,
    );
    check(
        MirCollectionOp::IsStrictSubset,
        range_i64(0, 0, false),
        range_i64(5, 5, false),
        false,
    );
    check(
        MirCollectionOp::IsStrictSubset,
        range_i64(0, 0, false),
        range_i64(1, 1, true),
        true,
    );
    check(
        MirCollectionOp::IsSubset,
        range_i64(1, 1, true),
        range_i64(0, 0, false),
        false,
    );

    // Overflow-safe signed and unsigned extremes
    check(
        MirCollectionOp::IsSubset,
        range_i64(i64::MIN, i64::MAX, false),
        range_i64(i64::MIN, i64::MAX - 1, true),
        true,
    );
    check(
        MirCollectionOp::IsStrictSubset,
        range_i64(i64::MIN, i64::MAX, false),
        range_i64(i64::MIN, i64::MAX, true),
        true,
    );
    check(
        MirCollectionOp::IsSubset,
        range_u64(0, u64::MAX, false),
        range_u64(0, u64::MAX - 1, true),
        true,
    );
    check(
        MirCollectionOp::IsStrictSubset,
        range_u64(0, u64::MAX, false),
        range_u64(0, u64::MAX, true),
        true,
    );
}

/// Linear text-list join: pieces and separators concatenate in list order with
/// no separator at either end, so an empty list yields the empty text, an empty
/// separator concatenates the pieces directly, and a non-text element traps.
#[test]
fn text_list_join_builds_one_text_in_list_order() {
    let pieces = |items: &[&str]| {
        Value::Array(Rc::new(RefCell::new(
            items
                .iter()
                .map(|item| Value::Str(Text::new((*item).to_owned())))
                .collect::<Vec<_>>(),
        )))
    };
    let separator = |text: &str| Value::Str(Text::new(text.to_owned()));
    let joined = |values: Vec<Value>| match eval_collection(MirCollectionOp::Join, values).unwrap()
    {
        Value::Str(text) => text.as_str().to_owned(),
        other => panic!("join must produce text, got {other:?}"),
    };
    assert_eq!(
        joined(vec![pieces(&["alpha", "beta", "gamma"]), separator(", ")]),
        "alpha, beta, gamma"
    );
    assert_eq!(joined(vec![pieces(&[]), separator(", ")]), "");
    assert_eq!(joined(vec![pieces(&["solus"]), separator(", ")]), "solus");
    assert_eq!(joined(vec![pieces(&["ab", "cd"]), separator("")]), "abcd");
    assert_eq!(
        joined(vec![
            pieces(&["\u{3b1}", "\u{3b2}", "\u{3b3}"]),
            separator(" ")
        ]),
        "\u{3b1} \u{3b2} \u{3b3}"
    );
    let mixed = pieces(&["a", "b"]);
    if let Value::Array(cell) = &mixed {
        cell.borrow_mut()[1] = Value::Int(7);
    }
    assert!(
        eval_collection(MirCollectionOp::Join, vec![mixed, separator(", ")]).is_err(),
        "a non-text element must trap"
    );
}
