//! Behaviour tests for runtime dispatch paths without an end-to-end source compiler.

use super::*;
use crate::value::Text;
use crate::{MapKey, MirLocalId, MirPlace};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirOperand, MirProgram, MirRuntimeCall,
    MirType, MirValidationContext,
};
use radix_types::{Primitive, TypeTable};

#[test]
fn float_sum_accumulates_f32_elements_wide_at_large_extent() {
    const ELEMENT_COUNT: u32 = (1 << 25) + 1;
    let count = usize::try_from(ELEMENT_COUNT).unwrap();
    let total = sum_float_values(
        std::iter::repeat_with(|| Value::Float(1.0)).take(count),
        Span::default(),
    )
    .expect("large f32 sum must succeed");

    #[allow(clippy::cast_possible_truncation)]
    let got = total as f32;
    #[allow(clippy::cast_possible_truncation)]
    let expected = f64::from(ELEMENT_COUNT) as f32;
    assert_eq!(got.to_bits(), expected.to_bits());
    assert_eq!(got, 33_554_432.0);
}

#[test]
fn float_sum_accumulator_rounds_exact_binary64_totals_once() {
    let cancel = sum_float_values([1.0e16, 1.0, -1.0e16].map(Value::Float), Span::default())
        .expect("finite binary64 cancellation sum");
    assert_eq!(cancel, 1.0);

    let tie_even = sum_float_values([1.0, 2.0_f64.powi(-53)].map(Value::Float), Span::default())
        .expect("binary64 halfway sum");
    assert_eq!(tie_even.to_bits(), 1.0_f64.to_bits());
    let above_tie = sum_float_values(
        [1.0, 2.0_f64.powi(-53), 2.0_f64.powi(-53)].map(Value::Float),
        Span::default(),
    )
    .expect("binary64 sum above halfway");
    assert_eq!(above_tie.to_bits(), (1.0_f64 + f64::EPSILON).to_bits());

    let subnormal = sum_float_values(
        [f64::from_bits(1), f64::from_bits(1)].map(Value::Float),
        Span::default(),
    )
    .expect("subnormal exact sum");
    assert_eq!(subnormal.to_bits(), 2);
}

fn eval_collection(op: MirCollectionOp, values: Vec<Value>) -> Result<Value, RunnerError> {
    let types = TypeTable::new();
    let result_ty = types.primitive(Primitive::Valor);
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

#[test]
fn map_key_snapshot_restores_nonnegative_signed_integer_carriers() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Numerus);
    let text = types.primitive(Primitive::Textus);
    let map_ty = types.intern(Type::Map(integer, text));
    let array_ty = types.intern(Type::Array(integer));
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: MirType::semantic(map_ty),
            mutable: false,
            span: Span::default(),
        }],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(array_ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    let mut map = FxHashMap::default();
    map.insert(MapKey::UInt(0), Value::Str("zero".into()));
    map.insert(MapKey::UInt(2), Value::Str("two".into()));
    let mut host = crate::host::BufferHost::default();
    let mut runner = crate::Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.frames.last_mut().expect("active test frame").locals[0] =
        Some(Value::Map(Rc::new(RefCell::new(map))));

    let snapshot = runner
        .eval_runtime_call(
            &MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Keys),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: MirType::semantic(array_ty),
            },
            Span::default(),
        )
        .expect("typed map key snapshot");
    let Value::Array(items) = snapshot else {
        panic!("expected a key snapshot array, got {snapshot:?}");
    };
    let mut items = items.borrow().clone();
    items.sort_by_key(|item| format!("{item:?}"));
    assert_eq!(items, vec![Value::Int(0), Value::Int(2)]);
}

#[test]
fn text_slice_preserves_character_offsets_and_clamped_windows() {
    let slice = |text: &str, start: i64, end: i64| {
        eval_collection(
            MirCollectionOp::Slice,
            vec![
                Value::Str(text.to_owned().into()),
                Value::Int(start),
                Value::Int(end),
            ],
        )
        .expect("text slice")
    };

    assert_eq!(slice("abcdef", 1, 4), Value::Str("bcd".into()));
    assert_eq!(slice("abcdef", 2, 99), Value::Str("cdef".into()));
    assert_eq!(slice("abcdef", 99, 100), Value::Str(String::new().into()));
    assert_eq!(slice("abcdef", 4, 2), Value::Str(String::new().into()));

    let unicode = "aé犬🧭z";
    assert_eq!(slice(unicode, 1, 4), Value::Str("é犬🧭".into()));
    assert_eq!(slice(unicode, 2, 3), Value::Str("犬".into()));
    assert_eq!(slice(unicode, 3, 99), Value::Str("🧭z".into()));
    assert_eq!(slice(unicode, 99, 100), Value::Str(String::new().into()));
    assert_eq!(slice(unicode, 4, 2), Value::Str(String::new().into()));
    assert_eq!(slice(unicode, 2, 2), Value::Str(String::new().into()));
    assert_eq!(slice("", 0, 99), Value::Str(String::new().into()));

    let decomposed = "e\u{301}x";
    assert_eq!(slice(decomposed, 0, 1), Value::Str("e".into()));
    assert_eq!(slice(decomposed, 1, 2), Value::Str("\u{301}".into()));
    assert_eq!(slice(decomposed, 0, 2), Value::Str("e\u{301}".into()));

    let long_ascii = "a".repeat(1_048_576);
    assert_eq!(
        slice(&long_ascii, 1_048_572, 1_048_580),
        Value::Str("aaaa".into())
    );
}

#[test]
fn text_length_counts_ascii_bytes_and_unicode_scalars() {
    let length = |text: &str| {
        eval_collection(
            MirCollectionOp::Length,
            vec![Value::Str(text.to_owned().into())],
        )
        .expect("text length")
    };

    assert_eq!(length(""), Value::Int(0));
    assert_eq!(length("abcdef"), Value::Int(6));
    assert_eq!(length(&"a".repeat(1_048_576)), Value::Int(1_048_576));

    // Scalars, not bytes or grapheme clusters.
    assert_eq!(length("aé犬🧭z"), Value::Int(5));
    assert_eq!(length("e\u{301}x"), Value::Int(3));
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
fn concatenated_text_retains_correct_ascii_and_scalar_metadata() {
    let ascii = Text::new("ab".to_owned());
    let mixed = Text::new("e\u{301}犬".to_owned());
    let joined = ascii.concat(&mixed);

    assert_eq!(joined.as_str(), "abe\u{301}犬");
    assert_eq!(joined.scalar_len(), 5);
    assert!(!joined.is_ascii());

    let ascii_joined = Text::new("a".to_owned()).concat(&Text::new("b".to_owned()));
    assert_eq!(ascii_joined.scalar_len(), 2);
    assert!(ascii_joined.is_ascii());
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
    assert_eq!(set_members(left), vec![1, 2, 3]);
    assert_eq!(set_members(right), vec![3, 4]);
}

fn regex(pattern: &str) -> Value {
    Value::Regex(Rc::new(
        crate::regex_program::RegexProgram::compile(pattern).unwrap(),
    ))
}

fn strings(value: Value) -> Vec<String> {
    let Value::Array(values) = value else {
        panic!("runtime regex operation returned a non-list value")
    };
    values
        .borrow()
        .iter()
        .map(|value| match value {
            Value::Str(text) => text.to_string(),
            Value::Match(found) => found.text.clone(),
            _ => panic!("runtime regex operation returned an unexpected list element"),
        })
        .collect()
}

#[test]
fn regex_runtime_operations_keep_matches_splits_and_replacements_literal() {
    let pattern = regex("(?P<word>[a-z]+)");
    let text = Value::Str("éab-xy".into());
    let found = eval_collection(
        MirCollectionOp::RegexFindAll,
        vec![pattern.clone(), text.clone()],
    )
    .unwrap();
    assert_eq!(strings(found), vec!["ab", "xy"]);
    assert_eq!(
        strings(
            eval_collection(
                MirCollectionOp::RegexSplit,
                vec![pattern.clone(), text.clone()],
            )
            .unwrap()
        ),
        vec!["é", "-", ""]
    );
    assert_eq!(
        eval_collection(
            MirCollectionOp::RegexReplace,
            vec![pattern.clone(), text.clone(), Value::Str("$1".into())],
        )
        .unwrap(),
        Value::Str("é$1-$1".into())
    );
    assert_eq!(
        eval_collection(
            MirCollectionOp::RegexReplaceEach,
            vec![
                pattern,
                text,
                Value::Array(Rc::new(RefCell::new(vec![
                    Value::Str("A".into()),
                    Value::Str("B".into()),
                ]))),
            ],
        )
        .unwrap(),
        Value::Str("éA-B".into())
    );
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
