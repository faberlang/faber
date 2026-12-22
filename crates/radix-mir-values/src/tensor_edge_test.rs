use super::{
    BuiltinEdgePolicy, CustomEdgeCallbacks, CustomEdgeOracle, CustomEdgePolicyError,
    CustomEdgeValueError, RunnerCustomEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeDescriptor,
    TensorEdgeResolution, custom_edge_error, resolve_builtin, resolve_custom_value,
    resolve_optional,
};

#[test]
fn unresolved_shift_returns_none_on_both_sides() {
    assert_eq!(resolve_optional(&[0], &[-1], &[3]), None);
    assert_eq!(resolve_optional(&[2], &[1], &[3]), None);
    assert_eq!(resolve_optional(&[1], &[1], &[3]), Some(vec![2]));
}

#[test]
fn limes_keeps_the_shifted_descriptor_and_resolves_it_once() {
    let shifted = TensorEdgeDescriptor::<u32>::shifted(vec![1, -2]);
    let resolved = shifted
        .limes(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Reflect))
        .expect("an optional edge view resolves once");
    assert_eq!(resolved.shift, vec![1, -2]);
    assert_eq!(
        resolved.resolution,
        TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Reflect)
    );
    assert!(
        resolved
            .limes(TensorEdgeResolution::Builtin(BuiltinEdgePolicy::Wrap))
            .is_none()
    );
}

#[test]
fn builtins_map_negative_and_positive_edges() {
    let coordinate = [-1_i128];
    let shift = [0_i128];
    let extents = [4];
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Clamp, &coordinate, &shift, &extents),
        Some(vec![0])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Reflect, &coordinate, &shift, &extents),
        Some(vec![1])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &coordinate, &shift, &extents),
        Some(vec![3])
    );
    let coordinate = [4_i128];
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Reflect, &coordinate, &shift, &extents),
        Some(vec![2])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &coordinate, &shift, &extents),
        Some(vec![0])
    );
}

#[test]
fn singleton_and_zero_axes_are_defined() {
    for policy in [
        BuiltinEdgePolicy::Clamp,
        BuiltinEdgePolicy::Reflect,
        BuiltinEdgePolicy::Wrap,
    ] {
        assert_eq!(resolve_builtin(policy, &[-19], &[2], &[1]), Some(vec![0]));
        assert_eq!(resolve_builtin(policy, &[-19], &[2], &[0]), None);
    }
}

#[test]
fn every_axis_participates_in_shift_resolution() {
    assert_eq!(resolve_optional(&[0, 0], &[1, -1], &[2, 3]), None);
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &[0, 0], &[1, -1], &[2, 3]),
        Some(vec![1, 2])
    );
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Reflect, &[-1, 4], &[0, 0], &[1, 0]),
        None
    );
}

#[test]
fn custom_edge_remap_and_value_transform_apply_only_at_boundary() {
    let values = [10_i128, 20, 30, 40];
    let resolved = resolve_custom_value(
        &[0],
        &[-1],
        &[values.len()],
        |coordinate| Ok(vec![-coordinate[0]]),
        |index| {
            values
                .get(index[0])
                .copied()
                .ok_or("invalid backing offset")
        },
        |coordinate, value| Ok(if coordinate[0] < 0 { -value } else { value }),
    );
    assert_eq!(resolved, Ok(-20_i128));
    let interior = resolve_custom_value(
        &[0],
        &[0],
        &[values.len()],
        |_| panic!("in-range coordinates bypass the edge remapper"),
        |index| {
            values
                .get(index[0])
                .copied()
                .ok_or("invalid backing offset")
        },
        |_, _| panic!("in-range values bypass the edge transform"),
    );
    assert_eq!(interior, Ok(10_i128));
}

#[test]
fn custom_edge_rejects_invalid_coordinates_and_propagates_errors() {
    let values = [10_i128, 20, 30, 40];
    assert_eq!(
        resolve_custom_value(
            &[4],
            &[0],
            &[4],
            |_| Ok(vec![0, 1]),
            |_| -> Result<i128, &'static str> { panic!("invalid rank cannot reach backing read") },
            |_, _| panic!("invalid rank cannot reach value transform"),
        ),
        Err(CustomEdgeValueError::Policy(
            CustomEdgePolicyError::MappedCoordinateRankMismatch
        ))
    );
    assert_eq!(
        resolve_custom_value(
            &[4],
            &[0],
            &[values.len()],
            |_| Ok(vec![9]),
            |index| values
                .get(index[0])
                .copied()
                .ok_or("invalid backing offset"),
            |_, _| panic!("an invalid custom coordinate cannot reach value mapping"),
        ),
        Err(CustomEdgeValueError::Policy(
            CustomEdgePolicyError::MappedCoordinateOutOfBounds
        ))
    );
    assert_eq!(
        resolve_custom_value(
            &[1],
            &[0],
            &[values.len()],
            |_| panic!("in-range coordinate bypasses remap"),
            |_| -> Result<i64, &'static str> { Err("read failure") },
            |_, value| Ok(value),
        ),
        Err(CustomEdgeValueError::Read("read failure"))
    );
    assert_eq!(
        resolve_custom_value(
            &[4],
            &[0],
            &[values.len()],
            |_| Err("remap failure"),
            |index| {
                values
                    .get(index[0])
                    .copied()
                    .ok_or("invalid backing offset")
            },
            |_, value| Ok(value),
        ),
        Err(CustomEdgeValueError::Remap("remap failure"))
    );
    assert_eq!(
        resolve_custom_value(
            &[4],
            &[0],
            &[values.len()],
            |_| Ok(vec![0]),
            |index| {
                values
                    .get(index[0])
                    .copied()
                    .ok_or("invalid backing offset")
            },
            |_, _| Err("transform failure"),
        ),
        Err(CustomEdgeValueError::Transform("transform failure"))
    );
    assert_eq!(
        resolve_custom_value(
            &[i128::from(i64::MAX)],
            &[1],
            &[4],
            |_| panic!("a vector<signed> coordinate outside i64 cannot reach Policy"),
            |_| -> Result<i128, &'static str> {
                panic!("invalid coordinate cannot reach backing read")
            },
            |_, _| panic!("invalid coordinate cannot reach value transform"),
        ),
        Err(CustomEdgeValueError::Policy(
            CustomEdgePolicyError::CoordinateOutsidePolicyRange
        ))
    );
}

#[test]
fn widened_shift_and_euclidean_mapping_handle_i64_edges() {
    assert_eq!(
        resolve_builtin(
            BuiltinEdgePolicy::Wrap,
            &[i128::from(i64::MIN)],
            &[-1],
            &[7]
        ),
        Some(vec![5])
    );
    assert_eq!(
        resolve_builtin(
            BuiltinEdgePolicy::Reflect,
            &[i128::from(i64::MAX)],
            &[i128::from(i64::MAX)],
            &[4]
        ),
        Some(vec![2])
    );
}

#[test]
fn coordinate_rank_mismatch_fails_closed() {
    assert_eq!(resolve_optional(&[0, 0], &[1], &[2, 2]), None);
    assert_eq!(
        resolve_builtin(BuiltinEdgePolicy::Wrap, &[0, 0], &[0, 0], &[2]),
        None
    );
}

/// A recording host bridge: remap returns the first axis supplied by the test through a shared
/// cell, and transform negates the selected value.
struct RecordingOracle {
    mapped: std::cell::Cell<i64>,
    remaps: std::cell::Cell<usize>,
    transforms: std::cell::Cell<usize>,
}

impl CustomEdgeOracle for RecordingOracle {
    fn remap(&self, _displaced: &[i64]) -> Result<Vec<i64>, crate::RunnerError> {
        self.remaps.set(self.remaps.get() + 1);
        Ok(vec![self.mapped.get()])
    }

    fn transform(
        &self,
        _displaced: &[i64],
        value: crate::Value,
    ) -> Result<crate::Value, crate::RunnerError> {
        self.transforms.set(self.transforms.get() + 1);
        match value {
            crate::Value::Float(float) => Ok(crate::Value::Float(-float)),
            other => Ok(other),
        }
    }
}

#[test]
fn host_custom_edge_reads_bypass_callbacks_inside_their_extent() {
    use crate::value::TensorValue;
    use std::rc::Rc;

    let oracle = Rc::new(RecordingOracle {
        mapped: std::cell::Cell::new(0),
        remaps: std::cell::Cell::new(0),
        transforms: std::cell::Cell::new(0),
    });
    let mut view = TensorValue::try_contiguous(
        vec![
            crate::Value::Float(1.0),
            crate::Value::Float(2.0),
            crate::Value::Float(3.0),
        ],
        vec![3],
    )
    .expect("contiguous tensor");
    view.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1]));
    assert!(
        view.resolve_edge_shift(TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Host(
            CustomEdgeCallbacks::new(oracle.clone())
        )))
    );

    assert_eq!(
        view.resolve_edge_coordinate(&[0]).expect("in bounds"),
        Some(crate::Value::Float(2.0))
    );
    assert_eq!((oracle.remaps.get(), oracle.transforms.get()), (0, 0));

    assert_eq!(
        view.resolve_edge_coordinate(&[2]).expect("custom edge"),
        Some(crate::Value::Float(-1.0))
    );
    assert_eq!((oracle.remaps.get(), oracle.transforms.get()), (1, 1));
}

#[test]
fn host_custom_edge_out_of_bounds_remap_keeps_the_runner_issue_identity() {
    use crate::value::TensorValue;
    use radix_lexer::Span;
    use std::rc::Rc;

    let oracle = Rc::new(RecordingOracle {
        mapped: std::cell::Cell::new(5),
        remaps: std::cell::Cell::new(0),
        transforms: std::cell::Cell::new(0),
    });
    let mut view = TensorValue::try_contiguous(vec![crate::Value::Float(1.0)], vec![1])
        .expect("contiguous tensor");
    view.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1]));
    assert!(
        view.resolve_edge_shift(TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Host(
            CustomEdgeCallbacks::new(oracle.clone())
        )))
    );

    let failure = view
        .resolve_edge_coordinate(&[0])
        .expect_err("a remapped coordinate outside every extent fails closed");
    assert_eq!(
        failure,
        CustomEdgeValueError::Policy(CustomEdgePolicyError::MappedCoordinateOutOfBounds)
    );
    assert_eq!(
        custom_edge_error(failure, Span::default()).issue,
        crate::RunnerError::internal(
            Span::default(),
            format!(
                "tensor edge policy mapping failed: {:?}",
                CustomEdgePolicyError::MappedCoordinateOutOfBounds
            )
        )
        .issue
    );
    assert_eq!((oracle.transforms.get()), 0);
}

#[test]
fn checked_logical_reads_preserve_custom_failures_and_optional_holes() {
    use crate::value::TensorValue;
    use std::rc::Rc;

    let oracle = Rc::new(RecordingOracle {
        mapped: std::cell::Cell::new(5),
        remaps: std::cell::Cell::new(0),
        transforms: std::cell::Cell::new(0),
    });
    let source = TensorValue::try_contiguous(
        vec![crate::Value::Float(1.0), crate::Value::Float(2.0)],
        vec![2],
    )
    .expect("contiguous tensor");
    assert_eq!(
        source.logical_values_checked().expect("ordinary tensor"),
        Some(vec![crate::Value::Float(1.0), crate::Value::Float(2.0)])
    );
    let mut view = source.clone();
    view.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1]));
    assert_eq!(
        view.logical_values_checked().expect("optional shift"),
        Some(vec![crate::Value::Float(2.0), crate::Value::Nil])
    );
    assert!(
        view.resolve_edge_shift(TensorEdgeResolution::Custom(RunnerCustomEdgePolicy::Host(
            CustomEdgeCallbacks::new(oracle.clone())
        )))
    );
    assert_eq!(
        view.logical_values_checked()
            .expect_err("invalid mapped coordinate"),
        CustomEdgeValueError::Policy(CustomEdgePolicyError::MappedCoordinateOutOfBounds)
    );
    assert_eq!((oracle.remaps.get(), oracle.transforms.get()), (1, 0));
    oracle.mapped.set(0);
    assert_eq!(
        view.logical_values_checked().expect("custom resolution"),
        Some(vec![crate::Value::Float(2.0), crate::Value::Float(-1.0)])
    );
    assert_eq!((oracle.remaps.get(), oracle.transforms.get()), (2, 1));
}

#[test]
fn checked_logical_reads_keep_callback_stage_and_diagnostic_identity() {
    use crate::{RunnerError, Value, value::TensorValue};
    use radix_lexer::Span;
    use std::rc::Rc;

    struct FailingOracle(bool);
    impl CustomEdgeOracle for FailingOracle {
        fn remap(&self, _: &[i64]) -> Result<Vec<i64>, RunnerError> {
            if self.0 {
                Err(RunnerError::internal_with_issue(
                    Span::default(),
                    "remap failed",
                    "edge_remap_failure",
                ))
            } else {
                Ok(vec![0])
            }
        }
        fn transform(&self, _: &[i64], _: Value) -> Result<Value, RunnerError> {
            Err(RunnerError::internal_with_issue(
                Span::default(),
                "transform failed",
                "edge_transform_failure",
            ))
        }
    }
    for fail_remap in [true, false] {
        let mut view = TensorValue::try_contiguous(vec![Value::Int(1)], vec![1]).unwrap();
        view.push_edge_shift(RunnerTensorEdgeDescriptor::shifted(vec![1]));
        assert!(view.resolve_edge_shift(TensorEdgeResolution::Custom(
            RunnerCustomEdgePolicy::Host(CustomEdgeCallbacks::new(Rc::new(FailingOracle(
                fail_remap
            ))))
        )));
        let failure = view.logical_values_checked().unwrap_err();
        assert!(matches!(
            (&failure, fail_remap),
            (CustomEdgeValueError::Remap(_), true) | (CustomEdgeValueError::Transform(_), false)
        ));
        let error = custom_edge_error(failure, Span::default());
        assert_eq!(error.code, crate::error::RUNNER_CODE_INTERNAL);
        assert_eq!(
            error.issue,
            if fail_remap {
                "edge_remap_failure"
            } else {
                "edge_transform_failure"
            }
        );
    }
}
