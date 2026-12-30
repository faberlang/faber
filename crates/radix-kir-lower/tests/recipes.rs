//! Plan-only lowering admits symbolic gathers; other plans and the lane seam refuse by name.

use radix_kir::{KernelTier, Target};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;
use radix_kir_lower::kernel_plan::{GatherPlan, PlanDim};
use radix_kir_lower::recipes::{lower_plan, recipe_name};

#[test]
fn the_plans_that_need_no_payload_are_refused_by_name() {
    for plan in [
        CollectionKernelPlan::Elementwise,
        CollectionKernelPlan::SingleLane,
    ] {
        for target in Target::builtins() {
            for tier in [KernelTier::Default, KernelTier::Relaxed] {
                let error = lower_plan(&plan, &target, tier).expect_err("nothing is lowered yet");
                assert_eq!(
                    error,
                    LowerError::NotYet {
                        recipe: recipe_name(&plan)
                    }
                );
            }
        }
    }
    assert_eq!(
        recipe_name(&CollectionKernelPlan::Elementwise),
        "elementwise"
    );
    assert_eq!(
        recipe_name(&CollectionKernelPlan::SingleLane),
        "single lane"
    );
    assert_eq!(
        lower_plan(
            &CollectionKernelPlan::SingleLane,
            &Target::metal(),
            KernelTier::Default
        )
        .unwrap_err()
        .to_string(),
        "`single lane` is not lowered to KIR yet"
    );
}

#[test]
fn a_gather_plan_lowers_with_symbolic_bindings() {
    let plan = CollectionKernelPlan::Gather(GatherPlan {
        outer: 1,
        axis: 0,
        table_rows: PlanDim::Literal(5),
        table_cols: PlanDim::Literal(3),
        id_count: PlanDim::Literal(4),
    });
    let program = lower_plan(&plan, &Target::cranelift(), KernelTier::Default)
        .expect("a gather plan has a plan-only symbolic lowering");
    assert_eq!(program.name, "gather.gather");
}

#[test]
fn a_plan_with_a_payload_is_refused_under_its_recipe_name() {
    let plan = CollectionKernelPlan::GridReduce {
        source_resource: Some(0),
        virtual_extents: None,
        result_presence: None,
        rank: 1,
        group_shape: None,
        workgroup: 256,
        partials_cap: 1024,
        partial_layout: radix_kir_lower::kernel_plan::GridReducePartialLayout {
            value_bytes: 4,
            coordinates: 0,
            seen: false,
        },
    };
    assert_eq!(
        lower_plan(&plan, &Target::metal(), KernelTier::Default),
        Err(LowerError::NotYet {
            recipe: "grid reduce"
        })
    );
    let lane = CollectionKernelPlan::LaneGrid {
        source_resource: Some(0),
        rank: 2,
        nested_workgroup: None,
        group_outer_axes: None,
        head_axes: vec![],
    };
    assert_eq!(
        lower_plan(&lane, &Target::cranelift(), KernelTier::Default),
        Err(LowerError::NotYet {
            recipe: "lane grid"
        })
    );
}

mod row_plans {
    use radix_kir::{Determinism, KernelTier, Param, ScalarType, Size, Target, validate};
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::LowerError;
    use radix_kir_lower::kernel_plan::{
        CausalMaskedSoftmaxPlan, ComputePrecision, LayerNormalizationPlan, PlanEpsilon,
        RmsNormalizationPlan, RowOpClass, RowOpDims, RowShape, RowSoftmaxBatch, RowSoftmaxMask,
        RowSoftmaxPlan, RowSoftmaxScale,
    };
    use radix_kir_lower::recipes::{
        RowEpsilon, RowOperands, buffer_name, lower_row_kernel, row_spec,
    };
    use radix_kir_lower::row_stats::{Epsilon, RowKind, RowParam};

    fn operands() -> RowOperands {
        RowOperands {
            input: 0,
            output: 3,
            residual_rhs: None,
            residual_output: None,
            gamma: None,
            beta: None,
            mask: None,
            epsilon: None,
        }
    }

    /// Every binding an f32 cell.
    fn f32s() -> std::collections::BTreeMap<u32, ScalarType> {
        (0..8).map(|binding| (binding, ScalarType::F32)).collect()
    }

    /// A run-time plan over `rank` launch-bound axes.
    fn runtime(rank: usize) -> RowOpDims {
        RowOpDims::runtime(RowOpClass::Generic1D, RowShape::all_runtime(rank).unwrap())
    }

    #[test]
    fn literal_and_runtime_plans_name_buffers_by_binding_and_extents_by_input_axis() {
        let plan = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
            dims: RowOpDims::Literal {
                rows: 6,
                width: 512,
            },
            axis: 1,
            batched: None,
        });
        let spec = row_spec("k1", &plan, &operands(), &f32s(), Determinism::Bounded).unwrap();
        assert_eq!(spec.rows, Size::lit(6));
        assert_eq!(spec.width, Size::lit(512));
        assert_eq!(
            spec.params,
            vec![
                RowParam::Input("b0".into(), ScalarType::F32),
                RowParam::Output("b3".into(), ScalarType::F32)
            ]
        );

        let plan = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
            dims: runtime(3),
            axis: 2,
            batched: None,
        });
        let spec = row_spec("k1", &plan, &operands(), &f32s(), Determinism::Bounded).unwrap();
        assert_eq!(
            spec.rows,
            Size::Mul(
                Box::new(Size::extent("b0", 0)),
                Box::new(Size::extent("b0", 1))
            )
        );
        assert_eq!(spec.width, Size::extent("b0", 2));
        assert!(spec.params.contains(&RowParam::Extent {
            buffer: "b0".into(),
            axis: 2
        }));
        assert_eq!(buffer_name(7), "b7");
    }

    /// The epsilon is the plan's: a literal zero is a literal, not the dynamic form, and a plan whose
    /// literal disagrees with the call is refused. (Precision is covered by `row_plans.rs`.)
    #[test]
    fn the_epsilon_is_the_plans_and_a_literal_zero_stays_literal() {
        let layer = |epsilon| {
            CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
                dims: RowOpDims::Literal { rows: 4, width: 64 },
                axis: 1,
                epsilon,
            })
        };
        let literal = |value: f64| RowOperands {
            epsilon: Some(RowEpsilon::Literal(value)),
            ..operands()
        };
        let zero = PlanEpsilon::literal(0.0, ComputePrecision::F32);
        assert_ne!(zero, PlanEpsilon::Dynamic);
        let spec = row_spec(
            "k",
            &layer(zero),
            &literal(0.0),
            &f32s(),
            Determinism::Bounded,
        )
        .unwrap();
        assert_eq!(spec.epsilon, Some(Epsilon::Literal(0.0)));
        assert!(
            !spec
                .params
                .iter()
                .any(|p| matches!(p, RowParam::Epsilon(..)))
        );
        assert!(matches!(
            row_spec(
                "k",
                &layer(PlanEpsilon::literal(1e-5, ComputePrecision::F32)),
                &literal(1e-3),
                &f32s(),
                Determinism::Bounded
            ),
            Err(LowerError::Shape { .. })
        ));
    }

    #[test]
    fn normalizations_take_affine_operands_and_a_literal_or_dynamic_epsilon() {
        let rms = CollectionKernelPlan::RmsNormalization(RmsNormalizationPlan {
            dims: runtime(2),
            axis: 1,
            epsilon: PlanEpsilon::Dynamic,
            width: 0,
        });
        let ops = RowOperands {
            gamma: Some(2),
            epsilon: Some(RowEpsilon::Binding(1)),
            output: 3,
            ..operands()
        };
        let spec = row_spec("k", &rms, &ops, &f32s(), Determinism::Bounded).unwrap();
        assert_eq!(spec.epsilon, Some(Epsilon::Dynamic));
        assert!(
            spec.params
                .contains(&RowParam::Epsilon("b1".into(), ScalarType::F32))
        );
        assert!(
            spec.params
                .contains(&RowParam::Gamma("b2".into(), ScalarType::F32))
        );
        // A dynamic epsilon needs its operand.
        assert!(matches!(
            row_spec(
                "k",
                &rms,
                &RowOperands {
                    epsilon: None,
                    ..ops.clone()
                },
                &f32s(),
                Determinism::Bounded
            ),
            Err(LowerError::Shape { .. })
        ));

        let layer = CollectionKernelPlan::LayerNormalization(LayerNormalizationPlan {
            dims: RowOpDims::Literal { rows: 4, width: 64 },
            axis: 1,
            epsilon: PlanEpsilon::F32(1e-5f32.to_bits()),
        });
        let spec = row_spec(
            "k",
            &layer,
            &RowOperands {
                gamma: Some(1),
                beta: Some(2),
                epsilon: Some(RowEpsilon::Literal(1e-5)),
                ..operands()
            },
            &f32s(),
            Determinism::Bounded,
        )
        .unwrap();
        // An f32 program holds the epsilon rounded once to f32: the plan's value.
        assert_eq!(spec.epsilon, Some(Epsilon::Literal(f64::from(1e-5_f32))));
        assert_eq!(
            spec.kind,
            RowKind::LayerNorm {
                gamma: true,
                beta: true
            }
        );
    }

    #[test]
    fn causal_and_batched_masked_softmax_map_their_extra_facts() {
        let causal = CollectionKernelPlan::CausalMaskedSoftmax(CausalMaskedSoftmaxPlan {
            dims: runtime(4),
            rows: 0,
            cols: 0,
        });
        let spec = row_spec("k", &causal, &operands(), &f32s(), Determinism::Bounded).unwrap();
        assert_eq!(
            spec.kind,
            RowKind::CausalSoftmax {
                matrix_rows: Size::extent("b0", 2)
            }
        );
        let masked = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
            dims: RowOpDims::Literal {
                rows: 32,
                width: 16,
            },
            axis: 3,
            batched: Some(RowSoftmaxBatch {
                batch: 32,
                width: 16,
                mask: Some(RowSoftmaxMask {
                    count: 256,
                    scale: None,
                }),
            }),
        });
        let spec = row_spec(
            "k",
            &masked,
            &RowOperands {
                mask: Some(1),
                ..operands()
            },
            &f32s(),
            Determinism::Bounded,
        )
        .unwrap();
        assert_eq!(spec.kind, RowKind::Softmax { mask: Some(256) });
        assert!(
            spec.params
                .contains(&RowParam::Mask("b1".into(), ScalarType::F32))
        );
        assert_eq!(spec.scale, None);

        let scaled = CollectionKernelPlan::RowSoftmax(RowSoftmaxPlan {
            dims: RowOpDims::Literal {
                rows: 32,
                width: 16,
            },
            axis: 3,
            batched: Some(RowSoftmaxBatch {
                batch: 32,
                width: 16,
                mask: Some(RowSoftmaxMask {
                    count: 256,
                    scale: Some(RowSoftmaxScale::of(0.125)),
                }),
            }),
        });
        let spec = row_spec(
            "k",
            &scaled,
            &RowOperands {
                mask: Some(1),
                ..operands()
            },
            &f32s(),
            Determinism::Bounded,
        )
        .unwrap();
        assert_eq!(spec.kind, RowKind::Softmax { mask: Some(256) });
        assert_eq!(spec.scale, Some(0.125));
    }

    #[test]
    fn every_row_plan_lowers_to_a_valid_class_list_and_others_refuse_by_name() {
        let plan = CollectionKernelPlan::RmsNormalization(RmsNormalizationPlan {
            dims: runtime(2),
            axis: 1,
            epsilon: PlanEpsilon::F32(1e-6f32.to_bits()),
            width: 0,
        });
        let ops = RowOperands {
            gamma: Some(1),
            output: 2,
            epsilon: Some(RowEpsilon::Literal(1e-6)),
            ..operands()
        };
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let classes = lower_row_kernel(
                "k7",
                &plan,
                &ops,
                &f32s(),
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap();
            // Narrow, the very-wide class, then standard.
            assert_eq!(classes.len(), 3);
            for program in &classes {
                validate(program, &target).unwrap_or_else(|e| panic!("{e:?}"));
                assert!(
                    program.stages[0]
                        .params()
                        .iter()
                        .any(|p| matches!(p, Param::Range { name } if name == "rows"))
                );
            }
        }
        assert_eq!(
            lower_row_kernel(
                "k",
                &CollectionKernelPlan::Elementwise,
                &ops,
                &f32s(),
                &Target::metal(),
                KernelTier::Default,
                Determinism::Bounded
            )
            .unwrap_err(),
            LowerError::NotYet {
                recipe: "elementwise"
            }
        );
    }
}
