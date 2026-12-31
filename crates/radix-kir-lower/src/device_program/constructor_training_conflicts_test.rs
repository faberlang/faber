use super::*;

#[test]
fn training_endpoint_conflicts_are_refused() {
    training_fixture(false, |interner, validated, companions| {
        let build = |facts: &DeviceTrainingFacts| {
            build_device_program(
                validated,
                interner,
                companions,
                Some(facts),
                DeviceProgramLifetime::RepeatingStep,
                &fixture_metadata(&validated.program().functions),
            )
        };
        let mut facts = training_facts();
        facts.gradients.push(DeviceGradientLink {
            gradient_slot: 0,
            ..facts.gradients[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::AmbiguousTrainingLink {
                    endpoint: "gradient input",
                    position: 1,
                    ..
                }
            )
        ));

        let mut facts = training_facts();
        facts.trainable.push(DeviceTrainableParam {
            param_position: 1,
            ..facts.trainable[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::AmbiguousTrainingLink {
                    endpoint: "update output",
                    position: 0,
                    ..
                }
            )
        ));

        let mut facts = training_facts();
        facts.trainable.push(DeviceTrainableParam {
            update_output: 1,
            ..facts.trainable[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::AmbiguousTrainingLink {
                    endpoint: "parameter input",
                    position: 0,
                    ..
                }
            )
        ));

        let mut facts = training_facts();
        facts.gradients.push(facts.gradients[0].clone());
        facts.trainable.push(facts.trainable[0].clone());
        build(&facts).expect("identical links are not ambiguous");
    });
}

#[test]
fn update_alias_is_scoped_to_step_function() {
    training_fixture(false, |interner, validated, companions| {
        let mut facts = training_facts();
        facts.trainable.push(DeviceTrainableParam {
            step_function: MirFunctionId(FORWARD_FN),
            param_position: 1,
            update_output: 0,
            param_path: TrainingLeafPath::default(),
            update_path: TrainingLeafPath::default(),
            selected_by: None,
            companion_input: None,
        });
        let (program, _) = build_device_program(
            validated,
            interner,
            companions,
            Some(&facts),
            DeviceProgramLifetime::RepeatingStep,
            &fixture_metadata(&validated.program().functions),
        )
        .expect("both function-scoped claims build");
        let step = program
            .kernels
            .iter()
            .find(|kernel| kernel.function == MirFunctionId(STEP_FN))
            .unwrap();
        let param = step
            .resources
            .iter()
            .find(|resource| resource.buffer.name == "w")
            .unwrap()
            .buffer
            .id;
        assert!(
            step.resources
                .iter()
                .any(|resource| resource.buffer.id == param
                    && resource.access == MirKernelResourceAccess::Write)
        );
    });
}

/// Record-leaf endpoints resolve against flattened field resources or are refused by name;
/// conflicts on the same leaf remain distinguishable from unresolved, otherwise unambiguous
/// leaves.
#[test]
fn record_carried_fold() {
    use radix_lexer::Symbol;
    let w_leaf = TrainingLeafPath(vec![Symbol(0)]);
    let m_leaf = TrainingLeafPath(vec![Symbol(1)]);
    training_fixture(false, |interner, validated, companions| {
        let build = |facts: &DeviceTrainingFacts| {
            build_device_program(
                validated,
                interner,
                companions,
                Some(facts),
                DeviceProgramLifetime::RepeatingStep,
                &fixture_metadata(&validated.program().functions),
            )
        };
        // A leaf link must not fall through to ordinary buffer unification, even alongside
        // a valid whole-tensor link.
        let mut facts = training_facts();
        facts.gradients.push(DeviceGradientLink {
            producer_path: w_leaf.clone(),
            consumer_path: w_leaf.clone(),
            gradient_slot: 0,
            ..facts.gradients[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    endpoint: "gradient input",
                    ..
                }
            )
        ));

        // Two nonempty siblings in one gradient slot are also refused rather than joined.
        facts.gradients[0].producer_path = m_leaf.clone();
        facts.gradients[0].consumer_path = m_leaf.clone();
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    endpoint: "gradient input",
                    ..
                }
            )
        ));

        // The same (position, leaf) endpoint claimed by two producers is still ambiguous,
        // by name, even for a nonempty leaf path.
        let mut facts = training_facts();
        facts.gradients[0].producer_path = w_leaf.clone();
        facts.gradients[0].consumer_path = w_leaf.clone();
        facts.gradients.push(DeviceGradientLink {
            gradient_slot: 0,
            ..facts.gradients[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::AmbiguousTrainingLink {
                    endpoint: "gradient input",
                    position: 1,
                    ..
                }
            )
        ));

        // Sibling leaves sharing a result slot cannot use a slot-only alias; with neither
        // leaf matching a flattened field resource, the parameter-input endpoint is the
        // first unresolved one named by the build.
        let mut facts = training_facts();
        facts.trainable[0].param_path = w_leaf.clone();
        facts.trainable[0].update_path = w_leaf.clone();
        facts.trainable.push(DeviceTrainableParam {
            param_path: m_leaf.clone(),
            update_path: m_leaf.clone(),
            ..facts.trainable[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    endpoint: "parameter input",
                    ..
                }
            )
        ));

        let mut facts = training_facts();
        facts.trainable[0].param_path = w_leaf.clone();
        facts.trainable[0].update_path = w_leaf.clone();
        facts.trainable.push(DeviceTrainableParam {
            update_output: 1,
            ..facts.trainable[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::AmbiguousTrainingLink {
                    endpoint: "parameter input",
                    position: 0,
                    ..
                }
            )
        ));

        // A missing function or parameter must not disappear from the expected endpoints.
        for (function, position) in [
            (MirFunctionId(STEP_FN), u32::MAX),
            (MirFunctionId(u32::MAX), 0),
        ] {
            let mut facts = training_facts();
            facts.trainable[0].step_function = function;
            facts.trainable[0].param_position = position;
            facts.trainable[0].param_path = w_leaf.clone();
            facts.trainable[0].update_path = w_leaf.clone();
            assert!(matches!(
                build(&facts),
                Err(crate::device_program::DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    function: found,
                    endpoint: "parameter input",
                }) if found == function
            ));
        }

        // A persistent leaf with no update link is another path into the same unsupported ABI.
        let mut facts = training_facts();
        facts.persistent_buffers.insert((
            facts.trainable[0].step_function,
            MirLocalId(0),
            m_leaf.clone(),
        ));
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    endpoint: "persistent input",
                    ..
                }
            )
        ));

        // A nested leaf with no matching record resource remains a named refusal.
        let mut facts = training_facts();
        facts.gradients.push(DeviceGradientLink {
            producer_path: TrainingLeafPath(vec![Symbol(0), Symbol(1)]),
            consumer_path: TrainingLeafPath(vec![Symbol(0), Symbol(1)]),
            gradient_slot: 0,
            ..facts.gradients[0].clone()
        });
        assert!(matches!(
            build(&facts),
            Err(
                crate::device_program::DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    endpoint: "gradient input",
                    ..
                }
            )
        ));
    });
}
