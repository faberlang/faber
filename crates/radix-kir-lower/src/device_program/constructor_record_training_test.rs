use super::*;
use crate::device_program::{DeviceProgramBuildOptions, build_device_program_with_emissions};
use radix_mir::MirNamedOperand;
use radix_mir::abi::MirKernelResourceRole;

#[test]
fn record_carried_fold_wires_real_record_assembly() {
    check_record_carried_fold(false);
}

#[test]
fn write_only_record_leaf_aliases_resident_buffer() {
    check_record_carried_fold(true);
}

fn check_record_carried_fold(write_only: bool) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let a = interner.intern("a");
    let b = interner.intern("b");
    let x = interner.intern("x");
    let y = interner.intern("y");
    let left = interner.intern("left");
    let right = interner.intern("right");
    let tensor = rank1_tensor_ty(&mut types, 2);
    let record = |types: &mut TypeTable, fields: [radix_lexer::Symbol; 2]| {
        MirType::semantic(types.record(fields.map(|label| (label, tensor.semantic_id()))))
    };
    let weights = record(&mut types, [a, b]);
    let gradients = record(&mut types, [x, y]);
    let updates = record(&mut types, [left, right]);
    let assemble = |at, ty, fields: [(radix_lexer::Symbol, u32); 2]| MirStatement {
        span: span(),
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(at)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Record,
                ty,
                fields: MirAggregateFields::Named(
                    fields
                        .into_iter()
                        .map(|(name, local)| MirNamedOperand {
                            name,
                            value: MirOperand::Place(MirPlace::local(MirLocalId(local))),
                        })
                        .collect(),
                ),
            },
        },
    };
    let mut companion = companion_function(&mut types, &mut interner, true);
    let return_ty = MirType::semantic(types.tuple(vec![weights.semantic_id()]));
    let (tuple, temp) = tuple_construct(&[5], return_ty);
    companion.return_ty = return_ty;
    companion.locals.push(MirLocal {
        id: MirLocalId(5),
        name: None,
        ty: weights,
        mutable: false,
        span: span(),
    });
    companion.temps[0].ty = return_ty;
    companion.blocks[0].statements.pop();
    // Deliberately reverse assembly order; the binding must follow the named producers.
    companion.blocks[0]
        .statements
        .extend([assemble(5, weights, [(b, 4), (a, 3)]), tuple]);
    companion.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Temp(temp)));
    let update = |p, g, out| {
        let mut stmt = collection_statement(MirCollectionOp::TensorSub, &[0, 1], out, tensor);
        let MirStatementKind::RuntimeCall { call, .. } = &mut stmt.kind else {
            unreachable!()
        };
        call.args = [if write_only && p == a { (1, g) } else { (0, p) }, (1, g)]
            .into_iter()
            .map(|(local, label)| {
                MirOperand::Place(MirPlace {
                    base: radix_mir::MirPlaceBase::Local(MirLocalId(local)),
                    projections: vec![radix_mir::MirProjection::Field(label)],
                })
            })
            .collect();
        stmt
    };
    let step = device_function(
        STEP_FN,
        &mut interner,
        "record_step",
        &[
            (0, "weights", weights),
            (1, "gradients", gradients),
            (2, "new_a", tensor),
            (3, "new_b", tensor),
            (4, "result", updates),
        ],
        &[0, 1],
        vec![
            update(a, x, 2),
            update(b, y, 3),
            assemble(4, updates, [(right, 3), (left, 2)]),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
        Vec::new(),
        updates,
        false,
    );
    let selection = crate::device_program::training_facts::RecordSelection {
        companion: COMPANION_DEF,
        param: DefId(100),
        slot: 0,
    };
    let mut companions = MirCompanionMap::default();
    companions.insert(LosslessMirCompanionEntry {
        primal: PRIMAL_DEF,
        companion: COMPANION_DEF,
        derivative: radix_mir::device::MirCompanionDerivativeKind::ReverseModeVjp,
        device_resident: true,
        selected_inputs: vec![MirCompanionSelectedInput {
            param: selection.param,
            position: 0,
            ty: weights.semantic_id(),
            gradient_slot: 0,
            gradient_plan: None,
        }],
        selected_outputs: Vec::new(),
    });
    let path = |label| TrainingLeafPath(vec![label]);
    let step_id = step.id;
    let facts = DeviceTrainingFacts {
        device_function_ids: vec![step_id],
        persistent_buffers: [a, b]
            .into_iter()
            .map(|label| (step_id, MirLocalId(0), path(label)))
            .collect(),
        trainable: [(a, left), (b, right)]
            .into_iter()
            .map(|(param, update)| DeviceTrainableParam {
                step_function: step_id,
                param_position: 0,
                update_output: 0,
                param_path: path(param),
                update_path: path(update),
                selected_by: Some(selection),
                companion_input: None,
            })
            .collect(),
        gradients: [(a, x), (b, y)]
            .into_iter()
            .map(|(producer, consumer)| DeviceGradientLink {
                step_function: step_id,
                gradient_position: 1,
                companion: COMPANION_DEF,
                gradient_slot: 0,
                producer_path: path(producer),
                consumer_path: path(consumer),
            })
            .collect(),
        record_selections: vec![selection],
        ..Default::default()
    };
    let validated = validated(&types, vec![companion, step]);
    let (program, _, emissions) = build_device_program_with_emissions(
        &validated,
        &interner,
        &companions,
        Some(&facts),
        DeviceProgramLifetime::RepeatingStep,
        &fixture_metadata(&validated.program().functions),
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("real leaf resources wire");
    let interner = &interner;

    let binding = |function: MirFunctionId, role, name: &str| {
        let mut matches = program
            .kernels
            .iter()
            .zip(&emissions)
            .filter(|(k, _)| k.function == function)
            .flat_map(|(kernel, emission)| {
                emission
                    .signature
                    .resources()
                    .filter(move |resource| {
                        resource.role == role
                            && resource.source_local.is_some_and(|local| {
                                emission.function.locals.iter().any(|decl| {
                                    decl.id == local
                                        && decl
                                            .name
                                            .is_some_and(|symbol| interner.resolve(symbol) == name)
                                })
                            })
                    })
                    .map(move |resource| {
                        kernel
                            .resources
                            .iter()
                            .find(|slot| {
                                slot.binding.binding == resource.binding
                                    && slot.binding.group == resource.group
                            })
                            .unwrap()
                            .buffer
                            .id
                    })
            });
        let buffer = matches
            .next()
            .unwrap_or_else(|| panic!("no resource {function:?} {role:?} {name}"));
        assert!(matches.next().is_none());
        buffer
    };
    let dx = binding(
        MirFunctionId(COMPANION_FN),
        MirKernelResourceRole::Output,
        "gx",
    );
    let dy = binding(
        MirFunctionId(COMPANION_FN),
        MirKernelResourceRole::Output,
        "gw",
    );
    assert_ne!(dx, dy);
    assert_eq!(binding(step_id, MirKernelResourceRole::Input, "x"), dx);
    assert_eq!(binding(step_id, MirKernelResourceRole::Input, "y"), dy);
    let a = binding(step_id, MirKernelResourceRole::Input, "a");
    let b = binding(step_id, MirKernelResourceRole::Input, "b");
    assert_ne!(a, b);
    assert_eq!(binding(step_id, MirKernelResourceRole::Output, "new_a"), a);
    assert_eq!(binding(step_id, MirKernelResourceRole::Output, "new_b"), b);
}

#[test]
fn nested_record_carried_fold_wires_real_record_assembly() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let group = interner.intern("group");
    let frozen = interner.intern("frozen");
    let a = interner.intern("a");
    let b = interner.intern("b");
    let x = interner.intern("x");
    let y = interner.intern("y");
    let left = interner.intern("left");
    let right = interner.intern("right");
    let tensor = rank1_tensor_ty(&mut types, 2);
    let record = |types: &mut TypeTable, fields: [radix_lexer::Symbol; 2]| {
        MirType::semantic(types.record(fields.map(|label| (label, tensor.semantic_id()))))
    };
    let inner_weights = record(&mut types, [a, b]);
    let inner_gradients = record(&mut types, [x, y]);
    let inner_updates = MirType::semantic(types.record([
        (left, tensor.semantic_id()),
        (right, tensor.semantic_id()),
        (frozen, tensor.semantic_id()),
    ]));
    let wrap = |types: &mut TypeTable, inner: MirType| {
        MirType::semantic(types.record([(group, inner.semantic_id())]))
    };
    let weights = wrap(&mut types, inner_weights);
    let step_inner = MirType::semantic(types.record([
        (a, tensor.semantic_id()),
        (b, tensor.semantic_id()),
        (frozen, tensor.semantic_id()),
    ]));
    let step_weights = wrap(&mut types, step_inner);
    let gradients = wrap(&mut types, inner_gradients);
    let updates = wrap(&mut types, inner_updates);
    let wrap_value = |at, ty, child| MirStatement {
        span: span(),
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(at)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Record,
                ty,
                fields: MirAggregateFields::Named(vec![MirNamedOperand {
                    name: group,
                    value: MirOperand::Place(MirPlace::local(MirLocalId(child))),
                }]),
            },
        },
    };
    let assemble = |at, ty, fields: [(radix_lexer::Symbol, u32); 2]| MirStatement {
        span: span(),
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(at)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Record,
                ty,
                fields: MirAggregateFields::Named(
                    fields
                        .into_iter()
                        .map(|(name, local)| MirNamedOperand {
                            name,
                            value: MirOperand::Place(MirPlace::local(MirLocalId(local))),
                        })
                        .collect(),
                ),
            },
        },
    };
    let mut companion = companion_function(&mut types, &mut interner, true);
    companion.params[0].ty = step_weights;
    companion
        .locals
        .iter_mut()
        .find(|local| local.id == MirLocalId(0))
        .unwrap()
        .ty = step_weights;
    for (statement, label) in companion.blocks[0]
        .statements
        .iter_mut()
        .take(2)
        .zip([a, b])
    {
        let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind else {
            unreachable!()
        };
        call.args[0] = MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![
                radix_mir::MirProjection::Field(group),
                radix_mir::MirProjection::Field(label),
            ],
        });
    }
    let return_ty = MirType::semantic(types.tuple(vec![weights.semantic_id()]));
    let (tuple, temp) = tuple_construct(&[5], return_ty);
    companion.return_ty = return_ty;
    companion.locals.push(MirLocal {
        id: MirLocalId(5),
        name: None,
        ty: weights,
        mutable: false,
        span: span(),
    });
    companion.locals.push(MirLocal {
        id: MirLocalId(6),
        name: None,
        ty: inner_weights,
        mutable: false,
        span: span(),
    });
    companion.temps[0].ty = return_ty;
    companion.blocks[0].statements.pop();
    // Deliberately reverse assembly order; the binding must follow the named producers.
    companion.blocks[0].statements.extend([
        assemble(6, inner_weights, [(b, 4), (a, 3)]),
        wrap_value(5, weights, 6),
        tuple,
    ]);
    companion.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Temp(temp)));
    let update = |p, g, out| {
        let mut stmt = collection_statement(MirCollectionOp::TensorSub, &[0, 1], out, tensor);
        let MirStatementKind::RuntimeCall { call, .. } = &mut stmt.kind else {
            unreachable!()
        };
        call.args = [(0, p), (1, g)]
            .into_iter()
            .map(|(local, label)| {
                MirOperand::Place(MirPlace {
                    base: radix_mir::MirPlaceBase::Local(MirLocalId(local)),
                    projections: vec![
                        radix_mir::MirProjection::Field(group),
                        radix_mir::MirProjection::Field(label),
                    ],
                })
            })
            .collect();
        stmt
    };
    let mut assembled_update = assemble(5, inner_updates, [(right, 3), (left, 2)]);
    let MirStatementKind::Construct { aggregate, .. } = &mut assembled_update.kind else {
        unreachable!()
    };
    let MirAggregateFields::Named(fields) = &mut aggregate.fields else {
        unreachable!()
    };
    fields.push(MirNamedOperand {
        name: frozen,
        value: MirOperand::Place(MirPlace {
            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![
                radix_mir::MirProjection::Field(group),
                radix_mir::MirProjection::Field(frozen),
            ],
        }),
    });
    let step = device_function(
        STEP_FN,
        &mut interner,
        "record_step",
        &[
            (0, "weights", step_weights),
            (1, "gradients", gradients),
            (2, "new_a", tensor),
            (3, "new_b", tensor),
            (4, "result", updates),
            (5, "inner", inner_updates),
        ],
        &[0, 1],
        vec![
            update(a, x, 2),
            update(b, y, 3),
            assembled_update,
            wrap_value(4, updates, 5),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
        Vec::new(),
        updates,
        false,
    );
    let selection = crate::device_program::training_facts::RecordSelection {
        companion: COMPANION_DEF,
        param: DefId(100),
        slot: 0,
    };
    let mut companions = MirCompanionMap::default();
    companions.insert(LosslessMirCompanionEntry {
        primal: PRIMAL_DEF,
        companion: COMPANION_DEF,
        derivative: radix_mir::device::MirCompanionDerivativeKind::ReverseModeVjp,
        device_resident: true,
        selected_inputs: vec![MirCompanionSelectedInput {
            param: selection.param,
            position: 0,
            ty: step_weights.semantic_id(),
            gradient_slot: 0,
            gradient_plan: None,
        }],
        selected_outputs: Vec::new(),
    });
    let path = |label| TrainingLeafPath(vec![group, label]);
    let step_id = step.id;
    let facts = DeviceTrainingFacts {
        device_function_ids: vec![step_id],
        persistent_buffers: [a, b]
            .into_iter()
            .map(|label| (step_id, MirLocalId(0), path(label)))
            .collect(),
        trainable: [(a, left), (b, right)]
            .into_iter()
            .map(|(param, update)| DeviceTrainableParam {
                step_function: step_id,
                param_position: 0,
                update_output: 0,
                param_path: path(param),
                update_path: path(update),
                selected_by: Some(selection),
                companion_input: Some((0, path(param))),
            })
            .collect(),
        gradients: [(a, x), (b, y)]
            .into_iter()
            .map(|(producer, consumer)| DeviceGradientLink {
                step_function: step_id,
                gradient_position: 1,
                companion: COMPANION_DEF,
                gradient_slot: 0,
                producer_path: path(producer),
                consumer_path: path(consumer),
            })
            .collect(),
        record_selections: vec![selection],
        ..Default::default()
    };
    let validated = validated(&types, vec![companion, step]);
    let (program, _, emissions) = build_device_program_with_emissions(
        &validated,
        &interner,
        &companions,
        Some(&facts),
        DeviceProgramLifetime::RepeatingStep,
        &fixture_metadata(&validated.program().functions),
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("real leaf resources wire");
    let interner = &interner;
    assert!(
        emissions
            .iter()
            .filter(|emission| emission.function.id == step_id
                || emission.function.id == MirFunctionId(COMPANION_FN))
            .all(
                |emission| emission.signature.resources().all(|resource| resource
                    .source_local
                    .is_none_or(|local| emission
                        .function
                        .locals
                        .iter()
                        .find(|decl| decl.id == local)
                        .is_none_or(|decl| decl.name != Some(frozen))))
            )
    );

    let binding = |function: MirFunctionId, role, name: &str| {
        let mut matches = program
            .kernels
            .iter()
            .zip(&emissions)
            .filter(|(k, _)| k.function == function)
            .flat_map(|(kernel, emission)| {
                emission
                    .signature
                    .resources()
                    .filter(move |resource| {
                        resource.role == role
                            && resource.source_local.is_some_and(|local| {
                                emission.function.locals.iter().any(|decl| {
                                    decl.id == local
                                        && decl
                                            .name
                                            .is_some_and(|symbol| interner.resolve(symbol) == name)
                                })
                            })
                    })
                    .map(move |resource| {
                        kernel
                            .resources
                            .iter()
                            .find(|slot| {
                                slot.binding.binding == resource.binding
                                    && slot.binding.group == resource.group
                            })
                            .unwrap()
                            .buffer
                            .id
                    })
            });
        let buffer = matches
            .next()
            .unwrap_or_else(|| panic!("no resource {function:?} {role:?} {name}"));
        assert!(matches.next().is_none());
        buffer
    };
    let dx = binding(
        MirFunctionId(COMPANION_FN),
        MirKernelResourceRole::Output,
        "gx",
    );
    let dy = binding(
        MirFunctionId(COMPANION_FN),
        MirKernelResourceRole::Output,
        "gw",
    );
    assert_ne!(dx, dy);
    assert_eq!(binding(step_id, MirKernelResourceRole::Input, "x"), dx);
    assert_eq!(binding(step_id, MirKernelResourceRole::Input, "y"), dy);
    for id in [dx, dy] {
        assert!(
            program
                .kernels
                .iter()
                .flat_map(|kernel| &kernel.resources)
                .filter(|resource| resource.buffer.id == id)
                .all(|resource| resource.buffer.lifetime == BufferLifetime::PerStep)
        );
    }
    let a = binding(step_id, MirKernelResourceRole::Input, "a");
    let b = binding(step_id, MirKernelResourceRole::Input, "b");
    assert_ne!(a, b);
    assert_eq!(
        binding(
            MirFunctionId(COMPANION_FN),
            MirKernelResourceRole::Input,
            "a"
        ),
        a
    );
    assert_eq!(
        binding(
            MirFunctionId(COMPANION_FN),
            MirKernelResourceRole::Input,
            "b"
        ),
        b
    );
    assert_eq!(binding(step_id, MirKernelResourceRole::Output, "new_a"), a);
    assert_eq!(binding(step_id, MirKernelResourceRole::Output, "new_b"), b);
    for id in [a, b] {
        let slots: Vec<_> = program
            .kernels
            .iter()
            .filter(|k| k.function == step_id)
            .flat_map(|k| &k.resources)
            .filter(|r| r.buffer.id == id)
            .collect();
        assert_eq!(slots.len(), 2);
        assert!(
            slots
                .iter()
                .all(|r| r.buffer.lifetime == BufferLifetime::PerProgram)
        );
    }
    // Run the actual emitted kernels twice with resident buffers. The companion computes
    // g = p * 0.5 and the step computes p - g, so two steps quarter each leaf exactly.
    let upstream = binding(
        MirFunctionId(COMPANION_FN),
        MirKernelResourceRole::Input,
        "upstream",
    );
    let mut buffers: BTreeMap<BufferId, Vec<f32>> = program
        .kernels
        .iter()
        .flat_map(|kernel| &kernel.resources)
        .map(|resource| (resource.buffer.id, vec![0.0; 2]))
        .collect();
    buffers.insert(a, vec![4.0, 8.0]);
    buffers.insert(b, vec![12.0, 16.0]);
    buffers.insert(upstream, vec![0.5, 0.5]);
    for _ in 0..2 {
        for launch in &program.launches {
            let unit = &program.kernels[launch.kernel_index];
            let emission = &emissions[launch.kernel_index];
            let projected_types = emission
                .types
                .as_ref()
                .map(|snapshot| TypeTable::from_snapshot(snapshot.clone()).unwrap());
            let context = projected_types
                .as_ref()
                .map(|types| validated.validation().with_types(types));
            let lane = crate::lane::LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context: context.as_ref().unwrap_or_else(|| validated.validation()),
                domain: Some(0),
                rank: 1,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            let kir = crate::lane::lower_tensor_kernel(
                &lane,
                &unit.plan,
                &radix_kir::Target::cranelift(),
                radix_kir::KernelTier::Default,
                radix_kir::Determinism::Bounded,
            )
            .unwrap();
            let compiled =
                radix_kir_clif::kir::compile_lane_stage(&kir, &radix_kir::Target::cranelift(), 0)
                    .unwrap();
            let mut inline: Vec<Vec<u8>> = compiled
                .stage
                .bindings
                .iter()
                .map(|binding| match &binding.source {
                    radix_kir::BindingSource::FaultRecord => vec![0; 16],
                    radix_kir::BindingSource::Constants(block) => block
                        .pack(|value| match value {
                            radix_kir::ConstantValue::Window(_) => Ok::<_, String>(
                                [0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat(),
                            ),
                            radix_kir::ConstantValue::SlabOrigin { .. } => Ok(vec![0; 16]),
                            radix_kir::ConstantValue::Scalar { .. } => Ok(vec![0; 8]),
                            radix_kir::ConstantValue::Extent { .. } => {
                                Ok(2u32.to_le_bytes().to_vec())
                            }
                        })
                        .unwrap(),
                    _ => Vec::new(),
                })
                .collect();
            let mut rows = Vec::new();
            for (index, binding) in compiled.stage.bindings.iter().enumerate() {
                match &binding.source {
                    radix_kir::BindingSource::Param(param) => {
                        let slot: u32 = param.name().strip_prefix('b').unwrap().parse().unwrap();
                        let resource = unit
                            .resources
                            .iter()
                            .find(|resource| resource.binding.binding == slot)
                            .unwrap();
                        let data = buffers.get_mut(&resource.buffer.id).unwrap();
                        rows.push(radix_kir_clif::abi::PackedArgRepr {
                            read: data.as_ptr().cast(),
                            scratch: if resource.access == MirKernelResourceAccess::Read {
                                std::ptr::null_mut()
                            } else {
                                data.as_mut_ptr().cast()
                            },
                            len: data.len() * std::mem::size_of::<f32>(),
                            element: if resource.access == MirKernelResourceAccess::Read {
                                0
                            } else {
                                4
                            },
                        });
                    }
                    radix_kir::BindingSource::FaultRecord
                    | radix_kir::BindingSource::Constants(_) => {
                        rows.push(radix_kir_clif::abi::PackedArgRepr {
                            read: inline[index].as_ptr().cast(),
                            scratch: inline[index].as_mut_ptr().cast(),
                            len: inline[index].len(),
                            element: 0,
                        })
                    }
                    other => panic!("unexpected binding {other:?}"),
                }
            }
            let mut status = [0u32; 4];
            // SAFETY: every buffer and inline argument remains live for the synchronous call.
            unsafe { compiled.entry()(0, 2, rows.as_ptr(), rows.len(), status.as_mut_ptr()) };
            assert_eq!(
                status[radix_kir_clif::abi::STATUS_KIND],
                radix_kir_clif::abi::STATUS_OK
            );
        }
    }
    assert_eq!(buffers[&a], [1.0, 2.0]);
    assert_eq!(buffers[&b], [3.0, 4.0]);

    // A nonexistent sibling must not alias the selected leaf with the same prefix.
    let mut invalid = facts.clone();
    invalid.gradients[0].consumer_path = path(frozen);
    let error = build_device_program_with_emissions(
        &validated,
        interner,
        &companions,
        Some(&invalid),
        DeviceProgramLifetime::RepeatingStep,
        &fixture_metadata(&validated.program().functions),
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect_err("unresolved nested gradient must be refused");
    assert!(
        matches!(error, crate::device_program::DeviceProgramBuildError::UnresolvedRecordSelection { selection: actual } if actual == selection)
    );
    let mut invalid = facts.clone();
    invalid.trainable[0].update_path = path(frozen);
    let error = build_device_program_with_emissions(
        &validated,
        interner,
        &companions,
        Some(&invalid),
        DeviceProgramLifetime::RepeatingStep,
        &fixture_metadata(&validated.program().functions),
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect_err("forwarded leaf is not an update");
    assert!(
        matches!(error, crate::device_program::DeviceProgramBuildError::UnresolvedRecordSelection { selection: actual } if actual == selection)
    );
    let diagnostic = selection.diagnostic();
    assert_eq!(diagnostic.code.as_deref(), Some("E1750"));
    for (name, value) in [
        ("companion", selection.companion.0.to_string()),
        ("parameter", selection.param.0.to_string()),
        ("slot", selection.slot.to_string()),
    ] {
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == name && arg.value == value)
        );
    }
}
