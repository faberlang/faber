use super::*;
use crate::device_program::{DeviceProgramBuildOptions, build_device_program_with_emissions};
use radix_mir::MirNamedOperand;
use radix_mir::abi::MirKernelResourceRole;

#[test]
fn record_carried_fold_wires_real_record_assembly() {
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
        call.args = [(0, p), (1, g)]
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
