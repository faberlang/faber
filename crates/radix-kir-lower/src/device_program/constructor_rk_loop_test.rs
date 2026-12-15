use super::*;

fn rk2_functions(types: &mut TypeTable, interner: &mut Interner) -> Vec<MirFunction> {
    let tensor = rank1_tensor_ty(types, 4);
    let unit = vacuum_ty(types);
    let mut functions = Vec::new();
    for (id, name, params) in [
        (1, "rk_stage", &[0, 1][..]),
        (2, "rhs_x", &[0, 2][..]),
        (3, "flux_x", &[0, 2][..]),
        (4, "coriolis_rotate", &[0][..]),
    ] {
        let explicit_out = matches!(id, 2 | 3);
        let mut statements = vec![collection_statement(
            MirCollectionOp::TensorAdd,
            if id == 1 { &[0, 1] } else { &[0, 0] },
            if explicit_out { 3 } else { 2 },
            tensor,
        )];
        if explicit_out {
            statements.push(copy_statement(2, 3, tensor));
        }
        let mut kernel = device_function(
            id,
            interner,
            name,
            &[
                (0, "input", tensor),
                (1, "state", tensor),
                (2, "output", tensor),
                (3, "value", tensor),
            ],
            params,
            statements,
            (!explicit_out).then(|| MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            Vec::new(),
            if explicit_out { unit } else { tensor },
            true,
        );
        if explicit_out {
            kernel.params[1].mode = MirParamMode::MutRef;
        }
        functions.push(kernel);
    }
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let count = u32_ty(types);
    let mut host = device_function(
        5,
        interner,
        "main",
        &[
            (20, "ha", tensor),
            (21, "hb", tensor),
            (22, "xfm", tensor),
            (23, "x_mass", tensor),
            (24, "hc", tensor),
            (27, "keep_going", boolean),
            (28, "steps_left", count),
        ],
        &[20, 28],
        Vec::new(),
        None,
        Vec::new(),
        unit,
        false,
    );
    let marker = |op| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::EligibilityScope(op),
                args: Vec::new(),
                return_ty: unit,
            },
        },
        span: span(),
    };
    let temp = radix_mir::MirTempId(0);
    host.temps.push(radix_mir::MirTemp {
        id: temp,
        ty: tensor,
        span: span(),
    });
    let mut final_rotation = host_call_into(4, &[24], 20);
    let MirStatementKind::Call { destination, .. } = &mut final_rotation.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let mut move_result = copy_statement(20, 24, tensor);
    let MirStatementKind::Assign { value, .. } = &mut move_result.kind else {
        unreachable!()
    };
    value.kind = radix_mir::MirValueKind::Operand(MirOperand::Temp(temp));
    let block = |id, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span: span() },
        span: span(),
    };
    use MirTerminatorKind::{Branch, Goto, Return};
    use radix_mir::MirEligibilityScopeOp::{Enter, Exit};
    use radix_mir::{MirBinOp, MirConstant, MirValueKind};
    let test_count = |dst, op, rhs, ty| {
        lane_assign(
            MirPlace::local(MirLocalId(dst)),
            dst,
            MirValueKind::Binary {
                op,
                lhs: MirOperand::Place(MirPlace::local(MirLocalId(28))),
                rhs: MirOperand::Constant(MirConstant::Int(rhs)),
            },
            ty,
        )
    };
    // Deliberately store the second stage before the first in the block vector. The back edge
    // and inter-stage order must be read from the CFG, not from enumeration order.
    host.blocks = vec![
        block(0, vec![marker(Enter)], Goto(MirBlockId(1))),
        block(
            1,
            vec![test_count(27, MirBinOp::Gt, 0, boolean)],
            Branch {
                condition: MirOperand::Place(MirPlace::local(MirLocalId(27))),
                then_block: MirBlockId(2),
                else_block: MirBlockId(4),
            },
        ),
        block(
            3,
            vec![
                host_call(3, &[20, 22]),
                host_call(2, &[22, 23]),
                host_call_into(1, &[23, 20], 24),
                final_rotation,
                move_result,
                test_count(28, MirBinOp::Sub, 1, count),
            ],
            Goto(MirBlockId(1)),
        ),
        block(
            2,
            vec![
                host_call_into(4, &[20], 21),
                host_call(3, &[21, 22]),
                host_call(2, &[22, 23]),
                host_call_into(1, &[23, 21], 20),
            ],
            Goto(MirBlockId(3)),
        ),
        block(4, vec![marker(Exit)], Return(None)),
        block(5, vec![host_call_into(4, &[20], 21)], Return(None)),
    ];
    functions.push(host);
    functions
}

fn lower_rk2(
    types: &TypeTable,
    interner: &Interner,
    functions: Vec<MirFunction>,
) -> Result<(DeviceProgram, DeviceSemantics), crate::device_program::DeviceProgramBuildError> {
    let validated = validated(types, functions);
    build_device_program(
        &validated,
        interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
}

#[test]
fn split_rk2_loop_preserves_each_call_and_its_buffer_generation() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let functions = rk2_functions(&mut types, &mut interner);
    let (program, semantics) = lower_rk2(&types, &interner, functions)
        .expect("the split RK2 loop lowers without a dependency cycle");
    assert_eq!(
        program.kernels.len(),
        4,
        "repeated calls share declarations"
    );
    assert_eq!(
        program
            .launches
            .iter()
            .map(|launch| launch.kernel_index)
            .collect::<Vec<_>>(),
        [3, 2, 1, 0, 2, 1, 0, 3],
    );
    let positions: BTreeMap<_, _> = program
        .launches
        .iter()
        .enumerate()
        .map(|(position, launch)| (launch.id, position))
        .collect();
    let buffers: BTreeMap<_, _> = semantics
        .values
        .iter()
        .map(|value| {
            let SemanticValueOrigin::MirLocal {
                function: MirFunctionId(5),
                local,
            } = value.origin
            else {
                panic!(
                    "expected a host state or scratch local, got {:?}",
                    value.origin
                );
            };
            let buffer = semantics
                .bindings
                .iter()
                .find(|binding| binding.value == value.id)
                .unwrap()
                .buffer;
            (local, buffer)
        })
        .collect();
    assert_eq!(
        buffers.len(),
        5,
        "the two stages share their host scratch buffers"
    );
    let [ha, hb, flux, rhs, hc] = [20, 21, 22, 23, 24].map(|local| buffers[&local]);
    let edges: BTreeSet<_> = semantics
        .dependencies
        .iter()
        .map(|edge| {
            (
                positions[&edge.producer],
                positions[&edge.consumer],
                edge.buffer,
            )
        })
        .collect();
    assert_eq!(
        edges,
        BTreeSet::from([
            (0, 1, hb),
            (0, 3, hb),
            (1, 2, flux),
            (2, 3, rhs),
            (3, 4, ha),
            (3, 6, ha),
            (4, 5, flux),
            (5, 6, rhs),
            (6, 7, hc),
        ])
    );
    let first = program.launches[0];
    let last = program.launches[7];
    assert_eq!(
        program.loop_carried_reads(),
        [crate::device_program::LoopCarriedRead {
            buffer: ha,
            version: 1,
            previous_writer: last.id,
            reader: first.id,
        }]
    );
    let registry = program.buffer_registry();
    assert_eq!(
        registry.buffer(ha).unwrap().identity.lifetime,
        BufferLifetime::PerProgram
    );
    assert!(semantics.roots.contains(&first.id));
    assert!(
        semantics
            .initializations
            .iter()
            .any(|fact| fact.buffer == ha
                && fact.policy == crate::device_semantics::InitializationPolicy::HostProvided)
    );
    for (buffer, producers) in [(ha, [3, 7]), (flux, [1, 4]), (rhs, [2, 5])] {
        let value = semantics
            .bindings
            .iter()
            .find(|binding| binding.buffer == buffer)
            .unwrap()
            .value;
        assert_eq!(
            semantics
                .generations
                .iter()
                .filter(|generation| generation.value == value)
                .map(|generation| (generation.generation, positions[&generation.produced_by]))
                .collect::<Vec<_>>(),
            [(1, producers[0]), (2, producers[1])]
        );
    }
}

#[test]
fn a_conditional_continue_does_not_supply_a_linear_iteration_trace() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut functions = rk2_functions(&mut types, &mut interner);
    // The first stage may now jump straight to the next iteration, so the second stage's last
    // rotation is not necessarily the producer of the next iteration's first read.
    functions[4].blocks[3].terminator.kind = MirTerminatorKind::Branch {
        condition: MirOperand::Constant(radix_mir::MirConstant::Bool(true)),
        then_block: MirBlockId(3),
        else_block: MirBlockId(1),
    };
    let validated = validated(&types, functions);
    let kernels = (1..=4).map(MirFunctionId).collect();
    let wiring =
        crate::device_program::host_wiring::collect_host_wiring(validated.program(), &kernels);
    assert!(wiring.loops.is_empty());
}

#[test]
fn split_rk2_loop_keeps_initialization_and_finalization_calls_distinct() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut functions = rk2_functions(&mut types, &mut interner);
    let host = &mut functions[4];
    for (id, name) in [(25, "initial"), (26, "final")] {
        let mut local = host.locals[0].clone();
        local.id = MirLocalId(id);
        local.name = Some(interner.intern(name));
        host.locals.push(local);
    }
    let mut param = host.params[0].clone();
    param.local = MirLocalId(25);
    host.params.push(param);
    host.blocks[0]
        .statements
        .insert(0, host_call_into(4, &[25], 20));
    host.blocks[4].statements.push(host_call_into(4, &[20], 26));

    let (program, semantics) = lower_rk2(&types, &interner, functions).unwrap();
    assert_eq!(program.kernels.len(), 4);
    let launches = &program.launches;
    assert_eq!(
        launches
            .iter()
            .map(|launch| launch.kernel_index)
            .collect::<Vec<_>>(),
        [3, 3, 2, 1, 0, 2, 1, 0, 3, 3],
    );
    let ha = program
        .launch_resources(&launches[1])
        .unwrap()
        .iter()
        .find(|resource| resource.buffer.name == "ha")
        .unwrap()
        .buffer
        .id;
    assert_eq!(
        program.loop_carried_reads(),
        [crate::device_program::LoopCarriedRead {
            buffer: ha,
            version: 1,
            previous_writer: launches[8].id,
            reader: launches[1].id,
        }]
    );
    for (reader, writers) in [(1, &[0][..]), (9, &[8, 0][..])] {
        let producers = semantics
            .dependencies
            .iter()
            .filter(|edge| edge.buffer == ha && edge.consumer == launches[reader].id)
            .map(|edge| edge.producer)
            .collect::<Vec<_>>();
        assert_eq!(
            producers,
            writers
                .iter()
                .map(|&writer| launches[writer].id)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn finalization_uses_the_last_iteration_or_initial_storage_on_a_zero_trip_exit() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut functions = rk2_functions(&mut types, &mut interner);
    let host = &mut functions[4];
    let mut param = host.params[0].clone();
    param.local = MirLocalId(22);
    host.params.push(param);
    host.blocks[4].statements.push(host_call_into(4, &[22], 20));

    let (program, semantics) = lower_rk2(&types, &interner, functions).unwrap();
    let site = |block, statement| {
        program
            .loop_launches
            .iter()
            .find(|(_, site)| site.block == MirBlockId(block) && site.statement == statement)
            .map(|(&id, _)| id)
            .unwrap()
    };
    let exit = site(4, 1);
    let edge = semantics
        .dependencies
        .iter()
        .find(|edge| edge.consumer == exit)
        .unwrap();
    assert_eq!(
        edge.producer,
        site(3, 0),
        "exit reads the second flux result"
    );
    assert!(
        semantics
            .initializations
            .iter()
            .any(|init| init.buffer == edge.buffer
                && init.policy == crate::device_semantics::InitializationPolicy::HostProvided)
    );
    let [carry] = program.loop_carried_reads().try_into().unwrap();
    let carry: crate::device_program::LoopCarriedRead = carry;
    assert_eq!(
        carry.previous_writer,
        site(3, 3),
        "exit is not a carry producer"
    );
    assert_eq!(carry.reader, site(2, 0));
}

#[test]
fn an_independent_call_on_a_path_around_the_loop_keeps_its_own_launch() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut functions = rk2_functions(&mut types, &mut interner);
    let host = &mut functions[4];
    for (id, name) in [(25, "alternate_input"), (26, "alternate_output")] {
        let mut local = host.locals[0].clone();
        local.id = MirLocalId(id);
        local.name = Some(interner.intern(name));
        host.locals.push(local);
    }
    let mut param = host.params[0].clone();
    param.local = MirLocalId(25);
    host.params.push(param);
    let mut before = host.blocks[1].statements[0].clone();
    if let MirStatementKind::Assign { value, .. } = &mut before.kind {
        value.id = radix_mir::MirValueId(29);
    }
    host.blocks[0].statements.push(before);
    host.blocks[0].terminator.kind = MirTerminatorKind::Branch {
        condition: MirOperand::Place(MirPlace::local(MirLocalId(27))),
        then_block: MirBlockId(1),
        else_block: MirBlockId(5),
    };
    host.blocks[5].statements[0] = host_call_into(4, &[25], 26);

    let (program, semantics) = lower_rk2(&types, &interner, functions).unwrap();
    assert_eq!(program.kernels.len(), 4);
    assert_eq!(program.launches.len(), 9);
    let (&id, call) = program
        .loop_launches
        .iter()
        .find(|(_, call)| call.block == MirBlockId(5))
        .unwrap();
    assert!(call.trace.is_none());
    assert_eq!(
        program
            .launches
            .iter()
            .find(|launch| launch.id == id)
            .unwrap()
            .kernel_index,
        3
    );
    assert!(semantics.roots.contains(&id));
    assert!(
        semantics
            .dependencies
            .iter()
            .all(|edge| edge.producer != id && edge.consumer != id)
    );
    assert_eq!(program.loop_carried_reads().len(), 1);
}
