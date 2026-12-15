use radix_mir::{MirIntrinsic, MirShapeExpr, MirStatementKind};
use radix_module::codegen::Target;
use radix_module::driver::{Config, Session};
use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
use radix_module::program::analyze_prepared_program_name;

#[test]
fn runtime_empty_rope_source_geometry() {
    let source =
        include_str!("../../../corpus/behavior/device-programs/empty-runtime-rope/main.fab");
    let body = source
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    // The standalone module analyzer has no Norma package; keep all call expressions and types.
    let body = body
        .lines()
        .filter(|line| !line.contains("import from") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "empty-runtime-rope.fab",
        &source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("lowering");
    // All checks must use a tensor operand for every tensor axis. In particular the
    // nested angles(table) check must not inherit its outer call's argument 2.
    let mut checked = 0;
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                let MirIntrinsic::TensorShapeCheck(check) = &call.intrinsic else {
                    continue;
                };
                for relation in &check.relations {
                    for expr in [&relation.left, &relation.right] {
                        if let MirShapeExpr::TensorAxis { argument, .. } = expr {
                            // Shape-check argument vectors contain the input followed by the two
                            // scalar witnesses on each helper call; an axis can only read input 0.
                            if call.args.len() == 3 {
                                assert_eq!(
                                    *argument, 0,
                                    "nested helper axis refers to a scalar: {check:?}"
                                );
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked >= 4);
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    let (index, kernel) = device
        .kernels
        .iter()
        .enumerate()
        .find(|(_, k)| matches!(k.plan, crate::CollectionKernelPlan::Rope(_)))
        .expect("rope");
    let operands = crate::recipes::rope_operands(&emissions[index], &kernel.plan)
        .expect("recognized operands");
    assert_eq!((operands.input, operands.table, operands.output), (0, 1, 3));
    assert_eq!(operands.pos, crate::recipes::RopeOperand::Binding(2));
    assert_eq!(operands.dim, crate::recipes::RopeOperand::Literal(4));
    let signature = &emissions[index].signature;
    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| f.id == kernel.function)
        .unwrap();
    assert_eq!(signature.input.source_local, Some(function.params[1].local));
    let table = signature
        .extra_inputs
        .iter()
        .find(|r| r.binding == operands.table)
        .unwrap();
    let pos = signature
        .extra_inputs
        .iter()
        .find(|r| r.binding == 2)
        .unwrap();
    assert_eq!(table.source_local, Some(function.params[2].local));
    assert_eq!(pos.source_local, Some(function.params[0].local));
    assert_eq!(
        kernel
            .resources
            .iter()
            .map(|r| r.binding.binding)
            .collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        kernel.resources[0].version.element_ty,
        kernel.resources[1].version.element_ty
    );
    assert_eq!(
        kernel.resources[0].version.element_ty,
        kernel.resources[3].version.element_ty
    );
    assert_eq!(kernel.resources[2].version.element_count, 1);
    assert!(kernel.resources.iter().all(|r| r.version.shape.is_none()));
    let shapes = [vec![0, 6], vec![0, 2, 3], vec![1], vec![0, 6]];
    use crate::device_program::launch_geometry::{
        GEOMETRY_SHAPE_NOT_COVERED, LaunchStages, launch_stages_for_call,
    };
    assert_eq!(
        launch_stages_for_call(kernel, &shapes),
        Ok(LaunchStages::Empty)
    );
    let nonempty = [vec![2, 6], vec![2, 2, 3], vec![1], vec![2, 6]];
    assert!(!matches!(
        launch_stages_for_call(kernel, &nonempty),
        Ok(LaunchStages::Empty)
    ));
    for table in [vec![1, 2, 3], vec![0, 3, 3]] {
        let mut bad = shapes.clone();
        bad[1] = table;
        assert_eq!(
            launch_stages_for_call(kernel, &bad).unwrap_err().code,
            GEOMETRY_SHAPE_NOT_COVERED
        );
    }
}
