use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_module::codegen::Target as FrontendTarget;
use radix_module::driver::{Config, Session};
use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
use radix_module::program::analyze_prepared_program_name;
use std::collections::BTreeMap;

fn rank3_operands(source: &str) -> Vec<Result<super::GridOperands, crate::LowerError>> {
    let body = source
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    let body = body
        .lines()
        .filter(|line| !line.contains("import from") && !line.contains("console.out"))
        .collect::<Vec<_>>()
        .join("\n");
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "rank3.fab",
        &source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("lowering");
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
    let mut results = Vec::new();
    for (kernel, emission) in device.kernels.iter().zip(&emissions) {
        if !matches!(
            kernel.plan,
            crate::CollectionKernelPlan::GridReduce { rank: 3, .. }
        ) {
            continue;
        }
        results.push(super::grid_operands(
            emission,
            &kernel.plan,
            &lowered.validated.program().functions,
            lowered.validated.validation(),
        ));
    }
    results
}

#[test]
fn rank3_light_axis_reductions_lower_from_source() {
    let source =
        include_str!("../../../corpus/behavior/device-programs/rank3-light-axis-sum/main.fab");
    let source = source.replace("main {", "@ public\nkernel unsafe_key(tf32[2, 4, 3] terms) → tf32[2, 4] {\n    return reduce via sum from terms at [y, x, light] per [y + 1, x] thread lane let value {\n        return value\n    }\n}\n\nmain {");
    let mut seen = 0;
    let mut refused = 0;
    for result in rank3_operands(&source) {
        let operands = match result {
            Ok(operands) => operands,
            Err(crate::LowerError::NotYet {
                recipe: "a grouped grid reduction whose key is not proven to land in its bucket",
            }) => {
                refused += 1;
                continue;
            }
            Err(e) => panic!("grid operands: {e:?}"),
        };
        for target in [Target::cranelift(), Target::metal()] {
            let elems = BTreeMap::from([
                (operands.source.expect("tensor source"), ScalarType::F32),
                (operands.output, ScalarType::F32),
            ]);
            let programs = super::lower_grid_kernel(
                "lights",
                &operands,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|e| panic!("{target:?}: {e:?}"));
            radix_kir::validate(&programs[0], &target)
                .unwrap_or_else(|e| panic!("validation {target:?}: {e:?}"));
            let values: Vec<f32> = (0..2)
                .flat_map(|y| {
                    (0..4).flat_map(move |x| {
                        (0..3).map(move |l| ((1 + y * 4 + x + l) * [1, 2, 4][l]) as f32)
                    })
                })
                .collect();
            let input = format!("b{}", operands.source.expect("tensor source"));
            let output = format!("b{}", operands.output);
            let mut memory = radix_kir_oracle::Memory::new()
                .with_buffer(&input, radix_kir_oracle::Buffer::from_f32(&values))
                .with_buffer(
                    &output,
                    radix_kir_oracle::Buffer::zeroed(ScalarType::F32, 8),
                )
                .with_extent(&input, 0, 2)
                .with_extent(&input, 1, 4)
                .with_extent(&input, 2, 3);
            radix_kir_oracle::run(&programs[0], &mut memory)
                .unwrap_or_else(|e| panic!("{target:?}: {e:?}"));
            assert_eq!(
                memory.buffer(&output).unwrap().f32s(),
                (0..8)
                    .map(|i| (7 * (1 + i) + 10) as f32)
                    .collect::<Vec<_>>()
            );
        }
        seen += 1;
    }
    assert_eq!(seen, 2);
    assert_eq!(refused, 1);
}

#[test]
fn rank3_retained_prefix_sums_use_one_stage() {
    let source = include_str!("../../../corpus/device/grouped-rank3-prefix/src/main.fab");
    let mut seen = Vec::new();
    for result in rank3_operands(source) {
        let operands = result.expect("grid operands");
        let shape: Vec<_> = operands
            .group
            .as_ref()
            .expect("grouped")
            .axes
            .iter()
            .map(|axis| axis.extent)
            .collect();
        let prefix = match shape.as_slice() {
            [2, 3] | [2] => true,
            [2, 4] => false,
            _ => panic!("unexpected group shape: {shape:?}"),
        };
        let elems = BTreeMap::from([
            (operands.source.expect("tensor source"), ScalarType::F32),
            (operands.output, ScalarType::F32),
        ]);
        for target in [Target::cranelift(), Target::metal()] {
            let [program] = super::lower_grid_kernel(
                "rank3_prefix",
                &operands,
                &elems,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{shape:?} {}: {error}", target.id))
            .try_into()
            .unwrap();
            radix_kir::validate(&program, &target)
                .unwrap_or_else(|error| panic!("{shape:?} {}: {error:?}", target.id));
            if prefix {
                assert_eq!(program.stages.len(), 1, "{shape:?} {}", target.id);
                assert!(program.scratch.is_empty(), "{shape:?} {}", target.id);
            } else {
                assert!(program.stages.len() > 1, "strided {shape:?} {}", target.id);
            }
        }
        seen.push(shape);
    }
    seen.sort();
    assert_eq!(seen, vec![vec![2], vec![2, 3], vec![2, 4]]);
}
