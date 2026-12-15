//! Partitioned recoverable writes need a global publication boundary.

use super::*;

#[test]
fn recoverable_prefix_refuses_spanned_source_until_global_recovery_exists() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;

    // The dispatcher regression fixture must reach a grid recipe with a
    // reflected recoverable throw, not merely an unrelated fallback.
    let grid = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "grid.fab",
        include_str!("recoverable_grid_fixture.fab"),
    )
    .unwrap_or_else(|errors| panic!("grid analysis: {errors:?}"));
    let grid = lower_analyzed_unit(grid.application_view(), MirLoweringOptions::default())
        .expect("grid lowering");
    let (grid_program, _, grid_emissions) =
        crate::device_program::build_device_program_with_emissions(
            &grid.validated,
            &grid.interner,
            &grid.companions,
            None,
            crate::device_program::DeviceProgramLifetime::SingleRun,
            &grid.device_function_metadata,
            &crate::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("grid device program");
    assert_eq!(grid_program.kernels.len(), 1);
    let grid_unit = &grid_program.kernels[0];
    assert!(matches!(
        grid_unit.plan,
        crate::CollectionKernelPlan::GridReduce { .. }
    ));
    assert!(
        !crate::profile::fault_slots(grid_unit, &grid_emissions[0], grid.validated.validation())
            .0
            .is_empty()
    );

    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/kernel-launch/a-lowest-lane-fault-keeps-only-the-prefix-writes/main.fab"
    ));
    let kernel_source = source.split("main {").next().expect("corpus kernel");
    let source = format!(
        "{}\nmain {{\n    let tensor<i32, [64]> src ← ti32[64] {{}}\n    mut tensor<i32, [64]> out ← ti32[64] {{}}\n    do all {{ thrower(src, mut out) }} catch err {{ }}\n}}",
        kernel_source.replace("import from \"norma:console\"", "")
    );
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "main.fab",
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
    let unit = &device.kernels[0];
    let crate::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("expected lane grid: {:?}", unit.plan);
    };
    assert!(nested_workgroup.is_none());
    let emission = &emissions[0];
    let context = lowered.validated.validation();
    let (recoverable, checked_slots) = crate::profile::fault_slots(unit, emission, context);
    assert_eq!(recoverable.len(), 3);
    let kernel = LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    // Simulate a stale fault-record allocation on a real emitted kernel and
    // run the reflection path, rather than supplying an invented site list.
    let mut stale = emission.clone();
    let fault = stale
        .signature
        .extra_inputs
        .iter_mut()
        .find_map(|resource| {
            if let radix_mir::MirKernelResourceKind::FaultRecord { sites } = &mut resource.kind {
                Some(sites)
            } else {
                None
            }
        })
        .expect("fault record");
    *fault += 1;
    let (unreflected_sites, unchecked) = crate::profile::fault_slots(unit, &stale, context);
    assert!(unreflected_sites.is_empty());
    let unreflected = LaneKernel {
        signature: &stale.signature,
        recoverable: &unreflected_sites,
        checked_slots: &unchecked,
        ..kernel
    };
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        assert_eq!(
            lower_lane_kernel(
                &unreflected,
                &target,
                KernelTier::Default,
                Determinism::Bounded
            )
            .unwrap_err(),
            LowerError::NotYet {
                recipe: crate::lane::RECOVERABLE_LANE_RECIPE
            }
        );
        assert_eq!(
            crate::lane::lower_spanned_lane_kernel(
                &unreflected,
                &target,
                KernelTier::Default,
                Determinism::Bounded
            )
            .unwrap_err(),
            LowerError::NotYet {
                recipe: crate::lane::RECOVERABLE_SPANNED_RECIPE
            }
        );
        assert!(crate::lane::refuse_recoverable_cooperative_gpu(&unreflected, &target).is_err());
    }
    let kernel = LaneKernel {
        signature: &emission.signature,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
        ..unreflected
    };
    // Nested partitioned kernels must report the publication refusal before
    // the generic unsupported-shape fallback can select an older emitter.
    let nested_kernel = LaneKernel {
        nested_workgroup: Some(128),
        ..kernel
    };
    assert_eq!(
        crate::lane::lower_spanned_lane_kernel(
            &nested_kernel,
            &Target::metal(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .unwrap_err(),
        LowerError::NotYet {
            recipe: crate::lane::RECOVERABLE_SPANNED_RECIPE
        }
    );
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        assert_eq!(
            crate::lane::lower_spanned_lane_kernel(
                &kernel,
                &target,
                KernelTier::Default,
                Determinism::Bounded
            )
            .unwrap_err(),
            LowerError::NotYet {
                recipe: crate::lane::RECOVERABLE_SPANNED_RECIPE
            },
        );
        let plain = lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
            .expect("plain recoverable lanes carry a replay window");
        assert!(matches!(
            plain.stages[0].span,
            radix_kir::StageSpan::SplitLanes { .. }
        ));
        assert!(plain.stages[0].lane_window().is_some());
        radix_kir::validate(&plain, &target).expect("transactional lane program validates");
        // Exercise the actual publication guard on the emitted transactional
        // kernel with cross-lane scratch traffic. Scratch is not snapshotted.
        let mut scratch_program = plain.clone();
        scratch_program.scratch.push(radix_kir::Scratch {
            name: "prefix_scratch".into(),
            elem: radix_kir::ScalarType::U32.into(),
            len: radix_kir::Size::lit(256),
            init: radix_kir::ScratchInit::Zero,
        });
        let radix_kir::StageSpan::SplitLanes { owned, lanes, .. } =
            &mut scratch_program.stages[0].span
        else {
            unreachable!()
        };
        owned.push(radix_kir::OwnedWrite {
            target: radix_kir::WriteTarget::Scratch("prefix_scratch".into()),
            bytes_per_unit: radix_kir::Size::lit(4),
            order: radix_kir::UnitOrder::Ascending,
            total_bytes: lanes.clone().times(radix_kir::Size::lit(4)),
        });
        let body = &mut scratch_program.stages[0].kernel_mut().unwrap().body;
        let wide = |e| radix_kir::build::expr::convert(e, radix_kir::ScalarType::U64);
        let at = radix_kir::build::expr::scratch_at(
            "prefix_scratch",
            radix_kir::build::expr::add(
                wide(radix_kir::build::expr::extract(
                    radix_kir::build::expr::range_of("lanes"),
                    0,
                )),
                radix_kir::build::expr::add(
                    radix_kir::build::expr::mul(
                        wide(radix_kir::build::expr::group_x()),
                        wide(radix_kir::build::expr::group_size_x()),
                    ),
                    wide(radix_kir::build::expr::thread_x()),
                ),
            ),
        );
        body.insert(
            0,
            radix_kir::Stmt::Store {
                target: at.clone(),
                value: radix_kir::build::expr::lit_u32(1),
                width: radix_kir::types::AccessWidth::W1,
                policy: radix_kir::ir::StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        );
        body.insert(
            1,
            radix_kir::Stmt::Store {
                target: at,
                value: radix_kir::build::expr::load(radix_kir::build::expr::scratch_at(
                    "prefix_scratch",
                    radix_kir::build::expr::lit_u32(0),
                )),
                width: radix_kir::types::AccessWidth::W1,
                policy: radix_kir::ir::StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        );
        radix_kir::validate(&scratch_program, &target).expect("scratch program validates");
        assert_eq!(
            crate::lane::refuse_unsafe_speculative_prefix(&scratch_program, true).unwrap_err(),
            LowerError::NotYet {
                recipe: crate::lane::RECOVERABLE_LANE_RECIPE
            },
        );
        assert!(crate::lane::refuse_unsafe_speculative_prefix(&scratch_program, false).is_ok());
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer(
                "b0",
                radix_kir_oracle::Buffer::from_i32(&(1..=64).map(|n| n * 10).collect::<Vec<_>>()),
            )
            .with_buffer("b1", radix_kir_oracle::Buffer::from_i32(&[777; 64]))
            .with_range("lanes", 0, 38);
        let execution = radix_kir_oracle::run(&plain, &mut memory).expect("prefix replay runs");
        assert_eq!(execution.fault.expect("lane 37 throws").lane, 37);
        let output = memory.buffer("b1").expect("output").bytes();
        for lane in 0..64 {
            let value = i32::from_le_bytes(output[lane * 4..lane * 4 + 4].try_into().unwrap());
            assert_eq!(
                value,
                if lane <= 37 {
                    (lane as i32 + 1) * 10
                } else {
                    777
                }
            );
        }

        // The dispatcher replays one window per lane, including nonzero
        // window origins, to preserve visibility between dependent lanes.
        let mut serial = radix_kir_oracle::Memory::new()
            .with_buffer(
                "b0",
                radix_kir_oracle::Buffer::from_i32(&(1..=64).map(|n| n * 10).collect::<Vec<_>>()),
            )
            .with_buffer("b1", radix_kir_oracle::Buffer::from_i32(&[777; 64]));
        for lane in 0..38 {
            serial = serial.with_range("lanes", lane, lane + 1);
            let result = radix_kir_oracle::run(&plain, &mut serial).expect("single lane replay");
            assert_eq!(
                result.fault.map(|fault| fault.lane),
                (lane == 37).then_some(37)
            );
        }
        assert_eq!(serial.buffer("b1").unwrap().bytes(), output);
    }
    assert!(
        lower_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .is_ok()
    );
    assert!(
        crate::lane::lower_spanned_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .is_ok()
    );
}

#[test]
fn recoverable_prefix_spanning_keeps_nonfaultable_lane_kernels() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;

    let source = r#"+++ toml
locale = "en"
+++ faber
@ public
kernel copy(tensor<i32, [64]> src, mut tensor<i32, [64]> out) → void {
    for from src at [i] thread lane let v { out[[i]] ← v }
}
main {
    let tensor<i32, [64]> src ← ti32[64] {}
    mut tensor<i32, [64]> out ← ti32[64] {}
    do all { copy(src, mut out) }
}
"#;
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "main.fab",
        source,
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
    let unit = &device.kernels[0];
    let crate::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("expected lane grid: {:?}", unit.plan);
    };
    let emission = &emissions[0];
    let context = lowered.validated.validation();
    let (recoverable, checked_slots) = crate::profile::fault_slots(unit, emission, context);
    assert!(recoverable.is_empty());
    let kernel = LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        assert!(
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded).is_ok()
        );
        let program = crate::lane::lower_spanned_lane_kernel(
            &kernel,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("nonfaultable spanning");
        radix_kir::validate(&program, &target).expect("valid KIR");
    }
}

#[test]
fn recoverable_writer_cannot_read_its_writable_storage_speculatively() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;

    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/kernel-launch/a-lowest-lane-fault-keeps-only-the-prefix-writes/main.fab"
    ));
    let kernel_source = source
        .split("main {")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"", "")
        .replace("out[[i]] ← v", "out[[i]] ← v + out[[i]]");
    let source = format!(
        "{kernel_source}\nmain {{\n    let tensor<i32, [64]> src ← ti32[64] {{}}\n    mut tensor<i32, [64]> out ← ti32[64] {{}}\n    do all {{ thrower(src, mut out) }} catch err {{ }}\n}}"
    );
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "main.fab",
        &source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).unwrap();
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
    .unwrap();
    let unit = &device.kernels[0];
    let crate::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("expected lane grid: {:?}", unit.plan);
    };
    let emission = &emissions[0];
    let context = lowered.validated.validation();
    let (recoverable, checked_slots) = crate::profile::fault_slots(unit, emission, context);
    let kernel = LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        assert_eq!(
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .unwrap_err(),
            LowerError::NotYet {
                recipe: crate::lane::RECOVERABLE_LANE_RECIPE
            },
        );
    }
    assert!(
        lower_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded
        )
        .is_ok()
    );
}

#[test]
fn recoverable_prefix_replay_crosses_a_workgroup_boundary() {
    use radix_module::codegen::Target as FrontendTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;
    let source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/behavior/kernel-launch/a-lowest-lane-fault-keeps-only-the-prefix-writes/main.fab"
    ));
    let kernel_source = source
        .split("main {")
        .next()
        .expect("corpus kernel")
        .replace("[64]", "[256]")
        .replace("i ≡ 51", "i ≡ 151")
        .replace("i ≡ 37", "i ≡ 137")
        .replace("i ≡ 52", "i ≡ 152");
    let source = format!(
        "{}\nmain {{\n    let tensor<i32, [256]> src ← ti32[256] {{}}\n    mut tensor<i32, [256]> out ← ti32[256] {{}}\n    do all {{ thrower(src, mut out) }} catch err {{ }}\n}}",
        kernel_source.replace("import from \"norma:console\"", "")
    );
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(FrontendTarget::HirTypeScript)),
        "main.fab",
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
    let unit = &device.kernels[0];
    let crate::CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        ..
    } = &unit.plan
    else {
        panic!("expected lane grid: {:?}", unit.plan);
    };
    assert!(nested_workgroup.is_none());
    let emission = &emissions[0];
    let context = lowered.validated.validation();
    let (recoverable, checked_slots) = crate::profile::fault_slots(unit, emission, context);
    assert_eq!(recoverable.len(), 3);
    let kernel = LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: *source_resource,
        rank: *rank,
        nested_workgroup: *nested_workgroup,
        functions: &lowered.validated.program().functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };

    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let program =
            lower_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
                .expect("recoverable lane lowering");
        radix_kir::validate(&program, &target).expect("valid replay program");
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer(
                "b0",
                radix_kir_oracle::Buffer::from_i32(&(1..=256).collect::<Vec<_>>()),
            )
            .with_buffer("b1", radix_kir_oracle::Buffer::from_i32(&[777; 256]));
        for lane in 0..138 {
            memory = memory.with_range("lanes", lane, lane + 1);
            let result = radix_kir_oracle::run(&program, &mut memory).expect("replay");
            assert_eq!(result.fault.map(|f| f.lane), (lane == 137).then_some(137));
        }
        let output = memory.buffer("b1").unwrap().bytes();
        for lane in 0..256 {
            let value = i32::from_le_bytes(output[lane * 4..lane * 4 + 4].try_into().unwrap());
            assert_eq!(value, if lane <= 137 { lane as i32 + 1 } else { 777 });
        }
    }
}
