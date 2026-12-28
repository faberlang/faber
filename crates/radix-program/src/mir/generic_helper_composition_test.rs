//! Default-mode package composition of verified local ordinary helpers.
//!
//! A size-generic public kernel in a package SIBLING unit that calls a
//! same-module ordinary `fn` helper specializes at the consumer's concrete
//! call. Default (explicit) device mode admits the proved helper as a device
//! variant, and the specialized instance's device body composes it: no call
//! site targeting the host helper (or its fragment) survives, and the
//! helper's arithmetic appears inline in the instance body. The host helper
//! body itself stays unchanged in the merged program.

use super::*;

/// The sibling module: an ordinary scalar helper plus the size-generic public
/// kernel calling it from the thread-lane body.
pub(super) const ORDINARY_HELPER_KERNEL: &str = r#"+++
locale = "en"
+++
fn twice(f32 v) → f32 {
    return v * 2.0
}

@ kernel
@ public
fn swap<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← twice(src[[j, i]])
    }
}
"#;

pub(super) const MAIN: &str = r#"+++
locale = "en"
+++
import from "./k" k

main {
    let tensor<f32, [2, 2]> src ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
    mut tensor<f32, [2, 2]> dst ← tf32[2, 2] {}
    k.swap(src, mut dst)
    print dst[[0, 1]]
}
"#;

pub(super) fn write_helper_package(dir: &Path, module: &str) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"helper-compose\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n",
    )
    .expect("write faber.toml");
    fs::write(src.join("k.fab"), module).expect("write k.fab");
    fs::write(src.join("main.fab"), MAIN).expect("write main.fab");
    src.join("main.fab")
}

/// Every `Call` statement and `TryCall` terminator callee in one function.
fn callees(function: &MirFunction) -> Vec<MirCallee> {
    let mut sites = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Call { callee, .. } = &statement.kind {
                sites.push(callee.clone());
            }
        }
        if let MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind {
            sites.push(callee.clone());
        }
    }
    sites
}

/// The default-mode generic package regression: the specialized `swap`
/// instance composes the ordinary helper, and the host helper stays a symbol.
#[test]
fn specialized_generic_kernel_composes_ordinary_helper_in_default_mode() {
    let dir = crate::test_support::test_temp_dir("helper-compose-default");
    let entry = write_helper_package(dir.as_ref(), ORDINARY_HELPER_KERNEL);
    // Config::default() is the default (explicit) device mode: no eligible
    // opt-in selects helper admission.
    let config = Config::default().with_library_home(dir.join("libhome"));
    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let functions = &lowered.validated.program().functions;
            let name_of = |id: MirFunctionId| {
                functions
                    .iter()
                    .find(|function| function.id == id)
                    .and_then(|function| function.name)
                    .map_or_else(|| format!("{id:?}=?"), |symbol| {
                        lowered.interner.resolve(symbol).to_owned()
                    })
            };
            let registration = lowered
                .imported_device_registrations
                .iter()
                .find(|registration| registration.route.identity.name == "swap")
                .unwrap_or_else(|| {
                    panic!(
                        "swap must register; got {:?}",
                        lowered
                            .imported_device_registrations
                            .iter()
                            .map(|registration| registration.route.identity.name.clone())
                            .collect::<Vec<_>>()
                    )
                });
            let instance = functions
                .iter()
                .find(|function| function.id == registration.function)
                .expect("the specialized swap instance must exist in the merged program");
            let row = lowered
                .device_function_metadata
                .get(&registration.function)
                .unwrap_or_else(|| {
                    panic!(
                        "the specialized swap instance must carry a device row; rows: {:?}",
                        lowered
                            .device_function_metadata
                            .keys()
                            .map(|id| name_of(*id))
                            .collect::<Vec<_>>()
                    )
                });
            assert_eq!(row.identity.parent, registration.function);
            assert_eq!(row.visibility, radix_mir::MirFunctionVisibility::Public);

            // The host helper body stays a merged-program symbol.
            let helper = functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == "twice")
                })
                .expect("the ordinary host helper body must survive in the merged program");
            // The admitted device fragment: an inferred helper row parented
            // by the host original.
            let fragment = lowered
                .device_function_metadata
                .iter()
                .find(|(_, row)| {
                    row.identity.parent == helper.id
                        && row.origin == radix_mir::MirFunctionOrigin::InferredKernelHelper
                })
                .map(|(id, _)| *id);
            let helper_source = helper.source.expect("ordinary helper has a source definition");
            let mut refused = vec![helper.id];
            refused.extend(fragment);

            // No surviving call to the host helper or its fragment from the
            // specialized device body, including calls still using a source
            // definition rather than a resolved function ID.
            let surviving = callees(instance)
                .into_iter()
                .filter(|callee| match callee {
                    MirCallee::Function(id) => refused.contains(id),
                    MirCallee::Definition { source, .. } => *source == helper_source,
                    MirCallee::Closure(_) | MirCallee::Value(_) => false,
                })
                .collect::<Vec<_>>();
            assert!(
                surviving.is_empty(),
                "the specialized swap body must not call the host helper or its fragment \
                 (helper {:?}, fragment {:?}); surviving callees: {:?}",
                helper.id,
                fragment,
                surviving
                    .iter()
                    .map(|callee| match callee {
                        MirCallee::Function(id) => name_of(*id),
                        other => format!("{other:?}"),
                    })
                    .collect::<Vec<_>>()
            );

            // The helper's arithmetic is composed inline into the instance
            // body: a multiply by the 2.0 constant, either carried directly on
            // the operand or bound to the temp the splice materialized first.
            let statements = instance
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .collect::<Vec<_>>();
            let bound_two = |operand: &MirOperand| match operand {
                MirOperand::Constant(MirConstant::Float(value)) => *value == 2.0,
                MirOperand::Temp(temp) => statements.iter().any(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::Assign {
                            place: radix_mir::MirPlace {
                                base: radix_mir::MirPlaceBase::Temp(dest),
                                ..
                            },
                            value: MirValue {
                                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))),
                                ..
                            },
                            ..
                        } if dest == temp && *value == 2.0
                    )
                }),
                _ => false,
            };
            let composed = statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign {
                        value: MirValue {
                            kind: MirValueKind::Binary {
                                op: radix_mir::MirBinOp::Mul,
                                rhs,
                                ..
                            },
                            ..
                        },
                        ..
                    } if bound_two(rhs)
                )
            });
            assert!(
                composed,
                "the helper's `v * 2.0` must compose into the specialized swap body"
            );
        },
    )
    .unwrap_or_else(|errors| panic!("package must lower green in default mode, got {errors:?}"));
}

#[test]
fn imported_generic_helper_extent_binds_in_both_placements() {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/imported-generic-helper-extent");
    let config = Config::default().with_library_home(root.clone());
    for source in [
        root.join("triga/exempla/app.fab"),
        root.join("standalone.fab"),
    ] {
        with_check_lowered_package_mir(
            &config,
            &source,
            &crate::test_support::test_mir_seams(),
            |lowered| {
                let (program, _, emissions) =
                    radix_kir_lower::device_program::build_device_program_with_emissions(
                        &lowered.validated,
                        &lowered.interner,
                        &radix_mir::device::MirCompanionMap::default(),
                        None,
                        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
                        &lowered.device_function_metadata,
                        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
                        None,
                    )
                    .unwrap_or_else(|error| panic!("{}: {error:?}", source.display()));
                assert_eq!(program.kernels.len(), 1);
                assert_eq!(emissions.len(), 1);
                for (unit, emission) in program.kernels.iter().zip(&emissions) {
                    assert!(emission.signature.resources().any(|resource| matches!(
                        resource.kind,
                        radix_mir::MirKernelResourceKind::TensorAxisExtent {
                            tensor_binding: 0,
                            axis: 0,
                        }
                    )));
                    let kernel = radix_kir_lower::lane::LaneKernel {
                        name: &unit.entry,
                        function: &emission.function,
                        signature: &emission.signature,
                        context: lowered.validated.validation(),
                        domain: Some(0),
                        rank: 1,
                        nested_workgroup: None,
                        functions: &lowered.validated.program().functions,
                        recoverable: &[],
                        checked_slots: &[],
                    };
                    let kir = radix_kir_lower::lane::lower_lane_kernel(
                        &kernel,
                        &radix_kir::Target::cranelift(),
                        radix_kir::KernelTier::Default,
                        radix_kir::Determinism::Bounded,
                    )
                    .unwrap_or_else(|error| panic!("{}: {error:?}", source.display()));
                    radix_kir::validate(&kir, &radix_kir::Target::cranelift())
                        .expect("validate lane kernel");
                    for (length, expected) in [(4, 12.0), (2, 6.0), (0, 0.0)] {
                        let mut memory = radix_kir_oracle::Memory::new()
                            .with_buffer(
                                "b0",
                                radix_kir_oracle::Buffer::from_f32(&vec![1.0; length]),
                            )
                            .with_buffer(
                                "b1",
                                radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 4),
                            )
                            .with_extent("b0", 0, length as u64)
                            .with_extent("b1", 0, 4);
                        let execution =
                            radix_kir_oracle::run(&kir, &mut memory).expect("execute lane kernel");
                        assert!(execution.fault.is_none(), "{:?}", execution.fault);
                        assert_eq!(memory.buffer("b1").unwrap().f32s()[3], expected);
                    }
                }
            },
        )
        .unwrap_or_else(|errors| panic!("{}: {errors:?}", source.display()));
    }
}
