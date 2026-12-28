#![cfg(feature = "private-tests")]
//! Whole-grid reduction lane region (gpu-reset C4-8 U1): a top-level
//! `dest ← reduce via Op from t at [i, j] thread lane const v { ... }` lowers
//! to the Lane parameter, the extents, ONE `FilumReduce` node (form `grid`),
//! and the ordinary destination store; no grid guard.

use crate::codegen::Target;
use crate::driver::{AnalyzedModule, Config, Session};
use crate::mir::{KernelLowering, MirError, MirLoweringOptions, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;
use radix_mir::MirParamMode;
use radix_mir::dump::dump_program;

fn analyze(source: &str) -> AnalyzedModule {
    analyze_prepared_program_name(
        &Session::new(Config::default().with_target(Target::HirTypeScript)),
        "grid-reduce.fab",
        &format!("+++\nlocale = \"en\"\n+++\n{source}"),
    )
    .unwrap_or_else(|errors| panic!("source must analyze: {errors:?}"))
}

fn lower(source: &str, kernel_lowering: KernelLowering) -> Result<(String, Vec<MirParamMode>), Vec<MirError>> {
    let unit = analyze(source);
    let options = MirLoweringOptions { kernel_lowering, ..Default::default() };
    lower_analyzed_unit(unit.application_view(), options).map(|lowered| {
        let program = lowered.validated.program();
        let modes = program.functions[0]
            .params
            .iter()
            .map(|param| param.mode)
            .collect();
        (dump_program(program), modes)
    })
}

/// The block lines of `f0` with the `ty#N` suffixes dropped.
fn blocks_of_f0(dump: &str) -> Vec<String> {
    let start = dump.find("function f0 ").expect("f0 in the dump");
    let function = &dump[start..];
    let function = &function[..function.find("\n}\n").map_or(function.len(), |end| end + 2)];
    let blocks = &function[function.find("  bb0:").expect("f0 has blocks")..];
    blocks
        .lines()
        .filter(|line| *line != "}")
        .map(|line| {
            let line = line.split(" -> ty#").next().unwrap_or(line);
            line.split(": ty#")
                .next()
                .unwrap_or(line)
                .trim_end()
                .to_owned()
        })
        .collect()
}

fn reduce_kernel(op: &str, element: &str) -> String {
    let coalesce = if op == "max" { " coalesce 0.0" } else { "" };
    format!(
        r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> state, mut tensor<{element}, [4]> out) → void {{
    out[0] ← reduce via {op} from state at [i, j] thread lane let s {{ return s * 2.0 }}{coalesce}
}}
main {{}}
"
    )
}

#[test]
fn max_over_rank_two_lowers_to_the_grid_node_without_a_guard() {
    let (dump, modes) = lower(&reduce_kernel("max", "f32"), KernelLowering::Device).expect("device lowering validates");
    assert_eq!(modes, [MirParamMode::Owned, MirParamMode::MutRef, MirParamMode::Lane]);
    let lines = blocks_of_f0(&dump);
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.contains("filum_reduce"))
            .count(),
        1,
        "{dump}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("filum_reduce op=max form=grid lane_width=256")),
        "{dump}"
    );
    assert!(lines.iter().any(|line| line.contains("extent _0 axis 0")), "{dump}");
    assert!(lines.iter().any(|line| line.contains("extent _0 axis 1")), "{dump}");
    assert!(!lines.iter().any(|line| line.contains("branch")), "no grid guard:\n{dump}");
    let node = lines
        .iter()
        .position(|line| line.contains("filum_reduce"))
        .unwrap();
    assert!(
        lines[node..]
            .iter()
            .any(|line| line.contains("_1[") && line.contains(" = ")),
        "the destination store follows the node as an ordinary Index store:\n{dump}"
    );
}

#[test]
fn sum_count_and_argmax_lower_to_their_ops() {
    for (op, element, needle) in [
        ("sum", "f32", "op=sum form=grid"),
        ("count", "i32", "op=count form=grid"),
        ("argmax", "i32", "op=argmax form=grid"),
    ] {
        let source = if op == "argmax" {
            format!(
                r"
@ kernel
@ public
fn k(tensor<f32, [_]> state, mut tensor<{element}, [4]> out) → void {{
    out[0] ← reduce via {op} from state at [i] thread lane let s {{ return s }} coalesce 0
}}
main {{}}
"
            )
        } else if op == "count" {
            format!(
                r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> state, mut tensor<{element}, [4]> out) → void {{
    out[0] ← reduce via {op} from state at [i, j] thread lane let s {{ return s ≻ 0.0 }}
}}
main {{}}
"
            )
        } else {
            reduce_kernel(op, element)
        };
        let (dump, _) = lower(&source, KernelLowering::Device).unwrap_or_else(|errors| panic!("{op}: {errors:?}"));
        assert!(dump.contains(needle), "{op}:\n{dump}");
    }
}

#[test]
fn host_form_keeps_the_sequential_fold() {
    let (dump, modes) = lower(&reduce_kernel("max", "f32"), KernelLowering::Host).expect("host lowering validates");
    assert_eq!(
        modes,
        [MirParamMode::Owned, MirParamMode::MutRef],
        "host form has no lane parameter"
    );
    assert!(!dump.contains("filum_reduce"), "{dump}");
}

const NESTED_LOOP_SOURCE: &str = r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> state, mut tensor<f32, [_, _]> out) → void {
    for from state at [i, j] thread lane let v {
        out[[i, j]] ← reduce via max from state at [a, b] thread lane let s { return s } coalesce 0.0
    }
}
main {}
";

#[test]
fn a_reduce_nested_in_a_lane_loop_lowers_to_nested_form() {
    let source = NESTED_LOOP_SOURCE;
    let (dump, modes) = lower(source, KernelLowering::Device)
        .unwrap_or_else(|errors| panic!("nested reduction lowers and validates: {errors:?}"));
    assert_eq!(modes, [MirParamMode::Owned, MirParamMode::MutRef, MirParamMode::Lane]);
    assert!(dump.contains("filum_reduce op=max form=nested lane_width=256"), "{dump}");
    assert!(
        !dump.contains("form=grid"),
        "the inner reduction is not another launch grid:\n{dump}"
    );

    let (host_dump, host_modes) = lower(source, KernelLowering::Host)
        .unwrap_or_else(|errors| panic!("host nested reduction remains sequential: {errors:?}"));
    assert_eq!(host_modes, [MirParamMode::Owned, MirParamMode::MutRef]);
    assert!(!host_dump.contains("filum_reduce"), "{host_dump}");
}

const SECOND_SOURCE: &str = r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> mask, tensor<f32, [_, _]> state, mut tensor<f32, [4]> out) → void {
    out[0] ← reduce via max from state at [i, j] thread lane let s { return s * 2.0 } coalesce 0.0
}
main {}
";

const LOOP_KERNEL: &str = r"
@ kernel
@ public
fn k(tensor<f32, [_, _]> src, mut tensor<f32, [_, _]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v
    }
}
main {}
";

fn device_program(source: &str) -> (radix_kir_lower::device_program::DeviceProgram, radix_mir::MirKernelSignature) {
    let unit = analyze(source);
    let lowered =
        lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default()).expect("device lowering validates");
    let (program, _semantics) = radix_kir_lower::device_program::build_device_program(
        &lowered.validated,
        &lowered.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
    )
    .expect("the lane kernel materializes");
    let signature = radix_mir::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &lowered.validated.program().functions[0],
        lowered.validated.validation(),
        &lowered.interner,
    )
    .expect("the lane kernel has an ABI signature");
    (program, signature)
}

#[test]
fn the_plan_names_the_reduced_tensor_not_the_first_read_buffer() {
    use radix_kir_lower::CollectionKernelPlan;
    let (program, _) = device_program(SECOND_SOURCE);
    assert_eq!(program.kernels.len(), 1);
    let CollectionKernelPlan::GridReduce {
        source_resource,
        rank,
        group_shape,
        workgroup,
        partials_cap,
        partial_layout,
    } = &program.kernels[0].plan
    else {
        panic!("expected GridReduce, got {:?}", program.kernels[0].plan);
    };
    assert_eq!((*source_resource, *rank, *workgroup, *partials_cap), (1, 2, 256, 1024));
    assert_eq!(*group_shape, None, "an ungrouped reduce keeps the scalar layout");
    assert_eq!(partial_layout.element_bytes(), 8, "f32 value plus the seen flag");
}

#[test]
fn a_loop_kernel_still_plans_a_lane_grid() {
    use radix_kir_lower::CollectionKernelPlan;
    let (program, _) = device_program(LOOP_KERNEL);
    assert_eq!(
        program.kernels[0].plan,
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank: 2,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        }
    );
}

#[test]
fn a_nested_reduce_plans_one_cooperative_workgroup_per_outer_coordinate() {
    use radix_kir_lower::CollectionKernelPlan;
    let (program, _) = device_program(NESTED_LOOP_SOURCE);
    assert_eq!(program.kernels.len(), 1);
    // The outer loop keeps the lane domain (the loop's own tensor), and the
    // nested node's lane width becomes the cooperative workgroup: one
    // workgroup per outer coordinate instead of one thread per element.
    assert_eq!(
        program.kernels[0].plan,
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank: 2,
            nested_workgroup: Some(radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP),
            group_outer_axes: None,
            head_axes: vec![],
        }
    );
    let launch = &program.kernels[0].launch;
    assert_eq!(launch.workgroup.x, 256);
    assert_eq!(launch.workgroup_count.x, launch.dispatch_size.x);
}

#[test]
fn the_abi_carries_the_partials_scratch_between_the_bindings_and_the_extents() {
    use radix_mir::MirKernelResourceKind as Kind;
    let (_, signature) = device_program(SECOND_SOURCE);
    let kinds: Vec<(u32, Kind)> = signature
        .resources_by_binding()
        .map(|resource| (resource.binding, resource.kind))
        .collect();
    assert_eq!(
        kinds,
        [
            (0, Kind::StorageBuffer),
            (1, Kind::StorageBuffer),
            (2, Kind::StorageBuffer),
            (3, Kind::PartialsScratch { cap: 1024, element_bytes: 8 }),
            (4, Kind::TensorAxisExtent { tensor_binding: 1, axis: 0 }),
            (5, Kind::TensorAxisExtent { tensor_binding: 1, axis: 1 }),
        ],
        "declared bindings, then the partials scratch, then the extents"
    );
}

const HELPER_TERM_SOURCE: &str = r"
@ kernel
fn clampabs(f32 v) → f32 {
    if v ≺ 0.0 then return 0.0 - v
    return v
}

@ kernel
@ public
fn k(f32 bias, tensor<f32, [_, _]> state, mut tensor<f32, [4]> out) → void {
    out[0] ← reduce via max from state at [i, j] thread lane let s { return clampabs(s - bias) } coalesce 0.0
}
main {}
";

/// The lines of the dump's function `name` (`function f1 ...` up to the next
/// function).
fn function_lines(dump: &str, name: &str) -> Vec<String> {
    let start = dump
        .find(&format!("function {name} "))
        .unwrap_or_else(|| panic!("{name} in the dump:\n{dump}"));
    let body = &dump[start..];
    let end = body[1..]
        .find("\nfunction ")
        .map_or(body.len(), |at| at + 1);
    body[..end].lines().map(str::to_owned).collect()
}

#[test]
fn a_term_with_a_helper_call_and_a_branch_lowers_to_its_own_function() {
    let unit = analyze(HELPER_TERM_SOURCE);
    let options = MirLoweringOptions { kernel_lowering: KernelLowering::Device, ..Default::default() };
    let lowered = lower_analyzed_unit(unit.application_view(), options).expect("device lowering validates");
    let program = lowered.validated.program();
    let dump = dump_program(program);
    // f0 `clampabs` was inlined into the term and pruned; f1 is the kernel,
    // f2 the term function.
    let kernel = function_lines(&dump, "f1");
    let node = kernel
        .iter()
        .find(|line| line.contains("filum_reduce"))
        .unwrap_or_else(|| panic!("node in f1:\n{dump}"));
    // The node names the term function (its last operand) and one capture
    // (`bias`) before it; the kernel carries no flat term body.
    assert!(
        node.contains("form=grid") && node.contains("term_fn_captures=1"),
        "{node}\n{dump}"
    );
    assert!(node.contains("_0, const function f2)"), "capture, then the function:\n{node}");
    assert!(!kernel.iter().any(|line| line.contains("branch")), "{dump}");
    // The term function: `bias`, two coordinates, and the element are its
    // parameters; composition inlined `clampabs` into it, so it holds the
    // branch and the early-return join itself, and returns the term value.
    let term = function_lines(&dump, "f2");
    let f2 = program
        .functions
        .iter()
        .find(|function| function.id == radix_mir::MirFunctionId(2))
        .expect("f2 in program");
    assert_eq!(
        unit.types.get(f2.return_ty.semantic_id()),
        &crate::semantic::Type::SizedNumeric(crate::semantic::Primitive::Float, crate::semantic::NumericWidth::F32),
        "{}",
        term[0]
    );
    assert!(
        term[0].starts_with(&format!("function f2 -> ty#{} {{", f2.return_ty.semantic_id().0)),
        "{}",
        term[0]
    );
    assert!(
        term.iter().any(|line| line.contains("branch")),
        "the helper's branch is in the term:\n{dump}"
    );
    assert!(
        !term.iter().any(|line| line.contains("call")),
        "the helper call was inlined:\n{dump}"
    );
    assert!(
        term.iter()
            .any(|line| line.trim_start().starts_with("return %")),
        "{dump}"
    );
}

#[test]
fn a_returned_reduction_with_an_explicit_annotation_lowers_to_the_grid_node() {
    let source = r"
@ kernel
@ public
fn k(tensor<f32, [_]> state) → i32 {
    return (reduce via argmax from state at [i] thread lane let s { return s } coalesce (-1)) ↦ i32
}
main {}
";
    let (dump, modes) = lower(source, KernelLowering::Device)
        .unwrap_or_else(|errors| panic!("annotated returned reduction lowers: {errors:?}"));
    assert_eq!(modes, [MirParamMode::Owned, MirParamMode::Lane]);
    assert!(dump.contains("filum_reduce op=argmax form=grid"), "{dump}");
    assert!(
        dump.contains("const signed -1"),
        "the negated coalesce identity is one constant:\n{dump}"
    );
    assert!(!dump.contains("form=nested"), "{dump}");
}

#[test]
fn module_abi_orders_class_uniform_before_partials_scratch() {
    use radix_mir::MirKernelResourceKind as Kind;
    let source = r"
class Params {
    let f32 scale
}
@ kernel
@ public
fn k(tensor<f32, [_, _]> mask, tensor<f32, [_, _]> state, mut tensor<f32, [4]> out, Params p) → void {
    out[0] ← reduce via max from state at [i, j] thread lane let s { return s * p.scale } coalesce 0.0
}
main {}
";
    for (source, class) in [(SECOND_SOURCE, false), (source, true)] {
        let (_, signature) = device_program(source);
        let resources: Vec<_> = signature.resources_by_binding().collect();
        let kinds: Vec<_> = resources.iter().map(|resource| resource.kind).collect();
        assert!(matches!(
            kinds[0..3],
            [Kind::StorageBuffer, Kind::StorageBuffer, Kind::StorageBuffer]
        ));
        assert_eq!(
            resources[..3]
                .iter()
                .map(|r| r.source_name.as_deref())
                .collect::<Vec<_>>(),
            [Some("mask"), Some("state"), Some("out")]
        );
        let scratch = if class { 4 } else { 3 };
        if class {
            assert!(matches!(kinds[3], Kind::StructParam { size_bytes: 4 }));
            assert_eq!(resources[3].source_name.as_deref(), Some("p"));
            assert_eq!(resources[3].uniform_fields().expect("class uniform").len(), 1);
        }
        assert_eq!(
            &kinds[scratch..],
            &[
                Kind::PartialsScratch { cap: 1024, element_bytes: 8 },
                Kind::TensorAxisExtent { tensor_binding: 1, axis: 0 },
                Kind::TensorAxisExtent { tensor_binding: 1, axis: 1 },
            ]
        );
        assert_eq!(
            resources.iter().map(|r| r.binding).collect::<Vec<_>>(),
            (0..resources.len() as u32).collect::<Vec<_>>()
        );
    }
}

#[cfg(feature = "kir")]
#[test]
fn a2_wave_speed_source_fuses_with_a_local_caller() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/a2-grid-reduce/src/kernels.fab");
    let source = std::fs::read_to_string(&path).expect("read A2 kernels");
    // Keep the package kernel bodies unchanged; a host caller instantiates the
    // exported size-generic entry, as the package consumer does.
    let source = format!(
        "{source}\nfn a2_probe(params.Params p, tensor<vector<f32, size 4>, [5, 5]> state, mut tensor<f32, [24]> clock) → void {{ wave_speed(p, state, mut clock) }}\n"
    );
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let prepared = crate::program::prepare_program_module(&path, &source, &session).expect("A2 imports");
    use crate::semantic::passes::visibility_annotation::VisibilityTier;
    let exports = [
        "init_state",
        "wave_speed",
        "potential",
        "stage1",
        "stage2",
        "depth_plane",
    ]
    .into_iter()
    .map(|name| (name.to_owned(), VisibilityTier::Public))
    .collect();
    let admissions = crate::driver::PackageKernelTemplateAdmissions::from_export_surface(&exports);
    let unit = crate::driver::analyze_source_with_kernel_template_admissions(
        &prepared.session,
        &path.display().to_string(),
        &source,
        crate::driver::AnalyzeRequest { cli_program: None, contract: prepared.contract },
        &admissions,
    )
    .unwrap_or_else(|errors| panic!("A2 analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("A2 lowering: {errors:?}"));
    let dump = dump_program(lowered.validated.program());
    assert!(dump.contains("filum_reduce op=max form=grid"), "{dump}");
    let (program, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &Default::default(),
        None,
    )
    .expect("A2 device plan");
    let index = program
        .kernels
        .iter()
        .position(|kernel| matches!(kernel.plan, radix_kir_lower::CollectionKernelPlan::GridReduce { .. }))
        .expect("wave_speed grid plan");
    let name = emissions[index]
        .function
        .name
        .map(|name| lowered.interner.resolve(name));
    assert!(name.is_some_and(|name| name.contains("wave_speed")), "{name:?}");
    let context = lowered.validated.validation();
    let operands = radix_kir_lower::grid_recipe::grid_operands(
        &emissions[index],
        &program.kernels[index].plan,
        &lowered.validated.program().functions,
        context,
    )
    .expect("wave_speed operands");
    let term = &operands.term.as_ref().expect("computed speed term").stage;
    assert!(
        term.captures
            .iter()
            .any(|capture| matches!(capture, radix_kir_lower::grid_reduce::TermCapture::Record { .. }))
    );
    use radix_kir::{Determinism, KernelTier, ScalarType, Target as KirTarget};
    use radix_kir_lower::grid_reduce::{GridCombine, build};
    let target = KirTarget::metal();
    let elems = [(operands.source, ScalarType::F32), (operands.output, ScalarType::F32)]
        .into_iter()
        .collect();
    let mut spec =
        radix_kir_lower::grid_recipe::grid_spec("wave_speed", &operands, &elems, Determinism::Bounded, &target)
            .expect("wave_speed spec");
    for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
        spec.combine = combine;
        let kir = build(&spec, &target, KernelTier::Relaxed).expect("wave_speed KIR");
        assert!(
            kir.stages
                .iter()
                .all(|stage| !stage.name().ends_with(".terms")),
            "{combine:?}: {:?}",
            kir.stages
                .iter()
                .map(|stage| stage.name())
                .collect::<Vec<_>>()
        );
    }
    let cpu = KirTarget::cranelift();
    spec.combine = GridCombine::TwoStage;
    let kir = build(&spec, &cpu, KernelTier::Relaxed).expect("wave_speed CPU KIR");
    assert!(
        kir.stages
            .iter()
            .any(|stage| stage.name().ends_with(".terms")),
        "CPU must retain a separate terms stage"
    );
}

#[cfg(feature = "kir")]
#[test]
fn a2_consumer_lowers_wave_speed_and_neighbor_calls_as_package_imports() {
    use radix_mir::{MirIntrinsic, MirStatementKind};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/a2-grid-reduce/src/main.fab");
    let source = std::fs::read_to_string(&path).expect("read A2 main");
    let session = Session::new(Config::default().with_target(Target::HirTypeScript));
    let unit = crate::program::analyze_prepared_program_path(&session, &path, &source)
        .unwrap_or_else(|errors| panic!("A2 consumer analysis: {errors:?}"));
    let provider = unit
        .provider_units
        .get("./kernels")
        .expect("kernels import");
    let provider = provider.lock_unit().expect("kernels provider analyzed");
    for name in ["wave_speed", "init_state"] {
        assert!(
            provider.hir.items.iter().any(|item| matches!(
                &item.kind, radix_hir::HirItemKind::Function(function)
                    if provider.interner.resolve(function.name) == name && function.body.is_some()
            )),
            "missing provider body for {name}"
        );
    }
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("A2 consumer lowering: {errors:?}"));
    let mut calls = Vec::new();
    for function in &lowered.validated.program().functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind {
                    if let MirIntrinsic::Provider(provider) = &call.intrinsic {
                        if provider
                            .module
                            .iter()
                            .any(|symbol| lowered.interner.resolve(*symbol) == "kernels")
                        {
                            calls.push(lowered.interner.resolve(provider.name));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(calls.iter().filter(|name| **name == "wave_speed").count(), 2, "{calls:?}");
    assert_eq!(calls.iter().filter(|name| **name == "init_state").count(), 2, "{calls:?}");
}
