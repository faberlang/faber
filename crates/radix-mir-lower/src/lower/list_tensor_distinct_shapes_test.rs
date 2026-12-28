#![cfg(feature = "private-tests")]
//! A program whose flat list literals feed three distinct tensor shapes, and whose
//! public kernel reduces all three, lowers every conversion through its own
//! `TensorFromFlat` shape on the clif path. The analysis adoption row for untyped
//! flat literals (`flat_literal_adopts_tensor_element`) and this lowering share the
//! verdict, so this pins the three-sums corpus case at the MIR boundary.

use super::*;
use radix_hir::LibraryRegistry;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn corpus_body(case: &str) -> &str {
    let (_, rest) = case
        .split_once("+++ faber\n")
        .expect("behavior case has a Faber source section");
    let end = rest.find("\n+++ ").unwrap_or(rest.len());
    &rest[..end]
}

fn lower_case(case: &str) -> (MirProgram, radix_types::TypeTable) {
    let (program, types, _, _) = lower_device_case(case);
    (program, types)
}

pub(super) fn lower_device_case(
    case: &str,
) -> (
    MirProgram,
    radix_types::TypeTable,
    radix_lexer::Interner,
    radix_mir::device::MirDeviceFunctionMetadataMap,
) {
    let (program, types, interner, metadata, _) = lower_device_case_with_templates(case);
    (program, types, interner, metadata)
}

pub(super) fn lower_device_case_with_templates(
    case: &str,
) -> (
    MirProgram,
    radix_types::TypeTable,
    radix_lexer::Interner,
    radix_mir::device::MirDeviceFunctionMetadataMap,
    Vec<MirFunction>,
) {
    let source = corpus_body(case);
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("load English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "source parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed source");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("analyzed HIR");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default())
        .unwrap_or_else(|errors| panic!("three-sums case failed to lower: {errors:?}"));
    (
        lowered.validated.program().clone(),
        lowered.validated.validation().types.as_table().clone(),
        lowered.interner.clone(),
        lowered.device_function_metadata.clone(),
        lowered.generic_templates.clone(),
    )
}

/// The ordered integer fields of the `Array` construction that defines `temp`,
/// which is how a literal flat tensor shape is materialized.
fn constructed_extents(function: &MirFunction, temp: MirTempId) -> Option<Vec<i64>> {
    function.blocks.iter().find_map(|block| {
        block.statements.iter().find_map(|statement| {
            let MirStatementKind::Construct { destination, aggregate } = &statement.kind else {
                return None;
            };
            if destination.base != MirPlaceBase::Temp(temp) || aggregate.kind != MirAggregateKind::Array {
                return None;
            }
            let MirAggregateFields::Ordered(fields) = &aggregate.fields else {
                return None;
            };
            fields
                .iter()
                .map(|field| match field {
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(value))) => Some(*value),
                    MirAggregateItem::Operand(_) | MirAggregateItem::Spread(_) => None,
                })
                .collect()
        })
    })
}

fn intrinsic_count(function: &MirFunction, intrinsic: MirIntrinsic) -> usize {
    function
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .filter(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. } if call.intrinsic == intrinsic
            )
        })
        .count()
}

#[test]
fn three_flat_literals_with_distinct_shapes_lower_through_tensor_from_flat() {
    let (program, _) = lower_case(include_str!(
        "../../../../corpus/behavior/kernel-launch/three-sums-distinct-shapes/main.fab"
    ));
    let mut converted_extents: Vec<Vec<i64>> = Vec::new();
    for function in &program.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat) {
                    continue;
                }
                let MirOperand::Temp(shape_temp) = call
                    .args
                    .get(2)
                    .expect("TensorFromFlat carries a shape operand")
                else {
                    panic!("flat literal shape must be a constructed literal array");
                };
                converted_extents.push(
                    constructed_extents(function, *shape_temp)
                        .unwrap_or_else(|| panic!("missing shape construction for {shape_temp:?}")),
                );
            }
        }
    }
    converted_extents.sort();
    assert_eq!(
        converted_extents,
        vec![vec![2, 3], vec![4, 2], vec![5, 3]],
        "each distinct-shaped flat literal must lower through its own TensorFromFlat shape"
    );
    let kernel = program
        .functions
        .iter()
        .find(|function| function.shader_stage.is_some())
        .expect("lowered kernel function");
    assert_eq!(
        intrinsic_count(kernel, MirIntrinsic::Collection(MirCollectionOp::Sum)),
        3,
        "the public kernel must keep all three whole-tensor reductions"
    );
}

#[test]
fn caller_witness_call_cases_lower() {
    for case in [
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-callable.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-generic.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-direct.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-direct-trap.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-generic-trap.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-caller-type-shadow.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-call-shadow.fab"),
        include_str!("../../../../corpus/reference/operator-group/range/ranged-witness-call-shadow-trap.fab"),
    ] {
        lower_case(case);
    }
}

#[test]
fn optional_tensor_conversion_returns_and_local_validate() {
    let (program, _) = lower_case(include_str!(
        "../../../../corpus/behavior/optional/composite-tensor-present-absent-fallback/main.fab"
    ));
    let count: usize = program
        .functions
        .iter()
        .map(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)))
        .sum();
    assert!(count >= 3, "all tensor literals must lower through TensorFromFlat: {count}");
    let (neighbor, _) = lower_case(include_str!(
        "../../../../corpus/behavior/optional/tensor-conversion-local/main.fab"
    ));
    assert!(
        neighbor
            .functions
            .iter()
            .any(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)) > 0)
    );
}

#[test]
fn real_lowered_static_views_require_formata_provenance() {
    let (program, types) = lower_case(
        r#"+++ faber
@ kernel
@ public
fn static_view(tf32[4] x) → tf32[2, 2] {
    let tf32[2, 2] y ← x.view<tf32[2, 2]>()
    return -y
}

@ kernel
@ public
fn inferred_view(tf32[4] x) → tf32[2, 2] {
    let tf32[2, 2] y ← x.view<_>()
    return -y
}

@ public
fn runtime_shape(tf32[4] x) → tf32[2, 2] {
    let tf32[2, 2] y ← x.reshape([2, 2])
    return -y
}

@ public
fn runtime_shape_repeated(tf32[4] x) → tf32[2, 2] {
    let tf32[2, 2] y ← x.reshape([2, 2])
    return y + y
}
"#,
    );
    let validation = radix_mir::MirValidationContext::new(&types);
    let counts: Vec<_> = program
        .functions
        .iter()
        .map(|function| radix_mir::resident_view::static_resident_views(function, &validation).len())
        .collect();
    assert_eq!(
        counts,
        [1, 1, 0, 0],
        "the formata spellings are static views; a literal runtime reshape stays refused"
    );
}

#[test]
fn real_lowered_static_view_device_program() {
    let (program, types, interner, metadata) = lower_device_case(include_str!(
        "../../../../corpus/behavior/tensor/static-resident-views/main.fab"
    ));
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types))
        .expect("lowered corpus validates");
    let (program, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("both views must construct device kernels");
    assert_eq!(program.kernels.len(), 4);
    assert_eq!(program.launches.len(), 4);
    let source_output = &emissions[0].signature.output;
    let output = program.kernels[0]
        .resources
        .iter()
        .find(|resource| {
            resource.binding.group == source_output.group && resource.binding.binding == source_output.binding
        })
        .expect("producer output");
    for (index, (kernel, emission)) in program
        .kernels
        .iter()
        .zip(emissions.iter())
        .enumerate()
        .skip(1)
    {
        let input = &emission.signature.input;
        let resource = kernel
            .resources
            .iter()
            .find(|resource| resource.binding.group == input.group && resource.binding.binding == input.binding)
            .expect("source binding");
        assert_eq!(resource.version.shape, Some(vec![4]));
        assert_eq!(resource.buffer.id, output.buffer.id, "views must read the producer buffer");
        assert_eq!(kernel.resources.len(), if index == 3 { 3 } else { 2 });
        let context = radix_mir::MirValidationContext::new(&types);
        let lane = radix_kir_lower::lane::LaneKernel {
            name: "static_view",
            function: &emission.function,
            signature: &emission.signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        radix_kir_lower::lane::lower_tensor_kernel(
            &lane,
            &kernel.plan,
            &radix_kir::Target::cranelift(),
            radix_mir::device::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("the planned view must lower to a real tensor kernel");
    }
}

#[test]
fn runtime_extent_flat_call_conversion_lowers() {
    let case = include_str!("../../../../corpus/behavior/size-witness/runtime-flat-call-conversion/main.fab");
    let (program, _) = lower_case(case);
    let (function, shape) = program
        .functions
        .iter()
        .find_map(|function| {
            function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| {
                    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                        return None;
                    };
                    (call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat))
                        .then(|| (function, &call.args[2]))
                })
        })
        .expect("expected flat-list conversion with a shape operand");
    let MirOperand::Temp(shape) = shape else {
        panic!("expected a constructed shape, got {shape:?}");
    };
    let fields = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { destination, aggregate }
                if destination.base == MirPlaceBase::Temp(*shape) =>
            {
                Some(&aggregate.fields)
            }
            _ => None,
        });
    assert!(
        matches!(fields, Some(MirAggregateFields::Ordered(fields)) if matches!(
            fields.as_slice(),
            [MirAggregateItem::Operand(MirOperand::Place(_)), MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(6)))]
        )),
        "expected runtime size and literal 6, got {fields:?}"
    );
}

#[path = "list_tensor_distinct_shapes_msl_test.rs"]
mod list_tensor_distinct_shapes_msl_test;

#[test]
fn real_lowered_repeated_static_view_reads_reuse_producer() {
    let (program, types, interner, metadata) = lower_device_case(include_str!(
        "../../../../corpus/behavior/tensor/static-resident-multiple-reads/main.fab"
    ));
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types))
        .expect("lowered corpus validates");
    let (program, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("repeated view reads must build");
    assert_eq!(program.kernels.len(), 4);
    assert_eq!(program.launches.len(), 4);
    let mut launched: Vec<_> = program
        .launches
        .iter()
        .map(|launch| launch.kernel_index)
        .collect();
    launched.sort_unstable();
    assert_eq!(launched, [0, 1, 2, 3]);
    assert_eq!(program.kernels[1].resources.len(), program.kernels[3].resources.len());
    assert_eq!(program.kernels[2].resources.len(), program.kernels[3].resources.len());
    let output = &emissions[0].signature.output;
    let produced = program.kernels[0]
        .resources
        .iter()
        .find(|r| r.binding.group == output.group && r.binding.binding == output.binding)
        .unwrap();
    let input = &emissions[1].signature.input;
    let consumed = program.kernels[1]
        .resources
        .iter()
        .find(|r| r.binding.group == input.group && r.binding.binding == input.binding)
        .unwrap();
    assert_eq!(consumed.buffer.id, produced.buffer.id);
    assert_eq!(consumed.version.shape, Some(vec![4]));
    let inferred_input = &emissions[2].signature.input;
    let inferred = program.kernels[2]
        .resources
        .iter()
        .find(|r| r.binding.group == inferred_input.group && r.binding.binding == inferred_input.binding)
        .unwrap();
    assert_eq!(inferred.buffer.id, produced.buffer.id);
    assert_eq!(inferred.version.shape, Some(vec![4]));
    let context = radix_mir::MirValidationContext::new(&types);
    for index in [1, 2] {
        let lane = radix_kir_lower::lane::LaneKernel {
            name: "repeated_static_view",
            function: &emissions[index].function,
            signature: &emissions[index].signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        radix_kir_lower::lane::lower_tensor_kernel(
            &lane,
            &program.kernels[index].plan,
            &radix_kir::Target::cranelift(),
            radix_mir::device::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("repeated view reads must lower");
    }
}

#[test]
fn scalar_entry_return_keeps_independent_output_kernels() {
    let (program, types, interner, metadata) = lower_device_case(include_str!(
        "../../../../corpus/behavior/kernel-launch/scalar-entry-return-with-independent-outputs/main.fab"
    ));
    let validated = radix_mir::ValidatedMir::new(program, radix_mir::MirValidationContext::new(&types)).unwrap();
    let (device, _, emissions) = radix_kir_lower::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        radix_kir_lower::device_program::DeviceProgramLifetime::SingleRun,
        &metadata,
        &radix_kir_lower::device_program::DeviceProgramBuildOptions {
            shared_input_gemv: true,
            split_recipes: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    use radix_kir_lower::CollectionKernelPlan;
    assert_eq!(device.kernels.len(), 3);
    let source = validated
        .program()
        .functions
        .iter()
        .find(|function| function.id == device.kernels[0].function)
        .unwrap();
    for (index, name) in ["m", "v"].into_iter().enumerate() {
        let unit = &device.kernels[index];
        assert!(matches!(unit.plan, CollectionKernelPlan::Elementwise));
        assert_eq!(
            emissions[index].signature.output.source_local,
            Some(source.params[index + 1].local)
        );
        assert!(
            unit.resources
                .iter()
                .any(|resource| resource.buffer.name == name
                    && resource.access == radix_mir::abi::MirKernelResourceAccess::Write)
        );
    }
    assert!(matches!(device.kernels[2].plan, CollectionKernelPlan::TreeReduction(_)));
    let target = radix_kir::Target::cranelift();
    for (unit, emission) in device.kernels.iter().zip(emissions) {
        let lane = radix_kir_lower::lane::LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context: validated.validation(),
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let kernel = radix_kir_lower::lane::lower_tensor_kernel(
            &lane,
            &unit.plan,
            &target,
            radix_mir::device::KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{} lowers to CPU KIR: {error}", unit.entry));
        radix_kir::validate(&kernel, &target).expect("valid CPU KIR");
    }
}

#[test]
fn real_lowered_permute_transpose_axes_and_concat_emit_ruled_intrinsics() {
    let (program, _types) = lower_case(
        r#"+++ faber
import from "norma:tensor" let tensor

fn permuted(tf32[2, 3, 4] x) → tf32[4, 2, 3] {
    return x.permute<tf32[4, 2, 3]>().materialize()
}

fn swapped(tf32[2, 3, 4] x) → tf32[4, 3, 2] {
    return x.transpose(axis 0, axis 2).materialize()
}

fn plain_transpose(tf32[2, 3] x) → tf32[3, 2] {
    return x.transpose().materialize()
}

fn joined(tf32[2, 3] a, tf32[4, 3] b) → tf32[6, 3] {
    return tensor.concat(axis 0, [a, b])
}

main {}
"#,
    );
    let has = |intrinsic: MirIntrinsic| {
        program
            .functions
            .iter()
            .any(|function| intrinsic_count(function, intrinsic.clone()) > 0)
    };
    assert!(
        has(MirIntrinsic::TensorPermute(
            radix_mir::MirTensorPermute::from_usizes(&[2, 0, 1]).unwrap()
        )),
        "permuta emits TensorPermute with the resolved map"
    );
    assert!(
        has(MirIntrinsic::Collection(MirCollectionOp::TensorConcat)),
        "tensor.concat emits the allocating concat"
    );
    assert!(
        has(MirIntrinsic::Collection(MirCollectionOp::TensorTranspose)),
        "zero-argument transpose keeps the transpose recipe"
    );
}

#[test]
fn renamed_tensor_namespace_concat_lowers_to_intrinsic() {
    let (program, _) = lower_case(
        r#"+++ faber
import from "norma:tensor" let tensors

fn joined(tf32[2, 3] a, tf32[4, 3] b) → tf32[6, 3] {
    return tensors.concat(axis 0, [a, b])
}
main {}
"#,
    );
    assert!(
        program
            .functions
            .iter()
            .any(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorConcat)) > 0)
    );
}

#[test]
fn unrelated_provider_named_tensor_lowers_concat_without_intrinsic() {
    let (program, _) = lower_case(
        r#"+++ faber
import from "norma:json" let tensor

fn joined() {
    tensor.concat(0, [1, 2])
}
main {}
"#,
    );
    assert!(
        !program
            .functions
            .iter()
            .any(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorConcat)) > 0)
    );
}

#[test]
fn selected_tensor_export_is_not_a_namespace_receiver() {
    let (program, _) = lower_case(
        r#"+++ faber
import from "norma:tensor" let { flatten as selected }
fn user() {
    selected.concat(0, [1, 2])
}
main {}
"#,
    );
    assert!(
        !program
            .functions
            .iter()
            .any(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorConcat)) > 0)
    );
}

#[test]
fn user_concat_on_value_named_tensor_remains_a_method_call() {
    let (program, _) = lower_case(
        r#"+++ faber
class Joiner {
    fn concat(signed axis, list<signed> peers) → signed {
        return axis + peers.length()
    }
}
fn user(Joiner tensor) → signed {
    return tensor.concat(0, [1, 2])
}
main {}
"#,
    );
    assert!(
        !program
            .functions
            .iter()
            .any(|function| intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorConcat)) > 0)
    );
    assert!(
        program
            .functions
            .iter()
            .flat_map(|function| &function.blocks)
            .flat_map(|block| &block.statements)
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Call { callee: MirCallee::Definition { .. } | MirCallee::Function(_), .. }
            ))
    );
}

#[test]
fn user_defined_concat_method_is_not_hijacked_as_tensor_join() {
    let (program, _, interner, _) = lower_device_case(
        r#"+++ faber
class Joiner {
    fn concat(signed axis, list<signed> peers) → signed {
        return axis + peers.length()
    }
}

fn user(Joiner j) → signed {
    return j.concat(0, [1, 2])
}

main {}
"#,
    );
    assert!(
        !program
            .functions
            .iter()
            .any(|function| { intrinsic_count(function, MirIntrinsic::Collection(MirCollectionOp::TensorConcat)) > 0 }),
        "a user concat method must not lower through TensorConcat"
    );
    let user = program
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|name| interner.resolve(name) == "user")
        })
        .expect("user function lowers");
    assert!(
        user.blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Call { callee: MirCallee::Definition { .. } | MirCallee::Function(_), .. }
                )
            }),
        "user concat must lower as an ordinary method call"
    );
}

#[test]
fn tensor_concat_constant_axis_clif_corpus_lowers_with_resolved_axes() {
    let (program, _types) = lower_case(
        r#"+++ faber
import from "norma:tensor" let tensor

const signed AXIS_ZERO = 0
const signed AXIS_ONE = 1

fn joined(tf32[2] a, tf32[2] b, tf32[2, 2] x, tf32[2, 2] y) → signed {
    let signed local_one ← 1
    let tf32[4] lit0 ← tensor.concat(axis 0, [a, b])
    let tf32[4] named0 ← tensor.concat(axis AXIS_ZERO, [a, b])
    let tf32[4] arith0 ← tensor.concat(axis 1 - 1, [a, b])
    let tf32[2, 4] lit1 ← tensor.concat(axis 1, [x, y])
    let tf32[2, 4] named1 ← tensor.concat(axis AXIS_ONE, [x, y])
    let tf32[2, 4] local1 ← tensor.concat(axis local_one, [x, y])
    let tf32[2, 4] arith1 ← tensor.concat(axis 2 - 1, [x, y])
    return local_one + lit0.length() + named0.length() + arith0.length() + lit1.length() + named1.length() + local1.length() + arith1.length()
}

main {}
"#,
    );
    let axes: Vec<i64> = program
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorConcat) =>
            {
                match call.args.first() {
                    Some(MirOperand::Constant(MirConstant::Int(axis))) => Some(*axis),
                    other => panic!("expected constant signed axis for TensorConcat, got {other:?}"),
                }
            }
            _ => None,
        })
        .collect();
    assert_eq!(axes, vec![0, 0, 0, 1, 1, 1, 1]);
}

#[path = "serial_shift_clif_test.rs"]
mod serial_shift_clif_test;

#[test]
fn multiple_intersection_witness_lowers() {
    let (program, _, interner, _) = lower_device_case(include_str!(
        "../../../../corpus/behavior/generic-call/inferred-multiple-intersection-witness/main.fab"
    ));
    // A successful check alone would also pass if a symbolic call escaped specialization.
    for (caller, target) in [
        ("caller", "peek"),
        ("caller_fixed", "peek_fixed"),
        ("caller_class", "peek"),
        ("caller_record", "record_value"),
        ("caller_nested", "peek_nested"),
        ("caller_seeded", "seeded"),
        ("caller_fields", "inspect_fields"),
    ] {
        let caller_name = interner.lookup(caller).unwrap();
        let target_name = interner.lookup(target).unwrap();
        let body = program
            .functions
            .iter()
            .find(|f| f.name == Some(caller_name))
            .unwrap();
        assert!(
            body.blocks
                .iter()
                .flat_map(|block| &block.statements)
                .any(|statement| {
                    let MirStatementKind::Call { callee: MirCallee::Function(id), .. } = &statement.kind else {
                        return false;
                    };
                    program
                        .functions
                        .iter()
                        .any(|f| f.id == *id && f.name == Some(target_name))
                }),
            "{caller} must call a concrete {target} instance"
        );
    }
}

#[path = "space_lane_test.rs"]
mod space_lane_test;
