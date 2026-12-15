//! Flattened record sources and mutable resident fields through the real lowering pipeline.

use radix_hir::LibraryRegistry;
use radix_kir_lower::device_program::training_facts::training_lifetime;
use radix_kir_lower::device_program::with_resident_carried_facts;
use radix_kir_lower::device_program::{
    BufferLifetime, BufferRole, DeviceProgramBuildError, DeviceProgramBuildOptions,
    DeviceProgramLifetime, DeviceStepSource, DeviceTrainingFacts, ObservationCadence,
    TrainingLeafPath, build_device_program_with_emissions,
};
use radix_kir_lower::device_semantics::InitializationPolicy;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir_lower::lower::{LoweredMirUnit, MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex};
use radix_target::Target;

fn analyze_fixture(text: &str) -> (radix_parser::ParseResult, radix_semantic::SemanticResult) {
    let body = text.split_once("+++ faber\n").expect("faber section").1;
    let source = body.split("\n+++ ").next().unwrap();
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    (parsed, analysis)
}

fn with_source(text: &str, test: impl FnOnce(&LoweredMirUnit<'_>)) {
    let (parsed, analysis) = analyze_fixture(text);
    assert!(analysis.success(), "semantic: {:?}", analysis.diagnostics);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().unwrap(),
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
    let lowered = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowering");
    test(&lowered);
}

#[test]
fn carried_record_fields_have_source_and_resident_lifetimes() {
    with_source(
        include_str!("../../../corpus/device/carried-record-source/src/main.fab"),
        check_ordinary_fields,
    );
}

fn check_ordinary_fields(lowered: &LoweredMirUnit<'_>) {
    let function = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|name| lowered.interner.resolve(name) == "sample")
        })
        .expect("sample kernel");
    let facts = DeviceTrainingFacts {
        sources: vec![DeviceStepSource {
            step_function: function.id,
            source_position: 0,
            source_local: function.params[0].local,
        }],
        ..Default::default()
    };
    let (program, source_semantics, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        Some(&facts),
        DeviceProgramLifetime::RepeatingStep,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    let index = program
        .kernels
        .iter()
        .position(|kernel| kernel.function == function.id)
        .expect("kernel");
    let kernel = &program.kernels[index];
    assert_eq!(
        kernel.resources.len(),
        4,
        "two fields, domain, and output only"
    );
    let signature = &emissions[index].signature;
    let fields: Vec<_> = signature
        .resources()
        .filter(|resource| {
            resource.source_local == Some(function.params[0].local)
                && resource.source_field().is_some()
        })
        .collect();
    assert_eq!(fields.len(), 2);
    let buffers: Vec<_> = fields
        .iter()
        .map(|field| {
            kernel
                .resources
                .iter()
                .find(|slot| {
                    slot.binding.binding == field.binding && slot.binding.group == field.group
                })
                .unwrap()
        })
        .collect();
    assert_ne!(buffers[0].buffer.id, buffers[1].buffer.id);
    assert_eq!(
        buffers
            .iter()
            .map(|slot| slot.version.element_count)
            .collect::<Vec<_>>(),
        vec![4, 8]
    );
    assert_eq!(
        buffers
            .iter()
            .map(|slot| slot.version.shape.clone())
            .collect::<Vec<_>>(),
        vec![Some(vec![4]), Some(vec![8])]
    );
    assert!(
        buffers
            .iter()
            .all(|slot| slot.buffer.lifetime == BufferLifetime::PerStep)
    );
    assert!(buffers.iter().all(|slot| {
        source_semantics.initializations.iter().any(|fact| {
            fact.buffer == slot.buffer.id && fact.policy == InitializationPolicy::HostProvided
        })
    }));
    assert!(buffers.iter().all(|slot| {
        program
            .results
            .iter()
            .all(|result| result.buffer.id != slot.buffer.id)
    }));
    let domain = signature
        .resources()
        .find(|resource| resource.source_local == Some(function.params[1].local))
        .expect("domain resource");
    let domain_buffer = kernel
        .resources
        .iter()
        .find(|slot| slot.binding.binding == domain.binding && slot.binding.group == domain.group)
        .expect("domain buffer");
    assert_eq!(
        domain_buffer.buffer.lifetime,
        BufferLifetime::PerProgram,
        "an unrelated input is not a source"
    );

    // The same flattened fields, when supplied as persistent origins instead, must stay
    // separate and initialized only as resident state; there is no aggregate record buffer.
    let persistent = DeviceTrainingFacts {
        persistent_buffers: fields
            .iter()
            .map(|field| {
                (
                    function.id,
                    function.params[0].local,
                    TrainingLeafPath(vec![field.source_field().unwrap()]),
                )
            })
            .collect(),
        ..Default::default()
    };
    let (resident, semantics, _) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        Some(&persistent),
        DeviceProgramLifetime::RepeatingStep,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("persistent device program");
    let resident_kernel = &resident.kernels[index];
    let resident_fields: Vec<_> = fields
        .iter()
        .map(|field| {
            resident_kernel
                .resources
                .iter()
                .find(|slot| {
                    slot.binding.binding == field.binding && slot.binding.group == field.group
                })
                .unwrap()
        })
        .collect();
    assert_ne!(resident_fields[0].buffer.id, resident_fields[1].buffer.id);
    assert!(
        resident_fields
            .iter()
            .all(|slot| slot.buffer.lifetime == BufferLifetime::PerProgram
                && slot.buffer.role == BufferRole::InOut)
    );
    assert!(resident_fields.iter().all(|slot| {
        semantics.initializations.iter().any(|fact| {
            fact.buffer == slot.buffer.id && fact.policy == InitializationPolicy::HostProvided
        })
    }));
    assert_eq!(
        resident_kernel.resources.len(),
        kernel.resources.len(),
        "no whole-record storage buffer"
    );

    let update = lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|f| {
            f.name
                .is_some_and(|name| lowered.interner.resolve(name) == "update")
        })
        .expect("update kernel");
    let update_index = program
        .kernels
        .iter()
        .position(|kernel| kernel.function == update.id)
        .unwrap();
    let update_fields: Vec<_> = emissions[update_index]
        .signature
        .resources()
        .filter(|resource| {
            resource.source_local == Some(update.params[0].local)
                && resource.source_field().is_some()
        })
        .collect();
    assert_eq!(update_fields.len(), 2);
    let facts = DeviceTrainingFacts {
        persistent_buffers: update_fields
            .iter()
            .map(|field| {
                (
                    update.id,
                    update.params[0].local,
                    TrainingLeafPath(vec![field.source_field().unwrap()]),
                )
            })
            .collect(),
        sources: vec![DeviceStepSource {
            step_function: function.id,
            source_position: 0,
            source_local: function.params[0].local,
        }],
        ..Default::default()
    };
    let (program, semantics, _) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        Some(&facts),
        DeviceProgramLifetime::RepeatingStep,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("mutable persistent fields");
    let kernel = &program.kernels[update_index];
    let buffers: Vec<_> = update_fields
        .iter()
        .map(|field| {
            kernel
                .resources
                .iter()
                .find(|slot| {
                    slot.binding.binding == field.binding && slot.binding.group == field.group
                })
                .unwrap()
        })
        .collect();
    assert_ne!(buffers[0].buffer.id, buffers[1].buffer.id);
    let sources: Vec<_> = fields
        .iter()
        .map(|field| {
            program.kernels[index]
                .resources
                .iter()
                .find(|slot| {
                    slot.binding.binding == field.binding && slot.binding.group == field.group
                })
                .unwrap()
        })
        .collect();
    assert!(
        sources
            .iter()
            .all(|source| source.buffer.lifetime == BufferLifetime::PerStep
                && buffers
                    .iter()
                    .all(|state| state.buffer.id != source.buffer.id)),
        "source and resident fields stay distinct even when shapes match"
    );
    assert!(
        buffers
            .iter()
            .all(|slot| slot.buffer.lifetime == BufferLifetime::PerProgram
                && slot.buffer.role == BufferRole::InOut)
    );
    assert!(buffers.iter().all(|slot| {
        semantics.initializations.iter().any(|fact| {
            fact.buffer == slot.buffer.id && fact.policy == InitializationPolicy::HostProvided
        })
    }));
    assert_eq!(
        buffers
            .iter()
            .map(|slot| slot.version.element_count)
            .collect::<Vec<_>>(),
        vec![4, 8]
    );
    assert!(
        buffers
            .iter()
            .all(|slot| slot.access == MirKernelResourceAccess::ReadWrite)
    );
    assert_eq!(
        buffers
            .iter()
            .map(|slot| slot.version.shape.clone())
            .collect::<Vec<_>>(),
        vec![Some(vec![4]), Some(vec![8])]
    );
    assert!(buffers.iter().all(|slot| {
        program.results.iter().any(|result| {
            result.buffer.id == slot.buffer.id && result.cadence == ObservationCadence::EndOfRun
        })
    }));
    assert_eq!(
        kernel.resources.len(),
        3,
        "two field buffers and one domain, no record buffer"
    );

    // Selecting one field must not promote its sibling to a host-provided parameter.
    let mut one_field = facts.clone();
    one_field.persistent_buffers.remove(&(
        update.id,
        update.params[0].local,
        TrainingLeafPath(vec![update_fields[1].source_field().unwrap()]),
    ));
    let (one, semantics, _) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        Some(&one_field),
        DeviceProgramLifetime::RepeatingStep,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("one persistent field");
    let sibling = one.kernels[update_index]
        .resources
        .iter()
        .find(|slot| {
            slot.binding.binding == update_fields[1].binding
                && slot.binding.group == update_fields[1].group
        })
        .unwrap();
    assert!(
        semantics
            .initializations
            .iter()
            .any(|fact| fact.buffer == sibling.buffer.id
                && fact.policy == InitializationPolicy::ZeroFill)
    );

    // An unresolved field is refused rather than silently promoted to a whole-record buffer.
    let mut missing = facts;
    missing.persistent_buffers.insert((
        update.id,
        update.params[0].local,
        TrainingLeafPath(vec![update.params[0].name.unwrap()]),
    ));
    assert!(matches!(build_device_program_with_emissions(
        &lowered.validated, &lowered.interner, &lowered.companions, Some(&missing),
        DeviceProgramLifetime::RepeatingStep, &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(), None,
    ), Err(DeviceProgramBuildError::UnsupportedTrainingLeaf { function, endpoint: "persistent input" }) if function == update.id));
}

#[test]
fn extracted_carried_record_claims_resolve_to_distinct_resources() {
    with_source(
        include_str!("fixtures/carried_record_step/src/main.fab"),
        |lowered| {
            let validated = &lowered.validated;
            let facts = with_resident_carried_facts(validated, None)
                .unwrap()
                .unwrap();
            let build = |facts: Option<&DeviceTrainingFacts>| {
                build_device_program_with_emissions(
                    validated,
                    &lowered.interner,
                    &lowered.companions,
                    facts,
                    training_lifetime(facts),
                    &lowered.device_function_metadata,
                    &DeviceProgramBuildOptions::default(),
                    None,
                )
            };
            let (ordinary, ordinary_semantics, _) = build(None).unwrap();
            let (mut program, mut semantics, _) = build(Some(&facts)).unwrap();
            assert_eq!(program.lifetime, DeviceProgramLifetime::RepeatingStep);
            assert!(!ordinary.launches.is_empty());
            program.lifetime = ordinary.lifetime;
            assert_eq!(program, ordinary, "no new physical buffers or launches");
            let declarations = std::mem::take(&mut semantics.resident_steps);
            assert_eq!(
                semantics, ordinary_semantics,
                "no new transfers or observation facts"
            );
            assert_eq!(declarations.len(), 2);
            let step = declarations
                .iter()
                .find(|step| step.sources().len() == 2)
                .unwrap();
            let marker = step.marker();
            let range = validated
                .validation()
                .carried_ranges
                .iter()
                .find(|range| range.step.as_ref() == Some(marker))
                .expect("real marker");
            assert_eq!(marker.bound, range.bound);
            assert_ne!(marker.bound, range.state);
            assert_eq!(
                facts
                    .resident_bounds
                    .iter()
                    .find(|row| row.step_function == marker.function)
                    .unwrap()
                    .count_local,
                range.bound
            );
            assert_eq!(
                step.sources()
                    .iter()
                    .map(|row| row.source_local)
                    .collect::<Vec<_>>(),
                marker.inputs
            );
            assert_eq!(
                step.sources()
                    .iter()
                    .map(|row| row.source_position)
                    .collect::<Vec<_>>(),
                [1, 2]
            );

            let shape = |buffer: &radix_kir_lower::device_semantics::ResidentStepBuffer| {
                assert_eq!(buffer.lifetime, BufferLifetime::PerProgram);
                assert_eq!(buffer.resource.source_local, Some(buffer.parameter));
                assert_eq!(buffer.resource.access, MirKernelResourceAccess::Read);
                let count = buffer.resource.element_count;
                assert_eq!(buffer.resource.shape, Some(vec![count]));
                assert_eq!(buffer.resource.buffer_byte_len, count * 4);
                count
            };
            let state_fields: std::collections::BTreeMap<_, _> = step
                .buffers()
                .iter()
                .filter(|buffer| buffer.parameter == marker.state)
                .map(|buffer| {
                    (
                        buffer
                            .path
                            .0
                            .iter()
                            .map(|label| lowered.interner.resolve(*label))
                            .collect::<Vec<_>>(),
                        shape(buffer),
                    )
                })
                .collect();
            assert_eq!(
                state_fields,
                [(vec!["small"], 4), (vec!["nested", "large"], 8)].into()
            );
            let captures = &marker.captures;
            assert_eq!(captures.len(), 2);
            for (index, count) in [4, 8].into_iter().enumerate() {
                assert!(
                    step.buffers()
                        .iter()
                        .any(|buffer| buffer.parameter == captures[index].param
                            && buffer.path.0.is_empty()
                            && shape(buffer) == count)
                );
            }
            assert_eq!(step.buffers().len(), 4);
            assert_eq!(
                step.buffers()
                    .iter()
                    .map(|buffer| (buffer.resource.group, buffer.resource.binding))
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                4,
                "equal shapes in the captures and the state must not share identity"
            );
            let nominal = declarations
                .iter()
                .find(|step| step.sources().len() == 1)
                .unwrap();
            assert_eq!(nominal.buffers().len(), 2);
            assert!(nominal.buffers().iter().all(|buffer| buffer.parameter
                == nominal.marker().state
                && buffer.path.0.len() == 1));
            assert_eq!(
                nominal
                    .buffers()
                    .iter()
                    .map(shape)
                    .collect::<std::collections::BTreeSet<_>>(),
                [4, 8].into()
            );

            let mut invalid = facts.clone();
            invalid
                .resident_bounds
                .iter_mut()
                .find(|row| row.step_function == marker.function)
                .unwrap()
                .count_local = range.state;
            assert!(
                matches!(build(Some(&invalid)), Err(DeviceProgramBuildError::UnresolvedResidentStep { function, issue: "resident_step_bound" }) if function == marker.function)
            );
            let mut invalid = facts.clone();
            invalid
                .sources
                .retain(|row| row.step_function != marker.function);
            assert!(
                matches!(build(Some(&invalid)), Err(DeviceProgramBuildError::UnresolvedResidentStep { function, issue: "resident_step_source" }) if function == marker.function)
            );
            let mut invalid = facts.clone();
            let nested = lowered.interner.lookup("nested").unwrap();
            invalid.persistent_buffers.insert((
                marker.function,
                marker.state,
                TrainingLeafPath(vec![nested]),
            ));
            assert!(
                matches!(build(Some(&invalid)), Err(DeviceProgramBuildError::UnresolvedResidentStep { function, issue: "resident_step_persistent_resource" }) if function == marker.function)
            );
            let mut invalid = facts;
            invalid.persistent_buffers.insert((
                marker.function,
                marker.inputs[0],
                TrainingLeafPath::default(),
            ));
            assert!(
                matches!(build(Some(&invalid)), Err(DeviceProgramBuildError::UnresolvedResidentStep { function, issue: "resident_step_persistent_resource" }) if function == marker.function)
            );
        },
    );
}

#[test]
fn extracted_carried_record_refuses_unbounded_history() {
    let source = include_str!("fixtures/carried_record_step/src/main.fab")
        .replace("list<i32, [1 … 4]>", "list<i32>");
    let (_, analysis) = analyze_fixture(&source);
    assert!(!analysis.success());
    assert!(analysis.diagnostics.iter().any(|error| {
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::KernelHostType)
    }));
}

#[test]
fn scoped_carried_steps_ignore_other_entries() {
    use radix_kir_lower::device_program::{
        build_device_program_with_scoped_emissions, with_scoped_resident_carried_facts,
    };
    use std::collections::HashSet;
    with_source(
        include_str!("fixtures/carried_record_step/src/main.fab"),
        |lowered| {
            let validated = &lowered.validated;
            let ranges: Vec<_> = validated
                .validation()
                .carried_ranges
                .iter()
                .filter(|r| r.step.is_some())
                .collect();
            assert_eq!(ranges.len(), 2);
            assert_ne!(ranges[0].entry, ranges[1].entry);
            let reached = HashSet::from([ranges[0].entry]);
            let facts = with_scoped_resident_carried_facts(validated, None, Some(&reached))
                .unwrap()
                .unwrap();
            assert_eq!(facts.resident_bounds.len(), 1);
            assert_eq!(facts.resident_bounds[0].entry, ranges[0].entry);
            let build = |scope| {
                build_device_program_with_scoped_emissions(
                    validated,
                    &lowered.interner,
                    &lowered.companions,
                    Some(&facts),
                    DeviceProgramLifetime::RepeatingStep,
                    &lowered.device_function_metadata,
                    &DeviceProgramBuildOptions::default(),
                    None,
                    scope,
                )
            };
            assert!(
                build(None).is_err(),
                "unscoped construction must detect the missing claim"
            );
            let (_, semantics, _) =
                build(Some(&reached)).expect("unselected marker must not be claimed");
            assert_eq!(semantics.resident_steps.len(), 1);
            assert_eq!(semantics.resident_steps[0].marker().entry, ranges[0].entry);
            assert!(
                with_scoped_resident_carried_facts(validated, None, Some(&HashSet::new()))
                    .unwrap()
                    .is_none()
            );
        },
    );
}

#[test]
fn device_edges_follow_lowered_value_calls_without_unrelated_functions() {
    with_source(
        r#"+++ faber
fn add_one(i32 x) → i32 { return x + 1 }
fn unrelated(i32 x) → i32 { return x + 2 }
@ public
kernel fill(mut tensor<i32, [1]> out) → void {
    for from out at [i] thread lane { out[[i]] ← 7 }
}
fn kernel_helper() → i32 {
    mut tensor<i32, [1]> out ← ti32[1] {}
    fill(mut out)
    return out[[0]]
}
fn caller(i32 x) → i32 {
    let (i32) → i32 callback ← add_one
    let i32 captured ← 3
    let (i32) capture → i32 closure ← fn (i32 y) capture → i32 ∴ y + captured + kernel_helper()
    mut i32 total ← 0
    for from [1, 2, 3] let n { total ← total + n }
    return callback(x) + closure(x) + total
}
main { let i32 n ← caller(1) }
"#,
        |lowered| {
            let program = lowered.validated.program();
            let id = |name: &str| {
                program
                    .functions
                    .iter()
                    .find(|f| f.name.is_some_and(|n| lowered.interner.resolve(n) == name))
                    .unwrap()
                    .id
            };
            let caller = id("caller");
            let direct = radix_mir_clif::capability::device_reachability_edges(program, &[caller]);
            let edges =
                radix_mir_clif::capability::device_reachable_from_entries(program, &[caller]);
            assert!(
                program
                    .functions
                    .iter()
                    .find(|f| f.id == caller)
                    .unwrap()
                    .blocks
                    .iter()
                    .flat_map(|b| &b.statements)
                    .any(|s| matches!(
                        &s.kind,
                        radix_mir::MirStatementKind::Call {
                            callee: radix_mir::MirCallee::Value(_),
                            ..
                        }
                    )),
                "fixture must exercise a value callee"
            );
            assert!(edges.contains(&id("add_one")), "{edges:?}");
            assert!(edges.contains(&id("kernel_helper")), "{edges:?}");
            assert!(edges.contains(&id("fill")), "{edges:?}");
            let old = radix_mir_clif::capability::reachable_from(program, Some(caller));
            assert!(
                !old.contains(&id("kernel_helper")),
                "fixture must require closure-body reachability"
            );
            assert!(!edges.contains(&id("unrelated")), "{edges:?}");
            assert!(
                direct.len() >= 2,
                "function wrapper and closure body must be reached: {direct:?}"
            );
        },
    );
}
