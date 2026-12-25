//! A carried-record marker and its private step function survive library
//! pruning: pruning keeps the step beside a kept entry, drops both with a
//! pruned entry, and reindexing remaps the marker's entry and step IDs.

use super::*;
use crate::mir::{PACKAGE_MIR_SYNTHETIC_DEF_BASE, with_interpreted_lowered_package_mir};
use radix_mir::MirLocalId;
use radix_mir::validate::MirCarriedRange;
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_types::{NumericWidth, Primitive, TypeTable};
use std::fs;

fn unit_ty() -> MirType {
    let mut types = TypeTable::new();
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

fn function(id: u32, source: u32) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(source)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: radix_module::lexer::Span::default(),
            },
            span: radix_module::lexer::Span::default(),
        }],
        return_ty: unit_ty(),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: radix_module::lexer::Span::default(),
    }
}

fn marker(entry: u32, step: u32) -> MirCarriedRange {
    MirCarriedRange {
        entry: MirFunctionId(entry),
        state: MirLocalId(1),
        start: MirLocalId(2),
        bound: MirLocalId(3),
        stride: MirLocalId(4),
        inclusive: false,
        counter: MirLocalId(5),
        body: MirBlockId(1),
        latch: MirBlockId(2),
        exit: MirBlockId(3),
        replacements: Vec::new(),
        step: Some(radix_mir::validate::MirCarriedStep {
            entry: MirFunctionId(entry),
            function: MirFunctionId(step),
            state: MirLocalId(0),
            inputs: vec![MirLocalId(1)],
            captures: Vec::new(),
            state_ty: unit_ty(),
            exit: MirBlockId(3),
            innermost_loop: MirLocalId(5),
            bound: MirLocalId(3),
            stop_flag: MirLocalId(2),
            can_stop_after_replacement: false,
            shadow: None,
        }),
    }
}

/// ids: 0 pruned entry, 1 its private step, 2 kept entry, 3 its private step.
/// After pruning, both survivors compact by two and the marker names both.
#[test]
fn carried_reduce_marker_and_private_step_follow_prune_and_reindex() {
    let parts = LibraryMirParts {
        program: MirProgram {
            functions: vec![
                function(0, 100),
                function(1, 0),
                function(2, 101),
                function(3, 0),
            ],
        },
        environments: Vec::new(),
        templates: Vec::new(),
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        display_tokens: radix_mir::MirDisplayTokens::default(),
        monomorphizations: Vec::new(),
        carried_ranges: vec![marker(0, 1), marker(2, 3)],
        proven_int_ranges: handroll::FxHashMap::default(),
    };
    let mut reachable: HashSet<DefId> = [DefId(101)].into_iter().collect();
    let mut libraries = vec![parts];
    prune_unreachable_library_functions(&mut libraries, &mut reachable);
    let parts = &libraries[0];

    let ids = parts
        .program
        .functions
        .iter()
        .map(|function| (function.id.0, function.source.map(|d| d.0)))
        .collect::<Vec<_>>();
    assert_eq!(ids, vec![(0, Some(101)), (1, Some(0))]);
    assert_eq!(parts.carried_ranges.len(), 1);
    let range = &parts.carried_ranges[0];
    assert_eq!(range.entry, MirFunctionId(0));
    let step = range.step.as_ref().expect("kept marker keeps its step");
    assert_eq!(step.function, MirFunctionId(1));
    assert_eq!(step.entry, MirFunctionId(0));
}

/// A sibling unit's extracted step crosses the package boundary through the
/// type-id rewrite: the step's carried state type follows the unit's types
/// into the entry's type table while the marker keeps its function references.
#[test]
fn carried_reduce_step_state_type_follows_the_package_type_rewrite() {
    let mut types = TypeTable::new();
    let source_state = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let entry_state = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let mut context = radix_mir::MirValidationContext::new(&types);
    let mut range = marker(7, 9);
    range.step.as_mut().expect("marker has a step").state_ty = MirType::semantic(source_state);
    context.carried_ranges.push(range);
    // Both functions return nothing: this rewrite is about the marker's own
    // state type, which the function bodies do not carry.
    let program = MirProgram {
        functions: vec![function(7, 100), function(9, 0)]
            .into_iter()
            .map(|mut function| {
                function.return_ty = MirType::semantic(types.primitive(Primitive::Void));
                function
            })
            .collect(),
    };
    let validated = radix_mir::ValidatedMir::new(program, context)
        .expect("a unit carrying an extracted step validates before the rewrite");
    let lowered = LoweredMirUnit {
        interner: Interner::new(),
        monomorphizations: Vec::new(),
        closure_environments: Vec::new(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        kernel_eligibility_rejections: Vec::new(),
        generic_templates: Vec::new(),
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        validated,
        companions: Default::default(),
        imported_device_routes: Default::default(),
        imported_device_registrations: Vec::new(),
        display_tokens: radix_module::runtime_contract::display_tokens::DisplayTokens::latin(),
    };

    let rewritten = rewrite_lowered_type_ids(
        lowered,
        &[(source_state, entry_state)],
        &types,
        &HashMap::new(),
        &HashMap::new(),
        &super::RemappedValidation::default(),
        Path::new("library.fab"),
    )
    .expect("the rewrite revalidates the unit");

    let validation = rewritten.validated.validation();
    let step = validation.carried_ranges[0]
        .step
        .as_ref()
        .expect("the marker keeps its step");
    assert_eq!(step.state_ty.semantic_id(), entry_state);
    assert_eq!(step.entry, MirFunctionId(7));
    assert_eq!(step.function, MirFunctionId(9));
}

const LIBRARY: &str = r#"+++
locale = "en"
+++

class FoldState {
    let f32 sum
}

@ kernel
@ public
fn discarded() → f32 {
    let FoldState initial ← FoldState { sum = 17.0 }
    let FoldState result ← reduce exclusive 2 carry initial as state let i {
        return state
    }
    return result.sum
}

@ kernel
@ public
fn fold(i32 limit) → f32 {
    let FoldState initial ← FoldState { sum = 0.0 }
    let FoldState result ← reduce exclusive limit with exclusive limit carry initial as state let i with j {
        return FoldState { sum = state.sum + 1.0 }
    }
    return result.sum
}
"#;

const ENTRY: &str = r#"+++
locale = "en"
+++
import from "foldlib:folds" folds

class OtherState {
    let string name
}

fn base_count() → i32 {
    return 2
}

fn requested_count() → i32 {
    return base_count() + 1
}

main {
    let OtherState separate ← OtherState { name = "outer" }
    print separate.name
    print folds.fold(requested_count())
}
"#;

#[test]
fn carried_reduce_extracted_step_survives_real_library_link() {
    let dir = crate::test_support::test_temp_dir("carried-reduce-library");
    let src = dir.join("src");
    let library = dir.join("libhome/foldlib");
    fs::create_dir_all(&src).unwrap();
    fs::create_dir_all(library.join("src")).unwrap();
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "carried-reduce-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[dependencies]
foldlib = "1.0.0"
"#,
    )
    .unwrap();
    let path = library.display();
    fs::write(dir.join("faber.lock"), format!(
        "[[package]]\nname = \"foldlib\"\nversion = \"1.0.0\"\nsource = \"path:{path}\"\npackage_root = \"{path}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{path}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
    )).unwrap();
    let library_source = library.join("src/folds.fab");
    fs::write(&library_source, LIBRARY).unwrap();
    let entry = src.join("main.fab");
    fs::write(&entry, ENTRY).unwrap();
    let config = Config::default().with_library_home(dir.join("libhome"));

    let unit = analyze_source(
        &Session::new(config.clone().with_dev_locale_root()),
        library_source.to_str().unwrap(),
        LIBRARY,
        AnalyzeRequest::default(),
    )
    .expect("analyze the source library on its own");
    let standalone = lower_analyzed_unit(unit.application_view(), Default::default())
        .expect("lower the source library on its own");
    assert!(
        standalone
            .validated
            .program()
            .functions
            .iter()
            .any(|function| {
                function
                    .name
                    .is_some_and(|symbol| standalone.interner.resolve(symbol) == "discarded")
            }),
        "the unused function exists before reachability pruning"
    );
    let original_ranges = &standalone.validated.validation().carried_ranges;
    assert_eq!(original_ranges.len(), 2, "both folds lower before pruning");
    let original = original_ranges
        .iter()
        .filter_map(|range| range.step.as_ref())
        .find(|step| step.inputs.len() == 2)
        .expect("standalone lockstep extraction marker");

    with_interpreted_lowered_package_mir(
        &config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let validation = lowered.validated.validation();
            let functions = &lowered.validated.program().functions;
            let name = |function: &MirFunction| {
                function.name.map(|symbol| lowered.interner.resolve(symbol))
            };
            assert!(
                !functions
                    .iter()
                    .any(|function| name(function) == Some("discarded"))
            );
            assert_eq!(validation.carried_ranges.len(), 1, "the unused fold's marker is pruned");
            assert_eq!(lowered.device_function_metadata.values().filter(|row| row.origin == radix_mir::MirFunctionOrigin::SyntheticKernelClosure).count(), 1,
                "the unused fold's private step is pruned");
            let range = &validation.carried_ranges[0];
            let step = range.step.as_ref().unwrap();
            let parent = functions
                .iter()
                .find(|function| function.id == range.entry)
                .expect("remapped entry");
            let private = functions
                .iter()
                .find(|function| function.id == step.function)
                .expect("appended step");
            assert_eq!(name(parent), Some("fold"));
            assert!(parent.source.unwrap().0 >= PACKAGE_MIR_SYNTHETIC_DEF_BASE);
            assert!(private.source.is_none());
            assert_eq!(functions.iter().filter(|function|
                function.source.is_none() && function.return_ty == step.state_ty).count(), 1,
                "the unused private step's body must not be appended");
            assert_eq!(step.entry, parent.id);
            assert_ne!(
                step.entry, original.entry,
                "fixture must exercise function-id remapping"
            );
            assert_ne!(
                step.function, original.function,
                "the private step moves with its entry"
            );
            assert_ne!(
                step.state_ty.semantic_id(),
                original.state_ty.semantic_id(),
                "fixture must exercise type-id remapping"
            );
            assert_eq!(
                step.bound, original.bound,
                "append does not shift function-local references"
            );
            assert_eq!(step.bound, range.bound);
            assert_ne!(step.bound, range.state);
            assert_eq!(step.innermost_loop, range.counter);
            for id in [range.body, range.latch, range.exit, step.exit] {
                assert!(parent.blocks.iter().any(|block| block.id == id));
            }
            let state = parent
                .locals
                .iter()
                .find(|local| local.id == range.state)
                .expect("entry state");
            let bound = parent
                .locals
                .iter()
                .find(|local| local.id == step.bound)
                .expect("entry bound");
            assert_eq!(
                bound.ty.semantic_id(),
                validation.types.as_table().primitive(Primitive::Int)
            );
            assert_eq!(step.state_ty, state.ty);
            assert_eq!(step.state_ty, private.return_ty);
            assert_eq!(step.state_ty, private.params[0].ty);
            assert_eq!(step.state, private.params[0].local);
            // The binders, then the trailing mutable stop flag. The source never names `u32`:
            // arena preparation interns the sized 32-bit word and the flag parameter carries it.
            assert_eq!(
                step.inputs,
                private.params[1..]
                    .iter()
                    .filter(|param| param.local != step.stop_flag)
                    .map(|param| param.local)
                    .collect::<Vec<_>>()
            );
            let flag = private.params.last().expect("trailing stop flag");
            assert_eq!(flag.local, step.stop_flag);
            assert_eq!(flag.mode, radix_mir::MirParamMode::MutRef);
            assert_eq!(
                validation.types.as_table().get(flag.ty.semantic_id()),
                &Type::SizedNumeric(Primitive::Int, NumericWidth::U32)
            );
            let Type::Struct(def) = validation.types.as_table().get(step.state_ty.semantic_id())
            else {
                panic!("remapped state type must be the linked nominal");
            };
            let fields = &validation.struct_fields[def];
            assert_eq!(fields.len(), 1);
            assert_eq!(
                lowered.interner.resolve(*fields.keys().next().unwrap()),
                "sum"
            );
            let metadata = &lowered.device_function_metadata[&step.function];
            assert_eq!(metadata.identity.parent, parent.id);
            assert_eq!(
                metadata.origin,
                radix_mir::MirFunctionOrigin::SyntheticKernelClosure
            );
            assert_eq!(
                metadata.visibility,
                radix_mir::MirFunctionVisibility::Private
            );
        },
    )
    .unwrap_or_else(|errors| panic!("carried fold library must link: {errors:?}"));
}
