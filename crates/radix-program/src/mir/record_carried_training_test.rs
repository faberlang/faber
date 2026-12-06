use super::{Config, with_lowered_package_mir};
use radix_kir_lower::device_program::training_facts::{
    GradientLink, StepSource, TrainableParam, record_carried_training, training_lifetime,
};
use radix_kir_lower::device_program::{
    DeviceCarriedTrace, DeviceProgramBuildOptions, DeviceProgramLifetime, TrainingLeafPath,
    build_device_program_with_emissions,
};

const SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ radix { lane = "air" }
@ radix backward "loss_backward"
kernel loss(record<a: tf32[2], b: tf32[2]> weights) → f32 {
    return weights.a.sum() + weights.b.sum()
}

fn nil() → void {
    pass
}

fn step(record<a: tf32[2], b: tf32[2]> weights, f32 rate, record<x: tf32[2], y: tf32[2]> gradients) → record<left: tf32[2], right: tf32[2]> {
    let tf32[2] a ← weights.a - gradients.x * rate
    let tf32[2] b ← weights.b - gradients.y * rate
    return { left = a, right = b }
}

main {
    let tf32[2] a ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tf32[2] b ← [3.0, 4.0] ↦ tensor<f32, [2]>
    let record<a: tf32[2], b: tf32[2]> weights ← { a = a, b = b }
    let record<weights: record<a: tf32[2], b: tf32[2]>, history: list<int, [1 … 4]>> initial ← { weights = weights, history = [0] }
    let _ result ← reduce exclusive 3 carry initial as state let i {
        let _ backward ← loss_backward(state.weights, nil(), 1.0)
        let _ gradients ← backward[0]
        let f32 rate ← i ↦ f32
        let _ next ← step(state.weights, rate, { x = gradients.a, y = gradients.b })
        return { weights = { a = next.left, b = next.right }, history = [i] }
    }
}
"#;

fn with_fixture(source: &str, f: impl for<'a> FnOnce(&super::LoweredMirUnit<'a>)) {
    let dir = crate::test_support::test_temp_dir("record-carried-training");
    let root = dir.as_ref();
    std::fs::create_dir(root.join("src")).unwrap();
    std::fs::write(root.join("faber.toml"), "[package]\nname = \"record-carried-training\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[locale]\nlocale = \"en\"\n").unwrap();
    let entry = root.join("src/main.fab");
    std::fs::write(&entry, source).unwrap();
    let config = Config::default().with_target(radix_module::codegen::Target::MirClif);
    with_lowered_package_mir(&config, &entry, &crate::test_support::test_mir_seams(), f)
        .unwrap_or_else(|diagnostics| panic!("lower package: {diagnostics:?}"));
}

#[test]
fn record_carried_fold() {
    with_fixture(SOURCE, |lowered| {
        let mir = &lowered.validated;
        let names = radix_mir::names::MirNames::new(
            mir.program(),
            mir.validation().types.as_table(),
            &lowered.interner,
        );
        let entry = names.entry_function().unwrap();
        let facts = record_carried_training(entry, mir, &lowered.interner, &lowered.companions)
            .expect("complete per-slot coverage")
            .expect("record training");
        let relation = lowered.companions.iter().next().unwrap();
        let selection = facts.record_selections[0];
        let range = facts.range.as_ref().expect("range provenance");
        assert!(!range.inclusive);
        assert!(entry.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
            matches!(&statement.kind, radix_mir::MirStatementKind::Assign { place, value }
                if *place == radix_mir::MirPlace::local(range.bound)
                    && matches!(value.kind, radix_mir::MirValueKind::Operand(radix_mir::MirOperand::Constant(radix_mir::MirConstant::Int(3)))))
        }));
        let step = mir
            .program()
            .functions
            .iter()
            .find(|f| {
                f.name
                    .is_some_and(|name| lowered.interner.resolve(name) == "step")
            })
            .unwrap();
        let rate = entry
            .locals
            .iter()
            .find(|local| {
                local
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "rate")
            })
            .unwrap()
            .id;
        let path = |labels: &[&str]| {
            TrainingLeafPath(
                labels
                    .iter()
                    .map(|label| lowered.interner.lookup(label).unwrap())
                    .collect(),
            )
        };
        assert_eq!(
            facts.trainable,
            [("a", "left"), ("b", "right")].map(|(field, output)| TrainableParam {
                step_function: step.id,
                param_position: 0,
                update_output: 0,
                entry_local: range.state,
                carried_path: path(&["weights", field]),
                param_path: path(&[field]),
                update_path: path(&[output]),
                selected_by: Some(selection),
                companion_input: Some((0, path(&[field]))),
            })
        );
        assert_eq!(
            facts.gradients,
            [("a", "x"), ("b", "y")].map(|(field, input)| GradientLink {
                step_function: step.id,
                gradient_position: 2,
                companion: relation.companion,
                gradient_slot: 0,
                producer_path: path(&[field]),
                consumer_path: path(&[input]),
            })
        );
        assert_eq!(
            facts.sources,
            [StepSource {
                step_function: step.id,
                source_position: 1,
                entry_local: rate
            }]
        );
        assert_eq!(
            facts.traces,
            [DeviceCarriedTrace {
                state: range.state,
                path: path(&["history"])
            }]
        );

        let translated = facts.device_facts(mir.program()).unwrap();
        let (program, _, _) = build_device_program_with_emissions(
            mir,
            &lowered.interner,
            &lowered.companions,
            Some(&translated),
            training_lifetime(Some(&translated)),
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("record leaf bindings");
        assert_eq!(program.lifetime, DeviceProgramLifetime::RepeatingStep);
        assert!(
            program.results.iter().all(|result| result.cadence
                != radix_kir_lower::device_program::ObservationCadence::PerStep)
        );
    });
}

#[test]
fn record_carried_fold_refuses_only_uncovered_selection() {
    let source = SOURCE.replace("fn nil()", r#"
@ radix { lane = "air" }
@ radix backward "other_backward"
kernel other_loss(record<a: tf32[2], b: tf32[2]> other) → f32 {
    return other.a.sum() + other.b.sum()
}

fn nil()"#).replace("let _ gradients ← backward[0]", "let _ unused ← other_backward(weights, nil(), 1.0)\n        let _ gradients ← backward[0]");
    with_fixture(&source, |lowered| {
        let mir = &lowered.validated;
        let names = radix_mir::names::MirNames::new(
            mir.program(),
            mir.validation().types.as_table(),
            &lowered.interner,
        );
        let other = mir
            .program()
            .functions
            .iter()
            .find(|function| {
                function
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "other_backward")
            })
            .unwrap();
        let relation = lowered
            .companions
            .iter()
            .find(|relation| Some(relation.companion) == other.source)
            .unwrap();
        let error = record_carried_training(
            names.entry_function().unwrap(),
            mir,
            &lowered.interner,
            &lowered.companions,
        )
        .expect_err("the second selected slot has no carried updates");
        assert_eq!(error.companion, relation.companion);
        assert_eq!(error.param, relation.selected_inputs[0].param);
        assert_eq!(error.slot, 0);
        let diagnostic = error.diagnostic();
        assert_eq!(diagnostic.code.as_deref(), Some("E1750"));
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "parameter" && arg.value == error.param.0.to_string())
        );
    });
}

/// One entry holding both the carried record fold and a plain tensor training loop. The record
/// route still recognizes the fold beside the second identity: admitting the record alone would
/// select a repeating program without the tensor loop's parameter and gradient links, so the
/// tensor identity must stay visible to admission next to the complete record rows.
#[test]
fn record_carried_fold_beside_tensor_loop_keeps_both_identities_visible() {
    let source = SOURCE
        .replace(
            "fn nil()",
            r#"@ radix { lane = "air" }
@ radix backward "tensor_loss_backward"
@ public
kernel tensor_loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [M, N]> c) → f32 {
    let _ product ← x ⋅ w
    let _ shifted ← product + c
    return shifted.mean()
}

fn nil()"#,
        )
        .replace(
            "fn step(",
            r#"fn tensor_step<size K, size N>(tensor<f32, [K, N]> p, tensor<f32, [K, N]> g, f32 lr) → tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> {
    let tensor<f32, [K, N]> updated ← p - g * lr
    return tuple<tensor<f32, [K, N]>, tensor<f32, [K, N]>> [updated, g]
}

fn step("#,
        )
        .replace(
            "        return { weights = { a = next.left, b = next.right }, history = [i] }\n    }\n}\n",
            r#"        return { weights = { a = next.left, b = next.right }, history = [i] }
    }

    let list<f32> values ← [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4, 4]> x ← values ↦ tensor<f32, [4, 4]>
    mut tensor<f32, [4, 4]> w ← values ↦ tensor<f32, [4, 4]>
    let tensor<f32, [4, 4]> c ← values ↦ tensor<f32, [4, 4]>
    let list<f32> scales ← [0.5, 1.0, 1.5]
    let list<f32> rates ← [1.0, 2.0, 4.0]
    let f32 total ← reduce from scales with rates carry 0.0 as acc let sx with sy {
        return acc + sx * sy
    }
    let int steps ← scales.length()
    for exclusive steps let s {
        let f32 sx ← scales[s]
        let f32 sy ← rates[s]
        let _ gradients ← tensor_loss_backward(x, w, c, nil(), 1.0)
        let [dx, dw, dc] ← gradients
        let _ updated ← tensor_step(w, dw, sx)
        let [w_next, dw_next] ← updated
        w ← w_next
        print dx[[0, 0]]
        print dc[[3, 3]]
    }
    print total
    print tensor_loss(x, w, c)
}
"#,
        );
    with_fixture(&source, |lowered| {
        let mir = &lowered.validated;
        let names = radix_mir::names::MirNames::new(
            mir.program(),
            mir.validation().types.as_table(),
            &lowered.interner,
        );
        let entry = names.entry_function().unwrap();
        let facts = record_carried_training(entry, mir, &lowered.interner, &lowered.companions)
            .expect("the record selection stays covered")
            .expect("record training");
        let path = |labels: &[&str]| {
            TrainingLeafPath(
                labels
                    .iter()
                    .map(|label| lowered.interner.lookup(label).unwrap())
                    .collect(),
            )
        };
        let named = |name: &str| {
            mir.program()
                .functions
                .iter()
                .find(|function| {
                    function
                        .name
                        .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
                })
                .unwrap()
        };
        // The record rows are the pure fixture's rows, unchanged by the tensor loop.
        assert_eq!(
            facts
                .trainable
                .iter()
                .map(|row| (row.carried_path.clone(), row.update_path.clone()))
                .collect::<Vec<_>>(),
            [
                (path(&["weights", "a"]), path(&["left"])),
                (path(&["weights", "b"]), path(&["right"]))
            ]
        );
        assert!(
            facts
                .trainable
                .iter()
                .all(|row| row.selected_by == Some(facts.record_selections[0]))
        );
        assert_eq!(facts.record_selections.len(), 1);
        assert_eq!(
            facts
                .gradients
                .iter()
                .map(|row| (row.producer_path.clone(), row.consumer_path.clone()))
                .collect::<Vec<_>>(),
            [(path(&["a"]), path(&["x"])), (path(&["b"]), path(&["y"]))]
        );
        assert_eq!(facts.sources.len(), 1);
        assert_eq!(facts.sources[0].source_position, 1);
        assert_eq!(
            facts.traces,
            [DeviceCarriedTrace {
                state: facts.range.as_ref().unwrap().state,
                path: path(&["history"])
            }]
        );

        // The tensor identity stays in the same entry: a selected tensor local that the
        // tuple-return step both reads and rebinds.
        let step = named("tensor_step");
        let backward = named("tensor_loss_backward");
        let relation = lowered
            .companions
            .iter()
            .find(|relation| Some(relation.companion) == backward.source)
            .unwrap();
        assert!(relation.device_resident && !relation.selected_inputs.is_empty());
        let w = entry
            .locals
            .iter()
            .find(|local| {
                local
                    .name
                    .is_some_and(|name| lowered.interner.resolve(name) == "w")
            })
            .unwrap()
            .id;
        let is_w = |operand: &radix_mir::MirOperand| {
            *operand == radix_mir::MirOperand::Place(radix_mir::MirPlace::local(w))
        };
        let mut calls = entry
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                radix_mir::MirStatementKind::Call { callee, args, .. } => Some((callee, args)),
                _ => None,
            })
            .filter(|(callee, _)| {
                let called = match callee {
                    radix_mir::MirCallee::Definition { source, .. } => mir
                        .program()
                        .functions
                        .iter()
                        .find(|function| function.source == Some(*source))
                        .map(|function| function.id),
                    radix_mir::MirCallee::Function(id) => Some(*id),
                    radix_mir::MirCallee::Value(radix_mir::MirOperand::Constant(
                        radix_mir::MirConstant::Function(id),
                    )) => Some(*id),
                    _ => None,
                };
                called == Some(backward.id) || called == Some(step.id)
            });
        let (_, backward_args) = calls.next().expect("the entry calls the tensor companion");
        assert!(backward_args.iter().any(is_w));
        let (_, step_args) = calls.next().expect("the entry calls the tensor step");
        assert!(step_args.iter().any(is_w));
        assert!(calls.next().is_none());
    });
}
