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


fn step(record<a: tf32[2], b: tf32[2]> weights, f32 rate, record<x: tf32[2], y: tf32[2]> gradients) → record<left: tf32[2], right: tf32[2]> {
    let tf32[2] a ← weights.a - gradients.x * rate
    let tf32[2] b ← weights.b - gradients.y * rate
    return { left = a, right = b }
}

main {
    let tf32[2] a ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tf32[2] b ← [3.0, 4.0] ↦ tensor<f32, [2]>
    let record<a: tf32[2], b: tf32[2]> weights ← { a = a, b = b }
    let record<weights: record<a: tf32[2], b: tf32[2]>, history: list<signed, [1 … 4]>> initial ← { weights = weights, history = [0] }
    let _ result ← reduce exclusive 3 carry initial as state let i {
        let _ backward ← loss_backward(state.weights, null, 1.0)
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
        let (program, semantics, _) = build_device_program_with_emissions(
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
        assert!(
            semantics.dependencies.len() >= 2,
            "per-leaf producer/consumer dependencies"
        );
        let dir = crate::test_support::test_temp_dir("record-gradient-device-document");
        let entry = dir.as_ref().join("main.fab");
        let local_source = SOURCE.replace(
            "let _ backward ← loss_backward(state.weights, null, 1.0)",
            "let _ current ← state.weights\n        let _ backward ← loss_backward(current, null, 1.0)",
        );
        assert_ne!(
            local_source, SOURCE,
            "record-carried fixture must introduce the indirect backward call"
        );
        std::fs::write(&entry, local_source).unwrap();
        let config = faber_cli::package::product_locale_base();
        let errors = faber_cli::package::kir_document::emit_documents(&config, &entry, "cranelift")
            .expect_err("this companion is outside KIR document emission");
        assert!(
            errors
                .iter()
                .all(|diagnostic| diagnostic.code.as_deref() != Some("E1750")),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|diagnostic| diagnostic.code.as_deref() == Some("E0478")),
            "{errors:?}"
        );
        assert_eq!(program.lifetime, DeviceProgramLifetime::RepeatingStep);
        assert!(
            program.results.iter().all(|result| result.cadence
                != radix_kir_lower::device_program::ObservationCadence::PerStep)
        );
    });
}

#[test]
fn record_carried_fold_refuses_only_uncovered_selection() {
    let source = SOURCE
        .replace(
            "fn step(",
            r#"
@ radix { lane = "air" }
@ radix backward "other_backward"
kernel other_loss(record<a: tf32[2], b: tf32[2]> other) → f32 {
    return other.a.sum() + other.b.sum()
}

fn step("#,
        )
        .replace(
            "let _ gradients ← backward[0]",
            "let _ unused ← other_backward(weights, null, 1.0)\n        let _ gradients ← backward[0]",
        );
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
        let dir = crate::test_support::test_temp_dir("record-gradient-incomplete-document");
        let entry = dir.as_ref().join("main.fab");
        std::fs::write(&entry, &source).unwrap();
        let diagnostics = faber_cli::package::kir_document::emit_documents(
            &faber_cli::package::product_locale_base(),
            &entry,
            "cranelift",
        )
        .expect_err("incomplete record selection");
        assert!(
            diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code.as_deref() == Some("E1750")),
            "{diagnostics:?}"
        );

        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "parameter" && arg.value == error.param.0.to_string())
        );
    });
}

/// Two carried records in one state. `loss_backward` selects `state.weights` and `other_backward`
/// selects `state.extra`; each companion's gradient drives its own step function, which rewrites
/// that companion's selected leaves. Both selections are complete.
const SIBLING_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ radix { lane = "air" }
@ radix backward "loss_backward"
kernel loss(record<a: tf32[2], b: tf32[2]> weights) → f32 {
    return weights.a.sum() + weights.b.sum()
}

@ radix { lane = "air" }
@ radix backward "other_backward"
kernel other_loss(record<a: tf32[2], b: tf32[2]> other) → f32 {
    return other.a.sum() + other.b.sum()
}


fn step(record<a: tf32[2], b: tf32[2]> weights, f32 rate, record<x: tf32[2], y: tf32[2]> gradients) → record<left: tf32[2], right: tf32[2]> {
    let tf32[2] a ← weights.a - gradients.x * rate
    let tf32[2] b ← weights.b - gradients.y * rate
    return { left = a, right = b }
}

fn other_step(record<a: tf32[2], b: tf32[2]> weights, f32 rate, record<x: tf32[2], y: tf32[2]> gradients) → record<left: tf32[2], right: tf32[2]> {
    let tf32[2] a ← weights.a - gradients.x * rate
    let tf32[2] b ← weights.b - gradients.y * rate
    return { left = a, right = b }
}

main {
    let tf32[2] a ← [1.0, 2.0] ↦ tensor<f32, [2]>
    let tf32[2] b ← [3.0, 4.0] ↦ tensor<f32, [2]>
    let record<a: tf32[2], b: tf32[2]> weights ← { a = a, b = b }
    let record<a: tf32[2], b: tf32[2]> extra ← { a = a, b = b }
    let record<weights: record<a: tf32[2], b: tf32[2]>, extra: record<a: tf32[2], b: tf32[2]>, history: list<signed, [1 … 4]>> initial ← { weights = weights, extra = extra, history = [0] }
    let _ result ← reduce exclusive 3 carry initial as state let i {
        let _ backward ← loss_backward(state.weights, null, 1.0)
        let _ gradients ← backward[0]
        let _ other ← other_backward(state.extra, null, 1.0)
        let _ other_gradients ← other[0]
        let f32 rate ← i ↦ f32
        let _ next ← step(state.weights, rate, { x = gradients.a, y = gradients.b })
        let _ other_next ← other_step(state.extra, rate, { x = other_gradients.a, y = other_gradients.b })
        return { weights = { a = next.left, b = next.right }, extra = { a = other_next.left, b = other_next.right }, history = [i] }
    }
}
"#;

/// The second repeated call, unused, that leaves its selection without a single producer.
const REPEATED_CALL: &str = "let _ repeated ← other_backward(state.extra, null, 1.0)\n        let _ other_gradients ← other[0]";

fn named<'a>(lowered: &'a super::LoweredMirUnit<'a>, name: &str) -> &'a radix_mir::MirFunction {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .find(|function| {
            function
                .name
                .is_some_and(|symbol| lowered.interner.resolve(symbol) == name)
        })
        .unwrap()
}

fn companion_relation<'a>(
    lowered: &'a super::LoweredMirUnit<'a>,
    companion: &radix_mir::MirFunction,
) -> &'a radix_mir::device::LosslessMirCompanionEntry {
    lowered
        .companions
        .iter()
        .find(|relation| Some(relation.companion) == companion.source)
        .unwrap()
}

fn record_selection(
    lowered: &super::LoweredMirUnit<'_>,
) -> Result<
    Option<radix_kir_lower::device_program::training_facts::TrainingPlanFacts>,
    radix_kir_lower::device_program::training_facts::RecordSelection,
> {
    let mir = &lowered.validated;
    let names = radix_mir::names::MirNames::new(
        mir.program(),
        mir.validation().types.as_table(),
        &lowered.interner,
    );
    record_carried_training(
        names.entry_function().unwrap(),
        mir,
        &lowered.interner,
        &lowered.companions,
    )
}

/// Control for the repeated-call refusal: with one call, the second selection is complete and is
/// admitted next to the first companion's selection, each with its own step and carried leaves.
#[test]
fn record_carried_fold_admits_a_mapped_sibling_selection() {
    with_fixture(SIBLING_SOURCE, |lowered| {
        let facts = record_selection(&lowered)
            .expect("both selections are complete")
            .expect("record training");
        let path = |labels: &[&str]| {
            TrainingLeafPath(
                labels
                    .iter()
                    .map(|label| lowered.interner.lookup(label).unwrap())
                    .collect(),
            )
        };
        let other = named(&lowered, "other_backward");
        let relation = companion_relation(&lowered, other);
        let other_step = named(&lowered, "other_step").id;
        let loss = named(&lowered, "loss_backward");
        let loss_selection = radix_kir_lower::device_program::training_facts::RecordSelection {
            companion: loss.source.unwrap(),
            param: companion_relation(&lowered, loss).selected_inputs[0].param,
            slot: 0,
        };
        let other_selection = radix_kir_lower::device_program::training_facts::RecordSelection {
            companion: relation.companion,
            param: relation.selected_inputs[0].param,
            slot: 0,
        };
        assert_eq!(facts.record_selections, [loss_selection, other_selection]);
        let by_path = |carried: &[&str], update: &[&str]| {
            let mut rows = facts
                .trainable
                .iter()
                .filter(|row| row.carried_path == path(carried))
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 1, "one row for {carried:?}");
            let row = rows.remove(0);
            assert_eq!(row.update_path, path(update));
            assert_eq!(row.param_path, path(&[carried[1]]));
            assert_eq!(row.param_position, 0);
            assert_eq!(row.companion_input, Some((0, path(&[carried[1]]))));
            (row.step_function, row.selected_by)
        };
        assert_eq!(
            by_path(&["weights", "a"], &["left"]),
            (named(&lowered, "step").id, Some(loss_selection))
        );
        assert_eq!(
            by_path(&["weights", "b"], &["right"]),
            (named(&lowered, "step").id, Some(loss_selection))
        );
        assert_eq!(
            by_path(&["extra", "a"], &["left"]),
            (other_step, Some(other_selection))
        );
        assert_eq!(
            by_path(&["extra", "b"], &["right"]),
            (other_step, Some(other_selection))
        );
        assert_eq!(
            facts
                .gradients
                .iter()
                .map(|row| (
                    row.step_function,
                    row.gradient_position,
                    row.gradient_slot,
                    row.producer_path.clone(),
                    row.consumer_path.clone(),
                    row.companion,
                ))
                .collect::<Vec<_>>(),
            [
                (
                    named(&lowered, "step").id,
                    2,
                    0,
                    path(&["a"]),
                    path(&["x"]),
                    loss_selection.companion
                ),
                (
                    named(&lowered, "step").id,
                    2,
                    0,
                    path(&["b"]),
                    path(&["y"]),
                    loss_selection.companion
                ),
                (
                    other_step,
                    2,
                    0,
                    path(&["a"]),
                    path(&["x"]),
                    relation.companion
                ),
                (
                    other_step,
                    2,
                    0,
                    path(&["b"]),
                    path(&["y"]),
                    relation.companion
                ),
            ]
        );
        let rate = radix_mir::names::MirNames::new(
            lowered.validated.program(),
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        )
        .entry_function()
        .unwrap()
        .locals
        .iter()
        .find(|local| {
            local
                .name
                .is_some_and(|name| lowered.interner.resolve(name) == "rate")
        })
        .unwrap()
        .id;
        assert_eq!(
            facts
                .sources
                .iter()
                .map(|row| (row.step_function, row.source_position, row.entry_local))
                .collect::<Vec<_>>(),
            [(named(&lowered, "step").id, 1, rate), (other_step, 1, rate)]
        );
    });
}

/// A selected record companion called twice has no single gradient producer for its slot. The
/// second call is the only difference from the admitted control, so the refusal is the repeated
/// call's doing: the second selection is refused by name while the first companion's selection,
/// resolved before it, stays mapped.
#[test]
fn record_carried_fold_names_an_ambiguous_selection() {
    let source = SIBLING_SOURCE.replace("let _ other_gradients ← other[0]", REPEATED_CALL);
    with_fixture(&source, |lowered| {
        let other = named(&lowered, "other_backward");
        let relation = companion_relation(&lowered, other);
        let error = record_selection(&lowered)
            .expect_err("two calls leave the selected slot's producer ambiguous");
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

/// The second companion's selection keeps one of its two leaves: the next-state store copies
/// `extra.b` from the incoming state instead of a step result. That leaf has no step input,
/// parameter or update, so the selection is uncovered even though its sibling leaf and the first
/// companion's selection are fully mapped. The one replaced leaf is the only difference from the
/// admitted control, and the refusal names the partially covered selection and its slot.
#[test]
fn record_carried_fold_names_a_partially_covered_selection() {
    let source = SIBLING_SOURCE.replace(
        "extra = { a = other_next.left, b = other_next.right }",
        "extra = { a = other_next.left, b = state.extra.b }",
    );
    with_fixture(&source, |lowered| {
        let other = named(&lowered, "other_backward");
        let loss = named(&lowered, "loss_backward");
        let relation = companion_relation(&lowered, other);
        assert_eq!(relation.selected_inputs.len(), 1);
        assert_ne!(relation.companion, loss.source.unwrap());
        let error = record_selection(&lowered)
            .expect_err("a selected leaf without a replacement leaves its selection uncovered");
        assert_eq!(error.companion, relation.companion);
        assert_eq!(error.param, relation.selected_inputs[0].param);
        assert_eq!(error.slot, relation.selected_inputs[0].gradient_slot);
        let diagnostic = error.diagnostic();
        assert_eq!(diagnostic.code.as_deref(), Some("E1750"));
        for (name, value) in [
            ("companion", relation.companion.0.to_string()),
            ("parameter", relation.selected_inputs[0].param.0.to_string()),
            (
                "slot",
                relation.selected_inputs[0].gradient_slot.to_string(),
            ),
        ] {
            assert!(
                diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value),
                "E1750 names {name}"
            );
        }
    });
}

/// Both selections trace to the same step, but the second can trace both of its update
/// paths to one tensor producer. Refuse that selection, not the first one's valid outputs.
#[test]
fn record_carried_fold_names_the_unresolved_update_slot() {
    let source = SIBLING_SOURCE
        .replace("main {", r#"
fn combined_step(record<a: tf32[2], b: tf32[2]> weights, record<a: tf32[2], b: tf32[2]> extra, f32 rate, record<a: tf32[2], b: tf32[2]> gradients, record<a: tf32[2], b: tf32[2]> other_gradients) → record<out_a: tf32[2], out_b: tf32[2], out_c: tf32[2], out_d: tf32[2]> {
    let tf32[2] a ← weights.a - gradients.a * rate
    let tf32[2] b ← weights.b - gradients.b * rate
    let tf32[2] c ← extra.a - other_gradients.a * rate
    let tf32[2] d ← extra.b - other_gradients.b * rate
    let tf32[2] shared ← c + d
    return { out_a = a, out_b = b, out_c = shared, out_d = d }
}

main {"#)
        .replace("step(state.weights, rate, { x = gradients.a, y = gradients.b })", "combined_step(state.weights, state.extra, rate, gradients, other_gradients)")
        .replace("        let _ other_next ← other_step(state.extra, rate, { x = other_gradients.a, y = other_gradients.b })\n", "")
        .replace("other_next.left, b = other_next.right", "next.out_c, b = next.out_d")
        .replace("next.left, b = next.right", "next.out_a, b = next.out_b");
    for (source, should_resolve) in [
        (source.clone(), true),
        (source.replace("out_d = d", "out_d = shared"), false),
    ] {
        with_fixture(&source, |lowered| {
            let facts = record_selection(lowered)
                .expect("logical endpoints trace")
                .unwrap();
            assert_eq!(facts.record_selections.len(), 2);
            let translated = facts.device_facts(lowered.validated.program()).unwrap();
            let program = build_device_program_with_emissions(
                &lowered.validated,
                &lowered.interner,
                &lowered.companions,
                Some(&translated),
                training_lifetime(Some(&translated)),
                &lowered.device_function_metadata,
                &DeviceProgramBuildOptions::default(),
                None,
            );
            if should_resolve {
                program.expect("distinct physical updates for both slots");
            } else {
                let error = match program {
                    Err(error) => error,
                    Ok(_) => panic!("the unavailable update resource must refuse its slot"),
                };
                let radix_kir_lower::device_program::DeviceProgramBuildError::UnresolvedRecordSelection { selection } = error else {
                    panic!("expected a named record selection, got {error:?}");
                };
                let other = companion_relation(lowered, named(lowered, "other_backward"));
                let selected = &other.selected_inputs[0];
                let diagnostic = selection.diagnostic();
                assert_eq!(diagnostic.code.as_deref(), Some("E1750"));
                for (name, value) in [
                    ("companion", other.companion.0.to_string()),
                    ("parameter", selected.param.0.to_string()),
                    ("slot", selected.gradient_slot.to_string()),
                ] {
                    assert!(
                        diagnostic
                            .args
                            .iter()
                            .any(|arg| arg.name == name && arg.value == value),
                        "E1750 names {name} of the second selection: {diagnostic:?}"
                    );
                }
            }
        });
    }
}

/// One entry holding both the carried record fold and a plain tensor training loop. The record
/// route still recognizes the fold beside the second identity: admitting the record alone would
/// select a repeating program without the tensor loop's parameter and gradient links, so the
/// tensor identity must stay visible to admission next to the complete record rows.
#[test]
fn record_carried_fold_beside_tensor_loop_keeps_both_identities_visible() {
    let source = SOURCE
        .replace(
            "fn step(",
            r#"@ radix { lane = "air" }
@ radix backward "tensor_loss_backward"
@ public
kernel tensor_loss<size M, size K, size N>(tensor<f32, [M, K]> x, tensor<f32, [K, N]> w, tensor<f32, [M, N]> c) → f32 {
    let _ product ← x ⋅ w
    let _ shifted ← product + c
    return shifted.mean()
}

fn step("#,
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
    let signed steps ← scales.length()
    for exclusive steps let s {
        let f32 sx ← scales[s]
        let f32 sy ← rates[s]
        let _ gradients ← tensor_loss_backward(x, w, c, null, 1.0)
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
    let dir = crate::test_support::test_temp_dir("mixed-record-tensor-device-document");
    let entry = dir.as_ref().join("main.fab");
    std::fs::write(&entry, &source).unwrap();
    let diagnostics = faber_cli::package::kir_document::emit_documents(
        &faber_cli::package::product_locale_base(),
        &entry,
        "cranelift",
    )
    .expect_err("mixed record and tensor training must be refused");
    assert!(
        diagnostics.iter().any(|diagnostic| diagnostic
            .args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == "mixed_record_tensor_training" })),
        "{diagnostics:?}"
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

#[test]
fn record_carried_fold_nested_selected_leaves() {
    let source = SOURCE
        .replace(
            "record<a: tf32[2], b: tf32[2]>",
            "record<inner: record<a: tf32[2], b: tf32[2]>>",
        )
        .replace("weights.a", "weights.inner.a")
        .replace("weights.b", "weights.inner.b")
        .replace("{ a = a, b = b }", "{ inner = { a = a, b = b } }")
        .replace("gradients.a", "gradients.inner.a")
        .replace("gradients.b", "gradients.inner.b")
        .replace(
            "weights = { a = next.left, b = next.right }",
            "weights = { inner = { a = next.left, b = next.right } }",
        );
    with_fixture(&source, |lowered| {
        let mir = &lowered.validated;
        let names = radix_mir::names::MirNames::new(
            mir.program(),
            mir.validation().types.as_table(),
            &lowered.interner,
        );
        let facts = record_carried_training(
            names.entry_function().unwrap(),
            mir,
            &lowered.interner,
            &lowered.companions,
        )
        .expect("nested selection is provable")
        .expect("record training");
        let path = |labels: &[&str]| {
            TrainingLeafPath(
                labels
                    .iter()
                    .map(|label| lowered.interner.lookup(label).unwrap())
                    .collect(),
            )
        };
        assert_eq!(
            facts
                .trainable
                .iter()
                .map(|row| row.param_path.clone())
                .collect::<Vec<_>>(),
            [path(&["inner", "a"]), path(&["inner", "b"])]
        );
        assert_eq!(
            facts
                .gradients
                .iter()
                .map(|row| row.producer_path.clone())
                .collect::<Vec<_>>(),
            [path(&["inner", "a"]), path(&["inner", "b"])]
        );
    });
}

#[test]
fn explicit_record_plan_is_checked_against_companion_abi() {
    use radix_mir::device::MirCompanionMap;
    use radix_types::companion_abi::gradient_plan;
    use radix_types::record_projection::RecordLeafSchema;

    with_fixture(SOURCE, |lowered| {
        let mir = &lowered.validated;
        let types = mir.validation().types.as_table();
        let names = radix_mir::names::MirNames::new(mir.program(), types, &lowered.interner);
        let entry = names.entry_function().unwrap();
        let mut relation = lowered.companions.iter().next().unwrap().clone();
        let input = &relation.selected_inputs[0];
        let schema =
            RecordLeafSchema::extract(input.param, input.ty, types, &lowered.interner).unwrap();
        let full = schema.select(&[vec![]], types).unwrap();
        let full_plan = gradient_plan(&full, types).unwrap();
        let run = |relation| {
            let mut companions = MirCompanionMap::default();
            companions.insert(relation);
            record_carried_training(entry, mir, &lowered.interner, &companions)
        };
        relation.selected_inputs[0].gradient_plan = Some(full_plan.clone());
        assert_eq!(run(relation.clone()).unwrap().unwrap().trainable.len(), 2);

        // The generated companion returns both gradients: it cannot be paired with a
        // frozen-leaf plan unless its ABI has also been generated for that plan.
        let a = lowered.interner.lookup("a").unwrap();
        let subset = schema.select(&[vec![a]], types).unwrap();
        let partial_plan = gradient_plan(&subset, types).unwrap();
        assert_eq!(partial_plan.frozen.len(), 1);
        relation.selected_inputs[0].gradient_plan = Some(partial_plan);
        assert!(run(relation.clone()).is_err());

        // A forged classification must not silently select or freeze a leaf.
        let mut forged = full_plan;
        forged.frozen.push(vec![a]);
        relation.selected_inputs[0].gradient_plan = Some(forged);
        assert!(run(relation).is_err());
    });
}

#[test]
fn partial_record_plan_forwards_frozen_leaf() {
    use radix_mir::{MirTypeTable, ValidatedMir, device::MirCompanionMap};
    use radix_module::air::{
        AirBinding, AirBlock, AirExpr, AirFieldKey, AirFunction, AirFunctionId, AirNameAllocator,
        AirOriginRole, AirParam, AirProgram, AirTensorOp, AirToMirContext, AirValueId,
        reverse_ad::transform_reverse_ad_selected, to_mir_program,
    };
    use radix_types::{companion_abi::gradient_plan, record_projection::RecordLeafSchema};

    for (via_step, changed) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut source = SOURCE
            .replace("record<x: tf32[2], y: tf32[2]>", "record<x: tf32[2]>")
            .replace("    let tf32[2] b ← weights.b - gradients.y * rate\n", "")
            .replace(
                "return { left = a, right = b }",
                "return { left = a, right = weights.b }",
            )
            .replace(
                "{ x = gradients.a, y = gradients.b }",
                "{ x = gradients.a }",
            );
        if !via_step {
            source = source.replace("b = next.right", "b = state.weights.b");
        }
        if changed {
            source = if via_step {
                source.replace(
                    "return { left = a, right = weights.b }",
                    "return { left = a, right = weights.a }",
                )
            } else {
                source.replace("b = state.weights.b", "b = state.weights.a")
            };
        }
        with_fixture(&source, |lowered| {
            let old = &lowered.validated;
            let mut types = old.validation().types.as_table().clone();
            let mut relation = lowered.companions.iter().next().unwrap().clone();
            let input = &relation.selected_inputs[0];
            let a = lowered.interner.lookup("a").unwrap();
            let b = lowered.interner.lookup("b").unwrap();
            let schema =
                RecordLeafSchema::extract(input.param, input.ty, &types, &lowered.interner)
                    .unwrap();
            let projection = schema.select(&[vec![a]], &types).unwrap();
            let plan = gradient_plan(&projection, &types).unwrap();
            assert_eq!(plan.selected, vec![vec![a]]);
            assert_eq!(plan.frozen, vec![vec![b]]);
            let gradient = schema.gradient_type(&projection, &mut types).unwrap();
            types.tuple(vec![gradient]);
            let original = old
                .program()
                .functions
                .iter()
                .find(|f| f.source == Some(relation.companion))
                .unwrap();
            let span = original.span;
            let primal = AirFunction {
                id: AirFunctionId(0),
                source: relation.primal,
                name: original.name.unwrap(),
                params: vec![AirParam {
                    value: AirValueId(0),
                    source: input.param,
                    name: None,
                    ty: input.ty,
                    mode: radix_hir::HirParamMode::Owned,
                    span,
                }],
                body: AirBlock::new(
                    vec![
                        AirBinding {
                            value: AirValueId(1),
                            expr: AirExpr::Field {
                                object: AirValueId(0),
                                field: AirFieldKey::Name(a),
                            },
                            ty: projection.leaves()[0].ty,
                            span,
                            role: AirOriginRole::Primal,
                        },
                        AirBinding {
                            value: AirValueId(2),
                            expr: AirExpr::TensorOp {
                                op: AirTensorOp::Sum,
                                args: vec![AirValueId(1)],
                            },
                            ty: original.params[2].ty.semantic_id(),
                            span,
                            role: AirOriginRole::Primal,
                        },
                    ],
                    Some(AirValueId(2)),
                    span,
                ),
                return_ty: original.params[2].ty.semantic_id(),
                span,
                device: false,
                role: AirOriginRole::Primal,
            };
            let generated = transform_reverse_ad_selected(
                &primal,
                &mut AirNameAllocator::new(),
                &types,
                &Default::default(),
                relation.companion,
                original.name.unwrap(),
                &Default::default(),
                &Default::default(),
                &projection,
            )
            .expect("generate partial companion");
            let mut companion = to_mir_program(
                &AirProgram {
                    functions: vec![generated],
                },
                &AirToMirContext::with_interner_and_types(&lowered.interner, &types),
            )
            .unwrap()
            .functions
            .remove(0);
            companion.id = original.id;
            let mut program = old.program().clone();
            *program
                .functions
                .iter_mut()
                .find(|f| f.id == original.id)
                .unwrap() = companion.clone();
            // The source call is typed against the full generated ABI. Retype the
            // corresponding tuple and slot temporaries for the selected ABI.
            let entry = program.functions.iter_mut().find(|f| f.blocks.iter().flat_map(|b| &b.statements).any(|s| matches!(&s.kind, radix_mir::MirStatementKind::Call { callee: radix_mir::MirCallee::Function(id), .. } if *id == original.id))).unwrap();
            let destination = entry
                .blocks
                .iter()
                .flat_map(|b| &b.statements)
                .find_map(|s| match &s.kind {
                    radix_mir::MirStatementKind::Call {
                        callee: radix_mir::MirCallee::Function(id),
                        destination:
                            Some(radix_mir::MirPlace {
                                base: radix_mir::MirPlaceBase::Temp(temp),
                                projections,
                            }),
                        ..
                    } if *id == original.id && projections.is_empty() => Some(*temp),
                    _ => None,
                })
                .unwrap();
            let old_tuple = entry.temps.iter().find(|t| t.id == destination).unwrap().ty;
            let old_slot = match old.validation().types.get(old_tuple.semantic_id()) {
                radix_types::Type::Tuple(slots) => slots[0],
                _ => unreachable!(),
            };
            for local in &mut entry.locals {
                if local.ty == old_tuple {
                    local.ty = companion.return_ty;
                } else if local.ty.semantic_id() == old_slot {
                    local.ty = radix_mir::MirType::semantic(gradient);
                }
            }
            for temp in &mut entry.temps {
                if temp.ty == old_tuple {
                    temp.ty = companion.return_ty;
                } else if temp.ty.semantic_id() == old_slot {
                    temp.ty = radix_mir::MirType::semantic(gradient);
                }
            }
            for block in &mut entry.blocks {
                for statement in &mut block.statements {
                    if let radix_mir::MirStatementKind::Assign { value, .. } = &mut statement.kind {
                        if value.ty == old_tuple {
                            value.ty = companion.return_ty;
                        } else if value.ty.semantic_id() == old_slot {
                            value.ty = radix_mir::MirType::semantic(gradient);
                        }
                    }
                }
            }
            let mut context = old.validation().clone();
            context.types = MirTypeTable::Owned(std::rc::Rc::new(types));
            if let Some(signature) = context.functions.get_mut(&relation.companion) {
                signature.return_ty = companion.return_ty;
            }
            let mir = ValidatedMir::new(program, context).expect("partial companion MIR validates");
            relation.selected_inputs[0].gradient_plan = Some(plan);
            let mut companions = MirCompanionMap::default();
            companions.insert(relation);
            let names = radix_mir::names::MirNames::new(
                mir.program(),
                mir.validation().types.as_table(),
                &lowered.interner,
            );
            let result = record_carried_training(
                names.entry_function().unwrap(),
                &mir,
                &lowered.interner,
                &companions,
            );
            if changed {
                assert!(result.is_err(), "changing the frozen leaf must be refused");
                return;
            }
            let facts = result.expect("frozen forwarding is proven").unwrap();
            let path = |labels: &[&str]| {
                TrainingLeafPath(
                    labels
                        .iter()
                        .map(|label| lowered.interner.lookup(label).unwrap())
                        .collect(),
                )
            };
            assert_eq!(
                facts
                    .trainable
                    .iter()
                    .map(|row| row.param_path.clone())
                    .collect::<Vec<_>>(),
                [path(&["a"])]
            );
            assert_eq!(
                facts
                    .gradients
                    .iter()
                    .map(|row| row.producer_path.clone())
                    .collect::<Vec<_>>(),
                [path(&["a"])]
            );
            let device = facts.device_facts(mir.program()).unwrap();
            assert_eq!(device.persistent_buffers.len(), 1);
            assert!(
                device
                    .persistent_buffers
                    .iter()
                    .all(|(_, _, p)| *p == path(&["a"]))
            );
            let (program, _, emissions) = build_device_program_with_emissions(
                &mir,
                &lowered.interner,
                &companions,
                Some(&device),
                training_lifetime(Some(&device)),
                &lowered.device_function_metadata,
                &DeviceProgramBuildOptions::default(),
                None,
            )
            .expect("partial selection device program");
            assert!(program.kernels.len() >= 2);
            let buffers = program.buffer_registry();
            assert_eq!(
                buffers
                    .buffers
                    .iter()
                    .filter(|buffer| buffer.identity.name == "a")
                    .count(),
                1
            );
            assert!(
                buffers
                    .buffers
                    .iter()
                    .all(|buffer| buffer.identity.name != "b")
            );
            assert!(
                emissions
                    .iter()
                    .all(
                        |emission| emission.signature.resources().all(|resource| resource
                            .source_local
                            .is_none_or(|local| emission
                                .function
                                .locals
                                .iter()
                                .find(|decl| decl.id == local)
                                .is_none_or(|decl| decl.name != Some(b))))
                    )
            );
        });
    }
}
