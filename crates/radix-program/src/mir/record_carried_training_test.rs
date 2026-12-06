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
