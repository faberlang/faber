//! Compiled CPU checks of the elementary math reference cases.
use super::{
    AttemptVerdict, Config, Path, Target, fs, run_cpu_jit_case, test_mir_seams,
    with_interpreted_lowered_package_mir,
};

fn check_reference_case(group: &str, name: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/method")
        .join(group);
    let entry = root.join(format!("{name}.fab"));
    let source = fs::read_to_string(&entry).unwrap();
    let expected = source.split_once("+++ text stdout\n").unwrap().1.trim();
    with_interpreted_lowered_package_mir(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_mir_seams(),
        |lowered| {
            let main = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|f| {
                    f.name.is_none()
                        && f.source.is_none()
                        && f.shader_stage.is_none()
                        && f.params.is_empty()
                })
                .expect("entry main");
            let attempt = run_cpu_jit_case(&root, lowered, main.id);
            assert!(
                matches!(attempt.verdict, AttemptVerdict::Completed),
                "{name}: {:?}, stderr {:?}",
                attempt.verdict,
                attempt.stderr
            );
            assert_eq!(attempt.stdout.join("\n"), expected, "{name}: stdout");
        },
    )
    .unwrap_or_else(|errors| panic!("{name}: {errors:?}"));
}

#[test]
fn elementary_math_fractus_elementary_cpu_jit() {
    check_reference_case("fractus-math", "fractus-elementary");
}

#[test]
fn elementary_math_fractus_hypot_cpu_jit() {
    check_reference_case("fractus-math", "fractus-hypot");
}

#[test]
fn elementary_math_elementary_elementwise_cpu_jit() {
    check_reference_case("tensor", "elementary-elementwise");
}

#[test]
fn elementary_math_hypot_elementwise_cpu_jit() {
    check_reference_case("tensor", "hypot-elementwise");
}
