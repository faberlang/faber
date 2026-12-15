#![cfg(feature = "mir-clif")]

#[test]
fn corpus_route_signed_width_replies_execute() {
    use radix::module::codegen::Target;
    use radix::module::driver::Config;

    let case = include_str!(
        "fixtures/route-signed-width/a-prelaunch-throw-in-a-launched-kernel-is-the-handlers-error/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let neighbors =
        include_str!("fixtures/route-signed-width/signed-width-reply-materialization/main.fab");
    let helpers = neighbors
        .split_once("# helper-begin\n")
        .unwrap()
        .1
        .split_once("\n# helper-end")
        .unwrap()
        .0;
    let source = format!("+++ toml\nlocale = \"la\"\n\n+++ faber\n{source}\n{helpers}");
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, &source).expect("write route signed width case");
    let config = Config::default()
        .with_latin_locale()
        .with_dev_locale_root()
        .with_target(Target::MirClif);
    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        let program = lowered.validated.program();
        let entry = radix_mir::MirNames::new(
            program,
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        )
        .explicit_entry_function()
        .map(|function| function.id);
        let lowerability = radix_mir_clif::capability::classify_clif_reachable(
            &lowered.validated,
            entry,
            &lowered.interner,
            None,
        );
        assert!(
            matches!(lowerability, radix_types::vocabulary::Lowerability::Capable),
            "corpus route must be CLIF-capable: {lowerability:?}"
        );
        radix_mir_clif::emit_object(&lowered.validated, &lowered.interner)
            .expect("corpus route emits a CLIF object");
        let names = radix_mir::MirNames::new(
            program,
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        for (name, expected_int, expected_text) in [
            ("probatio_bene", Some(2), None),
            ("probatio_recupera", Some(-1), None),
            ("probatio_error", None, Some("praerequitur")),
            ("probatio_i8_min", Some(-128), None),
            ("probatio_i8_max", Some(127), None),
            ("probatio_i8_large", Some(-7), None),
            ("probatio_i8_small", Some(-7), None),
        ] {
            let function = program
                .functions
                .iter()
                .find(|f| names.function(f) == name)
                .expect(name);
            let image = radix_mir_clif::emit_jit_value(
                &lowered.validated,
                &lowered.interner,
                &faber_rt_clif::runtime_symbols(),
                function.id,
            )
            .expect("CLIF JIT");
            // The image uses the matching runtime's symbols and remains alive through the run;
            // text handles are read before the arena is released.
            unsafe {
                faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                    let mut cell = [0_i64; 2];
                    assert_eq!((image.value_entry())(arena, cell.as_mut_ptr()), 0);
                    if let Some(expected) = expected_int {
                        assert_eq!(cell[0], radix_mir_clif::abi::TAG_INT, "{name}");
                        assert_eq!(cell[1], expected, "{name}");
                    }
                    if let Some(expected) = expected_text {
                        assert_eq!(cell[0], radix_mir_clif::abi::TAG_TEXT, "{name}");
                        assert_eq!(
                            faber_rt_clif::text_string(cell[1] as *const u8),
                            expected,
                            "{name}"
                        );
                    }
                })
            };
        }
    })
    .unwrap_or_else(|errors| panic!("corpus route failed MIR validation: {errors:?}"));
}
