//! Keep self-hosted emitter console-provider checks compatible with both aliases.
#[test]
fn self_hosted_emitters_accept_both_console_spellings() {
    for (source, expected) in [
        (include_str!("../../../emitters/basic/src/emitter.fab"), 1),
        (include_str!("../../../emitters/blood/src/output.fab"), 1),
        (include_str!("../../../emitters/pascal/src/program.fab"), 1),
        (include_str!("../../../emitters/wasm/src/units.fab"), 4),
    ] {
        let lines: Vec<_> = source
            .lines()
            .filter(|line| line.contains("\"faber:console\""))
            .collect();
        assert_eq!(lines.len(), expected);
        for line in lines {
            assert!(line.contains("\"norma:console\""), "{line}");
            assert!(
                line.contains(" or ")
                    || (line.contains("≢") && line.contains(" and "))
                    || line.contains("str_is") && line.contains(" and "),
                "{line}"
            );
        }
    }
}
