use super::{TRY_BANG_HELPER, trap_helpers};
use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{self, TrapKind};
use std::collections::{HashMap, HashSet};

#[test]
fn generated_swift_abort_tables_match_the_shared_abort_contract() {
    let generated = trap_helpers();
    assert!(
        generated.contains("private let faberAbortClassTable: [String: Int32] = [\n"),
        "generated Swift must use a String-to-Int32 abort class table"
    );
    assert!(generated.contains("for scalar in message.unicodeScalars {"));
    assert!(generated.contains("exit(faberAbortClass(message))"));
    let fallback = trap::exit_class(TrapKind::ProgramLogic);
    assert!(generated.contains(&format!("faberAbortClassTable[code] ?? {fallback}")));
    assert!(generated.contains(&format!("    return {fallback}\n}}")));

    let table_text = generated
        .split_once("private let faberAbortClassTable: [String: Int32] = [\n")
        .expect("generated abort class table")
        .1
        .split_once("]\nprivate let faberWhitespace")
        .expect("end of generated abort class table")
        .0;
    let table: HashMap<String, u8> = table_text
        .lines()
        .map(|line| {
            let (code, class) = line
                .trim()
                .trim_end_matches(',')
                .split_once(": ")
                .expect("table row key and class");
            (
                code.trim_matches('"').to_owned(),
                class.parse().expect("Int32 class literal"),
            )
        })
        .collect();

    let whitespace_text = generated
        .split_once("private let faberWhitespace: Set<UInt32> = [\n    ")
        .expect("generated whitespace set")
        .1
        .split_once("\n]\nprivate func faberAbortClass")
        .expect("end of generated whitespace set")
        .0;
    let whitespace: HashSet<u32> = whitespace_text
        .split(", ")
        .map(|scalar| {
            u32::from_str_radix(scalar.strip_prefix("0x").expect("hex scalar literal"), 16)
                .expect("valid scalar literal")
        })
        .collect();
    let expected_whitespace: HashSet<u32> = (0..=0x3000)
        .filter(|value| char::from_u32(*value).is_some_and(char::is_whitespace))
        .collect();
    assert_eq!(whitespace, expected_whitespace);

    let expected_table: HashMap<String, u8> = FAULT_CODES
        .iter()
        .filter_map(|fault| {
            trap::fault_code_kind(fault.code)
                .map(|kind| (fault.code.to_owned(), trap::exit_class(kind)))
        })
        .collect();
    assert_eq!(table, expected_table);

    for fault in FAULT_CODES {
        for reason in [
            fault.code.to_owned(),
            format!("{} x", fault.code),
            format!("{}\u{1c}x", fault.code),
        ] {
            let generated_class = generated_abort_class(&reason, &table, &whitespace);
            assert_eq!(
                generated_class,
                trap::abort_exit_class(&reason),
                "generated Swift selector disagrees for {reason:?}"
            );
        }
    }
}

fn generated_abort_class(
    reason: &str,
    table: &HashMap<String, u8>,
    whitespace: &HashSet<u32>,
) -> u8 {
    let mut code = String::new();
    for scalar in reason.chars() {
        if whitespace.contains(&(scalar as u32)) {
            return table
                .get(&code)
                .copied()
                .unwrap_or_else(|| trap::exit_class(TrapKind::ProgramLogic));
        }
        code.push(scalar);
    }
    trap::exit_class(TrapKind::ProgramLogic)
}

#[test]
fn unhandled_failable_calls_report_error_not_abort() {
    assert!(TRY_BANG_HELPER.contains("faberFail(FaberRuntimeError.message(from: error), 70)"));
    assert!(!TRY_BANG_HELPER.contains("faberAbort("));
    assert!(trap_helpers().contains("fputs(\"error: \\(message)\\n\", stderr)"));
}
