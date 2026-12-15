//! Check the standalone Rust runtime against the compiler's fault contract.

#![cfg(feature = "private-tests")]

#[cfg(feature = "private-tests")]
#[allow(dead_code)]
#[path = "../../../runtime/rust/src/contract/trap.rs"]
mod runtime_contract;
mod contract {
    pub(crate) use super::runtime_contract as trap;
}
#[cfg(feature = "private-tests")]
#[allow(dead_code)]
#[path = "../../../runtime/rust/src/trap.rs"]
mod runtime_trap;
#[cfg(feature = "private-tests")]
#[allow(dead_code)]
#[path = "../../../runtime/rust/src/stdout.rs"]
mod stdout;

#[test]
fn conversion_traps_match_contract_for_canonical_and_rendered_labels() {
    use radix_runtime_contract::trap::{Trap as ContractTrap, text};
    use runtime_trap::Trap;

    let labels: Vec<_> = text::CALLER_LABELS
        .iter()
        .copied()
        .chain(["genus", "unknown", "integer", "float", "character"])
        .collect();
    for &from in &labels {
        for &to in &labels {
            for (variant, trap) in [
                ("Failed", Trap::Conversion(from, to)),
                ("OutOfRange", Trap::OutOfRange(from, to)),
            ] {
                let expected = ContractTrap::carrier_text("ConversioFault", variant, from, to)
                    .expect("registered conversion identity");
                assert_eq!(trap.to_string(), expected, "{variant}: {from} -> {to}");
                assert_eq!(trap.fault_identity(), Some(("ConversioFault", variant)));
                assert_eq!(
                    trap.line(),
                    format!("error[{}]: {expected}", trap.fault_code().unwrap())
                );
            }
        }
    }
}
