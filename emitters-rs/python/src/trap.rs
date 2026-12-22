//! Python exception helpers for the shared trap exit contract.

use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{
    self, ABORT_LINE_PREFIX, TRAP_LINE_PREFIX, TrapKind, fault_code_kind,
};

/// The exit class of a Faber-raised program-logic trap, the class every
/// generated `raise FaberTrap(msg, <class>)` site names.
#[must_use]
pub(crate) fn program_logic_class() -> u8 {
    trap::exit_class(TrapKind::ProgramLogic)
}

/// The exit class of a failed conversion: what `_faber_conv_trap` raises.
#[must_use]
pub(crate) fn conversion_class() -> u8 {
    trap::exit_class(TrapKind::Conversion)
}

/// Emit the Python trap carrier and the fault-code classifier from the runtime contract.
#[must_use]
pub fn write_trap_helpers() -> String {
    let mut source = String::from(
        "class FaberTrap(Exception):\n    def __init__(self, text, cls, abort=False):\n        super().__init__(text)\n        self.text = text\n        self.cls = cls\n        self.abort = abort\n\n",
    );
    source.push_str("_FABER_ABORT_CLASS = {\n");
    for (code, class) in abort_class_rows() {
        source.push_str(&format!("    {code:?}: {class},\n"));
    }
    source.push_str("}\n");
    let whitespace: Vec<u32> = (0..=0x3000)
        .filter(|value| char::from_u32(*value).is_some_and(char::is_whitespace))
        .collect();
    source.push_str(&format!(
        "_FABER_WS = frozenset(chr(cp) for cp in {whitespace:?})\n\n"
    ));
    source.push_str("def _faber_abort_class(r):\n");
    source.push_str("    for code, cls in _FABER_ABORT_CLASS.items():\n");
    source.push_str(
        "        if r.startswith(code) and len(r) > len(code) and r[len(code)] in _FABER_WS:\n",
    );
    source.push_str("            return cls\n");
    source.push_str(&format!(
        "    return {}\n\n",
        trap::exit_class(TrapKind::ProgramLogic)
    ));
    source.push_str(&format!("_FABER_TRAP_PREFIX = {:?}\n", TRAP_LINE_PREFIX));
    source.push_str(&format!("_FABER_ABORT_PREFIX = {:?}\n", ABORT_LINE_PREFIX));
    // A conversion with no `⊥` default outside a recovering surface (`cape`,
    // a failable body) raises the conversion class instead of leaking
    // `FaberError`; the runner exits the same failure with this class.
    source.push_str(&format!(
        "def _faber_conv_trap(f):\n    try:\n        return f()\n    except FaberError as e:\n        raise FaberTrap(str(e.value), {})\n\n",
        conversion_class()
    ));
    source
}

fn abort_class_rows() -> Vec<(&'static str, u8)> {
    FAULT_CODES
        .iter()
        .filter_map(|fault| {
            fault_code_kind(fault.code).map(|kind| (fault.code, trap::exit_class(kind)))
        })
        .collect()
}
