//! TypeScript spellings of the shared Faber trap contract (the
//! `contract::trap` cross-route contract): the `__faberRaise` helper every
//! Faber-raised throw spells and the abort-class selector the explicit abort
//! raisers and the entry catches share.
//!
//! The class values, the fault-code rows and the two line prefixes are read
//! from `radix-runtime-contract` at generation time; nothing here copies
//! them. The raise shape is the same tagged `Error` the runtime package's
//! `raise` produces (`__faberTrap`, `__faberClass`, `__faberAbortLine`), and
//! `__faberAbortClass(text)` mirrors `trap::abort_exit_class`: only a
//! registered fault code before the first Unicode whitespace selects that
//! code's class; a lone code, like any other reason, is the ProgramLogic
//! class.

use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{self, ABORT_LINE_PREFIX, TRAP_LINE_PREFIX, TrapKind};

/// The trap line prefix, as the generated entry catch prints it.
pub(crate) const TRAP_PREFIX: &str = TRAP_LINE_PREFIX;

/// The abort line prefix, as the generated entry catch prints it.
pub(crate) const ABORT_PREFIX: &str = ABORT_LINE_PREFIX;

/// The ProgramLogic class as a generated literal: the fallback of
/// `__faberAbortClassTable` and of the selector itself.
fn program_logic_class() -> u8 {
    trap::exit_class(TrapKind::ProgramLogic)
}

/// The trap and abort helpers (`contract::trap`), emitted into the header
/// when the body spells `__faberRaise(` or `__faberAbortClass(`.
///
/// `__faberRaise(text, cls, abort)` builds the one tagged `Error` shape the
/// raisers throw and the entry catch reads: `__faberTrap` marks it a Faber trap,
/// `__faberClass` carries the contract exit class and `__faberAbortLine`
/// picks the abort wording over the trap wording. `__faberAbortClass(text)`
/// is the generated `trap::abort_exit_class`: the first whitespace-delimited
/// word selects a registered fault code's class from the table, everything
/// else is ProgramLogic. The whitespace set is the Unicode `White_Space`
/// code points `char::is_whitespace` accepts up to U+3000, the largest one.
/// The table is a `Map`, not an object literal, so a reason that happens to
/// spell an `Object.prototype` member (`constructor`, `toString`) is no fault
/// code and takes the fallback class instead of yielding a function whose
/// assignment to the exit status would throw a native `TypeError`.
pub(crate) fn trap_helpers() -> String {
    let mut helpers = String::from(
        r#"function __faberRaise(text: string, cls: number, abort: boolean): Error {
  return globalThis.Object.assign(new globalThis.Error(text), { __faberTrap: true, __faberClass: cls, __faberAbortLine: abort });
}
const __faberAbortClassTable: Map<string, number> = new globalThis.Map([
"#,
    );
    for fault in FAULT_CODES {
        let Some(kind) = trap::fault_code_kind(fault.code) else {
            continue;
        };
        helpers.push_str(&format!(
            "  [\"{}\", {}],\n",
            fault.code,
            trap::exit_class(kind)
        ));
    }
    helpers.push_str("]);\nconst __faberWhitespace: Set<number> = new globalThis.Set([");
    let whitespace = (0..=0x3000u32)
        .filter(|value| char::from_u32(*value).is_some_and(char::is_whitespace))
        .map(|value| value.to_string())
        .collect::<Vec<_>>();
    helpers.push_str(&whitespace.join(", "));
    helpers.push_str(&format!(
        r#"]);
function __faberAbortClass(text: string): number {{
  let code = "";
  for (const ch of text) {{
    if (__faberWhitespace.has(ch.codePointAt(0) as number)) {{
      return __faberAbortClassTable.get(code) ?? {};
    }}
    code += ch;
  }}
  return {};
}}
"#,
        program_logic_class(),
        program_logic_class(),
    ));
    helpers
}

#[cfg(test)]
#[path = "trap_test.rs"]
mod tests;
