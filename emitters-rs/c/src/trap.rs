//! C spellings for the shared Faber trap contract.
//!
//! The class values are always read from `radix-runtime-contract`; this module
//! only renders those values into generated C. Runtime abort reasons that carry
//! a registered fault code use a generated selector built from the same registry.

use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{self, TrapKind};

/// C call spelling for a Faber-raised trap with the runner's shared class.
pub(crate) fn c_trap(reason: &str, kind: TrapKind) -> String {
    format!("faber_trap_class({reason}, {})", trap::exit_class(kind))
}

/// C call spelling for a literal Faber-raised trap.
pub(crate) fn c_trap_lit(reason: &str, kind: TrapKind) -> String {
    c_trap(&format!("{reason:?}"), kind)
}

/// C call spelling for an explicit abort with a statically known failure kind.
pub(crate) fn c_abort(reason: &str, kind: TrapKind) -> String {
    format!("faber_abort_class({reason}, {})", trap::exit_class(kind))
}

/// C call spelling for a literal explicit abort.
pub(crate) fn c_abort_lit(reason: &str, kind: TrapKind) -> String {
    c_abort(&format!("{reason:?}"), kind)
}

/// Emit the shared `faber_abort_exit_class` selector and only the dynamic
/// `abort`/`trap` entrypoints actually referenced by the generated C unit.
///
/// The selected classes come from `TRAP_TABLE` via `fault_code_kind` and
/// `exit_class`, not a C-side copy of the class mapping. Like the runner, only
/// a registered first word followed by an ASCII space selects a coded class;
/// every other reason is an ordinary program-logic abort.
pub(crate) fn dynamic_class_selector(need_abort: bool, need_trap: bool) -> String {
    let mut out = String::from("static inline int faber_abort_exit_class(const char *reason) {\n");
    for fault in FAULT_CODES {
        let Some(kind) = trap::fault_code_kind(fault.code) else {
            continue;
        };
        out.push_str(&format!(
            "    if (strncmp(reason, \"{}\", {}) == 0 && reason[{}] == ' ') return {};\n",
            fault.code,
            fault.code.len(),
            fault.code.len(),
            trap::exit_class(kind),
        ));
    }
    out.push_str(&format!(
        "    return {};\n",
        trap::exit_class(TrapKind::ProgramLogic)
    ));
    out.push_str("}\n");
    if need_abort {
        out.push_str(
            "static inline _Noreturn void faber_abort_dynamic(const char *reason) {\n    faber_abort_class(reason, faber_abort_exit_class(reason));\n}\n",
        );
    }
    if need_trap {
        out.push_str(
            "static inline _Noreturn void faber_trap_dynamic(const char *reason) {\n    faber_trap_class(reason, faber_abort_exit_class(reason));\n}\n",
        );
    }
    out
}

#[cfg(all(test, feature = "private-tests"))]
#[path = "trap_test.rs"]
mod tests;
