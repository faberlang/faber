//! Process-wide registration of the CLIF runtime a compiler build links.
//!
//! The crate-direction rule keeps compiler crates clear of `runtime/*`: a compiler never links the
//! CLIF runtime itself, and a process that does (the product binary, or a test target of the
//! product) registers here what build-time `praefixum` evaluation needs. The registry lives in
//! this crate, not in a compiler crate, so the one instance every target of a build links is the
//! one that holds the registration.
//!
//! Two registrations, each first-write-wins and independent, because they answer different
//! questions. The symbol table resolves a JIT image's C ABI imports. The host operations are the
//! calls the compiler makes itself around that image: the run scope that installs a root arena,
//! and the readers that turn the returned runtime cell into a decoded value while the arena is
//! alive. A process that registers one and not the other can still compile a program, but an
//! evaluation that needs the missing half refuses the site by name rather than running its body
//! anywhere else.
//!
//! Nothing here validates anything. Addresses are stored as integers, handles arrive as opaque
//! pointers, and no function is called by this module. The registering process must supply
//! ABI-compatible code and keep it, and every allocation behind a handle, alive while an image or
//! a decode uses them.

use std::sync::{Arc, OnceLock};

/// Shared runtime symbol table used to resolve a JIT image's C ABI imports.
///
/// Names and raw addresses are retained without signature, duplicate-name, null, or lifetime
/// validation; an empty/default table supplies no symbols. The embedding runtime must provide
/// correct ABI-compatible functions and keep their code/data alive while the image uses them.
/// Storing addresses as integers does not make arbitrary pointers safe to call.
#[derive(Debug, Clone, Default)]
pub struct ClifRuntimeTable(Arc<[(&'static str, usize)]>);

impl ClifRuntimeTable {
    /// Retain `(C name, address)` entries in supplied order without checking their ABI or validity.
    ///
    /// Empty input is allowed. This copies addresses, not the pointed-to code or its lifetime;
    /// no symbol lookup or process loading occurs here.
    #[must_use]
    pub fn new(symbols: Vec<(&'static str, *const u8)>) -> Self {
        Self(
            symbols
                .into_iter()
                .map(|(name, address)| (name, address as usize))
                .collect(),
        )
    }

    /// Allocate an ordered copy of the stored entries as raw pointers for JIT import resolution.
    ///
    /// Empty tables return an empty vector. Pointer validity and symbol lifetime remain the
    /// embedding runtime's responsibility; this conversion performs no validation or execution.
    #[must_use]
    pub fn symbols(&self) -> Vec<(&'static str, *const u8)> {
        self.0
            .iter()
            .map(|(name, address)| (*name, *address as *const u8))
            .collect()
    }
}

/// One `(key tag, key bits, value tag, value bits)` entry of a map cell.
pub type MapCellEntry = (i32, i64, i32, i64);

/// The linked runtime's own entry points for one in-process evaluation.
///
/// A symbol table resolves the image's imports; these are the calls the compiler makes itself.
/// Argument handles are opaque pointers to allocations of the runtime that supplied the
/// functions, so a handle from one runtime must never reach another's reader.
#[derive(Clone, Copy)]
pub struct ClifHostOps {
    /// Run a closure under the runtime's run setup and teardown, handing it the root arena.
    pub run_with_arena: unsafe fn(Vec<String>, &mut dyn FnMut(*const std::ffi::c_void)),
    /// Read a nullable optional cell: its `(tag, bits)` payload when present.
    pub optional_cell: unsafe fn(*const std::ffi::c_void) -> Option<(i32, i64)>,
    /// Copy a text cell's string.
    pub text_string: unsafe fn(*const std::ffi::c_void) -> String,
    /// The `(tag, bits)` elements of a list or tuple cell, in order.
    pub list_cells: unsafe fn(*const std::ffi::c_void) -> Vec<(i32, i64)>,
    /// The `(key tag, key bits, value tag, value bits)` entries of a map cell.
    pub map_cells: unsafe fn(*const std::ffi::c_void) -> Vec<MapCellEntry>,
    /// The `(name, tag, bits)` fields of a record cell, in declaration order.
    pub record_cells: unsafe fn(*const std::ffi::c_void) -> Vec<(String, i32, i64)>,
}

static CLIF_RUNTIME: OnceLock<ClifRuntimeTable> = OnceLock::new();
static CLIF_HOST: OnceLock<ClifHostOps> = OnceLock::new();

/// Register the runtime symbol table for in-process CLIF JIT execution.
///
/// Intended for the process that links the runtime; no compiler crate links one itself. Nothing
/// is validated, and the first call wins.
pub fn install_clif_runtime(table: ClifRuntimeTable) {
    CLIF_RUNTIME.get_or_init(|| table);
}

/// The registered runtime symbol table, when the process supplied one.
#[must_use]
pub fn installed_clif_runtime() -> Option<&'static ClifRuntimeTable> {
    CLIF_RUNTIME.get()
}

/// Register the linked runtime's evaluation entry points.
///
/// Registered beside [`install_clif_runtime`] by the same process. Nothing is validated, and the
/// first call wins.
pub fn install_clif_host_ops(ops: ClifHostOps) {
    CLIF_HOST.get_or_init(|| ops);
}

/// The registered host operations, when the process supplied them.
#[must_use]
pub fn installed_clif_host_ops() -> Option<&'static ClifHostOps> {
    CLIF_HOST.get()
}
