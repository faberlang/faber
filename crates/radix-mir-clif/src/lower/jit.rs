//! Host-native object and in-memory JIT assembly around the shared MIR lowerer.
//!
//! Both routes consume `ProgramInput`: a coherent MIR program, type table, interner, struct and
//! closure metadata, optional entry, and display tokens in true/false/none/tuple order. The public
//! `emit_object`/`emit_jit` adapters in `emit.rs` prepare these from validated MIR and classify
//! reachable capabilities; these lower-level routines repeat neither check. An entry ID belongs to
//! that program and must select an ordinary parameterless entry, not a generator or failable call.
//! No entry still produces shims that install the supplied tokens and return zero.
//!
//! `lower_module` defines reachable functions; `entry_shims.rs` owns the host wrappers. The object
//! route returns relocatable bytes with C `main`; the JIT route finalizes executable mappings and
//! exposes an arena-taking incipit without `main`. Success retains no borrow of the input arenas.
//! Neither route executes the program, writes an artifact file, or launches a linker. Cranelift can
//! write a profiling map on Unix when `PERF_BUILDID_DIR` is set. Runtime launch/setup belongs to
//! the caller and `run_program` in `runtime/clif/src/lib.rs`.
//!
//! Unsupported MIR and reported Cranelift errors return `Decline` without printing diagnostics;
//! dependency panics are not caught. JIT finalization requires every named imported function
//! declaration to appear in the supplied runtime table or built-in libcall table. This name check
//! is not address/signature validation and does not disable Cranelift's platform lookup fallback
//! for symbols introduced internally during code generation.

use cranelift_codegen::isa::TargetIsa;
use cranelift_codegen::settings::{self, Configurable, Flags};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use cranelift_object::{ObjectBuilder, ObjectModule};
use handroll::{FxHashMap, FxHashSet};
use radix_mir_core::MirFunctionId;

use super::{Decline, ProgramInput, cranelift_error, lower_module, lower_module_entries};

/// Select the exported host entry surface, without changing MIR function lowering.
///
/// Both modes retain the hidden arena parameter on generated MIR functions. This choice controls
/// only whether the image delegates process setup to the runtime or leaves it to an embedding host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntryMode {
    /// Emit both the arena-taking incipit and C `main`, which delegates setup to the runtime.
    Process,
    /// Emit only the incipit; the embedding host supplies runtime setup and the root arena.
    InProcess,
    /// Emit only a value shim `(arena, out) -> i32` in place of the incipit: it installs the
    /// display tokens, calls the entry and stores the entry's result as a tagged cell (an `i64`
    /// tag, then the `i64` payload bits) at `out`. The embedding host supplies runtime setup and
    /// the root arena, and reads the result before releasing that arena.
    InProcessValue,
}

/// The host ISA with the flags both routes share. An object is position
/// independent. The JIT route is position independent on x86-64 only; see [`jit_isa`].
///
/// `enable_multi_ret_implicit_sret` lets returns that overflow the host's
/// return-register budget — a failable function's status, result and error
/// payload are three values, and x86-64 `SystemV` returns integers in two
/// registers — pass through a hidden return-area pointer instead of failing
/// compilation with "Too many return values to fit in registers". The hidden
/// pointer is a Cranelift-internal convention: it applies to calls between
/// functions this module compiles. Every signature crossing into the Rust
/// runtime returns at most one value; `lower_module` refuses any non-local
/// declaration with multiple returns should that ever change.
///
/// Returns `Decline` when host ISA construction or flag configuration fails. The native builder
/// selects the running host's triple without inferring optional CPU feature flags, not a
/// caller-supplied cross-compilation target. Libcalls are never assumed colocated: the JIT
/// helpers live in the host process, not next to generated code, and objects are linked later.
fn host_isa(position_independent: bool) -> Result<std::sync::Arc<dyn TargetIsa>, Decline> {
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").map_err(cranelift_error)?;
    flags
        .set(
            "is_pic",
            if position_independent {
                "true"
            } else {
                "false"
            },
        )
        .map_err(cranelift_error)?;
    flags
        .set("enable_multi_ret_implicit_sret", "true")
        .map_err(cranelift_error)?;
    flags
        .set("use_colocated_libcalls", "false")
        .map_err(cranelift_error)?;
    cranelift_native::builder_with_options(false)
        .map_err(cranelift_error)?
        .finish(Flags::new(flags))
        .map_err(cranelift_error)
}

/// The host ISA the JIT route compiles for.
///
/// On x86-64 this is position independent, as `JITBuilder::with_flags` itself selects. Without
/// PIC, Cranelift materializes the address of any data symbol or runtime function with a 4-byte
/// RIP-relative relocation, and the JIT's memory provider makes no promise that the target lies
/// within 2 GiB of the code: the runtime, libc and the code or data mappings land wherever the
/// address-space layout puts them, so finalization panicked in `compiled_blob.rs` on a layout-
/// dependent fraction of runs. With PIC those references are GOT loads; the JIT keeps a GOT entry
/// per blob holding the absolute address, and calls out of range go through a veneer.
///
/// Arm64 stays non-PIC because its JIT rejects `is_pic=true`. It is not immune: a local data
/// reference there is an `adrp` page-relative relocation (`Aarch64AdrPrelPgHi21`) with the same
/// ±2 GiB reach, which `compiled_blob.rs` also unwraps. macOS keeps the mappings close enough that
/// it has not been seen outside a forced far layout; a bounded arena memory provider would close it.
fn jit_isa() -> Result<std::sync::Arc<dyn TargetIsa>, Decline> {
    host_isa(cfg!(target_arch = "x86_64"))
}

/// Lower prepared MIR to relocatable object bytes for the running host.
///
/// `input` must describe validated, capability-qualified MIR with IDs, symbols, types, and
/// aggregate metadata from the same program. This internal entry does not enforce those upstream
/// proofs. A present entry must be parameterless and use the ordinary unit/integer-status return
/// convention; only functions reached from it are emitted. With no entry, only shims are emitted,
/// still installing the supplied tokens. Tokens are used verbatim, without locale lookup or
/// defaults. The result owns its data and retains no borrow of `input`.
///
/// The result includes C `main` and runtime imports, not a linked executable. No files are written
/// and no external tools run; linking the matching runtime is the product layer's responsibility.
///
/// # Errors
///
/// Returns `Decline` for the first unsupported shape reached during lowering, host ISA or module
/// construction errors, and Cranelift definition or object-serialization failures.
///
/// # Panics
///
/// Incoherent type IDs or symbols can panic in arena lookup. This is not a checked boundary for
/// arbitrary MIR, and dependency panics are not caught.
pub fn lower_program(input: &ProgramInput<'_>) -> Result<Vec<u8>, Decline> {
    let isa = host_isa(true)?;
    let builder = ObjectBuilder::new(isa, "radix-mir-clif", default_libcall_names())
        .map_err(cranelift_error)?;
    let mut module = ObjectModule::new(builder);
    lower_module(&mut module, input, EntryMode::Process)?;
    module.finish().emit().map_err(cranelift_error)
}

/// A finalized native image whose entry can be called in the compiling process.
///
/// Construction resolves relocations and marks code executable; it does not run MIR. Keep the
/// image and all supplied runtime symbols alive throughout every invocation of
/// [`JitProgram::incipit`]. The current Cranelift system memory provider retains code/data mappings
/// on drop, and this wrapper does not call its explicit memory-release API. That implementation
/// detail is not permission to detach execution from the image's lifetime.
///
/// Invocation uses the runtime's process-wide state and may terminate the process on a trap;
/// owning an image does not establish isolation, reentrancy, or safe concurrent execution.
pub struct JitProgram {
    /// Owns finalized code/data and the declarations used to retrieve entry addresses.
    module: Box<JITModule>,
    /// Module-local ID of the exported arena-taking entry, finalized before construction.
    incipit: FuncId,
    /// Whether MIR selected an executable entry, as distinct from the always-present host shim.
    has_entry: bool,
    /// Whether `incipit` names the value shim of [`EntryMode::InProcessValue`].
    value_shim: bool,
}

impl JitProgram {
    /// Whether this image contains an executable MIR entry function.
    ///
    /// The host shim exists even for entry-less MIR and returns zero in that case; process-owning
    /// callers that require a program entry use this fact to refuse the image before handoff.
    #[must_use]
    pub fn has_entry(&self) -> bool {
        self.has_entry
    }

    /// Return the emitted C-ABI entry pointer without executing it.
    ///
    /// Calling it installs display tokens and runs the selected MIR entry if one exists. It returns
    /// zero for no entry or a unit entry; an entry's first `i64` return is truncated to its low 32
    /// bits for status, without a range check. This is not an alternate-exit dispatcher. A runtime
    /// trap may terminate the process. Keep this image and its runtime symbol providers alive until
    /// the call completes; the raw function pointer does not carry a Rust lifetime tying it to
    /// `self`.
    ///
    /// # Safety of the returned pointer
    ///
    /// The returned function is unsafe to call: its arena argument must point to a live root arena
    /// compatible with the linked CLIF runtime, and that runtime's execution state must be set up
    /// for the entire call. `run_program` in `runtime/clif/src/lib.rs` supplies that setup for the
    /// product route. A null or arbitrary pointer is not an empty/default arena.
    ///
    /// The accessor itself is safe: successful image construction has finalized the incipit.
    #[must_use]
    pub fn incipit(&self) -> unsafe extern "C" fn(*const std::ffi::c_void) -> i32 {
        assert!(!self.value_shim, "a value image has no incipit");
        let code = self.module.get_finalized_function(self.incipit);
        // SAFETY: `define_entry_shims` defines `faber_clif_incipit` as
        // `(arena pointer) -> i32` with the host's C calling convention, and construction finalized
        // that definition before storing its module-local ID. Runtime/arena validity is the unsafe
        // caller's obligation; this conversion alone does not invoke the entry.
        unsafe {
            std::mem::transmute::<*const u8, unsafe extern "C" fn(*const std::ffi::c_void) -> i32>(
                code,
            )
        }
    }
}

impl JitProgram {
    /// Return the value shim of an image built by [`lower_program_jit_value`], without
    /// executing it.
    ///
    /// Calling it installs display tokens, runs the selected MIR function and stores its result
    /// as two `i64` words at `out`: the runtime cell tag, then the payload bits (integer bits,
    /// IEEE float bits, a zero-extended boolean, or the address of an arena object). It returns
    /// zero. Object payloads live in the arena passed as the first argument and are valid only
    /// until that arena is released. A runtime trap may terminate the process.
    ///
    /// # Panics
    ///
    /// Panics if the image was not built with [`lower_program_jit_value`].
    ///
    /// # Safety of the returned pointer
    ///
    /// As [`JitProgram::incipit`], and `out` must address two writable `i64` words.
    #[must_use]
    pub fn value_entry(&self) -> unsafe extern "C" fn(*const std::ffi::c_void, *mut i64) -> i32 {
        assert!(self.value_shim, "only a value image has a value entry");
        let code = self.module.get_finalized_function(self.incipit);
        // SAFETY: `define_entry_shims` defines the value shim as `(arena, out) -> i32` with the
        // host's C calling convention, and construction finalized it before storing its ID.
        unsafe {
            std::mem::transmute::<
                *const u8,
                unsafe extern "C" fn(*const std::ffi::c_void, *mut i64) -> i32,
            >(code)
        }
    }
}

/// A finalized native JIT image exposing multiple parameterless entrypoints that share one
/// compiled function graph.
///
/// Intended for `faber test`: compile a unit's shared helper graph and all selected test
/// entrypoints once before forking per-attempt children. Call [`JitBundle::free_memory`] once all
/// children and callers have finished so executable mappings are not retained across units.
pub struct JitBundle {
    /// Owns finalized code/data and module-local entry declarations.
    module: Box<JITModule>,
    /// Finalized entry shim per MIR function ID.
    entries: FxHashMap<MirFunctionId, FuncId>,
}

impl JitBundle {
    /// Number of distinct entrypoints compiled into this bundle.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no entrypoints were compiled into this bundle.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return the emitted C-ABI `(arena) -> i32` entry pointer for `function`, if compiled in this
    /// bundle.
    ///
    /// Keep this bundle and its supplied runtime symbols alive while the returned pointer can be
    /// called. See [`JitProgram::incipit`] for runtime setup and safety preconditions.
    #[must_use]
    pub fn entry_for(
        &self,
        function: MirFunctionId,
    ) -> Option<unsafe extern "C" fn(*const std::ffi::c_void) -> i32> {
        let shim = *self.entries.get(&function)?;
        let code = self.module.get_finalized_function(shim);
        // SAFETY: `define_bundle_entry_shims` defines each entry shim as `(arena pointer) -> i32`
        // with the host C calling convention, and construction finalized the module before storing
        // `shim`. Runtime/arena validity is the unsafe caller's obligation.
        Some(unsafe {
            std::mem::transmute::<*const u8, unsafe extern "C" fn(*const std::ffi::c_void) -> i32>(
                code,
            )
        })
    }

    /// Release all executable and data memory pages owned by this bundle.
    ///
    /// # Safety
    ///
    /// Every function pointer returned by [`JitBundle::entry_for`] is invalidated by this call.
    /// No code in this process may execute or hold references into the bundle afterward.
    pub unsafe fn free_memory(self) {
        // SAFETY: caller guarantees no function pointer into `self.module` remains in use.
        unsafe {
            self.module.free_memory();
        }
    }
}

pub(crate) use radix_clif_shared::jit_libcall_symbols;

/// Compile prepared MIR into a finalized image for the running host, without invoking its entry.
///
/// `input` has the same coherent, validated/capability-qualified precondition as object lowering.
/// `runtime` supplies names and addresses of the matching runtime's C-ABI entry points. Every
/// named imported function declaration must be present there or in the built-in libcall table.
/// Duplicate names use the last supplied address; runtime entries can override built-in helpers.
/// Null addresses and ABI mismatches are not checked. Providers must keep the supplied code valid
/// throughout execution; successful compilation proves name coverage, not pointer safety. An empty
/// runtime table declines even with no MIR entry, because the shim imports display-token setup.
/// Names are copied into Cranelift and input data into the image; neither input is borrowed by the
/// result, but the functions addressed by `runtime` are not owned by it.
///
/// Finalization allocates executable code/data and applies relocations in this process. It does
/// not create an artifact file, launch tools, or install runtime execution state. Cranelift may
/// append a profiling map on Unix if `PERF_BUILDID_DIR` is set. The returned image exposes its
/// entry through [`JitProgram::incipit`].
///
/// # Errors
///
/// Returns `Decline` for unsupported MIR, host/module construction or definition errors, a named
/// imported function missing from both tables, or a Cranelift finalization error. The explicit
/// name check does not cover every internally generated libcall or remove platform lookup.
///
/// # Panics
///
/// Incoherent type IDs or symbols can panic in arena lookup. Cranelift can panic on an unresolved
/// relocation target, including a compiler-generated helper outside the checked declarations, or
/// if its enabled profiling map cannot be opened. This wrapper does not catch dependency panics
/// or turn them into `Decline`.
pub fn lower_program_jit(
    input: &ProgramInput<'_>,
    runtime: &[(&str, *const u8)],
) -> Result<JitProgram, Decline> {
    lower_program_jit_mode(input, runtime, EntryMode::InProcess)
}

/// [`lower_program_jit`] with the entry exported as a value shim: `input.entry` is required, and
/// the image answers [`JitProgram::value_entry`] instead of [`JitProgram::incipit`].
///
/// # Errors
///
/// As [`lower_program_jit`]; an absent entry or an entry that returns no value declines.
pub fn lower_program_jit_value(
    input: &ProgramInput<'_>,
    runtime: &[(&str, *const u8)],
) -> Result<JitProgram, Decline> {
    lower_program_jit_mode(input, runtime, EntryMode::InProcessValue)
}

/// Compile prepared MIR into a single finalized [`JitBundle`] exposing one entry shim per
/// `(MirFunctionId, display_tokens)` pair in `entries`.
///
/// Every helper function reached by multiple entries is lowered and JIT-compiled once.
///
/// # Errors
///
/// As [`lower_program_jit`]; also declines if any entry function is missing or takes parameters.
pub fn lower_program_jit_entries(
    input: &ProgramInput<'_>,
    runtime: &[(&str, *const u8)],
    entries: &[(MirFunctionId, [String; 4])],
) -> Result<JitBundle, Decline> {
    let mut module = build_jit_module(runtime)?;
    let shims = lower_module_entries(&mut module, input, entries)?;
    verify_jit_imports(&module, runtime)?;
    module.finalize_definitions().map_err(cranelift_error)?;
    Ok(JitBundle {
        module: Box::new(module),
        entries: shims,
    })
}

fn build_jit_module(runtime: &[(&str, *const u8)]) -> Result<JITModule, Decline> {
    let isa = jit_isa()?;
    let mut builder = JITBuilder::with_isa(isa, default_libcall_names());
    builder.symbols(jit_libcall_symbols());
    builder.symbols(runtime.iter().copied());
    Ok(JITModule::new(builder))
}

fn verify_jit_imports(module: &JITModule, runtime: &[(&str, *const u8)]) -> Result<(), Decline> {
    let provided: FxHashSet<&str> = runtime
        .iter()
        .map(|(name, _)| *name)
        .chain(jit_libcall_symbols().into_iter().map(|(name, _)| name))
        .collect();
    // Refuse missing declared imports before relocation; do not let platform lookup silently
    // supply a runtime entry that the embedding host did not explicitly provide.
    for (_, declaration) in module.declarations().get_functions() {
        if declaration.linkage == Linkage::Import
            && let Some(name) = declaration.name.as_deref()
            && !provided.contains(name)
        {
            return Err(Decline::new(format!(
                "runtime symbol {name} is not provided"
            )));
        }
    }
    Ok(())
}

/// Shared JIT lowering over the in-process entry modes.
fn lower_program_jit_mode(
    input: &ProgramInput<'_>,
    runtime: &[(&str, *const u8)],
    mode: EntryMode,
) -> Result<JitProgram, Decline> {
    let mut module = build_jit_module(runtime)?;
    let has_entry = input.entry.is_some();
    let incipit = lower_module(&mut module, input, mode)?;
    verify_jit_imports(&module, runtime)?;
    module.finalize_definitions().map_err(cranelift_error)?;
    Ok(JitProgram {
        module: Box::new(module),
        incipit,
        has_entry,
        value_shim: mode == EntryMode::InProcessValue,
    })
}

#[cfg(test)]
#[path = "jit_test.rs"]
mod jit_test;

pub(crate) fn lower_library_for_target(
    input: &ProgramInput<'_>,
    target: Option<&str>,
) -> Result<(Vec<u8>, Vec<(String, String)>), Decline> {
    let isa = match target {
        None => host_isa(true)?,
        Some(target) => {
            let triple: target_lexicon::Triple = target.parse().map_err(cranelift_error)?;
            let mut flags = settings::builder();
            flags.set("opt_level", "speed").map_err(cranelift_error)?;
            flags.set("is_pic", "true").map_err(cranelift_error)?;
            flags
                .set("enable_multi_ret_implicit_sret", "true")
                .map_err(cranelift_error)?;
            flags
                .set("use_colocated_libcalls", "false")
                .map_err(cranelift_error)?;
            cranelift_codegen::isa::lookup(triple)
                .map_err(cranelift_error)?
                .finish(Flags::new(flags))
                .map_err(cranelift_error)?
        }
    };
    let builder = ObjectBuilder::new(isa, "radix-mir-clif-library", default_libcall_names())
        .map_err(cranelift_error)?;
    let mut module = ObjectModule::new(builder);
    let mut state = super::build_module_state(&mut module, input, EntryMode::Process);
    let mut signatures = Vec::new();
    for (id, binding) in &input.structs.clif_bindings {
        if let super::ClifBinding::Export(symbol) = binding {
            let function = input
                .program
                .functions
                .iter()
                .find(|function| function.id == *id)
                .ok_or_else(|| Decline::new("unknown exported function"))?;
            signatures.push((symbol.clone(), state.binding_signature(function)?));
            state.function_id(*id)?;
        }
    }
    super::drain_pending_lowering(&mut state)?;
    // Record tensor bridge calls embed program-local TypeIds. Their meaning
    // cannot be shared with a separately lowered consumer.
    for (_, declaration) in state.module.declarations().get_functions() {
        if declaration.name.as_deref().is_some_and(|name| {
            name == crate::abi::device::TENSOR_FROM_FLAT_RECORD.name
                || name == crate::abi::device::TENSOR_FROM_RECORD_BYTES.name
                || name == crate::abi::device::TENSOR_FROM_RECORD_PACKED_BYTES.name
        }) {
            return Err(Decline::new("program-local type ID in library object"));
        }
    }
    signatures.sort();
    let bytes = module.finish().emit().map_err(cranelift_error)?;
    Ok((bytes, signatures))
}
