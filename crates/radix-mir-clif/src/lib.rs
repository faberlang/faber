//! Cranelift backend for execution-shaped MIR: relocatable host objects and in-process JIT images.
//!
//! [`emit_object`] and [`emit_jit`] borrow `ValidatedMir` plus the interner that owns its symbols.
//! Their producer is `radix-mir-lower` or package MIR assembly, not raw or merely analyzed HIR.
//! Validation establishes MIR well-formedness, not target support: [`capability`] first checks
//! the selected entry's statically reachable subset. Private lowering still refuses shapes
//! outside its implementation rather than supplying placeholder code. The validation context
//! provides types, aggregate/closure metadata, handler routes and display tokens; emission
//! copies and adapts those facts without changing MIR or repeating semantic analysis.
//!
//! [`abi`] describes imports supplied by `runtime/clif`. Objects contain entry shims for a later
//! system link; JIT emission finalizes executable memory with caller-supplied runtime addresses
//! but never invokes the entry. Success proves emission, not a successful link or safe runtime
//! invocation. Reported failures return [`ClifError`] without diagnostics or a partial artifact;
//! dependency panics are not caught. Neither route writes an artifact file, invokes a linker
//! or launches a process. Cranelift may write a JIT profiling map on Unix when `PERF_BUILDID_DIR`
//! is set. Runtime state and execution are the caller's responsibility.
//!
//! The module/package drivers carry errors to diagnostics; `crates/faber/src/package/clif_build.rs`
//! and `clif_jit.rs` own runtime delivery, linking and launch. This crate chooses the running
//! host, not a caller-specified target triple. [`emit_program`] exposes the lower-level fixture
//! boundary without validation, capability checks or metadata derivation, so callers must supply
//! coherent arenas themselves. [`emit_constant_object`] is an independent Cranelift probe with
//! no MIR or runtime dependency, not an alternative Faber entry pipeline.

/// Runtime import signatures, tagged payload conventions and entry symbol names.
///
/// These declarations describe the matching `runtime/clif` ABI; they do not load or call it.
pub mod abi;
mod abi_device_packed;
/// Structural target-support checks, separate from MIR validation and code emission.
///
/// A capable verdict means no known gap was found by that walk, not guaranteed emission.
pub mod capability;
mod emit;
/// Cranelift lane kernels for the CPU device (native chunk executors).
pub mod kernel;
mod lower;

/// Emission entry points and their owned object/error carriers, implemented in `emit`.
///
/// Prefer `emit_object` or `emit_jit` for compiler output; `emit_program` requires prepared facts.
pub use emit::{
    ClifError, ClifLibraryObject, ClifObject, NO_VALUE_SHAPE, emit_jit, emit_jit_function,
    emit_jit_functions, emit_jit_value, emit_jit_with_device, emit_library_object, emit_object,
    emit_object_with_cli_help, emit_object_with_device, emit_program, emit_program_with_cli_help,
    emit_program_with_device,
};
/// Lowering-owned JIT image and aggregate metadata used at the emission boundary.
///
/// `JitProgram` owns finalized code and exposes its unsafe-to-call entry; `JitBundle` exposes
/// multiple finalized entrypoints sharing one compiled graph; `StructMeta` supplies caller-prepared
/// record, closure and route facts for `emit_program`. Their owners live in `lower/jit.rs` and
/// `lower.rs`, respectively.
pub use lower::{ClifBinding, JitBundle, JitProgram, StructMeta};

/// Install the symbols actually present in the linked Norma archive.
///
/// Repeated installation must use the same registry. An absent registry leaves
/// ordinary local compilation enabled.
pub fn install_norma_symbols(symbols: &[(&str, &str)]) -> Result<(), &'static str> {
    emit::install_norma_symbols(symbols)
}

#[cfg(test)]
#[path = "arena_lower_test.rs"]
mod arena_lower_test;
#[cfg(test)]
#[path = "axis_concat_test.rs"]
mod axis_concat_test;
#[cfg(test)]
mod capability_test;
#[cfg(test)]
#[path = "permute_test.rs"]
mod permute_test;
#[cfg(test)]
#[path = "shape_projection_test.rs"]
mod shape_projection_test;

use cranelift_codegen::ir::AbiParam;
use cranelift_codegen::ir::InstBuilder;
use cranelift_codegen::ir::types;
use cranelift_codegen::settings::Configurable;
use cranelift_codegen::settings::{self, Flags};
use cranelift_frontend::FunctionBuilder;
use cranelift_frontend::FunctionBuilderContext;
use cranelift_module::Linkage;
use cranelift_module::Module;
use cranelift_module::default_libcall_names;
use cranelift_object::ObjectBuilder;
use cranelift_object::ObjectModule;

/// Preserve a dependency's display message for the constant-object probe's string error channel.
fn render<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

/// Emit a host-native relocatable object exporting `symbol` as `() -> i64`, returning `value`.
///
/// Uses the host's default calling convention, speed optimization and position-independent
/// code. `symbol` is passed verbatim to Cranelift; choose a name the host object format can
/// represent. The returned bytes are owned by the caller: this function does not write them
/// to disk or invoke a linker, and the object has no runtime imports or C `main` shim.
/// The value is an ordinary signed 64-bit result, not a process exit status; no Faber type
/// checking, capability classification, entry selection or display-token setup is involved.
/// Host ISA construction uses Cranelift's default feature flags rather than inferring optional
/// CPU extensions from the machine. There is no cross-compilation option.
///
/// This probe's signature differs from a full program's arena-taking entry. In particular,
/// naming it `faber_clif_incipit` does not make it callable through the Faber runtime entry ABI.
///
/// # Errors
///
/// Returns a rendered dependency error if flag configuration, host-ISA construction, symbol
/// declaration, function definition or object serialization fails. This standalone path uses
/// strings rather than the MIR pipeline's structured capability errors. Reported failures
/// return no bytes; dependency panics are not intercepted.
pub fn emit_constant_object(symbol: &str, value: i64) -> Result<Vec<u8>, String> {
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").map_err(render)?;
    flags.set("is_pic", "true").map_err(render)?;
    let isa = cranelift_native::builder_with_options(false)
        .map_err(render)?
        .finish(Flags::new(flags))
        .map_err(render)?;

    let builder =
        ObjectBuilder::new(isa, "radix-mir-clif", default_libcall_names()).map_err(render)?;
    let mut module = ObjectModule::new(builder);

    // Declaration registers the exported symbol's ABI; the definition context independently
    // needs the same signature before Cranelift can check and compile its body.
    let mut signature = module.make_signature();
    signature.returns.push(AbiParam::new(types::I64));
    let func_id = module
        .declare_function(symbol, Linkage::Export, &signature)
        .map_err(render)?;

    let mut context = module.make_context();
    context
        .func
        .signature
        .returns
        .push(AbiParam::new(types::I64));
    let mut fn_builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut fn_builder_context);
        let entry = builder.create_block();
        builder.append_block_params_for_function_params(entry);
        builder.switch_to_block(entry);
        let result = builder.ins().iconst(types::I64, value);
        builder.ins().return_(&[result]);
        builder.seal_all_blocks();
        builder.finalize(module.isa().frontend_config());
    }
    module
        .define_function(func_id, &mut context)
        .map_err(render)?;

    module.finish().emit().map_err(render)
}
