//! Cranelift backend for execution-shaped MIR: relocatable host objects and in-process JIT images.
//!
//! The normal entry points, [`emit_object`] and [`emit_jit`], borrow `ValidatedMir` plus the
//! matching symbol interner. Validation establishes MIR well-formedness, not target support:
//! [`capability`] first classifies the selected entry's reachable subset, and the private
//! lowering rejects any remaining unsupported shape rather than emitting a placeholder.
//! The validation context supplies types, aggregate/closure metadata and display tokens;
//! neither emission route repeats semantic analysis or mutates that context.
//!
//! [`abi`] describes imports supplied by `runtime/clif`. Object emission returns bytes with
//! entry shims for a later system link; JIT emission allocates and finalizes executable memory
//! using explicitly supplied runtime addresses, but does not call the program. Errors are
//! returned as [`ClifError`] for the driver to turn into diagnostics. This crate does not
//! write object files, invoke a linker, print diagnostics or launch a process. Linking,
//! runtime setup and execution belong to the product layer.
//!
//! [`emit_program`] exposes the lower-level fixture boundary without validation or capability
//! checks; callers must supply coherent arenas and metadata. [`emit_constant_object`] is an
//! independent object-emission probe, not a Faber program entry or an alternative MIR pipeline.

/// Runtime import signatures, tagged payload conventions and entry symbol names.
pub mod abi;
/// Structural target-support checks, separate from MIR validation and code emission.
pub mod capability;
mod emit;
mod lower;

/// Emission entry points and their owned object/error carriers, implemented in `emit`.
pub use emit::{ClifError, ClifObject, emit_jit, emit_object, emit_program};
/// Lowering-owned JIT image and aggregate metadata used at the emission boundary.
pub use lower::{JitProgram, StructMeta};

#[cfg(test)]
mod capability_test;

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
///
/// This probe's signature differs from a full program's arena-taking entry. In particular,
/// naming it `faber_clif_incipit` does not make it callable through the Faber runtime entry ABI.
///
/// # Errors
///
/// Returns a rendered dependency error if flag configuration, host-ISA construction, symbol
/// declaration, function definition or object serialization fails. This standalone path uses
/// strings rather than the MIR pipeline's structured capability errors.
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
