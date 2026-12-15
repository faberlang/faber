//! Resolver bindings and identity metadata for compiler-owned GPU builtin calls.
//!
//! Analysis setup binds each `MirKernelBuiltin::ALL` spelling as a synchronous, non-generator,
//! zero-argument function with no error channel. Scalar results are `numerus<u32>`; vector
//! results use that element type and `MirKernelBuiltin::VECTOR_WIDTH`. The vocabulary is owned
//! by `radix-types`; registration here establishes semantic identity, not device availability.
//!
//! Resolver, type table, and interner must belong to one analysis. Symbols use builtin-range
//! definition IDs and default spans. A bound name is skipped silently; otherwise its function
//! symbol and `DefId`-to-builtin row are installed together. The ordered rows accompany analyzed
//! HIR into `radix-mir-lower`, whose direct-call lowering recognizes identities rather than names
//! and rejects arguments before producing `MirIntrinsic::GpuBuiltin`.
//!
//! There is no HIR declaration injection, device query, diagnostic, I/O, or process launch here.
//! Unexpected definition failure panics; target qualification, stage legality, execution, and
//! backend support remain downstream responsibilities. Merely registering a name proves none
//! of those capabilities.

use crate::{
    FuncSig, IndexExpr, NumericWidth, Primitive, Resolver, Symbol, SymbolKind, TypeId, TypeTable,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_types::MirKernelBuiltin;

/// Width of vector-valued GPU builtins (`global_invocation_id`, etc.).
///
/// Taken from `MirKernelBuiltin::VECTOR_WIDTH` so the vector type granted
/// here cannot drift from the width the MIR side assumes.
const GPU_BUILTIN_VECTOR_WIDTH: u64 = MirKernelBuiltin::VECTOR_WIDTH as u64;

/// The declared return type of one builtin call.
///
/// Scalar lanes are `numerus<u32>`; vector-valued builtins return a vector
/// of `numerus<u32>` at the builtin vector width.
fn gpu_builtin_return_type(builtin: MirKernelBuiltin, types: &mut TypeTable) -> TypeId {
    if builtin.returns_vector() {
        return gpu_vector_builtin_return_type(types);
    }
    types.sized_numeric(Primitive::Int, NumericWidth::U32)
}

/// Intern the shared unsigned vector return type using the vocabulary's width constant.
///
/// The literal index term and vector type belong to `types`; this is a semantic shape, not
/// a promise about a particular device's vector layout.
fn gpu_vector_builtin_return_type(types: &mut TypeTable) -> TypeId {
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let width = types.intern_index(IndexExpr::Literal(GPU_BUILTIN_VECTOR_WIDTH));
    types.vector_with_width(u32_ty, width)
}

/// Register every GPU builtin as a zero-parameter function symbol.
///
/// Runs once during analysis setup, before user declaration collection, so
/// kernel bodies can name the builtins without an `unknown_identifier`
/// diagnostic. Each builtin becomes a function symbol with signature
/// `() -> <builtin value type>`; calls are then typechecked like any other
/// call. Inputs must share one analysis; builtin IDs do not consume ordinary declaration IDs.
/// The `DefId -> builtin` row recorded beside the symbol must survive
/// into the analyzed view even when the program never calls the builtin,
/// because MIR lowering recognizes these calls by `DefId`, not by name.
///
/// A name that is already bound is skipped: registration never shadows an
/// existing binding, which also makes a repeated registration a no-op.
///
/// # Panics
///
/// Panics if `resolver.define` rejects the symbol. The preceding lookup
/// makes that unreachable in practice; the `expect` exists to pin the
/// invariant that a builtin name that survived the lookup is unique in the
/// current scope. This operation emits no diagnostic and appends no HIR item.
pub fn register(resolver: &mut Resolver, types: &mut TypeTable, interner: &mut Interner) {
    for builtin in MirKernelBuiltin::ALL {
        let name = interner.intern(builtin.spelling());
        if resolver.lookup(name).is_some() {
            continue;
        }
        let def_id = resolver.fresh_builtin_def_id();
        let ret = gpu_builtin_return_type(builtin, types);
        let ty = types.function(FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        });
        let symbol = Symbol {
            def_id,
            name,
            kind: SymbolKind::Function,
            ty: Some(ty),
            mutable: false,
            span: Span::default(),
        };
        resolver
            .define(symbol)
            .expect("GPU builtin names must be unique");
        resolver.register_gpu_builtin(def_id, builtin);
    }
}

/// Return every registered GPU builtin row, in registration order.
///
/// The rows feed the analyzed-application view that MIR lowering consumes
/// (the lowerer turns a call to one of these `DefId`s into a device-builtin
/// read). Registration order is preserved so two analyses of one program
/// produce identical views when registration inputs and order are identical. Returns an owned
/// snapshot, not a live view; later resolver updates do not change it. An empty vector means no
/// rows were installed. Each ID is local to this resolver's analysis and must travel with its
/// HIR and type table; a row does not establish device support or that the builtin was called.
#[must_use]
pub fn builtin_calls(resolver: &Resolver) -> Vec<(DefId, MirKernelBuiltin)> {
    resolver.gpu_builtins().to_vec()
}
