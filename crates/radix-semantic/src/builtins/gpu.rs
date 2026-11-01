//! Compiler-owned GPU builtin call symbols.
//!
//! A kernel body reads device coordinates (`global_invocation_id`,
//! `workgroup_size_x`, ...) through ordinary zero-argument calls. The
//! spellings and the values they denote are the `MirKernelBuiltin`
//! vocabulary owned by `radix-types`; what lives here is only the semantic
//! half: each spelling is bound into the resolver's value namespace during
//! analysis setup so the calls resolve like any other name, and the
//! `DefId -> builtin` row recorded beside the symbol is what MIR lowering
//! later consults to emit a target-neutral device-builtin read instead of
//! a call.
//!
//! What deliberately lives elsewhere: the builtin vocabulary itself
//! (`radix-types`), argument checking and the emitted intrinsic
//! (`radix-mir-lower`, which rejects a GPU builtin call that carries
//! arguments), and any device-side expansion (the device translators).
//! Registration never shadows: a name that is already bound is skipped
//! silently, and a second registration pass is therefore a no-op.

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
    types.sized_numeric(Primitive::Numerus, NumericWidth::U32)
}

/// The 3-element `numerus<u32>` vector type shared by every vector-valued
/// builtin.
fn gpu_vector_builtin_return_type(types: &mut TypeTable) -> TypeId {
    let u32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U32);
    let width = types.intern_index(IndexExpr::Literal(GPU_BUILTIN_VECTOR_WIDTH));
    types.vector_with_width(u32_ty, width)
}

/// Register every GPU builtin as a zero-parameter function symbol.
///
/// Runs once during analysis setup, before user declaration collection, so
/// kernel bodies can name the builtins without an `unknown_identifier`
/// diagnostic. Each builtin becomes a function symbol with signature
/// `() -> <builtin value type>`; calls are then typechecked like any other
/// call. The `DefId -> builtin` row recorded beside the symbol must survive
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
/// value namespace.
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
/// produce identical views.
#[must_use]
pub fn builtin_calls(resolver: &Resolver) -> Vec<(DefId, MirKernelBuiltin)> {
    resolver.gpu_builtins().to_vec()
}
