//! Alias-use type rebuilding and the semantic API for type-level index terms.
//!
//! The index data model is owned by `radix-types`; this module re-exports it
//! without introducing another ID namespace. HIR type lowering calls the local
//! helpers to substitute an alias's type parameters and to give supported
//! bounded-capacity holes a fresh identity at each use. Resolution also uses
//! freshening before HIR exists. Index constraint solving belongs to `index_infer`
//! and `index_unify`, not to these rebuilding walks.
//!
//! Inputs are type/index IDs and symbols from the supplied `TypeTable` and its
//! interner. Rebuilt carriers are interned in that same mutable table; existing
//! nodes are not edited. These walks assume valid, acyclic type structure and
//! report no diagnostics. Unsupported carriers are left unchanged, so neither
//! helper promises a general substitution over every type or index expression.
//! `lower/types.rs` owns alias argument validation and dispatch to these walks;
//! they do not check argument counts or prove that every parameter was replaced.
//! There is no file access or process execution here.

/// Canonical index terms, arena handles, inference variables, and runtime origins
/// from `radix-types`. Handles remain local to their accompanying type arena.
pub use radix_types::{IndexExpr, IndexId, IndexVar, RuntimeExtentId};

use crate::{Type, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_lexer::Symbol;

/// Substitute declared type parameters in an alias body with lowered arguments.
///
/// `vars` maps interned parameter names to type IDs in `types`. A parameter
/// absent from the map remains unchanged, allowing enclosing generic parameters
/// to survive. Only type-valued positions are substituted: capacities, shapes,
/// widths, and size-valued application arguments are retained, not evaluated.
/// The caller in `lower/types.rs` uses this path for aliases with type-only
/// declared arguments; size-parameter applications take a different path.
///
/// Rebuilding may intern new carriers and preserves alias definition identity.
/// A mapped parameter returns its replacement directly, without recursively
/// substituting within that replacement; `vars` therefore describes simultaneous
/// substitution, not a sequence of rewrite rules. Unhandled carriers return
/// their original ID. The interval arm uses the default-step constructor rather
/// than preserving the original step.
///
/// # Panics
///
/// Panics if a traversed type ID is outside the supplied arena.
pub(crate) fn substitute_alias_params(
    types: &mut TypeTable,
    ty: TypeId,
    vars: &FxHashMap<Symbol, TypeId>,
) -> TypeId {
    match types.get(ty).clone() {
        Type::Param(symbol) => vars.get(&symbol).copied().unwrap_or(ty),
        Type::Array(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.array(inner)
        }
        Type::BoundedArray { element, capacity } => {
            let element = substitute_alias_params(types, element, vars);
            types.bounded_array(element, capacity)
        }
        Type::RangedArray { element, min, max } => {
            let element = substitute_alias_params(types, element, vars);
            types.ranged_array(element, min, max)
        }
        Type::Queue(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.queue(inner)
        }
        Type::BoundedQueue { element, capacity } => {
            let element = substitute_alias_params(types, element, vars);
            types.bounded_queue(element, capacity)
        }
        Type::Stack(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.stack(inner)
        }
        Type::BoundedStack { element, capacity } => {
            let element = substitute_alias_params(types, element, vars);
            types.bounded_stack(element, capacity)
        }
        Type::Map(key, value) => {
            let key = substitute_alias_params(types, key, vars);
            let value = substitute_alias_params(types, value, vars);
            types.map(key, value)
        }
        Type::Ledger(key, value) => {
            let key = substitute_alias_params(types, key, vars);
            let value = substitute_alias_params(types, value, vars);
            types.ledger(key, value)
        }
        Type::Record(fields) => {
            let fields = fields
                .into_iter()
                .map(|(name, field)| (name, substitute_alias_params(types, field, vars)))
                .collect::<FxHashMap<_, _>>();
            types.intern(Type::Record(fields))
        }
        Type::Set(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.set(inner)
        }
        Type::Promissum(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.promissum(inner)
        }
        Type::PromissumFailable(success, alternate) => {
            let success = substitute_alias_params(types, success, vars);
            let alternate = substitute_alias_params(types, alternate, vars);
            types.promissum_failable(success, alternate)
        }
        Type::Cursor(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.cursor(inner)
        }
        Type::AsyncCursor(item, alternate) => {
            let item = substitute_alias_params(types, item, vars);
            let alternate = substitute_alias_params(types, alternate, vars);
            types.async_cursor(item, alternate)
        }
        Type::Tensor(element, shape) => {
            let element = substitute_alias_params(types, element, vars);
            types.tensor_with_shape(element, shape)
        }
        Type::Vector(element, width) => {
            let element = substitute_alias_params(types, element, vars);
            types.vector_with_width(element, width)
        }
        Type::Matrix(element, shape) => {
            let element = substitute_alias_params(types, element, vars);
            types.matrix_with_shape(element, shape)
        }
        Type::Sparsa(element, shape) => {
            let element = substitute_alias_params(types, element, vars);
            types.sparsa_with_shape(element, shape)
        }
        Type::Atomic(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.atomic(inner)
        }
        Type::Intervallum(inner, step) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.intervallum_with_step(inner, step)
        }
        Type::Option(inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.option(inner)
        }
        Type::Ref(mode, inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.reference(mode, inner)
        }
        Type::Alias(def, inner) => {
            let inner = substitute_alias_params(types, inner, vars);
            types.intern(Type::Alias(def, inner))
        }
        Type::Func(sig) => {
            let params = sig
                .params
                .into_iter()
                .map(|param| crate::ParamType {
                    ty: substitute_alias_params(types, param.ty, vars),
                    ..param
                })
                .collect();
            let ret = substitute_alias_params(types, sig.ret, vars);
            let err = sig.err.map(|err| substitute_alias_params(types, err, vars));
            types.function(crate::FuncSig {
                params,
                ret,
                err,
                ..sig
            })
        }
        // Size arguments are index terms, not type parameters. Substituting
        // them requires the separate size-argument machinery in type lowering.
        Type::Applied(base, args) => {
            let base = substitute_alias_params(types, base, vars);
            let args = args
                .into_iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(ty) => {
                        radix_types::AppliedArg::Type(substitute_alias_params(types, ty, vars))
                    }
                    radix_types::AppliedArg::Size(size) => radix_types::AppliedArg::Size(size),
                })
                .collect();
            types.intern(Type::Applied(base, args))
        }
        Type::Union(members) => {
            let members = members
                .into_iter()
                .map(|member| substitute_alias_params(types, member, vars))
                .collect();
            types.intern(Type::Union(members))
        }
        Type::Intersection(members) => {
            let members = members
                .into_iter()
                .map(|member| substitute_alias_params(types, member, vars))
                .collect();
            types.intern(Type::Intersection(members))
        }
        Type::Tuple(elements) => {
            let elements = elements
                .into_iter()
                .map(|element| substitute_alias_params(types, element, vars))
                .collect();
            types.intern(Type::Tuple(elements))
        }
        _ => ty,
    }
}

/// Rebuild supported bounded carriers with independent capacity inference holes.
///
/// Alias use sites share an interned body. A direct `IndexExpr::Infer` capacity
/// must be freshened so solving one use of an alias such as `ascii<_>` does not
/// constrain every other use. Each visited capacity occurrence gets its own
/// variable and index entry in `types`; non-hole capacities retain their IDs.
/// There is deliberately no old-to-new variable map: repeated occurrences of
/// one stored hole become independent holes, not a shared new constraint.
/// Solved substitutions are not consulted; freshening tests the stored node.
///
/// The walk handles bounded ASCII, text, bytes, and arrays, plus element types
/// of ranged arrays and alias bodies. Ranged-array bounds are retained. All
/// other carriers are returned unchanged; it does not search arbitrary nested
/// types or holes inside compound index expressions. The result belongs to the
/// same type arena, whose allocations are the only effect.
///
/// # Panics
///
/// Panics if a traversed type or capacity index ID is outside `types`.
pub fn freshen_bounded_capacity_holes(types: &mut TypeTable, ty: TypeId) -> TypeId {
    match types.get(ty).clone() {
        Type::BoundedAscii { capacity } => {
            let capacity = freshen_index_infer(types, capacity);
            types.bounded_ascii(capacity)
        }
        Type::BoundedTextus { capacity } => {
            let capacity = freshen_index_infer(types, capacity);
            types.bounded_textus(capacity)
        }
        Type::BoundedOcteti { capacity } => {
            let capacity = freshen_index_infer(types, capacity);
            types.bounded_octeti(capacity)
        }
        Type::BoundedArray { element, capacity } => {
            let element = freshen_bounded_capacity_holes(types, element);
            let capacity = freshen_index_infer(types, capacity);
            types.bounded_array(element, capacity)
        }
        Type::RangedArray { element, min, max } => {
            let element = freshen_bounded_capacity_holes(types, element);
            types.ranged_array(element, min, max)
        }
        Type::Alias(def, inner) => {
            let inner = freshen_bounded_capacity_holes(types, inner);
            types.intern(Type::Alias(def, inner))
        }
        _ => ty,
    }
}

/// Replace a root hole only; symbolic capacities and their children are shared.
fn freshen_index_infer(types: &mut TypeTable, id: IndexId) -> IndexId {
    if matches!(types.get_index(id), IndexExpr::Infer(_)) {
        let var = types.fresh_index_infer_var();
        types.intern_index(IndexExpr::Infer(var))
    } else {
        id
    }
}
