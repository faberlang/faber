//! Concrete applications of generic genera admitted by the C emitter.
//!
//! The table is built from the analyzed type arena before emission. It owns deterministic
//! synthetic genus identities and the substitutions needed to lay out fields, plus one
//! synthetic method identity per declared method and concrete instance. Unsupported,
//! unresolved, and size-argument applications are deliberately absent, and so is a nested
//! application whose own concrete instance the arena never yields. This module does not
//! mutate semantic types or infer missing arguments.
//! WHY: C genus tags reserve sixteen payload bits, so synthetic IDs must stay in that window.
//! WHY: instance discovery is type-arena ordered to make layout names and output deterministic.

use crate::error::not_yet;
use handroll::FxHashMap;
use radix_hir::{DefId, HirItemKind, HirModule};
use radix_lexer::Symbol;
use radix_types::{AppliedArg, Type, TypeId, TypeTable};

/// Identity of one concrete generic genus layout.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct InstanceKey {
    /// Source genus declaration.
    pub(crate) base: DefId,
    /// Concrete type arguments, with top-level aliases peeled.
    pub(crate) args: Vec<TypeId>,
}

type Substitution = Vec<(Symbol, TypeId)>;
type InstanceEntry = (DefId, InstanceKey, Substitution);

/// Deterministic concrete layouts in first-seen type-arena order.
#[derive(Debug)]
pub(crate) struct InstanceTable {
    by_key: FxHashMap<InstanceKey, DefId>,
    by_id: Vec<InstanceEntry>,
    generic_bases: FxHashMap<DefId, Vec<Symbol>>,
    /// Per-instance copies of each declared method, by `(method, instance)`.
    methods: FxHashMap<(DefId, DefId), DefId>,
    /// Next free synthetic identity, allocated downward; `collect` sets it and the
    /// default names the first identity a call-discovered instance may take.
    next_free: u32,
}

impl Default for InstanceTable {
    fn default() -> Self {
        Self {
            by_key: FxHashMap::default(),
            by_id: Vec::new(),
            generic_bases: FxHashMap::default(),
            methods: FxHashMap::default(),
            next_free: 0xffff,
        }
    }
}

impl InstanceTable {
    /// Collect safe, fully concrete generic genus applications.
    pub(crate) fn collect(
        hir: &HirModule,
        types: &TypeTable,
    ) -> Result<Self, radix_codegen_shared::CodegenError> {
        let mut table = Self::default();
        let mut largest_real = 0;
        let mut base_methods: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
        for item in &hir.items {
            largest_real = largest_real.max(item.def_id.0);
            if let HirItemKind::Struct(genus) = &item.kind
                && !genus.type_params.is_empty()
            {
                table.generic_bases.insert(
                    item.def_id,
                    genus.type_params.iter().map(|p| p.name).collect(),
                );
                base_methods.insert(
                    item.def_id,
                    genus.methods.iter().map(|method| method.def_id).collect(),
                );
            }
        }
        let mut next = 0xffffu32;
        // A nested application (`Genus<Genus<T>>`) names its argument's instance, so an
        // outer layout can only be collected after the inner one is. The arena walk
        // repeats until a pass adds nothing; every pass keeps arena order, so layout
        // names and numbering stay deterministic.
        loop {
            let mut grew = false;
            for ty in types.types() {
                let Type::Applied(base, args) = ty else {
                    continue;
                };
                let base = peel_alias(types, *base);
                let Type::Struct(base_id) = types.get(base) else {
                    continue;
                };
                let Some(params) = table.generic_bases.get(base_id) else {
                    continue;
                };
                if args.len() != params.len() {
                    continue;
                }
                let mut concrete = Vec::with_capacity(args.len());
                let mut rejected = false;
                for arg in args {
                    let AppliedArg::Type(arg) = arg else {
                        rejected = true;
                        break;
                    };
                    let arg = peel_alias(types, *arg);
                    if unsafe_argument(
                        types,
                        arg,
                        &table.generic_bases,
                        &mut Vec::new(),
                        &table.by_key,
                    ) {
                        rejected = true;
                        break;
                    }
                    concrete.push(arg);
                }
                if rejected {
                    continue;
                }
                let key = InstanceKey {
                    base: *base_id,
                    args: concrete,
                };
                if table.by_key.contains_key(&key) {
                    continue;
                }
                if next <= largest_real {
                    return Err(not_yet("generic genus instance id space"));
                }
                let id = DefId(next);
                next -= 1;
                let subst = params
                    .iter()
                    .copied()
                    .zip(key.args.iter().copied())
                    .collect();
                table.by_key.insert(key.clone(), id);
                table.by_id.push((id, key, subst));
                grew = true;
            }
            if !grew {
                break;
            }
        }
        // Method identities come after every layout identity, so adding a method
        // to one base cannot renumber another base's instances.
        for (id, key, _) in &table.by_id {
            let Some(methods) = base_methods.get(&key.base) else {
                continue;
            };
            for method in methods {
                if next <= largest_real {
                    return Err(not_yet("generic genus instance id space"));
                }
                table.methods.insert((*method, *id), DefId(next));
                next -= 1;
            }
        }
        table.next_free = next;
        Ok(table)
    }

    pub(crate) fn get(&self, key: &InstanceKey) -> Option<DefId> {
        self.by_key.get(key).copied()
    }
    /// The substitution that produced an instance layout, by its synthetic ID.
    pub(crate) fn subst(&self, id: DefId) -> Option<&[(Symbol, TypeId)]> {
        self.by_id
            .iter()
            .find(|(found, _, _)| *found == id)
            .map(|(_, _, subst)| subst.as_slice())
    }
    /// This instance's copy of `method`, or `None` for an ordinary method.
    pub(crate) fn method(&self, method: DefId, instance: DefId) -> Option<DefId> {
        self.methods.get(&(method, instance)).copied()
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = (DefId, &InstanceKey, &[(Symbol, TypeId)])> {
        self.by_id
            .iter()
            .map(|(id, key, subst)| (*id, key, subst.as_slice()))
    }
    pub(crate) fn number(&self, id: DefId) -> Option<usize> {
        self.by_id.iter().position(|(found, _, _)| *found == id)
    }
    pub(crate) fn is_generic(&self, base: DefId) -> bool {
        self.generic_bases.contains_key(&base)
    }

    /// The next synthetic identity an emitter-side discovery may allocate, downward.
    pub(crate) fn next_free(&self) -> u32 {
        self.next_free
    }
}

pub(crate) fn peel_alias(types: &TypeTable, mut id: TypeId) -> TypeId {
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    id
}

fn unsafe_argument(
    types: &TypeTable,
    id: TypeId,
    generic_bases: &FxHashMap<DefId, Vec<Symbol>>,
    seen: &mut Vec<TypeId>,
    collected: &FxHashMap<InstanceKey, DefId>,
) -> bool {
    if seen.contains(&id) {
        return false;
    }
    seen.push(id);
    let child = |child, seen: &mut Vec<TypeId>| {
        unsafe_argument(types, child, generic_bases, seen, collected)
    };
    match types.get(id) {
        Type::Param(_) | Type::Infer(_) => true,
        Type::Applied(base, args) => {
            let base = peel_alias(types, *base);
            if let Type::Struct(def) = types.get(base)
                && generic_bases.contains_key(def)
            {
                // A nested concrete application is admissible once its own instance
                // exists; until then this pass defers the outer layout rather than
                // rejecting it, and a pass that collects nothing ends the walk.
                let mut key_args = Vec::with_capacity(args.len());
                for arg in args {
                    let AppliedArg::Type(arg) = arg else {
                        return true;
                    };
                    let arg = peel_alias(types, *arg);
                    if unsafe_argument(types, arg, generic_bases, seen, collected) {
                        return true;
                    }
                    key_args.push(arg);
                }
                return !collected.contains_key(&InstanceKey {
                    base: *def,
                    args: key_args,
                });
            }
            args.iter().any(|arg| match arg {
                AppliedArg::Size(_) | AppliedArg::Policy(_) => true,
                AppliedArg::Type(arg) => child(*arg, seen),
            })
        }
        Type::Array(t)
        | Type::Queue(t)
        | Type::Stack(t)
        | Type::Set(t)
        | Type::Option(t)
        | Type::Ref(_, t)
        | Type::Alias(_, t)
        | Type::Promise(t)
        | Type::Cursor(t)
        | Type::Atomic(t)
        | Type::Range(t, _) => child(*t, seen),
        Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. }
        | Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparse(element, _) => child(*element, seen),
        Type::Map(a, b)
        | Type::Ledger(a, b)
        | Type::PromiseFailable(a, b)
        | Type::AsyncCursor(a, b) => child(*a, seen) || child(*b, seen),
        Type::Record(fields) => fields.values().any(|t| child(*t, seen)),
        Type::Union(fields) | Type::Tuple(fields) | Type::Intersection(fields) => {
            fields.iter().any(|t| child(*t, seen))
        }
        Type::Func(sig) => {
            child(sig.ret, seen)
                || sig.err.is_some_and(|t| child(t, seen))
                || sig.params.iter().any(|p| child(p.ty, seen))
        }
        _ => false,
    }
}

#[cfg(all(test, feature = "private-tests"))]
#[path = "instance_test.rs"]
mod tests;
