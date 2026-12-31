//! Module-wide memoized type-dependency cache backed by iterative Tarjan SCCs.
//!
//! Every reachable [`TypeId`] is expanded at most once regardless of how many
//! owners mention it. Mutually recursive types in one SCC share a single
//! complete summary, so results never depend on declaration or visit order.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_types::{
    AppliedArg, SemanticGenericParamDefault, SpaceRef, Type, TypeId, TypeParamConstraint, TypeTable,
};
use std::collections::BTreeSet;

const EMPTY_SUMMARY_ID: usize = 0;
const MISSING_SUMMARY_ID: usize = 1;

#[derive(Debug, Clone, Default)]
pub struct MemoizedTypeSummary {
    pub defs: Box<[DefId]>,
    pub missing_metadata: bool,
}

struct DirectTypeInfo {
    defs: Vec<DefId>,
    children: Vec<TypeId>,
    missing: bool,
}

struct ActiveFrame {
    ty: TypeId,
    info: DirectTypeInfo,
    next_child: usize,
}

#[derive(Default)]
struct TarjanState {
    next_index: u32,
    disc: FxHashMap<TypeId, u32>,
    low: FxHashMap<TypeId, u32>,
    on_stack: FxHashSet<TypeId>,
    tarjan_stack: Vec<TypeId>,
    pending: FxHashMap<TypeId, DirectTypeInfo>,
    call_stack: Vec<ActiveFrame>,
}

impl TarjanState {
    fn push(&mut self, types: &TypeTable, types_len: usize, ty: TypeId) {
        let idx = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        self.disc.insert(ty, idx);
        self.low.insert(ty, idx);
        self.tarjan_stack.push(ty);
        self.on_stack.insert(ty);
        let info = extract_direct_type_info(types, types_len, ty);
        self.call_stack.push(ActiveFrame {
            ty,
            info,
            next_child: 0,
        });
    }

    fn update_low(&mut self, ty: TypeId, candidate: u32) {
        if let Some(slot) = self.low.get_mut(&ty)
            && candidate < *slot
        {
            *slot = candidate;
        }
    }
}

/// Memoized `TypeId -> MemoizedTypeSummary` condensation for one type arena.
pub struct TypeDependencyCache<'a> {
    types: &'a TypeTable,
    types_len: usize,
    summary_of_type: Vec<Option<usize>>,
    summaries: Vec<MemoizedTypeSummary>,
}

impl<'a> TypeDependencyCache<'a> {
    pub fn new(types: &'a TypeTable) -> Self {
        let types_len = types.type_count();
        Self {
            types,
            types_len,
            summary_of_type: vec![None; types_len],
            summaries: vec![
                MemoizedTypeSummary {
                    defs: Box::new([]),
                    missing_metadata: false,
                },
                MemoizedTypeSummary {
                    defs: Box::new([]),
                    missing_metadata: true,
                },
            ],
        }
    }

    pub fn summary_for(&mut self, root: TypeId) -> &MemoizedTypeSummary {
        let sid = self.ensure_summary(root);
        &self.summaries[sid]
    }

    fn lookup_summary_id(&self, ty: TypeId) -> Option<usize> {
        self.summary_of_type.get(ty.0 as usize).copied().flatten()
    }

    fn ensure_summary(&mut self, root: TypeId) -> usize {
        if root.0 as usize >= self.types_len {
            return MISSING_SUMMARY_ID;
        }
        if let Some(sid) = self.summary_of_type[root.0 as usize] {
            return sid;
        }

        let mut st = TarjanState::default();
        st.push(self.types, self.types_len, root);

        while let Some(frame) = st.call_stack.last_mut() {
            if frame.next_child < frame.info.children.len() {
                let child = frame.info.children[frame.next_child];
                frame.next_child += 1;
                let parent_ty = frame.ty;

                if self.lookup_summary_id(child).is_some() {
                    continue;
                }
                if let Some(&child_disc) = st.disc.get(&child) {
                    if st.on_stack.contains(&child) {
                        st.update_low(parent_ty, child_disc);
                    }
                    continue;
                }
                st.push(self.types, self.types_len, child);
                continue;
            }

            let Some(done) = st.call_stack.pop() else {
                break;
            };
            let done_low = st.low.get(&done.ty).copied().unwrap_or(0);
            let done_disc = st.disc.get(&done.ty).copied().unwrap_or(0);
            if let Some(parent) = st.call_stack.last() {
                let parent_ty = parent.ty;
                st.update_low(parent_ty, done_low);
            }
            st.pending.insert(done.ty, done.info);

            if done_low == done_disc {
                let mut members = Vec::new();
                while let Some(member) = st.tarjan_stack.pop() {
                    st.on_stack.remove(&member);
                    members.push(member);
                    if member == done.ty {
                        break;
                    }
                }
                let sid = self.finalize_scc(&members, &mut st.pending);
                for member in members {
                    if let Some(slot) = self.summary_of_type.get_mut(member.0 as usize) {
                        *slot = Some(sid);
                    }
                }
            }
        }

        self.lookup_summary_id(root).unwrap_or(MISSING_SUMMARY_ID)
    }

    fn finalize_scc(
        &mut self,
        members: &[TypeId],
        pending: &mut FxHashMap<TypeId, DirectTypeInfo>,
    ) -> usize {
        let mut defs: BTreeSet<u32> = BTreeSet::new();
        let mut missing_metadata = false;
        for &member in members {
            let Some(node) = pending.remove(&member) else {
                missing_metadata = true;
                continue;
            };
            defs.extend(node.defs.into_iter().map(|d| d.0));
            missing_metadata |= node.missing;
            for child in node.children {
                if let Some(child_sid) = self.lookup_summary_id(child) {
                    let child_summary = &self.summaries[child_sid];
                    defs.extend(child_summary.defs.iter().map(|d| d.0));
                    missing_metadata |= child_summary.missing_metadata;
                }
            }
        }
        if defs.is_empty() {
            return if missing_metadata {
                MISSING_SUMMARY_ID
            } else {
                EMPTY_SUMMARY_ID
            };
        }
        let sid = self.summaries.len();
        self.summaries.push(MemoizedTypeSummary {
            defs: defs
                .into_iter()
                .map(DefId)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            missing_metadata,
        });
        sid
    }
}

fn push_child_checked(
    child: TypeId,
    types_len: usize,
    children: &mut Vec<TypeId>,
    missing: &mut bool,
) {
    if (child.0 as usize) < types_len {
        children.push(child);
    } else {
        *missing = true;
    }
}

fn collect_space_ref_deps(root: &SpaceRef, types_len: usize, out: &mut DirectTypeInfo) {
    let mut stack = vec![root];
    while let Some(space) = stack.pop() {
        match space {
            SpaceRef::Named(def_id) => out.defs.push(*def_id),
            SpaceRef::Specialize { base, args } => {
                stack.push(base);
                for arg in args {
                    if let AppliedArg::Type(id) = arg {
                        push_child_checked(*id, types_len, &mut out.children, &mut out.missing);
                    }
                }
            }
            SpaceRef::Refine { base, .. } | SpaceRef::Apply { base, .. } => stack.push(base),
            SpaceRef::Mapping {
                domain: left,
                codomain: right,
            }
            | SpaceRef::Binder {
                domain: left,
                body: right,
                ..
            }
            | SpaceRef::Binary { left, right, .. }
            | SpaceRef::Relation { left, right } => {
                stack.push(right);
                stack.push(left);
            }
        }
    }
}

fn extract_direct_type_info(types: &TypeTable, types_len: usize, ty: TypeId) -> DirectTypeInfo {
    let mut out = DirectTypeInfo {
        defs: Vec::new(),
        children: Vec::new(),
        missing: false,
    };
    let Some(node) = types.types().get(ty.0 as usize) else {
        out.missing = true;
        return out;
    };
    let push = |id: TypeId, out: &mut DirectTypeInfo| {
        push_child_checked(id, types_len, &mut out.children, &mut out.missing);
    };

    match node {
        Type::Struct(d) | Type::Enum(d) | Type::Interface(d) | Type::Space(d) => out.defs.push(*d),
        Type::Alias(d, inner) => {
            out.defs.push(*d);
            push(*inner, &mut out);
        }
        Type::Point(space) => collect_space_ref_deps(space, types_len, &mut out),
        Type::Field {
            domain, element, ..
        } => {
            collect_space_ref_deps(domain, types_len, &mut out);
            push(*element, &mut out);
        }
        Type::Array(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Range(inner, _)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::BoundedQueue { element: inner, .. }
        | Type::BoundedStack { element: inner, .. }
        | Type::Heap { element: inner, .. }
        | Type::Tensor(inner, _)
        | Type::Vector(inner, _)
        | Type::Matrix(inner, _)
        | Type::Sparse(inner, _) => push(*inner, &mut out),
        Type::PromiseFailable(a, b)
        | Type::AsyncCursor(a, b)
        | Type::Map(a, b)
        | Type::Ledger(a, b) => {
            push(*a, &mut out);
            push(*b, &mut out);
        }
        Type::Record(fields) => {
            let mut entries: Vec<_> = fields.iter().map(|(&sym, &id)| (sym.0, id)).collect();
            entries.sort_unstable_by_key(|(sym, _)| *sym);
            for (_, id) in entries {
                push(id, &mut out);
            }
        }
        Type::Func(sig) => {
            for tp in &sig.type_params {
                if let Some(SemanticGenericParamDefault::Type(id)) = tp.default {
                    push(id, &mut out);
                }
                match &tp.constraint {
                    TypeParamConstraint::OneOf(members) => {
                        for &id in members {
                            push(id, &mut out);
                        }
                    }
                    TypeParamConstraint::Implements(contracts) => {
                        for contract in contracts {
                            out.defs.push(contract.contract);
                            for &id in &contract.args {
                                push(id, &mut out);
                            }
                        }
                    }
                    TypeParamConstraint::Any
                    | TypeParamConstraint::Float
                    | TypeParamConstraint::Signed
                    | TypeParamConstraint::Unsigned
                    | TypeParamConstraint::Bits
                    | TypeParamConstraint::Word
                    | TypeParamConstraint::Page
                    | TypeParamConstraint::Decimal => {}
                }
            }
            for param in &sig.params {
                push(param.ty, &mut out);
            }
            push(sig.ret, &mut out);
            if let Some(err) = sig.err {
                push(err, &mut out);
            }
        }
        Type::Applied(base, args) => {
            push(*base, &mut out);
            for arg in args {
                if let AppliedArg::Type(id) = arg {
                    push(*id, &mut out);
                }
            }
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
            for &id in members {
                push(id, &mut out);
            }
        }
        Type::Primitive(_)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::SizedInstant(_)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::Pages { .. }
        | Type::TensorEdgePolicy(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Rational
        | Type::Error => {}
    }
    out
}
