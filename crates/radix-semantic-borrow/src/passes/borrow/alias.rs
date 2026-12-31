//! Storage aliasing, element provenance, record-field provenance, and overlap queries.
//!
//! Tracks which bindings share reference-model storage through `←` rebindings,
//! container literals, call-result provenance, and record-field writes. Call-site
//! argument borrows, `⇇` copy-into overlap checks, and kernel argument
//! exclusivity query this module's storage expansion and structural overlap rules.

use super::BorrowChecker;
use super::ISSUE_USE_WHILE_MUTABLY_BORROWED;
use super::state::{
    BindingFlags, BorrowKind, BorrowState, FieldProvenance, FieldRow, NonMutAlias, PlaceKey,
    Rebind, TrackedRegionBorrow,
};
use crate::{SemanticParamMode, Type, TypeId};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirExpression, HirExpressionKind, HirForMode};
use radix_intrinsics::lookup_method_for_type_id;
use radix_lexer::Symbol;
use std::collections::VecDeque;

#[derive(Clone, Copy)]
pub enum StorageAccess {
    Read,
    Mutate,
    /// Replacing a handle does not write through other names for that handle's old storage.
    RebindSlot,
    /// Query only immutable bounded views when mutating or moving their backing storage.
    MutateBoundedBacking,
}

impl BorrowChecker<'_> {
    /// The binding and field path of a named storage place (`out`, `self.buf`).
    /// `None` excludes indexes, dereferences, optional chains, and temporaries;
    /// this is intentionally narrower than the roots used for borrow state.
    pub fn place_key(expr: &HirExpression) -> Option<PlaceKey> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some((*def_id, Vec::new())),
            HirExpressionKind::Field(object, name) => {
                let (root, mut path) = Self::place_key(object)?;
                path.push(*name);
                Some((root, path))
            }
            _ => None,
        }
    }

    /// Longest field path from a named root before any index, deref, or
    /// non-null step (`st.b[0]` yields `(st, [b])`; `arr[0].b` yields `(arr, [])`).
    pub fn place_key_prefix(expr: &HirExpression) -> Option<PlaceKey> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some((*def_id, Vec::new())),
            HirExpressionKind::Field(object, name) => {
                if let Some((root, mut path)) = Self::place_key(object) {
                    path.push(*name);
                    Some((root, path))
                } else {
                    Self::root_def_id(object).map(|root| (root, Vec::new()))
                }
            }
            HirExpressionKind::Index(object, _)
            | HirExpressionKind::Deref(object)
            | HirExpressionKind::NonNull(object, _) => Self::place_key_prefix(object),
            _ => None,
        }
    }

    /// Collapse projections and non-null chains to their named base. `None`
    /// denotes an expression without a recognizable root, not an invalid HIR ID.
    pub fn root_def_id(expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
                Self::root_def_id(object)
            }
            HirExpressionKind::Deref(inner) | HirExpressionKind::NonNull(inner, _) => {
                Self::root_def_id(inner)
            }
            _ => None,
        }
    }

    /// Visit side inputs such as indexes and optional-call arguments without
    /// reading the base again: the caller applies its read/write/borrow demand
    /// to that root exactly once.
    pub fn check_projection_inputs(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Field(object, _) | HirExpressionKind::Deref(object) => {
                self.check_projection_inputs(object);
            }
            HirExpressionKind::Index(object, index) => {
                self.check_projection_inputs(object);
                self.check_expr(index);
            }
            HirExpressionKind::NonNull(object, chain) => {
                self.check_projection_inputs(object);
                match chain {
                    radix_hir::HirNonNullKind::Index(index) => self.check_expr(index),
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            self.check_expr(&arg.expr);
                        }
                    }
                    radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _)
                if self.is_container_element_read_method(receiver, *method, args.len())
                    || super::super::tensor_window::writable_window_receiver(
                        expr,
                        self.types,
                        self.interner,
                    )
                    .is_some() =>
            {
                self.check_projection_inputs(receiver);
                for arg in args {
                    self.check_expr(&arg.expr);
                }
            }
            _ => {}
        }
    }

    /// Recognize a tensor after peeling access/alias wrappers; absent type
    /// information is not sufficient to apply tensor-only restrictions.
    pub fn is_tensor_typed(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| {
            let (_, inner) = self.types.peel_access_marker(ty);
            matches!(
                self.types.get(inner),
                Type::Tensor(_, _) | Type::Field { .. }
            )
        })
    }

    /// A scalar or immutable value place stores a copy of the assigned value,
    /// so assigning into it from another place retains no borrow of the source
    /// (`a ← b` on two `mut int` or `mut string` parameters reads `b`; it does
    /// not borrow it).
    pub fn is_copy_assign_place(&self, target: &HirExpression) -> bool {
        target.ty.is_some_and(|ty| self.is_copy_assign_type(ty))
    }

    fn is_copy_assign_type(&self, ty: TypeId) -> bool {
        let (_, inner) = self.types.peel_access_marker(ty);
        if self.types.is_scalar_for_access_marker(inner) {
            return true;
        }
        match self.types.get(inner) {
            Type::Primitive(crate::Primitive::String | crate::Primitive::Ascii) => true,
            Type::Option(inner) | Type::Alias(_, inner) => self.is_copy_assign_type(*inner),
            _ => false,
        }
    }

    /// Whether an unmarked bind of `ty` names the source's storage. A
    /// register-class `vector`/`matrix` does not: `b ← a` copies, so a later
    /// lane write through the binding does not reach the source.
    pub fn is_aliasing_type(&self, ty: TypeId) -> bool {
        let (_, inner) = self.types.peel_access_marker(ty);
        if self.types.binds_by_sharing_through_option(inner) {
            return true;
        }
        match self.types.get(inner) {
            Type::Struct(_) | Type::Interface(_) | Type::Field { .. } => true,
            Type::Param(sym) if self.body.control.page_params.contains(sym) => true,
            Type::Option(inner) | Type::Alias(_, inner) => self.is_aliasing_type(*inner),
            _ => false,
        }
    }

    /// Whether a value of type `ty` shares storage when it is bound or listed
    /// (reference model); exclusive values and scalars copy.
    fn shares_storage(&self, ty: TypeId) -> bool {
        !self.types.is_exclusive_value(ty) && self.is_aliasing_type(ty)
    }

    /// Whether `rebind` replaces `local`'s provenance rather than unioning into it.
    pub fn is_must_rebind(&self, local: DefId, rebind: Rebind) -> bool {
        match rebind {
            Rebind::Fresh => true,
            Rebind::Must => !self.body.bindings.has_flag(local, BindingFlags::MUT_PARAM),
            Rebind::May => false,
        }
    }

    // Storage provenance is separate from availability: alias edges connect
    // possible shared objects, while move/borrow state remains on named roots.

    /// Record that a binding initialized from a place of an aliasing type
    /// shares that place's storage. `c ← a` makes `c` another name for `a`'s
    /// value, so `c` and `a` overlap for the call-site borrow rule and the
    /// `⇇` alias rule. Exclusive (`own`/`copy`) bindings use their acquisition
    /// rules instead of entering this table, and value types copy.
    ///
    /// Prefer the declared destination type, falling back to the initializer's.
    /// If both are absent, discovery stops without a missing-type diagnostic.
    /// The read-only-origin maps are cleared even for may-rebinds; only the
    /// ordinary storage and element maps retain earlier possibilities.
    pub fn note_bind_alias(
        &mut self,
        local: DefId,
        ty: Option<TypeId>,
        init: &HirExpression,
        rebind: Rebind,
    ) {
        let must = self.is_must_rebind(local, rebind);
        if must {
            self.clear_bind_provenance(local, rebind == Rebind::Must);
        }
        self.record_bind_record_provenance(local, ty, init, must);
        let elements = self.element_sources(init);
        if !elements.is_empty() {
            self.body
                .aliases
                .element_alias_roots
                .entry(local)
                .or_default()
                .extend(elements);
        }
        self.body.bindings.clear_nonmut_alias(local);
        let Some(ty) = ty.or(init.ty) else { return };
        if self.types.is_exclusive_value(ty) || !self.is_aliasing_type(ty) {
            return;
        }
        let (place, sources) = self.resolve_bind_alias_sources(init);
        if sources.is_empty() {
            return;
        }
        self.insert_expanded_bind_aliases(local, sources);
        if let Some((source, _)) = place {
            self.note_bind_nonmut_alias(local, source, init);
        }
    }

    /// Clear previous alias, element, and record-field provenance on a must-rebind.
    fn clear_bind_provenance(&mut self, local: DefId, detach_existing: bool) {
        self.body.aliases.bind_alias_roots.remove(&local);
        self.body.aliases.element_alias_roots.remove(&local);
        self.body.aliases.records.field_storage.remove(&local);
        self.body.aliases.records.field_elements.clear();
        self.body
            .aliases
            .records
            .unknown_field_provenance
            .remove(&local);
        if detach_existing {
            self.detach_storage_name(local);
        }
    }

    /// Update record-literal field rows or mark unknown field provenance for `local`.
    fn record_bind_record_provenance(
        &mut self,
        local: DefId,
        ty: Option<TypeId>,
        init: &HirExpression,
        must: bool,
    ) {
        if let Some((record, _)) = self.record_literal(init) {
            if must {
                self.body
                    .aliases
                    .records
                    .record_root_types
                    .insert(local, record);
            } else {
                self.body
                    .aliases
                    .records
                    .record_root_types
                    .entry(local)
                    .or_insert(record);
            }
            let mut prefix = Vec::new();
            let mut rows = Vec::new();
            self.collect_record_literal_rows(&mut prefix, init, &mut rows);
            let mut elements = Vec::new();
            self.collect_record_literal_elements(&mut Vec::new(), init, &mut elements);
            if must {
                self.body
                    .aliases
                    .records
                    .field_elements
                    .insert(local, elements);
            } else {
                self.body.aliases.records.field_elements.remove(&local);
            }
            let entry = self
                .body
                .aliases
                .records
                .field_storage
                .entry(local)
                .or_default();
            for (path, prov) in rows {
                Self::merge_field_row(entry, path, prov);
            }
            return;
        }
        if ty
            .or(init.ty)
            .is_some_and(|bound_ty| self.record_def_id(bound_ty).is_some())
        {
            self.body
                .aliases
                .records
                .unknown_field_provenance
                .insert(local);
        }
    }

    /// Determine the direct place (if any) and storage-place sources for `init`.
    fn resolve_bind_alias_sources(
        &mut self,
        init: &HirExpression,
    ) -> (Option<PlaceKey>, Vec<PlaceKey>) {
        // Zero-copy field view conversions (`tensor<T, [N]> ↦ field<D, T>`)
        // share their source tensor's backing storage root (`#4458`).
        let init = self.unwrap_field_view_conversion(init);
        let element_storage = self
            .element_read_root_def_id(init)
            .map(|root| self.element_storage_names(root))
            .unwrap_or_default();
        let place = if element_storage.is_empty() {
            Self::place_key(init)
        } else {
            None
        };
        if place.is_some() {
            self.seed_place_root(init);
        }
        let sources = if let Some(source) = place.clone() {
            vec![source]
        } else {
            let mut sources = self.call_result_sources(init);
            sources.extend(element_storage);
            sources.into_iter().map(|id| (id, Vec::new())).collect()
        };
        (place, sources)
    }

    /// Unwrap zero-copy `↦ field<...>` view conversions so field views retain
    /// alias provenance to their backing tensor storage.
    pub(super) fn unwrap_field_view_conversion<'e>(
        &self,
        mut expr: &'e HirExpression,
    ) -> &'e HirExpression {
        while let HirExpressionKind::Conversion {
            source,
            target: radix_hir::HirConversionTarget::Type(target),
            route: None,
            recovery: None,
            implicit: None,
            ..
        } = &expr.kind
        {
            let (_, inner) = self.types.peel_access_marker(*target);
            if matches!(self.types.get(inner), Type::Field { .. }) {
                expr = source;
            } else {
                break;
            }
        }
        expr
    }

    /// Expand `sources` through existing `bind_alias_roots` and merge into `local`'s row.
    fn insert_expanded_bind_aliases(&mut self, local: DefId, sources: Vec<PlaceKey>) {
        let mut roots = FxHashSet::default();
        for (source, path) in sources {
            if let Some(named) = self.body.aliases.bind_alias_roots.get(&source) {
                for (base_root, base_path) in named {
                    let mut combined = base_path.clone();
                    combined.extend(path.iter().copied());
                    roots.insert((*base_root, combined));
                }
            }
            roots.insert((source, path));
        }
        if let Some(prior) = self.body.aliases.bind_alias_roots.get(&local) {
            roots.extend(prior.iter().cloned());
        }
        self.body.aliases.bind_alias_roots.insert(local, roots);
    }

    /// Propagate non-`mut` tensor or aggregate read-only parameter origin from `source` to `local`.
    fn note_bind_nonmut_alias(&mut self, local: DefId, source: DefId, init: &HirExpression) {
        if self.is_tensor_typed(init) {
            if let Some(origin) = self.body.bindings.nonmut_tensor_origin(source)
                && origin != local
            {
                self.body
                    .bindings
                    .set_nonmut_alias(local, NonMutAlias::Tensor(origin));
            }
            return;
        }
        if let Some(origin) = self.body.bindings.nonmut_agg_origin(source)
            && origin != local
        {
            self.body
                .bindings
                .set_nonmut_alias(local, NonMutAlias::Aggregate(origin));
        }
    }

    /// An element binder of `for from xs` names an element of `xs`, so a
    /// read-only collection (a `const` local, a non-`mut` aggregate parameter,
    /// or an alias of one) makes the binder a read-only alias of that origin:
    /// const protects all the way down. A bare rebind of the binder is not a
    /// projection and stays legal.
    pub fn note_itera_binder_alias(
        &mut self,
        binding: DefId,
        mode: HirForMode,
        iter: &HirExpression,
        mutable: bool,
    ) {
        if !self.itera_element_can_alias(mode, iter) {
            return;
        }
        let Some(root) = Self::root_def_id(iter) else {
            return;
        };
        let is_const_local = self
            .body
            .bindings
            .has_flag(root, BindingFlags::IMMUTABLE_LOCAL);
        // A mutable element binder does not inherit this read-only alias
        // classification unless the collection is itself a const local.
        // That exception preserves deep const protection through iteration.
        if mutable && !is_const_local {
            return;
        }
        let origin = match self.body.bindings.nonmut_agg_origin(root) {
            Some(origin) => origin,
            None if is_const_local => root,
            None => return,
        };
        if origin != binding {
            self.body
                .bindings
                .set_nonmut_alias(binding, NonMutAlias::Aggregate(origin));
        }
    }

    /// Whether the binder of an `itera` over `iter` can hold shared storage.
    /// `de` binds an index or key. `ex` over a list, set or map binds an
    /// element or value, which must itself alias; any other iterable keeps the
    /// alias, since a scalar binder has no projection to write through.
    fn itera_element_can_alias(&self, mode: HirForMode, iter: &HirExpression) -> bool {
        if !matches!(mode, HirForMode::From) {
            return false;
        }
        let Some(ty) = iter.ty else { return true };
        let (_, inner) = self.types.peel_access_marker(ty);
        match self.types.get(inner) {
            Type::Array(element) | Type::Set(element) | Type::Map(_, element) => {
                self.is_aliasing_type(*element)
            }
            _ => true,
        }
    }

    /// The bindings whose storage the elements of a list or tuple literal
    /// share: each listed place of an aliasing type (with the bindings it
    /// already aliases), each listed call result's sources, and the elements
    /// of nested literals and spread places. Anything else is empty.
    fn element_sources(&self, init: &HirExpression) -> Vec<DefId> {
        let mut out = Vec::new();
        match &init.kind {
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    match element {
                        radix_hir::HirArrayElement::Expr(expr) => {
                            self.collect_element_sources(expr, &mut out);
                        }
                        radix_hir::HirArrayElement::Spread(expr) => {
                            self.collect_spread_element_sources(expr, &mut out);
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for expr in elements {
                    self.collect_element_sources(expr, &mut out);
                }
            }
            _ => {}
        }
        out
    }

    /// Append known element storage roots forwarded through a spread expression.
    fn collect_spread_element_sources(&self, expr: &HirExpression, out: &mut Vec<DefId>) {
        let Some((root, _)) = Self::place_key(expr) else {
            return;
        };
        for name in self.storage_names(root) {
            if let Some(roots) = self.body.aliases.element_alias_roots.get(&name) {
                out.extend(roots.iter().copied());
            }
        }
    }

    /// Flatten nested literals, but retain only typed storage-sharing elements.
    /// A plain place contributes all aliases; a call contributes possible
    /// result sources. Repetitions are harmless because consumers build sets.
    fn collect_element_sources(&self, expr: &HirExpression, out: &mut Vec<DefId>) {
        if matches!(
            expr.kind,
            HirExpressionKind::Array(_) | HirExpressionKind::Tuple(..)
        ) {
            out.extend(self.element_sources(expr));
            return;
        }
        if !expr.ty.is_some_and(|ty| self.shares_storage(ty)) {
            return;
        }
        match Self::place_key(expr) {
            Some((root, _)) => out.extend(self.storage_names(root)),
            None => out.extend(self.call_result_sources(expr)),
        }
    }

    /// The bindings an element read `xs[i]` (or a tuple position) can share
    /// storage with: the element aliases recorded for any name of the
    /// container's storage.
    fn element_storage_names(&self, root: DefId) -> FxHashSet<DefId> {
        let mut names = FxHashSet::default();
        for holder in self.storage_names(root) {
            let Some(roots) = self.body.aliases.element_alias_roots.get(&holder) else {
                continue;
            };
            for element in roots {
                names.extend(self.storage_names(*element));
            }
        }
        names
    }

    /// Reject an element read whose recorded element storage has a flagged
    /// mutable borrow, like reading that storage directly. This helper does not
    /// query region entries; the normal expression walk still checks the base.
    pub fn read_element_storage(&mut self, expr: &HirExpression) {
        let Some(root) = self.element_read_root_def_id(expr) else {
            return;
        };
        let borrowed = self.element_storage_names(root).into_iter().find(|name| {
            self.body
                .ledger
                .get(*name)
                .is_some_and(BorrowState::any_mutable)
        });
        if let Some(name) = borrowed {
            self.conflict(ISSUE_USE_WHILE_MUTABLY_BORROWED, name, expr.span);
        }
    }

    /// Whether `expr` reads an element (index, tuple projection, or a
    /// container's `apud` method) rather than naming a binding itself.
    fn element_read_root_def_id(&self, expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Field(..) | HirExpressionKind::Index(..) => Self::root_def_id(expr),
            HirExpressionKind::MethodCall(receiver, method, _, args, _)
                if self.is_container_element_read_method(receiver, *method, args.len()) =>
            {
                Self::root_def_id(receiver)
            }
            HirExpressionKind::Deref(inner) | HirExpressionKind::NonNull(inner, _) => {
                self.element_read_root_def_id(inner)
            }
            _ => None,
        }
    }

    /// Identify a registered container element read by its canonical intrinsic
    /// row, not by a localized spelling or a method name alone.
    pub fn is_container_element_read_method(
        &self,
        receiver: &HirExpression,
        method: Symbol,
        arity: usize,
    ) -> bool {
        receiver
            .ty
            .zip(self.interner.strings().get(method.0 as usize))
            .and_then(|(ty, name)| lookup_method_for_type_id(ty, self.types, name, arity))
            .is_some_and(|entry| {
                radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                    == Some(radix_intrinsics::IntrinsicId::At)
            })
    }

    /// Conservative call-result aliases inferred from parameter/result types.
    pub fn call_result_sources(&self, call: &HirExpression) -> Vec<DefId> {
        let Some(result) = call.ty else {
            return Vec::new();
        };
        if self.types.is_exclusive_value(result) || !self.is_aliasing_type(result) {
            return Vec::new();
        }
        let (params, args, returned_params) = match &call.kind {
            HirExpressionKind::Call(callee, _, args, _) => (
                self.call_params(callee),
                args,
                match &callee.kind {
                    HirExpressionKind::Path(def_id) => self.index.function_return_params(*def_id),
                    _ => None,
                },
            ),
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                let class = receiver.ty.and_then(|ty| self.receiver_class_def(ty));
                (
                    self.user_method_params(receiver, *method),
                    args,
                    class.and_then(|class| self.index.method_return_params(class, *method)),
                )
            }
            _ => return Vec::new(),
        };
        let Some(params) = params else {
            return Vec::new();
        };
        let carrier = self.alias_carrier(result);
        let mut sources = Vec::new();
        for (index, (arg, param)) in args.iter().zip(&params).enumerate() {
            if arg.spread {
                break;
            }
            if returned_params.is_some_and(|sources| !sources.contains(&index))
                || matches!(param.mode, SemanticParamMode::Move)
                || self.types.is_exclusive_value(param.ty)
                || !self.types.equals(self.alias_carrier(param.ty), carrier)
            {
                continue;
            }
            match Self::place_key(&arg.expr) {
                Some((root, _)) => sources.push(root),
                None => sources.extend(self.call_result_sources(&arg.expr)),
            }
        }
        sources
    }

    /// The storage-carrying type under access markers, aliases and `∪ nihil`.
    fn alias_carrier(&self, ty: TypeId) -> TypeId {
        let (_, mut inner) = self.types.peel_access_marker(ty);
        while let Type::Option(next) = self.types.get(inner) {
            inner = self.types.peel_access_marker(*next).1;
        }
        inner
    }

    /// `name` was rebound to a new place: the entries that named `name` keep
    /// naming its old storage, so one of them takes `name`'s place in the
    /// others and `name` leaves every entry.
    ///
    /// The lowest remaining holder ID supplies a deterministic representative.
    /// Without a holder, element rows simply forget `name`: there is no separate
    /// storage identity to preserve after its last binding name is detached.
    pub fn detach_storage_name(&mut self, name: DefId) {
        let mut holders: Vec<DefId> = self
            .body
            .aliases
            .bind_alias_roots
            .iter()
            .filter(|(holder, roots)| {
                **holder != name && roots.iter().any(|(root, _)| *root == name)
            })
            .map(|(holder, _)| *holder)
            .collect();
        let rep = holders.iter().min_by_key(|holder| holder.0).copied();
        for roots in self.body.aliases.element_alias_roots.values_mut() {
            if roots.remove(&name)
                && let Some(rep) = rep
            {
                roots.insert(rep);
            }
        }
        let field_rep = if rep.is_some() {
            None
        } else {
            self.find_field_storage_rep(name)
        };
        self.rewrite_field_storage_on_detach(name, rep, field_rep.as_ref());
        let Some(rep) = rep else {
            return;
        };
        holders.retain(|holder| *holder != rep);
        self.rewrite_bind_aliases_on_detach(name, rep, &holders);
    }

    /// Deterministic lowest `(holder, field_path)` representative when no
    /// direct binding aliases `name`, only record fields do.
    fn find_field_storage_rep(&self, name: DefId) -> Option<PlaceKey> {
        self.body
            .aliases
            .records
            .field_storage
            .iter()
            .flat_map(|(holder, rows)| {
                rows.iter().filter_map(move |(row_path, prov)| match prov {
                    FieldProvenance::Known(places)
                        if places.iter().any(|(root, _)| *root == name) =>
                    {
                        Some((*holder, row_path.clone()))
                    }
                    _ => None,
                })
            })
            .min_by(|(h1, p1), (h2, p2)| {
                (h1.0, p1.iter().map(|s| s.0).collect::<Vec<_>>())
                    .cmp(&(h2.0, p2.iter().map(|s| s.0).collect::<Vec<_>>()))
            })
    }

    /// Rewrite or prune `field_storage` references to a detached binding `name`.
    fn rewrite_field_storage_on_detach(
        &mut self,
        name: DefId,
        rep: Option<DefId>,
        field_rep: Option<&PlaceKey>,
    ) {
        for (holder, rows) in &mut self.body.aliases.records.field_storage {
            for (row_path, prov) in rows.iter_mut() {
                let FieldProvenance::Known(places) = prov else {
                    continue;
                };
                Self::rewrite_field_places_on_detach(
                    *holder, row_path, places, name, rep, field_rep,
                );
            }
        }
    }

    /// Rewrite one field row's provenance list after detaching `name`.
    fn rewrite_field_places_on_detach(
        holder: DefId,
        row_path: &[Symbol],
        places: &mut Vec<PlaceKey>,
        name: DefId,
        rep: Option<DefId>,
        field_rep: Option<&PlaceKey>,
    ) {
        if let Some(rep) = rep {
            for place in places.iter_mut() {
                if place.0 == name {
                    place.0 = rep;
                }
            }
            return;
        }
        let Some((rep_root, rep_path)) = field_rep else {
            places.retain(|place| place.0 != name);
            return;
        };
        if holder == *rep_root && row_path == rep_path.as_slice() {
            places.retain(|place| place.0 != name);
            return;
        }
        for place in places.iter_mut() {
            if place.0 == name {
                let mut combined = rep_path.clone();
                combined.extend(place.1.iter().copied());
                *place = (*rep_root, combined);
            }
        }
    }

    /// Rewrite remaining `bind_alias_roots` holders to point at `rep` instead of `name`.
    fn rewrite_bind_aliases_on_detach(&mut self, name: DefId, rep: DefId, holders: &[DefId]) {
        for holder in holders {
            let Some(roots) = self.body.aliases.bind_alias_roots.get_mut(holder) else {
                continue;
            };
            let updated: FxHashSet<PlaceKey> = roots
                .iter()
                .map(|(root, path)| {
                    if *root == name {
                        (rep, path.clone())
                    } else {
                        (*root, path.clone())
                    }
                })
                .collect();
            *roots = updated;
        }
        if let Some(roots) = self.body.aliases.bind_alias_roots.get_mut(&rep) {
            roots.retain(|(root, _)| *root != name);
        }
    }

    /// The bindings whose storage a binding names: itself plus every binding
    /// that names the same storage (walking forward and reverse alias edges).
    pub fn storage_names(&self, def_id: DefId) -> FxHashSet<DefId> {
        let mut names = FxHashSet::default();
        let mut pending = vec![def_id];
        names.insert(def_id);
        while let Some(name) = pending.pop() {
            if let Some(roots) = self.body.aliases.bind_alias_roots.get(&name) {
                for (root, _) in roots {
                    if names.insert(*root) {
                        pending.push(*root);
                    }
                }
            }
            for (holder, roots) in &self.body.aliases.bind_alias_roots {
                if roots.iter().any(|(root, _)| *root == name) && names.insert(*holder) {
                    pending.push(*holder);
                }
            }
        }
        names
    }

    /// Walk outgoing `bind_alias_roots` edges from `(cur_root, cur_path)`,
    /// prepending each alias base path ahead of `cur_path`.
    fn expand_forward_alias_places(
        &self,
        cur_root: DefId,
        cur_path: &[Symbol],
        search: &mut StoragePlaceSearch,
    ) {
        let Some(roots) = self.body.aliases.bind_alias_roots.get(&cur_root) else {
            return;
        };
        for (base_root, base_path) in roots {
            if search.collapsed_roots.contains(base_root) {
                continue;
            }
            let mut next_path = base_path.clone();
            next_path.extend(cur_path.iter().copied());
            search.enqueue((*base_root, next_path));
        }
    }

    /// Walk incoming `bind_alias_roots` edges targeting `cur_root`, translating
    /// any structurally overlapping path onto each aliasing holder.
    fn expand_reverse_alias_places(
        &self,
        cur_root: DefId,
        cur_path: &[Symbol],
        search: &mut StoragePlaceSearch,
    ) {
        for (holder, roots) in &self.body.aliases.bind_alias_roots {
            if search.collapsed_roots.contains(holder) {
                continue;
            }
            for (base_root, base_path) in roots {
                if *base_root != cur_root
                    || !self.same_root_structurally_overlaps(cur_root, cur_path, base_path)
                {
                    continue;
                }
                let holder_path = cur_path
                    .strip_prefix(base_path.as_slice())
                    .map_or_else(Vec::new, <[Symbol]>::to_vec);
                search.enqueue((*holder, holder_path));
            }
        }
    }

    /// Append `suffix` onto every known provenance target and enqueue each
    /// resulting place within the path-length and cardinality caps.
    fn expand_known_field_targets(
        targets: &[PlaceKey],
        suffix: &[Symbol],
        search: &mut StoragePlaceSearch,
    ) {
        for (target_root, target_path) in targets {
            if search.collapsed_roots.contains(target_root) {
                continue;
            }
            let mut next_path = target_path.clone();
            next_path.extend(suffix.iter().copied());
            search.enqueue((*target_root, next_path));
        }
    }

    /// Walk recorded `field_storage` provenance rows for `cur_root`, expanding
    /// both deeper projections under a recorded field and enclosing record
    /// places whose fields point to known storage targets.
    fn expand_field_storage_places(
        &self,
        cur_root: DefId,
        cur_path: &[Symbol],
        search: &mut StoragePlaceSearch,
    ) {
        let Some(rows) = self.body.aliases.records.field_storage.get(&cur_root) else {
            return;
        };
        for (row_path, prov) in rows {
            if let Some(suffix) = cur_path.strip_prefix(row_path.as_slice()) {
                match prov {
                    FieldProvenance::Known(targets) => {
                        Self::expand_known_field_targets(targets, suffix, search);
                    }
                    FieldProvenance::Unknown => {
                        search.collapse_root(cur_root);
                    }
                }
            } else if row_path.starts_with(cur_path)
                && let FieldProvenance::Known(targets) = prov
            {
                Self::expand_known_field_targets(targets, &[], search);
            }
        }
    }

    /// The storage places that overlap `place`, walking `bind_alias_roots`
    /// forward and backward (preserving field paths) and `field_storage`
    /// forward (so record fields and local bindings of record fields resolve to
    /// the storage they hold, and whole records include their fields' storage).
    pub fn storage_places(&self, place: &PlaceKey) -> FxHashSet<PlaceKey> {
        let mut search = StoragePlaceSearch::default();
        search.enqueue(place.clone());
        while let Some((cur_root, cur_path)) = search.pending.pop_front() {
            if cur_path.is_empty() {
                if !search.expanded_empty_roots.insert(cur_root) {
                    continue;
                }
            } else if search.global_collapsed || search.collapsed_roots.contains(&cur_root) {
                continue;
            }
            self.expand_forward_alias_places(cur_root, &cur_path, &mut search);
            self.expand_reverse_alias_places(cur_root, &cur_path, &mut search);
            self.expand_field_storage_places(cur_root, &cur_path, &mut search);
        }
        search.places
    }

    /// The place whose live borrow conflicts with a use, write or new borrow
    /// of `place` by `acting`.
    pub fn conflicting_borrow_on_place(
        &self,
        place: &PlaceKey,
        acting: DefId,
        access: StorageAccess,
    ) -> Option<DefId> {
        let target_places = self.storage_places(place);
        let mut checked_roots = FxHashSet::default();
        for (name, _) in &target_places {
            if !checked_roots.insert(*name) {
                continue;
            }
            let Some(state) = self.body.ledger.get(*name) else {
                continue;
            };
            if let Some(conflict) =
                self.state_conflicts_with_places(*name, state, &target_places, acting, access)
            {
                return Some(conflict);
            }
        }
        // A borrow recorded on a record root (such as `p.a`) also covers the
        // storage places its fields hold (such as `t` when `p = Pair { a = t }`).
        for (rec_root, rows) in &self.body.aliases.records.field_storage {
            let Some(state) = self.body.ledger.get(*rec_root) else {
                continue;
            };
            if state.has_no_borrows(matches!(access, StorageAccess::Read))
                || !self.record_rows_overlap_targets(*rec_root, rows, &target_places)
            {
                continue;
            }
            if let Some(conflict) =
                self.state_conflicts_with_places(*rec_root, state, &target_places, acting, access)
            {
                return Some(conflict);
            }
        }
        None
    }

    /// Whether any row of `rec_root`'s `field_storage` overlaps `target_places`.
    fn record_rows_overlap_targets(
        &self,
        rec_root: DefId,
        rows: &[FieldRow],
        target_places: &FxHashSet<PlaceKey>,
    ) -> bool {
        rows.iter().any(|(row_path, _)| {
            self.place_sets_overlap(
                target_places,
                &self.storage_places(&(rec_root, row_path.clone())),
            )
        })
    }

    /// Check whether `state` carries a conflicting whole-root, field, or live
    /// region borrow, including immutable bounded views of aliased storage.
    fn state_conflicts_with_places(
        &self,
        root: DefId,
        state: &BorrowState,
        target_places: &FxHashSet<PlaceKey>,
        acting: DefId,
        access: StorageAccess,
    ) -> Option<DefId> {
        if !matches!(access, StorageAccess::MutateBoundedBacking) {
            let mutable_only = matches!(access, StorageAccess::Read);
            if state.whole.is_mutable() || (!mutable_only && state.whole.is_shared()) {
                return Some(root);
            }
            let field_conflict = state.field_borrows.iter().any(|(fb_path, fb_kind)| {
                (!mutable_only || matches!(fb_kind, BorrowKind::Mutable))
                    && self.place_sets_overlap(
                        target_places,
                        &self.storage_places(&(root, fb_path.clone())),
                    )
            });
            if field_conflict {
                return Some(root);
            }
        }
        state.region_borrows.iter().find_map(|tracked| {
            let conflicts = match (tracked.kind, access) {
                (BorrowKind::Mutable, StorageAccess::MutateBoundedBacking) => false,
                (BorrowKind::Mutable, _) => true,
                (
                    BorrowKind::Shared,
                    StorageAccess::Mutate | StorageAccess::MutateBoundedBacking,
                ) => self
                    .body
                    .aliases
                    .bounded_view_roots
                    .contains_key(&tracked.borrower),
                (BorrowKind::Shared, _) => false,
            };
            (tracked.borrower != acting
                && conflicts
                && self.region_overlaps_storage(tracked, target_places))
            .then_some(tracked.source)
        })
    }

    fn region_overlaps_storage(
        &self,
        tracked: &TrackedRegionBorrow,
        target_places: &FxHashSet<PlaceKey>,
    ) -> bool {
        self.tracked_region_live(tracked.source, &tracked.source_path, tracked.borrower)
            && self.place_sets_overlap(
                target_places,
                &self.storage_places(&(tracked.source, tracked.source_path.clone())),
            )
    }

    /// Find a live immutable view whose backing storage overlaps the place, including aliases.
    pub fn bounded_backing_conflict(&self, place: &PlaceKey) -> Option<DefId> {
        if self.body.aliases.bounded_view_roots.is_empty() {
            return None;
        }
        self.conflicting_borrow_on_place(place, place.0, StorageAccess::MutateBoundedBacking)
    }

    /// The storage names of a set of view-origin roots: every root plus the
    /// bindings aliasing it.
    pub fn storage_of_roots(&self, roots: &FxHashSet<DefId>) -> FxHashSet<DefId> {
        roots
            .iter()
            .flat_map(|root| self.storage_names(*root))
            .collect()
    }

    /// Call-site borrow of an argument place. Overlap is judged on storage,
    /// not on the argument's own binding: the borrow is registered against
    /// every storage place reachable from the argument (itself first).
    pub fn borrow_arg_storage(&mut self, expr: &HirExpression, kind: BorrowKind) {
        // A sized slice has no syntactic place of its own, but a direct
        // ref argument must still lend the backing root for the whole call.
        if (kind == BorrowKind::Mutable || self.value_window_receiver(expr).is_some())
            && let Some(root) = self.contiguous_window_root(expr)
        {
            self.check_projection_inputs(expr);
            self.borrow_arg_places(&(root, Vec::new()), kind, expr.span);
            return;
        }
        self.seed_place_root(expr);
        let element_storage = self
            .element_read_root_def_id(expr)
            .map(|root| self.element_storage_names(root))
            .unwrap_or_default();
        if element_storage.is_empty()
            && let Some(place) = Self::place_key(expr)
        {
            self.check_projection_inputs(expr);
            self.borrow_arg_places(&place, kind, expr.span);
            return;
        }
        let Some(root) = self
            .element_read_root_def_id(expr)
            .or_else(|| Self::root_def_id(expr))
        else {
            let before = self.errors.len();
            self.check_expr(expr);
            if self.errors.len() == before
                && kind == BorrowKind::Shared
                && expr.ty.is_some_and(|ty| {
                    self.types.is_bounded_buffer(ty)
                        || (self.types.is_ref_view(ty) && self.types.is_bounded_text(ty))
                        || super::super::borrow_region::unbounded_byte_ref(self.types, ty)
                })
                && let Some(places) = self
                    .regions
                    .and_then(|facts| facts.bounded_places(expr, true))
                    .or_else(|| super::super::borrow_region::bounded_ref_known_places(expr))
            {
                // A selected place or borrowed result has no syntactic root.
                // Lend each possible origin for the remaining arguments and
                // call. Unknown alternatives do not get a new lifetime here.
                let mut backing = Vec::new();
                for (view, path) in &places {
                    self.extend_bounded_argument_origins(*view, path, expr.span, &mut backing);
                }
                let mut seen = FxHashSet::default();
                for place in places.into_iter().chain(backing) {
                    if seen.insert(place.clone()) {
                        self.borrow_arg_places(&place, kind, expr.span);
                        if self.errors.len() != before {
                            break;
                        }
                    }
                }
            }
            return;
        };
        self.check_projection_inputs(expr);
        let names = self.collect_arg_storage_names(expr, root, element_storage);
        self.borrow_arg_root_and_aliases(expr, root, names, kind);
    }

    /// Reborrow a view's backing store past the view expression's own last use.
    fn extend_bounded_argument_origins(
        &self,
        view: DefId,
        path: &[Symbol],
        argument: radix_lexer::Span,
        places: &mut Vec<PlaceKey>,
    ) {
        let Some(roots) = self.body.aliases.bounded_view_roots.get(&view) else {
            return;
        };
        let mut roots: Vec<_> = roots.iter().copied().filter(|root| *root != view).collect();
        roots.sort_unstable_by_key(|root| root.0);
        for root in roots {
            let before = places.len();
            // Region uses distinguish two successive borrows of different
            // fields of one root. Only carry the borrow that reached this use.
            if let Some(facts) = self.regions {
                for region in facts
                    .regions_for(view)
                    .filter(|region| region.source == root)
                {
                    if region.last_uses.iter().any(|usage| {
                        argument.start <= usage.span.start && usage.span.end <= argument.end
                    }) {
                        let mut backing = region.source_path.clone();
                        backing.extend_from_slice(path);
                        places.push((root, backing));
                    }
                }
            }
            if places.len() != before {
                continue;
            }
            if let Some(state) = self.body.ledger.get(root) {
                for borrow in &state.region_borrows {
                    if borrow.borrower == view {
                        let mut backing = borrow.source_path.clone();
                        backing.extend_from_slice(path);
                        places.push((root, backing));
                    }
                }
            }
            if places.len() == before {
                places.push((root, Vec::new()));
            }
        }
    }

    /// Collapse expanded storage places for one argument into a deterministic,
    /// non-self-overlapping list with `place.0` first.
    ///
    /// A single argument's own alias expansion can surface both a root and a
    /// strict descendant on that root (for example `(c, [])` and `(c, [hk])`
    /// from chained local aliases `c ← msg.st.config; spec ← c.hk`), or two
    /// structurally overlapping paths on the same root. Borrowing both in one
    /// call argument would conflict with itself.
    pub fn normalize_arg_borrow_places(
        &self,
        place: &PlaceKey,
        storage: FxHashSet<PlaceKey>,
    ) -> Vec<PlaceKey> {
        let mut sorted: Vec<PlaceKey> = storage.into_iter().collect();
        if !sorted.contains(place) {
            sorted.push(place.clone());
        }
        sorted.sort_unstable_by(|a, b| {
            let a_primary = a.0 != place.0;
            let b_primary = b.0 != place.0;
            a_primary
                .cmp(&b_primary)
                .then_with(|| a.0.0.cmp(&b.0.0))
                .then_with(|| a.1.len().cmp(&b.1.len()))
                .then_with(|| a.1.iter().map(|s| s.0).cmp(b.1.iter().map(|s| s.0)))
        });
        let mut normalized: Vec<PlaceKey> = Vec::with_capacity(sorted.len());
        for candidate in sorted {
            let covered = normalized.iter().any(|existing| {
                existing.0 == candidate.0
                    && self.same_root_structurally_overlaps(existing.0, &existing.1, &candidate.1)
            });
            if !covered {
                normalized.push(candidate);
            }
        }
        normalized
    }

    /// Borrow a field-path-aware argument place and every storage place reachable from it.
    fn borrow_arg_places(&mut self, place: &PlaceKey, kind: BorrowKind, span: radix_lexer::Span) {
        let storage = self.storage_places(place);
        let places = self.normalize_arg_borrow_places(place, storage);
        for (name, path) in places {
            if path.is_empty() {
                if !self.borrow_arg_name(name, kind, span) {
                    break;
                }
            } else {
                let before = self.errors.len();
                self.borrow_field_with(name, path, kind, span);
                if self.errors.len() != before {
                    break;
                }
            }
        }
    }

    /// Gather all root storage names associated with an element-read or record argument.
    fn collect_arg_storage_names(
        &self,
        expr: &HirExpression,
        root: DefId,
        element_storage: FxHashSet<DefId>,
    ) -> Vec<DefId> {
        let mut storage = self.storage_names(root);
        storage.extend(element_storage);
        let mut names = vec![root];
        names.extend(storage.into_iter().filter(|n| *n != root));
        if expr.ty.is_some_and(|ty| self.record_def_id(ty).is_some()) {
            for (place_root, _) in self.storage_places(&(root, Vec::new())) {
                if !names.contains(&place_root) {
                    names.push(place_root);
                }
            }
        }
        names
    }

    /// Borrow `root` (by field path when available) and each remaining storage alias.
    fn borrow_arg_root_and_aliases(
        &mut self,
        expr: &HirExpression,
        root: DefId,
        names: Vec<DefId>,
        kind: BorrowKind,
    ) {
        if let Some((_, path)) = Self::place_key(expr).filter(|(_, path)| !path.is_empty()) {
            let before = self.errors.len();
            self.borrow_field_with(root, path, kind, expr.span);
            if self.errors.len() != before {
                return;
            }
            for name in names.into_iter().skip(1) {
                if !self.borrow_arg_name(name, kind, expr.span) {
                    break;
                }
            }
            return;
        }
        for name in names {
            if !self.borrow_arg_name(name, kind, expr.span) {
                break;
            }
        }
    }

    /// One whole-name borrow of an argument's storage: `false` when it reported.
    fn borrow_arg_name(&mut self, name: DefId, kind: BorrowKind, span: radix_lexer::Span) -> bool {
        let before = self.errors.len();
        match kind {
            BorrowKind::Shared => self.borrow_shared_with(name, None, span),
            BorrowKind::Mutable => self.borrow_mut_with(name, None, span),
        }
        self.errors.len() == before
    }

    /// The places a `⇇` value reads through: the value itself when it is a
    /// named place, the receiver place of a view chain, or the view origins.
    fn copy_into_value_places(&self, value: &HirExpression, out: &mut Vec<PlaceKey>) {
        if let HirExpressionKind::Path(def_id) = &value.kind
            && let Some(roots) = self.body.aliases.tensor_view_roots.get(def_id)
        {
            out.extend(roots.iter().map(|root| (*root, Vec::new())));
            return;
        }
        if let Some(key) = Self::place_key(value) {
            out.push(key);
            return;
        }
        if self.value_window_receiver(value).is_none()
            && let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &value.kind
            && self
                .tensor_view_method(receiver, *method, args.len())
                .is_some_and(Self::is_view_method)
        {
            self.copy_into_value_places(receiver, out);
            return;
        }
        out.extend(
            self.tensor_view_origins(value)
                .into_iter()
                .map(|root| (root, Vec::new())),
        );
    }

    /// Whether writing `target` can change what `value` reads.
    pub fn copy_into_overlaps(&self, target: &PlaceKey, value: &HirExpression) -> bool {
        let mut places = Vec::new();
        self.copy_into_value_places(value, &mut places);
        let target_places = self.storage_places(target);
        places.iter().any(|place| {
            let value_places = self.storage_places(place);
            target_places.iter().any(|a| {
                value_places.iter().any(|b| {
                    if a.0 != b.0 {
                        return false;
                    }
                    let shared = a.1.len().min(b.1.len());
                    a.1[..shared] == b.1[..shared]
                })
            })
        })
    }
}

/// Bounded BFS state for [`BorrowChecker::storage_places`].
///
/// WHY: `(root, [])` structurally overlaps every `(root, path)`, so once a
/// root widens to its whole-root entry (from an empty query,
/// `FieldProvenance::Unknown`, path depth, per-root path cardinality, or the
/// global non-empty specialization cap), non-empty paths on that root are
/// pruned and never expanded again. This eliminates exponential `O(k^32)`
/// growth on branching alias/field cycles while preserving every reachable root.
#[derive(Default)]
struct StoragePlaceSearch {
    places: FxHashSet<PlaceKey>,
    pending: VecDeque<PlaceKey>,
    collapsed_roots: FxHashSet<DefId>,
    expanded_empty_roots: FxHashSet<DefId>,
    non_empty_paths_per_root: FxHashMap<DefId, usize>,
    non_empty_insertions: usize,
    global_collapsed: bool,
}

impl StoragePlaceSearch {
    /// Maximum field-path depth expanded before widening a root to `(root, [])`.
    const MAX_STORAGE_PLACE_PATH_LEN: usize = 32;

    /// Maximum distinct non-empty field paths tracked for one root before
    /// collapsing that root conservatively to `(root, [])`.
    const MAX_STORAGE_PATHS_PER_ROOT: usize = 32;

    /// Maximum total non-empty places inserted across all roots before
    /// collapsing active and newly reached roots to `(root, [])`.
    const MAX_STORAGE_NON_EMPTY_PLACES: usize = 256;

    /// Widen `root` to `(root, [])`, pruning its non-empty specializations and
    /// queuing `(root, [])` once for outgoing-edge expansion.
    fn collapse_root(&mut self, root: DefId) {
        if !self.collapsed_roots.insert(root) {
            return;
        }
        if self.non_empty_paths_per_root.remove(&root).is_some() {
            self.places
                .retain(|(candidate_root, path)| *candidate_root != root || path.is_empty());
        }
        let empty = (root, Vec::new());
        self.places.insert(empty.clone());
        if !self.expanded_empty_roots.contains(&root) {
            self.pending.push_back(empty);
        }
    }

    /// Widen every root with specialized non-empty paths to `(root, [])` once
    /// the global non-empty specialization cap is exceeded.
    fn collapse_all_non_empty(&mut self) {
        self.global_collapsed = true;
        let roots: Vec<DefId> = self.non_empty_paths_per_root.keys().copied().collect();
        for root in roots {
            self.collapsed_roots.insert(root);
            let empty = (root, Vec::new());
            self.places.insert(empty.clone());
            if !self.expanded_empty_roots.contains(&root) {
                self.pending.push_back(empty);
            }
        }
        self.non_empty_paths_per_root.clear();
        self.places.retain(|(_, path)| path.is_empty());
    }

    /// Record a candidate storage place, collapsing to `(root, [])` when the
    /// path is empty, already subsumed, too deep, or exceeds cardinality caps.
    fn enqueue(&mut self, place: PlaceKey) {
        let (root, path) = place;
        if path.is_empty()
            || self.global_collapsed
            || self.collapsed_roots.contains(&root)
            || path.len() > Self::MAX_STORAGE_PLACE_PATH_LEN
        {
            self.collapse_root(root);
            return;
        }
        let key = (root, path);
        if !self.places.insert(key.clone()) {
            return;
        }
        let root_count = self.non_empty_paths_per_root.entry(root).or_insert(0);
        *root_count += 1;
        self.non_empty_insertions += 1;
        if *root_count > Self::MAX_STORAGE_PATHS_PER_ROOT {
            self.collapse_root(root);
            return;
        }
        if self.non_empty_insertions > Self::MAX_STORAGE_NON_EMPTY_PLACES {
            self.collapse_all_non_empty();
            return;
        }
        self.pending.push_back(key);
    }
}
