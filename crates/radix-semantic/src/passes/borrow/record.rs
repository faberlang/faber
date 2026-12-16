//! Record-field storage provenance and sibling-path overlap classification.
//!
//! Tracks field-level storage rows for record roots constructed from literals
//! or updated via field writes, resolves struct definitions through aliases and
//! generic applications, and classifies whether divergent field paths on one
//! record root can structurally overlap.

use super::BorrowChecker;
use super::state::{FieldProvenance, FieldRow, PlaceKey, Rebind, RecordField};
use crate::{Type, TypeId};
use handroll::FxHashSet;
use radix_hir::{DefId, HirCallArg, HirExpression, HirExpressionKind};
use radix_lexer::Symbol;

/// Result of checking whether a record-field RHS is a transparent wrapper or branch.
enum WrapperPlaces {
    /// Matched a wrapper/branch form; inner `Option` is its resolved places (`None` = unknown).
    Resolved(Option<Vec<PlaceKey>>),
    /// Not a wrapper/branch form; inspect the expression directly.
    NotWrapper,
}

impl BorrowChecker<'_> {
    /// The struct `DefId` a record-shaped type names, following applied type
    /// arguments, aliases, access markers, and option wrappers.
    pub(super) fn record_def_id(&self, ty: TypeId) -> Option<DefId> {
        let (_, mut inner) = self.types.peel_access_marker(ty);
        loop {
            match self.types.get(inner) {
                Type::Struct(def_id) => return Some(*def_id),
                Type::Applied(base, _) => inner = *base,
                Type::Alias(_, next) => inner = *next,
                Type::Option(next) => inner = self.types.peel_access_marker(*next).1,
                _ => return None,
            }
        }
    }

    /// The indexed declaration of one record field.
    fn record_field(&self, record: DefId, name: Symbol) -> Option<&RecordField> {
        self.index
            .record_fields
            .get(&record)
            .and_then(|fields| fields.iter().find(|field| field.name == name))
    }

    /// The indexed record type of a named place's root, resolved from the
    /// root expression rather than from the record receiving the value.
    pub(super) fn place_root_record(&self, place: &HirExpression) -> Option<(DefId, DefId)> {
        let mut root_expr = place;
        loop {
            match &root_expr.kind {
                HirExpressionKind::Field(object, _)
                | HirExpressionKind::Index(object, _)
                | HirExpressionKind::Deref(object)
                | HirExpressionKind::NonNull(object, _) => root_expr = object,
                HirExpressionKind::Path(root) => {
                    return Some((*root, self.record_def_id(root_expr.ty?)?));
                }
                _ => return None,
            }
        }
    }

    /// Register the declared record type of a place's root so sibling paths
    /// on the root can be classified without falling back to conservative overlap.
    pub(super) fn seed_place_root(&mut self, expr: &HirExpression) {
        if let Some((root, record)) = self.place_root_record(expr) {
            self.body
                .aliases
                .records
                .record_root_types
                .entry(root)
                .or_insert(record);
        }
    }

    /// The record and `(field, value)` entries of a construction literal.
    pub(super) fn record_literal<'e>(
        &self,
        expr: &'e HirExpression,
    ) -> Option<(DefId, Vec<(Symbol, &'e HirExpression)>)> {
        match &expr.kind {
            HirExpressionKind::Struct(record, fields) => Some((
                *record,
                fields.iter().map(|(name, value)| (*name, value)).collect(),
            )),
            HirExpressionKind::Ascribe {
                target,
                entries: Some(entries),
                ..
            } => {
                let record = self.record_def_id(*target)?;
                let fields = entries
                    .iter()
                    .filter_map(|entry| match (&entry.key, entry.value.as_ref()) {
                        (radix_hir::HirObjectKey::Ident(name), Some(value)) => Some((*name, value)),
                        _ => None,
                    })
                    .collect();
                Some((record, fields))
            }
            _ => None,
        }
    }

    /// The record reached by walking `path` from `record`'s fields. `None`
    /// leaves a projection through an unindexed or non-record field unresolved.
    fn record_at_path(&self, record: DefId, path: &[Symbol]) -> Option<DefId> {
        let mut current = record;
        for name in path {
            let field = self.record_field(current, *name)?;
            current = self.record_def_id(field.ty)?;
        }
        Some(current)
    }

    /// Whether a store into the field at `path` shares the stored value's
    /// storage. Only aliasing (container/class) fields and tensor fields do;
    /// a copy-typed field such as `string` or `int` takes a fresh value, so
    /// its provenance row must not name the source: a spurious row would make
    /// a whole-record borrow reach unrelated bindings. A declared
    /// type parameter is classified from `concrete` (the store's instantiated
    /// field type, or the checked RHS when that is the same type). An
    /// unresolved parameter keeps the source. Unresolved shapes stay
    /// conservative and keep the source places.
    fn field_receives_shared_storage(
        &self,
        record: DefId,
        path: &[Symbol],
        concrete: Option<TypeId>,
    ) -> bool {
        let Some((leaf, prefix)) = path.split_last() else {
            return true;
        };
        let Some(container) = self.record_at_path(record, prefix) else {
            return true;
        };
        let Some(field) = self.record_field(container, *leaf) else {
            return true;
        };
        if field.tensor {
            return true;
        }
        self.field_type_shares_storage(field.ty, concrete)
    }

    /// Whether `declared` shares storage once a type parameter is instantiated.
    ///
    /// Page parameters already alias. Any other declared parameter uses
    /// `concrete` when that type is resolved: a `list` keeps the source and a
    /// proven copy such as `string` does not. A parameter, inference hole, or
    /// missing type stays sharing.
    fn field_type_shares_storage(&self, declared: TypeId, concrete: Option<TypeId>) -> bool {
        let (_, inner) = self.types.peel_access_marker(declared);
        if let Type::Param(sym) = self.types.get(inner)
            && !self.body.control.page_params.contains(&sym)
        {
            return self.resolved_storage_share(concrete).unwrap_or(true);
        }
        self.field_type_is_shared(declared)
    }

    /// Whether a concrete field type stores the source rather than a copy.
    /// An applied class (`Box<int>`) shares storage the same way a monomorphic
    /// class does: `is_aliasing_type` sees only a bare struct, while
    /// `record_def_id` already follows the application. Scalar and other
    /// copy-typed fields have no record definition and stay fresh.
    fn field_type_is_shared(&self, ty: TypeId) -> bool {
        self.is_aliasing_type(ty) || self.record_def_id(ty).is_some()
    }

    /// `Some` when `ty` is a resolved field instantiation; `None` when it is
    /// still a parameter or an inference hole.
    fn resolved_storage_share(&self, ty: Option<TypeId>) -> Option<bool> {
        let ty = ty?;
        let (_, mut inner) = self.types.peel_access_marker(ty);
        loop {
            match self.types.get(inner) {
                Type::Param(_) | Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => {
                    return None;
                }
                Type::Alias(_, next) | Type::Option(next) => {
                    inner = self.types.peel_access_marker(*next).1;
                }
                Type::Applied(base, _) if matches!(self.types.get(*base), Type::Param(_)) => {
                    return None;
                }
                _ => {
                    return Some(
                        matches!(self.types.get(inner), Type::Tensor(_, _))
                            || self.field_type_is_shared(ty),
                    );
                }
            }
        }
    }

    /// Whether two storage places can name overlapping storage.
    pub(super) fn places_overlap(&self, a: &PlaceKey, b: &PlaceKey) -> bool {
        let places_a = self.storage_places(a);
        let places_b = self.storage_places(b);
        self.place_sets_overlap(&places_a, &places_b)
    }

    /// Whether two expanded storage-place sets contain any overlapping pair.
    pub(super) fn place_sets_overlap(
        &self,
        a: &FxHashSet<PlaceKey>,
        b: &FxHashSet<PlaceKey>,
    ) -> bool {
        a.iter().any(|pa| {
            b.iter().any(|pb| {
                if pa.0 == pb.0 {
                    self.same_root_structurally_overlaps(pa.0, &pa.1, &pb.1)
                } else {
                    self.nonexclusive_parameter(pa.0) && self.nonexclusive_parameter(pb.0)
                }
            })
        })
    }

    /// Distinct non-exclusive parameters may designate the same caller storage.
    fn nonexclusive_parameter(&self, root: DefId) -> bool {
        self.body.bindings.param_usage(root).is_some_and(|usage| {
            !matches!(
                usage.mode,
                radix_hir::HirParamMode::Mut | radix_hir::HirParamMode::From
            ) && !matches!(
                usage.marker,
                Some(
                    crate::AccessMarker::Mut | crate::AccessMarker::Own | crate::AccessMarker::Copy
                )
            )
        })
    }

    /// Whether two field paths on the same root structurally overlap, before
    /// considering recorded `field_storage` provenance. Non-recursive so
    /// `storage_places` and `places_overlap` cannot cycle.
    pub(super) fn same_root_structurally_overlaps(
        &self,
        root: DefId,
        a: &[Symbol],
        b: &[Symbol],
    ) -> bool {
        let shared = a.len().min(b.len());
        if a[..shared] == b[..shared] {
            return true;
        }
        if self
            .body
            .aliases
            .records
            .unknown_field_provenance
            .contains(&root)
        {
            return true;
        }
        let Some(record) = self
            .body
            .aliases
            .records
            .record_root_types
            .get(&root)
            .copied()
        else {
            return true;
        };
        let diverge = a.iter().zip(b).position(|(x, y)| x != y).unwrap_or(shared);
        let Some(container) = self.record_at_path(record, &a[..diverge]) else {
            return true;
        };
        let (Some(left), Some(right)) = (
            self.record_field(container, a[diverge]),
            self.record_field(container, b[diverge]),
        ) else {
            return true;
        };
        if !left.tensor
            && !right.tensor
            && !self.field_type_is_shared(left.ty)
            && !self.field_type_is_shared(right.ty)
        {
            return false;
        }
        // Distinct fields of a class where at least one is writable (`mut`) are
        // structurally disjoint; actual aliasing is tracked via `field_storage`
        // provenance (`Pair { a = x, b = x }`, `p.a ← p.b`, or unknown
        // provenance). Two read-only (`let`) aliasing fields stay conservative
        // so an opaque read-only parameter cannot feed conflicting `mut` borrows.
        if left.mutable || right.mutable {
            return false;
        }
        true
    }

    /// Storage places a value can hand to a record field.
    fn record_value_places(&mut self, value: &HirExpression) -> Option<Vec<PlaceKey>> {
        if let WrapperPlaces::Resolved(places) = self.record_value_wrapper_places(value) {
            return places;
        }
        self.seed_place_root(value);
        let places = self.collect_direct_record_value_places(value);
        if !places.is_empty() {
            return Some(places);
        }
        self.fresh_record_value_places(value)
    }

    /// Handle transparent wrappers, branches, and coalescing for `record_value_places`.
    fn record_value_wrapper_places(&mut self, value: &HirExpression) -> WrapperPlaces {
        match &value.kind {
            HirExpressionKind::Marked {
                marker: radix_hir::HirArgMarker::Copy,
                ..
            } => WrapperPlaces::Resolved(Some(Vec::new())),
            HirExpressionKind::Marked { expr, .. }
            | HirExpressionKind::NonNull(expr, radix_hir::HirNonNullKind::Value) => {
                WrapperPlaces::Resolved(self.record_value_places(expr))
            }
            HirExpressionKind::Block(block) => WrapperPlaces::Resolved(
                block
                    .expr
                    .as_deref()
                    .and_then(|tail| self.record_value_places(tail)),
            ),
            HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => {
                let combined = (|| {
                    let mut places = self.record_value_places(left)?;
                    places.extend(self.record_value_places(right)?);
                    Some(places)
                })();
                WrapperPlaces::Resolved(combined)
            }
            HirExpressionKind::If {
                then_block,
                else_block,
                ..
            } => {
                let combined = (|| {
                    let mut places = then_block
                        .expr
                        .as_deref()
                        .and_then(|tail| self.record_value_places(tail))?;
                    if let Some(else_block) = else_block {
                        let else_places = else_block
                            .expr
                            .as_deref()
                            .and_then(|tail| self.record_value_places(tail))?;
                        places.extend(else_places);
                    }
                    Some(places)
                })();
                WrapperPlaces::Resolved(combined)
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                let combined = (|| {
                    let mut places = body
                        .expr
                        .as_deref()
                        .and_then(|tail| self.record_value_places(tail))?;
                    places.extend(self.record_value_places(default)?);
                    Some(places)
                })();
                WrapperPlaces::Resolved(combined)
            }
            _ => WrapperPlaces::NotWrapper,
        }
    }

    /// Gather named places, call-result sources, tensor views, and record-typed
    /// call arguments referenced by `value`.
    fn collect_direct_record_value_places(&self, value: &HirExpression) -> Vec<PlaceKey> {
        let mut places = Vec::new();
        if let Some(key) = Self::place_key(value) {
            places.push(key);
        } else if let Some(root) = Self::root_def_id(value) {
            places.push((root, Vec::new()));
        }
        for root in self.call_result_sources(value) {
            places.push((root, Vec::new()));
        }
        for root in self.tensor_view_origins(value) {
            places.push((root, Vec::new()));
        }
        let args: &[HirCallArg] = match &value.kind {
            HirExpressionKind::Call(_, _, args, _)
            | HirExpressionKind::MethodCall(_, _, _, args, _) => args,
            _ => &[],
        };
        for arg in args {
            if arg
                .expr
                .ty
                .is_none_or(|ty| self.record_def_id(ty).is_none())
            {
                continue;
            }
            if let Some(root) = Self::root_def_id(&arg.expr) {
                places.push((root, Vec::new()));
            }
        }
        places
    }

    /// Recognize known-fresh record-field RHS shapes that carry no aliasing places.
    ///
    /// A literal is fresh by construction: it names no binding, so a field
    /// initialized with one aliases nothing and must not fall through to
    /// `Unknown`, which would expand the field to its record root and make a
    /// single `in c.y` argument borrow both the field and its own root.
    fn fresh_record_value_places(&self, value: &HirExpression) -> Option<Vec<PlaceKey>> {
        match &value.kind {
            HirExpressionKind::Literal(_)
            | HirExpressionKind::Struct(..)
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Array(_)
            | HirExpressionKind::Tuple(_, _)
            | HirExpressionKind::Call(..)
            | HirExpressionKind::MethodCall(..) => Some(Vec::new()),
            HirExpressionKind::Conversion { source, .. }
                if self.has_tensor_value_type(value) && !self.has_tensor_value_type(source) =>
            {
                Some(Vec::new())
            }
            _ => None,
        }
    }

    /// Recursively collect field-provenance rows from a record literal (and
    /// any nested record literals inside its fields).
    pub(super) fn collect_record_literal_rows(
        &mut self,
        prefix: &mut Vec<Symbol>,
        expr: &HirExpression,
        out: &mut Vec<FieldRow>,
    ) {
        let Some((record, fields)) = self.record_literal(expr) else {
            return;
        };
        // `prefix` accumulates the path from the literal root; each literal's
        // own fields resolve against the tail relative to that literal, so a
        // nested literal never walks its container's path segments.
        let base = prefix.len();
        for (name, value) in fields {
            prefix.push(name);
            if self.record_literal(value).is_some() {
                self.collect_record_literal_rows(prefix, value, out);
            } else {
                // A copy-typed field stores a fresh value: its row names no
                // outside place even when the value is a named binding.
                let shares = self.field_receives_shared_storage(record, &prefix[base..], value.ty);
                let prov = match (shares, self.record_value_places(value)) {
                    (true, Some(places)) => FieldProvenance::Known(places),
                    (true, None) => FieldProvenance::Unknown,
                    (false, _) => FieldProvenance::Known(Vec::new()),
                };
                out.push((prefix.clone(), prov));
            }
            prefix.pop();
        }
    }

    /// Record only literal lists whose elements are all directly named places.
    /// Anything more complicated has unknown element storage.
    pub(super) fn collect_record_literal_elements(
        &self,
        prefix: &mut Vec<Symbol>,
        expr: &HirExpression,
        out: &mut Vec<FieldRow>,
    ) {
        let Some((_, fields)) = self.record_literal(expr) else {
            return;
        };
        for (name, value) in fields {
            prefix.push(name);
            if self.record_literal(value).is_some() {
                self.collect_record_literal_elements(prefix, value, out);
            } else if let HirExpressionKind::Array(elements) = &value.kind {
                let places: Option<Vec<_>> = elements
                    .iter()
                    .map(|element| match element {
                        radix_hir::HirArrayElement::Expr(expr)
                            if self.has_tensor_value_type(expr)
                                && self.tensor_view_origins(expr).is_empty() =>
                        {
                            Self::place_key(expr).filter(|(_, path)| path.is_empty())
                        }
                        _ => None,
                    })
                    .collect();
                if let Some(places) = places {
                    out.push((prefix.clone(), FieldProvenance::Known(places)));
                }
            }
            prefix.pop();
        }
    }

    /// Merge one field provenance update into an existing row list, unioning
    /// known storage places and letting `Unknown` win conservatively.
    pub(super) fn merge_field_row(
        rows: &mut Vec<FieldRow>,
        path: Vec<Symbol>,
        prov: FieldProvenance,
    ) {
        let Some((_, existing)) = rows.iter_mut().find(|(row_path, _)| *row_path == path) else {
            rows.push((path, prov));
            return;
        };
        match (existing, prov) {
            (FieldProvenance::Unknown, _) => {}
            (slot, FieldProvenance::Unknown) => *slot = FieldProvenance::Unknown,
            (FieldProvenance::Known(cur), FieldProvenance::Known(new_places)) => {
                for place in new_places {
                    if !cur.contains(&place) {
                        cur.push(place);
                    }
                }
            }
        }
    }

    /// Record the provenance a field write leaves in a field row. A must-rebind
    /// replaces any rows at or below `path`; a may-rebind (including writes to
    /// `mut` parameters) unions into the row while retaining prior storage.
    pub(super) fn note_field_write(
        &mut self,
        root: DefId,
        path: &[Symbol],
        value: &HirExpression,
        rebind: Rebind,
    ) {
        let mut updates = Vec::new();
        if self.record_literal(value).is_some() {
            let mut prefix = path.to_vec();
            self.collect_record_literal_rows(&mut prefix, value, &mut updates);
        } else {
            // A copy-typed field stores a fresh value: its row names no
            // outside place even when the value is a named binding.
            let shares = self
                .body
                .aliases
                .records
                .record_root_types
                .get(&root)
                .is_none_or(|record| self.field_receives_shared_storage(*record, path, value.ty));
            let prov = match (shares, self.record_value_places(value)) {
                (true, Some(places)) => FieldProvenance::Known(places),
                (true, None) => FieldProvenance::Unknown,
                (false, _) => FieldProvenance::Known(Vec::new()),
            };
            updates.push((path.to_vec(), prov));
        }
        let must = self.is_must_rebind(root, rebind);
        let rows = self
            .body
            .aliases
            .records
            .field_storage
            .entry(root)
            .or_default();
        if must {
            rows.retain(|(existing, _)| !existing.starts_with(path));
            for (row_path, prov) in updates {
                Self::merge_field_row(rows, row_path, prov);
            }
            return;
        }
        for (row_path, prov) in updates {
            Self::merge_may_field_row(rows, root, row_path, prov);
        }
    }

    /// Merge a single may-rebind field update, seeding the field's own prior
    /// place when no row existed yet.
    fn merge_may_field_row(
        rows: &mut Vec<FieldRow>,
        root: DefId,
        row_path: Vec<Symbol>,
        prov: FieldProvenance,
    ) {
        if rows.iter().any(|(existing, _)| *existing == row_path) {
            Self::merge_field_row(rows, row_path, prov);
            return;
        }
        let seeded = match prov {
            FieldProvenance::Known(mut places) => {
                let prior = (root, row_path.clone());
                if !places.contains(&prior) {
                    places.push(prior);
                }
                FieldProvenance::Known(places)
            }
            FieldProvenance::Unknown => FieldProvenance::Unknown,
        };
        rows.push((row_path, seeded));
    }
}
