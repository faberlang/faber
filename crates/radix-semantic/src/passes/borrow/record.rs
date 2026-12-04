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
        let (root, _) = Self::place_key(place)?;
        let mut root_expr = place;
        while let HirExpressionKind::Field(object, _) = &root_expr.kind {
            root_expr = object;
        }
        Some((root, self.record_def_id(root_expr.ty?)?))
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
        if left.tensor && right.tensor {
            return !(left.mutable || right.mutable);
        }
        if !left.tensor
            && !right.tensor
            && !self.is_aliasing_type(left.ty)
            && !self.is_aliasing_type(right.ty)
        {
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
        let Some((_, fields)) = self.record_literal(expr) else {
            return;
        };
        for (name, value) in fields {
            prefix.push(name);
            if self.record_literal(value).is_some() {
                self.collect_record_literal_rows(prefix, value, out);
            } else {
                let prov = match self.record_value_places(value) {
                    Some(places) => FieldProvenance::Known(places),
                    None => FieldProvenance::Unknown,
                };
                out.push((prefix.clone(), prov));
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
            let prov = match self.record_value_places(value) {
                Some(places) => FieldProvenance::Known(places),
                None => FieldProvenance::Unknown,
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
