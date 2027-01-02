//! Derive integer interval facts from checked HIR expressions and loop-entry witnesses.
//!
//! `flow_range` owns storage, interval algebra, joins, and mutation versions. This module
//! supplies guard refinements, binder seeds, and expression-range queries; `control`, `stmt`,
//! and loop/reduction checking choose when to apply them. Consumers in `flow_range_access`
//! and `flow_range_index` decide whether these facts discharge an access requirement. No
//! runtime check is removed here. Coordinate field reads from immutable space-iteration
//! binders can use the resolved axis domain; arbitrary point values do not establish membership.
//!
//! Queries use types, bindings, symbols, index substitutions, and range state from one checker
//! run. Guards require integer operands and at least one visible binding path. Loop endpoints
//! are interpreted as captured at entry: a direction is used only when numeric bounds prove
//! it, otherwise ascending and descending ranges are conservatively joined. List coordinates
//! get a live-length upper bound only for a named source; tensor/matrix coordinates use their
//! own resolved axes. Immutable plain-integer locals may inherit their initializer's range.
//!
//! Expression queries combine declared/value ranges with symbolic paths, live lengths, size
//! parameters, min/max, positive-divisor remainder, literal shifts, and finite addition or
//! multiplication over flow-refined operands. Literal declared/value-range endpoints and finite
//! binary arithmetic use the inclusive `[-2^62, 2^62]` envelope; witness-ended declared ranges
//! and symbolic literal shifts instead use checked `i128` arithmetic. This is a precision limit,
//! not a language integer-width rule.
//! Each side retains one endpoint, favoring an absolute lower floor and a symbolic upper
//! relation for the access consumers. Unknown forms yield an unbounded interval or `None`,
//! never an invented bound or a diagnostic.
//!
//! Call classification consults the intrinsic registry (resolving reader-locale surface names
//! through the active pack) as well as user-callable `pure` / `readonly` summaries; impure,
//! mutating, or unrecognized calls are never assumed read-only. Seeding mutates facts
//! and binding-name metadata; axis queries can normalize index state and intern terms. Ordinary
//! range queries are read-only except for inference resolution's internal bookkeeping. This module
//! performs no file or process I/O. Scope exit and effect invalidation remain the callers'
//! responsibility, using `release_range_binders` and `control`.

use radix_hir::{
    HirArgMarker, HirBinOp, HirCallArg, HirExpression, HirExpressionKind, HirLiteral,
    HirOptionalChainKind, HirRangeKind,
};
use radix_intrinsics::{IntrinsicId, IntrinsicMirKind, IntrinsicReceiver, IntrinsicReturnKind};

use super::control::{FactKey, LeafRefinement, expr_assigns_binding};
use super::flow_range::{
    AxisIdentity, BoundKey, Endpoint, FactValue, FindOrigin, IntRange, axis_bound, witness_endpoint,
};
use super::tensor_index::PartialBind;

use super::{DefId, IndexExpr, IndexId, Primitive, Symbol, Type, TypeChecker, TypeId};

/// Unchecked loop bodies retain reader spellings; checked HIR carries registry identities.
#[derive(Clone, Copy)]
enum IntrinsicName {
    Surface(Symbol),
    Canonical(Symbol),
}

/// Keep declared/value-range and finite-arithmetic endpoints within `[-2^62, 2^62]`.
/// Reject an out-of-envelope endpoint without diagnosing overflow or constraining the carrier's
/// legal range. A bare `numerus` is unbounded for this purpose.
pub(super) fn finite(value: i128) -> Option<i128> {
    const LIMIT: i128 = 1 << 62;
    (-LIMIT..=LIMIT).contains(&value).then_some(value)
}

/// Whether any call-site argument carries a `mut` or `own` write/move marker.
fn call_args_have_write_marker(args: &[HirCallArg]) -> bool {
    args.iter()
        .any(|arg| matches!(arg.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)))
}

/// Extract a literal key without adjusting strictness; symbolic endpoints return `None`.
fn const_of(endpoint: &Endpoint) -> Option<i128> {
    match endpoint.key {
        BoundKey::Const(value) => Some(value),
        _ => None,
    }
}

/// The lower endpoint to keep from several valid ones: the strongest absolute
/// floor if any, else the first relation.
pub(super) fn pick_lower(candidates: impl IntoIterator<Item = Endpoint>) -> Option<Endpoint> {
    let candidates: Vec<Endpoint> = candidates.into_iter().collect();
    candidates
        .iter()
        .filter_map(|endpoint| const_of(endpoint).map(|value| (value, endpoint)))
        .max_by_key(|(value, _)| *value)
        .map(|(_, endpoint)| endpoint.clone())
        .or_else(|| candidates.into_iter().next())
}

/// The upper endpoint to keep from several valid ones: the first relation if
/// any, else the strongest absolute ceiling.
pub(super) fn pick_upper(candidates: impl IntoIterator<Item = Endpoint>) -> Option<Endpoint> {
    let candidates: Vec<Endpoint> = candidates.into_iter().collect();
    candidates
        .iter()
        .find(|endpoint| const_of(endpoint).is_none())
        .cloned()
        .or_else(|| {
            candidates
                .iter()
                .filter_map(|endpoint| const_of(endpoint).map(|value| (value, endpoint)))
                .min_by_key(|(value, _)| *value)
                .map(|(_, endpoint)| endpoint.clone())
        })
}

/// Read a literal lower key, or `None` for an absent/symbolic lower endpoint.
/// Strictness is not incorporated: callers needing an inclusive adjacent integer normalize first.
pub(super) fn lo_const(range: &IntRange) -> Option<i128> {
    range.lo.as_ref().and_then(const_of)
}

/// Read a literal upper key, or `None` for an absent/symbolic upper endpoint.
/// Like `lo_const`, returns the key itself regardless of strictness.
pub(super) fn hi_const(range: &IntRange) -> Option<i128> {
    range.hi.as_ref().and_then(const_of)
}

/// Combine finite inclusive integer intervals without overflowing or inventing symbolic relations.
/// Unknown, contradictory, or out-of-envelope intervals deliberately provide no arithmetic fact.
/// Multiplication considers all four corners so negative operands cannot reverse an endpoint.
/// Only `Add` and `Mul` are supported; other operators return `None`. Every endpoint must be
/// literal, finite, and present after integer strictness normalization. The helper performs no
/// type/policy check itself: its expression caller excludes value-changing arithmetic policies.
#[doc(hidden)]
pub fn finite_arithmetic(op: HirBinOp, a: IntRange, b: IntRange) -> Option<IntRange> {
    let (a, b) = (a.normalized(), b.normalized());
    let (a_lo, a_hi) = (finite(lo_const(&a)?)?, finite(hi_const(&a)?)?);
    let (b_lo, b_hi) = (finite(lo_const(&b)?)?, finite(hi_const(&b)?)?);
    if a_lo > a_hi || b_lo > b_hi {
        return None;
    }
    let (lo, hi) = match op {
        HirBinOp::Add => (a_lo.checked_add(b_lo)?, a_hi.checked_add(b_hi)?),
        HirBinOp::Mul => {
            let products = [
                a_lo.checked_mul(b_lo)?,
                a_lo.checked_mul(b_hi)?,
                a_hi.checked_mul(b_lo)?,
                a_hi.checked_mul(b_hi)?,
            ];
            (*products.iter().min()?, *products.iter().max()?)
        }
        _ => return None,
    };
    Some(IntRange {
        lo: Some(Endpoint::new(BoundKey::Const(finite(lo)?), false)),
        hi: Some(Endpoint::new(BoundKey::Const(finite(hi)?), false)),
        extra_hi: Vec::new(),
    })
}

/// `value ≽ x ≽ lo` (`>` when either step is strict; two strict integer steps
/// tighten by `+1` via checked shift when supported).
fn lower_through(strict: bool, via: Option<&Endpoint>) -> Option<Endpoint> {
    let endpoint = via?;
    if strict
        && endpoint.strict
        && let Some(tightened) = endpoint.shift(1)
    {
        return Some(tightened);
    }
    Some(Endpoint::new(
        endpoint.key.clone(),
        strict || endpoint.strict,
    ))
}

/// `value ≼ x ≼ hi` (`<` when either step is strict; two strict integer steps
/// tighten by `-1` via checked shift when supported).
fn upper_through(strict: bool, via: Option<&Endpoint>) -> Option<Endpoint> {
    let endpoint = via?;
    if strict
        && endpoint.strict
        && let Some(tightened) = endpoint.shift(-1)
    {
        return Some(tightened);
    }
    Some(Endpoint::new(
        endpoint.key.clone(),
        strict || endpoint.strict,
    ))
}

/// Shift both endpoints of `range` by `delta` using checked `i128` arithmetic.
fn shift_range_by(range: &IntRange, delta: i128) -> IntRange {
    let mut shifted = IntRange {
        lo: range.lo.as_ref().and_then(|ep| ep.shift(delta)),
        hi: None,
        extra_hi: Vec::new(),
    };
    shifted.set_ceilings(
        range
            .ceilings()
            .filter_map(|endpoint| endpoint.shift(delta))
            .collect(),
    );
    shifted
}

/// Minimum length `len ≽ min_len` (`min_len ≽ 1`) implied by `len + offset > other`
/// (when `strict`) or `len + offset ≽ other` (when `!strict`), given `other ≽ lo`.
fn min_len_from_lower(other_lo: Option<i128>, strict: bool, offset: i128) -> Option<i128> {
    let lo = other_lo?;
    let rhs = if strict { lo.checked_add(1)? } else { lo };
    let min_len = rhs.checked_sub(offset)?;
    (min_len >= 1).then_some(min_len)
}

/// Minimum length `len ≽ 1` implied by `len + offset ≢ exact`, using the collection
/// invariant `len ≽ 0`: only `len ≢ 0` (i.e. `exact - offset == 0`) rules out zero.
fn min_len_from_neq(other_exact: Option<i128>, offset: i128) -> Option<i128> {
    let exact = other_exact?;
    (exact.checked_sub(offset)? == 0).then_some(1)
}

/// Extract an inclusive lower constant from an already-normalized integer range.
fn normalized_lo_const(range: &IntRange) -> Option<i128> {
    let lo = range.lo.as_ref()?;
    let value = const_of(lo)?;
    if lo.strict {
        value.checked_add(1)
    } else {
        Some(value)
    }
}

/// Extract an exact constant when a normalized range pins `lo == hi == c`.
fn normalized_exact_const(range: &IntRange) -> Option<i128> {
    let lo = normalized_lo_const(range)?;
    let hi = range.hi.as_ref()?;
    let hi_val = const_of(hi)?;
    let hi_eff = if hi.strict {
        hi_val.checked_sub(1)?
    } else {
        hi_val
    };
    (lo == hi_eff).then_some(lo)
}

impl TypeChecker<'_> {
    /// Peel `Widen` and value-preserving implicit integer `Conversion` wrappers.
    pub(super) fn peel_value_preserving<'a>(
        &self,
        mut expr: &'a HirExpression,
    ) -> &'a HirExpression {
        loop {
            match &expr.kind {
                HirExpressionKind::Widen { operand, .. } => expr = operand,
                HirExpressionKind::Conversion {
                    source,
                    target: radix_hir::HirConversionTarget::Type(slot),
                    implicit: Some(_),
                    ..
                } if self.is_value_preserving_integer_target(*slot) => expr = source,
                _ => return expr,
            }
        }
    }

    /// Fold a constant integer offset, peeling value-preserving implicit wrappers.
    fn const_int_offset(&self, expr: &HirExpression) -> Option<i128> {
        super::integer_range::const_int_value(self.peel_value_preserving(expr))
    }

    /// Recognize a refinable integer binding or size parameter plus a constant
    /// integer offset (`x`, `x + c`, `c + x`, `x - c`), peeling value-preserving
    /// implicit wrappers. Wrapping/saturating arithmetic and overflowing offsets
    /// return `None`.
    fn peel_offset_integer_subject(&self, expr: &HirExpression) -> Option<(DefId, i128)> {
        let expr = self.peel_value_preserving(expr);
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.is_refinable_subject(*def_id).then_some((*def_id, 0))
            }
            HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs)
                if self
                    .value_type(expr)
                    .is_some_and(|ty| self.is_value_preserving_integer_target(ty)) =>
            {
                match (self.const_int_offset(rhs), self.const_int_offset(lhs)) {
                    (Some(offset), _) => {
                        let (def, base) = self.peel_offset_integer_subject(lhs)?;
                        Some((def, base.checked_add(offset)?))
                    }
                    (None, Some(offset)) => {
                        let (def, base) = self.peel_offset_integer_subject(rhs)?;
                        Some((def, base.checked_add(offset)?))
                    }
                    (None, None) => None,
                }
            }
            HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs)
                if self
                    .value_type(expr)
                    .is_some_and(|ty| self.is_value_preserving_integer_target(ty)) =>
            {
                let offset = self.const_int_offset(rhs)?;
                let (def, base) = self.peel_offset_integer_subject(lhs)?;
                Some((def, base.checked_sub(offset)?))
            }
            _ => None,
        }
    }

    /// Recognize a collection `length()` call plus a constant integer offset
    /// (`xs.length()`, `xs.length() - c`, `xs.length() + c`), peeling
    /// value-preserving implicit wrappers.
    fn peel_length_offset_source(&self, expr: &HirExpression) -> Option<(DefId, i128)> {
        let expr = self.peel_value_preserving(expr);
        match &expr.kind {
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if self.is_pure_length_call(receiver, *name, args) =>
            {
                let source = self.length_source(self.peel_value_preserving(receiver))?;
                Some((source, 0))
            }
            HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs)
                if self
                    .value_type(expr)
                    .is_some_and(|ty| self.is_value_preserving_integer_target(ty)) =>
            {
                match (self.const_int_offset(rhs), self.const_int_offset(lhs)) {
                    (Some(offset), _) => {
                        let (source, base) = self.peel_length_offset_source(lhs)?;
                        Some((source, base.checked_add(offset)?))
                    }
                    (None, Some(offset)) => {
                        let (source, base) = self.peel_length_offset_source(rhs)?;
                        Some((source, base.checked_add(offset)?))
                    }
                    (None, None) => None,
                }
            }
            HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs)
                if self
                    .value_type(expr)
                    .is_some_and(|ty| self.is_value_preserving_integer_target(ty)) =>
            {
                let offset = self.const_int_offset(rhs)?;
                let (source, base) = self.peel_length_offset_source(lhs)?;
                Some((source, base.checked_sub(offset)?))
            }
            _ => None,
        }
    }

    /// The type an expression's value has. A binding read keeps the binding's
    /// declared type: the node's own type can be the slot it is stored into. Other expressions
    /// use their optional annotation; `None` means no value type is available to this query.
    pub(super) fn value_type(&self, expr: &HirExpression) -> Option<TypeId> {
        if let HirExpressionKind::Path(def_id) = &expr.kind
            && let Some(binding) = self.lookup_binding(*def_id)
        {
            return Some(binding.ty);
        }
        expr.ty
    }

    /// Whether the available value type is recognized as integer by the checker.
    /// An absent type is not evidence of an integer and returns `false`.
    pub(super) fn is_integer_expr(&self, expr: &HirExpression) -> bool {
        self.value_type(expr).is_some_and(|ty| self.is_integer(ty))
    }

    /// Recognize ordinary/bounded arrays and text-family values as live-length sources.
    /// Resolves inference and peels an access marker, but does not recursively dereference
    /// references or include every collection type.
    pub(super) fn has_live_length(&self, ty: TypeId) -> bool {
        let peeled = self
            .types
            .peel_access_marker(self.resolve_inferred_type(ty))
            .1;
        matches!(
            self.types.get(peeled),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        ) || self.is_text_family(peeled)
    }

    /// Peel `Widen` and typed implicit-conversion wrappers introduced at store boundaries.
    pub(super) fn peel_store_wrappers<'a>(mut expr: &'a HirExpression) -> &'a HirExpression {
        loop {
            match &expr.kind {
                HirExpressionKind::Widen { operand, .. } => expr = operand,
                HirExpressionKind::Conversion {
                    source,
                    target: radix_hir::HirConversionTarget::Type(_),
                    implicit: Some(_),
                    ..
                } => expr = source,
                _ => return expr,
            }
        }
    }

    /// Return the decoded Unicode scalar count of a string or ASCII literal, if `expr` is one.
    pub(super) fn decoded_text_literal_len(&self, expr: &HirExpression) -> Option<i128> {
        let interner = self.interner?;
        match &Self::peel_store_wrappers(expr).kind {
            HirExpressionKind::Literal(HirLiteral::String(sym)) => {
                let count =
                    radix_lexer::string_literal::decode_textus_literal(interner.resolve(*sym))
                        .chars()
                        .count();
                i128::try_from(count).ok()
            }
            HirExpressionKind::Literal(HirLiteral::Ascii(sym)) => {
                let decoded =
                    radix_lexer::ascii_literal::decode_ascii_literal(interner.resolve(*sym))
                        .ok()?;
                i128::try_from(decoded.len()).ok()
            }
            _ => None,
        }
    }

    /// Exact scalar/byte length statically guaranteed by a `string[N]` or `ascii[N]`
    /// binding's declared type when `N` is a resolved literal.
    pub(super) fn exact_bounded_text_length(&self, source: DefId) -> Option<i128> {
        let ty = self
            .lookup_binding(source)
            .map(|binding| binding.ty)
            .or_else(|| self.const_values.consts.get(&source).copied())?;
        self.exact_bounded_text_type_length(ty)
    }

    fn exact_bounded_text_type_length(&self, ty: TypeId) -> Option<i128> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, bare) = self.types.peel_access_marker(resolved);
        let mut cap = match self.types.get(bare) {
            Type::BoundedString { capacity } | Type::BoundedAscii { capacity } => *capacity,
            _ => return None,
        };
        let subs = self.index_infer.substitutions();
        for _ in 0..64 {
            match self.types.get_index(cap) {
                IndexExpr::Literal(n) => return i128::try_from(*n).ok(),
                IndexExpr::Infer(var) => {
                    let Some(&next) = subs.get(var) else {
                        return None;
                    };
                    if next == cap {
                        return None;
                    }
                    cap = next;
                }
                _ => return None,
            }
        }
        None
    }

    /// Exact static scalar/byte length of an expression when known from a literal,
    /// tracked source binding, or `string[N]` / `ascii[N]` type.
    pub(super) fn exact_text_expr_length(&self, expr: &HirExpression) -> Option<i128> {
        if let Some(len) = self.decoded_text_literal_len(expr) {
            return Some(len);
        }
        let peeled = Self::peel_store_wrappers(expr);
        if let Some(source) = self.length_source(peeled)
            && let Some(len) = self.exact_length_of(source)
        {
            return Some(len);
        }
        let ty = self.value_type(peeled).or(peeled.ty)?;
        self.exact_bounded_text_type_length(ty)
    }

    /// Proven lower bound (`≽ 0`) on `source`'s length across flow facts and module constants.
    pub(super) fn min_length_of(&self, source: DefId) -> i128 {
        if let Some(&len) = self.const_values.const_text_lengths.get(&source) {
            return len;
        }
        if let Some(len) = self.exact_bounded_text_length(source) {
            return len;
        }
        self.flow.range_flow.min_length(source)
    }

    /// Exact proven length of `source` across flow facts and module constants.
    pub(super) fn exact_length_of(&self, source: DefId) -> Option<i128> {
        if let Some(&len) = self.const_values.const_text_lengths.get(&source) {
            return Some(len);
        }
        if let Some(len) = self.exact_bounded_text_length(source) {
            return Some(len);
        }
        self.flow.range_flow.exact_length(source)
    }

    /// Return the direct binding path of a recognized live-length source.
    /// `None` covers projections, wrappers, unknown bindings, and other types. Callers that
    /// accept store wrappers must peel them before this query; arbitrary aliases are not traced.
    pub(super) fn length_source(&self, expr: &HirExpression) -> Option<DefId> {
        let HirExpressionKind::Path(def_id) = &expr.kind else {
            return None;
        };
        if let Some(binding) = self.lookup_binding(*def_id) {
            return self.has_live_length(binding.ty).then_some(*def_id);
        }
        self.const_values
            .const_text_lengths
            .contains_key(def_id)
            .then_some(*def_id)
    }

    /// Recognize a zero-argument registry collection-length call on a typed receiver.
    /// Requires an interner and receiver annotation; missing metadata returns `false`. This
    /// identifies the symbolic length producer, not the broader read-only-call exemption.
    pub(super) fn is_pure_length_call(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) -> bool {
        let (Some(receiver_ty), Some(interner), true) =
            (receiver.ty, self.interner, args.is_empty())
        else {
            return false;
        };
        radix_intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.types,
            interner.resolve(name),
            0,
        )
        .is_some_and(|entry| {
            matches!(
                entry.mir_kind,
                radix_intrinsics::IntrinsicMirKind::Collection(
                    radix_types::MirCollectionOp::Length
                )
            )
        })
    }

    /// The intrinsic receiver families a method receiver belongs to, before or
    /// after it was checked. A checked expression has its own type; a name has
    /// its binding's declared type; a call chain of read-only intrinsics (a loop
    /// body is scanned before it is checked) has the family its return kind
    /// names. Returns `None` when that evidence is unavailable. A known type can produce an
    /// empty family vector, which still gives no intrinsic dispatch candidate.
    /// The untyped-call fallback is intentionally limited to the return kinds matched below;
    /// failure asks the loop-effect scan to invalidate conservatively rather than guess a type.
    fn builtin_families(&self, expr: &HirExpression) -> Option<Vec<IntrinsicReceiver>> {
        let typed = expr
            .ty
            .or_else(|| self.resolve_unchecked_field_path_type(expr));
        if let Some(ty) = typed {
            let ty = self.resolve_inferred_type(ty);
            return Some(radix_intrinsics::receivers_for_type_id(ty, self.types).to_vec());
        }
        let HirExpressionKind::MethodCall(receiver, name, _, args, _) = &expr.kind else {
            return None;
        };
        let entry = self.read_only_entry(receiver, IntrinsicName::Surface(*name), args.len())?;
        match entry.return_kind {
            IntrinsicReturnKind::SameAsReceiver => self.builtin_families(receiver),
            IntrinsicReturnKind::ArrayInner => Some(vec![IntrinsicReceiver::List]),
            IntrinsicReturnKind::String => Some(vec![IntrinsicReceiver::String]),
            IntrinsicReturnKind::StringOne => Some(vec![
                IntrinsicReceiver::ScalarText,
                IntrinsicReceiver::String,
            ]),
            IntrinsicReturnKind::AsciiOne => Some(vec![
                IntrinsicReceiver::ScalarText,
                IntrinsicReceiver::Ascii,
                IntrinsicReceiver::String,
            ]),
            IntrinsicReturnKind::Int => Some(vec![IntrinsicReceiver::Numeric]),
            _ => None,
        }
    }

    /// Resolve a bare binding or field-chain receiver's type before the expression
    /// has been typechecked (e.g., during loop-body effect scanning), consulting
    /// active field facts and read-only struct/record field declarations.
    fn resolve_unchecked_field_path_type(&self, expr: &HirExpression) -> Option<TypeId> {
        let (base, path) = super::control::field_path_key(expr)?;
        let mut ty = self.lookup_binding(base)?.ty;
        for index in 1..=path.len() {
            let prefix = (base, path[..index].to_vec());
            if let Some(&known) = self
                .flow
                .field_facts
                .get(&prefix)
                .or_else(|| self.flow.persistent_field_facts.get(&prefix))
            {
                ty = known;
                continue;
            }
            let resolved = self.resolve_inferred_type(ty);
            let (_, peeled) = self.types.peel_access_marker(resolved);
            let peeled = self.resolve_inferred_type(peeled);
            let name = path[index - 1];
            ty = match self.types.get(peeled) {
                Type::Record(fields) => *fields.get(&name)?,
                Type::Struct(struct_def) => {
                    let field = self.nominals.structs.get(struct_def)?.fields.get(&name)?;
                    if field.optional {
                        return None;
                    }
                    field.ty
                }
                _ => return None,
            };
        }
        Some(ty)
    }

    /// Resolve a read-only registry row in the spelling domain the caller supplies.
    /// Only unchecked surfaces go through the reader pack: checked HIR names have already
    /// been canonicalized and must not be translated again. Missing metadata fails closed;
    /// mutating, closure-taking and higher-order methods never receive the exemption.
    fn read_only_entry(
        &self,
        receiver: &HirExpression,
        name: IntrinsicName,
        arg_count: usize,
    ) -> Option<&'static radix_intrinsics::MethodIntrinsic> {
        use radix_intrinsics::IntrinsicParamKind as Param;
        let interner = self.interner?;
        let (name, locale_pack) = match name {
            IntrinsicName::Surface(name) => (
                name,
                self.config
                    .locale_pack
                    .filter(|pack| pack.metadata.id != "la"),
            ),
            IntrinsicName::Canonical(name) => (name, None),
        };
        let spelling = interner.resolve(name);
        let spelling = spelling
            .strip_prefix("__faber_glyph_round:")
            .unwrap_or(spelling);
        self.builtin_families(receiver)?
            .into_iter()
            .find_map(|family| {
                let method = match locale_pack {
                    Some(pack) => pack.intrinsic_canonical(family, spelling)?,
                    None => spelling,
                };
                let entry = radix_intrinsics::lookup_method(family, method, arg_count)?;
                let closure_taking = entry.params.iter().any(|param| {
                    matches!(
                        param,
                        Param::Predicate
                            | Param::Mapper
                            | Param::Reducer
                            | Param::Accumulator
                            | Param::StringOrReplacer
                    )
                });
                (!radix_intrinsics::is_mutating_receiver(entry)
                    && !radix_intrinsics::mir_is_higher_order_lista(entry)
                    && !closure_taking)
                    .then_some(entry)
            })
    }

    /// Classify a checked, canonical method call. This covers only the outer call: receiver
    /// and argument effects must still be checked normally. A miss requests conservative
    /// invalidation, not a diagnostic or a reader-locale fallback.
    pub(super) fn is_read_only_intrinsic_call(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        arg_count: usize,
    ) -> bool {
        self.read_only_entry(receiver, IntrinsicName::Canonical(name), arg_count)
            .is_some()
    }

    /// Classify an unchecked loop-body call using its family-scoped reader surface.
    /// Latin and packless analysis use registry names directly. This does not authorize
    /// wrong-locale spellings or make unresolved/user methods read-only.
    pub(super) fn is_read_only_intrinsic_surface_call(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        arg_count: usize,
    ) -> bool {
        self.read_only_entry(receiver, IntrinsicName::Surface(name), arg_count)
            .is_some()
    }

    /// Whether a parameter's mode or access marker grants write access to caller-visible storage.
    fn param_grants_write(&self, param: &radix_types::ParamType) -> bool {
        if matches!(
            param.mode,
            crate::SemanticParamMode::MutRef | crate::SemanticParamMode::Move
        ) {
            return true;
        }
        let resolved = self.resolve_inferred_type(param.ty);
        self.types.is_mut_or_own_view(resolved)
            || matches!(
                self.types.get(resolved),
                Type::Ref(crate::SemanticMutability::Mutable, _)
            )
    }

    /// Whether a callable signature is effect-free and grants no write access through its
    /// parameters, and the call site passes no `mut`/`own` argument markers.
    ///
    /// Covers free functions, closures/function values, namespace functions, and callable
    /// struct fields (none of which receive an implicit `self`). Instance methods must
    /// additionally carry `readonly` (`immutata`) because `pure` alone permits mutating `self`.
    fn sig_is_read_only_pure(&self, sig: &radix_types::FuncSig, args: &[HirCallArg]) -> bool {
        sig.is_pure
            && !sig.is_async
            && !sig.is_generator
            && !call_args_have_write_marker(args)
            && !sig
                .params
                .iter()
                .any(|param| self.param_grants_write(param))
    }

    /// Best-effort expression type for call-effect classification across both checked HIR
    /// (`expr.ty`) and unchecked loop-body pre-scans (binding/const/symbol lookup on `Path`).
    fn expr_type_for_effect(&self, expr: &HirExpression) -> Option<TypeId> {
        expr.ty.or_else(|| match &expr.kind {
            HirExpressionKind::Path(def_id) => self
                .lookup_binding(*def_id)
                .map(|binding| binding.ty)
                .or_else(|| self.const_values.consts.get(def_id).copied())
                .or_else(|| self.resolver.get_symbol(*def_id).and_then(|sym| sym.ty)),
            _ => None,
        })
    }

    /// Extract a function signature from `ty`, peeling inference variables, aliases, and
    /// access markers.
    fn callable_sig_from_type(&self, ty: TypeId) -> Option<radix_types::FuncSig> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, inner) = self.types.peel_access_marker(resolved);
        let inner = self.resolve_inferred_type(inner);
        match self.types.get(inner) {
            Type::Func(sig) => Some(sig.clone()),
            _ => None,
        }
    }

    /// Classify a nominal (struct, interface, bound contract, or callable-field) method call.
    ///
    /// Instance methods can mutate `self` even when marked `pure`, so they require both
    /// `pure` and `readonly` (`immutata`). Callable-valued struct fields receive no implicit
    /// `self` and follow the ordinary `pure` callable rule.
    fn is_read_only_nominal_method(
        &self,
        receiver_ty: Option<TypeId>,
        direct_struct_def: Option<DefId>,
        name: Symbol,
        args: &[HirCallArg],
        is_surface_name: bool,
    ) -> bool {
        if call_args_have_write_marker(args) {
            return false;
        }
        let struct_def = receiver_ty
            .and_then(|ty| self.struct_def_from_type(ty))
            .or(direct_struct_def);
        if let Some(struct_def) = struct_def {
            let canonical_name = if is_surface_name {
                self.resolver
                    .imported_method_canonical_name(struct_def, name)
                    .unwrap_or(name)
            } else {
                name
            };
            if let Some(info) = self.nominals.structs.get(&struct_def) {
                if let Some(sig) = info.methods.get(&canonical_name) {
                    return sig.is_readonly && self.sig_is_read_only_pure(sig, args);
                }
                if let Some(field) = info.fields.get(&name)
                    && let Some(sig) = self.callable_sig_from_type(field.ty)
                {
                    return self.sig_is_read_only_pure(&sig, args);
                }
            }
            return false;
        }
        let Some(receiver_ty) = receiver_ty else {
            return false;
        };
        if let Some(iface_def) = self.interface_def_from_type(receiver_ty) {
            let canonical_name = if is_surface_name {
                self.resolver
                    .imported_method_canonical_name(iface_def, name)
                    .unwrap_or(name)
            } else {
                name
            };
            if let Some(method) = self
                .contracts
                .interfaces
                .get(&iface_def)
                .and_then(|methods| methods.get(&canonical_name))
            {
                return method.sig.is_readonly && self.sig_is_read_only_pure(&method.sig, args);
            }
            return false;
        }
        if let Some(param) = self.bounded_param_of(receiver_ty)
            && let Some(bounds) = self.fn_scope.generic_bounds.bounds.get(&param)
        {
            for bound in bounds {
                let canonical_name = if is_surface_name {
                    self.resolver
                        .imported_method_canonical_name(bound.contract, name)
                        .unwrap_or(name)
                } else {
                    name
                };
                if let Some(method) = self
                    .contracts
                    .interfaces
                    .get(&bound.contract)
                    .and_then(|methods| methods.get(&canonical_name))
                {
                    return method.sig.is_readonly && self.sig_is_read_only_pure(&method.sig, args);
                }
            }
        }
        false
    }

    /// Classify a call expression (`callee(args)`) as guaranteed not to mutate caller-visible
    /// bindings or collection lengths. Covers only the outer call; callee and argument
    /// sub-expressions must still be checked or walked normally.
    fn is_read_only_call_in_mode(
        &self,
        callee: &HirExpression,
        args: &[HirCallArg],
        is_surface_name: bool,
    ) -> bool {
        if call_args_have_write_marker(args) {
            return false;
        }
        match &callee.kind {
            HirExpressionKind::Path(def_id) => {
                if let Some(sig) = self.callables.functions.get(def_id) {
                    return self.sig_is_read_only_pure(sig, args);
                }
                self.expr_type_for_effect(callee)
                    .and_then(|ty| self.callable_sig_from_type(ty))
                    .is_some_and(|sig| self.sig_is_read_only_pure(&sig, args))
            }
            HirExpressionKind::OptionalChain(object, HirOptionalChainKind::Member(name)) => {
                let Some(object_ty) = self.expr_type_for_effect(object) else {
                    return false;
                };
                let resolved = self.resolve_inferred_type(object_ty);
                let inner_ty = match self.types.get(resolved) {
                    Type::Option(inner) => *inner,
                    _ => resolved,
                };
                self.is_read_only_nominal_method(Some(inner_ty), None, *name, args, is_surface_name)
            }
            _ => self
                .expr_type_for_effect(callee)
                .and_then(|ty| self.callable_sig_from_type(ty))
                .is_some_and(|sig| self.sig_is_read_only_pure(&sig, args)),
        }
    }

    /// Classify a checked call expression (`callee(args)`).
    pub(super) fn is_read_only_call(&self, callee: &HirExpression, args: &[HirCallArg]) -> bool {
        self.is_read_only_call_in_mode(callee, args, false)
    }

    /// Classify an unchecked loop-body call expression (`callee(args)`).
    pub(super) fn is_read_only_surface_call(
        &self,
        callee: &HirExpression,
        args: &[HirCallArg],
    ) -> bool {
        self.is_read_only_call_in_mode(callee, args, true)
    }

    /// Classify a method call (`receiver.name(args)`) as guaranteed not to mutate caller-visible
    /// bindings or collection lengths: read-only registry intrinsics, pure imported namespace
    /// functions, `pure readonly` nominal methods, and pure callable struct fields.
    fn is_read_only_method_call_in_mode(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
        is_surface_name: bool,
    ) -> bool {
        if call_args_have_write_marker(args) {
            return false;
        }
        let intrinsic_read_only = if is_surface_name {
            self.is_read_only_intrinsic_surface_call(receiver, name, args.len())
        } else {
            self.is_read_only_intrinsic_call(receiver, name, args.len())
        };
        if intrinsic_read_only {
            return true;
        }
        if let HirExpressionKind::Path(module_def_id) = &receiver.kind
            && let Some(namespace) = self.path_namespace_name(*module_def_id)
            && (self.is_namespace_binding(*module_def_id)
                || !self
                    .expr_type_for_effect(receiver)
                    .is_some_and(|ty| self.type_has_genuine_member(ty, name, args.len())))
            && let Some(sig) = self
                .resolver
                .namespace_file_function_canonical(namespace, name)
        {
            return self.sig_is_read_only_pure(sig, args);
        }
        let receiver_ty = self.expr_type_for_effect(receiver);
        let direct_struct_def = match &receiver.kind {
            HirExpressionKind::Path(def_id) if self.nominals.structs.contains_key(def_id) => {
                Some(*def_id)
            }
            _ => None,
        };
        self.is_read_only_nominal_method(
            receiver_ty,
            direct_struct_def,
            name,
            args,
            is_surface_name,
        )
    }

    /// Classify a checked method call (`receiver.name(args)`).
    pub(super) fn is_read_only_method_call(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) -> bool {
        self.is_read_only_method_call_in_mode(receiver, name, args, false)
    }

    /// Classify an unchecked loop-body method call (`receiver.name(args)`).
    pub(super) fn is_read_only_surface_method_call(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) -> bool {
        self.is_read_only_method_call_in_mode(receiver, name, args, true)
    }

    /// A `numerus` or sized integer with no `wrapping`/`saturating` policy: a
    /// store into it keeps the value or traps.
    pub(super) fn is_plain_integer(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        matches!(
            self.types.get(resolved),
            Type::Primitive(Primitive::Int | Primitive::Signed)
                | Type::SizedNumeric(Primitive::Int, _)
        )
    }

    /// Whether a conversion target preserves every successful integer value: plain
    /// trapping integers (including `inf`) and trapping ranged integers. Modular or
    /// saturating destinations can change a value and therefore cannot carry its facts.
    pub(super) fn is_value_preserving_integer_target(&self, ty: TypeId) -> bool {
        let mut resolved = self.resolve_inferred_type(ty);
        loop {
            resolved = self.types.peel_access_marker(resolved).1;
            match self.types.get(resolved) {
                Type::Alias(_, inner) => resolved = self.resolve_inferred_type(*inner),
                Type::Primitive(Primitive::Int | Primitive::Signed)
                | Type::SizedNumeric(Primitive::Int, _)
                | Type::RangedInt {
                    policy: radix_types::IntPolicy::Trapping,
                    ..
                } => return true,
                _ => return false,
            }
        }
    }

    /// Recover a size parameter's symbolic extent from the active function map or resolver.
    /// `None` means no recognized parameter identity. Names use the current checker context;
    /// callers must not compare unrelated modules' interned symbols.
    fn size_param_bound(&self, def_id: DefId) -> Option<BoundKey> {
        let name = if self.fn_scope.size_params.contains_def(def_id) {
            self.fn_scope.size_params.name_for_def(def_id)?
        } else {
            let symbol = self.resolver.get_symbol(def_id)?;
            (symbol.kind == crate::SymbolKind::IndexParam).then_some(symbol.name)?
        };
        Some(BoundKey::Axis(AxisIdentity::Param(name)))
    }

    /// Whether `def_id` denotes a value binding or a size parameter that interval guards refine.
    fn is_refinable_subject(&self, def_id: DefId) -> bool {
        self.lookup_binding(def_id).is_some() || self.size_param_bound(def_id).is_some()
    }

    /// Combine a path's active flow fact with its stable identity when available.
    /// Size parameters have a nonnegative floor. Mutable values get only current facts;
    /// immutable values may use their own binding key for a side with no stronger fact.
    fn path_range(&self, def_id: DefId) -> IntRange {
        if let Some(key) = self.size_param_bound(def_id) {
            let base = IntRange {
                lo: Some(Endpoint::new(
                    BoundKey::Const(i128::from(
                        self.nominals.lane_positive_size_params.contains(&def_id),
                    )),
                    false,
                )),
                hi: Some(Endpoint::new(key, false)),
                extra_hi: Vec::new(),
            };
            return self
                .flow
                .range_flow
                .get(def_id)
                .map_or(base.clone(), |fact| base.meet(fact));
        }
        let Some(binding) = self.lookup_binding(def_id) else {
            return IntRange::default();
        };
        let fact = self
            .flow
            .range_flow
            .get(def_id)
            .cloned()
            .unwrap_or_default();
        if binding.mutable {
            return fact;
        }
        // An immutable binding is its own bound.
        // A fact the flow holds beats the binding's own name: that only
        // restates the value, and would displace a literal ceiling a
        // consumer compares against an extent.
        // A ranged cell's declared interval is absolute and exact, and it is
        // combined in by `range_of_expr`. Its own binding key is the weakest
        // upper relation, so adding it here would crowd out that literal
        // ceiling and hide a proof against an extent.
        if self.declared_cell_bounds(binding.ty).is_some() {
            return fact;
        }
        let own = Endpoint::new(BoundKey::Binding(def_id), false);
        IntRange {
            lo: fact.lo.or_else(|| Some(own.clone())),
            hi: fact.hi.clone().or(Some(own)),
            extra_hi: fact.extra_hi.clone(),
        }
    }

    /// Return conservative integer constraints on a checked expression at the current point.
    ///
    /// Non-integer or untyped expressions yield an unbounded interval, not an empty value set.
    /// Declared cell ranges take precedence over computed value ranges. Their finite absolute
    /// endpoints are combined with symbolic ones and literal strictness is normalized. Existing
    /// flow endpoints and literal shifts are not globally clipped to the finite envelope.
    /// This does not evaluate effects, mutate the flow table, or establish reachability from
    /// contradictions; callers must query at the evaluation point where the operands are valid.
    pub(super) fn range_of_expr(&self, expr: &HirExpression) -> IntRange {
        if !self.is_integer_expr(expr) {
            return IntRange::default();
        }
        let absolute = self.declared_cell_range(expr).unwrap_or_else(|| {
            let (lo, hi) = self
                .value_range(expr, self.value_type(expr))
                .and_then(|r| r.to_int_range())
                .map_or((None, None), |(lo, hi)| (finite(lo), finite(hi)));
            IntRange {
                lo: lo.map(|value| Endpoint::new(BoundKey::Const(value), false)),
                hi: hi.map(|value| Endpoint::new(BoundKey::Const(value), false)),
                extra_hi: Vec::new(),
            }
        });
        let symbolic = self.symbolic_range(expr);
        IntRange {
            lo: pick_lower(symbolic.lo.into_iter().chain(absolute.lo)),
            hi: pick_upper(symbolic.hi.clone().into_iter().chain(absolute.hi)),
            extra_hi: symbolic.extra_hi,
        }
        .normalized()
    }

    fn space_coordinate_range(&self, object: &HirExpression, member: Symbol) -> IntRange {
        let HirExpressionKind::Path(def) = object.kind else {
            return IntRange::default();
        };
        if !self.flow.space_point_binders.contains(&def) {
            return IntRange::default();
        }
        let Some(ty) = self.value_type(object) else {
            return IntRange::default();
        };
        let Type::Point(space) = self.types.get(
            self.types
                .peel_access_marker(self.resolve_inferred_type(ty))
                .1,
        ) else {
            return IntRange::default();
        };
        let Ok(Some(domain)) = self.types.resolve_space_ref_domain_readonly(space) else {
            return IntRange::default();
        };
        let Some((lo, hi)) = domain.axis(member).and_then(|axis| {
            crate::passes::space_axis_bounds::integer_bounds(&axis.domain, self.types)
        }) else {
            return IntRange::default();
        };
        IntRange {
            lo: Some(Endpoint::new(BoundKey::Const(lo), false)),
            hi: Some(Endpoint::new(BoundKey::Const(hi), false)),
            extra_hi: Vec::new(),
        }
    }

    /// A read of a ranged cell lies in its declared range, whatever policy the
    /// cell applies at a store. A witness-ended cell keeps its symbolic ends:
    /// a half-open high end is the strict relation against its axis witness.
    pub(super) fn declared_cell_range(&self, expr: &HirExpression) -> Option<IntRange> {
        let HirExpressionKind::Path(def_id) = &expr.kind else {
            return None;
        };
        self.declared_cell_bounds(self.lookup_binding(*def_id)?.ty)
    }

    /// The declared interval of a ranged integer cell, peeling an alias or
    /// access marker. Literal ends are constant endpoints; witness ends are
    /// axis identities, with the inclusive high end normalized to its strict
    /// axis relation. Other carriers have no declared cell range.
    pub(super) fn declared_cell_bounds(&self, ty: TypeId) -> Option<IntRange> {
        let ty = self.resolve_inferred_type(ty);
        let ty = self.types.peel_access_marker(ty).1;
        match self.types.get(ty) {
            Type::RangedInt { lo, hi, .. } => Some(IntRange {
                lo: finite(*lo).map(|value| Endpoint::new(BoundKey::Const(value), false)),
                hi: finite(*hi).map(|value| Endpoint::new(BoundKey::Const(value), false)),
                extra_hi: Vec::new(),
            }),
            Type::WitnessRangedInt { lo, hi, .. } => Some(IntRange {
                lo: witness_endpoint(self.types, *lo, false),
                hi: witness_endpoint(self.types, *hi, true),
                extra_hi: Vec::new(),
            }),
            _ => None,
        }
    }

    /// Combine local flow bounds only for exact, plain integer arithmetic. Policy-word ring
    /// operations and decimal arithmetic must not acquire an exact-integer proof this way.
    fn finite_arithmetic_range(
        &self,
        expr: &HirExpression,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> IntRange {
        let Some(ty) = self.value_type(expr) else {
            return IntRange::default();
        };
        let ty = self.resolve_inferred_type(ty);
        let Some(shape) = self.numeric_shape(ty) else {
            return IntRange::default();
        };
        let Some(width) = shape.width else {
            return IntRange::default();
        };
        if !self.is_plain_integer(ty) || width.is_decimal() {
            return IntRange::default();
        }
        let Some(range) = finite_arithmetic(op, self.range_of_expr(lhs), self.range_of_expr(rhs))
        else {
            return IntRange::default();
        };
        // Device arithmetic can keep a narrow operand width instead of widening like host
        // arithmetic. Do not use mathematical bounds as a proof if that computation may wrap.
        if self.body.posture.is_device_function()
            && width.integer_range().is_none_or(|(lo, hi)| {
                lo_const(&range).is_none_or(|value| value < lo)
                    || hi_const(&range).is_none_or(|value| value > hi)
            })
        {
            return IntRange::default();
        }
        range
    }

    /// Derive supported relations and finite arithmetic from local flow facts. `value_range`
    /// separately supplies declared-width arithmetic. Value-preserving wrappers may pass facts
    /// through; literal shifts retain a symbolic upper key only when order alone suffices
    /// without an offset-bearing key representation.
    pub(super) fn symbolic_range(&self, expr: &HirExpression) -> IntRange {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.path_range(*def_id),
            HirExpressionKind::Field(object, member) => {
                self.space_coordinate_range(object, *member)
            }
            // An implicit store into a plain trapping integer either traps or
            // keeps the value; a lossless `inf` widening always keeps it. A
            // modular or saturating slot reduces, so it carries no source fact.
            HirExpressionKind::Widen { operand, .. } => self.range_of_expr(operand),
            HirExpressionKind::Conversion {
                source,
                target: radix_hir::HirConversionTarget::Type(slot),
                implicit: Some(_),
                ..
            } if self.is_plain_integer(*slot) => self.range_of_expr(source),
            // A standard integer conversion or convert-store (`↦` / `↤`) to a
            // trapping target keeps its source value on the success edge. A `⊥`
            // recovery is another normal result, so join it with the successful
            // range rather than letting the source's proof describe the fallback.
            HirExpressionKind::Conversion {
                source,
                target: radix_hir::HirConversionTarget::Type(slot),
                params,
                recovery,
                route: None,
                implicit: None,
                ..
            } => self
                .integer_conversion_range(*slot, source, recovery.as_deref(), params, true)
                .unwrap_or_default(),
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => {
                let is_builtin = self.value_type(target).is_some_and(|slot| {
                    let resolved_slot = self.resolve_inferred_type(slot);
                    self.value_type(source).is_some_and(|src_ty| {
                        self.resolver
                            .conversion_row_for(self.resolve_inferred_type(src_ty), resolved_slot)
                            .and_then(|row| row.fn_def_id)
                            .is_none()
                    })
                });
                self.value_type(target)
                    .and_then(|slot| {
                        self.integer_conversion_range(
                            slot,
                            source,
                            recovery.as_deref(),
                            params,
                            is_builtin,
                        )
                    })
                    .unwrap_or_default()
            }
            HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
                self.method_range(receiver, *name, args)
            }
            HirExpressionKind::Binary(HirBinOp::Mod, _, divisor) => {
                let divisor = self.range_of_expr(divisor);
                // Floor remainder: `[0, d)` only for a divisor proven positive.
                if lo_const(&divisor).is_none_or(|lo| lo < 1) {
                    return IntRange::default();
                }
                IntRange {
                    lo: Some(Endpoint::new(BoundKey::Const(0), false)),
                    hi: upper_through(true, divisor.hi.as_ref()),
                    extra_hi: Vec::new(),
                }
            }
            HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs)
                if self
                    .value_type(expr)
                    .is_some_and(|ty| self.is_value_preserving_integer_target(ty)) =>
            {
                // Wrapping and saturating arithmetic can change even a literal shift.
                // Keep symbolic endpoint relations only when successful values are preserved.
                // `e + c` for a literal `c` (either side): shifts literal and live-length
                // endpoints via checked `i128` arithmetic. Other symbolic relations fall
                // back to order-preserving cases (`e < K` gives `e + 1 ≼ K`, non-positive
                // `c` only lowers the value). Non-literal addends require finite bounds.
                let (operand, shift) =
                    match (self.const_int_offset(rhs), self.const_int_offset(lhs)) {
                        (Some(shift), _) => (lhs, shift),
                        (None, Some(shift)) => (rhs, shift),
                        (None, None) => {
                            return self.finite_arithmetic_range(expr, HirBinOp::Add, lhs, rhs);
                        }
                    };
                let operand = self.range_of_expr(operand);
                let shifted = |endpoint: &Option<Endpoint>| {
                    endpoint.as_ref().and_then(|endpoint| endpoint.shift(shift))
                };
                let relation = operand.hi.as_ref().and_then(|hi| match shift {
                    ..=0 => Some(hi.clone()),
                    1 if hi.strict => Some(Endpoint::new(hi.key.clone(), false)),
                    _ => None,
                });
                IntRange {
                    lo: shifted(&operand.lo),
                    hi: shifted(&operand.hi).or(relation),
                    extra_hi: operand
                        .extra_hi
                        .iter()
                        .filter_map(|endpoint| match shift {
                            ..=0 => endpoint.shift(shift).or_else(|| Some(endpoint.clone())),
                            _ => endpoint.shift(shift),
                        })
                        .collect(),
                }
            }
            HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
                self.finite_arithmetic_range(expr, HirBinOp::Mul, lhs, rhs)
            }
            HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs)
                if self
                    .value_type(expr)
                    .is_some_and(|ty| self.is_value_preserving_integer_target(ty)) =>
            {
                let Some(shift) = self.const_int_offset(rhs) else {
                    return IntRange::default();
                };
                let lhs = self.range_of_expr(lhs);
                let delta = shift.checked_neg();
                let shifted = |endpoint: &Option<Endpoint>| {
                    let delta = delta?;
                    endpoint.as_ref().and_then(|endpoint| endpoint.shift(delta))
                };
                IntRange {
                    lo: shifted(&lhs.lo),
                    // Literal and live-length endpoints shift directly; other symbolic
                    // relations have no offset form, so positive `c` tightens `e ≼ K` to
                    // `e - c < K` and non-positive `c` drops them.
                    hi: shifted(&lhs.hi).or_else(|| {
                        (shift >= 1)
                            .then(|| upper_through(true, lhs.hi.as_ref()))
                            .flatten()
                    }),
                    extra_hi: delta
                        .map(|delta| {
                            lhs.extra_hi
                                .iter()
                                .filter_map(|endpoint| endpoint.shift(delta))
                                .collect()
                        })
                        .unwrap_or_default(),
                }
            }
            HirExpressionKind::If {
                then_block,
                then_catch,
                else_block,
                ..
            } => {
                if let Some(range) = self.store_state.flow_symbolic_expr_ranges.get(&expr.id) {
                    return range.clone();
                }
                // EDGE: fallback for manually constructed HIR expressions that bypassed `check_if`.
                if then_catch.is_none()
                    && let Some(else_block) = else_block.as_ref()
                    && let (Some(then_expr), Some(else_expr)) =
                        (then_block.expr.as_deref(), else_block.expr.as_deref())
                {
                    return self
                        .range_of_expr(then_expr)
                        .hull(&self.range_of_expr(else_expr))
                        .unwrap_or_default();
                }
                IntRange::default()
            }
            _ => IntRange::default(),
        }
    }

    /// Recognize a `sectio` (`slice`) call on a list or text/ASCII receiver.
    fn is_slice_method_call(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) -> bool {
        let (Some(receiver_ty), Some(interner), true) =
            (receiver.ty, self.interner, args.len() == 2)
        else {
            return false;
        };
        radix_intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.types,
            interner.resolve(name),
            2,
        )
        .is_some_and(|entry| {
            matches!(
                entry.receiver,
                IntrinsicReceiver::List | IntrinsicReceiver::String
            ) && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::Slice)
        })
    }

    /// Recognize a `reperi` (`find`) call on a text/ASCII receiver.
    fn is_text_find_call(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) -> bool {
        let (Some(receiver_ty), Some(interner)) = (receiver.ty, self.interner) else {
            return false;
        };
        if !(args.len() == 1 || args.len() == 2) {
            return false;
        }
        radix_intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.types,
            interner.resolve(name),
            args.len(),
        )
        .is_some_and(|entry| {
            entry.receiver == IntrinsicReceiver::String
                && entry.mir_kind
                    == IntrinsicMirKind::Collection(radix_types::MirCollectionOp::Find)
        })
    }

    /// Compute the nonnegative span interval `end - start` of a successful `slice(start, end)`.
    fn slice_span_range(&self, start: &HirExpression, end: &HirExpression) -> IntRange {
        if let (Some((s_def, s_off)), Some((e_def, e_off))) = (
            self.peel_offset_integer_subject(start),
            self.peel_offset_integer_subject(end),
        ) && s_def == e_def
            && let Some(diff) = e_off.checked_sub(s_off)
            && diff >= 0
        {
            return IntRange::exact(BoundKey::Const(diff));
        }
        if let (Some((s_def, s_off)), Some((e_def, e_off))) = (
            self.peel_length_offset_source(start),
            self.peel_length_offset_source(end),
        ) && s_def == e_def
            && let Some(diff) = e_off.checked_sub(s_off)
            && diff >= 0
        {
            return IntRange::exact(BoundKey::Const(diff));
        }
        let start_range = self.range_of_expr(start).normalized();
        let end_range = self.range_of_expr(end).normalized();
        let lo = match (lo_const(&end_range), hi_const(&start_range)) {
            (Some(e_lo), Some(s_hi)) => e_lo.checked_sub(s_hi).map_or(0, |d| d.max(0)),
            _ => 0,
        };
        let hi = match (hi_const(&end_range), lo_const(&start_range)) {
            (Some(e_hi), Some(s_lo)) => e_hi
                .checked_sub(s_lo)
                .and_then(finite)
                .map(|d| Endpoint::new(BoundKey::Const(d.max(0)), false)),
            _ => None,
        };
        IntRange {
            lo: Some(Endpoint::new(BoundKey::Const(lo), false)),
            hi,
            extra_hi: Vec::new(),
        }
    }

    /// Compute the exact nonnegative span `K = end_exclusive - start` of a text/ASCII
    /// `slice` or unit-step bracket range (`start ‥ end` / `start … end`).
    ///
    /// Returns `None` when the span is not statically constant, when literal bounds are
    /// negative or inverted, or when a known exact receiver length `N` is exceeded by `end`.
    pub(super) fn constant_text_range_span(
        &self,
        receiver: &HirExpression,
        start: &HirExpression,
        end: &HirExpression,
        kind: HirRangeKind,
    ) -> Option<u64> {
        let start_range = self.range_of_expr(start).normalized();
        let end_range = self.range_of_expr(end).normalized();
        if let Some(s) = normalized_exact_const(&start_range)
            && s < 0
        {
            return None;
        }
        let exact_span = match kind {
            HirRangeKind::Exclusive => {
                normalized_exact_const(&self.slice_span_range(start, end).normalized())?
            }
            HirRangeKind::Inclusive => {
                if let (Some((s_def, s_off)), Some((e_def, e_off))) = (
                    self.peel_offset_integer_subject(start),
                    self.peel_offset_integer_subject(end),
                ) && s_def == e_def
                {
                    e_off.checked_sub(s_off)?.checked_add(1)?
                } else if let (Some((s_def, s_off)), Some((e_def, e_off))) = (
                    self.peel_length_offset_source(start),
                    self.peel_length_offset_source(end),
                ) && s_def == e_def
                {
                    e_off.checked_sub(s_off)?.checked_add(1)?
                } else {
                    let s = normalized_exact_const(&start_range)?;
                    let e = normalized_exact_const(&end_range)?;
                    e.checked_sub(s)?.checked_add(1)?
                }
            }
        };
        if exact_span < 0 {
            return None;
        }
        if let (Some(s), Some(e)) = (
            normalized_exact_const(&start_range),
            normalized_exact_const(&end_range),
        ) {
            let e_excl = if kind == HirRangeKind::Inclusive {
                e.checked_add(1)?
            } else {
                e
            };
            if s < 0 || e_excl < s {
                return None;
            }
            if let Some(recv_len) = self.exact_text_expr_length(receiver)
                && e_excl > recv_len
            {
                return None;
            }
        } else if let Some(recv_len) = self.exact_text_expr_length(receiver)
            && let Some(e) = normalized_exact_const(&end_range)
        {
            let e_excl = if kind == HirRangeKind::Inclusive {
                e.checked_add(1)?
            } else {
                e
            };
            if e_excl > recv_len {
                return None;
            }
        }
        u64::try_from(exact_span).ok()
    }

    /// Return the family-preserving result type for text/ASCII `slice` or unit-step
    /// bracket window: `string[K]` / `ascii[K]` for a constant span `K`, or `string` /
    /// `ascii` otherwise.
    pub(super) fn text_range_result_type(
        &mut self,
        receiver_ty: TypeId,
        receiver: &HirExpression,
        start: &HirExpression,
        end: &HirExpression,
        kind: HirRangeKind,
    ) -> TypeId {
        let resolved = self.resolve_inferred_type(receiver_ty);
        let (_, bare) = self.types.peel_access_marker(resolved);
        let is_ascii = matches!(
            self.types.get(bare),
            Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
        );
        if let Some(k) = self.constant_text_range_span(receiver, start, end, kind) {
            let cap = self.types.intern_index(IndexExpr::Literal(k));
            if is_ascii {
                self.types.bounded_ascii(cap)
            } else {
                self.types.bounded_textus(cap)
            }
        } else if is_ascii {
            self.types.primitive(Primitive::Ascii)
        } else {
            self.types.primitive(Primitive::String)
        }
    }

    /// Best-known nonnegative lower bound on the scalar length of a text expression.
    fn expr_min_text_len(&self, expr: &HirExpression) -> i128 {
        if let Some(len) = self.decoded_text_literal_len(expr) {
            return len.max(0);
        }
        let peeled = Self::peel_store_wrappers(expr);
        if let Some(def_id) = self.length_source(peeled) {
            return self.min_length_of(def_id);
        }
        if let HirExpressionKind::MethodCall(recv, name, _, args, _) = &peeled.kind
            && self.is_slice_method_call(recv, *name, args)
        {
            return lo_const(&self.slice_span_range(&args[0].expr, &args[1].expr))
                .unwrap_or(0)
                .max(0);
        }
        0
    }

    /// Produce nonnegative named lengths or integer min/max intervals from registry methods.
    /// Unknown receiver/registry metadata and all other methods yield no constraints.
    /// These are value queries: purity/effect invalidation is decided separately by the caller.
    fn method_range(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) -> IntRange {
        let Some(interner) = self.interner else {
            return IntRange::default();
        };
        let Some(receiver_ty) = receiver.ty else {
            return IntRange::default();
        };
        let Some(entry) = radix_intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.types,
            interner.resolve(name),
            args.len(),
        ) else {
            return IntRange::default();
        };
        if self.is_pure_length_call(receiver, name, args) {
            let peeled = Self::peel_store_wrappers(receiver);
            if let Some(source) = self.length_source(peeled) {
                if let Some(exact) = self.exact_length_of(source) {
                    return IntRange::exact(BoundKey::Const(exact));
                }
                let min_len = self.min_length_of(source);
                let live = Endpoint::new(self.flow.range_flow.live_length(source), false);
                if let Some(max_len) = self.flow.range_flow.max_length(source) {
                    return IntRange {
                        lo: Some(Endpoint::new(BoundKey::Const(min_len), false)),
                        hi: Some(Endpoint::new(BoundKey::Const(max_len), false)),
                        extra_hi: vec![live],
                    };
                }
                return IntRange {
                    lo: Some(Endpoint::new(BoundKey::Const(min_len), false)),
                    hi: Some(live),
                    extra_hi: Vec::new(),
                };
            }
            if let HirExpressionKind::MethodCall(slice_recv, slice_name, _, slice_args, _) =
                &peeled.kind
                && self.is_slice_method_call(slice_recv, *slice_name, slice_args)
            {
                return self.slice_span_range(&slice_args[0].expr, &slice_args[1].expr);
            }
            return IntRange::default();
        }
        let numeric = matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Numeric);
        let [arg] = args else {
            return IntRange::default();
        };
        if !numeric || !self.is_integer_expr(receiver) || !self.is_integer_expr(&arg.expr) {
            return IntRange::default();
        }
        let (a, b) = (self.range_of_expr(receiver), self.range_of_expr(&arg.expr));
        match radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name) {
            // `max(a, b)`: a lower bound from either operand; an upper one only
            // when both are bounded. When one operand provably dominates, the
            // result is that operand.
            Some(radix_intrinsics::IntrinsicId::Maximum) => {
                match (lo_const(&a), hi_const(&b), lo_const(&b), hi_const(&a)) {
                    (Some(a_lo), Some(b_hi), _, _) if a_lo >= b_hi => a,
                    (_, _, Some(b_lo), Some(a_hi)) if b_lo >= a_hi => b,
                    _ => a.max_of(&b),
                }
            }
            Some(radix_intrinsics::IntrinsicId::Minimum) => {
                match (hi_const(&a), lo_const(&b), hi_const(&b), lo_const(&a)) {
                    (Some(a_hi), Some(b_lo), _, _) if a_hi <= b_lo => a,
                    (_, _, Some(b_hi), Some(a_lo)) if b_hi <= a_lo => b,
                    _ => a.min_of(&b),
                }
            }
            _ => IntRange::default(),
        }
    }

    // ── guards ────────────────────────────────────────────────────────────

    /// Derive `(then, else)` interval facts for `subject + offset op other`.
    fn comparison_subject_refinement(
        &self,
        subject: DefId,
        offset: i128,
        other: &HirExpression,
        op: HirBinOp,
    ) -> LeafRefinement {
        let Some(neg_offset) = offset.checked_neg() else {
            return (None, None);
        };
        let bound = shift_range_by(&self.range_of_expr(other), neg_offset);
        let (then_range, else_range) = match op {
            HirBinOp::Lt => (upper_from(&bound, true), lower_from(&bound, false)),
            HirBinOp::LtEq => (upper_from(&bound, false), lower_from(&bound, true)),
            HirBinOp::Gt => (lower_from(&bound, true), upper_from(&bound, false)),
            HirBinOp::GtEq => (lower_from(&bound, false), upper_from(&bound, true)),
            HirBinOp::Eq | HirBinOp::StrictEq => (bound.clone(), IntRange::default()),
            _ => (IntRange::default(), bound.clone()),
        };
        let fact = |range: IntRange| {
            let range = range.normalized();
            (!range.is_unbounded()).then(|| (FactKey::Binding(subject), FactValue::range(range)))
        };
        (fact(then_range), fact(else_range))
    }

    /// Derive constant positive lower bounds (`len ≽ min_len`, `min_len ≽ 1`)
    /// on named collections' live lengths from integer comparisons involving
    /// `xs.length()` (optionally shifted by a constant offset `xs.length() ± c`),
    /// covering `>`, `>=`, `<`, `<=`, `==`, `!=`, symmetric operands, and
    /// fallthrough/negated edges.
    pub(super) fn live_length_min_guard(
        &self,
        cond: &HirExpression,
    ) -> (Vec<(FactKey, FactValue)>, Vec<(FactKey, FactValue)>) {
        let HirExpressionKind::Binary(op, lhs, rhs) = &cond.kind else {
            return (Vec::new(), Vec::new());
        };
        if !matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::LtEq
                | HirBinOp::Gt
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::StrictEq
                | HirBinOp::NotEq
                | HirBinOp::StrictNotEq
        ) || !self.is_integer_expr(lhs)
            || !self.is_integer_expr(rhs)
        {
            return (Vec::new(), Vec::new());
        }
        let lhs_len = self.peel_length_offset_source(lhs);
        let rhs_len = self.peel_length_offset_source(rhs);
        if let (Some((l_src, _)), Some((r_src, _))) = (lhs_len, rhs_len)
            && l_src == r_src
        {
            return (Vec::new(), Vec::new());
        }
        let mut then_facts = Vec::new();
        let mut else_facts = Vec::new();
        let mut collect = |source: DefId, offset: i128, other: &HirExpression, cmp: HirBinOp| {
            let other_range = self.range_of_expr(other);
            let other_lo = normalized_lo_const(&other_range);
            let other_exact = normalized_exact_const(&other_range);
            let (then_min, else_min) = match cmp {
                HirBinOp::Gt => (min_len_from_lower(other_lo, true, offset), None),
                HirBinOp::GtEq => (min_len_from_lower(other_lo, false, offset), None),
                HirBinOp::Lt => (None, min_len_from_lower(other_lo, false, offset)),
                HirBinOp::LtEq => (None, min_len_from_lower(other_lo, true, offset)),
                HirBinOp::Eq | HirBinOp::StrictEq => (
                    min_len_from_lower(other_lo, false, offset),
                    min_len_from_neq(other_exact, offset),
                ),
                HirBinOp::NotEq | HirBinOp::StrictNotEq => (
                    min_len_from_neq(other_exact, offset),
                    min_len_from_lower(other_lo, false, offset),
                ),
                _ => (None, None),
            };
            if let Some(min_len) = then_min {
                then_facts.push((FactKey::MinLength { source, min_len }, FactValue::default()));
            }
            if let Some(min_len) = else_min {
                else_facts.push((FactKey::MinLength { source, min_len }, FactValue::default()));
            }
        };
        if let Some((source, offset)) = lhs_len {
            collect(source, offset, rhs, *op);
        }
        if let Some((source, offset)) = rhs_len {
            collect(source, offset, lhs, flipped(*op));
        }
        (then_facts, else_facts)
    }

    /// Derive length lower bounds and symbolic length-ordering facts from string
    /// predicates (`starts_with`, `ends_with`, `contains`) and non-null probes on
    /// `find`-origin bindings.
    pub(super) fn string_guard_facts(
        &self,
        cond: &HirExpression,
    ) -> (Vec<(FactKey, FactValue)>, Vec<(FactKey, FactValue)>) {
        let mut then_facts = Vec::new();
        let mut else_facts = Vec::new();
        match &cond.kind {
            HirExpressionKind::MethodCall(recv, name, _, args, _)
                if args.len() == 1 && recv.ty.is_some() =>
            {
                let Some(interner) = self.interner else {
                    return (then_facts, else_facts);
                };
                let Some(recv_ty) = recv.ty else {
                    return (then_facts, else_facts);
                };
                let is_string_pred = radix_intrinsics::lookup_method_for_type_id(
                    recv_ty,
                    self.types,
                    interner.resolve(*name),
                    1,
                )
                .is_some_and(|entry| {
                    entry.receiver == IntrinsicReceiver::String
                        && matches!(
                            entry.mir_kind,
                            IntrinsicMirKind::Collection(
                                radix_types::MirCollectionOp::StartsWith
                                    | radix_types::MirCollectionOp::EndsWith
                                    | radix_types::MirCollectionOp::Contains
                            )
                        )
                });
                if !is_string_pred {
                    return (then_facts, else_facts);
                }
                let Some(source) = self.length_source(Self::peel_store_wrappers(recv)) else {
                    return (then_facts, else_facts);
                };
                if self.lookup_binding(source).is_none() {
                    return (then_facts, else_facts);
                }
                let min_len = self.expr_min_text_len(&args[0].expr);
                if min_len > 0 {
                    then_facts.push((FactKey::MinLength { source, min_len }, FactValue::default()));
                }
                if let Some(floor) = self.length_source(Self::peel_store_wrappers(&args[0].expr))
                    && floor != source
                    && self.lookup_binding(floor).is_some()
                {
                    then_facts.push((
                        FactKey::LengthAtLeast { source, floor },
                        FactValue::default(),
                    ));
                }
            }
            HirExpressionKind::TypeCheck {
                positive, expr, ty, ..
            } if matches!(
                self.types.get(self.resolve_inferred_type(*ty)),
                Type::Primitive(Primitive::None)
            ) =>
            {
                if let HirExpressionKind::Path(def_id) = &expr.kind
                    && let Some(origin) = self.flow.range_flow.find_origin(*def_id)
                    && origin.needle_min_len > 0
                    && self.lookup_binding(origin.haystack).is_some()
                {
                    let fact = (
                        FactKey::MinLength {
                            source: origin.haystack,
                            min_len: origin.needle_min_len,
                        },
                        FactValue::default(),
                    );
                    if *positive {
                        else_facts.push(fact);
                    } else {
                        then_facts.push(fact);
                    }
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs)
                if matches!(
                    op,
                    HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
                ) =>
            {
                let is_nil = |e: &HirExpression| {
                    matches!(e.kind, HirExpressionKind::Literal(HirLiteral::Nil))
                };
                let operand = match (is_nil(lhs), is_nil(rhs)) {
                    (false, true) => lhs,
                    (true, false) => rhs,
                    _ => return (then_facts, else_facts),
                };
                let equals = matches!(op, HirBinOp::Eq | HirBinOp::StrictEq);
                if let HirExpressionKind::Path(def_id) = &operand.kind
                    && let Some(origin) = self.flow.range_flow.find_origin(*def_id)
                    && origin.needle_min_len > 0
                    && self.lookup_binding(origin.haystack).is_some()
                {
                    let fact = (
                        FactKey::MinLength {
                            source: origin.haystack,
                            min_len: origin.needle_min_len,
                        },
                        FactValue::default(),
                    );
                    if equals {
                        else_facts.push(fact);
                    } else {
                        then_facts.push(fact);
                    }
                }
            }
            _ => {}
        }
        (then_facts, else_facts)
    }

    /// When a comparison has two distinct refinable subjects and at least one
    /// carries a constant offset (such as `n - 1 ≻ i` or `i + 1 ≺ n`), refine
    /// the right-hand subject in addition to the left-hand subject produced by
    /// `guard_refinement`. Bare-path comparisons (`i ≺ end`) are untouched.
    pub(super) fn secondary_offset_guard_refinement(
        &self,
        cond: &HirExpression,
    ) -> Option<LeafRefinement> {
        let HirExpressionKind::Binary(op, lhs, rhs) = &cond.kind else {
            return None;
        };
        if !matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::LtEq
                | HirBinOp::Gt
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::StrictEq
                | HirBinOp::NotEq
                | HirBinOp::StrictNotEq
        ) || !self.is_integer_expr(lhs)
            || !self.is_integer_expr(rhs)
        {
            return None;
        }
        let (l_def, l_off) = self.peel_offset_integer_subject(lhs)?;
        let (r_def, r_off) = self.peel_offset_integer_subject(rhs)?;
        if l_def == r_def || (l_off == 0 && r_off == 0) {
            return None;
        }
        Some(self.comparison_subject_refinement(r_def, r_off, lhs, flipped(*op)))
    }

    /// The `(then, else)` facts of an integer comparison leaf, or `None` when
    /// the leaf is not one (so the null/member probes get their turn).
    ///
    /// The operands must already be checked at the current flow point. When both are visible
    /// paths, the left is chosen as subject; swapping operands reverses ordered comparisons.
    /// Constant-offset subjects (`i + c`, `i - c`) shift the comparison bound by `-c` using
    /// checked arithmetic. `Some((None, None))` is still a recognized integer comparison, but
    /// yields no useful endpoints. Inequality's non-equal edge supplies no interval because it
    /// is disjoint; this query never applies the returned binding refinements itself. Compound
    /// Boolean expressions, short-circuit evaluation, and applying negation belong to `control`,
    /// which composes these leaf facts in evaluation order.
    pub(super) fn guard_refinement(&self, cond: &HirExpression) -> Option<LeafRefinement> {
        let HirExpressionKind::Binary(op, lhs, rhs) = &cond.kind else {
            return None;
        };
        let range_pair = match op {
            HirBinOp::InRange => Some((true, lhs, rhs)),
            HirBinOp::NotInRange => Some((false, lhs, rhs)),
            HirBinOp::Contains => Some((true, rhs, lhs)),
            HirBinOp::NotContains => Some((false, rhs, lhs)),
            _ => None,
        };
        if let Some((positive, value_expr, range_expr)) = range_pair {
            if !self.is_integer_expr(value_expr) {
                return None;
            }
            let (subject, offset) = self.peel_offset_integer_subject(value_expr)?;
            let neg_offset = offset.checked_neg()?;
            let HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                ..
            } = &range_expr.kind
            else {
                return None;
            };
            if step
                .as_deref()
                .and_then(crate::passes::const_int_value)
                .is_some_and(|step| step <= 0)
            {
                return None;
            }
            if step.as_deref().is_some_and(|step| {
                !self
                    .range_of_expr(step)
                    .proves_at_least(&BoundKey::Const(1), false)
            }) {
                return None;
            }
            let lo = lower_from(&self.range_of_expr(start), false);
            let hi = upper_from(&self.range_of_expr(end), *kind == HirRangeKind::Exclusive);
            let range = shift_range_by(
                &IntRange {
                    lo: lo.lo,
                    hi: hi.hi,
                    extra_hi: Vec::new(),
                },
                neg_offset,
            )
            .normalized();
            let fact = (!range.is_unbounded())
                .then(|| (FactKey::Binding(subject), FactValue::range(range)));
            return Some(if positive { (fact, None) } else { (None, fact) });
        }
        if !matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::LtEq
                | HirBinOp::Gt
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::StrictEq
                | HirBinOp::NotEq
                | HirBinOp::StrictNotEq
        ) || !self.is_integer_expr(lhs)
            || !self.is_integer_expr(rhs)
        {
            return None;
        }
        // The subject is the binding or size parameter (optionally shifted by a constant);
        // the comparison is read with it on the left.
        let (subject, offset, other, op) = match (
            self.peel_offset_integer_subject(lhs),
            self.peel_offset_integer_subject(rhs),
        ) {
            (Some((l_def, _)), Some((r_def, _))) if l_def == r_def => return Some((None, None)),
            (Some((def, off)), _) => (def, off, rhs, *op),
            (None, Some((def, off))) => (def, off, lhs, flipped(*op)),
            (None, None) => return None,
        };
        Some(self.comparison_subject_refinement(subject, offset, other, op))
    }

    // ── loops and coordinates ─────────────────────────────────────────────

    /// The interval a range loop's binder lies in, from the endpoints captured
    /// at entry. `None` means unsupported range syntax, no retained endpoint, or bounds
    /// that prove the walk empty, not an empty loop. A direction is selected only from proven
    /// absolute ordering; otherwise both possible directions contribute to a hull. Inclusive
    /// ranges include the end in either direction. An implied-zero range (`ante`/`usque`)
    /// Both ascending (`range`/`exclusive`/`inclusive`) and descending (`reverse`)
    /// finite ranges iterate members of the exact same interval `[start, end)` /
    /// `[start, end]`, and are empty when inverted.
    fn range_loop_interval(&self, iter: &HirExpression) -> Option<IntRange> {
        let HirExpressionKind::Range {
            start, end, kind, ..
        } = &iter.kind
        else {
            return None;
        };
        // Two direct reads of the same binding have the same captured value;
        // an exclusive walk between them has no members in either direction.
        if matches!(kind, HirRangeKind::Exclusive)
            && matches!((&start.kind, &end.kind),
                (HirExpressionKind::Path(a), HirExpressionKind::Path(b)) if a == b)
        {
            return None;
        }
        if let Some(direction) = radix_hir::unbounded_range_direction(end) {
            let start = self.range_of_expr(start);
            let interval = match direction {
                radix_hir::HirUnboundedRangeDirection::Ascending => IntRange {
                    lo: lower_through(false, start.lo.as_ref()),
                    hi: None,
                    extra_hi: Vec::new(),
                },
                radix_hir::HirUnboundedRangeDirection::Descending => IntRange {
                    lo: None,
                    hi: lower_through(false, start.hi.as_ref()),
                    extra_hi: Vec::new(),
                },
            };
            return Some(interval.normalized()).filter(|range| !range.is_unbounded());
        }
        let (start, end) = (self.range_of_expr(start), self.range_of_expr(end));
        let inclusive = matches!(kind, HirRangeKind::Inclusive);
        let interval = IntRange {
            lo: lower_through(false, start.lo.as_ref()),
            hi: upper_through(!inclusive, end.hi.as_ref()),
            extra_hi: Vec::new(),
        }
        .normalized();
        let proven_empty = matches!(
            (lo_const(&interval), hi_const(&interval)),
            (Some(lo), Some(hi)) if hi < lo
        );
        (!proven_empty)
            .then_some(interval)
            .filter(|range| !range.is_unbounded())
    }

    /// Normalize and conjoin a binder constraint, skipping entirely unbounded results.
    /// No undo record is kept: loop/local scope management owns later release or restoration.
    fn assume_binder(&mut self, binder: DefId, range: IntRange) {
        let range = range.normalized();
        if !range.is_unbounded() {
            self.flow.range_flow.assume(binder, &range);
        }
    }

    /// Seed an already-registered integer range binder before checking its body.
    /// Always records the name; missing/non-integer binding types and unsupported intervals
    /// add no range. The caller must release the binder or restore flow state at scope exit.
    #[doc(hidden)]
    pub fn seed_range_loop_binder(&mut self, binder: DefId, name: Symbol, iter: &HirExpression) {
        self.record_binding_name(binder, name);
        let integer = self
            .lookup_binding(binder)
            .is_some_and(|binding| self.is_integer(binding.ty));
        if !integer {
            return;
        }
        if let Some(interval) = self.range_loop_interval(iter) {
            self.assume_binder(binder, interval);
        }
    }

    /// Seed already-registered indexed-iteration or reduction/scan coordinate bindings.
    ///
    /// `dispatch_ty` is the selected iterable type. Arrays require exactly one coordinate;
    /// tensors/matrices require one per resolved axis. A missing `source` or unrecognized list
    /// path loses only its upper bound; an unresolved individual axis also retains a zero floor.
    /// Unsupported dispatch or rank mismatch seeds nothing, though names are still recorded.
    /// Coordinates must already have integer types: unlike range-loop seeding, this method
    /// trusts the iteration/reduction checker and does not inspect each binder's type.
    /// The caller owns scope release and mutation invalidation before entering the body.
    pub(super) fn seed_coordinates(
        &mut self,
        dispatch_ty: TypeId,
        source: Option<&HirExpression>,
        coordinates: &[(DefId, Symbol)],
    ) {
        self.seed_coordinates_partial(dispatch_ty, source, coordinates, PartialBind::Whole);
    }

    /// As [`Self::seed_coordinates`], for a bind that names the leading or the
    /// trailing axes of a ranked tensor (`partial`).
    pub(super) fn seed_coordinates_partial(
        &mut self,
        dispatch_ty: TypeId,
        source: Option<&HirExpression>,
        coordinates: &[(DefId, Symbol)],
        partial: PartialBind,
    ) {
        for (coordinate, name) in coordinates {
            self.record_binding_name(*coordinate, *name);
        }
        let resolved = self.resolve_inferred_type(dispatch_ty);
        let peeled = self.types.peel_access_marker(resolved).1;
        match self.types.get(peeled).clone() {
            Type::Space(def_id) => {
                let specialized = source.and_then(|expr| match &expr.kind {
                    HirExpressionKind::SpaceSpecialize { space } => {
                        let space_ref = space.to_space_ref()?;
                        self.types
                            .resolve_space_ref_domain_readonly(&space_ref)
                            .ok()
                            .flatten()
                    }
                    _ => None,
                });
                let domain_ref = specialized
                    .as_ref()
                    .or_else(|| self.types.space_domain(def_id));
                let Some(domain) = domain_ref else {
                    return;
                };
                let extents: Vec<_> = domain.axes.iter().map(|axis| axis.extent).collect();
                if extents.len() != coordinates.len() {
                    return;
                }
                for ((coordinate, _), extent) in coordinates.iter().zip(extents) {
                    let hi = axis_bound(self.types, &mut self.index_infer, extent)
                        .map(|key| Endpoint::new(key, true));
                    self.assume_binder(
                        *coordinate,
                        IntRange {
                            lo: Some(Endpoint::new(BoundKey::Const(0), false)),
                            hi,
                            extra_hi: Vec::new(),
                        },
                    );
                }
            }
            Type::Array(_) | Type::BoundedArray { .. } => {
                let [(coordinate, _)] = coordinates else {
                    return;
                };
                let hi = source
                    .and_then(|source| self.length_source(source))
                    .map(|source| Endpoint::new(self.flow.range_flow.live_length(source), true));
                self.assume_binder(
                    *coordinate,
                    IntRange {
                        lo: Some(Endpoint::new(BoundKey::Const(0), false)),
                        hi,
                        extra_hi: Vec::new(),
                    },
                );
            }
            Type::Tensor(_, shape) | Type::Matrix(_, shape) => {
                let Some(axes) = self.axis_bounds(shape) else {
                    return;
                };
                let Some(skip) = partial.skip(axes.len(), coordinates.len()) else {
                    return;
                };
                for ((coordinate, _), axis) in coordinates.iter().zip(&axes[skip..]) {
                    self.assume_binder(
                        *coordinate,
                        IntRange {
                            lo: Some(Endpoint::new(BoundKey::Const(0), false)),
                            hi: axis.clone().map(|key| Endpoint::new(key, true)),
                            extra_hi: Vec::new(),
                        },
                    );
                }
            }
            _ => {}
        }
    }

    /// The resolved extent of each axis of a shape; `None` per axis whose
    /// extent is an unsolved hole or unspecified, `None` overall for a shape
    /// that is not a literal or a tuple of dimensions. A scalar literal shape represents one
    /// axis; a bare symbolic shape is not promoted to a one-axis shape here. An empty tuple
    /// produces `Some` of an empty vector. Resolution may mutate index state and intern terms.
    /// Arithmetic within tuple dimensions is canonicalized by `axis_bound`, not by the root
    /// shape test. Dimension terms must satisfy that helper's nonzero-divisor precondition.
    pub(super) fn axis_bounds(&mut self, shape: IndexId) -> Option<Vec<Option<BoundKey>>> {
        let shape = self.resolve_index(shape);
        let dims = match self.types.get_index(shape).clone() {
            IndexExpr::Tuple(dims) => dims,
            IndexExpr::Literal(_) => vec![shape],
            _ => return None,
        };
        Some(
            dims.into_iter()
                .map(|dim| axis_bound(self.types, &mut self.index_infer, dim))
                .collect(),
        )
    }

    /// Forget interval facts for the supplied out-of-scope loop/reduction bindings.
    /// Also invalidates live-length dependents through the flow engine; binding registration
    /// and lexical scope teardown are separate. An empty iterator is a no-op.
    #[doc(hidden)]
    pub fn release_range_binders(&mut self, binders: impl IntoIterator<Item = DefId>) {
        for binder in binders {
            self.flow.range_flow.drop_subject(binder);
        }
    }

    /// Seed text/ASCII literal lengths, `slice` span lengths, and `find` provenance
    /// when a binding is initialized or reassigned from a recognized expression.
    pub(super) fn seed_text_binding_facts(&mut self, def_id: DefId, init: &HirExpression) {
        let peeled = Self::peel_store_wrappers(init);
        if let Some(len) = self.decoded_text_literal_len(peeled) {
            if len > 0 {
                self.flow.range_flow.assume_min_length(def_id, len);
            }
            self.flow.range_flow.assume_max_length(def_id, len);
            return;
        }
        let HirExpressionKind::MethodCall(recv, name, _, args, _) = &peeled.kind else {
            return;
        };
        if self.is_slice_method_call(recv, *name, args) {
            let span = self.slice_span_range(&args[0].expr, &args[1].expr);
            if let Some(lo) = lo_const(&span).filter(|&v| v > 0) {
                self.flow.range_flow.assume_min_length(def_id, lo);
            }
            if let Some(hi) = hi_const(&span).filter(|&v| v >= 0) {
                self.flow.range_flow.assume_max_length(def_id, hi);
            }
            return;
        }
        if self.is_text_find_call(recv, *name, args)
            && let Some(haystack) = self.length_source(Self::peel_store_wrappers(recv))
            && haystack != def_id
            && !expr_assigns_binding(init, haystack)
        {
            let needle_min_len = self.expr_min_text_len(&args[0].expr);
            let needle_source = self
                .length_source(Self::peel_store_wrappers(&args[0].expr))
                .map(|needle_def| (needle_def, self.flow.range_flow.version_of(needle_def)));
            let min_offset = args
                .get(1)
                .and_then(|off| lo_const(&self.range_of_expr(&off.expr)))
                .unwrap_or(0)
                .max(0);
            let haystack_version = self.flow.range_flow.version_of(haystack);
            self.flow.range_flow.set_find_origin(
                def_id,
                FindOrigin {
                    haystack,
                    haystack_version,
                    needle_min_len,
                    needle_source,
                    min_offset,
                },
            );
        }
    }

    /// A plain integer `let` or `mut` local holds its initializer's interval. A `wrapping`
    /// or `saturating` destination reduces at the store, so only a plain
    /// destination qualifies. Call after the local has been registered and its initializer
    /// checked. Missing initializer/binding metadata and non-plain slots are no-ops;
    /// ranged cells obtain their bounds from declared types rather than this seed path.
    pub(super) fn seed_let_range(&mut self, local: &radix_hir::HirLocal) {
        let Some(init) = local.init.as_ref() else {
            return;
        };
        self.seed_text_binding_facts(local.def_id, init);
        let Some(binding) = self.lookup_binding(local.def_id) else {
            return;
        };
        // A size witness seeded from a bare `unsigned` carrier is a natural
        // even though `is_plain_integer` excludes `unsigned` for ordinary
        // slots; the `N ≽ 0` meet below is exactly its declared meaning.
        let unsigned_size_witness = local.size != radix_hir::HirLocalSize::None
            && self.is_unsigned_integer_carrier(binding.ty);
        if self.is_plain_integer(binding.ty) || unsigned_size_witness {
            let mut range = self.range_of_expr(init);
            // `let size N ← n` and `const size N = k` witness natural values (`N ≽ 0`).
            if local.size != radix_hir::HirLocalSize::None {
                range = range.meet(&IntRange::from_lo(BoundKey::Const(0), false));
            }
            self.assume_binder(local.def_id, range);
        }
    }

    /// Re-seed a bare plain-integer binding after an ordinary assignment (`target ← rhs`).
    /// Projected stores, non-plain slots, and failed stores are skipped; any self-reference
    /// to `BoundKey::Binding(def_id)` is stripped so a variable never bounds itself.
    pub(super) fn seed_assigned_integer_range(&mut self, target: &HirExpression, range: IntRange) {
        let HirExpressionKind::Path(def_id) = &target.kind else {
            return;
        };
        let Some(binding) = self.lookup_binding(*def_id) else {
            return;
        };
        if !self.is_plain_integer(binding.ty) {
            return;
        }
        let sanitized = filter_range_subjects(range, |key_def| key_def != *def_id);
        self.assume_binder(*def_id, sanitized);
    }

    /// Static inclusive lower bound known from `def_id`'s size parameter status,
    /// ranged-cell declaration, or immutable non-decimal integer width (e.g. `u32` -> `0`).
    pub(super) fn declared_binding_lo(&self, def_id: DefId) -> Option<i128> {
        self.declared_binding_lo_from_env(def_id)
    }

    fn declared_binding_lo_from_env(&self, def_id: DefId) -> Option<i128> {
        declared_binding_lo_fields(
            &self.fn_scope,
            &self.scopes,
            self.types,
            &self.infer,
            &self.nominals,
            self.resolver,
            def_id,
        )
    }
}

pub(super) fn declared_binding_lo_fields(
    fn_scope: &super::state::FunctionScopeFrame,
    scopes: &super::ScopeStack,
    types: &super::TypeTable,
    infer: &super::state::InferState,
    nominals: &super::state::NominalDecls,
    resolver: &super::Resolver,
    def_id: DefId,
) -> Option<i128> {
    let size_param = fn_scope.size_params.contains_def(def_id)
        || resolver
            .get_symbol(def_id)
            .is_some_and(|sym| sym.kind == crate::SymbolKind::IndexParam);
    if size_param {
        return Some(i128::from(
            nominals.lane_positive_size_params.contains(&def_id),
        ));
    }
    let binding = scopes.lookup(&def_id)?;
    let mut resolved = binding.ty;
    while let Type::Infer(var) = types.get(resolved) {
        let Some(next) = infer.substitutions.borrow().get(var).copied() else {
            break;
        };
        resolved = next;
    }
    let resolved_ty = types.peel_access_marker(resolved).1;
    let cell_lo = match types.get(resolved_ty) {
        Type::RangedInt { lo, .. } => finite(*lo),
        Type::WitnessRangedInt { lo, .. } => super::flow_range::witness_endpoint(types, *lo, false)
            .and_then(|ep| match ep.key {
                BoundKey::Const(value) => {
                    if ep.strict {
                        value.checked_add(1)
                    } else {
                        Some(value)
                    }
                }
                _ => None,
            }),
        _ => None,
    };
    let width_lo = (!binding.mutable)
        .then(|| match types.get(resolved_ty) {
            Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => {
                width.integer_range().map(|(lo, _)| lo)
            }
            _ => None,
        })
        .flatten();
    match (cell_lo, width_lo) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

pub(super) fn filter_range_subjects(
    range: IntRange,
    allow_def: impl Fn(DefId) -> bool,
) -> IntRange {
    let keep = |endpoint: &Endpoint| match &endpoint.key {
        BoundKey::Binding(def_id) | BoundKey::LiveLength { source: def_id, .. } => {
            allow_def(*def_id)
        }
        BoundKey::Const(_) | BoundKey::Axis(_) => true,
    };
    let kept_hi: Vec<Endpoint> = range.ceilings().filter(|ep| keep(ep)).cloned().collect();
    let mut filtered = IntRange {
        lo: range.lo.filter(&keep),
        hi: None,
        extra_hi: Vec::new(),
    };
    filtered.set_ceilings(kept_hi);
    filtered.normalized()
}

/// `x ⋈ y` read with the operands swapped.
fn flipped(op: HirBinOp) -> HirBinOp {
    match op {
        HirBinOp::Lt => HirBinOp::Gt,
        HirBinOp::Gt => HirBinOp::Lt,
        HirBinOp::LtEq => HirBinOp::GtEq,
        HirBinOp::GtEq => HirBinOp::LtEq,
        other => other,
    }
}

/// `x < y` / `x ≼ y` from `y`'s upper bound: `x` is below it too.
fn upper_from(bound: &IntRange, strict: bool) -> IntRange {
    let mut range = IntRange {
        lo: None,
        hi: None,
        extra_hi: Vec::new(),
    };
    range.set_ceilings(
        bound
            .ceilings()
            .filter_map(|endpoint| upper_through(strict, Some(endpoint)))
            .collect(),
    );
    range
}

/// `x > y` / `x ≽ y` from `y`'s lower bound: `x` is above it too.
fn lower_from(bound: &IntRange, strict: bool) -> IntRange {
    IntRange {
        lo: lower_through(strict, bound.lo.as_ref()),
        hi: None,
        extra_hi: Vec::new(),
    }
}
