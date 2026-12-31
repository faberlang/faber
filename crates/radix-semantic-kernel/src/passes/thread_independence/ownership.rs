//! Lane-axis and row-ownership certificates for shared writes and reads.
//!
//! A lane nest writes disjointly to shared storage when every write to a root
//! preserves a common lane-to-slice proof:
//! - `RowOwnership::Leading`: single-axis leading coordinate `offset + lane`,
//! - `RowOwnership::LeadingPrefix`: multi-axis leading prefix forming a
//!   bijective permutation of all bare enclosing lane coordinates, followed by
//!   inner-loop/serial trailing axes that do not reuse any lane coordinate,
//! - `RowOwnership::ChannelAxes`: non-leading or multi-axis lane coordinates at
//!   identical physical axis positions, with non-lane axes restricted to
//!   lane-invariant expressions and serial `for range` loop binders,
//! - `RowOwnership::Flattened`: single-axis flattened stride `offset + lane *
//!   pitch + residual` with bounded residual.
//!
//! Reads of a written root are admitted without an exact coordinate match only
//! when they preserve the group-wide certificate identically (and for
//! `ChannelAxes`, only when a serial loop binder participates so non-serial
//! cross-row invariant reads fail closed with `E0884`).

use super::{Access, Coordinate, LoopCtx};
use handroll::FxHashSet;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{
    BitsWidth, EXACT_COUNT_BUDGET, FieldAddress, FieldLayout, Primitive, SpaceCardinality,
    SpaceRef, Type, TypeId, TypeTable,
};

/// Maximum admitted member count / base capacity examined when proving that
/// distinct logical points in a bit-packed masked or filtered field land in
/// disjoint 32-bit `u32` read-modify-write words. Larger domains fail closed.
const PACKED_WORD_PROOF_BUDGET: u128 = 256;

/// Physical write unit of a field element's backing storage (`#4458`).
///
/// WHY: Logical point uniqueness is necessary but not sufficient for race-free
/// concurrent writes. Elements backed by `DenseStorage::PackedWords` /
/// `DenseStorage::PackedFloatWords` share 32-bit `u32` read-modify-write words
/// across adjacent slots when `bits % 32 != 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum FieldStorageUnit {
    /// Each element occupies its own independently addressable cell (`f32`, `f64`,
    /// `i32`, `i64`, `u8`, `u32`, `u64`, `bool` byte, `i8`, `i16`, `u16`, `f16`, `bf16`, etc.).
    IndependentElement,
    /// Bit-packed sub-word or unaligned element sharing 32-bit LSB-first RMW words.
    PackedWordRmw { bits: u8 },
}

/// Classify a semantic field element type by its physical write unit.
#[must_use]
pub(super) fn field_storage_unit(types: &TypeTable, element: TypeId) -> FieldStorageUnit {
    let mut current = types.peel_access_marker(element).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::SizedNumeric(Primitive::Int, width) if width.is_non_native_int() => {
                let bits = match width {
                    radix_types::NumericWidth::SignedBits(b)
                    | radix_types::NumericWidth::UnsignedBits(b)
                        if *b > 0 && *b < 64 && *b % 32 != 0 =>
                    {
                        *b as u8
                    }
                    _ => return FieldStorageUnit::IndependentElement,
                };
                return FieldStorageUnit::PackedWordRmw { bits };
            }
            Type::SizedNumeric(Primitive::Float, width) if width.is_non_native_float() => {
                let Some(bits) = width.float_bit_width() else {
                    return FieldStorageUnit::IndependentElement;
                };
                if bits == 0 || bits % 32 == 0 {
                    return FieldStorageUnit::IndependentElement;
                }
                return FieldStorageUnit::PackedWordRmw { bits };
            }
            Type::SizedNumeric(Primitive::Int, width) if width.is_non_native_decimal() => {
                let Some(bits) = width.decimal_bit_width() else {
                    return FieldStorageUnit::IndependentElement;
                };
                if bits == 0 || bits % 32 == 0 {
                    return FieldStorageUnit::IndependentElement;
                }
                return FieldStorageUnit::PackedWordRmw { bits };
            }
            Type::Bits(BitsWidth::Width(bits)) => {
                if *bits == 0 || *bits >= 64 || *bits % 32 == 0 {
                    return FieldStorageUnit::IndependentElement;
                }
                return FieldStorageUnit::PackedWordRmw { bits: *bits as u8 };
            }
            _ => return FieldStorageUnit::IndependentElement,
        }
    }
}

/// Whether two distinct admitted points in `loop_domain` may touch the same
/// 32-bit `u32` word when writing `field_domain` with `layout` and `bits` per
/// element under ordinary non-atomic read-modify-write stores.
///
/// Fails closed (`true`) whenever domain resolution, cardinality, subset proof,
/// or bounded enumeration cannot prove disjoint physical words.
pub(super) fn packed_word_shares_cell(
    bits: u8,
    layout: FieldLayout,
    loop_domain: &SpaceRef,
    field_domain: &SpaceRef,
    types: &TypeTable,
) -> bool {
    if bits == 0 || bits % 32 == 0 {
        return false;
    }
    if types
        .prove_field_key_domain(loop_domain, field_domain)
        .is_err()
    {
        return true;
    }
    if radix_types::space_mapping::is_mapping_ref(loop_domain, types)
        || radix_types::space_mapping::is_mapping_ref(field_domain, types)
    {
        return true;
    }
    let Ok(Some(loop_spec)) = types.resolve_space_ref_domain_readonly(loop_domain) else {
        return true;
    };
    let Ok(Some(field_spec)) = types.resolve_space_ref_domain_readonly(field_domain) else {
        return true;
    };
    let Ok(loop_metrics) = loop_spec.metrics_with_budget(types, EXACT_COUNT_BUDGET) else {
        return true;
    };
    let Ok(field_metrics) = field_spec.metrics_with_budget(types, EXACT_COUNT_BUDGET) else {
        return true;
    };
    let (SpaceCardinality::Exact(loop_count), SpaceCardinality::Exact(field_count)) =
        (loop_metrics.cardinality, field_metrics.cardinality)
    else {
        return true;
    };
    let (Some(loop_len), Some(field_len)) = (loop_count.to_u128(), field_count.to_u128()) else {
        return true;
    };
    if loop_len <= 1 {
        return false;
    }
    // Compact layout packs admitted members contiguously in 1-D slots `0..field_len`.
    // When every member is written (`loop_len == field_len >= 2`), adjacent slots
    // always share word 0 for `bits % 32 != 0`.
    if layout == FieldLayout::Compact && loop_len == field_len {
        return true;
    }
    let Some(loop_cap) = loop_metrics.capacity.and_then(|c| c.to_u128()) else {
        return true;
    };
    if loop_cap > PACKED_WORD_PROOF_BUDGET {
        return true;
    }
    let bits_u128 = u128::from(bits);
    let mut seen_words: FxHashSet<(u128, u128)> = FxHashSet::default();
    let mut visited = 0_u128;
    for raw_pos in 0..loop_cap {
        let dense = radix_types::DensePosition(raw_pos);
        let Ok(decoded) = loop_spec.decode_dense_position(dense, types) else {
            return true;
        };
        if !decoded.is_member {
            continue;
        }
        visited += 1;
        let Ok(address) =
            types.translate_field_coords(loop_domain, &decoded.coordinates, field_domain, layout)
        else {
            return true;
        };
        let (row, col) = match address {
            FieldAddress::CompactOrdinal(ord) => (0_u128, u128::from(ord.0)),
            FieldAddress::MaskedPosition {
                dense_position,
                axis_indices,
            } => {
                let inner_cols = axis_indices.last().copied().unwrap_or(0);
                let row = if let Some(last_extent) = field_spec
                    .extents()
                    .last()
                    .and_then(|id| {
                        radix_types::evaluate_index_dimension(*id, types)
                            .ok()
                            .flatten()
                    })
                    .filter(|&e| e > 0)
                {
                    u128::from(dense_position.0) / u128::from(last_extent)
                } else {
                    0
                };
                (row, u128::from(inner_cols))
            }
        };
        let Some(bit_start) = col.checked_mul(bits_u128) else {
            return true;
        };
        let Some(bit_end) = bit_start
            .checked_add(bits_u128)
            .and_then(|end| end.checked_sub(1))
        else {
            return true;
        };
        let word_lo = bit_start / 32;
        let word_hi = bit_end / 32;
        for word in word_lo..=word_hi {
            if !seen_words.insert((row, word)) {
                return true;
            }
        }
    }
    visited != loop_len
}

/// Checked lane-to-storage disjoint-write certificate for a `Type::Field` root
/// accessed inside a single `thread lane` space loop (`#4458`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct FieldLaneCertificate {
    pub(super) lane: DefId,
    pub(super) loop_domain: SpaceRef,
    pub(super) field_domain: SpaceRef,
    pub(super) layout: FieldLayout,
    pub(super) storage_unit: FieldStorageUnit,
}

impl FieldLaneCertificate {
    /// Whether this certificate allows concurrent writes on the field's backing
    /// storage unit (either independent element cells or proven-disjoint packed words).
    pub(super) fn to_hir_proof(
        &self,
        is_write: bool,
    ) -> radix_hir::shape_obligations::FieldLaneProof {
        let (independent_element, packed_bits) = match self.storage_unit {
            FieldStorageUnit::IndependentElement => (true, None),
            FieldStorageUnit::PackedWordRmw { bits } => (false, Some(bits)),
        };
        radix_hir::shape_obligations::FieldLaneProof {
            loop_domain: self.loop_domain.clone(),
            field_domain: self.field_domain.clone(),
            layout: self.layout,
            is_write,
            independent_element,
            packed_bits,
        }
    }
}

/// Field domain/layout metadata attached to a single `Type::Field` index access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FieldAccessInfo {
    pub(super) field_domain: SpaceRef,
    pub(super) layout: FieldLayout,
    pub(super) element: TypeId,
}

/// Outcome of certifying a `Type::Field` write inside a lane loop.
pub(super) enum FieldWriteVerdict {
    /// Disjoint write proven with the given certificate.
    Certified(FieldLaneCertificate),
    /// Distinct logical points share a 32-bit packed read-modify-write word.
    PackedWordConflict,
    /// Key does not match the lane's own point binder or domain containment is unproved.
    NotOwnCoordinate,
}

/// Whether `variable` is invariant across all lanes in `loops`: not declared
/// inside any lane body and not one of the loops' lane coordinates.
fn is_lane_invariant_var(loops: &[LoopCtx], variable: DefId) -> bool {
    !loops.iter().any(|ctx| ctx.owned.contains(&variable))
        && !loops
            .iter()
            .any(|ctx| ctx.coords.iter().any(|c| c.names(variable)))
}

/// A coordinate component that is the same for every lane: a constant, or a
/// def declared outside the proved loop. Lane coordinates and the locals a lane
/// body declares differ per lane. Direct writes to outer locals are refused by `BodyProof::write`,
/// so treating an outer def as invariant does not authorize a body that changes that def.
pub(super) fn lane_invariant(loops: &[LoopCtx], coord: &Coordinate) -> bool {
    coord
        .terms
        .iter()
        .all(|(variable, _)| is_lane_invariant_var(loops, *variable))
}

/// Strip lane-invariant terms and constant offset from `coord`, leaving only
/// the terms that vary across lanes (lane coordinates and lane-local defs).
pub(super) fn lane_terms_only(loops: &[LoopCtx], coord: &Coordinate) -> Coordinate {
    Coordinate {
        terms: coord
            .terms
            .iter()
            .copied()
            .filter(|(variable, _)| !is_lane_invariant_var(loops, *variable))
            .collect(),
        offset: 0,
    }
}

/// Keep only the lane-invariant terms and constant offset of `coord`.
fn lane_invariant_part(loops: &[LoopCtx], coord: &Coordinate) -> Coordinate {
    Coordinate {
        terms: coord
            .terms
            .iter()
            .copied()
            .filter(|(variable, _)| is_lane_invariant_var(loops, *variable))
            .collect(),
        offset: coord.offset,
    }
}

/// Split `coord` into the two parts of a flattened row: the lane-invariant
/// terms with no constant offset, and the lane-local terms carrying `coord`'s
/// constant offset. The parts' terms partition `coord`'s terms.
fn split_lane_parts(loops: &[LoopCtx], coord: &Coordinate) -> (Coordinate, Coordinate) {
    (
        Coordinate {
            offset: 0,
            ..lane_invariant_part(loops, coord)
        },
        Coordinate {
            offset: coord.offset,
            ..lane_terms_only(loops, coord)
        },
    )
}

/// One lane-bound coordinate axis in a physical tensor address.
///
/// WHY: Disjointness across concurrent lanes depends on both which physical
/// axis carries a lane binder and its lane-invariant displacement; differing
/// axis positions or offsets can collide across lanes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct LaneAxis {
    pub(super) axis: usize,
    pub(super) lane: DefId,
    pub(super) offset: Coordinate,
}

/// Common ownership evidence that lets distinct physical writes share one
/// lane-owned slice or row. Exact-coordinate writes need no such certificate;
/// differing addresses do.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum RowOwnership {
    /// The first storage axis is the one-dimensional lane coordinate plus a common
    /// lane-invariant offset.
    Leading { lane: DefId, offset: Coordinate },
    /// A leading slice prefix `0..prefix.len()` is a bijective permutation of
    /// all bare enclosing lane coordinates (zero offsets), and trailing axes
    /// select cells inside that lane-owned slice without reusing lane coords.
    LeadingPrefix { prefix: Vec<DefId> },
    /// Non-leading or multi-axis lane coordinates sit at fixed physical axes
    /// with common lane-invariant offsets, while non-lane axes use only
    /// lane-invariant expressions and serial `for range` loop binders.
    ChannelAxes { rank: usize, axes: Vec<LaneAxis> },
    /// A flattened row has the same positive pitch and lane-invariant offset for every write in
    /// the group. `lane` is its single lane definition; every lane-varying leading-axis residual
    /// must lie in `[0, pitch)`.
    Flattened {
        lane: DefId,
        pitch: i128,
        offset: Coordinate,
    },
    /// A single-level `thread lane` space loop writing a `Type::Field` root at its
    /// own admitted point binder `cert.lane`, with physical storage-unit disjointness
    /// verified (including packed-word RMW checks for sub-word/unaligned types).
    FieldKey(FieldLaneCertificate),
}

/// Static two-axis geometry needed to prove an interleaved row write
/// (`dst[[r, w * pitch + s]]` with `pitch >= lane_extent`).
#[derive(Clone, Copy, Debug)]
pub(super) struct InterleavedContext {
    pub(super) src_rows: i128,
    pub(super) lane_extent: i128,
    pub(super) dst_rows: i128,
    pub(super) dst_cols: i128,
}

/// Classification outcome for a single write access.
pub(super) struct RowClassification {
    pub(super) axis_owned: bool,
    pub(super) flattened_lane_row: bool,
    pub(super) interleaved_row: bool,
    pub(super) ownership: Option<RowOwnership>,
    pub(super) has_serial_channel: bool,
    pub(super) permuted_prefix: bool,
    pub(super) has_inner_prefix: bool,
}

/// Addresses written through one backing root, plus the ownership proof common to every write.
/// The certificate is discarded as soon as any member lacks the same row ownership.
#[derive(Clone, Default)]
#[doc(hidden)]
pub struct WrittenAccesses {
    /// Distinct physical addresses in first-write order, compared by stored coordinate form.
    #[doc(hidden)]
    pub coordinates: Vec<Vec<Coordinate>>,
    /// Common row certificate, or `None` if absent or lost after incompatible writes. Once lost,
    /// a later differing write cannot restore the certificate for the whole group.
    #[doc(hidden)]
    pub ownership: Option<RowOwnership>,
    /// The axis-to-lane-binder permutation established by exact-coordinate writes. Unlike row
    /// ownership, this remains meaningful when no axis/row certificate exists.
    pub(super) lane_permutation: Option<Vec<DefId>>,
    /// Whether any write to this root used a serial `for range` loop binder on
    /// a non-lane axis under a `ChannelAxes` certificate.
    pub(super) has_serial_channel: bool,
    /// Span of the second distinct write under `ChannelAxes`, reported if no
    /// serial loop binder ever appears across the root's writes.
    second_channel_write_span: Option<Span>,
    /// Whether any `LeadingPrefix` write used a permuted lane prefix.
    permuted_prefix: bool,
    /// Whether any `LeadingPrefix` write used a non-invariant (inner-loop or
    /// lane-local) coordinate in its trailing axes.
    has_inner_prefix: bool,
    /// Span of the first `LeadingPrefix` write, reported if a permuted prefix
    /// has only lane-invariant trailing coordinates across the whole write group.
    first_prefix_write_span: Option<Span>,
}

impl WrittenAccesses {
    /// Record one physical write, returning whether it conflicts with earlier writes.
    /// Coordinates and the first permutation accumulate; ownership evidence survives only
    /// while every recorded write has the same certificate.
    #[doc(hidden)]
    pub fn record(
        &mut self,
        physical: Vec<Coordinate>,
        ownership: Option<RowOwnership>,
        lane_permutation: Option<Vec<DefId>>,
    ) -> bool {
        let had_writes = !self.coordinates.is_empty();
        let differing = self.coordinates.iter().any(|old| *old != physical);
        let permutation_conflict = lane_permutation
            .as_ref()
            .zip(self.lane_permutation.as_ref())
            .is_some_and(|(new, old)| new != old);
        let conflict = permutation_conflict
            || (differing
                && self
                    .ownership
                    .as_ref()
                    .is_none_or(|old| ownership.as_ref() != Some(old)));
        if self.lane_permutation.is_none() {
            self.lane_permutation = lane_permutation;
        }
        if !self.coordinates.contains(&physical) {
            self.coordinates.push(physical);
        }
        self.ownership = if had_writes && self.ownership != ownership {
            None
        } else {
            ownership
        };
        conflict
    }

    /// Track whether any `ChannelAxes` write used a serial `for range` loop binder.
    pub(super) fn record_channel_write(&mut self, has_serial: bool, span: Span) {
        if has_serial {
            self.has_serial_channel = true;
        }
        if matches!(self.ownership, Some(RowOwnership::ChannelAxes { .. }))
            && self.coordinates.len() > 1
            && self.second_channel_write_span.is_none()
        {
            self.second_channel_write_span = Some(span);
        }
    }

    /// Track whether a `LeadingPrefix` write is permuted and uses an inner
    /// (non-invariant) trailing coordinate.
    pub(super) fn record_prefix_write(&mut self, permuted: bool, has_inner: bool, span: Span) {
        if permuted {
            self.permuted_prefix = true;
        }
        if has_inner {
            self.has_inner_prefix = true;
        }
        if matches!(self.ownership, Some(RowOwnership::LeadingPrefix { .. }))
            && self.first_prefix_write_span.is_none()
        {
            self.first_prefix_write_span = Some(span);
        }
    }

    /// Drop a `ChannelAxes` certificate across multiple distinct writes if no
    /// serial `for range` loop binder appeared in any write to this root.
    ///
    /// WHY: Distinct lane-invariant rows on a non-leading axis (e.g. `cache[[pos, j]]`
    /// and `cache[[0, j]]`) must continue to report `inconsistent_written_coordinate`
    /// rather than silently merging outside a serial loop.
    pub(super) fn finalize_channel_writes(&mut self) -> Option<Span> {
        if matches!(self.ownership, Some(RowOwnership::ChannelAxes { .. }))
            && self.coordinates.len() > 1
            && !self.has_serial_channel
        {
            self.ownership = None;
            return self.second_channel_write_span;
        }
        None
    }

    /// Drop a permuted `LeadingPrefix` certificate when no write in the group
    /// used an inner-loop / lane-local trailing coordinate (preserving the
    /// exact-rank refusal on static `o[[p, i, 0]]` stores).
    pub(super) fn finalize_prefix_writes(&mut self) -> Option<Span> {
        if matches!(self.ownership, Some(RowOwnership::LeadingPrefix { .. }))
            && self.permuted_prefix
            && !self.has_inner_prefix
        {
            self.ownership = None;
            return self.first_prefix_write_span;
        }
        None
    }
}

/// Check non-lane axes for a `ChannelAxes` access: every variable must be
/// either lane-invariant or a serial `for range` loop binder in scope, and
/// return whether at least one serial binder appears.
fn non_lane_axes_serial_or_invariant(
    loops: &[LoopCtx],
    physical: &[Coordinate],
    axes: &[LaneAxis],
    serial_binders: &[DefId],
) -> Option<bool> {
    let mut uses_serial = false;
    for (axis, coord) in physical.iter().enumerate() {
        if axes.iter().any(|entry| entry.axis == axis) {
            continue;
        }
        for (variable, _) in &coord.terms {
            if serial_binders.contains(variable) {
                uses_serial = true;
            } else if !is_lane_invariant_var(loops, *variable) {
                return None;
            }
        }
    }
    Some(uses_serial)
}

struct LeadingPrefixMatch {
    prefix: Vec<DefId>,
    permuted: bool,
    has_inner: bool,
}

/// Match a multi-axis leading prefix (`lanes.len() >= 2`, `physical.len() >
/// lanes.len()`) where `physical[..lanes.len()]` is a bijective permutation of
/// all bare enclosing lane coordinates (no offsets/shifts), and trailing axes
/// `physical[lanes.len()..]` do not reuse any enclosing lane coordinate.
fn match_leading_prefix(
    loops: &[LoopCtx],
    access: &Access,
    physical: &[Coordinate],
) -> Option<LeadingPrefixMatch> {
    if !access.every_loop_has_coordinates || access.composed.len() < 2 {
        return None;
    }
    let mut lanes = Vec::with_capacity(access.composed.len());
    for coord in &access.composed {
        let lane = coord.plain_variable()?;
        if lanes.contains(&lane) {
            return None;
        }
        lanes.push(lane);
    }
    if physical.len() <= lanes.len() {
        return None;
    }
    let (leading, trailing) = physical.split_at(lanes.len());
    let mut seen = vec![false; lanes.len()];
    let mut prefix = Vec::with_capacity(lanes.len());
    for coord in leading {
        let lane = coord.plain_variable()?;
        let pos = lanes.iter().position(|candidate| *candidate == lane)?;
        if seen[pos] {
            return None;
        }
        seen[pos] = true;
        prefix.push(lane);
    }
    if trailing
        .iter()
        .any(|coord| lanes.iter().any(|lane| coord.names(*lane)))
    {
        return None;
    }
    let permuted = prefix != lanes;
    let has_inner = trailing.iter().any(|coord| !lane_invariant(loops, coord));
    Some(LeadingPrefixMatch {
        prefix,
        permuted,
        has_inner,
    })
}

/// Match every lane coordinate in `access.composed` (in declaration order) to a
/// distinct physical axis `axis` of `physical`, where `physical[axis]` equals
/// the bare coordinate `lane`, and no non-lane axis names any lane coordinate
/// (nor any lane-local non-serial variable).
fn match_channel_axes(
    loops: &[LoopCtx],
    access: &Access,
    physical: &[Coordinate],
) -> Option<(Vec<LaneAxis>, bool)> {
    if !access.every_loop_has_coordinates
        || access.composed.is_empty()
        || physical.len() < access.composed.len()
    {
        return None;
    }
    let mut lanes = Vec::with_capacity(access.composed.len());
    for coord in &access.composed {
        let lane = coord.plain_variable()?;
        if lanes.contains(&lane) {
            return None;
        }
        lanes.push(lane);
    }
    let mut matched = Vec::with_capacity(lanes.len());
    for (axis, coord) in physical.iter().enumerate() {
        let mut named = lanes.iter().copied().filter(|lane| coord.names(*lane));
        let Some(lane) = named.next() else {
            continue;
        };
        // EDGE: One physical axis naming two distinct lane coordinates cannot
        // separate concurrent lanes on both axes.
        if named.next().is_some() {
            return None;
        }
        let expected_lane = *lanes.get(matched.len())?;
        if lane != expected_lane {
            return None;
        }
        // EDGE: Shifted or offset lane coordinates (e.g. `p + 1` or `c + 1`)
        // on channel/prefix axes stay refused fail-closed.
        if coord.plain_variable() != Some(lane) {
            return None;
        }
        matched.push(LaneAxis {
            axis,
            lane,
            offset: Coordinate::constant(0),
        });
    }
    if matched.len() != lanes.len() {
        return None;
    }
    let uses_serial =
        non_lane_axes_serial_or_invariant(loops, physical, &matched, &access.serial_binders)?;
    Some((matched, uses_serial))
}

/// Whether `leading`, the leading storage coordinate of a write of a
/// one-coordinate lane loop, is that lane's own flattened row: `lane * pitch`
/// plus a lane-invariant offset (zero constant offset) and a lane-varying
/// residual whose value interval, over the counted-loop binder ranges in scope
/// at the write, stays inside `[0, pitch)`. The lane variable must not be named
/// again by the rest of the address. A stride that does not cover the residual
/// (`h[[k + j]]` with a wide `j`), an unbounded residual and a reused lane
/// coordinate all keep the decline. The proved pitch and lane-invariant offset
/// are returned as part of the common ownership certificate for multiple writes.
fn flattened_row_pitch(
    loops: &[LoopCtx],
    lane_coord: &Coordinate,
    leading: &Coordinate,
    rest: &[Coordinate],
    ranges: &[(DefId, (i128, i128))],
) -> Option<(i128, Coordinate)> {
    let lane = lane_coord.plain_variable()?;
    if !rest.iter().all(|coord| !coord.names(lane)) {
        return None;
    }
    let pitch = leading.coefficient(lane)?;
    if pitch < 1 {
        return None;
    }
    let without_lane = leading.clone().without(lane);
    let (offset, local) = split_lane_parts(loops, &without_lane);
    local
        .interval(ranges)
        .is_some_and(|(lo, hi)| lo >= 0 && hi < pitch)
        .then_some((pitch, offset))
}

/// Prove a narrow two-axis interleaved write: an unchanged leading row axis
/// and a second coordinate `serial * pitch + lane` (in either term order) with
/// `pitch >= lane_extent`, a proven bounded serial loop binder, and checked
/// bounds inside `[0, dst_cols)`.
///
/// No `RowOwnership` certificate is produced: this admits the disjoint write
/// site without widening read permissions or allowing differing second writes.
fn match_interleaved_row(
    access: &Access,
    physical: &[Coordinate],
    ctx: InterleavedContext,
) -> bool {
    if access.depth != 1 || !access.every_loop_has_coordinates || access.composed.len() != 2 {
        return false;
    }
    if ctx.src_rows < 1 || ctx.lane_extent < 1 || ctx.dst_rows < ctx.src_rows || ctx.dst_cols < 1 {
        return false;
    }
    let Some(row) = access.composed[0].plain_variable() else {
        return false;
    };
    let Some(lane) = access.composed[1].plain_variable() else {
        return false;
    };
    if row == lane {
        return false;
    }
    let [row_coord, col_coord] = physical else {
        return false;
    };
    if row_coord.plain_variable() != Some(row) {
        return false;
    }
    if col_coord.names(row) || col_coord.coefficient(lane) != Some(1) {
        return false;
    }
    let without_lane = col_coord.clone().without(lane);
    if without_lane.offset != 0 {
        return false;
    }
    let [(serial, pitch)] = without_lane.terms.as_slice() else {
        return false;
    };
    if *serial == row || *serial == lane || *pitch < ctx.lane_extent {
        return false;
    }
    if !access.serial_binders.contains(serial) {
        return false;
    }
    let Some((lo, hi)) = access
        .ranges
        .iter()
        .find(|(def, _)| def == serial)
        .map(|(_, range)| *range)
    else {
        return false;
    };
    if lo > hi {
        return false;
    }
    let Some(max_lane) = ctx.lane_extent.checked_sub(1) else {
        return false;
    };
    let Some(min_col) = lo.checked_mul(*pitch) else {
        return false;
    };
    let Some(max_col) = hi
        .checked_mul(*pitch)
        .and_then(|hi| hi.checked_add(max_lane))
    else {
        return false;
    };
    min_col >= 0 && max_col < ctx.dst_cols
}

/// Classify the lane-owned row or channel axes independently of diagnostics
/// and ledger updates.
pub(super) fn classify_row(
    loops: &[LoopCtx],
    access: &Access,
    physical: Option<&[Coordinate]>,
    writes_source: bool,
    interleaved_ctx: Option<InterleavedContext>,
) -> RowClassification {
    let lane_variable = access.composed.first().and_then(Coordinate::plain_variable);
    let leading_lane_offset = if access.depth == 1 && access.composed.len() == 1 {
        physical.and_then(|coords| {
            let first = coords.first()?;
            let lane = lane_variable?;
            if lane_terms_only(loops, first) == Coordinate::variable(lane)
                && coords.iter().skip(1).all(|coord| !coord.names(lane))
            {
                Some(lane_invariant_part(loops, first))
            } else {
                None
            }
        })
    } else {
        None
    };
    let leading_lane_coordinate = leading_lane_offset
        .as_ref()
        .is_some_and(|offset| !writes_source || (offset.terms.is_empty() && offset.offset == 0));

    let prefix_match = if leading_lane_offset.is_none() && !writes_source {
        physical.and_then(|coords| match_leading_prefix(loops, access, coords))
    } else {
        None
    };
    let prefix_valid = prefix_match.is_some();
    let permuted_prefix = prefix_match.as_ref().is_some_and(|m| m.permuted);
    let has_inner_prefix = prefix_match.as_ref().is_some_and(|m| m.has_inner);

    let channel_match = if leading_lane_offset.is_some() || prefix_match.is_some() {
        None
    } else {
        physical.and_then(|coords| match_channel_axes(loops, access, coords))
    };
    // EDGE: Non-leading channel writes without a serial `for range` binder
    // are admitted only when they have no lane-local variables (handled by
    // `lane_part`); `channel_valid` authorizes serial-loop channel writes (and
    // `channel_ownership` lets a matching trailing lane-invariant write share
    // the same `ChannelAxes` certificate).
    let channel_valid = channel_match
        .as_ref()
        .is_some_and(|(_, uses_serial)| *uses_serial && !writes_source);
    let has_serial_channel = channel_valid;

    let flattened_pitch = if access.depth == 1 && access.composed.len() == 1 {
        access
            .composed
            .first()
            .zip(physical.and_then(|coords| coords.split_first()))
            .and_then(|(lane_coord, (leading, rest))| {
                flattened_row_pitch(loops, lane_coord, leading, rest, &access.ranges)
            })
    } else {
        None
    };
    let flattened_lane_row = flattened_pitch.as_ref().is_some_and(|(_, offset)| {
        !writes_source || (offset.terms.is_empty() && offset.offset == 0)
    });

    let ownership = if access.depth == 1
        && let Some(lane) = lane_variable
        && leading_lane_offset.is_some()
    {
        if leading_lane_coordinate {
            leading_lane_offset.map(|offset| RowOwnership::Leading { lane, offset })
        } else {
            flattened_pitch.map(|(pitch, offset)| RowOwnership::Flattened {
                lane,
                pitch,
                offset,
            })
        }
    } else if let Some(prefix_match) = prefix_match {
        Some(RowOwnership::LeadingPrefix {
            prefix: prefix_match.prefix,
        })
    } else if let Some((axes, _)) = channel_match
        && let Some(coords) = physical
    {
        let source_exact = coords.len() == access.composed.len()
            && axes
                .iter()
                .all(|entry| entry.offset.terms.is_empty() && entry.offset.offset == 0);
        if !writes_source || source_exact {
            Some(RowOwnership::ChannelAxes {
                rank: coords.len(),
                axes,
            })
        } else {
            None
        }
    } else if access.depth == 1 {
        lane_variable.and_then(|lane| {
            flattened_pitch.map(|(pitch, offset)| RowOwnership::Flattened {
                lane,
                pitch,
                offset,
            })
        })
    } else {
        None
    };

    let interleaved_row = !writes_source
        && interleaved_ctx
            .zip(physical)
            .is_some_and(|(ctx, coords)| match_interleaved_row(access, coords, ctx));

    RowClassification {
        axis_owned: leading_lane_coordinate || prefix_valid || channel_valid,
        flattened_lane_row,
        interleaved_row,
        ownership,
        has_serial_channel,
        permuted_prefix,
        has_inner_prefix,
    }
}

/// Certify a `Type::Field` write inside a single-level `thread lane` space loop.
///
/// Separates logical point uniqueness (key matches the loop's admitted point
/// binder and `loop_domain` is proven contained in `field_domain`) from physical
/// storage-unit independence (`packed_word_shares_cell`).
pub(super) fn classify_field_lane_write(
    loops: &[LoopCtx],
    access: &Access,
    field_info: &FieldAccessInfo,
    physical: Option<&[Coordinate]>,
    types: &TypeTable,
) -> FieldWriteVerdict {
    if access.depth != 1 {
        return FieldWriteVerdict::NotOwnCoordinate;
    }
    let Some((lane_def, loop_domain)) = loops
        .get(access.owner)
        .and_then(|ctx| ctx.space_binder.as_ref())
    else {
        return FieldWriteVerdict::NotOwnCoordinate;
    };
    let Some([coord]) = physical else {
        return FieldWriteVerdict::NotOwnCoordinate;
    };
    if coord.plain_variable() != Some(*lane_def) {
        return FieldWriteVerdict::NotOwnCoordinate;
    }
    if types
        .prove_field_key_domain(loop_domain, &field_info.field_domain)
        .is_err()
    {
        return FieldWriteVerdict::NotOwnCoordinate;
    }
    let storage_unit = field_storage_unit(types, field_info.element);
    if let FieldStorageUnit::PackedWordRmw { bits } = storage_unit
        && packed_word_shares_cell(
            bits,
            field_info.layout,
            loop_domain,
            &field_info.field_domain,
            types,
        )
    {
        return FieldWriteVerdict::PackedWordConflict;
    }
    FieldWriteVerdict::Certified(FieldLaneCertificate {
        lane: *lane_def,
        loop_domain: loop_domain.clone(),
        field_domain: field_info.field_domain.clone(),
        layout: field_info.layout,
        storage_unit,
    })
}

/// Whether a read of a root certified by [`FieldLaneCertificate`] accesses the
/// exact same field domain, backing layout, and lane point binder.
///
/// WHY: Prevents a raw backing-tensor read (`buf[p]`) or a shifted field view
/// (`other_view[p]`) from bypassing disjointness via matching local variable names.
pub(super) fn read_in_certified_field(
    certificate: &FieldLaneCertificate,
    field_info: Option<&FieldAccessInfo>,
    physical: Option<&[Coordinate]>,
    types: &TypeTable,
) -> bool {
    let Some(info) = field_info else {
        return false;
    };
    if info.layout != certificate.layout
        || !types.space_refs_equal(&info.field_domain, &certificate.field_domain)
    {
        return false;
    }
    matches!(physical, Some([coord]) if coord.plain_variable() == Some(certificate.lane))
}

/// Whether a read's physical address stays inside the lane-owned row or channel
/// axes that a write group's certificate proves. Every write to the root names
/// the certificate's lane coordinates identically, so the slice is the lane's
/// alone and a read that names it the same way depends only on the lane's own
/// serial execution. Any shifted, swapped, or missing lane axis, differing
/// offset, reused lane term, non-serial local on a channel axis, or unbounded
/// residual keeps the `E0884` decline.
pub(super) fn read_in_certified_row(
    loops: &[LoopCtx],
    certificate: &RowOwnership,
    physical: &[Coordinate],
    ranges: &[(DefId, (i128, i128))],
    serial_binders: &[DefId],
    written_has_serial_channel: bool,
) -> bool {
    match certificate {
        RowOwnership::Leading { lane, offset } => {
            let Some((leading, rest)) = physical.split_first() else {
                return false;
            };
            if rest.iter().any(|coord| coord.names(*lane)) {
                return false;
            }
            if lane_invariant_part(loops, leading) != *offset {
                return false;
            }
            lane_terms_only(loops, leading) == Coordinate::variable(*lane)
        }
        RowOwnership::LeadingPrefix { prefix } => {
            if physical.len() <= prefix.len() {
                return false;
            }
            let (leading, trailing) = physical.split_at(prefix.len());
            leading
                .iter()
                .zip(prefix.iter())
                .all(|(coord, lane)| coord.plain_variable() == Some(*lane))
                && trailing
                    .iter()
                    .all(|coord| prefix.iter().all(|lane| !coord.names(*lane)))
        }
        RowOwnership::ChannelAxes { rank, axes } => {
            if physical.len() != *rank {
                return false;
            }
            for entry in axes {
                let Some(coord) = physical.get(entry.axis) else {
                    return false;
                };
                if lane_invariant_part(loops, coord) != entry.offset {
                    return false;
                }
                if lane_terms_only(loops, coord) != Coordinate::variable(entry.lane) {
                    return false;
                }
            }
            if !physical.iter().enumerate().all(|(axis, coord)| {
                axes.iter().any(|entry| entry.axis == axis)
                    || axes.iter().all(|entry| !coord.names(entry.lane))
            }) {
                return false;
            }
            let Some(read_uses_serial) =
                non_lane_axes_serial_or_invariant(loops, physical, axes, serial_binders)
            else {
                return false;
            };
            // EDGE: Non-leading channel reads without any serial loop binder on
            // either the write group or the read (e.g. `cache[[pos, j]] ←
            // cache[[0, j]]`) keep the strict `E0884` refusal.
            written_has_serial_channel || read_uses_serial
        }
        RowOwnership::Flattened {
            lane,
            pitch,
            offset,
        } => {
            let Some((leading, rest)) = physical.split_first() else {
                return false;
            };
            if rest.iter().any(|coord| coord.names(*lane)) {
                return false;
            }
            if split_lane_parts(loops, leading).0 != *offset {
                return false;
            }
            let row_base = Coordinate::variable(*lane)
                .scaled(*pitch)
                .and_then(|scaled| offset.clone().plus(&scaled));
            row_base
                .and_then(|row_base| leading.clone().minus(&row_base))
                .and_then(|residual| residual.interval(ranges))
                .is_some_and(|(lo, hi)| lo >= 0 && hi < *pitch)
        }
        RowOwnership::FieldKey(_) => false,
    }
}
