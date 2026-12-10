//! Owned presentation-trivia indexes and boundary-newline normalization for source emission.
//!
//! `HirPresentation` supplies anchors, semantic owners, and ordered leading-trivia runs.
//! `TriviaIndex` clones comment-bearing runs and maps render slots to their anchors; it does
//! not borrow the sidecar or resolve comment symbols. HIR IDs, definition IDs, and anchors
//! must all belong to the same presentation. Rendering later needs its matching interner.
//!
//! Newline-only attachments are deliberately absent from the comment index: a successful
//! comment lookup therefore contains at least one comment. A newline-only attachment of two
//! or more newlines (one authored blank line, however many) is recorded separately as a
//! blank-line fact, read through [`TriviaIndex::has_blank_line_before`]. Duplicate
//! keys overwrite earlier entries. Missing mappings return no trivia; inconsistent ownership
//! is not diagnosed. This module is not a presentation integrity validator.
//!
//! `module`, `decl`, and `stmt` own render-slot placement and call the helpers here before
//! writing constructs or closing braces. Helpers borrow slices or append to an in-memory
//! writer; they neither mutate the HIR/sidecar nor perform filesystem or process operations.

use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirId, HirOwnerRef, HirPresentation, HirSourceAnchorId, HirTrivia,
};
use radix_lexer::Interner;

/// Owned comment-run lookups for one presentation sidecar's render slots.
///
/// Build with [`Self::from_presentation`]; all borrowed results remain valid until the index
/// is dropped. They retain source order within a run, including newlines surrounding comments.
/// `Default` is an empty index: every lookup returns `None`, including program-end lookup.
/// Its zero-valued program-end anchor is a placeholder, not an allocated source anchor.
#[derive(Debug)]
pub struct TriviaIndex {
    /// Anchor to leading trivia containing at least one comment; newline-only runs are absent.
    attachments: FxHashMap<HirSourceAnchorId, Vec<HirTrivia>>,
    /// Anchors whose newline-only leading run holds an authored blank line: the first
    /// newline ends the previous line, so two or more mean at least one empty line.
    blank_before: FxHashSet<HirSourceAnchorId>,
    /// Semantic `HirId` (including lifted expression owners) to owning anchor.
    by_hir: FxHashMap<HirId, HirSourceAnchorId>,
    /// Continuation comments keyed by the branch expression or first body node.
    continuations: FxHashMap<HirId, Vec<HirTrivia>>,
    /// Catch-link comments keyed by the catch binding definition.
    continuation_defs: FxHashMap<DefId, Vec<HirTrivia>>,
    /// Semantic `DefId` (genus/implendum member) → owning anchor.
    by_def: FxHashMap<DefId, HirSourceAnchorId>,
    /// `(union DefId, shared-field ordinal)` → owning anchor.
    by_union_shared_field: FxHashMap<(DefId, u32), HirSourceAnchorId>,
    /// Anchor for the explicit entry (`incipit`) leading trivia, when present.
    entry_start_anchor: Option<HirSourceAnchorId>,
    /// Program structural-end anchor, or zero in the empty default index.
    program_end_anchor: HirSourceAnchorId,
}

impl Default for TriviaIndex {
    /// Keep the default inert: no attachment exists even at the placeholder end anchor.
    fn default() -> Self {
        Self {
            attachments: FxHashMap::default(),
            blank_before: FxHashSet::default(),
            by_hir: FxHashMap::default(),
            continuations: FxHashMap::default(),
            continuation_defs: FxHashMap::default(),
            by_def: FxHashMap::default(),
            by_union_shared_field: FxHashMap::default(),
            entry_start_anchor: None,
            program_end_anchor: HirSourceAnchorId(0),
        }
    }
}

impl TriviaIndex {
    /// Build the flattened lookups from one presentation sidecar.
    ///
    /// Only comment-bearing attachments are indexed: a lookup returning `Some`
    /// then guarantees renderable trivia (compact-joint gates and separator
    /// suppression rely on that guarantee). A newline-only run carries no comment, so
    /// it stays out of that map; when it holds two or more newlines it is recorded in a
    /// separate set so the emitter can keep the authored blank line
    /// ([`Self::has_blank_line_before`]).
    ///
    /// Clones attachment vectors and owner/anchor identities without resolving symbols or
    /// validating ownership. Duplicate indexed attachments or owner keys keep the last entry.
    /// Owners without semantic references remain accessible only by anchor. Union shared-field
    /// owners use their dedicated `(DefId, ordinal)` map rather than the ordinary definition map.
    #[must_use]
    pub fn from_presentation(presentation: &HirPresentation) -> Self {
        let mut attachments = FxHashMap::default();
        let mut blank_before = FxHashSet::default();
        for attachment in &presentation.trivia.attachments {
            if has_comment(&attachment.leading) {
                attachments.insert(attachment.anchor.clone(), attachment.leading.clone());
            } else if attachment.leading.len() >= 2 {
                blank_before.insert(attachment.anchor.clone());
            }
        }
        let mut by_hir = FxHashMap::default();
        let mut by_def = FxHashMap::default();
        let mut by_union_shared_field = FxHashMap::default();
        let mut continuations = FxHashMap::default();
        let mut continuation_defs = FxHashMap::default();
        for owner in &presentation.trivia.owners {
            if owner.kind == radix_hir::HirTriviaOwnerKind::Continuation {
                if let Some(trivia) = attachments.get(&owner.id) {
                    match &owner.semantic {
                        Some(HirOwnerRef::Hir(id)) => {
                            continuations.insert(*id, trivia.clone());
                        }
                        Some(HirOwnerRef::Def(def_id)) => {
                            continuation_defs.insert(*def_id, trivia.clone());
                        }
                        None => {}
                    }
                }
                continue;
            }
            match &owner.kind {
                radix_hir::HirTriviaOwnerKind::UnionSharedField { ordinal } => {
                    if let Some(HirOwnerRef::Def(def_id)) = &owner.semantic {
                        by_union_shared_field.insert((*def_id, *ordinal), owner.id.clone());
                    }
                }
                _ => match &owner.semantic {
                    Some(HirOwnerRef::Hir(id)) => {
                        by_hir.insert(*id, owner.id.clone());
                    }
                    Some(HirOwnerRef::Def(def_id)) => {
                        by_def.insert(*def_id, owner.id.clone());
                    }
                    None => {}
                },
            }
        }
        Self {
            attachments,
            blank_before,
            by_hir,
            continuations,
            continuation_defs,
            by_def,
            by_union_shared_field,
            entry_start_anchor: presentation.trivia.entry.start_anchor().cloned(),
            program_end_anchor: presentation.trivia.program_end.id.clone(),
        }
    }

    /// Borrow the comment-bearing run at `anchor`, in stored source order.
    ///
    /// Returns `None` for absent anchors and newline-only/empty attachments. The anchor must
    /// come from this index's presentation; equal numeric IDs from another sidecar are unrelated.
    pub fn for_anchor(&self, anchor: &HirSourceAnchorId) -> Option<&[HirTrivia]> {
        self.attachments.get(anchor).map(Vec::as_slice)
    }

    /// Borrow leading comments for a semantic HIR owner, including item/statement/tail slots.
    ///
    /// Returns `None` if the owner is unmapped or its anchor has no comment-bearing run.
    /// `id` must belong to the same HIR as the indexed presentation.
    #[must_use]
    pub fn for_hir(&self, id: HirId) -> Option<&[HirTrivia]> {
        self.by_hir
            .get(&id)
            .and_then(|anchor| self.for_anchor(anchor))
    }

    /// Borrow comments attached to a conditional branch or do-while continuation.
    ///
    /// The HIR identity is a nested branch expression, its first rendered body node, or the
    /// post-test condition. These comments are emitted before the continuation keyword.
    #[must_use]
    pub fn for_continuation(&self, id: HirId) -> Option<&[HirTrivia]> {
        self.continuations.get(&id).map(Vec::as_slice)
    }

    /// Borrow comments attached to a catch continuation, keyed by its binding definition.
    #[must_use]
    pub fn for_continuation_def(&self, def_id: DefId) -> Option<&[HirTrivia]> {
        self.continuation_defs.get(&def_id).map(Vec::as_slice)
    }

    /// Whether the author left a blank line before this statement or item, with no comment
    /// in between.
    ///
    /// Runs that carry a comment return `false` here: [`write_leading_trivia`] already
    /// reproduces their blank lines. The caller decides where a blank line is wanted
    /// (never before the first statement of a block); this only reports the authored fact.
    #[must_use]
    pub fn has_blank_line_before(&self, id: HirId) -> bool {
        self.by_hir
            .get(&id)
            .is_some_and(|anchor| self.blank_before.contains(anchor))
    }

    /// Whether the author left a blank line before this definition member (genus field,
    /// method, or enum variant), with no comment in between.
    ///
    /// The same authored fact as [`Self::has_blank_line_before`], read through the
    /// definition-owner map instead of the statement map: comment-bearing runs report
    /// `false` because [`write_leading_trivia`] owns their blank lines, and the caller
    /// decides whether a blank line belongs at this member boundary at all.
    #[must_use]
    pub fn has_blank_line_before_def(&self, def_id: DefId) -> bool {
        self.by_def
            .get(&def_id)
            .is_some_and(|anchor| self.blank_before.contains(anchor))
    }

    /// Borrow leading comments for a semantic definition such as a genus/implendum member.
    ///
    /// Returns `None` for an unmapped definition or an anchor with no indexed comments.
    /// Union shared fields use [`Self::for_union_shared_field`] instead of this lookup.
    #[must_use]
    pub fn for_def(&self, def_id: DefId) -> Option<&[HirTrivia]> {
        self.by_def
            .get(&def_id)
            .and_then(|anchor| self.for_anchor(anchor))
    }

    /// Borrow leading comments for a union's shared field at zero-based declaration `ordinal`.
    ///
    /// `def_id` names the union, not the field. Returns `None` when that owner pair or its
    /// comment-bearing attachment is absent; this does not bounds-check the union's fields.
    #[must_use]
    pub fn for_union_shared_field(&self, def_id: DefId, ordinal: u32) -> Option<&[HirTrivia]> {
        self.by_union_shared_field
            .get(&(def_id, ordinal))
            .and_then(|anchor| self.for_anchor(anchor))
    }

    /// Borrow the explicit entry's leading comments, when both anchor and run exist.
    ///
    /// `None` can mean no explicit entry-start anchor or no comment-bearing attachment there;
    /// it does not establish that the HIR module lacks an entry block.
    #[must_use]
    pub fn entry_trivia(&self) -> Option<&[HirTrivia]> {
        self.entry_start_anchor
            .as_ref()
            .and_then(|anchor| self.for_anchor(anchor))
    }

    /// Borrow the program-end comment run, or `None` when that anchor has no indexed comments.
    /// The default empty index always returns `None`.
    #[must_use]
    pub fn program_end_trivia(&self) -> Option<&[HirTrivia]> {
        self.for_anchor(&self.program_end_anchor)
    }

    /// Whether a candidate compact block carries any attached trivia on its
    /// statements, lifted tail expression, or structural end.
    ///
    /// Compact output has no slots for these comments, so such candidate blocks stay braced.
    /// This checks only the block's immediate statements, optional tail owner, and structural
    /// end; it does not recursively search descendants or decide whether the shape is compact.
    /// Newline-only attachments never make this return `true`.
    #[must_use]
    pub fn block_has_trivia(&self, block: &HirBlock) -> bool {
        if let Some(end) = &block.end
            && self.for_anchor(&end.id).is_some()
        {
            return true;
        }
        block
            .statements
            .iter()
            .any(|stmt| self.for_hir(stmt.id).is_some())
            || block
                .expr
                .as_ref()
                .is_some_and(|expr| self.for_hir(expr.id).is_some())
    }
}

/// Whether a trivia run carries at least one comment line.
fn has_comment(trivia: &[HirTrivia]) -> bool {
    trivia
        .iter()
        .any(|item| matches!(item, HirTrivia::CommentLine { .. }))
}

/// Strip the boundary newlines that begin the file.
///
/// [`write_leading_trivia`] drops exactly one leading boundary newline because
/// every render slot is preceded by the emitter's own statement/construct
/// newline. At the very start of the file no construct newline precedes the
/// slot, so every leading newline is boundary: canonical output never begins
/// with blank lines. Without this, a source whose body starts with two or more
/// blank lines (e.g. after `+++` frontmatter) emits a leading blank on the
/// first round that the second round drops — non-idempotent.
///
/// Returns a subslice beginning at the first comment; empty and newline-only inputs return
/// an empty slice. Nothing is allocated or changed in the original trivia run.
#[must_use]
pub fn at_file_start(trivia: &[HirTrivia]) -> &[HirTrivia] {
    let mut count = 0;
    for item in trivia {
        match item {
            HirTrivia::Newline { .. } => count += 1,
            HirTrivia::CommentLine { .. } => break,
        }
    }
    &trivia[count..]
}

/// Strip one trailing boundary newline when a re-emitted annotation sequence
/// follows the trivia slot.
///
/// The parser attaches the annotation line's own terminating newline to the
/// following construct's leading trivia (annotation-path trivia combining);
/// the annotation re-emitter writes that line break itself. Stripping keeps
/// the boundary single so rendering stays idempotent.
///
/// Returns a borrowed subslice; empty input or a final comment is returned unchanged.
/// Call only when an annotation actually follows: this does not inspect annotation ownership.
#[must_use]
pub fn without_following_annotation(trivia: &[HirTrivia]) -> &[HirTrivia] {
    match trivia.last() {
        Some(HirTrivia::Newline { .. }) => &trivia[..trivia.len() - 1],
        _ => trivia,
    }
}

/// Slice a comment-bearing trivia run to drop leading and/or trailing newlines.
///
/// `trim_leading` advances to the first `CommentLine` (dropping blank lines before it when
/// the caller already owns the separator above the comment). `trim_trailing` ends right after
/// the final `CommentLine` (dropping blank lines between the comment and the construct below
/// it so the comment stays attached). Internal blank lines between comment paragraphs stay
/// intact and are collapsed to one by [`write_leading_trivia`].
#[must_use]
pub fn trim_boundary_newlines(
    trivia: &[HirTrivia],
    trim_leading: bool,
    trim_trailing: bool,
) -> &[HirTrivia] {
    let start = if trim_leading {
        trivia
            .iter()
            .position(|item| matches!(item, HirTrivia::CommentLine { .. }))
            .unwrap_or(trivia.len())
    } else {
        0
    };
    let end = if trim_trailing {
        trivia
            .iter()
            .rposition(|item| matches!(item, HirTrivia::CommentLine { .. }))
            .map_or(start, |last| last + 1)
    } else {
        trivia.len()
    };
    if start < end {
        &trivia[start..end]
    } else {
        &[]
    }
}

/// Emit one attachment's trivia in source order, with boundary-newline
/// normalization.
///
/// Every render slot is preceded by the emitter's own statement/construct
/// newline, so the first stored boundary `Newline` would double the line break
/// and is dropped. Remaining newlines are intentional blank lines. A run of
/// them before a comment collapses to one blank line, matching the statement
/// blank-line convention; blank lines after the final comment (before the
/// owning construct) also collapse to one. A comment's own terminating
/// newline is written with the comment and absorbed, so a following stored
/// `Newline` does not add a second line break.
///
/// `CommentLine` payloads exclude the `#` prefix and must use `interner` from the same source
/// analysis. The writer adds `#` and a terminating newline at its current indentation. Pending
/// blank lines are flushed before the next comment or at the end. Empty input writes nothing;
/// unlike index construction, this function also accepts and renders newline-only slices.
/// Use [`at_file_start`] before rendering the first file slot, and
/// [`without_following_annotation`] when an annotation supplies its own following line break.
///
/// # Panics
///
/// Panics if a comment symbol is out of range for `interner`; symbol coherence is the caller's
/// responsibility. In-range symbols from a different interner are not detected.
pub fn write_leading_trivia(trivia: &[HirTrivia], interner: &Interner, writer: &mut CodeWriter) {
    let trivia = match trivia.first() {
        Some(HirTrivia::Newline { .. }) => &trivia[1..],
        _ => trivia,
    };
    let mut pending_blank_lines = 0usize;
    let mut after_comment = false;
    for item in trivia {
        match item {
            HirTrivia::CommentLine { text, .. } => {
                // A run of authored blank lines before a comment normalizes to one.
                if pending_blank_lines > 0 {
                    writer.newline();
                }
                pending_blank_lines = 0;
                writer.write("#");
                writer.write(interner.resolve(*text));
                writer.newline();
                after_comment = true;
            }
            HirTrivia::Newline { .. } => {
                if after_comment {
                    // The comment's own line terminator; already written.
                    after_comment = false;
                    continue;
                }
                pending_blank_lines += 1;
            }
        }
    }
    if pending_blank_lines > 0 {
        writer.newline();
    }
}
