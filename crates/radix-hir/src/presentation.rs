//! Serializable presentation sidecar and structural end anchors for analyzed HIR.
//!
//! A separate anchor namespace (`HirSourceAnchorId`) plus [`HirPresentation`] carry
//! comments, blank-line boundaries, structural ends, authored type forms, and
//! surface-syntax witnesses beside a [`crate::HirModule`] without making semantic
//! passes presentation-aware. The single structural carrier on the semantic tree is
//! `HirBlock::end`, which visitors skip.
//!
//! Layout and wire note: `HirPresentation` is serialized positionally in `radix-hir-fhir`
//! (`postcard` and `MessagePack`) and traced by `serde-reflection`. Any structural
//! layout change alters the derived wire-shape hash and must ship with a
//! `SCHEMA_VERSION` bump in `radix-hir-fhir`.
//!
//! Ownership and coherence invariants:
//! - [`HirEntryPresentation`] couples an `incipit` leading-trivia anchor to the
//!   explicit entry variant so an implicit entry cannot carry an entry anchor.
//! - [`HirDiscardAwait`] couples `↢` await-assignment syntax to an awaited discard
//!   binding so a synchronous discard cannot claim await-assignment form.
//! - [`HirPresentation::prune_removed_nodes`] drops owners before attachments and
//!   prunes every `HirId`- and `DefId`-keyed witness sub-table in one transition.

use crate::nodes::{HirExpression, HirExpressionKind, HirId, HirModule, HirSpaceExpr, HirTestHook};
use crate::visit::{HirVisitor, walk_expr};
use handroll::FxHashSet;
use radix_lexer::{Span, Symbol};
use radix_syntax::TypeFormLevel;
use radix_types::{DefId, IndexId, TypeId};
use serde::{Deserialize, Serialize};

/// Stable identity for one legal source-anchor boundary in one analyzed unit.
///
/// A dedicated namespace, never overloaded with [`HirId`]. Spans remain
/// diagnostic/source-map aids; the anchor is the attachment identity.
///
/// `Hash` mirrors [`HirId`]: presentation consumers key deterministic maps by
/// anchor identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirSourceAnchorId(pub u32);

/// One piece of ordered trivia attached to a source anchor.
///
/// Raw comment prose is preserved verbatim; the anchor is the identity, spans
/// are diagnostic aids only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirTrivia {
    /// One line-start comment (`# ...`) with its stored text.
    CommentLine {
        /// Interned comment payload, preserved verbatim.
        text: Symbol,
        span: Span,
    },

    /// One boundary newline captured in lexer/parser order.
    Newline { span: Span },
}

/// Closed taxonomy of presentation owner kinds for one schema version.
///
/// Adding a future legal comment position means extending this taxonomy along
/// with the syntax boundary, lowering rule, render slot, and tests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirTriviaOwnerKind {
    /// A top-level item (`HirItem`).
    Item,

    /// An executable statement (`HirStatement`).
    Statement,

    /// A named declaration member with its own `DefId`: genus fields/methods,
    /// enum members/union variants, or interface methods.
    Member,

    /// A union `@ commune` field. The owning enum definition and source-order
    /// field ordinal identify a field that has no standalone HIR definition.
    UnionSharedField { ordinal: u32 },

    /// An explicit program entry (`incipit`).
    Entry,

    /// An executable block's structural end.
    BlockEnd,

    /// The program's structural end.
    ProgramEnd,

    /// The file's `regio` declaration (module doc owner).
    Region,

    /// Trivia attached to a continuation keyword (`elif` / `else`, `catch`, or do-while `while`)
    /// rather than to its preceding body or following branch.
    Continuation,
}

/// Back-reference from a presentation owner to the semantic node it annotates.
///
/// Items and statements use [`HirOwnerRef::Hir`]; named members use
/// [`HirOwnerRef::Def`]. This keeps the semantic tree trivia-blind — no new
/// fields on `HirItem`, `HirStatement`, `HirMethod`, or `HirField`. Named
/// declaration members use their existing definition id; union shared fields
/// use the owning enum `DefId` with their ordinal in
/// [`HirTriviaOwnerKind::UnionSharedField`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirOwnerRef {
    /// An annotatable HIR node: `HirItem.id` or `HirStatement.id`.
    Hir(HirId),

    /// A named semantic definition (genus field/method, enum member/variant,
    /// or interface method).
    Def(DefId),
}

/// One typed presentation owner keyed by its source anchor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirTriviaOwner {
    /// Anchor identity for this owner (the attachment key).
    pub id: HirSourceAnchorId,

    /// What kind of source boundary this owner is.
    pub kind: HirTriviaOwnerKind,

    /// Semantic node back-reference, when the owner annotates one.
    pub semantic: Option<HirOwnerRef>,
}

/// Ordered trivia attached to one source anchor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirTriviaAttachment {
    /// The anchor this trivia attaches to.
    pub anchor: HirSourceAnchorId,

    /// Trivia in lexer/parser order (comments and newlines interleaved).
    pub leading: Vec<HirTrivia>,
}

/// How a module's entry block was authored.
///
/// Coupling `start_anchor` to [`Self::Explicit`] makes an implicit entry with
/// an `incipit` leading-trivia anchor unrepresentable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirEntryPresentation {
    /// Implicit top-level statements (no `incipit` keyword, no entry anchor).
    Implicit,
    /// Explicit `incipit` entry, optionally carrying its leading-trivia anchor.
    Explicit {
        /// Anchor for the explicit entry's leading trivia, when present.
        start_anchor: Option<HirSourceAnchorId>,
    },
}

impl HirEntryPresentation {
    /// Whether the entry block came from an explicit `incipit` statement.
    #[must_use]
    pub const fn is_explicit(&self) -> bool {
        match self {
            Self::Implicit => false,
            Self::Explicit { .. } => true,
        }
    }

    /// Leading-trivia anchor for an explicit entry, when present.
    #[must_use]
    pub const fn start_anchor(&self) -> Option<&HirSourceAnchorId> {
        match self {
            Self::Implicit => None,
            Self::Explicit { start_anchor } => start_anchor.as_ref(),
        }
    }
}

/// Validation failure returned by checked [`HirTriviaSidecar`] transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HirTriviaError {
    /// An owner was registered with an anchor already present in `owners`.
    DuplicateOwnerAnchor(HirSourceAnchorId),
    /// A `BlockEnd` owner named no registered block end or program end.
    BlockEndOwnerWithoutEnd(HirSourceAnchorId),
    /// A `ProgramEnd` owner did not match `program_end.id`.
    ProgramEndOwnerMismatch(HirSourceAnchorId),
    /// A non-end owner collided with a structural end anchor.
    EndAnchorReusedAsOwner(HirSourceAnchorId),
    /// A trivia attachment named no registered owner anchor.
    UnknownAttachmentAnchor(HirSourceAnchorId),
    /// A second trivia attachment targeted an already-attached owner anchor.
    DuplicateAttachmentAnchor(HirSourceAnchorId),
    /// A block end reused an anchor already registered as a block end.
    DuplicateBlockEndAnchor(HirSourceAnchorId),
    /// A block end collided with `program_end.id`.
    ProgramEndCollidesWithBlockEnd(HirSourceAnchorId),
    /// An explicit entry named an anchor without a registered `Entry` owner.
    UnknownEntryAnchor(HirSourceAnchorId),
    /// A region declaration named an anchor without a registered `Region` owner.
    UnknownRegionAnchor(HirSourceAnchorId),
}

/// Trivia owners, attachments, structural block/program ends, entry form, and `regio`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirTriviaSidecar {
    /// Every presentation owner of the unit, each keyed by its own anchor.
    pub owners: Vec<HirTriviaOwner>,

    /// Trivia attachments, one per anchor that owns trivia.
    pub attachments: Vec<HirTriviaAttachment>,

    /// Structural ends of authored executable blocks.
    pub block_ends: Vec<HirBlockEnd>,

    /// The program's single structural end.
    pub program_end: HirModuleEnd,

    /// Whether the entry was authored explicitly (`incipit`) and its optional anchor.
    pub entry: HirEntryPresentation,

    /// The file's `regio` (en `module`) declaration, when authored.
    /// Emission re-renders it first; its doc block is the module doc.
    pub region: Option<HirRegion>,
}

impl HirTriviaSidecar {
    /// Empty trivia sidecar with an implicit entry and placeholder zero program-end anchor.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            owners: Vec::new(),
            attachments: Vec::new(),
            block_ends: Vec::new(),
            program_end: HirModuleEnd {
                id: HirSourceAnchorId(0),
                span: Span::default(),
            },
            entry: HirEntryPresentation::Implicit,
            region: None,
        }
    }

    /// Empty trivia sidecar treating any entry block as explicit `incipit` without leading trivia.
    #[must_use]
    pub fn empty_explicit_entry() -> Self {
        Self {
            entry: HirEntryPresentation::Explicit { start_anchor: None },
            ..Self::empty()
        }
    }

    /// Register an owner after validating anchor uniqueness and structural-end coherence.
    ///
    /// On error, `self` is untouched.
    ///
    /// # Errors
    ///
    /// Returns [`HirTriviaError::DuplicateOwnerAnchor`],
    /// [`HirTriviaError::BlockEndOwnerWithoutEnd`],
    /// [`HirTriviaError::ProgramEndOwnerMismatch`], or
    /// [`HirTriviaError::EndAnchorReusedAsOwner`] when anchor coherence would be violated.
    pub fn try_register_owner(&mut self, owner: HirTriviaOwner) -> Result<(), HirTriviaError> {
        if self.owners.iter().any(|existing| existing.id == owner.id) {
            return Err(HirTriviaError::DuplicateOwnerAnchor(owner.id));
        }
        let is_block_end = self.block_ends.iter().any(|end| end.id == owner.id);
        let is_program_end = self.program_end.id == owner.id;
        match owner.kind {
            HirTriviaOwnerKind::BlockEnd => {
                if !is_block_end && !is_program_end {
                    return Err(HirTriviaError::BlockEndOwnerWithoutEnd(owner.id));
                }
            }
            HirTriviaOwnerKind::ProgramEnd => {
                if !is_program_end {
                    return Err(HirTriviaError::ProgramEndOwnerMismatch(owner.id));
                }
            }
            HirTriviaOwnerKind::Item
            | HirTriviaOwnerKind::Statement
            | HirTriviaOwnerKind::Member
            | HirTriviaOwnerKind::UnionSharedField { .. }
            | HirTriviaOwnerKind::Entry
            | HirTriviaOwnerKind::Region
            | HirTriviaOwnerKind::Continuation => {
                if is_block_end || is_program_end {
                    return Err(HirTriviaError::EndAnchorReusedAsOwner(owner.id));
                }
            }
        }
        self.owners.push(owner);
        Ok(())
    }

    /// Attach trivia to a registered owner without duplicating an existing attachment.
    ///
    /// On error, `self` is untouched.
    ///
    /// # Errors
    ///
    /// Returns [`HirTriviaError::UnknownAttachmentAnchor`] if the anchor is not registered
    /// or [`HirTriviaError::DuplicateAttachmentAnchor`] if the anchor already carries trivia.
    pub fn try_attach_trivia(
        &mut self,
        attachment: HirTriviaAttachment,
    ) -> Result<(), HirTriviaError> {
        if !self
            .owners
            .iter()
            .any(|owner| owner.id == attachment.anchor)
        {
            return Err(HirTriviaError::UnknownAttachmentAnchor(attachment.anchor));
        }
        if self
            .attachments
            .iter()
            .any(|existing| existing.anchor == attachment.anchor)
        {
            return Err(HirTriviaError::DuplicateAttachmentAnchor(attachment.anchor));
        }
        self.attachments.push(attachment);
        Ok(())
    }

    /// Register a block's structural end after verifying no anchor collision.
    ///
    /// On error, `self` is untouched.
    ///
    /// # Errors
    ///
    /// Returns [`HirTriviaError::DuplicateBlockEndAnchor`],
    /// [`HirTriviaError::ProgramEndCollidesWithBlockEnd`], or
    /// [`HirTriviaError::EndAnchorReusedAsOwner`] on anchor collision.
    pub fn try_register_block_end(&mut self, end: HirBlockEnd) -> Result<(), HirTriviaError> {
        if self.block_ends.iter().any(|existing| existing.id == end.id) {
            return Err(HirTriviaError::DuplicateBlockEndAnchor(end.id));
        }
        if self.program_end.id == end.id {
            return Err(HirTriviaError::ProgramEndCollidesWithBlockEnd(end.id));
        }
        if self
            .owners
            .iter()
            .any(|owner| owner.id == end.id && owner.kind != HirTriviaOwnerKind::BlockEnd)
        {
            return Err(HirTriviaError::EndAnchorReusedAsOwner(end.id));
        }
        self.block_ends.push(end);
        Ok(())
    }

    /// Set the explicit `incipit` entry after verifying any start anchor names an `Entry` owner.
    ///
    /// On error, `self` is untouched.
    ///
    /// # Errors
    ///
    /// Returns [`HirTriviaError::UnknownEntryAnchor`] if `start_anchor` does not name a
    /// registered [`HirTriviaOwnerKind::Entry`] owner.
    pub fn try_set_explicit_entry(
        &mut self,
        start_anchor: Option<HirSourceAnchorId>,
    ) -> Result<(), HirTriviaError> {
        if let Some(anchor) = &start_anchor {
            let valid = self
                .owners
                .iter()
                .any(|owner| owner.id == *anchor && owner.kind == HirTriviaOwnerKind::Entry);
            if !valid {
                return Err(HirTriviaError::UnknownEntryAnchor(anchor.clone()));
            }
        }
        self.entry = HirEntryPresentation::Explicit { start_anchor };
        Ok(())
    }

    /// Set the `regio` declaration after verifying any anchor names a `Region` owner.
    ///
    /// On error, `self` is untouched.
    ///
    /// # Errors
    ///
    /// Returns [`HirTriviaError::UnknownRegionAnchor`] if `region.anchor` does not name a
    /// registered [`HirTriviaOwnerKind::Region`] owner.
    pub fn try_set_region(&mut self, region: HirRegion) -> Result<(), HirTriviaError> {
        if let Some(anchor) = &region.anchor {
            let valid = self
                .owners
                .iter()
                .any(|owner| owner.id == *anchor && owner.kind == HirTriviaOwnerKind::Region);
            if !valid {
                return Err(HirTriviaError::UnknownRegionAnchor(anchor.clone()));
            }
        }
        self.region = Some(region);
        Ok(())
    }

    /// Drop owners, attachments, and block ends whose semantic node or block end was removed.
    ///
    /// Owners are filtered before attachments so no attachment can outlive its owner.
    pub fn prune_removed_nodes(
        &mut self,
        removed_hirs: &FxHashSet<HirId>,
        removed_defs: &FxHashSet<DefId>,
        removed_block_ends: &FxHashSet<HirSourceAnchorId>,
    ) {
        self.owners.retain(|owner| match &owner.semantic {
            Some(HirOwnerRef::Hir(id)) => !removed_hirs.contains(id),
            Some(HirOwnerRef::Def(id)) => !removed_defs.contains(id),
            None => {
                owner.kind != HirTriviaOwnerKind::BlockEnd
                    || !removed_block_ends.contains(&owner.id)
            }
        });
        let live_anchors: FxHashSet<&HirSourceAnchorId> =
            self.owners.iter().map(|owner| &owner.id).collect();
        self.attachments
            .retain(|attachment| live_anchors.contains(&attachment.anchor));
        self.block_ends
            .retain(|end| !removed_block_ends.contains(&end.id));
    }
}

/// Closed set of boolean authored-surface marks keyed by an expression [`HirId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirExprMarkKind {
    /// `Si` expression lowered from `requirit`/`reice` guard statements.
    GuardIf,
    /// `Discerne` expression lowered from `elige` (`switch`) statements.
    SwitchExpression,
    /// `MethodCall` lowered from a source-only glyph (`⊺`, `⌊x⌋`, `⌈x⌉`, `⌊x⌉`).
    Glyph,
    /// `Binary(Coalesce)` authored as `vel singula` (`coalesce each`).
    CoalesceEach,
    /// Outer `MethodCall` lowered from an authored `∜` fourth root.
    FourthRoot,
    /// Expression desugared from a numeric twin method (`a.add(2)`, `x.added(y)`).
    NumericTwin,
    /// Authored `empty` (`vacua`) rewritten to typed zero (`Type {}`) at a dense slot.
    EmptyDense,
    /// Authored inferred constructor `_ { … }` desugared to a typed constructor or literal.
    InferredConstructor,
    /// Authored conversion-directed field initializer (`field ↤ expr [via ...] [⊥ ...]`).
    FieldConversionAssign,
    /// Authored construction fact (`field = expr`).
    FieldEquals,
    /// Closure authored with a single `then` statement.
    ClosureThen,
    /// Authored parenthesized call.
    ParenthesizedCall,
    /// `Discerne` (`match`) expression carrying an authored `ceterum` (`default`) fallback arm.
    MatchDefault,
    /// Statement expression lowered from the deprecated `vide`/`debug` output
    /// form. Both stderr forms (`mone`/`warn` and `vide`/`debug`) lower to the
    /// same console sink, so this mark is the only record of which keyword was
    /// authored; unmarked deprecated stderr output is `warn`.
    DeprecatedDebugOutput,
}

/// One boolean authored-surface mark attached to an expression [`HirId`].
///
/// Storing the [`HirId`] directly in each variant lets `serde-reflection` trace
/// every variant directly through `Vec<HirExprMark>` for FHIR wire-shape hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirExprMark {
    /// `Si` expression lowered from `requirit`/`reice` guard statements.
    GuardIf(HirId),
    /// `Discerne` expression lowered from `elige` (`switch`) statements.
    SwitchExpression(HirId),
    /// `MethodCall` lowered from a source-only glyph (`⊺`, `⌊x⌋`, `⌈x⌉`, `⌊x⌉`).
    Glyph(HirId),
    /// `Binary(Coalesce)` authored as `vel singula` (`coalesce each`).
    CoalesceEach(HirId),
    /// Outer `MethodCall` lowered from an authored `∜` fourth root.
    FourthRoot(HirId),
    /// Expression desugared from a numeric twin method (`a.add(2)`, `x.added(y)`).
    NumericTwin(HirId),
    /// Authored `empty` (`vacua`) rewritten to typed zero (`Type {}`) at a dense slot.
    EmptyDense(HirId),
    /// Authored inferred constructor `_ { … }` desugared to a typed constructor or literal.
    InferredConstructor(HirId),
    /// Authored conversion-directed field initializer (`field ↤ expr [via ...] [⊥ ...]`).
    FieldConversionAssign(HirId),
    /// Authored construction fact (`field = expr`).
    FieldEquals(HirId),
    /// Closure authored with a single `then` statement.
    ClosureThen(HirId),
    /// Authored parenthesized call.
    ParenthesizedCall(HirId),
    /// `Discerne` (`match`) expression carrying an authored `ceterum` (`default`) fallback arm.
    MatchDefault(HirId),
    /// Statement expression lowered from the deprecated `vide`/`debug` output form.
    DeprecatedDebugOutput(HirId),
}

impl HirExprMark {
    /// Construct a mark from an expression id and its [`HirExprMarkKind`].
    #[must_use]
    pub const fn new(id: HirId, kind: HirExprMarkKind) -> Self {
        match kind {
            HirExprMarkKind::GuardIf => Self::GuardIf(id),
            HirExprMarkKind::SwitchExpression => Self::SwitchExpression(id),
            HirExprMarkKind::Glyph => Self::Glyph(id),
            HirExprMarkKind::CoalesceEach => Self::CoalesceEach(id),
            HirExprMarkKind::FourthRoot => Self::FourthRoot(id),
            HirExprMarkKind::NumericTwin => Self::NumericTwin(id),
            HirExprMarkKind::EmptyDense => Self::EmptyDense(id),
            HirExprMarkKind::InferredConstructor => Self::InferredConstructor(id),
            HirExprMarkKind::FieldConversionAssign => Self::FieldConversionAssign(id),
            HirExprMarkKind::FieldEquals => Self::FieldEquals(id),
            HirExprMarkKind::ClosureThen => Self::ClosureThen(id),
            HirExprMarkKind::ParenthesizedCall => Self::ParenthesizedCall(id),
            HirExprMarkKind::MatchDefault => Self::MatchDefault(id),
            HirExprMarkKind::DeprecatedDebugOutput => Self::DeprecatedDebugOutput(id),
        }
    }

    /// Marked expression node id.
    #[must_use]
    pub const fn id(self) -> HirId {
        match self {
            Self::GuardIf(id)
            | Self::SwitchExpression(id)
            | Self::Glyph(id)
            | Self::CoalesceEach(id)
            | Self::FourthRoot(id)
            | Self::NumericTwin(id)
            | Self::EmptyDense(id)
            | Self::InferredConstructor(id)
            | Self::FieldConversionAssign(id)
            | Self::FieldEquals(id)
            | Self::ClosureThen(id)
            | Self::ParenthesizedCall(id)
            | Self::MatchDefault(id)
            | Self::DeprecatedDebugOutput(id) => id,
        }
    }

    /// Which authored surface form produced this mark.
    #[must_use]
    pub const fn kind(self) -> HirExprMarkKind {
        match self {
            Self::GuardIf(_) => HirExprMarkKind::GuardIf,
            Self::SwitchExpression(_) => HirExprMarkKind::SwitchExpression,
            Self::Glyph(_) => HirExprMarkKind::Glyph,
            Self::CoalesceEach(_) => HirExprMarkKind::CoalesceEach,
            Self::FourthRoot(_) => HirExprMarkKind::FourthRoot,
            Self::NumericTwin(_) => HirExprMarkKind::NumericTwin,
            Self::EmptyDense(_) => HirExprMarkKind::EmptyDense,
            Self::InferredConstructor(_) => HirExprMarkKind::InferredConstructor,
            Self::FieldConversionAssign(_) => HirExprMarkKind::FieldConversionAssign,
            Self::FieldEquals(_) => HirExprMarkKind::FieldEquals,
            Self::ClosureThen(_) => HirExprMarkKind::ClosureThen,
            Self::ParenthesizedCall(_) => HirExprMarkKind::ParenthesizedCall,
            Self::MatchDefault(_) => HirExprMarkKind::MatchDefault,
            Self::DeprecatedDebugOutput(_) => HirExprMarkKind::DeprecatedDebugOutput,
        }
    }
}

/// Expression-kind-exclusive presentation payload attached to one expression [`HirId`].
///
/// Each variant belongs to a disjoint expression kind (`Index`, `Literal`, or
/// `Scriptum`/`Verte`), so one expression carries at most one payload variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirExprPayload {
    /// Authored by-label member read (`p.gw`) rewritten to a constant index.
    TupleLabel(HirTupleLabelAccess),
    /// Authored build-time embed (`insere "path"`) folded to a literal.
    Embed(HirEmbed),
    /// Template application (`"…"(…)` / `` `…`(…) ``) with named `§{label}` holes.
    TemplateHoles(HirTemplateHoles),
    /// Authored non-plain integer literal spelling (`0x…`, `0b…`, `0o…`, or `_`-separated).
    IntLiteralText(HirIntLiteralText),
    /// Authored pre-alias route literal spelling on a `Route` expression (`call 'ui:op'`).
    RouteText(HirRouteText),
}

impl HirExprPayload {
    /// The expression node id that owns this payload.
    #[must_use]
    pub const fn expr_id(&self) -> HirId {
        match self {
            Self::TupleLabel(access) => access.expr_id,
            Self::Embed(insere) => insere.expr,
            Self::TemplateHoles(holes) => holes.expr,
            Self::IntLiteralText(lit) => lit.expr,
            Self::RouteText(route) => route.expr,
        }
    }

    /// Borrow the tuple-label payload when this record is [`Self::TupleLabel`].
    #[must_use]
    pub const fn as_tuple_label(&self) -> Option<&HirTupleLabelAccess> {
        match self {
            Self::TupleLabel(access) => Some(access),
            Self::Embed(_)
            | Self::TemplateHoles(_)
            | Self::IntLiteralText(_)
            | Self::RouteText(_) => None,
        }
    }

    /// Borrow the embed payload when this record is [`Self::Embed`].
    #[must_use]
    pub const fn as_insere(&self) -> Option<&HirEmbed> {
        match self {
            Self::Embed(insere) => Some(insere),
            Self::TupleLabel(_)
            | Self::TemplateHoles(_)
            | Self::IntLiteralText(_)
            | Self::RouteText(_) => None,
        }
    }

    /// Borrow the template-holes payload when this record is [`Self::TemplateHoles`].
    #[must_use]
    pub const fn as_template_holes(&self) -> Option<&HirTemplateHoles> {
        match self {
            Self::TemplateHoles(holes) => Some(holes),
            Self::TupleLabel(_) | Self::Embed(_) | Self::IntLiteralText(_) | Self::RouteText(_) => {
                None
            }
        }
    }

    /// Borrow the integer-literal spelling payload when this record is [`Self::IntLiteralText`].
    #[must_use]
    pub const fn as_int_literal_text(&self) -> Option<&HirIntLiteralText> {
        match self {
            Self::IntLiteralText(lit) => Some(lit),
            Self::TupleLabel(_) | Self::Embed(_) | Self::TemplateHoles(_) | Self::RouteText(_) => {
                None
            }
        }
    }

    /// Borrow the authored route spelling payload when this record is [`Self::RouteText`].
    #[must_use]
    pub const fn as_route_text(&self) -> Option<&HirRouteText> {
        match self {
            Self::RouteText(route) => Some(route),
            Self::TupleLabel(_)
            | Self::Embed(_)
            | Self::TemplateHoles(_)
            | Self::IntLiteralText(_) => None,
        }
    }
}

/// Expression-level surface marks and kind-exclusive payload witnesses keyed by [`HirId`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirExprPresentation {
    /// Boolean expression marks across all [`HirExprMarkKind`] forms.
    pub marks: Vec<HirExprMark>,
    /// Expression-kind-exclusive payload witnesses (tuple labels, `insere` paths, template holes).
    pub payloads: Vec<HirExprPayload>,
}

impl HirExprPresentation {
    /// Record one boolean expression surface mark.
    pub fn mark(&mut self, id: HirId, kind: HirExprMarkKind) {
        self.marks.push(HirExprMark::new(id, kind));
    }

    /// Record the same boolean expression surface mark for every id in `ids`.
    pub fn mark_many(&mut self, ids: impl IntoIterator<Item = HirId>, kind: HirExprMarkKind) {
        self.marks
            .extend(ids.into_iter().map(|id| HirExprMark::new(id, kind)));
    }

    /// Whether `id` carries `kind`.
    #[must_use]
    pub fn has_mark(&self, id: HirId, kind: HirExprMarkKind) -> bool {
        let target = HirExprMark::new(id, kind);
        self.marks.contains(&target)
    }

    /// Iterate over every expression id recorded with `kind`, in stored order.
    pub fn ids_with_mark(&self, kind: HirExprMarkKind) -> impl Iterator<Item = HirId> + '_ {
        self.marks
            .iter()
            .filter(move |mark| mark.kind() == kind)
            .map(|mark| mark.id())
    }

    /// Record an authored by-label `iuncta` member access.
    pub fn push_tuple_label(&mut self, access: HirTupleLabelAccess) {
        self.payloads.push(HirExprPayload::TupleLabel(access));
    }

    /// Record an authored build-time `insere` embed path.
    pub fn push_insere(&mut self, insere: HirEmbed) {
        self.payloads.push(HirExprPayload::Embed(insere));
    }

    /// Record authored named template holes for a `Scriptum` or `forma` capture.
    pub fn push_template_holes(&mut self, holes: HirTemplateHoles) {
        self.payloads.push(HirExprPayload::TemplateHoles(holes));
    }

    /// Record authored non-plain integer literal spelling (`0x…`, `0b…`, `0o…`, `_`).
    pub fn push_int_literal_text(&mut self, lit: HirIntLiteralText) {
        self.payloads.push(HirExprPayload::IntLiteralText(lit));
    }

    /// Record authored pre-alias route spelling on a `Route` expression.
    pub fn push_route_text(&mut self, route: HirRouteText) {
        self.payloads.push(HirExprPayload::RouteText(route));
    }

    /// Iterate over recorded tuple-label accesses in stored order.
    pub fn tuple_label_accesses(&self) -> impl Iterator<Item = &HirTupleLabelAccess> + '_ {
        self.payloads
            .iter()
            .filter_map(HirExprPayload::as_tuple_label)
    }

    /// Iterate over recorded `insere` embeds in stored order.
    pub fn insere_exprs(&self) -> impl Iterator<Item = &HirEmbed> + '_ {
        self.payloads.iter().filter_map(HirExprPayload::as_insere)
    }

    /// Iterate over recorded named-hole template applications in stored order.
    pub fn template_holes(&self) -> impl Iterator<Item = &HirTemplateHoles> + '_ {
        self.payloads
            .iter()
            .filter_map(HirExprPayload::as_template_holes)
    }

    /// Iterate over recorded non-plain integer literal spellings in stored order.
    pub fn int_literal_texts(&self) -> impl Iterator<Item = &HirIntLiteralText> + '_ {
        self.payloads
            .iter()
            .filter_map(HirExprPayload::as_int_literal_text)
    }

    /// Iterate over recorded authored route spellings in stored order.
    pub fn route_texts(&self) -> impl Iterator<Item = &HirRouteText> + '_ {
        self.payloads
            .iter()
            .filter_map(HirExprPayload::as_route_text)
    }

    /// Drop every expression mark and payload keyed by a removed [`HirId`].
    pub fn prune_removed_hirs(&mut self, removed_hirs: &FxHashSet<HirId>) {
        self.marks.retain(|mark| !removed_hirs.contains(&mark.id()));
        self.payloads
            .retain(|payload| !removed_hirs.contains(&payload.expr_id()));
    }
}

/// Logical control-flow destination, independent of source labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlTargetId {
    /// One axis of a sequential loop.
    Sequential(HirId, usize),
    /// All axes in a shared thread-lane domain, identified by its owning head.
    Lane(HirId),
    /// A breakable block.
    Breakable(HirId),
}

/// Operations allowed at a logical destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlOperations {
    /// Both break and continue are permitted.
    BreakAndContinue,
    /// Only continue is permitted.
    ContinueOnly,
    /// Only break is permitted.
    BreakOnly,
}

/// Execution boundary of a destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlBoundary {
    /// Sequential execution.
    Sequential,
    /// A shared lane domain, identified by its owning head.
    Lane(HirId),
}

/// Typed coordinate group for one logical destination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetDescriptor {
    /// Stable destination identity.
    pub target_id: ControlTargetId,
    /// Ordered coordinate binders, if named.
    pub coordinates: Vec<DefId>,
    /// Permitted control operations.
    pub operations: ControlOperations,
    /// Execution boundary containing the destination.
    pub boundary: ControlBoundary,
}

/// Computed destinations for an expression, including deliberately refused heads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlDestinations {
    /// One or more destinations owned by this head.
    Targetable(Vec<TargetDescriptor>),
    /// A checked head that cannot be targeted.
    NonTargetable,
}

/// Loop, scan, and axis-reduction surface witnesses keyed by [`HirId`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirLoopPresentation {
    /// Typed control destinations produced by semantic analysis, keyed by owner.
    /// Not serialized; artifact consumers must recompute semantic facts.
    #[serde(skip)]
    pub control_destinations: Vec<(HirId, ControlDestinations)>,
    /// Loop-head binders materialized as converted locals in the loop body.
    pub converted_binders: Vec<HirConvertedBinder>,
    /// Authored `t.sum(axis n)` / `t.mean(axis n)` (and max/min twins) expanded by typecheck.
    pub axis_sugar: Vec<HirAxisSugar>,
    /// Scan expressions whose first body local materializes a head conversion.
    pub scan_binder_conversions: Vec<HirScanBinderConversion>,
    /// Range-clause `apud` coordinates materialized as a leading immutable local.
    pub range_coordinates: Vec<HirRangeCoordinate>,
    /// Labeled `apud` coordinates (`at [axis: pos]`) whose semantic value local
    /// is recorded for data traversal heads (`itera`, `mapa`, and `reducta`).
    pub labeled_coordinates: Vec<HirLabeledCoordinate>,
    /// Fresh bare-identifier grouping key candidates in reduction `per [name]` clauses (#4946).
    pub group_key_candidates: Vec<HirGroupKeyCandidate>,
}

impl HirLoopPresentation {
    /// Drop every loop/scan/axis witness whose owning expression or synthesized local was removed.
    pub fn prune_removed_nodes(
        &mut self,
        removed_hirs: &FxHashSet<HirId>,
        removed_defs: &FxHashSet<DefId>,
    ) {
        self.control_destinations
            .retain(|(id, _)| !removed_hirs.contains(id));
        self.converted_binders.retain(|record| {
            !removed_hirs.contains(&record.expr)
                && !removed_hirs.contains(&record.local_stmt)
                && !removed_defs.contains(&record.binder)
        });
        self.axis_sugar
            .retain(|record| !removed_hirs.contains(&record.id));
        self.scan_binder_conversions.retain(|record| {
            !removed_hirs.contains(&record.expr) && !removed_defs.contains(&record.local)
        });
        self.range_coordinates.retain(|record| {
            !removed_hirs.contains(&record.expr)
                && !removed_hirs.contains(&record.stmt_id)
                && !removed_defs.contains(&record.local)
        });
        self.labeled_coordinates.retain(|record| {
            !removed_hirs.contains(&record.expr)
                && record.stmt_id.is_none_or(|id| !removed_hirs.contains(&id))
                && !removed_defs.contains(&record.label_local)
                && !removed_defs.contains(&record.position_local)
        });
        self.group_key_candidates.retain(|record| {
            !removed_hirs.contains(&record.expr) && !removed_defs.contains(&record.def_id)
        });
    }
}

/// Statement and function-modifier binding witnesses.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirBindingPresentation {
    /// Initializer-expression ids of name-hole-bound declarations (`sit T ? ← expr` / `↢ future`).
    pub discards: Vec<HirDiscardBinding>,
    /// Authored destructuring declarations lowered into runs of ordinary locals.
    pub destructures: Vec<HirDestructureBinding>,
    /// Function modifier bindings (`errors e`, `options o`, `exit code`) in authored order.
    pub function_modifiers: Vec<HirFunctionModifierBinding>,
}

impl HirBindingPresentation {
    /// Drop binding witnesses referencing any removed statement, expression, or local definition.
    pub fn prune_removed_nodes(
        &mut self,
        removed_hirs: &FxHashSet<HirId>,
        removed_defs: &FxHashSet<DefId>,
    ) {
        self.discards
            .retain(|record| !removed_hirs.contains(&record.expr_id));
        self.destructures
            .retain(|record| !record.stmt_ids.iter().any(|id| removed_hirs.contains(id)));
        self.function_modifiers
            .retain(|record| !removed_defs.contains(&record.local));
    }
}

/// Closed set of boolean authored-surface marks keyed by a semantic [`DefId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirDefMarkKind {
    /// Definition whose awaited initializer was authored with `↢`.
    AwaitAssignment,
    /// Synthetic await local for an authored yield-await statement.
    YieldAwait,
    /// Local declared as a compile-time constant (`fixum T x = e`).
    CompileTimeLocal,
    /// Function or method authored with the keyword `kernel` / `nucleum` head.
    KernelHead,
    /// Associated-size supply written as `fixum magnitudo`.
    AssociatedSize,
}

/// One boolean authored-surface mark attached to a semantic [`DefId`].
///
/// Storing the [`DefId`] directly in each variant lets `serde-reflection` trace
/// every variant directly through `Vec<HirDefMark>` for FHIR wire-shape hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirDefMark {
    /// Definition whose awaited initializer was authored with `↢`.
    AwaitAssignment(DefId),
    /// Synthetic await local for an authored yield-await statement.
    YieldAwait(DefId),
    /// Local declared as a compile-time constant (`fixum T x = e`).
    CompileTimeLocal(DefId),
    /// Function or method authored with the keyword `kernel` / `nucleum` head.
    KernelHead(DefId),
    /// Associated-size supply written as `fixum magnitudo`.
    AssociatedSize(DefId),
}

impl HirDefMark {
    /// Construct a mark from a definition id and its [`HirDefMarkKind`].
    #[must_use]
    pub const fn new(def_id: DefId, kind: HirDefMarkKind) -> Self {
        match kind {
            HirDefMarkKind::AwaitAssignment => Self::AwaitAssignment(def_id),
            HirDefMarkKind::YieldAwait => Self::YieldAwait(def_id),
            HirDefMarkKind::CompileTimeLocal => Self::CompileTimeLocal(def_id),
            HirDefMarkKind::KernelHead => Self::KernelHead(def_id),
            HirDefMarkKind::AssociatedSize => Self::AssociatedSize(def_id),
        }
    }

    /// Marked definition id.
    #[must_use]
    pub const fn def_id(self) -> DefId {
        match self {
            Self::AwaitAssignment(def_id)
            | Self::YieldAwait(def_id)
            | Self::CompileTimeLocal(def_id)
            | Self::KernelHead(def_id)
            | Self::AssociatedSize(def_id) => def_id,
        }
    }

    /// Which authored surface form produced this mark.
    #[must_use]
    pub const fn kind(self) -> HirDefMarkKind {
        match self {
            Self::AwaitAssignment(_) => HirDefMarkKind::AwaitAssignment,
            Self::YieldAwait(_) => HirDefMarkKind::YieldAwait,
            Self::CompileTimeLocal(_) => HirDefMarkKind::CompileTimeLocal,
            Self::KernelHead(_) => HirDefMarkKind::KernelHead,
            Self::AssociatedSize(_) => HirDefMarkKind::AssociatedSize,
        }
    }
}

/// Declaration and definition surface witnesses keyed by [`DefId`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirDeclPresentation {
    /// Boolean definition marks (`AwaitAssignment`, `CompileTimeLocal`, `KernelHead`).
    pub marks: Vec<HirDefMark>,
    /// Authored `ordo` enumerations, keyed by the enum's def id.
    pub ordo_enums: Vec<HirEnumPresentation>,
    /// Authored qualified variant paths (`module.Union.VARIANT`) carried through lowering.
    pub variant_paths: Vec<HirVariantPath>,
}

impl HirDeclPresentation {
    /// Record one boolean definition surface mark.
    pub fn mark(&mut self, def_id: DefId, kind: HirDefMarkKind) {
        self.marks.push(HirDefMark::new(def_id, kind));
    }

    /// Whether `def_id` carries `kind`.
    #[must_use]
    pub fn has_mark(&self, def_id: DefId, kind: HirDefMarkKind) -> bool {
        let target = HirDefMark::new(def_id, kind);
        self.marks.contains(&target)
    }

    /// Iterate over every definition id recorded with `kind`, in stored order.
    pub fn ids_with_mark(&self, kind: HirDefMarkKind) -> impl Iterator<Item = DefId> + '_ {
        self.marks
            .iter()
            .filter(move |mark| mark.kind() == kind)
            .map(|mark| mark.def_id())
    }

    /// Drop every definition mark keyed by a removed [`DefId`].
    pub fn prune_removed_defs(&mut self, removed_defs: &FxHashSet<DefId>) {
        self.marks
            .retain(|mark| !removed_defs.contains(&mark.def_id()));
    }
}

/// The durable, serializable presentation layer for one analyzed unit.
///
/// Lives in the analyzed-unit/artifact envelope — never on `HirModule` — so
/// semantic consumers stay trivia-blind while the HIR value and its
/// presentation always travel together.
///
/// Wire note: the artifact codec is positional `postcard`, so a field added
/// here shifts every later byte and no field may carry `#[serde(default)]` to
/// suggest compatibility. A layout change is caught by the derived wire-shape
/// hash in `radix-hir-fhir` and must ship with a `SCHEMA_VERSION` bump.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirPresentation {
    /// Trivia owners, attachments, structural block/program ends, entry form, and `regio`.
    pub trivia: HirTriviaSidecar,

    /// Expression-level surface marks and kind-exclusive payload witnesses keyed by [`HirId`].
    pub exprs: HirExprPresentation,

    /// Loop, scan, and axis-reduction witnesses keyed by [`HirId`].
    pub loops: HirLoopPresentation,

    /// Statement and function-modifier binding witnesses.
    pub bindings: HirBindingPresentation,

    /// Declaration and definition surface witnesses keyed by [`DefId`].
    pub decls: HirDeclPresentation,

    /// Authored type occurrences, one record per authored root type position.
    /// Each record carries the full recursive form tree for that site; nested
    /// nodes are children of the root form, not separate entries. Two sites
    /// with the same semantic `TypeId` keep independent forms. Missing
    /// records mean synthesized/hand-built HIR and emit canonically; present
    /// records are validated fail-closed at emission and in FHIR.
    pub authored_types: Vec<HirAuthoredTypeUse>,

    /// Ordered prelude witnesses, one record per `Reduction` whose prelude is
    /// nonempty. Empty-prelude reductions have no record. The prelude is
    /// synthesized conversion metadata, so its statement order is presentation
    /// data that the reduction node also carries; this sidecar pins the exact
    /// ordered `Local` statement identities a consumer may re-emit.
    pub reduction_preludes: Vec<HirReductionPrelude>,

    /// Authored test-suite hooks, in suite and source order. The test-function
    /// bodies retain expanded hook statements for semantic analysis; this
    /// sidecar copy lets source emission place each hook back in its suite.
    pub test_hooks: Vec<HirTestHook>,
}

impl HirPresentation {
    /// Empty presentation sidecar with an implicit entry and zero-placeholder program end.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            trivia: HirTriviaSidecar::empty(),
            exprs: HirExprPresentation::default(),
            loops: HirLoopPresentation::default(),
            bindings: HirBindingPresentation::default(),
            decls: HirDeclPresentation::default(),
            authored_types: Vec::new(),
            reduction_preludes: Vec::new(),
            test_hooks: Vec::new(),
        }
    }

    /// Empty presentation sidecar for bridge callers without surface facts whose entry stays explicit.
    #[must_use]
    pub fn empty_explicit_entry() -> Self {
        Self {
            trivia: HirTriviaSidecar::empty_explicit_entry(),
            ..Self::empty()
        }
    }

    /// Authored form recorded at `site`, if any. Linear by design: authored
    /// type sites are sparse relative to expressions, and the Faber emitter
    /// builds its own map when it needs repeated lookups.
    #[must_use]
    pub fn authored_type_at(&self, site: &HirTypeSite) -> Option<&HirTypeForm> {
        self.authored_types
            .iter()
            .find(|use_| &use_.site == site)
            .map(|use_| &use_.form)
    }

    /// Drop every presentation record whose owning node, definition, or block end
    /// was removed by a HIR-rewriting pass (such as AIR loop unrolling or
    /// compile-time constant folding).
    ///
    /// Owners are pruned before attachments so attachment-to-owner coherence holds
    /// after every call.
    pub fn prune_removed_nodes(
        &mut self,
        removed_hirs: &FxHashSet<HirId>,
        removed_defs: &FxHashSet<DefId>,
        removed_block_ends: &FxHashSet<HirSourceAnchorId>,
    ) {
        self.exprs.prune_removed_hirs(removed_hirs);
        self.loops.prune_removed_nodes(removed_hirs, removed_defs);
        self.bindings
            .prune_removed_nodes(removed_hirs, removed_defs);
        self.decls.prune_removed_defs(removed_defs);
        self.trivia
            .prune_removed_nodes(removed_hirs, removed_defs, removed_block_ends);
        self.authored_types
            .retain(|record| match &record.site.owner {
                HirOwnerRef::Hir(id) => !removed_hirs.contains(id),
                HirOwnerRef::Def(id) => !removed_defs.contains(id),
            });
    }
}

/// The ordered prelude statements of one reduction, keyed by its expression id.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirReductionPrelude {
    /// The `Reduction` expression that owns this prelude.
    pub reduction: HirId,
    /// Prelude statement ids in semantic order. A valid prelude is all `Local`.
    pub locals: Vec<HirId>,
}

/// Rebuild the ordered reduction-prelude witnesses from the HIR that owns them.
///
/// A record is emitted only for a reduction whose prelude is nonempty, and its statement ids
/// follow the prelude's stored order. Test-hook bodies are serialized presentation copies, so
/// they are inventoried beside the module tree. The event order is semantic tree order; it is
/// not execution order.
///
/// HIR and its presentation sidecar must describe the same analyzed module; only the
/// `reduction_preludes` list is replaced, no node is rewritten, and no diagnostic is produced.
/// The faber re-emitter gates binder-conversion tails on these records, and the artifact
/// boundary (FHIR snapshotting and canonical re-emission in `radix-module`) refreshes them
/// after semantic passes finalize the tree.
pub fn record_reduction_prelude_witnesses(hir: &HirModule, presentation: &mut HirPresentation) {
    let mut inventory = ReductionPreludeInventory::default();
    inventory.visit_program(hir);
    for hook in &presentation.test_hooks {
        inventory.visit_block(&hook.body);
    }
    presentation.reduction_preludes = inventory.witnesses;
}

/// Collect one witness per nonempty reduction prelude in traversal order.
#[derive(Default)]
struct ReductionPreludeInventory {
    witnesses: Vec<HirReductionPrelude>,
}

impl HirVisitor for ReductionPreludeInventory {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Reduction { prelude, .. } = &expr.kind
            && !prelude.is_empty()
        {
            self.witnesses.push(HirReductionPrelude {
                reduction: expr.id,
                locals: prelude.iter().map(|stmt| stmt.id).collect(),
            });
        }
        walk_expr(self, expr);
    }
}

/// A loop-head binder whose conversion is materialized by a body local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirConvertedBinder {
    /// Loop expression owning the binder.
    pub expr: HirId,
    /// Definition of the loop-head binder.
    pub binder: DefId,
    /// Statement containing the converted local.
    pub local_stmt: HirId,
}

/// One scan head conversion's hidden source binder and body-local presentation witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirScanBinderConversion {
    /// Scan expression whose head owns the conversion syntax.
    pub expr: HirId,
    /// Converted `HirLocal` at the start of that scan's body.
    pub local: DefId,
}

/// One range-clause `apud` coordinate materialized as a leading immutable local.
///
/// The range loop's `coordinates` vector stays empty in HIR so every backend
/// lowers an ordinary counted range plus one `let coord ← binder` local;
/// Faber re-emission restores `at [name]` and omits the synthesized local
/// statement for exactly these witnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirRangeCoordinate {
    /// Range `Itera` expression whose head authored this `apud` name.
    pub expr: HirId,
    /// Statement id of the leading immutable `HirLocal` inside the loop body.
    pub stmt_id: HirId,
    /// Definition id of the synthesized coordinate local.
    pub local: DefId,
    /// Authored coordinate name.
    pub name: Symbol,
}

/// One labeled `apud` (`at [label: pos]`) coordinate binding whose semantic
/// axis value local is materialized as a leading immutable local in the body
/// (for `For`/`MapFields`) or held at head scope (for `Reduction`).
///
/// The head's `coordinates` vector keeps the position local (`pos`), while the
/// materialized body prelude local (`let label = point.label`) or reduction
/// coordinate scope exposes the decoded semantic coordinate value; Faber
/// re-emission restores `at [label: pos]` and omits any synthesized local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirLabeledCoordinate {
    /// Owning `For`, `MapFields`, or `Reduction` expression id.
    pub expr: HirId,
    /// Zero-based slot index within the head's coordinate list.
    pub slot: u32,
    /// Statement id of the leading immutable `HirLocal` inside the loop body,
    /// or `None` for reductions (whose `group`/`filter`/`body` share head scope).
    pub stmt_id: Option<HirId>,
    /// Definition id of the semantic axis value local.
    pub label_local: DefId,
    /// Authored axis label symbol (e.g. `year` in `at [year: i]`).
    pub label: Symbol,
    /// Definition id of the zero-based physical position local (e.g. `i`).
    pub position_local: DefId,
}

/// Fresh bare-identifier grouping key candidate in a reduction's `per [name]` clause (#4946).
///
/// Distinguishes an unbound named grouping key (resolved in typecheck against
/// the source's declared space axes or readable record/struct members via
/// `lookup_named_projection`) from an outer-scope or `at`-bound expression path.
/// The reduction's `group` expression keeps `Path(def_id)` so visitors,
/// formatters, and FHIR round-tripping traverse it naturally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirGroupKeyCandidate {
    /// Owning `Reduction` expression id.
    pub expr: HirId,
    /// Zero-based slot index within `reduction_group_keys(group)`.
    pub slot: u32,
    /// Synthetic `DefId` used by the `Path(def_id)` node in `group` (and any filter/body refs).
    pub def_id: DefId,
    /// Authored bare identifier symbol (e.g. `year` in `per [year]`).
    pub name: Symbol,
}

/// Which function modifier introduced a runtime-provided binding local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirFunctionModifierKind {
    /// `errata <name>` (en `errors`): the typed error-channel binding.
    Errors,

    /// `optiones <name>` (en `options`): the CLI options binding.
    Options,

    /// `exitus <name>` (en `exit`): the named exit-code binding.
    Exit,
}

/// One authored function modifier binding, keyed by its runtime-provided local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirFunctionModifierBinding {
    /// The runtime-provided `HirLocal` the modifier introduced.
    pub local: DefId,

    /// Which modifier introduced it.
    pub kind: HirFunctionModifierKind,
}

/// The authored form of a template application that names its holes.
///
/// `expr` is the application's own expression id (the `Scriptum` node, or the
/// `forma` capture's outer node). `template` is the authored literal text with
/// its `§{label}` holes, which the lowered node no longer carries.
/// `labeled_actuals` lists the actuals in authored order as
/// `(label, positional slot)`; it is empty when the actuals were positional.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirTemplateHoles {
    /// The application's own expression id (the `Scriptum` node, or the
    /// `forma` capture's outer node).
    pub expr: HirId,

    /// Authored template text with its `§{label}` holes intact.
    pub template: Symbol,

    /// Actuals in authored order as `(label, positional slot)`; empty when
    /// the actuals were positional.
    pub labeled_actuals: Vec<(Symbol, u32)>,
}

/// One authored build-time embed: the folded literal's id and its path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirEmbed {
    /// Expression id of the folded literal.
    pub expr: HirId,

    /// The authored embed path.
    pub path: Symbol,
}

/// One authored non-plain integer literal spelling (`0x…`, `0b…`, `0o…`, or `_`-separated).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirIntLiteralText {
    /// Expression id of the integer literal.
    pub expr: HirId,

    /// Exact authored source spelling in the unit's interner.
    pub text: Symbol,
}

/// One authored pre-alias route literal spelling on a `Route` expression (`call 'ui:op'`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirRouteText {
    /// Expression id of the route expression.
    pub expr: HirId,

    /// Exact authored route spelling in the unit's interner before alias expansion.
    pub text: Symbol,
}

/// An authored `regio NAME` file-name declaration.
///
/// The name is already applied at the import sites that default to it; this
/// record keeps the declaration for re-emission and carries the module
/// documentation anchor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirRegion {
    /// The declared region name.
    pub name: Symbol,

    /// Source span of the declaration.
    pub span: Span,

    /// Owner of the declaration's leading trivia, when it has any.
    pub anchor: Option<HirSourceAnchorId>,

    /// Module doc: the comment block directly above the declaration with no
    /// blank line between, one entry per `#` line, in source order.
    /// Empty when the file has no module doc.
    pub doc: Vec<Symbol>,
}

/// Authored type-form facts for one source type position.
///
/// `site` keys the occurrence by stable semantic owner plus closed type slot;
/// `form` is the recursive authored tree whose witnesses resolve into the
/// canonical type tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirAuthoredTypeUse {
    /// Stable identity of the occurrence.
    pub site: HirTypeSite,

    /// Authored spelling tree for that occurrence.
    pub form: HirTypeForm,
}

/// One authored by-label member read on a labeled `iuncta` binding.
///
/// Lowering rewrites `p.gw` to the same constant-index node as `p[1]`, so the
/// label survives only as presentation data. Emission re-sugars exactly the
/// recorded ids back to `.gw`; every other index read keeps its `[i]`
/// spelling. `expr_id` is the rewritten index expression's `HirId`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirTupleLabelAccess {
    /// The rewritten index expression's `HirId`.
    pub expr_id: HirId,

    /// Authored member name, as it appeared before the rewrite.
    pub label: Symbol,
}

/// Stable identity of one authored type occurrence.
///
/// Never keyed by `TypeId` (distinct occurrences share interned types),
/// spans (diagnostics data, not identity), traversal order, or rendered
/// strings (locale conversion changes built-in spellings).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HirTypeSite {
    /// The semantic node that owns this type position.
    pub owner: HirOwnerRef,

    /// Which type position within that owner.
    pub slot: HirTypeSlot,
}

/// Closed set of type positions within an owner. The set is derived from the
/// source-site census; new authored positions gain named variants here and
/// nowhere else.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirTypeSlot {
    /// Declared type of a local/const binding inside a function body.
    Declared,
    /// Body type of a `typus` alias declaration.
    AliasBody,
    /// Declared parameter type; the payload is the parameter ordinal.
    Parameter(u32),
    /// Declared return type.
    Return,
    /// Alternate-exit (`⇥`) type.
    Error,
    /// Named aggregate or union-variant field; payload is the field ordinal.
    Field(u32),
    /// Type-valued annotation field.
    AnnotationField {
        /// Annotation ordinal within the owner.
        annotation: u32,
        /// Field ordinal within that annotation.
        field: u32,
    },
    /// Clausura parameter; payload is the parameter ordinal.
    ClosureParameter(u32),
    /// Explicit `iuncta` construction type argument.
    TupleTypeArgument(u32),
    /// Explicit ascription target (`∷`).
    AscriptionTarget,
    /// Explicit conversion (`↦`) target type.
    ConversionTarget,
    /// Authored type of a typed zero `Type {}`; the owner is the zero
    /// expression, which lowering synthesizes into a `crea` call or a `Verte`.
    TypedZero,
    /// Runtime type check / type-test target.
    TypeCheckTarget,
    /// Typed pattern position.
    PatternType,
    /// Type spelling of a wildcard/discard binding.
    DiscardBinding,
}

/// One semantic-level authored type node.
///
/// Not a second type system: no inference, unification, assignability,
/// layout, or alias expansion happens here. `ty` is the finalized semantic
/// witness for this node in the canonical tables; `head` and `args` record
/// how the author spelled that fact at this occurrence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirTypeForm {
    /// Finalized semantic type witnessed by this authored node.
    pub ty: TypeId,

    /// How the head of this node was spelled.
    pub head: HirTypeFormHead,

    /// Authored children, in spelling order.
    pub args: Vec<HirTypeFormArg>,

    /// Authored element label for this node, when the source spelled one —
    /// the `gx` of `iuncta<gx: int, gw: int>`. Mirrors the parser's
    /// per-position `iuncta_label`, which rides the labeled child node; the
    /// absence of a label is the unlabeled form.
    ///
    /// Semantic identity stays label-blind (`Type::Tuple` is positional), so
    /// the label is presentation data: emission restores the authored
    /// spelling, and no pass may read it as a type fact.
    #[serde(default)]
    pub label: Option<Symbol>,
}

/// How one authored type node was spelled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirTypeFormHead {
    /// A built-in semantic constructor written directly. The level supplies
    /// the presentation (long head vs bare-width/prefixed compression); the
    /// witness `ty` supplies the constructor and width.
    Semantic(TypeFormLevel),
    /// A user-defined alias or nominal path written by its authored spelling.
    /// The source argument list is intentionally independent of the canonical
    /// expansion's child list (a generic alias may take one source argument
    /// and expand to several canonical children); validation proves the
    /// instantiation equivalent to the site's canonical type.
    Named { def_id: DefId, path: Vec<Symbol> },
    /// An imported type alias written by its authored path (`decl.Quad`).
    ///
    /// A file-interface import carries an alias as its resolved body and no
    /// definition of its own, so the alias has no `DefId` for a `Named` head to
    /// name. The witness `ty` is the alias body; the path is the authored
    /// spelling, with no authored arguments (an applied imported alias keeps
    /// the semantic head).
    ImportedAlias { path: Vec<Symbol> },
    /// Authored `_` inference hole.
    Infer,
    /// Authored standalone `∪` hole.
    UnionHole,
}

/// One authored child of a type-form node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirTypeFormArg {
    Type(Box<HirTypeForm>),
    /// Tensor-family figura argument resolved to its canonical index.
    Size(IndexId),
    /// Authored generic name argument (e.g. `lista<numerus>`).
    Name(Symbol),
    /// Authored range argument of a ranged integer store policy. Unlike a
    /// resolved `Type::RangedInt`, this retains the written glyph and bounds.
    Range(HirRangeArgument),
    /// Authored `via` policy argument (concrete member, forwarded parameter, or hole).
    Policy(radix_types::GenericPolicyArg),
    /// Authored computational space expression for a `point<...>` type annotation.
    /// Retains inline `with`/`without` refinements, parentheses, and authored paths
    /// that semantic `SpaceRef` discards.
    Space(Box<HirSpaceExpr>),
}

/// Source spelling of a range argument on a store-policy type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirRangeArgument {
    /// Lower endpoint.
    pub lo: HirRangeBound,

    /// Upper endpoint.
    pub hi: HirRangeBound,

    /// `true` for the inclusive `…` glyph, `false` for half-open `‥`.
    pub inclusive: bool,
}

/// One authored endpoint of a store-policy range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirRangeBound {
    /// The authored decimal spelling of an integer endpoint.
    Literal(String),
    Unbounded {
        negative: bool,
    },
    Name {
        name: Symbol,
        lifted: bool,
    },
    /// A named endpoint adjusted by one authored natural-literal offset.
    Affine {
        name: Symbol,
        lifted: bool,
        offset: i128,
    },
}

/// Authored source path for one resolved enum or union variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirVariantPath {
    /// The resolved variant's semantic identity.
    pub def_id: DefId,

    /// Authored path segments, as spelled.
    pub path: Vec<Symbol>,
}

/// Authored facts for one `ordo` enumeration member.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirEnumMemberPresentation {
    /// Definition identity of the member.
    pub def_id: DefId,

    /// Authored discriminant, when the member spelled one.
    pub value: Option<HirEnumValuePresentation>,
}

/// An `ordo` member discriminant literal (`= 3`, `= "text"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirEnumValuePresentation {
    /// Numeric discriminant.
    Integer(i64),

    /// String discriminant.
    String(Symbol),
}

/// Authored `ordo` enumeration shape carried for emission fidelity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirEnumPresentation {
    /// Definition identity of the enumeration.
    pub def_id: DefId,

    /// Members in declaration order.
    pub members: Vec<HirEnumMemberPresentation>,
}

/// How a discard binding's initializer was awaited, if at all.
///
/// Replaces paired `is_await`/`await_assignment` booleans so a synchronous
/// discard cannot claim await-assignment (`↢`) syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirDiscardAwait {
    /// Ordinary synchronous initializer (`←`).
    Sync,
    /// Awaited via morphology (`figendum` / `variandum` with `←`).
    Morphology,
    /// Awaited via the `↢` assignment operator.
    Assignment,
    /// Awaited via `← await` / `← exspecta`.
    Arrow,
}

impl HirDiscardAwait {
    /// Whether the authored initializer was an await.
    #[must_use]
    pub const fn is_await(self) -> bool {
        match self {
            Self::Sync => false,
            Self::Morphology | Self::Assignment | Self::Arrow => true,
        }
    }

    /// Whether the await used the `↢` assignment form rather than morphology with `←`.
    #[must_use]
    pub const fn is_assignment(self) -> bool {
        match self {
            Self::Sync | Self::Morphology | Self::Arrow => false,
            Self::Assignment => true,
        }
    }
}

/// Authored facts for one name-hole-bound declaration (`sit T ? ← expr` or `sit T ? ↢ future`).
///
/// Keyed by the initializer expression id; the lowered statement keeps no
/// `HirLocal`, so these facts ride the presentation sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirDiscardBinding {
    /// Initializer expression id that keys this record.
    pub expr_id: HirId,

    /// Authored annotation type, when the declaration spelled one.
    pub ty: Option<TypeId>,

    /// Whether the authored binding was `varia`.
    pub mutable: bool,

    /// Whether and how the authored initializer was awaited.
    pub await_form: HirDiscardAwait,
}

impl HirDiscardBinding {
    /// Whether the authored initializer was an await.
    #[must_use]
    pub const fn is_await(&self) -> bool {
        self.await_form.is_await()
    }

    /// Whether the await used the `↢` assignment form rather than morphology with `←`.
    #[must_use]
    pub const fn is_await_assignment(&self) -> bool {
        self.await_form.is_assignment()
    }
}

/// Authored axis-reduction sugar for one rewritten method call.
///
/// `id` is the node id of the expression typecheck expanded from the authored
/// call; `axis` and `method` are the authored axis and reduction the expansion
/// replaced.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirAxisSugar {
    /// Node id of the expression the expansion produced.
    pub id: HirId,

    /// The authored axis argument.
    pub axis: u32,

    /// The authored reduction method.
    pub method: HirAxisMethod,
}

/// Reduction method of one authored axis-sugar call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirAxisMethod {
    /// `sum(axis n)`.
    Sum,

    /// `mean(axis n)`.
    Mean,

    /// `max(axis n)`.
    Max,

    /// `min(axis n)`.
    Min,

    /// `argmax(axis n)`.
    ArgMax,

    /// `argmin(axis n)`.
    ArgMin,
}

/// Authored facts for one destructuring declaration.
///
/// Lowering expands the pattern into consecutive statements: an optional
/// hidden subject local (the initializer evaluated once), then one local per
/// bound element or field, then the rest local. `stmt_ids` lists exactly that
/// run, so emission can replace it with the authored pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirDestructureBinding {
    /// Lowered statement ids of the expansion, in order. Never empty.
    pub stmt_ids: Vec<HirId>,

    /// Whether `stmt_ids[0]` is the hidden subject local. Otherwise the
    /// subject is a side-effect-free place read by every expanded local.
    pub hoisted: bool,

    /// The authored pattern the run of statements re-sugars to.
    pub pattern: HirDestructurePattern,

    /// Whether the authored declaration was `varia`.
    pub mutable: bool,

    /// Whether the authored initializer was an await.
    pub is_await: bool,
}

/// Authored shape of a flat destructuring pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirDestructurePattern {
    /// `[a, _, b, rest r]`; `None` is a `_` hole.
    Array {
        elements: Vec<Option<Symbol>>,
        rest: Option<Symbol>,
    },
    /// `{x, y ut z, rest r}` as `(field, alias)` pairs.
    Object {
        fields: Vec<(Symbol, Option<Symbol>)>,
        rest: Option<Symbol>,
    },
}

/// Structural end of one authored executable block.
///
/// Carried as [`crate::HirBlock::end`]; never visited as a statement and never
/// lowered to a target no-op.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirBlockEnd {
    /// Anchor identity of the end.
    pub id: HirSourceAnchorId,

    /// Source span of the structural end.
    pub span: Span,
}

/// Structural end of one source module.
///
/// Owned by the presentation sidecar — `HirModule` carries no end field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirModuleEnd {
    /// Anchor identity of the end.
    pub id: HirSourceAnchorId,

    /// Source span of the structural end.
    pub span: Span,
}
