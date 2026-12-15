use crate::AirTensorOp;
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{TypeId, record_projection::RecordProjection};

// ── Interprocedural AD types ─────────────────────────────────────────────

/// Registry entry for a callee whose companion has already been generated.
///
/// After bottom-up generation produces a callee's companion, its metadata is
/// stored here so callers can look up the companion's `DefId` and function
/// signature when emitting backward sub-companion calls.
#[derive(Debug, Clone)]
pub struct CalleeCompanionInfo {
    /// The companion's `DefId` (allocated during call-graph construction or
    /// pre-declared for annotated primals).
    pub companion_def_id: DefId,
    /// The companion's function return type: `Type::Tuple([grad_ty; param_count])`.
    pub func_sig_ret: TypeId,
    /// Number of gradient-slot parameters the callee takes.  Used to
    /// destructure the gradient tuple into the right number of fields.
    pub param_count: usize,
    /// Optional `(param_index, projection)` for a callee with a selected
    /// record parameter, used to classify the record slot and enforce D15's
    /// tied-weight check at call sites.
    pub record_projection: Option<(usize, RecordProjection)>,
    /// When the callee has an explicit `wrt` selection, the primal parameter
    /// indices in written `wrt` order, matching `func_sig_ret` tuple order.
    pub selected_param_indices: Option<Vec<usize>>,
    /// When the callee was generated in staged saved form, everything its
    /// callers need to supply the callee's `Saves` argument. `None` keeps the
    /// plain sub-companion ABI `callee_vjp(primals..., upstream)`.
    pub saves: Option<CalleeSavesInfo>,
}

/// The staged `Saves` argument a saved callee's backward companion expects.
///
/// A saved callee's companion ABI is `backward(primals..., Saves, upstream)`,
/// so every caller must hand over a value of the callee's nominal `Saves`
/// struct. Inside a staged saved companion that value projects from the
/// companion's own `Saves` parameter — the caller's `forward_saved`
/// materialized it there (see `build_forward_saved_function`).
#[derive(Debug, Clone)]
pub struct CalleeSavesInfo {
    /// The callee's nominal `Saves` struct type: the slot before the upstream
    /// cotangent in its backward companion's parameter list.
    pub saves_ty: TypeId,
    /// The callee's `forward_saved(primals...) -> (Y, Saves)` companion.
    pub forward_saved_def_id: DefId,
    /// The `(Y, Saves)` tuple type that companion returns, recorded from its
    /// own generation. The caller's materialization reuses this identity: the
    /// same logical shape can carry more than one interned spelling in the
    /// type table, so the pair is never re-derived at the call site.
    pub pair_ty: TypeId,
}

/// A nested saved callee's `Saves` projection the reverse walk emitted.
///
/// The walk projects the callee bundle from the companion's own `Saves`
/// parameter while running; this record tells the transform which field the
/// outer `Saves` schema gains and which call site `build_forward_saved_function`
/// must materialize.
#[derive(Debug, Clone)]
pub struct EmittedCalleeSaves {
    /// Index of the call binding in the replayed body, unique per call site
    /// and identical across the companion replay and the `forward_saved`
    /// replay (both run `replay_forward` over the same primal body).
    pub call_binding_index: usize,
    /// `Saves` struct field name, shared verbatim by the backward projection
    /// and the `forward_saved` materialization.
    pub field_sym: Symbol,
    /// The callee's nominal `Saves` struct type.
    pub saves_ty: TypeId,
    /// The callee's `forward_saved` companion that produces the bundle.
    pub forward_saved_def_id: DefId,
    /// The `(Y, Saves)` tuple type that companion returns, reused verbatim by
    /// the materialization.
    pub pair_ty: TypeId,
}

// ── Error types ────────────────────────────────────────────────────────

/// Errors produced by the reverse-mode AD transform.
///
/// Variants use a fact-noun grammar, naming the failed fact or state.
#[derive(Debug, Clone, PartialEq)]
pub enum ReverseAdError {
    /// An unsupported or unresolvable expression appears in the primal
    /// body. Control flow (If/Match/Block) is admitted, but fail-closed:
    /// branch conditions that do not resolve to literals at transform time
    /// are rejected with `issue: "reverse_ad_unresolved_branch_condition"`
    /// (the transform cannot discharge which branch executed).
    ExpressionUnsupported {
        message: String,
        issue: &'static str,
        span: Span,
    },
    /// A tensor op not in the MVP supported set (Add, Mul, Mean).
    OperationUnsupported {
        op: AirTensorOp,
        message: String,
        issue: &'static str,
        span: Span,
    },
    /// Broadcasting detected (binary op operands have different types).
    BroadcastUnsupported {
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        message: String,
        issue: &'static str,
        span: Span,
    },
    /// A type needed by VJP rule application is missing from the table.
    TypeAbsent {
        detail: String,
        issue: &'static str,
        span: Span,
    },
    /// Mean VJP requires a statically-known element count N but the shape is
    /// dynamic.
    MeanElementCountAbsent {
        message: String,
        issue: &'static str,
        span: Span,
    },
    /// The generated companion AIR failed validation.
    ValidationFailure {
        message: String,
        issue: &'static str,
        span: Span,
    },
    /// The primal block's result value is invalid or its defining binding is
    /// not a `TensorOp`.
    ResultInvalid {
        message: String,
        issue: &'static str,
        span: Span,
    },
    /// The primal body is empty (no `TensorOp` bindings).
    BodyEmpty {
        message: String,
        issue: &'static str,
        span: Span,
    },
}

impl ReverseAdError {
    /// Structured identity of the failure; tests and callers match on this.
    pub fn issue(&self) -> &'static str {
        match self {
            Self::ExpressionUnsupported { issue, .. }
            | Self::OperationUnsupported { issue, .. }
            | Self::BroadcastUnsupported { issue, .. }
            | Self::TypeAbsent { issue, .. }
            | Self::MeanElementCountAbsent { issue, .. }
            | Self::ValidationFailure { issue, .. }
            | Self::ResultInvalid { issue, .. }
            | Self::BodyEmpty { issue, .. } => issue,
        }
    }

    /// A valid expression this transform has not implemented yet.
    pub(crate) fn expression_not_yet(message: String, issue: &'static str, span: Span) -> Self {
        Self::ExpressionUnsupported {
            message,
            issue,
            span,
        }
    }

    /// A valid tensor op this transform has not implemented yet.
    pub(crate) fn operation_not_yet(
        op: AirTensorOp,
        message: String,
        issue: &'static str,
        span: Span,
    ) -> Self {
        Self::OperationUnsupported {
            op,
            message,
            issue,
            span,
        }
    }

    /// A valid broadcast this transform has not implemented yet.
    pub(crate) fn broadcast_not_yet(
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        message: String,
        issue: &'static str,
        span: Span,
    ) -> Self {
        Self::BroadcastUnsupported {
            lhs_ty,
            rhs_ty,
            message,
            issue,
            span,
        }
    }
}
