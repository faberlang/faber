//! AIR pure-functional data model.
//!
//! AIR stores functions as ordered let-binding blocks. Bindings define
//! immutable values, and expressions refer to earlier values by `AirValueId`.
//! Control flow stays expression-shaped (`If`, `Match`) instead of becoming a
//! CFG; AIR re-lowers to MIR when imperative control flow is required.

use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

// ---------------------------------------------------------------------------
// Program surface
// ---------------------------------------------------------------------------

/// Stable identifier for an AIR function within one AIR program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AirFunctionId(pub u32);

/// Stable identifier for an immutable AIR value within one AIR function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AirValueId(pub u32);

/// AIR unit for one analyzed source/package entry.
#[derive(Debug, Clone, PartialEq)]
pub struct AirProgram {
    pub functions: Vec<AirFunction>,
}

impl AirProgram {
    #[must_use]
    pub fn new() -> Self {
        Self {
            functions: Vec::new(),
        }
    }
}

impl Default for AirProgram {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AirFunction {
    pub id: AirFunctionId,
    pub source: DefId,
    pub name: Symbol,
    pub params: Vec<AirParam>,
    pub body: AirBlock,
    pub return_ty: TypeId,
    pub span: Span,
    /// Provenance role for this function.
    ///
    /// Lifted closures carry [`AirOriginRole::Lifted`]; authored and other
    /// forward functions carry [`AirOriginRole::Primal`]. Generated reverse-AD
    /// companions typically keep [`AirOriginRole::Primal`] at the function
    /// level; VJP cotangent bindings inside the body carry
    /// [`AirOriginRole::Vjp`].
    pub role: AirOriginRole,
    /// Rounding / execution posture (`numeric-model.md`, AIR wire v1 §4).
    ///
    /// `true` for kernel / device functions (per-operation rounding at the
    /// declared width); `false` for host functions (exact / `f64` intermediates
    /// rounded once at the store).
    pub device: bool,
}

/// Parameter already bound as an AIR value.
#[derive(Debug, Clone, PartialEq)]
pub struct AirParam {
    pub value: AirValueId,
    pub source: DefId,
    /// Interned source spelling; `None` for compiler-generated anonymous
    /// parameters (the reverse-AD upstream placeholder). A `Some`
    /// symbol is always text in the lowering interner — generated identity
    /// tokens never ride this field (ARCH2-2).
    pub name: Option<Symbol>,
    pub ty: TypeId,
    pub mode: HirParamMode,
    pub span: Span,
}

/// Ordered immutable let-binding block.
#[derive(Debug, Clone, PartialEq)]
pub struct AirBlock {
    pub bindings: Vec<AirBinding>,
    pub result: Option<AirValueId>,
    pub span: Span,
}

impl AirBlock {
    #[must_use]
    pub fn new(bindings: Vec<AirBinding>, result: Option<AirValueId>, span: Span) -> Self {
        Self {
            bindings,
            result,
            span,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AirBinding {
    pub value: AirValueId,
    pub expr: AirExpr,
    pub ty: TypeId,
    pub span: Span,
    /// Provenance role for this binding.
    ///
    /// Direct authored / lowered bindings are [`AirOriginRole::Primal`].
    /// Bindings minted by `air_unroll` carry [`AirOriginRole::Unroll`] with
    /// the loop span start and zero-based iteration index. Bindings minted by
    /// reverse AD carry [`AirOriginRole::Vjp`] pointing at the primal function
    /// and the primal binding whose cotangent they contribute to.
    pub role: AirOriginRole,
}

// ---------------------------------------------------------------------------
// Provenance roles (schema-1 origins)
// ---------------------------------------------------------------------------

/// Provenance role for an AIR function or binding.
///
/// Matches the schema-1 origin role grammar in
/// `docs/design/air-wire-v1-graph-validation.md` §5.1 (`primal`, `unroll`,
/// `lifted`, `vjp`).
///
/// Each node carries exactly one role. When multiple roles could apply to the
/// same node, resolve with [`AirOriginRole::resolve`]:
/// **Vjp > Unroll > Lifted > Primal**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AirOriginRole {
    /// Authored or forward expression with no transform wrapper.
    Primal,
    /// Introduced by `air_unroll`.
    Unroll {
        /// Byte offset of the unrolled loop's source span start.
        loop_span_start: u32,
        /// Zero-based iteration index.
        iter: u32,
    },
    /// Introduced by `air_closure_lift`.
    Lifted {
        /// Byte offset of the lifted closure's source span start.
        closure_span_start: u32,
    },
    /// Introduced by reverse-mode AD (`air_backward`).
    ///
    /// `primal_fn` / `primal_bind` are stable AIR handles into the program that
    /// owns the primal — never recovered from names or spans.
    Vjp {
        /// Primal function this cotangent binding was generated for.
        primal_fn: AirFunctionId,
        /// Primal binding (not merely a parameter) whose cotangent this is.
        primal_bind: AirValueId,
    },
}

impl Default for AirOriginRole {
    fn default() -> Self {
        Self::Primal
    }
}

impl AirOriginRole {
    /// Precedence for overlapping roles: Vjp > Unroll > Lifted > Primal.
    ///
    /// An empty candidate set yields [`AirOriginRole::Primal`]. Among Unroll
    /// candidates the highest `iter` wins so distinct iterations stay
    /// distinguishable when folded; among Lifted candidates the smallest
    /// `closure_span_start` wins (earliest authored site). Among Vjp
    /// candidates the smallest `(primal_fn, primal_bind)` wins.
    #[must_use]
    pub fn resolve(candidates: impl IntoIterator<Item = Self>) -> Self {
        let mut best = Self::Primal;
        for role in candidates {
            best = match (best, role) {
                (_, Self::Vjp { .. }) if !matches!(best, Self::Vjp { .. }) => role,
                (
                    Self::Vjp {
                        primal_fn: best_fn,
                        primal_bind: best_bind,
                    },
                    Self::Vjp {
                        primal_fn,
                        primal_bind,
                    },
                ) => {
                    if (primal_fn, primal_bind) < (best_fn, best_bind) {
                        role
                    } else {
                        best
                    }
                }
                (_, Self::Unroll { .. })
                    if !matches!(best, Self::Vjp { .. } | Self::Unroll { .. }) =>
                {
                    role
                }
                (
                    Self::Unroll {
                        loop_span_start: best_loop,
                        iter: best_iter,
                    },
                    Self::Unroll {
                        loop_span_start,
                        iter,
                    },
                ) => {
                    if iter > best_iter || (iter == best_iter && loop_span_start < best_loop) {
                        role
                    } else {
                        best
                    }
                }
                (Self::Primal, Self::Lifted { .. }) => role,
                (
                    Self::Lifted {
                        closure_span_start: best_start,
                    },
                    Self::Lifted { closure_span_start },
                ) if closure_span_start < best_start => role,
                _ => best,
            };
        }
        best
    }

    /// True for the direct-forward role.
    #[must_use]
    pub const fn is_primal(self) -> bool {
        matches!(self, Self::Primal)
    }

    /// True for an unroll-iteration role.
    #[must_use]
    pub const fn is_unroll(self) -> bool {
        matches!(self, Self::Unroll { .. })
    }

    /// True for a lifted-closure role.
    #[must_use]
    pub const fn is_lifted(self) -> bool {
        matches!(self, Self::Lifted { .. })
    }

    /// True for a reverse-AD VJP role.
    #[must_use]
    pub const fn is_vjp(self) -> bool {
        matches!(self, Self::Vjp { .. })
    }
}

/// Explicit primal ↔ backward companion link (schema-1 `companions` row).
///
/// Mirrors the five identity fields of the wire companion record and of
/// `AirBackwardPrimal` after projection onto stable AIR handles. Codec work
/// round-trips these fields; this type is the live retention surface.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AirCompanionLink {
    /// Primal function handle in the owning [`AirProgram`].
    pub primal: AirFunctionId,
    /// Generated backward / VJP function handle in the owning [`AirProgram`].
    pub backward: AirFunctionId,
    /// Selected differentiable primal parameter value IDs.
    ///
    /// Declaration order when [`Self::explicit_wrt`] is false; written `wrt`
    /// order when true.
    pub wrt: Vec<AirValueId>,
    /// Whether the annotation selected parameters with an explicit `wrt`.
    pub explicit_wrt: bool,
    /// Whether the primal is a device kernel (companion joins the device program).
    pub device: bool,
}

impl AirCompanionLink {
    /// Build a companion link from a primal, its generated backward function,
    /// and the selected parameter sources.
    ///
    /// `selected_param_sources` are HIR `DefId`s of the differentiable
    /// parameters. When `explicit_wrt` is true they are already in written
    /// `wrt` order; when false they should be in declaration order. Each
    /// source resolves to the primal parameter's [`AirValueId`] — never by
    /// name or span.
    #[must_use]
    pub fn from_selected_params(
        primal: &AirFunction,
        backward: &AirFunction,
        selected_param_sources: &[DefId],
        explicit_wrt: bool,
        device: bool,
    ) -> Self {
        let wrt = selected_param_sources
            .iter()
            .filter_map(|source| {
                primal
                    .params
                    .iter()
                    .find(|param| param.source == *source)
                    .map(|param| param.value)
            })
            .collect();
        Self {
            primal: primal.id,
            backward: backward.id,
            wrt,
            explicit_wrt,
            device,
        }
    }
}

/// Resolve a companion link against an AIR program by stable handles only.
///
/// Returns the primal and backward functions when every reference resolves:
/// distinct function IDs present in `program`, and every `wrt` ID naming a
/// parameter of the primal. Failures never fall back to name or span matching.
#[must_use]
pub fn resolve_companion_link<'a>(
    program: &'a AirProgram,
    link: &AirCompanionLink,
) -> Option<(&'a AirFunction, &'a AirFunction)> {
    if link.primal == link.backward {
        return None;
    }
    let primal = program.functions.iter().find(|f| f.id == link.primal)?;
    let backward = program.functions.iter().find(|f| f.id == link.backward)?;
    let param_values: handroll::FxHashSet<AirValueId> =
        primal.params.iter().map(|param| param.value).collect();
    if link.wrt.iter().any(|value| !param_values.contains(value)) {
        return None;
    }
    Some((primal, backward))
}

/// Resolve a VJP origin role against an AIR program by stable handles only.
///
/// Succeeds when `primal_fn` names a function in `program` and `primal_bind`
/// names a binding (not merely a parameter) in that function's body or a
/// nested block. Never recovers identity from names or spans.
#[must_use]
pub fn resolve_vjp_origin(
    program: &AirProgram,
    role: AirOriginRole,
) -> Option<(&AirFunction, AirValueId)> {
    let AirOriginRole::Vjp {
        primal_fn,
        primal_bind,
    } = role
    else {
        return None;
    };
    let primal = program.functions.iter().find(|f| f.id == primal_fn)?;
    if block_contains_binding(&primal.body, primal_bind) {
        Some((primal, primal_bind))
    } else {
        None
    }
}

fn block_contains_binding(block: &AirBlock, value: AirValueId) -> bool {
    for binding in &block.bindings {
        if binding.value == value {
            return true;
        }
        if expr_contains_binding(&binding.expr, value) {
            return true;
        }
    }
    false
}

fn expr_contains_binding(expr: &AirExpr, value: AirValueId) -> bool {
    match expr {
        AirExpr::Block(inner) => block_contains_binding(inner, value),
        AirExpr::If {
            then_block,
            else_block,
            ..
        } => {
            block_contains_binding(then_block, value)
                || else_block
                    .as_deref()
                    .is_some_and(|block| block_contains_binding(block, value))
        }
        AirExpr::Match { arms, .. } => arms
            .iter()
            .any(|arm| block_contains_binding(&arm.body, value)),
        _ => false,
    }
}

/// Re-export of the HIR-side facts table owned by `radix-types`.
pub use radix_types::{AirForwardOriginFacts, AirUnrollOrigin};

/// Look up the forward role for a HIR local definition from unroll facts.
#[must_use]
pub fn binding_forward_role(facts: &AirForwardOriginFacts, def_id: DefId) -> Option<AirOriginRole> {
    facts.unroll_of(def_id).map(|origin| AirOriginRole::Unroll {
        loop_span_start: origin.loop_span_start,
        iter: origin.iter,
    })
}

/// Forward origin for a function: lifted when `source` is in the closure-lift
/// band, otherwise primal. Uses `span.start` as the lifted closure site.
#[must_use]
pub fn function_forward_role(source: DefId, span: Span) -> AirOriginRole {
    if source.is_closure_lift() {
        AirOriginRole::Lifted {
            closure_span_start: span.start,
        }
    } else {
        AirOriginRole::Primal
    }
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

/// Field selector for [`AirExpr::Field`].
///
/// A `Name` symbol is always interned text (a record or struct field name).
/// Tuple element access carries the numeric position instead — a position is
/// not text, so it must never ride a `Symbol` (ARCH2-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AirFieldKey {
    Name(Symbol),
    Position(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum AirExpr {
    Copy(AirValueId),
    Literal(AirLiteral),
    Unit,
    Unary {
        op: AirUnOp,
        operand: AirValueId,
    },
    Binary {
        op: AirBinOp,
        lhs: AirValueId,
        rhs: AirValueId,
    },
    Field {
        object: AirValueId,
        field: AirFieldKey,
    },
    Index {
        object: AirValueId,
        index: AirValueId,
    },
    Range {
        start: AirValueId,
        end: AirValueId,
        step: Option<AirValueId>,
    },
    Array(Vec<AirValueId>),
    Struct {
        def_id: DefId,
        fields: Vec<AirStructField>,
    },
    /// Construct a structural record without a nominal definition identity.
    Record {
        fields: Vec<AirStructField>,
    },
    Tuple(Vec<AirValueId>),
    Block(Box<AirBlock>),
    If {
        cond: AirValueId,
        then_block: Box<AirBlock>,
        else_block: Option<Box<AirBlock>>,
    },
    Match {
        scrutinees: Vec<AirValueId>,
        arms: Vec<AirMatchArm>,
    },
    Call {
        callee: DefId,
        args: Vec<AirValueId>,
    },
    TensorOp {
        op: AirTensorOp,
        args: Vec<AirValueId>,
    },
    /// A contraction with one lazy rank-two block-scaled operand. `args` are
    /// peer, physical weights, scales, and optional biases, in that order.
    /// No standalone scaled tensor binding exists; this expression binds only
    /// the contraction result. Orientation is independent of the physical axes.
    ScaledContraction {
        contract: Box<radix_types::scaled_contraction::ScaledContraction>,
        args: Vec<AirValueId>,
    },
    /// Device-resident routed expert contraction in bank, ids, gates, x order.
    RoutedContraction {
        contract: Box<radix_types::routed_contraction::RoutedContraction>,
        args: Vec<AirValueId>,
    },
    /// Compiler-owned shape-derived scalar: the element count of a tensor
    /// shape (`axis: None`) or the extent of one axis. Carried symbolically
    /// so reverse-ad companions can divide by N when a shape contains
    /// `IndexExpr::Param` dims (D5: the per-op rule "Mean divides by N", not
    /// general shape arithmetic). VJP emission constant-folds the term to
    /// `AirLiteral::Float` when every dim is literal, so the literal path
    /// emits byte-identical companions.
    ShapeSize {
        shape: IndexId,
        axis: Option<i64>,
    },
    /// Round a widthless exact value into a concrete float/decimal storage
    /// width. Operand must be an exact-typed value id (leaf or compound);
    /// nested expression trees are refused — bind the compound first
    /// (AIR wire v1 numeric contract D1 / prior work).
    Materialize {
        width: NumericWidth,
        value: AirValueId,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct AirStructField {
    pub name: Symbol,
    pub value: AirValueId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AirMatchArm {
    pub patterns: Vec<AirPattern>,
    pub body: AirBlock,
    pub span: Span,
}

/// Closed schema-1 widthless symbolic constant vocabulary
/// (`docs/design/air-wire-v1-numeric-materialization.md` D3).
///
/// Locale spellings (`π`, `∞`, …) resolve to these keys before AIR emit.
/// Unknown names are refused; width-tied constants use a separate form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AirSymConst {
    /// Circle constant π.
    Pi,
    /// 2π.
    Tau,
    /// Base of the natural logarithm.
    E,
    /// +∞ (widthless).
    PosInf,
    /// −∞ (widthless).
    NegInf,
    /// NaN (widthless).
    Nan,
}

impl AirSymConst {
    /// Stable English wire spelling for this symbol.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pi => "pi",
            Self::Tau => "tau",
            Self::E => "e",
            Self::PosInf => "pos_inf",
            Self::NegInf => "neg_inf",
            Self::Nan => "nan",
        }
    }

    /// Host `f64` approximation used when materializing to a machine float.
    ///
    /// Exact/Lean consumers must not treat this as identity for `Pi` / `Tau` /
    /// `E`; it is only the AIR→MIR collapse that keeps existing MIR bits.
    #[must_use]
    pub const fn host_f64(self) -> f64 {
        match self {
            Self::Pi => std::f64::consts::PI,
            Self::Tau => std::f64::consts::TAU,
            Self::E => std::f64::consts::E,
            Self::PosInf => f64::INFINITY,
            Self::NegInf => f64::NEG_INFINITY,
            Self::Nan => f64::NAN,
        }
    }

    /// Parse a closed vocabulary name, or `None` for unknown spellings.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "pi" => Self::Pi,
            "tau" => Self::Tau,
            "e" => Self::E,
            "pos_inf" => Self::PosInf,
            "neg_inf" => Self::NegInf,
            "nan" => Self::Nan,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum AirLiteral {
    Int(i64),
    /// Post-materialize machine float bits.
    Float(f64),
    /// Widthless authored decimal digit text (`HirLiteral::FloatText.text`).
    ///
    /// Bindings of this atom stay exact until [`AirExpr::Materialize`]; the
    /// companion HIR `value: f64` is a host approximation only and is not
    /// reconstructed as identity here.
    ExactDec(Symbol),
    /// Widthless closed symbolic constant (D3).
    SymConst(AirSymConst),
    String(Symbol),
    Ascii(Symbol),
    Bytes(Symbol),
    Regex {
        pattern: Symbol,
        flags: Option<Symbol>,
    },
    Bool(bool),
    Nil,
}

impl AirLiteral {
    /// Whether this literal is still widthless (exact / symbolic).
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        matches!(self, Self::ExactDec(_) | Self::SymConst(_))
    }
}

/// Binary operations admitted by the v1 AIR subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AirBinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    NotEq,
    ApproxEq,
    ApproxNotEq,
    FuzzyEq,
    FuzzyNotEq,
    StrictEq,
    StrictNotEq,
    Lt,
    Gt,
    LtEq,
    GtEq,
    And,
    Or,
    Coalesce,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Is,
    IsNot,
    InRange,
    Between,
    NotInRange,
    NotBetween,
}

/// Unary operations admitted by the v1 AIR subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AirUnOp {
    /// Unrounded tanh used by the generated tanh VJP.
    Tanh,
    Neg,
    Not,
    BitNot,
}

/// AIR match pattern copied from resolved HIR facts.
#[derive(Debug, Clone, PartialEq)]
pub enum AirPattern {
    Wildcard,
    Binding(DefId, Symbol),
    Alias(DefId, Symbol, Box<AirPattern>),
    Variant(DefId, Vec<AirPattern>),
    Literal(AirLiteral),
}

// ---------------------------------------------------------------------------
// Tensor ops
// ---------------------------------------------------------------------------

/// A validated output-axis to input-axis permutation, with the MIR rank limit of 255.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct AirPermutation {
    axes: [u8; 255],
    len: u8,
}

impl std::fmt::Debug for AirPermutation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AirPermutation")
            .field(&self.as_slice())
            .finish()
    }
}

impl AirPermutation {
    /// Build a nonempty bijection; invalid or oversized maps are refused.
    pub fn new(map: &[u8]) -> Option<Self> {
        if map.is_empty() || map.len() > 255 {
            return None;
        }
        let mut axes = [0; 255];
        let mut seen = [false; 256];
        for (i, &axis) in map.iter().enumerate() {
            if usize::from(axis) >= map.len() || seen[usize::from(axis)] {
                return None;
            }
            seen[usize::from(axis)] = true;
            axes[i] = axis;
        }
        Some(Self {
            axes,
            len: u8::try_from(map.len()).ok()?,
        })
    }

    /// Source axis for each output axis.
    pub fn as_slice(&self) -> &[u8] {
        &self.axes[..usize::from(self.len)]
    }

    /// Reverse the output-to-input axis correspondence.
    pub fn inverse(self) -> Self {
        let mut inverse = self;
        for (i, &axis) in (0_u8..=254).zip(self.as_slice()) {
            inverse.axes[usize::from(axis)] = i;
        }
        inverse
    }
}

/// Compiler-owned tensor operations admitted by the v1 AIR subset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AirTensorOp {
    /// Change the element format without changing the axes. The binding supplies the destination.
    Cast,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    /// Elementwise `|x|` (`.abs()`), same type and shape as the receiver. Forward-only in
    /// reverse mode: it has no VJP rule, so it is admitted on a detached-only path.
    Abs,
    /// Elementwise round-to-nearest-even (`⌊x⌉` / `.round()` in float context), same type and
    /// shape as the receiver. Forward-only in reverse mode like `Abs`.
    Round,
    Sum,
    Mean,
    Max,
    Min,
    MatMul,
    Transpose,
    /// A zero-copy view with a validated output-to-input axis map.
    Permute(AirPermutation),
    /// Allocating concatenation of two or more peers along zero-based `axis`. Every peer
    /// shares the rank and element type and agrees on the other extents; the result type's
    /// `axis` extent is the checked sum. Internal: no source spelling admits it yet.
    Concat {
        axis: usize,
    },
    /// Allocating per-input slice of a concat cotangent along `axis`. Operands are
    /// `[dy, p0, …, pN]`: the replayed peers witness the axis widths and the result copies
    /// `dy`'s window for input `index`, so it has that peer's type.
    SliceAxis {
        axis: usize,
        index: usize,
    },
    Fill,
    Reshape,
    /// Explicit equal-rank singleton stretch, operands `[tensor, shape list]`.
    Expand,
    /// e^x. Domain: finite input; non-finite result rejected.
    Exp,
    /// ln(x). Domain: x > 0.
    Log,
    /// max(0, x). Domain: x in ℝ; output is non-negative finite f32.
    Relu,
    /// sqrt(x). Domain: x ≽ 0; output is non-negative finite f32.
    Sqrt,
    /// Approximate GELU: `0.5*x*(1+tanh(√(2/π)*(x+0.044715*x³)))`.
    /// Error < 1e-6 vs exact Gelu. All finite f32 inputs valid.
    Gelu,
    /// tanh(x). All finite f32 inputs valid.
    Tanh,
    /// `exp(x_i - max(x)) / sum(exp(x_j - max(x)))` with numerical stability.
    /// Last-axis only (rank-1 vector or rank-2 batched row-wise).
    Softmax,
    /// Reduce one axis of the input with log-sum-exp.
    LogSumExp {
        axis: i64,
    },
    /// Inputs are the original tensor and the reduced cotangent.
    LogSumExpVjp {
        axis: i64,
    },
    /// `(x - mean) / sqrt(var + eps)` with optional affine (gamma, beta).
    /// Epsilon is the literal as written, stored as f64 bits in `u64` so the node stays
    /// `Eq`/`Hash` and loses nothing: the kernel plan rounds it once, to the program's precision.
    LayerNorm {
        axis: i64,
        epsilon_bits: u64,
        has_gamma: bool,
        has_beta: bool,
    },
    /// Axis sum; result rank is input rank − 1. Used as a `LayerNorm` VJP sub-binding.
    SumAxis {
        axis: i64,
    },
    /// `-sum(targets * log(softmax(logits) + ε)) / N`.
    /// Forward inputs: (logits, targets). Returns scalar f32 loss.
    /// Domain: finite inputs, targets in [0,1], matching shapes, rank 1-2.
    CrossEntropy,
    /// Scalar loss from `[logits, ids, weights?]`, without dense targets.
    CrossEntropyInteger,
    /// Logits cotangent from `[logits, ids, weights?, upstream]`.
    CrossEntropyIntegerVjp,
    /// `y = x·(1/sqrt(mean(x²)+eps))·gamma`; no mean subtraction. f64
    /// sum-of-squares → f32 mean (ggml CPU fused order).
    /// Axis and epsilon are trailing MIR const operands; gamma is the last
    /// canonical AIR arg. Axis range and gamma width are checked by
    /// [`validate_rms_norm_contract`].
    RmsNorm {
        axis: i64,
        /// Some when epsilon was a compile-time literal, as the literal's f64 bits (rounded once,
        /// to the program's precision, by the kernel plan). None preserves the explicit AIR
        /// epsilon operand for a kernel parameter.
        epsilon_bits: Option<u64>,
    },
    /// Consecutive-pair rotary embedding (`rope_norm`): pairs `(x[2k], x[2k+1])`
    /// with `theta[k] = pos·freq_base^(−2k/dim)`, where `freq_base` is
    /// whatever the caller used to build the explicit rope table operand
    /// (the operand carries the base; the compiler holds no constant).
    /// Not the NEOX half-split layout — the variant is explicit by name.
    /// `pos` + `dim` are trailing MIR const operands; elements beyond `dim` on
    /// the last axis are preserved. Odd and overlarge `dim` fail closed in
    /// [`validate_rope_norm_contract`].
    Rope {
        pos: i64,
        dim: i64,
    },
    /// Uncached head-batched attention over explicit query, key and value
    /// tensors plus the scalar score scale. `policy` selects the mask mode:
    /// `Causal` is the fused target-lane recipe; `Full` (and an omitted
    /// policy, which resolves to `Full`) has no kernel and fails closed at
    /// lowering. The axes are fixed at construction from the operand shapes,
    /// and the bridge spells them as trailing MIR constants.
    BatchedAttention {
        policy: radix_types::BuiltinAttentionPolicy,
        kv_heads: i64,
        q_per_kv: i64,
        seq: i64,
        head_dim: i64,
        hidden: i64,
    },
    /// Elementwise lifted comparisons (`≺ ≻ ≼ ≽ ≅ ≇` with at least one
    /// tensor operand): each yields a `tensor<bivalens>` mask of the tensor
    /// operand's shape, a scalar peer broadcast. Operands keep source order
    /// (a scalar on the left is not the scalar on the right). A mask feeds
    /// [`AirTensorOp::Select`] and is a gradient barrier: it never receives
    /// a cotangent and its operands receive none through it.
    Lt,
    Gt,
    LtEq,
    GtEq,
    /// Per-lane numeric equality (`≅`). Whole-value equality (`≡`) is a
    /// scalar `AirBinOp::Eq`, never this node.
    Eq,
    /// Per-lane numeric inequality (`≇`).
    NotEq,
    /// Elementwise boolean conjunction (`et`) over `tensor<bivalens>`
    /// operands, a scalar peer broadcast; both operands are evaluated.
    And,
    /// Elementwise boolean disjunction (`aut`); both operands are evaluated.
    Or,
    /// Elementwise boolean negation (`non`) over a `tensor<bivalens>`.
    Not,
    /// Elementwise select (`mask ✓ a ✗ b`): `a` where the mask is true,
    /// `b` elsewhere. Canonical args `[mask, then_value, else_value]`, all
    /// three evaluated; a scalar branch broadcasts, so `a`/`b` may be a
    /// tensor of the mask's shape or a scalar. The mask operand receives no
    /// cotangent, and branch cotangents select the upstream cotangent (or a
    /// broadcast sum of it) rather than multiplying by the mask.
    Select,
    /// First-axis gather: `table[V,D]` + `ids[T]` → `[T,D]` with
    /// `out[t] = table[ids[t]]`. Repeated/out-of-order ids are preserved.
    /// Ids must be non-negative integers `< V`; out-of-range/negative ids fail
    /// closed in [`validate_gather_contract`], never a silent clamp. The ids
    /// vector is the trailing operand. Shape-transforming (not
    /// `TensorGet`/`TensorSlice`).
    Gather,
    /// Compiler-generated indexed accumulation into an implicit zero table.
    /// Canonical args are `[ids[T], updates[T,D]]`; the binding type supplies
    /// the statically proven destination shape `[V,D]`. AIR-only in v1.
    ScatterAdd,
    /// Compiler-generated indexed gather on an explicit static axis
    /// `src.gather(axis k, ids)` with rank-one `i32`/`u32` ids:
    /// canonical args `[source, ids]`, result shape = source with
    /// `dims[k] = ids.len()`. The contract is checked by
    /// [`validate_indexed_axis_contract`]. The zero-destination VJP
    /// companion is [`AirTensorOp::IndexedScatter`] with
    /// [`IndexedScatterPolicy::Sum`] on the same axis. AIR-only: the MIR
    /// bridge refuses it until its dispatch exists.
    IndexedGather {
        axis: u32,
    },
    /// Compiler-generated indexed scatter on an explicit static axis with an
    /// explicit policy and destination
    /// (`dst.scatter<via sum>(axis k, ids, src)` primal / gather VJP):
    /// canonical args `[destination, ids[T], updates]`, result shape = destination shape
    /// `[.., count@k, ..]`. `Overwrite` is the primal overwrite contract;
    /// the VJP for gather is `Sum`. Checked by
    /// [`validate_indexed_scatter_contract`]. AIR-only: the MIR bridge
    /// refuses it until its dispatch exists.
    IndexedScatter {
        axis: u32,
        policy: IndexedScatterPolicy,
    },
    /// Serial-combine scan (`cumulata`): canonical args `[x, init]` with
    /// rank-1 `x` and scalar `init`; `acc₀ = init`, `accᵢ = combine(accᵢ₋₁,
    /// xᵢ)`, `yᵢ = accᵢ` (result shape = `x`'s shape). `combine` is the
    /// `DefId` of the two-argument AIR-lane combine — a named Tier-A function
    /// or an ARC-4 lifted capture-free closure. Evaluation order across
    /// elements is unspecified (same standing note as the sum reduction
    /// order); the serial prefix-combine sequence is the contract.
    /// `DefId(0)` is the pre-finalizer seed and fails closed in
    /// `reverse_ad::validate`.
    Scan {
        combine: DefId,
    },
    /// Stop-gradient. Forward: the operand's value, type and shape, unchanged. Reverse
    /// mode: the operand receives a zero cotangent, and a subgraph reachable only through
    /// a `Detach` operand needs no reverse rule of its own.
    Detach,
}

pub const TENSOR_ADDITA: &str = "addita";
/// Bounded bias-broadcast add (rank extension). Lowers to
/// `AirTensorOp::Add` with the rank-extension shape pair (`[B,D]` + `[D]`);
/// [`validate_addita_bias_contract`] checks the pair at HIR→AIR construction,
/// and the cotangent reduction owns the backward.
pub const TENSOR_ADDITA_BIAS: &str = "addita_bias";
pub const TENSOR_SUBTRAHE: &str = "subtracta";
pub const TENSOR_MULTIPLICA: &str = "multiplicata";
pub const TENSOR_DIVISIO: &str = "divisa";
pub const TENSOR_NEGA: &str = "nega";
/// Elementwise absolute value; the ruled forward-only quantization math admitted in AIR.
pub const TENSOR_ABS: &str = "abs";
pub const TENSOR_ROUND: &str = "round";
pub const TENSOR_SUMMA: &str = "summa";
pub const TENSOR_MEDIA: &str = "mean";
pub const TENSOR_MAXIMA: &str = "maxima";
pub const TENSOR_MINIMA: &str = "minima";
pub const TENSOR_MATMUL: &str = "matmul";
pub const TENSOR_TRANSPONE: &str = "transpose";
pub const TENSOR_REPLE: &str = "reple";
pub const TENSOR_EXPAND: &str = radix_intrinsics::IntrinsicId::Expanded.canonical_key();
pub const TENSOR_FORMA: &str = "reshape";
pub const TENSOR_EXPONENTIA: &str = "exp";
pub const TENSOR_LOGARITHMUS: &str = "ln";
pub const TENSOR_ACTIVATIO_RELU: &str = "relu";
pub const TENSOR_RADIX: &str = "sqrt";
pub const TENSOR_GELU: &str = "gelu";
pub const TENSOR_TANGENS_HYPERBOLICUS: &str = "tanh";
pub const TENSOR_ACTIVATIO_SOFTMAX: &str = "softmax";
pub const TENSOR_LAMINATIO: &str = "layer_norm";
pub const TENSOR_SUMMA_AXIS: &str = "summa_axis";
pub const TENSOR_CRUX_ENTROPIA: &str = "cross_entropy";
pub const TENSOR_RMS_NORM: &str = "rms_norm";
pub const TENSOR_ROPE_NORM: &str = "rope";
/// Ruled source method `.attention` (same spelling in both locales).
pub const TENSOR_ATTENTION: &str = "attention";
pub const TENSOR_GATHER: &str = "gather";
pub const TENSOR_SCATTER_ADD: &str = "scatter_add";
/// Compiler-generated static-axis indexed gather (`src.gather(axis k, ids)`).
pub const TENSOR_INDEXED_GATHER: &str = "indexed_gather";
/// Compiler-generated static-axis indexed scatter with an explicit policy
/// and an explicit destination.
pub const TENSOR_INDEXED_SCATTER: &str = "indexed_scatter";
pub const TENSOR_CUMULATA: &str = "cumulata";
/// Lifted mask/select family. These names mirror the MIR `TensorLift`
/// operators 1:1: the source spellings are glyph operators and the `✓ ✗`
/// conditional, never method calls, so `from_method_name` deliberately
/// admits none of them (same posture as `scatter_add`).
pub const TENSOR_LIFT_LT: &str = "lt";
pub const TENSOR_LIFT_GT: &str = "gt";
pub const TENSOR_LIFT_LT_EQ: &str = "lt_eq";
pub const TENSOR_LIFT_GT_EQ: &str = "gt_eq";
pub const TENSOR_LIFT_EQ: &str = "eq";
pub const TENSOR_LIFT_NOT_EQ: &str = "not_eq";
pub const TENSOR_LIFT_AND: &str = "and";
pub const TENSOR_LIFT_OR: &str = "or";
pub const TENSOR_LIFT_NOT: &str = "not";
pub const TENSOR_LIFT_SELECT: &str = "select";
/// Stop-gradient `.detach()`: forward identity, zero cotangent in reverse mode.
pub const TENSOR_DETACH: &str = "detach";

impl AirTensorOp {
    #[must_use]
    pub fn from_method_name(name: &str) -> Option<Self> {
        match name {
            // Rank-extension add. Lowers to the same target-neutral Add node;
            // `method_name` stays `addita` because the shape pair is the
            // carried fact, never a distinct node or a name-derived distinction.
            TENSOR_ADDITA | TENSOR_ADDITA_BIAS => Some(Self::Add),
            TENSOR_SUBTRAHE => Some(Self::Sub),
            TENSOR_MULTIPLICA => Some(Self::Mul),
            TENSOR_DIVISIO => Some(Self::Div),
            TENSOR_NEGA => Some(Self::Neg),
            TENSOR_ABS => Some(Self::Abs),
            TENSOR_ROUND => Some(Self::Round),
            TENSOR_SUMMA => Some(Self::Sum),
            TENSOR_MEDIA => Some(Self::Mean),
            TENSOR_MAXIMA => Some(Self::Max),
            TENSOR_MINIMA => Some(Self::Min),
            TENSOR_MATMUL => Some(Self::MatMul),
            TENSOR_TRANSPONE => Some(Self::Transpose),
            TENSOR_REPLE => Some(Self::Fill),
            TENSOR_EXPAND => Some(Self::Expand),
            TENSOR_FORMA => Some(Self::Reshape),
            TENSOR_EXPONENTIA => Some(Self::Exp),
            TENSOR_LOGARITHMUS => Some(Self::Log),
            TENSOR_ACTIVATIO_RELU => Some(Self::Relu),
            TENSOR_RADIX => Some(Self::Sqrt),
            TENSOR_GELU => Some(Self::Gelu),
            TENSOR_TANGENS_HYPERBOLICUS => Some(Self::Tanh),
            TENSOR_ACTIVATIO_SOFTMAX => Some(Self::Softmax),
            TENSOR_LAMINATIO => Some(Self::LayerNorm {
                axis: 0,
                epsilon_bits: 1e-5_f64.to_bits(),
                has_gamma: false,
                has_beta: false,
            }),
            TENSOR_SUMMA_AXIS => Some(Self::SumAxis { axis: 0 }),
            TENSOR_CRUX_ENTROPIA => Some(Self::CrossEntropy),
            // Seeds are overwritten by the call-site finalizers
            // by the call-site contract finalizers. Unresolved contracts fail
            // closed rather than emitting a seed as a completed operation.
            TENSOR_RMS_NORM => Some(Self::RmsNorm {
                axis: 0,
                epsilon_bits: Some(1e-5_f64.to_bits()),
            }),
            TENSOR_ROPE_NORM => Some(Self::Rope { pos: 0, dim: 0 }),
            TENSOR_DETACH => Some(Self::Detach),
            TENSOR_ATTENTION => Some(Self::BatchedAttention {
                policy: radix_types::BuiltinAttentionPolicy::Full,
                kv_heads: 0,
                q_per_kv: 0,
                seq: 0,
                head_dim: 0,
                hidden: 0,
            }),
            TENSOR_GATHER => Some(Self::Gather),
            // `indexed_gather`/`indexed_scatter` are compiler-generated and
            // intentionally absent: source code cannot manufacture an
            // AIR-only static-axis indexed node (same posture as
            // `scatter_add`).
            // The lifted mask/select family is intentionally absent here:
            // its source spellings are glyph operators and the `✓ ✗`
            // conditional, constructed at the HIR→AIR binary/unary/`si`
            // sites, never a method call.
            // `scatter_add` is compiler-generated and intentionally absent:
            // source code cannot manufacture an AIR-only reverse node.
            // `cumulata` is intentionally absent here: the op carries the
            // combine DefId, which a method name cannot supply. The node is
            // constructed at the HIR→AIR call site (named Tier-A combine or
            // ARC-4 lift) and fails closed in `reverse_ad::validate` when
            // the combine is unknown.
            _ => None,
        }
    }

    #[must_use]
    pub fn method_name(self) -> &'static str {
        match self {
            Self::Add => TENSOR_ADDITA,
            Self::Sub => TENSOR_SUBTRAHE,
            Self::Mul => TENSOR_MULTIPLICA,
            Self::Div => TENSOR_DIVISIO,
            Self::Neg => TENSOR_NEGA,
            Self::Abs => TENSOR_ABS,
            Self::Round => TENSOR_ROUND,
            Self::Sum => TENSOR_SUMMA,
            Self::Mean => TENSOR_MEDIA,
            Self::Max => TENSOR_MAXIMA,
            Self::Min => TENSOR_MINIMA,
            Self::MatMul => TENSOR_MATMUL,
            Self::Transpose => TENSOR_TRANSPONE,
            Self::Permute(_) => "permute",
            Self::Concat { .. } => "concat",
            Self::SliceAxis { .. } => "slice_axis",
            Self::Fill => TENSOR_REPLE,
            Self::Expand => TENSOR_EXPAND,
            Self::Reshape => TENSOR_FORMA,
            Self::Cast => "shaped_cast",
            Self::Exp => TENSOR_EXPONENTIA,
            Self::Log => TENSOR_LOGARITHMUS,
            Self::Relu => TENSOR_ACTIVATIO_RELU,
            Self::Sqrt => TENSOR_RADIX,
            Self::Gelu => TENSOR_GELU,
            Self::Tanh => TENSOR_TANGENS_HYPERBOLICUS,
            Self::Softmax => TENSOR_ACTIVATIO_SOFTMAX,
            Self::LogSumExp { .. } => "logsumexp",
            Self::LogSumExpVjp { .. } => "logsumexp_vjp",
            Self::LayerNorm { .. } => TENSOR_LAMINATIO,
            Self::SumAxis { .. } => TENSOR_SUMMA_AXIS,
            Self::CrossEntropy | Self::CrossEntropyInteger => TENSOR_CRUX_ENTROPIA,
            Self::CrossEntropyIntegerVjp => "cross_entropy_integer_vjp",
            Self::RmsNorm { .. } => TENSOR_RMS_NORM,
            Self::Rope { .. } => TENSOR_ROPE_NORM,
            Self::BatchedAttention { .. } => TENSOR_ATTENTION,
            Self::Gather => TENSOR_GATHER,
            Self::ScatterAdd => TENSOR_SCATTER_ADD,
            Self::IndexedGather { .. } => TENSOR_INDEXED_GATHER,
            Self::IndexedScatter { .. } => TENSOR_INDEXED_SCATTER,
            Self::Scan { .. } => TENSOR_CUMULATA,
            Self::Lt => TENSOR_LIFT_LT,
            Self::Gt => TENSOR_LIFT_GT,
            Self::LtEq => TENSOR_LIFT_LT_EQ,
            Self::GtEq => TENSOR_LIFT_GT_EQ,
            Self::Eq => TENSOR_LIFT_EQ,
            Self::NotEq => TENSOR_LIFT_NOT_EQ,
            Self::And => TENSOR_LIFT_AND,
            Self::Or => TENSOR_LIFT_OR,
            Self::Not => TENSOR_LIFT_NOT,
            Self::Select => TENSOR_LIFT_SELECT,
            Self::Detach => TENSOR_DETACH,
        }
    }

    /// `true` for the elementwise lifted mask family: comparisons, boolean
    /// logic and select. They lower to MIR `TensorLift` operators (source
    /// operand order, scalar peers broadcast), not the shaped collection ops
    /// the arithmetic family uses, and their VJPs are the selected-zero
    /// select rules and the mask gradient barrier.
    #[must_use]
    pub fn is_lifted_mask_op(self) -> bool {
        matches!(
            self,
            Self::Lt
                | Self::Gt
                | Self::LtEq
                | Self::GtEq
                | Self::Eq
                | Self::NotEq
                | Self::And
                | Self::Or
                | Self::Not
                | Self::Select
        )
    }
}

// ---------------------------------------------------------------------------
// Call-site contract finalizers
// ---------------------------------------------------------------------------

/// Finalize the explicit `LayerNorm` contract from the actual call-site method
/// arguments (receiver excluded) at the HIR→AIR construction site.
///
/// Value-based and `None`-aware: `has_gamma`/`has_beta` derive from whether the
/// third/fourth method args are present and are not `None` (`AirExpr::Unit`);
/// `axis`/`epsilon` must resolve to literals in `bindings`. The `None`/axis/
/// epsilon placeholders are not carried into the returned canonical affine args
/// `[gamma?, beta?]` — the canonical AIR tensor-op layout is `[x, gamma?, beta?]`.
///
/// `from_method_name` stays name-only (it cannot see the call site); the fill
/// lives here because this is where the argument list is visible.
///
/// # Errors
///
/// Returns `Err` describing the unresolvable argument when `axis` or `epsilon`
/// is not a literal (fail-closed — never silently keep the seed `0`/`1e-5`).
pub fn finalize_layernorm_contract(
    bindings: &[AirBinding],
    seed: AirTensorOp,
    method_args: &[AirValueId],
) -> Result<(AirTensorOp, Vec<AirValueId>), String> {
    let AirTensorOp::LayerNorm {
        axis: seed_axis,
        epsilon_bits: seed_epsilon_bits,
        ..
    } = seed
    else {
        return Ok((seed, method_args.to_vec()));
    };
    let axis = match method_args.first() {
        Some(axis_id) => resolve_binding_int(bindings, *axis_id).ok_or_else(|| {
            "axis must be an integer literal (fail-closed; no silent default)".to_owned()
        })?,
        None => seed_axis,
    };
    let epsilon_bits = match method_args.get(1) {
        Some(eps_id) => {
            let epsilon = resolve_binding_float(bindings, *eps_id).ok_or_else(|| {
                "epsilon must be a float literal (fail-closed; no silent default)".to_owned()
            })?;
            // The literal's own bits: the AIR node does not know the program's
            // precision, and the kernel plan rounds the epsilon once, to it.
            epsilon.to_bits()
        }
        None => seed_epsilon_bits,
    };
    let has_gamma = method_args
        .get(2)
        .is_some_and(|id| !is_unit_binding(bindings, *id));
    let has_beta = method_args
        .get(3)
        .is_some_and(|id| !is_unit_binding(bindings, *id));
    let mut affine_args = Vec::new();
    if has_gamma {
        affine_args.push(method_args[2]);
    }
    if has_beta {
        affine_args.push(method_args[3]);
    }
    Ok((
        AirTensorOp::LayerNorm {
            axis,
            epsilon_bits,
            has_gamma,
            has_beta,
        },
        affine_args,
    ))
}

/// Construct an indexed gather from its method arguments, excluding the receiver.
///
/// # Errors
/// Refuses an incorrect arity or an axis that is not a nonnegative u32 literal.
pub fn finalize_indexed_gather_contract(
    bindings: &[AirBinding],
    method_args: &[AirValueId],
) -> Result<(AirTensorOp, Vec<AirValueId>), String> {
    let [axis, ids] = method_args else {
        return Err("indexed gather requires axis and ids".to_owned());
    };
    let axis = resolve_indexed_axis(bindings, *axis)?;
    Ok((AirTensorOp::IndexedGather { axis }, vec![*ids]))
}

/// Construct an indexed scatter from its method arguments and canonical policy.
/// Omission of a policy represents overwrite.
///
/// # Errors
/// Refuses an incorrect arity, a nonliteral or invalid axis, or an unknown policy.
pub fn finalize_indexed_scatter_contract(
    bindings: &[AirBinding],
    method_args: &[AirValueId],
    policy: Option<&str>,
) -> Result<(AirTensorOp, Vec<AirValueId>), String> {
    let [axis, ids, updates] = method_args else {
        return Err("indexed scatter requires axis, ids and updates".to_owned());
    };
    let axis = resolve_indexed_axis(bindings, *axis)?;
    let policy = match policy {
        None => IndexedScatterPolicy::Overwrite,
        Some(word) => IndexedScatterPolicy::from_canonical_word(word)
            .ok_or_else(|| "invalid indexed scatter policy".to_owned())?,
    };
    Ok((
        AirTensorOp::IndexedScatter { axis, policy },
        vec![*ids, *updates],
    ))
}

fn resolve_indexed_axis(bindings: &[AirBinding], value: AirValueId) -> Result<u32, String> {
    resolve_binding_int(bindings, value)
        .and_then(|axis| u32::try_from(axis).ok())
        .ok_or_else(|| "indexed axis must be a nonnegative u32 integer literal".to_owned())
}

fn resolve_binding_int(bindings: &[AirBinding], value: AirValueId) -> Option<i64> {
    bindings
        .iter()
        .find(|b| b.value == value)
        .and_then(|b| match b.expr {
            AirExpr::Literal(AirLiteral::Int(i)) => Some(i),
            _ => None,
        })
}

fn resolve_binding_float(bindings: &[AirBinding], value: AirValueId) -> Option<f64> {
    bindings
        .iter()
        .find(|b| b.value == value)
        .and_then(|b| match b.expr {
            AirExpr::Literal(AirLiteral::Float(f)) => Some(f),
            _ => None,
        })
}

fn is_unit_binding(bindings: &[AirBinding], value: AirValueId) -> bool {
    bindings
        .iter()
        .find(|b| b.value == value)
        .is_some_and(|b| b.expr == AirExpr::Unit)
}

/// Finalize the explicit `RmsNorm` contract from the call-site method
/// arguments (receiver excluded) at the HIR→AIR construction site.
///
/// The source spelling is `tensor.rms_norm(axis, epsilon, gamma)`; the
/// canonical AIR op layout is `[x, gamma]` when epsilon is a literal and
/// `[x, epsilon, gamma]` when epsilon is a kernel parameter. The axis and a
/// literal epsilon are carried in the node payload (mirroring `LayerNorm`,
/// but gamma is the mandatory affine peer — there is no beta). A nonliteral
/// epsilon stays an explicit operand; it never silently uses the seed value.
///
/// # Errors
///
/// Returns `Err` describing the unresolvable argument when `axis` is not a
/// literal or the epsilon operand is absent.
pub fn finalize_rms_norm_contract(
    bindings: &[AirBinding],
    seed: AirTensorOp,
    method_args: &[AirValueId],
) -> Result<(AirTensorOp, Vec<AirValueId>), String> {
    let AirTensorOp::RmsNorm {
        axis: seed_axis,
        epsilon_bits: seed_epsilon_bits,
        ..
    } = seed
    else {
        return Ok((seed, method_args.to_vec()));
    };
    let axis = match method_args.first() {
        Some(axis_id) => resolve_binding_int(bindings, *axis_id).ok_or_else(|| {
            "axis must be an integer literal (fail-closed; no silent default)".to_owned()
        })?,
        None => seed_axis,
    };
    let epsilon_bits = match method_args.get(1) {
        Some(eps_id) => {
            // The literal's own bits; the kernel plan rounds it once, to the
            // program's precision.
            resolve_binding_float(bindings, *eps_id).map(f64::to_bits)
        }
        None => seed_epsilon_bits,
    };
    if method_args.get(1).is_some_and(|id| {
        resolve_binding_float(bindings, *id).is_none()
            && !bindings.iter().any(|binding| binding.value == *id)
    }) {
        return Err("epsilon operand is not bound".to_owned());
    }
    // Canonical AIR args retain a dynamic epsilon; literal epsilon is
    // specialized into the node payload and removed from the operand list.
    let mut rest = method_args.to_vec();
    let removed = if epsilon_bits.is_some() { 2 } else { 1 };
    rest.drain(0..removed.min(rest.len()));
    Ok((AirTensorOp::RmsNorm { axis, epsilon_bits }, rest))
}

/// Finalize the explicit `Rope` contract from the call-site method arguments
/// (receiver excluded) at the HIR→AIR construction site.
///
/// The source spelling is `tensor.rope<dim>(pos, rope_table)`; the canonical AIR op
/// layout is `[x, rope_table]` with `pos`/`dim` carried in the node payload (both are
/// trailing const operands in the MIR args). `pos` must resolve to an integer
/// literal in `bindings`, while `dim` is supplied by the already-concrete
/// generic instance. The caller-provided table remains an explicit data operand.
///
/// # Errors
///
/// Returns `Err` describing the unresolvable argument when `pos` or the
/// specialized `dim` is not concrete.
pub fn finalize_rope_norm_contract(
    bindings: &[AirBinding],
    seed: AirTensorOp,
    method_args: &[AirValueId],
    generic_dim: Option<i64>,
) -> Result<(AirTensorOp, Vec<AirValueId>), String> {
    let AirTensorOp::Rope { pos: seed_pos, .. } = seed else {
        return Ok((seed, method_args.to_vec()));
    };
    if method_args.len() != 2 {
        return Err("rope_norm requires a position and an explicit rope table argument".to_owned());
    }
    let pos = match method_args.first() {
        Some(pos_id) => resolve_binding_int(bindings, *pos_id).ok_or_else(|| {
            "pos must be an integer literal (fail-closed; no silent default)".to_owned()
        })?,
        None => seed_pos,
    };
    let dim = generic_dim.ok_or_else(|| {
        "dim must be a concrete generic instance value (fail-closed; no silent default)".to_owned()
    })?;
    // Canonical AIR args: [x, rope_table]; the pos/dim consts are not
    // carried as values, but the table remains explicit.
    Ok((AirTensorOp::Rope { pos, dim }, vec![method_args[1]]))
}

/// Resolve a specialized attention policy argument carried as a type ID.
///
/// An omitted argument means `Full`. Marked concrete policy words are accepted;
/// unmarked, symbolic, unknown, or multiple arguments return `None` rather than
/// silently selecting a policy. This only decodes the policy: the AIR-to-MIR
/// bridge must still refuse `Full` until its kernel exists.
#[must_use]
pub fn concrete_attention_policy(
    generic_args: &[TypeId],
    types: &TypeTable,
    interner: &radix_lexer::Interner,
) -> Option<radix_types::BuiltinAttentionPolicy> {
    match generic_args {
        [] => Some(radix_types::BuiltinAttentionPolicy::Full),
        [id] => match types.get(*id) {
            Type::Param(symbol) => radix_types::parse_explicit_policy(interner.resolve(*symbol))
                .and_then(radix_types::BuiltinAttentionPolicy::from_name),
            _ => None,
        },
        _ => None,
    }
}

/// Construct the uncached fused attention payload from static operand shapes.
///
/// The call site supplies the concrete policy and routes refusals through lowering. The
/// existing AIR payload carries only one sequence axis, so it cannot encode
/// unequal query and key lengths.
///
/// # Errors
/// Returns `attention_shape_unsupported` for unresolved or incompatible shapes,
/// zero extents, or axes that cannot be represented by the MIR constants.
pub fn finalize_batched_attention_contract(
    types: &TypeTable,
    operand_types: [TypeId; 3],
    args: [AirValueId; 4],
    policy: radix_types::BuiltinAttentionPolicy,
) -> Result<(AirTensorOp, Vec<AirValueId>), &'static str> {
    let [kv_heads, q_per_kv, seq, head_dim, hidden] =
        radix_types::attention::attention_axes(types, operand_types)?;
    Ok((
        AirTensorOp::BatchedAttention {
            policy,
            kv_heads,
            q_per_kv,
            seq,
            head_dim,
            hidden,
        },
        args.to_vec(),
    ))
}

/// Resolve a bound AIR value to a literal list of integers,
/// following `Copy` chains. Returns `None` when the value is not a fully
/// literal integer array — the fail-closed signal for the static gather
/// contract.
#[must_use]
pub fn resolve_binding_int_list(bindings: &[AirBinding], value: AirValueId) -> Option<Vec<i64>> {
    let binding = bindings.iter().find(|b| b.value == value)?;
    match &binding.expr {
        AirExpr::Copy(src) => resolve_binding_int_list(bindings, *src),
        AirExpr::Array(elements) => {
            let mut out = Vec::with_capacity(elements.len());
            for element in elements {
                out.push(resolve_binding_int_value(bindings, *element)?);
            }
            Some(out)
        }
        _ => None,
    }
}

/// Resolve a bound AIR value to a literal integer, following `Copy` chains
/// and integer negation (a negative literal `-1` lowers as `Unary(Neg, 1)`).
/// Returns `None` when the value is not an integer literal (the fail-closed
/// signal for the static gather id-list contract).
#[must_use]
fn resolve_binding_int_value(bindings: &[AirBinding], value: AirValueId) -> Option<i64> {
    let binding = bindings.iter().find(|b| b.value == value)?;
    match &binding.expr {
        AirExpr::Copy(src) => resolve_binding_int_value(bindings, *src),
        AirExpr::Literal(AirLiteral::Int(i)) => Some(*i),
        AirExpr::Unary {
            op: AirUnOp::Neg,
            operand,
        } => resolve_binding_int_value(bindings, *operand).and_then(i64::checked_neg),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Construction-site validation
// ---------------------------------------------------------------------------

/// Validate the explicit `rms_norm` contract at the HIR→AIR construction
/// site: the axis must be in range for the receiver rank, and the gamma
/// operand must be a rank-1 tensor whose width equals the receiver's axis
/// extent (gamma width equals the normalized axis). Any other pair fails
/// closed.
///
/// Fails closed when the shapes are not statically known — the contract is a
/// static one; a pair whose gamma-width/axis relationship cannot be proven is
/// not admitted.
///
/// # Errors
///
/// Returns a typed diagnostic describing the violated contract.
pub fn validate_rms_norm_contract(
    receiver_ty: TypeId,
    gamma_ty: TypeId,
    axis: i64,
    types: &TypeTable,
) -> Result<(), String> {
    let receiver_dims = static_tensor_dims(receiver_ty, types)
        .ok_or_else(|| "rms_norm requires statically known receiver shapes".to_owned())?;
    let axis_index = match usize::try_from(axis) {
        Ok(index) if index < receiver_dims.len() => index,
        _ => {
            return Err(format!(
                "rms_norm axis {axis} is out of range for receiver rank {} (receiver dims {receiver_dims:?})",
                receiver_dims.len()
            ));
        }
    };
    let axis_extent = receiver_dims[axis_index];
    let gamma_dims = static_tensor_dims(gamma_ty, types)
        .ok_or_else(|| "rms_norm requires statically known gamma shapes".to_owned())?;
    if gamma_dims.len() != 1 {
        return Err(format!(
            "rms_norm gamma must be rank 1 (width along the axis), got gamma dims {gamma_dims:?}"
        ));
    }
    if gamma_dims[0] != axis_extent {
        return Err(format!(
            "rms_norm gamma width {} must equal the axis {} extent {axis_extent} (receiver dims {receiver_dims:?}, gamma dims {gamma_dims:?})",
            gamma_dims[0], axis
        ));
    }
    Ok(())
}

/// Validate the explicit `rope_norm` contract at the HIR→AIR
/// construction site: `dim` must be even and no larger than the last-axis
/// extent (elements beyond `dim` on the last axis are preserved unrotated),
/// and the caller-provided table must have the interleaved
/// `[rows, dim/2, 3]` shape.
/// Any other value fails closed.
///
/// Fails closed when the receiver shape is not statically known.
///
/// # Errors
///
/// Returns a typed diagnostic describing the violated contract.
pub fn validate_rope_norm_contract(
    receiver_ty: TypeId,
    table_ty: TypeId,
    dim: i64,
    types: &TypeTable,
) -> Result<(), String> {
    let receiver_dims = static_tensor_dims(receiver_ty, types)
        .ok_or_else(|| "rope_norm requires statically known receiver shapes".to_owned())?;
    let last_axis_extent = receiver_dims
        .last()
        .copied()
        .ok_or_else(|| "rope_norm requires a rank-1 or higher receiver".to_owned())?;
    if dim <= 0 {
        return Err(format!(
            "rope_norm dim {dim} must be positive (receiver dims {receiver_dims:?})"
        ));
    }
    if dim % 2 != 0 {
        return Err(format!(
            "rope_norm dim {dim} must be even (consecutive-pair rotation; receiver dims {receiver_dims:?})"
        ));
    }
    if u64::try_from(dim).map_or(true, |d| d > last_axis_extent) {
        return Err(format!(
            "rope_norm dim {dim} exceeds the last-axis extent {last_axis_extent} (receiver dims {receiver_dims:?})"
        ));
    }
    let table_dims = static_tensor_dims(table_ty, types)
        .ok_or_else(|| "rope_norm requires statically known rope table shapes".to_owned())?;
    let expected_rows = receiver_dims[..receiver_dims.len() - 1]
        .iter()
        .copied()
        .product::<u64>();
    let expected = [expected_rows, dim.unsigned_abs() / 2, 3];
    if table_dims.as_slice() != expected {
        return Err(format!(
            "rope_norm table must have interleaved [rows, dim/2, 3] shape {expected:?}, got {table_dims:?}"
        ));
    }
    Ok(())
}

/// Validate the explicit `gather` contract at the HIR→AIR construction
/// site: the receiver's first-axis extent `V` must be statically known and
/// every id must be a non-negative integer `< V`. Any out-of-range or
/// negative id fails closed (no silent clamping).
///
/// # Errors
///
/// Returns a typed diagnostic describing the violated contract.
pub fn validate_gather_contract(
    receiver_ty: TypeId,
    ids: &[i64],
    types: &TypeTable,
) -> Result<(), String> {
    let receiver_dims = static_tensor_dims(receiver_ty, types)
        .ok_or_else(|| "gather requires statically known receiver shapes".to_owned())?;
    let Some(&first_extent) = receiver_dims.first() else {
        return Err(format!(
            "gather requires a rank-1 or higher table receiver (receiver dims {receiver_dims:?})"
        ));
    };
    for (index, id) in ids.iter().copied().enumerate() {
        if id < 0 {
            return Err(format!(
                "gather id at index {index} is negative ({id}); ids must be non-negative integers below the first-axis extent {first_extent}"
            ));
        }
        if u64::try_from(id).map_or(true, |id_u| id_u >= first_extent) {
            return Err(format!(
                "gather id at index {index} ({id}) is out of range: must be < first-axis extent {first_extent} (receiver dims {receiver_dims:?})"
            ));
        }
    }
    Ok(())
}

/// Validate the rank-2 tensor contract shared by compiler-generated Gather
/// and `ScatterAdd` nodes. The ID operand is a literal integer array and the
/// tensor shapes are fully static; unresolved shapes, wrong ranks, mismatched
/// widths, and non-integer ID carriers fail closed.
///
/// This is deliberately separate from [`validate_gather_contract`], which is
/// the source-call construction check and does not need the result type.
///
/// # Errors
///
/// Returns a diagnostic naming the first contract fact that cannot be proven.
pub fn validate_gather_tensor_contract(
    table_ty: TypeId,
    ids_ty: TypeId,
    result_ty: TypeId,
    ids: &[i64],
    types: &TypeTable,
) -> Result<(), String> {
    let (table_elem, table_dims) = static_tensor_facts(table_ty, types)
        .ok_or_else(|| "gather requires a statically known tensor table".to_owned())?;
    let (result_elem, result_dims) = static_tensor_facts(result_ty, types)
        .ok_or_else(|| "gather requires a statically known tensor result".to_owned())?;
    validate_integer_id_array(ids_ty, types, "gather")?;
    if table_dims.len() != 2 {
        return Err(format!(
            "gather table must have rank 2 [V,D], got {table_dims:?}"
        ));
    }
    if result_dims.len() != 2 {
        return Err(format!(
            "gather result must have rank 2 [T,D], got {result_dims:?}"
        ));
    }
    if table_elem != result_elem {
        return Err(format!(
            "gather table/result element types differ (table {table_elem:?}, result {result_elem:?})"
        ));
    }
    let id_count =
        u64::try_from(ids.len()).map_err(|_| "gather ID count overflows u64".to_owned())?;
    if result_dims != [id_count, table_dims[1]] {
        return Err(format!(
            "gather result shape must be [T,D] = [{id_count}, {}], got {result_dims:?}",
            table_dims[1]
        ));
    }
    validate_gather_contract(table_ty, ids, types)
}

/// Validate a compiler-generated `ScatterAdd(ids, updates)` node. The
/// destination shape is the result binding type and starts from an implicit
/// zero table. IDs are structural literals, updates and destination are
/// rank-2 tensors, and both tensor widths/elements must agree.
///
/// # Errors
///
/// Returns a diagnostic naming the first contract fact that cannot be proven.
pub fn validate_scatter_add_contract(
    destination_ty: TypeId,
    ids_ty: TypeId,
    updates_ty: TypeId,
    ids: &[i64],
    types: &TypeTable,
) -> Result<(), String> {
    let (destination_elem, destination_dims) = static_tensor_facts(destination_ty, types)
        .ok_or_else(|| "scatter_add requires a statically known destination tensor".to_owned())?;
    let (updates_elem, updates_dims) = static_tensor_facts(updates_ty, types)
        .ok_or_else(|| "scatter_add requires a statically known updates tensor".to_owned())?;
    validate_integer_id_array(ids_ty, types, "scatter_add")?;
    if destination_dims.len() != 2 {
        return Err(format!(
            "scatter_add destination must have rank 2 [V,D], got {destination_dims:?}"
        ));
    }
    if updates_dims.len() != 2 {
        return Err(format!(
            "scatter_add updates must have rank 2 [T,D], got {updates_dims:?}"
        ));
    }
    if destination_elem != updates_elem {
        return Err(format!(
            "scatter_add destination/updates element types differ (destination {destination_elem:?}, updates {updates_elem:?})"
        ));
    }
    let id_count =
        u64::try_from(ids.len()).map_err(|_| "scatter_add ID count overflows u64".to_owned())?;
    if updates_dims != [id_count, destination_dims[1]] {
        return Err(format!(
            "scatter_add updates shape must be [T,D] = [{id_count}, {}], got {updates_dims:?}",
            destination_dims[1]
        ));
    }
    validate_gather_contract(destination_ty, ids, types)
        .map_err(|error| error.replacen("gather", "scatter_add", 1))
}

/// Reduction policy for an indexed scatter. Overwrite is distinct from sum:
/// repeated IDs must not silently turn an overwrite into an accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexedScatterPolicy {
    Overwrite,
    Sum,
    Product,
    Max,
    Min,
}

impl IndexedScatterPolicy {
    /// Resolve a canonical policy identity. Omission, not a policy word,
    /// represents overwrite. Callers must canonicalize localized words first.
    #[must_use]
    pub fn from_canonical_word(word: &str) -> Option<Self> {
        match radix_lexer::KeywordId::from_canonical_key(word) {
            Some(radix_lexer::KeywordId::Summa) => Some(Self::Sum),
            Some(radix_lexer::KeywordId::Factum) => Some(Self::Product),
            Some(radix_lexer::KeywordId::Maxima) => Some(Self::Max),
            Some(radix_lexer::KeywordId::Minima) => Some(Self::Min),
            _ => None,
        }
    }
}

/// Static type contract for an indexed gather. This is a building block and
/// does not itself admit or lower a new AIR operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedGatherContract {
    pub source: TypeId,
    pub ids: TypeId,
    pub result: TypeId,
    pub axis: usize,
}

impl IndexedGatherContract {
    /// Check the axis, ID storage and tensor shapes.
    ///
    /// # Errors
    /// Returns an error when the indexed tensor contract is invalid.
    pub fn validate(self, types: &TypeTable) -> Result<(), String> {
        validate_indexed_axis_contract(self.source, self.ids, self.result, self.axis, types)
    }
}

/// Static type contract for scatter with an explicit destination and policy.
/// This is not an executable AIR node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexedScatterContract {
    pub destination: TypeId,
    pub ids: TypeId,
    pub updates: TypeId,
    pub result: TypeId,
    pub axis: usize,
    pub policy: IndexedScatterPolicy,
}

impl IndexedScatterContract {
    /// Check the destination, updates, result, axis and ID storage.
    ///
    /// # Errors
    /// Returns an error when the indexed tensor contract is invalid.
    pub fn validate(self, types: &TypeTable) -> Result<(), String> {
        validate_indexed_scatter_contract(
            self.destination,
            self.ids,
            self.updates,
            self.result,
            self.axis,
            types,
        )
    }
}

/// Check the static shape and ID contract for an indexed operation on `axis`.
/// `source_ty` is the gather table or scatter destination; `indexed_ty` is
/// the gather result or scatter updates. This does not enable lowering.
///
/// # Errors
///
/// Returns an error if the axis, ID type, or tensor shapes do not agree.
pub fn validate_indexed_axis_contract(
    source_ty: TypeId,
    ids_ty: TypeId,
    indexed_ty: TypeId,
    axis: usize,
    types: &TypeTable,
) -> Result<(), String> {
    let (source_element, source_dims) = static_tensor_facts(source_ty, types)
        .ok_or_else(|| "indexed source must be a statically shaped tensor".to_owned())?;
    let (indexed_element, indexed_dims) = static_tensor_facts(indexed_ty, types)
        .ok_or_else(|| "indexed result must be a statically shaped tensor".to_owned())?;
    let (ids_element, ids_dims) = static_tensor_facts(ids_ty, types)
        .ok_or_else(|| "indexed ids must be a statically shaped tensor".to_owned())?;
    if !is_indexed_id_type(ids_element, types) {
        return Err("indexed ids must have i32 or u32 elements".to_owned());
    }
    let [count] = ids_dims.as_slice() else {
        return Err("indexed ids must have rank 1".to_owned());
    };
    let expected = indexed_axis_shape(&source_dims, *count, axis)
        .ok_or_else(|| "indexed axis is out of range".to_owned())?;
    if !types.equals(source_element, indexed_element) {
        return Err("indexed tensor element types differ".to_owned());
    }
    if indexed_dims != expected {
        return Err(format!(
            "indexed tensor shape must be {expected:?}, got {indexed_dims:?}"
        ));
    }
    Ok(())
}

/// Compute the shape of a gather result or scatter updates from the indexed
/// tensor shape and the number of IDs. Extents can be symbolic; an axis outside
/// the rank has no shape.
#[must_use]
pub fn indexed_axis_shape<T: Clone>(source_dims: &[T], id_count: T, axis: usize) -> Option<Vec<T>> {
    let mut shape = source_dims.to_vec();
    *shape.get_mut(axis)? = id_count;
    Some(shape)
}

/// Check an explicit scatter destination, updates, and result on a static axis.
/// The policy does not affect the shape contract. This validator does not
/// enable scatter lowering.
///
/// # Errors
///
/// Returns an error if any operand or the result violates the contract.
pub fn validate_indexed_scatter_contract(
    destination_ty: TypeId,
    ids_ty: TypeId,
    updates_ty: TypeId,
    result_ty: TypeId,
    axis: usize,
    types: &TypeTable,
) -> Result<(), String> {
    validate_indexed_axis_contract(destination_ty, ids_ty, updates_ty, axis, types)?;
    let (destination_element, destination_dims) = static_tensor_facts(destination_ty, types)
        .ok_or_else(|| "scatter destination must be a statically shaped tensor".to_owned())?;
    let (result_element, result_dims) = static_tensor_facts(result_ty, types)
        .ok_or_else(|| "scatter result must be a statically shaped tensor".to_owned())?;
    if !types.equals(destination_element, result_element) || destination_dims != result_dims {
        return Err("scatter result must match the destination type and shape".to_owned());
    }
    Ok(())
}

fn is_indexed_id_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32) => true,
        Type::Alias(_, target) => is_indexed_id_type(*target, types),
        _ => false,
    }
}

/// Validate a run-time `gather`/`scatter_add` ids operand: a statically
/// sized rank-one `tensor<u32, [n]>`. Returns the id count `n`.
///
/// This is the type-proven companion of [`validate_integer_id_array`]: it
/// proves the operand's shape and element type instead of its literal
/// values, so ids computed at run time are admitted on the AIR lane. The
/// literal-id path keeps its own validators and its compile-time range check.
///
/// # Errors
///
/// Returns a diagnostic naming the first contract fact that cannot be proven.
pub fn validate_runtime_ids_type(
    ids_ty: TypeId,
    types: &TypeTable,
    op: &str,
) -> Result<u64, String> {
    let (element, dims) = static_tensor_facts(ids_ty, types).ok_or_else(|| {
        format!(
            "{op} ids must be a statically sized tensor<u32, [n]> (unresolved shape fails closed)"
        )
    })?;
    if !is_u32_type(element, types) {
        return Err(format!(
            "{op} ids element type must be u32, got {element:?}"
        ));
    }
    let [count] = dims.as_slice() else {
        return Err(format!(
            "{op} ids must be a rank-1 tensor<u32, [n]>, got dims {dims:?}"
        ));
    };
    Ok(*count)
}

/// Validate a run-time-ids `gather`: rank-2 static table and result with the
/// same element type, and result shape `[n, D]` for a `tensor<u32, [n]>` ids
/// operand. ID values are unconstrained here; the runtime range check owns
/// out-of-range ids.
///
/// # Errors
///
/// Returns a diagnostic naming the first contract fact that cannot be proven.
pub fn validate_gather_runtime_contract(
    table_ty: TypeId,
    ids_ty: TypeId,
    result_ty: TypeId,
    types: &TypeTable,
) -> Result<(), String> {
    let (table_elem, table_dims) = static_tensor_facts(table_ty, types)
        .ok_or_else(|| "gather requires a statically known tensor table".to_owned())?;
    let (result_elem, result_dims) = static_tensor_facts(result_ty, types)
        .ok_or_else(|| "gather requires a statically known tensor result".to_owned())?;
    let id_count = validate_runtime_ids_type(ids_ty, types, "gather")?;
    if table_dims.len() != 2 {
        return Err(format!(
            "gather table must have rank 2 [V,D], got {table_dims:?}"
        ));
    }
    if result_dims.len() != 2 {
        return Err(format!(
            "gather result must have rank 2 [T,D], got {result_dims:?}"
        ));
    }
    if table_elem != result_elem {
        return Err(format!(
            "gather table/result element types differ (table {table_elem:?}, result {result_elem:?})"
        ));
    }
    if result_dims != [id_count, table_dims[1]] {
        return Err(format!(
            "gather result shape must be [T,D] = [{id_count}, {}], got {result_dims:?}",
            table_dims[1]
        ));
    }
    Ok(())
}

/// Validate a run-time-ids `scatter_add`: rank-2 static destination and
/// updates with the same element type, and updates shape `[n, D]` for a
/// `tensor<u32, [n]>` ids operand. Mirrors
/// [`validate_gather_runtime_contract`].
///
/// # Errors
///
/// Returns a diagnostic naming the first contract fact that cannot be proven.
pub fn validate_scatter_add_runtime_contract(
    destination_ty: TypeId,
    ids_ty: TypeId,
    updates_ty: TypeId,
    types: &TypeTable,
) -> Result<(), String> {
    let (destination_elem, destination_dims) = static_tensor_facts(destination_ty, types)
        .ok_or_else(|| "scatter_add requires a statically known destination tensor".to_owned())?;
    let (updates_elem, updates_dims) = static_tensor_facts(updates_ty, types)
        .ok_or_else(|| "scatter_add requires a statically known updates tensor".to_owned())?;
    let id_count = validate_runtime_ids_type(ids_ty, types, "scatter_add")?;
    if destination_dims.len() != 2 {
        return Err(format!(
            "scatter_add destination must have rank 2 [V,D], got {destination_dims:?}"
        ));
    }
    if updates_dims.len() != 2 {
        return Err(format!(
            "scatter_add updates must have rank 2 [T,D], got {updates_dims:?}"
        ));
    }
    if destination_elem != updates_elem {
        return Err(format!(
            "scatter_add destination/updates element types differ (destination {destination_elem:?}, updates {updates_elem:?})"
        ));
    }
    if updates_dims != [id_count, destination_dims[1]] {
        return Err(format!(
            "scatter_add updates shape must be [T,D] = [{id_count}, {}], got {updates_dims:?}",
            destination_dims[1]
        ));
    }
    Ok(())
}

fn is_u32_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::U32) => true,
        Type::Alias(_, target) => is_u32_type(*target, types),
        _ => false,
    }
}

fn validate_integer_id_array(ids_ty: TypeId, types: &TypeTable, op: &str) -> Result<(), String> {
    let is_integer_array = match types.get(ids_ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            is_integer_type(*element, types)
        }
        Type::Alias(_, target) => return validate_integer_id_array(*target, types, op),
        _ => false,
    };
    if is_integer_array {
        Ok(())
    } else {
        Err(format!(
            "{op} IDs must have a literal integer lista<signatus> array type"
        ))
    }
}

fn is_integer_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Primitive(primitive) => *primitive == radix_types::Primitive::Int,
        // Ruling 39(c): the unbounded `inf` is a heap integer AIR cannot
        // represent, so it is never an AIR integer.
        Type::SizedNumeric(primitive, width) => {
            *primitive == radix_types::Primitive::Int && !width.is_unbounded()
        }
        Type::Alias(_, target) => is_integer_type(*target, types),
        _ => false,
    }
}

fn static_tensor_facts(ty: TypeId, types: &TypeTable) -> Option<(TypeId, Vec<u64>)> {
    match types.get(ty) {
        Type::Tensor(element, shape) => Some((*element, static_index_dims(*shape, types)?)),
        Type::Alias(_, target) => static_tensor_facts(*target, types),
        _ => None,
    }
}

fn static_index_dims(shape: IndexId, types: &TypeTable) -> Option<Vec<u64>> {
    match types.get_index(shape) {
        IndexExpr::Literal(count) => Some(vec![*count]),
        IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| match types.get_index(*dim) {
                IndexExpr::Literal(count) => Some(*count),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Validate the explicit `addita_bias` rank-extension contract at the
/// HIR→AIR construction site: the receiver is the higher-rank operand
/// (`[B,D]`), the bias operand is exactly one rank lower and its dims equal
/// the receiver's trailing dims (`[D]`). Any other pair fails closed.
///
/// Fails closed when the shapes are not statically known (the contract is a
/// static one; a pair whose rank extension cannot be proven is not admitted).
///
/// # Errors
///
/// Returns a typed diagnostic describing the violated contract on any pair
/// that is not a provable rank-extension (the fact is carried, never
/// inferred from names or declarations).
pub fn validate_addita_bias_contract(
    receiver_ty: TypeId,
    bias_ty: TypeId,
    types: &TypeTable,
) -> Result<(), String> {
    let receiver_dims = static_tensor_dims(receiver_ty, types)
        .ok_or_else(|| "addita_bias requires statically known receiver shapes".to_owned())?;
    let bias_dims = static_tensor_dims(bias_ty, types)
        .ok_or_else(|| "addita_bias requires statically known bias shapes".to_owned())?;
    if receiver_dims.len() != bias_dims.len() + 1 {
        return Err(format!(
            "addita_bias requires the bias operand rank to be exactly one less than the receiver rank (receiver {receiver_dims:?}, bias {bias_dims:?})"
        ));
    }
    if bias_dims != receiver_dims[1..] {
        return Err(format!(
            "addita_bias requires the bias dims to equal the receiver trailing dims (receiver {receiver_dims:?}, bias {bias_dims:?})"
        ));
    }
    Ok(())
}

/// Validate the same-shape gate for the general `addita`: the general
/// elementwise add stays same-shape only (the rank-extension pair is the
/// explicit `addita_bias` contract, never a silent `addita` admission).
///
/// Shapes that are not statically known pass through (the runtime shape
/// check still applies at the runner); only a statically-known differing
/// pair fails closed here.
///
/// # Errors
///
/// Returns a typed diagnostic when both operand shapes are statically known
/// and differ.
pub fn validate_addita_same_shape(
    receiver_ty: TypeId,
    operand_ty: TypeId,
    types: &TypeTable,
) -> Result<(), String> {
    let (Some(receiver_dims), Some(operand_dims)) = (
        static_tensor_dims(receiver_ty, types),
        static_tensor_dims(operand_ty, types),
    ) else {
        return Ok(());
    };
    if receiver_dims != operand_dims {
        return Err(format!(
            "addita requires same-shape operands (receiver {receiver_dims:?}, operand {operand_dims:?}); use addita_bias for the rank-extension bias broadcast"
        ));
    }
    Ok(())
}

/// Axes stretched by an explicit AIR expansion, in source order. Never infer
/// inserted axes or assume an unresolved extent is a singleton.
#[must_use]
pub fn expansion_axes(source: TypeId, target: TypeId, types: &TypeTable) -> Option<Vec<usize>> {
    let (source_elem, source) = static_tensor_facts(types.peel_access_marker(source).1, types)?;
    let (target_elem, target) = static_tensor_facts(types.peel_access_marker(target).1, types)?;
    if !types.equals(source_elem, target_elem) || source.len() != target.len() {
        return None;
    }
    let mut axes = Vec::new();
    for (axis, (from, to)) in source.into_iter().zip(target).enumerate() {
        if from != to {
            if from != 1 {
                return None;
            }
            axes.push(axis);
        }
    }
    Some(axes)
}

/// The explicit shape operand must prove the same target as the typed result.
/// A result annotation alone cannot make a dynamic list safe to expand.
#[must_use]
pub fn valid_expansion(source: TypeId, target: TypeId, shape: &[i64], types: &TypeTable) -> bool {
    let Some(dims) = static_tensor_dims(types.peel_access_marker(target).1, types) else {
        return false;
    };
    shape.len() == dims.len()
        && shape
            .iter()
            .zip(dims)
            .all(|(&n, dim)| u64::try_from(n) == Ok(dim))
        && expansion_axes(source, target, types).is_some()
}

/// Static literal dims of a tensor type, or `None` when the shape is not a
/// statically-known literal/tuple of literals. The shape facts are already
/// computed by [`static_tensor_facts`]; this exposes only the dims.
fn static_tensor_dims(ty: TypeId, types: &TypeTable) -> Option<Vec<u64>> {
    static_tensor_facts(ty, types).map(|(_, dims)| dims)
}

#[cfg(test)]
#[path = "nodes_test.rs"]
mod tests;
