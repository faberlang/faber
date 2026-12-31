//! Target-neutral expression composition for elementwise device MIR.
//!
//! This module turns a single-block device slice and its matching [`MirValidationContext`] into an
//! [`ElementwisePlan`] or a typed [`ElementwiseBarrierError`]. The plan is a side structure: it
//! records local-based inputs/output, local and temporary coverage, literal shapes, source spans,
//! and a per-result-lane expression tree. It neither rewrites MIR nor selects a kernel recipe or
//! target syntax. Slot IDs remain scoped to the source function, and semantic/layout handles need
//! the accompanying validation tables; an expression's input indices instead address its plan.
//!
//! Callers must supply well-formed, typed MIR and establish straight-line control flow, effect
//! legality, and producer-before-consumer ordering upstream. MIR storage is mutable; these
//! slot-keyed maps do not distinguish successive versions of a slot. These checks restrict
//! composition, not general MIR validity: only the block count is checked for control flow, and
//! unsupported statements without a read destination can escape the effect check. Recorded slots
//! have at most one counted read and one recorded definition; external local inputs can be reused.
//! Shapes come from direct tensor type rows, not alias normalization or element counts. Queried
//! tensor axes must be literal, but non-tensor rows yield empty dimensions and layout errors yield
//! `None`. Successful composition is not a storage-size, target-capability, or device-safety proof.
//!
//! Operation admission belongs to [`crate::device_program_plans`] and recipe selection to
//! [`crate::kernel_plan`]. [`crate::kernel_decomposition`] constructs slices and carries a
//! successful expression plan as optional subchain metadata; a failed plan leaves that payload
//! absent without changing the collection plan. This module returns barriers without emitting
//! diagnostics, doing I/O, or launching tools. It allocates plan data and may populate the type
//! table's equality cache while checking pure forwards. Invalid arena handles can panic through
//! table accessors. Target emission and execution remain downstream responsibilities.

use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Span;
use radix_mir_core::collection_recipe_ops::{
    is_admitted_tensor_unary, is_elementwise_collection_op, is_recipe_op,
};
use radix_mir_core::{
    MirCollectionOp, MirConstant, MirFunction, MirLayoutKind, MirLocalId, MirOperand, MirPlaceBase,
    MirStatement, MirStatementKind, MirTempId, MirType, MirUnOp, MirValidationContext,
    MirValueKind, collection_ops::statement_collection_op,
};
use radix_types::MirMathFunction;
use radix_types::Type;
use std::fmt;

/// One external local read by an [`ElementwisePlan`].
///
/// Inputs are interned by function-local ID in expression traversal order, not parameter order.
/// Repeated reads share an input slot; temporaries must resolve to producers or pure forwards,
/// never external inputs. An input may be any declared unproduced local, not just a parameter;
/// the consumer must provide its value at the slice boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementwiseInput {
    /// Local or parameter slot in the source function; not an index into this plan's input vector.
    pub local: MirLocalId,
    /// Declared type from the source function's parameter/local tables.
    pub ty: MirType,
    /// Literal axes of a direct tensor row; empty for rank zero or a non-tensor row, including an
    /// alias around a tensor. No alias normalization is performed by the shape reader.
    pub shape: Vec<u64>,
    /// Axes whose extents are resolved from the call-time tensor binding.
    /// Entries in `shape` at these axes are placeholders and are not shape facts.
    pub runtime_axes: Vec<u32>,
    /// Mapping from a result lane to this input, checked against the plan's final result shape.
    pub index: IndexMapping,
}

/// Local destination exposed by an [`ElementwisePlan`].
///
/// A producer may write a temporary internally, but the selected output must name a declared local
/// or parameter, possibly reached through type-preserving copies. Selection follows the return
/// local or falls back to the last local destination as described by [`plan_elementwise`]; it is
/// not inferred from the function's return type or a target's output-buffer ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementwiseOutput {
    /// Destination local in the original function's ID namespace.
    pub local: MirLocalId,
    /// Destination's declared type, not necessarily the producer's type spelling.
    pub ty: MirType,
    /// Result axes matching the plan's shape; empty for rank zero or a non-tensor type.
    pub shape: Vec<u64>,
    /// Axes whose extents are resolved from the call-time result binding.
    /// Entries in `shape` at these axes are placeholders and are not shape facts.
    pub runtime_axes: Vec<u32>,
}

/// Result-type shape and optional physical layout carried by a plan.
///
/// This records available facts, not an allocation-size or target-support proof. The planner does
/// not check positivity or multiply dimensions, and layout lookup failure does not reject a plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConcreteTensorShape {
    /// Literal axes of a direct tensor type; empty for rank zero or any non-tensor type row.
    pub dims: Vec<u64>,
    /// Axes whose extents are resolved from the call-time output binding.
    /// Entries in `dims` at these axes are placeholders and are not shape facts.
    pub runtime_axes: Vec<u32>,
    /// Semantic element type for a direct tensor row, otherwise the original result type.
    pub element_ty: MirType,
    /// Resolved result layout kind, preferring the type's explicit layout ID when present.
    /// `None` means any layout lookup error, not a scalar sentinel or proof of an unsized type.
    pub layout: Option<MirLayoutKind>,
}

/// How an input is indexed relative to the plan's final result shape.
///
/// Mappings are chosen from typed dimension lists, never from equal element counts. The supported
/// broadcast subset is exact identity, a scalar/`[1]` input, or exactly one added leading axis;
/// arbitrary rank padding and broadcasting individual singleton axes are not represented here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexMapping {
    /// Operand dimensions exactly equal result dimensions; use the result lane's index.
    Identity,
    /// Result has exactly one more axis and its trailing dimensions equal the operand dimensions.
    /// For example, `[N]` can feed `[B, N]`: ignore the result's leading coordinate when reading.
    RankExtension {
        /// Literal input dimensions before adding the leading result axis.
        operand_shape: Vec<u64>,
        /// Full literal result dimensions, including the added leading axis.
        result_shape: Vec<u64>,
    },
    /// Rank-one bias broadcast whose width or result axes are runtime-bound.
    /// The call-time launch geometry must verify that the bias width equals
    /// the result's trailing axis before dispatch.
    RuntimeRankExtension {
        /// Static source width, or `None` when it is read from a tensor-axis resource.
        operand_width: Option<u64>,
        /// Source axis supplying the runtime width (currently axis zero).
        operand_axis: u32,
    },
    /// Operand dimensions are empty or exactly `[1]`; reuse its single value at every result lane.
    /// Exact shape equality takes precedence, so equal empty or `[1]` shapes use `Identity`.
    BroadcastScalar,
}

/// Numerical transformation permissions attached to a composed expression.
///
/// The builder preserves operator nesting and argument order in the dependency tree, not a
/// schedule of all source statements. It introduces no widening, fused multiply-add, or fast-math
/// node; this is a constraint on consumers, not a target execution or floating-point equivalence
/// proof. Effect ordering and any target-specific rounding behavior need separate checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NumericalPolicy {
    /// Permission to change the association of operations, independent of target spelling.
    pub reassociation: ReassociationPolicy,
}

impl NumericalPolicy {
    /// Preserve the source operator tree; do not synthesize reassociation or fused multiply-add.
    pub const SOURCE_ORDER: Self = Self {
        reassociation: ReassociationPolicy::Forbidden,
    };
}

/// Permission for consumers to regroup operations in an expression tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReassociationPolicy {
    /// Keep operator nesting and operand order as supplied by MIR.
    Forbidden,
}

/// Origin of a composed operation in the source MIR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceSpanFact {
    /// Byte span copied from the originating statement, not a generated-code location.
    pub span: Span,
    /// Named operation, if known. The current builder always sets `Some`, including for unaries;
    /// `None` can represent an unnamed origin in a manually constructed fact.
    pub op: Option<ElementwiseOp>,
}

/// Closed expression vocabulary for the supported subset of admitted device operations.
///
/// Collection candidates must first pass `is_elementwise_collection_op`, but admission alone is
/// insufficient: reindexing via `TensorExpand` and the sine/cosine collection math operations have
/// no expression name here and remain barriers. `Relu`, `Gelu`, `Exp`, and `Sqrt` each represent
/// both a collection spelling and a unary assignment. `Tanh` represents both admitted unary
/// assignments and `TensorMath(MirMathFunction::Tanh)`. `F16Round` represents only admitted
/// unary assignments. Unary admission comes from [`is_admitted_tensor_unary`]; this enum does not
/// independently establish it, validate operand types, or guarantee target support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementwiseOp {
    /// Per-element addition from [`MirCollectionOp::TensorAdd`].
    Add,
    /// Ordered per-element subtraction from [`MirCollectionOp::TensorSub`].
    Sub,
    /// Per-element multiplication from [`MirCollectionOp::TensorMul`].
    Mul,
    /// Ordered per-element division from [`MirCollectionOp::TensorDiv`].
    Div,
    /// Per-element negation from [`MirCollectionOp::TensorNeg`].
    Neg,
    /// [`MirCollectionOp::TensorFill`], represented as unary on its scalar fill argument only.
    Fill,
    /// Rectified linear activation from [`MirCollectionOp::TensorRelu`] or [`MirUnOp::Relu`].
    Relu,
    /// Gaussian error linear activation from [`MirCollectionOp::TensorGelu`] or [`MirUnOp::Gelu`].
    Gelu,
    /// Hyperbolic tangent from an admitted [`MirUnOp::Tanh`] assignment.
    Tanh,
    /// Exponential from [`MirUnOp::Exp`] or `TensorMath(MirMathFunction::Exp)`.
    Exp,
    /// Square root from [`MirUnOp::Sqrt`] or `TensorMath(MirMathFunction::Sqrt)`.
    Sqrt,
    /// Explicit half-precision rounding from an admitted [`MirUnOp::F16Round`] assignment.
    F16Round,
}

/// Owned, target-neutral computation for one result lane.
///
/// Input references index the containing plan, and operation nodes carry provenance and numerical
/// policy. Pure slot copies add neither nodes nor operations; constants stay as MIR payloads.
#[derive(Debug, Clone, PartialEq)]
pub enum ElementwiseExpr {
    /// Read an external input using its checked mapping to the final result shape.
    Input {
        /// Zero-based index into [`ElementwisePlan::inputs`], not a MIR local ID.
        slot: usize,
        /// Mapping for this use, copied from the interned input's mapping by the builder.
        index: IndexMapping,
    },
    /// Embedded MIR constant, cloned without conversion or payload validation here.
    Scalar(MirConstant),
    /// One-operand operation, including fill after discarding its shape-only receiver.
    Unary {
        /// Operation name; the builder uses only unary members of [`ElementwiseOp`].
        op: ElementwiseOp,
        /// Per-lane operand, recursively expanded through producers and pure forwards.
        operand: Box<ElementwiseExpr>,
        /// Statement that introduced this operation.
        provenance: SourceSpanFact,
        /// Transformation permissions, set to [`NumericalPolicy::SOURCE_ORDER`] by the builder.
        numerical_policy: NumericalPolicy,
    },
    /// Two-operand operation with MIR argument order preserved.
    Binary {
        /// Operation name; the builder uses addition, subtraction, multiplication, or division.
        op: ElementwiseOp,
        /// First MIR argument, expanded before the right operand when interning inputs.
        lhs: Box<ElementwiseExpr>,
        /// Second MIR argument; subtraction and division are not commuted.
        rhs: Box<ElementwiseExpr>,
        /// Statement that introduced this operation.
        provenance: SourceSpanFact,
        /// Transformation permissions, set to [`NumericalPolicy::SOURCE_ORDER`] by the builder.
        numerical_policy: NumericalPolicy,
    },
}

/// Expression and companion facts for one selected local result of a device slice.
///
/// [`plan_elementwise`] constructs these facts from coherent MIR and validation tables. Public
/// fields also permit manual construction, which does not establish those checks. Input indices,
/// source slot IDs, and type/layout handles must retain their original companion data. The tree
/// contains only output-reachable operations, whereas coverage includes all recorded destinations;
/// neither coverage nor this carrier is a validation token for replacing the whole source slice.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementwisePlan {
    /// Distinct external local reads, in left-to-right recursive expression traversal order.
    /// Empty when the expression depends only on embedded constants.
    pub inputs: Vec<ElementwiseInput>,
    /// Selected local destination, retained even when a pure forward leads to a temp producer.
    pub output: ElementwiseOutput,
    /// Final result shape and optional layout from the destination's declared type.
    pub shape: ConcreteTensorShape,
    /// Per-result-lane computation preserving source operator nesting and operand order.
    pub expression: ElementwiseExpr,
    /// Reachable producer origins sorted by statement position, not by expression traversal order.
    /// Pure forwards are omitted, and each used producer contributes one entry.
    pub provenance: Vec<SourceSpanFact>,
    /// Chain-wide transformation permissions; the builder forbids reassociation.
    pub numerical_policy: NumericalPolicy,
    /// Sorted, deduplicated local destinations in the accepted producer and pure-forward maps.
    /// This includes aliases and is not restricted to producers reached by `expression`; callers
    /// must establish that their slice has no independent work before using this as coverage.
    pub composed_locals: Vec<MirLocalId>,
    /// Sorted, deduplicated temporary destinations in those maps, including alias destinations.
    /// Empty when no accepted statement writes a temporary; these IDs are not external inputs.
    pub composed_temps: Vec<MirTempId>,
}

impl ElementwisePlan {
    /// Test coverage by destination ID, without inspecting projections or expression reachability.
    ///
    /// The selected output always counts, even in a manually constructed plan that omits it from
    /// `composed_locals`. `local` must use the source function's local-ID namespace.
    #[must_use]
    pub fn covers_local(&self, local: MirLocalId) -> bool {
        local == self.output.local || self.composed_locals.contains(&local)
    }

    /// Test local or temporary coverage in the source function's slot namespace.
    ///
    /// This accepts only a base slot. The caller must check projections separately; base coverage
    /// does not prove that a projected write can be replaced by this expression.
    #[must_use]
    pub fn covers_slot(&self, base: &MirPlaceBase) -> bool {
        match base {
            MirPlaceBase::Local(local) => self.covers_local(*local),
            MirPlaceBase::Temp(temp) => self.composed_temps.contains(temp),
        }
    }
}

/// Machine-readable refusal identity when a KIR device plan resolves a `complex<T>` tensor or
/// scalar element.
pub const COMPLEX_ELEMENT_NOT_YET: &str = "kir_complex_tensor_element_not_yet";

/// Structured refusal to compose the selected result as an elementwise expression.
///
/// Spans identify the triggering statement or the whole function when no statement is available.
/// These are returned planning barriers, not emitted diagnostics or general MIR validation errors.
/// The planner returns the first barrier it encounters; it does not collect all refusals. Display
/// text is a human-readable summary and omits spans; consumers should match variants for decisions.
// `PartialEq` only: the slot carried by `MultiConsumer`/`Redefinition` lacks `Eq`.
#[derive(Debug, Clone, PartialEq)]
pub enum ElementwiseBarrierError {
    /// A live collection destination is produced by an operation requiring a separate recipe.
    Recipe {
        /// Operation classified by [`is_recipe_op`].
        op: MirCollectionOp,
        /// Producer statement's byte span.
        span: Span,
    },
    /// A live collection operation is not admitted or has no expression-vocabulary name.
    UnsupportedOp {
        /// Refused collection operation, including admitted operations not represented here.
        op: MirCollectionOp,
        /// Producer statement's byte span.
        span: Span,
    },
    /// A produced or forwarded slot has more than one counted read occurrence.
    /// Two uses in one statement count twice; this is stricter than counting distinct consumers.
    MultiConsumer {
        /// Shared function-local or temporary slot; external inputs are exempt from this check.
        slot: MirPlaceBase,
        /// Producer or forward statement's span, not necessarily a consumer's location.
        span: Span,
    },
    /// A producer or pure forward redefines a slot already recorded in either map.
    /// Version-sensitive reads cannot be represented by the slot-keyed expression graph.
    Redefinition {
        /// Local or temporary with conflicting recorded definitions.
        slot: MirPlaceBase,
        /// Second recorded definition's span.
        span: Span,
    },
    /// A statement destination or a recursively expanded operand carries unsupported projections.
    ProjectedDestination {
        /// Destination statement's span, or the consuming statement's span for a projected operand.
        span: Span,
    },
    /// The function has zero or multiple blocks; terminator legality is not checked here.
    ControlFlow {
        /// Whole function's byte span.
        span: Span,
    },
    /// A required type, literal shape, operand, or index mapping cannot be resolved.
    /// Also covers cycles, dangling temporaries, and unsupported value-ID operands. Missing layouts
    /// alone do not cause this barrier.
    UnresolvedShape {
        /// Relevant statement's span, or the function span for output/root failures.
        span: Span,
    },
    /// A read destination has an unsupported producer, or a forward is not type preserving.
    /// This is not a complete effect check: destination-less statements can be ignored.
    Effect {
        /// Refused statement's byte span.
        span: Span,
    },
    /// No local output can be selected, or its forward chain does not end at a recorded producer.
    NoCandidate {
        /// Whole function's byte span.
        span: Span,
    },
    /// A tensor or scalar operand resolves to an element type KIR device plans do not support yet
    /// (for example `complex<T>`).
    UnsupportedElement {
        /// Machine-readable refusal identity (for example [`COMPLEX_ELEMENT_NOT_YET`]).
        reason: &'static str,
        /// Relevant statement's or function's byte span.
        span: Span,
    },
}

impl ElementwiseBarrierError {
    /// A valid collection operation the elementwise barrier has not implemented yet.
    fn not_yet_op(op: MirCollectionOp, span: Span) -> Self {
        Self::UnsupportedOp { op, span }
    }

    /// A complex tensor or scalar element that KIR device plans do not lower yet.
    pub(crate) const fn complex_element_not_yet(span: Span) -> Self {
        Self::UnsupportedElement {
            reason: COMPLEX_ELEMENT_NOT_YET,
            span,
        }
    }
}

impl fmt::Display for ElementwiseBarrierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Recipe { op, .. } => {
                write!(f, "recipe op {op:?} is an elementwise fusion barrier")
            }
            Self::UnsupportedOp { op, .. } => {
                write!(f, "collection op {op:?} is not an elementwise candidate")
            }
            Self::MultiConsumer { slot, .. } => {
                write!(f, "intermediate slot {slot:?} has multiple live consumers")
            }
            Self::Redefinition { slot, .. } => {
                write!(f, "slot {slot:?} is written more than once in the block")
            }
            Self::ProjectedDestination { .. } => {
                write!(f, "destination place carries an unsupported projection")
            }
            Self::ControlFlow { .. } => {
                write!(
                    f,
                    "device function body is not a single straight-line block"
                )
            }
            Self::UnresolvedShape { .. } => {
                write!(f, "shape, layout, or broadcast mapping is unresolved")
            }
            Self::Effect { .. } => {
                write!(
                    f,
                    "statement is not a device-safe elementwise collection op"
                )
            }
            Self::NoCandidate { .. } => {
                write!(f, "function has no elementwise collection result to plan")
            }
            Self::UnsupportedElement { reason, .. } => {
                write!(
                    f,
                    "element type is not supported by KIR device plans ({reason})"
                )
            }
        }
    }
}

impl std::error::Error for ElementwiseBarrierError {}

/// Compose the selected local result of a typed device slice into a per-element expression.
///
/// `validation` must resolve every semantic/layout handle in `function`; slot IDs retain that
/// function's namespace. Supply typed MIR with correct call arities, producer-before-consumer
/// ordering, and no reliance on earlier versions of mutable slots. Straight-line terminator
/// legality and device effects are caller obligations: this function checks only that there is one
/// block, not that its terminator returns normally or that every ignored statement is harmless.
/// It does not invoke MIR validation.
///
/// The output is the local base returned by `Return` or `ReturnError`, when one exists; otherwise
/// it is the last local statement destination, skipping temporary destinations. Return projections
/// are not checked during selection, so a caller using a returned result must establish that the
/// return reads the whole local. Temporary, constant, and value-ID returns use the fallback rather
/// than describing those returned operands. The selected local must be declared and resolve through
/// pure copies to a recorded producer; an identity-only function has no candidate.
///
/// Recipe and elementwise classification use [`is_recipe_op`] and
/// `is_elementwise_collection_op`; the expression vocabulary can refuse an admitted operation.
/// Reads come from the shared `read_analysis` walkers, including terminator reads but excluding
/// fill's shape-only receiver. External input shapes are mapped directly to the final output shape;
/// intermediate producer types and shapes are not rechecked. Literal axes and optional layout come
/// from the output local's declared type, with no alias normalization by the shape reader.
///
/// Success owns its expression and companion facts without modifying the function or emitting
/// diagnostics. Pure-forward type comparisons may populate the type table's equality cache.
/// Operator nesting and argument order are preserved, but unrelated source-statement ordering and
/// whole-slice coverage must be established separately before replacing work with the expression.
///
/// # Errors
///
/// Returns [`ElementwiseBarrierError`] for zero or multiple blocks, unsupported or recipe ops
/// with live destinations, repeated recorded definitions, multiple reads of a produced/forwarded
/// slot, projected statement destinations or expanded operands, missing facts, cycles, unsupported
/// index mappings, or absence of a producer-backed local output. Layout lookup errors alone are
/// retained as absent metadata. This is a composition result, not proof that arbitrary unvalidated
/// MIR is safe to execute or emit.
///
/// # Panics
///
/// Out-of-range semantic type or index IDs can panic through the type table's unchecked lookups.
/// Callers must retain the coherent tables for every referenced ID.
#[must_use = "the plan or barrier must be acted on"]
pub fn plan_elementwise(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<ElementwisePlan, ElementwiseBarrierError> {
    if function.blocks.len() != 1 {
        return Err(ElementwiseBarrierError::ControlFlow {
            span: function.span,
        });
    }
    let block = &function.blocks[0];
    // Count against the entire slice before discarding writes. A later read or a pure forward
    // must keep its source visible, and duplicate uses must not become duplicated computations.
    let consumer_counts = slot_consumer_counts(function);
    let mut producers: FxHashMap<PlanValue, Producer> = FxHashMap::default();
    let mut forwards: FxHashMap<PlanValue, PureForward> = FxHashMap::default();
    for (index, statement) in block.statements.iter().enumerate() {
        let dest_place = radix_mir_core::read_analysis::statement_destination_place(statement);
        // Projection validity is independent of liveness: base-slot coverage cannot justify
        // replacing a field/index write, even when this scan finds no read of the base.
        if dest_place.is_some_and(|place| !place.projections.is_empty()) {
            return Err(ElementwiseBarrierError::ProjectedDestination {
                span: statement.span,
            });
        }
        let dest_slot = dest_place
            .and_then(radix_mir_core::read_analysis::place_slot_base)
            .map(PlanValue::from);
        match statement_role(statement) {
            StatementRole::Collection(op) => {
                if !dest_slot
                    .is_some_and(|slot| destination_slot_is_live(function, slot, &consumer_counts))
                {
                    continue;
                }
                // Unread non-parameter results do not contribute a value to the expression.
                // Classify only after that filter so unused collection work is not a recipe
                // barrier for the surviving chain.
                let classified = classify_collection_op(op, statement.span)?;
                let Some(slot) = dest_slot else {
                    return Err(ElementwiseBarrierError::UnresolvedShape {
                        span: statement.span,
                    });
                };
                enforce_single_consumer(slot, &consumer_counts, statement.span)?;
                enforce_single_definition(slot, &producers, &forwards, statement.span)?;
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    return Err(ElementwiseBarrierError::Effect {
                        span: statement.span,
                    });
                };
                producers.insert(
                    slot,
                    Producer {
                        index,
                        op: classified,
                        args: call.args.clone(),
                        span: statement.span,
                    },
                );
            }
            StatementRole::TensorUnary(un_op) => {
                let Some(slot) = dest_slot else {
                    return Err(ElementwiseBarrierError::UnresolvedShape {
                        span: statement.span,
                    });
                };
                if !destination_slot_is_live(function, slot, &consumer_counts) {
                    continue;
                }
                // Admission and expression naming are separate checks. A classifier expansion
                // must not silently turn an unnamed operation into some existing unary.
                let Some(classified) = named_tensor_unary(un_op) else {
                    return Err(ElementwiseBarrierError::Effect {
                        span: statement.span,
                    });
                };
                enforce_single_consumer(slot, &consumer_counts, statement.span)?;
                enforce_single_definition(slot, &producers, &forwards, statement.span)?;
                let MirStatementKind::Assign { value, .. } = &statement.kind else {
                    return Err(ElementwiseBarrierError::Effect {
                        span: statement.span,
                    });
                };
                let MirValueKind::Unary { operand, .. } = &value.kind else {
                    return Err(ElementwiseBarrierError::Effect {
                        span: statement.span,
                    });
                };
                producers.insert(
                    slot,
                    Producer {
                        index,
                        op: classified,
                        args: vec![operand.clone()],
                        span: statement.span,
                    },
                );
            }
            StatementRole::PureForward(source_base) => {
                let Some(slot) = dest_slot else {
                    return Err(ElementwiseBarrierError::UnresolvedShape {
                        span: statement.span,
                    });
                };
                if !destination_slot_is_live(function, slot, &consumer_counts) {
                    continue;
                }
                let MirStatementKind::Assign { value, .. } = &statement.kind else {
                    return Err(ElementwiseBarrierError::Effect {
                        span: statement.span,
                    });
                };
                // Erasing a copy is valid only when its value and both slots agree semantically.
                // Merely sharing a physical layout would also erase an observable conversion.
                if !forward_types_equal(
                    function,
                    validation,
                    value.ty,
                    PlanValue::from(source_base.clone()),
                    slot,
                ) {
                    return Err(ElementwiseBarrierError::Effect {
                        span: statement.span,
                    });
                }
                enforce_single_consumer(slot, &consumer_counts, statement.span)?;
                enforce_single_definition(slot, &producers, &forwards, statement.span)?;
                forwards.insert(
                    slot,
                    PureForward {
                        source: PlanValue::from(source_base),
                    },
                );
            }
            StatementRole::Other => {
                // This is a data-dependency barrier, not an effect classifier: unsupported work
                // that produces a read value cannot disappear into an external-input leaf. Work
                // with no read destination is left to the caller's device/effect admission gate.
                if let Some(slot) = dest_slot
                    && consumer_counts.get(&slot).copied().unwrap_or(0) > 0
                {
                    return Err(ElementwiseBarrierError::Effect {
                        span: statement.span,
                    });
                }
            }
        }
    }
    // Return-local selection is an interface convention, not terminator validation. The shared
    // helper also recognizes alternate exits and strips projections; those distinctions must
    // already be settled by the slice producer. The fallback keeps a local output when a slice
    // has no local return, rather than trying to bind a temporary as an external output.
    let output_local =
        radix_mir_core::read_analysis::terminator_return_local(&block.terminator.kind)
            .or_else(|| {
                block
                    .statements
                    .iter()
                    .rev()
                    .find_map(radix_mir_core::read_analysis::statement_destination)
            })
            .ok_or(ElementwiseBarrierError::NoCandidate {
                span: function.span,
            })?;
    // Keep the interface local-based while permitting temp producers behind return copies.
    // A root with no producer is not an identity expression plan, and a forward cycle must
    // stop before expression construction begins.
    let mut root = PlanValue::Local(output_local);
    let mut walked = FxHashSet::default();
    while let Some(forward) = forwards.get(&root) {
        if !walked.insert(root) {
            return Err(ElementwiseBarrierError::UnresolvedShape {
                span: function.span,
            });
        }
        root = forward.source;
    }
    let Some(_) = producers.get(&root) else {
        return Err(ElementwiseBarrierError::NoCandidate {
            span: function.span,
        });
    };
    // The plan output type is the destination local's declared type — the
    // producer's return type can be an alias spelling of it.
    let output_ty = radix_mir_core::local_ty::local_ty(function, output_local).ok_or(
        ElementwiseBarrierError::UnresolvedShape {
            span: function.span,
        },
    )?;
    let result_shape = concrete_shape(output_ty, validation, function.span)?;
    let mut builder = PlanBuilder {
        function,
        validation,
        producers,
        forwards,
        result_shape: shape_values(&result_shape.dims, &result_shape.runtime_axes),
        inputs: Vec::new(),
        input_slots: FxHashMap::default(),
        used: FxHashSet::default(),
        visiting: FxHashSet::default(),
    };
    let expression = builder.expr_for_slot(root, function.span)?;
    // Recursive expansion visits dependencies, not necessarily statement order. Sort source
    // positions so provenance remains stable even when independent operands were defined in
    // the opposite order from their uses in the final expression.
    let mut used: Vec<usize> = builder.used.into_iter().collect();
    used.sort_unstable();
    let provenance = used
        .into_iter()
        .filter_map(|index| {
            builder
                .producers
                .values()
                .find(|producer| producer.index == index)
                .map(|producer| SourceSpanFact {
                    span: producer.span,
                    op: Some(producer.op),
                })
        })
        .collect();
    // Coverage includes copy destinations, which leave no expression node or provenance entry.
    // These maps contain all accepted statements, not only the producers in `used`.
    let mut composed_locals: Vec<MirLocalId> = builder
        .producers
        .keys()
        .chain(builder.forwards.keys())
        .filter_map(|value| match value {
            PlanValue::Local(local) => Some(*local),
            PlanValue::Temp(_) => None,
        })
        .collect();
    composed_locals.sort_unstable();
    composed_locals.dedup();
    let mut composed_temps: Vec<MirTempId> = builder
        .producers
        .keys()
        .chain(builder.forwards.keys())
        .filter_map(|value| match value {
            PlanValue::Temp(temp) => Some(*temp),
            PlanValue::Local(_) => None,
        })
        .collect();
    composed_temps.sort_unstable();
    composed_temps.dedup();
    Ok(ElementwisePlan {
        inputs: builder.inputs,
        output: ElementwiseOutput {
            local: output_local,
            ty: output_ty,
            shape: result_shape.dims.clone(),
            runtime_axes: result_shape.runtime_axes.clone(),
        },
        shape: result_shape,
        expression,
        provenance,
        numerical_policy: NumericalPolicy::SOURCE_ORDER,
        composed_locals,
        composed_temps,
    })
}

/// Keep recipe admission separate from expression naming, returning the supplied statement span
/// on refusal. An absent recipe is not sufficient evidence that an operation is elementwise;
/// even an admitted operation needs a supported expression name.
fn classify_collection_op(
    op: MirCollectionOp,
    span: Span,
) -> Result<ElementwiseOp, ElementwiseBarrierError> {
    if is_recipe_op(op) {
        return Err(ElementwiseBarrierError::Recipe { op, span });
    }
    if is_elementwise_collection_op(op) {
        return named_elementwise_op(op).ok_or(ElementwiseBarrierError::not_yet_op(op, span));
    }
    Err(ElementwiseBarrierError::not_yet_op(op, span))
}

/// Name the representable subset of already-classified collection operations.
/// `None` is a vocabulary barrier, including for reindexing operations such as `TensorExpand`.
fn named_elementwise_op(op: MirCollectionOp) -> Option<ElementwiseOp> {
    match op {
        MirCollectionOp::TensorAdd => Some(ElementwiseOp::Add),
        MirCollectionOp::TensorSub => Some(ElementwiseOp::Sub),
        MirCollectionOp::TensorMul => Some(ElementwiseOp::Mul),
        MirCollectionOp::TensorDiv => Some(ElementwiseOp::Div),
        MirCollectionOp::TensorNeg => Some(ElementwiseOp::Neg),
        MirCollectionOp::TensorFill => Some(ElementwiseOp::Fill),
        MirCollectionOp::TensorRelu => Some(ElementwiseOp::Relu),
        MirCollectionOp::TensorGelu => Some(ElementwiseOp::Gelu),
        // Share expression names across collection-call and unary-assignment spellings so
        // consumers do not need a second implementation for the same per-lane math operation.
        MirCollectionOp::TensorMath(MirMathFunction::Sqrt) => Some(ElementwiseOp::Sqrt),
        MirCollectionOp::TensorMath(MirMathFunction::Exp) => Some(ElementwiseOp::Exp),
        MirCollectionOp::TensorMath(MirMathFunction::Tanh) => Some(ElementwiseOp::Tanh),
        _ => None,
    }
}

/// Function-scoped identity for a local or temporary in every planner side map.
/// Keeping the namespaces distinct lets lowering-created temps participate in chains without
/// treating them as externally bindable inputs or confusing equal numeric local/temp IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PlanValue {
    /// Named binding or parameter in the function's local namespace.
    Local(MirLocalId),
    /// Lowering-created storage in the separate temporary namespace.
    Temp(MirTempId),
}

impl From<MirPlaceBase> for PlanValue {
    fn from(base: MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(local) => Self::Local(local),
            MirPlaceBase::Temp(temp) => Self::Temp(temp),
        }
    }
}

impl From<PlanValue> for MirPlaceBase {
    fn from(value: PlanValue) -> Self {
        match value {
            PlanValue::Local(local) => Self::Local(local),
            PlanValue::Temp(temp) => Self::Temp(temp),
        }
    }
}

/// A copy whose value and source/destination types have passed semantic equality checks.
/// Its destination is the map key; following `source` erases the copy without adding an operation
/// or provenance entry, while the destination still participates in coverage.
struct PureForward {
    /// Slot read by the erased copy, which may itself be another forward.
    source: PlanValue,
}

/// Syntactic candidate role before liveness, type equality, and graph checks.
/// `PureForward` is only a candidate at this point, not yet a proven alias; `TensorUnary` names an
/// admitted opcode but does not itself check the operand's tensor type.
enum StatementRole {
    /// Runtime collection call awaiting recipe/elementwise classification.
    Collection(MirCollectionOp),
    /// Unary assignment with an opcode admitted by the shared device classifier.
    TensorUnary(MirUnOp),
    /// Unprojected source slot whose value and destination types still need checking.
    PureForward(MirPlaceBase),
    /// Any form not represented by the expression builder.
    Other,
}

/// Prefer collection classification, then admitted unary assignments, then unprojected slot copies.
/// Value-ID operands and projected source places are not copy candidates; unsupported forms remain
/// `Other` for the caller's read-destination check rather than being coerced into a supported op.
fn statement_role(statement: &MirStatement) -> StatementRole {
    if let Some(op) = statement_collection_op(statement) {
        return StatementRole::Collection(op);
    }
    let MirStatementKind::Assign { value, .. } = &statement.kind else {
        return StatementRole::Other;
    };
    match &value.kind {
        MirValueKind::Unary { op, .. } if is_admitted_tensor_unary(*op) => {
            StatementRole::TensorUnary(*op)
        }
        MirValueKind::Operand(operand) => match operand {
            MirOperand::Temp(temp) => StatementRole::PureForward(MirPlaceBase::Temp(*temp)),
            MirOperand::Place(place) => match radix_mir_core::read_analysis::place_slot_base(place)
            {
                Some(base) => StatementRole::PureForward(base),
                None => StatementRole::Other,
            },
            _ => StatementRole::Other,
        },
        _ => StatementRole::Other,
    }
}

/// Name an already-admitted unary; `None` keeps classifier/vocabulary drift fail closed.
fn named_tensor_unary(op: MirUnOp) -> Option<ElementwiseOp> {
    match op {
        MirUnOp::Tanh => Some(ElementwiseOp::Tanh),
        MirUnOp::Relu => Some(ElementwiseOp::Relu),
        MirUnOp::Gelu => Some(ElementwiseOp::Gelu),
        MirUnOp::Exp => Some(ElementwiseOp::Exp),
        MirUnOp::Sqrt => Some(ElementwiseOp::Sqrt),
        MirUnOp::F16Round => Some(ElementwiseOp::F16Round),
        _ => None,
    }
}

/// Count read occurrences over locals and temps using the shared MIR operand walkers.
/// Terminators and pure forwards participate, and repeated operands count repeatedly. This is not
/// reachability-sensitive liveness: reads in unused statements still restrict composition. The
/// shared walker excludes the shape-only receiver of `TensorFill`.
fn slot_consumer_counts(function: &MirFunction) -> FxHashMap<PlanValue, usize> {
    let mut counts = FxHashMap::default();
    for block in &function.blocks {
        for statement in &block.statements {
            for base in radix_mir_core::read_analysis::statement_read_slots(statement) {
                *counts.entry(PlanValue::from(base)).or_insert(0) += 1;
            }
        }
        for base in radix_mir_core::read_analysis::terminator_read_slots(&block.terminator.kind) {
            *counts.entry(PlanValue::from(base)).or_insert(0) += 1;
        }
    }
    counts
}

/// Retain any read destination and every parameter-local write, even without a subsequent read.
/// Parameter writes may be observable output-buffer stores; temps have no such interface role.
fn destination_slot_is_live(
    function: &MirFunction,
    slot: PlanValue,
    consumer_counts: &FxHashMap<PlanValue, usize>,
) -> bool {
    let is_read = consumer_counts.get(&slot).copied().unwrap_or(0) > 0;
    match slot {
        PlanValue::Local(local) => {
            is_read || function.params.iter().any(|param| param.local == local)
        }
        PlanValue::Temp(_) => is_read,
    }
}

/// Refuse more than one counted read of a produced or forwarded destination.
/// Expanding a shared producer as a tree could duplicate work or rounding points. Re-reading an
/// external input is allowed because only recorded write destinations pass through this check;
/// a forward plus another use of its source still counts as two reads of that source.
fn enforce_single_consumer(
    slot: PlanValue,
    consumer_counts: &FxHashMap<PlanValue, usize>,
    span: Span,
) -> Result<(), ElementwiseBarrierError> {
    if consumer_counts.get(&slot).copied().unwrap_or(0) > 1 {
        return Err(ElementwiseBarrierError::MultiConsumer {
            slot: MirPlaceBase::from(slot),
            span,
        });
    }
    Ok(())
}

/// Enforce one recorded definition across both producer and forward maps.
/// This planner is slot-keyed, not a versioned analysis of mutable MIR storage: choosing the first
/// map hit after a rewrite could silently use an obsolete value. Liveness filtering precedes this
/// check; if a non-parameter slot has any read, all candidate writes to that slot pass that filter.
/// This does not check statement order: a slot read before its sole recorded write still resolves
/// to that producer, so version-independent producer ordering remains an entry precondition.
fn enforce_single_definition(
    slot: PlanValue,
    producers: &FxHashMap<PlanValue, Producer>,
    forwards: &FxHashMap<PlanValue, PureForward>,
    span: Span,
) -> Result<(), ElementwiseBarrierError> {
    if producers.contains_key(&slot) || forwards.contains_key(&slot) {
        return Err(ElementwiseBarrierError::Redefinition {
            slot: MirPlaceBase::from(slot),
            span,
        });
    }
    Ok(())
}

/// Find a declared slot type without treating the ID as a vector offset.
/// Locals prefer the parameter table, then local declarations; temps use their own table. `None`
/// means no declaration was found, which prevents a copy from being accepted as a typed forward.
fn slot_ty(function: &MirFunction, value: PlanValue) -> Option<MirType> {
    match value {
        PlanValue::Local(local) => radix_mir_core::local_ty::local_ty(function, local),
        PlanValue::Temp(temp) => function
            .temps
            .iter()
            .find(|candidate| candidate.id == temp)
            .map(|candidate| candidate.ty),
    }
}

/// Prove that erasing a copy preserves its value's semantic type at both ends.
/// Missing slot declarations return `false`. `TypeTable::equals` can peel aliases and memoize
/// comparisons; physical layout equality alone is intentionally insufficient for this proof.
fn forward_types_equal(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    value_ty: MirType,
    source: PlanValue,
    dest: PlanValue,
) -> bool {
    let (Some(source_ty), Some(dest_ty)) = (slot_ty(function, source), slot_ty(function, dest))
    else {
        return false;
    };
    let (value_id, source_id, dest_id) = (
        value_ty.semantic_id(),
        source_ty.semantic_id(),
        dest_ty.semantic_id(),
    );
    validation.types.equals(value_id, source_id)
        && validation.types.equals(source_id, dest_id)
        && validation.types.equals(value_id, dest_id)
}

/// Whether `ty` (or a tensor's element type, peeling access markers and aliases) resolves to
/// `Type::Complex(_)`.
#[doc(hidden)]
pub fn is_complex_element(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    let peel = |mut id: radix_types::TypeId| {
        loop {
            let (_, next) = validation.types.peel_access_marker(id);
            match validation.types.get(next) {
                Type::Alias(_, inner) => id = *inner,
                _ => return next,
            }
        }
    };
    let resolved = peel(ty.semantic_id());
    match validation.types.get(resolved) {
        Type::Complex(_) => true,
        Type::Tensor(element, _) => {
            matches!(validation.types.get(peel(*element)), Type::Complex(_))
        }
        _ => false,
    }
}

/// Whether any parameter, local, temporary, or return type in `function` resolves to a complex
/// tensor or scalar element.
#[doc(hidden)]
pub fn function_uses_complex_element(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> bool {
    is_complex_element(function.return_ty, validation)
        || function
            .params
            .iter()
            .any(|param| is_complex_element(param.ty, validation))
        || function
            .locals
            .iter()
            .any(|local| is_complex_element(local.ty, validation))
        || function
            .temps
            .iter()
            .any(|temp| is_complex_element(temp.ty, validation))
}

/// Read the result dimensions and element type, retaining layout lookup only as optional metadata.
/// A layout error becomes `None`; no target capability or storage-size validation is done here.
/// Direct non-tensor rows retain their original type as `element_ty`, without alias normalization.
fn concrete_shape(
    ty: MirType,
    validation: &MirValidationContext<'_>,
    span: Span,
) -> Result<ConcreteTensorShape, ElementwiseBarrierError> {
    if is_complex_element(ty, validation) {
        return Err(ElementwiseBarrierError::complex_element_not_yet(span));
    }
    let (dims, runtime_axes) = shape_placeholders(dimension_values(ty, validation, span)?);
    let element_ty = match validation.types.get(ty.semantic_id()) {
        Type::Tensor(element, _) => MirType::semantic(*element),
        _ => ty,
    };
    let layout = validation
        .layouts
        .layout_for_type(ty)
        .ok()
        .map(|row| row.kind);
    Ok(ConcreteTensorShape {
        dims,
        runtime_axes,
        element_ty,
        layout,
    })
}

/// Extract direct tensor axes, retaining runtime axes as `None`. Non-tensor rows have rank zero.
fn dimension_values(
    ty: MirType,
    validation: &MirValidationContext<'_>,
    span: Span,
) -> Result<Vec<Option<u64>>, ElementwiseBarrierError> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(_, _) => radix_mir_core::tensor_type::tensor_dims(ty, validation)
            .map(|dims| {
                dims.into_iter()
                    .map(|dim| match dim {
                        radix_mir_core::tensor_type::Dim::Literal(value) => Some(value),
                        radix_mir_core::tensor_type::Dim::Runtime => None,
                    })
                    .collect()
            })
            .map_err(|_| ElementwiseBarrierError::UnresolvedShape { span }),
        _ => Ok(Vec::new()),
    }
}

/// Store a concrete placeholder for each runtime axis while retaining their axis ordinals.
fn shape_placeholders(values: Vec<Option<u64>>) -> (Vec<u64>, Vec<u32>) {
    let mut runtime_axes = Vec::new();
    let dims = values
        .into_iter()
        .enumerate()
        .map(|(axis, value)| {
            if let Some(value) = value {
                value
            } else {
                if let Ok(axis) = u32::try_from(axis) {
                    runtime_axes.push(axis);
                }
                1
            }
        })
        .collect();
    (dims, runtime_axes)
}

fn shape_values(dims: &[u64], runtime_axes: &[u32]) -> Vec<Option<u64>> {
    dims.iter()
        .enumerate()
        .map(|(axis, dim)| {
            u32::try_from(axis)
                .ok()
                .filter(|axis| runtime_axes.contains(axis))
                .map_or(Some(*dim), |_| None)
        })
        .collect()
}

/// Choose a narrow input mapping while deferring dynamic axis equality to call-time shape checks.
fn index_mapping(
    operand_shape: &[Option<u64>],
    result_shape: &[Option<u64>],
) -> Option<IndexMapping> {
    let compatible =
        |left: Option<u64>, right: Option<u64>| left.is_none() || right.is_none() || left == right;
    if operand_shape.len() == result_shape.len()
        && operand_shape
            .iter()
            .zip(result_shape)
            .all(|(&left, &right)| compatible(left, right))
    {
        return Some(IndexMapping::Identity);
    }
    if operand_shape.is_empty() || operand_shape == [Some(1)] {
        return Some(IndexMapping::BroadcastScalar);
    }
    if result_shape.len() == operand_shape.len() + 1
        && operand_shape
            .iter()
            .zip(&result_shape[1..])
            .all(|(&left, &right)| compatible(left, right))
    {
        if let (Some(operand_dims), Some(result_dims)) = (
            operand_shape.iter().copied().collect::<Option<Vec<_>>>(),
            result_shape.iter().copied().collect::<Option<Vec<_>>>(),
        ) {
            return Some(IndexMapping::RankExtension {
                operand_shape: operand_dims,
                result_shape: result_dims,
            });
        }
        if operand_shape.len() == 1 {
            return Some(IndexMapping::RuntimeRankExtension {
                operand_width: operand_shape[0],
                operand_axis: 0,
            });
        }
    }
    None
}

/// One accepted operation, keyed by its destination slot in the producer map.
struct Producer {
    /// Source statement position, used to order provenance independently of graph traversal.
    index: usize,
    /// Classified and named expression operation.
    op: ElementwiseOp,
    /// Original MIR operands, including fill's shape receiver until expression construction.
    args: Vec<MirOperand>,
    /// Origin retained after the source statement has been abstracted away.
    span: Span,
}

/// Recursive expression construction after the complete slice has been scanned.
/// Producer and forward maps are disjoint after definition checks. `visiting` tracks only the
/// active recursion path to detect cycles; `used` separately records producer statement positions
/// for provenance. Input interning deduplicates external reads without memoizing producer trees.
struct PlanBuilder<'a, 'b> {
    /// Source of function-scoped slot declarations.
    function: &'a MirFunction,
    /// Coherent semantic and layout facts borrowed for the duration of construction.
    validation: &'a MirValidationContext<'b>,
    /// Accepted writes that create expression operations, whether root-reachable or not.
    producers: FxHashMap<PlanValue, Producer>,
    /// Accepted type-preserving copies, expanded without creating expression nodes.
    forwards: FxHashMap<PlanValue, PureForward>,
    /// Final output dimensions against which every external input is mapped.
    result_shape: Vec<Option<u64>>,
    /// External local reads in first traversal-use order.
    inputs: Vec<ElementwiseInput>,
    /// Reverse lookup into `inputs`; repeated local reads must reuse the same input slot.
    input_slots: FxHashMap<MirLocalId, usize>,
    /// Reached producer statement positions; forward-only destinations are not operations.
    used: FxHashSet<usize>,
    /// Active local/temp expansion path, cleared as successful recursive calls unwind.
    visiting: FxHashSet<PlanValue>,
}

impl PlanBuilder<'_, '_> {
    /// Expand a slot through its producer or pure-forward chain, rejecting recursion cycles.
    /// An unproduced local becomes an external input with a checked type/shape mapping; an
    /// unproduced temp is a barrier because temporaries have no external binding in the plan.
    /// On error the builder is discarded, so the active recursion set need not be restored.
    fn expr_for_slot(
        &mut self,
        value: PlanValue,
        span: Span,
    ) -> Result<ElementwiseExpr, ElementwiseBarrierError> {
        if !self.visiting.insert(value) {
            return Err(ElementwiseBarrierError::UnresolvedShape { span });
        }
        let expr = if self.producers.contains_key(&value) {
            self.expr_for_producer(value)?
        } else if let Some(forward) = self.forwards.get(&value) {
            let source = forward.source;
            self.expr_for_slot(source, span)?
        } else {
            match value {
                PlanValue::Local(local) => self.intern_input(local, span)?,
                PlanValue::Temp(_) => {
                    return Err(ElementwiseBarrierError::UnresolvedShape { span });
                }
            }
        };
        self.visiting.remove(&value);
        Ok(expr)
    }

    /// Expand the producer in MIR argument order, preserving its operation, span, and policy.
    /// Missing required operands are shape barriers; extra arguments are not validated here, so
    /// signature/arity correctness must already hold in the supplied MIR. Producer nodes carry no
    /// separate type or intermediate index mapping: leaves are mapped to the final result shape.
    fn expr_for_producer(
        &mut self,
        value: PlanValue,
    ) -> Result<ElementwiseExpr, ElementwiseBarrierError> {
        let Some(producer) = self.producers.get(&value) else {
            return Err(ElementwiseBarrierError::NoCandidate {
                span: self.function.span,
            });
        };
        let index = producer.index;
        let op = producer.op;
        // Own the small operand list before recursively mutating input/provenance state; keeping
        // a borrowed producer here would tie that recursion to an immutable map borrow.
        let args = producer.args.clone();
        let producer_span = producer.span;
        self.used.insert(index);
        let provenance = SourceSpanFact {
            span: producer_span,
            op: Some(op),
        };
        let policy = NumericalPolicy::SOURCE_ORDER;
        match op {
            ElementwiseOp::Add | ElementwiseOp::Sub | ElementwiseOp::Mul | ElementwiseOp::Div => {
                let lhs = args
                    .first()
                    .ok_or(ElementwiseBarrierError::UnresolvedShape {
                        span: producer_span,
                    })?;
                let rhs = args
                    .get(1)
                    .ok_or(ElementwiseBarrierError::UnresolvedShape {
                        span: producer_span,
                    })?;
                let lhs = self.expr_for_operand(lhs, producer_span)?;
                let rhs = self.expr_for_operand(rhs, producer_span)?;
                Ok(ElementwiseExpr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                    provenance,
                    numerical_policy: policy,
                })
            }
            ElementwiseOp::Neg
            | ElementwiseOp::Tanh
            | ElementwiseOp::Exp
            | ElementwiseOp::Sqrt
            | ElementwiseOp::F16Round
            | ElementwiseOp::Relu
            | ElementwiseOp::Gelu
            | ElementwiseOp::Fill => {
                // Fill's receiver supplies only a shape. The output's declared type already
                // carries that fact, so evaluating the receiver as a live input would retain
                // unnecessary seed storage and miscount dependencies.
                let operand = if op == ElementwiseOp::Fill {
                    args.get(1)
                } else {
                    args.first()
                }
                .ok_or(ElementwiseBarrierError::UnresolvedShape {
                    span: producer_span,
                })?;
                let operand = self.expr_for_operand(operand, producer_span)?;
                Ok(ElementwiseExpr::Unary {
                    op,
                    operand: Box::new(operand),
                    provenance,
                    numerical_policy: policy,
                })
            }
        }
    }

    /// Lower supported leaves into the recursive slot graph without interpreting constants.
    /// Projected sources reuse `ProjectedDestination` as the projection barrier. Value-ID reads
    /// cannot be resolved by the slot maps and are refused rather than searched for ad hoc.
    fn expr_for_operand(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<ElementwiseExpr, ElementwiseBarrierError> {
        match operand {
            MirOperand::Constant(constant) => Ok(ElementwiseExpr::Scalar(constant.clone())),
            MirOperand::Place(place) => {
                if !place.projections.is_empty() {
                    return Err(ElementwiseBarrierError::ProjectedDestination { span });
                }
                self.expr_for_slot(PlanValue::from(place.base.clone()), span)
            }
            MirOperand::Temp(temp) => self.expr_for_slot(PlanValue::Temp(*temp), span),
            MirOperand::Value(_) => Err(ElementwiseBarrierError::UnresolvedShape { span }),
        }
    }

    /// Deduplicate a declared external local and establish its final-result index mapping.
    /// An empty type-derived shape is scalar/rank-zero here, not an unresolved tensor shape;
    /// unresolved direct tensor dimensions and unsupported mappings return a barrier.
    fn intern_input(
        &mut self,
        local: MirLocalId,
        span: Span,
    ) -> Result<ElementwiseExpr, ElementwiseBarrierError> {
        if let Some(&slot) = self.input_slots.get(&local) {
            return Ok(ElementwiseExpr::Input {
                slot,
                index: self.inputs[slot].index.clone(),
            });
        }
        let ty = radix_mir_core::local_ty::local_ty(self.function, local)
            .ok_or(ElementwiseBarrierError::UnresolvedShape { span })?;
        if is_complex_element(ty, self.validation) {
            return Err(ElementwiseBarrierError::complex_element_not_yet(span));
        }
        let values = dimension_values(ty, self.validation, span)?;
        let index = index_mapping(&values, &self.result_shape)
            .ok_or(ElementwiseBarrierError::UnresolvedShape { span })?;
        let (shape, runtime_axes) = shape_placeholders(values);
        let slot = self.inputs.len();
        self.inputs.push(ElementwiseInput {
            local,
            ty,
            shape,
            runtime_axes,
            index: index.clone(),
        });
        self.input_slots.insert(local, slot);
        Ok(ElementwiseExpr::Input { slot, index })
    }
}
