//! Expansion of deferred vector operations into scalar-lane MIR after shape substitution.
//!
//! The producer in `radix-mir-lower` calls [`expand_vector_ops`] with a concrete function and
//! its matching type arena. This module rewrites runtime-call statements carrying
//! [`MirIntrinsic::VectorOp`], adding temporaries and, for `select` and `normalized`, CFG
//! blocks. Scalar operator/conversion rules are shared with matrix lowering through
//! `lane_op`; type substitution and semantic checking belong to the producer, not this pass.
//!
//! Entry requires resolvable same-arena types, acyclic aliases/index expressions, dense
//! temporary IDs allocated in vector order, and room in the `u32` ID spaces. The receiver
//! width must evaluate to `1..=4`. Every operand must be a declared temp, an unprojected
//! parameter/local/temp place, or an assignment-defined value. The producer must first copy
//! constants and projected operands into storage and supply compatible peer/result types.
//! This pass looks up value types across the function; it does not prove block-local use
//! ordering or repair value-ID references when a split moves the call's suffix to a join.
//!
//! Successful sites become lane computations, vector constructors, and ordinary branches.
//! A destination sharing a source's storage base is written only after the source reads;
//! otherwise the final producer may write the destination directly to avoid a copy. Added
//! nodes inherit the call statement's span. The original suffix and terminator move to the
//! last join on a split, and appended blocks are scanned for further deferred calls.
//!
//! Refused sites remain intact with span-bearing issue diagnostics, while successful sites
//! stay rewritten: there is no function-wide rollback. No validation token is produced.
//! The caller must reject errors and run validation before handing MIR to execution;
//! `validate/intrinsic.rs` rejects any survivor as [`crate::DEFERRED_VECTOR_OP_SURVIVED`].
//! Only the supplied function is changed; the type arena is read, with no files, processes,
//! diagnostic rendering, or program execution involved.

use crate::lane_op::{LaneOp, LaneSink, lane_conversion, stored_lane};
use crate::local_ty::operand_ty;
use crate::validate::MirValidationError;
use crate::vector_width::literal_vector_width;
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirConstant, MirFunction, MirIntrinsic, MirOperand, MirPlace, MirPlaceBase,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirUnOp, MirValue, MirValueId, MirValueKind,
    MirVectorOp,
};
use radix_hir::HirStoreSite;
use radix_lexer::Span;
use radix_types::{
    MirCollectionOp, MirComplexOp, MirMathFunction, NumericWidth, Primitive, Type, TypeId,
    TypeTable,
};

/// Issue code for a receiver that is not a vector of evaluable width `1..=4`, or for
/// a vector-producing operation whose declared result is not a vector.
///
/// An operand with no resolvable type uses [`VECTOR_OP_OPERAND_UNRESOLVED`] instead.
/// The refused call remains deferred; this code does not describe a runtime trap.
pub const VECTOR_OP_WIDTH_UNSUPPORTED: &str = "vector_op_width_unsupported";
/// Issue code for `cross` at a receiver width other than three; the call is not rewritten.
pub const VECTOR_CROSS_WIDTH: &str = "vector_cross_width";
/// Issue code for a swizzle pattern whose length differs from the receiver width.
/// Expansion requires a width-preserving swizzle, even if all named lanes exist.
pub const VECTOR_SWIZZLE_WIDTH: &str = "vector_swizzle_width";
/// Issue code for a swizzle lane outside the zero-based receiver range.
/// This is checked only after the pattern length matches the receiver width.
pub const VECTOR_SWIZZLE_LANE: &str = "vector_swizzle_lane";
/// Issue code for any operand that is constant, projected, or missing a type lookup.
/// Expansion needs storage that can be read lane-wise, or a typed value it can copy there.
pub const VECTOR_OP_OPERAND_UNRESOLVED: &str = "vector_op_operand_unresolved";
/// Issue code for a deferred call whose operand count differs from `MirVectorOp::arity`.
/// Arity is checked before operand lookup so later positional accesses are valid.
pub const VECTOR_OP_ARITY: &str = "vector_op_arity";

/// Arithmetic used by vector dot and cross products.
#[derive(Clone, Copy)]
enum ProductOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl ProductOp {
    fn binary(self) -> MirBinOp {
        match self {
            Self::Add => MirBinOp::Add,
            Self::Sub => MirBinOp::Sub,
            Self::Mul => MirBinOp::Mul,
            Self::Div => MirBinOp::Div,
        }
    }

    fn complex(self) -> MirComplexOp {
        match self {
            Self::Add => MirComplexOp::Add,
            Self::Sub => MirComplexOp::Sub,
            Self::Mul => MirComplexOp::Mul,
            Self::Div => MirComplexOp::Div,
        }
    }
}

#[cfg(test)]
#[path = "vector_product_test.rs"]
mod vector_product_test;

/// Strictly greater lengths take the scaling branch; all other lengths take the zero branch.
/// Branching before lane division avoids dividing a near-zero vector by its length.
const NORMALIZE_EPSILON: f64 = 0.000_001;

/// Expand runtime-call [`MirIntrinsic::VectorOp`] sites in one function, in place.
///
/// `types` must resolve the function's semantic/index IDs after shape substitution. Operand
/// and result types must already obey the operation's semantic contract; this pass checks
/// arity, storage resolvability, receiver width, and cross/swizzle restrictions, not every
/// peer type or result-width relation. Shader-stage integer dots are left for KIR lowering
/// and checked by MIR validation instead. Temporary IDs must be dense in allocation order;
/// value IDs must identify unique assignments, and all generated IDs must fit `u32`.
///
/// Inline rewrites preserve the block's terminator. `select` and `normalized` append blocks
/// and move the remaining statements/terminator to a final join. Cross-block data must use
/// locals or temps: the pass does not repair value-ID uses in the moved suffix. A missing
/// destination discards the result but still emits the operation's computations. Newly
/// generated nodes carry the original statement span; no companion type metadata is added.
///
/// # Errors
/// Returns one [`MirValidationError`] per refused site, in traversal order, with the issue
/// codes defined in this module. Empty means every eligible site expanded, not that the
/// resulting function passed validation. Refused sites are untouched; successful sites,
/// appended temps, and block splits are not rolled back. Validate before consuming output.
///
/// # Panics
/// Can panic on out-of-range type/index IDs or, with overflow checks enabled, exhausted
/// value/block ID arithmetic. Cyclic alias or index graphs are not detected.
#[must_use]
pub fn expand_vector_ops(types: &TypeTable, function: &mut MirFunction) -> Vec<MirValidationError> {
    let mut errors = Vec::new();
    let mut next_value = next_value_id(function);
    let mut block = 0;
    while block < function.blocks.len() {
        let mut index = 0;
        while index < function.blocks[block].statements.len() {
            let Some(site) = Site::of(&function.blocks[block].statements[index]) else {
                index += 1;
                continue;
            };
            match expand_site(types, function, &mut next_value, block, index, &site) {
                Ok(Expansion::Inline(count)) => index += count,
                // A split moved the rest of this block into an appended join
                // block, so scanning of this block stops here; the moved
                // statements (and any sites among them) are picked up when
                // the block loop reaches the join.
                Ok(Expansion::Split) => break,
                Err(error) => {
                    errors.push(error);
                    index += 1;
                }
            }
        }
        block += 1;
    }
    errors
}

/// One deferred call site, copied out before mutation so block rewrites cannot invalidate
/// its inputs. `destination == None` means the operation's result is discarded.
struct Site {
    op: MirVectorOp,
    args: Vec<MirOperand>,
    destination: Option<MirPlace>,
    return_ty: MirType,
    span: Span,
}

impl Site {
    /// Recognize a runtime-call statement that carries a `VectorOp`; all other statements
    /// return `None` without modification. Copying the site releases the block's borrow.
    fn of(statement: &MirStatement) -> Option<Self> {
        let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
            return None;
        };
        let MirIntrinsic::VectorOp(op) = &call.intrinsic else {
            return None;
        };
        Some(Self {
            op: op.clone(),
            args: call.args.clone(),
            destination: destination.clone(),
            return_ty: call.return_ty,
            span: statement.span,
        })
    }
}

/// How one site's expansion landed.
enum Expansion {
    /// The call became this many statements in its own block.
    Inline(usize),
    /// The call split its block; the rest of the block moved to a join block.
    Split,
}

/// What the lane builders need to know about one site.
struct Shape {
    /// Literal receiver width, in `1..=4`.
    width: u8,
    /// The type of one lane of the result.
    element: MirType,
}

/// A receiver or peer operand, resolved to lane-readable storage.
enum Source {
    /// Storage already readable lane-wise: an unprojected place.
    Place(MirPlace),
    /// A statement-defined value: copied into a temp before lane reads.
    Value(MirOperand, MirType),
}

/// Attach a stable issue code and message to a site's span.
fn site_error(site: &Site, issue: &'static str, message: &'static str) -> MirValidationError {
    MirValidationError::with_issue(site.span, issue, message)
}

/// The operand-shape refusal: no lane-readable storage.
fn unresolved(site: &Site) -> MirValidationError {
    site_error(
        site,
        VECTOR_OP_OPERAND_UNRESOLVED,
        "vector op operand is not a temp, plain place or value",
    )
}

/// Rewrite one site in place.
///
/// Phases: reject wrong arity, resolve every operand to lane-readable storage, then take
/// the receiver type from the first operand and resolve width/result element. Cross and
/// swizzle restrictions are checked before allocating anything, so every error leaves the
/// site and function untouched. Only then build the lane statements and splice them in or
/// split the block (`select`, `normalized`). Other semantic type relations are assumed.
fn expand_site(
    types: &TypeTable,
    function: &mut MirFunction,
    next_value: &mut u32,
    block: usize,
    index: usize,
    site: &Site,
) -> Result<Expansion, MirValidationError> {
    if function.shader_stage.is_some() && matches!(site.op, MirVectorOp::IntDot { .. }) {
        return Ok(Expansion::Inline(1));
    }
    if site.args.len() != site.op.arity() {
        return Err(site_error(
            site,
            VECTOR_OP_ARITY,
            "vector op operand count differs from its arity",
        ));
    }
    let mut sources = Vec::with_capacity(site.args.len());
    let mut operand_tys = Vec::with_capacity(site.args.len());
    let mut receiver_ty = None;
    for arg in &site.args {
        let (source, ty) = resolve_source(function, arg).ok_or_else(|| unresolved(site))?;
        receiver_ty.get_or_insert(ty);
        operand_tys.push(ty);
        sources.push(source);
    }
    let receiver_ty = receiver_ty.ok_or_else(|| unresolved(site))?;
    let shape = resolve_shape(types, site, receiver_ty)?;
    if matches!(site.op, MirVectorOp::IntDot { .. }) && shape.width != 4 {
        return Err(site_error(
            site,
            VECTOR_OP_WIDTH_UNSUPPORTED,
            "vector dot4 requires width 4",
        ));
    }
    if let MirVectorOp::IntDot { a_signed, b_signed } = site.op {
        for (ty, signed) in operand_tys.iter().zip([a_signed, b_signed]) {
            let Type::Vector(element, width) = unalias(types, ty.semantic_id()) else {
                return Err(unresolved(site));
            };
            if literal_vector_width(*width, types) != Some(4) {
                return Err(site_error(
                    site,
                    VECTOR_OP_WIDTH_UNSUPPORTED,
                    "vector dot4 requires width 4",
                ));
            }
            let expected = if signed {
                NumericWidth::I8
            } else {
                NumericWidth::U8
            };
            if !matches!(unalias(types, *element), Type::SizedNumeric(Primitive::Int, actual) if *actual == expected)
            {
                return Err(unresolved(site));
            }
        }
        if !matches!(
            unalias(types, site.return_ty.semantic_id()),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
        ) {
            return Err(unresolved(site));
        }
    }
    if matches!(site.op, MirVectorOp::Cross) && shape.width != 3 {
        return Err(site_error(
            site,
            VECTOR_CROSS_WIDTH,
            "vector cross requires width 3",
        ));
    }
    if let MirVectorOp::Swizzle(lanes) = &site.op {
        check_swizzle(site, lanes, shape.width)?;
    }

    let mut head = Lanes::new(&mut function.temps, next_value, site.span, types);
    let places: Vec<MirPlace> = sources
        .into_iter()
        .map(|source| match source {
            Source::Place(place) => place,
            Source::Value(operand, ty) => {
                let temp = head.temp(ty);
                head.assign(MirPlace::temp(temp), operand, ty);
                MirPlace::temp(temp)
            }
        })
        .collect();
    let lhs = &places[0];
    // Comparing storage bases is deliberately conservative: even disjoint projections of
    // one base must finish their reads first. A different base allows the final producer
    // to target the destination without a redundant aggregate copy.
    let direct = site
        .destination
        .as_ref()
        .filter(|destination| places.iter().all(|source| source.base != destination.base));
    // Binary ops always carry a peer (arity checked above); unary ops ignore it.
    let rhs = places.get(1).unwrap_or(lhs);

    let result = match &site.op {
        MirVectorOp::Elementwise { op, checked } => {
            let lane_op = LaneOp {
                op: *op,
                checked: *checked,
                lane_tys: (
                    lane_ty(types, operand_tys[0]),
                    lane_ty(types, operand_tys[1]),
                ),
                element: shape.element,
                types,
            };
            elementwise(&mut head, lhs, rhs, shape.width, &lane_op, site.return_ty)
        }
        MirVectorOp::ElementwiseScalar {
            op,
            scalar_first,
            checked,
        } => {
            let (vector_lane, scalar_lane) = (
                lane_ty(types, operand_tys[0]),
                lane_ty(types, operand_tys[1]),
            );
            let lane_op = LaneOp {
                op: *op,
                checked: *checked,
                lane_tys: if *scalar_first {
                    (scalar_lane, vector_lane)
                } else {
                    (vector_lane, scalar_lane)
                },
                element: shape.element,
                types,
            };
            elementwise_scalar(
                &mut head,
                lhs,
                &MirOperand::Place(rhs.clone()),
                shape.width,
                (&lane_op, *scalar_first),
                site.return_ty,
            )
        }
        MirVectorOp::Negate { checked } => negate(
            &mut head,
            lhs,
            shape.width,
            *checked,
            shape.element,
            site.return_ty,
        ),
        MirVectorOp::Math(function) => {
            let op = match function {
                MirMathFunction::Abs => MirCollectionOp::Absolute,
                other => MirCollectionOp::ScalarMath(*other),
            };
            math_lanes(
                &mut head,
                lhs,
                shape.width,
                op,
                shape.element,
                site.return_ty,
            )
        }
        MirVectorOp::Ldexp => ldexp_lanes(
            &mut head,
            lhs,
            rhs,
            is_vector_ty(types, operand_tys[1]),
            shape.width,
            shape.element,
            site.return_ty,
        ),
        MirVectorOp::Fma => {
            let [a, b, c] = places.as_slice() else {
                return Err(site_error(
                    site,
                    VECTOR_OP_ARITY,
                    "vector fma requires three operands",
                ));
            };
            fma_lanes(
                &mut head,
                a,
                b,
                c,
                shape.width,
                shape.element,
                site.return_ty,
            )
        }
        MirVectorOp::Not => not_lanes(&mut head, lhs, shape.width, shape.element, site.return_ty),
        MirVectorOp::Select => {
            let split = SelectSplit {
                block,
                index,
                shape: &shape,
                site,
                picks: [
                    is_vector_ty(types, operand_tys[1]),
                    is_vector_ty(types, operand_tys[2]),
                ],
                mask_lane: lane_ty(types, operand_tys[0]),
            };
            select(&mut function.blocks, head, &places, &split);
            return Ok(Expansion::Split);
        }
        MirVectorOp::IntDot { .. } => int_dot(
            &mut head,
            lhs,
            rhs,
            [
                lane_ty(types, operand_tys[0]),
                lane_ty(types, operand_tys[1]),
            ],
            site.return_ty,
        ),
        MirVectorOp::Dot => dot(&mut head, lhs, rhs, shape.width, shape.element),
        MirVectorOp::Cross => cross(&mut head, lhs, rhs, shape.element, site.return_ty),
        MirVectorOp::Norm => norm_lanes(&mut head, lhs, shape.width, shape.element),
        MirVectorOp::Count => MirOperand::Constant(MirConstant::Int(i64::from(shape.width))),
        MirVectorOp::Create => crea(&mut head, shape.width, shape.element, site.return_ty, types),
        MirVectorOp::Swizzle(lanes) => swizzle(&mut head, lhs, lanes, site.return_ty),
        MirVectorOp::Normalized => {
            let split = NormalizedSplit {
                block,
                index,
                shape: &shape,
                site,
                types,
            };
            normalized(&mut function.blocks, head, lhs, &split, direct);
            return Ok(Expansion::Split);
        }
    };
    if let Some(destination) = &site.destination
        && (direct.is_none() || !head.retarget(&result, destination))
    {
        head.assign(destination.clone(), result, site.return_ty);
    }
    let statements = head.statements;
    let count = statements.len();
    function.blocks[block]
        .statements
        .splice(index..=index, statements);
    Ok(Expansion::Inline(count))
}

/// Resolve one operand to lane-readable storage and its type.
///
/// Temps and unprojected places are read directly; a statement-defined value
/// is marked for a copy into a temp. A projected place or a constant has no
/// lane-readable storage here (`None`): the producer is expected to have
/// copied each such operand into a temp first. Value-type lookup scans the function's
/// assignments; visibility and definition ordering must be checked separately by validation.
fn resolve_source(function: &MirFunction, arg: &MirOperand) -> Option<(Source, MirType)> {
    match arg {
        MirOperand::Place(place) if place.projections.is_empty() => {
            let ty = operand_ty(function, arg)?;
            Some((Source::Place(place.clone()), ty))
        }
        MirOperand::Temp(temp) => Some((
            Source::Place(MirPlace::temp(*temp)),
            function.temp_ty(*temp)?,
        )),
        MirOperand::Value(_) => {
            let ty = operand_ty(function, arg)?;
            Some((Source::Value(arg.clone(), ty), ty))
        }
        MirOperand::Place(_) | MirOperand::Constant(_) => None,
    }
}

/// Peel same-table aliases to the underlying type row; alias chains must be acyclic.
/// Access wrappers are not removed by this helper.
fn unalias(types: &TypeTable, mut ty: TypeId) -> &Type {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            other => return other,
        }
    }
}

/// The literal width and result element of a site.
///
/// The width comes from the receiver type and must be a literal in `1..=4`.
/// The element comes from the result type when the op returns a vector - the
/// result element is not always the receiver's (a comparison lane is
/// `bivalens`) - and is the result type itself for the scalar results of
/// `dot`, `norm`, and `count`. A non-vector receiver or non-vector vector result also uses
/// the width-unsupported diagnostic. The result vector's width is not compared with the
/// receiver here; compatible peer/result widths are a producer obligation.
fn resolve_shape(
    types: &TypeTable,
    site: &Site,
    receiver_ty: MirType,
) -> Result<Shape, MirValidationError> {
    let unsupported = || {
        site_error(
            site,
            VECTOR_OP_WIDTH_UNSUPPORTED,
            "vector op width is not a literal in 1..=4",
        )
    };
    let Type::Vector(_, width_index) = unalias(types, receiver_ty.semantic_id()) else {
        return Err(unsupported());
    };
    let width = literal_vector_width(*width_index, types)
        .filter(|width| (1..=4).contains(width))
        .ok_or_else(unsupported)?;
    let element = if site.op.returns_vector() {
        match unalias(types, site.return_ty.semantic_id()) {
            Type::Vector(element, _) => MirType::semantic(*element),
            _ => return Err(unsupported()),
        }
    } else {
        site.return_ty
    };
    Ok(Shape { width, element })
}

/// A swizzle pattern must name exactly one source lane per result lane, and
/// each named lane must exist in the receiver.
fn check_swizzle(site: &Site, lanes: &[u8], width: u8) -> Result<(), MirValidationError> {
    if lanes.len() != usize::from(width) {
        return Err(site_error(
            site,
            VECTOR_SWIZZLE_WIDTH,
            "vector swizzle pattern length differs from the receiver width",
        ));
    }
    if lanes.iter().any(|lane| *lane >= width) {
        return Err(site_error(
            site,
            VECTOR_SWIZZLE_LANE,
            "vector swizzle lane is not below the receiver width",
        ));
    }
    Ok(())
}

/// One past the largest assignment-defined value ID, or zero for no assignments.
/// This reserves one counter across all generated blocks so later rewrites cannot reuse
/// a newly minted value ID. The caller must leave room for unchecked `u32` increments.
fn next_value_id(function: &MirFunction) -> u32 {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value, .. } => Some(value.id.0 + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// Statement builder sharing a function's temp table and a function-wide value-ID counter.
/// Each builder owns only its pending statements; forks share allocation but not output.
struct Lanes<'a> {
    temps: &'a mut Vec<MirTemp>,
    next_value: &'a mut u32,
    statements: Vec<MirStatement>,
    span: Span,
    types: &'a TypeTable,
}

impl<'a> Lanes<'a> {
    /// Start a statement buffer whose synthesized nodes inherit one source site's span.
    fn new(
        temps: &'a mut Vec<MirTemp>,
        next_value: &'a mut u32,
        span: Span,
        types: &'a TypeTable,
    ) -> Self {
        Self {
            temps,
            next_value,
            statements: Vec::new(),
            span,
            types,
        }
    }

    /// A builder for another block that shares this one's temps and ids.
    fn fork(&mut self) -> Lanes<'_> {
        Lanes {
            temps: &mut *self.temps,
            next_value: &mut *self.next_value,
            statements: Vec::new(),
            span: self.span,
            types: self.types,
        }
    }

    /// Append a fresh temp, using the pre-append table length as its ID.
    /// Existing temps must use dense allocation-order IDs. A length outside `u32` maps to
    /// `u32::MAX` rather than reporting exhaustion; callers must stay below that limit.
    fn temp(&mut self, ty: MirType) -> MirTempId {
        let id = MirTempId(u32::try_from(self.temps.len()).unwrap_or(u32::MAX));
        self.temps.push(MirTemp {
            id,
            ty,
            span: self.span,
        });
        id
    }

    /// Allocate a value ID shared by all builders, including forks for distinct CFG blocks.
    /// The counter must not overflow; no exhaustion diagnostic is generated.
    fn value(&mut self, kind: MirValueKind, ty: MirType) -> MirValue {
        let id = MirValueId(*self.next_value);
        *self.next_value += 1;
        MirValue {
            id,
            kind,
            ty,
            span: self.span,
        }
    }

    /// Append `place = operand` as a plain operand assignment.
    fn assign(&mut self, place: MirPlace, operand: MirOperand, ty: MirType) {
        let value = self.value(MirValueKind::Operand(operand), ty);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Assign { place, value },
            span: self.span,
        });
    }

    /// Append `temp = value` and return the temp as the readable result.
    fn assign_temp(&mut self, kind: MirValueKind, ty: MirType) -> MirOperand {
        let temp = self.temp(ty);
        let value = self.value(kind, ty);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(temp),
                value,
            },
            span: self.span,
        });
        MirOperand::Temp(temp)
    }

    /// `lhs op rhs` into a fresh temp.
    fn binary(
        &mut self,
        op: MirBinOp,
        lhs: MirOperand,
        rhs: MirOperand,
        ty: MirType,
    ) -> MirOperand {
        self.assign_temp(MirValueKind::Binary { op, lhs, rhs }, ty)
    }

    /// Products and sums over complex lanes use the scalar complex intrinsic.
    fn product_binary(
        &mut self,
        op: ProductOp,
        lhs: MirOperand,
        rhs: MirOperand,
        ty: MirType,
    ) -> MirOperand {
        if self.types.complex_component(ty.semantic_id()).is_some() {
            self.lane_call(MirIntrinsic::Complex(op.complex()), vec![lhs, rhs], ty)
        } else {
            self.binary(op.binary(), lhs, rhs, ty)
        }
    }

    /// Redirect the last producer of fresh temp `result` to `destination` and remove that
    /// temp's declaration. Only a trailing assignment/constructor of the last allocated temp
    /// can be retargeted; otherwise return `false` without changing either buffer. The caller
    /// must rule out overlap with pending source reads before attempting this optimization.
    fn retarget(&mut self, result: &MirOperand, destination: &MirPlace) -> bool {
        let MirOperand::Temp(fresh) = result else {
            return false;
        };
        let Some(last) = self.statements.last_mut() else {
            return false;
        };
        let defined = match &mut last.kind {
            MirStatementKind::Assign { place, .. } => place,
            MirStatementKind::Construct { destination, .. } => destination,
            _ => return false,
        };
        if *defined != MirPlace::temp(*fresh)
            || self.temps.last().map(|temp| temp.id) != Some(*fresh)
        {
            return false;
        }
        *defined = destination.clone();
        self.temps.pop();
        true
    }

    /// Build a `construct vector` over the lane operands into a fresh temp.
    fn construct_vector(&mut self, lanes: Vec<MirOperand>, ty: MirType) -> MirOperand {
        let temp = self.temp(ty);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(temp),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Vector,
                    ty,
                    fields: MirAggregateFields::Ordered(
                        lanes.into_iter().map(MirAggregateItem::Operand).collect(),
                    ),
                },
            },
            span: self.span,
        });
        MirOperand::Temp(temp)
    }
}

// Keep scalar operator policy in `lane_op`; this implementation only chooses how scalar
// values, conversions, and runtime calls get stored in the expansion's pending statements.
impl LaneSink for Lanes<'_> {
    fn lane_binary(
        &mut self,
        op: MirBinOp,
        lhs: MirOperand,
        rhs: MirOperand,
        ty: MirType,
    ) -> MirOperand {
        self.binary(op, lhs, rhs, ty)
    }

    fn lane_read(&mut self, operand: MirOperand, ty: MirType) -> MirOperand {
        self.assign_temp(MirValueKind::Operand(operand), ty)
    }

    fn lane_convert(
        &mut self,
        value: MirOperand,
        source: MirType,
        target: MirType,
        store: Option<HirStoreSite>,
    ) -> MirOperand {
        self.lane_call(
            MirIntrinsic::Convert(lane_conversion(source, target, store)),
            vec![value],
            target,
        )
    }

    fn lane_call(
        &mut self,
        intrinsic: MirIntrinsic,
        args: Vec<MirOperand>,
        ty: MirType,
    ) -> MirOperand {
        let temp = self.temp(ty);
        self.statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(temp)),
                call: MirRuntimeCall {
                    intrinsic,
                    args,
                    return_ty: ty,
                },
            },
            span: self.span,
        });
        MirOperand::Temp(temp)
    }
}

/// The operand reading one lane of a place: the place with a `VectorLane`
/// projection appended.
fn lane(place: &MirPlace, lane: u8) -> MirOperand {
    let mut projections = place.projections.clone();
    projections.push(MirProjection::VectorLane(lane));
    MirOperand::Place(MirPlace {
        base: match place.base {
            MirPlaceBase::Local(id) => MirPlaceBase::Local(id),
            MirPlaceBase::Temp(id) => MirPlaceBase::Temp(id),
        },
        projections,
    })
}

/// The type of one lane of an operand: the element of a vector, the type of
/// a scalar. Aliases and at most one access marker are peeled for classification;
/// scalar fallback preserves the original `MirType`, while a vector lane is semantic-only.
fn lane_ty(types: &TypeTable, ty: MirType) -> MirType {
    match types.get(types.peel_access_marker(ty.semantic_id()).1) {
        Type::Vector(element, _) => MirType::semantic(*element),
        _ => ty,
    }
}

/// Lane-wise binary over two vectors of the same width.
fn elementwise(
    b: &mut Lanes<'_>,
    lhs: &MirPlace,
    rhs: &MirPlace,
    width: u8,
    op: &LaneOp<'_>,
    vector: MirType,
) -> MirOperand {
    let fields = (0..width)
        .map(|i| op.apply(b, lane(lhs, i), lane(rhs, i)))
        .collect();
    b.construct_vector(fields, vector)
}

/// Each lane against one scalar: `lane op scalar`, or `scalar op lane` when
/// the scalar was written first. A new vector; the operands are not touched.
/// A `checked` operator stores each lane under the element with the integer
/// store trap.
fn elementwise_scalar(
    b: &mut Lanes<'_>,
    vector: &MirPlace,
    scalar: &MirOperand,
    width: u8,
    (op, scalar_first): (&LaneOp<'_>, bool),
    result: MirType,
) -> MirOperand {
    let fields = (0..width)
        .map(|i| {
            if scalar_first {
                op.apply(b, scalar.clone(), lane(vector, i))
            } else {
                op.apply(b, lane(vector, i), scalar.clone())
            }
        })
        .collect();
    b.construct_vector(fields, result)
}

/// Each lane negated into fresh storage; `checked` applies the same element-store conversion
/// as `elementwise_scalar`, so the range check follows computation rather than narrowing it.
fn negate(
    b: &mut Lanes<'_>,
    vector: &MirPlace,
    width: u8,
    checked: bool,
    element: MirType,
    result: MirType,
) -> MirOperand {
    let fields = (0..width)
        .map(|i| {
            let value = b.assign_temp(
                MirValueKind::Unary {
                    op: MirUnOp::Neg,
                    operand: lane(vector, i),
                },
                element,
            );
            stored_lane(b, value, element, checked)
        })
        .collect();
    b.construct_vector(fields, result)
}

/// Each lane through its cataloged scalar math collection call into fresh
/// storage. `Abs` lifts as `Absolute` (integer lanes included); the other
/// functions are float-only and lift as `ScalarMath` of the same function.
fn math_lanes(
    b: &mut Lanes<'_>,
    vector: &MirPlace,
    width: u8,
    op: MirCollectionOp,
    element: MirType,
    result: MirType,
) -> MirOperand {
    let fields = (0..width)
        .map(|i| b.lane_call(MirIntrinsic::Collection(op), vec![lane(vector, i)], element))
        .collect();
    b.construct_vector(fields, result)
}

/// Lane-wise `x.ldexp(k)` over a float vector and either a scalar integer
/// exponent or a same-width integer vector of exponents.
fn ldexp_lanes(
    b: &mut Lanes<'_>,
    vector: &MirPlace,
    exponent: &MirPlace,
    exponent_is_vector: bool,
    width: u8,
    element: MirType,
    result: MirType,
) -> MirOperand {
    let fields = (0..width)
        .map(|i| {
            let exp_operand = if exponent_is_vector {
                lane(exponent, i)
            } else {
                MirOperand::Place(exponent.clone())
            };
            b.lane_call(
                MirIntrinsic::Collection(MirCollectionOp::Ldexp),
                vec![lane(vector, i), exp_operand],
                element,
            )
        })
        .collect();
    b.construct_vector(fields, result)
}

/// Lane-wise fused multiply-add `a.fma(b, c)` over three equal-width float vectors.
fn fma_lanes(
    b: &mut Lanes<'_>,
    a: &MirPlace,
    mul: &MirPlace,
    add: &MirPlace,
    width: u8,
    element: MirType,
    result: MirType,
) -> MirOperand {
    let fields = (0..width)
        .map(|i| {
            b.lane_call(
                MirIntrinsic::Collection(MirCollectionOp::Fma),
                vec![lane(a, i), lane(mul, i), lane(add, i)],
                element,
            )
        })
        .collect();
    b.construct_vector(fields, result)
}

/// `(lhs_a, rhs_a, lhs_b, rhs_b)` per result lane: `l[a]*r[a'] - l[b]*r[b']`.
const CROSS_LANES: [(u8, u8, u8, u8); 3] = [(1, 2, 2, 1), (2, 0, 0, 2), (0, 1, 1, 0)];

/// The 3-lane cross product from the fixed lane pairs of `CROSS_LANES`.
fn cross(
    b: &mut Lanes<'_>,
    lhs: &MirPlace,
    rhs: &MirPlace,
    element: MirType,
    vector: MirType,
) -> MirOperand {
    let fields = CROSS_LANES
        .into_iter()
        .map(|(lhs_a, rhs_a, lhs_b, rhs_b)| {
            let a = b.product_binary(ProductOp::Mul, lane(lhs, lhs_a), lane(rhs, rhs_a), element);
            let c = b.product_binary(ProductOp::Mul, lane(lhs, lhs_b), lane(rhs, rhs_b), element);
            b.product_binary(ProductOp::Sub, a, c, element)
        })
        .collect();
    b.construct_vector(fields, vector)
}

/// The inner product: emit all lane multiplications in increasing lane order, then a
/// left-associated addition chain. No reassociation or widened accumulation is performed.
fn dot(
    b: &mut Lanes<'_>,
    lhs: &MirPlace,
    rhs: &MirPlace,
    width: u8,
    element: MirType,
) -> MirOperand {
    let mut products = (0..width)
        .map(|i| b.product_binary(ProductOp::Mul, lane(lhs, i), lane(rhs, i), element))
        .collect::<Vec<_>>()
        .into_iter();
    // Width is at least 1, so the first product exists.
    let mut sum = products
        .next()
        .unwrap_or(MirOperand::Constant(MirConstant::Float(0.0)));
    for product in products {
        sum = b.product_binary(ProductOp::Add, sum, product, element);
    }
    sum
}

/// Widen each byte according to its source type before multiplying and accumulating.
fn int_dot(
    b: &mut Lanes<'_>,
    lhs: &MirPlace,
    rhs: &MirPlace,
    source: [MirType; 2],
    result: MirType,
) -> MirOperand {
    let a = b.lane_convert(lane(lhs, 0), source[0], result, None);
    let c = b.lane_convert(lane(rhs, 0), source[1], result, None);
    let mut sum = b.binary(MirBinOp::Mul, a, c, result);
    for i in 1..4 {
        let a = b.lane_convert(lane(lhs, i), source[0], result, None);
        let c = b.lane_convert(lane(rhs, i), source[1], result, None);
        let product = b.binary(MirBinOp::Mul, a, c, result);
        sum = b.binary(MirBinOp::Add, sum, product, result);
    }
    sum
}

/// `||v|| = sqrt(dot(v, v))`.
fn norm_lanes(b: &mut Lanes<'_>, vector: &MirPlace, width: u8, element: MirType) -> MirOperand {
    let sum_squares = dot(b, vector, vector, width, element);
    b.assign_temp(
        MirValueKind::Unary {
            op: MirUnOp::Sqrt,
            operand: sum_squares,
        },
        element,
    )
}

/// The `crea` method: a fresh vector whose every lane is the element zero.
fn crea(
    b: &mut Lanes<'_>,
    width: u8,
    element: MirType,
    vector: MirType,
    types: &TypeTable,
) -> MirOperand {
    let fields = (0..width)
        .map(|_| {
            b.assign_temp(
                MirValueKind::Operand(MirOperand::Constant(numeric_zero_constant(
                    element.semantic_id(),
                    types,
                ))),
                element,
            )
        })
        .collect();
    b.construct_vector(fields, vector)
}

/// Numeric zero for the element's literal category: `0.0` for bare/sized `float`, `0` otherwise.
///
/// Follows aliases in `types`; the caller must provide a valid same-table `element` with an
/// acyclic alias chain. This returns an untyped [`MirConstant`], not a typed assignment or
/// conversion. Non-floating and even non-numeric types select integer zero, so callers must
/// ensure that zero is a valid fill for their destination. The lowerer also uses this rule
/// for padded tensor-conversion slots; no arena nodes are allocated or diagnostics emitted.
///
/// # Panics
/// Panics if a visited type ID is out of bounds for `types`.
#[must_use]
pub fn numeric_zero_constant(element: TypeId, types: &TypeTable) -> MirConstant {
    match unalias(types, element) {
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            MirConstant::Float(0.0)
        }
        _ => MirConstant::Int(0),
    }
}

/// A pure lane permutation: result lane `i` reads the named source lane.
fn swizzle(b: &mut Lanes<'_>, source: &MirPlace, lanes: &[u8], vector: MirType) -> MirOperand {
    let fields = lanes.iter().map(|index| lane(source, *index)).collect();
    b.construct_vector(fields, vector)
}

/// Each lane boolean-negated, as a new vector.
fn not_lanes(
    b: &mut Lanes<'_>,
    vector: &MirPlace,
    width: u8,
    element: MirType,
    result: MirType,
) -> MirOperand {
    let fields = (0..width)
        .map(|i| {
            b.assign_temp(
                MirValueKind::Unary {
                    op: MirUnOp::Not,
                    operand: lane(vector, i),
                },
                element,
            )
        })
        .collect();
    b.construct_vector(fields, result)
}

/// Whether a type is a vector (aliases peeled): a select operand is a vector
/// or a scalar that every lane shares.
fn is_vector_ty(types: &TypeTable, ty: MirType) -> bool {
    matches!(unalias(types, ty.semantic_id()), Type::Vector(..))
}

/// One past the largest existing block ID, or zero for no blocks. Splits allocate starting
/// at this base rather than using vector length because incoming block IDs may be sparse.
/// The whole appended range must fit `u32`; exhaustion is not diagnosed.
fn fresh_block_base(blocks: &[MirBlock]) -> u32 {
    blocks
        .iter()
        .map(|existing| existing.id.0 + 1)
        .max()
        .unwrap_or(0)
}

/// Context for a per-lane selection split; borrows the site while the block vector changes.
struct SelectSplit<'a> {
    /// Block index of the call being split.
    block: usize,
    /// Statement index of the call within its block.
    index: usize,
    /// Concrete receiver width and result element used for all selected lane temps.
    shape: &'a Shape,
    /// Original call, including the optional output place and inherited source span.
    site: &'a Site,
    /// Whether the then and else operands are vectors (else one shared scalar).
    picks: [bool; 2],
    /// Lane type of the mask operand.
    mask_lane: MirType,
}

/// One lane's pick: the lane of a vector operand, or the shared scalar.
fn picked_lane(place: &MirPlace, is_vector: bool, index: u8) -> MirOperand {
    if is_vector {
        lane(place, index)
    } else {
        MirOperand::Place(place.clone())
    }
}

/// `mask ✓ then ✗ else` over a bool vector: result lane `i` is the then lane
/// when the mask lane is true, else the else lane; a scalar operand feeds every
/// lane. Both branches are already evaluated values, so only the pick
/// branches. The call's block splits once per lane into a then block, an else
/// block and a join; the last join builds the result vector, assigns the
/// destination and takes everything that followed the call, including the
/// original terminator.
fn select(
    blocks: &mut Vec<MirBlock>,
    mut head: Lanes<'_>,
    places: &[MirPlace],
    split: &SelectSplit<'_>,
) {
    let SelectSplit {
        block,
        index,
        shape,
        site,
        picks,
        mask_lane,
    } = *split;
    let (width, element, vector_ty, span) = (shape.width, shape.element, site.return_ty, site.span);
    let results: Vec<MirTempId> = (0..width).map(|_| head.temp(element)).collect();

    // Branch arms communicate through declared temps, not value IDs: value definitions are
    // block-local to the validator. Only the selected source is read in each lane's arm.
    let mut reads: Vec<(Vec<MirStatement>, MirOperand)> = Vec::new();
    let mut arms: Vec<[Vec<MirStatement>; 2]> = Vec::new();
    for i in 0..width {
        let mut read = head.fork();
        let condition = read.assign_temp(MirValueKind::Operand(lane(&places[0], i)), mask_lane);
        reads.push((read.statements, condition));
        let mut pair = [Vec::new(), Vec::new()];
        for (slot, statements) in pair.iter_mut().enumerate() {
            let mut arm = head.fork();
            let source = picked_lane(&places[slot + 1], picks[slot], i);
            arm.assign(MirPlace::temp(results[usize::from(i)]), source, element);
            *statements = arm.statements;
        }
        arms.push(pair);
    }
    let final_statements = {
        let mut b = head.fork();
        let fields = results.iter().map(|id| MirOperand::Temp(*id)).collect();
        let result = b.construct_vector(fields, vector_ty);
        if let Some(destination) = &site.destination {
            b.assign(destination.clone(), result, vector_ty);
        }
        b.statements
    };

    let first_new = fresh_block_base(blocks);
    // Lane `i` owns the ids `then = 3i`, `else = 3i + 1`, `join = 3i + 2`.
    let ids = |lane_index: u8| {
        let base = first_new + u32::from(lane_index) * 3;
        (MirBlockId(base), MirBlockId(base + 1), MirBlockId(base + 2))
    };
    let branch = |condition: MirOperand, lane_index: u8| {
        let (then_block, else_block, _) = ids(lane_index);
        MirTerminator {
            kind: MirTerminatorKind::Branch {
                condition,
                then_block,
                else_block,
            },
            span,
        }
    };

    let mut tail = blocks[block].statements.split_off(index);
    // The call statement itself is dropped; everything after it belongs to
    // the final join block.
    tail.remove(0);
    let original_terminator = blocks[block].terminator.clone();
    blocks[block].statements.extend(head.statements);
    let mut reads = reads.into_iter();
    let Some((first_read, first_condition)) = reads.next() else {
        return;
    };
    blocks[block].statements.extend(first_read);
    blocks[block].terminator = branch(first_condition, 0);

    let mut pending_reads: Vec<Option<(Vec<MirStatement>, MirOperand)>> = reads.map(Some).collect();
    for (i, [then_statements, else_statements]) in (0..width).zip(arms) {
        let (then_id, else_id, join_id) = ids(i);
        let goto_join = || MirTerminator {
            kind: MirTerminatorKind::Goto(join_id),
            span,
        };
        blocks.push(MirBlock {
            id: then_id,
            statements: then_statements,
            terminator: goto_join(),
            span,
        });
        blocks.push(MirBlock {
            id: else_id,
            statements: else_statements,
            terminator: goto_join(),
            span,
        });
        // Lane `i`'s join either reads lane `i + 1`'s mask (branching again)
        // or, after the last lane, builds the result vector and takes the
        // call's tail plus the original terminator.
        let (statements, terminator) = if let Some((read, condition)) =
            pending_reads.get_mut(usize::from(i)).and_then(Option::take)
        {
            (read, branch(condition, i + 1))
        } else {
            let mut last = final_statements.clone();
            last.append(&mut tail);
            (last, original_terminator.clone())
        };
        blocks.push(MirBlock {
            id: join_id,
            statements,
            terminator,
            span,
        });
    }
}

/// Context for normalization's scale/zero split after the receiver width is known.
struct NormalizedSplit<'a> {
    /// Block index of the call being split.
    block: usize,
    /// Statement index of the call within its block.
    index: usize,
    /// Receiver width and the floating-point result element used for length arithmetic.
    shape: &'a Shape,
    /// Original call and optional output place.
    site: &'a Site,
    /// Same arena as the function, used for the boolean condition and element zero.
    types: &'a TypeTable,
}

/// Build a unit vector only when its length is strictly greater than `NORMALIZE_EPSILON`;
/// the other branch yields zero. The condition is emitted before any lane division, so
/// small lengths do not evaluate the scaling arm. The head retains the prefix and branches
/// to scale/zero blocks; a join takes any required output copy, the original suffix, and
/// the original terminator. Length and result travel through temps across those edges.
fn normalized(
    blocks: &mut Vec<MirBlock>,
    mut head: Lanes<'_>,
    vector: &MirPlace,
    split: &NormalizedSplit<'_>,
    direct: Option<&MirPlace>,
) {
    let NormalizedSplit {
        block,
        index,
        shape,
        site,
        types,
    } = *split;
    let (width, element, vector_ty, span) = (shape.width, shape.element, site.return_ty, site.span);

    let length = norm_lanes(&mut head, vector, width, element);
    let epsilon = MirOperand::Constant(MirConstant::Float(NORMALIZE_EPSILON));
    let nonzero = head.assign_temp(
        MirValueKind::Binary {
            op: MirBinOp::Gt,
            lhs: length.clone(),
            rhs: epsilon,
        },
        MirType::semantic(types.primitive(Primitive::Bool)),
    );
    // Both arms write one place: the destination when no lane read can see
    // it, otherwise a fresh temp that the join copies to the destination.
    let result_place = match direct {
        Some(destination) => destination.clone(),
        None => MirPlace::temp(head.temp(vector_ty)),
    };

    let scale_statements = {
        let mut b = head.fork();
        let scaled = (0..width)
            .map(|i| b.product_binary(ProductOp::Div, lane(vector, i), length.clone(), element))
            .collect();
        let scaled = b.construct_vector(scaled, vector_ty);
        b.assign(result_place.clone(), scaled, vector_ty);
        b.statements
    };
    let zero_statements = {
        let mut b = head.fork();
        let zeros = crea(&mut b, width, element, vector_ty, types);
        b.assign(result_place.clone(), zeros, vector_ty);
        b.statements
    };

    let join_head = {
        let mut b = head.fork();
        if let (None, Some(destination)) = (direct, &site.destination) {
            b.assign(
                destination.clone(),
                MirOperand::Place(result_place.clone()),
                vector_ty,
            );
        }
        b.statements
    };

    let first_new = fresh_block_base(blocks);
    let (scale_id, zero_id, join_id) = (
        MirBlockId(first_new),
        MirBlockId(first_new + 1),
        MirBlockId(first_new + 2),
    );

    let mut tail = blocks[block].statements.split_off(index);
    tail.remove(0);
    let original_terminator = std::mem::replace(
        &mut blocks[block].terminator,
        MirTerminator {
            kind: MirTerminatorKind::Branch {
                condition: nonzero,
                then_block: scale_id,
                else_block: zero_id,
            },
            span,
        },
    );
    blocks[block].statements.extend(head.statements);

    let goto_join = || MirTerminator {
        kind: MirTerminatorKind::Goto(join_id),
        span,
    };
    blocks.push(MirBlock {
        id: scale_id,
        statements: scale_statements,
        terminator: goto_join(),
        span,
    });
    blocks.push(MirBlock {
        id: zero_id,
        statements: zero_statements,
        terminator: goto_join(),
        span,
    });
    let mut join = join_head;
    join.extend(tail);
    blocks.push(MirBlock {
        id: join_id,
        statements: join,
        terminator: original_terminator,
        span,
    });
}
