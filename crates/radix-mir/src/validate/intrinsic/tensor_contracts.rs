//! Specialized tensor contract validation for MIR.
//!
//! Validates tensor normalization (`LayerNorm`, `RmsNorm`), rotary embeddings
//! (`RoPE`, `RoPEHalf`), literal constant arguments (axis, epsilon, position,
//! rotary width), shape checks (`TensorShapeCheck`, `TensorShapeSize`), edge
//! policies (`TensorLimes`), and tensor lifts (`TensorLift`).

use super::super::{FunctionScope, Validator};
use crate::{
    MirConstant, MirEdgePolicy, MirFunction, MirFunctionId, MirLiftOp, MirOperand, MirRuntimeCall,
    MirShapeCheck, MirShapeExpr, MirShapedCompare, MirType,
};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::shaped_compare::{ShapedCompareBroadcast, ShapedFamily};
use radix_types::{IndexExpr, Primitive, Type};

/// Selects normalization-specific rules and wording without scattered boolean flags.
#[derive(Clone, Copy)]
enum TensorNormKind {
    LayerNorm,
    RmsNorm,
}

impl TensorNormKind {
    const fn label(self) -> &'static str {
        match self {
            Self::LayerNorm => "layernorm",
            Self::RmsNorm => "rms_norm",
        }
    }

    const fn receiver_label(self) -> &'static str {
        match self {
            Self::LayerNorm => "input",
            Self::RmsNorm => "receiver",
        }
    }

    const fn gamma_message(self) -> &'static str {
        match self {
            Self::LayerNorm => "tensor layernorm gamma is not tensor",
            Self::RmsNorm => "tensor rms_norm gamma is not tensor",
        }
    }

    const fn result_message(self) -> &'static str {
        match self {
            Self::LayerNorm => "tensor layernorm result is not tensor",
            Self::RmsNorm => "tensor rms_norm result is not tensor",
        }
    }
}

/// Diagnostic vocabulary for a literal argument whose value has a specialized predicate.
struct TensorConstValidation {
    /// Operation name included in the wrong-constant-kind diagnostic.
    label: &'static str,
    /// Argument name included in the wrong-constant-kind diagnostic.
    name: &'static str,
    /// Expected constant kind, phrased to complete `must be ...`.
    message: &'static str,
}

/// Extract a signed integer literal; `None` includes unsigned and floating-point constants.
fn int_constant(constant: &MirConstant) -> Option<i64> {
    match constant {
        MirConstant::Int(value) => Some(*value),
        _ => None,
    }
}

/// Extract a floating-point literal without coercing integer constants; `None` means another kind.
fn float_constant(constant: &MirConstant) -> Option<f64> {
    match constant {
        MirConstant::Float(value) => Some(*value),
        _ => None,
    }
}

/// Decode a finite whole-number `f64` into an exact `i64` without lossy casts.
///
/// Whole-number floats are emitted by literal shape lowering; fractional,
/// non-finite, or out-of-range values return `None`.
pub(crate) fn exact_i64_from_float(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let bits = value.to_bits();
    let negative = (bits >> 63) != 0;
    let biased_exp = u16::try_from((bits >> 52) & 0x7ff).ok()?;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    if biased_exp == 0 {
        return (fraction == 0).then_some(0);
    }
    let exp = i32::from(biased_exp) - 1023;
    if exp < 0 {
        return None;
    }
    let mantissa = (1_u64 << 52) | fraction;
    let magnitude = if exp <= 52 {
        let shift = u32::try_from(52 - exp).ok()?;
        if shift > 0 && (mantissa & ((1_u64 << shift) - 1)) != 0 {
            return None;
        }
        mantissa >> shift
    } else if exp <= 62 {
        let shift = u32::try_from(exp - 52).ok()?;
        mantissa << shift
    } else if exp == 63 && negative && fraction == 0 {
        return Some(i64::MIN);
    } else {
        return None;
    };
    let signed = i64::try_from(magnitude).ok()?;
    Some(if negative { -signed } else { signed })
}

impl Validator<'_, '_> {
    /// Validate a `MirIntrinsic::TensorShapeCheck` runtime call.
    ///
    /// Shape checks carry a variable set of witness arguments. Their expression trees
    /// determine which argument positions must exist; this does not establish that an
    /// axis or field path denotes an extent, or that a recorded relation will hold.
    pub(super) fn validate_tensor_shape_check(
        &mut self,
        check: &MirShapeCheck,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "tensor shape check does not return vacuum",
        );
        for relation in &check.relations {
            self.validate_shape_expr(call, &relation.left, span);
            self.validate_shape_expr(call, &relation.right, span);
        }
        for binding in &check.size_bindings {
            self.validate_shape_expr(call, &binding.witness, span);
        }
    }

    pub(super) fn validate_tensor_shape_size(
        &mut self,
        expression: &MirShapeExpr,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.validate_shape_expr(call, expression, span);
        if call.return_ty != self.primitive(Primitive::Float)
            && call.return_ty != self.primitive(Primitive::Int)
        {
            self.error(span, "tensor shape size does not return fractus or numerus");
        }
    }

    /// Check a shape-expression tree for missing call arguments and literal zero divisors.
    ///
    /// Products (including empty products), affine bases, and division numerators are visited
    /// recursively. This checks references, not values: tensor axes, field paths, operand kinds,
    /// arithmetic overflow, and the truth of any enclosing shape relation are not verified here.
    fn validate_shape_expr(
        &mut self,
        call: &MirRuntimeCall,
        expression: &MirShapeExpr,
        span: Span,
    ) {
        match expression {
            MirShapeExpr::Literal(_) => {}
            MirShapeExpr::Product(factors) => {
                for factor in factors {
                    self.validate_shape_expr(call, factor, span);
                }
            }
            MirShapeExpr::ScalarArgument { argument }
            | MirShapeExpr::TensorAxis { argument, .. }
            | MirShapeExpr::TensorFieldAxis { argument, .. } => {
                if *argument as usize >= call.args.len() {
                    self.error(span, "tensor shape check references a missing argument");
                }
            }
            MirShapeExpr::Affine { base, .. } => self.validate_shape_expr(call, base, span),
            MirShapeExpr::Divide { numerator, divisor } => {
                if *divisor == 0 {
                    self.error(span, "tensor shape check divides by zero");
                }
                self.validate_shape_expr(call, numerator, span);
            }
        }
    }

    pub(super) fn validate_tensor_limes_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        policy: &MirEdgePolicy,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(
            call.args.len(),
            1,
            span,
            "tensor edge resolution runtime call",
        );
        let Some(receiver_ty) = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span))
        else {
            return;
        };
        self.require_tensor_type(
            receiver_ty,
            span,
            "tensor edge resolution receiver is not tensor",
        );
        self.require_tensor_type(
            call.return_ty,
            span,
            "tensor edge resolution result is not tensor",
        );
        if let MirEdgePolicy::Custom {
            policy_def,
            remap,
            transform,
        } = policy
        {
            self.validate_custom_edge_policy(
                scope,
                *policy_def,
                *remap,
                *transform,
                call.return_ty,
                span,
            );
        }
    }

    fn validate_custom_edge_policy(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        policy_def: DefId,
        remap: MirFunctionId,
        transform: Option<MirFunctionId>,
        return_ty: MirType,
        span: Span,
    ) {
        if !self
            .context
            .struct_fields
            .get(&policy_def)
            .is_some_and(std::collections::HashMap::is_empty)
        {
            self.error(
                span,
                "tensor edge resolution custom policy is not a zero-field class",
            );
        }
        // Callback IDs address this MIR program, not the context's source-DefId
        // signature table. Validate the actual helper declarations carried here.
        let Some(remap_function) = scope.functions_by_id.get(&remap).copied() else {
            self.error(
                span,
                "tensor edge resolution remap callback does not resolve to a function",
            );
            return;
        };
        self.validate_edge_remap_callback(policy_def, remap_function, span);
        if let Some(transform_id) = transform {
            self.validate_edge_transform_callback(
                scope,
                policy_def,
                remap_function,
                transform_id,
                return_ty,
                span,
            );
        }
    }

    fn validate_edge_remap_callback(
        &mut self,
        policy_def: DefId,
        remap_function: &MirFunction,
        span: Span,
    ) {
        if remap_function.params.len() != 2 {
            self.error(
                span,
                "tensor edge resolution remap callback has an invalid receiver/coordinate arity",
            );
            return;
        }
        if !matches!(self.type_kind(remap_function.params[0].ty), Type::Struct(def) if *def == policy_def)
        {
            self.error(
                span,
                "tensor edge resolution remap receiver does not match policy class",
            );
        }
        if !self.context.types.equals(
            remap_function.params[1].ty.semantic_id(),
            remap_function.return_ty.semantic_id(),
        ) {
            self.error(
                span,
                "tensor edge resolution remap coordinate type is not preserved",
            );
        }
    }

    fn validate_edge_transform_callback(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        policy_def: DefId,
        remap_function: &MirFunction,
        transform_id: MirFunctionId,
        return_ty: MirType,
        span: Span,
    ) {
        let Some(transform_function) = scope.functions_by_id.get(&transform_id).copied() else {
            self.error(
                span,
                "tensor edge resolution transform callback does not resolve to a function",
            );
            return;
        };
        if transform_function.params.len() != 3 {
            self.error(
                span,
                "tensor edge resolution transform callback has an invalid receiver/coordinate/value arity",
            );
            return;
        }
        if !matches!(self.type_kind(transform_function.params[0].ty), Type::Struct(def) if *def == policy_def)
        {
            self.error(
                span,
                "tensor edge resolution transform receiver does not match policy class",
            );
        }
        if let Some(remap_coord) = remap_function.params.get(1)
            && !self.context.types.equals(
                transform_function.params[1].ty.semantic_id(),
                remap_coord.ty.semantic_id(),
            )
        {
            self.error(
                span,
                "tensor edge resolution transform coordinate type differs from remap",
            );
        }
        if let Type::Tensor(element_ty, _) = self.type_kind(return_ty) {
            let element_ty = MirType::semantic(*element_ty);
            self.require_exact(
                transform_function.params[2].ty,
                element_ty,
                span,
                "tensor edge resolution transform value type differs from tensor element",
            );
            self.require_exact(
                transform_function.return_ty,
                element_ty,
                span,
                "tensor edge resolution transform result differs from tensor element",
            );
        }
    }

    pub(super) fn validate_tensor_lift_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirLiftOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // Lift metadata distinguishes tensor-valued operations from whole-tensor equality.
        // Check that result category here, not element compatibility or shape equality.
        self.require_arg_count(
            call.args.len(),
            op.arity(),
            span,
            "tensor lift runtime call",
        );
        for arg in &call.args {
            self.validate_operand(scope, arg, span);
        }
        if op.returns_tensor() {
            let return_type = self.type_kind(call.return_ty);
            let scalar_select = op == MirLiftOp::Select
                && matches!(
                    return_type,
                    Type::Primitive(Primitive::Float | Primitive::Int | Primitive::Signed)
                        | Type::SizedNumeric(Primitive::Float | Primitive::Int, _)
                );
            if !matches!(return_type, Type::Tensor(..)) && !scalar_select {
                self.error(span, "tensor lift runtime call does not return a tensor");
            }
        } else if !matches!(
            self.type_kind(call.return_ty),
            Type::Primitive(Primitive::Bool)
        ) {
            self.error(
                span,
                "tensor equality runtime call does not return bivalens",
            );
        }
    }

    fn resolve_shaped_compare_type(&self, ty: MirType) -> &Type {
        let mut id = self.context.types.peel_access_marker(ty.semantic_id()).1;
        while let Type::Alias(_, target) = self.context.types.get(id) {
            id = *target;
        }
        self.context.types.get(id)
    }

    pub(super) fn validate_shaped_compare_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        compare: MirShapedCompare,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 2, span, "shaped compare runtime call");
        if !matches!(
            self.resolve_shaped_compare_type(call.return_ty),
            Type::Primitive(Primitive::Bool)
        ) {
            self.error(span, "shaped compare runtime call does not return bivalens");
        }
        if !matches!(
            self.resolve_shaped_compare_type(compare.element),
            Type::Primitive(
                Primitive::Int
                    | Primitive::Float
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Decimal
            ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
        ) {
            self.error(span, "shaped compare element type must be numeric");
        }
        let arg_tys: Vec<Option<MirType>> = call
            .args
            .iter()
            .map(|arg| self.validate_operand(scope, arg, span))
            .collect();
        let [Some(left_ty), Some(right_ty)] = arg_tys.as_slice() else {
            return;
        };
        let (expect_left_shaped, expect_right_shaped) = match compare.broadcast {
            ShapedCompareBroadcast::Shapes => (true, true),
            ShapedCompareBroadcast::ShapeScalar => (true, false),
            ShapedCompareBroadcast::ScalarShape => (false, true),
        };
        self.validate_shaped_compare_operand(*left_ty, expect_left_shaped, compare, "left", span);
        self.validate_shaped_compare_operand(
            *right_ty,
            expect_right_shaped,
            compare,
            "right",
            span,
        );
    }

    fn validate_shaped_compare_operand(
        &mut self,
        operand_ty: MirType,
        expect_shaped: bool,
        compare: MirShapedCompare,
        side: &str,
        span: Span,
    ) {
        let peeled = self
            .context
            .types
            .peel_access_marker(operand_ty.semantic_id())
            .1;
        if !expect_shaped {
            if !self
                .context
                .types
                .equals(peeled, compare.element.semantic_id())
            {
                self.error(
                    span,
                    format!(
                        "shaped compare {side} scalar operand does not match declared element type"
                    ),
                );
            }
            return;
        }
        let resolved = self.resolve_shaped_compare_type(MirType::semantic(peeled));
        let matched = match (compare.family, resolved) {
            (ShapedFamily::Tensor, Type::Tensor(elem, shape))
            | (ShapedFamily::Vector, Type::Vector(elem, shape))
            | (ShapedFamily::Matrix, Type::Matrix(elem, shape)) => Some((*elem, *shape)),
            _ => None,
        };
        let Some((elem, shape)) = matched else {
            self.error(
                span,
                format!(
                    "shaped compare {side} operand does not match declared {} family",
                    compare.family.name()
                ),
            );
            return;
        };
        if !self
            .context
            .types
            .equals(elem, compare.element.semantic_id())
        {
            self.error(
                span,
                format!(
                    "shaped compare {side} operand element type does not match declared element type"
                ),
            );
        }
        if !self.context.types.index_equals(shape, compare.shape) {
            self.error(
                span,
                format!("shaped compare {side} operand shape does not match declared shape"),
            );
        }
    }

    /// Validate an operand and apply a value predicate only to an extractable literal.
    ///
    /// `extract` returning `None` for a constant reports the kind expected by `validation`.
    /// Nonconstant operands bypass extraction and the predicate: lowering can materialize literals
    /// into slots, and this checker does not trace definitions. It validates their references,
    /// not their numeric type or value. The predicate may append its own diagnostics.
    fn validate_tensor_const_arg<V, P>(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        arg: &MirOperand,
        span: Span,
        validation: &TensorConstValidation,
        extract: fn(&MirConstant) -> Option<V>,
        predicate: P,
    ) where
        P: FnOnce(&mut Self, V),
    {
        self.validate_operand(scope, arg, span);
        let MirOperand::Constant(constant) = arg else {
            return;
        };
        if let Some(value) = extract(constant) {
            predicate(self, value);
        } else {
            self.error(
                span,
                format!(
                    "tensor {} {} must be {}",
                    validation.label, validation.name, validation.message
                ),
            );
        }
    }

    /// Reject a signed integer axis literal outside the zero-based range `0..rank`.
    ///
    /// `rank` is supplied by the receiver's shape. Negative, out-of-range, and non-`Int` constants
    /// append diagnostics labeled by `label`; nonconstant operands get reference validation only.
    /// A zero rank admits no literal axis. Negative axes are not normalized, and this does not
    /// prove the range or integer type of a dynamically supplied axis.
    pub(crate) fn validate_tensor_axis_const(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        arg: &MirOperand,
        rank: usize,
        span: Span,
        label: &'static str,
    ) {
        self.validate_tensor_const_arg(
            scope,
            arg,
            span,
            &TensorConstValidation {
                label,
                name: "axis",
                message: "an signed constant or temp",
            },
            int_constant,
            |this: &mut Self, axis_val: i64| {
                if usize::try_from(axis_val).map_or(true, |axis| axis >= rank) {
                    this.error(
                        span,
                        format!("tensor {label} axis {axis_val} is out of range for rank {rank}"),
                    );
                }
            },
        );
    }

    /// Require a literal epsilon to be a positive, finite `Float` constant.
    ///
    /// Integer constants, zero, negatives, infinities, and NaN append diagnostics using `label`.
    /// Nonconstant operands get reference validation only, not a floating-point type/value check.
    pub(crate) fn validate_tensor_epsilon_const(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        arg: &MirOperand,
        span: Span,
        label: &'static str,
    ) {
        self.validate_tensor_const_arg(
            scope,
            arg,
            span,
            &TensorConstValidation {
                label,
                name: "epsilon",
                message: "a float constant or temp",
            },
            float_constant,
            |this: &mut Self, f: f64| {
                if f <= 0.0 || !f.is_finite() {
                    this.error(
                        span,
                        format!("tensor {label} epsilon must be positive and finite"),
                    );
                }
            },
        );
    }

    /// Reject negative rotary-position `Int` literals and constants of any other kind.
    ///
    /// Nonconstant operands get reference validation only; their runtime value is not bounded.
    fn validate_tensor_rope_pos_const(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        arg: &MirOperand,
        span: Span,
    ) {
        self.validate_tensor_const_arg(
            scope,
            arg,
            span,
            &TensorConstValidation {
                label: "rope",
                name: "pos",
                message: "an signed constant or temp",
            },
            int_constant,
            |this: &mut Self, pos_val: i64| {
                if pos_val < 0 {
                    this.error(
                        span,
                        format!("tensor rope pos {pos_val} must be non-negative"),
                    );
                }
            },
        );
    }

    /// Check a literal rotary width for positivity, evenness, and a known last-axis bound.
    ///
    /// Accepts `Int`, `UInt` convertible to i64, and finite integral `Float` constants that
    /// represent an exact `i64`. Value/temp/place operands and `ShapeSize` constants bypass
    /// value checks, but still get operand validation. A width may cover only a prefix of the
    /// last axis. An unavailable or non-i64 last extent supplies no bound; failed extent
    /// evaluation is treated as unknown rather than reported by this helper.
    fn validate_tensor_rope_dim_const(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        arg: &MirOperand,
        receiver_ty: MirType,
        span: Span,
    ) {
        self.validate_operand(scope, arg, span);
        let dim_val = match arg {
            MirOperand::Constant(MirConstant::Int(dim_val)) => *dim_val,
            MirOperand::Constant(MirConstant::UInt(dim_val)) => {
                let Ok(dim_val) = i64::try_from(*dim_val) else {
                    self.error(span, "tensor rope dim must be an signed constant or temp");
                    return;
                };
                dim_val
            }
            MirOperand::Constant(MirConstant::Float(dim_val)) => {
                let Some(dim_val) = exact_i64_from_float(*dim_val) else {
                    self.error(span, "tensor rope dim must be an signed constant or temp");
                    return;
                };
                dim_val
            }
            MirOperand::Value(_)
            | MirOperand::Temp(_)
            | MirOperand::Place(_)
            | MirOperand::Constant(MirConstant::ShapeSize { .. }) => return,
            MirOperand::Constant(_) => {
                self.error(span, "tensor rope dim must be an signed constant or temp");
                return;
            }
        };
        if dim_val <= 0 {
            self.error(span, format!("tensor rope dim {dim_val} must be positive"));
        }
        if dim_val % 2 != 0 {
            self.error(span, format!("tensor rope dim {dim_val} must be even"));
        }
        // Elements past `dim` stay; only the last-axis width is a bound.
        let last_extent = self.tensor_last_axis_extent(receiver_ty);
        if last_extent.is_some_and(|extent| dim_val > extent) {
            self.error(
                span,
                format!("tensor rope dim {dim_val} exceeds the last-axis extent {last_extent:?}"),
            );
        }
    }

    fn tensor_last_axis_extent(&self, receiver_ty: MirType) -> Option<i64> {
        let Type::Tensor(_, shape) = self.type_kind(receiver_ty) else {
            return None;
        };
        let last_dim = match self.context.types.get_index(*shape) {
            IndexExpr::Tuple(dims) => *dims.last()?,
            _ => *shape,
        };
        radix_types::evaluate_index_dimension(last_dim, &self.context.types)
            .ok()
            .flatten()
            .and_then(|count| i64::try_from(count).ok())
    }

    /// Apply shared normalization checks with layer-normalization's rank and bias rules.
    ///
    /// The dispatcher allows three through five operands: receiver, axis, epsilon, optional gamma,
    /// optional beta. `first_arg_ty` is the previously resolved receiver; `None` skips all checks.
    /// Known rank must be one or two. Unknown rank also skips the shared argument/result checks,
    /// rather than proving them. Gamma, beta, and result are checked only as tensor categories.
    pub(crate) fn validate_tensor_layernorm(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.validate_tensor_norm(scope, first_arg_ty, call, span, TensorNormKind::LayerNorm);
    }

    /// Apply shared RMS-normalization checks without restricting known rank to one or two.
    ///
    /// The dispatcher requires four operands: receiver, axis, epsilon, gamma. `first_arg_ty`
    /// being `None`, or a tensor with unknown rank, skips dependent argument/result checks.
    /// With a known rank, axis/epsilon literals are checked and gamma/result must be tensors;
    /// no element, shape, or broadcasting relationship is established.
    pub(crate) fn validate_tensor_rms_norm(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.validate_tensor_norm(scope, first_arg_ty, call, span, TensorNormKind::RmsNorm);
    }

    /// Share normalization checks while retaining each operation's diagnostic vocabulary.
    ///
    /// Requires a resolved tensor receiver and known rank before checking axis, epsilon, scale,
    /// bias, or result. The caller checks arity; `kind` determines the optional bias check and
    /// whether a short call or rank outside one/two stops this function. No shape equality or
    /// element compatibility is inferred from the fact that the peer operands are tensors.
    fn validate_tensor_norm(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
        kind: TensorNormKind,
    ) {
        let label = kind.label();
        let receiver_label = kind.receiver_label();
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !matches!(self.type_kind(receiver_ty), Type::Tensor(_, _)) {
            self.error(
                span,
                format!("tensor {label} {receiver_label} is not tensor"),
            );
            return;
        }
        // Rank-dependent validation stops here for an unknown shape. In particular, this also
        // skips the later peer/result category checks; it is not proof that those checks passed.
        let Some(rank) = self.static_tensor_rank(receiver_ty) else {
            return;
        };
        if matches!(kind, TensorNormKind::LayerNorm) && rank != 1 && rank != 2 {
            self.error(span, "tensor layernorm input must have rank 1 or 2");
            return;
        }
        // Arity failure is recorded earlier and does not return for rms_norm.
        if matches!(kind, TensorNormKind::LayerNorm) && call.args.len() < 3 {
            return;
        }
        if let Some(arg) = call.args.get(1) {
            self.validate_tensor_axis_const(scope, arg, rank, span, label);
        }
        if let Some(arg) = call.args.get(2) {
            self.validate_tensor_epsilon_const(scope, arg, span, label);
        }
        if call.args.len() >= 4
            && let Some(gamma_ty) = call
                .args
                .get(3)
                .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_tensor_type(gamma_ty, span, kind.gamma_message());
        }
        if matches!(kind, TensorNormKind::LayerNorm)
            && call.args.len() >= 5
            && let Some(beta_ty) = call
                .args
                .get(4)
                .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_tensor_type(beta_ty, span, "tensor layernorm beta is not tensor");
        }
        self.require_tensor_type(call.return_ty, span, kind.result_message());
    }

    /// Check both rotary-embedding variants using receiver, position, width, and table operands.
    ///
    /// The dispatcher requires four operands. `first_arg_ty == None` skips all checks; otherwise
    /// receiver, table, and result must be tensors, and literal position/width restrictions are
    /// checked. Tensor shape relationships and nonconstant numeric values are not proved here.
    pub(crate) fn validate_tensor_rope(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(receiver_ty, span, "tensor rope receiver is not tensor");
        if let Some(arg) = call.args.get(1) {
            self.validate_tensor_rope_pos_const(scope, arg, span);
        }
        if let Some(arg) = call.args.get(2) {
            self.validate_tensor_rope_dim_const(scope, arg, receiver_ty, span);
        }
        if let Some(table_ty) = call
            .args
            .get(3)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_tensor_type(table_ty, span, "tensor rope table is not tensor");
        }
        self.require_tensor_type(call.return_ty, span, "tensor rope result is not tensor");
    }
}
