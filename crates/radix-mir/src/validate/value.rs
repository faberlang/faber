//! Computation, operand, projection, and call-signature checks for MIR validation.
//!
//! `stmt.rs` supplies the statement ordering, destinations, returns, and CFG checks; this
//! module checks the computations and readable inputs within that walk. Projection typing
//! and assignability live in `type.rs`, aggregate/closure construction in `aggregate.rs`,
//! and runtime-intrinsic contracts in `intrinsic.rs`. These checks do not repeat semantic
//! analysis or establish target support.
//!
//! Inputs share one `Validator` and its immutable program/context: semantic type and index
//! IDs must belong to the context's arenas, with function signatures, field maps, layouts,
//! and closure metadata from the same program. Arena bounds and acyclic alias chains are
//! assumed, not established here. `FunctionScope` supplies function-local storage types and
//! the assignments already visited in the current block. `stmt.rs` clears its value map at
//! each block boundary, so value IDs cannot carry results across CFG edges.
//!
//! Checks append in-memory diagnostics and keep examining independent inputs; a missing
//! operand type suppresses only dependent checks. A returned `Some` type/signature may
//! accompany errors and is not a validation proof. `None` usually means no usable answer;
//! unresolved definition callees may defer signature checks without a diagnostic. Shape
//! predicates instead return `false` silently so their callers can try ordinary typing.
//!
//! Program nodes and arena structure are not rewritten. Call checks accumulate caller-owned
//! type/shape bindings, and generic instantiation lazily caches existing-type lookups; type
//! comparisons may also populate arena caches. There is no file, process, or execution I/O.
//! The public validation entry points in `validator.rs` collect these failures before
//! constructing `ValidatedMir` for downstream consumers.

use super::{
    FunctionScope, GenericTypeBindings, MirFunctionSignature, Validator, signature_from_func_sig,
    signature_from_function,
};
use crate::generic::{MirPolicyBindings, MirShapeBindings};
use crate::{
    MirBinOp, MirCallee, MirClosureCallee, MirConstant, MirIntrinsic, MirOperand,
    MirOptionChainLink, MirOptionOp, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall,
    MirShapeExpr, MirType, MirUnOp, MirValue, MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::{
    AppliedArg, IndexExpr, IndexId, Primitive, RuntimeExtentId, SemanticMutability, Type, TypeId,
    TypeTable,
};

/// The referent of an immutable reference to a byte list (`ref list<b8>`, `ref list<b8, size N>`,
/// `ref bytes<size N>`): the value form of the two-word `(kind, handle)` borrowed carrier that a
/// `MirParamMode::Ref` parameter of the same storage, or a `ref` return, carries.
pub(super) fn immutable_byte_list_value(types: &TypeTable, mut ty: TypeId) -> Option<TypeId> {
    let mut referent = loop {
        match types.get(ty) {
            Type::Alias(_, next) => ty = *next,
            Type::Ref(SemanticMutability::Immutable, inner) => break *inner,
            _ => return None,
        }
    };
    loop {
        match types.get(referent) {
            Type::Alias(_, next) => referent = *next,
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => break,
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                let mut element = *element;
                loop {
                    match types.get(element) {
                        Type::Alias(_, next) => element = *next,
                        Type::Bits(radix_types::BitsWidth::B8) => break,
                        _ => return None,
                    }
                }
                break;
            }
            _ => return None,
        }
    }
    Some(referent)
}

impl Validator<'_, '_> {
    /// Check a computation's declared type and the constraints specific to its kind.
    ///
    /// The result type is checked for unresolved forms before reading operands. This does
    /// not establish a complete input/result type equation: an `Operand` value only checks
    /// that its input can be read; arithmetic and bitwise binaries check operand categories;
    /// comparisons require a boolean result without comparing operand types. Unary operators
    /// and option operations have their own checks below. Assignment to the destination is
    /// checked separately by `stmt.rs` against the value's declared type.
    ///
    /// Unknown operand types skip dependent tests, not the remaining result checks. This
    /// method appends errors but neither publishes the value ID nor mutates the computation.
    pub(crate) fn validate_value(&mut self, scope: &FunctionScope<'_, '_>, value: &MirValue) {
        self.validate_mir_type(value.ty, value.span);
        match &value.kind {
            MirValueKind::Operand(operand) => {
                self.validate_operand(scope, operand, value.span);
            }
            MirValueKind::Closure(closure) => {
                self.validate_closure_value(scope, closure, value.ty, value.span);
            }
            MirValueKind::Unary { op, operand } => {
                let operand_ty = self.validate_operand(scope, operand, value.span);
                match op {
                    MirUnOp::Not => {
                        if let Some(operand_ty) = operand_ty {
                            self.require_exact(
                                operand_ty,
                                self.primitive(Primitive::Bool),
                                value.span,
                                "not operand is not bivalens",
                            );
                        }
                        self.require_exact(
                            value.ty,
                            self.primitive(Primitive::Bool),
                            value.span,
                            "not result is not bivalens",
                        );
                    }
                    MirUnOp::IsNil | MirUnOp::IsNotNil => {
                        self.require_exact(
                            value.ty,
                            self.primitive(Primitive::Bool),
                            value.span,
                            "nil-test result is not bivalens",
                        );
                    }
                    MirUnOp::Neg => {
                        if let Some(operand_ty) = operand_ty
                            && !self.is_numeric_type(operand_ty)
                        {
                            self.error(value.span, "neg operand is not numeric");
                        }
                        if !self.is_numeric_type(value.ty) {
                            self.error(value.span, "neg result is not numeric");
                        }
                    }
                    MirUnOp::BitNot => {
                        if let Some(operand_ty) = operand_ty
                            && !self.is_bitwise_operand_type(operand_ty)
                            && !self.is_pages_type(operand_ty)
                        {
                            self.error(
                                value.span,
                                "bitwise not operand is not numeric integral, bits, or pages",
                            );
                        }
                        if !self.is_bitwise_operand_type(value.ty) && !self.is_pages_type(value.ty)
                        {
                            self.error(
                                value.span,
                                "bitwise not result is not numeric integral, bits, or pages",
                            );
                        }
                    }
                    // `Sqrt` also accepts a complex cell: a target that has no
                    // complex root route refuses it by name instead of failing MIR
                    // validation, which is how a complex vector norm declines.
                    MirUnOp::Sqrt
                    | MirUnOp::Relu
                    | MirUnOp::Gelu
                    | MirUnOp::Tanh
                    | MirUnOp::Exp
                    | MirUnOp::Log
                    | MirUnOp::F16Round => {
                        // Lifted tensor operations use the same unary variants as scalars.
                        // Requiring a scalar here would reject an otherwise supported tensor
                        // of floating-point elements; shape equality is not checked here.
                        let sqrt = matches!(op, MirUnOp::Sqrt);
                        if let Some(operand_ty) = operand_ty
                            && !(sqrt && self.is_sqrt_operand_type(operand_ty))
                            && !(!sqrt && self.is_float_operand_type(operand_ty))
                        {
                            self.error(value.span, "float unary operand is not fractus");
                        }
                        if !(sqrt && self.is_sqrt_operand_type(value.ty))
                            && !(!sqrt && self.is_float_operand_type(value.ty))
                        {
                            self.error(value.span, "float unary result is not fractus");
                        }
                    }
                }
            }
            MirValueKind::Binary { op, lhs, rhs } => {
                let lhs_ty = self.validate_operand(scope, lhs, value.span);
                let rhs_ty = self.validate_operand(scope, rhs, value.span);
                match op {
                    MirBinOp::Add
                    | MirBinOp::Sub
                    | MirBinOp::Mul
                    | MirBinOp::Div
                    | MirBinOp::DivWord(_) => {
                        let op = (*op).without_word_route();
                        if let Some(ty) = lhs_ty
                            && !self.is_arithmetic_operand_type(op, ty)
                        {
                            self.error(value.span, "binary arithmetic lhs is not numeric");
                        }
                        if let Some(ty) = rhs_ty
                            && !self.is_arithmetic_operand_type(op, ty)
                        {
                            self.error(value.span, "binary arithmetic rhs is not numeric");
                        }
                    }
                    MirBinOp::Mod | MirBinOp::ModWord(_) => {
                        if let Some(ty) = lhs_ty
                            && !self.is_numeric_integral_type(ty)
                            && !self.is_float_type(ty)
                        {
                            self.error(value.span, "mod lhs is not numeric integral");
                        }
                        if let Some(ty) = rhs_ty
                            && !self.is_numeric_integral_type(ty)
                            && !self.is_float_type(ty)
                        {
                            self.error(value.span, "mod rhs is not numeric integral");
                        }
                    }
                    MirBinOp::Eq
                    | MirBinOp::NotEq
                    | MirBinOp::Lt
                    | MirBinOp::Gt
                    | MirBinOp::LtEq
                    | MirBinOp::GtEq => {
                        self.require_exact(
                            value.ty,
                            self.primitive(Primitive::Bool),
                            value.span,
                            "comparison result is not bivalens",
                        );
                    }
                    MirBinOp::And | MirBinOp::Or => {
                        if let Some(ty) = lhs_ty {
                            self.require_exact(
                                ty,
                                self.primitive(Primitive::Bool),
                                value.span,
                                "logical and/or lhs is not bivalens",
                            );
                        }
                        if let Some(ty) = rhs_ty {
                            self.require_exact(
                                ty,
                                self.primitive(Primitive::Bool),
                                value.span,
                                "logical and/or rhs is not bivalens",
                            );
                        }
                        self.require_exact(
                            value.ty,
                            self.primitive(Primitive::Bool),
                            value.span,
                            "logical and/or result is not bivalens",
                        );
                    }
                    MirBinOp::Coalesce => {
                        // This binary form has no additional type relation here.
                        // The statement walk compares the declared result to its destination;
                        // payload/fallback relations belong to `MirOptionOp::Coalesce`.
                    }
                    MirBinOp::BitAnd | MirBinOp::BitOr | MirBinOp::BitXor => {
                        if let Some(ty) = lhs_ty
                            && !self.is_bitwise_operand_type(ty)
                            && !self.is_pages_type(ty)
                        {
                            self.error(
                                value.span,
                                "bitwise lhs is not numeric integral, bits, or pages",
                            );
                        }
                        if let Some(ty) = rhs_ty
                            && !self.is_bitwise_operand_type(ty)
                            && !self.is_pages_type(ty)
                        {
                            self.error(
                                value.span,
                                "bitwise rhs is not numeric integral, bits, or pages",
                            );
                        }
                    }
                    MirBinOp::Shl | MirBinOp::Shr => {
                        if let Some(ty) = lhs_ty
                            && !self.is_bitwise_operand_type(ty)
                        {
                            self.error(value.span, "bitwise lhs is not numeric integral or bits");
                        }
                        if let Some(ty) = rhs_ty
                            && !self.is_bitwise_operand_type(ty)
                        {
                            self.error(value.span, "bitwise rhs is not numeric integral or bits");
                        }
                    }
                }
            }
            MirValueKind::Option(op) => self.validate_option_op(scope, op, value.ty, value.span),
            MirValueKind::TensorExtent { tensor, axis } => {
                self.validate_tensor_extent(scope, tensor, *axis, value.ty, value.span);
            }
        }
    }

    /// Require a direct tensor operand and a bare or sized `number` result.
    ///
    /// When `static_tensor_rank` can recover the rank, `axis` must be below it. An inferred
    /// or unspecified shape leaves that bound unchecked. No extent is evaluated, and these
    /// type checks do not prove that a particular device accepts the operation.
    fn validate_tensor_extent(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        tensor: &MirOperand,
        axis: u32,
        result_ty: MirType,
        span: Span,
    ) {
        let tensor_ty = self.validate_operand(scope, tensor, span);
        // Permit the sized result used by device lowering as well as the host's bare
        // `number`; this test does not restrict which integer width a target supports.
        if !matches!(
            self.type_kind(result_ty),
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
        ) {
            self.error(span, "tensor extent result is not numerus");
        }
        let Some(tensor_ty) = tensor_ty else { return };
        if !matches!(self.type_kind(tensor_ty), Type::Tensor(_, _)) {
            self.error(span, "tensor extent operand is not a tensor");
            return;
        }
        if let Some(rank) = self.static_tensor_rank(tensor_ty)
            && axis as usize >= rank
        {
            self.error(
                span,
                format!("tensor extent axis {axis} is out of range for rank {rank}"),
            );
        }
    }

    /// Validate the type constraints of one option operation, appending failures.
    ///
    /// Construction (`None`/`Some`) and `Chain` require a direct `Type::Option` result;
    /// a `Some` payload must be assignable to its inner type. `IsNil`/`IsNotNil` require a
    /// `bivalens` result but do not require a nullable input. `Unwrap` uses `nullable_inner_ty`
    /// (including its alias/union handling) and requires the inner type to be assignable to
    /// the result; assert/assume mode is an execution policy and is not consulted here.
    ///
    /// `Coalesce` checks a direct option's payload against the result, accepts bare `nil`
    /// without a payload check, and otherwise requires the value's type to be assignable.
    /// Its fallback also admits context-typed constant exceptions. A chain validates its
    /// base and link operands without deriving the link's output type or requiring the
    /// base to be nullable; result nullability alone is not a proof of full chain typing.
    pub(crate) fn validate_option_op(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirOptionOp,
        result_ty: MirType,
        span: Span,
    ) {
        match op {
            MirOptionOp::None => {
                if !matches!(self.type_kind(result_ty), Type::Option(_)) {
                    self.error(span, "option none result is not nullable");
                }
            }
            MirOptionOp::Some(value) => {
                let value_ty = self.validate_operand(scope, value, span);
                match self.type_kind(result_ty) {
                    Type::Option(inner) => {
                        if let Some(value_ty) = value_ty {
                            self.require_assignable(
                                value_ty,
                                MirType::semantic(*inner),
                                span,
                                "option some payload type mismatch",
                            );
                        }
                    }
                    _ => self.error(span, "option some result is not nullable"),
                }
            }
            MirOptionOp::IsNil(value) | MirOptionOp::IsNotNil(value) => {
                self.validate_operand(scope, value, span);
                self.require_exact(
                    result_ty,
                    self.primitive(Primitive::Bool),
                    span,
                    "option test result is not bivalens",
                );
            }
            MirOptionOp::Unwrap { value, .. } => {
                if let Some(value_ty) = self.validate_operand(scope, value, span) {
                    if let Some(inner_ty) = self.nullable_inner_ty(value_ty) {
                        self.require_assignable(
                            inner_ty,
                            result_ty,
                            span,
                            "option unwrap result type mismatch",
                        );
                    } else {
                        self.error(span, "option unwrap operand is not nullable");
                    }
                }
            }
            MirOptionOp::Coalesce { value, fallback } => {
                let value_ty = self.validate_operand(scope, value, span);
                let fallback_ty = self.validate_operand(scope, fallback, span);
                if let Some(value_ty) = value_ty {
                    match self.type_kind(value_ty) {
                        Type::Option(inner) => {
                            self.require_assignable(
                                MirType::semantic(*inner),
                                result_ty,
                                span,
                                "option coalesce value type mismatch",
                            );
                        }
                        Type::Primitive(Primitive::None) => {}
                        _ => {
                            // A non-option, non-nil value still needs a result-compatible
                            // type. The bare-nil case above deliberately has no payload.
                            self.require_assignable(
                                value_ty,
                                result_ty,
                                span,
                                "option coalesce value type mismatch",
                            );
                        }
                    }
                }
                if let Some(fallback_ty) = fallback_ty {
                    // Literal operands keep their default MIR type. Apply the same
                    // context-typed constant exceptions as a store, rather than rejecting
                    // a fitting literal solely because the result has a sized type.
                    self.require_assignable_or_fitting_constant(
                        fallback,
                        fallback_ty,
                        result_ty,
                        span,
                        "option coalesce fallback type mismatch",
                    );
                }
            }
            MirOptionOp::Chain { base, link } => {
                self.validate_operand(scope, base, span);
                self.validate_option_chain_link(scope, link, span);
                if !matches!(self.type_kind(result_ty), Type::Option(_)) {
                    self.error(span, "optional chain result is not nullable");
                }
            }
        }
    }

    /// Validate the operands of one `?.` chain step.
    ///
    /// Field and variant-field links carry no operands - their type effect is
    /// a lowering fact this validator does not re-derive, and the chain result
    /// is only required to be nullable by `validate_option_op`. An index link
    /// validates its index operand, without checking indexability or the index's type here.
    /// A call link resolves its callee through `validate_option_chain_call_callee` and checks
    /// arguments using fresh generic/shape bindings and no preceding shape-check witness.
    /// Those bindings are not used to relate the call's return type to the chain result.
    pub(crate) fn validate_option_chain_link(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        link: &MirOptionChainLink,
        span: Span,
    ) {
        match link {
            MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
            MirOptionChainLink::Index(index) => {
                self.validate_operand(scope, index, span);
            }
            MirOptionChainLink::Call { callee, args } => {
                let sig = self.validate_option_chain_call_callee(scope, callee, span);
                let mut generic_bindings = GenericTypeBindings::default();
                let mut shape_bindings = MirShapeBindings::default();
                let mut policy_bindings = MirPolicyBindings::default();
                self.validate_call_args(
                    scope,
                    sig.as_ref(),
                    args,
                    None,
                    span,
                    &mut generic_bindings,
                    &mut shape_bindings,
                    &mut policy_bindings,
                );
            }
        }
    }

    /// Resolve the callable signature for a `?.` chain `Call` link.
    ///
    /// A value callee may have an optional function type: try its nullable inner type
    /// before deriving a callable signature, or use the operand type when no inner exists.
    /// An unreadable operand or non-callable value returns `None` with a diagnostic. Other
    /// callee forms delegate to ordinary resolution, including its unresolved-definition
    /// exception. Definition callees keep the self-first signature; lowering includes the
    /// chain receiver as argument zero rather than having this helper insert it.
    fn validate_option_chain_call_callee(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        callee: &MirCallee,
        span: Span,
    ) -> Option<MirFunctionSignature> {
        match callee {
            MirCallee::Value(value) => {
                let operand_ty = self.validate_operand(scope, value, span);
                let sig = operand_ty.and_then(|ty| {
                    let callable = self.nullable_inner_ty(ty).unwrap_or(ty);
                    self.signature_from_semantic_callable_type(callable.semantic_id())
                });
                if operand_ty.is_some() && sig.is_none() {
                    self.error(span, "value callee is not callable");
                }
                sig
            }
            _ => self.validate_callee(scope, callee, span, false),
        }
    }
}
impl Validator<'_, '_> {
    /// Resolve the callable signature of `callee` for argument and
    /// destination checking.
    ///
    /// `Function` and `Closure` callees resolve through the functions of this
    /// program; a `Definition` callee first tries the context's semantic
    /// signature (a function not lowered into this program, or one whose
    /// signature the context carries) and otherwise looks for a MIR function
    /// lowered from that definition; a `Value` callee must have a callable
    /// type.
    ///
    /// `None` means no signature is available, not necessarily an error. A definition absent
    /// from both context metadata and the program is left unresolved without a diagnostic;
    /// later linking or consumption must supply it. An array-typed value may also return
    /// `None` silently when `cursor_settle` is set. The caller must first establish the
    /// zero-argument `TryCall` shape with `is_cursor_settle_callee`; this helper only tests
    /// the array type. Missing direct functions and non-callable values are diagnosed.
    /// A returned closure signature can still accompany environment-coherence errors.
    pub(crate) fn validate_callee(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        callee: &MirCallee,
        span: Span,
        cursor_settle: bool,
    ) -> Option<MirFunctionSignature> {
        match callee {
            MirCallee::Function(id) => {
                let Some(function) = scope.functions_by_id.get(id).copied() else {
                    self.error(span, format!("callee function f{} does not exist", id.0));
                    return None;
                };
                Some(signature_from_function(function))
            }
            // Context signatures take precedence so an external declaration need not have
            // a local body. A miss in both sources deliberately leaves resolution deferred.
            MirCallee::Definition { source: def_id, .. } => self
                .context
                .functions
                .get(def_id)
                .cloned()
                .map(|signature| self.strip_param_ref_wrappers(signature, true))
                .or_else(|| Self::signature_from_program_def(scope, *def_id)),
            MirCallee::Closure(closure) => self.validate_closure_callee(scope, closure, span),
            MirCallee::Value(value) => {
                let operand_ty = self.validate_operand(scope, value, span);
                let sig = operand_ty
                    .and_then(|ty| self.signature_from_semantic_callable_type(ty.semantic_id()));
                let cursor_settle =
                    cursor_settle && operand_ty.is_some_and(|ty| self.is_array_semantic_type(ty));
                if operand_ty.is_some() && sig.is_none() && !cursor_settle {
                    self.error(span, "value callee is not callable");
                }
                sig
            }
        }
    }

    /// Recognize the zero-argument, array-typed value call used for cursor settling.
    ///
    /// The `TryCall` validator uses this predicate to permit the runtime's failable settle
    /// contract without a callable signature. This is only a type/operand-shape test: it
    /// does not prove that the value originated from a cursor. Constants, projected places,
    /// aliases of arrays, and unresolved operands do not match the direct lookup here.
    /// A plain statement `Call` does not enable this exception.
    pub(crate) fn is_cursor_settle_callee(
        &self,
        scope: &FunctionScope<'_, '_>,
        callee: &MirCallee,
        args: &[MirOperand],
    ) -> bool {
        if !args.is_empty() {
            return false;
        }
        let MirCallee::Value(operand) = callee else {
            return false;
        };
        direct_operand_type(scope, operand).is_some_and(|ty| self.is_array_semantic_type(ty))
    }

    /// Test for a direct `Type::Array` row; aliases and access wrappers are not peeled.
    fn is_array_semantic_type(&self, ty: MirType) -> bool {
        matches!(self.type_kind(ty), Type::Array(_))
    }

    /// Resolve a closure callee and check its three coherence facts: the
    /// environment id must have metadata, that metadata must name this
    /// function, and the function must exist in the program.
    ///
    /// The environment operand is validated even when the metadata lookup
    /// failed, so a malformed environment place still gets its own
    /// diagnostics. Returns `None` only for missing metadata or a missing function; a
    /// metadata/function mismatch still returns the function's signature after reporting.
    /// The environment operand's type is not compared with an expected environment type.
    pub(crate) fn validate_closure_callee(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        closure: &MirClosureCallee,
        span: Span,
    ) -> Option<MirFunctionSignature> {
        let Some(environment) = self
            .context
            .closure_environments
            .get(&closure.environment_id)
            .cloned()
        else {
            self.error(span, "closure callee is missing environment metadata");
            self.validate_operand(scope, &closure.environment, span);
            return None;
        };
        if environment.function != closure.function {
            self.error(
                span,
                "closure callee function does not match environment metadata",
            );
        }
        self.validate_operand(scope, &closure.environment, span);
        let Some(function) = scope.functions_by_id.get(&closure.function).copied() else {
            self.error(
                span,
                format!(
                    "closure callee function f{} does not exist",
                    closure.function.0
                ),
            );
            return None;
        };
        Some(signature_from_function(function))
    }

    /// Find a function of this program whose `source` is `def_id` and derive
    /// its signature.
    ///
    /// `None` when no function in this program was lowered from that
    /// definition. When several functions claim the same source, the one
    /// picked follows the id map's iteration order, which is not a stable
    /// ordering.
    pub(crate) fn signature_from_program_def(
        scope: &FunctionScope<'_, '_>,
        def_id: DefId,
    ) -> Option<MirFunctionSignature> {
        scope
            .functions_by_id
            .values()
            .find(|function| function.source == Some(def_id))
            .map(|function| signature_from_function(function))
    }

    /// A semantic signature spells access intent as a `Ref` wrapper on the
    /// parameter type (a function type, or a function lowered in another
    /// module whose signature the context carries); MIR carries intent in
    /// `MirParamMode` and the argument is the payload place, exactly as a
    /// direct call to a `mut` parameter passes it. A definition callee strips
    /// only the `Mutable` wrapper (`mutable_only`): a parameter whose type is
    /// genuinely a reference with another access (`Immutable`, `Copy`) takes a
    /// `Ref` argument of the same inner type unchanged.
    fn is_borrowed_byte_list_ref(&self, mut ty: TypeId) -> bool {
        let types = self.context.types.as_table();
        let inner = loop {
            match types.get(ty) {
                Type::Alias(_, next) => ty = *next,
                Type::Ref(SemanticMutability::Immutable, inner) => break *inner,
                _ => return false,
            }
        };
        let mut referent = inner;
        loop {
            match types.get(referent) {
                Type::Alias(_, next) => referent = *next,
                Type::Array(element) | Type::BoundedArray { element, .. } => {
                    let mut elem = *element;
                    loop {
                        match types.get(elem) {
                            Type::Alias(_, next) => elem = *next,
                            Type::Bits(radix_types::BitsWidth::B8) => return true,
                            _ => return false,
                        }
                    }
                }
                Type::BoundedBytes { .. } => return true,
                _ => return false,
            }
        }
    }

    fn strip_param_ref_wrappers(
        &self,
        mut signature: MirFunctionSignature,
        mutable_only: bool,
    ) -> MirFunctionSignature {
        for param in &mut signature.params {
            if self.is_borrowed_byte_list_ref(param.ty.semantic_id()) {
                continue;
            }
            if let Type::Ref(mutability, inner) = self.context.types.get(param.ty.semantic_id())
                && (!mutable_only || *mutability == SemanticMutability::Mutable)
            {
                param.ty = MirType::semantic(*inner);
            }
        }
        signature
    }

    /// Derive a validation signature from a semantic callable type.
    ///
    /// Follows aliases; a `Type::Func` yields its signature with parameter
    /// access `Ref` wrappers stripped (MIR carries access intent in the
    /// parameter mode, not the type; see `strip_param_ref_wrappers`). Any
    /// other type is not callable and yields `None` without reporting. The alias chain
    /// must be acyclic and all IDs must belong to the context's type table.
    pub(crate) fn signature_from_semantic_callable_type(
        &self,
        ty: TypeId,
    ) -> Option<MirFunctionSignature> {
        match self.context.types.get(ty) {
            Type::Func(sig) => {
                Some(self.strip_param_ref_wrappers(signature_from_func_sig(sig), false))
            }
            Type::Alias(_, inner) => self.signature_from_semantic_callable_type(*inner),
            _ => None,
        }
    }

    /// Check a call's arguments against a resolved signature.
    ///
    /// With `sig` `None` (unresolved or already diagnosed), the operands are
    /// still validated, but no arity or type comparison happens. Otherwise
    /// the count must lie in `required..=params.len()`, where `required`
    /// counts the non-optional parameters; arguments beyond the parameter
    /// list are only validated as operands.
    ///
    /// Each typed argument is then accepted by the first matching rule, in
    /// order: an explicit `nil` constant standing for an omitted optional
    /// parameter; a `TensorShapeCheck`-witnessed tensor argument; a
    /// formal-axis wildcard match; a size-generic class argument whose
    /// formal's applied size names one of its own field axes; and, for
    /// argument 0, a receiver that instantiates the method's `self` class.
    /// A nullable formal (`T ∪ none x coalesce null`) offers these rules its
    /// payload (`nullable_call_pair`). Anything else must bind the formal type's
    /// generic witnesses (`bind_generic_type_witness`, which also reports the
    /// mismatch) and be assignable to the instantiated formal type; both see the
    /// whole nullable pair, because the binder normalizes nullable carriers itself
    /// and assignability keeps the same-width optional integer store rule
    /// (`saturating<u8> ∪ none` into `u8 ∪ none`), which a peeled payload pair
    /// would bypass.
    ///
    /// `generic_bindings` and `shape_bindings` accumulate across arguments
    /// and outlive this call: the statement walk reuses them for the
    /// destination and error-place checks that follow. There is no rollback of bindings on
    /// error; partial bindings exist only for diagnostic recovery. `shape_check` must be
    /// the adjacent runtime check whose argument prefix matches this call, as selected by
    /// `preceding_tensor_shape_check` in `stmt.rs`; `None` disables that acceptance path.
    ///
    /// Every operand is validated first, and its type is returned in argument
    /// order: a formal axis can name another argument's carrier, so the axis
    /// matchers read the resolved types of the whole argument list, including
    /// projected list elements.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_call_args(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        sig: Option<&MirFunctionSignature>,
        args: &[MirOperand],
        shape_check: Option<&MirRuntimeCall>,
        span: Span,
        generic_bindings: &mut GenericTypeBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
    ) -> Vec<Option<MirType>> {
        let arg_types: Vec<Option<MirType>> = args
            .iter()
            .map(|arg| self.validate_operand(scope, arg, span))
            .collect();
        let Some(sig) = sig else {
            return arg_types;
        };

        let required = sig.params.iter().filter(|param| !param.optional).count();
        if args.len() < required || args.len() > sig.params.len() {
            self.error(
                span,
                format!(
                    "call argument count mismatch: expected {}..={}, got {}",
                    required,
                    sig.params.len(),
                    args.len()
                ),
            );
        }

        for (index, (arg, arg_ty)) in args.iter().zip(&arg_types).enumerate() {
            let Some(expected) = sig.params.get(index) else {
                continue;
            };
            if let Some(arg_ty) = *arg_ty {
                // Acceptance ladder, most specific first; the generic-binding
                // arm at the end also reports a mismatch when nothing
                // matched.
                if expected.optional && matches!(arg, MirOperand::Constant(MirConstant::Nil)) {
                    continue;
                }
                let types = self.context.types.as_table();
                let (formal_ty, actual_ty) = nullable_call_pair(types, expected.ty, arg_ty);
                if self.call_argument_matches_shape_check(
                    &arg_types,
                    formal_ty,
                    actual_ty,
                    u32::try_from(index).unwrap_or(u32::MAX),
                    shape_check,
                ) {
                    continue;
                }
                if self.call_argument_matches_parameter_axes(
                    &arg_types,
                    formal_ty,
                    actual_ty,
                    u32::try_from(index).unwrap_or(u32::MAX),
                ) {
                    continue;
                }
                if self.call_argument_matches_field_axis_formal(
                    formal_ty,
                    actual_ty,
                    u32::try_from(index).unwrap_or(u32::MAX),
                ) {
                    continue;
                }
                if index == 0 && self.receiver_is_instance_of_self(formal_ty, actual_ty) {
                    continue;
                }
                // A `ref list<b8, size N>` parameter stores its payload and carries the access in
                // its mode; a checked sized view is a *value* of that reference type. Both are
                // the two-word borrowed byte-list carrier, so the view feeds the parameter when
                // its referent is the parameter's storage type.
                if immutable_byte_list_value(types, arg_ty.semantic_id())
                    .is_some_and(|payload| self.assignable(MirType::semantic(payload), expected.ty))
                {
                    continue;
                }
                // An access-marked semantic parameter accepts a place carrying its payload:
                // the access mode is an ABI property, not an extra stored value wrapper. Keep
                // the wrapper when the operand is itself a reference value, preserving the
                // by-reference value case; only synthesize the payload witness for place args.
                let (expected_marker, expected_payload) =
                    types.peel_access_marker(expected.ty.semantic_id());
                let (actual_marker, _) = types.peel_access_marker(arg_ty.semantic_id());
                let expected_ty = if expected_marker.is_some()
                    && actual_marker.is_none()
                    && matches!(arg, MirOperand::Place(_))
                {
                    MirType::semantic(expected_payload)
                } else {
                    expected.ty
                };
                self.bind_generic_type_witness(
                    expected_ty,
                    arg_ty,
                    generic_bindings,
                    shape_bindings,
                    policy_bindings,
                    span,
                    call_argument_mismatch(
                        self.context.types.as_table(),
                        index,
                        expected_ty,
                        actual_ty,
                    ),
                );
                if let Some(expected_ty) = self.instantiate_generic_type(
                    expected_ty,
                    generic_bindings,
                    shape_bindings,
                    policy_bindings,
                    span,
                ) {
                    self.require_assignable(
                        arg_ty,
                        expected_ty,
                        span,
                        call_argument_mismatch(
                            self.context.types.as_table(),
                            index,
                            expected_ty,
                            arg_ty,
                        ),
                    );
                }
            }
        }
        arg_types
    }

    /// A method's `self` parameter is spelled as the bare class
    /// (`Struct(def)`), while the receiver of an instantiated generic class is
    /// `Applied(base, args)` whose base is that same class: the receiver is an
    /// instance of the method's `self` class even though the two types are not
    /// identical.
    ///
    /// Aliases and access markers peel away for class identity; any other
    /// shape is not an instance.
    fn receiver_is_instance_of_self(&self, expected: MirType, actual: MirType) -> bool {
        let types = self.context.types.as_table();
        let peel = |mut ty: TypeId| loop {
            match types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                _ => return ty,
            }
        };
        let Type::Struct(expected_def) = types.get(peel(expected.semantic_id())) else {
            return false;
        };
        let Type::Applied(base, _) = types.get(peel(actual.semantic_id())) else {
            return false;
        };
        matches!(types.get(peel(*base)), Type::Struct(def) if def == expected_def)
    }

    /// A size-generic class formal whose applied size names a field axis of
    /// this very argument is dependent on the aggregate it receives: the
    /// callee's instance resolves that size by reading the passed aggregate's
    /// own field at run time, so the argument's applied size is accepted
    /// without static index equality. This is the aggregate counterpart of
    /// the formal-axis wildcard for direct tensor axes; a size witnessed
    /// through another parameter's fields has no by-construction bridge and
    /// stays with the ordinary checks.
    ///
    /// Aliases and access markers peel away for class identity; the applied
    /// bases must be the same class with equally many arguments, and every
    /// argument that is not a bridged size must already compare equal.
    /// Returns `true` only when at least one size argument needed this
    /// bridge, so wholly equal pairs keep their ordinary assignability path.
    fn call_argument_matches_field_axis_formal(
        &self,
        expected: MirType,
        actual: MirType,
        argument: u32,
    ) -> bool {
        let types = self.context.types.as_table();
        let peel = |mut ty: TypeId| loop {
            match types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                _ => return ty,
            }
        };
        let (Type::Applied(expected_base, expected_args), Type::Applied(actual_base, actual_args)) = (
            types.get(peel(expected.semantic_id())),
            types.get(peel(actual.semantic_id())),
        ) else {
            return false;
        };
        if !types.equals(*expected_base, *actual_base) || expected_args.len() != actual_args.len() {
            return false;
        }
        let mut bridged = false;
        for (expected_arg, actual_arg) in expected_args.iter().zip(actual_args) {
            match (expected_arg, actual_arg) {
                (AppliedArg::Size(expected_index), AppliedArg::Size(actual_index)) => {
                    if types.index_equals(*expected_index, *actual_index) {
                        continue;
                    }
                    let IndexExpr::Runtime(RuntimeExtentId::FunctionParameterFieldAxis {
                        parameter,
                        ..
                    }) = types.get_index(*expected_index)
                    else {
                        return false;
                    };
                    // Only a size this argument itself carries resolves inside the
                    // callee from its own parameter; another parameter's field axis
                    // has no by-construction bridge here.
                    if *parameter != argument {
                        return false;
                    }
                    bridged = true;
                }
                (AppliedArg::Type(expected), AppliedArg::Type(actual)) => {
                    if !types.equals(*expected, *actual) {
                        return false;
                    }
                }
                (AppliedArg::Policy(expected), AppliedArg::Policy(actual)) => {
                    if expected != actual {
                        return false;
                    }
                }
                // Distinct argument sorts never bridge: the pair is not the
                // same class application, and the ordinary checks report it.
                (AppliedArg::Type(_), AppliedArg::Size(_) | AppliedArg::Policy(_))
                | (AppliedArg::Size(_), AppliedArg::Type(_) | AppliedArg::Policy(_))
                | (AppliedArg::Policy(_), AppliedArg::Type(_) | AppliedArg::Size(_)) => {
                    return false;
                }
            }
        }
        bridged
    }

    /// A `_` extent in a parameter type falls through to the parameter's own
    /// axis, so the formal dimension is the argument's extent by construction:
    /// a wildcard bound at run time that every argument of the same element
    /// type and rank satisfies. Axes that are not the parameter's own formal
    /// axis must equal the corresponding actual argument axis. This arm is a
    /// static judgement about the formal's shape; unlike the shape-check arm
    /// it requires no recorded runtime witness. Generic formal types, missing carriers, or
    /// unequal concrete axes return `false`. So do wholly index-equal shapes: only a match
    /// needing at least one formal-axis substitution bypasses ordinary assignability.
    ///
    /// `arg_types` holds each argument's validated type in argument order, so a
    /// carrier that is a projected list element still contributes its extents.
    fn call_argument_matches_parameter_axes(
        &self,
        arg_types: &[Option<MirType>],
        expected: MirType,
        actual: MirType,
        argument: u32,
    ) -> bool {
        let types = self.context.types.as_table();
        if crate::generic::type_contains_param(types, expected.semantic_id()) {
            return false;
        }
        // A list of tensors is matched through its element type: the list's own first element
        // carries the extents a formal `FunctionParameterElementAxis` names.
        let (expected_carrier, actual_carrier, listed) =
            peel_list_pair(types, expected.semantic_id(), actual.semantic_id());
        let (Some((expected_element, expected_dims)), Some((actual_element, actual_dims))) = (
            tensor_type_dims(types, expected_carrier),
            tensor_type_dims(types, actual_carrier),
        ) else {
            return false;
        };
        if !types.equals(expected_element, actual_element)
            || expected_dims.len() != actual_dims.len()
        {
            return false;
        }
        let mut wildcard = false;
        for (axis, (expected_dim, actual_dim)) in expected_dims.iter().zip(&actual_dims).enumerate()
        {
            if types.index_equals(*expected_dim, *actual_dim) {
                continue;
            }
            let Some((parameter, formal_axis, element, derived)) =
                formal_axis_of(types, *expected_dim)
            else {
                return false;
            };
            // The formal names this argument's own axis only when both are the same kind of
            // carrier: a list's element axis for a list argument, a tensor axis for a tensor.
            if parameter == argument && formal_axis as usize == axis && element == listed {
                wildcard = true;
                continue;
            }
            let Some(carrier) = arg_types
                .get(parameter as usize)
                .copied()
                .flatten()
                .and_then(|ty| carrier_dims(types, ty.semantic_id(), element))
                .and_then(|dims| dims.get(formal_axis as usize).copied())
            else {
                return false;
            };
            if !derived && !types.index_equals(carrier, *actual_dim) {
                return false;
            }
            wildcard = true;
        }
        wildcard
    }

    /// Whether `actual` satisfies the formal tensor type `expected` because
    /// the recorded `TensorShapeCheck` (`shape_check`, the statement
    /// immediately before the call, carrying the call's operands) proves the
    /// differing runtime axes equal at run time.
    ///
    /// The element type and rank must already match, and every formal
    /// dimension that is not index-equal to the actual must be a
    /// function-parameter axis. The check must have bound that carrier axis
    /// (a size binding whose witness, or a relation endpoint mentioning that
    /// witness, is proven equal to the carrier), and the carrier axis must
    /// equal this argument's axis: trivially when the formal names this
    /// argument's own axis, otherwise through the carrier argument's static
    /// type, or through two runtime extents the check relates.
    ///
    /// Returns `true` only when at least one axis needed this authorization:
    /// a pair that matches statically is left to the ordinary assignability
    /// path, so this witness never masks a genuine element-type mismatch.
    ///
    /// `arg_types` holds each argument's validated type in argument order, so a
    /// carrier that is a projected list element still contributes its extents.
    fn call_argument_matches_shape_check(
        &self,
        arg_types: &[Option<MirType>],
        expected: MirType,
        actual: MirType,
        argument: u32,
        shape_check: Option<&MirRuntimeCall>,
    ) -> bool {
        let Some(shape_check) = shape_check else {
            return false;
        };
        let MirIntrinsic::TensorShapeCheck(check) = &shape_check.intrinsic else {
            return false;
        };
        let types = self.context.types.as_table();
        if crate::generic::type_contains_param(types, expected.semantic_id()) {
            return false;
        }
        let Some((expected_element, expected_dims)) =
            tensor_type_dims(types, expected.semantic_id())
        else {
            return false;
        };
        let Some((actual_element, actual_dims)) = tensor_type_dims(types, actual.semantic_id())
        else {
            return false;
        };
        if !types.equals(expected_element, actual_element)
            || expected_dims.len() != actual_dims.len()
        {
            return false;
        }

        let mut authorized_runtime_axis = false;
        for (axis, (expected_dim, actual_dim)) in expected_dims.iter().zip(&actual_dims).enumerate()
        {
            if types.index_equals(*expected_dim, *actual_dim) {
                continue;
            }
            let IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter,
                axis: formal_axis,
            }) = types.get_index(*expected_dim)
            else {
                return false;
            };
            let carrier = MirShapeExpr::TensorAxis {
                argument: *parameter,
                axis: *formal_axis,
            };
            // The check must have witnessed the carrier axis at run time: a
            // size binding proves it equal to the bound witness, directly or
            // through a relation endpoint that mentions the witness.
            if !check.size_bindings.iter().any(|binding| {
                check.proves_equal(&binding.witness, &carrier)
                    || check.relations.iter().any(|relation| {
                        [&relation.left, &relation.right]
                            .into_iter()
                            .any(|endpoint| {
                                shape_expr_uses_witness(endpoint, &binding.witness)
                                    && check.proves_equal(endpoint, &carrier)
                            })
                    })
            }) {
                return false;
            }
            let Ok(axis) = u32::try_from(axis) else {
                return false;
            };
            let current = MirShapeExpr::TensorAxis { argument, axis };
            if current == carrier {
                authorized_runtime_axis = true;
                continue;
            }
            let Some(carrier_ty) = arg_types.get(*parameter as usize).copied().flatten() else {
                return false;
            };
            let Some((_, carrier_dims)) = tensor_type_dims(types, carrier_ty.semantic_id()) else {
                return false;
            };
            let Some(carrier_dim) = carrier_dims.get(*formal_axis as usize) else {
                return false;
            };
            if types.index_equals(*carrier_dim, *actual_dim) {
                authorized_runtime_axis = true;
                continue;
            }
            if !index_has_runtime_extent(types, *carrier_dim)
                || !index_has_runtime_extent(types, *actual_dim)
            {
                return false;
            }
            if !check.proves_equal(&carrier, &current) {
                return false;
            }
            authorized_runtime_axis = true;
        }
        authorized_runtime_axis
    }

    /// The destination-side counterpart of `call_argument_matches_shape_check`:
    /// a call destination whose declared type differs from the callee's
    /// return type only in formal runtime axes is accepted when the recorded
    /// `TensorShapeCheck` proves those axes equal. Each formal axis is mapped
    /// through the carrier argument it names - that carrier's own axis must be
    /// the destination's axis, and the carrier must itself be an accepted
    /// argument of the same formal type.
    ///
    /// Returns `true` only when at least one axis was mapped; otherwise the
    /// caller falls through to the ordinary destination check. Missing destination, return
    /// type, or check also returns `false`, as do projected/unresolvable destination places.
    /// This is a diagnostic-free predicate; a match bypasses ordinary destination typing.
    /// `arg_types` holds each argument's validated type in argument order, so a
    /// carrier that is a projected list element still contributes its extents.
    pub(crate) fn call_destination_matches_shape_check(
        &self,
        scope: &FunctionScope<'_, '_>,
        destination: Option<&MirPlace>,
        sig: Option<&MirFunctionSignature>,
        arg_types: &[Option<MirType>],
        shape_check: Option<&MirRuntimeCall>,
    ) -> bool {
        let (Some(destination), Some(sig), Some(shape_check)) = (destination, sig, shape_check)
        else {
            return false;
        };
        let expected = sig.return_ty;
        let Some(actual) = direct_operand_type(scope, &MirOperand::Place(destination.clone()))
        else {
            return false;
        };
        let types = self.context.types.as_table();
        if let (
            Type::Applied(expected_base, expected_args),
            Type::Applied(actual_base, actual_args),
        ) = (
            types.get(expected.semantic_id()),
            types.get(actual.semantic_id()),
        ) {
            let MirIntrinsic::TensorShapeCheck(check) = &shape_check.intrinsic else {
                return false;
            };
            return Self::applied_destination_matches_shape_check(
                types,
                *expected_base,
                expected_args,
                *actual_base,
                actual_args,
                check,
            );
        }
        let (Some((element, expected_dims)), Some((actual_element, actual_dims))) = (
            tensor_type_dims(types, expected.semantic_id()),
            tensor_type_dims(types, actual.semantic_id()),
        ) else {
            return false;
        };
        if !types.equals(element, actual_element) || expected_dims.len() != actual_dims.len() {
            return false;
        }
        let mut mapped_runtime_axis = false;
        for (expected_dim, actual_dim) in expected_dims.iter().zip(&actual_dims) {
            if types.index_equals(*expected_dim, *actual_dim) {
                continue;
            }
            let IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis }) =
                types.get_index(*expected_dim)
            else {
                return false;
            };
            let Some(carrier_ty) = arg_types.get(*parameter as usize).copied().flatten() else {
                return false;
            };
            let Some((_, carrier_dims)) = tensor_type_dims(types, carrier_ty.semantic_id()) else {
                return false;
            };
            // The return and its carrier may have different ranks and axes;
            // validate the carrier against its own formal, not the return type.
            let Some(formal) = sig.params.get(*parameter as usize) else {
                return false;
            };
            if !carrier_dims
                .get(*axis as usize)
                .is_some_and(|dim| types.index_equals(*dim, *actual_dim))
                || !self.call_argument_matches_shape_check(
                    arg_types,
                    formal.ty,
                    carrier_ty,
                    *parameter,
                    Some(shape_check),
                )
            {
                return false;
            }
            mapped_runtime_axis = true;
        }
        mapped_runtime_axis
    }

    /// Compare generic aggregate applications whose runtime size arguments are
    /// tied to explicit call-boundary checks. The check must connect each
    /// differing formal tensor axis to that size parameter's scalar witness.
    fn applied_destination_matches_shape_check(
        types: &TypeTable,
        expected_base: TypeId,
        expected_args: &[radix_types::AppliedArg],
        actual_base: TypeId,
        actual_args: &[radix_types::AppliedArg],
        check: &crate::MirShapeCheck,
    ) -> bool {
        if !types.equals(expected_base, actual_base) || expected_args.len() != actual_args.len() {
            return false;
        }
        let mut authorized = false;
        for (ordinal, (expected, actual)) in expected_args.iter().zip(actual_args).enumerate() {
            match (expected, actual) {
                (
                    radix_types::AppliedArg::Type(expected),
                    radix_types::AppliedArg::Type(actual),
                ) => {
                    if !types.equals(*expected, *actual) {
                        return false;
                    }
                }
                (
                    radix_types::AppliedArg::Size(expected),
                    radix_types::AppliedArg::Size(actual),
                ) => {
                    if types.index_equals(*expected, *actual) {
                        continue;
                    }
                    let IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                        parameter,
                        axis,
                    }) = types.get_index(*expected)
                    else {
                        return false;
                    };
                    if !index_has_runtime_extent(types, *actual) {
                        return false;
                    }
                    let Ok(ordinal) = u32::try_from(ordinal) else {
                        return false;
                    };
                    let Some(binding) = check
                        .size_bindings
                        .iter()
                        .find(|binding| binding.parameter == ordinal)
                    else {
                        return false;
                    };
                    let carrier = MirShapeExpr::TensorAxis {
                        argument: *parameter,
                        axis: *axis,
                    };
                    let connected = check.relations.iter().any(|relation| {
                        (check.proves_equal(&relation.left, &carrier)
                            && check.proves_equal(&relation.right, &binding.witness))
                            || (check.proves_equal(&relation.right, &carrier)
                                && check.proves_equal(&relation.left, &binding.witness))
                    });
                    if !connected {
                        return false;
                    }
                    authorized = true;
                }
                _ => return false,
            }
        }
        authorized
    }

    /// Make `actual` a witness for the generic parameters of `expected`.
    ///
    /// An interface-typed `expected` that already accepts `actual` needs no
    /// binding (contract conformance is `assignable`'s job). Otherwise the
    /// generic witness binder records the substitution in
    /// `generic_bindings`/`shape_bindings`. When neither holds, `message` is
    /// reported as the mismatch. Binding failures need not undo partial substitutions;
    /// callers must reject accumulated errors rather than treating bindings as a proof.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bind_generic_type_witness(
        &mut self,
        expected: MirType,
        actual: MirType,
        generic_bindings: &mut GenericTypeBindings,
        shape_bindings: &mut MirShapeBindings,
        policy_bindings: &mut MirPolicyBindings,
        span: Span,
        message: impl Into<String>,
    ) {
        if self.assignable(actual, expected)
            && matches!(
                self.context.types.as_table().get(expected.semantic_id()),
                Type::Interface(_)
            )
        {
            return;
        }
        if crate::generic::bind_generic_type_witness_with_policies(
            self.context.types.as_table(),
            expected,
            actual,
            generic_bindings,
            shape_bindings,
            policy_bindings,
        ) {
            return;
        }
        self.error(span, message);
    }

    /// Substitute bindings using only types/indexes already present in the context's arena.
    ///
    /// Lazily shares one `ExistingTypeIndex` throughout the validation run. The immutable
    /// arena borrow keeps that index coherent; lookup/comparison caches may be populated,
    /// but no semantic nodes are allocated. Success returns a semantic-only `MirType`.
    ///
    /// # Errors
    /// Returns `MirGenericError` at `span` for missing bindings, missing reconstructed
    /// metadata, or invalid concrete index arithmetic. This helper does not append it to
    /// the validator's diagnostics; `instantiate_generic_type` is the reporting wrapper.
    pub(crate) fn instantiate_existing(
        &self,
        ty: MirType,
        generic_bindings: &GenericTypeBindings,
        shape_bindings: &MirShapeBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> Result<MirType, crate::generic::MirGenericError> {
        let types = self.context.types.as_table();
        let index = self
            .existing_type_index
            .get_or_init(|| crate::generic::ExistingTypeIndex::build(types));
        crate::generic::instantiate_existing_generic_type_with_policies(
            types,
            ty,
            generic_bindings,
            shape_bindings,
            policy_bindings,
            span,
            index,
        )
    }

    /// Substitute the accumulated bindings into `ty`, reporting an
    /// instantiation failure (for example an unbound generic parameter) at
    /// `span` and returning `None`.
    pub(crate) fn instantiate_generic_type(
        &mut self,
        ty: MirType,
        generic_bindings: &GenericTypeBindings,
        shape_bindings: &MirShapeBindings,
        policy_bindings: &MirPolicyBindings,
        span: Span,
    ) -> Option<MirType> {
        match self.instantiate_existing(ty, generic_bindings, shape_bindings, policy_bindings, span)
        {
            Ok(ty) => Some(ty),
            Err(error) => {
                self.error(error.span, error.message);
                None
            }
        }
    }

    /// Validate one operand and return its type.
    ///
    /// Places walk their projections; a temp must exist in the function's
    /// temp table; a value id must have been defined earlier in this block
    /// (the scope's value map is per block); a constant is typed by its
    /// literal form. `None` means a missing storage/value ID or failed projection prevented
    /// type recovery. `Some` does not prove initialization, and a projected place may still
    /// have reported an index or representation error while yielding a type.
    pub(crate) fn validate_operand(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        operand: &MirOperand,
        span: Span,
    ) -> Option<MirType> {
        match operand {
            MirOperand::Place(place) => self.validate_place_for_read(scope, place, span),
            MirOperand::Temp(id) => {
                if let Some(ty) = scope.temps.get(id).copied() {
                    Some(ty)
                } else {
                    self.error(span, format!("temp %{} does not exist", id.0));
                    None
                }
            }
            MirOperand::Value(id) => {
                if let Some(ty) = scope.values.get(id).copied() {
                    Some(ty)
                } else {
                    self.error(
                        span,
                        format!("value v{} is not defined earlier in MIR", id.0),
                    );
                    None
                }
            }
            MirOperand::Constant(value) => self.constant_ty(value, span),
        }
    }

    /// Validate a place and return the type its projection chain lands in.
    ///
    /// The base must be a declared local or temp. Each projection is typed
    /// through the context's metadata (field, variant-field, capture, index,
    /// lane, and matrix-cell projections), and index operands are validated as
    /// operands. After each projection except `ClosureCapture` and the
    /// type-preserving `SharedCell`, the physical-representation contract of
    /// the projected base is re-checked: a closure-capture slot's type comes
    /// from closure-environment metadata rather than the projected base type,
    /// so the layout walk does not apply to it. Empty projections return the base type;
    /// `None` means the base or a projection could not be typed. Index and representation
    /// checks can report errors while still returning `Some`. `ProvenIndex` receives the
    /// same type checks as `Index`; no runtime bounds proof is reconstructed here.
    pub(crate) fn validate_place(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        place: &MirPlace,
        span: Span,
    ) -> Option<MirType> {
        self.validate_place_with_mode(scope, place, span, false)
    }

    fn validate_place_for_read(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        place: &MirPlace,
        span: Span,
    ) -> Option<MirType> {
        self.validate_place_with_mode(scope, place, span, true)
    }

    fn validate_place_with_mode(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        place: &MirPlace,
        span: Span,
        list_read: bool,
    ) -> Option<MirType> {
        let mut ty = match place.base {
            MirPlaceBase::Local(id) => {
                if let Some(ty) = scope.locals.get(&id).copied() {
                    ty
                } else {
                    self.error(span, format!("local _{} does not exist", id.0));
                    return None;
                }
            }
            MirPlaceBase::Temp(id) => {
                if let Some(ty) = scope.temps.get(&id).copied() {
                    ty
                } else {
                    self.error(span, format!("temp %{} does not exist", id.0));
                    return None;
                }
            }
        };

        for projection in &place.projections {
            let base_ty = ty;
            ty = match projection {
                MirProjection::Field(field) => self.project_field(ty, *field, span)?,
                MirProjection::VariantField { variant, field } => {
                    self.project_variant_field(ty, *variant, *field, span)?
                }
                MirProjection::ClosureCapture {
                    environment,
                    source,
                } => self.project_closure_capture(*environment, *source, span)?,
                MirProjection::SharedCell => ty,
                MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                    let index_ty = self.validate_operand(scope, index, span);
                    self.project_index(ty, index_ty.map(|ty| (index, ty)), span, list_read)?
                }
                MirProjection::VectorLane(index) => self.project_vector_lane(ty, *index, span)?,
                MirProjection::MatrixCell { row, column } => {
                    self.project_matrix_cell(ty, *row, *column, span)?
                }
                MirProjection::ComplexPart(_) => {
                    let Some(component) = self.context.types.complex_component(ty.semantic_id())
                    else {
                        self.error(span, "complex part projection requires complex base type");
                        return None;
                    };
                    MirType::semantic(component)
                }
            };
            if !matches!(
                projection,
                MirProjection::ClosureCapture { .. } | MirProjection::SharedCell
            ) {
                self.validate_projection_representation(base_ty, ty, projection, span);
            }
        }

        Some(ty)
    }
}

/// Whether `expression` mentions `witness` structurally: identity, or as the
/// base of an affine offset or a division. Used to spot the relation endpoints
/// that carry a bound witness.
fn shape_expr_uses_witness(expression: &MirShapeExpr, witness: &MirShapeExpr) -> bool {
    expression == witness
        || match expression {
            MirShapeExpr::Affine { base, .. } => shape_expr_uses_witness(base, witness),
            MirShapeExpr::Divide { numerator, divisor } if *divisor != 0 => {
                shape_expr_uses_witness(numerator, witness)
            }
            _ => false,
        }
}

/// The formal axis a callee's parameter dimension is built on, and whether it is derived.
///
/// A bare `FunctionParameterAxis` (or element axis) is the axis itself. An affine offset or exact
/// division over one (`N + 2`, `D / 2`) is derived from it: the callee's entry check relates the
/// argument's extent to the formal axis, so the call site holds no static extent to compare.
/// Returns `(parameter, axis, element, derived)`; any other term has no formal axis.
fn formal_axis_of(types: &TypeTable, index: IndexId) -> Option<(u32, u32, bool, bool)> {
    match types.get_index(index) {
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis { parameter, axis }) => {
            Some((*parameter, *axis, false, false))
        }
        IndexExpr::Runtime(RuntimeExtentId::FunctionParameterElementAxis { parameter, axis }) => {
            Some((*parameter, *axis, true, false))
        }
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            let (parameter, axis, element, _) = formal_axis_of(types, *base)?;
            Some((parameter, axis, element, true))
        }
        IndexExpr::Divide { numerator, divisor } if *divisor != 0 => {
            let (parameter, axis, element, _) = formal_axis_of(types, *numerator)?;
            Some((parameter, axis, element, true))
        }
        _ => None,
    }
}

/// Whether an index is transitively built on a runtime extent: affine offsets
/// and divisions are peeled until a leaf is reached. The walk is bounded by
/// the table's index count, so even a cyclic index terminates as non-runtime.
fn index_has_runtime_extent(types: &TypeTable, mut index: IndexId) -> bool {
    for _ in 0..types.index_count() {
        index = match types.get_index(index) {
            IndexExpr::Runtime(_) => return true,
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => *base,
            IndexExpr::Divide { numerator, divisor } if *divisor != 0 => *numerator,
            _ => return false,
        };
    }
    false
}

/// The static type of an operand from the scope maps alone: unprojected
/// places, temps, and statement-defined values. No diagnostics are emitted
/// (the shape-check matchers run as pure predicates); constants and projected
/// places have no static answer here.
fn direct_operand_type(scope: &FunctionScope<'_, '_>, operand: &MirOperand) -> Option<MirType> {
    match operand {
        MirOperand::Place(place) if place.projections.is_empty() => match &place.base {
            MirPlaceBase::Local(id) => scope.locals.get(id).copied(),
            MirPlaceBase::Temp(id) => scope.temps.get(id).copied(),
        },
        MirOperand::Temp(id) => scope.temps.get(id).copied(),
        MirOperand::Value(id) => scope.values.get(id).copied(),
        _ => None,
    }
}

/// The pair a nullable formal presents to the call acceptance ladder's shape and
/// axis rules; the witness binder and the assignability check see the whole pair.
////// Mirrors the generic witness binder's nullable normalization: a `T ∪ none` formal
/// (`... coalesce null`) carries its tensor axes on the payload, so a non-null actual is
/// matched against that payload, and two nullable carriers match payload against payload.
/// `nihil` and non-nullable formals are returned unchanged.
fn nullable_call_pair(types: &TypeTable, expected: MirType, actual: MirType) -> (MirType, MirType) {
    let Some(expected_inner) = types.nullable_inner(expected.semantic_id()) else {
        return (expected, actual);
    };
    if let Some(actual_inner) = types.nullable_inner(actual.semantic_id()) {
        return (
            MirType::semantic(expected_inner),
            MirType::semantic(actual_inner),
        );
    }
    if !matches!(
        types.get(actual.semantic_id()),
        Type::Primitive(Primitive::None)
    ) {
        return (MirType::semantic(expected_inner), actual);
    }
    (expected, actual)
}

/// Peel aliases and access markers off `expected` and `actual`. When both are lists, return their
/// element types and `true`; otherwise return the peeled types and `false`.
fn peel_list_pair(types: &TypeTable, expected: TypeId, actual: TypeId) -> (TypeId, TypeId, bool) {
    let peel = |mut ty: TypeId| {
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = types.get(ty) {
            ty = *inner;
        }
        ty
    };
    let (expected, actual) = (peel(expected), peel(actual));
    match (types.get(expected), types.get(actual)) {
        (Type::Array(expected_element), Type::Array(actual_element)) => {
            (*expected_element, *actual_element, true)
        }
        _ => (expected, actual, false),
    }
}

/// The per-axis dimensions of the tensor a carrier operand's type names: the tensor itself, or
/// with `element` the tensor held by a list.
fn carrier_dims(types: &TypeTable, ty: TypeId, element: bool) -> Option<Vec<IndexId>> {
    let mut ty = ty;
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = types.get(ty) {
        ty = *inner;
    }
    if element {
        let Type::Array(inner) = types.get(ty) else {
            return None;
        };
        ty = *inner;
    }
    tensor_type_dims(types, ty).map(|(_, dims)| dims)
}

/// Peel aliases and access markers to a tensor type and split it into its
/// element and per-axis dimension indexes: a tuple shape contributes one
/// index per axis (an empty tuple is rank zero), any other shape is rank one. The element
/// ID and dimension IDs still belong to `types`; no extent is evaluated. `None` means a
/// non-tensor or an unspecified shape. Alias/reference chains must be acyclic and IDs valid.
pub(super) fn tensor_type_dims(
    types: &TypeTable,
    mut ty: TypeId,
) -> Option<(TypeId, Vec<IndexId>)> {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(element, shape) => {
                let dimensions = match types.get_index(*shape) {
                    IndexExpr::Tuple(dimensions) => dimensions.clone(),
                    IndexExpr::Unspecified => return None,
                    _ => vec![*shape],
                };
                return Some((*element, dimensions));
            }
            _ => return None,
        }
    }
}

/// The mismatch diagnostic for call argument `index`, spelling both sides
/// through the type table.
fn call_argument_mismatch(
    types: &TypeTable,
    index: usize,
    expected: MirType,
    actual: MirType,
) -> String {
    format!(
        "call argument type mismatch (arg {index}: expected {}, got {})",
        spell_type_id(types, expected.semantic_id(), 0),
        spell_type_id(types, actual.semantic_id(), 0),
    )
}

/// Spell a semantic type for a diagnostic, in Faber-facing vocabulary
/// (`list<...>`, `tensor<elem, [dims]>`, width markers). Depth-capped so
/// deeply nested types render as `_` rather than unbounded prose; type
/// parameters render as `T`. Anything without a Faber spelling falls back to
/// the debug form.
fn spell_type_id(types: &TypeTable, id: TypeId, depth: u8) -> String {
    if depth > 6 {
        return "_".to_owned();
    }
    match types.get(id) {
        Type::Primitive(prim) => match prim {
            Primitive::Ascii => "ascii",
            Primitive::Char => "littera",
            Primitive::String => "textus",
            Primitive::Int => "numerus",
            Primitive::Float => "fractus",
            Primitive::Bool => "bivalens",
            Primitive::None => "nihil",
            Primitive::Void => "vacuum",
            Primitive::Never => "numquam",
            Primitive::Unknown => "ignotum",
            Primitive::Bytes => "octeti",
            Primitive::Regex => "regex",
            Primitive::Match => "match",
            Primitive::Json => "json",
            Primitive::Value => "valor",
            Primitive::Instant => "instans",
            Primitive::Signed | Primitive::Unsigned | Primitive::Decimal => prim.canonical_name(),
        }
        .to_owned(),
        // Sized numerics spell as their bare width marker (`i32`, `f32`,
        // `b8`), not the wrapped `number<W>` form.
        Type::SizedNumeric(prim, width) => match prim {
            Primitive::Int | Primitive::Float => width.faber_marker().into_owned(),
            _ => "ignotum".to_owned(),
        },
        Type::Tensor(elem, shape) => format!(
            "tensor<{}, {}>",
            spell_type_id(types, *elem, depth + 1),
            spell_index_at_precedence(types, *shape, depth + 1, 0).0
        ),
        Type::Array(elem) => format!("lista<{}>", spell_type_id(types, *elem, depth + 1)),
        Type::Alias(_, inner) => spell_type_id(types, *inner, depth + 1),
        Type::Param(_) => "T".to_owned(),
        other => format!("{other:?}"),
    }
}

/// Spell one index expression, parenthesizing children that bind more loosely
/// than their parent context (an offset inside a division), and return the
/// precedence of the rendered form (3 atom, 1 additive, 2 division).
fn spell_index_at_precedence(
    types: &TypeTable,
    id: IndexId,
    depth: u8,
    parent_precedence: u8,
) -> (String, u8) {
    if depth > 6 {
        return ("_".to_owned(), 3);
    }
    match types.get_index(id) {
        IndexExpr::Literal(n) => (n.to_string(), 3),
        IndexExpr::Runtime(source) => (format!("<runtime:{source:?}>"), 3),
        IndexExpr::LengthRange {
            min,
            max,
            inclusive,
        } => {
            let glyph = if *inclusive { "…" } else { "‥" };
            let high = max.map_or_else(
                || "∞".to_owned(),
                |value| (if *inclusive { value } else { value + 1 }).to_string(),
            );
            (format!("{min} {glyph} {high}"), 3)
        }
        IndexExpr::Affine { base, offset } => {
            let (base, _) = spell_index_at_precedence(types, *base, depth + 1, 1);
            let text = match (*offset).cmp(&0) {
                std::cmp::Ordering::Less => format!("{base} - {}", offset.unsigned_abs()),
                std::cmp::Ordering::Greater => format!("{base} + {offset}"),
                std::cmp::Ordering::Equal => base,
            };
            parenthesize_index(text, 1, parent_precedence)
        }
        IndexExpr::Scale { base, factor } => {
            let (base, _) = spell_index_at_precedence(types, *base, depth + 1, 2);
            parenthesize_index(format!("{base} * {factor}"), 2, parent_precedence)
        }
        IndexExpr::Divide { numerator, divisor } => {
            let (numerator, _) = spell_index_at_precedence(types, *numerator, depth + 1, 2);
            parenthesize_index(format!("{numerator} / {divisor}"), 2, parent_precedence)
        }
        IndexExpr::Add { lhs, rhs } => {
            let (lhs, _) = spell_index_at_precedence(types, *lhs, depth + 1, 1);
            let (rhs, _) = spell_index_at_precedence(types, *rhs, depth + 1, 1);
            parenthesize_index(format!("{lhs} + {rhs}"), 1, parent_precedence)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let (lhs, _) = spell_index_at_precedence(types, *lhs, depth + 1, 1);
            let (rhs, _) = spell_index_at_precedence(types, *rhs, depth + 1, 2);
            parenthesize_index(format!("{lhs} - {rhs}"), 1, parent_precedence)
        }
        IndexExpr::Tuple(dims) => {
            let parts = dims
                .iter()
                .map(|dim| spell_index_at_precedence(types, *dim, depth + 1, 0).0)
                .collect::<Vec<_>>();
            (format!("[{}]", parts.join(", ")), 3)
        }
        IndexExpr::Param(_) => ("N".to_owned(), 3),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => ("_".to_owned(), 3),
    }
}

/// Wrap `text` in parentheses when its `precedence` binds more loosely than
/// the parent context it appears in.
fn parenthesize_index(text: String, precedence: u8, parent_precedence: u8) -> (String, u8) {
    if precedence < parent_precedence {
        (format!("({text})"), precedence)
    } else {
        (text, precedence)
    }
}
