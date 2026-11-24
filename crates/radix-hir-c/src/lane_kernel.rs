//! Lane kernels lowered onto the host chunk pool (`runtime/c/faber_lane_launch.h`).
//!
//! Admission is deliberately narrower than ordinary host emission: the kernel body is exactly one
//! lane loop over a tensor parameter, and the lane body may hold only scalar locals, structured
//! `if`/`while` control flow, stores to mutable tensor parameters, reads from tensor parameters,
//! static-text throws, and calls to verified scalar helpers. Everything else keeps a named refusal.
//! Lowering emits one context typedef with the tensor handles, one chunk callback that walks its lane
//! range in row-major order and logs element stores, and a launch call in the kernel's own C
//! function. Reads stay on the untouched storage, which is the launch-start snapshot, because
//! nothing publishes until after the join.

use crate::error::{not_yet, unsupported};
use crate::helpers::Helper;
use crate::items::Returns;
use crate::names::Namer;
use crate::ty::{IntWidth, TensorElem, Ty, TypeView, classify, classify_ref};
use crate::{Emitter, Local};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirIteraMode,
    HirLiteral, HirLocal, HirStatement, HirStatementKind,
};
use std::fmt::Write as _;

/// The refusal every kernel without a verified plan has kept since the grid slice: a body that
/// folds no grid reduction and carries no lane loop has no execution protocol on this target.
pub(crate) const GRID_PLAN_REFUSAL: &str =
    "kernel without a verified C grid-reduction execution plan";

/// Named refusal: statements around the lane loop change what a launch would have to order.
pub(crate) const LANE_STATEMENTS_REFUSAL: &str = "lane kernel statements around the lane loop";
/// Named refusal: a lane fault needs a failable kernel channel.
pub(crate) const LANE_FAULT_REFUSAL: &str = "lane kernel fault channel";
/// Named refusal: a lane fault payload must not allocate in the chunk callback.
pub(crate) const LANE_FAULT_ALLOCATION_REFUSAL: &str = "lane kernel fault payload allocation";
/// Named refusal: a lane body that allocates cannot run inside a launch chunk.
pub(crate) const LANE_ALLOCATION_REFUSAL: &str = "lane kernel allocation";
/// Named refusal: a scan needs cross-lane ordering the chunk pool does not carry yet.
pub(crate) const LANE_SCAN_REFUSAL: &str = "lane kernel scan";
/// Named refusal: a throw raises a fault the launch cannot record yet.
pub(crate) const LANE_THROW_REFUSAL: &str = "lane kernel throw";
/// Named refusal: window and offset addressing is a later lane-access form.
pub(crate) const LANE_WINDOW_REFUSAL: &str = "lane kernel window or offset";
/// Named refusal: nested loops inside a lane body are not part of the verified subset.
pub(crate) const LANE_NESTED_LOOP_REFUSAL: &str = "lane kernel nested loop";
/// Named refusal: a `return` inside the lane body would exit the chunk, not the kernel.
pub(crate) const LANE_RETURN_REFUSAL: &str = "lane kernel return inside the lane loop";
/// Named refusal: `rumpe`/`perge` would leave the chunk loop mid-launch.
pub(crate) const LANE_EXIT_REFUSAL: &str = "lane kernel loop exit";
/// Named refusal: calls have no verified read-only carrier inside a launch chunk.
pub(crate) const LANE_CALL_REFUSAL: &str = "lane kernel call";
/// Named refusal: the loop head names something other than a tensor parameter.
pub(crate) const LANE_SOURCE_REFUSAL: &str = "lane kernel source outside a tensor parameter";
/// Named refusal: the launch carries no result value.
pub(crate) const LANE_RESULT_REFUSAL: &str = "lane kernel result outside a void launch";
/// Named refusal: stores must name a mutable tensor parameter.
pub(crate) const LANE_STORE_REFUSAL: &str = "lane kernel store outside a mutable tensor parameter";
/// Named refusal: a scalar reference parameter has no by-value carrier in the context.
pub(crate) const LANE_CAPTURE_REFUSAL: &str = "lane kernel capture without a by-value carrier";
/// Named refusal: a parameter outside tensors and by-value scalars.
pub(crate) const LANE_PARAMETER_REFUSAL: &str =
    "lane kernel parameter outside a tensor or scalar carrier";
/// Named refusal: a local without a non-allocating scalar carrier.
pub(crate) const LANE_LOCAL_REFUSAL: &str =
    "lane kernel local without a non-allocating scalar carrier";
/// Named refusal: the source tensor's element family has no verified lane carrier.
pub(crate) const LANE_SOURCE_ELEMENT_REFUSAL: &str = "lane kernel source outside a numeric tensor";
/// Named refusal: any other construct outside the verified scalar store subset.
pub(crate) const LANE_BODY_REFUSAL: &str = "lane kernel body outside the scalar subset";

/// The verified shape of one lane kernel: the sole lane loop of the kernel body.
pub(crate) struct LaneShape<'a> {
    /// The iteration source parameter's definition.
    pub(crate) source: DefId,
    /// Coordinate bindings from the loop head, in axis order.
    pub(crate) coordinates: Vec<(DefId, radix_lexer::Symbol)>,
    /// The lane element binding.
    pub(crate) binding: (DefId, radix_lexer::Symbol),
    /// The loop body block.
    pub(crate) body: &'a HirBlock,
}

/// Whether one statement is the lane loop of a kernel body.
fn lane_loop(statement: &HirStatement) -> bool {
    matches!(
        &statement.kind,
        HirStatementKind::Expr(expr)
            if matches!(&expr.kind, HirExpressionKind::Itera { mode: HirIteraMode::Ex, filum: Some(_), .. })
    )
}

/// Decompose the kernel body into its lane loop, or name why it is not one.
///
/// A kernel whose body holds the loop among other statements names the surrounding statements;
/// a body with no lane loop at all keeps the catch-all grid-plan refusal it has always carried.
pub(crate) fn lane_shape(function: &HirFunction) -> Result<LaneShape<'_>, &'static str> {
    let Some(body) = &function.body else {
        return Err(GRID_PLAN_REFUSAL);
    };
    let sole_loop = match (body.statements.as_slice(), body.expr.as_deref()) {
        ([only], None) if lane_loop(only) => Some(only),
        _ => None,
    };
    let Some(HirStatementKind::Expr(expr)) = sole_loop.map(|statement| &statement.kind) else {
        let has_lane = body.statements.iter().any(lane_loop)
            || body.expr.as_ref().is_some_and(|expr| {
                matches!(&expr.kind, HirExpressionKind::Itera { filum: Some(_), .. })
            });
        return Err(if has_lane {
            LANE_STATEMENTS_REFUSAL
        } else {
            GRID_PLAN_REFUSAL
        });
    };
    let HirExpressionKind::Itera {
        coordinates,
        binding,
        binding_name,
        iter,
        body: lane_body,
        ..
    } = &expr.kind
    else {
        return Err(GRID_PLAN_REFUSAL);
    };
    let HirExpressionKind::Path(source) = &iter.kind else {
        return Err(LANE_SOURCE_REFUSAL);
    };
    Ok(LaneShape {
        source: *source,
        coordinates: coordinates.clone(),
        binding: (*binding, *binding_name),
        body: lane_body,
    })
}

/// Whether one analyzed class is a scalar carrier a lane body can hold.
fn scalar_carrier(class: Ty) -> bool {
    matches!(
        class,
        Ty::Float | Ty::Float32 | Ty::Int | Ty::Sized(_) | Ty::Bool
    )
}

/// Facts about one lane body: the scalar locals it declares and the first construct
/// outside the verified subset, named once and kept.
struct LaneFacts<'a> {
    types: TypeView<'a>,
    /// Every tensor parameter, with whether the launch may write it.
    tensor_params: FxHashMap<DefId, bool>,
    /// Scalar kernel helpers available to direct calls from this lane body; value says failable.
    scalar_helpers: FxHashMap<DefId, bool>,
    /// Whether this lane kernel can deliver a fault to its caller.
    failable: bool,
    declared: FxHashSet<DefId>,
    local_types: Vec<radix_types::TypeId>,
    coordinate_depth: usize,
    reason: Option<&'static str>,
}

impl LaneFacts<'_> {
    fn refuse(&mut self, reason: &'static str) {
        if self.reason.is_none() {
            self.reason = Some(reason);
        }
    }

    /// Check one bracket access: its base must be a tensor parameter, and a coordinate
    /// tuple may hold only scalar expressions — a range names a window or offset.
    fn visit_tensor_access(
        &mut self,
        base: &HirExpression,
        indices: &HirExpression,
        writing: bool,
    ) {
        let HirExpressionKind::Path(id) = &base.kind else {
            self.refuse(LANE_BODY_REFUSAL);
            return;
        };
        let Some(writable) = self.tensor_params.get(id).copied() else {
            self.refuse(LANE_BODY_REFUSAL);
            return;
        };
        if writing && !writable {
            self.refuse(LANE_STORE_REFUSAL);
            return;
        }
        if let HirExpressionKind::Array(elements) = &indices.kind {
            for element in elements {
                match element {
                    HirArrayElement::Expr(coordinate) => {
                        self.coordinate_depth += 1;
                        self.visit_expr(coordinate);
                        self.coordinate_depth -= 1;
                    }
                    _ => self.refuse(LANE_WINDOW_REFUSAL),
                }
            }
        } else {
            self.coordinate_depth += 1;
            self.visit_expr(indices);
            self.coordinate_depth -= 1;
        }
        self.visit_expr(base);
    }
}

impl HirVisitor for LaneFacts<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if self.reason.is_some() {
            return;
        }
        self.declared.insert(local.def_id);
        match local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
        {
            Some(ty) => self.local_types.push(ty),
            None => self.refuse(LANE_BODY_REFUSAL),
        }
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        if self.reason.is_some() {
            return;
        }
        match &statement.kind {
            HirStatementKind::Local(_) => {}
            HirStatementKind::Redde(_)
            | HirStatementKind::ReddeFilum(_)
            | HirStatementKind::Custodi(_) => {
                self.refuse(LANE_RETURN_REFUSAL);
                return;
            }
            HirStatementKind::Rumpe | HirStatementKind::Perge => {
                self.refuse(LANE_EXIT_REFUSAL);
                return;
            }
            HirStatementKind::IncDec(inc) => {
                if !matches!(inc.target.kind, HirExpressionKind::Path(_)) {
                    self.refuse(LANE_BODY_REFUSAL);
                    return;
                }
            }
            _ => {}
        }
        walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        use HirExpressionKind as E;
        if self.reason.is_some() {
            return;
        }
        match &expr.kind {
            E::Path(_) => {}
            E::Literal(
                HirLiteral::Int(_)
                | HirLiteral::Float(_)
                | HirLiteral::FloatText { .. }
                | HirLiteral::Bool(_),
            ) => {}
            E::Binary(..) | E::Unary(..) => {
                // Only scalar arithmetic has a verified non-allocating carrier; text or
                // collection operators would allocate inside a launch chunk.
                match expr.ty.map(|ty| classify(self.types, ty)) {
                    Some(Ok(class)) if scalar_carrier(class) => {}
                    _ => self.refuse(LANE_BODY_REFUSAL),
                }
            }
            E::Block(_) | E::Dum(..) | E::Loop(_) => {}
            E::Si {
                then_catch: None, ..
            } => {}
            E::Si {
                then_catch: Some(_),
                ..
            } => {
                self.refuse(LANE_THROW_REFUSAL);
                return;
            }
            E::Assign(place, value) => {
                match &place.kind {
                    E::Path(_) => self.visit_expr(place),
                    E::Index(base, indices) => self.visit_tensor_access(base, indices, true),
                    _ => {
                        self.refuse(LANE_BODY_REFUSAL);
                        return;
                    }
                }
                self.visit_expr(value);
                return;
            }
            E::Index(base, indices) => {
                self.visit_tensor_access(base, indices, false);
                return;
            }
            E::Scan { .. } => {
                self.refuse(LANE_SCAN_REFUSAL);
                return;
            }
            E::Throw(payload) => {
                if !self.failable {
                    self.refuse(LANE_THROW_REFUSAL);
                    return;
                }
                if !matches!(&payload.kind, E::Literal(HirLiteral::String(_))) {
                    self.refuse(LANE_FAULT_ALLOCATION_REFUSAL);
                    return;
                }
                return;
            }
            E::Call(callee, type_args, args, arm) => {
                let E::Path(def_id) = &callee.kind else {
                    self.refuse(LANE_CALL_REFUSAL);
                    return;
                };
                let Some(failable) = self.scalar_helpers.get(def_id).copied() else {
                    self.refuse(LANE_CALL_REFUSAL);
                    return;
                };
                if !type_args.is_empty() || arm.is_some() {
                    self.refuse(LANE_CALL_REFUSAL);
                    return;
                }
                if failable && !self.failable {
                    self.refuse(LANE_FAULT_REFUSAL);
                    return;
                }
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                return;
            }
            E::Handled { .. }
            | E::Trap(_)
            | E::CallDefault { .. }
            | E::Panic(_)
            | E::Adfirma(..) => {
                self.refuse(LANE_THROW_REFUSAL);
                return;
            }
            E::MethodCall(..) => {
                self.refuse(LANE_CALL_REFUSAL);
                return;
            }
            E::Intervallum { .. } => {
                self.refuse(if self.coordinate_depth > 0 {
                    LANE_WINDOW_REFUSAL
                } else {
                    LANE_BODY_REFUSAL
                });
                return;
            }
            E::Conversio { .. } => {
                // A scalar destination is a non-allocating carrier (its failable routes end
                // the program by trap, as they do outside a launch); any wider destination —
                // text, vector, list — allocates inside a launch chunk. The payload decides
                // its own arm once the destination is scalar.
                match expr.ty.map(|ty| classify(self.types, ty)) {
                    Some(Ok(class)) if scalar_carrier(class) => {}
                    Some(Ok(_)) => {
                        self.refuse(LANE_ALLOCATION_REFUSAL);
                        return;
                    }
                    _ => {
                        self.refuse(LANE_BODY_REFUSAL);
                        return;
                    }
                }
            }
            E::Widen { .. } | E::Verte { .. } => {}
            E::Itera { .. }
            | E::IteraRange { .. }
            | E::IteraLockstep { .. }
            | E::Reduction { .. } => {
                self.refuse(LANE_NESTED_LOOP_REFUSAL);
                return;
            }
            E::Array(_)
            | E::Tuple(..)
            | E::Struct(..)
            | E::Vacua
            | E::Scriptum(..)
            | E::Scribe(..)
            | E::Clausura(..) => {
                self.refuse(LANE_ALLOCATION_REFUSAL);
                return;
            }
            _ => {
                self.refuse(LANE_BODY_REFUSAL);
                return;
            }
        }
        walk_expr(self, expr);
    }
}

/// Facts that keep a scalar helper safe to call from a chunk callback.
struct ScalarHelperFacts<'a> {
    types: TypeView<'a>,
    reason: Option<&'static str>,
    local_types: Vec<radix_types::TypeId>,
}

impl HirVisitor for ScalarHelperFacts<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if self.reason.is_some() {
            return;
        }
        match local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
        {
            Some(ty) => self.local_types.push(ty),
            None => self.reason = Some(LANE_LOCAL_REFUSAL),
        }
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        if self.reason.is_some() {
            return;
        }
        if matches!(
            statement.kind,
            HirStatementKind::ReddeFilum(_)
                | HirStatementKind::Custodi(_)
                | HirStatementKind::Rumpe
                | HirStatementKind::Perge
        ) {
            self.reason = Some(LANE_RETURN_REFUSAL);
            return;
        }
        walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        use HirExpressionKind as E;
        if self.reason.is_some() {
            return;
        }
        match &expr.kind {
            E::Path(_)
            | E::Literal(
                HirLiteral::Int(_)
                | HirLiteral::Float(_)
                | HirLiteral::FloatText { .. }
                | HirLiteral::Bool(_)
                | HirLiteral::String(_),
            ) => {}
            E::Binary(..) | E::Unary(..) => {
                if !expr
                    .ty
                    .map(|ty| classify(self.types, ty).is_ok_and(scalar_carrier))
                    .unwrap_or(false)
                {
                    self.reason = Some(LANE_BODY_REFUSAL);
                    return;
                }
            }
            E::Block(_) | E::Dum(..) | E::Loop(_) => {}
            E::Si {
                then_catch: None, ..
            } => {}
            E::Throw(payload) => {
                if !matches!(&payload.kind, E::Literal(HirLiteral::String(_))) {
                    self.reason = Some(LANE_FAULT_ALLOCATION_REFUSAL);
                    return;
                }
            }
            E::Conversio { .. } => {
                if !expr
                    .ty
                    .map(|ty| classify(self.types, ty).is_ok_and(scalar_carrier))
                    .unwrap_or(false)
                {
                    self.reason = Some(LANE_ALLOCATION_REFUSAL);
                    return;
                }
            }
            E::Widen { .. } | E::Verte { .. } => {}
            E::Scan { .. } => {
                self.reason = Some(LANE_SCAN_REFUSAL);
                return;
            }
            E::Itera { .. }
            | E::IteraRange { .. }
            | E::IteraLockstep { .. }
            | E::Reduction { .. } => {
                self.reason = Some(LANE_NESTED_LOOP_REFUSAL);
                return;
            }
            E::Array(_)
            | E::Tuple(..)
            | E::Struct(..)
            | E::Vacua
            | E::Scriptum(..)
            | E::Scribe(..)
            | E::Clausura(..) => {
                self.reason = Some(LANE_ALLOCATION_REFUSAL);
                return;
            }
            E::Call(..) | E::MethodCall(..) => {
                self.reason = Some(LANE_CALL_REFUSAL);
                return;
            }
            _ => {
                self.reason = Some(LANE_BODY_REFUSAL);
                return;
            }
        }
        walk_expr(self, expr);
    }
}

/// Whether a kernel function is safe to lower as an ordinary scalar helper function.
pub(crate) fn scalar_helper_plan(
    emitter: &Emitter,
    function: &HirFunction,
) -> Result<bool, CodegenError> {
    if !function.is_kernel || !function.type_params.is_empty() || function.body.is_none() {
        return Ok(false);
    }
    for param in &function.params {
        if classify_ref(emitter.type_view(), param.ty)?.is_some()
            || !scalar_carrier(classify(emitter.type_view(), param.ty)?)
        {
            return Ok(false);
        }
    }
    if let Some(ret_ty) = function.ret_ty
        && crate::ty::returns(emitter.type_view(), ret_ty)?.is_some_and(|ret| !scalar_carrier(ret))
    {
        return Ok(false);
    }
    let mut facts = ScalarHelperFacts {
        types: emitter.type_view(),
        reason: None,
        local_types: Vec::new(),
    };
    if let Some(body) = &function.body {
        facts.visit_block(body);
    }
    if facts.reason.is_some() {
        return Ok(false);
    }
    for ty in facts.local_types {
        if !scalar_carrier(classify(emitter.type_view(), ty)?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Work out the lane-launch plan for one kernel: the body must be exactly one lane loop over
/// a tensor parameter, the launch carries no result, and every parameter must be a tensor or a
/// by-value scalar. Each refusal keeps a named reason.
pub(crate) fn lane_launch_plan(
    emitter: &Emitter,
    function: &HirFunction,
) -> Result<Result<(), &'static str>, CodegenError> {
    let shape = lane_shape(function).map_err(|reason| not_yet(reason))?;
    let Some(ret_ty) = function.ret_ty else {
        return Ok(Err(GRID_PLAN_REFUSAL));
    };
    if crate::ty::returns(emitter.type_view(), ret_ty)?.is_some() {
        return Ok(Err(LANE_RESULT_REFUSAL));
    }
    let mut tensors = FxHashSet::default();
    let mut writable = FxHashSet::default();
    for param in &function.params {
        let class = classify(emitter.type_view(), param.ty)?;
        match class {
            Ty::Tensor(elem) => {
                if !matches!(
                    elem,
                    TensorElem::Float
                        | TensorElem::Float32
                        | TensorElem::Int
                        | TensorElem::Sized(_)
                ) {
                    return Ok(Err(LANE_SOURCE_ELEMENT_REFUSAL));
                }
                tensors.insert(param.def_id);
                if classify_ref(emitter.type_view(), param.ty)?.is_some() {
                    writable.insert(param.def_id);
                }
            }
            _ if scalar_carrier(class) => {
                if classify_ref(emitter.type_view(), param.ty)?.is_some() {
                    return Ok(Err(LANE_CAPTURE_REFUSAL));
                }
            }
            _ => return Ok(Err(LANE_PARAMETER_REFUSAL)),
        }
    }
    if !tensors.contains(&shape.source) {
        return Ok(Err(LANE_SOURCE_REFUSAL));
    }
    // The source may be a mutable parameter; its lane reads stay on the launch-start
    // snapshot, so admission needs no ordering beyond the write-independence rule.
    Ok(emitter
        .lane_body_refusal(&shape, &tensors, &writable, function.err_ty.is_some())?
        .map_or(Ok(()), Err))
}

impl Emitter<'_> {
    /// Return the named refusal for a lane kernel body, or `None` when the body stays inside
    /// the verified subset: scalar locals, `if`/`while`, tensor-parameter stores and reads.
    pub(crate) fn lane_body_refusal(
        &self,
        shape: &LaneShape<'_>,
        tensors: &FxHashSet<DefId>,
        writable: &FxHashSet<DefId>,
        failable: bool,
    ) -> Result<Option<&'static str>, CodegenError> {
        let mut facts = LaneFacts {
            types: self.type_view(),
            tensor_params: tensors
                .iter()
                .map(|id| (*id, writable.contains(id)))
                .collect(),
            scalar_helpers: self.scalar_helpers.clone(),
            failable,
            declared: FxHashSet::default(),
            local_types: Vec::new(),
            coordinate_depth: 0,
            reason: None,
        };
        facts.visit_block(shape.body);
        if let Some(reason) = facts.reason {
            return Ok(Some(reason));
        }
        for ty in &facts.local_types {
            if !scalar_carrier(classify(self.type_view(), *ty)?) {
                return Ok(Some(LANE_LOCAL_REFUSAL));
            }
        }
        Ok(None)
    }

    /// Lower an admitted lane kernel: push the context typedef and chunk callback onto the
    /// lane helper list, and write the launch into the kernel's own C function body.
    pub(crate) fn lane_launch_body(
        &mut self,
        out: &mut String,
        function: &HirFunction,
    ) -> Result<(), CodegenError> {
        let shape = lane_shape(function).map_err(not_yet)?;
        let source_param = function
            .params
            .iter()
            .find(|param| param.def_id == shape.source)
            .ok_or_else(|| unsupported("lane source outside the kernel signature"))?;
        let Ty::Tensor(source_elem) = classify(self.type_view(), source_param.ty)? else {
            return Err(unsupported("lane source outside a tensor parameter"));
        };
        let id = self.lane_kernel_seq;
        self.lane_kernel_seq += 1;
        let context_name = format!("faber_lane_context_{id}");
        let chunk_name = format!("faber_lane_chunk_{id}");
        let ctx_local = format!("faber_lane_ctx_{id}");
        let marker = source_elem.marker();
        let source_field = format!("tensor_{}", shape.source.0);
        self.support.need(Helper::LaneLaunch);
        self.support.need(Helper::Trap);

        // One handle per tensor parameter and one carrier per by-value scalar; the launch
        // writes name their mutable destination by launch-local ordinal, counting from 0.
        let mut context_decl = format!("typedef struct {context_name} {{\n");
        let mut initializers = Vec::new();
        // Helper signatures keep the program-wide arena ABI inside this separate callback.
        if self.arena {
            context_decl.push_str("    faber_arena *arena;\n");
            initializers.push("faber_a".to_owned());
        }
        let mut writes: Vec<(DefId, u32)> = Vec::new();
        let mut next_ordinal = 0u32;
        for param in &function.params {
            let class = classify(self.type_view(), param.ty)?;
            self.need_class(class);
            let local = match self.locals.get(&param.def_id) {
                Some(local) => Local {
                    name: local.name.clone(),
                    ty: local.ty,
                    constant: local.constant,
                },
                None => return Err(unsupported("lane parameter outside the definition locals")),
            };
            let pointer = classify_ref(self.type_view(), param.ty)?.is_some();
            match class {
                Ty::Tensor(te) => {
                    let field = format!("tensor_{}", param.def_id.0);
                    writeln!(context_decl, "    faber_tensor_{} {field};", te.marker()).ok();
                    initializers.push(if pointer {
                        format!("(*{})", local.name)
                    } else {
                        local.name.clone()
                    });
                    if pointer {
                        writes.push((param.def_id, next_ordinal));
                        next_ordinal += 1;
                    }
                }
                _ => {
                    let field = format!("capture_{}", param.def_id.0);
                    writeln!(context_decl, "    {};", self.declare(class, &field, false)?).ok();
                    initializers.push(local.name.clone());
                }
            }
        }
        context_decl.push_str(&format!("}} {context_name};\n"));

        // The callback is one C function of its own: install a fresh scope so binding
        // names cannot collide with the kernel's, and restore every field afterwards.
        // The lane flag resets with them, so a nested function body never inherits it.
        let outer_locals = std::mem::take(&mut self.locals);
        let outer_scope = std::mem::replace(&mut self.scope, Namer::program_scope());
        let outer_returns = std::mem::replace(&mut self.returns, Returns::Void);
        let outer_current = self.current.take();
        let outer_loops = std::mem::take(&mut self.loops);
        let outer_depth = std::mem::take(&mut self.depth);
        let outer_exits = std::mem::take(&mut self.fac_exits);
        let lane_fault_class = function
            .err_ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?;
        let outer_lane_log = self.lane_store_log.take();
        let outer_lane_fault_class = self.lane_fault_class.take();
        self.lane_store_log = Some(writes.iter().copied().collect());
        self.lane_fault_class = lane_fault_class;
        // Module constants stay readable inside the callback.
        for (def_id, local) in &outer_locals {
            if local.name.starts_with("k_") {
                self.locals.insert(
                    *def_id,
                    Local {
                        name: local.name.clone(),
                        ty: local.ty,
                        constant: local.constant,
                    },
                );
            }
        }
        for param in &function.params {
            let class = classify(self.type_view(), param.ty)?;
            let field = match class {
                Ty::Tensor(_) => format!("tensor_{}", param.def_id.0),
                _ => format!("capture_{}", param.def_id.0),
            };
            self.locals.insert(
                param.def_id,
                Local {
                    name: format!("ctx->{field}"),
                    ty: class,
                    constant: None,
                },
            );
        }

        let arena = if self.arena {
            "    faber_arena *faber_a = ctx->arena;\n"
        } else {
            ""
        };
        let mut helper = format!(
            "static int {chunk_name}(void *opaque, size_t lo, size_t hi, faber_lane_log *log, size_t *fault_lane, void **fault_error) {{\n    const {context_name} *ctx = opaque;\n    (void)ctx;\n    (void)fault_lane;\n    (void)fault_error;\n{arena}"
        );
        if writes.is_empty() {
            helper.push_str("    (void)log;\n");
        }
        self.depth = 2;
        self.line(
            &mut helper,
            "for (size_t linear = lo; linear < hi; linear++) {",
        );
        self.depth = 3;
        for (axis, (def_id, name)) in shape.coordinates.iter().enumerate() {
            let kind = self
                .names
                .binding_kind(*def_id)
                .ok_or_else(|| unsupported("unclassified lane coordinate"))?;
            let name = self.scope.claim(&prefixed_binding_name(
                kind,
                self.names.resolve_symbol(*name),
            ));
            let trailing = (axis + 1..shape.coordinates.len()).fold(
                "INT64_C(1)".to_owned(),
                |stride, axis| {
                    format!("({stride} * faber_tensor_{marker}_shape(ctx->{source_field})[{axis}])")
                },
            );
            self.line(
                &mut helper,
                &format!(
                    "int32_t {name} = (int32_t)(((int64_t)linear / {trailing}) % faber_tensor_{marker}_shape(ctx->{source_field})[{axis}]);"
                ),
            );
            self.line(&mut helper, &format!("(void){name};"));
            self.locals.insert(
                *def_id,
                Local {
                    name,
                    ty: Ty::Sized(IntWidth::I32),
                    constant: None,
                },
            );
        }
        let kind = self
            .names
            .binding_kind(shape.binding.0)
            .ok_or_else(|| unsupported("unclassified lane element"))?;
        let binding = self.scope.claim(&prefixed_binding_name(
            kind,
            self.names.resolve_symbol(shape.binding.1),
        ));
        let scalar = source_elem.c_type();
        self.line(
            &mut helper,
            &format!("{scalar} {binding} = faber_tensor_{marker}_flat_at(ctx->{source_field}, (int64_t)linear);"),
        );
        self.line(&mut helper, &format!("(void){binding};"));
        self.locals.insert(
            shape.binding.0,
            Local {
                name: binding,
                ty: source_elem.ty(),
                constant: None,
            },
        );
        // A mutable tensor parameter is a plain handle field here, not the caller's
        // pointer: lift the reference identity while the callback body is written.
        let lifted: Vec<DefId> = function
            .params
            .iter()
            .map(|param| param.def_id)
            .filter(|def_id| self.ref_params.contains(def_id))
            .collect();
        for def_id in &lifted {
            self.ref_params.remove(def_id);
        }
        let result = self.block(&mut helper, shape.body);
        for def_id in &lifted {
            self.ref_params.insert(*def_id);
        }
        self.locals = outer_locals;
        self.scope = outer_scope;
        self.returns = outer_returns;
        self.current = outer_current;
        self.loops = outer_loops;
        self.depth = outer_depth;
        self.fac_exits = outer_exits;
        self.lane_store_log = outer_lane_log;
        self.lane_fault_class = outer_lane_fault_class;
        result?;
        self.depth = 2;
        self.line(&mut helper, "}");
        self.depth = 0;
        self.line(&mut helper, "return 0;");
        self.line(&mut helper, "}");
        self.lane_kernel_helpers.push(context_decl + &helper);

        // The kernel's own C function builds the context, names the launch-start
        // buffer table, and dispatches the lane range over the worker policy.
        let fault_lane = format!("faber_lane_fault_{id}");
        let fault_error = format!("faber_lane_fault_error_{id}");
        self.line(
            out,
            &format!(
                "{context_name} {ctx_local} = {{ {} }};",
                initializers.join(", ")
            ),
        );
        self.line(out, &format!("size_t {fault_lane};"));
        self.line(out, &format!("void *{fault_error};"));
        if writes.is_empty() {
            let launch = format!(
                "faber_lane_launch(faber_tensor_{marker}_length({ctx_local}.{source_field}), faber_generated_worker_count(), &{ctx_local}, {chunk_name}, NULL, 0, &{fault_lane}, &{fault_error})"
            );
            if function.err_ty.is_some() {
                self.line(
                    out,
                    &format!(
                        "if ({launch} != 0) {{ *faber_e = (faber_chan){{true, (const void *){fault_error}}}; goto faber_fail; }}"
                    ),
                );
            } else {
                self.line(out, &format!("(void){launch};"));
            }
        } else {
            let buffers: Vec<String> = writes
                .iter()
                .map(|(def_id, _)| format!("(void *){ctx_local}.tensor_{}.storage->data", def_id.0))
                .collect();
            self.line(
                out,
                &format!(
                    "void *faber_lane_buffers_{id}[] = {{ {} }};",
                    buffers.join(", ")
                ),
            );
            let launch = format!(
                "faber_lane_launch(faber_tensor_{marker}_length({ctx_local}.{source_field}), faber_generated_worker_count(), &{ctx_local}, {chunk_name}, faber_lane_buffers_{id}, {}, &{fault_lane}, &{fault_error})",
                writes.len()
            );
            if function.err_ty.is_some() {
                self.line(
                    out,
                    &format!(
                        "if ({launch} != 0) {{ *faber_e = (faber_chan){{true, (const void *){fault_error}}}; goto faber_fail; }}"
                    ),
                );
            } else {
                self.line(out, &format!("(void){launch};"));
            }
        }
        Ok(())
    }
}
