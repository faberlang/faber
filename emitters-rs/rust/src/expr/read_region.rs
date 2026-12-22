//! Proof-licensed read-only tensor regions (fusion receipts
//! perf-2026-11-04, increment 2).
//!
//! A function that never writes one of its by-value tensor parameters —
//! provably, including every local callee the tensor reaches — reads that
//! tensor through a region for the rest of the body. A literal-dim region
//! whose root flows to admitted callees snapshots the tensor once at body
//! entry and reads the snapshot flat (`RegionAccess::Snapshot`). A
//! callee-free region whose every read lies inside a `range` loop borrows the
//! tensor instead (`RegionAccess::Dense`): it holds the lock guard through
//! `try_read_dense`, checks the borrowed shape against the dims once at
//! entry, and reads elements with `at_checked`. Each read is licensed per axis
//! by the interval prover (increment 1): an axis index whose interval fits the
//! axis's literal dimension (or a proven symbolic axis) is read unchecked;
//! every unproven axis is checked against its own dimension with `index_get`'s
//! fault text (`faber::tensor::flat_offset_checked`), because an out-of-range
//! axis can otherwise land on a valid flat offset of a different element. A
//! densed read declines at run time — a non-row-major view, lock contention,
//! a short backing store — and the checked body is re-emitted as the fallback.
//! This reproduces the ceiling experiment's emission (10.6 s vs 74.4 s at
//! 1M particles, byte-identical outputs): the per-access mutex (5.5 ns) and
//! check layer (1.8 ns) dominate, and the region removes both.
//!
//! Soundness: the analysis is fail-closed (the root may occur only as a
//! bracket-read object whose index has a flat form, or as the plain argument
//! at an admitted by-value tensor position of a plain local callee,
//! recursively, no cycles, one position per callee); every mutable parameter
//! must be provably unable to alias the root or guarded at runtime (the fast
//! body runs only when the root shares storage with none of the guarded
//! `varia` tensor parameters and the tensor has a gap-free layout, else the
//! fallback re-emits the body with today's checked reads); the snapshot is
//! the tensor's logical image, so a flat offset over the axis indices equals
//! `index_get` for that position.

use handroll::FxHashMap;
use radix_hir::visit::{self, HirVisitor};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirParamMode,
    HirStatementKind,
};

use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};

/// One axis of a region's shape: a literal extent, or a function size
/// parameter whose extent the emitted guard compares at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegionDim {
    Literal(i64),
    /// A function size parameter (`magnitudo N`): the emitted guard compares
    /// its run-time extent.
    Size(DefId),
}

impl RegionDim {
    /// The literal extent of the axis, when it has one: a size parameter's
    /// extent is only known at run time.
    pub(crate) fn literal(self) -> Option<i64> {
        match self {
            Self::Literal(value) => Some(value),
            Self::Size(_) => None,
        }
    }
}

/// How the fast body reads its region root: the whole-tensor snapshot of a
/// literal-dim region, or the borrowed dense read a symbolic-dim or
/// callee-free range-loop region takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegionAccess {
    /// One snapshot `Vec` read by flat offset.
    Snapshot,
    /// One borrowed `DenseRead` read through `at_checked`.
    Dense,
}

/// One planned region: the root parameter, its shape, the admitted
/// callee positions the root flows to, and the runtime alias guards.
pub(crate) struct ReadRegionPlan {
    pub(crate) root_param: DefId,
    pub(crate) element: TypeId,
    pub(crate) dims: Vec<RegionDim>,
    pub(crate) access: RegionAccess,
    /// Admitted `(callee → parameter position)`; fast bodies rewrite calls
    /// to these callees into their region variants. One position per callee.
    pub(crate) callees: FxHashMap<DefId, usize>,
    /// The `varia` tensor parameters that can share the root's storage: the
    /// fast body runs only when the root shares storage with none of them.
    pub(crate) alias_guards: Vec<DefId>,
}

/// A parameter type with its access marker, alias and reference layers
/// peeled.
fn resolved_type(types: &TypeTable, ty: TypeId) -> &Type {
    let (_, payload) = types.peel_access_marker(ty);
    let resolved = match types.get(payload) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => *inner,
        _ => payload,
    };
    types.get(resolved)
}

/// Whether the type is a Copy scalar the region can snapshot: `numerus` or
/// `fractus`, plain or sized.
fn is_scalar_numeric(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    )
}

/// The function's parameter type as a Copy-scalar tensor with an
/// all-literal shape: `(element, shape id, dims)`.
pub(crate) fn literal_scalar_tensor(
    types: &TypeTable,
    ty: TypeId,
) -> Option<(TypeId, radix_types::IndexId, Vec<i64>)> {
    let Type::Tensor(element, shape) = resolved_type(types, ty) else {
        return None;
    };
    if !is_scalar_numeric(types, *element) {
        return None;
    }
    let literal = |dim: &radix_types::IndexId| -> Option<i64> {
        match types.get_index(*dim) {
            IndexExpr::Literal(value) => i64::try_from(*value).ok(),
            _ => None,
        }
    };
    let dims = match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => dims.iter().map(literal).collect::<Option<Vec<_>>>()?,
        IndexExpr::Literal(_) => vec![literal(shape)?],
        _ => return None,
    };
    if dims.is_empty() {
        return None;
    }
    Some((*element, *shape, dims))
}

/// The function's parameter type as a Copy-scalar tensor whose every axis is
/// a literal extent or one of `func`'s own size parameters: `(element,
/// dims)`.
pub(crate) fn scalar_tensor_dims(
    types: &TypeTable,
    ty: TypeId,
    func: &HirFunction,
) -> Option<(TypeId, Vec<RegionDim>)> {
    let Type::Tensor(element, shape) = resolved_type(types, ty) else {
        return None;
    };
    if !is_scalar_numeric(types, *element) {
        return None;
    }
    let size_param = |name: radix_lexer::Symbol| -> Option<RegionDim> {
        func.type_params
            .iter()
            .find(|param| param.kind == radix_syntax::GenericParamKind::Size && param.name == name)
            .map(|param| RegionDim::Size(param.def_id))
    };
    let axis = |dim: &radix_types::IndexId| -> Option<RegionDim> {
        match types.get_index(*dim) {
            IndexExpr::Literal(value) => i64::try_from(*value).ok().map(RegionDim::Literal),
            IndexExpr::Param(name) => size_param(*name),
            _ => None,
        }
    };
    let dims = match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => dims.iter().map(axis).collect::<Option<Vec<_>>>()?,
        IndexExpr::Literal(_) | IndexExpr::Param(_) => vec![axis(shape)?],
        _ => return None,
    };
    if dims.is_empty() {
        return None;
    }
    Some((*element, dims))
}

/// The `varia` parameters that may share the root's storage, which the fast
/// body must be guarded against at runtime. `None` when a `varia` parameter
/// is neither a tensor of a provably different representation or scalar element
/// nor a plain scalar: a list, record or
/// generic-element tensor can hold the root's own handle, and no storage
/// comparison would cover it.
fn alias_guards(
    codegen: &crate::module::RustCodegen<'_>,
    func: &HirFunction,
    types: &TypeTable,
    root_element: TypeId,
) -> Option<Vec<DefId>> {
    let root_rust = crate::types::type_to_rust(codegen, root_element, types);
    let root_packed = crate::types::packed_tensor_element_width(root_element, types).is_some();
    let mut guards = Vec::new();
    for param in &func.params {
        if param.mode != HirParamMode::Mut {
            continue;
        }
        match resolved_type(types, param.ty) {
            Type::Tensor(element, _) => {
                let packed = crate::types::packed_tensor_element_width(*element, types).is_some();
                if (packed && root_packed)
                    || (!packed
                        && !root_packed
                        && crate::types::type_to_rust(codegen, *element, types) == root_rust)
                {
                    guards.push(param.def_id);
                } else if !(is_scalar_numeric(types, *element)
                    && is_scalar_numeric(types, root_element))
                {
                    return None;
                }
            }
            Type::Primitive(_) | Type::SizedNumeric(..) => {}
            _ => return None,
        }
    }
    Some(guards)
}

/// Plan one region per by-value tensor parameter that is read in the body and
/// never written, escaped or aliased. An empty plan list keeps today's
/// emission.
pub(crate) fn plan_region(
    codegen: &crate::module::RustCodegen<'_>,
    func: &HirFunction,
    types: &TypeTable,
) -> Vec<ReadRegionPlan> {
    let mut plans = Vec::new();
    if func.is_async || func.is_generator || func.err_ty.is_some() || func.test.is_some() {
        return plans;
    }
    let Some(body) = func.body.as_ref() else {
        return plans;
    };
    for param in &func.params {
        if param.mode != HirParamMode::Owned || param.optional {
            continue;
        }
        let Some((element, dims)) = scalar_tensor_dims(types, param.ty, func) else {
            continue;
        };
        let Some(alias_guards) = alias_guards(codegen, func, types, element) else {
            continue;
        };
        let mut analysis = RootAnalysis::new(codegen, types, param.def_id, element, dims.clone());
        analysis.analyze_body(body);
        if analysis.declined || !analysis.read_anywhere {
            continue;
        }
        let symbolic = dims.iter().any(|dim| dim.literal().is_none());
        // A literal-dim region whose root flows to admitted callees keeps the
        // snapshot body. WHY callees are required there: a region whose root
        // never flows to a local callee would snapshot on every call of a
        // function whose reads may be few (the per-call trap); the integra
        // shape — many reads through admitted callees — is the amortizing one.
        let access = if !symbolic && !analysis.callees.is_empty() {
            RegionAccess::Snapshot
        } else if analysis.callees.is_empty() && !analysis.read_outside_range_loop {
            // A callee-free region borrows instead of copying, so a function
            // with few reads does not pay a copy per call; it is admitted only
            // when every read lies inside a range loop, the amortizing shape.
            RegionAccess::Dense
        } else {
            continue;
        };
        plans.push(ReadRegionPlan {
            root_param: param.def_id,
            element,
            dims,
            access,
            callees: analysis.callees,
            alias_guards,
        });
    }
    plans
}

/// The callees a region variant of `func` (its parameter at `position` is the
/// flat slice) forwards that parameter to: the same analysis, rooted at the
/// callee's own parameter. A nested admitted call inside the variant must
/// rewrite to that callee's own variant, because the parameter's tensor does
/// not exist in the variant. `None` when the callee no longer admits (the
/// plan that queued it ran the same walk, so this is an internal fault).
pub(crate) fn variant_callees(
    codegen: &crate::module::RustCodegen<'_>,
    func: &HirFunction,
    position: usize,
    types: &TypeTable,
) -> Option<FxHashMap<DefId, usize>> {
    let param = func.params.get(position)?;
    let (element, _, dims) = literal_scalar_tensor(types, param.ty)?;
    let dims = dims.into_iter().map(RegionDim::Literal).collect();
    let mut analysis = RootAnalysis::new(codegen, types, param.def_id, element, dims);
    analysis.analyze_body(func.body.as_ref()?);
    (!analysis.declined && analysis.read_anywhere).then_some(analysis.callees)
}

/// The per-axis index expressions of a bracket read `root[index]` that the
/// region can rewrite to a flat read: an all-expression list of exactly
/// `rank` integer indices (or one scalar index at rank 1). A range slice
/// (`t[1 ‥ 3]`, `t[[1, 0 ‥ 3]]`), a spread, an index-list value or a wrong
/// arity keep the tensor itself and are not region reads.
pub(super) fn flat_indices<'e>(
    index: &'e HirExpression,
    rank: usize,
    types: &TypeTable,
) -> Option<Vec<&'e HirExpression>> {
    let is_range = |expr: &HirExpression| matches!(expr.kind, HirExpressionKind::Range { .. });
    match &index.kind {
        HirExpressionKind::Array(elements) => {
            let indices = elements
                .iter()
                .map(|element| match element {
                    HirArrayElement::Expr(expr) if !is_range(expr) => Some(expr),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            (indices.len() == rank).then_some(indices)
        }
        _ if is_range(index) => None,
        _ if rank == 1 && !crate::tensor_bracket::is_bracket_index_list_expr(index, types) => {
            Some(vec![index])
        }
        _ => None,
    }
}

/// Fail-closed occurrence walk for one candidate root.
struct RootAnalysis<'a> {
    codegen: &'a crate::module::RustCodegen<'a>,
    types: &'a TypeTable,
    root: DefId,
    element: TypeId,
    /// The root's shape: a callee must declare the same one, and a bracket
    /// read must give one index per axis.
    dims: Vec<RegionDim>,
    callees: FxHashMap<DefId, usize>,
    /// Callee parameter definitions already on the analysis stack.
    visited: Vec<DefId>,
    read_anywhere: bool,
    /// How many enclosing `itera ab` range loops the walk is inside.
    range_loop_depth: usize,
    /// Whether a root read occurs outside every range loop: a callee-free
    /// region is only admitted when none does.
    read_outside_range_loop: bool,
    declined: bool,
    depth: usize,
    /// Direct root occurrences the walk accounted for (a bracket-read object
    /// or an admitted call argument). The walk does not descend into every
    /// child of every node (a `cape` handler, for one), so a body whose root
    /// occurrences outnumber the accounted ones declines: an occurrence the
    /// walk never saw is an escape.
    accounted: usize,
}

impl<'a> RootAnalysis<'a> {
    fn new(
        codegen: &'a crate::module::RustCodegen<'a>,
        types: &'a TypeTable,
        root: DefId,
        element: TypeId,
        dims: Vec<RegionDim>,
    ) -> Self {
        Self {
            codegen,
            types,
            root,
            element,
            dims,
            callees: FxHashMap::default(),
            visited: vec![root],
            read_anywhere: false,
            range_loop_depth: 0,
            read_outside_range_loop: false,
            declined: false,
            depth: 0,
            accounted: 0,
        }
    }

    /// Walk a function body and close the analysis: every direct root
    /// occurrence in it must have been accounted for.
    fn analyze_body(&mut self, body: &HirBlock) {
        self.walk_block(body);
        let mut counter = RootCounter {
            root: self.root,
            count: 0,
        };
        counter.visit_block(body);
        if counter.count != self.accounted {
            self.declined = true;
        }
    }

    fn walk_block(&mut self, block: &HirBlock) {
        for statement in &block.statements {
            match &statement.kind {
                HirStatementKind::Local(local) => {
                    if let Some(init) = &local.init {
                        let escapes = literal_scalar_tensor(
                            self.types,
                            local.ty.unwrap_or(init.ty.unwrap_or(self.element)),
                        )
                        .is_some()
                            && self.mentions_root(init);
                        if escapes || self.unwalkable(init) {
                            self.declined = true;
                            return;
                        }
                        self.walk_expr(init);
                    }
                }
                HirStatementKind::Expr(expr) => self.walk_expr(expr),
                HirStatementKind::Return(Some(expr))
                | HirStatementKind::ReturnThread(Some(expr)) => {
                    self.walk_expr(expr);
                }
                HirStatementKind::IncDec(inc_dec) => {
                    if self.writes_root(&inc_dec.target) || self.unwalkable(&inc_dec.target) {
                        self.declined = true;
                        return;
                    }
                    self.walk_expr(&inc_dec.target);
                }
                HirStatementKind::Guard(custodi) => {
                    for clause in &custodi.clauses {
                        self.walk_expr(&clause.cond);
                        self.walk_block(&clause.body);
                    }
                }
                _ => {}
            }
        }
        if let Some(expr) = &block.expr {
            self.walk_expr(expr);
        }
    }

    /// Whether `expr` is a write whose target resolves to the root.
    fn writes_root(&self, target: &radix_hir::HirExpression) -> bool {
        match &target.kind {
            radix_hir::HirExpressionKind::Index(object, _) => {
                self.path_root(object) == Some(self.root)
            }
            radix_hir::HirExpressionKind::CopyInto { target, .. } => {
                self.path_root(target) == Some(self.root)
                    || matches!(&target.kind, radix_hir::HirExpressionKind::Index(object, _)
                        if self.path_root(object) == Some(self.root))
            }
            _ => false,
        }
    }

    /// Expressions the analysis does not decompose: any root occurrence
    /// inside them is an escape.
    fn unwalkable(&self, expr: &radix_hir::HirExpression) -> bool {
        use radix_hir::HirExpressionKind as K;
        !matches!(
            &expr.kind,
            K::Literal(_)
                | K::Path(_)
                | K::Binary(..)
                | K::Unary(..)
                | K::Index(..)
                | K::Assign(..)
                | K::CopyInto { .. }
                | K::Call(..)
                | K::If { .. }
                | K::For { .. }
                | K::Block(_)
                | K::Conversion { .. }
                | K::MethodCall(..)
                | K::Field(..)
        ) && self.mentions_root(expr)
            || matches!(&expr.kind, K::MethodCall(..) | K::Field(..)) && self.mentions_root(expr)
    }

    fn walk_expr(&mut self, expr: &radix_hir::HirExpression) {
        use radix_hir::HirExpressionKind as K;
        if self.unwalkable(expr) {
            self.declined = true;
            return;
        }
        match &expr.kind {
            K::Index(object, index) => {
                if self.path_root(object) == Some(self.root) {
                    // Only a read the emitter rewrites flat is a region read:
                    // a slice or an index-list value keeps the tensor itself,
                    // which a callee variant (a flat slice) does not have.
                    if flat_indices(index, self.dims.len(), self.types).is_none() {
                        self.declined = true;
                        return;
                    }
                    self.read_anywhere = true;
                    if self.range_loop_depth == 0 {
                        self.read_outside_range_loop = true;
                    }
                    if matches!(&object.kind, K::Path(def) if self.root_path(*def)) {
                        self.accounted += 1;
                    }
                } else {
                    self.walk_expr(object);
                }
                self.walk_expr(index);
            }
            K::Assign(target, value) => {
                if self.writes_root(target) {
                    self.declined = true;
                    return;
                }
                self.walk_expr(target);
                self.walk_expr(value);
            }
            K::CopyInto { target, value, .. } => {
                if self.writes_root(target) {
                    self.declined = true;
                    return;
                }
                self.walk_expr(target);
                self.walk_expr(value);
            }
            K::Call(callee, _, args, _) => self.walk_call(callee, args),
            K::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                self.walk_expr(cond);
                self.walk_block(then_block);
                if let Some(block) = else_block {
                    self.walk_block(block);
                }
            }
            K::For { iter, body, .. } => {
                self.walk_expr(iter);
                // Only a range walk (`itera ab 0 ‥ N`) amortizes a region
                // read; iterating a collection's elements is not a bracket
                // read of the root.
                let range = matches!(iter.kind, K::Range { .. });
                if range {
                    self.range_loop_depth += 1;
                }
                self.walk_block(body);
                if range {
                    self.range_loop_depth -= 1;
                }
            }
            K::Block(block) => self.walk_block(block),
            K::Binary(_, lhs, rhs) => {
                self.walk_expr(lhs);
                self.walk_expr(rhs);
            }
            K::Unary(_, operand) => self.walk_expr(operand),
            K::Conversion {
                source, recovery, ..
            } => {
                self.walk_expr(source);
                if let Some(recovery) = recovery {
                    self.walk_expr(recovery);
                }
            }
            // A bare root occurrence outside a read object or an admitted
            // argument position escapes the analysis.
            K::Path(def) if self.root_path(*def) => self.declined = true,
            _ => {}
        }
    }

    fn walk_call(&mut self, callee: &radix_hir::HirExpression, args: &[radix_hir::HirCallArg]) {
        let radix_hir::HirExpressionKind::Path(def) = callee.kind else {
            self.declined = true;
            return;
        };
        if !self.codegen.is_local_function_def(def) {
            for arg in args {
                if self.mentions_root(&arg.expr) {
                    self.declined = true;
                    return;
                }
            }
            return;
        }
        let Some(function) = self.codegen.hir_function(def) else {
            self.declined = true;
            return;
        };
        for (position, arg) in args.iter().enumerate() {
            if !self.mentions_root(&arg.expr) {
                continue;
            }
            // Only the plain root path, passed as an ordinary positional
            // argument, may reach an admitted position. Any other expression
            // that mentions the root (`f(g(root))`, `f(root[i])`) is not
            // decomposed here, and a variant has no tensor to evaluate it
            // against.
            if self.path_root(&arg.expr) != Some(self.root)
                || arg.spread
                || arg.name.is_some()
                || !matches!(arg.marker, None | Some(radix_hir::HirArgMarker::Ref))
            {
                self.declined = true;
                return;
            }
            self.accounted += 1;
            let Some(param) = function.params.get(position) else {
                self.declined = true;
                return;
            };
            let admitted = param.mode == HirParamMode::Owned
                && !param.optional
                && function.type_params.is_empty()
                && function.err_ty.is_none()
                && !function.is_async
                && !function.is_generator
                && function.test.is_none()
                && function.body.is_some()
                && !function.params.iter().any(|other| {
                    other.mode == HirParamMode::Mut
                        && literal_scalar_tensor(self.types, other.ty).is_some()
                })
                && literal_scalar_tensor(self.types, param.ty).is_some_and(|(element, _, dims)| {
                    element == self.element
                        && dims.len() == self.dims.len()
                        && dims
                            .iter()
                            .zip(&self.dims)
                            .all(|(literal, dim)| dim.literal() == Some(*literal))
                });
            // One position per callee: a variant takes exactly one flat
            // slice, so a callee that also receives the root elsewhere (or
            // twice in one call) has no single rewrite.
            match self.callees.get(&def) {
                // Already admitted and analyzed: a repeat call is welcome.
                Some(&admitted_at) if admitted_at == position => continue,
                Some(_) => {
                    self.declined = true;
                    return;
                }
                None => {}
            }
            let Some(body) = function.body.as_ref() else {
                self.declined = true;
                return;
            };
            if !admitted || self.depth >= 8 || self.visited.contains(&param.def_id) {
                self.declined = true;
                return;
            }
            self.visited.push(param.def_id);
            self.callees.insert(def, position);
            let mut nested = RootAnalysis {
                codegen: self.codegen,
                types: self.types,
                root: param.def_id,
                element: self.element,
                dims: self.dims.clone(),
                callees: std::mem::take(&mut self.callees),
                visited: std::mem::take(&mut self.visited),
                read_anywhere: false,
                range_loop_depth: self.range_loop_depth,
                read_outside_range_loop: false,
                declined: false,
                depth: self.depth + 1,
                accounted: 0,
            };
            nested.analyze_body(body);
            self.callees = std::mem::take(&mut nested.callees);
            self.visited = std::mem::take(&mut nested.visited);
            // True stack semantics: the frame closes with its analysis.
            self.visited.pop();
            // The root reached an admitted read position; the callee's own
            // analysis must also have found a read and nothing forbidden.
            self.read_anywhere = true;
            if nested.declined || !nested.read_anywhere {
                self.declined = true;
            }
            if nested.read_outside_range_loop {
                self.read_outside_range_loop = true;
            }
        }
    }

    fn root_path(&self, def: DefId) -> bool {
        def == self.root
    }

    fn path_root(&self, expr: &radix_hir::HirExpression) -> Option<DefId> {
        let radix_hir::HirExpressionKind::Path(def) = &expr.kind else {
            return None;
        };
        if self.codegen.alias_bind_has_projected_source(*def) {
            return None;
        }
        Some(self.codegen.alias_bind_root(*def))
    }

    fn mentions_root(&self, expr: &radix_hir::HirExpression) -> bool {
        // `walk_expr` never invokes the hook on the root itself, and the
        // occurrences that matter most are bare paths: observe first, then
        // descend.
        let mut finder = RootFinder {
            root: self.root,
            found: false,
        };
        finder.visit_expr(expr);
        finder.found
    }
}

struct RootFinder {
    root: DefId,
    found: bool,
}

impl HirVisitor for RootFinder {
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        if let radix_hir::HirExpressionKind::Path(def) = &expr.kind
            && *def == self.root
        {
            self.found = true;
        }
        if !self.found {
            visit::walk_expr(self, expr);
        }
    }
}

/// Counts the direct `Path(root)` occurrences in a body.
struct RootCounter {
    root: DefId,
    count: usize,
}

impl HirVisitor for RootCounter {
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        if let radix_hir::HirExpressionKind::Path(def) = &expr.kind
            && *def == self.root
        {
            self.count += 1;
        }
        visit::walk_expr(self, expr);
    }
}

/// The Rust expression of one region axis as an `i64` extent: a literal
/// number, or the size parameter's binding cast to `i64`.
pub(crate) fn render_dim(codegen: &crate::module::RustCodegen<'_>, dim: RegionDim) -> String {
    match dim {
        RegionDim::Literal(value) => value.to_string(),
        RegionDim::Size(def) => format!("{} as i64", codegen.resolve_def(def)),
    }
}

/// The Rust expression of one region axis as a `usize` extent, the form the
/// emitted shape guard compares against `DenseRead::shape()`.
pub(crate) fn render_dim_usize(codegen: &crate::module::RustCodegen<'_>, dim: RegionDim) -> String {
    match dim {
        RegionDim::Literal(value) => format!("{value}usize"),
        RegionDim::Size(def) => format!("{} as usize", codegen.resolve_def(def)),
    }
}

/// The snapshot variable for a region root (the reserved double-underscore
/// prefix keeps it clear of user names).
pub(crate) fn region_flat_name(codegen: &crate::module::RustCodegen<'_>, root: DefId) -> String {
    format!("__faber_region_{}", codegen.resolve_def(root))
}
