//! Size parameters read as values (K11 finding 7.3) and as tensor extents.
//!
//! A `magnitudo` generic is a compile-time size name. TypeScript has no type
//! level for it, so a body that reads the name as a value (`redde Rows * Cols`)
//! would reference an identifier nothing defines, and a tensor shape that names
//! it (`tensor<E, [N]>`) would have no extent to pass at run time. The emitter
//! binds each such name as a local at function entry from the extent of the
//! first tensor parameter axis that names it. The binding is emitted only when
//! the body reads the name or an expression type mentions it in an extent. A
//! name the body reads as a value that no parameter axis can supply becomes a
//! leading run-time parameter on a free function (`function make(H: number,
//! ...)`), filled at the call site from the explicit size argument; a
//! shape-only mention stays unbound (the shape emitter declines by name), and a
//! method, whose signature is emitted before its body, keeps the fail-closed
//! decline.

use crate::module::TsCodegen;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirParam,
    HirTypeParam,
};
use radix_lexer::Symbol;
use radix_syntax::GenericParamKind;
use radix_types::{IndexExpr, Type, TypeId, TypeTable};

/// The size names a body reads as values and the size names its expression
/// types mention inside an extent.
struct SizeMentions<'t> {
    types: &'t TypeTable,
    /// `Path` defs the body reads.
    paths: FxHashSet<DefId>,
    /// Size-name symbols any scanned type uses as an extent axis.
    shapes: FxHashSet<Symbol>,
    /// Size-name symbols used directly as a whole tensor shape (`tensor<T, Shape>`).
    whole_shapes: FxHashSet<Symbol>,
    /// Size-name symbols used in a constructed tensor/sparsa shape (`Conversio`,
    /// `formata<tf32[N]>()`, or empty tensor literal) whose extent must be rendered.
    constructed_shapes: FxHashSet<Symbol>,
    /// Types already scanned, so recursive element/shape walks terminate.
    scanned: FxHashSet<TypeId>,
}

impl<'t> SizeMentions<'t> {
    fn new(types: &'t TypeTable) -> Self {
        Self {
            types,
            paths: FxHashSet::default(),
            shapes: FxHashSet::default(),
            whole_shapes: FxHashSet::default(),
            constructed_shapes: FxHashSet::default(),
            scanned: FxHashSet::default(),
        }
    }

    fn scan_type(&mut self, ty: TypeId) {
        if !self.scanned.insert(ty) {
            return;
        }
        match self.types.get(ty) {
            Type::Tensor(elem, shape)
            | Type::Vector(elem, shape)
            | Type::Matrix(elem, shape)
            | Type::Sparse(elem, shape) => {
                if let IndexExpr::Param(name) = self.types.get_index(*shape) {
                    self.whole_shapes.insert(*name);
                }
                self.scan_index(*shape);
                self.scan_type(*elem);
            }
            Type::BoundedArray { element, capacity }
            | Type::BoundedQueue { element, capacity }
            | Type::BoundedStack { element, capacity } => {
                self.scan_index(*capacity);
                self.scan_type(*element);
            }
            Type::BoundedString { capacity }
            | Type::BoundedAscii { capacity }
            | Type::BoundedBytes { capacity } => self.scan_index(*capacity),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                self.scan_type(*key);
                self.scan_type(*value);
            }
            Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Set(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Atomic(inner)
            | Type::Range(inner, _)
            | Type::Promise(inner)
            | Type::PromiseFailable(inner, _)
            | Type::AsyncCursor(inner, _) => self.scan_type(*inner),
            _ => {}
        }
    }

    fn scan_index(&mut self, index: radix_types::IndexId) {
        match self.types.get_index(index) {
            IndexExpr::Param(name) => {
                self.shapes.insert(*name);
            }
            IndexExpr::Tuple(dims) => {
                let dims = dims.clone();
                for dim in dims {
                    self.scan_index(dim);
                }
            }
            IndexExpr::Affine { base, .. } => self.scan_index(*base),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                self.scan_index(*lhs);
                self.scan_index(*rhs);
            }
            IndexExpr::Divide { numerator, .. } => self.scan_index(*numerator),
            _ => {}
        }
    }

    fn scan_constructed_type(&mut self, mut ty: TypeId) {
        while let Type::Ref(_, inner) | Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        match self.types.get(ty) {
            Type::Tensor(_, shape)
            | Type::Vector(_, shape)
            | Type::Matrix(_, shape)
            | Type::Sparse(_, shape) => {
                self.scan_constructed_index(*shape);
            }
            _ => {}
        }
    }

    fn scan_constructed_index(&mut self, index: radix_types::IndexId) {
        match self.types.get_index(index) {
            IndexExpr::Param(name) => {
                self.constructed_shapes.insert(*name);
            }
            IndexExpr::Tuple(dims) => {
                let dims = dims.clone();
                for dim in dims {
                    self.scan_constructed_index(dim);
                }
            }
            IndexExpr::Affine { base, .. } => self.scan_constructed_index(*base),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                self.scan_constructed_index(*lhs);
                self.scan_constructed_index(*rhs);
            }
            IndexExpr::Divide { numerator, .. } => self.scan_constructed_index(*numerator),
            _ => {}
        }
    }
}

impl HirVisitor for SizeMentions<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind {
            self.paths.insert(*def_id);
        }
        if let Some(ty) = expr.ty {
            self.scan_type(ty);
        }
        match &expr.kind {
            HirExpressionKind::Conversion {
                target: HirConversionTarget::Type(ty),
                ..
            } => {
                self.scan_type(*ty);
                self.scan_constructed_type(*ty);
            }
            HirExpressionKind::MethodCall(_, _, type_args, args, _)
                if args.is_empty() && type_args.len() == 1 =>
            {
                self.scan_type(type_args[0]);
                self.scan_constructed_type(type_args[0]);
            }
            HirExpressionKind::Array(elements) if elements.is_empty() => {
                if let Some(ty) = expr.ty {
                    self.scan_constructed_type(ty);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Entry-time `const` lines that define every size name the body needs, plus
/// the name map the shape emitter reads to render an extent.
#[derive(Default)]
pub(crate) struct SizeBindings {
    /// `const NAME = param.shape[axis];` lines for the function body preamble.
    pub lines: Vec<String>,
    /// Size-name symbol -> the emitted local that carries its run-time value.
    pub names: FxHashMap<Symbol, String>,
    /// Witness-less size names carried as leading run-time parameters
    /// (`NAME: number`), in declaration order. A caller supplies each one from
    /// its explicit size argument at the call site.
    pub params: Vec<(String, &'static str)>,
    /// Forwarded edge-policy type parameters carried as leading run-time
    /// parameters (`P: tensor.TensorEdgePolicy`), after the sizes. A caller
    /// supplies each one from its explicit policy argument at the call site.
    pub policy_params: Vec<String>,
    /// Local names reserved for forwarded tensor word policies, in declaration order.
    pub word_policy_params: Vec<String>,
    /// Word-policy locals by source symbol.
    pub word_policy_names: FxHashMap<Symbol, String>,
    /// The type-parameter symbols `policy_params` stands for, so declaration
    /// emission can omit them from the TypeScript `<...>` list.
    pub policy_symbols: FxHashSet<Symbol>,
}

/// The type parameters forwarded as a `limes` edge policy (`limes<P>`), keyed
/// by the resolved method predicate so the detector works both with a codegen
/// (locale-resolved) and with a bare interner (the module collector).
struct PolicyMentions<'t, F: Fn(Symbol) -> bool> {
    types: &'t TypeTable,
    is_limes: F,
    policies: FxHashSet<Symbol>,
}

impl<F: Fn(Symbol) -> bool> HirVisitor for PolicyMentions<'_, F> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::MethodCall(_, method, type_args, _, _) = &expr.kind
            && (self.is_limes)(*method)
        {
            for ty in type_args {
                if let Type::Param(sym) = self.types.get(*ty) {
                    self.policies.insert(*sym);
                }
            }
        }
        walk_expr(self, expr);
    }
}

/// The type parameters a function body forwards as a `limes` edge policy, with
/// their position among the function's type (non-size) parameters, which is
/// the position of the call's unmarked type argument that fills them.
///
/// TypeScript erases the policy at the type level, so a forwarded `P` reaches
/// the runtime as a value parameter the call site fills with the concrete
/// `clamp`/`reflect`/`wrap` marker or a constructed custom policy instance.
pub(crate) fn unbound_policy_params(
    types: &TypeTable,
    func: &HirFunction,
    is_limes: impl Fn(Symbol) -> bool,
) -> Vec<(usize, Symbol)> {
    let Some(body) = &func.body else {
        return Vec::new();
    };
    let mut mentions = PolicyMentions {
        types,
        is_limes,
        policies: FxHashSet::default(),
    };
    mentions.visit_block(body);
    func.type_params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Type)
        .enumerate()
        .filter(|(_, param)| mentions.policies.contains(&param.name))
        .map(|(index, param)| (index, param.name))
        .collect()
}

/// One parameter position that supplies a size name's run-time value.
#[derive(Clone, Copy)]
struct SizeWitness<'f> {
    param: &'f HirParam,
    /// The axis within the container's `.shape`, or `None` when the size names
    /// the whole shape (`tensor<T, size S>`).
    axis: Option<usize>,
    /// The witness is a vector: its extent is the erased `.length` of the
    /// emitted `Array<T>`, not a `.shape` member.
    length: bool,
    /// Whether the parameter can be absent (`null`/`undefined`) at runtime —
    /// either via the `optional` flag or a nullable (`Type::Option`) type.
    nullable: bool,
}

/// Peel references, aliases, and any nullable `Type::Option` wrapper on a
/// parameter type, returning `(inner_ty, is_nullable)`.
fn peel_nullable_param_ty(types: &TypeTable, param: &HirParam) -> (TypeId, bool) {
    let mut ty = param.ty;
    let mut nullable = param.optional;
    loop {
        match types.get(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            Type::Option(inner) => {
                nullable = true;
                ty = *inner;
            }
            _ => return (ty, nullable),
        }
    }
}

/// The parameter position (and axis) that supply one size name, if any.
/// Prefers a non-nullable witness over a nullable one.
fn axis_source<'f>(
    types: &TypeTable,
    func: &'f HirFunction,
    size: &HirTypeParam,
) -> Option<SizeWitness<'f>> {
    let witnesses = axis_sources(types, func, size);
    witnesses
        .iter()
        .copied()
        .find(|witness| !witness.nullable)
        .or_else(|| witnesses.into_iter().next())
}

/// Every top-level parameter axis that names `size`, in parameter order.
/// `None` axis means `size` names the whole shape (`tensor<T, size S>`); a
/// vector witness (`vector<T, size N>`) always names the whole (single)
/// extent and reads it from the array's `length`.
fn axis_sources<'f>(
    types: &TypeTable,
    func: &'f HirFunction,
    size: &HirTypeParam,
) -> Vec<SizeWitness<'f>> {
    let mut witnesses = Vec::new();
    for param in &func.params {
        let (ty, nullable) = peel_nullable_param_ty(types, param);
        // WHY: a vector emits as a plain `Array<T>` whose only extent is
        // `length`; the shaped containers carry a `shape` member. Both
        // witness the size a parameter type names, so a size-generic
        // vector function binds its size at entry instead of demanding it
        // from every call site.
        match types.get(ty) {
            Type::Vector(_, shape) => {
                if matches!(types.get_index(*shape), IndexExpr::Param(name) if *name == size.name) {
                    witnesses.push(SizeWitness {
                        param,
                        axis: None,
                        length: true,
                        nullable,
                    });
                }
            }
            Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Sparse(_, shape) => {
                if matches!(types.get_index(*shape), IndexExpr::Param(name) if *name == size.name) {
                    witnesses.push(SizeWitness {
                        param,
                        axis: None,
                        length: false,
                        nullable,
                    });
                    continue;
                }
                let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
                    continue;
                };
                for (axis, dim) in dims.iter().enumerate() {
                    if matches!(types.get_index(*dim), IndexExpr::Param(name) if *name == size.name)
                    {
                        witnesses.push(SizeWitness {
                            param,
                            axis: Some(axis),
                            length: false,
                            nullable,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    witnesses
}

/// The witness-less size parameters a function body reads as values, with
/// their position among the function's `size` parameters, which is the
/// position of the call's marked size argument that fills them.
///
/// A size name the body reads as a value but that no tensor parameter axis
/// witnesses becomes a leading run-time parameter. The call site supplies it
/// from the explicit size argument, so a size-parametric creator
/// (`make<size 2, size 3>()`) emits instead of declining. A shape-only mention is not
/// included: it survives to the shape emitter, which declines by name when no
/// witness resolves it.
/// Leading run-time size parameters for a free function, in declaration order.
///
/// A `fallback` entry is true when every witness is a nullable scalar axis: the
/// call site passes the explicit size, and the body uses it only when every
/// witness is absent; `witnesses` names the parameter positions whose argument
/// can supply that size. A false flag is a witness-less size the call must
/// supply, and has no witness positions.
pub(crate) fn runtime_size_entries(
    types: &TypeTable,
    func: &HirFunction,
) -> Vec<crate::module::RuntimeSizeParam> {
    let Some(body) = &func.body else {
        return Vec::new();
    };
    let mut mentions = SizeMentions::new(types);
    mentions.visit_block(body);
    let mut params = Vec::new();
    for (index, size) in func
        .type_params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Size)
        .enumerate()
    {
        let read_as_value = mentions.paths.contains(&size.def_id);
        let whole_shape = mentions.whole_shapes.contains(&size.name);
        let constructed_shape = mentions.constructed_shapes.contains(&size.name);
        let witnesses = axis_sources(types, func, size);
        if (read_as_value || whole_shape || constructed_shape) && witnesses.is_empty() {
            params.push(crate::module::RuntimeSizeParam {
                index,
                name: size.name,
                fallback: false,
                witnesses: Vec::new(),
            });
            continue;
        }
        if read_as_value && nullable_scalar_witnesses(&witnesses) {
            params.push(crate::module::RuntimeSizeParam {
                index,
                name: size.name,
                fallback: true,
                witnesses: witness_param_positions(func, &witnesses),
            });
        }
    }
    params
}

/// The callee parameter positions that feed the nullable size binding chain:
/// the witnesses of the primary witness's kind, in parameter order and once
/// per parameter.
fn witness_param_positions(func: &HirFunction, witnesses: &[SizeWitness<'_>]) -> Vec<usize> {
    let primary = witnesses
        .iter()
        .find(|witness| !witness.nullable)
        .or_else(|| witnesses.first());
    let Some(primary) = primary else {
        return Vec::new();
    };
    let mut seen = FxHashSet::default();
    witnesses
        .iter()
        .filter(|witness| witness.axis.is_some() == primary.axis.is_some())
        .filter_map(|witness| {
            func.params
                .iter()
                .position(|param| param.def_id == witness.param.def_id)
        })
        .filter(|position| seen.insert(*position))
        .collect()
}

/// True when `witnesses` is a non-empty set of nullable scalar extents
/// (an axis or a vector length), so an explicit size can fill in for absence.
fn nullable_scalar_witnesses(witnesses: &[SizeWitness<'_>]) -> bool {
    !witnesses.is_empty()
        && witnesses
            .iter()
            .all(|witness| witness.nullable && (witness.axis.is_some() || witness.length))
}

/// Exact leading run-time size parameters a function body requires, in
/// declaration order, including whether each is a whole-shape parameter.
#[must_use]
pub fn unbound_size_param_descriptors(
    types: &TypeTable,
    func: &HirFunction,
) -> Vec<crate::module::ExternalSizeParam> {
    let Some(body) = &func.body else {
        return Vec::new();
    };
    let has_sizes = func
        .type_params
        .iter()
        .any(|param| param.kind == GenericParamKind::Size);
    if !has_sizes {
        return Vec::new();
    }
    let mut mentions = SizeMentions::new(types);
    mentions.visit_block(body);
    let mut params = Vec::new();
    for (index, size) in func
        .type_params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Size)
        .enumerate()
    {
        // A value read, a whole-shape mention, or an extent inside a
        // constructed tensor shape needs a run-time binding. Passive `expr.ty`
        // shape mentions (e.g. `affine-dimensions`) stay unbound when no
        // extent is rendered.
        let read_as_value = mentions.paths.contains(&size.def_id);
        let whole_shape = mentions.whole_shapes.contains(&size.name);
        let constructed_shape = mentions.constructed_shapes.contains(&size.name);
        let needed = read_as_value || whole_shape || constructed_shape;
        if needed && axis_source(types, func, size).is_none() {
            params.push(crate::module::ExternalSizeParam {
                index,
                name: size.name,
                whole_shape: !read_as_value && whole_shape,
            });
        }
    }
    params
}

/// The `ident != null && ` prefix that makes a nullable or optional witness's
/// check apply only to a present argument.
fn witness_guard(codegen: &TsCodegen<'_>, witness: &SizeWitness<'_>) -> String {
    if witness.nullable {
        format!(
            "{} != null && ",
            codegen.binding_ident(witness.param.def_id, witness.param.name),
        )
    } else {
        String::new()
    }
}

/// The emitted `param.shape[axis]` extent of an axis witness.
fn witness_extent(codegen: &TsCodegen<'_>, witness: &SizeWitness<'_>) -> Option<String> {
    let axis = witness.axis?;
    let ident = codegen.binding_ident(witness.param.def_id, witness.param.name);
    Some(format!("{ident}.shape[{axis}]"))
}

/// The emitted runtime expression reading `witness`'s extent or whole shape.
fn witness_value_expr(codegen: &TsCodegen<'_>, witness: &SizeWitness<'_>) -> String {
    let ident = codegen.binding_ident(witness.param.def_id, witness.param.name);
    match witness.axis {
        Some(axis) => format!("{ident}.shape[{axis}]"),
        None => {
            let extent = if witness.length { "length" } else { "shape" };
            format!("{ident}.{extent}")
        }
    }
}

/// Entry-time `const` lines and the size-name map for a function body.
///
/// # Errors
///
/// Returns [`CodegenError`] naming a size parameter that the body reads as a
/// value but no tensor parameter axis can supply.
pub(crate) fn size_binding_lines(
    codegen: &TsCodegen<'_>,
    func: &HirFunction,
    allow_runtime_params: bool,
    function_def: Option<DefId>,
) -> Result<SizeBindings, CodegenError> {
    let Some(body) = &func.body else {
        return Ok(SizeBindings::default());
    };
    let mut mentions = SizeMentions::new(codegen.types);
    mentions.visit_block(body);
    let mut bindings = SizeBindings::default();
    if allow_runtime_params {
        for &(_, name, _) in function_def
            .and_then(|id| codegen.runtime_word_policy_params(id))
            .unwrap_or(&[])
        {
            if let Some(param) = func.type_params.iter().find(|param| param.name == name) {
                let local = codegen.resolve_expr_def(param.def_id).to_owned();
                bindings.word_policy_params.push(local.clone());
                bindings.word_policy_names.insert(name, local.clone());
                bindings.names.insert(name, local);
            }
        }
        for (_, name) in unbound_policy_params(codegen.types, func, |method| {
            radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(method))
                == Some(radix_intrinsics::IntrinsicId::Edge)
        }) {
            let def_id = func
                .type_params
                .iter()
                .find(|param| param.name == name)
                .map(|param| param.def_id);
            let Some(def_id) = def_id else {
                continue;
            };
            let local = codegen.resolve_expr_def(def_id).to_owned();
            bindings.policy_params.push(local.clone());
            bindings.policy_symbols.insert(name);
            bindings.names.insert(name, local);
        }
    }
    let sizes: Vec<&HirTypeParam> = func
        .type_params
        .iter()
        .filter(|param| param.kind == GenericParamKind::Size)
        .collect();
    if sizes.is_empty() && bindings.policy_params.is_empty() {
        return Ok(bindings);
    }
    for size in sizes {
        let read_as_value = mentions.paths.contains(&size.def_id);
        if !read_as_value && !mentions.shapes.contains(&size.name) {
            // An unread size name still constrains its witness axes: two present
            // tensor parameters that name the same size must agree, and the
            // runner skips only an absent optional argument. Compare each pair
            // directly, so no binding appears for a name the body never reads.
            let witnesses: Vec<SizeWitness<'_>> = axis_sources(codegen.types, func, size)
                .into_iter()
                .filter(|witness| witness.axis.is_some())
                .collect();
            for (index, left) in witnesses.iter().enumerate() {
                for right in witnesses.iter().skip(index + 1) {
                    let (Some(left_extent), Some(right_extent)) = (
                        witness_extent(codegen, left),
                        witness_extent(codegen, right),
                    ) else {
                        continue;
                    };
                    let guard = if left.param.def_id == right.param.def_id {
                        witness_guard(codegen, left)
                    } else {
                        format!(
                            "{}{}",
                            witness_guard(codegen, left),
                            witness_guard(codegen, right),
                        )
                    };
                    bindings.lines.push(format!(
                        "if ({guard}{left_extent} !== {right_extent}) {{ throw {{ __faberFail: true, error: \"tensor runtime shape mismatch\" }}; }}",
                    ));
                }
            }
            continue;
        }
        let name = codegen.resolve_symbol(size.name).to_owned();
        let witnesses = axis_sources(codegen.types, func, size);
        let primary = witnesses
            .iter()
            .copied()
            .find(|witness| !witness.nullable)
            .or_else(|| witnesses.first().copied());
        let Some(primary) = primary else {
            if (read_as_value
                || mentions.whole_shapes.contains(&size.name)
                || mentions.constructed_shapes.contains(&size.name))
                && allow_runtime_params
            {
                // A witness-less size the body reads, uses as a whole tensor
                // shape, or renders in a constructed shape becomes a leading
                // run-time parameter the call site fills from its explicit size
                // argument or inferred return shape.
                let local = codegen.resolve_expr_def(size.def_id).to_owned();
                let ts_ty = if !read_as_value && mentions.whole_shapes.contains(&size.name) {
                    "number | Array<number>"
                } else {
                    "number"
                };
                bindings.params.push((local.clone(), ts_ty));
                bindings.names.insert(size.name, local);
                continue;
            }
            if read_as_value {
                return Err(CodegenError {
                    message: format!(
                        "size parameter `{name}` is read as a value but no tensor parameter axis names it, so TypeScript codegen cannot bind it"
                    ),
                    args: vec![
                        DiagnosticArg::new("issue", "ts_size_value_unbound"),
                        DiagnosticArg::new("size", name),
                    ],
                });
            }
            // A shape-only mention with no witnessing axis stays unbound; the
            // shape emitter declines by name at the use site.
            continue;
        };
        let local = codegen.resolve_expr_def(size.def_id).to_owned();
        if !primary.nullable {
            bindings.lines.push(format!(
                "const {local} = {};",
                witness_value_expr(codegen, &primary),
            ));
            if primary.axis.is_some() {
                // Every other parameter axis that names the same size must agree with
                // the primary witness; the runner emits the same relation check at the
                // call boundary (`tensor runtime shape mismatch`). A nullable or
                // optional tensor parameter can be null/undefined when omitted, so its
                // check only applies to a present argument.
                for other in witnesses.iter().filter(|other| {
                    other.param.def_id != primary.param.def_id || other.axis != primary.axis
                }) {
                    if let Some(other_extent) = witness_extent(codegen, other) {
                        let guard = witness_guard(codegen, other);
                        bindings.lines.push(format!(
                            "if ({guard}{other_extent} !== {local}) {{ throw {{ __faberFail: true, error: \"tensor runtime shape mismatch\" }}; }}",
                        ));
                    }
                }
            }
        } else {
            // Every witness for this size is nullable: bind from the first present
            // argument without reading shape/length on any absent one, then verify
            // every remaining present axis witness agrees with the bound extent.
            // A scalar value read on a free function keeps the explicit size as
            // the last fallback, so an all-absent call still returns that size.
            let mut seen_params = FxHashSet::default();
            let chain: Vec<SizeWitness<'_>> = witnesses
                .iter()
                .copied()
                .filter(|witness| witness.axis.is_some() == primary.axis.is_some())
                .filter(|witness| seen_params.insert(witness.param.def_id))
                .collect();
            let mut expr =
                if read_as_value && allow_runtime_params && nullable_scalar_witnesses(&witnesses) {
                    let fallback = format!("{local}$explicit");
                    bindings
                        .params
                        .push((fallback.clone(), "number | undefined"));
                    fallback
                } else {
                    String::from("(undefined as never)")
                };
            for witness in chain.iter().rev() {
                let ident = codegen.binding_ident(witness.param.def_id, witness.param.name);
                let value = witness_value_expr(codegen, witness);
                expr = format!("{ident} != null ? {value} : {expr}");
            }
            bindings.lines.push(format!("const {local} = {expr};"));
            if primary.axis.is_some() {
                for other in witnesses.iter().skip(1) {
                    if let Some(other_extent) = witness_extent(codegen, other) {
                        let guard = witness_guard(codegen, other);
                        bindings.lines.push(format!(
                            "if ({guard}{other_extent} !== {local}) {{ throw {{ __faberFail: true, error: \"tensor runtime shape mismatch\" }}; }}",
                        ));
                    }
                }
            }
        }
        bindings.names.insert(size.name, local);
    }
    Ok(bindings)
}
