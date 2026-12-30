//! Trait bounds generic Rust items need from their type parameters.
//!
//! A generic function or genus method applies operations to values of its
//! parameter types: arithmetic glyphs, equality, hashing a map key, ordering a
//! list. The Rust item that carries the body must bound the parameter by the
//! traits those operations need, and so must anything that calls it. The set
//! comes from the bodies, never from the library the item lives in:
//!
//! 1. **Direct uses.** A walk over each body records what it does with each
//!    parameter (see [`Bound`]).
//! 2. **Callee demands.** A call to another generic item in the same module
//!    passes its type arguments on, so everything the callee demands of a
//!    parameter the caller binds to its own parameter `K` is demanded of `K`
//!    too. Propagation runs to a fixed point so call cycles settle.
//!
//! Genus methods share one inherent `impl`, so the genus header carries the
//! union of what its methods demand ([`GenericBounds::genus_demands`]).

use crate::module::RustCodegen;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBinOp, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind,
    HirFunction, HirItemKind, HirModule,
};
use radix_intrinsics::{IntrinsicId, IntrinsicMirKind, IntrinsicReceiver};
use radix_lexer::Symbol;
use radix_types::{AppliedArg, MirCollectionOp, Primitive, Type, TypeId, TypeTable};
use std::collections::BTreeSet;

/// A trait a type parameter must implement, in the order bounds are spelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Bound {
    Copy,
    Add,
    Sub,
    Mul,
    Div,
    Sum,
    PartialEq,
    PartialOrd,
    Clone,
    Eq,
    Hash,
    Ord,
    FromValor,
    /// `faber::Valor: From<T>` — emitted as a `where` clause predicate rather
    /// than an inline parameter bound.
    ValorFrom,
    /// Required when a generic type parameter is captured in an `Rc<dyn Fn>`
    /// closure value, whose trait object defaults to `+ 'static`.
    Static,
    /// The zero-value carrier bound every plain generic function declares.
    Default,
}

impl Bound {
    /// Whether this bound must be emitted in a `where` clause rather than
    /// inline on the type parameter.
    pub(crate) fn is_where_predicate(self) -> bool {
        matches!(self, Self::ValorFrom)
    }

    /// The Rust spelling of this bound on the parameter `param`.
    pub(crate) fn render(self, param: &str) -> String {
        match self {
            Self::Copy => "Copy".to_owned(),
            Self::Add => format!("std::ops::Add<Output = {param}>"),
            Self::Sub => format!("std::ops::Sub<Output = {param}>"),
            Self::Mul => format!("std::ops::Mul<Output = {param}>"),
            Self::Div => format!("std::ops::Div<Output = {param}>"),
            Self::Sum => "std::iter::Sum".to_owned(),
            Self::PartialEq => "PartialEq".to_owned(),
            Self::PartialOrd => "PartialOrd".to_owned(),
            Self::Clone => "Clone".to_owned(),
            Self::Eq => "Eq".to_owned(),
            Self::Hash => "std::hash::Hash".to_owned(),
            Self::Ord => "Ord".to_owned(),
            Self::FromValor => "faber::FromValor".to_owned(),
            Self::ValorFrom => format!("faber::Valor: From<{param}>"),
            Self::Static => "'static".to_owned(),
            Self::Default => "Default".to_owned(),
        }
    }
}

type Demands = FxHashMap<Symbol, BTreeSet<Bound>>;

/// What every generic callable of a module demands of its type parameters.
#[derive(Default)]
pub(crate) struct GenericBounds {
    by_callable: FxHashMap<DefId, Demands>,
    genus_methods: FxHashMap<DefId, Vec<DefId>>,
}

impl GenericBounds {
    /// What the callable `def_id` demands of its type parameter `param`.
    pub(crate) fn demands(&self, def_id: DefId, param: Symbol) -> impl Iterator<Item = Bound> {
        self.by_callable
            .get(&def_id)
            .and_then(|demands| demands.get(&param))
            .into_iter()
            .flatten()
            .copied()
    }

    /// What the methods of the genus `genus_def` demand of its parameter
    /// `param`, together.
    pub(crate) fn genus_demands(&self, genus_def: DefId, param: Symbol) -> BTreeSet<Bound> {
        self.genus_methods
            .get(&genus_def)
            .into_iter()
            .flatten()
            .flat_map(|method| self.demands(*method, param))
            .collect()
    }
}

/// One generic callable as the analysis sees it.
struct Callable<'h> {
    def_id: DefId,
    /// The genus that declares a method.
    owner: Option<DefId>,
    /// The declaring genus's parameters, in declaration order.
    genus: Vec<Symbol>,
    /// The callable's own parameters, in declaration order.
    own: Vec<Symbol>,
    /// Own parameters whose emitted bounds start with `Default`.
    plain: FxHashSet<Symbol>,
    func: &'h HirFunction,
    demands: Demands,
    calls: Vec<Call>,
}

/// A call to another generic callable of the module: what each callee
/// parameter was bound to, as the caller's parameters its argument mentions.
struct Call {
    callee: DefId,
    bindings: Vec<(Symbol, Vec<Symbol>)>,
}

impl RustCodegen<'_> {
    /// The generic bounds of this module's callables, derived on first use.
    pub(crate) fn generic_bounds(&self, types: &TypeTable) -> &GenericBounds {
        self.generic_bounds
            .get_or_init(|| analyze(self, self.hir(), types))
    }
}

fn analyze(codegen: &RustCodegen<'_>, hir: &HirModule, types: &TypeTable) -> GenericBounds {
    let mut callables = collect_callables(codegen, hir, types);
    let index: FxHashMap<DefId, usize> = callables
        .iter()
        .enumerate()
        .map(|(position, callable)| (callable.def_id, position))
        .collect();
    for position in 0..callables.len() {
        let (demands, calls) = scan_body(codegen, types, &callables, &index, position);
        callables[position].demands = demands;
        callables[position].calls = calls;
    }
    propagate(&mut callables, &index);

    let mut bounds = GenericBounds::default();
    for callable in callables {
        if let Some(owner) = callable.owner {
            bounds
                .genus_methods
                .entry(owner)
                .or_default()
                .push(callable.def_id);
        }
        bounds.by_callable.insert(callable.def_id, callable.demands);
    }
    bounds
}

fn collect_callables<'h>(
    codegen: &RustCodegen<'_>,
    hir: &'h HirModule,
    types: &TypeTable,
) -> Vec<Callable<'h>> {
    let mut callables = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                callables.push(callable(codegen, types, item.def_id, None, &[], func));
            }
            HirItemKind::Struct(strukt) => {
                let genus: Vec<Symbol> =
                    strukt.type_params.iter().map(|param| param.name).collect();
                for method in &strukt.methods {
                    callables.push(callable(
                        codegen,
                        types,
                        method.def_id,
                        Some(item.def_id),
                        &genus,
                        &method.func,
                    ));
                }
            }
            _ => {}
        }
    }
    callables
}

fn callable<'h>(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
    owner: Option<DefId>,
    genus: &[Symbol],
    func: &'h HirFunction,
) -> Callable<'h> {
    Callable {
        def_id,
        owner,
        genus: genus.to_vec(),
        own: func.type_params.iter().map(|param| param.name).collect(),
        plain: func
            .type_params
            .iter()
            .filter(|param| crate::decl::param_emits_default(codegen, def_id, param, types))
            .map(|param| param.name)
            .collect(),
        func,
        demands: Demands::default(),
        calls: Vec::new(),
    }
}

fn scan_body(
    codegen: &RustCodegen<'_>,
    types: &TypeTable,
    callables: &[Callable<'_>],
    index: &FxHashMap<DefId, usize>,
    position: usize,
) -> (Demands, Vec<Call>) {
    let callable = &callables[position];
    // A callable with no parameter in scope has nothing to demand of.
    if callable.genus.is_empty() && callable.own.is_empty() {
        return (Demands::default(), Vec::new());
    }
    let Some(body) = &callable.func.body else {
        return (Demands::default(), Vec::new());
    };
    let mut scan = Scan {
        codegen,
        types,
        callables,
        index,
        caller: callable,
        demands: Demands::default(),
        calls: Vec::new(),
        in_capturing_closure: 0,
    };
    scan.visit_block(body);
    (scan.demands, scan.calls)
}

struct Scan<'a, 'h> {
    codegen: &'a RustCodegen<'a>,
    types: &'a TypeTable,
    callables: &'a [Callable<'h>],
    index: &'a FxHashMap<DefId, usize>,
    caller: &'a Callable<'h>,
    demands: Demands,
    calls: Vec<Call>,
    in_capturing_closure: usize,
}

impl HirVisitor for Scan<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.in_capturing_closure > 0
            && let Some(ty) = expr.ty
        {
            self.demand_of_type(ty, &[Bound::Static]);
        }
        match &expr.kind {
            HirExpressionKind::Closure(params, ret, err, body) => {
                let is_capturing = expr.ty.is_some_and(|ty| {
                    matches!(
                        self.types.get(peel_type(self.types, ty)),
                        Type::Func(sig) if sig.is_capturing
                    )
                });
                if is_capturing {
                    for param in params {
                        self.demand_of_type(param.ty, &[Bound::Static]);
                    }
                    if let Some(ret) = ret {
                        self.demand_of_type(*ret, &[Bound::Static]);
                    }
                    if let Some(err) = err {
                        self.demand_of_type(*err, &[Bound::Static]);
                    }
                    self.in_capturing_closure += 1;
                    self.visit_expr(body);
                    self.in_capturing_closure -= 1;
                    return;
                }
            }
            HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
                self.method_use(receiver, *method, args.len());
                if let Some(callee) = self.codegen.local_method_call_def(receiver, *method) {
                    self.call(callee, type_args, receiver.ty, args);
                }
            }
            HirExpressionKind::Call(callee, type_args, args, _) => {
                if let HirExpressionKind::Path(def_id) = callee.kind {
                    self.call(def_id, type_args, None, args);
                }
            }
            HirExpressionKind::SinkInto { sink, .. } => {
                if let Some(ty) = sink.ty
                    && let Type::Heap { element, .. } = *self.types.get(peel_type(self.types, ty))
                {
                    self.demand_of_type(element, &[Bound::PartialOrd]);
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs) => self.binary_use(*op, lhs, rhs),
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(target_ty),
                ..
            } => self.valor_conversion_use(source.ty, *target_ty),
            HirExpressionKind::ConversionAssign { target, source, .. } => {
                if let Some(target_ty) = expr.ty.or(target.ty) {
                    self.valor_conversion_use(source.ty, target_ty);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

impl Scan<'_, '_> {
    fn valor_conversion_use(&mut self, source_ty: Option<TypeId>, target_ty: TypeId) {
        let Some(source_ty) = source_ty else {
            return;
        };
        let source = self.types.get(peel_type(self.types, source_ty));
        let target = self.types.get(peel_type(self.types, target_ty));
        match (source, target) {
            (Type::Primitive(Primitive::Value), Type::Param(name)) => {
                self.demand(*name, &[Bound::FromValor]);
            }
            (Type::Param(name), Type::Primitive(Primitive::Value)) => {
                self.demand(*name, &[Bound::ValorFrom]);
            }
            _ => {}
        }
    }

    fn demand(&mut self, param: Symbol, bounds: &[Bound]) {
        self.demands.entry(param).or_default().extend(bounds);
    }

    /// Demand `bounds` of every parameter the type `ty` is made of.
    fn demand_of_type(&mut self, ty: TypeId, bounds: &[Bound]) {
        for param in params_in(self.types, ty) {
            self.demand(param, bounds);
        }
    }

    /// A method applied to a receiver whose elements, keys or members are
    /// generic: the intrinsic's Rust form names the traits it needs.
    fn method_use(&mut self, receiver: &HirExpression, method: Symbol, arity: usize) {
        let Some(receiver_ty) = receiver.ty else {
            return;
        };
        let Some(entry) = crate::intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.types,
            self.codegen.resolve_symbol(method),
            arity,
        ) else {
            return;
        };
        let payload = peel_type(self.types, receiver_ty);
        match (
            entry.receiver,
            entry.mir_kind,
            self.types.get(payload).clone(),
        ) {
            // The elementwise and product methods of a vector name the
            // arithmetic they apply to its element.
            (
                IntrinsicReceiver::Vector | IntrinsicReceiver::Matrix | IntrinsicReceiver::Tensor,
                _,
                shape,
            ) => {
                let Some(element) = element_param(self.types, &shape) else {
                    return;
                };
                let bounds: &[Bound] = match entry.id() {
                    Some(IntrinsicId::Added) => &[Bound::Copy, Bound::Add],
                    Some(IntrinsicId::Subtracted) => &[Bound::Copy, Bound::Sub],
                    Some(IntrinsicId::Multiplied) => &[Bound::Copy, Bound::Mul],
                    Some(IntrinsicId::Divided) => &[Bound::Copy, Bound::Div],
                    Some(IntrinsicId::Dot) => &[Bound::Copy, Bound::Mul, Bound::Sum],
                    Some(IntrinsicId::Cross) => &[Bound::Copy, Bound::Mul, Bound::Sub],
                    _ => return,
                };
                self.demand(element, bounds);
            }
            // A map is a hash map: every key probe, store and removal hashes
            // and compares the key.
            (
                IntrinsicReceiver::Map,
                IntrinsicMirKind::Collection(
                    MirCollectionOp::Index
                    | MirCollectionOp::Put
                    | MirCollectionOp::Delete
                    | MirCollectionOp::Contains,
                ),
                Type::Map(key, _),
            ) => self.demand_of_type(key, &[Bound::Eq, Bound::Hash]),
            // A set is a hash set, and its algebra hashes its members.
            (
                IntrinsicReceiver::Set,
                IntrinsicMirKind::Collection(
                    MirCollectionOp::Append
                    | MirCollectionOp::Delete
                    | MirCollectionOp::Contains
                    | MirCollectionOp::Union
                    | MirCollectionOp::Intersection
                    | MirCollectionOp::Difference
                    | MirCollectionOp::SymmetricDifference
                    | MirCollectionOp::IsSubset
                    | MirCollectionOp::IsSuperset
                    | MirCollectionOp::IsStrictSubset
                    | MirCollectionOp::IsStrictSuperset,
                ),
                Type::Set(member),
            ) => self.demand_of_type(member, &[Bound::Eq, Bound::Hash]),
            (
                IntrinsicReceiver::Heap,
                IntrinsicMirKind::Collection(MirCollectionOp::HeapPush | MirCollectionOp::HeapPop),
                Type::Heap { element, .. },
            ) => self.demand_of_type(element, &[Bound::PartialOrd]),
            (
                IntrinsicReceiver::Heap,
                IntrinsicMirKind::Collection(MirCollectionOp::HeapPeek),
                Type::Heap { element, .. },
            ) => self.demand_of_type(element, &[Bound::Clone]),
            // A list searched by value compares its elements.
            (
                IntrinsicReceiver::List,
                IntrinsicMirKind::Collection(MirCollectionOp::Contains),
                Type::Array(element),
            ) => self.demand_of_type(element, &[Bound::PartialEq]),
            // A list sorted or clamped by value orders its elements.
            (
                IntrinsicReceiver::List,
                IntrinsicMirKind::Collection(
                    MirCollectionOp::Sort | MirCollectionOp::Maximum | MirCollectionOp::Minimum,
                ),
                Type::Array(element),
            ) => self.demand_of_type(element, &[Bound::Ord]),
            (IntrinsicReceiver::List, IntrinsicMirKind::CodegenOnly, Type::Array(element))
                if entry.id() == Some(IntrinsicId::Sort) =>
            {
                self.demand_of_type(element, &[Bound::Ord]);
            }
            _ => {}
        }
    }

    fn binary_use(&mut self, op: HirBinOp, lhs: &HirExpression, rhs: &HirExpression) {
        let Some(ty) = lhs.ty else {
            return;
        };
        let payload = peel_type(self.types, ty);
        let shape = self.types.get(payload).clone();
        if let Some(element) = element_param(self.types, &shape) {
            let bounds: &[Bound] = match op {
                HirBinOp::Add => &[Bound::Copy, Bound::Add],
                HirBinOp::Sub => &[Bound::Copy, Bound::Sub],
                HirBinOp::Mul | HirBinOp::Hadamard => &[Bound::Copy, Bound::Mul],
                HirBinOp::Div | HirBinOp::HadamardDiv => &[Bound::Copy, Bound::Div],
                HirBinOp::Dot => &[Bound::Copy, Bound::Mul, Bound::Sum],
                HirBinOp::Cross => &[Bound::Copy, Bound::Mul, Bound::Sub],
                _ => return,
            };
            self.demand(element, bounds);
            return;
        }
        // Comparing with `null` asks whether the value is absent; it never
        // compares two payloads.
        let against_null = [lhs, rhs].iter().any(|side| {
            matches!(
                side.kind,
                HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
            )
        });
        if !against_null
            && matches!(
                op,
                HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq
            )
        {
            self.demand_of_type(payload, &[Bound::PartialEq]);
        }
    }

    /// Record a call to a generic callable of this module.
    fn call(
        &mut self,
        callee: DefId,
        type_args: &[TypeId],
        receiver_ty: Option<TypeId>,
        args: &[HirCallArg],
    ) {
        let Some(&position) = self.index.get(&callee) else {
            return;
        };
        let target = &self.callables[position];
        if target.genus.is_empty() && target.own.is_empty() {
            return;
        }
        let mut bound: Vec<(Symbol, TypeId)> = Vec::new();
        let mut bindings: Vec<(Symbol, Vec<Symbol>)> = Vec::new();
        if let Some(receiver_ty) = receiver_ty {
            let applied = receiver_type_args(self.types, receiver_ty);
            if applied.is_empty() && target.owner.is_some() && target.owner == self.caller.owner {
                // A call through `self` inside the genus: its parameters are
                // the callee's parameters.
                bindings.extend(target.genus.iter().map(|name| (*name, vec![*name])));
            }
            for (name, arg) in target.genus.iter().zip(applied) {
                if let AppliedArg::Type(ty) = arg {
                    bound.push((*name, ty));
                }
            }
        }
        if type_args.is_empty() {
            for (param, arg) in target.func.params.iter().zip(args) {
                if let Some(arg_ty) = arg.expr.ty {
                    infer_bindings(self.types, param.ty, arg_ty, &target.own, &mut bound);
                }
            }
        } else {
            bound.extend(target.own.iter().copied().zip(type_args.iter().copied()));
        }
        bindings.extend(
            bound
                .into_iter()
                .map(|(name, ty)| (name, params_in(self.types, ty))),
        );
        bindings.retain(|(_, params)| !params.is_empty());
        self.calls.push(Call { callee, bindings });
    }
}

/// Bind the callee's declared parameters by matching its parameter type
/// against the argument's type, shape for shape.
fn infer_bindings(
    types: &TypeTable,
    param_ty: TypeId,
    arg_ty: TypeId,
    declared: &[Symbol],
    out: &mut Vec<(Symbol, TypeId)>,
) {
    let param_ty = peel_type(types, param_ty);
    let arg_ty = peel_type(types, arg_ty);
    match (types.get(param_ty), types.get(arg_ty)) {
        (Type::Param(name), _) if declared.contains(name) => out.push((*name, arg_ty)),
        (Type::Array(p), Type::Array(a))
        | (Type::Set(p), Type::Set(a))
        | (Type::Option(p), Type::Option(a)) => infer_bindings(types, *p, *a, declared, out),
        (Type::Heap { element: p, .. }, Type::Heap { element: a, .. }) => {
            infer_bindings(types, *p, *a, declared, out);
        }
        (Type::Map(pk, pv), Type::Map(ak, av)) => {
            infer_bindings(types, *pk, *ak, declared, out);
            infer_bindings(types, *pv, *av, declared, out);
        }
        (Type::Tuple(ps), Type::Tuple(as_)) => {
            for (p, a) in ps.iter().zip(as_) {
                infer_bindings(types, *p, *a, declared, out);
            }
        }
        (Type::Applied(_, ps), Type::Applied(_, as_)) => {
            for (p, a) in ps.iter().zip(as_) {
                if let (AppliedArg::Type(p), AppliedArg::Type(a)) = (p, a) {
                    infer_bindings(types, *p, *a, declared, out);
                }
            }
        }
        _ => {}
    }
}

/// The type under any access marker, reference or alias.
fn peel_type(types: &TypeTable, ty: TypeId) -> TypeId {
    let mut ty = types.peel_access_marker(ty).1;
    loop {
        match types.get(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = types.peel_access_marker(*inner).1,
            _ => return ty,
        }
    }
}

/// The type arguments a receiver's type carries (`Deque<int>` carries `int`).
fn receiver_type_args(types: &TypeTable, receiver_ty: TypeId) -> Vec<AppliedArg> {
    match types.get(peel_type(types, receiver_ty)) {
        Type::Applied(_, args) => args.clone(),
        _ => Vec::new(),
    }
}

/// The generic parameter an arithmetic container is made of (`vector<T, size N>`).
fn element_param(types: &TypeTable, shape: &Type) -> Option<Symbol> {
    let (Type::Vector(element, _) | Type::Matrix(element, _) | Type::Tensor(element, _)) = shape
    else {
        return None;
    };
    match types.get(*element) {
        Type::Param(name) => Some(*name),
        _ => None,
    }
}

/// Every generic parameter a type is made of.
pub(crate) fn params_in(types: &TypeTable, ty: TypeId) -> Vec<Symbol> {
    let mut found = Vec::new();
    collect_params(types, ty, &mut found);
    found
}

fn collect_params(types: &TypeTable, ty: TypeId, found: &mut Vec<Symbol>) {
    let ty = types.peel_access_marker(ty).1;
    match types.get(ty) {
        Type::Param(name) => {
            if !found.contains(name) {
                found.push(*name);
            }
        }
        Type::Array(inner)
        | Type::Heap { element: inner, .. }
        | Type::Set(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => collect_params(types, *inner, found),
        Type::Map(key, value) => {
            collect_params(types, *key, found);
            collect_params(types, *value, found);
        }
        Type::Tuple(members) | Type::Union(members) => {
            for member in members {
                collect_params(types, *member, found);
            }
        }
        Type::Applied(_, args) => {
            for arg in args {
                if let AppliedArg::Type(arg) = arg {
                    collect_params(types, *arg, found);
                }
            }
        }
        Type::Func(sig) => {
            for param in &sig.params {
                collect_params(types, param.ty, found);
            }
            collect_params(types, sig.ret, found);
            if let Some(err) = sig.err {
                collect_params(types, err, found);
            }
        }
        _ => {}
    }
}

/// Settle the demands of calls: what a callee demands of a parameter, its
/// caller demands of every parameter that parameter was bound to.
fn propagate(callables: &mut [Callable<'_>], index: &FxHashMap<DefId, usize>) {
    loop {
        let mut changed = false;
        for position in 0..callables.len() {
            let mut inherited: Vec<(Symbol, Bound)> = Vec::new();
            for call in &callables[position].calls {
                let callee = &callables[index[&call.callee]];
                for (name, callers) in &call.bindings {
                    let mut demanded: BTreeSet<Bound> =
                        callee.demands.get(name).cloned().unwrap_or_default();
                    if callee.plain.contains(name) {
                        demanded.insert(Bound::Default);
                    }
                    for caller in callers {
                        inherited.extend(demanded.iter().map(|bound| (*caller, *bound)));
                    }
                }
            }
            for (param, bound) in inherited {
                changed |= callables[position]
                    .demands
                    .entry(param)
                    .or_default()
                    .insert(bound);
            }
        }
        if !changed {
            return;
        }
    }
}
