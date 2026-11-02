//! Compile-time validation and scalar folding of module constants.
//!
//! The `statica` marker on a HIR constant identifies declarations checked here;
//! unmarked top-level bindings are rejected separately. The semantic coordinator
//! invokes folding after successful typecheck, with the matching type arena,
//! interner, and optionally the resolver's installed import interfaces. Local
//! constant admission lives in `local_constants`; general expression typing and
//! runtime initialization do not live here.
//!
//! Folding first evaluates a snapshot of all marked initializers in dependency
//! order, caching values and faults by module-local `DefId`. If any reportable
//! fault exists, HIR and the interner are left unchanged. Otherwise a second
//! traversal replaces evaluable scalar expressions, preserving their outer HIR
//! IDs, types, and spans and allocating IDs for new negated-literal children.
//! Changed initializers are saved in `HirStatic::authored` for source re-emission;
//! collection structure stays intact while eligible elements fold. No separate
//! folded-value side table leaves this pass. `export_value` builds the smaller
//! scalar-or-flat-list payload admitted by file interfaces.
//!
//! The evaluator is a closed whitelist, not an interpreter. It accepts literals,
//! supported scalar operators, constant references, and selected collection
//! constructors. A maximal literal-only float tree is one exact rational,
//! rounded once at the tree's own width (F9 ruling 31) through the reader
//! shared with the whole-module fold, before any per-operation arithmetic;
//! typed operands stay IEEE per operation. Integer intermediates are bounded
//! to [-2^63, 2^64 - 1], with narrower checks at declared stores; division
//! floors and remainder follows the divisor's sign. Numeric types without a
//! folding class remain opaque rather than gaining arithmetic support.
//! Unsupported forms, cycles, overflow, and integer division by zero yield
//! structured diagnostics; dependency failures suppress cascades. An empty
//! diagnostic list can still include deferred or opaque values, not just
//! scalar literals.
//!
//! Folding replaces `HirConst::value`; the authored initializer is kept on
//! `HirStatic::authored` so Faber re-emission prints the source, not the
//! folded value.
//!
//! A `praefixum { … }` initializer (D8.4) is not evaluated here: the driver
//! runs it on the MIR runner, substitutes the literal, and calls [`fold`]
//! again so constants that read it fold too.
//!
//! D5.7: a top-level `fixum`/`varia` store (`←`, `↤`, `↢`, `varia`) is SEM062
//! `top_level_binding`: module-level state is a compile-time constant
//! (`const T X = e`) or does not exist.

use super::float_literal_fold::rounded_tree;
use crate::file_interface::InterfaceConstValue;
use crate::{Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type, TypeTable};
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirId, HirItemKind,
    HirLiteral, HirModule, HirObjectKey, HirUnOp,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, TypeId};

const ISSUE_TOP_LEVEL_BINDING: &str = "top_level_binding";
const ISSUE_NOT_CONSTANT: &str = "constant_initializer_not_constant";
const ISSUE_CYCLE: &str = "constant_cycle";
const ISSUE_OVERFLOW: &str = "constant_arithmetic_overflow";
const ISSUE_DIVISION_BY_ZERO: &str = "constant_division_by_zero";

/// Diagnose top-level constant items that lack the compile-time `statica` marker.
///
/// Supply the interner that owns the HIR names. Returns one
/// `TopLevelBindingForbidden` error (`top_level_binding`, with a `name` argument)
/// per unmarked binding, in item order. An empty vector means none were found;
/// this does not validate marked initializers. Neither input is changed.
#[must_use]
pub fn reject_top_level_bindings(hir: &HirModule, interner: &Interner) -> Vec<SemanticError> {
    hir.items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Constant(konst) if konst.statica.is_none() => Some(
                SemanticError::structured(SemanticErrorKind::TopLevelBindingForbidden, item.span)
                    .with_arg("issue", ISSUE_TOP_LEVEL_BINDING)
                    .with_arg("name", interner.resolve(konst.name)),
            ),
            _ => None,
        })
        .collect()
}

/// Validate and fold marked module constants without imported-value lookup.
///
/// Requires typed HIR and its matching type arena and interner. Constant paths
/// must use the module's definition identities. Returns diagnostics for invalid
/// initializers, cycles, or arithmetic faults; an empty vector means no
/// reportable faults, including when there are no marked constants. Deferred
/// `Praefixum` initializers and dependents are left for the driver, not diagnosed.
///
/// No rewriting occurs if validation produces a diagnostic. Otherwise scalar
/// subexpressions may be replaced and text interned, with collection structure
/// retained and changed initializers copied to `HirStatic::authored`. Existing
/// literal forms and the integer minimum that cannot be materialized stay as-is.
/// Repeated calls can replace the authored snapshot after a further rewrite.
/// Use `fold_with_imports` when namespace constant values must be available.
///
/// # Panics
///
/// HIR ID allocation uses unchecked `u32` increments and may panic on exhaustion
/// in overflow-checked builds. Callers must leave room for newly created nodes.
pub fn fold(hir: &mut HirModule, types: &TypeTable, interner: &mut Interner) -> Vec<SemanticError> {
    fold_inner(hir, types, interner, None)
}

/// Fold module constants with imported scalar values from installed interfaces.
///
/// Has the same input, mutation, diagnostic, deferred-value, and ID-headroom
/// contracts as `fold`. The resolver must belong to this HIR and expose canonical
/// namespace/member names in the same interner. Only values already carried by
/// an interface are available: this does not load files or evaluate foreign code.
/// Imported lists are accepted as opaque, not materialized into local literals.
///
/// # Panics
///
/// Like `fold`, may panic on HIR ID exhaustion in overflow-checked builds.
pub fn fold_with_imports(
    hir: &mut HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> Vec<SemanticError> {
    fold_inner(hir, types, interner, Some(resolver))
}

/// Extract the interface payload of a typed, normally already-folded initializer.
///
/// Uses `value`'s expression types from `types` and string symbols from
/// `interner`; `declared`, when present, adds the constant store's integer range
/// check. `None` for `declared` skips that extra check, not expression typing.
/// Inputs are not mutated and no local or imported dependency environment is
/// installed, so unresolved constant references cannot be followed here.
///
/// Returns a scalar or text payload, or a list whose elements each evaluate to a
/// scalar or text. An empty literal list exports as an empty list. Returns `None`
/// for evaluation/range failures, deferred values, other opaque literals,
/// non-list collections, spreads, holes, or nested/non-scalar list elements.
/// Failure is intentionally silent: no diagnostics are returned by this probe.
#[must_use]
pub fn export_value(
    value: &HirExpression,
    declared: Option<TypeId>,
    types: &TypeTable,
    interner: &Interner,
) -> Option<InterfaceConstValue> {
    let mut evaluator = Evaluator {
        types,
        imports: None,
        inits: FxHashMap::default(),
        state: FxHashMap::default(),
    };
    let folded = evaluator
        .eval(value, interner)
        .and_then(|folded| evaluator.fit_slot(folded, declared, value.span))
        .ok()?;
    match folded {
        Value::Opaque => export_list(&mut evaluator, value, interner),
        scalar => scalar_value(scalar),
    }
}

/// Convert the scalar evaluator domain to the interface domain; opaque has no
/// payload here, since list extraction needs the original expression tree.
fn scalar_value(value: Value) -> Option<InterfaceConstValue> {
    match value {
        Value::Int(v) => Some(InterfaceConstValue::Int(v)),
        Value::Float(v) => Some(InterfaceConstValue::Float(v)),
        Value::Bool(b) => Some(InterfaceConstValue::Bool(b)),
        Value::Text(text) => Some(InterfaceConstValue::Text(text)),
        Value::Opaque => None,
    }
}

/// A list literal whose every element folds to a scalar or text, as the
/// interface value of a list constant. Spreads, holes and non-scalar elements
/// leave the constant value-less.
fn export_list(
    evaluator: &mut Evaluator<'_>,
    value: &HirExpression,
    interner: &Interner,
) -> Option<InterfaceConstValue> {
    let HirExpressionKind::Array(elements) = &value.kind else {
        return None;
    };
    let mut items = Vec::with_capacity(elements.len());
    for element in elements {
        let HirArrayElement::Expr(inner) = element else {
            return None;
        };
        let folded = evaluator
            .eval(inner, interner)
            .and_then(|folded| evaluator.fit_slot(folded, inner.ty, inner.span))
            .ok()?;
        items.push(scalar_value(folded)?);
    }
    Some(InterfaceConstValue::List(items))
}

/// Validate a frozen dependency graph before making any observable rewrite.
/// `imports == None` disables namespace lookup but not local dependencies.
fn fold_inner(
    hir: &mut HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    imports: Option<&Resolver>,
) -> Vec<SemanticError> {
    // Snapshotting lets dependency evaluation remain independent of source order
    // and prevents a rewritten initializer from changing another evaluation.
    let mut inits = FxHashMap::default();
    let mut order = Vec::new();
    for item in &hir.items {
        if let HirItemKind::Constant(konst) = &item.kind
            && konst.statica.is_some()
        {
            inits.insert(item.def_id, (konst.name, konst.value.clone(), konst.ty));
            order.push(item.def_id);
        }
    }
    if order.is_empty() {
        return Vec::new();
    }

    let mut evaluator = Evaluator {
        types,
        imports,
        inits,
        state: FxHashMap::default(),
    };
    let mut errors = Vec::new();
    for def_id in &order {
        if let Err(fault) = evaluator.eval_static(*def_id, interner)
            && fault.issue != ISSUE_DEPENDENCY
            && fault.issue != ISSUE_DEFERRED
        {
            let name = evaluator.inits[def_id].0;
            let kind = if fault.issue == ISSUE_CYCLE {
                SemanticErrorKind::CircularDependency
            } else {
                SemanticErrorKind::StaticInitializerInvalid
            };
            errors.push(
                SemanticError::structured(kind, fault.span)
                    .with_arg("issue", fault.issue)
                    .with_arg("name", interner.resolve(name)),
            );
        }
    }
    if !errors.is_empty() {
        return errors;
    }

    // Reuse every cached result, including quiet failures. Empty `inits` is safe
    // here because all module constants have already reached a cached state.
    let state = std::mem::take(&mut evaluator.state);
    let mut rewriter = Rewriter {
        evaluator: Evaluator {
            types,
            imports,
            inits: FxHashMap::default(),
            state,
        },
        next_id: max_hir_id(hir) + 1,
    };
    for item in &mut hir.items {
        let HirItemKind::Constant(konst) = &mut item.kind else {
            continue;
        };
        let Some(statica) = konst.statica.as_mut() else {
            continue;
        };
        let authored = konst.value.clone();
        if rewriter.rewrite(&mut konst.value, interner) {
            statica.authored = Some(Box::new(authored));
        }
    }
    Vec::new()
}

// EVALUATION

/// Marker issue: a static failed because a static it references failed.
/// The referenced static carries the diagnostic; this one stays quiet.
const ISSUE_DEPENDENCY: &str = "constant_dependency";

/// Quiet marker for a `Praefixum` initializer. The driver evaluates it through
/// MIR after analysis and refolds; dependents stay quiet until that happens.
const ISSUE_DEFERRED: &str = "constant_deferred";

/// Evaluation domain: materializable scalars plus validated non-scalar structure.
#[derive(Debug, Clone, PartialEq)]
enum Value {
    /// Exact integer carrier, range-checked by `fit` after each expression.
    Int(i128),
    /// Floating result carried in `f64`. A literal-only tree carries its
    /// exactly rounded value (rounded once at the tree's width); other
    /// float arithmetic is computed per operation in `f64`, even for
    /// narrower floating types.
    Float(f64),
    /// Boolean literal or comparison result.
    Bool(bool),
    /// Owned text, interned only when rewriting constructs a new literal.
    Text(String),
    /// A constant with no scalar fold: a collection literal of constants,
    /// `nihil`, a JSON/regex/ascii/octeti literal, or a decimal-width value.
    Opaque,
}

/// Internal failure transported until the owning constant supplies its name.
#[derive(Debug, Clone, Copy)]
struct Fault {
    /// Diagnostic issue, or a quiet dependency/deferred marker.
    issue: &'static str,
    /// Offending expression; a cycle may initially use the empty span at zero.
    span: Span,
}

impl Fault {
    /// Attach an issue to its expression without emitting a diagnostic yet.
    fn at(issue: &'static str, span: Span) -> Self {
        Self { issue, span }
    }
}

/// DFS state distinguishes a back edge from reuse of an evaluated dependency.
enum State {
    /// The constant is on the active dependency stack, so revisiting is a cycle.
    InProgress,
    /// Evaluated; a failure keeps the static's own fault so it is reported
    /// even when a dependent evaluated it first.
    Done(Result<Value, Fault>),
}

/// The scalar class a node's type folds as, if any.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Class {
    /// Inclusive store bounds, not the per-expression intermediate bounds.
    Int(i128, i128),
    /// Binary floating-point operations use the evaluator's `f64` carrier.
    Float,
    /// Boolean scalar class.
    Bool,
    /// Text scalar class.
    Text,
}

/// Snapshot-based, memoized evaluator; never mutates the HIR or interner.
struct Evaluator<'a> {
    /// Arena owning all expression and declared types.
    types: &'a TypeTable,
    /// Resolver whose installed file interfaces supply imported constants.
    imports: Option<&'a Resolver>,
    /// Constant name, cloned initializer, and optional declared store type.
    inits: FxHashMap<DefId, (Symbol, HirExpression, Option<TypeId>)>,
    /// Absence means not visited; a cached fault remains attached to its owner.
    state: FxHashMap<DefId, State>,
}

impl Evaluator<'_> {
    /// Evaluate one known constant, caching its own success or fault.
    /// The definition must occur in `inits` unless a completed state is cached;
    /// an unknown definition would panic at the initializer-map index.
    fn eval_static(&mut self, def_id: DefId, interner: &Interner) -> Result<Value, Fault> {
        let init = match self.state.get(&def_id) {
            Some(State::Done(Ok(value))) => return Ok(value.clone()),
            Some(State::Done(Err(fault))) => return Err(*fault),
            Some(State::InProgress) => return Err(Fault::at(ISSUE_CYCLE, Span::new(0, 0))),
            None => self.inits[&def_id].1.clone(),
        };
        let declared = self.inits.get(&def_id).and_then(|entry| entry.2);
        self.state.insert(def_id, State::InProgress);
        let result = self
            .eval(&init, interner)
            .and_then(|value| self.fit_slot(value, declared, init.span));
        self.state.insert(def_id, State::Done(result.clone()));
        result
    }

    /// Range-check an integer store against its declared scalar class.
    /// `None` or an unclassified type adds no check; other value kinds pass
    /// through. Expression intermediates use `fit`'s wider bounds instead.
    fn fit_slot(&self, value: Value, declared: Option<TypeId>, span: Span) -> Result<Value, Fault> {
        match (&value, self.class(declared)) {
            (Value::Int(v), Some(Class::Int(lo, hi))) if *v < lo || *v > hi => {
                Err(Fault::at(ISSUE_OVERFLOW, span))
            }
            _ => Ok(value),
        }
    }

    /// Peel aliases to identify supported scalar carriers and integer bounds.
    /// Missing types, unbounded integer widths, and unsupported kinds yield
    /// `None`. Alias chains are assumed to be well formed by earlier analysis.
    fn class(&self, ty: Option<TypeId>) -> Option<Class> {
        let mut ty = ty?;
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Numerus) => {
                    return Some(Class::Int(i128::from(i64::MIN), i128::from(i64::MAX)));
                }
                Type::SizedNumeric(Primitive::Numerus, width) => {
                    // Deliberate: `inf` has no range and no constant class yet.
                    let (lo, hi) = width.integer_range()?;
                    return Some(Class::Int(lo, hi));
                }
                Type::Primitive(Primitive::Fractus) => return Some(Class::Float),
                Type::SizedNumeric(Primitive::Fractus, width) if width.is_float() => {
                    return Some(Class::Float);
                }
                Type::Primitive(Primitive::Bivalens) => return Some(Class::Bool),
                Type::Primitive(Primitive::Textus) => return Some(Class::Text),
                _ => return None,
            }
        }
    }

    /// Evaluate only whitelisted forms, then conform to the expression type.
    /// Collection children must be evaluable even though their parent is opaque;
    /// both binary operands are evaluated, including for boolean operators.
    fn eval(&mut self, expr: &HirExpression, interner: &Interner) -> Result<Value, Fault> {
        // F9 ruling 31: a maximal literal-only float tree is one exact
        // rational, rounded once at the tree's own float width. The whole
        // tree is recognized before the recursive evaluation below, which
        // would round each operation in IEEE and double-round the store;
        // this way a module constant holds the authored value on every
        // target, including the neutral ones that never run the
        // whole-module fold. Anything else (a constant reference, a call)
        // leaves the tree and falls through to IEEE per operation.
        if let Some(rounded) = rounded_tree(expr, self.types, interner) {
            return Ok(Value::Float(rounded));
        }
        let value = match &expr.kind {
            HirExpressionKind::Literal(literal) => self.eval_literal(expr, literal, interner),
            HirExpressionKind::Path(def_id) => {
                if !self.state.contains_key(def_id) && !self.inits.contains_key(def_id) {
                    return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span));
                }
                self.eval_static(*def_id, interner)
                    .map_err(|fault| match fault.issue {
                        ISSUE_CYCLE => Fault::at(ISSUE_CYCLE, expr.span),
                        _ => Fault::at(ISSUE_DEPENDENCY, expr.span),
                    })?
            }
            HirExpressionKind::Field(object, member) => self
                .imported_value(object, *member)
                .ok_or(Fault::at(ISSUE_NOT_CONSTANT, expr.span))?,
            HirExpressionKind::Praefixum(_) => return Err(Fault::at(ISSUE_DEFERRED, expr.span)),
            // An implicit store node (a narrowing into the static's slot):
            // the exact source value must fit the slot's type.
            HirExpressionKind::Conversio {
                source,
                target: radix_hir::HirConversioTarget::Type(target),
                implicit: Some(_),
                ..
            } => {
                let value = self.eval(source, interner)?;
                self.fit_slot(value, Some(*target), expr.span)?
            }
            // Widening evaluates the operand, but an unclassified result type
            // becomes opaque in `fit`; it does not enable arithmetic on `inf`.
            HirExpressionKind::Widen { operand, .. } => self.eval(operand, interner)?,
            HirExpressionKind::Unary(op, operand) => {
                let operand = self.eval(operand, interner)?;
                unary(*op, operand).ok_or(Fault::at(ISSUE_NOT_CONSTANT, expr.span))?
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                let lhs = self.eval(lhs, interner)?;
                let rhs = self.eval(rhs, interner)?;
                binary(*op, lhs, rhs, expr.span)?
            }
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    match element {
                        HirArrayElement::Expr(inner) => {
                            self.eval(inner, interner)?;
                        }
                        HirArrayElement::Spread(inner) => {
                            return Err(Fault::at(ISSUE_NOT_CONSTANT, inner.span));
                        }
                        HirArrayElement::Infer(span) => {
                            return Err(Fault::at(ISSUE_NOT_CONSTANT, *span));
                        }
                    }
                }
                Value::Opaque
            }
            HirExpressionKind::Tuple(elements, ..) => {
                for inner in elements {
                    self.eval(inner, interner)?;
                }
                Value::Opaque
            }
            HirExpressionKind::Verte {
                source, entries, ..
            } => {
                self.eval(source, interner)?;
                for field in entries.iter().flatten() {
                    match (&field.key, &field.value) {
                        (HirObjectKey::Ident(_) | HirObjectKey::String(_), Some(value)) => {
                            self.eval(value, interner)?;
                        }
                        _ => return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span)),
                    }
                }
                Value::Opaque
            }
            _ => return Err(Fault::at(ISSUE_NOT_CONSTANT, expr.span)),
        };
        self.fit(value, expr)
    }

    /// Read `module.member` only for a direct imported module path with a carried
    /// interface value. No resolver, wrong receiver kind, or absent payload gives
    /// `None`; imported lists are represented as opaque rather than copied.
    fn imported_value(&self, object: &HirExpression, member: Symbol) -> Option<Value> {
        let resolver = self.imports?;
        let HirExpressionKind::Path(module) = &object.kind else {
            return None;
        };
        let namespace = resolver.get_symbol(*module)?;
        if namespace.kind != SymbolKind::Module {
            return None;
        }
        Some(
            match resolver.namespace_file_const_value_canonical(namespace.name, member)? {
                InterfaceConstValue::Int(v) => Value::Int(*v),
                InterfaceConstValue::Float(v) => Value::Float(*v),
                InterfaceConstValue::Bool(b) => Value::Bool(*b),
                InterfaceConstValue::Text(text) => Value::Text(text.clone()),
                InterfaceConstValue::List(_) => Value::Opaque,
            },
        )
    }

    /// Classify numeric literals using their analyzed type; unsupported numeric
    /// and non-scalar literal kinds are accepted as opaque values.
    fn eval_literal(
        &self,
        expr: &HirExpression,
        literal: &HirLiteral,
        interner: &Interner,
    ) -> Value {
        let class = self.class(expr.ty);
        match literal {
            HirLiteral::Int(v) => match class {
                Some(Class::Float) => Value::Float(radix_types::Magnus::from_u64(*v).to_f64()),
                Some(Class::Int(..)) => Value::Int(i128::from(*v)),
                _ => Value::Opaque,
            },
            HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => match class {
                Some(Class::Float) => Value::Float(*v),
                _ => Value::Opaque,
            },
            HirLiteral::Bool(b) => Value::Bool(*b),
            HirLiteral::String(sym) => Value::Text(interner.resolve(*sym).to_owned()),
            _ => Value::Opaque,
        }
    }

    /// Apply intermediate integer bounds, integer-to-float widening, and finite
    /// float checks according to the expression's class. Unclassified numeric
    /// values become opaque; this is not general type compatibility checking.
    fn fit(&self, value: Value, expr: &HirExpression) -> Result<Value, Fault> {
        match (value, self.class(expr.ty)) {
            (Value::Int(v), Some(Class::Int(..))) => {
                // Wider intermediates allow cancellation before the declared
                // store is checked by `fit_slot`, without unbounded arithmetic.
                if v < i128::from(i64::MIN) || v > i128::from(u64::MAX) {
                    Err(Fault::at(ISSUE_OVERFLOW, expr.span))
                } else {
                    Ok(Value::Int(v))
                }
            }
            (Value::Int(v), Some(Class::Float)) => {
                Ok(Value::Float(radix_types::Magnus::from_i128(v).to_f64()))
            }
            (Value::Float(v), Some(Class::Float)) if !v.is_finite() => {
                Err(Fault::at(ISSUE_OVERFLOW, expr.span))
            }
            // A numeric value on a node whose type does not fold (a decimal
            // width, a modular word) is not evaluated further.
            (Value::Int(_) | Value::Float(_), None) => Ok(Value::Opaque),
            (value, _) => Ok(value),
        }
    }
}

/// Fold the supported unary operator/domain pairs; `None` is unsupported.
fn unary(op: HirUnOp, value: Value) -> Option<Value> {
    match (op, value) {
        (HirUnOp::Neg, Value::Int(v)) => Some(Value::Int(-v)),
        (HirUnOp::Neg, Value::Float(v)) => Some(Value::Float(-v)),
        (HirUnOp::Not, Value::Bool(b)) => Some(Value::Bool(!b)),
        // The signed exact carrier makes bitwise complement equal to `-x - 1`.
        (HirUnOp::BitNot, Value::Int(v)) => Some(Value::Int(!v)),
        _ => None,
    }
}

/// Dispatch binary operations by scalar domain, widening mixed numeric pairs.
/// Opaque operands and unsupported pairs are non-constant faults, not identities.
fn binary(op: HirBinOp, lhs: Value, rhs: Value, span: Span) -> Result<Value, Fault> {
    let not_constant = Fault::at(ISSUE_NOT_CONSTANT, span);
    match (lhs, rhs) {
        (Value::Int(a), Value::Int(b)) => int_binary(op, a, b, span),
        (Value::Float(a), Value::Float(b)) => float_binary(op, a, b).ok_or(not_constant),
        (Value::Int(a), Value::Float(b)) => {
            float_binary(op, radix_types::Magnus::from_i128(a).to_f64(), b).ok_or(not_constant)
        }
        (Value::Float(a), Value::Int(b)) => {
            float_binary(op, a, radix_types::Magnus::from_i128(b).to_f64()).ok_or(not_constant)
        }
        (Value::Bool(a), Value::Bool(b)) => match op {
            HirBinOp::And => Ok(Value::Bool(a && b)),
            HirBinOp::Or => Ok(Value::Bool(a || b)),
            HirBinOp::Eq | HirBinOp::StrictEq => Ok(Value::Bool(a == b)),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => Ok(Value::Bool(a != b)),
            _ => Err(not_constant),
        },
        (Value::Text(a), Value::Text(b)) => match op {
            HirBinOp::Add => Ok(Value::Text(a + &b)),
            HirBinOp::Eq | HirBinOp::StrictEq => Ok(Value::Bool(a == b)),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => Ok(Value::Bool(a != b)),
            _ => Err(not_constant),
        },
        _ => Err(not_constant),
    }
}

/// Adjust truncating integer division toward negative infinity.
/// `None` propagates zero-divisor or carrier-overflow failure to the caller.
fn floor_div(a: i128, b: i128) -> Option<i128> {
    let quotient = a.checked_div(b)?;
    Some(if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    })
}

/// Compute exact integer operations in `i128`; `fit` checks the narrower domain.
/// Distinguishes zero division from overflow, but negative shifts use overflow.
fn int_binary(op: HirBinOp, a: i128, b: i128, span: Span) -> Result<Value, Fault> {
    let overflow = Fault::at(ISSUE_OVERFLOW, span);
    // Derive remainder from the floor quotient so it has the divisor's sign.
    let divide = |remainder: bool| {
        if b == 0 {
            return Err(Fault::at(ISSUE_DIVISION_BY_ZERO, span));
        }
        let quotient = floor_div(a, b).ok_or(overflow)?;
        Ok(Value::Int(if remainder {
            a - b * quotient
        } else {
            quotient
        }))
    };
    // Mathematical shifts do not mask counts: large right shifts saturate to
    // the sign, while a nonzero left shift must fit the intermediate domain.
    let shift_left = || {
        // Validate the count before the zero fast path: a zero operand must
        // not hide a negative count. There is no separate negative-shift issue.
        if b < 0 {
            return Err(overflow);
        }
        if a == 0 {
            return Ok(Value::Int(0));
        }
        u32::try_from(b)
            .ok()
            .filter(|n| *n <= 64)
            .and_then(|n| a.checked_mul(1_i128 << n))
            .map(Value::Int)
            .ok_or(overflow)
    };
    let shift_right = || match u32::try_from(b) {
        Ok(n) => Ok(Value::Int(if n >= 127 {
            if a < 0 { -1 } else { 0 }
        } else {
            a >> n
        })),
        Err(_) if b > 0 => Ok(Value::Int(if a < 0 { -1 } else { 0 })),
        Err(_) => Err(overflow),
    };
    match op {
        HirBinOp::Add => a.checked_add(b).map(Value::Int).ok_or(overflow),
        HirBinOp::Sub => a.checked_sub(b).map(Value::Int).ok_or(overflow),
        HirBinOp::Mul => a.checked_mul(b).map(Value::Int).ok_or(overflow),
        HirBinOp::Div => divide(false),
        HirBinOp::Mod => divide(true),
        HirBinOp::BitAnd => Ok(Value::Int(a & b)),
        HirBinOp::BitOr => Ok(Value::Int(a | b)),
        HirBinOp::BitXor => Ok(Value::Int(a ^ b)),
        HirBinOp::Shl => shift_left(),
        HirBinOp::Shr => shift_right(),
        HirBinOp::Eq | HirBinOp::StrictEq => Ok(Value::Bool(a == b)),
        HirBinOp::NotEq | HirBinOp::StrictNotEq => Ok(Value::Bool(a != b)),
        HirBinOp::Lt => Ok(Value::Bool(a < b)),
        HirBinOp::Gt => Ok(Value::Bool(a > b)),
        HirBinOp::LtEq => Ok(Value::Bool(a <= b)),
        HirBinOp::GtEq => Ok(Value::Bool(a >= b)),
        _ => Err(Fault::at(ISSUE_NOT_CONSTANT, span)),
    }
}

/// Fold floating arithmetic and ordered comparisons; equality and remainder
/// are not implemented in this domain. `fit` rejects non-finite numeric results.
fn float_binary(op: HirBinOp, a: f64, b: f64) -> Option<Value> {
    Some(match op {
        HirBinOp::Add => Value::Float(a + b),
        HirBinOp::Sub => Value::Float(a - b),
        HirBinOp::Mul => Value::Float(a * b),
        HirBinOp::Div => Value::Float(a / b),
        HirBinOp::Lt => Value::Bool(a < b),
        HirBinOp::Gt => Value::Bool(a > b),
        HirBinOp::LtEq => Value::Bool(a <= b),
        HirBinOp::GtEq => Value::Bool(a >= b),
        _ => return None,
    })
}

// REWRITE

/// Materialize cached scalar results without changing collection shape.
struct Rewriter<'a> {
    /// Completed evaluation states keep local path lookup independent of HIR edits.
    evaluator: Evaluator<'a>,
    /// Next module-local HIR ID; initialized above the largest visited node ID.
    next_id: u32,
}

impl Rewriter<'_> {
    /// Rewrite a scalar root or descend through an accepted collection.
    /// Returns false on evaluation failure or an already-materialized form;
    /// `Opaque` alone is not evidence that a replacement can be constructed.
    fn rewrite(&mut self, expr: &mut HirExpression, interner: &mut Interner) -> bool {
        let Ok(value) = self.evaluator.eval(expr, interner) else {
            return false;
        };
        if value != Value::Opaque {
            // `i64::MIN` has no literal form the backends accept (its
            // magnitude is above `i64::MAX`), so its expression stays.
            if is_literal_form(expr) || value == Value::Int(i128::from(i64::MIN)) {
                return false;
            }
            *expr = self.materialize(value, expr, interner);
            return true;
        }
        let mut changed = false;
        match &mut expr.kind {
            HirExpressionKind::Array(elements) => {
                for element in elements {
                    if let HirArrayElement::Expr(inner) = element {
                        changed |= self.rewrite(inner, interner);
                    }
                }
            }
            HirExpressionKind::Tuple(elements, ..) => {
                for inner in elements {
                    changed |= self.rewrite(inner, interner);
                }
            }
            HirExpressionKind::Verte {
                source, entries, ..
            } => {
                changed |= self.rewrite(source, interner);
                for field in entries.iter_mut().flatten() {
                    if let Some(value) = &mut field.value {
                        changed |= self.rewrite(value, interner);
                    }
                }
            }
            _ => {}
        }
        changed
    }

    /// Reserve an ID for a new literal child; the caller must ensure headroom.
    fn fresh_id(&mut self) -> HirId {
        let id = HirId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Keep the original outer identity/type/span, with fresh children for unary
    /// negatives (including negative zero). Integer evaluation must already have
    /// enforced the representable magnitude; conversion otherwise saturates.
    fn materialize(
        &mut self,
        value: Value,
        original: &HirExpression,
        interner: &mut Interner,
    ) -> HirExpression {
        let literal = |kind: HirLiteral, id: HirId| HirExpression {
            id,
            kind: HirExpressionKind::Literal(kind),
            ty: original.ty,
            span: original.span,
        };
        let negated = |inner: HirExpression| HirExpression {
            id: original.id,
            kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)),
            ty: original.ty,
            span: original.span,
        };
        match value {
            Value::Int(v) => {
                let magnitude = u64::try_from(v.unsigned_abs()).unwrap_or(u64::MAX);
                if v < 0 {
                    let inner = literal(HirLiteral::Int(magnitude), self.fresh_id());
                    negated(inner)
                } else {
                    literal(HirLiteral::Int(magnitude), original.id)
                }
            }
            Value::Float(v) => {
                if v.is_sign_negative() {
                    let inner = literal(HirLiteral::Float(-v), self.fresh_id());
                    negated(inner)
                } else {
                    literal(HirLiteral::Float(v), original.id)
                }
            }
            Value::Bool(b) => literal(HirLiteral::Bool(b), original.id),
            Value::Text(text) => literal(HirLiteral::String(interner.intern(&text)), original.id),
            Value::Opaque => original.clone(),
        }
    }
}

/// Whether `expr` is already the literal form a fold would produce.
fn is_literal_form(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(_) => true,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => matches!(
            inner.kind,
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::Float(_))
        ),
        _ => false,
    }
}

/// Return the largest non-companion definition ID observed by the HIR visitor.
///
/// Visits definitions bound in the module, including nested bindings, not every
/// referenced definition or the resolver's whole namespace. Companion IDs are
/// excluded because they occupy a separate identity range. Returns zero if no
/// eligible definition is visited (also a possible observed ID). The result is a
/// high-water mark, not a reserved ID; callers allocating above it must check
/// capacity and preserve the definition namespace.
pub fn max_def_id(hir: &HirModule) -> u32 {
    struct MaxDef(u32);
    impl HirVisitor for MaxDef {
        fn visit_def(&mut self, def_id: radix_hir::DefId, _name: radix_lexer::Symbol) {
            if !def_id.is_companion() {
                self.0 = self.0.max(def_id.0);
            }
        }
    }
    let mut max = MaxDef(0);
    walk_program(&mut max, hir);
    max.0
}

/// Return the largest item, expression, or statement HIR ID visited in a module.
///
/// Traverses the ordinary HIR tree, not presentation or authored-initializer
/// sidecars. Returns zero if none is visited; zero is also a valid observed ID.
/// This read-only scan does not allocate or reserve an ID. A caller using the
/// result for fresh nodes must leave headroom and keep the same module ID scope.
pub fn max_hir_id(hir: &HirModule) -> u32 {
    struct MaxId(u32);
    impl HirVisitor for MaxId {
        fn visit_item(&mut self, item: &radix_hir::HirItem) {
            self.0 = self.0.max(item.id.0);
            radix_hir::visit::walk_item(self, item);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0 = self.0.max(expr.id.0);
            walk_expr(self, expr);
        }
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            self.0 = self.0.max(stmt.id.0);
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
    let mut max = MaxId(0);
    walk_program(&mut max, hir);
    max.0
}
