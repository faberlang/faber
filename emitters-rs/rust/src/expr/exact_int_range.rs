//! Conservative integer range proof for exact integer expressions.
//!
//! Where the sibling [`exact_int`] module *emits* the exact `i128` path, this
//! module *proves* what an emitter may assume about an expression without
//! running it: the inclusive mathematical interval of its exact value, and
//! whether every intermediate value of its computation stays inside that
//! interval. A proof is the licence the exact emitter needs to compute a
//! whole expression in a native integer width (no `faber::exact` helpers, no
//! `i128` intermediate) and a narrow-store emitter needs to skip a checked
//! store whose value is proven to fit its slot.
//!
//! Soundness rules:
//! - Intervals come from the value sources alone — an integer literal, the
//!   declared slot type of a stored leaf (bare `int` is the `i64` carrier,
//!   `int<W>` its width, and a ranged cell its cell range, which every store
//!   policy enforces: trapping traps, wrapping reduces, saturating clamps),
//!   a direct tensor/list element read (tensor storage holds exactly the
//!   element type's values; list stores convert each element under its stored
//!   integer type's policy, so the element's stored interval bounds every
//!   read), a trapping integer conversion
//!   (kernel-clusters p2-d: identity-or-trap, so the source's interval
//!   intersected with the slot's range, unioned with a proved recovery value
//!   when the conversion can fail; and when the source proves nothing at
//!   all, still identity-or-trap inside the slot, so the slot alone bounds
//!   the observable result — fusion receipts perf-2026-11-04 increment 1b),
//!   an integer clamp `receiver.maximus(arg)`/`.minimus(arg)` over two proven
//!   integer operands (`[max(a.lo, b.lo), max(a.hi, b.hi)]` /
//!   `[min(a.lo, b.lo), min(a.hi, b.hi)]`), and a read of an immutable
//!   `let` local, which proves its initializer's interval (increment 1c) —
//!   a mutable local whose initializer and every recognized direct store
//!   prove, provided no other potentially mutating use or capture is
//!   present. Each write proves env-free — no local fact, above all not the
//!   local's own interval, enters a write proof — and a store whose value
//!   subtree reads its own target (a self-reference or a compound form)
//!   fails closed; its interval is the hull of those proofs, and without a
//!   type table the rule stays literal-only —
//!   and from checked interval
//!   arithmetic over them, with aliases peeled to the stored form: floor
//!   division and remainder are included over a sign-definite divisor (p2-d;
//!   a divisor that may be zero is unknown — the division traps), and a
//!   literal mask `2^k − 1` proves `[0, 2^k − 1]` for ANY operand (p3-a:
//!   two's-complement masking needs no fact about `e`). The
//!   expression's own range-rule type (`expr.ty`, the smallest width holding
//!   the result, computed with saturating arithmetic in
//!   `radix_types::numeric_range`) is never read: it types the result, not
//!   the computation, and an exact intermediate may lie outside it (ruling
//!   17a).
//! - A range-loop binder fact is scoped to the body of the walk that binds
//!   it: the endpoints are evaluated once into the `i64` carrier, the walk
//!   may go either direction, the step is positive, and the binder is
//!   immutable. Its hull covers every value the walk yields; an endpoint
//!   that proves nothing falls back to the whole carrier, and a provably
//!   empty exclusive walk installs no binder fact.
//! - Every interval step runs on `i128::checked_*`; a step that would
//!   overflow, and every shape the rules above do not cover (an effectful
//!   call, an `inf` or policy-word leaf, an operator not started here), yields
//!   `None`. `None` is `unknown`: the caller must not narrow, and must not
//!   rescue a failed sub-proof through the result — a nested overflow that
//!   cancels on paper (`(a * a) - (a * a)`) stays unknown.
//! - The intermediate fact is relative to the expression's own interval, not
//!   to the runtime cap. A cancellation proves its tiny result interval but
//!   not its intermediates, because the exact path still traps on the nested
//!   value (ruling 17a); a native-width rewrite must additionally honor that
//!   trap by keeping every intermediate inside the cap the language demands.
//!   Division and remainder never carry the intermediate fact at all: the
//!   native-tree rewrite such a fact licenses covers `+ − ×` and negation
//!   only (need 609bd925), so their proofs stop at the interval — which is
//!   the whole fact a narrow-store emitter needs to elide a provably
//!   never-taken check without moving any trap (numeric law).
//! - Every proof also carries an envelope: the hull of the operands'
//!   envelopes, its nested intermediates and its result — the interval every
//!   value the computation can produce lands in, proven even where the
//!   intermediate fact is refused (a division reports its envelope while its
//!   computation keeps the exact path). A carrier of 64 bits or less that
//!   holds the envelope lies inside the ruling-17a cap `[−2^63, 2^64 − 1]`,
//!   so computing the tree in it moves no exact-path trap; and a strictly
//!   positive divisor removes the zero and `MIN / −1` traps from the
//!   division computed in that carrier.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{self, HirVisitor};
use radix_hir::{
    DefId, HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral, HirLocal,
    HirModule, HirRangeKind, HirStatement, HirStatementKind, HirUnOp,
};
use radix_intrinsics::IntrinsicId;
use radix_lexer::Symbol;
use radix_types::{IntPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Inclusive mathematical interval of exact integer values, with `i128` ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Interval {
    pub lo: i128,
    pub hi: i128,
}

impl Interval {
    /// The interval holding exactly `value`.
    #[must_use]
    pub fn point(value: i128) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    /// Whether every value of `other` is a value of `self`.
    #[must_use]
    pub fn holds(self, other: Self) -> bool {
        self.lo <= other.lo && other.hi <= self.hi
    }

    /// `[a, b] + [c, d] = [a + c, b + d]`, or `None` beyond `i128`.
    #[must_use]
    pub fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_add(other.lo)?,
            hi: self.hi.checked_add(other.hi)?,
        })
    }

    /// `[a, b] - [c, d] = [a - d, b - c]`, or `None` beyond `i128`.
    #[must_use]
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        Some(Self {
            lo: self.lo.checked_sub(other.hi)?,
            hi: self.hi.checked_sub(other.lo)?,
        })
    }

    /// The minimum and maximum of the four corner products, or `None` when
    /// any corner leaves `i128`: the analysis itself overflows, so nothing
    /// is proven.
    #[must_use]
    pub fn checked_mul(self, other: Self) -> Option<Self> {
        let corners = [
            self.lo.checked_mul(other.lo)?,
            self.lo.checked_mul(other.hi)?,
            self.hi.checked_mul(other.lo)?,
            self.hi.checked_mul(other.hi)?,
        ];
        Some(Self {
            lo: corners.into_iter().min()?,
            hi: corners.into_iter().max()?,
        })
    }

    /// `-[a, b] = [-b, -a]`, or `None` beyond `i128`.
    #[must_use]
    pub fn checked_neg(self) -> Option<Self> {
        Some(Self {
            lo: self.hi.checked_neg()?,
            hi: self.lo.checked_neg()?,
        })
    }
}

/// The hull `[min(a.lo, b.lo), max(a.hi, b.hi)]` of two intervals: the
/// smallest interval holding both.
fn hull(a: Interval, b: Interval) -> Interval {
    Interval {
        lo: a.lo.min(b.lo),
        hi: a.hi.max(b.hi),
    }
}

/// A conservative proof about an expression's exact integer value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RangeProof {
    /// The inclusive interval of the expression's exact mathematical value.
    pub interval: Interval,
    /// Every value the computation produces — each operand's result and every
    /// nested intermediate — lies inside `interval`. Any integer width that
    /// holds `interval` then computes the whole expression exactly, with no
    /// wider intermediate: the arithmetic fact a narrow-store emitter needs.
    /// It is not, by itself, a licence to change where the language traps
    /// (ruling 17a's cap applies to intermediates in its own right).
    pub intermediates_in_interval: bool,
    /// The value envelope: the hull of the operands' envelopes, the nested
    /// intermediates and this result — the interval every value the
    /// computation can produce lands in, whether or not the narrower
    /// intermediate fact holds. A native carrier chosen for it (one of 64
    /// bits or less) stays inside the ruling-17a cap, and over a strictly
    /// positive divisor it computes the division with no trap moved.
    pub envelope: Option<Interval>,
}

/// The proof for a leaf whose value and intermediates are the value itself.
fn proven(interval: Interval) -> RangeProof {
    RangeProof {
        interval,
        intermediates_in_interval: true,
        envelope: Some(interval),
    }
}

/// Immutable initializers and mutable-local hulls over every proven store.
///
/// A `let` is write-once; a mutable hull covers its initializer and every
/// recognized direct store, with all other potentially mutating uses
/// rejected. `DefId`s are unique per binding.
///
/// PERF: the map owns cloned initializers rather than borrowing from the
/// module. The shared structural walker is the one exhaustive descent through
/// every function, closure, loop and branch body, but its hooks are
/// lifetime-erased and cannot hand out module-lifetime references; cloning
/// the source-size initializer trees once per codegen is far cheaper than
/// duplicating that walker.
///
/// EDGE: the mutable rule is type-optional. With a type table, the
/// initializer and every store value prove through [`prove`] — env-free, so
/// no local fact (including the candidate's own interval, and a store whose
/// value subtree reads its own target is refused outright) enters a write
/// proof. Without one, the rule stays literal-only. A local whose slot is a
/// value-changing word (`wrapping` reduces, `saturating` clamps at the
/// declaration store, ruling 17b) stores a value its initializer never had;
/// read-through refuses those slots at the read site (where the type table is
/// always at hand), so the collector alone cannot make a fact unsound.
#[derive(Default)]
pub(crate) struct LocalInits {
    inits: FxHashMap<DefId, HirExpression>,
    literal_mut: FxHashMap<DefId, Interval>,
}

impl LocalInits {
    /// Collect immutable initializers and mutable-local hulls, walking all
    /// function, method, closure and loop bodies through the shared visitor.
    /// `types` decides the mutable rule: present, initializer and store
    /// values prove env-free; absent, the rule stays literal-only.
    #[must_use]
    pub(crate) fn collect(module: &HirModule, types: Option<&TypeTable>) -> Self {
        let mut collector = LocalInitCollector {
            inits: FxHashMap::default(),
            literal_mut: FxHashMap::default(),
            types,
        };
        visit::walk_program(&mut collector, module);
        let mut stores = LiteralMutStores {
            intervals: collector.literal_mut,
            refused: FxHashSet::default(),
            unsafe_context: false,
            types,
        };
        visit::walk_program(&mut stores, module);
        stores
            .intervals
            .retain(|def, _| !stores.refused.contains(def));
        Self {
            inits: collector.inits,
            literal_mut: stores.intervals,
        }
    }

    /// The initializer of the immutable local `def`, when it is one.
    fn get(&self, def: DefId) -> Option<&HirExpression> {
        self.inits.get(&def)
    }
}

/// The interval a range walk can bind: `s ‥ e` yields values strictly between
/// the two endpoints going either way, and `s ..= e` yields them up to the
/// endpoint. Each endpoint is clamped to the `i64` walk carrier first. A step
/// only skips values inside the hull (`k <= 0` traps before the body), so the
/// hull is sound for every positive stride and every run-time direction.
pub(super) fn range_binder_hull(
    start: Interval,
    end: Interval,
    kind: HirRangeKind,
) -> Option<Interval> {
    let (carrier_lo, carrier_hi) = NumericWidth::I64.integer_range()?;
    let clamp = |interval: Interval| Interval {
        lo: interval.lo.clamp(carrier_lo, carrier_hi),
        hi: interval.hi.clamp(carrier_lo, carrier_hi),
    };
    let (start, end) = (clamp(start), clamp(end));
    // Equal, fixed endpoints yield no values in either direction.
    if kind == HirRangeKind::Exclusive && start.lo == start.hi && start == end {
        return None;
    }
    let (lo, hi) = match kind {
        HirRangeKind::Exclusive => (
            start.lo.min(end.lo.checked_add(1)?),
            start.hi.max(end.hi.checked_sub(1)?),
        ),
        HirRangeKind::Inclusive => (start.lo.min(end.lo), start.hi.max(end.hi)),
    };
    (lo <= hi).then_some(Interval { lo, hi })
}

/// The collector behind [`LocalInits`]: records each immutable local's
/// initializer, then keeps walking so the initializer's own nested locals are
/// facts too.
struct LocalInitCollector<'a> {
    inits: FxHashMap<DefId, HirExpression>,
    literal_mut: FxHashMap<DefId, Interval>,
    types: Option<&'a TypeTable>,
}

impl LocalInitCollector<'_> {
    /// The interval a mutable candidate's initializer proves, env-free: a
    /// read of another local proves only its stored slot, so no local fact
    /// enters the proof. Without a type table the literal-only rule stays.
    fn candidate_interval(&self, init: &HirExpression) -> Option<Interval> {
        match self.types {
            Some(types) => prove(init, types).map(|proof| proof.interval),
            None => literal_interval(init),
        }
    }
}

impl HirVisitor for LocalInitCollector<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        // WHY `runtime_provided` is excluded: its statement-level initializer
        // is a placeholder for runtime/entry effects, not the stored value.
        if !local.mutable
            && !local.runtime_provided
            && let Some(init) = &local.init
        {
            self.inits.insert(local.def_id, init.clone());
        }
        if local.mutable
            && !local.runtime_provided
            && !local.is_await
            && let Some(init) = &local.init
            && let Some(value) = self.candidate_interval(init)
        {
            self.literal_mut.insert(local.def_id, value);
        }
        visit::walk_local(self, local);
    }
}

/// The interval a pure integer literal (or its negation) proves, independent
/// of every local fact: the mutable-local rule without a type table.
fn literal_interval(expr: &HirExpression) -> Option<Interval> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            Some(Interval::point(i128::from(*value)))
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => literal_interval(inner)?.checked_neg(),
        _ => None,
    }
}

/// Anything except a plain assignment, or a pure numeric read, is treated as
/// a potential escape or unrecognised write. This deliberately refuses paths
/// inside calls, closures, complex places, and control-flow expressions.
struct LiteralMutStores<'a> {
    intervals: FxHashMap<DefId, Interval>,
    refused: FxHashSet<DefId>,
    unsafe_context: bool,
    types: Option<&'a TypeTable>,
}

impl LiteralMutStores<'_> {
    /// The interval a direct store's value proves, env-free: a read of
    /// another local proves only its stored slot, so no local fact enters a
    /// write proof. Without a type table the literal-only rule stays.
    fn store_interval(&self, value: &HirExpression) -> Option<Interval> {
        match self.types {
            Some(types) => prove(value, types).map(|proof| proof.interval),
            None => literal_interval(value),
        }
    }
}

/// Whether any path inside `value` reads `def` (as a value or a nested
/// assignment target): the per-target own-read refuse behind the write-proof
/// rule. An env-free proof of a `Path` reads its stored slot, so without this
/// scan a self-referential or compound store would prove against the
/// candidate's own slot instead of failing closed.
fn reads_def(value: &HirExpression, def: DefId) -> bool {
    struct PathScan {
        def: DefId,
        found: bool,
    }
    impl HirVisitor for PathScan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(path) = &expr.kind {
                self.found |= *path == self.def;
                return;
            }
            visit::walk_expr(self, expr);
        }
    }
    let mut scan = PathScan { def, found: false };
    scan.visit_expr(value);
    scan.found
}

impl HirVisitor for LiteralMutStores<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        let previous = self.unsafe_context;
        if matches!(stmt.kind, HirStatementKind::IncDec(_)) {
            self.unsafe_context = true;
        }
        visit::walk_stmt(self, stmt);
        self.unsafe_context = previous;
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def) = &expr.kind {
            if self.unsafe_context {
                self.refused.insert(*def);
            }
            return;
        }
        if let HirExpressionKind::Assign(target, value) = &expr.kind
            && let HirExpressionKind::Path(def) = &target.kind
        {
            if self.unsafe_context {
                self.refused.insert(*def);
            } else if self.intervals.contains_key(def) {
                // The write proves against the facts available without the
                // local's own interval: a value subtree that reads the target
                // itself fails closed before any proof runs.
                let proven = if reads_def(value, *def) {
                    None
                } else {
                    self.store_interval(value)
                };
                match proven {
                    Some(interval) => {
                        if let Some(current) = self.intervals.get_mut(def) {
                            *current = hull(*current, interval);
                        }
                    }
                    None => {
                        self.refused.insert(*def);
                    }
                }
            }
            self.visit_expr(value);
            return;
        }
        let previous = self.unsafe_context;
        if !matches!(
            expr.kind,
            HirExpressionKind::Literal(_)
                | HirExpressionKind::Binary(..)
                | HirExpressionKind::Unary(..)
                | HirExpressionKind::Conversion {
                    implicit: Some(_),
                    route: None,
                    recovery: None,
                    ..
                }
        ) {
            self.unsafe_context = true;
        }
        visit::walk_expr(self, expr);
        self.unsafe_context = previous;
    }
}

/// Resolution facts a proof may consult beyond the type table (fusion
/// receipts perf-2026-11-04, increments 1a and 1c): the interned stem behind
/// a method symbol, the initializers of the module's immutable locals, and
/// the scoped binder hulls of the range walks whose bodies are being emitted.
/// The env-free entry points stay available; without an env exactly the
/// env-needing shapes — clamps, local read-through, loop binders — stay
/// unknown, which is the fail-closed rule, never an unsound fact.
///
/// The name lifetime is separate because the interner outlives the env
/// borrow (a trait-object reference is invariant in its lifetimes, so one
/// shared lifetime would force the shortest one on both facts).
pub(super) struct ProveEnv<'a, 'name: 'a> {
    /// The interned method stem behind a call symbol (`maximus`), in the
    /// emitter's role: the interner behind `codegen.resolve_symbol`.
    pub method_name: &'a dyn Fn(Symbol) -> &'name str,
    /// Local initializers and mutable literal hulls of the module being emitted.
    pub local_inits: &'a LocalInits,
    /// Binder intervals scoped to the range loop currently being emitted: the
    /// values its walk can yield, keyed by the binder `DefId`.
    pub loop_binders: &'a [(DefId, Interval)],
}

/// The conservative proof of `expr`'s exact integer value, or `None` when the
/// analysis does not cover it: an unsupported or effectful leaf, an operator
/// not started in this unit, or an interval step that overflows `i128`
/// checked arithmetic. `None` means `unknown`, never zero or a guess.
pub(super) fn prove(expr: &HirExpression, types: &TypeTable) -> Option<RangeProof> {
    prove_at(None, expr, types, 0)
}

/// [`prove`] with the emitter's resolution facts: recognizes integer clamps
/// and reads immutable locals through their initializers, which the env-free
/// entry cannot.
pub(super) fn prove_with(
    env: Option<&ProveEnv<'_, '_>>,
    expr: &HirExpression,
    types: &TypeTable,
) -> Option<RangeProof> {
    prove_at(env, expr, types, 0)
}

/// How many immutable-local initializers a proof reads through before the
/// analysis fails closed; a malformed (cyclic) chain proves nothing (the
/// [`ALIAS_PEEL_DEPTH`] pattern).
const LOCAL_READ_DEPTH: usize = 64;

/// The recursive body of [`prove`]: `depth` counts only local read-through
/// peels, so an arbitrarily deep operator tree stays provable while a cyclic
/// `let` chain still fails closed.
fn prove_at(
    env: Option<&ProveEnv<'_, '_>>,
    expr: &HirExpression,
    types: &TypeTable,
    depth: usize,
) -> Option<RangeProof> {
    match &expr.kind {
        // A literal is its own exact value; an unsigned magnitude carries it.
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            Some(proven(Interval::point(i128::from(*value))))
        }
        // A stored leaf reads a slot whose policy already bounds every value;
        // an immutable local read additionally proves its initializer's
        // interval (increment 1c), when the env carries it and the slot is a
        // trapping integer slot — the declaration store is identity-or-trap
        // there (ruling 17b), so a surviving read observes the initializer's
        // own value. A value-changing word slot stores a reduced or clamped
        // value the initializer never had and keeps the slot-typed proof.
        HirExpressionKind::Path(def) => {
            if let Some(env) = env
                && let Some(slot) = trapping_slot_interval(expr.ty?, types)
                && let Some((_, binder)) = env
                    .loop_binders
                    .iter()
                    .rev()
                    .find(|(binder_def, _)| binder_def == def)
            {
                // A range binder is immutable for the walk and was evaluated
                // once into the i64 carrier; the hull already covers either
                // direction and every positive step. Intersect with the slot
                // because a narrow binder stores into its own range.
                let interval = Interval {
                    lo: binder.lo.max(slot.lo),
                    hi: binder.hi.min(slot.hi),
                };
                if interval.lo > interval.hi {
                    return None;
                }
                return Some(proven(interval));
            }
            if let Some(env) = env
                && trapping_slot_interval(expr.ty?, types).is_some()
                && let Some(interval) = env.local_inits.literal_mut.get(def)
            {
                return Some(proven(*interval));
            }
            if let Some(env) = env
                && depth < LOCAL_READ_DEPTH
                && trapping_slot_interval(expr.ty?, types).is_some()
                && let Some(init) = env.local_inits.get(*def)
                && let Some(inner) = prove_at(Some(env), init, types, depth + 1)
            {
                // WHY the read is a leaf: the initializer's own intermediates
                // were computed at the `let`, not at this later read, so they
                // are not intermediates of the read — the keystone that lets
                // `l + 1` (l ∈ [0, 31]) carry the native-intermediate fact
                // and compute natively instead of through `faber::exact`.
                return Some(RangeProof {
                    interval: inner.interval,
                    intermediates_in_interval: true,
                    // The initializer's own intermediates belong to the `let`,
                    // so the read's envelope is its interval alone.
                    envelope: Some(inner.interval),
                });
            }
            Some(proven(stored_leaf_interval(expr.ty, types)?))
        }
        // A direct tensor or list element read holds a value admitted by
        // the element's stored type: tensor storage holds exactly its element
        // type, and list writes apply that type's store policy. An out-of-range
        // index faults before any value exists; it bounds nothing here.
        HirExpressionKind::Index(object, _) => {
            Some(proven(indexed_element_interval(object, expr.ty, types)?))
        }
        // A trapping integer conversion — an explicit `↦ i32`, or the
        // implicit store node itself, which shares this HIR shape: without
        // recovery, the value lands unchanged or the conversion traps; with
        // recovery, the fallback also bounds returned values
        // (kernel-clusters p2-d: the initialize kernel stores
        // `(17*i + 3) % 256 ↦ i32`, whose [0, 255] survives the conversion).
        // A routed conversion, an inline-range target and every
        // value-changing target (words reduce or clamp) stay unknown.
        HirExpressionKind::Conversion {
            route: None,
            target: HirConversionTarget::Type(target),
            source,
            recovery,
            ..
        } => prove_conversion(env, source, *target, recovery.as_deref(), types, depth),
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => prove_neg_at(env, operand, types, depth),
        HirExpressionKind::Binary(op, lhs, rhs) => {
            prove_binary_at(env, *op, lhs, rhs, types, depth)
        }
        // An integer clamp `receiver.maximus(arg)` / `.minimus(arg)` over two
        // proven integer operands; every other call shape stays unknown.
        HirExpressionKind::MethodCall(..) => {
            env.and_then(|env| prove_clamp(env, expr, types, depth))
        }
        // Calls and every other shape are not started in this unit: unknown.
        _ => None,
    }
}

/// The proof of an integer clamp `receiver.maximus(arg)` /
/// `receiver.minimus(arg)` — the Latin registry stems (`Numeric` rows in the
/// intrinsic registry) — over two proven integer operands: `max` lifts both
/// ends to `[max(a.lo, b.lo), max(a.hi, b.hi)]`, `min` drops both to
/// `[min(a.lo, b.lo), min(a.hi, b.hi)]`, and the `i128` ends cannot overflow.
/// Both operands must prove on their own, which is also the integer gate: a
/// float leaf proves nothing, and Faber float min/max is the IEEE 754-2019
/// extremum ruling (NaN propagation, `ieee_extremum_body`) that this interval
/// model does not describe. Both operands' values are intermediates of the
/// clamp, so the native-tree fact needs the clamped interval to hold both
/// operands' intervals and their own intermediates.
fn prove_clamp(
    env: &ProveEnv<'_, '_>,
    expr: &HirExpression,
    types: &TypeTable,
    depth: usize,
) -> Option<RangeProof> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return None;
    };
    if args.len() != 1 || args[0].spread {
        return None;
    }
    let is_max = match IntrinsicId::from_canonical_key((env.method_name)(*method)) {
        Some(IntrinsicId::Maximum) => true,
        Some(IntrinsicId::Minimum) => false,
        _ => return None,
    };
    let left = prove_at(Some(env), receiver, types, depth)?;
    let right = prove_at(Some(env), &args[0].expr, types, depth)?;
    let interval = if is_max {
        Interval {
            lo: left.interval.lo.max(right.interval.lo),
            hi: left.interval.hi.max(right.interval.hi),
        }
    } else {
        Interval {
            lo: left.interval.lo.min(right.interval.lo),
            hi: left.interval.hi.min(right.interval.hi),
        }
    };
    Some(RangeProof {
        interval,
        intermediates_in_interval: left.intermediates_in_interval
            && right.intermediates_in_interval
            && interval.holds(left.interval)
            && interval.holds(right.interval),
        envelope: left
            .envelope
            .zip(right.envelope)
            .map(|(left_envelope, right_envelope)| {
                hull(hull(left_envelope, right_envelope), interval)
            }),
    })
}

/// The proof of `-operand` with the emitter's resolution facts, for the
/// emitters that see a unary node as operator and operand.
pub(super) fn prove_neg_with(
    env: Option<&ProveEnv<'_, '_>>,
    operand: &HirExpression,
    types: &TypeTable,
) -> Option<RangeProof> {
    prove_neg_at(env, operand, types, 0)
}

fn prove_neg_at(
    env: Option<&ProveEnv<'_, '_>>,
    operand: &HirExpression,
    types: &TypeTable,
    depth: usize,
) -> Option<RangeProof> {
    let inner = prove_at(env, operand, types, depth)?;
    let interval = inner.interval.checked_neg()?;
    // The operand's own values are intermediates of `-operand` too:
    // they survive only when the operand's interval fits its own
    // negation (`-x` over `x` in `0..255` computes `255`, which no
    // width holding only `[-255, 0]` holds).
    Some(RangeProof {
        interval,
        intermediates_in_interval: inner.intermediates_in_interval
            && interval.holds(inner.interval),
        envelope: inner.envelope.map(|operand| hull(operand, interval)),
    })
}

/// The proof of `lhs op rhs` with the emitter's resolution facts, for the
/// emitters that see a binary node as operator and operands.
pub(super) fn prove_binary_with(
    env: Option<&ProveEnv<'_, '_>>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> Option<RangeProof> {
    prove_binary_at(env, op, lhs, rhs, types, 0)
}

fn prove_binary_at(
    env: Option<&ProveEnv<'_, '_>>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
    depth: usize,
) -> Option<RangeProof> {
    if !matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::BitAnd
    ) {
        // Shifts and the remaining bitwise operators are not started in this
        // unit: unknown.
        return None;
    }
    // The mask arm runs before the operand proofs: `e & (2^k − 1)` needs no
    // fact about `e` (kernel-clusters p3-a), and a mask that is not one
    // below a power of two is unknown.
    if matches!(op, HirBinOp::BitAnd) {
        return prove_masked(env, lhs, rhs, types, depth);
    }
    let left = prove_at(env, lhs, types, depth)?;
    let right = prove_at(env, rhs, types, depth)?;
    let interval = match op {
        HirBinOp::Add => left.interval.checked_add(right.interval)?,
        HirBinOp::Sub => left.interval.checked_sub(right.interval)?,
        HirBinOp::Div => floor_div_interval(left.interval, right.interval)?,
        HirBinOp::Mod => floor_rem_interval(left.interval, right.interval)?,
        // The guard above refused every other operator, so the multiplicative
        // member is all that remains.
        _ => left.interval.checked_mul(right.interval)?,
    };
    // Both operands' values (and, through their own proofs, their nested
    // intermediates) count only when this interval holds them — except that
    // a division or remainder never carries the native-intermediate fact:
    // the native-tree rewrite it would license covers `+ − ×` and negation
    // only (need 609bd925), so even the degenerate shapes whose arithmetic
    // would contain every intermediate (`x / 1`) refuse it. The interval is
    // the whole fact here — it makes a fitting store's check free while the
    // computation keeps the exact path and its traps wherever the language
    // puts them (numeric law: a proof may make a check free, never move
    // where the language traps). The one exception is the additive shift,
    // whose intermediates stay inside the carrier instead of the interval.
    let shift_keeps = additive_shift_keeps_intermediate_fact(op, left.interval, right.interval);
    let intermediates_in_interval = !matches!(op, HirBinOp::Div | HirBinOp::Mod)
        && left.intermediates_in_interval
        && right.intermediates_in_interval
        && (interval.holds(left.interval) || shift_keeps)
        && interval.holds(right.interval);
    let envelope = left
        .envelope
        .zip(right.envelope)
        .map(|(left_envelope, right_envelope)| hull(hull(left_envelope, right_envelope), interval));
    // A division or remainder envelopes only over a strictly positive
    // divisor: then its native computation has no zero and no `MIN / −1`
    // trap to move. A negative divisor keeps the `MIN / −1` trap; a
    // zero-containing one never proves at all.
    let envelope = if matches!(op, HirBinOp::Div | HirBinOp::Mod) && right.interval.lo <= 0 {
        None
    } else {
        envelope
    };
    Some(RangeProof {
        interval,
        intermediates_in_interval,
        envelope,
    })
}

/// PERF: whether `x + c` keeps the native-intermediate fact although the
/// result interval does not contain `x`'s values (fusion receipts
/// perf-2026-11-04, increment 1: the `l + 1` index step over a clamped
/// local). Sound because `c` is a non-negative point and `x`'s interval is
/// non-negative: the result interval is non-negative too, so every width
/// [`native_width`] admits for it is unsigned (a signed candidate only
/// survives when no unsigned one holds, and then none holds at all), and an
/// unsigned width holding `[lo + c, hi + c]` also holds every operand value
/// `[lo, hi]` — above the carrier floor by `lo ≽ 0`, below its ceiling by
/// `hi ≼ hi + c` — and the point `c` itself. Subtraction keeps the plain
/// containment rule: `x − c` admits `c` at the carrier's edge
/// (`c = 2^15` over an i16-shaped interval) with no such argument.
fn additive_shift_keeps_intermediate_fact(op: HirBinOp, left: Interval, right: Interval) -> bool {
    matches!(op, HirBinOp::Add) && right.lo == right.hi && right.lo >= 0 && left.lo >= 0
}

/// The proof of a trapping integer conversion `source ↦ target`
/// (kernel-clusters p2-d): identity-or-failure, so the successful interval is
/// the source's intersected with the target slot's range. If present, a
/// recovery value is another possible result whenever the source may be out
/// of range. An empty successful interval traps without recovery; with
/// recovery, the fallback can still produce a value. The fallback's proof is
/// its exact expression interval, never its range-rule type.
///
/// When the source proves nothing at all, the conversion still bounds its
/// observable result by the slot alone (fusion receipts perf-2026-11-04,
/// increment 1b): identity-or-trap means every surviving value lies in the
/// slot, so without recovery the interval is the slot and with recovery it is
/// the slot unioned with the fallback's interval — a float→integer `↦ i32
/// via floor ⊥ 0` then proves instead of staying unknown. No native-tree
/// fact is claimed on that path: the source's own values are unbounded
/// intermediates of the conversion.
fn prove_conversion(
    env: Option<&ProveEnv<'_, '_>>,
    source: &HirExpression,
    target: TypeId,
    recovery: Option<&HirExpression>,
    types: &TypeTable,
    depth: usize,
) -> Option<RangeProof> {
    let slot = trapping_slot_interval(target, types)?;
    if let Some(inner) = prove_at(env, source, types, depth) {
        // The recovery is unreachable when every source value fits, so an
        // unsupported fallback must not throw away this useful proof.
        if slot.holds(inner.interval) {
            return Some(inner);
        }
        let success = Interval {
            lo: inner.interval.lo.max(slot.lo),
            hi: inner.interval.hi.min(slot.hi),
        };
        let success = (success.lo <= success.hi).then_some(success);
        let Some(recovery) = recovery else {
            let interval = success?;
            // Without recovery, the source's own values count only when the
            // possibly-cut interval still holds them, exactly like a
            // negation's operand.
            return Some(RangeProof {
                interval,
                intermediates_in_interval: inner.intermediates_in_interval
                    && interval.holds(inner.interval),
                envelope: inner.envelope.map(|operand| hull(operand, interval)),
            });
        };
        let fallback = prove_at(env, recovery, types, depth)?;
        let interval = success.map_or(fallback.interval, |success| Interval {
            lo: success.lo.min(fallback.interval.lo),
            hi: success.hi.max(fallback.interval.hi),
        });
        // The native-tree fact is valid only when every source and fallback
        // value, along with their nested computations, stays in the union.
        return Some(RangeProof {
            interval,
            intermediates_in_interval: inner.intermediates_in_interval
                && interval.holds(inner.interval)
                && fallback.intermediates_in_interval
                && interval.holds(fallback.interval),
            envelope: inner.envelope.zip(fallback.envelope).map(
                |(inner_envelope, fallback_envelope)| {
                    hull(hull(inner_envelope, fallback_envelope), interval)
                },
            ),
        });
    }
    let interval = match recovery {
        None => slot,
        Some(fallback) => {
            let fallback = prove_at(env, fallback, types, depth)?;
            Interval {
                lo: slot.lo.min(fallback.interval.lo),
                hi: slot.hi.max(fallback.interval.hi),
            }
        }
    };
    Some(RangeProof {
        interval,
        intermediates_in_interval: false,
        // The source proves nothing, so its values are unbounded
        // intermediates: no envelope bounds them.
        envelope: None,
    })
}

/// The exact interval of Faber's floor division `a / b` over both operand
/// intervals (`faber::exact::div`: quotients floor toward −∞), or `None`
/// when the divisor may be zero or a corner leaves `i128`. The divisor must
/// be sign-definite — an interval containing zero, a fortiori one spanning
/// both signs, may divide by zero; the division traps, and its quotient
/// interval is not worth computing. Over a sign-definite divisor the
/// extremes are corner values: `floor(a/b)` is monotone in `a` (rising for
/// a positive divisor, falling for a negative one) and, at that extreme
/// `a`, monotone in `b` with the direction fixed by `a`'s sign — so the
/// minimum and maximum over the operand box are among the four corners
/// (kernel-clusters p2-d).
fn floor_div_interval(dividend: Interval, divisor: Interval) -> Option<Interval> {
    // Fail closed unless the divisor excludes zero on one side.
    if divisor.lo <= 0 && divisor.hi >= 0 {
        return None;
    }
    let corners = [
        floor_div(dividend.lo, divisor.lo)?,
        floor_div(dividend.lo, divisor.hi)?,
        floor_div(dividend.hi, divisor.lo)?,
        floor_div(dividend.hi, divisor.hi)?,
    ];
    Some(Interval {
        lo: corners.into_iter().min()?,
        hi: corners.into_iter().max()?,
    })
}

/// `floor(a / b)` on `i128`, the runtime helper `faber::exact::div`'s own
/// rule: the truncating quotient corrected down one when a nonzero
/// remainder survives with opposite signs. `None` when the division itself
/// overflows `i128` (`MIN / −1`): the analysis refuses rather than wrap.
fn floor_div(a: i128, b: i128) -> Option<i128> {
    let quotient = a.checked_div(b)?;
    let remainder = a.checked_rem(b)?;
    if remainder != 0 && ((a < 0) != (b < 0)) {
        quotient.checked_sub(1)
    } else {
        Some(quotient)
    }
}

/// The conservative interval of Faber's floor remainder `a % b`
/// (`a − b·floor(a/b)`, the divisor's sign — `faber::exact::rem`): over a
/// positive divisor `[b1, b2]` every remainder lies in `[0, b2 − 1]`, over a
/// negative one in `[b1 + 1, 0]` (`b1` carries the largest magnitude) — the
/// division algorithm's bound, valid for every dividend. Corners cannot
/// bound a remainder: the sawtooth resets inside any dividend interval
/// (over `[−2, 2] % 3` the corners give `[1, 2]` while `0 % 3 = 0`), so the
/// sign-definite magnitude bound is the sound one. `None` on the same
/// zero-containing-divisor refusal as [`floor_div_interval`], and on the
/// artificial `i128` edges of the bound itself.
fn floor_rem_interval(_dividend: Interval, divisor: Interval) -> Option<Interval> {
    if divisor.lo <= 0 && divisor.hi >= 0 {
        return None;
    }
    if divisor.hi < 0 {
        Some(Interval {
            lo: divisor.lo.checked_add(1)?,
            hi: 0,
        })
    } else {
        Some(Interval {
            lo: 0,
            hi: divisor.hi.checked_sub(1)?,
        })
    }
}

/// The proof of `e & mask` over a literal mask `2^k − 1` (kernel-clusters
/// p3-a): two's-complement masking keeps the low k bits of any integer, so
/// the value lies in `[0, 2^k − 1]` whatever `e` is — an unknown operand is
/// fine, the interval needs no fact about it (Cranelift has a `% 2^k` peephole
/// at `crates/radix-mir-clif/src/lower/arith.rs:1059-1067`; the Rust emitter
/// has none, and HIR lowering maps `&` 1:1). A mask that
/// is not one below a power of two, or a non-literal mask, is unknown. The
/// intermediate fact still needs `e`'s own proof contained: `e`'s values are
/// intermediates of the masking.
fn prove_masked(
    env: Option<&ProveEnv<'_, '_>>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
    depth: usize,
) -> Option<RangeProof> {
    let mask = power_of_two_mask(rhs)?;
    let interval = Interval { lo: 0, hi: mask };
    let left = prove_at(env, lhs, types, depth);
    let intermediates_in_interval = left
        .as_ref()
        .is_some_and(|left| left.intermediates_in_interval && interval.holds(left.interval));
    // The envelope needs the masked operand's envelope: without it, only the
    // masked result bounds the computation's values.
    let envelope = left
        .and_then(|left| left.envelope)
        .map(|operand| hull(operand, interval));
    Some(RangeProof {
        interval,
        intermediates_in_interval,
        envelope,
    })
}

/// The literal mask `2^k − 1` (k ≽ 0, so `0` qualifies as `2^0 − 1`), or
/// `None` for any other right operand: a non-literal, or a literal whose
/// successor is not a power of two.
fn power_of_two_mask(rhs: &HirExpression) -> Option<i128> {
    let HirExpressionKind::Literal(HirLiteral::Int(n)) = &rhs.kind else {
        return None;
    };
    // `is_power_of_two` lives on the unsigned types; the successor of a
    // `u64` literal mask never leaves `u128`.
    let successor = u128::from(*n) + 1;
    successor.is_power_of_two().then_some(i128::from(*n))
}

/// The smallest candidate width holding `interval`: unsigned widths lead for
/// a non-negative interval, signed widths otherwise; `None` when none holds.
fn smallest_width(interval: Interval) -> Option<NumericWidth> {
    let (lo, hi) = (interval.lo, interval.hi);
    let holds = |width: NumericWidth| {
        width
            .integer_range()
            .is_some_and(|(min, max)| lo >= min && hi <= max)
    };
    let candidates: &[NumericWidth] = if lo >= 0 {
        &[
            NumericWidth::U8,
            NumericWidth::U16,
            NumericWidth::U32,
            NumericWidth::U64,
            NumericWidth::I8,
            NumericWidth::I16,
            NumericWidth::I32,
            NumericWidth::I64,
        ]
    } else {
        &[
            NumericWidth::I8,
            NumericWidth::I16,
            NumericWidth::I32,
            NumericWidth::I64,
        ]
    };
    candidates.iter().copied().find(|width| holds(*width))
}

/// The bounded width that computes a proven tree natively: every intermediate
/// must stay inside the interval (so no Rust operation can overflow the
/// carrier, in debug or release), and one Rust integer width must hold the
/// whole interval. Unsigned widths lead for non-negative intervals, matching
/// the range rule's `smallest_width`; `None` keeps the exact `i128` path.
pub(super) fn native_width(proof: &RangeProof) -> Option<NumericWidth> {
    if !proof.intermediates_in_interval {
        return None;
    }
    smallest_width(proof.interval)
}

/// The native carrier a proof licenses with its envelope: [`native_width`]
/// when the intermediate fact holds, otherwise the smallest width holding the
/// envelope — every value the computation produces lands in it, and a carrier
/// of 64 bits or less stays inside the ruling-17a cap `[−2^63, 2^64 − 1]`,
/// so no exact-path trap moves; over a strictly positive divisor the
/// envelope-carried division also loses its zero and `MIN / −1` traps.
pub(super) fn native_carrier(proof: &RangeProof) -> Option<NumericWidth> {
    native_width(proof).or_else(|| smallest_width(proof.envelope?))
}

/// How deep an alias chain peels before the analysis fails closed; a
/// malformed (cyclic) chain proves nothing.
const ALIAS_PEEL_DEPTH: usize = 64;

/// Peel `ty` through alias chains — and `ref` chains too when `through_refs`
/// (tensor objects arrive as `ref` parameters; stored leaves and conversion
/// slots refuse a `ref`, conservatively) — down to the first underlying type,
/// or `None` when the chain outlives [`ALIAS_PEEL_DEPTH`] (cyclic, so it
/// proves nothing).
fn peel_aliases(types: &TypeTable, ty: TypeId, through_refs: bool) -> Option<TypeId> {
    let mut resolved = ty;
    for _ in 0..ALIAS_PEEL_DEPTH {
        match types.get(resolved) {
            Type::Alias(_, inner) => resolved = *inner,
            Type::Ref(_, inner) if through_refs => resolved = *inner,
            _ => return Some(resolved),
        }
    }
    None
}

/// The stored interval a direct tensor/list read can observe: the object's
/// type peels through its access marker, aliases and refs to a tensor or list
/// element, and then the element resolves like a stored leaf. `None` for
/// vectors, matrices, maps, and every non-integer element: unknown, never
/// guessed. The rank and shape never matter here, only the element's stored
/// interval does.
fn indexed_element_interval(
    object: &HirExpression,
    result_ty: Option<TypeId>,
    types: &TypeTable,
) -> Option<Interval> {
    // The indexed expression itself must be an integer value (not an
    // optional read), and its declared result type must hold every possible
    // stored element value. Otherwise its value may be transformed or absent.
    let result = stored_leaf_interval(result_ty, types)?;
    let (_, payload) = types.peel_access_marker(object.ty?);
    let resolved = peel_aliases(types, payload, true)?;
    let element = match types.get(resolved) {
        Type::Tensor(element, _)
        | Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => *element,
        _ => return None,
    };
    let stored = stored_leaf_interval(Some(element), types)?;
    result.holds(stored).then_some(stored)
}

/// The interval of a stored integer leaf's declared slot: bare `int` (the
/// `i64` carrier), a sized integer `int<W>`, a ranged cell under any policy
/// (a store into the cell traps, reduces or clamps into the cell's range, so
/// a read never sees anything else), or an alias over any of these. `None`
/// for every other type — `inf`, policy words and non-integers are unknown
/// leaves in this unit.
pub(super) fn stored_leaf_interval(ty: Option<TypeId>, types: &TypeTable) -> Option<Interval> {
    let (_, ty) = types.peel_access_marker(ty?);
    stored_shape_interval(peel_aliases(types, ty, false)?, types)
}

/// The stored interval of one peeled type shape; the caller peeled aliases.
fn stored_shape_interval(ty: TypeId, types: &TypeTable) -> Option<Interval> {
    let (lo, hi) = match types.get(ty) {
        // Bare `int`/`signed` store through `i64`; `unsigned` through `u64`.
        Type::Primitive(Primitive::Int | Primitive::Signed) => NumericWidth::I64.integer_range()?,
        Type::Primitive(Primitive::Unsigned) => NumericWidth::U64.integer_range()?,
        Type::SizedNumeric(Primitive::Int, width) => {
            // `inf` is an integer width with no range to prove (ruling 32).
            if width.is_unbounded() {
                return None;
            }
            width.integer_range()?
        }
        Type::RangedInt {
            policy: _,
            width: _,
            lo,
            hi,
        } => (*lo, *hi),
        _ => return None,
    };
    if lo > hi {
        // A malformed cell proves nothing: fail closed.
        return None;
    }
    Some(Interval { lo, hi })
}

/// The interval a trapping integer conversion or store leaves observable:
/// bare `int` (the `i64` carrier's cap), a sized `int<W>`, or a `trapping`
/// ranged cell — the value lands unchanged or the conversion traps, so the
/// slot's range is the bound (kernel-clusters p2-d). A ranged cell under a
/// value-changing policy (wrapping reduces, saturating clamps), every word
/// shape, `inf` and every non-integer shape are unknown here.
pub(super) fn trapping_slot_interval(ty: TypeId, types: &TypeTable) -> Option<Interval> {
    let (_, ty) = types.peel_access_marker(ty);
    let resolved = peel_aliases(types, ty, false)?;
    match types.get(resolved) {
        // The ranged cell is decided before the plain shapes: its policy
        // decides whether the value survives the conversion at all.
        Type::RangedInt {
            policy: IntPolicy::Trapping,
            lo,
            hi,
            ..
        } => (*lo <= *hi).then_some(Interval { lo: *lo, hi: *hi }),
        Type::RangedInt { .. } | Type::WitnessRangedInt { .. } => None,
        _ => stored_shape_interval(resolved, types),
    }
}

#[cfg(test)]
#[path = "exact_int_range_test.rs"]
mod exact_int_range_test;
