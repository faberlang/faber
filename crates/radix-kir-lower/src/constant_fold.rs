//! Fold compile-time constants and contract float multiplies into fused
//! multiply-adds in a lowered KIR program.
//!
//! The recipes state bounds, trip counts and addresses with arithmetic over
//! extents and literals even when every leaf is a literal — a GEMV fold runs
//! over `ceil(round_down(K, 4) / 4)` blocks and starts its tail at
//! `(K / 4) * 4` for a literal `K` — and the unrolled copies of a vectorized
//! lane body each bind the same scalar constant. A printer then evaluates the
//! arithmetic at run time (`div.u32`, or a `shr`/`and`/`setp`/`selp`
//! ceiling division) and materializes one constant per copy. This pass runs
//! over every class program after lowering (`profile::lower_kernel`) and:
//!
//! * folds integer-literal arithmetic, comparisons, selects, negation, not,
//!   in-range integer conversions and literal [`Size`] expressions (launch
//!   shapes, loop steps, fold and scan domains, scratch and array lengths).
//!   Float expressions stay untouched: a kernel rounds floats at its declared
//!   width per operation (operator ruling 2026-11-21), and folding in `f64`
//!   would state a rounding the kernel never made;
//! * contracts `(a * b) + c` into [`Expr::Fma`] through single-use copy
//!   chains, only on a [`Determinism::Bounded`] program — the default tier
//!   permits one-rounding fusion, and `--deterministic` forbids it (its
//!   printers disable backend contraction, so only an explicit `Fma` fuses
//!   there);
//! * binds each distinct constant once per dominance scope, rewriting the
//!   later copies' uses to the first binding.
//!
//! Everything here preserves values exactly. Integer folds are checked
//! `i128` arithmetic whose result must still fit the operand type, division
//! and remainder follow the language's floored law and stay unfolded at a
//! zero divisor (no compile-time panic), and a `Select` whose dropped arm
//! reads memory or still holds exact `+`/`-`/`*` stays a `Select`: a printer
//! evaluates both arms, so dropping one would skip a load fault or a signed
//! overflow check.

use radix_kir::ir::{ArithOp, CompareOp, Constant, MathFn, StorePolicy, UnaryOp};
use radix_kir::param::Param;
use radix_kir::program::{Determinism, PrivateArray, Scratch, SharedArray, StageWork};
use radix_kir::scan::ScanOrder;
use radix_kir::semantics::integer_range;
use radix_kir::size::Size;
use radix_kir::types::{AccessWidth, ElemType, Type};
use radix_kir::{Block, Expr, Kernel, Program, ScalarType, Stmt, VarId};
use std::collections::{HashMap, HashSet};

/// Fold what the program already states in constants, contract float
/// multiplies when its determinism allows it, and hoist constant bindings.
pub fn optimize(program: &mut Program) {
    let contract = program.determinism == Determinism::Bounded;
    for scratch in &mut program.scratch {
        fold_size(&mut scratch.len);
    }
    let scratch = &program.scratch;
    for stage in &mut program.stages {
        for size in stage
            .launch
            .workgroup
            .iter_mut()
            .chain(stage.launch.grid.iter_mut())
        {
            fold_size(size);
        }
        if let StageWork::Kernel(kernel) = &mut stage.work {
            fold_kernel(kernel, scratch, contract);
        }
    }
}

fn fold_kernel(kernel: &mut Kernel, scratch: &[Scratch], contract: bool) {
    for SharedArray { len, .. } in kernel.shared.iter_mut() {
        fold_size(len);
    }
    for PrivateArray { len, .. } in kernel.private.iter_mut() {
        fold_size(len);
    }
    for stmt in kernel.body.iter_mut() {
        map_stmt(stmt, &mut fold_expr, Some(fold_size));
    }
    if contract {
        let counts = count_var_reads(&mut kernel.body);
        let ctx = TypeContext {
            params: &kernel.params,
            shared: &kernel.shared,
            private: &kernel.private,
            scratch,
        };
        contract_block(
            &mut kernel.body,
            &counts,
            &HashMap::new(),
            &mut HashMap::new(),
            false,
            Some(ctx),
        );
    }
    hoist_block_constants(&mut kernel.body);
}

/// Fold the literal subtrees of a size expression, keeping the original when
/// checked arithmetic refuses (a later validator names the overflow).
fn fold_size(size: &mut Size) {
    if let Ok(folded) = size.fold() {
        *size = folded;
    }
}

// ---------------------------------------------------------------------------
// Constant folding
// ---------------------------------------------------------------------------

/// Fold one expression bottom-up.
fn fold_expr(expr: &mut Expr) {
    map_children(expr, &mut fold_expr);
    fold_node(expr);
}

fn fold_node(expr: &mut Expr) {
    match expr {
        Expr::Arith(op, a, b) => {
            if let Some(folded) = fold_arith(*op, a, b) {
                *expr = folded;
            }
        }
        Expr::Compare(op, a, b) => {
            if let Some(folded) = fold_compare(*op, a, b) {
                *expr = folded;
            }
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            if let Expr::Const(Constant::Bool(flag)) = cond.as_ref() {
                let (keep, dropped) = if *flag {
                    (then.as_ref(), otherwise.as_ref())
                } else {
                    (otherwise.as_ref(), then.as_ref())
                };
                // EDGE: a printer evaluates both arms, so the untaken arm may
                // be dropped only when doing so cannot skip a fault.
                if safe_to_skip(dropped) {
                    *expr = keep.clone();
                }
            }
        }
        Expr::Unary(op, value) => {
            if let Some(folded) = fold_unary(*op, value) {
                *expr = folded;
            }
        }
        Expr::Convert {
            value, to, policy, ..
        } => {
            if let Some(folded) = fold_convert(value, *to, *policy) {
                *expr = folded;
            }
        }
        _ => {}
    }
}

/// Whether a printer may skip `expr` without changing faults.
///
/// Loads fault on a wild address. Exact `+`, `-` and `*` that the folder
/// could not reduce to an in-range literal stay checked sites: a dynamic
/// `i64` add, a nested one, or a constant that leaves its type. Bitwise
/// operations and literals that already folded do not.
fn safe_to_skip(expr: &Expr) -> bool {
    !expr.reads_memory() && !holds_exact_arith(expr)
}

fn holds_exact_arith(expr: &Expr) -> bool {
    match expr {
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul, _, _) => true,
        other => other
            .children()
            .iter()
            .any(|child| holds_exact_arith(child)),
    }
}

/// Fold one arithmetic node over literal operands of one integer type.
///
/// Shifts and the modular ring word stay unfolded: their exact semantics
/// (a negative count, a count of 64 or more) live in the printer's typed
/// lowering, and `i128` value arithmetic does not carry them.
fn fold_arith(op: ArithOp, a: &Expr, b: &Expr) -> Option<Expr> {
    if let (
        Expr::Const(Constant::Int {
            ty, value: left, ..
        }),
        Expr::Const(Constant::Int {
            ty: right_ty,
            value: right,
            ..
        }),
    ) = (a, b)
    {
        if ty != right_ty {
            return None;
        }
        let value = match op {
            ArithOp::Add => left.checked_add(*right)?,
            ArithOp::Sub => left.checked_sub(*right)?,
            ArithOp::Mul => left.checked_mul(*right)?,
            // The language's integer `/` floors and `%` takes the divisor's
            // sign; a zero divisor stays as written (no compile-time panic).
            ArithOp::Div if *right != 0 => floor_div(*left, *right)?,
            ArithOp::Rem if *right != 0 => {
                let quotient = floor_div(*left, *right)?;
                left.checked_sub(quotient.checked_mul(*right)?)?
            }
            ArithOp::BitAnd => left & right,
            ArithOp::BitOr => left | right,
            ArithOp::BitXor => left ^ right,
            _ => return None,
        };
        return int_const(*ty, value);
    }
    if let (Expr::Const(Constant::Bool(left)), Expr::Const(Constant::Bool(right))) = (a, b) {
        let value = match op {
            ArithOp::And => *left && *right,
            ArithOp::Or => *left || *right,
            _ => return None,
        };
        return Some(Expr::Const(Constant::Bool(value)));
    }
    None
}

/// Fold one comparison over literal operands. The constants carry their
/// mathematical values, so the compare needs no signedness or width.
fn fold_compare(op: CompareOp, a: &Expr, b: &Expr) -> Option<Expr> {
    let holds = match (a, b) {
        (
            Expr::Const(Constant::Int { value: left, .. }),
            Expr::Const(Constant::Int { value: right, .. }),
        ) => match op {
            CompareOp::Eq => left == right,
            CompareOp::Ne => left != right,
            CompareOp::Lt => left < right,
            CompareOp::Le => left <= right,
            CompareOp::Gt => left > right,
            CompareOp::Ge => left >= right,
        },
        (Expr::Const(Constant::Bool(left)), Expr::Const(Constant::Bool(right))) => match op {
            CompareOp::Eq => left == right,
            CompareOp::Ne => left != right,
            _ => return None,
        },
        _ => return None,
    };
    Some(Expr::Const(Constant::Bool(holds)))
}

fn fold_unary(op: UnaryOp, value: &Expr) -> Option<Expr> {
    match (op, value) {
        (UnaryOp::Not, Expr::Const(Constant::Bool(flag))) => {
            Some(Expr::Const(Constant::Bool(!flag)))
        }
        (UnaryOp::Neg, Expr::Const(Constant::Float { ty, value })) => {
            Some(Expr::Const(Constant::Float {
                ty: *ty,
                value: -value,
            }))
        }
        (UnaryOp::Neg, Expr::Const(Constant::Int { ty, value })) => {
            int_const(*ty, value.checked_neg()?)
        }
        _ => None,
    }
}

/// An integer literal converts to itself when the destination holds it:
/// every unbounded policy stores an in-range value unchanged. A ranged one
/// may clamp or refuse inside the width, so it stays as written.
fn fold_convert(value: &Expr, to: ScalarType, policy: StorePolicy) -> Option<Expr> {
    let Expr::Const(Constant::Int { value: literal, .. }) = value else {
        return None;
    };
    if matches!(policy, StorePolicy::Ranged { .. }) {
        return None;
    }
    int_const(to, *literal)
}

/// A literal of `ty`, or nothing when `value` leaves the type's range: the
/// folded program must state the same value the unfolded one would store.
fn int_const(ty: ScalarType, value: i128) -> Option<Expr> {
    let (low, high) = integer_range(ty)?;
    (low..=high)
        .contains(&value)
        .then_some(Expr::Const(Constant::Int { ty, value }))
}

/// The language's floored integer division.
fn floor_div(left: i128, right: i128) -> Option<i128> {
    let quotient = left.checked_div(right)?;
    let remainder = left.checked_rem(right)?;
    if remainder != 0 && ((remainder < 0) != (right < 0)) {
        quotient.checked_sub(1)
    } else {
        Some(quotient)
    }
}

// ---------------------------------------------------------------------------
// FMA contraction
// ---------------------------------------------------------------------------

/// What a binding in this block holds, for contraction's chain walk.
#[derive(Clone)]
enum Def {
    /// `let v = w`: a rename contraction sees through.
    Copy(VarId),
    /// `let v = a * b`: the multiply contraction looks for.
    ///
    /// `observed` is how many assigns to each operand variable had already
    /// happened when this multiply was bound. Moving the product is sound
    /// only while those counts still match: a later assign would make the
    /// cloned `Var` read a different value. `written_after` says an operand is
    /// assigned later in this block, including inside a loop body: a fused op
    /// inside a loop would then read that write on its next iteration, even
    /// though the add and the multiply sat in one straight pass.
    Mul {
        multiplier: Expr,
        multiplicand: Expr,
        observed: Vec<(VarId, u32)>,
        written_after: bool,
    },
    /// Anything else; only its inferred result type matters.
    Other,
}

/// Proven result type domain of a KIR expression for FMA contraction.
///
/// Only `ScalarFloat(F32 | F64)` is eligible for scalar `Arith(Mul)` +
/// `Arith(Add)` -> `Expr::Fma` contraction; `NonFloat` records a proven
/// non-float result (integers, booleans, raw bits, decimals, storage floats,
/// records, or non-float vectors) so mismatches never fall back to an unknown
/// operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InferredType {
    ScalarFloat(ScalarType),
    FloatVector(ScalarType),
    NonFloat,
}

impl InferredType {
    fn from_type(ty: &Type) -> Self {
        match ty {
            Type::Scalar(ty @ (ScalarType::F32 | ScalarType::F64)) => Self::ScalarFloat(*ty),
            Type::Vector {
                elem: elem @ (ScalarType::F32 | ScalarType::F64),
                ..
            } => Self::FloatVector(*elem),
            _ => Self::NonFloat,
        }
    }

    fn from_scalar(ty: ScalarType) -> Self {
        match ty {
            ScalarType::F32 | ScalarType::F64 => Self::ScalarFloat(ty),
            _ => Self::NonFloat,
        }
    }

    /// Widen a storage element type the way `Expr::Load` does (`f16` and `bf16`
    /// widen to `f32`).
    fn from_loaded(ty: &Type, width: AccessWidth) -> Self {
        let widened = match ty {
            Type::Scalar(ScalarType::F16 | ScalarType::Bf16) => Type::Scalar(ScalarType::F32),
            Type::Vector {
                elem: ScalarType::F16 | ScalarType::Bf16,
                width,
            } => Type::Vector {
                elem: ScalarType::F32,
                width: *width,
            },
            other => other.clone(),
        };
        match (widened, width) {
            (ty, AccessWidth::W1) => Self::from_type(&ty),
            (
                Type::Scalar(elem @ (ScalarType::F32 | ScalarType::F64)),
                AccessWidth::W2 | AccessWidth::W4,
            ) => Self::FloatVector(elem),
            _ => Self::NonFloat,
        }
    }
}

/// Kernel and program storage declarations used to resolve parameter, field,
/// and memory-load result types without inspecting address or predicate
/// subexpressions.
#[derive(Clone, Copy)]
struct TypeContext<'a> {
    params: &'a [Param],
    shared: &'a [SharedArray],
    private: &'a [PrivateArray],
    scratch: &'a [Scratch],
}

impl<'a> TypeContext<'a> {
    fn scalar_type(self, name: &str) -> Option<InferredType> {
        self.params.iter().find_map(|param| {
            if let Param::Scalar {
                name: param_name,
                ty,
            } = param
                && param_name == name
            {
                Some(InferredType::from_type(ty))
            } else {
                None
            }
        })
    }

    fn field_type(self, param: &str, field: &str) -> Option<InferredType> {
        self.params.iter().find_map(|entry| {
            if let Param::Scalar {
                name,
                ty: Type::Record(record),
            } = entry
                && name == param
            {
                record
                    .fields
                    .iter()
                    .find(|item| item.name == field)
                    .map(|item| InferredType::from_type(&item.ty))
            } else {
                None
            }
        })
    }

    fn place_loaded_type(
        self,
        place: &radix_kir::Place,
        width: AccessWidth,
    ) -> Option<InferredType> {
        let storage_ty = match place {
            radix_kir::Place::Buffer { param, .. } => self.params.iter().find_map(|entry| {
                if let Param::Buffer { name, elem, .. } = entry
                    && name == param
                {
                    match elem {
                        ElemType::Value(ty) => Some(Ok(ty)),
                        ElemType::Packed(_) => Some(Err(InferredType::NonFloat)),
                    }
                } else {
                    None
                }
            })?,
            radix_kir::Place::Shared { array, .. } => self
                .shared
                .iter()
                .find(|entry| entry.name == *array)
                .map(|entry| Ok(&entry.elem))?,
            radix_kir::Place::Private { array, .. } => self
                .private
                .iter()
                .find(|entry| entry.name == *array)
                .map(|entry| Ok(&entry.elem))?,
            radix_kir::Place::Scratch { name, .. } => self
                .scratch
                .iter()
                .find(|entry| entry.name == *name)
                .map(|entry| Ok(&entry.elem))?,
        };
        match storage_ty {
            Ok(ty) => Some(InferredType::from_loaded(ty, width)),
            Err(non_float) => Some(non_float),
        }
    }
}

/// The variable reads and the writes of a body, counted before any rewrite.
#[derive(Default)]
struct Counts {
    reads: HashMap<VarId, usize>,
    assigns: HashMap<VarId, usize>,
}

/// A known binding: what it holds, its proven result type domain, and whether
/// the chain may consume it.
#[derive(Clone)]
struct Tracked {
    def: Def,
    ty: Option<InferredType>,
    /// One write and one read: consuming the binding into a chain loses no
    /// read. A multiply-read binding (the shared `2.0` of four lane copies)
    /// stays known for type evidence but is never consumed.
    consumable: bool,
}

/// Contract `(a * b) + c` into `Fma` through single-use copies, everywhere in
/// `block`. `counts` are the whole-body read and assign counts from before
/// any contraction ran; `outer` holds the bindings of the enclosing block,
/// whose statements dominate this one.
///
/// A `let` is always a known binding. A mutable `var` records its declared
/// type, and a single `assign` in the body becomes consumable when its value
/// has the same scalar float precision as the declaration. A multiply-assigned
/// local stays opaque for consumption, so no accumulator ever resolves, and a
/// multiply-read one stays known for type evidence but is never consumed.
///
/// Only expressions whose result type is proven to be a compute float (`f32`
/// or `f64`) contract: type-changing nodes (`Select` predicates, `Convert`,
/// `Bitcast`, `Compare`, `Load` indices, and broadcast/shuffle lanes) never
/// leak float evidence into non-float results.
fn contract_block(
    block: &mut Block,
    counts: &Counts,
    outer: &HashMap<VarId, Tracked>,
    seen: &mut HashMap<VarId, u32>,
    in_loop: bool,
    ctx: Option<TypeContext<'_>>,
) {
    let mut defs: HashMap<VarId, Tracked> = outer.clone();
    let mut dropped = HashSet::new();
    let later_assigns: Vec<HashMap<VarId, u32>> = (0..block.len())
        .map(|index| assign_counts(&block[index + 1..]))
        .collect();
    for (index, stmt) in block.iter_mut().enumerate() {
        let later = &later_assigns[index];
        match stmt {
            Stmt::Var { var, ty } => {
                defs.insert(
                    *var,
                    Tracked {
                        def: Def::Other,
                        ty: Some(InferredType::from_type(ty)),
                        consumable: false,
                    },
                );
            }
            Stmt::Let { var, value } => {
                contract_let(*var, value, &defs, ctx, &mut dropped, seen, in_loop);
                let ty = expr_type(value, &defs, ctx, 0);
                defs.insert(
                    *var,
                    Tracked {
                        def: def_of(value, seen, later),
                        ty,
                        consumable: counts.reads.get(var).copied() == Some(1),
                    },
                );
            }
            Stmt::Assign { var, value } => {
                // A second assign would make the binding ambiguous. The
                // operand snapshot is the value before this write.
                if counts.assigns.get(var).copied() == Some(1) {
                    let declared_ty = defs.get(var).and_then(|tracked| tracked.ty);
                    let value_ty = expr_type(value, &defs, ctx, 0);
                    let ty = declared_ty.or(value_ty);
                    let same_precision_float = matches!(
                        (declared_ty, value_ty),
                        (
                            Some(InferredType::ScalarFloat(decl)),
                            Some(InferredType::ScalarFloat(val)),
                        ) if decl == val
                    ) || (declared_ty.is_none()
                        && matches!(value_ty, Some(InferredType::ScalarFloat(_))));
                    let def = if same_precision_float {
                        def_of(value, seen, later)
                    } else {
                        Def::Other
                    };
                    let consumable =
                        same_precision_float && counts.reads.get(var).copied() == Some(1);
                    defs.insert(
                        *var,
                        Tracked {
                            def,
                            ty,
                            consumable,
                        },
                    );
                }
                *seen.entry(*var).or_default() += 1;
            }
            Stmt::Fold(fold) => {
                defs.insert(
                    fold.result,
                    Tracked {
                        def: Def::Other,
                        ty: Some(InferredType::from_scalar(fold.ty)),
                        consumable: false,
                    },
                );
            }
            Stmt::Atomic {
                target,
                result: Some(var),
                ..
            } => {
                defs.insert(
                    *var,
                    Tracked {
                        def: Def::Other,
                        ty: ctx.and_then(|c| c.place_loaded_type(target, AccessWidth::W1)),
                        consumable: false,
                    },
                );
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                let mut then_seen = seen.clone();
                contract_block(then_block, counts, &defs, &mut then_seen, in_loop, ctx);
                let mut else_seen = seen.clone();
                contract_block(else_block, counts, &defs, &mut else_seen, in_loop, ctx);
                *seen = merge_seen(then_seen, &else_seen);
            }
            Stmt::For { var, body, .. } => {
                let mut inner = defs.clone();
                inner.insert(
                    *var,
                    Tracked {
                        def: Def::Other,
                        ty: Some(InferredType::NonFloat),
                        consumable: false,
                    },
                );
                contract_loop_body(body, counts, &inner, seen, ctx);
            }
            Stmt::Loop { body } => contract_loop_body(body, counts, &defs, seen, ctx),
            _ => {}
        }
    }
    // A consumed binding's one read was its link in the chain, so dropping it
    // loses no read.
    block.retain(|stmt| match stmt {
        Stmt::Let { var, .. } | Stmt::Assign { var, .. } => !dropped.contains(var),
        _ => true,
    });
}

fn def_of(value: &Expr, seen: &HashMap<VarId, u32>, later: &HashMap<VarId, u32>) -> Def {
    match value {
        Expr::Var(source) => Def::Copy(*source),
        Expr::Arith(ArithOp::Mul, multiplier, multiplicand) => {
            let multiplier = multiplier.as_ref().clone();
            let multiplicand = multiplicand.as_ref().clone();
            let observed = operand_writes(&multiplier, &multiplicand, seen);
            let written_after = observed
                .iter()
                .any(|(var, _)| later.get(var).copied().unwrap_or(0) > 0);
            Def::Mul {
                multiplier,
                multiplicand,
                observed,
                written_after,
            }
        }
        _ => Def::Other,
    }
}

/// Assigns in `block`, including both arms of a branch and the body of a loop.
fn assign_counts(block: &[Stmt]) -> HashMap<VarId, u32> {
    let mut counts = HashMap::new();
    for stmt in block {
        assigns_touching(stmt, &mut counts);
    }
    counts
}

fn assigns_touching(stmt: &Stmt, into: &mut HashMap<VarId, u32>) {
    match stmt {
        Stmt::Assign { var, .. } => *into.entry(*var).or_default() += 1,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            for stmt in then_block.iter().chain(else_block.iter()) {
                assigns_touching(stmt, into);
            }
        }
        Stmt::For { body, .. } | Stmt::Loop { body } => {
            for stmt in body {
                assigns_touching(stmt, into);
            }
        }
        _ => {}
    }
}

/// Walk a loop body with the loop flag set, then record the body's writes in
/// the enclosing counts: the body may have stored into an operand of a
/// multiply bound before the loop.
fn contract_loop_body(
    body: &mut Block,
    counts: &Counts,
    outer: &HashMap<VarId, Tracked>,
    seen: &mut HashMap<VarId, u32>,
    ctx: Option<TypeContext<'_>>,
) {
    let mut inner = seen.clone();
    contract_block(body, counts, outer, &mut inner, true, ctx);
    for (var, count) in assign_counts(body) {
        *seen.entry(var).or_default() += count;
    }
}

/// May-write counts after the two arms. Each map already includes the counts
/// from before the branch.
fn merge_seen(
    mut then_seen: HashMap<VarId, u32>,
    else_seen: &HashMap<VarId, u32>,
) -> HashMap<VarId, u32> {
    for (var, count) in else_seen {
        let entry = then_seen.entry(*var).or_default();
        if *count > *entry {
            *entry = *count;
        }
    }
    then_seen
}

/// Variables a moved multiply would re-read, with the assign count observed
/// at the multiply. A memory read is not listed: it is refused separately,
/// because a later store can change it without assigning a variable.
fn operand_writes(
    multiplier: &Expr,
    multiplicand: &Expr,
    seen: &HashMap<VarId, u32>,
) -> Vec<(VarId, u32)> {
    let mut vars = Vec::new();
    collect_vars(multiplier, &mut vars);
    collect_vars(multiplicand, &mut vars);
    vars.sort();
    vars.dedup();
    vars.into_iter()
        .map(|var| (var, seen.get(&var).copied().unwrap_or(0)))
        .collect()
}

fn collect_vars(expr: &Expr, vars: &mut Vec<VarId>) {
    if let Expr::Var(var) = expr {
        vars.push(*var);
    }
    for child in expr.children() {
        collect_vars(child, vars);
    }
}

/// Combine two operand types that must agree in valid KIR (`Select` arms,
/// `Pack` lanes, `Dot` vectors, or `Fma` addends).
fn combine_matching(
    left: Option<InferredType>,
    right: Option<InferredType>,
) -> Option<InferredType> {
    match (left, right) {
        (Some(a), Some(b)) if a == b => Some(a),
        (Some(_), Some(_)) => Some(InferredType::NonFloat),
        (Some(ty), None) | (None, Some(ty)) => Some(ty),
        (None, None) => None,
    }
}

/// Combine two operand types of a scalar arithmetic node (`Add`, `Sub`, `Mul`,
/// `Div`), which in valid KIR accepts only matching scalar floats or integers.
fn combine_scalar_arith(
    left: Option<InferredType>,
    right: Option<InferredType>,
) -> Option<InferredType> {
    match combine_matching(left, right) {
        Some(InferredType::ScalarFloat(ty)) => Some(InferredType::ScalarFloat(ty)),
        Some(InferredType::FloatVector(_) | InferredType::NonFloat) => Some(InferredType::NonFloat),
        None => None,
    }
}

/// Infer the result type domain of `expr` using only type-preserving KIR rules.
///
/// Predicates (`Select.cond`), memory addresses (`Load.from`), lane indices
/// (`SubgroupBroadcast`/`SubgroupShuffle`), and conversion/bitcast inputs never
/// contribute to the result type.
fn expr_type(
    expr: &Expr,
    defs: &HashMap<VarId, Tracked>,
    ctx: Option<TypeContext<'_>>,
    depth: u8,
) -> Option<InferredType> {
    if depth > 64 {
        return None;
    }
    match expr {
        Expr::Const(Constant::Float { ty, .. }) => Some(InferredType::from_scalar(*ty)),
        Expr::Const(Constant::Int { .. } | Constant::Bool(_)) => Some(InferredType::NonFloat),
        Expr::Var(var) => defs.get(var).and_then(|tracked| tracked.ty),
        Expr::ScalarOf(name) => ctx.and_then(|c| c.scalar_type(name)),
        Expr::FieldOf { param, field } => ctx.and_then(|c| c.field_type(param, field)),
        Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_)
        | Expr::Compare(..)
        | Expr::PackedLoad { .. }
        | Expr::IntDot { .. }
        | Expr::FloatToBits { .. }
        | Expr::MulHi(..)
        | Expr::Word { .. }
        | Expr::Overflows { .. }
        | Expr::Decimal { .. } => Some(InferredType::NonFloat),
        Expr::FloatFromBits { .. } => Some(InferredType::ScalarFloat(ScalarType::F32)),
        Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => Some(InferredType::from_scalar(*to)),
        Expr::Load { from, width, .. } => ctx.and_then(|c| c.place_loaded_type(from, *width)),
        Expr::Unary(UnaryOp::Neg, operand) => expr_type(operand, defs, ctx, depth + 1),
        Expr::Unary(UnaryOp::Not | UnaryOp::BitNot, _) => Some(InferredType::NonFloat),
        Expr::Arith(ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div, left, right) => {
            combine_scalar_arith(
                expr_type(left, defs, ctx, depth + 1),
                expr_type(right, defs, ctx, depth + 1),
            )
        }
        Expr::Arith(
            ArithOp::Rem
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor
            | ArithOp::Shl
            | ArithOp::Shr
            | ArithOp::And
            | ArithOp::Or
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul
            | ArithOp::WrapShl,
            _,
            _,
        ) => Some(InferredType::NonFloat),
        Expr::Select {
            then, otherwise, ..
        } => combine_matching(
            expr_type(then, defs, ctx, depth + 1),
            expr_type(otherwise, defs, ctx, depth + 1),
        ),
        Expr::Fma(a, b, c) => {
            let a_ty = expr_type(a, defs, ctx, depth + 1);
            let b_ty = expr_type(b, defs, ctx, depth + 1);
            let c_ty = expr_type(c, defs, ctx, depth + 1);
            let bc_ty = combine_matching(b_ty, c_ty);
            match (a_ty, bc_ty) {
                (Some(InferredType::ScalarFloat(a_f)), Some(InferredType::ScalarFloat(bc_f)))
                    if a_f == bc_f =>
                {
                    Some(InferredType::ScalarFloat(bc_f))
                }
                (
                    Some(InferredType::ScalarFloat(a_f) | InferredType::FloatVector(a_f)),
                    Some(InferredType::FloatVector(bc_f)),
                ) if a_f == bc_f => Some(InferredType::FloatVector(bc_f)),
                (
                    None,
                    Some(ty @ (InferredType::ScalarFloat(_) | InferredType::FloatVector(_))),
                ) => Some(ty),
                (Some(InferredType::NonFloat), _)
                | (_, Some(InferredType::NonFloat))
                | (Some(_), Some(_)) => Some(InferredType::NonFloat),
                (_, None) => None,
            }
        }
        Expr::Math { func, args } => {
            let arg_ty = args
                .first()
                .and_then(|arg| expr_type(arg, defs, ctx, depth + 1));
            match (*func, arg_ty) {
                (MathFn::SinCos, Some(InferredType::ScalarFloat(elem))) => {
                    Some(InferredType::FloatVector(elem))
                }
                (MathFn::SinCos, Some(_)) => Some(InferredType::NonFloat),
                (MathFn::SinCos, None) => None,
                (_, Some(InferredType::ScalarFloat(elem))) => Some(InferredType::ScalarFloat(elem)),
                (_, Some(_)) => Some(InferredType::NonFloat),
                (_, None) => None,
            }
        }
        Expr::Extract { vector, .. } => match expr_type(vector, defs, ctx, depth + 1) {
            Some(InferredType::FloatVector(elem)) => Some(InferredType::ScalarFloat(elem)),
            Some(InferredType::ScalarFloat(_) | InferredType::NonFloat) => {
                Some(InferredType::NonFloat)
            }
            None => None,
        },
        Expr::Pack { lanes } => {
            let lane_ty = lanes.iter().fold(None, |acc, lane| {
                combine_matching(acc, expr_type(lane, defs, ctx, depth + 1))
            });
            match lane_ty {
                Some(InferredType::ScalarFloat(elem)) => Some(InferredType::FloatVector(elem)),
                Some(_) => Some(InferredType::NonFloat),
                None => None,
            }
        }
        Expr::Dot { a, b, .. } => match combine_matching(
            expr_type(a, defs, ctx, depth + 1),
            expr_type(b, defs, ctx, depth + 1),
        ) {
            Some(InferredType::FloatVector(elem)) => Some(InferredType::ScalarFloat(elem)),
            Some(_) => Some(InferredType::NonFloat),
            None => None,
        },
        Expr::SubgroupBroadcast { value, .. }
        | Expr::WorkgroupBroadcast { value }
        | Expr::SubgroupShuffle { value, .. } => expr_type(value, defs, ctx, depth + 1),
    }
}

/// Contract one `let v = l + r` when it has a proven scalar float result type
/// and one side resolves to a matching single-use `a * b`. `defs` holds the
/// bindings seen so far, so every resolved link is earlier than this statement
/// by construction.
fn contract_let(
    var: VarId,
    value: &mut Expr,
    defs: &HashMap<VarId, Tracked>,
    ctx: Option<TypeContext<'_>>,
    dropped: &mut HashSet<VarId>,
    seen: &HashMap<VarId, u32>,
    in_loop: bool,
) {
    let Expr::Arith(ArithOp::Add, left, right) = value else {
        return;
    };
    let (left_expr, right_expr) = (left.as_ref().clone(), right.as_ref().clone());
    let Some(InferredType::ScalarFloat(add_float)) = combine_scalar_arith(
        expr_type(&left_expr, defs, ctx, 0),
        expr_type(&right_expr, defs, ctx, 0),
    ) else {
        return;
    };
    let sides = [(&left_expr, &right_expr), (&right_expr, &left_expr)];
    for (side, other) in sides {
        if let Some((multiplier, multiplicand, chain)) =
            resolve_multiply(side, add_float, var, defs, ctx, dropped, seen, in_loop)
        {
            *value = Expr::Fma(
                Box::new(multiplier),
                Box::new(multiplicand),
                Box::new(other.clone()),
            );
            dropped.extend(chain);
            return;
        }
    }
}

/// Resolve one addend to the float multiply it names, inline or through
/// single-use copies, requiring proven scalar float precision `expected_float`
/// on both paths. Returns the multiply's operands and the copy chain it
/// consumed.
fn resolve_multiply(
    side: &Expr,
    expected_float: ScalarType,
    add_var: VarId,
    defs: &HashMap<VarId, Tracked>,
    ctx: Option<TypeContext<'_>>,
    dropped: &HashSet<VarId>,
    seen: &HashMap<VarId, u32>,
    in_loop: bool,
) -> Option<(Expr, Expr, Vec<VarId>)> {
    let mut chain = Vec::new();
    let mut current = side.clone();
    // EDGE: a valid body binds each variable once, so the chain cannot cycle;
    // the bound keeps a malformed hand-built program from looping.
    for _ in 0..32 {
        if let Expr::Arith(ArithOp::Mul, multiplier, multiplicand) = &current {
            if expr_type(&current, defs, ctx, 0) != Some(InferredType::ScalarFloat(expected_float))
            {
                return None;
            }
            let multiplier = multiplier.as_ref().clone();
            let multiplicand = multiplicand.as_ref().clone();
            return Some((multiplier, multiplicand, chain));
        }
        let Expr::Var(var) = &current else {
            return None;
        };
        if *var == add_var || dropped.contains(var) || chain.contains(var) {
            return None;
        }
        // The chain consumes the binding: its one read must be this chain's
        // link, and a multiply-read or multiply-assigned binding is never
        // consumed.
        let tracked = defs.get(var)?.clone();
        if !tracked.consumable || tracked.ty != Some(InferredType::ScalarFloat(expected_float)) {
            return None;
        }
        match tracked.def {
            Def::Mul {
                multiplier,
                multiplicand,
                observed,
                written_after,
            } => {
                // The operands were captured at the multiply. A mutable
                // variable written since then, a store that can change a
                // cloned load, or a write later in a loop this add sits in
                // (which the next iteration would read) would make the fused
                // op see a different value.
                if (in_loop && written_after)
                    || multiplier.reads_memory()
                    || multiplicand.reads_memory()
                    || observed
                        .iter()
                        .any(|(operand, count)| seen.get(operand).copied().unwrap_or(0) != *count)
                {
                    return None;
                }
                // The multiply's binding itself fed the chain's last link, so
                // it is consumed too.
                chain.push(*var);
                return Some((multiplier, multiplicand, chain));
            }
            Def::Copy(source) => {
                chain.push(*var);
                current = Expr::Var(source);
            }
            Def::Other => return None,
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Constant hoisting
// ---------------------------------------------------------------------------

/// One constant as a hash key: a float by its bits, so `0.0` and `-0.0`
/// (different values) and different NaN payloads stay distinct.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum ConstKey {
    Bool(bool),
    Int { ty: ScalarType, value: i128 },
    Float { ty: ScalarType, bits: u64 },
}

impl ConstKey {
    fn of(constant: &Constant) -> Self {
        match *constant {
            Constant::Bool(value) => Self::Bool(value),
            Constant::Int { ty, value } => Self::Int { ty, value },
            Constant::Float { ty, value } => Self::Float {
                ty,
                bits: value.to_bits(),
            },
        }
    }
}

/// Bind each distinct constant once per dominance scope.
///
/// Unrolling writes one constant binding per lane copy; the first binding in
/// a straight-line run is canonical, later identical bindings are dropped and
/// their uses read the canonical variable. A binding dominates every
/// statement after it in its block and every nested block, so the rewrite is
/// dominance-safe; sibling arms and loop bodies each start from the enclosing
/// scope's maps and never contribute back, because an arm may not run.
/// Renaming non-constant bindings is copy propagation and stays out of scope.
fn hoist_block_constants(block: &mut Block) {
    hoist_in(block, &mut HashMap::new(), &mut HashMap::new());
}

fn hoist_in(
    block: &mut Block,
    canonical: &mut HashMap<ConstKey, VarId>,
    renamed: &mut HashMap<VarId, VarId>,
) {
    let mut out = Vec::with_capacity(block.len());
    for mut stmt in block.drain(..) {
        // Nested scopes recurse with the maps as of this statement, before
        // later siblings register (EDGE: a binding after a loop dominates
        // nothing inside it, so a loop may not rename to it).
        match &mut stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                hoist_in(then_block, &mut canonical.clone(), &mut renamed.clone());
                hoist_in(else_block, &mut canonical.clone(), &mut renamed.clone());
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                hoist_in(body, &mut canonical.clone(), &mut renamed.clone());
            }
            _ => {}
        }
        if let Stmt::Let {
            var,
            value: Expr::Const(constant),
        } = &mut stmt
        {
            let key = ConstKey::of(constant);
            match canonical.get(&key) {
                Some(first) => {
                    renamed.insert(*var, *first);
                    continue;
                }
                None => canonical.insert(key, *var),
            };
            out.push(stmt);
            continue;
        }
        map_stmt(&mut stmt, &mut |expr| rename_var(expr, renamed), None);
        out.push(stmt);
    }
    *block = out;
}

fn rename_var(expr: &mut Expr, renamed: &HashMap<VarId, VarId>) {
    if let Expr::Var(var) = expr
        && let Some(first) = renamed.get(var)
    {
        *var = *first;
    }
}

// ---------------------------------------------------------------------------
// Tree walking
// ---------------------------------------------------------------------------

/// Every variable read and every assign anywhere in `block`, counted. The
/// walk is the same mapper the passes rewrite with, so the two cannot drift.
fn count_var_reads(block: &mut Block) -> Counts {
    let mut counts = Counts::default();
    for stmt in block.iter_mut() {
        map_stmt(
            stmt,
            &mut |expr| {
                if let Expr::Var(var) = expr {
                    *counts.reads.entry(*var).or_default() += 1;
                }
            },
            None,
        );
        match stmt {
            Stmt::Assign { var, .. } => *counts.assigns.entry(*var).or_default() += 1,
            _ => {}
        }
    }
    counts
}

/// Apply `expr` to every expression of `stmt` bottom-up and `size` to its
/// size fields when given, recursing into the statement's nested blocks.
fn map_stmt(stmt: &mut Stmt, expr: &mut dyn FnMut(&mut Expr), size: Option<fn(&mut Size)>) {
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::FragFill { value, .. } => {
            map_expr(value, expr);
        }
        Stmt::Store { target, value, .. } => {
            map_place(target, expr);
            map_expr(value, expr);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            map_expr(cond, expr);
            for block in [then_block, else_block] {
                for stmt in block {
                    map_stmt(stmt, expr, size);
                }
            }
        }
        Stmt::For {
            from,
            to,
            step,
            body,
            ..
        } => {
            map_expr(from, expr);
            map_expr(to, expr);
            if let Some(size) = size {
                size(step);
            }
            for stmt in body {
                map_stmt(stmt, expr, size);
            }
        }
        Stmt::Loop { body } => {
            for stmt in body {
                map_stmt(stmt, expr, size);
            }
        }
        Stmt::Atomic {
            target,
            value,
            expected,
            ..
        } => {
            map_place(target, expr);
            map_expr(value, expr);
            if let Some(expected) = expected {
                map_expr(expected, expr);
            }
        }
        Stmt::Fold(fold) => {
            if let Some(size) = size {
                size(&mut fold.domain.count);
            }
            map_expr(&mut fold.domain.elem, expr);
        }
        Stmt::Scan(scan) => {
            if let Some(size) = size {
                size(&mut scan.domain.count);
                match &mut scan.order {
                    ScanOrder::Blocked { block, .. } => size(block),
                    ScanOrder::TwoLevel { block, group, .. } => {
                        size(block);
                        size(group);
                    }
                }
            }
            map_expr(&mut scan.domain.elem, expr);
            map_place(&mut scan.output, expr);
        }
        Stmt::FragLoad { from, pitch, .. } => {
            map_place(from, expr);
            map_expr(pitch, expr);
        }
        Stmt::FragStore {
            to,
            pitch,
            epilogue,
            ..
        } => {
            map_place(to, expr);
            map_expr(pitch, expr);
            if let Some(epilogue) = epilogue {
                // The epilogue owns its operands by value; map them through a
                // stand-in and put the rewritten epilogue back.
                let taken = std::mem::replace(epilogue, radix_kir::ir::FragEpilogue::Silu);
                *epilogue = taken.map_operands(
                    |place| place,
                    |mut value| {
                        map_expr(&mut value, expr);
                        value
                    },
                );
            }
        }
        Stmt::Matmul2d {
            a,
            b,
            c,
            m,
            n,
            k,
            tile_row,
            tile_col,
            ..
        } => {
            map_place(a, expr);
            map_place(b, expr);
            map_place(c, expr);
            for operand in [m, n, k, tile_row, tile_col] {
                map_expr(operand, expr);
            }
        }
        Stmt::Fault(record) => {
            if let Some(detail) = &mut record.detail {
                map_expr(detail, expr);
            }
        }
        Stmt::Var { .. }
        | Stmt::Break
        | Stmt::Return
        | Stmt::Barrier
        | Stmt::Fence { .. }
        | Stmt::TileMma { .. } => {}
    }
}

fn map_place(place: &mut radix_kir::Place, expr: &mut dyn FnMut(&mut Expr)) {
    use radix_kir::ir::Place as PlaceNode;
    match place {
        PlaceNode::Buffer { index, .. }
        | PlaceNode::Shared { index, .. }
        | PlaceNode::Private { index, .. }
        | PlaceNode::Scratch { index, .. } => map_expr(index, expr),
    }
}

/// Apply `expr` to `node`'s descendants first, then to `node`.
fn map_expr(node: &mut Expr, expr: &mut dyn FnMut(&mut Expr)) {
    map_children(node, expr);
    expr(node);
}

fn map_children(node: &mut Expr, expr: &mut dyn FnMut(&mut Expr)) {
    match node {
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::FieldOf { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::ExtentOf { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => {}
        Expr::Unary(_, value) => map_expr(value, expr),
        Expr::Arith(_, a, b)
        | Expr::Compare(_, a, b)
        | Expr::MulHi(a, b)
        | Expr::Word { a, b, .. }
        | Expr::Overflows { a, b, .. }
        | Expr::Dot { a, b, .. } => {
            map_expr(a, expr);
            map_expr(b, expr);
        }
        Expr::Fma(a, b, c) => {
            map_expr(a, expr);
            map_expr(b, expr);
            map_expr(c, expr);
        }
        Expr::Select {
            cond,
            then,
            otherwise,
        } => {
            map_expr(cond, expr);
            map_expr(then, expr);
            map_expr(otherwise, expr);
        }
        Expr::Convert { value, .. } => map_expr(value, expr),
        Expr::Math { args, .. } | Expr::Decimal { args, .. } => {
            for arg in args {
                map_expr(arg, expr);
            }
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => map_place(from, expr),
        Expr::IntDot { a, b, acc, .. } => {
            map_expr(a, expr);
            map_expr(b, expr);
            map_expr(acc, expr);
        }
        Expr::Bitcast { value, .. } => map_expr(value, expr),
        Expr::FloatFromBits { bits, .. } => map_expr(bits, expr),
        Expr::FloatToBits { value, .. } => map_expr(value, expr),
        Expr::Extract { vector, .. } => map_expr(vector, expr),
        Expr::Pack { lanes } => {
            for lane in lanes {
                map_expr(lane, expr);
            }
        }
        Expr::SubgroupBroadcast { value, lane } => {
            map_expr(value, expr);
            map_expr(lane, expr);
        }
        Expr::WorkgroupBroadcast { value } => map_expr(value, expr),
        Expr::SubgroupShuffle { value, src_lane } => {
            map_expr(value, expr);
            map_expr(src_lane, expr);
        }
    }
}

#[cfg(test)]
#[path = "constant_fold_test.rs"]
mod constant_fold_test;
