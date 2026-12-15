//! The integer interpretation of a carrier, kept beside the KIR type: a
//! possibly negative signed word, a nonnegative one, or an unsigned 64-bit
//! word whose bit 63 may be set (the exact product of two loaded `u32`).

use super::lane::{Cell, Lane};

use cranelift_codegen::ir::Value;
use radix_kir::Block as KirBlock;
use radix_kir::ir::{ArithOp, Constant, Expr, Stmt, VarId};
use radix_kir::types::{ScalarType, Type};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Word {
    /// Possibly negative, exact in `i64`.
    Signed,
    /// Nonnegative and in the index domain (a lane id, an extent, a loop
    /// counter, a literal): its products stay on the signed-exact path.
    Narrow,
    /// A nonnegative loaded value of an unsigned type narrower than 64 bits (a
    /// buffer cell, a scalar argument, a landed conversion): a `u32` product
    /// of two such values is exact in an unsigned word.
    Loaded,
    /// An unsigned 64-bit word `0..2^64`: bit 63 may be set.
    Unsigned,
    /// A join of an unsigned word with a possibly negative word: refused where read.
    Mixed,
}

impl Word {
    /// The interpretation of a value landed in integer type `ty`.
    pub fn of_type(ty: ScalarType) -> Self {
        match ty {
            ScalarType::U64 | ScalarType::B64 => Self::Unsigned,
            ScalarType::U8
            | ScalarType::U16
            | ScalarType::U32
            | ScalarType::B8
            | ScalarType::B16
            | ScalarType::B32 => Self::Loaded,
            _ => Self::Signed,
        }
    }

    /// The least upper bound: an unsigned word joined with any nonnegative
    /// word is an unsigned word, a loaded word joined with a narrow one is a
    /// loaded word, and anything joined with a possibly negative word keeps
    /// its sign, unless the other is an unsigned word (then there is no one
    /// interpretation).
    pub fn join(self, other: Self) -> Self {
        match (self, other) {
            (a, b) if a == b => a,
            (Self::Mixed, _) | (_, Self::Mixed) => Self::Mixed,
            (Self::Signed, Self::Unsigned) | (Self::Unsigned, Self::Signed) => Self::Mixed,
            (Self::Signed, _) | (_, Self::Signed) => Self::Signed,
            (Self::Unsigned, _) | (_, Self::Unsigned) => Self::Unsigned,
            (Self::Loaded, _) | (_, Self::Loaded) => Self::Loaded,
            (Self::Narrow, Self::Narrow) => Self::Narrow,
        }
    }

    pub fn nonneg(self) -> bool {
        !matches!(self, Self::Signed | Self::Mixed)
    }

    /// Whether an exact `Mul` of two nonnegative narrow operands of types `a`
    /// and `b` with interpretations `wa` and `wb` is the unsigned word of a
    /// 64-bit product: a `u32` product of a loaded (or already wide) operand.
    pub fn wide_product(wa: Self, wb: Self, a: ScalarType, b: ScalarType) -> bool {
        if !wa.nonneg() || !wb.nonneg() || a.size_bytes() > 4 || b.size_bytes() > 4 {
            return false;
        }
        // Both operands come from data (a loaded cell, a scalar argument, a
        // landed conversion) or are already wide; a lane id, an extent, a
        // loop counter or a literal keeps its products on the signed-exact path.
        wa.is_data()
            && wb.is_data()
            && (wa == Self::Unsigned || wb == Self::Unsigned || product_may_be_wide(a, b))
    }

    /// Whether the word is a data value (loaded or landed), rather than an
    /// index-domain one.
    pub fn is_data(self) -> bool {
        matches!(self, Self::Loaded | Self::Unsigned)
    }
}

/// The mutable locals' integer interpretations: for each one, the join of
/// every value any of its assignments gives it on any path (loop entries,
/// back edges, both arms of an `If`, unchanged paths), to a fixed point.
/// A local joined from an unsigned word and a possibly negative word is
/// [`Word::Mixed`], refused where it is read.
pub(super) fn binding_types(block: &KirBlock, lane: &Lane<'_, '_>) -> HashMap<VarId, ScalarType> {
    let mut types = HashMap::new();
    collect_types(block, lane, &mut types);
    types
}

pub(super) fn mutable_words(
    block: &KirBlock,
    lane: &Lane<'_, '_>,
    types: &HashMap<VarId, ScalarType>,
) -> HashMap<VarId, Word> {
    let mut defs: HashMap<VarId, Word> = HashMap::new();
    // The lattice is three steps high per local: a handful of rounds reaches the fixed point.
    for _ in 0..8 {
        let mut next = defs.clone();
        collect(block, types, &mut next, lane);
        if next == defs {
            break;
        }
        defs = next;
    }
    defs
}

/// The scalar type of every scalar binding, mutable or not.
fn collect_types(block: &KirBlock, lane: &Lane<'_, '_>, types: &mut HashMap<VarId, ScalarType>) {
    for stmt in block.iter() {
        match stmt {
            Stmt::Let { var, value } | Stmt::Assign { var, value } => {
                if let Some(scalar) = scalar_type_of(value, types, lane) {
                    types.insert(*var, scalar);
                }
            }
            Stmt::Var { var, ty } => {
                if let Type::Scalar(scalar) = ty {
                    types.insert(*var, *scalar);
                }
            }
            Stmt::For {
                var, from, body, ..
            } => {
                if let Some(scalar) = scalar_type_of(from, types, lane) {
                    types.insert(*var, scalar);
                }
                collect_types(body, lane, types);
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_types(then_block, lane, types);
                collect_types(else_block, lane, types);
            }
            Stmt::Loop { body } => collect_types(body, lane, types),
            _ => {}
        }
    }
}

fn scalar_type_of(
    expr: &Expr,
    types: &HashMap<VarId, ScalarType>,
    lane: &Lane<'_, '_>,
) -> Option<ScalarType> {
    match expr {
        Expr::Const(Constant::Int { ty, .. }) => Some(*ty),
        Expr::Var(var) => types.get(var).copied(),
        Expr::Load { from, .. } => match lane.row_of(from).ok()?.cell {
            Cell::Scalar(scalar) => Some(scalar),
            _ => None,
        },
        Expr::ScalarOf(name) => lane.scalars.get(name).and_then(|value| value.scalar_type()),
        Expr::Arith(_, a, _) | Expr::Unary(_, a) => scalar_type_of(a, types, lane),
        Expr::Select { then, .. } => scalar_type_of(then, types, lane),
        Expr::Convert { to, .. } => Some(*to),
        Expr::ExtentOf { .. } | Expr::ThreadId(_) | Expr::GroupId(_) | Expr::GroupSize(_) => {
            Some(ScalarType::U32)
        }
        _ => None,
    }
}

/// Whether the exact product of two narrow (at most 32-bit) operands of types
/// `a` and `b` can reach bit 63: `u32 * u32` can, `i32 * i32` cannot.
pub(super) fn product_may_be_wide(a: ScalarType, b: ScalarType) -> bool {
    if a.size_bytes() > 4 || b.size_bytes() > 4 {
        return false;
    }
    let reach = |ty: ScalarType| {
        radix_kir::semantics::integer_range(ty).map_or(0, |(low, high): (i128, i128)| {
            low.unsigned_abs().max(high.unsigned_abs())
        })
    };
    reach(a).saturating_mul(reach(b)) >= (1u128 << 63)
}

fn collect(
    block: &KirBlock,
    types: &HashMap<VarId, ScalarType>,
    defs: &mut HashMap<VarId, Word>,
    lane: &Lane<'_, '_>,
) {
    for stmt in block.iter() {
        match stmt {
            Stmt::Let { var, value } => {
                defs.insert(*var, expr_word(value, types, defs, lane));
            }
            Stmt::Assign { var, value } => {
                let word = expr_word(value, types, defs, lane);
                join_into(defs, *var, word);
            }
            Stmt::Atomic {
                result: Some(var), ..
            } => join_into(defs, *var, Word::Signed),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect(then_block, types, defs, lane);
                collect(else_block, types, defs, lane);
            }
            Stmt::For {
                var, from, body, ..
            } => {
                // The counter starts at `from` and only steps up: a nonnegative
                // start keeps it a nonnegative index-domain word.
                let word = match expr_word(from, types, defs, lane) {
                    Word::Unsigned => Word::Unsigned,
                    word if word.nonneg() => Word::Narrow,
                    Word::Mixed => Word::Mixed,
                    _ => Word::Signed,
                };
                join_into(defs, *var, word);
                collect(body, types, defs, lane);
            }
            Stmt::Loop { body } => collect(body, types, defs, lane),
            _ => {}
        }
    }
}

fn join_into(defs: &mut HashMap<VarId, Word>, var: VarId, word: Word) {
    match defs.entry(var) {
        std::collections::hash_map::Entry::Occupied(mut entry) => {
            let joined = entry.get().join(word);
            entry.insert(joined);
        }
        std::collections::hash_map::Entry::Vacant(entry) => {
            entry.insert(word);
        }
    }
}

/// The interpretation an expression's carrier has under the emission rules.
fn expr_word(
    expr: &Expr,
    types: &HashMap<VarId, ScalarType>,
    defs: &HashMap<VarId, Word>,
    lane: &Lane<'_, '_>,
) -> Word {
    match expr {
        Expr::Const(Constant::Int { ty, value }) => match Word::of_type(*ty) {
            Word::Unsigned => Word::Unsigned,
            _ if *value >= 0 => Word::Narrow,
            _ => Word::Signed,
        },
        Expr::Var(var) => defs.get(var).copied().unwrap_or(Word::Signed),
        Expr::Load { from, .. } => match lane.row_of(from).map(|row| row.cell) {
            Ok(Cell::Scalar(scalar)) => Word::of_type(scalar),
            _ => Word::Signed,
        },
        Expr::ScalarOf(name) => lane
            .scalars
            .get(name)
            .and_then(|value| value.scalar_type())
            .map_or(Word::Signed, Word::of_type),
        Expr::Arith(op, a, b) => {
            if let Some(ty) =
                scalar_type_of(a, types, lane).or_else(|| scalar_type_of(b, types, lane))
                && Word::of_type(ty) == Word::Unsigned
            {
                return Word::Unsigned;
            }
            let (wa, wb) = (
                expr_word(a, types, defs, lane),
                expr_word(b, types, defs, lane),
            );
            match op {
                ArithOp::Mul | ArithOp::WrapMul
                    if matches!(
                        (scalar_type_of(a, types, lane), scalar_type_of(b, types, lane)),
                        (Some(ta), Some(tb)) if Word::wide_product(wa, wb, ta, tb)
                    ) =>
                {
                    Word::Unsigned
                }
                ArithOp::Mul
                | ArithOp::WrapMul
                | ArithOp::Add
                | ArithOp::WrapAdd
                | ArithOp::Div
                | ArithOp::Rem
                | ArithOp::Shr
                | ArithOp::BitAnd
                | ArithOp::BitOr
                | ArithOp::BitXor
                    if wa.nonneg() && wb.nonneg() =>
                {
                    wa.join(wb)
                }
                _ => Word::Signed,
            }
        }
        Expr::Select {
            then, otherwise, ..
        } => expr_word(then, types, defs, lane).join(expr_word(otherwise, types, defs, lane)),
        Expr::Convert { to, .. } => Word::of_type(*to),
        Expr::ExtentOf { .. }
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth => Word::Narrow,
        _ => Word::Signed,
    }
}

impl Lane<'_, '_> {
    /// The integer interpretation of carrier `value`; an unmarked carrier is
    /// a possibly negative signed word.
    pub fn word(&self, value: Value) -> Word {
        self.words.get(&value).copied().unwrap_or(Word::Signed)
    }

    /// `value`, now known to have integer interpretation `word`.
    pub fn mark(&mut self, value: Value, word: Word) -> Value {
        self.words.insert(value, word);
        value
    }
}
