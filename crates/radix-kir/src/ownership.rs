//! A deliberately conservative ownership proof, not a data-race heuristic.
//! Lane kernels currently admit linear X launches. Each invocation owns a
//! fixed-width stripe; every plain store to a space/name must use that same
//! stripe width. Unknown mappings refuse by name instead of passing silently.
//!
//! A lane is the invocation's grid position. In a stage whose span splits
//! lanes over a window, the only lane a device-memory store may use is the
//! window's `first` plus the grid position (see
//! [`crate::program::StageSpan`]): a store at the bare grid position would
//! write the first partition's slots from every partition.
use crate::ir::{ArithOp, Block, Expr, MemorySpace, Place, Stmt, VarId};
use crate::lane_expr;
use crate::program::{KernelDomain, Stage, StageSpan, WriteTarget};
use crate::validate::ValidationError;
use std::collections::{BTreeMap, HashMap, HashSet};

/// The stripe width, in elements, of every proven device or shared store
/// target of a lane kernel, by memory space and name.
pub(crate) type Stripes = HashMap<(MemorySpace, String), u64>;

pub(crate) fn check(stage: &Stage, errors: &mut Vec<ValidationError>) -> Stripes {
    let Some(kernel) = stage.kernel() else {
        // A routine stage stores nothing the printer can prove here.
        return Stripes::new();
    };
    if kernel.domain != KernelDomain::Lane {
        return Stripes::new();
    }
    let window = match &stage.span {
        StageSpan::SplitLanes { range, .. } => Some(range.as_str()),
        _ => None,
    };
    let mut walk = Ownership {
        stage,
        window,
        errors,
        aliases: HashMap::new(),
        single: single_assigned(&kernel.body),
        stripes: HashMap::new(),
    };
    walk.block(&kernel.body);
    walk.stripes
}
/// The stripe, in elements, each lane of the lane `stage` stores into every
/// device buffer and scratch it writes: what a split of the stage's lanes
/// owns per lane. In a stage whose span splits lanes over a window the proof
/// is the window's (`first` plus the grid position).
///
/// # Errors
///
/// The stores the ownership proof refuses, by name: the stage is not a lane
/// stage, or a store is not a proven disjoint lane stripe.
pub fn lane_stripes(stage: &Stage) -> Result<Vec<(WriteTarget, u64)>, Vec<ValidationError>> {
    let mut errors = Vec::new();
    let stripes = check(stage, &mut errors);
    if !errors.is_empty() {
        return Err(errors);
    }
    let mut out: Vec<(MemorySpace, String, u64)> = stripes
        .into_iter()
        .filter(|((space, _), _)| matches!(space, MemorySpace::Global | MemorySpace::Scratch))
        .map(|((space, name), stride)| (space, name, stride))
        .collect();
    out.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    let out = out
        .into_iter()
        .map(|(space, name, stride)| match space {
            MemorySpace::Scratch => (WriteTarget::Scratch(name), stride),
            _ => (WriteTarget::Buffer(name), stride),
        })
        .collect();
    Ok(out)
}

/// The mutable variables the body gives a value exactly once: a lane's own
/// position copied into a local is one, and its value is the one expression
/// wherever the assignment is in scope.
pub(crate) fn single_assigned(body: &Block) -> HashSet<VarId> {
    let mut counts: BTreeMap<VarId, usize> = BTreeMap::new();
    crate::walk::for_each_stmt(body, &mut |stmt| {
        let defined: Vec<VarId> = match stmt {
            Stmt::Assign { var, .. } | Stmt::For { var, .. } => vec![*var],
            Stmt::Atomic { result, .. } => result.iter().copied().collect(),
            Stmt::Fold(fold) => vec![fold.domain.index, fold.result],
            Stmt::Scan(scan) => vec![scan.domain.index],
            _ => Vec::new(),
        };
        for var in defined {
            *counts.entry(var).or_default() += 1;
        }
    });
    counts
        .into_iter()
        .filter(|(_, count)| *count == 1)
        .map(|(var, _)| var)
        .collect()
}

struct Ownership<'a> {
    stage: &'a Stage,
    /// The `Range` parameter a lane split names.
    window: Option<&'a str>,
    errors: &'a mut Vec<ValidationError>,
    aliases: HashMap<VarId, Expr>,
    /// The variables assigned exactly once (see [`single_assigned`]).
    single: HashSet<VarId>,
    stripes: Stripes,
}
impl Ownership<'_> {
    fn stripe(
        &self,
        e: &Expr,
        shared: bool,
        buffer: Option<&str>,
        depth: usize,
    ) -> Option<(u64, u64)> {
        if depth == 0 {
            return None;
        }
        // A spanned stage widens its local index to `u64` before it subtracts
        // the slab origin: the plain widening keeps the stripe it wraps.
        let e = match lane_expr::resolve(e, &self.aliases) {
            Expr::Convert {
                value,
                to: crate::types::ScalarType::U64,
                policy: crate::ir::StorePolicy::Plain,
                ..
            } => value,
            e => e,
        };
        let e = lane_expr::resolve(e, &self.aliases);
        if let Expr::Arith(ArithOp::Sub | ArithOp::WrapSub, logical, origin) = e
            && let Some(name) = buffer
            && lane_expr::slab_origin(origin, name, &self.aliases)
        {
            return self.stripe(logical, shared, buffer, depth - 1);
        }
        if lane_expr::lane(e, shared, self.stage, self.window, &self.aliases) {
            return Some((1, 0));
        }
        if let Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, a, b) = e {
            if lane_expr::lane(a, shared, self.stage, self.window, &self.aliases) {
                return Some((lane_expr::literal(b, &self.aliases)?, 0));
            }
            if lane_expr::lane(b, shared, self.stage, self.window, &self.aliases) {
                return Some((lane_expr::literal(a, &self.aliases)?, 0));
            }
        }
        if let Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, a, b) = e {
            if let Some(offset) = lane_expr::literal(b, &self.aliases) {
                let (stride, base) = self.stripe(a, shared, buffer, depth - 1)?;
                return Some((stride, base.checked_add(offset)?));
            }
            if let Some(offset) = lane_expr::literal(a, &self.aliases) {
                let (stride, base) = self.stripe(b, shared, buffer, depth - 1)?;
                return Some((stride, base.checked_add(offset)?));
            }
        }
        None
    }
    fn refuse(&mut self, place: &Place, reason: &'static str) {
        self.errors.push(ValidationError::StoreOwnership {
            kernel: self.stage.name().to_owned(),
            place: place.name().to_owned(),
            reason,
        });
    }
    /// A valid store form whose ownership law this crate has not implemented yet.
    ///
    /// The reason is rendered prose, so each caller passes it `concat!`-suffixed
    /// with `_not_yet`: the rendered refusal then names its gap.
    fn not_yet(&mut self, place: &Place, reason: &'static str) {
        self.refuse(place, reason);
    }
    fn store(&mut self, place: &Place, width: u64) {
        if matches!(place, Place::Private { .. }) {
            return;
        }
        if self.stage.launch.workgroup[1..]
            .iter()
            .chain(&self.stage.launch.grid[1..])
            .any(|s| s.literal() != Ok(Some(1)))
        {
            self.refuse(place, "cannot prove ownership for a non-linear launch");
            return;
        }
        // Even two individually injective stores can race with one another.
        // Keep a single stripe partition for every space/name across branches.
        let shared = matches!(place, Place::Shared { .. });
        let buffer = match place {
            Place::Buffer { param, .. } => Some(param.as_str()),
            _ => None,
        };
        if let Some((stride, offset)) = self.stripe(place.index(), shared, buffer, 256)
            && offset.checked_add(width).is_some_and(|end| end <= stride)
        {
            let key = (place.space(), place.name().to_owned());
            if let Some(old) = self.stripes.insert(key, stride)
                && old != stride
            {
                self.refuse(place, "stores disagree on the lane stripe partition");
            }
        } else if self.window.is_some() && !shared {
            self.refuse(
                place,
                "index is not a proven disjoint stripe of the window's first plus the grid position",
            );
        } else {
            self.refuse(place, "index is not a proven disjoint lane stripe");
        }
    }
    fn scoped(&mut self, block: &Block) {
        let aliases = self.aliases.clone();
        self.block(block);
        self.aliases = aliases;
    }
    fn block(&mut self, block: &Block) {
        for stmt in block {
            match stmt {
                Stmt::Let { var, value } => {
                    self.aliases.insert(*var, value.clone());
                }
                // The one assignment of a variable gives it that value from there on, in the
                // scopes the assignment dominates.
                Stmt::Assign { var, value } if self.single.contains(var) => {
                    self.aliases.insert(*var, value.clone());
                }
                Stmt::Store { target, width, .. } => self.store(target, u64::from(width.lanes())),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    self.scoped(then_block);
                    self.scoped(else_block);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => self.scoped(body),
                // These cooperative writers have no plain-store ownership law
                // for lane domains yet. Do not silently accept them.
                Stmt::Scan(scan) => self.not_yet(
                    &scan.output,
                    concat!(
                        "cooperative scan ownership in a lane kernel is not implemented",
                        "_not_yet"
                    ),
                ),
                Stmt::FragStore { to, .. } => self.not_yet(
                    to,
                    concat!(
                        "fragment store ownership in a lane kernel is not implemented",
                        "_not_yet"
                    ),
                ),
                Stmt::Matmul2d { c, .. } => self.not_yet(
                    c,
                    concat!(
                        "matmul2d store ownership in a lane kernel is not implemented",
                        "_not_yet"
                    ),
                ),
                _ => {}
            }
        }
    }
}
