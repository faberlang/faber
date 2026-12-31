//! Bounded, shared exact cardinality expressions.
//!
//! IDs are local to an arena. The node and depth limits bound construction and
//! recursive traversal; rendering and evaluation have additional caller budgets.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::space_count::SpaceCount;

/// Maximum number of distinct nodes in an arena.
pub const MAX_EXPR_NODES: usize = 16_384;
/// Maximum expression depth, including leaves.
pub const MAX_EXPR_DEPTH: u16 = 128;
/// Maximum number of bits eagerly folded by constructors.
pub const FOLD_BITS: u64 = 4096;

/// Arena-local expression handle. Handles must only be used with their owning arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpaceExprId(usize);

/// A capacity is a rectangular bound, not necessarily the member count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceCapacity(pub SpaceExprId);

/// An unknown predicate count is not an exact symbolic expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceMemberCount {
    Exact(SpaceExprId),
    UnknownPredicate,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Node {
    Constant(SpaceCount),
    Symbol(String),
    Sum(SpaceExprId, SpaceExprId),
    Product(SpaceExprId, SpaceExprId),
    Power(SpaceExprId, SpaceExprId),
}

/// A construction, traversal, or output budget was exceeded, or a handle is invalid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceExprLimit;

/// Interned expressions share repeated subexpressions without expanding them.
#[derive(Debug, Default)]
pub struct SpaceExprArena {
    nodes: Vec<Node>,
    depths: Vec<u16>,
    positive: Vec<bool>,
    intern: HashMap<Node, SpaceExprId>,
}

impl SpaceExprArena {
    /// Count total functions using admitted member counts, never rectangular capacity.
    /// An unknown predicate count stays unknown unless an identity determines the result.
    pub fn mapping_count(
        &mut self,
        domain: SpaceMemberCount,
        codomain: SpaceMemberCount,
    ) -> Result<SpaceMemberCount, SpaceExprLimit> {
        match (domain, codomain) {
            (SpaceMemberCount::Exact(d), SpaceMemberCount::Exact(c)) => {
                Ok(SpaceMemberCount::Exact(self.power(c, d)?))
            }
            (SpaceMemberCount::Exact(d), _) if self.value(d) == Some(&SpaceCount::ZERO) => {
                Ok(SpaceMemberCount::Exact(self.constant(SpaceCount::ONE)?))
            }
            (_, SpaceMemberCount::Exact(c)) if self.value(c) == Some(&SpaceCount::ONE) => {
                Ok(SpaceMemberCount::Exact(self.constant(SpaceCount::ONE)?))
            }
            _ => Ok(SpaceMemberCount::UnknownPredicate),
        }
    }

    /// Count directed binary relations over ordered endpoints as `2^(left × right)`.
    /// An empty side yields exactly one empty relation even when the other side
    /// has an unknown predicate count.
    pub fn relation_count(
        &mut self,
        left: SpaceMemberCount,
        right: SpaceMemberCount,
    ) -> Result<SpaceMemberCount, SpaceExprLimit> {
        let pairs = match (left, right) {
            (SpaceMemberCount::Exact(l), _) if self.value(l) == Some(&SpaceCount::ZERO) => {
                self.constant(SpaceCount::ZERO)?
            }
            (_, SpaceMemberCount::Exact(r)) if self.value(r) == Some(&SpaceCount::ZERO) => {
                self.constant(SpaceCount::ZERO)?
            }
            (SpaceMemberCount::Exact(l), SpaceMemberCount::Exact(r)) => self.product(l, r)?,
            _ => return Ok(SpaceMemberCount::UnknownPredicate),
        };
        let two = self.constant(SpaceCount::from(2))?;
        Ok(SpaceMemberCount::Exact(self.power(two, pairs)?))
    }

    /// Fold fiber counts for a dependent sum (`∑ |F(b)|`).
    /// An empty base yields `0`. An unknown fiber yields `UnknownPredicate`
    /// rather than silently dropping its contribution.
    pub fn dependent_sum_count(
        &mut self,
        fibers: &[SpaceMemberCount],
    ) -> Result<SpaceMemberCount, SpaceExprLimit> {
        let mut total = self.constant(SpaceCount::ZERO)?;
        for fiber in fibers {
            match fiber {
                SpaceMemberCount::Exact(id) => total = self.sum(total, *id)?,
                SpaceMemberCount::UnknownPredicate => {
                    return Ok(SpaceMemberCount::UnknownPredicate);
                }
            }
        }
        Ok(SpaceMemberCount::Exact(total))
    }

    /// Fold fiber counts for a dependent product / section space (`∏ |F(b)|`).
    /// An empty base yields `1` (the unique empty section). Any exact zero
    /// fiber yields `0` even when another fiber has an unknown predicate count.
    pub fn dependent_product_count(
        &mut self,
        fibers: &[SpaceMemberCount],
    ) -> Result<SpaceMemberCount, SpaceExprLimit> {
        let mut has_unknown = false;
        for fiber in fibers {
            match fiber {
                SpaceMemberCount::Exact(id) if self.value(*id) == Some(&SpaceCount::ZERO) => {
                    return Ok(SpaceMemberCount::Exact(self.constant(SpaceCount::ZERO)?));
                }
                SpaceMemberCount::UnknownPredicate => has_unknown = true,
                SpaceMemberCount::Exact(_) => {}
            }
        }
        if has_unknown {
            return Ok(SpaceMemberCount::UnknownPredicate);
        }
        let mut total = self.constant(SpaceCount::ONE)?;
        for fiber in fibers {
            if let SpaceMemberCount::Exact(id) = fiber {
                total = self.product(total, *id)?;
            }
        }
        Ok(SpaceMemberCount::Exact(total))
    }

    /// Reduce a constant-fiber dependent binder through the existing count formulas:
    /// `|B| × |C|` for `∑` and `|C| ^ |B|` (via [`Self::mapping_count`]) for `∏`.
    pub fn constant_dependent_count(
        &mut self,
        op: radix_syntax::SpaceBinderOp,
        base: SpaceMemberCount,
        fiber: SpaceMemberCount,
    ) -> Result<SpaceMemberCount, SpaceExprLimit> {
        match op {
            radix_syntax::SpaceBinderOp::Sum => match (base, fiber) {
                (SpaceMemberCount::Exact(b), SpaceMemberCount::Exact(f)) => {
                    Ok(SpaceMemberCount::Exact(self.product(b, f)?))
                }
                (SpaceMemberCount::Exact(b), _) if self.value(b) == Some(&SpaceCount::ZERO) => {
                    Ok(SpaceMemberCount::Exact(self.constant(SpaceCount::ZERO)?))
                }
                (_, SpaceMemberCount::Exact(f)) if self.value(f) == Some(&SpaceCount::ZERO) => {
                    Ok(SpaceMemberCount::Exact(self.constant(SpaceCount::ZERO)?))
                }
                _ => Ok(SpaceMemberCount::UnknownPredicate),
            },
            radix_syntax::SpaceBinderOp::Product => self.mapping_count(base, fiber),
        }
    }

    fn intern(&mut self, node: Node, depth: u16) -> Result<SpaceExprId, SpaceExprLimit> {
        if let Some(id) = self.intern.get(&node) {
            return Ok(*id);
        }
        if self.nodes.len() >= MAX_EXPR_NODES || depth > MAX_EXPR_DEPTH {
            return Err(SpaceExprLimit);
        }
        let positive = match &node {
            Node::Constant(value) => value != &SpaceCount::ZERO,
            Node::Symbol(_) => false,
            Node::Sum(a, b) => self.positive[a.0] || self.positive[b.0],
            Node::Product(a, b) => self.positive[a.0] && self.positive[b.0],
            Node::Power(base, _) => self.positive[base.0],
        };
        let id = SpaceExprId(self.nodes.len());
        self.nodes.push(node.clone());
        self.depths.push(depth);
        self.positive.push(positive);
        self.intern.insert(node, id);
        Ok(id)
    }

    /// Insert an exact constant.
    pub fn constant(&mut self, value: SpaceCount) -> Result<SpaceExprId, SpaceExprLimit> {
        self.intern(Node::Constant(value), 1)
    }

    /// Insert a size-dependent term; equal names denote equal symbols in this arena.
    pub fn symbol(&mut self, name: impl Into<String>) -> Result<SpaceExprId, SpaceExprLimit> {
        self.intern(Node::Symbol(name.into()), 1)
    }

    fn node(&self, id: SpaceExprId) -> Result<&Node, SpaceExprLimit> {
        self.nodes.get(id.0).ok_or(SpaceExprLimit)
    }

    fn depth(&self, a: SpaceExprId, b: SpaceExprId) -> Result<u16, SpaceExprLimit> {
        let a = *self.depths.get(a.0).ok_or(SpaceExprLimit)?;
        let b = *self.depths.get(b.0).ok_or(SpaceExprLimit)?;
        Ok(a.max(b) + 1)
    }

    fn value(&self, id: SpaceExprId) -> Option<&SpaceCount> {
        match self.node(id).ok()? {
            Node::Constant(value) => Some(value),
            Node::Symbol(_) | Node::Sum(_, _) | Node::Product(_, _) | Node::Power(_, _) => None,
        }
    }

    /// Construct a factored sum, folding only when its size is bounded.
    pub fn sum(&mut self, a: SpaceExprId, b: SpaceExprId) -> Result<SpaceExprId, SpaceExprLimit> {
        let depth = self.depth(a, b)?;
        if self.value(a) == Some(&SpaceCount::ZERO) {
            return Ok(b);
        }
        if self.value(b) == Some(&SpaceCount::ZERO) {
            return Ok(a);
        }
        if let (Some(x), Some(y)) = (self.value(a), self.value(b))
            && let Some(value) = bounded_add(x, y, FOLD_BITS)
        {
            return self.constant(value);
        }
        self.intern(Node::Sum(a, b), depth)
    }

    /// Construct a factored product, folding only when its size is bounded.
    pub fn product(
        &mut self,
        a: SpaceExprId,
        b: SpaceExprId,
    ) -> Result<SpaceExprId, SpaceExprLimit> {
        let depth = self.depth(a, b)?;
        if let (Some(x), Some(y)) = (self.value(a), self.value(b)) {
            if x == &SpaceCount::ZERO || y == &SpaceCount::ZERO {
                return self.constant(SpaceCount::ZERO);
            }
            if let Some(value) = bounded_mul(x, y, FOLD_BITS) {
                return self.constant(value);
            }
        }
        if self.value(a) == Some(&SpaceCount::ZERO) || self.value(b) == Some(&SpaceCount::ZERO) {
            return self.constant(SpaceCount::ZERO);
        }
        if self.value(a) == Some(&SpaceCount::ONE) {
            return Ok(b);
        }
        if self.value(b) == Some(&SpaceCount::ONE) {
            return Ok(a);
        }
        self.intern(Node::Product(a, b), depth)
    }

    /// Construct a natural power, applying finite-function edge laws.
    pub fn power(
        &mut self,
        base: SpaceExprId,
        exponent: SpaceExprId,
    ) -> Result<SpaceExprId, SpaceExprLimit> {
        let depth = self.depth(base, exponent)?;
        if self.value(exponent) == Some(&SpaceCount::ZERO)
            || self.value(base) == Some(&SpaceCount::ONE)
        {
            return self.constant(SpaceCount::ONE);
        }
        if self.value(base) == Some(&SpaceCount::ZERO) && self.positive[exponent.0] {
            return self.constant(SpaceCount::ZERO);
        }
        if let (Some(b), Some(e)) = (self.value(base), self.value(exponent)) {
            if b == &SpaceCount::ZERO {
                return self.constant(SpaceCount::ZERO);
            }
            if let Some(n) = e.to_u128().and_then(|n| u64::try_from(n).ok()) {
                if let Some(value) = bounded_pow(b, n, FOLD_BITS) {
                    return self.constant(value);
                }
            }
        }
        self.intern(Node::Power(base, exponent), depth)
    }

    /// Substitute symbols in one pass, retaining shared subexpressions.
    pub fn substitute(
        &mut self,
        root: SpaceExprId,
        values: &HashMap<String, SpaceCount>,
    ) -> Result<SpaceExprId, SpaceExprLimit> {
        self.substitute_inner(root, values, &mut HashMap::new())
    }

    fn substitute_inner(
        &mut self,
        id: SpaceExprId,
        values: &HashMap<String, SpaceCount>,
        memo: &mut HashMap<SpaceExprId, SpaceExprId>,
    ) -> Result<SpaceExprId, SpaceExprLimit> {
        if let Some(result) = memo.get(&id) {
            return Ok(*result);
        }
        let node = self.node(id)?.clone();
        let result = match node {
            Node::Constant(_) => id,
            Node::Symbol(name) => match values.get(&name) {
                Some(value) => self.constant(value.clone())?,
                None => id,
            },
            Node::Sum(a, b) => {
                let a = self.substitute_inner(a, values, memo)?;
                let b = self.substitute_inner(b, values, memo)?;
                self.sum(a, b)?
            }
            Node::Product(a, b) => {
                let a = self.substitute_inner(a, values, memo)?;
                let b = self.substitute_inner(b, values, memo)?;
                self.product(a, b)?
            }
            Node::Power(a, b) => {
                let a = self.substitute_inner(a, values, memo)?;
                let b = self.substitute_inner(b, values, memo)?;
                self.power(a, b)?
            }
        };
        memo.insert(id, result);
        Ok(result)
    }

    /// Whether every leaf is a concrete constant. Handles belong to this arena.
    pub fn is_concrete(&self, root: SpaceExprId) -> bool {
        let mut pending = vec![root];
        let mut seen = std::collections::HashSet::new();
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            match self.node(id) {
                Ok(Node::Constant(_)) => {}
                Ok(Node::Symbol(_)) | Err(_) => return false,
                Ok(Node::Sum(a, b) | Node::Product(a, b) | Node::Power(a, b)) => {
                    pending.push(*a);
                    pending.push(*b);
                }
            }
        }
        true
    }

    /// Prove a concrete expression is at least `bound` without expanding it.
    ///
    /// Arithmetic saturates at the bound; unknown symbols and invalid handles
    /// return `false`. Work is bounded by the arena size and logarithm of the
    /// bound, regardless of the numeric size of the expression.
    #[must_use]
    pub fn proves_at_least(&self, root: SpaceExprId, bound: u128) -> bool {
        if !self.is_concrete(root) {
            return false;
        }
        bound == 0 || self.capped_value(root, bound, &mut HashMap::new()) == Some(bound)
    }

    fn capped_value(
        &self,
        id: SpaceExprId,
        cap: u128,
        memo: &mut HashMap<SpaceExprId, u128>,
    ) -> Option<u128> {
        if let Some(value) = memo.get(&id) {
            return Some(*value);
        }
        let value = match self.node(id).ok()? {
            Node::Constant(value) => value.to_u128().unwrap_or(cap).min(cap),
            Node::Symbol(_) => return None,
            Node::Sum(a, b) => self
                .capped_value(*a, cap, memo)?
                .saturating_add(self.capped_value(*b, cap, memo)?)
                .min(cap),
            Node::Product(a, b) => capped_product(
                self.capped_value(*a, cap, memo)?,
                self.capped_value(*b, cap, memo)?,
                cap,
            ),
            Node::Power(a, b) => {
                let mut base = self.capped_value(*a, cap, memo)?;
                let mut exponent = self.capped_value(*b, cap, memo)?;
                let mut result = 1_u128.min(cap);
                while exponent != 0 {
                    if exponent & 1 != 0 {
                        result = capped_product(result, base, cap);
                    }
                    exponent >>= 1;
                    if exponent != 0 {
                        base = capped_product(base, base, cap);
                    }
                }
                result
            }
        };
        memo.insert(id, value);
        Some(value)
    }

    /// Materialize an exact expression only when every intermediate fits the bit budget.
    /// Returns `None` for unresolved symbols or when the conservative bound is exceeded.
    pub fn materialize(&self, root: SpaceExprId, max_bits: u64) -> Option<SpaceCount> {
        self.evaluate(root, max_bits, &mut HashMap::new())
    }

    /// Compare structurally equal expressions or materialize both within the bit budget.
    /// `None` means the ordering could not be proven within the budget.
    pub fn compare(&self, a: SpaceExprId, b: SpaceExprId, max_bits: u64) -> Option<Ordering> {
        self.node(a).ok()?;
        self.node(b).ok()?;
        if a == b {
            return Some(Ordering::Equal);
        }
        let mut memo = HashMap::new();
        Some(
            self.evaluate(a, max_bits, &mut memo)?
                .cmp(&self.evaluate(b, max_bits, &mut memo)?),
        )
    }

    fn evaluate(
        &self,
        id: SpaceExprId,
        bits: u64,
        memo: &mut HashMap<SpaceExprId, Option<SpaceCount>>,
    ) -> Option<SpaceCount> {
        if let Some(value) = memo.get(&id) {
            return value.clone();
        }
        let result = match self.node(id).ok()? {
            Node::Constant(value) => (value.bit_len() <= bits).then(|| value.clone()),
            Node::Symbol(_) => None,
            Node::Sum(a, b) => {
                let a = self.evaluate(*a, bits, memo)?;
                let b = self.evaluate(*b, bits, memo)?;
                bounded_add(&a, &b, bits)
            }
            Node::Product(a, b) => {
                let a = self.evaluate(*a, bits, memo)?;
                let b = self.evaluate(*b, bits, memo)?;
                bounded_mul(&a, &b, bits)
            }
            Node::Power(a, b) => {
                let a = self.evaluate(*a, bits, memo)?;
                let b = self.evaluate(*b, bits, memo)?;
                bounded_pow(&a, u64::try_from(b.to_u128()?).ok()?, bits)
            }
        };
        memo.insert(id, result.clone());
        result
    }

    /// Render with an explicit UTF-8 byte budget; never expands an unbounded DAG.
    pub fn render(&self, root: SpaceExprId, max_bytes: usize) -> Result<String, SpaceExprLimit> {
        let mut output = String::new();
        self.render_inner(root, max_bytes, &mut output)?;
        Ok(output)
    }

    fn render_inner(
        &self,
        id: SpaceExprId,
        max: usize,
        out: &mut String,
    ) -> Result<(), SpaceExprLimit> {
        match self.node(id)? {
            Node::Constant(value) => {
                // Decimal digits are at least (bits - 1) / 4. This preflight
                // avoids allocating a decimal string larger than the budget.
                if value.bit_len().saturating_sub(1) / 4 > max.saturating_sub(out.len()) as u64 {
                    return Err(SpaceExprLimit);
                }
                append(out, &value.to_string(), max)
            }
            Node::Symbol(name) => append(out, name, max),
            Node::Sum(a, b) => self.render_binary(*a, " + ", *b, max, out),
            Node::Product(a, b) => self.render_binary(*a, " × ", *b, max, out),
            Node::Power(a, b) => self.render_binary(*a, " ^ ", *b, max, out),
        }
    }

    fn render_binary(
        &self,
        a: SpaceExprId,
        op: &str,
        b: SpaceExprId,
        max: usize,
        out: &mut String,
    ) -> Result<(), SpaceExprLimit> {
        append(out, "(", max)?;
        self.render_inner(a, max, out)?;
        append(out, op, max)?;
        self.render_inner(b, max, out)?;
        append(out, ")", max)
    }
}

fn append(out: &mut String, text: &str, max: usize) -> Result<(), SpaceExprLimit> {
    if text.len() > max.saturating_sub(out.len()) {
        return Err(SpaceExprLimit);
    }
    out.push_str(text);
    Ok(())
}

fn capped_product(a: u128, b: u128, cap: u128) -> u128 {
    a.checked_mul(b).unwrap_or(cap).min(cap)
}

fn bounded_add(a: &SpaceCount, b: &SpaceCount, bits: u64) -> Option<SpaceCount> {
    if a == &SpaceCount::ZERO {
        return (b.bit_len() <= bits).then(|| b.clone());
    }
    if b == &SpaceCount::ZERO {
        return (a.bit_len() <= bits).then(|| a.clone());
    }
    if a.bit_len().max(b.bit_len()) > bits {
        return None;
    }
    let result = a + b;
    (result.bit_len() <= bits).then_some(result)
}

fn bounded_mul(a: &SpaceCount, b: &SpaceCount, bits: u64) -> Option<SpaceCount> {
    if a == &SpaceCount::ZERO || b == &SpaceCount::ZERO {
        return Some(SpaceCount::ZERO);
    }
    // A product has either a_bits + b_bits or one fewer bits. Allocate at
    // most one bit past the budget, then check the exact result.
    if a.bit_len().checked_add(b.bit_len())?.saturating_sub(1) > bits {
        return None;
    }
    let result = a * b;
    (result.bit_len() <= bits).then_some(result)
}

fn bounded_pow(base: &SpaceCount, exponent: u64, bits: u64) -> Option<SpaceCount> {
    if exponent == 0 {
        return (bits >= 1).then_some(SpaceCount::ONE);
    }
    if base == &SpaceCount::ZERO {
        return Some(SpaceCount::ZERO);
    }
    if base == &SpaceCount::ONE {
        return (bits >= 1).then_some(SpaceCount::ONE);
    }
    // For b >= 2, b^n needs at least n * (bit_len(b) - 1) + 1 bits.
    if base
        .bit_len()
        .checked_sub(1)?
        .checked_mul(exponent)?
        .checked_add(1)?
        > bits
    {
        return None;
    }
    let mut result = SpaceCount::ONE;
    let mut factor = base.clone();
    let mut n = exponent;
    while n != 0 {
        if n & 1 != 0 {
            result = bounded_mul(&result, &factor, bits)?;
        }
        n >>= 1;
        if n != 0 {
            factor = bounded_mul(&factor, &factor, bits)?;
        }
    }
    Some(result)
}

#[cfg(test)]
#[path = "space_expr_test.rs"]
mod tests;
