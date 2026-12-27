//! AIR→AIR fusion pass: groups adjacent tensor-op bindings into fused
//! kernel metadata for backend-optional lowering.
//!
//! The pass consumes the post-autodiff companion `AirBlock` and produces a
//! `FusionTable` side-table. Backends that support fusion consult it during
//! AIR→MIR lowering; backends that do not ignore it.

use handroll::{FxHashMap, FxHashSet};

use crate::{AirBinding, AirBlock, AirExpr, AirTensorOp, AirValueId};

/// Fusion group metadata produced by the fusion pass.
#[derive(Debug, Clone, Default)]
pub struct FusionTable {
    /// Maps the root binding value (the one whose result the fused kernel
    /// produces) to its fusion group metadata.
    groups: FxHashMap<AirValueId, FusionGroup>,

    /// Precomputed set of non-root members of every fusion group: all
    /// members except each group's last (the root). Populated once in
    /// `register()`; `is_non_root_member` is an O(1) containment check.
    non_root_members: FxHashSet<AirValueId>,
}

impl FusionTable {
    /// Return the fusion group for a binding value, if that value is a
    /// fusion root.
    #[must_use]
    pub fn get(&self, value: AirValueId) -> Option<&FusionGroup> {
        self.groups.get(&value)
    }

    /// True when no fusion groups were formed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Number of fusion groups formed.
    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Return `true` when `value` is a non-root member of some fusion group
    /// (i.e. it is absorbed into a fused kernel and not produced as a
    /// standalone binding).
    ///
    /// `members[0]` is the intermediate binding; `members[last]` is the
    /// fusion root. Non-root members are all but the last.
    #[must_use]
    pub fn is_non_root_member(&self, value: AirValueId) -> bool {
        self.non_root_members.contains(&value)
    }

    /// Register a fusion group for a root value.
    pub(crate) fn register(&mut self, value: AirValueId, group: FusionGroup) {
        // Every group member except the last (the root) is a non-root
        // member. Each group is registered exactly once, and set semantics
        // make repeated inserts harmless.
        if group.members.len() > 1 {
            self.non_root_members
                .extend(group.members[..group.members.len() - 1].iter().copied());
        }
        self.groups.insert(value, group);
    }
}

/// Generated identity token for one fused kernel group's diagnostic name.
///
/// The value encodes the group kind band plus the group id. It is not an
/// interned string, so it must never ride a `Symbol` — a `Symbol` always
/// means text in one named interner (ARCH2-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FusionKernelToken(pub u32);

#[derive(Debug, Clone)]
pub struct FusionGroup {
    /// Unique group id within the block.
    pub id: u32,
    /// Generated kernel identity token for diagnostics and backend dispatch.
    pub kernel_name: FusionKernelToken,
    /// The bindings absorbed into this fused group, in topological order.
    /// The last binding (`members[1]` for pairwise v1) is the fusion root;
    /// its `value` is the group key. All intermediate results produced by
    /// non-root members are dead after fusion — only the root's value is
    /// live.
    pub members: Vec<AirValueId>,
    /// The tensor op of the fused kernel. Describes what the kernel
    /// computes, not how.
    pub kind: FusedKernelKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedKernelKind {
    /// Adjacent elementwise ops fused into one kernel.
    /// Covers primal-replay+VJP, adjacent-VJP, and any same-shape
    /// elementwise pair.
    Elementwise,
    /// Transpose folded into `MatMul`.
    TransposedMatmul,
    /// Reduction scatter with broadcast normalization (Mean VJP).
    ScatterWithNormalization,
    /// Residual addition followed by normalization.
    ResidualNorm,
    /// Normalization followed by projection.
    NormMatmul,
    /// Projection followed by a pointwise epilogue.
    MatmulEpilogue,
    /// Normalization followed by rotary embedding.
    NormRope,
    /// Rotary embedding followed by projection.
    RopeMatmul,
    /// A chain containing multiple recognized inference transitions.
    InferenceChain,
}

// =============================================================================
// OPERAND COLLECTION
// =============================================================================

/// Call `f` for every `AirValueId` operand referenced by `expr`.
fn collect_operands(expr: &AirExpr, f: &mut impl FnMut(AirValueId)) {
    match expr {
        AirExpr::Copy(id) => f(*id),
        AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => {}
        AirExpr::Unary { operand, .. } | AirExpr::Materialize { value: operand, .. } => {
            f(*operand);
        }
        AirExpr::Binary { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
        AirExpr::Field { object, .. } => f(*object),
        AirExpr::Index { object, index } => {
            f(*object);
            f(*index);
        }
        AirExpr::Range { start, end, step } => {
            f(*start);
            f(*end);
            if let Some(step) = step {
                f(*step);
            }
        }
        AirExpr::Array(ids) => ids.iter().for_each(|&id| f(id)),
        AirExpr::Struct { fields, .. } | AirExpr::Record { fields } => {
            fields.iter().for_each(|field| f(field.value));
        }
        AirExpr::Tuple(ids) => ids.iter().for_each(|&id| f(id)),
        AirExpr::Block(block) => {
            for binding in &block.bindings {
                collect_operands(&binding.expr, f);
            }
            if let Some(result) = block.result {
                f(result);
            }
        }
        AirExpr::If {
            cond,
            then_block,
            else_block,
        } => {
            f(*cond);
            for binding in &then_block.bindings {
                collect_operands(&binding.expr, f);
            }
            if let Some(result) = then_block.result {
                f(result);
            }
            if let Some(else_block) = else_block {
                for binding in &else_block.bindings {
                    collect_operands(&binding.expr, f);
                }
                if let Some(result) = else_block.result {
                    f(result);
                }
            }
        }
        AirExpr::Match { scrutinees, arms } => {
            for &id in scrutinees {
                f(id);
            }
            for arm in arms {
                for binding in &arm.body.bindings {
                    collect_operands(&binding.expr, f);
                }
                if let Some(result) = arm.body.result {
                    f(result);
                }
            }
        }
        AirExpr::Call { args, .. } => args.iter().for_each(|&id| f(id)),
        AirExpr::TensorOp { args, .. }
        | AirExpr::ScaledContraction { args, .. }
        | AirExpr::RoutedContraction { args, .. } => {
            args.iter().for_each(|&id| f(id));
        }
    }
}

// =============================================================================
// CONSUMER COUNT PASS
// =============================================================================

/// Build a map from each `AirValueId` to the number of times it is consumed
/// as an operand across all bindings in the block.
fn build_consumer_counts(bindings: &[AirBinding]) -> FxHashMap<AirValueId, usize> {
    let mut counts = FxHashMap::default();
    for binding in bindings {
        collect_operands(&binding.expr, &mut |operand| {
            *counts.entry(operand).or_insert(0) += 1;
        });
    }
    counts
}

// =============================================================================
// ELEMENTWISE OP DETECTION
// =============================================================================

/// Return `true` when `op` is an elementwise tensor operation eligible for
/// adjacent fusion.
fn is_elementwise_op(op: &AirTensorOp) -> bool {
    matches!(
        op,
        AirTensorOp::Add
            | AirTensorOp::Sub
            | AirTensorOp::Mul
            | AirTensorOp::Div
            | AirTensorOp::Neg
            | AirTensorOp::Abs
            | AirTensorOp::Exp
            | AirTensorOp::Log
            | AirTensorOp::Relu
            | AirTensorOp::Sqrt
            | AirTensorOp::Gelu
            | AirTensorOp::Tanh
            | AirTensorOp::Fill
    )
}

// =============================================================================
// PATTERN MATCHER
// =============================================================================

/// Try to match a fusion pattern between `binding` (at position `i`) and
/// `next` (at position `i+1`).
///
/// Returns `Some(kind)` when the pair forms a recognized fusion pattern and
/// `next` consumes `binding`'s result.
fn try_match(binding: &AirBinding, next: &AirBinding) -> Option<FusedKernelKind> {
    let (
        AirExpr::TensorOp { op, .. },
        AirExpr::TensorOp {
            op: next_op,
            args: next_args,
        },
    ) = (&binding.expr, &next.expr)
    else {
        return None;
    };

    if next_args.contains(&binding.value) {
        let norm = |op: &AirTensorOp| {
            matches!(
                op,
                AirTensorOp::RmsNorm { .. } | AirTensorOp::LayerNorm { .. }
            )
        };
        let kind = if matches!(op, AirTensorOp::Add | AirTensorOp::Sub) && norm(next_op) {
            Some(FusedKernelKind::ResidualNorm)
        } else if norm(op) && matches!(next_op, AirTensorOp::MatMul) {
            Some(FusedKernelKind::NormMatmul)
        } else if matches!(op, AirTensorOp::MatMul)
            && matches!(
                next_op,
                AirTensorOp::Add
                    | AirTensorOp::Gelu
                    | AirTensorOp::Relu
                    | AirTensorOp::Tanh
                    | AirTensorOp::Mul
            )
        {
            Some(FusedKernelKind::MatmulEpilogue)
        } else if norm(op) && matches!(next_op, AirTensorOp::Rope { .. }) {
            Some(FusedKernelKind::NormRope)
        } else if matches!(op, AirTensorOp::Rope { .. }) && matches!(next_op, AirTensorOp::MatMul) {
            Some(FusedKernelKind::RopeMatmul)
        } else {
            None
        };
        if kind.is_some() {
            return kind;
        }
    }

    // Pattern 3: Reduction + broadcast (Mean VJP: Div / N followed by Fill).
    if *op == AirTensorOp::Div
        && *next_op == AirTensorOp::Fill
        && next_args.contains(&binding.value)
    {
        return Some(FusedKernelKind::ScatterWithNormalization);
    }

    // Pattern 2: Transpose folding (Transpose result consumed by MatMul).
    // An arbitrary permutation is not necessarily the trailing-axis swap and
    // must not be folded into this transpose-only kernel.
    if *op == AirTensorOp::Transpose
        && *next_op == AirTensorOp::MatMul
        && next_args.contains(&binding.value)
    {
        return Some(FusedKernelKind::TransposedMatmul);
    }

    // Pattern 1 + 4: Adjacent elementwise (also covers cross-boundary replay+VJP).
    if is_elementwise_op(op) && is_elementwise_op(next_op) && next_args.contains(&binding.value) {
        return Some(FusedKernelKind::Elementwise);
    }

    None
}

// =============================================================================
// KERNEL NAME ALLOCATION
// =============================================================================

/// Produce the generated identity token for a fused kernel group.
///
/// v1 encodes the kind band plus the group id because the fusion pass does
/// not have access to a string interner. Backends that need named kernels
/// resolve these through their own naming convention. The token is a
/// [`FusionKernelToken`], never a `Symbol`.
fn token_for_kind(kind: FusedKernelKind, group_id: u32) -> FusionKernelToken {
    let base = match kind {
        FusedKernelKind::Elementwise => 1000u32,
        FusedKernelKind::TransposedMatmul => 2000u32,
        FusedKernelKind::ScatterWithNormalization => 3000u32,
        FusedKernelKind::ResidualNorm => 4000,
        FusedKernelKind::NormMatmul => 5000,
        FusedKernelKind::MatmulEpilogue => 6000,
        FusedKernelKind::NormRope => 7000,
        FusedKernelKind::RopeMatmul => 8000,
        FusedKernelKind::InferenceChain => 9000,
    };
    FusionKernelToken(base + group_id)
}

// =============================================================================
// DIAGNOSTIC EMISSION
// =============================================================================

/// Emit fusion diagnostics to stderr.
///
/// Silent when `table` is empty. Single-line summary without verbose;
/// per-group detail with verbose.
fn emit_fusion_diagnostics(table: &FusionTable, verbose: bool) {
    if table.is_empty() {
        return;
    }

    let group_count = table.groups.len();
    let binding_count: usize = table.groups.values().map(|g| g.members.len()).sum();

    if !verbose {
        eprintln!("fusion: merged {binding_count} bindings into {group_count} groups in companion");
        return;
    }

    // Verbose: per-group detail.
    eprintln!("fusion: companion: merged {binding_count} bindings into {group_count} groups");
    for group in table.groups.values() {
        let kind_str = match group.kind {
            FusedKernelKind::Elementwise => "FusedElementwise",
            FusedKernelKind::TransposedMatmul => "FusedTransposedMatmul",
            FusedKernelKind::ScatterWithNormalization => "FusedScatterWithNormalization",
            FusedKernelKind::ResidualNorm => "FusedResidualNorm",
            FusedKernelKind::NormMatmul => "FusedNormMatmul",
            FusedKernelKind::MatmulEpilogue => "FusedMatmulEpilogue",
            FusedKernelKind::NormRope => "FusedNormRope",
            FusedKernelKind::RopeMatmul => "FusedRopeMatmul",
            FusedKernelKind::InferenceChain => "FusedInferenceChain",
        };
        let members: Vec<String> = group.members.iter().map(|v| format!("v{}", v.0)).collect();
        eprintln!(
            "  group {}: {kind_str} members=[{}]",
            group.id,
            members.join(", ")
        );
    }
}

// =============================================================================
// FUSION PASS
// =============================================================================

/// Run the v1 fusion pass on a post-AD companion `AirBlock`.
///
/// Returns the (possibly modified) block and a `FusionTable` of fusion groups.
/// If no fusion opportunities exist, the returned block is the input
/// unchanged and the table is empty.
///
/// When `verbose` is `true`, per-group diagnostic detail is emitted to stderr.
/// When `verbose` is `false`, a single-line summary is emitted (or nothing
/// if no fusion occurred).
#[must_use]
pub fn fuse_companion(block: AirBlock, verbose: bool) -> (AirBlock, FusionTable) {
    let consumer_counts = build_consumer_counts(&block.bindings);
    let mut fusion_table = FusionTable::default();
    let mut group_id = 0u32;
    let mut i = 0;
    while i + 1 < block.bindings.len() {
        let can_absorb = |binding: &AirBinding| {
            Some(binding.value) != block.result
                && consumer_counts.get(&binding.value).copied().unwrap_or(0) == 1
        };
        if !can_absorb(&block.bindings[i]) {
            i += 1;
            continue;
        }
        let Some(mut kind) = try_match(&block.bindings[i], &block.bindings[i + 1]) else {
            i += 1;
            continue;
        };
        let mut end = i + 1;
        while end + 1 < block.bindings.len() && can_absorb(&block.bindings[end]) {
            if try_match(&block.bindings[end], &block.bindings[end + 1]).is_none() {
                break;
            }
            // Preserve legacy pairwise grouping: a legacy pairwise kind
            // (Elementwise, TransposedMatmul, ScatterWithNormalization) must
            // not be extended into an InferenceChain.
            let legacy = |k| {
                matches!(
                    k,
                    FusedKernelKind::Elementwise
                        | FusedKernelKind::TransposedMatmul
                        | FusedKernelKind::ScatterWithNormalization
                )
            };
            if legacy(kind) {
                break;
            }
            kind = FusedKernelKind::InferenceChain;
            end += 1;
        }
        let members: Vec<_> = block.bindings[i..=end].iter().map(|b| b.value).collect();
        fusion_table.register(
            block.bindings[end].value,
            FusionGroup {
                id: group_id,
                kernel_name: token_for_kind(kind, group_id),
                members,
                kind,
            },
        );
        group_id += 1;
        i = end + 1;
    }
    let fused_block = block;

    // --- Phase 3: Diagnostics ---
    emit_fusion_diagnostics(&fusion_table, verbose);

    (fused_block, fusion_table)
}

// =============================================================================
// KERNEL-COUNT MEASUREMENT (ARC-8 fork evidence)
// =============================================================================

/// Count the device kernels the fused block emits: one per tensor-op
/// binding that is not absorbed as a non-root member. Each fusion group
/// contributes exactly its root (the root's kernel), and standalone
/// tensor-op bindings contribute one kernel each; non-root members are
/// folded into their group's kernel and do not count separately.
///
/// This is the kernel-count surface the ARC-8 lowering-fork evidence is
/// measured against: the same block (or a synthetic fork-option variant)
/// fused through [`fuse_companion`] yields the kernel count each OQ1 option
/// would ship to a backend.
#[must_use]
pub fn count_kernels(block: &AirBlock, table: &FusionTable) -> usize {
    block
        .bindings
        .iter()
        .filter(|binding| {
            matches!(binding.expr, AirExpr::TensorOp { .. })
                && !table.is_non_root_member(binding.value)
        })
        .count()
}
