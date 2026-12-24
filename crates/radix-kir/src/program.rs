//! Programs, stages, scratch and launches.
//!
//! ```text
//! Program { name, target, tier, determinism, stages, scratch, selection, extent_map }
//! Stage   { work: Kernel | Routine, launch, span }     // run in list order
//! Scratch { name, elem, len, init: Zero | Undefined }  // device buffers shared by stages
//! Kernel  { name, params, shared, private, body }
//! Launch  { workgroup: [Size; 3], grid: [Size; 3] }
//! ```
//!
//! * **One `Program` is the launched unit.** One stage covers the common case.
//!   A grid reduce combines its slots in one or two stages sharing a partials
//!   scratch, and adds a separate terms stage ahead of them when a computed
//!   term cannot fuse (up to three in all); a scan is three stages sharing summary
//!   scratch (and optional group totals); a fused producer-and-reduce entry
//!   declares its zeroed scratch words. Staging adds no statement kinds.
//! * **The tier is one per program**, because the grammar makes it a kernel
//!   property. No node carries its own tier.
//! * **Determinism is opt-in, per program.** [`Determinism::Bounded`] (the
//!   default) promises the tier's bounds and nothing about bits across
//!   launches: a hardware-ordered (`Target`) fold is allowed at every tier,
//!   and a printer may let its backend contract `a * b + c`.
//!   [`Determinism::Deterministic`] promises bit-reproducible results *on one
//!   target*, including across N partitions of that target (a spanned or
//!   partitioned run gives the bits of a single launch). To keep the promise
//!   the validator refuses a `Target`-ordered float fold and atomic float
//!   accumulation by name (scans have only the defined `Blocked` order), and
//!   every printer disables backend contraction, so only an explicit
//!   [`crate::ir::Expr::Fma`] fuses. Mixed-vendor runs are never
//!   bit-identical in either mode: transcendentals, matrix tiles and the
//!   hardware's rounding differ by vendor.
//! * **A program is built per target.** One builder runs once per
//!   [`crate::target::Target`]; an artifact keys programs by (name, target,
//!   shape class). When shapes select among classes, each class is its own
//!   program and carries the selection predicate ([`ClassPredicate`]) over
//!   extents that the planner computed, so the dispatcher evaluates data
//!   instead of replaying planner logic.
//! * **Launch ownership.** Each stage's [`Launch`] is the workgroup shape and
//!   grid its body needs, as `Size` expressions over named extents. `grid` is
//!   the number of workgroups per axis. The dispatcher launches exactly that.
//! * **Shared arrays** carry `len` (total elements, including any padding the
//!   builder added from the target's `shared_pad`) and an optional `stride`
//!   (elements per logical row, when the builder views the array as 2-D). When
//!   `len` folds to a literal the validator checks it against the target; when
//!   it does not, the array must declare `max_len`, an upper bound the builder
//!   proved (or enforces with a run-time guard that refuses the launch).
//! * **Private arrays** allow dynamic indexing: the serial row-statistics fold
//!   is a 128-element array indexed by column modulo 128 over a run-time
//!   width.
//! * **A routine stage has no KIR body.** Its [`StageWork::Routine`] names an
//!   operation (for example a GEMM served from a native library through the
//!   target's routine table, [`crate::target::Target::routine`]) and carries
//!   buffer and extent parameters like a kernel. The host dispatches it as a
//!   single invocation: the launch must fold to a 1x1 grid, the span must be
//!   [`StageSpan::First`], and the validator refuses anything else.

use crate::ir::{Block, CompareOp, Constant, Expr};
use crate::param::{ExtentMap, Param};
use crate::size::{ExtentBindings, NamedExtents, Size, SizeError, SlotSize};
use crate::target::TargetId;
use crate::types::{ElemType, ScalarType, Type};
use radix_syntax::KernelTier;
use std::fmt;

/// The launched unit: one or more stages over shared scratch.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Program {
    pub name: String,
    pub target: TargetId,
    pub tier: KernelTier,
    /// Whether the program promises bit-reproducible results on one target.
    pub determinism: Determinism,
    pub stages: Vec<Stage>,
    pub scratch: Vec<Scratch>,
    /// For a class chosen by shape: when this program is selected.
    pub selection: Option<ClassPredicate>,
    /// The artifact's table from logical extents to dispatcher bindings.
    pub extent_map: ExtentMap,
}

/// What a program promises about reproducibility, orthogonal to its tier.
///
/// The tier says how precise the arithmetic is; the determinism says whether
/// its bits repeat.
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum Determinism {
    /// The tier's bounds hold and nothing more: a hardware-ordered fold is
    /// allowed at every tier, and the backend may contract `a * b + c`.
    /// Results agree across routes and launch shapes within the reduction
    /// bound, not bit for bit. Exact domains (integers, raw bits, `d64`,
    /// coordinates, and Arg extrema) are bitwise exact anyway. Float Max/Min
    /// may differ in signed-zero ties and NaN payloads.
    #[default]
    Bounded,
    /// Bit-reproducible on one target, including across N partitions of it.
    /// Float folds must have a `Defined` order, atomic float accumulation is
    /// refused, and printers disable backend contraction (only an explicit
    /// `Fma` fuses). Mixed-vendor runs are still not bit-identical.
    Deterministic,
}

impl Determinism {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bounded => "bounded",
            Self::Deterministic => "deterministic",
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Stage {
    pub work: StageWork,
    pub launch: Launch,
    /// How the launch may span the partitions of a logical device.
    pub span: StageSpan,
    /// Buffers whose flattened element addresses are computed at full width.
    /// The builder still keeps every individual extent in the 32-bit domain.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wide_buffers: Vec<String>,
}

/// The work one stage does: a KIR kernel body the printer lowers, or one
/// host-dispatched call to a named target routine.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum StageWork {
    Kernel(Kernel),
    Routine(RoutineCall),
}

/// A routine call: one invocation of a named operation with buffer and
/// extent parameters, like a kernel's. Which targets serve it is the
/// target's routine table ([`crate::target::Target::routine`]), not a
/// property of the call.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RoutineCall {
    pub name: String,
    pub params: Vec<Param>,
    pub op: RoutineOp,
}

impl RoutineCall {
    /// The routine's element type: the `out` buffer's element as a scalar,
    /// or `None` when it is not a plain scalar buffer.
    pub fn elem(&self) -> Option<ScalarType> {
        let RoutineOp::Gemm { out, .. } = &self.op;
        self.params.iter().find_map(|param| match param {
            Param::Buffer {
                name,
                elem: ElemType::Value(Type::Scalar(scalar)),
                ..
            } if name == out => Some(*scalar),
            _ => None,
        })
    }
}

/// What a routine computes. The operands name the call's buffer parameters.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum RoutineOp {
    /// `out = left * right` for row-major `m`x`k` times `k`x`n` matrices.
    Gemm {
        left: String,
        right: String,
        out: String,
        m: Size,
        k: Size,
        n: Size,
    },
}

impl RoutineOp {
    /// The operation kind, the routine table's key.
    pub const fn kind(&self) -> RoutineOpKind {
        match self {
            Self::Gemm { .. } => RoutineOpKind::Gemm,
        }
    }
}

/// The kind of a routine operation, [`RoutineOp`] without its operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RoutineOpKind {
    Gemm,
}

impl RoutineOpKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Gemm => "gemm",
        }
    }
}

impl Stage {
    /// The kernel body, when this stage runs one. A routine stage has none:
    /// readers that lower a body use this and refuse a routine by name.
    pub fn kernel(&self) -> Option<&Kernel> {
        match &self.work {
            StageWork::Kernel(kernel) => Some(kernel),
            StageWork::Routine(_) => None,
        }
    }

    /// The kernel body, mutably, when this stage runs one. Builders and test
    /// fixtures that adjust a kernel stage in place use this.
    pub fn kernel_mut(&mut self) -> Option<&mut Kernel> {
        match &mut self.work {
            StageWork::Kernel(kernel) => Some(kernel),
            StageWork::Routine(_) => None,
        }
    }

    /// The stage's name: the kernel's or the routine's.
    pub fn name(&self) -> &str {
        match &self.work {
            StageWork::Kernel(kernel) => kernel.name.as_str(),
            StageWork::Routine(call) => call.name.as_str(),
        }
    }

    /// Every parameter of the stage's work, whichever kind it is.
    pub fn params(&self) -> &[Param] {
        match &self.work {
            StageWork::Kernel(kernel) => &kernel.params,
            StageWork::Routine(call) => &call.params,
        }
    }

    /// The `Range` parameter that carries this stage's lane window, when its
    /// span splits lanes ([`StageSpan::SplitLanes`]). A fault in such a stage
    /// numbers its lane by the window's `first` plus the invocation's grid
    /// position, so the lowest faulting lane of every partition is the lowest
    /// of the whole launch.
    pub fn lane_window(&self) -> Option<&str> {
        match &self.span {
            StageSpan::SplitLanes { range, .. } => Some(range.as_str()),
            _ => None,
        }
    }
}

/// How a stage's launch may span the partitions of a logical device.
///
/// This is the program's statement of what the launch writes; the
/// dispatcher builds `radix-device-core`'s `LaunchSpan` from it one to one
/// and never re-derives it from the plan. A split names the stage kernel's
/// `Range` parameter: the runtime rewrites that window per partition and
/// launches each partition's share of the grid, the kernel adds the window's
/// `first` to its position, keeps every stride at its whole value, and does
/// nothing at or past `end` (see [`crate::ir::Expr::RangeOf`]). A split needs
/// a linear launch (grid and workgroup `y` and `z` are 1).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StageSpan {
    /// Lane `l` writes only its own unit of each owned write, so the lanes
    /// `[0, lanes)` split into contiguous ranges.
    SplitLanes {
        range: String,
        lanes: Size,
        owned: Vec<OwnedWrite>,
        /// Each stated component independently covers every load of this buffer and is proven by
        /// validation. A buffer with no stated window is gathered whole. The gather window is the
        /// union over every load, since an in-extent gather retains the local slab.
        #[serde(default)]
        reads: Vec<ReadWindow>,
    },
    /// Each run of `workgroups_per_unit` workgroups writes only its own unit
    /// of each owned write, so the workgroups split into contiguous ranges.
    SplitWorkgroups {
        range: String,
        workgroups_per_unit: u32,
        owned: Vec<OwnedWrite>,
        /// Each stated component covers one unit's reads of the named buffer
        /// in that buffer's own read bytes: a GEMV weight's unit reads
        /// `rows per workgroup × K × weight element bytes`, which the owned
        /// output's unit does not describe. A cooperative kernel's windows
        /// are the builder's statement, reported as asserted; a read-only
        /// slab with no stated window is refused at dispatch rather than
        /// guessed.
        #[serde(default)]
        reads: Vec<ReadWindow>,
    },
    /// The whole launch runs on every partition and computes the same bytes
    /// there (for example a single-lane combine).
    Replicate,
    /// No split is stated: run on the first partition and broadcast.
    First { reason: SpanReason },
    /// Workgroup units ordered as `u = tile_row * columns + column`.
    /// All owned writes share the tile shape and must be ascending. A unit
    /// owns only its row intervals, clipped at each row end and total_bytes;
    /// the gaps between intervals are not written by that unit.
    SplitWorkgroupsTiled {
        range: String,
        workgroups_per_unit: u32,
        tile: WriteTile,
        owned: Vec<OwnedWrite>,
        #[serde(default)]
        reads: Vec<ReadWindow>,
    },
}

/// Row-major shape shared by the writes of a tiled split.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WriteTile {
    pub rows: u32,
    pub columns: u32,
    pub stride_bytes: Size,
}

impl Default for StageSpan {
    fn default() -> Self {
        Self::First {
            reason: SpanReason::Unstated,
        }
    }
}

/// One output a split unit owns, in ascending or mirrored unit order.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum UnitOrder {
    /// Unit `u` owns bytes starting at `u * bytes_per_unit`.
    #[default]
    Ascending,
    /// Unit `u` owns `[total_bytes - (u + 1) * bytes_per_unit,
    /// total_bytes - u * bytes_per_unit)`, clipped at zero. Reverse scans
    /// use this order so traversal blocks own their mirrored output blocks.
    Mirrored,
}

impl UnitOrder {
    pub const fn is_ascending(&self) -> bool {
        matches!(self, Self::Ascending)
    }
}

/// One output a split unit owns: `bytes_per_unit` consecutive bytes of the
/// target, with its extent and direction stated explicitly.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OwnedWrite {
    pub target: WriteTarget,
    pub bytes_per_unit: Size,
    /// Whether units proceed from byte zero or count down from the end.
    ///
    /// Always serialized: postcard is not self-describing, so skipping the
    /// default here would shift every later field of the binary image.
    #[serde(default)]
    pub order: UnitOrder,
    /// Every byte the units own together. Ascending units are clipped at this
    /// end; mirrored units count down from it and are clipped at byte zero.
    pub total_bytes: Size,
}

/// A read requirement on a buffer for a lane split. The gather window is the
/// union over every load of that buffer, since an in-extent gather retains the
/// local slab.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReadWindow {
    pub target: WriteTarget,
    pub relative: Option<RelativeRead>,
    /// Absolute byte `(offset, length)` from the start of the buffer.
    pub absolute: Option<(Size, Size)>,
}

/// A lane-relative read window in bytes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RelativeRead {
    pub bytes_per_unit: Size,
    pub before_bytes: Size,
    pub after_bytes: Size,
    /// Partition cuts must be multiples of this many lanes.
    #[serde(default = "unit_alignment")]
    pub align_rows: u64,
}

fn unit_alignment() -> u64 {
    1
}

/// The memory an owned write lands in.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum WriteTarget {
    /// A buffer parameter of the stage's kernel.
    Buffer(String),
    /// A scratch buffer of the program.
    Scratch(String),
}

/// Why a stage runs on the first partition. One to one with
/// `radix-device-core`'s `SpanFallback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum SpanReason {
    WritesNotLaneLocal,
    Recipe,
    Staged,
    NoLaneRange,
    NotLinear,
    Unstated,
}

impl SpanReason {
    pub const fn name(self) -> &'static str {
        match self {
            Self::WritesNotLaneLocal => "writes-not-lane-local",
            Self::Recipe => "recipe",
            Self::Staged => "staged",
            Self::NoLaneRange => "no-lane-range",
            Self::NotLinear => "not-linear",
            Self::Unstated => "unstated",
        }
    }
}

/// A device buffer shared by the stages of a program.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Scratch {
    pub name: String,
    pub elem: Type,
    pub len: Size,
    pub init: ScratchInit,
}

/// What a scratch buffer holds before the first stage runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ScratchInit {
    /// Zeroed by the dispatcher; stages may rely on it.
    Zero,
    Undefined,
}

impl ScratchInit {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Undefined => "undefined",
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Kernel {
    /// Independently pinned ABI order. MIR lowering projects the source
    /// signature here; native builders snapshot their declaration order.
    pub signature: Vec<Param>,
    /// Lane kernels require disjoint plain stores; cooperative recipes own
    /// their synchronization explicitly.
    pub domain: KernelDomain,
    pub name: String,
    pub params: Vec<Param>,
    pub shared: Vec<SharedArray>,
    pub private: Vec<PrivateArray>,
    pub body: Block,
    /// Host-enforced prelaunch assumptions dominating every lane of this kernel.
    pub assumptions: Vec<Expr>,
}

/// The cooperation contract of a kernel body.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum KernelDomain {
    #[default]
    Cooperative,
    /// One workgroup represents one source-level outer lane.
    CooperativeOuter,
    Lane,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SharedArray {
    pub name: String,
    pub elem: Type,
    /// Total elements, including padding.
    pub len: Size,
    pub stride: Option<u32>,
    /// A proven upper bound on `len` in elements; required when `len` does not
    /// fold to a literal.
    pub max_len: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PrivateArray {
    pub name: String,
    pub elem: Type,
    pub len: Size,
    /// A proven upper bound on `len` in elements; required when `len` does not
    /// fold to a literal.
    pub max_len: Option<u64>,
    /// Optional compile-time constant elements for an immutable lookup table.
    /// When `Some`, `len` must equal `init.len()` and writes are refused.
    pub init: Option<Vec<Constant>>,
}

/// The workgroup shape and the grid (workgroups per axis) a stage needs.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Launch {
    pub workgroup: [Size; 3],
    pub grid: [Size; 3],
}

impl Launch {
    /// A one-dimensional launch: `workgroup` threads per group, `groups` groups.
    pub fn linear(workgroup: Size, groups: Size) -> Self {
        Self {
            workgroup: [workgroup, Size::lit(1), Size::lit(1)],
            grid: [groups, Size::lit(1), Size::lit(1)],
        }
    }

    /// Evaluate both shapes against bound extents with checked arithmetic.
    ///
    /// # Errors
    ///
    /// Any axis that cannot be evaluated.
    pub fn eval(&self, extents: &NamedExtents) -> Result<([u64; 3], [u64; 3]), SizeError> {
        let one = |sizes: &[Size; 3]| -> Result<[u64; 3], SizeError> {
            Ok([
                sizes[0].eval(extents)?,
                sizes[1].eval(extents)?,
                sizes[2].eval(extents)?,
            ])
        };
        Ok((one(&self.workgroup)?, one(&self.grid)?))
    }

    /// Resolve every extent name to the binding slot `slot_of` gives it.
    pub fn resolve(&self, slot_of: &mut impl FnMut(&str) -> Option<u32>) -> SlotLaunch {
        SlotLaunch {
            workgroup: std::array::from_fn(|axis| self.workgroup[axis].resolve(slot_of)),
            grid: std::array::from_fn(|axis| self.grid[axis].resolve(slot_of)),
        }
    }

    /// [`check_fault_lanes`] for the axes a printer can see: a launch whose
    /// sizes are not all literals is checked where its extents are bound
    /// (the dispatcher), so it passes here.
    ///
    /// # Errors
    ///
    /// The launch is literal and has too many lanes.
    pub fn check_literal_fault_lanes(&self) -> Result<(), FaultLaneError> {
        self.check_literal_fault_lanes_with_limit(FAULT_LANE_LIMIT)
    }

    /// Check literal launch sizes against a backend's narrower record limit.
    pub fn check_literal_fault_lanes_with_limit(&self, limit: u64) -> Result<(), FaultLaneError> {
        match self.eval(&NamedExtents::new()) {
            Ok((workgroup, grid)) => check_fault_lanes_with_limit(workgroup, grid, limit),
            Err(_) => Ok(()),
        }
    }
}

/// The largest element count a bound tensor may have: `2^32 - 2^16`.
///
/// Unless the builder states otherwise, a kernel indexes in 32 bits and rounds counts up by a
/// block, tile or lane count (`(n + b - 1) / b`) in the same width. A tensor
/// of at most this many elements keeps every such round-up, every row
/// offset below the tensor's own size and every block count under `2^32`
/// for blocks of up to 65536; a larger one would wrap silently (a reduction
/// returning its identity, an offset landing in the wrong row). The
/// dispatcher and the oracle admit a launch only after
/// [`check_index_domain`] holds; a shape outside it is refused by name, never
/// computed.
pub const INDEX_LIMIT: u64 = u32::MAX as u64 - 0xFFFF;

/// A bound tensor outside the 32-bit index domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexDomainError {
    pub buffer: String,
    /// The tensor's element count, or `None` when it does not fit 64 bits.
    pub elements: Option<u64>,
    /// Limit for the flattened address computation.
    pub limit: u64,
}

impl fmt::Display for IndexDomainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.limit != INDEX_LIMIT {
            return write!(
                f,
                "buffer `{}` exceeds the addressable extent for its wide slab (axis limit {INDEX_LIMIT}, element limit {})",
                self.buffer, self.limit
            );
        }
        match self.elements {
            Some(elements) => write!(
                f,
                "buffer `{}` has {elements} elements; kernels index in 32 bits, so a tensor holds at most {INDEX_LIMIT}",
                self.buffer
            ),
            None => write!(
                f,
                "buffer `{}` has more than 2^64 elements; kernels index in 32 bits, so a tensor holds at most {INDEX_LIMIT}",
                self.buffer
            ),
        }
    }
}

impl std::error::Error for IndexDomainError {}

/// Refuse a launch whose bound tensors do not all fit [`INDEX_LIMIT`]: every
/// buffer in `buffers` that has extents bound must hold at most that many
/// elements (the product of its axes). A buffer with no bound extent is not
/// checked here.
///
/// # Errors
///
/// The first buffer outside the domain.
pub fn check_index_domain<'a>(
    buffers: impl IntoIterator<Item = &'a str>,
    extents: &NamedExtents,
) -> Result<(), IndexDomainError> {
    check_buffer_index_domains(
        buffers.into_iter().map(|buffer| (buffer, (), INDEX_LIMIT)),
        |buffer, (), axis| extents.get(buffer, axis),
    )
}

/// [`check_index_domain`] with extents keyed by the binding slot of each
/// buffer instead of its name. A buffer with no slot or no axis-0 extent is skipped.
///
/// # Errors
///
/// The first buffer outside the domain.
pub fn check_slot_index_domain<'a>(
    buffers: impl IntoIterator<Item = (&'a str, Option<u32>)>,
    extents: &ExtentBindings,
) -> Result<(), IndexDomainError> {
    check_buffer_index_domains(
        buffers
            .into_iter()
            .map(|(buffer, slot)| (buffer, slot, INDEX_LIMIT)),
        |_, slot, axis| extents.get(slot?, axis),
    )
}

pub(crate) fn check_buffer_index_domains<'a, Key: Copy>(
    buffers: impl IntoIterator<Item = (&'a str, Key, u64)>,
    extent: impl Fn(&str, Key, u8) -> Option<u64>,
) -> Result<(), IndexDomainError> {
    for (buffer, key, limit) in buffers {
        let Some(first) = extent(buffer, key, 0) else {
            continue;
        };
        let mut elements = Some(first);
        let mut axes_fit = first <= INDEX_LIMIT;
        for axis in 1..=u8::MAX {
            let Some(axis_extent) = extent(buffer, key, axis) else {
                break;
            };
            axes_fit &= axis_extent <= INDEX_LIMIT;
            elements = elements.and_then(|count| count.checked_mul(axis_extent));
        }
        if (limit != INDEX_LIMIT && !axes_fit) || elements.is_none_or(|count| count > limit) {
            return Err(IndexDomainError {
                buffer: buffer.to_owned(),
                elements,
                limit,
            });
        }
    }
    Ok(())
}

/// Cap the byte extent as well as the element index on a wide buffer. The
/// signed offset domain works for CPU addressing and every wide emitter.
pub(crate) fn wide_index_limit(elem: &ElemType) -> u64 {
    match elem {
        ElemType::Value(ty) if ty.size_bytes() != 0 => {
            (i64::MAX as u64) / u64::from(ty.size_bytes())
        }
        _ => INDEX_LIMIT,
    }
}

/// The most lanes a launch that writes a fault record may have: `2^63 - 1`.
///
/// The record's lane word holds the winning lane plus one, and its top bit is
/// the lock on the code and detail words, so `lane + 1` must stay below
/// `2^63`. A larger launch would let a lane's word reach the lock bit, or wrap
/// to the "no fault" zero, and is refused by name instead.
pub const FAULT_LANE_LIMIT: u64 = i64::MAX as u64;

/// A launch with more lanes than a fault record can number.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultLaneError {
    /// The launch's lane count, or `None` when it does not fit 64 bits.
    pub lanes: Option<u64>,
    /// The maximum lane count for the backend.
    pub limit: u64,
}

impl fmt::Display for FaultLaneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.lanes {
            Some(lanes) => write!(
                f,
                "a launch of {lanes} lanes writes a fault record, which numbers at most {} lanes",
                self.limit
            ),
            None => write!(
                f,
                "a launch of more than 2^64 lanes writes a fault record, which numbers at most {} lanes",
                self.limit
            ),
        }
    }
}

impl std::error::Error for FaultLaneError {}

/// Refuse an evaluated launch (`workgroup` threads per group, `grid` groups)
/// whose lane count is past [`FAULT_LANE_LIMIT`]. Call it for each stage that
/// binds the fault record.
///
/// # Errors
///
/// The launch has too many lanes.
pub fn check_fault_lanes(workgroup: [u64; 3], grid: [u64; 3]) -> Result<(), FaultLaneError> {
    check_fault_lanes_with_limit(workgroup, grid, FAULT_LANE_LIMIT)
}

/// Check evaluated launch sizes against a backend's narrower record limit.
pub fn check_fault_lanes_with_limit(
    workgroup: [u64; 3],
    grid: [u64; 3],
    limit: u64,
) -> Result<(), FaultLaneError> {
    let lanes = workgroup
        .into_iter()
        .chain(grid)
        .try_fold(1u64, u64::checked_mul);
    match lanes {
        Some(lanes) if lanes <= limit => Ok(()),
        lanes => Err(FaultLaneError { lanes, limit }),
    }
}

/// A predicate over extents that selects a shape class.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ClassPredicate {
    Always,
    Compare { lhs: Size, op: CompareOp, rhs: Size },
    All(Vec<ClassPredicate>),
    Any(Vec<ClassPredicate>),
    Not(Box<ClassPredicate>),
}

impl ClassPredicate {
    /// Evaluate against bound extents.
    ///
    /// # Errors
    ///
    /// A `Size` that cannot be evaluated.
    pub fn eval(&self, extents: &NamedExtents) -> Result<bool, SizeError> {
        Ok(match self {
            Self::Always => true,
            Self::Compare { lhs, op, rhs } => op.holds(lhs.eval(extents)?, rhs.eval(extents)?),
            Self::All(parts) => {
                for part in parts {
                    if !part.eval(extents)? {
                        return Ok(false);
                    }
                }
                true
            }
            Self::Any(parts) => {
                for part in parts {
                    if part.eval(extents)? {
                        return Ok(true);
                    }
                }
                false
            }
            Self::Not(inner) => !inner.eval(extents)?,
        })
    }
}

/// The workgroup shape and the grid a stage needs, with extents resolved to
/// binding slots ([`Launch::resolve`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SlotLaunch {
    pub workgroup: [SlotSize; 3],
    pub grid: [SlotSize; 3],
}

impl SlotLaunch {
    /// Evaluate both shapes against bound extents, as [`Launch::eval`].
    ///
    /// # Errors
    ///
    /// Any axis that cannot be evaluated.
    pub fn eval(&self, extents: &ExtentBindings) -> Result<([u64; 3], [u64; 3]), SizeError> {
        let one = |sizes: &[SlotSize; 3]| -> Result<[u64; 3], SizeError> {
            Ok([
                sizes[0].eval(extents)?,
                sizes[1].eval(extents)?,
                sizes[2].eval(extents)?,
            ])
        };
        Ok((one(&self.workgroup)?, one(&self.grid)?))
    }
}

/// A [`ClassPredicate`] with extents resolved to binding slots.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SlotPredicate {
    Always,
    Compare {
        lhs: SlotSize,
        op: CompareOp,
        rhs: SlotSize,
    },
    All(Vec<SlotPredicate>),
    Any(Vec<SlotPredicate>),
    Not(Box<SlotPredicate>),
}

impl SlotPredicate {
    /// Evaluate against bound extents, short-circuiting as
    /// [`ClassPredicate::eval`].
    ///
    /// # Errors
    ///
    /// A `SlotSize` that cannot be evaluated.
    pub fn eval(&self, extents: &ExtentBindings) -> Result<bool, SizeError> {
        Ok(match self {
            Self::Always => true,
            Self::Compare { lhs, op, rhs } => op.holds(lhs.eval(extents)?, rhs.eval(extents)?),
            Self::All(parts) => {
                for part in parts {
                    if !part.eval(extents)? {
                        return Ok(false);
                    }
                }
                true
            }
            Self::Any(parts) => {
                for part in parts {
                    if part.eval(extents)? {
                        return Ok(true);
                    }
                }
                false
            }
            Self::Not(inner) => !inner.eval(extents)?,
        })
    }
}

impl ClassPredicate {
    /// Resolve every extent name to the binding slot `slot_of` gives it.
    pub fn resolve(&self, slot_of: &mut impl FnMut(&str) -> Option<u32>) -> SlotPredicate {
        match self {
            Self::Always => SlotPredicate::Always,
            Self::Compare { lhs, op, rhs } => SlotPredicate::Compare {
                lhs: lhs.resolve(slot_of),
                op: *op,
                rhs: rhs.resolve(slot_of),
            },
            Self::All(parts) => {
                SlotPredicate::All(parts.iter().map(|part| part.resolve(slot_of)).collect())
            }
            Self::Any(parts) => {
                SlotPredicate::Any(parts.iter().map(|part| part.resolve(slot_of)).collect())
            }
            Self::Not(inner) => SlotPredicate::Not(Box::new(inner.resolve(slot_of))),
        }
    }
}

impl Kernel {
    /// Byte offset of `slot` in this kernel's constants block. Slots are
    /// eight-byte aligned.
    pub fn constant_offset(&self, slot: &crate::param::ConstantSlot) -> Option<u32> {
        use crate::param::constant_slot_offset;
        self.params.iter().find_map(|param| {
            let Param::Constants { slots, .. } = param else {
                return None;
            };
            slots
                .iter()
                .position(|candidate| candidate == slot)
                .and_then(|index| constant_slot_offset(slots, index))
        })
    }

    /// Whether the body can report a fault site: it contains a `Fault` whose
    /// code is a site number of the host's reflected table, not a fatal class
    /// ([`crate::FAULT_FATAL_BOUNDS`], [`crate::FAULT_FATAL_ARITHMETIC`],
    /// [`crate::FAULT_FATAL_GATHER_BOUNDS`],
    /// [`crate::FAULT_FATAL_GATHER_SIGNED_BOUNDS`]). The
    /// Cranelift printer ends the chunk with a status for a fatal class and
    /// binds the device fault record
    /// ([`crate::printer::BindingSource::FaultRecord`]) only for the stages
    /// that report a site, so the status can name the site in it.
    pub fn reports_site(&self) -> bool {
        use crate::ir::Stmt;
        let mut found = false;
        crate::walk::for_each_stmt(&self.body, &mut |stmt| {
            if let Stmt::Fault(record) = stmt {
                found |= record.code & 0x8000_0000 == 0;
            }
        });
        found
    }

    /// Whether the body can fault: it contains a `Fault`, a store or a
    /// conversion with the trapping policy (a GPU printer writes the fault
    /// record for a value that does not fit), or an exact 64-bit signed
    /// `+`, `-` or `*` that can leave the signed word. A GPU printer binds the
    /// device fault record ([`crate::printer::BindingSource::FaultRecord`])
    /// for the stages that do.
    pub fn faults(&self) -> bool {
        self.faults_with_scratch(&[])
    }

    /// [`Kernel::faults`] for a stage whose program declares `scratch`, so a
    /// scratch element's type is known to the exact-arithmetic scan.
    pub fn faults_with_scratch(&self, scratch: &[Scratch]) -> bool {
        use crate::ir::{Expr, Stmt, StorePolicy};
        let mut found = false;
        crate::walk::for_each_stmt(&self.body, &mut |stmt| {
            found |= matches!(
                stmt,
                Stmt::Fault(_)
                    | Stmt::Store {
                        policy: StorePolicy::Trapping,
                        ..
                    }
            );
        });
        crate::walk::for_each_expr_in_block(&self.body, &mut |expr| {
            found |= matches!(
                expr,
                Expr::Convert {
                    policy: StorePolicy::Trapping,
                    ..
                }
            );
        });
        found || crate::typing::signed_arithmetic_faults(self, scratch)
    }

    /// The exact signed 64-bit `+`, `-` or `*` expressions whose result can
    /// leave the word, keyed by `std::ptr::from_ref` of the expression: the
    /// same classification that makes [`Self::faults_with_scratch`] true, so
    /// every site in the set has the fault record to fault through. A site
    /// outside the set is one typing proves stays inside the word (a literal
    /// operand pins the result), and it needs no overflow check. The keys are
    /// valid only while this kernel remains in place and its body is unchanged.
    pub fn signed_word_sites(
        &self,
        scratch: &[Scratch],
    ) -> std::collections::BTreeMap<usize, &'static str> {
        crate::typing::signed_word_sites(self, scratch)
    }

    /// The `(record parameter, field)` pairs this kernel reads, in order: the
    /// fields a printer that loads a record's fields up front must load.
    pub fn record_fields_read(&self) -> Vec<(String, String)> {
        use crate::ir::Expr;
        let mut fields = std::collections::BTreeSet::new();
        crate::walk::for_each_expr_in_block(&self.body, &mut |expr| {
            if let Expr::FieldOf { param, field } = expr {
                fields.insert((param.clone(), field.clone()));
            }
        });
        fields.into_iter().collect()
    }

    /// Whether speculative fault selection or single-lane replay is unsafe.
    /// Reads of writable storage can change the winning lane, while a barrier
    /// cannot run with the other lanes of its workgroup masked out. Scratch
    /// written by this stage is not restored for the single-lane replay.
    pub fn prevents_speculative_prefix(&self) -> bool {
        use crate::ir::{Expr, Place, Stmt};
        use crate::param::{Access, Param};
        let mut found = !self.shared.is_empty();
        let mut written_scratch = std::collections::BTreeSet::new();
        crate::walk::for_each_stmt(&self.body, &mut |stmt| {
            if let Stmt::Store {
                target: Place::Scratch { name, .. },
                ..
            } = stmt
            {
                written_scratch.insert(name.clone());
            }
            // These operations have implicit reads or need cooperating lanes.
            found |= matches!(
                stmt,
                Stmt::Atomic { .. }
                    | Stmt::FragLoad { .. }
                    | Stmt::FragStore { .. }
                    | Stmt::TileMma { .. }
                    | Stmt::Fold(_)
                    | Stmt::Scan(_)
                    | Stmt::Matmul2d { .. }
                    | Stmt::Barrier
            );
        });
        crate::walk::for_each_expr_in_block(&self.body, &mut |expr| {
            found |= matches!(
                expr,
                Expr::SubgroupBroadcast { .. }
                    | Expr::SubgroupShuffle { .. }
                    | Expr::WorkgroupBroadcast { .. }
                    | Expr::SubgroupLane
            );
            let (Expr::Load { from, .. } | Expr::PackedLoad { from, .. }) = expr else {
                return;
            };
            if let Place::Buffer { param, .. } = from {
                found |= self.params.iter().any(|p| matches!(p,
                    Param::Buffer { name, access: Access::Write | Access::ReadWrite, .. } if name == param));
            }
            if let Place::Scratch { name, .. } = from {
                found |= written_scratch.contains(name);
            }
        });
        found
    }

    /// The program scratch buffers this kernel reads or writes, in name
    /// order: the scratch a printer binds for the stage.
    pub fn scratch_names(&self) -> Vec<String> {
        use crate::ir::{Expr, Place, Stmt};
        let mut names = std::collections::BTreeSet::new();
        let mut place = |place: &Place| {
            if let Place::Scratch { name, .. } = place {
                names.insert(name.clone());
            }
        };
        crate::walk::for_each_stmt(&self.body, &mut |stmt| match stmt {
            Stmt::Store { target, .. } | Stmt::Atomic { target, .. } => place(target),
            Stmt::Scan(scan) => place(&scan.output),
            Stmt::FragLoad { from, .. } => place(from),
            Stmt::FragStore { to, .. } => place(to),
            Stmt::Matmul2d { a, b, c, .. } => {
                place(a);
                place(b);
                place(c);
            }
            _ => {}
        });
        crate::walk::for_each_expr_in_block(&self.body, &mut |expr| {
            if let Expr::Load { from, .. } | Expr::PackedLoad { from, .. } = expr {
                place(from);
            }
        });
        names.into_iter().collect()
    }
}

impl Program {
    /// Whether every buffer parameter of every stage that has bound extents
    /// fits the 32-bit index domain ([`INDEX_LIMIT`]).
    ///
    /// # Errors
    ///
    /// The first tensor outside the domain.
    pub fn check_index_domain(&self, extents: &NamedExtents) -> Result<(), IndexDomainError> {
        check_buffer_index_domains(
            self.stages.iter().flat_map(|stage| {
                stage.params().iter().filter_map(|param| match param {
                    Param::Buffer { name, elem, .. } => Some((
                        name.as_str(),
                        (),
                        if stage.wide_buffers.contains(name) {
                            wide_index_limit(elem)
                        } else {
                            INDEX_LIMIT
                        },
                    )),
                    _ => None,
                })
            }),
            |name, (), axis| extents.get(name, axis),
        )
    }

    /// Every `(buffer, axis)` extent named by an `Extent` parameter of any
    /// kernel, as `(kernel, buffer, axis)`.
    pub fn extent_params(&self) -> Vec<(&str, &str, u8)> {
        let mut out = Vec::new();
        for stage in &self.stages {
            for param in stage.params() {
                if let Param::Extent { buffer, axis } = param {
                    out.push((stage.name(), buffer.as_str(), *axis));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_prefix_tracks_scratch_reads_and_writes_by_name() {
        use crate::build::{KernelBuilder, expr};
        use crate::types::AccessWidth;

        let place = |name| expr::scratch_at(name, expr::lit_u32(0));
        let mut builder = KernelBuilder::new("scratch");
        builder.store(place("written"), expr::lit_u32(1));
        let write_only = builder.finish();
        assert!(!write_only.prevents_speculative_prefix());

        let mut builder = KernelBuilder::new("scratch");
        builder.bind(expr::load(place("read")));
        builder.store(place("written"), expr::lit_u32(1));
        assert!(!builder.finish().prevents_speculative_prefix());

        for packed in [false, true] {
            let mut builder = KernelBuilder::new("scratch");
            let load = if packed {
                expr::packed_load(place("same"), AccessWidth::W1)
            } else {
                expr::load(place("same"))
            };
            // A read preceding a write can still see another lane's write.
            builder.bind(load);
            builder.if_then(expr::lit_bool(true), |body| {
                body.store(place("same"), expr::lit_u32(1));
            });
            assert!(builder.finish().prevents_speculative_prefix());
        }
    }

    #[test]
    fn a_fault_record_numbers_fewer_than_two_to_the_sixty_third_lanes() {
        assert_eq!(check_fault_lanes([1024, 1, 1], [1 << 22, 1, 1]), Ok(()));
        assert_eq!(
            check_fault_lanes([1, 1, 1], [FAULT_LANE_LIMIT, 1, 1]),
            Ok(())
        );
        assert_eq!(
            check_fault_lanes([1, 1, 1], [FAULT_LANE_LIMIT + 1, 1, 1]).map_err(|e| e.lanes),
            Err(Some(FAULT_LANE_LIMIT + 1))
        );
        assert_eq!(check_fault_lanes([2047, 1, 1], [1 << 20, 1, 1]), Ok(()));
        assert_eq!(check_fault_lanes([1, 1, 1], [0x7fff_ffff, 1, 1]), Ok(()));
        assert!(check_fault_lanes([1 << 40, 1, 1], [1 << 40, 1, 1]).is_err());
        let launch = Launch::linear(Size::lit(1024), Size::lit(1 << 53));
        assert!(launch.check_literal_fault_lanes().is_err());
        // A launch that needs extents is checked where they are bound.
        let launch = Launch::linear(Size::lit(1024), Size::extent("x", 0));
        assert_eq!(launch.check_literal_fault_lanes(), Ok(()));
    }

    #[test]
    fn launch_evaluates_against_bound_extents() {
        let launch = Launch::linear(Size::lit(128), Size::extent("x", 0));
        let bound = NamedExtents::new().with("x", 0, 40);
        assert_eq!(launch.eval(&bound), Ok(([128, 1, 1], [40, 1, 1])));
        assert!(launch.eval(&NamedExtents::new()).is_err());
    }

    #[test]
    fn class_predicates_evaluate_as_data() {
        let one_row = ClassPredicate::Compare {
            lhs: Size::extent("x", 0),
            op: CompareOp::Eq,
            rhs: Size::lit(1),
        };
        let wide = ClassPredicate::Compare {
            lhs: Size::extent("w", 1),
            op: CompareOp::Ge,
            rhs: Size::lit(4096),
        };
        let class = ClassPredicate::All(vec![one_row.clone(), wide.clone()]);
        let yes = NamedExtents::new().with("x", 0, 1).with("w", 1, 8192);
        let no = NamedExtents::new().with("x", 0, 2).with("w", 1, 8192);
        assert_eq!(class.eval(&yes), Ok(true));
        assert_eq!(class.eval(&no), Ok(false));
        assert_eq!(ClassPredicate::Any(vec![one_row, wide]).eval(&no), Ok(true));
        assert_eq!(ClassPredicate::Not(Box::new(class)).eval(&yes), Ok(false));
        assert_eq!(ClassPredicate::Always.eval(&NamedExtents::new()), Ok(true));
    }
}
