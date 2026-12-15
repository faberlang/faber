//! The program builder: the one way recipe builders, lane lowering and tests
//! write KIR.
//!
//! Pure KIR, no MIR. A [`ProgramBuilder`] assembles stages, scratch, the
//! selection predicate and the extent map into a [`Program`]; a
//! [`KernelBuilder`] writes one kernel.
//!
//! * **Fresh ids.** [`KernelBuilder`] hands out [`VarId`]s and [`FragId`]s that
//!   are unique within the kernel, so a builder never numbers anything by
//!   hand and the validator's "defined once" rule holds by construction.
//! * **Scope-aware blocks.** `if_then`, `if_else`, `for_range` and `loop_`
//!   take a closure that receives the builder again: statements appended
//!   inside the closure go into the nested block, and the block is attached
//!   when the closure returns. A binding made in a nested block is not
//!   visible after it, exactly as in the IR.
//! * **Helpers for every statement and expression.** Statements are methods on
//!   the kernel builder. Expressions are the free functions of [`expr`], which
//!   return plain [`Expr`] values (every expression is pure, so no builder
//!   state is needed to make one).
//! * **Typed handles.** `buffer` returns a [`BufferRef`], `var` returns a
//!   [`Local`], arrays return an [`ArrayRef`]: a mutable local can be assigned,
//!   an immutable binding cannot, and a place is made from the handle that
//!   declared it.
//!
//! The builder does not validate; [`crate::validate::validate`] does. It is
//! deliberately thin. `push` and `param` are the escape hatches for tests of
//! invalid programs.

use crate::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope, SlotOrder};
use crate::fragment::{FragId, FragmentSpec};
use crate::ir::{
    AtomicOp, Axis, Block, Constant, Expr, FaultRecord, FragEpilogue, MemoryOrder, Place, Rounding,
    Scope, Stmt, StorePolicy, VarId,
};
use crate::param::{Access, AlignFact, ExtentMap, Param};
use crate::program::{
    ClassPredicate, Determinism, Kernel, Launch, PrivateArray, Program, RoutineCall, Scratch,
    ScratchInit, SharedArray, Stage, StageSpan, StageWork,
};
use crate::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
use crate::size::Size;
use crate::target::{Target, TargetId};
use crate::types::{AccessWidth, ElemType, ScalarType, Type};
use radix_syntax::KernelTier;

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------

/// A declared buffer parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferRef {
    name: String,
}

impl BufferRef {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The element at `index`.
    pub fn at(&self, index: Expr) -> Place {
        expr::buffer_at(&self.name, index)
    }

    /// A single-element load at `index`.
    pub fn load(&self, index: Expr) -> Expr {
        expr::load(self.at(index))
    }

    /// `width` bytes of a packed buffer from byte offset `byte`, as one
    /// little-endian `u32` ([`Expr::PackedLoad`]).
    pub fn packed_load(&self, byte: Expr, width: AccessWidth) -> Expr {
        expr::packed_load(self.at(byte), width)
    }

    /// `width` bytes of a packed buffer with a proven byte alignment.
    pub fn packed_load_aligned(&self, byte: Expr, width: AccessWidth, align: AlignFact) -> Expr {
        expr::packed_load_aligned(self.at(byte), width, align)
    }
}

impl AsRef<str> for BufferRef {
    fn as_ref(&self) -> &str {
        &self.name
    }
}

/// A declared shared or private array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayRef {
    name: String,
    shared: bool,
}

impl ArrayRef {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The element at `index`.
    pub fn at(&self, index: Expr) -> Place {
        if self.shared {
            expr::shared_at(&self.name, index)
        } else {
            expr::private_at(&self.name, index)
        }
    }

    /// A single-element load at `index`.
    pub fn load(&self, index: Expr) -> Expr {
        expr::load(self.at(index))
    }
}

/// A declared program scratch buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchRef {
    name: String,
}

impl ScratchRef {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn at(&self, index: Expr) -> Place {
        expr::scratch_at(&self.name, index)
    }

    pub fn load(&self, index: Expr) -> Expr {
        expr::load(self.at(index))
    }
}

/// A mutable local (`Var`): the only thing `assign` writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Local {
    id: VarId,
}

impl Local {
    pub const fn id(self) -> VarId {
        self.id
    }

    /// The current value.
    pub fn get(self) -> Expr {
        Expr::Var(self.id)
    }
}

// ---------------------------------------------------------------------------
// Kernel builder
// ---------------------------------------------------------------------------

/// Builds one [`Kernel`].
#[derive(Debug)]
pub struct KernelBuilder {
    name: String,
    signature: Option<Vec<Param>>,
    domain: crate::program::KernelDomain,
    params: Vec<Param>,
    shared: Vec<SharedArray>,
    private: Vec<PrivateArray>,
    assumptions: Vec<Expr>,
    next_var: u32,
    next_frag: u32,
    /// The block stack: `blocks[0]` is the kernel body, the last is the one
    /// statements append to.
    blocks: Vec<Block>,
}

impl KernelBuilder {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            signature: None,
            domain: crate::program::KernelDomain::default(),
            params: Vec::new(),
            shared: Vec::new(),
            private: Vec::new(),
            assumptions: Vec::new(),
            next_var: 0,
            next_frag: 0,
            blocks: vec![Vec::new()],
        }
    }

    /// Pin a separately lowered MIR signature, in binding order. Never derive
    /// this from the finished kernel's parameter list.
    pub fn signature(&mut self, params: Vec<Param>) {
        self.signature = Some(params);
    }

    /// Append dominating kernel-entry assumptions proven before dispatch.
    pub fn assumptions(&mut self, assumptions: Vec<Expr>) {
        self.assumptions = assumptions;
    }

    /// Require lane-domain store ownership.
    pub fn lane_domain(&mut self) {
        self.domain = crate::program::KernelDomain::Lane;
    }

    // ---- parameters -----------------------------------------------------------

    /// Declare a buffer parameter with element-only alignment.
    pub fn buffer(&mut self, name: &str, elem: impl Into<ElemType>, access: Access) -> BufferRef {
        self.aligned_buffer(name, elem, access, AlignFact::Element)
    }

    /// Declare a buffer parameter with a proven alignment.
    pub fn aligned_buffer(
        &mut self,
        name: &str,
        elem: impl Into<ElemType>,
        access: Access,
        align: AlignFact,
    ) -> BufferRef {
        self.params.push(Param::Buffer {
            name: name.to_owned(),
            elem: elem.into(),
            access,
            align,
        });
        BufferRef {
            name: name.to_owned(),
        }
    }

    /// Declare the logical extent of `buffer`'s `axis` (once; a repeat is the
    /// same parameter) and return its value.
    pub fn extent(&mut self, buffer: impl AsRef<str>, axis: u8) -> Expr {
        let buffer = buffer.as_ref();
        let known = self
            .params
            .iter()
            .any(|param| matches!(param, Param::Extent { buffer: b, axis: a } if b == buffer && *a == axis));
        if !known {
            self.params.push(Param::extent(buffer, axis));
        }
        expr::extent_of(buffer, axis)
    }

    /// Declare a by-value scalar parameter and return its value.
    pub fn scalar(&mut self, name: &str, ty: impl Into<Type>) -> Expr {
        self.params.push(Param::Scalar {
            name: name.to_owned(),
            ty: ty.into(),
        });
        expr::scalar_of(name)
    }

    /// Declare a range (lane window) parameter and return its value.
    pub fn range(&mut self, name: &str) -> Expr {
        self.params.push(Param::Range {
            name: name.to_owned(),
        });
        expr::range_of(name)
    }

    /// Declare a slab-origin parameter for `buffer` and return its value.
    pub fn slab_origin(&mut self, buffer: &str) -> Expr {
        self.params.push(Param::SlabOrigin {
            buffer: buffer.to_owned(),
        });
        expr::slab_origin_of(buffer)
    }

    /// Declare one constants block containing the listed 8-byte slots.
    pub fn constants(&mut self, name: &str, slots: Vec<crate::param::ConstantSlot>) {
        self.params.push(Param::Constants {
            name: name.to_owned(),
            slots,
        });
    }

    /// Declare a prebuilt parameter (an escape hatch for tests).
    pub fn param(&mut self, param: Param) {
        self.params.push(param);
    }

    /// Declare a shared array of `len` elements.
    pub fn shared(&mut self, name: &str, elem: impl Into<Type>, len: Size) -> ArrayRef {
        self.shared_array(SharedArray {
            name: name.to_owned(),
            elem: elem.into(),
            len,
            stride: None,
            max_len: None,
        })
    }

    /// Declare a shared array with every field stated (stride, proven bound).
    pub fn shared_array(&mut self, array: SharedArray) -> ArrayRef {
        let name = array.name.clone();
        self.shared.push(array);
        ArrayRef { name, shared: true }
    }

    /// Declare a private (per-thread) array of `len` elements.
    pub fn private(&mut self, name: &str, elem: impl Into<Type>, len: Size) -> ArrayRef {
        self.private_array(PrivateArray {
            name: name.to_owned(),
            elem: elem.into(),
            len,
            max_len: None,
            init: None,
        })
    }

    /// Declare an immutable constant lookup array initialized from scalar constants.
    pub fn const_array(&mut self, name: &str, elem: ScalarType, values: Vec<Constant>) -> ArrayRef {
        let len = Size::lit(u64::try_from(values.len()).unwrap_or(u64::MAX));
        self.private_array(PrivateArray {
            name: name.to_owned(),
            elem: Type::Scalar(elem),
            len,
            max_len: None,
            init: Some(values),
        })
    }

    /// Declare a private array with every field stated.
    pub fn private_array(&mut self, array: PrivateArray) -> ArrayRef {
        let name = array.name.clone();
        self.private.push(array);
        ArrayRef {
            name,
            shared: false,
        }
    }

    // ---- fresh ids ------------------------------------------------------------

    /// A variable id not used before in this kernel.
    pub fn fresh_var(&mut self) -> VarId {
        let id = VarId(self.next_var);
        self.next_var += 1;
        id
    }

    /// A fragment id not used before in this kernel.
    pub fn fresh_frag(&mut self) -> FragId {
        let id = FragId(self.next_frag);
        self.next_frag += 1;
        id
    }

    // ---- statements -----------------------------------------------------------

    /// Append a prebuilt statement to the current block (an escape hatch for
    /// tests of invalid programs).
    ///
    /// # Panics
    ///
    /// Never in practice: the body block is created with the builder and
    /// popped only by the helper that pushed it.
    pub fn push(&mut self, stmt: Stmt) {
        self.blocks
            .last_mut()
            .expect("the body block always exists")
            .push(stmt);
    }

    /// Bind an immutable local and return its value.
    pub fn bind(&mut self, value: Expr) -> Expr {
        let var = self.fresh_var();
        self.push(Stmt::Let { var, value });
        Expr::Var(var)
    }

    /// Declare a mutable local, uninitialized until assigned.
    pub fn declare(&mut self, ty: impl Into<Type>) -> Local {
        let id = self.fresh_var();
        self.push(Stmt::Var {
            var: id,
            ty: ty.into(),
        });
        Local { id }
    }

    /// Declare a mutable local and assign it `init`.
    pub fn var(&mut self, ty: impl Into<Type>, init: Expr) -> Local {
        let local = self.declare(ty);
        self.assign(local, init);
        local
    }

    pub fn assign(&mut self, local: Local, value: Expr) {
        self.push(Stmt::Assign {
            var: local.id,
            value,
        });
    }

    /// A one-element plain store.
    pub fn store(&mut self, target: Place, value: Expr) {
        self.store_with(target, value, AccessWidth::W1, StorePolicy::Plain);
    }

    /// A store with its width and policy stated, at element alignment.
    pub fn store_with(
        &mut self,
        target: Place,
        value: Expr,
        width: AccessWidth,
        policy: StorePolicy,
    ) {
        self.store_aligned(target, value, width, policy, AlignFact::Element);
    }

    /// A store with its width, policy and proven destination alignment stated.
    pub fn store_aligned(
        &mut self,
        target: Place,
        value: Expr,
        width: AccessWidth,
        policy: StorePolicy,
        align: AlignFact,
    ) {
        self.push(Stmt::Store {
            target,
            value,
            width,
            policy,
            align,
        });
    }

    /// Run `body` in a nested block and return it.
    fn nested(&mut self, body: impl FnOnce(&mut Self)) -> Block {
        self.blocks.push(Vec::new());
        body(self);
        self.blocks
            .pop()
            .expect("the nested block was pushed above")
    }

    pub fn if_then(&mut self, cond: Expr, then_body: impl FnOnce(&mut Self)) {
        let then_block = self.nested(then_body);
        self.push(Stmt::If {
            cond,
            then_block,
            else_block: Vec::new(),
        });
    }

    pub fn if_else(
        &mut self,
        cond: Expr,
        then_body: impl FnOnce(&mut Self),
        else_body: impl FnOnce(&mut Self),
    ) {
        let then_block = self.nested(then_body);
        let else_block = self.nested(else_body);
        self.push(Stmt::If {
            cond,
            then_block,
            else_block,
        });
    }

    /// A counted loop over `from..to` in steps of `step`; `body` receives the
    /// loop variable.
    pub fn for_range(
        &mut self,
        from: Expr,
        to: Expr,
        step: Size,
        body: impl FnOnce(&mut Self, Expr),
    ) {
        self.for_with_law(None, from, to, step, body);
    }

    /// A counted loop that names the serial `law` it implements (a
    /// non-associative serial update). The loop steps by one, ascending.
    pub fn for_serial(
        &mut self,
        law: crate::ir::SerialLaw,
        from: Expr,
        to: Expr,
        body: impl FnOnce(&mut Self, Expr),
    ) {
        self.for_with_law(Some(law), from, to, Size::lit(1), body);
    }

    fn for_with_law(
        &mut self,
        law: Option<crate::ir::SerialLaw>,
        from: Expr,
        to: Expr,
        step: Size,
        body: impl FnOnce(&mut Self, Expr),
    ) {
        let var = self.fresh_var();
        let body = self.nested(|builder| body(builder, Expr::Var(var)));
        self.push(Stmt::For {
            var,
            from,
            to,
            step,
            law,
            body,
        });
    }

    /// An uncounted loop, left only by `break_`.
    pub fn loop_(&mut self, body: impl FnOnce(&mut Self)) {
        let body = self.nested(body);
        self.push(Stmt::Loop { body });
    }

    pub fn break_(&mut self) {
        self.push(Stmt::Break);
    }

    pub fn return_(&mut self) {
        self.push(Stmt::Return);
    }

    pub fn barrier(&mut self) {
        self.push(Stmt::Barrier);
    }

    pub fn fence(&mut self, scope: Scope, order: MemoryOrder) {
        self.push(Stmt::Fence { scope, order });
    }

    /// An atomic read-modify-write whose old value is not needed.
    pub fn atomic(
        &mut self,
        op: AtomicOp,
        target: Place,
        value: Expr,
        scope: Scope,
        order: MemoryOrder,
    ) {
        self.push(Stmt::Atomic {
            op,
            target,
            value,
            expected: None,
            scope,
            order,
            result: None,
        });
    }

    /// An atomic read-modify-write; returns the old value.
    pub fn atomic_fetch(
        &mut self,
        op: AtomicOp,
        target: Place,
        value: Expr,
        scope: Scope,
        order: MemoryOrder,
    ) -> Expr {
        let result = self.fresh_var();
        self.push(Stmt::Atomic {
            op,
            target,
            value,
            expected: None,
            scope,
            order,
            result: Some(result),
        });
        Expr::Var(result)
    }

    /// A compare-exchange; returns the old value.
    pub fn compare_exchange(
        &mut self,
        target: Place,
        expected: Expr,
        value: Expr,
        scope: Scope,
        order: MemoryOrder,
    ) -> Expr {
        let result = self.fresh_var();
        self.push(Stmt::Atomic {
            op: AtomicOp::CompareExchange,
            target,
            value,
            expected: Some(expected),
            scope,
            order,
            result: Some(result),
        });
        Expr::Var(result)
    }

    /// A fold over `count` elements; `elem` receives the index variable and
    /// returns the element expression. Returns the result value.
    pub fn fold(
        &mut self,
        op: FoldOp,
        ty: crate::types::ScalarType,
        scope: FoldScope,
        order: FoldOrder,
        count: Size,
        elem: impl FnOnce(Expr) -> Expr,
    ) -> Expr {
        let index = self.fresh_var();
        let result = self.fresh_var();
        let elem = elem(Expr::Var(index));
        self.push(Stmt::Fold(Fold {
            op,
            ty,
            domain: Domain {
                count,
                index,
                elem: Box::new(elem),
            },
            scope,
            order,
            result,
        }));
        Expr::Var(result)
    }

    /// A blocked scan over `count` elements; `elem` and `output` receive the
    /// index variable.
    #[allow(
        clippy::too_many_arguments,
        reason = "a scan states its operation, totals, order and both ends"
    )]
    pub fn scan(
        &mut self,
        op: ScanOp,
        total: ScanTotal,
        count: Size,
        block: Size,
        carry_order: SlotOrder,
        elem: impl FnOnce(Expr) -> Expr,
        output: impl FnOnce(Expr) -> Place,
    ) {
        let index = self.fresh_var();
        let elem = elem(Expr::Var(index));
        let output = output(Expr::Var(index));
        self.push(Stmt::Scan(Scan {
            op,
            total,
            domain: Domain {
                count,
                index,
                elem: Box::new(elem),
            },
            order: ScanOrder::Blocked { block, carry_order },
            output,
        }));
    }

    /// Fill a fresh accumulator fragment with `value`.
    pub fn frag_fill(&mut self, spec: FragmentSpec, value: Expr) -> FragId {
        let frag = self.fresh_frag();
        self.push(Stmt::FragFill { frag, spec, value });
        frag
    }

    /// Load a fresh fragment from `from` with row pitch `pitch`.
    pub fn frag_load(
        &mut self,
        spec: FragmentSpec,
        from: Place,
        pitch: Expr,
        transpose: bool,
    ) -> FragId {
        let frag = self.fresh_frag();
        self.push(Stmt::FragLoad {
            frag,
            spec,
            from,
            pitch,
            transpose,
        });
        frag
    }

    pub fn frag_store(&mut self, frag: FragId, to: Place, pitch: Expr) {
        self.push(Stmt::FragStore {
            frag,
            to,
            pitch,
            epilogue: None,
        });
    }

    /// Store `frag` after applying a register-level `epilogue` to its accumulator tile.
    pub fn frag_store_epilogue(
        &mut self,
        frag: FragId,
        to: Place,
        pitch: Expr,
        epilogue: FragEpilogue,
    ) {
        self.push(Stmt::FragStore {
            frag,
            to,
            pitch,
            epilogue: Some(epilogue),
        });
    }

    /// `acc = a * b + acc`.
    pub fn tile_mma(&mut self, spec: FragmentSpec, a: FragId, b: FragId, acc: FragId) {
        self.push(Stmt::TileMma { spec, a, b, acc });
    }

    /// Whole-tile hardware matrix multiply (`C[tile_row.., tile_col..] = A * B`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul2d(
        &mut self,
        tile_m: u16,
        tile_n: u16,
        simdgroups: u8,
        transpose_right: bool,
        elem: ScalarType,
        acc: ScalarType,
        out_elem: ScalarType,
        a: Place,
        b: Place,
        c: Place,
        m: Expr,
        n: Expr,
        k: Expr,
        tile_row: Expr,
        tile_col: Expr,
    ) {
        self.push(Stmt::Matmul2d {
            tile_m,
            tile_n,
            simdgroups,
            transpose_right,
            elem,
            acc,
            out_elem,
            a,
            b,
            c,
            m,
            n,
            k,
            tile_row,
            tile_col,
        });
    }

    /// Exit the thread with a fault.
    pub fn fault(&mut self, code: u32, detail: Option<Expr>) {
        self.push(Stmt::Fault(FaultRecord { code, detail }));
    }

    /// The finished kernel.
    ///
    /// # Panics
    ///
    /// Never in practice: nested blocks are closed by the closures that open
    /// them, so the stack holds exactly the body here.
    pub fn finish(mut self) -> Kernel {
        assert_eq!(self.blocks.len(), 1, "a nested block was left open");
        let body = self.blocks.pop().expect("the body block always exists");
        Kernel {
            signature: self.signature.unwrap_or_else(|| self.params.clone()),
            domain: self.domain,
            name: self.name,
            params: self.params,
            shared: self.shared,
            private: self.private,
            body,
            assumptions: self.assumptions,
        }
    }
}

// ---------------------------------------------------------------------------
// Program builder
// ---------------------------------------------------------------------------

/// Builds one [`Program`] for one target.
#[derive(Debug)]
pub struct ProgramBuilder {
    name: String,
    target: TargetId,
    tier: KernelTier,
    determinism: Determinism,
    stages: Vec<Stage>,
    scratch: Vec<Scratch>,
    selection: Option<ClassPredicate>,
    extent_map: ExtentMap,
}

impl ProgramBuilder {
    pub fn new(name: &str, target: &Target, tier: KernelTier) -> Self {
        Self {
            name: name.to_owned(),
            target: target.id.clone(),
            tier,
            determinism: Determinism::default(),
            stages: Vec::new(),
            scratch: Vec::new(),
            selection: None,
            extent_map: ExtentMap::default(),
        }
    }

    /// Set the program's determinism (default [`Determinism::Bounded`]).
    pub fn determinism(&mut self, determinism: Determinism) -> &mut Self {
        self.determinism = determinism;
        self
    }

    /// Declare a scratch buffer shared by the stages.
    pub fn scratch(
        &mut self,
        name: &str,
        elem: impl Into<Type>,
        len: Size,
        init: ScratchInit,
    ) -> ScratchRef {
        self.scratch.push(Scratch {
            name: name.to_owned(),
            elem: elem.into(),
            len,
            init,
        });
        ScratchRef {
            name: name.to_owned(),
        }
    }

    /// The predicate that selects this program among shape classes.
    pub fn select(&mut self, predicate: ClassPredicate) -> &mut Self {
        self.selection = Some(predicate);
        self
    }

    /// Map `buffer`'s logical `axis` to the same axis of the same binding.
    pub fn extent_identity(&mut self, buffer: &str, axis: u8) -> &mut Self {
        self.extent_map = std::mem::take(&mut self.extent_map).identity(buffer, axis);
        self
    }

    /// Map a logical extent to a different physical binding axis (a
    /// resident-transpose binding).
    pub fn extent_remapped(&mut self, logical: (&str, u8), physical: (&str, u8)) -> &mut Self {
        self.extent_map = std::mem::take(&mut self.extent_map).remapped(logical, physical);
        self
    }

    /// Append a stage. Every `Extent` parameter of the kernel that has no
    /// extent-map entry yet gets an identity entry; a later `extent_remapped`
    /// call updates that entry in place without creating shadowed duplicates.
    pub fn stage(&mut self, kernel: Kernel, launch: Launch) -> &mut Self {
        for param in &kernel.params {
            if let Param::Extent { buffer, axis } = param
                && self.extent_map.binding(buffer, *axis).is_none()
            {
                self.extent_map = std::mem::take(&mut self.extent_map).identity(buffer, *axis);
            }
        }
        self.stages.push(Stage {
            work: StageWork::Kernel(kernel),
            launch,
            span: StageSpan::default(),
            wide_buffers: Vec::new(),
        });
        self
    }

    /// Append a routine stage: one host-dispatched call. Every `Extent`
    /// parameter of the call that has no extent-map entry yet gets an
    /// identity entry, the way [`Self::stage`] seeds a kernel's.
    pub fn routine(&mut self, call: RoutineCall, launch: Launch) -> &mut Self {
        for param in &call.params {
            if let Param::Extent { buffer, axis } = param
                && self.extent_map.binding(buffer, *axis).is_none()
            {
                self.extent_map = std::mem::take(&mut self.extent_map).identity(buffer, *axis);
            }
        }
        self.stages.push(Stage {
            work: StageWork::Routine(call),
            launch,
            span: StageSpan::default(),
            wide_buffers: Vec::new(),
        });
        self
    }

    /// Declare a buffer whose flattened indexing (including the replica case)
    /// has no 32-bit intermediate. Its individual axes still fit `INDEX_LIMIT`.
    pub fn wide_buffer(&mut self, buffer: &str) -> &mut Self {
        let last = self.stages.len() - 1;
        let stage = &mut self.stages[last];
        stage.wide_buffers.push(buffer.to_owned());
        self
    }

    /// State how the most recently added stage may span partitions.
    ///
    /// # Panics
    ///
    /// When no stage has been added yet.
    pub fn span(&mut self, span: StageSpan) -> &mut Self {
        self.stages.last_mut().expect("span follows a stage").span = span;
        self
    }

    pub fn build(self) -> Program {
        Program {
            name: self.name,
            target: self.target,
            tier: self.tier,
            determinism: self.determinism,
            stages: self.stages,
            scratch: self.scratch,
            selection: self.selection,
            extent_map: self.extent_map,
        }
    }
}

// ---------------------------------------------------------------------------
// Expression helpers
// ---------------------------------------------------------------------------

/// Free functions that make expressions and places.
pub mod expr {
    use super::{AccessWidth, AlignFact, Axis, Expr, Place, Rounding, StorePolicy};
    use crate::ir::{ArithOp, CompareOp, Constant, DotOrder, MathFn, UnaryOp};
    use crate::types::ScalarType;

    // ---- constants ------------------------------------------------------------

    pub fn lit_u32(value: u32) -> Expr {
        lit_int(ScalarType::U32, i128::from(value))
    }

    pub fn lit_i32(value: i32) -> Expr {
        lit_int(ScalarType::I32, i128::from(value))
    }

    pub fn lit_u64(value: u64) -> Expr {
        lit_int(ScalarType::U64, i128::from(value))
    }

    pub fn lit_f32(value: f32) -> Expr {
        lit_float(ScalarType::F32, f64::from(value))
    }

    pub fn lit_f64(value: f64) -> Expr {
        lit_float(ScalarType::F64, value)
    }

    pub fn lit_bool(value: bool) -> Expr {
        Expr::Const(Constant::Bool(value))
    }

    /// An integer constant of any integer or raw-bits type.
    pub fn lit_int(ty: ScalarType, value: i128) -> Expr {
        Expr::Const(Constant::Int { ty, value })
    }

    pub fn lit_float(ty: ScalarType, value: f64) -> Expr {
        Expr::Const(Constant::Float { ty, value })
    }

    // ---- operators ------------------------------------------------------------

    pub fn neg(a: Expr) -> Expr {
        Expr::Unary(UnaryOp::Neg, Box::new(a))
    }

    pub fn not(a: Expr) -> Expr {
        Expr::Unary(UnaryOp::Not, Box::new(a))
    }

    pub fn bit_not(a: Expr) -> Expr {
        Expr::Unary(UnaryOp::BitNot, Box::new(a))
    }

    pub fn add(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Add, a, b)
    }

    pub fn wrap_add(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::WrapAdd, a, b)
    }

    pub fn sub(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Sub, a, b)
    }

    pub fn mul(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Mul, a, b)
    }

    pub fn div(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Div, a, b)
    }

    pub fn rem(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Rem, a, b)
    }

    pub fn bit_and(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::BitAnd, a, b)
    }

    pub fn bit_or(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::BitOr, a, b)
    }

    pub fn bit_xor(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::BitXor, a, b)
    }

    pub fn shl(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Shl, a, b)
    }

    pub fn shr(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Shr, a, b)
    }

    pub fn and(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::And, a, b)
    }

    pub fn or(a: Expr, b: Expr) -> Expr {
        Expr::arith(ArithOp::Or, a, b)
    }

    /// An explicit fused multiply-add: `a * b + c` with one rounding.
    pub fn fma(a: Expr, b: Expr, c: Expr) -> Expr {
        Expr::Fma(Box::new(a), Box::new(b), Box::new(c))
    }

    pub fn eq(a: Expr, b: Expr) -> Expr {
        Expr::compare(CompareOp::Eq, a, b)
    }

    pub fn ne(a: Expr, b: Expr) -> Expr {
        Expr::compare(CompareOp::Ne, a, b)
    }

    pub fn lt(a: Expr, b: Expr) -> Expr {
        Expr::compare(CompareOp::Lt, a, b)
    }

    pub fn le(a: Expr, b: Expr) -> Expr {
        Expr::compare(CompareOp::Le, a, b)
    }

    pub fn gt(a: Expr, b: Expr) -> Expr {
        Expr::compare(CompareOp::Gt, a, b)
    }

    pub fn ge(a: Expr, b: Expr) -> Expr {
        Expr::compare(CompareOp::Ge, a, b)
    }

    pub fn select(cond: Expr, then: Expr, otherwise: Expr) -> Expr {
        Expr::Select {
            cond: Box::new(cond),
            then: Box::new(then),
            otherwise: Box::new(otherwise),
        }
    }

    /// A plain, nearest-even conversion.
    pub fn convert(value: Expr, to: ScalarType) -> Expr {
        convert_with(value, to, StorePolicy::Plain, Rounding::NearestEven)
    }

    /// `value` as a 32-bit index (or any other 32-bit unsigned count): a plain
    /// conversion to `u32`.
    ///
    /// Integer arithmetic is exact, so a sum, difference or product of
    /// 32-bit integers is a wider value and a printer computes it at 64 bits.
    /// A program that means a 32-bit index says so here: it asserts the
    /// exact value fits a `u32` (the oracle reports one that does not), and a
    /// printer computes the `+`, `-` and `*` under the conversion at 32 bits.
    /// A place's index, a loop's bound and a `u32` cell's value that are
    /// arithmetic are stated this way.
    pub fn index(value: Expr) -> Expr {
        convert(value, ScalarType::U32)
    }

    /// A conversion with its policy and rounding stated.
    pub fn convert_with(
        value: Expr,
        to: ScalarType,
        policy: StorePolicy,
        rounding: Rounding,
    ) -> Expr {
        Expr::Convert {
            value: Box::new(value),
            to,
            policy,
            rounding,
        }
    }

    /// The bits of `value` read as `to`, a type of the same size.
    pub fn bitcast(value: Expr, to: ScalarType) -> Expr {
        Expr::Bitcast {
            value: Box::new(value),
            to,
        }
    }

    pub fn math(func: MathFn, args: Vec<Expr>) -> Expr {
        Expr::Math { func, args }
    }

    /// A one-argument math function.
    pub fn math1(func: MathFn, a: Expr) -> Expr {
        math(func, vec![a])
    }

    /// A two-argument math function.
    pub fn math2(func: MathFn, a: Expr, b: Expr) -> Expr {
        math(func, vec![a, b])
    }

    // ---- memory ---------------------------------------------------------------

    pub fn buffer_at(param: &str, index: Expr) -> Place {
        Place::Buffer {
            param: param.to_owned(),
            index: Box::new(index),
        }
    }

    pub fn shared_at(array: &str, index: Expr) -> Place {
        Place::Shared {
            array: array.to_owned(),
            index: Box::new(index),
        }
    }

    pub fn private_at(array: &str, index: Expr) -> Place {
        Place::Private {
            array: array.to_owned(),
            index: Box::new(index),
        }
    }

    pub fn scratch_at(name: &str, index: Expr) -> Place {
        Place::Scratch {
            name: name.to_owned(),
            index: Box::new(index),
        }
    }

    /// A one-element load.
    pub fn load(from: Place) -> Expr {
        Expr::load(from, AccessWidth::W1, AlignFact::Element)
    }

    /// A load of `width` consecutive elements with a stated alignment.
    pub fn load_wide(from: Place, width: AccessWidth, align: AlignFact) -> Expr {
        Expr::load(from, width, align)
    }

    pub fn extract(vector: Expr, lane: u8) -> Expr {
        Expr::Extract {
            vector: Box::new(vector),
            lane,
        }
    }

    /// A dot product in target-defined order.
    pub fn dot(a: Expr, b: Expr, width: AccessWidth) -> Expr {
        Expr::Dot {
            a: Box::new(a),
            b: Box::new(b),
            width,
            order: DotOrder::Target,
        }
    }

    pub fn mul_hi(a: Expr, b: Expr) -> Expr {
        Expr::MulHi(Box::new(a), Box::new(b))
    }

    /// The word of `a op b` at carrier: the exact result reduced modulo the
    /// carrier's width. Legalized KIR only; raw validation refuses it.
    pub fn word(op: crate::ir::WordOp, carrier: ScalarType, a: Expr, b: Expr) -> Expr {
        Expr::Word {
            op,
            carrier,
            a: Box::new(a),
            b: Box::new(b),
        }
    }

    /// Whether the exact result of `a op b` leaves carrier's range. Legalized
    /// KIR only; raw validation refuses it.
    pub fn overflows(op: crate::ir::WordOp, carrier: ScalarType, a: Expr, b: Expr) -> Expr {
        Expr::Overflows {
            op,
            carrier,
            a: Box::new(a),
            b: Box::new(b),
        }
    }

    /// A `d64` operation ([`crate::ir::DecimalOp`]) over `args`.
    pub fn decimal(op: crate::ir::DecimalOp, args: Vec<Expr>) -> Expr {
        Expr::Decimal { op, args }
    }

    /// `width` bytes of a packed buffer at a byte offset, as a `u32`.
    pub fn packed_load(from: Place, width: AccessWidth) -> Expr {
        packed_load_aligned(from, width, AlignFact::Bytes(1))
    }

    /// `width` bytes of a packed buffer with a proven byte alignment.
    pub fn packed_load_aligned(from: Place, width: AccessWidth, align: AlignFact) -> Expr {
        Expr::PackedLoad { from, width, align }
    }

    /// `acc` plus the exact dot product of the four byte lanes of `a` and `b`.
    pub fn int_dot(a: Expr, b: Expr, acc: Expr, a_signed: bool, b_signed: bool) -> Expr {
        Expr::IntDot {
            a: Box::new(a),
            b: Box::new(b),
            acc: Box::new(acc),
            a_signed,
            b_signed,
        }
    }

    /// Pack four exact integer lanes in low-to-high byte order and form an integer dot.
    /// Lanes are widened before masking so narrow scalar slots are accepted.
    pub fn int_dot_lanes(a: [Expr; 4], b: [Expr; 4], a_signed: bool, b_signed: bool) -> Expr {
        fn pack(lanes: [Expr; 4], signed: bool) -> Expr {
            let ty = if signed {
                ScalarType::I64
            } else {
                ScalarType::U64
            };
            lanes
                .into_iter()
                .enumerate()
                .fold(lit_u32(0), |word, (i, lane)| {
                    let byte = convert(
                        bit_and(convert(lane, ty), lit_int(ty, 255)),
                        ScalarType::U32,
                    );
                    // The masked byte times its positional factor fits in u32.
                    // Multiplication avoids an exact shift that some targets cannot lower.
                    bit_or(
                        word,
                        convert(mul(byte, lit_u32(1u32 << (i * 8))), ScalarType::U32),
                    )
                })
        }
        int_dot(
            pack(a, a_signed),
            pack(b, b_signed),
            lit_i32(0),
            a_signed,
            b_signed,
        )
    }

    /// The low 16 bits of a `u32` read as a 16-bit float and widened to `f32`.
    pub fn float_from_bits(bits: Expr, format: crate::ir::FloatBits) -> Expr {
        Expr::FloatFromBits {
            bits: Box::new(bits),
            format,
        }
    }

    /// An `f32` rounded (nearest-even) to a 16-bit float in the low 16 bits of a `u32`.
    pub fn float_to_bits(value: Expr, format: crate::ir::FloatBits) -> Expr {
        Expr::FloatToBits {
            value: Box::new(value),
            format,
        }
    }

    pub fn subgroup_broadcast(value: Expr, lane: Expr) -> Expr {
        Expr::SubgroupBroadcast {
            value: Box::new(value),
            lane: Box::new(lane),
        }
    }

    /// The value of `value` in workgroup lane 0, the same in every lane.
    pub fn workgroup_broadcast(value: Expr) -> Expr {
        Expr::WorkgroupBroadcast {
            value: Box::new(value),
        }
    }

    pub fn subgroup_shuffle(value: Expr, src_lane: Expr) -> Expr {
        Expr::SubgroupShuffle {
            value: Box::new(value),
            src_lane: Box::new(src_lane),
        }
    }

    // ---- ids and parameters ---------------------------------------------------

    pub fn thread_id(axis: Axis) -> Expr {
        Expr::ThreadId(axis)
    }

    pub fn group_id(axis: Axis) -> Expr {
        Expr::GroupId(axis)
    }

    pub fn group_size(axis: Axis) -> Expr {
        Expr::GroupSize(axis)
    }

    pub fn thread_x() -> Expr {
        Expr::ThreadId(Axis::X)
    }

    pub fn group_x() -> Expr {
        Expr::GroupId(Axis::X)
    }

    pub fn group_size_x() -> Expr {
        Expr::GroupSize(Axis::X)
    }

    pub fn subgroup_lane() -> Expr {
        Expr::SubgroupLane
    }

    pub fn subgroup_width() -> Expr {
        Expr::SubgroupWidth
    }

    pub fn extent_of(buffer: &str, axis: u8) -> Expr {
        Expr::ExtentOf {
            buffer: buffer.to_owned(),
            axis,
        }
    }

    pub fn scalar_of(name: &str) -> Expr {
        Expr::ScalarOf(name.to_owned())
    }

    pub fn field_of(param: &str, field: &str) -> Expr {
        Expr::FieldOf {
            param: param.to_owned(),
            field: field.to_owned(),
        }
    }

    pub fn range_of(name: &str) -> Expr {
        Expr::RangeOf(name.to_owned())
    }

    pub fn slab_origin_of(buffer: &str) -> Expr {
        Expr::SlabOriginOf(buffer.to_owned())
    }

    pub fn var(id: crate::ir::VarId) -> Expr {
        Expr::Var(id)
    }
}
