//! One stage as a native chunk executor: the entry, the argument rows, the
//! lane loop and the status exits.

use super::stripe::{RuntimeStripe, row_stripes, runtime_row_stripe_specs};
use super::values::{Val, carriers, scalar_carrier};
use super::words::{self, Word};
use super::{Lowered, impossible, internal, not_yet};
use crate::abi::{self, PackedArgRepr};
use crate::descriptor_flags;
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, FuncRef, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind,
    Value, types,
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{DataDescription, Linkage, Module};
use radix_kir::ir::{
    Block as KirBlock, Constant, Expr, MemorySpace, Place, Stmt, StorePolicy, VarId,
};
use radix_kir::param::{BoundParam, Param};
use radix_kir::printer::kernel_stages_only;
use radix_kir::printer::{Binding, BindingSource, PrintError, PrintedStage};
use radix_kir::semantics::{self, Number};
use radix_kir::types::{ElemType, ScalarType, Type, VectorWidth};
use radix_kir::{ConstantValue, ConstantsBlock, Program, Size, Stage};
use std::collections::{BTreeMap, HashMap};
use std::mem::{offset_of, size_of};

/// What one cell of a buffer or scratch row holds.
#[derive(Clone, Debug)]
pub(super) enum Cell {
    Scalar(ScalarType),
    Aggregate(Type),
}

impl Cell {
    pub fn size(&self) -> u32 {
        match self {
            Self::Scalar(scalar) => scalar.size_bytes(),
            Self::Aggregate(ty) => ty.size_bytes(),
        }
    }
}

/// One buffer or scratch row of the argument array, loaded once per chunk.
#[derive(Clone, Debug)]
pub(super) struct Row {
    pub cell: Cell,
    /// The launch snapshot loads observe.
    pub read: Value,
    /// The private copy stores land in (null for a read-only row).
    pub scratch: Value,
    /// The number of whole cells in the row.
    pub count: Value,
}

/// A KIR local.
pub(super) enum Local {
    /// An immutable binding.
    Value(Val),
    /// A mutable local: its type and one Cranelift variable per carrier.
    Var { ty: Type, vars: Vec<Variable> },
}

pub(super) struct Lane<'a, 'm> {
    pub b: FunctionBuilder<'a>,
    pub module: &'m mut JITModule,
    pub stage: &'a Stage,
    pub program: &'a Program,
    pub pointer: types::Type,
    pub position: Variable,
    pub detail: Variable,
    pub advance: Block,
    pub done: Block,
    pub recoverable: Block,
    pub fatal_bounds: Block,
    pub fatal_arith: Block,
    pub fatal_cross_entropy_zero_weight: Block,
    pub fatal_gather: Block,
    pub fatal_prologue: Block,
    pub status: Value,
    pub buffers: BTreeMap<String, Row>,
    pub scratch: BTreeMap<String, Row>,
    pub private: BTreeMap<String, Row>,
    pub extents: BTreeMap<(String, u8), Value>,
    pub scalars: BTreeMap<String, Val>,
    pub ranges: BTreeMap<String, Val>,
    pub slab_origins: BTreeMap<String, Val>,
    /// The launch's workgroup shape `[x, y, z]` and total lanes per workgroup (`x * y * z`),
    /// plus the grid shape `[x, y, z]` (which may be empty).
    pub workgroup_shape: [Value; 3],
    pub workgroup_total: Value,
    pub grid_shape: [Value; 3],
    /// Whether the launch is one lane (a one-thread, one-group grid): the stage is a
    /// single sequential call, so a read of a write target sees the call's own earlier
    /// writes (see `cell_address`). A grid of lanes reads the launch snapshot, except for a cell
    /// the lane stores to itself (see `own_cells`).
    pub sequential: bool,
    /// The places the stage stores to, kept for their cell.
    /// A grid lane's load reads its row's scratch only for a cell it stores to itself: the
    /// scratch is one private copy per binding, shared by every lane of a chunk, so another
    /// lane's write to a different cell of the same row must not be read. A load of any other
    /// cell reads the launch snapshot, so the chunk a lane runs in never changes its result.
    pub own_cells: Vec<Place>,
    /// Per-row `(stride, offset)` when every store to a `Buffer` or `Scratch` row lands inside
    /// `[offset + lane * stride, offset + (lane + 1) * stride)`: any load inside this lane's own
    /// stripe reads its scratch, while loads outside it read the launch snapshot.
    pub row_stripes: HashMap<(MemorySpace, String), (i64, i64)>,
    /// Per-row runtime `Size` stride when every store to a `Buffer` or `Scratch` row lands inside
    /// `[lane * stride, (lane + 1) * stride)` via a unit-stride `0..stride` loop.
    pub runtime_row_stripes: HashMap<(MemorySpace, String), RuntimeStripe>,
    /// The immutable `Let` bindings of the kernel body: an index spelled through one of them
    /// names the same cell as the expression it binds.
    pub aliases: HashMap<VarId, Expr>,
    pub locals: HashMap<VarId, Local>,
    /// The integer interpretation of each carrier (see [`Word`]).
    pub words: HashMap<Value, Word>,
    /// The integer interpretation of each mutable local: the join of every value its
    /// assignments give it, on every path, to a fixed point.
    pub var_words: HashMap<VarId, Word>,
    /// The scalar type of every scalar binding of the kernel body.
    pub word_types: HashMap<VarId, ScalarType>,
    pub breaks: Vec<Block>,
    pub bindings: Vec<Binding>,
    pub libm: HashMap<String, FuncRef>,
    /// Whether a prologue check already failed (an `i8` flag, or none yet).
    bad: Option<Value>,
}

/// Lower stage `index` of `program` into `module` under symbol `entry`.
/// The named refusal for a routine stage, which the CPU lane lowering does
/// not lower (Part 1 keeps every backend kernel-only).
fn routine_stage_error(stage: &Stage) -> PrintError {
    PrintError::RoutineStage {
        stage: 0,
        routine: stage.name().to_owned(),
        printer: super::PRINTER,
    }
}

pub(super) fn lower_stage(
    module: &mut JITModule,
    program: &Program,
    index: usize,
    entry: &str,
) -> Result<Lowered, PrintError> {
    let stage = &program.stages[index];
    kernel_stages_only(program, super::PRINTER)?;
    admit_stage(stage)?;
    let pointer = module.isa().pointer_type();
    let mut signature = module.make_signature();
    signature.params = vec![
        AbiParam::new(types::I64),
        AbiParam::new(types::I64),
        AbiParam::new(pointer),
        AbiParam::new(types::I64),
        AbiParam::new(pointer),
    ];
    let id = module
        .declare_function(entry, Linkage::Export, &signature)
        .map_err(|error| internal(format!("declaring `{entry}`: {error}")))?;
    let mut context = module.make_context();
    context.func.signature = signature;
    let mut builder_context = FunctionBuilderContext::new();
    let bindings;
    {
        let builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let config = module.isa().frontend_config();
        let mut lane = Lane::new(builder, module, program, stage, pointer);
        lane.emit()?;
        bindings = std::mem::take(&mut lane.bindings);
        lane.b.seal_all_blocks();
        lane.b.finalize(config);
    }
    Ok(Lowered {
        id,
        context,
        stage: PrintedStage {
            entry: entry.to_owned(),
            launch: stage.launch.clone(),
            bindings,
        },
    })
}

/// Whether two places name a cell of the same row (its array), whatever their indices.
fn same_row(left: &Place, right: &Place) -> bool {
    match (left, right) {
        (Place::Buffer { param: a, .. }, Place::Buffer { param: b, .. })
        | (Place::Shared { array: a, .. }, Place::Shared { array: b, .. })
        | (Place::Private { array: a, .. }, Place::Private { array: b, .. })
        | (Place::Scratch { name: a, .. }, Place::Scratch { name: b, .. }) => a == b,
        _ => false,
    }
}

/// Whether `left` and `right` are the same index expression once every immutable `Let` binding
/// is resolved: a load spelled through a bound local names the cell its store wrote.
fn same_index(left: &Expr, right: &Expr, aliases: &HashMap<VarId, Expr>, depth: usize) -> bool {
    if left == right {
        return true;
    }
    // A `Let` cannot reference itself, so this bound only rules out a malformed body.
    if depth == 0 {
        return false;
    }
    match (left, right) {
        (Expr::Var(id), _) if aliases.contains_key(id) => {
            same_index(&aliases[id], right, aliases, depth - 1)
        }
        (_, Expr::Var(id)) if aliases.contains_key(id) => {
            same_index(left, &aliases[id], aliases, depth - 1)
        }
        _ => false,
    }
}

/// The immutable `Let` bindings of `block` and every block nested in it, plus every place its
/// stores write.
fn scan_body(block: &KirBlock, aliases: &mut HashMap<VarId, Expr>, cells: &mut Vec<Place>) {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                aliases.insert(*var, value.clone());
            }
            Stmt::Store { target, .. } => cells.push(target.clone()),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                scan_body(then_block, aliases, cells);
                scan_body(else_block, aliases, cells);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => scan_body(body, aliases, cells),
            _ => {}
        }
    }
}

/// The structural limits of the subset: no workgroup shared memory (a
/// barrier-free lane grid has no use for it) and literal private array lengths.
fn admit_stage(stage: &Stage) -> Result<(), PrintError> {
    let Some(kernel) = stage.kernel() else {
        return Err(routine_stage_error(stage));
    };
    if !kernel.shared.is_empty() {
        return Err(not_yet("shared arrays"));
    }
    for array in &kernel.private {
        let Size::Literal(len) = array.len else {
            return Err(not_yet("a private array whose length is not a literal"));
        };
        let cell = cell_of_type(&array.elem)?;
        if len
            .checked_mul(u64::from(cell.size()))
            .and_then(|n| u32::try_from(n).ok())
            .is_none()
        {
            // target: Cranelift private arrays are sized by a 32-bit byte count
            return Err(impossible("a private array larger than 2^32 bytes"));
        }
    }
    Ok(())
}

fn cell_of(ty: &ElemType) -> Result<Cell, PrintError> {
    match ty {
        ElemType::Packed(_) => Ok(Cell::Scalar(ScalarType::U8)),
        ElemType::Value(ty) => cell_of_type(ty),
    }
}

fn cell_of_type(ty: &Type) -> Result<Cell, PrintError> {
    match ty {
        Type::Scalar(scalar) => Ok(Cell::Scalar(*scalar)),
        Type::Vector { .. } => Err(not_yet("vector buffer elements")),
        Type::Record(_) | Type::Decimal128 => Ok(Cell::Aggregate(ty.clone())),
    }
}

impl Lane<'_, '_> {
    /// Whether `place` is provably one of the cells this lane stores to itself.
    ///
    /// The row's scratch is one private copy per binding, shared by every lane of a chunk, so a
    /// cell only reads back the lane's own value when this lane wrote it: the load names the
    /// same row and the same index as one of the stage's stores, once its immutable `Let`
    /// bindings are resolved, so a store and the load that reads it back in one block agree even
    /// when the index is spelled through a local.
    pub(super) fn owns_cell(&self, place: &Place) -> bool {
        self.own_cells.iter().any(|own| {
            same_row(own, place) && same_index(own.index(), place.index(), &self.aliases, 256)
        })
    }

    pub(super) fn row_stripe_of(&self, place: &Place) -> Option<(i64, i64)> {
        let key = match place {
            Place::Buffer { param, .. } => (MemorySpace::Global, param.clone()),
            Place::Scratch { name, .. } => (MemorySpace::Scratch, name.clone()),
            Place::Shared { .. } | Place::Private { .. } => return None,
        };
        self.row_stripes.get(&key).copied()
    }

    pub(super) fn runtime_row_stripe_of(&self, place: &Place) -> Option<&RuntimeStripe> {
        let key = match place {
            Place::Buffer { param, .. } => (MemorySpace::Global, param.clone()),
            Place::Scratch { name, .. } => (MemorySpace::Scratch, name.clone()),
            Place::Shared { .. } | Place::Private { .. } => return None,
        };
        self.runtime_row_stripes.get(&key)
    }

    pub(super) fn linear_lane(&mut self) -> Option<Value> {
        let pos = self.b.use_var(self.position);
        match &self.stage.span {
            radix_kir::StageSpan::SplitLanes { range, .. } => {
                let first = self.ranges.get(range)?.parts.first().copied()?;
                Some(self.b.ins().iadd(first, pos))
            }
            _ => Some(pos),
        }
    }
}

impl<'a, 'm> Lane<'a, 'm> {
    fn new(
        mut b: FunctionBuilder<'a>,
        module: &'m mut JITModule,
        program: &'a Program,
        stage: &'a Stage,
        pointer: types::Type,
    ) -> Self {
        let mut aliases = HashMap::new();
        let mut own_cells = Vec::new();
        if let Some(kernel) = stage.kernel() {
            scan_body(&kernel.body, &mut aliases, &mut own_cells);
        }
        let row_stripes = row_stripes(stage);
        let runtime_row_stripes = runtime_row_stripe_specs(stage);
        let position = b.declare_var(types::I64);
        let detail = b.declare_var(types::I64);
        let advance = b.create_block();
        let done = b.create_block();
        let recoverable = b.create_block();
        let fatal_bounds = b.create_block();
        let fatal_arith = b.create_block();
        let fatal_cross_entropy_zero_weight = b.create_block();
        let fatal_gather = b.create_block();
        let fatal_prologue = b.create_block();
        let zero = Value::from_u32(0);
        Self {
            b,
            module,
            stage,
            program,
            pointer,
            position,
            detail,
            advance,
            done,
            recoverable,
            fatal_bounds,
            fatal_arith,
            fatal_cross_entropy_zero_weight,
            fatal_gather,
            fatal_prologue,
            status: zero,
            buffers: BTreeMap::new(),
            scratch: BTreeMap::new(),
            private: BTreeMap::new(),
            extents: BTreeMap::new(),
            scalars: BTreeMap::new(),
            ranges: BTreeMap::new(),
            slab_origins: BTreeMap::new(),
            workgroup_shape: [zero, zero, zero],
            workgroup_total: zero,
            grid_shape: [zero, zero, zero],
            sequential: stage
                .launch
                .workgroup
                .iter()
                .chain(&stage.launch.grid)
                .all(|size| matches!(size, Size::Literal(1))),
            // `lower_stage` refuses routine stages, so this only runs for a
            // kernel stage; the default keeps a defensive caller honest.
            own_cells,
            row_stripes,
            runtime_row_stripes,
            aliases,
            locals: HashMap::new(),
            words: HashMap::new(),
            var_words: HashMap::new(),
            word_types: HashMap::new(),
            breaks: Vec::new(),
            bindings: Vec::new(),
            libm: HashMap::new(),
            bad: None,
        }
    }

    pub fn emit(&mut self) -> Result<(), PrintError> {
        let entry = self.b.create_block();
        self.b.append_block_params_for_function_params(entry);
        self.b.switch_to_block(entry);
        let params = self.b.block_params(entry).to_vec();
        let (lane_start, lane_end, args, args_len) = (params[0], params[1], params[2], params[3]);
        self.status = params[4];
        self.b.def_var(self.position, lane_start);
        let none = self.b.ins().iconst(types::I64, 0);
        self.b.def_var(self.detail, none);
        let end = lane_end;

        self.prologue(args, args_len, lane_start, lane_end)?;

        let head = self.b.create_block();
        let body = self.b.create_block();
        let bad = self.bad.take();
        match bad {
            Some(bad) => {
                self.b.ins().brif(bad, self.fatal_prologue, &[], head, &[]);
            }
            None => {
                self.b.ins().jump(head, &[]);
            }
        }
        self.b.switch_to_block(head);
        let lane = self.b.use_var(self.position);
        let more = self.b.ins().icmp(IntCC::UnsignedLessThan, lane, end);
        self.b.ins().brif(more, body, &[], self.done, &[]);

        self.b.switch_to_block(body);
        self.init_private_arrays()?;
        let Some(kernel) = self.stage.kernel() else {
            // kernel_stages_only refused routine stages before lowering began.
            return Err(internal("a routine stage has no kernel body to lower"));
        };
        let kernel_body = &kernel.body;
        let types = words::binding_types(kernel_body, self);
        self.var_words = words::mutable_words(kernel_body, self, &types);
        self.word_types = types;
        self.block(kernel_body)?;
        self.b.ins().jump(self.advance, &[]);

        self.b.switch_to_block(self.advance);
        let lane = self.b.use_var(self.position);
        let one = self.b.ins().iconst(types::I64, 1);
        let next = self.b.ins().iadd(lane, one);
        self.b.def_var(self.position, next);
        self.b.ins().jump(head, &[]);

        self.exits();
        Ok(())
    }

    /// Allocate (once per function frame) and zero-initialize (once per lane)
    /// each `PrivateArray` declared by the stage.
    fn init_private_arrays(&mut self) -> Result<(), PrintError> {
        let flags = MemFlagsData::new();
        let Some(kernel) = self.stage.kernel() else {
            // kernel_stages_only refused routine stages before lowering began.
            return Err(internal("a routine stage has no kernel arrays"));
        };
        for array in &kernel.private {
            let Size::Literal(len) = array.len else {
                return Err(not_yet("a private array whose length is not a literal"));
            };
            let cell = cell_of_type(&array.elem)?;
            let byte_size = u32::try_from(len * u64::from(cell.size()))
                // target: Cranelift private arrays are sized by a 32-bit byte count
                .map_err(|_| impossible("a private array larger than 2^32 bytes"))?;
            let count = self
                .b
                .ins()
                .iconst(types::I64, i64::try_from(len).unwrap_or(i64::MAX));
            if let Some(values) = &array.init {
                let mut bytes = encode_const_array(values, &cell)?;
                if bytes.is_empty() {
                    bytes.push(0);
                }
                let data_id = self
                    .module
                    .declare_anonymous_data(false, false)
                    .map_err(|err| internal(format!("declare constant private array: {err}")))?;
                let mut description = DataDescription::new();
                description.define(bytes.into_boxed_slice());
                description.set_align(u64::from(cell.size().min(16).max(1)));
                self.module
                    .define_data(data_id, &description)
                    .map_err(|err| internal(format!("define constant private array: {err}")))?;
                let gv = self.module.declare_data_in_func(data_id, self.b.func);
                let base = self.b.ins().symbol_value(self.pointer, gv);
                let zero = self.b.ins().iconst(self.pointer, 0);
                self.private.insert(
                    array.name.clone(),
                    Row {
                        cell,
                        read: base,
                        scratch: zero,
                        count,
                    },
                );
                continue;
            }
            let align_shift = u8::try_from(cell.size().min(16).trailing_zeros()).unwrap_or(0);
            let slot = self.b.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                byte_size.max(1),
                align_shift,
            ));
            let base = self.b.ins().stack_addr(self.pointer, slot, 0);
            if byte_size > 0 {
                let zero_head = self.b.create_block();
                let zero_body = self.b.create_block();
                let zero_done = self.b.create_block();
                self.b.append_block_param(zero_head, types::I64);
                let start = self.b.ins().iconst(types::I64, 0);
                let limit = self.b.ins().iconst(types::I64, i64::from(byte_size));
                self.b.ins().jump(zero_head, &[BlockArg::Value(start)]);
                self.b.switch_to_block(zero_head);
                let idx = self.b.block_params(zero_head)[0];
                let more = self.b.ins().icmp(IntCC::UnsignedLessThan, idx, limit);
                self.b.ins().brif(more, zero_body, &[], zero_done, &[]);
                self.b.switch_to_block(zero_body);
                let ptr = self.b.ins().iadd(base, idx);
                let zero = self.b.ins().iconst(types::I8, 0);
                self.b.ins().store(flags, zero, ptr, 0);
                let next = self.b.ins().iadd_imm_s(idx, 1);
                self.b.ins().jump(zero_head, &[BlockArg::Value(next)]);
                self.b.switch_to_block(zero_done);
            }
            self.private.insert(
                array.name.clone(),
                Row {
                    cell,
                    read: base,
                    scratch: base,
                    count,
                },
            );
        }
        Ok(())
    }

    /// Load the argument rows and bind the parameters. A short argument
    /// array or row is a fatal status before anything is dereferenced.
    fn prologue(
        &mut self,
        args: Value,
        args_len: Value,
        lane_start: Value,
        lane_end: Value,
    ) -> Result<(), PrintError> {
        let Some(kernel) = self.stage.kernel() else {
            return Err(routine_stage_error(self.stage));
        };
        let folded = |param: &Param| {
            matches!(
                param,
                Param::Extent { .. }
                    | Param::Range { .. }
                    | Param::SlabOrigin { .. }
                    | Param::Constants { .. }
                    | Param::Scalar {
                        ty: Type::Scalar(_),
                        ..
                    }
            )
        };
        let block_name = kernel
            .params
            .iter()
            .find_map(|param| match param {
                Param::Constants { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .unwrap_or("stage");
        let block = ConstantsBlock::layout(block_name, &kernel.params)
            .map_err(|error| not_yet(error.to_string()))?;
        let has_block = kernel.params.iter().any(folded);
        let scratch_names = kernel.scratch_names();
        let rows = kernel.params.iter().filter(|param| !folded(param)).count()
            + usize::from(has_block)
            + scratch_names.len();
        let need = self
            .b
            .ins()
            .iconst(types::I64, i64::try_from(rows).unwrap_or(i64::MAX));
        let short = self.b.ins().icmp(IntCC::UnsignedLessThan, args_len, need);
        let rows_ok = self.b.create_block();
        self.b
            .ins()
            .brif(short, self.fatal_prologue, &[], rows_ok, &[]);
        self.b.switch_to_block(rows_ok);

        let mut bound_block = false;
        for param in &kernel.params {
            if folded(param) {
                if bound_block {
                    continue;
                }
                bound_block = true;
                let slot = self.bindings.len();
                self.bindings.push(Binding {
                    slot: u32::try_from(slot)
                        .map_err(|_| impossible("more than 2^32 parameters"))?,
                    source: BindingSource::Constants(block.clone()),
                });
                let row = self.load_row(args, slot);
                self.require_len(row.read, row.len, i64::from(block.size));
                for entry in &block.entries {
                    let at = self.b.ins().iadd_imm_s(row.read, i64::from(entry.offset));
                    match &entry.value {
                        ConstantValue::Extent { buffer, axis } => {
                            let word = self.b.ins().load(types::I32, MemFlagsData::new(), at, 0);
                            let word = self.b.ins().uextend(types::I64, word);
                            // An extent is a nonnegative index-domain word, like a lane id.
                            let word = self.mark(word, super::words::Word::Narrow);
                            self.extents.insert((buffer.clone(), *axis), word);
                        }
                        ConstantValue::Scalar { name, ty } => {
                            scalar_carrier(*ty)?;
                            let value = self.load_scalar(*ty, at);
                            self.scalars.insert(name.clone(), value);
                        }
                        ConstantValue::Window(name) => {
                            let first = self.b.ins().load(types::I32, MemFlagsData::new(), at, 0);
                            let end = self.b.ins().load(types::I32, MemFlagsData::new(), at, 4);
                            let first = self.b.ins().uextend(types::I64, first);
                            let end = self.b.ins().uextend(types::I64, end);
                            // A window bound is a nonnegative index-domain word, like a lane id.
                            let first = self.mark(first, super::words::Word::Narrow);
                            let end = self.mark(end, super::words::Word::Narrow);
                            let pair = Val {
                                ty: Type::Vector {
                                    elem: ScalarType::U32,
                                    width: VectorWidth::W2,
                                },
                                parts: vec![first, end],
                            };
                            self.ranges.insert(name.clone(), pair);
                        }
                        ConstantValue::SlabOrigin { buffer } => {
                            let origin = self.b.ins().load(types::I64, MemFlagsData::new(), at, 0);
                            let stride = self.b.ins().load(types::I64, MemFlagsData::new(), at, 8);
                            // A slab origin is a `u64` word, like the address arithmetic it
                            // joins: an unmarked carrier would read as a signed word, and a
                            // selection joining it with an unsigned word would be refused.
                            let origin = self.mark(origin, super::words::Word::Unsigned);
                            let stride = self.mark(stride, super::words::Word::Unsigned);
                            self.slab_origins.insert(
                                buffer.clone(),
                                Val {
                                    ty: Type::Vector {
                                        elem: ScalarType::U64,
                                        width: VectorWidth::W2,
                                    },
                                    parts: vec![origin, stride],
                                },
                            );
                        }
                    }
                }
                continue;
            }
            let slot = self.bindings.len();
            let bound = BoundParam::of(param).ok_or_else(|| {
                internal("a folded parameter was not bound in the constants block")
            })?;
            self.bindings.push(Binding {
                slot: u32::try_from(slot).map_err(|_| impossible("more than 2^32 parameters"))?,
                source: BindingSource::Param(bound),
            });
            let row = self.load_row(args, slot);
            match param {
                Param::Buffer { name, elem, .. } => {
                    let cell = cell_of(elem)?;
                    let row = self.row(row, cell);
                    self.buffers.insert(name.clone(), row);
                }
                Param::Scalar { name, ty } => {
                    let value = self.scalar_parameter(row.read, row.len, ty)?;
                    self.scalars.insert(name.clone(), value);
                }
                _ => {
                    return Err(internal(
                        "folded parameter was not bound in the constants block",
                    ));
                }
            }
        }
        for name in scratch_names {
            let declaration = self
                .program
                .scratch
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| internal(format!("scratch `{name}` is not declared")))?;
            let cell = cell_of_type(&declaration.elem)?;
            let slot = self.bindings.len();
            self.bindings.push(Binding {
                // target: parameter slots are 32-bit
                slot: u32::try_from(slot).map_err(|_| impossible("more than 2^32 parameters"))?,
                source: BindingSource::Scratch(name.clone()),
            });
            let row = self.load_row(args, slot);
            let row = self.row(row, cell);
            self.scratch.insert(name, row);
        }
        // A stage that reports a fault site binds the device fault record last. The body never
        // reads it: a status names the site, and the native boundary writes the record.
        if self
            .stage
            .kernel()
            .is_some_and(|kernel| kernel.reports_site())
        {
            let slot = u32::try_from(self.bindings.len())
                // target: parameter slots are 32-bit
                .map_err(|_| impossible("more than 2^32 parameters"))?;
            self.bindings.push(Binding {
                slot,
                source: BindingSource::FaultRecord,
            });
        }

        // The launch's workgroup and grid shapes, which map the chunk's linear
        // lane position to 3D thread and group ids. Zero cannot divide.
        let zero = self.b.ins().iconst(types::I64, 0);
        let wg_sizes = self.stage.launch.workgroup.clone();
        let grid_sizes = self.stage.launch.grid.clone();
        let mut wg_vals = [zero; 3];
        let mut grid_vals = [zero; 3];
        for axis in 0..3 {
            let w = self.size(&wg_sizes[axis])?;
            let empty = self.b.ins().icmp(IntCC::Equal, w, zero);
            self.flag_bad(empty);
            wg_vals[axis] = w;
            let g = self.size(&grid_sizes[axis])?;
            let empty_g = self.b.ins().icmp(IntCC::Equal, g, zero);
            let has_lanes = self.b.ins().icmp(IntCC::NotEqual, lane_start, lane_end);
            let invalid = self.b.ins().band(empty_g, has_lanes);
            self.flag_bad(invalid);
            grid_vals[axis] = g;
        }
        let wg_xy = self.b.ins().imul(wg_vals[0], wg_vals[1]);
        let wg_total = self.b.ins().imul(wg_xy, wg_vals[2]);
        self.workgroup_shape = wg_vals;
        self.workgroup_total = wg_total;
        self.grid_shape = grid_vals;
        Ok(())
    }

    fn load_row(&mut self, args: Value, slot: usize) -> RawRow {
        let flags = descriptor_flags();
        let read = self.b.ins().load(
            self.pointer,
            flags,
            args,
            row_offset(slot, offset_of!(PackedArgRepr, read)),
        );
        let scratch = self.b.ins().load(
            self.pointer,
            flags,
            args,
            row_offset(slot, offset_of!(PackedArgRepr, scratch)),
        );
        let len = self.b.ins().load(
            self.pointer,
            flags,
            args,
            row_offset(slot, offset_of!(PackedArgRepr, len)),
        );
        RawRow { read, scratch, len }
    }

    fn row(&mut self, raw: RawRow, cell: Cell) -> Row {
        let size = i64::from(cell.size().max(1));
        let size = self.b.ins().iconst(types::I64, size);
        let count = self.b.ins().udiv(raw.len, size);
        Row {
            cell,
            read: raw.read,
            scratch: raw.scratch,
            count,
        }
    }

    /// Record that a prologue condition (an `i8` flag) failed.
    fn flag_bad(&mut self, condition: Value) {
        self.bad = Some(match self.bad {
            Some(bad) => self.b.ins().bor(bad, condition),
            None => condition,
        });
    }

    /// A row `read` pointer is dereferenced only after this check: a short row, or a null one
    /// where bytes are needed, leaves with a fatal status before any load.
    fn require_len(&mut self, read: Value, len: Value, need: i64) {
        let need_value = self.b.ins().iconst(types::I64, need);
        let mut short = self.b.ins().icmp(IntCC::UnsignedLessThan, len, need_value);
        if need > 0 {
            let null = self.b.ins().icmp_imm_u(IntCC::Equal, read, 0);
            short = self.b.ins().bor(short, null);
        }
        self.fatal_if(short, self.fatal_prologue);
    }

    /// A scalar parameter's value from its inline bytes.
    fn scalar_parameter(&mut self, read: Value, len: Value, ty: &Type) -> Result<Val, PrintError> {
        match ty {
            Type::Scalar(scalar) => {
                scalar_carrier(*scalar)?;
                self.require_len(read, len, i64::from(scalar.size_bytes()));
                let loaded = self.load_scalar(*scalar, read);
                let word = if *scalar == ScalarType::U64 {
                    super::words::Word::Unsigned
                } else {
                    super::words::Word::of_type(*scalar)
                };
                let one = self.mark(loaded.one(), word);
                Ok(Val::scalar(*scalar, one))
            }
            Type::Record(_) | Type::Decimal128 => {
                self.require_len(read, len, i64::from(ty.size_bytes()));
                Ok(Val {
                    ty: ty.clone(),
                    parts: vec![read],
                })
            }
            Type::Vector { elem, width } => {
                scalar_carrier(*elem)?;
                let lanes = width.lanes();
                self.require_len(read, len, i64::from(lanes * elem.size_bytes()));
                if *elem == ScalarType::F32 && *width == VectorWidth::W4 {
                    // Four `f32` lanes are one inline `f32x4` value.
                    let value = self
                        .b
                        .ins()
                        .load(types::F32X4, MemFlagsData::new(), read, 0);
                    return Ok(Val {
                        ty: ty.clone(),
                        parts: vec![value],
                    });
                }
                let mut parts = Vec::with_capacity(lanes as usize);
                for lane in 0..lanes {
                    let offset = i64::from(lane * elem.size_bytes());
                    let at = self.b.ins().iadd_imm_s(read, offset);
                    parts.push(self.load_scalar(*elem, at).one());
                }
                Ok(self.from_lanes(ty.clone(), parts))
            }
        }
    }

    /// The exits: a chunk that ran every lane, a recoverable fault, a fatal
    /// access or arithmetic status, and a malformed argument array.
    fn exits(&mut self) {
        let status = self.status;
        let window = self
            .stage
            .lane_window()
            .and_then(|name| self.ranges.get(name))
            .map(|window| window.parts[0]);
        let word = |this: &mut Self, kind: u32, lane: Value, detail: Value| {
            let kind = this.b.ins().iconst(types::I32, i64::from(kind));
            let flags = MemFlagsData::new();
            this.b.ins().store(flags, kind, status, 0);
            let low = this.b.ins().ireduce(types::I32, lane);
            let high = this.b.ins().ushr_imm_u(lane, 32);
            let high = this.b.ins().ireduce(types::I32, high);
            this.b.ins().store(flags, low, status, 4);
            this.b.ins().store(flags, detail, status, 8);
            this.b.ins().store(flags, high, status, 12);
            this.b.ins().return_(&[]);
        };

        self.b.switch_to_block(self.done);
        let lane = self.b.ins().iconst(types::I64, -1);
        let zero = self.b.ins().iconst(types::I32, 0);
        word(self, abi::STATUS_OK, lane, zero);

        self.b.switch_to_block(self.fatal_prologue);
        let lane = self.b.ins().iconst(types::I64, -1);
        let reason = self
            .b
            .ins()
            .iconst(types::I32, i64::from(abi::FATAL_BOUNDS));
        word(self, abi::STATUS_FATAL, lane, reason);

        self.b.switch_to_block(self.recoverable);
        let lane = self.b.use_var(self.position);
        let lane = window.map_or(lane, |first| self.b.ins().iadd(lane, first));
        let slot = self.b.use_var(self.detail);
        let slot = self.b.ins().ireduce(types::I32, slot);
        word(self, abi::STATUS_RECOVERABLE, lane, slot);

        for (block, reason) in [
            (self.fatal_bounds, abi::FATAL_BOUNDS),
            (self.fatal_arith, abi::FATAL_ARITHMETIC),
            (self.fatal_gather, abi::FATAL_GATHER_BOUNDS),
            (
                self.fatal_cross_entropy_zero_weight,
                abi::FATAL_CROSS_ENTROPY_ZERO_WEIGHT,
            ),
        ] {
            self.b.switch_to_block(block);
            let lane = self.b.use_var(self.position);
            let lane = window.map_or(lane, |first| self.b.ins().iadd(lane, first));
            let reason = self.b.ins().iconst(types::I32, i64::from(reason));
            word(self, abi::STATUS_FATAL, lane, reason);
        }
    }

    /// Branch to `target` when `condition` (an `i8` flag) holds; emission
    /// continues in a fresh block.
    pub fn fatal_if(&mut self, condition: Value, target: Block) {
        let next = self.b.create_block();
        self.b.ins().brif(condition, target, &[], next, &[]);
        self.b.switch_to_block(next);
    }

    /// Open a block for code after a terminator (it has no predecessor and
    /// is dropped by code generation).
    pub fn after_exit(&mut self) {
        let dead = self.b.create_block();
        self.b.switch_to_block(dead);
    }

    /// The Cranelift variables of a mutable local of type `ty`.
    pub fn declare_vars(&mut self, ty: &Type) -> Result<Vec<Variable>, PrintError> {
        Ok(carriers(ty)?
            .into_iter()
            .map(|carrier| self.b.declare_var(carrier))
            .collect())
    }
}

/// The byte offset of `field` in argument row `slot`.
fn row_offset(slot: usize, field: usize) -> i32 {
    i32::try_from(slot * size_of::<PackedArgRepr>() + field)
        .expect("argument row offsets fit 31 bits")
}

/// Pack constant private-array initializers into little-endian cell bytes.
fn encode_const_array(values: &[Constant], cell: &Cell) -> Result<Vec<u8>, PrintError> {
    let Cell::Scalar(scalar) = *cell else {
        return Err(not_yet("constant private arrays of aggregate elements"));
    };
    let elem_size = scalar.size_bytes() as usize;
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(elem_size));
    for constant in values {
        if scalar == ScalarType::Bool {
            let Constant::Bool(flag) = constant else {
                return Err(internal("constant private array bool element mismatch"));
            };
            bytes.push(u8::from(*flag));
            continue;
        }
        let number = match constant {
            Constant::Int { ty, value } => match semantics::bits_width(*ty) {
                Some(width) => {
                    let mask = i128::from(semantics::bits_mask(width));
                    let bits = u64::try_from(*value & mask).map_err(|_| {
                        internal("constant private array bits element out of range")
                    })?;
                    Number::Bits { width, value: bits }
                }
                None => Number::Int(*value),
            },
            // The lowering fits a half-format cell's constant to its storage format and
            // carries it on the f32 carrier: f16 and bf16 are storage only, reached through
            // f32, so the constant's own type routes it, never the f64 value alone.
            Constant::Float {
                ty: ScalarType::F32 | ScalarType::F16 | ScalarType::Bf16,
                value,
            } => Number::F32(*value as f32),
            Constant::Float { value, .. } => Number::F64(*value),
            Constant::Bool(_) => {
                return Err(internal("constant private array unexpected bool element"));
            }
        };
        let stored = semantics::store(number, scalar, StorePolicy::Plain)
            .map_err(|err| internal(format!("constant private array element fit: {err:?}")))?;
        match stored {
            Number::F32(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            Number::F64(x) => bytes.extend_from_slice(&x.to_le_bytes()),
            Number::F16(bits) | Number::Bf16(bits) => bytes.extend_from_slice(&bits.to_le_bytes()),
            Number::Bits { value, .. } => {
                bytes.extend_from_slice(&value.to_le_bytes()[..elem_size])
            }
            Number::Int(x) => bytes.extend_from_slice(&x.to_le_bytes()[..elem_size]),
        }
    }
    Ok(bytes)
}

/// An argument row as loaded, before it is typed.
#[derive(Clone, Copy)]
struct RawRow {
    read: Value,
    scratch: Value,
    len: Value,
}
