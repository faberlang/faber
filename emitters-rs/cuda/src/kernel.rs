//! One kernel's printing context: registers, labels, parameters and the entry.
//!
//! # The kernel ABI
//!
//! One entry `kir_<name>` per stage, bindings in parameter declaration order,
//! with folded parameters sharing the first one's slot. A buffer is a 64-bit
//! pointer to global memory (`.param .u64`); a count-one value is its bytes
//! inline in the parameter space.
//!
//! A stage's folded constants — its `Range` windows (`[first, end)`),
//! `SlabOrigin` words (`[origin, stride]`), extents (`u32`) and number scalars,
//! plus any `Param::Constants` slots — are one aligned inline constants block
//! ([`radix_kir::ConstantsBlock`]) at the position of the first folded
//! parameter: `.param .align 8 .b8 symbol[block.size]`. The prologue loads
//! every entry with a typed `ld.param` at its layout offset, at the entry's
//! storage width; no folded parameter has a parameter of its own. The symbol
//! does not end in `__radix_constants`, so the CUDA runtime passes the patched
//! bytes as an inline argument instead of uploading them.
//!
//! A record scalar is its own aligned `.param .align A .b8 symbol[size]`
//! parameter (padding included), and the fields and vector lanes the body reads
//! load with `ld.param` at their layout offsets.
//!
//! The program scratch a stage touches is bound after its parameters, as
//! global pointers, and a stage whose body can fault binds the device fault
//! record last, also a global pointer. A buffer parameter is converted with
//! `cvta.to.global` once, in the prologue.
//!
//! # Registers
//!
//! Values are virtual registers, declared by count at the head of the entry;
//! `ptxas` allocates the physical ones. KIR is structured and not SSA, so a
//! `Var` is simply one register that `Assign` rewrites, and a `Let` that names
//! such a register copies it, so an immutable binding never changes under a
//! later `Assign`.

use crate::types::{Class, Ty, Value, double_literal, float_literal};
use crate::{Module, impossible, internal, not_yet};
use radix_kir::ir::{Constant, Rounding, Stmt};
use radix_kir::param::{BoundParam, Param};
use radix_kir::printer::{Binding, BindingSource, PrintError};
use radix_kir::range::Facts;
use radix_kir::types::ElemType;
use radix_kir::{Determinism, Expr, FragId, Kernel, KernelTier, Launch, Scratch, Size, VarId};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// A global buffer or scratch binding: the register holding its global base
/// address, and its element type.
#[derive(Debug, Clone)]
pub(crate) struct Buf {
    pub(crate) base: String,
    pub(crate) elem: Ty,
}

/// A shared array: the register holding its 32-bit shared-window base and its
/// element type.
#[derive(Debug, Clone)]
pub(crate) struct SharedArray {
    pub(crate) base: String,
    pub(crate) elem: Ty,
}

/// A private array: the register holding its 64-bit base address (in `.const`
/// for an initialized table or `.local` for a mutable per-thread array), its
/// element type, and its state space.
#[derive(Debug, Clone)]
pub(crate) struct PrivateArray {
    pub(crate) base: String,
    pub(crate) elem: Ty,
    pub(crate) space: crate::memory::Space,
}

/// Where a KIR local lives.
#[derive(Debug, Clone)]
pub(crate) enum Local {
    /// An immutable value.
    Value(Value),
    /// An immutable u32 widened to a 64-bit carrier, materialized only when needed.
    Widened(Value, Ty),
    /// A half-float bit pattern held in a half register until a word is needed.
    HalfBits(Value),
    /// Low word of a wrapping binding whose only use narrows it.
    ReducedWord(Value),
    /// A mutable register (`Var`).
    Var(Value),
}

/// The shared arrays workgroup folds combine through.
#[derive(Debug, Clone)]
pub(crate) struct FoldArrays {
    /// The `.shared` window base of the partial values.
    pub(crate) values: String,
    /// The base of the partials' coordinates, once an ordered fold needs it.
    pub(crate) indices: Option<String>,
    pub(crate) lanes: u32,
}

pub(crate) struct KernelPrinter<'a> {
    scratch_decls: &'a [Scratch],
    pub(crate) tier: KernelTier,
    pub(crate) determinism: Determinism,
    /// The subgroup width: an NVIDIA warp.
    pub(crate) subgroup: u32,
    pub(crate) kernel: &'a Kernel,
    pub(crate) launch: &'a Launch,
    /// The interval facts of the body, shared with the other printers.
    pub(crate) facts: Facts,
    pub(crate) entry: &'a str,
    pub(crate) module: &'a mut Module,
    counts: [u32; 6],
    labels: u32,
    /// Workgroup broadcasts printed so far, for fresh shared symbols.
    pub(crate) broadcasts: u32,
    prologue: String,
    body: String,
    params: Vec<String>,
    pub(crate) bindings: Vec<Binding>,
    pub(crate) buffers: BTreeMap<String, Buf>,
    /// Packed (byte-addressed) read-only buffer parameters, by KIR name.
    pub(crate) packed: BTreeMap<String, String>,
    pub(crate) scratch: BTreeMap<String, Buf>,
    pub(crate) extents: BTreeMap<(String, u8), String>,
    extent_loads: Vec<(String, String, u32)>,
    used_extents: BTreeSet<String>,
    pub(crate) scalars: BTreeMap<String, Value>,
    /// The fields of record-typed scalar parameters the body reads, loaded
    /// once in the prologue, by `(parameter, field)`.
    pub(crate) fields: BTreeMap<(String, String), Value>,
    /// The vector lanes of record-typed scalar parameters the body reads,
    /// loaded once in the prologue, by `(parameter, field)`.
    pub(crate) vector_fields: BTreeMap<(String, String), Vec<Value>>,
    /// `Range` parameters: the registers of the `first` and `end` words.
    pub(crate) ranges: BTreeMap<String, [String; 2]>,
    pub(crate) slab_origins: BTreeMap<String, [String; 2]>,
    /// Prologue-hoisted effective buffer bases (`buf.base - origin * elem_bytes`),
    /// keyed by buffer parameter name.
    pub(crate) slab_bases: BTreeMap<String, String>,
    /// The `Range` parameter of a stage that splits its lanes: a fault's lane
    /// is the window's `first` plus the grid position.
    pub(crate) lane_window: Option<String>,
    pub(crate) shared: BTreeMap<String, SharedArray>,
    pub(crate) private: BTreeMap<String, PrivateArray>,
    local_decls: Vec<String>,
    pub(crate) locals: BTreeMap<VarId, Local>,
    pub(crate) reduced_bindings: BTreeSet<VarId>,
    /// The lanes of each variable bound to a wide load.
    pub(crate) wide_vars: BTreeMap<VarId, Vec<Value>>,
    /// Registers a `Var` owns, which a `Let` must copy rather than alias.
    pub(crate) var_regs: BTreeSet<String>,
    /// The high, scale and bad registers of each decimal value, keyed by the
    /// value's own (low-word) register.
    pub(crate) decimals: BTreeMap<String, [String; 3]>,
    /// Work-item and special registers read once in the prologue.
    specials: BTreeMap<&'static str, String>,
    /// Addresses of immutable indexed buffer bases in the current straight-line block,
    /// keyed by `(buffer, index_var, slab_shifted)`.
    pub(crate) load_bases: BTreeMap<(String, VarId, bool), String>,
    /// Straight-line `var == base + const_offset` index relationships (all bounded in `u32`).
    pub(crate) index_offsets: BTreeMap<VarId, (VarId, u32)>,
    /// Straight-line SWAR 4-byte sum facts for `dp4a.u32.u32` lowering.
    pub(crate) swar_facts: BTreeMap<VarId, crate::packed::SwarFact>,
    /// Exact global lane coordinates, computed once from special registers.
    lanes: BTreeMap<radix_kir::ir::Axis, Value>,
    pub(crate) fold_arrays: BTreeMap<Ty, FoldArrays>,
    pub(crate) frags: BTreeMap<FragId, crate::tiles::Fragment>,
    /// The exit labels of the enclosing `Loop`s, innermost last.
    pub(crate) loop_exits: Vec<String>,
    /// The addresses of the exact signed 64-bit `+`, `-` or `*` expressions
    /// typing flags as able to leave the word: the sites whose overflow check
    /// faults through the stage's fault record.
    pub(crate) signed_sites: BTreeSet<usize>,
    /// The global base of the device fault record, for a stage that can
    /// fault.
    pub(crate) fault: Option<String>,
    pub(crate) fault_target: Option<(String, String, String)>,
}

impl<'a> KernelPrinter<'a> {
    #[allow(
        clippy::too_many_arguments,
        reason = "one kernel's printing context: numerics, kernel, launch, entry, module, scratch"
    )]
    pub(crate) fn new(
        scratch_decls: &'a [Scratch],
        subgroup: u32,
        tier: KernelTier,
        determinism: Determinism,
        kernel: &'a Kernel,
        launch: &'a Launch,
        entry: &'a str,
        module: &'a mut Module,
    ) -> Result<Self, PrintError> {
        let mut printer = Self {
            scratch_decls,
            tier,
            determinism,
            subgroup,
            kernel,
            launch,
            facts: Facts::analyze_without_checks_with_assumptions(
                &kernel.body,
                &kernel.params,
                Some(launch),
                &kernel.assumptions,
            ),
            entry,
            module,
            counts: [0; 6],
            labels: 0,
            prologue: String::new(),
            body: String::new(),
            params: Vec::new(),
            bindings: Vec::new(),
            buffers: BTreeMap::new(),
            packed: BTreeMap::new(),
            scratch: BTreeMap::new(),
            extents: BTreeMap::new(),
            extent_loads: Vec::new(),
            used_extents: BTreeSet::new(),
            scalars: BTreeMap::new(),
            fields: BTreeMap::new(),
            vector_fields: BTreeMap::new(),
            ranges: BTreeMap::new(),
            slab_origins: BTreeMap::new(),
            slab_bases: BTreeMap::new(),
            lane_window: None,
            shared: BTreeMap::new(),
            private: BTreeMap::new(),
            local_decls: Vec::new(),
            locals: BTreeMap::new(),
            reduced_bindings: crate::word_uses::reduced_bindings(&kernel.body),
            wide_vars: BTreeMap::new(),
            var_regs: BTreeSet::new(),
            decimals: BTreeMap::new(),
            specials: BTreeMap::new(),
            load_bases: BTreeMap::new(),
            index_offsets: BTreeMap::new(),
            swar_facts: BTreeMap::new(),
            lanes: BTreeMap::new(),
            fold_arrays: BTreeMap::new(),
            broadcasts: 0,
            frags: BTreeMap::new(),
            loop_exits: Vec::new(),
            signed_sites: kernel
                .signed_word_sites(scratch_decls)
                .into_keys()
                .collect(),
            fault: None,
            fault_target: None,
        };
        printer.parameters()?;
        Ok(printer)
    }

    /// A fresh register of `class`.
    pub(crate) fn reg(&mut self, class: Class) -> String {
        let slot = &mut self.counts[class.index()];
        *slot += 1;
        format!("{}{}", class.prefix(), *slot)
    }

    /// A fresh register for a value of `ty`.
    pub(crate) fn fresh(&mut self, ty: Ty) -> Value {
        Value::new(self.reg(ty.class()), ty)
    }

    /// A fresh label.
    pub(crate) fn label(&mut self) -> String {
        self.labels += 1;
        format!("$L__BB{}", self.labels)
    }

    /// Print `expr` only to learn its value type, then restore the printer:
    /// the probe's instructions are dropped, no register number or label is
    /// spent, and every prologue line and cache it touched is rolled back.
    /// Restoring only the counts would leave a special's prologue move and
    /// cache entry pointing at a register the fold then reallocates and
    /// overwrites, so the caches the expression printer fills (`specials`,
    /// `decimals`, `wide_vars`, `fault_target`) and the prologue they emit
    /// into are restored with them.
    pub(crate) fn probe(&mut self, expr: &Expr) -> Result<Value, PrintError> {
        let (body, prologue, counts, labels) = (
            self.body.len(),
            self.prologue.len(),
            self.counts,
            self.labels,
        );
        let (locals, specials, decimals) = (
            self.locals.clone(),
            self.specials.clone(),
            self.decimals.clone(),
        );
        let load_bases = self.load_bases.clone();
        let slab_bases = self.slab_bases.clone();
        let index_offsets = self.index_offsets.clone();
        let swar_facts = self.swar_facts.clone();
        let lanes = self.lanes.clone();
        let used_extents = self.used_extents.clone();
        let (wide_vars, fault_target) = (self.wide_vars.clone(), self.fault_target.clone());
        let probed = self.expr(expr);
        self.body.truncate(body);
        self.prologue.truncate(prologue);
        self.counts = counts;
        self.labels = labels;
        self.locals = locals;
        self.specials = specials;
        self.decimals = decimals;
        self.wide_vars = wide_vars;
        self.fault_target = fault_target;
        self.load_bases = load_bases;
        self.slab_bases = slab_bases;
        self.index_offsets = index_offsets;
        self.swar_facts = swar_facts;
        self.lanes = lanes;
        self.used_extents = used_extents;
        probed
    }

    /// Prologue-hoisted effective global base `buf.base - origin * elem_bytes`
    /// for a spanned buffer parameter, computed once outside all loops.
    pub(crate) fn slab_base(&mut self, param: &str) -> Result<Option<String>, PrintError> {
        if let Some(reg) = self.slab_bases.get(param) {
            return Ok(Some(reg.clone()));
        }
        let Some(origin) = self.slab_origins.get(param).map(|words| words[0].clone()) else {
            return Ok(None);
        };
        let Some(buf) = self.buffers.get(param).cloned() else {
            return Err(internal(format!("buffer `{param}` is not a parameter")));
        };
        let size = u64::from(buf.elem.bytes());
        let eff = self.reg(Class::Double);
        if size == 1 {
            self.prologue_line(format!("sub.u64 {eff}, {}, {origin};", buf.base));
        } else if size.is_power_of_two() {
            let off = self.reg(Class::Double);
            self.prologue_line(format!(
                "shl.b64 {off}, {origin}, {};",
                size.trailing_zeros()
            ));
            self.prologue_line(format!("sub.u64 {eff}, {}, {off};", buf.base));
        } else {
            let off = self.reg(Class::Double);
            self.prologue_line(format!("mul.lo.u64 {off}, {origin}, {size};"));
            self.prologue_line(format!("sub.u64 {eff}, {}, {off};", buf.base));
        }
        self.slab_bases.insert(param.to_owned(), eff.clone());
        Ok(Some(eff))
    }

    /// Mark an extent used by an emitted expression or size.
    pub(crate) fn extent_reg(&mut self, buffer: &str, axis: u8) -> Option<String> {
        let reg = self.extents.get(&(buffer.to_owned(), axis))?.clone();
        self.used_extents.insert(reg.clone());
        Some(reg)
    }

    /// The exact 64-bit global lane for an axis; special registers are immutable.
    pub(crate) fn global_lane(&mut self, axis: radix_kir::ir::Axis) -> Value {
        if let Some(value) = self.lanes.get(&axis) {
            return value.clone();
        }
        use radix_kir::ir::Axis;
        let (group, size, thread) = match axis {
            Axis::X => ("%ctaid.x", "%ntid.x", "%tid.x"),
            Axis::Y => ("%ctaid.y", "%ntid.y", "%tid.y"),
            Axis::Z => ("%ctaid.z", "%ntid.z", "%tid.z"),
        };
        let group = self.special(group);
        let size = self.special(size);
        let thread = self.special(thread);
        let product = self.reg(Class::Double);
        let wide_thread = self.reg(Class::Double);
        let lane = self.fresh(Ty::U64);
        self.prologue_line(format!(
            "mul.wide.u32 {product}, {}, {};",
            group.reg, size.reg
        ));
        self.prologue_line(format!("cvt.u64.u32 {wide_thread}, {};", thread.reg));
        self.prologue_line(format!("add.u64 {}, {product}, {wide_thread};", lane.reg));
        self.lanes.insert(axis, lane.clone());
        lane
    }

    /// One instruction, terminated.
    pub(crate) fn line(&mut self, text: impl AsRef<str>) {
        self.body.push_str("    ");
        self.body.push_str(text.as_ref());
        self.body.push('\n');
    }

    fn prologue_line(&mut self, text: impl AsRef<str>) {
        self.prologue.push_str("    ");
        self.prologue.push_str(text.as_ref());
        self.prologue.push('\n');
    }

    /// Start the block named `label`.
    pub(crate) fn start_block(&mut self, label: &str) {
        self.load_bases.clear();
        self.index_offsets.clear();
        self.swar_facts.clear();
        self.body.push_str(label);
        self.body.push_str(":\n");
    }

    /// The register of a special register such as `%tid.x`, read once in the
    /// prologue.
    pub(crate) fn special(&mut self, name: &'static str) -> Value {
        if let Some(reg) = self.specials.get(name) {
            return Value::new(reg.clone(), Ty::U32);
        }
        let reg = self.reg(Class::Word);
        self.prologue_line(format!("mov.u32 {reg}, {name};"));
        self.specials.insert(name, reg.clone());
        Value::new(reg, Ty::U32)
    }

    /// The 32-bit shared-window base of the shared variable `symbol`, read
    /// into a register in the prologue.
    pub(crate) fn shared_base(&mut self, symbol: &str) -> String {
        let reg = self.reg(Class::Word);
        self.prologue_line(format!("mov.u32 {reg}, {symbol};"));
        reg
    }

    /// The 64-bit base address of a `.const` or `.local` `symbol`, read into
    /// a register in the prologue.
    pub(crate) fn symbol_base(&mut self, symbol: &str) -> String {
        let reg = self.reg(Class::Double);
        self.prologue_line(format!("mov.u64 {reg}, {symbol};"));
        reg
    }

    /// Load the 64-bit parameter `name` and convert it to a global address.
    fn global_pointer(&mut self, name: &str) -> String {
        let raw = self.reg(Class::Double);
        let global = self.reg(Class::Double);
        self.prologue_line(format!("ld.param.u64 {raw}, [{name}];"));
        self.prologue_line(format!("cvta.to.global.u64 {global}, {raw};"));
        global
    }

    fn bind_slot(&mut self, source: BindingSource) -> Result<u32, PrintError> {
        let slot = u32::try_from(self.bindings.len())
            // target: PTX parameter slots are 32-bit
            .map_err(|_| impossible("more than 2^32 parameters"))?;
        self.bindings.push(Binding { slot, source });
        Ok(slot)
    }

    fn parameters(&mut self) -> Result<(), PrintError> {
        let kernel = self.kernel;
        // One aligned constants block per stage: the window, slab origins,
        // extents and scalars (and any `Param::Constants` slots) fold
        // into it, wherever in the parameter list they appear.
        let block_name = kernel
            .params
            .iter()
            .find_map(|param| match param {
                Param::Constants { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .unwrap_or("stage");
        let block = radix_kir::ConstantsBlock::layout(block_name, &kernel.params)
            .map_err(|error| not_yet(error.to_string()))?;
        let mut block_declared = false;
        for param in &kernel.params {
            let folded = matches!(
                param,
                Param::Extent { .. }
                    | Param::Range { .. }
                    | Param::SlabOrigin { .. }
                    | Param::Constants { .. }
                    | Param::Scalar {
                        ty: radix_kir::types::Type::Scalar(_),
                        ..
                    }
            );
            if folded {
                // The block is declared once, at the first folded parameter.
                if block_declared {
                    continue;
                }
                let slot = self.bind_slot(BindingSource::Constants(block.clone()))?;
                // The block is inline parameter-space bytes: `.b8` because its
                // entries mix storage widths, aligned to eight as it is laid
                // out. The symbol carries no `__radix_constants` suffix, so
                // CUDA's runtime passes it inline rather than uploading it.
                let symbol = format!("{}_p{slot}_constants", self.entry);
                self.params
                    .push(format!(".param .align 8 .b8 {symbol}[{}]", block.size));
                for entry in &block.entries {
                    match &entry.value {
                        radix_kir::ConstantValue::Extent { buffer, axis } => {
                            let value = self.reg(Class::Word);
                            self.extent_loads
                                .push((value.clone(), symbol.clone(), entry.offset));
                            self.extents.insert((buffer.clone(), *axis), value);
                        }
                        radix_kir::ConstantValue::Scalar { name, ty } => {
                            let cell = Ty::of_scalar(*ty)?;
                            let value_ty = cell.value()?;
                            let value = self.fresh(value_ty);
                            if value_ty == Ty::Bool {
                                let byte = self.reg(Class::Word);
                                self.prologue_line(format!(
                                    "ld.param.u8 {byte}, [{symbol}+{}];",
                                    entry.offset
                                ));
                                self.prologue_line(format!(
                                    "setp.ne.u32 {}, {byte}, 0;",
                                    value.reg
                                ));
                            } else {
                                self.prologue_line(format!(
                                    "ld.param.{} {}, [{symbol}+{}];",
                                    cell.suffix(),
                                    value.reg,
                                    entry.offset
                                ));
                            }
                            self.scalars.insert(name.clone(), value);
                        }
                        radix_kir::ConstantValue::Window(window) => {
                            let first = self.reg(Class::Word);
                            let end = self.reg(Class::Word);
                            self.prologue_line(format!(
                                "ld.param.u32 {first}, [{symbol}+{}];",
                                entry.offset
                            ));
                            self.prologue_line(format!(
                                "ld.param.u32 {end}, [{symbol}+{}];",
                                entry.offset + 4
                            ));
                            self.ranges.insert(window.clone(), [first, end]);
                        }
                        radix_kir::ConstantValue::SlabOrigin { buffer } => {
                            let origin = self.reg(Class::Double);
                            let stride = self.reg(Class::Double);
                            self.prologue_line(format!(
                                "ld.param.u64 {origin}, [{symbol}+{}];",
                                entry.offset
                            ));
                            self.prologue_line(format!(
                                "ld.param.u64 {stride}, [{symbol}+{}];",
                                entry.offset + 8
                            ));
                            self.slab_origins.insert(buffer.clone(), [origin, stride]);
                        }
                    }
                }
                block_declared = true;
                continue;
            }
            let slot = self.bind_slot(BindingSource::Param(BoundParam::of(param).ok_or_else(
                || internal("a folded parameter was not bound in the constants block"),
            )?))?;
            let symbol = format!("{}_p{slot}", self.entry);
            match param {
                Param::Buffer {
                    name,
                    elem: ElemType::Packed(_),
                    access,
                    ..
                } => {
                    if *access != radix_kir::Access::Read {
                        return Err(not_yet("a packed buffer that is not read-only"));
                    }
                    self.params.push(format!(".param .u64 {symbol}"));
                    let base = self.global_pointer(&symbol);
                    self.packed.insert(name.clone(), base);
                }
                Param::Buffer {
                    name,
                    elem: ElemType::Value(ty),
                    ..
                } => {
                    let elem = Ty::of_type(ty)?;
                    self.params.push(format!(".param .u64 {symbol}"));
                    let base = self.global_pointer(&symbol);
                    self.buffers.insert(name.clone(), Buf { base, elem });
                }
                Param::Scalar {
                    name,
                    ty: radix_kir::types::Type::Record(record),
                } => {
                    // One inline parameter for the packed record, padding
                    // included; the fields the body reads are loaded at their
                    // offsets with `ld.param`.
                    self.params.push(format!(
                        ".param .align {} .b8 {symbol}[{}]",
                        record.align.max(1),
                        record.size
                    ));
                    for (param, field) in kernel.record_fields_read() {
                        if &param != name {
                            continue;
                        }
                        let layout =
                            record
                                .fields
                                .iter()
                                .find(|f| f.name == field)
                                .ok_or_else(|| {
                                    internal(format!("record `{name}` has no field `{field}`"))
                                })?;
                        match &layout.ty {
                            radix_kir::types::Type::Vector { elem, width } => {
                                let cell = Ty::of_type(&radix_kir::types::Type::Scalar(*elem))?;
                                let ty = cell.value()?;
                                if !ty.is_number() {
                                    return Err(not_yet("bool vector record fields"));
                                }
                                let mut lanes = Vec::with_capacity(width.lanes() as usize);
                                for lane in 0..width.lanes() {
                                    let value = self.fresh(ty);
                                    let offset = layout.offset + lane * elem.size_bytes();
                                    self.prologue_line(format!(
                                        "ld.param.{} {}, [{symbol}+{offset}];",
                                        cell.suffix(),
                                        value.reg,
                                    ));
                                    lanes.push(value);
                                }
                                self.vector_fields.insert((param, field), lanes);
                            }
                            other => {
                                let cell = Ty::of_type(other)?;
                                let ty = cell.value()?;
                                if !ty.is_number() {
                                    return Err(not_yet("bool record fields"));
                                }
                                let value = self.fresh(ty);
                                self.prologue_line(format!(
                                    "ld.param.{} {}, [{symbol}+{}];",
                                    cell.suffix(),
                                    value.reg,
                                    layout.offset
                                ));
                                self.fields.insert((param, field), value);
                            }
                        }
                    }
                }
                Param::Scalar { name, ty } => {
                    let cell = Ty::of_type(ty)?;
                    let ty = cell.value()?;
                    if !ty.is_number() {
                        return Err(not_yet("bool scalar parameters"));
                    }
                    self.params.push(format!(".param .u64 {symbol}"));
                    let pointer = self.global_pointer(&symbol);
                    let value = self.fresh(ty);
                    self.prologue_line(format!(
                        "ld.global.{} {}, [{pointer}];",
                        cell.suffix(),
                        value.reg
                    ));
                    self.scalars.insert(name.clone(), value);
                }
                _ => {
                    return Err(internal(
                        "folded parameter was not bound in the constants block",
                    ));
                }
            }
        }
        // The program scratch this stage touches, bound after its parameters.
        for name in kernel.scratch_names() {
            let declaration = self
                .scratch_decls
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| internal(format!("scratch `{name}` is not declared")))?;
            let elem = Ty::of_type(&declaration.elem)?;
            let slot = self.bind_slot(BindingSource::Scratch(name.clone()))?;
            let symbol = format!("{}_p{slot}", self.entry);
            self.params.push(format!(".param .u64 {symbol}"));
            let base = self.global_pointer(&symbol);
            self.scratch.insert(name, Buf { base, elem });
        }
        // The device fault record, bound last and only where the body can
        // fault (`radix_kir::BindingSource::FaultRecord`).
        if kernel.faults_with_scratch(self.scratch_decls) {
            let slot = self.bind_slot(BindingSource::FaultRecord)?;
            let symbol = format!("{}_p{slot}", self.entry);
            self.params.push(format!(".param .u64 {symbol}"));
            self.fault = Some(self.global_pointer(&symbol));
        }
        let mut symbols = std::collections::BTreeSet::new();
        for array in &kernel.shared {
            if array.stride.is_some() {
                return Err(not_yet("strided shared arrays"));
            }
            let Size::Literal(len) = array.len else {
                return Err(not_yet("a shared array whose length is not a literal"));
            };
            let elem = Ty::of_type(&array.elem)?;
            if matches!(elem, Ty::F16 | Ty::Bf16) {
                return Err(not_yet(format!("{} shared arrays", elem.name())));
            }
            // Two names that differ only in characters PTX does not allow
            // (`a.b`, `a_b`) sanitize alike: a suffix keeps the symbols apart.
            let symbol = unique_symbol(
                &format!("{}_sh_{}", self.entry, crate::identifier(&array.name)),
                &mut symbols,
            );
            // Aligned to the widest vector access (`AlignFact::Bytes` of a wide
            // load): a claim about an index is only true if the base is aligned.
            self.module
                .shared(&symbol, elem.bytes().max(16), u64::from(elem.bytes()) * len);
            let base = self.shared_base(&symbol);
            self.shared
                .insert(array.name.clone(), SharedArray { base, elem });
        }
        for array in &kernel.private {
            let Size::Literal(len) = array.len else {
                return Err(not_yet("a private array whose length is not a literal"));
            };
            if len == 0 {
                return Err(not_yet("zero-length private arrays"));
            }
            let elem = Ty::of_type(&array.elem)?;
            if elem == Ty::Bf16 {
                return Err(not_yet("bf16 private arrays"));
            }
            if elem == Ty::Decimal {
                return Err(not_yet("private arrays of type decimal128"));
            }
            if let Some(values) = &array.init {
                let mut items = Vec::with_capacity(values.len());
                for value in values {
                    items.push(ptx_const_item(value, elem)?);
                }
                let (ptx_ty, align) = if elem == Ty::Bool {
                    ("u8", 1)
                } else {
                    (elem.suffix(), elem.bytes())
                };
                let symbol = unique_symbol(
                    &format!("{}_c_{}", self.entry, crate::identifier(&array.name)),
                    &mut symbols,
                );
                self.module.const_array(&symbol, align, ptx_ty, len, &items);
                let base = self.symbol_base(&symbol);
                self.private.insert(
                    array.name.clone(),
                    PrivateArray {
                        base,
                        elem,
                        space: crate::memory::Space::Const,
                    },
                );
            } else {
                let align = elem.bytes();
                let bytes = u64::from(align)
                    .checked_mul(len)
                    // target: PTX array size in bytes must fit u64
                    .ok_or_else(|| impossible("a private array larger than 2^64 bytes"))?;
                let symbol = unique_symbol(
                    &format!("{}_pr_{}", self.entry, crate::identifier(&array.name)),
                    &mut symbols,
                );
                self.local_decls
                    .push(format!(".local .align {align} .b8 {symbol}[{bytes}];"));
                let base = self.symbol_base(&symbol);
                self.private.insert(
                    array.name.clone(),
                    PrivateArray {
                        base,
                        elem,
                        space: crate::memory::Space::Local,
                    },
                );
            }
        }
        Ok(())
    }

    /// Print the body and return the entry's text.
    pub(crate) fn print(&mut self) -> Result<String, PrintError> {
        let kernel = self.kernel;
        self.flow_block(&kernel.body)?;
        // A body whose last statement is a `return` printed its own `ret;`;
        // appending another would emit a dead duplicate. Any other ending
        // (a store, an unterminated branch arm) still falls through to the
        // exit the entry needs.
        if !matches!(kernel.body.last(), Some(Stmt::Return)) {
            self.line("ret;");
        }
        self.fault_block()?;
        let workgroup = crate::literal_workgroup(self.launch)?;
        let mut text = format!(".visible .entry {}(\n", self.entry);
        text.push_str(
            &self
                .params
                .iter()
                .map(|p| format!("    {p}"))
                .collect::<Vec<_>>()
                .join(",\n"),
        );
        let _ = write!(
            text,
            "\n)\n.maxntid {}, {}, {}\n{{\n",
            workgroup[0], workgroup[1], workgroup[2]
        );
        for class in Class::ALL {
            let count = self.counts[class.index()];
            if count > 0 {
                let _ = writeln!(
                    text,
                    "    .reg {} {}<{}>;",
                    class.declared(),
                    class.prefix(),
                    count + 1
                );
            }
        }
        for decl in &self.local_decls {
            text.push_str("    ");
            text.push_str(decl);
            text.push('\n');
        }
        text.push_str(&self.prologue);
        // Emit only extents actually read while printing the body, including
        // nested control flow and size expressions. The inline block is
        // already a parameter, so the load names it directly.
        for (reg, symbol, offset) in &self.extent_loads {
            if self.used_extents.contains(reg) {
                text.push_str(&format!("    ld.param.u32 {reg}, [{symbol}+{offset}];\n"));
            }
        }
        text.push_str(&self.body);
        text.push_str("}\n");
        Ok(text)
    }
}

/// Deduplicate sanitized PTX symbol names so distinct KIR identifiers that
/// sanitize alike (`a.b`, `a_b`) never collide.
fn unique_symbol(base: &str, taken: &mut BTreeSet<String>) -> String {
    let mut symbol = base.to_owned();
    let mut suffix = 1u32;
    while !taken.insert(symbol.clone()) {
        suffix += 1;
        symbol = format!("{base}_{suffix}");
    }
    symbol
}

fn ptx_const_item(constant: &Constant, elem: Ty) -> Result<String, PrintError> {
    match (constant, elem) {
        (Constant::Bool(flag), Ty::Bool) => Ok(if *flag { "1" } else { "0" }.to_owned()),
        (Constant::Int { value, .. }, Ty::I8) => i8::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("an i8 constant array item out of range")),
        (Constant::Int { value, .. }, Ty::U8) => u8::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("a u8 constant array item out of range")),
        (Constant::Int { value, .. }, Ty::I16) => i16::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("an i16 constant array item out of range")),
        (Constant::Int { value, .. }, Ty::U16) => u16::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("a u16 constant array item out of range")),
        (Constant::Int { value, .. }, Ty::I32) => i32::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("an i32 constant array item out of range")),
        (Constant::Int { value, .. }, Ty::U32) => u32::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("a u32 constant array item out of range")),
        (Constant::Int { value, .. }, Ty::I64) => i64::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("an i64 constant array item out of range")),
        (Constant::Int { value, .. }, Ty::U64) => u64::try_from(*value)
            .map(|v| v.to_string())
            .map_err(|_| internal("a u64 constant array item out of range")),
        (Constant::Float { value, .. }, Ty::F32) => {
            let f = radix_kir::semantics::f64_to_f32(*value, Rounding::NearestEven);
            Ok(float_literal(f))
        }
        (Constant::Float { value, .. }, Ty::F64) => Ok(double_literal(*value)),
        (Constant::Float { value, .. }, Ty::F16) => {
            let f = radix_kir::semantics::f64_to_f32(*value, Rounding::NearestEven);
            let bits = radix_kir::semantics::f32_to_f16(f, Rounding::NearestEven);
            Ok(format!("0x{bits:04X}"))
        }
        _ => Err(internal(format!(
            "constant private array element mismatch for {}",
            elem.name()
        ))),
    }
}
