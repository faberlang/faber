//! Program entry-point discovery, read-only static `DataObject` materialization,
//! and neutral `faber-rt-v1` `Diagnostic` / `Panic` / `Abort` lowering.

use crate::aggregate::LoweredValue;
use crate::layout::{
    AggregateLayoutKind, FieldLayout, HandleKind, PhysicalLayout, ValueRepr,
    classify_repr_with_channels, peel_aliases, peel_applied_nominal, repr_abi_value_kind,
};
use crate::{
    BlockCursor, FnLowerer, FnSigInfo, LowerError, ScalarInfo, ScalarPolicy, func_name, refuse,
};
use radix_abi::{
    TRAP_KIND_ABORT, TRAP_KIND_PROGRAM_LOGIC, VALOR_CLASS_BIVALENS, VALOR_CLASS_FRACTUS,
    VALOR_CLASS_GENUS, VALOR_CLASS_INSTANS, VALOR_CLASS_LISTA, VALOR_CLASS_NIHIL,
    VALOR_CLASS_NUMERUS, VALOR_CLASS_OCTETI, VALOR_CLASS_TABULA, VALOR_CLASS_TEXTUS,
};
use radix_hir::DefId;
use radix_lexer::{
    Interner, Symbol, ascii_literal::decode_ascii_literal, string_literal::decode_textus_literal,
};
use radix_lir::{
    Block, BlockHint, CmpOp, Constant, ConvertOp, DataId, Entry, EntryKind, ImportId, Inst,
    IntBinOp, MemFlags, Op, Term, TrapKind, Ty, ValId,
};
use radix_mir::visit::{MirVisitor, walk_callee, walk_operand, walk_program, walk_value};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirBinOp, MirCallee, MirConstant, MirConversion, MirFunction,
    MirFunctionId, MirOperand, MirPlace, MirProgram, MirSermoOp, MirType, MirValue, MirValueKind,
};
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::collections::{HashMap, HashSet};

/// Maximum alias-peeling depth when testing entry return types.
const MAX_ENTRY_ALIAS_DEPTH: usize = 64;

#[derive(Default)]
struct ReferencedFunctions {
    functions: HashSet<MirFunctionId>,
}

impl MirVisitor for ReferencedFunctions {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Constant(MirConstant::Function(id)) = operand {
            self.functions.insert(*id);
        }
        walk_operand(self, operand);
    }

    fn visit_value(&mut self, value: &MirValue) {
        if let MirValueKind::Closure(closure) = &value.kind {
            self.functions.insert(closure.function);
        }
        walk_value(self, value);
    }

    fn visit_callee(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Function(id) => {
                self.functions.insert(*id);
            }
            MirCallee::Closure(closure) => {
                self.functions.insert(closure.function);
            }
            MirCallee::Definition { .. } | MirCallee::Value(_) => {}
        }
        walk_callee(self, callee);
    }
}

fn peel_entry_primitive(types: &TypeTable, ty: MirType) -> Option<Primitive> {
    let mut cur = ty.semantic_id();
    for _ in 0..MAX_ENTRY_ALIAS_DEPTH {
        match types.get(cur) {
            Type::Primitive(p) => return Some(*p),
            Type::Alias(_, inner) => cur = *inner,
            _ => return None,
        }
    }
    None
}

fn is_explicit_vacuum_entry(
    func: &MirFunction,
    types: &TypeTable,
    referenced: &HashSet<MirFunctionId>,
) -> bool {
    func.source.is_none()
        && func.name.is_none()
        && func.params.is_empty()
        && peel_entry_primitive(types, func.return_ty) == Some(Primitive::Void)
        && !referenced.contains(&func.id)
}

fn is_explicit_number_entry(
    func: &MirFunction,
    types: &TypeTable,
    referenced: &HashSet<MirFunctionId>,
) -> bool {
    func.source.is_none()
        && func.name.is_none()
        && func.params.is_empty()
        && peel_entry_primitive(types, func.return_ty) == Some(Primitive::Int)
        && !referenced.contains(&func.id)
}

/// Locate the program's explicit synthetic entry (`EntryKind::Main`), matching
/// `radix_mir::MirNames::explicit_entry_function`.
pub(crate) fn find_explicit_main(program: &MirProgram, types: &TypeTable) -> Option<MirFunctionId> {
    let mut collector = ReferencedFunctions::default();
    walk_program(&mut collector, program);

    program
        .functions
        .iter()
        .filter(|f| is_explicit_vacuum_entry(f, types, &collector.functions))
        .max_by_key(|f| f.id.0)
        .or_else(|| {
            program
                .functions
                .iter()
                .filter(|f| is_explicit_number_entry(f, types, &collector.functions))
                .max_by_key(|f| f.id.0)
        })
        .map(|f| f.id)
}

/// Assign deterministic, collision-free LIR function and export names across all modules.
///
/// Unique authored names retain their original spelling so single-file output is unchanged.
/// Colliding names (for example duplicate module-local helpers across sibling modules, or an
/// authored function colliding with the synthetic `main` entry) are deterministically suffixed
/// with `_f<MirFunctionId>` (plus a numeric tie-breaker if that candidate is already taken).
pub(crate) fn assign_function_names(
    program: &MirProgram,
    explicit_main: Option<MirFunctionId>,
    interner: Option<&Interner>,
) -> HashMap<MirFunctionId, String> {
    let mut ordered: Vec<&MirFunction> = program.functions.iter().collect();
    ordered.sort_by_key(|func| func.id.0);

    let mut counts: HashMap<String, usize> = HashMap::new();
    for func in &ordered {
        let base = if Some(func.id) == explicit_main {
            "main".to_owned()
        } else {
            func_name(func, interner)
        };
        *counts.entry(base).or_insert(0) += 1;
    }

    let mut used: HashSet<String> = HashSet::new();
    let mut assigned: HashMap<MirFunctionId, String> = HashMap::with_capacity(ordered.len());

    if let Some(main_id) = explicit_main {
        used.insert("main".to_owned());
        assigned.insert(main_id, "main".to_owned());
    }
    for func in &ordered {
        if Some(func.id) == explicit_main {
            continue;
        }
        let base = func_name(func, interner);
        let collides_with_main = explicit_main.is_some() && base == "main";
        if !collides_with_main && counts.get(&base).copied().unwrap_or(0) == 1 {
            used.insert(base.clone());
            assigned.insert(func.id, base);
        }
    }

    for func in &ordered {
        if assigned.contains_key(&func.id) {
            continue;
        }
        let base = func_name(func, interner);
        let mut candidate = format!("{base}_f{}", func.id.0);
        if used.contains(&candidate) {
            let mut suffix = 0usize;
            while used.contains(&candidate) {
                candidate = format!("{base}_f{}_{suffix}", func.id.0);
                suffix += 1;
            }
        }
        used.insert(candidate.clone());
        assigned.insert(func.id, candidate);
    }

    assigned
}

/// Select the program's explicit synthetic entry (`EntryKind::Main`), matching
/// `radix_mir::MirNames::explicit_entry_function`, plus `EntryKind::Export` entries
/// for authored named functions using the shared disambiguated function names.
pub(crate) fn collect_entries(
    program: &MirProgram,
    explicit_main: Option<MirFunctionId>,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    fn_names: &HashMap<MirFunctionId, String>,
) -> Vec<Entry> {
    let mut entries = Vec::new();
    if let Some(main_id) = explicit_main
        && let Some(sig) = fn_map.get(&main_id)
    {
        entries.push(Entry {
            name: "main".to_owned(),
            func: sig.lir_id,
            kind: EntryKind::Main,
        });
    }

    for func in &program.functions {
        if Some(func.id) == explicit_main {
            continue;
        }
        if func.source.is_some()
            && func.name.is_some()
            && let Some(sig) = fn_map.get(&func.id)
        {
            let export_name = fn_names
                .get(&func.id)
                .cloned()
                .unwrap_or_else(|| format!("fn_{}", func.id.0));
            entries.push(Entry {
                name: export_name,
                func: sig.lir_id,
                kind: EntryKind::Export,
            });
        }
    }

    entries
}

/// Formatting context threaded through LIR display lowering.
#[derive(Clone, Copy)]
pub(crate) struct DisplayCtx {
    pub(crate) in_collection: bool,
    pub(crate) dynamic: bool,
}

/// Whether `ty` holds dynamic `value`/`json` data through lists, maps, or options,
/// matching CLIF's `display.rs::holds_dynamic_data`.
pub(crate) fn holds_dynamic_data(types: &TypeTable, ty: TypeId, depth: u8) -> bool {
    if depth > 8 {
        return false;
    }
    let mut cur = ty;
    for _ in 0..MAX_ENTRY_ALIAS_DEPTH {
        match types.get(cur) {
            Type::Alias(_, inner) => cur = *inner,
            _ => break,
        }
    }
    match types.get(cur) {
        Type::Primitive(Primitive::Value | Primitive::Json) => true,
        Type::Map(_, element)
        | Type::Option(element)
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. } => holds_dynamic_data(types, *element, depth + 1),
        _ => false,
    }
}

impl FnLowerer<'_> {
    pub(crate) fn emit_data_addr(&mut self, insts: &mut Vec<Inst>, id: DataId) -> ValId {
        let addr = self.alloc_val();
        insts.push(Inst {
            results: vec![(addr, Ty::Ptr)],
            op: Op::DataAddr(id),
        });
        addr
    }

    /// Lower a `String`, `Ascii`, or `Bytes` literal into a deduplicated read-only `DataObject`
    /// and materialize its pointer via `Op::DataAddr`.
    pub(crate) fn lower_static_constant(
        &mut self,
        c: &MirConstant,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        match c {
            MirConstant::String(sym) => {
                let Some(interner) = self.interner else {
                    return Err(refuse("constant-string-needs-interner", &self.name));
                };
                let decoded = decode_textus_literal(interner.resolve(*sym));
                let data_id = self.data.intern_text(&decoded);
                let ptr = self.emit_data_addr(insts, data_id);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                })
            }
            MirConstant::Ascii(sym) => {
                let Some(interner) = self.interner else {
                    return Err(refuse("constant-ascii-needs-interner", &self.name));
                };
                let raw = interner.resolve(*sym);
                let decoded = decode_ascii_literal(raw).unwrap_or_else(|_| raw.to_owned());
                if decoded.as_bytes().contains(&0) {
                    return Err(refuse("constant-ascii-embedded-nul", &self.name));
                }
                let data_id = self.data.intern_ascii(&decoded);
                let ptr = self.emit_data_addr(insts, data_id);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Ascii,
                })
            }
            MirConstant::Bytes(bytes) => {
                let data_id = self.data.intern_bytes(bytes);
                let ptr = self.emit_data_addr(insts, data_id);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Bytes,
                })
            }
            _ => Err(refuse("constant-static", &self.name)),
        }
    }

    /// Lower `MirIntrinsic::Panic` (`TRAP_KIND_PROGRAM_LOGIC`) and `MirIntrinsic::Abort`
    /// (`TRAP_KIND_ABORT`) by reporting the text message through
    /// `__faber_rt_v1_trap([arena: ptr], message: ptr, kind)` and trapping
    /// `TrapKind::ProgramLogic`.
    pub(crate) fn lower_panic(
        &mut self,
        args: &[MirOperand],
        is_abort: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(refuse("runtime-call-panic", &self.name));
        };
        // Keep panic's existing refusal contract for nil, raw-bits, and runtime-array
        // operands (existing tests assert `runtime-call-panic-format` for these).
        let repr = self.peek_operand_repr(arg, &cursor.block_vals);
        if matches!(repr, Some(ValueRepr::Nil | ValueRepr::RuntimeArray(_)))
            || matches!(repr, Some(ValueRepr::Scalar(info)) if info.policy == ScalarPolicy::Bits)
        {
            return Err(refuse("runtime-call-panic-format", &self.name));
        }
        let opt_ty = self.operand_type_id(arg);
        let ptr = match self.lower_typed_operand(arg, cursor, completed, None)? {
            LoweredValue::Physical { addr, layout, .. } => {
                self.render_physical_panic_text(addr, &layout, cursor, completed)?
            }
            val => {
                let dynamic = opt_ty.is_some_and(|t| holds_dynamic_data(self.types, t, 0));
                let ctx = DisplayCtx {
                    in_collection: false,
                    dynamic,
                };
                self.render_lowered_value_to_text_ctx(val, opt_ty, ctx, cursor, completed)
                    .map_err(|err| {
                        if matches!(
                            err,
                            LowerError::Unsupported {
                                feature: "runtime-call-format",
                                ..
                            }
                        ) {
                            refuse("runtime-call-panic-format", &self.name)
                        } else {
                            err
                        }
                    })?
            }
        };
        let import = self.imports.trap();
        let kind_code = if is_abort {
            TRAP_KIND_ABORT
        } else {
            TRAP_KIND_PROGRAM_LOGIC
        };
        let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(kind_code));
        let mut call_args = Vec::with_capacity(3);
        if let Some(arena) = self.arena_val {
            call_args.push(arena);
        }
        call_args.push(ptr);
        call_args.push(kind_val);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import,
                args: call_args,
            },
        });
        let always = self.emit_const(&mut cursor.insts, Constant::I8(1));
        self.emit_trap_branch(cursor, completed, always, TrapKind::ProgramLogic);
        Ok(())
    }

    pub(crate) fn call_rt_import_void(
        &mut self,
        insts: &mut Vec<Inst>,
        import: ImportId,
        args: &[ValId],
    ) {
        let mut full_args = Vec::with_capacity(args.len() + usize::from(self.arena_val.is_some()));
        if let Some(arena) = self.arena_val {
            full_args.push(arena);
        }
        full_args.extend_from_slice(args);
        insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import,
                args: full_args,
            },
        });
    }

    pub(crate) fn call_rt_import_val(
        &mut self,
        insts: &mut Vec<Inst>,
        import: ImportId,
        args: &[ValId],
        ret_ty: Ty,
    ) -> ValId {
        let mut full_args = Vec::with_capacity(args.len() + usize::from(self.arena_val.is_some()));
        if let Some(arena) = self.arena_val {
            full_args.push(arena);
        }
        full_args.extend_from_slice(args);
        let out = self.alloc_val();
        insts.push(Inst {
            results: vec![(out, ret_ty)],
            op: Op::CallImport {
                import,
                args: full_args,
            },
        });
        out
    }

    /// Lower handle binary `Add` (`string + string`) returning a `Handle(Text)`.
    pub(crate) fn lower_handle_binary(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let base_op = op.without_word_route();
        if !matches!(base_op, MirBinOp::Add)
            || !matches!(
                dst_repr,
                ValueRepr::Handle(HandleKind::Text | HandleKind::Value)
            )
        {
            return Err(refuse("non-scalar-value-op", &self.name));
        }
        let text_hint = ValueRepr::Handle(HandleKind::Text);
        let lhs = self.lower_typed_operand(lhs_op, cursor, completed, Some(&text_hint))?;
        let rhs = self.lower_typed_operand(rhs_op, cursor, completed, Some(&text_hint))?;
        let (
            LoweredValue::Handle {
                ptr: lp,
                kind: HandleKind::Text,
            },
            LoweredValue::Handle {
                ptr: rp,
                kind: HandleKind::Text,
            },
        ) = (lhs, rhs)
        else {
            return Err(refuse("non-scalar-value-op", &self.name));
        };
        let import = self.imports.text_concat();
        let ptr = self.call_rt_import_val(&mut cursor.insts, import, &[lp, rp], Ty::Ptr);
        if matches!(dst_repr, ValueRepr::Handle(HandleKind::Value)) {
            let boxed = self.box_to_value(
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                },
                &mut cursor.insts,
            )?;
            Ok(LoweredValue::Handle {
                ptr: boxed,
                kind: HandleKind::Value,
            })
        } else {
            Ok(LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            })
        }
    }

    /// Lower `==` / `!=` / `<` / `<=` / `>` / `>=` on `Handle(Text)` and `Handle(Ascii)` via `faber-rt-v1`.
    pub(crate) fn try_lower_handle_eq(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<(ValId, ScalarInfo)>, LowerError> {
        if !matches!(
            op,
            MirBinOp::Eq
                | MirBinOp::NotEq
                | MirBinOp::Lt
                | MirBinOp::LtEq
                | MirBinOp::Gt
                | MirBinOp::GtEq
        ) {
            return Ok(None);
        }
        let kind = match (
            self.peek_operand_repr(lhs_op, &cursor.block_vals),
            self.peek_operand_repr(rhs_op, &cursor.block_vals),
        ) {
            (Some(ValueRepr::Handle(k)), _) | (_, Some(ValueRepr::Handle(k)))
                if matches!(
                    k,
                    HandleKind::Text
                        | HandleKind::Ascii
                        | HandleKind::Map
                        | HandleKind::Ledger
                        | HandleKind::Set
                ) =>
            {
                k
            }
            _ => match (lhs_op, rhs_op) {
                (MirOperand::Constant(MirConstant::String(_)), _)
                | (_, MirOperand::Constant(MirConstant::String(_))) => HandleKind::Text,
                (MirOperand::Constant(MirConstant::Ascii(_)), _)
                | (_, MirOperand::Constant(MirConstant::Ascii(_))) => HandleKind::Ascii,
                _ => return Ok(None),
            },
        };
        let expected = ValueRepr::Handle(kind);
        let lhs = self.lower_typed_operand(lhs_op, cursor, completed, Some(&expected))?;
        let rhs = self.lower_typed_operand(rhs_op, cursor, completed, Some(&expected))?;
        let (
            LoweredValue::Handle { ptr: lp, kind: lk },
            LoweredValue::Handle { ptr: rp, kind: rk },
        ) = (lhs, rhs)
        else {
            return Ok(None);
        };
        if lk != kind || rk != kind {
            return Ok(None);
        }
        let out = match (kind, op) {
            (HandleKind::Text, MirBinOp::Eq) => {
                let imp = self.imports.text_eq();
                self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I8)
            }
            (HandleKind::Text, MirBinOp::NotEq) => {
                let imp = self.imports.text_ne();
                self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I8)
            }
            (HandleKind::Ascii, MirBinOp::Eq) => {
                let imp = self.imports.ascii_eq();
                self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I8)
            }
            (HandleKind::Ascii, MirBinOp::NotEq) => {
                let imp = self.imports.ascii_ne();
                self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I8)
            }
            (HandleKind::Text | HandleKind::Ascii, ord_op) => {
                let (tl, tr) = if kind == HandleKind::Ascii {
                    let imp = self.imports.text_from_ascii();
                    (
                        self.call_rt_import_val(&mut cursor.insts, imp, &[lp], Ty::Ptr),
                        self.call_rt_import_val(&mut cursor.insts, imp, &[rp], Ty::Ptr),
                    )
                } else {
                    (lp, rp)
                };
                let cmp_imp = self.imports.text_cmp();
                let ord = self.call_rt_import_val(&mut cursor.insts, cmp_imp, &[tl, tr], Ty::I64);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let pred = match ord_op {
                    MirBinOp::Lt => radix_lir::CmpOp::SLt,
                    MirBinOp::LtEq => radix_lir::CmpOp::SLe,
                    MirBinOp::Gt => radix_lir::CmpOp::SGt,
                    _ => radix_lir::CmpOp::SGe,
                };
                self.emit_cmp(&mut cursor.insts, pred, ord, zero)
            }
            (k @ (HandleKind::Map | HandleKind::Ledger | HandleKind::Set), eq_op) => {
                let Some(res) = self.lower_container_eq(eq_op, k, lp, rp, &mut cursor.insts) else {
                    return Ok(None);
                };
                res
            }
            _ => return Ok(None),
        };
        Ok(Some((out, dst_info)))
    }

    fn render_operand_to_text(
        &mut self,
        arg: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let opt_ty = self.operand_type_id(arg);
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        let dynamic = opt_ty.is_some_and(|t| holds_dynamic_data(self.types, t, 0));
        let ctx = DisplayCtx {
            in_collection: false,
            dynamic,
        };
        self.render_lowered_value_to_text_ctx(val, opt_ty, ctx, cursor, completed)
    }

    pub(crate) fn text_concat_val(
        &mut self,
        insts: &mut Vec<Inst>,
        lhs: ValId,
        rhs: ValId,
    ) -> ValId {
        let imp = self.imports.text_concat();
        self.call_rt_import_val(insts, imp, &[lhs, rhs], Ty::Ptr)
    }

    pub(crate) fn emit_comma_if_nonzero(
        &mut self,
        acc: ValId,
        idx: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let is_nonzero = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, idx, zero);
        let sep_bb = self.alloc_block();
        let merge_bb = self.alloc_block();
        let cur_insts = std::mem::take(&mut cursor.insts);
        let cur_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_params,
            insts: cur_insts,
            term: Term::Branch {
                cond: is_nonzero,
                then_bb: sep_bb,
                then_args: vec![],
                else_bb: merge_bb,
                else_args: vec![acc],
            },
        });
        cursor.cur_bb_id = sep_bb;
        cursor.cur_bb_params = vec![];
        let comma_id = self.data.intern_text(", ");
        let comma_ptr = self.emit_data_addr(&mut cursor.insts, comma_id);
        let with_sep = self.text_concat_val(&mut cursor.insts, acc, comma_ptr);
        let sep_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts: sep_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![with_sep],
            },
        });
        let merged = self.alloc_val();
        cursor.cur_bb_id = merge_bb;
        cursor.cur_bb_params = vec![(merged, Ty::Ptr)];
        cursor.insts = vec![];
        merged
    }

    pub(crate) fn render_lowered_value_to_text_ctx(
        &mut self,
        val: LoweredValue,
        opt_ty: Option<TypeId>,
        ctx: DisplayCtx,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if let Some(txt) = self.try_render_wide_to_text(&val, cursor) {
            return Ok(txt);
        }
        if let Some(ptr) = self.try_render_numeric_handle_to_text(&val, cursor) {
            return Ok(ptr);
        }
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => {
                if ctx.in_collection && !ctx.dynamic {
                    let import = self.imports.text_debug();
                    Ok(self.call_rt_import_val(&mut cursor.insts, import, &[ptr], Ty::Ptr))
                } else {
                    Ok(ptr)
                }
            }
            LoweredValue::Nil => {
                let import = self.imports.text_none();
                Ok(self.call_rt_import_val(&mut cursor.insts, import, &[], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) => match info.policy {
                ScalarPolicy::Bool => {
                    let import = self.imports.text_i1();
                    Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v], Ty::Ptr))
                }
                ScalarPolicy::Bits => {
                    let v64 = self.fit_extend(&mut cursor.insts, v, info, Ty::I64);
                    let width = self
                        .emit_const(&mut cursor.insts, Constant::I32(i32::from(info.bit_width)));
                    let import = self.imports.text_bits();
                    Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v64, width], Ty::Ptr))
                }
                ScalarPolicy::Float => {
                    if info.ty == Ty::F32 {
                        let import = self.imports.text_f32();
                        Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v], Ty::Ptr))
                    } else if info.bit_width < 64 {
                        let v32 = self.emit_convert(
                            &mut cursor.insts,
                            ConvertOp::FloatDemote,
                            v,
                            Ty::F32,
                        );
                        let import = self.imports.text_f32();
                        Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v32], Ty::Ptr))
                    } else {
                        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
                        let import = self.imports.text_f64();
                        Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v64], Ty::Ptr))
                    }
                }
                _ => {
                    if info.ty == Ty::I128 || (info.is_unsigned() && info.bit_width >= 64) {
                        let (lo, hi) = self.split_wide_to_i64_pair(&mut cursor.insts, v, info);
                        let unsigned = self.emit_const(
                            &mut cursor.insts,
                            Constant::I8(i8::from(info.is_unsigned() || info.is_raw_bits())),
                        );
                        let import = self.imports.text_wide();
                        Ok(self.call_rt_import_val(
                            &mut cursor.insts,
                            import,
                            &[lo, hi, unsigned],
                            Ty::Ptr,
                        ))
                    } else {
                        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::I64);
                        let import = self.imports.text_i64();
                        Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v64], Ty::Ptr))
                    }
                }
            },
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Ascii,
            } => {
                let import = self.imports.text_from_ascii();
                let txt = self.call_rt_import_val(&mut cursor.insts, import, &[ptr], Ty::Ptr);
                if ctx.in_collection && !ctx.dynamic {
                    let dbg = self.imports.text_debug();
                    Ok(self.call_rt_import_val(&mut cursor.insts, dbg, &[txt], Ty::Ptr))
                } else {
                    Ok(txt)
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Bytes,
            } => {
                let import = self.imports.text_from_bytes();
                Ok(self.call_rt_import_val(&mut cursor.insts, import, &[ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Value,
            } => {
                let dyn_flag = self.emit_const(&mut cursor.insts, Constant::I32(1));
                let import = self.imports.valor_display();
                Ok(self.call_rt_import_val(&mut cursor.insts, import, &[ptr, dyn_flag], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Channel,
            } => {
                let import = self.imports.sermo_text();
                Ok(self.call_rt_import_val(&mut cursor.insts, import, &[ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                kind: HandleKind::Closure,
                ..
            } => {
                let id = self.data.intern_text("<closure>");
                Ok(self.emit_data_addr(&mut cursor.insts, id))
            }
            LoweredValue::Handle {
                ptr,
                kind: kind @ (HandleKind::Map | HandleKind::Ledger | HandleKind::Set),
            } => self.format_container_handle_ctx(ptr, kind, opt_ty, ctx, cursor, completed),
            LoweredValue::Handle { ptr, kind } => self
                .format_container_handle(ptr, kind, &mut cursor.insts)
                .ok_or_else(|| refuse("runtime-call-format", &self.name)),
            LoweredValue::RuntimeArray { handle } => {
                self.render_runtime_array_to_text(handle, opt_ty, ctx, cursor, completed)
            }
            LoweredValue::Physical { addr, layout, .. } => {
                self.render_physical_to_text(addr, &layout, opt_ty, ctx, cursor, completed)
            }
            LoweredValue::Void => Err(refuse("runtime-call-format", &self.name)),
        }
    }

    fn array_elem_type_id(&self, opt_ty: Option<TypeId>) -> Option<TypeId> {
        let peeled = peel_aliases(self.mir_ctx, opt_ty?)?;
        match self.types.get(peeled) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. }
            | Type::Cursor(elem)
            | Type::AsyncCursor(elem, _) => Some(*elem),
            _ => None,
        }
    }

    fn render_runtime_array_to_text(
        &mut self,
        handle: ValId,
        opt_ty: Option<TypeId>,
        ctx: DisplayCtx,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let elem_ty = self.array_elem_type_id(opt_ty);
        let Some(ty_id) = opt_ty else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        let Ok(ValueRepr::RuntimeArray(info)) = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(ty_id),
            &self.name,
            self.channel_handles,
        ) else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        let len_imp = self.imports.array_length();
        let len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[handle], Ty::I64);
        let open_id = self.data.intern_text("[");
        let acc0 = self.emit_data_addr(&mut cursor.insts, open_id);
        let i0 = self.emit_const(&mut cursor.insts, Constant::I64(0));

        let hdr_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let cur_insts = std::mem::take(&mut cursor.insts);
        let cur_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_params,
            insts: cur_insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![i0, acc0],
            },
        });

        let i_param = self.alloc_val();
        let acc_param = self.alloc_val();
        cursor.cur_bb_id = hdr_bb;
        cursor.cur_bb_params = vec![(i_param, Ty::I64), (acc_param, Ty::Ptr)];
        cursor.insts = vec![];
        let cond = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, i_param, len);
        let hdr_insts = std::mem::take(&mut cursor.insts);
        let hdr_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: hdr_params,
            insts: hdr_insts,
            term: Term::Branch {
                cond,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: done_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = body_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let acc_sep = self.emit_comma_if_nonzero(acc_param, i_param, cursor, completed);
        let get_imp = self.imports.array_get();
        let raw = self.call_rt_import_val(&mut cursor.insts, get_imp, &[handle, i_param], Ty::I64);
        let elem_val = self.decode_array_elem_value(&mut cursor.insts, raw, &info.elem);
        let elem_dyn = ctx.dynamic || elem_ty.is_some_and(|t| holds_dynamic_data(self.types, t, 0));
        let elem_ctx = DisplayCtx {
            in_collection: true,
            dynamic: elem_dyn,
        };
        let elem_txt =
            self.render_lowered_value_to_text_ctx(elem_val, elem_ty, elem_ctx, cursor, completed)?;
        let acc_next = self.text_concat_val(&mut cursor.insts, acc_sep, elem_txt);
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let i_next = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(i_next, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Add,
                lhs: i_param,
                rhs: one,
            },
        });
        let body_insts = std::mem::take(&mut cursor.insts);
        let body_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: body_params,
            insts: body_insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![i_next, acc_next],
            },
        });

        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let close_id = self.data.intern_text("]");
        let close_ptr = self.emit_data_addr(&mut cursor.insts, close_id);
        Ok(self.text_concat_val(&mut cursor.insts, acc_param, close_ptr))
    }

    fn render_bounded_array_to_text(
        &mut self,
        addr: ValId,
        elem: &ValueRepr,
        elem_stride: u32,
        data_offset: u32,
        opt_ty: Option<TypeId>,
        ctx: DisplayCtx,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let elem_ty = self.array_elem_type_id(opt_ty);
        let len = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(len, Ty::I64)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        let open_id = self.data.intern_text("[");
        let acc0 = self.emit_data_addr(&mut cursor.insts, open_id);
        let i0 = self.emit_const(&mut cursor.insts, Constant::I64(0));

        let hdr_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let cur_insts = std::mem::take(&mut cursor.insts);
        let cur_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_params,
            insts: cur_insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![i0, acc0],
            },
        });

        let i_param = self.alloc_val();
        let acc_param = self.alloc_val();
        cursor.cur_bb_id = hdr_bb;
        cursor.cur_bb_params = vec![(i_param, Ty::I64), (acc_param, Ty::Ptr)];
        cursor.insts = vec![];
        let cond = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, i_param, len);
        let hdr_insts = std::mem::take(&mut cursor.insts);
        let hdr_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: hdr_params,
            insts: hdr_insts,
            term: Term::Branch {
                cond,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: done_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = body_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let acc_sep = self.emit_comma_if_nonzero(acc_param, i_param, cursor, completed);
        let stride_val = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(elem_stride)));
        let data_off_val =
            self.emit_const(&mut cursor.insts, Constant::I64(i64::from(data_offset)));
        let scaled = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(scaled, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Mul,
                lhs: i_param,
                rhs: stride_val,
            },
        });
        let total = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(total, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Add,
                lhs: scaled,
                rhs: data_off_val,
            },
        });
        let elem_addr = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(elem_addr, Ty::Ptr)],
            op: Op::PtrAdd {
                base: addr,
                offset: total,
            },
        });
        let elem_val = self.load_from_addr(&mut cursor.insts, elem_addr, elem);
        let elem_dyn = ctx.dynamic || elem_ty.is_some_and(|t| holds_dynamic_data(self.types, t, 0));
        let elem_ctx = DisplayCtx {
            in_collection: true,
            dynamic: elem_dyn,
        };
        let elem_txt =
            self.render_lowered_value_to_text_ctx(elem_val, elem_ty, elem_ctx, cursor, completed)?;
        let acc_next = self.text_concat_val(&mut cursor.insts, acc_sep, elem_txt);
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let i_next = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(i_next, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Add,
                lhs: i_param,
                rhs: one,
            },
        });
        let body_insts = std::mem::take(&mut cursor.insts);
        let body_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: body_params,
            insts: body_insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![i_next, acc_next],
            },
        });

        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let close_id = self.data.intern_text("]");
        let close_ptr = self.emit_data_addr(&mut cursor.insts, close_id);
        Ok(self.text_concat_val(&mut cursor.insts, acc_param, close_ptr))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_named_fields(
        &mut self,
        addr: ValId,
        type_name: Option<&str>,
        is_variant: bool,
        struct_or_variant_def: Option<DefId>,
        record_ty: Option<TypeId>,
        fields: &[FieldLayout],
        ctx: DisplayCtx,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        if fields.is_empty() {
            let empty = if ctx.dynamic {
                "{}".to_owned()
            } else if let Some(name) = type_name {
                if is_variant {
                    name.to_owned()
                } else {
                    format!("{name} {{}}")
                }
            } else {
                "{}".to_owned()
            };
            let id = self.data.intern_text(&empty);
            return Ok(self.emit_data_addr(&mut cursor.insts, id));
        }
        let open = if ctx.dynamic {
            "{".to_owned()
        } else if let Some(name) = type_name {
            format!("{name} {{ ")
        } else {
            "{ ".to_owned()
        };
        let open_id = self.data.intern_text(&open);
        let mut acc = self.emit_data_addr(&mut cursor.insts, open_id);
        let peeled_record = record_ty.and_then(|t| peel_aliases(self.mir_ctx, t));
        for (idx, field) in fields.iter().enumerate() {
            let field_name = interner.resolve(field.name);
            let label = if idx == 0 {
                if ctx.dynamic {
                    format!("{field_name:?}: ")
                } else {
                    format!("{field_name} = ")
                }
            } else if ctx.dynamic {
                format!(", {field_name:?}: ")
            } else {
                format!(", {field_name} = ")
            };
            let label_id = self.data.intern_text(&label);
            let label_ptr = self.emit_data_addr(&mut cursor.insts, label_id);
            acc = self.text_concat_val(&mut cursor.insts, acc, label_ptr);

            let f_addr = self.emit_ptr_offset(&mut cursor.insts, addr, field.offset);
            let f_val = self.load_from_addr(&mut cursor.insts, f_addr, &field.repr);
            let f_ty = if let Some(def) = struct_or_variant_def {
                if is_variant {
                    self.mir_ctx
                        .variant_fields
                        .get(&def)
                        .and_then(|m| m.get(&field.name))
                        .copied()
                        .map(MirType::semantic_id)
                } else {
                    self.mir_ctx
                        .struct_fields
                        .get(&def)
                        .and_then(|m| m.get(&field.name))
                        .copied()
                        .map(MirType::semantic_id)
                }
            } else if let Some(rec_ty) = peeled_record {
                match self.types.get(rec_ty) {
                    Type::Record(map) => map.get(&field.name).copied(),
                    _ => None,
                }
            } else {
                None
            };
            let f_ctx = DisplayCtx {
                in_collection: true,
                dynamic: ctx.dynamic,
            };
            let f_txt =
                self.render_lowered_value_to_text_ctx(f_val, f_ty, f_ctx, cursor, completed)?;
            acc = self.text_concat_val(&mut cursor.insts, acc, f_txt);
        }
        let close = if ctx.dynamic { "}" } else { " }" };
        let close_id = self.data.intern_text(close);
        let close_ptr = self.emit_data_addr(&mut cursor.insts, close_id);
        Ok(self.text_concat_val(&mut cursor.insts, acc, close_ptr))
    }

    fn load_variant_text_field(
        &mut self,
        addr: ValId,
        fields: &[FieldLayout],
        target_name: &str,
        cursor: &mut BlockCursor,
    ) -> ValId {
        if let Some(interner) = self.interner {
            for field in fields {
                if interner.resolve(field.name) == target_name
                    && matches!(field.repr, ValueRepr::Handle(HandleKind::Text))
                {
                    let f_addr = self.emit_ptr_offset(&mut cursor.insts, addr, field.offset);
                    let ptr = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(ptr, Ty::Ptr)],
                        op: Op::Load {
                            addr: f_addr,
                            offset: 0,
                            ty: Ty::Ptr,
                            flags: MemFlags::natural(),
                        },
                    });
                    return ptr;
                }
            }
        }
        let empty_id = self.data.intern_text("");
        self.emit_data_addr(&mut cursor.insts, empty_id)
    }

    fn render_physical_to_text(
        &mut self,
        addr: ValId,
        layout: &PhysicalLayout,
        opt_ty: Option<TypeId>,
        ctx: DisplayCtx,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match &layout.kind {
            AggregateLayoutKind::Option {
                payload_ty,
                payload,
                payload_offset,
            } => {
                let tag = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag, Ty::I8)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::I8,
                        flags: MemFlags::natural(),
                    },
                });
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let is_some = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);
                let some_bb = self.alloc_block();
                let none_bb = self.alloc_block();
                let merge_bb = self.alloc_block();
                let cur_insts = std::mem::take(&mut cursor.insts);
                let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: cur_params,
                    insts: cur_insts,
                    term: Term::Branch {
                        cond: is_some,
                        then_bb: some_bb,
                        then_args: vec![],
                        else_bb: none_bb,
                        else_args: vec![],
                    },
                });

                cursor.cur_bb_id = some_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                let p_addr = self.emit_ptr_offset(&mut cursor.insts, addr, *payload_offset);
                let p_val = self.load_from_addr(&mut cursor.insts, p_addr, payload);
                let p_txt = self.render_lowered_value_to_text_ctx(
                    p_val,
                    Some(*payload_ty),
                    ctx,
                    cursor,
                    completed,
                )?;
                let some_insts = std::mem::take(&mut cursor.insts);
                let some_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: some_params,
                    insts: some_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![p_txt],
                    },
                });

                cursor.cur_bb_id = none_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                let none_imp = self.imports.text_none();
                let n_txt = self.call_rt_import_val(&mut cursor.insts, none_imp, &[], Ty::Ptr);
                let none_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: none_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![n_txt],
                    },
                });

                let merged = self.alloc_val();
                cursor.cur_bb_id = merge_bb;
                cursor.cur_bb_params = vec![(merged, Ty::Ptr)];
                cursor.insts = vec![];
                Ok(merged)
            }
            AggregateLayoutKind::BoundedArray {
                elem,
                elem_stride,
                data_offset,
                ..
            } => self.render_bounded_array_to_text(
                addr,
                elem,
                *elem_stride,
                *data_offset,
                opt_ty,
                ctx,
                cursor,
                completed,
            ),
            AggregateLayoutKind::Tuple(members) => {
                let prefix_imp = self.imports.text_tuple_prefix();
                let mut acc = self.call_rt_import_val(&mut cursor.insts, prefix_imp, &[], Ty::Ptr);
                let peeled_tuple = opt_ty.and_then(|t| peel_aliases(self.mir_ctx, t));
                for (idx, member) in members.iter().enumerate() {
                    if idx > 0 {
                        let sep_id = self.data.intern_text(", ");
                        let sep_ptr = self.emit_data_addr(&mut cursor.insts, sep_id);
                        acc = self.text_concat_val(&mut cursor.insts, acc, sep_ptr);
                    }
                    let m_addr = self.emit_ptr_offset(&mut cursor.insts, addr, member.offset);
                    let m_val = self.load_from_addr(&mut cursor.insts, m_addr, &member.repr);
                    let m_ty = peeled_tuple.and_then(|t| match self.types.get(t) {
                        Type::Tuple(elems) => elems.get(idx).copied(),
                        _ => None,
                    });
                    let m_dyn = m_ty.is_some_and(|t| holds_dynamic_data(self.types, t, 0));
                    let m_ctx = DisplayCtx {
                        in_collection: true,
                        dynamic: m_dyn,
                    };
                    let m_txt = self
                        .render_lowered_value_to_text_ctx(m_val, m_ty, m_ctx, cursor, completed)?;
                    acc = self.text_concat_val(&mut cursor.insts, acc, m_txt);
                }
                let close_id = self.data.intern_text("]");
                let close_ptr = self.emit_data_addr(&mut cursor.insts, close_id);
                Ok(self.text_concat_val(&mut cursor.insts, acc, close_ptr))
            }
            AggregateLayoutKind::Struct { def, fields } => {
                let name = self
                    .mir_ctx
                    .display_names
                    .get(def)
                    .cloned()
                    .unwrap_or_else(|| "struct".to_owned());
                self.render_named_fields(
                    addr,
                    Some(&name),
                    false,
                    Some(*def),
                    None,
                    fields,
                    ctx,
                    cursor,
                    completed,
                )
            }
            AggregateLayoutKind::Record(fields) => self.render_named_fields(
                addr, None, false, None, opt_ty, fields, ctx, cursor, completed,
            ),
            AggregateLayoutKind::Enum { def, variants, .. } => {
                let enum_name = self
                    .mir_ctx
                    .display_names
                    .get(def)
                    .cloned()
                    .unwrap_or_else(|| "enum".to_owned());
                if variants.is_empty() {
                    let id = self.data.intern_text(&enum_name);
                    return Ok(self.emit_data_addr(&mut cursor.insts, id));
                }
                let tag_val = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag_val, Ty::I32)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                });
                let merge_bb = self.alloc_block();
                let merge_res = self.alloc_val();
                for v in variants {
                    let target_tag = self.emit_const(&mut cursor.insts, Constant::I32(v.tag));
                    let matches = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag_val, target_tag);
                    let hit_bb = self.alloc_block();
                    let next_bb = self.alloc_block();
                    let cur_insts = std::mem::take(&mut cursor.insts);
                    let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                    completed.push(Block {
                        id: cursor.cur_bb_id,
                        hint: BlockHint::Normal,
                        params: cur_params,
                        insts: cur_insts,
                        term: Term::Branch {
                            cond: matches,
                            then_bb: hit_bb,
                            then_args: vec![],
                            else_bb: next_bb,
                            else_args: vec![],
                        },
                    });

                    cursor.cur_bb_id = hit_bb;
                    cursor.cur_bb_params = vec![];
                    cursor.insts = vec![];
                    let qname = self
                        .mir_ctx
                        .display_names
                        .get(&v.def)
                        .cloned()
                        .unwrap_or_else(|| enum_name.clone());
                    let hit_ptr = if let Some((family, variant)) = qname.split_once('.')
                        && let Some(code) =
                            radix_runtime_contract::fault_codes::fault_code(family, variant)
                    {
                        if family == "ConversioFault" {
                            let var_id = self.data.intern_text(variant);
                            let var_ptr = self.emit_data_addr(&mut cursor.insts, var_id);
                            let from_ptr =
                                self.load_variant_text_field(addr, &v.fields, "from", cursor);
                            let to_ptr =
                                self.load_variant_text_field(addr, &v.fields, "to", cursor);
                            let imp = self.imports.conversion_fault_text();
                            let coded = self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[var_ptr, from_ptr, to_ptr],
                                Ty::Ptr,
                            );
                            let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                            let is_null =
                                self.emit_cmp(&mut cursor.insts, CmpOp::Eq, coded, null_ptr);
                            let fallback = self.render_named_fields(
                                addr,
                                Some(&qname),
                                true,
                                Some(v.def),
                                None,
                                &v.fields,
                                ctx,
                                cursor,
                                completed,
                            )?;
                            let chosen = self.alloc_val();
                            cursor.insts.push(Inst {
                                results: vec![(chosen, Ty::Ptr)],
                                op: Op::Select {
                                    cond: is_null,
                                    when_true: fallback,
                                    when_false: coded,
                                },
                            });
                            chosen
                        } else if let Some(sentence) =
                            radix_runtime_contract::trap::Trap::carrier_text(
                                family, variant, "", "",
                            )
                        {
                            let formatted = format!("[{code}] {sentence}");
                            let id = self.data.intern_text(&formatted);
                            self.emit_data_addr(&mut cursor.insts, id)
                        } else {
                            self.render_named_fields(
                                addr,
                                Some(&qname),
                                true,
                                Some(v.def),
                                None,
                                &v.fields,
                                ctx,
                                cursor,
                                completed,
                            )?
                        }
                    } else {
                        self.render_named_fields(
                            addr,
                            Some(&qname),
                            true,
                            Some(v.def),
                            None,
                            &v.fields,
                            ctx,
                            cursor,
                            completed,
                        )?
                    };
                    let hit_insts = std::mem::take(&mut cursor.insts);
                    let hit_params = std::mem::take(&mut cursor.cur_bb_params);
                    completed.push(Block {
                        id: cursor.cur_bb_id,
                        hint: BlockHint::Normal,
                        params: hit_params,
                        insts: hit_insts,
                        term: Term::Jump {
                            target: merge_bb,
                            args: vec![hit_ptr],
                        },
                    });
                    cursor.cur_bb_id = next_bb;
                    cursor.cur_bb_params = vec![];
                }
                let fb_id = self.data.intern_text(&enum_name);
                let fb_ptr = self.emit_data_addr(&mut cursor.insts, fb_id);
                let tail_insts = std::mem::take(&mut cursor.insts);
                let tail_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Cold,
                    params: tail_params,
                    insts: tail_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![fb_ptr],
                    },
                });
                cursor.cur_bb_id = merge_bb;
                cursor.cur_bb_params = vec![(merge_res, Ty::Ptr)];
                cursor.insts = vec![];
                Ok(merge_res)
            }
            AggregateLayoutKind::Union {
                payload_offset,
                members,
            } => {
                if members.is_empty() {
                    let none_imp = self.imports.text_none();
                    return Ok(self.call_rt_import_val(&mut cursor.insts, none_imp, &[], Ty::Ptr));
                }
                let tag_val = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tag_val, Ty::I32)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                });
                let merge_bb = self.alloc_block();
                let merge_res = self.alloc_val();
                for m in members {
                    let target_tag = self.emit_const(&mut cursor.insts, Constant::I32(m.tag));
                    let matches = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag_val, target_tag);
                    let hit_bb = self.alloc_block();
                    let next_bb = self.alloc_block();
                    let cur_insts = std::mem::take(&mut cursor.insts);
                    let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                    completed.push(Block {
                        id: cursor.cur_bb_id,
                        hint: BlockHint::Normal,
                        params: cur_params,
                        insts: cur_insts,
                        term: Term::Branch {
                            cond: matches,
                            then_bb: hit_bb,
                            then_args: vec![],
                            else_bb: next_bb,
                            else_args: vec![],
                        },
                    });

                    cursor.cur_bb_id = hit_bb;
                    cursor.cur_bb_params = vec![];
                    cursor.insts = vec![];
                    let m_addr = self.emit_ptr_offset(&mut cursor.insts, addr, *payload_offset);
                    let m_val = self.load_from_addr(&mut cursor.insts, m_addr, &m.repr);
                    let m_txt =
                        self.render_lowered_value_to_text_ctx(m_val, m.ty, ctx, cursor, completed)?;
                    let hit_insts = std::mem::take(&mut cursor.insts);
                    let hit_params = std::mem::take(&mut cursor.cur_bb_params);
                    completed.push(Block {
                        id: cursor.cur_bb_id,
                        hint: BlockHint::Normal,
                        params: hit_params,
                        insts: hit_insts,
                        term: Term::Jump {
                            target: merge_bb,
                            args: vec![m_txt],
                        },
                    });
                    cursor.cur_bb_id = next_bb;
                    cursor.cur_bb_params = vec![];
                }
                let none_imp = self.imports.text_none();
                let fb_ptr = self.call_rt_import_val(&mut cursor.insts, none_imp, &[], Ty::Ptr);
                let tail_insts = std::mem::take(&mut cursor.insts);
                let tail_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Cold,
                    params: tail_params,
                    insts: tail_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![fb_ptr],
                    },
                });
                cursor.cur_bb_id = merge_bb;
                cursor.cur_bb_params = vec![(merge_res, Ty::Ptr)];
                cursor.insts = vec![];
                Ok(merge_res)
            }
            AggregateLayoutKind::WideLimbs { .. } => Err(refuse("runtime-call-format", &self.name)),
        }
    }

    fn display_name_for_repr(&self, repr: &ValueRepr, fallback: &str) -> String {
        match repr {
            ValueRepr::Physical(PhysicalLayout {
                kind:
                    AggregateLayoutKind::Struct { def, .. } | AggregateLayoutKind::Enum { def, .. },
                ..
            }) => self
                .mir_ctx
                .display_names
                .get(def)
                .cloned()
                .unwrap_or_else(|| fallback.to_owned()),
            ValueRepr::Handle(HandleKind::Text) => "string".to_owned(),
            ValueRepr::Handle(HandleKind::Ascii) => "ascii".to_owned(),
            ValueRepr::Handle(HandleKind::Bytes) => "bytes".to_owned(),
            ValueRepr::Nil => "null".to_owned(),
            _ => fallback.to_owned(),
        }
    }

    fn render_tagged_names(
        &mut self,
        addr: ValId,
        entries: Vec<(i32, String)>,
        fallback: &str,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let fallback_id = self.data.intern_text(fallback);
        if entries.is_empty() {
            return self.emit_data_addr(&mut cursor.insts, fallback_id);
        }
        let tag_val = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(tag_val, Ty::I32)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::I32,
                flags: MemFlags::natural(),
            },
        });
        let merge_bb = self.alloc_block();
        let merge_msg = self.alloc_val();
        for (tag, label) in entries {
            let label_id = self.data.intern_text(&label);
            let target_tag = self.emit_const(&mut cursor.insts, Constant::I32(tag));
            let matches = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag_val, target_tag);
            let hit_bb = self.alloc_block();
            let next_bb = self.alloc_block();
            let cur_insts = std::mem::take(&mut cursor.insts);
            let cur_params = std::mem::take(&mut cursor.cur_bb_params);
            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: cur_params,
                insts: cur_insts,
                term: Term::Branch {
                    cond: matches,
                    then_bb: hit_bb,
                    then_args: vec![],
                    else_bb: next_bb,
                    else_args: vec![],
                },
            });
            cursor.cur_bb_id = hit_bb;
            let hit_ptr = self.emit_data_addr(&mut cursor.insts, label_id);
            let hit_insts = std::mem::take(&mut cursor.insts);
            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Cold,
                params: vec![],
                insts: hit_insts,
                term: Term::Jump {
                    target: merge_bb,
                    args: vec![hit_ptr],
                },
            });
            cursor.cur_bb_id = next_bb;
            cursor.cur_bb_params = vec![];
        }
        let fb_ptr = self.emit_data_addr(&mut cursor.insts, fallback_id);
        let tail_insts = std::mem::take(&mut cursor.insts);
        let tail_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: tail_params,
            insts: tail_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![fb_ptr],
            },
        });
        cursor.cur_bb_id = merge_bb;
        cursor.cur_bb_params = vec![(merge_msg, Ty::Ptr)];
        cursor.insts = vec![];
        merge_msg
    }

    fn render_physical_panic_text(
        &mut self,
        addr: ValId,
        layout: &PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match &layout.kind {
            AggregateLayoutKind::Union { members, .. } => {
                let entries = members
                    .iter()
                    .map(|m| (m.tag, self.display_name_for_repr(&m.repr, "fault")))
                    .collect();
                Ok(self.render_tagged_names(addr, entries, "fault", cursor, completed))
            }
            AggregateLayoutKind::Enum { def, variants, .. } => {
                let fallback = self
                    .mir_ctx
                    .display_names
                    .get(def)
                    .map_or("enum", String::as_str);
                let entries = variants
                    .iter()
                    .map(|v| {
                        let name = self
                            .mir_ctx
                            .display_names
                            .get(&v.def)
                            .cloned()
                            .unwrap_or_else(|| fallback.to_owned());
                        (v.tag, name)
                    })
                    .collect();
                Ok(self.render_tagged_names(addr, entries, fallback, cursor, completed))
            }
            AggregateLayoutKind::Struct { def, .. } => {
                let name = self
                    .mir_ctx
                    .display_names
                    .get(def)
                    .map_or("struct", String::as_str);
                let data_id = self.data.intern_text(name);
                Ok(self.emit_data_addr(&mut cursor.insts, data_id))
            }
            AggregateLayoutKind::Record(_) => {
                let data_id = self.data.intern_text("record");
                Ok(self.emit_data_addr(&mut cursor.insts, data_id))
            }
            _ => Err(refuse("runtime-call-panic-format", &self.name)),
        }
    }

    /// Lower `MirIntrinsic::FormatString { template }` by splitting on `§` holes,
    /// rendering each argument via `faber-rt-v1`, and concatenating pieces.
    pub(crate) fn lower_format_string(
        &mut self,
        destination: &Option<MirPlace>,
        template: Symbol,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        let decoded = decode_textus_literal(interner.resolve(template));
        let mut rendered = Vec::with_capacity(args.len());
        for arg in args {
            rendered.push(self.render_operand_to_text(arg, cursor, completed)?);
        }

        enum Part {
            Literal(String),
            Arg(usize),
        }
        let mut parts = Vec::new();
        let mut lit = String::new();
        let mut chars = decoded.chars().peekable();
        let mut next_arg = 0usize;
        while let Some(ch) = chars.next() {
            if ch != '§' {
                lit.push(ch);
                continue;
            }
            let mut idx_str = String::new();
            while chars.peek().is_some_and(char::is_ascii_digit) {
                if let Some(d) = chars.next() {
                    idx_str.push(d);
                }
            }
            let arg_idx = if idx_str.is_empty() {
                let c = next_arg;
                next_arg += 1;
                c
            } else {
                idx_str.parse::<usize>().unwrap_or(usize::MAX)
            };
            if arg_idx < rendered.len() {
                if !lit.is_empty() {
                    parts.push(Part::Literal(std::mem::take(&mut lit)));
                }
                parts.push(Part::Arg(arg_idx));
            } else {
                lit.push('§');
                lit.push_str(&idx_str);
            }
        }
        if !lit.is_empty() {
            parts.push(Part::Literal(lit));
        }

        let mut acc: Option<ValId> = None;
        for part in parts {
            let piece = match part {
                Part::Literal(s) => {
                    let id = self.data.intern_text(&s);
                    self.emit_data_addr(&mut cursor.insts, id)
                }
                Part::Arg(i) => rendered[i],
            };
            acc = Some(match acc {
                None => piece,
                Some(prev) => {
                    let import = self.imports.text_concat();
                    self.call_rt_import_val(&mut cursor.insts, import, &[prev, piece], Ty::Ptr)
                }
            });
        }
        let result = match acc {
            Some(ptr) => ptr,
            None => {
                let empty_id = self.data.intern_text("");
                self.emit_data_addr(&mut cursor.insts, empty_id)
            }
        };
        if let Some(dst_place) = destination {
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(
                dst,
                LoweredValue::Handle {
                    ptr: result,
                    kind: HandleKind::Text,
                },
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    /// Lower `MirIntrinsic::FormatValue` for both empty and non-empty `¶ "spec"` layouts.
    pub(crate) fn lower_format_value(
        &mut self,
        destination: &Option<MirPlace>,
        spec: Symbol,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        let raw_spec = interner.resolve(spec);
        let decoded_spec = decode_textus_literal(raw_spec);
        let [arg] = args else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        let ptr = if raw_spec.is_empty() || decoded_spec.is_empty() {
            self.render_operand_to_text(arg, cursor, completed)?
        } else {
            self.render_operand_with_spec(arg, &decoded_spec, cursor, completed)?
        };
        if let Some(dst_place) = destination {
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(
                dst,
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                },
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    /// Lower `MirIntrinsic::ChannelOpen` (`ad 'route'`).
    pub(crate) fn lower_channel_open(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [route_op] = args else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let route_text = match (route_op, self.interner) {
            (MirOperand::Constant(MirConstant::String(sym)), Some(interner)) => {
                Some(decode_textus_literal(interner.resolve(*sym)))
            }
            _ => None,
        };
        let handler = route_text
            .as_deref()
            .and_then(|text| self.handler_targets.get(text).copied());
        if let Some(text) = route_text.as_deref()
            && self.handler_routes.contains(text)
            && handler.is_none()
        {
            return Err(refuse("ad-handler-unresolved", &self.name));
        }
        let LoweredValue::Handle {
            ptr: route_ptr,
            kind: HandleKind::Text,
        } = self.lower_typed_operand(
            route_op,
            cursor,
            completed,
            Some(&ValueRepr::Handle(HandleKind::Text)),
        )?
        else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let import = if handler.is_some() {
            self.imports.channel_open_handler()
        } else {
            self.imports.channel_open()
        };
        let handle = self.call_rt_import_val(&mut cursor.insts, import, &[route_ptr], Ty::Ptr);
        if let Some(text) = route_text.as_deref() {
            let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
            let unavailable = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, handle, null_ptr);
            let msg = radix_runtime_contract::trap::text::sermo_route_before_provider(text);
            self.emit_message_trap_branch(
                cursor,
                completed,
                unavailable,
                &msg,
                TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::ProgramLogic,
            );
        }
        if let Some(dst_place) = destination {
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(
                dst,
                LoweredValue::Handle {
                    ptr: handle,
                    kind: HandleKind::Channel,
                },
                cursor,
                completed,
            )?;
            if let Some(dst_slot) = crate::ChannelSlot::from_place(dst_place) {
                if let Some(handler_id) = handler {
                    self.channel_handlers.insert(dst_slot, handler_id);
                } else {
                    self.channel_handlers.remove(&dst_slot);
                }
            }
        }
        if let Some(handler_id) = handler {
            let param_count = self
                .fn_map
                .get(&handler_id)
                .ok_or(LowerError::UnknownFunction(handler_id))?
                .param_reprs
                .len();
            if param_count == 0 {
                self.invoke_ad_handler(handler_id, handle, None, cursor, completed)?;
            }
        }
        Ok(())
    }

    /// Lower `MirIntrinsic::ChannelSetOpener`.
    pub(crate) fn lower_channel_set_opener(
        &mut self,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [channel_op, payload_op] = args else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let handler = crate::ChannelSlot::from_operand(channel_op)
            .and_then(|slot| self.channel_handlers.get(&slot).copied());
        let LoweredValue::Handle {
            ptr: channel_ptr,
            kind: HandleKind::Channel,
        } = self.lower_typed_operand(channel_op, cursor, completed, None)?
        else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        if let Some(handler_id) = handler {
            return self.invoke_ad_handler(
                handler_id,
                channel_ptr,
                Some(payload_op),
                cursor,
                completed,
            );
        }
        let payload = self.lower_typed_operand(payload_op, cursor, completed, None)?;
        let value_ptr = self.box_to_value(payload, &mut cursor.insts)?;
        let import = self.imports.channel_set_opener();
        self.call_rt_import_void(&mut cursor.insts, import, &[channel_ptr, value_ptr]);
        Ok(())
    }

    /// Invoke a statically resolved local `@answer` / `@ad` handler and cache its reply
    /// or textual alternate exit on `channel_ptr`.
    fn invoke_ad_handler(
        &mut self,
        handler_id: MirFunctionId,
        channel_ptr: ValId,
        opener: Option<&MirOperand>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let callee_sig = self
            .fn_map
            .get(&handler_id)
            .ok_or(LowerError::UnknownFunction(handler_id))?
            .clone();
        if callee_sig.is_generator || callee_sig.has_closure_env {
            return Err(refuse("ad-handler-generator", &self.name));
        }
        let args: Vec<MirOperand> = opener.into_iter().cloned().collect();
        if callee_sig.param_reprs.len() > 1 || callee_sig.param_reprs.len() != args.len() {
            return Err(refuse("ad-handler-arity", &self.name));
        }
        let (mut lir_args, writebacks) = crate::lower_call_args(
            self,
            &args,
            &callee_sig.param_reprs,
            &callee_sig.param_by_ref,
            cursor,
            completed,
        )?;
        // Deep-copy mutable collection openers passed by value so handler mutations
        // never alias the caller's list or map.
        if let Some(first_repr) = callee_sig.param_reprs.first()
            && !callee_sig.param_by_ref.first().copied().unwrap_or(false)
        {
            let arg_idx = usize::from(self.arena_val.is_some());
            match first_repr {
                ValueRepr::RuntimeArray(_) => {
                    let dup_imp = self.imports.array_duplicate();
                    let dup = self.call_rt_import_val(
                        &mut cursor.insts,
                        dup_imp,
                        &[lir_args[arg_idx]],
                        Ty::Ptr,
                    );
                    lir_args[arg_idx] = dup;
                }
                ValueRepr::Handle(HandleKind::Map) => {
                    let dup_imp = self.imports.map_duplicate();
                    let dup = self.call_rt_import_val(
                        &mut cursor.insts,
                        dup_imp,
                        &[lir_args[arg_idx]],
                        Ty::Ptr,
                    );
                    lir_args[arg_idx] = dup;
                }
                _ => {}
            }
        }
        if matches!(&callee_sig.ret_repr, ValueRepr::Physical(_)) {
            return Err(refuse("ad-handler-reply-repr", &self.name));
        }
        let mut results = Vec::new();
        let payload_val = match &callee_sig.ret_repr {
            ValueRepr::Scalar(r) => {
                let v = self.alloc_val();
                results.push((v, r.ty));
                Some(v)
            }
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                let v = self.alloc_val();
                results.push((v, Ty::Ptr));
                Some(v)
            }
            ValueRepr::Void | ValueRepr::Nil => None,
            ValueRepr::Never | ValueRepr::Physical(_) => {
                return Err(refuse("ad-handler-reply-repr", &self.name));
            }
        };
        let (err_slot, err_payload, err_tag) = if let Some(err_repr) = &callee_sig.err_repr {
            if !matches!(err_repr, ValueRepr::Handle(HandleKind::Text)) {
                return Err(refuse("ad-handler-error-repr", &self.name));
            }
            let err_slot = if callee_sig.err_out {
                let slot = self.alloc_out_slot(Ty::Ptr);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                lir_args.push(addr);
                Some(slot)
            } else {
                None
            };
            let err_payload = if callee_sig.err_out {
                None
            } else {
                let v = self.alloc_val();
                results.push((v, Ty::Ptr));
                Some(v)
            };
            let tag = self.alloc_val();
            results.push((tag, Ty::I8));
            (err_slot, err_payload, Some(tag))
        } else {
            (None, None, None)
        };

        cursor.insts.push(Inst {
            results,
            op: Op::Call {
                func: callee_sig.lir_id,
                args: lir_args,
            },
        });
        self.apply_mut_ref_writebacks(&writebacks, cursor, completed)?;

        if let Some(status_val) = err_tag {
            let zero_tag = self.emit_const(&mut cursor.insts, Constant::I8(0));
            let is_err = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status_val, zero_tag);
            let failed_bb = self.alloc_block();
            let ok_bb = self.alloc_block();
            let join_bb = self.alloc_block();
            let old_id = cursor.cur_bb_id;
            let old_params = std::mem::take(&mut cursor.cur_bb_params);
            let old_insts = std::mem::take(&mut cursor.insts);
            let old_vals = std::mem::take(&mut cursor.block_vals);
            completed.push(Block {
                id: old_id,
                hint: BlockHint::Normal,
                params: old_params,
                insts: old_insts,
                term: Term::Branch {
                    cond: is_err,
                    then_bb: failed_bb,
                    then_args: vec![],
                    else_bb: ok_bb,
                    else_args: vec![],
                },
            });

            let mut ok_insts = Vec::new();
            self.emit_store_ad_handler_reply(
                channel_ptr,
                &callee_sig.ret_repr,
                payload_val,
                &mut ok_insts,
            )?;
            completed.push(Block {
                id: ok_bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts: ok_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
            });

            let mut fail_insts = Vec::new();
            let err_ptr = if let Some(slot) = err_slot {
                self.load_slot(&mut fail_insts, slot, Ty::Ptr)
            } else {
                err_payload.ok_or_else(|| refuse("ad-handler-error-repr", &self.name))?
            };
            let err_imp = self.imports.channel_set_handler_error();
            self.call_rt_import_void(&mut fail_insts, err_imp, &[channel_ptr, err_ptr]);
            completed.push(Block {
                id: failed_bb,
                hint: BlockHint::Cold,
                params: vec![],
                insts: fail_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
            });

            cursor.cur_bb_id = join_bb;
            cursor.cur_bb_params = Vec::new();
            cursor.insts = Vec::new();
            cursor.block_vals = old_vals;
        } else {
            self.emit_store_ad_handler_reply(
                channel_ptr,
                &callee_sig.ret_repr,
                payload_val,
                &mut cursor.insts,
            )?;
        }
        Ok(())
    }

    fn emit_store_ad_handler_reply(
        &mut self,
        channel_ptr: ValId,
        ret_repr: &ValueRepr,
        payload_val: Option<ValId>,
        insts: &mut Vec<Inst>,
    ) -> Result<(), LowerError> {
        let boxed_ptr = match (ret_repr, payload_val) {
            (ValueRepr::Void | ValueRepr::Nil, _) => self.emit_const(insts, Constant::NullPtr),
            (ValueRepr::Scalar(info), Some(v)) => {
                self.box_to_value(LoweredValue::Scalar(v, *info), insts)?
            }
            (ValueRepr::Handle(kind), Some(ptr)) => {
                self.box_to_value(LoweredValue::Handle { ptr, kind: *kind }, insts)?
            }
            (ValueRepr::RuntimeArray(_), Some(handle)) => {
                self.box_to_value(LoweredValue::RuntimeArray { handle }, insts)?
            }
            _ => return Err(refuse("ad-handler-reply-repr", &self.name)),
        };
        let reply_imp = self.imports.channel_set_handler_reply();
        self.call_rt_import_void(insts, reply_imp, &[channel_ptr, boxed_ptr]);
        Ok(())
    }

    /// Return `{kind, path}` open-data or message-text faults from a conversation;
    /// plain functions trap with `TRAP_KIND_PROGRAM_LOGIC`.
    fn emit_sermo_fault_crossing(
        &mut self,
        channel_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let failed_imp = self.imports.channel_failed();
        let failed = self.call_rt_import_val(&mut cursor.insts, failed_imp, &[channel_ptr], Ty::I8);
        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let is_failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, failed, zero);
        let fault_bb = self.alloc_block();
        let ok_bb = self.alloc_block();
        let old_id = cursor.cur_bb_id;
        let old_params = std::mem::take(&mut cursor.cur_bb_params);
        let old_insts = std::mem::take(&mut cursor.insts);
        let old_vals = std::mem::take(&mut cursor.block_vals);
        completed.push(Block {
            id: old_id,
            hint: BlockHint::Normal,
            params: old_params,
            insts: old_insts,
            term: Term::Branch {
                cond: is_failed,
                then_bb: fault_bb,
                then_args: vec![],
                else_bb: ok_bb,
                else_args: vec![],
            },
        });

        let mut fault_cursor = BlockCursor {
            cur_bb_id: fault_bb,
            cur_bb_params: Vec::new(),
            insts: Vec::new(),
            block_vals: HashMap::new(),
        };
        let term = match self.err_repr.clone() {
            Some(ValueRepr::Handle(HandleKind::Value)) => {
                let rec_imp = self.imports.channel_fault_record();
                let rec = self.call_rt_import_val(
                    &mut fault_cursor.insts,
                    rec_imp,
                    &[channel_ptr],
                    Ty::Ptr,
                );
                self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: rec,
                        kind: HandleKind::Value,
                    },
                    &mut fault_cursor,
                    completed,
                )?
            }
            Some(ValueRepr::Handle(HandleKind::Text)) => {
                let msg_imp = self.imports.channel_fault_message();
                let msg = self.call_rt_import_val(
                    &mut fault_cursor.insts,
                    msg_imp,
                    &[channel_ptr],
                    Ty::Ptr,
                );
                self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: msg,
                        kind: HandleKind::Text,
                    },
                    &mut fault_cursor,
                    completed,
                )?
            }
            None => {
                let msg_imp = self.imports.channel_fault_message();
                let msg = self.call_rt_import_val(
                    &mut fault_cursor.insts,
                    msg_imp,
                    &[channel_ptr],
                    Ty::Ptr,
                );
                let kind_val = self.emit_const(
                    &mut fault_cursor.insts,
                    Constant::I32(TRAP_KIND_PROGRAM_LOGIC),
                );
                let trap_imp = self.imports.trap();
                self.call_rt_import_void(&mut fault_cursor.insts, trap_imp, &[msg, kind_val]);
                Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                }
            }
            Some(_) => return Err(refuse("sermo-fault-channel", &self.name)),
        };
        completed.push(Block {
            id: fault_cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: fault_cursor.cur_bb_params,
            insts: fault_cursor.insts,
            term,
        });

        cursor.cur_bb_id = ok_bb;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        cursor.block_vals = old_vals;
        Ok(())
    }

    /// Lower `MirIntrinsic::Channel(op)` (currently `ReleaseStorage`).
    pub(crate) fn lower_channel_op(
        &mut self,
        op: &MirSermoOp,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirSermoOp::ReleaseStorage => {
                let [channel_op] = args else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let LoweredValue::Handle {
                    ptr: channel_ptr,
                    kind: HandleKind::Channel,
                } = self.lower_typed_operand(channel_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let import = self.imports.channel_release_storage();
                self.call_rt_import_void(&mut cursor.insts, import, &[channel_ptr]);
                Ok(())
            }
            _ => Err(refuse("runtime-call-channel", &self.name)),
        }
    }

    pub(crate) fn box_to_value(
        &mut self,
        val: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Value,
            } => Ok(ptr),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => {
                let imp = self.imports.value_text();
                Ok(self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Ascii,
            } => {
                let imp = self.imports.value_ascii();
                Ok(self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Bytes,
            } => {
                let imp = self.imports.value_bytes();
                Ok(self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Map,
            } => {
                let imp = self.imports.value_map();
                Ok(self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr))
            }
            LoweredValue::RuntimeArray { handle } => {
                let imp = self.imports.value_array();
                Ok(self.call_rt_import_val(insts, imp, &[handle], Ty::Ptr))
            }
            LoweredValue::Nil => {
                let imp = self.imports.value_nil();
                Ok(self.call_rt_import_val(insts, imp, &[], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) => match info.policy {
                ScalarPolicy::Bool => {
                    let imp = self.imports.value_i1();
                    Ok(self.call_rt_import_val(insts, imp, &[v], Ty::Ptr))
                }
                ScalarPolicy::Float => {
                    let v64 = self.widen_scalar(insts, v, info, Ty::F64);
                    let imp = self.imports.value_f64();
                    Ok(self.call_rt_import_val(insts, imp, &[v64], Ty::Ptr))
                }
                _ => {
                    if info.ty == Ty::I128 || (info.is_unsigned() && info.bit_width >= 64) {
                        return Err(refuse("runtime-call-convert", &self.name));
                    }
                    let v64 = self.widen_scalar(insts, v, info, Ty::I64);
                    let imp = self.imports.value_i64();
                    Ok(self.call_rt_import_val(insts, imp, &[v64], Ty::Ptr))
                }
            },
            _ => Err(refuse("runtime-call-convert", &self.name)),
        }
    }

    /// Handle non-scalar `MirIntrinsic::Convert` (identity, `Value` boxing/recovery, `Channel` materialization).
    pub(crate) fn try_lower_handle_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        if conv.recovery_block.is_some() || !conv.struct_defaults.is_empty() {
            return Ok(false);
        }
        let Some(arg) = args.first() else {
            return Ok(false);
        };
        let src_repr = classify_repr_with_channels(
            self.mir_ctx,
            conv.source_ty,
            &self.name,
            self.channel_handles,
        )?;
        let dst_repr = classify_repr_with_channels(
            self.mir_ctx,
            conv.target_ty,
            &self.name,
            self.channel_handles,
        )?;

        let is_handle_conv =
            matches!(src_repr, ValueRepr::Handle(_)) || matches!(dst_repr, ValueRepr::Handle(_));
        if !is_handle_conv {
            return Ok(false);
        }

        // 1. `Handle(Channel)` materialization (`channel ↦ void | string | value`).
        if matches!(src_repr, ValueRepr::Handle(HandleKind::Channel))
            && !matches!(dst_repr, ValueRepr::Handle(HandleKind::Channel))
            && conv.recovery.is_none()
        {
            let LoweredValue::Handle {
                ptr: channel_ptr,
                kind: HandleKind::Channel,
            } = self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let result = match dst_repr {
                ValueRepr::Void => {
                    let imp = self.imports.channel_materialize_value();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                    self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                    LoweredValue::Void
                }
                ValueRepr::Handle(HandleKind::Text) => {
                    let imp = self.imports.channel_materialize_text();
                    let ptr =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                    self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    }
                }
                ValueRepr::Handle(HandleKind::Value) => {
                    let imp = self.imports.channel_materialize_value();
                    let ptr =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                    self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Value,
                    }
                }
                ValueRepr::Scalar(info) => match info.policy {
                    ScalarPolicy::Bool => {
                        let mat = self.imports.channel_materialize_value();
                        let val_ptr = self.call_rt_import_val(
                            &mut cursor.insts,
                            mat,
                            &[channel_ptr],
                            Ty::Ptr,
                        );
                        self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                        let fb = self.emit_const(&mut cursor.insts, Constant::I8(0));
                        let get = self.imports.value_get_i1_or();
                        let v =
                            self.call_rt_import_val(&mut cursor.insts, get, &[val_ptr, fb], Ty::I8);
                        LoweredValue::Scalar(v, info)
                    }
                    ScalarPolicy::Float => {
                        let mat = self.imports.channel_materialize_value();
                        let val_ptr = self.call_rt_import_val(
                            &mut cursor.insts,
                            mat,
                            &[channel_ptr],
                            Ty::Ptr,
                        );
                        self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                        let fb = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                        let get = self.imports.value_get_f64_or();
                        let v64 = self.call_rt_import_val(
                            &mut cursor.insts,
                            get,
                            &[val_ptr, fb],
                            Ty::F64,
                        );
                        let f64_info = ScalarInfo {
                            ty: Ty::F64,
                            policy: ScalarPolicy::Float,
                            bit_width: 64,
                        };
                        let v = self.finish_scalar_to_dst(cursor, completed, v64, f64_info, info);
                        LoweredValue::Scalar(v, info)
                    }
                    _ => {
                        if info.ty == Ty::I128 || (info.is_unsigned() && info.bit_width >= 64) {
                            return Err(refuse("runtime-call-convert", &self.name));
                        }
                        let (low, high) = if info.is_unsigned() {
                            let max = match info.bit_width {
                                8 => i64::from(u8::MAX),
                                16 => i64::from(u16::MAX),
                                32 => i64::from(u32::MAX),
                                _ => return Err(refuse("runtime-call-convert", &self.name)),
                            };
                            (0i64, max)
                        } else {
                            match info.bit_width {
                                8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
                                16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
                                32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
                                64 => (i64::MIN, i64::MAX),
                                _ => return Err(refuse("runtime-call-convert", &self.name)),
                            }
                        };
                        let fb = self.emit_const(&mut cursor.insts, Constant::I64(0));
                        let lo_val = self.emit_const(&mut cursor.insts, Constant::I64(low));
                        let hi_val = self.emit_const(&mut cursor.insts, Constant::I64(high));
                        let mat = self.imports.channel_materialize_integer();
                        let v64 = self.call_rt_import_val(
                            &mut cursor.insts,
                            mat,
                            &[channel_ptr, fb, lo_val, hi_val],
                            Ty::I64,
                        );
                        self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                        let status_imp = self.imports.channel_integer_status();
                        let status = self.call_rt_import_val(
                            &mut cursor.insts,
                            status_imp,
                            &[channel_ptr],
                            Ty::I32,
                        );
                        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                        let bad = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
                        self.emit_conversion_status_trap_branch(cursor, completed, bad, status);
                        let v = if info.ty == Ty::I64 {
                            v64
                        } else {
                            let trunc = self.emit_convert(
                                &mut cursor.insts,
                                ConvertOp::Trunc,
                                v64,
                                info.ty,
                            );
                            self.canonicalize(&mut cursor.insts, trunc, info)
                        };
                        LoweredValue::Scalar(v, info)
                    }
                },
                _ => return Err(refuse("runtime-call-convert", &self.name)),
            };
            if let Some(dst_place) = destination {
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                self.write_resolved_place(dst, result, cursor, completed)?;
            }
            return Ok(true);
        }

        // 2. Boxing any supported value (including an already-boxed `Value`) into `Handle(Value)`.
        if matches!(dst_repr, ValueRepr::Handle(HandleKind::Value)) && conv.recovery.is_none() {
            let val = self.lower_typed_operand(arg, cursor, completed, None)?;
            let ptr = self.box_to_value(val, &mut cursor.insts)?;
            if let Some(dst_place) = destination {
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                self.write_resolved_place(
                    dst,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Value,
                    },
                    cursor,
                    completed,
                )?;
            }
            return Ok(true);
        }

        // 3. Identity handle conversion (`Text -> Text`, `Channel -> Channel`, etc.) without recovery.
        if src_repr == dst_repr && conv.recovery.is_none() {
            let val = self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?;
            let val = self.coerce_to_repr(val, &dst_repr, cursor, completed)?;
            if let Some(dst_place) = destination {
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                self.write_resolved_place(dst, val, cursor, completed)?;
                if matches!(dst_repr, ValueRepr::Handle(HandleKind::Channel))
                    && let Some(dst_slot) = crate::ChannelSlot::from_place(dst_place)
                {
                    if let Some(handler_id) = crate::ChannelSlot::from_operand(arg)
                        .and_then(|src_slot| self.channel_handlers.get(&src_slot).copied())
                    {
                        self.channel_handlers.insert(dst_slot, handler_id);
                    } else {
                        self.channel_handlers.remove(&dst_slot);
                    }
                }
            }
            return Ok(true);
        }

        // 4. `Handle(Value)` recovery extraction (`v ↦ T ⊥ fallback`).
        if matches!(src_repr, ValueRepr::Handle(HandleKind::Value))
            && let Some(recovery_op) = &conv.recovery
        {
            let LoweredValue::Handle {
                ptr: val_ptr,
                kind: HandleKind::Value,
            } = self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let fb = self.lower_typed_operand(recovery_op, cursor, completed, Some(&dst_repr))?;
            let out = match (&dst_repr, fb) {
                (
                    ValueRepr::Handle(HandleKind::Text),
                    LoweredValue::Handle {
                        ptr: fb_ptr,
                        kind: HandleKind::Text,
                    },
                ) => {
                    let imp = self.imports.value_get_text_or();
                    let ptr = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[val_ptr, fb_ptr],
                        Ty::Ptr,
                    );
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    }
                }
                (
                    ValueRepr::Handle(HandleKind::Map),
                    LoweredValue::Handle {
                        ptr: fb_ptr,
                        kind: HandleKind::Map,
                    },
                ) => {
                    let imp = self.imports.value_get_map_or();
                    let ptr = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[val_ptr, fb_ptr],
                        Ty::Ptr,
                    );
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Map,
                    }
                }
                (ValueRepr::Scalar(dst_info), LoweredValue::Scalar(fb_v, fb_info)) => {
                    match dst_info.policy {
                        ScalarPolicy::Bool => {
                            let imp = self.imports.value_get_i1_or();
                            let v = self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[val_ptr, fb_v],
                                Ty::I8,
                            );
                            LoweredValue::Scalar(v, *dst_info)
                        }
                        ScalarPolicy::Float => {
                            let fb64 = self.widen_scalar(&mut cursor.insts, fb_v, fb_info, Ty::F64);
                            let imp = self.imports.value_get_f64_or();
                            let v64 = self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[val_ptr, fb64],
                                Ty::F64,
                            );
                            let out_v = self.finish_scalar_to_dst(
                                cursor,
                                completed,
                                v64,
                                ScalarInfo {
                                    ty: Ty::F64,
                                    policy: ScalarPolicy::Float,
                                    bit_width: 64,
                                },
                                *dst_info,
                            );
                            LoweredValue::Scalar(out_v, *dst_info)
                        }
                        _ => {
                            if dst_info.ty == Ty::I128
                                || fb_info.ty == Ty::I128
                                || (dst_info.is_unsigned() && dst_info.bit_width >= 64)
                            {
                                return Err(refuse("runtime-call-convert", &self.name));
                            }
                            let fb64 = self.widen_scalar(&mut cursor.insts, fb_v, fb_info, Ty::I64);
                            let imp = self.imports.value_get_i64_or();
                            let v64 = self.call_rt_import_val(
                                &mut cursor.insts,
                                imp,
                                &[val_ptr, fb64],
                                Ty::I64,
                            );
                            let out_v = self.finish_scalar_to_dst(
                                cursor,
                                completed,
                                v64,
                                ScalarInfo {
                                    ty: Ty::I64,
                                    policy: ScalarPolicy::TrappingSigned,
                                    bit_width: 64,
                                },
                                *dst_info,
                            );
                            LoweredValue::Scalar(out_v, *dst_info)
                        }
                    }
                }
                _ => return Err(refuse("runtime-call-convert", &self.name)),
            };
            if let Some(dst_place) = destination {
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                self.write_resolved_place(dst, out, cursor, completed)?;
            }
            return Ok(true);
        }

        Ok(false)
    }

    /// Lower `MirAggregateKind::Map` into an opaque `Handle(Map)` via `SYMBOL_MAP_NEW` / `SYMBOL_MAP_PUT`.
    pub(crate) fn lower_map_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(peeled) = peel_aliases(self.mir_ctx, aggregate.ty.semantic_id()) else {
            return Err(refuse("recursive-type-alias", &self.name));
        };
        let (key_ty, val_ty, is_ledger) = match self.types.get(peeled) {
            Type::Map(k, v) => (*k, *v, false),
            Type::Ledger(k, v) => (*k, *v, true),
            _ => return Err(refuse("aggregate-construct-kind-mismatch", &self.name)),
        };
        let key_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(key_ty),
            &self.name,
            self.channel_handles,
        )?;
        let val_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(val_ty),
            &self.name,
            self.channel_handles,
        )?;
        let k_kind = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(repr_abi_value_kind(&key_repr)).unwrap_or(0)),
        );
        let v_kind = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(repr_abi_value_kind(&val_repr)).unwrap_or(0)),
        );
        let new_imp = if is_ledger {
            self.imports.ledger_new()
        } else {
            self.imports.map_new()
        };
        let mut handle =
            self.call_rt_import_val(&mut cursor.insts, new_imp, &[k_kind, v_kind], Ty::Ptr);

        match &aggregate.fields {
            MirAggregateFields::Keyed(entries) => {
                for entry in entries {
                    let k_val =
                        self.lower_typed_operand(&entry.key, cursor, completed, Some(&key_repr))?;
                    let v_val =
                        self.lower_typed_operand(&entry.value, cursor, completed, Some(&val_repr))?;
                    let k_i64 = self.encode_handle_or_scalar_i64(k_val, &mut cursor.insts)?;
                    let v_i64 =
                        self.encode_array_elem_value(v_val, &val_repr, cursor, completed)?;
                    let put_imp = self.imports.map_put();
                    handle = self.call_rt_import_val(
                        &mut cursor.insts,
                        put_imp,
                        &[handle, k_i64, v_i64],
                        Ty::Ptr,
                    );
                }
            }
            MirAggregateFields::Ordered(items) if items.is_empty() => {}
            MirAggregateFields::Named(items) if items.is_empty() => {}
            _ => return Err(refuse("aggregate-construct-kind-mismatch", &self.name)),
        }

        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr: handle,
                kind: if is_ledger {
                    HandleKind::Ledger
                } else {
                    HandleKind::Map
                },
            },
            cursor,
            completed,
        )
    }

    pub(crate) fn encode_handle_or_scalar_i64(
        &mut self,
        val: LoweredValue,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Handle { ptr, .. } | LoweredValue::RuntimeArray { handle: ptr } => {
                let out = self.alloc_val();
                insts.push(Inst {
                    results: vec![(out, Ty::I64)],
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src: ptr,
                        dst: Ty::I64,
                    },
                });
                Ok(out)
            }
            LoweredValue::Scalar(v, info) => {
                if info.ty == Ty::I128 {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                Ok(self.encode_runtime_elem(insts, v, info))
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    /// Map a peeled target `TypeId` to a `VALOR_CLASS_*` selector for `SYMBOL_VALOR_IS`.
    pub(crate) fn value_class_for_type(&self, raw_ty: TypeId) -> Option<u32> {
        let peeled = peel_aliases(self.mir_ctx, raw_ty)?;
        match self.types.get(peeled) {
            Type::Primitive(Primitive::None) => Some(VALOR_CLASS_NIHIL),
            Type::Primitive(Primitive::Bool) => Some(VALOR_CLASS_BIVALENS),
            Type::Primitive(Primitive::Int)
            | Type::SizedNumeric(Primitive::Int, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_) => Some(VALOR_CLASS_NUMERUS),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                Some(VALOR_CLASS_FRACTUS)
            }
            Type::Primitive(Primitive::String | Primitive::Ascii) => Some(VALOR_CLASS_TEXTUS),
            Type::Primitive(Primitive::Bytes) => Some(VALOR_CLASS_OCTETI),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => {
                Some(VALOR_CLASS_LISTA)
            }
            Type::Map(_, _) | Type::Ledger(_, _) => Some(VALOR_CLASS_TABULA),
            Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
                Some(VALOR_CLASS_INSTANS)
            }
            Type::Struct(_) | Type::Record(_) => Some(VALOR_CLASS_GENUS),
            Type::Applied(..) => {
                let base = peel_applied_nominal(self.mir_ctx, peeled);
                matches!(self.types.get(base), Type::Struct(_)).then_some(VALOR_CLASS_GENUS)
            }
            _ => None,
        }
    }

    /// Emit `SYMBOL_VALOR_IS(val_ptr, class_code, 0)` for a dynamic `Handle(Value)` type check.
    pub(crate) fn emit_value_type_check(
        &mut self,
        val_ptr: ValId,
        target_ty: TypeId,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        let Some(class_code) = self.value_class_for_type(target_ty) else {
            return Err(refuse("runtime-call-type-check", &self.name));
        };
        let cls = self.emit_const(insts, Constant::I32(i32::try_from(class_code).unwrap_or(0)));
        let zero = self.emit_const(insts, Constant::I32(0));
        let imp = self.imports.value_is();
        Ok(self.call_rt_import_val(insts, imp, &[val_ptr, cls, zero], Ty::I8))
    }
}

#[cfg(test)]
#[path = "runtime_test.rs"]
mod tests;
