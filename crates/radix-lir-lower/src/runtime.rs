//! Program entry-point discovery, read-only static `DataObject` materialization,
//! and neutral `faber-rt-v1` `Diagnostic` / `Panic` / `Abort` lowering.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, classify_repr_with_channels,
    peel_aliases, repr_abi_value_kind,
};
use crate::{
    BlockCursor, FnLowerer, FnSigInfo, LowerError, ScalarInfo, ScalarPolicy, func_name, refuse,
};
use radix_abi::{
    TRAP_KIND_ABORT, VALOR_CLASS_BIVALENS, VALOR_CLASS_FRACTUS, VALOR_CLASS_GENUS,
    VALOR_CLASS_INSTANS, VALOR_CLASS_LISTA, VALOR_CLASS_NIHIL, VALOR_CLASS_NUMERUS,
    VALOR_CLASS_OCTETI, VALOR_CLASS_TABULA, VALOR_CLASS_TEXTUS,
};
use radix_lexer::{
    Interner, Symbol, ascii_literal::decode_ascii_literal, string_literal::decode_textus_literal,
};
use radix_lir::{
    Block, BlockHint, CmpOp, Constant, ConvertOp, DataId, Entry, EntryKind, ImportId, Inst,
    MemFlags, Op, Term, TrapKind, Ty, ValId,
};
use radix_mir::visit::{MirVisitor, walk_callee, walk_operand, walk_program, walk_value};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirBinOp, MirCallee, MirCollectionOp, MirConstant,
    MirConversion, MirFunction, MirFunctionId, MirOperand, MirPlace, MirProgram, MirSermoOp,
    MirType, MirValue, MirValueKind,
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

    /// Lower `MirIntrinsic::Panic` and `MirIntrinsic::Abort` by reporting the text message
    /// through `__faber_rt_v1_trap([arena: ptr], message: ptr, TRAP_KIND_ABORT)` and
    /// trapping `TrapKind::ProgramLogic`.
    pub(crate) fn lower_panic(
        &mut self,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(refuse("runtime-call-panic", &self.name));
        };
        // The generic formatter's nil and bit spellings do not match panic's
        // value display. Refuse them rather than emit a misleading message.
        let repr = self.peek_operand_repr(arg, &cursor.block_vals);
        if matches!(repr, Some(ValueRepr::Nil))
            || matches!(repr, Some(ValueRepr::Scalar(info)) if info.policy == ScalarPolicy::Bits)
        {
            return Err(refuse("runtime-call-panic-format", &self.name));
        }
        let ptr = match self.lower_typed_operand(arg, cursor, completed, None)? {
            LoweredValue::Physical { addr, layout, .. } => {
                self.render_physical_panic_text(addr, &layout, cursor, completed)?
            }
            val => self
                .render_lowered_value_to_text(val, cursor)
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
                })?,
        };
        let import = self.imports.trap();
        let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(TRAP_KIND_ABORT));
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

    /// Lower `==` / `!=` on `Handle(Text)` and `Handle(Ascii)` via `faber-rt-v1`.
    pub(crate) fn try_lower_handle_eq(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<(ValId, ScalarInfo)>, LowerError> {
        if !matches!(op, MirBinOp::Eq | MirBinOp::NotEq) {
            return Ok(None);
        }
        let kind = match (
            self.peek_operand_repr(lhs_op, &cursor.block_vals),
            self.peek_operand_repr(rhs_op, &cursor.block_vals),
        ) {
            (Some(ValueRepr::Handle(k)), _) | (_, Some(ValueRepr::Handle(k)))
                if matches!(k, HandleKind::Text | HandleKind::Ascii) =>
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
        let import = match (kind, op) {
            (HandleKind::Text, MirBinOp::Eq) => self.imports.text_eq(),
            (HandleKind::Text, MirBinOp::NotEq) => self.imports.text_ne(),
            (HandleKind::Ascii, MirBinOp::Eq) => self.imports.ascii_eq(),
            (HandleKind::Ascii, MirBinOp::NotEq) => self.imports.ascii_ne(),
            _ => return Ok(None),
        };
        let out = self.call_rt_import_val(&mut cursor.insts, import, &[lp, rp], Ty::I8);
        Ok(Some((out, dst_info)))
    }

    fn render_operand_to_text(
        &mut self,
        arg: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        self.render_lowered_value_to_text(val, cursor)
    }

    fn render_lowered_value_to_text(
        &mut self,
        val: LoweredValue,
        cursor: &mut BlockCursor,
    ) -> Result<ValId, LowerError> {
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => Ok(ptr),
            LoweredValue::Nil => {
                let data_id = self.data.intern_text("null");
                Ok(self.emit_data_addr(&mut cursor.insts, data_id))
            }
            LoweredValue::Scalar(v, info) => match info.policy {
                ScalarPolicy::Bool => {
                    let import = self.imports.text_i1();
                    Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v], Ty::Ptr))
                }
                ScalarPolicy::Float => {
                    let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
                    let import = self.imports.text_f64();
                    Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v64], Ty::Ptr))
                }
                _ => {
                    if info.ty == Ty::I128 || (info.is_unsigned() && info.bit_width >= 64) {
                        return Err(refuse("runtime-call-format", &self.name));
                    }
                    let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::I64);
                    let import = self.imports.text_i64();
                    Ok(self.call_rt_import_val(&mut cursor.insts, import, &[v64], Ty::Ptr))
                }
            },
            _ => Err(refuse("runtime-call-format", &self.name)),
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

    /// Lower `MirIntrinsic::FormatValue` when no custom format spec is present.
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
        if !raw_spec.is_empty() && !decoded_spec.is_empty() {
            return Err(refuse("runtime-call-format", &self.name));
        }
        let [arg] = args else {
            return Err(refuse("runtime-call-format", &self.name));
        };
        let ptr = self.render_operand_to_text(arg, cursor, completed)?;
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
        let import = self.imports.channel_open();
        let handle = self.call_rt_import_val(&mut cursor.insts, import, &[route_ptr], Ty::Ptr);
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
        let LoweredValue::Handle {
            ptr: channel_ptr,
            kind: HandleKind::Channel,
        } = self.lower_typed_operand(channel_op, cursor, completed, None)?
        else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let payload = self.lower_typed_operand(payload_op, cursor, completed, None)?;
        let value_ptr = self.box_to_value(payload, &mut cursor.insts)?;
        let import = self.imports.channel_set_opener();
        self.call_rt_import_void(&mut cursor.insts, import, &[channel_ptr, value_ptr]);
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
                    LoweredValue::Void
                }
                ValueRepr::Handle(HandleKind::Text) => {
                    let imp = self.imports.channel_materialize_text();
                    let ptr =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    }
                }
                ValueRepr::Handle(HandleKind::Value) => {
                    let imp = self.imports.channel_materialize_value();
                    let ptr =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Value,
                    }
                }
                ValueRepr::Scalar(info) => {
                    let mat = self.imports.channel_materialize_value();
                    let val_ptr =
                        self.call_rt_import_val(&mut cursor.insts, mat, &[channel_ptr], Ty::Ptr);
                    match info.policy {
                        ScalarPolicy::Bool => {
                            let fb = self.emit_const(&mut cursor.insts, Constant::I8(0));
                            let get = self.imports.value_get_i1_or();
                            let v = self.call_rt_import_val(
                                &mut cursor.insts,
                                get,
                                &[val_ptr, fb],
                                Ty::I8,
                            );
                            LoweredValue::Scalar(v, info)
                        }
                        ScalarPolicy::Float => {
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
                            let v =
                                self.finish_scalar_to_dst(cursor, completed, v64, f64_info, info);
                            LoweredValue::Scalar(v, info)
                        }
                        _ => {
                            if info.ty == Ty::I128 || (info.is_unsigned() && info.bit_width >= 64) {
                                return Err(refuse("runtime-call-convert", &self.name));
                            }
                            let fb = self.emit_const(&mut cursor.insts, Constant::I64(0));
                            let get = self.imports.value_get_i64_or();
                            let v64 = self.call_rt_import_val(
                                &mut cursor.insts,
                                get,
                                &[val_ptr, fb],
                                Ty::I64,
                            );
                            let i64_info = ScalarInfo {
                                ty: Ty::I64,
                                policy: ScalarPolicy::TrappingSigned,
                                bit_width: 64,
                            };
                            let v =
                                self.finish_scalar_to_dst(cursor, completed, v64, i64_info, info);
                            LoweredValue::Scalar(v, info)
                        }
                    }
                }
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
        let Type::Map(key_ty, val_ty) = self.types.get(peeled) else {
            return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
        };
        let key_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(*key_ty),
            &self.name,
            self.channel_handles,
        )?;
        let val_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(*val_ty),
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
        let new_imp = self.imports.map_new();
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
                    let v_i64 = self.encode_handle_or_scalar_i64(v_val, &mut cursor.insts)?;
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
                kind: HandleKind::Map,
            },
            cursor,
            completed,
        )
    }

    fn encode_handle_or_scalar_i64(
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

    fn decode_handle_or_scalar_i64(
        &mut self,
        raw_i64: ValId,
        dst_repr: &ValueRepr,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        match dst_repr {
            ValueRepr::Handle(kind) => {
                let ptr = self.alloc_val();
                insts.push(Inst {
                    results: vec![(ptr, Ty::Ptr)],
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src: raw_i64,
                        dst: Ty::Ptr,
                    },
                });
                Ok(LoweredValue::Handle { ptr, kind: *kind })
            }
            ValueRepr::RuntimeArray(_) => {
                let handle = self.alloc_val();
                insts.push(Inst {
                    results: vec![(handle, Ty::Ptr)],
                    op: Op::Convert {
                        op: ConvertOp::Bitcast,
                        src: raw_i64,
                        dst: Ty::Ptr,
                    },
                });
                Ok(LoweredValue::RuntimeArray { handle })
            }
            ValueRepr::Scalar(info) => {
                if info.ty == Ty::I128 {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let v = self.decode_runtime_elem(insts, raw_i64, *info);
                Ok(LoweredValue::Scalar(v, *info))
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    /// Lower `MirIntrinsic::Collection(op)` for `Map` lookup (`Index`) and `RuntimeArray` `Length`/`Append`.
    pub(crate) fn lower_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::Index => {
                let [coll_op, key_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let coll = self.lower_typed_operand(coll_op, cursor, completed, None)?;
                let LoweredValue::Handle {
                    ptr: map_ptr,
                    kind: HandleKind::Map,
                } = coll
                else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let key = self.lower_typed_operand(key_op, cursor, completed, None)?;
                let key_i64 = self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?;
                let get_imp = self.imports.map_get();
                let raw_val = self.call_rt_import_val(
                    &mut cursor.insts,
                    get_imp,
                    &[map_ptr, key_i64],
                    Ty::I64,
                );
                if let Some(dst_place) = destination {
                    let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                    let dst_repr = match &dst {
                        ResolvedPlace::Scalar { info, .. } => ValueRepr::Scalar(*info),
                        ResolvedPlace::HandleSlot { kind, .. } => ValueRepr::Handle(*kind),
                        ResolvedPlace::RuntimeArraySlot { info, .. } => {
                            ValueRepr::RuntimeArray(*info)
                        }
                        _ => classify_repr_with_channels(
                            self.mir_ctx,
                            return_ty,
                            &self.name,
                            self.channel_handles,
                        )?,
                    };
                    let decoded =
                        self.decode_handle_or_scalar_i64(raw_val, &dst_repr, &mut cursor.insts)?;
                    self.write_resolved_place(dst, decoded, cursor, completed)?;
                }
                Ok(())
            }
            MirCollectionOp::Length => {
                let [coll_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let coll = self.lower_typed_operand(coll_op, cursor, completed, None)?;
                let LoweredValue::RuntimeArray { handle } = coll else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let len_imp = self.imports.array_length();
                let len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[handle], Ty::I64);
                if let Some(dst_place) = destination {
                    let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                    self.write_resolved_place(
                        dst,
                        LoweredValue::Scalar(
                            len,
                            ScalarInfo {
                                ty: Ty::I64,
                                policy: ScalarPolicy::TrappingSigned,
                                bit_width: 64,
                            },
                        ),
                        cursor,
                        completed,
                    )?;
                }
                Ok(())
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
