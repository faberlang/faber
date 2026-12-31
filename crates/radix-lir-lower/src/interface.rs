//! Interface / intersection classification, `valor` integer tag checks,
//! `IoFault` panic payload formatting, and typed `BoxedStruct` / nested list
//! boxing into `valor` (`HandleKind::Value`).

use crate::aggregate::LoweredValue;
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, UnionMemberLayout, ValueRepr,
    classify_repr_with_channels, peel_aliases, peel_applied_nominal,
};
use crate::runtime::DisplayCtx;
use crate::{BlockCursor, FnLowerer, LowerError, refuse};
use radix_abi::{VALOR_CLASS_GENUS, VALOR_CLASS_NUMERUS, VALUE_KIND_TEXT, VALUE_KIND_VALOR};
use radix_hir::DefId;
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, MemFlags, Op, Term, Ty, ValId,
};
use radix_mir_core::{MirOperand, MirType, MirValidationContext};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::collections::HashSet;

const MAX_VALOR_BOX_DEPTH: u8 = 8;

/// Find a canonical `TypeId` for a nominal `Type::Struct(def)` in `types`.
pub(crate) fn struct_type_id(types: &TypeTable, def: DefId) -> Option<TypeId> {
    let count = types.type_count();
    for raw in 0..count {
        let Ok(idx) = u32::try_from(raw) else {
            break;
        };
        let id = TypeId(idx);
        if matches!(types.get(id), Type::Struct(d) if *d == def) {
            return Some(id);
        }
    }
    None
}

/// Return all structs registered as implementing `contract`, sorted by `DefId`.
pub(crate) fn collect_interface_implementors(
    ctx: &MirValidationContext<'_>,
    contract: DefId,
) -> Vec<DefId> {
    let mut defs: Vec<DefId> = ctx
        .struct_contracts
        .iter()
        .filter_map(|(&struct_def, contracts)| contracts.contains(&contract).then_some(struct_def))
        .collect();
    defs.sort_by_key(|d| d.0);
    defs.dedup();
    defs
}

/// Intersect the concrete struct implementor sets satisfying every member of an
/// intersection type. Returns `Ok(None)` if an unresolved `Type::Param` appears.
pub(crate) fn collect_intersection_implementors(
    ctx: &MirValidationContext<'_>,
    members: &[TypeId],
    context: &str,
) -> Result<Option<Vec<DefId>>, LowerError> {
    let types = ctx.types.as_table();
    let mut allowed: Option<HashSet<DefId>> = None;
    for &raw_member in members {
        let Some(peeled) = peel_aliases(ctx, raw_member) else {
            return Err(refuse("recursive-type-alias", context));
        };
        let member_set: HashSet<DefId> = match types.get(peeled) {
            Type::Interface(contract) => collect_interface_implementors(ctx, *contract)
                .into_iter()
                .collect(),
            Type::Struct(def) => std::iter::once(*def).collect(),
            Type::Intersection(nested) => {
                let Some(inner) = collect_intersection_implementors(ctx, nested, context)? else {
                    return Ok(None);
                };
                inner.into_iter().collect()
            }
            Type::Applied(base, _) => {
                let Some(base_id) = peel_aliases(ctx, *base) else {
                    return Err(refuse("recursive-type-alias", context));
                };
                match types.get(base_id) {
                    Type::Interface(contract) => collect_interface_implementors(ctx, *contract)
                        .into_iter()
                        .collect(),
                    Type::Struct(def) => std::iter::once(*def).collect(),
                    _ => return Err(refuse("non-scalar-type", context)),
                }
            }
            Type::Param(_) => return Ok(None),
            _ => return Err(refuse("non-scalar-type", context)),
        };
        allowed = Some(match allowed {
            None => member_set,
            Some(prev) => prev.intersection(&member_set).copied().collect(),
        });
    }
    let mut defs: Vec<DefId> = allowed.unwrap_or_default().into_iter().collect();
    defs.sort_by_key(|d| d.0);
    Ok(Some(defs))
}

fn build_interface_union(
    ctx: &MirValidationContext<'_>,
    implementors: &[DefId],
    placeholder: DefId,
    context: &str,
) -> Result<ValueRepr, LowerError> {
    match implementors {
        [] => Ok(ValueRepr::Handle(HandleKind::BoxedStruct(placeholder))),
        [single] => Ok(ValueRepr::Handle(HandleKind::BoxedStruct(*single))),
        many => {
            if i32::try_from(many.len()).is_err() {
                return Err(refuse("aggregate-layout-overflow", context));
            }
            let types = ctx.types.as_table();
            let mut members = Vec::with_capacity(many.len());
            for (idx, &def) in many.iter().enumerate() {
                let tag =
                    i32::try_from(idx).map_err(|_| refuse("aggregate-layout-overflow", context))?;
                members.push(UnionMemberLayout {
                    ty: struct_type_id(types, def),
                    tag,
                    repr: ValueRepr::Handle(HandleKind::BoxedStruct(def)),
                });
            }
            // Every member is a `BoxedStruct` pointer (size 8, align 8), so the tagged
            // union layout is always `{ tag: i32 @ 0, ptr: Ptr @ 8 }` (16 bytes, align 8).
            Ok(ValueRepr::Physical(PhysicalLayout {
                size: 16,
                align: 8,
                kind: AggregateLayoutKind::Union {
                    payload_offset: 8,
                    members,
                },
            }))
        }
    }
}

/// Classify `Type::Interface(contract)` (or applied interface) into its single
/// `BoxedStruct` or tagged union of implementing `BoxedStruct` handles.
pub(crate) fn classify_interface(
    ctx: &MirValidationContext<'_>,
    contract: DefId,
    context: &str,
) -> Result<ValueRepr, LowerError> {
    let implementors = collect_interface_implementors(ctx, contract);
    build_interface_union(ctx, &implementors, contract, context)
}

/// Classify `Type::Intersection(members)` into its single `BoxedStruct` or tagged
/// union of structs implementing all member contracts.
pub(crate) fn classify_intersection(
    ctx: &MirValidationContext<'_>,
    members: &[TypeId],
    context: &str,
) -> Result<ValueRepr, LowerError> {
    let Some(implementors) = collect_intersection_implementors(ctx, members, context)? else {
        return Err(refuse("non-scalar-type", context));
    };
    let placeholder = implementors.first().copied().unwrap_or(DefId(0));
    build_interface_union(ctx, &implementors, placeholder, context)
}

/// Expand an interface (including applied interfaces) or `Type::Intersection` into concrete implementor `DefId`s
/// for `adt.rs::collect_target_atoms_rec`.
pub(crate) fn expand_interface_target_defs(
    ctx: &MirValidationContext<'_>,
    peeled: TypeId,
    context: &str,
) -> Option<Result<Vec<DefId>, LowerError>> {
    match ctx.types.as_table().get(peeled) {
        Type::Interface(contract) => Some(Ok(collect_interface_implementors(ctx, *contract))),
        Type::Intersection(members) => Some(
            collect_intersection_implementors(ctx, members, context).map(Option::unwrap_or_default),
        ),
        Type::Applied(..) => match ctx.types.as_table().get(peel_applied_nominal(ctx, peeled)) {
            Type::Interface(contract) => Some(Ok(collect_interface_implementors(ctx, *contract))),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `peeled` denotes a fixed-width integer type whose `valor is T` check
/// must succeed only when the boxed integer fits inside `i64` (never `TAG_INF`
/// or `u64 > i64::MAX`), matching `inf-est` and CLIF `value_member_tests`.
fn is_fixed_width_int_type(ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => true,
        Type::SizedNumeric(Primitive::Int, width) => {
            *width != NumericWidth::Inf && !width.is_decimal()
        }
        _ => false,
    }
}

impl FnLowerer<'_> {
    /// Emit a dynamic `valor` type check matching CLIF `value_member_tests`:
    /// - Fixed-width integers (`int`, `int<w>`, `u64`, etc.) test whether the
    ///   boxed value extracts cleanly via `valor_get_i64_or` (probed with two
    ///   distinct fallbacks `0` and `1`), which is true iff `TAG_INT` or
    ///   `TAG_U64` with `bits >= 0` (`<= i64::MAX`).
    /// - `inf` uses `VALOR_CLASS_NUMERUS`, which holds for every integer tag
    ///   including `TAG_INF` and `TAG_U64 > i64::MAX`.
    /// - All other types delegate to `value_class_for_type` + `valor_is`.
    pub(crate) fn emit_value_type_check_impl(
        &mut self,
        val_ptr: ValId,
        target_ty: TypeId,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        let Some(peeled) = peel_aliases(self.mir_ctx, target_ty) else {
            return Err(refuse("runtime-call-type-check", &self.name));
        };
        if is_fixed_width_int_type(self.types.get(peeled)) {
            let imp = self.imports.value_get_i64_or();
            let fb0 = self.emit_const(insts, Constant::I64(0));
            let fb1 = self.emit_const(insts, Constant::I64(1));
            let r0 = self.call_rt_import_val(insts, imp, &[val_ptr, fb0], Ty::I64);
            let r1 = self.call_rt_import_val(insts, imp, &[val_ptr, fb1], Ty::I64);
            return Ok(self.emit_cmp(insts, CmpOp::Eq, r0, r1));
        }
        let struct_def = match self.types.get(peeled) {
            Type::Struct(def) => Some(*def),
            Type::Applied(..) => match self.types.get(peel_applied_nominal(self.mir_ctx, peeled)) {
                Type::Struct(def) => Some(*def),
                _ => None,
            },
            _ => None,
        };
        if let Some(def) = struct_def
            && let Some(struct_name) = self.mir_ctx.display_names.get(&def).cloned()
        {
            let cls = self.emit_const(
                insts,
                Constant::I32(i32::try_from(VALOR_CLASS_GENUS).unwrap_or(0)),
            );
            let zero = self.emit_const(insts, Constant::I32(0));
            let is_imp = self.imports.value_is();
            let is_genus = self.call_rt_import_val(insts, is_imp, &[val_ptr, cls, zero], Ty::I8);
            let name_id = self.data.intern_text(&struct_name);
            let name_ptr = self.emit_data_addr(insts, name_id);
            let named_imp = self.imports.valor_is_genus_or_map();
            let is_named = self.call_rt_import_val(insts, named_imp, &[val_ptr, name_ptr], Ty::I8);
            return Ok(self.emit_bit(insts, BitOp::And, Ty::I8, is_genus, is_named));
        }
        let class_code = if matches!(
            self.types.get(peeled),
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
        ) {
            VALOR_CLASS_NUMERUS
        } else {
            let Some(code) = self.value_class_for_type(target_ty) else {
                return Err(refuse("runtime-call-type-check", &self.name));
            };
            code
        };
        let cls = self.emit_const(insts, Constant::I32(i32::try_from(class_code).unwrap_or(0)));
        let zero = self.emit_const(insts, Constant::I32(0));
        let imp = self.imports.value_is();
        Ok(self.call_rt_import_val(insts, imp, &[val_ptr, cls, zero], Ty::I8))
    }

    /// Return `true` when `layout` is an `Enum` with at least one registered
    /// `IoFault.*` variant carrying payload fields.
    pub(crate) fn is_io_fault_with_payload(&self, layout: &PhysicalLayout) -> bool {
        let AggregateLayoutKind::Enum { variants, .. } = &layout.kind else {
            return false;
        };
        variants.iter().any(|v| {
            !v.fields.is_empty()
                && self
                    .mir_ctx
                    .display_names
                    .get(&v.def)
                    .and_then(|qname| qname.split_once('.'))
                    .is_some_and(|(family, variant)| {
                        family == "IoFault"
                            && radix_runtime_contract::fault_codes::fault_code(family, variant)
                                .is_some()
                    })
        })
    }

    /// Render an unhandled `IoFault` enum panic message including variant payload fields,
    /// matching CLIF `record_reason_with` (`"<ERRnnn> IoFault.<Variant> { field = ... }"`).
    pub(crate) fn render_io_fault_enum_panic_text(
        &mut self,
        addr: ValId,
        def: DefId,
        variants: &[crate::layout::VariantLayout],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let fallback = self
            .mir_ctx
            .display_names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| "enum".to_owned());
        if variants.is_empty() {
            let id = self.data.intern_text(&fallback);
            return Ok(self.emit_data_addr(&mut cursor.insts, id));
        }
        let tag_val = self.load_i32_tag(&mut cursor.insts, addr, 0);
        let saved_vals = cursor.block_vals.clone();
        let entry_pos = completed.len();
        let entry_bb = cursor.cur_bb_id;
        let entry_params = std::mem::take(&mut cursor.cur_bb_params);
        let entry_insts = std::mem::take(&mut cursor.insts);
        let merge_bb = self.alloc_block();
        let merge_res = self.alloc_val();
        let mut cases = Vec::with_capacity(variants.len());
        let mut seen_tags = std::collections::HashSet::with_capacity(variants.len());
        // Single-text-field variants (all 15 `IoFault` variants carry `string path` at +8)
        // share one tail block per field offset so `text_debug` and `text_concat` are emitted once.
        let mut text_tails: std::collections::BTreeMap<u32, radix_lir::BlockId> =
            std::collections::BTreeMap::new();
        for v in variants {
            if !seen_tags.insert(v.tag) {
                continue;
            }
            let arm_bb = self.alloc_block();
            cases.push(radix_lir::SwitchCase {
                value: i64::from(v.tag),
                target: arm_bb,
                args: vec![],
            });
            let name = self
                .mir_ctx
                .display_names
                .get(&v.def)
                .cloned()
                .unwrap_or_else(|| fallback.clone());
            let label = if let Some((family, variant)) = name.split_once('.')
                && family == "IoFault"
                && let Some(code) = radix_runtime_contract::fault_codes::fault_code(family, variant)
            {
                format!("{code} {name}")
            } else {
                name
            };
            if let [field] = v.fields.as_slice()
                && matches!(field.repr, ValueRepr::Handle(HandleKind::Text))
                && let Some(interner) = self.interner
            {
                let tail_bb = *text_tails
                    .entry(field.offset)
                    .or_insert_with(|| self.alloc_block());
                let field_name = interner.resolve(field.name);
                let prefix = format!("{label} {{ {field_name} = ");
                let mut arm_insts = Vec::with_capacity(1);
                let prefix_id = self.data.intern_text(&prefix);
                let prefix_ptr = self.emit_data_addr(&mut arm_insts, prefix_id);
                completed.push(Block {
                    id: arm_bb,
                    hint: BlockHint::Cold,
                    params: vec![],
                    insts: arm_insts,
                    term: Term::Jump {
                        target: tail_bb,
                        args: vec![prefix_ptr],
                    },
                });
            } else if v.fields.is_empty() {
                let mut arm_insts = Vec::with_capacity(1);
                let id = self.data.intern_text(&label);
                let hit_ptr = self.emit_data_addr(&mut arm_insts, id);
                completed.push(Block {
                    id: arm_bb,
                    hint: BlockHint::Cold,
                    params: vec![],
                    insts: arm_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![hit_ptr],
                    },
                });
            } else {
                cursor.cur_bb_id = arm_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                cursor.block_vals = saved_vals.clone();
                let hit_ptr = self.render_named_fields(
                    addr,
                    Some(&label),
                    true,
                    Some(v.def),
                    None,
                    &v.fields,
                    DisplayCtx {
                        in_collection: false,
                        dynamic: false,
                    },
                    cursor,
                    completed,
                )?;
                let hit_insts = std::mem::take(&mut cursor.insts);
                let hit_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Cold,
                    params: hit_params,
                    insts: hit_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![hit_ptr],
                    },
                });
            }
        }
        if !text_tails.is_empty() {
            let close_id = self.data.intern_text(" }");
            let dbg_imp = self.imports.text_debug();
            for (offset, tail_bb) in text_tails {
                let prefix_val = self.alloc_val();
                let mut tail_insts = Vec::new();
                let field_addr = self.emit_ptr_offset(&mut tail_insts, addr, offset);
                let text_ptr = self.emit_load_at(&mut tail_insts, field_addr, 0, Ty::Ptr);
                let debug_txt =
                    self.call_rt_import_val(&mut tail_insts, dbg_imp, &[text_ptr], Ty::Ptr);
                let with_path = self.text_concat_val(&mut tail_insts, prefix_val, debug_txt);
                let close_ptr = self.emit_data_addr(&mut tail_insts, close_id);
                let msg = self.text_concat_val(&mut tail_insts, with_path, close_ptr);
                completed.push(Block {
                    id: tail_bb,
                    hint: BlockHint::Cold,
                    params: vec![(prefix_val, Ty::Ptr)],
                    insts: tail_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![msg],
                    },
                });
            }
        }
        let default_bb = self.alloc_block();
        let mut default_insts = Vec::with_capacity(1);
        let fb_id = self.data.intern_text(&fallback);
        let fb_ptr = self.emit_data_addr(&mut default_insts, fb_id);
        completed.push(Block {
            id: default_bb,
            hint: BlockHint::Cold,
            params: vec![],
            insts: default_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![fb_ptr],
            },
        });
        completed.insert(
            entry_pos,
            Block {
                id: entry_bb,
                hint: BlockHint::Normal,
                params: entry_params,
                insts: entry_insts,
                term: Term::Switch {
                    val: tag_val,
                    cases,
                    default_bb,
                    default_args: vec![],
                },
            },
        );
        cursor.cur_bb_id = merge_bb;
        cursor.cur_bb_params = vec![(merge_res, Ty::Ptr)];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals;
        Ok(merge_res)
    }

    /// Emit the body of a cached panic-formatting helper for a physical `Enum` or `Union`.
    pub(crate) fn render_physical_panic_text_body(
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
                if self.is_io_fault_with_payload(layout) {
                    return self
                        .render_io_fault_enum_panic_text(addr, *def, variants, cursor, completed);
                }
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
                        let label = if let Some((family, variant)) = name.split_once('.')
                            && family == "IoFault"
                            && let Some(code) =
                                radix_runtime_contract::fault_codes::fault_code(family, variant)
                        {
                            format!("{code} {name}")
                        } else {
                            name
                        };
                        (v.tag, label)
                    })
                    .collect();
                Ok(self.render_tagged_names(addr, entries, fallback, cursor, completed))
            }
            _ => Err(refuse("runtime-call-panic-format", &self.name)),
        }
    }

    /// Return `true` when `arg` has a floating-point semantic type (so an empty
    /// format spec `¶ ""` renders `±∞` via Unicode infinity symbols instead of
    /// `±inf`, while keeping `text_f32`/`text_f64` for finite values).
    pub(crate) fn is_float_operand_for_format(&self, arg: &MirOperand) -> bool {
        let Some(ty) = self.operand_type_id(arg) else {
            return false;
        };
        let Some(peeled) = peel_aliases(self.mir_ctx, ty) else {
            return false;
        };
        matches!(
            self.types.get(peeled),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::RangedFloat { .. }
        )
    }

    /// Format a float with an empty `¶ ""` spec: emit `"∞"` / `"-∞"` for
    /// infinities (matching `format_spec::render_float` and `operator/pilcrow/format.fab`),
    /// and delegate finite values (and `NaN`) to `text_f32` / `text_f64`.
    pub(crate) fn lower_float_empty_spec(
        &mut self,
        arg: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        let LoweredValue::Scalar(v, info) = val else {
            return self.render_operand_with_spec(arg, "", cursor, completed);
        };
        if info.policy != crate::ScalarPolicy::Float {
            return self.render_operand_with_spec(arg, "", cursor, completed);
        }
        let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
        let pos_inf = self.emit_const(&mut cursor.insts, Constant::F64(f64::INFINITY));
        let neg_inf = self.emit_const(&mut cursor.insts, Constant::F64(f64::NEG_INFINITY));
        let is_pos = self.emit_cmp(&mut cursor.insts, CmpOp::FEq, v64, pos_inf);
        let is_neg = self.emit_cmp(&mut cursor.insts, CmpOp::FEq, v64, neg_inf);
        let is_inf = self.emit_bit(
            &mut cursor.insts,
            radix_lir::BitOp::Or,
            Ty::I8,
            is_pos,
            is_neg,
        );

        let saved_vals = cursor.block_vals.clone();
        let inf_bb = self.alloc_block();
        let fin_bb = self.alloc_block();
        let merge_bb = self.alloc_block();
        let merge_val = self.alloc_val();
        let cur_insts = std::mem::take(&mut cursor.insts);
        let cur_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_params,
            insts: cur_insts,
            term: Term::Branch {
                cond: is_inf,
                then_bb: inf_bb,
                then_args: vec![],
                else_bb: fin_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = inf_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals.clone();
        let neg_id = self.data.intern_text("-∞");
        let pos_id = self.data.intern_text("∞");
        let neg_ptr = self.emit_data_addr(&mut cursor.insts, neg_id);
        let pos_ptr = self.emit_data_addr(&mut cursor.insts, pos_id);
        let inf_ptr = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(inf_ptr, Ty::Ptr)],
            op: Op::Select {
                cond: is_neg,
                when_true: neg_ptr,
                when_false: pos_ptr,
            },
        });
        let inf_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: vec![],
            insts: inf_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![inf_ptr],
            },
        });

        cursor.cur_bb_id = fin_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals.clone();
        let fin_ptr = if info.ty == Ty::F32 {
            let imp = self.imports.text_f32();
            self.call_rt_import_val(&mut cursor.insts, imp, &[v], Ty::Ptr)
        } else if info.bit_width < 64 {
            let v32 = self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, v, Ty::F32);
            let imp = self.imports.text_f32();
            self.call_rt_import_val(&mut cursor.insts, imp, &[v32], Ty::Ptr)
        } else {
            let imp = self.imports.text_f64();
            self.call_rt_import_val(&mut cursor.insts, imp, &[v64], Ty::Ptr)
        };
        let fin_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts: fin_insts,
            term: Term::Jump {
                target: merge_bb,
                args: vec![fin_ptr],
            },
        });

        cursor.cur_bb_id = merge_bb;
        cursor.cur_bb_params = vec![(merge_val, Ty::Ptr)];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals;
        Ok(merge_val)
    }

    /// Render a `HandleKind::Bytes` (`list<b8>`) handle as `[0x00, 0x0a, 0xff]`
    /// (or decimal byte values when `ctx.dynamic`), matching CLIF `packed_bytes_text_with`.
    pub(crate) fn render_bytes_handle_to_text(
        &mut self,
        bytes_ptr: ValId,
        ctx: DisplayCtx,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let len = self.load_i64(&mut cursor.insts, bytes_ptr);
        let open_id = self.data.intern_text("[");
        let open_ptr = self.emit_data_addr(&mut cursor.insts, open_id);
        let sep_id = self.data.intern_text(", ");
        let sep_ptr = self.emit_data_addr(&mut cursor.insts, sep_id);
        let close_id = self.data.intern_text("]");
        let close_ptr = self.emit_data_addr(&mut cursor.insts, close_id);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let width_v = self.emit_const(&mut cursor.insts, Constant::I32(8));
        let saved_vals = cursor.block_vals.clone();

        let head_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let sep_bb = self.alloc_block();
        let elem_bb = self.alloc_block();
        let done_bb = self.alloc_block();

        let cur_insts = std::mem::take(&mut cursor.insts);
        let cur_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_params,
            insts: cur_insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![zero, open_ptr],
            },
        });

        let i_param = self.alloc_val();
        let acc_param = self.alloc_val();
        let cond = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, i_param, len);
        let head_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: head_bb,
            hint: BlockHint::Normal,
            params: vec![(i_param, Ty::I64), (acc_param, Ty::Ptr)],
            insts: head_insts,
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
        cursor.block_vals = saved_vals.clone();
        let need_sep = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, i_param, zero);
        let body_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: body_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: body_insts,
            term: Term::Branch {
                cond: need_sep,
                then_bb: sep_bb,
                then_args: vec![],
                else_bb: elem_bb,
                else_args: vec![acc_param],
            },
        });

        cursor.cur_bb_id = sep_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals.clone();
        let with_sep = self.text_concat_val(&mut cursor.insts, acc_param, sep_ptr);
        let sep_insts = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: sep_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: sep_insts,
            term: Term::Jump {
                target: elem_bb,
                args: vec![with_sep],
            },
        });

        cursor.cur_bb_id = elem_bb;
        let acc_elem = self.alloc_val();
        cursor.cur_bb_params = vec![(acc_elem, Ty::Ptr)];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals.clone();
        let byte = self.emit_load_byte_at(&mut cursor.insts, bytes_ptr, i_param);
        let byte_i64 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, byte, Ty::I64);
        let elem_txt = if ctx.dynamic {
            let imp = self.imports.text_i64();
            self.call_rt_import_val(&mut cursor.insts, imp, &[byte_i64], Ty::Ptr)
        } else {
            let imp = self.imports.text_bits();
            self.call_rt_import_val(&mut cursor.insts, imp, &[byte_i64, width_v], Ty::Ptr)
        };
        let next_acc = self.text_concat_val(&mut cursor.insts, acc_elem, elem_txt);
        let next_i = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: radix_lir::IntBinOp::Add,
                lhs: i_param,
                rhs: one,
            },
        );
        let elem_insts = std::mem::take(&mut cursor.insts);
        let elem_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: elem_bb,
            hint: BlockHint::Normal,
            params: elem_params,
            insts: elem_insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![next_i, next_acc],
            },
        });

        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals;
        Ok(self.text_concat_val(&mut cursor.insts, acc_param, close_ptr))
    }

    fn type_needs_struct_valor_boxing(&self, raw_ty: TypeId) -> bool {
        let Some(peeled) = peel_aliases(self.mir_ctx, raw_ty) else {
            return false;
        };
        match self.types.get(peeled) {
            Type::Struct(_)
            | Type::Array(_)
            | Type::RangedArray { .. }
            | Type::Map(..)
            | Type::Option(_)
            | Type::Primitive(Primitive::Instant)
            | Type::SizedInstant(..) => true,
            Type::Applied(..) => {
                let base = peel_applied_nominal(self.mir_ctx, peeled);
                matches!(self.types.get(base), Type::Struct(_))
            }
            _ => false,
        }
    }

    fn array_elem_ty(&self, raw_ty: Option<TypeId>) -> Option<TypeId> {
        let peeled = peel_aliases(self.mir_ctx, raw_ty?)?;
        match self.types.get(peeled) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => Some(*elem),
            _ => None,
        }
    }

    /// Box a lowered value into `HandleKind::Value`, recursively converting
    /// `BoxedStruct` / `Physical(Struct)` into declaration-order `ledger` objects
    /// (`{"field": val, ...}`) and `RuntimeArray`s containing structs into
    /// `VALUE_KIND_VALOR` arrays so both display and round-trip `valor -> list<Genus>`
    /// match CLIF semantics.
    pub(crate) fn box_to_value_typed(
        &mut self,
        val: LoweredValue,
        opt_ty: Option<TypeId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        depth: u8,
    ) -> Result<ValId, LowerError> {
        self.box_to_value_typed_inner(val, opt_ty, false, cursor, completed, depth)
    }

    fn box_to_value_typed_inner(
        &mut self,
        val: LoweredValue,
        opt_ty: Option<TypeId>,
        format_instant_as_text: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        depth: u8,
    ) -> Result<ValId, LowerError> {
        if depth >= MAX_VALOR_BOX_DEPTH {
            return Err(refuse("runtime-call-convert", &self.name));
        }
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Instant,
            } if format_instant_as_text => {
                // JSON/object wire encoding represents `instant` fields as RFC 3339 text.
                let txt_imp = self.imports.instans_get_text();
                let txt = self.call_rt_import_val(&mut cursor.insts, txt_imp, &[ptr], Ty::Ptr);
                let val_imp = self.imports.value_text();
                Ok(self.call_rt_import_val(&mut cursor.insts, val_imp, &[txt], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::BoxedStruct(def),
            } => {
                let layout = crate::deep_copy::unbox_nominal_for_ty(
                    self.mir_ctx,
                    HandleKind::BoxedStruct(def),
                    opt_ty,
                    &self.name,
                    self.channel_handles,
                )?;
                let AggregateLayoutKind::Struct { fields, .. } = layout.kind else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                self.box_struct_fields_to_valor(ptr, def, &fields, cursor, completed, depth + 1)
            }
            LoweredValue::Physical {
                addr,
                layout:
                    PhysicalLayout {
                        kind: AggregateLayoutKind::Struct { def, fields },
                        ..
                    },
                ..
            } => self.box_struct_fields_to_valor(addr, def, &fields, cursor, completed, depth + 1),
            LoweredValue::Physical {
                addr,
                layout:
                    PhysicalLayout {
                        kind:
                            AggregateLayoutKind::Option {
                                payload_ty,
                                payload,
                                payload_offset,
                            },
                        ..
                    },
                ..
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
                let saved_vals = cursor.block_vals.clone();
                let some_bb = self.alloc_block();
                let none_bb = self.alloc_block();
                let merge_bb = self.alloc_block();
                let merge_val = self.alloc_val();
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
                cursor.block_vals = saved_vals.clone();
                let p_addr = self.emit_ptr_offset(&mut cursor.insts, addr, payload_offset);
                let p_val = self.load_from_addr(&mut cursor.insts, p_addr, &payload);
                let some_ptr = self.box_to_value_typed_inner(
                    p_val,
                    Some(payload_ty),
                    format_instant_as_text,
                    cursor,
                    completed,
                    depth + 1,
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
                        args: vec![some_ptr],
                    },
                });
                cursor.cur_bb_id = none_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                cursor.block_vals = saved_vals.clone();
                let nil_imp = self.imports.value_nil();
                let none_ptr = self.call_rt_import_val(&mut cursor.insts, nil_imp, &[], Ty::Ptr);
                let none_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: none_insts,
                    term: Term::Jump {
                        target: merge_bb,
                        args: vec![none_ptr],
                    },
                });
                cursor.cur_bb_id = merge_bb;
                cursor.cur_bb_params = vec![(merge_val, Ty::Ptr)];
                cursor.insts = vec![];
                cursor.block_vals = saved_vals;
                Ok(merge_val)
            }
            LoweredValue::RuntimeArray { handle, .. }
                if self
                    .array_elem_ty(opt_ty)
                    .is_some_and(|e| self.type_needs_struct_valor_boxing(e)) =>
            {
                let elem_ty = self
                    .array_elem_ty(opt_ty)
                    .ok_or_else(|| refuse("runtime-call-convert", &self.name))?;
                let elem_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    MirType::semantic(elem_ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let len_val = self.emit_array_length(&mut cursor.insts, handle);
                let out_init = self.emit_array_new(&mut cursor.insts, VALUE_KIND_VALOR);
                let idx_slot = self.alloc_layout_slot(8, 8);
                let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                self.store_i64(&mut cursor.insts, idx_addr, zero);
                let out_slot = self.alloc_layout_slot(8, 8);
                let out_addr = self.emit_stack_addr(&mut cursor.insts, out_slot);
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: out_addr,
                        offset: 0,
                        val: out_init,
                        flags: MemFlags::natural(),
                    },
                });
                self.emit_spread_loop(
                    cursor,
                    completed,
                    idx_addr,
                    len_val,
                    |this, cur_i, body_cursor, body_completed| {
                        let raw = this.emit_array_get(&mut body_cursor.insts, handle, cur_i);
                        let elem_val =
                            this.decode_array_elem_value(&mut body_cursor.insts, raw, &elem_repr);
                        let boxed = this.box_to_value_typed_inner(
                            elem_val,
                            Some(elem_ty),
                            format_instant_as_text,
                            body_cursor,
                            body_completed,
                            depth + 1,
                        )?;
                        let word = this.emit_convert(
                            &mut body_cursor.insts,
                            ConvertOp::Bitcast,
                            boxed,
                            Ty::I64,
                        );
                        let cur_out = this.alloc_val();
                        body_cursor.insts.push(Inst {
                            results: vec![(cur_out, Ty::Ptr)],
                            op: Op::Load {
                                addr: out_addr,
                                offset: 0,
                                ty: Ty::Ptr,
                                flags: MemFlags::natural(),
                            },
                        });
                        let next_out = this.emit_array_push(&mut body_cursor.insts, cur_out, word);
                        body_cursor.insts.push(Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: out_addr,
                                offset: 0,
                                val: next_out,
                                flags: MemFlags::natural(),
                            },
                        });
                        Ok(())
                    },
                )?;
                let final_out = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(final_out, Ty::Ptr)],
                    op: Op::Load {
                        addr: out_addr,
                        offset: 0,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                let imp = self.imports.value_array();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[final_out], Ty::Ptr))
            }
            other => self.box_to_value(other, &mut cursor.insts),
        }
    }

    fn box_struct_fields_to_valor(
        &mut self,
        struct_ptr: ValId,
        def: DefId,
        fields: &[crate::layout::FieldLayout],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        depth: u8,
    ) -> Result<ValId, LowerError> {
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let k_kind = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(VALUE_KIND_TEXT).unwrap_or(14)),
        );
        let v_kind = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(VALUE_KIND_VALOR).unwrap_or(0)),
        );
        // Use an insertion-ordered ledger so `valor` display preserves declaration order.
        let ledger_imp = self.imports.ledger_new();
        let mut handle =
            self.call_rt_import_val(&mut cursor.insts, ledger_imp, &[k_kind, v_kind], Ty::Ptr);
        let json_keys = self.mir_ctx.json_struct_field_keys.get(&def).cloned();
        let field_names: Vec<(radix_lexer::Symbol, String, u32, ValueRepr)> = fields
            .iter()
            .map(|f| {
                let wire_key = json_keys
                    .as_ref()
                    .and_then(|jk| jk.get(&f.name))
                    .cloned()
                    .unwrap_or_else(|| interner.resolve(f.name).to_owned());
                (f.name, wire_key, f.offset, f.repr.clone())
            })
            .collect();
        for (sym, field_name, offset, repr) in field_names {
            let key_id = self.data.intern_text(&field_name);
            let key_ptr = self.emit_data_addr(&mut cursor.insts, key_id);
            let k_i64 = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, key_ptr, Ty::I64);
            let f_addr = self.emit_ptr_offset(&mut cursor.insts, struct_ptr, offset);
            let f_val = self.load_from_addr(&mut cursor.insts, f_addr, &repr);
            let f_ty = self
                .mir_ctx
                .struct_fields
                .get(&def)
                .and_then(|m| m.get(&sym))
                .map(|t| t.semantic_id());
            let boxed =
                self.box_to_value_typed_inner(f_val, f_ty, true, cursor, completed, depth)?;
            let v_i64 = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, boxed, Ty::I64);
            let put_imp = self.imports.map_put();
            handle = self.call_rt_import_val(
                &mut cursor.insts,
                put_imp,
                &[handle, k_i64, v_i64],
                Ty::Ptr,
            );
        }
        if let Some(struct_name) = self.mir_ctx.display_names.get(&def).cloned() {
            let name_id = self.data.intern_text(&struct_name);
            let name_ptr = self.emit_data_addr(&mut cursor.insts, name_id);
            let wrap_imp = self.imports.valor_struct_from_ledger();
            Ok(self.call_rt_import_val(&mut cursor.insts, wrap_imp, &[name_ptr, handle], Ty::Ptr))
        } else {
            let wrap_imp = self.imports.value_map();
            Ok(self.call_rt_import_val(&mut cursor.insts, wrap_imp, &[handle], Ty::Ptr))
        }
    }
}

#[cfg(test)]
#[path = "interface_test.rs"]
mod tests;
