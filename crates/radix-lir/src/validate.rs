//! Structural, SSA, type, and ABI validation for `radix-lir`.
//!
//! [`validate`] takes only the program. Feature support is a consumer-side
//! [`crate::capability::report`], not a validation error.
//! [`validate`] is the gate between lowering/deserialization and every consumer
//! (`radix-lir-oracle` and native backends), yielding a [`ValidatedLir`] proof token.
//!
//! Keep [`ValidationError`] variants and canonical boundary predicates (such as
//! `is_valid_section_name`) in parity with the Faber reference validator in
//! `native/norma/src/lir/validate.fab`.

use crate::ir::{
    AtomicOp, BlockId, ConvertOp, DataId, FuncId, ImportId, Inst, Op, SlotId, Term, ValId,
};
use crate::program::{Function, Program};
use crate::types::{AlignFact, CallConv, MemFlags, Ty};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Proof token witnessing that a [`Program`] passed [`validate`].
#[derive(Debug, Clone)]
pub struct ValidatedLir<'a> {
    program: &'a Program,
}

impl<'a> ValidatedLir<'a> {
    /// Borrow the validated [`Program`].
    pub const fn program(&self) -> &'a Program {
        self.program
    }
}

/// One validation failure discovered in a [`Program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    DuplicateFunction(FuncId),
    DuplicateImport(ImportId),
    DuplicateData(DataId),
    UnknownEntryFunction {
        entry: String,
        func: FuncId,
    },
    TooManyReturns {
        func: String,
        cc: CallConv,
        count: usize,
        limit: usize,
    },
    EmptyFunction(String),
    EntryBlockNotZero {
        func: String,
        first: BlockId,
    },
    EntryParamsMismatch {
        func: String,
    },
    DuplicateBlock {
        func: String,
        block: BlockId,
    },
    DuplicateSlot {
        func: String,
        slot: SlotId,
    },
    InvalidSlotAlign {
        func: String,
        slot: SlotId,
        align: u32,
    },
    InvalidMemAlign {
        func: String,
        block: BlockId,
        align: u32,
    },
    InvalidSection {
        owner: String,
        section: String,
    },
    DuplicateValueDef {
        func: String,
        val: ValId,
    },
    UndefinedValue {
        func: String,
        block: BlockId,
        val: ValId,
    },
    UnknownBlock {
        func: String,
        from: BlockId,
        target: BlockId,
    },
    BlockArgMismatch {
        func: String,
        from: BlockId,
        target: BlockId,
    },
    UnknownSlot {
        func: String,
        block: BlockId,
        slot: SlotId,
    },
    UnknownData {
        func: String,
        block: BlockId,
        data: DataId,
    },
    UnknownCallee {
        func: String,
        block: BlockId,
        callee: FuncId,
    },
    UnknownImport {
        func: String,
        block: BlockId,
        import: ImportId,
    },
    TypeMismatch {
        func: String,
        block: BlockId,
        detail: String,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateFunction(id) => write!(f, "duplicate function id fn{}", id.0),
            Self::DuplicateImport(id) => write!(f, "duplicate import id imp{}", id.0),
            Self::DuplicateData(id) => write!(f, "duplicate data id data{}", id.0),
            Self::UnknownEntryFunction { entry, func } => {
                write!(
                    f,
                    "entry `{entry}` references unknown function fn{}",
                    func.0
                )
            }
            Self::TooManyReturns {
                func,
                cc,
                count,
                limit,
            } => write!(
                f,
                "fn `{func}` ({}) returns {count} values; max is {limit}",
                cc.name()
            ),
            Self::EmptyFunction(func) => write!(f, "fn `{func}` has no basic blocks"),
            Self::EntryBlockNotZero { func, first } => {
                write!(
                    f,
                    "fn `{func}` entry block must be bb0, found bb{}",
                    first.0
                )
            }
            Self::EntryParamsMismatch { func } => {
                write!(f, "fn `{func}` bb0 params do not match signature params")
            }
            Self::DuplicateBlock { func, block } => {
                write!(f, "fn `{func}` defines duplicate block bb{}", block.0)
            }
            Self::DuplicateSlot { func, slot } => {
                write!(f, "fn `{func}` defines duplicate slot s{}", slot.0)
            }
            Self::InvalidSlotAlign { func, slot, align } => {
                write!(
                    f,
                    "fn `{func}` slot s{} has non-power-of-two align {align}",
                    slot.0
                )
            }
            Self::InvalidMemAlign { func, block, align } => {
                write!(
                    f,
                    "fn `{func}` bb{} has non-power-of-two memory align {align}",
                    block.0
                )
            }
            Self::InvalidSection { owner, section } => {
                write!(f, "{owner} has invalid linker section name {section:?}")
            }
            Self::DuplicateValueDef { func, val } => {
                write!(f, "fn `{func}` defines SSA value v{} more than once", val.0)
            }
            Self::UndefinedValue { func, block, val } => {
                write!(
                    f,
                    "fn `{func}` bb{} uses undefined or non-dominating v{}",
                    block.0, val.0
                )
            }
            Self::UnknownBlock { func, from, target } => {
                write!(
                    f,
                    "fn `{func}` bb{} branches to unknown bb{}",
                    from.0, target.0
                )
            }
            Self::BlockArgMismatch { func, from, target } => {
                write!(
                    f,
                    "fn `{func}` bb{} -> bb{} block argument count/type mismatch",
                    from.0, target.0
                )
            }
            Self::UnknownSlot { func, block, slot } => {
                write!(
                    f,
                    "fn `{func}` bb{} references unknown slot s{}",
                    block.0, slot.0
                )
            }
            Self::UnknownData { func, block, data } => {
                write!(
                    f,
                    "fn `{func}` bb{} references unknown data data{}",
                    block.0, data.0
                )
            }
            Self::UnknownCallee {
                func,
                block,
                callee,
            } => {
                write!(f, "fn `{func}` bb{} calls unknown fn{}", block.0, callee.0)
            }
            Self::UnknownImport {
                func,
                block,
                import,
            } => {
                write!(f, "fn `{func}` bb{} calls unknown imp{}", block.0, import.0)
            }
            Self::TypeMismatch {
                func,
                block,
                detail,
            } => {
                write!(f, "fn `{func}` bb{}: {detail}", block.0)
            }
        }
    }
}

impl std::error::Error for ValidationError {}

/// Validate `program`, returning a [`ValidatedLir`] proof token on success.
///
/// Feature gaps are not errors here. Call [`crate::capability::report`] with the consumer's target.
///
/// # Errors
/// Returns every structural, SSA, type, and ABI violation discovered.
pub fn validate(program: &Program) -> Result<ValidatedLir<'_>, Vec<ValidationError>> {
    let mut errors = Vec::new();

    let mut funcs = HashMap::new();
    for func in &program.functions {
        if funcs.insert(func.id, func).is_some() {
            errors.push(ValidationError::DuplicateFunction(func.id));
        }
    }

    let mut imports = HashMap::new();
    let mut import_sigs: HashMap<&str, &crate::types::Sig> = HashMap::new();
    for imp in &program.imports {
        if imports.insert(imp.id, imp).is_some() {
            errors.push(ValidationError::DuplicateImport(imp.id));
        }
        if let Some(prev_sig) = import_sigs.get(imp.name.as_str()) {
            if *prev_sig != &imp.sig {
                errors.push(ValidationError::TypeMismatch {
                    func: imp.name.clone(),
                    block: BlockId(0),
                    detail: format!("conflicting signature for import `{}`", imp.name),
                });
            }
        } else {
            import_sigs.insert(imp.name.as_str(), &imp.sig);
        }
        if imp.sig.rets.len() > 1 {
            errors.push(ValidationError::TooManyReturns {
                func: imp.name.clone(),
                cc: imp.sig.cc,
                count: imp.sig.rets.len(),
                limit: 1,
            });
        }
    }

    let mut datas = HashSet::new();
    for data in &program.data {
        if !datas.insert(data.id) {
            errors.push(ValidationError::DuplicateData(data.id));
        }
        if let Some(section) = &data.section
            && !is_valid_section_name(section)
        {
            errors.push(ValidationError::InvalidSection {
                owner: format!("data{}", data.id.0),
                section: section.clone(),
            });
        }
    }

    for entry in &program.entries {
        if !funcs.contains_key(&entry.func) {
            errors.push(ValidationError::UnknownEntryFunction {
                entry: entry.name.clone(),
                func: entry.func,
            });
        }
    }

    for func in &program.functions {
        validate_function(func, &funcs, &imports, &datas, &mut errors);
    }

    if errors.is_empty() {
        Ok(ValidatedLir { program })
    } else {
        Err(errors)
    }
}

/// Validate an optional authored linker-section placement name at the canonical boundary.
///
/// Section names must be non-empty printable non-whitespace ASCII (`0x21..=0x7E`),
/// rejecting empty strings, whitespace, NUL, control characters, and non-ASCII bytes.
fn is_valid_section_name(section: &str) -> bool {
    !section.is_empty() && section.bytes().all(|b| b.is_ascii_graphic())
}

fn validate_function(
    func: &Function,
    funcs: &HashMap<FuncId, &Function>,
    imports: &HashMap<ImportId, &crate::program::Import>,
    datas: &HashSet<DataId>,
    errors: &mut Vec<ValidationError>,
) {
    let ret_limit = func.sig.cc.max_returns();
    if func.sig.rets.len() > ret_limit {
        errors.push(ValidationError::TooManyReturns {
            func: func.name.clone(),
            cc: func.sig.cc,
            count: func.sig.rets.len(),
            limit: ret_limit,
        });
    }

    if let Some(section) = &func.section
        && !is_valid_section_name(section)
    {
        errors.push(ValidationError::InvalidSection {
            owner: format!("fn{}", func.id.0),
            section: section.clone(),
        });
    }

    let mut slots = HashSet::new();
    for slot in &func.slots {
        if !slots.insert(slot.id) {
            errors.push(ValidationError::DuplicateSlot {
                func: func.name.clone(),
                slot: slot.id,
            });
        }
        if slot.align == 0 || !slot.align.is_power_of_two() {
            errors.push(ValidationError::InvalidSlotAlign {
                func: func.name.clone(),
                slot: slot.id,
                align: slot.align,
            });
        }
    }

    let Some(first) = func.blocks.first() else {
        errors.push(ValidationError::EmptyFunction(func.name.clone()));
        return;
    };
    if first.id != BlockId(0) {
        errors.push(ValidationError::EntryBlockNotZero {
            func: func.name.clone(),
            first: first.id,
        });
    }
    let entry_param_tys: Vec<Ty> = first.params.iter().map(|(_, ty)| *ty).collect();
    if entry_param_tys != func.sig.params {
        errors.push(ValidationError::EntryParamsMismatch {
            func: func.name.clone(),
        });
    }

    let mut block_params: HashMap<BlockId, Vec<Ty>> = HashMap::new();
    let mut all_val_defs: HashSet<ValId> = HashSet::new();
    let mut block_defs: HashMap<BlockId, Vec<(ValId, Ty)>> = HashMap::new();
    for block in &func.blocks {
        if block_params
            .insert(block.id, block.params.iter().map(|(_, t)| *t).collect())
            .is_some()
        {
            errors.push(ValidationError::DuplicateBlock {
                func: func.name.clone(),
                block: block.id,
            });
        }
        let defs = block_defs.entry(block.id).or_default();
        for &(v, ty) in &block.params {
            if !all_val_defs.insert(v) {
                errors.push(ValidationError::DuplicateValueDef {
                    func: func.name.clone(),
                    val: v,
                });
            }
            defs.push((v, ty));
        }
        for inst in &block.insts {
            for &(v, ty) in &inst.results {
                if !all_val_defs.insert(v) {
                    errors.push(ValidationError::DuplicateValueDef {
                        func: func.name.clone(),
                        val: v,
                    });
                }
                defs.push((v, ty));
            }
        }
    }

    let dominators = compute_dominators(func);

    // Check instruction operands, result shapes, and terminators with strict SSA
    // dominance and sequential in-block availability.
    for block in &func.blocks {
        let mut available: HashMap<ValId, Ty> = HashMap::new();
        if let Some(doms) = dominators.get(&block.id) {
            for dom in doms {
                if *dom == block.id {
                    continue;
                }
                if let Some(defs) = block_defs.get(dom) {
                    for &(v, ty) in defs {
                        available.insert(v, ty);
                    }
                }
            }
        }
        for &(v, ty) in &block.params {
            available.insert(v, ty);
        }
        for inst in &block.insts {
            validate_inst(
                func, block.id, inst, &available, &slots, funcs, imports, datas, errors,
            );
            for &(v, ty) in &inst.results {
                available.insert(v, ty);
            }
        }
        validate_term(
            func,
            block.id,
            &block.term,
            &available,
            &block_params,
            errors,
        );
    }
}

fn term_successors(term: &Term) -> Vec<BlockId> {
    match term {
        Term::Jump { target, .. } => vec![*target],
        Term::Branch {
            then_bb, else_bb, ..
        } => vec![*then_bb, *else_bb],
        Term::Switch {
            cases, default_bb, ..
        } => {
            let mut out: Vec<BlockId> = cases.iter().map(|c| c.target).collect();
            out.push(*default_bb);
            out
        }
        Term::Return { .. } | Term::Trap { .. } | Term::Unreachable => Vec::new(),
    }
}

fn compute_dominators(func: &Function) -> HashMap<BlockId, HashSet<BlockId>> {
    let mut succs: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    let valid_blocks: HashSet<BlockId> = func.blocks.iter().map(|b| b.id).collect();
    for block in &func.blocks {
        let s: Vec<BlockId> = term_successors(&block.term)
            .into_iter()
            .filter(|id| valid_blocks.contains(id))
            .collect();
        for &target in &s {
            preds.entry(target).or_default().push(block.id);
        }
        succs.insert(block.id, s);
    }

    // Build reverse postorder (RPO) over reachable blocks using iterative DFS.
    let entry = BlockId(0);
    let mut visited: HashSet<BlockId> = HashSet::new();
    let mut postorder: Vec<BlockId> = Vec::new();
    if valid_blocks.contains(&entry) {
        let mut stack: Vec<(BlockId, usize)> = vec![(entry, 0)];
        visited.insert(entry);
        while let Some((b, idx)) = stack.last_mut() {
            if let Some(nexts) = succs.get(b)
                && *idx < nexts.len()
            {
                let next = nexts[*idx];
                *idx += 1;
                if visited.insert(next) {
                    stack.push((next, 0));
                }
            } else {
                postorder.push(*b);
                stack.pop();
            }
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let n = rpo.len();
    let rpo_index: HashMap<BlockId, usize> =
        rpo.iter().enumerate().map(|(i, &id)| (id, i)).collect();

    // Cooper-Harvey-Kennedy iterative immediate-dominator algorithm (O(N * depth)).
    let mut idom: Vec<Option<usize>> = vec![None; n];
    if n > 0 {
        idom[0] = Some(0);
    }
    let intersect = |idom: &[Option<usize>], mut a: usize, mut b: usize| -> usize {
        while a != b {
            while a > b {
                let Some(next) = idom[a] else { return 0 };
                a = next;
            }
            while b > a {
                let Some(next) = idom[b] else { return 0 };
                b = next;
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for (idx, &b) in rpo.iter().enumerate().skip(1) {
            let Some(p_list) = preds.get(&b) else {
                continue;
            };
            let mut new_idom: Option<usize> = None;
            for p in p_list {
                let Some(&p_idx) = rpo_index.get(p) else {
                    continue;
                };
                if idom[p_idx].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p_idx,
                    Some(cur) => intersect(&idom, cur, p_idx),
                });
            }
            if new_idom.is_some() && idom[idx] != new_idom {
                idom[idx] = new_idom;
                changed = true;
            }
        }
    }

    let mut doms: HashMap<BlockId, HashSet<BlockId>> = HashMap::with_capacity(n);
    for (idx, &b) in rpo.iter().enumerate() {
        let mut set = HashSet::new();
        let mut cur = idx;
        loop {
            set.insert(rpo[cur]);
            if cur == 0 {
                break;
            }
            match idom[cur] {
                Some(parent) if parent != cur => cur = parent,
                _ => break,
            }
        }
        doms.insert(b, set);
    }
    doms
}

#[allow(clippy::too_many_arguments)]
fn validate_inst(
    func: &Function,
    block: BlockId,
    inst: &Inst,
    val_types: &HashMap<ValId, Ty>,
    slots: &HashSet<SlotId>,
    funcs: &HashMap<FuncId, &Function>,
    imports: &HashMap<ImportId, &crate::program::Import>,
    datas: &HashSet<DataId>,
    errors: &mut Vec<ValidationError>,
) {
    let lookup = |v: ValId, errs: &mut Vec<ValidationError>| -> Option<Ty> {
        val_types.get(&v).copied().or_else(|| {
            errs.push(ValidationError::UndefinedValue {
                func: func.name.clone(),
                block,
                val: v,
            });
            None
        })
    };

    let check_single = |expected: Ty, errs: &mut Vec<ValidationError>| {
        if inst.results.len() != 1 || inst.results[0].1 != expected {
            errs.push(ValidationError::TypeMismatch {
                func: func.name.clone(),
                block,
                detail: format!("expected single result of type {expected}"),
            });
        }
    };

    let check_mem_align = |flags: MemFlags, errs: &mut Vec<ValidationError>| {
        if let AlignFact::Bytes(align) = flags.align
            && !align.is_power_of_two()
        {
            errs.push(ValidationError::InvalidMemAlign {
                func: func.name.clone(),
                block,
                align,
            });
        }
    };

    match &inst.op {
        Op::Const(c) => check_single(c.ty(), errors),
        Op::IntBin { lhs, rhs, .. } | Op::IntBinSat { lhs, rhs, .. } | Op::Bit { lhs, rhs, .. } => {
            if let (Some(lt), Some(rt)) = (lookup(*lhs, errors), lookup(*rhs, errors)) {
                if lt != rt || !lt.is_int() {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!(
                            "integer binary op requires matching signed operands, got {lt} and {rt}"
                        ),
                    });
                } else {
                    check_single(lt, errors);
                }
            }
        }
        Op::IntBinOvf { lhs, rhs, .. } => {
            if let (Some(lt), Some(rt)) = (lookup(*lhs, errors), lookup(*rhs, errors)) {
                if lt != rt || !lt.is_int() {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!(
                            "overflow op requires matching signed operands, got {lt} and {rt}"
                        ),
                    });
                } else if inst.results.len() != 2
                    || inst.results[0].1 != lt
                    || inst.results[1].1 != Ty::I8
                {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("overflow op must produce ({lt}, i8)"),
                    });
                }
            }
        }
        Op::FloatBin { lhs, rhs, .. } => {
            if let (Some(lt), Some(rt)) = (lookup(*lhs, errors), lookup(*rhs, errors)) {
                if lt != rt || !lt.is_float() {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!(
                            "float binary op requires matching float operands, got {lt} and {rt}"
                        ),
                    });
                } else {
                    check_single(lt, errors);
                }
            }
        }
        Op::Fma { a, b, c } => {
            if let (Some(ta), Some(tb), Some(tc)) =
                (lookup(*a, errors), lookup(*b, errors), lookup(*c, errors))
            {
                if ta != tb || tb != tc || !ta.is_float() {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!(
                            "fma requires matching float operands, got {ta}, {tb}, {tc}"
                        ),
                    });
                } else {
                    check_single(ta, errors);
                }
            }
        }
        Op::BitNot(v) => {
            if let Some(t) = lookup(*v, errors) {
                if t.is_int() {
                    check_single(t, errors);
                } else {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("bitnot requires integer operand, got {t}"),
                    });
                }
            }
        }
        Op::Cmp { op, lhs, rhs } => {
            if let (Some(lt), Some(rt)) = (lookup(*lhs, errors), lookup(*rhs, errors)) {
                let ok = lt == rt
                    && if op.is_float() {
                        lt.is_float()
                    } else {
                        lt.is_int() || lt == Ty::Ptr
                    };
                if ok {
                    check_single(Ty::I8, errors);
                } else {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("cmp `{}` invalid for {lt} and {rt}", op.name()),
                    });
                }
            }
        }
        Op::Select {
            cond,
            when_true,
            when_false,
        } => {
            if let (Some(ct), Some(tt), Some(ft)) = (
                lookup(*cond, errors),
                lookup(*when_true, errors),
                lookup(*when_false, errors),
            ) {
                if ct != Ty::I8 || tt != ft {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!(
                            "select requires i8 cond and matching branches, got {ct}, {tt}, {ft}"
                        ),
                    });
                } else {
                    check_single(tt, errors);
                }
            }
        }
        Op::Convert { op, src, dst } => {
            if let Some(st) = lookup(*src, errors) {
                let ok = match op {
                    ConvertOp::SExt | ConvertOp::ZExt => match (st.int_bits(), dst.int_bits()) {
                        (Some(a), Some(b)) => b > a,
                        _ => false,
                    },
                    ConvertOp::Trunc => match (st.int_bits(), dst.int_bits()) {
                        (Some(a), Some(b)) => b < a,
                        _ => false,
                    },
                    ConvertOp::SIntToFloat | ConvertOp::UIntToFloat => {
                        st.is_int() && dst.is_float()
                    }
                    ConvertOp::FloatToSInt(_) | ConvertOp::FloatToUInt(_) => {
                        st.is_float() && dst.is_int()
                    }
                    ConvertOp::FloatPromote => st == Ty::F32 && *dst == Ty::F64,
                    ConvertOp::FloatDemote => st == Ty::F64 && *dst == Ty::F32,
                    ConvertOp::Bitcast => {
                        matches!(
                            (st, *dst),
                            (Ty::F32, Ty::I32)
                                | (Ty::I32, Ty::F32)
                                | (Ty::F64, Ty::I64)
                                | (Ty::I64, Ty::F64)
                                | (Ty::Ptr, Ty::I64)
                                | (Ty::I64, Ty::Ptr)
                        )
                    }
                };
                if ok {
                    check_single(*dst, errors);
                } else {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("invalid convert from {st} to {dst}"),
                    });
                }
            }
        }
        Op::StackAddr(slot) => {
            if !slots.contains(slot) {
                errors.push(ValidationError::UnknownSlot {
                    func: func.name.clone(),
                    block,
                    slot: *slot,
                });
            }
            check_single(Ty::Ptr, errors);
        }
        Op::DataAddr(data) => {
            if !datas.contains(data) {
                errors.push(ValidationError::UnknownData {
                    func: func.name.clone(),
                    block,
                    data: *data,
                });
            }
            check_single(Ty::Ptr, errors);
        }
        Op::FuncAddr(callee) => {
            if !funcs.contains_key(callee) {
                errors.push(ValidationError::UnknownCallee {
                    func: func.name.clone(),
                    block,
                    callee: *callee,
                });
            }
            check_single(Ty::Ptr, errors);
        }
        Op::PtrAdd { base, offset } => {
            if let (Some(bt), Some(ot)) = (lookup(*base, errors), lookup(*offset, errors)) {
                if bt != Ty::Ptr || ot != Ty::I64 {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("ptr.add requires (ptr, i64), got ({bt}, {ot})"),
                    });
                } else {
                    check_single(Ty::Ptr, errors);
                }
            }
        }
        Op::Fence(_) => {
            if !inst.results.is_empty() {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: "fence produces no results".to_owned(),
                });
            }
        }
        Op::Load {
            addr, ty, flags, ..
        } => {
            check_mem_align(*flags, errors);
            if let Some(at) = lookup(*addr, errors)
                && at != Ty::Ptr
            {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("load addr must be ptr, got {at}"),
                });
            }
            check_single(*ty, errors);
        }
        Op::Store {
            addr, val, flags, ..
        } => {
            check_mem_align(*flags, errors);
            if let Some(at) = lookup(*addr, errors)
                && at != Ty::Ptr
            {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("store addr must be ptr, got {at}"),
                });
            }
            lookup(*val, errors);
            if !inst.results.is_empty() {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: "store produces no results".to_owned(),
                });
            }
        }
        Op::MemCopy { dst, src, len } => {
            if let (Some(dt), Some(st), Some(lt)) = (
                lookup(*dst, errors),
                lookup(*src, errors),
                lookup(*len, errors),
            ) && (dt != Ty::Ptr || st != Ty::Ptr || !lt.is_int())
            {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("memcpy requires (ptr, ptr, signed), got ({dt}, {st}, {lt})"),
                });
            }
            if !inst.results.is_empty() {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: "memcpy produces no results".to_owned(),
                });
            }
        }
        Op::MemZero { dst, len } => {
            if let (Some(dt), Some(lt)) = (lookup(*dst, errors), lookup(*len, errors))
                && (dt != Ty::Ptr || !lt.is_int())
            {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("memzero requires (ptr, signed), got ({dt}, {lt})"),
                });
            }
            if !inst.results.is_empty() {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: "memzero produces no results".to_owned(),
                });
            }
        }
        Op::Call { func: callee, args } => {
            if let Some(target_fn) = funcs.get(callee) {
                let arg_tys: Vec<Option<Ty>> = args.iter().map(|a| lookup(*a, errors)).collect();
                let sig_match = arg_tys.len() == target_fn.sig.params.len()
                    && arg_tys
                        .iter()
                        .zip(&target_fn.sig.params)
                        .all(|(got, exp)| *got == Some(*exp));
                let ret_tys: Vec<Ty> = inst.results.iter().map(|(_, t)| *t).collect();
                if !sig_match || ret_tys != target_fn.sig.rets {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("call to `{}` signature mismatch", target_fn.name),
                    });
                }
            } else {
                errors.push(ValidationError::UnknownCallee {
                    func: func.name.clone(),
                    block,
                    callee: *callee,
                });
            }
        }
        Op::CallImport { import, args } => {
            if let Some(imp) = imports.get(import) {
                let arg_tys: Vec<Option<Ty>> = args.iter().map(|a| lookup(*a, errors)).collect();
                let sig_match = arg_tys.len() == imp.sig.params.len()
                    && arg_tys
                        .iter()
                        .zip(&imp.sig.params)
                        .all(|(got, exp)| *got == Some(*exp));
                let ret_tys: Vec<Ty> = inst.results.iter().map(|(_, t)| *t).collect();
                if !sig_match || ret_tys != imp.sig.rets {
                    errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("call to import `{}` signature mismatch", imp.name),
                    });
                }
            } else {
                errors.push(ValidationError::UnknownImport {
                    func: func.name.clone(),
                    block,
                    import: *import,
                });
            }
        }
        Op::CallIndirect { callee, sig, args } => {
            if let Some(ct) = lookup(*callee, errors)
                && ct != Ty::Ptr
            {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("indirect callee must be ptr, got {ct}"),
                });
            }
            let ret_limit = sig.cc.max_returns();
            if sig.rets.len() > ret_limit {
                errors.push(ValidationError::TooManyReturns {
                    func: format!("{} (call.indirect)", func.name),
                    cc: sig.cc,
                    count: sig.rets.len(),
                    limit: ret_limit,
                });
            }
            let arg_tys: Vec<Option<Ty>> = args.iter().map(|a| lookup(*a, errors)).collect();
            let sig_match = arg_tys.len() == sig.params.len()
                && arg_tys
                    .iter()
                    .zip(&sig.params)
                    .all(|(got, exp)| *got == Some(*exp));
            let ret_tys: Vec<Ty> = inst.results.iter().map(|(_, t)| *t).collect();
            if !sig_match || ret_tys != sig.rets {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: "call.indirect argument or return types do not match call-site sig"
                        .to_owned(),
                });
            }
        }
        Op::Atomic {
            op,
            addr,
            val,
            expected,
            ..
        } => {
            if let Some(at) = lookup(*addr, errors)
                && at != Ty::Ptr
            {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("atomic addr must be ptr, got {at}"),
                });
            }
            match op {
                AtomicOp::Load => {
                    if val.is_some() || expected.is_some() {
                        errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: "atomic load takes no val or expected".to_owned(),
                        });
                    }
                    if inst.results.len() != 1 || !inst.results[0].1.is_int() {
                        errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: "atomic load must produce one signed result".to_owned(),
                        });
                    }
                }
                AtomicOp::Store => {
                    if expected.is_some() {
                        errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: "atomic store takes no expected".to_owned(),
                        });
                    }
                    match val {
                        None => errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: "atomic store requires val".to_owned(),
                        }),
                        Some(v) => {
                            if let Some(vt) = lookup(*v, errors)
                                && !vt.is_int()
                            {
                                errors.push(ValidationError::TypeMismatch {
                                    func: func.name.clone(),
                                    block,
                                    detail: format!("atomic store val must be int, got {vt}"),
                                });
                            }
                        }
                    }
                    if !inst.results.is_empty() {
                        errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: "atomic store produces no results".to_owned(),
                        });
                    }
                }
                AtomicOp::Add | AtomicOp::Exchange => {
                    let name = match op {
                        AtomicOp::Add => "atomic add",
                        _ => "atomic xchg",
                    };
                    if expected.is_some() {
                        errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: format!("{name} takes no expected"),
                        });
                    }
                    match val {
                        None => errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: format!("{name} requires val"),
                        }),
                        Some(v) => {
                            if let Some(vt) = lookup(*v, errors) {
                                if !vt.is_int() {
                                    errors.push(ValidationError::TypeMismatch {
                                        func: func.name.clone(),
                                        block,
                                        detail: format!("{name} val must be int, got {vt}"),
                                    });
                                } else if inst.results.len() != 1 || inst.results[0].1 != vt {
                                    errors.push(ValidationError::TypeMismatch {
                                        func: func.name.clone(),
                                        block,
                                        detail: format!(
                                            "{name} must produce one result of type {vt}"
                                        ),
                                    });
                                }
                            }
                        }
                    }
                }
                AtomicOp::CompareExchange => {
                    if let (Some(v), Some(e)) = (val, expected) {
                        if let (Some(vt), Some(et)) = (lookup(*v, errors), lookup(*e, errors)) {
                            if !vt.is_int() || vt != et {
                                errors.push(ValidationError::TypeMismatch {
                                    func: func.name.clone(),
                                    block,
                                    detail: format!(
                                        "atomic cmpxchg val/expected must be the same signed type, got ({vt}, {et})"
                                    ),
                                });
                            } else if inst.results.len() != 1 || inst.results[0].1 != vt {
                                errors.push(ValidationError::TypeMismatch {
                                    func: func.name.clone(),
                                    block,
                                    detail: format!(
                                        "atomic cmpxchg must produce one result of type {vt}"
                                    ),
                                });
                            }
                        }
                    } else {
                        errors.push(ValidationError::TypeMismatch {
                            func: func.name.clone(),
                            block,
                            detail: "atomic cmpxchg requires both val and expected".to_owned(),
                        });
                        if let Some(v) = val {
                            lookup(*v, errors);
                        }
                        if let Some(e) = expected {
                            lookup(*e, errors);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "validate_test.rs"]
mod tests;

fn check_edge(
    func: &Function,
    from: BlockId,
    target: BlockId,
    args: &[ValId],
    val_types: &HashMap<ValId, Ty>,
    block_params: &HashMap<BlockId, Vec<Ty>>,
    errors: &mut Vec<ValidationError>,
) {
    let Some(expected) = block_params.get(&target) else {
        errors.push(ValidationError::UnknownBlock {
            func: func.name.clone(),
            from,
            target,
        });
        return;
    };
    if args.len() != expected.len() {
        errors.push(ValidationError::BlockArgMismatch {
            func: func.name.clone(),
            from,
            target,
        });
        return;
    }
    for (&arg, &exp_ty) in args.iter().zip(expected) {
        match val_types.get(&arg) {
            Some(&got_ty) if got_ty == exp_ty => {}
            Some(_) => errors.push(ValidationError::BlockArgMismatch {
                func: func.name.clone(),
                from,
                target,
            }),
            None => errors.push(ValidationError::UndefinedValue {
                func: func.name.clone(),
                block: from,
                val: arg,
            }),
        }
    }
}

fn validate_term(
    func: &Function,
    block: BlockId,
    term: &Term,
    val_types: &HashMap<ValId, Ty>,
    block_params: &HashMap<BlockId, Vec<Ty>>,
    errors: &mut Vec<ValidationError>,
) {
    match term {
        Term::Jump { target, args } => {
            check_edge(func, block, *target, args, val_types, block_params, errors);
        }
        Term::Branch {
            cond,
            then_bb,
            then_args,
            else_bb,
            else_args,
        } => {
            match val_types.get(cond) {
                Some(&Ty::I8) => {}
                Some(&t) => errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("branch condition must be i8, got {t}"),
                }),
                None => errors.push(ValidationError::UndefinedValue {
                    func: func.name.clone(),
                    block,
                    val: *cond,
                }),
            }
            check_edge(
                func,
                block,
                *then_bb,
                then_args,
                val_types,
                block_params,
                errors,
            );
            check_edge(
                func,
                block,
                *else_bb,
                else_args,
                val_types,
                block_params,
                errors,
            );
        }
        Term::Switch {
            val,
            cases,
            default_bb,
            default_args,
        } => {
            match val_types.get(val) {
                Some(&t) if t.is_int() => {}
                Some(&t) => errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!("switch scrutinee must be int, got {t}"),
                }),
                None => errors.push(ValidationError::UndefinedValue {
                    func: func.name.clone(),
                    block,
                    val: *val,
                }),
            }
            for case in cases {
                check_edge(
                    func,
                    block,
                    case.target,
                    &case.args,
                    val_types,
                    block_params,
                    errors,
                );
            }
            check_edge(
                func,
                block,
                *default_bb,
                default_args,
                val_types,
                block_params,
                errors,
            );
        }
        Term::Return { vals } => {
            if vals.len() != func.sig.rets.len() {
                errors.push(ValidationError::TypeMismatch {
                    func: func.name.clone(),
                    block,
                    detail: format!(
                        "return count {} does not match signature {}",
                        vals.len(),
                        func.sig.rets.len()
                    ),
                });
                return;
            }
            for (&v, &exp) in vals.iter().zip(&func.sig.rets) {
                match val_types.get(&v) {
                    Some(&got) if got == exp => {}
                    Some(&got) => errors.push(ValidationError::TypeMismatch {
                        func: func.name.clone(),
                        block,
                        detail: format!("return value v{} has type {got}, expected {exp}", v.0),
                    }),
                    None => errors.push(ValidationError::UndefinedValue {
                        func: func.name.clone(),
                        block,
                        val: v,
                    }),
                }
            }
        }
        Term::Trap { .. } | Term::Unreachable => {}
    }
}
