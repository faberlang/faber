//! Legalize KIR numeric policy into explicit carrier operations and checks.
use crate::ir::{
    ArithOp, Block, CompareOp, Constant, Expr, FAULT_FATAL_ARITHMETIC, FragEpilogue, MathFn, Place,
    Rounding, Stmt, StorePolicy, StorePolicyKind, UnaryOp, VarId, WordOp,
};
use crate::program::{Program, StageWork};
use crate::target::Target;
use crate::types::{ScalarType as S, Type, VectorWidth};
use crate::validate::ValidationError;
use std::collections::HashMap;

/// KIR whose numeric policies and integer carriers have been made explicit.
#[derive(Debug, Clone, PartialEq)]
pub struct Legal(Program);

impl Legal {
    /// The legalized program.
    pub fn program(&self) -> &Program {
        &self.0
    }
}

/// A named reason legalization cannot preserve a program's numeric meaning.
#[derive(Debug, Clone, PartialEq)]
pub enum LegalizeError {
    /// A u64 operand cannot be widened to the common signed carrier.
    U64Mixed { operation: String, other: S },
    /// A plain integer store may leave the destination range.
    PlainStoreMayOverflow { from: S, to: S },
    /// Conversions have no statement position in which to report a trap.
    TrappingConversion { from: S, to: S },
    /// An unsupported numeric type combination.
    UnsupportedNumeric { operation: String },
    /// The supplied target is not the program's target.
    TargetMismatch,
    /// The resulting legal typing walk rejected the rewritten program.
    InvalidLegalProgram(Vec<ValidationError>),
}

/// The target parameter is checked against the already-validated program.
pub fn legalize(program: &Program, target: &Target) -> Result<Legal, LegalizeError> {
    if program.target != target.id {
        return Err(LegalizeError::TargetMismatch);
    }
    let mut result = program.clone();
    let scratch = result.scratch.clone();
    for stage in &mut result.stages {
        let launch = stage.launch.clone();
        if let StageWork::Kernel(kernel) = &mut stage.work {
            let facts = crate::range::Facts::analyze_without_checks_with_assumptions(
                &kernel.body,
                &kernel.params,
                Some(&launch),
                &kernel.assumptions,
            );
            let mut state = State::new(
                &kernel.params,
                &kernel.body,
                &kernel.shared,
                &kernel.private,
                &scratch,
                facts,
            );
            kernel.body = state.block(std::mem::take(&mut kernel.body))?;
        }
    }
    crate::validate::check_legal(&result).map_err(LegalizeError::InvalidLegalProgram)?;
    Ok(Legal(result))
}

/// Check legal-mode typing and that integer policies have been expanded.
pub fn check_legal(program: &Program) -> Result<(), Vec<ValidationError>> {
    let mut errors = crate::validate::check_legal(program)
        .err()
        .unwrap_or_default();
    for stage in &program.stages {
        let Some(kernel) = stage.kernel() else {
            continue;
        };
        let mut state = State::new(
            &kernel.params,
            &kernel.body,
            &kernel.shared,
            &kernel.private,
            &program.scratch,
            crate::range::Facts::standalone(),
        );
        state.check_block(&kernel.body, &kernel.name, &mut errors);
        crate::walk::for_each_stmt(&kernel.body, &mut |stmt| {
            if let Stmt::Store { policy, .. } = stmt
                && !matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping)
            {
                errors.push(ValidationError::IllegalStorePolicy {
                    kernel: kernel.name.clone(),
                    policy: *policy,
                });
            }
        });
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

struct State<'a> {
    params: &'a [crate::param::Param],
    vars: HashMap<VarId, Type>,
    local_places: HashMap<(crate::ir::MemorySpace, String), S>,
    next: u32,
    facts: crate::range::Facts,
}
impl<'a> State<'a> {
    fn new(
        params: &'a [crate::param::Param],
        body: &Block,
        shared: &[crate::program::SharedArray],
        private: &[crate::program::PrivateArray],
        scratch: &[crate::program::Scratch],
        facts: crate::range::Facts,
    ) -> Self {
        fn scan(block: &Block, max: &mut u32) {
            for stmt in block {
                match stmt {
                    Stmt::Let { var, .. } | Stmt::Var { var, .. } => {
                        *max = (*max).max(var.0.saturating_add(1))
                    }
                    Stmt::Atomic {
                        result: Some(var), ..
                    } => *max = (*max).max(var.0.saturating_add(1)),
                    Stmt::Fold(fold) => {
                        *max = (*max)
                            .max(fold.result.0.saturating_add(1))
                            .max(fold.domain.index.0.saturating_add(1));
                    }
                    Stmt::Scan(scan) => {
                        *max = (*max).max(scan.domain.index.0.saturating_add(1));
                    }
                    Stmt::For { var, body, .. } => {
                        *max = (*max).max(var.0.saturating_add(1));
                        scan(body, max);
                    }
                    Stmt::If {
                        then_block,
                        else_block,
                        ..
                    } => {
                        scan(then_block, max);
                        scan(else_block, max)
                    }
                    Stmt::Loop { body } => scan(body, max),
                    _ => {}
                }
            }
        }
        let mut next = 0;
        scan(body, &mut next);
        let mut local_places = HashMap::new();
        for array in shared {
            if let Type::Scalar(ty) = &array.elem {
                local_places.insert((crate::ir::MemorySpace::Shared, array.name.clone()), *ty);
            }
        }
        for array in private {
            if let Type::Scalar(ty) = &array.elem {
                local_places.insert((crate::ir::MemorySpace::Private, array.name.clone()), *ty);
            }
        }
        for array in scratch {
            if let Type::Scalar(ty) = &array.elem {
                local_places.insert((crate::ir::MemorySpace::Scratch, array.name.clone()), *ty);
            }
        }
        Self {
            params,
            vars: HashMap::new(),
            local_places,
            facts,
            next,
        }
    }
    fn fresh(&mut self) -> VarId {
        let v = VarId(self.next);
        self.next = self.next.saturating_add(1);
        v
    }
    fn check_block(&mut self, block: &Block, kernel: &str, errors: &mut Vec<ValidationError>) {
        for stmt in block {
            for expr in crate::walk::exprs_of_stmt(stmt) {
                self.check_expr(expr, kernel, errors);
            }
            match stmt {
                Stmt::Let { var, value } => {
                    if let Some(ty) = self.infer(value) {
                        self.vars.insert(*var, ty);
                    }
                }
                Stmt::Var { var, ty } => {
                    self.vars.insert(*var, ty.clone());
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    let old = self.vars.clone();
                    self.check_block(then_block, kernel, errors);
                    self.vars = old.clone();
                    self.check_block(else_block, kernel, errors);
                    self.vars = old;
                }
                Stmt::For {
                    var, from, body, ..
                } => {
                    let old = self.vars.clone();
                    if let Some(ty) = self.infer(from) {
                        self.vars.insert(*var, ty);
                    }
                    self.check_block(body, kernel, errors);
                    self.vars = old;
                }
                Stmt::Loop { body } => {
                    let old = self.vars.clone();
                    self.check_block(body, kernel, errors);
                    self.vars = old;
                }
                _ => {}
            }
        }
    }
    fn check_expr(&self, e: &Expr, kernel: &str, errors: &mut Vec<ValidationError>) {
        for child in e.children() {
            self.check_expr(child, kernel, errors);
        }
        if let Expr::Arith(op, a, b) = e
            && let (Some(ta), Some(tb)) = (
                self.infer(a).and_then(scalar_type),
                self.infer(b).and_then(scalar_type),
            )
            && integer(ta)
            && integer(tb)
        {
            let wide = matches!(ta, S::I64 | S::U64) && ta == tb;
            let legal = match op {
                // Only the shifted value has to be a carrier; the count keeps
                // whatever integer type it had.
                ArithOp::Shl | ArithOp::Shr | ArithOp::WrapShl => !is_narrow(ta),
                // A ring operation reduces at a 64-bit word, so both operands
                // are that word.
                ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul => wide,
                ArithOp::Div | ArithOp::Rem if ta == S::I32 && tb == S::I32 => true,
                _ => {
                    ta == tb
                        && !is_narrow(ta)
                        && !(matches!(op, ArithOp::Add | ArithOp::Sub | ArithOp::Mul) && !wide)
                }
            };
            if !legal {
                errors.push(ValidationError::LegalIntegerCarrier {
                    kernel: kernel.to_owned(),
                    operation: op.name().to_owned(),
                });
            }
        }
    }

    fn infer(&self, e: &Expr) -> Option<Type> {
        let scalar = |s| Some(Type::Scalar(s));
        match e {
            Expr::Const(Constant::Bool(_)) => scalar(S::Bool),
            Expr::Const(Constant::Int { ty, .. } | Constant::Float { ty, .. }) => scalar(*ty),
            Expr::Var(v) => self.vars.get(v).cloned(),
            Expr::ScalarOf(n) => self.params.iter().find_map(|p| {
                if let crate::param::Param::Scalar { name, ty } = p {
                    name.eq(n).then(|| ty.clone())
                } else {
                    None
                }
            }),
            Expr::FieldOf { param, field } => self.params.iter().find_map(|p| {
                if let crate::param::Param::Scalar {
                    name,
                    ty: Type::Record(r),
                } = p
                {
                    (name == param)
                        .then(|| {
                            r.fields
                                .iter()
                                .find(|f| f.name == *field)
                                .map(|f| f.ty.clone())
                        })
                        .flatten()
                } else {
                    None
                }
            }),
            Expr::Unary(UnaryOp::Neg, a)
                if self.infer(a).and_then(scalar_type).is_some_and(|t| {
                    matches!(t, S::I8 | S::I16 | S::I32 | S::U8 | S::U16 | S::U32)
                }) =>
            {
                scalar(S::I64)
            }
            Expr::Unary(_, a) => self.infer(a),
            Expr::Arith(ArithOp::Div, a, b)
                if self.infer(a) == scalar(S::I32) && self.infer(b) == scalar(S::I32) =>
            {
                scalar(S::I64)
            }
            Expr::Arith(_, a, _) | Expr::Word { a, .. } => self.infer(a),
            Expr::Overflows { .. } | Expr::Compare(..) => scalar(S::Bool),
            Expr::Fma(a, b, _) => {
                let a = self.infer(a)?;
                let b = self.infer(b)?;
                if matches!(a, Type::Scalar(_)) && matches!(b, Type::Vector { .. }) {
                    Some(b)
                } else {
                    Some(a)
                }
            }
            Expr::Select { then, .. } => self.infer(then),
            Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => scalar(*to),
            Expr::Math {
                func: MathFn::SinCos,
                args,
            } => Some(Type::Vector {
                elem: self.infer(args.first()?).and_then(scalar_type)?,
                width: VectorWidth::W2,
            }),
            Expr::Math { args, .. } => args.first().and_then(|a| self.infer(a)),
            Expr::Load { from, width, .. } => {
                let elem = self.place_type(from)?;
                let elem = if matches!(elem, S::Bf16 | S::F16) {
                    S::F32
                } else {
                    elem
                };
                match width {
                    crate::types::AccessWidth::W1 => scalar(elem),
                    crate::types::AccessWidth::W2 => Some(Type::Vector {
                        elem,
                        width: VectorWidth::W2,
                    }),
                    crate::types::AccessWidth::W4 => Some(Type::Vector {
                        elem,
                        width: VectorWidth::W4,
                    }),
                }
            }
            Expr::PackedLoad { .. } => scalar(S::U32),
            Expr::IntDot { .. } => scalar(S::I32),
            Expr::FloatFromBits { .. } => scalar(S::F32),
            Expr::FloatToBits { .. } => scalar(S::U32),
            Expr::Extract { vector, .. } => match self.infer(vector)? {
                Type::Vector { elem, .. } => scalar(elem),
                _ => scalar(S::U32),
            },
            Expr::Dot { a, .. } => match self.infer(a)? {
                Type::Vector { elem, .. } => scalar(elem),
                t => Some(t),
            },
            Expr::MulHi(a, _) => self.infer(a),
            Expr::Decimal { op, .. } => {
                if matches!(
                    op,
                    crate::ir::DecimalOp::IsBad | crate::ir::DecimalOp::Compare(_)
                ) {
                    scalar(S::Bool)
                } else {
                    Some(Type::Decimal128)
                }
            }
            Expr::SubgroupBroadcast { value, .. } | Expr::SubgroupShuffle { value, .. } => {
                self.infer(value)
            }
            Expr::WorkgroupBroadcast { value } => self.infer(value),
            Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. } => scalar(S::U32),
            Expr::SlabOriginOf(_) => Some(Type::Vector {
                elem: S::U64,
                width: crate::types::VectorWidth::W2,
            }),
            Expr::RangeOf(_) => Some(Type::Vector {
                elem: S::U32,
                width: crate::types::VectorWidth::W2,
            }),
            Expr::Pack { lanes } => {
                let mut typed = Vec::with_capacity(lanes.len());
                for lane in lanes {
                    typed.push(self.infer(lane)?);
                }
                let width = match typed.len() {
                    2 => crate::types::VectorWidth::W2,
                    4 => crate::types::VectorWidth::W4,
                    _ => return None,
                };
                let Type::Scalar(elem) = typed[0] else {
                    return None;
                };
                (typed.iter().all(|lane| lane == &typed[0])).then_some(Type::Vector { elem, width })
            }
        }
    }
    fn place_type(&self, p: &Place) -> Option<S> {
        if p.space() != crate::ir::MemorySpace::Global {
            return self
                .local_places
                .get(&(p.space(), p.name().to_owned()))
                .copied();
        }
        let n = p.name();
        self.params.iter().find_map(|param| {
            if let crate::param::Param::Buffer {
                name,
                elem: crate::types::ElemType::Value(Type::Scalar(s)),
                ..
            } = param
            {
                (name == n).then_some(*s)
            } else {
                None
            }
        })
    }
    fn block(&mut self, block: Block) -> Result<Block, LegalizeError> {
        let mut out = Vec::new();
        let mut marks = Vec::new();
        for stmt in block {
            match stmt {
                Stmt::Let { var, value } => {
                    let (pre, value) = self.expr(value)?;
                    out.extend(pre);
                    if let Some(t) = self.infer(&value) {
                        self.vars.insert(var, t);
                    }
                    self.facts.pin_let(var, &value);
                    out.push(Stmt::Let { var, value });
                }
                Stmt::Var { var, ty } => {
                    self.vars.insert(var, ty.clone());
                    out.push(Stmt::Var { var, ty });
                }
                Stmt::Assign { var, value } => {
                    let (pre, value) = self.expr(value)?;
                    out.extend(pre);
                    if matches!(self.facts.range(&value), (Some(lo), Some(hi)) if lo == hi) {
                        self.facts.record_flow_assign(var, &value);
                    } else {
                        self.facts.invalidate_flow_var(var);
                    }
                    out.push(Stmt::Assign { var, value });
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                } => {
                    // Legalization can materialize checked subexpressions into fresh
                    // locals. Keep the source guard too, so facts about the original
                    // expression survive that materialization. Memory reads cannot be
                    // reused this way across stores in an arm.
                    let source_cond = stable_predicate(&cond).then(|| cond.clone());
                    let (pre, cond) = self.expr(cond)?;
                    out.extend(pre);
                    let old = self.vars.clone();

                    let pre_flow = self.facts.snapshot_flow();
                    let source_mark = source_cond
                        .as_ref()
                        .map(|c| self.facts.push_flow_guard(c, true));
                    let then_mark = self.facts.push_flow_guard(&cond, true);
                    let then_block = self.block(then_block)?;
                    self.facts.pop_guards(then_mark);
                    if let Some(mark) = source_mark {
                        self.facts.pop_guards(mark);
                    }
                    self.facts.restore_flow(pre_flow);

                    self.vars = old.clone();
                    let pre_flow = self.facts.snapshot_flow();
                    let source_mark = source_cond
                        .as_ref()
                        .map(|c| self.facts.push_flow_guard(c, false));
                    let else_mark = self.facts.push_flow_guard(&cond, false);
                    let else_block = self.block(else_block)?;
                    self.facts.pop_guards(else_mark);
                    if let Some(mark) = source_mark {
                        self.facts.pop_guards(mark);
                    }
                    self.facts.restore_flow(pre_flow);
                    self.vars = old;

                    if crate::range::block_exits_arm(&then_block)
                        && !crate::range::block_exits_arm(&else_block)
                    {
                        if let Some(source) = &source_cond {
                            marks.push(self.facts.push_flow_guard(source, false));
                        }
                        marks.push(self.facts.push_flow_guard(&cond, false));
                        self.facts.invalidate_assigned_in(&else_block);
                    } else if crate::range::block_exits_arm(&else_block)
                        && !crate::range::block_exits_arm(&then_block)
                    {
                        if let Some(source) = &source_cond {
                            marks.push(self.facts.push_flow_guard(source, true));
                        }
                        marks.push(self.facts.push_flow_guard(&cond, true));
                        self.facts.invalidate_assigned_in(&then_block);
                    } else {
                        self.facts.invalidate_assigned_in(&then_block);
                        self.facts.invalidate_assigned_in(&else_block);
                    }

                    out.push(Stmt::If {
                        cond,
                        then_block,
                        else_block,
                    });
                }
                Stmt::Store {
                    target,
                    value,
                    width,
                    policy,
                    align,
                } => {
                    let (pre_idx, idx) = self.expr(target.index().clone())?;
                    let target = replace_index(target, idx);
                    out.extend(pre_idx);
                    let (pre, value) = self.expr_landing(value, true)?;
                    out.extend(pre);
                    let from = self.infer(&value).and_then(scalar_type);
                    let to = self.place_type(&target);
                    if let (Some(from), Some(to)) = (from, to) {
                        if integer(from) && integer(to) {
                            match policy.kind() {
                                StorePolicyKind::Plain if !fits(from, to) => {
                                    return Err(LegalizeError::PlainStoreMayOverflow { from, to });
                                }
                                StorePolicyKind::Saturating => {
                                    let value = self.clamp(value, from, to, policy.bounds());
                                    out.push(Stmt::Store {
                                        target,
                                        value,
                                        width,
                                        policy: StorePolicy::Plain,
                                        align,
                                    });
                                    continue;
                                }
                                StorePolicyKind::Trapping => {
                                    // No fault can be observed if the whole value
                                    // interval fits the effective cell range. Keep
                                    // evaluation at the store and state the narrowing.
                                    if effective_range(to, policy.bounds()).is_some_and(
                                        |(lo, hi)| self.facts.proven_in(&value, lo, hi),
                                    ) {
                                        out.push(Stmt::Store {
                                            target,
                                            value: convert_carrier(value, from, to),
                                            width,
                                            policy: StorePolicy::Plain,
                                            align,
                                        });
                                        continue;
                                    }
                                    let (check, source) =
                                        self.store_range_check(value, from, to, policy.bounds());
                                    out.push(Stmt::Let {
                                        var: source.0,
                                        value: source.1,
                                    });
                                    out.push(Stmt::If {
                                        cond: check,
                                        then_block: vec![Stmt::Fault(crate::ir::FaultRecord {
                                            code: FAULT_FATAL_ARITHMETIC,
                                            detail: None,
                                        })],
                                        else_block: vec![],
                                    });
                                    out.push(Stmt::Store {
                                        target,
                                        value: Expr::Var(source.0),
                                        width,
                                        policy: StorePolicy::Plain,
                                        align,
                                    });
                                    continue;
                                }
                                StorePolicyKind::Wrapping if policy.bounds().is_some() => {
                                    if effective_range(to, policy.bounds())
                                        == crate::semantics::integer_range(to)
                                    {
                                        out.push(Stmt::Store {
                                            target,
                                            value,
                                            width,
                                            policy: StorePolicy::Wrapping,
                                            align,
                                        });
                                        continue;
                                    }
                                    return Err(LegalizeError::UnsupportedNumeric {
                                        operation: "ranged wrapping store".into(),
                                    });
                                }
                                _ => {}
                            }
                        } else if policy.kind() == StorePolicyKind::Trapping
                            && matches!(from, S::F32 | S::F64)
                            && matches!(to, S::F32 | S::F64 | S::Bf16 | S::F16)
                        {
                            let var = self.fresh();
                            self.vars.insert(var, Type::Scalar(from));
                            let check = self.nonfinite_check(Expr::Var(var), from, to);
                            out.push(Stmt::Let { var, value });
                            out.push(Stmt::If {
                                cond: check,
                                then_block: vec![Stmt::Fault(crate::ir::FaultRecord {
                                    code: FAULT_FATAL_ARITHMETIC,
                                    detail: None,
                                })],
                                else_block: vec![],
                            });
                            out.push(Stmt::Store {
                                target,
                                value: Expr::Var(var),
                                width,
                                policy: StorePolicy::Plain,
                                align,
                            });
                            continue;
                        }
                    }
                    out.push(Stmt::Store {
                        target,
                        value,
                        width,
                        policy,
                        align,
                    });
                }
                Stmt::For {
                    var,
                    from,
                    to,
                    step,
                    law,
                    body,
                } => {
                    let (p, from) = self.expr(from)?;
                    out.extend(p);
                    let (p, to) = self.expr(to)?;
                    out.extend(p);
                    let old = self.vars.clone();
                    if let Some(t) = self.infer(&from) {
                        self.vars.insert(var, t);
                    }
                    let pre_flow = self.facts.snapshot_flow();
                    self.facts.invalidate_assigned_in(&body);
                    let loop_mark = self.facts.push_for_guard(var, &from, &to);
                    let body = self.block(body)?;
                    self.facts.pop_guards(loop_mark);
                    self.facts.restore_flow(pre_flow);
                    self.facts.invalidate_assigned_in(&body);
                    self.facts.invalidate_flow_var(var);
                    self.vars = old;
                    out.push(Stmt::For {
                        var,
                        from,
                        to,
                        step,
                        law,
                        body,
                    });
                }
                Stmt::Loop { body } => {
                    let old = self.vars.clone();
                    let pre_flow = self.facts.snapshot_flow();
                    self.facts.invalidate_assigned_in(&body);
                    let body = self.block(body)?;
                    self.facts.restore_flow(pre_flow);
                    self.facts.invalidate_assigned_in(&body);
                    self.vars = old;
                    out.push(Stmt::Loop { body });
                }
                other => out.extend(self.misc_stmt(other)?),
            }
        }
        for mark in marks.into_iter().rev() {
            self.facts.pop_guards(mark);
        }
        Ok(out)
    }
    fn misc_stmt(&mut self, s: Stmt) -> Result<Block, LegalizeError> {
        match s {
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                scope,
                order,
                result,
            } => {
                let (mut pre, target) = self.lower_place(target)?;
                let (p, value) = self.expr(value)?;
                pre.extend(p);
                let expected = if let Some(e) = expected {
                    let (p, e) = self.expr(e)?;
                    pre.extend(p);
                    Some(e)
                } else {
                    None
                };
                if let Some(v) = result {
                    self.facts.invalidate_flow_var(v);
                }
                if let (Some(v), Some(ty)) = (result, self.place_type(&target)) {
                    self.vars.insert(v, Type::Scalar(ty));
                }
                pre.push(Stmt::Atomic {
                    op,
                    target,
                    value,
                    expected,
                    scope,
                    order,
                    result,
                });
                Ok(pre)
            }
            Stmt::Fault(mut record) => {
                let mut pre = vec![];
                if let Some(e) = record.detail.take() {
                    let (p, e) = self.expr(e)?;
                    pre.extend(p);
                    record.detail = Some(e)
                }
                pre.push(Stmt::Fault(record));
                Ok(pre)
            }
            Stmt::FragFill { frag, spec, value } => {
                let (p, value) = self.expr(value)?;
                let mut out = p;
                out.push(Stmt::FragFill { frag, spec, value });
                Ok(out)
            }
            Stmt::FragLoad {
                frag,
                spec,
                from,
                pitch,
                transpose,
            } => {
                let (mut pre, from) = self.lower_place(from)?;
                let (p, pitch) = self.expr(pitch)?;
                pre.extend(p);
                pre.push(Stmt::FragLoad {
                    frag,
                    spec,
                    from,
                    pitch,
                    transpose,
                });
                Ok(pre)
            }
            Stmt::FragStore {
                frag,
                to,
                pitch,
                epilogue,
            } => {
                let (mut pre, to) = self.lower_place(to)?;
                let (p, pitch) = self.expr(pitch)?;
                pre.extend(p);
                let epilogue = match epilogue {
                    Some(epilogue) => Some(self.lower_epilogue(epilogue, &mut pre)?),
                    None => None,
                };
                pre.push(Stmt::FragStore {
                    frag,
                    to,
                    pitch,
                    epilogue,
                });
                Ok(pre)
            }
            Stmt::Matmul2d {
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
            } => {
                let (mut pre, a) = self.lower_place(a)?;
                let (p, b) = self.lower_place(b)?;
                pre.extend(p);
                let (p, c) = self.lower_place(c)?;
                pre.extend(p);
                let (p, m) = self.expr(m)?;
                pre.extend(p);
                let (p, n) = self.expr(n)?;
                pre.extend(p);
                let (p, k) = self.expr(k)?;
                pre.extend(p);
                let (p, tile_row) = self.expr(tile_row)?;
                pre.extend(p);
                let (p, tile_col) = self.expr(tile_col)?;
                pre.extend(p);
                pre.push(Stmt::Matmul2d {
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
                Ok(pre)
            }
            Stmt::Fold(mut fold) => {
                let old = self.vars.clone();
                self.vars.insert(fold.domain.index, Type::Scalar(S::U32));
                let (p, e) = self.expr(*fold.domain.elem)?;
                if !p.is_empty() {
                    return Err(LegalizeError::UnsupportedNumeric {
                        operation: "checked arithmetic in a fold element".into(),
                    });
                }
                fold.domain.elem = Box::new(e);
                self.vars = old;
                self.vars.insert(fold.result, Type::Scalar(fold.ty));
                self.facts.invalidate_flow_var(fold.result);
                Ok(vec![Stmt::Fold(fold)])
            }
            Stmt::Scan(mut scan) => {
                let old = self.vars.clone();
                self.vars.insert(scan.domain.index, Type::Scalar(S::U32));
                let (p, e) = self.expr(*scan.domain.elem)?;
                if !p.is_empty() {
                    return Err(LegalizeError::UnsupportedNumeric {
                        operation: "checked arithmetic in a scan element".into(),
                    });
                }
                scan.domain.elem = Box::new(e);
                self.vars = old;
                let (mut p, output) = self.lower_place(scan.output)?;
                scan.output = output;
                p.push(Stmt::Scan(scan));
                Ok(p)
            }
            other => Ok(vec![other]),
        }
    }
    fn lower_place(&mut self, p: Place) -> Result<(Block, Place), LegalizeError> {
        let (preamble, index) = self.expr(p.index().clone())?;
        Ok((preamble, replace_index(p, index)))
    }
    fn lower_epilogue(
        &mut self,
        epilogue: FragEpilogue,
        pre: &mut Block,
    ) -> Result<FragEpilogue, LegalizeError> {
        Ok(match epilogue {
            FragEpilogue::Bias { place } => {
                let (p, place) = self.lower_place(place)?;
                pre.extend(p);
                FragEpilogue::Bias { place }
            }
            FragEpilogue::BiasSilu { place } => {
                let (p, place) = self.lower_place(place)?;
                pre.extend(p);
                FragEpilogue::BiasSilu { place }
            }
            FragEpilogue::Silu => FragEpilogue::Silu,
            FragEpilogue::ScaledResidual { residual, scale } => {
                let (p, residual) = self.lower_place(residual)?;
                pre.extend(p);
                let (p, scale) = self.expr(scale)?;
                pre.extend(p);
                FragEpilogue::ScaledResidual { residual, scale }
            }
            FragEpilogue::PairedSwiGLU {
                gate,
                bias_a,
                bias_b,
            } => FragEpilogue::PairedSwiGLU {
                gate,
                bias_a: self.lower_optional_place(bias_a, pre)?,
                bias_b: self.lower_optional_place(bias_b, pre)?,
            },
            FragEpilogue::PairedGlu {
                gate,
                bias_a,
                bias_b,
            } => FragEpilogue::PairedGlu {
                gate,
                bias_a: self.lower_optional_place(bias_a, pre)?,
                bias_b: self.lower_optional_place(bias_b, pre)?,
            },
        })
    }
    fn lower_optional_place(
        &mut self,
        place: Option<Place>,
        pre: &mut Block,
    ) -> Result<Option<Place>, LegalizeError> {
        match place {
            Some(place) => {
                let (p, place) = self.lower_place(place)?;
                pre.extend(p);
                Ok(Some(place))
            }
            None => Ok(None),
        }
    }
    fn expr(&mut self, e: Expr) -> Result<(Block, Expr), LegalizeError> {
        self.expr_landing(e, false)
    }
    fn expr_landing(&mut self, e: Expr, landing: bool) -> Result<(Block, Expr), LegalizeError> {
        match e {
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } if matches!(to, S::I32 | S::U32)
                && matches!(policy, StorePolicy::Plain | StorePolicy::Wrapping) =>
            {
                let (pre, value) = self.index_expr(*value, to)?;
                Ok((
                    pre,
                    Expr::Convert {
                        value: Box::new(value),
                        to,
                        policy,
                        rounding,
                    },
                ))
            }
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => {
                let (pre, value) = self.expr_landing(*value, true)?;
                let from = self.infer(&value).and_then(scalar_type);
                if policy.kind() == StorePolicyKind::Trapping
                    && let Some(from) = from
                {
                    return Err(LegalizeError::TrappingConversion { from, to });
                }
                if policy.kind() == StorePolicyKind::Saturating
                    && from.is_some_and(integer)
                    && integer(to)
                {
                    let Some(source) = from else {
                        return Ok((
                            pre,
                            Expr::Convert {
                                value: Box::new(value),
                                to,
                                policy,
                                rounding,
                            },
                        ));
                    };
                    if fits_range(source, to, policy.bounds()) {
                        return Ok((
                            pre,
                            Expr::Convert {
                                value: Box::new(value),
                                to,
                                policy: StorePolicy::Plain,
                                rounding,
                            },
                        ));
                    }
                    let value = self.clamp(value, source, to, policy.bounds());
                    return Ok((
                        pre,
                        Expr::Convert {
                            value: Box::new(value),
                            to,
                            policy: StorePolicy::Plain,
                            rounding,
                        },
                    ));
                }
                Ok((
                    pre,
                    Expr::Convert {
                        value: Box::new(value),
                        to,
                        policy,
                        rounding,
                    },
                ))
            }
            Expr::Math {
                func: MathFn::Abs,
                args,
            } if args.len() == 1
                && self
                    .infer(&args[0])
                    .and_then(scalar_type)
                    .is_some_and(unsigned_integer) =>
            {
                self.expr(args[0].clone())
            }
            Expr::Unary(UnaryOp::Neg, a) => {
                let (pre, a) = self.expr(*a)?;
                if let Expr::Const(Constant::Int { ty, value }) = &a
                    && let Some(value) = value.checked_neg()
                    && crate::semantics::integer_range(*ty)
                        .is_some_and(|(lo, hi)| (lo..=hi).contains(&value))
                {
                    return Ok((pre, int_const(value, *ty)));
                }
                Ok((pre, Expr::Unary(UnaryOp::Neg, Box::new(a))))
            }
            Expr::Arith(op @ (ArithOp::And | ArithOp::Or), a, b) => self.lazy_bool(op, *a, *b),
            Expr::Compare(op, a, b) => {
                let (mut pre, a) = self.expr(*a)?;
                let (p, b) = self.expr(*b)?;
                pre.extend(p);
                let ta = self.infer(&a).and_then(scalar_type);
                let tb = self.infer(&b).and_then(scalar_type);
                if let (Some(ta), Some(tb)) = (ta, tb)
                    && integer(ta)
                    && integer(tb)
                {
                    if (ta == S::U64) != (tb == S::U64) {
                        // A mixed u64 comparison has defined relational semantics but no
                        // common signed carrier; leave the typed pair intact for its printer.
                        return Ok((pre, Expr::Compare(op, Box::new(a), Box::new(b))));
                    }
                    if ta != tb || is_narrow(ta) {
                        let a = convert_carrier(a, ta, S::I64);
                        let b = convert_carrier(b, tb, S::I64);
                        return Ok((pre, Expr::Compare(op, Box::new(a), Box::new(b))));
                    }
                }
                Ok((pre, Expr::Compare(op, Box::new(a), Box::new(b))))
            }
            Expr::Arith(op, a, b) => self.arithmetic(op, *a, *b, landing),
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                let (mut pre, cond) = self.expr(*cond)?;
                let (tp, t) = self.expr(*then)?;
                let (ep, e) = self.expr(*otherwise)?;
                if tp.is_empty() && ep.is_empty() {
                    return Ok((
                        pre,
                        Expr::Select {
                            cond: Box::new(cond),
                            then: Box::new(t),
                            otherwise: Box::new(e),
                        },
                    ));
                }
                let ty = self.infer(&t).unwrap_or(Type::Scalar(S::I64));
                let var = self.fresh();
                self.vars.insert(var, ty.clone());
                pre.push(Stmt::Var { var, ty });
                pre.push(Stmt::If {
                    cond,
                    then_block: {
                        let mut x = tp;
                        x.push(Stmt::Assign { var, value: t });
                        x
                    },
                    else_block: {
                        let mut x = ep;
                        x.push(Stmt::Assign { var, value: e });
                        x
                    },
                });
                Ok((pre, Expr::Var(var)))
            }
            other => self.children(other),
        }
    }
    fn arithmetic(
        &mut self,
        op: ArithOp,
        a: Expr,
        b: Expr,
        landing: bool,
    ) -> Result<(Block, Expr), LegalizeError> {
        let (mut pre, a) = self.expr(a)?;
        let (pb, b) = self.expr(b)?;
        pre.extend(pb);
        let ta = self.infer(&a).and_then(scalar_type);
        let tb = self.infer(&b).and_then(scalar_type);
        if !ta.is_some_and(integer) || !tb.is_some_and(integer) {
            return Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))));
        }
        let (Some(ta), Some(tb)) = (ta, tb) else {
            return Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))));
        };
        if op == ArithOp::Shl
            && let (
                Expr::Const(Constant::Int { value: left, .. }),
                Expr::Const(Constant::Int { value: right, .. }),
            ) = (&a, &b)
            && *right >= 0
        {
            let value = if *left == 0 {
                Some(0)
            } else if *right < 64 {
                left.checked_shl(*right as u32)
            } else {
                None
            };
            if let Some(value) = value
                && crate::semantics::integer_range(ta)
                    .is_some_and(|(min, max)| min <= value && value <= max)
            {
                return Ok((pre, int_const(value, ta)));
            }
        }
        match op {
            // Ring arithmetic reduces to a 64-bit word, so an operand under
            // 64 bits widens and no check applies: every result is a word.
            ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul => {
                let carrier = if ta == S::U64 || tb == S::U64 {
                    if ta != tb {
                        return Err(LegalizeError::U64Mixed {
                            operation: op.name().to_owned(),
                            other: if ta == S::U64 { tb } else { ta },
                        });
                    }
                    S::U64
                } else {
                    S::I64
                };
                let a = convert_carrier(a, ta, carrier);
                let b = convert_carrier(b, tb, carrier);
                Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))))
            }
            // A shift count keeps its own type: only the shifted value has to
            // be a legal carrier, and a shift never mixes u64 carriers.
            ArithOp::Shr => {
                let u32_count_in_width = ta == S::U32
                    && matches!(&b, Expr::Const(Constant::Int { value, .. }) if (0..32).contains(value));
                let a = if is_narrow(ta) && !u32_count_in_width {
                    convert_carrier(a, ta, S::I64)
                } else {
                    a
                };
                Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))))
            }
            ArithOp::WrapShl => {
                let a = if matches!(ta, S::I64 | S::U64) {
                    a
                } else {
                    convert_carrier(a, ta, S::I64)
                };
                Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))))
            }
            // A u32 mask cannot set bits outside its own carrier.
            ArithOp::BitAnd if ta == S::U32 && tb == S::U32 => {
                Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))))
            }
            // An exact shift is checked: a value shifted out of the carrier is
            // a fatal arithmetic fault, not a wrapped word.
            ArithOp::Shl => {
                let carrier = if ta == S::U64 { S::U64 } else { S::I64 };
                let a = convert_carrier(a, ta, carrier);
                let b = convert_carrier(b, tb, carrier);
                let (av, bv) = self.bind_pair(&mut pre, carrier, a, b);
                pre.push(Stmt::If {
                    cond: Expr::Overflows {
                        op: WordOp::Shl,
                        carrier,
                        a: Box::new(Expr::Var(av)),
                        b: Box::new(Expr::Var(bv)),
                    },
                    then_block: vec![arithmetic_fault()],
                    else_block: vec![],
                });
                Ok((
                    pre,
                    Expr::Arith(op, Box::new(Expr::Var(av)), Box::new(Expr::Var(bv))),
                ))
            }
            // Division and remainder retain same-type i32 or u32 operands and
            // otherwise use a signed 64-bit carrier. A signed division at
            // `i64::MIN / -1` has no carrier value, so it is checked first.
            ArithOp::Div | ArithOp::Rem => {
                let carrier = if ta == S::U64 || tb == S::U64 {
                    if ta != tb {
                        return Err(LegalizeError::U64Mixed {
                            operation: op.name().to_owned(),
                            other: if ta == S::U64 { tb } else { ta },
                        });
                    }
                    S::U64
                } else if ta == tb && matches!(ta, S::I32 | S::U32) {
                    ta
                } else {
                    S::I64
                };
                let a = convert_carrier(a, ta, carrier);
                let b = convert_carrier(b, tb, carrier);
                let (a_lo, a_hi) = self.facts.range(&a);
                let (b_lo, b_hi) = self.facts.range(&b);
                let can_be_min = !a_lo.is_some_and(|lo| lo > i128::from(i64::MIN))
                    && !a_hi.is_some_and(|hi| hi < i128::from(i64::MIN));
                let can_be_minus_one =
                    !b_lo.is_some_and(|lo| lo > -1) && !b_hi.is_some_and(|hi| hi < -1);
                if op == ArithOp::Div && carrier == S::I64 && can_be_min && can_be_minus_one {
                    let (av, bv) = self.bind_pair(&mut pre, carrier, a, b);
                    let low = int_const(i128::from(i64::MIN), S::I64);
                    let minus_one = int_const(-1, S::I64);
                    pre.push(Stmt::If {
                        cond: Expr::Arith(
                            ArithOp::And,
                            Box::new(Expr::compare(CompareOp::Eq, Expr::Var(av), low)),
                            Box::new(Expr::compare(CompareOp::Eq, Expr::Var(bv), minus_one)),
                        ),
                        then_block: vec![arithmetic_fault()],
                        else_block: vec![],
                    });
                    return Ok((
                        pre,
                        Expr::Arith(op, Box::new(Expr::Var(av)), Box::new(Expr::Var(bv))),
                    ));
                }
                Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))))
            }
            // Exact +, - and * keep their carrier rules; a u64 carrier is
            // checked as well, since its exact result can leave u64.
            ArithOp::Add | ArithOp::Sub | ArithOp::Mul => {
                let carrier = if ta == S::U64 || tb == S::U64 {
                    if ta != tb {
                        return Err(LegalizeError::U64Mixed {
                            operation: op.name().to_owned(),
                            other: if ta == S::U64 { tb } else { ta },
                        });
                    }
                    S::U64
                } else if landing && op == ArithOp::Mul && ta == S::U32 && tb == S::U32 {
                    S::U64
                } else if ta == tb && matches!(ta, S::I32 | S::U32) {
                    S::I64
                } else if ta == tb && !is_narrow(ta) {
                    ta
                } else {
                    S::I64
                };
                let checked = match carrier {
                    S::I64 => can_overflow_signed_64(op, ta, tb),
                    S::U64 => ta == S::U64 || tb == S::U64,
                    _ => false,
                };
                // Stage facts omit body-wide checked-variable bounds and track
                // dominating flow guards as legalization walks blocks, so an
                // interval proven here holds at this point without circularity.
                let proven = checked
                    && crate::semantics::integer_range(carrier).is_some_and(|(lo, hi)| {
                        self.facts.proven_in(
                            &Expr::Arith(op, Box::new(a.clone()), Box::new(b.clone())),
                            lo,
                            hi,
                        )
                    });
                let a = convert_carrier(a, ta, carrier);
                let b = convert_carrier(b, tb, carrier);
                if !checked || proven {
                    return Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))));
                }
                let (av, bv) = self.bind_pair(&mut pre, carrier, a, b);
                pre.push(Stmt::If {
                    cond: Expr::Overflows {
                        op: match op {
                            ArithOp::Add => WordOp::Add,
                            ArithOp::Sub => WordOp::Sub,
                            _ => WordOp::Mul,
                        },
                        carrier,
                        a: Box::new(Expr::Var(av)),
                        b: Box::new(Expr::Var(bv)),
                    },
                    then_block: vec![arithmetic_fault()],
                    else_block: vec![],
                });
                Ok((
                    pre,
                    Expr::Arith(op, Box::new(Expr::Var(av)), Box::new(Expr::Var(bv))),
                ))
            }
            _ => {
                let carrier = if ta == S::U64 || tb == S::U64 {
                    if ta != tb {
                        return Err(LegalizeError::U64Mixed {
                            operation: op.name().to_owned(),
                            other: if ta == S::U64 { tb } else { ta },
                        });
                    }
                    S::U64
                } else if ta == tb && !is_narrow(ta) {
                    ta
                } else {
                    S::I64
                };
                let a = convert_carrier(a, ta, carrier);
                let b = convert_carrier(b, tb, carrier);
                Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))))
            }
        }
    }
    /// Bind checked operands as carrier-typed locals, in source order.
    fn bind_pair(&mut self, pre: &mut Block, carrier: S, a: Expr, b: Expr) -> (VarId, VarId) {
        let av = self.fresh();
        let bv = self.fresh();
        self.vars.insert(av, Type::Scalar(carrier));
        self.vars.insert(bv, Type::Scalar(carrier));
        self.facts.pin_let(av, &a);
        self.facts.pin_let(bv, &b);
        pre.push(Stmt::Let { var: av, value: a });
        pre.push(Stmt::Let { var: bv, value: b });
        (av, bv)
    }
    fn lazy_bool(&mut self, op: ArithOp, a: Expr, b: Expr) -> Result<(Block, Expr), LegalizeError> {
        let (mut pre, a) = self.expr(a)?;
        let (bp, b) = self.expr(b)?;
        if bp.is_empty() {
            return Ok((pre, Expr::Arith(op, Box::new(a), Box::new(b))));
        }
        let var = self.fresh();
        self.vars.insert(var, Type::Scalar(S::Bool));
        pre.push(Stmt::Var {
            var,
            ty: Type::Scalar(S::Bool),
        });
        let (then_block, else_block) = if op == ArithOp::And {
            (
                with_assign(bp, var, b),
                vec![Stmt::Assign {
                    var,
                    value: Expr::Const(Constant::Bool(false)),
                }],
            )
        } else {
            (
                vec![Stmt::Assign {
                    var,
                    value: Expr::Const(Constant::Bool(true)),
                }],
                with_assign(bp, var, b),
            )
        };
        pre.push(Stmt::If {
            cond: a,
            then_block,
            else_block,
        });
        Ok((pre, Expr::Var(var)))
    }
    fn index_expr(&mut self, e: Expr, to: S) -> Result<(Block, Expr), LegalizeError> {
        match e {
            Expr::Arith(op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul), a, b) => {
                let (mut pre, a) = self.index_expr(*a, to)?;
                let (b_pre, b) = self.index_expr(*b, to)?;
                pre.extend(b_pre);
                Ok((
                    pre,
                    Expr::Word {
                        op: match op {
                            ArithOp::Add => WordOp::Add,
                            ArithOp::Sub => WordOp::Sub,
                            _ => WordOp::Mul,
                        },
                        carrier: to,
                        a: Box::new(index_cast(a, to)),
                        b: Box::new(index_cast(b, to)),
                    },
                ))
            }
            other => self.expr(other),
        }
    }
    fn children(&mut self, e: Expr) -> Result<(Block, Expr), LegalizeError> {
        let mut p = vec![];
        let mut lower = |this: &mut Self, x: Expr| -> Result<Expr, LegalizeError> {
            let (q, y) = this.expr(x)?;
            p.extend(q);
            Ok(y)
        };
        let e = match e {
            Expr::Unary(o, a) => Expr::Unary(o, Box::new(lower(self, *a)?)),
            Expr::Fma(a, b, c) => Expr::Fma(
                Box::new(lower(self, *a)?),
                Box::new(lower(self, *b)?),
                Box::new(lower(self, *c)?),
            ),
            Expr::Compare(o, a, b) => {
                Expr::Compare(o, Box::new(lower(self, *a)?), Box::new(lower(self, *b)?))
            }
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => Expr::Convert {
                value: Box::new(lower(self, *value)?),
                to,
                policy,
                rounding,
            },
            Expr::Math { func, args } => Expr::Math {
                func,
                args: args
                    .into_iter()
                    .map(|x| lower(self, x))
                    .collect::<Result<_, _>>()?,
            },
            Expr::Load { from, width, align } => Expr::Load {
                from: map_place(self, from, &mut lower)?,
                width,
                align,
            },
            Expr::PackedLoad { from, width, align } => Expr::PackedLoad {
                from: map_place(self, from, &mut lower)?,
                width,
                align,
            },
            Expr::IntDot {
                a,
                b,
                acc,
                a_signed,
                b_signed,
            } => Expr::IntDot {
                a: Box::new(lower(self, *a)?),
                b: Box::new(lower(self, *b)?),
                acc: Box::new(lower(self, *acc)?),
                a_signed,
                b_signed,
            },
            Expr::Bitcast { value, to } => Expr::Bitcast {
                value: Box::new(lower(self, *value)?),
                to,
            },
            Expr::FloatFromBits { bits, format } => Expr::FloatFromBits {
                bits: Box::new(lower(self, *bits)?),
                format,
            },
            Expr::FloatToBits { value, format } => Expr::FloatToBits {
                value: Box::new(lower(self, *value)?),
                format,
            },
            Expr::Extract { vector, lane } => Expr::Extract {
                vector: Box::new(lower(self, *vector)?),
                lane,
            },
            Expr::Dot { a, b, width, order } => Expr::Dot {
                a: Box::new(lower(self, *a)?),
                b: Box::new(lower(self, *b)?),
                width,
                order,
            },
            Expr::MulHi(a, b) => {
                Expr::MulHi(Box::new(lower(self, *a)?), Box::new(lower(self, *b)?))
            }
            Expr::Decimal { op, args } => Expr::Decimal {
                op,
                args: args
                    .into_iter()
                    .map(|x| lower(self, x))
                    .collect::<Result<_, _>>()?,
            },
            Expr::SubgroupBroadcast { value, lane } => Expr::SubgroupBroadcast {
                value: Box::new(lower(self, *value)?),
                lane: Box::new(lower(self, *lane)?),
            },
            Expr::SubgroupShuffle { value, src_lane } => Expr::SubgroupShuffle {
                value: Box::new(lower(self, *value)?),
                src_lane: Box::new(lower(self, *src_lane)?),
            },
            Expr::WorkgroupBroadcast { value } => Expr::WorkgroupBroadcast {
                value: Box::new(lower(self, *value)?),
            },
            Expr::Arith(op, a, b) => {
                Expr::Arith(op, Box::new(lower(self, *a)?), Box::new(lower(self, *b)?))
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => Expr::Select {
                cond: Box::new(lower(self, *cond)?),
                then: Box::new(lower(self, *then)?),
                otherwise: Box::new(lower(self, *otherwise)?),
            },
            Expr::Word { op, carrier, a, b } => Expr::Word {
                op,
                carrier,
                a: Box::new(lower(self, *a)?),
                b: Box::new(lower(self, *b)?),
            },
            Expr::Overflows { op, carrier, a, b } => Expr::Overflows {
                op,
                carrier,
                a: Box::new(lower(self, *a)?),
                b: Box::new(lower(self, *b)?),
            },
            x => x,
        };
        Ok((p, e))
    }
    fn clamp(&mut self, v: Expr, from: S, to: S, bounds: Option<(i128, i128)>) -> Expr {
        let Some((lo, hi)) = effective_range(to, bounds) else {
            return v;
        };
        let Some((flo, fhi)) = crate::semantics::integer_range(from) else {
            return v;
        };
        if lo <= flo && hi >= fhi {
            return v;
        }
        let mut cur = v;
        if lo > flo {
            let low = int_const(lo, from);
            cur = Expr::Select {
                cond: Box::new(Expr::compare(CompareOp::Lt, cur.clone(), low.clone())),
                then: Box::new(low),
                otherwise: Box::new(cur),
            };
        }
        if hi < fhi {
            let high = int_const(hi, from);
            cur = Expr::Select {
                cond: Box::new(Expr::compare(CompareOp::Gt, cur.clone(), high.clone())),
                then: Box::new(high),
                otherwise: Box::new(cur),
            };
        }
        cur
    }
    fn store_range_check(
        &mut self,
        v: Expr,
        from: S,
        to: S,
        bounds: Option<(i128, i128)>,
    ) -> (Expr, (VarId, Expr)) {
        let var = self.fresh();
        self.vars.insert(var, Type::Scalar(from));
        let val = Expr::Var(var);
        let (Some((lo, hi)), Some((from_lo, from_hi))) = (
            effective_range(to, bounds),
            crate::semantics::integer_range(from),
        ) else {
            return (Expr::Const(Constant::Bool(false)), (var, v));
        };
        if lo > from_hi || hi < from_lo {
            return (Expr::Const(Constant::Bool(true)), (var, v));
        }
        let mut checks = Vec::new();
        if lo > from_lo {
            checks.push(Expr::compare(
                CompareOp::Lt,
                val.clone(),
                int_const(lo, from),
            ));
        }
        if hi < from_hi {
            checks.push(Expr::compare(
                CompareOp::Gt,
                val.clone(),
                int_const(hi, from),
            ));
        }
        let cond = checks
            .into_iter()
            .reduce(|a, b| Expr::Arith(ArithOp::Or, Box::new(a), Box::new(b)))
            .unwrap_or(Expr::Const(Constant::Bool(false)));
        (cond, (var, v))
    }
    fn nonfinite_check(&mut self, v: Expr, from: S, to: S) -> Expr {
        let max = if to == S::Bf16 {
            f64::from(f32::from_bits(0x7f7f_0000))
        } else if to == S::F16 {
            f64::from(f32::from_bits(0x477f_efff))
        } else if from == S::F32 {
            f64::from(f32::MAX)
        } else {
            f64::MAX
        };
        let hi = Expr::Const(Constant::Float {
            ty: from,
            value: max,
        });
        let lo = Expr::Const(Constant::Float {
            ty: from,
            value: -max,
        });
        let nan = Expr::compare(CompareOp::Ne, v.clone(), v.clone());
        let bounds = Expr::Arith(
            ArithOp::Or,
            Box::new(Expr::compare(CompareOp::Gt, v.clone(), hi)),
            Box::new(Expr::compare(CompareOp::Lt, v, lo)),
        );
        Expr::Arith(ArithOp::Or, Box::new(nan), Box::new(bounds))
    }
}

fn with_assign(mut b: Block, var: VarId, value: Expr) -> Block {
    b.push(Stmt::Assign { var, value });
    b
}
fn arithmetic_fault() -> Stmt {
    Stmt::Fault(crate::ir::FaultRecord {
        code: FAULT_FATAL_ARITHMETIC,
        detail: None,
    })
}
fn int_const(value: i128, ty: S) -> Expr {
    Expr::Const(Constant::Int { ty, value })
}
fn scalar_type(ty: Type) -> Option<S> {
    if let Type::Scalar(s) = ty {
        Some(s)
    } else {
        None
    }
}
fn integer(ty: S) -> bool {
    crate::semantics::integer_range(ty).is_some()
}
fn unsigned_integer(ty: S) -> bool {
    matches!(ty, S::U8 | S::U16 | S::U32 | S::U64)
}
fn is_narrow(ty: S) -> bool {
    matches!(ty, S::I8 | S::I16 | S::U8 | S::U16)
}
fn stable_predicate(expr: &Expr) -> bool {
    match expr {
        Expr::Compare(_, a, b) => guard_without_loads(a) && guard_without_loads(b),
        Expr::Arith(ArithOp::And | ArithOp::Or, a, b) => stable_predicate(a) && stable_predicate(b),
        Expr::Unary(UnaryOp::Not, value) => stable_predicate(value),
        _ => false,
    }
}

fn guard_without_loads(expr: &Expr) -> bool {
    match expr {
        Expr::Const(_)
        | Expr::Var(_)
        | Expr::ScalarOf(_)
        | Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::ExtentOf { .. } => true,
        Expr::Arith(_, a, b) | Expr::Compare(_, a, b) => {
            guard_without_loads(a) && guard_without_loads(b)
        }
        Expr::Unary(_, value) | Expr::Convert { value, .. } => guard_without_loads(value),
        _ => false,
    }
}

fn convert_carrier(e: Expr, from: S, to: S) -> Expr {
    if from == to {
        e
    } else {
        Expr::Convert {
            value: Box::new(e),
            to,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        }
    }
}
fn index_cast(e: Expr, to: S) -> Expr {
    if matches!(e,Expr::Const(Constant::Int{ty,..}) if ty==to) {
        e
    } else {
        Expr::Convert {
            value: Box::new(e),
            to,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        }
    }
}
fn can_overflow_signed_64(op: ArithOp, a: S, b: S) -> bool {
    match op {
        ArithOp::Add | ArithOp::Sub => matches!(a, S::I64 | S::U64) || matches!(b, S::I64 | S::U64),
        ArithOp::Mul => {
            matches!(a, S::I64 | S::U64)
                || matches!(b, S::I64 | S::U64)
                || (a == S::U32 && b == S::U32)
        }
        _ => false,
    }
}
fn effective_range(to: S, bounds: Option<(i128, i128)>) -> Option<(i128, i128)> {
    let (width_low, width_high) = crate::semantics::integer_range(to)?;
    let (low, high) = match bounds {
        Some((lo, hi)) => (width_low.max(lo), width_high.min(hi)),
        None => (width_low, width_high),
    };
    (low <= high).then_some((low, high))
}
fn fits_range(from: S, to: S, bounds: Option<(i128, i128)>) -> bool {
    let a = crate::semantics::integer_range(from);
    let b = effective_range(to, bounds);
    matches!((a, b), (Some((al, ah)), Some((bl, bh))) if al >= bl && ah <= bh)
}
fn fits(from: S, to: S) -> bool {
    fits_range(from, to, None)
}
fn replace_index(mut p: Place, index: Expr) -> Place {
    match &mut p {
        Place::Buffer { index: i, .. }
        | Place::Shared { index: i, .. }
        | Place::Private { index: i, .. }
        | Place::Scratch { index: i, .. } => **i = index,
    }
    p
}
fn map_place<'a, F>(s: &mut State<'a>, mut p: Place, f: &mut F) -> Result<Place, LegalizeError>
where
    F: FnMut(&mut State<'a>, Expr) -> Result<Expr, LegalizeError>,
{
    match &mut p {
        Place::Buffer { index, .. }
        | Place::Shared { index, .. }
        | Place::Private { index, .. }
        | Place::Scratch { index, .. } => **index = f(s, *index.clone())?,
    }
    Ok(p)
}

#[cfg(test)]
#[path = "legalize_test.rs"]
mod tests;
