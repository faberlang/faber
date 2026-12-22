//! Lexical type inference and operand validation. No MIR types enter here.
//!
//! Mutable walk state lives in [`TypingState`], a pure generic scope/mode/site
//! machine backed by deterministic ordered maps so lexical shadowing, fragment
//! spec consistency, and monotonic signed-64 overflow site tracking can be
//! verified by bounded model checking (`typing_proof_test.rs`).

use crate::fold::{Fold, FoldOp};
use crate::fragment::{FragId, FragmentSpec};
use crate::ir::{
    ArithOp, AtomicOp, Block, CompareOp, Constant, DecimalOp, Expr, MathFn, Place, Stmt,
    StorePolicy, UnaryOp, VarId,
};
use crate::param::{Access, Param};
use crate::program::{Determinism, Kernel, Program, Scratch};
use crate::scan::Scan;
use crate::semantics::{bits_width, integer_range};
use crate::types::{AccessWidth, ElemType, ScalarType, Type, VectorWidth};
use crate::validate::ValidationError;
use std::collections::{BTreeMap, BTreeSet};

/// Whether the type walk admits only raw KIR or also the legal-only nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum TypingMode {
    /// Raw KIR: [`Expr::Word`] and [`Expr::Overflows`] are refused by name
    /// ([`ValidationError::LegalOnlyNode`]).
    Raw,
    /// Legalized KIR: `Word` types as its carrier and `Overflows` as bool,
    /// with both operands exactly the carrier.
    Legal,
}

/// One lexical frame of variable and fragment bindings.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ScopeFrame<V, T, F, S> {
    vars: BTreeMap<V, T>,
    frags: BTreeMap<F, S>,
}

impl<V, T, F, S> ScopeFrame<V, T, F, S> {
    fn new() -> Self {
        Self {
            vars: BTreeMap::new(),
            frags: BTreeMap::new(),
        }
    }
}

/// Result of binding a fragment register tile in the active lexical scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FragmentBindOutcome<S> {
    /// Newly bound or matched the existing visible spec.
    Consistent,
    /// Rebound with a spec differing from an already visible binding.
    SpecChanged { previous: S, next: S },
}

/// Attempted to pop the root lexical scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScopeUnderflow;

/// Pure typing-walk state machine tracking lexical variable/fragment scopes,
/// mode (`Raw` vs `Legal`), and monotonic signed-64 overflow sites.
///
/// Field scope contract (inherit vs. scoped vs. monotonic):
/// - `mode`: immutable for the entire walk (inherited across every scope).
/// - `root` + `nested` (`vars`, `frags`): lexically scoped; entering a nested
///   frame inherits outer bindings and exiting restores the exact prior
///   environment. Separating `root` from `nested` makes an empty scope stack
///   unrepresentable by construction.
/// - `signed_sites`: monotonic across all scopes (never rolled back on scope
///   exit). Whether any exact signed-64 overflow site was seen is derived
///   directly from `!signed_sites.is_empty()` so no cached boolean can drift.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TypingState<V, T, F, S, Site = usize> {
    mode: TypingMode,
    root: ScopeFrame<V, T, F, S>,
    nested: Vec<ScopeFrame<V, T, F, S>>,
    signed_sites: BTreeMap<Site, &'static str>,
}

impl<V, T, F, S, Site> TypingState<V, T, F, S, Site>
where
    V: Ord,
    F: Ord,
    S: Copy + PartialEq,
    Site: Ord,
{
    pub(crate) fn new(mode: TypingMode) -> Self {
        Self {
            mode,
            root: ScopeFrame::new(),
            nested: Vec::new(),
            signed_sites: BTreeMap::new(),
        }
    }

    #[cfg(test)]
    pub(crate) const fn mode(&self) -> TypingMode {
        self.mode
    }

    pub(crate) const fn admits_legal_nodes(&self) -> bool {
        matches!(self.mode, TypingMode::Legal)
    }

    pub(crate) const fn widens_narrow_signed_neg(&self) -> bool {
        matches!(self.mode, TypingMode::Legal)
    }

    pub(crate) const fn widens_i32_div(&self) -> bool {
        matches!(self.mode, TypingMode::Legal)
    }

    #[cfg(test)]
    pub(crate) fn depth(&self) -> usize {
        1 + self.nested.len()
    }

    pub(crate) fn enter_scope(&mut self) {
        self.nested.push(ScopeFrame::new());
    }

    pub(crate) fn exit_scope(&mut self) -> Result<(), ScopeUnderflow> {
        self.nested.pop().map(|_| ()).ok_or(ScopeUnderflow)
    }

    fn current_frame_mut(&mut self) -> &mut ScopeFrame<V, T, F, S> {
        self.nested.last_mut().unwrap_or(&mut self.root)
    }

    pub(crate) fn bind_var(&mut self, var: V, ty: T) {
        self.current_frame_mut().vars.insert(var, ty);
    }

    pub(crate) fn lookup_var(&self, var: &V) -> Option<&T> {
        self.nested
            .iter()
            .rev()
            .find_map(|frame| frame.vars.get(var))
            .or_else(|| self.root.vars.get(var))
    }

    pub(crate) fn lookup_frag(&self, frag: &F) -> Option<&S> {
        self.nested
            .iter()
            .rev()
            .find_map(|frame| frame.frags.get(frag))
            .or_else(|| self.root.frags.get(frag))
    }

    pub(crate) fn bind_frag(&mut self, frag: F, spec: S) -> FragmentBindOutcome<S> {
        let previous = self.lookup_frag(&frag).copied();
        self.current_frame_mut().frags.insert(frag, spec);
        match previous {
            Some(old) if old != spec => FragmentBindOutcome::SpecChanged {
                previous: old,
                next: spec,
            },
            Some(_) | None => FragmentBindOutcome::Consistent,
        }
    }

    pub(crate) fn record_signed_site(&mut self, site: Site, detail: &'static str) {
        self.signed_sites.insert(site, detail);
    }

    pub(crate) fn has_signed_arithmetic_fault(&self) -> bool {
        !self.signed_sites.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn signed_sites(&self) -> &BTreeMap<Site, &'static str> {
        &self.signed_sites
    }

    pub(crate) fn into_signed_sites(self) -> BTreeMap<Site, &'static str> {
        self.signed_sites
    }

    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> TypingStateSnapshot<V, T, F, S, Site>
    where
        V: Clone,
        T: Clone,
        F: Clone,
        Site: Clone,
    {
        TypingStateSnapshot {
            mode: self.mode,
            root: self.root.clone(),
            nested: self.nested.clone(),
            signed_sites: self.signed_sites.clone(),
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TypingStateSnapshot<V, T, F, S, Site> {
    pub(crate) mode: TypingMode,
    pub(crate) root: ScopeFrame<V, T, F, S>,
    pub(crate) nested: Vec<ScopeFrame<V, T, F, S>>,
    pub(crate) signed_sites: BTreeMap<Site, &'static str>,
}

pub(crate) fn check(program: &Program, kernel: &Kernel, errors: &mut Vec<ValidationError>) {
    check_mode(program, kernel, TypingMode::Raw, errors);
}

pub(crate) fn check_mode(
    program: &Program,
    kernel: &Kernel,
    mode: TypingMode,
    errors: &mut Vec<ValidationError>,
) {
    let mut walk = Types::new(program.determinism, &program.scratch, kernel, mode, errors);
    walk.check_params();
    walk.check_storage_layouts();
    walk.check_private_initializers();
    for assumption in &kernel.assumptions {
        if let Some(actual) = walk.expr(assumption) {
            walk.require(
                actual == boolean(),
                "kernel assumption",
                &format!("expected {}, found {actual}", boolean()),
            );
        }
    }
    walk.block(&kernel.body);
}

/// Check a routine's ABI parameter layouts and identities by the same rules as kernels.
pub(crate) fn check_routine_params(
    program: &Program,
    call: &crate::program::RoutineCall,
    errors: &mut Vec<ValidationError>,
) {
    let kernel = Kernel {
        name: call.name.clone(),
        signature: call.params.clone(),
        params: call.params.clone(),
        domain: Default::default(),
        shared: Vec::new(),
        private: Vec::new(),
        body: Vec::new(),
        assumptions: Vec::new(),
    };
    let mut walk = Types::new(
        program.determinism,
        &program.scratch,
        &kernel,
        TypingMode::Raw,
        errors,
    );
    walk.check_params();
}

/// Whether the kernel's exact 64-bit signed `+`, `-` or `*` can leave the
/// signed word, and so needs the fault record a printer writes its fatal
/// arithmetic fault through.
pub(crate) fn signed_arithmetic_faults(kernel: &Kernel, scratch: &[Scratch]) -> bool {
    let mut errors = Vec::new();
    let mut walk = Types::new(
        Determinism::Bounded,
        scratch,
        kernel,
        TypingMode::Legal,
        &mut errors,
    );
    walk.block(&kernel.body);
    walk.state.has_signed_arithmetic_fault()
}

/// The expressions whose operands make exact arithmetic capable of leaving
/// the signed 64-bit word, paired with their capability-report detail.
pub(crate) fn signed_word_sites(
    kernel: &Kernel,
    scratch: &[Scratch],
) -> BTreeMap<usize, &'static str> {
    let mut errors = Vec::new();
    let mut walk = Types::new(
        Determinism::Bounded,
        scratch,
        kernel,
        TypingMode::Legal,
        &mut errors,
    );
    walk.block(&kernel.body);
    walk.state.into_signed_sites()
}

struct Types<'a> {
    determinism: Determinism,
    scratch: &'a [Scratch],
    kernel: &'a Kernel,
    errors: &'a mut Vec<ValidationError>,
    state: TypingState<VarId, Type, FragId, FragmentSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LegalWordKind {
    Word,
    Overflows,
}

impl LegalWordKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Word => "word",
            Self::Overflows => "overflows",
        }
    }

    fn result_type(self, carrier: ScalarType) -> Type {
        match self {
            Self::Word => carrier.into(),
            Self::Overflows => boolean(),
        }
    }
}

fn param_identity(param: &Param) -> String {
    match param {
        Param::Buffer { name, .. } => format!("buffer:{name}"),
        Param::Scalar { name, .. } => format!("scalar:{name}"),
        Param::Range { name } => format!("range:{name}"),
        Param::SlabOrigin { buffer } => format!("slab_origin:{buffer}"),
        Param::Constants { name, .. } => format!("constants:{name}"),
        Param::Extent { buffer, axis } => format!("extent:{buffer}:{axis}"),
    }
}

/// Capability detail for an exact `+`, `-` or `*` whose operand types can leave
/// the signed 64-bit word, or `None` when the types cannot overflow `i64`.
/// A pair of 32-bit or narrower operands cannot, except a `u32` product, whose
/// exact value can pass `i64::MAX`.
fn signed_64_overflow_detail(op: ArithOp, a: &Type, b: &Type) -> Option<&'static str> {
    let signed_word = |ty: &Type| matches!(ty, Type::Scalar(ScalarType::I64));
    let unsigned_32 = |ty: &Type| matches!(ty, Type::Scalar(ScalarType::U32));
    match op {
        ArithOp::Add if signed_word(a) || signed_word(b) => Some("i64 add"),
        ArithOp::Sub if signed_word(a) || signed_word(b) => Some("i64 sub"),
        ArithOp::Mul if unsigned_32(a) && unsigned_32(b) => Some("u32 mul"),
        ArithOp::Mul if signed_word(a) || signed_word(b) => Some("i64 mul"),
        ArithOp::Add
        | ArithOp::Sub
        | ArithOp::Mul
        | ArithOp::Div
        | ArithOp::Rem
        | ArithOp::BitAnd
        | ArithOp::BitOr
        | ArithOp::BitXor
        | ArithOp::Shl
        | ArithOp::Shr
        | ArithOp::And
        | ArithOp::Or
        | ArithOp::WrapAdd
        | ArithOp::WrapSub
        | ArithOp::WrapMul
        | ArithOp::WrapShl => None,
    }
}

fn type_interval(ty: &Type) -> Option<(i128, i128)> {
    match ty {
        Type::Scalar(scalar) => integer_range(*scalar),
        Type::Vector { .. } | Type::Record(_) | Type::Decimal128 => None,
    }
}

fn int_literal_value(expr: &Expr) -> Option<i128> {
    if let Expr::Const(Constant::Int { value, .. }) = expr {
        Some(*value)
    } else {
        None
    }
}

fn literal_interval_fits_i64(op: ArithOp, value: i128, other: &Type, literal_left: bool) -> bool {
    let Some((low, high)) = type_interval(other) else {
        return false;
    };
    let (low, high) = match op {
        ArithOp::Add => (low.checked_add(value), high.checked_add(value)),
        ArithOp::Sub if literal_left => (value.checked_sub(high), value.checked_sub(low)),
        ArithOp::Sub => (low.checked_sub(value), high.checked_sub(value)),
        ArithOp::Mul => (low.checked_mul(value), high.checked_mul(value)),
        ArithOp::Div
        | ArithOp::Rem
        | ArithOp::BitAnd
        | ArithOp::BitOr
        | ArithOp::BitXor
        | ArithOp::Shl
        | ArithOp::Shr
        | ArithOp::And
        | ArithOp::Or
        | ArithOp::WrapAdd
        | ArithOp::WrapSub
        | ArithOp::WrapMul
        | ArithOp::WrapShl => return false,
    };
    let (Some(low), Some(high)) = (low, high) else {
        return false;
    };
    low.min(high) >= i128::from(i64::MIN) && low.max(high) <= i128::from(i64::MAX)
}

/// Whether a site whose operands are typed `a` and `b` provably stays inside
/// the signed word because one operand is an integer literal and the other's
/// whole type range plus that literal does.
fn literal_keeps_signed_64(op: ArithOp, a: &Expr, a_ty: &Type, b: &Expr, b_ty: &Type) -> bool {
    match (int_literal_value(a), int_literal_value(b)) {
        (Some(value), _) => literal_interval_fits_i64(op, value, b_ty, true),
        (None, Some(value)) => literal_interval_fits_i64(op, value, a_ty, false),
        (None, None) => false,
    }
}

fn integer(ty: &Type) -> bool {
    matches!(ty, Type::Scalar(s) if integer_range(*s).is_some())
}

fn numeric(ty: &Type) -> bool {
    integer(ty) || matches!(ty, Type::Scalar(ScalarType::F32 | ScalarType::F64))
}

fn bits(ty: &Type) -> bool {
    matches!(ty, Type::Scalar(s) if bits_width(*s).is_some())
}

/// Whether `ty` is a storage-only 16-bit float (`f16` or `bf16`) or a vector of it.
fn is_brain(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Scalar(ScalarType::Bf16 | ScalarType::F16)
            | Type::Vector {
                elem: ScalarType::Bf16 | ScalarType::F16,
                ..
            }
    )
}

/// Whether `ty` is `f32` or `f64`, or a vector of one (`bf16` is storage only).
fn float_number(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Scalar(ScalarType::F32 | ScalarType::F64)
            | Type::Vector {
                elem: ScalarType::F32 | ScalarType::F64,
                ..
            }
    )
}

fn boolean() -> Type {
    ScalarType::Bool.into()
}

fn index_type() -> Type {
    ScalarType::U32.into()
}

/// Integers are exact between boundaries, so their nominal widths need not
/// agree. Float arithmetic keeps its precision; raw bits keep their width.
fn arithmetic_pair(a: &Type, b: &Type) -> bool {
    (integer(a) && integer(b)) || (a == b && numeric(a))
}

fn storable(source: &Type, dest: &Type) -> bool {
    source == dest
        || (integer(source) && integer(dest))
        || matches!((source, dest), (Type::Scalar(from), Type::Scalar(to)) if from.is_float() && to.is_float())
        || matches!(
            (source, dest),
            (
                Type::Vector {
                    elem: from,
                    width: source_width,
                },
                Type::Vector {
                    elem: to,
                    width: dest_width,
                },
            ) if source_width == dest_width && storable(&(*from).into(), &(*to).into())
        )
}

fn widened(ty: Type) -> Type {
    match ty {
        Type::Scalar(ScalarType::Bf16 | ScalarType::F16) => ScalarType::F32.into(),
        Type::Vector {
            elem: ScalarType::Bf16 | ScalarType::F16,
            width,
        } => Type::Vector {
            elem: ScalarType::F32,
            width,
        },
        other => other,
    }
}

fn widened_wide_access_elem(elem: ScalarType) -> ScalarType {
    if matches!(elem, ScalarType::F16 | ScalarType::Bf16) {
        ScalarType::F32
    } else {
        elem
    }
}

fn arith_domain_valid(op: ArithOp, a: &Type, b: &Type) -> bool {
    match op {
        ArithOp::And | ArithOp::Or => *a == boolean() && *b == boolean(),
        ArithOp::BitAnd | ArithOp::BitOr | ArithOp::BitXor => {
            (bits(a) && a == b) || (integer(a) && integer(b))
        }
        ArithOp::Shl | ArithOp::Shr => (bits(a) || integer(a)) && integer(b),
        ArithOp::WrapAdd
        | ArithOp::WrapSub
        | ArithOp::WrapMul
        | ArithOp::WrapShl
        | ArithOp::Rem => integer(a) && integer(b),
        ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div => arithmetic_pair(a, b),
    }
}

/// `f16` and `bf16` are storage only: they widen to a float exactly and an `f32`
/// rounds to them; every other crossing names the `f32` step.
fn convert_supported(from: &Type, to: ScalarType) -> bool {
    match (from, to) {
        (Type::Scalar(ScalarType::Bf16), ScalarType::Bf16 | ScalarType::F32 | ScalarType::F64)
        | (Type::Scalar(ScalarType::F16), ScalarType::F16 | ScalarType::F32 | ScalarType::F64)
        | (Type::Scalar(ScalarType::F32), ScalarType::Bf16 | ScalarType::F16) => true,
        (Type::Scalar(ScalarType::Bf16 | ScalarType::F16), _)
        | (_, ScalarType::Bf16 | ScalarType::F16) => false,
        _ => {
            let to_ty = Type::Scalar(to);
            (numeric(from) && numeric(&to_ty)) || (bits(from) && from == &to_ty)
        }
    }
}

fn fold_types_valid(op: FoldOp, elem: &Type, result_ty: ScalarType) -> bool {
    match op {
        FoldOp::All | FoldOp::Any => *elem == boolean() && result_ty == ScalarType::Bool,
        FoldOp::Count => *elem == boolean() && integer(&result_ty.into()),
        FoldOp::ArgMax | FoldOp::ArgMin => numeric(elem) && integer(&result_ty.into()),
        FoldOp::Sum | FoldOp::Product | FoldOp::Max | FoldOp::Min | FoldOp::Mean => {
            numeric(elem) && arithmetic_pair(elem, &result_ty.into())
        }
    }
}

fn is_narrow_signed_or_unsigned(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Scalar(
            ScalarType::I8
                | ScalarType::I16
                | ScalarType::I32
                | ScalarType::U8
                | ScalarType::U16
                | ScalarType::U32
        )
    )
}

impl<'a> Types<'a> {
    fn new(
        determinism: Determinism,
        scratch: &'a [Scratch],
        kernel: &'a Kernel,
        mode: TypingMode,
        errors: &'a mut Vec<ValidationError>,
    ) -> Self {
        Self {
            determinism,
            scratch,
            kernel,
            errors,
            state: TypingState::new(mode),
        }
    }

    fn error(&mut self, context: &str, reason: impl Into<String>) {
        self.errors.push(ValidationError::TypeChecking {
            kernel: self.kernel.name.clone(),
            context: context.to_owned(),
            reason: reason.into(),
        });
    }

    fn require(&mut self, yes: bool, context: &str, reason: &str) {
        if !yes {
            self.error(context, reason);
        }
    }

    fn check_params(&mut self) {
        let constant_blocks = self
            .kernel
            .params
            .iter()
            .filter(|p| matches!(p, Param::Constants { .. }))
            .count();
        self.require(
            constant_blocks <= 1,
            "parameter",
            "only one constants block is allowed",
        );
        let mut names = BTreeSet::new();
        for param in &self.kernel.params {
            self.require(
                names.insert(param_identity(param)),
                "parameter",
                "duplicate parameter identity",
            );
            self.check_param(param);
        }
    }

    fn check_param(&mut self, param: &Param) {
        match param {
            Param::Scalar { ty, .. } => {
                self.require(
                    !is_brain(ty),
                    "parameter",
                    "bf16 is storage only: a scalar parameter is f32",
                );
                self.layout(ty);
            }
            Param::Buffer {
                elem: ElemType::Value(ty),
                ..
            } => self.layout(ty),
            Param::Buffer {
                elem: ElemType::Packed(p),
                ..
            } => {
                if p.bits == 0 || p.bits > 16 || p.block == 0 {
                    self.error("parameter", "invalid packed element layout");
                }
            }
            Param::Constants { slots, .. } => {
                let unique: BTreeSet<_> = slots.iter().collect();
                self.require(
                    !slots.is_empty(),
                    "parameter",
                    "constants block has no slots",
                );
                self.require(
                    unique.len() == slots.len(),
                    "parameter",
                    "duplicate constants slot",
                );
            }
            Param::Extent { .. } | Param::Range { .. } | Param::SlabOrigin { .. } => {}
        }
    }

    fn check_storage_layouts(&mut self) {
        for ty in self
            .kernel
            .shared
            .iter()
            .map(|a| &a.elem)
            .chain(self.kernel.private.iter().map(|a| &a.elem))
            .chain(self.scratch.iter().map(|a| &a.elem))
        {
            self.layout(ty);
        }
    }

    fn check_private_initializers(&mut self) {
        for array in &self.kernel.private {
            let Some(values) = &array.init else {
                continue;
            };
            let expected_len = u64::try_from(values.len()).ok();
            self.require(
                matches!(array.len.literal(), Ok(Some(len)) if Some(len) == expected_len),
                "private array",
                "constant private array length must match initializer count",
            );
            for constant in values {
                self.check_private_init_elem(&array.elem, *constant);
            }
        }
    }

    fn check_private_init_elem(&mut self, elem_ty: &Type, constant: Constant) {
        let const_ty = self.expr(&Expr::Const(constant));
        // A storage-only float cell holds a value-typed literal: the
        // initializer is storage content, and every printer narrows it
        // to the cell's `f16` or `bf16` on the way in.
        let storage_float = matches!(elem_ty, Type::Scalar(ScalarType::F16 | ScalarType::Bf16))
            && matches!(constant, Constant::Float { .. })
            && matches!(
                const_ty,
                Some(Type::Scalar(ScalarType::F32 | ScalarType::F64))
            );
        self.require(
            const_ty.as_ref() == Some(elem_ty) || storage_float,
            "private array",
            "constant private array element does not match array element type",
        );
    }

    fn layout(&mut self, ty: &Type) {
        if let Type::Record(record) = ty {
            self.require(
                record.is_consistent(),
                "record",
                "inconsistent field layout",
            );
            for field in &record.fields {
                self.layout(&field.ty);
            }
        }
    }

    fn expect(&mut self, expr: &Expr, expected: &Type, context: &str) {
        if let Some(actual) = self.expr(expr) {
            self.require(
                actual == *expected,
                context,
                &format!("expected {expected}, found {actual}"),
            );
        }
    }

    fn index(&mut self, expr: &Expr) {
        if let Some(ty) = self.expr(expr) {
            self.require(integer(&ty), "index", "expected a scalar integer");
        }
    }

    fn place(&mut self, place: &Place, write: bool, read: bool) -> Option<Type> {
        self.index(place.index());
        match place {
            Place::Buffer { param, .. } => self.buffer_place(param, write, read),
            Place::Shared { array, .. } => self
                .kernel
                .shared
                .iter()
                .find(|a| &a.name == array)
                .map(|a| a.elem.clone()),
            Place::Private { array, .. } => self.private_place(array, write),
            Place::Scratch { name, .. } => self
                .scratch
                .iter()
                .find(|a| &a.name == name)
                .map(|a| a.elem.clone()),
        }
    }

    fn buffer_place(&mut self, param_name: &str, write: bool, read: bool) -> Option<Type> {
        let (elem, access) = self.kernel.params.iter().find_map(|p| {
            if let Param::Buffer {
                name, elem, access, ..
            } = p
                && name == param_name
            {
                Some((elem, *access))
            } else {
                None
            }
        })?;
        self.require(
            !write || access != Access::Read,
            "memory access",
            "write to read-only buffer",
        );
        self.require(
            !read || access != Access::Write,
            "memory access",
            "read from write-only buffer",
        );
        match elem {
            ElemType::Value(ty) => Some(ty.clone()),
            ElemType::Packed(_) => {
                self.error(
                    "memory access",
                    "a packed buffer is read only by a packed load; a plain access is not implemented",
                );
                None
            }
        }
    }

    fn private_place(&mut self, array: &str, write: bool) -> Option<Type> {
        let found = self.kernel.private.iter().find(|a| a.name == array)?;
        self.require(
            !write || found.init.is_none(),
            "memory access",
            "write to constant private array",
        );
        Some(found.elem.clone())
    }

    fn packed_buffer_access(&self, param_name: &str) -> Option<Access> {
        self.kernel.params.iter().find_map(|p| {
            if let Param::Buffer {
                name,
                elem: ElemType::Packed(_),
                access,
                ..
            } = p
                && name == param_name
            {
                Some(*access)
            } else {
                None
            }
        })
    }

    fn width(&mut self, ty: Type, width: AccessWidth) -> Option<Type> {
        match (ty, width) {
            (ty, AccessWidth::W1) => Some(ty),
            (Type::Scalar(elem), AccessWidth::W2) => Some(Type::Vector {
                elem: widened_wide_access_elem(elem),
                width: VectorWidth::W2,
            }),
            (Type::Scalar(elem), AccessWidth::W4) => Some(Type::Vector {
                elem: widened_wide_access_elem(elem),
                width: VectorWidth::W4,
            }),
            (
                Type::Vector { .. } | Type::Record(_) | Type::Decimal128,
                AccessWidth::W2 | AccessWidth::W4,
            ) => {
                self.error(
                    "access width",
                    "wide access requires scalar storage elements",
                );
                None
            }
        }
    }

    fn expr(&mut self, expr: &Expr) -> Option<Type> {
        match expr {
            Expr::Const(c) => Some(self.check_const(*c)),
            Expr::Var(var) => self.state.lookup_var(var).cloned(),
            Expr::ScalarOf(name) => self.check_scalar_of(name),
            Expr::FieldOf { param, field } => self.check_field_of(param, field),
            Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. } => Some(index_type()),
            // The runtime's lane or workgroup window (`[first, end)`) and
            // per-buffer slab origin (`[origin, stride]`): pairs of u32 and u64, respectively,
            // read with `Extract` lanes 0 and 1.
            Expr::SlabOriginOf(_) => Some(Type::Vector {
                elem: ScalarType::U64,
                width: VectorWidth::W2,
            }),
            Expr::RangeOf(_) => Some(Type::Vector {
                elem: ScalarType::U32,
                width: VectorWidth::W2,
            }),
            Expr::Unary(op, operand) => self.check_unary(*op, operand),
            Expr::Arith(op, left, right) => self.check_arith(expr, *op, left, right),
            Expr::Compare(op, left, right) => Some(self.check_compare(*op, left, right)),
            Expr::Fma(a, b, c) => self.check_fma(a, b, c),
            Expr::Select {
                cond,
                then,
                otherwise,
            } => self.check_select(cond, then, otherwise),
            Expr::Convert {
                value, to, policy, ..
            } => self.check_convert(value, *to, *policy),
            Expr::Bitcast { value, to } => self.check_bitcast(value, *to),
            Expr::Math { func, args } => self.check_math(*func, args),
            Expr::Load { from, width, .. } => {
                let ty = self.place(from, false, true)?;
                self.width(widened(ty), *width)
            }
            Expr::PackedLoad { from, .. } => Some(self.check_packed_load(from)),
            Expr::IntDot { a, b, acc, .. } => Some(self.check_int_dot(a, b, acc)),
            Expr::FloatFromBits { bits, .. } => Some(self.check_bits_scalar(
                bits,
                ScalarType::U32,
                ScalarType::F32,
                "float from bits",
                "the operand is a u32 word",
            )),
            Expr::FloatToBits { value, .. } => Some(self.check_bits_scalar(
                value,
                ScalarType::F32,
                ScalarType::U32,
                "float to bits",
                "the operand is an f32",
            )),
            Expr::Extract { vector, lane } => self.check_extract(vector, *lane),
            Expr::Pack { lanes } => self.check_pack(lanes),
            Expr::Dot { a, b, width, .. } => self.check_dot(a, b, *width),
            Expr::MulHi(a, b) => self.check_mul_hi(a, b),
            Expr::Word { carrier, a, b, .. } => {
                self.check_legal_word_op(LegalWordKind::Word, *carrier, a, b)
            }
            Expr::Overflows { carrier, a, b, .. } => {
                self.check_legal_word_op(LegalWordKind::Overflows, *carrier, a, b)
            }
            Expr::Decimal { op, args } => self.decimal(*op, args),
            Expr::SubgroupBroadcast { value, lane }
            | Expr::SubgroupShuffle {
                value,
                src_lane: lane,
            } => {
                self.index(lane);
                self.expr(value)
            }
            Expr::WorkgroupBroadcast { value } => self.expr(value),
        }
    }

    fn check_const(&mut self, constant: Constant) -> Type {
        match constant {
            Constant::Bool(_) => boolean(),
            Constant::Int { ty, value } => {
                self.require(
                    integer_range(ty).is_some() || bits_width(ty).is_some(),
                    "integer literal",
                    "literal tag must be integer or raw bits",
                );
                // A raw-bits literal is the pattern's unsigned value.
                let range = integer_range(ty)
                    .or_else(|| bits_width(ty).map(|width| (0, (1i128 << width) - 1)));
                if let Some((low, high)) = range {
                    self.require(
                        (low..=high).contains(&value),
                        "integer literal",
                        &format!("literal {value} does not fit {ty}"),
                    );
                }
                ty.into()
            }
            Constant::Float { ty, .. } => {
                self.require(
                    matches!(ty, ScalarType::F32 | ScalarType::F64),
                    "float literal",
                    "bf16 is storage only; literal must be f32 or f64",
                );
                ty.into()
            }
        }
    }

    fn check_scalar_of(&mut self, name: &str) -> Option<Type> {
        let ty = self.kernel.params.iter().find_map(|p| {
            if let Param::Scalar { name: n, ty } = p
                && n == name
            {
                Some(ty.clone())
            } else {
                None
            }
        });
        self.require(
            !matches!(ty, Some(Type::Record(_))),
            "scalar",
            "a record parameter is read by field",
        );
        ty
    }

    fn check_field_of(&self, param: &str, field: &str) -> Option<Type> {
        self.kernel.params.iter().find_map(|p| {
            if let Param::Scalar {
                name: n,
                ty: Type::Record(record),
            } = p
                && n == param
            {
                record
                    .fields
                    .iter()
                    .find(|f| f.name == field)
                    .map(|f| f.ty.clone())
            } else {
                None
            }
        })
    }

    fn check_unary(&mut self, op: UnaryOp, operand: &Expr) -> Option<Type> {
        let ty = self.expr(operand)?;
        let valid = match op {
            UnaryOp::Neg => numeric(&ty),
            UnaryOp::Not => ty == boolean(),
            UnaryOp::BitNot => bits(&ty) || integer(&ty),
        };
        self.require(
            valid,
            op.name(),
            "operand is outside the operation's type domain",
        );
        if self.state.widens_narrow_signed_neg()
            && op == UnaryOp::Neg
            && is_narrow_signed_or_unsigned(&ty)
        {
            Some(Type::Scalar(ScalarType::I64))
        } else {
            Some(ty)
        }
    }

    fn check_arith(&mut self, expr: &Expr, op: ArithOp, left: &Expr, right: &Expr) -> Option<Type> {
        let a = self.expr(left);
        let b = self.expr(right);
        let (a, b) = (a?, b?);
        if let Some(detail) = signed_64_overflow_detail(op, &a, &b)
            && !literal_keeps_signed_64(op, left, &a, right, &b)
        {
            self.state
                .record_signed_site(std::ptr::from_ref(expr) as usize, detail);
        }
        if !arith_domain_valid(op, &a, &b) {
            self.error(
                op.name(),
                format!("incompatible operand domains: {a} and {b}"),
            );
        }
        if self.state.widens_i32_div()
            && op == ArithOp::Div
            && a == Type::Scalar(ScalarType::I32)
            && b == Type::Scalar(ScalarType::I32)
        {
            Some(Type::Scalar(ScalarType::I64))
        } else {
            Some(a)
        }
    }

    fn check_compare(&mut self, op: CompareOp, left: &Expr, right: &Expr) -> Type {
        let a = self.expr(left);
        let b = self.expr(right);
        if let (Some(a), Some(b)) = (a, b) {
            // Booleans have equality and no order.
            self.require(
                arithmetic_pair(&a, &b)
                    || (bits(&a) && a == b)
                    || (a == boolean() && a == b && matches!(op, CompareOp::Eq | CompareOp::Ne)),
                "compare",
                "incompatible scalar operands",
            );
        }
        boolean()
    }

    fn check_fma(&mut self, a: &Expr, b: &Expr, c: &Expr) -> Option<Type> {
        let a = self.expr(a);
        let b = self.expr(b);
        let c = self.expr(c);
        let (a, b, c) = (a?, b?, c?);
        // A scalar multiplicand over two matching float vectors is a
        // broadcast: lane `i` is `fma(a, b[i], c[i])`.
        let broadcast = matches!(a, Type::Scalar(ScalarType::F32 | ScalarType::F64))
            && b == c
            && matches!(&b, Type::Vector { elem, .. } if Type::Scalar(*elem) == a);
        self.require(
            ((float_number(&a) || a == Type::Scalar(ScalarType::F16)) && a == b && a == c)
                || broadcast,
            "fma",
            "expected three floats of the same precision",
        );
        Some(if broadcast { b } else { a })
    }

    fn check_select(&mut self, cond: &Expr, then: &Expr, otherwise: &Expr) -> Option<Type> {
        self.expect(cond, &boolean(), "select condition");
        let a = self.expr(then);
        let b = self.expr(otherwise);
        let (a, b) = (a?, b?);
        self.require(a == b, "select", "arms must have the same type");
        Some(a)
    }

    fn check_convert(&mut self, value: &Expr, to: ScalarType, policy: StorePolicy) -> Option<Type> {
        let from = self.expr(value)?;
        let to_ty = Type::from(to);
        self.require(
            convert_supported(&from, to),
            "convert",
            "conversion between these domains is not supported",
        );
        self.policy(&to_ty, policy);
        Some(to_ty)
    }

    fn check_bitcast(&mut self, value: &Expr, to: ScalarType) -> Option<Type> {
        let from = self.expr(value)?;
        let to_ty = Type::from(to);
        let pair =
            |a: ScalarType, b: ScalarType| from == Type::Scalar(a) && to_ty == Type::Scalar(b);
        self.require(
            pair(ScalarType::F32, ScalarType::U32)
                || pair(ScalarType::U32, ScalarType::F32)
                || pair(ScalarType::F64, ScalarType::U64)
                || pair(ScalarType::U64, ScalarType::F64),
            "bitcast",
            "expected f32 and u32, or f64 and u64, in either direction",
        );
        Some(to_ty)
    }

    fn check_math(&mut self, func: MathFn, args: &[Expr]) -> Option<Type> {
        let types: Vec<_> = args.iter().map(|a| self.expr(a)).collect();
        self.require(
            args.len() == func.arity(),
            func.name(),
            "wrong argument count",
        );
        let ty = types.first()?.clone()?;
        let is_float = matches!(ty, Type::Scalar(ScalarType::F32 | ScalarType::F64));
        if func == MathFn::Ldexp {
            let exp_ty = types.get(1).and_then(Option::as_ref);
            self.require(
                is_float && exp_ty.is_some_and(integer),
                func.name(),
                "expected float value and integer exponent",
            );
        } else {
            self.require(
                is_float && types.iter().all(|t| t.as_ref() == Some(&ty)),
                func.name(),
                "expected floats of the same precision",
            );
        }
        if func == MathFn::SinCos {
            let Type::Scalar(elem) = ty else { return None };
            return Some(Type::Vector {
                elem,
                width: VectorWidth::W2,
            });
        }
        Some(ty)
    }

    fn check_packed_load(&mut self, from: &Place) -> Type {
        self.index(from.index());
        let packed = match from {
            Place::Buffer { param, .. } => self.packed_buffer_access(param),
            Place::Shared { .. } | Place::Private { .. } | Place::Scratch { .. } => None,
        };
        self.require(
            packed.is_some(),
            "packed load",
            "the source is not a packed buffer parameter",
        );
        self.require(
            packed != Some(Access::Write),
            "memory access",
            "read from write-only buffer",
        );
        Type::Scalar(ScalarType::U32)
    }

    fn check_int_dot(&mut self, a: &Expr, b: &Expr, acc: &Expr) -> Type {
        let a = self.expr(a);
        let b = self.expr(b);
        let acc = self.expr(acc);
        let word = Type::Scalar(ScalarType::U32);
        self.require(
            a.as_ref() == Some(&word) && b.as_ref() == Some(&word),
            "signed dot",
            "the operands are four-byte u32 words",
        );
        self.require(
            acc.as_ref() == Some(&Type::Scalar(ScalarType::I32)),
            "signed dot",
            "the accumulator is an i32",
        );
        Type::Scalar(ScalarType::I32)
    }

    fn check_bits_scalar(
        &mut self,
        operand: &Expr,
        expected: ScalarType,
        result: ScalarType,
        context: &str,
        reason: &str,
    ) -> Type {
        let actual = self.expr(operand);
        self.require(
            actual.as_ref() == Some(&Type::Scalar(expected)),
            context,
            reason,
        );
        Type::Scalar(result)
    }

    fn check_extract(&mut self, vector: &Expr, lane: u8) -> Option<Type> {
        let Type::Vector { elem, width } = self.expr(vector)? else {
            self.error("extract", "operand is not a vector");
            return None;
        };
        self.require(
            u32::from(lane) < width.lanes(),
            "extract",
            "lane outside vector",
        );
        Some(elem.into())
    }

    fn check_pack(&mut self, lanes: &[Expr]) -> Option<Type> {
        let width = match lanes.len() {
            2 => VectorWidth::W2,
            4 => VectorWidth::W4,
            _ => {
                self.error("pack", "a pack holds two or four lanes");
                return None;
            }
        };
        let mut typed = Vec::with_capacity(lanes.len());
        for lane in lanes {
            typed.push(self.expr(lane)?);
        }
        let Type::Scalar(elem) = typed[0] else {
            self.error("pack", "a pack lane is not a scalar");
            return None;
        };
        self.require(
            typed.iter().all(|ty| ty == &typed[0]),
            "pack",
            "pack lanes must share one scalar type",
        );
        Some(Type::Vector { elem, width })
    }

    fn check_dot(&mut self, a: &Expr, b: &Expr, width: AccessWidth) -> Option<Type> {
        let a = self.expr(a);
        let b = self.expr(b);
        let (a, b) = (a?, b?);
        match a {
            Type::Vector { elem, width: w }
                if a == b && w.lanes() == width.lanes() && numeric(&elem.into()) =>
            {
                if elem.is_float() && self.determinism == Determinism::Deterministic {
                    self.errors
                        .push(ValidationError::NondeterministicOperation {
                            kernel: self.kernel.name.clone(),
                            op: "dot",
                            ty: elem,
                        });
                }
                Some(elem.into())
            }
            Type::Scalar(_) | Type::Vector { .. } | Type::Record(_) | Type::Decimal128 => {
                self.error(
                    "dot",
                    "expected matching numeric vectors of the stated width",
                );
                None
            }
        }
    }

    fn check_mul_hi(&mut self, a: &Expr, b: &Expr) -> Option<Type> {
        let a = self.expr(a);
        let b = self.expr(b);
        let (a, b) = (a?, b?);
        self.require(
            a == b && matches!(a, Type::Scalar(ScalarType::I64 | ScalarType::U64)),
            "mulhi",
            "expected matching 64-bit integers",
        );
        Some(a)
    }

    fn check_legal_word_op(
        &mut self,
        kind: LegalWordKind,
        carrier: ScalarType,
        a: &Expr,
        b: &Expr,
    ) -> Option<Type> {
        let a = self.expr(a);
        let b = self.expr(b);
        let node = kind.name();
        if !self.state.admits_legal_nodes() {
            // The operands were visited above so errors inside them are still
            // reported. Keep the node's own type so later errors stay meaningful.
            drop((a, b));
            self.errors.push(ValidationError::LegalOnlyNode {
                kernel: self.kernel.name.clone(),
                node,
            });
            return Some(kind.result_type(carrier));
        }
        let (a, b) = (a?, b?);
        self.require(
            integer_range(carrier).is_some(),
            node,
            "the carrier is not an integer type",
        );
        let carrier_ty = Type::Scalar(carrier);
        self.require(
            a == carrier_ty && b == carrier_ty,
            node,
            &format!("the operands are exactly {carrier_ty}"),
        );
        Some(kind.result_type(carrier))
    }

    /// The type of a `d64` operation over `args`; every operand is a
    /// `Decimal128` except the integer a decimal is made from and the integer
    /// a stored word is read back as.
    fn decimal(&mut self, op: DecimalOp, args: &[Expr]) -> Option<Type> {
        let types: Vec<Option<Type>> = args.iter().map(|arg| self.expr(arg)).collect();
        if args.len() != op.arity() {
            self.error(
                "decimal",
                format!("{} takes {} operands", op.name(), op.arity()),
            );
            return None;
        }
        let wide = || Type::Decimal128;
        let integer_word = |ty: ScalarType| matches!(ty, ScalarType::I64 | ScalarType::U64);
        let (operands, result) = match op {
            DecimalOp::Widen => (
                matches!(&types[0], Some(Type::Scalar(ScalarType::I64))),
                wide(),
            ),
            DecimalOp::FromInt => (
                matches!(&types[0], Some(Type::Scalar(s)) if integer_word(*s)),
                wide(),
            ),
            DecimalOp::Add | DecimalOp::Sub | DecimalOp::Mul | DecimalOp::Div => {
                (types.iter().all(|t| t.as_ref() == Some(&wide())), wide())
            }
            DecimalOp::Neg | DecimalOp::Sqrt | DecimalOp::Store => {
                (types[0].as_ref() == Some(&wide()), wide())
            }
            DecimalOp::Compare(_) => (types.iter().all(|t| t.as_ref() == Some(&wide())), boolean()),
            DecimalOp::IsBad => (types[0].as_ref() == Some(&wide()), boolean()),
            DecimalOp::ToInt { to, .. } => (
                types[0].as_ref() == Some(&wide()) && integer_word(to),
                wide(),
            ),
            DecimalOp::Mantissa(to) => (
                types[0].as_ref() == Some(&wide()) && integer_word(to),
                to.into(),
            ),
        };
        self.require(
            operands,
            "decimal",
            &format!("{} has operands of the wrong type", op.name()),
        );
        Some(result)
    }

    fn policy(&mut self, to: &Type, policy: StorePolicy) {
        if let Type::Scalar(s) | Type::Vector { elem: s, .. } = to {
            self.require(
                policy != StorePolicy::Wrapping || integer_range(*s).is_some(),
                "policy",
                "wrapping requires integer storage",
            );
        }
    }

    /// Check a store and return the stored value's type, so a caller that
    /// also needs it does not type the expression a second time.
    fn store(
        &mut self,
        to: &Place,
        value: &Expr,
        width: AccessWidth,
        policy: StorePolicy,
    ) -> Option<Type> {
        let dest = self.place(to, true, false);
        let value = self.expr(value);
        if let Some(dest) = dest.and_then(|ty| self.width(ty, width)) {
            self.policy(&dest, policy);
            if let Some(value) = &value {
                self.require(
                    storable(value, &dest),
                    "store",
                    &format!("cannot store {value} into {dest}; crossing families needs Convert"),
                );
            }
        }
        value
    }

    fn in_scope(&mut self, f: impl FnOnce(&mut Self)) {
        self.state.enter_scope();
        f(self);
        let exited = self.state.exit_scope();
        debug_assert!(exited.is_ok(), "matched enter_scope must exit cleanly");
    }

    fn fragment(&mut self, frag: FragId, spec: FragmentSpec) {
        match self.state.bind_frag(frag, spec) {
            FragmentBindOutcome::Consistent => {}
            FragmentBindOutcome::SpecChanged { .. } => {
                self.error("fragment", "fragment type changed");
            }
        }
    }

    fn block(&mut self, block: &Block) {
        for stmt in block {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { var, value } => {
                if let Some(ty) = self.expr(value) {
                    self.state.bind_var(*var, ty);
                }
            }
            Stmt::Var { var, ty } => {
                self.layout(ty);
                self.require(
                    !is_brain(ty),
                    "local",
                    "bf16 is storage only: a local is f32",
                );
                self.state.bind_var(*var, ty.clone());
            }
            Stmt::Assign { var, value } => self.check_assign(*var, value),
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align: _,
            } => {
                self.store(target, value, *width, *policy);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                self.expect(cond, &boolean(), "if condition");
                self.in_scope(|s| s.block(then_block));
                self.in_scope(|s| s.block(else_block));
            }
            Stmt::For {
                var,
                from,
                to,
                body,
                ..
            } => self.check_for(*var, from, to, body),
            Stmt::Loop { body } => self.in_scope(|s| s.block(body)),
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                result,
                ..
            } => self.check_atomic(*op, target, value, expected.as_ref(), *result),
            Stmt::Fold(fold) => self.check_fold(fold),
            Stmt::Scan(scan) => self.check_scan(scan),
            Stmt::FragFill { frag, spec, value } => {
                self.expect(value, &spec.accumulator().into(), "fragment fill");
                self.fragment(*frag, *spec);
            }
            Stmt::FragLoad {
                frag,
                spec,
                from,
                pitch,
                ..
            } => self.check_frag_load(*frag, *spec, from, pitch),
            Stmt::FragStore {
                frag, to, pitch, ..
            } => self.check_frag_store(*frag, to, pitch),
            Stmt::TileMma { spec, a, b, acc } => self.check_tile_mma(*spec, *a, *b, *acc),
            Stmt::Matmul2d {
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
                ..
            } => {
                self.require(
                    *elem == ScalarType::F16,
                    "matmul2d",
                    "input element type must be f16",
                );
                self.require(
                    *acc == ScalarType::F32,
                    "matmul2d",
                    "accumulator type must be f32",
                );
                self.require(
                    matches!(*out_elem, ScalarType::F32 | ScalarType::F16),
                    "matmul2d",
                    "output element type must be f32 or f16",
                );
                if let Some(ty) = self.place(a, false, true) {
                    self.require(
                        ty == (*elem).into(),
                        "matmul2d",
                        "left buffer element mismatch",
                    );
                }
                if let Some(ty) = self.place(b, false, true) {
                    self.require(
                        ty == (*elem).into(),
                        "matmul2d",
                        "right buffer element mismatch",
                    );
                }
                if let Some(ty) = self.place(c, true, false) {
                    self.require(
                        ty == (*out_elem).into(),
                        "matmul2d",
                        "output buffer element mismatch",
                    );
                }
                for expr in [m, n, k, tile_row, tile_col] {
                    self.index(expr);
                }
            }
            Stmt::Fault(record) => {
                if let Some(detail) = &record.detail {
                    self.index(detail);
                }
            }
            Stmt::Break | Stmt::Return | Stmt::Barrier | Stmt::Fence { .. } => {}
        }
    }

    fn check_assign(&mut self, var: VarId, value: &Expr) {
        let actual = self.expr(value);
        let expected = self.state.lookup_var(&var).cloned();
        if let (Some(actual), Some(expected)) = (actual, expected) {
            self.require(
                storable(&actual, &expected),
                "assign",
                "value does not match local type",
            );
        }
    }

    fn check_for(&mut self, var: VarId, from: &Expr, to: &Expr, body: &Block) {
        let from_ty = self.expr(from);
        self.index(to);
        if let Some(ty) = from_ty {
            self.require(integer(&ty), "for", "loop bounds must be integers");
            self.in_scope(|s| {
                s.state.bind_var(var, ty);
                s.block(body);
            });
            return;
        }
        self.in_scope(|s| s.block(body));
    }

    fn check_atomic(
        &mut self,
        op: AtomicOp,
        target: &Place,
        value: &Expr,
        expected: Option<&Expr>,
        result: Option<VarId>,
    ) {
        let dest = self.place(target, true, true);
        self.require(
            !matches!(target, Place::Private { .. }),
            "atomic",
            "a private array belongs to one lane: nothing to synchronize",
        );
        let value = self.expr(value);
        let expected = expected.and_then(|e| self.expr(e));
        let Some(dest) = dest else {
            return;
        };
        self.require(
            integer(&dest)
                || matches!(dest, Type::Scalar(ScalarType::F32 | ScalarType::F64))
                || bits(&dest),
            "atomic",
            "expected scalar numeric or raw-bits storage",
        );
        if op == AtomicOp::Add {
            self.require(!bits(&dest), "atomic add", "raw bits have no arithmetic");
        }
        if matches!(op, AtomicOp::And | AtomicOp::Or | AtomicOp::Xor) {
            self.require(
                integer(&dest) || bits(&dest),
                "atomic bitwise",
                "expected integer or raw bits",
            );
        }
        for ty in [value, expected].into_iter().flatten() {
            self.require(
                storable(&ty, &dest),
                "atomic",
                "operand does not match storage type",
            );
        }
        if let Some(var) = result {
            self.state.bind_var(var, widened(dest));
        }
    }

    fn check_fold(&mut self, fold: &Fold) {
        self.in_scope(|s| {
            s.state.bind_var(fold.domain.index, index_type());
            if let Some(elem) = s.expr(&fold.domain.elem) {
                s.require(
                    fold_types_valid(fold.op, &elem, fold.ty),
                    "fold",
                    "element and result types do not match the fold operation",
                );
            }
        });
        self.state.bind_var(fold.result, fold.ty.into());
    }

    fn check_scan(&mut self, scan: &Scan) {
        self.in_scope(|s| {
            s.state.bind_var(scan.domain.index, index_type());
            let elem = s.store(
                &scan.output,
                &scan.domain.elem,
                AccessWidth::W1,
                StorePolicy::Plain,
            );
            if let Some(ty) = elem {
                s.require(numeric(&ty), "scan", "expected numeric elements");
            }
        });
    }

    fn check_frag_load(&mut self, frag: FragId, spec: FragmentSpec, from: &Place, pitch: &Expr) {
        if let Some(ty) = self.place(from, false, true) {
            self.require(
                if matches!(spec.elem, ScalarType::F16 | ScalarType::Bf16) {
                    ty == spec.elem.into()
                } else {
                    widened(ty) == spec.elem.into()
                },
                "fragment load",
                "element type differs from fragment",
            );
        }
        self.index(pitch);
        self.fragment(frag, spec);
    }

    fn check_frag_store(&mut self, frag: FragId, to: &Place, pitch: &Expr) {
        let dest = self.place(to, true, false);
        self.index(pitch);
        let spec = self.state.lookup_frag(&frag).copied();
        if let (Some(ty), Some(spec)) = (dest, spec) {
            self.require(
                storable(&spec.accumulator().into(), &ty),
                "fragment store",
                "element type differs from fragment",
            );
        }
    }

    fn check_tile_mma(&mut self, spec: FragmentSpec, a: FragId, b: FragId, acc: FragId) {
        if spec.elem.is_float() && self.determinism == Determinism::Deterministic {
            self.errors
                .push(ValidationError::NondeterministicOperation {
                    kernel: self.kernel.name.clone(),
                    op: "tile-mma",
                    ty: spec.elem,
                });
        }
        for frag in [a, b, acc] {
            if let Some(actual) = self.state.lookup_frag(&frag).copied() {
                self.require(
                    actual == spec,
                    "tile mma",
                    "incompatible fragment type or shape",
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "typing_test.rs"]
mod tests;

#[cfg(test)]
#[path = "typing_proof_test.rs"]
mod typing_proof_test;
