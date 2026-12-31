//! Constant-argument specialization of scalar kernel parameters.
//!
//! A kernel called at every site with the same compile-time scalar constants
//! (`bits`, `group_size`) still carries its whole parameter dispatch: each
//! site binds a runtime scalar, the body branches over it, and the lane
//! lowering emits every branch. This module finds the kernels whose scalar
//! by-value parameters receive one identical literal at *every* call site of
//! the program, and rewrites a copy of the kernel body to read those literals
//! in place of the parameter reads. The kernel's signature, resources, entry
//! and buffer bindings are unchanged — a parameter whose body no longer reads
//! it keeps its count-one constants-block slot — so the launch ABI, the host
//! argument binding and the fault-site reflection stay the generic kernel's.
//! Only the body sees the constants; the existing lane simplify pass then
//! folds the now-constant branches away before codegen.
//!
//! The gate is deliberately narrow:
//!
//! * every call must be a direct edge (`Function` callee, a function-constant
//!   `Value` callee, or a `Definition` callee that joins to a program
//!   function by its source id) from a host caller; a device-stage caller's
//!   arguments are lane values, so one such call disables specialization;
//! * every site must pass a literal at the same position — directly, or
//!   through a temporary or local that one whole store in the call's own
//!   block, ahead of the call, binds to the literal (`4 ∷ i32` reaches a call
//!   through exactly such a store); anything computed, loop-carried or
//!   defined across blocks stays a parameter, and so does a binding a call
//!   hands to a mutable-borrow parameter — the callee can write the caller's
//!   local through that alias, a write the store recorder cannot see;
//! * only kernel-scalar by-value parameters (`Owned`/`Move` modes, never a
//!   mutable borrow) take part, and a substituted kernel keeps every
//!   parameter declared, so the ABI projection cannot change;
//! * a kernel referenced outside a direct call edge — a function constant
//!   held in a local or passed as an argument — is refused: the use could
//!   reach a callee whose arguments the scan cannot see.
//!
//! One row per kernel bounds the transform: there is no per-site variant
//! enumeration, so a kernel called with many distinct constant tuples
//! specializes only when every tuple agrees and otherwise stays generic.

use std::collections::{BTreeMap, BTreeSet};

use radix_hir::DefId;
use radix_mir::{
    MirAggregateFields, MirAggregateItem, MirBlockId, MirCallee, MirConstant, MirFunction,
    MirFunctionId, MirLocalId, MirOperand, MirOptionOp, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProgram, MirStatement, MirStatementKind, MirTempId, MirTerminatorKind,
    MirType, MirValidationContext, MirValue, MirValueKind, tensor_type,
};

/// One kernel's constant-argument substitution: the parameter local and the
/// literal every call site passes at its position, in parameter order.
pub type ConstantArguments = Vec<(MirLocalId, MirConstant)>;

/// The constant-argument substitution of each selected kernel that qualifies.
///
/// The scan reads call edges from `program`; the rows it returns can be
/// applied to that program's functions or to a shape-folded copy of them (the
/// parameter locals are shared). Kernels outside `selected` are never
/// rewritten.
#[must_use]
pub fn constant_argument_specializations(
    program: &MirProgram,
    selected: &BTreeSet<MirFunctionId>,
    validation: &MirValidationContext<'_>,
) -> BTreeMap<MirFunctionId, ConstantArguments> {
    let mut scan = CallScan::default();
    scan.program(program);
    // A definition callee resolved against the source join above already
    // recorded its edge as a direct call; unresolved edges name callables
    // outside the program and cannot attribute a call to one kernel.

    let mut rows = BTreeMap::new();
    for function in &program.functions {
        if !selected.contains(&function.id) {
            continue;
        }
        if let Some(row) = qualifying_arguments(function, &scan, validation) {
            rows.insert(function.id, row);
        }
    }
    rows
}

/// The constant arguments every call site passes to `function`, or `None`.
///
/// `None` covers any opaque or device-stage call, no call at all, and the
/// case where no scalar position receives an agreeing literal everywhere.
fn qualifying_arguments(
    function: &MirFunction,
    scan: &CallScan,
    validation: &MirValidationContext<'_>,
) -> Option<ConstantArguments> {
    if scan.opaque.contains(&function.id) {
        return None;
    }
    let sites = scan.calls.get(&function.id)?;
    if sites.is_empty() || sites.iter().any(|site| site.device_caller) {
        return None;
    }
    // Caller-supplied parameters in signature order receive the call's
    // arguments in order: the dispatcher maps a resource to its host argument
    // by the same filter (every non-lane parameter position).
    let supplied: Vec<&MirParam> = function
        .params
        .iter()
        .filter(|param| param.mode != MirParamMode::Lane)
        .collect();
    if sites.iter().any(|site| site.args.len() != supplied.len()) {
        return None;
    }
    let mut row: ConstantArguments = Vec::new();
    for (position, param) in supplied.iter().enumerate() {
        if !matches!(param.mode, MirParamMode::Owned | MirParamMode::Move)
            || !is_kernel_scalar_type(&param.ty, validation)
        {
            continue;
        }
        let mut literals: Vec<MirConstant> = Vec::with_capacity(sites.len());
        for site in sites {
            match site.literal(&scan.bindings, position) {
                Some(
                    constant @ (MirConstant::Int(_)
                    | MirConstant::UInt(_)
                    | MirConstant::Float(_)
                    | MirConstant::Bool(_)),
                ) => literals.push(constant),
                _ => {
                    literals.clear();
                    break;
                }
            }
        }
        if literals.len() != sites.len() {
            continue;
        }
        let first = &literals[0];
        // Floating `PartialEq` equates signed zeros and rejects every NaN.
        // Specialization copies one literal into every site, so the literals
        // must be bit-identical or the position stays generic.
        if literals
            .iter()
            .all(|literal| same_scalar_literal(literal, first))
        {
            row.push((param.local, first.clone()));
        }
    }
    (!row.is_empty()).then_some(row)
}

/// Whether two scalar literals are the same value for specialization.
///
/// Integer and boolean literals use MIR equality. Floats compare by bits so
/// `+0.0` and `-0.0` do not collapse, and identical NaN payloads do.
fn same_scalar_literal(left: &MirConstant, right: &MirConstant) -> bool {
    match (left, right) {
        (MirConstant::Float(left), MirConstant::Float(right)) => left.to_bits() == right.to_bits(),
        _ => left == right,
    }
}

/// Whether `ty` is a kernel scalar: a scalar layout the kernel ABI admits as
/// an element, and not the host-only default float. This is the ABI's own
/// kernel-scalar law, read from the layout and element tables.
#[must_use]
pub fn is_kernel_scalar_type(ty: &MirType, validation: &MirValidationContext<'_>) -> bool {
    let Ok(layout) = validation.layouts.layout_for_type(*ty) else {
        return false;
    };
    let scalar = match &layout.kind {
        radix_mir::MirLayoutKind::Scalar(scalar) => *scalar,
        _ => return false,
    };
    tensor_type::is_kernel_element_layout(scalar)
        && !tensor_type::is_default_float_type(*ty, validation)
}

/// Rewrite a copy of `function` to read `args`' literals in place of the
/// substituted parameter reads.
///
/// The returned function keeps `function`'s id, name, parameters and types:
/// only projection-free operand reads of the substituted parameter locals
/// become the literals. A projected read is left untouched — the substituted
/// locals are scalars, so a projected read of one names a different binding
/// and is not a substitution site.
#[must_use]
pub fn apply_constant_arguments(function: &MirFunction, args: &ConstantArguments) -> MirFunction {
    let mut by_local: BTreeMap<MirLocalId, MirConstant> = args.iter().cloned().collect();
    let mut specialized = function.clone();
    for block in &mut specialized.blocks {
        for statement in &mut block.statements {
            rewrite_statement(statement, &mut by_local);
        }
        rewrite_terminator(&mut block.terminator.kind, &mut by_local);
    }
    specialized
}

fn rewrite_statement(
    statement: &mut MirStatement,
    by_local: &mut BTreeMap<MirLocalId, MirConstant>,
) {
    match &mut statement.kind {
        MirStatementKind::Assign { value, .. } => rewrite_value(value, by_local),
        MirStatementKind::Call { args, .. } => {
            for arg in args {
                rewrite_operand(arg, by_local);
            }
        }
        MirStatementKind::RuntimeCall { call, .. } => {
            for arg in &mut call.args {
                rewrite_operand(arg, by_local);
            }
        }
        MirStatementKind::Construct { aggregate, .. } => {
            rewrite_aggregate(&mut aggregate.fields, by_local);
        }
    }
}

fn rewrite_terminator(
    kind: &mut MirTerminatorKind,
    by_local: &mut BTreeMap<MirLocalId, MirConstant>,
) {
    match kind {
        MirTerminatorKind::Return(Some(operand)) => rewrite_operand(operand, by_local),
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
        MirTerminatorKind::ReturnError(operand) => rewrite_operand(operand, by_local),
        MirTerminatorKind::TryCall { args, .. } => {
            for arg in args {
                rewrite_operand(arg, by_local);
            }
        }
        MirTerminatorKind::Branch { condition, .. } => rewrite_operand(condition, by_local),
        MirTerminatorKind::Switch { value, .. } => rewrite_operand(value, by_local),
    }
}

fn rewrite_value(value: &mut MirValue, by_local: &mut BTreeMap<MirLocalId, MirConstant>) {
    match &mut value.kind {
        MirValueKind::Operand(operand) => rewrite_operand(operand, by_local),
        MirValueKind::Closure(_) => {}
        MirValueKind::Unary { operand, .. } => rewrite_operand(operand, by_local),
        MirValueKind::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, by_local);
            rewrite_operand(rhs, by_local);
        }
        MirValueKind::Option(op) => rewrite_option_op(op, by_local),
        MirValueKind::TensorExtent { tensor, .. } => rewrite_operand(tensor, by_local),
    }
}

fn rewrite_option_op(op: &mut MirOptionOp, by_local: &mut BTreeMap<MirLocalId, MirConstant>) {
    match op {
        MirOptionOp::None => {}
        MirOptionOp::Some(operand) => rewrite_operand(operand, by_local),
        MirOptionOp::IsNil(operand) | MirOptionOp::IsNotNil(operand) => {
            rewrite_operand(operand, by_local);
        }
        MirOptionOp::Unwrap { value, .. } => rewrite_operand(value, by_local),
        MirOptionOp::Coalesce {
            value, fallback, ..
        } => {
            rewrite_operand(value, by_local);
            rewrite_operand(fallback, by_local);
        }
        MirOptionOp::Chain { base, .. } => rewrite_operand(base, by_local),
    }
}

fn rewrite_aggregate(
    fields: &mut MirAggregateFields,
    by_local: &mut BTreeMap<MirLocalId, MirConstant>,
) {
    match fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        rewrite_operand(operand, by_local);
                    }
                }
            }
        }
        MirAggregateFields::Named(named) => {
            for entry in named {
                rewrite_operand(&mut entry.value, by_local);
            }
        }
        MirAggregateFields::Keyed(keyed) => {
            for entry in keyed {
                rewrite_operand(&mut entry.key, by_local);
                rewrite_operand(&mut entry.value, by_local);
            }
        }
    }
}

fn rewrite_operand(operand: &mut MirOperand, by_local: &mut BTreeMap<MirLocalId, MirConstant>) {
    if let MirOperand::Place(place) = operand
        && place.projections.is_empty()
        && let MirPlaceBase::Local(local) = &place.base
        && let Some(constant) = by_local.get(local)
    {
        *operand = MirOperand::Constant(constant.clone());
    }
}

/// One direct call edge: the caller, its stage, and the call's arguments.
struct CallSite {
    /// The calling function; argument resolution reads its constant bindings.
    caller: MirFunctionId,
    /// Whether the caller is itself a device-stage function.
    device_caller: bool,
    /// The call's argument operands in signature order.
    args: Vec<MirOperand>,
    /// The calling block, so a binding qualifies only ahead of the call in
    /// the same block.
    block: MirBlockId,
    /// The call's statement index within its block.
    statement: usize,
}

impl CallSite {
    /// The literal this call passes at `position`, or `None`.
    ///
    /// A direct constant operand is one. A temp or whole-local read is one
    /// when the calling function stores exactly one whole constant to it, in
    /// this call's own block, ahead of this call, with no other store of any
    /// kind: the straight-line form `4 ∷ i32` reaches a call through. Anything
    /// computed, reassigned, defined in another block, or projected is left
    /// to the runtime value.
    fn literal(
        &self,
        bindings: &BTreeMap<MirFunctionId, FunctionBindings>,
        position: usize,
    ) -> Option<MirConstant> {
        let Some(operand) = self.args.get(position) else {
            return None;
        };
        match operand {
            MirOperand::Constant(constant) => Some(constant.clone()),
            MirOperand::Temp(temp) => bindings.get(&self.caller).and_then(|bindings| {
                bindings.constant_before(temp_key(*temp), self.block, self.statement)
            }),
            MirOperand::Place(place)
                if place.projections.is_empty() && matches!(place.base, MirPlaceBase::Local(_)) =>
            {
                let MirPlaceBase::Local(local) = place.base else {
                    return None;
                };
                bindings.get(&self.caller).and_then(|bindings| {
                    bindings.constant_before(local_key(local), self.block, self.statement)
                })
            }
            _ => None,
        }
    }
}

/// A whole- or partial-store site of one binding.
struct Store {
    /// The storing block.
    block: MirBlockId,
    /// The storing statement index within its block.
    statement: usize,
    /// Whether the store covers the whole binding (`false` for projections).
    whole: bool,
    /// The stored literal, when the store is a direct constant operand.
    constant: Option<MirConstant>,
}

/// The whole-store constants of one function's bindings.
#[derive(Default)]
struct FunctionBindings {
    /// Every store per binding, in walk order.
    stores: BTreeMap<BindingKey, Vec<Store>>,
}

/// One storage binding a call argument can read: a temporary or a local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BindingKey {
    Temp(MirTempId),
    Local(MirLocalId),
}

fn temp_key(temp: MirTempId) -> BindingKey {
    BindingKey::Temp(temp)
}

fn local_key(local: MirLocalId) -> BindingKey {
    BindingKey::Local(local)
}

impl FunctionBindings {
    /// Record one store.
    fn record(&mut self, key: BindingKey, store: Store) {
        self.stores.entry(key).or_default().push(store);
    }

    /// The single constant bound to `key` ahead of `(block, statement)`.
    ///
    /// The binding must have exactly one store: a whole store of a direct
    /// constant, in `block`, ahead of `statement`. Any other store anywhere —
    /// a second write, a projected write, a computed value, or a definition
    /// in another block — refuses the literal.
    fn constant_before(
        &self,
        key: BindingKey,
        block: MirBlockId,
        statement: usize,
    ) -> Option<MirConstant> {
        let stores = self.stores.get(&key)?;
        let [store] = stores.as_slice() else {
            return None;
        };
        if store.block != block || !store.whole || store.statement >= statement {
            return None;
        }
        store.constant.clone()
    }
}

/// Everything one scan learned about a program's call edges.
#[derive(Default)]
struct CallScan {
    /// Direct call sites per callee function id.
    calls: BTreeMap<MirFunctionId, Vec<CallSite>>,
    /// Kernels referenced outside a direct call edge: a function constant
    /// could reach a callee whose arguments the scan cannot see.
    opaque: BTreeSet<MirFunctionId>,
    /// Per-caller constant bindings, filled during the walk.
    bindings: BTreeMap<MirFunctionId, FunctionBindings>,
    /// Parameter modes per function id, filled before the walk: a `MutRef`
    /// argument aliases the caller's binding, so the callee can write the
    /// literal the store recorder saw.
    callee_param_modes: BTreeMap<MirFunctionId, Vec<MirParamMode>>,
    /// Source-id join for definition callees, filled before the walk.
    by_source: std::collections::HashMap<DefId, MirFunctionId>,
}

impl CallScan {
    fn program(&mut self, program: &MirProgram) {
        // The callee tables must cover the whole program before any call is
        // walked: a definition edge resolves, and a `MutRef` argument
        // refuses, against facts the walk itself does not establish.
        self.callee_param_modes = program
            .functions
            .iter()
            .map(|function| {
                (
                    function.id,
                    function.params.iter().map(|param| param.mode).collect(),
                )
            })
            .collect();
        for function in &program.functions {
            if let Some(source) = function.source {
                self.by_source.entry(source).or_insert(function.id);
            }
        }
        for caller in &program.functions {
            let device_caller = caller.shader_stage.is_some();
            self.walk_function(caller, device_caller);
        }
    }

    /// Record the stores a call's arguments imply: a `Place` argument whose
    /// callee parameter is a mutable borrow (or whose callee is unknown)
    /// aliases the caller's binding, and the callee can write it.
    fn record_argument_uses(
        &mut self,
        caller: MirFunctionId,
        callee: Option<MirFunctionId>,
        args: &[MirOperand],
        block: MirBlockId,
        statement: usize,
    ) {
        for (position, arg) in args.iter().enumerate() {
            let MirOperand::Place(place) = arg else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let Some(key) = binding_key(place) else {
                continue;
            };
            let written = callee
                .and_then(|callee| self.callee_param_modes.get(&callee))
                .and_then(|modes| modes.get(position))
                .is_none_or(|mode| *mode == MirParamMode::MutRef);
            if written {
                self.bindings.entry(caller).or_default().record(
                    key,
                    Store {
                        block,
                        statement,
                        whole: true,
                        constant: None,
                    },
                );
            }
        }
    }

    /// The callee function a call edge names, when the scan can resolve it.
    fn callee_function(&self, callee: &MirCallee) -> Option<MirFunctionId> {
        match callee {
            MirCallee::Function(id) => Some(*id),
            MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => Some(*id),
            MirCallee::Definition { source, .. } => self.by_source.get(source).copied(),
            MirCallee::Value(_) | MirCallee::Closure(_) => None,
        }
    }

    fn walk_function(&mut self, function: &MirFunction, device_caller: bool) {
        let caller = function.id;
        for block in &function.blocks {
            for (statement, stmt) in block.statements.iter().enumerate() {
                // Every store is recorded: a direct constant operand is the
                // only positive fact; every other store (computed, aggregate,
                // projected) contributes the refusing facts the lookup reads.
                let store = |scan: &mut Self, place: &MirPlace, constant: Option<MirConstant>| {
                    if let Some(key) = binding_key(place) {
                        scan.bindings.entry(caller).or_default().record(
                            key,
                            Store {
                                block: block.id,
                                statement,
                                whole: place.projections.is_empty(),
                                constant,
                            },
                        );
                    }
                };
                match &stmt.kind {
                    MirStatementKind::Assign { place, value } => {
                        let constant = match &value.kind {
                            MirValueKind::Operand(MirOperand::Constant(constant)) => {
                                Some(constant.clone())
                            }
                            _ => None,
                        };
                        store(self, place, constant);
                        match &value.kind {
                            MirValueKind::Operand(operand) => {
                                self.scan_operands(std::slice::from_ref(operand));
                            }
                            MirValueKind::Closure(_) => {}
                            MirValueKind::Unary { operand, .. } => {
                                self.scan_operands(std::slice::from_ref(operand));
                            }
                            MirValueKind::Binary { lhs, rhs, .. } => {
                                self.scan_operands(std::slice::from_ref(lhs));
                                self.scan_operands(std::slice::from_ref(rhs));
                            }
                            MirValueKind::Option(op) => self.scan_option_op(op),
                            MirValueKind::TensorExtent { tensor, .. } => {
                                self.scan_operands(std::slice::from_ref(tensor));
                            }
                        }
                    }
                    MirStatementKind::Call {
                        destination,
                        callee,
                        args,
                    } => {
                        self.callee(caller, callee, device_caller, args, block.id, statement);
                        let resolved = self.callee_function(callee);
                        self.record_argument_uses(caller, resolved, args, block.id, statement);
                        self.scan_operands(args);
                        if let Some(place) = destination {
                            store(self, place, None);
                        }
                    }
                    MirStatementKind::RuntimeCall { destination, call } => {
                        // An intrinsic's parameter modes are not in the
                        // program table; every place argument is a possible
                        // write through an alias.
                        self.record_argument_uses(caller, None, &call.args, block.id, statement);
                        self.scan_operands(&call.args);
                        if let Some(place) = destination {
                            store(self, place, None);
                        }
                    }
                    MirStatementKind::Construct {
                        destination,
                        aggregate,
                    } => {
                        store(self, destination, None);
                        let mut operands = Vec::new();
                        collect_aggregate_operands(&aggregate.fields, &mut operands);
                        self.scan_operands(&operands);
                    }
                }
            }
            self.scan_terminator(caller, &block.terminator.kind, device_caller, block.id);
        }
    }

    fn callee(
        &mut self,
        caller: MirFunctionId,
        callee: &MirCallee,
        device_caller: bool,
        args: &[MirOperand],
        block: MirBlockId,
        statement: usize,
    ) {
        match callee {
            MirCallee::Function(id) => {
                self.calls.entry(*id).or_default().push(CallSite {
                    caller,
                    device_caller,
                    args: args.to_vec(),
                    block,
                    statement,
                });
            }
            MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => {
                self.calls.entry(*id).or_default().push(CallSite {
                    caller,
                    device_caller,
                    args: args.to_vec(),
                    block,
                    statement,
                });
            }
            // A closure or a non-function operand callee cannot be attributed
            // to one kernel here; the function-constant scan has already
            // marked a kernel whose constant reached a local.
            MirCallee::Value(_) | MirCallee::Closure(_) => {}
            MirCallee::Definition { source, .. } => {
                if let Some(&callee) = self.by_source.get(source) {
                    self.calls.entry(callee).or_default().push(CallSite {
                        caller,
                        device_caller,
                        args: args.to_vec(),
                        block,
                        statement,
                    });
                }
            }
        }
    }

    fn scan_terminator(
        &mut self,
        caller: MirFunctionId,
        kind: &MirTerminatorKind,
        device_caller: bool,
        block: MirBlockId,
    ) {
        match kind {
            MirTerminatorKind::Return(Some(operand)) => {
                self.scan_operands(std::slice::from_ref(operand));
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => {}
            MirTerminatorKind::ReturnError(operand) => {
                self.scan_operands(std::slice::from_ref(operand));
            }
            MirTerminatorKind::TryCall {
                callee,
                args,
                destination,
                ..
            } => {
                self.callee(caller, callee, device_caller, args, block, usize::MAX);
                let resolved = self.callee_function(callee);
                self.record_argument_uses(caller, resolved, args, block, usize::MAX);
                self.scan_operands(args);
                if let Some(place) = destination
                    && let Some(key) = binding_key(place)
                {
                    // A terminator store sits at the block's end; no call in
                    // the block can read past it.
                    self.bindings.entry(caller).or_default().record(
                        key,
                        Store {
                            block,
                            statement: usize::MAX,
                            whole: place_projections_empty(place),
                            constant: None,
                        },
                    );
                }
            }
            MirTerminatorKind::Branch { condition, .. } => {
                self.scan_operands(std::slice::from_ref(condition));
            }
            MirTerminatorKind::Switch { value, .. } => {
                self.scan_operands(std::slice::from_ref(value));
            }
        }
    }

    fn scan_option_op(&mut self, op: &MirOptionOp) {
        let mut operands = Vec::new();
        collect_option_op_operands(op, &mut operands);
        self.scan_operands(&operands);
    }

    fn scan_operands(&mut self, operands: &[MirOperand]) {
        for operand in operands {
            if let MirOperand::Constant(MirConstant::Function(id)) = operand {
                self.opaque.insert(*id);
            }
        }
    }
}

/// Whether a place names its whole binding (no projections).
fn place_projections_empty(place: &MirPlace) -> bool {
    place.projections.is_empty()
}

/// The storage binding a place names, when it names one whole.
fn binding_key(place: &MirPlace) -> Option<BindingKey> {
    match &place.base {
        MirPlaceBase::Temp(temp) => Some(temp_key(*temp)),
        MirPlaceBase::Local(local) => Some(local_key(*local)),
    }
}

/// Collect the operands of an aggregate construction, including spreads.
fn collect_aggregate_operands(fields: &MirAggregateFields, operands: &mut Vec<MirOperand>) {
    match fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                match item {
                    MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
                        operands.push(operand.clone());
                    }
                }
            }
        }
        MirAggregateFields::Named(named) => {
            for entry in named {
                operands.push(entry.value.clone());
            }
        }
        MirAggregateFields::Keyed(keyed) => {
            for entry in keyed {
                operands.push(entry.key.clone());
                operands.push(entry.value.clone());
            }
        }
    }
}

/// Collect the operands of an option operation.
fn collect_option_op_operands(op: &MirOptionOp, operands: &mut Vec<MirOperand>) {
    match op {
        MirOptionOp::None => {}
        MirOptionOp::Some(operand) => operands.push(operand.clone()),
        MirOptionOp::IsNil(operand) | MirOptionOp::IsNotNil(operand) => {
            operands.push(operand.clone());
        }
        MirOptionOp::Unwrap { value, .. } => operands.push(value.clone()),
        MirOptionOp::Coalesce {
            value, fallback, ..
        } => {
            operands.push(value.clone());
            operands.push(fallback.clone());
        }
        MirOptionOp::Chain { base, .. } => operands.push(base.clone()),
    }
}
