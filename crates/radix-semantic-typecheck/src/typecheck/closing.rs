//! Closing-role registration, conversation method typing, and closable-cycle warnings.
//!
//! `ordering.rs` dispatches marked local interfaces and imported role metadata here.
//! Local dispatch follows signature collection in `collect.rs` and checks the HIR
//! method shape; imported registration trusts the resolver's role metadata. The
//! first valid claim sets `TypeTable::closing_contract`; `None` means no role has
//! been registered, and a conflicting claim diagnoses without replacing it.
//!
//! `call.rs` supplies a receiver type, method spelling, and mutable argument HIR
//! for `close()` and `resource_id(kind)`. `contract_bound.rs`, through `ordering.rs`,
//! queries built-in closing conformance; `duplicability.rs` also reads declared
//! closing membership. All handles must use the checker's resolver, type table,
//! and matching interner. Argument checking annotates HIR and updates inference;
//! signature construction interns types, and failures append diagnostics. Even a
//! known, non-error result type can accompany a refused call: callers must inspect
//! diagnostics. No routine closes resources or authenticates native identifiers.
//!
//! The coordinator in `mod.rs` scans for cycles after item bodies, but before the
//! entry block and HIR type finalization. The scan reads local aggregate HIR plus
//! collected field/conformance tables without mutating HIR. It warns about possible
//! retention, not observed runtime reachability: only the supported type forms are
//! traversed, and searches stop beyond depth 64. Silence does not prove automatic
//! closing. Runtime cleanup and resource operations live elsewhere.
//!
//! These routines perform no file or process I/O and do not roll back diagnostics
//! or type/argument mutations. Arena handles are assumed valid; out-of-range type
//! or symbol indices can panic in their accessors rather than produce source errors.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirCallArg, HirInterface, HirItemKind, HirModule};
use radix_lexer::Span;
use radix_types::{
    AppliedArg, ContractRef, FuncSig, ParamType, Primitive, SemanticParamMode, Type, TypeId,
};

use super::TypeChecker;
use crate::radix_contract::{CLOSING_METHOD, RadixContractRole, contract_error};
use crate::{SemanticError, SemanticErrorKind, WarningKind};

/// `@ radix contract "closing"` on an implendum whose shape is not
/// `Name { close() → bivalens ⇥ textus }`.
const ISSUE_CLOSING_CONTRACT_SHAPE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::RadixContractClosingShape;

/// A second implendum claims the closing role in one unit.
const ISSUE_CLOSING_CONTRACT_DUPLICATE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::RadixContractDuplicate;

impl TypeChecker<'_> {
    /// Register an interface already identified as carrying the local closing role.
    ///
    /// `def_id` must identify `interface` in the current analysis. A missing
    /// interner or a shape mismatch emits `radix_contract_closing_shape` and
    /// leaves the existing role unchanged. A valid shape claims the role unless
    /// another definition already owns it, in which case a duplicate is diagnosed.
    /// Annotation parsing and placement checks belong to the caller.
    pub(super) fn register_local_closing_contract(
        &mut self,
        def_id: DefId,
        interface: &HirInterface,
        span: Span,
    ) {
        if !self.closing_contract_shape_ok(interface) {
            self.errors
                .push(contract_error(span, ISSUE_CLOSING_CONTRACT_SHAPE));
            return;
        }
        self.claim_closing_contract(def_id, span);
    }

    /// Claim the closing role if the resolver marks this imported definition as closing.
    ///
    /// Missing, unknown, and other roles do nothing. Imported method shapes are
    /// not rechecked here; the resolver's file-interface metadata is trusted.
    /// A conflicting claim reports a duplicate at the default span because no
    /// local declaration span is supplied.
    pub(super) fn register_imported_closing_contract(&mut self, def_id: DefId) {
        if self
            .resolver
            .imported_contract_role(def_id)
            .and_then(RadixContractRole::parse)
            == Some(RadixContractRole::Closing)
        {
            self.claim_closing_contract(def_id, Span::default());
        }
    }

    /// Keep a single closing-role identity, allowing repeated claims by that definition.
    ///
    /// A conflict appends a diagnostic rather than overwriting the first identity,
    /// so built-in conformance does not change as more declarations are collected.
    fn claim_closing_contract(&mut self, def_id: DefId, span: Span) {
        match self.types.closing_contract {
            Some(existing) if existing != def_id => {
                self.errors
                    .push(contract_error(span, ISSUE_CLOSING_CONTRACT_DUPLICATE));
            }
            _ => self.types.closing_contract = Some(def_id),
        }
    }

    /// Recognize one zero-argument `close` method with primitive bool/text exits.
    ///
    /// The interface must be nongeneric and spell the method through the matching
    /// interner. Return types are inspected directly, without alias expansion or
    /// inference resolution. This predicate does not inspect method posture:
    /// successful recognition alone does not prove the method is synchronous.
    fn closing_contract_shape_ok(&self, interface: &HirInterface) -> bool {
        let [method] = interface.methods.as_slice() else {
            return false;
        };
        let names_close = self
            .interner
            .is_some_and(|interner| interner.resolve(method.name) == CLOSING_METHOD);
        let returns_bool = method
            .ret_ty
            .is_some_and(|ret| matches!(self.types.get(ret), Type::Primitive(Primitive::Bool)));
        let fails_text = method
            .err_ty
            .is_some_and(|err| matches!(self.types.get(err), Type::Primitive(Primitive::String)));
        interface.type_params.is_empty()
            && method.params.is_empty()
            && names_close
            && returns_bool
            && fails_text
    }

    /// Whether a bare or typed `sermo` satisfies the registered closing contract.
    ///
    /// Both the contract definition identity and its empty argument list must
    /// match; a similarly named interface is insufficient. Returns false if no
    /// closing role or no conversation shape is known, without emitting errors.
    /// `sermo_shape` resolves outer inference/aliases but does not peel reference
    /// wrappers; payload types do not affect this closing-role test.
    pub(super) fn builtin_satisfies_closing(
        &self,
        witness: TypeId,
        required: &ContractRef,
    ) -> bool {
        self.types.closing_contract == Some(required.contract)
            && required.args.is_empty()
            && self.sermo_shape(witness).is_some()
    }

    /// Type a conversation's request for a retained native resource identifier.
    ///
    /// Returns `None` without checking arguments when the receiver or method name
    /// does not match. A recognized call accepts no explicit type arguments and
    /// requires resource identity support when a backend is selected. Rejection
    /// checks argument expressions for further diagnostics and returns `Some(error_type)`.
    /// Otherwise checks one owned `textus` argument and a `numerus` result with
    /// alternate exit `textus`. Argument or error-sink diagnostics do not replace
    /// that result type. `method_name` is the spelling supplied by `call.rs`, and
    /// `span` normally identifies its receiver for diagnostics. Authenticating the
    /// kind and retained lease is outside this routine; accepting the call does
    /// not prove the resource exists or is still open.
    pub(super) fn check_sermo_resource_id(
        &mut self,
        receiver_ty: TypeId,
        method_name: &str,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: Span,
    ) -> Option<TypeId> {
        if method_name != "resource_id" || self.sermo_shape(receiver_ty).is_none() {
            return None;
        }
        if !explicit_type_args.is_empty() {
            self.typecheck_call_arg_exprs(args);
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::DirectionalViewMethodTypeArgs,
                span,
            );
            return Some(self.error_type);
        }
        if self.config.check_backend && !self.config.target.supports_resource_identity() {
            self.typecheck_call_arg_exprs(args);
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::StreamResourceTargetUnsupported,
                span,
            );
            return Some(self.error_type);
        }
        let text = self.types.primitive(Primitive::String);
        let ret = self.types.primitive(Primitive::Int);
        let sig = FuncSig {
            type_params: Vec::new(),
            params: vec![ParamType {
                ty: text,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            }],
            ret,
            err: Some(text),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        // Use the ordinary call checks so the builtin shares argument-store and
        // alternate-exit rules with declared functions, without a nominal method row.
        self.check_call_args(&sig, args, span);
        self.reject_failable_call(&sig, span);
        Some(ret)
    }

    /// Type `close()` on a bare or typed conversation as `bivalens` failing with `textus`.
    ///
    /// Returns `None` without checking arguments for other receivers or method
    /// names. Explicit type arguments or any value arguments are checked for
    /// additional errors, diagnosed, and return `Some(error_type)`. A valid call
    /// checks the current alternate-exit context via `reject_failable_call` but
    /// retains `Some(bivalens)` even if that check emits an error, including a
    /// missing error sink. Unlike bounded-method checking, this path does not
    /// replace the result with the error sentinel on that refusal. This routine
    /// only checks the call contract; it performs no cleanup.
    pub(super) fn check_sermo_close(
        &mut self,
        receiver_ty: TypeId,
        method_name: &str,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: Span,
    ) -> Option<TypeId> {
        if method_name != CLOSING_METHOD || self.sermo_shape(receiver_ty).is_none() {
            return None;
        }
        if !explicit_type_args.is_empty() {
            self.typecheck_call_arg_exprs(args);
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::DirectionalViewMethodTypeArgs,
                span,
            );
            return Some(self.error_type);
        }
        if !args.is_empty() {
            self.typecheck_call_arg_exprs(args);
            self.wrong_arity_with_arg(
                radix_diagnostics::DiagnosticId::MethodAcceptsNoArguments,
                span,
                "method",
                "sermo.close",
            );
            return Some(self.error_type);
        }
        let ret = self.bool_type();
        let sig = FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret,
            err: Some(self.types.primitive(Primitive::String)),
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        };
        self.reject_failable_call(&sig, span);
        Some(ret)
    }

    /// Warn about closable retention in possible cycles among local aggregates.
    ///
    /// Requires collected struct fields and declared contracts from the same HIR.
    /// Struct constant fields are excluded; enum common and variant fields are
    /// all considered. Only local struct/enum definitions are graph vertices,
    /// though closable payload lookup may inspect collected imported structs.
    /// Every selected field of a cyclic owner warns if the owner declares closing
    /// or the field can hold a closable value under the bounded traversal below.
    /// The warned field need not itself be an edge that closes the cycle: a
    /// resource held alongside the cycle can also be retained by that owner.
    /// Enum variants share one vertex, so mutually exclusive payloads can still
    /// contribute edges to the same possible-cycle approximation.
    ///
    /// Appends `ClosableInCycle` warnings at field spans without modifying HIR.
    /// Diagnostic `type` and `field` names are empty without an interner. An empty
    /// result does not establish that runtime values will be closed.
    #[doc(hidden)]
    pub fn warn_closable_cycles(&mut self, hir: &HirModule) {
        // Keep field order for diagnostics, but collapse reachability by owner:
        // one enum vertex represents every possible variant's outgoing fields.
        let mut fields: Vec<(DefId, Span, radix_lexer::Symbol, TypeId)> = Vec::new();
        let mut nodes = FxHashSet::default();
        // Record the first item per DefId so duplicate-id tie-breaking matches
        // the prior `hir.items.iter().find(...)` scan in O(1) per warned field.
        let mut owner_names: FxHashMap<DefId, Option<radix_lexer::Symbol>> = FxHashMap::default();
        for item in &hir.items {
            let owner_sym = match &item.kind {
                HirItemKind::Struct(genus) => {
                    nodes.insert(item.def_id);
                    for field in &genus.fields {
                        if field.modifier != Some(radix_syntax::FieldModifier::Const) {
                            fields.push((item.def_id, field.span, field.name, field.ty));
                        }
                    }
                    Some(genus.name)
                }
                HirItemKind::Enum(discretio) => {
                    nodes.insert(item.def_id);
                    let variant_fields = discretio.variants.iter().flat_map(|v| &v.fields);
                    for field in discretio.commune_fields.iter().chain(variant_fields) {
                        fields.push((item.def_id, field.span, field.name, field.ty));
                    }
                    Some(discretio.name)
                }
                _ => None,
            };
            if self.interner.is_some() {
                owner_names.entry(item.def_id).or_insert(owner_sym);
            }
        }

        let mut edges: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
        let mut self_edges = FxHashSet::default();
        for (owner, _, _, ty) in &fields {
            let mut targets = Vec::new();
            referenced_nominals(self.types, *ty, &mut targets, 0);
            targets.retain(|target| nodes.contains(target));
            if targets.contains(owner) {
                self_edges.insert(*owner);
            }
            edges.entry(*owner).or_default().extend(targets);
        }
        // An SCC of size one is cyclic only if it also has an explicit self-edge.
        let component = radix_types::type_graph::strongly_connected_components(&nodes, &edges);
        let mut sizes: FxHashMap<usize, usize> = FxHashMap::default();
        for index in component.values() {
            *sizes.entry(*index).or_default() += 1;
        }
        let cyclic = |def: DefId| {
            self_edges.contains(&def)
                || component
                    .get(&def)
                    .is_some_and(|index| sizes.get(index).copied().unwrap_or(0) > 1)
        };

        for (owner, span, name, ty) in fields {
            // Each field needs its own payload search: sharing a visited set here
            // would let an earlier field suppress a later field's diagnostic.
            let owner_closable = self.def_is_closable(owner);
            if !cyclic(owner)
                || !(owner_closable
                    || self.type_holds_closable(ty, &cyclic, &mut FxHashSet::default(), 0))
            {
                continue;
            }
            let (owner_name, field_name) = self.interner.map_or_else(
                || (String::new(), String::new()),
                |interner| {
                    let owner_name = owner_names
                        .get(&owner)
                        .copied()
                        .flatten()
                        .map_or_else(String::new, |sym| interner.resolve(sym).to_owned());
                    (owner_name, interner.resolve(name).to_owned())
                },
            );
            self.errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ClosableInCycle,
                    SemanticErrorKind::Warning(WarningKind::ClosableInCycle),
                    span,
                )
                .with_arg("type", owner_name)
                .with_arg("field", field_name),
            );
        }
    }

    /// Whether `def` explicitly declares the interface selected for the closing role.
    ///
    /// Returns false without a registered role or a declaration-table entry.
    /// This tests nominal membership, not method-signature validity: collection
    /// keeps declared contracts even when conformance diagnostics were emitted.
    /// It does not implement the separate built-in `sermo` exception.
    pub(super) fn def_is_closable(&self, def: DefId) -> bool {
        let Some(contract) = self.types.closing_contract else {
            return false;
        };
        self.contracts
            .implemented_contracts
            .get(&def)
            .is_some_and(|declared| declared.iter().any(|c| c.contract == contract))
    }

    /// Whether the supported type forms expose a closable payload for a warning.
    ///
    /// Conversations, the closing interface itself, and structs declaring closing
    /// qualify directly. Other noncyclic structs are inspected through their
    /// instance fields. Cyclic structs are not expanded because their own fields
    /// are checked separately, avoiding duplicate warnings at incoming references.
    /// `seen` is shared across a field's search to avoid revisiting definitions.
    /// Beyond depth 64 the search returns false, so this is not an exhaustive
    /// proof of absence. Enum payloads are not expanded here. Applied types are
    /// traversed as their base and type arguments, not by substituting arguments
    /// into the base struct's declared fields; this is not an instance layout walk.
    fn type_holds_closable(
        &self,
        ty: TypeId,
        cyclic: &dyn Fn(DefId) -> bool,
        seen: &mut FxHashSet<DefId>,
        depth: usize,
    ) -> bool {
        if depth > 64 {
            return false;
        }
        if self.sermo_shape(ty).is_some() {
            return true;
        }
        let next = depth + 1;
        match self.types.get(ty) {
            Type::Struct(def) => {
                self.def_is_closable(*def)
                    || (!cyclic(*def)
                        && seen.insert(*def)
                        && self.struct_fields_hold_closable(*def, cyclic, seen, next))
            }
            Type::Interface(def) => self.types.closing_contract == Some(*def),
            _ => {
                let mut children = Vec::new();
                child_types(self.types.get(ty), &mut children);
                children
                    .into_iter()
                    .any(|child| self.type_holds_closable(child, cyclic, seen, next))
            }
        }
    }

    /// Search collected nonconstant fields, sharing the caller's depth and visited set.
    ///
    /// A missing struct row returns false. Nested field types use the same cycle
    /// predicate as the owner graph; no nominal fields are synthesized here.
    fn struct_fields_hold_closable(
        &self,
        def: DefId,
        cyclic: &dyn Fn(DefId) -> bool,
        seen: &mut FxHashSet<DefId>,
        depth: usize,
    ) -> bool {
        self.nominals.structs.get(&def).is_some_and(|info| {
            info.fields
                .values()
                .filter(|field| field.modifier != Some(radix_syntax::FieldModifier::Const))
                .any(|field| self.type_holds_closable(field.ty, cyclic, seen, depth))
        })
    }
}

/// Append nominal struct/enum references visible through supported type wrappers.
///
/// Nominal definitions are leaves: their fields produce separate graph edges in
/// the caller. Existing output is retained, duplicates are allowed, and branches
/// deeper than 64 are omitted. Handles must belong to `types`; this helper does
/// not resolve inference variables or restrict references to local definitions.
fn referenced_nominals(
    types: &radix_types::TypeTable,
    ty: TypeId,
    out: &mut Vec<DefId>,
    depth: usize,
) {
    if depth > 64 {
        return;
    }
    match types.get(ty) {
        Type::Struct(def) | Type::Enum(def) => out.push(*def),
        other => {
            let mut children = Vec::new();
            child_types(other, &mut children);
            for child in children {
                referenced_nominals(types, child, out, depth + 1);
            }
        }
    }
}

/// Append child type handles used by the cycle and closable-payload searches.
///
/// Follows the listed collection, reference, alias, async, and aggregate forms;
/// map keys and values and both async exit types are included. Applied types
/// contribute the base and type arguments, not size arguments. Nominal fields,
/// function signatures, and unlisted type forms are not traversed. In particular,
/// this is not a general type visitor: tensor/vector/matrix elements are omitted.
/// The caller owns recursion, depth limits, and visited-definition tracking.
fn child_types(ty: &Type, out: &mut Vec<TypeId>) {
    match ty {
        Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Cursor(inner)
        | Type::Promise(inner) => out.push(*inner),
        Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => out.push(*element),
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => out.extend([*key, *value]),
        Type::Record(fields) => out.extend(fields.values().copied()),
        Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => {
            out.extend(members.iter().copied());
        }
        Type::Applied(base, args) => {
            out.push(*base);
            out.extend(args.iter().filter_map(|arg| match arg {
                AppliedArg::Type(arg) => Some(*arg),
                AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
            }));
        }
        _ => {}
    }
}
