//! Typed-HIR body checks shared by kernel legality and ordinary-helper eligibility.
//!
//! `kernel_legality` supplies local callable/member facts, resolver metadata, type/index arenas,
//! interner, resolved tensor-edge policies, and a diagnostic sink from the same analysis. This
//! file classifies signatures, selected value-type sites, effects, and statically recognized
//! calls. It does not infer helper eligibility, decide target capability, or lower device code.
//! `kernel_legality_types` classifies nested value families; fragment definitions and additional
//! device-region restrictions have separate owners.
//!
//! Entry kernels receive signature and lane-ABI checks. Callbacks and admitted helpers receive
//! the same device rules without the launch ABI. Region views receive body checks only, with
//! imported namespace calls treated as launches; fragment bodies receive only a raw-lane scan.
//! Host walks check recognized calls to local private entry kernels, not arbitrary host effects
//! or imported namespace visibility. The coordinator normally runs legality only while earlier
//! diagnostics are error-free; these routines themselves do not establish that precondition.
//!
//! All walks borrow HIR and companion tables without mutation. Violations accumulate through
//! the shared deduplicating sink rather than stopping traversal globally. Optional expression
//! and local types are inspected only where present and requested by a rule; missing types do
//! not produce diagnostics here. Explicitly refused async/read forms can stop at their node,
//! so these scans are not exhaustive call inventories below every rejected expression.
//!
//! Function walks return recognized local device callees and exact custom-policy callbacks in
//! visit order, including duplicates, for the coordinator's graph and requirement inference.
//! Region and host walks return no graph facts. Function parameter defaults are not walked by
//! the shared function-body path. No files are accessed, tools launched, or device work executed;
//! later target admission, composition, and MIR validation must still succeed.

use super::kernel_legality::struct_def_from_type;
use super::kernel_legality::{
    Env, ISSUE_ASYNC, ISSUE_HOST_CALL, ISSUE_HOST_EFFECT, ISSUE_HOST_TYPE, ISSUE_KERNEL_INT,
    ISSUE_NUMERIC_WIDTH_REQUIRED, ISSUE_PACKED_TENSOR_WRITE, ISSUE_POSITIONAL_LANE_PARAM,
    ISSUE_PRIVATE_HOST_CALL, ISSUE_RANGED_FLOAT_NOT_BUILT, ISSUE_RAW_LANE_ID,
    ISSUE_RAW_LANE_ID_PARAM, ISSUE_RECOVERY, ISSUE_SATURATING_FLOAT_NOT_BUILT,
    ISSUE_TYPED_ERROR_CHANNEL, ISSUE_UNBOUNDED_LIST_SIZE, ISSUE_UNBOUNDED_LOOP, ISSUE_WORKGROUP,
    Sink,
};
use super::kernel_legality_types::{
    FAMILY_ATOMIC, FAMILY_DECIMAL, FAMILY_INT, FAMILY_RANGED_FLOAT, FAMILY_SATURATING_FLOAT,
    FAMILY_SIGNED, FAMILY_UNBOUNDED_LIST_SIZE, FAMILY_UNSIGNED, host_only_family,
};
use crate::file_interface::{InterfaceDeviceRole, InterfaceDeviceVisibility};
use crate::{
    NumericWidth, Primitive, ResolvedTensorEdgePolicy, SymbolKind, Type, TypeId, WarningKind,
};
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction,
    HirLocal, HirStatementKind,
};
use radix_intrinsics::{IntrinsicParamKind, IntrinsicReceiver, mir_collection_op};
use radix_lexer::{Span, Symbol};
use radix_types::{MirCollectionOp, MirKernelBuiltin};

/// Check one `@ nucleum` definition: signature rules (async and generator
/// posture, parameter and return types, the error channel), the lane ABI, and
/// the body rules over the whole function body.
///
/// Returns recognized local kernel/helper calls and exact policy callbacks in visit order,
/// including duplicates. Imported namespace contracts are checked without adding local graph
/// edges. Violations go through `sink`, not a failure return. A missing body still receives
/// signature checks; defaults are not visited. The borrowed tables must satisfy `Env`'s identity
/// and arena preconditions; corrupt handles may panic in their accessors.
pub(super) fn check_kernel_function(
    env: &Env<'_>,
    sink: &mut Sink,
    function: &HirFunction,
    span: Span,
) -> Vec<DefId> {
    walk_kernel_body(env, sink, function, span, true)
}

/// Check one custom tensor-edge-policy method (the `remap` or `transform`
/// member of a resolved custom `limes` policy) under the device body rules.
///
/// Such a method is ordinary source — not marked `@ nucleum` — but the policy
/// machinery runs it as device code, so its body must satisfy the same
/// host-free rules as a kernel body. It has no kernel launch ABI, so the
/// positional-lane and builtin-parameter-name checks are skipped, but raw builtin calls are
/// still refused. Returns recognized callees like `check_kernel_function`. The eligibility pass
/// also uses this entry point for ordinary candidates, and the legality coordinator uses it for
/// supplied helpers; the caller, not this routine, selects which definition to inspect.
pub(super) fn check_policy_callback(
    env: &Env<'_>,
    sink: &mut Sink,
    function: &HirFunction,
    span: Span,
) -> Vec<DefId> {
    walk_kernel_body(env, sink, function, span, false)
}

/// Run signature/body rules and collect recognized device callees, without parameter defaults.
/// Policy callbacks pass `check_lane_abi: false`: they share the body, type and
/// effect checks but not the kernel launch ABI. A function without a body (a
/// signature-only surface) has only its signature checked.
fn walk_kernel_body(
    env: &Env<'_>,
    sink: &mut Sink,
    function: &HirFunction,
    span: Span,
    check_lane_abi: bool,
) -> Vec<DefId> {
    let mut walk = KernelWalk {
        env,
        sink,
        function_span: span,
        callees: Vec::new(),
        quiet: 0,
        last_scribe_span: None,
        check_lane_abi,
        region: false,
        space_axis_bindings: FxHashSet::default(),
    };
    walk.check_signature(function);
    if let Some(body) = &function.body {
        walk.visit_block(body);
    }
    walk.callees
}

/// Check the statements — and the optional tail expression — of a
/// `fac machina` region under the kernel body rules.
///
/// The block is kernel code by definition, but it is not a function: no
/// signature and no lane ABI apply, so the walk starts at the statements
/// directly. In region mode a call is a launch: imported and local kernels must
/// be public, while ordinary helpers are refused. Call facts are dropped because a
/// region contributes no kernel-graph root; launch counting is the device-region pass's own scan.
pub(super) fn check_region_body(
    env: &Env<'_>,
    sink: &mut Sink,
    region: &super::device_region::RegionBody<'_>,
) {
    let mut walk = KernelWalk {
        env,
        sink,
        function_span: region.span,
        callees: Vec::new(),
        quiet: 0,
        last_scribe_span: None,
        check_lane_abi: false,
        region: true,
        space_axis_bindings: FxHashSet::default(),
    };
    for statement in region.statements {
        walk.visit_stmt(statement);
    }
    if let Some(tail) = region.tail {
        walk.visit_expr(tail);
    }
}

/// Check one non-kernel function body for calls to private kernels; nothing
/// else about host code is this file's question.
pub(super) fn check_host_function(env: &Env<'_>, sink: &mut Sink, function: &HirFunction) {
    if let Some(body) = &function.body {
        check_host_block(env, sink, body);
    }
}

/// Check host statements — a function body or the module entry block — for
/// calls to private kernels. Host effects and host types are legal in host
/// code by definition.
pub(super) fn check_host_block(env: &Env<'_>, sink: &mut Sink, block: &HirBlock) {
    HostWalk { env, sink }.visit_block(block);
}

// ---------------------------------------------------------------------------
// Kernel bodies
// ---------------------------------------------------------------------------

/// One device-body traversal: reports violations through `sink` and collects
/// the direct kernel callees of the walked body.
struct KernelWalk<'a, 'e> {
    env: &'a Env<'e>,
    sink: &'a mut Sink,
    /// Span of the whole function (or region): the anchor for signature-level
    /// diagnostics and the fallback when a construct carries no closer span
    /// of its own (a local without an initializer).
    function_span: Span,
    /// Definition ids of the kernels called from this body, in visit order:
    /// path calls, struct-method calls, and exact policy-callback members.
    callees: Vec<DefId>,
    /// Depth of subtrees whose value types are not checked: operands of a
    /// host operation (the operation itself is the violation) and error
    /// payloads (a kernel's only error channel is text, and the payload is a
    /// message, not a stored device value).
    quiet: u32,
    /// Span of the most recently reported `scribe` host effect, used to deduplicate
    /// split statements from multi-argument deprecated output forms.
    last_scribe_span: Option<Span>,
    /// Callback candidates use device body rules but have no kernel launch
    /// ABI, so positional-lane and builtin-name checks do not apply.
    check_lane_abi: bool,
    /// The walk covers a `fac machina` region: namespace contracts must describe public entry
    /// kernels. Local calls retain the ordinary device-body membership check.
    region: bool,
    /// Compiler-created destructuring locals of a space lane head, scoped to that loop.
    space_axis_bindings: FxHashSet<DefId>,
}

impl KernelWalk<'_, '_> {
    /// Signature rules: async and generator posture, parameter and return
    /// types, the error channel, and — for kernels only — the lane ABI.
    fn check_signature(&mut self, function: &HirFunction) {
        // The legacy boolean flags and the canonical posture are consulted
        // together: either can carry the fact depending on how the function
        // reached HIR.
        if function.is_async || function.posture.is_async() {
            self.sink.report(
                ISSUE_ASYNC,
                self.function_span,
                &[("construct", "async_function")],
            );
        }
        if function.is_generator || function.posture.is_stream() {
            self.sink.report(
                ISSUE_ASYNC,
                self.function_span,
                &[("construct", "generator_function")],
            );
        }
        for param in &function.params {
            self.check_type(param.ty, param.span, "parameter");
            if (matches!(param.mode, radix_hir::HirParamMode::Mut)
                || self.env.types.is_mut_view(param.ty))
                && let Some(width) = packed_tensor_element_width(param.ty, self.env.types)
            {
                self.sink.report(
                    ISSUE_PACKED_TENSOR_WRITE,
                    param.span,
                    &[("type", &width.faber_marker()), ("site", "parameter")],
                );
            }
        }
        if let Some(ret) = function.ret_ty {
            self.check_type(ret, self.function_span, "return");
        }
        // The one admitted error channel is `⇥ text`: failure reporting on a
        // device is a text message, not a typed value.
        if let Some(err) = function.err_ty
            && !matches!(self.env.types.get(err), Type::Primitive(Primitive::String))
        {
            let kernel = self.env.interner.resolve(function.name);
            self.sink.report(
                ISSUE_TYPED_ERROR_CHANNEL,
                self.function_span,
                &[("kernel", kernel)],
            );
        }
        if self.check_lane_abi {
            self.check_lane_parameters(function);
        }
    }

    /// Lane-id plumbing in the signature.
    ///
    /// A parameter named after a thread-id builtin is the raw lane id under
    /// another spelling — the name alone selects the builtin in the device
    /// ABI — and is rejected. A positional trailing `u32` of any other name is
    /// still the compiler-bound lane id of the `(inputs…, output, index)`
    /// kernel ABI in `radix-mir`, so this signature heuristic draws a warning recommending `filum`.
    /// It does not verify that an earlier parameter actually serves as the output.
    fn check_lane_parameters(&mut self, function: &HirFunction) {
        for param in &function.params {
            let name = self.env.interner.resolve(param.name);
            if let Some(builtin) = MirKernelBuiltin::from_spelling(name) {
                self.sink.report(
                    ISSUE_RAW_LANE_ID_PARAM,
                    param.span,
                    &[("builtin", builtin.spelling()), ("parameter", name)],
                );
            }
        }
        // The positional lane binds only in the store-through-output ABI
        // `(inputs…, output, index)`: a value-returning kernel has no output
        // parameter, and fewer than three parameters cannot spell the shape,
        // so in both cases a trailing `u32` is an ordinary input.
        let returns_value = function
            .ret_ty
            .is_some_and(|ty| !matches!(self.env.types.get(ty), Type::Primitive(Primitive::Void)));
        if returns_value || function.params.len() < 3 {
            return;
        }
        let Some(last) = function.params.last() else {
            return;
        };
        let name = self.env.interner.resolve(last.name);
        let is_u32 = matches!(
            self.env.types.get(last.ty),
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32)
        );
        if is_u32 && MirKernelBuiltin::from_spelling(name).is_none() {
            let kernel = self.env.interner.resolve(function.name);
            self.sink.warn(
                WarningKind::PositionalLaneParam,
                ISSUE_POSITIONAL_LANE_PARAM,
                last.span,
                &[("kernel", kernel), ("parameter", name)],
            );
        }
    }

    /// Report the issue that matches a host-only family: atomics are workgroup
    /// state, the not-built families keep their own named issues, bare and
    /// symbolic-width `signed`/`unsigned`/`decimal` are refused for their missing
    /// concrete width, and every other family (including `inf`) is the generic
    /// host-type refusal.
    /// `site` names where the type appeared (parameter, return, local,
    /// expression).
    fn check_type(&mut self, ty: TypeId, span: Span, site: &str) {
        // A bottom return or expression is control flow, not a device scalar.
        // Parameters and locals, however, require a representable value slot.
        let (_, scalar) = self.env.types.peel_access_marker(ty);
        if matches!(site, "parameter" | "local")
            && matches!(
                self.env.types.get(scalar),
                Type::Primitive(Primitive::Never)
            )
        {
            self.sink.report(
                ISSUE_HOST_TYPE,
                span,
                &[
                    ("family", Primitive::Never.canonical_name()),
                    ("site", site),
                ],
            );
            return;
        }
        let Some(family) = host_only_family(ty, self.env.types, self.env.facts) else {
            return;
        };
        if family == FAMILY_ATOMIC {
            self.sink.report(
                ISSUE_WORKGROUP,
                span,
                &[("construct", family), ("site", site)],
            );
        } else if family == FAMILY_SATURATING_FLOAT {
            self.sink
                .report(ISSUE_SATURATING_FLOAT_NOT_BUILT, span, &[("site", site)]);
        } else if family == FAMILY_UNBOUNDED_LIST_SIZE {
            self.sink
                .report(ISSUE_UNBOUNDED_LIST_SIZE, span, &[("site", site)]);
        } else if family == FAMILY_RANGED_FLOAT {
            self.sink
                .report(ISSUE_RANGED_FLOAT_NOT_BUILT, span, &[("site", site)]);
        } else if family == FAMILY_INT {
            if !self.region {
                self.sink.report(ISSUE_KERNEL_INT, span, &[("site", site)]);
            }
        } else if matches!(family, FAMILY_SIGNED | FAMILY_UNSIGNED | FAMILY_DECIMAL) {
            if !self.region {
                // These families default to a fixed host width and never allocate;
                // the refusal is the missing concrete width, not the host heap.
                let width = match family {
                    FAMILY_UNSIGNED => NumericWidth::U64,
                    FAMILY_DECIMAL => NumericWidth::D64,
                    _ => NumericWidth::I64,
                };
                self.sink.report(
                    ISSUE_NUMERIC_WIDTH_REQUIRED,
                    span,
                    &[
                        ("family", family),
                        ("width", width.rust_type()),
                        ("site", site),
                    ],
                );
            }
        } else {
            self.sink
                .report(ISSUE_HOST_TYPE, span, &[("family", family), ("site", site)]);
        }
    }

    /// Check the value type recorded for `expr`, unless the walk is inside a
    /// quiet subtree or typecheck recorded no type for the node.
    fn check_value(&mut self, expr: &HirExpression) {
        if self.quiet == 0
            && let Some(ty) = expr.ty
        {
            self.check_type(ty, expr.span, "expression");
        }
    }

    /// Report a host-side operation (console, text construction, conversation).
    fn effect(&mut self, span: Span, operation: &str, reason: &str) {
        self.sink.report(
            ISSUE_HOST_EFFECT,
            span,
            &[("operation", operation), ("reason", reason)],
        );
    }

    /// Report an async-surface construct (await, yield, promise result).
    fn asynchronous(&mut self, span: Span, construct: &str) {
        self.sink
            .report(ISSUE_ASYNC, span, &[("construct", construct)]);
    }

    /// Report a local handler installation (a `cape` clause, a `capta`
    /// boundary).
    fn recovery(&mut self, span: Span, construct: &str) {
        self.sink
            .report(ISSUE_RECOVERY, span, &[("construct", construct)]);
    }

    /// Suppress value-type checks, not effect/call checks, while walking children.
    /// Nesting uses a depth counter so an inner quiet operation cannot re-enable outer checks.
    /// Report console output: the operation is the one violation, so the authored
    /// operands walk quiet and are not re-reported for their text types.
    fn scribe_effect(&mut self, span: Span) {
        if self.last_scribe_span != Some(span) {
            self.last_scribe_span = Some(span);
            self.effect(span, "scribe", "console");
        }
    }

    fn console_output(&mut self, span: Span, args: &[HirExpression]) {
        self.scribe_effect(span);
        for arg in args {
            self.walk_quiet(arg);
        }
    }

    fn walk_quiet(&mut self, expr: &HirExpression) {
        self.quiet += 1;
        walk_expr(self, expr);
        self.quiet -= 1;
    }

    /// Whether `expr` is `out` or `err` of the hidden console namespace the deprecated
    /// output forms are rewritten to. Only the compiler-generated rewrite resolves there;
    /// an authored `console` import is an ordinary module and is not matched.
    fn is_hidden_console_member(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Field(receiver, member) = &expr.kind else {
            return false;
        };
        let HirExpressionKind::Path(def) = receiver.kind else {
            return false;
        };
        let on_hidden_console = self.env.resolver.get_symbol(def).is_some_and(|symbol| {
            self.env.interner.resolve(symbol.name) == crate::deprecated_io::CONSOLE_NAMESPACE
        });
        on_hidden_console && matches!(self.env.interner.resolve(*member), "out" | "err")
    }

    /// Classify path calls as raw builtins, local kernels/proven helpers, or local host functions.
    /// Other path IDs are left to closure/import checks elsewhere and add no edge here.
    /// Non-path calls must be recognized namespace fields or are refused as dynamic dispatch.
    fn check_call(&mut self, expr: &HirExpression, callee: &HirExpression) {
        let HirExpressionKind::Path(def_id) = &callee.kind else {
            let namespace_member = match &callee.kind {
                HirExpressionKind::Field(object, member) => {
                    self.check_namespace_call(expr.span, object, *member)
                }
                _ => false,
            };
            if !namespace_member {
                self.dynamic_call(expr.span, "expression");
            }
            return;
        };
        // A thread-id builtin is the compiler's raw lane id, an internal
        // lowering surface rather than a user value; the parallel pattern is
        // a `filum` loop.
        if let Some(builtin) = self.env.resolver.gpu_builtin(*def_id) {
            self.sink.report(
                ISSUE_RAW_LANE_ID,
                expr.span,
                &[("builtin", builtin.spelling())],
            );
            return;
        }
        if let Some((path, member)) = self.env.resolver.selective_function_import(*def_id) {
            let name = self
                .env
                .resolver
                .get_symbol(*def_id)
                .map(|symbol| self.env.interner.resolve(symbol.name).to_owned())
                .unwrap_or_else(|| callee_name(self.env, *def_id));
            self.check_imported_call(
                expr.span,
                path,
                member,
                &name,
                self.env.resolver.selective_source_helper(*def_id).is_some(),
            );
            return;
        }
        if self.region
            && let Some(kernel) = self.env.facts.kernels.get(def_id)
            && !kernel.public
        {
            let name = callee_name(self.env, *def_id);
            self.sink
                .report(ISSUE_PRIVATE_HOST_CALL, expr.span, &[("callee", &name)]);
        } else if self.env.facts.kernels.contains_key(def_id)
            || (!self.region && self.env.facts.eligible_helpers.contains(def_id))
        {
            self.callees.push(*def_id);
        } else if self.env.facts.host_functions.contains(def_id)
            || (self.region && self.env.facts.eligible_helpers.contains(def_id))
        {
            self.not_a_kernel(expr.span, *def_id);
        }
        // Anything else is a local binding — whether a closure body may run
        // as device code is the kernel-closure machinery's question, not this
        // pass's — or an import whose device role the resolver does not carry.
    }

    /// Classify a call whose target is spelled through an imported namespace
    /// (`kernels.advance(...)`), a `MethodCall` on the module path — a
    /// `Call(Field(Path(module), member))` callee is the same shape spelled as
    /// a field.
    ///
    /// A region requires a launchable kernel; elsewhere a proven ordinary helper is also allowed.
    fn check_namespace_call(&mut self, span: Span, object: &HirExpression, member: Symbol) -> bool {
        let Some(namespace) = self.env.resolver.call_namespace(object) else {
            return false;
        };
        let qualified = format!(
            "{}.{}",
            self.env.interner.resolve(namespace),
            self.env.interner.resolve(member)
        );
        self.check_imported_call(
            span,
            namespace,
            member,
            &qualified,
            self.env
                .resolver
                .namespace_source_helper(namespace, member)
                .is_some(),
        );
        true
    }

    fn check_imported_call(
        &mut self,
        span: Span,
        namespace: Symbol,
        member: Symbol,
        name: &str,
        helper: bool,
    ) {
        let device = self
            .env
            .resolver
            .namespace_file_device_contract_canonical(namespace, member);
        if self.region {
            // A region call is a launch even when it names a proven ordinary helper.
            if let Some(kernel) =
                device.filter(|contract| contract.role == InterfaceDeviceRole::Kernel)
            {
                if kernel.visibility == InterfaceDeviceVisibility::Private {
                    self.sink
                        .report(ISSUE_PRIVATE_HOST_CALL, span, &[("callee", name)]);
                } else if !self
                    .env
                    .resolver
                    .namespace_has_launch_body(namespace, member)
                {
                    self.sink.report(
                        ISSUE_HOST_CALL,
                        span,
                        &[("callee", name), ("reason", "not_a_kernel")],
                    );
                }
                return;
            }
        } else if helper
            || device.is_some_and(|contract| contract.role == InterfaceDeviceRole::Kernel)
        {
            return;
        }
        self.sink.report(
            ISSUE_HOST_CALL,
            span,
            &[
                ("callee", name),
                (
                    "reason",
                    if self.region {
                        "not_a_kernel"
                    } else {
                        "imported_helper_not_inlinable"
                    },
                ),
            ],
        );
    }

    /// Classify a method call in a device body. Namespace member calls go to
    /// `check_namespace_call`; a call on an interface (`pactum`) value cannot
    /// be resolved at check time — the target is chosen at run time — so it is
    /// refused as a dynamic call; a method on a local struct resolves through
    /// the method index into a kernel edge or a host-call refusal. Receivers
    /// that are none of these (tensor and primitive methods, device
    /// intrinsics, untyped receivers) are not this walk's question.
    fn check_method_call(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
    ) {
        if self.check_namespace_call(expr.span, receiver, method) {
            return;
        }
        let Some(receiver_ty) = receiver.ty else {
            return;
        };
        if is_interface(receiver_ty, self.env) {
            self.dynamic_call(expr.span, "pactum");
            return;
        }
        let Some(struct_def) = struct_def_from_type(receiver_ty, self.env.types) else {
            return;
        };
        let Some(target) = self
            .env
            .facts
            .method_index
            .get(&(struct_def, method))
            .copied()
        else {
            return;
        };
        if self.region
            && let Some(kernel) = self.env.facts.kernels.get(&target)
            && !kernel.public
        {
            let name = callee_name(self.env, target);
            self.sink
                .report(ISSUE_PRIVATE_HOST_CALL, expr.span, &[("callee", &name)]);
        } else if self.env.facts.kernels.contains_key(&target)
            || (!self.region && self.env.facts.eligible_helpers.contains(&target))
        {
            self.callees.push(target);
        } else {
            self.not_a_kernel(expr.span, target);
        }
    }

    /// Refuse a call to a named definition that is not a kernel: a device body
    /// may call kernels, independently proven helpers, and approved intrinsics.
    fn not_a_kernel(&mut self, span: Span, callee: DefId) {
        let name = callee_name(self.env, callee);
        self.sink.report(
            ISSUE_HOST_CALL,
            span,
            &[("callee", &name), ("reason", "not_a_kernel")],
        );
    }

    /// Refuse a call whose target cannot be named statically (an expression
    /// callee, an interface dispatch): device composition is static.
    fn dynamic_call(&mut self, span: Span, callee: &str) {
        self.sink.report(
            ISSUE_HOST_CALL,
            span,
            &[("callee", callee), ("reason", "dynamic")],
        );
    }

    /// Whether `arg` is a literal coordinate list or reshape shape of a tensor.
    ///
    /// Typechecking gives such a literal an `Array` type at the i64 index
    /// boundary, but the intrinsic consumes its elements as coordinates or a
    /// shape instead of allocating a `lista` value. Only literal lists are
    /// exempt here: a `lista` binding stays host-only, and every element is
    /// still walked so a host call inside it is reported. Shift and expand
    /// shape literals keep their own rules.
    fn tensor_intrinsic_literal(
        &self,
        expr: &HirExpression,
        receiver: &HirExpression,
        method: Symbol,
        arg_index: usize,
        arg_count: usize,
        arg: &HirCallArg,
    ) -> bool {
        if !matches!(arg.expr.kind, HirExpressionKind::Array(_)) {
            return false;
        }
        let Some(receiver_ty) = receiver.ty else {
            return false;
        };
        let name = self.env.interner.resolve(method);
        let Some(entry) = radix_intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.env.types,
            name,
            arg_count,
        ) else {
            return false;
        };
        let op = mir_collection_op(entry);
        if entry.params.get(arg_index) != Some(&IntrinsicParamKind::IntArray) {
            return false;
        }
        if matches!(
            op,
            Some(
                MirCollectionOp::TensorGet
                    | MirCollectionOp::TensorSet
                    | MirCollectionOp::SparseGet
                    | MirCollectionOp::SparseSet
            )
        ) || (entry.receiver == IntrinsicReceiver::Tensor
            && op == Some(MirCollectionOp::TensorReshape))
        {
            return true;
        }
        entry.receiver == IntrinsicReceiver::Tensor
            && op == Some(MirCollectionOp::TensorExpand)
            && arg_index == 0
            && self.static_tensor_expand_literal(expr, receiver_ty, arg)
    }

    /// Admit a literal shape list on `TensorExpand` only when every element is a
    /// positive integer constant or a uniquely resolved shape hole whose concrete
    /// result shape embeds the source tensor's literal shape.
    fn static_tensor_expand_literal(
        &self,
        expr: &HirExpression,
        receiver_ty: TypeId,
        arg: &HirCallArg,
    ) -> bool {
        if arg.spread || arg.name.is_some() {
            return false;
        }
        let HirExpressionKind::Array(elements) = &arg.expr.kind else {
            return false;
        };
        let Some(source_dims) = literal_tensor_dims(self.env.types, receiver_ty) else {
            return false;
        };
        let Some(result_ty) = expr.ty else {
            return false;
        };
        let Some(target_dims) = literal_tensor_dims(self.env.types, result_ty) else {
            return false;
        };
        if elements.len() != target_dims.len()
            || !valid_static_expansion_mapping(&source_dims, &target_dims)
        {
            return false;
        }
        elements
            .iter()
            .zip(target_dims.iter())
            .all(|(element, &target_dim)| match element {
                HirArrayElement::Expr(value) => crate::passes::const_int_value(value)
                    .and_then(|v| u64::try_from(v).ok())
                    .is_some_and(|v| v > 0 && v == target_dim),
                HirArrayElement::Infer(_) => true,
                HirArrayElement::Spread(_) => false,
            })
    }
}

fn literal_tensor_dims(types: &radix_types::TypeTable, ty: TypeId) -> Option<Vec<u64>> {
    let (_, peeled) = types.peel_access_marker(ty);
    let Type::Tensor(_, shape) = types.get(peeled) else {
        return None;
    };
    let radix_types::IndexExpr::Tuple(dims) = types.get_index(*shape) else {
        return None;
    };
    let mut out = Vec::with_capacity(dims.len());
    let mut product = 1_u32;
    for &dim in dims {
        let radix_types::IndexExpr::Literal(extent) = types.get_index(dim) else {
            return None;
        };
        if *extent == 0 {
            return None;
        }
        product = product.checked_mul(u32::try_from(*extent).ok()?)?;
        out.push(*extent);
    }
    Some(out)
}

fn valid_static_expansion_mapping(source: &[u64], target: &[u64]) -> bool {
    if source.len() > target.len() || source.contains(&0) || target.contains(&0) {
        return false;
    }
    let mut start = 0;
    for &src_dim in source {
        let Some(offset) = target[start..]
            .iter()
            .position(|&tgt_dim| src_dim == tgt_dim || src_dim == 1)
        else {
            return false;
        };
        start += offset + 1;
    }
    true
}

impl HirVisitor for KernelWalk<'_, '_> {
    fn visit_local(&mut self, local: &HirLocal) {
        // Locals carry no span of their own, so a violation points at the
        // initializer (where the value is produced) and falls back to the
        // enclosing function span when the binding has none.
        if local.is_await {
            let span = local
                .init
                .as_ref()
                .map_or(self.function_span, |init| init.span);
            self.asynchronous(span, "await");
        }
        if let Some(ty) = local.ty
            && self.quiet == 0
            && !self.space_axis_bindings.contains(&local.def_id)
        {
            let span = local
                .init
                .as_ref()
                .map_or(self.function_span, |init| init.span);
            self.check_type(ty, span, "local");
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        // An exact custom `limes` policy contributes its remap/transform
        // methods as device callees even though they are ordinary methods in
        // source; recording them here lets the coordinator queue their bodies
        // under the device rules.
        if let Some(ResolvedTensorEdgePolicy::Custom {
            remap, transform, ..
        }) = self.env.tensor_edge_policies.calls.get(&expr.id)
        {
            self.callees.push(*remap);
            self.callees.extend(transform.iter().copied());
        }
        match &expr.kind {
            HirExpressionKind::For {
                iter,
                binding,
                body,
                guard_prelude_len,
                filum: Some(filum),
                ..
            } if filum.mode == radix_hir::HirFilumMode::Lane
                && iter
                    .ty
                    .is_some_and(|ty| matches!(self.env.types.get(ty), Type::Space(_))) =>
            {
                let mut introduced = Vec::new();
                for statement in body.statements.iter().take(*guard_prelude_len) {
                    if let HirStatementKind::Local(local) = &statement.kind
                        && let Some(HirExpression {
                            kind: HirExpressionKind::Field(subject, _),
                            ..
                        }) = &local.init
                        && matches!(subject.kind, HirExpressionKind::Path(id) if id == *binding)
                        && local.ty.is_some_and(|ty| {
                            matches!(self.env.types.get(ty), Type::Primitive(Primitive::Unsigned))
                        })
                        && self.space_axis_bindings.insert(local.def_id)
                    {
                        introduced.push(local.def_id);
                    }
                }
                walk_expr(self, expr);
                for def in introduced {
                    self.space_axis_bindings.remove(&def);
                }
            }
            // Host operations (console output, interpolated text, value
            // formatting): the operation itself is the violation, so the
            // operands walk quiet — re-reporting their text types would be
            // duplicate noise on the same span.
            // The deprecated output forms rewrite to a sink on the hidden console
            // namespace; that rewrite is the same host operation as the node it
            // replaces, and carries the same single violation.
            HirExpressionKind::SinkInto { sink, item }
            | HirExpressionKind::CopyInto {
                target: sink,
                value: item,
            } if self.is_hidden_console_member(sink) => {
                // The written value is the compiler's own template call around the
                // authored arguments: walk those, not the template.
                if let HirExpressionKind::FormatCall(_, args) = &item.kind {
                    self.scribe_effect(expr.span);
                    for arg in args {
                        if let HirExpressionKind::FormatCall(template, inner_args) = &arg.kind
                            && self.env.interner.resolve(*template) == "§"
                        {
                            for inner in inner_args {
                                self.walk_quiet(inner);
                            }
                        } else {
                            self.walk_quiet(arg);
                        }
                    }
                } else {
                    self.console_output(expr.span, std::slice::from_ref(item));
                }
            }
            HirExpressionKind::FormatCall(..) => {
                self.effect(expr.span, "scriptum", "text_construction");
                self.walk_quiet(expr);
            }
            HirExpressionKind::Format { .. } => {
                self.effect(expr.span, "format", "text_construction");
                self.walk_quiet(expr);
            }
            HirExpressionKind::ReadLine => self.effect(expr.span, "read_line", "console"),
            HirExpressionKind::Route { .. } => {
                self.effect(expr.span, "ad", "conversation");
                self.walk_quiet(expr);
            }
            // Async surfaces: the legacy `cede` carrier, a stream yield, and
            // the two await forms.
            HirExpressionKind::LegacySuspend(_) => self.asynchronous(expr.span, "cede"),
            HirExpressionKind::Yield(_) => self.asynchronous(expr.span, "yield"),
            HirExpressionKind::ReturnAwait(_) | HirExpressionKind::Await(_) => {
                self.asynchronous(expr.span, "promise_result");
            }
            // Local recovery: an attached `cape` clause and a `capta` capture
            // boundary both install unwinding a kernel cannot do. Children
            // still walk in normal mode so other violations inside are found.
            HirExpressionKind::Handled { .. } => {
                self.recovery(expr.span, "cape");
                walk_expr(self, expr);
            }
            HirExpressionKind::Trap(_) => {
                self.recovery(expr.span, "capta");
                walk_expr(self, expr);
            }
            // The payload of a throw, panic or assertion is diagnostic text,
            // not a stored device value (a kernel's only error channel is
            // text), so the payload walks quiet.
            HirExpressionKind::Throw(_)
            | HirExpressionKind::Panic(_)
            | HirExpressionKind::Assert(..) => self.walk_quiet(expr),
            HirExpressionKind::Call(callee, _, args, _) => {
                self.check_call(expr, callee);
                self.walk_call_parts(callee, args);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.check_method_call(expr, receiver, *method);
                self.visit_expr(receiver);
                for (arg_index, arg) in args.iter().enumerate() {
                    // A checked tensor shift consumes this literal as compile-time offset
                    // syntax, not as a device list value. Still inspect every element.
                    let offset_literal = self
                        .env
                        .tensor_edge_policies
                        .shifted_view_expressions
                        .get(&expr.id)
                        .is_some_and(|context| context.shift_expression == arg.expr.id)
                        && matches!(&arg.expr.kind, HirExpressionKind::Array(elements) if elements.iter().all(|element| {
                            matches!(element, HirArrayElement::Expr(value) if crate::passes::const_int_value(value).and_then(|v| i64::try_from(v).ok()).is_some())
                        }));
                    let intrinsic_literal = self.tensor_intrinsic_literal(
                        expr,
                        receiver,
                        *method,
                        arg_index,
                        args.len(),
                        arg,
                    );
                    if offset_literal || intrinsic_literal {
                        walk_expr(self, &arg.expr);
                    } else {
                        self.visit_expr(&arg.expr);
                    }
                }
            }
            // This branch explicitly checks array value types, including inferred unbounded
            // arrays, and module-level const references (whose declarations sit outside the body).
            // Other expression kinds are not given a blanket `check_value` call here;
            // parameter, return, and local types are checked at their own sites.
            HirExpressionKind::Array(_)
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Conversion { .. } => {
                self.check_value(expr);
                walk_expr(self, expr);
            }
            HirExpressionKind::Path(def_id) if self.env.facts.module_consts.contains(def_id) => {
                self.check_value(expr);
            }
            HirExpressionKind::For { iter, .. } if radix_hir::is_unbounded_intervallum(iter) => {
                self.sink.report(ISSUE_UNBOUNDED_LOOP, expr.span, &[]);
                self.walk_quiet(expr);
            }
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. } => {
                if let Some(width) = packed_tensor_write_target_width(target, self.env.types) {
                    self.sink.report(
                        ISSUE_PACKED_TENSOR_WRITE,
                        target.span,
                        &[("type", &width.faber_marker()), ("site", "write")],
                    );
                }
                walk_expr(self, expr);
            }
            _ => walk_expr(self, expr),
        }
    }
}

impl KernelWalk<'_, '_> {
    /// Visit a call's parts. A path callee is a name in call position that
    /// `check_call` has already classified — not a value operand — so it is
    /// not re-visited; any other callee expression (a namespace field shape)
    /// is visited like any value. Arguments are values and always walked.
    fn walk_call_parts(&mut self, callee: &HirExpression, args: &[HirCallArg]) {
        if !matches!(callee.kind, HirExpressionKind::Path(_)) {
            self.visit_expr(callee);
        }
        self.walk_args(args);
    }

    /// Arguments remain executable expressions even when their enclosing callee is refused.
    fn walk_args(&mut self, args: &[HirCallArg]) {
        for arg in args {
            self.visit_expr(&arg.expr);
        }
    }
}

/// Non-native bit-packed integer width when `ty` (peeling access markers and aliases) is
/// `tensor<uK|iK, …>`; `None` otherwise.
pub(super) fn packed_tensor_element_width(
    ty: TypeId,
    types: &crate::TypeTable,
) -> Option<NumericWidth> {
    let elem = tensor_elem_peeling(ty, types)?;
    let elem = peel_access_and_aliases(elem, types);
    match types.get(elem) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_non_native_int() => Some(*width),
        _ => None,
    }
}

/// Non-native bit-packed integer width when a generic `mut tensor<U, …>` parameter
/// instantiates under `bindings` to a packed `uK`/`iK` tensor.
pub(super) fn packed_tensor_width_under_bindings(
    ty: TypeId,
    types: &crate::TypeTable,
    bindings: &[radix_types::ResolvedGenericBinding],
) -> Option<NumericWidth> {
    if let Some(width) = packed_tensor_element_width(ty, types) {
        return Some(width);
    }
    let elem = peel_access_and_aliases(tensor_elem_peeling(ty, types)?, types);
    let Type::Param(sym) = types.get(elem) else {
        return None;
    };
    let witness = bindings.iter().find_map(|b| match b.witness {
        radix_types::GenericWitness::Type(witness) if b.name == *sym => Some(witness),
        _ => None,
    })?;
    let witness = peel_access_and_aliases(witness, types);
    match types.get(witness) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_non_native_int() => Some(*width),
        _ => None,
    }
}

fn tensor_elem_peeling(ty: TypeId, types: &crate::TypeTable) -> Option<TypeId> {
    let ty = peel_access_and_aliases(ty, types);
    match types.get(ty) {
        Type::Tensor(elem, _) => Some(*elem),
        _ => None,
    }
}

fn peel_access_and_aliases(mut ty: TypeId, types: &crate::TypeTable) -> TypeId {
    loop {
        let (_, inner) = types.peel_access_marker(ty);
        if let Type::Alias(_, next) = types.get(inner) {
            ty = *next;
        } else {
            return inner;
        }
    }
}

fn packed_tensor_write_target_width(
    mut expr: &HirExpression,
    types: &crate::TypeTable,
) -> Option<NumericWidth> {
    while let HirExpressionKind::Index(base, _) | HirExpressionKind::Field(base, _) = &expr.kind {
        if let Some(ty) = base.ty
            && let Some(width) = packed_tensor_element_width(ty, types)
        {
            return Some(width);
        }
        expr = base;
    }
    None
}

/// Whether `ty` is an interface (`pactum`) value, looking through references
/// and aliases: a method call on one dispatches at run time.
fn is_interface(ty: TypeId, env: &Env<'_>) -> bool {
    match env.types.get(ty) {
        Type::Interface(_) => true,
        Type::Ref(_, inner) | Type::Alias(_, inner) => is_interface(*inner, env),
        _ => false,
    }
}

/// Best-effort display name of a callee: the module fact name first, then the
/// resolver's symbol name for functions and methods, and the placeholder
/// `"callee"` when neither table carries the definition, so a synthesized id
/// still yields a printable diagnostic instead of a panic.
fn callee_name(env: &Env<'_>, callee: DefId) -> String {
    env.facts
        .names
        .get(&callee)
        .map(|name| env.interner.resolve(*name).to_owned())
        .or_else(|| {
            env.resolver
                .get_symbol(callee)
                .filter(|symbol| matches!(symbol.kind, SymbolKind::Function | SymbolKind::Method))
                .map(|symbol| env.interner.resolve(symbol.name).to_owned())
        })
        .unwrap_or_else(|| "callee".to_owned())
}

// ---------------------------------------------------------------------------
// Host code calling kernels
// ---------------------------------------------------------------------------

/// Host-side walk: the only rule here is the launch rule — host code may call
/// a kernel only when it is public. Host effects and host types are legal in
/// host code by definition, so nothing else is checked.
struct HostWalk<'a, 'e> {
    env: &'a Env<'e>,
    sink: &'a mut Sink,
}

impl HostWalk<'_, '_> {
    /// Report a call to a private kernel: a `@ nucleum` entry without
    /// `@ publica` is a module-internal helper, never a launchable surface.
    /// Fragments are never launchable at all, so they are not this check's
    /// question.
    fn check_target(&mut self, span: Span, target: DefId) {
        let Some(fact) = self.env.facts.kernels.get(&target) else {
            return;
        };
        if !fact.public {
            let name = callee_name(self.env, target);
            self.sink
                .report(ISSUE_PRIVATE_HOST_CALL, span, &[("callee", &name)]);
        }
    }
}

impl HirVisitor for HostWalk<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Call(callee, ..) => {
                if let HirExpressionKind::Path(def_id) = &callee.kind {
                    self.check_target(expr.span, *def_id);
                }
            }
            // A struct method call resolves through the method index, mirroring
            // the kernel walk. A namespace receiver (`module.kernel(...)`)
            // carries no struct type, so it resolves no method-index target
            // and is not classified by this walk.
            HirExpressionKind::MethodCall(receiver, method, ..) => {
                let target = receiver
                    .ty
                    .and_then(|ty| struct_def_from_type(ty, self.env.types))
                    .and_then(|def| self.env.facts.method_index.get(&(def, *method)).copied());
                if let Some(target) = target {
                    self.check_target(expr.span, target);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}
