//! Anonymous closures lowered to file-scope C functions and `faber_fn` function values.
//!
//! `expr.rs` supplies an analyzed `Clausura` expression, parameters, optional authored return type,
//! and body. Definition IDs, type IDs, and symbols must belong to the emitter's module, type table,
//! and name catalog. Named function signatures must already be collected in `items.rs`: the capture
//! check uses that table to distinguish callable declarations from enclosing bindings. The function
//! type and parameter/body metadata must agree; this module checks representability, not typing.
//!
//! Accepted closures produce a `faber_fn` `Operand` and an owned `PendingClosure` record.
//! C has no standard nested functions, so `lib.rs` flushes these records after ordinary bodies and
//! entry emission, before assembling prototypes, definitions, and runtime support. Each accepted
//! occurrence gets a fresh name; closure bodies may discover further closures during the flush.
//! Type classification remains in `ty.rs`, pointer declarators in `genus.rs`, and indirect calls in
//! `expr.rs`. The optional hidden arena argument follows the whole emission pass, not a per-closure
//! allocation decision, so a pointer's declarator, generated definition, and indirect calls must
//! use the same arena setting.
//!
//! A function value is a `faber_fn`: the code pointer and an environment pointer. Its code always
//! takes the hidden arena (when enabled), then the environment, then the source parameters.
//! A closure that reads enclosing immutable bindings copies them, at creation, into an
//! arena-allocated environment struct; its body starts by copying them back into locals of the same
//! names, so the body is emitted exactly as if it had declared them. A `mut` local that some closure
//! captures is arena-boxed before its declaration is written, and the closure captures that pointer
//! cell, so an escaping closure keeps the binding alive and every write aliases it. A captured
//! mutable loop binder or reference parameter is refused by name, since there is no cell to share.
//! A named function used as a value goes through a thunk that takes and ignores the environment.
//! Missing types and unsupported parameter, result, or body forms return `CodegenError`.
//! A successful queue operation establishes a representable signature and passes the reference
//! test; it does not establish that the body can be emitted. Invalid arena IDs can panic in type
//! lookups, and alias chains must terminate. These routines mutate emitter tables and support
//! requirements, not source HIR; errors do not roll back that state, so the enclosing emission must
//! be abandoned. They perform no I/O and neither compile nor execute the generated C.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::items::Returns;
use crate::names::Namer;
use crate::ty::{Ty, classify, returns};
use handroll::FxHashSet;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirLocal, HirModule, HirParam, HirParamMode,
    HirStatement, HirStatementKind,
};

/// Owned inputs for one deferred file-scope function definition.
///
/// Constructed by `closure` only after type classification and capture rejection. `params`,
/// `param_types`, and `pointee` are parallel vectors in declaration order; their IDs and symbols
/// retain the original module's identity space. Cloning retains HIR for later emission rather
/// than borrowing a body while the emitter's work list grows.
#[derive(Clone)]
pub(crate) struct PendingClosure {
    /// Unique file-scope identifier claimed from the emitter's item scope (`f_closure_<n>`).
    pub(crate) name: String,
    /// Original parameter bindings, names, types, and access modes; empty for a nullary closure.
    pub(crate) params: Vec<HirParam>,
    /// Classified C storage class for each parameter, with access wrappers removed.
    pub(crate) param_types: Vec<Ty>,
    /// Whether each parameter is a pointer to the caller's scalar cell, not a by-value slot.
    /// List, genus, and text references already use pointers independently of this flag.
    pub(crate) pointee: Vec<bool>,
    /// Classified result, or `None` for a C void result, including never-returning signatures.
    pub(crate) ret: Option<Ty>,
    /// Analyzed semantic return type, retained for bounded-list `sret` capacity resolution.
    pub(crate) ret_ty: Option<radix_types::TypeId>,
    /// Original block or expression body, emitted only when the work list is flushed.
    pub(crate) body: HirExpression,
    /// Enclosing bindings the body reads, copied into the environment when the closure is created.
    pub(crate) captures: Vec<Capture>,
    /// Whether this is a function value (hidden environment parameter) rather than a helper
    /// called directly by the emitter, such as a keyed-sort selector.
    pub(crate) value_abi: bool,
    /// Whether this closure settled as `static` (`generis`) and must lower without touching `faber_a`.
    pub(crate) is_static: bool,
}

/// One enclosing binding a closure copies into its environment.
#[derive(Clone)]
pub(crate) struct Capture {
    /// The binding's identity, so the body's reads resolve to the copy.
    pub(crate) def_id: DefId,
    /// The enclosing function's C name for the binding, read when the closure is created.
    pub(crate) name: String,
    /// The enclosing C place read into the environment. It is `name` for an ordinary
    /// binding, and `(*name)` for a snapshot of a `mut` tensor parameter, whose pointer
    /// the callee holds. The copied handle names the same storage it did at capture.
    pub(crate) source: String,
    /// Storage class of the binding.
    pub(crate) ty: Ty,
    /// Folded value of an immutable integer, kept so the body folds as the enclosing code does.
    pub(crate) constant: Option<i128>,
    /// Whether the environment field holds the pointer to the enclosing binding's arena cell
    /// rather than a copy of its value. A by-cell capture is shared with the enclosing code.
    pub(crate) by_cell: bool,
}

/// Collect the `mut` locals that any closure in the module captures.
///
/// Boxing a captured binding changes its declaration into an arena-allocated pointer cell, and C
/// needs that decision before the declaration is written: a declaration at the top of the
/// enclosing body cannot be revisited when a later closure expression turns out to capture it.
/// This pre-scan runs [`FreeVars`] over each `Clausura`'s parameters and body, keeps
/// `referenced − declared` definitions that name a `mut` local, and keeps walking so a nested
/// closure contributes its own captures. Loop binders are not `HirLocal` declarations and so
/// never enter this set; a captured reference parameter is refused where the capture is emitted.
pub(crate) fn closure_captured_defs(hir: &HirModule) -> FxHashSet<DefId> {
    let mut mutables = MutableLocals::default();
    mutables.visit_program(hir);
    let mut captures = CapturedLocals {
        mutables: &mutables.defs,
        defs: FxHashSet::default(),
    };
    captures.visit_program(hir);
    captures.defs
}

/// `mut` local declarations anywhere in the module, with no scope tracking.
#[derive(Default)]
struct MutableLocals {
    defs: FxHashSet<DefId>,
}

impl HirVisitor for MutableLocals {
    /// Record a mutable declaration before walking its initializer.
    fn visit_local(&mut self, local: &HirLocal) {
        if local.mutable {
            self.defs.insert(local.def_id);
        }
        walk_local(self, local);
    }
}

/// Per-closure free variable sets restricted to the module's mutable locals.
struct CapturedLocals<'a> {
    mutables: &'a FxHashSet<DefId>,
    defs: FxHashSet<DefId>,
}

impl HirVisitor for CapturedLocals<'_> {
    /// Collect one closure's captures, then keep walking so nested closures are seen too.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Closure(params, _, _, body) = &expr.kind {
            let mut free = FreeVars::default();
            for param in params {
                free.declared.insert(param.def_id);
            }
            free.visit_expr(body);
            for def_id in &free.referenced {
                if !free.declared.contains(def_id) && self.mutables.contains(def_id) {
                    self.defs.insert(*def_id);
                }
            }
        }
        walk_expr(self, expr);
    }
}

impl Emitter<'_> {
    /// Queue a non-capturing closure and return its C function-pointer operand.
    ///
    /// `expr.ty` must classify as a function in this emitter's type table. `ret == None` means
    /// infer the result from that function signature; an explicitly void result becomes
    /// `PendingClosure::ret == None`. Success claims a fresh item name and clones the inputs
    /// into the pending list; it does not yet validate or emit the body. The returned `Value::Func`
    /// contains the table-local function-signature ID, not a new definition ID or a closure index.
    /// Its operand is unmarked for effects: evaluating the C function address executes no body.
    ///
    /// # Errors
    /// Returns a named rejection for missing or non-function types, captures, unsupported
    /// parameters, or an unrepresentable return type. Body errors are deferred to the flush.
    ///
    /// # Panics
    /// Panics if a type ID reached through the expression, signature, or parameters is outside
    /// the emitter's type table. Alias expansion assumes terminating chains.
    pub(crate) fn closure(
        &mut self,
        expr: &HirExpression,
        params: &[HirParam],
        ret: Option<radix_types::TypeId>,
        body: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let Some(ty) = expr.ty else {
            return Err(unsupported("closure without a resolved type"));
        };
        let Ty::Func(id) = classify(self.type_view(), ty)? else {
            return Err(unsupported("closure of another class"));
        };
        let captures = self.closure_captures(params, body)?;
        let (param_types, pointee) = self.closure_params(params)?;
        // The result is the closure's own `→ T`, or the function type's result
        // when the compact form left it out (`int x ∴ x * 2`).
        let ret_ty = match ret {
            Some(ret_ty) => Some(ret_ty),
            None => match self.types.get(radix_types::TypeId(id)) {
                radix_types::Type::Func(sig) => Some(sig.ret),
                _ => return Err(unsupported("closure without a signature")),
            },
        };
        let ret = match ret_ty {
            Some(ret_ty) => returns(self.type_view(), ret_ty)?,
            None => None,
        };
        let raw = format!("closure_{}", self.closure_seq);
        self.closure_seq += 1;
        let name = self.items_scope.claim(&format!("f_{raw}"));
        let code = format!("(void (*)(void)){name}");
        let text = if captures.is_empty() {
            format!("((faber_fn){{{code}, NULL}})")
        } else {
            if self.current_is_static_body() {
                return Err(not_yet("capturing closure in static C body"));
            }
            self.support.need(crate::helpers::Helper::Arena);
            let env = format!("faber_t{}", self.temps);
            self.temps += 1;
            let mut fields = String::new();
            for (index, capture) in captures.iter().enumerate() {
                fields.push_str(&format!("{env}->c{index} = {}; ", capture.source));
            }
            format!(
                "(__extension__ ({{ struct {name}_env *{env} = faber_alloc(faber_a, sizeof *{env}); {fields}((faber_fn){{{code}, {env}}}); }}))"
            )
        };
        self.closures.push(PendingClosure {
            name,
            params: params.to_vec(),
            param_types,
            pointee,
            ret,
            ret_ty,
            body: body.clone(),
            captures,
            value_abi: true,
            is_static: self.static_closures.contains(&expr.id),
        });
        Ok(Operand::new(text, Value::Func(id)))
    }

    /// Spell a call through the function value `callee` of signature `id`.
    ///
    /// `callee` must be a side-effect-free C expression of type `faber_fn`, since it is read twice
    /// (code and environment). The code pointer is cast back to the exact signature, with the
    /// hidden arena and the environment ahead of `args`.
    ///
    /// # Errors
    /// Rejects an ID that is not a function type or whose parameters or result cannot be spelled.
    pub(crate) fn indirect_call(
        &mut self,
        id: u32,
        callee: &str,
        args: &[String],
    ) -> Result<String, CodegenError> {
        let code_type = self.func_code_type(id)?;
        let ret_sret = if self.current_is_static_body() {
            if let radix_types::Type::Func(sig) = self.types.get(radix_types::TypeId(id)) {
                let ret_ty = sig.ret;
                let ret = returns(self.type_view(), ret_ty)?;
                self.static_sret_for_return(Some(ret_ty), ret)?
            } else {
                None
            }
        } else {
            None
        };
        if ret_sret.is_some() {
            self.support.need(crate::helpers::Helper::Arena);
        }
        let mut slots = Vec::with_capacity(args.len() + 2);
        if self.arena {
            let arena_arg = if self.current_takes_arena() {
                "faber_a".to_owned()
            } else if let Some(sret) = &ret_sret {
                self.alloc_static_stack_arena(sret)?
            } else {
                "NULL".to_owned()
            };
            slots.push(arena_arg);
        }
        slots.push(format!("{callee}.env"));
        slots.extend(args.iter().cloned());
        Ok(format!(
            "(({code_type}){callee}.code)({})",
            slots.join(", ")
        ))
    }

    /// Wrap a named function as a `faber_fn`, through a thunk that takes and drops the environment.
    ///
    /// Only plain by-value signatures are admitted: a scalar-cell, error-channel, receiver or CLI
    /// parameter has hidden slots the uniform function-value signature cannot supply.
    ///
    /// # Errors
    /// Returns a named rejection for those signatures.
    pub(crate) fn function_thunk(&mut self, def_id: DefId) -> Result<String, CodegenError> {
        if let Some(name) = self.thunk_names.get(&def_id) {
            return Ok(format!("((faber_fn){{(void (*)(void)){name}, NULL}})"));
        }
        let Some(function) = self.functions.get(&def_id) else {
            return Err(not_yet("function value over an unknown function"));
        };
        if function.pointee.iter().any(|&cell| cell)
            || function.err.is_some()
            || function.receiver.is_some()
            || function.cli_param.is_some()
        {
            return Err(not_yet(
                "function value over a function with a cell, channel, receiver or CLI parameter",
            ));
        }
        let (target, takes_arena) = {
            let (target, takes_arena) = function.direct_call_target();
            (target.to_owned(), takes_arena)
        };
        let params = function.params.clone();
        let ret = function.ret;
        let sret = function.sret.clone();
        if sret.is_some() {
            self.support.need(crate::helpers::Helper::Arena);
        }
        let thunk = self.items_scope.claim(&format!("f_thunk_{target}"));
        let mut slots = Vec::with_capacity(params.len() + 2);
        let mut names = Vec::with_capacity(params.len());
        let mut forward = Vec::with_capacity(params.len() + 1);
        if self.arena {
            // The function-value ABI stays module-uniform: keep the arena parameter on the thunk
            // signature, forwarding `faber_a` when the target takes an arena or allocating
            // caller-owned `sret` storage in it when a static target returns a pointer aggregate.
            slots.push("faber_arena *faber_a".to_owned());
            if takes_arena {
                forward.push("faber_a".to_owned());
            } else if sret.is_some() {
                forward.push("faber_sret".to_owned());
            }
        } else if sret.is_some() {
            forward.push("faber_sret".to_owned());
        }
        slots.push("void *faber_env".to_owned());
        for (index, class) in params.iter().enumerate() {
            self.need_class(*class);
            let name = format!("a{index}");
            slots.push(self.declare(*class, &name, true)?);
            forward.push(name.clone());
            names.push(name);
        }
        let ret_text = match ret {
            Some(class) => {
                self.need_class(class);
                self.c_type(class)?
            }
            None => "void".to_owned(),
        };
        let space = if ret_text.ends_with('*') { "" } else { " " };
        let signature = format!("static {ret_text}{space}{thunk}({})", slots.join(", "));
        let mut body = String::new();
        if self.arena && !takes_arena && sret.is_none() {
            body.push_str("    (void)faber_a;\n");
        }
        body.push_str("    (void)faber_env;\n");
        if let Some(sret) = &sret {
            body.push_str(&format!(
                "    {} *faber_sret = faber_alloc(faber_a, sizeof *faber_sret);\n",
                sret.c_type()
            ));
        }
        let call = format!("{target}({})", forward.join(", "));
        if ret.is_some() {
            body.push_str(&format!("    return {call};\n"));
        } else {
            body.push_str(&format!("    {call};\n"));
        }
        self.thunks.push((
            format!("{signature};\n"),
            format!("{signature} {{\n{body}}}\n"),
        ));
        self.thunk_names.insert(def_id, thunk.clone());
        Ok(format!("((faber_fn){{(void (*)(void)){thunk}, NULL}})"))
    }

    /// Collect the enclosing bindings a closure body reads, in definition order.
    ///
    /// A reference that is neither a parameter or local of the body, nor a named function, and
    /// that resolves to a binding of the enclosing code is a capture. Bindings the walk does not
    /// see declared but that are not enclosing locals (loop variables inside the body, for
    /// instance) resolve to nothing here and are left to the body's own emission.
    /// A `mut` local the pre-scan boxed, and a cell a nested closure already inherited,
    /// are captured by pointer (`Capture::by_cell`), never copied.
    ///
    /// # Errors
    /// Rejects a captured mutable loop binder, or a reference parameter, by name.
    fn closure_captures(
        &self,
        params: &[HirParam],
        body: &HirExpression,
    ) -> Result<Vec<Capture>, CodegenError> {
        let mut free = FreeVars::default();
        for param in params {
            free.declared.insert(param.def_id);
        }
        free.visit_expr(body);
        let mut defs: Vec<DefId> = free
            .referenced
            .iter()
            .copied()
            .filter(|def_id| {
                !free.declared.contains(def_id) && !self.functions.contains_key(def_id)
            })
            .collect();
        defs.sort_by_key(|def_id| def_id.0);
        let mut captures = Vec::new();
        for def_id in defs {
            let Some(local) = self.locals.get(&def_id) else {
                continue;
            };
            // A boxed `mut` local, or a cell a nested closure already inherited as a
            // pointer, is shared: the environment takes the pointer, never a copy.
            let by_cell = self.captured_cells.contains(&def_id)
                || (self.mutable_defs.contains(&def_id) && self.ref_params.contains(&def_id));
            // A `mut` tensor parameter holds the caller's handle pointer. Captures keep
            // the by-value handle ABI, so the environment snapshot copies `(*name)` and
            // the body reads the copy; an escaping closure never keeps the pointer.
            let snapshot =
                !by_cell && self.ref_params.contains(&def_id) && matches!(local.ty, Ty::Tensor(_));
            if !by_cell && !snapshot {
                if self.mutable_defs.contains(&def_id) {
                    return Err(not_yet("closure capturing a mutable binding"));
                }
                if self.ref_params.contains(&def_id) {
                    return Err(not_yet("closure capturing a reference parameter"));
                }
            }
            captures.push(Capture {
                def_id,
                name: local.name.clone(),
                source: if snapshot {
                    format!("(*{})", local.name)
                } else {
                    local.name.clone()
                },
                ty: local.ty,
                constant: if by_cell { None } else { local.constant },
                by_cell,
            });
        }
        Ok(captures)
    }

    /// Classify parameters into parallel class and caller-cell-pointer vectors.
    ///
    /// Optional parameters are refused because indirect calls have no omitted-argument slots.
    /// `classify_ref` determines caller-cell pointers. Access-mode checks admit owned and `ex`
    /// parameters, `de` text, and `de`/`in` list, genus, or caller-cell parameters. Other
    /// combinations are rejected. Successful entries register their runtime support requirements.
    /// Defaults are not emitted into the C definition: indirect calls have no machinery to
    /// synthesize omitted argument slots, and this loop rejects optional parameters.
    fn closure_params(
        &mut self,
        params: &[HirParam],
    ) -> Result<(Vec<Ty>, Vec<bool>), CodegenError> {
        let mut types = Vec::with_capacity(params.len());
        let mut pointees = Vec::with_capacity(params.len());
        for param in params {
            if param.optional {
                return Err(not_yet("optional closure parameter"));
            }
            // A `mut` tensor parameter is a caller-handle pointer in a named signature,
            // but function values keep the by-value tensor handle ABI: the indirect call
            // and the definition must agree. A snapshot by-value carrier stays here until
            // that ABI carries pointees.
            let pointee = crate::ty::classify_ref(self.type_view(), param.ty)?
                .filter(|class| !matches!(class, Ty::Tensor(_)));
            let class = match pointee {
                Some(class) => class,
                None => classify(self.type_view(), param.ty)?,
            };
            let shared = matches!(class, Ty::List(_) | Ty::Tensor(_) | Ty::Class(_));
            match param.mode {
                HirParamMode::Owned | HirParamMode::From => {}
                HirParamMode::Ref if shared || pointee.is_some() || class == Ty::Text => {}
                HirParamMode::Mut if shared || pointee.is_some() => {}
                HirParamMode::Ref | HirParamMode::Mut | HirParamMode::Axis => {
                    return Err(not_yet(
                        "parameter access marker on a scalar, own, or axis closure parameter",
                    ));
                }
            }
            self.need_class(class);
            types.push(class);
            pointees.push(pointee.is_some());
        }
        Ok((types, pointees))
    }

    /// Test for path references outside recognized body declarations and collected functions.
    ///
    /// The walk descends into nested closures, adding their parameters and locals to the same
    /// sets. This is a conservative reference test, not lexical-scope or capture-mode analysis:
    /// only `visit_param` and `visit_local` add declarations. Module constants and bindings
    /// introduced solely through the visitor's `visit_def` hook are not exempted. In particular,
    /// references to loop, pattern, and handler bindings can be reported as captures even when
    /// the bindings occur inside the body. `false` is not a general proof of body emitability.
    /// Keyed-sort selectors are lowered as file-scope closure helpers too, so their synthesized
    /// parameter and body must pass this same check before they are queued.
    pub(crate) fn has_closure_capture(&self, params: &[HirParam], body: &HirExpression) -> bool {
        let mut free = FreeVars::default();
        for param in params {
            free.declared.insert(param.def_id);
        }
        free.visit_expr(body);
        free.referenced
            .iter()
            .any(|def_id| !free.declared.contains(def_id) && !self.functions.contains_key(def_id))
    }

    /// Emit all queued closure functions as `(prototypes, definitions)` in discovery order.
    ///
    /// Nested bodies can append more entries, which are emitted by the same traversal. Empty
    /// input returns two empty strings. The queue is retained, not drained: `lib.rs` calls this
    /// once per emission. Emission replaces the current function context and adds locals,
    /// reference-parameter IDs, helper requirements, and any further work-list entries.
    ///
    /// # Errors
    /// Propagates any signature or body rejection; partially accumulated text is not returned.
    /// Emitter mutations are not rolled back, and the caller must abandon this emission.
    pub(crate) fn flush_closures(&mut self) -> Result<(String, String), CodegenError> {
        let mut prototypes = String::new();
        let mut definitions = String::new();
        let mut done = 0;
        // Body emission can append nested closures, so retain an index and clone the record
        // rather than holding a reference into the vector while recursively emitting it.
        while done < self.closures.len() {
            let pending = self.closures[done].clone();
            done += 1;
            let (prototype, definition) = self.emit_closure(&pending)?;
            prototypes.push_str(&prototype);
            definitions.push_str(&definition);
        }
        for (prototype, definition) in &self.thunks {
            prototypes.push_str(prototype);
            definitions.push_str(definition);
        }
        Ok((prototypes, definitions))
    }

    /// Emit one deferred signature and body, replacing rather than saving the function context.
    ///
    /// `pending` must satisfy the parallel-vector contract. Parameters enter the shared local
    /// table by module-unique `DefId`; the naming scope and loop depth are reset. `current` is
    /// `None` because the closure has no named-function entry. Call this at top level with no
    /// active block or error-handler context; no surrounding function state is restored. The
    /// hidden arena parameter follows the enclosing emission's arena decision, including when
    /// this particular body does not allocate. Parameter-name lookup, C type spelling, and body
    /// failures return rejections. `None` results produce `void`, not a C non-returning annotation.
    fn emit_closure(&mut self, pending: &PendingClosure) -> Result<(String, String), CodegenError> {
        self.scope = Namer::program_scope();
        self.loops = 0;
        self.current = None;
        self.returns = pending.ret.map_or(Returns::Void, Returns::Value);
        let mut slots = Vec::with_capacity(pending.params.len() + 2);
        let mut names = Vec::with_capacity(pending.params.len() + pending.captures.len());
        if self.arena {
            slots.push("faber_arena *faber_a".to_owned());
        }
        if pending.value_abi {
            slots.push("void *faber_env".to_owned());
        }
        for (index, (param, ty)) in pending.params.iter().zip(&pending.param_types).enumerate() {
            let Some(kind) = self.names.binding_kind(param.def_id) else {
                return Err(unsupported("closure parameter without a classified name"));
            };
            let raw = self.names.resolve_symbol(param.name);
            let name = self.scope.claim(&prefixed_binding_name(kind, raw));
            self.need_class(*ty);
            if pending.pointee.get(index).copied().unwrap_or(false) {
                self.ref_params.insert(param.def_id);
                slots.push(format!("{} *{name}", self.c_type(*ty)?));
            } else {
                slots.push(self.declare(*ty, &name, true)?);
            }
            names.push(name.clone());
            self.locals.insert(
                param.def_id,
                crate::Local {
                    name,
                    ty: *ty,
                    constant: None,
                },
            );
        }
        // Each captured binding is copied out of the environment into a local of the enclosing
        // code's own name, so the body below reads it exactly as the enclosing code did.
        let mut env_struct = String::new();
        let mut env_prelude = String::new();
        if !pending.captures.is_empty() {
            env_struct.push_str(&format!("struct {}_env {{\n", pending.name));
            env_prelude.push_str(&format!(
                "    struct {}_env *faber_e = faber_env;\n",
                pending.name
            ));
        }
        for (index, capture) in pending.captures.iter().enumerate() {
            self.need_class(capture.ty);
            let name = self.scope.claim(&capture.name);
            // A by-cell capture stores the pointer to the enclosing cell, so the field and the
            // prelude local are both `T *` and body reads go through the pointer.
            if capture.by_cell {
                self.ref_params.insert(capture.def_id);
                let c_type = self.c_type(capture.ty)?;
                env_struct.push_str(&format!("    {c_type} *c{index};\n"));
                env_prelude.push_str(&format!("    {c_type} *{name} = faber_e->c{index};\n"));
            } else {
                env_struct.push_str(&format!(
                    "    {};\n",
                    self.declare(capture.ty, &format!("c{index}"), true)?
                ));
                env_prelude.push_str(&format!(
                    "    {} = faber_e->c{index};\n",
                    self.declare(capture.ty, &name, false)?
                ));
            }
            names.push(name.clone());
            self.locals.insert(
                capture.def_id,
                crate::Local {
                    name,
                    ty: capture.ty,
                    constant: capture.constant,
                },
            );
        }
        if !pending.captures.is_empty() {
            env_struct.push_str("};\n");
        }
        let mut body = String::new();
        // A snapshot capture of a `mut` tensor parameter is a plain handle copy inside
        // the body, so its definition must not be read through the enclosing pointer.
        let lifted: Vec<DefId> = pending
            .captures
            .iter()
            .filter(|capture| !capture.by_cell && capture.source != capture.name)
            .map(|capture| capture.def_id)
            .collect();
        for def_id in &lifted {
            self.ref_params.remove(def_id);
        }
        let closure_sret = if pending.is_static {
            self.static_sret_for_return(pending.ret_ty, pending.ret)?
        } else {
            None
        };
        if closure_sret.is_some() {
            self.support.need(crate::helpers::Helper::Arena);
        }
        let non_cell_params: Vec<DefId> = pending
            .params
            .iter()
            .zip(&pending.pointee)
            .filter_map(|(param, is_cell)| (!*is_cell).then_some(param.def_id))
            .collect();
        let prev_static_closure = self.in_static_closure;
        let prev_allow_stack = self.allow_static_stack;
        let prev_sret = std::mem::replace(&mut self.current_sret, closure_sret.clone());
        let saved_fn_decls = std::mem::take(&mut self.fn_stack_decls);
        self.in_static_closure = pending.is_static;
        self.allow_static_stack = pending.is_static
            && self.closure_allows_static_stack(
                &pending.body,
                pending.ret_ty,
                pending.ret,
                closure_sret.is_some(),
                &non_cell_params,
            );
        let result = self.closure_body(&mut body, &pending.body, pending.ret);
        self.in_static_closure = prev_static_closure;
        self.allow_static_stack = prev_allow_stack;
        self.current_sret = prev_sret;
        let fn_decls = std::mem::replace(&mut self.fn_stack_decls, saved_fn_decls);
        for def_id in &lifted {
            self.ref_params.insert(*def_id);
        }
        result?;
        if !fn_decls.is_empty() {
            let mut decl_prelude = String::new();
            for decl in fn_decls {
                decl_prelude.push_str("    ");
                decl_prelude.push_str(&decl);
                decl_prelude.push('\n');
            }
            body.insert_str(0, &decl_prelude);
        }
        let capture_names = names.split_off(pending.params.len());
        for name in capture_names {
            if !crate::mentions_name(&body, &name) {
                env_prelude.push_str(&format!("    (void){name};\n"));
            }
        }
        body.insert_str(0, &env_prelude);
        // Keep a uniform pointer ABI even for bodies that need no arena. Explicit discards also
        // keep unused parameters from becoming host-compiler warning-as-error failures.
        if pending.value_abi && pending.captures.is_empty() {
            body.insert_str(0, "    (void)faber_env;\n");
        }
        if self.arena && !crate::mentions_arena(&body) {
            body.insert_str(0, "    (void)faber_a;\n");
        }
        for name in names {
            if !crate::mentions_name(&body, &name) {
                body.insert_str(0, &format!("    (void){name};\n"));
            }
        }
        let ret_text = match pending.ret {
            Some(ty) => self.c_type(ty)?,
            None => "void".to_owned(),
        };
        let space = if ret_text.ends_with('*') { "" } else { " " };
        let params = if slots.is_empty() {
            "void".to_owned()
        } else {
            slots.join(", ")
        };
        let prototype = format!(
            "{env_struct}static {ret_text}{space}{}({params});\n",
            pending.name
        );
        let definition = format!(
            "static {ret_text}{space}{}({params}) {{\n{body}}}\n",
            pending.name
        );
        Ok((prototype, definition))
    }

    /// Append a block body or a single expression to the function text.
    ///
    /// For blocks, only a final explicit `Redde` statement suppresses the missing-return trap
    /// for a value result; this is not a control-flow completeness analysis. The block emitter
    /// discards a block tail, so this path does not turn a tail value into an implicit return.
    /// A non-block expression result is settled to `ret` and must have the matching value class,
    /// or emission fails. With `ret == None`, a void expression is a statement and any other
    /// expression is discarded.
    fn closure_body(
        &mut self,
        out: &mut String,
        body: &HirExpression,
        ret: Option<Ty>,
    ) -> Result<(), CodegenError> {
        if let HirExpressionKind::Block(block) = &body.kind {
            self.block(out, block)?;
            let ends_in_return = block
                .statements
                .last()
                .is_some_and(|statement| matches!(statement.kind, HirStatementKind::Return(_)));
            if ret.is_some() && !ends_in_return {
                self.support.need(crate::helpers::Helper::Trap);
                out.push_str(&format!(
                    "    {};\n",
                    crate::trap::c_trap_lit(
                        "function ended without a return",
                        radix_runtime_contract::trap::TrapKind::ProgramLogic,
                    )
                ));
            }
            return Ok(());
        }
        let saved_decls = std::mem::take(&mut self.stmt_stack_decls);
        let operand_result = self.expr(body);
        let decls = std::mem::replace(&mut self.stmt_stack_decls, saved_decls);
        let operand = operand_result?;
        for decl in decls {
            out.push_str("    ");
            out.push_str(&decl);
            out.push('\n');
        }
        match ret {
            Some(class) => {
                let operand = self.settle(operand, class)?;
                if operand.value != Value::from(class) {
                    return Err(unsupported("value stored without a store check"));
                }
                let result_expr = if let Some(sret) = self.current_sret.clone() {
                    self.sret_closure_return_expr(&sret, &operand.text)?
                } else {
                    operand.text
                };
                out.push_str("    return ");
                out.push_str(&result_expr);
                out.push_str(";\n");
            }
            None if operand.value == Value::Void => {
                out.push_str("    ");
                out.push_str(&operand.text);
                out.push_str(";\n");
            }
            None => {
                out.push_str("    (void)(");
                out.push_str(&operand.text);
                out.push_str(");\n");
            }
        }
        Ok(())
    }
}

/// Reference and declaration sets for the capture test, using module-local definition IDs.
///
/// Traversal includes nested closures. Declarations are recorded only for parameter and local
/// nodes, not every binding exposed by `HirVisitor::visit_def`; a reference to any other binding
/// is conservatively treated as external unless it names a collected function.
#[derive(Default)]
struct FreeVars {
    /// Parameters and local declarations encountered anywhere in the visited body.
    declared: FxHashSet<DefId>,
    /// Definitions mentioned by path expressions, independent of reference order.
    referenced: FxHashSet<DefId>,
}

impl HirVisitor for FreeVars {
    /// Recognize parameters of nested closures and retain references from their default subtrees.
    fn visit_param(&mut self, param: &HirParam) {
        self.declared.insert(param.def_id);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    /// Record a local before walking its initializer; this is an identity set, not a scope stack.
    fn visit_local(&mut self, local: &HirLocal) {
        self.declared.insert(local.def_id);
        walk_local(self, local);
    }

    /// Collect resolved path identities while preserving descent into all expression children.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind {
            self.referenced.insert(*def_id);
        }
        walk_expr(self, expr);
    }

    /// Preserve structural statement traversal without treating statement position as a scope.
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        walk_stmt(self, stmt);
    }
}
