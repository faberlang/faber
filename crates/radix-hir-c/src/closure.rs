//! Non-capturing anonymous closures lowered to file-scope C functions.
//!
//! `expr.rs` supplies an analyzed `Clausura` expression, parameters, optional authored return type,
//! and body. Definition IDs, type IDs, and symbols must belong to the emitter's module, type table,
//! and name catalog. Named function signatures must already be collected in `items.rs`: the capture
//! check uses that table to distinguish callable declarations from enclosing bindings. The function
//! type and parameter/body metadata must agree; this module checks representability, not typing.
//!
//! Accepted closures produce a function-pointer `Operand` and an owned `PendingClosure` record.
//! C has no standard nested functions, so `lib.rs` flushes these records after ordinary bodies and
//! entry emission, before assembling prototypes, definitions, and runtime support. Each accepted
//! occurrence gets a fresh name; closure bodies may discover further closures during the flush.
//! Type classification remains in `ty.rs`, pointer declarators in `genus.rs`, and indirect calls in
//! `expr.rs`. The optional hidden arena argument follows the whole emission pass, not a per-closure
//! allocation decision, so a pointer's declarator, generated definition, and indirect calls must
//! use the same arena setting.
//!
//! No environment object is emitted. References outside the parameters and locals recognized by
//! the capture walk, except collected named functions, cause a structured unsupported error.
//! Missing types and unsupported parameter, result, or body forms also return `CodegenError`.
//! A successful queue operation establishes a representable signature and passes the reference
//! test; it does not establish that the body can be emitted. Invalid arena IDs can panic in type
//! lookups, and alias chains must terminate. These routines mutate emitter tables and support
//! requirements, not source HIR; errors do not roll back that state, so the enclosing emission must
//! be abandoned. They perform no I/O and neither compile nor execute the generated C.

use crate::Emitter;
use crate::error::unsupported;
use crate::expr::{Operand, Value};
use crate::items::Returns;
use crate::names::Namer;
use crate::ty::{Ty, classify, returns};
use handroll::FxHashSet;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirLocal, HirParam, HirParamMode, HirStatement,
    HirStatementKind,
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
    /// Original block or expression body, emitted only when the work list is flushed.
    pub(crate) body: HirExpression,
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
        let Ty::Func(id) = classify(self.types, ty)? else {
            return Err(unsupported("closure of another class"));
        };
        if self.has_closure_capture(params, body) {
            return Err(unsupported("capturing closure"));
        }
        let (param_types, pointee) = self.closure_params(params)?;
        // The result is the closure's own `→ T`, or the function type's result
        // when the compact form left it out (`int x ∴ x * 2`).
        let ret = match ret {
            Some(ret_ty) => returns(self.types, ret_ty)?,
            None => match self.types.get(radix_types::TypeId(id)) {
                radix_types::Type::Func(sig) => returns(self.types, sig.ret)?,
                _ => return Err(unsupported("closure without a signature")),
            },
        };
        let raw = format!("closure_{}", self.closure_seq);
        self.closure_seq += 1;
        let name = self.items_scope.claim(&format!("f_{raw}"));
        self.closures.push(PendingClosure {
            name: name.clone(),
            params: params.to_vec(),
            param_types,
            pointee,
            ret,
            body: body.clone(),
        });
        Ok(Operand::new(name, Value::Func(id)))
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
                return Err(unsupported("optional closure parameter"));
            }
            let pointee = crate::ty::classify_ref(self.types, param.ty)?;
            let class = match pointee {
                Some(class) => class,
                None => classify(self.types, param.ty)?,
            };
            let shared = matches!(class, Ty::List(_) | Ty::Genus(_));
            match param.mode {
                HirParamMode::Owned | HirParamMode::Ex => {}
                HirParamMode::De if shared || pointee.is_some() || class == Ty::Text => {}
                HirParamMode::In if shared || pointee.is_some() => {}
                HirParamMode::De | HirParamMode::In | HirParamMode::Axis => {
                    return Err(unsupported(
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
        let mut slots = Vec::with_capacity(pending.params.len() + 1);
        let mut names = Vec::with_capacity(pending.params.len());
        if self.arena {
            slots.push("faber_arena *faber_a".to_owned());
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
        let mut body = String::new();
        self.closure_body(&mut body, &pending.body, pending.ret)?;
        // Keep a uniform pointer ABI even for bodies that need no arena. Explicit discards also
        // keep unused parameters from becoming host-compiler warning-as-error failures.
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
        let prototype = format!("static {ret_text}{space}{}({params});\n", pending.name);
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
                .is_some_and(|statement| matches!(statement.kind, HirStatementKind::Redde(_)));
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
        let operand = self.expr(body)?;
        match ret {
            Some(class) => {
                let operand = self.settle(operand, class)?;
                if operand.value != Value::from(class) {
                    return Err(unsupported("value stored without a store check"));
                }
                out.push_str("    return ");
                out.push_str(&operand.text);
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
